# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense Sparse Attention (DSA) backend for TRT-LLM with indexer-based TopK selection."""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import torch

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_switch import low_gpu_level_requested
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import PageTableSpec
from tensorrt_llm._torch.pyexecutor.kv_cache.sparse_offload_memory import sparse_cache_config
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._utils import (
    TensorWrapper,
    convert_to_torch_tensor,
    get_size_in_bytes,
    get_sm_version,
    is_sm_100f,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.executor import KvCacheConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    DataRole,
    PageIndexMode,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManagerConfig as KVCacheManagerConfigPy

from ..offload import (
    SPARSE_OFFLOAD_STATE_COPIES,
    SparseOffloadCacheMixin,
    SparseOffloadLayerDescriptor,
)
from .params import DSAParams

# A DSA selection names single tokens of the MLA latent.
DSA_SPARSE_UNIT_TOKENS = 1

ModelConfig = tensorrt_llm.bindings.ModelConfig

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import DecodingBaseConfig, SparseAttentionConfig

NVFP4_MLA_KV_CACHE_LAYOUT_ENV = "TRTLLM_NVFP4_MLA_KV_CACHE_LAYOUT"
NVFP4_MLA_AUTO_LAYOUT = "auto"
NVFP4_MLA_RESIDUAL_LAYOUT = "residual"
NVFP4_MLA_RECORD_LAYOUT = "fp8rope"


def get_requested_nvfp4_mla_kv_cache_layout() -> str:
    """Return the NVFP4 DSA latent-cache layout that ``TRTLLM_NVFP4_MLA_KV_CACHE_LAYOUT`` asks for.

    ``fp8rope`` stores the 352-byte record that FlashInfer PrimTS's D576 sparse MLA reads as
    ``kv_cache_format="nvfp4.fp8rope"``: 256 B of E2M1 NoPE, 64 B of E4M3 RoPE and the 32 NoPE
    block scales (block ``b`` at byte ``320 + 8 * (b % 4) + b // 4``), with real-valued block
    scales, no global scale and no scale pool. ``residual`` keeps the 576 E2M1 values, plus
    residual E2M1 codes for the RoPE part when ``TRTLLM_NVFP4_MLA_RESIDUAL_QUANTIZATION`` is on,
    in the data pool and their E4M3 block scales in the scale pool, all under one global scale.
    ``auto`` (default) takes ``fp8rope`` for a cache that can hold records where PrimTS reads
    them in place, and ``residual`` for any other;
    :func:`resolve_nvfp4_mla_kv_cache_layout` settles it for one cache.
    """
    layout = os.environ.get(NVFP4_MLA_KV_CACHE_LAYOUT_ENV, NVFP4_MLA_AUTO_LAYOUT)
    if layout not in (NVFP4_MLA_AUTO_LAYOUT, NVFP4_MLA_RESIDUAL_LAYOUT, NVFP4_MLA_RECORD_LAYOUT):
        raise ValueError(
            f"{NVFP4_MLA_KV_CACHE_LAYOUT_ENV} must be {NVFP4_MLA_AUTO_LAYOUT!r}, "
            f"{NVFP4_MLA_RESIDUAL_LAYOUT!r} or {NVFP4_MLA_RECORD_LAYOUT!r}, got {layout!r}"
        )
    return layout


def resolve_nvfp4_mla_kv_cache_layout(
    record_unsupported_reason: Optional[str], mapping: Optional[Mapping] = None
) -> str:
    """Return the layout of one NVFP4 DSA latent cache: ``residual`` or ``fp8rope``.

    ``auto`` stores records only where generation reads them in place: a cache that cannot hold
    them, or a process whose PrimTS record reader cannot run, keeps the ``residual`` layout.
    ``fp8rope`` stores records in every cache that can hold them; generation gathers them for
    TRTLLM-Gen where the reader cannot run.

    Args:
        record_unsupported_reason: Why the cache cannot hold ``fp8rope`` records, worded as the
            predicate of a sentence about that layout; None if it can.
        mapping: The mapping the cache serves; Helix rules out the in-place read.

    Raises:
        ValueError: ``fp8rope`` is requested for a cache that cannot hold records.
    """
    requested = get_requested_nvfp4_mla_kv_cache_layout()
    if requested == NVFP4_MLA_RESIDUAL_LAYOUT:
        return NVFP4_MLA_RESIDUAL_LAYOUT
    if record_unsupported_reason is not None:
        if requested == NVFP4_MLA_RECORD_LAYOUT:
            raise ValueError(
                f"The {NVFP4_MLA_RECORD_LAYOUT!r} NVFP4 MLA cache layout "
                f"{record_unsupported_reason}"
            )
        logger.info_once(
            f"The NVFP4 DSA KV cache uses the {NVFP4_MLA_RESIDUAL_LAYOUT!r} layout: the "
            f"{NVFP4_MLA_RECORD_LAYOUT!r} layout {record_unsupported_reason}.",
            key=f"nvfp4_mla_kv_cache_layout_fallback:{record_unsupported_reason}",
        )
        return NVFP4_MLA_RESIDUAL_LAYOUT
    if requested == NVFP4_MLA_RECORD_LAYOUT:
        return NVFP4_MLA_RECORD_LAYOUT
    # The FMHA library imports this module for the layout names.
    from ...fmha.prims_ts_dsa_sparse_mla import get_nvfp4_mla_record_reader_unsupported_reason

    reader_unsupported_reason = get_nvfp4_mla_record_reader_unsupported_reason(mapping)
    if reader_unsupported_reason is None:
        return NVFP4_MLA_RECORD_LAYOUT
    logger.info_once(
        f"The NVFP4 DSA KV cache uses the {NVFP4_MLA_RESIDUAL_LAYOUT!r} layout because PrimTS "
        f"cannot read {NVFP4_MLA_RECORD_LAYOUT!r} records in place: {reader_unsupported_reason}",
        key=f"nvfp4_mla_kv_cache_layout_fallback:{reader_unsupported_reason}",
    )
    return NVFP4_MLA_RESIDUAL_LAYOUT


def _get_nvfp4_mla_record_unsupported_reason(
    head_dim: int, rope_head_dim: int, kv_cache_config: object, kv_cache_offload: bool
) -> Optional[str]:
    """Why a ``DSACacheManagerV2`` cache cannot hold ``fp8rope`` records, or None if it can."""
    if head_dim != 576 or rope_head_dim != 64:
        return (
            f"requires a 512 + 64 latent, got head_dim={head_dim} and "
            f"qk_rope_head_dim={rope_head_dim}"
        )
    if getattr(kv_cache_config, "mixed_precision_kv", None) is not None:
        return "does not support mixed-precision KV caches"
    if kv_cache_offload:
        # The offload arena reads an NVFP4 latent with a block-scale pool.
        return "does not support KV cache offload"
    return None


def get_nvfp4_mla_kv_cache_storage_extra_dim(rope_head_dim: int, layout: str) -> int:
    """Return the FP4 element slots each NVFP4 DSA cache row stores beyond the latent width.

    The native cache ops take this as ``residual_dim``: ``rope_head_dim`` for the residual RoPE
    codes, and ``2 * rope_head_dim`` for the record layout, whose E4M3 RoPE and inline NoPE scales
    take 64 more bytes per row than 576 E2M1 values.
    """
    if layout == NVFP4_MLA_RECORD_LAYOUT:
        return 2 * rope_head_dim
    if os.environ.get("TRTLLM_NVFP4_MLA_RESIDUAL_QUANTIZATION", "1") == "1":
        return rope_head_dim
    return 0


def _get_indexer_k_cache_bytes_per_token(
    index_head_dim: int, quant_block_size: int, use_fp4: bool
) -> int:
    """Return the raw indexer K-cache footprint for one token."""
    data_bytes = index_head_dim // 2 if use_fp4 else index_head_dim
    scale_bytes = index_head_dim // quant_block_size * 4
    return data_bytes + scale_bytes


def _resolve_fp8_ds_mla_head_dim(
    kv_cache_config: KvCacheConfig,
    tokens_per_block: int,
    head_dim: int,
    dtype: DataType,
) -> Tuple[bool, int]:
    """Validate and lower the inline-scale cache layout to storage elements."""
    # The Python LLM API config owns ``dtype``; direct cache-manager users and
    # older fixtures may still pass the mirrored pybind config, which does not
    # expose Python-only fields.
    use_fp8_ds_mla = getattr(kv_cache_config, "dtype", "auto") == "fp8_ds_mla"
    if not use_fp8_ds_mla:
        return False, head_dim

    from ..inline_scale_kv import PAGE_SIZE, TOKEN_BYTES

    if tokens_per_block != PAGE_SIZE:
        raise ValueError(
            f"FlashInfer DSA FMHA requires tokens_per_block={PAGE_SIZE}, got {tokens_per_block}."
        )
    if head_dim != 576:
        raise ValueError(f"inline-scale KV layout requires head_dim=576, got {head_dim}.")
    elem_bytes = {DataType.BF16: 2, DataType.FP8: 1}.get(dtype)
    if elem_bytes is None:
        raise ValueError(f"inline-scale KV layout requires BF16 or FP8, got {dtype}.")
    if TOKEN_BYTES % elem_bytes != 0:
        raise ValueError("inline-scale KV token size must align to the cache dtype.")
    return True, TOKEN_BYTES // elem_bytes


def _get_indexer_k_cache_size_per_token(
    model_config: ModelConfig,
    mapping: Mapping,
    num_layers: Optional[int] = None,
) -> int:
    """Estimate the indexer-only cache cost across local attention layers."""
    sparse_attention_config = model_config.sparse_attention_config
    if sparse_attention_config is None:
        raise ValueError("sparse_attention_config is required for DSA cache")
    sparse_params = sparse_attention_config.to_sparse_params(
        pretrained_config=model_config.pretrained_config
    )
    if not isinstance(sparse_params, DSAParams):
        raise ValueError("DSA cache requires DSA sparse parameters")

    num_attention_layers = KVCacheManager._resolve_num_attention_layers(
        model_config, mapping, num_layers
    )
    bytes_per_layer = _get_indexer_k_cache_bytes_per_token(
        sparse_params.index_head_dim,
        128,
        sparse_params.indexer_k_dtype == "fp4",
    )
    return num_attention_layers * bytes_per_layer


def _get_full_indexer_cache_size_per_token(
    model_config: ModelConfig,
    mapping: Mapping,
    num_layers: Optional[int] = None,
) -> int:
    """Estimate the indexer K-cache cost of the local full-indexer layers.

    Shared-indexer layers own no indexer row. With ``num_layers`` every one of
    those layers is costed as a full-indexer layer.
    """
    sparse_attention_config = model_config.sparse_attention_config
    config = model_config.pretrained_config
    sparse_params = sparse_attention_config.to_sparse_params(pretrained_config=config)
    if not isinstance(sparse_params, DSAParams):
        raise ValueError("DSA cache requires DSA sparse parameters")
    if num_layers is not None:
        num_indexer_layers = max(num_layers, 1)
    else:
        local_layer_ids = mapping.pp_layers(model_config.get_num_attention_layers())
        num_indexer_layers = sum(
            1
            for layer_id in local_layer_ids
            if getattr(
                sparse_attention_config.to_sparse_params(
                    pretrained_config=config, layer_idx=layer_id
                ),
                "is_full_indexer_layer",
                True,
            )
        )
    # Indexer K cache: physically allocated as raw UINT8, so it is NOT scaled by
    # the KV cache dtype (unlike the latent). Under FP4 the indexer stores two
    # E2M1 codes per byte; the scale bytes are unchanged.
    return num_indexer_layers * _get_indexer_k_cache_bytes_per_token(
        sparse_params.index_head_dim, 128, sparse_params.indexer_k_dtype == "fp4"
    )


def derive_indexer_k_cache_layer_mask(
    sparse_attention_config: "SparseAttentionConfig",
    pretrained_config,
    num_layers: int,
) -> List[bool]:
    return [
        bool(
            getattr(
                sparse_attention_config.to_sparse_params(
                    pretrained_config=pretrained_config, layer_idx=layer_idx
                ),
                "is_full_indexer_layer",
                True,
            )
        )
        for layer_idx in range(num_layers)
    ]


class DSACacheManager(KVCacheManager):
    """KV cache manager for DSA with additional indexer K-cache pools."""

    def __init__(
        self,
        kv_cache_config: KvCacheConfig,
        kv_cache_type: CacheTypeCpp,
        *,
        num_layers: int,
        num_kv_heads: Union[int, List[Optional[int]]],
        head_dim: int,
        tokens_per_block: int,
        # Note that max_seq_len is not necessarily equal to kv_cache_config.num_tokens.
        # It's derived from the model's BuildConfig for consistency with the C++ backend.
        max_seq_len: int,
        max_batch_size: int,
        mapping: Mapping,
        dtype: DataType = DataType.HALF,
        spec_config: Optional["DecodingBaseConfig"] = None,
        layer_mask: Optional[List[bool]] = None,
        max_num_tokens: int = 8192,
        model_config: Optional[ModelConfig] = None,
        max_beam_width: int = 1,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config=None,
        **kwargs,
    ) -> None:
        """Initialize cache manager with indexer K-cache pool per layer."""
        if sparse_attention_config is None:
            sparse_attention_config = kwargs.pop("sparse_attn_config", None)
        if sparse_attention_config is None and model_config is not None:
            sparse_attention_config = model_config.sparse_attention_config
        if sparse_attention_config is None:
            raise ValueError("sparse_attention_config is required for DSA cache")
        sparse_params = sparse_attention_config.to_sparse_params(
            pretrained_config=pretrained_config
        )
        if not isinstance(sparse_params, DSAParams):
            raise ValueError("DSA cache requires DSA sparse parameters")
        if sparse_attention_config.get_kv_cache_offload_config() is not None:
            raise ValueError(
                "DSA KV cache offload requires kv_cache_config.use_kv_cache_manager_v2=True."
            )
        self.quant_block_size = 128
        self.index_head_dim = sparse_params.index_head_dim
        # V1 pool geometry is fixed by the legacy C++ manager. Residual
        # quantization is enabled by DSACacheManagerV2, whose buffer sizes are
        # role-configurable.
        self.mla_kv_cache_residual_dim = 0
        self.mla_kv_cache_layout = (
            resolve_nvfp4_mla_kv_cache_layout("requires DSACacheManagerV2")
            if dtype == DataType.NVFP4
            else None
        )
        # FP4 mode packs the indexer K cache as head_dim/2 data bytes + 4
        # scale bytes (vs. head_dim + 4 for FP8). The C++ WindowBlockManager
        # allocates the pool with this smaller stride when the flag is set.
        self.use_fp4 = sparse_params.indexer_k_dtype == "fp4"
        self.use_fp8_ds_mla, head_dim = _resolve_fp8_ds_mla_head_dim(
            kv_cache_config, tokens_per_block, head_dim, dtype
        )

        from tensorrt_llm._torch.speculative import get_num_spec_layers

        total_num_layers = len(layer_mask) if layer_mask is not None else num_layers
        if spec_config is not None and layer_mask is None:
            total_num_layers += get_num_spec_layers(spec_config)
        indexer_k_cache_layer_mask = derive_indexer_k_cache_layer_mask(
            sparse_attention_config, pretrained_config, total_num_layers
        )

        super().__init__(
            kv_cache_config,
            kv_cache_type,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            mapping=mapping,
            dtype=dtype,
            spec_config=spec_config,
            layer_mask=layer_mask,
            max_num_tokens=max_num_tokens,
            model_config=model_config,
            max_beam_width=max_beam_width,
            enable_indexer_k_cache=True,
            indexer_k_cache_quant_block_size=128,
            indexer_k_cache_index_head_dim=self.index_head_dim,
            indexer_k_cache_use_fp4=self.use_fp4,
            indexer_k_cache_layer_mask=indexer_k_cache_layer_mask,
            **kwargs,
        )
        self.num_blocks = self.blocks_in_primary_pool
        # V1 stores one INDEX_KEY page per physical pool slot.
        self.indexer_k_cache_page_scale = 1

        # Indexer K cache pool for DSA attention
        # Shape: [num_blocks, self.tokens_per_block * (index_head_dim + scale_size)]
        # Non-interleaved layout: [fp8_tok0 | fp8_tok1 | ... | scale_tok0 | scale_tok1 | ...]
        # Store FP8-quantized k values from the indexer.
        # Shared-indexer layers do not own a row in the masked indexer pool.
        local_mask = self.indexer_k_cache_local_layer_mask
        self.indexer_k_cache_pool_per_layer = [
            self.get_indexer_k_cache_pool_data(local_offset) if local_mask[local_offset] else None
            for local_offset in range(self.num_local_layers)
        ]
        num_full = sum(local_mask)
        if num_full < self.num_local_layers:
            logger.info(
                f"[DSACacheManager] Indexer k-cache: {num_full} of "
                f"{self.num_local_layers} local layers own an indexer k-cache."
            )

    def get_primary_pool_page_index_params(self, local_layer_idx: int) -> Tuple[int, int]:
        """Return V1 page scale and layer offset for sparse MLA indices."""
        return self.num_local_layers, local_layer_idx

    def get_indexer_k_cache_buffers(self, layer_idx: int):
        """Get indexer k cache buffer from a specific layer pool."""
        block_size = self.tokens_per_block
        per_token_size = _get_indexer_k_cache_bytes_per_token(
            self.index_head_dim, self.quant_block_size, self.use_fp4
        )
        layer_offset = self.layer_offsets[layer_idx]
        pool = self.indexer_k_cache_pool_per_layer[layer_offset]
        assert pool is not None, (
            f"Layer {layer_idx} is a shared-indexer layer and owns no indexer "
            f"k-cache; only full-indexer layers may access it."
        )
        return pool.view(self.num_blocks, block_size, 1, per_token_size)

    def get_pool_block_indices(
        self,
        num_seqs: int,
        *,
        request_ids: Optional[List[int]] = None,
        num_contexts: int = 0,
        beam_width: int = 1,
    ) -> torch.Tensor:
        """Decode V1 block offsets into physical memory-pool block indices."""
        del request_ids, num_contexts, beam_width
        encoded = self.host_kv_cache_block_offsets[0, :num_seqs, 0, :]
        max_pool_idx = self.blocks_in_primary_pool - 1
        return (encoded // self.num_local_layers).clamp(min=0, max=max_pool_idx).to(torch.int32)

    def get_batch_indexer_k_cache_indices(self, request_ids: List[int]) -> List[List[int]]:
        """
        Get the indices for the indexer k cache for a specific batch of requests.
        """
        # All of layers share the same cache indices, so we use layer index 0.
        return self.get_batch_cache_indices(request_ids, 0)

    def shutdown(self):
        """Release indexer K-cache pool references before C++ buffer cleanup."""
        # Clear Python references BEFORE C++ frees the underlying CUDA buffers
        self.indexer_k_cache_pool_per_layer = []
        super().shutdown()

    @staticmethod
    def get_cache_size_per_token(
        model_config: ModelConfig, mapping: Mapping, num_layers: Optional[int] = None, **kwargs
    ):
        """Estimate total cache bytes per token including indexer K-cache overhead."""
        config = model_config.pretrained_config
        sparse_attention_config = model_config.sparse_attention_config
        if sparse_attention_config is None:
            raise ValueError("sparse_attention_config is required for DSA cache")
        sparse_params = sparse_attention_config.to_sparse_params(
            pretrained_config=model_config.pretrained_config
        )
        if not isinstance(sparse_params, DSAParams):
            raise ValueError("DSA cache requires DSA sparse parameters")

        # Get latent KV-cache bytes. NVFP4 stores two values per data byte
        # plus one E4M3 block scale for every 16 values.
        quant_config = model_config.quant_config
        head_dim = config.kv_lora_rank + config.qk_rope_head_dim

        num_attention_layers = KVCacheManager._resolve_num_attention_layers(
            model_config, mapping, num_layers
        )
        kv_cache_config = kwargs.get("kv_cache_config")
        if (
            kv_cache_config is not None
            and getattr(kv_cache_config, "dtype", "auto") == "fp8_ds_mla"
        ):
            from ..inline_scale_kv import TOKEN_BYTES

            mem_per_token = num_attention_layers * TOKEN_BYTES
        elif quant_config is not None and quant_config.quant_mode.has_fp4_kv_cache():
            mem_per_token = num_attention_layers * (head_dim // 2 + math.ceil(head_dim / 16))
        else:
            # MLA latent K cache: stored at the KV cache dtype (BF16/FP8).
            bytes_per_element = (
                1 if quant_config is not None and quant_config.quant_mode.has_fp8_kv_cache() else 2
            )
            mem_per_token = num_attention_layers * head_dim * bytes_per_element

        return mem_per_token + _get_full_indexer_cache_size_per_token(
            model_config, mapping, num_layers
        )

    def get_cache_bytes_per_token(self):
        """Compute actual cache bytes per token from instance configuration."""
        # MLA latent K cache: stored at the KV cache dtype (self.dtype). The
        # indexer K cache is added separately below.
        cache_size_per_token = math.ceil(
            self.kv_factor * sum(self.num_kv_heads_per_layer) * self.head_dim
        )

        if self.dtype not in (
            DataType.FP8,
            DataType.HALF,
            DataType.BF16,
            DataType.FLOAT,
            DataType.NVFP4,
        ):
            raise ValueError(f"Cannot support {self.dtype} KV cache.")

        cache_size_bytes_per_token = get_size_in_bytes(cache_size_per_token, self.dtype)
        if self.dtype == DataType.NVFP4:
            cache_size_bytes_per_token += self.calculate_scaling_factor_size_bytes(
                cache_size_per_token, quant_vector_size=16, scaling_factor_dtype=DataType.FP8
            )

        # Indexer K cache: physically allocated as raw UINT8 in
        # WindowBlockManager::allocatePools (poolDtype = kUINT8), so we assume
        # 1 byte/element here -- it is NOT scaled by the KV cache dtype (unlike
        # the latent above). Under FP4 the indexer data portion is halved (two
        # E2M1 codes per byte); the scale bytes are unchanged. Shared-indexer
        # layers contribute no bytes because they do not own a cache row.
        indexer_data_dim = self.index_head_dim // 2 if self.use_fp4 else self.index_head_dim
        local_mask = self.indexer_k_cache_local_layer_mask
        if local_mask is not None:
            num_indexer_layers = sum(
                kv_heads
                for kv_heads, has_indexer in zip(self.num_kv_heads_per_layer, local_mask)
                if has_indexer
            )
        else:
            num_indexer_layers = sum(self.num_kv_heads_per_layer)
        indexer_bytes_per_token = num_indexer_layers * (
            indexer_data_dim + self.index_head_dim // self.quant_block_size * 4
        )
        cache_size_bytes_per_token += indexer_bytes_per_token

        return cache_size_bytes_per_token


class DSACacheManagerV2(SparseOffloadCacheMixin, KVCacheManagerV2):
    """KVCacheManagerV2-backed cache manager with a DSA indexer K-cache.

    With KV cache offload, every layer's MLA latent (``KEY``, with its
    ``KEY_BLOCK_SCALE`` under NVFP4) keeps its history in host memory and is
    read through a per-request GPU cache of single-token units; the indexer
    K-cache (``INDEX_KEY``) stays on the GPU. Full-indexer and shared-indexer
    layers differ only in where their selection comes from.
    """

    # The history is already NVFP4 here; only the mixed-precision high layers are added.
    _supports_mixed_precision_kv = True
    _own_pool_is_mixed_precision_low = True

    # ---- Level-mix (pyexecutor/kv_cache/level_mix_wiring.py): what the DSA family declares ----

    @classmethod
    def level_mix_low_formats(cls, facts: object) -> tuple:
        """FP8 level 0: the 352-byte ``fp8rope`` records of the level-mix record codec, which attention reads
        in the low GPU level. BF16 level 0: main's cold-page pages (host and disk only). The inline-scale
        ``fp8_ds_mla`` layout: no lower format. Each of the three also has the lossless ``raw`` format, by
        name only (``auto`` never takes it): a page is then the level-0 bytes of the block, and the family's
        gather after top-k reads it in the low GPU level through the default connection
        (``level_mix_raw.LevelMixRawRead``). NVFP4: none (the levels below the GPU hold high precision). With
        sparse KV cache offload: none either (as DeepSeek-V4's class answers): the offloaded history is a
        sparse buffer no low codec converts, so the manager runs main's levels and the offload works as on
        main."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import RAW_FORMAT, LowFormat
        from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_wiring import (
            RAW_PROVIDER,
            RECORD_PROVIDER,
            RECORD_READERS,
        )

        if cls._level_mix_sparse_kv_offload(facts):
            return ()
        # The lossless format, read by the gather of every attention path of the family (convert only).
        raw = LowFormat(RAW_FORMAT, frozenset({"convert"}), provider=RAW_PROVIDER, by_name=True)
        inline_scale = getattr(facts.kv_cache_config, "dtype", None) == "fp8_ds_mla"
        if inline_scale:
            return (raw,) if facts.kv_dtype in (DataType.FP8, DataType.BF16) else ()
        if facts.kv_dtype == DataType.FP8:
            # By name only, next to the family's records: main's own cold-page page (host and disk levels),
            # which main's cold-page compression configured alone runs with (level_mix_old_configs.py).
            from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_old_configs import mains_page_format

            return (LowFormat("fp8rope", RECORD_READERS, provider=RECORD_PROVIDER),) + mains_page_format() + (raw,)
        if facts.kv_dtype == DataType.BF16:
            return tuple(fmt for fmt in super().level_mix_low_formats(facts) if fmt.name != RAW_FORMAT) + (raw,)
        return ()

    @staticmethod
    def _level_mix_sparse_kv_offload(facts: object) -> bool:
        """Whether sparse KV cache offload is on: what the manager's constructor has set, or, before a manager
        exists, the sparse attention configuration."""
        if getattr(facts, "manager", None) is not None:
            return getattr(facts.manager, "_sparse_kv_offload", None) is not None
        return bool(getattr(getattr(facts, "sparse_attention_config", None), "enable_kv_cache_offload", False))

    @classmethod
    def create_level_mix_codec_provider(
        cls,
        low_format: Optional[str],
        model_engine: object,
        kv_cache_config: KvCacheConfig,
        compression_config: Optional[object] = None,
    ) -> Optional[object]:
        if low_format == "fp8rope":
            from tensorrt_llm._torch.kv_cache_compression.level_mix_record_codec import (
                LevelMixRecordCodecProvider,
            )

            return LevelMixRecordCodecProvider()
        return super().create_level_mix_codec_provider(
            low_format, model_engine, kv_cache_config, compression_config
        )

    @classmethod
    def level_mix_gpu_lo_unsupported_reasons(cls, facts: object) -> list:
        """What keeps this deployment from reading a low GPU level, whatever its low format: sparse KV cache
        offload, and an attention backend the family's gather is not wired into.

        Which low format a level-0 dtype has is said by ``level_mix_low_formats`` (the ``fp8rope`` records
        need an FP8 level 0; the lossless ``raw`` reads any of the family's row layouts), so a dtype is no
        reason here. Every attention path of the family reads the low GPU level through the gather after
        top-k, the default connection: the TRTLLM sparse kernels (``DSATrtllmAttention``), the dense
        short-sequence attention (a short context takes the sparse path while the manager has a low GPU
        level, ``module.should_use_short_mha``), the FlashMLA path below SM100
        (``module.forward_sparse_mla_kvcache_bf16``), the FlashInfer path of ``fp8_ds_mla``
        (``dsa_flashinfer.run_flashinfer_sparse_mla``) and the Python backend (``DSAVanillaAttention``)."""
        reasons = []
        if facts.kv_dtype == DataType.NVFP4:
            reasons.append("the KV cache of level 0 is already NVFP4; there is no lower format")
        if cls._level_mix_sparse_kv_offload(facts):
            reasons.append("sparse KV cache offload (the offloaded history is a sparse buffer no low codec converts)")
        backend = facts.attn_backend
        if backend is not None and str(backend).upper() not in ("TRTLLM", "VANILLA"):
            reasons.append(
                f"attn_backend={backend!r}: the DSA family's gather is wired into the TRTLLM sparse attention "
                "(DSATrtllmAttention) and the Python backend (DSAVanillaAttention) only"
            )
        return reasons

    def attach_level_mix_reader(self, codec_provider: object) -> Optional[object]:
        """The reader of the low GPU level: of the ``fp8rope`` records (``LevelMixRead``), or, for the
        lossless ``raw`` pages, ``LevelMixRawRead``. Both are of kind "gather"."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import attach_level_mix_read

        from .level_mix_raw import RAW, attach_level_mix_raw_read

        if getattr(codec_provider, "low_format", None) == RAW:
            return attach_level_mix_raw_read(self, codec_provider)
        return attach_level_mix_read(self, codec_provider)

    def __init__(
        self,
        kv_cache_config: KvCacheConfig,
        kv_cache_type: CacheTypeCpp,
        *,
        num_layers: int,
        num_kv_heads: Union[int, List[Optional[int]]],
        head_dim: int,
        tokens_per_block: int,
        max_seq_len: int,
        max_batch_size: int,
        mapping: Mapping,
        dtype: DataType = DataType.HALF,
        spec_config: Optional["DecodingBaseConfig"] = None,
        layer_mask: Optional[List[bool]] = None,
        max_num_tokens: int = 8192,
        model_config: Optional[ModelConfig] = None,
        max_beam_width: int = 1,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config=None,
        **kwargs,
    ) -> None:
        if sparse_attention_config is None:
            sparse_attention_config = kwargs.pop("sparse_attn_config", None)
        if sparse_attention_config is None and model_config is not None:
            sparse_attention_config = model_config.sparse_attention_config
        if sparse_attention_config is None:
            raise ValueError("sparse_attention_config is required for DSA cache")
        sparse_params = sparse_attention_config.to_sparse_params(
            pretrained_config=pretrained_config
        )
        if not isinstance(sparse_params, DSAParams):
            raise ValueError("DSA cache requires DSA sparse parameters")

        self.quant_block_size = 128
        self.index_head_dim = sparse_params.index_head_dim
        self.use_fp4 = sparse_params.indexer_k_dtype == "fp4"
        residual_config = (
            pretrained_config
            if pretrained_config is not None
            else getattr(model_config, "pretrained_config", None)
        )
        rope_head_dim = int(getattr(residual_config, "qk_rope_head_dim", 0))
        self.mla_kv_cache_layout = (
            resolve_nvfp4_mla_kv_cache_layout(
                _get_nvfp4_mla_record_unsupported_reason(
                    head_dim, rope_head_dim, kv_cache_config, sparse_params.enable_kv_cache_offload
                ),
                mapping,
            )
            if dtype == DataType.NVFP4
            else None
        )
        self.mla_kv_cache_residual_dim = (
            get_nvfp4_mla_kv_cache_storage_extra_dim(rope_head_dim, self.mla_kv_cache_layout)
            if dtype == DataType.NVFP4
            else 0
        )
        if self.mla_kv_cache_residual_dim % 16 != 0:
            raise ValueError(
                "NVFP4 MLA residual dimension must be divisible by 16, got "
                f"{self.mla_kv_cache_residual_dim}"
            )
        if self.mla_kv_cache_residual_dim > head_dim:
            raise ValueError(
                "NVFP4 MLA residual dimension cannot exceed the KV head dimension: "
                f"{self.mla_kv_cache_residual_dim} > {head_dim}"
            )
        self._unique_primary_pool: Optional[torch.Tensor] = None
        self.use_fp8_ds_mla, head_dim = _resolve_fp8_ds_mla_head_dim(
            kv_cache_config, tokens_per_block, head_dim, dtype
        )
        sparse_kv_offload_config = sparse_attention_config.get_kv_cache_offload_config()
        self._init_sparse_offload(
            enabled=sparse_kv_offload_config is not None, topk=sparse_params.index_topk
        )
        if sparse_kv_offload_config is not None:
            self._check_dsa_offload_support(dtype)

        from tensorrt_llm._torch.speculative import get_num_spec_layers

        total_num_layers = len(layer_mask) if layer_mask is not None else num_layers
        if spec_config is not None and layer_mask is None:
            total_num_layers += get_num_spec_layers(spec_config)
        self._indexer_k_cache_layer_mask = derive_indexer_k_cache_layer_mask(
            sparse_attention_config, pretrained_config, total_num_layers
        )
        self._selection_leader_cache: dict[int, int | None] | None = None

        if low_gpu_level_requested():
            # Level-mix with a low GPU level, direct read (off by default; the switch holds the mode that
            # runs): hold a small address range below the pools this manager is about to reserve, for the
            # scratch attention reads together with the level-0 pool.
            from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import reserve_scratch_range

            reserve_scratch_range()
        super().__init__(
            kv_cache_config,
            kv_cache_type,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            mapping=mapping,
            dtype=dtype,
            spec_config=spec_config,
            layer_mask=layer_mask,
            max_num_tokens=max_num_tokens,
            model_config=model_config,
            max_beam_width=max_beam_width,
            sparse_kv_offload_config=sparse_kv_offload_config,
            pretrained_config=pretrained_config,
            **kwargs,
        )
        if self.num_local_layers == 0:
            raise ValueError("DSA requires at least one local attention layer")
        self._sparse_offload_descriptors: dict[int, SparseOffloadLayerDescriptor] = {}
        self._sparse_latent_write_pools: dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._sparse_latent_nvfp4_arenas: dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        if self._enable_kv_cache_offload:
            self._sparse_offload_descriptors = self.get_sparse_offload_descriptors()
            self._initialize_sparse_arena_padding(self._sparse_offload_descriptors)
            self._sparse_latent_write_pools = {
                layer: self._latent_arena_pool_tensors(descriptor)
                for layer, descriptor in self._sparse_offload_descriptors.items()
            }
            if self.dtype == DataType.NVFP4:
                self._sparse_latent_nvfp4_arenas = self._latent_nvfp4_arena_views(
                    self._sparse_offload_descriptors
                )
        primary_converters = [
            self.impl.get_page_index_converter(local_layer_idx, Role.KEY)
            for local_layer_idx in range(self.num_local_layers)
        ]
        self._primary_pool_page_index_params = [
            (int(converter.scale), int(converter.layer_offset)) for converter in primary_converters
        ]
        local_indexer_mask = self.indexer_k_cache_local_layer_mask
        full_indexer_local_layers = [
            local_layer_idx
            for local_layer_idx, has_indexer in enumerate(local_indexer_mask)
            if has_indexer
        ]
        indexer_converters = [
            self.impl.get_page_index_converter(local_layer_idx, Role.INDEX_KEY)
            for local_layer_idx in full_indexer_local_layers
        ]
        if any(int(converter.expansion) != 1 for converter in indexer_converters):
            raise ValueError("DSA indexer K-cache does not support page expansion")
        # Each cache view starts at its SHARED base address, so the converter's
        # layer offset is already represented by the base pointer.
        self.indexer_k_cache_page_scale = (
            int(indexer_converters[0].scale) if indexer_converters else 1
        )
        if any(
            int(converter.scale) != self.indexer_k_cache_page_scale
            for converter in indexer_converters[1:]
        ):
            raise ValueError("DSA requires a uniform shared INDEX_KEY page mapping across layers")
        self.num_blocks = self.blocks_in_primary_pool
        self.indexer_k_cache_pool_per_layer = [
            self._get_indexer_k_cache_pool_data(local_layer_idx) if has_indexer else None
            for local_layer_idx, has_indexer in enumerate(local_indexer_mask)
        ]
        num_full = sum(local_indexer_mask)
        if num_full < self.num_local_layers:
            logger.info(
                f"[DSACacheManagerV2] Indexer k-cache: {num_full} of "
                f"{self.num_local_layers} local layers own an indexer k-cache."
            )

    @property
    def indexer_k_cache_local_layer_mask(self) -> list[bool]:
        """Project indexer ownership onto the wrapper's current local layers."""
        # The base wrapper may remove empty layers while building the cache.
        return [self._indexer_k_cache_layer_mask[layer_idx] for layer_idx in self.pp_layers]

    def get_primary_pool_page_index_params(self, local_layer_idx: int) -> Tuple[int, int]:
        """Return the formal V2 page scale and layer offset for sparse MLA."""
        return self._primary_pool_page_index_params[local_layer_idx]

    def _get_buffer_roles_for_layer(self, local_layer_idx: int) -> List[DataRole]:
        roles = super()._get_buffer_roles_for_layer(local_layer_idx)
        if self.mla_kv_cache_layout == NVFP4_MLA_RECORD_LAYOUT:
            # Records keep their block scales inline, so there is no scale pool.
            return [role for role in roles if role != Role.KEY_BLOCK_SCALE]
        return roles

    def _get_block_scale_role(self, role_a: DataRole, layer_id: int) -> Optional[DataRole]:
        if self.mla_kv_cache_layout == NVFP4_MLA_RECORD_LAYOUT:
            return None
        return super()._get_block_scale_role(role_a, layer_id)

    def page_table_spec(self) -> PageTableSpec:
        """Pages carrying their own scales are quantized as ``"fp8_ds_mla"``."""
        spec = super().page_table_spec()
        return replace(spec, quant_mode="fp8_ds_mla" if self.use_fp8_ds_mla else spec.quant_mode)

    def _extra_buffers_per_layer(self, *, tokens_per_block: int) -> dict[int, List[BufferConfig]]:
        return {
            local_layer_idx: [
                BufferConfig(
                    role=Role.INDEX_KEY,
                    size=self.get_layer_bytes_per_token(local_layer_idx, Role.INDEX_KEY)
                    * tokens_per_block,
                )
            ]
            for local_layer_idx, has_indexer in enumerate(self.indexer_k_cache_local_layer_mask)
            if has_indexer
        }

    @property
    def blocks_in_primary_pool(self) -> int:
        """Return the physical slot count rather than the V2 page bound."""
        converter = self.impl.get_page_index_converter(0, Role.KEY)
        page_upper = self.impl.get_page_index_upper_bound(0, Role.KEY)
        expansion = int(converter.expansion)
        assert page_upper % expansion == 0
        num_pages_with_offset = page_upper // expansion + int(converter.layer_offset)
        scale = int(converter.scale)
        assert num_pages_with_offset % scale == 0
        return num_pages_with_offset // scale

    def _get_indexer_k_cache_pool_data(self, local_layer_idx: int) -> torch.Tensor:
        """Return a contiguous shared-page view for one indexer K-cache."""
        address = self.impl.get_mem_pool_base_address(
            local_layer_idx, Role.INDEX_KEY, PageIndexMode.SHARED
        )
        page_upper = self.impl.get_page_index_upper_bound(local_layer_idx, Role.INDEX_KEY)
        flat_page_size = self.tokens_per_block * self.get_layer_bytes_per_token(
            local_layer_idx, Role.INDEX_KEY
        )
        return convert_to_torch_tensor(
            TensorWrapper(address, torch.uint8, [page_upper, flat_page_size])
        )

    def get_indexer_k_cache_buffers(self, layer_idx: int) -> torch.Tensor:
        """Return the page-indexed indexer K-cache view for a global layer."""
        layer_offset = self.layer_offsets[layer_idx]
        pool = self.indexer_k_cache_pool_per_layer[layer_offset]
        assert pool is not None, (
            f"Layer {layer_idx} is a shared-indexer layer and owns no indexer "
            f"k-cache; only full-indexer layers may access it."
        )
        per_token_size = self.get_layer_bytes_per_token(layer_offset, Role.INDEX_KEY)
        return pool.view(pool.shape[0], self.tokens_per_block, 1, per_token_size)

    def get_pool_block_indices(
        self,
        num_seqs: int,
        *,
        request_ids: Optional[List[int]] = None,
        num_contexts: int = 0,
        beam_width: int = 1,
    ) -> torch.Tensor:
        """Read V2 stable slots in current-batch order as physical block IDs."""
        if request_ids is None:
            raise ValueError("DSACacheManagerV2 requires request_ids to map stable slots")
        if len(request_ids) != num_seqs:
            raise ValueError(f"Expected {num_seqs} request IDs, got {len(request_ids)}")
        copy_idx = self.index_mapper.get_copy_index(list(request_ids), num_contexts, beam_width)
        copy_idx = copy_idx.to(device="cpu", dtype=torch.long)
        block_indices = self.host_kv_cache_block_offsets[0, copy_idx, 0, :]
        return block_indices.clamp(min=0, max=self.num_blocks - 1).to(torch.int32)

    def get_unique_primary_pool(self) -> torch.Tensor:
        """Return the uniform MLA K pool in the V1-compatible layout."""
        if self._unique_primary_pool is not None:
            return self._unique_primary_pool
        if self._enable_kv_cache_offload:
            raise RuntimeError(
                "With KV cache offload the MLA latent's pages are host memory; attention "
                "reads it through the sparse cache arena"
            )
        if self.num_local_layers == 0:
            raise ValueError("DSA requires at least one local attention layer")
        if self.kv_factor != 1:
            raise ValueError("DSA requires a SELFKONLY KV cache")

        first_head_dim = self.head_dim_per_layer[0]
        first_num_heads = self.num_kv_heads_per_layer[0]
        if any(head_dim != first_head_dim for head_dim in self.head_dim_per_layer):
            raise ValueError("DSA requires a uniform KV head dimension")
        if any(num_heads != first_num_heads for num_heads in self.num_kv_heads_per_layer):
            raise ValueError("DSA requires a uniform KV head count")

        first_converter = self.impl.get_page_index_converter(0, Role.KEY)
        if int(first_converter.expansion) != 1:
            raise ValueError("DSA MLA K-cache does not support page expansion")
        if int(first_converter.layer_offset) != 0:
            raise ValueError("The first DSA layer must start at pool offset 0")
        if int(first_converter.scale) != self.num_local_layers:
            raise ValueError("DSA requires one uniformly coalesced K page per local layer")

        page_stride = self.impl.get_page_stride(0, Role.KEY)
        base_address = self.impl.get_mem_pool_base_address(0, Role.KEY, PageIndexMode.SHARED)
        for local_layer_idx in range(1, self.num_local_layers):
            converter = self.impl.get_page_index_converter(local_layer_idx, Role.KEY)
            if int(converter.scale) != int(first_converter.scale) or int(converter.expansion) != 1:
                raise ValueError("DSA requires a uniform page-index mapping across layers")
            if int(converter.layer_offset) != local_layer_idx:
                raise ValueError("DSA requires K pages to follow local-layer order")
            address = self.impl.get_mem_pool_base_address(
                local_layer_idx, Role.KEY, PageIndexMode.SHARED
            )
            expected_address = base_address + int(converter.layer_offset) * page_stride
            if int(address) != int(expected_address):
                raise ValueError("DSA requires contiguous per-layer K pages in each slot")

        element_per_container = 2 if self.dtype == DataType.NVFP4 else 1
        dtype = torch.int8 if self.dtype == DataType.NVFP4 else self.dtype
        storage_head_dim = first_head_dim + self.mla_kv_cache_residual_dim
        elements_per_layer = (
            self.tokens_per_block * first_num_heads * storage_head_dim // element_per_container
        )
        shape = [
            self.blocks_in_primary_pool,
            self.num_local_layers,
            1,
            elements_per_layer,
        ]
        self._unique_primary_pool = convert_to_torch_tensor(
            TensorWrapper(base_address, dtype, shape)
        )
        return self._unique_primary_pool

    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: DataRole) -> int:
        if data_role == Role.INDEX_KEY:
            return _get_indexer_k_cache_bytes_per_token(
                self.index_head_dim, self.quant_block_size, self.use_fp4
            )
        cache_bytes = super().get_layer_bytes_per_token(local_layer_idx, data_role)
        if self.mla_kv_cache_layout == NVFP4_MLA_RECORD_LAYOUT:
            if data_role in (Role.KEY, Role.ALL):
                cache_bytes = (
                    super().get_layer_bytes_per_token(local_layer_idx, Role.KEY)
                    + self.mla_kv_cache_residual_dim // 2
                )
            elif data_role == Role.KEY_BLOCK_SCALE:
                cache_bytes = 0
        elif self.dtype == DataType.NVFP4 and self.mla_kv_cache_residual_dim > 0:
            if data_role == Role.KEY:
                cache_bytes += self.mla_kv_cache_residual_dim // 2
            elif data_role == Role.KEY_BLOCK_SCALE:
                cache_bytes += self.mla_kv_cache_residual_dim // 16
            elif data_role == Role.ALL:
                cache_bytes += self.mla_kv_cache_residual_dim // 2
                cache_bytes += self.mla_kv_cache_residual_dim // 16
        if data_role == Role.ALL and self._sparse_kv_offload is not None:
            # Role.ALL is what the device estimators count; the latent's pages
            # are host memory.
            for role in self._sparse_latent_roles():
                cache_bytes -= self.get_layer_bytes_per_token(local_layer_idx, role)
        if (
            data_role == Role.ALL
            and self._indexer_k_cache_layer_mask[self.pp_layers[local_layer_idx]]
        ):
            cache_bytes += self.get_layer_bytes_per_token(local_layer_idx, Role.INDEX_KEY)
        return cache_bytes

    def _check_dsa_offload_support(self, dtype: DataType) -> None:
        """Refuse offload on the paths that have no arena read or write yet.

        The GPU is checked first: elsewhere it decides which KV cache dtypes are
        allowed at all, so a dtype error on an unsupported GPU would mislead.
        """
        if not is_sm_100f():
            raise NotImplementedError(
                "DSA KV cache offload reads the latent through the trtllm-gen sparse MLA "
                f"kernels, which run on the SM100 family only; this GPU is SM{get_sm_version()}."
            )
        if self.use_fp8_ds_mla:
            raise NotImplementedError(
                "DSA KV cache offload does not support kv_cache_config.dtype='fp8_ds_mla'."
            )
        if dtype not in (DataType.FP8, DataType.BF16, DataType.NVFP4):
            raise NotImplementedError(
                f"DSA KV cache offload supports an FP8, BF16 or NVFP4 MLA latent, got {dtype}."
            )
        if self._sparse_offload_topk is None or self._sparse_offload_topk <= 0:
            raise ValueError("DSA KV cache offload requires a positive index_topk")

    def _sparse_latent_roles(self) -> Tuple[DataRole, ...]:
        """The latent buffers offload keeps in host memory: data, and NVFP4 block scales."""
        if self.dtype == DataType.NVFP4:
            return (Role.KEY, Role.KEY_BLOCK_SCALE)
        return (Role.KEY,)

    def _selection_leaders(self) -> dict[int, int | None]:
        """Per model layer, the model layer whose indexer selects for it.

        A group is a run of local layers starting at one that owns an indexer;
        the layers after it reuse its top-k, so the whole run is handed one
        selection and shares one resident set in the cache. ``None`` where the
        run holds a single layer, which is every layer of a model with no
        indexer sharing -- a layer that selects for itself never shares.

        Keyed and valued by model layer, because the local numbering is compacted
        after the cache config is built and this answer has to be the same on both
        sides of that. Computed once for the same reason.
        """
        if self._selection_leader_cache is None:
            leader_of: dict[int, int | None] = {}
            leader = self.pp_layers[0]
            for local, layer in enumerate(self.pp_layers):
                # The first layer leads whether or not the mask says it owns an
                # indexer: a run has to start somewhere, and
                # derive_indexer_k_cache_layer_mask already forces layer 0 to be full.
                if self._indexer_k_cache_layer_mask[layer] or local == 0:
                    leader = layer
                leader_of[layer] = leader
            members = Counter(leader_of.values())
            self._selection_leader_cache = {
                layer: leader if members[leader] > 1 else None
                for layer, leader in leader_of.items()
            }
        return self._selection_leader_cache

    def _build_cache_config(self, config: KVCacheManagerConfigPy) -> KVCacheManagerConfigPy:
        """With offload, give every layer's MLA latent host-backed history and a GPU cache."""
        if self._sparse_kv_offload is None:
            return config
        # Named by the leading local layer, so the layers of one indexer resolve once
        # between them. An unshared layer names nothing and keeps a row to itself.
        leaders = self._selection_leaders()

        def selection_id(local_layer_idx: int) -> int | None:
            leader = leaders[self.pp_layers[local_layer_idx]]
            # Negated so the id cannot land in the runtime's layer-id space, where an
            # unset id reads as the layer's own and a leading model layer's number may
            # well be some other layer's local one. The id only has to be equal within
            # a group and distinct between them; it is not a layer reference.
            return None if leader is None else -(leader + 1)

        def cache_for(local_layer_idx: int):
            return sparse_cache_config(
                num_selected_units=self._sparse_offload_topk,
                unit_tokens=DSA_SPARSE_UNIT_TOKENS,
                tokens_per_block=self.tokens_per_block,
                gpu_cache_factor=self._sparse_kv_offload.gpu_cache_factor,
                selection_id=selection_id(local_layer_idx),
            )

        sparse_roles = self._sparse_latent_roles()
        layers = []
        for layer in config.layers:
            if not isinstance(layer, AttentionLayerConfig):
                layers.append(layer)
                continue
            # A sparse buffer's size is still a whole page; the layer's sparse_cache
            # divides it into one-token units of the single-head latent.
            buffers = [
                BufferConfig(role=buffer.role, size=buffer.size, is_sparse=True)
                if buffer.role in sparse_roles
                else buffer
                for buffer in layer.buffers
            ]
            layers.append(
                AttentionLayerConfig(
                    layer_id=layer.layer_id,
                    buffers=buffers,
                    sliding_window_size=layer.sliding_window_size,
                    num_sink_tokens=layer.num_sink_tokens,
                    sparse_cache=cache_for(int(layer.layer_id)),
                )
            )
        return replace(config, layers=layers)

    def get_sparse_offload_descriptors(self) -> dict[int, SparseOffloadLayerDescriptor]:
        """Describe each local layer's MLA latent arena, by global layer index."""
        if not self._enable_kv_cache_offload:
            raise ValueError("Sparse offload metadata requires an offload-enabled cache manager")
        if self.mixed_precision_high_dtype is not None:
            raise NotImplementedError(
                "DSA KV cache offload does not support mixed-precision KV cache: the arena "
                "path would read every row from the NVFP4 latent without the high-precision rows"
            )
        layout = self._sparse_arena_layout()
        leaders = self._selection_leaders()
        return {
            layer: self._build_sparse_offload_descriptor(
                layout,
                self.layer_offsets[layer],
                Role.KEY,
                unit_tokens=DSA_SPARSE_UNIT_TOKENS,
                scale_role=Role.KEY_BLOCK_SCALE if self.dtype == DataType.NVFP4 else None,
                selection_owner=leaders[layer],
                name=f"Layer {layer}",
            )
            for layer in self.pp_layers
        }

    def _latent_arena_pool_tensors(
        self, descriptor: SparseOffloadLayerDescriptor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return a one-pool view of a layer's latent arena for the MLA cache writer.

        The writer addresses its cache through host pool pointers [pool, 2] and a
        layer-to-pool mapping [layer, 2]. Pool 0 starts at the arena base, so a
        one-token page whose block offset is the write row lands in that row.
        NVFP4 pointers are [pool, 2, 2], data then block scales; the scales'
        arena pairs its rows with the data's, so the same row addresses both.
        """
        data_base = descriptor.arena_base_addresses[descriptor.data_buffer_index]
        if descriptor.scale_buffer_index is None:
            pointers = [[data_base, 0]]
        else:
            scale_base = descriptor.arena_base_addresses[descriptor.scale_buffer_index]
            pointers = [[[data_base, scale_base], [0, 0]]]
        pool_pointers = torch.tensor(pointers, dtype=torch.int64, device="cpu")
        pool_mapping = torch.zeros((1, 2), dtype=torch.int32, device="cpu")
        return pool_pointers, pool_mapping

    def get_sparse_latent_write_pool(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the host pool pointers and mapping that address a layer's latent arena."""
        return self._sparse_latent_write_pools[layer_idx]

    def _latent_nvfp4_arena_views(
        self, descriptors: dict[int, SparseOffloadLayerDescriptor]
    ) -> dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        """View each layer's NVFP4 latent arenas as the rows the NVFP4 gather reads.

        Data views are packed bytes [rows, 1, data bytes] and scale views E4M3
        [rows, 1, scale bytes], where a row is one token's unit and an arena row
        index addresses it. All layers' buffers of one pool share its region,
        and so its view.
        """
        views: dict[int, torch.Tensor] = {}

        def view(
            descriptor: SparseOffloadLayerDescriptor,
            index: int,
            dtype: torch.dtype,
            row_bytes: int,
        ) -> torch.Tensor:
            base = descriptor.arena_base_addresses[index]
            if base not in views:
                rows = descriptor.arena_row_counts[index]
                views[base] = convert_to_torch_tensor(
                    TensorWrapper(base, dtype, (rows, 1, row_bytes))
                )
            return views[base]

        arenas = {}
        for layer, descriptor in descriptors.items():
            local_layer_idx = self.layer_offsets[layer]
            arenas[layer] = (
                view(
                    descriptor,
                    descriptor.data_buffer_index,
                    torch.uint8,
                    self.get_layer_bytes_per_token(local_layer_idx, Role.KEY),
                ),
                view(
                    descriptor,
                    descriptor.scale_buffer_index,
                    torch.float8_e4m3fn,
                    self.get_layer_bytes_per_token(local_layer_idx, Role.KEY_BLOCK_SCALE),
                ),
            )
        return arenas

    def get_sparse_latent_nvfp4_arenas(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return a layer's NVFP4 latent data and block-scale arena views, indexed by arena row."""
        return self._sparse_latent_nvfp4_arenas[layer_idx]

    def _sparse_offload_nvfp4_head_dim(self) -> Optional[int]:
        return self.head_dim if self.dtype == DataType.NVFP4 else None

    def get_sparse_offload_scratch_bytes(self, config: KVCacheManagerConfigPy) -> int:
        """Count the offload state, the latent writer's one-token page table and the
        indices the sparse attention reads.

        Per Batch row, the page table holds a K and a V offset and the write slots
        one entry, since an offloading step has one query token per request, and the
        attention reads ``topk`` merged indices. Both metadata copies hold them.
        """
        scratch = super().get_sparse_offload_scratch_bytes(config)
        if scratch:
            writer_entries = 3 * self.max_batch_size
            attn_index_entries = self.max_batch_size * self._sparse_offload_topk
            scratch += (
                SPARSE_OFFLOAD_STATE_COPIES
                * (writer_entries + attn_index_entries)
                * torch.int32.itemsize
            )
        return scratch

    def get_cache_bytes_per_token(self) -> int:
        return sum(
            self.get_layer_bytes_per_token(local_layer_idx, Role.ALL)
            for local_layer_idx in range(self.num_local_layers)
        )

    @staticmethod
    def get_cache_size_per_token(
        model_config: ModelConfig,
        mapping: Mapping,
        num_layers: Optional[int] = None,
        **kwargs,
    ):
        sparse_attention_config = model_config.sparse_attention_config
        if (
            sparse_attention_config is not None
            and sparse_attention_config.get_kv_cache_offload_config() is not None
        ):
            # The latent's history lives in host memory; only the indexer K-cache
            # takes device bytes per token.
            return _get_full_indexer_cache_size_per_token(model_config, mapping, num_layers)
        cache_bytes = DSACacheManager.get_cache_size_per_token(
            model_config, mapping, num_layers=num_layers, **kwargs
        )
        quant_config = model_config.quant_config
        if quant_config is not None and quant_config.quant_mode.has_fp4_kv_cache():
            config = model_config.pretrained_config
            rope_head_dim = int(getattr(config, "qk_rope_head_dim", 0))
            head_dim = int(getattr(config, "kv_lora_rank", 0)) + rope_head_dim
            # The cache manager settles the layout from the same facts; offload returned above.
            layout = resolve_nvfp4_mla_kv_cache_layout(
                _get_nvfp4_mla_record_unsupported_reason(
                    head_dim, rope_head_dim, kwargs.get("kv_cache_config"), False
                ),
                mapping,
            )
            residual_dim = get_nvfp4_mla_kv_cache_storage_extra_dim(rope_head_dim, layout)
            num_attention_layers = KVCacheManager._resolve_num_attention_layers(
                model_config, mapping, num_layers
            )
            if layout == NVFP4_MLA_RECORD_LAYOUT:
                # The record carries its block scales inline instead of in a scale pool.
                cache_bytes += num_attention_layers * (residual_dim // 2 - math.ceil(head_dim / 16))
            else:
                cache_bytes += num_attention_layers * (
                    residual_dim // 2 + math.ceil(residual_dim / 16)
                )
        return cache_bytes

    def shutdown(self) -> None:
        self.indexer_k_cache_pool_per_layer = []
        self._unique_primary_pool = None
        super().shutdown()


def is_dsa_cache_manager(cache_manager: object) -> bool:
    """Return whether a manager uses native DSA indexer page mapping; a hybrid V2 manager
    opts in with ``provides_dsa_indexer_k_cache = True``."""
    return isinstance(cache_manager, (DSACacheManager, DSACacheManagerV2)) or (
        isinstance(cache_manager, KVCacheManagerV2)
        and hasattr(cache_manager, "provides_dsa_indexer_k_cache")
        and cache_manager.provides_dsa_indexer_k_cache is True
    )
