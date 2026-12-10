# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict
from dataclasses import replace
from math import ceil, gcd
from typing import Dict, Iterable, List, Optional, Tuple

import torch

from tensorrt_llm._torch.pyexecutor import llm_request
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    _GUARD_PAGE_REQUEST_ID,
    _RESERVED_REQUEST_IDS,
    GPU_LEVEL,
    KVCacheManagerV2,
    _copy_based_rebalancing_flags,
    _fill_kv_pages,
    _get_generation_kv_capacity,
    get_scratch_entry,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import ByHead, PageTableSpec
from tensorrt_llm._torch.pyexecutor.kv_cache.sparse_offload_memory import sparse_cache_config
from tensorrt_llm._torch.pyexecutor.resource_manager import scan_kv_buffer_for_invalid_values
from tensorrt_llm._utils import (
    TensorWrapper,
    convert_to_torch_tensor,
    get_size_in_bytes,
    get_sm_version,
    nvtx_range_debug,
    prefer_pinned,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
from tensorrt_llm.llmapi.llm_args import DeepSeekV4SparseAttentionConfig, KvCacheConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.math_utils import ceil_div
from tensorrt_llm.runtime import ModelConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    BAD_PAGE_INDEX,
    AttentionLayerConfig,
    BatchDesc,
    BufferConfig,
    DataRole,
    HalfOpenRange,
    KVCacheDesc,
    LayerId,
    PageIndexMode,
    SparseCacheConfig,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManagerConfig as KVCacheManagerConfigPy

from ..offload import SparseOffloadCacheMixin, SparseOffloadLayerDescriptor, SparseOffloadState
from .compressor import KVCacheDtype, get_nvfp4_compress_residual_dim
from .params import (
    DEEPSEEK_V4_NON_SLIDING_ATTENTION,
    DEEPSEEK_V4_SLIDING_ATTENTION,
    DEEPSEEK_V4_SPARSE_RATIO,
    DeepseekV4AttentionType,
    compress_ratio_has_attention,
    is_overlap_compressor,
)

COMPRESS_BLOCK_SCALE_ROLE = DataRole("deepseek_v4_compress_block_scale")
_ATTENTION_TYPE_ROLES = frozenset(str(t.role) for t in DeepseekV4AttentionType)
KV_CACHE_COPY_ALIGNMENT = 16
NVFP4_VECTOR_SIZE = 16


def get_attn_dim(
    head_dim: int, index_head_dim: int, compress_ratio: int, attn_type: DeepseekV4AttentionType
) -> int:
    state_factor = 2 if is_overlap_compressor(compress_ratio) else 1
    if attn_type == DeepseekV4AttentionType.SWA:
        return head_dim
    if attn_type == DeepseekV4AttentionType.COMPRESS:
        return head_dim
    if attn_type == DeepseekV4AttentionType.COMPRESSOR_KV:
        return state_factor * head_dim
    if attn_type == DeepseekV4AttentionType.COMPRESSOR_SCORE:
        return state_factor * head_dim
    if attn_type == DeepseekV4AttentionType.INDEXER_COMPRESS:
        return index_head_dim
    if attn_type == DeepseekV4AttentionType.INDEXER_COMPRESSOR_KV:
        return state_factor * index_head_dim
    if attn_type == DeepseekV4AttentionType.INDEXER_COMPRESSOR_SCORE:
        return state_factor * index_head_dim
    raise ValueError(f"Unsupported DeepSeek-V4 attention type: {attn_type}")


def get_token_bytes(
    head_dim: int,
    index_head_dim: int,
    compress_ratio: int,
    attn_type: DeepseekV4AttentionType,
    has_fp8_kv_cache: bool,
    indexer_k_dtype: str = "fp8",
    use_fp8_ds_mla: bool = False,
    has_nvfp4_compress: bool = False,
    nvfp4_residual_dim: int | None = None,
) -> int:
    if not compress_ratio_has_attention(compress_ratio, attn_type):
        raise ValueError(
            f"Layer with compress ratio {compress_ratio} does not have attention type {attn_type}"
        )

    if use_fp8_ds_mla and attn_type in (
        DeepseekV4AttentionType.SWA,
        DeepseekV4AttentionType.COMPRESS,
    ):
        from . import footer_scale_kv

        if head_dim != footer_scale_kv.DIM_NOPE + footer_scale_kv.DIM_ROPE:
            raise ValueError(
                f"footer-scale KV layout requires head_dim "
                f"{footer_scale_kv.DIM_NOPE + footer_scale_kv.DIM_ROPE}, got {head_dim}"
            )
        return footer_scale_kv.TOKEN_BYTES

    attn_dim = get_attn_dim(head_dim, index_head_dim, compress_ratio, attn_type)

    dtype_bytes = 1 if has_fp8_kv_cache else 2
    # (indexer) compressor kv and score always use float32
    if attn_type in [
        DeepseekV4AttentionType.COMPRESSOR_KV,
        DeepseekV4AttentionType.COMPRESSOR_SCORE,
        DeepseekV4AttentionType.INDEXER_COMPRESSOR_KV,
        DeepseekV4AttentionType.INDEXER_COMPRESSOR_SCORE,
    ]:
        dtype_bytes = 4  # (indexer) compressor kv and score use float32
    # Indexer cache always packs data + per-block scales into one row.  Only
    # the two indexer presets ("fp8" blockwise / "fp4" mxfp4) are valid
    # here — bf16 / fp8_pertensor are reserved for the main-attention
    # compressor.
    if attn_type == DeepseekV4AttentionType.INDEXER_COMPRESS:
        if indexer_k_dtype == "fp8":
            return attn_dim + index_head_dim // 128 * 4
        if indexer_k_dtype == "fp4":
            return index_head_dim // 2 + index_head_dim // 32
        raise ValueError(
            f"Unsupported indexer_k_dtype {indexer_k_dtype!r}; expected 'fp8' or 'fp4'."
        )

    if attn_type == DeepseekV4AttentionType.COMPRESS and has_nvfp4_compress:
        if nvfp4_residual_dim is None:
            nvfp4_residual_dim = get_nvfp4_compress_residual_dim()
        storage_dim = attn_dim + nvfp4_residual_dim
        return storage_dim // 2 + storage_dim // NVFP4_VECTOR_SIZE

    return attn_dim * dtype_bytes


def _estimate_non_sliding_attn_size_per_token(
    head_dim: int,
    index_head_dim: int,
    compress_ratios: List[int],
    has_fp8_kv_cache,
    indexer_k_dtype: str = "fp8",
    use_fp8_ds_mla: bool = False,
    has_nvfp4_compress: bool = False,
    nvfp4_residual_dim: int | None = None,
    offload_sparse_history: bool = False,
) -> float:
    """Return the GPU bytes per token of compressed-layer history.

    With ``offload_sparse_history``, size a worker that offloads ratio-4
    history: leave out the offloaded rows and count the rest at their exact
    bytes per token instead of rounding each down to whole bytes.
    """
    total_bytes = 0
    for compress_ratio in compress_ratios:
        for attn_type in DEEPSEEK_V4_NON_SLIDING_ATTENTION:
            if (
                offload_sparse_history
                and compress_ratio == DEEPSEEK_V4_SPARSE_RATIO
                and attn_type == DeepseekV4AttentionType.COMPRESS
            ):
                # Offloaded history lives in host memory.
                continue
            if compress_ratio_has_attention(compress_ratio, attn_type):
                total_bytes += _get_attn_bytes_per_token(
                    head_dim,
                    index_head_dim,
                    compress_ratio,
                    attn_type,
                    has_fp8_kv_cache,
                    indexer_k_dtype=indexer_k_dtype,
                    use_fp8_ds_mla=use_fp8_ds_mla,
                    has_nvfp4_compress=has_nvfp4_compress,
                    nvfp4_residual_dim=nvfp4_residual_dim,
                    exact=offload_sparse_history,
                )
    return total_bytes


def _estimate_swa_cache_size(
    head_dim: int,
    index_head_dim: int,
    compress_ratios: List[int],
    has_fp8_kv_cache,
    tokens_per_block: int,
    swa_window_size: int | None,
    *,
    context: bool,
    scratch: bool,
    indexer_k_dtype: str = "fp8",
    use_fp8_ds_mla: bool = False,
    generation_capacity_headroom: int | None = None,
) -> Tuple[int, int]:
    """Return the sliding-window bytes per token and per request.

    By default a window costs one page per ``tokens_per_block`` tokens of
    window. With ``generation_capacity_headroom``, the tokens a generation step
    reserves above history, it costs the most pages its live interval touches
    at any page offset, which is what the cache manager holds.
    """
    tokens_per_block = int(tokens_per_block)
    size_per_token = 0
    size_per_request = 0
    scratch_keys = set()
    for compress_ratio in compress_ratios:
        for attn_type in DEEPSEEK_V4_SLIDING_ATTENTION:
            if not compress_ratio_has_attention(compress_ratio, attn_type):
                continue
            if attn_type == DeepseekV4AttentionType.SWA:
                if swa_window_size is None:
                    continue
                window_size = swa_window_size
            else:
                state_factor = 2 if is_overlap_compressor(compress_ratio) else 1
                window_size = state_factor * compress_ratio
            if window_size <= 0:
                continue
            if generation_capacity_headroom is None:
                window_pages = ceil_div(int(window_size), tokens_per_block)
            else:
                # The live interval spans window + headroom - 1 tokens.
                window_pages = (
                    ceil_div(int(window_size) + generation_capacity_headroom - 2, tokens_per_block)
                    + 1
                )
            window_tokens = window_pages * tokens_per_block
            token_bytes = _get_attn_bytes_per_token(
                head_dim,
                index_head_dim,
                compress_ratio,
                attn_type,
                has_fp8_kv_cache,
                indexer_k_dtype=indexer_k_dtype,
                use_fp8_ds_mla=use_fp8_ds_mla,
            )
            if not context:
                size_per_request += window_tokens * token_bytes
            elif not scratch:
                size_per_token += token_bytes
            else:
                scratch_key = (attn_type, compress_ratio)
                if scratch_key in scratch_keys:
                    size_per_request += window_tokens * token_bytes
                else:
                    scratch_keys.add(scratch_key)
                    size_per_token += token_bytes
    return size_per_token, size_per_request


def _get_attn_bytes_per_token(
    head_dim: int,
    index_head_dim: int,
    compress_ratio: int,
    attn_type: DeepseekV4AttentionType,
    has_fp8_kv_cache: bool,
    indexer_k_dtype: str = "fp8",
    use_fp8_ds_mla: bool = False,
    has_nvfp4_compress: bool = False,
    nvfp4_residual_dim: int | None = None,
    exact: bool = False,
) -> float:
    """Return the bytes one token adds to a buffer.

    A compressed row covers ``compress_ratio`` tokens, so its bytes are divided
    among them: rounded down to whole bytes, or exactly when ``exact`` is set.
    """
    token_bytes = get_token_bytes(
        head_dim,
        index_head_dim,
        compress_ratio,
        attn_type,
        has_fp8_kv_cache,
        indexer_k_dtype=indexer_k_dtype,
        use_fp8_ds_mla=use_fp8_ds_mla,
        has_nvfp4_compress=has_nvfp4_compress,
        nvfp4_residual_dim=nvfp4_residual_dim,
    )
    if attn_type in [DeepseekV4AttentionType.COMPRESS, DeepseekV4AttentionType.INDEXER_COMPRESS]:
        if exact:
            return token_bytes / compress_ratio
        token_bytes //= compress_ratio
    return token_bytes


def _padded_bindings(bindings: torch.Tensor) -> torch.Tensor:
    """A bound pool's bindings framed by BAD_PAGE_INDEX on both sides, for _translate_page_indices."""
    bad = torch.full((1,), BAD_PAGE_INDEX, dtype=bindings.dtype, device=bindings.device)
    return torch.cat([bad, bindings, bad])


def _translate_page_indices(base: torch.Tensor, padded_bindings: torch.Tensor) -> torch.Tensor:
    """Base page indices to a bound pool's own ids (copy-based rebalancing with several pools in a
    pool group), through _padded_bindings(bindings). Bad or out-of-range indices become
    BAD_PAGE_INDEX: a negative index lands on the leading pad, one past the bindings on the
    trailing pad. One gather, no temporaries the size of ``base`` beyond its index."""
    idx = (base + 1).clamp_(0, padded_bindings.numel() - 1)
    return padded_bindings.index_select(0, idx.flatten()).view_as(base)


def _get_index_mode(attn_type: DeepseekV4AttentionType) -> PageIndexMode:
    if attn_type in DEEPSEEK_V4_SLIDING_ATTENTION:
        return PageIndexMode.PER_LAYER
    else:
        return PageIndexMode.SHARED


class DeepseekV4CacheManager(SparseOffloadCacheMixin, KVCacheManagerV2):
    _supports_reuse_match_backoff = False
    _supports_draft_reuse_match_backoff = False
    # Page tables of bound pools are translated in _init_page_index_bindings /
    # _refresh_page_index_bindings.
    _translates_bound_pools = True

    # This tensor is for compatibility with AttentionOp, it only contains swa attention.
    # kv_cache_pool_pointers contains one virtual attention-op pool per local
    # SWA layer, shape: [num_local_layers, 2]. The second column is always 0.
    kv_cache_pool_pointers: torch.Tensor
    # This tensor is for compatibility with AttentionOp, it only contains swa attention.
    # kv_cache_pool_mapping contains pool id and layer offset for each layer's swa attention,
    # shape: [num_local_layers, 2]
    kv_cache_pool_mapping: torch.Tensor
    # The block size of the (indexer) compressed cache.
    # For other attention types, block size is tokens_per_block.
    compressed_block_sizes: List[int]

    def _get_typical_seq_len(self, kv_cache_config: KvCacheConfig) -> int:
        """Retain DeepSeek-V4's max-length pool-sizing model by default."""
        return (
            kv_cache_config.avg_seq_len
            if kv_cache_config.avg_seq_len is not None
            else self.max_seq_len
        )

    def __init__(
        self,
        kv_cache_config: KvCacheConfig,
        kv_cache_type: CacheTypeCpp,
        *,
        num_layers: int,
        num_kv_heads: int = 1,
        max_batch_size: int,
        max_beam_width: int = 1,
        tokens_per_block: int,
        max_seq_len: int,
        vocab_size: int,
        mapping: Mapping,
        dtype: DataType = DataType.BF16,
        compressor_dtype: DataType = DataType.FLOAT,
        sparse_attn_config: Optional[DeepSeekV4SparseAttentionConfig] = None,
        max_input_len: Optional[int] = None,
        max_num_tokens: Optional[int] = None,
        **kwargs,
    ) -> None:
        if sparse_attn_config is None:
            sparse_attn_config = kwargs.pop("sparse_attention_config", None)
        if sparse_attn_config is None and kwargs.get("model_config") is not None:
            sparse_attn_config = kwargs["model_config"].sparse_attention_config
        if sparse_attn_config is None:
            raise ValueError(
                "sparse_attn_config or sparse_attention_config is required "
                "for DeepseekV4CacheManager"
            )

        self._init_sparse_offload(
            enabled=sparse_attn_config.enable_kv_cache_offload,
            topk=sparse_attn_config.index_topk,
        )
        # The base manager checks what offload can honor before it sizes anything.
        sparse_kv_offload_config = sparse_attn_config.get_kv_cache_offload_config()

        # DeepSeek-V4 specific attributes initialization
        assert kv_cache_type == CacheTypeCpp.SELFKONLY, "DeepSeek-V4 only supports SELFKONLY"
        assert num_kv_heads == 1, "DeepSeek-V4 only supports num_kv_heads == 1"
        assert len(sparse_attn_config.compress_ratios) >= num_layers, (
            "The length of compress ratios must be >= the number of layers"
        )
        assert dtype in [DataType.BF16, DataType.FP8, DataType.NVFP4], (
            f"Unsupported dtype: {dtype}, only support BF16, FP8 and NVFP4"
        )
        assert compressor_dtype == DataType.FLOAT, (
            f"Unsupported compressor dtype: {compressor_dtype}, only support FP32/TF32"
        )

        assert tokens_per_block in [128, 256], (
            f"DeepseekV4CacheManager requires tokens_per_block in [128, 256], got {tokens_per_block}. "
            f"Set kv_cache_config.tokens_per_block to 128 or 256."
        )

        self.use_fp8_ds_mla = kv_cache_config.dtype == "fp8_ds_mla"
        sm_version = get_sm_version()
        if sm_version == 90 and not self.use_fp8_ds_mla:
            raise ValueError(
                "DeepSeek-V4 on Hopper requires kv_cache_config.dtype='fp8_ds_mla'; "
                f"got {kv_cache_config.dtype!r}."
            )
        if self.use_fp8_ds_mla and sm_version != 90 and tokens_per_block != 256:
            raise ValueError(
                "DeepSeek-V4 fp8_ds_mla KV cache requires tokens_per_block=256 "
                f"on SM{sm_version}, got {tokens_per_block}."
            )

        self.index_head_dim = sparse_attn_config.index_head_dim
        self._compress_ratios = sparse_attn_config.compress_ratios
        # When MTP is enabled, enlarge the sliding window sizes by
        # max_draft_len so that rewinding rejected draft tokens can still
        # reach the KV entries that would otherwise have been evicted by the
        # sliding-window policy.
        spec_config = kwargs.get("spec_config", None)
        self._max_draft_len = spec_config.max_draft_len if spec_config is not None else 0
        self._swa_window_size = sparse_attn_config.window_size
        self._compressor_dtype = compressor_dtype
        self._use_nvfp4_compress = dtype == DataType.NVFP4
        if self._use_nvfp4_compress and _copy_based_rebalancing_flags(kv_cache_config)[0]:
            # The NVFP4 COMPRESS gather reads data and block scales with one page index, which
            # needs both pools to share block ids (_assert_nvfp4_compress_pool_layout). Copy-based
            # rebalancing gives each pool of a group ids of its own. Refused here, before anything
            # is allocated, rather than by that check after the cache is built.
            raise ValueError(
                "DeepSeek-V4 with an NVFP4 KV cache does not support "
                "kv_cache_config.kv_pool_rebalance_config.copy_based_rebalancing: the NVFP4 "
                "COMPRESS kernels read data and block scales with one page index, but copy-based "
                "rebalancing gives the scale pools block ids of their own. Disable "
                "copy_based_rebalancing or use an FP8 KV cache."
            )
        self._nvfp4_residual_dim = get_nvfp4_compress_residual_dim()
        cache_dtype = DataType.FP8 if self._use_nvfp4_compress else dtype
        # If MTP is enabled, append compress ratios for MTP virtual layers.
        # MTP adds (max_draft_len - 1) extra layers that mirror the last real
        # layer's attention pattern.  Only NEW entries are appended; existing
        # per-layer ratios are never modified, so a real layer with ratio==1
        # stays SWA-only.
        if self._max_draft_len > 0:
            self._compress_ratios = self._compress_ratios + [self._compress_ratios[-1]] * (
                self._max_draft_len - 1
            )
        self.compressed_block_sizes = [tokens_per_block // ratio for ratio in self._compress_ratios]

        self._init_indexer_dtype(sparse_attn_config)

        self._max_input_len = max_input_len
        self._max_num_tokens = max_num_tokens

        # General initialization
        super().__init__(
            kv_cache_config,
            kv_cache_type,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            max_batch_size=max_batch_size,
            max_beam_width=max_beam_width,
            tokens_per_block=tokens_per_block,
            max_seq_len=max_seq_len,
            vocab_size=vocab_size,
            mapping=mapping,
            dtype=cache_dtype,
            max_num_tokens=max_num_tokens,
            sparse_kv_offload_config=sparse_kv_offload_config,
            **kwargs,
        )
        self.is_vswa = True  # DeepSeek-V4 must has VSWA

        # DeepSeek-V4 expects cache of all layers with the same attention type and compress ratio
        # to be in the same pool and have the same scale.
        self._assert_layer_pool_scale()
        self._assert_nvfp4_compress_pool_layout()
        self._sparse_arena_buffers: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
        if self._enable_kv_cache_offload:
            descriptors = self.get_sparse_offload_descriptors()
            self._initialize_sparse_arena_buffers(descriptors)
            self._initialize_sparse_arena_padding(descriptors)

        # For DeepSeek-V4 Attention, the base pointer for SWA pool
        # Use first PP layer instead of hardcoded 0 for pipeline parallelism.
        first_pp_layer = self.pp_layers[0]
        self.swa_pool_ptr = self.impl.get_mem_pool_base_address(
            self._layer_attn_to_layer_id[first_pp_layer, DeepseekV4AttentionType.SWA],
            DeepseekV4AttentionType.SWA.role,
            PageIndexMode.PER_LAYER,
        )

        self.compress_pool_ptrs = {}
        self.compress_scale_pool_ptrs = {}
        # Find first PP layer with each compress ratio for pool pointer lookup.
        pp_compress_ratios = [self._compress_ratios[layer] for layer in self.pp_layers]
        if 4 in pp_compress_ratios:  # indexer compressor
            first_layer_with_4 = self.pp_layers[pp_compress_ratios.index(4)]
            self.compress_pool_ptrs[4] = self.impl.get_mem_pool_base_address(
                self._layer_attn_to_layer_id[first_layer_with_4, DeepseekV4AttentionType.COMPRESS],
                DeepseekV4AttentionType.COMPRESS.role,
                PageIndexMode.SHARED,
            )
            if self._use_nvfp4_compress:
                self.compress_scale_pool_ptrs[4] = self.impl.get_mem_pool_base_address(
                    self._layer_attn_to_layer_id[
                        first_layer_with_4, DeepseekV4AttentionType.COMPRESS
                    ],
                    COMPRESS_BLOCK_SCALE_ROLE,
                    PageIndexMode.SHARED,
                )
        if 128 in pp_compress_ratios:  # compressor
            first_layer_with_128 = self.pp_layers[pp_compress_ratios.index(128)]
            self.compress_pool_ptrs[128] = self.impl.get_mem_pool_base_address(
                self._layer_attn_to_layer_id[
                    first_layer_with_128, DeepseekV4AttentionType.COMPRESS
                ],
                DeepseekV4AttentionType.COMPRESS.role,
                PageIndexMode.SHARED,
            )
            if self._use_nvfp4_compress:
                self.compress_scale_pool_ptrs[128] = self.impl.get_mem_pool_base_address(
                    self._layer_attn_to_layer_id[
                        first_layer_with_128, DeepseekV4AttentionType.COMPRESS
                    ],
                    COMPRESS_BLOCK_SCALE_ROLE,
                    PageIndexMode.SHARED,
                )

    @property
    def nvfp4_residual_dim(self) -> int:
        """Residual dimensions fixed when the NVFP4 cache is constructed."""
        return self._nvfp4_residual_dim if self._use_nvfp4_compress else 0

    def _assert_nvfp4_compress_pool_layout(self) -> None:
        if not self._use_nvfp4_compress:
            return
        for layer_idx in self.pp_layers:
            compress_ratio = self._compress_ratios[layer_idx]
            if self._enable_kv_cache_offload and compress_ratio == DEEPSEEK_V4_SPARSE_RATIO:
                # Arena geometry is validated when building the sparse descriptors;
                # the host page converters do not address the arena.
                continue
            if not compress_ratio_has_attention(compress_ratio, DeepseekV4AttentionType.COMPRESS):
                continue
            layer_id = self._layer_attn_to_layer_id[layer_idx, DeepseekV4AttentionType.COMPRESS]
            data_converter = self.impl.get_page_index_converter(
                layer_id, DeepseekV4AttentionType.COMPRESS.role
            )
            scale_converter = self.impl.get_page_index_converter(
                layer_id, COMPRESS_BLOCK_SCALE_ROLE
            )
            data_layout = (
                data_converter.scale,
                data_converter.expansion,
                data_converter.layer_offset,
            )
            scale_layout = (
                scale_converter.scale,
                scale_converter.expansion,
                scale_converter.layer_offset,
            )
            if data_layout != scale_layout:
                raise RuntimeError(
                    "NVFP4 COMPRESS data and scale buffers must use identical "
                    f"page-index conversion; got {data_layout} and {scale_layout}."
                )
            data_pages = self.impl.get_page_index_upper_bound(
                layer_id, DeepseekV4AttentionType.COMPRESS.role
            )
            scale_pages = self.impl.get_page_index_upper_bound(layer_id, COMPRESS_BLOCK_SCALE_ROLE)
            if data_pages != scale_pages:
                raise RuntimeError(
                    "NVFP4 COMPRESS data and scale buffers must have identical "
                    f"page capacity; got {data_pages} and {scale_pages}."
                )

    def _format_kv_cache_pool_lifecycle_entry(self, layer_id: LayerId, role: DataRole) -> str:
        layer_semantics = self._manager_layer_id_to_layer_attn.get((layer_id, role))
        if layer_semantics is None:
            return super()._format_kv_cache_pool_lifecycle_entry(layer_id, role)

        model_layer_idx, attn_type = layer_semantics
        return (
            f"deepseek_role={attn_type.name}, "
            f"compress_ratio={self._compress_ratios[model_layer_idx]}, "
            f"{super()._format_kv_cache_pool_lifecycle_entry(layer_id, role)}"
        )

    def get_buffers(self, layer_idx: int, attn_type: DeepseekV4AttentionType) -> torch.Tensor:
        """
        Get the buffers for a specific layer and attention type.

        Args:
            layer_idx: The layer index
            attn_type: The attention type

        Returns:
            The buffer tensor (shape: [num_blocks, tokens_per_block, attn_dim])
            For blockwise FP8 layers, shape is [num_blocks, tokens_per_block, attn_dim + scale_size]
            Sparse COMPRESS storage is device-mapped host memory and keeps the ordinary
            page shape, [num_blocks, compressed_block_size, dim_per_token]: a sparse
            buffer's size is its whole page, which the cache divides into selection units.
            GPU arena views are returned by get_sparse_compress_buffers().
        """
        layer_id = self._layer_attn_to_layer_id[(layer_idx, attn_type)]
        data_role = attn_type.role
        page_index_mode = _get_index_mode(attn_type)
        addr = self.impl.get_mem_pool_base_address(layer_id, data_role, page_index_mode)

        block_size = self.tokens_per_block
        if attn_type in [
            DeepseekV4AttentionType.COMPRESS,
            DeepseekV4AttentionType.INDEXER_COMPRESS,
        ]:
            block_size = self.compressed_block_sizes[layer_idx]

        attn_dim = get_attn_dim(
            self.head_dim, self.index_head_dim, self._compress_ratios[layer_idx], attn_type
        )
        footer_scale = self.use_fp8_ds_mla and attn_type in (
            DeepseekV4AttentionType.SWA,
            DeepseekV4AttentionType.COMPRESS,
        )
        if attn_type == DeepseekV4AttentionType.INDEXER_COMPRESS:
            # Indexer always pack data + per-block scales into the same row.
            dim_per_token = self._indexer_data_size + self._indexer_scale_size
        elif footer_scale:
            # Footer-scale pages are byte-packed rather than token-major.
            from . import footer_scale_kv

            dim_per_token = footer_scale_kv.TOKEN_BYTES
        elif attn_type == DeepseekV4AttentionType.COMPRESS and self._use_nvfp4_compress:
            dim_per_token = (attn_dim + self.nvfp4_residual_dim) // 2
        else:
            dim_per_token = attn_dim

        page_index_upper_bound = self.impl.get_page_index_upper_bound(layer_id, data_role)
        if page_index_mode == PageIndexMode.PER_LAYER:
            converter = self.impl.get_page_index_converter(layer_id, data_role)
            if converter.layer_offset is not None:
                page_index_upper_bound += converter.layer_offset * converter.expansion

        shape = (page_index_upper_bound, block_size, dim_per_token)

        dtype = self.dtype
        # (indexer) compressor kv and score use compressor_dtype
        if attn_type in [
            DeepseekV4AttentionType.COMPRESSOR_KV,
            DeepseekV4AttentionType.COMPRESSOR_SCORE,
            DeepseekV4AttentionType.INDEXER_COMPRESSOR_KV,
            DeepseekV4AttentionType.INDEXER_COMPRESSOR_SCORE,
        ]:
            dtype = self._compressor_dtype
        elif attn_type == DeepseekV4AttentionType.INDEXER_COMPRESS:
            dtype = self._indexer_dtype
        elif footer_scale or (
            attn_type == DeepseekV4AttentionType.COMPRESS and self._use_nvfp4_compress
        ):
            dtype = DataType.UINT8

        return convert_to_torch_tensor(TensorWrapper(addr, dtype, shape))

    def _buffer_page_range(
        self, layer_idx: int, attn_type: DeepseekV4AttentionType
    ) -> tuple[int, int]:
        """Rows [first, last) of get_buffers(layer_idx, attn_type) that lie in its pool's current window.

        The view extends to get_page_index_upper_bound, which under copy-based rebalancing is the arena end,
        so it covers every pool of the arena; this is the part its own pool owns.
        """
        layer_id = self._layer_attn_to_layer_id[(layer_idx, attn_type)]
        data_role = attn_type.role
        first, last = self.impl.get_page_index_range(layer_id, data_role)
        if _get_index_mode(attn_type) == PageIndexMode.PER_LAYER:
            # The same shift get_buffers applies to the upper bound.
            converter = self.impl.get_page_index_converter(layer_id, data_role)
            if converter.layer_offset is not None:
                first += converter.layer_offset * converter.expansion
                last += converter.layer_offset * converter.expansion
        return first, last

    def get_compress_scale_buffers(self, layer_idx: int) -> torch.Tensor:
        """Return E4M3 per-16 scales from the NVFP4 COMPRESS storage pool.

        Sparse storage is device-mapped host memory, indexed one compressed row
        at a time. GPU arena scales are returned by get_sparse_compress_buffers().
        """
        if not self._use_nvfp4_compress:
            raise RuntimeError("COMPRESS block scales exist only for NVFP4 KV cache.")
        layer_id = self._layer_attn_to_layer_id[layer_idx, DeepseekV4AttentionType.COMPRESS]
        addr = self.impl.get_mem_pool_base_address(
            layer_id, COMPRESS_BLOCK_SCALE_ROLE, PageIndexMode.SHARED
        )
        page_index_upper_bound = self.impl.get_page_index_upper_bound(
            layer_id, COMPRESS_BLOCK_SCALE_ROLE
        )
        block_size = self.compressed_block_sizes[layer_idx]
        shape = (
            page_index_upper_bound,
            block_size,
            (self.head_dim + self.nvfp4_residual_dim) // NVFP4_VECTOR_SIZE,
        )
        return convert_to_torch_tensor(TensorWrapper(addr, DataType.FP8, shape))

    def get_compress_pool_buffers(self, compress_ratio: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return flat NVFP4 data and scale views rooted at their pool bases."""
        if not self._use_nvfp4_compress:
            raise RuntimeError("COMPRESS NVFP4 pools are not enabled.")
        layer_idx = next(
            layer for layer in self.pp_layers if self._compress_ratios[layer] == compress_ratio
        )
        layer_id = self._layer_attn_to_layer_id[layer_idx, DeepseekV4AttentionType.COMPRESS]
        data_pages = self.impl.get_page_index_upper_bound(
            layer_id, DeepseekV4AttentionType.COMPRESS.role
        )
        scale_pages = self.impl.get_page_index_upper_bound(layer_id, COMPRESS_BLOCK_SCALE_ROLE)
        tokens_per_page = self.compressed_block_sizes[layer_idx]
        data = convert_to_torch_tensor(
            TensorWrapper(
                self.compress_pool_ptrs[compress_ratio],
                DataType.UINT8,
                [data_pages * tokens_per_page * ((self.head_dim + self.nvfp4_residual_dim) // 2)],
            )
        )
        scales = convert_to_torch_tensor(
            TensorWrapper(
                self.compress_scale_pool_ptrs[compress_ratio],
                DataType.FP8,
                [
                    scale_pages
                    * tokens_per_page
                    * ((self.head_dim + self.nvfp4_residual_dim) // NVFP4_VECTOR_SIZE)
                ],
            )
        )
        return data, scales

    def _get_window_size(
        self, compress_ratio: int, attn_type: DeepseekV4AttentionType
    ) -> int | None:
        if attn_type == DeepseekV4AttentionType.SWA:
            base_window_size = self._swa_window_size
        elif attn_type in (
            DeepseekV4AttentionType.COMPRESSOR_KV,
            DeepseekV4AttentionType.COMPRESSOR_SCORE,
            DeepseekV4AttentionType.INDEXER_COMPRESSOR_KV,
            DeepseekV4AttentionType.INDEXER_COMPRESSOR_SCORE,
        ):
            state_factor = 2 if is_overlap_compressor(compress_ratio) else 1
            base_window_size = state_factor * compress_ratio
        else:
            return None
        return base_window_size + self._max_draft_len

    def _prepare_page_table_tensor(self, index_mapper_capacity: int) -> None:
        # Tensors for compatibility with AttentionOp, only contains swa attention.
        # SWA uses per-layer page indices, so each SWA layer has a virtual
        # attention-op pool.
        # shape: [num_local_layers, 2]
        self.num_attention_op_pools = self.num_local_layers
        self.kv_cache_pool_pointers = torch.tensor(
            [
                [
                    self.impl.get_mem_pool_base_address(
                        self._layer_attn_to_layer_id[pp_layer, DeepseekV4AttentionType.SWA],
                        DeepseekV4AttentionType.SWA.role,
                        PageIndexMode.PER_LAYER,
                    ),
                    0,
                ]
                for pp_layer in self.pp_layers
            ],
            dtype=torch.int64,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        # shape: [num_local_layers, 2]
        self.kv_cache_pool_mapping = torch.tensor(
            [[local_layer_idx, 0] for local_layer_idx in range(self.num_local_layers)],
            dtype=torch.int32,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        self.host_kv_cache_block_offsets = torch.empty(
            self.num_pools,
            index_mapper_capacity * self.max_beam_width,
            2,  # key and value
            self.max_blocks_per_seq,
            dtype=torch.int32,
            pin_memory=prefer_pinned(),
            device="cpu",
        )
        staging_capacity = self.max_batch_size * self.max_beam_width
        self._host_compress_block_tables_staging = {
            compress_ratio: torch.full(
                (staging_capacity, self.max_blocks_per_seq),
                BAD_PAGE_INDEX,
                dtype=torch.int32,
                pin_memory=prefer_pinned(),
                device="cpu",
            )
            for compress_ratio in set(self._compress_ratios)
            if compress_ratio_has_attention(compress_ratio, DeepseekV4AttentionType.COMPRESS)
        }

        # layer offsets per layer and attn, shape [num_local_layers, len(DEEPSEEK_V4_SLIDING_ATTENTION)].
        self._layer_offsets = torch.full(
            (self.num_local_layers, len(DEEPSEEK_V4_SLIDING_ATTENTION)),
            -1,
            dtype=torch.int32,
            device="cpu",
        )
        # Pool ids per layer and sliding attention type, shape [num_local_layers, num_sliding_attention_types].
        self._layer_attn_pool_ids = torch.full(
            (self.num_local_layers, len(DEEPSEEK_V4_SLIDING_ATTENTION)),
            -1,
            dtype=torch.int32,
            device="cpu",
        )
        # Scales per layer and sliding attention type, shape [num_local_layers, num_sliding_attention_types].
        self._layer_attn_scales = torch.ones(
            (self.num_local_layers, len(DEEPSEEK_V4_SLIDING_ATTENTION)),
            dtype=torch.int32,
            device="cpu",
        )
        # Scratch pages per block per layer and sliding attention type, shape
        # [num_local_layers, num_sliding_attention_types].
        self._scratch_pages = torch.zeros(
            (self.num_local_layers, len(DEEPSEEK_V4_SLIDING_ATTENTION)),
            dtype=torch.int32,
            device="cpu",
        )
        self._csa_compress_pool_id = None
        self._csa_compress_scale = None
        self._csa_indexer_compress_pool_id = None
        self._csa_indexer_compress_scale = None
        self._hca_compress_pool_id = None
        self._hca_compress_scale = None

        for layer_idx in self.pp_layers:
            compress_ratio = self._compress_ratios[layer_idx]
            if compress_ratio == 4:
                compress_layer_id = self._layer_attn_to_layer_id[
                    layer_idx, DeepseekV4AttentionType.COMPRESS
                ]
                compress_converter = self.impl.get_page_index_converter(
                    compress_layer_id, DeepseekV4AttentionType.COMPRESS.role
                )
                self._csa_compress_pool_id = self.layer_to_pool_mapping_dict[compress_layer_id]
                self._csa_compress_scale = int(compress_converter.scale)
                indexer_layer_id = self._layer_attn_to_layer_id[
                    layer_idx, DeepseekV4AttentionType.INDEXER_COMPRESS
                ]
                indexer_converter = self.impl.get_page_index_converter(
                    indexer_layer_id, DeepseekV4AttentionType.INDEXER_COMPRESS.role
                )
                self._csa_indexer_compress_pool_id = self.layer_to_pool_mapping_dict[
                    indexer_layer_id
                ]
                self._csa_indexer_compress_scale = int(indexer_converter.scale)
            elif compress_ratio == 128:
                compress_layer_id = self._layer_attn_to_layer_id[
                    layer_idx, DeepseekV4AttentionType.COMPRESS
                ]
                compress_converter = self.impl.get_page_index_converter(
                    compress_layer_id, DeepseekV4AttentionType.COMPRESS.role
                )
                self._hca_compress_pool_id = self.layer_to_pool_mapping_dict[compress_layer_id]
                self._hca_compress_scale = int(compress_converter.scale)

            local_layer_idx = self.layer_offsets[layer_idx]
            for attn_type in DEEPSEEK_V4_SLIDING_ATTENTION:
                if not compress_ratio_has_attention(self._compress_ratios[layer_idx], attn_type):
                    continue
                layer_id = self._layer_attn_to_layer_id[layer_idx, attn_type]
                pool_id = self.layer_to_pool_mapping_dict[layer_id]
                converter = self.impl.get_page_index_converter(layer_id, attn_type.role)
                self._layer_attn_pool_ids[local_layer_idx, attn_type.value] = pool_id
                self._layer_attn_scales[local_layer_idx, attn_type.value] = converter.scale
                self._layer_offsets[local_layer_idx, attn_type.value] = converter.layer_offset
                self._scratch_pages[local_layer_idx, attn_type.value] = (
                    converter.scratch_pages_per_block
                )

        self._init_page_index_bindings()
        device = torch.device("cuda", torch.cuda.current_device())
        # One row per pool group's base page indices, then one per bound pool, translated.
        self._device_kv_cache_block_offsets_input = torch.empty(
            (self.num_pools + len(self._bound_pools), *self.host_kv_cache_block_offsets.shape[1:]),
            dtype=self.host_kv_cache_block_offsets.dtype,
            device=device,
        )
        self._precomputed_sliding_block_tables = torch.empty(
            (
                self.num_local_layers,
                len(DEEPSEEK_V4_SLIDING_ATTENTION),
                self.host_kv_cache_block_offsets.size(1),
                self.max_blocks_per_seq,
            ),
            dtype=torch.int32,
            device=device,
        )
        self._device_copy_idx_staging = torch.zeros(
            self.host_kv_cache_block_offsets.size(1),
            dtype=torch.int32,
            device=device,
        )
        self._device_num_contexts = torch.empty((), dtype=torch.int32, device=device)
        self._device_layer_offsets = self._layer_offsets.to(device=device)
        self._device_layer_attn_pool_ids = self._layer_attn_pool_ids.to(
            device=device,
            dtype=torch.long,
        )
        self._device_layer_attn_scales = self._layer_attn_scales.to(device=device)
        self._device_scratch_pages = self._scratch_pages.to(device=device)
        self._device_valid_sliding_pool = self._device_layer_attn_pool_ids >= 0
        self._device_block_positions = torch.arange(
            self.max_blocks_per_seq,
            dtype=torch.int32,
            device=device,
        )

        if self.enable_swa_scratch_reuse:
            # Asked of the manager, as the base does: only it knows which blocks the
            # window and the rewind margin keep from going stale.
            self._max_scratch_slots = max(1, self.impl.max_scratch_slots(self.max_blocks_per_seq))
            # Rows as in _device_kv_cache_block_offsets_input: pool groups, then bound pools.
            num_scratch_rows = self.num_pools + len(self._bound_pools)
            scratch_slots_shape = (
                num_scratch_rows,
                staging_capacity,
                self._max_scratch_slots,
            )
            self._host_scratch_begs_staging = torch.empty(
                num_scratch_rows,
                staging_capacity,
                dtype=torch.int32,
                pin_memory=prefer_pinned(),
                device="cpu",
            )
            self._host_scratch_ends_staging = torch.empty(
                num_scratch_rows,
                staging_capacity,
                dtype=torch.int32,
                pin_memory=prefer_pinned(),
                device="cpu",
            )
            self._host_scratch_slots_staging = torch.empty(
                scratch_slots_shape,
                dtype=torch.int32,
                pin_memory=prefer_pinned(),
                device="cpu",
            )
            self._device_scratch_begs_staging = torch.empty(
                num_scratch_rows,
                staging_capacity,
                dtype=torch.int32,
                device=device,
            )
            self._device_scratch_ends_staging = torch.empty(
                num_scratch_rows,
                staging_capacity,
                dtype=torch.int32,
                device=device,
            )
            self._device_scratch_slots_staging = torch.empty(
                scratch_slots_shape,
                dtype=torch.int32,
                device=device,
            )

    @property
    def blocks_in_primary_pool(self) -> int:
        first_pp_layer = self.pp_layers[0]
        swa_layer_id = self._layer_attn_to_layer_id[first_pp_layer, DeepseekV4AttentionType.SWA]
        return self.impl.get_page_index_upper_bound(swa_layer_id, DeepseekV4AttentionType.SWA.role)

    def get_num_free_blocks(self) -> int:
        # This method reports primary-pool capacity while the manager holds no
        # request. The guard page, when enabled, is held by a permanent
        # reservation made at construction (not by a request), so exclude it
        # from the emptiness check and subtract the pages it owns -- a caller
        # sizing off this number must not plan to use the guard's page (mirrors
        # the base get_num_free_blocks). DSV4 allocates no generic Role.KEY
        # buffer, so use SWA's model-specific DataRole for the estimate.
        reserved = set(self.kv_cache_map) & _RESERVED_REQUEST_IDS
        assert not set(self.kv_cache_map) - reserved, (
            "get_num_free_blocks is only used when the kv cache manager is empty"
        )
        max_num_pages = max(
            self.impl.get_page_index_upper_bound(
                self._layer_attn_to_layer_id[layer_idx, DeepseekV4AttentionType.SWA],
                DeepseekV4AttentionType.SWA.role,
            )
            for layer_idx in self.pp_layers
        )
        reserved_pages = sum(int(self.kv_cache_map[req_id].num_blocks) for req_id in reserved)
        return max_num_pages - reserved_pages

    def get_cache_indices(
        self,
        request_id: int,
        layer_idx: int,
        attn_type: DeepseekV4AttentionType,
    ) -> List[int]:
        """
        Get the cache block indices for a batch of requests at a specific layer and attention type.

        Args:
            request_id: The request id
            layer_idx: The layer index
            attn_type: The attention type

        Returns:
            The cache block indices, shape (max_blocks_per_seq,)
        """
        layer_id = self._layer_attn_to_layer_id[(layer_idx, attn_type)]
        data_role = attn_type.role
        pool_id = self.layer_to_pool_mapping_dict[layer_id]
        kv_cache = self.kv_cache_map[request_id]
        base_indices = kv_cache.get_base_page_indices(pool_id).tolist()
        binding_key = self._binding_key(layer_id, data_role)
        if binding_key is not None:
            self._refresh_page_index_bindings()
            base_indices = _translate_page_indices(
                torch.tensor(base_indices, dtype=torch.int32), self._host_bindings[binding_key]
            ).tolist()
        converter = self.impl.get_page_index_converter(layer_id, data_role)
        page_index_mode = _get_index_mode(attn_type)
        scratch_range, scratch_slots = get_scratch_entry(kv_cache, pool_id) or (None, ())
        return converter(base_indices, page_index_mode, scratch_range, scratch_slots)

    def _get_window_page_headroom(self) -> int | None:
        """Headroom for counting the pages a window holds with offload, else None."""
        if not self._enable_kv_cache_offload:
            return None
        return self._generation_kv_capacity_headroom

    def _get_extra_quota_padding(self) -> int:
        """Ensure each attention type has minimal space when max_tokens is small."""
        return len(DeepseekV4AttentionType) * (2 << 20)

    def _get_quota_from_max_tokens(self, max_tokens: int) -> int:
        compress_ratios = [self._compress_ratios[layer] for layer in self.pp_layers]
        has_fp8_kv_cache = self.dtype == DataType.FP8
        non_sliding_attn_size_per_token = _estimate_non_sliding_attn_size_per_token(
            self.head_dim,
            self.index_head_dim,
            compress_ratios,
            has_fp8_kv_cache,
            indexer_k_dtype=self._indexer_k_dtype,
            use_fp8_ds_mla=self.use_fp8_ds_mla,
            has_nvfp4_compress=self._use_nvfp4_compress,
            nvfp4_residual_dim=self.nvfp4_residual_dim,
            offload_sparse_history=self._enable_kv_cache_offload,
        )
        (
            context_swa_size_per_token,
            _,
        ) = _estimate_swa_cache_size(
            self.head_dim,
            self.index_head_dim,
            compress_ratios,
            has_fp8_kv_cache,
            self.tokens_per_block,
            self._swa_window_size,
            context=True,
            scratch=self.enable_swa_scratch_reuse,
            indexer_k_dtype=self._indexer_k_dtype,
            use_fp8_ds_mla=self.use_fp8_ds_mla,
            generation_capacity_headroom=self._get_window_page_headroom(),
        )
        (
            generation_swa_size_per_token,
            generation_swa_size_per_request,
        ) = _estimate_swa_cache_size(
            self.head_dim,
            self.index_head_dim,
            compress_ratios,
            has_fp8_kv_cache,
            self.tokens_per_block,
            self._swa_window_size,
            context=False,
            scratch=False,
            indexer_k_dtype=self._indexer_k_dtype,
            use_fp8_ds_mla=self.use_fp8_ds_mla,
            generation_capacity_headroom=self._get_window_page_headroom(),
        )
        max_context_tokens = (
            self._max_num_tokens if self._max_num_tokens is not None else max_tokens
        )
        context_tokens = min(max_tokens, max_context_tokens)
        generation_tokens = max_tokens - context_tokens
        # Paused decode requests keep their SWA pools; the quota must cover
        # every resident request, not just the active ones.
        generation_quota = (
            max_tokens * non_sliding_attn_size_per_token
            + generation_tokens * generation_swa_size_per_token
            + self._get_generation_request_capacity() * generation_swa_size_per_request
        )
        context_extra_quota = context_tokens * context_swa_size_per_token
        padding = self._get_extra_quota_padding()
        return int(generation_quota + context_extra_quota + padding)

    def _get_max_tokens_from_quota(self, quota: int) -> float:
        compress_ratios = [self._compress_ratios[layer] for layer in self.pp_layers]
        has_fp8_kv_cache = self.dtype == DataType.FP8
        non_sliding_attn_size_per_token = _estimate_non_sliding_attn_size_per_token(
            self.head_dim,
            self.index_head_dim,
            compress_ratios,
            has_fp8_kv_cache,
            indexer_k_dtype=self._indexer_k_dtype,
            use_fp8_ds_mla=self.use_fp8_ds_mla,
            has_nvfp4_compress=self._use_nvfp4_compress,
            nvfp4_residual_dim=self.nvfp4_residual_dim,
            offload_sparse_history=self._enable_kv_cache_offload,
        )
        context_swa_size_per_token, _ = _estimate_swa_cache_size(
            self.head_dim,
            self.index_head_dim,
            compress_ratios,
            has_fp8_kv_cache,
            self.tokens_per_block,
            self._swa_window_size,
            context=True,
            scratch=self.enable_swa_scratch_reuse,
            indexer_k_dtype=self._indexer_k_dtype,
            use_fp8_ds_mla=self.use_fp8_ds_mla,
            generation_capacity_headroom=self._get_window_page_headroom(),
        )
        (
            generation_swa_size_per_token,
            generation_swa_size_per_request,
        ) = _estimate_swa_cache_size(
            self.head_dim,
            self.index_head_dim,
            compress_ratios,
            has_fp8_kv_cache,
            self.tokens_per_block,
            self._swa_window_size,
            context=False,
            scratch=False,
            indexer_k_dtype=self._indexer_k_dtype,
            use_fp8_ds_mla=self.use_fp8_ds_mla,
            generation_capacity_headroom=self._get_window_page_headroom(),
        )
        padding = self._get_extra_quota_padding()
        size_per_batch = (
            self._get_generation_request_capacity() * generation_swa_size_per_request + padding
        )
        if quota < size_per_batch:
            return 0
        context_size_per_token = non_sliding_attn_size_per_token + context_swa_size_per_token
        if self._max_num_tokens is None:
            return (quota - size_per_batch) / context_size_per_token

        context_limit_quota = self._max_num_tokens * context_size_per_token + size_per_batch
        if quota <= context_limit_quota:
            return (quota - size_per_batch) / context_size_per_token

        generation_size_per_token = non_sliding_attn_size_per_token + generation_swa_size_per_token
        if generation_size_per_token <= 0:
            return float("inf")
        return self._max_num_tokens + (quota - context_limit_quota) / generation_size_per_token

    # One mixed-precision high layer per compressed layer.
    _supports_mixed_precision_kv = True
    _own_pool_is_mixed_precision_low = True

    def _is_mixed_precision_layer(self, local_layer_idx: int) -> bool:
        return super()._is_mixed_precision_layer(local_layer_idx) and compress_ratio_has_attention(
            self._compress_ratios[self.pp_layers[local_layer_idx]], DeepseekV4AttentionType.COMPRESS
        )

    def _mixed_precision_rows_per_page(self, local_layer_idx: int) -> int:
        # A compressed page holds tokens_per_block // ratio rows.
        return self.compressed_block_sizes[self.pp_layers[local_layer_idx]]

    def _mixed_precision_layer_page(self, local_layer_idx: int) -> tuple[int, DataRole]:
        # The high layer holds compressed rows, so it copies the COMPRESS page.
        layer_id = self._layer_attn_to_layer_id[
            self.pp_layers[local_layer_idx], DeepseekV4AttentionType.COMPRESS
        ]
        return int(layer_id), DeepseekV4AttentionType.COMPRESS.role

    def _build_cache_config(self, config: KVCacheManagerConfigPy) -> KVCacheManagerConfigPy:
        """
        Add DeepSeek-V4 layers and warmup constraints to the cache config.
        """
        layers: List[AttentionLayerConfig] = []
        layer_attn_to_layer_id: Dict[Tuple[int, DeepseekV4AttentionType], LayerId] = {}
        manager_layer_id_to_layer_attn: Dict[
            Tuple[LayerId, DataRole], Tuple[int, DeepseekV4AttentionType]
        ] = {}
        disagg_ignored_roles: set[DataRole] = set()
        nvfp4_padding_pages: Dict[int, int] = {}
        if self._use_nvfp4_compress:
            compress_layers_by_scale_page_size: Dict[int, List[int]] = defaultdict(list)
            scale_bytes_per_token = (self.head_dim + self.nvfp4_residual_dim) // NVFP4_VECTOR_SIZE
            for layer_idx in self.pp_layers:
                compress_ratio = self._compress_ratios[layer_idx]
                if compress_ratio_has_attention(compress_ratio, DeepseekV4AttentionType.COMPRESS):
                    scale_page_size = self.compressed_block_sizes[layer_idx] * scale_bytes_per_token
                    compress_layers_by_scale_page_size[scale_page_size].append(layer_idx)

            for scale_page_size, grouped_layers in compress_layers_by_scale_page_size.items():
                page_count_alignment = KV_CACHE_COPY_ALIGNMENT // gcd(
                    scale_page_size, KV_CACHE_COPY_ALIGNMENT
                )
                padding_pages = (-len(grouped_layers)) % page_count_alignment
                if padding_pages:
                    nvfp4_padding_pages[grouped_layers[-1]] = padding_pages

        def _make_buffer_config(
            layer_idx: int,
            role: DataRole,
            page_bytes: int,
            *,
            is_sparse: bool,
        ) -> BufferConfig:
            if not is_sparse:
                return BufferConfig(role=role, size=page_bytes)
            if self.use_fp8_ds_mla:
                raise NotImplementedError(
                    "Sparse fp8_ds_mla compressed KV requires a selection layout with "
                    "separate data and footer-scale regions"
                )
            # `size` is the whole page, as for any other buffer; the layer's sparse_cache
            # says how many selection units it divides into. num_kv_heads is 1 here, so a
            # unit is one contiguous range and the default sparse_unit_chunks of 1 is right.
            return BufferConfig(role=role, size=page_bytes, is_sparse=True)

        def _sparse_cache_config() -> SparseCacheConfig:
            topk = self._sparse_offload_topk
            if topk is None or topk <= 0:
                raise ValueError("Sparse compressed KV requires a positive index_topk")
            # A selection names compressed rows of four original tokens each.
            return sparse_cache_config(
                num_selected_units=topk,
                unit_tokens=DEEPSEEK_V4_SPARSE_RATIO,
                tokens_per_block=self.tokens_per_block,
                gpu_cache_factor=self._sparse_kv_offload.gpu_cache_factor,
            )

        def _add_layer(
            layer_idx: int,
            attention_types: List[DeepseekV4AttentionType],
            sliding_window_size: int | None,
            *,
            sparse_roles: frozenset[DeepseekV4AttentionType] = frozenset(),
        ) -> None:
            # Sparsity is per buffer, so one layer may hold the compressed KV the cache
            # fetches through beside the indexer that selects over it -- they are one
            # attention computation and belong together.
            def _is_sparse(attn_type: DeepseekV4AttentionType) -> bool:
                return attn_type in sparse_roles

            layer_id = LayerId(len(layers))
            for attn_type in attention_types:
                layer_attn_to_layer_id[layer_idx, attn_type] = layer_id
                manager_layer_id_to_layer_attn[layer_id, attn_type.role] = (
                    layer_idx,
                    attn_type,
                )
            buffers = []
            for attn_type in attention_types:
                size = self._get_attn_bytes_per_block(attn_type, layer_idx)
                buffers.append(
                    _make_buffer_config(
                        layer_idx, attn_type.role, size, is_sparse=_is_sparse(attn_type)
                    )
                )
            if self._use_nvfp4_compress and DeepseekV4AttentionType.COMPRESS in attention_types:
                scale_page_size = (
                    self.compressed_block_sizes[layer_idx]
                    * (self.head_dim + self.nvfp4_residual_dim)
                    // NVFP4_VECTOR_SIZE
                )
                buffers.append(
                    _make_buffer_config(
                        layer_idx,
                        COMPRESS_BLOCK_SCALE_ROLE,
                        scale_page_size,
                        is_sparse=_is_sparse(DeepseekV4AttentionType.COMPRESS),
                    )
                )
                # Reuse snapshots copy complete coalesced slots in 16-byte
                # grains. Pad with complete data/scale pages so the shared-page
                # stride and the data/scale page-index converters stay equal.
                data_page_size = self._get_attn_bytes_per_block(
                    DeepseekV4AttentionType.COMPRESS, layer_idx
                )
                for padding_idx in range(nvfp4_padding_pages.get(layer_idx, 0)):
                    data_padding_role = DataRole(f"deepseek_v4_compress_padding_{padding_idx}")
                    scale_padding_role = DataRole(
                        f"deepseek_v4_compress_block_scale_padding_{padding_idx}"
                    )
                    buffers.extend(
                        [
                            _make_buffer_config(
                                layer_idx,
                                data_padding_role,
                                data_page_size,
                                is_sparse=_is_sparse(DeepseekV4AttentionType.COMPRESS),
                            ),
                            _make_buffer_config(
                                layer_idx,
                                scale_padding_role,
                                scale_page_size,
                                is_sparse=_is_sparse(DeepseekV4AttentionType.COMPRESS),
                            ),
                        ]
                    )
                    disagg_ignored_roles.update((data_padding_role, scale_padding_role))
            layer_config = AttentionLayerConfig(
                layer_id=layer_id,
                buffers=buffers,
                sliding_window_size=sliding_window_size,
                num_sink_tokens=None,
                sparse_cache=_sparse_cache_config() if sparse_roles else None,
            )
            layers.append(layer_config)

        # create the layer config for DeepSeek-V4
        for layer in self.pp_layers:
            compress_ratio = self._compress_ratios[layer]
            if compress_ratio == 1:
                _add_layer(
                    layer,
                    [DeepseekV4AttentionType.SWA],
                    self._get_window_size(compress_ratio, DeepseekV4AttentionType.SWA),
                )
            elif compress_ratio == DEEPSEEK_V4_SPARSE_RATIO:
                _add_layer(
                    layer,
                    [DeepseekV4AttentionType.SWA],
                    self._get_window_size(compress_ratio, DeepseekV4AttentionType.SWA),
                )
                # One layer either way. Only the compressed KV is fetched through the
                # sparse cache; the indexer that selects over it stays device-resident.
                _add_layer(
                    layer,
                    [
                        DeepseekV4AttentionType.COMPRESS,
                        DeepseekV4AttentionType.INDEXER_COMPRESS,
                    ],
                    None,
                    sparse_roles=(
                        frozenset({DeepseekV4AttentionType.COMPRESS})
                        if self._enable_kv_cache_offload
                        else frozenset()
                    ),
                )
                _add_layer(
                    layer,
                    [
                        DeepseekV4AttentionType.COMPRESSOR_KV,
                        DeepseekV4AttentionType.COMPRESSOR_SCORE,
                        DeepseekV4AttentionType.INDEXER_COMPRESSOR_KV,
                        DeepseekV4AttentionType.INDEXER_COMPRESSOR_SCORE,
                    ],
                    self._get_window_size(compress_ratio, DeepseekV4AttentionType.COMPRESSOR_KV),
                )
            elif compress_ratio == 128:
                _add_layer(
                    layer,
                    [
                        DeepseekV4AttentionType.SWA,
                        DeepseekV4AttentionType.COMPRESSOR_KV,
                        DeepseekV4AttentionType.COMPRESSOR_SCORE,
                    ],
                    self._get_window_size(compress_ratio, DeepseekV4AttentionType.SWA),
                )
                _add_layer(layer, [DeepseekV4AttentionType.COMPRESS], None)
            else:
                raise ValueError(f"Unsupported DeepSeek-V4 compress ratio {compress_ratio}.")

        # the mapping from layer index and attention type to layer id
        self._layer_attn_to_layer_id = layer_attn_to_layer_id
        self._manager_layer_id_to_layer_attn = manager_layer_id_to_layer_attn
        self._disagg_ignored_roles = frozenset(disagg_ignored_roles)
        # number of layers in the KVCacheManagerPy
        self._num_manager_layers = len(layers)

        constraints = list(config.constraints)
        # _build_base_config copies kv_cache_config.pool_ratio to initial_pool_ratio.
        if config.initial_pool_ratio is None:
            # DeepSeek-V4's windowed and compressed pools must also support
            # the longest decode request alongside the short decode requests.
            constraint_batch_size = self._get_generation_request_capacity()
            if (
                self.max_cuda_graph_batch_size is not None
                and self.max_cuda_graph_batch_size > 0
                and self.is_estimating_kv_cache
                and all(window is None for window in self.max_attention_window_vec)
            ):
                constraint_batch_size = min(constraint_batch_size, self.max_cuda_graph_batch_size)
            constraint_batch_size = max(1, constraint_batch_size)
            min_decode_capacity = 1 + self.max_draft_len + self.num_extra_kv_tokens
            constraints.append(
                BatchDesc(
                    [
                        KVCacheDesc(
                            capacity=self.max_seq_len,
                            history_length=self.max_seq_len - 1,
                        )
                    ]
                    + [KVCacheDesc(capacity=min_decode_capacity, history_length=0)]
                    * (constraint_batch_size - 1)
                )
            )
        return replace(
            config,
            layers=layers,
            constraints=constraints,
        )

    def _init_indexer_dtype(self, sparse_attn_config: DeepSeekV4SparseAttentionConfig) -> None:
        # Indexer compressor cache layout. Two modes are supported:
        #   - "fp8" (FP8 blockwise): 1 byte per value + 1 fp32 scale per 128
        #     values.
        #   - "fp4" (MXFP4 blockwise): ½ byte per value (two FP4 codes packed
        #     per byte) + 1 ue8m0 byte per 32 values. At index_head_dim=128
        #     this halves the per-token indexer-K footprint vs FP8.
        self._indexer_k_dtype = sparse_attn_config.indexer_k_dtype
        if self._indexer_k_dtype == "fp8":
            self._indexer_cache_dtype = KVCacheDtype.FP8_BLOCKWISE
            self._indexer_dtype = DataType.FP8
            self.quant_block_size = 128
            self._indexer_data_size = self.index_head_dim
            self._indexer_scale_size = get_size_in_bytes(
                self.index_head_dim // self.quant_block_size, DataType.FLOAT
            )
        elif self._indexer_k_dtype == "fp4":
            assert self.index_head_dim == 128, (
                f"FP4 indexer K cache requires index_head_dim=128, got {self.index_head_dim}."
            )
            self._indexer_cache_dtype = KVCacheDtype.MXFP4_BLOCKWISE
            # Pool dtype is uint8 because PyTorch can't allocate float4
            # backing storage; downstream consumers reinterpret these
            # raw bytes as packed E2M1 + UE8M0 exponents.
            self._indexer_dtype = DataType.UINT8
            self.quant_block_size = 32
            # Two E2M1 codes pack into one byte → half the data footprint.
            self._indexer_data_size = self.index_head_dim // 2
            # 1 UE8M0 byte per 32-element block.
            self._indexer_scale_size = self.index_head_dim // self.quant_block_size
        else:
            raise ValueError(
                f"Unsupported indexer_k_dtype "
                f"{sparse_attn_config.indexer_k_dtype!r}; expected "
                "'fp8' or 'fp4'."
            )
        # FP4 indexer flag mirrors `DSACacheManager.use_fp4` so the shared
        # base Indexer can branch without knowing the V4-specific enum.
        self.use_fp4 = self._indexer_k_dtype == "fp4"
        assert self.index_head_dim % self.quant_block_size == 0, (
            f"indexer_head_dim {self.index_head_dim} must be divisible by {self.quant_block_size}"
        )

    def _assert_layer_pool_scale(self) -> None:
        attn_ratio_to_pool_id = defaultdict[DeepseekV4AttentionType, dict[int, int]](lambda: {})
        attn_ratio_to_scale = defaultdict[DeepseekV4AttentionType, dict[int, int]](lambda: {})

        comb = [
            (attn_type, layer_idx)
            for attn_type in DeepseekV4AttentionType
            for layer_idx in self.pp_layers
            if compress_ratio_has_attention(self._compress_ratios[layer_idx], attn_type)
        ]
        for attn_type, layer_idx in comb:
            compress_ratio = self._compress_ratios[layer_idx]
            layer_id = self._layer_attn_to_layer_id[layer_idx, attn_type]
            pool_id = self.layer_to_pool_mapping_dict[layer_id]
            converter = self.impl.get_page_index_converter(layer_id, attn_type.role)
            assert converter.expansion == 1, "DeepSeek-V4 page index expansion must be 1"
            scale = converter.scale

            # check if the pool id is consistent
            if compress_ratio in attn_ratio_to_pool_id[attn_type]:
                other_pool_id = attn_ratio_to_pool_id[attn_type][compress_ratio]
                assert other_pool_id == pool_id, (
                    f"Layer {layer_idx} with compress ratio {compress_ratio}, "
                    f"its attention type {attn_type.name} has pool id {pool_id}, "
                    f"but another layer with the same compress ratio and attention type has pool id {other_pool_id}."
                    "DeepSeek-V4 expects they share the same pool."
                )
            else:
                attn_ratio_to_pool_id[attn_type][compress_ratio] = pool_id

            # check if the scale is consistent
            if compress_ratio in attn_ratio_to_scale[attn_type]:
                other_scale = attn_ratio_to_scale[attn_type][compress_ratio]
                assert other_scale == scale, (
                    f"Layer {layer_idx} with compress ratio {compress_ratio}, "
                    f"its attention type {attn_type.name} has scale {scale}, "
                    f"but another layer with the same compress ratio and attention type has scale {other_scale}."
                    "DeepSeek-V4 expects they share the same scale."
                )
            else:
                attn_ratio_to_scale[attn_type][compress_ratio] = scale

        # check if all swa attentions are in the same pool and have the same scale
        swa_pool_ids = set(attn_ratio_to_pool_id[DeepseekV4AttentionType.SWA].values())
        swa_scales = set(attn_ratio_to_scale[DeepseekV4AttentionType.SWA].values())
        assert len(swa_pool_ids) == 1, "All swa attentions must be in the same pool"
        assert len(swa_scales) == 1, "All swa attentions must have the same scale"

        # Ensure all compress ratios have SWA entries, not just PP-local ones.
        # The attention metadata uses compress_ratio=1 as a hardcoded SWA key,
        # but with pipeline parallelism a PP stage may not have any layers with
        # ratio 1. Since all SWA layers share the same pool, we populate entries
        # for every compress ratio in the model.
        swa_pool_id = next(iter(swa_pool_ids))
        swa_scale = next(iter(swa_scales))
        for ratio in set(self._compress_ratios):
            if ratio not in attn_ratio_to_pool_id[DeepseekV4AttentionType.SWA]:
                attn_ratio_to_pool_id[DeepseekV4AttentionType.SWA][ratio] = swa_pool_id
                attn_ratio_to_scale[DeepseekV4AttentionType.SWA][ratio] = swa_scale

    def _get_attn_bytes_per_block(
        self,
        attn_type: DeepseekV4AttentionType,
        layer_idx: int,
    ) -> int:
        """
        Get the cache bytes per block for a specific attention type and layer.
        """
        has_fp8_kv_cache = self.dtype == DataType.FP8
        token_bytes = get_token_bytes(
            self.head_dim,
            self.index_head_dim,
            self._compress_ratios[layer_idx],
            attn_type,
            has_fp8_kv_cache,
            indexer_k_dtype=self._indexer_k_dtype,
            use_fp8_ds_mla=self.use_fp8_ds_mla,
            has_nvfp4_compress=self._use_nvfp4_compress,
            nvfp4_residual_dim=self.nvfp4_residual_dim,
        )

        if attn_type == DeepseekV4AttentionType.COMPRESS and self._use_nvfp4_compress:
            token_bytes = (self.head_dim + self.nvfp4_residual_dim) // 2

        block_size = self.tokens_per_block
        if attn_type in [
            DeepseekV4AttentionType.COMPRESS,
            DeepseekV4AttentionType.INDEXER_COMPRESS,
        ]:
            block_size = self.compressed_block_sizes[layer_idx]

        return token_bytes * block_size

    def get_cache_bytes_per_token(self) -> int:
        """Get the average cache bytes per token for DeepSeek-V4."""
        has_fp8_kv_cache = self.dtype == DataType.FP8
        compress_ratios = [self._compress_ratios[layer] for layer in self.pp_layers]
        return ceil(
            _estimate_non_sliding_attn_size_per_token(
                self.head_dim,
                self.index_head_dim,
                compress_ratios,
                has_fp8_kv_cache,
                indexer_k_dtype=self._indexer_k_dtype,
                use_fp8_ds_mla=self.use_fp8_ds_mla,
                has_nvfp4_compress=self._use_nvfp4_compress,
                nvfp4_residual_dim=self.nvfp4_residual_dim,
                offload_sparse_history=self._enable_kv_cache_offload,
            )
        )

    def get_max_resource_count(self) -> int:
        # Keep scheduler capacity tied to physical GPU KV quota in bytes.
        return int(self.impl.get_quota(GPU_LEVEL))

    def _is_context_request(self, request: llm_request.LlmRequest) -> bool:
        if request.is_context_init_state:
            return True
        return request.state == llm_request.LlmRequestState.CONTEXT_INIT

    def _is_generation_request(self, request: llm_request.LlmRequest) -> bool:
        if (
            request.is_generation_in_progress_state
            or request.is_generation_to_complete_state
            or request.is_disagg_generation_init_state
        ):
            return True
        return request.state in (
            llm_request.LlmRequestState.GENERATION_IN_PROGRESS,
            llm_request.LlmRequestState.GENERATION_TO_COMPLETE,
        )

    def _get_context_bytes(self, request: llm_request.LlmRequest) -> int:
        prompt_len = max(0, request.prompt_len)
        total_tokens = prompt_len + self.num_extra_kv_tokens
        return self._get_cache_bytes_for_tokens(total_tokens, context=True)

    def _get_generation_bytes(self, request: llm_request.LlmRequest) -> int:
        prompt_len = max(0, request.prompt_len)
        max_new_tokens = max(0, request.max_new_tokens)
        total_tokens = prompt_len + max_new_tokens + self.num_extra_kv_tokens
        return self._get_cache_bytes_for_tokens(total_tokens, context=False)

    def _get_cache_bytes_for_tokens(self, total_tokens: int, *, context: bool) -> int:
        has_fp8_kv_cache = self.dtype == DataType.FP8
        compress_ratios = [self._compress_ratios[layer] for layer in self.pp_layers]
        non_sliding_attn_size_per_token = _estimate_non_sliding_attn_size_per_token(
            self.head_dim,
            self.index_head_dim,
            compress_ratios,
            has_fp8_kv_cache,
            indexer_k_dtype=self._indexer_k_dtype,
            use_fp8_ds_mla=self.use_fp8_ds_mla,
            has_nvfp4_compress=self._use_nvfp4_compress,
            nvfp4_residual_dim=self.nvfp4_residual_dim,
            offload_sparse_history=self._enable_kv_cache_offload,
        )
        swa_size_per_token, swa_size_per_request = _estimate_swa_cache_size(
            self.head_dim,
            self.index_head_dim,
            compress_ratios,
            has_fp8_kv_cache,
            self.tokens_per_block,
            self._swa_window_size,
            context=context,
            scratch=self.enable_swa_scratch_reuse,
            indexer_k_dtype=self._indexer_k_dtype,
            use_fp8_ds_mla=self.use_fp8_ds_mla,
            generation_capacity_headroom=self._get_window_page_headroom(),
        )
        return int(
            total_tokens * (non_sliding_attn_size_per_token + swa_size_per_token)
            + swa_size_per_request
        )

    def get_request_device_bytes(self, num_tokens: int) -> int:
        """Return the device pool bytes one decoding request of ``num_tokens`` tokens holds."""
        return self._get_cache_bytes_for_tokens(num_tokens, context=False)

    def _sparse_offload_nvfp4_head_dim(self) -> int | None:
        return self.head_dim if self._use_nvfp4_compress else None

    def _has_sparse_offload_layers(self) -> bool:
        return self._enable_kv_cache_offload and any(
            self._compress_ratios[layer] == DEEPSEEK_V4_SPARSE_RATIO for layer in self.pp_layers
        )

    def get_needed_resource_to_completion(self, request: llm_request.LlmRequest) -> int:
        if self._is_generation_request(request):
            return self._get_generation_bytes(request)
        if self._is_context_request(request):
            return self._get_context_bytes(request)
        raise ValueError(f"Unsupported request state: {request.state}")

    def get_layer_bytes_per_token(
        self,
        local_layer_idx: int,
        data_role: DataRole,
    ) -> int:
        # The generic layers in the base config are replaced by
        # _build_cache_config, so their buffer sizes are only placeholders.
        return 1

    def page_table_spec(self) -> PageTableSpec:
        """The cache of each attention type and the compressed cache's block scales hold MLA
        latents of one KV head, which every tensor rank holds whole: split by that one head as the
        base manager splits an MLA cache. Storage-only NVFP4 alignment pages hold no state a peer
        needs and never move. FP8 pages carrying their own scales are quantized as
        ``"fp8_ds_mla"``. NVFP4 KV compresses the compressed cache to NVFP4 with its block scales
        and keeps the other caches in FP8; the spec names it ``"nvfp4"``, as configured. Every
        window it keeps holds its draft tokens beyond the one attention reads
        (``retention_margins``)."""
        spec = super().page_table_spec()
        head_split = (COMPRESS_BLOCK_SCALE_ROLE, *_ATTENTION_TYPE_ROLES)
        if self.use_fp8_ds_mla:
            quant_mode = "fp8_ds_mla"
        elif self._use_nvfp4_compress:
            quant_mode = "nvfp4"
        else:
            quant_mode = spec.quant_mode
        return replace(
            spec,
            role_layouts={**spec.role_layouts, **{role: ByHead(total=1) for role in head_split}},
            untransferred_roles=spec.untransferred_roles | self._disagg_ignored_roles,
            quant_mode=quant_mode,
            retention_margins=True,
        )

    def get_disagg_ignored_roles(self) -> frozenset[DataRole]:
        """Exclude storage-only NVFP4 alignment pages from KV transfer."""
        return self._disagg_ignored_roles

    def get_indexer_k_cache_buffers(self, layer_idx: int) -> torch.Tensor:
        """
        Get the buffers for the indexer k cache for a specific layer.
        """
        buffer = self.get_buffers(layer_idx, DeepseekV4AttentionType.INDEXER_COMPRESS).unsqueeze(2)
        return buffer.view(torch.uint8)

    def _init_page_index_bindings(self) -> None:
        """Copy-based rebalancing with several pools in a pool group: a buffer in a bound pool has
        its own slot ids, and its kernel page index is ``bindings[base_page_index] * scale`` plus
        the converter's layer offset. Sliding tables read such buffers from one extra device row
        per bound pool, refilled every step from its group's row; the shared (compressed, indexer)
        tables translate on the host."""
        # (layer_id, role) -> (pool group's row, pool index), from the storage layout.
        self._buffer_pools = {}
        for pool_group in self.impl.pool_group_descs:
            for variant in pool_group.slot_desc.variants:
                row = int(variant.layer_group_id)
                for pool_idx, coalesced in enumerate(variant.coalesced_buffers):
                    for buffer_id in coalesced.buffer_ids:
                        self._buffer_pools[int(buffer_id.layer_id), str(buffer_id.role)] = (
                            row,
                            pool_idx,
                        )
        # Bound pools, each named by (row, pool index), with one of its buffers to query.
        self._bound_buffers = {}
        checked = set()
        for (layer_id, role), key in self._buffer_pools.items():
            if key in checked:
                continue
            checked.add(key)
            if self.impl.get_page_index_bindings(LayerId(layer_id), DataRole(role)) is not None:
                self._bound_buffers[key] = (LayerId(layer_id), DataRole(role))
        # Extra device rows, after the pool groups' rows: (pool group's row, binding key).
        self._bound_pools = [(key[0], key) for key in self._bound_buffers]
        extra_row = {key: self.num_pools + i for i, (_, key) in enumerate(self._bound_pools)}
        self._host_bindings = {}
        self._device_bindings = {}
        self._bindings_version = None

        self._compress_binding_keys = {}
        self._indexer_compress_binding_key = None
        for layer_idx in self.pp_layers:
            compress_ratio = self._compress_ratios[layer_idx]
            if compress_ratio_has_attention(compress_ratio, DeepseekV4AttentionType.COMPRESS):
                self._compress_binding_keys[compress_ratio] = self._binding_key(
                    self._layer_attn_to_layer_id[layer_idx, DeepseekV4AttentionType.COMPRESS],
                    DeepseekV4AttentionType.COMPRESS.role,
                )
            if compress_ratio_has_attention(
                compress_ratio, DeepseekV4AttentionType.INDEXER_COMPRESS
            ):
                self._indexer_compress_binding_key = self._binding_key(
                    self._layer_attn_to_layer_id[
                        layer_idx, DeepseekV4AttentionType.INDEXER_COMPRESS
                    ],
                    DeepseekV4AttentionType.INDEXER_COMPRESS.role,
                )
            local_layer_idx = self.layer_offsets[layer_idx]
            for attn_type in DEEPSEEK_V4_SLIDING_ATTENTION:
                if not compress_ratio_has_attention(compress_ratio, attn_type):
                    continue
                key = self._binding_key(
                    self._layer_attn_to_layer_id[layer_idx, attn_type], attn_type.role
                )
                if key is not None:
                    self._layer_attn_pool_ids[local_layer_idx, attn_type.value] = extra_row[key]

    def _binding_key(self, layer_id, role):
        """The bound pool holding this buffer, or None if it uses the base page indices."""
        key = self._buffer_pools.get((int(layer_id), str(role)))
        return key if key in self._bound_buffers else None

    def _refresh_page_index_bindings(self) -> None:
        """Fetch the bound pools' bindings again after a rebalance has moved them."""
        if not self._bound_buffers:
            return
        version = self.impl.get_page_index_binding_version()
        if version == self._bindings_version:
            return
        device = torch.device("cuda", torch.cuda.current_device())
        for key, (layer_id, role) in self._bound_buffers.items():
            bindings = torch.tensor(
                self.impl.get_page_index_bindings(layer_id, role), dtype=torch.int32
            )
            padded = _padded_bindings(bindings)
            self._host_bindings[key] = padded
            self._device_bindings[key] = padded.to(device)
        self._bindings_version = version

    def _compute_shared_block_table(
        self, pool_id: int, scale: int, copy_idx: torch.Tensor, binding_key=None
    ) -> torch.Tensor:
        """
        Get the shared offset for one pool and copy index. binding_key names the bound pool the
        buffer lives in (copy-based rebalancing), whose ids translate the base page indices.
        Return shape: [num_seqs, max_blocks_per_seq]
        """
        base = self.host_kv_cache_block_offsets[pool_id, copy_idx, 0, :]
        if binding_key is not None:
            self._refresh_page_index_bindings()
            base = _translate_page_indices(base, self._host_bindings[binding_key])
        return torch.where(base == BAD_PAGE_INDEX, BAD_PAGE_INDEX, base * scale)

    def _copy_idx_to_device(self, copy_idx: torch.Tensor) -> torch.Tensor:
        num_tables = copy_idx.size(0)
        device_copy_idx = self._device_copy_idx_staging[:num_tables]
        device_copy_idx.copy_(copy_idx, non_blocking=True)
        # Keep the compiled graph independent of the active table count.
        return self._device_copy_idx_staging

    def _copy_scratch_metadata_to_device(
        self,
        scratch_descs_by_pool: list[list[tuple[HalfOpenRange, list[int]] | None]],
        num_contexts: int,
        host_begs_staging: torch.Tensor,
        host_ends_staging: torch.Tensor,
        host_slots_staging: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # shape: [num_pools, num_contexts]
        host_begs = host_begs_staging[:, :num_contexts]
        # shape: [num_pools, num_contexts]
        host_ends = host_ends_staging[:, :num_contexts]
        # shape: [num_pools, num_contexts, num_slots]
        host_slots = host_slots_staging[:, :num_contexts, :]
        host_begs.zero_()
        host_ends.zero_()
        host_slots.zero_()

        for pool_idx, scratch_descs in enumerate(scratch_descs_by_pool):
            for context_idx, entry in enumerate(scratch_descs):
                if entry is None:
                    continue
                scratch_range, slot_ids = entry
                if len(slot_ids) > self._max_scratch_slots:
                    raise RuntimeError(
                        f"Scratch slot count {len(slot_ids)} exceeds staging capacity "
                        f"{self._max_scratch_slots}"
                    )
                host_begs[pool_idx, context_idx] = int(scratch_range.beg)
                host_ends[pool_idx, context_idx] = int(scratch_range.end)
                for slot_idx, slot_id in enumerate(slot_ids):
                    host_slots[pool_idx, context_idx, slot_idx] = int(slot_id)
        # Bound pools: the pool group's scratch ranges, slot ids translated to the pool's own ids.
        for row, (pool_id, binding_key) in enumerate(self._bound_pools, start=self.num_pools):
            host_begs[row] = host_begs[pool_id]
            host_ends[row] = host_ends[pool_id]
            host_slots[row] = _translate_page_indices(
                host_slots[pool_id], self._host_bindings[binding_key]
            )

        self._device_scratch_begs_staging.copy_(host_begs_staging, non_blocking=True)
        self._device_scratch_ends_staging.copy_(host_ends_staging, non_blocking=True)
        self._device_scratch_slots_staging.copy_(host_slots_staging, non_blocking=True)
        # Keep scratch tensor shapes fixed; the device-side mask gates num_contexts.
        return (
            self._device_scratch_begs_staging,
            self._device_scratch_ends_staging,
            self._device_scratch_slots_staging,
        )

    @nvtx_range_debug("dsv4_compute_sliding_block_tables")
    def compute_sliding_block_tables(
        self,
        request_ids: List[int],
        num_contexts: int,
    ) -> None:
        """Compute all per-layer sliding-window block tables for this batch."""
        copy_idx = self.index_mapper.get_copy_index(request_ids, num_contexts, 1)
        num_tables = copy_idx.size(0)
        self._num_tables = num_tables

        scratch_descs_by_pool = None
        if self.enable_swa_scratch_reuse and num_contexts > 0:
            scratch_descs_by_pool = [
                [
                    get_scratch_entry(self.kv_cache_map[req], pool_id)
                    for req in request_ids[:num_contexts]
                ]
                for pool_id in range(self.num_pools)
            ]

        device_copy_idx = self._copy_idx_to_device(copy_idx)
        self._device_kv_cache_block_offsets_input[: self.num_pools].copy_(
            self.host_kv_cache_block_offsets,
            non_blocking=True,
        )
        if self._bound_pools:
            self._refresh_page_index_bindings()
            # Only the batch's rows: the kernels below read no others (rows past num_tables in the
            # fixed-size copy index feed tables nothing copies out).
            rows = device_copy_idx[:num_tables].long()
            offsets = self._device_kv_cache_block_offsets_input
            for row, (pool_id, binding_key) in enumerate(self._bound_pools, start=self.num_pools):
                offsets[row].index_copy_(
                    0,
                    rows,
                    _translate_page_indices(
                        offsets[pool_id].index_select(0, rows),
                        self._device_bindings[binding_key],
                    ),
                )

        if scratch_descs_by_pool is not None:
            scratch_begs, scratch_ends, scratch_slots = self._copy_scratch_metadata_to_device(
                scratch_descs_by_pool,
                num_contexts,
                self._host_scratch_begs_staging,
                self._host_scratch_ends_staging,
                self._host_scratch_slots_staging,
            )
            self._device_num_contexts.fill_(num_contexts)
            torch.ops.trtllm.deepseek_v4_compute_sliding_block_tables_with_scratch(
                self._device_kv_cache_block_offsets_input,
                device_copy_idx,
                self._device_layer_attn_pool_ids,
                self._device_valid_sliding_pool,
                self._device_layer_attn_scales,
                self._device_layer_offsets,
                self._device_scratch_pages,
                scratch_begs,
                scratch_ends,
                scratch_slots,
                self._device_num_contexts,
                self._precomputed_sliding_block_tables,
            )
        else:
            torch.ops.trtllm.deepseek_v4_compute_sliding_block_tables(
                self._device_kv_cache_block_offsets_input,
                device_copy_idx,
                self._device_layer_attn_pool_ids,
                self._device_valid_sliding_pool,
                self._device_layer_attn_scales,
                self._device_layer_offsets,
                self._precomputed_sliding_block_tables,
            )

    @nvtx_range_debug("dsv4_copy_batch_block_offsets")
    def copy_batch_block_offsets(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        beam_width: int,
        num_contexts: int,
        num_seqs: int,
        max_blocks: Optional[int] = None,
    ) -> None:
        """For compatibility with AttentionOp, copy only the SWA block offsets.

        max_blocks is accepted for signature parity with KVCacheManager; the
        copy below is already bounded by the precomputed SWA table width.
        """
        assert beam_width == 1, "DSV4 only supports beam width 1 now"
        assert dst_tensor.is_cuda, "copy_batch_block_offsets expects a CUDA destination"
        dst_tensor.fill_(BAD_PAGE_INDEX)
        dst_tensor[:, :num_seqs, 0, :].copy_(
            self._precomputed_sliding_block_tables[
                :, DeepseekV4AttentionType.SWA.value, :num_seqs, :
            ],
            non_blocking=True,
        )

    @nvtx_range_debug("dsv4_copy_batch_sliding_block_tables")
    def copy_batch_sliding_block_tables(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        num_contexts: int,
        num_seqs: int,
    ) -> None:
        """
        Copy the per-layer block tables for attentions managed in sliding-window mode to the GPU tensor.
        """
        assert dst_tensor.is_cuda, "copy_batch_sliding_block_tables expects a CUDA destination"
        dst_tensor.fill_(BAD_PAGE_INDEX)
        dst_tensor[:, :, :num_seqs, :].copy_(
            self._precomputed_sliding_block_tables[:, :, :num_seqs, :],
            non_blocking=True,
        )

    def get_sparse_offload_descriptors(self) -> dict[int, SparseOffloadLayerDescriptor]:
        """Describe each local ratio-4 layer's complete sparse fetch buffer set."""
        if not self._enable_kv_cache_offload:
            raise ValueError("Sparse offload metadata requires an offload-enabled cache manager")
        local_layers = [
            layer
            for layer in self.pp_layers
            if self._compress_ratios[layer] == DEEPSEEK_V4_SPARSE_RATIO
        ]
        if not local_layers:
            return {}
        if self.use_fp8_ds_mla:
            raise NotImplementedError(
                "Sparse fp8_ds_mla compressed KV requires a selection layout with "
                "separate data and footer-scale regions"
            )
        layout = self._sparse_arena_layout()
        return {
            layer: self._build_sparse_offload_descriptor(
                layout,
                self._layer_attn_to_layer_id[layer, DeepseekV4AttentionType.COMPRESS],
                DeepseekV4AttentionType.COMPRESS.role,
                # A selection names compressed rows of four original tokens each.
                unit_tokens=DEEPSEEK_V4_SPARSE_RATIO,
                scale_role=COMPRESS_BLOCK_SCALE_ROLE if self._use_nvfp4_compress else None,
                name=f"Layer {layer}",
            )
            for layer in local_layers
        }

    def _initialize_sparse_arena_buffers(
        self, layers: dict[int, SparseOffloadLayerDescriptor]
    ) -> None:
        """Cache tensor views over KVCM-owned arena regions before graph capture.

        Each view is [pool_rows, 1, row_elements], so an arena index is also a
        one-row page index. Pool rows cover all leases and buffers, including
        padding roles. Layers sharing a region reuse the same tensor storage.
        KVCM must keep the allocation alive while these views or graphs use it.
        """
        if not layers:
            return
        with torch.cuda.device(self._stream.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Sparse arena views must be initialized before graph capture")
            pool_views: dict[int, torch.Tensor] = {}
            for layer, descriptor in layers.items():
                specs = [
                    (
                        descriptor.data_buffer_index,
                        DataType.UINT8 if self._use_nvfp4_compress else self.dtype,
                        (self.head_dim + self.nvfp4_residual_dim) // 2
                        if self._use_nvfp4_compress
                        else self.head_dim,
                    )
                ]
                if descriptor.scale_buffer_index is not None:
                    specs.append(
                        (
                            descriptor.scale_buffer_index,
                            DataType.FP8,
                            (self.head_dim + self.nvfp4_residual_dim) // NVFP4_VECTOR_SIZE,
                        )
                    )
                views = []
                for index, dtype, row_elements in specs:
                    base = descriptor.arena_base_addresses[index]
                    if base not in pool_views:
                        pool_views[base] = convert_to_torch_tensor(
                            TensorWrapper(
                                base, dtype, (descriptor.arena_row_counts[index], 1, row_elements)
                            )
                        )
                    views.append(pool_views[base])
                self._sparse_arena_buffers[layer] = (views[0], views[1] if len(views) > 1 else None)

    def get_sparse_compress_buffers(
        self, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return cached data/scales arena views indexed by prepared or fetched rows."""
        return self._sparse_arena_buffers[layer_idx]

    def prepare_sparse_compressor_write_indices(
        self, state: SparseOffloadState, layer_idx: int
    ) -> torch.Tensor:
        """Reserve this layer's pinned destinations on the compressor's stream.

        Returns :meth:`prepare_sparse_write_indices`'s int32[B, F], in Batch and
        descriptor buffer order, under the same stream contract. The fused compressor
        uses the data column as a one-row page table for both the data and the NVFP4
        scales; that is sound because their arena geometry matches, which building the
        sparse descriptors checks. Each buffer still uses its own arena base and byte
        stride.
        """
        return self.prepare_sparse_write_indices(state, layer_idx)

    @nvtx_range_debug("dsv4_copy_batch_compress_block_tables")
    def copy_batch_compress_block_tables(
        self,
        dst_tensor: torch.Tensor,
        request_ids: List[int],
        compress_ratio: int,
        beam_width: int,
        num_contexts: int,
        num_seqs: int,
    ) -> None:
        """Build the COMPRESS block table for one compression ratio and copy it to the destination."""
        if self._enable_kv_cache_offload and compress_ratio == DEEPSEEK_V4_SPARSE_RATIO:
            raise RuntimeError("Sparse COMPRESS requires per-buffer arena indices")
        assert beam_width == 1, "DSV4 only supports beam width 1 now"
        copy_idx = self.index_mapper.get_copy_index(request_ids, num_contexts, beam_width)
        staging = self._host_compress_block_tables_staging[compress_ratio]
        if compress_ratio == 4:
            pool_id = self._csa_compress_pool_id
            scale = self._csa_compress_scale
        elif compress_ratio == 128:
            pool_id = self._hca_compress_pool_id
            scale = self._hca_compress_scale
        else:
            raise ValueError(
                f"Unsupported compress ratio {compress_ratio} for copy_batch_compress_block_tables"
            )

        if pool_id is None or scale is None:
            raise RuntimeError(
                f"Missing COMPRESS pool metadata for compress ratio {compress_ratio}"
            )
        binding_key = self._compress_binding_keys.get(compress_ratio)
        staging[:num_seqs] = self._compute_shared_block_table(pool_id, scale, copy_idx, binding_key)
        dst_tensor[:num_seqs].copy_(staging[:num_seqs], non_blocking=True)

    @nvtx_range_debug("dsv4_copy_batch_indexer_compress_block_tables")
    def copy_batch_indexer_compress_block_tables(
        self,
        host_block_table: torch.Tensor,
        request_ids: List[int],
        beam_width: int,
        num_contexts: int,
        num_seqs: int,
    ) -> None:
        """Build the shared INDEXER_COMPRESS compatibility block table."""
        assert beam_width == 1, "DSV4 only supports beam width 1 now"
        copy_idx = self.index_mapper.get_copy_index(request_ids, num_contexts, beam_width)
        pool_id = self._csa_indexer_compress_pool_id
        scale = self._csa_indexer_compress_scale
        if pool_id is None or scale is None:
            raise RuntimeError("Missing INDEXER_COMPRESS pool metadata")
        host_block_table[:num_seqs] = self._compute_shared_block_table(
            pool_id, scale, copy_idx, self._indexer_compress_binding_key
        )

    @staticmethod
    def get_cache_size_per_token(model_config: ModelConfig, mapping: Mapping, **kwargs):
        config = model_config.pretrained_config
        head_dim = config.kv_lora_rank + config.qk_rope_head_dim
        index_head_dim = model_config.sparse_attention_config.index_head_dim
        pp_layers = mapping.pp_layers(model_config.get_num_attention_layers())
        compress_ratios = [
            model_config.sparse_attention_config.compress_ratios[layer] for layer in pp_layers
        ]
        quant_config = model_config.quant_config
        has_nvfp4_compress = bool(
            quant_config is not None and quant_config.quant_mode.has_fp4_kv_cache()
        )
        has_fp8_kv_cache = bool(
            quant_config is not None
            and (quant_config.quant_mode.has_fp8_kv_cache() or has_nvfp4_compress)
        )
        indexer_k_dtype = model_config.sparse_attention_config.indexer_k_dtype
        kv_cache_config = kwargs.get("kv_cache_config")
        use_fp8_ds_mla = (
            kv_cache_config is not None
            and getattr(kv_cache_config, "dtype", "auto") == "fp8_ds_mla"
        )
        offload = model_config.sparse_attention_config.enable_kv_cache_offload
        non_sliding_attn_size_per_token = _estimate_non_sliding_attn_size_per_token(
            head_dim,
            index_head_dim,
            compress_ratios,
            has_fp8_kv_cache,
            indexer_k_dtype=indexer_k_dtype,
            use_fp8_ds_mla=use_fp8_ds_mla,
            has_nvfp4_compress=has_nvfp4_compress,
            offload_sparse_history=offload,
        )
        generation_capacity_headroom = None
        if offload:
            _, generation_capacity_headroom = _get_generation_kv_capacity(
                kwargs.get("spec_config"), is_draft=kwargs.get("is_draft", False)
            )
        swa_size_per_token, swa_size_per_request = _estimate_swa_cache_size(
            head_dim,
            index_head_dim,
            compress_ratios,
            has_fp8_kv_cache,
            kwargs["tokens_per_block"],
            model_config.sparse_attention_config.window_size,
            context=False,
            scratch=False,
            indexer_k_dtype=indexer_k_dtype,
            use_fp8_ds_mla=use_fp8_ds_mla,
            generation_capacity_headroom=generation_capacity_headroom,
        )
        max_batch_size = int(kwargs.get("max_batch_size") or 0)
        # Paused decode requests keep their SWA caches; the static cost
        # covers every resident request, not just the active ones.
        resident_capacity = max_batch_size + int(kwargs.get("gen_preemption_headroom", 0))
        return (
            ceil(non_sliding_attn_size_per_token + swa_size_per_token),
            swa_size_per_request * resident_capacity,
        )

    def _iter_guard_candidate_buffers(
        self,
    ) -> Iterable[Tuple[int, DeepseekV4AttentionType, torch.Tensor]]:
        """Guard-page candidates for DeepSeek-V4's multi-attn-type layers.

        The base hook calls ``get_buffers(layer_idx)``, but this subclass's
        ``get_buffers`` requires an ``attn_type``, so the positional base call
        would raise ``TypeError`` while reserving the guard page. Iterate the
        (layer, attn_type) map instead and yield the ``attn_type`` too: the
        guard page-index lookup needs it (see ``_resolve_guard_candidate``)
        because DSV4 allocates no generic ``Role.KEY`` buffer. De-duplicate
        physical buffers the same way the invalid-value check does.
        """
        buffers_handled = set()
        for (layer, attn), layer_id in self._layer_attn_to_layer_id.items():
            buffer_key = (layer_id, attn.role)
            if buffer_key in buffers_handled:
                continue
            buffers_handled.add(buffer_key)
            buffer = self.get_buffers(layer, attn)
            if buffer is None:
                continue
            yield layer, attn, buffer

    def _resolve_guard_candidate(
        self, candidate: Tuple[int, DeepseekV4AttentionType, torch.Tensor]
    ) -> Tuple[Tuple[int, DataRole], torch.Tensor, List[int]]:
        """Resolve a DeepSeek-V4 guard candidate to ``(key, buffer, pages)``.

        The base path resolves the page index through
        ``get_batch_cache_indices(layer_idx)`` ->
        ``get_page_index_scale(layer_offsets[layer_idx], Role.KEY)``, but DSV4
        allocates no generic ``Role.KEY`` buffer and keys offsets/pools per
        (layer, attn_type), so that lookup raises "Unknown buffer id". Use the
        attn-specific ``get_cache_indices`` instead, which resolves the pool,
        converter and page-index mode from ``_layer_attn_to_layer_id`` and
        ``attn_type.role``.

        Key by ``(layer_id, attn_type.role)`` -- the physical-buffer identity
        the candidate iterator de-duplicates on -- so two distinct attn buffers
        on the SAME model layer do not clobber each other's guard page in
        ``_guard_page_by_layer`` (a bare ``layer_idx`` key would).
        """
        layer, attn, buffer = candidate
        pages = self.get_cache_indices(_GUARD_PAGE_REQUEST_ID, layer, attn)
        layer_id = self._layer_attn_to_layer_id[(layer, attn)]
        return (layer_id, attn.role), buffer, pages

    def _guard_reservation_detail(self) -> str:
        # Report the DSV4-specific shape: guard pages are keyed per physical
        # (layer_id, role) buffer, and one model layer can host several such
        # buffers -- the clobber case the per-buffer key exists to avoid.
        buffers_per_layer: Dict[int, set] = defaultdict(set)
        for layer, attn in self._layer_attn_to_layer_id:
            buffers_per_layer[layer].add((self._layer_attn_to_layer_id[(layer, attn)], attn.role))
        multi = sum(1 for bufs in buffers_per_layer.values() if len(bufs) > 1)
        return (
            f"({len(self._guard_page_by_layer)} attn buffers guarded across "
            f"{len(buffers_per_layer)} model layers; {multi} model layers host "
            f">1 attn buffer)"
        )

    def _iter_cache_cleanup_buffers(
        self,
    ) -> Iterable[tuple[torch.Tensor, torch.Tensor, int | None]]:
        """Yield (rows to scan, full view, guard-page index) for device storage and arena views.

        The rows are the part of the view in its pool's current window: under copy-based
        rebalancing a buffer's view reaches the arena end, and scanning it whole per buffer reads
        the arena once per buffer (minutes at startup). The guard-page index is relative to the
        full view.

        Host-backed sparse history is left out. Nothing reads a row of it before
        a transfer or a write-back fills it, and walking it would cross PCIe for
        every page of the host budget.
        """
        buffers_handled = set()

        # Handle each attention buffer from start to end to traverse the whole
        # KV cache. Multiple attention buffers can now share one cache layer.
        for (layer, attn), layer_id in self._layer_attn_to_layer_id.items():
            first, last = self._buffer_page_range(layer, attn)
            buffers = [((layer_id, attn.role), self.get_buffers(layer, attn), first, last)]
            if self._use_nvfp4_compress and attn == DeepseekV4AttentionType.COMPRESS:
                buffers.append(
                    (
                        (layer_id, COMPRESS_BLOCK_SCALE_ROLE),
                        self.get_compress_scale_buffers(layer),
                        *self.impl.get_page_index_range(layer_id, COMPRESS_BLOCK_SCALE_ROLE),
                    )
                )
            for buffer_key, buffer, first, last in buffers:
                if buffer_key in buffers_handled:
                    continue
                buffers_handled.add(buffer_key)
                if self._enable_kv_cache_offload and self.impl.is_sparse(*buffer_key):
                    continue
                yield buffer[first:last], buffer, self._guard_page_by_layer.get(buffer_key)

        # Arena views span complete GPU pools and can be shared by several layers.
        # Their physical row indices are independent of the host storage guard pages.
        arenas_handled = set()
        for arenas in self._sparse_arena_buffers.values():
            for arena in arenas:
                if arena is None or arena.data_ptr() in arenas_handled:
                    continue
                arenas_handled.add(arena.data_ptr())
                yield arena, arena, None

    @torch.inference_mode()
    def check_invalid_values_in_kv_cache(self, fill_with_zero: bool = False) -> bool:
        if self._enable_kv_cache_offload:
            # Finish cache-stream writeback, which reads the arenas, before
            # scanning or clearing them.
            torch.cuda.current_stream(self._stream.device).wait_stream(self._stream)
        some_checks_unavailable = False
        has_invalid_values = torch.tensor(
            [False], dtype=torch.bool, device=torch.cuda.current_device()
        )
        guarded = []  # (full view, guard page) of every buffer zeroed
        for rows, buffer, guard_page in self._iter_cache_cleanup_buffers():
            if scan_kv_buffer_for_invalid_values(rows, has_invalid_values):
                some_checks_unavailable = True
            if fill_with_zero:
                rows.zero_()
                if guard_page is not None:
                    guarded.append((buffer, guard_page))
        # Warmup scrubs the cache with fill_with_zero before inference; restore
        # every guard-page sentinel once all buffers are zeroed, so the startup
        # warning does not claim a guard that was just wiped (mirrors the base
        # check_invalid_values_in_kv_cache). Buffers of one pool share its rows, so
        # zeroing a later buffer would wipe an earlier one's sentinel.
        if self._guard_page_value is not None:
            for buffer, guard_page in guarded:
                _fill_kv_pages(buffer, [guard_page], self._guard_page_value)
        torch.cuda.synchronize()

        if some_checks_unavailable:
            logger.warning(
                "`torch.isnan` or `torch.isinf` is not implemented for current kv cache dtype, "
                "related checks are skipped"
            )
        return bool(has_invalid_values)
