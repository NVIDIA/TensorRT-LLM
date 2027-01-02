# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 attention backends using the standard TRTLLM sparse contract."""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, cast

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    MLAParams,
    PredefinedAttentionMask,
    merge_attention_forward_args,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream, private_stream
from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter, is_sm_100f
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

from ..params import csa2_indexer_logits_budget
from . import gen_fmha
from .compute import CSA2ComputeCapabilities
from .indexer import CSA2Indexer, full_prefill_workspace_bytes
from .layer_config import CSA2LayerConfig
from .metadata import CSA2TrtllmMetadata, decode_capacity
from .params import (
    CSA2BackendForwardArgs,
    CSA2ForwardState,
    CSA2Layout,
    CSA2Mode,
    CSA2Params,
    resolve_swa_cache_format,
    select_csa2_backend,
)

if TYPE_CHECKING:
    from flashinfer.prefill import (
        BatchPrefillWithPagedKVCacheWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
    )

    from .cache_manager import CSA2CacheManager

_HEAD_DIM = 512
_SWA_TILE = 128
# The main pool's structural ceiling is 6 * 448 = 2688, which 448 * 2**3 already
# covers, so three binades de-saturate it outright. Context spends that exponent
# out of Q's low end (see ``_prepare_native_fp8`` below), and this caps what it
# may spend when a SWA group scale asks for more than the main pool ever can.
_CONTEXT_STAGE_SCALE_MAX_EXPONENT = 3
_CSA2_FP8_KV_CACHE_DTYPES = ("fp8", "fp8_ds_mla")
# From here a ratio-2 staging group's decode step is faster on the ``gen_fmha`` core than on the fused
# decode (GB300, independent or shared selections); ratio-1 groups are slower at any row count.
_GEN_FMHA_MIN_ROWS = 1024  # 1K rows per rank
_GEN_FMHA_COMPRESS_RATIO = 2


@functools.cache
def _fused_context_supported(device: int) -> bool:
    if not hasattr(torch.ops.trtllm, "csa2_sparse_context"):
        return False
    with torch.cuda.device(device):
        return torch.ops.trtllm.csa2_sparse_context_supported()


@functools.cache
def _fused_decode_supported(device: int) -> bool:
    if not hasattr(torch.ops.trtllm, "csa2_sparse_decode"):
        return False
    with torch.cuda.device(device):
        return torch.ops.trtllm.csa2_sparse_decode_supported()


@functools.cache
def _fused_decode_workspace(device: int) -> torch.Tensor:
    """Scratch of ``csa2_sparse_decode`` shared by every layer on ``device``; its size
    depends only on the SM count."""
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up CSA2 fused decode before CUDA Graph capture")
        size = torch.ops.trtllm.csa2_sparse_decode_workspace_size()
        return torch.empty(size, dtype=torch.uint8, device=device)


def _csa2_kv_cache_algo(quant_config) -> QuantAlgo | None:
    """Validate the KV algorithm used for compute staging.

    Both FP8 cache dtype spellings map to the same quantization algorithm;
    persistent SWA encoding is selected separately from the original dtype.
    """
    algo = None if quant_config is None else quant_config.kv_cache_quant_algo
    if algo is None:
        return None
    if algo not in (QuantAlgo.FP8, QuantAlgo.FP8.value):
        raise ValueError("CSA2 accepts only FP8 KV-cache quantization")
    return QuantAlgo.FP8


def _csa2_parent_quant_config(quant_config, native_fp8: bool):
    """Give the inherited trtllm-gen forward a KV algo that matches the staging dtype."""
    algo = QuantAlgo.FP8 if native_fp8 else None
    if quant_config is None:
        return QuantConfig(kv_cache_quant_algo=algo) if native_fp8 else None
    if quant_config.kv_cache_quant_algo == algo:
        return quant_config
    # Rebuild rather than copy: the quantization modes are cached properties.
    return QuantConfig(**{**quant_config.model_dump(), "kv_cache_quant_algo": algo})


class CSA2TrtllmAttention(TrtllmAttention):
    """CSA2 sparse prediction with the inherited native trtllm-gen forward."""

    sparse_params: CSA2Params

    Metadata = CSA2TrtllmMetadata

    @classmethod
    def runtime_workspace_bytes_per_token(cls, model_config, mapping) -> int:
        return CSA2TrtllmMetadata.context_workspace_bytes_per_token(model_config)

    @classmethod
    def runtime_workspace_is_chunked_prefill_bounded(cls, model_config) -> bool:
        # Index prefill gathers the complete compressed prefix of each query chunk.
        return False

    @classmethod
    def runtime_workspace_fixed_bytes(
        cls,
        model_config,
        mapping,
        *,
        max_batch_size: int,
        max_num_tokens: int,
        max_seq_len: int,
        enable_cuda_graph: bool,
    ) -> int:
        if not is_sm_100f() or max_batch_size <= 0 or max_num_tokens <= 0:
            return 0
        layout = CSA2Layout.from_hf_config(model_config.pretrained_config)
        owners = layout.kv_source_layer_ids
        sparse_config = model_config.sparse_attention_config
        provider_params = CSA2Params(
            use_fp8_staging=getattr(sparse_config, "use_fp8_staging", None)
        )
        spec_config = model_config.spec_config
        draft_width = spec_config.tokens_per_gen_step if spec_config is not None else 1
        query_capacity = decode_capacity(max_batch_size, draft_width, max_num_tokens)
        reserve = 0
        # The model loader records kv_cache_config.dtype here; the cache manager resolves
        # the same SWA encoding, so the reservation follows the provider the layers select.
        swa_cache_format = resolve_swa_cache_format(
            getattr(model_config, "extra_attrs", {}).get("kv_cache_dtype", "auto")
        )
        selected_backend = select_csa2_backend(get_sm_version(), provider_params, swa_cache_format)
        if selected_backend == "prims_ts":
            from .prims_ts import workspace_reservation_bytes

            heads = model_config.pretrained_config.num_attention_heads
            if not mapping.enable_attention_dp:
                heads //= mapping.tp_size
            widths = {128}
            if owners:
                widths.add(128 + (layout.index_topk + 127) // 128 * 128)
            device = torch.device("cuda", torch.cuda.current_device())
            # Generation tiles of up to one step's queries take a selection bank, with an
            # owner slot per row of the largest layer's MAIN pool.
            main_pool_rows = (
                max_batch_size
                * max(1, max_seq_len // min(layout.compress_ratios[i] for i in owners))
                if owners
                else 0
            )
            reserve = sum(
                workspace_reservation_bytes(
                    device,
                    heads,
                    width,
                    max_num_tokens,
                    generation_queries=query_capacity,
                    main_pool_rows=main_pool_rows,
                )
                for width in widths
            )
        if not owners:
            return reserve
        # The profiling KV pool can clamp its sequence length below the serving limit.
        serving_length = max(max_seq_len, getattr(model_config, "max_seq_len", None) or 0)
        reserve += full_prefill_workspace_bytes(
            layout, max_num_tokens, serving_length, model_config, mapping
        )
        max_positions = max(1, max_seq_len // min(layout.compress_ratios[i] for i in owners))
        pages = max(1, (max_positions + 63) // 64)
        num_sms = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count

        def arena_bytes(queries: int, page_capacity: int) -> int:
            return CSA2TrtllmMetadata.workspace_reservation_bytes(
                max_batch_size,
                queries,
                page_capacity * 64,
                layout.index_topk,
                num_sms,
                num_owners=len(owners),
                attention_dp=mapping is not None and mapping.enable_attention_dp,
            )

        # Eager arenas grow to a power-of-two page capacity. The graph arena
        # uses exact maximum geometry and is shared across captured batch sizes.
        eager_pages = 1 << (pages - 1).bit_length()
        reserve += arena_bytes(query_capacity, eager_pages)
        if enable_cuda_graph:
            reserve += arena_bytes(query_capacity, pages)
        if layout.index_head_dim == 128:
            columns = -(-max_positions // 256) * 256
            rows = -(-max_num_tokens // 16) * 16
            prefill = min(
                max(csa2_indexer_logits_budget(model_config), 16 * columns), rows * columns
            )
            block = layout.candidate_block_size
            reserve += 4 * (prefill + -(-prefill // block))
            # Pruned caches reject generation and skip decode warmup.
            pruned = getattr(model_config, "extra_attrs", {}).get("csa2_context_swa_layer_limit")
            full_width_decode = pruned is None and (
                enable_cuda_graph
                or getattr(model_config, "modeling_v2_target", None) is not None
                or os.environ.get("TRTLLM_DISAGG_ROLE") != "context"
            )
            if full_width_decode and 1 <= layout.index_heads <= 64:
                # The private prefill pool can stay resident during paged decode.
                decode = min(max_num_tokens, query_capacity) * columns
                reserve += 4 * (decode + -(-decode // min(block, 32)))
            candidate = layout.candidate_source_layer_id
            if candidate is not None:
                # The candidate source publishes, for each of up to max_num_tokens decoder rows,
                # its candidate positions, selected blocks and sparse blocks for its consumers.
                sparse = next((b for b in (16, 8) if block % b == 0), 0)
                positions = max(1, max_seq_len // layout.compress_ratios[candidate])
                width = min(layout.candidate_topk_blocks, -(-positions // block)) * block
                if sparse:
                    width = -(-width // (4 * sparse)) * 4 * sparse
                sparse_words = width // sparse + 1 if sparse else 0
                reserve += (
                    4 * max_num_tokens * (width + layout.candidate_topk_blocks + sparse_words)
                )
        tp = mapping.tp_size if mapping is not None and not mapping.enable_attention_dp else 1
        heads_tp = getattr(model_config.pretrained_config, "num_attention_heads", 0) // max(tp, 1)
        if (
            selected_backend == "trtllm"
            and swa_cache_format == "swa"
            and heads_tp == 8
            and layout.window_size == _SWA_TILE
            and layout.index_topk == 512
        ):
            from .direct_decode import H8_MAX_ROWS, h8_sm103_enabled, main_rows_bytes

            dev = torch.device("cuda", torch.cuda.current_device())
            if h8_sm103_enabled(dev.index):
                row_bytes = main_rows_bytes(8, _SWA_TILE, 512, dev)
                direct_rows = min(H8_MAX_ROWS, max_num_tokens)
                reserve += direct_rows * row_bytes
                if enable_cuda_graph:
                    reserve += direct_rows * row_bytes
        return reserve

    def __init__(
        self,
        layer_idx: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int = 1,
        sparse_params: CSA2Params | None = None,
        mla_params: MLAParams | None = None,
        **kwargs,
    ) -> None:
        if head_dim != _HEAD_DIM:
            raise ValueError("CSA2 TRTLLM sparse MLA requires head_dim=512")
        if num_kv_heads != 1:
            raise ValueError("CSA2 TRTLLM sparse MLA requires one KV head")
        requested_dtype = kwargs.get("kv_cache_dtype", "auto")
        swa_cache_format = resolve_swa_cache_format(requested_dtype)
        quant_config = kwargs.get("quant_config")
        requested_algo = _csa2_kv_cache_algo(quant_config)
        sparse_params = sparse_params or CSA2Params()
        compute_backend = select_csa2_backend(get_sm_version(), sparse_params, swa_cache_format)
        if compute_backend == "prims_ts" and not 0 < num_heads <= 128:
            raise ValueError("CSA2 PrimTS sparse MLA supports up to 128 query heads")
        if compute_backend == "trtllm" and not is_sm_100f():
            raise ValueError("CSA2 trtllm-gen requires an SM100-family GPU")
        # Persistent SWA format and compute staging are independent. Both FP8
        # dtype spellings request native E4M3 staging when that provider supports
        # it; the FP8 quantization algorithm does the same under ``auto``.
        # Flash helpers stage BF16. PrimTS decodes directly to native E4M3
        # operands, while the separate custom packed kernel uses BF16 operands.
        fp8_requested = requested_dtype in _CSA2_FP8_KV_CACHE_DTYPES or (
            requested_dtype == "auto" and requested_algo is QuantAlgo.FP8
        )
        staging_supported = (
            compute_backend == "trtllm" and not sparse_params.use_packed_sparse_attention
        )
        if sparse_params.use_fp8_staging and not staging_supported:
            raise ValueError("CSA2 FP8 staging requires trtllm-gen without packed attention")
        use_fp8_staging = (
            staging_supported
            if sparse_params.use_fp8_staging is None
            else sparse_params.use_fp8_staging
        )
        native_fp8 = fp8_requested and use_fp8_staging
        staging_dtype = torch.float8_e4m3fn if native_fp8 else torch.bfloat16
        kwargs["kv_cache_dtype"] = "fp8" if native_fp8 else "auto"
        kwargs["quant_config"] = _csa2_parent_quant_config(quant_config, native_fp8)
        self.indexer = None
        if mla_params is None:
            mla_params = MLAParams(
                q_lora_rank=1280,
                kv_lora_rank=448,
                qk_nope_head_dim=448,
                qk_rope_head_dim=64,
                v_head_dim=512,
                rope_append=False,
            )
        if (
            mla_params.kv_lora_rank,
            mla_params.qk_nope_head_dim,
            mla_params.qk_rope_head_dim,
            mla_params.v_head_dim,
            mla_params.rope_append,
        ) != (448, 448, 64, 512, False):
            raise ValueError(
                "CSA2 TRTLLM MLA requires rank/nope 448, RoPE 64, V 512 and rope_append=False"
            )
        # FP8 context tiles that stage the shared E4M3 bank run one fused kernel
        # (``forward_fused_context``) instead of the trtllm-gen context FMHA. PrimTS leaves
        # them to that kernel too on the unit-scale E4M3 SWA records of the ``fp8`` KV cache,
        # the FP8 format it reads: its context tiles that get a shared bank stage it in E4M3
        # (``query_tile_metadata``), wherever native FP8 staging would.
        context_fp8 = native_fp8 or (
            compute_backend == "prims_ts"
            and fp8_requested
            and swa_cache_format == "swa_fp8"
            and sparse_params.use_fp8_staging is not False
        )
        fused_context = (
            context_fp8
            and num_heads == 64
            and _fused_context_supported(torch.cuda.current_device())
        )
        # Module generation tiles read the packed pools with one fused kernel
        # (``forward_fused_decode``) instead of staging. It takes 64 query heads,
        # 528-byte scaled SWA records, an even SWA window and main selections in
        # 64-key blocks.
        layout = sparse_params.layout
        fused_decode = (
            staging_supported
            and swa_cache_format == "swa"
            and num_heads == 64
            and layout is not None
            and layout.window_size % 2 == 0
            and layout.index_topk % 64 == 0
            and _fused_decode_supported(torch.cuda.current_device())
        )
        # The layers of ratio-2 staging groups (an index source and its Reuse layers) stage
        # generation tiles of _GEN_FMHA_MIN_ROWS rows and more in one E4M3 bank for the ``gen_fmha`` core.
        layer = (
            layout.layer(layer_idx)
            if layout is not None and 0 <= layer_idx < len(layout.compress_ratios)
            else None
        )
        gen_fmha_layer = (
            native_fp8 and layer is not None and layer.compress_ratio == _GEN_FMHA_COMPRESS_RATIO
        )

        super().__init__(
            layer_idx,
            num_heads,
            head_dim,
            num_kv_heads=num_kv_heads,
            sparse_params=sparse_params,
            mla_params=mla_params,
            extensions=(
                CSA2LayerConfig(
                    compute_backend=compute_backend,
                    swa_cache_format=swa_cache_format,
                    staging_dtype=staging_dtype,
                    fused_context=fused_context,
                    fused_decode=fused_decode,
                    _is_swa_layer=layer is not None and layer.mode == CSA2Mode.SWA,
                    gen_fmha_layer=gen_fmha_layer,
                ),
                *kwargs.pop("extensions", ()),
            ),
            **kwargs,
        )
        self.attn_layer_config.local_layer_idx = 0  # one physical compute-pool slot in this view

    @property
    def sparse_params(self) -> CSA2Params:
        return cast(CSA2Params, self.attn_layer_config.sparse_params)

    @property
    def kv_input_mode(self) -> Literal["staged", "packed"]:
        """PrimTS consumes persistent packed records, not native KV staging."""
        return "packed" if self.attn_layer_config.compute_backend == "prims_ts" else "staged"

    @property
    def native_fp8(self) -> bool:
        """Whether trtllm-gen consumes E4M3 staging, independently of persistent SWA."""
        return self.attn_layer_config.staging_dtype == torch.float8_e4m3fn

    def query_tile_metadata(
        self,
        source: CSA2TrtllmMetadata,
        q: torch.Tensor,
        extra_width: int,
        *,
        query_start: int,
        layer_idx: int,
    ) -> CSA2TrtllmMetadata:
        """``source``'s compute metadata of the module tile ``q`` ([rows, heads, 512]) from row
        ``query_start``: staged in ``staging_dtype``, or packed for PrimTS. A PrimTS context tile
        that the fused context kernel serves stages its shared E4M3 bank instead
        (``runs_fused_context``)."""
        return source.get_query_tile_metadata(
            q,
            extra_width,
            query_start,
            staging_dtype=self.attn_layer_config.staging_dtype,
            layer_idx=layer_idx,
            kv_input_mode=self.kv_input_mode,
            stage_shared_context=self.kv_input_mode == "packed"
            and self.attn_layer_config.fused_context,
        )

    def update_quant_config(self, new_quant_config):
        """Rebuild the shared dispatcher, then apply CSA2's provider policy."""
        from ...fmha.fallback import NATIVE_FMHA_LIBS

        # A later quantization config cannot change the persistent formats or
        # the staging dtype chosen at construction; only FP8 KV is meaningful
        # and it is normalized to the staging dtype actually in use.
        _csa2_kv_cache_algo(new_quant_config)
        super().update_quant_config(_csa2_parent_quant_config(new_quant_config, self.native_fp8))
        native = (
            self.attn_layer_config.compute_backend == "trtllm"
            and not self.sparse_params.use_packed_sparse_attention
        )
        self._fmha_manager.fmha_libs = [
            provider
            for provider in self._fmha_manager.fmha_libs
            if native and isinstance(provider, NATIVE_FMHA_LIBS)
        ]
        if native and not self._fmha_manager.fmha_libs:
            raise ValueError(
                "CSA2 native attention requires the native FMHA libraries to be enabled"
            )

    def forward(self, q, k, v, metadata, forward_args=None, **kwargs):
        args = merge_attention_forward_args(forward_args, kwargs)
        if self.direct_decode_applies(q, metadata, args):
            return self._forward_direct(q, metadata, args)
        if not self.native_fp8 and not self.runs_fused_context(metadata):
            return super().forward(q, k, v, metadata, forward_args=forward_args, **kwargs)
        state = getattr(args.sparse_backend_args, "state", None)
        if state is not None and state.query_rope is not None:
            raise ValueError("Only the CSA2 direct decode applies the query RoPE itself")
        if self.gen_fmha_applies(q, metadata, args):
            return self._forward_gen_fmha(q, metadata, args)
        if args.attention_input_type == AttentionInputType.context_only:
            # Each FP8 context call needs a fresh AttentionForwardArgs: the sparse
            # hook writes quant_scale_qkv (and optional quant_q_buffer) in place,
            # so reusing the same carrier hits the check below.
            if args.quant_scale_qkv is not None or args.quant_q_buffer is not None:
                raise ValueError("CSA2 FP8 context expects unquantized BF16 Q")
            if self.runs_fused_context(metadata):
                return self.forward_fused_context(q, metadata, args)
        return super().forward(q, k, v, metadata, forward_args=args)

    def runs_fused_context(self, metadata: CSA2TrtllmMetadata) -> bool:
        """Whether a context tile with this metadata runs ``forward_fused_context``: a tile that
        stages the shared E4M3 bank, under either provider."""
        return (
            self.attn_layer_config.fused_context
            and metadata.shared_plan is not None
            and metadata.kv_input_mode == "staged"
            and metadata.staging_dtype == torch.float8_e4m3fn
        )

    def fused_context_writes_mxfp8(self, unit_q: bool, groups: int, device_index: int) -> bool:
        """Whether this fused context tile can produce the grouped block-32 projection input."""
        return (
            self.attn_layer_config._is_swa_layer
            and unit_q
            and groups == 8
            and gen_fmha.sm103_engine_supported(device_index)
        )

    def direct_decode_applies(self, q, metadata, forward_args) -> bool:
        """Whether this tile takes the direct sparse decode (``direct_decode.py``) instead of
        FP8 staging and the native FMHA.

        The single decision point, a pure function of what a captured graph fixes: generation
        tiles of forwards without context tokens (which keeps the decoder passes of context
        workers out) with at most ``direct_decode_max_rows`` query rows on this rank (16 in
        general, up to 64 for SM103 TP8 8-head geometry). Every layer of such a forward takes it,
        so a staging group never sees part of a forward staged.
        """
        inputs = forward_args.sparse_backend_args
        state = getattr(inputs, "state", None)
        context_tokens = metadata.num_contexts if state is None else state.metadata.num_ctx_tokens
        swa_width = _SWA_TILE
        main_width = metadata.num_sparse_topk - _SWA_TILE
        if isinstance(inputs, CSA2BackendForwardArgs) and inputs.swa_indices is not None:
            swa_width = int(inputs.swa_indices.shape[1]) if inputs.swa_indices.ndim == 2 else 0
            main_width = (
                int(inputs.topk_indices.shape[1])
                if inputs.topk_indices is not None and inputs.topk_indices.ndim == 2
                else 0
            )
        return (
            isinstance(inputs, CSA2BackendForwardArgs)
            and forward_args.attention_input_type == AttentionInputType.generation_only
            and metadata.num_contexts == 0
            and metadata.shared_plan is None
            # A module's tile of this backend: PrimTS plans packed tiles, native ones staged.
            and metadata.kv_input_mode == self.kv_input_mode
            and self.direct_decode_serves(
                metadata.num_tokens,
                context_tokens,
                main_width,
                q.device,
                swa_width,
            )
        )

    def direct_decode_serves(
        self, rows, context_tokens, main_width, device, swa_width: int = _SWA_TILE
    ) -> bool:
        """The forward-level part of ``direct_decode_applies``: the module asks it before
        projecting, to leave the query RoPE to the launch. The launch decodes either SWA format;
        native FP8 staging takes it for legacy scaled SWA records only (payload-only FP8 uses
        the format-aware staging path), and PrimTS, which reads the packed pools too, for both.
        For PrimTS the launch saturates the keys as its packed kernels do (``saturate``), so a
        request attends the same keys whatever its step's row count.
        """
        from . import direct_decode as dd

        params = self.sparse_params
        if params is None:
            return False
        lo = getattr(params, "layout", None)
        h8 = swa_width == _SWA_TILE and (
            lo is None
            or (
                getattr(lo, "window_size", None) == _SWA_TILE
                and (not main_width or getattr(lo, "index_topk", None) == 512)
            )
        )
        attn_layer_config = self.attn_layer_config
        cap = dd.direct_decode_max_rows(
            self.num_heads,
            swa_width,
            main_width,
            device,
            swa_scaled=attn_layer_config.swa_cache_format == "swa",
            saturate=attn_layer_config.compute_backend == "prims_ts",
        )
        max_rows = cap if h8 else dd.MAX_ROWS
        return (
            (
                (self.native_fp8 and attn_layer_config.swa_cache_format == "swa")
                or (
                    attn_layer_config.compute_backend == "prims_ts"
                    and attn_layer_config.swa_cache_format in ("swa", "swa_fp8")
                )
            )
            and not getattr(params, "use_packed_sparse_attention", False)
            and context_tokens == 0
            and 0 < rows <= max_rows
            and dd.direct_decode_fits(self.num_heads, swa_width, main_width)
            and dd.direct_decode_device_supported(device)
        )

    def direct_decode_carveout(self, main_width, device) -> int:
        """Shared-memory carveout (percent) an SM100/SM103 keys-as-M direct decode of this
        geometry runs at; 0 for the driver's choice."""
        from .direct_decode import _ROOM_CARVEOUT, _datacenter_blackwell, _uses_keys_as_m

        engaged = _datacenter_blackwell(device.index) and _uses_keys_as_m(
            self.num_heads, _SWA_TILE, main_width, device.index
        )
        return _ROOM_CARVEOUT if engaged else 0

    def gen_fmha_applies(self, q, metadata, forward_args) -> bool:
        """Whether this staged tile runs the ``gen_fmha`` generation core instead of the
        native cubin: a ``gen_fmha_layer``'s generation tile of a forward without context tokens
        (see ``gen_fmha_serves``) whose staging pools the metadata allocated as one bank. Like
        ``direct_decode_applies``, a pure function of what a captured graph fixes."""
        from .gen_fmha import staging_bank

        inputs = forward_args.sparse_backend_args
        state = getattr(inputs, "state", None)
        context_tokens = metadata.num_contexts if state is None else state.metadata.num_ctx_tokens
        return (
            isinstance(inputs, CSA2BackendForwardArgs)
            and forward_args.attention_input_type == AttentionInputType.generation_only
            and metadata.num_contexts == 0
            and metadata.shared_plan is None
            and self.gen_fmha_serves(
                metadata.num_tokens,
                context_tokens,
                metadata.num_sparse_topk - _SWA_TILE,
                q.device,
            )
            and staging_bank(metadata) is not None
        )

    def gen_fmha_serves(self, rows, context_tokens, main_width, device) -> bool:
        """The forward-level part of ``gen_fmha_applies``: the module asks it before projecting, to
        stage the tile for the core (instead of the fused decode) and have the core write the O-A
        input. A ``gen_fmha_layer``'s tiles from _GEN_FMHA_MIN_ROWS rows."""
        return (
            self.attn_layer_config.gen_fmha_layer
            and rows >= _GEN_FMHA_MIN_ROWS
            and context_tokens == 0
            and CSA2TrtllmMetadata.gen_fmha_tile(
                self.num_heads, _SWA_TILE + main_width, self.attn_layer_config.staging_dtype, device
            )
        )

    def _forward_gen_fmha(self, q, metadata, forward_args):
        """Stage this tile with its indices as bank rows, then attend with the ``gen_fmha`` core."""
        from .gen_fmha import gen_sparse_attention, validate_gen_fmha_pre_staging

        count = metadata.num_tokens
        state = getattr(forward_args.sparse_backend_args, "state", None)
        mxfp8 = None if state is None else state.output_mxfp8
        if mxfp8 is None and forward_args.output is not None:
            validate_gen_fmha_pre_staging(
                q,
                count,
                self.num_heads,
                forward_args.output,
                sinks=forward_args.attention_sinks,
                projected_quant_q=getattr(
                    forward_args.sparse_backend_args, "projected_quant_q", None
                ),
            )
        if forward_args.output is None:
            forward_args.output = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        self.sparse_attn_predict(q, None, metadata, forward_args, bank=True)
        gen_sparse_attention(
            forward_args.quant_q_buffer.view(count, self.num_heads, _HEAD_DIM),
            metadata,
            forward_args.attention_sinks,
            None
            if mxfp8 is not None
            else forward_args.output.view(count, self.num_heads, _HEAD_DIM),
            mxfp8,
        )
        if mxfp8 is not None:
            state.output_mxfp8_written = True
        return forward_args.output

    def _forward_direct(self, q, metadata, forward_args):
        """Publish this layer's rows (and run its indexer), then attend the selected packed rows
        in one launch. Nothing is staged, so no staging scale is derived."""
        from .direct_decode import direct_sparse_decode, main_rows_bytes

        self._validate_helper_output(q, forward_args)
        module = forward_args.sparse_backend_args
        rows_written = module.state is not None and module.query_start == 0
        inputs = self.prepare_sparse_inputs(q, metadata, forward_args)
        ready = rows_written
        if module.query_ready is not None:
            module.query_ready.wait()
            ready = False
        layout = self.sparse_params.layout
        reuse = layout is not None and layout.layer(self.layer_idx).mode == CSA2Mode.REUSE
        query = q.view(metadata.num_tokens, self.num_heads, _HEAD_DIM)
        output = forward_args.output
        state = module.state
        # A Reuse layer's main rows, selections and exported slots come from earlier layers: final
        # once the cache write launched here has passed its own dependency wait, query ready or not.
        main_ready = (
            (ready or (rows_written and is_blackwell_datacenter()))
            and reuse
            and inputs.main_mapping is not None
        )
        # SM100/SM103 attention TP: a Full layer's decode starts once its selections are final; a
        # programmatic edge from the indexer's stream would start it early but resume it late.
        mapping = getattr(state.metadata if state is not None else metadata, "mapping", None)
        plain_edge = (
            layout is not None
            and layout.layer(self.layer_idx).mode == CSA2Mode.FULL
            and is_blackwell_datacenter()
            and not (mapping is not None and mapping.enable_attention_dp)
        )
        row_image_bytes = 0
        if inputs.main_mapping is not None and inputs.topk_indices is not None:
            row_image_bytes = main_rows_bytes(
                self.num_heads,
                int(inputs.swa_indices.shape[1]),
                int(inputs.topk_indices.shape[1]),
                q.device,
                saturate=self.attn_layer_config.compute_backend == "prims_ts",
            )
        inputs, slots_out, row_images = self._exported_slots(
            inputs, metadata, module, row_image_bytes
        )
        out_mxfp8 = None if state is None else state.direct_h8_mxfp8
        result = direct_sparse_decode(
            query,
            inputs.swa_pool,
            inputs.swa_indices,
            inputs.main_pool,
            inputs.topk_indices,
            forward_args.attention_sinks,
            1.0 / (self.attn_layer_config.q_scaling * math.sqrt(_HEAD_DIM)),
            main_mapping=inputs.main_mapping,
            output=None if output is None or out_mxfp8 is not None else output.view_as(query),
            inputs_ready=ready,
            main_ready=main_ready,
            plain_edge=plain_edge,
            query_rope=None if state is None else state.query_rope,
            output_rope=state is not None and state.output_rope,
            slots_out=slots_out,
            rows_out=row_images if slots_out is not None else None,
            rows_in=row_images if main_ready else None,
            saturate=self.attn_layer_config.compute_backend == "prims_ts",
            out_mxfp8=out_mxfp8,
        )
        return result.reshape(query.shape[0], -1)

    def _exported_slots(
        self, inputs, metadata, module, row_image_bytes
    ) -> tuple[CSA2BackendForwardArgs, torch.Tensor | None, torch.Tensor | None]:
        """An index source's direct decode exports the slots its mapped selections resolve to
        (``slots_out``) and, with ``row_image_bytes`` per query row, its decoded main rows (the
        returned row images); a Reuse layer of that source attends those slots unmapped and loads
        those rows. Both layers have one cache owner and compression ratio, so the same visible
        lengths and main rows."""
        layout = self.sparse_params.layout
        state = module.state
        if layout is None or state is None or inputs.main_mapping is None:
            return inputs, None, None
        source = state.metadata
        exported = source.csa2_direct_slots
        layer = layout.layer(self.layer_idx)
        start, count = module.query_start, metadata.num_tokens
        if layer.mode == CSA2Mode.REUSE:
            slots = exported.get(layer.index_source)
            if slots is None or slots.shape[1] != inputs.topk_indices.shape[1]:
                return inputs, None, None
            inputs = replace(inputs, topk_indices=slots[start : start + count], main_mapping=None)
            exporter = source.csa2_direct_rows
            if exporter is None or exporter[0] != layer.index_source:
                return inputs, None, None
            row_images = exporter[1]
            if row_images.shape[1] != row_image_bytes:
                return inputs, None, None
            return inputs, None, row_images[start : start + count]
        slots = source._get_csa2_buffer(
            f"direct_slots/{self.layer_idx}",
            (state.swa_kv.shape[0], inputs.topk_indices.shape[1]),
            torch.int64,
        )
        exported[self.layer_idx] = slots
        if not row_image_bytes:
            return inputs, slots[start : start + count], None
        from .direct_decode import direct_decode_max_rows

        # One buffer serves every source, so only its latest exporter is recorded; the next source
        # stores its rows after its dependency wait, when the previous source's Reuse decodes completed.
        total, w = state.swa_kv.shape[0], int(inputs.topk_indices.shape[1])
        cap = direct_decode_max_rows(
            self.num_heads,
            _SWA_TILE,
            w,
            inputs.swa_pool.device,
            swa_scaled=self.attn_layer_config.swa_cache_format == "swa",
            saturate=self.attn_layer_config.compute_backend == "prims_ts",
        )
        floor = min(cap, max(source.max_num_tokens, total))
        row_images = source._get_csa2_buffer(
            "direct_rows", (max(floor, total), row_image_bytes), torch.uint8
        )[:total]
        source.csa2_direct_rows = (self.layer_idx, row_images)
        return inputs, slots[start : start + count], row_images[start : start + count]

    def forward_fused_context(self, q, metadata, forward_args):
        """FP8 context attention of a shared-bank tile with one fused kernel.

        Staging is the trtllm-gen path's; the kernel then attends each query to
        its bank rows, quantizing BF16 Q with the staging scale on load to the
        bytes the context FP8 quantizer writes. Returns BF16 [count, heads * 512],
        or None after writing the requested grouped FP8 or MXFP8 projection input.
        """
        self.sparse_attn_predict(q, None, metadata, forward_args)
        count = metadata.num_tokens
        quant_q = forward_args.quant_q_buffer
        state = getattr(forward_args.sparse_backend_args, "state", None)
        projection = None if state is None else state.output_fp8
        if projection is None and state is not None:
            projection = state.output_mxfp8
        if projection is not None:
            data, scale, positions, cos_sin = projection
            torch.ops.trtllm.csa2_sparse_context(
                metadata.shared_pool,
                (q if quant_q is None else quant_q).view(count, self.num_heads, _HEAD_DIM),
                forward_args.quant_scale_qkv if quant_q is None else None,
                metadata.prepared_indices,
                metadata.prepared_lens,
                metadata.mla_bmm1_scale,
                metadata.mla_bmm2_scale,
                forward_args.attention_sinks,
                data,
                scale,
                positions,
                cos_sin,
                full_swa_window=(
                    self.attn_layer_config._is_swa_layer and state.metadata.csa2_full_swa_window
                ),
            )
            if state.output_fp8 is not None:
                state.output_fp8_written = True
            else:
                state.output_mxfp8_written = True
            return None
        output = forward_args.output if forward_args.output is not None else torch.empty_like(q)
        torch.ops.trtllm.csa2_sparse_context(
            metadata.shared_pool,
            (q if quant_q is None else quant_q).view(count, self.num_heads, _HEAD_DIM),
            forward_args.quant_scale_qkv if quant_q is None else None,
            metadata.prepared_indices,
            metadata.prepared_lens,
            metadata.mla_bmm1_scale,
            metadata.mla_bmm2_scale,
            forward_args.attention_sinks,
            output.view(count, self.num_heads, _HEAD_DIM),
        )
        return output

    def create_output(self, q, *, is_quantize_output, **kwargs):
        if self.native_fp8 and (is_quantize_output or q.dtype != torch.bfloat16):
            raise ValueError("CSA2 native FP8 attention requires BF16 output")
        return super().create_output(q, is_quantize_output=is_quantize_output, **kwargs)

    def prepare_sparse_inputs(
        self,
        q: torch.Tensor,
        metadata: CSA2TrtllmMetadata,
        forward_args: AttentionForwardArgs,
    ) -> CSA2BackendForwardArgs:
        fused_context = self.runs_fused_context(metadata)
        if (self.native_fp8 or fused_context) and (
            forward_args.out_scale is not None
            or forward_args.out_scale_sf is not None
            or forward_args.output_sf is not None
            or forward_args.enable_dsv4_epilogue_fusion
            or (forward_args.output is not None and forward_args.output.dtype != torch.bfloat16)
        ):
            raise ValueError("CSA2 native FP8 attention requires unquantized BF16 output")
        # PrimTS stages only the context tiles of the fused context kernel.
        if metadata.kv_input_mode != self.kv_input_mode and not fused_context:
            raise ValueError("CSA2 tile KV input mode must match its attention backend")
        staging_dtype = (
            torch.float8_e4m3fn if fused_context else self.attn_layer_config.staging_dtype
        )
        if metadata.kv_input_mode == "staged" and metadata.swa_pool.dtype != staging_dtype:
            raise ValueError("CSA2 tile staging dtype must match its attention backend")
        count = metadata.num_tokens
        if (
            q.shape != (count, self.num_heads * _HEAD_DIM)
            or q.dtype != torch.bfloat16
            or metadata.num_query_heads != self.num_heads
        ):
            raise ValueError("CSA2 Q geometry/dtype must match its BF16 metadata")
        # SM100/SM103: the row write releases a direct decode early; it reads rows after its wait.
        release = is_blackwell_datacenter() and self.direct_decode_applies(
            q, metadata, forward_args
        )
        inputs = self._resolve_sparse_inputs(count, forward_args, release_after_wait=release)
        if metadata._csa2_device != q.device:
            raise ValueError("CSA2 Q and metadata must be on the same CUDA device")
        return inputs

    def publish_layer_rows(
        self, state: CSA2ForwardState, *, release_after_wait: bool = False
    ) -> CSA2ForwardState:
        """Publish an entered layer's SWA (and a Full layer's global) rows in one quantize launch
        that also packs an unpacked ``state.index_q``; returns ``state`` with packed queries.
        ``release_after_wait`` as in ``CSA2CacheManager.write_layer_rows``."""
        source = state.metadata
        layer = self.sparse_params.layout.layer(self.layer_idx)
        global_rows = None
        if layer.mode == CSA2Mode.FULL and self.layer_idx in source.csa2_precomputed_kv_layers:
            if state.main_kv is not None or state.index_k is not None:
                raise ValueError("CED precomputed global KV must not be projected twice")
        elif layer.mode == CSA2Mode.FULL:
            if state.main_kv is None or state.index_k is None:
                raise ValueError("Full mode requires main and index rows, including empty rows")
            global_rows = (
                layer.kv_source,
                source.csa2_main_write_slots[layer.kv_source],
                state.main_kv,
                state.index_k,
                state.main_transform,
                state.index_transform,
            )
        elif state.main_kv is not None or state.index_k is not None:
            raise ValueError("Only Full mode may write shared main/index caches")
        pack_queries = (
            layer.mode in (CSA2Mode.FULL, CSA2Mode.REINDEX)
            and state.index_q is not None
            and state.index_q_scale is None
        )
        packed = source.kv_cache_manager.write_layer_rows(
            self.layer_idx,
            source.csa2_swa_write_slots[self.layer_idx],
            state.swa_kv,
            state.swa_transform,
            global_rows=global_rows,
            index_q=state.index_q if pack_queries else None,
            release_after_wait=release_after_wait,
        )
        if packed is not None:
            state = replace(state, index_q=packed[0], index_q_scale=packed[1])
        return state

    def _resolve_sparse_inputs(
        self, count: int, forward_args: AttentionForwardArgs, *, release_after_wait: bool = False
    ) -> CSA2BackendForwardArgs:
        """Publish a module tile's cache rows, run its indexer and return its selections;
        ``release_after_wait``: the direct decode follows the rows (``prepare_sparse_inputs``)."""
        inputs = forward_args.sparse_backend_args
        if not isinstance(inputs, CSA2BackendForwardArgs):
            raise TypeError("CSA2 requires CSA2BackendForwardArgs")
        swa_cache_format = self.attn_layer_config.swa_cache_format
        if inputs.swa_cache_format is not None and inputs.swa_cache_format != swa_cache_format:
            raise ValueError("CSA2 input SWA format must match its attention backend")
        if inputs.swa_cache_format is None:
            # Module tiles build fresh inputs that already carry the format.
            inputs = replace(inputs, swa_cache_format=swa_cache_format)
        if forward_args.attention_input_type not in (
            AttentionInputType.context_only,
            AttentionInputType.generation_only,
        ):
            raise ValueError("CSA2 compute tiles must contain one attention phase")
        if inputs.state is not None:
            state = inputs.state
            source = state.metadata
            manager = cast("CSA2CacheManager", source.kv_cache_manager)
            if manager.swa_cache_format != swa_cache_format:
                raise ValueError("CSA2 cache manager SWA format must match its attention backend")
            layout = self.sparse_params.layout
            if layout is None:
                raise ValueError("CSA2 module inputs require the model layout")
            layer = layout.layer(self.layer_idx)
            start, end = inputs.query_start, inputs.query_start + count
            if start == 0 and not state.rows_published:
                source.enter_layer(layer)
                # A SWA / Reuse layer writes only its SWA rows, always here (main_ready relies on
                # it); a Full layer's also writes shared main / index rows and releases at its end.
                state = self.publish_layer_rows(
                    state,
                    release_after_wait=release_after_wait
                    and layer.mode in (CSA2Mode.SWA, CSA2Mode.REUSE),
                )
            logical = None
            if layer.mode in (CSA2Mode.FULL, CSA2Mode.REINDEX):
                if state.index_q is None or state.index_weights is None:
                    raise ValueError("Full/Reindex mode requires index queries and weights")
                if self.indexer is None:
                    self.indexer = CSA2Indexer(
                        layout,
                        self.layer_idx,
                        state.index_q.shape[1],
                        state.index_q.shape[-1] * (2 if state.index_q_scale is not None else 1),
                        options=self.sparse_params,
                    )
                # Indexer phases and TP query splitting use the complete model
                # batch. FMHA query tiles only consume the published selections.
                if start == 0:
                    self.indexer(state, 0, state.swa_kv.shape[0])
                logical = source.csa2_indices[self.layer_idx][start:end]
            elif layer.mode == CSA2Mode.REUSE:
                if layer.index_source not in source.csa2_indices:
                    raise ValueError("CSA2 index source did not run in this forward")
                indices = source.csa2_indices[layer.index_source]
                if indices.shape[0] != state.swa_kv.shape[0]:
                    raise ValueError("CSA2 Reuse rows must match their source's packed query order")
                logical = indices[start:end]
            slots = None
            mapping = None
            if logical is not None:
                visible = source.csa2_visible_lengths[self.layer_idx][start:end]
                if self.kv_input_mode == "packed" or self._native_slot_mapping(logical):
                    # Packed PrimTS metadata and native staging each resolve
                    # logical rows through the owner's live page table.
                    owner = source.csa2_kv_sources[self.layer_idx]
                    slots = logical
                    mapping = (
                        source.csa2_global_page_tables[owner],
                        source.csa2_global_page_sizes[owner],
                        source.csa2_global_max_positions[owner],
                        source.csa2_token_requests[start:end],
                        visible,
                    )
                else:
                    slots = source.global_slot_tile(
                        self.layer_idx, start, end, logical, visible_lengths=visible
                    )
            inputs = CSA2BackendForwardArgs(
                projected_quant_q=inputs.projected_quant_q,
                projected_q_unit_scale=inputs.projected_q_unit_scale,
                projected_q_amax=inputs.projected_q_amax,
                swa_pool=manager.get_swa_buffer(self.layer_idx),
                swa_cache_format=swa_cache_format,
                swa_indices=source.csa2_swa_indices[self.layer_idx][start:end],
                main_pool=None if logical is None else manager.get_main_buffer(layer.kv_source),
                topk_indices=slots,
                main_logical_indices=logical,
                main_mapping=mapping,
                stage_group=(layer.kv_source, layer.index_source, start),
                state=state,
                output_position_ids=(
                    None
                    if state.output_position_ids is None
                    else state.output_position_ids[start:end]
                ),
                output_rotary_cos_sin=state.output_rotary_cos_sin,
            )
        if (
            inputs.output_position_ids is not None or inputs.output_rotary_cos_sin is not None
        ) and not self.sparse_params.use_packed_sparse_attention:
            raise ValueError("CSA2 fused output RoPE requires packed sparse attention")
        return inputs

    def forward_fused_decode(self, q: torch.Tensor, forward_args: AttentionForwardArgs) -> None:
        """Generation attention of a module tile, read straight from the packed pools.

        The tile publishes its cache rows and runs its indexer as the staged path
        does; one kernel then gathers each query's SWA and main rows, dequantizes
        them exactly to BF16 and attends with the sink in FP32. ``q`` is the BF16
        [count, heads, 512] tile, which the projection's unit-scale E4M3 Q replaces when
        given; ``forward_args.output`` receives the result, or the state's ``output_mxfp8``
        the grouped MXFP8 o_a projection's input made of it.
        """
        count = q.shape[0]
        inputs = self._resolve_sparse_inputs(count, forward_args)
        mxfp8 = inputs.state.output_mxfp8
        main_indices, mapping = inputs.topk_indices, inputs.main_mapping
        if main_indices is not None and mapping is None:
            main_indices = main_indices.int()
        table, page_size, max_positions, requests, visible = mapping or (None, 0, 0, None, None)
        original_inputs = cast(CSA2BackendForwardArgs, forward_args.sparse_backend_args)
        if original_inputs.query_ready is not None:
            original_inputs.query_ready.wait()
        if inputs.state.decode_start is not None:
            inputs.state.decode_start.record()
        quant_q = inputs.projected_quant_q
        torch.ops.trtllm.csa2_sparse_decode(
            q if quant_q is None else quant_q.view(q.shape),
            inputs.swa_pool,
            inputs.swa_indices,
            inputs.main_pool,
            main_indices,
            table,
            requests,
            visible,
            page_size,
            max_positions,
            forward_args.attention_sinks,
            1.0 / (self.attn_layer_config.q_scaling * math.sqrt(_HEAD_DIM)),
            forward_args.output.view(count, self.num_heads, _HEAD_DIM)
            if mxfp8 is None
            else mxfp8[0],
            _fused_decode_workspace(q.device.index),
            *(() if mxfp8 is None else mxfp8[1:]),
        )
        if mxfp8 is not None:
            # The module reads the flag on the state it passed in; publishing the rows can
            # replace ``inputs.state`` with a copy that holds the packed index queries.
            original_inputs.state.output_mxfp8_written = True

    def _native_slot_mapping(self, logical: torch.Tensor) -> bool:
        """Logical main selections may stay logical when native staging maps them."""
        from .quantization import _fused_gather_supported

        return (
            not self.sparse_params.use_packed_sparse_attention
            and logical.is_cuda
            and _fused_gather_supported(logical.device.index)
        )

    def sparse_attn_predict(self, q, k, metadata, forward_args, *, bank=False):
        """``bank``: stage for the ``gen_fmha`` generation core (``_forward_gen_fmha``)."""
        # PrimTS stages the context tiles of the fused context kernel as native FP8 staging does.
        compute_backend = self.attn_layer_config.compute_backend
        fused_context = self.runs_fused_context(metadata)
        if (
            compute_backend != "trtllm" and not fused_context
        ) or self.sparse_params.use_packed_sparse_attention:
            raise ValueError("CSA2 Flash and packed attention require their explicit module helper")
        if (
            metadata.is_cuda_graph
            and compute_backend == "trtllm"
            and not self.sparse_params.use_packed_sparse_attention
            # The gen_fmha core (``bank``) reads no native workspace.
            and not bank
            and metadata.workspace.numel() == 0
        ):
            raise RuntimeError("Warm up CSA2 metadata with forward before CUDA Graph capture")
        inputs = self.prepare_sparse_inputs(q, metadata, forward_args)
        if self.native_fp8 or fused_context:
            generation = (
                forward_args.attention_input_type == AttentionInputType.generation_only
                and q.numel() > 0
            )
            # Generation Q may come with its amax word: alongside unit-scale FP8 Q from the
            # Q-B GEMM, or alone from a small step's query RoPE.
            q_word = inputs.projected_q_amax if generation else None
            fp8_q = q_word is not None and inputs.projected_quant_q is not None
            query_ready = forward_args.sparse_backend_args.query_ready
            # FP8 staging reads Q's range before quantizing either Q or KV. Where the caller
            # allows it, the selected rows are reduced before waiting for Q and only the scale
            # finalize waits for the word: beside a small step's query path, which leaves most
            # of the GPU idle, and ahead of a large step's Q-B GEMM, so the reduction is off the
            # path from that GEMM to attention.
            late_q = (
                q_word is not None
                and query_ready is not None
                and forward_args.sparse_backend_args.late_query_ready
            )
            if query_ready is not None and not late_q:
                query_ready.wait()
            # This hook runs before the parent's scale-default assignment, whose
            # scales serve Q: the staging KV scale is derived here instead, since
            # a unit one clamps every channel the packed pools decode above 448.
            context = forward_args.attention_input_type == AttentionInputType.context_only
            # Generation forwards may reuse a carrier because they hand back the
            # metadata-owned staging buffers derived below (FP8 context calls need
            # a fresh AttentionForwardArgs because this hook sets quant_scale_qkv
            # in place, which forward() rejects on entry). Any other scale describes
            # a KV cache this path never reads, so it could only contradict the
            # staging pool.
            owned = metadata.stage_kv_scales
            for scale in (forward_args.kv_scale_orig_quant, forward_args.kv_scale_quant_orig):
                if scale is not None and not any(scale is buffer for buffer in owned):
                    raise ValueError("CSA2 FP8 staging derives its own Q/KV scales")
            # Generation buys the staged KV range from Q, which takes the
            # reciprocal scale so BMM1's dequant product stays exactly one. That
            # product used to be a hard requirement of the split-KV reduction, which
            # rescaled its per-CtaKv maxima with a host softmax scale that never saw
            # the dequant scales; ``fmhaReduction.cu`` now reads the same device
            # ``bmm1_scale`` the main kernel does. The reciprocal stays because the
            # identical expressions also live inside the closed cubins serving the
            # other two ``MultiCtasKvMode`` values, where neither the caller nor the
            # mode selection (``FmhaAutoTuner::selectKernel()``) is auditable, so a
            # non-unit product is only safe on the mode whose source we can read.
            #
            # Context cannot pay the same way: the C++ op points dequant_scale_q and
            # dequant_scale_kv at one tensor, so the product is that scale squared and
            # Q is divided by the scale rather than multiplied by its reciprocal. That
            # direction cannot saturate Q -- it only costs resolution underneath -- so
            # context does take range, bounded by Q's own amax and by the exponent the
            # main pool can actually need. Split-KV never runs here either way: every
            # MLA multi-CTA-KV cubin is a generation kernel.
            #
            # The fused context kernel reads BMM1's dequant product from its own buffer, so a
            # context Q projected straight to unit-scale E4M3 keeps that scale: BMM1 takes the
            # staged KV scale alone, Q pays nothing, and the KV range is not capped by Q.
            if fp8_q:
                projected = inputs.projected_quant_q
                if (
                    projected.numel() != q.numel()
                    or projected.dtype != torch.float8_e4m3fn
                    or projected.device != q.device
                    or not projected.is_contiguous()
                ):
                    raise ValueError("CSA2 generation FP8 Q must match its BF16 query")
            unit_q = context and inputs.projected_q_unit_scale
            if unit_q and (
                inputs.projected_quant_q is None or not self.runs_fused_context(metadata)
            ):
                raise ValueError("CSA2 unit-scale context Q requires the fused context kernel")
            stage_orig_quant, stage_quant_orig = metadata.derive_stage_kv_scales(
                inputs,
                q=q if q_word is None and not unit_q else None,
                q_shared=context,
                maximum=_CONTEXT_STAGE_SCALE_MAX_EXPONENT if context and not unit_q else 126,
                q_word=q_word,
                q_ready=query_ready if late_q else None,
            )
            if context:
                forward_args.kv_scale_orig_quant = stage_orig_quant
                forward_args.kv_scale_quant_orig = stage_quant_orig
            else:
                # Q's pair is the staging pair read backwards: dequant_q = 1 / dequant_kv.
                forward_args.kv_scale_orig_quant = stage_quant_orig
                forward_args.kv_scale_quant_orig = stage_orig_quant
            # Under multi-stream CUDA graphs, BF16 Q is quantized on a side stream beside the row
            # staging; an FP8 Q is rescaled by the staging itself.
            side = (
                private_stream(q.device.index, "csa2_query")
                if generation and not fp8_q and do_multi_stream()
                else None
            )
            q_fixup = None
            if fp8_q:
                # The staging moves the unit-scale Q to the live scale (rescale_fp8_query).
                quant_q = inputs.projected_quant_q
                q_fixup = (quant_q, forward_args.kv_scale_quant_orig)
                forward_args.quant_q_buffer = quant_q.view(
                    metadata.num_tokens, self.num_heads, _HEAD_DIM
                )
            elif generation:
                from .kernel import quantize_stage_query

                query = q.contiguous()
                quant_q = torch.empty(query.shape, dtype=torch.float8_e4m3fn, device=q.device)
                if side is not None:
                    side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    quantize_stage_query(query, forward_args.kv_scale_quant_orig, quant_q)
                forward_args.quant_q_buffer = quant_q.view(
                    metadata.num_tokens, self.num_heads, _HEAD_DIM
                )
            metadata.stage_selected(
                inputs,
                kv_scale_orig_quant=stage_orig_quant,
                kv_scale_quant_orig=stage_quant_orig,
                q_scale_quant_orig=(
                    metadata.native_unit_scale if unit_q else forward_args.kv_scale_quant_orig
                ),
                softmax_scale=1.0 / (self.attn_layer_config.q_scaling * math.sqrt(_HEAD_DIM)),
                main_logical=inputs.main_logical_indices,
                dedup=True,
                bank=bank,
                q_fixup=q_fixup,
            )
            if side is not None:
                torch.cuda.current_stream().wait_stream(side)
            if generation:
                forward_args.bmm1_scale = metadata.mla_bmm1_scale
                forward_args.bmm2_scale = metadata.mla_bmm2_scale
            elif forward_args.attention_input_type == AttentionInputType.context_only:
                forward_args.quant_scale_qkv = forward_args.kv_scale_orig_quant
                if inputs.projected_quant_q is not None:
                    quant_q = inputs.projected_quant_q
                    if (
                        quant_q.shape != q.shape
                        or quant_q.dtype != torch.float8_e4m3fn
                        or quant_q.device != q.device
                        or not quant_q.is_contiguous()
                    ):
                        raise ValueError(
                            "CSA2 projected FP8 Q must match its contiguous BF16 query"
                        )
                    if not unit_q:
                        from .query_projection import fixup_fp8_query

                        fixup_fp8_query(q, quant_q, forward_args.quant_scale_qkv)
                    forward_args.quant_q_buffer = quant_q
        else:
            metadata.stage_selected(inputs, main_logical=inputs.main_logical_indices, dedup=True)
        if (
            not (self.native_fp8 or fused_context)
            and forward_args.sparse_backend_args.query_ready is not None
        ):
            forward_args.sparse_backend_args.query_ready.wait()
        sparse = forward_args.sparse_runtime_params
        sparse.sparse_attn_kv_lens = metadata.prepared_lens
        sparse.aux_kv_cache_pool_ptr = (
            metadata.extra_pool.data_ptr()
            if inputs.topk_indices is not None and metadata.num_sparse_topk > 128
            else None
        )
        forward_args.fmha_scheduler_counter = metadata.prepared_counter
        forward_args.attention_window_size = metadata.num_sparse_topk
        # Context Q already includes RoPE and cache publication happened above.
        # A null latent cache skips the native context append/RoPE preprocessing.
        forward_args.latent_cache = (
            None
            if forward_args.attention_input_type == AttentionInputType.context_only
            else metadata.latent_placeholder
            if self.native_fp8
            else metadata.swa_pool[:, 0]
        )
        forward_args.q_pe = q.view(metadata.num_tokens, self.num_heads, _HEAD_DIM)[..., 448:]
        return metadata.prepared_indices, None

    def _supports_packed(self, q, inputs, forward_args) -> bool:
        """Validate the explicit packed attention input/output contract."""
        from .kernel import supports_packed_attention

        if (
            forward_args.attention_mask
            not in (PredefinedAttentionMask.CAUSAL, PredefinedAttentionMask.FULL)
            or forward_args.attention_mask_data is not None
            or forward_args.out_scale is not None
            or forward_args.out_scale_sf is not None
            or forward_args.output_sf is not None
            or forward_args.enable_dsv4_epilogue_fusion
            or forward_args.attention_sinks is None
            or inputs.swa_pool is None
            or inputs.swa_indices is None
        ):
            return False
        output = forward_args.output
        if output is not None and (
            output.dtype != torch.bfloat16
            or output.device != q.device
            or not output.is_contiguous()
            or output.numel() != q.numel()
        ):
            return False
        return supports_packed_attention(
            q.view(-1, self.num_heads, _HEAD_DIM),
            inputs.swa_pool,
            inputs.main_pool,
            inputs.swa_indices,
            inputs.topk_indices,
            forward_args.attention_sinks,
            1.0 / (self.attn_layer_config.q_scaling * math.sqrt(_HEAD_DIM)),
            swa_cache_format=inputs.swa_cache_format,
            position_ids=inputs.output_position_ids,
            rotary_cos_sin=inputs.output_rotary_cos_sin,
        )

    @staticmethod
    def _validate_helper_output(q, forward_args) -> None:
        if (
            forward_args.attention_mask
            not in (PredefinedAttentionMask.CAUSAL, PredefinedAttentionMask.FULL)
            or forward_args.attention_mask_data is not None
            or forward_args.out_scale is not None
            or forward_args.out_scale_sf is not None
            or forward_args.output_sf is not None
            or forward_args.enable_dsv4_epilogue_fusion
        ):
            raise ValueError("CSA2 helpers do not support the requested mask/output format")
        output = forward_args.output
        if output is not None and (
            output.shape != q.shape
            or output.dtype != q.dtype
            or output.device != q.device
            or not output.is_contiguous()
        ):
            raise ValueError("CSA2 helper output must match contiguous BF16 query geometry")
        if forward_args.attention_sinks is None:
            raise ValueError("CSA2 requires an attention sink")

    def prepare_selected(self, q, metadata, forward_args):
        self._validate_helper_output(q, forward_args)
        if self.sparse_params.use_packed_sparse_attention:
            raise ValueError("Packed CSA2 must use forward_packed without BF16 staging")
        if self.attn_layer_config.compute_backend == "prims_ts":
            raise ValueError("CSA2 PrimTS must read persistent packed KV without staging")
        inputs = self.prepare_sparse_inputs(q, metadata, forward_args)
        metadata.stage_selected(inputs, main_logical=inputs.main_logical_indices)
        query = q.view(metadata.num_tokens, self.num_heads, _HEAD_DIM)
        if metadata.shared_plan is not None:
            return (
                query,
                metadata.shared_pool,
                metadata.prepared_indices,
                forward_args.attention_sinks,
                1.0 / (self.attn_layer_config.q_scaling * math.sqrt(_HEAD_DIM)),
            )
        kv = metadata.swa_pool
        if metadata.num_sparse_topk > _SWA_TILE:
            kv = torch.cat((kv, metadata.extra_pool), dim=1)
        valid = (
            torch.arange(metadata.num_sparse_topk, device=q.device)[None, :]
            < metadata.prepared_lens[:, None]
        )
        return (
            query,
            kv,
            valid,
            forward_args.attention_sinks,
            1.0 / (self.attn_layer_config.q_scaling * math.sqrt(_HEAD_DIM)),
        )

    def forward_packed(self, q, metadata, forward_args):
        from .kernel import packed_sparse_attention

        if not self.sparse_params.use_packed_sparse_attention:
            raise ValueError("Packed CSA2 attention is not enabled")
        self._validate_helper_output(q, forward_args)
        inputs = self.prepare_sparse_inputs(q, metadata, forward_args)
        if not self._supports_packed(q, inputs, forward_args):
            raise ValueError(
                "Packed CSA2 does not support these attention inputs or output options"
            )
        query = q.view(metadata.num_tokens, self.num_heads, _HEAD_DIM)
        output = None if forward_args.output is None else forward_args.output.view_as(query)
        result = packed_sparse_attention(
            query,
            inputs.swa_pool,
            inputs.main_pool,
            inputs.swa_indices,
            inputs.topk_indices,
            forward_args.attention_sinks,
            1.0 / (self.attn_layer_config.q_scaling * math.sqrt(_HEAD_DIM)),
            output=output,
            swa_cache_format=inputs.swa_cache_format,
            position_ids=inputs.output_position_ids,
            rotary_cos_sin=inputs.output_rotary_cos_sin,
        )
        return result.flatten(1)


def get_csa2_backend(params: CSA2Params) -> type[CSA2TrtllmAttention]:
    """The single sparse backend owns metadata; the module selects compute helpers."""
    if params.compute_backend not in ("auto", "trtllm", "prims_ts", "flash_mla", "flashinfer"):
        raise ValueError(f"Unknown CSA2 attention backend: {params.compute_backend}")
    return CSA2TrtllmAttention


class CSA2FlashMLA(CSA2ComputeCapabilities):
    """Module-owned FlashMLA helper, matching the DSV4 composition pattern."""

    def __init__(self, attention=None):
        self.attention = attention

    @staticmethod
    def run(q, kv, valid, sink, scale) -> torch.Tensor:
        """Use the same sparse FlashMLA entry point for selected BF16 rows."""
        indices = torch.arange(valid.numel(), device=q.device, dtype=torch.int32).reshape_as(valid)
        indices = torch.where(valid, indices, -1)
        return CSA2FlashMLA.run_shared(q, kv.reshape(-1, 512), indices, sink, scale)

    @staticmethod
    def run_shared(q, bank, indices, sink, scale) -> torch.Tensor:
        """Consume a shared BF16 row bank without expanding rows per query."""
        from tensorrt_llm.flash_mla import flash_mla_sparse_fwd

        tokens, heads, dim = q.shape
        if dim != 512 or q.dtype != torch.bfloat16 or bank.dtype != torch.bfloat16:
            raise ValueError("CSA2 FlashMLA requires BF16 Q/KV with head dimension 512")
        if heads <= 0 or heads > 128:
            raise ValueError("CSA2 FlashMLA supports up to 128 query heads")
        if tokens == 0:
            return torch.empty_like(q)
        padded_heads = 64 if heads <= 64 else 128
        q_padded = F.pad(q, (0, 0, 0, padded_heads - heads)).contiguous()
        sink_padded = F.pad(sink.float(), (0, padded_heads - heads), value=torch.inf)
        indices = F.pad(indices, (0, -indices.shape[1] % 128), value=-1).unsqueeze(1)
        output, _, _ = flash_mla_sparse_fwd(
            q_padded, bank.view(-1, 1, dim), indices, scale, d_v=dim, attn_sink=sink_padded
        )
        return output[:, :heads]

    def forward_context(self, q, metadata, forward_args):
        if forward_args.attention_input_type != AttentionInputType.context_only:
            raise ValueError("CSA2 context helper requires context_only inputs")
        return self._forward_selected(q, metadata, forward_args)

    def forward_generation(self, q, metadata, forward_args):
        if forward_args.attention_input_type != AttentionInputType.generation_only:
            raise ValueError("CSA2 generation helper requires generation_only inputs")
        return self._forward_selected(q, metadata, forward_args)

    def _forward_selected(self, q, metadata, forward_args):
        if self.attention is None:
            raise ValueError("CSA2 helper requires its attention backend")
        inputs = self.attention.prepare_selected(q, metadata, forward_args)
        run = self.run_shared if metadata.shared_plan is not None else self.run
        result = run(*inputs).flatten(1)
        if forward_args.output is not None:
            forward_args.output.copy_(result)
            return forward_args.output
        return result


class CSA2FlashInfer(CSA2ComputeCapabilities):
    """Module-owned FlashInfer plans and selected-row attention execution."""

    # Every plan disables split-KV (disable_split_kv=True), so FlashInfer FA2 never
    # writes split-K partial outputs into float_workspace_buffer; a 16-byte aligned
    # placeholder per wrapper satisfies FlashInfer's alignment check without tying
    # multi-MiB scratch to process-wide or executor lifetime.
    _FLOAT_WORKSPACE_PLACEHOLDER_BYTES = 16
    # Shared per-KV-cache-manager store attribute name (matching SM120 Modeling V2)
    # so all CSA2 layers share one plan per geometry instead of one per layer.
    _SHARED_PLAN_STORE_ATTR = "_csa2_flashinfer_plans"
    # Retain at most one unprotected eager context plan (evicted on every context miss)
    # and up to _MAX_EAGER_GENERATION_PLANS unprotected eager generation plans per geometry
    # across ragged and paged caches.
    _MAX_EAGER_GENERATION_PLANS = 3

    @dataclass
    class _Plan:
        wrapper: BatchPrefillWithRaggedKVCacheWrapper | BatchPrefillWithPagedKVCacheWrapper
        packed_mask: torch.Tensor
        indices: torch.Tensor | None = None
        protected: bool = False
        context: bool = False

    @staticmethod
    def _allocate_float_workspace(device: torch.device) -> torch.Tensor:
        return torch.empty(
            CSA2FlashInfer._FLOAT_WORKSPACE_PLACEHOLDER_BYTES,
            dtype=torch.uint8,
            device=device,
        )

    def _plan_caches(self, metadata=None) -> tuple[dict, dict]:
        """Return ``(ragged_plans, paged_plans)``, shared on ``metadata.kv_cache_manager`` when available."""
        kvm = getattr(metadata, "kv_cache_manager", None) if metadata is not None else None
        if kvm is not None:
            store = getattr(kvm, self._SHARED_PLAN_STORE_ATTR, None)
            if store is None:
                store = ({}, {})
                setattr(kvm, self._SHARED_PLAN_STORE_ATTR, store)
            return store
        return self._plans, self._paged_plans

    @staticmethod
    def _evict_unprotected_plans(
        plans: dict, paged_plans: dict, key: tuple, *, context: bool
    ) -> None:
        """Evict unprotected eager plans for ``key[1:]`` in the matching phase."""
        unprotected: list[tuple[dict, tuple]] = []
        for cache in (plans, paged_plans):
            for previous, cached in cache.items():
                if previous[1:] == key[1:] and not cached.protected and cached.context == context:
                    unprotected.append((cache, previous))
        if context or len(unprotected) >= CSA2FlashInfer._MAX_EAGER_GENERATION_PLANS:
            for cache, previous in unprotected:
                del cache[previous]

    @staticmethod
    def pack_query_masks(valid: torch.Tensor) -> torch.Tensor:
        """Pack each query's mask separately in FlashInfer's little-endian order."""
        padded = F.pad(valid, (0, -valid.shape[1] % 8))
        bits = padded.reshape(valid.shape[0], padded.shape[1] // 8, 8).to(torch.int32)
        shifts = torch.arange(8, device=valid.device, dtype=torch.int32)
        return (bits << shifts).sum(-1).to(torch.uint8).flatten()

    def __init__(self, attention=None) -> None:
        self.attention = attention
        self._plans: dict[tuple[int, int, int, torch.device, float], CSA2FlashInfer._Plan] = {}
        self._paged_plans: dict[tuple, CSA2FlashInfer._Plan] = {}

    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        valid: torch.Tensor,
        sink: torch.Tensor,
        scale: float,
        protect: bool = False,
        *,
        plans: dict | None = None,
    ) -> torch.Tensor:
        """``protect`` retains the plan across eager prefill evictions (generation warmup)."""
        with torch.cuda.device(q.device):
            return self._forward(q, kv, valid, sink, scale, protect, plans=plans)

    def _forward(self, q, kv, valid, sink, scale, protect=False, *, plans: dict | None = None):
        from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

        count, heads, dim = q.shape
        width = kv.shape[1]
        if dim != 512 or q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
            raise ValueError("CSA2 FlashInfer requires BF16 Q/KV with head dimension 512")
        if count == 0 or width == 0:
            return torch.zeros_like(q)
        plan_cache = self._plans if plans is None else plans
        key = (count, heads, width, q.device, scale)
        plan = plan_cache.get(key)
        if plan is None:
            with torch.cuda.device(q.device):
                capturing = torch.cuda.is_current_stream_capturing()
            if capturing:
                raise RuntimeError("Warm up the CSA2 FlashInfer shape before CUDA Graph capture")
            workspace = self._allocate_float_workspace(q.device)
            qo_host = torch.arange(count + 1, dtype=torch.int32, device="cpu")
            kv_host = qo_host * width
            # Geometry is fixed per cached plan. FA2's graph-mode scheduler
            # pads CTAs but does not mask that padding with disable_split_kv
            # in FlashInfer 0.6.18. Use the fixed (non-padded) scheduler; run()
            # remains capturable because these plans and buffers never resize.
            wrapper = BatchPrefillWithRaggedKVCacheWrapper(
                workspace,
                kv_layout="NHD",
                backend="fa2",
                use_cuda_graph=False,
            )
            wrapper.plan(
                qo_host,
                kv_host,
                heads,
                1,
                dim,
                head_dim_vo=dim,
                custom_mask=torch.ones(count * width, dtype=torch.bool, device=q.device),
                causal=False,
                pos_encoding_mode="NONE",
                sm_scale=scale,
                q_data_type=torch.bfloat16,
                kv_data_type=torch.bfloat16,
                disable_split_kv=True,
            )
            # plan() packs the bool mask into its own persistent byte buffer.
            # Update that exact buffer on replay, not the original bool mask.
            plan = self._Plan(wrapper, wrapper._custom_mask_buf)
            plan_cache[key] = plan
        plan.protected |= protect or torch.cuda.is_current_stream_capturing()
        # Updating the original bool mask would not update the planned wrapper.
        plan.packed_mask.copy_(self.pack_query_masks(valid))
        rows = torch.where(valid[..., None], kv, 0).reshape(-1, 1, dim).contiguous()
        output, lse = plan.wrapper.run(q.contiguous(), rows, rows, return_lse=True)
        # FA2 returns base-2 LSE. Restore the shared zero-valued sink without
        # requantizing the input cache. Empty selections have zero output.
        correction = torch.sigmoid(lse.float() * math.log(2.0) - sink.float()[None, :])
        output = output.float() * correction[..., None]
        return torch.where(valid.any(-1)[:, None, None], output, 0).to(q.dtype)

    def run_shared(
        self, q, bank, indices, sink, scale, protect=False, *, paged_plans: dict | None = None
    ) -> torch.Tensor:
        """Use one-row pages to share converted KV across sparse queries."""
        from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper

        count, heads, dim = q.shape
        if dim != 512 or q.dtype != torch.bfloat16 or bank.dtype != torch.bfloat16:
            raise ValueError("CSA2 FlashInfer requires BF16 Q/KV with head dimension 512")
        if count == 0:
            return torch.empty_like(q)
        width = indices.shape[1]
        if width == 0:
            return torch.zeros_like(q)
        plan_cache = self._paged_plans if paged_plans is None else paged_plans
        key = (count, heads, width, q.device, scale)
        plan = plan_cache.get(key)
        if plan is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up CSA2 FlashInfer shared rows before graph capture")
            workspace = self._allocate_float_workspace(q.device)
            qo_host = torch.arange(count + 1, dtype=torch.int32, device="cpu")
            page_indices = indices.clamp_min(0).flatten().contiguous()
            wrapper = BatchPrefillWithPagedKVCacheWrapper(
                workspace, kv_layout="NHD", backend="fa2", use_cuda_graph=False
            )
            wrapper.plan(
                qo_host,
                qo_host * width,
                page_indices,
                torch.ones(count, dtype=torch.int32, device="cpu"),
                heads,
                1,
                dim,
                1,
                head_dim_vo=dim,
                custom_mask=torch.ones(count * width, dtype=torch.bool, device=q.device),
                causal=False,
                pos_encoding_mode="NONE",
                sm_scale=scale,
                q_data_type=torch.bfloat16,
                kv_data_type=torch.bfloat16,
                disable_split_kv=True,
            )
            plan = self._Plan(wrapper, wrapper._custom_mask_buf, wrapper._paged_kv_indices_buf)
            plan_cache[key] = plan
        plan.protected |= protect or torch.cuda.is_current_stream_capturing()
        valid = indices >= 0
        plan.indices.copy_(indices.clamp_min(0).flatten())
        plan.packed_mask.copy_(self.pack_query_masks(valid))
        pages = bank.view(-1, 1, 1, dim)
        output, lse = plan.wrapper.run(q.contiguous(), (pages, pages), return_lse=True)
        correction = torch.sigmoid(lse.float() * math.log(2.0) - sink.float()[None, :])
        output = output.float() * correction[..., None]
        return torch.where(valid.any(-1)[:, None, None], output, 0).to(q.dtype)

    def forward_context(self, q, metadata, forward_args):
        if forward_args.attention_input_type != AttentionInputType.context_only:
            raise ValueError("CSA2 context helper requires context_only inputs")
        return self._forward_selected(q, metadata, forward_args)

    def forward_generation(self, q, metadata, forward_args):
        if forward_args.attention_input_type != AttentionInputType.generation_only:
            raise ValueError("CSA2 generation helper requires generation_only inputs")
        return self._forward_selected(q, metadata, forward_args)

    def _forward_selected(self, q, metadata, forward_args):
        if self.attention is None:
            raise ValueError("CSA2 helper requires its attention backend")
        inputs = self.attention.prepare_selected(q, metadata, forward_args)
        shared = metadata.shared_plan is not None
        query, values, selection, _, scale = inputs
        width = selection.shape[1] if shared else values.shape[1]
        key = (query.shape[0], query.shape[1], width, q.device, scale)
        plans, paged_plans = self._plan_caches(metadata)
        active_cache = paged_plans if shared else plans
        is_context = forward_args.attention_input_type == AttentionInputType.context_only
        missed = key not in active_cache
        if missed and not metadata._csa2_graph_reserved:
            with torch.cuda.device(q.device):
                capturing = torch.cuda.is_current_stream_capturing()
            if not capturing:
                # Bound unprotected eager plans per phase while preserving plans
                # that CUDA graphs warm up or capture.
                self._evict_unprotected_plans(plans, paged_plans, key, context=is_context)
        if shared:
            with torch.cuda.device(q.device):
                result = self.run_shared(
                    *inputs, protect=metadata._csa2_graph_reserved, paged_plans=paged_plans
                ).flatten(1)
        else:
            result = self(*inputs, protect=metadata._csa2_graph_reserved, plans=plans).flatten(1)
        if missed:
            new_plan = active_cache.get(key)
            if new_plan is not None:
                new_plan.context = is_context
        if forward_args.output is not None:
            forward_args.output.copy_(result)
            return forward_args.output
        return result
