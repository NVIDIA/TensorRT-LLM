# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense Sparse Attention (DSA) backend for TRT-LLM with indexer-based TopK selection."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any, Optional, Protocol, Tuple, cast

import torch

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    MLAParams,
    PositionalEmbeddingParams,
)
from tensorrt_llm._torch.attention.backends.trtllm import MlaLatentWriteTarget, TrtllmAttention
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._torch.modules.top_k import TopKImplementation
from tensorrt_llm.models.modeling_utils import QuantConfig

from ...fmha.prims_ts_dsa_sparse_mla import prims_ts_reads_nvfp4_mla_records
from ..layer_config import SparseLayerConfig
from ..mixed_precision_high_rows import (
    mixed_precision_high_row_indices,
    overlay_mixed_precision_high_rows,
)
from ..offload_kernels import merge_sparse_arena_indices, sparse_token_write_rows
from .indexer import (
    Indexer,
    transform_local_topk_and_prepare_pool_view,
    transform_local_topk_and_prepare_pool_view_grouped,
)
from .layer_config import DSALayerConfig
from .metadata import DSAtrtllmAttentionMetadata
from .params import DSABackendForwardArgs, DSAParams

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    from .cache_manager import DSACacheManagerV2

    class _PageIndexProvider(Protocol):
        def get_primary_pool_page_index_params(
            self, local_layer_idx: int
        ) -> tuple[int, int] | None: ...


ModelConfig = tensorrt_llm.bindings.ModelConfig

# Cross-layer fan-out of the DSA index remap (convert_req_index_to_global). Each
# full+shared indexer group's per-layer remap launches collapse into a single
# grouped launch per group (grid.z = group_size), with shared layers consuming a
# precomputed slice; grouped output is bit-identical to the per-layer path.
# Enabled by default; set TRTLLM_DISABLE_DSA_GROUP_REMAP=1 to force the per-layer
# path. Applies only to the generation forward (MLA path); context and MTP draft
# passes keep the per-layer path. Auto-inert on models without shared indexer
# layers (every group is a singleton -> per-layer fallback).
_GROUP_REMAP = os.environ.get("TRTLLM_DISABLE_DSA_GROUP_REMAP", "0") != "1"

_NVFP4_MAX_BLOCK_SCALE = 448.0
_NVFP4_MAX_VALUE = 6.0
_NVFP4_MLA_KV_CACHE_AMAX_ENV = "TRTLLM_NVFP4_MLA_KV_CACHE_AMAX"
_NVFP4_MLA_KV_CACHE_DEFAULT_AMAX = 100.0


def _layer_uses_nvfp4_kv_cache(kv_cache_manager: Any, local_layer_idx: int) -> bool:
    """Return whether ``local_layer_idx`` stores packed NVFP4 latent KV."""
    get_primary_pool = getattr(kv_cache_manager, "get_primary_pool", None)
    if callable(get_primary_pool):
        return get_primary_pool(local_layer_idx).dtype == torch.int8
    return getattr(kv_cache_manager, "dtype", None) == tensorrt_llm.bindings.DataType.NVFP4


def _get_nvfp4_mla_kv_cache_amax() -> float:
    value = os.environ.get(
        _NVFP4_MLA_KV_CACHE_AMAX_ENV,
        str(_NVFP4_MLA_KV_CACHE_DEFAULT_AMAX),
    )
    try:
        amax = float(value)
    except ValueError as error:
        raise ValueError(
            f"{_NVFP4_MLA_KV_CACHE_AMAX_ENV} must be a positive finite float, got {value!r}"
        ) from error
    if not math.isfinite(amax) or amax <= 0:
        raise ValueError(
            f"{_NVFP4_MLA_KV_CACHE_AMAX_ENV} must be a positive finite float, got {value!r}"
        )
    return amax


class DSATrtllmAttention(TrtllmAttention):
    """TRT-LLM attention layer with DSA sparse indexer for MLA models."""

    sparse_params: DSAParams

    Metadata = DSAtrtllmAttentionMetadata

    @property
    def sparse_params(self) -> DSAParams:
        return cast(DSAParams, self.attn_layer_config.sparse_params)

    def __init__(
        self,
        layer_idx: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: Optional[int] = None,
        quant_config: Optional[QuantConfig] = None,
        q_scaling: Optional[float] = None,
        pos_embd_params: Optional[PositionalEmbeddingParams] = None,
        mla_params: Optional[MLAParams] = None,
        skip_create_weights_in_init: bool = False,
        attention_chunk_size: Optional[int] = None,
        sparse_params: Optional[DSAParams] = None,
        dtype: Optional[torch.dtype] = None,
        aux_stream: Optional[torch.cuda.Stream] = None,
        **kwargs,
    ):
        """Initialize DSA attention with an Indexer sub-module for sparse TopK selection."""
        sparse_attention_config = kwargs.pop("sparse_attention_config", None)
        if (
            sparse_params is None
            and sparse_attention_config is not None
            and hasattr(sparse_attention_config, "to_sparse_params")
        ):
            sparse_params = sparse_attention_config.to_sparse_params(layer_idx=layer_idx)
        if sparse_params is None:
            raise ValueError("sparse_params is required for DSATrtllmAttention and cannot be None")
        dsa_config = DSALayerConfig()
        TrtllmAttention.__init__(
            self,
            layer_idx,
            num_heads,
            head_dim,
            sparse_params=sparse_params,
            num_kv_heads=num_kv_heads,
            quant_config=quant_config,
            q_scaling=q_scaling,
            pos_embd_params=pos_embd_params,
            mla_params=mla_params,
            skip_create_weights_in_init=skip_create_weights_in_init,
            attention_chunk_size=attention_chunk_size,
            extensions=(
                SparseLayerConfig(sparse_attention_config=sparse_attention_config),
                dsa_config,
                *kwargs.pop("extensions", ()),
            ),
            **kwargs,
        )

        # The inherited kv_scale_* tensors are also consumed by the FP8 Q
        # quantization path in TRTLLMGen. Keep those at their default value and
        # use separate scales for the E2M1 x E4M3 KV representation: its global
        # scale contains an extra factor of six that would otherwise saturate Q.
        # The cache ops apply it to the residual layout only: the records of the
        # fp8rope layout keep real-valued block scales and E4M3 RoPE.
        if quant_config is not None and quant_config.layer_quant_mode.has_fp4_kv_cache():
            kv_cache_amax = _get_nvfp4_mla_kv_cache_amax()
            dequant_scale = kv_cache_amax / (_NVFP4_MAX_BLOCK_SCALE * _NVFP4_MAX_VALUE)
            dsa_config._nvfp4_mla_kv_scale_quant_orig = torch.full_like(
                self.kv_cache_scaling_factor, dequant_scale
            )
            dsa_config._nvfp4_mla_kv_scale_orig_quant = torch.full_like(
                self.kv_cache_scaling_factor, 1.0 / dequant_scale
            )
        else:
            dsa_config._nvfp4_mla_kv_scale_quant_orig = self.attn_layer_config.kv_scale_quant_orig
            dsa_config._nvfp4_mla_kv_scale_orig_quant = self.attn_layer_config.kv_scale_orig_quant

        # Cross-layer indexer sharing: only "full" layers own an indexer;
        # "shared" layers reuse the previous full layer's top-k (see
        # MLA.forward_dsa_*). Resolved per-layer in to_sparse_params; defaults to
        # full (dense per-layer indexer). indexer=None also makes the weight
        # loader skip the (absent) shared-layer indexer weights.
        if getattr(sparse_params, "is_full_indexer_layer", True):
            self.indexer = Indexer(
                quant_config,
                pos_embd_params,
                mla_params,
                skip_create_weights_in_init,
                sparse_params,
                dtype=dtype,
                layer_idx=layer_idx,
                aux_stream=aux_stream,
            )
        else:
            self.indexer = None

    def sparse_attn_predict(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        metadata: DSAtrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run the DSA indexer and convert its local TopK to paged indices."""
        is_generation = forward_args.attention_input_type == AttentionInputType.generation_only
        phase_start = metadata.num_ctx_tokens if is_generation else 0
        phase_end = metadata.num_tokens if is_generation else metadata.num_ctx_tokens
        shared_topk_indices = metadata.shared_topk_indices
        fused_remap = None
        prepared_remap_args: Optional[Tuple[torch.Tensor, torch.Tensor, int, int, int]] = None
        if self.indexer is None:
            topk_indices = shared_topk_indices[phase_start:phase_end]
        else:
            sparse_backend_args: DSABackendForwardArgs = forward_args.sparse_backend_args
            indexer_intermediates = sparse_backend_args.indexer_intermediates
            if (
                is_generation
                and shared_topk_indices is None
                and not getattr(metadata, "enable_helix", False)
                and metadata.kv_cache_manager is not None
                and metadata.num_generations > 0
                and phase_end > phase_start
                and not self.sparse_params.enable_kv_cache_offload
                and not metadata.has_mixed_precision_high_rows
                and not metadata.is_ragged_verify
                and not metadata.skip_indexer_for_gen_reqs
                and not (
                    getattr(self.indexer, "mtp_index_share", False) and metadata.in_mtp_draft_loop
                )
                and getattr(self.indexer, "_use_self_sampling_topk", False)
                and getattr(self.indexer, "top_k", None) is not None
                and self.indexer.top_k.decode_implementation == TopKImplementation.CUTE_DSL_GVR
                and not getattr(self.indexer.top_k, "needs_gvr_prior", True)
            ):
                local_layer_idx_pre = self.get_local_layer_idx(metadata)
                metadata._ensure_pool_view_cached(local_layer_idx=local_layer_idx_pre)
                tokens_per_block = metadata._cached_tokens_per_block
                req_idx_gen = metadata._cached_req_idx_gen
                block_table_gen = metadata._cached_block_table_gen
                get_page_index_params = getattr(
                    metadata.kv_cache_manager, "get_primary_pool_page_index_params", None
                )
                if (
                    tokens_per_block > 0
                    and callable(get_page_index_params)
                    and req_idx_gen is not None
                    and block_table_gen is not None
                    and req_idx_gen.dim() == 1
                    and req_idx_gen.shape[0] == phase_end - phase_start
                    and req_idx_gen.dtype == torch.int32
                    and req_idx_gen.is_contiguous()
                    and block_table_gen.dim() == 2
                    and block_table_gen.dtype == torch.int32
                    and block_table_gen.is_contiguous()
                ):
                    page_index_scale, layer_offset = get_page_index_params(local_layer_idx_pre)
                    stride_factor = page_index_scale * tokens_per_block
                    fused_remap = {
                        "req_id": req_idx_gen,
                        "block_table": block_table_gen,
                        "block_size": tokens_per_block,
                        "stride_factor": stride_factor,
                        "layer_id": layer_offset,
                        "fused_only": True,
                        "done": False,
                    }
                    prepared_remap_args = (
                        req_idx_gen,
                        block_table_gen,
                        tokens_per_block,
                        stride_factor,
                        layer_offset,
                    )
            if fused_remap is not None:
                topk_indices = self.indexer.forward_from_projected(
                    metadata,
                    q,
                    indexer_intermediates,
                    is_generation=is_generation,
                    gvr_remap=fused_remap,
                )
            else:
                topk_indices = self.indexer.forward_from_projected(
                    metadata,
                    q,
                    indexer_intermediates,
                    is_generation=is_generation,
                )
            preserve_mtp_topk = metadata.in_mtp_draft_loop and self.indexer.mtp_index_share
            if (
                shared_topk_indices is not None
                and not preserve_mtp_topk
                and not (
                    is_generation
                    and metadata.skip_shared_topk_copy(
                        self.get_local_layer_idx(metadata),
                        topk_indices.shape,
                        group_remap=_GROUP_REMAP,
                    )
                )
            ):
                shared_topk_indices[
                    phase_start : phase_start + topk_indices.shape[0],
                    : topk_indices.shape[1],
                ].copy_(topk_indices)

        if self.sparse_params.enable_kv_cache_offload:
            if not is_generation:
                raise NotImplementedError(
                    "DSA KV cache offload runs decode batches only; context requests reach "
                    "an offloading worker through disaggregated KV transfer"
                )
            return self._sparse_offload_arena_indices(topk_indices, metadata, forward_args), None

        local_layer_idx = self.get_local_layer_idx(metadata)
        is_nvfp4_layer = _layer_uses_nvfp4_kv_cache(metadata.kv_cache_manager, local_layer_idx)
        if is_nvfp4_layer and not is_generation:
            metadata._ensure_pool_view_cached(local_layer_idx=local_layer_idx)
            pool: _PageIndexProvider = metadata.kv_cache_manager
            page_index_scale, layer_offset = pool.get_primary_pool_page_index_params(
                local_layer_idx
            )
            total_kv_tokens = metadata.num_ctx_mla_kv_tokens
            if total_kv_tokens <= 0:
                raise RuntimeError("NVFP4 DSA context has no active KV tokens")
            head_dim = metadata.kv_cache_manager.head_dim
            # Static sparse FMHA may prefetch up to TopK rows even when a
            # short context has fewer valid KV tokens. The compaction itself
            # can select at most min(total KV tokens, query/TopK pairs), so a
            # late chunk with a long cached prefix does not need one fp8 row
            # for every token in that prefix.
            max_selected_tokens = min(total_kv_tokens, topk_indices.numel())
            scratch_capacity = max(max_selected_tokens, topk_indices.shape[1])
            # The previous layer's attention has already been enqueued on this
            # stream. Drop its Python reference before allocating the next
            # layer's scratch so the caching allocator can reuse that storage
            # in stream order instead of transiently keeping two full buffers.
            metadata.nvfp4_mla_context_fp8_scratch = None
            scratch = torch.empty(
                (scratch_capacity, 1, head_dim),
                dtype=torch.float8_e4m3fn,
                device=topk_indices.device,
            )
            compact_indices = torch.empty_like(topk_indices)
            torch.ops.trtllm.nvfp4_mla_context_kv_cache_gather(
                metadata.host_kv_cache_pool_pointers,
                metadata.host_kv_cache_pool_mapping,
                topk_indices,
                metadata._cached_req_idx_ctx,
                metadata._cached_block_table_ctx,
                metadata.ctx_kv_indptr[: metadata.num_contexts + 1],
                scratch,
                compact_indices,
                self.attn_layer_config._nvfp4_mla_kv_scale_quant_orig,
                local_layer_idx,
                total_kv_tokens,
                metadata._cached_tokens_per_block,
                page_index_scale * metadata._cached_tokens_per_block,
                layer_offset,
                metadata.kv_cache_manager.mla_kv_cache_residual_dim,
                metadata._cached_num_pool_tokens,
            )
            if metadata.has_mixed_precision_high_rows:
                overlay_mixed_precision_high_rows(
                    self,
                    metadata,
                    topk_indices,
                    metadata._cached_req_idx_ctx,
                    compact_indices,
                    scratch,
                    shared_rows=True,
                )
            metadata.nvfp4_mla_context_fp8_scratch = scratch
            forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
            return compact_indices, None

        if fused_remap is not None and fused_remap.get("done"):
            topk_indices_global = topk_indices
        elif prepared_remap_args is not None:
            topk_indices_global = self._remap_topk_to_global(
                topk_indices,
                metadata,
                is_generation,
                prepared_remap_args=prepared_remap_args,
            )
        else:
            topk_indices_global = self._remap_topk_to_global(topk_indices, metadata, is_generation)

        if metadata.has_mixed_precision_high_rows:
            manager: KVCacheManagerV2 = metadata.kv_cache_manager
            if manager.mixed_precision_low_dtype == manager.mixed_precision_high_dtype:
                # Cold-page window: a selected token the high layer holds is read from its row.
                requests = (
                    metadata.req_idx_per_token[metadata.num_ctx_tokens : metadata.num_tokens]
                    if is_generation
                    else metadata._cached_req_idx_ctx
                )
                return (
                    mixed_precision_high_row_indices(
                        metadata, self, topk_indices, topk_indices_global, requests
                    ),
                    None,
                )

        if is_nvfp4_layer:
            if prims_ts_reads_nvfp4_mla_records(metadata, self.attn_layer_config):
                # PrimTS dequantizes the selected records itself; it takes the global rows.
                return topk_indices_global, None
            # Metadata leaves these rows out when it expects PrimTS to read the records.
            metadata.ensure_nvfp4_mla_generation_buffers()
            scratch = metadata.nvfp4_mla_fp8_scratch
            compact_indices = metadata.nvfp4_mla_compact_indices
            if scratch is None or compact_indices is None:
                raise RuntimeError("NVFP4 MLA scratch buffers were not allocated")
            num_rows = topk_indices_global.shape[0]
            if num_rows > scratch.shape[0] or num_rows > compact_indices.shape[0]:
                raise RuntimeError(
                    "NVFP4 MLA generation rows exceed the allocated MTP "
                    f"workspace: requested {num_rows}, capacity {scratch.shape[0]}"
                )
            scratch = scratch[:num_rows]
            compact_indices = compact_indices[:num_rows]
            torch.ops.trtllm.nvfp4_mla_kv_cache_gather(
                metadata.host_kv_cache_pool_pointers,
                metadata.host_kv_cache_pool_mapping,
                topk_indices_global,
                scratch,
                compact_indices,
                self.attn_layer_config._nvfp4_mla_kv_scale_quant_orig,
                local_layer_idx,
                metadata.kv_cache_manager.mla_kv_cache_residual_dim,
                metadata._cached_num_pool_tokens,
            )
            if metadata.has_mixed_precision_high_rows:
                overlay_mixed_precision_high_rows(
                    self,
                    metadata,
                    topk_indices,
                    metadata.req_idx_per_token[metadata.num_ctx_tokens : metadata.num_tokens],
                    compact_indices,
                    scratch,
                )
            # Static sparse MLA treats indices as offsets from kvPtr. Feed it
            # compact offsets and the FP8 scratch base; TRTLLMGen is unchanged.
            forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
            return compact_indices, None

        if metadata.has_mixed_precision_high_rows:
            kv_cache_dtype = getattr(metadata.kv_cache_manager, "dtype", None)
            raise NotImplementedError(
                f"No DSA read path for mixed-precision high rows with a {kv_cache_dtype} pool"
            )
        return topk_indices_global, None

    def _sparse_offload_arena_indices(
        self,
        topk_indices: torch.Tensor,
        metadata: DSAtrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> torch.Tensor:
        """Fetch this layer's selected history and return its latent arena rows.

        The selection holds token ordinals in query order; a request's query tokens
        are consecutive. History tokens come from the fetch, the tokens written this
        step from their write rows, and attention reads both through the layer's
        arena base. An
        NVFP4 latent is first dequantized to FP8 scratch rows, and attention reads
        those instead, as it does from the GPU-resident NVFP4 cache.
        """
        state = metadata.sparse_offload_state
        if state is None or state.write_layer != self.layer_idx:
            raise RuntimeError("Write this layer's latent row before sparse attention")
        if metadata.num_contexts:
            raise NotImplementedError("DSA KV cache offload runs decode batches only")
        num_tokens = topk_indices.shape[0]
        topk = metadata.sparse_mla_topk
        topk_indices = topk_indices[:, :topk]
        request_indices = metadata.req_idx_per_token[:num_tokens]
        kv_lengths = metadata.kv_lens_cuda[: metadata.num_seqs]
        manager: DSACacheManagerV2 = metadata.kv_cache_manager
        descriptor = state.layers[self.layer_idx]
        if getattr(metadata, "sparse_offload_fetch_pending", None) == self.layer_idx:
            metadata.sparse_offload_fetch_event.wait()
            fetched = state.fetched_indices[len(descriptor.buffer_ids)]
            metadata.sparse_offload_fetch_pending = None
        else:
            fetched = manager.fetch_sparse_indices(
                state, self.layer_idx, topk_indices, request_indices, kv_lengths
            )
        data_index = descriptor.data_buffer_index
        # Both paths resolve buffers whose arena indices coincide once, into one slice, so
        # the data buffer is read at its slot rather than at its own position.
        data_slot = state.out_slots[self.layer_idx][data_index]
        indices = merge_sparse_arena_indices(
            topk_indices,
            request_indices,
            state.batch_rows,
            state.active_request_count,
            kv_lengths,
            state.history_lengths,
            fetched[:, data_slot, :],
            # Entry i is the unit i past the history watermark.
            state.write_indices[len(descriptor.buffer_ids)][:, data_slot, :],
            metadata.sparse_offload_attn_indices[:num_tokens],
            unit_tokens=descriptor.unit_tokens,
            queries_per_request=state.queries_per_request,
            coverage=state.coverage,
        )
        if state.nvfp4_scratch is None:
            forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = (
                descriptor.arena_base_addresses[data_index]
            )
            return indices
        # The data and scale arenas share their rows, so one index reads both. The
        # gather replaces each arena row with its FP8 scratch row, -1 staying -1.
        data_rows, scale_rows = manager.get_sparse_latent_nvfp4_arenas(self.layer_idx)
        scratch = state.nvfp4_scratch[:num_tokens]
        torch.ops.trtllm.nvfp4_mla_kv_cache_gather_direct(
            data_rows,
            scale_rows,
            indices,
            scratch,
            self.attn_layer_config._nvfp4_mla_kv_scale_quant_orig,
            metadata.kv_cache_manager.mla_kv_cache_residual_dim,
            data_rows.shape[0],
        )
        forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
        return indices

    def prepare_sparse_write(self, metadata: DSAtrtllmAttentionMetadata) -> None:
        """Overlap this layer's write mapping with its independent projections."""
        if not self.sparse_params.enable_kv_cache_offload or not do_multi_stream():
            return
        stream = metadata.sparse_offload_stream
        if stream is None:
            return
        pending = metadata.sparse_offload_write_pending
        if pending == self.layer_idx:
            return
        if pending is not None:
            raise RuntimeError("The preceding sparse write mapping has not been consumed")
        metadata.sparse_offload_start_event.record()
        with torch.cuda.stream(stream):
            metadata.sparse_offload_start_event.wait()
            self._prepare_sparse_write_mapping(metadata)
            metadata.sparse_offload_write_event.record()
        metadata.sparse_offload_write_pending = self.layer_idx

    def prefetch_next_sparse_history(self, metadata: DSAtrtllmAttentionMetadata) -> None:
        """Fetch the next shared-indexer layer during the current layer's MLP.

        Call after this layer's attention consumes the shared offload scratch.
        A shared layer already has its top-k; its reservation protects the new
        token's row while the history fetch runs independently of its writer.
        The writer joins reservation, and attention joins the fetch.
        """
        if not self.sparse_params.enable_kv_cache_offload or not do_multi_stream():
            return
        layer_idx = metadata.sparse_offload_next_shared_layer.get(self.layer_idx)
        if layer_idx is None or metadata.sparse_offload_stream is None:
            return
        if (
            metadata.sparse_offload_write_pending is not None
            or metadata.sparse_offload_fetch_pending is not None
        ):
            raise RuntimeError("The preceding sparse offload work has not been consumed")
        metadata.sparse_offload_start_event.record()
        with torch.cuda.stream(metadata.sparse_offload_stream):
            metadata.sparse_offload_start_event.wait()
            self._prepare_sparse_write_mapping(metadata, layer_idx)
            metadata.sparse_offload_write_event.record()
            manager: DSACacheManagerV2 = metadata.kv_cache_manager
            manager.fetch_sparse_indices(
                metadata.sparse_offload_state,
                layer_idx,
                metadata.shared_topk_indices[: metadata.num_tokens, : metadata.sparse_mla_topk],
                metadata.req_idx_per_token[: metadata.num_tokens],
                metadata.kv_lens_cuda[: metadata.num_seqs],
            )
            metadata.sparse_offload_fetch_event.record()
        metadata.sparse_offload_write_pending = layer_idx
        metadata.sparse_offload_fetch_pending = layer_idx

    def _prepare_sparse_write_mapping(
        self, metadata: DSAtrtllmAttentionMetadata, layer_idx: Optional[int] = None
    ) -> None:
        """Publish the reserved arena rows and the writer's one-token page tables.

        Each request gets a one-token page per query token, holding the arena row of
        the in-flight unit at that token's position, and each token the page it writes.
        """
        if layer_idx is None:
            layer_idx = self.layer_idx
        state = metadata.sparse_offload_state
        assert state is not None
        manager: DSACacheManagerV2 = metadata.kv_cache_manager
        write_indices = manager.prepare_sparse_write_indices(state, layer_idx)
        descriptor = state.layers[layer_idx]
        # At the slot: the write resolves coinciding buffers once, as the fetch does.
        data_slot = state.out_slots[layer_idx][descriptor.data_buffer_index]
        num_tokens = metadata.num_tokens
        num_seqs = metadata.num_seqs
        history_lengths = state.history_lengths
        assert history_lengths is not None
        sparse_token_write_rows(
            write_indices[:, data_slot, :],
            state.batch_rows,
            metadata.req_idx_per_token[:num_tokens],
            state.active_request_count,
            metadata.kv_lens_cuda[:num_seqs],
            history_lengths,
            metadata.sparse_latent_block_offsets[0, :, 0, :],
            metadata.sparse_latent_write_slots[:num_tokens],
            coverage=state.coverage,
            unit_tokens=descriptor.unit_tokens,
            queries_per_request=state.queries_per_request,
        )

    def mla_rope_generation(
        self,
        fused_q: Optional[torch.Tensor],
        q_pe: Optional[torch.Tensor],
        latent_cache: torch.Tensor,
        metadata: DSAtrtllmAttentionMetadata,
        *args,
        **kwargs,
    ) -> None:
        """Store the new latent row in the layer's arena when the latent is offloaded."""
        state = getattr(metadata, "sparse_offload_state", None)
        if not self.sparse_params.enable_kv_cache_offload or state is None:
            return super().mla_rope_generation(
                fused_q, q_pe, latent_cache, metadata, *args, **kwargs
            )
        manager: DSACacheManagerV2 = metadata.kv_cache_manager
        if getattr(metadata, "sparse_offload_write_pending", None) == self.layer_idx:
            metadata.sparse_offload_write_event.wait()
            metadata.sparse_offload_write_pending = None
        else:
            self._prepare_sparse_write_mapping(metadata)
        num_tokens = latent_cache.shape[0]
        write_slots = metadata.sparse_latent_write_slots[:num_tokens]
        pool_pointers, pool_mapping = manager.get_sparse_latent_write_pool(self.layer_idx)
        kwargs["latent_write_target"] = MlaLatentWriteTarget(
            block_offsets=metadata.sparse_latent_block_offsets,
            pool_pointers=pool_pointers,
            pool_mapping=pool_mapping,
            write_slots=write_slots,
        )
        return super().mla_rope_generation(fused_q, q_pe, latent_cache, metadata, *args, **kwargs)

    def _remap_topk_to_global(
        self,
        topk_indices: torch.Tensor,
        metadata: DSAtrtllmAttentionMetadata,
        is_generation: bool,
        prepared_remap_args: Optional[Tuple[torch.Tensor, torch.Tensor, int, int, int]] = None,
    ) -> torch.Tensor:
        """Convert this layer's local top-k to global pool indices.

        Uses the cross-layer fan-out (grouped) remap when enabled and applicable;
        otherwise the per-layer single-op path (unchanged).
        """
        local_layer_idx = self.get_local_layer_idx(metadata)

        # Grouping applies only to the MLA target-verify generation forward.
        # Context and MTP draft passes keep the per-layer path (draft passes may
        # reuse a frozen top-k for shared layers that differs from the leader's,
        # so fan-out is unsafe there; context is excluded to avoid a group-sized
        # allocation over many tokens).
        if _GROUP_REMAP and is_generation and not metadata.in_mtp_draft_loop:
            grouped = self._grouped_remap_topk_to_global(
                topk_indices, metadata, local_layer_idx, is_generation
            )
            if grouped is not None:
                return grouped

        if is_generation and self.indexer is None:
            metadata.check_shared_topk_fallback(local_layer_idx)
        if prepared_remap_args is not None:
            assert topk_indices.dtype == torch.int32
            req_idx, block_table, tokens_per_block, stride_factor, layer_offset = (
                prepared_remap_args
            )
            return torch.ops.trtllm.convert_req_index_to_global(
                req_idx,
                block_table,
                topk_indices,
                tokens_per_block,
                topk_indices.shape[1],
                stride_factor,
                layer_offset,
            )
        topk_indices_global, _ = transform_local_topk_and_prepare_pool_view(
            topk_indices, metadata, local_layer_idx, is_generation
        )
        return topk_indices_global

    def _grouped_remap_topk_to_global(
        self,
        topk_indices: torch.Tensor,
        metadata: DSAtrtllmAttentionMetadata,
        local_layer_idx: int,
        is_generation: bool,
    ) -> Optional[torch.Tensor]:
        """Grouped fan-out remap for one full+shared indexer group.

        The full (leader) layer computes the batched remap for the whole group in
        one launch and caches it; each shared layer consumes its precomputed
        slice. Returns None to signal a fall back to the per-layer path (inactive
        group, or leader output not yet available).

        Grouped output is bit-identical to the per-layer path by construction;
        that equivalence is covered by unit tests (see
        ``tests/unittest/_torch/attention/sparse/dsa/test_cpp_custom_ops.py``).
        """
        struct = metadata._ensure_group_remap_struct()
        leader_of = struct.get("leader_of")
        if leader_of is None or local_layer_idx >= len(leader_of):
            return None
        leader = leader_of[local_layer_idx]
        if leader < 0 or not struct["group_active"].get(leader, False):
            return None
        slot = struct["slot_of"][local_layer_idx]

        if self.indexer is not None:
            # Leader (full-indexer layer): compute the whole group in one launch.
            batched = transform_local_topk_and_prepare_pool_view_grouped(
                topk_indices,
                metadata,
                struct["group_layer_ids"][leader],
                struct["group_scale"][leader],
                is_generation,
                local_layer_idx=local_layer_idx,
            )
            metadata._group_remap_batched[leader] = batched
        else:
            # Shared layer: read the leader's precomputed batch. The batch is
            # cleared at every step boundary, so a present entry is from this
            # forward; still require it to match this layer's group slot and
            # top-k shape. A fallback is valid only if the leader published local TopK.
            batched = metadata._group_remap_batched.get(leader, None)
            if (
                batched is None
                or slot >= batched.shape[0]
                or batched.shape[1:] != topk_indices.shape
            ):
                return None
            metadata._ensure_pool_view_cached(local_layer_idx=local_layer_idx)

        return batched[slot]

    def sparse_kv_predict(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        metadata: DSAtrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """No-op KV prediction; DSA uses indexer-based selection instead."""
        return None, None

    def mla_rope_append_paged_kv_assign_q(
        self,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        metadata: DSAtrtllmAttentionMetadata,
        is_generation: bool = False,
        **kwargs,
    ) -> None:
        """Apply RoPE, append latent cache to paged KV, and assign query for MLA."""
        if is_generation:
            cached_token_indptr = metadata.gen_cached_token_indptr
            kv_indptr = metadata.gen_kv_indptr
            num_seqs = metadata.num_generations
            max_seq_len = metadata.max_gen_seq_len
            block_offsets = metadata.kv_cache_block_offsets[:, metadata.num_contexts :]
        else:
            cached_token_indptr = metadata.ctx_cached_token_indptr
            kv_indptr = metadata.ctx_kv_indptr
            num_seqs = metadata.num_contexts
            max_seq_len = metadata.max_ctx_seq_len
            block_offsets = metadata.kv_cache_block_offsets
        attn_layer_config = self.attn_layer_config
        mla_params = attn_layer_config.mla_params
        assert mla_params is not None
        assert metadata.kv_cache_manager is not None

        beam_width = 1
        local_layer_idx = self.get_local_layer_idx(metadata)
        torch.ops.trtllm.mla_rope_append_paged_kv_assign_q(
            q,
            latent_cache,
            num_seqs,
            cached_token_indptr,
            kv_indptr,
            max_seq_len,
            attn_layer_config.rotary_cos_sin,
            self.num_heads,
            mla_params.qk_nope_head_dim,
            mla_params.qk_rope_head_dim,
            mla_params.kv_lora_rank,
            block_offsets,
            metadata.kv_cache_manager.kv_cache_pool_pointers,
            metadata.kv_cache_manager.kv_cache_pool_mapping,
            self.attn_layer_config._nvfp4_mla_kv_scale_orig_quant
            if _layer_uses_nvfp4_kv_cache(metadata.kv_cache_manager, local_layer_idx)
            else None,
            metadata.kv_cache_manager.mla_kv_cache_residual_dim,
            local_layer_idx,
            metadata.kv_cache_manager.tokens_per_block,
            metadata.kv_cache_manager.max_seq_len,
            beam_width,
            attn_layer_config.quant_mode,
        )
