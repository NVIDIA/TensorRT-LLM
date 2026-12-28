# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense Sparse Attention (DSA) backend for TRT-LLM with indexer-based TopK selection."""

from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import torch

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.attention.backends.fmha.prims_ts_dsa_sparse_mla import (
    prims_ts_reads_nvfp4_mla_records,
)
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    MLAParams,
    PositionalEmbeddingParams,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
from tensorrt_llm._torch.attention.backends.sparse.dsa.params import DSAParams
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm.models.modeling_utils import QuantConfig

from ..._indexer import (
    transform_local_topk_and_prepare_pool_view,
    transform_local_topk_and_prepare_pool_view_grouped,
)
from .indexer import RubinIndexer
from .layer_config import RubinDSALayerConfig
from .owner_worklist import Nvfp4OwnerWorklist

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


class RubinDSATrtllmAttention(TrtllmAttention):
    """TRT-LLM attention layer with DSA sparse indexer for MLA models."""

    Metadata = DSAtrtllmAttentionMetadata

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
        dsa_config = RubinDSALayerConfig(sparse_attention_config=sparse_attention_config)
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
            extensions=(dsa_config, *kwargs.pop("extensions", ())),
            **kwargs,
        )

        # The inherited kv_scale_* tensors are also consumed by the FP8 Q
        # quantization path in TRTLLMGen. Keep those at their default value and
        # use separate scales for the E2M1 x E4M3 KV representation: its global
        # scale contains an extra factor of six that would otherwise saturate Q.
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
            self.indexer = RubinIndexer(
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
        forward_args.sparse_runtime_params.max_num_ctas_per_seq_kv = None
        is_generation = forward_args.attention_input_type == AttentionInputType.generation_only
        sparse_backend_args = forward_args.sparse_backend_args
        phase_start = metadata.num_ctx_tokens if is_generation else 0
        phase_end = metadata.num_tokens if is_generation else metadata.num_ctx_tokens
        shared_topk_indices = metadata.shared_topk_indices
        if self.indexer is None:
            topk_indices = shared_topk_indices[phase_start:phase_end]
        else:
            indexer_intermediates = sparse_backend_args.indexer_intermediates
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

        local_layer_idx = self.get_local_layer_idx(metadata)
        kv_cache_dtype = getattr(metadata.kv_cache_manager, "dtype", None)
        if kv_cache_dtype == tensorrt_llm.bindings.DataType.NVFP4 and not is_generation:
            metadata._ensure_pool_view_cached()
            page_index_scale, layer_offset = (
                metadata.kv_cache_manager.get_primary_pool_page_index_params(local_layer_idx)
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
            metadata.nvfp4_mla_context_fp8_scratch = scratch
            forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
            return compact_indices, None

        gather_nvfp4 = (
            kv_cache_dtype == tensorrt_llm.bindings.DataType.NVFP4
            and not prims_ts_reads_nvfp4_mla_records(metadata, self.attn_layer_config)
        )
        if gather_nvfp4:
            metadata.ensure_nvfp4_mla_generation_buffers()
        worklist = None
        if gather_nvfp4 and metadata.kv_cache_manager.mla_kv_cache_residual_dim == 64:
            worklist = getattr(metadata, "_glm_rubin_owner_worklist", None)
            signature = (
                id(metadata.kv_cache_manager),
                tuple(metadata.nvfp4_mla_fp8_scratch.shape),
                metadata.max_num_sequences,
                metadata.max_draft_tokens,
            )
            if worklist is None or not worklist.owns(metadata):
                worklist = Nvfp4OwnerWorklist(metadata)
                metadata._glm_rubin_owner_worklist = worklist
                metadata._glm_rubin_owner_signature = signature
            elif metadata._glm_rubin_owner_signature != signature:
                worklist.ensure_capacity(metadata)
                metadata._glm_rubin_owner_signature = signature
            worklist.begin_call(self, metadata, is_generation)

        topk_indices_global = self._remap_topk_to_global(topk_indices, metadata, is_generation)

        if gather_nvfp4:
            scratch = metadata.nvfp4_mla_fp8_scratch
            compact_indices = metadata.nvfp4_mla_compact_indices
            if scratch is None or compact_indices is None:
                raise RuntimeError("NVFP4 MLA scratch buffers were not allocated")
            num_rows = topk_indices_global.shape[0]
            # Medium decode batches split V rather than KV, avoiding a
            # separate partial-output reduction.
            if (
                is_generation
                and self.num_heads == 64
                and self.head_dim == 576
                and topk_indices_global.shape[1] == 2048
                and 49 <= num_rows <= 106
            ):
                forward_args.sparse_runtime_params.max_num_ctas_per_seq_kv = 1
            if num_rows > scratch.shape[0] or num_rows > compact_indices.shape[0]:
                raise RuntimeError(
                    "NVFP4 MLA generation rows exceed the allocated MTP "
                    f"workspace: requested {num_rows}, capacity {scratch.shape[0]}"
                )
            scratch = scratch[:num_rows]
            compact_indices = compact_indices[:num_rows]
            if worklist is not None:
                owner_indices = worklist.try_gather(self, metadata, topk_indices_global, scratch)
                if owner_indices is not None:
                    forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
                    return owner_indices, None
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
            # Static sparse MLA treats indices as offsets from kvPtr. Feed it
            # compact offsets and the FP8 scratch base; TRTLLMGen is unchanged.
            forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
            return compact_indices, None

        return topk_indices_global, None

    def _remap_topk_to_global(
        self,
        topk_indices: torch.Tensor,
        metadata: DSAtrtllmAttentionMetadata,
        is_generation: bool,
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

        worklist = getattr(metadata, "_glm_rubin_owner_worklist", None)
        if worklist is not None:
            worklist.record_remap(leader, slot, batched)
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
            if metadata.kv_cache_manager.dtype == tensorrt_llm.bindings.DataType.NVFP4
            else None,
            metadata.kv_cache_manager.mla_kv_cache_residual_dim,
            local_layer_idx,
            metadata.kv_cache_manager.tokens_per_block,
            metadata.kv_cache_manager.max_seq_len,
            beam_width,
            attn_layer_config.quant_mode,
        )
