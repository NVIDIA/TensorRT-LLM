# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Append KV for unfinished chunks and compute attention only for decode tokens."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter
from tensorrt_llm.bindings.internal import thop

from ..interface import AttentionForwardArgs, AttentionInputType
from .combined import CombinedFmha
from .fallback import FallbackFmha
from .mmha import MmhaFmha
from .phased import FmhaParams, _generation_max_kv_len
from .registry import _parse_fmha_libs_env
from .xqa import XqaFmha

if TYPE_CHECKING:
    from ..trtllm import TrtllmAttention, TrtllmAttentionMetadata


class LastQueryAttention:
    """Keep the layer's HND view only while its manager and pool generation match."""

    def __init__(self):
        # Prepared queries require trtllm-gen. Respect explicit library choices.
        self._fmha_override = bool(_parse_fmha_libs_env())
        self._manager = None
        self._generation = -1
        self._pool = None
        self._pool_idx = 0

    def prepare(self, attn: TrtllmAttention, md: TrtllmAttentionMetadata) -> bool:
        """Check the full batch before appending any KV."""
        from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        manager = md.kv_cache_manager
        if (
            not isinstance(manager, KVCacheManagerV2)
            or not md.use_paged_context_fmha
            or md.kv_layout != "HND"
            or md.locality_domain_enabled
            or md.mixed_precision_staging is not None
            or md.kv_cache_params is None
            or not md.kv_cache_params.use_cache
            or md.kv_cache_block_offsets is None
            or md.kv_lens_cuda_runtime is None
            or md.kv_lens_cuda_runtime.numel() < md.num_seqs
            or md.seq_lens_cuda is None
            or md.seq_lens_cuda.numel() != md.num_seqs
            or md.kv_cache_block_offsets.size(1) < md.num_seqs
            or md.effective_workspace is None
        ):
            return False
        if md.num_generations and (
            self._fmha_override
            or attn._fmha_libs is not None
            or attn.prepended_fmha_lib_classes
            or md.kv_lens_runtime is None
            or not md.kv_lens_runtime.is_cpu
            or md.kv_lens_runtime.numel() < md.num_seqs
            or md.prompt_lens_cuda_runtime is None
            or md.prompt_lens_cuda_runtime.numel() < md.num_seqs
            or md.prompt_lens_cuda_runtime.device != md.kv_lens_cuda_runtime.device
        ):
            return False
        if (
            self._manager is not None
            and self._manager() is manager
            and self._generation == manager.pool_generation
        ):
            return True

        if (
            (get_sm_version() != 90 and not is_blackwell_datacenter())
            or attn.head_dim != 128
            or attn.num_kv_heads < 1
            or attn.num_heads % attn.num_kv_heads
            or attn.num_heads > 32 * attn.num_kv_heads
            or manager.kv_factor != 2
            or manager.tokens_per_block not in (16, 32, 64, 128)
            or manager.get_layer_page_index_scale(attn.layer_idx) % 2
            or manager._use_per_layer_page_tables
            or manager.is_vswa
            or not hasattr(torch.ops.trtllm, "append_kv_select_last")
        ):
            return False
        layer = manager.layer_offsets[attn.layer_idx]
        window = manager.max_attention_window_vec[layer]
        if window is not None and window < manager.max_seq_len:
            return False
        pool = manager.get_buffers(attn.layer_idx, kv_layout="HND")
        if (
            pool is None
            or pool.dtype != torch.bfloat16
            or not pool.is_contiguous()
            or pool.shape[1:] != (2, attn.num_kv_heads, manager.tokens_per_block, attn.head_dim)
        ):
            return False
        self._manager = weakref.ref(manager)
        self._generation = manager.pool_generation
        self._pool = pool
        self._pool_idx = manager.layer_to_pool_mapping_dict[layer]
        return True

    def _hopper_mixed(
        self,
        attn: TrtllmAttention,
        md: TrtllmAttentionMetadata,
        qkv: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append the unfinished contexts and let stock decode append its own KV."""
        prefix = md.num_ctx_tokens
        contexts = md.num_contexts
        if qkv.shape[0] - prefix != md.num_generations or md.beam_width != 1:
            raise ValueError("Hopper requires one decode token per generation request.")

        # Select with the original mixed batch so the normal cache key, token
        # offsets and page table remain valid. Validate before any cache writes.
        layer = attn.get_local_layer_idx(md)
        window = md.kv_cache_manager.max_attention_window_vec[layer]
        output = qkv.new_empty((qkv.shape[0], attn.num_heads * attn.head_dim))
        args = AttentionForwardArgs(
            output=output,
            is_fused_qkv=True,
            attention_window_size=window if window is not None else md.max_seq_len,
            cu_q_seqlens=md.cu_q_seqlens,
            cu_kv_seqlens=md.cu_kv_seqlens,
        )
        manager = attn._fmha_manager
        assert manager is not None
        fmha = manager.select(attn, qkv, None, None, md, args)
        if isinstance(fmha, CombinedFmha):
            fmha = fmha._get_generation_impl()
        if not isinstance(fmha, (FallbackFmha, XqaFmha, MmhaFmha)):
            # Use the output buffer supplied to the normal BF16 attention path.
            attn.forward(qkv, None, None, md, forward_args=args)
            return output[prefix:], residual[prefix:]
        params = fmha.generation_params(
            qkv, None, None, md, args, md.effective_workspace, 0, md.num_generations
        )
        # Only the prefix enters this kernel. The fused decode kernel receives
        # Q, K and V for the suffix and sees the original host KV bounds.
        torch.ops.trtllm.append_kv_select_last(
            qkv[:prefix],
            residual[:prefix],
            self._pool,
            md.kv_cache_block_offsets[self._pool_idx, :contexts],
            md.seq_lens_cuda[:contexts],
            md.kv_lens_cuda_runtime[:contexts],
            contexts,
        )
        fmha.run_generation(params)
        return output[prefix:], residual[prefix:]

    def forward(
        self,
        attn: TrtllmAttention,
        md: TrtllmAttentionMetadata,
        qkv: torch.Tensor,
        residual: torch.Tensor,
        unfinished: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append each token once. Only decode requests need an attention output.

        The caller checks the packed lengths on the host before this operation.
        Each length must be positive. The sum must equal the number of QKV rows.
        The decode suffix has one token per request.
        """
        if unfinished != md.num_contexts:
            raise ValueError("Prepared decode requires all context chunks to be unfinished.")
        count = md.num_seqs
        if unfinished < count and get_sm_version() == 90:
            return self._hopper_mixed(attn, md, qkv, residual)
        if unfinished < count and not is_blackwell_datacenter():
            raise ValueError("Prepared decode requires a Blackwell data center GPU.")
        offsets = md.kv_cache_block_offsets[self._pool_idx, :count]
        lengths = md.kv_lens_cuda_runtime[:count]
        query, residual = torch.ops.trtllm.append_kv_select_last(
            qkv, residual, self._pool, offsets, md.seq_lens_cuda, lengths, unfinished
        )
        n = count - unfinished
        if not n:
            return query, residual

        # Match the eager generation phase. Its host KV bound controls the
        # kernel's split count and can change BF16 reduction order.
        lengths = lengths[unfinished:]
        query = query.view(n, attn.num_heads, attn.head_dim)
        output = torch.empty_like(query)
        window = md.kv_cache_manager.max_seq_len
        thop.trtllm_gen_run_generation(
            FmhaParams(
                attn=attn,
                meta=md,
                fwd=AttentionForwardArgs(
                    output=output,
                    attention_input_type=AttentionInputType.generation_only,
                    is_fused_qkv=False,
                ),
                workspace=md.effective_workspace,
                query_input=query,
                is_prepared_query=True,
                output=output,
                sequence_lengths=lengths,
                context_lengths=md.prompt_lens_cuda_runtime[unfinished:count],
                input_seq_length=1,
                max_past_kv_length=_generation_max_kv_len(md),
                max_attention_window_size=window,
                cyclic_attention_window_size=window,
                num_tokens=n,
                tokens_per_block=md.kv_cache_manager.tokens_per_block,
                kv_factor=2,
                batch_size=n,
                num_requests=n,
                num_gen_tokens=n,
                seq_offset=unfinished,
                local_layer_idx=attn.get_local_layer_idx(md),
            )
        )
        return output.view(n, -1), residual
