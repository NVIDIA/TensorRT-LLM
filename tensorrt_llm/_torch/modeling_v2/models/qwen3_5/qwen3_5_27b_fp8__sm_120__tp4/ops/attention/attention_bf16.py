# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gated-GQA attention core of the 16 full-attention layers over a bf16 paged KV cache.

A narrow front for the catalog's ``thop_attention`` (TensorRT-LLM's native phased AttentionOp via
``FallbackFmha``): packed ``[Q | K | V]`` rows with RoPE and the q/k norms already applied
(``qkv_gemma_rmsnorm_rope_gate``
writes exactly this layout), K/V appended to the paged cache, then causal attention (context rows over their cached
prefix and themselves; generation rows, including MTP verify blocks of ``predicted_tokens_per_seq`` rows, over their
whole history). The softmax scale is the default ``1/sqrt(head_size)``. No in-kernel RoPE, no sinks, no window.

Per-rank TP4 geometry: 6 query heads, 1 KV head, head size 256, bf16 pool, 32 tokens per page.

Call signature::

    attention_bf16(qkv, output, batch, *, layer_idx, num_contexts, num_ctx_tokens,
                   predicted_tokens_per_seq=1, num_heads=6, num_kv_heads=1, head_size=256,
                   use_paged_context_fmha=True) -> output

``qkv`` ``[T, (num_heads + 2 * num_kv_heads) * head_size]`` bf16 (context rows first); ``output`` ``[T, num_heads *
head_size]`` written in place and returned. ``batch`` is an ``AttentionBatch`` (the step metadata the cache manager
owns): per-sequence ``kv_lens`` (cached + new, device and host int32), ``context_lengths`` (device and host int32),
``request_types`` (host int32, 0 = context, 1 = generation), ``block_offsets`` (int32 ``[pools, max_seqs, 2,
max_blocks]``, K page offset ``2 * page`` and V ``2 * page + 1`` in a single-layer pool), ``pool_pointers`` (host int64
``[pools, 2]``), ``pool_mapping`` (host int32 ``[layers, 2]``), ``workspace`` (an int8 tensor the op grows in place),
``max_num_requests``, ``max_seq_len``, ``tokens_per_block``. ``layer_idx`` is the layer's row in ``pool_mapping``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention


@dataclass
class AttentionBatch:
    """Per-step metadata for ``attention_bf16`` (one object serves every attention layer of the step)."""

    kv_lens: torch.Tensor  # device int32 [num_seqs]: cached + new tokens per sequence
    host_kv_lens: torch.Tensor  # host int32 [num_seqs]
    host_total_kv_lens: (
        torch.Tensor
    )  # host int32 [2]: sum of context kv lens, sum of generation kv lens
    context_lengths: torch.Tensor  # device int32 [num_seqs]
    host_context_lengths: torch.Tensor  # host int32 [num_seqs]
    request_types: torch.Tensor  # host int32 [num_seqs]: 0 context, 1 generation
    block_offsets: torch.Tensor  # int32 [pools, max_seqs, 2, max_blocks]
    pool_pointers: torch.Tensor  # host int64 [pools, 2]
    pool_mapping: torch.Tensor  # host int32 [layers, 2]
    workspace: torch.Tensor  # int8, grown in place by the op
    max_num_requests: int
    max_seq_len: int
    tokens_per_block: int
    spec: Optional["SpecDecodeParams"] = None  # set on MTP engines: XQA multi-token verify rows


@dataclass
class SpecDecodeParams:
    """Linear-draft (non-tree) spec-decode inputs of the XQA verify kernel on SM120: every generation sequence
    carries ``draft_len + 1`` rows; build once with ``make_spec_decode_params`` and keep for the engine's life."""

    generation_lengths: torch.Tensor  # device int32 [max_num_requests], all draft_len + 1
    position_offsets: torch.Tensor  # device int32 [max_num_requests, draft_len + 1], 0..draft_len
    packed_mask: (
        torch.Tensor
    )  # device int32 [max_num_requests, draft_len + 1, ceil((draft_len + 1) / 32)]


def make_spec_decode_params(
    max_num_requests: int, draft_len: int, device="cuda"
) -> SpecDecodeParams:
    """The causal (lower-triangular) packed mask of a linear draft chain, as the in-tree backend builds it."""
    width = draft_len + 1
    num_blocks = -(-width // 32)
    row = torch.arange(width, dtype=torch.int32, device=device)
    mask = torch.zeros(max_num_requests, width, num_blocks, dtype=torch.int32, device=device)
    remaining = width
    for blk in range(num_blocks):
        if remaining <= 0:
            break
        n = min(32, remaining)
        vals = ((torch.pow(2, torch.arange(n) + 1) - 1).to(torch.int32)).to(device)
        mask[:, blk * 32 : blk * 32 + n, blk] = vals
        remaining -= 32
    return SpecDecodeParams(
        generation_lengths=torch.full((max_num_requests,), width, dtype=torch.int32, device=device),
        position_offsets=row.unsqueeze(0).expand(max_num_requests, -1).contiguous(),
        packed_mask=mask,
    )


_GEOM = dict(num_heads=6, num_kv_heads=1, head_size=256)


class AttentionBf16(OpWrapper):
    ARCHS = frozenset({Arch.SM_120})

    # spec: cached (tokens already in the pool per sequence), new (rows this call appends per sequence),
    # num_contexts, predicted_tokens_per_seq.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="context, one 40-token prompt",
            spec=dict(_GEOM, cached=(0,), new=(40,), num_contexts=1, p=1),
        ),
        Cell(
            why="decode, two sequences over histories 70 and 35",
            spec=dict(_GEOM, cached=(70, 35), new=(1, 1), num_contexts=0, p=1),
        ),
        Cell(
            why="MTP-3 verify (P=4), two sequences",
            spec=dict(_GEOM, cached=(70, 35), new=(4, 4), num_contexts=0, p=4),
        ),
        Cell(
            why="mixed: a 20-row context ahead of two P=4 blocks",
            spec=dict(_GEOM, cached=(0, 31, 64), new=(20, 4, 4), num_contexts=1, p=4),
        ),
        Cell(
            why="chunked prefill: 33 new rows over a 48-token cached prefix",
            spec=dict(_GEOM, cached=(48,), new=(33,), num_contexts=1, p=1),
        ),
    )

    note = """
    Metadata consumed: the AttentionBatch above, from the hybrid cache manager (page offsets, lengths, request types).
    Preconditions: bf16 pool [pages, 2, num_kv_heads, tokens_per_block, head_size] HND layout, K/V page offsets
    2p / 2p+1, kv_lens count the rows being appended, generation rows' predicted_tokens_per_seq q rows each.
    Numerics: within the bf16 default band of the fp32 SDPA reference (bottom-right causal).
    Generation kernels JIT through NVRTC on first use (needs `pip show tensorrt_llm` on PATH).
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        output: torch.Tensor,
        batch: AttentionBatch,
        *,
        layer_idx: int,
        num_contexts: int,
        num_ctx_tokens: int,
        predicted_tokens_per_seq: int = 1,
        num_heads: int = 6,
        num_kv_heads: int = 1,
        head_size: int = 256,
        use_paged_context_fmha: bool = True,
    ) -> torch.Tensor:
        spec = batch.spec if predicted_tokens_per_seq > 1 else None
        return thop_attention(
            q=qkv,
            k=None,
            v=None,
            output=output,
            output_sf=None,
            workspace=batch.workspace,
            sequence_length=batch.kv_lens,
            host_past_key_value_lengths=batch.host_kv_lens,
            host_total_kv_lens=batch.host_total_kv_lens,
            context_lengths=batch.context_lengths,
            host_context_lengths=batch.host_context_lengths,
            host_request_types=batch.request_types,
            max_context_q_len_override=None,
            kv_cache_block_offsets=batch.block_offsets,
            host_kv_cache_pool_pointers=batch.pool_pointers,
            host_kv_cache_pool_mapping=batch.pool_mapping,
            cache_indirection=None,
            kv_scale_orig_quant=None,
            kv_scale_quant_orig=None,
            out_scale=None,
            rotary_inv_freq=None,
            rotary_cos_sin=None,
            latent_cache=None,
            q_pe=None,
            block_ids_per_seq=None,
            attention_sinks=None,
            is_fused_qkv=True,
            update_kv_cache=True,
            predicted_tokens_per_seq=predicted_tokens_per_seq,
            local_layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            tokens_per_block=batch.tokens_per_block,
            max_num_requests=batch.max_num_requests,
            max_context_length=batch.max_seq_len,
            max_seq_len=batch.max_seq_len,
            attention_window_size=batch.max_seq_len,
            beam_width=1,
            mask_type=1,
            quant_mode=0,
            q_scaling=1.0,
            position_embedding_type=0,
            rope_dim=0,
            rope_base=10000.0,
            rope_scale_type=0,
            rope_scale=1.0,
            rope_short_m_scale=1.0,
            rope_long_m_scale=1.0,
            rope_max_positions=1024,
            rope_original_max_positions=1024,
            use_paged_context_fmha=use_paged_context_fmha,
            attention_input_type=0,
            is_mla_enable=False,
            chunked_prefill_buffer_batch_size=1,
            q_lora_rank=None,
            kv_lora_rank=None,
            qk_nope_head_dim=None,
            qk_rope_head_dim=None,
            v_head_dim=None,
            rope_append=None,
            mrope_rotary_cos_sin=None,
            mrope_position_deltas=None,
            helix_position_offsets=None,
            helix_is_inactive_rank=None,
            attention_chunk_size=None,
            softmax_stats_tensor=None,
            is_spec_decoding_enabled=spec is not None,
            use_spec_decoding=spec is not None,
            is_spec_dec_tree=False,
            spec_decoding_generation_lengths=None if spec is None else spec.generation_lengths,
            spec_decoding_position_offsets=None if spec is None else spec.position_offsets,
            spec_decoding_packed_mask=None if spec is None else spec.packed_mask,
            spec_decoding_bl_tree_mask_offset=None,
            spec_decoding_bl_tree_mask=None,
            spec_bl_tree_first_sparse_mask_offset_kv=None,
            sparse_kv_indices=None,
            sparse_kv_offsets=None,
            sparse_attn_indices=None,
            sparse_attn_offsets=None,
            sparse_attn_indices_block_size=0,
            num_contexts=num_contexts,
            num_ctx_tokens=num_ctx_tokens,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_lens,
        kv_lens,
        num_heads: int = 6,
        num_kv_heads: int = 1,
        head_size: int = 256,
    ) -> torch.Tensor:
        """fp32 masked-softmax attention over explicit per-sequence K/V histories (the paged-cache exception to
        mirroring ``__call__``: the output depends on what the pool holds, so the test passes the gathered
        histories). Bottom-right-aligned causal; ``1/sqrt(head_size)`` scale."""
        return thop_attention.reference(
            q, k, v, q_lens, kv_lens, num_heads, num_kv_heads, head_size, head_size, head_size**-0.5
        )

    def is_valid(
        self,
        qkv,
        output,
        batch,
        *,
        layer_idx,
        num_contexts,
        num_ctx_tokens,
        predicted_tokens_per_seq=1,
        num_heads=6,
        num_kv_heads=1,
        head_size=256,
        use_paged_context_fmha=True,
    ) -> None:
        assert (
            qkv.dtype == torch.bfloat16
            and qkv.shape[1] == (num_heads + 2 * num_kv_heads) * head_size
        )
        assert output.shape == (qkv.shape[0], num_heads * head_size)
        assert batch.pool_pointers.device.type == "cpu" and batch.pool_mapping.device.type == "cpu"
        assert predicted_tokens_per_seq == 1 or batch.spec is not None, (
            "MTP verify rows (predicted_tokens_per_seq > 1) need batch.spec (make_spec_decode_params)"
        )


attention_bf16 = AttentionBf16()
