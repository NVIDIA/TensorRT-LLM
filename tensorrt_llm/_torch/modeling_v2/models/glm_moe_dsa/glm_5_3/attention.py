# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 DSA for one request on a tensor-parallel GB300 decode worker."""

import torch
import torch.nn.functional as F
from flashinfer.mla import trtllm_batch_decode_with_kv_cache_mla
from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm.deep_gemm import (
    fp8_mqa_logits,
    fp8_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
)

TOPK = 2048
PAGE_SIZE = 64
FP8 = torch.float8_e4m3fn


class AttentionState:
    """Shared by the trunk and embedded drafter; both execute on the engine stream."""

    def __init__(self, theta, positions, max_rows, device, heads, generation_selection):
        # The MLA kernel reads duplicated (cos,sin) pairs. The indexer reads
        # one row of 32 cosines followed by 32 sines. Both use interleaved RoPE.
        inverse = theta ** (-torch.arange(32, device=device, dtype=torch.float32) / 32)
        angles = torch.arange(positions, device=device, dtype=torch.float32)[:, None] * inverse
        cos, sin = angles.cos(), angles.sin()
        self.indexer_rope = torch.stack((cos, sin), dim=1)
        self.mla_rope = torch.stack((cos, sin), dim=-1).repeat(1, 2, 1)
        self.workspace = torch.zeros(32 << 20, device=device, dtype=torch.uint8)
        self.generation_selection = generation_selection
        self.heads = heads
        nbytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(max_rows, heads, 152)
        self.counter = torch.zeros(nbytes, device=device, dtype=torch.uint8)

    def rotate(self, rotary, positions):
        cs = self.indexer_rope.index_select(0, positions)
        cos, sin = cs.unbind(dim=1)
        if rotary.ndim == 3:
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        even, odd = rotary.float().reshape(*rotary.shape[:-1], 32, 2).unbind(dim=-1)
        return (
            torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1)
            .flatten(-2)
            .to(rotary.dtype)
        )


def _local_topk(logits, ends):
    # DeepGEMM decode leaves invalid columns unspecified. Mask them before
    # selection, then mark the short causal rows' padded columns with -1.
    cols = torch.arange(logits.shape[1], device=logits.device)
    scores = logits.masked_fill(cols[None, :] >= ends[:, None], -torch.inf)
    vals, indices = scores.topk(min(scores.shape[-1], TOPK), dim=-1)
    indices = indices.masked_fill(~vals.isfinite(), -1).int()
    return F.pad(indices, (0, TOPK - indices.shape[-1]), value=-1)


def select_decode_scores(scores, lens, width, cap, md):
    """Select 2,048 causal positions from each FP32 decode-score row."""
    # Both measured producers write aligned FP32 scores. The hint-free kernel
    # selects the causal TopK directly from device lengths. Graphs first seen
    # at capture can always use the preallocated CUDA radix workspace.
    from tensorrt_llm._torch.kernels.blackwell.top_k import (
        selfsampling_topk_run_varlen,
        selfsampling_topk_varlen_ready,
    )

    ids = torch.empty((scores.shape[0], TOPK), device=scores.device, dtype=torch.int32)
    if torch.cuda.is_current_stream_capturing() and not selfsampling_topk_varlen_ready(
        scores, ids, next_n=width, compress_ratio=1, max_seq_len=cap
    ):
        torch.ops.trtllm.indexer_topk_decode(
            scores,
            lens,
            ids,
            width,
            TOPK,
            compress_ratio=1,
            radix_aux_indices=md.radix_aux_indices,
            radix_aux_logits=md.radix_aux_logits,
        )
    else:
        selfsampling_topk_run_varlen(
            scores, lens, ids, next_n=width, compress_ratio=1, max_seq_len=cap
        )
    return ids


def _context_prefix(q, weights, cache, md, ends, first_key, nkeys):
    k, scale = torch.ops.trtllm.indexer_k_cache_gather_op(
        cache, md.slot_mapping_fp8_fullkv, md.slot_mapping_scale_fullkv, first_key, nkeys, 128
    )
    tile = max(1, (8 << 20) // max(nkeys, 1))
    parts = []
    for start in range(0, q.shape[0], tile):
        rows = slice(start, start + tile)
        stop = ends[rows]
        logits = fp8_mqa_logits(
            q[rows],
            (k, scale.reshape(-1)),
            weights[rows],
            torch.zeros_like(stop),
            stop,
            clean_logits=False,
        )
        parts.append(_local_topk(logits, stop))
    return torch.cat(parts, 0)


def _context_selection(q, weights, cache, md, ends):
    return _context_prefix(q, weights, cache, md, ends, 0, md.max_ctx_kv_len)


def _generation_selection(q, weights, cache, md, ends):
    # The 8-row target verify exceeds DeepGEMM's SM103 native next_n=4.
    # Use one single-query entry per row with its own causal length. This
    # works even when the executor prepared the schedule for its DSL path.
    rows = q.shape[0]
    lengths = ends.view(rows, 1).contiguous()
    blocks = md.indexer_k_cache_block_offsets[:1].expand(rows, -1).contiguous()
    schedule = get_paged_mqa_logits_metadata(lengths, PAGE_SIZE, md.num_sms)
    logits = fp8_paged_mqa_logits(
        q.unsqueeze(1), cache, weights, lengths, blocks, schedule, md.get_indexer_max_seq_len()
    )
    return _local_topk(logits.reshape(rows, -1), ends)


def _scatter_index_keys(idx, x, positions, state, md, cache):
    k = F.linear(x.to(idx.wk.weight.dtype), idx.wk.weight).to(x.dtype)
    k = F.layer_norm(k, (128,), idx.k_norm.weight.to(k.dtype), idx.k_norm.bias.to(k.dtype), 1e-6)
    k, ks = torch.ops.trtllm.fused_cat_fp8(state.rotate(k[:, :64], positions), k[:, 64:], True)
    torch.ops.trtllm.indexer_k_cache_scatter_op(
        k, ks, cache, md.slot_mapping_fp8, md.slot_mapping_scale, x.shape[0]
    )


def _index_queries(idx, x, q_norm, positions, state):
    n = x.shape[0]
    q = F.linear(q_norm, idx.wq_b.weight).view(n, 32, 128)
    q, qs = torch.ops.trtllm.fused_cat_fp8(state.rotate(q[..., :64], positions), q[..., 64:], True)
    weights = (
        F.linear(x.to(idx.weights_proj.weight.dtype), idx.weights_proj.weight).float()
        * qs.view(n, 32)
        / 64
    )
    return q.view(n, 32, 128), weights


def _indexer(layer_id, idx, x, q_norm, positions, cache_positions, state, md):
    cache = md.kv_cache_manager.get_indexer_k_cache_buffers(layer_id)
    _scatter_index_keys(idx, x, positions, state, md, cache)
    n = x.shape[0]
    shared = md.shared_topk_indices
    if md.in_mtp_draft_loop and md.indexer_skip_topk and md.num_generations:
        return shared[:1].expand(n, -1)
    if (md.num_contexts and md.skip_indexer_for_ctx_reqs) or (
        md.num_generations and md.skip_indexer_for_gen_reqs
    ):
        topk = md.topk_indices_buffer[:n]
    else:
        q, weights = _index_queries(idx, x, q_norm, positions, state)
        ends = (cache_positions + 1).to(torch.int32)
        select = _context_selection if md.num_contexts else state.generation_selection
        topk = select(q, weights, cache, md, ends)
    if md.in_mtp_draft_loop:
        # Draft steps after step zero reuse the last accepted row. Keep a
        # separate returned tensor: the copy may overwrite row zero of shared.
        if md.num_generations and md.mtp_num_accepted is not None:
            row = (md.mtp_num_accepted[:1].long() - 1).clamp(0, n - 1)
            shared[:1].copy_(topk.index_select(0, row))
        else:
            shared[:1].copy_(topk[-1:])
    else:
        shared[:n].copy_(topk)
    return topk


def _pool_rows(md, local, scale, offset):
    # Each block spans the layers of its pool. Offsets are in pages, not bytes.
    pos = local.clamp(min=0).long()
    columns = pos // PAGE_SIZE
    if md.in_mtp_draft_loop:
        # The draft can advance beyond the verifier prefix into a reserved
        # page. INDEX_KEY offsets cover every allocated physical pool slot.
        pages = md.indexer_k_cache_block_offsets[0, columns].long()
        index_scale = md.kv_cache_manager.indexer_k_cache_page_scale
        if index_scale != 1:
            pages = pages // index_scale
    else:
        pages = md.block_table[0, columns].long()
    return ((pages * scale + offset) * PAGE_SIZE + pos % PAGE_SIZE).int()


def _project_qkv(a, x, positions, state):
    n = x.shape[0]
    qa, kv, k_rope = F.linear(x, a.kv_a_proj_with_mqa.weight).split((2048, 512, 64), -1)
    q_norm = flashinfer_rmsnorm(qa.contiguous(), a.q_a_layernorm.weight, 1e-5)
    q = F.linear(q_norm, a.q_b_proj.weight).view(n, state.heads, 256)
    q_latent = torch.einsum("rhn,hln->rhl", q[..., :192], a.k_b_proj_trans)
    fp8_limit = torch.finfo(FP8).max
    q = (
        torch.cat((q_latent, state.rotate(q[..., 192:], positions)), -1)
        .clamp(-fp8_limit, fp8_limit)
        .to(FP8)
    )
    kv = (
        torch.cat(
            (
                flashinfer_rmsnorm(kv.contiguous(), a.kv_a_layernorm.weight, 1e-5),
                state.rotate(k_rope, positions),
            ),
            dim=-1,
        )
        .clamp(-fp8_limit, fp8_limit)
        .to(FP8)
    )
    return q_norm, q, kv


def _sparse_values(a, q, pool, global_rows, local, state):
    n = q.shape[0]
    lengths = (local >= 0).sum(1, dtype=torch.int32)
    out = trtllm_batch_decode_with_kv_cache_mla(
        query=q.unsqueeze(1),
        kv_cache=pool.view(FP8).view(-1, 1, PAGE_SIZE, 576),
        workspace_buffer=state.workspace,
        qk_nope_head_dim=192,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=global_rows.unsqueeze(1),
        seq_lens=lengths,
        max_seq_len=TOPK,
        sparse_mla_top_k=TOPK,
        bmm1_scale=1 / 16,
        bmm2_scale=1.0,
        multi_ctas_kv_counter_buffer=state.counter,
        backend="trtllm-gen",
    ).view(n, state.heads, 512)
    values = torch.einsum("rhl,hvl->rhv", out, a.v_b_proj)
    return values.reshape(n, state.heads * 256)


def sparse_attention(layer_id, layer, x, position_ids, md, state):
    """Return this rank's o_proj contribution and publish a leader's local TopK."""
    if md.num_seqs != 1:
        raise ValueError("GLM-5.3 DSA requires one request")
    n = md.num_tokens
    x = x[:n]
    positions = position_ids.reshape(-1)[:n].long()
    a = layer.self_attn
    q_norm, q, kv = _project_qkv(a, x, positions, state)

    manager = md.kv_cache_manager
    scale, offset = manager.get_primary_pool_page_index_params(manager.layer_offsets[layer_id])
    pool = manager.get_unique_primary_pool().view(torch.uint8).view(-1, 576)
    # C1 has one contiguous query chunk. The executor corrects both lengths on
    # device for acceptance before this forward, including inside the MTP loop.
    cache_positions = (
        md.kv_lens_cuda[0]
        - md.seq_lens_cuda[0]
        + torch.arange(n, device=x.device, dtype=torch.int32)
    )
    loc = _pool_rows(md, cache_positions, scale, offset)
    pool.index_copy_(0, loc.long(), kv.view(torch.uint8))
    idx = a.mqa.indexer
    local = (
        _indexer(layer_id, idx, x, q_norm, positions, cache_positions, state, md)
        if idx is not None
        else md.shared_topk_indices[:n]
    )
    global_rows = _pool_rows(md, local, scale, offset).masked_fill(local < 0, -1)
    return F.linear(_sparse_values(a, q, pool, global_rows, local, state), a.o_proj.weight)
