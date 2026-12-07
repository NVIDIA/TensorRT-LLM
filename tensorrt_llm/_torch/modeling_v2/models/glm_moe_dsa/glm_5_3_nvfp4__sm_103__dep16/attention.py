# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-local FP8 DSA with request-major paged index and latent caches on GB300."""

import torch

from tensorrt_llm.deep_gemm import fp8_paged_mqa_logits, get_paged_mqa_logits_metadata

from ..glm_5_3.attention import (
    PAGE_SIZE,
    _context_prefix,
    _index_queries,
    _local_topk,
    _project_qkv,
    _scatter_index_keys,
    _sparse_values,
    select_decode_scores,
)
from ..glm_5_3.attention import AttentionState as FamilyAttentionState
from ..glm_5_3.indexer import mtp7_paged_scores


class AttentionState(FamilyAttentionState):
    def __init__(self, theta, positions, max_rows, device, heads=64):
        super().__init__(theta, positions, max_rows, device, heads, None)


def _cache_positions(md, owners):
    """Translate packed query offsets to the overlap-corrected position in each request."""
    lengths = md.seq_lens_cuda[: md.num_seqs]
    ends = lengths.cumsum(0, dtype=torch.int32)
    past_minus_row_start = md.kv_lens_cuda[: md.num_seqs] - ends
    rows = torch.arange(owners.numel(), device=owners.device, dtype=torch.int32)
    return past_minus_row_start[owners] + rows


def _request_pages(md):
    if not md.in_mtp_draft_loop:
        return md.req_idx_per_token[: md.num_tokens], md.block_table
    # The draft can advance past the prepared target prefix, into a page
    # already reserved by its manager. INDEX_KEY offsets cover that complete
    # allocation and encode the same physical slots as the latent pool.
    table = md.indexer_k_cache_block_offsets[: md.num_seqs]
    index_page_scale = md.kv_cache_manager.indexer_k_cache_page_scale
    if index_page_scale != 1:
        table = table // index_page_scale
    ends = md.seq_lens_cuda[: md.num_seqs].cumsum(0, dtype=torch.int32)
    rows = torch.arange(md.num_tokens, device=ends.device, dtype=torch.int32)
    return torch.searchsorted(ends, rows, right=True, out_int32=True), table


def _physical_rows(table, owners, local, scale, offset):
    if local.ndim == 2:
        # The remap kernel propagates padding, converts local positions to
        # physical pool rows, and applies the layer offset in a single launch.
        return torch.ops.trtllm.convert_req_index_to_global(
            owners.int(), table, local, PAGE_SIZE, local.shape[1], scale * PAGE_SIZE, offset
        )
    pos = local.clamp(min=0).long()
    pages = table[owners, pos // PAGE_SIZE]
    return ((pages * scale + offset) * PAGE_SIZE + pos.remainder(PAGE_SIZE)).int()


def _context_rows(q, weights, cache, md, ends):
    # Context gather mappings pack one complete cached prefix per request.
    # Use host-prepared counts to slice those mappings, and device lengths
    # to enforce the causal end of each query in that prefix.
    count = md.num_contexts
    q_start = k_start = 0
    selected = []
    for queries, keys in zip(md.seq_lens[:count].tolist(), md.kv_lens_runtime[:count].tolist()):
        if queries:
            window = slice(q_start, q_start + queries)
            selected.append(
                _context_prefix(q[window], weights[window], cache, md, ends[window], k_start, keys)
            )
        q_start += queries
        k_start += keys
    return torch.cat(selected) if len(selected) != 1 else selected[0]


def _generation_rows(q, weights, cache, md, ends, owners):
    batch, rows = md.num_generations, q.shape[0]
    width = rows // batch
    cap = md.get_indexer_max_seq_len()
    table = md.indexer_k_cache_block_offsets[md.num_contexts : md.num_seqs]
    lens = md.kv_lens_cuda[md.num_contexts : md.num_seqs]
    regular = not md.is_ragged_verify and rows == width * batch
    if regular and md.use_cute_dsl_paged_mqa_logits:
        if (
            width == 8
            and batch in (1, 7)
            and md.dsl_expand_factor == 2
            and md.dsl_atom == 4
            and not md.in_mtp_draft_loop
        ):
            scores = mtp7_paged_scores(
                q,
                cache,
                weights,
                md.kv_lens_expanded_cuda,
                md.block_table_expanded,
                md.scheduler_metadata_buffer_expanded,
                cap,
            )
        elif width <= 4 or (width == 6 and 10 <= batch <= 16):
            # A 192-column MMA tile scans each request's FP8 pages once for
            # six rows and 32 heads. The unsplit schedule has one row per request.
            scores = torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits(
                q.reshape(batch, width, 32, 128),
                cache,
                weights,
                lens,
                table,
                md.scheduler_metadata_buffer,
                cap,
            )
        else:
            scores = None
        if scores is not None:
            return select_decode_scores(scores, lens, width, cap, md)
    # Ragged verifies and other graph buckets use an independent length,
    # page row and causal mask for every query.
    lengths = ends.view(rows, 1).contiguous()
    blocks = md.indexer_k_cache_block_offsets.index_select(0, owners)
    schedule = get_paged_mqa_logits_metadata(lengths, PAGE_SIZE, md.num_sms)
    logits = fp8_paged_mqa_logits(q.unsqueeze(1), cache, weights, lengths, blocks, schedule, cap)
    return _local_topk(logits.reshape(rows, -1), ends)


def _shared_rows(md):
    # Context requests store their last query. Generation requests store the
    # row selected by the accepted prefix within their own (possibly ragged) range.
    lengths = md.seq_lens_cuda[: md.num_seqs].long()
    final = lengths.cumsum(0) - 1
    if md.mtp_num_accepted is not None and md.num_generations:
        gen = slice(md.num_contexts, md.num_seqs)
        accepted = md.mtp_num_accepted[gen].long().clamp(min=1).minimum(lengths[gen])
        final[gen] += accepted - lengths[gen]
    return final


def _select(layer_id, idx, x, q_norm, positions, cache_positions, owners, md, state):
    cache = md.kv_cache_manager.get_indexer_k_cache_buffers(layer_id)
    _scatter_index_keys(idx, x, positions, state, md, cache)
    ctx = md.num_ctx_tokens
    reuse = md.in_mtp_draft_loop and md.indexer_skip_topk
    compute_ctx = ctx and not md.skip_indexer_for_ctx_reqs
    compute_gen = md.num_generations and not md.skip_indexer_for_gen_reqs and not reuse
    if compute_ctx or compute_gen:
        q, weights = _index_queries(idx, x, q_norm, positions, state)
        ends = (cache_positions + 1).int()

    pieces = []
    if ctx:
        pieces.append(
            _context_rows(q[:ctx], weights[:ctx], cache, md, ends[:ctx])
            if compute_ctx
            else md.topk_indices_buffer[:ctx]
        )
    if md.num_generations:
        if compute_gen:
            gen = _generation_rows(q[ctx:], weights[ctx:], cache, md, ends[ctx:], owners[ctx:])
        elif reuse and not md.skip_indexer_for_gen_reqs:
            gen = md.shared_topk_indices.index_select(0, owners[ctx:])
        else:
            gen = md.topk_indices_buffer[ctx : x.shape[0]]
        pieces.append(gen)
    local = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    shared = md.shared_topk_indices
    if md.in_mtp_draft_loop:
        if not reuse:
            shared[: md.num_seqs].copy_(local.index_select(0, _shared_rows(md)))
    else:
        shared[: x.shape[0]].copy_(local)
    return local


def sparse_attention(layer_id, layer, x, position_ids, md, state):
    n = md.num_tokens
    if not n:
        return x[:0]
    x = x[:n]
    pos = position_ids.reshape(-1)[:n].long()
    a = layer.self_attn
    q_norm, q, kv = _project_qkv(a, x, pos, state)
    owners, table = _request_pages(md)
    cache_positions = _cache_positions(md, owners)
    manager = md.kv_cache_manager
    scale, offset = manager.get_primary_pool_page_index_params(manager.layer_offsets[layer_id])
    pool = manager.get_unique_primary_pool().view(torch.uint8).view(-1, 576)
    dst = _physical_rows(table, owners, cache_positions, scale, offset)
    pool.index_copy_(0, dst.long(), kv.view(torch.uint8))
    idx = a.mqa.indexer
    local = (
        _select(layer_id, idx, x, q_norm, pos, cache_positions, owners, md, state)
        if idx is not None
        else md.shared_topk_indices[:n]
    )
    # Bound the long-prefill scratch for converting the 2048 row-local positions
    # into global pool addresses. Decode and verification stay in one call.
    pieces = []
    for begin in range(0, n, 256):
        tile = slice(begin, min(n, begin + 256))
        selected = local[tile]
        physical = _physical_rows(table, owners[tile], selected, scale, offset)
        pieces.append(_sparse_values(a, q[tile], pool, physical, selected, state))
    values = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    return a.o_proj(values)
