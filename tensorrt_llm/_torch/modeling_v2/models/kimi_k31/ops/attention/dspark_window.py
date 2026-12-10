# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The causal sliding-window block decode of the Kimi K3.1 GQA DSpark drafter.

The drafter's attention is causal with a sliding window of ``W`` positions: the block query at position ``p``
attends the keys at positions ``[max(0, p - W + 1), p]``, the context rows below the block start ``L`` and the
block's own rows ``L .. p`` alike. Every key and value lives in the request's paged row pool (the block's rows are
stored at ``L + j`` before the decode), one row ``[K | V]`` of every KV head per position.

A request's ``block`` queries read overlapping windows, so the rows are gathered once per request
(:func:`dspark_window_rows`: the union ``[max(0, L - W + 1), L + block - 1]`` of the block's windows and the mask of
the rows each query sees) and the attention is one grouped-query attention per request over them
(:func:`gqa_window_attention`). Device ops with fixed shapes only: CUDA-graph capturable.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.dflash2_ring import (
    dflash2_ring_positions,
)


def dspark_window_rows(
    ctx_len: torch.Tensor,
    page_tables: torch.Tensor,
    block_size: int,
    page_size: int,
    window: int,
    ring_rows: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-request pool rows of the block's causal sliding windows, and the rows each query sees.

    Args:
        ctx_len: ``[B]`` committed context length ``L`` of each request (the block starts there).
        page_tables: ``[B, max_pages]`` pool pages of each request, by position page.
        block_size: queries per request (block positions ``L .. L + block_size - 1``).
        page_size: tokens per pool page.
        window: positions a query attends, itself included (``sliding_window``).
        ring_rows: rows per request of a context ring (:mod:`..spec.dflash2_ring`): position ``p`` is read from
            request row ``p mod ring_rows``. None for a dense table.

    Returns:
        ``(rows, visible)``: int64 ``[B, window + block_size - 1]`` global pool rows (``page * page_size + offset``,
        ascending positions from ``max(0, L - window + 1)``; rows past the block's last position repeat row 0 of the
        request and are visible to no query) and bool ``[B, block_size, window + block_size - 1]``, True where the
        query at block slot ``j`` attends the row.
    """
    width = window + block_size - 1
    if ring_rows and ring_rows < width:
        raise ValueError(
            f"a {ring_rows}-row ring cannot hold a {window}-position window and its block"
        )
    device = ctx_len.device
    batch = ctx_len.shape[0]
    length = ctx_len.long().view(batch, 1)
    pos = (length - (window - 1)).clamp_min(0) + torch.arange(width, device=device)
    pos_q = length + torch.arange(block_size, device=device)
    visible = (pos[:, None, :] <= pos_q[:, :, None]) & (
        pos[:, None, :] > pos_q[:, :, None] - window
    )
    stored = pos < length + block_size
    slot = dflash2_ring_positions(torch.where(stored, pos, torch.zeros_like(pos)), ring_rows)
    page_col = (slot // page_size).clamp_max(page_tables.shape[1] - 1)
    rows = page_tables.long().gather(1, page_col) * page_size + slot % page_size
    return rows, visible


def gqa_window_attention(
    query: torch.Tensor,
    pool_rows: torch.Tensor,
    rows: torch.Tensor,
    visible: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    kv_head_start: int = 0,
    num_local_kv_heads: Optional[int] = None,
) -> torch.Tensor:
    """Grouped-query attention of a request's block queries over its gathered window rows.

    Args:
        query: ``[B, block, H, head_dim]`` normalized, rotated queries of this rank's ``H`` query heads.
        pool_rows: ``[N, 2 * num_kv_heads * head_dim]`` pool rows ``[K | V]`` of every KV head.
        rows: int64 ``[B, R]`` pool rows of each request (:func:`dspark_window_rows`).
        visible: bool ``[B, block, R]`` rows each query attends; a query always sees its own row.
        num_kv_heads: KV heads in a pool row.
        head_dim: width of a head.
        kv_head_start: first KV head this rank's query heads read (their heads are consecutive).
        num_local_kv_heads: KV heads this rank's query heads read; every KV head by default.

    Returns:
        ``[B, block, H, head_dim]`` in the query's dtype: query head ``h`` attends KV head
        ``kv_head_start + h // (H / num_local_kv_heads)`` with scale ``1 / sqrt(head_dim)``.
    """
    batch, block, num_heads, _ = query.shape
    local = num_kv_heads if num_local_kv_heads is None else num_local_kv_heads
    if num_heads % local:
        raise ValueError(f"{num_heads} query heads do not group over {local} KV heads")
    group = num_heads // local
    width = rows.shape[1]
    # This rank's KV heads are sliced out of the pool before the gather, which then copies them alone.
    heads = pool_rows.view(-1, 2, num_kv_heads, head_dim)[
        :, :, kv_head_start : kv_head_start + local
    ]
    kv = heads[rows].to(query.dtype)  # [B, R, 2, local, head_dim]
    key = kv[:, :, 0].transpose(1, 2)  # [B, local, R, head_dim]
    value = kv[:, :, 1].transpose(1, 2)
    # The query heads of one KV head attend together: [B, local, group * block, head_dim].
    grouped = query.permute(0, 2, 1, 3).reshape(batch, local, group * block, head_dim)
    mask = visible[:, None, None].expand(batch, 1, group, block, width)
    mask = mask.reshape(batch, 1, group * block, width)
    out = F.scaled_dot_product_attention(grouped, key, value, attn_mask=mask)
    return out.reshape(batch, num_heads, block, head_dim).permute(0, 2, 1, 3).contiguous()


def gqa_window_attention_reference(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    ctx_len: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """Dense per-query reference of the block decode, in FP32, with no page layout.

    Args:
        query: ``[B, block, H, head_dim]`` queries.
        keys, values: ``[B, positions, num_kv_heads, head_dim]`` every position's K and V, the block's at
            ``ctx_len + j``.
        ctx_len: ``[B]`` committed context lengths.
        window: positions a query attends, itself included.

    Returns:
        ``[B, block, H, head_dim]`` in the query's dtype.
    """
    batch, block, num_heads, head_dim = query.shape
    group = num_heads // keys.shape[2]
    out = torch.empty_like(query, dtype=torch.float32)
    for b in range(batch):
        for j in range(block):
            end = int(ctx_len[b]) + j + 1
            start = max(0, end - window)
            for h in range(num_heads):
                key = keys[b, start:end, h // group].float()
                value = values[b, start:end, h // group].float()
                probs = torch.softmax(key @ query[b, j, h].float() / head_dim**0.5, dim=-1)
                out[b, j, h] = probs @ value
    return out.to(query.dtype)


def helix_gqa_window_plan(
    tables: torch.Tensor,
    lengths: torch.Tensor,
    block: int,
    window: int,
    page_size: int,
    cp_size: int,
    cp_rank: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The rows one Helix CP rank reads for a step's block decode, shared by every layer.

    Global page ``g`` of a request belongs to CP rank ``g % cp_size``, which stores its pages back to back
    (``ops/spec/helix_draft_shard``), so the past window rows a rank owns, positions ``[max(0, L - window + 1), L)``
    on its pages, are one run of its local slots: at most ``ceil((window - 1) / (page_size * cp_size)) *
    page_size`` of them. The block's rows are replicated on every rank, and each is counted by the rank that owns
    its position.

    Args:
        tables: ``[B, max_pages]`` this rank's pages of each request, by rank-local position page.
        lengths: ``[B]`` committed context lengths ``L`` (the block starts there).
        block: queries per request.
        window: positions a query attends, itself included.
        page_size: tokens per pool page.
        cp_size, cp_rank: the Helix CP group size and this rank.

    Returns:
        ``(pages, offsets, stored, visible)``: int64 ``[B, R]`` pool page and in-page offset of each past row
        (``R`` the bound above; a slot past the rank's run reads page ``tables[b, 0]`` offset 0), bool ``[B, R]``
        the slots that hold a row of the run, and bool ``[B, block, R + block]``, True where the query at block
        slot ``j`` attends the past row or the block row on this rank.
    """
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.helix_draft_shard import (
        HelixDraftShard,
    )

    device = lengths.device
    lengths = lengths.long()
    shard = HelixDraftShard(cp_size, cp_rank, page_size)
    bound = -(-(window - 1) // (page_size * cp_size)) * page_size
    first = shard.local_lengths((lengths - (window - 1)).clamp_min(0))
    count = shard.local_lengths(lengths) - first
    index = torch.arange(bound, device=device)
    stored = index < count[:, None]
    slots = (first[:, None] + index).masked_fill(~stored, 0)
    local_page = torch.div(slots, page_size, rounding_mode="floor")
    offsets = slots % page_size
    pages = tables.long().gather(1, local_page)
    # Local page l of this rank is global page l * cp_size + cp_rank.
    past = (local_page * cp_size + cp_rank) * page_size + offsets
    future = lengths[:, None] + torch.arange(block, device=device)
    _, block_owned = shard.local_slots(future)
    # Every past row is below the block, so only the window's lower edge cuts it.
    visible_past = stored[:, None] & (past[:, None] > future[:, :, None] - window)
    visible_block = (
        block_owned[:, None]
        & (future[:, None] <= future[:, :, None])
        & (future[:, None] > future[:, :, None] - window)
    )
    return pages, offsets, stored, torch.cat((visible_past, visible_block), dim=-1)


def helix_gqa_window_partial(
    query: torch.Tensor,
    pool: torch.Tensor,
    plan: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    block_rows: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    kv_head_start: int = 0,
    num_local_kv_heads: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One Helix CP rank's partial of the block decode over the rows it owns, in FP32.

    Args:
        query: ``[B * block, H, head_dim]`` normalized, rotated queries of this rank's ``H`` query heads: every
            query head at TP 1, this TP rank's share of them above it.
        pool: ``[pages, page_size, 2 * num_kv_heads * head_dim]`` this rank's pages of rows ``[K | V]``.
        plan: the step's rows on this rank (:func:`helix_gqa_window_plan`).
        block_rows: ``[B * block, 2 * num_kv_heads * head_dim]`` the block's rows.
        num_kv_heads, head_dim: the layout of a row.
        kv_head_start: first KV head this rank's query heads read (their heads are consecutive).
        num_local_kv_heads: KV heads this rank's query heads read; every KV head by default.

    Returns:
        ``(partial, lse)``: ``[B * block, H, head_dim]`` this rank's attention output in the query's dtype (zeros
        for a query with no visible row here) and ``[B * block, H]`` the base-2 log-sum-exp of its scores (``-inf``
        there), which :func:`..spec.helix_draft_shard.combine_helix_partials` merges over the ranks.
    """
    pages, offsets, stored, visible = plan
    batch, block = visible.shape[:2]
    num_heads = query.shape[1]
    local = num_kv_heads if num_local_kv_heads is None else num_local_kv_heads
    if num_heads % local:
        raise ValueError(f"{num_heads} query heads do not group over {local} KV heads")
    group = num_heads // local
    heads = slice(kv_head_start, kv_head_start + local)
    # This rank's KV heads are sliced out of the pool before the gather, which then copies them alone.
    context = pool.view(*pool.shape[:2], 2, num_kv_heads, head_dim)[:, :, :, heads]
    context = context[pages, offsets].float()  # [B, R, 2, local, head_dim]
    # A slot past the rank's run holds another position's row, or none: it adds nothing, whatever it holds.
    context.masked_fill_(~stored[..., None, None, None], 0)
    block_kv = block_rows.view(batch, block, 2, num_kv_heads, head_dim)[:, :, :, heads]
    kv = torch.cat((context, block_kv.float()), dim=1)
    grouped = query.float().view(batch, block, local, group, head_dim)
    scores = torch.einsum("bqngd,bknd->bqngk", grouped, kv[:, :, 0]) / math.sqrt(head_dim)
    scores.masked_fill_(~visible[:, :, None, None], -torch.inf)
    probs = scores.softmax(-1).nan_to_num(0)
    partial = torch.einsum("bqngk,bknd->bqngd", probs, kv[:, :, 1])
    partial = partial.reshape(batch * block, num_heads, head_dim).to(query.dtype)
    lse = (scores.logsumexp(-1) / math.log(2)).reshape(batch * block, num_heads)
    return partial, lse


def helix_gqa_window_attention(
    query: torch.Tensor,
    pool: torch.Tensor,
    plan: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    block_rows: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    mapping,
    kv_head_start: int = 0,
    num_local_kv_heads: Optional[int] = None,
) -> torch.Tensor:
    """The block decode over a context page-sharded over the Helix CP ranks: this rank's partial
    (:func:`helix_gqa_window_partial`), all-gathered over the CP group and merged by log-sum-exp.

    The ranks of a CP group hold the same query heads (``query``'s, with their KV heads ``kv_head_start`` and
    ``num_local_kv_heads``) and disjoint pages, so the merge is over ``mapping``'s CP group alone, whatever its TP
    size. Eager FP32 attention and a CP all-gather, as the DFlash2 drafter's Helix decode
    (``ops/attention/helix``): not CUDA-graph capturable. Returns ``[B * block, H, head_dim]`` in the query's
    dtype, every query head of ``query``.
    """
    from tensorrt_llm._torch.distributed.ops import cp_allgather
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.helix_draft_shard import (
        combine_helix_partials,
    )

    partial, lse = helix_gqa_window_partial(
        query, pool, plan, block_rows, num_kv_heads, head_dim, kv_head_start, num_local_kv_heads
    )
    return combine_helix_partials(
        cp_allgather(partial[None], mapping, dim=0), cp_allgather(lse[None], mapping, dim=0)
    )


def helix_gqa_window_shard_attention(
    query: torch.Tensor,
    pool: torch.Tensor,
    plan: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    block_rows: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    mapping,
) -> torch.Tensor:
    """This rank's head shard of the block decode over a context page-sharded over the Helix CP ranks.

    The decode of :func:`helix_gqa_window_attention` through the Helix exchange and combine of the engine's
    attention layers (``_torch/attention/attention._helix_post_process``, the path of the target's MLA layers): a
    rank sends head shard ``c`` of its partial (:func:`helix_gqa_window_partial`) and of the partial's base-2
    log-sum-exp to CP rank ``c`` and merges the shards it receives in one kernel. No rank gathers the heads another
    rank projects out, and the merge is not a chain of elementwise kernels.

    Args:
        query, pool, plan, block_rows, num_kv_heads, head_dim: as :func:`helix_gqa_window_partial`; the query is
            BF16 or FP16, which the exchange carries.
        mapping: the Helix CP mapping of the group that shards the context. Its ``cp_config`` picks the transport
            of the exchange: the NCCL all-to-all, or the MNNVL FIFO, whose workspace is cached by mapping.

    Returns:
        ``[B * block, H // cp_size, head_dim]`` in the query's dtype: query heads
        ``[cp_rank * H // cp_size, (cp_rank + 1) * H // cp_size)``, the shard the row-parallel ``o_proj`` reads.
    """
    from tensorrt_llm._torch.attention.attention import _helix_post_process

    partial, lse = helix_gqa_window_partial(query, pool, plan, block_rows, num_kv_heads, head_dim)
    rows, num_heads = lse.shape
    heads = num_heads // mapping.cp_size
    # A query with no visible row on this rank is already the combine's no-op (a zero partial and an LSE of -inf),
    # so the exchange gets no mask.
    merged = _helix_post_process(
        partial.contiguous().view(rows, num_heads * head_dim),
        lse.view(rows, num_heads, 1),
        mapping,
        heads,
        head_dim,
        is_lse=True,
    )
    return merged.view(rows, heads, head_dim)


__all__ = [
    "dspark_window_rows",
    "gqa_window_attention",
    "gqa_window_attention_reference",
    "helix_gqa_window_attention",
    "helix_gqa_window_partial",
    "helix_gqa_window_plan",
    "helix_gqa_window_shard_attention",
]
