# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GQA DSpark drafter's causal sliding-window block decode: the paged decode over a request's gathered rows,
and the Helix CP ranks' partials merged by log-sum-exp, both equal dense per-query attention under the window mask."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dspark_window import (
    dspark_window_rows,
    gqa_window_attention,
    gqa_window_attention_reference,
    helix_gqa_window_partial,
    helix_gqa_window_plan,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.helix_draft_shard import (
    combine_helix_partials,
)

pytestmark = pytest.mark.cpu_only

_WINDOW, _BLOCK, _PAGE = 16, 5, 4
_KV_HEADS, _GROUP, _HEAD_DIM = 4, 3, 8
_ROW = 2 * _KV_HEADS * _HEAD_DIM
# Contexts shorter than the window (the window floors at position 0), inside it and well past it.
_CTX_LEN = (0, 2, 15, 40)


def _inputs(seed=0):
    """Every position's K and V of each request, the block's at ``ctx_len + j``, and the block's queries."""
    g = torch.Generator().manual_seed(seed)
    ctx_len = torch.tensor(_CTX_LEN)
    positions = int(ctx_len.max()) + _BLOCK
    shape = (len(_CTX_LEN), positions, _KV_HEADS, _HEAD_DIM)
    keys = torch.randn(shape, generator=g)
    values = torch.randn(shape, generator=g)
    query = torch.randn((len(_CTX_LEN), _BLOCK, _KV_HEADS * _GROUP, _HEAD_DIM), generator=g)
    return ctx_len, keys, values, query


def _rows(keys, values):
    """``[B, positions, row]``: each position's ``[K | V]`` row."""
    return torch.cat((keys.flatten(2), values.flatten(2)), dim=-1)


def _paged_pool(rows, ctx_len, ring_rows, seed=1):
    """A pool whose pages are scattered by a random page table, holding each request's positions up to its block's
    last (at ``p mod ring_rows`` with a ring, later positions over earlier ones)."""
    batch, positions = rows.shape[:2]
    pages_per_request = -(-(ring_rows or positions) // _PAGE)
    g = torch.Generator().manual_seed(seed)
    table = torch.randperm(batch * pages_per_request, generator=g).view(batch, pages_per_request)
    pool = torch.zeros(batch * pages_per_request, _PAGE, _ROW)
    for b in range(batch):
        for p in range(int(ctx_len[b]) + _BLOCK):
            slot = p % ring_rows if ring_rows else p
            pool[table[b, slot // _PAGE], slot % _PAGE] = rows[b, p]
    return pool, table


@pytest.mark.parametrize("ring_rows", [None, 24], ids=["dense-table", "ring"])
def test_paged_window_decode_matches_dense_attention(ring_rows):
    ctx_len, keys, values, query = _inputs()
    pool, table = _paged_pool(_rows(keys, values), ctx_len, ring_rows)
    rows, visible = dspark_window_rows(ctx_len, table, _BLOCK, _PAGE, _WINDOW, ring_rows)
    assert rows.shape == (len(_CTX_LEN), _WINDOW + _BLOCK - 1)
    # The query at block slot j sees its window: min(window, ctx_len + j + 1) rows.
    expected = (ctx_len[:, None] + torch.arange(_BLOCK) + 1).clamp(max=_WINDOW)
    assert torch.equal(visible.sum(-1), expected)
    got = gqa_window_attention(query, pool.view(-1, _ROW), rows, visible, _KV_HEADS, _HEAD_DIM)
    want = gqa_window_attention_reference(query, keys, values, ctx_len, _WINDOW)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_a_tensor_parallel_rank_reads_its_own_kv_heads():
    """A rank with half the query heads reads the matching half of the KV heads out of the whole row."""
    ctx_len, keys, values, query = _inputs(seed=2)
    pool, table = _paged_pool(_rows(keys, values), ctx_len, None)
    rows, visible = dspark_window_rows(ctx_len, table, _BLOCK, _PAGE, _WINDOW)
    local = _KV_HEADS // 2
    rank_query = query[:, :, local * _GROUP :]
    got = gqa_window_attention(
        rank_query, pool.view(-1, _ROW), rows, visible, _KV_HEADS, _HEAD_DIM, local, local
    )
    want = gqa_window_attention_reference(
        rank_query, keys[:, :, local:], values[:, :, local:], ctx_len, _WINDOW
    )
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_a_ring_too_small_for_the_window_is_refused():
    table = torch.zeros(1, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="cannot hold"):
        dspark_window_rows(torch.tensor([3]), table, _BLOCK, _PAGE, _WINDOW, ring_rows=16)


@pytest.mark.parametrize(
    "cp_size, window",
    [(2, _WINDOW), (4, _WINDOW), (2, 3)],
    ids=["cp2", "cp4", "cp2-window-below-block"],
)
def test_helix_rank_partials_merge_to_dense_attention(cp_size, window):
    """Global page g of a request lives on CP rank g % cp_size as local page g // cp_size. Each rank attends the
    window rows on its pages and the block rows it owns; the merged partials equal the dense decode, also where a
    rank owns no row of a query's window. A rank gathers only its own run of the window, padded to a fixed
    width: the pool is NaN wherever it holds no committed row, so a padding slot that reached the result would
    show. With a window narrower than the block, the window's lower edge also cuts the block's own rows."""
    ctx_len, keys, values, query = _inputs(seed=3)
    rows = _rows(keys, values)
    batch, positions = rows.shape[:2]
    global_pages = -(-positions // _PAGE)
    local_pages = -(-global_pages // cp_size)
    block_rows = torch.stack(
        [rows[b, int(ctx_len[b]) + j] for b in range(batch) for j in range(_BLOCK)]
    )
    flat_query = query.reshape(batch * _BLOCK, -1, _HEAD_DIM)
    partials, lses = [], []
    for cp_rank in range(cp_size):
        table = torch.arange(batch * local_pages).view(batch, local_pages)
        pool = torch.full((batch * local_pages, _PAGE, _ROW), torch.nan)
        for b in range(batch):
            for page in range(cp_rank, global_pages, cp_size):
                held = rows[b, page * _PAGE : min((page + 1) * _PAGE, int(ctx_len[b]))]
                pool[table[b, page // cp_size], : held.shape[0]] = held
        plan = helix_gqa_window_plan(table, ctx_len, _BLOCK, window, _PAGE, cp_size, cp_rank)
        # The most window rows one rank owns, in whole pages.
        assert plan[0].shape == (batch, -(-(window - 1) // (_PAGE * cp_size)) * _PAGE)
        partial, lse = helix_gqa_window_partial(
            flat_query, pool, plan, block_rows, _KV_HEADS, _HEAD_DIM
        )
        partials.append(partial)
        lses.append(lse)
    got = combine_helix_partials(torch.stack(partials), torch.stack(lses))
    want = gqa_window_attention_reference(query, keys, values, ctx_len, window)
    torch.testing.assert_close(got, want.reshape(got.shape), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "tp_size, cp_size", [(2, 2), (2, 4), (4, 2)], ids=["tp2xcp2", "tp2xcp4", "tp4xcp2"]
)
def test_helix_tp_ranks_merge_their_heads_over_their_cp_group(tp_size, cp_size):
    """Helix TP x CP: every CP group holds all the pages, split over its ranks as above, and its ranks hold the
    query heads of one TP rank, which read that TP rank's KV heads out of the whole rows. Each CP group merges its
    ranks' partials into its TP rank's heads; the groups' heads, in TP order, are the dense decode. The rank with CP
    rank c then keeps the c-th ``1 / cp`` of its group's heads, so the ranks' shares in rank order are every head
    once (checked where a group's heads split over its CP ranks: TP 2 x CP 2 here)."""
    ctx_len, keys, values, query = _inputs(seed=4)
    rows = _rows(keys, values)
    batch, positions = rows.shape[:2]
    global_pages = -(-positions // _PAGE)
    local_pages = -(-global_pages // cp_size)
    block_rows = torch.stack(
        [rows[b, int(ctx_len[b]) + j] for b in range(batch) for j in range(_BLOCK)]
    )
    kv_heads = _KV_HEADS // tp_size
    heads = kv_heads * _GROUP
    table = torch.arange(batch * local_pages).view(batch, local_pages)
    merged = []
    for tp_rank in range(tp_size):
        rank_query = query[:, :, tp_rank * heads : (tp_rank + 1) * heads]
        rank_query = rank_query.reshape(batch * _BLOCK, heads, _HEAD_DIM)
        partials, lses = [], []
        for cp_rank in range(cp_size):
            pool = torch.full((batch * local_pages, _PAGE, _ROW), torch.nan)
            for b in range(batch):
                for page in range(cp_rank, global_pages, cp_size):
                    held = rows[b, page * _PAGE : min((page + 1) * _PAGE, int(ctx_len[b]))]
                    pool[table[b, page // cp_size], : held.shape[0]] = held
            plan = helix_gqa_window_plan(table, ctx_len, _BLOCK, _WINDOW, _PAGE, cp_size, cp_rank)
            partial, lse = helix_gqa_window_partial(
                rank_query,
                pool,
                plan,
                block_rows,
                _KV_HEADS,
                _HEAD_DIM,
                tp_rank * kv_heads,
                kv_heads,
            )
            assert partial.shape == (batch * _BLOCK, heads, _HEAD_DIM)
            partials.append(partial)
            lses.append(lse)
        merged.append(combine_helix_partials(torch.stack(partials), torch.stack(lses)))
    want = gqa_window_attention_reference(query, keys, values, ctx_len, _WINDOW)
    want = want.reshape(batch * _BLOCK, -1, _HEAD_DIM)
    torch.testing.assert_close(torch.cat(merged, dim=1), want, atol=1e-5, rtol=1e-5)
    if heads % cp_size == 0:
        share = heads // cp_size
        shares = [
            group[:, cp_rank * share : (cp_rank + 1) * share]
            for group in merged
            for cp_rank in range(cp_size)
        ]
        torch.testing.assert_close(torch.cat(shares, dim=1), want, atol=1e-5, rtol=1e-5)


def test_helix_partial_refuses_heads_that_do_not_group():
    ctx_len, keys, values, query = _inputs(seed=5)
    table = torch.zeros(len(_CTX_LEN), 16, dtype=torch.long)
    pool = torch.zeros(16, _PAGE, _ROW)
    plan = helix_gqa_window_plan(table, ctx_len, _BLOCK, _WINDOW, _PAGE, 2, 0)
    flat_query = query.reshape(len(_CTX_LEN) * _BLOCK, -1, _HEAD_DIM)
    block_rows = torch.zeros(len(_CTX_LEN) * _BLOCK, _ROW)
    with pytest.raises(ValueError, match="do not group"):
        helix_gqa_window_partial(
            flat_query[:, :5], pool, plan, block_rows, _KV_HEADS, _HEAD_DIM, 0, 2
        )
