# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pool top-k of a sparse MLA step, expanded to packed latent-cache rows, in one launch.

Per row: the ``select_k`` highest pool scores among the row's ``kv_len // kpool`` complete
pools (an exact radix select on the FP32 bits), each selected pool expanded to its ``kpool``
latent-cache row ids, then the rows of the incomplete trailing pool, packed from column 0 in
pool order and padded with -1. A row with no visible key gets one dummy id 0, length 1 and
``nonempty`` False. Equal scores at the threshold go to the lower pool ids.
Both context and generation traverse the selected pools in ascending order, so the attention
reduction does not depend on the order in which concurrent blocks emitted winners.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .compact_sparse_rows import compact_sparse_rows
from .indexer_topk import indexer_topk
from .kpool_expand import kpool_expand


@triton.jit
def _order_key(scores):
    """FP32 -> uint32 with the same order (larger float, larger key)."""
    bits = scores.to(tl.uint32, bitcast=True)
    return tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)


@triton.jit
def _in_prefix(key, thresh, shift):
    """Whether ``key`` agrees with ``thresh`` on the bits above ``shift + 8`` (all of them in the
    first pass; two shifts keep every shift amount below 32)."""
    return ((key >> (shift + 7)) >> 1) == ((thresh >> (shift + 7)) >> 1)


@triton.jit
def _radix_step(hist, remaining, thresh, shift):
    """Fix the 8 key bits at ``shift`` of the ``remaining``-th largest key from their histogram."""
    bins = tl.arange(0, 256)
    at_or_above = tl.cumsum(hist, 0, reverse=True)
    b = tl.max(tl.where(at_or_above >= remaining, bins, -1), 0)
    remaining -= tl.sum(tl.where(bins > b, hist, 0), 0)
    return remaining, thresh | (b.to(tl.uint32) << shift)


@triton.jit
def _select_in_registers(srow, sel_row, num_cand, SELECT_K: tl.constexpr, WIDTH: tl.constexpr):
    """Rows with at most ``WIDTH`` candidates: one load, the radix passes and the emit on the
    register tile. Writes the selected pool ids ascending to ``sel_row``; returns their count."""
    idx = tl.arange(0, WIDTH)
    m = idx < num_cand
    key = _order_key(tl.load(srow + idx, mask=m, other=0.0))
    thresh = tl.zeros([], tl.uint32)
    ties = tl.full([], 1 << 30, tl.int32)
    if num_cand > SELECT_K:
        remaining = tl.full([], SELECT_K, tl.int32)
        # Runtime pass loop: an unrolled one quadruples the code, which is fetched cold on
        # every decode layer.
        for p in range(4):
            shift = (24 - 8 * p).to(tl.uint32)
            match = m & _in_prefix(key, thresh, shift)
            hist = tl.histogram(((key >> shift) & 255).to(tl.int32), 256, mask=match)
            remaining, thresh = _radix_step(hist, remaining, thresh, shift)
        ties = remaining
    eq = m & (key == thresh)
    sel = (m & (key > thresh)) | (eq & (tl.cumsum(eq.to(tl.int32), 0) <= ties))
    dest = tl.cumsum(sel.to(tl.int32), 0) - 1
    tl.store(sel_row + dest, idx.to(tl.int32), mask=sel)
    return tl.sum(sel.to(tl.int32), 0)


@triton.jit
def _select_chunked(srow, sel_row, num_cand, SELECT_K: tl.constexpr, CHUNK: tl.constexpr):
    """Longer rows: every radix pass and the emit stream the scores in ``CHUNK``-wide pieces."""
    lane = tl.arange(0, CHUNK)
    thresh = tl.zeros([], tl.uint32)
    remaining = tl.full([], SELECT_K, tl.int32)
    for p in range(4):
        shift = (24 - 8 * p).to(tl.uint32)
        hist = tl.zeros([256], tl.int32)
        for c0 in range(0, num_cand, CHUNK):
            idx = c0 + lane
            m = idx < num_cand
            key = _order_key(tl.load(srow + idx, mask=m, other=0.0))
            m = m & _in_prefix(key, thresh, shift)
            hist += tl.histogram(((key >> shift) & 255).to(tl.int32), 256, mask=m)
        remaining, thresh = _radix_step(hist, remaining, thresh, shift)
    n_sel = tl.zeros([], tl.int32)
    ties_seen = tl.zeros([], tl.int32)
    for c0 in range(0, num_cand, CHUNK):
        idx = c0 + lane
        m = idx < num_cand
        key = _order_key(tl.load(srow + idx, mask=m, other=0.0))
        eq = m & (key == thresh)
        eq_rank = ties_seen + tl.cumsum(eq.to(tl.int32), 0)
        sel = (m & (key > thresh)) | (eq & (eq_rank <= remaining))
        dest = n_sel + tl.cumsum(sel.to(tl.int32), 0) - 1
        tl.store(sel_row + dest, idx.to(tl.int32), mask=sel)
        ties_seen += tl.sum(eq.to(tl.int32), 0)
        n_sel += tl.sum(sel.to(tl.int32), 0)
    return n_sel


@triton.jit(do_not_specialize_on_alignment=["KV_LENS", "REQUEST_IDS"])
def _kpool_select_kernel(
    SCORES,
    KV_LENS,
    BT,
    REQUEST_IDS,
    SEL,
    PACKED,
    LENGTHS,
    NONEMPTY,
    score_stride,
    bt_stride,
    tpb,
    base_row,
    rows_per_slot,
    SELECT_K: tl.constexpr,
    KPOOL: tl.constexpr,
    KPOOL_P2: tl.constexpr,
    OUT_W: tl.constexpr,
    PAD_BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDE: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    table = r if REQUEST_IDS is None else tl.load(REQUEST_IDS + r).to(tl.int64)
    kv_len = tl.load(KV_LENS + r).to(tl.int64)
    num_cand = kv_len // KPOOL
    srow = SCORES + r * score_stride
    sel_row = SEL + r * SELECT_K
    # Emit into SEL[r, :n_sel] on one register tile, streaming longer rows in chunks. With
    # WIDE, rows of up to twice WIDTH candidates take a double-width register tile instead of
    # two chunks; a row's cost follows the tile it runs on, so the narrow tile stays the first
    # choice and longer rows keep WIDTH-wide chunks.
    if num_cand <= WIDTH:
        n_sel = _select_in_registers(srow, sel_row, num_cand, SELECT_K, WIDTH)
    elif WIDE and num_cand <= 2 * WIDTH:
        n_sel = _select_in_registers(srow, sel_row, num_cand, SELECT_K, 2 * WIDTH)
    else:
        n_sel = _select_chunked(srow, sel_row, num_cand, SELECT_K, WIDTH)
    tl.debug_barrier()

    # Expand: selected pool i -> columns [i * KPOOL, (i + 1) * KPOOL).
    i = tl.arange(0, SELECT_K)
    mm = tl.arange(0, KPOOL_P2)
    ok = (i < n_sel)[:, None] & (mm < KPOOL)[None, :]
    j = tl.load(SEL + r * SELECT_K + i, mask=i < n_sel, other=0).to(tl.int64)
    pos = j[:, None] * KPOOL + mm[None, :]
    page = pos // tpb
    slot = tl.load(BT + table * bt_stride + page, mask=ok, other=0).to(tl.int64)
    rows = base_row + slot * rows_per_slot + (pos - page * tpb)
    tl.store(PACKED + r * OUT_W + i[:, None] * KPOOL + mm[None, :], rows.to(tl.int32), mask=ok)

    # The incomplete trailing pool, always visible to its own query.
    tail_count = kv_len - num_cand * KPOOL
    t = tl.arange(0, KPOOL_P2)
    tvalid = t < tail_count
    tpos = num_cand * KPOOL + t
    tpage = tpos // tpb
    tslot = tl.load(BT + table * bt_stride + tpage, mask=tvalid, other=0).to(tl.int64)
    trows = base_row + tslot * rows_per_slot + (tpos - tpage * tpb)
    length = n_sel * KPOOL + tail_count.to(tl.int32)
    tl.store(PACKED + r * OUT_W + n_sel * KPOOL + t, trows.to(tl.int32), mask=tvalid)

    # -1 after the packed ids; a row with none gets the dummy id 0.
    start = tl.maximum(length, 1)
    for c0 in range(0, OUT_W, PAD_BLOCK):
        col = c0 + tl.arange(0, PAD_BLOCK)
        tl.store(
            PACKED + r * OUT_W + col,
            tl.full([PAD_BLOCK], -1, tl.int32),
            mask=(col >= start) & (col < OUT_W),
        )
    if length == 0:
        tl.store(PACKED + r * OUT_W, 0)
    tl.store(LENGTHS + r, tl.maximum(length, 1))
    tl.store(NONEMPTY + r, length > 0)


class KpoolSelect(OpWrapper):
    """``scores`` FP32 [R, >= max candidates], ``kv_lens`` [R], ``block_tables``
    [requests, blocks] (context rows index these with ``request_ids``, generation
    has a table per row) -> (``packed`` int32 [R, W], ``lengths`` int32 [R], ``nonempty`` bool [R]) with
    ``W = cdiv(out_width, 64) * 64``, the layout ``compact_sparse_rows`` returns."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="MTP-3 verify of one 13K-token request", spec=dict(rows=4, kv=13312, pools=32800)),
        Cell(
            why="MTP-3 verify of eight 13K-token requests",
            spec=dict(rows=32, kv=13312, pools=32800),
        ),
        Cell(
            why="short contexts: fewer complete pools than select_k",
            spec=dict(rows=4, kv=1500, pools=32800),
        ),
        Cell(
            why="20K-token context: chunked radix passes", spec=dict(rows=4, kv=20000, pools=32800)
        ),
        Cell(why="128K-token context", spec=dict(rows=2, kv=131072, pools=32800)),
        Cell(
            why="short context rows sharing block tables, fewer candidates than top-k",
            spec=dict(rows=7, kv=399, pools=104, context=True),
        ),
        Cell(
            why="prefill crossing a radix tile with tied scores and non-contiguous rows",
            spec=dict(rows=257, kv=8204, pools=2056, context=True),
        ),
    )

    def __call__(
        self,
        scores: torch.Tensor,
        kv_lens: torch.Tensor,
        block_tables: torch.Tensor,
        tokens_per_block: int,
        *,
        select_k: int,
        kpool: int,
        base_row: int,
        rows_per_slot: int,
        out_width: int,
        request_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = scores.shape[0]
        width = triton.cdiv(out_width, 64) * 64
        packed = torch.empty((rows, width), dtype=torch.int32, device=scores.device)
        lengths = torch.empty(rows, dtype=torch.int32, device=scores.device)
        nonempty = torch.empty(rows, dtype=torch.bool, device=scores.device)
        selected = torch.empty((rows, select_k), dtype=torch.int32, device=scores.device)
        # Smaller CTAs can keep more context rows in flight. At decode sizes
        # use more warps per row to minimize latency.
        large_prefill = request_ids is not None and rows > 256
        _kpool_select_kernel[(rows,)](
            scores,
            kv_lens,
            block_tables,
            request_ids,
            selected,
            packed,
            lengths,
            nonempty,
            scores.stride(0),
            block_tables.stride(0),
            tokens_per_block,
            base_row,
            rows_per_slot,
            SELECT_K=select_k,
            KPOOL=kpool,
            KPOOL_P2=triton.next_power_of_2(kpool),
            OUT_W=width,
            PAD_BLOCK=512,
            WIDTH=2048 if large_prefill else 4096,
            WIDE=not large_prefill,
            num_warps=4 if large_prefill else 16,
        )
        return packed, lengths, nonempty

    def reference(
        self,
        scores: torch.Tensor,
        kv_lens: torch.Tensor,
        block_tables: torch.Tensor,
        tokens_per_block: int,
        *,
        select_k: int,
        kpool: int,
        base_row: int,
        rows_per_slot: int,
        out_width: int,
        request_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_cand = (kv_lens.long() // kpool).clamp(max=scores.shape[1])
        top = indexer_topk.reference(
            scores,
            num_cand.int(),
            torch.empty((scores.shape[0], select_k), device=scores.device, dtype=torch.int32),
            select_k=select_k,
        )
        expanded = kpool_expand.reference(
            top,
            kv_lens,
            block_tables,
            tokens_per_block,
            base_row=base_row,
            rows_per_slot=rows_per_slot,
            kpool=kpool,
            out_width=out_width,
            request_ids=request_ids,
        )
        return compact_sparse_rows.reference(expanded)

    def is_valid(
        self,
        scores: torch.Tensor,
        kv_lens: torch.Tensor,
        block_tables: torch.Tensor,
        tokens_per_block: int,
        *,
        select_k: int,
        kpool: int,
        base_row: int,
        rows_per_slot: int,
        out_width: int,
        request_ids: torch.Tensor | None = None,
    ) -> None:
        assert scores.dtype == torch.float32 and scores.stride(1) == 1
        assert kv_lens.shape == (scores.shape[0],) and kv_lens.is_contiguous()
        if request_ids is None:
            assert block_tables.shape[0] == scores.shape[0]
        else:
            assert request_ids.shape == kv_lens.shape and request_ids.is_contiguous()
            assert request_ids.dtype in (torch.int32, torch.int64)
            assert torch.all((request_ids >= 0) & (request_ids < block_tables.shape[0]))
        assert torch.all(kv_lens // kpool <= scores.shape[1])
        assert select_k & (select_k - 1) == 0, f"select_k {select_k} must be a power of two"
        assert out_width >= select_k * kpool + kpool - 1


kpool_select = KpoolSelect()
