# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash 2 drafter's full-vocabulary top-16 of its transformed logits (gen lever ``drafter_topk_v2``, on top of
``drafter_logit_fold``): bitwise ``vocab_topk_fold`` (``ops/spec/vocab_topk``) = bitwise ``torch.topk(t(logits), 16,
dim=-1)``, with a new first launch; the second launch is ``vocab_topk``'s ``_vocab_topk_merge_kernel``, unchanged (it
takes the chunk count at run time over the same ``[rows, chunks, 16]`` uint64 scratch layout).

The fold's first launch (224 rows): 233.0 us, instruction-bound (ncu: IPC 1.89, issue
46 %, L1 hit 93 %, DRAM 5 %, 92 registers -> 2 CTAs / SM, 25 % occupancy; ~100 thread instructions per logit: uint64
keys and 32 sequential block-wide max reductions per 8,192 columns). The table gathers are not the cost (FP32 input,
no gather: 241.8).

This first launch ranks by the RAW 16-bit radix key of the BF16 logit, two logits per int32 word (``_pair_keys``:
sign-flipped bits by one XOR per word; arithmetic only), and touches the table only for a few candidates per program:

* A program takes ``64 x wpp`` consecutive words (2 columns each) of a row (``split_layout``: 4 balanced splits of
  51,200 columns at vocab 202,048; parts of 800 columns). ``T`` = the 16th largest of the 64 part maxima of the raw
  key: at least 16 elements of the split have a raw key ``>= T``. Raw keys order non-NaN logits as the correct key
  ``R`` (torch's radix key, every NaN 0xFFFF) does; a NaN's raw key is <= its correct key, so ``T`` is a lower bound
  of the split's 16th largest ``R`` in every case.
* ``t`` (the drafter's elementwise transform, its FP32 values = ``table``) never decreases in ``R`` and its tie groups
  (equal FP32 radix keys of ``t``) are intervals of ``R``; ``lo[R]`` is the first ``R`` of ``R``'s group. Both are
  checked EXHAUSTIVELY over the 65,536 keys when the table is built (``tie_lo``; a transform that fails is declined).
* Candidates = the split's elements with raw key ``>= lo[T]``, plus every NaN (raw key below -inf's 0x007F or above
  +inf's 0xFF80). Any other element ``y`` is a number with ``R(y) < lo[T]``, so ``t(y) < t(T)`` strictly (a lower
  group) and it is beaten by the >= 16 elements at or above ``T``: it is not among the split's 16 largest under the
  served order ``O = (radix32(t(x)) desc, column asc)``. The candidates contain the split's top 16 under ``O``.
* The candidates (per-lane buffers of ``LANE_Q`` = 4 -- a lane is one thread's (part, word column) across iterations,
  so no atomics -- compacted by one prefix sum; at most ``CAP`` = 64) get the served 64-bit key
  ``(radix32(table[bits]) << 32) | ~column`` and the 16 largest go to ``scratch`` (the fold's first launch's output
  format: the chunk's top 16 under ``O``; keys are unique, so the slot order does not matter). More than ``CAP``
  candidates or more than ``LANE_Q`` in one lane (a wide tie group, e.g. many logits at +softcap, or an adversarial
  row): an exact in-program fallback takes the 16 largest served keys of the whole split, one reduction pass each.
* The union over splits contains the row's top 16 under ``O`` (restricting a total order to a subset cannot raise an
  element's rank), and the served merge kernel selects, arranges and sorts exactly as before (its docstring:
  selection, gather order, PyTorch's 32-slot bitonic network). Hence the outputs are the served op's, bit for bit.

GB300 (224 rows x 202,048): 80.4 us (first launch 75.5 + merge 4.9) vs the fold's 240.7, bitwise
on every cell (values and indices, tie order); at 7 rows (one request) it is slower (24.2 vs 19.9 us: 28 programs), so
the lever runs it from ``MIN_ROWS`` rows and the fold below.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .vocab_topk import TABLE_ENTRIES, TOP_K, _radix_keys, _vocab_topk_merge_kernel, vocab_topk_fold

#: The lever's row floor (3 requests x 7 drafts): below it the fold's two launches are faster (a lab run: crossover
#: between 7 and 42 rows). A performance floor only -- the op is exact at any row count.
MIN_ROWS = 21

PARTS = 64
TW = 16  # words (2 BF16 each) per part and loop iteration: a [PARTS, TW] tile = one 16-byte load per thread at 8 warps
TARGET_SPLIT = 65536  # columns per program, before balancing (202,048 -> 4 splits of 51,200)
CAP = 64
LANE_Q = 4  # candidates kept per lane before the fallback
KEYS16 = 1 << 16
XOR_POS = tl.constexpr(
    -2147450880
)  # 0x80008000 as int32: the radix flip of two non-negative BF16 halves


@triton.jit
def _served_key(xrow, col, mask, table_ptr):
    """The served first launch's 64-bit key of the columns ``col`` (0 where masked)."""
    bits = tl.load(xrow + col, mask=mask, other=0)
    v = tl.load(table_ptr + (bits.to(tl.int32) & 0xFFFF), mask=mask, other=0.0)
    key = _radix_keys(v, col)
    return tl.where(mask, key, tl.zeros_like(key))


@triton.jit
def _pair_keys(w):
    """Raw 16-bit radix keys of the two BF16 halves of int32 words (low half = even column): sign-flipped bits, NO NaN
    fix (a negative NaN keys below -inf's 0x007F, a positive one above +inf's 0xFF80)."""
    kp = w ^ (XOR_POS | (((w >> 15) & 0x00010001) * 0x7FFF))
    return kp & 0xFFFF, (kp >> 16) & 0xFFFF


@triton.jit
def _is_cand(k, lo_rot):
    """A candidate raw key: at or above ``lo``, or a NaN (raw key below -inf's 0x007F or above +inf's 0xFF80), as ONE
    compare: rotated by -0x007F (mod 2^16) numbers keep their order and land in [0, 0xFF01], negative NaNs in
    [0xFF81, 0xFFFF], positive NaNs in [0xFF02, 0xFF80]; ``lo_rot = min(lo, 0xFF81) - 0x007F`` (<= 0xFF02;
    negative keeps everything). Equal to ``k >= lo or NaN`` for every key (no number keys at or above 0xFF81)."""
    return ((k + 0xFF81) & 0xFFFF) >= lo_rot


@triton.jit
def _topk_v2_chunk_kernel(
    x16_ptr,
    x32_ptr,
    scratch_ptr,
    cand_ptr,
    lane_ptr,
    table_ptr,
    lo_ptr,
    vocab,
    row_stride,
    splits,
    wpp,
    K: tl.constexpr,
    PARTS: tl.constexpr,
    TW: tl.constexpr,
    CAP: tl.constexpr,
    Q: tl.constexpr,
):
    """One program = ``PARTS x wpp`` words (``wpp`` a multiple of ``TW``) of one row."""
    row = tl.program_id(0)
    sp = tl.program_id(1)
    base_w = sp * (PARTS * wpp)
    x16row = x16_ptr + row.to(tl.int64) * row_stride
    x32row = x32_ptr + row.to(tl.int64) * (row_stride // 2)
    gw0 = base_w + tl.arange(0, PARTS)[:, None] * wpp + tl.arange(0, TW)[None, :]
    full = 2 * (base_w + PARTS * wpp) <= vocab

    # 1. part maxima of the raw keys (a NaN's raw key is <= its correct key 0xFFFF: T stays a lower bound of the
    #    split's 16th largest correct key); running elementwise max, reduced across threads once
    acc = tl.zeros((PARTS, TW), dtype=tl.int32)
    if full:
        for it in range(0, wpp, TW):
            it = tl.multiple_of(it, TW)
            klo, khi = _pair_keys(tl.load(x32row + gw0 + it))
            acc = tl.maximum(acc, tl.maximum(klo, khi))
    else:
        for it in range(0, wpp, TW):
            gw = gw0 + tl.multiple_of(it, TW)
            klo, khi = _pair_keys(tl.load(x32row + gw, mask=2 * gw < vocab, other=0))
            klo = tl.where(2 * gw < vocab, klo, 0)
            khi = tl.where(2 * gw + 1 < vocab, khi, 0)
            acc = tl.maximum(acc, tl.maximum(klo, khi))
    srt = tl.sort(tl.max(acc, axis=1), descending=True)
    i = tl.arange(0, PARTS)
    thr = tl.sum(tl.where(i == K - 1, srt, 0), axis=0)
    lo_rot = tl.minimum(tl.load(lo_ptr + thr), 0xFF81) - 0x007F

    # 2. candidates into per-lane buffers: lane (part, word column) of the [PARTS, TW] tile is held by one thread in
    #    every iteration, so its running count is thread-local (no atomics); at most Q per lane, else the fallback
    lane = tl.arange(0, PARTS)[:, None] * TW + tl.arange(0, TW)[None, :]
    lbuf = lane_ptr + (row.to(tl.int64) * splits + sp) * (PARTS * TW * Q) + lane * Q
    run = tl.zeros((PARTS, TW), dtype=tl.int32)
    if full:
        for it in range(0, wpp, TW):
            gw = gw0 + tl.multiple_of(it, TW)
            klo, khi = _pair_keys(tl.load(x32row + gw))
            clo = _is_cand(klo, lo_rot)
            chi = _is_cand(khi, lo_rot)
            tl.store(lbuf + run, 2 * gw, mask=clo & (run < Q))
            run += clo.to(tl.int32)
            tl.store(lbuf + run, 2 * gw + 1, mask=chi & (run < Q))
            run += chi.to(tl.int32)
    else:
        for it in range(0, wpp, TW):
            gw = gw0 + tl.multiple_of(it, TW)
            klo, khi = _pair_keys(tl.load(x32row + gw, mask=2 * gw < vocab, other=0))
            clo = (2 * gw < vocab) & _is_cand(klo, lo_rot)
            chi = (2 * gw + 1 < vocab) & _is_cand(khi, lo_rot)
            tl.store(lbuf + run, 2 * gw, mask=clo & (run < Q))
            run += clo.to(tl.int32)
            tl.store(lbuf + run, 2 * gw + 1, mask=chi & (run < Q))
            run += chi.to(tl.int32)
    n = tl.sum(tl.sum(run, axis=1), axis=0)
    deepest = tl.max(tl.max(run, axis=1), axis=0)
    cbase = cand_ptr + (row.to(tl.int64) * splits + sp) * CAP

    out = scratch_ptr + (row.to(tl.int64) * splits + sp) * K
    kk = tl.arange(0, K)
    if (n <= CAP) & (deepest <= Q):
        # compact the lane buffers into cand by one prefix sum (the barrier makes every lane's stores visible whatever
        # thread reads them back)
        tl.debug_barrier()
        flat = tl.reshape(run, [PARTS * TW])
        excl = tl.reshape(tl.cumsum(flat, axis=0) - flat, [PARTS, TW])
        for q in tl.static_range(Q):
            v = tl.load(lbuf + q, mask=q < run, other=0)
            tl.store(cbase + excl + q, v, mask=q < run)
        tl.debug_barrier()  # cand written by other threads of the program
        mm = tl.arange(0, CAP)
        ccol = tl.load(cbase + mm, mask=mm < n, other=0)
        keys = _served_key(x16row, ccol, mm < n, table_ptr)
        top = tl.sort(keys, descending=True)
        tl.store(out + kk, tl.sum(tl.where(mm[None, :] == kk[:, None], top[None, :], 0), axis=1))
    else:
        # exact fallback (rare: a wide tie group or an adversarial row): the K largest served keys of the split, one
        # pass each (keys are unique)
        prev = tl.max(tl.zeros((2,), dtype=tl.uint64) - 1, axis=0)  # all ones (above every key)
        c0 = 2 * gw0
        for t in range(K):
            best = tl.zeros((PARTS, TW), dtype=tl.uint64)
            for it in range(0, wpp, TW):
                for h in tl.static_range(2):
                    col = c0 + 2 * it + h
                    key = _served_key(x16row, col, col < vocab, table_ptr)
                    best = tl.maximum(best, tl.where(key < prev, key, tl.zeros_like(key)))
            top1 = tl.max(tl.max(best, axis=1), axis=0)
            tl.store(out + t, top1)
            prev = top1


def split_layout(vocab: int) -> Tuple[int, int]:
    """``(splits, wpp)``: ``splits`` programs per row of ``PARTS x wpp`` words each (``wpp`` a multiple of ``TW``),
    balanced so that the last split also has at least ``K`` non-empty parts whenever the row has that many words."""
    words = (vocab + 1) // 2
    splits = max(1, -(-vocab // TARGET_SPLIT))
    while True:
        wpp = TW * -(-words // (splits * PARTS * TW))
        last = words - (splits - 1) * PARTS * wpp
        if splits == 1 or last > (TOP_K - 1) * wpp:
            return splits, wpp
        splits -= 1


def tie_lo(table: torch.Tensor) -> torch.Tensor:
    """``lo [65536] int32``: for every 16-bit radix key ``R`` of a BF16 pattern, the first key of its tie group under
    the transform (equal FP32 radix keys of ``table``). Checks EXHAUSTIVELY that ``t`` never decreases in ``R`` over the
    keys that occur (non-NaN patterns and 0xFFFF); raises ``ValueError`` otherwise (the lever then declines).
    Keys that never occur (NaN patterns other than 0xFFFF) get ``lo = R``."""
    if table.dtype != torch.float32 or table.shape != (KEYS16,):
        raise ValueError(
            f"tie_lo takes the FP32 [{KEYS16}] transform table, got {table.dtype} {tuple(table.shape)}"
        )
    t = table.detach().to("cpu")
    bits = torch.arange(KEYS16, dtype=torch.int64)
    nan_bits = ((bits & 0x7F80) == 0x7F80) & ((bits & 0x7F) != 0)
    key = torch.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
    key = torch.where(nan_bits, torch.full_like(key, 0xFFFF), key)
    # FP32 radix of t (PyTorch TopKTypeConfig<float>: sign-flipped bits, every NaN the largest)
    u = t.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    r32 = torch.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u ^ 0x80000000)
    r32 = torch.where(torch.isnan(t), torch.full_like(r32, 0xFFFFFFFF), r32)
    if bool(torch.isnan(t[nan_bits]).logical_not().any()):
        raise ValueError("tie_lo: the transform maps a NaN logit to a number")
    occurs = ~nan_bits
    occ_keys = key[occurs]
    occ_r32 = r32[occurs]
    order = torch.argsort(occ_keys)
    k_sorted, v_sorted = occ_keys[order], occ_r32[order]
    # 0xFFFF (NaN) is the largest key; its r32 is the largest
    k_sorted = torch.cat([k_sorted, torch.tensor([0xFFFF])])
    v_sorted = torch.cat([v_sorted, torch.tensor([0xFFFFFFFF])])
    if bool((k_sorted[1:] <= k_sorted[:-1]).any()):
        raise ValueError("tie_lo: radix keys of the non-NaN patterns are not distinct")
    if bool((v_sorted[1:] < v_sorted[:-1]).any()):
        bad = int(torch.nonzero(v_sorted[1:] < v_sorted[:-1])[0])
        raise ValueError(
            f"tie_lo: the transform decreases between keys {int(k_sorted[bad])} and {int(k_sorted[bad + 1])}"
        )
    lo = torch.arange(KEYS16, dtype=torch.int64)
    start = k_sorted.clone()
    new_group = torch.ones_like(v_sorted, dtype=torch.bool)
    new_group[1:] = v_sorted[1:] != v_sorted[:-1]
    idx = torch.cumsum(new_group.to(torch.int64), 0) - 1
    firsts = k_sorted[new_group]
    start = firsts[idx]
    lo[k_sorted] = start
    lo[0] = 0  # a split whose threshold is the empty key 0 keeps every valid column
    return lo.to(torch.int32).to(table.device).contiguous()


def _launch(
    logits: torch.Tensor, k: int, table: torch.Tensor, lo: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    vocab = logits.shape[-1]
    x = logits.reshape(-1, vocab).view(torch.int16)
    if vocab % 2 or x.stride(0) % 2 or x.data_ptr() % 4:
        raise ValueError(
            "vocab_topk_fold_v2 reads BF16 pairs: even vocab and row stride, 4-byte aligned logits"
        )
    x32 = x.view(torch.int32)
    rows = x.shape[0]
    values = torch.empty((rows, k), dtype=torch.float32, device=logits.device)
    indices = torch.empty((rows, k), dtype=torch.int64, device=logits.device)
    if rows:
        splits, wpp = split_layout(vocab)
        scratch = torch.empty((rows, splits, k), dtype=torch.uint64, device=logits.device)
        cand = torch.empty((rows, splits, CAP), dtype=torch.int32, device=logits.device)
        lanes = torch.empty(
            (rows, splits, PARTS * TW * LANE_Q), dtype=torch.int32, device=logits.device
        )
        _topk_v2_chunk_kernel[(rows, splits)](
            x,
            x32,
            scratch,
            cand,
            lanes,
            table,
            lo,
            vocab,
            x.stride(0),
            splits,
            wpp,
            K=k,
            PARTS=PARTS,
            TW=TW,
            CAP=CAP,
            Q=LANE_Q,
            num_warps=8,
        )
        _vocab_topk_merge_kernel[(rows,)](
            x,
            scratch,
            values,
            indices,
            x.stride(0),
            splits,
            table,
            K=k,
            BLOCK=triton.next_power_of_2(splits * k),
            TABLE=True,
            num_warps=1,
        )
    shape = (*logits.shape[:-1], k)
    return values.view(shape), indices.view(shape)


class VocabTopKFoldV2(OpWrapper):
    """``torch.topk(table[bits(logits)], k, dim=-1)`` (largest, sorted) for BF16 ``logits [..., V]`` (``V`` even, unit
    last stride), ``table`` [65536] FP32 (``vocab_topk.transform_table`` of the drafter's transform),
    ``lo = tie_lo(table)``, ``k == TOP_K``: ``(values [..., k] FP32, indices [..., k] int64)``, fresh tensors -- the
    fold's contract and bits.

    Fusion boundary: the drafter's LM head produces ``logits`` (BF16); the candidate selector consumes the result.
    """

    #: Certified on GB300 (sm_103: a lab run and this entry's test). sm_107 (VR) compiles but is not certified yet.
    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a CUDA-graph batch of 32 requests, the drafter's transform (x multiplier, tanh softcap 20)",
            spec=dict(rows=224),
        ),
        Cell(why="a verify step of 26 requests", spec=dict(rows=182)),
        Cell(why="the lever's row floor: 3 requests", spec=dict(rows=MIN_ROWS)),
        Cell(
            why="one request (below the lever's floor; the op is exact at any row count)",
            spec=dict(rows=7),
        ),
        Cell(
            why="saturated rows: wide tie groups at +-softcap (the exact in-program fallback)",
            spec=dict(rows=42, saturated=True),
        ),
        Cell(
            why="NaN payloads of both signs, infinities and signed zeros",
            spec=dict(rows=42, special=True),
        ),
        Cell(
            why="all-equal rows: every column ties (the fallback)",
            spec=dict(rows=21, all_equal=True),
        ),
        Cell(
            why="40 ties at the 16th value spread over the splits",
            spec=dict(rows=21, wide_ties=True),
        ),
        Cell(
            why="fewer than 16 parts of every split hold a finite value (T = -inf: the fallback)",
            spec=dict(rows=21, few_finite=True),
        ),
        Cell(
            why="only the last, shorter split (48,448 columns) starved",
            spec=dict(rows=21, last_split_few_finite=True),
        ),
        Cell(why="a small even vocabulary: one split", spec=dict(rows=21, vocab=300)),
        Cell(
            why="every BF16 bit pattern once (4096 rows of 16 columns)",
            spec=dict(rows=4096, vocab=16, exhaustive=True),
        ),
        Cell(
            why="the identity transform (a drafter without one)",
            spec=dict(rows=42, transform="identity"),
        ),
    )

    note = """
    Bitwise ``vocab_topk_fold`` = ``torch.topk(table[bits(x)], 16, dim=-1)`` (its test: every cell, values and indices,
    eager and CUDA graph; ``tie_lo`` against a brute-force definition; the one-compare candidate rule over every key
    and group start). Called by the dep8 gen lever ``drafter_topk_v2`` inside ``drafter_logit_fold``'s fold from
    ``MIN_ROWS`` rows. Scratch per call: rows x splits x (16 uint64 + 64 int32 + 4,096 int32 lane slots). No PDL.
    """

    def __call__(self, logits: torch.Tensor, k: int, table: torch.Tensor, lo: torch.Tensor):
        return _launch(logits, k, table, lo)

    def reference(self, logits: torch.Tensor, k: int, table: torch.Tensor, lo: torch.Tensor):
        """``lo`` is not needed here (it only narrows the kernel's candidates)."""
        return torch.topk(table[logits.view(torch.int16).to(torch.int64) & 0xFFFF], k, dim=-1)

    def is_valid(self, logits: torch.Tensor, k: int, table: torch.Tensor, lo: torch.Tensor) -> None:
        vocab_topk_fold.is_valid(logits, k, table)
        if lo.dtype != torch.int32 or lo.shape != (TABLE_ENTRIES,) or lo.device != logits.device:
            raise ValueError(
                "vocab_topk_fold_v2 takes lo = tie_lo(table): int32 [65536] on the logits' device"
            )


vocab_topk_fold_v2 = VocabTopKFoldV2()
