# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The all-gathers and reduce-scatter of the sequence-parallel prefill target over NVLink peer stores (Triton).

A step of ``T`` rows is split over the 4 ranks of the TP group in blocks of ``rows = ceil(T / 4)``: rank ``r`` owns
rows ``[r * rows, (r + 1) * rows)``, the last blocks short or empty when ``T`` is not a multiple of 4. The kernels
push: a rank stores what a peer needs straight into the peer's receive region through the peer's CUDA IPC mapping
of one workspace (16-byte stores), then publishes its share with a flag; each CTA of the receiving rank waits for
the flags of its share and finishes it locally.

* all-gather: rank ``s`` stores its block into slot ``s`` of every peer's region and into its own result; each CTA
  copies the peers' published shares from its region into the result. A copy: bitwise the NCCL all-gather.
* reduce-scatter: rank ``s`` stores its partial rows of rank ``d``'s block into slot ``s`` of ``d``'s region; ``d``
  sums the four partials of each element in the order of the NCCL ring reduce-scatter on four ranks, ``d + 1``,
  ``d + 2``, ``d + 3``, then ``d`` itself, with a BF16 rounding after every add, so the result is bitwise the NCCL
  ring reduce-scatter (ring ``0 1 2 3``).
* FFN-input gather: the all-gather of a rank's FP8 rows, their K-block-major 1 x 128 scales and its router logits,
  each pushed from where the quantizer and the router wrote it and copied out into the layout the GEMMs read.
* vocabulary gather: the all-gather of every rank's vocabulary shard of the same rows (the LM head's logits), copied
  out side by side in rank order, ``[rows, 4 * shard]``, BF16 or widened to FP32 on the way. A copy: bitwise the
  NCCL all-gather followed by the rank-major interleave (and ``.float()``).

Flags and epochs: CTA ``c`` of rank ``s`` publishes by storing the call's epoch + 1 into flag ``[s][c]`` of each
peer after a system-scope fence; CTA ``c`` of the peer waits until its flags ``[q][c]`` reach that value. The epoch
is a word of device memory every call reads: the call uses region ``epoch % 2`` and the last CTA to finish advances
the epoch. A CUDA graph therefore replays these calls correctly, and captured and eager calls interleave freely, as
long as every rank makes the same calls in the same order on one stream (every choice here depends on shapes only).

Ordering: the kernels launch without programmatic dependent launch, so a call starts after all earlier work on the
stream. Rank ``q`` writes the region of this rank's call ``e`` again only in call ``e + 2``, which it starts after
its call ``e + 1`` completed; that needed this rank's call ``e + 1`` pushes, which start after this rank's call
``e`` (and everything queued before call ``e + 1``) completed.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
from tensorrt_llm.mapping import Mapping

#: Ranks of the group; the kernels are written for 4.
WORLD = 4
_WORLD = tl.constexpr(WORLD)
#: Flag words per source rank: one per CTA of a call.
MAX_GRID = 256
_MAX_GRID = tl.constexpr(MAX_GRID)
#: Words before the first region: the ``[WORLD][MAX_GRID]`` flags, padded to 64 KiB.
DATA_OFFSET = 16384
_DATA_OFFSET = tl.constexpr(DATA_OFFSET)
#: Widest row the workspace holds by default: GLM-5.3-Flash's BF16 hidden row.
DEFAULT_MAX_ROW_BYTES = 4096 * 2

#: 16-byte vectors a CTA moves per loop iteration, and its warps.
VECTORS = 2048
WARPS = 16
#: CTAs of a call whose block is larger than ``SMALL_BLOCK_BYTES``: ``GRID``, or ``ODD3_GRID`` when the block's rows
#: are 3 times a power of two, so that every CTA's share is a power of two of bytes. Measured on GB300 at the
#: GLM-5.3-Flash capture buckets: 96 CTAs are 4% faster than 128 at 3072 tokens, 16% at 6144 and 11% at 12288;
#: ``SMALL_GRID`` CTAs are as fast as 128 at 2 MiB blocks and up to 8% faster below.
GRID = 128
ODD3_GRID = 96
SMALL_GRID = 64
SMALL_BLOCK_BYTES = 2 << 20


def _grid(rows: int, block_bytes: int) -> int:
    """CTAs of a call: a function of the block's shape only, the same on every rank."""
    if block_bytes <= SMALL_BLOCK_BYTES:
        return SMALL_GRID
    return ODD3_GRID if rows // (rows & -rows) == 3 else GRID


#: The vocabulary gather's 16-byte vectors per CTA loop iteration and warps, and the bytes of a block per CTA: the
#: decode steps' blocks are 77 KB per row of BF16 logits, so a few CTAs carry one row and the flags they exchange
#: stay few.
VOCAB_VECTORS = 512
VOCAB_WARPS = 8
VOCAB_CTA_BYTES = 16 << 10
VOCAB_MIN_GRID = 8


def _vocab_grid(block_bytes: int) -> int:
    """CTAs of a vocabulary gather: a function of the block's bytes only, the same on every rank."""
    return max(VOCAB_MIN_GRID, min(GRID, block_bytes // VOCAB_CTA_BYTES))


# --------------------------------------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------------------------------------


@triton.jit
def _share(pid, n, grid):
    """``[lo, hi)``: program ``pid``'s share of ``n`` words, whole 16-byte vectors."""
    lo = (pid * (n // 4) // grid) * 4
    hi = ((pid + 1) * (n // 4) // grid) * 4
    return tl.multiple_of(lo, 4), tl.multiple_of(hi, 4)


@triton.jit
def _valid_end(hi, num_rows, owner, rows, row_words):
    """``min(hi, words of rank owner's block that hold rows of the step)``: the last blocks can be short or empty."""
    valid = tl.minimum(tl.maximum(num_rows - owner * rows, 0), rows) * row_words
    return tl.multiple_of(tl.minimum(hi, valid), 4)


@triton.jit
def _copy(src, dst, lo, hi, VB: tl.constexpr, PEER_WRITTEN: tl.constexpr):
    """``dst[lo:hi] = src[lo:hi]`` in 16-byte vectors; data peers wrote is read past L1."""
    i = tl.arange(0, VB)[:, None] * 4 + tl.arange(0, 4)[None, :]
    for off in range(lo, hi, VB * 4):
        o = off + i
        m = o < hi
        if PEER_WRITTEN:
            v = tl.load(src + o, mask=m, cache_modifier=".cg")
        else:
            v = tl.load(src + o, mask=m)
        tl.store(dst + o, v, mask=m)


@triton.jit
def _push_all(src, local, d1, d2, d3, lo, hi, VB: tl.constexpr):
    """``local[lo:hi]``, ``d1[lo:hi]``, ``d2[lo:hi]`` and ``d3[lo:hi]`` = ``src[lo:hi]``."""
    i = tl.arange(0, VB)[:, None] * 4 + tl.arange(0, 4)[None, :]
    for off in range(lo, hi, VB * 4):
        o = off + i
        m = o < hi
        v = tl.load(src + o, mask=m)
        tl.store(local + o, v, mask=m)
        tl.store(d1 + o, v, mask=m)
        tl.store(d2 + o, v, mask=m)
        tl.store(d3 + o, v, mask=m)


@triton.jit
def _push_each(s1, s2, s3, d1, d2, d3, lo, hi, h1, h2, h3, VB: tl.constexpr):
    """``d_k[lo:min(hi, h_k)] = s_k[...]`` for the three (source, destination) pairs, interleaved."""
    i = tl.arange(0, VB)[:, None] * 4 + tl.arange(0, 4)[None, :]
    for off in range(lo, hi, VB * 4):
        o = off + i
        m1 = o < h1
        m2 = o < h2
        m3 = o < h3
        v1 = tl.load(s1 + o, mask=m1)
        v2 = tl.load(s2 + o, mask=m2)
        v3 = tl.load(s3 + o, mask=m3)
        tl.store(d1 + o, v1, mask=m1)
        tl.store(d2 + o, v2, mask=m2)
        tl.store(d3 + o, v3, mask=m3)


@triton.jit
def _publish(f1, f2, f3, value, NT: tl.constexpr):
    """After a CTA barrier: one thread fences at system scope, then stores ``value`` into the peer flags ``f1``,
    ``f2`` and ``f3`` (relaxed system-scope stores, no response awaited). ``NT`` is the CTA's thread count."""
    lane = tl.arange(0, NT)
    z = lane * 0
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.eq.s32 p, $1, 0; @p fence.acq_rel.sys; "
        "@p st.relaxed.sys.global.b32 [$2], $5; @p st.relaxed.sys.global.b32 [$3], $5; "
        "@p st.relaxed.sys.global.b32 [$4], $5; mov.b32 $0, 0; }",
        "=r,r,l,l,l,r",
        [lane, f1 + z, f2 + z, f3 + z, z + value],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_peers(base, rank, pid, target):
    """Until flag ``[q][pid]`` of each peer ``q`` reaches ``target`` (system-scope acquire, wrap-safe)."""
    k = tl.arange(0, 4)
    m = k < 3
    flags = base + ((rank + 1 + k) % _WORLD) * _MAX_GRID + pid
    got = tl.atomic_add(flags, 0, mask=m, sem="acquire", scope="sys")
    pending = tl.max(tl.where(m & (got - target < 0), 1, 0), axis=0)
    while pending > 0:
        got = tl.atomic_add(flags, 0, mask=m, sem="acquire", scope="sys")
        pending = tl.max(tl.where(m & (got - target < 0), 1, 0), axis=0)


@triton.jit
def _finish(ctrl, epoch, grid):
    """Count the CTA; the last one advances the epoch for the next call."""
    tl.debug_barrier()
    arrived = tl.atomic_add(ctrl + 1, 1, sem="acq_rel", scope="gpu")
    if arrived == grid - 1:
        tl.store(ctrl + 1, 0)
        tl.store(ctrl, epoch + 1)


@triton.jit
def _bf16_pair(word):
    """The two BF16 of a 32-bit word as FP32 (exact)."""
    return (word << 16).to(tl.float32, bitcast=True), (word & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _add_rounded(lo, hi, word):
    """``(lo, hi) + word``'s BF16 pair, each sum rounded to BF16 (nearest even), as FP32."""
    w_lo, w_hi = _bf16_pair(word)
    return (lo + w_lo).to(tl.bfloat16).to(tl.float32), (hi + w_hi).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _pack_pair(lo, hi):
    """Two BF16-valued FP32 as one word, ``lo`` in the low half."""
    w_lo = lo.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 65535
    w_hi = hi.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
    return w_lo | (w_hi << 16)


@triton.jit(do_not_specialize=["rows", "num_rows"])
def _allgather_kernel(
    src,  # int32 words of this rank's block, [rows, row_words]
    out,  # int32 words of the result, [num_rows, row_words]
    base,  # this rank's workspace (int32 words)
    p1,  # the workspace of rank + 1 (mod 4)
    p2,  # rank + 2
    p3,  # rank + 3
    ctrl,  # this rank's epoch and arrival count
    rank,
    rows,
    num_rows,
    row_words,
    region_words,
    VB: tl.constexpr,
    NT: tl.constexpr,
):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    epoch = tl.load(ctrl, volatile=True)
    region = _DATA_OFFSET + (epoch & 1) * region_words
    target = epoch + 1
    n = rows * row_words
    lo, hi = _share(pid, n, grid)
    own = _valid_end(hi, num_rows, rank, rows, row_words)
    slot = region + rank * n
    _push_all(src, out + rank * n, p1 + slot, p2 + slot, p3 + slot, lo, own, VB)
    tl.debug_barrier()
    flag = rank * _MAX_GRID + pid
    _publish(p1 + flag, p2 + flag, p3 + flag, target, NT)
    _wait_peers(base, rank, pid, target)
    for k in tl.static_range(1, 4):
        s = (rank + k) % _WORLD
        valid = _valid_end(hi, num_rows, s, rows, row_words)
        _copy(base + region + s * n, out + s * n, lo, valid, VB, True)
    _finish(ctrl, epoch, grid)


@triton.jit(do_not_specialize=["rows", "num_rows"])
def _reducescatter_kernel(
    inp,  # int32 words (BF16 pairs) of this rank's partial, [num_rows, row_words]
    out,  # int32 words of this rank's block of the sum, [rows, row_words]
    base,
    p1,
    p2,
    p3,
    ctrl,
    rank,
    rows,
    num_rows,
    row_words,
    region_words,
    VB: tl.constexpr,
    NT: tl.constexpr,
):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    epoch = tl.load(ctrl, volatile=True)
    region = _DATA_OFFSET + (epoch & 1) * region_words
    target = epoch + 1
    n = rows * row_words
    lo, hi = _share(pid, n, grid)
    d1 = (rank + 1) % _WORLD
    d2 = (rank + 2) % _WORLD
    d3 = (rank + 3) % _WORLD
    slot = region + rank * n
    _push_each(
        inp + d1 * n,
        inp + d2 * n,
        inp + d3 * n,
        p1 + slot,
        p2 + slot,
        p3 + slot,
        lo,
        hi,
        _valid_end(hi, num_rows, d1, rows, row_words),
        _valid_end(hi, num_rows, d2, rows, row_words),
        _valid_end(hi, num_rows, d3, rows, row_words),
        VB,
    )
    tl.debug_barrier()
    flag = rank * _MAX_GRID + pid
    _publish(p1 + flag, p2 + flag, p3 + flag, target, NT)
    _wait_peers(base, rank, pid, target)
    # The ring's order for this rank's block: d1 + d2, + d3, + this rank, a BF16 rounding after each add. Rows past
    # the step read as zero and sum to +0, as the zero rows NCCL would have been given.
    own = _valid_end(hi, num_rows, rank, rows, row_words)
    i = tl.arange(0, VB)[:, None] * 4 + tl.arange(0, 4)[None, :]
    for off in range(lo, hi, VB * 4):
        o = off + i
        m = o < own
        w1 = tl.load(base + region + d1 * n + o, mask=m, other=0, cache_modifier=".cg")
        w2 = tl.load(base + region + d2 * n + o, mask=m, other=0, cache_modifier=".cg")
        w3 = tl.load(base + region + d3 * n + o, mask=m, other=0, cache_modifier=".cg")
        w0 = tl.load(inp + rank * n + o, mask=m, other=0)
        a_lo, a_hi = _bf16_pair(w1)
        a_lo, a_hi = _add_rounded(a_lo, a_hi, w2)
        a_lo, a_hi = _add_rounded(a_lo, a_hi, w3)
        a_lo, a_hi = _add_rounded(a_lo, a_hi, w0)
        tl.store(out + o, _pack_pair(a_lo, a_hi), mask=o < hi)
    _finish(ctrl, epoch, grid)


@triton.jit
def _moe_combine(y, dest, wts, addend, row, live, n, H: tl.constexpr, TOPK: tl.constexpr):
    """Rows ``row`` (``[R]``, those with ``live``) of the MoE combine at columns ``n``, in FP32 ``[R, len(n)]``:
    ``addend + w_0 * y[dest_0] + ...`` in slot order, each slot an FMA except slot 6 of the first column of every
    four, a product and a separate add. That is the arithmetic the separate combine kernel (``_combine_kernel`` of
    ``ops/moe/prefill_moe.py``) compiles to, so the two agree bit for bit. The kernel that calls this launches with FP
    fusion off, which keeps the one unfused product unfused."""
    m = live[:, None]
    acc = tl.load(addend + row[:, None] * H + n[None, :], mask=m, other=0.0).to(tl.float32)
    first = (n % 4 == 0)[None, :]
    for k in tl.static_range(TOPK):
        d = tl.load(dest + row * TOPK + k, mask=live, other=0).to(tl.int64)
        w = tl.load(wts + row * TOPK + k, mask=live, other=0.0)[:, None]
        v = tl.load(y + d[:, None] * H + n[None, :], mask=m, other=0.0).to(tl.float32)
        if k == 6:
            acc = tl.where(first, acc + w * v, tl.fma(w, v, acc))
        else:
            acc = tl.fma(w, v, acc)
    return acc


@triton.jit(do_not_specialize=["rows", "num_rows"])
def _combine_reducescatter_kernel(
    y,  # BF16 [*, H]: the experts' outputs of the step's (row, slot) pairs
    dest,  # Int32 [num_rows * TOPK]: each pair's row of y (-1: the zero row in front of y)
    wts,  # FP32 [num_rows * TOPK]: each pair's weight
    addend,  # BF16 [num_rows, H]
    out,  # int32 words of this rank's block of the sum, [rows, H / 2]
    base,
    p1,
    p2,
    p3,
    ctrl,
    rank,
    rows,
    num_rows,
    region_words,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    R: tl.constexpr,
    VB: tl.constexpr,
    NT: tl.constexpr,
):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    epoch = tl.load(ctrl, volatile=True)
    region = _DATA_OFFSET + (epoch & 1) * region_words
    target = epoch + 1
    row_words = H // 2
    n = rows * row_words
    # Each CTA owns the same rows of every block, so its share of the sum is the rows its peers' same-index CTAs push.
    r_lo = pid * rows // grid
    r_hi = (pid + 1) * rows // grid
    slot = region + rank * n
    cols = tl.arange(0, H)
    rr = tl.arange(0, R)
    # Push: this CTA's combined rows of each peer's block into this rank's slot of the peer's region, and of this
    # rank's own block into the same slot of its own region, which no peer writes.
    for k in tl.static_range(_WORLD):
        owner = (rank + 1 + k) % _WORLD
        if k == 0:
            dst = p1
        elif k == 1:
            dst = p2
        elif k == 2:
            dst = p3
        else:
            dst = base
        rows_dst = (dst + slot).to(tl.pointer_type(tl.bfloat16))
        for r0 in range(r_lo, r_hi, R):
            r = r0 + rr
            row = owner * rows + r
            live = (r < r_hi) & (row < num_rows)
            acc = _moe_combine(y, dest, wts, addend, row, live, cols, H, TOPK)
            tl.store(
                rows_dst + r[:, None] * H + cols[None, :], acc.to(tl.bfloat16), mask=live[:, None]
            )
    tl.debug_barrier()
    flag = rank * _MAX_GRID + pid
    _publish(p1 + flag, p2 + flag, p3 + flag, target, NT)
    _wait_peers(base, rank, pid, target)
    # The reducescatter kernel's chain for this CTA's rows of this rank's block: d1 + d2, + d3, + this rank, a BF16
    # rounding after each add. Rows past the step read as zero and sum to +0.
    d1 = (rank + 1) % _WORLD
    d2 = (rank + 2) % _WORLD
    d3 = (rank + 3) % _WORLD
    lo = r_lo * row_words
    hi = r_hi * row_words
    own = _valid_end(hi, num_rows, rank, rows, row_words)
    i = tl.arange(0, VB)[:, None] * 4 + tl.arange(0, 4)[None, :]
    for off in range(lo, hi, VB * 4):
        o = off + i
        m = o < own
        w1 = tl.load(base + region + d1 * n + o, mask=m, other=0, cache_modifier=".cg")
        w2 = tl.load(base + region + d2 * n + o, mask=m, other=0, cache_modifier=".cg")
        w3 = tl.load(base + region + d3 * n + o, mask=m, other=0, cache_modifier=".cg")
        w0 = tl.load(base + slot + o, mask=m, other=0, cache_modifier=".cg")
        a_lo, a_hi = _bf16_pair(w1)
        a_lo, a_hi = _add_rounded(a_lo, a_hi, w2)
        a_lo, a_hi = _add_rounded(a_lo, a_hi, w3)
        a_lo, a_hi = _add_rounded(a_lo, a_hi, w0)
        tl.store(out + o, _pack_pair(a_lo, a_hi), mask=o < hi)
    _finish(ctrl, epoch, grid)


@triton.jit
def _moe_combine_kernel(
    y, dest, wts, addend, out, H: tl.constexpr, TOPK: tl.constexpr, BH: tl.constexpr
):
    """``_moe_combine`` of every row into ``out``, one row and BH columns a program (FP fusion off)."""
    row = tl.program_id(0).to(tl.int64) + tl.zeros((1,), dtype=tl.int64)
    n = tl.program_id(1) * BH + tl.arange(0, BH)
    acc = _moe_combine(y, dest, wts, addend, row, row >= 0, n, H, TOPK)
    tl.store(out + row[:, None] * H + n[None, :], acc.to(tl.bfloat16))


@triton.jit
def _push_columns(src, out, d1, d2, d3, lo, hi, rows, live, num_rows, col, WB: tl.constexpr):
    """Words ``[lo, hi)`` of a ``[blocks, rows]`` K-block-major block: the columns ``< live`` to ``d1``, ``d2``,
    ``d3`` (same layout) and to columns ``col + i`` of the ``[blocks, num_rows]`` result ``out``."""
    i = tl.arange(0, WB)
    for off in range(lo, hi, WB):
        j = off + i
        r = j % rows
        m = (j < hi) & (r < live)
        v = tl.load(src + j, mask=m)
        tl.store(d1 + j, v, mask=m)
        tl.store(d2 + j, v, mask=m)
        tl.store(d3 + j, v, mask=m)
        tl.store(out + (j // rows) * num_rows + col + r, v, mask=m)


@triton.jit
def _copy_columns(src, out, lo, hi, rows, live, num_rows, col, WB: tl.constexpr):
    """``_push_columns``'s result half, from a peer-written block."""
    i = tl.arange(0, WB)
    for off in range(lo, hi, WB):
        j = off + i
        r = j % rows
        m = (j < hi) & (r < live)
        v = tl.load(src + j, mask=m, cache_modifier=".cg")
        tl.store(out + (j // rows) * num_rows + col + r, v, mask=m)


@triton.jit(do_not_specialize=["rows", "num_rows"])
def _ffn_gather_kernel(
    fp8,  # int32 words of this rank's FP8 rows, [rows, fp8_words]
    scale,  # this rank's FP32 scales, K-block-major [blocks, rows]
    logits,  # this rank's FP32 router logits, [rows, experts] (unread without HAS_LOGITS)
    fp8_out,  # [num_rows, fp8_words]
    scale_out,  # [blocks, num_rows]
    logits_out,  # [num_rows, experts]
    base,
    p1,
    p2,
    p3,
    ctrl,
    rank,
    rows,
    num_rows,
    fp8_words,
    blocks,
    experts,
    region_words,
    HAS_LOGITS: tl.constexpr,
    VB: tl.constexpr,
    NT: tl.constexpr,
):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    epoch = tl.load(ctrl, volatile=True)
    region = _DATA_OFFSET + (epoch & 1) * region_words
    target = epoch + 1
    # A rank's slot: its FP8 rows, then its scales as they are ([blocks, rows]), then its logits.
    n_fp8 = rows * fp8_words
    n_scale = blocks * rows
    n_logits = rows * experts
    slot_words = n_fp8 + n_scale + n_logits
    slot = region + rank * slot_words
    live = tl.minimum(tl.maximum(num_rows - rank * rows, 0), rows)
    lo, hi = _share(pid, n_fp8, grid)
    _push_all(
        fp8,
        fp8_out + rank * n_fp8,
        p1 + slot,
        p2 + slot,
        p3 + slot,
        lo,
        _valid_end(hi, num_rows, rank, rows, fp8_words),
        VB,
    )
    lo_s = pid * n_scale // grid
    hi_s = (pid + 1) * n_scale // grid
    _push_columns(
        scale,
        scale_out,
        p1 + slot + n_fp8,
        p2 + slot + n_fp8,
        p3 + slot + n_fp8,
        lo_s,
        hi_s,
        rows,
        live,
        num_rows,
        rank * rows,
        NT,
    )
    lo_l, hi_l = _share(pid, n_logits, grid)
    if HAS_LOGITS:
        lg = slot + n_fp8 + n_scale
        _push_all(
            logits,
            logits_out + rank * n_logits,
            p1 + lg,
            p2 + lg,
            p3 + lg,
            lo_l,
            _valid_end(hi_l, num_rows, rank, rows, experts),
            VB,
        )
    tl.debug_barrier()
    flag = rank * _MAX_GRID + pid
    _publish(p1 + flag, p2 + flag, p3 + flag, target, NT)
    _wait_peers(base, rank, pid, target)
    for k in tl.static_range(1, 4):
        s = (rank + k) % _WORLD
        src = base + region + s * slot_words
        live_s = tl.minimum(tl.maximum(num_rows - s * rows, 0), rows)
        _copy(src, fp8_out + s * n_fp8, lo, _valid_end(hi, num_rows, s, rows, fp8_words), VB, True)
        _copy_columns(src + n_fp8, scale_out, lo_s, hi_s, rows, live_s, num_rows, s * rows, NT)
        if HAS_LOGITS:
            _copy(
                src + n_fp8 + n_scale,
                logits_out + s * n_logits,
                lo_l,
                _valid_end(hi_l, num_rows, s, rows, experts),
                VB,
                True,
            )
    _finish(ctrl, epoch, grid)


@triton.jit
def _place(
    src,
    out,
    d1,
    d2,
    d3,
    lo,
    hi,
    col,
    SHARD: tl.constexpr,
    VB: tl.constexpr,
    WIDEN: tl.constexpr,
    PEER_WRITTEN: tl.constexpr,
    PUSH: tl.constexpr,
):
    """Words ``[lo, hi)`` of a ``[rows, SHARD]`` word block into columns ``[col * SHARD, (col + 1) * SHARD)`` of the
    ``[rows, WORLD * SHARD]`` result ``out``: the words themselves, or with ``WIDEN`` each word's two BF16 as two FP32
    (``out`` is then FP32). With ``PUSH`` the words also go to ``d1``, ``d2`` and ``d3`` at their block offsets.
    ``SHARD`` is a multiple of 4, so no 16-byte vector straddles two rows."""
    lane = tl.arange(0, 4)[None, :]
    for off in range(lo, hi, VB * 4):
        word0 = off + tl.arange(0, VB) * 4
        valid = word0 < hi
        o = word0[:, None] + lane
        m = valid[:, None] & (lane < 4)
        if PEER_WRITTEN:
            v = tl.load(src + o, mask=m, cache_modifier=".cg")
        else:
            v = tl.load(src + o, mask=m)
        if PUSH:
            tl.store(d1 + o, v, mask=m)
            tl.store(d2 + o, v, mask=m)
            tl.store(d3 + o, v, mask=m)
        row = word0 // SHARD
        dst0 = tl.multiple_of(word0 + row * ((_WORLD - 1) * SHARD) + col * SHARD, 4)
        if WIDEN:
            w_lo, w_hi = _bf16_pair(v)
            values = tl.reshape(tl.join(w_lo, w_hi), [VB, 8])
            eight = tl.arange(0, 8)[None, :]
            tl.store(out + (2 * dst0[:, None] + eight), values, mask=valid[:, None] & (eight < 8))
        else:
            tl.store(out + (dst0[:, None] + lane), v, mask=m)


@triton.jit(do_not_specialize=["rows"])
def _vocab_gather_kernel(
    src,  # int32 words of this rank's shard, [rows, SHARD]
    out,  # the result: [rows, WORLD * SHARD] int32 words, or with WIDEN [rows, 2 * WORLD * SHARD] FP32
    base,
    p1,
    p2,
    p3,
    ctrl,
    rank,
    rows,
    region_words,
    SHARD: tl.constexpr,
    WIDEN: tl.constexpr,
    VB: tl.constexpr,
    NT: tl.constexpr,
):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    epoch = tl.load(ctrl, volatile=True)
    region = _DATA_OFFSET + (epoch & 1) * region_words
    target = epoch + 1
    n = rows * SHARD
    lo, hi = _share(pid, n, grid)
    slot = region + rank * n
    _place(src, out, p1 + slot, p2 + slot, p3 + slot, lo, hi, rank, SHARD, VB, WIDEN, False, True)
    tl.debug_barrier()
    flag = rank * _MAX_GRID + pid
    _publish(p1 + flag, p2 + flag, p3 + flag, target, NT)
    _wait_peers(base, rank, pid, target)
    for k in tl.static_range(1, 4):
        s = (rank + k) % _WORLD
        peer = base + region + s * n
        _place(peer, out, peer, peer, peer, lo, hi, s, SHARD, VB, WIDEN, True, False)
    _finish(ctrl, epoch, grid)


# --------------------------------------------------------------------------------------------------------------------
# Workspace
# --------------------------------------------------------------------------------------------------------------------


class _Words:
    """CUDA array interface of ``nbytes`` of device memory at ``ptr`` as int32 words (no ownership)."""

    def __init__(self, ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (nbytes // 4,),
            "typestr": "<i4",
            "data": (ptr, False),
            "version": 3,
        }


class SpWorkspace:
    """One TP group's workspace of the sequence-parallel collectives: on every rank a CUDA IPC buffer of the flags
    and two receive regions of ``4 * max_rows * max_row_bytes`` bytes, mapped by the three peers, plus a local
    epoch. Sized for steps of up to ``max_tokens`` rows of up to ``max_row_bytes`` bytes (rows past either take the
    NCCL ops). Created collectively and eagerly at load, outside CUDA-graph capture: every rank of the group calls
    the constructor at the same point."""

    def __init__(
        self, mapping: Mapping, max_tokens: int, max_row_bytes: int = DEFAULT_MAX_ROW_BYTES
    ) -> None:
        from tensorrt_llm._ipc_utils import IpcMemory
        from tensorrt_llm._torch.distributed.communicator import Distributed

        if mapping.tp_size != WORLD:
            raise ValueError(
                f"the sequence-parallel kernels are written for {WORLD} ranks, not {mapping.tp_size}"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "the sequence-parallel workspace must be created outside CUDA-graph capture"
            )
        self.rank = mapping.tp_rank
        self.max_rows = -(-max_tokens // WORLD)
        self.max_row_bytes = max_row_bytes
        self.region_words = WORLD * self.max_rows * max_row_bytes // 4
        nbytes = 4 * (DATA_OFFSET + 2 * self.region_words)
        # IpcMemory zeroes the buffer before the handles are exchanged.
        self._ipc = IpcMemory(mapping, nbytes, label="sequence-parallel collectives")
        ptrs = self._ipc.peer_ptrs
        self.base = torch.as_tensor(_Words(ptrs[self.rank], nbytes))
        self.peers = tuple(
            torch.as_tensor(_Words(ptrs[(self.rank + k) % WORLD], nbytes)) for k in (1, 2, 3)
        )
        self.ctrl = torch.zeros(4, dtype=torch.int32, device=self.base.device)
        torch.cuda.synchronize()
        # No rank publishes into a peer's flags before every rank's buffer is zeroed.
        Distributed.get(mapping).tp_allgather(self.rank)

    def fits(self, rows: int, row_bytes: int) -> bool:
        """Whether blocks of ``rows`` rows of ``row_bytes`` bytes fit a region."""
        return (
            0 < rows <= self.max_rows
            and 0 < row_bytes <= self.max_row_bytes
            and row_bytes % 16 == 0
        )

    def holds(self, block_bytes: int) -> bool:
        """Whether every rank's block of ``block_bytes`` bytes, whatever its rows, fits a region."""
        return (
            0 < block_bytes
            and block_bytes % 16 == 0
            and WORLD * block_bytes <= 4 * self.region_words
        )

    def args(self) -> tuple:
        return (self.base, *self.peers, self.ctrl, self.rank)


def _row_bytes(x: torch.Tensor) -> int:
    return x[0].numel() * x.element_size() if x.shape[0] else 0


def _takes(x: torch.Tensor, rows: int, workspace: Optional[SpWorkspace]) -> bool:
    return (
        workspace is not None
        and x.is_cuda
        and x.is_contiguous()
        and x.dim() >= 1
        and x.data_ptr() % 16 == 0
        and workspace.fits(rows, _row_bytes(x))
    )


# --------------------------------------------------------------------------------------------------------------------
# Ops
# --------------------------------------------------------------------------------------------------------------------

# GLM-5.3-Flash's SP prefill at TP4 gathers BF16 hidden rows (the attention input, the final norm, the MTP layer's):
# at bucket token counts, and at eager step sizes whose last block is short or empty.
_GLM_GATHER_CELLS = (
    Cell(
        why="attention input of a 3072-token bucket: 768 BF16 rows per rank",
        spec=dict(rows=768, num_rows=3072, row_shape=(4096,), dtype=torch.bfloat16),
    ),
    Cell(
        why="eager 2367-token step: blocks of 592 rows, the last one 591",
        spec=dict(rows=592, num_rows=2367, row_shape=(4096,), dtype=torch.bfloat16),
    ),
    Cell(
        why="eager 5-token step: blocks of 2 rows, rank 3's block empty",
        spec=dict(rows=2, num_rows=5, row_shape=(4096,), dtype=torch.bfloat16),
    ),
    Cell(
        why="the largest bucket: 4096 BF16 rows per rank",
        spec=dict(rows=4096, num_rows=16384, row_shape=(4096,), dtype=torch.bfloat16),
    ),
    Cell(
        why="the op moves bytes: 256 rows of 4224 bytes, a row that is no multiple of the BF16 hidden row",
        spec=dict(rows=256, num_rows=1024, row_shape=(4224,), dtype=torch.uint8),
    ),
)


class SpAllgather(OpWrapper):
    """Every rank's block of the sequence-parallel row split, stacked in rank order and cut to ``num_rows``.

    ``local`` is this rank's ``[rows, ...]`` block, rank ``r``'s rows ``[r * rows, (r + 1) * rows)`` of the step;
    rows past ``num_rows`` (the padding of the last blocks) are not read. Returns a new ``[num_rows, ...]`` tensor,
    the same on every rank; ``local`` is not written. A collective: every rank of the group makes the same calls with
    the same shapes in the same order on one stream. Blocks the workspace does not hold (or no workspace) take the
    NCCL all-gather.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = _GLM_GATHER_CELLS

    note = """
    The push kernel is a copy: bitwise against the rank-order concatenation, which is the NCCL all-gather's result.
    It launches without programmatic dependent launch and reads the call's epoch on the device, so it is captured
    and replayed in CUDA graphs like any kernel; the launch configuration depends on the block's shape only, the
    same on every rank.
    """

    def __call__(
        self,
        local: torch.Tensor,
        num_rows: int,
        workspace: Optional[SpWorkspace],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> torch.Tensor:
        rows = local.shape[0]
        if not _takes(local, rows, workspace):
            return allgather(local, None, group, process_group)[:num_rows]
        out = local.new_empty((num_rows,) + tuple(local.shape[1:]))
        row_words = _row_bytes(local) // 4
        _allgather_kernel[(_grid(rows, rows * row_words * 4),)](
            local.view(-1).view(torch.int32),
            out.view(-1).view(torch.int32),
            *workspace.args(),
            rows,
            num_rows,
            row_words,
            workspace.region_words,
            VB=VECTORS,
            NT=32 * WARPS,
            num_warps=WARPS,
        )
        return out

    def reference(
        self,
        local: Sequence[torch.Tensor],
        num_rows: int,
        workspace: Optional[SpWorkspace] = None,
        group: Optional[List[int]] = None,
        process_group: Optional[object] = None,
    ) -> torch.Tensor:
        """The rank-order concatenation cut to ``num_rows``. The collective exception: ``local`` is every rank's
        block in rank order; the other arguments are ignored."""
        return torch.cat(list(local), dim=0)[:num_rows]

    def is_valid(
        self,
        local: torch.Tensor,
        num_rows: int,
        workspace: Optional[SpWorkspace],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> None:
        rows = local.shape[0]
        assert len(group) == WORLD, f"the op serves {WORLD} ranks, got {len(group)}"
        assert 0 < num_rows <= WORLD * rows, (
            f"num_rows={num_rows} must be in (0, {WORLD} * {rows}]; past the blocks the result is never written"
        )


class SpReducescatter(OpWrapper):
    """This rank's ``[rows, ...]`` block of the sum of every rank's ``partial``.

    ``partial`` is this rank's BF16 ``[T, ...]`` partial of all ``T <= 4 * rows`` rows of the step; rank ``r``'s
    block is rows ``[r * rows, (r + 1) * rows)``, and rows past ``T`` sum to zero. Returns a new tensor; ``partial``
    is not written. The same collective rules as ``SpAllgather``. Inputs the workspace does not hold (or no
    workspace, or not BF16) take the NCCL reduce-scatter on ``partial`` padded with zero rows.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="attention / FFN partial of a 3072-token bucket",
            spec=dict(rows=768, num_rows=3072, row_shape=(4096,)),
        ),
        Cell(
            why="a 128-token bucket: 32 rows per rank",
            spec=dict(rows=32, num_rows=128, row_shape=(4096,)),
        ),
        Cell(
            why="eager 2367-token step: blocks of 592 rows, the last one 591",
            spec=dict(rows=592, num_rows=2367, row_shape=(4096,)),
        ),
        Cell(
            why="eager 5-token step: blocks of 2 rows, rank 3's block all padding",
            spec=dict(rows=2, num_rows=5, row_shape=(4096,)),
        ),
        Cell(
            why="the largest bucket: 4096 rows per rank",
            spec=dict(rows=4096, num_rows=16384, row_shape=(4096,)),
        ),
    )

    note = """
    Summation order: rank ``d``'s block is ((x[d+1] + x[d+2]) + x[d+3]) + x[d] (ranks mod 4), each add rounded to
    BF16 (nearest even), which is how the NCCL ring reduce-scatter on four ranks in ring order 0 1 2 3 sums a BF16
    block; on that ring the kernel and NCCL agree bit for bit. The reference states the same chain, not an FP32
    sum: it is the contract the kernel is gated on bitwise. CUDA-graph behavior as ``SpAllgather``.
    """

    def __call__(
        self,
        partial: torch.Tensor,
        rows: int,
        workspace: Optional[SpWorkspace],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> torch.Tensor:
        num_rows = partial.shape[0]
        if partial.dtype != torch.bfloat16 or not _takes(partial, rows, workspace):
            pad = rows * WORLD - num_rows
            if pad:
                partial = torch.nn.functional.pad(partial, (0, 0) * (partial.dim() - 1) + (0, pad))
            return reducescatter(partial, None, group, process_group)
        out = partial.new_empty((rows,) + tuple(partial.shape[1:]))
        row_words = _row_bytes(partial) // 4
        _reducescatter_kernel[(_grid(rows, rows * row_words * 4),)](
            partial.view(-1).view(torch.int32),
            out.view(-1).view(torch.int32),
            *workspace.args(),
            rows,
            num_rows,
            row_words,
            workspace.region_words,
            VB=VECTORS,
            NT=32 * WARPS,
            num_warps=WARPS,
        )
        return out

    def reference(
        self,
        partial: Sequence[torch.Tensor],
        rows: int,
        workspace: Optional[SpWorkspace] = None,
        group: Optional[List[int]] = None,
        process_group: Optional[object] = None,
        rank: Optional[int] = None,
    ) -> torch.Tensor:
        """The ring's chain for this rank's block. The collective exception: ``partial`` is every rank's partial in
        rank order; ``rank`` (default: the workspace's) picks the block; ``group`` and ``process_group`` are
        ignored."""
        rank = workspace.rank if rank is None else rank
        blocks = []
        for p in partial:
            p = torch.nn.functional.pad(p, (0, 0) * (p.dim() - 1) + (0, rows * WORLD - p.shape[0]))
            blocks.append(p[rank * rows : (rank + 1) * rows].float())
        acc = blocks[(rank + 1) % WORLD]
        for k in (2, 3, 0):
            acc = (acc + blocks[(rank + k) % WORLD]).to(torch.bfloat16).float()
        return acc.to(torch.bfloat16)

    def is_valid(
        self,
        partial: torch.Tensor,
        rows: int,
        workspace: Optional[SpWorkspace],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> None:
        assert len(group) == WORLD, f"the op serves {WORLD} ranks, got {len(group)}"
        assert 0 < partial.shape[0] <= WORLD * rows, (
            f"partial has {partial.shape[0]} rows; the blocks of {rows} rows hold at most {WORLD * rows}"
        )


#: Slots of a row the MoE combine sums: the routed top-8.
COMBINE_TOPK = 8
#: CTAs of a fused combine and reduce-scatter (at most), and the rows each combines at a time. Measured on 4x GB300
#: against the combine kernel then ``sp_reducescatter``: at 1,024-16,384 step rows, 144-152 CTAs of two rows are
#: 20-25% faster than 128, 4-8 rows no faster.
COMBINE_GRID = 144
COMBINE_ROWS = 2
#: SMs a fused combine and reduce-scatter leaves free: the executor's NCCL object collectives can hold up to four
#: SMs while they wait for another rank, and every CTA of the kernel waits for its peers' same-index CTAs, so the
#: kernel's CTAs must all find an SM while those wait.
COMBINE_FREE_SMS = 4


def _combine_grid(rows: int) -> int:
    """CTAs of a fused combine and reduce-scatter: a function of the device only, the same on every rank of the
    group (one device type)."""
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return max(1, min(COMBINE_GRID, sms - COMBINE_FREE_SMS))


class SpCombineReducescatter(OpWrapper):
    """The MoE combine of every row of a sequence-parallel step, reduce-scattered over the row split: this rank's
    ``rows`` rows of the sum over the ranks of each rank's ``addend + w_0 * y[dest_0] + ... + w_7 * y[dest_7]``.

    ``y`` is BF16 ``[*, H]``, the experts' outputs by (row, slot) pair, with a readable row in front of it for the
    pairs whose ``dest`` is -1 (the prefill MoE workspace keeps a zero row there, and gives those pairs weight 0);
    ``dest`` (Int32) and ``wts`` (FP32), ``[num_rows * 8]``, are each pair's row of ``y`` and weight in row-major
    slot order; ``addend`` is BF16 ``[num_rows, H]``. Returns a new BF16 ``[rows, H]``. A collective, as
    ``SpReducescatter``. Each CTA computes the combine of its rows of every rank's block and pushes them straight
    into that rank's receive slot, so the combine's reads of ``y`` and the pushes overlap and the combined rows are
    never stored locally; then the ``SpReducescatter`` kernel's flags, wait and sum. Blocks the workspace does not
    hold run the combine into a tensor, then ``sp_reducescatter``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the MoE of a 3072-token bucket: 768 rows per rank, 288 experts' outputs",
            spec=dict(rows=768, num_rows=3072, hidden=4096, pairs_rows=61184),
        ),
        Cell(
            why="eager 2367-token step: blocks of 592 rows, the last one 591",
            spec=dict(rows=592, num_rows=2367, hidden=4096, pairs_rows=55424),
        ),
        Cell(
            why="eager 5-token step: blocks of 2 rows, rank 3's block all padding",
            spec=dict(rows=2, num_rows=5, hidden=4096, pairs_rows=36736),
        ),
        Cell(
            why="the largest bucket: 4096 rows per rank",
            spec=dict(rows=4096, num_rows=16384, hidden=4096, pairs_rows=167680),
        ),
    )

    note = """
    The combine's element order and roundings are the separate combine kernel's (``_moe_combine``), and the sum
    over ranks is ``SpReducescatter``'s chain, so the result is bit for bit ``sp_reducescatter`` of that kernel's
    output. CUDA-graph behavior as ``SpAllgather``.
    """

    def __call__(
        self,
        y: torch.Tensor,
        dest: torch.Tensor,
        wts: torch.Tensor,
        addend: torch.Tensor,
        rows: int,
        workspace: Optional[SpWorkspace],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> torch.Tensor:
        num_rows, hidden = addend.shape
        if not _takes(addend, rows, workspace):
            combined = torch.empty_like(addend)
            _moe_combine_kernel[(num_rows, hidden // 512)](
                y,
                dest,
                wts,
                addend,
                combined,
                hidden,
                COMBINE_TOPK,
                512,
                num_warps=4,
                enable_fp_fusion=False,
            )
            return sp_reducescatter(combined, rows, workspace, group, process_group)
        out = addend.new_empty((rows, hidden))
        _combine_reducescatter_kernel[(_combine_grid(rows),)](
            y,
            dest,
            wts,
            addend,
            out.view(-1).view(torch.int32),
            *workspace.args(),
            rows,
            num_rows,
            workspace.region_words,
            H=hidden,
            TOPK=COMBINE_TOPK,
            R=COMBINE_ROWS,
            VB=VECTORS,
            NT=32 * WARPS,
            num_warps=WARPS,
            enable_fp_fusion=False,
        )
        return out

    def reference(
        self,
        y: Sequence[torch.Tensor],
        dest: Sequence[torch.Tensor],
        wts: Sequence[torch.Tensor],
        addend: Sequence[torch.Tensor],
        rows: int,
        workspace: Optional[SpWorkspace] = None,
        group: Optional[List[int]] = None,
        process_group: Optional[object] = None,
        rank: Optional[int] = None,
    ) -> torch.Tensor:
        """Each rank's combine in FP64 rounded once to BF16, then ``SpReducescatter``'s chain for this rank's block.
        The kernel's combine rounds in FP32 after every slot (within an FP32 ulp of each partial sum), so it can land
        on the other side of a BF16 rounding boundary: the test bounds the distance. The collective exception: the
        tensor arguments are every rank's in rank order; ``rank`` (default: the workspace's) picks the block."""
        combined = []
        for y_r, dest_r, wts_r, addend_r in zip(y, dest, wts, addend):
            num_rows = addend_r.shape[0]
            idx = dest_r.long().view(num_rows, COMBINE_TOPK)
            rows_y = torch.where(
                (idx >= 0)[..., None],
                y_r[idx.clamp(min=0)].double(),
                torch.zeros((), dtype=torch.float64),
            )
            acc = addend_r.double() + (wts_r.double().view(num_rows, COMBINE_TOPK, 1) * rows_y).sum(
                1
            )
            combined.append(acc.to(torch.bfloat16))
        return sp_reducescatter.reference(combined, rows, workspace, group, process_group, rank)

    def is_valid(
        self,
        y: torch.Tensor,
        dest: torch.Tensor,
        wts: torch.Tensor,
        addend: torch.Tensor,
        rows: int,
        workspace: Optional[SpWorkspace],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> None:
        assert len(group) == WORLD, f"the op serves {WORLD} ranks, got {len(group)}"
        num_rows, hidden = addend.shape
        assert 0 < num_rows <= WORLD * rows, (
            f"{num_rows} rows past the {WORLD} blocks of {rows} rows"
        )
        assert addend.dtype == torch.bfloat16 and addend.is_contiguous()
        assert y.dtype == torch.bfloat16 and y.is_contiguous() and y.shape[1] == hidden
        # The kernels address a row as one power-of-two block of columns.
        assert hidden >= 512 and hidden & (hidden - 1) == 0, f"hidden {hidden}"
        assert (
            dest.dtype == torch.int32
            and dest.is_contiguous()
            and dest.numel() == num_rows * COMBINE_TOPK
        )
        assert (
            wts.dtype == torch.float32
            and wts.is_contiguous()
            and wts.numel() == num_rows * COMBINE_TOPK
        )
        # A destination past y reads past its storage; -1 reads the row in front of it.
        assert bool(((dest >= -1) & (dest < y.shape[0])).all()), "a destination row out of range"


class SpGatherFfnInputs(OpWrapper):
    """Every rank's 1 x 128 block-FP8 rows, their FP32 scales and (for a MoE layer) its FP32 router logits,
    gathered over the sequence-parallel row split into the layouts the FFN GEMMs and the MoE read.

    ``x_fp8`` is this rank's ``[rows, hidden]`` E4M3 block, ``x_scale`` its scales K-block-major
    (``[hidden / 128, rows]``, as ``fp8_quantize_1x128`` returns them), ``logits`` its ``[rows, experts]`` FP32
    logits or None. Returns ``(x_fp8 [num_rows, hidden], x_scale [hidden / 128, num_rows], logits [num_rows,
    experts] or None)``: new tensors, each the rank-order concatenation of the blocks along the rows (the scales'
    second dimension), cut to ``num_rows``. The same collective rules as ``SpAllgather``; without a workspace that
    holds the step the three travel as one packed byte row per token through the NCCL all-gather.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="MoE layer of a 3072-token bucket: 768 rows of 4096 FP8, 32 scales and 288 logits per rank",
            spec=dict(rows=768, num_rows=3072, hidden=4096, experts=288),
        ),
        Cell(
            why="dense layer (no router) of a 1024-token bucket",
            spec=dict(rows=256, num_rows=1024, hidden=4096, experts=0),
        ),
        Cell(
            why="eager 2367-token step: blocks of 592 rows, the last one 591; the scales' result rows are not whole "
            "16-byte vectors",
            spec=dict(rows=592, num_rows=2367, hidden=4096, experts=288),
        ),
        Cell(
            why="eager 6-token step: blocks of 2 rows, rank 3's block empty",
            spec=dict(rows=2, num_rows=6, hidden=4096, experts=288),
        ),
    )

    note = """
    A copy: bitwise against the concatenations, which are the NCCL path's results. CUDA-graph behavior as
    ``SpAllgather``.
    """

    def __call__(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        logits: Optional[torch.Tensor],
        num_rows: int,
        workspace: Optional[SpWorkspace],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        rows, hidden = x_fp8.shape
        blocks = x_scale.shape[0]
        experts = 0 if logits is None else logits.shape[1]
        row_bytes = hidden + 4 * (blocks + experts)
        if not (
            workspace is not None
            and workspace.fits(rows, row_bytes)
            and hidden % 16 == 0
            and experts % 4 == 0
            and all(
                t is None or (t.is_contiguous() and t.data_ptr() % 16 == 0)
                for t in (x_fp8, x_scale, logits)
            )
        ):
            parts = [x_fp8.view(torch.uint8), x_scale.t().contiguous().view(torch.uint8)]
            if logits is not None:
                parts.append(logits.view(torch.uint8))
            full = allgather(torch.cat(parts, dim=1), None, group, process_group)[:num_rows]
            scale_end = hidden + 4 * blocks
            fp8_full = full[:, :hidden].contiguous().view(x_fp8.dtype)
            scale_full = full[:, hidden:scale_end].contiguous().view(torch.float32).t().contiguous()
            logits_full = (
                None if logits is None else full[:, scale_end:].contiguous().view(torch.float32)
            )
            return fp8_full, scale_full, logits_full
        fp8_full = x_fp8.new_empty((num_rows, hidden))
        scale_full = x_scale.new_empty((blocks, num_rows))
        logits_full = None if logits is None else logits.new_empty((num_rows, experts))
        words = lambda t: t.view(-1).view(torch.int32)  # noqa: E731
        _ffn_gather_kernel[(_grid(rows, rows * row_bytes),)](
            words(x_fp8),
            words(x_scale),
            words(x_fp8 if logits is None else logits),
            words(fp8_full),
            words(scale_full),
            words(fp8_full if logits_full is None else logits_full),
            *workspace.args(),
            rows,
            num_rows,
            hidden // 4,
            blocks,
            experts,
            workspace.region_words,
            HAS_LOGITS=logits is not None,
            VB=VECTORS,
            NT=32 * WARPS,
            num_warps=WARPS,
        )
        return fp8_full, scale_full, logits_full

    def reference(
        self,
        x_fp8: Sequence[torch.Tensor],
        x_scale: Sequence[torch.Tensor],
        logits: Optional[Sequence[torch.Tensor]],
        num_rows: int,
        workspace: Optional[SpWorkspace] = None,
        group: Optional[List[int]] = None,
        process_group: Optional[object] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """The rank-order concatenations cut to ``num_rows``. The collective exception: the tensor arguments are
        every rank's in rank order; ``workspace``, ``group`` and ``process_group`` are ignored."""
        fp8 = torch.cat(list(x_fp8), dim=0)[:num_rows]
        scale = torch.cat(list(x_scale), dim=1)[:, :num_rows].contiguous()
        return fp8, scale, None if logits is None else torch.cat(list(logits), dim=0)[:num_rows]

    def is_valid(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        logits: Optional[torch.Tensor],
        num_rows: int,
        workspace: Optional[SpWorkspace],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> None:
        rows = x_fp8.shape[0]
        assert len(group) == WORLD, f"the op serves {WORLD} ranks, got {len(group)}"
        assert 0 < num_rows <= WORLD * rows, (
            f"num_rows={num_rows} past the {WORLD} blocks of {rows} rows"
        )
        assert x_scale.shape == (x_fp8.shape[1] // 128, rows), (
            f"x_scale {tuple(x_scale.shape)} is not the K-block-major [hidden / 128, rows] of x_fp8 "
            f"{tuple(x_fp8.shape)}; a token-major [rows, blocks] block of square shape would be read transposed"
        )
        assert x_scale.dtype == torch.float32 and (logits is None or logits.dtype == torch.float32)
        assert logits is None or logits.shape[0] == rows


def _nccl_vocab_gather(
    local: torch.Tensor, group: List[int], process_group: Optional[object]
) -> torch.Tensor:
    rows = local.shape[0]
    stacked = allgather(local.contiguous(), None, group, process_group)
    return stacked.view(WORLD, rows, -1).transpose(0, 1).reshape(rows, -1)


class SpVocabAllgather(OpWrapper):
    """Every rank's vocabulary shard of the same rows, side by side in rank order: ``local`` is this rank's
    ``[rows, shard]`` block (columns ``[rank * shard, (rank + 1) * shard)`` of the vocabulary), the result is a new
    ``[rows, 4 * shard]`` tensor in ``out_dtype``, the same on every rank. ``out_dtype`` is ``local``'s dtype, or
    FP32 for a BF16 ``local`` (the widened logits). The same collective rules as ``SpAllgather``. Blocks the
    workspace does not hold (or no workspace, or shard rows that are no whole 16-byte vectors) take the NCCL
    all-gather, the rank-major interleave and the cast.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one decode request's draft logits: one BF16 row of the 38720-entry shard",
            spec=dict(rows=1, shard=38720, dtype=torch.bfloat16, out_dtype=torch.bfloat16),
        ),
        Cell(
            why="one decode request's MTP-3 target logits, widened: four rows",
            spec=dict(rows=4, shard=38720, dtype=torch.bfloat16, out_dtype=torch.float32),
        ),
        Cell(
            why="28 decode requests' target logits, widened: 112 rows, the CTAs' shares cross rows",
            spec=dict(rows=112, shard=38720, dtype=torch.bfloat16, out_dtype=torch.float32),
        ),
        Cell(
            why="16 requests' draft logits, BF16",
            spec=dict(rows=16, shard=38720, dtype=torch.bfloat16, out_dtype=torch.bfloat16),
        ),
        Cell(
            why="the FP32 head (lm_head_output_dtype float32): FP32 shards",
            spec=dict(rows=8, shard=38720, dtype=torch.float32, out_dtype=torch.float32),
        ),
        Cell(
            why="a shard of 8 entries, the narrowest whole vector",
            spec=dict(rows=3, shard=8, dtype=torch.bfloat16, out_dtype=torch.float32),
        ),
    )

    note = """
    A copy: bitwise against the rank-order column concatenation, which is the NCCL all-gather followed by the
    rank-major interleave (and the exact BF16 -> FP32 cast). CUDA-graph behavior as ``SpAllgather``; the launch
    configuration depends on the block's bytes only.
    """

    def __call__(
        self,
        local: torch.Tensor,
        out_dtype: torch.dtype,
        workspace: Optional[SpWorkspace],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> torch.Tensor:
        rows, shard = local.shape
        widen = out_dtype != local.dtype
        block_bytes = rows * shard * local.element_size()
        if not (
            workspace is not None
            and local.is_cuda
            and local.is_contiguous()
            and local.data_ptr() % 16 == 0
            and (shard * local.element_size()) % 16 == 0
            and local.element_size() in (2, 4)
            and (not widen or (local.dtype == torch.bfloat16 and out_dtype == torch.float32))
            and workspace.holds(block_bytes)
        ):
            return _nccl_vocab_gather(local, group, process_group).to(out_dtype)
        out = local.new_empty((rows, WORLD * shard), dtype=out_dtype)
        _vocab_gather_kernel[(_vocab_grid(block_bytes),)](
            local.view(-1).view(torch.int32),
            out if widen else out.view(-1).view(torch.int32),
            *workspace.args(),
            rows,
            workspace.region_words,
            SHARD=shard * local.element_size() // 4,
            WIDEN=widen,
            VB=VOCAB_VECTORS,
            NT=32 * VOCAB_WARPS,
            num_warps=VOCAB_WARPS,
        )
        return out

    def reference(
        self,
        local: Sequence[torch.Tensor],
        out_dtype: torch.dtype,
        workspace: Optional[SpWorkspace] = None,
        group: Optional[List[int]] = None,
        process_group: Optional[object] = None,
    ) -> torch.Tensor:
        """The rank-order concatenation along the columns, cast. The collective exception: ``local`` is every
        rank's shard in rank order; the other arguments are ignored."""
        return torch.cat(list(local), dim=1).to(out_dtype)

    def is_valid(
        self,
        local: torch.Tensor,
        out_dtype: torch.dtype,
        workspace: Optional[SpWorkspace],
        group: List[int],
        process_group: Optional[object] = None,
    ) -> None:
        assert len(group) == WORLD, f"the op serves {WORLD} ranks, got {len(group)}"


sp_allgather = SpAllgather()
sp_reducescatter = SpReducescatter()
sp_combine_reducescatter = SpCombineReducescatter()
sp_gather_ffn_inputs = SpGatherFfnInputs()
sp_vocab_allgather = SpVocabAllgather()
