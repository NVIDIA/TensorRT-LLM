# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# v5.3 variant (renamed *_v53): selected by fmk_context_fmha's v5.3 params
# (SWA, PREP_APPEND, SHADOW, EX2_EMU, APPEND; layers.py); with all of them 0 the lever runs the module without the
# suffix.
"""Host side of the sm_107 multi-instance paged context FMHA (``context_fmha_fmk_kernel``).

``plan_context_fmha`` turns the step's per-request query and key lengths into the kernel's work
units and per-CTA unit ranges; ``paged_context_fmha_fmk`` runs the kernel on a plan and, when the
plan cut a unit's key range, merges the partial results.

Planning. An item is 128 query rows of one request times ``num_inst`` heads of one KV group over
the request's key tiles up to the item's last row. Its cost is its tile count plus a per-item
overhead (``ITEM_OVERHEAD``; a piece of a cut item ``PIECE_OVERHEAD``). With ``split=True`` (the
default) the items, longest first, are laid end to end and cut
into ``num_ctas`` equal shares of the total cost (stream-K): a CTA's share is a list of whole
items plus at most a head and a tail piece of items it shares with its neighbours; a cut is
placed only before an item's first masked tile, so the masked tiles of an item are always in its
last piece. Pieces write ``O / l`` and ``(m, l)`` to a workspace; ``merge`` combines the pieces
of every cut item. A share is at least two minimum pieces plus the overhead (a small call uses
fewer CTAs), and the split is kept only when its busiest CTA has less work than with whole items
assigned longest first to the CTA with the least work (LPT), which ``split=False`` always uses.

Numerics are the kernel's (see ``context_fmha_fmk_kernel``); the merge weights every piece by
``l * 2^(m - max m)`` in fp32 and rounds the merged row to BF16 once.
"""

from __future__ import annotations

import functools
import heapq
import math
import os
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._utils import maybe_pin_memory

#: Head width, tokens per page and query rows per instance the kernel is built for.
HEAD_DIM = 64
PAGE = 32
M_TILE = 128
UNIT_FIELDS = 8
#: Planner cost of a unit beyond its key tiles, in key tiles: a whole item (BF16 epilogue,
#: diagonal steps, the next unit's Q wait) and a piece of a cut item (fp32 partial epilogue).
#: Fitted to per-unit timestamps of the kernel's diagnostic build on Rubin (the overheads matter
#: for short units; deep units amortise either).
ITEM_OVERHEAD = 8.0
PIECE_OVERHEAD = 13.0
#: Calls whose ideal per-CTA cost is below this (in key tiles) also try multifit packing.
MULTIFIT_MAX_IDEAL = 1000.0
#: fp16-pair exponent (the TEP library's knob of the
#: same name). ``MUSESPARK_OPEN_FMK_EXP_F16X2=1`` (read once, at import; unset or ``0`` off = the
#: served build, unchanged) makes every ``l_mma`` call that leaves ``exp_f16x2`` None run the
#: kernel's ``exp_f16x2`` build: each exponent of P by ``ex2.approx.f16x2`` on the fp32 argument
#: rounded to fp16, P rounded fp16 -> E4M3; the row sum stays the fp32 tensor-core sum of the E4M3
#: P bytes (``l_mma`` = the TEP library's ``sum_mma``). Lossy (Q3); ~+15 % per call (MUFU-bound).
EXP_F16X2_ENV = "MUSESPARK_OPEN_FMK_EXP_F16X2"
_EXP_F16X2_RAW = os.environ.get(EXP_F16X2_ENV, "").strip()
if _EXP_F16X2_RAW not in ("", "0", "1"):
    raise ValueError(f"{EXP_F16X2_ENV} must be 0 or 1, got {_EXP_F16X2_RAW!r}")
EXP_F16X2 = _EXP_F16X2_RAW == "1"
if EXP_F16X2:
    print(
        "[musespark_open] fmk_context_fmha v53: fp16 exponent ON (MUSESPARK_OPEN_FMK_EXP_F16X2=1, "
        "ex2.approx.f16x2 + l_mma row sum)",
        flush=True,
    )


@dataclass
class FmkPlan:
    """Work units on the device plus what the merge needs."""

    units: torch.Tensor  # int32 [num_units, 8]
    cta_off: torch.Tensor  # int32 [num_ctas + 1]
    num_units: int
    num_ctas: int
    num_slots: int  # workspace slots (pieces of cut items)
    merge_meta: Optional[torch.Tensor]  # int32 [num_merges, 4]: b, m, hg, num_pieces
    merge_slots: Optional[torch.Tensor]  # int32 [num_merges, max_pieces]
    max_pieces: int
    num_inst: int
    tile_n: int
    makespan: float  # planned cost of the busiest CTA
    ideal: float  # total cost / num_ctas
    window: int = 0  # sliding window (keys j > p - window for the row at position p); 0 = none


def _items(q_lens, kv_lens, num_heads, num_kv_heads, num_inst, tile_n, window=0):
    """(b, m, hg, t_end, first_masked, t_lo, t_lof): key tiles [t_lo, t_end) of the item; tiles
    [t_lo, t_lof) hold keys below some row's sliding window (``window`` > 0; else t_lo = t_lof = 0),
    tiles from first_masked on hold keys above some row's causal limit."""
    groups = num_heads // num_inst
    items = []
    for b, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        if ql <= 0 or kl <= 0:
            continue
        off = kl - ql
        last_tile_req = (kl - 1) // tile_n
        for m in range(-(-ql // M_TILE)):
            t_end = min(last_tile_req, (off + m * M_TILE + M_TILE - 1) // tile_n) + 1
            first_masked = (off + m * M_TILE + 1) // tile_n
            t_lo = t_lof = 0
            if window > 0:
                t_lo = min(max(off + m * M_TILE - window + 1, 0) // tile_n, t_end - 1)
                t_lof = min(-(-max(off + m * M_TILE + M_TILE - window, 0) // tile_n), t_end)
            for hg in range(groups):
                items.append((b, m, hg, t_end, min(first_masked, t_end), t_lo, t_lof))
    return items


def _cost(it):
    return it[3] - it[5]


def _lpt(items, num_ctas, item_overhead):
    """Whole items, longest first, each to the CTA with the least work."""
    per_cta = [[] for _ in range(num_ctas)]
    loads = [0.0] * num_ctas
    heap = [(0.0, k) for k in range(num_ctas)]
    for it in items:
        load, k = heapq.heappop(heap)
        per_cta[k].append((it[0], it[1], it[2], it[5], it[3], 0, 0))
        load += _cost(it) + item_overhead
        loads[k] = load
        heapq.heappush(heap, (load, k))
    return per_cta, loads, {}, 0


def _multifit(items, num_ctas, item_overhead, hi, iters=10):
    """Whole items packed first-fit-decreasing into ``num_ctas`` bins of a capacity found by
    bisection below ``hi`` (multifit); better than LPT when a CTA gets only a few items."""
    costs = np.array([_cost(it) + item_overhead for it in items], dtype=np.float64)
    lo = max(costs.sum() / max(num_ctas, 1), costs.max())
    best = None
    for _ in range(iters):
        cap = 0.5 * (lo + hi)
        loads = np.zeros(num_ctas)
        assign = np.empty(len(items), dtype=np.int64)
        ok = True
        for i in range(len(items)):  # items are sorted longest first
            fit = np.nonzero(loads + costs[i] <= cap + 1e-9)[0]
            if fit.size == 0:
                ok = False
                break
            assign[i] = fit[0]
            loads[fit[0]] += costs[i]
        if ok:
            hi = cap
            best = (assign, loads)
        else:
            lo = cap
    if best is None:
        return None
    assign, loads = best
    per_cta = [[] for _ in range(num_ctas)]
    for it, k in zip(items, assign.tolist()):
        per_cta[k].append((it[0], it[1], it[2], it[5], it[3], 0, 0))
    return per_cta, loads.tolist(), {}, 0


def _stream_k(items, num_ctas, share, item_overhead, piece_overhead, min_piece):
    """Items laid end to end and cut into CTA shares of ``share`` (see the module docstring).

    A whole item costs its tiles plus ``item_overhead``, a piece of a cut item its tiles plus
    ``piece_overhead`` (its partial epilogue writes fp32 rows and statistics).
    """
    per_cta = [[] for _ in range(num_ctas)]
    loads = [0.0] * num_ctas
    pieces = {}  # item index -> list of slots
    num_slots = 0
    k = 0
    filled = 0.0
    for idx, (b, m, hg, t_end, fm, t_lo, t_lof) in enumerate(items):
        a = t_lo
        while a < t_end:
            cap = share * (k + 1) - filled
            need = (t_end - a) + (item_overhead if a == t_lo else piece_overhead)
            if need <= cap + 0.5 or k == num_ctas - 1:
                if a == t_lo:
                    per_cta[k].append((b, m, hg, t_lo, t_end, 0, 0))
                else:
                    per_cta[k].append((b, m, hg, a, t_end, 1, num_slots))
                    pieces[idx].append(num_slots)
                    num_slots += 1
                filled += need
                loads[k] += need
                break
            x = int(math.floor(cap - piece_overhead))
            x = min(x, fm - a)
            # A cut never leaves a row without a key in the head piece: the head piece reaches
            # past the first tile every row of the item attends whole (t_lof).
            if x < min_piece or t_end - (a + x) < min_piece or (a == t_lo and a + x <= t_lof):
                if cap < (t_end - a) / 2 + piece_overhead and k < num_ctas - 1:
                    # Too little room left here for a useful piece: close this CTA.
                    filled = share * (k + 1)
                    k += 1
                    continue
                # The piece cannot be cut usefully: the CTA takes the rest whole.
                if a == t_lo:
                    per_cta[k].append((b, m, hg, t_lo, t_end, 0, 0))
                else:
                    per_cta[k].append((b, m, hg, a, t_end, 1, num_slots))
                    pieces[idx].append(num_slots)
                    num_slots += 1
                filled += need
                loads[k] += need
                break
            pieces.setdefault(idx, []).append(num_slots)
            per_cta[k].append((b, m, hg, a, a + x, 1, num_slots))
            num_slots += 1
            filled += x + piece_overhead
            loads[k] += x + piece_overhead
            a += x
            k += 1
    return per_cta, loads, pieces, num_slots


def plan_context_fmha(
    q_lens: Sequence[int],
    kv_lens: Sequence[int],
    *,
    num_ctas: int,
    num_heads: int = 32,
    num_kv_heads: int = 4,
    num_inst: int = 4,
    tile_n: int = 64,
    split: bool = True,
    item_overhead: float = ITEM_OVERHEAD,
    piece_overhead: float = PIECE_OVERHEAD,
    min_piece: int = 16,
    device: Optional[torch.device] = None,
    fuse_merge: bool = True,
    window: int = 0,
) -> FmkPlan:
    """The work units of one context call; see the module docstring.

    The plan's int32 arrays reach ``device`` in one copy: from pinned host memory without a
    host wait when ``device`` is a CUDA device (the copy is ordered on the current stream, so a
    kernel launched after this call on that stream reads it), synchronously otherwise.
    """
    items = _items(q_lens, kv_lens, num_heads, num_kv_heads, num_inst, tile_n, window)
    items.sort(key=lambda it: -_cost(it))
    per_cta, loads, pieces, num_slots = _lpt(items, num_ctas, item_overhead)
    total = sum(_cost(it) + item_overhead for it in items)
    ideal = total / max(num_ctas, 1)
    if items and ideal < MULTIFIT_MAX_IDEAL and window == 0:
        # (Sliding-window calls skip it: hundreds of near-equal items make it a ~5 ms host cost.)
        # Short calls: a few whole items per CTA, where LPT's greedy packing leaves a long tail.
        mf = _multifit(items, num_ctas, item_overhead, max(loads))
        if mf is not None and max(mf[1]) < max(loads):
            per_cta, loads, pieces, num_slots = mf
    if split and items:
        # A cut turns one whole item into two pieces; a stream-K split makes at most
        # num_ctas - 1 cuts. A share below two minimum pieces would close every CTA without a
        # cut (the last CTA would take the rest), so small calls use fewer CTAs.
        per_cut = max(2.0 * piece_overhead - item_overhead, 0.0)
        share = (total + per_cut * (num_ctas - 1)) / max(num_ctas, 1)
        share = max(share, 2.0 * min_piece + piece_overhead)
        sk = _stream_k(items, num_ctas, share, item_overhead, piece_overhead, min_piece)
        if max(sk[1]) < max(loads):
            per_cta, loads, pieces, num_slots = sk
    if fuse_merge and pieces:
        # An item cut into exactly two pieces, its head piece the last unit of CTA k and its
        # tail piece the first unit of CTA k + 1, is merged in the kernel: the head piece (mode
        # 2) waits for the tail piece's partial (slot in field 7; the tail piece, mode 3, writes
        # it and sets its ready flags) and writes BF16 rows.
        where = {}
        start = {sl[0]: items[i][5] for i, sl in pieces.items() if sl}
        for k in range(num_ctas):
            for i, un in enumerate(per_cta[k]):
                if un[5] == 1:
                    where[un[6]] = (k, i)
        for idx in list(pieces):
            sl = pieces[idx]
            if len(sl) != 2:
                continue
            k0, i0 = where[sl[0]]
            k1, i1 = where[sl[1]]
            if (
                k1 != k0 + 1
                or i0 != len(per_cta[k0]) - 1
                or i1 != 0
                or per_cta[k0][i0][3] != start[sl[0]]
            ):
                continue
            b_, m_, hg_, a_, e_, _, s0 = per_cta[k0][i0]
            per_cta[k0][i0] = (b_, m_, hg_, a_, e_, 2, s0, sl[1])
            per_cta[k1][i1] = per_cta[k1][i1][:5] + (3, sl[1])
            del pieces[idx]
    units = []
    cta_off = [0]
    for k in range(num_ctas):
        units.extend(tuple(un) + (0,) * (8 - len(un)) for un in per_cta[k])
        cta_off.append(len(units))
    num_units = max(len(units), 1)
    merges = [(items[i][0], items[i][1], items[i][2], s) for i, s in pieces.items()]
    max_pieces = max((len(s) for *_, s in merges), default=0)
    # One int32 buffer: units [num_units, 8], cta_off [num_ctas + 1], then (when items were
    # cut) merge_meta [merges, 4] and merge_slots [merges, max_pieces]; every section starts at
    # a 16-byte boundary.
    lengths = [num_units * UNIT_FIELDS, num_ctas + 1, 4 * len(merges), max_pieces * len(merges)]
    sizes = [-(-n // 4) * 4 for n in lengths]
    starts = np.cumsum([0] + sizes[:-1]).tolist()
    host = np.zeros(sum(sizes), dtype=np.int32)

    def section(i):
        return host[starts[i] : starts[i] + lengths[i]]

    if units:
        section(0)[: len(units) * UNIT_FIELDS].reshape(len(units), UNIT_FIELDS)[:, :8] = np.asarray(
            units, dtype=np.int32
        )
    section(1)[:] = cta_off
    if merges:
        mm = section(2).reshape(len(merges), 4)
        ms = section(3).reshape(len(merges), max_pieces)
        ms.fill(-1)
        for i, (b, m, hg, s) in enumerate(merges):
            mm[i] = (b, m, hg, len(s))
            ms[i, : len(s)] = s
    dev = device if device is not None else torch.device("cuda")
    buf = torch.from_numpy(host)
    if dev.type == "cuda":
        buf = maybe_pin_memory(buf).to(dev, non_blocking=True)
    else:
        buf = buf.to(dev)
    views = [buf[s : s + n] for s, n in zip(starts, lengths)]
    return FmkPlan(
        units=views[0].view(num_units, UNIT_FIELDS),
        cta_off=views[1],
        num_units=len(units),
        num_ctas=num_ctas,
        num_slots=num_slots,
        merge_meta=views[2].view(len(merges), 4) if merges else None,
        merge_slots=views[3].view(len(merges), max_pieces) if merges else None,
        max_pieces=max_pieces,
        num_inst=num_inst,
        tile_n=tile_n,
        makespan=max(loads) if loads else 0.0,
        ideal=ideal,
        window=int(window),
    )


@functools.lru_cache(maxsize=32)
def _compiled_kernel(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    num_inst: int,
    tile_n: int,
    write_stats: bool,
    ablate_mufu: bool,
    kv_stage: int,
    trace: bool = False,
    s_stages: int = 1,
    turn_groups: int = 0,
    self_issue: bool = False,
    pair_s: bool = False,
    tri_s: bool = False,
    p_smem: bool = False,
    l_mma: bool = False,
    dual_mma: bool = False,
    window: int = 0,
    ex2_emu: int = 0,
    exp_f16x2: bool = False,
):
    """The compiled kernel of one build on one device (every size is a runtime argument)."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from . import context_fmha_fmk_kernel_v53 as fk

    kernel = fk.PagedContextFmhaFmk(
        num_heads,
        num_kv_heads,
        num_inst=num_inst,
        tile_n=tile_n,
        kv_stage=kv_stage,
        s_stages=s_stages,
        turn_groups=turn_groups,
        self_issue=self_issue,
        pair_s=pair_s,
        tri_s=tri_s,
        p_smem=p_smem,
        l_mma=l_mma,
        dual_mma=dual_mma,
        write_stats=write_stats,
        ablate_mufu=ablate_mufu,
        trace=trace,
        window=window,
        ex2_emu=ex2_emu,
        **({"exp_f16x2": True} if exp_f16x2 else {}),
    )
    gmem = cute.AddressSpace.gmem
    ptrs = [
        make_ptr(cutlass.Float8E4M3FN, 16, gmem, assumed_align=16),  # q
        make_ptr(cutlass.Float8E4M3FN, 16, gmem, assumed_align=16),  # pool
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=4),  # table
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=4),  # cu_q
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=4),  # kv_lens
        make_ptr(cutlass.BFloat16, 16, gmem, assumed_align=16),  # out
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=16),  # units
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=4),  # cta_off
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=16),  # part_o
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=8),  # part_ml
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=8),  # stats
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=4),  # scale_log2
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=4),  # scale_out
    ]
    with torch.cuda.device(device_index):
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile(
            kernel,
            *ptrs,
            *[cutlass.Int32(1)] * 7,
            stream,
            # Opt-level 1: level 3 (the DSL default) measured slower on this kernel.
            options="--enable-tvm-ffi --opt-level=2",
        )


_MERGE_KERNEL = None


def _merge_kernel():
    global _MERGE_KERNEL
    if _MERGE_KERNEL is not None:
        return _MERGE_KERNEL
    import triton
    import triton.language as tl

    # ``maxp`` (the row stride of the slot table) is a runtime value, unspecialised, so one
    # compiled kernel serves every plan.
    @triton.jit(do_not_specialize=["maxp"])
    def _merge(
        out_ptr,
        stats_ptr,
        part_o_ptr,
        part_ml_ptr,
        meta_ptr,
        slots_ptr,
        cu_q_ptr,
        maxp,
        H: tl.constexpr,
        NI: tl.constexpr,
        DH: tl.constexpr,
        MT: tl.constexpr,
        WRITE_STATS: tl.constexpr,
    ):
        e = tl.program_id(0)
        j = tl.program_id(1)
        b = tl.load(meta_ptr + e * 4 + 0)
        m = tl.load(meta_ptr + e * 4 + 1)
        hg = tl.load(meta_ptr + e * 4 + 2)
        npc = tl.load(meta_ptr + e * 4 + 3)
        q0 = tl.load(cu_q_ptr + b)
        q_len = tl.load(cu_q_ptr + b + 1) - q0
        rows = tl.arange(0, MT)
        d = tl.arange(0, DH)
        mx = tl.full([MT], float("-inf"), tl.float32)
        for p in range(0, npc):
            s = tl.load(slots_ptr + e * maxp + p).to(tl.int64)
            base = (s * NI + j) * MT + rows
            ml = tl.load(part_ml_ptr + base * 2)
            lp = tl.load(part_ml_ptr + base * 2 + 1)
            mx = tl.where(lp > 0, tl.maximum(mx, ml), mx)
        acc = tl.zeros([MT, DH], tl.float32)
        den = tl.zeros([MT], tl.float32)
        for p in range(0, npc):
            s = tl.load(slots_ptr + e * maxp + p).to(tl.int64)
            base = (s * NI + j) * MT + rows
            ml = tl.load(part_ml_ptr + base * 2)
            lp = tl.load(part_ml_ptr + base * 2 + 1)
            w = tl.where(lp > 0, lp * tl.exp2(ml - mx), 0.0)
            o = tl.load(part_o_ptr + base[:, None] * DH + d[None, :])
            acc += w[:, None] * o
            den += w
        res = acc / tl.where(den > 0, den, 1.0)[:, None]
        r = m * MT + rows
        ok = r < q_len
        head = hg * NI + j
        dst = (q0 + r).to(tl.int64) * H + head
        tl.store(out_ptr + dst[:, None] * DH + d[None, :], res.to(tl.bfloat16), mask=ok[:, None])
        if WRITE_STATS:
            # natural-log max of the scaled scores and the row sum without the 2^8 pre-scale
            tl.store(stats_ptr + dst * 2, mx * 0.6931471805599453, mask=ok)
            tl.store(stats_ptr + dst * 2 + 1, den * 0.00390625, mask=ok)

    _MERGE_KERNEL = _merge
    return _MERGE_KERNEL


def max_slots(num_ctas: int) -> int:
    """The most workspace slots a split plan over ``num_ctas`` CTAs uses: each of its at most
    ``num_ctas - 1`` cuts adds at most two pieces."""
    return 2 * max(num_ctas - 1, 1)


class FmkWorkspace:
    """Partial-result buffers. ``reserve`` sizes them up front; ``get`` grows them on demand
    otherwise (never inside a CUDA-graph capture, which a reserved workspace never needs)."""

    def __init__(self):
        self.part_o = None
        self.part_ml = None
        self.flags = None

    def reserve(self, slots: int, num_inst: int, device) -> None:
        self.get(slots, num_inst, device)

    def get(self, slots: int, num_inst: int, device):
        need = max(slots, 1) * num_inst * M_TILE
        if self.part_o is None or self.part_o.numel() < need * HEAD_DIM:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("FmkWorkspace: the workspace must be reserved before capture")
            self.part_o = torch.empty(need * HEAD_DIM, dtype=torch.float32, device=device)
            self.part_ml = torch.empty(need * 2, dtype=torch.float32, device=device)
            # One int32 ready flag per slot, instance and softmax warp; every set flag is reset
            # by its consumer in the same call, so the flags are zero between calls.
            self.flags = torch.zeros(max(slots, 1) * num_inst * 4, dtype=torch.int32, device=device)
        return self.part_o, self.part_ml

    @property
    def nbytes(self) -> int:
        if self.part_o is None:
            return 0
        return (self.part_o.numel() + self.part_ml.numel()) * 4


_WORKSPACE = FmkWorkspace()


def paged_context_fmha_fmk(
    q: torch.Tensor,
    kv_pool: torch.Tensor,
    table: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    plan: FmkPlan,
    scale_log2: torch.Tensor,
    scale_out: torch.Tensor,
    out: torch.Tensor,
    *,
    stats: Optional[torch.Tensor] = None,
    ablate_mufu: bool = False,
    kv_stage: int = 12,
    workspace: Optional[FmkWorkspace] = None,
    trace: Optional[torch.Tensor] = None,
    s_stages: int = 1,
    turn_groups: int = 0,
    self_issue: bool = False,
    pair_s: bool = False,
    tri_s: bool = False,
    p_smem: bool = False,
    l_mma: bool = False,
    dual_mma: bool = False,
    ex2_emu: int = 0,
    exp_f16x2: Optional[bool] = None,
) -> torch.Tensor:
    """Causal (bottom-right) attention of the packed new rows ``q`` over their paged contexts
    (with ``plan.window`` > 0: sliding-window causal, the row at position p attends keys
    p - window < j <= p; pages wholly below a unit's window are never read).

    ``q`` E4M3 ``[total_q, heads, 64]``; ``kv_pool`` E4M3 ``[blocks, kv_heads, 32, 64]``;
    ``table`` int32 ``[batch, 2, width]`` (K and V block of each page); ``cu_q`` int32
    ``[batch + 1]``; ``kv_lens`` int32 ``[batch]``; ``scale_log2`` and ``scale_out`` fp32 device
    scalars (any tensor whose first element is the value) = the softmax scale times log2(e) and
    the output scale; ``out`` BF16 ``[total_q, heads, 64]``; ``stats`` optional fp32
    ``[total_q, heads, 2]`` (natural-log row max, row sum). ``plan`` from ``plan_context_fmha`` on
    the same lengths. ``trace`` (diagnostic): an int64 buffer of ``plan.num_units *
    TRACE_FIELDS + TRACE_STEP_WORDS`` words (``context_fmha_fmk_kernel``) selects the trace build.
    ``s_stages`` 2 (with ``plan.tile_n`` 32) double-buffers S per instance. No host
    synchronisation: every input is read on the device, in stream order.
    """
    import cuda.bindings.driver as cuda

    heads, kv_heads = q.shape[1], kv_pool.shape[1]
    dev = q.device
    assert stats is None or trace is None
    if exp_f16x2 is None:
        exp_f16x2 = (
            EXP_F16X2
            and bool(l_mma)
            and not ablate_mufu
            and not ex2_emu
            and not locals().get("exp_skip", False)
        )
    compiled = _compiled_kernel(
        dev.index if dev.index is not None else torch.cuda.current_device(),
        heads,
        kv_heads,
        plan.num_inst,
        plan.tile_n,
        stats is not None,
        bool(ablate_mufu),
        int(kv_stage),
        trace is not None,
        int(s_stages),
        int(turn_groups),
        bool(self_issue),
        bool(pair_s),
        bool(tri_s),
        bool(p_smem),
        bool(l_mma),
        bool(dual_mma),
        int(plan.window),
        int(ex2_emu),
        **({"exp_f16x2": True} if exp_f16x2 else {}),
    )
    ws = workspace if workspace is not None else _WORKSPACE
    part_o, part_ml = ws.get(plan.num_slots, plan.num_inst, dev)
    batch = kv_lens.shape[0]
    stats_ptr = stats.data_ptr() if stats is not None else ws.flags.data_ptr()
    if trace is not None:
        stats_ptr = trace.data_ptr()
    compiled(
        q.data_ptr(),
        kv_pool.data_ptr(),
        table.data_ptr(),
        cu_q.data_ptr(),
        kv_lens.data_ptr(),
        out.data_ptr(),
        plan.units.data_ptr(),
        plan.cta_off.data_ptr(),
        part_o.data_ptr(),
        part_ml.data_ptr(),
        stats_ptr,
        scale_log2.data_ptr(),
        scale_out.data_ptr(),
        q.shape[0],
        batch,
        kv_pool.shape[0],
        table.stride(0),
        table.stride(1),
        max(plan.num_units, 1),
        plan.num_ctas,
        cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
    )
    if plan.merge_meta is not None:
        kern = _merge_kernel()
        kern[(plan.merge_meta.shape[0], plan.num_inst)](
            out,
            stats if stats is not None else part_ml,
            part_o,
            part_ml,
            plan.merge_meta,
            plan.merge_slots,
            cu_q,
            plan.max_pieces,
            H=heads,
            NI=plan.num_inst,
            DH=HEAD_DIM,
            MT=M_TILE,
            WRITE_STATS=stats is not None,
            num_warps=8,
        )
    return out
