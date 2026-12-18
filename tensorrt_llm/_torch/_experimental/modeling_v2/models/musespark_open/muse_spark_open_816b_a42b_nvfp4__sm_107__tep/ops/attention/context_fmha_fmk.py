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

Early QK. With ``MUSESPARK_OPEN_FMK_EARLY_QK=1`` in the environment (read once, at import)
every call runs the kernel's ``p_smem`` build: P in shared memory, so the next key tile's QK is
issued as soon as the softmax has read the current S instead of after its P.V. Same MMAs on the
same operand values in the same order, so the output is the same bitwise; the per-tile chain
from P to the next S leaves the softmax warps' critical path.

fp16 exponent. With ``MUSESPARK_OPEN_FMK_EXP_F16X2=1`` (read once, at import) every call runs the
kernel's ``exp_f16x2`` build: the softmax exponent two at a time in fp16
(``ex2.approx.f16x2``), half the exp-unit work per key tile. Numerics differ from the fp32 build
(fp16 arguments and results before the E4M3 rounding of P, fp16 tile sums), so it is a numeric
variant of its own.

Fast build. ``MUSESPARK_OPEN_FMK_FAST=1`` (read once, at import; unset or ``0`` off) makes
every call that leaves the option None run the ``kf`` kernel with pair-shared S buffers
(``pair_s``: K=64 MMAs, P in TMEM, with the exponent build ``EXP_F16X2`` selects; it takes
precedence over ``EARLY_QK`` for those calls, P in shared memory being a build of its own), with
the kernel's lazy O rescale at the threshold ``FAST_LAZY_TAU`` (the softmax reference maximum
moves only when a key tile raises the row maximum by more than that many log2 units, so O and the
row sum are rescaled far less often; P reaches up to 2^(8 + tau) before its E4M3 rounding), and
compiled at DSL optimisation level ``FAST_OPT_LEVEL`` instead of the build's default (2 for the
``kf`` build, else 1; the same instructions on the same values in another schedule). It changes
numerics: the K=64 MMA instruction depth orders the accumulation differently from the sm100 build
of the same exponent, and the lazy rescale moves the rescale points. Off is the reference.

``kf`` build. ``MUSESPARK_OPEN_FMK_KF`` (read once, at import) selects the ``kf`` context FMHA build
(the tensor-core FP8 MMAs at K=64 instruction depth, ``rubin_mma``; compiled at opt-level 2, the
merge at 8 warps) against the sm100 K=32 build above (opt-level 1, the merge at 4 warps):
order-only against each other (maxdiff <= 1e-3). ``1`` selects it, ``0`` the sm100 build; unset,
the ``kf`` build unless ``EARLY_QK`` or ``EXP_F16X2`` asks for a build of the sm100 kernel. ``KF``
selects nothing in this module: it is read by the TEP library (``kernels/fmk_context_fmha``),
which passes the ``kf`` build's arguments on every call under ``KF`` (not under ``FAST``, whose
calls leave the options None). A call that leaves ``kf`` None runs the ``kf`` build only with one
of its schedule options (``pair_s``, ``self_issue``, ``turn_groups``) or under ``FAST``, else the
sm100 build (other callers, e.g. the PP target's stage library, keep the build they ran).

The kernel's other schedule options (``qk_first``, ``p_store_split``, ``poly_exp``) stay at their
defaults unless a call passes them.

Sliding window. ``plan_context_fmha(..., window=W)`` with W > 0 plans sliding-window causal
attention (the row at position p attends keys p - W < j <= p): an item starts at the tile of its
first row's lowest in-window key, its cost is its tile count from there, and a stream-K cut never
falls before the first tile every row of the item attends whole, so every piece holds a key of
every row. ``paged_context_fmha_fmk`` then runs the kernel's sliding-window build
(``plan.window``), which never reads the pages wholly below a unit's window. W = 0 is the
unchanged causal plan and kernel.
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

from tensorrt_llm._torch.retired_env import check_retired_env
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
#: The environment variable that selects the kernel's ``p_smem`` build for every call.
EARLY_QK_ENV = "MUSESPARK_OPEN_FMK_EARLY_QK"
#: Whether calls run the ``p_smem`` build unless a call says otherwise (see the module docstring).
EARLY_QK = os.environ.get(EARLY_QK_ENV, "").strip() == "1"
#: The environment variable that selects the kernel's ``exp_f16x2`` build for every call.
EXP_F16X2_ENV = "MUSESPARK_OPEN_FMK_EXP_F16X2"
#: Whether calls run the ``exp_f16x2`` build unless a call says otherwise.
EXP_F16X2 = os.environ.get(EXP_F16X2_ENV, "").strip() == "1"
#: The environment variable that selects the ``kf`` build (see the module docstring).
KF_ENV = "MUSESPARK_OPEN_FMK_KF"
_KF_RAW = os.environ.get(KF_ENV, "").strip()
#: Whether the TEP library runs the ``kf`` build unless a call says otherwise (see the module
#: docstring).
KF = (_KF_RAW == "1") if _KF_RAW else not (EARLY_QK or EXP_F16X2)
#: The environment variable of the fast build (see the module docstring).
FAST_ENV = "MUSESPARK_OPEN_FMK_FAST"
_FAST_RAW = os.environ.get(FAST_ENV, "").strip()
if _FAST_RAW not in ("", "0", "1"):
    raise ValueError(f"{FAST_ENV} must be 0 or 1, got {_FAST_RAW!r}")
#: Whether calls that leave the options None run the fast build.
FAST = _FAST_RAW == "1"
#: The fast build's lazy rescale threshold (log2 units) and DSL optimisation level.
FAST_LAZY_TAU = 0.75
FAST_OPT_LEVEL = 3
#: Retired switches of this build and what replaced them; a set one raises at import.
RETIRED_ENVS = {
    "MUSESPARK_OPEN_FMK_" + name: f"{FAST_ENV}=1 (the fast build: pair-shared S, lazy rescale, "
    "its opt level; the other schedule options are per-call arguments)"
    for name in (
        "PAIR_S",
        "LAZY_RESCALE",
        "OPT_LEVEL",
        "QK_FIRST",
        "P_STORE_SPLIT",
        "POLY_EXP",
    )
}
check_retired_env(RETIRED_ENVS, context="context FMHA (fmk):")
#: Whether calls that leave ``pair_s`` None run the pair-shared-S ``kf`` build.
PAIR_S = FAST
#: The lazy rescale threshold of calls that leave ``lazy_tau`` None (0.0: off).
LAZY_TAU = FAST_LAZY_TAU if FAST else 0.0
#: The optimisation level of calls that leave ``opt_level`` None (None: the build's default).
OPT_LEVEL = FAST_OPT_LEVEL if FAST else None
#: The QK-first order of ``p_smem`` calls unless a call says otherwise (0: off).
QK_FIRST = 0
#: TMEM P store pieces of calls that leave ``p_store_split`` None.
P_STORE_SPLIT = 1
#: Polynomial exponent words per 8 of calls that leave ``poly_exp`` None (0: off).
POLY_EXP = 0
#: The environment variable of the two-MMA-warp build (``mma2`` of the kernel, a pair-shared-S
#: build only; unset or ``0`` off): 1 / 2 one MMA warp per S pair, 3 / 4 one MMA warp for the
#: QKs and one for the P.Vs and row sums (the second warp on warp ``4 num_inst + 2`` / ``+ 3``).
MMA2_ENV = "MUSESPARK_OPEN_FMK_MMA2"
_MMA2_RAW = os.environ.get(MMA2_ENV, "").strip()
if _MMA2_RAW not in ("", "0", "1", "2", "3", "4"):
    raise ValueError(f"{MMA2_ENV} must be one of 0-4, got {_MMA2_RAW!r}")
#: The two-MMA-warp build of calls that leave ``mma2`` None (where it applies; 0 off).
MMA2 = int(_MMA2_RAW or 0)
#: The optimisation level of calls that take ``mma2`` 3 / 4 from ``MMA2`` and leave ``opt_level``
#: None.
MMA2_SPLIT_OPT_LEVEL = 2


def build_note() -> str:
    """The builds the knobs select, for install log lines."""
    note = f"early QK {'on' if EARLY_QK else 'off'}, fp16 exponent {'on' if EXP_F16X2 else 'off'}"
    if QK_FIRST:
        note += f", QK first {QK_FIRST}"
    if PAIR_S:
        note += ", pair-shared S (kf) on"
    if LAZY_TAU:
        note += f", lazy rescale tau {LAZY_TAU:g}"
    if OPT_LEVEL is not None:
        note += f", opt-level {OPT_LEVEL}"
    if P_STORE_SPLIT > 1:
        note += f", P store split {P_STORE_SPLIT}"
    if POLY_EXP:
        note += f", polynomial exponent {POLY_EXP}/8"
    note += ", row sum on the tensor core"
    if MMA2:
        note += f", two MMA warps ({'per S pair' if MMA2 <= 2 else 'QK / P.V, opt-level 2'})"
    note += ", window calls take key tiles diagonal first"
    note += ", one-load S + deferred P publish + lean step"
    return note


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
    """Key tiles of an item (from its first tile)."""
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
            # past the first tile every row of the item attends whole (t_lof; 0 without window).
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
    window: int = 0,
) -> FmkPlan:
    """The work units of one context call; see the module docstring (``window`` > 0: the
    sliding-window plan).

    The plan's int32 arrays reach ``device`` in one copy: from pinned host memory without a
    host wait when ``device`` is a CUDA device (the copy is ordered on the current stream, so a
    kernel launched after this call on that stream reads it), synchronously otherwise.
    """
    items = _items(q_lens, kv_lens, num_heads, num_kv_heads, num_inst, tile_n, window)
    items.sort(key=lambda it: -_cost(it))
    per_cta, loads, pieces, num_slots = _lpt(items, num_ctas, item_overhead)
    total = sum(_cost(it) + item_overhead for it in items)
    ideal = total / max(num_ctas, 1)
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
    units = []
    cta_off = [0]
    for k in range(num_ctas):
        units.extend(per_cta[k])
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
        section(0)[: len(units) * UNIT_FIELDS].reshape(len(units), UNIT_FIELDS)[:, :7] = np.asarray(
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
    p_smem: bool = False,
    exp_f16x2: bool = False,
    rubin_mma: bool = False,
    qk_first: int = 0,
    ablate_rescale: bool = False,
    opt_level: Optional[int] = None,
    lazy_tau: float = 0.0,
    p_store_split: int = 1,
    poly_exp: int = 0,
    ablate_sum: bool = False,
    sum_mma: bool = False,
    ablate_softmax: bool = False,
    mma2: int = 0,
    window: int = 0,
    diag_first: bool = False,
    qk_a_tmem: int = 0,
    diag_skip: int = 0,
    s_ld: int = 0,
    p_defer: bool = False,
    lean_step: bool = False,
    diag_own: bool = False,
    diag_dup: bool = False,
    diag_kv2: bool = False,
):
    """The compiled kernel of one build on one device (every size is a runtime argument)."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from . import context_fmha_fmk_kernel as fk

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
        write_stats=write_stats,
        ablate_mufu=ablate_mufu,
        trace=trace,
        p_smem=p_smem,
        exp_f16x2=exp_f16x2,
        rubin_mma=rubin_mma,
        qk_first=qk_first,
        ablate_rescale=ablate_rescale,
        lazy_tau=lazy_tau,
        p_store_split=p_store_split,
        poly_exp=poly_exp,
        ablate_sum=ablate_sum,
        sum_mma=sum_mma,
        ablate_softmax=ablate_softmax,
        mma2=mma2,
        window=window,
        diag_first=diag_first,
        qk_a_tmem=qk_a_tmem,
        diag_skip=diag_skip,
        s_ld=s_ld,
        p_defer=p_defer,
        lean_step=lean_step,
        diag_own=diag_own,
        diag_dup=diag_dup,
        diag_kv2=diag_kv2,
    )
    if opt_level is None:
        opt_level = 2 if rubin_mma else 1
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
            # The build's optimisation level: 1, or 2 for the ``kf`` build (``rubin_mma``), unless
            # the call passes ``opt_level`` (``OPT_LEVEL`` under the fast build).
            options=f"--enable-tvm-ffi --opt-level={opt_level}",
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

    def reserve(self, slots: int, num_inst: int, device) -> None:
        self.get(slots, num_inst, device)

    def get(self, slots: int, num_inst: int, device):
        need = max(slots, 1) * num_inst * M_TILE
        if self.part_o is None or self.part_o.numel() < need * HEAD_DIM:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("FmkWorkspace: the workspace must be reserved before capture")
            self.part_o = torch.empty(need * HEAD_DIM, dtype=torch.float32, device=device)
            self.part_ml = torch.empty(need * 2, dtype=torch.float32, device=device)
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
    pair_s: Optional[bool] = None,
    p_smem: Optional[bool] = None,
    exp_f16x2: Optional[bool] = None,
    kf: Optional[bool] = None,
    qk_first: Optional[int] = None,
    ablate_rescale: bool = False,
    opt_level: Optional[int] = None,
    lazy_tau: Optional[float] = None,
    p_store_split: Optional[int] = None,
    poly_exp: Optional[int] = None,
    ablate_sum: bool = False,
    sum_mma: Optional[bool] = None,
    ablate_softmax: bool = False,
    mma2: Optional[int] = None,
    diag_first: Optional[bool] = None,
    qk_a_tmem: int = 0,
    diag_skip: int = 0,
    s_ld: Optional[int] = None,
    p_defer: Optional[bool] = None,
    lean_step: Optional[bool] = None,
    diag_own: bool = False,
    diag_dup: bool = False,
    diag_kv2: bool = False,
) -> torch.Tensor:
    """Causal (bottom-right) attention of the packed new rows ``q`` over their paged contexts
    (``plan.window`` > 0: sliding-window causal, the row at position p attends keys
    p - window < j <= p; pages wholly below a unit's window are never read).

    ``q`` E4M3 ``[total_q, heads, 64]``; ``kv_pool`` E4M3 ``[blocks, kv_heads, 32, 64]``;
    ``table`` int32 ``[batch, 2, width]`` (K and V block of each page); ``cu_q`` int32
    ``[batch + 1]``; ``kv_lens`` int32 ``[batch]``; ``scale_log2`` and ``scale_out`` fp32 device
    scalars (any tensor whose first element is the value) = the softmax scale times log2(e) and
    the output scale; ``out`` BF16 ``[total_q, heads, 64]``; ``stats`` optional fp32
    ``[total_q, heads, 2]`` (natural-log row max, row sum). ``plan`` from ``plan_context_fmha`` on
    the same lengths. ``trace`` (diagnostic): an int64 buffer of ``plan.num_units *
    TRACE_FIELDS + TRACE_STEP_WORDS`` words (``context_fmha_fmk_kernel``) selects the trace build.
    ``s_stages`` 2 (with ``plan.tile_n`` 32) double-buffers S per instance. ``p_smem`` selects the
    kernel's build with P in shared memory (``EARLY_QK`` when None; one S stage only), ``exp_f16x2``
    the build with the fp16 exponent (``EXP_F16X2`` when None; not with ``ablate_mufu``). ``kf``
    the ``kf`` build (``rubin_mma`` MMAs, opt-level 2, 8-warp merge; when None: on with ``pair_s``,
    ``self_issue`` or ``turn_groups`` > 1, else off). ``turn_groups`` / ``self_issue`` /
    ``pair_s``: the ``kf`` kernel's schedule options (``context_fmha_fmk_kernel``; ``pair_s`` None:
    ``PAIR_S``, which also turns ``p_smem`` None into off and ``kf`` None into on). ``qk_first`` the
    ``p_smem`` build's MMA order (``QK_FIRST`` when None; ignored without ``p_smem``).
    ``ablate_rescale`` (diagnostic, wrong values) never rescales O. ``opt_level`` overrides the
    compile optimisation level (None: ``OPT_LEVEL``, else 2 for the ``kf`` build, else 1).
    ``lazy_tau`` the lazy O rescale threshold (None: ``LAZY_TAU``; 0 off), ``p_store_split`` the
    TMEM P store pieces (None: ``P_STORE_SPLIT`` where P is in TMEM, else 1), ``poly_exp`` the
    polynomial exponent words per 8 (None: ``POLY_EXP`` with ``exp_f16x2``, else 0). ``sum_mma``
    the row sum on the tensor core (None: on for a ``pair_s`` ``exp_f16x2`` call without
    ``ablate_sum``). ``mma2`` the two-MMA-warp build of a ``pair_s`` call (None: ``MMA2``).
    ``qk_a_tmem`` (diagnostic, wrong values; pair-shared-S builds with P in
    TMEM only): 1 QK A operand from TMEM, 2 no QK MMA; ``diag_skip`` (diagnostic, wrong values)
    the step-attribution bit mask; ``s_ld`` the form of the softmax's S load (bitwise equal;
    ``context_fmha_fmk_kernel``); ``p_defer`` the deferred P publish (bitwise equal; pair-shared-S
    builds with P in TMEM only). ``s_ld`` / ``p_defer`` None: 1 / True where the build allows it,
    else 0 / False. ``lean_step`` the softmax step's shorter scalar path (bitwise equal;
    ``context_fmha_fmk_kernel``; None: on where the build allows it, else off). ``diag_own`` (diagnostic, wrong
    values; pair-shared-S builds): every QK waits
    for its own instance's previous S load instead of the pair partner's. ``diag_dup``
    (diagnostic, wrong values): two softmax passes per barrier round. ``diag_first`` a
    sliding-window call's key tiles from the causal diagonal down (None: on; not bitwise equal;
    only with the pair-shared-S schedule without ``p_smem`` / ``self_issue`` / trace, else off).
    No host
    synchronisation: every input is read on the device, in stream order.
    """
    import cuda.bindings.driver as cuda

    heads, kv_heads = q.shape[1], kv_pool.shape[1]
    dev = q.device
    assert stats is None or trace is None
    pair_s_knob = pair_s is None and PAIR_S
    pair_s = bool(PAIR_S if pair_s is None else pair_s)
    if p_smem is None:
        p_smem = EARLY_QK and int(s_stages) == 1 and not pair_s_knob
    if exp_f16x2 is None:
        exp_f16x2 = EXP_F16X2 and not ablate_mufu
    if kf is None:
        kf = pair_s_knob or (
            bool(pair_s or self_issue or int(turn_groups) > 1) and not p_smem and not exp_f16x2
        )
    if qk_first is None:
        qk_first = QK_FIRST
    qk_first = int(qk_first) if p_smem else 0
    opt_level_given = opt_level is not None
    if opt_level is None:
        opt_level = OPT_LEVEL
    if lazy_tau is None:
        lazy_tau = 0.0 if ablate_rescale else LAZY_TAU
    if mma2 is None:
        mma2 = MMA2 if pair_s and not p_smem else 0
        if mma2 >= 3 and not opt_level_given:
            # The QK / P.V split build is faster at opt-level 2 than at the fast build's 3.
            opt_level = MMA2_SPLIT_OPT_LEVEL
    if p_store_split is None:
        p_store_split = 1 if (p_smem or self_issue) else P_STORE_SPLIT
    if poly_exp is None:
        poly_exp = POLY_EXP if exp_f16x2 else 0
    if sum_mma is None:
        sum_mma = pair_s and exp_f16x2 and not ablate_sum
    if diag_first is None:
        diag_first = True
    # The reverse tile walk is built for the served pair-shared-S schedule only.
    diag_first = (
        bool(diag_first)
        and int(plan.window) > 0
        and pair_s
        and not p_smem
        and not self_issue
        and int(s_stages) == 1
        and trace is None
    )
    # The one-load S and deferred P publish apply to the pair-shared-S schedule with P in TMEM.
    defer_ok = (
        pair_s
        and not p_smem
        and not self_issue
        and int(s_stages) == 1
        and trace is None
        and int(plan.tile_n) == 64
    )
    if p_defer is None:
        p_defer = defer_ok
    if s_ld is None:
        s_ld = 1 if defer_ok else 0
    if lean_step is None:
        lean_step = defer_ok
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
        bool(p_smem),
        bool(exp_f16x2),
        bool(kf),
        qk_first,
        bool(ablate_rescale),
        None if opt_level is None else int(opt_level),
        float(lazy_tau),
        int(p_store_split),
        int(poly_exp),
        bool(ablate_sum),
        bool(sum_mma),
        bool(ablate_softmax),
        int(mma2),
        int(plan.window),
        diag_first,
        int(qk_a_tmem),
        int(diag_skip),
        int(s_ld),
        bool(p_defer),
        bool(lean_step),
        bool(diag_own),
        bool(diag_dup),
        bool(diag_kv2),
    )
    ws = workspace if workspace is not None else _WORKSPACE
    part_o, part_ml = ws.get(plan.num_slots, plan.num_inst, dev)
    batch = kv_lens.shape[0]
    stats_ptr = stats.data_ptr() if stats is not None else part_ml.data_ptr()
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
            # The ``kf`` build's merge runs at 8 warps, the sm100 build's at 4.
            num_warps=8 if kf else 4,
        )
    return out
