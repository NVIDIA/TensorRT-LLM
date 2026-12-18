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
#
# Vendored from an earlier GB300 development branch,
# tensorrt_llm/_torch/attention/backends/fmha/multi_instance_context.py (sha256 of that file
# ed4f42bf6f38a81ccdae1da8c5d3077ab52404a5fbc3dc4cdb0a7ff3dbcb80bf). Kept: the planner (``_lpt`` and ``_stream_k``
# verbatim; ``plan_context_fmha`` makes the same plan with less host work: the items built and sorted with numpy, the
# LPT loads first and its unit lists only where LPT is kept, the unit table packed with numpy), the compiled-kernel
# cache (the served build only: no trace / ablation options), the merge kernel, the workspace and the launch. Dropped:
# the original serving integration (its environment switch and ``maybe_run_context`` around flashinfer's context call);
# this target routes the kernel itself (``kernels/context_mi_fmha``).
"""Host side of the multi-instance paged context FMHA (``cute_kernel``).

``plan_context_fmha`` turns the call's per-request query and key lengths into the kernel's work units and per-CTA unit
ranges; ``paged_context_fmha_multi_instance`` runs the kernel on a plan and, when the plan cut a unit's key range,
merges the partial results.

Planning. An item is 128 query rows of one request times ``num_inst`` heads of one KV group over the
request's key tiles up to the item's last row. Its cost is its tile count plus a per-item overhead (``ITEM_OVERHEAD``;
a piece of a cut item ``PIECE_OVERHEAD``). With ``split=True`` the items, longest first, are laid end to end and cut
into ``num_ctas`` equal shares of the total cost (stream-K): a CTA's share is a list of whole items plus at most a head
and a tail piece of items it shares with its neighbours; a cut is placed only before an item's first masked tile, so the
masked tiles of an item are always in its last piece. Pieces write ``O / l`` and ``(m, l)`` to a workspace; ``merge``
combines the pieces of every cut item. A share is at least two minimum pieces plus the overhead (a small call uses fewer
CTAs), and the split is kept only when its busiest CTA has less work than with whole items assigned longest first to
the CTA with the least work (LPT).

Numerics are the kernel's (``cute_kernel``); the merge weights every piece by ``l * 2^(m - max m)`` in fp32 and rounds
the merged row to BF16 once.
"""

from __future__ import annotations

import functools
import heapq
import itertools
import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

#: Head width, tokens per page and query rows per instance the kernel is built for.
HEAD_DIM = 64
PAGE = 32
M_TILE = 128
UNIT_FIELDS = 8
#: Planner cost of a unit beyond its key tiles, in key tiles: a whole item and a piece of a cut item (the original fit).
ITEM_OVERHEAD = 8.0
PIECE_OVERHEAD = 13.0
#: Query instances per CTA, key tile and K / V ring depth of the served build (the original serving choice).
NUM_INST = 4
TILE_N = 64
KV_STAGE = 12


@dataclass
class MultiInstancePlan:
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


def _item_arrays(q_lens, kv_lens, num_heads, num_inst, tile_n, kept_groups=None):
    """The items' ``(b, m, hg, t_end, first_masked)`` columns (int64) in (request, 128-row block, head group) order: the
    original nested loops, computed per request with numpy; None without items. ``kept_groups`` (A+): per request
    the number of leading head groups planned (a ``ctx_head_split`` owner's split request keeps only its KV heads
    0 .. K - 1, i.e. head groups 0 .. 2K - 1); None plans every group of every request."""
    all_groups = num_heads // num_inst
    cols = []
    for b, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        groups = all_groups if kept_groups is None else int(kept_groups[b])
        ql, kl = int(ql), int(kl)
        if ql <= 0 or kl <= 0:
            continue
        off = kl - ql
        last_tile_req = (kl - 1) // tile_n
        m = np.arange(-(-ql // M_TILE), dtype=np.int64)
        t_end = np.minimum(last_tile_req, (off + m * M_TILE + M_TILE - 1) // tile_n) + 1
        first_masked = np.minimum((off + m * M_TILE + 1) // tile_n, t_end)
        cols.append(
            (
                np.full(len(m) * groups, b, dtype=np.int64),
                np.repeat(m, groups),
                np.tile(np.arange(groups, dtype=np.int64), len(m)),
                np.repeat(t_end, groups),
                np.repeat(first_masked, groups),
            )
        )
    if not cols:
        return None
    return tuple(np.concatenate([c[i] for c in cols]) for i in range(5))


def _items(q_lens, kv_lens, num_heads, num_kv_heads, num_inst, tile_n, kept_groups=None):
    """The items ``(b, m, hg, t_end, first_masked)`` as the original ``_items`` lists them (``kept_groups``: as
    ``_item_arrays``)."""
    arrays = _item_arrays(q_lens, kv_lens, num_heads, num_inst, tile_n, kept_groups)
    return [] if arrays is None else list(zip(*(a.tolist() for a in arrays)))


def _lpt_loads(t_ends, num_ctas, item_overhead):
    """``_lpt``'s per-CTA loads alone (the same heap order: a CTA's ``(load, index)`` is unique, so every pop takes the
    same CTA as ``_lpt``'s)."""
    loads = [0.0] * num_ctas
    heap = [(0.0, k) for k in range(num_ctas)]
    for t_end in t_ends:
        load, k = heap[0]
        load += t_end + item_overhead
        loads[k] = load
        heapq.heapreplace(heap, (load, k))
    return loads


def _lpt(items, num_ctas, item_overhead):
    """Whole items, longest first, each to the CTA with the least work."""
    per_cta = [[] for _ in range(num_ctas)]
    loads = [0.0] * num_ctas
    heap = [(0.0, k) for k in range(num_ctas)]
    for it in items:
        load, k = heapq.heappop(heap)
        per_cta[k].append((it[0], it[1], it[2], 0, it[3], 0, 0))
        load += it[3] + item_overhead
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
    for idx, (b, m, hg, t_end, fm) in enumerate(items):
        a = 0
        while a < t_end:
            cap = share * (k + 1) - filled
            need = (t_end - a) + (item_overhead if a == 0 else piece_overhead)
            if need <= cap + 0.5 or k == num_ctas - 1:
                if a == 0:
                    per_cta[k].append((b, m, hg, 0, t_end, 0, 0))
                else:
                    per_cta[k].append((b, m, hg, a, t_end, 1, num_slots))
                    pieces[idx].append(num_slots)
                    num_slots += 1
                filled += need
                loads[k] += need
                break
            x = int(math.floor(cap - piece_overhead))
            x = min(x, fm - a)
            if x < min_piece or t_end - (a + x) < min_piece:
                if cap < (t_end - a) / 2 + piece_overhead and k < num_ctas - 1:
                    # Too little room left here for a useful piece: close this CTA.
                    filled = share * (k + 1)
                    k += 1
                    continue
                # The piece cannot be cut usefully: the CTA takes the rest whole.
                if a == 0:
                    per_cta[k].append((b, m, hg, 0, t_end, 0, 0))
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
    num_heads: int,
    num_kv_heads: int,
    num_inst: int = NUM_INST,
    tile_n: int = TILE_N,
    split: bool = True,
    item_overhead: float = ITEM_OVERHEAD,
    piece_overhead: float = PIECE_OVERHEAD,
    min_piece: int = 16,
    device: Optional[torch.device] = None,
    kept_groups: Optional[Sequence[int]] = None,
) -> MultiInstancePlan:
    """The work units of one context call; see the module docstring.

    The plan's int32 arrays reach ``device`` in one copy: from pinned host memory without a host wait when ``device``
    is a CUDA device (the copy is ordered on the current stream, so a kernel launched after this call on that stream
    reads it), synchronously otherwise.
    """
    arrays = _item_arrays(q_lens, kv_lens, num_heads, num_inst, tile_n, kept_groups)
    if arrays is None:
        items, t_sorted = [], []
    else:
        order = np.argsort(
            -arrays[3], kind="stable"
        )  # longest first, ties in item order (the original stable sort)
        columns = [a[order].tolist() for a in arrays]
        items = list(zip(*columns))
        t_sorted = columns[3]
    loads = _lpt_loads(t_sorted, num_ctas, item_overhead) if items else [0.0] * num_ctas
    # every cost is an integer number of tiles plus 8: the sum is exact in any order (the original generator sum)
    total = float(sum(t_sorted)) + item_overhead * len(items) if items else 0
    ideal = total / max(num_ctas, 1)
    per_cta = None
    if split and items:
        # A cut turns one whole item into two pieces; a stream-K split makes at most num_ctas - 1 cuts. A share below
        # two minimum pieces would close every CTA without a cut (the last CTA would take the rest), so small calls
        # use fewer CTAs.
        per_cut = max(2.0 * piece_overhead - item_overhead, 0.0)
        share = (total + per_cut * (num_ctas - 1)) / max(num_ctas, 1)
        share = max(share, 2.0 * min_piece + piece_overhead)
        sk = _stream_k(items, num_ctas, share, item_overhead, piece_overhead, min_piece)
        if max(sk[1]) < max(loads):
            per_cta, loads, pieces, num_slots = sk
    if per_cta is None:
        per_cta, loads, pieces, num_slots = _lpt(items, num_ctas, item_overhead)
    counts = [len(c) for c in per_cta]
    num_listed = sum(counts)
    cta_off = [0] + list(itertools.accumulate(counts))
    flat = np.fromiter(
        itertools.chain.from_iterable(itertools.chain.from_iterable(per_cta)),
        dtype=np.int64,
        count=7 * num_listed,
    )
    num_units = max(num_listed, 1)
    merges = [(items[i][0], items[i][1], items[i][2], s) for i, s in pieces.items()]
    max_pieces = max((len(s) for *_, s in merges), default=0)
    # One int32 buffer: units [num_units, 8], cta_off [num_ctas + 1], then (when items were cut) merge_meta
    # [merges, 4] and merge_slots [merges, max_pieces]; every section starts at a 16-byte boundary.
    lengths = [num_units * UNIT_FIELDS, num_ctas + 1, 4 * len(merges), max_pieces * len(merges)]
    sizes = [-(-n // 4) * 4 for n in lengths]
    starts = np.cumsum([0] + sizes[:-1]).tolist()
    host = np.zeros(sum(sizes), dtype=np.int32)

    def section(i):
        return host[starts[i] : starts[i] + lengths[i]]

    if num_listed:
        section(0)[: num_listed * UNIT_FIELDS].reshape(num_listed, UNIT_FIELDS)[:, :7] = (
            flat.reshape(num_listed, 7)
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
        from tensorrt_llm._utils import maybe_pin_memory

        buf = maybe_pin_memory(buf).to(dev, non_blocking=True)
    else:
        buf = buf.to(dev)
    views = [buf[s : s + n] for s, n in zip(starts, lengths)]
    return MultiInstancePlan(
        units=views[0].view(num_units, UNIT_FIELDS),
        cta_off=views[1],
        num_units=num_listed,
        num_ctas=num_ctas,
        num_slots=num_slots,
        merge_meta=views[2].view(len(merges), 4) if merges else None,
        merge_slots=views[3].view(len(merges), max_pieces) if merges else None,
        max_pieces=max_pieces,
        num_inst=num_inst,
        tile_n=tile_n,
        makespan=max(loads) if loads else 0.0,
        ideal=ideal,
    )


@functools.lru_cache(maxsize=8)
def compiled_kernel(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    num_inst: int = NUM_INST,
    tile_n: int = TILE_N,
    kv_stage: int = KV_STAGE,
):
    """The compiled kernel of the served build on one device (every size is a runtime argument)."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from . import cute_kernel

    kernel = cute_kernel.MultiInstancePagedContextFmha(
        num_heads, num_kv_heads, num_inst=num_inst, tile_n=tile_n, kv_stage=kv_stage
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
            # Opt-level 1: level 3 (the DSL default) made the GB300 prototype 25-30 % slower (per the original note).
            options="--enable-tvm-ffi --opt-level=1",
        )


_MERGE_KERNEL = None
#: The merge launch's Triton specialization keys seen in this process (``merge_key``), the warm-up's included.
_MERGE_KEYS: set = set()
#: Set by ``mark_merge_warm`` after the lever's warm-up launched the merge kernel; from then on a new key is a JIT
#: compile inside a served step: logged as a WARNING and counted in
#: ``MERGE_COMPILES_AFTER_WARM``.
_MERGE_WARM = False
MERGE_COMPILES_AFTER_WARM = 0


def merge_key(
    out: torch.Tensor,
    part_o: torch.Tensor,
    part_ml: torch.Tensor,
    plan: "MultiInstancePlan",
    cu_q: torch.Tensor,
    heads: int,
) -> tuple:
    """The Triton specialization key of a merge launch (``_merge_kernel``'s signature): every pointer argument's dtype
    and 16-byte alignment (Triton's divisibility specialization), the constexprs H / NI / DH / MT / WRITE_STATS and
    num_warps; ``maxp``, the only integer argument, is ``do_not_specialize``. Reachable values on the served path: H =
    128 (whole 16-KV-head calls and, under A+, an owner's kept-head plan) and H = 16 (A+ helper shares, warmed by
    ``warm_up_helper``), NI = NUM_INST, DH / MT / WRITE_STATS / num_warps literals; dtypes fixed by construction;
    alignment: the workspace and a plan's buffer are fresh allocations with 16-byte-aligned sections, ``cu_q`` is the
    offset-0 view of a fresh buffer, an ``out`` row is 16 KiB (a helper share's O slot: 4 KiB-aligned,
    ``head_split.sink``), so any row offset keeps its base's alignment. Two keys are reachable (one per H);
    ``note_merge_key`` catches any other (e.g. a byte-offset output view)."""
    static = getattr(plan, "_merge_key_static", None)
    if static is None:  # per plan: the workspace is reserved once, a plan's buffers are fixed
        static = tuple(
            (str(t.dtype), t.data_ptr() % 16 == 0)
            for t in (part_ml, part_o, part_ml, plan.merge_meta, plan.merge_slots)
        )
        object.__setattr__(plan, "_merge_key_static", static)
    return (
        ((str(out.dtype), out.data_ptr() % 16 == 0),)
        + static
        + (
            (str(cu_q.dtype), cu_q.data_ptr() % 16 == 0),
            heads,
            plan.num_inst,
            HEAD_DIM,
            M_TILE,
            False,
            4,
        )
    )


def note_merge_key(key: tuple) -> None:
    """Record a merge launch's specialization key; a key first seen after ``mark_merge_warm`` is logged once as a
    WARNING."""
    global MERGE_COMPILES_AFTER_WARM
    if key in _MERGE_KEYS:
        return
    _MERGE_KEYS.add(key)
    if _MERGE_WARM:
        MERGE_COMPILES_AFTER_WARM += 1
        from tensorrt_llm.logger import logger

        logger.warning(
            f"context_mi_fmha: the merge kernel compiles a new Triton specialization inside a served call "
            f"(not covered by the warm-up): {key}"
        )


def mark_merge_warm() -> None:
    """Called by the lever's warm-up once its split call launched the merge kernel."""
    global _MERGE_WARM
    _MERGE_WARM = True


def _merge_kernel():
    global _MERGE_KERNEL
    if _MERGE_KERNEL is not None:
        return _MERGE_KERNEL
    import triton
    import triton.language as tl

    # ``maxp`` (the row stride of the slot table) is a runtime value, unspecialised, so one compiled kernel serves
    # every plan.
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
            # natural-log max of the scaled scores and the row sum without the 448 (2^P_PRESCALE_LOG2) pre-scale
            tl.store(stats_ptr + dst * 2, mx * 0.6931471805599453, mask=ok)
            tl.store(stats_ptr + dst * 2 + 1, den * 0.002232142857142857, mask=ok)

    _MERGE_KERNEL = _merge
    return _MERGE_KERNEL


def max_slots(num_ctas: int) -> int:
    """The most workspace slots a split plan over ``num_ctas`` CTAs uses: each of its at most ``num_ctas - 1`` cuts
    adds at most two pieces."""
    return 2 * max(num_ctas - 1, 1)


class MultiInstanceWorkspace:
    """Partial-result buffers, sized once for any plan over a grid (``reserve``, outside any capture)."""

    def __init__(self):
        self.part_o = None
        self.part_ml = None

    def reserve(self, slots: int, num_inst: int, device) -> None:
        need = max(slots, 1) * num_inst * M_TILE
        if self.part_o is None or self.part_o.numel() < need * HEAD_DIM:
            self.part_o = torch.empty(need * HEAD_DIM, dtype=torch.float32, device=device)
            self.part_ml = torch.empty(need * 2, dtype=torch.float32, device=device)

    @property
    def nbytes(self) -> int:
        if self.part_o is None:
            return 0
        return (self.part_o.numel() + self.part_ml.numel()) * 4


def paged_context_fmha_multi_instance(
    q: torch.Tensor,
    kv_pool: torch.Tensor,
    table: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    plan: MultiInstancePlan,
    scale_log2: torch.Tensor,
    scale_out: torch.Tensor,
    out: torch.Tensor,
    workspace: MultiInstanceWorkspace,
) -> torch.Tensor:
    """Causal (bottom-right) attention of the packed new rows ``q`` over their paged contexts.

    ``q`` E4M3 ``[total_q, heads, 64]``; ``kv_pool`` E4M3 ``[blocks, kv_heads, 32, 64]``; ``table`` int32
    ``[batch, 2, width]`` (K and V block of each page); ``cu_q`` int32 ``[batch + 1]``; ``kv_lens`` int32 ``[batch]``;
    ``scale_log2`` and ``scale_out`` fp32 device scalars (the context preprocess's BMM1 scale's second entry and its
    BMM2 scale); ``out`` BF16 ``[total_q, heads, 64]``; ``plan`` from ``plan_context_fmha`` on the same lengths;
    ``workspace`` reserved for the plan's grid. No host synchronisation: every input is read on the device, in stream
    order.
    """
    import cuda.bindings.driver as cuda

    heads, kv_heads = q.shape[1], kv_pool.shape[1]
    dev = q.device
    compiled = compiled_kernel(
        dev.index if dev.index is not None else torch.cuda.current_device(),
        heads,
        kv_heads,
        plan.num_inst,
        plan.tile_n,
    )
    if plan.num_slots and (
        workspace.part_o is None
        or workspace.part_o.numel() < plan.num_slots * plan.num_inst * M_TILE * HEAD_DIM
    ):
        raise RuntimeError(
            "context_mi_fmha: the workspace is smaller than the plan's partials (reserve it first)"
        )
    part_o, part_ml = workspace.part_o, workspace.part_ml
    batch = kv_lens.shape[0]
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
        part_ml.data_ptr(),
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
        note_merge_key(merge_key(out, part_o, part_ml, plan, cu_q, heads))
        _merge_kernel()[(plan.merge_meta.shape[0], plan.num_inst)](
            out,
            part_ml,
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
            WRITE_STATS=False,
            num_warps=4,
        )
    return out
