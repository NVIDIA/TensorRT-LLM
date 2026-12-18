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
"""Host side of the sm_103 multi-instance paged context FMHA (``multi_instance_context_kernel``).

``plan_context_fmha`` turns the step's per-request query and key lengths into the kernel's work
units and per-CTA unit ranges; ``paged_context_fmha_multi_instance`` runs the kernel on a plan and, when the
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

Numerics are the kernel's (see ``multi_instance_context_kernel``); the merge weights every piece by
``l * 2^(m - max m)`` in fp32 and rounds the merged row to BF16 once.
"""

from __future__ import annotations

import functools
import heapq
import math
import os
import time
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
#: Fitted to a per-unit trace of the kernel (short units cost about
#: 7.6 and 13 tiles beyond their tile count; deep units amortise either).
ITEM_OVERHEAD = 8.0
PIECE_OVERHEAD = 13.0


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


def _items(q_lens, kv_lens, num_heads, num_kv_heads, num_inst, tile_n):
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
            for hg in range(groups):
                items.append((b, m, hg, t_end, min(first_masked, t_end)))
    return items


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
    num_heads: int = 32,
    num_kv_heads: int = 4,
    num_inst: int = 4,
    tile_n: int = 64,
    split: bool = True,
    item_overhead: float = ITEM_OVERHEAD,
    piece_overhead: float = PIECE_OVERHEAD,
    min_piece: int = 16,
    device: Optional[torch.device] = None,
) -> MultiInstancePlan:
    """The work units of one context call; see the module docstring.

    The plan's int32 arrays reach ``device`` in one copy: from pinned host memory without a
    host wait when ``device`` is a CUDA device (the copy is ordered on the current stream, so a
    kernel launched after this call on that stream reads it), synchronously otherwise.
    """
    items = _items(q_lens, kv_lens, num_heads, num_kv_heads, num_inst, tile_n)
    items.sort(key=lambda it: -it[3])
    per_cta, loads, pieces, num_slots = _lpt(items, num_ctas, item_overhead)
    total = sum(it[3] + item_overhead for it in items)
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
    return MultiInstancePlan(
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
    p_sep: bool = False,
    rescale_tau: float = 0.0,
    ex2_emu_every: int = 0,
    ablate_p_in_o: bool = False,
    ablate_rescale: bool = False,
    rescale_cols: int = 16,
    p_smem: bool = False,
    p_smem_late: bool = False,
    dyn_issue: bool = False,
    qk_split: bool = False,
    alpha_skip: bool = False,
    lean_sync: bool = False,
    pv_split: bool = False,
    pv_lag: int = 0,
    pv_noearly: bool = False,
    raw_mma: bool = False,
    sm_peel: bool = False,
):
    """The compiled kernel of one build on one device (every size is a runtime argument)."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from . import multi_instance_context_kernel as fk

    kernel = fk.MultiInstancePagedContextFmha(
        num_heads,
        num_kv_heads,
        num_inst=num_inst,
        tile_n=tile_n,
        kv_stage=kv_stage,
        s_stages=s_stages,
        write_stats=write_stats,
        ablate_mufu=ablate_mufu,
        trace=trace,
        p_sep=p_sep,
        rescale_tau=rescale_tau,
        ex2_emu_every=ex2_emu_every,
        ablate_p_in_o=ablate_p_in_o,
        ablate_rescale=ablate_rescale,
        rescale_cols=rescale_cols,
        p_smem=p_smem,
        p_smem_late=p_smem_late,
        dyn_issue=dyn_issue,
        qk_split=qk_split,
        alpha_skip=alpha_skip,
        lean_sync=lean_sync,
        pv_split=pv_split,
        pv_lag=pv_lag,
        pv_noearly=pv_noearly,
        raw_mma=raw_mma,
        sm_peel=sm_peel,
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
            # Opt-level 1: level 3 (the DSL default) made the GB300 prototype 25-30 % slower.
            options="--enable-tvm-ffi --opt-level=1",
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


class MultiInstanceWorkspace:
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
                raise RuntimeError(
                    "MultiInstanceWorkspace: the workspace must be reserved before capture"
                )
            self.part_o = torch.empty(need * HEAD_DIM, dtype=torch.float32, device=device)
            self.part_ml = torch.empty(need * 2, dtype=torch.float32, device=device)
        return self.part_o, self.part_ml

    @property
    def nbytes(self) -> int:
        if self.part_o is None:
            return 0
        return (self.part_o.numel() + self.part_ml.numel()) * 4


_WORKSPACE = MultiInstanceWorkspace()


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
    *,
    stats: Optional[torch.Tensor] = None,
    ablate_mufu: bool = False,
    kv_stage: int = 12,
    workspace: Optional[MultiInstanceWorkspace] = None,
    trace: Optional[torch.Tensor] = None,
    s_stages: int = 1,
    p_sep: bool = False,
    rescale_tau: float = 0.0,
    ex2_emu_every: int = 0,
    ablate_p_in_o: bool = False,
    ablate_rescale: bool = False,
    rescale_cols: int = 16,
    p_smem: Optional[bool] = None,
    p_smem_late: bool = False,
    dyn_issue: Optional[bool] = None,
    qk_split: Optional[bool] = None,
    alpha_skip: Optional[bool] = None,
    lean_sync: Optional[bool] = None,
    pv_split: Optional[bool] = None,
    pv_lag: int = 0,
    pv_noearly: bool = False,
    raw_mma: Optional[bool] = None,
    sm_peel: Optional[bool] = None,
) -> torch.Tensor:
    """Causal (bottom-right) attention of the packed new rows ``q`` over their paged contexts.

    ``q`` E4M3 ``[total_q, heads, 64]``; ``kv_pool`` E4M3 ``[blocks, kv_heads, 32, 64]``;
    ``table`` int32 ``[batch, 2, width]`` (K and V block of each page); ``cu_q`` int32
    ``[batch + 1]``; ``kv_lens`` int32 ``[batch]``; ``scale_log2`` and ``scale_out`` fp32 device
    scalars (any tensor whose first element is the value) = the softmax scale times log2(e) and
    the output scale; ``out`` BF16 ``[total_q, heads, 64]``; ``stats`` optional fp32
    ``[total_q, heads, 2]`` (natural-log row max, row sum). ``plan`` from ``plan_context_fmha`` on
    the same lengths. ``trace`` (diagnostic): an int64 buffer of ``plan.num_units *
    TRACE_FIELDS + TRACE_STEP_WORDS`` words (``multi_instance_context_kernel``) selects the trace build.
    ``s_stages`` 2 (with ``plan.tile_n`` 32) double-buffers S per instance; ``p_sep``,
    ``rescale_tau``, ``ex2_emu_every``, ``rescale_cols`` and the ``ablate_*`` diagnostics select
    the kernel build (``multi_instance_context_kernel.MultiInstancePagedContextFmha``); ``p_smem``
    None follows ``PIPE_ENV`` (bitwise the same output either way). No host
    synchronisation: every input is read on the device, in stream order.
    """
    import cuda.bindings.driver as cuda

    if (
        stats is None
        and trace is None
        and kf_requested()
        and plan.num_inst == 4
        and plan.tile_n == 64
    ):
        # KF_ENV: the alternative kernel in multi_instance_context_kf (served interface, own workspace).
        from . import multi_instance_context_kf as _kf

        dev0 = q.device
        mm = (
            plan.merge_meta
            if plan.merge_meta is not None
            else torch.zeros((0, 4), device=dev0, dtype=torch.int32)
        )
        ms = (
            plan.merge_slots
            if plan.merge_slots is not None
            else torch.zeros((0, 1), device=dev0, dtype=torch.int32)
        )
        return _kf.served_launch(
            q,
            kv_pool,
            table,
            cu_q,
            kv_lens,
            scale_log2,
            scale_out,
            plan.units,
            plan.cta_off,
            mm,
            ms,
            out,
        )

    heads, kv_heads = q.shape[1], kv_pool.shape[1]
    dev = q.device
    assert stats is None or trace is None
    if p_smem is None:
        p_smem = pipe_requested() and plan.tile_n == 64 and int(s_stages) == 1 and not p_sep
    if dyn_issue is None:
        dyn_issue = (
            dyn_requested()
            and int(s_stages) == 1
            and not (p_sep or p_smem or ablate_p_in_o)
            and trace is None
        )
    if qk_split is None:
        qk_split = (
            qksplit_requested()
            and plan.tile_n == 64
            and int(s_stages) == 1
            and not (p_sep or p_smem or ablate_p_in_o or dyn_issue)
        )
    if alpha_skip is None:
        alpha_skip = askip_requested()
    if lean_sync is None:
        lean_sync = (
            lean_requested()
            and int(s_stages) == 1
            and not (p_sep or p_smem or ablate_p_in_o or dyn_issue or qk_split)
        )
    if pv_split is None:
        pv_split = pvsplit_requested() and lean_sync and plan.tile_n == 64
    if raw_mma is None:
        raw_mma = (
            rawmma_requested()
            and lean_sync
            and not pv_split
            and plan.tile_n == 64
            and trace is None
        )
    if sm_peel is None:
        sm_peel = smpeel_requested() and lean_sync and not pv_split and trace is None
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
        bool(p_sep),
        float(rescale_tau),
        int(ex2_emu_every),
        bool(ablate_p_in_o),
        bool(ablate_rescale),
        int(rescale_cols),
        bool(p_smem),
        bool(p_smem_late),
        bool(dyn_issue),
        bool(qk_split),
        bool(alpha_skip),
        bool(lean_sync),
        bool(pv_split),
        int(pv_lag),
        bool(pv_noearly),
        bool(raw_mma),
        bool(sm_peel),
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
            num_warps=4,
        )
    return out


# ----------------------------------------------------------------------------- serving integration
# ``FlashInferTrtllmGenFmha.run_context`` calls ``maybe_run_context`` after the context preprocess
# (RoPE, K / V appended to the paged cache, Q quantized to E4M3, the BMM scales on the device) and
# runs flashinfer's trtllm-gen context kernel only when it returns False.

#: The switch: unset / ``0`` off (flashinfer's trtllm-gen context kernel, as before), ``1`` on.
ENV = "TRTLLM_MULTI_INSTANCE_CONTEXT_FMHA"
#: Validation: ``1`` reads the device KV lengths back each call (a host sync) and declines a call
#: whose device lengths differ from the host lengths it planned with.
CHECK_ENV = "TRTLLM_MULTI_INSTANCE_CONTEXT_FMHA_CHECK"
#: The SM versions the kernel was built and measured on.
SERVED_SMS = (103,)
#: Query instances per CTA and key tile of the build this path runs.
NUM_INST = 4
TILE_N = 64


def _env_flag(name: str) -> bool:
    value = os.environ.get(name, "").strip().lower()
    if value in ("", "0", "off", "false"):
        return False
    if value in ("1", "on", "true"):
        return True
    raise ValueError(f"{name}={value!r}: expected 0 or 1")


@functools.lru_cache(maxsize=1)
def requested() -> bool:
    """Whether ``ENV`` asks for this path (read once per process)."""
    return _env_flag(ENV)


#: ``1``: the served build keeps P in shared memory and issues QK_j(t + 1) under softmax j's work
#: on S_j(t) (``MultiInstancePagedContextFmha(p_smem=True)``); bitwise the same output. Default off.
PIPE_ENV = "MUSESPARK_OPEN_MI_FMHA_PIPE"


@functools.lru_cache(maxsize=1)
def pipe_requested() -> bool:
    return _env_flag(PIPE_ENV)


#: ``1``: the MMA warp issues each key tile's P.V / next QK per instance in P-arrival order instead of instance
#: order (``MultiInstancePagedContextFmha(dyn_issue=True)``); bitwise the same output. Default off.
DYN_ENV = "MUSESPARK_OPEN_MI_FMHA_DYN"


@functools.lru_cache(maxsize=1)
def dyn_requested() -> bool:
    return _env_flag(DYN_ENV)


#: ``1``: QK_j(t + 1) of the first 48 keys under softmax j's work on S_j(t), P_j over the last 16
#: S columns (``MultiInstancePagedContextFmha(qk_split=True)``); bitwise the same output. Default off.
QKSPLIT_ENV = "MUSESPARK_OPEN_MI_FMHA_QKSPLIT"
#: ``1``: skip the per-step alpha exp2 when no row of the warp raised its max; bitwise. Default off.
ASKIP_ENV = "MUSESPARK_OPEN_MI_FMHA_ASKIP"


#: ``1``: one 64-column S load + max, no s_empty / p_empty
#: barriers (ordering by tcgen05.commit; drain via q_empty), p_full with one arrival per warp. Bitwise. Default off.
LEAN_ENV = "MUSESPARK_OPEN_MI_FMHA_LEAN"


@functools.lru_cache(maxsize=1)
def lean_requested() -> bool:
    return _env_flag(LEAN_ENV)


#: ``1`` (needs LEAN_ENV): P stored in two key halves, P.V k-step 0 issued after the first half
#: (``MultiInstancePagedContextFmha(pv_split=True)``). Bitwise. Default off.
PVSPLIT_ENV = "MUSESPARK_OPEN_MI_FMHA_PVSPLIT"


@functools.lru_cache(maxsize=1)
def pvsplit_requested() -> bool:
    return _env_flag(PVSPLIT_ENV)


#: ``1`` (needs LEAN_ENV): the MMA warp issues the
#: same tcgen05.mma from pinned raw descriptors and spin-polls p_full. Bitwise. Default off.
RAWMMA_ENV = "MUSESPARK_OPEN_MI_FMHA_RAWMMA"


@functools.lru_cache(maxsize=1)
def rawmma_requested() -> bool:
    return _env_flag(RAWMMA_ENV)


#: ``1``: no-stats calls run the alternative kernel in ``multi_instance_context_kf``
#: (Q in TMEM, shared S pool, two QK-issue warps; NOT bitwise, fp32 reorder only). Default off.
KF_ENV = "MUSESPARK_OPEN_MI_FMHA_KF"


@functools.lru_cache(maxsize=1)
def _swa_requested() -> bool:
    """MUSESPARK_OPEN_MI_FMHA_SWA=1 (with KF): sliding-window context calls run the KF kernel with the window."""
    if not kf_requested():
        return False
    from . import multi_instance_context_kf as _kf

    return _kf.swa_requested()


def kf_requested() -> bool:
    return _env_flag(KF_ENV)


#: ``1`` (needs LEAN_ENV): softmax first step of a unit peeled (compile-time "first"),
#: step loops unrolled x2. Bitwise. Default off.
SMPEEL_ENV = "MUSESPARK_OPEN_MI_FMHA_SMPEEL"


@functools.lru_cache(maxsize=1)
def smpeel_requested() -> bool:
    return _env_flag(SMPEEL_ENV)


@functools.lru_cache(maxsize=1)
def qksplit_requested() -> bool:
    return _env_flag(QKSPLIT_ENV)


@functools.lru_cache(maxsize=1)
def askip_requested() -> bool:
    return _env_flag(ASKIP_ENV)


@functools.lru_cache(maxsize=1)
def _check_requested() -> bool:
    return _env_flag(CHECK_ENV)


class _StepPlans:
    """The plan of the latest lengths: a step's full-attention layers run one after another with
    the same lengths, so the first plans and the others reuse its device buffer (read in stream
    order). A step with other lengths replaces it."""

    def __init__(self):
        self._key = None
        self._plan: Optional[MultiInstancePlan] = None
        self.planned = 0
        self.plan_seconds = 0.0

    def get(self, q_lens, kv_lens, num_heads, num_kv_heads, num_ctas, device) -> MultiInstancePlan:
        key = (q_lens, kv_lens, num_heads, num_kv_heads, num_ctas, device)
        if key != self._key:
            start = time.perf_counter()
            self._plan = plan_context_fmha(
                q_lens,
                kv_lens,
                num_ctas=num_ctas,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                num_inst=NUM_INST,
                tile_n=TILE_N,
                device=device,
            )
            self.plan_seconds += time.perf_counter() - start
            self.planned += 1
            self._key = key
        return self._plan


_PLANS = _StepPlans()
_RESERVED: dict = {}
#: Context calls this path ran and declined in this process.
calls = {"ran": 0, "declined": 0}


def _reserved_workspace(device, num_ctas: int) -> MultiInstanceWorkspace:
    """The partial-result workspace, sized once for any plan over ``num_ctas`` CTAs."""
    key = (device, num_ctas)
    if key not in _RESERVED:
        _WORKSPACE.reserve(max_slots(num_ctas), NUM_INST, device)
        _RESERVED[key] = True
    return _WORKSPACE


def _decline_reason(
    params,
    q,
    kv_pool,
    block_tables,
    bmm1_scale,
    bmm2_scale,
    cu_q,
    window_left,
    fp8_context_fmha,
    attention_chunk_size,
    causal,
    num_ctas,
):
    """None when this path can run the context call, else why not (host-side checks only)."""
    from tensorrt_llm._utils import get_sm_version
    from tensorrt_llm.quantization.mode import QuantMode

    attn, meta, fwd = params.attn, params.meta, params.fwd
    sm = get_sm_version()
    if sm not in SERVED_SMS:
        return f"the kernel is built for sm{SERVED_SMS}, not sm{sm}"
    if torch.cuda.is_current_stream_capturing():
        return "a CUDA graph capture is in progress"
    if params.is_cross or not causal:
        return "a mask other than causal self-attention"
    if window_left >= 0 and not _swa_requested():
        return "a sliding window shorter than the context"
    if attention_chunk_size != 0:
        return "chunked attention"
    if fwd.attention_sinks is not None:
        return "attention sinks"
    quant = QuantMode(attn.quant_mode)
    if not quant.has_fp8_kv_cache() or quant.has_fp4_kv_cache():
        return "a KV cache that is not FP8"
    if not fp8_context_fmha or q.dtype != torch.float8_e4m3fn:
        return "a context FMHA that is not FP8"
    if attn.head_dim != HEAD_DIM:
        return f"head dim {attn.head_dim}"
    heads, kv_heads = attn.num_heads, attn.num_kv_heads
    if heads % kv_heads or (heads // kv_heads) % NUM_INST:
        return f"{heads} query heads over {kv_heads} KV heads"
    if params.tokens_per_block != PAGE:
        return f"a page size of {params.tokens_per_block}"
    batch, num_tokens = params.batch_size, params.num_tokens
    out = params.output
    if (
        out is None
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or out.numel() != num_tokens * heads * HEAD_DIM
    ):
        return "an output that is not contiguous BF16 of the context rows"
    if tuple(q.shape) != (num_tokens, heads, HEAD_DIM):
        return "a query layout other than [tokens, heads, 64]"
    if (
        kv_pool.dim() != 4
        or tuple(kv_pool.shape[1:]) != (kv_heads, PAGE, HEAD_DIM)
        or kv_pool.element_size() != 1
        or not kv_pool.is_contiguous()
    ):
        return f"a KV pool view of shape {tuple(kv_pool.shape)}"
    if kv_pool.shape[0] * kv_heads >= 2**31:
        return "a KV pool of 2^31 pages or more"
    if (
        block_tables.dim() != 3
        or block_tables.shape[0] < batch
        or block_tables.shape[1] != 2
        or block_tables.stride(-1) != 1
        or block_tables.dtype != torch.int32
    ):
        return f"a block table of shape {tuple(block_tables.shape)}"
    if cu_q.dtype != torch.int32 or cu_q.numel() < batch + 1:
        return "cumulative query lengths that are not int32 [batch + 1]"
    if params.sequence_lengths is None or params.sequence_lengths.dtype != torch.int32:
        return "device KV lengths that are not int32"
    if bmm1_scale is None or bmm1_scale.numel() < 2 or bmm2_scale is None:
        return "no device BMM scales"
    # One-model speculative decoding (DFlash: max_draft_len - 1 extra slots) reserves extra KV
    # tokens per sequence. Neither length this path reads counts them: ``prepare`` binds the
    # pre-extra ``kv_lens`` as the host ``kv_lens_runtime`` the plan is built from, and the device
    # ``kv_lens_cuda`` the kernel masks with (and flashinfer's context kernel attends) excludes them
    # too; only the ``meta.kv_lens`` buffer adds them. A path that bound that buffer would plan
    # past the attended keys, so it is declined.
    extra = getattr(getattr(meta, "kv_cache_params", None), "num_extra_kv_tokens", 0) or 0
    host_kv = getattr(meta, "kv_lens_runtime", None)
    with_extra = getattr(meta, "kv_lens", None)
    if (
        extra
        and isinstance(host_kv, torch.Tensor)
        and isinstance(with_extra, torch.Tensor)
        and host_kv.untyped_storage().data_ptr() == with_extra.untyped_storage().data_ptr()
    ):
        return "host KV lengths that include the extra KV tokens"
    if num_ctas is None or num_ctas <= 0:
        return "an unknown SM count"
    return None


def maybe_run_context(
    params,
    q,
    kv_pool,
    block_tables,
    bmm1_scale,
    bmm2_scale,
    cu_q,
    window_left,
    fp8_context_fmha,
    attention_chunk_size,
    causal,
    num_ctas,
) -> bool:
    """Run the context call of ``params`` on the multi-instance kernel when ``ENV`` is on and the
    call is one it serves; return whether it ran. A call it declines (logged once per reason) is
    left to flashinfer's trtllm-gen context kernel."""
    from tensorrt_llm.logger import logger

    if not requested():
        return False
    reason = _decline_reason(
        params,
        q,
        kv_pool,
        block_tables,
        bmm1_scale,
        bmm2_scale,
        cu_q,
        window_left,
        fp8_context_fmha,
        attention_chunk_size,
        causal,
        num_ctas,
    )
    lengths = None
    if reason is None:
        meta, batch, s0 = params.meta, params.batch_size, params.seq_offset
        q_lens = tuple(int(x) for x in meta.prompt_lens_cpu_runtime[s0 : s0 + batch].tolist())
        kv_lens = tuple(int(x) for x in meta.kv_lens_runtime[s0 : s0 + batch].tolist())
        if (
            len(q_lens) != batch
            or len(kv_lens) != batch
            or sum(q_lens) != params.num_tokens
            or any(ql <= 0 or kl < ql for ql, kl in zip(q_lens, kv_lens))
        ):
            reason = "host lengths that disagree with the call"
        elif _check_requested():
            device_kv = tuple(int(x) for x in params.sequence_lengths[:batch].tolist())
            if device_kv != kv_lens:
                reason = "device KV lengths that differ from the host's"
        lengths = (q_lens, kv_lens)
    if reason is not None:
        calls["declined"] += 1
        logger.info_once(
            f"[{ENV}] a context call ran flashinfer's trtllm-gen kernel (layer "
            f"{getattr(params.attn, 'layer_idx', '?')}): {reason}",
            key=f"{ENV}.decline.{reason}",
        )
        return False
    attn = params.attn
    q_lens, kv_lens = lengths
    device = q.device
    if window_left >= 0:
        # MUSESPARK_OPEN_MI_FMHA_SWA: the KF kernel with the window (whole units, no merge).
        from . import multi_instance_context_kf as _kf

        units, cta_off = _kf.plan_window(
            q_lens, kv_lens, window_left, attn.num_heads, num_ctas, device
        )
        _kf.served_launch_window(
            q,
            kv_pool,
            block_tables,
            cu_q,
            params.sequence_lengths[: params.batch_size],
            bmm1_scale.reshape(-1)[1:2],
            bmm2_scale.reshape(-1)[0:1],
            units,
            cta_off,
            window_left,
            params.output.view(params.num_tokens, attn.num_heads, HEAD_DIM),
        )
        calls["ran"] += 1
        logger.info_once(
            f"[{ENV}] MUSESPARK_OPEN_MI_FMHA_SWA: the multi-instance KF kernel ran a sliding-window context call "
            f"(layer {getattr(attn, 'layer_idx', '?')}, window_left {window_left}, {params.batch_size} requests, "
            f"{params.num_tokens} rows, {cta_off.shape[0] - 1} CTAs)",
            key=f"{ENV}.ran_swa",
        )
        return True
    plan = _PLANS.get(q_lens, kv_lens, attn.num_heads, attn.num_kv_heads, num_ctas, device)
    workspace = _reserved_workspace(device, num_ctas)
    paged_context_fmha_multi_instance(
        q,
        kv_pool,
        block_tables,
        cu_q,
        params.sequence_lengths[: params.batch_size],
        plan,
        bmm1_scale.reshape(-1)[1:2],
        bmm2_scale.reshape(-1)[0:1],
        params.output.view(params.num_tokens, attn.num_heads, HEAD_DIM),
        workspace=workspace,
    )
    calls["ran"] += 1
    logger.info_once(
        f"[{ENV}] the multi-instance context FMHA ran a context call (layer "
        f"{getattr(attn, 'layer_idx', '?')}: {params.batch_size} requests, {params.num_tokens} rows, "
        f"{num_ctas} CTAs, plan {plan.num_units} units / {plan.num_slots} partials)",
        key=f"{ENV}.ran",
    )
    return True
