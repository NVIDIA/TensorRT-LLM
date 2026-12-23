# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-step expert placement of the shared expert-parallel MoE (``shared_ep``) on a ring of 8, 16 or 32 ranks.

Under ``shared_ep`` the MoE of ``d`` TEP8 attention groups is one expert-parallel group of ``RANKS = 8 * d`` ranks:
rank ``r`` owns the block ``[BLOCK * r, BLOCK * (r + 1))`` of the 256 experts (``BLOCK = 256 / RANKS``) and holds a
replica of its ring predecessor's block, and every call carries the rows of all ``d`` groups. This entry is
``ring_buddy_assign``'s balanced two-window placement (the count rule) at those ring sizes, with the routing tables
TRTLLM-gen's prerouted expert op reads:

* **Census.** Per-expert slot counts (a histogram of the step's ids); a block's load is the number of its selected
  experts.
* **Placement.** The smallest maximum ``T`` over every arc of ``n`` consecutive blocks (``ceil(arc / (n + 1))``, the
  whole ring ``ceil(D / RANKS)``) and the pointwise smallest flow ``x[r] = max(0, max_n(arc(r, n) - n * T))``; the
  ``x[b]`` selected experts of block ``b`` with the highest local index run on rank ``b + 1``. The arcs come from a
  prefix sum over the ring written twice, so the work is ``O(RANKS^2)``, not ``O(RANKS^3)``.
* **Ids.** An expert this rank runs from its own block -> local index ``i``; one it runs for its predecessor ->
  ``BLOCK + i``; anything else -> an id in ``[2 * BLOCK, EXPERTS)``, outside the ``2 * BLOCK``-expert window.
* **Padded rows.** A slot whose selected id is negative (``shared_ep_router`` marks a group's padded rows ``-1``) is
  not a slot: it counts for no expert, runs nowhere (id ``2 * BLOCK``, weight 0) and is in no source mask.
* **Source mask** (``srcmask``): per row, bit ``q`` set when rank ``q`` runs one of the row's slots: the sources
  ``shared_ep_finalize`` reads for the row.
* **Tables** (``meta_tile``): expanded -> permuted row (``e2p``, -1 where the slot is not this rank's), permuted row ->
  token (``p2t``), every CTA's local expert and row limit (``c2b`` / ``c2m``), the CTA count (``nnc``) and the padded
  row count (``tnp``) for ``meta_tile``-token tiles, as ``ring_buddy_assign`` writes them.

Every rank derives the same placement from the same ids (integer arithmetic only), so each ``(token, slot)`` runs on
exactly one rank. At ``RANKS = 8`` the ids and the placement are ``ring_buddy_assign``'s (balanced, no half window,
no tile placement); the tables hold the same rows per expert (within an expert the order follows the atomics, as
there). ``reference`` is the placement in plain Python.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .ring_buddy_assign import META_FIELDS, _bit_or, _popc, balance_ring, meta_sizes

EXPERTS = 256
TOP_K = 8
#: The ring sizes this entry serves (expert-parallel ranks -> experts per block).
RING_SIZES = {8: 32, 16: 16, 32: 8}
#: Largest ``M * TOP_K`` one call handles: 4 groups x 256 rows x 8 slots (the triton program pads to a power of two).
MAX_SLOTS = 8192
#: The CUDA program's builds (``-DMAX_SLOTS``), the smallest covering the call: 4096 (4 groups x 128 rows), 8192.
CUDA_SLOTS = (4096, 8192)
NUM_WARPS = 8


@triton.jit
def _shared_ep_assign_kernel(
    selected_ptr,  # [num_slots] int32 global expert ids
    weights_ptr,  # [num_slots] float32 routing weights
    local_ids_ptr,  # [num_slots] int32 out
    weights_bf16_ptr,  # [num_slots] bfloat16 out
    stats_ptr,  # [2 * RANKS] int32 out: per-rank loads before, after placement
    rank,
    num_slots,
    e2p_ptr,  # META: [num_slots] int32 out
    p2t_ptr,  # [CTAS_MAX * TILE + 1] int32 out
    c2b_ptr,  # [CTAS_MAX] int32 out
    c2m_ptr,  # [CTAS_MAX] int32 out
    nnc_ptr,  # [1] int32 out
    tnp_ptr,  # [1] int32 out
    scratch_ptr,  # [4 * BLOCK] int32 per-expert counters (zeroed here)
    srcmask_ptr,  # [num_slots / 8] int32 out: per row, the ranks running one of its slots
    loads_ptr,  # LOADS: [EXPERTS + 1 (+ 1)] int64 accumulator: per-expert slots of the call, the call count (, the
    # count of calls with at least one valid slot)
    tab_ptr,  # EPLB: [2, 2 * EXPERTS + 2 * BLOCK] int32 tables (expert -> slot, slot -> expert, held slot -> row)
    ctl_ptr,  # EPLB: [1] int64 2 * flip + new: from call ``flip`` on table ``new``, before it table ``1 - new``
    SLOTS: tl.constexpr,
    EXPERTS: tl.constexpr,
    RANKS: tl.constexpr,
    BLOCK: tl.constexpr,
    META: tl.constexpr,
    TILE: tl.constexpr,
    PDL: tl.constexpr = False,
    LOADS: tl.constexpr = False,
    EPLB: tl.constexpr = False,
    WINT: tl.constexpr = 16,
    # LOADS with a busy-call column: [EXPERTS + 2]
    BUSY: tl.constexpr = False,
):
    if EPLB:
        # the table of this call: the layer's call count (this call's index) against the flip call
        tl.static_assert(LOADS, "EPLB counts calls in the LOADS accumulator")
        call = tl.load(loads_ptr + EXPERTS)
        word = tl.load(ctl_ptr)
        newer = (word & 1).to(tl.int32)
        tab = tab_ptr + tl.where(call >= (word >> 1), newer, 1 - newer) * (2 * EXPERTS + 2 * BLOCK)
    if PDL:
        # a programmatic dependent of the routing: wait for it before reading the ids
        gdc_wait()
    tl.static_assert(RANKS * BLOCK == EXPERTS and BLOCK <= 32, "one 32-bit presence word per block")
    s = tl.arange(0, SLOTS)
    smask = s < num_slots
    g_raw = tl.load(selected_ptr + s, mask=smask, other=0)
    real = smask & (g_raw >= 0)
    g = tl.where(real, g_raw, 0)
    if EPLB:
        # expert -> slot: everything below runs on slots
        g = tl.where(real, tl.load(tab + g, mask=real, other=0), 0)
    w = tl.load(weights_ptr + s, mask=smask, other=0.0)
    experts = tl.arange(0, EXPERTS)
    ranks = tl.arange(0, RANKS)
    # Census (slots that are not real count as expert 0, then are taken off).
    unreal = SLOTS - tl.sum(real.to(tl.int32), axis=0)
    counts = tl.histogram(g, EXPERTS) - tl.where(experts == 0, unreal, 0)
    if LOADS:
        # the census in expert space (slot -> expert with EPLB)
        load_e = tl.load(tab + EXPERTS + experts) if EPLB else experts
        tl.atomic_add(loads_ptr + load_e, counts.to(tl.int64), mask=counts > 0, sem="relaxed")
        tl.atomic_add(loads_ptr + EXPERTS, 1, sem="relaxed")
    i_e = experts % BLOCK
    bit_e = tl.where(
        counts > 0,
        tl.full([EXPERTS], 1, tl.uint32) << i_e.to(tl.uint32),
        tl.zeros([EXPERTS], dtype=tl.uint32),
    )
    word = tl.reduce(tl.reshape(bit_e, [RANKS, BLOCK]), 1, _bit_or)  # [RANKS]
    load = _popc(word, False)  # [RANKS]
    # Arcs: arc[r, n - 1] = the loads of blocks r - n + 1 .. r = cs[r + RANKS] - cs[r + RANKS - n], cs the inclusive
    # prefix sum of the ring written twice.
    twice = tl.arange(0, 2 * RANKS)
    load2 = tl.gather(load, twice % RANKS, 0)
    cs = tl.cumsum(load2, axis=0)
    span = ranks + 1  # n
    hi = tl.gather(cs, ranks + RANKS, 0)  # [RANKS]
    lo_idx = (ranks[:, None] + RANKS) - span[None, :]  # [r, n]
    lo = tl.reshape(tl.gather(cs, tl.reshape(lo_idx, [RANKS * RANKS]), 0), [RANKS, RANKS])
    arc = hi[:, None] - lo  # [r, n]
    need = tl.where(
        span[None, :] == RANKS,
        (arc + RANKS - 1) // RANKS,
        (arc + span[None, :]) // (span[None, :] + 1),
    )
    t = tl.max(tl.max(need, axis=1), axis=0)
    if BUSY:
        # census: the calls with at least one valid slot (a present expert makes the arc bound >= 1)
        tl.atomic_add(loads_ptr + EXPERTS + 1, (t > 0).to(tl.int64), sem="relaxed")
    x = tl.max(tl.maximum(arc - span[None, :] * t, 0), axis=1)  # [RANKS]
    # Per expert: it moves to its block's successor when fewer than x[b] selected experts of its block sit above it.
    word_e = tl.reshape(tl.broadcast_to(word[:, None], [RANKS, BLOCK]), [EXPERTS])
    x_e = tl.reshape(tl.broadcast_to(x[:, None], [RANKS, BLOCK]), [EXPERTS])
    blk_e = experts // BLOCK
    above_e = _popc((word_e >> i_e.to(tl.uint32)) >> 1, False)
    er_e = (blk_e + (above_e < x_e).to(tl.int32)) % RANKS
    held_e = tl.where(blk_e == rank, i_e, BLOCK + i_e)
    if EPLB:
        # this rank's stack row of each of its held slots
        held_e = tl.load(tab + 2 * EXPERTS + held_e, mask=er_e == rank, other=0)
    local_e = tl.where(
        er_e == rank,
        held_e,
        WINT + experts % (EXPERTS - WINT),
    )
    local = tl.where(real, tl.gather(local_e, g, 0), WINT)  # [SLOTS]
    tl.store(local_ids_ptr + s, local, mask=smask)
    tl.store(weights_bf16_ptr + s, tl.where(real, w, 0.0).to(tl.bfloat16), mask=smask)
    # Source mask: per row, the OR of 1 << (rank running each real slot).
    er_s = tl.gather(er_e, g, 0)
    bit_s = tl.where(real, tl.full([SLOTS], 1, tl.int32) << er_s, 0)
    row_bits = tl.reduce(tl.reshape(bit_s, [SLOTS // 8, 8]), 1, _bit_or)
    rows_i = tl.arange(0, SLOTS // 8)
    tl.store(srcmask_ptr + rows_i, row_bits, mask=rows_i < num_slots // 8)

    if META:
        WIN: tl.constexpr = WINT
        BINS: tl.constexpr = 2 * WIN  # bin WIN takes every slot that is not this rank's
        MAXT: tl.constexpr = (SLOTS // 8 + TILE - 1) // TILE
        valid = smask & (local < WIN)
        eid = tl.where(valid, local, WIN)
        ev = tl.arange(0, BINS)
        cnt = tl.where(ev < WIN, tl.histogram(eid, BINS), 0)
        tiles = (cnt + TILE - 1) // TILE
        cta_end = tl.cumsum(tiles, axis=0)
        cta_off = cta_end - tiles
        nnc = tl.sum(tiles, axis=0)
        tl.store(scratch_ptr + ev, tl.zeros([BINS], dtype=tl.int32))
        tl.debug_barrier()
        pos = tl.atomic_add(scratch_ptr + eid, 1, mask=valid, sem="relaxed", scope="cta")
        e2p = tl.where(valid, tl.gather(cta_off, eid, 0) * TILE + pos, -1)
        tl.store(e2p_ptr + s, e2p, mask=smask)
        tl.store(p2t_ptr + e2p, s // 8, mask=valid)
        tt = tl.arange(0, MAXT)
        cta = cta_off[:, None] + tt[None, :]
        cmask = tt[None, :] < tiles[:, None]
        tl.store(c2b_ptr + cta, ev[:, None] + tt[None, :] * 0, mask=cmask)
        tl.store(
            c2m_ptr + cta, tl.minimum((cta + 1) * TILE, (cta_off * TILE + cnt)[:, None]), mask=cmask
        )
        tl.store(nnc_ptr, nnc)
        tl.store(tnp_ptr, nnc * TILE)

    from_prev = ((ranks[:, None] + RANKS - 1) % RANKS) == ranks[None, :]
    x_prev = tl.sum(tl.where(from_prev, x[None, :], 0), axis=1)
    tl.store(stats_ptr + ranks, load)
    tl.store(stats_ptr + RANKS + ranks, load - x + x_prev)


class SharedEpAssign(OpWrapper):
    """Place one step's selected experts on owner or ring successor over ``ranks`` ranks; rewrite ids for one rank.

    Takes the routing method's ``selected`` ids ``[M, 8]`` (int32, global; the rows of every attention group of the
    shared expert-parallel group) and their FP32 ``weights``, this rank's index in the expert-parallel group and the
    ring size (8, 16 or 32). Returns ``(local_ids [M, 8] int32, weights_bf16 [M, 8], stats [2 * ranks] int32)`` and,
    with ``meta_tile``, the routing tables of the two-window call as a dict (``META_FIELDS`` plus ``rows`` and
    ``tile``). ``pdl``: launched as its predecessor's programmatic dependent, waiting for it before reading the ids.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="two TEP8 groups, one request each: 16 rows on 16 ranks",
            spec=dict(rows=16, ranks=16),
        ),
        Cell(
            why="two TEP8 groups at five requests: 80 rows on 16 ranks",
            spec=dict(rows=80, ranks=16),
        ),
        Cell(
            why="four TEP8 groups at five requests: 160 rows on 32 ranks",
            spec=dict(rows=160, ranks=32),
        ),
        Cell(
            why="four TEP8 groups at 16 requests: 512 rows on 32 ranks",
            spec=dict(rows=512, ranks=32),
        ),
        Cell(why="one TEP8 group: the ring_buddy_assign placement", spec=dict(rows=40, ranks=8)),
    )

    def __call__(
        self,
        selected: torch.Tensor,
        weights: torch.Tensor,
        rank: int,
        ranks: int,
        meta_tile: Optional[int] = None,
        pdl: bool = False,
        loads: Optional[torch.Tensor] = None,
        eplb: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
    ):
        """``eplb``: ``(tables, ctl, window)`` of ``eplb_tables`` (online expert placement; needs ``loads``)."""
        block = RING_SIZES[ranks]
        window = 2 * block if eplb is None else int(eplb[2])
        assert eplb is None or loads is not None, "EPLB counts calls in the loads accumulator"
        num_slots = selected.numel()
        local_ids = torch.empty_like(selected, dtype=torch.int32)
        weights_bf16 = torch.empty(selected.shape, dtype=torch.bfloat16, device=selected.device)
        stats = torch.empty(2 * ranks, dtype=torch.int32, device=selected.device)
        srcmask = torch.empty(selected.shape[0], dtype=torch.int32, device=selected.device)
        slots = max(16, triton.next_power_of_2(num_slots))
        meta = None
        if meta_tile is not None:
            rows = selected.shape[0]
            sizes = meta_sizes(rows, window, meta_tile)
            meta = {
                name: torch.empty(count, dtype=torch.int32, device=selected.device)
                for name, count in sizes.items()
            }
            meta["e2p"] = meta["e2p"].view(rows, TOP_K)
            meta["rows"] = rows
            meta["tile"] = meta_tile
        scratch = torch.empty(2 * window, dtype=torch.int32, device=selected.device)
        dummy = stats
        _shared_ep_assign_kernel[(1,)](
            selected,
            weights,
            local_ids,
            weights_bf16,
            stats,
            rank,
            num_slots,
            *(
                (meta[name] for name in META_FIELDS)
                if meta is not None
                else (dummy,) * len(META_FIELDS)
            ),
            scratch,
            srcmask,
            loads if loads is not None else dummy,
            eplb[0] if eplb is not None else dummy,
            eplb[1] if eplb is not None else dummy,
            SLOTS=slots,
            EXPERTS=EXPERTS,
            RANKS=ranks,
            BLOCK=block,
            META=meta is not None,
            TILE=meta_tile if meta is not None else 8,
            PDL=pdl,
            LOADS=loads is not None,
            EPLB=eplb is not None,
            WINT=window,
            BUSY=loads is not None and loads.numel() > EXPERTS + 1,
            num_warps=NUM_WARPS,
            launch_pdl=pdl,
        )
        self.last_srcmask = srcmask
        if meta is not None:
            meta["srcmask"] = srcmask
            return local_ids, weights_bf16, stats, meta
        return local_ids, weights_bf16, stats

    def reference(
        self,
        selected: torch.Tensor,
        weights: torch.Tensor,
        rank: int,
        ranks: int,
        meta_tile: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The placement in plain Python over the host copy of ``selected``."""
        flat = [int(v) for v in selected.reshape(-1).tolist()]
        local, load, after = place_reference(flat, rank, ranks)
        device = selected.device
        real = selected >= 0
        return (
            torch.tensor(local, dtype=torch.int32, device=device).reshape(selected.shape),
            torch.where(real, weights, torch.zeros_like(weights)).to(torch.bfloat16),
            torch.tensor(load + after, dtype=torch.int32, device=device),
        )

    def reference_srcmask(self, selected: torch.Tensor, ranks: int) -> torch.Tensor:
        """Per row, the bits of the ranks running one of its real slots."""
        flat = [int(v) for v in selected.reshape(-1).tolist()]
        er = runs_on([e for e in flat if e >= 0], ranks)
        out = []
        for row in selected.tolist():
            bits = 0
            for e in row:
                if e >= 0:
                    bits |= 1 << er[e]
            out.append(bits - (1 << 32) if bits >= (1 << 31) else bits)
        return torch.tensor(out, dtype=torch.int32, device=selected.device)

    def is_valid(
        self,
        selected: torch.Tensor,
        weights: torch.Tensor,
        rank: int,
        ranks: int,
        meta_tile: Optional[int] = None,
    ) -> None:
        """Inputs the kernel would read past or misplace without an error."""
        assert ranks in RING_SIZES, f"ranks must be one of {sorted(RING_SIZES)}, got {ranks}"
        assert meta_tile is None or meta_tile in (8, 16, 32, 64), (
            "prerouted tables: 8..64-token tiles"
        )
        assert selected.is_cuda and selected.dtype == torch.int32 and selected.is_contiguous(), (
            "selected must be contiguous int32 on the device; the kernel reads raw words"
        )
        assert selected.ndim == 2 and selected.shape[1] == TOP_K, (
            f"selected must be [M, {TOP_K}], got {tuple(selected.shape)}"
        )
        assert 0 < selected.numel() <= MAX_SLOTS, (
            f"one program covers at most {MAX_SLOTS} slots, got {selected.numel()}"
        )
        assert weights.dtype == torch.float32 and weights.is_contiguous(), (
            "weights must be contiguous float32"
        )
        assert weights.shape == selected.shape, "weights and selected must have one shape"
        assert 0 <= rank < ranks, f"rank must be in [0, {ranks}), got {rank}"


def place_reference(
    flat: List[int], rank: int, ranks: int
) -> Tuple[List[int], List[int], List[int]]:
    """``(local ids, loads before, loads after)`` of the count-rule placement on a ring of ``ranks``."""
    size = RING_SIZES[ranks]
    present = sorted(set(e for e in flat if e >= 0))
    load = [0] * ranks
    for expert in present:
        load[expert // size] += 1
    x = balance_ring(load)[1]
    moved = set()
    for b in range(ranks):
        in_block = [e for e in present if e // size == b]
        moved.update(sorted(in_block, reverse=True)[: x[b]])
    local = []
    for expert in flat:
        if expert < 0:
            local.append(2 * size)
            continue
        owner, index = divmod(expert, size)
        runs_on = (owner + (expert in moved)) % ranks
        if runs_on != rank:
            local.append(2 * size + expert % (EXPERTS - 2 * size))
        elif owner == rank:
            local.append(index)
        else:
            local.append(size + index)
    after = [load[r] - x[r] + x[(r - 1) % ranks] for r in range(ranks)]
    return local, load, after


def runs_on(flat: List[int], ranks: int) -> Dict[int, int]:
    """Expert -> the rank that runs it this step (every rank derives the same map)."""
    size = RING_SIZES[ranks]
    present = sorted(set(flat))
    load = [0] * ranks
    for expert in present:
        load[expert // size] += 1
    x = balance_ring(load)[1]
    out = {}
    for b in range(ranks):
        in_block = sorted((e for e in present if e // size == b), reverse=True)
        for j, e in enumerate(in_block):
            out[e] = (b + 1) % ranks if j < x[b] else b
    return out


shared_ep_assign = SharedEpAssign()


#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_ASSIGN=cuda`` (default ``triton``): the same placement and tables from one NVRTC CTA
#: of 512 threads (``SharedEpAssignCuda``; thread t owns call row t): shared-memory census by atomics, the ring flow
#: on one thread per block,
#: the per-expert decision on one thread per expert, the tables by per-expert atomics. Same integers as the Triton
#: program (local ids, BF16 weights, stats, srcmask, nnc / tnp / c2b / c2m); ``e2p`` / ``p2t`` place an expert's slots
#: in atomic order as the Triton program does.
ASSIGN_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_ASSIGN"

_CUDA_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
#define E 256
#define BLOCK (E / RANKS)
#define WIN (2 * BLOCK)
#define NT 512
#define MAXSPLIT 16
#ifndef SPLIT_CODE
#define SPLIT_CODE 1  // 0: a build without the token split (``split`` must be 0): less work per call
#endif
#ifndef EPLB
#define EPLB 0  // 1: online expert placement (``tab`` / ``ctl``): ids map to slots, held slots to stack rows
#endif
#ifndef WINT
#define WINT WIN  // the call's window: stack rows (2 * BLOCK, plus the spare rows with EPLB)
#endif
// the local id of an expert / slot ``eid`` of block ``blk`` (index ``i``) run on rank ``r``: this rank's stack row, or
// an id outside the window
#if EPLB
#define LOC(blk, i, r, eid) ((r) == rank ? srow[(blk) == rank ? (i) : BLOCK + (i)] : WINT + (eid) % (E - WINT))
#else
#define LOC(blk, i, r, eid) ((r) == rank ? ((blk) == rank ? (i) : BLOCK + (i)) : WINT + (eid) % (E - WINT))
#endif
// One CTA of 512 threads; thread t owns call row t (its 8 slots: one 32-byte load), rows strided by 512. ``sel`` and
// ``w`` are written by the PDL primary (the routing): no __restrict__, so their loads stay after griddepcontrol.wait
// (a noalias pointer lets the compiler hoist loads above the asm).
extern "C" __global__ void __launch_bounds__(NT)
shared_ep_assign_cuda(const int* sel, const float* w, int* local_ids, u16* wbf, int* stats,
                      int rank, int nslots, int* e2p, int* p2t, int* c2b, int* c2m, int* nnc, int* tnp, int* srcmask,
                      int tile, int meta, int pdl, int split, int cost_a, int cost_t, int cost_e, int max_moves,
                      unsigned long long* loads, int split_min, int ctile, const int* tab, const long long* ctl,
                      int busy) {
  __shared__ int cnt[E];
  __shared__ u32 word[RANKS];
  __shared__ int load[RANKS], xs[RANKS];
  __shared__ int tmax;
  __shared__ int er[E], loc[E];
  __shared__ int ecnt[WINT], epos[WINT], eoff[WINT + 1];
#if EPLB
  __shared__ int slut[E], sinv[E], srow[WIN];  // expert -> slot, slot -> expert, held slot -> stack row
#endif
  // token split (``split``): tokens of each expert on its owner / successor, rank costs, split experts' row bits
  __shared__ int n_own[E], n_suc[E], cost[RANKS], sid[E], nsplit, tot;
  __shared__ u32 sbits[MAXSPLIT][MAX_SLOTS / 8 / 32];
  __shared__ int spre[MAXSPLIT][MAX_SLOTS / 8 / 32];  // rows below each word holding the split expert
  const int t = threadIdx.x;
  const int nrows = nslots / 8;
  if (t < E) cnt[t] = 0;
  if (t < WINT) { ecnt[t] = 0; epos[t] = 0; }
  if (t == 0) { tmax = 0; nsplit = 0; tot = 0; }
#if EPLB
  {
    // this call's tables: its index (the layer's previous calls) against the flip call; written between forwards in
    // stream order, never by the PDL primary, so read before the wait
    const long long call = (long long)loads[E];
    const long long word = ctl[0];  // 2 * flip + new: one word, so a reader never sees half of an update
    const int b = call >= (word >> 1) ? (int)(word & 1) : 1 - (int)(word & 1);
    const int* tb = tab + b * (2 * E + WIN);
    if (t < E) slut[t] = tb[t]; else if (t < 2 * E) sinv[t - E] = tb[t];
    if (t < WIN) srow[t] = tb[2 * E + t];
  }
#endif
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");  // the routing wrote the ids
#if defined(FC1_TRIGGER) && FC1_TRIGGER
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // FC1_PDL: FC1 resident early
#endif
  constexpr int RPT = (MAX_SLOTS / 8 + NT - 1) / NT;  // rows per thread
  int g[RPT][8];
#pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int row = t + j * NT;
    if (row < nrows) {
      const int4 a = reinterpret_cast<const int4*>(sel)[row * 2];
      const int4 b = reinterpret_cast<const int4*>(sel)[row * 2 + 1];
      g[j][0] = a.x; g[j][1] = a.y; g[j][2] = a.z; g[j][3] = a.w;
      g[j][4] = b.x; g[j][5] = b.y; g[j][6] = b.z; g[j][7] = b.w;
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) g[j][k] = -1;
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < RPT; ++j)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#if EPLB
      if (g[j][k] >= 0) g[j][k] = slut[g[j][k]];  // expert -> slot: everything below runs on slots
#endif
      if (g[j][k] >= 0) atomicAdd(&cnt[g[j][k]], 1);
    }
  __syncthreads();
  if (loads != nullptr) {  // EXPERT_LOADS: the call's census into the layer's accumulator, then the call count
#if EPLB
    if (t < E && cnt[t] > 0) atomicAdd(loads + sinv[t], (unsigned long long)cnt[t]);  // in expert space
#else
    if (t < E && cnt[t] > 0) atomicAdd(loads + t, (unsigned long long)cnt[t]);
#endif
    if (t == 0) atomicAdd(loads + E, 1ull);
  }
#if SPLIT_CODE
  if (split && t < E) {  // the call's valid slots (every group's rows): the split gate, the same on every rank
    const int s = __reduce_add_sync(0xffffffffu, cnt[t]);
    if ((t & 31) == 0) atomicAdd(&tot, s);
  }
#endif
  if (t < RANKS) {
    u32 wd = 0;
    for (int i = 0; i < BLOCK; ++i) if (cnt[t * BLOCK + i] > 0) wd |= 1u << i;
    word[t] = wd;
    load[t] = __popc(wd);
  }
  __syncthreads();
  // the smallest feasible maximum over every arc of n consecutive blocks (ending at block t), then the pointwise
  // smallest flow x[t]: the plain-Python balance_ring, integer for integer
  if (t < RANKS) {
    int arc = 0, tm = 0;
    for (int n = 1; n <= RANKS; ++n) {
      arc += load[(t - n + 1 + RANKS) % RANKS];
      const int need = (n == RANKS) ? (arc + RANKS - 1) / RANKS : (arc + n) / (n + 1);
      tm = tm > need ? tm : need;
    }
    atomicMax(&tmax, tm);
  }
  __syncthreads();
  // census: the calls with at least one valid slot (a present expert makes the arc bound >= 1)
  if (busy && t == 0 && tmax > 0) atomicAdd(loads + E + 1, 1ull);
  if (t < RANKS) {
    const int T = tmax;
    int arc = 0, xm = 0;
    for (int n = 1; n <= RANKS; ++n) {
      arc += load[(t - n + 1 + RANKS) % RANKS];
      const int v = arc - n * T;
      xm = xm > v ? xm : v;
    }
    xs[t] = xm;
  }
  __syncthreads();
  if (t < E) {
    // the x[b] present experts of block b with the highest local index run on rank b + 1
    const int blk = t / BLOCK, i = t % BLOCK;
    const int above = __popc((word[blk] >> i) >> 1);
    const int r = (blk + (above < xs[blk] ? 1 : 0)) % RANKS;
    er[t] = r;
    loc[t] = LOC(blk, i, r, t);
    n_own[t] = r == blk ? cnt[t] : 0;
    n_suc[t] = r == blk ? 0 : cnt[t];
    sid[t] = -1;
  }
#if SPLIT_CODE
  // split only from split_min valid slots of the whole call, and on the cost tile ctile: domain-uniform inputs, so
  // every rank takes the same moves (a group's own rows or tile must not decide it: the finalize's sources would
  // differ)
  const bool split_on = split && tot >= split_min;
  const int lt = 31 - __clz(ctile);  // the cost tile is a power of two
  if (split_on) {
    // Greedy token split on the count rule's placement (warp 0): while the costliest rank can shed whole tiles of an
    // expert to the other rank holding it (owner <-> successor) and the larger of the two new costs is below its
    // cost, take the move with the smallest larger cost (fewest tokens, lowest candidate on ties). Rank cost =
    // A (if it runs an expert) + per expert E + T * ceil(tokens / tile), integers (1/100 us).
    __syncthreads();
    if (t < 32) {
      const int lane = t;
      if (lane < RANKS) {
        // rank lane runs its block's experts it owns and its predecessor block's it took over
        const int pb = (lane - 1 + RANKS) % RANKS;
        int c = 0, ne = 0;
        for (int i = 0; i < BLOCK; ++i) {
          const int no = n_own[lane * BLOCK + i], ns = n_suc[pb * BLOCK + i];
          if (no) { c += cost_e + cost_t * ((no + ctile - 1) >> lt); ++ne; }
          if (ns) { c += cost_e + cost_t * ((ns + ctile - 1) >> lt); ++ne; }
        }
        cost[lane] = c + (ne ? cost_a : 0);
      }
      __syncwarp();
      for (int it = 0; it < max_moves; ++it) {
        const u32 key = lane < RANKS ? (((u32)cost[lane]) << 6) | (u32)(63 - lane) : 0u;
        const u32 kmax = __reduce_max_sync(0xffffffffu, key);
        const int a = 63 - (int)(kmax & 63u), ca = (int)(kmax >> 6);
        u32 best = 0xffffffffu;
        int bmv = 0, bnew_a = 0, bnew_b = 0;
        if (lane < 2 * BLOCK) {
          const bool own = lane < BLOCK;
          const int i = own ? lane : lane - BLOCK;
          const int blk = own ? a : (a - 1 + RANKS) % RANKS;
          const int e = blk * BLOCK + i;
          const int alt = own ? (a + 1) % RANKS : blk;
          const int n = own ? n_own[e] : n_suc[e], m = own ? n_suc[e] : n_own[e];
          const int cb = cost[alt];
          for (int k = 1; n > 0 && (k - 1) * ctile < n; ++k) {
            const int mv = n < k * ctile ? n : k * ctile;
            const int na = ca - cost_t * (((n + ctile - 1) >> lt) - ((n - mv + ctile - 1) >> lt))
                           - (mv == n ? cost_e : 0);
            const int nb = cb + cost_t * (((m + mv + ctile - 1) >> lt) - ((m + ctile - 1) >> lt))
                           + (m == 0 ? cost_e : 0) + (cb == 0 ? cost_a : 0);
            const int sc = na > nb ? na : nb;
            const u32 kk = (((u32)sc) << 6) | (u32)lane;
            if (kk < best) { best = kk; bmv = mv; bnew_a = na; bnew_b = nb; }
          }
        }
        const u32 bmin = __reduce_min_sync(0xffffffffu, best);
        if (bmin == 0xffffffffu || (int)(bmin >> 6) >= ca) break;
        if (best == bmin) {
          const bool own = lane < BLOCK;
          const int i = own ? lane : lane - BLOCK;
          const int blk = own ? a : (a - 1 + RANKS) % RANKS;
          const int e = blk * BLOCK + i;
          const int alt = own ? (a + 1) % RANKS : blk;
          if (own) { n_own[e] -= bmv; n_suc[e] += bmv; } else { n_suc[e] -= bmv; n_own[e] += bmv; }
          cost[a] = bnew_a;
          cost[alt] = bnew_b;
        }
        __syncwarp();
      }
    }
    __syncthreads();
    if (t < E) {
      const int blk = t / BLOCK, i = t % BLOCK;
      const int no = n_own[t], ns = n_suc[t];
      const int r = no > 0 ? blk : (blk + 1) % RANKS;  // a whole expert: where its tokens are
      er[t] = r;
      loc[t] = LOC(blk, i, r, t);
      if (no > 0 && ns > 0) sid[t] = atomicAdd(&nsplit, 1);  // at most MAXSPLIT moves, so at most MAXSPLIT splits
    }
    __syncthreads();
    const int ns_ = nsplit;
    if (ns_) {
      // per split expert, a bit per row holding one of its slots: a warp's 32 rows are one word (ballots)
#pragma unroll
      for (int j = 0; j < RPT; ++j) {
        const int row = t + j * NT;
        u32 has = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k)
          if (g[j][k] >= 0 && sid[g[j][k]] >= 0) has |= 1u << sid[g[j][k]];
        for (int sp = 0; sp < ns_; ++sp) {
          const u32 b = __ballot_sync(0xffffffffu, (has >> sp) & 1u);
          if ((t & 31) == 0) sbits[sp][row >> 5] = b;
        }
      }
      __syncthreads();
      if (t < ns_) {
        int a = 0;
        for (int w = 0; w < MAX_SLOTS / 8 / 32; ++w) {
          spre[t][w] = a;
          a += __popc(sbits[t][w]);
        }
      }
    }
  }
#endif
  if (t < RANKS) {
    stats[t] = load[t];
    stats[RANKS + t] = load[t] - xs[t] + xs[(t - 1 + RANKS) % RANKS];
  }
  __syncthreads();
  int l[RPT][8];
#pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int row = t + j * NT;
    if (row >= nrows) continue;
    const float4 wa = reinterpret_cast<const float4*>(w)[row * 2];
    const float4 wb = reinterpret_cast<const float4*>(w)[row * 2 + 1];
    const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    u32 m = 0;
    u32 pk[4];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const bool real = g[j][k] >= 0;
      l[j][k] = real ? loc[g[j][k]] : WINT;
      int rr = real ? er[g[j][k]] : 0;
#if SPLIT_CODE
      if (split_on && real && sid[g[j][k]] >= 0) {
        // a split expert's first n_own slots (row order) run on its owner, the rest on the successor
        const int e = g[j][k], sp = sid[e], blk = e / BLOCK, i = e % BLOCK;
        const int idx = spre[sp][row >> 5] + __popc(sbits[sp][row >> 5] & ((1u << (row & 31)) - 1u));
        rr = idx < n_own[e] ? blk : (blk + 1) % RANKS;
        l[j][k] = LOC(blk, i, rr, e);
      }
#endif
      if (real) m |= 1u << rr;
      u16 b16;
      const float x = real ? wv[k] : 0.0f;
      asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b16) : "f"(x));
      if (k & 1) pk[k >> 1] |= ((u32)b16) << 16; else pk[k >> 1] = b16;
      if (meta && real && l[j][k] < WINT) atomicAdd(&ecnt[l[j][k]], 1);
    }
    reinterpret_cast<int4*>(local_ids)[row * 2] = make_int4(l[j][0], l[j][1], l[j][2], l[j][3]);
    reinterpret_cast<int4*>(local_ids)[row * 2 + 1] = make_int4(l[j][4], l[j][5], l[j][6], l[j][7]);
    reinterpret_cast<uint4*>(wbf)[row] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    srcmask[row] = (int)m;
  }
  if (!meta) return;
  __syncthreads();
  if (t < 32) {
#if WINT > 32
    // exclusive scan of the window experts' tile counts (32 < WINT <= 64, EPLB_WIN64: one warp, two passes; the
    // integers of a one-pass scan over the same counts)
    static_assert(WINT <= 64, "EPLB_WIN64: windows up to 64 rows");
    int carry = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int x = t + 32 * h;
      const int c = x < WINT ? (ecnt[x] + tile - 1) / tile : 0;
      int v = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, v, o);
        if (t >= o) v += u;
      }
      if (x < WINT) eoff[x] = carry + v - c;
      carry += __shfl_sync(0xffffffffu, v, 31);
    }
    if (t == 31) { eoff[WINT] = carry; *nnc = carry; *tnp = carry * tile; }
#else
    // exclusive scan of the window experts' tile counts (WINT <= 32: one warp)
    const int c = t < WINT ? (ecnt[t] + tile - 1) / tile : 0;
    int v = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, v, o);
      if (t >= o) v += u;
    }
    if (t < WINT) eoff[t] = v - c;
    if (t == 31) { eoff[WINT] = v; *nnc = v; *tnp = v * tile; }
#endif
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int row = t + j * NT;
    if (row >= nrows) continue;
    int p[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      p[k] = -1;
      if (g[j][k] >= 0 && l[j][k] < WINT) {
        p[k] = eoff[l[j][k]] * tile + atomicAdd(&epos[l[j][k]], 1);
        p2t[p[k]] = row;
      }
    }
    reinterpret_cast<int4*>(e2p)[row * 2] = make_int4(p[0], p[1], p[2], p[3]);
    reinterpret_cast<int4*>(e2p)[row * 2 + 1] = make_int4(p[4], p[5], p[6], p[7]);
  }
  if (t < WINT) {
    const int n = (ecnt[t] + tile - 1) / tile;
    const int end = eoff[t] * tile + ecnt[t];
    for (int k = 0; k < n; ++k) {
      const int cta = eoff[t] + k;
      c2b[cta] = t;
      c2m[cta] = (cta + 1) * tile < end ? (cta + 1) * tile : end;
    }
  }
}
"""


#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_ASSIGN_FAST=1`` (with ``ASSIGN=cuda`` and no token split; default off): the same
#: integers from one cluster of ``ASSIGN_FAST_CTAS`` CTAs instead of one CTA. CTA c loads, counts and writes only its
#: slice of the call rows (the per-SM load / store and shared-memory traffic is split 8 ways); the census is summed over
#: the cluster's shared memory; every CTA runs the placement (block words, arc bound, flow, per-expert decision, window
#: tile scan) on the summed census with all its threads; an expert's slots take positions after the earlier slices'.
ASSIGN_FAST_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_ASSIGN_FAST"
ASSIGN_FAST = os.environ.get(ASSIGN_FAST_ENV, "").strip() == "1"
ASSIGN_FAST_CTAS, ASSIGN_FAST_NT = 8, 128
#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_ROWBAL=<tile>`` (8 / 16 / 32 / 64; with ``ASSIGN_FAST``, no token split and no EPLB;
#: default off): the fast placement balances each rank's expert-call cost instead of its expert count. A block's load is
#: the sum over its present experts of ``E + T * ceil(tokens / tile)`` (the split's cost model at that tile, 1/100 us);
#: the ring flow is the count rule's on those loads, and block ``b`` moves its experts to rank ``b + 1`` from the
#: highest local index down while the moved cost stays within its flow. The tile is fixed by the knob, not by a group's
#: own rows, so every rank derives the same placement. Changes which rank runs a slot (a numerics change, as the split).
ROWBAL_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_ROWBAL"
_rb = os.environ.get(ROWBAL_ENV, "").strip()
ROWBAL = int(_rb) if _rb and _rb != "0" else 0
assert ROWBAL in (0, 8, 16, 32, 64), f"{ROWBAL_ENV}: 8, 16, 32 or 64"
#: The fast build (``ASSIGN_FAST``) also writes the padding rows of every window expert's last tile in ``p2t`` as
#: position % call rows, as TEP8's ring-buddy tables do under ``tep8_ring_buddy_pdl`` PAD. The prerouted FC1 gathers
#: every row of a tile and never reads the padding rows' results; unwritten, they would name whatever the per-call
#: buffer held. Routed rows' entries and every other table are unchanged, so the expert call's outputs are the same
#: bits.

_CUDA_SRC_FAST = r"""
typedef unsigned int u32;
typedef unsigned short u16;
#define E 256
#define BLOCK (E / RANKS)
#define WIN (2 * BLOCK)
#define FULL 0xffffffffu
#define CL 8
#define NT 128
#define RPT ((MAX_SLOTS / 8 / CL + NT - 1) / NT)
#ifndef EPLB
#define EPLB 0
#endif
#ifndef PAD_SPREAD
#define PAD_SPREAD 0  // 1: the padding rows of every window expert's last tile name rows position % call rows
#endif
#ifndef ROWBAL
#define ROWBAL 0  // 1: the ring flow on per-expert call costs (RB_E + RB_T * tiles of RB_TILE tokens), not counts
#endif
#if ROWBAL
#define RB_W(n_) (RB_E + RB_T * (((n_) + RB_TILE - 1) / RB_TILE))
#endif
#ifndef WINT
#define WINT WIN
#endif
#if EPLB
#define LOC(blk, i, r, eid) ((r) == rank ? srow[(blk) == rank ? (i) : BLOCK + (i)] : WINT + (eid) % (E - WINT))
#else
#define LOC(blk, i, r, eid) ((r) == rank ? ((blk) == rank ? (i) : BLOCK + (i)) : WINT + (eid) % (E - WINT))
#endif
__device__ __forceinline__ void cl_store(int* p, u32 cta, int v) {  // into another CTA's shared word
  u32 ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((u32)__cvta_generic_to_shared(p)), "r"(cta));
  asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(ra), "r"(v) : "memory");
}
// One cluster of CL CTAs x NT threads; CTA c owns call rows [c * rpc, (c + 1) * rpc), a row per thread. The CTAs
// exchange only their census (stores into every CTA's shared copy before one cluster barrier). ``sel`` and
// ``w`` are written by the PDL primary: no __restrict__.
extern "C" __global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(NT)
shared_ep_assign_fast(const int* sel, const float* w, int* local_ids, u16* wbf, int* stats,
                      int rank, int nslots, int* e2p, int* p2t, int* c2b, int* c2m, int* nnc, int* tnp, int* srcmask,
                      int tile, int meta, int pdl, int split, int cost_a, int cost_t, int cost_e, int max_moves,
                      unsigned long long* loads, int split_min, int ctile, const int* tab, const long long* ctl,
                      int busy) {
  __shared__ int cnt[E];          // this CTA's rows' census
  __shared__ int cnts[CL][E];     // every CTA's census (each CTA stores its own into every CTA's copy)
  __shared__ int tot[E], pre[E];  // the call's census; an expert's slots in the earlier CTAs' rows
  __shared__ int pl[E];           // per expert: local id | rank << 16
  __shared__ u32 wds[32];
  __shared__ int xs[32];
  __shared__ int ecnt[WINT], epos[WINT], eoff[WINT];
  __shared__ int tmax;
#if ROWBAL
  __shared__ int wl[32];   // per block: the summed cost of its present experts
  __shared__ u32 mvs[32];  // per block: the experts that run on the successor
#endif
#if EPLB
  __shared__ __align__(16) int tabs[2 * E + WIN];  // expert -> slot, slot -> expert, held slot -> stack row
#define slut tabs
#define sinv (tabs + E)
#define srow (tabs + 2 * E)
#endif
  const int t = threadIdx.x;
  u32 cr;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
  const int nrows = nslots / 8;
  const int rpc = (nrows + CL - 1) / CL;
  const int lt = (tile & (tile - 1)) == 0 ? 31 - __clz(tile) : -1;
#define TILES(n_) (lt >= 0 ? ((n_) + tile - 1) >> lt : ((n_) + tile - 1) / tile)
  for (int e = t; e < E; e += NT) cnt[e] = 0;
  if (t < 32) xs[t] = 0;
  if (t < WINT) { ecnt[t] = 0; epos[t] = 0; }
  if (t == 0) tmax = 0;
#if EPLB
  {
    const long long call = (long long)loads[E];
    const long long word = ctl[0];  // 2 * flip + new
    const int b = call >= (word >> 1) ? (int)(word & 1) : 1 - (int)(word & 1);
    const int4* tb = reinterpret_cast<const int4*>(tab + b * (2 * E + WIN));
    for (int q = t; q < (2 * E + WIN) / 4; q += NT) reinterpret_cast<int4*>(tabs)[q] = tb[q];
  }
#endif
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");  // the routing wrote the ids and weights
#if defined(FC1_TRIGGER) && FC1_TRIGGER
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // FC1_PDL: FC1 resident early
#endif
  int g[RPT][8];
  u32 pk[RPT][4];
#pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int row = (int)cr * rpc + t + j * NT;
    if (t + j * NT < rpc && row < nrows) {
      const int4 a = reinterpret_cast<const int4*>(sel)[row * 2];
      const int4 b = reinterpret_cast<const int4*>(sel)[row * 2 + 1];
      const float4 wa = reinterpret_cast<const float4*>(w)[row * 2];
      const float4 wb = reinterpret_cast<const float4*>(w)[row * 2 + 1];
      g[j][0] = a.x; g[j][1] = a.y; g[j][2] = a.z; g[j][3] = a.w;
      g[j][4] = b.x; g[j][5] = b.y; g[j][6] = b.z; g[j][7] = b.w;
      const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        u16 b16;
        const float x = g[j][k] >= 0 ? wv[k] : 0.0f;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b16) : "f"(x));
        if (k & 1) pk[j][k >> 1] |= ((u32)b16) << 16; else pk[j][k >> 1] = b16;
      }
      reinterpret_cast<uint4*>(wbf)[row] = make_uint4(pk[j][0], pk[j][1], pk[j][2], pk[j][3]);
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) g[j][k] = -1;
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < RPT; ++j)
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#if EPLB
      if (g[j][k] >= 0) g[j][k] = slut[g[j][k]];  // expert -> slot: everything below runs on slots
#endif
      if (g[j][k] >= 0) atomicAdd(&cnt[g[j][k]], 1);
    }
  __syncthreads();
#pragma unroll
  for (int q = 0; q < E / NT; ++q) {
    const int e = t + q * NT, c_ = cnt[e];
#pragma unroll
    for (int d = 0; d < CL; ++d) cl_store(&cnts[cr][e], (u32)d, c_);
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  // the call's census and each expert's slots in the earlier CTAs' rows; block words by ballots
#pragma unroll
  for (int q = 0; q < E / NT; ++q) {
    const int e = t + q * NT;
    int s = 0, p = 0;
#pragma unroll
    for (int c = 0; c < CL; ++c) {
      const int v = cnts[c][e];
      s += v;
      p += c < (int)cr ? v : 0;
    }
    tot[e] = s;
    pre[e] = p;
    const u32 bq = __ballot_sync(FULL, s > 0);  // experts e - lane .. e - lane + 31: 32 / BLOCK whole blocks
    const int lane = t & 31;
    if (lane < 32 / BLOCK) wds[(e - lane) / BLOCK + lane] = (bq >> (lane * BLOCK)) & (u32)((1ull << BLOCK) - 1ull);
    if (loads != nullptr && cr == 0 && s > 0) {  // EXPERT_LOADS: the call's census
#if EPLB
      atomicAdd(loads + sinv[e], (unsigned long long)s);  // in expert space
#else
      atomicAdd(loads + e, (unsigned long long)s);
#endif
    }
  }
  if (loads != nullptr && cr == 0 && t == 0) atomicAdd(loads + E, 1ull);  // the call count
  __syncthreads();
#if ROWBAL
  if (t < RANKS) {
    int s_ = 0;
    for (int i = 0; i < BLOCK; ++i) {
      const int n = tot[t * BLOCK + i];
      if (n > 0) s_ += RB_W(n);
    }
    wl[t] = s_;
  }
  __syncthreads();
#define BLOAD(b_) wl[b_]  // codespell:ignore
#else
#define BLOAD(b_) __popc(wds[b_])  // codespell:ignore
#endif
  // every warp: the block loads' prefix sums (lane = block) in registers; lane n - 1 takes the arcs of n blocks ending
  // at this warp's blocks; the smallest feasible maximum over every arc, then the pointwise smallest flow
  // (balance_ring,
  // integer for integer)
  const int lane = t & 31, warp = t >> 5;
  constexpr int NBW = 32 / (NT / 32);  // blocks per warp
  int arc[NBW];
  {
    const int ld = lane < RANKS ? BLOAD(lane) : 0;  // codespell:ignore
    int P = ld;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(FULL, P, o);
      if (lane >= o) P += u;
    }
    const int X = P - ld, S = __shfl_sync(FULL, P, RANKS - 1), n = lane + 1;
    const u32 mg = 0xffffffffu / (u32)(n + 1) + 1u;  // umulhi(a, mg) = a / (n + 1) for a * (n + 1) < 2^32
    int tm = 0;
#pragma unroll
    for (int k = 0; k < NBW; ++k) {
      const int b = warp + k * (NT / 32), j = b - n + 1;
      arc[k] = __shfl_sync(FULL, P, b) - __shfl_sync(FULL, X, (j % RANKS + RANKS) % RANKS) + (j < 0 ? S : 0);
      const int need = (n == RANKS) ? (arc[k] + RANKS - 1) / RANKS : (int)__umulhi((u32)(arc[k] + n), mg);
      if (b < RANKS && n <= RANKS) tm = tm > need ? tm : need;
    }
    tm = __reduce_max_sync(FULL, tm);
    if (lane == 0) atomicMax(&tmax, tm);
  }
  __syncthreads();
  {
    const int T = tmax, n = lane + 1;
    if (busy && cr == 0 && t == 0 && T > 0) atomicAdd(loads + E + 1, 1ull);
#pragma unroll
    for (int k = 0; k < NBW; ++k) {
      const int b = warp + k * (NT / 32);
      const int xm = __reduce_max_sync(FULL, (b < RANKS && n <= RANKS) ? arc[k] - n * T : 0);
      if (lane == 0 && b < RANKS) xs[b] = xm > 0 ? xm : 0;
    }
  }
  __syncthreads();
#if ROWBAL
  // per block, from its highest local index down: an expert moves to the successor while the moved cost stays
  // within the block's flow x[b] (the experts are whole, so the flow is met from below)
  if (t < RANKS) {
    u32 m_ = 0;
    int moved = 0;
    for (int i = BLOCK - 1; i >= 0; --i) {
      const int n = tot[t * BLOCK + i];
      if (n <= 0) continue;
      const int w_ = RB_W(n);
      if (moved + w_ <= xs[t]) { m_ |= 1u << i; moved += w_; }
    }
    mvs[t] = m_;
  }
  __syncthreads();
#define MOVED(blk_, i_) (((mvs[blk_] >> (i_)) & 1u) != 0u)
#else
#define MOVED(blk_, i_) (__popc((wds[blk_] >> (i_)) >> 1) < xs[blk_])
#endif
  // per expert: the x[b] present experts of block b with the highest local index run on rank b + 1
#pragma unroll
  for (int q = 0; q < E / NT; ++q) {
    const int e = t + q * NT, blk = e / BLOCK, i = e % BLOCK;
    const int r = (blk + (MOVED(blk, i) ? 1 : 0)) % RANKS;
    pl[e] = LOC(blk, i, r, e) | (r << 16);
  }
  if (cr == 0 && t < RANKS) {
    const int ld = __popc(wds[t]);
    stats[t] = ld;
#if ROWBAL
    stats[RANKS + t] = ld - __popc(mvs[t]) + __popc(mvs[(t - 1 + RANKS) % RANKS]);
#else
    stats[RANKS + t] = ld - xs[t] + xs[(t - 1 + RANKS) % RANKS];
#endif
  }
  if (meta && t < 32) {
    // the window's slot counts (only blocks rank and rank - 1 can run here), then the exclusive scan of their tiles
    for (int c = t; c < 2 * BLOCK; c += 32) {
      const int blk = c < BLOCK ? rank : (rank - 1 + RANKS) % RANKS, i = c % BLOCK, e = blk * BLOCK + i;
      const int r = (blk + (MOVED(blk, i) ? 1 : 0)) % RANKS;
      const int l = LOC(blk, i, r, e);
      if (l < WINT && tot[e] > 0) atomicAdd(&ecnt[l], tot[e]);
    }
    __syncwarp();
#if WINT > 32
    static_assert(WINT <= 64, "EPLB_WIN64: windows up to 64 rows");
    int carry = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int x = t + 32 * h;
      const int c = x < WINT ? TILES(ecnt[x]) : 0;
      int v = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(FULL, v, o);
        if (t >= o) v += u;
      }
      if (x < WINT) eoff[x] = carry + v - c;
      carry += __shfl_sync(FULL, v, 31);
    }
    if (cr == 0 && t == 31) { *nnc = carry; *tnp = carry * tile; }
#else
    const int c = t < WINT ? TILES(ecnt[t]) : 0;
    int v = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(FULL, v, o);
      if (t >= o) v += u;
    }
    if (t < WINT) eoff[t] = v - c;
    if (cr == 0 && t == 31) { *nnc = v; *tnp = v * tile; }
#endif
  }
  __syncthreads();
  if (meta && cr == CL - 1 && t >= NT - 32 && t - (NT - 32) < WINT) {  // every CTA's expert and row limit
#if WINT > 32
    // (EPLB_WIN64: lane x also writes window entry x + 32)
    for (int x = t - (NT - 32); x < WINT; x += 32) {
#else
    {
      const int x = t - (NT - 32);
#endif
      const int n = TILES(ecnt[x]), off = eoff[x], end = off * tile + ecnt[x];
      for (int k = 0; k < n; ++k) {
        const int cta = off + k;
        c2b[cta] = x;
        c2m[cta] = (cta + 1) * tile < end ? (cta + 1) * tile : end;
      }
#if PAD_SPREAD
      for (int pos = end; n > 0 && pos < (off + n) * tile; ++pos) p2t[pos] = pos % nrows;
#endif
    }
  }
#pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int row = (int)cr * rpc + t + j * NT;
    if (t + j * NT >= rpc || row >= nrows) continue;
    int l[8], p[8];
    u32 m = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const bool real = g[j][k] >= 0;
      const int v = real ? pl[g[j][k]] : WINT;
      l[k] = v & 0xffff;
      if (real) m |= 1u << (v >> 16);
      p[k] = -1;
      if (meta && real && l[k] < WINT) {
        p[k] = eoff[l[k]] * tile + pre[g[j][k]] + atomicAdd(&epos[l[k]], 1);
        p2t[p[k]] = row;
      }
    }
    reinterpret_cast<int4*>(local_ids)[row * 2] = make_int4(l[0], l[1], l[2], l[3]);
    reinterpret_cast<int4*>(local_ids)[row * 2 + 1] = make_int4(l[4], l[5], l[6], l[7]);
    srcmask[row] = (int)m;
    if (meta) {
      reinterpret_cast<int4*>(e2p)[row * 2] = make_int4(p[0], p[1], p[2], p[3]);
      reinterpret_cast<int4*>(e2p)[row * 2 + 1] = make_int4(p[4], p[5], p[6], p[7]);
    }
  }
}
"""


#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_SPLIT=1`` (with ``ASSIGN=cuda``; default off): after the count rule, split hot
#: experts' tokens between their two ranks (owner, successor: both hold the weights) while that lowers the costliest
#: rank's call (greedy, whole tiles, at most ``MAXSPLIT`` moves). Changes which rank runs a slot, hence the partials'
#: rounding (a numerics change against the count rule). Costs (1/100 us: per call, per tile, per expert) are a linear
#: fit of a rank's expert call time at each cost tile.
SPLIT_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_SPLIT"
SPLIT = os.environ.get(SPLIT_ENV, "").strip() == "1"
SPLIT_COSTS = {8: (816, 188, 194), 16: (816, 188, 194), 32: (810, 148, 253), 64: (810, 148, 253)}
MAXSPLIT = 16
#: Most greedy moves per call (``MUSESPARK_OPEN_TEP8_SHARED_EP_SPLIT_MOVES``, 1..16, default 4).
SPLIT_MOVES = max(
    1, min(MAXSPLIT, int(os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_SPLIT_MOVES", "") or 4))
)


def runs_on_rowbal(flat: List[int], ranks: int, tile: int) -> Dict[int, int]:
    """Expert -> the rank that runs it under ``ROWBAL`` (the fast CUDA program's integers), in plain Python."""
    size = RING_SIZES[ranks]
    _, ct, ce = SPLIT_COSTS[tile]
    cnt: Dict[int, int] = {}
    for e in flat:
        if e >= 0:
            cnt[e] = cnt.get(e, 0) + 1
    w = {e: ce + ct * (-(-n // tile)) for e, n in cnt.items()}
    load = [sum(w.get(b * size + i, 0) for i in range(size)) for b in range(ranks)]
    x = balance_ring(load)[1]
    out = {}
    for b in range(ranks):
        moved = 0
        for i in range(size - 1, -1, -1):
            e = b * size + i
            if e not in cnt:
                continue
            if moved + w[e] <= x[b]:
                out[e] = (b + 1) % ranks
                moved += w[e]
            else:
                out[e] = b
    return out


def place_split_reference(
    flat: List[int], rank: int, ranks: int, tile: int, moves: int = 0
) -> Tuple[List[int], List[int]]:
    """``(local ids, slot ranks)`` of the count rule followed by the greedy token split, in plain Python (the CUDA
    program's integers and tie-breaks)."""
    size = RING_SIZES[ranks]
    ca_, ct, ce = SPLIT_COSTS.get(tile, SPLIT_COSTS[16])
    er = runs_on([e for e in flat if e >= 0], ranks)
    cnt: Dict[int, int] = {}
    for e in flat:
        if e >= 0:
            cnt[e] = cnt.get(e, 0) + 1
    n_own = {e: (n if er[e] == e // size else 0) for e, n in cnt.items()}
    n_suc = {e: (0 if er[e] == e // size else n) for e, n in cnt.items()}
    cdiv = lambda a, b: -(-a // b)  # noqa: E731

    def rank_cost(q):
        c = k = 0
        for i in range(size):
            no = n_own.get(q * size + i, 0)
            ns = n_suc.get(((q - 1) % ranks) * size + i, 0)
            if no:
                c += ce + ct * cdiv(no, tile)
                k += 1
            if ns:
                c += ce + ct * cdiv(ns, tile)
                k += 1
        return c + (ca_ if k else 0)

    cost = [rank_cost(q) for q in range(ranks)]
    for _ in range(moves or SPLIT_MOVES):
        a = max(range(ranks), key=lambda q: (cost[q], -q))
        ca = cost[a]
        best = None
        for lane in range(2 * size):
            own = lane < size
            i = lane if own else lane - size
            blk = a if own else (a - 1) % ranks
            e = blk * size + i
            alt = (a + 1) % ranks if own else blk
            n = (n_own if own else n_suc).get(e, 0)
            m = (n_suc if own else n_own).get(e, 0)
            cb = cost[alt]
            k = 1
            while n > 0 and (k - 1) * tile < n:
                mv = min(n, k * tile)
                na = ca - ct * (cdiv(n, tile) - cdiv(n - mv, tile)) - (ce if mv == n else 0)
                nb = (
                    cb
                    + ct * (cdiv(m + mv, tile) - cdiv(m, tile))
                    + (ce if m == 0 else 0)
                    + (ca_ if cb == 0 else 0)
                )
                key = (max(na, nb), lane)
                if best is None or key < best[0]:
                    best = (key, own, e, alt, mv, na, nb)
                k += 1
        if best is None or best[0][0] >= ca:
            break
        _, own, e, alt, mv, na, nb = best
        if own:
            n_own[e] -= mv
            n_suc[e] = n_suc.get(e, 0) + mv
        else:
            n_suc[e] -= mv
            n_own[e] = n_own.get(e, 0) + mv
        cost[a], cost[alt] = na, nb
    seen: Dict[int, int] = {}
    local, where = [], []
    for s, e in enumerate(flat):
        if e < 0:
            local.append(2 * size)
            where.append(-1)
            continue
        blk, i = divmod(e, size)
        idx = seen.get(e, 0)
        seen[e] = idx + 1
        r = blk if idx < n_own.get(e, 0) else (blk + 1) % ranks
        where.append(r)
        local.append(
            (i if blk == rank else size + i) if r == rank else 2 * size + e % (EXPERTS - 2 * size)
        )
    return local, where


#: ``MUSESPARK_OPEN_TEP8_SHARED_EP_EPLB_WIN64=1`` (kernels/shared_ep/eplb.py WIN64): EPLB windows of 33..64 stack rows
#: (16 domain ranks); the CUDA programs then scan the window in two warp passes (``#if WINT > 32``).
WIN64 = os.environ.get("MUSESPARK_OPEN_TEP8_SHARED_EP_EPLB_WIN64", "").strip() == "1"


class SharedEpAssignCuda:
    """``shared_ep_assign``'s placement and tables from one NVRTC CTA (``ASSIGN_ENV=cuda``); same call and returns."""

    def __init__(self):
        self._fn = {}

    def _function(
        self,
        ranks: int,
        device: torch.device,
        split: bool = True,
        window: int = 0,
        slots: int = CUDA_SLOTS[0],
        fast: bool = False,
        rowbal: int = 0,
        pad: bool = False,
        trigger: bool = False,
    ):
        """``window``: 0 without EPLB, else the call's window (stack rows) of the EPLB build; ``rowbal``: the
        ``ROWBAL`` cost tile of the fast build (0: the count rule); ``trigger``: the ``FC1_TRIGGER`` build."""
        key = (
            (ranks, device.index, bool(split), int(window), int(slots))
            + (("fast",) if fast else ())
            + ((("rowbal", int(rowbal)),) if rowbal else ())
            + (("pad",) if pad else ())
            + (("fc1_trigger",) if trigger else ())
        )
        if key not in self._fn:
            from cuda.bindings import driver as cu
            from cuda.bindings import nvrtc

            def chk(r):
                if int(r[0]) != 0:
                    raise RuntimeError(f"shared_ep_assign_cuda: CUDA/NVRTC error {r!r}")
                return r[1] if len(r) == 2 else None

            major, minor = torch.cuda.get_device_capability(device)
            prog = chk(
                nvrtc.nvrtcCreateProgram(
                    (_CUDA_SRC_FAST if fast else _CUDA_SRC).encode(),
                    b"shared_ep_assign.cu",
                    0,
                    [],
                    [],
                )
            )
            opts = [
                f"--gpu-architecture=sm_{major}{minor}".encode(),
                b"-std=c++17",
                f"-DRANKS={ranks}".encode(),
                f"-DMAX_SLOTS={int(slots)}".encode(),
                f"-DSPLIT_CODE={int(bool(split))}".encode(),
            ]
            if window:
                opts += [b"-DEPLB=1", f"-DWINT={int(window)}".encode()]
            if rowbal:
                _, ct, ce = SPLIT_COSTS[int(rowbal)]
                opts += [
                    b"-DROWBAL=1",
                    f"-DRB_TILE={int(rowbal)}".encode(),
                    f"-DRB_T={ct}".encode(),
                    f"-DRB_E={ce}".encode(),
                ]
            if pad:
                assert fast, "the padding rows are written by the fast build"
                opts.append(b"-DPAD_SPREAD=1")
            if trigger:
                opts.append(b"-DFC1_TRIGGER=1")
            r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            if int(r[0]) != 0:
                n = chk(nvrtc.nvrtcGetProgramLogSize(prog))
                log = b" " * n
                nvrtc.nvrtcGetProgramLog(prog, log)
                raise RuntimeError(
                    "shared_ep_assign_cuda NVRTC compile failed:\n" + log.decode(errors="replace")
                )
            n = chk(nvrtc.nvrtcGetCUBINSize(prog))
            cubin = b" " * n
            chk(nvrtc.nvrtcGetCUBIN(prog, cubin))
            with torch.cuda.device(device):
                module = chk(cu.cuModuleLoadData(cubin))
                fn = chk(
                    cu.cuModuleGetFunction(
                        module, b"shared_ep_assign_fast" if fast else b"shared_ep_assign_cuda"
                    )
                )
            self._fn[key] = (cu, module, fn)
        return self._fn[key]

    def __call__(
        self,
        selected: torch.Tensor,
        weights: torch.Tensor,
        rank: int,
        ranks: int,
        meta_tile: Optional[int] = None,
        pdl: bool = False,
        split: Optional[bool] = None,
        loads: Optional[torch.Tensor] = None,
        split_min_slots: int = 0,
        cost_tile: Optional[int] = None,
        eplb: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
        fast: Optional[bool] = None,
        rowbal: Optional[int] = None,
        pad: Optional[bool] = None,
        trigger: bool = False,
    ):
        """``split_min_slots``: the split runs only when the call's valid slots (every group's) reach it; ``cost_tile``:
        the split's cost tile (default ``meta_tile``). Both must be the same on every rank of the domain. ``eplb``:
        ``(tables, ctl, window)`` of ``eplb_tables`` (online expert placement; needs ``loads``). ``fast`` /
        ``rowbal`` / ``pad``: override ``ASSIGN_FAST`` / ``ROWBAL`` / the fast build's padding rows (tests).
        ``trigger`` (with ``pdl``; ``MUSESPARK_OPEN_TEP8_SHARED_EP_FC1_PDL``): the kernel triggers its programmatic
        dependent (the expert call's FC1) right after its own dependency wait, so FC1 is resident before the placement
        ends; FC1 still waits for the placement's completion before any read. Launch only: bitwise."""
        import ctypes

        if split is None:
            split = SPLIT

        assert ranks in RING_SIZES and selected.numel() <= MAX_SLOTS
        assert eplb is None or loads is not None, "EPLB counts calls in the loads accumulator"
        block = RING_SIZES[ranks]
        window = 2 * block if eplb is None else int(eplb[2])
        assert window <= (64 if WIN64 else 32), (
            "one warp scans the window (two passes up to 64 with EPLB_WIN64=1)"
        )
        dev = selected.device
        num_slots = selected.numel()
        local_ids = torch.empty_like(selected, dtype=torch.int32)
        weights_bf16 = torch.empty(selected.shape, dtype=torch.bfloat16, device=dev)
        stats = torch.empty(2 * ranks, dtype=torch.int32, device=dev)
        srcmask = torch.empty(selected.shape[0], dtype=torch.int32, device=dev)
        meta = None
        if meta_tile is not None:
            rows = selected.shape[0]
            sizes = meta_sizes(rows, window, meta_tile)
            meta = {
                name: torch.empty(count, dtype=torch.int32, device=dev)
                for name, count in sizes.items()
            }
        fast = (ASSIGN_FAST if fast is None else bool(fast)) and not split
        rowbal = int(ROWBAL if rowbal is None else rowbal)
        if rowbal:
            assert fast and eplb is None and rowbal in SPLIT_COSTS, (
                f"{ROWBAL_ENV} needs {ASSIGN_FAST_ENV}=1, no token split and no EPLB"
            )
        pad = (fast if pad is None else bool(pad)) and meta is not None
        if pad:
            assert fast, f"the padding rows need {ASSIGN_FAST_ENV}=1 and no token split"
        cu, _, fn = self._function(
            ranks,
            dev,
            bool(split),
            window if eplb is not None else 0,
            next(c for c in CUDA_SLOTS if num_slots <= c),
            fast,
            rowbal,
            pad,
            bool(trigger) and bool(pdl),
        )
        ctile = int(cost_tile or meta_tile or 8)
        assert ctile in (8, 16, 32, 64), "the split's cost tile: 8..64"
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX = cfg.gridDimY = cfg.gridDimZ = 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 512, 1, 1
        if fast:
            cfg.gridDimX, cfg.blockDimX = ASSIGN_FAST_CTAS, ASSIGN_FAST_NT
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        attrs = []
        if pdl:
            a = cu.CUlaunchAttribute()
            a.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            a.value.programmaticStreamSerializationAllowed = 1
            attrs.append(a)
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        vp, ii = ctypes.c_void_p, ctypes.c_int
        m = meta if meta is not None else {name: stats for name in META_FIELDS}
        vals = (
            selected.data_ptr(),
            weights.data_ptr(),
            local_ids.data_ptr(),
            weights_bf16.data_ptr(),
            stats.data_ptr(),
            int(rank),
            int(num_slots),
            m["e2p"].data_ptr(),
            m["p2t"].data_ptr(),
            m["c2b"].data_ptr(),
            m["c2m"].data_ptr(),
            m["nnc"].data_ptr(),
            m["tnp"].data_ptr(),
            srcmask.data_ptr(),
            int(meta_tile or 8),
            int(meta is not None),
            int(bool(pdl)),
            int(bool(split)),
            *SPLIT_COSTS.get(ctile, SPLIT_COSTS[16]),
            int(SPLIT_MOVES),
            loads.data_ptr() if loads is not None else 0,
            int(split_min_slots),
            ctile,
            eplb[0].data_ptr() if eplb is not None else 0,
            eplb[1].data_ptr() if eplb is not None else 0,
            int(loads is not None and loads.numel() > EXPERTS + 1),
        )
        types = (
            vp,
            vp,
            vp,
            vp,
            vp,
            ii,
            ii,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            vp,
            ii,
            ii,
            ii,
            ii,
            ii,
            ii,
            ii,
            ii,
            vp,
            ii,
            ii,
            vp,
            vp,
            ii,
        )
        r = cu.cuLaunchKernelEx(cfg, fn, (vals, types), 0)
        if int(r[0]) != 0:
            raise RuntimeError(f"shared_ep_assign_cuda launch: {r!r}")
        if meta is not None:
            meta["e2p"] = meta["e2p"].view(selected.shape[0], TOP_K)
            meta["rows"] = selected.shape[0]
            meta["tile"] = meta_tile
            meta["srcmask"] = srcmask
            return local_ids, weights_bf16, stats, meta
        return local_ids, weights_bf16, stats


shared_ep_assign_cuda = SharedEpAssignCuda()
