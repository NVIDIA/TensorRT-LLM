# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``context_fuse_fmha``: the owned FUSE kernel as the first kernel choice of the global layers'
context route, decided per call.

``context_gen_fmha`` (``kernels/context_gen_fmha``) gives every global layer a context route
(``route.LayerContextFmha``): on a pure context step it picks the trtllm-gen generation kernel where
its cost model predicts a gain, the built-in context kernel otherwise. This path re-classes that
route as ``LayerContextFmhaFuse``: on the same eligible calls (same ``eligible``: a pure context
step, the fused BF16 operand, FP8 KV, pages of 32, not inside a capture -- the BCG rules of the
context route are unchanged) it first asks this module's cost model; where FUSE is predicted
faster by at least the GPU's routing margin (``Constants.min_gain``) than the estimate of whatever the context route
would otherwise run, the call runs FUSE (``kernel.BoundFuse``: the engine's context preprocess, the query
fold, the FUSE kernel, the engine's postprocess); otherwise the context route decides as before,
bitwise as without this path.

The cost model (all host arithmetic on the call's per-request lengths, cached per length tuple, so
the 16 global layers of a step pay it once):

* FUSE: the kernel's static schedule -- units (request, KV head, 32 new tokens), CTA ``b`` runs table rows
  ``b, b + G, ...`` with ``G = min(SMs, units)``; a unit of ``n`` 128-key tiles costs ``tile_cycles * n + unit_cycles``;
  the call costs its slowest CTA plus ``launch_cycles``, at ``clock_mhz`` (per GPU: ``CONSTANTS``, with how each was
  fitted). The table is the order the bound call runs (``order_units``) where the GPU's terms were fitted on it
  (``fuse_served_order``: sm103), else the request-major table (sm107's fit; the bound order only shortens it).
* The alternative: on sm103 an estimate of the built-in context kernel (``alt_estimate``: its work items -- request,
  256-row query tile, query head -- dealt to the SMs, ``builtin_busiest_rows``); on sm107 the context route's two
  kernels in its own work units (key rows per query head: ``ctx_work`` / ``gen_work`` of ``kernels/context_gen_fmha``),
  per request the smaller of the two, at ``alt_work_per_us`` -- the best rate the context route reached on the GPU's
  measured cases, so that estimate is at most their measured time on every one of them.

The margin covers the two terms' errors: on sm107 ``min_gain`` 5 % against the optimistic alternative; on sm103 the
margin of the refit (``CONSTANTS`` note): no measured call where the built-in is more than 1 % faster goes to FUSE.
"""

from __future__ import annotations

import collections
import dataclasses
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm.logger import logger

from ...dispatch import TAG
from ..context_gen_fmha import route as _gen_route


@dataclasses.dataclass(frozen=True)
class Constants:
    """One GPU's cost-model constants: FUSE's cost per 128-key tile of a unit (per MMA K), per unit and per launch
    (cycles of the slowest CTA) and the clock the cycles are converted at; the context route's best rate (key rows
    per query head and request per microsecond); the MMA K served there."""

    tile_cycles: Dict[int, float]
    unit_cycles: float
    launch_cycles: float
    clock_mhz: float
    alt_work_per_us: float
    served_mma_k: int
    #: Whether ``alt_work_per_us`` was measured on both context-route kernels (True) or on the generation kernel
    #: only (False: FUSE is then considered only for calls the context route gives the generation kernel, where
    #: the rate is a measurement).
    alt_covers_context_kernel: bool = True
    #: Whether the alternative is the built-in context kernel alone (its rate measured with the generation route off for
    #: context calls, ``context_gen_fmha.route.GENERATION_ROUTE_FOR_CONTEXT``), else the cheaper of the two kernels.
    #: Where the generation route is off but this is False (sm107: its rate is not re-measured), the estimate keeps
    #: the generation kernel's work, i.e. stays optimistic for the alternative: fewer calls go to FUSE, none wrongly.
    alt_context_only: bool = False
    #: Whether ``fuse_us`` takes the busiest CTA of the order the bound call runs (``round_lpt``, the order the terms
    #: were fitted on) or of the request-major walk (sm107's fit).
    fuse_served_order: bool = False
    #: The built-in context kernel's time as an estimate, ``(us per weighted key row of the busiest SM, us per call,
    #: reuse, reuse tiles)`` of ``builtin_busiest_rows``; None: the best-rate bound ``alt_work_per_us``
    #: (``alternative_us``; ``alt_work_per_us`` is then unused).
    alt_estimate: Optional[Tuple[float, float, float, int]] = None
    #: The routing margin: FUSE needs a predicted gain of at least this over the alternative's estimate.
    min_gain: float = 0.05


#: The constants per GPU (SM number).
#: sm107 (VR): fitted on the slowest CTA's measured cycle count (the kernel's own clock64 record) of seven shapes,
#: 1 x 64 @ 256 to 5 x 1,600 @ 139,008, converted at ``clock_mhz``: within +3.7 / -5.6 % of every one;
#: the alternative's rate is the best either context-route kernel reached on 33 measured cases (10.67 / 10.63 at
#: 5 x 3,000 @ 100,000 and 5 x 1,440 @ 139,008). Served MMA K 64: the same accuracy as K = 32 to about five digits
#: and 0.6-0.9 % slower isolated, with lower dynamic energy per (query,
#: key) pair) in a power-limited prefill step; an in-step A/B decided it.
#: sm103 (GB300: 10 shapes, CUDA-event median per call):
#: least squares on the call time of the slowest CTA's tiles and units, 0.9481 us per tile, 6.179 us per unit,
#: 29.40 us per call, written as cycles at ``clock_mhz``; within -0.9 / +3.3 % of every shape. The
#: alternative's rate is the generation-kernel route's best on the same shapes (4.68 at 5 x 1,664 @ 139,008), so
#: only calls the context route gives the generation kernel are considered (a fresh 1 x 8,192 chunk goes to the
#: built-in context kernel: FUSE there measured +23 ms per 8,192-token prefill step); MMA K 32 is
#: the only sm_103a build. Fitted on the VR schedule; the GB300 schedule (library ``TARGET_DEFINES``) is
#: 4.6 % faster at the 8k call, so the model is that much pessimistic for FUSE (conservative: it only moves calls
#: within the 5 % margin toward the generation kernel).
#: sm103 recalibrated for the FP32-softmax build (SM32) with the generation route off for context calls (12 shapes
#: 5 x 16 @ 139,008 .. 2 x 1,504 @ 500,000): the per-tile cost refitted with the unit and call terms
#: kept, 0.9118 us per tile (within -5.0 / +1.0 % of every shape); the alternative is now the built-in context kernel
#: alone, at its best measured rate on those shapes (5.29 at 1 x 4,096 @ 139,008), so every call is considered (the
#: context kernel's padded 256-row tiles lose to FUSE's 32-token units on short chunks: 5 x 16 @ 139,008 1.08 vs
#: 5.13 ms). Replay on the 12 shapes: FUSE where measured faster on 10 of 11, the context kernel on the one where it
#: is faster; the one miss (5 x 1,000 @ 139,008, FUSE 1.9 % faster) is inside the 5 % margin.
#: sm103 refit (build with REGBAL + RSUM2 + round-LPT order + the built-in's e4m3 queries). The former terms
#: declined FUSE on about half the served steps where it was 1-19 % faster: the FUSE term was 5.6-13 % pessimistic (fit
#: before REGBAL + RSUM2 and the order), the built-in at its best rate optimistic on single and deep calls, and the
#: margin 5 %. Data: 131 calls (a single-request grid of chunks 64-8,192 over prefixes
#: 0-700 k, fresh / shallow / mixed calls, and 36 pair-weighted rank-steps of a served workload), one GB300,
#: CUDA-event medians, FUSE as the bound call runs it, the built-in context kernel's FMHA from torch.profiler:
#: * FUSE: least squares (relative) on the busiest CTA of the served order (``fuse_served_order``; fixed point of the
#:   order and the terms): 0.86372 us per tile, 2.9715 us per unit, 31.529 us per call; within -6.3 / +9.7 % (the
#:   extremes are fresh 128-1,024 chunks, where the built-in wins by 60-530 %).
#: * Built-in: 2.9294e-5 us per key row of the busiest SM + 5.908 us per call, a request's key rows weighted by
#:   ``1 - 0.07 min(T, 16) / 16`` (``T`` its 256-row query tiles: the built-in reuses a request's K / V across them;
#:   picked on a grid of 0.03-0.10 x 8-32 at the centre of the region with no wrong decision); within -31 / +15 %.
#: * Margin 0.025: the smallest with no call where the built-in measured more than 1 % faster routed to FUSE.
#: Held out: 69 calls (short chunks at 25-100 k and 40 pair-weighted rank-steps of another served workload
#: with another chunk split): no wrong decision, no call FUSE wins by more than 1 % declined; the served samples
#: run 0.9605 / 0.9756 x the former route's time (oracle 0.9602 / 0.9755).
CONSTANTS: Dict[int, Constants] = {
    107: Constants(
        tile_cycles={32: 1295.0, 64: 1305.0},
        unit_cycles=6250.0,
        launch_cycles=3000.0,
        clock_mhz=2364.0,
        alt_work_per_us=10.7,
        served_mma_k=64,
    ),
    103: Constants(
        tile_cycles={32: 0.86372 * 2070.0},
        unit_cycles=2.9715 * 2070.0,
        launch_cycles=31.529 * 2070.0,
        clock_mhz=2070.0,
        alt_work_per_us=5.29,
        served_mma_k=32,
        alt_covers_context_kernel=True,
        alt_context_only=True,
        fuse_served_order=True,
        alt_estimate=(2.9294e-5, 5.908, 0.07, 16),
        min_gain=0.025,
    ),
}


def constants(sm: int) -> Constants:
    """The cost-model constants of a GPU (``CONSTANTS``; SM number, ``(10, 3)`` -> 103).

    Raises:
        ValueError: on a GPU without measured constants.
    """
    if sm not in CONSTANTS:
        raise ValueError(
            f"context_fuse_fmha has no cost-model constants for sm{sm} (measured: {sorted(CONSTANTS)})"
        )
    return CONSTANTS[sm]


#: Query heads, KV heads, unit tokens and key tile of the kernel.
HEADS, KV_HEADS, UNIT_TOKENS, KEY_TILE = 128, 16, 32, 128


def unit_tiles(q_lens: Sequence[int], kv_lens: Sequence[int]) -> np.ndarray:
    """The 128-key tile count of every unit, in the kernel's order (request, KV head, 32-token block), int64."""
    parts = []
    for n, kv in zip(q_lens, kv_lens):
        n, prefix = int(n), int(kv) - int(n)
        last = np.minimum(np.arange(0, n, UNIT_TOKENS, dtype=np.int64) + (UNIT_TOKENS - 1), n - 1)
        parts.append(np.tile((prefix + last) // KEY_TILE + 1, KV_HEADS))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def round_lpt(
    tiles: Sequence[int], grid: int, per_tile: float, per_unit: float
) -> Tuple[np.ndarray, float]:
    """The static unit order the kernel runs: ``(order, busiest)``, ``order[i]`` = the unit (index into ``tiles``, which
    is in ``tables``' request-major order) at table position ``i`` (CTA ``i % grid``'s ``i // grid``-th unit),
    ``busiest`` = the slowest CTA's cost.

    Balanced order: units sorted by decreasing tile count (stable: ties keep request / KV head / token order, so CTAs
    running at the same time share a request's pages); the last partial round (``U % grid`` units, which the strided
    walk gives CTAs ``0 ..``) takes the smallest units and is placed first; then each full round, largest first, gives
    its largest unit to the CTA least loaded so far (ties: the lower CTA). Used only where it beats the request-major
    walk (else ``order`` is the identity). Every unit writes only its own output rows, so no order changes an output bit
    (an earlier variant of this order: bitwise on 11 shapes, timing within ~1 % of the model; a
    mixed-depth call's request-major busiest CTA carries a deep request's extra unit plus its share of the shallow
    ones).

    The last result is kept (``_LAST_ORDER``): a FUSE call's decision (``fuse_us``) and its binding (``order_units``)
    ask for the same order, once per step."""
    t = np.asarray(tiles, dtype=np.int64)
    n = len(t)
    if n == 0:
        return np.arange(0), 0.0
    key = (t.tobytes(), int(grid), float(per_tile), float(per_unit))
    if _LAST_ORDER and _LAST_ORDER[0] == key:
        return _LAST_ORDER[1].copy(), _LAST_ORDER[2]
    order, busiest = _round_lpt(t, int(grid), per_tile, per_unit)
    _LAST_ORDER[:] = [key, order, busiest]
    return order.copy(), busiest


#: ``round_lpt``'s last ``[key, order, busiest]`` (one entry; empty before the first call).
_LAST_ORDER: list = []


def _round_lpt(
    t: np.ndarray, grid: int, per_tile: float, per_unit: float
) -> Tuple[np.ndarray, float]:
    n = len(t)
    cost = per_tile * t.astype(np.float64) + per_unit
    base = np.zeros(grid, dtype=np.float64)
    np.add.at(base, np.arange(n) % grid, cost)
    idx = np.argsort(-t, kind="stable")
    load = np.zeros(grid, dtype=np.float64)
    order = np.empty(n, dtype=np.int64)
    full = n - n % grid
    tail = idx[full:]
    order[full:] = tail
    load[: len(tail)] += cost[tail]
    for k in range(0, full, grid):
        blk = idx[k : k + grid]
        ctas = np.argsort(load, kind="stable")
        order[k + ctas] = blk
        load[ctas] += cost[blk]
    if load.max() < base.max():
        return order, float(load.max())
    return np.arange(n), float(base.max())


def request_unit_tiles(reqs: np.ndarray, units: np.ndarray) -> np.ndarray:
    """The 128-key tile count of every row of a ``tables`` units array (``reqs`` / ``units`` int ``[B, 4]`` / ``[U,
    4]``)."""
    r = reqs[units[:, 0]]
    prefix = r[:, 2] - r[:, 1]
    last = np.minimum(units[:, 2] + UNIT_TOKENS - 1, r[:, 1] - 1)
    return (prefix + last) // KEY_TILE + 1


def order_units(reqs: Any, units: Any, sms: int, mma_k: int, sm: int) -> Any:
    """``units`` (a ``tables`` units tensor, any subset of a call's units) re-ordered as ``round_lpt`` gives them for a
    grid of ``min(sms, U)``: the table the kernel walks. Host tensors in, host tensor out."""
    u = units.numpy()
    if len(u) <= 1:
        return units
    c = constants(sm)
    order, _ = round_lpt(
        request_unit_tiles(reqs.numpy(), u),
        min(int(sms), len(u)),
        c.tile_cycles[mma_k],
        c.unit_cycles,
    )
    if np.array_equal(order, np.arange(len(u))):
        return units
    return units[torch.from_numpy(order)]


def fuse_us(q_lens: Sequence[int], kv_lens: Sequence[int], sms: int, mma_k: int, sm: int) -> float:
    """Predicted FUSE time of a call on GPU ``sm`` (microseconds): its slowest CTA under the static schedule of the
    table the GPU's terms were fitted on: the bound call's order (``round_lpt``) where ``fuse_served_order``, else the
    request-major table (``order_units`` only shortens it)."""
    tiles = unit_tiles(q_lens, kv_lens)
    if len(tiles) == 0:
        return 0.0
    c = constants(sm)
    grid = min(int(sms), len(tiles))
    per_tile = c.tile_cycles[mma_k]
    if c.fuse_served_order:
        _, busiest = round_lpt(tiles, grid, per_tile, c.unit_cycles)
        return (busiest + c.launch_cycles) / c.clock_mhz
    cost = np.zeros(grid, dtype=np.float64)
    np.add.at(
        cost, np.arange(len(tiles)) % grid, per_tile * tiles.astype(np.float64) + c.unit_cycles
    )
    return (float(cost.max()) + c.launch_cycles) / c.clock_mhz


def builtin_busiest_rows(
    q_lens: Sequence[int],
    kv_lens: Sequence[int],
    sms: int,
    reuse: float = 0.0,
    reuse_tiles: int = 1,
) -> float:
    """Weighted key rows of the busiest SM when the built-in context kernel's work items -- (request, 256-row query
    tile, query head), each over the keys its tile's last row sees, times 256 rows, times the request's weight ``1 -
    reuse * min(T, reuse_tiles) / reuse_tiles`` (``T`` its query tiles) -- are dealt tile by tile in request / tile
    order: a tile's ``HEADS`` equal items (its query heads) give every SM ``HEADS // sms`` and the ``HEADS % sms``
    least-loaded SMs one more (ties are between equal loads, so the loads' multiset, and the maximum, do not depend on
    them)."""
    load = np.zeros(int(sms), dtype=np.float64)
    full, rest = divmod(HEADS, len(load))
    for n, kv in zip(q_lens, kv_lens):
        n, prefix = int(n), int(kv) - int(n)
        tiles = (n + 255) // 256
        weight = 1.0 - reuse * min(tiles, reuse_tiles) / reuse_tiles
        for i in range(tiles):
            rows = 256.0 * (prefix + min(256 * (i + 1), n)) * weight
            if full:
                load += full * rows
            if rest:
                load[np.argpartition(load, rest - 1)[:rest]] += rows
    return float(load.max())


def alternative_us(
    q_lens: Sequence[int], kv_lens: Sequence[int], sm: int, sms: Optional[int] = None
) -> float:
    """Time of the context route's own choice on GPU ``sm`` (microseconds). Where the GPU has ``alt_estimate`` (sm103):
    the built-in context kernel's estimate, ``a * builtin_busiest_rows + b`` on ``sms`` SMs. Otherwise the optimistic
    bound: per request the cheaper of the context and generation kernels' work (the context kernel's alone where the
    GPU's ``alt_context_only``), at their best measured rate."""
    c = constants(sm)
    if c.alt_estimate is not None:
        if sms is None:
            raise ValueError(f"context_fuse_fmha: sm{sm}'s built-in estimate needs the SM count")
        if not q_lens:
            return 0.0
        per_row, per_call, reuse, reuse_tiles = c.alt_estimate
        return per_row * builtin_busiest_rows(q_lens, kv_lens, sms, reuse, reuse_tiles) + per_call
    with_gen = not c.alt_context_only
    work = 0.0
    for n, kv in zip(q_lens, kv_lens):
        n, prefix = int(n), int(kv) - int(n)
        tiles = float((n + 255) // 256)
        ctx = 256.0 * (tiles * prefix + 256.0 * tiles * (tiles - 1.0) / 2.0 + n)
        if with_gen and prefix > 0 and n > 0:
            gen = n * (prefix + (n + 1.0) / 2.0) * (1.045 + 0.25 * n / prefix)
            ctx = min(ctx, gen)
        work += ctx
    return work * HEADS / (constants(sm).alt_work_per_us * 1e6)


def prefers_fuse(
    q_lens: Sequence[int], kv_lens: Sequence[int], sms: int, mma_k: int, sm: int
) -> bool:
    """Whether FUSE is predicted at least the GPU's ``min_gain`` faster than the context route's choice on GPU ``sm``
    (``alternative_us``). Where the alternative's rate covers the generation kernel only, only the calls on which that
    rate was measured are considered: those sm107's pair cost gives the generation kernel
    (``context_gen_fmha.route.prefers_generation_kernel`` with ``sm=107``, on the call's longest chunk and KV). On sm103
    the context route itself runs the context kernel on some of them (its GB300 pair cost, ``PAIR_COST[103]``); FUSE's
    set is unchanged by that."""
    if not q_lens or min(int(n) for n in q_lens) < 1:
        return False
    if not constants(sm).alt_covers_context_kernel and not _gen_route.prefers_generation_kernel(
        max(int(n) for n in q_lens), max(int(kv) for kv in kv_lens), sm=107
    ):
        return False
    return fuse_us(q_lens, kv_lens, sms, mma_k, sm) <= (
        1.0 - constants(sm).min_gain
    ) * alternative_us(q_lens, kv_lens, sm, sms)


def served_us(
    q_lens: Sequence[int], kv_lens: Sequence[int], sms: int, mma_k: int, sm: int
) -> float:
    """The predicted time (us) of what this route runs on the call without the ``context_mi_fmha`` ctx lever: FUSE's
    term where ``prefers_fuse``, the alternative's otherwise (the comparison MI's choice is made against)."""
    if prefers_fuse(q_lens, kv_lens, sms, mma_k, sm):
        return fuse_us(q_lens, kv_lens, sms, mma_k, sm)
    return alternative_us(q_lens, kv_lens, sm, sms)


def fuse_ratio(
    q_lens: Sequence[int], kv_lens: Sequence[int], sms: int, mma_k: int, sm: int
) -> float:
    """FUSE's predicted time on a call over the alternative's (``fuse_us / alternative_us``, the terms ``prefers_fuse``
    compares), 1.0 on a call with no alternative work. ``ctx_head_split``'s plan charges a split owner's remaining work
    at max(1, ratio)."""
    if not q_lens or min(int(n) for n in q_lens) < 1:
        return 1.0
    alt = alternative_us(q_lens, kv_lens, sm, sms)
    if alt <= 0.0:
        return 1.0
    return fuse_us(q_lens, kv_lens, sms, mma_k, sm) / alt


def fuse_refusal(attention: Any) -> Optional[str]:
    """Why FUSE cannot serve this layer's context steps (beyond the context route's own refusals),
    or None: the kernel is built for 128 query and 16 KV heads of width 64 per rank."""
    if (
        attention.num_heads != HEADS
        or attention.num_key_value_heads != KV_HEADS
        or attention.head_dim != 64
    ):
        return (
            f"{attention.num_heads} query / {attention.num_key_value_heads} KV heads of width "
            f"{attention.head_dim} per rank, not 128 / 16 of 64"
        )
    return None


class Engagement:
    """Context steps by the kernel that served them (counted on the lowest global layer, so once per
    step), with their tokens; one INFO line every ``every`` steps."""

    def __init__(self, every: int = 1024) -> None:
        self.every = every
        self.steps: Dict[str, int] = collections.Counter()
        self.tokens: Dict[str, int] = collections.Counter()

    def note(self, choice: str, tokens: int) -> None:
        self.steps[choice] += 1
        self.tokens[choice] += int(tokens)
        total = sum(self.steps.values())
        if total % self.every == 0:
            logger.info(f"{TAG} dep8 context_fuse_fmha engagement: {self.describe()}")

    def describe(self) -> str:
        total = sum(self.steps.values())
        parts = [
            f"{name} {self.steps[name]} steps / {self.tokens[name]} tokens"
            for name in sorted(self.steps)
        ]
        tokens = sum(self.tokens.values())
        share = ""
        for label, prefix in (("FUSE", "fuse"), ("MI", "mi")):
            steps = sum(v for k, v in self.steps.items() if k.startswith(prefix))
            if label == "MI" and not steps:
                continue
            routed = sum(v for k, v in self.tokens.items() if k.startswith(prefix))
            if total and tokens:
                share += f"; {label}-routed share {steps / total:.1%} of steps, {routed / tokens:.1%} of tokens"
        return f"{total} pure context steps of the global layers: " + ", ".join(parts) + share


#: The process's tally (one rank per process).
ENGAGEMENT = Engagement()

#: Choice stamps: ``MUSESPARK_OPEN_DEP8_CTX_STAMPS=N`` (default 0 = off)
#: brackets the reporter layer's (the lowest global layer's) route choice of its first N eligible context calls with two
#: CUDA events on the compute stream. The GPU reaches the first once the work queued before the call is done and the
#: second only after the host has made the choice (the cost decisions, MI's and A+'s plans), so their elapsed time is
#: the GPU idle gap the choice exposes (about 0 while the host runs ahead). Rank-local summary, split-owner calls apart:
#: one INFO line every 64 stamped calls and when all N are read. Decision-neutral; off, the route reads one int; a no-op
#: while the stream captures a CUDA graph. A measurement tool: off in every render that is not a measurement.
STAMPS_ENV = "MUSESPARK_OPEN_DEP8_CTX_STAMPS"


class ChoiceStamps:
    """The choice-gap recorder of ``STAMPS_ENV`` (``LayerContextFmhaFuse.choose`` on the reporter layer)."""

    def __init__(self, limit: Optional[int] = None) -> None:
        if limit is None:
            try:
                limit = int(os.environ.get(STAMPS_ENV, "0") or "0")
            except ValueError:
                limit = 0
        self.limit = max(int(limit), 0)
        self.taken = 0
        self.pending: "collections.deque" = collections.deque()
        self.gaps: Dict[str, list] = {"owner": [], "other": []}
        self.kernels: Dict[str, int] = collections.Counter()
        self.reported = 0
        self.final = False

    def begin(self) -> Optional[torch.cuda.Event]:
        if self.taken >= self.limit:
            return None
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        return start

    def end(self, start: torch.cuda.Event, owner: bool, tokens: int, kernel: str) -> None:
        stop = torch.cuda.Event(enable_timing=True)
        stop.record()
        self.taken += 1
        self.pending.append((start, stop, bool(owner), int(tokens), kernel))
        self.drain()

    def drain(self) -> Optional[str]:
        """Read the completed pairs (no host wait); log a summary every 64 and once all ``limit`` are read."""
        while self.pending and self.pending[0][1].query():
            start, stop, owner, _, kernel = self.pending.popleft()
            self.gaps["owner" if owner else "other"].append(start.elapsed_time(stop) * 1e3)
            self.kernels[("owner " if owner else "") + kernel] += 1
        done = len(self.gaps["owner"]) + len(self.gaps["other"])
        last = self.taken >= self.limit and not self.pending and not self.final
        if not done or (done // 64 <= self.reported and not last):
            return None
        self.reported = done // 64
        self.final = self.final or last
        line = self.describe()
        logger.info(line)
        return line

    def describe(self) -> str:
        def stats(xs: list) -> str:
            if not xs:
                return "none"
            v = np.sort(np.asarray(xs))
            return (
                f"{len(v)} calls, gap p50 {np.percentile(v, 50):.1f} / p90 "
                f"{np.percentile(v, 90):.1f} / max {v[-1]:.1f} us"
            )

        return (
            f"{TAG} dep8 ctx choice stamps ({STAMPS_ENV}, {self.taken}/{self.limit} "
            f"stamped{', final' if self.final else ''}): "
            f"split owner calls: {stats(self.gaps['owner'])}; other calls: {stats(self.gaps['other'])}; kernels "
            f"{dict(self.kernels)}"
        )


#: The process's choice stamps (one rank per process).
STAMPS = ChoiceStamps()


def split_owner_call() -> bool:
    """Whether this rank's current global-layer call is its split owner call of an accepted ``ctx_head_split`` plan
    (``HeadSplitRuntime.owner_call``, set by ``Dep8Attention._attn_impl`` around the layer's call): such a call must run
    FUSE (its owner pushes the moved heads from inside the FUSE call)."""
    from ..head_split import runtime as _hs

    hs = _hs.ACTIVE
    return hs is not None and hs.owner_call() is not None


class LayerContextFmhaFuse(_gen_route.LayerContextFmha):
    """A global layer's context route with FUSE as its first choice (``choose``). Made by
    re-classing the layer's ``LayerContextFmha`` in place (``adopt``); ``eligible`` and ``armed`` are the
    context route's."""

    #: ``kernel.FuseKernel`` (decision cache, tables, the op entries).
    fuse: Any = None
    #: ``context_mi_fmha.MiKernel`` where the ctx lever ``context_mi_fmha`` is installed, else None.
    mi: Any = None
    #: Calls routed to FUSE (eager; tests read it).
    fused: int = 0
    #: Whether this layer counts the steps for ``ENGAGEMENT`` (the lowest global layer).
    reporter: bool = False

    @classmethod
    def adopt(
        cls, route: "_gen_route.LayerContextFmha", fuse: Any, reporter: bool
    ) -> "LayerContextFmhaFuse":
        if type(route) is not _gen_route.LayerContextFmha:
            raise TypeError(
                f"{TAG} dep8 context_fuse_fmha: unexpected context route {type(route).__name__}"
            )
        route.__class__ = cls
        route.fuse, route.fused, route.reporter, route.mi = fuse, 0, reporter, None
        return route

    def choose(self, attention: Any, q: Any, md: Any, output: Any):
        """MI where the ``context_mi_fmha`` ctx lever is installed, the call is not this rank's split owner call of a
        ``ctx_head_split`` plan, it is in MI's certified domain and MI's cost model predicts a gain over what this route
        runs otherwise; else FUSE where its cost model predicts a gain, or where this rank's ``ctx_head_split`` plan
        splits the call (its owner pushes from inside the FUSE call: ``forced_for_split_owner``); else the context
        route's own choice. With ``mi_head_split`` (A+) armed, a split owner call MI takes unsplit runs MI on its
        kept-head plan (``context_mi_fmha.decide_owner``; the owner pushes from inside ``BoundMiOwner.attend``). A
        helper's shares never come here (``head_split.runtime.helper_run`` runs them directly: MI's (16, 2) build under
        A+, else FUSE). On the reporter layer, ``STAMPS`` brackets the choice (``STAMPS_ENV``; off by default; never
        while the stream captures a CUDA graph: an event recorded there would land in the graph -- ``eligible`` already
        refuses a capturing stream, the bracket checks again)."""
        if not self.eligible(attention, q, md, output):
            return None
        if self.reporter and STAMPS.limit and not torch.cuda.is_current_stream_capturing():
            if STAMPS.pending:
                STAMPS.drain()
            start = STAMPS.begin()
            if start is not None:
                bound = self._choose_eligible(attention, q, md, output)
                STAMPS.end(
                    start,
                    split_owner_call(),
                    md.num_tokens,
                    bound.name if bound is not None else "builtin",
                )
                return bound
        return self._choose_eligible(attention, q, md, output)

    def _choose_eligible(self, attention: Any, q: Any, md: Any, output: Any):
        """``choose`` past the context route's eligibility."""
        n = md.num_contexts
        q_lens = tuple(int(x) for x in md.prompt_lens_cpu_runtime[:n].tolist())
        kv_lens = tuple(int(x) for x in md.kv_lens_runtime[:n].tolist())
        if self.mi is not None and not split_owner_call():
            fuse = self.fuse
            bound = self.mi.decide(
                q_lens,
                kv_lens,
                md.num_tokens,
                lambda: served_us(q_lens, kv_lens, fuse.sms, fuse.mma_k, fuse.sm),
            )
            if bound is not None:
                if self.reporter:
                    ENGAGEMENT.note(bound.name, md.num_tokens)
                logger.info_once(
                    f"{TAG} dep8 context_mi_fmha in use: layer {attention.layer_idx}, {n} requests, shortest chunk "
                    f"{min(q_lens)}, longest KV {max(kv_lens)}, plan {bound.plan.num_units} units "
                    f"/ {bound.plan.num_slots} "
                    f"partials",
                    key="musespark_open.dep8.context_mi_fmha.first_use",
                )
                return bound
        if self.mi is not None and getattr(self.mi, "aplus", False) and split_owner_call():
            # A+ (ctx lever mi_head_split): the split owner's call on MI's kept-head plan, else FUSE as before
            from .. import context_mi_fmha as _mi
            from ..head_split import runtime as _hs

            hs = _hs.ACTIVE
            call = hs.owner_call()
            fuse = self.fuse
            bound = _mi.decide_owner(
                self.mi,
                q_lens,
                kv_lens,
                md.num_tokens,
                call.index,
                hs.sink.role.kept_heads,
                fuse.mma_k,
                lambda: served_us(q_lens, kv_lens, fuse.sms, fuse.mma_k, fuse.sm),
            )
            if bound is not None:
                if self.reporter:
                    ENGAGEMENT.note(bound.name, md.num_tokens)
                return bound
        bound = self.fuse.decide(q_lens, kv_lens, md.num_tokens)
        if bound is None:
            bound = self.forced_for_split_owner(attention, q_lens, kv_lens, md.num_tokens)
        if bound is not None:
            self.fused += 1
            if self.reporter:
                ENGAGEMENT.note(bound.name, md.num_tokens)
            logger.info_once(
                f"{TAG} dep8 context_fuse_fmha in use: layer {attention.layer_idx}, {n} requests, "
                f"longest chunk {max(q_lens)}, longest KV {max(kv_lens)}, kernel {bound.name}",
                key="musespark_open.dep8.context_fuse_fmha.first_use",
            )
            return bound
        kernel = super().choose(attention, q, md, output)
        if self.reporter:
            chosen = kernel.name if kernel is not None else "builtin"
            ENGAGEMENT.note(chosen, md.num_tokens)
        return kernel

    def forced_for_split_owner(
        self, attention: Any, q_lens: Tuple[int, ...], kv_lens: Tuple[int, ...], tokens: int
    ):
        """FUSE for a call the cost model declines when it is this rank's owner call of an accepted ``ctx_head_split``
        plan (``HeadSplitRuntime.owner_call``, set by ``Dep8Attention._attn_impl`` around this layer's call): the plan
        was built with FUSE ELIGIBILITY (``head_split.fuse_eligible``), its helpers wait for this call's push, and a
        2-head share takes 12.5 % of the owner's work per helper, more than FUSE's measured 0.6-5 % on the declined
        shapes (prefix 32 k-250 k, chunks 2 k-8 k). None without such a call: the cost model alone decides
        then."""
        from ..head_split import runtime as _hs

        hs = _hs.ACTIVE
        if hs is None or hs.owner_call() is None:
            return None
        bound = self.fuse.decide_forced(q_lens, kv_lens, tokens)
        if bound is None:
            return None
        hs.counters["forced_fuse"] = hs.counters.get("forced_fuse", 0) + 1
        logger.info_once(
            f"{TAG} dep8 ctx_head_split: FUSE forced for split owner (the cost model declines this call): layer "
            f"{attention.layer_idx}, {len(q_lens)} requests, longest chunk {max(q_lens)}, longest KV {max(kv_lens)}",
            key="musespark_open.dep8.context_fuse_fmha.forced_split_owner",
        )
        return bound
