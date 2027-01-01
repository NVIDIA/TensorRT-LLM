# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expert placement learned online from a server's own traffic: in warmup, or for the whole run.

``MoeLoadBalancerConfig.warmup_placement`` keeps the MoE layers static load-balancer layers with
one slot per expert, or a replicated cover of the experts, and lets a controller re-place their
experts a bounded number of times at executor-step boundaries: per-layer expert counters run
from ``start_step``, a round runs every
``interval_steps`` after it once ``min_rows`` new rows are counted, and the placement is frozen
after ``max_migrations`` rounds. At ``deadline_step`` a last round runs on whatever was counted
since the previous one, then the placement is frozen.

A round, on every EP rank at the same step:

1. the counters are summed over the EP group;
2. rank 0 re-plans every layer from its current placement by swapping slots between heavy and
   light ranks (``plan_layer_swaps``), on the counted picks (``planner="lpt"``) or on each
   expert's modelled MegaMoE cost (``planner="cost"``), and broadcasts it;
3. the moved slots' per-slot tensors go GPU to GPU over a few-CTA NCCL communicator, one group of
   whole permutation cycles at a time through bounded staging, and are written back in place;
4. the balancer's device table and any backend expert -> slot table are rewritten in place and
   every slot that received an expert is checksummed.

Nothing moves to host memory and no buffer is reallocated, so CUDA graphs captured before a round
stay valid. A placement only changes which EP rank computes an expert.

The counters see the live rows of real requests only (``set_live_rows``: no attention-DP dummies or
CUDA-graph padding); with ``min_pos`` only the generation rows of requests that have produced at
least that many tokens, since early decode positions route unlike the rest of a response. Rows whose
router logits are all zero never count.

A swap is taken only if it lowers the heavier of its two ranks by more than ``min_gain`` of the
mean rank, and a round moves at most ``max_moved_fraction`` of a layer's slots: successive rounds
converge towards a balanced placement, and a round on unchanged traffic moves almost nothing.
With ``min_round_gain`` a round whose plan lowers the planner's estimate (slowest rank over the
mean, averaged over layers) by fewer percentage points moves nothing. With ``decay < 1`` the
counters are scaled by it after every round, moved or not, so later rounds follow recent traffic.
Opt-in online drift tracking on rank 0 is configured via ``OnlineDriftConfig`` (and exposed on
``MoeWarmupPlacementConfig`` via ``step_ema`` and ``drift_alpha``, both defaulting to ``0.0``):
``step_ema`` smooths per-planned-round counter increments, ``drift_alpha`` extrapolates each
layer's normalized distribution along its round-to-round delta on rounds 2+, and
``max_readapts > 0`` watches the EP sum of per-rank mean live rows per counted forward after freeze
to re-open bounded placement rounds.
With a large ``max_migrations``, no ``deadline_step`` and ``min_pos >= 2`` (a request's first
decode step never counts) the placement follows the served decode traffic for the whole run;
``count_every_steps`` then counts one forward in that many, to keep the per-step host work of the
row masks small.

Hot-expert copies: a layer with extra slots keeps at most one copy of each expert per rank.
A copy move consumes one slot of the budget. A swap consumes two.
Hot experts get copies while that lowers the predicted peak load.
The tile model assigns spare slots by marginal cost. Other planners first split every copy heavier
than half the mean rank load, then give the slots left to the coldest experts.
Each copy carries the same expert weights. The backend spreads each expert's picks over its copies.

Row passes: a layer registers under the row space of its MoE input (``"main"``: the step's tokens).
A drafter whose MoE routes its own rows registers under its pass with ``rows_per_request`` (a DSpark
draft stage: its block rows per generation request), which ``set_live_rows`` bounds and masks like
the main pass. Such a layer is learned from the default contiguous placement, in the same rounds. A
``"main"`` layer past the target's decoder layers (an MTP draft layer, whose draft steps feed other
rows than the main pass) keeps its configured placement.

Only backends that implement ``on_expert_placement_changed`` (MegaMoE) are re-placed: another
backend may keep expert-indexed state outside the per-slot tensors this controller moves.
"""

from __future__ import annotations

import collections
import dataclasses
import math
import time
import weakref
from typing import TYPE_CHECKING, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm._torch.modules.multi_stream_utils import private_stream
from tensorrt_llm._utils import get_sm_version, maybe_pin_memory
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from mpi4py.MPI import Intracomm
    from torch.distributed import ProcessGroup

    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.llmapi.llm_args import MoeWarmupPlacementConfig

    from .interface import MoE
    from .moe_load_balancer import SingleLayerMoeLoadBalancer

_LOG = "[MoePlace]"
# Rows per forward and pass that the min_pos row mask covers; later rows never count.
_MASK_ROWS = 16384
# Bytes of a pass's live-row bound in the live-row inputs (an int32, each 16-byte aligned).
_BOUND_BYTES = 16
# Bytes of incoming slots a rank stages per transfer group (its outgoing slots take as much again).
_STAGING_BYTES = 256 << 20
# CTAs of the slot-exchange communicator: NCCL keeps P2P buffers per channel and peer outside torch.
_EXCHANGE_CTAS = 2
# A round halves the counters once one reaches this, so an int32 counter of a long run never wraps.
_COUNTER_HALVING_AT = 1 << 30

# A copy's weight from its expected load (``_replica_inputs``).
_Weight = Callable[[np.ndarray], np.ndarray]


class _PassCost(NamedTuple):
    """EP-wide planning rows and the cost model shared by all layers of one pass."""

    rows: float
    weight: _Weight
    tile_n: int


_CostInputs = dict[int, _PassCost]

# Per-slot parameters (leading dim = local slots) a migration moves: what the NVFP4 quantization
# methods register per expert, the per-expert activation constants, plus MegaMoE's packed weights.
# Empty placeholders are skipped.
_SLOT_PARAM_NAMES = (
    "w3_w1_weight",
    "w2_weight",
    "w3_w1_bias",
    "w2_bias",
    "w3_w1_weight_scale",
    "w2_weight_scale",
    "fc31_alpha",
    "fc2_alpha",
    "fc31_weight_scale_2",
    "fc2_weight_scale_2",
    "fc31_act_scale",
    "fake_input_scale",
    "mega_fc1_weight",
    "mega_fc1_weight_sf",
    "mega_fc2_weight",
    "mega_fc2_weight_sf",
    "fc1_norm_const",
    "act_alpha",
    "act_beta",
    "act_clamp",
    # MegaMoE weight scale codes and the alphas that carry their base exponents (per slot, like the scales).
    "mega_fc1_scale_codes",
    "mega_fc2_scale_codes",
    "mega_fc1_code_alpha",
    "mega_fc2_code_alpha",
)


class _LiveSlot(NamedTuple):
    """A pinned slot of the live-row inputs (the device buffer's layout), its views and its upload's event."""

    host: torch.Tensor  # uint8
    mask: Optional[torch.Tensor]  # int8 [passes, _MASK_ROWS]
    bounds_np: np.ndarray  # int32: pass p's bound at p * _BOUND_BYTES // 4
    mask_np: Optional[np.ndarray]
    event: torch.cuda.Event


class RouteCounters(NamedTuple):
    """One layer's counters for a routing kernel that adds its picks itself (see ``count_routing``)."""

    hist: torch.Tensor  # int32 [num_experts]
    flag: torch.Tensor  # int32 [1]: 0 stops counting (frozen) without another kernel variant
    bound: torch.Tensor  # int32 [1]: rows of the forward at or past it are not live (-1: none)
    mask: Optional[torch.Tensor]  # int8 [_MASK_ROWS] with min_pos: rows that count
    row_offset: int  # the launch's first row in the forward


def _require_int(name: str, value: object, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{_LOG} {name} must be an int >= {minimum}, got {value!r}")


@dataclasses.dataclass(frozen=True)
class OnlineDriftConfig:
    """Typed parameters for online drift-aware load tracking and optional post-freeze re-adaptation.

    Attributes:
        step_ema: Opt-in per-planned-round exponential smoothing factor over counter increments on
            rank 0 (``0.0`` disables EMA and plans directly on the decayed counters).
        drift_alpha: First-order extrapolation gain applied to each layer's round-to-round
            normalized routing distribution delta (``0.0`` disables extrapolation).
        max_readapts: Maximum number of post-freeze re-adaptation windows (``0`` disables
            post-freeze monitoring).
        readapt_cooldown_steps: Steps after freeze (or frozen restart) before the first post-freeze
            live-row ratio check.
        readapt_check_interval: Steps between subsequent post-freeze live-row ratio checks.
        readapt_ratio_high: Upper ratio of post-freeze EP mean live rows per counted forward to the
            frozen baseline that triggers re-adaptation (must be > 1).
        readapt_ratio_low: Lower ratio of post-freeze EP mean live rows per counted forward to the
            frozen baseline that triggers re-adaptation (must be in (0, 1)).
        readapt_min_window_steps: Minimum step span of a re-opened re-adaptation window before its
            deadline refreezes placement.
    """

    step_ema: float = 0.0
    drift_alpha: float = 0.0
    max_readapts: int = 0
    readapt_cooldown_steps: int = 48
    readapt_check_interval: int = 32
    readapt_ratio_high: float = 1.4
    readapt_ratio_low: float = 0.7
    readapt_min_window_steps: int = 96

    def __post_init__(self) -> None:
        if not (math.isfinite(self.step_ema) and 0.0 <= self.step_ema < 1.0):
            raise ValueError(f"{_LOG} step_ema must be in [0, 1), got {self.step_ema}")
        if not (math.isfinite(self.drift_alpha) and self.drift_alpha >= 0.0):
            raise ValueError(f"{_LOG} drift_alpha must be >= 0, got {self.drift_alpha}")
        _require_int("max_readapts", self.max_readapts, 0)
        _require_int("readapt_cooldown_steps", self.readapt_cooldown_steps, 1)
        _require_int("readapt_check_interval", self.readapt_check_interval, 1)
        if not (math.isfinite(self.readapt_ratio_high) and self.readapt_ratio_high > 1.0):
            raise ValueError(
                f"{_LOG} readapt_ratio_high must be > 1, got {self.readapt_ratio_high}"
            )
        if not (math.isfinite(self.readapt_ratio_low) and 0.0 < self.readapt_ratio_low < 1.0):
            raise ValueError(
                f"{_LOG} readapt_ratio_low must be in (0, 1), got {self.readapt_ratio_low}"
            )
        _require_int("readapt_min_window_steps", self.readapt_min_window_steps, 1)

    @property
    def uses_ema(self) -> bool:
        return self.step_ema > 0.0

    @property
    def uses_drift(self) -> bool:
        return self.drift_alpha > 0.0


def predict_drifted_load(
    load: np.ndarray,
    prev_prob: Optional[np.ndarray],
    drift_alpha: float,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Extrapolate ``load`` one step along its normalized distribution drift.

    Returns ``(predicted_load, cur_prob)`` where ``predicted_load`` is non-negative and preserves
    the total mass of ``load``. Deterministic in float64.
    """
    arr = np.asarray(load, dtype=np.float64)
    total = float(arr.sum())
    if not (math.isfinite(total) and total > 0.0):
        return arr, None
    cur_prob = arr / total
    if drift_alpha <= 0.0 or prev_prob is None or prev_prob.shape != cur_prob.shape:
        return arr, cur_prob
    pred = np.maximum(cur_prob + drift_alpha * (cur_prob - prev_prob), 0.0)
    pred_sum = float(pred.sum())
    if not (math.isfinite(pred_sum) and pred_sum > 0.0):
        return arr, cur_prob
    return (pred / pred_sum) * total, cur_prob


class _OnlineLoadTracker:
    """Rank-0 online EMA and drift-extrapolation tracker over global routing histograms."""

    def __init__(self, config: OnlineDriftConfig) -> None:
        self.config = config
        self._ema: Optional[np.ndarray] = None
        self._prev_glob: Optional[np.ndarray] = None
        self._prev_prob: Dict[int, np.ndarray] = {}

    @property
    def uses_ema(self) -> bool:
        return self.config.uses_ema

    @property
    def uses_drift(self) -> bool:
        return self.config.uses_drift

    def reset(self) -> None:
        self._ema = None
        self._prev_glob = None
        self._prev_prob.clear()

    def preview_ema(self, glob: np.ndarray) -> Optional[np.ndarray]:
        """Compute the updated per-layer EMA for a candidate round without mutating tracker state."""
        if not self.uses_ema:
            return None
        if self._prev_glob is None:
            delta = glob.astype(np.float64)
        else:
            delta = np.maximum(glob - self._prev_glob, 0).astype(np.float64)
        if not delta.any():
            return self._ema
        if self._ema is None:
            return delta
        return self.config.step_ema * self._ema + delta

    def layer_load(
        self,
        layer_index: int,
        num_experts: int,
        glob: np.ndarray,
        ema: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Return ``(effective_load, cur_prob)`` for planning ``layer_index``.

        Always returns a freshly owned float64 array so planners cannot mutate ``self._ema``."""
        src_ema = self._ema if ema is None else ema
        if self.uses_ema and src_ema is not None:
            ema_row = src_ema[layer_index, :num_experts]
            if ema_row.any():
                raw = ema_row.copy()
            else:
                raw = glob[layer_index, :num_experts].astype(np.float64)
        else:
            raw = glob[layer_index, :num_experts].astype(np.float64)
        if not raw.any():
            return raw, None
        return predict_drifted_load(raw, self._prev_prob.get(layer_index), self.config.drift_alpha)

    def commit_round(
        self,
        ema_next: Optional[np.ndarray],
        post_round_glob: np.ndarray,
        next_prob: Dict[int, np.ndarray],
    ) -> None:
        """Commit EMA, post-decay counter baseline, and layer distributions after a round."""
        if self.uses_ema:
            if ema_next is not None:
                self._ema = ema_next
            self._prev_glob = post_round_glob.copy()
        if self.uses_drift and next_prob:
            self._prev_prob.update(next_prob)


# ----------------------------------------------------------------------------------- schedule

NONE, CHECK, LAST = 0, 1, 2


def _advance_boundary(step: int, anchor: int, interval: int) -> int:
    """First grid point ``anchor + k * interval`` strictly past ``step``."""
    k = (step - anchor) // interval + 1
    return anchor + k * interval


def schedule_action(
    settings: MoeWarmupPlacementConfig, step: int, next_check: int
) -> Tuple[int, int]:
    """(action, next_check) before the forward of ``step``: a pure function of its arguments, so
    every EP rank decides the same at the same step. Steps without a forward never reach the
    controller, so a boundary is taken at the first forward at or after it."""
    if settings.deadline_step is not None and step >= settings.deadline_step:
        return LAST, next_check
    if step >= next_check:
        return CHECK, _advance_boundary(step, settings.start_step, settings.interval_steps)
    return NONE, next_check


# ----------------------------------------------------------------------------------- planners


def rank_loads(load: np.ndarray, slot_expert: Sequence[int], slots_per_rank: int) -> np.ndarray:
    se = np.asarray(slot_expert, dtype=np.int64)
    ranks = np.arange(se.size) // slots_per_rank
    return np.bincount(ranks, weights=load[se], minlength=se.size // slots_per_rank)


# planner="cost": a MegaMoE rank's arrival at the cross-rank tail tracks its active local experts
# (each costs a weight stream and a tile schedule) more than its rows. Least-squares slopes of the
# tail arrival over (active experts, routed picks) per rank, in us, fitted on DEP16 / DEP32 GB300.
_COST_COEFFS = {16: (1.95, 0.0139), 32: (1.15, 0.0166)}

# DeepSeek-V4.1 Flash on GB300, EP16. These planning parameters form one heuristic.
# The 256-row cost unit can span two 128-row token blocks of the static MegaMoE tactic.
# It does not specify the kernel tile shape or use the EP-specific slopes above.
_SM103_MIN_ROWS_PER_RANK = 512.0
_SM103_TILE_COST = (256, 5.0, 0.014, 0.15)  # rows, us per tile, us per pick, relative deviation


def cost_coeffs(ep_size: int) -> Tuple[float, float]:
    """(us per active expert, us per routed pick) of the nearest fitted EP width (log scale)."""
    near = min(_COST_COEFFS, key=lambda w: (abs(math.log2(w) - math.log2(max(1, ep_size))), w))
    return _COST_COEFFS[near]


def _tile_cost_params(sm: int, rows_per_rank: float) -> tuple[int, float, float, float]:
    """Select the high-load model for one pass. Zero width selects the active-expert model."""
    if sm == 103 and rows_per_rank >= _SM103_MIN_ROWS_PER_RANK:
        return _SM103_TILE_COST
    return 0, 0.0, 0.0, 0.0


def _expected_tiles(lam: np.ndarray, tile_n: int, cv: float) -> np.ndarray:
    """Estimate the expected tile count from the probability of crossing each tile boundary.

    The first tile uses the Poisson activation probability. Later tiles use a normal tail
    with variance that includes the relative variation in the number of picks.
    """
    lam = np.maximum(np.asarray(lam, dtype=np.float64), 0.0)
    tiles = -np.expm1(-lam)
    peak = float(lam.max(initial=0.0))
    if peak == 0.0:
        return tiles
    sigma = np.sqrt(np.maximum(lam + (cv * lam) ** 2, 1e-6))

    def add_crossings(
        total: np.ndarray, mean: np.ndarray, std: np.ndarray, limit: int
    ) -> np.ndarray:
        for k in range(1, limit + 1):
            z = (k * tile_n - mean) / std
            tail = np.fromiter(
                (0.5 * math.erfc(float(v) * 0.7071067811865475) for v in z.flat),
                dtype=np.float64,
                count=z.size,
            )
            total = total + tail.reshape(z.shape)
        return total

    # Sum the same boundaries for all experts when the range is small.
    limit = math.ceil((peak + 4 * math.hypot(math.sqrt(peak), cv * peak)) / tile_n)
    if limit <= 64:
        return add_crossings(tiles, lam, sigma, limit)

    # Once the deviation spans a tile, the fractional tile is nearly uniform.
    # Rounding up adds half a tile on average, even for very hot experts.
    result = np.asarray(lam / tile_n + 0.5)
    narrow = sigma < tile_n
    if narrow.any():
        # Count full tiles directly. Sum only near the transition for narrow loads.
        mean, std = lam[narrow], sigma[narrow]
        full = np.maximum(0.0, np.floor((mean - 6 * std) / tile_n))
        residual = mean - full * tile_n
        limit = math.ceil(float((residual + 6 * std).max()) / tile_n)
        result[narrow] = add_crossings(tiles[narrow] + full, residual, std, limit)
    return result


def _tile_weight_fn(a: float, b: float, params: tuple[int, float, float, float]) -> _Weight:
    """Select the weight for one copy from the cost parameters of its pass."""
    tile_n, per_tile, per_pick, cv = params
    if tile_n:
        return lambda x: per_tile * _expected_tiles(x, tile_n, cv) + per_pick * x
    return lambda x: a * -np.expm1(-x) + b * x


def expert_cost(load: np.ndarray, top_k: int, cost: _PassCost) -> np.ndarray:
    """Estimate expert costs from EP-wide rows and each expert's share of the picks."""
    lam, weight, _ = _replica_inputs(load, top_k, cost)
    return weight(lam)


# ----------------------------------------------------------------------------------- transfers


def build_transfers(old: Sequence[int], new: Sequence[int]) -> List[Tuple[int, int]]:
    """(source slot, destination slot) for every slot whose expert changes; the source is where
    the destination's new expert sits now."""
    where = {e: s for s, e in enumerate(old)}
    if sorted(old) != sorted(new) or len(where) != len(old):
        raise ValueError(f"{_LOG} placements must be permutations of the same experts")
    return [(where[e], s) for s, e in enumerate(new) if old[s] != e]


def transfer_groups(
    transfers: Sequence[Tuple[int, int]], slots_per_rank: int, cap_slots: int
) -> List[List[Tuple[int, int]]]:
    """Split a layer's transfers (a slot permutation) into groups of whole cycles, in order of
    each cycle's lowest slot, so that no rank receives more than ``cap_slots`` slots in a group
    (a cycle over the cap is a group of its own). Cycles touch disjoint slots, so the groups apply
    one after another, each staging only its own incoming slots. Deterministic."""
    src_of = {d: s for s, d in transfers}
    seen, cycles = set(), []
    for d in sorted(src_of):
        if d in seen:
            continue
        cyc, x = [], d
        while x not in seen:
            seen.add(x)
            cyc.append((src_of[x], x))
            x = src_of[x]
        cycles.append(cyc)
    groups: List[List[Tuple[int, int]]] = []
    cur: List[Tuple[int, int]] = []
    cur_in: Dict[int, int] = {}
    for cyc in cycles:
        need: Dict[int, int] = {}
        for _, d in cyc:
            need[d // slots_per_rank] = need.get(d // slots_per_rank, 0) + 1
        if cur and any(cur_in.get(r, 0) + n > cap_slots for r, n in need.items()):
            groups.append(cur)
            cur, cur_in = [], {}
        cur.extend(cyc)
        for r, n in need.items():
            cur_in[r] = cur_in.get(r, 0) + n
    if cur:
        groups.append(cur)
    return groups


def is_bijective_placement(slot_expert: Sequence[int], num_experts: int) -> bool:
    """A one-copy placement that maps every expert 0..num_experts-1 to a unique slot."""
    se = list(slot_expert)
    return len(se) == num_experts and set(se) == set(range(num_experts))


def is_replicated_cover(
    slot_expert: Sequence[int], num_experts: int, slots_per_rank: int, ep_size: int
) -> bool:
    """A placement with extra slots that holds every expert, never twice on one rank."""
    se = list(slot_expert)
    if len(se) != slots_per_rank * ep_size or len(se) <= num_experts:
        return False
    if set(se) != set(range(num_experts)):
        return False
    return all(
        len(set(se[r * slots_per_rank : (r + 1) * slots_per_rank])) == slots_per_rank
        for r in range(ep_size)
    )


def is_valid_placement(
    slot_expert: Sequence[int], num_experts: int, slots_per_rank: int, ep_size: int
) -> bool:
    """Whether ``slot_expert`` is a valid one-copy bijection or replicated cover."""
    total_slots = slots_per_rank * ep_size
    if total_slots == num_experts:
        return is_bijective_placement(slot_expert, num_experts)
    return is_replicated_cover(slot_expert, num_experts, slots_per_rank, ep_size)


def copy_transfers(
    old: Sequence[int], new: Sequence[int], slots_per_rank: int
) -> List[Tuple[int, int]]:
    """(source slot, destination slot) for every slot whose expert changes in a placement with
    copies: a slot holding the expert now, on the destination's rank when there is one, else copy
    ``destination % copies`` in slot order. Deterministic."""
    where: Dict[int, List[int]] = collections.defaultdict(list)
    for s, e in enumerate(old):
        where[e].append(s)
    out = []
    for d, e in enumerate(new):
        if old[d] == e:
            continue
        srcs = where[e]
        local = [s for s in srcs if s // slots_per_rank == d // slots_per_rank]
        out.append((local[0] if local else srcs[d % len(srcs)], d))
    return out


def _replica_inputs(
    load: np.ndarray, top_k: int, cost: Optional[_PassCost]
) -> tuple[np.ndarray, _Weight, bool]:
    """Return the expected picks, copy weight and spare-slot policy for this pass."""
    load = np.asarray(load, dtype=np.float64)
    if cost is None:
        return load, (lambda lam: np.asarray(lam, dtype=np.float64)), False
    total = load.sum()
    lam = load / total * (top_k * cost.rows) if total > 0 and cost.rows > 0 else np.zeros_like(load)
    return lam, cost.weight, cost.tile_n > 0


def _replica_excess(
    lam: np.ndarray, slot_expert: Sequence[int], slots_per_rank: int, weight: _Weight
) -> float:
    se = np.asarray(slot_expert, dtype=np.int64)
    copies = np.bincount(se, minlength=lam.size)
    w = weight(lam[se] / np.maximum(copies[se], 1))
    rl = np.bincount(
        np.arange(se.size) // slots_per_rank, weights=w, minlength=se.size // slots_per_rank
    )
    mean = rl.mean()
    return float((rl.max() - mean) / mean) if mean > 0 else 0.0


def target_copies(
    lam: np.ndarray, weight: _Weight, ep_size: int, total_slots: int, *, tile_aware: bool
) -> np.ndarray:
    """Split the heaviest copy while this lowers the larger of mean rank load and peak copy cost.

    The tile model assigns spare slots by marginal cost. Otherwise, a copy heavier than half the mean
    rank load splits further, and the coldest experts get the slots left.
    """
    lam = np.asarray(lam, dtype=np.float64)
    copies = np.ones(lam.size, dtype=np.int64)
    per_copy = np.array(weight(lam), dtype=np.float64, copy=True)
    total = float(per_copy.sum())
    bound = max(total / ep_size, float(per_copy.max()))
    for _ in range(total_slots - lam.size):
        h = int(np.argmax(np.where(copies < ep_size, per_copy, -np.inf)))
        split = float(weight(lam[h] / (copies[h] + 1)))
        new_total = total + split * (copies[h] + 1) - per_copy[h] * copies[h]
        kept = per_copy[h]
        per_copy[h] = split
        new_bound = max(new_total / ep_size, float(per_copy.max()))
        if new_bound >= bound:
            per_copy[h] = kept
            break
        copies[h] += 1
        total, bound = new_total, new_bound
    left = total_slots - int(copies.sum())
    if left and tile_aware:
        # Splitting a light expert can waste a tile. Prefer heavier copies at similar cost.
        next_weight = weight(lam / (copies + 1))
        for _ in range(left):
            marginal = (copies + 1) * next_weight - copies * per_copy
            score = np.where(copies < ep_size, marginal - 1e-3 * per_copy, np.inf)
            e = int(np.argmin(score))
            copies[e] += 1
            per_copy[e] = next_weight[e]
            next_weight[e] = weight(lam[e] / (copies[e] + 1))
        return copies
    # Such a copy leaves its rank little room for its other slots or for a shift in traffic.
    while left:
        cand = np.where(copies < ep_size, per_copy, -np.inf)
        h = int(np.argmax(cand))
        if cand[h] * ep_size <= 0.5 * total:
            break
        split = float(weight(lam[h] / (copies[h] + 1)))
        total += split * (copies[h] + 1) - per_copy[h] * copies[h]
        per_copy[h] = split
        copies[h] += 1
        left -= 1
    for e in np.lexsort((np.arange(lam.size), lam)):
        if left == 0:
            break
        if copies[e] < ep_size:
            copies[e] += 1
            left -= 1
    return copies


def plan_layer_copy_moves(
    lam: np.ndarray,
    slot_expert: Sequence[int],
    slots_per_rank: int,
    weight: _Weight,
    max_moves: int,
    *,
    tile_aware: bool,
) -> Tuple[List[int], int]:
    """Churn-bounded re-choice of the copies of a layer with extra slots -> (slot -> expert list,
    moves). A move turns a slot of an expert with more copies than ``target_copies`` gives it into a
    copy of an expert with fewer, on a rank that does not hold it (a slot's load: ``weight(lam_e /
    copies_e)``): the move with the lowest slowest rank, then the lowest sum of squared rank loads,
    taken only if the slowest rank does not get slower. At most ``max_moves`` moves. Deterministic."""
    se = np.asarray(slot_expert, dtype=np.int64).copy()
    lam = np.asarray(lam, dtype=np.float64)
    ranks = se.size // slots_per_rank
    rank_of = np.arange(se.size) // slots_per_rank
    target = target_copies(lam, weight, ranks, se.size, tile_aware=tile_aware)
    copies = np.bincount(se, minlength=lam.size)
    holds = np.zeros((ranks, lam.size), dtype=bool)
    holds[rank_of, se] = True
    per_copy = np.asarray(weight(lam / np.maximum(copies, 1)), dtype=np.float64)
    loads = np.bincount(rank_of, weights=per_copy[se], minlength=ranks)
    moves = 0
    while moves < max_moves:
        donors = np.flatnonzero(copies[se] > target[se])
        rec = np.flatnonzero(copies < target)
        if donors.size == 0 or rec.size == 0:
            break
        dex, drank = se[donors], rank_of[donors]
        rec_new = np.asarray(weight(lam[rec] / (copies[rec] + 1)), dtype=np.float64)
        don_new = np.asarray(weight(lam[dex] / (copies[dex] - 1)), dtype=np.float64)
        # Rank load changes [receiver, donor slot, rank]: the receiver's copies get lighter, the
        # donor expert's other copies heavier, and the donor slot's rank swaps one copy for another.
        rec_holds = holds[:, rec].T
        don_holds = holds[:, dex].T.copy()
        d_idx = np.arange(donors.size)
        don_holds[d_idx, drank] = False
        base_rec = loads + rec_holds * (rec_new - per_copy[rec])[:, None]
        don_delta = don_holds * (don_new - per_copy[dex])[:, None]
        new_loads = base_rec[:, None, :] + don_delta[None, :, :]
        new_loads[:, d_idx, drank] += rec_new[:, None] - per_copy[dex][None, :]
        peak = new_loads.max(axis=2)
        ok = ~holds[drank[None, :], rec[:, None]] & (peak <= loads.max())
        if not ok.any():
            break
        best_peak = peak[ok].min()
        tied = ok & (peak == best_peak)
        tied_loads = new_loads[tied]
        best = int(np.argmin(np.einsum("ij,ij->i", tied_loads, tied_loads)))
        i, j = (int(x[best]) for x in np.nonzero(tied))
        s, e, d, r = int(donors[j]), int(rec[i]), int(dex[j]), int(drank[j])
        se[s] = e
        copies[d] -= 1
        copies[e] += 1
        holds[r, d], holds[r, e] = False, True
        per_copy[d], per_copy[e] = don_new[j], rec_new[i]
        loads = np.bincount(rank_of, weights=per_copy[se], minlength=ranks)
        moves += 1
    return se.tolist(), moves


def plan_layer_swaps(
    slot_weight: np.ndarray,
    slot_expert: Sequence[int],
    slots_per_rank: int,
    max_swaps: int,
    min_gain: float,
) -> Tuple[List[int], int]:
    """Churn-bounded re-placement -> (slot -> expert list, swaps). Each swap exchanges a slot of one
    of the heaviest quarter of the ranks with a slot of one of the lighter half, the pair that most
    lowers the sum of squared rank loads (a rank's load: the sum of its slots' ``slot_weight``),
    taken only if it lowers the heavier rank by more than ``min_gain`` x the mean rank load. Never
    puts two copies of an expert on one rank; at most ``max_swaps`` swaps (2 x ``max_swaps`` slots
    change). Repeated rounds converge towards a balanced placement. Deterministic."""
    experts = np.asarray(slot_expert, dtype=np.int64).reshape(-1, slots_per_rank).copy()
    weight = np.asarray(slot_weight, dtype=np.float64).reshape(-1, slots_per_rank).copy()
    ranks = experts.shape[0]
    counts = np.bincount(experts.reshape(-1))
    copies = counts.max(initial=1) > 1
    holds: Optional[np.ndarray] = None
    if copies:
        holds = np.zeros((ranks, counts.size), dtype=bool)
        holds[np.arange(ranks)[:, None], experts] = True
    loads = weight.sum(axis=1)
    mean = float(loads.mean())
    thr = min_gain * mean
    swaps = 0
    while swaps < max_swaps and mean > 0:
        order = np.argsort(-loads, kind="stable")
        heavy = order[: max(1, ranks // 4)]
        light = order[ranks - max(1, ranks // 2) :]
        # A swap relieves the heavier rank by at most half their load gap: closer pairs (less a
        # rounding margin) cannot pass min_gain.
        gap = loads[heavy][:, None] - loads[light][None, :]
        need = 2.0 * thr - 1e-9 * loads[heavy][:, None]
        pair_hi, pair_lo = np.nonzero((gap > 0) & (gap >= need))
        if pair_hi.size == 0:
            break
        his, los = heavy[pair_hi], light[pair_lo]
        # shift[p, i, j]: load moving from rank his[p] to rank los[p] by swapping slots i and j; the
        # first best pair in (heavy, light, i, j) order wins.
        shift = weight[his][:, :, None] - weight[los][:, None, :]
        load_hi = loads[his][:, None, None]
        load_lo = loads[los][:, None, None]
        relief = load_hi - np.maximum(load_hi - shift, load_lo + shift)
        rem = gap[pair_hi, pair_lo][:, None, None] - shift
        ok = relief > thr
        if holds is not None:
            # A copy may not join a rank that already holds its expert.
            ok &= (~holds[los[:, None], experts[his]])[:, :, None] & (
                ~holds[his[:, None], experts[los]]
            )[:, None, :]
        drop = np.where(ok, shift * rem, -np.inf)
        p, i, j = np.unravel_index(int(np.argmax(drop)), drop.shape)
        if not np.isfinite(drop[p, i, j]):
            break
        hi, lo, i, j = int(his[p]), int(los[p]), int(i), int(j)
        e_hi, e_lo = int(experts[hi, i]), int(experts[lo, j])
        experts[hi, i], experts[lo, j] = e_lo, e_hi
        if holds is not None:
            holds[hi, e_hi], holds[hi, e_lo] = False, True
            holds[lo, e_lo], holds[lo, e_hi] = False, True
        weight[hi, i], weight[lo, j] = weight[lo, j], weight[hi, i]
        loads[hi] = weight[hi].sum()
        loads[lo] = weight[lo].sum()
        swaps += 1
    return experts.reshape(-1).tolist(), swaps


# ----------------------------------------------------------------------------------- counting

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _count_kernel(
        ids_ptr,
        logits_ptr,
        hist_ptr,
        flag_ptr,
        bound_ptr,
        mask_ptr,
        num_rows,
        row_offset,
        logit_stride,
        mask_len,
        TOP_K: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        BLOCK_E: tl.constexpr,
        ROWS: tl.constexpr,
        ROW_MASK: tl.constexpr,
        HAS_LOGITS: tl.constexpr,
    ):
        if tl.load(flag_ptr) == 0:
            return
        bound = tl.load(bound_ptr)
        limit = tl.where(bound >= 0, tl.minimum(bound - row_offset, num_rows), num_rows)
        row0 = tl.program_id(0) * ROWS
        if row0 >= limit:
            return
        offs_e = tl.arange(0, BLOCK_E)
        for i in tl.static_range(ROWS):
            row = row0 + i
            if row < limit:
                live = True
                if ROW_MASK:
                    g = row + row_offset
                    live = (g < mask_len) & (tl.load(mask_ptr + g, mask=g < mask_len, other=0) != 0)
                if live:
                    keep = True
                    if HAS_LOGITS:
                        lg = tl.load(
                            logits_ptr + row * logit_stride + offs_e,
                            mask=offs_e < NUM_EXPERTS,
                            other=0.0,
                        )
                        keep = tl.max(tl.abs(lg.to(tl.float32)), axis=0) > 0.0
                    if keep:
                        for k in tl.static_range(TOP_K):
                            e = tl.load(ids_ptr + row * TOP_K + k)
                            if (e >= 0) & (e < NUM_EXPERTS):
                                tl.atomic_add(hist_ptr + e, 1)

except ImportError:  # pragma: no cover - CPU-only environments
    triton = None


def count_routing(
    expert_ids: torch.Tensor, counters: RouteCounters, router_logits: Optional[torch.Tensor]
) -> None:
    """Add the expert picks of the live rows of ``expert_ids`` [rows, top_k] to ``counters.hist``.

    Row ``i`` (row ``counters.row_offset + i`` of the forward) counts while the flag is set, the row
    is below the live-row bound, its mask byte is set (with a mask) and its logits are not all zero.
    ``router_logits`` None (a router that keeps no logits): every such row counts, so a caller marks
    its padding rows by expert id -1, which no row counts.
    One launch; inside a CUDA graph it exits after one load once the flag is cleared."""
    rows, top_k = expert_ids.shape
    num_experts = counters.hist.numel()
    if rows == 0 or num_experts == 0:
        return
    ids = expert_ids
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    mask = counters.mask
    rows_per_prog = 1 if rows <= 2048 else 4
    _count_kernel[(triton.cdiv(rows, rows_per_prog),)](
        ids,
        router_logits if router_logits is not None else ids,
        counters.hist,
        counters.flag,
        counters.bound,
        mask if mask is not None else ids,
        rows,
        int(counters.row_offset),
        router_logits.stride(0) if router_logits is not None else 0,
        mask.numel() if mask is not None else 0,
        TOP_K=top_k,
        NUM_EXPERTS=num_experts,
        BLOCK_E=triton.next_power_of_2(num_experts),
        ROWS=rows_per_prog,
        ROW_MASK=mask is not None,
        HAS_LOGITS=router_logits is not None,
    )


# ----------------------------------------------------------------------------------- controller


@dataclasses.dataclass
class _Layer:
    index: int
    num_experts: int
    top_k: int
    slots_per_rank: int
    moe: weakref.ReferenceType
    balancer: SingleLayerMoeLoadBalancer
    assign: List[int]  # global slot -> expert
    row_space: int = 0
    slot_tensors: Optional[List[torch.Tensor]] = None
    slot_bytes: int = 0
    replicated: bool = False  # extra slots: an expert may hold several slots, never two on a rank
    movable: Optional[bool] = None  # every EP rank can move its per-slot state (None: unchecked)


class WarmupPlacementController:
    """Counters, schedule and migration rounds of the static balancer layers of one instance.

    ``MoeLoadBalancer`` creates it; layers register from ``MoE._init_load_balancer``; ``finalize``
    runs with the balancer's; ``on_step`` runs before every executor forward on every rank.

    Collectives of a round run in the same order on every rank: counter allreduce, live-row
    allreduce (``planner="cost"``), plan broadcast, prepare vote, checksum allreduce (first round),
    slot transfers, failure count, counter peak, retained-rows allreduce (``decay < 1``), and
    post-decay histogram reduce to rank 0 (``decay < 1`` with EMA enabled). On freeze with
    readaptation armed, ``_freeze`` reduces the baseline live-row mean to rank 0, and each
    post-freeze readaptation check reduces the current live-row mean to rank 0 and broadcasts the
    reopen decision. The round's device buffers are reserved before the vote, and a rank-local error
    before it skips the round everywhere; after the vote errors are fatal.

    ``num_target_layers``: the target model's decoder layers, or None when unknown; a ``"main"``
    layer at or past it is a draft (MTP) layer.
    ``drift_config``: optional ``OnlineDriftConfig`` for opt-in drift extrapolation, per-round EMA,
    and post-freeze readaptation (defaults to ``OnlineDriftConfig()``, all disabled)."""

    def __init__(
        self,
        settings: MoeWarmupPlacementConfig,
        ep_rank: int,
        ep_size: int,
        num_target_layers: Optional[int] = None,
        drift_config: Optional[OnlineDriftConfig] = None,
    ) -> None:
        self.settings = settings
        self.drift_config = drift_config if drift_config is not None else OnlineDriftConfig()
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.num_target_layers = num_target_layers
        self.layers: List[_Layer] = []
        self.migrations_done = 0
        self.frozen = False
        self._finalized = False
        self._hist: Optional[torch.Tensor] = None
        self._flag: Optional[torch.Tensor] = None
        self._bounds: List[torch.Tensor] = []  # per row pass: int32 [1] live-row bound
        self._row_mask: Optional[torch.Tensor] = None
        # The bounds, then the row masks, in one device buffer, and pinned slots for their uploads.
        self._live_inputs: Optional[torch.Tensor] = None
        self._live_ring: List[_LiveSlot] = []
        self._live_slot = 0
        self._mask_overflow_logged = False
        self._step = -1
        self._draft_len = 0
        # MPI communicator over the EP group, comm rank == EP rank
        self._comm: Optional[Intracomm] = None
        # Few-CTA NCCL group over the EP group, for the slot transfers
        self._group: Optional[ProcessGroup] = None
        # The round's device memory, reserved before its vote: transfer rows and checksum scratch
        self._staging: Optional[torch.Tensor] = None
        self._expert_checksums: Optional[np.ndarray] = None
        self._counting_since: Optional[int] = None
        self._passes: Dict[str, int] = {"main": 0}
        self._rows_per_request: Dict[int, Optional[int]] = {0: None}  # other passes, per request
        self._live_rows: Dict[int, collections.deque] = {0: collections.deque(maxlen=32)}
        self._rows_at_last_round = 0
        self._next_check = settings.start_step + settings.interval_steps
        self._tracker = _OnlineLoadTracker(self.drift_config)
        self._readapt_deadline: Optional[int] = None
        self._next_readapt_check: Optional[int] = None
        self._frozen_ep_rows: float = 0.0
        self._post_freeze_rows: collections.deque[int] = collections.deque(maxlen=16)
        self._readapt_count = 0
        logger.info(f"{_LOG} enabled: {settings}, drift={self.drift_config}")

    # ------------------------------------------------------------------ registration
    def register_layer(
        self,
        moe: MoE,
        balancer: SingleLayerMoeLoadBalancer,
        num_experts: int,
        top_k: int,
        slots_per_rank: int,
        initial_assignments: Sequence[int],
        row_space: str = "main",
        rows_per_request: Optional[int] = None,
    ) -> Optional[int]:
        """Track a static balancer layer; returns its counter index, or None for a layer whose
        assignment neither holds every expert once nor covers every expert with extra slots, or a
        draft layer under ``"main"``, which keeps its configured placement. ``row_space`` names the
        row space of the layer's MoE input (``"main"``: the step's tokens); another pass gives its
        MoE rows per generation request in ``rows_per_request`` and starts from the default
        placement."""
        if self._finalized:
            raise RuntimeError(f"{_LOG} layers must register before the model is finalized")
        layer_idx = getattr(moe, "layer_idx", None)
        if (
            row_space == "main"
            and self.num_target_layers is not None
            and layer_idx is not None
            and layer_idx >= self.num_target_layers
        ):
            logger.info(
                f"{_LOG} draft layer {layer_idx} keeps its configured placement: its draft steps "
                f"route other rows than the main pass"
            )
            return None
        one_copy = slots_per_rank * self.ep_size == num_experts and is_bijective_placement(
            initial_assignments, num_experts
        )
        replicated = not one_copy and is_replicated_cover(
            initial_assignments, num_experts, slots_per_rank, self.ep_size
        )
        if not one_copy and not replicated:
            logger.info(
                f"{_LOG} layer with {num_experts} experts on {slots_per_rank} x {self.ep_size} "
                f"slots keeps its configured placement"
            )
            return None
        if row_space not in self._passes:
            pid = len(self._passes)
            self._passes[row_space] = pid
            self._rows_per_request[pid] = None if row_space == "main" else int(rows_per_request)
            self._live_rows[pid] = collections.deque(maxlen=32)
        layer = _Layer(
            len(self.layers),
            num_experts,
            top_k,
            slots_per_rank,
            weakref.ref(moe),
            balancer,
            list(initial_assignments),
            self._passes[row_space],
            replicated=replicated,
        )
        self.layers.append(layer)
        return layer.index

    def finalize(self) -> None:
        """Allocate the counters and communicators once every layer registered (after the model
        moved to the GPU). Collective over the world: every rank runs it at model load."""
        from mpi4py import MPI

        from tensorrt_llm._utils import mpi_world_size

        if self._finalized:
            return
        self._finalized = True
        # Checked before any collective: a rank of another pipeline stage may hold no MoE layer.
        world = mpi_world_size()
        if world != self.ep_size:
            raise ValueError(
                f"{_LOG} needs pure expert parallelism over the MPI world (world {world} == EP "
                f"{self.ep_size}) for its slot exchange"
            )
        if not self.layers:
            logger.warning(f"{_LOG} no static balancer layer registered; nothing to place")
            self.frozen = True
            return
        self._comm = self._make_ep_comm()
        local = np.array([int(_follows_placement(layer)) for layer in self.layers], dtype=np.int32)
        supported = np.empty_like(local)
        self._comm.Allreduce(local, supported, op=MPI.MIN)
        refused = sorted(
            {_backend_name(layer) for layer in self.layers if not supported[layer.index]}
        )
        if not supported.any():
            raise ValueError(
                f"{_LOG} re-places experts only on MoE backends that implement "
                f"on_expert_placement_changed (MEGAMOE_CUTEDSL); the MoE layers run {refused}"
            )
        if refused:
            for layer in self.layers:
                if not supported[layer.index]:
                    layer.movable = False
            logger.warning(
                f"{_LOG} {int((supported == 0).sum())} layers on {refused} keep their configured "
                f"placement: these backends do not implement on_expert_placement_changed"
            )
        # Rows padded to 16 bytes, so a kernel may assume aligned counter rows.
        emax = -(-max(layer.num_experts for layer in self.layers) // 4) * 4
        dev = torch.device("cuda", torch.cuda.current_device())
        # Normal (not inference) tensors, so forwards in and outside inference mode may update them.
        with torch.inference_mode(False):
            self._hist = torch.zeros((len(self.layers), emax), dtype=torch.int32, device=dev)
            self._flag = torch.zeros(1, dtype=torch.int32, device=dev)
            self._allocate_live_inputs(dev)
        self._group = self._make_exchange_group()
        s = self.settings
        deadline = "" if s.deadline_step is None else f", a last round at step {s.deadline_step}"
        logger.info(
            f"{_LOG} {len(self.layers)} layers start at their configured placement; they count "
            f"live rows (min_pos {s.min_pos}) from step {s.start_step} and are re-placed every "
            f"{s.interval_steps} steps once {s.min_rows} new rows are counted, at most "
            f"{s.max_migrations} time(s){deadline}"
        )

    def _allocate_live_inputs(self, device: torch.device) -> None:
        """The per-pass live-row bounds (-1: none) and, with ``min_pos``, row masks in one device
        buffer, and the pinned ring that uploads them."""
        mask_rows = _MASK_ROWS if self.settings.min_pos > 0 else 0
        size = len(self._passes) * (_BOUND_BYTES + mask_rows)
        self._live_inputs = torch.zeros(size, dtype=torch.uint8, device=device)
        self._bounds, self._row_mask = self._live_views(self._live_inputs)
        for bound in self._bounds:
            bound.fill_(-1)
        self._live_ring = []
        for _ in range(4):
            host = maybe_pin_memory(torch.zeros(size, dtype=torch.uint8, device="cpu"))
            words = host[: len(self._passes) * _BOUND_BYTES].view(torch.int32).numpy()
            mask = self._live_views(host)[1]
            mask_np = None if mask is None else mask.numpy()
            self._live_ring.append(_LiveSlot(host, mask, words, mask_np, torch.cuda.Event()))

    def _live_views(
        self, inputs: torch.Tensor
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor]]:
        """The per-pass int32 [1] bounds and the int8 [passes, _MASK_ROWS] row masks (None in a
        buffer without them) of a live-row inputs buffer."""
        passes = len(self._passes)
        head = passes * _BOUND_BYTES
        words = inputs[:head].view(torch.int32)
        step = _BOUND_BYTES // words.element_size()
        bounds = [words[p * step : p * step + 1] for p in range(passes)]
        if inputs.numel() == head:
            return bounds, None
        return bounds, inputs[head:].view(torch.int8).view(passes, _MASK_ROWS)

    def _upload_live_rows(
        self, slot: _LiveSlot, bounds: Sequence[int], nbytes: int, after: torch.cuda.Event
    ) -> None:
        """Write the passes' ``bounds`` into ``slot``, then copy its first ``nbytes`` to the device on
        a side stream that starts at ``after``; the current stream waits for the copy."""
        slot.bounds_np[:: _BOUND_BYTES // 4][: len(bounds)] = bounds
        current = torch.cuda.current_stream()
        side = private_stream(current.device.index, "warmup_placement_upload")
        side.wait_event(after)
        with torch.cuda.stream(side):
            self._live_inputs[:nbytes].copy_(slot.host[:nbytes], non_blocking=True)
            slot.event.record()
        current.wait_event(slot.event)

    def _make_ep_comm(self) -> Intracomm:
        from tensorrt_llm._utils import mpi_comm

        # The world is the EP group (``finalize`` requires pure EP).
        return mpi_comm()

    def _make_exchange_group(self) -> ProcessGroup:
        import torch.distributed as dist

        from tensorrt_llm._torch.distributed.initialization import ensure_cutedsl_torch_distributed

        ensure_cutedsl_torch_distributed(self.ep_size)
        if dist.get_world_size() != self.ep_size:
            raise ValueError(
                f"{_LOG} needs pure expert parallelism (world {dist.get_world_size()} == EP "
                f"{self.ep_size}) for its slot exchange"
            )
        options = dist.ProcessGroupNCCL.Options()
        options.config.min_ctas = 1
        options.config.max_ctas = _EXCHANGE_CTAS
        group = dist.new_group(
            list(range(self.ep_size)), backend="nccl", pg_options=options, sort_ranks=False
        )
        # The first NCCL call of the group involves every rank; later transfers pair only some.
        dist.all_reduce(torch.zeros(1, device=torch.cuda.current_device()), group=group)
        return group

    # ------------------------------------------------------------------ hot-path accessors
    def _counting(self) -> bool:
        return self._hist is not None and not self.frozen

    def _can_readapt(self) -> bool:
        return (
            self.drift_config.max_readapts > 0
            and self._readapt_count < self.drift_config.max_readapts
        )

    def route_counters(self, index: int, row_offset: int) -> Optional[RouteCounters]:
        """Layer ``index``'s counters for a routing kernel that counts its own picks, for the whole
        run once finalized (the flag stops it at the freeze, so it keeps one compiled variant)."""
        if self._hist is None:
            return None
        layer = self.layers[index]
        p = layer.row_space
        return RouteCounters(
            self._hist[index, : layer.num_experts],
            self._flag,
            self._bounds[p],
            None if self._row_mask is None else self._row_mask[p],
            row_offset,
        )

    def counters(self, index: int, row_offset: int) -> Optional[RouteCounters]:
        """The same while counting, else None: for a separate count launch that is then skipped."""
        return self.route_counters(index, row_offset) if self._counting() else None

    @property
    def active(self) -> bool:
        """Whether the per-step live-row inputs are still needed."""
        return self._finalized and (self._counting() or (self.frozen and self._can_readapt()))

    def set_live_rows(
        self,
        requests: ScheduledRequests,
        draft_len: int,
        after: Optional[torch.cuda.Event] = None,
    ) -> None:
        """Every pass's live-row bound and, with ``min_pos``, row mask for the next forward. Main
        pass: context rows, then ``1 + draft_len`` rows per generation request (``real_rows_of``'s
        order). Another pass: its ``rows_per_request`` per live generation request, in the same
        order; a forward with live context requests does not count there. With ``min_pos`` context
        rows and the rows of generation requests with fewer than ``min_pos`` generated tokens are
        masked out. The masks go up through a pinned ring on the current stream; with ``after`` (an
        event recorded where the forward's own work starts) bounds and masks go up in one copy beside
        that work (``_upload_live_rows``)."""
        if not self._counting():
            if (
                self.frozen
                and self._can_readapt()
                and self._step >= 0
                and self._step % self.settings.count_every_steps == 0
            ):
                self._post_freeze_rows.append(real_rows_of(requests, draft_len))
            return
        if self._step % self.settings.count_every_steps:
            if after is None:
                for bound in self._bounds:
                    bound.fill_(0)
            else:
                slot = self._next_live_slot()
                self._upload_live_rows(slot, [0] * len(self._bounds), self._bounds_bytes(), after)
            return
        # The next round uses the draft length of the last counted forward.
        self._draft_len = int(draft_len or 0)
        gens = [req for req in requests.generation_requests if not req.is_dummy]
        has_ctx = any(not req.is_dummy for req in requests.context_requests)
        live = {0: real_rows_of(requests, draft_len)}
        for pid, rpr in self._rows_per_request.items():
            if pid:
                live[pid] = 0 if has_ctx else len(gens) * rpr
        for pid, rows in live.items():
            if self._counting_since is not None:
                self._live_rows[pid].append(rows)
            if after is None:
                self._bounds[pid].fill_(rows)
        bounds = [live[pid] for pid in range(len(self._bounds))]
        if self._row_mask is None:
            if after is not None:
                slot = self._next_live_slot()
                self._upload_live_rows(slot, bounds, self._bounds_bytes(), after)
            return
        slot = self._next_live_slot()
        mall = slot.mask_np
        mall[:] = 0
        m = mall[0]
        n = m.size
        off = sum(_context_rows(req) for req in requests.context_requests if not req.is_dummy)
        per = 1 + self._draft_len
        counted = np.fromiter(
            (_generated_tokens(req) >= self.settings.min_pos for req in gens),
            dtype=bool,
            count=len(gens),
        )
        end = off + len(gens) * per
        if off < n:
            m[off : min(end, n)] = np.repeat(counted, per)[: min(end, n) - off]
        if not has_ctx:
            for pid, rpr in self._rows_per_request.items():
                if pid:
                    k = min(len(gens) * rpr, n)
                    mall[pid, :k] = np.repeat(counted, rpr)[:k]
        if end > n and not self._mask_overflow_logged:
            self._mask_overflow_logged = True
            logger.warning(f"{_LOG} {end} live rows > {n} masked rows; later rows do not count")
        if after is None:
            self._row_mask.copy_(slot.mask, non_blocking=True)
            slot.event.record()
            return
        self._upload_live_rows(slot, bounds, slot.host.numel(), after)

    def _next_live_slot(self) -> _LiveSlot:
        """The next pinned ring slot, once its previous upload has finished."""
        slot = self._live_ring[self._live_slot]
        self._live_slot = (self._live_slot + 1) % len(self._live_ring)
        slot.event.synchronize()
        return slot

    def _bounds_bytes(self) -> int:
        return len(self._bounds) * _BOUND_BYTES

    # ------------------------------------------------------------------ schedule
    def _mean_live_rows_ep(self, samples: Sequence[int]) -> Optional[float]:
        """Sum of per-rank mean live rows per counted forward on rank 0 (None on other ranks)."""
        from mpi4py import MPI

        assert self._comm is not None
        local = float(np.mean(samples)) if samples else 0.0
        tot = self._comm.reduce(local, op=MPI.SUM, root=0)
        return None if tot is None else float(tot)

    def _next_action(self, step: int) -> int:
        if self._readapt_deadline is not None:
            if step >= self._readapt_deadline:
                return LAST
            if step >= self._next_check:
                anchor = self._counting_since if self._counting_since is not None else step
                self._next_check = _advance_boundary(step, anchor, self.settings.interval_steps)
                return CHECK
            return NONE
        action, self._next_check = schedule_action(self.settings, step, self._next_check)
        return action

    def _maybe_readapt(self, step: int) -> None:
        """Re-open placement rounds when EP mean live rows per counted forward shift past bounds."""
        if (
            not self._can_readapt()
            or self._next_readapt_check is None
            or step < self._next_readapt_check
        ):
            return
        assert self._comm is not None and self._hist is not None and self._flag is not None

        self._next_readapt_check = _advance_boundary(
            step, self._next_readapt_check, self.drift_config.readapt_check_interval
        )
        cur_tot = self._mean_live_rows_ep(self._post_freeze_rows)
        trigger = False
        ratio = 0.0
        if self.ep_rank == 0 and cur_tot is not None and cur_tot > 0.0:
            if self._frozen_ep_rows <= 0.0:
                ratio = math.inf
                trigger = True
            else:
                ratio = cur_tot / self._frozen_ep_rows
                trigger = (
                    ratio >= self.drift_config.readapt_ratio_high
                    or ratio <= self.drift_config.readapt_ratio_low
                )
        if not self._comm.bcast(trigger, root=0):
            return
        self._readapt_count += 1
        self.frozen = False
        self.migrations_done = 0
        self._hist.zero_()
        self._flag.fill_(1)
        self._counting_since = step
        self._rows_at_last_round = 0
        self._tracker.reset()
        for rows in self._live_rows.values():
            rows.clear()
        self._post_freeze_rows.clear()
        self._next_check = step + self.settings.interval_steps
        self._readapt_deadline = step + max(
            self.drift_config.readapt_min_window_steps, 3 * self.settings.interval_steps
        )
        self._next_readapt_check = None
        if self.ep_rank == 0 and cur_tot is not None:
            logger.info(
                f"{_LOG} live-row shift detected at step {step} "
                f"(EP mean rows/forward {self._frozen_ep_rows:.0f} -> {cur_tot:.0f}, "
                f"ratio={ratio:.2f}x): re-adapting placement (readapt #{self._readapt_count}, "
                f"deadline={self._readapt_deadline})"
            )

    def on_step(self, step: int) -> None:
        self._step = step
        if not self._finalized:
            return
        if self.frozen:
            self._maybe_readapt(step)
            return
        if self._counting_since is None and step >= self.settings.start_step:
            assert self._flag is not None
            self._flag.fill_(1)
            self._counting_since = step
            logger.info(f"{_LOG} counters on at step {step}")
        action = self._next_action(step)
        if action != NONE:
            # Weights made in inference mode can only be updated in place inside it.
            with torch.inference_mode():
                self._round(step, last=action == LAST)
            if action == LAST and not self.frozen:
                self._freeze(step)

    def reset_schedule(self) -> None:
        """Restart the schedule and the counters at executor step 0 (the executor rebound its
        resources); the placement and the rounds done stay."""
        if not self._finalized:
            return
        prev_step = self._step
        self._step = -1
        self._draft_len = 0
        if self.frozen:
            if self._can_readapt() and self._next_readapt_check is not None:
                self._next_readapt_check = max(
                    self.settings.start_step, self.drift_config.readapt_cooldown_steps
                )
                self._post_freeze_rows.clear()
            return
        assert self._flag is not None and self._hist is not None
        self._flag.fill_(0)
        self._hist.zero_()
        for bound in self._bounds:
            bound.fill_(-1)
        self._counting_since = None
        self._next_check = self.settings.start_step + self.settings.interval_steps
        if self._readapt_deadline is not None and prev_step >= 0:
            first_unrun = max(self.settings.start_step, prev_step + 1)
            remaining = max(0, self._readapt_deadline - first_unrun)
            self._readapt_deadline = self.settings.start_step + remaining
        self._rows_at_last_round = 0
        self._tracker.reset()
        for rows in self._live_rows.values():
            rows.clear()

    # ------------------------------------------------------------------ one round
    def _round(self, step: int, last: bool = False) -> None:
        """One round; ``last`` (the deadline) runs on any rows counted since the previous one."""
        from mpi4py import MPI

        t0 = time.perf_counter()
        torch.cuda.synchronize()
        local = self._hist.cpu().numpy().astype(np.int64)
        glob = np.empty_like(local)
        self._comm.Allreduce(local, glob, op=MPI.SUM)
        first = self.layers[0]
        rows = int(glob[0, : first.num_experts].sum()) // max(1, first.top_k)
        fresh = rows - self._rows_at_last_round
        if last and fresh <= 0:
            logger.warning(
                f"{_LOG} deadline step {step}: no live row past min_pos {self.settings.min_pos} "
                f"was counted since the last of {self.migrations_done} round(s); the placement "
                f"stays as it is"
            )
            return
        # A round on no new rows waits too: it would only spend one of the max_migrations rounds.
        min_rows = max(1, self.settings.min_rows)
        if not last and fresh < min_rows:
            logger.info(
                f"{_LOG} step {step}: {fresh} live rows past min_pos {self.settings.min_pos} "
                f"counted since the last round (< {min_rows}); deferred to the next boundary"
            )
            return
        self._check_movable(step)
        cost = self._cost_inputs(step, glob) if self.settings.planner == "cost" else None
        plan, note = None, ""
        ema_next: Optional[np.ndarray] = None
        next_prob: Dict[int, np.ndarray] = {}
        if self.ep_rank == 0:
            ema_next = self._tracker.preview_ema(glob)
            plan, before, after = [], 0.0, 0.0
            for layer in self.layers:
                if not layer.movable:
                    plan.append(None)
                    continue
                load, cur_prob = self._tracker.layer_load(
                    layer.index, layer.num_experts, glob, ema=ema_next
                )
                if cur_prob is None:
                    # Without counts every expert ties, and the copies would go to the lowest ids.
                    plan.append(None)
                    continue
                next_prob[layer.index] = cur_prob
                spr = layer.slots_per_rank
                pass_cost = cost[layer.row_space] if cost is not None else None
                if layer.replicated:
                    lam, weight, tile_aware = _replica_inputs(load, layer.top_k, pass_cost)
                    # Copy moves take one slot of the round's budget each, swaps two.
                    budget = 2 * self._max_swaps(layer)
                    chosen, moves = plan_layer_copy_moves(
                        lam, layer.assign, spr, weight, budget, tile_aware=tile_aware
                    )
                    copies = np.bincount(chosen, minlength=layer.num_experts)
                    slot_weight = weight(lam[chosen] / copies[chosen])
                    new, _ = plan_layer_swaps(
                        slot_weight,
                        chosen,
                        spr,
                        (budget - moves) // 2,
                        self.settings.min_gain,
                    )
                    plan.append(None if new == layer.assign else new)
                    before += _replica_excess(lam, layer.assign, spr, weight)
                    after += _replica_excess(lam, new, spr, weight)
                    continue
                if pass_cost is not None:
                    load = expert_cost(load, layer.top_k, pass_cost)
                new, _ = plan_layer_swaps(
                    load[layer.assign],
                    layer.assign,
                    spr,
                    self._max_swaps(layer),
                    self.settings.min_gain,
                )
                plan.append(None if new == layer.assign else new)
                before += _excess(load, layer.assign, spr)
                after += _excess(load, new, spr)
            n = max(1, sum(bool(layer.movable) for layer in self.layers))
            note = (
                ", planner swaps: slowest rank over the mean "
                f"{100 * before / n:.1f}% -> {100 * after / n:.1f}%"
            )
            min_round_gain = self.settings.min_round_gain
            if min_round_gain > 0 and 100 * (before - after) / n < min_round_gain:
                plan = None
        plan = self._comm.bcast(plan, root=0)
        if plan is None:
            decayed_glob = self._decay_counters(rows, local)
            if self.ep_rank == 0:
                self._tracker.commit_round(
                    ema_next, glob if decayed_glob is None else decayed_glob, next_prob
                )
            logger.info(
                f"{_LOG} step {step}: the plan gains less than {self.settings.min_round_gain} "
                f"points; the placement stays, {(time.perf_counter() - t0) * 1e3:.0f} ms{note}"
            )
            return
        if all(new is None for new in plan):
            # Nothing moves: the round only advances its counters, on every rank alike.
            applied = (0, 0)
        else:
            applied = self.apply_plan(plan, step)
        if applied is None:
            return  # skipped on every rank: the next boundary or the deadline tries again
        moved, nbytes = applied
        decayed_glob = self._decay_counters(rows, local)
        if self.ep_rank == 0:
            self._tracker.commit_round(
                ema_next, glob if decayed_glob is None else decayed_glob, next_prob
            )
        self.migrations_done += 1
        logger.info(
            f"{_LOG} round {self.migrations_done}/{self.settings.max_migrations} at step {step}"
            f"{' (deadline)' if last else ''}: rows {rows}, layers changed "
            f"{sum(p is not None for p in plan)}, slots received {moved} on EP rank "
            f"{self.ep_rank} ({nbytes / 2**20:.0f} MiB), "
            f"{(time.perf_counter() - t0) * 1e3:.0f} ms{note}"
        )
        if self.migrations_done >= self.settings.max_migrations:
            self._freeze(step)

    def _decay_counters(self, rows: int, local: np.ndarray) -> Optional[np.ndarray]:
        """Every counter keeps ``decay`` of its value, so later rounds follow recent traffic; the
        next round's fresh rows count from here. A counter near the int32 limit on any rank halves
        them all (the planners use only their ratios). Collective on the EP group.

        When EMA tracking is active and ``decay < 1``, returns the exact post-decay global counter
        matrix on rank 0 (None on other ranks) so per-rank floor rounding never drops counts."""
        from mpi4py import MPI

        assert self._comm is not None and self._hist is not None
        first = self.layers[0]
        decay = self.settings.decay
        peak = self._comm.allreduce(int(local.max(initial=0)), op=MPI.MAX)
        if peak * decay >= _COUNTER_HALVING_AT:
            decay = min(decay, 0.5)
        self._rows_at_last_round = rows
        if decay >= 1.0:
            return None
        self._hist.copy_(torch.floor(self._hist.double() * decay).to(torch.int32))
        decayed_local = np.floor(local.astype(np.float64) * decay).astype(np.int64)
        kept_local = int(decayed_local[0, : first.num_experts].sum())
        kept = int(self._comm.allreduce(kept_local, op=MPI.SUM))
        self._rows_at_last_round = kept // max(1, first.top_k)
        if not self._tracker.uses_ema:
            return None
        decayed_glob = np.empty_like(decayed_local) if self.ep_rank == 0 else None
        self._comm.Reduce(decayed_local, decayed_glob, op=MPI.SUM, root=0)
        return decayed_glob

    def _max_swaps(self, layer: _Layer) -> int:
        return int(self.settings.max_moved_fraction * len(layer.assign)) // 2

    def _cost_inputs(self, step: int, glob: np.ndarray) -> _CostInputs:
        """Reduce mean live rows over EP ranks and select one cost model per pass.

        Without live rows, use counted rows per step. Only initial round max_migrations
        can raise the estimate to the configured minimum. The measured counters stay unchanged.
        """
        from mpi4py import MPI

        a, b = cost_coeffs(self.ep_size)
        pids = sorted(self._live_rows)
        local = np.array(
            [float(np.mean(self._live_rows[p])) if self._live_rows[p] else 0.0 for p in pids]
        )
        total = np.empty_like(local)
        self._comm.Allreduce(local, total, op=MPI.SUM)
        steps = max(1, step - self._counting_since)
        min_batch_per_rank = self.settings.cost_min_batch_size_per_rank
        final_initial_round = (
            self.migrations_done == self.settings.max_migrations - 1 and self._readapt_count == 0
        )
        sm = get_sm_version()
        costs = {}
        for i, pid in enumerate(pids):
            fwd = float(total[i])
            if fwd <= 0:
                first = next((layer for layer in self.layers if layer.row_space == pid), None)
                counted = 0
                if first is not None:
                    counted = int(glob[first.index, : first.num_experts].sum()) // first.top_k
                fwd = counted / steps
            if min_batch_per_rank is not None and final_initial_round:
                rpr = 1 + self._draft_len if pid == 0 else self._rows_per_request[pid]
                assert rpr is not None
                fwd = max(fwd, float(min_batch_per_rank * rpr * self.ep_size))
            params = _tile_cost_params(sm, fwd / self.ep_size)
            costs[pid] = _PassCost(fwd, _tile_weight_fn(a, b, params), params[0])
        if self.ep_rank == 0:
            rows = {p: c.rows for p, c in costs.items()}
            tile_widths = {p: c.tile_n for p, c in costs.items()}
            logger.info(
                f"{_LOG} step {step}: cost planner a {a:g} us/expert, b {b:g} us/pick, rows per "
                f"forward over EP{self.ep_size}: {rows}, tile_n by pass: {tile_widths}"
            )
        return costs

    def _check_movable(self, step: int) -> None:
        """Once, collectively: a layer whose per-slot state some EP rank cannot move keeps its
        placement; the other layers are still learned."""
        from mpi4py import MPI

        pending = [layer for layer in self.layers if layer.movable is None]
        if not pending:
            return
        local = np.ones(len(pending), dtype=np.int32)
        reasons = {}
        for i, layer in enumerate(pending):
            try:
                if layer.slot_tensors is None:
                    layer.slot_tensors, layer.slot_bytes = _resolve_slot_tensors(layer)
            except (RuntimeError, ValueError) as e:
                local[i] = 0
                reasons[i] = e
        glob = np.empty_like(local)
        self._comm.Allreduce(local, glob, op=MPI.MIN)
        for i, layer in enumerate(pending):
            layer.movable = bool(glob[i])
            if not layer.movable:
                why = reasons.get(i, "another EP rank cannot move its per-slot state")
                logger.error(f"{_LOG} step {step}: layer {layer.index} keeps its placement: {why}")

    def apply_plan(
        self, plan: Sequence[Optional[List[int]]], step: int
    ) -> Optional[Tuple[int, int]]:
        """Collective on the EP group: move every layer to ``plan[layer]`` (its new slot -> expert
        list, None to keep it), its per-slot tensors GPU to GPU in place, and rewrite the placement
        tables. Every rank passes the same plan of movable layers. Returns (slots received here,
        bytes received), or None when a rank fails to prepare and the plan is skipped everywhere."""
        from mpi4py import MPI

        if len(plan) != len(self.layers):
            raise ValueError(
                f"{_LOG} plan length {len(plan)} does not match layer count {len(self.layers)}"
            )
        if any(new is not None and not layer.movable for layer, new in zip(self.layers, plan)):
            raise ValueError(f"{_LOG} the plan moves a layer that cannot move")
        for layer, new in zip(self.layers, plan):
            if new is not None and not is_valid_placement(
                new, layer.num_experts, layer.slots_per_rank, self.ep_size
            ):
                raise ValueError(
                    f"{_LOG} layer {layer.index}: invalid placement for {layer.num_experts} "
                    f"experts across {self.ep_size} x {layer.slots_per_rank} slots"
                )
        ok = 1
        try:
            self._prepare_local(plan)
        except (RuntimeError, ValueError) as e:  # incl. torch.cuda.OutOfMemoryError for staging
            logger.error(f"{_LOG} step {step}: prepare failed on EP rank {self.ep_rank}: {e!r}")
            self._staging = None
            ok = 0
        if self._comm.allreduce(ok, op=MPI.MIN) == 0:
            logger.error(f"{_LOG} step {step}: plan skipped on every rank")
            self._staging = None
            return None
        if self._expert_checksums is None:
            self._expert_checksums = self._gather_checksums()
        received = self._migrate(plan)
        torch.cuda.synchronize()
        bad = self._verify(received)
        self._staging = None
        if self._comm.allreduce(bad, op=MPI.SUM):
            raise RuntimeError(
                f"{_LOG} step {step}: slots on EP rank {self.ep_rank} hold the wrong expert after "
                f"migration ({bad} here)"
            )
        nbytes = sum(len(r) * layer.slot_bytes for r, layer in zip(received, self.layers))
        return sum(len(r) for r in received), nbytes

    def _freeze(self, step: int) -> None:
        self._flag.fill_(0)
        for bound in self._bounds:
            bound.fill_(-1)
        torch.cuda.synchronize()
        self.frozen = True
        self._readapt_deadline = None
        if self._can_readapt() and self._comm is not None:
            tot_r = self._mean_live_rows_ep(self._live_rows[0])
            if self.ep_rank == 0 and tot_r is not None:
                self._frozen_ep_rows = tot_r
            self._next_readapt_check = step + self.drift_config.readapt_cooldown_steps
            self._post_freeze_rows.clear()
        else:
            self._next_readapt_check = None
        logger.info(f"{_LOG} frozen at step {step} after {self.migrations_done} round(s)")

    # ------------------------------------------------------------------ migration
    def _layer_groups(self, layer: _Layer, new: List[int]) -> List[List[Tuple[int, int]]]:
        if layer.replicated:
            # One group: every source is read before any slot of the layer is written.
            transfers = copy_transfers(layer.assign, new, layer.slots_per_rank)
            return [transfers] if transfers else []
        transfers = build_transfers(layer.assign, new)
        cap = max(1, _STAGING_BYTES // max(1, layer.slot_bytes))
        return transfer_groups(transfers, layer.slots_per_rank, cap)

    def _prepare_local(self, plan: Sequence[Optional[List[int]]]) -> None:
        """Reserve the round's device buffers before its vote, so a rank without the memory skips
        the round on every rank: per transfer group this rank's incoming and outgoing slot rows,
        and the scratch to checksum a slot of every layer this rank checksums."""
        me = self.ep_rank
        first = self._expert_checksums is None  # the first round checksums every movable slot
        need = 0
        for layer, new in zip(self.layers, plan):
            if not layer.movable:
                continue
            spr = layer.slots_per_rank
            groups = [] if new is None else self._layer_groups(layer, new)
            for group in groups:
                rows = sum(1 for s, d in group if d // spr == me or s // spr == me)
                need = max(need, rows * layer.slot_bytes)
            if first or any(d // spr == me for group in groups for _, d in group):
                for t in layer.slot_tensors:
                    nb, nw = _slot_words(t)
                    need = max(need, 8 * nw + nb)
        self._staging = torch.empty(need, dtype=torch.uint8, device="cuda") if need else None

    def _migrate(self, plan: Sequence[Optional[List[int]]]) -> List[List[int]]:
        """Per layer, the local slots that received an expert."""
        received = []
        for layer, new in zip(self.layers, plan):
            if new is None:
                received.append([])
                continue
            start = self.ep_rank * layer.slots_per_rank
            transfers = (
                copy_transfers(layer.assign, new, layer.slots_per_rank)
                if layer.replicated
                else build_transfers(layer.assign, new)
            )
            received.append(
                [d - start for _, d in transfers if start <= d < start + layer.slots_per_rank]
            )
            for group in self._layer_groups(layer, new):
                self._migrate_group(layer, group)
            self._commit_tables(layer, new)
        return received

    def _migrate_group(self, layer: _Layer, transfers: List[Tuple[int, int]]) -> None:
        """Move one group of whole cycles: every incoming slot of this rank is staged before any
        slot of the group is overwritten, so the group's sources are intact while it moves. The
        outgoing slots are packed into the staging rows after the incoming ones."""
        import torch.distributed as dist

        spr, me, nbytes = layer.slots_per_rank, self.ep_rank, layer.slot_bytes
        incoming = sorted([(s, d) for s, d in transfers if d // spr == me], key=lambda x: x[1])
        row = {d: i for i, (_, d) in enumerate(incoming)}
        staging = self._staging
        ops = []
        out_row = len(incoming)
        # Both sides of a pair post its messages in destination-slot order, so they match.
        for s, d in sorted(transfers, key=lambda x: x[1]):
            src, dst = s // spr, d // spr
            if src == me and dst == me:
                _pack_slot(layer, s - me * spr, _row(staging, row[d], nbytes))
            elif src == me:
                buf = _row(staging, out_row, nbytes)
                out_row += 1
                _pack_slot(layer, s - me * spr, buf)
                ops.append(dist.P2POp(dist.isend, buf, dst, self._group))
            elif dst == me:
                ops.append(dist.P2POp(dist.irecv, _row(staging, row[d], nbytes), src, self._group))
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()
        for _, d in incoming:
            _unpack_slot(layer, d - me * spr, _row(staging, row[d], nbytes))

    def _commit_tables(self, layer: _Layer, new: List[int]) -> None:
        torch.cuda.synchronize()  # the balancer writes its device table from its own stream
        layer.balancer.set_initial_weight_assignments(list(new))
        layer.assign = list(new)
        spr = layer.slots_per_rank
        start = self.ep_rank * spr
        for mod in _moe_and_backend(layer.moe()):
            if hasattr(mod, "initial_global_assignments"):
                mod.initial_global_assignments = list(new)
            if hasattr(mod, "initial_local_expert_ids"):
                mod.initial_local_expert_ids = list(new[start : start + spr])
            hook = getattr(mod, "on_expert_placement_changed", None)
            if hook is not None:
                hook(list(new))

    # ------------------------------------------------------------------ verification
    def _gather_checksums(self) -> np.ndarray:
        """Checksum of every expert of every layer, from the slot that holds it now (its first copy).
        Every other copy must carry the same bytes, else the round fails on every rank."""
        from mpi4py import MPI

        emax = max(layer.num_experts for layer in self.layers)
        local = np.zeros((len(self.layers), emax), dtype=np.int64)
        sums = {}
        movable = [layer for layer in self.layers if layer.movable]
        for layer in movable:
            start = self.ep_rank * layer.slots_per_rank
            first: Dict[int, int] = {}
            for slot, expert in enumerate(layer.assign):
                first.setdefault(expert, slot)
            sums[layer.index] = _slot_checksums(layer, self._staging)
            for j, cs in sums[layer.index].items():
                if first[layer.assign[start + j]] == start + j:
                    local[layer.index, layer.assign[start + j]] = cs
        glob = np.empty_like(local)
        self._comm.Allreduce(local, glob, op=MPI.SUM)
        bad = 0
        for layer in movable:
            start = self.ep_rank * layer.slots_per_rank
            for j, cs in sums[layer.index].items():
                bad += int(cs != glob[layer.index, layer.assign[start + j]])
        if self._comm.allreduce(bad, op=MPI.SUM):
            raise RuntimeError(f"{_LOG} copies of an expert differ in bytes ({bad} slots here)")
        return glob

    def _verify(self, received: List[List[int]]) -> int:
        """Checksum every local slot that received an expert against that expert's checksum."""
        bad = 0
        for layer, slots in zip(self.layers, received):
            if not slots:
                continue
            start = self.ep_rank * layer.slots_per_rank
            for j, cs in _slot_checksums(layer, self._staging, slots).items():
                if cs != self._expert_checksums[layer.index, layer.assign[start + j]]:
                    bad += 1
        return bad


def _excess(load: np.ndarray, slot_expert: Sequence[int], slots_per_rank: int) -> float:
    rl = rank_loads(load, slot_expert, slots_per_rank)
    mean = rl.mean()
    return float((rl.max() - mean) / mean) if mean > 0 else 0.0


def _context_rows(req: LlmRequest) -> int:
    from tensorrt_llm._torch.pyexecutor.ced_replay import encoder_replay_tokens

    return int(getattr(req, "context_chunk_size", 0) or 0) + encoder_replay_tokens(req)


def _generated_tokens(req: LlmRequest) -> int:
    """Tokens a generation request has produced so far (its position in the response)."""
    return int(req.max_beam_num_tokens) - int(req.orig_prompt_len)


def _moe_and_backend(moe: torch.nn.Module) -> List[torch.nn.Module]:
    mods = [moe]
    backend = getattr(moe, "backend", None)
    if backend is not None and backend is not moe:
        mods.append(backend)
    return mods


def _weights_owner(moe: torch.nn.Module) -> torch.nn.Module:
    backend = getattr(moe, "backend", None)
    return backend if backend is not None else moe


def _follows_placement(layer: _Layer) -> bool:
    """Whether the layer's backend opts into re-placement by implementing
    ``on_expert_placement_changed``; another may keep expert state this controller does not move."""
    return hasattr(_weights_owner(layer.moe()), "on_expert_placement_changed")


def _backend_name(layer: _Layer) -> str:
    return type(_weights_owner(layer.moe())).__name__


def _resolve_slot_tensors(layer: _Layer) -> Tuple[List[torch.Tensor], int]:
    owner = _weights_owner(layer.moe())
    out = []
    for name in _SLOT_PARAM_NAMES:
        t = getattr(owner, name, None)
        if not isinstance(t, torch.Tensor) or t.dim() == 0 or t.numel() == 0:
            continue
        if t.shape[0] != layer.slots_per_rank:
            continue
        if not t.is_cuda or not t.is_contiguous():
            raise RuntimeError(f"{_LOG} per-slot tensor {name} must be a contiguous CUDA tensor")
        out.append(t.data)
    if not out:
        raise RuntimeError(
            f"{_LOG} layer {layer.index}: no per-slot tensors on {type(owner).__name__}"
        )
    named = [*owner.named_parameters(recurse=False), *owner.named_buffers(recurse=False)]
    unmoved = [
        name
        for name, t in named
        if name not in _SLOT_PARAM_NAMES
        and t.dim() > 0
        and t.numel() > 0
        and t.shape[0] == layer.slots_per_rank
    ]
    if unmoved:
        raise RuntimeError(
            f"{_LOG} layer {layer.index}: {type(owner).__name__} keeps per-slot tensors this "
            f"controller does not move: {unmoved}"
        )
    return out, sum(t[0].numel() * t.element_size() for t in out)


def _row(staging: torch.Tensor, i: int, nbytes: int) -> torch.Tensor:
    return staging[i * nbytes : (i + 1) * nbytes]


def _pack_slot(layer: _Layer, local_slot: int, buf: torch.Tensor) -> None:
    off = 0
    for t in layer.slot_tensors:
        src = t[local_slot].reshape(-1).view(torch.uint8)
        buf[off : off + src.numel()].copy_(src)
        off += src.numel()


def _unpack_slot(layer: _Layer, local_slot: int, buf: torch.Tensor) -> None:
    off = 0
    for t in layer.slot_tensors:
        dst = t[local_slot].reshape(-1).view(torch.uint8)
        dst.copy_(buf[off : off + dst.numel()])
        off += dst.numel()


def _slot_words(t: torch.Tensor) -> Tuple[int, int]:
    """(bytes, checksum words) of one slot of ``t``: int32 words, or its bytes when their count is
    not a multiple of four."""
    nb = t[0].numel() * t.element_size()
    return nb, nb // 4 if nb % 4 == 0 else nb


def _slot_runs(idx: Sequence[int], limit: int) -> List[Tuple[int, int]]:
    """[first, end) runs of consecutive sorted slot indices, each at most ``limit`` slots long."""
    runs: List[Tuple[int, int]] = []
    for j in idx:
        if runs and runs[-1][1] == j and j - runs[-1][0] < limit:
            runs[-1] = (runs[-1][0], j + 1)
        else:
            runs.append((j, j + 1))
    return runs


def _slot_checksums(
    layer: _Layer, scratch: torch.Tensor, slots: Optional[Sequence[int]] = None
) -> Dict[int, int]:
    """Checksums of local slots (all, or ``slots``): per tensor the int64 sum of the slot's int32
    words plus a strided partial sum, combined over tensors. Detects a slot holding another expert,
    stale data or a partial copy; works in ``scratch`` (uint8, ``8 * words + bytes`` of a slot at
    least) and reads the host once per layer."""
    idx = list(range(layer.slots_per_rank)) if slots is None else sorted(set(slots))
    if not idx:
        return {}
    out = torch.zeros(layer.slots_per_rank, dtype=torch.int64, device="cuda")
    for n, t in enumerate(layer.slot_tensors):
        rows = t.reshape(t.shape[0], -1).view(torch.uint8)
        nb, nw = _slot_words(t)
        for a, b in _slot_runs(idx, max(1, scratch.numel() // (8 * nw + nb))):
            k = b - a
            # The widened words come first, so the raw bytes after them start 8-byte aligned.
            wide = scratch[: 8 * k * nw].view(torch.int64).view(k, nw)
            raw = scratch[8 * k * nw : 8 * k * nw + k * nb].view(k, nb)
            raw.copy_(rows[a:b])
            wide.copy_(raw.view(torch.int32) if nb % 4 == 0 else raw)
            total = wide.sum(dim=1)
            part = wide[:, ::97].sum(dim=1)
            out[a:b] = out[a:b] * 1000003 + total * 7919 + part + n
    host = out.cpu().tolist()
    return {j: host[j] for j in idx}


# ----------------------------------------------------------------------------------- process-wide

_controllers: "weakref.WeakSet[WarmupPlacementController]" = weakref.WeakSet()


def register_controller(controller: WarmupPlacementController) -> None:
    _controllers.add(controller)


def on_executor_step(step: int) -> None:
    """Before every executor forward but warmup's, on every rank, with the executor's step counter."""
    for c in list(_controllers):
        c.on_step(step)


def on_executor_restart() -> None:
    """The executor's step counter restarts from 0 (it rebound its resources)."""
    for c in list(_controllers):
        c.reset_schedule()


def active() -> bool:
    """Whether any controller still needs per-step live-row inputs (counting or readapt-armed)."""
    return any(c.active for c in list(_controllers))


def counting() -> bool:
    """Whether any controller counts, so that ``set_live_rows`` uploads live-row inputs."""
    return any(c._counting() for c in list(_controllers))


def set_live_rows(
    requests: ScheduledRequests, draft_len: int, after: Optional[torch.cuda.Event] = None
) -> None:
    """The live-row bounds (and ``min_pos`` row masks) of the next forward for every controller;
    ``after`` as in ``WarmupPlacementController.set_live_rows``."""
    for c in list(_controllers):
        if c.active:
            c.set_live_rows(requests, draft_len, after)


def real_rows_of(requests: ScheduledRequests, draft_len: int) -> int:
    """Live MoE input rows of a scheduled batch: context chunks and generation tokens (1 +
    ``draft_len``) of the non-dummy requests. Attention-DP dummies and CUDA-graph padding requests
    follow the live ones in the token order."""
    rows = 0
    for req in requests.context_requests:
        if not req.is_dummy:
            rows += _context_rows(req)
    for req in requests.generation_requests:
        if not req.is_dummy:
            rows += 1 + int(draft_len or 0)
    return rows
