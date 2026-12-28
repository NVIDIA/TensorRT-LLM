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
"""Wave-clean contiguous whole-head redistribution for Ulysses-8 DiT attention (Round 4 Mode A).

Redistributes whole attention heads across ranks (e.g. ``H_r in {6, 7, 8}`` with
``sum_r H_r == 56``) while preserving 100% contiguous head ownership per rank:
  - Rank ``r`` owns global heads ``[head_offsets[r], head_offsets[r] + H_r)``.
  - Zero KV replication (every K and V head lands on strictly one rank).
  - Zero ragged Q-row fragmentation (every rank runs standard contiguous ``[1, S_valid, H_r, 128]``).
  - Wave-clean on 152-SM (76-cluster) GB200 at ``S = 37,912`` (75 clusters/head):
      * ``H_r = 6`` -> 450 clusters = 6 waves (98.7% full; 4+2 or 5+1 CE split = 6 waves).
      * ``H_r = 7`` -> 525 clusters = 7 waves (98.7% full; 5+2 or 6+1 CE split = 7 waves).
      * ``H_r = 8`` -> 600 clusters = 8 waves (98.7% full; 6+2 or 7+1 CE split = 8 waves).

All controls are strictly opt-in (default OFF -> exact v7b4 uniform ``(7,)*8`` behavior):
  - ``H3_R4_HEAD_COUNTS``: explicit comma-separated 8-tuple, e.g. ``"7,7,7,7,8,7,6,7"``.
  - ``H3_R4_HEAD_BALANCE``: ``"0"`` (default OFF) | ``"auto"`` (compute from calibrated rank times).
  - ``H3_R4_HEAD_BALANCE_ALPHA``: SwPowerCap duty-cycle de-amplification exponent (default ``0.60``).
  - ``H3_R4_HEAD_BALANCE_MAX_DELTA``: max head delta from uniform 7 (default ``1`` -> ``{6, 7, 8}``).
  - ``H3_R4_HEAD_BALANCE_MIN_GAIN``: minimum relative makespan gain to accept transfer (default ``0.005``).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Sequence

import torch

NUM_HEADS = 56
WORLD_SIZE = 8
UNIFORM_HEADS_PER_RANK = NUM_HEADS // WORLD_SIZE  # 7
CLUSTER_M = 512
DEFAULT_NUM_CLUSTERS = 76


@dataclass(frozen=True)
class WholeHeadPlan:
    """Immutable contiguous whole-head ownership plan across all Ulysses ranks."""

    head_counts: tuple[int, ...]
    head_offsets: tuple[int, ...]
    head_to_peer: tuple[int, ...]
    head_to_hloc: tuple[int, ...]
    world_size: int = WORLD_SIZE
    num_heads: int = NUM_HEADS

    @property
    def is_uniform(self) -> bool:
        expected = self.num_heads // self.world_size
        return all(h == expected for h in self.head_counts)

    def rank_heads(self, rank: int) -> int:
        return self.head_counts[rank]

    def rank_offset(self, rank: int) -> int:
        return self.head_offsets[rank]

    def max_heads_per_rank(self) -> int:
        return max(self.head_counts)


@dataclass(frozen=True)
class WholeHeadDeviceTables:
    """Cached CUDA int32 routing tables for ``H3QkvP2PCute(var_heads=True)``."""

    plan: WholeHeadPlan
    head_to_peer_dev: torch.Tensor
    head_to_hloc_dev: torch.Tensor
    peer_head_counts_dev: torch.Tensor


_ACTIVE_WHOLE_HEAD_PLANS: dict[str, WholeHeadPlan] = {}
_DEVICE_TABLE_CACHE: dict[tuple[int, tuple[int, ...]], WholeHeadDeviceTables] = {}


def _env_str(name: str, default: str = "") -> str:
    raw = os.environ.get(name)
    return default if raw is None else raw.strip()


def _env_float(name: str, default: float, *, min_val: float = 0.0, max_val: float = 2.0) -> float:
    raw = _env_str(name)
    if not raw:
        return default
    try:
        v = float(raw)
    except ValueError:
        return default
    if not math.isfinite(v) or v < min_val or v > max_val:
        return default
    return v


def _env_int(name: str, default: int, *, min_val: int = 0, max_val: int = 6) -> int:
    raw = _env_str(name)
    if not raw:
        return default
    try:
        v = int(raw)
    except ValueError:
        return default
    if v < min_val or v > max_val:
        return default
    return v


def r4_head_balance_mode() -> str:
    """Return ``'explicit'``, ``'auto'``, or ``'off'`` (default ``'off'``)."""
    if _env_str("H3_R4_HEAD_COUNTS"):
        return "explicit"
    raw = _env_str("H3_R4_HEAD_BALANCE", "0").lower()
    if raw in ("auto", "1", "true", "yes", "on"):
        return "auto"
    return "off"


def r4_head_balance_enabled() -> bool:
    return r4_head_balance_mode() != "off"


def r4_head_balance_alpha() -> float:
    # Default 0.0 because get_calibrated_fmha_times() is already SwPowerCap-deamplified once by
    # lock_warmup_calibrated_fmha_times(); set H3_R4_HEAD_BALANCE_ALPHA > 0 only for raw times.
    return _env_float("H3_R4_HEAD_BALANCE_ALPHA", 0.0, min_val=0.0, max_val=1.5)


def r4_head_balance_max_delta() -> int:
    return _env_int("H3_R4_HEAD_BALANCE_MAX_DELTA", 1, min_val=0, max_val=3)


def r4_head_balance_min_gain() -> float:
    return _env_float("H3_R4_HEAD_BALANCE_MIN_GAIN", 0.005, min_val=0.0, max_val=0.5)


def build_whole_head_plan(
    head_counts: Sequence[int],
    *,
    world_size: int = WORLD_SIZE,
    num_heads: int = NUM_HEADS,
    min_heads: int = 1,
    max_heads: int = 12,
) -> WholeHeadPlan:
    """Validate and construct an immutable contiguous ``WholeHeadPlan``."""
    counts = tuple(int(h) for h in head_counts)
    if len(counts) != world_size:
        raise ValueError(f"head_counts must have {world_size} entries, got {len(counts)}: {counts}")
    if sum(counts) != num_heads:
        raise ValueError(
            f"sum(head_counts)={sum(counts)} must equal num_heads={num_heads}: {counts}"
        )
    for r, h in enumerate(counts):
        if h < min_heads or h > max_heads:
            raise ValueError(
                f"Rank {r} head count {h} out of valid range [{min_heads}, {max_heads}]: {counts}"
            )

    offsets: list[int] = []
    h2p: list[int] = []
    h2l: list[int] = []
    cursor = 0
    for peer, h_cnt in enumerate(counts):
        offsets.append(cursor)
        for h_loc in range(h_cnt):
            h2p.append(peer)
            h2l.append(h_loc)
        cursor += h_cnt

    return WholeHeadPlan(
        head_counts=counts,
        head_offsets=tuple(offsets),
        head_to_peer=tuple(h2p),
        head_to_hloc=tuple(h2l),
        world_size=world_size,
        num_heads=num_heads,
    )


def parse_head_counts_spec(
    spec: str,
    *,
    world_size: int = WORLD_SIZE,
    num_heads: int = NUM_HEADS,
    max_delta: int | None = None,
) -> WholeHeadPlan:
    """Parse ``'7,7,7,7,8,7,6,7'`` into a validated ``WholeHeadPlan``."""
    tokens = [tok.strip() for tok in spec.split(",") if tok.strip()]
    counts = tuple(int(tok) for tok in tokens)
    base = num_heads // world_size
    if max_delta is not None:
        min_h = max(1, base - max_delta)
        max_h = min(12, base + max_delta)
    else:
        min_h, max_h = 1, 12
    return build_whole_head_plan(
        counts,
        world_size=world_size,
        num_heads=num_heads,
        min_heads=min_h,
        max_heads=max_h,
    )


def _rank_wave_cost(
    per_head_ms: float,
    heads: int,
    *,
    clusters_per_head: int,
    num_clusters: int,
    wave_beta: float = 0.50,
) -> float:
    """Predict rank attention latency for ``heads`` whole heads including wave quantization."""
    total_c = heads * clusters_per_head
    waves = (total_c + num_clusters - 1) // num_clusters
    ideal_waves = total_c / float(num_clusters)
    eff_waves = wave_beta * waves + (1.0 - wave_beta) * ideal_waves
    # Normalize relative to 1 head's ideal wave share so uniform H=7 gives ~7 * per_head_ms
    return per_head_ms * (eff_waves * float(num_clusters) / float(max(1, clusters_per_head)))


def solve_whole_head_allocation(
    uniform_rank_times_ms: Sequence[float],
    *,
    seq_len: int = 37912,
    num_clusters: int = DEFAULT_NUM_CLUSTERS,
    world_size: int = WORLD_SIZE,
    num_heads: int = NUM_HEADS,
    max_delta: int = 1,
    powercap_alpha: float = 0.0,
    min_gain_frac: float = 0.005,
    wave_beta: float = 0.50,
) -> tuple[WholeHeadPlan, dict[str, object]]:
    """Compute wave-clean minimax whole-head allocation ``H_r in [7-d, 7+d]`` under SwPowerCap.

    When ``uniform_rank_times_ms`` comes from ``get_calibrated_fmha_times()`` (already
    SwPowerCap-deamplified once by ``lock_warmup_calibrated_fmha_times``), use the default
    ``powercap_alpha=0.0`` to avoid double de-amplification. When passing raw barrier-rested
    uniform times directly, supply ``powercap_alpha > 0`` (e.g. ``0.25..0.60``) to apply
    ``rate_r = (t_r / H_base) * (t_r / max(t))^(-alpha)``.
    """
    times = [float(t) for t in uniform_rank_times_ms]
    if len(times) != world_size or any(t <= 0.0 or not math.isfinite(t) for t in times):
        raise ValueError(f"Invalid uniform_rank_times_ms: {times}")

    h_base = num_heads // world_size
    min_h = max(1, h_base - max_delta)
    max_h = min(12, h_base + max_delta)
    c_per_head = max(1, (int(seq_len) + CLUSTER_M - 1) // CLUSTER_M)

    t_max = max(times)
    # 100%-duty SwPowerCap-adjusted per-head cost rate for each rank.
    per_head_rates = [
        (t / float(h_base)) * ((t / t_max) ** (-float(powercap_alpha))) for t in times
    ]

    counts = [h_base] * world_size

    def _makespan(cur_counts: Sequence[int]) -> tuple[float, list[float]]:
        costs = [
            _rank_wave_cost(
                per_head_rates[r],
                cur_counts[r],
                clusters_per_head=c_per_head,
                num_clusters=num_clusters,
                wave_beta=wave_beta,
            )
            for r in range(world_size)
        ]
        return max(costs), costs

    base_makespan, base_costs = _makespan(counts)
    cur_makespan = base_makespan

    transfers: list[tuple[int, int]] = []
    # Exact greedy minimax transfers (for W=8, max_delta<=3, terminates in <= 12 steps).
    for _ in range(world_size * max(1, max_delta)):
        _, costs = _makespan(counts)
        donor = max(range(world_size), key=lambda r: (costs[r], -r))
        if counts[donor] <= min_h:
            break
        best_helper = -1
        best_ms = cur_makespan
        for r in range(world_size):
            if r == donor or counts[r] >= max_h:
                continue
            cand = list(counts)
            cand[donor] -= 1
            cand[r] += 1
            cand_ms, _ = _makespan(cand)
            if cand_ms < best_ms - 1e-9:
                best_ms = cand_ms
                best_helper = r
        if best_helper < 0:
            break
        counts[donor] -= 1
        counts[best_helper] += 1
        cur_makespan = best_ms
        transfers.append((donor, best_helper))

    rel_gain = (base_makespan - cur_makespan) / base_makespan if base_makespan > 0 else 0.0
    accepted = bool(transfers) and (rel_gain >= float(min_gain_frac))
    if not accepted:
        counts = [h_base] * world_size
        cur_makespan = base_makespan
        transfers = []

    plan = build_whole_head_plan(
        counts,
        world_size=world_size,
        num_heads=num_heads,
        min_heads=min_h,
        max_heads=max_h,
    )
    _, final_costs = _makespan(counts)
    diag: dict[str, object] = {
        "accepted": accepted,
        "head_counts": plan.head_counts,
        "transfers": transfers,
        "base_makespan_ms": round(base_makespan, 4),
        "final_makespan_ms": round(cur_makespan, 4),
        "predicted_gain_pct": round(rel_gain * 100.0, 3),
        "powercap_alpha": float(powercap_alpha),
        "per_head_rates_ms": [round(x, 4) for x in per_head_rates],
        "base_costs_ms": [round(x, 4) for x in base_costs],
        "final_costs_ms": [round(x, 4) for x in final_costs],
    }
    return plan, diag


def set_active_whole_head_plan(
    group_name: str | None,
    plan: WholeHeadPlan | None,
) -> WholeHeadPlan | None:
    """Install or clear the active ``WholeHeadPlan`` for ``group_name`` (outside Dynamo guards)."""
    if not group_name:
        return None
    prev = _ACTIVE_WHOLE_HEAD_PLANS.get(group_name)
    if plan is None:
        _ACTIVE_WHOLE_HEAD_PLANS.pop(group_name, None)
    else:
        _ACTIVE_WHOLE_HEAD_PLANS[group_name] = plan
    return prev


def resolve_active_whole_head_plan(
    group_name: str | None = None,
    *,
    seq_len: int = 37912,
    num_clusters: int = DEFAULT_NUM_CLUSTERS,
    calibrated_rank_times_ms: Sequence[float] | None = None,
) -> WholeHeadPlan | None:
    """Resolve active ``WholeHeadPlan`` or return ``None`` when uniform v7b4 mode applies."""
    if group_name:
        active = _ACTIVE_WHOLE_HEAD_PLANS.get(group_name)
        if active is not None:
            return None if active.is_uniform else active

    explicit_spec = _env_str("H3_R4_HEAD_COUNTS")
    if explicit_spec:
        plan = parse_head_counts_spec(explicit_spec)
        return None if plan.is_uniform else plan

    if r4_head_balance_mode() == "auto" and calibrated_rank_times_ms is not None:
        plan, _ = solve_whole_head_allocation(
            calibrated_rank_times_ms,
            seq_len=seq_len,
            num_clusters=num_clusters,
            max_delta=r4_head_balance_max_delta(),
            powercap_alpha=r4_head_balance_alpha(),
            min_gain_frac=r4_head_balance_min_gain(),
        )
        if not plan.is_uniform:
            if group_name:
                _ACTIVE_WHOLE_HEAD_PLANS[group_name] = plan
            return plan
    return None


def get_whole_head_device_tables(
    plan: WholeHeadPlan,
    device: torch.device,
) -> WholeHeadDeviceTables:
    """Return cached int32 device routing tables for ``plan`` on ``device`` (0 per-step H2D)."""
    dev_idx = (
        device.index
        if device.index is not None
        else (torch.cuda.current_device() if device.type == "cuda" else -1)
    )
    key = (int(dev_idx), plan.head_counts)
    cached = _DEVICE_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False):
        h2p = torch.tensor(plan.head_to_peer, dtype=torch.int32, device=device)
        h2l = torch.tensor(plan.head_to_hloc, dtype=torch.int32, device=device)
        phc = torch.tensor(plan.head_counts, dtype=torch.int32, device=device)
    entry = WholeHeadDeviceTables(
        plan=plan,
        head_to_peer_dev=h2p,
        head_to_hloc_dev=h2l,
        peer_head_counts_dev=phc,
    )
    _DEVICE_TABLE_CACHE[key] = entry
    return entry


def cleanup_whole_head_caches() -> None:
    _ACTIVE_WHOLE_HEAD_PLANS.clear()
    _DEVICE_TABLE_CACHE.clear()


__all__ = [
    "CLUSTER_M",
    "DEFAULT_NUM_CLUSTERS",
    "NUM_HEADS",
    "UNIFORM_HEADS_PER_RANK",
    "WORLD_SIZE",
    "WholeHeadDeviceTables",
    "WholeHeadPlan",
    "build_whole_head_plan",
    "cleanup_whole_head_caches",
    "get_whole_head_device_tables",
    "parse_head_counts_spec",
    "r4_head_balance_alpha",
    "r4_head_balance_enabled",
    "r4_head_balance_max_delta",
    "r4_head_balance_min_gain",
    "r4_head_balance_mode",
    "resolve_active_whole_head_plan",
    "set_active_whole_head_plan",
    "solve_whole_head_allocation",
]
