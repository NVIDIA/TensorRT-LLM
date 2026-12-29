# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical power rule, boundedness veto, and boundary search for the ReactGraph power probe.

A candidate batch size is saturated (``hot``) when the least-busy rank keeps a
kernel resident for at least ``HOST_UTIL_CUTOFF`` of every window AND a power
signal is at its wall: the absolute TGP mark, the power/thermal clock cap, or a
relative mark below a measured saturation ceiling. Graphs only remove host
launch gaps, so a size whose GPU still sits kernel-free between launches is
``cold`` however much power it draws.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# Relative mark: sharded deployments never reach the absolute mark, so a size also counts as
# at its wall once it draws REL_CUTOFF of a saturated ceiling pass on the same layout.
REL_CUTOFF = 0.95
# Share of a window with the SM clock held down for power or thermal reasons.
CAP_CUTOFF = 0.5
# Residency below which a window has kernel-free time that graphs remove.
UTIL_CUTOFF = 0.95
# Below UTIL_CUTOFF so residency noise cannot override the wall: power-saturated B200 windows
# read 0.93-0.99. This is the residency gate on every cut.
HOST_UTIL_CUTOFF = 0.9
# The low-utilization clock counter still counted 0.39 s of a 2 s full-load B200 window.
LOW_UTIL_CUTOFF = 0.5
MIN_SAMPLES = 3
MAX_SAMPLES = 7
_T_CRITICAL_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
}
# NVML clocks-event-reason bits (nvmlClocksEventReason*): SwPowerCap, HwPowerBrakeSlowdown,
# SwThermalSlowdown, HwThermalSlowdown, HwSlowdown. A user clock lock (nvidia-smi -lgc) advances
# violation counters while setting none of these bits.
_HW_SLOWDOWN = 0x8
_POWER_CAP_REASONS = 0x4 | 0x80 | _HW_SLOWDOWN
_THERMAL_CAP_REASONS = 0x20 | 0x40 | _HW_SLOWDOWN
_CAP_REASONS = {
    "power_violation_ns": _POWER_CAP_REASONS,
    "thermal_violation_ns": _THERMAL_CAP_REASONS,
}
GROUP_REDUCTIONS = (
    ("u_res", "min"),
    ("p_wall", "max"),
    ("power_capped_frac", "max"),
    ("thermal_capped_frac", "max"),
    ("low_util_frac", "max"),
)
# The least-resident rank sets the step time of a synchronous group, so a wall read only on its
# waiting peers is not a limit.
STARVED_KEYS = ("p_wall", "power_capped_frac", "thermal_capped_frac")


@dataclass(frozen=True)
class Thresholds:
    wall_cutoff: float
    util_cutoff: float = UTIL_CUTOFF
    cap_cutoff: float = CAP_CUTOFF
    low_util_cutoff: float = LOW_UTIL_CUTOFF
    host_util_cutoff: float = HOST_UTIL_CUTOFF


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _present(*values: Any) -> list[float]:
    return [number for number in (_number(value) for value in values) if number is not None]


def classify_samples(
    samples: Sequence[float],
    *,
    cutoff: float,
    min_samples: int = MIN_SAMPLES,
    max_samples: int = MAX_SAMPLES,
) -> str:
    """Classify a sample mean as ``hot``, ``cold``, ``pending``, or ``ambiguous`` (95% Student-t CI)."""
    values = [float(v) for v in samples]
    count = len(values)
    if count < min_samples:
        return "pending"
    if all(v == values[0] for v in values):
        mean = values[0]
        variance = 0.0
    else:
        mean = sum(values) / count
        variance = sum((v - mean) ** 2 for v in values) / (count - 1)
    half_width = _T_CRITICAL_95[count - 1] * math.sqrt(variance / count)
    if mean - half_width >= cutoff:
        return "hot"
    if mean + half_width < cutoff:
        return "cold"
    return "ambiguous" if count >= max_samples else "pending"


def effective_cutoff(
    abs_cutoff: float, ceiling_pct: float | None, rel_cutoff: float = REL_CUTOFF
) -> float:
    """The lower of the absolute TGP mark and ``rel_cutoff`` of a measured ceiling."""
    if ceiling_pct is None or ceiling_pct <= 0:
        return float(abs_cutoff)
    return min(float(abs_cutoff), float(rel_cutoff) * float(ceiling_pct))


def classify_physical(
    power: Sequence[float],
    capped: Sequence[float] | None,
    util: Sequence[float] | None,
    *,
    tgp_cutoff: float,
    relative_cutoff: float | None = None,
    cap_cutoff: float = CAP_CUTOFF,
    util_cutoff: float = HOST_UTIL_CUTOFF,
) -> dict[str, str | None]:
    """Utilization-gated wall classification of one size's windows.

    ``hot`` when utilization is confidently at least ``util_cutoff`` and a power
    signal (absolute power, clock cap, relative power) is confidently hot.
    ``cold`` when utilization is confidently below the cutoff, every power signal
    is confidently below its mark, or utilization is unavailable (it cannot
    confirm saturation). ``capped=None`` drops the clock-cap signal and
    ``relative_cutoff=None`` the relative one.
    """
    power_state = classify_samples(power, cutoff=tgp_cutoff)
    cap_state = None if capped is None else classify_samples(capped, cutoff=cap_cutoff)
    relative_state = (
        None if relative_cutoff is None else classify_samples(power, cutoff=relative_cutoff)
    )
    power_states = [
        state for state in (power_state, cap_state, relative_state) if state is not None
    ]
    util_state = None if util is None else classify_samples(util, cutoff=util_cutoff)
    if util_state is None:
        state = "pending" if "pending" in power_states else "cold"
    elif util_state == "cold" or all(s == "cold" for s in power_states):
        state = "cold"
    elif util_state == "hot" and "hot" in power_states:
        state = "hot"
    elif util_state == "pending" or "pending" in power_states:
        state = "pending"
    else:
        state = "ambiguous"
    return {"state": state, "power": power_state, "cap": cap_state, "util": util_state}


def violation_fraction(
    pre: Mapping[str, Any], post: Mapping[str, Any], key: str, window_s: float
) -> float | None:
    """Share of ``window_s`` a cumulative NVML violation counter (ns) advanced.

    For the power and thermal counters, 0 when the clocks-event reasons at both
    window ends rule out a cap, and ``None`` when the reasons are unreadable.
    """
    start, end = pre.get(key), post.get(key)
    if not isinstance(start, int) or not isinstance(end, int) or window_s <= 0:
        return None
    mask = _CAP_REASONS.get(key)
    if mask is not None:
        reasons = [
            value
            for value in (pre.get("clocks_event_reasons"), post.get("clocks_event_reasons"))
            if isinstance(value, int) and not isinstance(value, bool)
        ]
        if not reasons:
            return None
        if not any(value & mask for value in reasons):
            return 0.0
    return min(max(end - start, 0) / 1e9 / window_s, 1.0)


def capped_fraction(
    pre: Mapping[str, Any], post: Mapping[str, Any], window_s: float
) -> float | None:
    """Max share of the window spent power- or thermal-capped; ``None`` without readable telemetry."""
    fracs = _present(
        violation_fraction(pre, post, "power_violation_ns", window_s),
        violation_fraction(pre, post, "thermal_violation_ns", window_s),
    )
    return max(fracs) if fracs else None


def window_signals(
    pre: Mapping[str, Any],
    post: Mapping[str, Any],
    *,
    window_s: float,
    p_wall: float | None,
    u_res: float | None,
) -> dict[str, float | None]:
    """This rank's boundedness signals for one window; missing inputs give ``None`` fields."""
    return {
        "u_res": u_res,
        "p_wall": p_wall,
        "power_capped_frac": violation_fraction(pre, post, "power_violation_ns", window_s),
        "thermal_capped_frac": violation_fraction(pre, post, "thermal_violation_ns", window_s),
        "low_util_frac": violation_fraction(pre, post, "low_util_violation_ns", window_s),
    }


def reduce_signals(
    local: Mapping[str, Any], allreduce: Callable[[float, str], float]
) -> dict[str, float | None]:
    """Group signals: one collective per ``GROUP_REDUCTIONS`` and ``STARVED_KEYS`` entry, same order on every rank.

    A rank without a value sends -1; a ``min`` then reads ``None`` and a ``max``
    reads the other ranks' value. ``starved_*`` keys carry the least-resident
    rank's own wall signals.
    """
    group: dict[str, float | None] = {}
    for key, op in GROUP_REDUCTIONS:
        value = _number(local.get(key))
        reduced = allreduce(-1.0 if value is None else value, op)
        group[key] = None if reduced < 0 else reduced
    u_res = _number(local.get("u_res"))
    starved = (
        u_res is not None
        and group["u_res"] is not None
        and u_res <= group["u_res"] + 1e-6
    )
    for key in STARVED_KEYS:
        value = _number(local.get(key)) if starved else None
        reduced = allreduce(-1.0 if value is None else value, "max")
        group[f"starved_{key}"] = None if reduced < 0 else reduced
    return group


def starved_at_wall(signals: Mapping[str, Any], thresholds: Thresholds) -> bool | None:
    """Whether the least-resident rank is itself at the wall; ``None`` without its signals."""
    p_wall = _number(signals.get("starved_p_wall"))
    capped = _present(
        signals.get("starved_power_capped_frac"), signals.get("starved_thermal_capped_frac")
    )
    if p_wall is None and not capped:
        return None
    return (p_wall is not None and p_wall >= thresholds.wall_cutoff) or (
        bool(capped) and max(capped) >= thresholds.cap_cutoff
    )


def mean_signals(windows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """Per-key mean of the numeric signals over windows; keys absent everywhere are ``None``."""
    keys = [key for window in windows for key in window]
    out: dict[str, float | None] = {}
    for key in dict.fromkeys(keys):
        values = _present(*(window.get(key) for window in windows))
        out[key] = sum(values) / len(values) if values else None
    return out


def classify_window(signals: Mapping[str, Any], thresholds: Thresholds) -> str:
    """``host_bound``, ``power_saturated``, ``device_bound``, or ``ambiguous`` for group signals."""
    p_wall = _number(signals.get("p_wall"))
    capped = _present(signals.get("power_capped_frac"), signals.get("thermal_capped_frac"))
    at_wall = (p_wall is not None and p_wall >= thresholds.wall_cutoff) or (
        bool(capped) and max(capped) >= thresholds.cap_cutoff
    )
    u_res = _number(signals.get("u_res"))
    low_util = _number(signals.get("low_util_frac"))
    idle_clock = low_util is not None and low_util >= thresholds.low_util_cutoff
    if u_res is not None and u_res < thresholds.host_util_cutoff:
        return "host_bound"
    if at_wall:
        return "power_saturated"
    if u_res is None:
        return "host_bound" if idle_clock else "ambiguous"
    if u_res < thresholds.util_cutoff:
        return "host_bound"
    return "ambiguous" if idle_clock else "device_bound"


def veto(
    classification: Mapping[str, str | None],
    groups: Sequence[Mapping[str, Any]],
    thresholds: Thresholds,
) -> str:
    """Final state of a size: a host-bound size without a physical wall stays cold.

    A confident physical wall (power or clock cap) bypasses the veto, but only
    when the least-resident rank reads that wall too. When physical wall
    signals are confidently cold, an ambiguous relative or residency mark on a
    host-bound summary also resolves cold because every resolution is cold.
    """
    state = str(classification["state"])
    if state not in ("hot", "ambiguous") or not groups:
        return state
    summary = mean_signals(groups)
    if state == "ambiguous":
        wall_cold = classification.get("power") == "cold" and classification.get("cap") in (
            None,
            "cold",
        )
        if wall_cold and classify_window(summary, thresholds) == "host_bound":
            return "cold"
        return state
    wall_hot = "hot" in (classification.get("power"), classification.get("cap"))
    at_physical_wall = wall_hot and starved_at_wall(summary, thresholds) is not False
    if not at_physical_wall and classify_window(summary, thresholds) == "host_bound":
        return "cold"
    return state


def search_power_boundary(
    sizes_asc: Sequence[int],
    classify: Callable[[int], str],
) -> dict[str, Any]:
    """Binary-search a ladder for its first hot size and confirm the adjacent transition.

    ``classify`` returns ``hot``, ``cold``, or ``ambiguous``. The top is
    measured first; a non-hot top ends the search with ``cutoff=None`` and the
    top state reported as measured. Below the top, an ambiguous size counts as
    cold, and a bracket containing one is searched again. The first hot size's
    neighbours are then measured: a monotonic cold/hot/hot transition cuts just
    below it, otherwise the cutoff falls back to the largest confirmed-cold size
    below it. ``cutoff=0`` means no size below the first hot one is cold.
    """
    ordered = sorted(set(int(size) for size in sizes_asc))
    measured: dict[int, str] = {}
    ambiguous_sizes: set[int] = set()
    probes: list[tuple[int, str]] = []

    def probe(index: int) -> str:
        size = ordered[index]
        if size not in measured:
            state = classify(size)
            if state not in ("hot", "cold", "ambiguous"):
                raise ValueError(f"unknown power classification {state!r}")
            probes.append((size, state))
            if state == "ambiguous":
                ambiguous_sizes.add(size)
                state = "cold"
            measured[size] = state
        return measured[size]

    result: dict[str, Any] = {
        "top": None,
        "cutoff": None,
        "first_hot": None,
        "probes": probes,
        "conservative_fallback": False,
    }
    if not ordered:
        return result
    top_index = len(ordered) - 1
    probe(top_index)
    result["top"] = probes[0][1]
    if result["top"] != "hot":
        return result

    lo, hi = 0, top_index
    while lo < hi:
        mid = (lo + hi) // 2
        if probe(mid) == "hot":
            hi = mid
        else:
            lo = mid + 1
    hot_index = hi
    cold_floor = max(
        (
            index
            for index in range(hot_index)
            if measured.get(ordered[index]) == "cold" and ordered[index] not in ambiguous_sizes
        ),
        default=-1,
    )
    if any(ordered[index] in ambiguous_sizes for index in range(cold_floor + 1, hot_index)):
        lo, hi = cold_floor + 1, hot_index
        while lo < hi:
            mid = (lo + hi) // 2
            if probe(mid) == "hot":
                hi = mid
            else:
                lo = mid + 1
        hot_index = hi

    first_hot = ordered[hot_index]
    predecessor = probe(hot_index - 1) if hot_index > 0 else None
    next_state = probe(hot_index + 1) if hot_index + 1 < len(ordered) else None
    result["first_hot"] = first_hot
    if predecessor in (None, "cold") and next_state in (None, "hot"):
        result["cutoff"] = ordered[hot_index - 1] if hot_index > 0 else 0
        return result
    result["conservative_fallback"] = True
    result["cutoff"] = max(
        (
            size
            for size, state in measured.items()
            if size < first_hot and state == "cold" and size not in ambiguous_sizes
        ),
        default=0,
    )
    return result
