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
"""Dual-loop AIMD online controller for KVCacheManagerV2 disk host-reserve calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass

MIN_ONBOARD_SHARE: float = 0.15
MAX_ONBOARD_SHARE: float = 0.80
FAST_MD_FACTOR: float = 0.70
FAST_AI_STEP: float = 0.04
FAST_AI_CLEAN_WINDOWS: int = 2
MIN_EVICT_FLOOR_FRACTION: float = 0.04

REQ_WRITE_RATIO_THRESHOLD: float = 0.05
PENDING_SATURATION_RATIO: float = 0.85

MIN_RESERVE_FRACTION: float = 0.05
MAX_RESERVE_FRACTION: float = 0.25
SLOW_GROW_STEP: float = 0.02
SLOW_GROW_WINDOWS: int = 2
SLOW_DECAY_STEP: float = 0.01
SLOW_DECAY_WINDOWS: int = 8
SLOW_DECAY_FREE_RATIO: float = 0.55

MIN_MAX_PENDING_WRITE_BYTES: int = 8 << 30
MAX_MAX_PENDING_WRITE_BYTES: int = 32 << 30
BW_EMA_BETA: float = 0.3

_INTERVAL_EPS_S: float = 1e-9


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(slots=True)
class DiskCalibWindowStats:
    """Disk I/O, host-headroom, and onboarding telemetry over one observation window."""

    elapsed_s: float = 0.0
    required_write_bytes: int = 0
    background_write_bytes: int = 0
    write_bytes: int = 0
    busy_time_ns: int = 0
    reserve_deferred_pages: int = 0
    pending_write_bytes_peak: int = 0
    onboard_throttled: int = 0
    onboard_oom_or_bypass: int = 0
    active_onboard: bool = False
    min_group_free_fraction: float = 0.0


@dataclass(slots=True)
class DiskCalibDecision:
    """Control outputs produced by one step of AdaptiveDiskReserveController."""

    onboard_share: float
    evict_floor_fraction: float
    reserve_fraction: float
    max_pending_write_bytes: int
    reserve_changed: bool
    max_pending_changed: bool
    reason: str


@dataclass(slots=True)
class _WindowAccumulator:
    """Internal accumulator aggregating sub-interval DiskCalibWindowStats samples."""

    elapsed_s: float = 0.0
    required_write_bytes: int = 0
    background_write_bytes: int = 0
    write_bytes: int = 0
    busy_time_ns: int = 0
    reserve_deferred_pages: int = 0
    pending_write_bytes_peak: int = 0
    onboard_throttled: int = 0
    onboard_oom_or_bypass: int = 0
    active_onboard: bool = False
    min_group_free_fraction: float = 0.0
    has_samples: bool = False

    def add(self, stats: DiskCalibWindowStats) -> None:
        self.elapsed_s += max(0.0, float(stats.elapsed_s))
        self.required_write_bytes += max(0, int(stats.required_write_bytes))
        self.background_write_bytes += max(0, int(stats.background_write_bytes))
        self.write_bytes += max(0, int(stats.write_bytes))
        self.busy_time_ns += max(0, int(stats.busy_time_ns))
        self.reserve_deferred_pages = max(
            self.reserve_deferred_pages, max(0, int(stats.reserve_deferred_pages))
        )
        self.pending_write_bytes_peak = max(
            self.pending_write_bytes_peak, max(0, int(stats.pending_write_bytes_peak))
        )
        self.onboard_throttled += max(0, int(stats.onboard_throttled))
        self.onboard_oom_or_bypass += max(0, int(stats.onboard_oom_or_bypass))
        self.active_onboard = self.active_onboard or bool(stats.active_onboard)
        free_frac = float(stats.min_group_free_fraction)
        if not self.has_samples:
            self.min_group_free_fraction = free_frac
            self.has_samples = True
        else:
            self.min_group_free_fraction = min(self.min_group_free_fraction, free_frac)

    def reset(self) -> None:
        self.elapsed_s = 0.0
        self.required_write_bytes = 0
        self.background_write_bytes = 0
        self.write_bytes = 0
        self.busy_time_ns = 0
        self.reserve_deferred_pages = 0
        self.pending_write_bytes_peak = 0
        self.onboard_throttled = 0
        self.onboard_oom_or_bypass = 0
        self.active_onboard = False
        self.min_group_free_fraction = 0.0
        self.has_samples = False


class AdaptiveDiskReserveController:
    """Dual-loop AIMD controller for disk host-reserve and onboard headroom sharing.

    The fast loop (>= ``fast_interval_s``) adjusts ``onboard_share`` using
    additive-increase / multiplicative-decrease to balance context onboarding
    throughput against host eviction headroom.

    The slow loop (>= ``slow_interval_s``) adjusts ``max_pending_write_bytes``
    and ``reserve_fraction`` while enforcing an anti-avalanche guard: whenever
    host-reserve writes are deferred behind queued NVMe writes, the controller
    expands ``max_pending_write_bytes`` up to its cap and never raises
    ``reserve_fraction``.
    """

    def __init__(
        self,
        host_quota_bytes: int,
        initial_reserve_fraction: float,
        initial_onboard_share: float,
        initial_max_pending_write_bytes: int,
        lock_reserve: bool = False,
        lock_onboard_share: bool = False,
        allow_slow_loop: bool = True,
        fast_interval_s: float = 1.0,
        slow_interval_s: float = 4.0,
    ) -> None:
        if host_quota_bytes < 0:
            raise ValueError(f"host_quota_bytes must be >= 0, got {host_quota_bytes}")
        if not math.isfinite(initial_reserve_fraction) or initial_reserve_fraction < 0.0:
            raise ValueError(
                f"initial_reserve_fraction must be finite and >= 0, got {initial_reserve_fraction}"
            )
        if not math.isfinite(initial_onboard_share) or initial_onboard_share < 0.0:
            raise ValueError(
                f"initial_onboard_share must be finite and >= 0, got {initial_onboard_share}"
            )
        if initial_max_pending_write_bytes < 0:
            raise ValueError(
                "initial_max_pending_write_bytes must be >= 0, "
                f"got {initial_max_pending_write_bytes}"
            )
        if not math.isfinite(fast_interval_s) or fast_interval_s <= 0.0:
            raise ValueError(f"fast_interval_s must be finite and > 0, got {fast_interval_s}")
        if not math.isfinite(slow_interval_s) or slow_interval_s <= 0.0:
            raise ValueError(f"slow_interval_s must be finite and > 0, got {slow_interval_s}")

        self._host_quota_bytes = int(host_quota_bytes)
        self._lock_reserve = bool(lock_reserve)
        self._lock_onboard_share = bool(lock_onboard_share)
        self._allow_slow_loop = bool(allow_slow_loop)
        self._fast_interval_s = float(fast_interval_s)
        self._slow_interval_s = float(slow_interval_s)

        self._reserve_fraction = float(initial_reserve_fraction)
        self._onboard_share = (
            float(initial_onboard_share)
            if self._lock_onboard_share
            else _clamp(float(initial_onboard_share), MIN_ONBOARD_SHARE, MAX_ONBOARD_SHARE)
        )
        self._max_pending_write_bytes = int(initial_max_pending_write_bytes)

        self._bw_write_ema: float = 0.0
        self._clean_fast_windows: int = 0
        self._shortfall_slow_windows: int = 0
        self._abundant_slow_windows: int = 0

        self._fast_acc = _WindowAccumulator()
        self._slow_acc = _WindowAccumulator()

    @property
    def host_quota_bytes(self) -> int:
        return self._host_quota_bytes

    @property
    def reserve_fraction(self) -> float:
        return self._reserve_fraction

    @property
    def onboard_share(self) -> float:
        return self._onboard_share

    @property
    def max_pending_write_bytes(self) -> int:
        return self._max_pending_write_bytes

    @property
    def evict_floor_fraction(self) -> float:
        return max(
            MIN_EVICT_FLOOR_FRACTION,
            self._reserve_fraction * (1.0 - self._onboard_share),
        )

    @property
    def bw_write_ema(self) -> float:
        return self._bw_write_ema

    @property
    def lock_reserve(self) -> bool:
        return self._lock_reserve

    @property
    def lock_onboard_share(self) -> bool:
        return self._lock_onboard_share

    @property
    def allow_slow_loop(self) -> bool:
        return self._allow_slow_loop

    @property
    def fast_interval_s(self) -> float:
        return self._fast_interval_s

    @property
    def slow_interval_s(self) -> float:
        return self._slow_interval_s

    @property
    def clean_fast_windows(self) -> int:
        return self._clean_fast_windows

    @property
    def shortfall_slow_windows(self) -> int:
        return self._shortfall_slow_windows

    @property
    def abundant_slow_windows(self) -> int:
        return self._abundant_slow_windows

    def _update_write_bw_ema(self, write_bytes: int, busy_time_ns: int) -> None:
        if write_bytes <= 0 or busy_time_ns <= 0:
            return
        sample_bw = float(write_bytes) / (float(busy_time_ns) * 1e-9)
        if self._bw_write_ema <= 0.0:
            self._bw_write_ema = sample_bw
        else:
            self._bw_write_ema = (1.0 - BW_EMA_BETA) * self._bw_write_ema + BW_EMA_BETA * sample_bw

    def _step_fast_loop(self, win: _WindowAccumulator) -> str:
        if self._lock_onboard_share:
            return "fast_locked"

        total_writes = win.required_write_bytes + win.background_write_bytes
        req_ratio = win.required_write_bytes / max(1, total_writes)

        md_reason: str | None = None
        if (
            win.required_write_bytes > 0
            and req_ratio >= REQ_WRITE_RATIO_THRESHOLD
            and win.active_onboard
        ):
            md_reason = "fast_md_req_writes"
        elif win.onboard_oom_or_bypass > 0:
            md_reason = "fast_md_oom_or_bypass"
        elif (
            win.reserve_deferred_pages > 0
            and win.pending_write_bytes_peak
            >= PENDING_SATURATION_RATIO * self._max_pending_write_bytes
        ):
            md_reason = "fast_md_write_saturation"

        if md_reason is not None:
            self._clean_fast_windows = 0
            self._onboard_share = max(MIN_ONBOARD_SHARE, self._onboard_share * FAST_MD_FACTOR)
            return md_reason

        if (
            win.required_write_bytes == 0
            and win.reserve_deferred_pages == 0
            and win.onboard_oom_or_bypass == 0
            and win.onboard_throttled > 0
        ):
            self._clean_fast_windows += 1
            if self._clean_fast_windows >= FAST_AI_CLEAN_WINDOWS:
                self._clean_fast_windows = 0
                self._onboard_share = min(
                    MAX_ONBOARD_SHARE, round(self._onboard_share + FAST_AI_STEP, 10)
                )
                return "fast_ai"
            return "fast_ai_warmup"

        self._clean_fast_windows = 0
        return "fast_deadband"

    def _step_slow_loop(self, win: _WindowAccumulator) -> tuple[bool, bool, str]:
        if not self._allow_slow_loop or self._lock_reserve:
            return False, False, "slow_locked"

        reserve_bytes = int(self._host_quota_bytes * self._reserve_fraction)
        half_reserve_bytes = int(0.5 * reserve_bytes)

        # Cases 1 & 2: deferred reserve writes indicate pending-write cap or NVMe write saturation.
        # Expand max_pending_write_bytes up to cap when allowed, and never raise reserve_fraction.
        if win.reserve_deferred_pages > 0:
            self._shortfall_slow_windows = 0
            self._abundant_slow_windows = 0
            if (
                self._max_pending_write_bytes < half_reserve_bytes
                and self._max_pending_write_bytes < MAX_MAX_PENDING_WRITE_BYTES
            ):
                upper_cap = min(MAX_MAX_PENDING_WRITE_BYTES, half_reserve_bytes)
                lower_cap = min(MIN_MAX_PENDING_WRITE_BYTES, upper_cap)
                raw_target = max(float(MIN_MAX_PENDING_WRITE_BYTES), 2.0 * self._bw_write_ema)
                candidate = int(_clamp(raw_target, float(lower_cap), float(upper_cap)))
                if candidate > self._max_pending_write_bytes:
                    self._max_pending_write_bytes = candidate
                    return False, True, "slow_raise_max_pending"
                return False, False, "slow_pending_cap_hold"
            return False, False, "slow_write_saturated_hold"

        total_writes = win.required_write_bytes + win.background_write_bytes
        req_ratio = win.required_write_bytes / max(1, total_writes)

        # Case 3: pure reserve shortfall without deferred writes.
        if req_ratio >= REQ_WRITE_RATIO_THRESHOLD:
            self._abundant_slow_windows = 0
            self._shortfall_slow_windows += 1
            if self._shortfall_slow_windows >= SLOW_GROW_WINDOWS:
                self._shortfall_slow_windows = 0
                candidate = min(
                    MAX_RESERVE_FRACTION,
                    round(self._reserve_fraction + SLOW_GROW_STEP, 10),
                )
                if candidate > self._reserve_fraction:
                    self._reserve_fraction = candidate
                    return True, False, "slow_grow_reserve"
                return False, False, "slow_grow_reserve_capped"
            return False, False, "slow_grow_reserve_warmup"

        # Case 4: sustained excess free headroom with no required writes or onboarding pressure.
        if (
            win.required_write_bytes == 0
            and win.onboard_oom_or_bypass == 0
            and win.min_group_free_fraction > SLOW_DECAY_FREE_RATIO * self._reserve_fraction
        ):
            self._shortfall_slow_windows = 0
            self._abundant_slow_windows += 1
            if self._abundant_slow_windows >= SLOW_DECAY_WINDOWS:
                self._abundant_slow_windows = 0
                candidate = max(
                    MIN_RESERVE_FRACTION,
                    round(self._reserve_fraction - SLOW_DECAY_STEP, 10),
                )
                if candidate < self._reserve_fraction:
                    self._reserve_fraction = candidate
                    return True, False, "slow_decay_reserve"
                return False, False, "slow_decay_reserve_floored"
            return False, False, "slow_decay_reserve_warmup"

        self._shortfall_slow_windows = 0
        self._abundant_slow_windows = 0
        return False, False, "slow_hold"

    def update(self, stats: DiskCalibWindowStats) -> DiskCalibDecision:
        """Ingest one window sample and advance the fast and/or slow AIMD loops."""
        self._update_write_bw_ema(stats.write_bytes, stats.busy_time_ns)
        self._fast_acc.add(stats)
        self._slow_acc.add(stats)

        reasons: list[str] = []
        reserve_changed = False
        max_pending_changed = False

        fast_due = self._fast_acc.elapsed_s + _INTERVAL_EPS_S >= self._fast_interval_s
        if fast_due:
            if not self._lock_onboard_share:
                reasons.append(self._step_fast_loop(self._fast_acc))
            self._fast_acc.reset()

        slow_due = self._slow_acc.elapsed_s + _INTERVAL_EPS_S >= self._slow_interval_s
        if slow_due:
            if self._allow_slow_loop and not self._lock_reserve:
                reserve_changed, max_pending_changed, slow_reason = self._step_slow_loop(
                    self._slow_acc
                )
                reasons.append(slow_reason)
            self._slow_acc.reset()

        if reasons:
            reason = ",".join(reasons)
        elif fast_due or slow_due:
            reason = "locked"
        else:
            reason = "accumulating"
        return DiskCalibDecision(
            onboard_share=self._onboard_share,
            evict_floor_fraction=self.evict_floor_fraction,
            reserve_fraction=self._reserve_fraction,
            max_pending_write_bytes=self._max_pending_write_bytes,
            reserve_changed=reserve_changed,
            max_pending_changed=max_pending_changed,
            reason=reason,
        )
