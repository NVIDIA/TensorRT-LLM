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
"""Online slow-loop controller for KVCacheManagerV2 disk host-reserve calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass

MIN_EVICT_FLOOR_FRACTION: float = 0.04
REQ_WRITE_RATIO_THRESHOLD: float = 0.05

MIN_RESERVE_FRACTION: float = 0.05
MAX_RESERVE_FRACTION: float = 0.25
SLOW_GROW_STEP: float = 0.02
SLOW_GROW_WINDOWS: int = 2
SLOW_DECAY_STEP: float = 0.01
SLOW_DECAY_WINDOWS: int = 8
SLOW_DECAY_FREE_RATIO: float = 0.55

_INTERVAL_EPS_S: float = 1e-9


@dataclass(slots=True)
class DiskCalibWindowStats:
    """Disk I/O and host-headroom telemetry over one observation window."""

    elapsed_s: float = 0.0
    required_write_bytes: int = 0
    background_write_bytes: int = 0
    reserve_deferred_pages: int = 0
    min_group_free_fraction: float = 0.0


@dataclass(slots=True)
class DiskCalibDecision:
    """Control outputs produced by one step of AdaptiveDiskReserveController."""

    onboard_share: float
    evict_floor_fraction: float
    reserve_fraction: float
    reserve_changed: bool
    reason: str


@dataclass(slots=True)
class _WindowAccumulator:
    """Internal accumulator aggregating sub-interval DiskCalibWindowStats samples."""

    elapsed_s: float = 0.0
    required_write_bytes: int = 0
    background_write_bytes: int = 0
    reserve_deferred_pages: int = 0
    min_group_free_fraction: float = 0.0
    has_samples: bool = False

    def add(self, stats: DiskCalibWindowStats) -> None:
        self.elapsed_s += max(0.0, float(stats.elapsed_s))
        self.required_write_bytes += max(0, int(stats.required_write_bytes))
        self.background_write_bytes += max(0, int(stats.background_write_bytes))
        self.reserve_deferred_pages = max(
            self.reserve_deferred_pages, max(0, int(stats.reserve_deferred_pages))
        )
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
        self.reserve_deferred_pages = 0
        self.min_group_free_fraction = 0.0
        self.has_samples = False


class AdaptiveDiskReserveController:
    """Online slow-loop controller for disk host-reserve calibration.

    The manager drains disk I/O telemetry at ``fast_interval_s`` and feeds
    samples into this controller. On each slow window (>= ``slow_interval_s``),
    the controller updates ``reserve_fraction`` and keeps Layer-1's static
    ``onboard_share``. It derives ``evict_floor_fraction`` from both values.

    When disk writes defer reserve pages, the anti-avalanche guard holds
    ``reserve_fraction`` unchanged and resets the shortfall streak.
    """

    def __init__(
        self,
        host_quota_bytes: int,
        initial_reserve_fraction: float,
        initial_onboard_share: float,
        lock_reserve: bool = False,
        allow_slow_loop: bool = True,
        fast_interval_s: float = 1.0,
        slow_interval_s: float = 4.0,
    ) -> None:
        """Initialize the disk host-reserve controller.

        Args:
            host_quota_bytes: Total host cache quota in bytes (must be >= 0).
            initial_reserve_fraction: Starting host reserve fraction (finite, >= 0.0).
            initial_onboard_share: Static Layer-1 onboard share in [0.0, 1.0].
            lock_reserve: If True, keep ``reserve_fraction`` fixed.
            allow_slow_loop: If False, disable slow-loop reserve updates.
            fast_interval_s: Telemetry drain cadence in seconds (finite, > 0.0).
            slow_interval_s: Slow-loop decision window in seconds (finite, > 0.0).
        """
        if host_quota_bytes < 0:
            raise ValueError(f"host_quota_bytes must be >= 0, got {host_quota_bytes}")
        if not math.isfinite(initial_reserve_fraction) or initial_reserve_fraction < 0.0:
            raise ValueError(
                f"initial_reserve_fraction must be finite and >= 0, got {initial_reserve_fraction}"
            )
        if not math.isfinite(initial_onboard_share) or not (0.0 <= initial_onboard_share <= 1.0):
            raise ValueError(
                f"initial_onboard_share must be finite and in [0, 1], got {initial_onboard_share}"
            )
        if not math.isfinite(fast_interval_s) or fast_interval_s <= 0.0:
            raise ValueError(f"fast_interval_s must be finite and > 0, got {fast_interval_s}")
        if not math.isfinite(slow_interval_s) or slow_interval_s <= 0.0:
            raise ValueError(f"slow_interval_s must be finite and > 0, got {slow_interval_s}")

        self._host_quota_bytes = int(host_quota_bytes)
        self._lock_reserve = bool(lock_reserve)
        self._allow_slow_loop = bool(allow_slow_loop)
        self._fast_interval_s = float(fast_interval_s)
        self._slow_interval_s = float(slow_interval_s)

        self._reserve_fraction = float(initial_reserve_fraction)
        self._onboard_share = float(initial_onboard_share)

        self._shortfall_slow_windows: int = 0
        self._abundant_slow_windows: int = 0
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
    def evict_floor_fraction(self) -> float:
        return max(
            MIN_EVICT_FLOOR_FRACTION,
            self._reserve_fraction * (1.0 - self._onboard_share),
        )

    @property
    def lock_reserve(self) -> bool:
        return self._lock_reserve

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
    def shortfall_slow_windows(self) -> int:
        return self._shortfall_slow_windows

    @property
    def abundant_slow_windows(self) -> int:
        return self._abundant_slow_windows

    def _step_slow_loop(self, win: _WindowAccumulator) -> tuple[bool, str]:
        if not self._allow_slow_loop or self._lock_reserve:
            return False, "slow_locked"

        # Deferred reserve writes indicate disk write backpressure; never raise reserve_fraction.
        if win.reserve_deferred_pages > 0:
            self._shortfall_slow_windows = 0
            self._abundant_slow_windows = 0
            return False, "slow_write_saturated_hold"

        total_writes = win.required_write_bytes + win.background_write_bytes
        req_ratio = win.required_write_bytes / max(1, total_writes)

        # Pure reserve shortfall without deferred writes.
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
                    return True, "slow_grow_reserve"
                return False, "slow_grow_reserve_capped"
            return False, "slow_grow_reserve_warmup"

        # Sustained excess free headroom with no required writes.
        if (
            win.required_write_bytes == 0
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
                    return True, "slow_decay_reserve"
                return False, "slow_decay_reserve_floored"
            return False, "slow_decay_reserve_warmup"

        self._shortfall_slow_windows = 0
        self._abundant_slow_windows = 0
        return False, "slow_hold"

    def update(self, stats: DiskCalibWindowStats) -> DiskCalibDecision:
        """Ingest one window sample and advance the slow reserve-calibration loop."""
        self._slow_acc.add(stats)

        reserve_changed = False
        slow_due = self._slow_acc.elapsed_s + _INTERVAL_EPS_S >= self._slow_interval_s
        if slow_due:
            if self._allow_slow_loop and not self._lock_reserve:
                reserve_changed, reason = self._step_slow_loop(self._slow_acc)
            else:
                reason = "locked"
            self._slow_acc.reset()
        else:
            reason = "accumulating"

        return DiskCalibDecision(
            onboard_share=self._onboard_share,
            evict_floor_fraction=self.evict_floor_fraction,
            reserve_fraction=self._reserve_fraction,
            reserve_changed=reserve_changed,
            reason=reason,
        )
