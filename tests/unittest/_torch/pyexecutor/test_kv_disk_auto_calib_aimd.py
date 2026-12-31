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
"""CPU-only unit tests for the dual-loop AIMD disk-reserve controller."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.disk_reserve_aimd import (
        AdaptiveDiskReserveController,
        DiskCalibDecision,
        DiskCalibWindowStats,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache_stats import (
        DiskCalibIterationStats,
        KVCacheV2IterationStatsReport,
        append_kv_cache_iteration_stats,
        serialize_disk_calib_iteration_stats,
    )
else:
    _REPO_ROOT = Path(__file__).resolve().parents[4]

    def _load_standalone_module(module_name: str, rel_path: str):
        spec = importlib.util.spec_from_file_location(module_name, _REPO_ROOT / rel_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module

    try:
        from tensorrt_llm._torch.pyexecutor.kv_cache.disk_reserve_aimd import (
            AdaptiveDiskReserveController,
            DiskCalibDecision,
            DiskCalibWindowStats,
        )
    except (ImportError, RuntimeError):
        _aimd_mod = _load_standalone_module(
            "_standalone_disk_reserve_aimd",
            "tensorrt_llm/_torch/pyexecutor/kv_cache/disk_reserve_aimd.py",
        )
        AdaptiveDiskReserveController = _aimd_mod.AdaptiveDiskReserveController
        DiskCalibDecision = _aimd_mod.DiskCalibDecision
        DiskCalibWindowStats = _aimd_mod.DiskCalibWindowStats

    try:
        from tensorrt_llm._torch.pyexecutor.kv_cache_stats import (
            DiskCalibIterationStats,
            KVCacheV2IterationStatsReport,
            append_kv_cache_iteration_stats,
            serialize_disk_calib_iteration_stats,
        )
    except (ImportError, RuntimeError):
        _stats_mod = _load_standalone_module(
            "_standalone_kv_cache_stats",
            "tensorrt_llm/_torch/pyexecutor/kv_cache_stats.py",
        )
        DiskCalibIterationStats = _stats_mod.DiskCalibIterationStats
        KVCacheV2IterationStatsReport = _stats_mod.KVCacheV2IterationStatsReport
        append_kv_cache_iteration_stats = _stats_mod.append_kv_cache_iteration_stats
        serialize_disk_calib_iteration_stats = _stats_mod.serialize_disk_calib_iteration_stats

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30


def _make_controller(
    *,
    host_quota_bytes: int = 512 * GIB,
    initial_reserve_fraction: float = 0.10,
    initial_onboard_share: float = 0.50,
    initial_max_pending_write_bytes: int = 8 * GIB,
    lock_reserve: bool = False,
    lock_onboard_share: bool = False,
    allow_slow_loop: bool = True,
    fast_interval_s: float = 1.0,
    slow_interval_s: float = 4.0,
) -> AdaptiveDiskReserveController:
    return AdaptiveDiskReserveController(
        host_quota_bytes=host_quota_bytes,
        initial_reserve_fraction=initial_reserve_fraction,
        initial_onboard_share=initial_onboard_share,
        initial_max_pending_write_bytes=initial_max_pending_write_bytes,
        lock_reserve=lock_reserve,
        lock_onboard_share=lock_onboard_share,
        allow_slow_loop=allow_slow_loop,
        fast_interval_s=fast_interval_s,
        slow_interval_s=slow_interval_s,
    )


class TestFastLoopAimd:
    """Fast-loop AIMD updates on onboard_share and evict_floor_fraction."""

    def test_md_on_required_write_spike_requires_active_onboard(self):
        ctrl = _make_controller(initial_onboard_share=0.50, allow_slow_loop=False)

        # High required write ratio without active_onboard stays in deadband.
        dec_inactive = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=1.0,
                required_write_bytes=10 * GIB,
                background_write_bytes=90 * GIB,
                active_onboard=False,
            )
        )
        assert dec_inactive.onboard_share == pytest.approx(0.50)
        assert dec_inactive.reason == "fast_deadband"

        # With active_onboard=True and req_ratio >= 0.05, onboard_share drops by 0.70x.
        dec_md = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=1.0,
                required_write_bytes=5 * GIB,
                background_write_bytes=95 * GIB,
                active_onboard=True,
            )
        )
        assert dec_md.onboard_share == pytest.approx(0.35)
        assert dec_md.evict_floor_fraction == pytest.approx(max(0.04, 0.10 * (1.0 - 0.35)))
        assert dec_md.reason == "fast_md_req_writes"
        assert ctrl.clean_fast_windows == 0

    def test_md_on_onboard_oom_or_bypass_and_floor_clamp(self):
        ctrl = _make_controller(initial_onboard_share=0.30, allow_slow_loop=False)

        # First OOM/bypass: 0.30 * 0.70 = 0.21
        dec1 = ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, onboard_oom_or_bypass=1))
        assert dec1.onboard_share == pytest.approx(0.21)
        assert dec1.reason == "fast_md_oom_or_bypass"

        # Second OOM/bypass: 0.21 * 0.70 = 0.147 -> clamped to floor 0.15
        dec2 = ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, onboard_oom_or_bypass=2))
        assert dec2.onboard_share == pytest.approx(0.15)
        assert dec2.reason == "fast_md_oom_or_bypass"

        # Further MD stays floored at 0.15.
        dec3 = ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, onboard_oom_or_bypass=1))
        assert dec3.onboard_share == pytest.approx(0.15)

    def test_md_on_nvme_write_saturation(self):
        ctrl = _make_controller(
            initial_onboard_share=0.60,
            initial_max_pending_write_bytes=8 * GIB,
            allow_slow_loop=False,
        )

        # Deferred shortfall below 85% pending peak does not trigger write-saturation MD.
        dec_below = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=1.0,
                reserve_deferred_pages=10,
                pending_write_bytes_peak=int(0.84 * 8 * GIB),
            )
        )
        assert dec_below.onboard_share == pytest.approx(0.60)
        assert dec_below.reason == "fast_deadband"

        # Deferred shortfall at >= 85% pending peak throttles onboard_share by 0.70x.
        dec_sat = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=1.0,
                reserve_deferred_pages=4,
                pending_write_bytes_peak=math.ceil(0.85 * 8 * GIB),
            )
        )
        assert dec_sat.onboard_share == pytest.approx(0.42)
        assert dec_sat.reason == "fast_md_write_saturation"

    def test_ai_after_two_clean_throttled_windows_and_ceiling_clamp(self):
        ctrl = _make_controller(initial_onboard_share=0.74, allow_slow_loop=False)

        # Window 1 clean & throttled: warms up clean_fast_windows to 1, no change yet.
        dec1 = ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, onboard_throttled=3))
        assert dec1.onboard_share == pytest.approx(0.74)
        assert ctrl.clean_fast_windows == 1
        assert dec1.reason == "fast_ai_warmup"

        # Window 2 clean & throttled: +0.04 -> 0.78, resets clean_fast_windows to 0.
        dec2 = ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, onboard_throttled=1))
        assert dec2.onboard_share == pytest.approx(0.78)
        assert ctrl.clean_fast_windows == 0
        assert dec2.reason == "fast_ai"

        # Two more clean throttled windows clamp at ceiling 0.80.
        ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, onboard_throttled=2))
        dec4 = ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, onboard_throttled=2))
        assert dec4.onboard_share == pytest.approx(0.80)

        # Additional clean throttled windows stay clamped at 0.80.
        ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, onboard_throttled=2))
        dec6 = ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, onboard_throttled=2))
        assert dec6.onboard_share == pytest.approx(0.80)

    def test_no_drift_when_idle_and_deadband_resets_clean_streak(self):
        ctrl = _make_controller(initial_onboard_share=0.50, allow_slow_loop=False)

        # Idle windows (onboard_throttled == 0) never drift onboard_share.
        for _ in range(10):
            dec = ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, onboard_throttled=0))
            assert dec.onboard_share == pytest.approx(0.50)
            assert ctrl.clean_fast_windows == 0

        # One clean throttled window followed by a deadband window (0 < req_ratio < 0.05) resets streak.
        ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, onboard_throttled=2))
        assert ctrl.clean_fast_windows == 1

        dec_deadband = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=1.0,
                required_write_bytes=4 * GIB,
                background_write_bytes=96 * GIB,
                active_onboard=True,
                onboard_throttled=2,
            )
        )
        assert dec_deadband.onboard_share == pytest.approx(0.50)
        assert ctrl.clean_fast_windows == 0
        assert dec_deadband.reason == "fast_deadband"

        # Next single clean throttled window only reaches streak=1, so still 0.50.
        dec_after = ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, onboard_throttled=1))
        assert dec_after.onboard_share == pytest.approx(0.50)
        assert ctrl.clean_fast_windows == 1

    def test_evict_floor_fraction_minimum_clamp(self):
        ctrl = _make_controller(
            initial_reserve_fraction=0.10,
            initial_onboard_share=0.80,
            allow_slow_loop=False,
        )
        # 0.10 * (1.0 - 0.80) = 0.02 < 0.04 -> floored at 0.04.
        assert ctrl.evict_floor_fraction == pytest.approx(0.04)

        ctrl_high = _make_controller(
            initial_reserve_fraction=0.20,
            initial_onboard_share=0.50,
            allow_slow_loop=False,
        )
        # 0.20 * (1.0 - 0.50) = 0.10 >= 0.04.
        assert ctrl_high.evict_floor_fraction == pytest.approx(0.10)


class TestSlowLoopAimd:
    """Slow-loop pending-write expansion, anti-avalanche guard, reserve growth, and decay."""

    def test_anti_avalanche_expands_max_pending_first_and_never_raises_reserve(self):
        # host_quota = 512 GiB, reserve = 0.10 -> reserve_bytes = 51.2 GiB, 0.5 * reserve_bytes = 25.6 GiB.
        ctrl = _make_controller(
            host_quota_bytes=512 * GIB,
            initial_reserve_fraction=0.10,
            initial_max_pending_write_bytes=8 * GIB,
            lock_onboard_share=True,
        )

        # Window 1: required_write_bytes > 0 AND reserve_deferred_pages > 0, with write BW = 8 GiB/s.
        # Case 1 raises max_pending_write_bytes to 2.0 * 8 GiB/s = 16 GiB, reserve_fraction untouched.
        dec1 = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=4.0,
                required_write_bytes=8 * GIB,
                background_write_bytes=2 * GIB,
                write_bytes=8 * GIB,
                busy_time_ns=1_000_000_000,
                reserve_deferred_pages=25,
            )
        )
        assert dec1.max_pending_changed is True
        assert dec1.max_pending_write_bytes == 16 * GIB
        assert dec1.reserve_changed is False
        assert dec1.reserve_fraction == pytest.approx(0.10)
        assert "slow_raise_max_pending" in dec1.reason

        # Window 2: higher write BW (30 GiB/s) pushes EMA high enough to clamp at int(0.5 * reserve_bytes) = 25.6 GiB.
        # Repeat a few windows so EMA exceeds 12.8 GiB/s -> 2 * EMA > 25.6 GiB -> clamped at 0.5 * reserve_bytes.
        expected_cap = int(0.5 * int(512 * GIB * 0.10))
        dec_cap: DiskCalibDecision | None = None
        for _ in range(4):
            dec_cap = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=4.0,
                    required_write_bytes=12 * GIB,
                    background_write_bytes=0,
                    write_bytes=30 * GIB,
                    busy_time_ns=1_000_000_000,
                    reserve_deferred_pages=50,
                )
            )
            assert dec_cap.reserve_changed is False
            assert dec_cap.reserve_fraction == pytest.approx(0.10)
        assert dec_cap is not None
        assert dec_cap.max_pending_write_bytes == expected_cap

        # Case 2 (saturated at cap): sustained required_write_bytes > 0 AND reserve_deferred_pages > 0
        # must NEVER raise reserve_fraction (anti-avalanche guard).
        for _ in range(6):
            dec_sat = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=4.0,
                    required_write_bytes=20 * GIB,
                    background_write_bytes=0,
                    write_bytes=30 * GIB,
                    busy_time_ns=1_000_000_000,
                    reserve_deferred_pages=100,
                )
            )
            assert dec_sat.reserve_changed is False
            assert dec_sat.max_pending_changed is False
            assert dec_sat.reserve_fraction == pytest.approx(0.10)
            assert dec_sat.max_pending_write_bytes == expected_cap
            assert "slow_write_saturated_hold" in dec_sat.reason

    def test_max_pending_write_bytes_capped_at_32_gib_and_never_shrinks(self):
        # Huge host quota (2 TiB -> 0.5 * reserve_bytes = 102.4 GiB > 32 GiB cap).
        ctrl = _make_controller(
            host_quota_bytes=2048 * GIB,
            initial_reserve_fraction=0.10,
            initial_max_pending_write_bytes=12 * GIB,
            lock_onboard_share=True,
        )

        # Low write BW (2 GiB/s -> 2 * EMA = 4 GiB < current 12 GiB): must NOT shrink max_pending.
        dec_low = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=4.0,
                write_bytes=2 * GIB,
                busy_time_ns=1_000_000_000,
                reserve_deferred_pages=10,
            )
        )
        assert dec_low.max_pending_changed is False
        assert dec_low.max_pending_write_bytes == 12 * GIB
        assert dec_low.reserve_changed is False

        # Very high write BW (40 GiB/s) clamps max_pending_write_bytes at 32 GiB.
        for _ in range(8):
            dec = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=4.0,
                    write_bytes=40 * GIB,
                    busy_time_ns=1_000_000_000,
                    reserve_deferred_pages=10,
                )
            )
        assert dec.max_pending_write_bytes == 32 * GIB
        assert dec.reserve_fraction == pytest.approx(0.10)

    def test_slow_reserve_growth_after_two_pure_shortfall_windows_capped_at_0_25(self):
        ctrl = _make_controller(
            initial_reserve_fraction=0.22,
            lock_onboard_share=True,
        )

        # Window 1 pure shortfall (deferred == 0, req_ratio >= 0.05): streak = 1, no change.
        dec1 = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=4.0,
                required_write_bytes=10 * GIB,
                background_write_bytes=90 * GIB,
                reserve_deferred_pages=0,
            )
        )
        assert dec1.reserve_changed is False
        assert dec1.reserve_fraction == pytest.approx(0.22)
        assert ctrl.shortfall_slow_windows == 1

        # Window 2 pure shortfall: grows +0.02 -> 0.24.
        dec2 = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=4.0,
                required_write_bytes=5 * GIB,
                background_write_bytes=95 * GIB,
                reserve_deferred_pages=0,
            )
        )
        assert dec2.reserve_changed is True
        assert dec2.reserve_fraction == pytest.approx(0.24)
        assert ctrl.shortfall_slow_windows == 0

        # Two more pure shortfall windows clamp at 0.25.
        ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=4.0, required_write_bytes=5 * GIB, reserve_deferred_pages=0
            )
        )
        dec4 = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=4.0, required_write_bytes=5 * GIB, reserve_deferred_pages=0
            )
        )
        assert dec4.reserve_changed is True
        assert dec4.reserve_fraction == pytest.approx(0.25)

        # Already capped at 0.25: reserve_changed must be False.
        ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=4.0, required_write_bytes=5 * GIB, reserve_deferred_pages=0
            )
        )
        dec6 = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=4.0, required_write_bytes=5 * GIB, reserve_deferred_pages=0
            )
        )
        assert dec6.reserve_changed is False
        assert dec6.reserve_fraction == pytest.approx(0.25)

    def test_slow_reserve_decay_after_eight_abundant_windows_floored_at_0_05(self):
        ctrl = _make_controller(
            initial_reserve_fraction=0.06,
            lock_onboard_share=True,
        )

        # 7 consecutive abundant windows (min_group_free_fraction > 0.55 * 0.06 = 0.033): no decay yet.
        for i in range(7):
            dec = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=4.0,
                    required_write_bytes=0,
                    onboard_oom_or_bypass=0,
                    reserve_deferred_pages=0,
                    min_group_free_fraction=0.04,
                )
            )
            assert dec.reserve_changed is False
            assert dec.reserve_fraction == pytest.approx(0.06)
            assert ctrl.abundant_slow_windows == i + 1

        # 8th consecutive abundant window decays -0.01 -> 0.05.
        dec8 = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=4.0,
                required_write_bytes=0,
                onboard_oom_or_bypass=0,
                reserve_deferred_pages=0,
                min_group_free_fraction=0.04,
            )
        )
        assert dec8.reserve_changed is True
        assert dec8.reserve_fraction == pytest.approx(0.05)
        assert ctrl.abundant_slow_windows == 0

        # 8 more abundant windows stay floored at 0.05 with reserve_changed == False.
        for _ in range(8):
            dec = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=4.0,
                    required_write_bytes=0,
                    onboard_oom_or_bypass=0,
                    reserve_deferred_pages=0,
                    min_group_free_fraction=0.20,
                )
            )
            assert dec.reserve_changed is False
            assert dec.reserve_fraction == pytest.approx(0.05)

    def test_abundant_streak_resets_on_oom_or_low_headroom(self):
        ctrl = _make_controller(initial_reserve_fraction=0.10, lock_onboard_share=True)

        # Build 6 abundant windows.
        for _ in range(6):
            ctrl.update(DiskCalibWindowStats(elapsed_s=4.0, min_group_free_fraction=0.08))
        assert ctrl.abundant_slow_windows == 6

        # onboard_oom_or_bypass > 0 breaks the streak.
        ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=4.0,
                onboard_oom_or_bypass=1,
                min_group_free_fraction=0.08,
            )
        )
        assert ctrl.abundant_slow_windows == 0

        # Build 5 abundant windows, then drop min_group_free_fraction to <= 0.55 * 0.10 = 0.055.
        for _ in range(5):
            ctrl.update(DiskCalibWindowStats(elapsed_s=4.0, min_group_free_fraction=0.08))
        assert ctrl.abundant_slow_windows == 5

        ctrl.update(DiskCalibWindowStats(elapsed_s=4.0, min_group_free_fraction=0.055))
        assert ctrl.abundant_slow_windows == 0
        assert ctrl.reserve_fraction == pytest.approx(0.10)


class TestLocksAccumulationAndEma:
    """Lock flags, sub-interval accumulation, EMA bandwidth, and input validation."""

    def test_lock_reserve_prevents_slow_loop_mutations(self):
        ctrl = _make_controller(
            host_quota_bytes=512 * GIB,
            initial_reserve_fraction=0.12,
            initial_onboard_share=0.50,
            initial_max_pending_write_bytes=8 * GIB,
            lock_reserve=True,
            lock_onboard_share=False,
        )

        # Trigger both deferred writes (Case 1) and pure shortfall (Case 3) and fast MD.
        for _ in range(4):
            dec = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=4.0,
                    required_write_bytes=10 * GIB,
                    write_bytes=20 * GIB,
                    busy_time_ns=1_000_000_000,
                    reserve_deferred_pages=10,
                    active_onboard=True,
                )
            )
            assert dec.reserve_changed is False
            assert dec.max_pending_changed is False
            assert dec.reserve_fraction == pytest.approx(0.12)
            assert dec.max_pending_write_bytes == 8 * GIB

        # Fast loop still runs because lock_onboard_share=False.
        assert ctrl.onboard_share < 0.50

        for _ in range(4):
            dec = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=4.0,
                    required_write_bytes=10 * GIB,
                    reserve_deferred_pages=0,
                )
            )
            assert dec.reserve_changed is False
            assert dec.reserve_fraction == pytest.approx(0.12)

    def test_lock_onboard_share_prevents_fast_loop_mutations(self):
        ctrl = _make_controller(
            initial_reserve_fraction=0.10,
            initial_onboard_share=0.65,
            lock_reserve=False,
            lock_onboard_share=True,
        )

        for _ in range(4):
            dec = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=1.0,
                    required_write_bytes=10 * GIB,
                    onboard_oom_or_bypass=2,
                    active_onboard=True,
                )
            )
            assert dec.onboard_share == pytest.approx(0.65)

        for _ in range(4):
            dec = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=1.0,
                    onboard_throttled=5,
                )
            )
            assert dec.onboard_share == pytest.approx(0.65)

    def test_allow_slow_loop_false_prevents_reserve_and_pending_mutations(self):
        ctrl = _make_controller(
            host_quota_bytes=512 * GIB,
            initial_reserve_fraction=0.10,
            initial_onboard_share=0.50,
            initial_max_pending_write_bytes=8 * GIB,
            allow_slow_loop=False,
        )
        enabled_ctrl = _make_controller(
            host_quota_bytes=512 * GIB,
            initial_reserve_fraction=0.10,
            initial_onboard_share=0.50,
            initial_max_pending_write_bytes=8 * GIB,
            allow_slow_loop=True,
        )

        # Deferred-write pressure with high write bandwidth expands the cap when slow loop is
        # enabled, but must leave both reserve_fraction and max_pending_write_bytes untouched
        # when allow_slow_loop=False.
        pending_pressure = DiskCalibWindowStats(
            elapsed_s=4.0,
            required_write_bytes=10 * GIB,
            write_bytes=12 * GIB,
            busy_time_ns=1_000_000_000,
            reserve_deferred_pages=16,
            active_onboard=True,
        )
        enabled_dec = enabled_ctrl.update(pending_pressure)
        assert enabled_dec.max_pending_changed is True
        assert enabled_dec.max_pending_write_bytes == 24 * GIB

        disabled_dec = ctrl.update(pending_pressure)
        assert disabled_dec.reserve_changed is False
        assert disabled_dec.max_pending_changed is False
        assert disabled_dec.reserve_fraction == pytest.approx(0.10)
        assert disabled_dec.max_pending_write_bytes == 8 * GIB

        # Pure shortfall windows also leave reserve_fraction unchanged while fast loop still runs.
        for _ in range(10):
            dec = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=4.0,
                    required_write_bytes=10 * GIB,
                    write_bytes=20 * GIB,
                    busy_time_ns=1_000_000_000,
                    reserve_deferred_pages=0,
                    active_onboard=True,
                )
            )
            assert dec.reserve_changed is False
            assert dec.max_pending_changed is False
            assert dec.reserve_fraction == pytest.approx(0.10)
            assert dec.max_pending_write_bytes == 8 * GIB

        # Fast loop still ran.
        assert ctrl.onboard_share == pytest.approx(0.15)

    def test_sub_interval_accumulation_runs_fast_every_1s_and_slow_every_4s(self):
        ctrl = _make_controller(
            initial_reserve_fraction=0.10,
            initial_onboard_share=0.50,
            fast_interval_s=1.0,
            slow_interval_s=4.0,
        )

        # Feed 4 sub-slices of 0.25s totaling 1.0s; only the 4th triggers the fast loop.
        for i in range(3):
            dec = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=0.25,
                    required_write_bytes=1 * GIB,
                    active_onboard=(i == 1),
                    min_group_free_fraction=0.20,
                )
            )
            assert dec.reason == "accumulating"
            assert dec.onboard_share == pytest.approx(0.50)

        dec_1s = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=0.25,
                required_write_bytes=1 * GIB,
                active_onboard=False,
                min_group_free_fraction=0.20,
            )
        )
        assert dec_1s.reason == "fast_md_req_writes"
        assert dec_1s.onboard_share == pytest.approx(0.35)
        assert dec_1s.reserve_changed is False

        # Feed 3 more 1.0s shortfall windows to complete slow window #1 (4.0s total).
        for _ in range(3):
            dec = ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, required_write_bytes=2 * GIB))
        assert ctrl.shortfall_slow_windows == 1
        assert dec.reserve_changed is False

        # Feed 4 more 1.0s shortfall windows to complete slow window #2 -> reserve grows +0.02.
        for _ in range(4):
            dec = ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, required_write_bytes=2 * GIB))
        assert dec.reserve_changed is True
        assert dec.reserve_fraction == pytest.approx(0.12)

    def test_bw_write_ema_formula_and_zero_guards(self):
        ctrl = _make_controller()
        assert ctrl.bw_write_ema == 0.0

        # Zero write_bytes or zero busy_time_ns must not update EMA.
        ctrl.update(DiskCalibWindowStats(elapsed_s=0.5, write_bytes=0, busy_time_ns=1_000_000_000))
        ctrl.update(DiskCalibWindowStats(elapsed_s=0.5, write_bytes=4 * GIB, busy_time_ns=0))
        assert ctrl.bw_write_ema == 0.0

        # First valid sample initializes EMA to 10 GiB/s.
        ctrl.update(
            DiskCalibWindowStats(elapsed_s=1.0, write_bytes=10 * GIB, busy_time_ns=1_000_000_000)
        )
        assert ctrl.bw_write_ema == pytest.approx(10.0 * GIB)

        # Second valid sample (20 GiB/s) blends with beta=0.3: 0.7 * 10 + 0.3 * 20 = 13 GiB/s.
        ctrl.update(
            DiskCalibWindowStats(elapsed_s=1.0, write_bytes=20 * GIB, busy_time_ns=1_000_000_000)
        )
        assert ctrl.bw_write_ema == pytest.approx(13.0 * GIB)

    def test_init_validation(self):
        with pytest.raises(ValueError):
            _make_controller(host_quota_bytes=-1)
        with pytest.raises(ValueError):
            _make_controller(initial_reserve_fraction=-0.01)
        with pytest.raises(ValueError):
            _make_controller(initial_onboard_share=float("nan"))
        with pytest.raises(ValueError):
            _make_controller(initial_max_pending_write_bytes=-1)
        with pytest.raises(ValueError):
            _make_controller(fast_interval_s=0.0)
        with pytest.raises(ValueError):
            _make_controller(slow_interval_s=-1.0)


class TestDiskCalibStatsSerialization:
    """Pure-Python serialization tests for DiskCalibIterationStats."""

    def test_serialize_and_append_disk_calib_stats(self):
        calib = DiskCalibIterationStats(
            host_reserve_fraction=0.14,
            onboard_reserve_share=0.35,
            host_immediate_free_bytes=24 * GIB,
        )
        serialized = serialize_disk_calib_iteration_stats(calib)
        assert serialized == {
            "hostReserveFraction": 0.14,
            "onboardReserveShare": 0.35,
            "hostImmediateFreeBytes": 24 * GIB,
        }

        report = KVCacheV2IterationStatsReport(
            by_window_size={},
            by_pool_group={},
            disk_calib_stats=calib,
        )
        payload: dict = {}
        append_kv_cache_iteration_stats(payload, report)
        assert payload["iterDiskCalib"] == serialized

        empty_report = KVCacheV2IterationStatsReport(by_window_size={}, by_pool_group={})
        empty_payload: dict = {}
        append_kv_cache_iteration_stats(empty_payload, empty_report)
        assert "iterDiskCalib" not in empty_payload
