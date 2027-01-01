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
"""CPU-only unit tests for the online disk-reserve calibration controller."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.disk_reserve_aimd import (
        AdaptiveDiskReserveController,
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
            DiskCalibWindowStats,
        )
    except (ImportError, RuntimeError):
        _aimd_mod = _load_standalone_module(
            "_standalone_disk_reserve_aimd",
            "tensorrt_llm/_torch/pyexecutor/kv_cache/disk_reserve_aimd.py",
        )
        AdaptiveDiskReserveController = _aimd_mod.AdaptiveDiskReserveController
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
    lock_reserve: bool = False,
    allow_slow_loop: bool = True,
    fast_interval_s: float = 1.0,
    slow_interval_s: float = 4.0,
) -> AdaptiveDiskReserveController:
    return AdaptiveDiskReserveController(
        host_quota_bytes=host_quota_bytes,
        initial_reserve_fraction=initial_reserve_fraction,
        initial_onboard_share=initial_onboard_share,
        lock_reserve=lock_reserve,
        allow_slow_loop=allow_slow_loop,
        fast_interval_s=fast_interval_s,
        slow_interval_s=slow_interval_s,
    )


class TestSlowLoopCalibration:
    """Slow-loop anti-avalanche hold, reserve growth, decay, and eviction-floor updates."""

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

    def test_anti_avalanche_never_raises_reserve_when_writes_deferred(self):
        ctrl = _make_controller(
            host_quota_bytes=512 * GIB,
            initial_reserve_fraction=0.10,
        )

        # Warm up 1 pure shortfall window first to verify deferred writes reset the streak.
        dec_warmup = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=4.0,
                required_write_bytes=8 * GIB,
                background_write_bytes=2 * GIB,
                reserve_deferred_pages=0,
            )
        )
        assert dec_warmup.reserve_changed is False
        assert ctrl.shortfall_slow_windows == 1

        # Sustained required_write_bytes > 0 with reserve_deferred_pages > 0 must never raise reserve.
        for _ in range(6):
            dec_sat = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=4.0,
                    required_write_bytes=20 * GIB,
                    background_write_bytes=0,
                    reserve_deferred_pages=100,
                )
            )
            assert dec_sat.reserve_changed is False
            assert dec_sat.reserve_fraction == pytest.approx(0.10)
            assert ctrl.shortfall_slow_windows == 0
            assert dec_sat.reason == "slow_write_saturated_hold"

    @pytest.mark.parametrize(
        ("initial_onboard_share", "expected_floor_0_24", "expected_floor_0_25"),
        [
            pytest.param(0.50, 0.12, 0.125, id="share-0.50"),
            pytest.param(0.80, 0.048, 0.05, id="share-0.80"),
        ],
    )
    def test_slow_reserve_growth_after_two_pure_shortfall_windows_capped_at_0_25(
        self,
        initial_onboard_share: float,
        expected_floor_0_24: float,
        expected_floor_0_25: float,
    ):
        ctrl = _make_controller(
            initial_reserve_fraction=0.22,
            initial_onboard_share=initial_onboard_share,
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
        assert dec1.onboard_share == pytest.approx(initial_onboard_share)
        assert dec1.evict_floor_fraction == pytest.approx(
            max(0.04, 0.22 * (1.0 - initial_onboard_share))
        )
        assert ctrl.shortfall_slow_windows == 1

        # Window 2 pure shortfall: grows +0.02 -> 0.24 while keeping onboard_share static.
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
        assert dec2.onboard_share == pytest.approx(initial_onboard_share)
        assert dec2.evict_floor_fraction == pytest.approx(expected_floor_0_24)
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
        assert dec4.onboard_share == pytest.approx(initial_onboard_share)
        assert dec4.evict_floor_fraction == pytest.approx(expected_floor_0_25)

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
        assert dec6.onboard_share == pytest.approx(initial_onboard_share)
        assert dec6.evict_floor_fraction == pytest.approx(expected_floor_0_25)

    def test_slow_reserve_decay_after_eight_abundant_windows_floored_at_0_05(self):
        ctrl = _make_controller(initial_reserve_fraction=0.06)

        # 7 consecutive abundant windows (min_group_free_fraction > 0.55 * 0.06 = 0.033): no decay yet.
        for i in range(7):
            dec = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=4.0,
                    required_write_bytes=0,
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
                    reserve_deferred_pages=0,
                    min_group_free_fraction=0.20,
                )
            )
            assert dec.reserve_changed is False
            assert dec.reserve_fraction == pytest.approx(0.05)

    def test_abundant_streak_resets_on_required_writes_or_low_headroom(self):
        ctrl = _make_controller(initial_reserve_fraction=0.10)

        # Build 6 abundant windows.
        for _ in range(6):
            ctrl.update(DiskCalibWindowStats(elapsed_s=4.0, min_group_free_fraction=0.08))
        assert ctrl.abundant_slow_windows == 6

        # Nonzero required writes below the 5% growth threshold still break the abundant streak.
        dec_hold = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=4.0,
                required_write_bytes=1 * GIB,
                background_write_bytes=99 * GIB,
                min_group_free_fraction=0.08,
            )
        )
        assert dec_hold.reserve_changed is False
        assert dec_hold.reason == "slow_hold"
        assert ctrl.abundant_slow_windows == 0

        # Build 5 abundant windows, then drop min_group_free_fraction to <= 0.55 * 0.10 = 0.055.
        for _ in range(5):
            ctrl.update(DiskCalibWindowStats(elapsed_s=4.0, min_group_free_fraction=0.08))
        assert ctrl.abundant_slow_windows == 5

        ctrl.update(DiskCalibWindowStats(elapsed_s=4.0, min_group_free_fraction=0.055))
        assert ctrl.abundant_slow_windows == 0
        assert ctrl.reserve_fraction == pytest.approx(0.10)


class TestLocksAndAccumulation:
    """Lock flags, sub-interval accumulation, and input validation."""

    def test_lock_reserve_prevents_slow_loop_mutations(self):
        ctrl = _make_controller(
            host_quota_bytes=512 * GIB,
            initial_reserve_fraction=0.12,
            initial_onboard_share=0.50,
            lock_reserve=True,
        )

        for _ in range(4):
            dec = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=4.0,
                    required_write_bytes=10 * GIB,
                    reserve_deferred_pages=10,
                )
            )
            assert dec.reserve_changed is False
            assert dec.reserve_fraction == pytest.approx(0.12)
            assert dec.onboard_share == pytest.approx(0.50)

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

    def test_allow_slow_loop_false_prevents_reserve_mutations(self):
        ctrl = _make_controller(
            host_quota_bytes=512 * GIB,
            initial_reserve_fraction=0.10,
            initial_onboard_share=0.50,
            allow_slow_loop=False,
        )
        enabled_ctrl = _make_controller(
            host_quota_bytes=512 * GIB,
            initial_reserve_fraction=0.10,
            initial_onboard_share=0.50,
            allow_slow_loop=True,
        )

        shortfall = DiskCalibWindowStats(
            elapsed_s=4.0,
            required_write_bytes=10 * GIB,
            background_write_bytes=0,
            reserve_deferred_pages=0,
        )
        # Enabled control grows 0.10 -> 0.12 across two pure shortfall windows.
        enabled_ctrl.update(shortfall)
        enabled_dec = enabled_ctrl.update(shortfall)
        assert enabled_dec.reserve_changed is True
        assert enabled_dec.reserve_fraction == pytest.approx(0.12)

        # Disabled controller leaves reserve_fraction and onboard_share unchanged.
        for _ in range(10):
            dec = ctrl.update(shortfall)
            assert dec.reserve_changed is False
            assert dec.reserve_fraction == pytest.approx(0.10)
            assert dec.onboard_share == pytest.approx(0.50)

    def test_sub_interval_accumulation_runs_slow_every_4s(self):
        ctrl = _make_controller(
            initial_reserve_fraction=0.10,
            initial_onboard_share=0.50,
            fast_interval_s=1.0,
            slow_interval_s=4.0,
        )

        # Feed 3 sub-slices of 1.0s; slow loop stays accumulating until 4.0s elapses.
        for _ in range(3):
            dec = ctrl.update(
                DiskCalibWindowStats(
                    elapsed_s=1.0,
                    required_write_bytes=2 * GIB,
                    min_group_free_fraction=0.20,
                )
            )
            assert dec.reason == "accumulating"
            assert dec.reserve_changed is False

        dec_4s = ctrl.update(
            DiskCalibWindowStats(
                elapsed_s=1.0,
                required_write_bytes=2 * GIB,
                min_group_free_fraction=0.20,
            )
        )
        assert ctrl.shortfall_slow_windows == 1
        assert dec_4s.reserve_changed is False
        assert dec_4s.reason == "slow_grow_reserve_warmup"

        # Feed 4 more 1.0s shortfall slices to complete slow window #2 -> reserve grows +0.02.
        for _ in range(4):
            dec = ctrl.update(DiskCalibWindowStats(elapsed_s=1.0, required_write_bytes=2 * GIB))
        assert dec.reserve_changed is True
        assert dec.reserve_fraction == pytest.approx(0.12)
        assert dec.onboard_share == pytest.approx(0.50)
        assert dec.evict_floor_fraction == pytest.approx(0.06)

        # Verify min_group_free_fraction takes the minimum across sub-slices of a slow window.
        for free_frac in (0.20, 0.03, 0.20, 0.20):
            dec = ctrl.update(
                DiskCalibWindowStats(elapsed_s=1.0, min_group_free_fraction=free_frac)
            )
        assert ctrl.abundant_slow_windows == 0
        assert dec.reason == "slow_hold"

    def test_init_validation(self):
        with pytest.raises(ValueError):
            _make_controller(host_quota_bytes=-1)
        with pytest.raises(ValueError):
            _make_controller(initial_reserve_fraction=-0.01)
        with pytest.raises(ValueError):
            _make_controller(initial_onboard_share=float("nan"))
        with pytest.raises(ValueError):
            _make_controller(initial_onboard_share=-0.01)
        with pytest.raises(ValueError):
            _make_controller(initial_onboard_share=1.01)
        with pytest.raises(ValueError):
            _make_controller(fast_interval_s=0.0)
        with pytest.raises(ValueError):
            _make_controller(slow_interval_s=-1.0)


class TestDiskCalibStatsSerialization:
    """Pure-Python serialization tests for DiskCalibIterationStats."""

    def test_serialize_and_append_disk_calib_stats(self) -> None:
        calib = DiskCalibIterationStats(
            host_reserve_fraction=0.14,
            onboard_reserve_share=0.35,
        )
        serialized = serialize_disk_calib_iteration_stats(calib)
        assert serialized == {
            "hostReserveFraction": 0.14,
            "onboardReserveShare": 0.35,
        }

        report = KVCacheV2IterationStatsReport(
            by_window_size={},
            by_pool_group={},
            disk_calib_stats=calib,
        )
        payload: dict[str, object] = {}
        append_kv_cache_iteration_stats(payload, report)
        assert payload["iterDiskCalib"] == serialized

        empty_report = KVCacheV2IterationStatsReport(by_window_size={}, by_pool_group={})
        empty_payload: dict[str, object] = {}
        append_kv_cache_iteration_stats(empty_payload, empty_report)
        assert "iterDiskCalib" not in empty_payload
