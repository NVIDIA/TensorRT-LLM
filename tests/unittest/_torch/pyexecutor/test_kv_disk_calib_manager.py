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
"""Manager-level regression tests for KVCacheManagerV2 AIMD disk-reserve polling and setters."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import (
    kv_cache_manager_v2 as kv_cache_manager_v2_module,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.disk_reserve_aimd import AdaptiveDiskReserveController
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

pytestmark = pytest.mark.cpu_only

GIB = 1 << 30


def _io_sample(
    *,
    required_write_bytes: int = 0,
    background_write_bytes: int = 0,
    write_bytes: int = 0,
    busy_time_ns: int = 0,
    reserve_deferred_pages: int = 0,
    pending_write_bytes: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        required_write_bytes=required_write_bytes,
        background_write_bytes=background_write_bytes,
        write_bytes=write_bytes,
        busy_time_ns=busy_time_ns,
        reserve_deferred_pages=reserve_deferred_pages,
        pending_write_bytes=pending_write_bytes,
    )


def _make_manager(
    *,
    lock_step: bool = False,
    owns_pool_stats: bool = True,
    active_onboard: bool = True,
    host_quota_bytes: int = 512 * GIB,
    initial_reserve_fraction: float = 0.10,
    initial_onboard_share: float = 0.50,
    initial_max_pending_write_bytes: int = 8 * GIB,
    io_samples: list[SimpleNamespace] | None = None,
    headroom_free_bytes: int = 12 * GIB,
    headroom_min_free_fraction: float = 0.04,
) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager._disk_tier_enabled = True
    manager._lock_step_disk_io = lock_step
    manager._owns_disk_pool_stats = owns_pool_stats
    manager._host_reserve_fraction = initial_reserve_fraction
    manager._disk_onboard_share = initial_onboard_share
    manager._disk_evict_floor_fraction = max(
        0.04, initial_reserve_fraction * (1.0 - initial_onboard_share)
    )
    manager._disk_evict_floor_bytes = int(host_quota_bytes * manager._disk_evict_floor_fraction)
    manager._disk_max_pending_write_bytes = initial_max_pending_write_bytes
    manager._context_onboards = {1: object()} if active_onboard else {}
    manager._disk_calib_log_interval_s = 60.0
    manager._disk_calib_log_start = 0.0
    manager._disk_calib_window_start = 0.0
    manager._disk_calib_window_required_write_bytes = 0
    manager._disk_calib_window_background_write_bytes = 0
    manager._disk_calib_window_write_bytes = 0
    manager._disk_calib_window_busy_time_ns = 0
    manager._disk_calib_window_deferred_pages = 0
    manager._disk_calib_window_pending_write_peak = 0
    manager._disk_calib_onboard_throttled = 0
    manager._disk_calib_onboard_oom_or_bypass = 0
    manager._disk_calib_last_req_w_ratio = 0.0
    manager._disk_calib_last_deferred_pages = 0
    manager._disk_calib_last_throttled = 0
    manager._disk_calib_last_host_immediate_free_bytes = 0
    manager._disk_reserve_controller = AdaptiveDiskReserveController(
        host_quota_bytes=host_quota_bytes,
        initial_reserve_fraction=initial_reserve_fraction,
        initial_onboard_share=initial_onboard_share,
        initial_max_pending_write_bytes=initial_max_pending_write_bytes,
        allow_slow_loop=owns_pool_stats,
    )
    samples = list(io_samples) if io_samples is not None else [_io_sample()]
    manager.impl = SimpleNamespace(
        cache_tier_list=(),
        get_and_reset_disk_io_stats=Mock(side_effect=samples),
        host_headroom_snapshot=Mock(
            return_value=SimpleNamespace(
                total_bytes=host_quota_bytes,
                immediate_free_bytes=headroom_free_bytes,
                min_group_free_fraction=headroom_min_free_fraction,
            )
        ),
        set_disk_host_reserve_fraction=Mock(),
        set_disk_max_pending_write_bytes=Mock(),
    )
    return manager


def test_poll_disk_calib_step_forwards_io_counters_and_invokes_native_setters(monkeypatch):
    """Polling across fast/slow intervals forwards I/O samples and calls C++ runtime setters."""
    now = [0.5]
    monkeypatch.setattr(kv_cache_manager_v2_module.time, "monotonic", lambda: now[0])
    info_mock = Mock()
    monkeypatch.setattr(kv_cache_manager_v2_module.logger, "info", info_mock)

    manager = _make_manager(
        io_samples=[
            # t=4.0s: deferred write pressure + 12 GiB/s write BW expands max_pending to 24 GiB.
            _io_sample(
                required_write_bytes=2 * GIB,
                background_write_bytes=10 * GIB,
                write_bytes=12 * GIB,
                busy_time_ns=1_000_000_000,
                reserve_deferred_pages=8,
                pending_write_bytes=4 * GIB,
            ),
            # t=8.0s & t=12.0s: two pure shortfall slow windows grow reserve_fraction to 0.12.
            _io_sample(
                required_write_bytes=2 * GIB,
                background_write_bytes=8 * GIB,
                write_bytes=10 * GIB,
                busy_time_ns=1_000_000_000,
                reserve_deferred_pages=0,
            ),
            _io_sample(
                required_write_bytes=2 * GIB,
                background_write_bytes=8 * GIB,
                write_bytes=10 * GIB,
                busy_time_ns=1_000_000_000,
                reserve_deferred_pages=0,
            ),
            # t=60.0s: triggers periodic compact calibration log.
            _io_sample(),
        ]
    )

    # Below fast_interval_s (1.0s): no drain, no controller step, no setters.
    manager._poll_disk_calib_step()
    manager.impl.get_and_reset_disk_io_stats.assert_not_called()
    manager.impl.set_disk_max_pending_write_bytes.assert_not_called()
    manager.impl.set_disk_host_reserve_fraction.assert_not_called()

    # Cross slow interval (4.0s): fast MD shrinks onboard_share; slow Case 1 raises max_pending.
    now[0] = 4.0
    manager._poll_disk_calib_step()
    manager.impl.get_and_reset_disk_io_stats.assert_called_with(include_pool_stats=True)
    assert manager._disk_onboard_share == pytest.approx(0.35)
    assert manager._disk_evict_floor_fraction == pytest.approx(0.065)
    assert manager._disk_evict_floor_bytes == int(512 * GIB * 0.065)
    manager.impl.set_disk_max_pending_write_bytes.assert_called_once_with(24 * GIB)
    manager.impl.set_disk_host_reserve_fraction.assert_not_called()

    # Two pure shortfall slow windows trigger Case 3 reserve growth (0.10 -> 0.12).
    now[0] = 8.0
    manager._poll_disk_calib_step()
    manager.impl.set_disk_host_reserve_fraction.assert_not_called()

    now[0] = 12.0
    manager._poll_disk_calib_step()
    manager.impl.set_disk_host_reserve_fraction.assert_called_once()
    assert manager.impl.set_disk_host_reserve_fraction.call_args.args[0] == pytest.approx(0.12)
    assert manager._host_reserve_fraction == pytest.approx(0.12)

    # Reaching the 60s log interval emits the compact calib summary line.
    now[0] = 60.0
    manager._poll_disk_calib_step()
    assert info_mock.call_count == 1
    log_msg = info_mock.call_args.args[0]
    assert "calib: reserve=0.120" in log_msg
    assert "max_pending=24.00GiB" in log_msg


def test_poll_disk_calib_step_lock_step_never_calls_setters(monkeypatch):
    """Lock-step disk I/O suppresses both I/O polling and native runtime setter calls."""
    now = [10.0]
    monkeypatch.setattr(kv_cache_manager_v2_module.time, "monotonic", lambda: now[0])

    manager = _make_manager(
        lock_step=True,
        io_samples=[
            _io_sample(
                required_write_bytes=10 * GIB,
                write_bytes=12 * GIB,
                busy_time_ns=1_000_000_000,
                reserve_deferred_pages=16,
            )
        ],
    )
    manager._poll_disk_calib_step()
    manager.impl.get_and_reset_disk_io_stats.assert_not_called()
    manager.impl.set_disk_host_reserve_fraction.assert_not_called()
    manager.impl.set_disk_max_pending_write_bytes.assert_not_called()
    assert manager._disk_onboard_share == pytest.approx(0.50)


def test_poll_disk_calib_step_secondary_manager_never_drains_pool_or_calls_setters(monkeypatch):
    """Non-owning secondary managers keep include_pool_stats=False and never call C++ setters."""
    now = [4.0]
    monkeypatch.setattr(kv_cache_manager_v2_module.time, "monotonic", lambda: now[0])
    info_mock = Mock()
    monkeypatch.setattr(kv_cache_manager_v2_module.logger, "info", info_mock)

    manager = _make_manager(
        owns_pool_stats=False,
        io_samples=[
            _io_sample(
                required_write_bytes=10 * GIB,
                write_bytes=12 * GIB,
                busy_time_ns=1_000_000_000,
                reserve_deferred_pages=16,
            ),
            _io_sample(required_write_bytes=10 * GIB),
            _io_sample(required_write_bytes=10 * GIB),
        ],
    )

    for t in (4.0, 8.0, 60.0):
        now[0] = t
        manager._poll_disk_calib_step()

    assert manager.impl.get_and_reset_disk_io_stats.call_count == 3
    for call in manager.impl.get_and_reset_disk_io_stats.call_args_list:
        assert call.kwargs == {"include_pool_stats": False}
    manager.impl.set_disk_host_reserve_fraction.assert_not_called()
    manager.impl.set_disk_max_pending_write_bytes.assert_not_called()
    info_mock.assert_not_called()
    assert manager._disk_onboard_share < 0.50


def test_collect_disk_calib_iteration_stats_reads_headroom_and_skips_secondary():
    """Iteration stats snapshot uses host_headroom_snapshot for primary and omits secondary."""
    primary = _make_manager(
        owns_pool_stats=True,
        initial_reserve_fraction=0.14,
        initial_onboard_share=0.42,
        headroom_free_bytes=9 * GIB,
    )
    stats = primary._collect_disk_calib_iteration_stats(secondary_stats_by_level=())
    assert stats is not None
    assert stats.host_reserve_fraction == pytest.approx(0.14)
    assert stats.onboard_reserve_share == pytest.approx(0.42)
    assert stats.host_immediate_free_bytes == 9 * GIB

    secondary = _make_manager(owns_pool_stats=False)
    assert secondary._collect_disk_calib_iteration_stats(secondary_stats_by_level=()) is None
