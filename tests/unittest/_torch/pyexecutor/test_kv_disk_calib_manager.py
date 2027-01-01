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


_DISK_IO_SAMPLE_DEFAULTS: dict[str, int] = {
    "read_bytes": 0,
    "write_bytes": 0,
    "required_write_bytes": 0,
    "background_write_bytes": 0,
    "read_ops": 0,
    "write_ops": 0,
    "read_errors": 0,
    "write_errors": 0,
    "busy_time_ns": 0,
    "queue_depth": 0,
    "pending_write_bytes": 0,
    "reserve_evicted_pages": 0,
    "reserve_deferred_pages": 0,
    "failed_pages": 0,
}

_CALIB_PARAMS = SimpleNamespace(
    reserve_fraction=0.14,
    onboard_share=0.40,
    max_pending_write_bytes=16 * GIB,
)


def _io_sample(**overrides: int) -> SimpleNamespace:
    unknown = set(overrides) - set(_DISK_IO_SAMPLE_DEFAULTS)
    if unknown:
        raise TypeError(f"Unexpected DiskIoStats fields: {sorted(unknown)}")
    return SimpleNamespace(**(_DISK_IO_SAMPLE_DEFAULTS | overrides))


def _make_manager(
    *,
    lock_step: bool = False,
    owns_pool_stats: bool = True,
    active_onboard: bool = True,
    with_controller: bool = True,
    host_quota_bytes: int = 512 * GIB,
    initial_reserve_fraction: float = 0.10,
    initial_onboard_share: float = 0.50,
    initial_max_pending_write_bytes: int = 8 * GIB,
    io_samples: list[SimpleNamespace] | None = None,
    headroom_free_bytes: int = 12 * GIB,
    headroom_min_free_fraction: float = 0.04,
) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager.is_draft = False
    manager._disk_tier_enabled = True
    manager._lock_step_disk_io = lock_step
    manager._owns_disk_pool_stats = owns_pool_stats
    manager._disk_auto_calibrate_params = None
    manager._host_reserve_fraction = initial_reserve_fraction
    manager._disk_onboard_share = initial_onboard_share
    manager._disk_evict_floor_fraction = max(
        0.04, initial_reserve_fraction * (1.0 - initial_onboard_share)
    )
    manager._disk_evict_floor_bytes = int(host_quota_bytes * manager._disk_evict_floor_fraction)
    manager._disk_max_pending_write_bytes = initial_max_pending_write_bytes
    manager._context_onboards = {1: object()} if active_onboard else {}
    manager._iter_onboarded_requests = 0
    manager._iter_onboard_failures = 0
    manager._iter_onboard_wait_s = 0.0
    manager._disk_io_stats_window = None
    manager._disk_io_log_window = None
    manager._disk_io_log_peak_pending_write_bytes = 0
    manager._disk_calib_log_interval_s = 60.0
    manager._disk_calib_log_start = 0.0
    manager._disk_calib_window_start = 0.0
    manager._disk_calib_window_required_write_bytes = 0
    manager._disk_calib_window_background_write_bytes = 0
    manager._disk_calib_window_write_bytes = 0
    manager._disk_calib_window_busy_time_ns = 0
    manager._disk_calib_window_deferred_pages = 0
    manager._disk_calib_window_pending_write_peak = 0
    manager._disk_calib_window_active_onboard = False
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
    if not with_controller:
        manager._disk_reserve_controller = None
    samples = list(io_samples) if io_samples is not None else [_io_sample()]
    manager.impl = SimpleNamespace(
        cache_tier_list=(),
        get_quota=Mock(return_value=host_quota_bytes),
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


@pytest.mark.parametrize("drain_before_poll", [False, True])
def test_poll_disk_calib_step_forwards_io_counters_and_invokes_native_setters(
    monkeypatch: pytest.MonkeyPatch, drain_before_poll: bool
) -> None:
    """Polling across fast/slow intervals forwards I/O samples and calls C++ runtime setters."""
    now = [0.5]
    monkeypatch.setattr(kv_cache_manager_v2_module.time, "monotonic", lambda: now[0])
    info_mock = Mock()
    monkeypatch.setattr(kv_cache_manager_v2_module.logger, "info", info_mock)

    manager = _make_manager(
        active_onboard=False,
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
        ],
    )
    drain_prior = getattr(manager, "_drain_disk_io_stats", None)
    prior_samples: list[SimpleNamespace] = []
    if drain_before_poll:
        prior_samples = list(manager.impl.get_and_reset_disk_io_stats.side_effect)
        if callable(drain_prior):
            manager.impl.get_and_reset_disk_io_stats = Mock(
                side_effect=[s for p in prior_samples for s in (p, _io_sample())]
            )
        else:
            manager.impl.get_and_reset_disk_io_stats = Mock(
                side_effect=[_io_sample() for _ in prior_samples]
            )

    def _run_prior_drain(idx: int) -> None:
        if not drain_before_poll:
            return
        if callable(drain_prior):
            drain_prior()
        else:
            manager._accumulate_disk_calib_sample(prior_samples[idx])

    # Below fast_interval_s (1.0s): no drain, no controller step, no setters.
    manager._poll_disk_calib_step()
    manager.impl.get_and_reset_disk_io_stats.assert_not_called()
    manager.impl.set_disk_max_pending_write_bytes.assert_not_called()
    manager.impl.set_disk_host_reserve_fraction.assert_not_called()

    # Cross slow interval (4.0s): fast MD shrinks onboard_share; slow Case 1 raises max_pending.
    manager._iter_onboarded_requests = 1
    _run_prior_drain(0)
    now[0] = 4.0
    manager._poll_disk_calib_step()
    manager._iter_onboarded_requests = 0
    manager.impl.get_and_reset_disk_io_stats.assert_called_with(include_pool_stats=True)
    assert manager._disk_onboard_share == pytest.approx(0.35)
    assert manager._disk_evict_floor_fraction == pytest.approx(0.065)
    assert manager._disk_evict_floor_bytes == int(512 * GIB * 0.065)
    manager.impl.set_disk_max_pending_write_bytes.assert_called_once_with(24 * GIB)
    manager.impl.set_disk_host_reserve_fraction.assert_not_called()

    # Two pure shortfall slow windows trigger Case 3 reserve growth (0.10 -> 0.12).
    _run_prior_drain(1)
    now[0] = 8.0
    manager._poll_disk_calib_step()
    manager.impl.set_disk_host_reserve_fraction.assert_not_called()

    _run_prior_drain(2)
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


def test_collect_disk_calib_iteration_stats_requires_controller_and_skips_headroom_snapshot() -> (
    None
):
    """Iteration stats emit gauges only with a controller and never take a headroom snapshot."""
    active = _make_manager(
        with_controller=True,
        initial_reserve_fraction=0.14,
        initial_onboard_share=0.42,
    )
    stats = active._collect_disk_calib_iteration_stats()
    assert stats is not None
    assert stats.host_reserve_fraction == pytest.approx(0.14)
    assert stats.onboard_reserve_share == pytest.approx(0.42)
    active.impl.host_headroom_snapshot.assert_not_called()

    inactive = _make_manager(with_controller=False, initial_reserve_fraction=0.20)
    assert inactive._collect_disk_calib_iteration_stats() is None
    inactive.impl.host_headroom_snapshot.assert_not_called()


@pytest.mark.parametrize(
    (
        "params",
        "write_through",
        "lock_step",
        "owns_pool_stats",
        "native_host_quota",
        "expect_active",
        "expect_quota_query",
    ),
    [
        pytest.param(None, False, False, True, 768 * GIB, False, False, id="layer1-declined"),
        pytest.param(_CALIB_PARAMS, True, False, True, 768 * GIB, False, False, id="write-through"),
        pytest.param(_CALIB_PARAMS, False, True, True, 768 * GIB, False, False, id="lock-step"),
        pytest.param(
            _CALIB_PARAMS, False, False, False, 768 * GIB, False, False, id="secondary-manager"
        ),
        pytest.param(
            SimpleNamespace(
                reserve_fraction=0.0, onboard_share=0.40, max_pending_write_bytes=16 * GIB
            ),
            False,
            False,
            True,
            768 * GIB,
            False,
            False,
            id="zero-reserve-fraction",
        ),
        pytest.param(
            _CALIB_PARAMS, False, False, True, 0, False, True, id="zero-native-host-quota"
        ),
        pytest.param(
            _CALIB_PARAMS, False, False, True, 768 * GIB, True, True, id="layer1-calibrated-owner"
        ),
    ],
)
def test_init_disk_reserve_controller_gating_and_seeds(
    monkeypatch: pytest.MonkeyPatch,
    params: SimpleNamespace | None,
    write_through: bool,
    lock_step: bool,
    owns_pool_stats: bool,
    native_host_quota: int,
    expect_active: bool,
    expect_quota_query: bool,
) -> None:
    """_init_disk_reserve_controller trusts Layer-1 params and reads post-growth host quota."""
    monkeypatch.setenv("TLLM_KV_DISK_AUTO_CALIBRATE", "1")
    monkeypatch.setenv("TLLM_KV_ONBOARD_RESERVE_SHARE", "0.30")
    manager = _make_manager(
        with_controller=False,
        lock_step=lock_step,
        owns_pool_stats=owns_pool_stats,
        host_quota_bytes=native_host_quota,
    )
    manager._disk_auto_calibrate_params = params
    manager._init_disk_reserve_controller(
        SimpleNamespace(disk_write_through=write_through),
        kv_cache_type=SimpleNamespace(),
        host_quota=512 * GIB,
    )
    if expect_quota_query:
        manager.impl.get_quota.assert_called_once_with(kv_cache_manager_v2_module.CACHE_LEVEL1)
    else:
        manager.impl.get_quota.assert_not_called()
    if not expect_active:
        assert manager._disk_reserve_controller is None
        manager.impl.set_disk_host_reserve_fraction.assert_not_called()
        manager.impl.set_disk_max_pending_write_bytes.assert_not_called()
        return

    ctrl = manager._disk_reserve_controller
    assert ctrl is not None
    assert ctrl.host_quota_bytes == native_host_quota
    assert ctrl.reserve_fraction == pytest.approx(0.14)
    assert ctrl.onboard_share == pytest.approx(0.40)
    assert ctrl.max_pending_write_bytes == 16 * GIB
    assert manager._disk_evict_floor_bytes == int(native_host_quota * ctrl.evict_floor_fraction)


@pytest.mark.parametrize("use_supplied_stats", [True, False], ids=["supplied", "queried"])
def test_sample_disk_calib_host_headroom_fallback(
    monkeypatch: pytest.MonkeyPatch, use_supplied_stats: bool
) -> None:
    """Fallback computes min host free fraction and total free bytes across unequal host groups."""
    cache_tier = kv_cache_manager_v2_module.CacheTier
    cache_level = kv_cache_manager_v2_module.CacheLevel
    host_groups = (
        SimpleNamespace(total=100, free=60, slot_sizes=(4096, 2048)),
        SimpleNamespace(total=40, free=10, slot_sizes=(1024,)),
    )
    disk_group = (SimpleNamespace(total=10, free=1, slot_sizes=(8192,)),)
    expected_free_bytes = 60 * (4096 + 2048) + 10 * 1024

    manager = _make_manager(with_controller=True)
    monkeypatch.setattr(
        manager.impl,
        "cache_tier_list",
        (cache_tier.GPU_MEM, cache_tier.HOST_MEM, cache_tier.DISK),
    )
    if use_supplied_stats:
        monkeypatch.setattr(manager.impl, "host_headroom_snapshot", None)
    else:
        monkeypatch.setattr(
            manager.impl,
            "host_headroom_snapshot",
            Mock(
                return_value=SimpleNamespace(
                    total_bytes=0,
                    immediate_free_bytes=999,
                    min_group_free_fraction=0.99,
                )
            ),
        )
    query_stats = Mock(return_value=host_groups)
    monkeypatch.setattr(manager, "_get_storage_statistics", query_stats)

    supplied = (host_groups, disk_group) if use_supplied_stats else None
    min_free_frac, free_bytes = manager._sample_disk_calib_host_headroom(supplied)
    assert min_free_frac == pytest.approx(0.25)
    assert free_bytes == expected_free_bytes
    assert manager._disk_calib_last_host_immediate_free_bytes == expected_free_bytes
    if use_supplied_stats:
        query_stats.assert_not_called()
    else:
        query_stats.assert_called_once_with(cache_level(1))


def test_sample_disk_calib_host_headroom_fallback_empty_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback returns zero headroom when host groups are empty or have zero capacity."""
    cache_tier = kv_cache_manager_v2_module.CacheTier
    cache_level = kv_cache_manager_v2_module.CacheLevel
    disk_group = (SimpleNamespace(total=8, free=4, slot_sizes=(1024,)),)

    manager = _make_manager(with_controller=True)
    monkeypatch.setattr(
        manager.impl,
        "cache_tier_list",
        (cache_tier.GPU_MEM, cache_tier.HOST_MEM, cache_tier.DISK),
    )
    monkeypatch.setattr(manager.impl, "host_headroom_snapshot", None)
    query_stats = Mock(return_value=(SimpleNamespace(total=0, free=0, slot_sizes=(4096,)),))
    monkeypatch.setattr(manager, "_get_storage_statistics", query_stats)

    assert manager._sample_disk_calib_host_headroom(((), disk_group)) == (0.0, 0)
    assert manager._disk_calib_last_host_immediate_free_bytes == 0
    query_stats.assert_not_called()

    assert manager._sample_disk_calib_host_headroom() == (0.0, 0)
    assert manager._disk_calib_last_host_immediate_free_bytes == 0
    query_stats.assert_called_once_with(cache_level(1))
