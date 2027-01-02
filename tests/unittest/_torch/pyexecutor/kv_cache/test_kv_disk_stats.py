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
"""Disk tier iteration statistics, periodic logging, and secondary manager ownership."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import (
    kv_cache_manager_v2 as kv_cache_manager_v2_module,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache_stats import (
    DiskIoIterationStats,
    KVCacheV2IterationStatsReport,
    serialize_disk_io_iteration_stats,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

pytestmark = pytest.mark.cpu_only

_DISK_IO_FIELDS = (
    "read_bytes",
    "write_bytes",
    "required_write_bytes",
    "background_write_bytes",
    "read_ops",
    "write_ops",
    "read_errors",
    "write_errors",
    "busy_time_ns",
    "queue_depth",
    "pending_write_bytes",
    "reserve_evicted_pages",
    "reserve_deferred_pages",
    "failed_pages",
)


def _disk_io_sample(**counters: int) -> SimpleNamespace:
    return SimpleNamespace(**{**dict.fromkeys(_DISK_IO_FIELDS, 0), **counters})


def _manager(
    *,
    disk_tier_enabled: bool = True,
    owns_disk_pool_stats: bool = True,
    is_draft: bool = False,
    retained_copies: int = 0,
    cache_tier_list: tuple[CacheTier, ...] = (
        CacheTier.GPU_MEM,
        CacheTier.HOST_MEM,
        CacheTier.DISK,
    ),
) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager._disk_tier_enabled = disk_tier_enabled
    manager._owns_disk_pool_stats = owns_disk_pool_stats
    manager.is_draft = is_draft
    manager.kv_connector_manager = None
    manager.conversation_manager = None
    manager._disk_io_stats_window = None
    manager._disk_io_log_window = None
    manager._disk_io_log_peak_pending_write_bytes = 0
    manager._disk_io_log_start = 0.0
    manager._get_storage_statistics = lambda _level: [
        SimpleNamespace(
            slot_sizes=[64],
            total=10,
            free=3,
            evictable=6,
            retained_copies=retained_copies,
        )
    ]
    manager.impl = SimpleNamespace(
        cache_tier_list=list(cache_tier_list),
        refresh_retention=Mock(),
        get_and_reset_disk_io_stats=Mock(return_value=_disk_io_sample()),
    )
    return manager


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Deterministic monotonic clock for periodic disk-log tests."""
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(
        kv_cache_manager_v2_module, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    return clock


def test_disk_io_counters_reach_both_iteration_stats_and_periodic_log(
    monkeypatch: pytest.MonkeyPatch, fake_clock: SimpleNamespace
) -> None:
    """Dual reporting windows deliver native disk deltas to both iteration stats and logs."""
    gib = 1 << 30
    retained = iter([12, 9, 8])
    manager = _manager()
    manager._get_storage_statistics = lambda _level: [
        SimpleNamespace(retained_copies=next(retained))
    ]
    manager.impl.get_and_reset_disk_io_stats = Mock(
        side_effect=[
            _disk_io_sample(
                write_bytes=3 * gib,
                required_write_bytes=gib,
                background_write_bytes=2 * gib,
                read_bytes=gib // 2,
                read_ops=2,
                write_ops=6,
                pending_write_bytes=5 * gib,
                queue_depth=4,
                reserve_evicted_pages=3,
                reserve_deferred_pages=7,
            ),
            _disk_io_sample(
                write_bytes=gib,
                required_write_bytes=gib,
                write_ops=2,
                pending_write_bytes=gib,
                queue_depth=2,
                failed_pages=1,
            ),
            _disk_io_sample(write_bytes=gib, pending_write_bytes=0, queue_depth=0),
        ]
    )
    log = Mock()
    monkeypatch.setattr(kv_cache_manager_v2_module, "logger", log)
    manager._disk_io_log_start = 100.0

    # Inside the 60s interval, the periodic logger neither drains nor logs.
    fake_clock.now = 159.0
    manager._maybe_log_disk_io()
    assert manager.impl.get_and_reset_disk_io_stats.call_count == 0
    log.info.assert_not_called()

    stats = manager._drain_disk_io_stats()
    assert isinstance(stats, DiskIoIterationStats)
    assert stats.write_bytes == 3 * gib
    assert stats.required_write_bytes == gib
    assert stats.background_write_bytes == 2 * gib
    assert stats.reserve_deferred_pages == 7
    assert stats.retained_copies == 12
    serialized = serialize_disk_io_iteration_stats(stats)
    assert serialized["writeBytes"] == 3 * gib
    assert serialized["requiredWriteBytes"] == gib
    assert serialized["backgroundWriteBytes"] == 2 * gib
    assert serialized["retainedCopies"] == 12

    # The periodic log covers both drains since the previous log line.
    fake_clock.now = 161.0
    manager._maybe_log_disk_io()
    line = log.info.call_args.args[0]
    assert "last 61 s" in line
    assert "wrote 4.00 GiB" in line
    assert "required 2.00 GiB" in line
    assert "host reserve moved 3 pages" in line
    assert "current deferred shortfall 0" in line
    assert "pending writes 1.00 GiB, peak 5.00 GiB" in line
    assert "failed 1 pages" in line
    assert "retained copies 9" in line

    # Iteration stats still receive what the periodic log drained: deltas sum, gauges take latest.
    stats = manager._drain_disk_io_stats()
    assert stats.write_bytes == 2 * gib
    assert stats.failed_pages == 1
    assert stats.pending_write_bytes == 0
    assert stats.queue_depth == 0
    assert stats.retained_copies == 8
    assert manager._disk_io_log_window is not None
    assert manager._disk_io_log_window.write_bytes == gib
    assert [
        call.kwargs["include_pool_stats"]
        for call in manager.impl.get_and_reset_disk_io_stats.call_args_list
    ] == [True, True, True]


def test_secondary_manager_does_not_drain_pool_stats_and_preserves_page_window(
    fake_clock: SimpleNamespace,
) -> None:
    """Secondary managers never drain process-wide pool counters and preserve local page deltas."""
    manager = _manager(owns_disk_pool_stats=False, is_draft=False)
    fake_clock.now = 100.0
    manager._disk_io_log_start = 0.0
    sample_a = _disk_io_sample(
        reserve_evicted_pages=2,
        reserve_deferred_pages=1,
        failed_pages=3,
    )
    sample_b = _disk_io_sample(
        reserve_evicted_pages=4,
        reserve_deferred_pages=0,
        failed_pages=1,
    )
    manager.impl.get_and_reset_disk_io_stats = Mock(side_effect=[sample_a, sample_b])

    # Periodic log runs first with include_pool_stats=False and preserves stats in _disk_io_stats_window.
    manager._maybe_log_disk_io()
    stats = manager.drain_secondary_disk_page_stats()
    assert stats is not None
    assert stats.reserve_evicted_pages == 6
    assert stats.failed_pages == 4
    assert [
        call.kwargs["include_pool_stats"]
        for call in manager.impl.get_and_reset_disk_io_stats.call_args_list
    ] == [False, False]


def test_drain_secondary_disk_page_stats_returns_none_without_disk_tier() -> None:
    """Managers without a disk tier return None without calling native stats."""
    manager = _manager(disk_tier_enabled=False, owns_disk_pool_stats=False)
    assert manager.drain_secondary_disk_page_stats() is None
    manager.impl.get_and_reset_disk_io_stats.assert_not_called()


def test_collect_disk_io_stats_reads_and_resets_onboarding_counters() -> None:
    """Disk stats collection reports zero without onboarding attrs and resets them when present."""
    manager = _manager(retained_copies=5)
    first = manager._drain_disk_io_stats()
    assert first.onboarded_requests == 0
    assert first.onboard_failures == 0
    assert first.onboard_wait_ms == 0.0
    assert first.onboards_in_flight == 0
    assert first.retained_copies == 5

    manager._iter_onboarded_requests = 3
    manager._iter_onboard_failures = 1
    manager._iter_onboard_wait_s = 0.25
    manager._context_onboards = {10: object(), 20: object()}

    second = manager._drain_disk_io_stats()
    assert second.onboarded_requests == 3
    assert second.onboard_failures == 1
    assert second.onboard_wait_ms == pytest.approx(250.0)
    assert second.onboards_in_flight == 2
    assert manager._iter_onboarded_requests == 0
    assert manager._iter_onboard_failures == 0
    assert manager._iter_onboard_wait_s == 0.0


@pytest.mark.parametrize(
    ("role", "owns_disk_pool_stats", "is_draft"),
    [("target", True, False), ("draft", False, True), ("cross", False, False)],
)
def test_prepare_resources_emits_periodic_disk_log(
    monkeypatch: pytest.MonkeyPatch,
    fake_clock: SimpleNamespace,
    role: str,
    owns_disk_pool_stats: bool,
    is_draft: bool,
) -> None:
    """Target, draft, and cross managers emit periodic disk logs from prepare_resources."""
    gib = 1 << 30
    manager = _manager(
        owns_disk_pool_stats=owns_disk_pool_stats,
        is_draft=is_draft,
        retained_copies=4,
    )
    if is_draft:
        manager._prepare_draft_resources = Mock()
    manager.impl.get_and_reset_disk_io_stats = Mock(
        return_value=_disk_io_sample(
            write_bytes=2 * gib,
            reserve_evicted_pages=2,
            reserve_deferred_pages=1,
            failed_pages=3,
        )
    )
    fake_clock.now = 65.0
    log = Mock()
    monkeypatch.setattr(kv_cache_manager_v2_module, "logger", log)

    batch = SimpleNamespace()
    manager.prepare_resources(batch)

    manager.impl.refresh_retention.assert_called_once_with()
    if is_draft:
        manager._prepare_draft_resources.assert_called_once_with(batch)
    manager.impl.get_and_reset_disk_io_stats.assert_called_once_with(
        include_pool_stats=owns_disk_pool_stats
    )
    line = log.info.call_args.args[0]
    if owns_disk_pool_stats:
        assert "KV cache manager v2 disk tier, last 65 s:" in line
        assert "wrote 2.00 GiB" in line
    else:
        assert f"KV cache manager v2 ({role}) disk tier, last 65 s:" in line
    assert "host reserve moved 2 pages (current deferred shortfall 1)" in line
    assert "failed 3 pages; retained copies 4" in line


@pytest.mark.parametrize("disk_tier_enabled", [True, False])
def test_get_iteration_stats_populates_disk_io_stats(disk_tier_enabled: bool) -> None:
    """get_iteration_stats attaches disk_io_stats only when a disk tier is configured."""
    manager = _manager(
        disk_tier_enabled=disk_tier_enabled,
        owns_disk_pool_stats=True,
        retained_copies=7,
    )
    manager.enable_stats = True
    manager.impl = SimpleNamespace(
        cache_tier_list=list(
            (CacheTier.GPU_MEM, CacheTier.HOST_MEM, CacheTier.DISK)
            if disk_tier_enabled
            else (CacheTier.GPU_MEM, CacheTier.HOST_MEM)
        ),
        get_and_reset_iteration_stats=lambda: {},
        get_and_reset_ssm_snapshot_iteration_stats=lambda: {},
        get_and_reset_iteration_suspend_resume_stats=lambda: (0, 0),
        get_and_reset_iteration_disk_prefetch_blocks=lambda: 0,
        get_and_reset_iteration_cached_tokens_by_level=lambda: [],
        get_and_reset_iteration_connector_cached_tokens=lambda: 0,
        get_and_reset_iteration_reused_blocks_by_level=lambda: {},
        get_and_reset_iteration_connector_reused_blocks=lambda: {},
        get_and_reset_disk_io_stats=Mock(
            return_value=_disk_io_sample(write_bytes=4096, reserve_evicted_pages=2)
        ),
    )
    manager._stats_life_cycle_metadata = lambda: {}
    manager._storage_pool_groups_by_window = lambda: {}
    manager._cold_pool_group_membership = lambda: ()
    manager._get_and_reset_iteration_peak_block_stats_by_level = lambda num_levels: [
        [None] for _ in range(num_levels)
    ]
    manager._build_pool_group_iteration_stats = lambda pool_group_id, *_args: pool_group_id

    report = manager.get_iteration_stats()

    assert isinstance(report, KVCacheV2IterationStatsReport)
    if disk_tier_enabled:
        assert isinstance(report.disk_io_stats, DiskIoIterationStats)
        assert report.disk_io_stats.write_bytes == 4096
        assert report.disk_io_stats.reserve_evicted_pages == 2
        assert report.disk_io_stats.retained_copies == 7
        manager.impl.get_and_reset_disk_io_stats.assert_called_once_with(include_pool_stats=True)
    else:
        assert report.disk_io_stats is None
        manager.impl.get_and_reset_disk_io_stats.assert_not_called()
