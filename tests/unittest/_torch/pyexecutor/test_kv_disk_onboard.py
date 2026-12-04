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
"""Onboarding of reused disk KV blocks before a context request is scheduled.

Covers KVCacheManagerV2 bookkeeping (start, poll, cancel, shutdown, resume read
check, dual-window disk I/O stats, and remote-tier compatibility), the executor
hook that gates requests with ``py_kv_onboard_pending`` before attention-DP
padding, and both ``RequestScheduler.is_request_in_schedulable_state`` and
``KVCacheV2Scheduler.schedule_request`` honoring the flag.
"""

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from test_common.llm_request_stubs import make_llm_request_mock

from tensorrt_llm._torch.pyexecutor.kv_cache import (
    kv_cache_manager_v2 as kv_cache_manager_v2_module,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BlockReusePolicy,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.kv_cache_stats import (
    DiskIoIterationStats,
    serialize_disk_io_iteration_stats,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import RequestScheduler
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    CACHE_LEVEL1,
    CacheTier,
    DiskIoError,
    DiskReadStatus,
    RemoteMemError,
)

pytestmark = pytest.mark.cpu_only


class _FakeKvCache:
    """Answers poll_disk_reads() from a script; the last status repeats."""

    def __init__(
        self,
        statuses,
        prefetch_result=True,
        prefetch_error=None,
        is_active=True,
        blocks_migrated=2,
    ):
        self.statuses = list(statuses)
        self.prefetch_result = prefetch_result
        self.prefetch_error = prefetch_error
        self.prefetch_targets = []
        self.poll_wait_args = []
        self.closed = False
        self.suspended = False
        self.is_active = is_active
        self.resume_result = True
        self.blocks_migrated = blocks_migrated

    def resume(self, stream):
        if self.resume_result:
            self.is_active = True
            self.suspended = False
        return self.resume_result

    def suspend(self):
        self.is_active = False
        self.suspended = True

    def prefetch(self, target):
        self.prefetch_targets.append(target)
        if self.prefetch_error is not None:
            raise self.prefetch_error
        return self.prefetch_result

    def poll_disk_reads(self, wait=False):
        self.poll_wait_args.append(wait)
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]

    def close(self):
        assert not self.closed
        self.closed = True


def _manager(
    *kv_caches,
    block_reuse=True,
    disk_tier_enabled=True,
    can_evict=True,
    cache_tier_list=(CacheTier.GPU_MEM, CacheTier.HOST_MEM, CacheTier.DISK),
    retained_copies=0,
):
    manager = object.__new__(KVCacheManagerV2)
    manager.enable_block_reuse = block_reuse
    manager._disk_tier_enabled = disk_tier_enabled
    manager._can_evict = can_evict
    manager._only_remote_below_gpu = False
    manager._sharing = None
    manager._defer_close_enabled = False
    manager._deferred_closes = deque()
    manager._early_freed_index_requests = set()
    manager._pending_preemption = {}
    manager._allocated_draft_lens = {}
    manager._retained_generation_allocations = {}
    manager._inflight_draft_lens = {}
    manager._request_stats_enabled_ids = set()
    manager._fresh_pages_filled = {}
    manager._disagg_receive_ready = {}
    manager._on_allocation_stream = set()
    manager._allocation_ready = {}
    manager._host_history_reservations = None
    manager._waiter_snapshot_points = None
    manager.conversation_manager = None
    manager.kv_connector_manager = None
    manager.is_draft = False
    manager.kv_cache_map = {}
    manager.index_mapper = Mock()
    manager._context_onboards = {}
    manager._iter_onboarded_requests = 0
    manager._iter_onboard_failures = 0
    manager._iter_onboard_wait_s = 0.0
    manager._disk_io_stats_window = None
    manager._disk_io_log_window = None
    manager._disk_io_log_peak_pending_write_bytes = 0
    manager._disk_io_log_start = 0.0
    manager._context_reuse_tokens = (
        lambda req, reuse_limit=None: [1, 2, 3] if reuse_limit is None else [1, 2, 3][:reuse_limit]
    )
    manager._derive_reuse_salt = lambda cache_salt: cache_salt
    manager._get_storage_statistics = lambda _level: [
        SimpleNamespace(retained_copies=retained_copies)
    ]
    cache_iter = iter(kv_caches)

    def _start_prefetch_reuse(_scope, _tokens, target):
        kv_cache = next(cache_iter)
        try:
            ok = kv_cache.prefetch(target)
        except Exception:
            kv_cache.close()
            raise
        if not ok:
            kv_cache.close()
            return (None, 0)
        return (kv_cache, kv_cache.blocks_migrated)

    manager.impl = SimpleNamespace(
        cache_tier_list=list(cache_tier_list),
        any_remote_level_failed=False,
        disk_failure_count=0,
        create_kv_cache=Mock(side_effect=list(kv_caches)),
        start_prefetch_reuse=Mock(side_effect=_start_prefetch_reuse),
        prefetch_reuse=Mock(return_value=True),
        has_disk_resident_prefix=Mock(return_value=False),
        maintain_host_reserve=Mock(return_value=0),
        clear_stats_excluded=Mock(),
        shutdown=Mock(),
    )
    return manager


def _request(request_id):
    return SimpleNamespace(
        py_request_id=request_id,
        lora_task_id=None,
        cache_salt=None,
        py_kv_onboard_pending=False,
        is_generation_only_request=False,
        is_dummy=False,
        py_connector_allocation_reported=False,
        py_served_prefix_end=0,
    )


def test_start_keeps_the_cache_open_while_reads_are_pending():
    kv_cache = _FakeKvCache([DiskReadStatus.PENDING])
    manager = _manager(kv_cache)
    assert manager.start_context_onboard(_request(7))
    assert kv_cache.prefetch_targets == [CACHE_LEVEL1]
    assert not kv_cache.closed
    assert manager.num_context_onboards == 1
    # A second start for the same request does not match again.
    assert not manager.start_context_onboard(_request(7))
    assert manager.impl.start_prefetch_reuse.call_count == 1


@pytest.mark.parametrize(
    ("statuses", "prefetch_result", "blocks_migrated", "expected_ok", "expected_failures"),
    [
        ([DiskReadStatus.OK], True, 0, 0, 0),  # Nothing matched on disk.
        ([DiskReadStatus.OK], True, 2, 1, 0),  # Disk reads completed before first poll.
        ([DiskReadStatus.PENDING], False, 0, 0, 0),  # The host tier could not take the blocks.
        ([DiskReadStatus.FAILED], True, 2, 0, 1),  # Immediate disk read failure.
    ],
)
def test_start_closes_the_cache_when_there_is_nothing_to_wait_for(
    statuses, prefetch_result, blocks_migrated, expected_ok, expected_failures
):
    kv_cache = _FakeKvCache(statuses, prefetch_result, blocks_migrated=blocks_migrated)
    manager = _manager(kv_cache)
    assert not manager.start_context_onboard(_request(7))
    assert kv_cache.closed
    assert manager.num_context_onboards == 0
    assert manager._iter_onboarded_requests == expected_ok
    assert manager._iter_onboard_failures == expected_failures


@pytest.mark.parametrize(
    ("block_reuse", "disk_tier_enabled", "can_evict"),
    [
        (False, True, True),
        (True, False, True),
        (True, True, False),
    ],
)
def test_start_is_a_no_op_when_preconditions_are_not_met(block_reuse, disk_tier_enabled, can_evict):
    manager = _manager(
        block_reuse=block_reuse,
        disk_tier_enabled=disk_tier_enabled,
        can_evict=can_evict,
    )
    assert not manager.start_context_onboard(_request(7))
    manager.impl.start_prefetch_reuse.assert_not_called()


def test_start_handles_remote_mem_error_and_closes_transient_cache():
    kv_cache = _FakeKvCache(
        [DiskReadStatus.PENDING], prefetch_error=RemoteMemError("remote donor lost")
    )
    manager = _manager(kv_cache)
    assert not manager.start_context_onboard(_request(7))
    assert kv_cache.closed
    assert manager.num_context_onboards == 0


def test_prefetch_for_context_tokens_preserves_remote_mem_error_recovery():
    manager = _manager(
        disk_tier_enabled=False,
        cache_tier_list=(CacheTier.GPU_MEM, CacheTier.HOST_MEM, CacheTier.REMOTE),
    )
    manager.impl.prefetch_reuse = Mock(side_effect=[RemoteMemError("remote level failed"), True])
    assert manager.prefetch_for_context_tokens([_request(1), _request(2)]) is False
    assert manager.impl.prefetch_reuse.call_count == 2


@pytest.mark.parametrize("final_status", [DiskReadStatus.OK, DiskReadStatus.FAILED])
def test_poll_reports_each_request_once_and_closes_its_cache(final_status):
    kv_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.PENDING, final_status])
    manager = _manager(kv_cache)
    request = _request(7)
    assert manager.start_context_onboard(request)
    assert manager.poll_context_onboards() == []
    assert not kv_cache.closed
    assert manager.poll_context_onboards() == [request]
    assert kv_cache.closed
    assert manager.num_context_onboards == 0
    assert manager.poll_context_onboards() == []
    assert manager._iter_onboarded_requests == (1 if final_status == DiskReadStatus.OK else 0)
    assert manager._iter_onboard_failures == (1 if final_status == DiskReadStatus.FAILED else 0)


def test_check_resumed_disk_reads_waits_on_pending():
    ok_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    KVCacheManagerV2._check_resumed_disk_reads(1, ok_cache)
    assert ok_cache.poll_wait_args == [False, True]


def test_try_allocate_generation_rejects_failed_resumed_disk_read():
    """Resuming a suspended generation cache routes DiskIoError through lost-KV handling."""
    failed_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.FAILED], is_active=False)
    manager = _manager()
    manager._stream = SimpleNamespace(cuda_stream=0)
    manager._restore_page_index_bufs = Mock()
    manager.kv_cache_map[5] = failed_cache

    with pytest.raises(DiskIoError, match="disk read failed for request 5"):
        manager.try_allocate_generation(_request(5))
    assert failed_cache.poll_wait_args == [False, True]
    assert failed_cache.suspended is True
    assert failed_cache.is_active is False
    manager._restore_page_index_bufs.assert_not_called()

    # KVCacheV2Scheduler._try_allocate_generation must catch DiskIoError into _lost_kv_error
    # instead of letting it escape the scheduling loop.
    failed_cache_2 = _FakeKvCache([DiskReadStatus.FAILED], is_active=False)
    manager.kv_cache_map[6] = failed_cache_2
    scheduler = KVCacheV2Scheduler.__new__(KVCacheV2Scheduler)
    scheduler.kv_cache_manager = manager
    scheduler._joint_draft_manager = None
    scheduler._lost_kv_error = None
    assert scheduler._try_allocate_generation(_request(6)) is False
    assert isinstance(scheduler._lost_kv_error, DiskIoError)
    assert "disk read failed for request 6" in str(scheduler._lost_kv_error)


def test_scheduler_draft_disk_io_error_reverts_target_and_records_lost_kv():
    """A DiskIoError in a separate draft pool must revert target growth and set _lost_kv_error."""
    target_mgr = Mock()
    target_mgr.try_allocate_generation.return_value = True
    draft_mgr = Mock()
    draft_mgr.try_allocate_generation.side_effect = DiskIoError("draft disk read failed")
    scheduler = KVCacheV2Scheduler.__new__(KVCacheV2Scheduler)
    scheduler.kv_cache_manager = target_mgr
    scheduler._joint_draft_manager = draft_mgr
    scheduler._lost_kv_error = None
    req = _request(9)
    assert scheduler._try_allocate_generation(req) is False
    assert isinstance(scheduler._lost_kv_error, DiskIoError)
    target_mgr.revert_allocate_generation.assert_called_once_with(req)


def test_cancel_free_and_shutdown_close_pending_onboard_caches():
    kv_cache_1 = _FakeKvCache([DiskReadStatus.PENDING])
    kv_cache_2 = _FakeKvCache([DiskReadStatus.PENDING])
    kv_cache_3 = _FakeKvCache([DiskReadStatus.PENDING])
    manager = _manager(kv_cache_1, kv_cache_2, kv_cache_3)
    req1, req2, req3 = _request(1), _request(2), _request(3)

    assert manager.start_context_onboard(req1)
    req1.py_kv_onboard_pending = True
    assert manager.start_context_onboard(req2)
    req2.py_kv_onboard_pending = True
    assert manager.start_context_onboard(req3)
    req3.py_kv_onboard_pending = True

    manager.cancel_context_onboard(1)
    assert kv_cache_1.closed
    assert not req1.py_kv_onboard_pending
    manager.cancel_context_onboard(1)
    manager.cancel_context_onboard(99)

    manager.free_resources(req2)
    assert kv_cache_2.closed
    assert not req2.py_kv_onboard_pending
    assert manager.num_context_onboards == 1

    # Shutdown closes remaining onboard caches before impl.shutdown().
    closed_before_shutdown = []
    manager.impl.shutdown.side_effect = lambda: closed_before_shutdown.append(kv_cache_3.closed)
    manager._shutdown_caches()
    assert closed_before_shutdown == [True]
    assert kv_cache_3.closed
    assert not req3.py_kv_onboard_pending
    assert manager.num_context_onboards == 0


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


def _disk_io_sample(**counters):
    return SimpleNamespace(**{**dict.fromkeys(_DISK_IO_FIELDS, 0), **counters})


def test_disk_io_counters_reach_both_iteration_stats_and_periodic_log(monkeypatch):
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
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(
        kv_cache_manager_v2_module, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    log = Mock()
    monkeypatch.setattr(kv_cache_manager_v2_module, "logger", log)
    manager._disk_io_log_start = 100.0

    # Inside the 60s interval, the periodic logger neither drains nor logs.
    clock.now = 159.0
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
    clock.now = 161.0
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


@pytest.mark.parametrize(
    ("enable_attention_dp", "tp_size", "pp_size", "cp_size", "expected"),
    [
        (True, 4, 1, 1, True),
        (False, 1, 1, 1, True),
        (False, 2, 1, 1, False),
        (True, 4, 2, 1, False),
        (True, 4, 1, 2, False),
    ],
)
def test_gating_needs_each_rank_to_schedule_its_own_requests(
    enable_attention_dp, tp_size, pp_size, cp_size, expected
):
    manager = object.__new__(KVCacheManagerV2)
    manager.mapping = SimpleNamespace(
        enable_attention_dp=enable_attention_dp,
        tp_size=tp_size,
        pp_size=pp_size,
        cp_size=cp_size,
        has_pp=lambda: pp_size > 1,
        has_cp=lambda: cp_size > 1,
        has_tp=lambda: tp_size > 1,
        tp_group_shares_requests=not enable_attention_dp,
    )
    assert manager.can_gate_context_onboards is expected


class _OnboardingKvManager:
    """Stands in for KVCacheManagerV2: requests in ``on_disk`` onboard until finish()."""

    def __init__(self, on_disk, limit=1, can_gate=True, disk_tier_enabled=True):
        self.enable_block_reuse = True
        self._disk_tier_enabled = disk_tier_enabled
        self.disk_prefetch_num_reqs = limit
        self.can_gate_context_onboards = can_gate
        self.kv_cache_map = {}
        self.on_disk = set(on_disk)
        self.onboarding = {}
        self.probed = []
        self.disk_checked = []
        self._finished = []
        self.prefetch_calls = []

    @property
    def num_context_onboards(self):
        return len(self.onboarding)

    def has_disk_resident_prefix(self, request):
        self.disk_checked.append(request.py_request_id)
        return request.py_request_id in self.on_disk

    def start_context_onboard(self, request):
        self.probed.append(request.py_request_id)
        if request.py_request_id not in self.on_disk:
            return False
        self.onboarding[request.py_request_id] = request
        return True

    def poll_context_onboards(self):
        finished, self._finished = self._finished, []
        return finished

    def finish(self, request_id):
        self._finished.append(self.onboarding.pop(request_id))

    def prefetch_for_context_tokens(self, requests):
        self.prefetch_calls.append([r.py_request_id for r in requests])
        return True


def _context_request(request_id, **overrides):
    fields = dict(
        py_request_id=request_id,
        is_first_context_chunk=True,
        is_dummy=False,
        is_disagg_generation_init_state=False,
        py_kv_onboard_pending=False,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _executor(kv_cache_manager, requests):
    return SimpleNamespace(
        _is_kv_manager_v2=True,
        kv_cache_manager=kv_cache_manager,
        active_requests=requests,
        _prefetched_request_ids=set(),
    )


def test_executor_gates_disk_hits_when_budget_full_and_releases_non_disk():
    kv_manager = _OnboardingKvManager(on_disk={1, 3}, limit=1)
    requests = [_context_request(i) for i in (1, 2, 3)]
    executor = _executor(kv_manager, requests)

    PyExecutor._prefetch_for_context_requests(executor)
    assert kv_manager.probed == [1]
    assert kv_manager.disk_checked == [1, 2, 3]
    # Request 2 has no disk prefix so it can be scheduled immediately; request 3 has disk blocks
    # so it stays gated for an onboarding slot rather than falling into a sync Disk->GPU resume.
    assert [r.py_kv_onboard_pending for r in requests] == [True, False, True]

    # Still reading: nothing new starts, nobody is released, and held request 3 is not re-probed.
    PyExecutor._prefetch_for_context_requests(executor)
    assert kv_manager.probed == [1]
    assert kv_manager.disk_checked == [1, 2, 3]
    assert [r.py_kv_onboard_pending for r in requests] == [True, False, True]

    kv_manager.finish(1)
    PyExecutor._prefetch_for_context_requests(executor)
    assert kv_manager.probed == [1, 3]
    assert [r.py_kv_onboard_pending for r in requests] == [False, False, True]

    kv_manager.finish(3)
    PyExecutor._prefetch_for_context_requests(executor)
    assert [r.py_kv_onboard_pending for r in requests] == [False, False, False]


def test_executor_releases_held_request_when_shared_prefix_already_onboarded():
    kv_manager = _OnboardingKvManager(on_disk={1, 2}, limit=1)
    requests = [_context_request(1), _context_request(2)]
    executor = _executor(kv_manager, requests)

    PyExecutor._prefetch_for_context_requests(executor)
    assert [r.py_kv_onboard_pending for r in requests] == [True, True]

    # Request 1 finishes and brought request 2's shared prefix into host memory as well.
    kv_manager.on_disk.discard(2)
    kv_manager.finish(1)
    PyExecutor._prefetch_for_context_requests(executor)
    assert kv_manager.probed == [1, 2]
    assert [r.py_kv_onboard_pending for r in requests] == [False, False]


def test_executor_uses_deterministic_prefetch_on_lockstep_ranks():
    """Lock-step ranks (can_gate=False) use deterministic prefetch_for_context_tokens without gating."""
    kv_manager = _OnboardingKvManager(on_disk={1}, can_gate=False)
    request = _context_request(1)
    PyExecutor._prefetch_for_context_requests(_executor(kv_manager, [request]))
    assert kv_manager.prefetch_calls == [[1]]
    assert kv_manager.probed == []
    assert not request.py_kv_onboard_pending


def test_executor_falls_back_to_remote_prefetch_without_disk_tier():
    kv_manager = _OnboardingKvManager(on_disk={1, 2, 3}, limit=2, disk_tier_enabled=False)
    requests = [
        _context_request(1, is_disagg_generation_init_state=True),
        _context_request(2),
        _context_request(3),
    ]
    PyExecutor._prefetch_for_context_requests(_executor(kv_manager, requests))
    assert kv_manager.prefetch_calls == [[1, 2]]
    assert kv_manager.probed == []
    assert [r.py_kv_onboard_pending for r in requests] == [False, False, False]


def test_executor_skips_requests_that_cannot_onboard():
    kv_manager = _OnboardingKvManager(on_disk={1, 2, 3, 4, 5}, limit=8)
    kv_manager.kv_cache_map[4] = object()
    requests = [
        _context_request(1, is_first_context_chunk=False),
        _context_request(2, is_dummy=True),
        _context_request(3, is_disagg_generation_init_state=True),
        _context_request(4),
        _context_request(5),
    ]
    PyExecutor._prefetch_for_context_requests(_executor(kv_manager, requests))
    # Request 3 (gen-init) is staged unheld while budget remains; request 5 is gated.
    assert kv_manager.probed == [3, 5]
    assert [r.py_kv_onboard_pending for r in requests] == [False, False, False, False, True]


def test_executor_onboarding_is_off_with_a_zero_limit():
    kv_manager = _OnboardingKvManager(on_disk={1}, limit=0)
    kv_manager.poll_context_onboards = Mock()
    PyExecutor._prefetch_for_context_requests(_executor(kv_manager, [_context_request(1)]))
    kv_manager.poll_context_onboards.assert_not_called()
    assert kv_manager.probed == []


def test_prepare_and_schedule_batch_prefetches_before_adp_dummy_padding():
    """ADP dummy padding must run after onboarding marks pending requests unschedulable."""

    class _StopAfterPad(Exception):
        pass

    order = []
    request = _context_request(1)

    def prefetch():
        order.append("prefetch")
        request.py_kv_onboard_pending = True

    def pad():
        order.append(("pad", request.py_kv_onboard_pending))
        raise _StopAfterPad()

    stub = SimpleNamespace(
        _release_unused_connector_reservations=Mock(),
        _poll_encoder_steps=Mock(),
        _fetch_and_activate_new_requests=Mock(return_value=[request]),
        should_stop_processing=False,
        _handle_control_request=Mock(),
        disagg=SimpleNamespace(
            start_deferred_gen_receives=Mock(),
            prepare_context_schedulable=Mock(),
            poll_gen_transfers=Mock(),
            needs_post_poll_gen_cancellation=False,
            check_transfer_timeouts=Mock(),
        ),
        _progress_context_cancellations=lambda reqs: reqs,
        _cancel_waiting_disagg_requests=lambda reqs: reqs,
        _activate_completed_remote_tails=Mock(),
        _sweep_transfer_held_failures=Mock(),
        _finish_gen_requests_ended_by_first_token=Mock(),
        _init_iter_stats_if_sampled=Mock(return_value=None),
        _prefetch_for_context_requests=prefetch,
        _pad_attention_dp_dummy_request=pad,
    )

    with pytest.raises(_StopAfterPad):
        PyExecutor._prepare_and_schedule_batch(stub)

    assert order == ["prefetch", ("pad", True)]


def test_maintain_kv_disk_tier_runs_only_when_disk_tier_enabled():
    enabled_mgr = Mock(_disk_tier_enabled=True)
    PyExecutor._maintain_kv_disk_tier(
        SimpleNamespace(_is_kv_manager_v2=True, kv_cache_manager=enabled_mgr)
    )
    enabled_mgr.maintain_host_reserve.assert_called_once_with()
    enabled_mgr._maybe_log_disk_io.assert_called_once_with()

    disabled_mgr = Mock(_disk_tier_enabled=False)
    PyExecutor._maintain_kv_disk_tier(
        SimpleNamespace(_is_kv_manager_v2=True, kv_cache_manager=disabled_mgr)
    )
    disabled_mgr.maintain_host_reserve.assert_not_called()

    # Plain Mock without explicit True must not trigger maintenance.
    unconfigured_mgr = Mock()
    PyExecutor._maintain_kv_disk_tier(
        SimpleNamespace(_is_kv_manager_v2=True, kv_cache_manager=unconfigured_mgr)
    )
    unconfigured_mgr.maintain_host_reserve.assert_not_called()


def test_scheduler_base_leaves_onboarding_requests_out():
    scheduler = SimpleNamespace(
        scheduling_state_range=(
            LlmRequestState.CONTEXT_INIT,
            LlmRequestState.GENERATION_TO_COMPLETE,
        )
    )
    request = SimpleNamespace(
        state=LlmRequestState.CONTEXT_INIT,
        state_value=LlmRequestState.CONTEXT_INIT.value,
        is_context_init_state=True,
        py_kv_onboard_pending=True,
    )
    assert not RequestScheduler.is_request_in_schedulable_state(scheduler, request)
    request.py_kv_onboard_pending = False
    assert RequestScheduler.is_request_in_schedulable_state(scheduler, request)
    # An object that answers every attribute name is not mistaken for a gated request.
    assert RequestScheduler.is_request_in_schedulable_state(
        scheduler, Mock(state=request.state, state_value=request.state_value)
    )


def _make_v2_scheduler_and_mgr(
    *, recover_lost_kv_per_rank: bool = True, disk_tier_enabled: bool = False
):
    mgr = Mock()
    mgr.kv_connector_manager = None
    mgr.tokens_per_block = 64
    mgr.block_reuse_policy = BlockReusePolicy.ALL_REUSABLE
    mgr.enable_partial_reuse = True
    mgr.enable_joint_kv_cache_reuse = False
    mgr.enable_block_reuse = True
    mgr.num_extra_kv_tokens = 0
    mgr._spec_recompute_tail = 0
    mgr.is_draft = False
    mgr.context_replay_tokens.return_value = None
    mgr.can_evict = True
    mgr._has_cp_helix = False
    mgr.inforward_snapshot_rows = 0
    mgr.is_vswa = False
    mgr.probe_first_new_block_key.return_value = None
    mgr.can_share_inflight_prefix = False
    mgr.kv_cache_map = {}
    mgr.prepare_context.return_value = True
    mgr.resize_context.return_value = True
    mgr.try_allocate_generation.return_value = True
    mgr.has_cache_tier_below_gpu = True
    mgr.has_pending_preemption.return_value = False
    mgr.flush_deferred_closes.return_value = False
    mgr.any_remote_level_failed = False
    mgr.has_remote_cache_level = False
    mgr._disk_tier_enabled = disk_tier_enabled
    mgr.impl = SimpleNamespace(disk_failure_count=0)

    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2",
        new=type(mgr),
    ):
        sched = KVCacheV2Scheduler(
            max_batch_size=8,
            max_num_tokens=1024,
            kv_cache_manager=mgr,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            recover_lost_kv_per_rank=recover_lost_kv_per_rank,
        )
    return sched, mgr


def _make_v2_ctx_request(request_id: int, *, onboard_pending: bool = False) -> Mock:
    req = make_llm_request_mock()
    req.py_csa2_remote_tail_mode = None
    req.request_id = request_id
    req.py_request_id = request_id
    req.state = LlmRequestState.CONTEXT_INIT
    req.state_value = LlmRequestState.CONTEXT_INIT.value
    req.context_remaining_length = 64
    req.prompt_len = 64
    req.context_current_position = 0
    req.py_served_prefix_end = 0
    req.expect_snapshot_points = []
    req.num_draft_tokens = 0
    req.has_draft_tokens = False
    req.py_draft_tokens = []
    req.is_first_context_chunk = True
    req.is_last_context_chunk = True
    req.context_chunk_size = 0
    req.lora_task_id = None
    req.is_context_init_state = True
    req.is_generation_in_progress_state = False
    req.is_generation_to_complete_state = False
    req.is_context_only_request = False
    req.encoder_output_len = None
    req.py_encoder_output_ready_event = None
    req.py_skip_cross_kv_projection = False
    req.py_ctx_sched_since_iter = None
    req.py_kv_onboard_pending = onboard_pending
    return req


def test_v2_scheduler_skips_onboarding_context_and_admits_when_ready():
    """Regression test: KVCacheV2Scheduler.schedule_request must honor py_kv_onboard_pending."""
    sched, mgr = _make_v2_scheduler_and_mgr()
    onboarding_req = _make_v2_ctx_request(1, onboard_pending=True)
    ready_req = _make_v2_ctx_request(2, onboard_pending=False)

    out = sched.schedule_request([onboarding_req, ready_req], set())
    assert [r.py_request_id for r in out.context_requests] == [2]
    assert out.failed_requests == []
    mgr.prepare_context.assert_called_once_with(ready_req)

    # Once onboarding completes, the previously gated request is admitted normally.
    onboarding_req.py_kv_onboard_pending = False
    mgr.prepare_context.reset_mock()
    out = sched.schedule_request([onboarding_req], set())
    assert [r.py_request_id for r in out.context_requests] == [1]
    mgr.prepare_context.assert_called_once_with(onboarding_req)


def test_v2_scheduler_all_onboarding_does_not_trip_deadlock_detector():
    """Waiting solely on disk onboarding must not trigger deadlock failure."""
    sched, mgr = _make_v2_scheduler_and_mgr()
    onboarding_req = _make_v2_ctx_request(1, onboard_pending=True)

    for _ in range(sched._DEADLOCK_STALL_ITERS + 5):
        out = sched.schedule_request([onboarding_req], set())
        assert out.context_requests == []
        assert out.failed_requests == []
    mgr.prepare_context.assert_not_called()
    assert sched._stalled_schedules == 0


def test_lockstep_scheduler_raises_disk_io_error_when_disk_failure_count_advances():
    """On lock-step ranks, a rank-local disk failure settled between passes stops the scheduler."""
    sched, mgr = _make_v2_scheduler_and_mgr(recover_lost_kv_per_rank=False, disk_tier_enabled=True)
    out = sched.schedule_request([], set())
    assert out.context_requests == []
    mgr.impl.disk_failure_count = 1
    with pytest.raises(DiskIoError, match="disk KV cache transfer failed"):
        sched.schedule_request([], set())


def test_rebalance_cancels_onboards_catches_disk_io_error_and_reraises_on_lockstep():
    """Pool rebalance cancels onboards, discards prefetch ids, catches DiskIoError (re-raising on lock-step)."""
    req_paused = _request(1)
    req_pending = _request(2)
    req_pending.py_kv_onboard_pending = True

    mgr = Mock()
    mgr._disk_tier_enabled = True
    mgr._lock_step_disk_io = False
    mgr.cancel_all_context_onboards.return_value = [req_pending]
    mgr.is_request_active.side_effect = lambda rid: rid == 1
    mgr.resume_request.side_effect = DiskIoError("rebalance disk read failed")
    mgr.impl = SimpleNamespace(adjust=Mock(side_effect=DiskIoError("held failed page")))

    executor = SimpleNamespace(
        kv_cache_manager=mgr,
        _defer_generation_only_release=False,
        active_requests=[req_paused, req_pending],
        _prefetched_request_ids={req_pending.py_request_id},
        _suspend_padding_dummies_for_rebalance=Mock(return_value=[]),
        _resume_padding_dummies_after_rebalance=Mock(),
        _read_kv_cache_capacity=Mock(return_value=16),
        _kv_cache_capacity=0,
    )
    PyExecutor._rebalance_kv_pools_now(executor)
    mgr.cancel_all_context_onboards.assert_called_once_with()
    assert req_pending.py_kv_onboard_pending is False
    assert req_pending.py_request_id not in executor._prefetched_request_ids
    mgr.impl.adjust.assert_called_once_with()
    mgr.resume_request.assert_called_once_with(req_paused)

    # On lock-step ranks, adjust() DiskIoError must propagate to stop the executor.
    mgr._lock_step_disk_io = True
    mgr.impl.adjust.reset_mock()
    with pytest.raises(DiskIoError, match="held failed page"):
        PyExecutor._rebalance_kv_pools_now(executor)


def test_secondary_manager_does_not_drain_pool_stats_and_preserves_page_window():
    """Cross/draft managers with _owns_disk_pool_stats=False never drain process-wide pool counters."""
    manager = _manager()
    manager._owns_disk_pool_stats = False
    manager.is_draft = False
    manager._disk_io_log_start = 0.0
    sample_a = SimpleNamespace(
        read_bytes=0,
        write_bytes=0,
        required_write_bytes=0,
        background_write_bytes=0,
        read_ops=0,
        write_ops=0,
        read_errors=0,
        write_errors=0,
        busy_time_ns=0,
        queue_depth=0,
        pending_write_bytes=0,
        reserve_evicted_pages=2,
        reserve_deferred_pages=1,
        failed_pages=3,
    )
    sample_b = SimpleNamespace(
        read_bytes=0,
        write_bytes=0,
        required_write_bytes=0,
        background_write_bytes=0,
        read_ops=0,
        write_ops=0,
        read_errors=0,
        write_errors=0,
        busy_time_ns=0,
        queue_depth=0,
        pending_write_bytes=0,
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


def test_disk_host_reserve_fraction_policy():
    """Enable host reserve only when explicitly opted in with async disk I/O and non-lock-step ranks."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        _disk_host_reserve_fraction,
    )

    cfg_default = SimpleNamespace(
        disk_io_threads=8, disk_write_through=False, disk_host_reserve_fraction=0.0
    )
    assert _disk_host_reserve_fraction(cfg_default, 1 << 30) == 0.0

    cfg_opt_in = SimpleNamespace(
        disk_io_threads=8, disk_write_through=False, disk_host_reserve_fraction=0.1
    )
    assert _disk_host_reserve_fraction(cfg_opt_in, 1 << 30) == 0.1
    assert _disk_host_reserve_fraction(cfg_opt_in, 0) == 0.0
    assert _disk_host_reserve_fraction(cfg_opt_in, 1 << 30, lock_step_disk_io=True) == 0.0

    cfg_wt = SimpleNamespace(
        disk_io_threads=8, disk_write_through=True, disk_host_reserve_fraction=0.1
    )
    assert _disk_host_reserve_fraction(cfg_wt, 1 << 30) == 0.0

    cfg_sync = SimpleNamespace(
        disk_io_threads=0, disk_write_through=False, disk_host_reserve_fraction=0.1
    )
    assert _disk_host_reserve_fraction(cfg_sync, 1 << 30) == 0.0


def test_zero_claim_limit_skips_disk_probe_and_onboard():
    """A zero reuse claim limit must not probe or onboard disk-resident prefixes."""
    kv_cache = _FakeKvCache([DiskReadStatus.PENDING])
    manager = _manager(kv_cache)
    manager.impl.has_disk_resident_prefix.return_value = True
    manager.context_reuse_claim_limit = lambda _req: 0
    req = _request(11)

    assert not manager.has_disk_resident_prefix(req)
    assert not manager.start_context_onboard(req)
    manager.impl.has_disk_resident_prefix.assert_not_called()
    manager.impl.create_kv_cache.assert_not_called()
    assert manager.num_context_onboards == 0


def test_pace_idle_for_disk_onboards(monkeypatch):
    """Idle pacing sleeps only when disagg did not sleep and disk onboards are in flight."""
    slept_calls: list[float] = []
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.time.sleep",
        lambda sec: slept_calls.append(sec),
    )

    mgr = SimpleNamespace(_disk_tier_enabled=True, num_context_onboards=1)
    exe = SimpleNamespace(_is_kv_manager_v2=True, kv_cache_manager=mgr)

    PyExecutor._pace_idle_for_disk_onboards(exe, slept=False)
    assert slept_calls == [0.001]

    # Already paced by disagg.pace_idle(), or no in-flight onboards: must not sleep again.
    PyExecutor._pace_idle_for_disk_onboards(exe, slept=True)
    mgr.num_context_onboards = 0
    PyExecutor._pace_idle_for_disk_onboards(exe, slept=False)
    assert slept_calls == [0.001]
