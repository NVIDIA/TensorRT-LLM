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
"""Onboarding of reused disk KV blocks before context scheduling.

Covers KVCacheManagerV2 onboarding bookkeeping (start, poll, cancel, shutdown,
resume read check, dynamic onboard byte budget, and remote-tier compatibility),
the PyExecutor hook that gates requests with ``py_kv_onboard_pending`` before
attention-DP padding, and scheduler gating and DiskIoError recovery.
"""

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from test_common.llm_request_stubs import make_llm_request_mock

from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BlockReusePolicy,
    ContextOnboardStatus,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import RequestScheduler
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
    BudgetTracker,
    KVCacheV2Scheduler,
    ScheduleAction,
)
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextSchedulingPolicy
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
        self.close_calls = 0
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

    def discard_pending_stats(self):
        pass

    def close(self):
        assert not self.closed
        self.closed = True
        self.close_calls += 1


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


def _manager(
    *kv_caches,
    block_reuse=True,
    disk_tier_enabled=True,
    can_evict=True,
    cache_tier_list=(CacheTier.GPU_MEM, CacheTier.HOST_MEM, CacheTier.DISK),
    retained_copies=0,
    prefetch_limit=2,
    can_gate=True,
):
    manager = object.__new__(KVCacheManagerV2)
    manager.enable_block_reuse = block_reuse
    manager._disk_tier_enabled = disk_tier_enabled
    manager._has_host_cache_tier = CacheTier.HOST_MEM in cache_tier_list
    manager._can_evict = can_evict
    manager._completion_waiter = None
    manager._completion_waiter_seq = None
    manager.get_cache_bytes_per_token = lambda: 0
    manager.mapping = SimpleNamespace(
        enable_attention_dp=False,
        tp_size=1 if can_gate else 2,
        pp_size=1,
        cp_size=1,
        has_pp=lambda: False,
        has_cp=lambda: False,
        has_tp=lambda: not can_gate,
        tp_group_shares_requests=not can_gate,
    )
    manager.disk_prefetch_num_reqs = prefetch_limit
    manager._only_remote_below_gpu = False
    manager._sharing = None
    manager._defer_close_enabled = False
    manager._deferred_closes = deque()
    manager._early_freed_index_requests = set()
    manager._pending_preemption = {}
    manager._pending_alignment_forfeits = {}
    manager._mixed_precision_low_prefix_len = {}
    manager._reserves_completion = False
    manager._reserves_disagg_completion = False
    manager._keep_growth_block = False
    manager._prefix_windows = None
    manager._defer_decode_resize_flag = False
    manager._logical_cap = {}
    manager._cpp_cap = {}
    manager._prealloc_floor_cpp = {}
    manager._next_swa_sync_hist = {}
    manager._deferred_hist_len = {}
    manager._disagg_prealloc_credit = {}
    manager._disagg_prealloc_inflight_used = {}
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
    manager.event_manager = None
    manager.is_draft = False
    manager.kv_cache_map = {}
    manager.index_mapper = Mock()
    manager._context_onboards = {}
    manager._ready_context_onboards = {}
    manager._onboard_bypass_request_ids = set()
    manager._ready_onboard_evictions = 0
    manager._protected_ready_onboard_req_id = None
    manager._failed_protected_onboard_ids = set()
    manager._iter_onboarded_requests = 0
    manager._iter_onboard_failures = 0
    manager._iter_onboard_wait_s = 0.0
    manager._context_reuse_tokens = (
        lambda req, reuse_limit=None: [1, 2, 3] if reuse_limit is None else [1, 2, 3][:reuse_limit]
    )
    manager._derive_reuse_salt = lambda cache_salt: cache_salt
    manager._get_storage_statistics = lambda _level: [
        SimpleNamespace(retained_copies=retained_copies)
    ]
    manager.flush_deferred_closes = Mock()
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
        clear_reusable_blocks=Mock(),
        get_and_reset_disk_io_stats=Mock(return_value=_disk_io_sample()),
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
    (
        "statuses",
        "prefetch_result",
        "blocks_migrated",
        "expected_status",
        "expected_ready",
        "expected_ok",
        "expected_failures",
    ),
    [
        ([DiskReadStatus.OK], True, 0, ContextOnboardStatus.NO_DISK_WORK, 0, 0, 0),
        ([DiskReadStatus.OK], True, 2, ContextOnboardStatus.NO_DISK_WORK, 1, 1, 0),
        ([DiskReadStatus.PENDING], False, 0, ContextOnboardStatus.NO_DISK_WORK, 0, 0, 0),
        ([DiskReadStatus.FAILED], True, 2, ContextOnboardStatus.NO_DISK_WORK, 0, 0, 1),
    ],
)
def test_start_closes_or_holds_ready_when_there_is_nothing_to_wait_for(
    statuses,
    prefetch_result,
    blocks_migrated,
    expected_status,
    expected_ready,
    expected_ok,
    expected_failures,
):
    kv_cache = _FakeKvCache(statuses, prefetch_result, blocks_migrated=blocks_migrated)
    manager = _manager(kv_cache)
    assert manager.try_start_context_onboard(_request(7)) is expected_status
    assert manager.is_context_onboard_bypassed(7) is (not prefetch_result)
    assert manager.num_context_onboards == 0
    assert manager.num_ready_context_onboards == expected_ready
    if expected_ready:
        assert not kv_cache.closed
        manager.release_ready_context_onboard(7)
    assert kv_cache.closed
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
def test_poll_reports_each_request_once_and_holds_ok_until_consumed(final_status):
    kv_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.PENDING, final_status])
    manager = _manager(kv_cache)
    request = _request(7)
    assert manager.start_context_onboard(request)
    assert manager.poll_context_onboards() == []
    assert not kv_cache.closed
    assert manager.poll_context_onboards() == [request]
    assert manager.num_context_onboards == 0
    if final_status == DiskReadStatus.FAILED:
        assert kv_cache.closed
        assert manager.num_ready_context_onboards == 0
    else:
        assert not kv_cache.closed
        assert manager.num_ready_context_onboards == 1
        assert manager.is_context_onboard_ready(7)
        manager.release_ready_context_onboard(7)
        assert kv_cache.closed
        assert manager.num_ready_context_onboards == 0
    assert manager.poll_context_onboards() == []
    assert manager._iter_onboarded_requests == (1 if final_status == DiskReadStatus.OK else 0)
    assert manager._iter_onboard_failures == (1 if final_status == DiskReadStatus.FAILED else 0)


def test_check_resumed_disk_reads_waits_on_pending():
    ok_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    KVCacheManagerV2._check_resumed_disk_reads(1, ok_cache)
    assert ok_cache.poll_wait_args == [False, True]


def test_try_allocate_generation_rejects_failed_resumed_disk_read():
    """Verify that resuming a failed disk read routes DiskIoError into lost-KV handling."""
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

    # KVCacheV2Scheduler._try_allocate_generation must catch DiskIoError into _lost_kv_error.
    failed_cache_2 = _FakeKvCache([DiskReadStatus.FAILED], is_active=False)
    manager.kv_cache_map[6] = failed_cache_2
    scheduler = KVCacheV2Scheduler.__new__(KVCacheV2Scheduler)
    scheduler.kv_cache_manager = manager
    scheduler.draft_kv_cache_manager = None
    scheduler._joint_draft_manager = None
    scheduler._lost_kv_error = None
    assert scheduler._try_allocate_generation(_request(6)) is False
    assert isinstance(scheduler._lost_kv_error, DiskIoError)
    assert "disk read failed for request 6" in str(scheduler._lost_kv_error)


def test_resume_request_handles_failed_and_ok_disk_reads():
    """Verify resume_request checks resumed disk reads through _resume_and_restore."""
    failed_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.FAILED], is_active=False)
    ok_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK], is_active=False)
    manager = _manager()
    manager._stream = SimpleNamespace(cuda_stream=0)
    manager._restore_page_index_bufs = Mock()
    manager.kv_cache_map[15] = failed_cache
    manager.kv_cache_map[16] = ok_cache

    with pytest.raises(DiskIoError, match="disk read failed for request 15"):
        manager.resume_request(_request(15))
    assert failed_cache.poll_wait_args == [False, True]
    assert failed_cache.suspended is True
    assert failed_cache.is_active is False
    manager._restore_page_index_bufs.assert_not_called()

    assert manager.resume_request(_request(16)) is True
    assert ok_cache.poll_wait_args == [False, True]
    assert ok_cache.suspended is False
    assert ok_cache.is_active is True
    manager._restore_page_index_bufs.assert_called_once_with(16, ok_cache)


def test_scheduler_draft_disk_io_error_reverts_target_and_records_lost_kv():
    """Verify that a draft DiskIoError reverts target growth and sets _lost_kv_error."""
    target_mgr = Mock()
    target_mgr.try_allocate_generation.return_value = True
    target_mgr.is_request_active.return_value = True
    draft_mgr = Mock()
    draft_mgr.try_allocate_generation.side_effect = DiskIoError("draft disk read failed")
    scheduler = KVCacheV2Scheduler.__new__(KVCacheV2Scheduler)
    scheduler.kv_cache_manager = target_mgr
    scheduler.draft_kv_cache_manager = draft_mgr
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
        self._has_host_cache_tier = True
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
    def context_onboard_gating_enabled(self):
        return (
            self._disk_tier_enabled
            and self._has_host_cache_tier
            and self.enable_block_reuse
            and self.disk_prefetch_num_reqs > 0
            and self.can_gate_context_onboards
        )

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


def test_executor_gates_disk_hits_when_budget_full_and_releases_non_disk(monkeypatch):
    monkeypatch.setattr(py_executor_module.time, "monotonic", lambda: 100.0)
    kv_manager = _OnboardingKvManager(on_disk={1, 3}, limit=1)
    requests = [_context_request(i) for i in (1, 2, 3)]
    executor = _executor(kv_manager, requests)

    PyExecutor._prefetch_for_context_requests(executor)
    assert kv_manager.probed == [1]
    assert kv_manager.disk_checked == [1, 2, 3]
    # Request 2 has no disk prefix so it schedules immediately; request 3 stays gated.
    assert [r.py_kv_onboard_pending for r in requests] == [True, False, True]

    # Still reading: nothing new starts and held request 3 is not re-probed.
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


def test_executor_releases_held_request_when_shared_prefix_already_onboarded(monkeypatch):
    kv_manager = _OnboardingKvManager(on_disk={1, 2}, limit=1)
    requests = [_context_request(1), _context_request(2)]
    executor = _executor(kv_manager, requests)

    PyExecutor._prefetch_for_context_requests(executor)
    assert [r.py_kv_onboard_pending for r in requests] == [True, True]

    # Request 1 finishes and moves request 2's shared prefix into host memory.
    kv_manager.on_disk.discard(2)
    kv_manager.finish(1)
    PyExecutor._prefetch_for_context_requests(executor)
    assert kv_manager.probed == [1, 2]
    assert [r.py_kv_onboard_pending for r in requests] == [False, False]

    # Under byte pressure with a parked ready hold and another running request,
    # a pending request whose shared prefix is now host-resident still unblocks.
    gib = 1 << 30
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_RESERVE_SHARE", raising=False)
    parked_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK, DiskReadStatus.OK])
    manager = _manager(parked_cache, prefetch_limit=2)
    manager._context_onboard_byte_budget = 25 * gib
    manager.get_cache_bytes_per_token = lambda: 20 * gib // 1024
    manager.impl.has_disk_resident_prefix.return_value = True

    parked_req = _context_request(
        10,
        lora_task_id=None,
        cache_salt=None,
        prompt_len=1024,
        state=LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER,
        state_value=LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER.value,
        is_context_init_state=False,
    )
    shared_req = _context_request(
        11,
        lora_task_id=None,
        cache_salt=None,
        prompt_len=512,
        state=LlmRequestState.CONTEXT_INIT,
        state_value=LlmRequestState.CONTEXT_INIT.value,
        is_context_init_state=True,
    )
    running_req = _context_request(12, lora_task_id=None, cache_salt=None)
    manager.kv_cache_map[12] = object()
    scheduler = SimpleNamespace(
        scheduling_state_range=(
            LlmRequestState.CONTEXT_INIT,
            LlmRequestState.GENERATION_TO_COMPLETE,
        )
    )
    scheduler.is_request_in_schedulable_state = (
        lambda r: RequestScheduler.is_request_in_schedulable_state(scheduler, r)
    )
    byte_executor = _executor(manager, [parked_req, shared_req, running_req])
    byte_executor.scheduler = scheduler

    # Pass 1: parked_req (20 GiB) starts onboarding; byte budget defers shared_req (10 GiB).
    PyExecutor._prefetch_for_context_requests(byte_executor)
    assert parked_req.py_kv_onboard_pending is True
    assert shared_req.py_kv_onboard_pending is True
    assert manager.num_context_onboards == 1

    # Pass 2: parked_req finishes into a ready hold and brings the shared prefix to host memory.
    manager.impl.has_disk_resident_prefix.return_value = False
    PyExecutor._prefetch_for_context_requests(byte_executor)
    assert shared_req.py_kv_onboard_pending is False
    assert 11 in byte_executor._host_verified_at
    assert not parked_cache.closed
    assert manager.num_ready_context_onboards == 1
    assert manager.num_context_onboards == 0
    assert manager.impl.start_prefetch_reuse.call_count == 1


def test_executor_uses_deterministic_prefetch_on_lockstep_ranks():
    """Verify that lock-step ranks use deterministic prefetch without gating."""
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
    # Request 3 (gen-init) stages unheld while budget remains; request 5 is gated.
    assert kv_manager.probed == [3, 5]
    assert [r.py_kv_onboard_pending for r in requests] == [False, False, False, False, True]


def test_executor_onboarding_is_off_with_a_zero_limit():
    kv_manager = _OnboardingKvManager(on_disk={1}, limit=0)
    kv_manager.poll_context_onboards = Mock()
    PyExecutor._prefetch_for_context_requests(_executor(kv_manager, [_context_request(1)]))
    kv_manager.poll_context_onboards.assert_not_called()
    assert kv_manager.probed == []


def test_prepare_and_schedule_batch_prefetches_before_adp_dummy_padding():
    """Verify that onboarding runs before attention-DP dummy padding."""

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
        _prefetch_in_headroom=False,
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

    disabled_mgr = Mock(_disk_tier_enabled=False)
    PyExecutor._maintain_kv_disk_tier(
        SimpleNamespace(_is_kv_manager_v2=True, kv_cache_manager=disabled_mgr)
    )
    disabled_mgr.maintain_host_reserve.assert_not_called()

    # Plain Mock without explicit True or bare stub without kv_cache_manager must not fail.
    unconfigured_mgr = Mock()
    PyExecutor._maintain_kv_disk_tier(
        SimpleNamespace(_is_kv_manager_v2=True, kv_cache_manager=unconfigured_mgr)
    )
    unconfigured_mgr.maintain_host_reserve.assert_not_called()
    PyExecutor._maintain_kv_disk_tier(SimpleNamespace(_is_kv_manager_v2=True))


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
    # An object answering every attribute name stays schedulable.
    assert RequestScheduler.is_request_in_schedulable_state(
        scheduler, Mock(state=request.state, state_value=request.state_value)
    )


def _make_v2_scheduler_and_mgr(
    *,
    recover_lost_kv_per_rank: bool = True,
    disk_tier_enabled: bool = False,
    disk_prefetch_num_reqs: int = 2,
    can_gate_context_onboards: bool = True,
):
    mgr = Mock()
    mgr.dkv = None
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
    mgr.completion_admission_blocked.return_value = False
    mgr.should_defer_context_for_disk_onboard.return_value = False
    mgr._protected_ready_onboard_req_id = None
    mgr._disk_tier_enabled = disk_tier_enabled
    mgr.disk_prefetch_num_reqs = disk_prefetch_num_reqs
    mgr.can_gate_context_onboards = can_gate_context_onboards
    mgr.context_onboard_gating_enabled = (
        disk_tier_enabled and disk_prefetch_num_reqs > 0 and can_gate_context_onboards
    )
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


def _make_v2_ctx_request(
    request_id: int,
    *,
    onboard_pending: bool = False,
    prompt_len: int = 64,
    uncached_prefill_tokens: int | None = None,
) -> Mock:
    req = make_llm_request_mock()
    req.py_csa2_remote_tail_mode = None
    req.request_id = request_id
    req.py_request_id = request_id
    req.state = LlmRequestState.CONTEXT_INIT
    req.state_value = LlmRequestState.CONTEXT_INIT.value
    req.context_remaining_length = prompt_len
    req.prompt_len = prompt_len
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
    req.cache_salt = None
    req.is_dummy = False
    req.is_finished = False
    req.is_generation_only_request = False
    req.is_attention_dp_dummy = False
    req.is_disagg_generation_init_state = False
    req.is_context_init_state = True
    req.is_generation_in_progress_state = False
    req.is_generation_to_complete_state = False
    req.is_context_only_request = False
    req.encoder_output_len = None
    req.py_encoder_output_ready_event = None
    req.py_skip_cross_kv_projection = False
    req.py_ctx_sched_since_iter = None
    req.py_prompt_logprobs = None
    req.py_multimodal_data = None
    req.py_uncached_prefill_tokens = uncached_prefill_tokens
    req.py_uncached_prefill_probed = False
    req.py_kv_onboard_pending = onboard_pending
    return req


def test_v2_scheduler_skips_onboarding_context_and_admits_when_ready():
    """Verify that KVCacheV2Scheduler.schedule_request honors py_kv_onboard_pending."""
    sched, mgr = _make_v2_scheduler_and_mgr(disk_tier_enabled=True)
    onboarding_req = _make_v2_ctx_request(1, onboard_pending=True)
    ready_req = _make_v2_ctx_request(2, onboard_pending=False)

    out = sched.schedule_request([onboarding_req, ready_req], set())
    assert [r.py_request_id for r in out.context_requests] == [2]
    assert out.failed_requests == []
    mgr.prepare_context.assert_called_once_with(ready_req)

    # Once onboarding finishes, the scheduler admits the request normally.
    onboarding_req.py_kv_onboard_pending = False
    mgr.prepare_context.reset_mock()
    out = sched.schedule_request([onboarding_req], set())
    assert [r.py_request_id for r in out.context_requests] == [1]
    mgr.prepare_context.assert_called_once_with(onboarding_req)


def test_v2_scheduler_skips_onboard_filter_when_gating_disabled():
    """Verify disabled onboarding skips copying active requests while enabled filters them."""
    reqs = [_make_v2_ctx_request(1), _make_v2_ctx_request(2)]
    target = (
        "tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2."
        "drop_context_requests_waiting_for_kv_onboard"
    )
    for kwargs in (
        {"disk_tier_enabled": False},
        {"disk_tier_enabled": True, "disk_prefetch_num_reqs": 0},
        {"disk_tier_enabled": True, "can_gate_context_onboards": False},
    ):
        sched, _ = _make_v2_scheduler_and_mgr(**kwargs)
        with patch(target, side_effect=AssertionError("disabled path must not copy")):
            assert [
                r.py_request_id for r in sched.schedule_request(reqs, set()).context_requests
            ] == [1, 2]

    sched_on, _ = _make_v2_scheduler_and_mgr(disk_tier_enabled=True)
    with patch(target, wraps=lambda rs: rs) as drop_spy:
        assert [
            r.py_request_id for r in sched_on.schedule_request(reqs, set()).context_requests
        ] == [1, 2]
    drop_spy.assert_called_once()


def test_v2_scheduler_all_onboarding_does_not_trip_deadlock_detector():
    """Verify that waiting solely on disk onboarding does not trigger deadlock failure."""
    sched, mgr = _make_v2_scheduler_and_mgr(disk_tier_enabled=True)
    onboarding_req = _make_v2_ctx_request(1, onboard_pending=True)

    for _ in range(sched._DEADLOCK_STALL_ITERS + 5):
        out = sched.schedule_request([onboarding_req], set())
        assert out.context_requests == []
        assert out.failed_requests == []
    mgr.prepare_context.assert_not_called()
    assert sched._stalled_schedules == 0


def test_lockstep_scheduler_raises_disk_io_error_when_disk_failure_count_advances():
    """Verify that a rank-local disk failure stops a lock-step scheduler."""
    sched, mgr = _make_v2_scheduler_and_mgr(recover_lost_kv_per_rank=False, disk_tier_enabled=True)
    out = sched.schedule_request([], set())
    assert out.context_requests == []
    mgr.impl.disk_failure_count = 1
    with pytest.raises(DiskIoError, match="disk KV cache transfer failed"):
        sched.schedule_request([], set())


def test_v2_scheduler_disagg_gen_init_disk_io_error_recovers_on_next_pass():
    """Verify disagg generation-init admission recovers from DiskIoError on the next pass."""
    sched, mgr = _make_v2_scheduler_and_mgr(disk_tier_enabled=True)
    lost = _make_v2_ctx_request(1)
    lost.state = LlmRequestState.DISAGG_GENERATION_INIT
    lost.state_value = LlmRequestState.DISAGG_GENERATION_INIT.value
    lost.is_context_init_state = False
    lost.is_disagg_generation_init_state = True
    lost.is_generation_in_progress_state = False
    mgr.kv_cache_map[1] = Mock()
    mgr.prepare_disagg_gen_init.side_effect = [DiskIoError("disk read failed"), True]

    out = sched.schedule_request([lost], set())
    assert out.fitting_disagg_gen_init_requests == []
    mgr.free_resources.assert_called_once_with(lost)
    assert sched.take_lost_kv_requests() == []

    out = sched.schedule_request([lost], set())
    assert [r.py_request_id for r in out.fitting_disagg_gen_init_requests] == [1]


def test_v2_scheduler_context_admission_disk_io_error_recovers_on_next_pass():
    """Verify first-chunk context admission recovers from DiskIoError on the next pass."""
    sched, mgr = _make_v2_scheduler_and_mgr(disk_tier_enabled=True)
    ctx_req = _make_v2_ctx_request(1)
    failed = False

    def _prepare_context(req):
        nonlocal failed
        mgr.kv_cache_map[req.py_request_id] = Mock()
        if not failed:
            failed = True
            raise DiskIoError("context disk read failed")
        return True

    mgr.prepare_context.side_effect = _prepare_context
    mgr.free_resources.side_effect = lambda req: mgr.kv_cache_map.pop(req.py_request_id, None)

    out = sched.schedule_request([ctx_req], set())
    assert out.context_requests == []
    assert out.failed_requests == []
    mgr.free_resources.assert_called_once_with(ctx_req)
    assert ctx_req.py_request_id not in mgr.kv_cache_map
    assert sched.take_lost_kv_requests() == []

    out = sched.schedule_request([ctx_req], set())
    assert [r.py_request_id for r in out.context_requests] == [1]
    assert out.failed_requests == []
    assert sched.take_lost_kv_requests() == []


def test_rebalance_cancels_onboards_catches_disk_io_error_and_reraises_on_lockstep():
    """Verify rebalance cancels onboards, catches DiskIoError, and re-raises on lock-step."""
    req_paused = _request(1)
    req_pending = _request(2)
    req_pending.py_kv_onboard_pending = True

    mgr = _manager(can_gate=True)
    mgr.cancel_all_context_onboards = Mock(return_value=[req_pending])
    mgr.is_request_active = Mock(side_effect=lambda rid: rid == 1)
    mgr.suspend_request = Mock()
    mgr.resume_request = Mock(side_effect=DiskIoError("rebalance disk read failed"))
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

    # On lock-step ranks (derived from mapping), adjust() DiskIoError propagates.
    mgr.mapping = SimpleNamespace(
        enable_attention_dp=False,
        tp_size=2,
        pp_size=1,
        cp_size=1,
        has_pp=lambda: False,
        has_cp=lambda: False,
        has_tp=lambda: True,
        tp_group_shares_requests=True,
    )
    assert mgr.can_gate_context_onboards is False
    mgr.impl.adjust.reset_mock()
    with pytest.raises(DiskIoError, match="held failed page"):
        PyExecutor._rebalance_kv_pools_now(executor)


def test_resume_padding_dummies_after_rebalance_releases_pair_on_disk_io_error():
    """Verify dummy resume DiskIoError releases the pair once after both attempts."""
    dummy_low = _request(10)
    dummy_high = _request(11)
    resource_manager = object()
    events = []

    def _resume_request(req):
        events.append(("resume", req.py_request_id))
        if req is dummy_low:
            raise DiskIoError("dummy disk read failed")
        return True

    mgr = SimpleNamespace(resume_request=Mock(side_effect=_resume_request))
    runner = SimpleNamespace(
        release_padding_dummy=Mock(
            side_effect=lambda rm, draft_len: events.append(("release", rm, draft_len))
        )
    )
    executor = SimpleNamespace(
        model_engine=SimpleNamespace(cuda_graph_runner=runner),
        resource_manager=resource_manager,
    )

    PyExecutor._resume_padding_dummies_after_rebalance(
        executor,
        mgr,
        [(4, 0, dummy_low), (4, 1, dummy_high)],
    )
    assert events == [("resume", 10), ("resume", 11), ("release", resource_manager, 4)]
    runner.release_padding_dummy.assert_called_once_with(resource_manager, 4)


def test_zero_claim_limit_skips_disk_probe_and_onboard():
    """Verify that a zero reuse claim limit skips disk probing and onboarding."""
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
    """Verify idle pacing sleeps only when disagg did not sleep and onboards wait."""
    slept_calls: list[float] = []
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.time.sleep",
        lambda sec: slept_calls.append(sec),
    )

    mgr = SimpleNamespace(_disk_tier_enabled=True, num_context_onboards=1)
    exe = SimpleNamespace(_is_kv_manager_v2=True, kv_cache_manager=mgr, active_requests=[])

    PyExecutor._pace_idle_for_disk_onboards(exe, slept=False)
    assert slept_calls == [0.001]

    # Already paced by disagg.pace_idle(), or no active/pending onboards: do not sleep.
    PyExecutor._pace_idle_for_disk_onboards(exe, slept=True)
    mgr.num_context_onboards = 0
    PyExecutor._pace_idle_for_disk_onboards(exe, slept=False)
    assert slept_calls == [0.001]

    # An OOM-deferred pending context request (num_context_onboards == 0) paces idle loops.
    exe.active_requests = [_context_request(99, py_kv_onboard_pending=True)]
    PyExecutor._pace_idle_for_disk_onboards(exe, slept=False)
    assert slept_calls == [0.001, 0.001]

    # Bare stub without kv_cache_manager does not raise or sleep.
    PyExecutor._pace_idle_for_disk_onboards(SimpleNamespace(_is_kv_manager_v2=True), slept=False)
    assert slept_calls == [0.001, 0.001]


def test_path1a_host_resident_queued_request_evicted_to_disk_reenters_onboard(monkeypatch):
    """Verify a queued request evicted from host to disk re-enters async onboarding."""
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(py_executor_module, "time", SimpleNamespace(monotonic=lambda: clock.now))
    re_onboard_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    manager = _manager(re_onboard_cache, prefetch_limit=2)
    req = _context_request(11, lora_task_id=None, cache_salt=None)
    executor = _executor(manager, [req])

    # Arrival: prefix sits in host memory, so no transient cache is created.
    PyExecutor._prefetch_for_context_requests(executor)
    assert not req.py_kv_onboard_pending
    assert manager.num_context_onboards == 0
    assert manager.impl.start_prefetch_reuse.call_count == 0

    # While req waits in active_requests, host eviction moves its prefix to disk.
    manager.impl.has_disk_resident_prefix.return_value = True
    clock.now += py_executor_module._HOST_ONBOARD_RECHECK_INTERVAL_S + 0.05

    PyExecutor._prefetch_for_context_requests(executor)
    assert req.py_kv_onboard_pending
    assert manager.num_context_onboards == 1
    assert not re_onboard_cache.closed

    # Onboard finishes and stays held in _ready_context_onboards until consumed.
    PyExecutor._prefetch_for_context_requests(executor)
    assert not req.py_kv_onboard_pending
    assert manager.num_context_onboards == 0
    assert manager.num_ready_context_onboards == 1
    assert not re_onboard_cache.closed


def test_path1a_jit_scheduler_guard_catches_immediate_eviction_before_resume():
    """Verify the JIT scheduler guard catches host-to-disk eviction before admission."""
    onboard_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    manager = _manager(onboard_cache, prefetch_limit=1)
    manager.impl.has_disk_resident_prefix.return_value = True

    req = _context_request(
        21,
        lora_task_id=None,
        cache_salt=None,
        context_remaining_length=128,
        context_current_position=0,
        state=LlmRequestState.CONTEXT_INIT,
        state_value=LlmRequestState.CONTEXT_INIT.value,
        is_generation_in_progress_state=False,
        is_generation_to_complete_state=False,
    )
    req.request_id = 21

    scheduler = object.__new__(KVCacheV2Scheduler)
    scheduler.kv_cache_manager = manager
    scheduler.draft_kv_cache_manager = None
    scheduler.cross_kv_cache_manager = None
    scheduler.chunking_enabled = True
    scheduler.chunk_unit_size = 32
    scheduler.chunking_policy = None
    scheduler.enable_prefix_aware_scheduling = True
    scheduler._try_schedule_context_chunked = Mock(
        side_effect=AssertionError(
            "Must not call _try_schedule_context_chunked on disk-evicted prefix"
        )
    )
    scheduler._stalled_schedules = 0
    scheduler._async_transfer_manager = None
    scheduler._gen_paused_ids = set()
    scheduler.has_cp_helix = False
    scheduler._disagg_gen_init_state_value = LlmRequestState.DISAGG_GENERATION_INIT.value
    scheduler._retiring_gen_receives_probe = lambda: 0
    scheduler._has_pending_connector_load = lambda _r: False
    scheduler._failed_requests = []

    budget = BudgetTracker(max_num_requests=8, max_num_tokens=4096)
    action, tokens, chunking = scheduler._try_schedule_context(req, budget, lambda _r: False)
    assert action is ScheduleAction.SKIP
    assert tokens == 0
    assert chunking is False
    assert req.py_kv_onboard_pending is True
    assert manager.num_context_onboards == 1
    scheduler._try_schedule_context_chunked.assert_not_called()

    # Deferring via the JIT guard does not trip _detect_deadlock on the same pass.
    scheduler._detect_deadlock([req], set(), [req], set(), made_progress=False)
    assert scheduler._stalled_schedules == 0

    # An exhausted context-only cost pass does not disable JIT deferral for a non-context-only req.
    req2 = _context_request(
        22,
        lora_task_id=None,
        cache_salt=None,
        context_remaining_length=128,
        context_current_position=0,
        state=LlmRequestState.CONTEXT_INIT,
        state_value=LlmRequestState.CONTEXT_INIT.value,
        is_context_only_request=False,
        is_generation_in_progress_state=False,
        is_generation_to_complete_state=False,
    )
    req2.request_id = 22
    exhausted_cost_pass = SimpleNamespace(has_budget=lambda _unit: False)
    budget_with_exhausted_cost = BudgetTracker(
        max_num_requests=8, max_num_tokens=4096, ctx_cost_pass=exhausted_cost_pass
    )
    budget_with_exhausted_cost.ctx_cost_committed = 1
    scheduler._ctx_cost_starved_share = False
    action2, tokens2, chunking2 = scheduler._try_schedule_context(
        req2, budget_with_exhausted_cost, lambda _r: False
    )
    assert action2 is ScheduleAction.SKIP
    assert tokens2 == 0
    assert chunking2 is False
    assert req2.py_kv_onboard_pending is True
    scheduler._try_schedule_context_chunked.assert_not_called()

    # Victim selection excludes onboarding requests even when they are newer than a stalled request.
    stalled_req = _context_request(
        20,
        lora_task_id=None,
        cache_salt=None,
        context_remaining_length=128,
        context_current_position=0,
        state=LlmRequestState.CONTEXT_INIT,
        state_value=LlmRequestState.CONTEXT_INIT.value,
        is_generation_in_progress_state=False,
        is_generation_to_complete_state=False,
    )
    stalled_req.request_id = 20
    scheduler._stalled_schedules = KVCacheV2Scheduler._DEADLOCK_STALL_ITERS - 1
    scheduler._detect_deadlock(
        [stalled_req, req],
        set(),
        [stalled_req, req],
        set(),
        made_progress=False,
    )
    assert scheduler._failed_requests == [stalled_req]


def test_jit_guard_defers_ready_onboard_evicted_back_to_disk():
    """Verify the JIT guard checks residency for ready onboards before admission."""
    ready_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    re_onboard_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    manager = _manager(ready_cache, re_onboard_cache, prefetch_limit=1)
    req = _context_request(22, lora_task_id=None, cache_salt=None)

    assert manager.start_context_onboard(req)
    assert manager.poll_context_onboards() == [req]
    assert manager.is_context_onboard_ready(22)
    assert not ready_cache.closed

    # Host-resident ready prefix proceeds without deferral and keeps its hold.
    manager.impl.has_disk_resident_prefix.return_value = False
    assert manager.should_defer_context_for_disk_onboard(req) is False
    assert manager.is_context_onboard_ready(22)
    assert not ready_cache.closed

    # If host pages move back to disk before admission, the guard releases the stale hold and defers.
    manager.impl.has_disk_resident_prefix.return_value = True
    assert manager.should_defer_context_for_disk_onboard(req) is True
    assert ready_cache.closed
    assert not manager.is_context_onboard_ready(22)
    assert manager.is_context_onboard_inflight(22)
    assert req.py_kv_onboard_pending is True


def test_path1b_ready_onboard_stays_pinned_refreshes_mru_and_closes_on_prepare_or_cancel():
    """Verify completed onboards stay held until prepare_context_cache consumes them."""
    onboard_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK, DiskReadStatus.OK])
    none_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    err_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    manager = _manager(onboard_cache, none_cache, err_cache, prefetch_limit=1)
    manager.impl.has_disk_resident_prefix.return_value = True
    req = _context_request(
        31,
        lora_task_id=None,
        cache_salt=None,
        return_perf_metrics=False,
        prompt_len=128,
        total_input_len_cp=128,
        is_context_only_request=False,
    )
    executor = _executor(manager, [req])

    # Start and complete onboarding.
    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.num_context_onboards == 1
    assert req.py_kv_onboard_pending
    PyExecutor._prefetch_for_context_requests(executor)
    assert not req.py_kv_onboard_pending
    assert manager.num_ready_context_onboards == 1
    assert not onboard_cache.closed

    # Next iteration before scheduling: refresh touches host MRU via prefetch(CACHE_LEVEL1).
    PyExecutor._prefetch_for_context_requests(executor)
    assert onboard_cache.prefetch_targets == [CACHE_LEVEL1, CACHE_LEVEL1]
    assert not onboard_cache.closed
    assert not req.py_kv_onboard_pending

    # prepare_context_cache() keeps ready_kv_cache open during _create_kv_cache(), then closes it.
    observed_closed_during_create = []
    real_cache = SimpleNamespace(
        cuda_stream=0,
        num_committed_tokens=64,
        is_active=False,
        cached_tokens_by_level=(),
        enable_swa_scratch_reuse=True,
        stop_committing=Mock(),
        drop_cached_token_attribution=Mock(),
    )

    def _fake_create(*_args, **_kwargs):
        observed_closed_during_create.append(onboard_cache.closed)
        return real_cache

    manager._create_kv_cache = _fake_create
    manager._place_on_allocation_stream = Mock()
    manager._request_locality_domain_id = lambda _r: None
    manager._retention_config_for_request = lambda _r: None
    manager._expected_prompt_length = lambda _r: 128
    manager._context_priority_callback = lambda _r: None
    manager._cache_stream = lambda _rid: 123
    manager.mixed_precision_reuse = None
    manager.last_n = 0
    manager._mixed_precision_reuse_limit = lambda *_args: None
    manager._record_branch_snapshot_point = Mock()
    manager.is_estimating_kv_cache = False
    manager._connector_may_serve = lambda _r: False
    manager._resume_context_cache = Mock(return_value=True)

    reused = manager.prepare_context_cache(req)
    assert reused == 64
    assert observed_closed_during_create == [False]
    assert onboard_cache.closed
    assert onboard_cache.close_calls == 1
    assert manager.num_ready_context_onboards == 0

    # Ready hold also closes once and clears on capacity refusal (None) and exceptions.
    assert manager.try_start_context_onboard(req) == ContextOnboardStatus.STARTED
    manager.poll_context_onboards()
    assert manager.num_ready_context_onboards == 1
    manager._create_kv_cache = lambda *_args, **_kwargs: None
    assert manager.prepare_context_cache(req) is None
    assert none_cache.closed
    assert none_cache.close_calls == 1
    assert manager.num_ready_context_onboards == 0

    assert manager.try_start_context_onboard(req) == ContextOnboardStatus.STARTED
    manager.poll_context_onboards()
    assert manager.num_ready_context_onboards == 1

    def _raising_create(*_args, **_kwargs):
        raise RuntimeError("create boom")

    manager._create_kv_cache = _raising_create
    with pytest.raises(RuntimeError, match="create boom"):
        manager.prepare_context_cache(req)
    assert err_cache.closed
    assert err_cache.close_calls == 1
    assert manager.num_ready_context_onboards == 0


def test_path1b_ready_onboard_re_evicted_back_to_disk_reenters_async_onboard():
    """Verify refresh re-onboards a held ready cache evicted back to disk."""
    onboard_cache = _FakeKvCache(
        [DiskReadStatus.PENDING, DiskReadStatus.OK, DiskReadStatus.PENDING, DiskReadStatus.OK]
    )
    manager = _manager(onboard_cache, prefetch_limit=1)
    manager.impl.has_disk_resident_prefix.return_value = True
    req = _context_request(32, lora_task_id=None, cache_salt=None)
    executor = _executor(manager, [req])

    PyExecutor._prefetch_for_context_requests(executor)
    assert req.py_kv_onboard_pending
    PyExecutor._prefetch_for_context_requests(executor)
    assert not req.py_kv_onboard_pending
    assert manager.num_ready_context_onboards == 1

    # Next iteration: prefetch(CACHE_LEVEL1) sees pages fell back to disk (PENDING).
    PyExecutor._prefetch_for_context_requests(executor)
    assert req.py_kv_onboard_pending
    assert manager.num_context_onboards == 1
    assert manager.num_ready_context_onboards == 0
    assert not onboard_cache.closed

    # Re-onboard finishes cleanly.
    PyExecutor._prefetch_for_context_requests(executor)
    assert not req.py_kv_onboard_pending
    assert manager.num_context_onboards == 0
    assert manager.num_ready_context_onboards == 1


def test_refresh_ready_onboards_respects_concurrency_and_byte_limits(monkeypatch):
    """Verify ready-cache refresh does not exceed concurrency or byte limits."""
    gib = 1 << 30
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_RESERVE_SHARE", raising=False)

    # Concurrency limit=1 with two evicted ready caches restarts only one.
    c1 = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK, DiskReadStatus.PENDING])
    c2 = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK, DiskReadStatus.PENDING])
    manager = _manager(c1, c2, prefetch_limit=1)
    manager.impl.has_disk_resident_prefix.return_value = True
    req1 = _context_request(33, lora_task_id=None, cache_salt=None)
    req2 = _context_request(34, lora_task_id=None, cache_salt=None)

    assert manager.start_context_onboard(req1)
    assert manager.poll_context_onboards() == [req1]
    assert manager.start_context_onboard(req2)
    assert manager.poll_context_onboards() == [req2]
    assert manager.num_ready_context_onboards == 2

    re_onboarded, oom_reqs = manager.refresh_ready_context_onboards({33, 34})
    assert re_onboarded == [req1]
    assert oom_reqs == []
    assert manager.num_context_onboards == 1
    assert manager.num_ready_context_onboards == 0
    assert not c1.closed
    assert c2.closed
    assert len(c2.prefetch_targets) == 1
    assert req2.py_kv_onboard_pending is True

    # Byte budget cap prevents re-onboarding a second ready entry when held bytes exceed budget.
    bc1 = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK, DiskReadStatus.OK])
    bc2 = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK, DiskReadStatus.PENDING])
    b_manager = _manager(bc1, bc2, prefetch_limit=4)
    b_manager.get_cache_bytes_per_token = lambda: 20 * gib // 1024
    b_req1 = _context_request(35, lora_task_id=None, cache_salt=None, prompt_len=1024)
    b_req2 = _context_request(36, lora_task_id=None, cache_salt=None, prompt_len=512)
    assert b_manager.start_context_onboard(b_req1)
    assert b_manager.poll_context_onboards() == [b_req1]
    assert b_manager.start_context_onboard(b_req2)
    assert b_manager.poll_context_onboards() == [b_req2]
    b_manager._context_onboard_byte_budget = 25 * gib
    # Only b_req2 moved back to disk; b_req1 remains host-resident (20 GiB + 10 GiB > 25 GiB).
    b_manager.impl.has_disk_resident_prefix.side_effect = [False, True]

    re_onboarded, oom_reqs = b_manager.refresh_ready_context_onboards({35, 36})
    assert re_onboarded == []
    assert oom_reqs == [b_req2]
    assert b_manager.num_context_onboards == 0
    assert b_manager.num_ready_context_onboards == 1
    assert not bc1.closed
    assert bc2.closed
    assert len(bc2.prefetch_targets) == 1
    assert b_req2.py_kv_onboard_pending is True


def test_path1b_ready_onboards_are_bounded_and_cleaned_on_cancel_and_reset():
    """Verify ready caches stay bounded at 2 * disk_prefetch_num_reqs and clean up."""
    caches = [_FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK]) for _ in range(3)]
    manager = _manager(*caches, prefetch_limit=1)
    for idx in range(3):
        assert manager.start_context_onboard(_request(100 + idx))
        assert len(manager.poll_context_onboards()) == 1

    # limit=1 gives max ready = 2, so inserting caches[2] closes oldest caches[0].
    assert caches[0].closed
    assert not caches[1].closed
    assert not caches[2].closed
    assert manager.num_ready_context_onboards == 2

    manager.cancel_context_onboard(101)
    assert caches[1].closed
    assert manager.num_ready_context_onboards == 1

    manager.allow_context_onboard_bypass(102)
    assert manager.is_context_onboard_bypassed(102)
    manager.reset_reuse_state()
    assert caches[2].closed
    assert manager.num_ready_context_onboards == 0
    assert not manager.is_context_onboard_bypassed(102)


def test_cancel_all_context_onboards_closes_ready_and_clears_rebalance_tracking():
    """Verify cancel_all_context_onboards closes both inflight and ready caches."""
    ready_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    inflight_cache = _FakeKvCache([DiskReadStatus.PENDING])
    manager = _manager(ready_cache, inflight_cache, prefetch_limit=2)
    req_ready = _request(201)
    req_inflight = _request(202)
    req_inflight.py_kv_onboard_pending = True

    assert manager.start_context_onboard(req_ready)
    assert manager.poll_context_onboards() == [req_ready]
    assert manager.start_context_onboard(req_inflight)
    manager.allow_context_onboard_bypass(203)

    cancelled = manager.cancel_all_context_onboards()
    assert {r.py_request_id for r in cancelled} == {201, 202}
    assert ready_cache.closed
    assert inflight_cache.closed
    assert not req_inflight.py_kv_onboard_pending
    assert manager.num_context_onboards == 0
    assert manager.num_ready_context_onboards == 0
    assert not manager.is_context_onboard_bypassed(203)


def test_host_oom_bypasses_oversized_request_under_load():
    """Verify host OutOfPagesError grants bypass under load so peers still onboard."""
    oom_cache = _FakeKvCache([DiskReadStatus.PENDING], prefetch_result=False)
    retry_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK], prefetch_result=True)
    manager = _manager(oom_cache, retry_cache, prefetch_limit=1)
    manager.impl.has_disk_resident_prefix.return_value = True
    assert not hasattr(manager, "has_pending_disk_writes")

    running_req = _context_request(40, is_first_context_chunk=False)
    manager.kv_cache_map[40] = object()
    waiting_req = _context_request(41, lora_task_id=None, cache_salt=None)
    peer_req = _context_request(42, lora_task_id=None, cache_salt=None)
    executor = _executor(manager, [running_req, waiting_req, peer_req])

    # Iter 1: Host cannot fit waiting_req; it bypasses immediately and peer_req onboards.
    PyExecutor._prefetch_for_context_requests(executor)
    assert oom_cache.closed
    assert waiting_req.py_kv_onboard_pending is False
    assert manager.is_context_onboard_bypassed(41)
    assert manager.should_defer_context_for_disk_onboard(waiting_req) is False
    assert peer_req.py_kv_onboard_pending is True
    assert manager.num_context_onboards == 1
    assert not retry_cache.closed

    # Non-terminal first-chunk rollback keeps the bypass while peer_req stays in flight.
    waiting_req.is_finished = False
    manager.free_resources(waiting_req)
    assert manager.is_context_onboard_bypassed(41)
    assert manager.should_defer_context_for_disk_onboard(waiting_req) is False

    # Iter 2: Peer onboard completes; waiting_req keeps its bypass while active,
    # and refresh OOM also bypasses immediately.
    PyExecutor._prefetch_for_context_requests(executor)
    assert peer_req.py_kv_onboard_pending is False
    assert manager.num_ready_context_onboards == 1
    assert manager.is_context_onboard_bypassed(41)
    retry_cache.prefetch_result = False
    assert manager.refresh_ready_context_onboards({41, 42}) == ([], [])
    assert retry_cache.closed and manager.is_context_onboard_bypassed(42)
    assert manager.is_context_onboard_bypassed(41)

    # Departure from active_requests removes the bypass in any terminal state.
    executor.active_requests = [running_req, peer_req]
    PyExecutor._prefetch_for_context_requests(executor)
    assert not manager.is_context_onboard_bypassed(41)
    assert manager.is_context_onboard_bypassed(42)


def test_completion_waiter_never_gates_and_no_host_tier_skips():
    """Verify completion waiters bypass gating and missing host tiers skip scanning."""
    oom_caches = [_FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK]) for _ in range(2)]
    manager = _manager(*oom_caches, prefetch_limit=2)
    manager.impl.has_disk_resident_prefix.return_value = True
    req1 = _context_request(51, lora_task_id=None, cache_salt=None)
    req2 = _context_request(52, lora_task_id=None, cache_salt=None)
    executor = _executor(manager, [req1, req2])

    assert manager.start_context_onboard(req1) and manager.poll_context_onboards() == [req1]
    manager._completion_waiter = 51
    req1.py_kv_onboard_pending = True

    PyExecutor._prefetch_for_context_requests(executor)
    assert oom_caches[0].closed
    assert req1.py_kv_onboard_pending is False
    assert req2.py_kv_onboard_pending is True
    assert manager.is_context_onboard_inflight(52)

    # The JIT scheduler guard honors the completion waiter so req1 proceeds.
    assert manager.should_defer_context_for_disk_onboard(req1) is False
    assert manager.should_defer_context_for_disk_onboard(req2) is True

    # Missing host tier disables gating and skips scanning active_requests.
    class _NoIterList(list):
        def __iter__(self):
            raise AssertionError("prefetch must skip scanning without a host cache tier")

    no_host = _manager(cache_tier_list=(CacheTier.GPU_MEM, CacheTier.DISK), prefetch_limit=2)
    assert not no_host.context_onboard_gating_enabled
    PyExecutor._prefetch_for_context_requests(_executor(no_host, _NoIterList([req1])))


def test_byte_refused_throttles_probes_and_bypasses_after_wait(monkeypatch):
    """Verify byte-refused pending requests throttle disk probes and bypass after wait."""
    gib, clock = 1 << 30, [100.0]
    for var in (
        "TLLM_KV_ONBOARD_BYTE_BUDGET_GIB",
        "TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION",
        "TLLM_KV_ONBOARD_RESERVE_SHARE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(py_executor_module.time, "monotonic", lambda: clock[0])
    held_ready_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK, DiskReadStatus.OK])
    manager = _manager(held_ready_cache, prefetch_limit=4)
    manager._context_onboard_byte_budget = 25 * gib
    manager.get_cache_bytes_per_token = lambda: 20 * gib // 1024
    manager.impl.has_disk_resident_prefix.return_value = True

    peer_wait_req = _context_request(
        61,
        lora_task_id=None,
        cache_salt=None,
        prompt_len=512,
        state=LlmRequestState.CONTEXT_INIT,
        state_value=LlmRequestState.CONTEXT_INIT.value,
        is_context_init_state=True,
    )
    ready_req = _context_request(
        62,
        lora_task_id=None,
        cache_salt=None,
        prompt_len=1024,
        state=LlmRequestState.CONTEXT_INIT,
        state_value=LlmRequestState.CONTEXT_INIT.value,
        is_context_init_state=True,
    )
    scheduler = SimpleNamespace(
        scheduling_state_range=(
            LlmRequestState.CONTEXT_INIT,
            LlmRequestState.GENERATION_TO_COMPLETE,
        )
    )
    scheduler.is_request_in_schedulable_state = (
        lambda r: RequestScheduler.is_request_in_schedulable_state(scheduler, r)
    )

    assert manager.start_context_onboard(peer_wait_req)
    assert manager.poll_context_onboards() == [peer_wait_req]
    assert manager.num_ready_context_onboards == 1
    assert not held_ready_cache.closed

    executor = _executor(manager, [peer_wait_req, ready_req])
    executor.scheduler = scheduler
    PyExecutor._prefetch_for_context_requests(executor)
    assert ready_req.py_kv_onboard_pending is True
    p1 = manager.impl.has_disk_resident_prefix.call_count
    PyExecutor._prefetch_for_context_requests(executor)
    p2 = manager.impl.has_disk_resident_prefix.call_count
    assert p2 == p1 + 1
    for _ in range(3):
        clock[0] += 0.01
        PyExecutor._prefetch_for_context_requests(executor)
    assert manager.impl.has_disk_resident_prefix.call_count == p2
    assert not manager.is_context_onboard_bypassed(62)

    clock[0] += py_executor_module._BYTE_BUDGET_BYPASS_WAIT_S
    PyExecutor._prefetch_for_context_requests(executor)
    assert ready_req.py_kv_onboard_pending is False
    assert manager.is_context_onboard_bypassed(62)


@pytest.mark.parametrize("already_pending", [False, True], ids=["fresh", "pending_reentry"])
def test_byte_refused_onboard_triggers_unscheduled_ready_hold_release(monkeypatch, already_pending):
    """Verify byte-refused onboards release unscheduled ready holds when no work progresses."""
    gib = 1 << 30
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_RESERVE_SHARE", raising=False)
    held_ready_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK, DiskReadStatus.OK])
    second_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    manager = _manager(held_ready_cache, second_cache, prefetch_limit=2)
    manager._context_onboard_byte_budget = 25 * gib
    manager.get_cache_bytes_per_token = lambda: 20 * gib // 1024
    manager.impl.has_disk_resident_prefix.return_value = True

    peer_wait_req = _context_request(
        63,
        lora_task_id=None,
        cache_salt=None,
        prompt_len=1024,
        state=LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER,
        state_value=LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER.value,
        is_context_init_state=False,
    )
    second_req = _context_request(
        64,
        lora_task_id=None,
        cache_salt=None,
        prompt_len=512,
        state=LlmRequestState.CONTEXT_INIT,
        state_value=LlmRequestState.CONTEXT_INIT.value,
        is_context_init_state=True,
    )
    second_req.py_kv_onboard_pending = already_pending
    scheduler = SimpleNamespace(
        scheduling_state_range=(
            LlmRequestState.CONTEXT_INIT,
            LlmRequestState.GENERATION_TO_COMPLETE,
        )
    )
    scheduler.is_request_in_schedulable_state = (
        lambda r: RequestScheduler.is_request_in_schedulable_state(scheduler, r)
    )

    assert manager.start_context_onboard(peer_wait_req)
    assert manager.poll_context_onboards() == [peer_wait_req]
    assert manager.inflight_and_ready_onboard_bytes == 20 * gib

    executor = _executor(manager, [peer_wait_req, second_req])
    executor.scheduler = scheduler
    # 20 GiB held + 10 GiB second > 25 GiB budget: no-progress release drops the parked hold.
    PyExecutor._prefetch_for_context_requests(executor)
    assert held_ready_cache.closed
    assert manager.num_ready_context_onboards == 0
    assert manager.num_context_onboards == 1
    assert manager.is_context_onboard_inflight(64)
    assert second_req.py_kv_onboard_pending is True
    assert not manager.is_context_onboard_bypassed(64)
    assert not second_cache.closed


def test_dynamic_host_reserve_onboard_byte_budget_scales_without_hardcoded_constants(monkeypatch):
    """Verify onboard byte budget scales with host_cache_size and host_reserve_fraction."""
    gib = 1 << 30
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_RESERVE_SHARE", raising=False)
    manager = _manager(prefetch_limit=4)

    # 300 GiB host * default 0.10 reserve -> 30 GiB
    manager._host_cache_quota = 300 * gib
    assert manager.host_reserve_fraction == pytest.approx(0.10)
    assert manager.context_onboard_byte_budget == 30 * gib

    # 250 GiB host * default 0.10 reserve -> 25 GiB
    manager._host_cache_quota = 250 * gib
    assert manager.context_onboard_byte_budget == 25 * gib

    # Explicit tier reserve fraction (0.15 on 250 GiB -> 37.5 GiB)
    manager._host_reserve_fraction = 0.15
    assert manager.context_onboard_byte_budget == int(250 * gib * 0.15)

    # Env override of host reserve fraction (including 0.0 to disable)
    monkeypatch.setenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", "0.08")
    assert manager.context_onboard_byte_budget == int(250 * gib * 0.08)
    monkeypatch.setenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", "0.0")
    assert manager.context_onboard_byte_budget == 0
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)

    # Explicit GiB override uses finite values and falls back on overflowing inputs.
    monkeypatch.setenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", "16")
    assert manager.context_onboard_byte_budget == 16 * gib
    for bad_gib in ("inf", "1e309", "1e308", "nan"):
        monkeypatch.setenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", bad_gib)
        assert manager.context_onboard_byte_budget == int(250 * gib * 0.15)


def test_write_through_onboard_byte_budget_disables_cap_when_host_reserve_is_zero(
    monkeypatch,
):
    """Verify write-through disables the byte cap at zero reserve and honors overrides."""
    gib = 1 << 30
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_RESERVE_SHARE", raising=False)
    caches = [_FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK]) for _ in range(4)]
    manager = _manager(*caches, prefetch_limit=2)
    manager._host_cache_quota = 185 * gib
    manager._disk_write_through = True
    manager._host_reserve_fraction = 0.0
    manager.get_cache_bytes_per_token = lambda: 20 * gib // 1024
    manager.impl.has_disk_resident_prefix.return_value = True

    # Under write-through with host_reserve_fraction=0.0, large prompts pipeline to 2 * limit.
    assert manager.context_onboard_byte_budget == 0
    reqs = [
        _context_request(500 + i, lora_task_id=None, cache_salt=None, prompt_len=1024)
        for i in range(4)
    ]
    executor = _executor(manager, reqs)
    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.num_context_onboards == 2
    assert manager.num_ready_context_onboards == 0

    # First two finish into ready holds; 2 * limit = 4 launches the next two concurrently.
    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.num_ready_context_onboards == 2
    assert manager.num_context_onboards == 2

    # Positive _host_reserve_fraction under write-through enforces the dynamic byte budget.
    manager._host_reserve_fraction = 0.12
    assert manager.context_onboard_byte_budget == int(185 * gib * 0.12)
    manager._host_reserve_fraction = 0.25
    assert manager.context_onboard_byte_budget == int(185 * gib * 0.25)

    # Explicit reserve share scales positive reserve_fraction under write-through.
    monkeypatch.setenv("TLLM_KV_ONBOARD_RESERVE_SHARE", "0.5")
    assert manager.context_onboard_byte_budget == int(185 * gib * 0.25 * 0.5)
    monkeypatch.delenv("TLLM_KV_ONBOARD_RESERVE_SHARE", raising=False)

    # Env and attribute overrides take precedence when _host_reserve_fraction == 0.0.
    manager._host_reserve_fraction = 0.0
    monkeypatch.setenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", "0.10")
    assert manager.context_onboard_byte_budget == int(185 * gib * 0.10)
    monkeypatch.setenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", "32")
    assert manager.context_onboard_byte_budget == 32 * gib
    monkeypatch.setenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", "0")
    assert manager.context_onboard_byte_budget == 0
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    manager._context_onboard_byte_budget = 24 * gib
    assert manager.context_onboard_byte_budget == 24 * gib


def test_dynamic_onboard_byte_budget_gates_concurrent_burst_without_bypass(monkeypatch):
    """Verify dynamic reserve budget stops mid-burst prefetching without sync bypass."""
    gib = 1 << 30
    monkeypatch.setattr(py_executor_module.time, "monotonic", lambda: 100.0)
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_RESERVE_SHARE", raising=False)
    caches = [_FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK]) for _ in range(4)]
    manager = _manager(*caches, prefetch_limit=4)
    manager._host_cache_quota = 250 * gib
    # 12 GiB/req fits two requests (24 GiB <= 25 GiB) and defers the third (36 GiB).
    manager.get_cache_bytes_per_token = lambda: 12 * gib // 1024
    manager.impl.has_disk_resident_prefix.return_value = True

    reqs = [
        _context_request(200 + i, lora_task_id=None, cache_salt=None, prompt_len=1024)
        for i in range(4)
    ]
    executor = _executor(manager, reqs)

    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.context_onboard_byte_budget == 25 * gib
    assert manager.num_context_onboards == 2
    assert manager.inflight_and_ready_onboard_bytes == 24 * gib
    assert all(r.py_kv_onboard_pending for r in reqs)
    assert not any(manager.is_context_onboard_bypassed(r.py_request_id) for r in reqs)

    # First two finish into ready holds (24 GiB); 3rd and 4th wait until consumption.
    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.num_context_onboards == 0
    assert manager.num_ready_context_onboards == 2
    assert not reqs[0].py_kv_onboard_pending
    assert not reqs[1].py_kv_onboard_pending
    assert reqs[2].py_kv_onboard_pending
    assert reqs[3].py_kv_onboard_pending

    # Releasing both ready holds frees budget so 3rd and 4th launch cleanly.
    manager.release_ready_context_onboard(200)
    manager.release_ready_context_onboard(201)
    executor.active_requests = reqs[2:]
    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.num_context_onboards == 2


def test_dynamic_onboard_byte_budget_allows_single_giant_request_deadlock_free(monkeypatch):
    """Verify a single oversized request starts when no other onboard is held."""
    gib = 1 << 30
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_RESERVE_SHARE", raising=False)
    giant_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    second_cache = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    manager = _manager(giant_cache, second_cache, prefetch_limit=4)
    manager._host_cache_quota = 250 * gib
    manager.get_cache_bytes_per_token = lambda: 45 * gib // 1024
    manager.impl.has_disk_resident_prefix.return_value = True

    giant = _context_request(301, lora_task_id=None, cache_salt=None, prompt_len=1024)
    second = _context_request(302, lora_task_id=None, cache_salt=None, prompt_len=1024)
    executor = _executor(manager, [giant, second])

    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.num_context_onboards == 1
    assert manager.is_context_onboard_inflight(301)
    assert not manager.is_context_onboard_inflight(302)
    assert giant.py_kv_onboard_pending
    assert second.py_kv_onboard_pending
    assert not manager.is_context_onboard_bypassed(301)


def test_jit_guard_respects_dynamic_onboard_byte_budget(monkeypatch):
    """Verify the JIT pre-admission guard defers without exceeding dynamic byte budget."""
    gib = 1 << 30
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_RESERVE_SHARE", raising=False)
    c1 = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    c2 = _FakeKvCache([DiskReadStatus.PENDING, DiskReadStatus.OK])
    manager = _manager(c1, c2, prefetch_limit=4)
    manager._host_cache_quota = 250 * gib
    manager.get_cache_bytes_per_token = lambda: 20 * gib // 1024
    manager.impl.has_disk_resident_prefix.return_value = True

    req1 = _context_request(401, lora_task_id=None, cache_salt=None, prompt_len=1024)
    req2 = _context_request(402, lora_task_id=None, cache_salt=None, prompt_len=1024)
    assert manager.start_context_onboard(req1)
    assert manager.inflight_and_ready_onboard_bytes == 20 * gib

    # 20 GiB + 20 GiB > 25 GiB budget: JIT guard defers req2 without launching it.
    assert manager.should_defer_context_for_disk_onboard(req2) is True
    assert req2.py_kv_onboard_pending is True
    assert manager.num_context_onboards == 1
    assert not manager.is_context_onboard_inflight(402)


def _make_evicting_onboard_harness(
    *,
    host_capacity: int,
    prefetch_limit: int,
    max_batch_size: int = 8,
    delay_polls: int = 2,
    resize_fail_ids: set[int] | None = None,
    scheduler_kwargs: dict | None = None,
):
    host_lru: list[int] = []
    fail_ids: set[int] = set()
    fail_resize = set(resize_fail_ids or ())

    class _TrackedCache(_FakeKvCache):
        def __init__(self, key: int):
            super().__init__([])
            self._key = key

        def prefetch(self, target):
            self.prefetch_targets.append(target)
            if self._key in host_lru:
                host_lru.remove(self._key)
                host_lru.append(self._key)
                self.statuses = [DiskReadStatus.OK]
            else:
                if len(host_lru) >= host_capacity:
                    host_lru.pop(0)
                host_lru.append(self._key)
                self.statuses = [DiskReadStatus.PENDING] * delay_polls + [DiskReadStatus.OK]
            return True

    manager = _manager(prefetch_limit=prefetch_limit)
    manager.__dict__.update(
        _host_reserve_fraction=0.0,
        dkv=None,
        tokens_per_block=64,
        max_beam_width=1,
        block_reuse_policy=BlockReusePolicy.ALL_REUSABLE,
        enable_partial_reuse=True,
        enable_joint_kv_cache_reuse=False,
        num_extra_kv_tokens=0,
        _spec_recompute_tail=0,
        _has_cp_helix=False,
        inforward_snapshot_rows=0,
        is_vswa=False,
        can_share_inflight_prefix=False,
        _completion_waiter=None,
        _completion_waiter_seq=None,
        _context_reuse_tokens=lambda req, _lim=None: [req.py_request_id],
        probe_context_reuse=lambda _r: 0,
        context_replay_tokens=lambda _r: None,
        probe_first_new_block_key=lambda _r: None,
        can_resume_fresh_cache=lambda: True,
        resize_context=lambda req, _n: req.py_request_id not in fail_resize,
        try_allocate_generation=lambda _r: True,
    )
    manager.impl.has_disk_resident_prefix = Mock(
        side_effect=lambda _s, toks: toks[0] not in host_lru
    )

    def _start(_scope, toks, target):
        was_host = toks[0] in host_lru
        cache = _TrackedCache(toks[0])
        cache.prefetch(target)
        return (cache, 0 if was_host else 1)

    def _prepare(req):
        if req.py_request_id in fail_ids:
            return False
        manager.kv_cache_map[req.py_request_id] = _TrackedCache(req.py_request_id)
        manager.release_ready_context_onboard(req.py_request_id, admitted=True)
        return True

    manager.impl.start_prefetch_reuse = Mock(side_effect=_start)
    manager.prepare_context = Mock(side_effect=_prepare)
    sched = KVCacheV2Scheduler(
        max_batch_size=max_batch_size,
        max_num_tokens=1024,
        kv_cache_manager=manager,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        **(scheduler_kwargs or {}),
    )
    return manager, sched, fail_ids


@pytest.mark.parametrize("prefetch_limit", [1, 2])
def test_eviction_protection_admits_competing_prefixes_with_single_slot_host(prefetch_limit):
    """Verify delayed competing reads with one-prefix host capacity admit both requests."""
    manager, sched, _ = _make_evicting_onboard_harness(
        host_capacity=1, prefetch_limit=prefetch_limit
    )
    executor = _executor(manager, [_make_v2_ctx_request(1), _make_v2_ctx_request(2)])
    executor.scheduler = sched
    admitted: list[int] = []
    for _ in range(14):
        PyExecutor._prefetch_for_context_requests(executor)
        for req in sched.schedule_request(executor.active_requests, set()).context_requests:
            admitted.append(req.py_request_id)
            executor.active_requests.remove(req)
        if len(admitted) == 2:
            break
    assert set(admitted) == {1, 2}


def test_eviction_protection_overlap_blocked_failed_limits_and_order():
    """Verify normal overlap when both fit, blocked/failed end-of-pass, limits, and order."""
    # Normal overlap when both prefixes fit in host memory.
    manager, sched, _ = _make_evicting_onboard_harness(host_capacity=2, prefetch_limit=1)
    executor = _executor(manager, [_make_v2_ctx_request(1), _make_v2_ctx_request(2)])
    executor.scheduler = sched
    for _ in range(2):
        PyExecutor._prefetch_for_context_requests(executor)
        assert sched.schedule_request(executor.active_requests, set()).context_requests == []
    PyExecutor._prefetch_for_context_requests(executor)
    assert manager.is_context_onboard_inflight(2)
    assert [
        r.py_request_id
        for r in sched.schedule_request(executor.active_requests, set()).context_requests
    ] == [1]
    assert manager._ready_onboard_evictions == 0

    # Blocked and failing requests end protection after the pass and do not starve an eligible peer.
    manager, sched, fail_ids = _make_evicting_onboard_harness(host_capacity=1, prefetch_limit=1)
    fail_ids.add(10)
    blocked = _make_v2_ctx_request(12)
    blocked.state = LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER
    blocked.state_value = blocked.state.value
    executor = _executor(manager, [blocked, _make_v2_ctx_request(10), _make_v2_ctx_request(11)])
    executor.scheduler = sched
    admitted: list[int] = []
    for _ in range(20):
        PyExecutor._prefetch_for_context_requests(executor)
        out = sched.schedule_request(executor.active_requests, set())
        assert manager._protected_ready_onboard_req_id is None
        admitted.extend(r.py_request_id for r in out.context_requests)
        if 11 in admitted:
            break
    assert 11 in admitted

    # Admission failure after cache creation rolls back the cache, records the failed protected
    # ID, and gives an unfailed peer launch priority.
    manager, sched, _ = _make_evicting_onboard_harness(
        host_capacity=2, prefetch_limit=1, delay_polls=1, resize_fail_ids={15}
    )
    req_fail = _make_v2_ctx_request(15)
    req_peer = _make_v2_ctx_request(16, onboard_pending=True)
    assert manager.start_context_onboard(req_fail) and manager.poll_context_onboards() == [req_fail]
    manager._ready_onboard_evictions = 2
    executor = _executor(manager, [req_fail, req_peer])
    executor.scheduler = sched
    PyExecutor._prefetch_for_context_requests(executor)
    assert manager._protected_ready_onboard_req_id == 15
    assert sched.schedule_request(executor.active_requests, set()).context_requests == []
    manager.prepare_context.assert_called_once_with(req_fail)
    manager.index_mapper.remove_sequence.assert_called_once_with(15)
    assert 15 not in manager.kv_cache_map
    assert 15 in manager._failed_protected_onboard_ids
    assert manager._protected_ready_onboard_req_id is None
    assert manager.onboard_launch_priority(req_peer, sched) == 0
    assert manager.onboard_launch_priority(req_fail, sched) == 1
    manager._protected_ready_onboard_req_id = 15
    req_fail.is_finished = True
    manager.free_resources(req_fail)
    assert manager._protected_ready_onboard_req_id is None
    assert 15 not in manager._failed_protected_onboard_ids

    # Protection respects completion order and max_batch_size.
    manager, sched, _ = _make_evicting_onboard_harness(
        host_capacity=2, prefetch_limit=2, max_batch_size=1, delay_polls=1
    )
    req_a, req_b = _make_v2_ctx_request(20), _make_v2_ctx_request(21)
    assert manager.start_context_onboard(req_b) and manager.poll_context_onboards() == [req_b]
    assert manager.start_context_onboard(req_a) and manager.poll_context_onboards() == [req_a]
    manager._ready_onboard_evictions = 2
    executor = _executor(manager, [req_a, req_b])
    executor.scheduler = sched
    PyExecutor._prefetch_for_context_requests(executor)
    assert manager._protected_ready_onboard_req_id == 21
    assert [
        r.py_request_id
        for r in sched.schedule_request(executor.active_requests, set()).context_requests
    ] == [21]
    assert manager._protected_ready_onboard_req_id is None


def test_eviction_protection_overrides_shortest_first_and_demotion():
    """Verify admission protection keeps its slot under shortest-first, starvation, and demotion."""
    for scheduler_kwargs, ids, estimates, since_iters in (
        (
            {"context_scheduling_policy": ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST},
            (30, 31),
            (None, None),
            (None, None),
        ),
        (
            {
                "ctx_chunk_config": (None, 64),
                "context_demote_uncached_tokens": 128,
                "exact_context_demotion": True,
            },
            (40, 41),
            (64, 256),
            (None, None),
        ),
        (
            {
                "ctx_chunk_config": (None, 64),
                "context_demote_uncached_tokens": 128,
                "exact_context_demotion": True,
            },
            (50, 51),
            (64, 64),
            (None, None),
        ),
        (
            {
                "context_scheduling_policy": ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
                "ctx_chunk_config": (None, 64),
                "context_starvation_iterations": 2,
            },
            (60, 61),
            (None, None),
            (5, 1),
        ),
        (
            {
                "context_scheduling_policy": ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
                "ctx_chunk_config": (None, 64),
                "context_starvation_iterations": 2,
            },
            (70, 71),
            (None, None),
            (1, None),
        ),
    ):
        short_id, long_id = ids
        short_est, long_est = estimates
        short_since, long_since = since_iters
        manager, sched, _ = _make_evicting_onboard_harness(
            host_capacity=2,
            prefetch_limit=2,
            max_batch_size=1,
            delay_polls=1,
            scheduler_kwargs=scheduler_kwargs,
        )
        req_short = _make_v2_ctx_request(short_id, prompt_len=64, uncached_prefill_tokens=short_est)
        req_long = _make_v2_ctx_request(long_id, prompt_len=256, uncached_prefill_tokens=long_est)
        if short_since is not None or long_since is not None:
            sched._sched_iter = 10
            req_short.py_ctx_sched_since_iter = short_since
            req_long.py_ctx_sched_since_iter = long_since
        assert manager.start_context_onboard(req_long) and manager.poll_context_onboards() == [
            req_long
        ]
        assert manager.start_context_onboard(req_short) and manager.poll_context_onboards() == [
            req_short
        ]
        manager._ready_onboard_evictions = 2
        executor = _executor(manager, [req_short, req_long])
        executor.scheduler = sched
        PyExecutor._prefetch_for_context_requests(executor)
        assert manager._protected_ready_onboard_req_id == long_id
        assert [
            r.py_request_id
            for r in sched.schedule_request(executor.active_requests, set()).context_requests
        ] == [long_id]
        assert manager._protected_ready_onboard_req_id is None


def test_scheduler_preserves_srpt_age_demote_skips_and_protection_across_onboard_and_adp_hold():
    """Verify onboarding holds keep SRPT age and demotion skips, and ADP hold keeps protection."""
    _, sched, _ = _make_evicting_onboard_harness(
        host_capacity=2,
        prefetch_limit=2,
        scheduler_kwargs={
            "context_scheduling_policy": ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            "srpt_aging": True,
            "ctx_chunk_config": (None, 64),
            "context_demote_uncached_tokens": 128,
        },
    )
    req_held = _make_v2_ctx_request(80, prompt_len=256, uncached_prefill_tokens=256)
    req_held.py_kv_onboard_pending = True
    sched._ctx_srpt_waiting_since[80] = 0
    sched._ctx_srpt_arrival_s[80] = 1.0
    sched._ctx_demote_skips[80] = 3
    sched._ctx_demote_released.add(80)
    assert sched.schedule_request([req_held], set()).context_requests == []
    assert sched._ctx_srpt_waiting_since[80] == 0 and sched._ctx_srpt_arrival_s[80] == 1.0
    assert sched._ctx_demote_skips[80] == 3 and 80 in sched._ctx_demote_released

    manager, sched_hold, _ = _make_evicting_onboard_harness(host_capacity=2, prefetch_limit=1)
    manager._ready_onboard_evictions = 2
    manager._protected_ready_onboard_req_id = 82
    sched_hold._adp_prefill_hold = True
    assert sched_hold.schedule_request([_make_v2_ctx_request(82)], set()).context_requests == []
    assert manager._protected_ready_onboard_req_id is None
    assert manager._ready_onboard_evictions == 2
    assert 82 not in manager._failed_protected_onboard_ids
