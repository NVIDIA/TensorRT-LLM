# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``iter_perf_stats_interval`` sampling in ``PyExecutor``.

With ``iter_perf_stats_interval = N`` only every Nth executor iteration builds
an ``IterationStats`` record. These tests call the real ``PyExecutor`` methods
unbound against a minimal fake ``self`` and check that:

* only iterations with ``iter_counter % N == 0`` get a record, and the
  decision only depends on ``iter_counter`` (so all ranks agree);
* ``numNewActiveRequests`` / ``numCompletedRequests`` from skipped iterations
  are folded into the next emitted record, so sums over records stay exact;
* without attention DP, an unsampled batch that drains the executor still
  emits one record, so the carried-over counters are not held back while the
  executor is idle;
* an interval of 1 still builds a record on every iteration;
* KV-cache iteration deltas are keyed on the record's construction iteration,
  so they still line up with sampled records under the overlap scheduler;
* completions of first-token close-outs, which run no batch, are recorded by
  an iteration without a batch under the same rules, once, and under
  attention DP through rank 0.
"""

from __future__ import annotations

import json
import threading
import types
from unittest.mock import MagicMock, patch

import pytest

from tensorrt_llm._torch.pyexecutor.adp_iter_stats import ADPIterStatsBuffer
from tensorrt_llm._torch.pyexecutor.iteration_stats import IterationStatsRecord
from tensorrt_llm._torch.pyexecutor.py_executor import BatchState, PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import RankState
from tensorrt_llm.bindings.executor import InflightBatchingStats, IterationStats
from tensorrt_llm.bindings.internal.batch_manager import KvCacheIterationStats
from tensorrt_llm.metrics.perf import PerfMetricsCollector

pytestmark = pytest.mark.cpu_only


def _build_fake_self(interval: int, *, enabled: bool = True):
    """Minimal ``self`` for the iteration-stats sampling methods."""
    fake = MagicMock()
    fake.enable_iter_perf_stats = enabled
    fake.enable_iter_req_stats = False
    fake.enable_attention_dp = False
    fake.iter_perf_stats_interval = interval
    fake.iter_counter = 0
    fake.active_requests = []
    fake._pending_num_new_active_requests = 0
    fake._pending_num_completed_requests = 0
    fake._has_close_outs_pending_iter_stats = False
    fake._latest_host_step_time_ms = None
    fake._latest_prev_device_step_time_ms = None
    # _get_init_iter_stats: no spec-decode resource manager / spec config.
    fake.resource_manager.resource_managers.get.return_value = None
    fake.model_engine.spec_config = None
    fake._moe_load_balancer = None
    fake._get_new_active_requests_queue_latency.return_value = 0.0
    fake.perf_manager.try_compute_gpu_elapsed_time_ms.return_value = None

    # Bind the real methods under test; everything else stays a mock.
    for name in (
        "_get_init_iter_stats",
        "_init_iter_stats_if_sampled",
        "_take_pending_new_active_requests",
        "_should_flush_skipped_iter_stats",
    ):
        method = getattr(PyExecutor, name)
        setattr(fake, name, types.MethodType(method, fake))
    # Record what _update_iter_stats receives and pass the stats through.
    fake._update_iter_stats.side_effect = lambda stats, *args, **kwargs: stats
    return fake


def _run_iteration(fake, iter_counter: int, num_new: int):
    """Build the iteration's record and queue its batch."""
    fake.iter_counter = iter_counter
    return fake._take_pending_new_active_requests(fake._init_iter_stats_if_sampled(num_new))


def _process(fake, iter_stats, *, iter_id, finished=(), active=(), from_pool=False):
    batch_state = BatchState(
        scheduled_requests=MagicMock(),
        sample_state=MagicMock(),
        iter_start_time=0.0,
        iter_stats=iter_stats,
        iter_id=iter_id,
        gpu_forward_start_event=MagicMock() if from_pool else None,
        gpu_forward_end_event=MagicMock() if from_pool else None,
        gpu_forward_events_from_perf_pool=from_pool,
    )
    PyExecutor._process_iter_stats(fake, list(finished), list(active), batch_state)
    return batch_state


def _emitted(fake):
    """(stats, num_completed_requests) for every record passed downstream."""
    return [(call.args[0], call.args[2]) for call in fake._update_iter_stats.call_args_list]


# ---------------------------------------------------------------------------
# _init_iter_stats_if_sampled
# ---------------------------------------------------------------------------


def test_disabled_stats_never_sample_or_accumulate():
    fake = _build_fake_self(interval=1, enabled=False)
    assert _run_iteration(fake, 0, num_new=3) is None
    assert fake._pending_num_new_active_requests == 0


def test_interval_one_samples_every_iteration():
    fake = _build_fake_self(interval=1)
    for it, num_new in enumerate([2, 0, 5]):
        stats = _run_iteration(fake, it, num_new)
        assert stats is not None
        assert stats.iter == it
        assert stats.num_new_active_requests == num_new
    assert fake._pending_num_new_active_requests == 0


def test_interval_samples_every_nth_iteration_and_folds_new_requests():
    fake = _build_fake_self(interval=4)
    new_per_iter = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    sampled = {}
    for it, num_new in enumerate(new_per_iter):
        stats = _run_iteration(fake, it, num_new)
        if stats is not None:
            sampled[it] = stats.num_new_active_requests

    assert list(sampled) == [0, 4, 8]
    # Each record covers its own iteration plus the skipped ones before it.
    assert sampled == {0: 1, 4: 2 + 3 + 4 + 5, 8: 6 + 7 + 8 + 9}
    assert sum(sampled.values()) == sum(new_per_iter)
    assert fake._pending_num_new_active_requests == 0
    # A sampled record dropped with an unqueued batch leaves its count pending.
    fake.iter_counter = 12
    assert fake._init_iter_stats_if_sampled(10) is not None
    assert _run_iteration(fake, 16, num_new=1).num_new_active_requests == 10 + 1


# ---------------------------------------------------------------------------
# _process_iter_stats
# ---------------------------------------------------------------------------


def test_skipped_batches_fold_completed_requests_into_next_record():
    fake = _build_fake_self(interval=3)
    still_running = [MagicMock()]
    finished_per_iter = [1, 2, 0, 4, 1, 3]
    for it, num_finished in enumerate(finished_per_iter):
        iter_stats = _run_iteration(fake, it, num_new=0)
        _process(
            fake,
            iter_stats,
            iter_id=it,
            finished=[MagicMock()] * num_finished,
            active=still_running,
        )

    emitted = _emitted(fake)
    assert [stats.iter for stats, _ in emitted] == [0, 3]
    assert [completed for _, completed in emitted] == [1, 2 + 0 + 4]
    # Iterations 4 and 5 are still pending for the next record.
    assert fake._pending_num_completed_requests == 1 + 3
    assert fake._append_iter_stats.call_count == 2


def test_skipped_batch_releases_borrowed_forward_events():
    fake = _build_fake_self(interval=2)
    _process(fake, None, iter_id=1, active=[MagicMock()], from_pool=True)
    fake.perf_manager.release_forward_timing_events.assert_called_once()
    fake._update_iter_stats.assert_not_called()
    fake._append_iter_stats.assert_not_called()


def test_draining_skipped_batch_emits_record_with_carried_counters():
    fake = _build_fake_self(interval=4)
    # Iteration 0 is sampled; iterations 1-2 are skipped and admit/finish work.
    for it, (num_new, num_finished) in enumerate([(2, 0), (1, 1), (0, 1)]):
        iter_stats = _run_iteration(fake, it, num_new)
        _process(
            fake,
            iter_stats,
            iter_id=it,
            finished=[MagicMock()] * num_finished,
            active=[MagicMock()],
        )
    # Iteration 3 is skipped and finishes the last active request.
    iter_stats = _run_iteration(fake, 3, num_new=0)
    assert iter_stats is None
    _process(fake, iter_stats, iter_id=3, finished=[MagicMock()], active=[])

    emitted = _emitted(fake)
    assert [stats.iter for stats, _ in emitted] == [0, 3]
    drain_stats, drain_completed = emitted[-1]
    assert drain_completed == 1 + 1 + 1
    assert drain_stats.num_new_active_requests == 1
    assert drain_stats.num_active_requests == 0
    assert fake._pending_num_completed_requests == 0
    assert fake._pending_num_new_active_requests == 0


def test_draining_skipped_batch_without_pending_counters_emits_nothing():
    fake = _build_fake_self(interval=4)
    _process(fake, None, iter_id=5, finished=[], active=[])
    fake._update_iter_stats.assert_not_called()


def test_attention_dp_never_flushes_unsampled_batch():
    """Under attention DP the drain decision is rank-local, so it is skipped."""
    fake = _build_fake_self(interval=4)
    fake.enable_attention_dp = True
    _process(fake, None, iter_id=3, finished=[MagicMock()], active=[])
    fake._update_iter_stats.assert_not_called()
    assert fake._pending_num_completed_requests == 1


def test_interval_one_never_flushes_unsampled_batch():
    """With the default interval, a batch without stats keeps the old early return."""
    fake = _build_fake_self(interval=1)
    _process(fake, None, iter_id=7, finished=[MagicMock()], active=[])
    fake._update_iter_stats.assert_not_called()
    fake._append_iter_stats.assert_not_called()


def test_overlap_record_excludes_the_batch_already_running():
    """The running batch reaches the queued-work scan through both hops."""
    current_batch = MagicMock()
    current_batch.all_requests.return_value = []

    fake = _build_fake_self(interval=1)
    fake.previous_batch = MagicMock()
    PyExecutor._process_previous_batch(fake, current_batch)
    assert fake._process_iter_stats.call_args.kwargs == {"current_batch": current_batch}

    fake = _build_fake_self(interval=1)
    batch_state = BatchState(
        scheduled_requests=MagicMock(),
        sample_state=MagicMock(),
        iter_start_time=0.0,
        iter_stats=_run_iteration(fake, 0, num_new=0),
        iter_id=0,
    )
    PyExecutor._process_iter_stats(fake, [], [], batch_state, current_batch=current_batch)
    assert fake._update_iter_stats.call_args.kwargs == {"current_batch": current_batch}


# ---------------------------------------------------------------------------
# _process_close_out_iter_stats
# ---------------------------------------------------------------------------


def _with_close_outs(fake: MagicMock, num_closed: int) -> MagicMock:
    """``fake`` after first-token close-outs left ``num_closed`` completions pending."""
    fake._process_iter_stats = types.MethodType(PyExecutor._process_iter_stats, fake)
    fake._pending_num_completed_requests += num_closed
    fake._has_close_outs_pending_iter_stats = True
    return fake


def _run_iteration_without_batch(fake: MagicMock, iter_counter: int) -> None:
    fake.iter_counter = iter_counter
    PyExecutor._process_close_out_iter_stats(fake, fake._init_iter_stats_if_sampled(0), 0.0)


def _record_completed(
    stats: IterationStats, _iter_latency_ms: float, num_completed_requests: int, *_args, **_kwargs
) -> IterationStats:
    stats.num_completed_requests = num_completed_requests
    return stats


def test_close_outs_are_recorded_once_by_an_iteration_without_a_batch() -> None:
    fake = _with_close_outs(_build_fake_self(interval=1), num_closed=2)
    _run_iteration_without_batch(fake, 5)
    _run_iteration_without_batch(fake, 6)
    assert [(stats.iter, completed) for stats, completed in _emitted(fake)] == [(5, 2)]


def test_close_outs_in_an_unsampled_iteration_follow_the_interval_rules() -> None:
    """Carried while requests remain active, then reported by the next sampled
    iteration; with no active request left, a drain record reports them at once."""
    fake = _with_close_outs(_build_fake_self(interval=4), num_closed=2)
    fake.active_requests = [MagicMock()]
    _run_iteration_without_batch(fake, 1)
    assert _emitted(fake) == []
    _run_iteration_without_batch(fake, 4)
    assert [(stats.iter, completed) for stats, completed in _emitted(fake)] == [(4, 2)]

    drained = _with_close_outs(_build_fake_self(interval=4), num_closed=3)
    _run_iteration_without_batch(drained, 1)
    _run_iteration_without_batch(drained, 2)
    assert [(stats.iter, completed) for stats, completed in _emitted(drained)] == [(1, 3)]


def test_close_outs_under_attention_dp_are_fanned_out_once_through_rank0() -> None:
    """Only rank 0 reports them, as it owns the completion counts. Its record
    is fanned out once the next exchange has collected the other rank's zero
    payload, and never again."""
    buffers = [ADPIterStatsBuffer(), ADPIterStatsBuffer()]
    for rank, buffer in enumerate(buffers):
        fake = _build_fake_self(interval=1)
        fake.enable_attention_dp = True
        fake.dist.rank = rank
        fake._adp_iter_stats = buffer
        fake._latest_kv_iter_stats = None
        fake._update_iter_stats.side_effect = _record_completed
        if PyExecutor._reports_completions.fget(fake):
            _with_close_outs(fake, num_closed=2)
        _run_iteration_without_batch(fake, 9)

    def exchange() -> list:
        states = []
        for rank, buffer in enumerate(buffers):
            payload = buffer.next_payload()
            states.append(
                RankState(rank=rank)
                if payload is None
                else RankState(rank=rank, iter_stats=payload)
            )
        return [buffer.finalize(states, is_rank0=rank == 0) for rank, buffer in enumerate(buffers)]

    first, second, third = exchange(), exchange(), exchange()
    assert first == [[], []]
    rank0_rows, rank1_rows = second
    assert rank1_rows == []
    assert [
        (row["attentionDpRank"], row["iter"], row["numCompletedRequests"])
        for row in map(json.loads, rank0_rows)
    ] == [(0, 9, 2), (1, 9, 0)]
    assert third == [[], []]


def test_close_out_record_is_not_replaced_by_the_queue_snapshot_of_its_iteration() -> None:
    """The tail of an iteration without a batch also takes a queue snapshot.
    The close-out record already is that iteration's record: under attention
    DP a snapshot of the same iteration would replace it before its fanout,
    and its completions with it."""
    fake = _with_close_outs(_build_fake_self(interval=1), num_closed=2)
    fake.enable_attention_dp = True
    fake.is_shutdown = False
    fake.dist.rank = 0
    fake._adp_iter_stats = ADPIterStatsBuffer()
    fake._latest_kv_iter_stats = None
    fake._update_iter_stats.side_effect = _record_completed
    fake._quiescent_stats_iter = None

    _run_iteration_without_batch(fake, 9)
    PyExecutor._maybe_emit_quiescent_stats(fake, engine_idle=False)

    fake._build_quiescent_stats.assert_not_called()
    payload = fake._adp_iter_stats.next_payload()
    rows = fake._adp_iter_stats.finalize([RankState(rank=0, iter_stats=payload)], is_rank0=True)
    assert [
        (row["iter"], row["numCompletedRequests"], "isQueueSnapshot" in row)
        for row in map(json.loads, rows)
    ] == [(9, 2, False)]

    # Without a record (an unsampled iteration that keeps the completions
    # pending), the iteration's snapshot is still due.
    carried = _with_close_outs(_build_fake_self(interval=4), num_closed=1)
    carried.active_requests = [MagicMock()]
    carried._quiescent_stats_iter = None
    _run_iteration_without_batch(carried, 1)
    assert carried._quiescent_stats_iter is None


# ---------------------------------------------------------------------------
# _update_iter_stats: KV-cache iteration stats interval
# ---------------------------------------------------------------------------


def _kv_update_fake(kv_interval: int):
    kv_cache_manager = MagicMock()
    kv_cache_manager.get_kv_cache_stats.return_value = types.SimpleNamespace(
        max_num_blocks=8,
        free_num_blocks=4,
        used_num_blocks=4,
        tokens_per_block=32,
        alloc_total_blocks=4,
        alloc_new_blocks=4,
        reused_blocks=0,
        missed_blocks=4,
        cache_hit_rate=0.0,
    )
    delta = KvCacheIterationStats()
    delta.iter_reused_blocks = 3
    kv_cache_manager.get_iteration_stats.return_value = {32: delta}

    fake = MagicMock()
    fake._perf_metrics = PerfMetricsCollector()
    fake.dist.rank = 0
    fake.global_rank = 0
    fake.max_num_active_requests = 8
    fake.enable_attention_dp = False
    fake.executor_request_queue.get_request_queue_size.return_value = 0
    fake.executor_request_queue.get_request_queue.return_value.queue = []
    fake.waiting_queue = FCFSWaitingQueue()
    fake.resource_manager.resource_managers.get.return_value = kv_cache_manager
    fake._kv_iter_stats_interval = kv_interval
    fake._last_kv_iter_stats_fetch_iter = None
    from tensorrt_llm._torch.pyexecutor.py_executor import _GpuMemUsageSampler

    fake._is_stats_dummy_request = PyExecutor._is_stats_dummy_request
    fake._gpu_mem_usage_sampler = _GpuMemUsageSampler()
    return fake, kv_cache_manager


def _update(fake, stats_iter: int, **kwargs):
    stats = IterationStats()
    stats.inflight_batching_stats = InflightBatchingStats()
    stats.iter = stats_iter
    scheduled_batch = types.SimpleNamespace(
        context_requests=[],
        generation_requests=[],
        paused_requests=[],
        recompute_paused_requests=[],
        num_context_requests=0,
        num_generation_requests=0,
    )
    with patch(
        "tensorrt_llm._torch.pyexecutor.py_executor.torch.cuda.mem_get_info",
        return_value=(1 << 30, 1 << 30),
    ):
        PyExecutor._update_iter_stats(
            fake,
            stats,
            iter_latency_ms=1.0,
            num_completed_requests=0,
            scheduled_batch=scheduled_batch,
            micro_batch_id=0,
            **kwargs,
        )
    return fake._latest_kv_iter_stats


def test_kv_iteration_stats_follow_construction_iter_not_live_counter():
    """Overlap consumes batch k in loop k+1; the KV interval must match k."""
    fake, kv_cache_manager = _kv_update_fake(kv_interval=4)
    fetched = {}
    for stats_iter in (0, 4, 8):
        # Live counter one ahead, as under the overlap scheduler.
        fake.iter_counter = stats_iter + 1
        fetched[stats_iter] = _update(fake, stats_iter)
    assert fetched == {
        iteration: kv_cache_manager.get_iteration_stats.return_value for iteration in (0, 4, 8)
    }
    assert fake._perf_metrics.latest_rank["kvCacheIterationStats"]["32"]["iterReusedBlocks"] == 3
    assert kv_cache_manager.get_iteration_stats.call_count == 3


def test_kv_iteration_stats_skip_non_interval_records_and_duplicates():
    fake, kv_cache_manager = _kv_update_fake(kv_interval=4)
    fake.iter_counter = 100
    assert _update(fake, 6) is None
    assert _update(fake, 8) is kv_cache_manager.get_iteration_stats.return_value
    # A second record for the same iteration must not drain the deltas again.
    assert _update(fake, 8) is None
    assert kv_cache_manager.get_iteration_stats.call_count == 1


def test_queue_snapshot_leaves_kv_iteration_stats_to_measured_records():
    """A snapshot neither fetches the KV deltas nor clears or advances the fetch state."""
    fake, kv_cache_manager = _kv_update_fake(kv_interval=4)
    deltas = kv_cache_manager.get_iteration_stats.return_value
    fake.iter_counter = 100
    assert _update(fake, 4) is deltas
    rank_snapshot = fake._perf_metrics.latest_rank

    # On an interval iteration a snapshot must not fetch (fetching resets the
    # native deltas); off the interval it must not clear the latest stats.
    fake._fill_kv_host_stats.reset_mock()
    fake._take_scheduling_counters.reset_mock()
    for stats_iter in (8, 9):
        assert _update(fake, stats_iter, consume_deltas=False) is deltas
    assert kv_cache_manager.get_iteration_stats.call_count == 1
    assert fake._last_kv_iter_stats_fetch_iter == 4
    # Nor does it take the other counters that reset when read.
    assert [call.args[2] for call in fake._fill_kv_host_stats.call_args_list] == [False, False]
    fake._take_scheduling_counters.assert_not_called()
    # Nor does it collect a new rank snapshot, which would carry iteration 4's deltas again.
    assert fake._perf_metrics.latest_rank is rank_snapshot

    # The measured record of iteration 8 still gets its fetch.
    assert _update(fake, 8) is deltas
    assert fake._perf_metrics.latest_rank["batchIter"] == 8
    assert kv_cache_manager.get_iteration_stats.call_count == 2
    assert fake._last_kv_iter_stats_fetch_iter == 8
    assert fake._fill_kv_host_stats.call_args.args[2] is True
    fake._take_scheduling_counters.assert_called_once()


def test_v2_report_folds_secondary_draft_disk_page_stats() -> None:
    """V2 reports fold secondary draft and cross disk page stats into the primary report."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache_stats import (
        DiskIoIterationStats,
        KVCacheV2IterationStatsReport,
    )
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType

    fake, kv_cache_manager = _kv_update_fake(kv_interval=1)
    fake.iter_counter = 0
    kv_cache_manager.get_iteration_stats.return_value = KVCacheV2IterationStatsReport(
        by_window_size={},
        by_pool_group={},
        disk_io_stats=DiskIoIterationStats(
            reserve_evicted_pages=1,
            reserve_deferred_pages=2,
            failed_pages=3,
            retained_copies=4,
        ),
    )

    draft_mgr = object.__new__(KVCacheManagerV2)
    draft_mgr.drain_secondary_disk_page_stats = MagicMock(
        return_value=DiskIoIterationStats(
            reserve_evicted_pages=4,
            reserve_deferred_pages=1,
            failed_pages=5,
            retained_copies=6,
        )
    )
    cross_mgr = object.__new__(KVCacheManagerV2)
    cross_mgr.drain_secondary_disk_page_stats = MagicMock(
        return_value=DiskIoIterationStats(
            reserve_evicted_pages=10,
            reserve_deferred_pages=3,
            failed_pages=7,
            retained_copies=8,
        )
    )
    fake.draft_kv_cache_manager = draft_mgr
    fake.resource_manager.get_resource_manager.side_effect = (
        lambda key: cross_mgr
        if key == ResourceManagerType.CROSS_KV_CACHE_MANAGER
        else kv_cache_manager
    )

    report = _update(fake, 0)
    assert isinstance(report, KVCacheV2IterationStatsReport)
    assert report.disk_io_stats is not None
    assert report.disk_io_stats.reserve_evicted_pages == 15
    assert report.disk_io_stats.reserve_deferred_pages == 6
    assert report.disk_io_stats.failed_pages == 15
    assert report.disk_io_stats.retained_copies == 18
    iter_disk_io = fake._perf_metrics.latest_rank["iterDiskIo"]
    assert iter_disk_io["reserveEvictedPages"] == 15
    assert iter_disk_io["reserveDeferredPages"] == 6
    assert iter_disk_io["failedPages"] == 15
    assert iter_disk_io["retainedCopies"] == 18
    draft_mgr.drain_secondary_disk_page_stats.assert_called_once_with()
    cross_mgr.drain_secondary_disk_page_stats.assert_called_once_with()


@pytest.mark.parametrize("consume_deltas", [True, False])
def test_page_table_counters_are_taken_only_by_measured_records(consume_deltas):
    """Reading the page-table counters resets them; the slab size is a plain gauge."""
    kv_cache_manager = MagicMock()
    kv_cache_manager.host_slab_bytes.return_value = 4096
    kv_cache_manager.take_page_table_stats.return_value = (1, 2, 3, 4.5)
    kv_stats = types.SimpleNamespace(num_page_table_reuses=0)

    PyExecutor._fill_kv_host_stats(
        types.SimpleNamespace(_is_kv_manager_v2=True), kv_stats, kv_cache_manager, consume_deltas
    )

    assert kv_stats.host_slab_bytes == 4096
    assert kv_cache_manager.take_page_table_stats.call_count == int(consume_deltas)
    assert kv_stats.num_page_table_reuses == int(consume_deltas)


def test_zero_duration_row_does_not_repeat_the_latest_kv_iteration_stats():
    """A queue snapshot must not repeat the KV deltas of the last measured record."""
    fake = types.SimpleNamespace(
        enable_attention_dp=False,
        enable_iter_perf_stats=True,
        _fmha_step_stats_enabled=False,
        disable_overlap_scheduler=True,
        dist=types.SimpleNamespace(pp_size=1, tp_size=1),
        max_stats_len=1000,
        stats=[],
        stats_lock=threading.Lock(),
        _latest_kv_iter_stats={32: "deltas"},
        _latest_host_step_time_ms=6.0,
        _latest_prev_device_step_time_ms=4.0,
        _take_mm_encoder_stats=lambda: None,
    )
    fake._stats_scheduler_mode = PyExecutor._stats_scheduler_mode.__get__(fake)
    stats = IterationStats()

    PyExecutor._append_iter_stats(fake, stats)
    snapshot = PyExecutor._zero_duration_stats_row(fake, stats)

    (measured,) = fake.stats
    assert measured == IterationStatsRecord(
        stats,
        kv_iteration_stats={32: "deltas"},
        host_step_time_ms=6.0,
        prev_device_step_time_ms=4.0,
        scheduler_mode="non_overlap",
    )
    assert snapshot == IterationStatsRecord(
        stats,
        host_step_time_ms=0.0,
        prev_device_step_time_ms=0.0,
        scheduler_mode="non_overlap",
        gpu_forward_time_ms=0.0,
        is_queue_snapshot=True,
    )
