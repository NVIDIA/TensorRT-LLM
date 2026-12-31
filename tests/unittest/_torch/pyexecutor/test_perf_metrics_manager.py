# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from functools import partial
from threading import Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch
from _torch.pyexecutor.executor_test_utils import make_partial_executor

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_multimodal_mixin import MultimodalModelMixin
from tensorrt_llm._torch.pyexecutor.perf_metrics_manager import PerfMetricsManager
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor, _row_with_mm_encoder_stats
from tensorrt_llm._torch.tensor_lru_cache import TensorLRUCache
from tensorrt_llm.llmapi.llm_args import MultimodalConfig

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "enabled,rank,compiled,multimodal",
    [
        (True, 0, False, True),
        (False, 0, False, True),
        (True, 1, False, True),
        (True, 0, True, True),
        (True, 0, False, False),
    ],
)
def test_encoder_timing_callback_installation(enabled, rank, compiled, multimodal):
    model = MultimodalModelMixin() if multimodal else SimpleNamespace(_encoder_forward_context=None)
    model._encoder_forward_context = None
    executor = SimpleNamespace(
        model_engine=SimpleNamespace(model=SimpleNamespace(_orig_mod=model) if compiled else model),
        enable_iter_perf_stats=enabled,
        dist=SimpleNamespace(rank=rank),
        perf_manager=MagicMock(),
    )

    PyExecutor._setup_encoder_perf_metrics(executor)

    expected = (
        executor.perf_manager.record_encoder_forward
        if enabled and rank == 0 and multimodal
        else None
    )
    assert model._encoder_forward_context == expected


class _ReuseCacheModel(MultimodalModelMixin):
    supports_encoder_cache = True


@pytest.mark.parametrize("encoder_cache_max_bytes", [64, 0])
def test_encoder_stats_carry_the_reuse_cache_totals(encoder_cache_max_bytes: int) -> None:
    # With reuse off the cache still exists (it stages encoder outputs) and is not reported.
    cache = TensorLRUCache(64)
    cache.put("stored", torch.zeros(4, dtype=torch.float32))
    assert cache.get("stored") is not None and cache.get("absent") is None
    model = _ReuseCacheModel()
    model.model_config = ModelConfig(
        multimodal_config=MultimodalConfig(encoder_cache_max_bytes=encoder_cache_max_bytes)
    )
    model._multimodal_encoder_cache = cache
    executor = SimpleNamespace(
        model_engine=SimpleNamespace(model=model),
        enable_iter_perf_stats=True,
        dist=SimpleNamespace(rank=0),
        perf_manager=SimpleNamespace(
            record_encoder_forward=None, take_encoder_gpu_times_ms=lambda: []
        ),
    )

    PyExecutor._setup_encoder_perf_metrics(executor)

    expected = {
        "gpuTimesMS": [],
        "cache": {
            "hits": 1,
            "misses": 1,
            "evictions": 0,
            "currentBytes": 16,
            "itemCount": 1,
            "maxBytes": 64,
        },
    }
    assert PyExecutor._take_mm_encoder_stats(executor) == (
        expected if encoder_cache_max_bytes else None
    )


def test_shutdown_releases_encoder_stats_cache() -> None:
    executor = make_partial_executor(
        _closed=False,
        model_engine=object(),
        _resources_released=False,
        _release_execution_resources=MagicMock(return_value=True),
        _mm_encoder_reuse_cache=TensorLRUCache(64),
        perf_manager=PerfMetricsManager(enabled=False),
    )

    executor.shutdown()
    assert executor._mm_encoder_reuse_cache is None
    executor.shutdown()
    assert executor._take_mm_encoder_stats() is None


class _FakeEvent:
    def __init__(self, elapsed_time_ms=0.0):
        self.elapsed_time_ms = elapsed_time_ms
        self.query_calls = 0
        self.synchronize_calls = 0
        self.elapsed_time_calls = 0

    def query(self):
        self.query_calls += 1
        return True

    def synchronize(self):
        self.synchronize_calls += 1

    def elapsed_time(self, _end_event):
        self.elapsed_time_calls += 1
        return self.elapsed_time_ms


def _make_request(events, forward_start_time):
    forward_start, forward_end, sample_end = events
    metric = {"gpu_forward_time": 0, "gpu_sample_time": 0}
    timing = SimpleNamespace(
        step_metrics=[metric],
        ctx_chunk_metrics=[],
        forward_start_time=forward_start_time,
        gpu_forward_start_event=forward_start,
        gpu_forward_end_event=forward_end,
        gpu_sample_end_event=sample_end,
        ctx_gpu_forward_time=None,
        ctx_gpu_sample_time=None,
    )
    return SimpleNamespace(py_perf_timing=timing), metric


def test_encoder_timing_retains_unready_events_and_reports_each_call_once():
    manager = PerfMetricsManager(enabled=False)
    start, end = MagicMock(), MagicMock()
    start.elapsed_time.return_value = 2.5
    end.query.side_effect = [False, True]
    manager.borrow_forward_timing_events = MagicMock(return_value=(start, end))

    with manager.record_encoder_forward():
        start.record.assert_called_once_with()
        end.record.assert_not_called()
    end.record.assert_called_once_with()

    assert manager.take_encoder_gpu_times_ms() == []
    assert manager._forward_event_pool == []
    start.elapsed_time.assert_not_called()

    assert manager.take_encoder_gpu_times_ms() == [2.5]
    assert manager._forward_event_pool == [(start, end)]
    assert manager.take_encoder_gpu_times_ms() == []
    start.synchronize.assert_not_called()
    end.synchronize.assert_not_called()


def test_encoder_timing_discards_failed_events_without_reusing_them():
    manager = PerfMetricsManager(enabled=False)
    start, end = MagicMock(), MagicMock()
    end.query.return_value = True
    start.elapsed_time.side_effect = RuntimeError("invalid event")
    manager._encoder_events = [(start, end)]

    assert manager.take_encoder_gpu_times_ms() == []
    assert manager._encoder_events == []
    assert manager._forward_event_pool == []


def test_encoder_events_are_reused_between_downsampled_stats_records():
    manager = PerfMetricsManager(enabled=False)
    start, end = MagicMock(), MagicMock()
    start.elapsed_time.return_value = 2.5
    end.query.return_value = True
    manager._forward_event_pool = [(start, end)]

    for _ in range(3):
        with manager.record_encoder_forward():
            pass

    assert manager.take_encoder_gpu_times_ms() == [2.5, 2.5, 2.5]
    assert manager._forward_event_pool == [(start, end)]


@pytest.mark.parametrize("with_cache", [False, True])
@pytest.mark.parametrize("attention_dp", [False, True])
def test_encoder_samples_are_not_duplicated_by_adp_fanout(
    attention_dp: bool, with_cache: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TLLM_METRICS_ALL_RANKS", raising=False)
    manager = MagicMock()
    # A reported cache puts the field on every measured row, also without encoder calls.
    manager.take_encoder_gpu_times_ms.return_value = [] if with_cache else [2.5]
    executor = SimpleNamespace(
        _mm_encoder_reuse_cache=TensorLRUCache(64) if with_cache else None,
        enable_attention_dp=False,
        disable_overlap_scheduler=False,
        dist=SimpleNamespace(tp_size=2, pp_size=1),
        perf_manager=manager,
        stats_lock=Lock(),
        stats=[],
        max_stats_len=100,
        _latest_kv_iter_stats=None,
        _latest_host_step_time_ms=None,
        _latest_prev_device_step_time_ms=None,
        _fmha_step_stats_enabled=False,
    )
    executor._stats_scheduler_mode = partial(PyExecutor._stats_scheduler_mode, executor)
    executor._take_mm_encoder_stats = partial(PyExecutor._take_mm_encoder_stats, executor)

    expected = {"gpuTimesMS": [2.5]}
    if with_cache:
        cache = dict(hits=0, misses=0, evictions=0, currentBytes=0, itemCount=0, maxBytes=64)
        expected = {"gpuTimesMS": [], "cache": cache}
    if attention_dp:
        # Rank 0 appends the fanout rows of every rank, in rank order.
        rank_rows = [{"attentionDpRank": rank, "requestStats": [{"id": rank}]} for rank in (0, 1)]
        PyExecutor._append_stats_rows(executor, [json.dumps(row) for row in rank_rows])
        # Only rank 0's row gains the field; the rest of both rows is unchanged.
        rank_rows[0]["multimodalEncoderStats"] = expected
        assert [json.loads(row) for row in executor.stats] == rank_rows
    else:
        PyExecutor._append_iter_stats(executor, MagicMock())
        assert [record[8] for record in executor.stats] == [expected]
    manager.take_encoder_gpu_times_ms.assert_called_once_with()


@pytest.mark.parametrize(
    "row",
    [
        '{"attentionDpRank": 0, "requestStats": [{"id": 7}]}',
        '{"attentionDpRank": 0, "kvCacheStats": {}}',
        r'{"escaped": "\u00e9 {}"}',
        '{"raw": "\u00e9}"}',
        # Forms a fanout row never has: these are parsed.
        "{}",
        "{ }",
        '{"attentionDpRank": 0}\n',
        '{"multimodalEncoderStats": {"gpuTimesMS": [1.0]}, "attentionDpRank": 0}',
    ],
)
def test_row_with_mm_encoder_stats_equals_a_parsed_update(row: str) -> None:
    stats = {"gpuTimesMS": [], "cache": {"hits": 1}}
    expected = json.loads(row)
    expected["multimodalEncoderStats"] = stats

    result = _row_with_mm_encoder_stats(row, stats)

    # Key order and repeated keys count: objects are compared as their key-value pairs.
    assert json.loads(result, object_pairs_hook=list) == json.loads(
        json.dumps(expected), object_pairs_hook=list
    )


def _make_emitting_request(request_id):
    request = MagicMock()
    request.py_request_id = request_id
    request.is_attention_dp_dummy = False
    request.py_kv_transfer_timed_out = False
    request.is_generation_only_request = False
    request.py_draft_tokens = []
    request.py_decoding_iter = 1
    request.return_perf_metrics = True
    request.is_finished = False
    request.create_response.return_value = None
    return request


def test_gpu_times_cache_reuses_events_across_singleton_calls():
    forward_start = _FakeEvent(elapsed_time_ms=1.25)
    forward_end = _FakeEvent(elapsed_time_ms=0.5)
    sample_end = _FakeEvent()
    events = (forward_start, forward_end, sample_end)
    first_request, first_metric = _make_request(events, forward_start_time=10.0)
    second_request, second_metric = _make_request(events, forward_start_time=10.0)
    manager = PerfMetricsManager(enabled=True)
    gpu_times_cache = {}

    manager.compute_batch_gpu_times([first_request], gpu_times_cache=gpu_times_cache)
    manager.compute_batch_gpu_times([second_request], gpu_times_cache=gpu_times_cache)

    assert first_metric == {"gpu_forward_time": 1.25, "gpu_sample_time": 0.5}
    assert second_metric == first_metric
    assert forward_end.query_calls == 1
    assert sample_end.query_calls == 1
    assert forward_start.elapsed_time_calls == 1
    assert forward_end.elapsed_time_calls == 1
    assert len(gpu_times_cache) == 1


def test_gpu_times_cache_distinguishes_reused_events_across_iterations():
    forward_start = _FakeEvent(elapsed_time_ms=1.25)
    forward_end = _FakeEvent(elapsed_time_ms=0.5)
    sample_end = _FakeEvent()
    events = (forward_start, forward_end, sample_end)
    first_request, _ = _make_request(events, forward_start_time=10.0)
    second_request, _ = _make_request(events, forward_start_time=12.0)
    manager = PerfMetricsManager(enabled=True)
    gpu_times_cache = {}

    manager.compute_batch_gpu_times([first_request], gpu_times_cache=gpu_times_cache)
    manager.compute_batch_gpu_times([second_request], gpu_times_cache=gpu_times_cache)

    assert forward_end.query_calls == 2
    assert sample_end.query_calls == 2
    assert forward_start.elapsed_time_calls == 2
    assert forward_end.elapsed_time_calls == 2
    assert len(gpu_times_cache) == 2


def test_handle_responses_shares_gpu_times_cache():
    requests = [_make_emitting_request(1), _make_emitting_request(2)]
    executor = object.__new__(PyExecutor)
    executor.active_requests = requests
    executor.perf_manager = MagicMock()
    executor.perf_manager.get_timestamp.return_value = 10.0
    executor.iter_counter = 1
    executor.stream_interval = 20
    executor.dist = SimpleNamespace(rank=0, world_size=1)
    executor.kv_cache_transceiver = None
    executor.enable_attention_dp = False
    executor._enqueue_responses = MagicMock()

    PyExecutor._handle_responses(executor)

    first_call, second_call = executor.perf_manager.compute_batch_gpu_times.call_args_list
    assert first_call == call([requests[0]], gpu_times_cache=first_call.kwargs["gpu_times_cache"])
    assert second_call == call([requests[1]], gpu_times_cache=second_call.kwargs["gpu_times_cache"])
    assert first_call.kwargs["gpu_times_cache"] is second_call.kwargs["gpu_times_cache"]


def test_timing_side_stream_records_after_the_current_stream(monkeypatch):
    import torch

    side = MagicMock()
    fork = MagicMock()
    event = MagicMock()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    manager = PerfMetricsManager(enabled=True)
    manager._timing_stream = side
    manager._fork_event = fork

    with manager.record_perf_events(event, event):
        pass

    # One pre-allocated fork event, recorded on the current stream, orders each record.
    assert fork.record.call_args_list == [call(), call()]
    assert side.wait_event.call_args_list == [call(fork), call(fork)]
    side.wait_stream.assert_not_called()
    assert event.record.call_args_list == [call(side), call(side)]


def test_side_stream_end_event_is_waited_for_before_the_iteration_stats_read():
    start, end = MagicMock(), MagicMock()
    start.elapsed_time.return_value = 2.5
    manager = PerfMetricsManager(enabled=True)
    end.query.return_value = False
    assert manager.try_compute_gpu_elapsed_time_ms(start, end) is None
    end.synchronize.assert_not_called()

    manager._timing_stream = MagicMock()
    assert manager.try_compute_gpu_elapsed_time_ms(start, end) == 2.5
    end.synchronize.assert_called_once_with()


def test_timing_events_stay_on_the_current_stream_by_default():
    event = MagicMock()
    manager = PerfMetricsManager(enabled=True)

    with manager.record_perf_events(None, event):
        pass

    event.record.assert_called_once_with()


@pytest.mark.parametrize("count", [2, 3])
def test_timing_event_tuples_read_the_armed_flag_once(monkeypatch, count):
    from tensorrt_llm._torch.pyexecutor import perf_metrics_manager

    monkeypatch.setattr(perf_metrics_manager, "_GPU_TIMESTAMPS", True)
    original_init = perf_metrics_manager.GpuTimestamp.__init__

    def init_then_disarm(self):
        original_init(self)
        # Another executor disarms GPU timestamps while this tuple is being built.
        perf_metrics_manager._GPU_TIMESTAMPS = False

    monkeypatch.setattr(perf_metrics_manager.GpuTimestamp, "__init__", init_then_disarm)
    events = perf_metrics_manager.timing_events(count)
    assert len(events) == count
    assert all(isinstance(event, perf_metrics_manager.GpuTimestamp) for event in events)

    monkeypatch.setattr(perf_metrics_manager, "_GPU_TIMESTAMPS", True)
    manager = PerfMetricsManager(enabled=True)
    pair = manager.borrow_forward_timing_events()
    assert all(isinstance(event, perf_metrics_manager.GpuTimestamp) for event in pair)
    monkeypatch.setattr(perf_metrics_manager, "_GPU_TIMESTAMPS", True)
    triple = manager.create_timing_events()
    assert all(isinstance(event, perf_metrics_manager.GpuTimestamp) for event in triple)
