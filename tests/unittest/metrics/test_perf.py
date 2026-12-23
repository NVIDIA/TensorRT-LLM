# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collection/exposure parity without a GPU, model, source drain or logger scrape."""

import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from prometheus_client import CollectorRegistry, generate_latest

from tensorrt_llm._torch.pyexecutor.iteration_stats import IterationStatsRecord
from tensorrt_llm.metrics.collector import MetricsCollector, PrometheusExposure
from tensorrt_llm.metrics.enums import MetricNames
from tensorrt_llm.metrics.logging import LoggerExposure
from tensorrt_llm.metrics.perf import PerfMetricsCollector, PerfMetricsRecord, kv_cache_utilization

pytestmark = pytest.mark.cpu_only


def _loop(iteration: int = 0, fetched: int = 3) -> dict:
    return {
        "iter": iteration,
        "rank": 0,
        "globalRank": 4,
        "numScheduledRequests": 2,
        "adpDummyCtxTokens": 8,
        "adpDummyGenTokens": 1,
        "numFetchedRequestsTotal": fetched,
        "numFetchedRequestsAllRanks": 10,
        "hostStepTimeMS": 2.5,
        "prevDeviceStepTimeMS": None,
        "states": "decode",
        "numActiveRequests": 3,
        "numDummyRequests": 1,
        "numUnscheduledRequests": 1,
        "timestamp": 1000.0,
    }


def _prometheus() -> MetricsCollector:
    return MetricsCollector({"model_name": "test"}, registry=CollectorRegistry())


def test_direct_record_construction_owns_mutable_category_values() -> None:
    values = {"kvCacheStats": {"maxNumBlocks": 10, "usedNumBlocks": 3}}
    record = PerfMetricsRecord("rank", per_rank=values)
    values["kvCacheStats"]["usedNumBlocks"] = 9
    assert record.per_rank["kvCacheStats"]["usedNumBlocks"] == 3


def test_categories_own_the_source_and_preserve_legacy_wire_shape() -> None:
    source = {
        "iter": 7,
        "attentionDpRank": 2,
        "hostStepTimeMS": 2.0,
        "futureMeasurement": [1, 2],
        "requestStats": [{"id": 9, "numGeneratedTokens": 4}],
        "kvCacheStats": {"usedNumBlocks": 2, "maxNumBlocks": 10},
        "kvTransferOutcomes": {"success": 3, "error": 2, "timeout": 1},
        "kvCacheNumConversations": 4,
        "kvCacheIterationStatsByPoolGroup": [{"slotSize": [64]}],
    }
    record = PerfMetricsCollector.collect_iteration(source)
    assert record.iteration_stats() == source
    assert json.loads(record.iteration_json()) == source
    with pytest.raises(TypeError):
        record.iteration_view()["kvCacheStats"]["usedNumBlocks"] = 99
    assert "requestStats" in record.per_req
    assert "hostStepTimeMS" in record.per_iter
    assert record.per_rank["kvTransferOutcomes"]["success"] == 3
    assert record.per_rank["kvCacheNumConversations"] == 4
    assert "kvCacheNumConversations" not in record.per_iter
    assert "kvTransferOutcomes" not in record.per_iter
    assert "kvCacheStats" in record.per_rank
    assert record.per_iter["attentionDpRank"] == 2
    source["kvCacheStats"]["usedNumBlocks"] = 9
    source["kvCacheIterationStatsByPoolGroup"][0]["slotSize"].append(128)
    source["requestStats"][0]["numGeneratedTokens"] = 99
    assert record.per_rank["kvCacheStats"]["usedNumBlocks"] == 2
    assert record.per_rank["kvCacheIterationStatsByPoolGroup"][0]["slotSize"] == (64,)
    assert record.per_req["requestStats"][0]["numGeneratedTokens"] == 4
    with pytest.raises(TypeError):
        record.per_rank["kvCacheStats"]["usedNumBlocks"] = 20
    wire = record.iteration_stats()
    wire["kvCacheStats"]["usedNumBlocks"] = 20
    assert record.per_rank["kvCacheStats"]["usedNumBlocks"] == 2


def test_logger_and_prometheus_share_one_collection_without_extra_source_reads() -> None:
    collector = PerfMetricsCollector()
    reader = Mock(
        return_value=SimpleNamespace(
            max_num_blocks=10,
            free_num_blocks=4,
            reused_blocks=3,
            missed_blocks=1,
            cache_hit_rate=0.75,
        )
    )
    record = collector.collect_loop(_loop(), read_kv_cache=reader)
    reader.assert_called_once_with()
    messages = []
    logger = LoggerExposure(messages.append)
    prom = _prometheus()
    logger.emit(record)
    prom.emit(record)
    reader.assert_called_once_with()
    assert "kv_cache_util = 0.600" in messages[0]
    assert "num_fetched = 3" in messages[0]
    assert "prev_device_step_time = N/A" in messages[0]
    assert len(messages) == 1
    assert "kv_reused_blocks = 3, kv_missed_blocks = 1, kv_hit_rate = 0.750" in messages[0]
    assert messages[0].endswith("kv_movement_fresh = false")
    assert kv_cache_utilization(record.per_rank["kvCacheStats"]) == pytest.approx(0.6)
    assert prom.kv_cache_utilization.labels(
        **prom.labels, dp_rank="0"
    )._value.get() == pytest.approx(0.6)
    logger.emit(record)
    prom.emit(record)
    assert len(messages) == 2
    collector.collect_loop(_loop(1, fetched=5))
    logger.emit(collector.collect_loop(_loop(2, fetched=8)))
    assert "num_fetched = 5," in messages[-1]


def test_batch_snapshots_replace_logger_polling_and_retain_capture_identity() -> None:
    collector = PerfMetricsCollector()
    rank = collector.collect_rank(
        {"kvCacheStats": {"maxNumBlocks": 8, "freeNumBlocks": 2, "usedNumBlocks": 6}},
        capture_iter=7,
    )
    loop = collector.collect_loop(_loop(9))
    assert loop.per_rank is rank.per_rank
    assert loop.per_rank["captureIter"] == 7
    assert loop.per_iter["iter"] == 9
    assert loop.per_iter["loopSequence"] == 0
    messages = []
    exposure = LoggerExposure(messages.append)
    exposure.emit(rank)
    exposure.emit(loop)
    assert len(messages) == 1
    assert "kv_cache_util = 0.750" in messages[0]


def test_logger_only_kv_refresh_uses_loop_sequence_when_iteration_counter_stalls() -> None:
    collector = PerfMetricsCollector()
    reader = Mock(
        return_value=SimpleNamespace(
            max_num_blocks=10,
            free_num_blocks=10,
            reused_blocks=0,
            missed_blocks=0,
            cache_hit_rate=0.0,
        )
    )
    for _ in range(17):
        collector.collect_loop(_loop(0), read_kv_cache=reader, kv_refresh_interval=16)
    assert reader.call_count == 2
    assert collector.latest_loop.per_iter["iter"] == 0
    assert collector.latest_loop.per_iter["loopSequence"] == 16


def test_request_candidates_keep_enum_keys_and_diagnostic_requests_are_not_completions() -> None:
    drafted_per_position = [2, 1]
    source = {
        "finished_reason": "stop",
        MetricNames.REQUEST_QUEUE_TIME: 0.0,
        MetricNames.SPEC_DEC_DRAFTED_PER_POS: drafted_per_position,
    }
    request = PerfMetricsCollector.collect_request(source)
    assert request.request_metrics() == source
    drafted_per_position.append(99)
    assert request.per_req[MetricNames.SPEC_DEC_DRAFTED_PER_POS] == (2, 1)
    messages = []
    LoggerExposure(messages.append).emit(request)
    assert messages == []
    prom = _prometheus()
    diagnostic = PerfMetricsCollector.collect_iteration({"requestStats": [{"id": 9}]})
    prom.emit(diagnostic)
    assert prom.counter_request_success.collect()[0].samples == []
    prom.emit(request)
    histogram = prom.histogram_queue_time_request.labels(**prom.labels)
    assert histogram._sum.get() == 0
    assert (
        next(
            sample.value
            for sample in histogram.collect()[0].samples
            if sample.name.endswith("_count")
        )
        == 1
    )
    assert (
        prom.counter_request_success.labels(**prom.labels, finished_reason="stop")._value.get() == 1
    )


def test_loop_identity_is_independent_of_delayed_batch_and_fanout_rank() -> None:
    runtime = PerfMetricsCollector()
    loop = runtime.collect_loop(_loop(9, fetched=8))
    batch = PerfMetricsCollector.collect_iteration(
        {
            "iter": 7,
            "attentionDpRank": 0,
            "executorLoop": {"kind": "loop", "per_iter": dict(loop.per_iter)},
        }
    )
    prom = _prometheus()
    prom.emit(batch)
    assert batch.per_iter["iter"] == 7
    assert batch.per_iter["executorLoop"]["per_iter"]["iter"] == 9
    labels = {**prom.labels, "global_rank": "4"}
    prom.emit(batch)  # A repeated snapshot must not increment the counter twice.
    assert prom.loop_requests_fetched.labels(**labels)._value.get() == 8
    next_loop = runtime.collect_loop(_loop(10, fetched=10))
    prom.emit(next_loop)
    assert prom.loop_requests_fetched.labels(**labels)._value.get() == 10
    # A peer row without a measured loop must not create a rank-1 zero placeholder.
    prom.emit(
        PerfMetricsCollector.collect_iteration({"attentionDpRank": 1, "numActiveRequests": 99})
    )
    assert prom.num_requests_running.collect()[0].samples == []


def test_prometheus_endpoint_uses_collected_state_without_a_source_or_logger() -> None:
    prom = _prometheus()
    assert isinstance(prom, PrometheusExposure)
    prom.emit(PerfMetricsCollector.collect_iteration({"numActiveRequests": 3}))
    first = generate_latest(prom._registry)
    second = generate_latest(prom._registry)
    assert b'trtllm_num_requests_running{model_name="test"} 3.0' in first
    assert first == second


def test_cached_rank_observations_are_not_replayed_by_multiple_loops() -> None:
    runtime = PerfMetricsCollector()
    rank = runtime.collect_rank(
        {
            "rank": 0,
            "globalRank": 4,
            "kvCacheStats": {"maxNumBlocks": 10, "usedNumBlocks": 4},
        },
        capture_iter=0,
    )
    prom = _prometheus()
    observe = Mock(wraps=prom._expose_iteration_stats)
    prom._expose_iteration_stats = observe
    prom.emit(rank)
    for iteration in range(3):
        prom.emit(runtime.collect_loop(_loop(iteration)))
    rank_calls = [call for call in observe.call_args_list if "kvCacheStats" in call.args[0]]
    assert len(rank_calls) == 1
    assert prom.kv_cache_utilization.labels(
        **prom.labels, dp_rank="0"
    )._value.get() == pytest.approx(0.4)


@pytest.mark.parametrize("tp_rank", [None, 3])
def test_iteration_record_preserves_transport_fields(tp_rank: int | None) -> None:
    stats = Mock()
    stats.to_json_str.return_value = '{"iter": 7, "futureField": {"value": 1}}'
    request = Mock()
    request.to_json_str.return_value = '{"id": 9}'
    loop = {"kind": "loop", "per_iter": {"iter": 7}}
    entry = IterationStatsRecord(
        iteration_stats=stats,
        request_stats=[request],
        attention_dp_rank=2,
        host_step_time_ms=0.0,
        prev_device_step_time_ms=1.0,
        scheduler_mode="overlap",
        gpu_forward_time_ms=2.0,
        mm_encoder_stats={"gpuTimesMS": [2.5]},
        executor_loop=loop,
    )
    expected = {
        "iter": 7,
        "futureField": {"value": 1},
        "requestStats": [{"id": 9}],
        "hostStepTimeMS": 0.0,
        "prevDeviceStepTimeMS": 1.0,
        "gpuForwardTimeMS": 2.0,
        "schedulerMode": "overlap",
        "executorLoop": loop,
        "multimodalEncoderStats": {"gpuTimesMS": [2.5]},
    }
    if tp_rank is None:
        expected["attentionDpRank"] = 2
    else:
        expected["rank"] = tp_rank
    assert entry.to_dict(tp_rank=tp_rank) == expected
    assert json.loads(PerfMetricsCollector.collect_iteration(expected).iteration_json()) == expected


@pytest.mark.parametrize("width", range(1, len(IterationStatsRecord._fields) + 1))
def test_iteration_record_accepts_historical_tuple_widths(width: int) -> None:
    stats = Mock()
    stats.to_json_str.return_value = '{"iter": 7}'
    legacy = (stats,) + (None,) * (width - 1)
    entry = IterationStatsRecord.from_tuple(legacy)
    assert entry.to_dict() == {"iter": 7, "attentionDpRank": 0}
    assert entry.to_dict(tp_rank=3) == {"iter": 7, "rank": 3}
    assert IterationStatsRecord.from_tuple(entry) is entry
    assert IterationStatsRecord.from_tuple(legacy + (None,) * 10).to_dict() == entry.to_dict()


@pytest.mark.parametrize(
    ("stats", "expected"),
    [
        ({"maxNumBlocks": 10, "usedNumBlocks": 3, "freeNumBlocks": 1}, 0.3),
        ({"maxNumBlocks": 10, "usedNumBlocks": 0, "freeNumBlocks": 1}, 0.0),
        ({"maxNumBlocks": 10, "freeNumBlocks": 4}, 0.6),
        ({"maxNumBlocks": 10, "freeNumBlocks": 10}, 0.0),
        ({"maxNumBlocks": 0, "usedNumBlocks": 0}, None),
        ({"maxNumBlocks": -1, "usedNumBlocks": 0}, None),
        ({"maxNumBlocks": 10}, None),
        ({"usedNumBlocks": 3}, None),
        ({}, None),
    ],
)
def test_kv_utilization_used_precedence_fallback_and_missing_capacity(
    stats: dict, expected: float | None
) -> None:
    assert kv_cache_utilization(stats) == expected


@pytest.mark.parametrize("capacity", [None, 0])
def test_logger_reports_unavailable_kv_as_na(capacity: int | None) -> None:
    collector = PerfMetricsCollector()
    if capacity is not None:
        collector.collect_rank(
            {"kvCacheStats": {"maxNumBlocks": capacity, "usedNumBlocks": 0}},
            capture_iter=0,
        )
    messages = []
    LoggerExposure(messages.append).emit(collector.collect_loop(_loop()))
    assert "kv_cache_util = N/A" in messages[0]


_UNAVAILABLE_KV_MOVEMENT = (
    ", kv_offload_blocks = N/A, kv_offload_blocks_by_pg = N/A"
    ", kv_onboard_blocks = N/A, kv_onboard_blocks_by_pg = N/A"
    ", kv_host_dropped_blocks = N/A, kv_host_dropped_blocks_by_pg = N/A"
)


@pytest.mark.parametrize(
    ("snapshot", "expected_suffix"),
    [
        pytest.param({}, "false", id="unavailable"),
        pytest.param(
            {"numPausedRequests": 0},
            "false, num_paused_requests = 0, kv_alloc_total_blocks = N/A, kv_alloc_new_blocks = N/A"
            ", kv_pool_group_ids = N/A, kv_free_blocks = N/A, kv_free_blocks_by_pg = N/A"
            ", kv_evictable_blocks = N/A, kv_evictable_blocks_by_pg = N/A"
            + _UNAVAILABLE_KV_MOVEMENT,
            id="zero-paused",
        ),
        pytest.param(
            {"kvCacheStorageStats": []},
            "false, num_paused_requests = N/A, kv_alloc_total_blocks = N/A, kv_alloc_new_blocks = N/A"
            ", kv_pool_group_ids = [], kv_free_blocks = 0, kv_free_blocks_by_pg = []"
            ", kv_evictable_blocks = 0, kv_evictable_blocks_by_pg = []" + _UNAVAILABLE_KV_MOVEMENT,
            id="empty-pools",
        ),
        pytest.param(
            {"kvCacheIterationStatsByPoolGroup": {"0": {"iterOffloadBlocks": 2}}},
            "true, num_paused_requests = N/A, kv_alloc_total_blocks = N/A, kv_alloc_new_blocks = N/A"
            ", kv_pool_group_ids = 0, kv_free_blocks = N/A, kv_free_blocks_by_pg = N/A"
            ", kv_evictable_blocks = N/A, kv_evictable_blocks_by_pg = N/A"
            ", kv_offload_blocks = 2, kv_offload_blocks_by_pg = 2"
            ", kv_onboard_blocks = N/A, kv_onboard_blocks_by_pg = N/A"
            ", kv_host_dropped_blocks = N/A, kv_host_dropped_blocks_by_pg = N/A",
            id="movement-only",
        ),
    ],
)
def test_logger_omits_only_unavailable_kv_diagnostics(snapshot: dict, expected_suffix: str) -> None:
    collector = PerfMetricsCollector()
    collector.collect_rank(snapshot, capture_iter=0)
    messages = []
    LoggerExposure(messages.append).emit(collector.collect_loop(_loop()))

    (line,) = messages
    assert line.endswith(f"kv_movement_fresh = {expected_suffix}")


def test_prometheus_missing_used_count_does_not_infer_utilization() -> None:
    prom = _prometheus()
    prom.emit(
        PerfMetricsCollector.collect_iteration(
            {"kvCacheStats": {"maxNumBlocks": 10, "freeNumBlocks": 4}}
        )
    )
    assert prom.kv_cache_utilization.collect()[0].samples == []


def test_logger_and_prometheus_share_hot_pool_window_values() -> None:
    from prometheus_client.parser import text_string_to_metric_families

    logs = []
    logger = LoggerExposure(logs.append)
    perf = PerfMetricsCollector()
    prom = _prometheus()

    def samples(suffix: str, **labels: str) -> list[float]:
        return [
            sample.value
            for family in text_string_to_metric_families(generate_latest(prom._registry).decode())
            for sample in family.samples
            if sample.name == f"trtllm_kv_cache_movement_window_blocks{suffix}"
            and all(sample.labels.get(key) == value for key, value in labels.items())
        ]

    report = {
        "attentionDpRank": 2,
        "batchIter": 17,
        "numPausedRequests": 3,
        "kvCacheStats": {"allocTotalBlocks": 50, "allocNewBlocks": 20},
        "kvCacheStorageStats": [
            {"cacheLevel": 0, "poolGroupId": 4, "freeNumBlocks": 0, "evictableNumBlocks": 7},
            {"cacheLevel": 0, "poolGroupId": 9, "freeNumBlocks": 2, "evictableNumBlocks": 1},
            {"cacheLevel": 1, "poolGroupId": 4, "freeNumBlocks": 100, "evictableNumBlocks": 0},
        ],
        "kvCacheIterationStatsByPoolGroup": {
            "4": {"iterOffloadBlocks": 5, "iterOnboardBlocks": 0},
            9: {"iterOffloadBlocks": 2},
        },
    }
    perf.collect_rank(report, capture_iter=18)
    first = perf.collect_loop(_loop(18))
    logger.emit(first)
    logger.emit(first)
    for fragment in (
        "num_paused_requests = 3",
        "kv_alloc_total_blocks = 50",
        "kv_alloc_new_blocks = 20",
        "kv_pool_group_ids = 4/9",
        "kv_free_blocks_by_pg = 0/2",
        "kv_evictable_blocks = 8",
        "kv_offload_blocks = 7",
        "kv_onboard_blocks_by_pg = 0/N/A",
        "batch_iter = 17",
        "kv_capture_iter = 18",
        "kv_movement_fresh = true",
    ):
        assert fragment in logs[0]
    assert "kv_offload_blocks = N/A" in logs[1]
    assert "kv_movement_fresh = false" in logs[1]

    prom.emit(first)
    prom.emit(first)
    assert samples("", dp_rank="2", operation="offload") == [7]
    assert samples("_by_pool", dp_rank="2", pool_group="4", operation="onboard") == [0]
    assert math.isnan(samples("", dp_rank="2", operation="onboard")[0])

    prom.log_iteration_stats({"attentionDpRank": 2})
    assert samples("", dp_rank="2", operation="offload") == [7]
    prom.log_iteration_stats({"attentionDpRank": 2, "kvCacheIterationStatsByPoolGroup": {}})
    assert samples("", dp_rank="2", operation="offload") == [0]
    assert math.isnan(samples("_by_pool", dp_rank="2", pool_group="4", operation="offload")[0])
