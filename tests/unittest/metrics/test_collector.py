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
"""Unit tests for MetricsCollector and process_req_perf_metrics."""

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Dict

import pytest
from prometheus_client import REGISTRY

from tensorrt_llm._torch.pyexecutor.iteration_stats import IterationStatsRecord
from tensorrt_llm._torch.pyexecutor.kv_cache_stats import (
    DISK_IO_GAUGE_FIELDS,
    DiskIoIterationStats,
    KVCacheV2IterationStatsReport,
    append_kv_cache_iteration_stats,
    serialize_disk_io_iteration_stats,
)
from tensorrt_llm.bindings.executor import IterationStats
from tensorrt_llm.logger import logger
from tensorrt_llm.metrics.collector import MAX_SPEC_DECODE_POSITION_LABELS, MetricsCollector
from tensorrt_llm.metrics.enums import MetricNames, RequestEventTiming
from tensorrt_llm.metrics.perf import PerfMetricsCollector
from tensorrt_llm.metrics.perf_utils import process_req_perf_metrics

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def clean_registry() -> Iterator[None]:
    """Unregister all custom collectors between tests to avoid duplicate metric errors."""

    def clear() -> None:
        for metric in tuple(REGISTRY._collector_to_names):
            if getattr(metric, "_name", "").startswith("trtllm_"):
                REGISTRY.unregister(metric)

    clear()
    yield
    clear()


@pytest.fixture
def collector():
    labels = {"model_name": "test_model"}
    return MetricsCollector(labels)


def _get_gauge_value(collector, metric_name: str, dp_rank: int | None = None):
    """Get the current value of a Prometheus gauge."""
    metric = getattr(collector, metric_name)
    rank_labels = {"dp_rank": str(dp_rank)} if dp_rank is not None else {}
    return metric.labels(**collector.labels, **rank_labels)._value.get()


def _get_counter_value(collector, metric_name: str, dp_rank: int | None = None):
    """Get the current value of a Prometheus counter."""
    metric = getattr(collector, metric_name)
    rank_labels = {"dp_rank": str(dp_rank)} if dp_rank is not None else {}
    return metric.labels(**collector.labels, **rank_labels)._value.get()


SAMPLE_ITERATION_STATS = {
    "numActiveRequests": 5,
    "numQueuedRequests": 3,
    "numCompletedRequests": 2,
    "maxNumActiveRequests": 10,
    "iterLatencyMS": 15.5,
    "gpuMemUsage": 4_000_000_000,
    "cpuMemUsage": 2_000_000_000,
    "pinnedMemUsage": 500_000_000,
    "maxBatchSizeStatic": 64,
    "maxBatchSizeRuntime": 32,
    "maxNumTokensRuntime": 8192,
    "kvCacheStats": {
        "cacheHitRate": 0.85,
        "maxNumBlocks": 1000,
        "freeNumBlocks": 400,
        "usedNumBlocks": 600,
        "tokensPerBlock": 64,
    },
    "inflightBatchingStats": {
        "numContextRequests": 2,
        "numGenRequests": 3,
        "numPausedRequests": 1,
        "numScheduledRequests": 5,
        "numCtxTokens": 256,
        "avgNumDecodedTokensPerIter": 4.5,
    },
    "specDecodingStats": {
        "numDraftTokens": 20,
        "numAcceptedTokens": 15,
        "numRequestsWithDraftTokens": 4,
        "acceptanceLength": 4.75,
        "draftOverhead": 1.2,
    },
}


class TestIterationStatsTopLevel:
    """Test top-level iteration stats are correctly exposed as Prometheus metrics."""

    def test_queue_and_load_gauges(self, collector):
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)

        assert _get_gauge_value(collector, "num_requests_running") == 5
        assert _get_gauge_value(collector, "num_requests_waiting") == 3
        assert _get_gauge_value(collector, "max_num_active_requests") == 10

    def test_completed_requests_counter(self, collector):
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)
        assert _get_counter_value(collector, "counter_num_requests_completed") == 2

        # Counter should accumulate across iterations
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)
        assert _get_counter_value(collector, "counter_num_requests_completed") == 4

    def test_completed_requests_zero_not_incremented(self, collector):
        stats = {**SAMPLE_ITERATION_STATS, "numCompletedRequests": 0}
        collector.log_iteration_stats(stats)
        assert _get_counter_value(collector, "counter_num_requests_completed") == 0

    def test_iteration_latency_ms_to_seconds(self, collector):
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)
        assert _get_gauge_value(collector, "iteration_latency_seconds") == pytest.approx(0.0155)

    def test_encoder_samples_preserve_calls_and_convert_units(self, collector):
        collector.log_iteration_stats({"multimodalEncoderStats": {"gpuTimesMS": [2.0, 4.0]}})
        collector.log_iteration_stats({})
        labels = collector.labels
        assert (
            REGISTRY.get_sample_value("trtllm_multimodal_encoder_gpu_time_seconds_count", labels)
            == 2
        )
        assert REGISTRY.get_sample_value(
            "trtllm_multimodal_encoder_gpu_time_seconds_sum", labels
        ) == pytest.approx(0.006)

    def test_encoder_cache_counters_advance_by_the_change_between_snapshots(
        self, collector: MetricsCollector
    ) -> None:
        def samples(*names: str) -> list[float | None]:
            return [
                REGISTRY.get_sample_value(
                    f"trtllm_multimodal_encoder_cache_{name}", collector.labels
                )
                for name in names
            ]

        def log(
            hits: int, misses: int, evictions: int, current_bytes: int, item_count: int
        ) -> None:
            cache = {
                "hits": hits,
                "misses": misses,
                "evictions": evictions,
                "currentBytes": current_bytes,
                "itemCount": item_count,
                "maxBytes": 64,
            }
            collector.log_iteration_stats(
                {"multimodalEncoderStats": {"gpuTimesMS": [], "cache": cache}}
            )

        counters = ("hits_total", "misses_total", "evictions_total")
        gauges = ("bytes", "items", "max_bytes")
        # A row without the cache totals, as with reuse off, exports no series.
        collector.log_iteration_stats({"multimodalEncoderStats": {"gpuTimesMS": [2.0]}})
        assert samples(*counters, *gauges) == [None] * 6

        log(0, 2, 0, 32, 2)
        log(3, 4, 1, 48, 3)
        collector.log_iteration_stats({})
        log(3, 4, 1, 48, 3)  # A repeated snapshot adds nothing.
        assert samples(*counters) == [3, 4, 1]
        assert samples(*gauges) == [48, 3, 64]

        log(1, 4, 0, 16, 1)  # A total went down: a new cache, counted from zero.
        assert samples(*counters) == [4, 8, 1]
        assert samples(*gauges) == [16, 1, 64]

    def test_input_processing_separates_stages_and_worker_queue(self, collector):
        collector.log_input_processing("media_load", 0.25)
        collector.log_input_processing("processor", 0.04)
        collector.log_input_processing("processor_queue", 0.1)
        for stage, elapsed in (("media_load", 0.25), ("processor", 0.04)):
            assert REGISTRY.get_sample_value(
                "trtllm_input_processing_seconds_sum", {**collector.labels, "stage": stage}
            ) == pytest.approx(elapsed)
        assert REGISTRY.get_sample_value(
            "trtllm_input_processing_queue_seconds_sum", collector.labels
        ) == pytest.approx(0.1)

    def test_media_processing_is_labeled_per_item(self, collector):
        collector.log_input_processing("download", 0.1, "image")
        collector.log_input_processing("decode", 0.02, "image")
        collector.log_input_processing("decode", 0.03, "image")
        labels = {**collector.labels, "stage": "decode", "modality": "image"}
        assert REGISTRY.get_sample_value("trtllm_media_processing_seconds_count", labels) == 2
        assert REGISTRY.get_sample_value(
            "trtllm_media_processing_seconds_sum", labels
        ) == pytest.approx(0.05)

    def test_memory_usage(self, collector):
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)

        assert _get_gauge_value(collector, "gpu_memory_usage_bytes") == 4_000_000_000
        assert _get_gauge_value(collector, "cpu_memory_usage_bytes") == 2_000_000_000
        assert _get_gauge_value(collector, "pinned_memory_usage_bytes") == 500_000_000

    def test_batch_size(self, collector):
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)

        assert _get_gauge_value(collector, "max_batch_size_static") == 64
        assert _get_gauge_value(collector, "max_batch_size_runtime") == 32
        assert _get_gauge_value(collector, "max_num_tokens_runtime") == 8192


class TestKVCacheStats:
    """Test KV cache stats are correctly exposed."""

    def test_kv_cache_block_gauges(self, collector):
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)

        assert _get_gauge_value(collector, "kv_cache_max_blocks", dp_rank=0) == 1000
        assert _get_gauge_value(collector, "kv_cache_free_blocks", dp_rank=0) == 400
        assert _get_gauge_value(collector, "kv_cache_used_blocks", dp_rank=0) == 600
        assert _get_gauge_value(collector, "kv_cache_tokens_per_block", dp_rank=0) == 64

    def test_kv_cache_utilization(self, collector):
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)
        assert _get_gauge_value(collector, "kv_cache_utilization", dp_rank=0) == pytest.approx(0.6)

    def test_kv_cache_hit_rate(self, collector):
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)
        assert _get_gauge_value(collector, "kv_cache_hit_rate", dp_rank=0) == pytest.approx(0.85)


class TestRequestTransferMetrics:
    @pytest.mark.parametrize("request_type", ["generation_only", "context_only"])
    def test_transfer_perf_metrics_count_once_across_candidates(
        self, collector, scrape, request_type
    ):
        from tensorrt_llm.disaggregated_params import DisaggregatedParams
        from tensorrt_llm.executor.request import GenerationRequest
        from tensorrt_llm.llmapi.engine_client.result import GenerationResult
        from tensorrt_llm.sampling_params import SamplingParams

        request = GenerationRequest([1, 2], SamplingParams()).set_id(1)
        result = GenerationResult(
            request, disaggregated_params=DisaggregatedParams(request_type=request_type)
        )
        output = SimpleNamespace(
            finish_reason="end_id",
            token_ids=[3, 4],
            request_perf_metrics=None,
            prompt_logprobs=None,
            length=2,
            cumulative_logprob=None,
            logprobs=None,
        )
        stats = {
            RequestEventTiming.KV_CACHE_TRANSFER_START: 10.0,
            RequestEventTiming.KV_CACHE_TRANSFER_END: 10.003,
            RequestEventTiming.KV_CACHE_SIZE: 2048,
            RequestEventTiming.KV_CACHE_TRANSFER_LOCAL_SIZE: 1024,
        }
        for sequence_index in [0, 1]:
            result.record_stats(output, stats, sequence_index)
        for candidate in result.candidate_metrics:
            collector.log_request_metrics_dict(candidate)
        if request_type == "context_only":
            assert not scrape("kv_cache_transfer_duration_seconds_count")
            assert not scrape("kv_cache_transfer_bytes_total")
            return
        assert _get_counter_value(collector, "kv_cache_transfer_bytes") == 1024
        assert _get_histogram_count(collector, "histogram_kv_cache_transfer_duration") == 1
        assert _get_histogram_sum(
            collector, "histogram_kv_cache_transfer_duration"
        ) == pytest.approx(0.003)
        buckets = "kv_cache_transfer_duration_seconds_bucket"
        assert scrape(buckets, le="0.0025") == [0]
        assert scrape(buckets, le="0.005") == [1]
        assert scrape(buckets, le="600.0") == [1]
        assert MetricNames.KV_CACHE_TRANSFER_BYTES not in result.candidate_metrics[1]
        assert MetricNames.KV_CACHE_TRANSFER_TIME not in result.candidate_metrics[1]
        invalid = process_req_perf_metrics(
            {
                RequestEventTiming.KV_CACHE_TRANSFER_START: 2.0,
                RequestEventTiming.KV_CACHE_TRANSFER_END: 1.0,
            },
            2,
        )
        assert MetricNames.KV_CACHE_TRANSFER_TIME not in invalid


class TestAttentionDpIterationMetrics:
    """Keep independent rank histories and shared measurement ownership."""

    @pytest.mark.parametrize("order", [(0, 1, 0, 1), (1, 0, 1, 0), (0, 0, 1, 1)])
    def test_cumulative_counters_are_independent(
        self, collector: MetricsCollector, order: tuple[int, ...]
    ) -> None:
        snapshots = {
            0: iter([(32, 100), (32, 100)]),
            1: iter([(5, 20), (6, 21)]),
        }
        for rank in order:
            reused, missed = next(snapshots[rank])
            collector.log_iteration_stats(
                {
                    "attentionDpRank": rank,
                    "kvCacheStats": {
                        "reusedBlocks": reused,
                        "missedBlocks": missed,
                    },
                }
            )

        # The total is invariant under interleaving when each rank keeps FIFO order.
        for metric, total in [
            (collector.kv_cache_reused_blocks, 38),
            (collector.kv_cache_missed_blocks, 121),
        ]:
            assert (
                sum(
                    sample.value
                    for family in metric.collect()
                    for sample in family.samples
                    if sample.name.endswith("_total")
                )
                == total
            )
        for rank, reused, missed in [(0, 32, 100), (1, 6, 21)]:
            assert _get_counter_value(collector, "kv_cache_reused_blocks", rank) == reused
            assert _get_counter_value(collector, "kv_cache_missed_blocks", rank) == missed

    @pytest.mark.parametrize("decreased_value", [0, 7])
    def test_cumulative_decrease_drops_delta_and_rebaselines(
        self, collector: MetricsCollector, decreased_value: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Drop a decrease without affecting another rank or later positive deltas."""
        warnings = []
        monkeypatch.setattr(logger, "warning", warnings.append)
        for rank, value, expected, warning_count in [
            (0, 100, 100, 0),
            (1, 50, 50, 0),
            (0, decreased_value, 100, 2),
            (1, 52, 52, 2),
            (0, 10, 110 - decreased_value, 2),
            (0, 10, 110 - decreased_value, 2),
        ]:
            collector.log_iteration_stats(
                {
                    "attentionDpRank": rank,
                    "kvCacheStats": {
                        "reusedBlocks": value,
                        "missedBlocks": value,
                    },
                }
            )
            for metric in ["kv_cache_reused_blocks", "kv_cache_missed_blocks"]:
                assert _get_counter_value(collector, metric, rank) == expected
            assert len(warnings) == warning_count
        for metric in ["kv_cache_reused_blocks", "kv_cache_missed_blocks"]:
            assert _get_counter_value(collector, metric, 0) == 110 - decreased_value
            assert _get_counter_value(collector, metric, 1) == 52
        for field, warning in zip(["reusedBlocks", "missedBlocks"], warnings):
            assert field in warning
            assert "dp_rank=0" in warning
            assert f"from 100 to {decreased_value}" in warning

    @pytest.mark.parametrize(
        "identity, rank",
        [
            ({}, 0),
            ({"rank": 2}, 2),
            ({"attentionDpRank": "1"}, 1),
            ({"attentionDpRank": 0, "rank": 2}, 0),
        ],
    )
    def test_rank_identity_fallback_and_partial_snapshots(
        self, collector: MetricsCollector, identity: dict, rank: int
    ) -> None:
        collector.log_iteration_stats({**identity, "kvCacheStats": {"reusedBlocks": 3}})
        collector.log_iteration_stats({**identity, "kvCacheStats": {"missedBlocks": 2}})
        collector.log_iteration_stats({**identity, "kvCacheStats": None})
        collector.log_iteration_stats(
            {"attentionDpRank": rank, "kvCacheStats": {"reusedBlocks": 4, "missedBlocks": 3}}
        )
        assert _get_counter_value(collector, "kv_cache_reused_blocks", rank) == 4
        assert _get_counter_value(collector, "kv_cache_missed_blocks", rank) == 3

    def test_local_gauges_and_histograms_keep_rank_values(
        self, collector: MetricsCollector
    ) -> None:
        for rank, used, context in [(0, 3, 1), (1, 8, 4)]:
            collector.log_iteration_stats(
                {
                    "attentionDpRank": rank,
                    "maxNumActiveRequests": 8,
                    "kvCacheStats": {
                        "usedNumBlocks": used,
                        "maxNumBlocks": 100,
                        "freeNumBlocks": 100 - used,
                        "tokensPerBlock": 32,
                        "cacheHitRate": used / 10,
                    },
                    "inflightBatchingStats": {
                        "numContextRequests": context,
                        "numGenRequests": 2,
                        "numPausedRequests": rank,
                        "numScheduledRequests": context + 2,
                        "numCtxTokens": 64 * context,
                    },
                }
            )
        for rank, used, context in [(0, 3, 1), (1, 8, 4)]:
            collector.log_iteration_stats({"attentionDpRank": rank, "kvCacheStats": None})
            expected = {
                "kv_cache_used_blocks": used,
                "kv_cache_free_blocks": 100 - used,
                "kv_cache_max_blocks": 100,
                "kv_cache_tokens_per_block": 32,
                "kv_cache_utilization": used / 100,
                "kv_cache_hit_rate": used / 10,
                "num_context_requests": context,
                "num_generation_requests": 2,
                "num_paused_requests": rank,
                "num_scheduled_requests": context + 2,
                "total_context_tokens": 64 * context,
                "gauge_prefill_batch_occupancy": context / 8,
            }
            for metric, value in expected.items():
                assert _get_gauge_value(collector, metric, rank) == pytest.approx(value)
            assert _get_histogram_count(collector, "histogram_prefill_batch_tokens", rank) == 1
            assert (
                _get_histogram_sum(collector, "histogram_prefill_batch_tokens", rank)
                == 64 * context
            )

    def test_rank0_owned_fields_are_not_overwritten_or_counted_twice(
        self, collector: MetricsCollector
    ) -> None:
        """Update shared gauges and counters from rank 0 only."""
        collector.log_iteration_stats({**SAMPLE_ITERATION_STATS, "attentionDpRank": 0})
        collector.log_iteration_stats(
            {
                **SAMPLE_ITERATION_STATS,
                "attentionDpRank": 1,
                "numQueuedRequests": 0,
                "gpuMemUsage": 123,
                "numActiveRequests": 99,
                "iterLatencyMS": 999,
                "specDecodingStats": {
                    "numDraftTokens": 8,
                    "numAcceptedTokens": 0,
                    "numRequestsWithDraftTokens": 2,
                    "acceptanceLength": 1.0,
                },
            }
        )
        expected = {
            "num_requests_running": 5,
            "num_requests_waiting": 3,
            "max_num_active_requests": 10,
            "iteration_latency_seconds": 0.0155,
            "gpu_memory_usage_bytes": 4_000_000_000,
            "cpu_memory_usage_bytes": 2_000_000_000,
            "pinned_memory_usage_bytes": 500_000_000,
            "max_batch_size_static": 64,
            "max_batch_size_runtime": 32,
            "max_num_tokens_runtime": 8192,
            "avg_decoded_tokens_per_iter": 4.5,
            "spec_decode_acceptance_length": 4.75,
            "spec_decode_draft_overhead": 1.2,
        }
        for metric, value in expected.items():
            assert _get_gauge_value(collector, metric) == pytest.approx(value)
        assert _get_counter_value(collector, "counter_num_requests_completed") == 2
        assert _get_counter_value(collector, "counter_spec_decode_num_draft_tokens") == 20
        assert _get_counter_value(collector, "counter_spec_decode_num_accepted_tokens") == 15
        assert _get_counter_value(collector, "counter_spec_decode_num_drafts") == 4

    def test_iteration_deltas_and_zero_cache_tiers_are_ranked(
        self, collector: MetricsCollector
    ) -> None:
        for rank, tokens, reuse in [(0, [0, 0], 3), (1, [4, 0], 7), (1, [1, 2], 2)]:
            collector.log_iteration_stats(
                {
                    "attentionDpRank": rank,
                    "iterCachedTokensByLevel": tokens,
                    "kvCacheLevelTiers": ["gpu", "host"],
                    "iterConnectorCachedTokens": 0,
                    "kvCacheIterationStats": {"16": {"iterReusedBlocks": reuse}},
                }
            )
        assert _get_counter_value(collector, "kv_cache_iter_reused_blocks", 0) == 3
        assert _get_counter_value(collector, "kv_cache_iter_reused_blocks", 1) == 9
        for rank, tokens in [(0, [0, 0]), (1, [5, 2])]:
            for level, tier in enumerate(["gpu", "host"]):
                labels = {
                    **collector.labels,
                    "dp_rank": str(rank),
                    "cache_level": str(level),
                    "cache_tier": tier,
                }
                assert _has_series(collector.counter_tokens_cached_prompt_by_tier, labels)
                assert (
                    _counter_value_with_labels(
                        collector.counter_tokens_cached_prompt_by_tier, labels
                    )
                    == tokens[level]
                )
            assert _has_series(
                collector.counter_tokens_cached_prompt_by_tier,
                {
                    **collector.labels,
                    "dp_rank": str(rank),
                    "cache_level": "",
                    "cache_tier": "connector",
                },
            )

    def test_alignment_forfeit_counters_are_ranked(self, collector: MetricsCollector) -> None:
        for rank, served, recomputed in [(0, 44, 0), (1, 20, 24), (1, 0, 4)]:
            collector.log_iteration_stats(
                {
                    "attentionDpRank": rank,
                    "iterAlignmentForfeitedConnectorTokens": served,
                    "iterAlignmentForfeitedRecomputedTokens": recomputed,
                }
            )
        served_counter = "kv_cache_alignment_forfeited_connector_tokens_total"
        recomputed_counter = "kv_cache_alignment_forfeited_recomputed_tokens_total"
        assert _get_counter_value(collector, served_counter, 0) == 44
        assert _get_counter_value(collector, recomputed_counter, 0) == 0
        assert _get_counter_value(collector, served_counter, 1) == 20
        assert _get_counter_value(collector, recomputed_counter, 1) == 28

    def test_request_and_config_labels_remain_independent(
        self, collector: MetricsCollector
    ) -> None:
        collector.log_iteration_stats({**SAMPLE_ITERATION_STATS, "attentionDpRank": 1})
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        collector.log_request_error(400)
        collector.log_config_info(model_config={"dtype": "bfloat16"})
        assert collector.labels == {"model_name": "test_model"}
        assert (
            REGISTRY.get_sample_value(
                "trtllm_request_success_total", {**collector.labels, "finished_reason": "end_id"}
            )
            == 1
        )
        assert REGISTRY.get_sample_value("trtllm_prompt_tokens_total", collector.labels) == 128
        assert (
            REGISTRY.get_sample_value(
                "trtllm_request_error_total", {**collector.labels, "http_code": "400"}
            )
            == 1
        )
        assert (
            REGISTRY.get_sample_value(
                "trtllm_model_config_info", {**collector.labels, "dtype": "bfloat16"}
            )
            == 1
        )


class TestInflightBatchingStats:
    """Test inflight batching stats are correctly exposed."""

    def test_inflight_batching_gauges(self, collector):
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)

        assert _get_gauge_value(collector, "num_context_requests", dp_rank=0) == 2
        assert _get_gauge_value(collector, "num_generation_requests", dp_rank=0) == 3
        assert _get_gauge_value(collector, "num_paused_requests", dp_rank=0) == 1
        assert _get_gauge_value(collector, "num_scheduled_requests", dp_rank=0) == 5
        assert _get_gauge_value(collector, "total_context_tokens", dp_rank=0) == 256
        assert _get_gauge_value(collector, "avg_decoded_tokens_per_iter") == pytest.approx(4.5)

    def test_missing_inflight_batching_stats(self, collector):
        """No error when inflightBatchingStats is absent."""
        stats = {k: v for k, v in SAMPLE_ITERATION_STATS.items() if k != "inflightBatchingStats"}
        collector.log_iteration_stats(stats)


class TestSpecDecodingStats:
    """Test speculative decoding stats are correctly exposed."""

    _COUNTER_NAMES = (
        "trtllm_spec_decode_num_draft_tokens_total",
        "trtllm_spec_decode_num_accepted_tokens_total",
        "trtllm_spec_decode_num_drafts_total",
    )

    def test_verification_rounds_support_aggregate_acceptance_length(
        self, collector: MetricsCollector
    ) -> None:
        """Accumulate rounds to compute a round-weighted acceptance length."""
        assert (
            REGISTRY.get_sample_value("trtllm_spec_decode_num_drafts_total", collector.labels)
            is None
        )
        for accepted, rounds in ((3, 2), (8, 4)):
            collector.log_iteration_stats(
                {
                    "specDecodingStats": {
                        "numAcceptedTokens": accepted,
                        "numRequestsWithDraftTokens": rounds,
                    }
                }
            )
        collector.log_iteration_stats({"specDecodingStats": {"numRequestsWithDraftTokens": 0}})
        collector.log_iteration_stats({"specDecodingStats": {"numDraftTokens": 0}})

        rounds = _get_counter_value(collector, "counter_spec_decode_num_drafts")
        accepted = _get_counter_value(collector, "counter_spec_decode_num_accepted_tokens")
        assert rounds == 6
        assert 1 + accepted / rounds == pytest.approx(1 + 11 / 6)

    @pytest.mark.parametrize(
        "spec_stats",
        [{}, {"numRequestsWithDraftTokens": 0}, {"numDraftTokens": 0}],
        ids=["empty", "zero-rounds", "zero-draft-tokens"],
    )
    def test_zero_spec_report_initializes_counters(
        self, collector: MetricsCollector, spec_stats: dict[str, int]
    ) -> None:
        """Expose all three zero series on the first speculative report."""
        collector.log_iteration_stats({"specDecodingStats": spec_stats})

        for metric_name in self._COUNTER_NAMES:
            assert REGISTRY.get_sample_value(metric_name, collector.labels) == 0

    def test_rank1_stats_do_not_initialize_counters(self, collector: MetricsCollector) -> None:
        """Wait for a rank-0 report before creating speculative counter series."""
        collector.log_iteration_stats({**SAMPLE_ITERATION_STATS, "attentionDpRank": 1})

        for metric_name in self._COUNTER_NAMES:
            assert REGISTRY.get_sample_value(metric_name, collector.labels) is None

    def test_rejected_drafts_expose_zero_acceptance(self, collector: MetricsCollector) -> None:
        """Expose zero accepted tokens so all-rejected rounds have length one."""
        for metric_name in self._COUNTER_NAMES:
            assert REGISTRY.get_sample_value(metric_name, collector.labels) is None

        collector.log_iteration_stats(
            {
                "specDecodingStats": {
                    "numDraftTokens": 8,
                    "numAcceptedTokens": 0,
                    "numRequestsWithDraftTokens": 2,
                }
            }
        )

        accepted = REGISTRY.get_sample_value(
            "trtllm_spec_decode_num_accepted_tokens_total", collector.labels
        )
        rounds = REGISTRY.get_sample_value("trtllm_spec_decode_num_drafts_total", collector.labels)
        assert accepted == 0
        assert rounds == 2
        assert 1 + accepted / rounds == 1

    def test_spec_decoding_metrics(self, collector):
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)

        assert _get_counter_value(collector, "counter_spec_decode_num_draft_tokens") == 20
        assert _get_counter_value(collector, "counter_spec_decode_num_accepted_tokens") == 15
        assert _get_gauge_value(collector, "spec_decode_acceptance_length") == pytest.approx(4.75)
        assert _get_gauge_value(collector, "spec_decode_draft_overhead") == pytest.approx(1.2)

    @pytest.mark.parametrize("include_none", [False, True], ids=["absent", "null"])
    def test_missing_spec_decoding_stats(
        self, collector: MetricsCollector, include_none: bool
    ) -> None:
        """Keep speculative counter series absent without a speculative report."""
        stats = {k: v for k, v in SAMPLE_ITERATION_STATS.items() if k != "specDecodingStats"}
        if include_none:
            stats["specDecodingStats"] = None
        collector.log_iteration_stats(stats)

        for metric_name in self._COUNTER_NAMES:
            assert REGISTRY.get_sample_value(metric_name, collector.labels) is None


class TestSharedPrefixAttnStats:
    """Cumulative shared-prefix attention counters become per-rank Prometheus increments."""

    NAMES = {
        "requestSteps": "trtllm_shared_prefix_attn_request_steps_total",
        "shareableRequestSteps": "trtllm_shared_prefix_attn_shareable_request_steps_total",
        "sharedRequestSteps": "trtllm_shared_prefix_attn_shared_request_steps_total",
    }

    def _values(self, collector, rank="0"):
        labels = {**collector.labels, "dp_rank": rank}
        return {key: REGISTRY.get_sample_value(name, labels) for key, name in self.NAMES.items()}

    def test_counts_increase_per_rank(self, collector):
        records = [
            (0, {"requestSteps": 10, "shareableRequestSteps": 8, "sharedRequestSteps": 6}),
            (1, {"requestSteps": 7, "shareableRequestSteps": 7, "sharedRequestSteps": 7}),
            # A record was missed in between: the totals are still exact.
            (0, {"requestSteps": 30, "shareableRequestSteps": 20, "sharedRequestSteps": 15}),
            # The engine restarted its counts: new baseline, no increment.
            (0, {"requestSteps": 4, "shareableRequestSteps": 4, "sharedRequestSteps": 4}),
            (0, {"requestSteps": 9, "shareableRequestSteps": 6, "sharedRequestSteps": 5}),
        ]
        for rank, record in records:
            collector.log_iteration_stats(
                {"attentionDpRank": rank, "sharedPrefixAttnStats": record}
            )
        assert self._values(collector, "0") == {
            "requestSteps": 35.0,
            "shareableRequestSteps": 22.0,
            "sharedRequestSteps": 16.0,
        }
        assert self._values(collector, "1") == {
            "requestSteps": 7.0,
            "shareableRequestSteps": 7.0,
            "sharedRequestSteps": 7.0,
        }


class TestPartialStats:
    """Test that partial iteration stats don't cause errors."""

    def test_empty_stats(self, collector):
        collector.log_iteration_stats({})

    def test_only_kv_cache(self, collector):
        collector.log_iteration_stats(
            {
                "kvCacheStats": {
                    "maxNumBlocks": 100,
                    "usedNumBlocks": 50,
                }
            }
        )
        assert _get_gauge_value(collector, "kv_cache_max_blocks", dp_rank=0) == 100
        assert _get_gauge_value(collector, "kv_cache_used_blocks", dp_rank=0) == 50


class TestConfigInfoMetrics:
    """Test config info gauges are correctly exposed."""

    def test_model_config_info(self, collector):
        model_config = {
            "model": "Qwen/Qwen3-8B",
            "served_model_name": "Qwen3-8B",
            "dtype": "float16",
            "quantization": "none",
            "max_model_len": "4096",
            "gpu_type": "NVIDIA H100",
        }
        collector.log_config_info(model_config=model_config)
        assert (
            REGISTRY.get_sample_value(
                "trtllm_model_config_info", {"model_name": "test_model", **model_config}
            )
            == 1.0
        )

    def test_parallel_config_info(self, collector):
        parallel_config = {
            "tensor_parallel_size": "4",
            "pipeline_parallel_size": "2",
            "gpu_count": "8",
        }
        collector.log_config_info(parallel_config=parallel_config)
        assert (
            REGISTRY.get_sample_value(
                "trtllm_parallel_config_info", {"model_name": "test_model", **parallel_config}
            )
            == 1.0
        )

    def test_speculative_config_info(self, collector):
        spec_config = {
            "spec_enabled": "true",
            "spec_method": "Eagle",
            "spec_num_tokens": "5",
            "spec_draft_model": "eagle-model",
        }
        collector.log_config_info(speculative_config=spec_config)
        assert (
            REGISTRY.get_sample_value(
                "trtllm_speculative_config_info", {"model_name": "test_model", **spec_config}
            )
            == 1.0
        )

    def test_kv_cache_config_info(self, collector):
        kv_cache_config = {
            "page_size": "64",
            "enable_block_reuse": "True",
            "cache_dtype": "auto",
        }
        collector.log_config_info(kv_cache_config=kv_cache_config)
        assert (
            REGISTRY.get_sample_value(
                "trtllm_kv_cache_config_info", {"model_name": "test_model", **kv_cache_config}
            )
            == 1.0
        )

    def test_no_config_no_error(self, collector):
        """No error when all configs are None."""
        collector.log_config_info()

    def test_partial_config(self, collector):
        """Only model config provided, others None."""
        collector.log_config_info(model_config={"model": "test", "dtype": "auto"})


# ---------------------------------------------------------------------------
# Per-request token counters and phase histograms (Step 1 additions)
# ---------------------------------------------------------------------------

SAMPLE_REQUEST_METRICS_FULL = {
    MetricsCollector.labelname_finish_reason: "end_id",
    # latency fields (seconds) — keys are MetricNames enum members
    MetricNames.E2E: 2.5,
    MetricNames.TTFT: 0.3,
    MetricNames.TPOT: 0.05,
    MetricNames.REQUEST_QUEUE_TIME: 0.1,
    MetricNames.PREFILL_TIME: 0.2,
    MetricNames.DECODE_TIME: 2.2,
    MetricNames.INFERENCE_TIME: 2.4,
    # token counts
    MetricNames.PROMPT_TOKENS: 128,
    MetricNames.GENERATION_TOKENS: 50,
}


class TestRequestSuccessCounter:
    """Test counter_request_success increments with the correct finished_reason label."""

    def test_success_counter_incremented(self, collector):
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        labels = {**collector.labels, "finished_reason": "end_id"}
        assert collector.counter_request_success.labels(**labels)._value.get() == 1

    def test_success_counter_tracks_finish_reason_separately(self, collector):
        """Different finish_reason values must be tracked in separate label series."""
        metrics_stop = {
            **SAMPLE_REQUEST_METRICS_FULL,
            MetricsCollector.labelname_finish_reason: "stop_words",
        }
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        collector.log_request_metrics_dict(metrics_stop)
        end_id_labels = {**collector.labels, "finished_reason": "end_id"}
        stop_labels = {**collector.labels, "finished_reason": "stop_words"}
        assert collector.counter_request_success.labels(**end_id_labels)._value.get() == 1
        assert collector.counter_request_success.labels(**stop_labels)._value.get() == 1


class TestPerRequestTokenCounters:
    """Test prompt_tokens_total and generation_tokens_total counters."""

    def test_prompt_tokens_incremented(self, collector):
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        assert _get_counter_value(collector, "counter_prompt_tokens") == 128

    def test_generation_tokens_incremented(self, collector):
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        assert _get_counter_value(collector, "counter_generation_tokens") == 50

    def test_token_counters_accumulate(self, collector):
        """Counters should sum across multiple requests."""
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        assert _get_counter_value(collector, "counter_prompt_tokens") == 256
        assert _get_counter_value(collector, "counter_generation_tokens") == 100

    def test_missing_token_counts_no_error(self, collector):
        """No error and no increment when token counts are absent."""
        metrics_without_tokens = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.E2E: 1.0,
            MetricNames.TTFT: 0.1,
        }
        collector.log_request_metrics_dict(metrics_without_tokens)
        assert _get_counter_value(collector, "counter_prompt_tokens") == 0
        assert _get_counter_value(collector, "counter_generation_tokens") == 0

    def test_zero_tokens_not_incremented(self, collector):
        """Zero token counts should not increment the counter."""
        metrics = {
            **SAMPLE_REQUEST_METRICS_FULL,
            MetricNames.PROMPT_TOKENS: 0,
            MetricNames.GENERATION_TOKENS: 0,
        }
        collector.log_request_metrics_dict(metrics)
        assert _get_counter_value(collector, "counter_prompt_tokens") == 0
        assert _get_counter_value(collector, "counter_generation_tokens") == 0

    def test_n_greater_than_1_prompt_tokens_counted_once(self, collector):
        """For n>1, PROMPT_TOKENS should be counted once (candidate 0 only).

        GENERATION_TOKENS accumulates per candidate.

        This simulates what record_stats in llmapi/engine_client/result.py produces:
        candidate 0 emits both PROMPT_TOKENS and GENERATION_TOKENS,
        candidates 1+ emit only GENERATION_TOKENS (prompt is shared).
        """
        # Candidate 0: prompt + generation tokens
        collector.log_request_metrics_dict(
            {
                MetricsCollector.labelname_finish_reason: "end_id",
                MetricNames.PROMPT_TOKENS: 128,
                MetricNames.GENERATION_TOKENS: 50,
            }
        )
        # Candidate 1: only generation tokens (shared prompt not re-counted)
        collector.log_request_metrics_dict(
            {
                MetricsCollector.labelname_finish_reason: "end_id",
                MetricNames.GENERATION_TOKENS: 42,
            }
        )
        # Candidate 2: only generation tokens
        collector.log_request_metrics_dict(
            {
                MetricsCollector.labelname_finish_reason: "end_id",
                MetricNames.GENERATION_TOKENS: 38,
            }
        )
        # Prompt counted once, generation tokens summed across all candidates
        assert _get_counter_value(collector, "counter_prompt_tokens") == 128
        assert _get_counter_value(collector, "counter_generation_tokens") == 130  # 50 + 42 + 38


def _get_histogram_sum(collector, metric_name: str, dp_rank: int | None = None):
    """Return the sum of all observations in a Prometheus histogram."""
    histogram = getattr(collector, metric_name)
    labels = {**collector.labels, **({"dp_rank": str(dp_rank)} if dp_rank is not None else {})}
    for metric in REGISTRY.collect():
        if metric.name == histogram._name:
            for sample in metric.samples:
                if sample.name.endswith("_sum") and sample.labels == labels:
                    return sample.value
    return 0.0


def _get_histogram_count(collector, metric_name: str, dp_rank: int | None = None):
    """Return the number of observations in a Prometheus histogram."""
    histogram = getattr(collector, metric_name)
    labels = {**collector.labels, **({"dp_rank": str(dp_rank)} if dp_rank is not None else {})}
    for metric in REGISTRY.collect():
        if metric.name == histogram._name:
            for sample in metric.samples:
                if sample.name.endswith("_count") and sample.labels == labels:
                    return int(sample.value)
    return 0


class TestPerRequestPhaseHistograms:
    """Test request_prefill_time_seconds, _decode_time_seconds, _inference_time_seconds."""

    def test_prefill_time_observed(self, collector):
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        assert _get_histogram_count(collector, "histogram_prefill_time_request") == 1
        assert _get_histogram_sum(collector, "histogram_prefill_time_request") == pytest.approx(0.2)

    def test_decode_time_observed(self, collector):
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        assert _get_histogram_count(collector, "histogram_decode_time_request") == 1
        assert _get_histogram_sum(collector, "histogram_decode_time_request") == pytest.approx(2.2)

    def test_inference_time_observed(self, collector):
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        assert _get_histogram_count(collector, "histogram_inference_time_request") == 1
        assert _get_histogram_sum(collector, "histogram_inference_time_request") == pytest.approx(
            2.4
        )

    def test_e2e_time_observed(self, collector):
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        assert _get_histogram_count(collector, "histogram_e2e_time_request") == 1
        assert _get_histogram_sum(collector, "histogram_e2e_time_request") == pytest.approx(2.5)

    def test_ttft_observed(self, collector):
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        assert _get_histogram_count(collector, "histogram_time_to_first_token") == 1
        assert _get_histogram_sum(collector, "histogram_time_to_first_token") == pytest.approx(0.3)

    def test_tpot_observed(self, collector):
        collector.log_request_metrics_dict(SAMPLE_REQUEST_METRICS_FULL)
        assert _get_histogram_count(collector, "histogram_time_per_output_token") == 1
        assert _get_histogram_sum(collector, "histogram_time_per_output_token") == pytest.approx(
            0.05
        )

    def test_missing_phase_times_no_observation(self, collector):
        """No histogram observations when phase times are absent."""
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.E2E: 1.0,
            MetricNames.TTFT: 0.1,
        }
        collector.log_request_metrics_dict(metrics)
        assert _get_histogram_count(collector, "histogram_prefill_time_request") == 0
        assert _get_histogram_count(collector, "histogram_decode_time_request") == 0
        assert _get_histogram_count(collector, "histogram_inference_time_request") == 0

    def test_no_observation_without_finish_reason(self, collector):
        """Phase histograms must not be updated for in-progress requests."""
        metrics_no_finish = {
            MetricNames.E2E: 1.0,
            MetricNames.PREFILL_TIME: 0.2,
            MetricNames.DECODE_TIME: 0.8,
            MetricNames.INFERENCE_TIME: 1.0,
            MetricNames.PROMPT_TOKENS: 10,
            MetricNames.GENERATION_TOKENS: 5,
        }
        collector.log_request_metrics_dict(metrics_no_finish)
        assert _get_histogram_count(collector, "histogram_prefill_time_request") == 0
        assert _get_counter_value(collector, "counter_prompt_tokens") == 0

    def test_queue_time_zero_is_recorded_to_prometheus(self, collector):
        """REQUEST_QUEUE_TIME=0 must reach the Prometheus histogram (not silently dropped)."""
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.E2E: 2.5,
            MetricNames.TTFT: 0.3,
            MetricNames.REQUEST_QUEUE_TIME: 0.0,  # immediate scheduling
        }
        collector.log_request_metrics_dict(metrics)
        assert _get_histogram_count(collector, "histogram_queue_time_request") == 1
        assert _get_histogram_sum(collector, "histogram_queue_time_request") == pytest.approx(0.0)


# Shared timing fixture used across TestProcessReqPerfMetrics tests.
_FULL_TIMESTAMPS = {
    RequestEventTiming.ARRIVAL_TIME: 1000.0,
    RequestEventTiming.FIRST_SCHEDULED_TIME: 1000.05,
    RequestEventTiming.FIRST_TOKEN_TIME: 1000.3,
    RequestEventTiming.LAST_TOKEN_TIME: 1002.5,
}


class TestProcessReqPerfMetrics:
    """Unit tests for process_req_perf_metrics (new phase timings + token counts)."""

    def test_phase_timings_computed(self):
        stat = process_req_perf_metrics(_FULL_TIMESTAMPS, output_length=50)

        assert stat[MetricNames.PREFILL_TIME] == pytest.approx(0.25)
        assert stat[MetricNames.DECODE_TIME] == pytest.approx(2.2)
        assert stat[MetricNames.INFERENCE_TIME] == pytest.approx(2.45)

    def test_base_latencies_computed(self):
        stat = process_req_perf_metrics(_FULL_TIMESTAMPS, output_length=50)

        assert stat[MetricNames.TTFT] == pytest.approx(0.3)
        assert stat[MetricNames.E2E] == pytest.approx(2.5)

    def test_zero_queue_time_is_included(self):
        """REQUEST_QUEUE_TIME=0 (instant scheduling) must not be filtered out."""
        timestamps = {
            RequestEventTiming.ARRIVAL_TIME: 1000.0,
            RequestEventTiming.FIRST_SCHEDULED_TIME: 1000.0,  # same as arrival
            RequestEventTiming.FIRST_TOKEN_TIME: 1000.3,
            RequestEventTiming.LAST_TOKEN_TIME: 1002.5,
        }
        stat = process_req_perf_metrics(timestamps, output_length=50)
        assert MetricNames.REQUEST_QUEUE_TIME in stat
        assert stat[MetricNames.REQUEST_QUEUE_TIME] == pytest.approx(0.0)

    def test_generation_tokens_in_stat(self):
        stat = process_req_perf_metrics(_FULL_TIMESTAMPS, output_length=50)
        assert stat[MetricNames.GENERATION_TOKENS] == 50

    def test_output_length_one_has_tokens_but_no_tpot(self):
        """GENERATION_TOKENS is present but TPOT is excluded for single-token output."""
        stat = process_req_perf_metrics(_FULL_TIMESTAMPS, output_length=1)
        assert stat[MetricNames.GENERATION_TOKENS] == 1
        assert MetricNames.TPOT not in stat

    def test_per_candidate_metrics_computed_independently(self):
        """Each candidate gets its own GENERATION_TOKENS and TPOT.

        Even when candidates have different output lengths.
        """
        stat_a = process_req_perf_metrics(_FULL_TIMESTAMPS, output_length=50)
        stat_b = process_req_perf_metrics(_FULL_TIMESTAMPS, output_length=30)
        assert stat_a[MetricNames.GENERATION_TOKENS] == 50
        assert stat_b[MetricNames.GENERATION_TOKENS] == 30
        # TPOT differs because output_length differs
        assert stat_a[MetricNames.TPOT] != stat_b[MetricNames.TPOT]

    def test_zero_output_length_excludes_tokens(self):
        stat = process_req_perf_metrics(_FULL_TIMESTAMPS, output_length=0)
        assert MetricNames.GENERATION_TOKENS not in stat

    def test_missing_timestamps_no_phase_timings(self):
        """When only the arrival timestamp is present, phase metrics are absent."""
        # Key must be RequestEventTiming enum to match dict lookups.
        raw = {RequestEventTiming.ARRIVAL_TIME: 1000.0}
        stat = process_req_perf_metrics(raw, output_length=10)
        assert MetricNames.PREFILL_TIME not in stat
        assert MetricNames.DECODE_TIME not in stat
        assert MetricNames.INFERENCE_TIME not in stat
        assert MetricNames.TTFT not in stat
        assert MetricNames.E2E not in stat

    def test_clock_skew_negative_phase_time_is_dropped(self):
        """Negative phase durations (clock skew) must not appear in output.

        Non-negative metrics must still be present.
        """
        skewed = {
            RequestEventTiming.ARRIVAL_TIME: 1000.0,
            RequestEventTiming.FIRST_SCHEDULED_TIME: 1000.05,
            # first_token before first_scheduled — invalid clock ordering
            RequestEventTiming.FIRST_TOKEN_TIME: 1000.02,
            RequestEventTiming.LAST_TOKEN_TIME: 1002.5,
        }
        stat = process_req_perf_metrics(skewed, output_length=50)
        # PREFILL_TIME = 1000.02 - 1000.05 = -0.03 → must be absent
        assert MetricNames.PREFILL_TIME not in stat
        # Non-negative metrics must still be present
        assert MetricNames.TTFT in stat
        assert stat[MetricNames.TTFT] == pytest.approx(0.02)
        assert MetricNames.E2E in stat
        assert stat[MetricNames.E2E] == pytest.approx(2.5)
        assert MetricNames.DECODE_TIME in stat
        assert stat[MetricNames.DECODE_TIME] == pytest.approx(2.48)

    def test_negative_queue_time_is_dropped(self):
        """Negative REQUEST_QUEUE_TIME due to clock skew must not appear.

        When arrival is after first_scheduled due to clock skew,
        the output should not contain the metric.
        """
        skewed = {
            RequestEventTiming.ARRIVAL_TIME: 1000.10,  # arrives after scheduled
            RequestEventTiming.FIRST_SCHEDULED_TIME: 1000.05,
            RequestEventTiming.FIRST_TOKEN_TIME: 1000.5,
            RequestEventTiming.LAST_TOKEN_TIME: 1002.5,
        }
        stat = process_req_perf_metrics(skewed, output_length=50)
        # REQUEST_QUEUE_TIME = 1000.05 - 1000.10 = -0.05 → must be absent
        assert MetricNames.REQUEST_QUEUE_TIME not in stat
        # Other metrics are still valid
        assert MetricNames.PREFILL_TIME in stat

    def test_empty_stats_returns_empty(self):
        assert process_req_perf_metrics(None, output_length=10) == {}


class TestCollectedRequestRecords:
    @pytest.mark.parametrize("exposure", ["http", "openengine"])
    def test_completed_request_record_is_collected_once_and_exposed_directly(
        self, collector, exposure
    ):
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from tensorrt_llm.executor.request import GenerationRequest
        from tensorrt_llm.llmapi.engine_client.result import GenerationResult
        from tensorrt_llm.metrics.perf import PerfMetricsCollector, PerfMetricsRecord
        from tensorrt_llm.sampling_params import SamplingParams

        request = GenerationRequest([1, 2], SamplingParams()).set_id(1)
        result = GenerationResult(request)
        result._done = True
        result.per_pos_drafted = [4, 2]
        result.per_pos_accepted = [3, 1]
        output = SimpleNamespace(
            finish_reason="end_id",
            token_ids=[3, 4],
            request_perf_metrics=None,
            prompt_logprobs=None,
            length=2,
            cumulative_logprob=None,
            logprobs=None,
        )
        stats = {
            RequestEventTiming.ARRIVAL_TIME: 10.0,
            RequestEventTiming.FIRST_TOKEN_TIME: 11.0,
            RequestEventTiming.LAST_TOKEN_TIME: 12.0,
        }
        with (
            patch.object(
                PerfMetricsCollector, "collect_request", wraps=PerfMetricsCollector.collect_request
            ) as collect,
            patch.object(
                PerfMetricsRecord, "request_metrics", side_effect=AssertionError("unexpected thaw")
            ),
        ):
            result.record_stats(output, stats)
            result.per_pos_accepted[0] = 99
            result.per_pos_drafted[0] = 99
            assert result.candidate_metrics[0][MetricNames.SPEC_DEC_ACCEPTED_PER_POS] == [3, 1]
            assert result.candidate_metrics[0][MetricNames.SPEC_DEC_DRAFTED_PER_POS] == [4, 2]
            # Compatibility dictionaries stay mutable without changing the collected observation.
            result.candidate_metrics[0][MetricNames.E2E] = 999
            result.candidate_metrics[0][MetricNames.SPEC_DEC_ACCEPTED_PER_POS][0] = 999
            if exposure == "http":
                from tensorrt_llm.serve.openai_server import OpenAIServer

                server = SimpleNamespace(
                    metrics_collector=collector,
                    _collect_perf_metrics=False,
                    _iteration_stats_collector_task=None,
                )
                asyncio.run(OpenAIServer._extract_metrics(server, result, None))
            else:
                from tensorrt_llm.grpc.openengine.metrics import OpenEngineMetrics

                metrics = SimpleNamespace(
                    collector=collector, _collect_requests=True, _record_error=Mock()
                )
                OpenEngineMetrics.record_result(metrics, result)
                metrics._record_error.assert_not_called()
            assert collect.call_count == 1
        assert _get_counter_value(collector, "counter_generation_tokens") == 2
        assert _get_counter_value(collector, "counter_prompt_tokens") == 2
        assert _get_histogram_count(collector, "histogram_e2e_time_request") == 1
        assert _get_histogram_sum(collector, "histogram_e2e_time_request") == 2.0
        assert result.candidate_metric_records[0].per_req[
            MetricNames.SPEC_DEC_ACCEPTED_PER_POS
        ] == (3, 1)


class TestCustomHistogramBuckets:
    """Tests for configurable Prometheus histogram bucket boundaries."""

    def test_custom_buckets_applied(self):
        """Custom bucket lists are reflected in the created histograms."""
        labels = {"model_name": "test_model"}
        custom_e2e = [0.1, 0.5, 1.0, 5.0, 10.0]
        custom_ttft = [0.001, 0.01, 0.1, 1.0]
        c = MetricsCollector(
            labels, e2e_request_latency_buckets=custom_e2e, time_to_first_token_buckets=custom_ttft
        )
        # prometheus_client appends +Inf automatically
        assert list(c.histogram_e2e_time_request._upper_bounds) == custom_e2e + [float("inf")]
        assert list(c.histogram_time_to_first_token._upper_bounds) == custom_ttft + [float("inf")]

    def test_none_uses_defaults(self):
        """None (unset) falls back to the built-in default bucket boundaries."""
        labels = {"model_name": "test_model"}
        c = MetricsCollector(labels)
        default_e2e = [
            0.3,
            0.5,
            0.8,
            1.0,
            1.5,
            2.0,
            2.5,
            5.0,
            10.0,
            15.0,
            20.0,
            30.0,
            40.0,
            50.0,
            60.0,
            120.0,
            240.0,
            480.0,
            960.0,
            1920.0,
            7680.0,
        ]
        assert list(c.histogram_e2e_time_request._upper_bounds) == default_e2e + [float("inf")]

    def test_empty_bucket_list_raises(self):
        """Passing an empty list must raise ValueError at MetricsCollector init."""
        labels = {"model_name": "test_model"}
        with pytest.raises(ValueError, match="must not be empty"):
            MetricsCollector(labels, e2e_request_latency_buckets=[])

    def test_unsorted_bucket_list_raises(self):
        """Passing an unsorted list must raise ValueError at MetricsCollector init."""
        labels = {"model_name": "test_model"}
        with pytest.raises(ValueError, match="must be strictly increasing"):
            MetricsCollector(labels, time_to_first_token_buckets=[1.0, 0.5, 2.0])

    def test_duplicate_bucket_values_raises(self):
        """Passing duplicate values must raise ValueError (not strictly increasing)."""
        labels = {"model_name": "test_model"}
        with pytest.raises(ValueError, match="must be strictly increasing"):
            MetricsCollector(labels, e2e_request_latency_buckets=[1.0, 1.0, 2.0])


# ---------------------------------------------------------------------------
# Tests for kvCacheIterationStats (from main — TRTLLM-11421)
# ---------------------------------------------------------------------------


def _make_kv_iter_collector() -> MetricsCollector:
    """Construct a fresh MetricsCollector for kv_iter tests.

    Uses a unique label so the autouse clean_registry fixture does not
    collide with collectors from other tests in this module.
    """
    return MetricsCollector(labels={"kv_iter_test": "true"})


class TestLogIterationStatsKvCacheIteration:
    def test_no_kv_cache_iteration_stats(self):
        """When kvCacheIterationStats is absent, new metrics should not error."""
        collector = _make_kv_iter_collector()
        stats = {"kvCacheStats": {"cacheHitRate": 0.5, "usedNumBlocks": 10, "maxNumBlocks": 20}}
        # Should not raise
        collector.log_iteration_stats(stats)

    def test_gauges_updated(self):
        """Host utilization and iter reuse rate gauges should be set."""
        collector = _make_kv_iter_collector()
        stats = {
            "kvCacheIterationStats": {
                "16": {
                    "primaryMaxNumBlocks": 100,
                    "primaryFreeNumBlocks": 60,
                    "primaryUsedNumBlocks": 40,
                    "secondaryMaxNumBlocks": 50,
                    "secondaryFreeNumBlocks": 30,
                    "secondaryUsedNumBlocks": 20,
                    "iterAllocTotalBlocks": 8,
                    "iterAllocNewBlocks": 3,
                    "iterReusedBlocks": 5,
                    "iterFullReusedBlocks": 4,
                    "iterPartialReusedBlocks": 1,
                    "iterMissedBlocks": 3,
                    "iterCacheHitRate": 0.625,
                    "iterGenAllocBlocks": 2,
                    "iterOnboardBlocks": 1,
                    "iterOnboardBytes": 4096,
                    "iterOffloadBlocks": 0,
                    "iterOffloadBytes": 0,
                }
            }
        }
        stats["iterDiskPrefetchBlocks"] = 7
        # Two GPU levels: the split keeps them apart even though they share a tier name.
        stats["iterCachedTokensByLevel"] = [5, 2, 1]
        stats["kvCacheLevelTiers"] = ["gpu", "gpu", "host"]
        collector.log_iteration_stats(stats)

        # Host utilization = 20/50 = 0.4
        assert _get_gauge_value(collector, "kv_cache_host_utilization", dp_rank=0) == pytest.approx(
            0.4
        )
        # Iter reuse rate = 5/(5+3) = 0.625
        assert _get_gauge_value(collector, "kv_cache_iter_reuse_rate", dp_rank=0) == pytest.approx(
            0.625
        )
        assert _get_counter_value(collector, "kv_cache_disk_prefetch_blocks_total", dp_rank=0) == 7
        assert [
            _counter_value_with_labels(
                collector.counter_tokens_cached_prompt_by_tier,
                {**collector.labels, "dp_rank": "0", "cache_level": str(level), "cache_tier": tier},
            )
            for level, tier in enumerate(["gpu", "gpu", "host"])
        ] == [5, 2, 1]
        # No connector serves tokens, so no connector series is reported.
        assert not _has_series(
            collector.counter_tokens_cached_prompt_by_tier,
            {**collector.labels, "dp_rank": "0", "cache_level": "", "cache_tier": "connector"},
        )

    def test_disk_io_metrics_accumulation_and_gauges(self) -> None:
        """IterDiskIo counters accumulate and gauges refresh on sampled dp_rank=0 records."""
        collector = _make_kv_iter_collector()
        disk_io_r0 = DiskIoIterationStats(
            read_bytes=1 << 19,
            write_bytes=1 << 20,
            required_write_bytes=1 << 18,
            background_write_bytes=3 << 18,
            read_ops=4,
            write_ops=8,
            read_errors=1,
            write_errors=2,
            busy_time_ns=500_000_000,
            queue_depth=3,
            pending_write_bytes=4096,
            reserve_evicted_pages=5,
            reserve_deferred_pages=6,
            failed_pages=1,
            onboarded_requests=2,
            onboard_failures=1,
            retained_copies=15,
            onboards_in_flight=2,
        )
        stats_r0: dict = {"attentionDpRank": 0}
        append_kv_cache_iteration_stats(
            stats_r0,
            KVCacheV2IterationStatsReport(
                by_window_size={},
                by_pool_group={},
                disk_io_stats=disk_io_r0,
            ),
        )
        record = PerfMetricsCollector.collect_iteration(stats_r0)
        assert record.per_rank["iterDiskIo"] == stats_r0["iterDiskIo"]
        assert "iterDiskIo" not in record.per_iter
        collector.log_iteration_stats(stats_r0)
        assert _get_gauge_value(collector, "kv_cache_disk_pending_write_bytes", dp_rank=0) == 4096
        assert _get_gauge_value(collector, "kv_cache_disk_queue_depth", dp_rank=0) == 3
        assert _get_gauge_value(collector, "kv_cache_disk_retained_copies", dp_rank=0) == 15
        assert _get_gauge_value(collector, "kv_cache_disk_onboards_in_flight", dp_rank=0) == 2

        collector.log_iteration_stats(
            {
                "attentionDpRank": 0,
                "iterDiskIo": {
                    **stats_r0["iterDiskIo"],
                    "pendingWriteBytes": 0,
                    "queueDepth": 0,
                    "retainedCopies": 12,
                    "onboardsInFlight": 0,
                },
            }
        )

        # Rank 0 counters accumulated across both calls; gauges reflect latest values.
        assert _get_counter_value(collector, "kv_cache_disk_read_bytes_total", dp_rank=0) == 1 << 20
        assert (
            _get_counter_value(collector, "kv_cache_disk_write_bytes_total", dp_rank=0) == 2 << 20
        )
        assert (
            _get_counter_value(collector, "kv_cache_disk_required_write_bytes_total", dp_rank=0)
            == 2 << 18
        )
        assert (
            _get_counter_value(collector, "kv_cache_disk_background_write_bytes_total", dp_rank=0)
            == 6 << 18
        )
        assert _get_counter_value(collector, "kv_cache_disk_read_ops_total", dp_rank=0) == 8
        assert _get_counter_value(collector, "kv_cache_disk_write_ops_total", dp_rank=0) == 16
        assert _get_counter_value(collector, "kv_cache_disk_read_errors_total", dp_rank=0) == 2
        assert _get_counter_value(collector, "kv_cache_disk_write_errors_total", dp_rank=0) == 4
        assert _get_counter_value(
            collector, "kv_cache_disk_busy_seconds_total", dp_rank=0
        ) == pytest.approx(1.0)
        assert _get_counter_value(collector, "kv_cache_disk_failed_pages_total", dp_rank=0) == 2
        assert (
            _get_counter_value(collector, "kv_cache_host_reserve_moved_pages_total", dp_rank=0)
            == 10
        )
        assert _get_gauge_value(collector, "kv_cache_host_reserve_deferred_pages", dp_rank=0) == 6
        assert (
            _get_counter_value(collector, "kv_cache_disk_onboarded_requests_total", dp_rank=0) == 4
        )
        assert _get_counter_value(collector, "kv_cache_disk_onboard_failures_total", dp_rank=0) == 2
        assert _get_gauge_value(collector, "kv_cache_disk_pending_write_bytes", dp_rank=0) == 0
        assert _get_gauge_value(collector, "kv_cache_disk_queue_depth", dp_rank=0) == 0
        assert _get_gauge_value(collector, "kv_cache_disk_retained_copies", dp_rank=0) == 12
        assert _get_gauge_value(collector, "kv_cache_disk_onboards_in_flight", dp_rank=0) == 0

    def test_disk_io_collector_keys_partition_serialized_fields(self) -> None:
        """Collector counter, gauge, and special keys partition serialized iterDiskIo fields."""
        collector = _make_kv_iter_collector()
        serialized_keys = set(serialize_disk_io_iteration_stats(DiskIoIterationStats()))
        counter_keys = {key for key, _ in collector._disk_io_counters}
        gauge_keys = {key for key, _ in collector._disk_io_gauges}
        special_keys = {"busyTimeMs", "onboardWaitMs"}

        assert counter_keys.isdisjoint(gauge_keys)
        assert counter_keys.isdisjoint(special_keys)
        assert gauge_keys.isdisjoint(special_keys)
        assert counter_keys | gauge_keys | special_keys == serialized_keys

        expected_gauge_keys = {
            name.split("_")[0] + "".join(part.capitalize() for part in name.split("_")[1:])
            for name in DISK_IO_GAUGE_FIELDS
        }
        assert gauge_keys == expected_gauge_keys

    def test_connector_cached_tokens_logged_as_connector_tier(self):
        collector = _make_kv_iter_collector()
        connector_labels = {
            **collector.labels,
            "dp_rank": "0",
            "cache_level": "",
            "cache_tier": "connector",
        }

        # The series is visible before the connector serves its first token.
        collector.log_iteration_stats({"iterConnectorCachedTokens": 0})
        assert _has_series(collector.counter_tokens_cached_prompt_by_tier, connector_labels)
        assert (
            _counter_value_with_labels(
                collector.counter_tokens_cached_prompt_by_tier, connector_labels
            )
            == 0
        )

        collector.log_iteration_stats({"iterConnectorCachedTokens": 6})
        collector.log_iteration_stats({"iterConnectorCachedTokens": 4})
        assert (
            _counter_value_with_labels(
                collector.counter_tokens_cached_prompt_by_tier, connector_labels
            )
            == 10
        )

    def test_counters_incremented(self):
        """Counter metrics should accumulate deltas across calls."""
        collector = _make_kv_iter_collector()
        stats = {
            "kvCacheIterationStats": {
                "16": {
                    "primaryMaxNumBlocks": 100,
                    "primaryFreeNumBlocks": 60,
                    "primaryUsedNumBlocks": 40,
                    "secondaryMaxNumBlocks": 0,
                    "secondaryFreeNumBlocks": 0,
                    "secondaryUsedNumBlocks": 0,
                    "iterAllocTotalBlocks": 8,
                    "iterAllocNewBlocks": 3,
                    "iterReusedBlocks": 5,
                    "iterFullReusedBlocks": 4,
                    "iterPartialReusedBlocks": 1,
                    "iterMissedBlocks": 3,
                    "iterCacheHitRate": 0.625,
                    "iterGenAllocBlocks": 2,
                    "iterOnboardBlocks": 1,
                    "iterOnboardBytes": 4096,
                    "iterOffloadBlocks": 1,
                    "iterOffloadBytes": 2048,
                    "iterIntraDeviceCopyBlocks": 2,
                    "iterIntraDeviceCopyBytes": 8192,
                }
            }
        }

        # Read baseline counter values (may be non-zero from prior tests)
        before_reused = _get_counter_value(collector, "kv_cache_iter_reused_blocks", dp_rank=0)
        before_missed = _get_counter_value(collector, "kv_cache_iter_missed_blocks", dp_rank=0)
        before_onboard = _get_counter_value(collector, "kv_cache_onboard_bytes_total", dp_rank=0)
        before_intra_device = _get_counter_value(
            collector, "kv_cache_intra_device_copy_bytes_total", dp_rank=0
        )

        # First call
        collector.log_iteration_stats(stats)
        assert _get_counter_value(
            collector, "kv_cache_iter_reused_blocks", dp_rank=0
        ) - before_reused == pytest.approx(5)
        assert _get_counter_value(
            collector, "kv_cache_iter_missed_blocks", dp_rank=0
        ) - before_missed == pytest.approx(3)
        assert _get_counter_value(
            collector, "kv_cache_onboard_bytes_total", dp_rank=0
        ) - before_onboard == pytest.approx(4096)
        assert _get_counter_value(
            collector, "kv_cache_intra_device_copy_bytes_total", dp_rank=0
        ) - before_intra_device == pytest.approx(8192)

        # Second call — counters should accumulate further
        collector.log_iteration_stats(stats)
        assert _get_counter_value(
            collector, "kv_cache_iter_reused_blocks", dp_rank=0
        ) - before_reused == pytest.approx(10)
        assert _get_counter_value(
            collector, "kv_cache_iter_missed_blocks", dp_rank=0
        ) - before_missed == pytest.approx(6)
        assert _get_counter_value(
            collector, "kv_cache_onboard_bytes_total", dp_rank=0
        ) - before_onboard == pytest.approx(8192)
        assert _get_counter_value(
            collector, "kv_cache_intra_device_copy_bytes_total", dp_rank=0
        ) - before_intra_device == pytest.approx(16384)

    def test_v2_lifecycle_and_pool_group_stats_are_aggregated(self):
        """V2 split stats should aggregate reuse from lifecycle and storage from PG."""
        collector = _make_kv_iter_collector()
        stats = {
            "kvCacheIterationStatsByLifecycle": {
                "0": {
                    "iterReusedBlocks": 5,
                    "iterFullReusedBlocks": 4,
                    "iterPartialReusedBlocks": 1,
                    "iterMissedBlocks": 3,
                    "iterConnectorReusedBlocks": 2,
                },
                "1": {
                    "kind": "ssm",
                    "snapshotStats": {
                        "iterSnapshotLookups": 2,
                        "iterSnapshotHits": 1,
                        "iterSnapshotMisses": 1,
                        "iterSnapshotHitRate": 0.5,
                        "iterReusedTokens": 128,
                        "iterUnreusedTokens": 64,
                        "iterAlignedSnapshotHits": 1,
                        "iterUnalignedSnapshotHits": 0,
                    },
                },
            },
            "kvCacheIterationStatsByPoolGroup": {
                "0": {
                    "iterGenAllocBlocks": 2,
                    "iterOnboardBytes": 4096,
                    "iterOffloadBytes": 2048,
                    "iterIntraDeviceCopyBytes": 8192,
                }
            },
            "kvCacheIterationStatsByColdPoolGroup": {
                "0": {
                    "secondaryMaxNumBlocks": 50,
                    "secondaryUsedNumBlocks": 20,
                }
            },
        }

        before_reused = _get_counter_value(collector, "kv_cache_iter_reused_blocks", dp_rank=0)
        before_missed = _get_counter_value(collector, "kv_cache_iter_missed_blocks", dp_rank=0)
        before_connector_reused = _get_counter_value(
            collector, "kv_cache_iter_connector_reused_blocks", dp_rank=0
        )
        before_gen_alloc = _get_counter_value(
            collector, "kv_cache_gen_alloc_blocks_total", dp_rank=0
        )
        before_onboard = _get_counter_value(collector, "kv_cache_onboard_bytes_total", dp_rank=0)

        collector.log_iteration_stats(stats)

        assert _get_gauge_value(collector, "kv_cache_host_utilization", dp_rank=0) == pytest.approx(
            0.4
        )
        assert _get_gauge_value(collector, "kv_cache_iter_reuse_rate", dp_rank=0) == pytest.approx(
            5 / 8
        )
        assert _get_counter_value(
            collector, "kv_cache_iter_reused_blocks", dp_rank=0
        ) - before_reused == pytest.approx(5)
        assert _get_counter_value(
            collector, "kv_cache_iter_missed_blocks", dp_rank=0
        ) - before_missed == pytest.approx(3)
        assert _get_counter_value(
            collector, "kv_cache_iter_connector_reused_blocks", dp_rank=0
        ) - before_connector_reused == pytest.approx(2)
        assert _get_counter_value(
            collector, "kv_cache_gen_alloc_blocks_total", dp_rank=0
        ) - before_gen_alloc == pytest.approx(2)
        assert _get_counter_value(
            collector, "kv_cache_onboard_bytes_total", dp_rank=0
        ) - before_onboard == pytest.approx(4096)

    def test_v2_cold_pool_group_stats_work_without_hot_views(self):
        """A cold-only V2 report should still update host utilization."""
        collector = _make_kv_iter_collector()
        stats = {
            "kvCacheIterationStatsByColdPoolGroup": {
                "0": {
                    "secondaryMaxNumBlocks": 50,
                    "secondaryUsedNumBlocks": 20,
                }
            }
        }

        collector.log_iteration_stats(stats)

        assert _get_gauge_value(collector, "kv_cache_host_utilization", dp_rank=0) == pytest.approx(
            0.4
        )

    def test_v2_ssm_only_lifecycle_falls_back_to_attention_window_stats(self):
        """An SSM lifecycle entry must not hide attention's window aggregate."""
        collector = _make_kv_iter_collector()
        stats = {
            "kvCacheIterationStats": {
                "16": {
                    "iterReusedBlocks": 2,
                    "iterFullReusedBlocks": 2,
                    "iterPartialReusedBlocks": 0,
                    "iterMissedBlocks": 2,
                }
            },
            "kvCacheIterationStatsByLifecycle": {
                "1": {
                    "kind": "ssm",
                    "snapshotStats": {
                        "iterSnapshotLookups": 1,
                        "iterSnapshotHits": 1,
                        "iterSnapshotMisses": 0,
                        "iterSnapshotHitRate": 1.0,
                        "iterReusedTokens": 32,
                        "iterUnreusedTokens": 0,
                        "iterAlignedSnapshotHits": 1,
                        "iterUnalignedSnapshotHits": 0,
                    },
                }
            },
        }
        before_reused = _get_counter_value(collector, "kv_cache_iter_reused_blocks", dp_rank=0)
        before_missed = _get_counter_value(collector, "kv_cache_iter_missed_blocks", dp_rank=0)

        collector.log_iteration_stats(stats)

        assert _get_gauge_value(collector, "kv_cache_iter_reuse_rate", dp_rank=0) == pytest.approx(
            0.5
        )
        assert _get_counter_value(
            collector, "kv_cache_iter_reused_blocks", dp_rank=0
        ) - before_reused == pytest.approx(2)
        assert _get_counter_value(
            collector, "kv_cache_iter_missed_blocks", dp_rank=0
        ) - before_missed == pytest.approx(2)

    def test_multiple_windows_aggregated(self):
        """Stats from multiple window sizes should be summed."""
        collector = _make_kv_iter_collector()
        ws16 = {
            "primaryMaxNumBlocks": 50,
            "primaryFreeNumBlocks": 30,
            "primaryUsedNumBlocks": 20,
            "secondaryMaxNumBlocks": 10,
            "secondaryFreeNumBlocks": 5,
            "secondaryUsedNumBlocks": 5,
            "iterAllocTotalBlocks": 4,
            "iterAllocNewBlocks": 2,
            "iterReusedBlocks": 2,
            "iterFullReusedBlocks": 2,
            "iterPartialReusedBlocks": 0,
            "iterMissedBlocks": 2,
            "iterCacheHitRate": 0.5,
            "iterGenAllocBlocks": 1,
            "iterOnboardBlocks": 0,
            "iterOnboardBytes": 0,
            "iterOffloadBlocks": 0,
            "iterOffloadBytes": 0,
        }
        ws64 = {
            "primaryMaxNumBlocks": 50,
            "primaryFreeNumBlocks": 40,
            "primaryUsedNumBlocks": 10,
            "secondaryMaxNumBlocks": 10,
            "secondaryFreeNumBlocks": 2,
            "secondaryUsedNumBlocks": 8,
            "iterAllocTotalBlocks": 5,
            "iterAllocNewBlocks": 2,
            "iterReusedBlocks": 3,
            "iterFullReusedBlocks": 1,
            "iterPartialReusedBlocks": 2,
            "iterMissedBlocks": 2,
            "iterCacheHitRate": 0.6,
            "iterGenAllocBlocks": 0,
            "iterOnboardBlocks": 1,
            "iterOnboardBytes": 8192,
            "iterOffloadBlocks": 0,
            "iterOffloadBytes": 0,
        }
        stats = {"kvCacheIterationStats": {"16": ws16, "64": ws64}}

        # Read baseline
        before_reused = _get_counter_value(collector, "kv_cache_iter_reused_blocks", dp_rank=0)

        collector.log_iteration_stats(stats)

        # Host utilization = (5+8) / (10+10) = 13/20 = 0.65
        assert _get_gauge_value(collector, "kv_cache_host_utilization", dp_rank=0) == pytest.approx(
            0.65
        )
        # Iter reuse rate = (2+3) / (2+3+2+2) = 5/9
        assert _get_gauge_value(collector, "kv_cache_iter_reuse_rate", dp_rank=0) == pytest.approx(
            5 / 9
        )
        # Counters: delta should be 5 (2+3)
        assert _get_counter_value(
            collector, "kv_cache_iter_reused_blocks", dp_rank=0
        ) - before_reused == pytest.approx(5)

    def test_zero_deltas_no_counter_increment(self):
        """When all deltas are zero, counters should not increment."""
        collector = _make_kv_iter_collector()
        stats = {
            "kvCacheIterationStats": {
                "16": {
                    "primaryMaxNumBlocks": 100,
                    "primaryFreeNumBlocks": 100,
                    "primaryUsedNumBlocks": 0,
                    "secondaryMaxNumBlocks": 0,
                    "secondaryFreeNumBlocks": 0,
                    "secondaryUsedNumBlocks": 0,
                    "iterAllocTotalBlocks": 0,
                    "iterAllocNewBlocks": 0,
                    "iterReusedBlocks": 0,
                    "iterFullReusedBlocks": 0,
                    "iterPartialReusedBlocks": 0,
                    "iterMissedBlocks": 0,
                    "iterCacheHitRate": 0.0,
                    "iterGenAllocBlocks": 0,
                    "iterOnboardBlocks": 0,
                    "iterOnboardBytes": 0,
                    "iterOffloadBlocks": 0,
                    "iterOffloadBytes": 0,
                }
            }
        }
        before_reused = _get_counter_value(collector, "kv_cache_iter_reused_blocks", dp_rank=0)
        before_missed = _get_counter_value(collector, "kv_cache_iter_missed_blocks", dp_rank=0)
        collector.log_iteration_stats(stats)
        assert _get_counter_value(
            collector, "kv_cache_iter_reused_blocks", dp_rank=0
        ) == pytest.approx(before_reused)
        assert _get_counter_value(
            collector, "kv_cache_iter_missed_blocks", dp_rank=0
        ) == pytest.approx(before_missed)


# ---------------------------------------------------------------------------
# Tests for metrics added by this PR (prompt cache, per-position spec
# decode, perplexity, prefill batch occupancy, request errors)
# ---------------------------------------------------------------------------


def _counter_value_with_labels(metric, labels: Dict[str, str]) -> float:
    """Get the current value of a Prometheus counter with extra labels."""
    return metric.labels(**labels)._value.get()


def _has_series(metric, labels: Dict[str, str]) -> bool:
    """Whether a labelled series exists, without creating it as ``metric.labels`` would."""
    return tuple(labels[name] for name in metric._labelnames) in metric._metrics


class TestPromptCacheMetrics:
    """trtllm_prompt_cached_tokens_total counter + trtllm_prompt_cached_tokens histogram."""

    def test_cached_tokens_counter_incremented(self, collector):
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.PROMPT_CACHE_CACHED_TOKENS: 256,
        }
        collector.log_request_metrics_dict(metrics)
        assert _get_counter_value(collector, "counter_tokens_cached_prompt") == 256

    def test_cached_tokens_histogram_observed(self, collector):
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.PROMPT_CACHE_CACHED_TOKENS: 256,
        }
        collector.log_request_metrics_dict(metrics)
        assert _get_histogram_count(collector, "histogram_tokens_cached_prompt") == 1
        assert _get_histogram_sum(collector, "histogram_tokens_cached_prompt") == pytest.approx(
            256.0
        )

    def test_zero_cached_tokens_histogram_but_not_counter(self, collector):
        """Zero cache hits must reach the histogram (cache-miss bucket) without bumping the counter."""
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.PROMPT_CACHE_CACHED_TOKENS: 0,
        }
        collector.log_request_metrics_dict(metrics)
        assert _get_counter_value(collector, "counter_tokens_cached_prompt") == 0
        assert _get_histogram_count(collector, "histogram_tokens_cached_prompt") == 1
        assert _get_histogram_sum(collector, "histogram_tokens_cached_prompt") == pytest.approx(0.0)

    def test_cached_tokens_accumulate(self, collector):
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.PROMPT_CACHE_CACHED_TOKENS: 128,
        }
        collector.log_request_metrics_dict(metrics)
        collector.log_request_metrics_dict(metrics)
        assert _get_counter_value(collector, "counter_tokens_cached_prompt") == 256
        assert _get_histogram_count(collector, "histogram_tokens_cached_prompt") == 2

    def test_cache_metrics_absent_no_increment(self, collector):
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.E2E: 1.0,
        }
        collector.log_request_metrics_dict(metrics)
        assert _get_counter_value(collector, "counter_tokens_cached_prompt") == 0
        assert _get_histogram_count(collector, "histogram_tokens_cached_prompt") == 0

    def test_no_observation_without_finish_reason(self, collector):
        """Per-request metrics must only fire on finish_reason."""
        metrics = {MetricNames.PROMPT_CACHE_CACHED_TOKENS: 64}
        collector.log_request_metrics_dict(metrics)
        assert _get_counter_value(collector, "counter_tokens_cached_prompt") == 0
        assert _get_histogram_count(collector, "histogram_tokens_cached_prompt") == 0


class TestPerPositionSpecDecodeMetrics:
    """Per-position drafted/accepted counters labeled by token_position."""

    def test_per_position_counters_incremented(self, collector):
        drafted = [3, 3, 2, 1] + [0] * 12
        accepted = [3, 2, 1, 0] + [0] * 12
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.SPEC_DEC_DRAFTED_PER_POS: drafted,
            MetricNames.SPEC_DEC_ACCEPTED_PER_POS: accepted,
        }
        collector.log_request_metrics_dict(metrics)
        # Positions 0..3 have non-zero drafted; the loop walks up to the last
        # non-zero drafted position inclusive.
        for pos in range(4):
            labels = {**collector.labels, "token_position": str(pos)}
            d_val = _counter_value_with_labels(
                collector.counter_tokens_drafted_per_position, labels
            )
            a_val = _counter_value_with_labels(
                collector.counter_tokens_accepted_per_position, labels
            )
            assert d_val == drafted[pos]
            assert a_val == accepted[pos]

    def test_trailing_zeros_do_not_create_series(self, collector):
        """Positions past the last non-zero drafted index must not appear in label series."""
        drafted = [5, 4] + [0] * 14
        accepted = [5, 3] + [0] * 14
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.SPEC_DEC_DRAFTED_PER_POS: drafted,
            MetricNames.SPEC_DEC_ACCEPTED_PER_POS: accepted,
        }
        collector.log_request_metrics_dict(metrics)
        existing_pos = {
            sample.labels.get("token_position")
            for metric in REGISTRY.collect()
            if metric.name == collector.counter_tokens_drafted_per_position._name
            for sample in metric.samples
            if sample.name.endswith("_total")
        }
        # Only positions 0 and 1 should have label series.
        assert existing_pos == {"0", "1"}

    def test_aggregate_fallback_single_position(self, collector):
        """When the C++ fallback supplies a single-element array, only position 0 is updated."""
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.SPEC_DEC_DRAFTED_PER_POS: [10],
            MetricNames.SPEC_DEC_ACCEPTED_PER_POS: [7],
        }
        collector.log_request_metrics_dict(metrics)
        labels0 = {**collector.labels, "token_position": "0"}
        assert (
            _counter_value_with_labels(collector.counter_tokens_drafted_per_position, labels0) == 10
        )
        assert (
            _counter_value_with_labels(collector.counter_tokens_accepted_per_position, labels0) == 7
        )

    def test_absent_arrays_no_error(self, collector):
        metrics = {MetricsCollector.labelname_finish_reason: "end_id"}
        collector.log_request_metrics_dict(metrics)  # must not raise

    def test_label_cardinality_is_capped(self, collector):
        """Deep drafting must not create unbounded token_position series.

        The per-request arrays grow with max_draft_len so per-request acceptance
        is not truncated, but each position is one Prometheus time series per
        model, so the metrics side caps them independently.
        """
        deep = MAX_SPEC_DECODE_POSITION_LABELS + 5
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.SPEC_DEC_DRAFTED_PER_POS: [1] * deep,
            MetricNames.SPEC_DEC_ACCEPTED_PER_POS: [1] * deep,
        }
        collector.log_request_metrics_dict(metrics)
        existing_pos = {
            sample.labels.get("token_position")
            for metric in REGISTRY.collect()
            if metric.name == collector.counter_tokens_drafted_per_position._name
            for sample in metric.samples
            if sample.name.endswith("_total")
        }
        assert existing_pos == {str(p) for p in range(MAX_SPEC_DECODE_POSITION_LABELS)}

    def test_no_observation_without_finish_reason(self, collector):
        """No per-position counter updates when finish_reason is missing."""
        metrics = {
            MetricNames.SPEC_DEC_DRAFTED_PER_POS: [3, 2],
            MetricNames.SPEC_DEC_ACCEPTED_PER_POS: [3, 1],
        }
        collector.log_request_metrics_dict(metrics)
        existing_pos = {
            sample.labels.get("token_position")
            for metric in REGISTRY.collect()
            if metric.name == collector.counter_tokens_drafted_per_position._name
            for sample in metric.samples
            if sample.name.endswith("_total")
        }
        assert existing_pos == set()


class TestPerplexityHistograms:
    """trtllm_prefill_perplexity and trtllm_generation_perplexity histograms."""

    def test_prefill_perplexity_observed(self, collector):
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.PREFILL_PERPLEXITY: 5.5,
        }
        collector.log_request_metrics_dict(metrics)
        assert _get_histogram_count(collector, "histogram_prefill_perplexity") == 1
        assert _get_histogram_sum(collector, "histogram_prefill_perplexity") == pytest.approx(5.5)

    def test_generation_perplexity_observed(self, collector):
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.GENERATION_PERPLEXITY: 12.3,
        }
        collector.log_request_metrics_dict(metrics)
        assert _get_histogram_count(collector, "histogram_generation_perplexity") == 1
        assert _get_histogram_sum(collector, "histogram_generation_perplexity") == pytest.approx(
            12.3
        )

    def test_perplexity_absent_no_observation(self, collector):
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.E2E: 1.0,
        }
        collector.log_request_metrics_dict(metrics)
        assert _get_histogram_count(collector, "histogram_prefill_perplexity") == 0
        assert _get_histogram_count(collector, "histogram_generation_perplexity") == 0

    @pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
    def test_non_finite_perplexity_dropped(self, collector, value):
        """Non-finite values (inf / -inf / NaN) must be filtered out by math.isfinite guard."""
        metrics = {
            MetricsCollector.labelname_finish_reason: "end_id",
            MetricNames.PREFILL_PERPLEXITY: value,
            MetricNames.GENERATION_PERPLEXITY: value,
        }
        collector.log_request_metrics_dict(metrics)
        assert _get_histogram_count(collector, "histogram_prefill_perplexity") == 0
        assert _get_histogram_count(collector, "histogram_generation_perplexity") == 0

    def test_no_observation_without_finish_reason(self, collector):
        metrics = {
            MetricNames.PREFILL_PERPLEXITY: 4.2,
            MetricNames.GENERATION_PERPLEXITY: 8.1,
        }
        collector.log_request_metrics_dict(metrics)
        assert _get_histogram_count(collector, "histogram_prefill_perplexity") == 0
        assert _get_histogram_count(collector, "histogram_generation_perplexity") == 0


class TestPrefillBatchOccupancy:
    """Iteration-level: trtllm_prefill_batch_occupancy and trtllm_prefill_batch_tokens."""

    def test_occupancy_computed(self, collector):
        # numContextRequests=2 / maxNumActiveRequests=10 = 0.2
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)
        assert _get_gauge_value(
            collector, "gauge_prefill_batch_occupancy", dp_rank=0
        ) == pytest.approx(0.2)

    def test_prefill_batch_tokens_histogram(self, collector):
        # numCtxTokens=256 observed once
        collector.log_iteration_stats(SAMPLE_ITERATION_STATS)
        assert _get_histogram_count(collector, "histogram_prefill_batch_tokens", dp_rank=0) == 1
        assert _get_histogram_sum(
            collector, "histogram_prefill_batch_tokens", dp_rank=0
        ) == pytest.approx(256.0)

    def test_zero_ctx_tokens_no_histogram_observation(self, collector):
        stats = {
            **SAMPLE_ITERATION_STATS,
            "inflightBatchingStats": {
                **SAMPLE_ITERATION_STATS["inflightBatchingStats"],
                "numCtxTokens": 0,
            },
        }
        collector.log_iteration_stats(stats)
        assert _get_histogram_count(collector, "histogram_prefill_batch_tokens", dp_rank=0) == 0

    def test_zero_max_active_no_divide_by_zero(self, collector):
        """maxNumActiveRequests=0 must not divide-by-zero or update the gauge."""
        stats = {**SAMPLE_ITERATION_STATS, "maxNumActiveRequests": 0}
        collector.log_iteration_stats(stats)
        # Gauge default is 0; the guard skips the update so the value stays 0.
        assert _get_gauge_value(collector, "gauge_prefill_batch_occupancy", dp_rank=0) == 0

    def test_occupancy_full(self, collector):
        """When numContextRequests == maxNumActiveRequests, occupancy = 1.0."""
        stats = {
            **SAMPLE_ITERATION_STATS,
            "maxNumActiveRequests": 4,
            "inflightBatchingStats": {
                **SAMPLE_ITERATION_STATS["inflightBatchingStats"],
                "numContextRequests": 4,
            },
        }
        collector.log_iteration_stats(stats)
        assert _get_gauge_value(
            collector, "gauge_prefill_batch_occupancy", dp_rank=0
        ) == pytest.approx(1.0)

    def test_missing_ifb_stats_no_error(self, collector):
        """No inflightBatchingStats → no histogram observation and no gauge update."""
        stats = {k: v for k, v in SAMPLE_ITERATION_STATS.items() if k != "inflightBatchingStats"}
        collector.log_iteration_stats(stats)
        assert _get_histogram_count(collector, "histogram_prefill_batch_tokens", dp_rank=0) == 0


class TestRequestErrorCounter:
    """trtllm_request_error_total counter via log_request_error()."""

    def test_error_counter_incremented_by_code(self, collector):
        collector.log_request_error(http_code=400)
        labels = {**collector.labels, "http_code": "400"}
        assert _counter_value_with_labels(collector.counter_request_error, labels) == 1

    def test_error_counter_accumulates_per_code(self, collector):
        collector.log_request_error(http_code=400)
        collector.log_request_error(http_code=400)
        collector.log_request_error(http_code=500)
        labels_400 = {**collector.labels, "http_code": "400"}
        labels_500 = {**collector.labels, "http_code": "500"}
        assert _counter_value_with_labels(collector.counter_request_error, labels_400) == 2
        assert _counter_value_with_labels(collector.counter_request_error, labels_500) == 1

    def test_error_counter_accepts_string_code(self, collector):
        """log_request_error stringifies the code, so int and str arguments produce the same series."""
        collector.log_request_error(http_code=400)
        collector.log_request_error(http_code="400")
        labels = {**collector.labels, "http_code": "400"}
        assert _counter_value_with_labels(collector.counter_request_error, labels) == 2

    def test_error_counter_default_empty_code(self, collector):
        """Default http_code='' should still produce a valid series."""
        collector.log_request_error()
        labels = {**collector.labels, "http_code": ""}
        assert _counter_value_with_labels(collector.counter_request_error, labels) == 1


@pytest.fixture
def scrape(collector):
    def read(name: str, **labels):
        return [
            sample.value
            for family in REGISTRY.collect()
            for sample in family.samples
            if sample.name == "trtllm_" + name
            and all(sample.labels.get(key) == str(value) for key, value in labels.items())
        ]

    return read


def test_iteration_record_exports_rank_owned_timings_and_transfer_outcomes(collector, scrape):
    for rank, outcomes in ((1, (1, 0, 2)), (0, (2, 1, 0)), (0, (2, 1, 0)), (0, (5, 2, 1))):
        collector.log_iteration_stats(
            IterationStatsRecord(
                IterationStats(),
                attention_dp_rank=rank,
                host_step_time_ms=4.0,
                gpu_forward_time_ms=2.0,
                prev_device_step_time_ms=3.0,
                scheduler_mode="overlap",
            ).to_dict()
        )
        collector.log_iteration_stats(
            {
                "attentionDpRank": rank,
                "kvTransferOutcomes": dict(zip(("success", "error", "timeout"), outcomes)),
            }
        )
    collector.log_iteration_stats(
        {
            "isQueueSnapshot": True,
            "schedulerMode": "overlap",
            "hostStepTimeMS": 0.0,
            "prevDeviceStepTimeMS": 0.0,
            "gpuForwardTimeMS": 0.0,
        }
    )
    assert scrape("host_step_time_seconds", scheduler_mode="overlap") == [0.004]
    assert scrape("prev_device_step_time_seconds", scheduler_mode="overlap") == [0.003]
    assert scrape("gpu_forward_duration_seconds_sum", scheduler_mode="overlap") == [0.006]
    assert scrape("host_step_duration_seconds_count", scheduler_mode="overlap") == [3]
    assert scrape("kv_cache_transfer_requests_total", dp_rank=0, outcome="success") == [5]
    assert scrape("kv_cache_transfer_requests_total", dp_rank=1, outcome="timeout") == [2]


def test_storage_report_exports_capacity_and_cumulative_movement(collector, scrape, mocker):
    report = KVCacheV2IterationStatsReport(
        {},
        {},
        cache_level_tiers=["gpu", "host"],
        num_conversations=7,
        storage_stats=[
            {
                "cacheLevel": 1,
                "poolGroupId": 2,
                "slotSize": (32, 32),
                "totalNumBlocks": 10,
                "freeNumBlocks": 2,
                "evictableNumBlocks": 3,
                "restoredBlocks": 4,
                "evictedBlocks": 0,
            }
        ],
    )
    record = IterationStatsRecord(IterationStats(), kv_iteration_stats=report, attention_dp_rank=3)
    collector.log_iteration_stats(record.to_dict())
    blocks = mocker.spy(collector.kv_cache_tier_moved_blocks, "labels")
    moved_bytes = mocker.spy(collector.kv_cache_tier_moved_bytes, "labels")
    collector.log_iteration_stats(record.to_dict())
    blocks.assert_not_called()
    moved_bytes.assert_not_called()
    for restored in (6, 1, 2):
        report.storage_stats[0]["restoredBlocks"] = restored
        collector.log_iteration_stats(record.to_dict())
    labels = dict(dp_rank=3, cache_level=1, cache_tier="host", pool_group=2)
    assert scrape("kv_cache_tier_blocks", **labels, state="unavailable") == [5]
    assert scrape("kv_cache_tier_bytes", **labels, state="evictable") == [192]
    assert scrape("kv_cache_tier_moved_blocks_total", **labels, operation="restore") == [7]
    assert scrape("kv_cache_tier_moved_bytes_total", **labels, operation="restore") == [448]
    assert scrape("kv_cache_tier_moved_blocks_total", **labels, operation="evict") == [0]
    assert not scrape("kv_cache_tier_blocks", dp_rank=0)
    assert scrape("kv_cache_num_conversations", dp_rank=3) == [7]


def _conversation_request(conversation_id="session", *, lora=None, salt=None):
    return SimpleNamespace(
        py_conversation_params=SimpleNamespace(conversation_id=conversation_id)
        if conversation_id is not None
        else None,
        is_dummy_request=False,
        lora_task_id=lora,
        cache_salt=salt,
    )


def test_worker_conversations_export_namespace_refresh_and_idle_expiry(collector, scrape):
    from tensorrt_llm._torch.pyexecutor.conversation_activity import ConversationActivityTracker

    manager = ConversationActivityTracker(now=0.0, max_entries=3)
    for request in (
        _conversation_request(" session "),
        _conversation_request(),
        _conversation_request(lora=1),
        _conversation_request(salt="other"),
        _conversation_request(None),
    ):
        manager.observe_admission(request, 1.0)
    manager.observe_admission(_conversation_request(), 500.0)
    for now, short, long, complete in (
        (600.0, 3, 3, 0),
        (601.0, 1, 3, 0),
        (1100.0, 0, 3, 0),
        (3600.0, 0, 3, 1),
        (4100.0, 0, 0, 1),
    ):
        collector.log_iteration_stats(
            {"attentionDpRank": 3, "conversationActivity": manager.snapshot_activity(now).to_dict()}
        )
        assert scrape("conversation_unique_seen", dp_rank=3, window="10m") == [short]
        assert scrape("conversation_unique_seen", dp_rank=3, window="1h") == [long]
        assert scrape("conversation_unique_seen_complete", dp_rank=3, window="1h") == [complete]
    assert not scrape("conversation_unique_seen", dp_rank=0)


@pytest.mark.parametrize("limit", ["entries", "identity_bytes"])
def test_worker_conversation_overflow_preserves_refresh_and_recovers(collector, scrape, limit):
    from tensorrt_llm._torch.pyexecutor.conversation_activity import ConversationActivityTracker

    limits = {"max_entries": 1} if limit == "entries" else {"max_identity_bytes": 1024}
    manager = ConversationActivityTracker(now=0.0, **limits)
    request = _conversation_request()
    manager.observe_admission(request, 1.0)
    rejected = _conversation_request("other" if limit == "entries" else "x" * 2048)
    manager.observe_admission(rejected, 10.0)
    manager.observe_admission(request, 11.0)
    for now, count, complete in ((600.0, 1, 0), (610.0, 1, 1), (611.0, 0, 1)):
        row = {
            "attentionDpRank": 2,
            "conversationActivity": manager.snapshot_activity(now).to_dict(),
        }
        collector.log_iteration_stats(row)
        collector.log_iteration_stats(row)
        assert scrape("conversation_unique_seen", dp_rank=2, window="10m") == [count]
        assert scrape("conversation_unique_seen_complete", dp_rank=2, window="10m") == [complete]
        assert scrape(
            "conversation_tracking_overflow_total", dp_rank=2, window="10m", reason=limit
        ) == [1]
