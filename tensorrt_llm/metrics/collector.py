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
"""Long-lived Prometheus exposure for collected performance observations."""

import math
import time
from collections.abc import Iterable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Dict, List, Optional, TypeVar, Union

from tensorrt_llm.logger import logger

from .enums import MetricNames
from .perf import (FINISH_REASON_LABEL, KV_MOVEMENT_WINDOW_FIELDS,
                   PerfMetricsCollector, PerfMetricsRecord, _freeze,
                   kv_cache_utilization, kv_pool_rows, pool_counts,
                   total_pool_count)

if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry, Counter
    from prometheus_client.metrics import MetricWrapperBase

    from tensorrt_llm.llmapi.llm_args import BaseLlmArgs

# Upper bound on distinct ``token_position`` label values for the per-position
# speculative-decoding counters. Each position is one Prometheus time series per
# model, so this caps label cardinality no matter how deep a request drafts.
# This bound used to be implicit in the per-request arrays' fixed length; those
# now grow with max_draft_len so per-request accuracy is not truncated, which
# makes the metrics-side limit its own explicit concern.
MAX_SPEC_DECODE_POSITION_LABELS = 16

_PROCESSING_TIME_BUCKETS = (
    0.0001,
    0.00025,
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
)


def speculative_config_info(args: "BaseLlmArgs") -> Optional[Dict[str, str]]:
    """Summarize the speculative-decoding config of ``args`` as string labels.

    Returns None when speculative decoding is not configured. The summary is
    shared by the Prometheus config-info gauge and the ``/v1/models`` metadata
    that benchmark clients read to choose their EOS handling.
    """
    spec_config_obj = getattr(args, "speculative_config", None) or getattr(
        args, "decoding_config", None)
    if spec_config_obj is None:
        return None
    speculative_config = {"spec_enabled": "true"}
    decoding_type = getattr(spec_config_obj, "decoding_type", None)
    if decoding_type is not None:
        speculative_config["spec_method"] = str(decoding_type)
    max_draft_len = getattr(spec_config_obj, "max_draft_len", None)
    if max_draft_len is not None:
        speculative_config["spec_num_tokens"] = str(max_draft_len)
    draft_model = getattr(spec_config_obj, "speculative_model", None)
    if draft_model is not None:
        speculative_config["spec_draft_model"] = str(draft_model)
    return speculative_config


_Metric = TypeVar("_Metric", bound="MetricWrapperBase")
_JSON_SCALARS = (int, float, str, bool, type(None))


def _has_json_values(values: Iterable[object]) -> bool:
    for value in values:
        kind = type(value)
        if kind in _JSON_SCALARS:
            continue
        if kind is dict:
            if not _has_json_values(value.values()):
                return False
        elif kind is list:
            if not _has_json_values(value):
                return False
        else:
            return False
    return True


# Adapted from https://github.com/vllm-project/vllm/blob/v0.10.0rc1/vllm/engine/metrics.py#L30
class PrometheusExposure:
    """Collects and logs metrics from TensorRT-LLM engine stats to Prometheus.

    Used by OpenAIServer in tensorrt_llm/serve/openai_server.py.

    Args:
        labels: A key-value dictionary of labels to add as metadata to all created Prometheus metrics. Useful for
        distinguishing between multiple series of the same metric name. Example:
        {"model_name": "nemotron-nano-3", "engine_type": "trtllm"}

    See Shared performance metrics collection in the serving documentation.
    """
    labelname_finish_reason = FINISH_REASON_LABEL
    labelname_cache_level = "cache_level"
    labelname_cache_tier = "cache_tier"
    labelname_dp_rank = "dp_rank"

    @classmethod
    def from_args(
        cls,
        args: "BaseLlmArgs",
        model: str,
        *,
        registry: "Optional[CollectorRegistry]" = None,
        gauge_multiprocess_mode: str = "all",
    ) -> "MetricsCollector":
        """Build a collector using the shared serving labels and bucket configuration."""
        config = getattr(args, "prometheus_metrics_config", None)
        buckets = {
            name: getattr(config, name, None)
            for name in ("e2e_request_latency_buckets",
                         "time_to_first_token_buckets",
                         "time_per_output_token_buckets",
                         "request_queue_time_buckets",
                         "request_prefill_time_buckets",
                         "request_decode_time_buckets",
                         "request_inference_time_buckets")
        }
        return cls(
            {
                "model_name": model,
                "engine_type": args.backend or "unknown"
            },
            **buckets,
            registry=registry,
            gauge_multiprocess_mode=gauge_multiprocess_mode)

    def __init__(
        self,
        labels: Dict[str, str],
        e2e_request_latency_buckets: Optional[List[float]] = None,
        time_to_first_token_buckets: Optional[List[float]] = None,
        time_per_output_token_buckets: Optional[List[float]] = None,
        request_queue_time_buckets: Optional[List[float]] = None,
        request_prefill_time_buckets: Optional[List[float]] = None,
        request_decode_time_buckets: Optional[List[float]] = None,
        request_inference_time_buckets: Optional[List[float]] = None,
        registry: "Optional[CollectorRegistry]" = None,
        gauge_multiprocess_mode: str = "all",
    ) -> None:
        from prometheus_client import REGISTRY, Counter, Gauge, Histogram
        self._registry = REGISTRY if registry is None else registry
        self._gauge_multiprocess_mode = gauge_multiprocess_mode
        Counter = partial(Counter, registry=self._registry)
        self._counter_cls = Counter
        Histogram = partial(Histogram, registry=self._registry)
        Gauge = partial(Gauge,
                        registry=self._registry,
                        multiprocess_mode=gauge_multiprocess_mode)
        _bucket_params = {
            "e2e_request_latency_buckets": e2e_request_latency_buckets,
            "time_to_first_token_buckets": time_to_first_token_buckets,
            "time_per_output_token_buckets": time_per_output_token_buckets,
            "request_queue_time_buckets": request_queue_time_buckets,
            "request_prefill_time_buckets": request_prefill_time_buckets,
            "request_decode_time_buckets": request_decode_time_buckets,
            "request_inference_time_buckets": request_inference_time_buckets,
        }
        for name, buckets in _bucket_params.items():
            if buckets is None:
                continue
            if len(buckets) == 0:
                raise ValueError(f"{name} must not be empty when provided.")
            if any(a >= b for a, b in zip(buckets, buckets[1:])):
                raise ValueError(
                    f"{name} must be strictly increasing, got {buckets}.")
        self.last_log_time = time.time()
        self.labels = labels
        self._child_labelnames: dict["MetricWrapperBase", tuple[str, ...]] = {}
        self._last_rank_snapshots: dict[str, object] = {}
        iteration_labelnames = (*self.labels, self.labelname_dp_rank)
        self.metric_prefix = "trtllm_"

        self.finish_reason_label = {
            MetricsCollector.labelname_finish_reason: "unknown"
        }
        self.labels_with_finished_reason = {
            **self.labels,
            **self.finish_reason_label
        }

        self.counter_request_success = Counter(
            name=self.metric_prefix + "request_success_total",
            documentation="Count of successfully processed requests.",
            labelnames=self.labels_with_finished_reason.keys())

        self.histogram_e2e_time_request = Histogram(
            name=self.metric_prefix + "e2e_request_latency_seconds",
            documentation="Histogram of end to end request latency in seconds.",
            buckets=e2e_request_latency_buckets or [
                0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0,
                40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0
            ],
            labelnames=self.labels.keys())

        self.histogram_time_to_first_token = Histogram(
            name=self.metric_prefix + "time_to_first_token_seconds",
            documentation="Histogram of time to first token in seconds.",
            buckets=time_to_first_token_buckets or [
                0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5,
                0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0,
                2560.0
            ],
            labelnames=self.labels.keys())

        self.histogram_time_per_output_token = Histogram(
            name=self.metric_prefix + "time_per_output_token_seconds",
            documentation="Histogram of time per output token in seconds.",
            buckets=time_per_output_token_buckets or [
                0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75,
                1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0
            ],
            labelnames=self.labels.keys())

        self.histogram_queue_time_request = Histogram(
            name=self.metric_prefix + "request_queue_time_seconds",
            documentation=
            "Histogram of time spent in WAITING phase for request.",
            buckets=request_queue_time_buckets or [
                0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0,
                40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0
            ],
            labelnames=self.labels.keys())

        self.histogram_prefill_time_request = Histogram(
            name=self.metric_prefix + "request_prefill_time_seconds",
            documentation=
            "Histogram of prefill (context) phase duration in seconds "
            "(first_token_time - first_scheduled_time).",
            buckets=request_prefill_time_buckets or [
                0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
                10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0
            ],
            labelnames=self.labels.keys())

        self.histogram_decode_time_request = Histogram(
            name=self.metric_prefix + "request_decode_time_seconds",
            documentation=
            "Histogram of decode (generation) phase duration in seconds "
            "(last_token_time - first_token_time).",
            buckets=request_decode_time_buckets or [
                0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0,
                40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0
            ],
            labelnames=self.labels.keys())

        self.histogram_inference_time_request = Histogram(
            name=self.metric_prefix + "request_inference_time_seconds",
            documentation="Histogram of total inference duration in seconds "
            "(last_token_time - first_scheduled_time).",
            buckets=request_inference_time_buckets or [
                0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0,
                40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0
            ],
            labelnames=self.labels.keys())

        self.counter_prompt_tokens = Counter(
            name=self.metric_prefix + "prompt_tokens_total",
            documentation=
            "Cumulative number of prompt (input) tokens processed.",
            labelnames=self.labels.keys())

        self.counter_generation_tokens = Counter(
            name=self.metric_prefix + "generation_tokens_total",
            documentation=
            "Cumulative number of generation (output) tokens produced.",
            labelnames=self.labels.keys())

        storage_labels = [
            *iteration_labelnames, self.labelname_cache_level,
            self.labelname_cache_tier, "pool_group"
        ]
        self.kv_cache_tier_blocks = Gauge(
            name=self.metric_prefix + "kv_cache_tier_blocks",
            documentation=
            "Storage slots by configured level, pool group and disjoint state",
            labelnames=[*storage_labels, "state"])
        self.kv_cache_tier_bytes = Gauge(
            name=self.metric_prefix + "kv_cache_tier_bytes",
            documentation=
            "Logical slot bytes by configured level, pool group and disjoint state",
            labelnames=[*storage_labels, "state"])
        self.kv_cache_movement_window_blocks = Gauge(
            name=self.metric_prefix + "kv_cache_movement_window_blocks",
            documentation=
            "Hot-pool block movements in the last observed KV statistics window",
            labelnames=[*iteration_labelnames, "operation"])
        self.kv_cache_movement_window_blocks_by_pool = Gauge(
            name=self.metric_prefix + "kv_cache_movement_window_blocks_by_pool",
            documentation=
            "Block movements in the last observed KV statistics window by hot pool",
            labelnames=[*iteration_labelnames, "pool_group", "operation"])
        self._kv_movement_window_pools: dict[str, set[int]] = {}
        self.kv_cache_tier_moved_blocks = Counter(
            name=self.metric_prefix + "kv_cache_tier_moved_blocks_total",
            documentation=
            "Cumulative restored, evicted or dropped storage slots",
            labelnames=[*storage_labels, "operation"])
        self.kv_cache_tier_moved_bytes = Counter(
            name=self.metric_prefix + "kv_cache_tier_moved_bytes_total",
            documentation=
            "Cumulative restored, evicted or dropped logical slot bytes",
            labelnames=[*storage_labels, "operation"])
        self._prev_tier_movement: dict[tuple[str, int, int, str], int] = {}
        activity_labelnames = (*iteration_labelnames, "window")
        self.conversation_unique_seen = Gauge(
            name=self.metric_prefix + "conversation_unique_seen",
            documentation=
            "Namespace-scoped conversations admitted by this worker in the rolling window; a lower bound when incomplete",
            labelnames=activity_labelnames)
        self.conversation_unique_seen_complete = Gauge(
            name=self.metric_prefix + "conversation_unique_seen_complete",
            documentation=
            "Whether the full activity window was observed without skipped identities",
            labelnames=activity_labelnames)
        self.conversation_tracking_overflow = Counter(
            name=self.metric_prefix + "conversation_tracking_overflow_total",
            documentation=
            "Admission observations skipped because conversation tracking storage was full",
            labelnames=(*activity_labelnames, "reason"))
        self._prev_conversation_overflow: dict[tuple[str, str, str], int] = {}

        self.kv_cache_num_conversations = Gauge(
            name=self.metric_prefix + "kv_cache_num_conversations",
            documentation=
            "Tracked KV-cache conversation entries scoped by LoRA task and cache salt",
            labelnames=iteration_labelnames)

        self.kv_cache_hit_rate = Gauge(name=self.metric_prefix +
                                       "kv_cache_hit_rate",
                                       documentation="KV cache hit rate",
                                       labelnames=iteration_labelnames)
        self.kv_cache_reused_blocks = Counter(
            name=self.metric_prefix + "kv_cache_reused_blocks",
            documentation=
            "Cumulative number of KV cache blocks reused (cache hits)",
            labelnames=iteration_labelnames)
        self.kv_cache_missed_blocks = Counter(
            name=self.metric_prefix + "kv_cache_missed_blocks",
            documentation=
            "Cumulative number of KV cache blocks missed (cache misses)",
            labelnames=iteration_labelnames)
        self.kv_cache_utilization = Gauge(name=self.metric_prefix +
                                          "kv_cache_utilization",
                                          documentation="KV cache utilization",
                                          labelnames=iteration_labelnames)
        self._prev_reused_blocks: dict[str, int] = {}
        self._prev_missed_blocks: dict[str, int] = {}

        # Per-iteration KV cache gauges
        self.kv_cache_host_utilization = Gauge(
            name=self.metric_prefix + "kv_cache_host_utilization",
            documentation="KV cache host (secondary) pool utilization",
            labelnames=iteration_labelnames)
        self.kv_cache_iter_reuse_rate = Gauge(
            name=self.metric_prefix + "kv_cache_iter_reuse_rate",
            documentation="Per-iteration KV cache block reuse rate",
            labelnames=iteration_labelnames)

        # Per-iteration KV cache counters (monotonically increasing via accumulated deltas)
        self.kv_cache_iter_reused_blocks = Counter(
            name=self.metric_prefix + "kv_cache_iter_reused_blocks",
            documentation="Total reused KV cache blocks (full + partial)",
            labelnames=iteration_labelnames)
        self.kv_cache_iter_full_reused_blocks = Counter(
            name=self.metric_prefix + "kv_cache_iter_full_reused_blocks",
            documentation="Total fully reused KV cache blocks",
            labelnames=iteration_labelnames)
        self.kv_cache_iter_partial_reused_blocks = Counter(
            name=self.metric_prefix + "kv_cache_iter_partial_reused_blocks",
            documentation="Total partially reused KV cache blocks",
            labelnames=iteration_labelnames)
        self.kv_cache_iter_missed_blocks = Counter(
            name=self.metric_prefix + "kv_cache_iter_missed_blocks",
            documentation="Total missed KV cache blocks (context phase)",
            labelnames=iteration_labelnames)
        self.kv_cache_iter_connector_reused_blocks = Counter(
            name=self.metric_prefix + "kv_cache_iter_connector_reused_blocks",
            documentation=
            "Total reused KV cache blocks loaded by a KV cache connector "
            "from an external store (a subset of the reused blocks). Counted "
            "when the load is accepted, before an asynchronous transfer "
            "completes.",
            labelnames=iteration_labelnames)
        self.kv_cache_gen_alloc_blocks_total = Counter(
            name=self.metric_prefix + "kv_cache_gen_alloc_blocks_total",
            documentation="Total blocks allocated during generation phase",
            labelnames=iteration_labelnames)
        self.kv_cache_onboard_bytes_total = Counter(
            name=self.metric_prefix + "kv_cache_onboard_bytes_total",
            documentation="Total bytes transferred from host to GPU (onboard)",
            labelnames=iteration_labelnames)
        self.kv_cache_offload_bytes_total = Counter(
            name=self.metric_prefix + "kv_cache_offload_bytes_total",
            documentation="Total bytes transferred from GPU to host (offload)",
            labelnames=iteration_labelnames)
        self.kv_cache_disk_prefetch_blocks_total = Counter(
            name=self.metric_prefix + "kv_cache_disk_prefetch_blocks_total",
            documentation=(
                "Process-lifetime total V2 KV-cache blocks migrated from disk "
                "to host by the prefetch mechanism. "
                "Resets only when the serving process restarts."),
            labelnames=iteration_labelnames)
        # V2 disk tier metrics, from the iteration stats' iterDiskIo. Under attention DP,
        # KV iteration stats (and therefore these series) report dp_rank 0 only.
        self.kv_cache_disk_read_bytes_total = Counter(
            name=self.metric_prefix + "kv_cache_disk_read_bytes_total",
            documentation="Total bytes the KV cache read from its disk tier",
            labelnames=iteration_labelnames)
        self.kv_cache_disk_write_bytes_total = Counter(
            name=self.metric_prefix + "kv_cache_disk_write_bytes_total",
            documentation="Total bytes the KV cache wrote to its disk tier",
            labelnames=iteration_labelnames)
        self.kv_cache_disk_required_write_bytes_total = Counter(
            name=self.metric_prefix +
            "kv_cache_disk_required_write_bytes_total",
            documentation=(
                "Total bytes written to the disk tier by required evictions"),
            labelnames=iteration_labelnames)
        self.kv_cache_disk_background_write_bytes_total = Counter(
            name=self.metric_prefix +
            "kv_cache_disk_background_write_bytes_total",
            documentation=("Total bytes written to the disk tier by background "
                           "write-through and host-reserve transfers"),
            labelnames=iteration_labelnames)
        self.kv_cache_disk_read_ops_total = Counter(
            name=self.metric_prefix + "kv_cache_disk_read_ops_total",
            documentation="Total disk tier read operations completed",
            labelnames=iteration_labelnames)
        self.kv_cache_disk_write_ops_total = Counter(
            name=self.metric_prefix + "kv_cache_disk_write_ops_total",
            documentation="Total disk tier write operations completed",
            labelnames=iteration_labelnames)
        self.kv_cache_disk_read_errors_total = Counter(
            name=self.metric_prefix + "kv_cache_disk_read_errors_total",
            documentation="Total disk tier read operations that failed",
            labelnames=iteration_labelnames)
        self.kv_cache_disk_write_errors_total = Counter(
            name=self.metric_prefix + "kv_cache_disk_write_errors_total",
            documentation="Total disk tier write operations that failed",
            labelnames=iteration_labelnames)
        self.kv_cache_disk_busy_seconds_total = Counter(
            name=self.metric_prefix + "kv_cache_disk_busy_seconds_total",
            documentation=(
                "Total worker time spent executing disk tier I/O in seconds"),
            labelnames=iteration_labelnames)
        self.kv_cache_disk_failed_pages_total = Counter(
            name=self.metric_prefix + "kv_cache_disk_failed_pages_total",
            documentation=(
                "Total KV cache pages whose disk read or write failed and "
                "that left prefix reuse"),
            labelnames=iteration_labelnames)
        self.kv_cache_host_reserve_moved_pages_total = Counter(
            name=self.metric_prefix + "kv_cache_host_reserve_moved_pages_total",
            documentation=(
                "Total host pages moved to disk ahead of demand to keep "
                "the host tier's reserve of free slots (including zero-write "
                "takebacks of retained disk copies)"),
            labelnames=iteration_labelnames)
        self.kv_cache_host_reserve_deferred_pages = Gauge(
            name=self.metric_prefix + "kv_cache_host_reserve_deferred_pages",
            documentation=(
                "Host pages short of the reserve left for a later step because "
                "queued disk writes were at their cap; refreshes on records "
                "that fetch KV iteration stats "
                "(kv_cache_config.iteration_stats_interval)"),
            labelnames=iteration_labelnames)
        self.kv_cache_disk_onboarded_requests_total = Counter(
            name=self.metric_prefix + "kv_cache_disk_onboarded_requests_total",
            documentation=(
                "Total context requests that successfully completed async disk "
                "onboarding"),
            labelnames=iteration_labelnames)
        self.kv_cache_disk_onboard_failures_total = Counter(
            name=self.metric_prefix + "kv_cache_disk_onboard_failures_total",
            documentation=(
                "Total context requests whose async disk onboarding failed"),
            labelnames=iteration_labelnames)
        self.kv_cache_disk_pending_write_bytes = Gauge(
            name=self.metric_prefix + "kv_cache_disk_pending_write_bytes",
            documentation=(
                "Disk tier write bytes queued but not yet complete; refreshes "
                "on records that fetch KV iteration stats "
                "(kv_cache_config.iteration_stats_interval)"),
            labelnames=iteration_labelnames)
        self.kv_cache_disk_queue_depth = Gauge(
            name=self.metric_prefix + "kv_cache_disk_queue_depth",
            documentation=(
                "Disk tier I/O pool queue depth; refreshes on records that "
                "fetch KV iteration stats "
                "(kv_cache_config.iteration_stats_interval)"),
            labelnames=iteration_labelnames)
        self.kv_cache_disk_retained_copies = Gauge(
            name=self.metric_prefix + "kv_cache_disk_retained_copies",
            documentation=(
                "Disk copies retained for pages also living in a hotter tier "
                "(kept after restore or written through); refreshes on records "
                "that fetch KV iteration stats "
                "(kv_cache_config.iteration_stats_interval)"),
            labelnames=iteration_labelnames)
        self.kv_cache_disk_onboards_in_flight = Gauge(
            name=self.metric_prefix + "kv_cache_disk_onboards_in_flight",
            documentation=(
                "Context requests actively onboarding KV from disk; refreshes "
                "on records that fetch KV iteration stats "
                "(kv_cache_config.iteration_stats_interval)"),
            labelnames=iteration_labelnames)
        self._disk_io_counters = (
            ("readBytes", self.kv_cache_disk_read_bytes_total),
            ("writeBytes", self.kv_cache_disk_write_bytes_total),
            ("requiredWriteBytes",
             self.kv_cache_disk_required_write_bytes_total),
            ("backgroundWriteBytes",
             self.kv_cache_disk_background_write_bytes_total),
            ("readOps", self.kv_cache_disk_read_ops_total),
            ("writeOps", self.kv_cache_disk_write_ops_total),
            ("readErrors", self.kv_cache_disk_read_errors_total),
            ("writeErrors", self.kv_cache_disk_write_errors_total),
            ("failedPages", self.kv_cache_disk_failed_pages_total),
            ("reserveEvictedPages",
             self.kv_cache_host_reserve_moved_pages_total),
            ("onboardedRequests", self.kv_cache_disk_onboarded_requests_total),
            ("onboardFailures", self.kv_cache_disk_onboard_failures_total),
        )
        self._disk_io_gauges = (
            ("pendingWriteBytes", self.kv_cache_disk_pending_write_bytes),
            ("queueDepth", self.kv_cache_disk_queue_depth),
            ("reserveDeferredPages", self.kv_cache_host_reserve_deferred_pages),
            ("retainedCopies", self.kv_cache_disk_retained_copies),
            ("onboardsInFlight", self.kv_cache_disk_onboards_in_flight),
        )
        self.kv_cache_alignment_forfeited_connector_tokens_total = Counter(
            name=self.metric_prefix +
            "kv_cache_alignment_forfeited_connector_tokens_total",
            documentation=(
                "Process-lifetime total locally reusable prompt tokens that a "
                "whole-block KV connector's alignment gave up, and that the "
                "connector then served. Reported only when a connector requires "
                "block-aligned reuse. Resets only when the serving process "
                "restarts."),
            labelnames=iteration_labelnames)
        self.kv_cache_alignment_forfeited_recomputed_tokens_total = Counter(
            name=self.metric_prefix +
            "kv_cache_alignment_forfeited_recomputed_tokens_total",
            documentation=
            ("Process-lifetime total locally reusable prompt tokens that a "
             "whole-block KV connector's alignment gave up, and that were "
             "recomputed because the connector did not serve them. Reported "
             "only when a connector requires block-aligned reuse. Resets only "
             "when the serving process restarts."),
            labelnames=iteration_labelnames)
        self.kv_cache_intra_device_copy_bytes_total = Counter(
            name=self.metric_prefix + "kv_cache_intra_device_copy_bytes_total",
            documentation=
            "Total bytes copied within GPU (intra-device block copies)",
            labelnames=iteration_labelnames)

        self.kv_cache_allocated_blocks = Counter(
            name=self.metric_prefix + "kv_cache_allocated_blocks_total",
            documentation="Positive deltas of cumulative KV block allocations",
            labelnames=iteration_labelnames)
        self.kv_cache_new_blocks = Counter(
            name=self.metric_prefix + "kv_cache_new_blocks_total",
            documentation=
            "Positive deltas of cumulative new KV block allocations",
            labelnames=iteration_labelnames)
        self._prev_allocated_blocks: dict[str, int] = {}
        self._prev_new_blocks: dict[str, int] = {}
        self.kv_cache_transfer_requests = Counter(
            name=self.metric_prefix + "kv_cache_transfer_requests_total",
            documentation="Whole-request KV-transfer outcomes on this rank",
            labelnames=[*iteration_labelnames, "outcome"])
        self._prev_transfer_outcomes: dict[tuple[str, str], int] = {}
        self.kv_cache_evictable_blocks = Gauge(
            name=self.metric_prefix + "kv_cache_evictable_blocks",
            documentation=
            "Reclaimable primary KV blocks in reported pool groups",
            labelnames=iteration_labelnames)
        self.kv_cache_peak_used_blocks = Gauge(
            name=self.metric_prefix + "kv_cache_peak_used_blocks",
            documentation=
            "Sum of reported pool-group peak-used KV blocks; an upper bound on simultaneous usage",
            labelnames=iteration_labelnames)
        self.kv_cache_host_dropped_bytes = Counter(
            name=self.metric_prefix + "kv_cache_host_dropped_bytes_total",
            documentation=
            "Host KV-cache bytes discarded from reported iteration deltas",
            labelnames=iteration_labelnames)
        self._kv_request_counters = {
            field:
            Counter(self.metric_prefix + name,
                    description,
                    labelnames=iteration_labelnames)
            for field, name, description in (
                ("iterSuspendedRequests", "kv_cache_requests_suspended_total",
                 "Requests suspended by the KV-cache manager"),
                ("iterResumedRequests", "kv_cache_requests_resumed_total",
                 "Previously suspended requests resumed by the KV-cache manager"
                 ),
            )
        }
        self._kv_token_gauges = {
            field:
            Gauge(self.metric_prefix + name,
                  description,
                  labelnames=iteration_labelnames)
            for field, name, description in (
                ("numCtxKvTokens", "context_kv_tokens",
                 "Existing KV context tokens read by scheduled prefill requests"
                 ),
                ("numGenKvTokens", "generation_kv_tokens",
                 "KV context tokens of scheduled generation requests"),
                ("numPausedKvTokens", "paused_kv_tokens",
                 "KV context tokens of paused requests"),
            )
        }
        self.histogram_kv_cache_transfer_duration = Histogram(
            name=self.metric_prefix + "kv_cache_transfer_duration_seconds",
            documentation=
            "Completed-request KV-transfer elapsed time in seconds",
            buckets=(*_PROCESSING_TIME_BUCKETS, 60.0, 120.0, 300.0, 600.0),
            labelnames=self.labels.keys())
        self.kv_cache_transfer_bytes = Counter(
            name=self.metric_prefix + "kv_cache_transfer_bytes_total",
            documentation=
            "KV bytes received by the generation rank that reports the request",
            labelnames=self.labels.keys())

        self._loop_gauges = {
            field:
            Gauge(name=self.metric_prefix + name,
                  documentation=description,
                  labelnames=[*self.labels, "global_rank"])
            for field, name, description in (
                ("numScheduledRequests", "loop_scheduled_requests",
                 "Scheduled requests at the captured loop boundary"),
                ("numActiveRequests", "loop_active_requests",
                 "Active requests at the captured loop boundary"),
                ("numUnscheduledRequests", "loop_unscheduled_requests",
                 "Unscheduled requests at the captured loop boundary"),
                ("numDummyRequests", "loop_dummy_requests",
                 "Dummy requests at the captured loop boundary"),
                ("adpDummyCtxTokens", "loop_adp_dummy_context_tokens",
                 "Context dummy tokens in the captured loop"),
                ("adpDummyGenTokens", "loop_adp_dummy_generation_tokens",
                 "Generation dummy tokens in the captured loop"),
            )
        }
        self.loop_requests_fetched = Counter(
            name=self.metric_prefix + "loop_requests_fetched_total",
            documentation=
            "Requests assigned to the producing rank, from cumulative loop snapshots",
            labelnames=[*self.labels, "global_rank"])
        self._prev_loop_fetched: dict[str, int] = {}

        # Queue & load metrics
        self.num_requests_running = Gauge(
            name=self.metric_prefix + "num_requests_running",
            documentation="Number of active requests",
            labelnames=self.labels.keys())
        self.num_requests_waiting = Gauge(
            name=self.metric_prefix + "num_requests_waiting",
            documentation="Number of queued requests",
            labelnames=self.labels.keys())
        self.counter_num_requests_completed = Counter(
            name=self.metric_prefix + "num_requests_completed_total",
            documentation="Total number of completed requests across iterations",
            labelnames=self.labels.keys())
        self.max_num_active_requests = Gauge(
            name=self.metric_prefix + "max_num_active_requests",
            documentation="Maximum number of active requests",
            labelnames=self.labels.keys())

        # Iteration latency
        self.iteration_latency_seconds = Gauge(
            name=self.metric_prefix + "iteration_latency_seconds",
            documentation="Iteration latency in seconds",
            labelnames=self.labels.keys())

        # Timing values shared across ADP rows are owned by rank 0.
        timing_labelnames = (*self.labels, "scheduler_mode")
        self.host_step_time_seconds = Gauge(
            name=self.metric_prefix + "host_step_time_seconds",
            documentation="Latest rank-0 executor loop wall time in seconds",
            labelnames=timing_labelnames)
        self.prev_device_step_time_seconds = Gauge(
            name=self.metric_prefix + "prev_device_step_time_seconds",
            documentation="Latest rank-0 lagged device step time in seconds",
            labelnames=timing_labelnames)
        self.gpu_forward_time_seconds = Gauge(
            name=self.metric_prefix + "gpu_forward_time_seconds",
            documentation=
            "Latest rank-0 batch-matched GPU forward time in seconds",
            labelnames=timing_labelnames)
        timing_buckets = [
            0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05,
            0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0
        ]
        self.histogram_host_step_duration = Histogram(
            name=self.metric_prefix + "host_step_duration_seconds",
            documentation=
            "Rank-0 executor loop wall times from exported iteration samples",
            buckets=timing_buckets,
            labelnames=timing_labelnames)
        self.histogram_gpu_forward_duration = Histogram(
            name=self.metric_prefix + "gpu_forward_duration_seconds",
            documentation=
            "Rank-0 batch-matched GPU forward times from exported iteration samples",
            buckets=timing_buckets,
            labelnames=timing_labelnames)

        # Memory usage
        self.gpu_memory_usage_bytes = Gauge(
            name=self.metric_prefix + "gpu_memory_usage_bytes",
            documentation="GPU memory usage in bytes",
            labelnames=self.labels.keys())
        self.cpu_memory_usage_bytes = Gauge(
            name=self.metric_prefix + "cpu_memory_usage_bytes",
            documentation="CPU memory usage in bytes",
            labelnames=self.labels.keys())
        self.pinned_memory_usage_bytes = Gauge(
            name=self.metric_prefix + "pinned_memory_usage_bytes",
            documentation="Pinned memory usage in bytes",
            labelnames=self.labels.keys())

        # Batch size
        self.max_batch_size_static = Gauge(
            name=self.metric_prefix + "max_batch_size_static",
            documentation="Static maximum batch size",
            labelnames=self.labels.keys())
        self.max_batch_size_runtime = Gauge(
            name=self.metric_prefix + "max_batch_size_runtime",
            documentation="Runtime maximum batch size",
            labelnames=self.labels.keys())
        self.max_num_tokens_runtime = Gauge(
            name=self.metric_prefix + "max_num_tokens_runtime",
            documentation="Runtime maximum number of tokens",
            labelnames=self.labels.keys())

        # KV cache block metrics
        self.kv_cache_max_blocks = Gauge(
            name=self.metric_prefix + "kv_cache_max_blocks",
            documentation="Maximum number of KV cache blocks",
            labelnames=iteration_labelnames)
        self.kv_cache_free_blocks = Gauge(
            name=self.metric_prefix + "kv_cache_free_blocks",
            documentation="Number of free KV cache blocks",
            labelnames=iteration_labelnames)
        self.kv_cache_used_blocks = Gauge(
            name=self.metric_prefix + "kv_cache_used_blocks",
            documentation="Number of used KV cache blocks",
            labelnames=iteration_labelnames)
        self.kv_cache_tokens_per_block = Gauge(
            name=self.metric_prefix + "kv_cache_tokens_per_block",
            documentation="Number of tokens per KV cache block",
            labelnames=iteration_labelnames)

        # Inflight batching metrics
        self.num_context_requests = Gauge(
            name=self.metric_prefix + "num_context_requests",
            documentation="Number of context (prefill) requests",
            labelnames=iteration_labelnames)
        self.num_generation_requests = Gauge(
            name=self.metric_prefix + "num_generation_requests",
            documentation="Number of generation (decode) requests",
            labelnames=iteration_labelnames)
        self.num_paused_requests = Gauge(
            name=self.metric_prefix + "num_paused_requests",
            documentation="Number of paused requests",
            labelnames=iteration_labelnames)
        self.num_scheduled_requests = Gauge(
            name=self.metric_prefix + "num_scheduled_requests",
            documentation="Number of scheduled requests",
            labelnames=iteration_labelnames)
        self.total_context_tokens = Gauge(
            name=self.metric_prefix + "total_context_tokens",
            documentation="Total number of context tokens",
            labelnames=iteration_labelnames)
        self.avg_decoded_tokens_per_iter = Gauge(
            name=self.metric_prefix + "avg_decoded_tokens_per_iter",
            documentation="Average number of decoded tokens per iteration",
            labelnames=self.labels.keys())

        # KV cache scheduling decisions and host memory (KV cache manager V2)
        self.ctx_chunks_reverted = Counter(
            name=self.metric_prefix + "ctx_chunks_reverted_total",
            documentation=
            "Context chunks whose KV growth was given back, by reason",
            labelnames=(*iteration_labelnames, "reason"))
        self.ctx_tokens_reverted = Counter(
            name=self.metric_prefix + "ctx_tokens_reverted_total",
            documentation=
            "Context tokens of the chunks whose KV growth was given back",
            labelnames=iteration_labelnames)
        self.gen_deferred_receives = Gauge(
            name=self.metric_prefix + "gen_deferred_receives",
            documentation=
            "Most disaggregated generation receives waiting at once to be posted",
            labelnames=iteration_labelnames)
        self.gen_receive_ready_wait_seconds = Counter(
            name=self.metric_prefix + "gen_receive_ready_wait_seconds_total",
            documentation=
            "Host time blocked on KV admission work before posting generation receives",
            labelnames=iteration_labelnames)
        self.gen_init_holds = Counter(
            name=self.metric_prefix + "gen_init_holds_total",
            documentation=
            "Generation-init requests left for a later pass, by reason",
            labelnames=(*iteration_labelnames, "reason"))
        self.ctx_decoder_hold_passes = Counter(
            name=self.metric_prefix + "ctx_decoder_hold_passes_total",
            documentation=
            "Scheduling passes in which decoder-tail batching held final windows",
            labelnames=iteration_labelnames)
        self.ctx_decoder_held_requests = Counter(
            name=self.metric_prefix + "ctx_decoder_held_requests_total",
            documentation=
            "Context requests whose final window decoder-tail batching held",
            labelnames=iteration_labelnames)
        self.kv_cache_host_slab_bytes = Gauge(
            name=self.metric_prefix + "kv_cache_host_slab_bytes",
            documentation="Host bytes held by live KV cache page slabs",
            labelnames=iteration_labelnames)
        self.kv_cache_page_table_conversions = Counter(
            name=self.metric_prefix + "kv_cache_page_table_conversions_total",
            documentation="Sparse-attention page-table conversions, by path",
            labelnames=(*iteration_labelnames, "path"))
        self.kv_cache_page_table_full_build_seconds = Counter(
            name=self.metric_prefix +
            "kv_cache_page_table_full_build_seconds_total",
            documentation="Host time in full sparse page-table rebuilds",
            labelnames=iteration_labelnames)

        # Speculative decoding metrics
        self.counter_spec_decode_num_draft_tokens = Counter(
            name=self.metric_prefix + "spec_decode_num_draft_tokens_total",
            documentation="Total number of draft tokens in speculative decoding",
            labelnames=self.labels.keys())
        self.counter_spec_decode_num_accepted_tokens = Counter(
            name=self.metric_prefix + "spec_decode_num_accepted_tokens_total",
            documentation=
            "Total number of accepted tokens in speculative decoding",
            labelnames=self.labels.keys())
        self.counter_spec_decode_num_drafts = Counter(
            name=self.metric_prefix + "spec_decode_num_drafts_total",
            documentation=(
                "Total request verification rounds with draft tokens. "
                "Use with spec_decode_num_accepted_tokens_total to compute "
                "mean acceptance length: 1 + accepted / rounds."),
            labelnames=self.labels.keys())
        self.spec_decode_acceptance_length = Gauge(
            name=self.metric_prefix + "spec_decode_acceptance_length",
            documentation="Acceptance length in speculative decoding",
            labelnames=self.labels.keys())
        self.spec_decode_draft_overhead = Gauge(
            name=self.metric_prefix + "spec_decode_draft_overhead",
            documentation="Draft overhead in speculative decoding",
            labelnames=self.labels.keys())

        # Shared-prefix attention counters, registered by the first record
        # that carries them (only when TLLM_FMHA_LIBS enables the library).
        self.counters_shared_prefix_attn: Optional[Dict[str, Counter]] = None
        # Per counter: dp_rank -> last cumulative value seen.
        self._prev_shared_prefix_attn: Dict[str, Dict[str, int]] = {}

        # Prompt cache hit tracking
        self.counter_tokens_cached_prompt = Counter(
            name=self.metric_prefix + "prompt_cached_tokens_total",
            documentation=(
                "Process-lifetime total prompt tokens served from KV cache. "
                "Resets only when the serving process restarts, not when the "
                "KV cache is flushed or evicted."),
            labelnames=self.labels.keys())
        self.counter_tokens_cached_prompt.labels(**self.labels)
        self.labels_with_cache_level = {
            **self.labels,
            self.labelname_dp_rank: "0",
            self.labelname_cache_level: "",
            self.labelname_cache_tier: "",
        }
        self.counter_tokens_cached_prompt_by_tier = Counter(
            name=self.metric_prefix + "prompt_cache_hit_tokens_total",
            documentation=(
                "Process-lifetime total prompt tokens served from each KV "
                "cache level. Resets only when the serving process restarts, "
                "not when the KV cache is flushed or evicted. cache_level is "
                "the index into the configured tier list and cache_tier names "
                "the memory backing it, so a deployment with a hot and a cold "
                "GPU level reports them as two series sharing the gpu name. "
                "Pages already prefetched from disk to host count as host. "
                "Tokens a KV cache connector loaded from an external store "
                "are reported as cache_tier=connector with an empty "
                "cache_level, since the store is not a configured level. "
                "They are counted when the load is accepted, before an "
                "asynchronous transfer completes."),
            labelnames=self.labels_with_cache_level.keys())
        # The configured levels are only known once stats arrive; children are created then so
        # that zero-valued levels are still visible before their first cache hit.
        self._registered_cache_levels: set[str] = set()
        self._registered_connector_cache_tier: set[str] = set()
        self.histogram_tokens_cached_prompt = Histogram(
            name=self.metric_prefix + "prompt_cached_tokens_per_request",
            documentation="Histogram of cached prompt tokens per request.",
            buckets=[0, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
            labelnames=self.labels.keys())

        # Per-position speculative decoding acceptance counters
        self.labelname_token_pos = "token_position"  # nosec: B105
        self.labels_with_token_pos = {
            **self.labels, self.labelname_token_pos: ""
        }
        self.counter_tokens_drafted_per_position = Counter(
            name=self.metric_prefix + "spec_decode_drafted_tokens_total",
            documentation=
            "Total drafted tokens per speculative decoding position.",
            labelnames=self.labels_with_token_pos.keys())
        self.counter_tokens_accepted_per_position = Counter(
            name=self.metric_prefix + "spec_decode_accepted_tokens_total",
            documentation=
            "Total accepted tokens per speculative decoding position.",
            labelnames=self.labels_with_token_pos.keys())

        # Per-request perplexity histograms
        self.histogram_prefill_perplexity = Histogram(
            name=self.metric_prefix + "prefill_perplexity",
            documentation="Histogram of prefill perplexity per request.",
            buckets=[1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0, 1000.0],
            labelnames=self.labels.keys())
        self.histogram_generation_perplexity = Histogram(
            name=self.metric_prefix + "generation_perplexity",
            documentation="Histogram of generation perplexity per request.",
            buckets=[1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0, 1000.0],
            labelnames=self.labels.keys())

        # Prefill batch occupancy / context token distribution
        self.gauge_prefill_batch_occupancy = Gauge(
            name=self.metric_prefix + "prefill_batch_occupancy",
            documentation=
            "Fraction of max active slots occupied by context requests.",
            labelnames=iteration_labelnames)
        self.histogram_prefill_batch_tokens = Histogram(
            name=self.metric_prefix + "prefill_batch_tokens",
            documentation="Histogram of total context tokens per iteration.",
            buckets=[64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768],
            labelnames=iteration_labelnames)

        self.histogram_input_processing = Histogram(
            name=self.metric_prefix + "input_processing_seconds",
            documentation=(
                "Server input processing wall time per stage. Media loading "
                "and chat template stages can overlap and include async waits; "
                "processor time excludes its thread-pool queue wait. Includes "
                "failed attempts. Stages must not be added to obtain TTFT."),
            buckets=_PROCESSING_TIME_BUCKETS,
            labelnames=[*self.labels, "stage"])
        self.histogram_input_processing_queue = Histogram(
            name=self.metric_prefix + "input_processing_queue_seconds",
            documentation="Time waiting for a server input-processor thread.",
            buckets=_PROCESSING_TIME_BUCKETS,
            labelnames=self.labels.keys())
        self.histogram_media_processing = Histogram(
            name=self.metric_prefix + "media_processing_seconds",
            documentation=
            ("Per-media-item download, decode execution and decode "
             "worker queue times. Local file decode includes file IO; "
             "data-URI decode includes base64 conversion. Includes failed attempts."
             ),
            buckets=_PROCESSING_TIME_BUCKETS,
            labelnames=[*self.labels, "stage", "modality"])
        self.histogram_multimodal_encoder_gpu_time = Histogram(
            name=self.metric_prefix + "multimodal_encoder_gpu_time_seconds",
            documentation=
            ("Rank-0 GPU elapsed time per completed multimodal encoder "
             "call through MultimodalModelMixin. Excludes pre-encoder H2D, cache-only "
             "lookups and warmup. Batched work is not per-request latency."),
            buckets=_PROCESSING_TIME_BUCKETS,
            labelnames=self.labels.keys())
        # Rank 0's multimodal encoder cache, by the
        # multimodalEncoderStats.cache field that feeds each metric.
        encoder_cache_prefix = self.metric_prefix + "multimodal_encoder_cache_"
        self._multimodal_encoder_cache_counters = {
            field:
            Counter(name=encoder_cache_prefix + name,
                    documentation=description,
                    labelnames=self.labels.keys())
            for field, name, description in (
                ("hits", "hits_total",
                 "Rank-0 multimodal encoder cache lookups, one per media "
                 "item, that found a stored encoder output."),
                ("misses", "misses_total",
                 "Rank-0 multimodal encoder cache lookups, one per media "
                 "item, that found no stored encoder output."),
                ("evictions", "evictions_total",
                 "Encoder outputs the rank-0 multimodal encoder cache "
                 "removed to make room."),
            )
        }
        self._multimodal_encoder_cache_gauges = {
            field:
            Gauge(name=encoder_cache_prefix + name,
                  documentation=description,
                  labelnames=self.labels.keys())
            for field, name, description in (
                ("currentBytes", "bytes",
                 "Bytes of encoder outputs in the rank-0 multimodal "
                 "encoder cache."),
                ("itemCount", "items",
                 "Entries in the rank-0 multimodal encoder cache, "
                 "including outputs being encoded."),
                ("maxBytes", "max_bytes",
                 "Capacity of the rank-0 multimodal encoder cache in bytes."),
            )
        }
        self._prev_multimodal_encoder_cache_totals: dict[str, int] = {}

        # HTTP error counter
        self.labelname_http_code = "http_code"
        self.labels_with_http_code = {
            **self.labels, self.labelname_http_code: ""
        }
        self.counter_request_error = Counter(
            name=self.metric_prefix + "request_error_total",
            documentation="Total request errors, labeled by HTTP status code.",
            labelnames=self.labels_with_http_code.keys())

    def _expose_loop_metrics(self, values: dict) -> None:
        """Expose actual producing-rank loop observations, separately from batch stats."""
        global_rank = values.get("globalRank")
        if global_rank is None:
            return
        if isinstance(global_rank, (list, dict)):
            global_rank = _freeze(global_rank)
        labels = {"global_rank": str(global_rank)}
        for field, gauge in self._loop_gauges.items():
            value = values.get(field)
            if value is not None:
                self._log_gauge(gauge, value, labels=labels)
        fetched = values.get("numFetchedRequestsTotal")
        if isinstance(fetched, int) and fetched >= 0:
            delta = self._snapshot_delta(self._prev_loop_fetched,
                                         labels["global_rank"],
                                         fetched,
                                         reset_to_zero=True)
            self._log_counter(self.loop_requests_fetched, labels, delta)

    def log_config_from_args(self, args: "BaseLlmArgs", model: str) -> None:
        """Extract configuration from generator args and log as Prometheus info gauges."""
        from tensorrt_llm.logger import logger

        # Model config
        model_config = {
            "model": str(args.model),
            "served_model_name": model,
            "dtype": str(args.dtype),
        }
        quant_config = getattr(args, "quant_config", None)
        if quant_config is not None:
            quant_algo = getattr(quant_config, "quant_algo", None)
            model_config["quantization"] = str(
                quant_algo) if quant_algo else "none"
        else:
            model_config["quantization"] = "none"
        max_seq_len = getattr(args, "max_seq_len", None)
        if max_seq_len is not None:
            model_config["max_model_len"] = str(max_seq_len)
        try:
            import torch
            if torch.cuda.is_available():
                model_config["gpu_type"] = torch.cuda.get_device_name(0)
        except (ImportError, RuntimeError) as e:
            logger.debug("Could not detect GPU type for config metrics: %s", e)

        # Parallel config — prefer parallel_config from generator args
        # for accurate values including cp_size and world_size.
        par_cfg = getattr(args, "parallel_config", None)
        if par_cfg is not None:
            tp_size = getattr(par_cfg, "tp_size", 1) or 1
            pp_size = getattr(par_cfg, "pp_size", 1) or 1
            cp_size = getattr(par_cfg, "cp_size", 1) or 1
            world_size = getattr(par_cfg, "world_size",
                                 tp_size * pp_size * cp_size)
        else:
            tp_size = getattr(args, "tensor_parallel_size", 1) or 1
            pp_size = getattr(args, "pipeline_parallel_size", 1) or 1
            cp_size = 1
            world_size = tp_size * pp_size * cp_size
        parallel_config = {
            "tensor_parallel_size": str(tp_size),
            "pipeline_parallel_size": str(pp_size),
            "context_parallel_size": str(cp_size),
            "gpu_count": str(world_size),
        }
        ep_size = getattr(par_cfg, "moe_ep_size", None) if par_cfg else \
            getattr(args, "moe_expert_parallel_size", None)
        if ep_size is not None and ep_size > 0:
            parallel_config["expert_parallel_size"] = str(ep_size)

        speculative_config = speculative_config_info(args)

        # KV cache config
        kv_cache_config_obj = getattr(args, "kv_cache_config", None)
        kv_cache_config = None
        if kv_cache_config_obj is not None:
            kv_cache_config = {}
            for field in ("page_size", "enable_block_reuse",
                          "enable_partial_reuse", "free_gpu_memory_fraction"):
                val = getattr(kv_cache_config_obj, field, None)
                if val is not None:
                    kv_cache_config[field] = str(val)
            kv_dtype = getattr(kv_cache_config_obj, "dtype", None)
            if kv_dtype is not None:
                kv_cache_config["cache_dtype"] = str(kv_dtype)

        self.log_config_info(
            model_config=model_config,
            parallel_config=parallel_config,
            speculative_config=speculative_config,
            kv_cache_config=kv_cache_config if kv_cache_config else None,
        )

    def log_config_info(
            self,
            model_config: Optional[Dict[str, str]] = None,
            parallel_config: Optional[Dict[str, str]] = None,
            speculative_config: Optional[Dict[str, str]] = None,
            kv_cache_config: Optional[Dict[str, str]] = None) -> None:
        """Log static configuration as Prometheus info-style gauges (set to 1 with config labels).

        Should be called once at startup. Each config dict's keys become Prometheus labels.
        Follows the same pattern as vLLM/SGLang config info metrics.

        Args:
            model_config: Model configuration labels (model, dtype, quantization, gpu_type, etc.)
            parallel_config: Parallelism configuration labels (tp_size, pp_size, etc.)
            speculative_config: Speculative decoding configuration labels (method, draft_model, etc.)
            kv_cache_config: KV cache configuration labels (page_size, enable_block_reuse, etc.)
        """
        from prometheus_client import Gauge
        Gauge = partial(Gauge,
                        registry=self._registry,
                        multiprocess_mode=self._gauge_multiprocess_mode)

        if model_config:
            info_labels = {**self.labels, **model_config}
            gauge = Gauge(name=self.metric_prefix + "model_config_info",
                          documentation="Model configuration info",
                          labelnames=info_labels.keys())
            gauge.labels(**info_labels).set(1)

        if parallel_config:
            info_labels = {**self.labels, **parallel_config}
            gauge = Gauge(name=self.metric_prefix + "parallel_config_info",
                          documentation="Parallelism configuration info",
                          labelnames=info_labels.keys())
            gauge.labels(**info_labels).set(1)

        if speculative_config:
            info_labels = {**self.labels, **speculative_config}
            gauge = Gauge(
                name=self.metric_prefix + "speculative_config_info",
                documentation="Speculative decoding configuration info",
                labelnames=info_labels.keys())
            gauge.labels(**info_labels).set(1)

        if kv_cache_config:
            info_labels = {**self.labels, **kv_cache_config}
            gauge = Gauge(name=self.metric_prefix + "kv_cache_config_info",
                          documentation="KV cache configuration info",
                          labelnames=info_labels.keys())
            gauge.labels(**info_labels).set(1)

    @staticmethod
    def _snapshot_delta(previous: dict,
                        key,
                        value: int,
                        *,
                        reset_to_zero: bool = False) -> int:
        before = previous.get(key, 0)
        previous[key] = value
        if value >= before:
            return value - before
        return value if reset_to_zero else 0

    def _log_storage_stats(self, iteration_stats: dict, rank: str) -> None:
        """Export measured level/pool snapshots and deltas of cumulative movement counts."""
        tiers = iteration_stats.get("kvCacheLevelTiers", [])
        for snapshot in iteration_stats.get("kvCacheStorageStats", []):
            level = snapshot.get("cacheLevel")
            pool_group = snapshot.get("poolGroupId")
            counts = [
                snapshot.get(key) for key in ("totalNumBlocks", "freeNumBlocks",
                                              "evictableNumBlocks")
            ]
            sizes = snapshot.get("slotSize", [])
            if (not all(
                    isinstance(value, int) and not isinstance(value, bool)
                    and value >= 0 for value in [level, pool_group, *counts])
                    or not sizes or not all(
                        isinstance(value, int) and not isinstance(value, bool)
                        and value > 0 for value in sizes)):
                continue
            total, free, evictable = counts
            if free + evictable > total:
                continue
            slot_bytes = sum(sizes)
            labels = {
                self.labelname_dp_rank:
                rank,
                **self._cache_level_labels(level, tiers),
                "pool_group":
                str(pool_group),
            }
            for state, value in (("free", free), ("evictable", evictable),
                                 ("unavailable", total - free - evictable)):
                state_labels = {**labels, "state": state}
                self._log_gauge(self.kv_cache_tier_blocks,
                                value,
                                labels=state_labels)
                self._log_gauge(self.kv_cache_tier_bytes,
                                value * slot_bytes,
                                labels=state_labels)
            for field, operation in (
                ("restoredBlocks", "restore"),
                ("evictedBlocks", "evict"),
                ("capacityDroppedBlocks", "drop_capacity"),
                ("priorityDroppedBlocks", "drop_priority"),
            ):
                value = snapshot.get(field)
                if not isinstance(value, int) or isinstance(value,
                                                            bool) or value < 0:
                    continue
                key = (rank, level, pool_group, operation)
                first = key not in self._prev_tier_movement
                delta = self._snapshot_delta(self._prev_tier_movement, key,
                                             value)
                if not delta and not first:
                    continue
                movement_labels = {**labels, "operation": operation}
                self._log_counter(self.kv_cache_tier_moved_blocks,
                                  movement_labels, delta)
                self._log_counter(self.kv_cache_tier_moved_bytes,
                                  movement_labels, delta * slot_bytes)

    def _metric_child(self,
                      metric: _Metric,
                      labels: dict[str, str] | None = None) -> _Metric:
        labels = self.labels | labels if labels else self.labels
        # Prometheus stores children by string value in label declaration
        # order. Use its cache so that remove() and clear() also apply here.
        try:
            names = self._child_labelnames.get(metric)
        except TypeError:  # Unhashable metric.
            return metric.labels(**labels)
        if names is None:
            # Use public lookups if the client lacks either private field.
            names = getattr(metric, "_labelnames",
                            ()) if hasattr(metric, "_metrics") else ()
            self._child_labelnames[metric] = names
        if labels and tuple(labels) == names:
            values = tuple(map(str, labels.values()))
            child = metric._metrics.get(values)
            if child is not None:
                return child
            return metric.labels(*values)
        return metric.labels(**labels)

    def _log_counter(self, counter, labels: Dict[str, str],
                     data: Union[int, float]) -> None:
        # Convenience function for logging to counter.
        self._metric_child(counter, labels).inc(data)

    def _log_histogram(self,
                       histogram,
                       data: Union[int, float],
                       labels: dict[str, str] | None = None) -> None:
        # Convenience function for logging to histogram.
        self._metric_child(histogram, labels).observe(data)

    def _cache_level_labels(self, level: int,
                            level_tiers: Optional[List[str]]) -> Dict[str, str]:
        tier = level_tiers[level] if level_tiers and level < len(
            level_tiers) else ""
        if isinstance(tier, (list, dict)):
            tier = str(_freeze(tier))
        return {
            self.labelname_cache_level: str(level),
            self.labelname_cache_tier: tier,
        }

    def _log_cached_tokens_by_level(self, counts: Optional[List[int]],
                                    level_tiers: Optional[List[str]],
                                    rank: str) -> None:
        """Log cached prompt tokens for each configured cache level.

        The level count comes from the engine's tier list, so the series are created on the
        first stats report rather than at construction time.
        """
        if not counts:
            return
        rank_labels = {self.labelname_dp_rank: rank}
        if rank not in self._registered_cache_levels:
            for level in range(len(counts)):
                self._metric_child(self.counter_tokens_cached_prompt_by_tier, {
                    **rank_labels,
                    **self._cache_level_labels(level, level_tiers)
                })
            self._registered_cache_levels.add(rank)
        for level, count in enumerate(counts):
            if count > 0:
                self._log_counter(self.counter_tokens_cached_prompt_by_tier, {
                    **rank_labels,
                    **self._cache_level_labels(level, level_tiers)
                }, count)

    def _log_connector_cached_tokens(self, count: Optional[int],
                                     rank: str) -> None:
        """Log cached prompt tokens a KV cache connector loaded from an external store.

        Reported only when a connector can serve tokens, so the series appears only then.
        """
        if count is None:
            return
        labels = {
            self.labelname_dp_rank: rank,
            self.labelname_cache_level: "",
            self.labelname_cache_tier: "connector",
        }
        if rank not in self._registered_connector_cache_tier:
            self._metric_child(self.counter_tokens_cached_prompt_by_tier,
                               labels)
            self._registered_connector_cache_tier.add(rank)
        if count > 0:
            self._log_counter(self.counter_tokens_cached_prompt_by_tier, labels,
                              count)

    def _log_gauge(self,
                   gauge,
                   data: Union[int, float],
                   labels: dict[str, str] | None = None) -> None:
        # Convenience function for logging to gauge.
        self._metric_child(gauge, labels).set(data)

    def _shared_prefix_attn_counters(self) -> Dict[str, "Counter"]:
        """The shared-prefix attention counters, registered on first use.

        Each counts generation requests per decode step: a request decoding for
        100 steps adds 100.
        """
        if self.counters_shared_prefix_attn is None:
            labelnames = (*self.labels, self.labelname_dp_rank)
            self.counters_shared_prefix_attn = {
                key:
                self._counter_cls(name=self.metric_prefix + name,
                                  documentation=documentation,
                                  labelnames=labelnames)
                for key, name, documentation in (
                    ("requestSteps", "shared_prefix_attn_request_steps_total",
                     "Generation requests decoded, summed over decode steps"),
                    ("shareableRequestSteps",
                     "shared_prefix_attn_shareable_request_steps_total",
                     "Generation requests that share prompt KV pages with "
                     "another request of the step, summed over decode steps"),
                    ("sharedRequestSteps",
                     "shared_prefix_attn_shared_request_steps_total",
                     "Generation requests attended through shared-prefix "
                     "attention, summed over decode steps"),
                )
            }
            self._prev_shared_prefix_attn = {
                key: {}
                for key in self.counters_shared_prefix_attn
            }
        return self.counters_shared_prefix_attn

    def _log_cumulative_kv_counter(self,
                                   counter: "Counter",
                                   value: int,
                                   previous: dict[str, int],
                                   rank: str,
                                   *,
                                   field_name: str,
                                   source: str = "KV cache") -> None:
        """Accumulate positive deltas from one rank's ordered snapshots.

        A decrease emits a warning and updates the baseline without incrementing
        the counter. This does not make stale or reordered snapshots safe.

        Args:
            counter: Prometheus counter receiving positive increments.
            value: Current cumulative value from this rank's cache manager.
            previous: Per-rank baselines, updated after processing the snapshot.
            rank: Normalized data-parallel rank label.
            field_name: Source KV statistics field named in decrease warnings.
            source: What the counts describe, named in decrease warnings.
        """
        previous_value = previous.get(rank, 0)
        delta = value - previous_value
        if delta < 0:
            logger.warning(
                f"Cumulative {source} {field_name} decreased for dp_rank={rank} "
                f"from {previous_value} to {value}; "
                "skipping increment and updating baseline.")
        elif delta > 0:
            self._log_counter(counter, {self.labelname_dp_rank: rank}, delta)
        previous[rank] = value

    def emit(self, record: PerfMetricsRecord) -> None:
        """Expose collected observations through the legacy statistics adapters."""
        if record.kind == "request":
            self._expose_request_metrics(record.per_req)
        elif record.kind == "loop":
            self._expose_rank_snapshot(record)
            self._expose_iteration_stats(
                {"executorLoop": {
                    "kind": "loop",
                    "per_iter": record.per_iter
                }})
        elif record.kind == "rank":
            self._expose_rank_snapshot(record)
        else:
            self._expose_iteration_stats(record.iteration_view())

    def _expose_rank_snapshot(self, record: PerfMetricsRecord) -> None:
        """A cached rank snapshot may accompany several loop records; observe it once."""
        if not record.per_rank:
            return
        identity = str(
            record.per_rank.get("globalRank", record.per_rank.get("rank", 0)))
        if self._last_rank_snapshots.get(identity) is record.per_rank:
            return
        self._last_rank_snapshots[identity] = record.per_rank
        self._expose_iteration_stats(record.per_rank)

    def log_request_metrics_dict(self, metrics_dict: dict) -> None:
        """Compatibility adapter for legacy candidate dictionaries."""
        self.emit(PerfMetricsCollector.collect_request(metrics_dict))

    def log_iteration_stats(self, iteration_stats: dict) -> None:
        """Compatibility adapter for legacy iteration dictionaries."""
        # Synchronous exposure reads the engine row before the caller can
        # reuse it. Keep record validation for non-JSON values.
        if _has_json_values(iteration_stats.values()):
            self._expose_iteration_stats(iteration_stats)
        else:
            self.emit(PerfMetricsCollector.collect_iteration(iteration_stats))

    def _expose_request_metrics(self, metrics_dict: dict) -> None:
        """Log per-request metrics from TRTLLM engine responses.

        This method updates Prometheus metrics including:
        - counter_request_success
        - histogram_e2e_time_request
        - histogram_time_to_first_token
        - histogram_time_per_output_token
        - histogram_queue_time_request
        - histogram_prefill_time_request
        - histogram_decode_time_request
        - histogram_inference_time_request
        - counter_prompt_tokens
        - counter_generation_tokens
        - counter_tokens_cached_prompt

        Args:
            metrics_dict: A dictionary containing request metrics with the following expected keys:
                - `MetricsCollector.labelname_finish_reason` (str): Finish reason string indicating
                  request completion status.
                - `MetricNames.E2E` (float): End-to-end request latency in seconds.
                - `MetricNames.TTFT` (float): Time to first token in seconds.
                - `MetricNames.TPOT` (float): Time per output token in seconds.
                - `MetricNames.REQUEST_QUEUE_TIME` (float): Request queue time in seconds.
                - `MetricNames.PREFILL_TIME` (float): Prefill phase duration in seconds.
                - `MetricNames.DECODE_TIME` (float): Decode phase duration in seconds.
                - `MetricNames.INFERENCE_TIME` (float): Total inference duration in seconds.
                - `MetricNames.PROMPT_TOKENS` (int): Number of input tokens.
                - `MetricNames.GENERATION_TOKENS` (int): Number of output tokens.
                - `MetricNames.PROMPT_CACHE_CACHED_TOKENS` (int): Number of prompt tokens served
                  from KV cache.

        Returns:
            None: Metrics are logged to Prometheus; nothing is returned.

        Note:
            - Needs to include `return_perf_metrics: true` in LLM args to populate the metrics_dict field
            from the engine responses.
            - Metrics are only recorded when MetricsCollector.labelname_finish_reason is present
            in the metrics_dict, indicating the request has finished.

        """
        if finish_reason := metrics_dict.get(
                MetricsCollector.labelname_finish_reason):
            # If the request finishes, log per-request metrics
            self._log_counter(
                self.counter_request_success,
                {MetricsCollector.labelname_finish_reason: finish_reason}, 1)
            if e2e := metrics_dict.get(MetricNames.E2E, 0):
                self._log_histogram(self.histogram_e2e_time_request, e2e)
            if ttft := metrics_dict.get(MetricNames.TTFT, 0):
                self._log_histogram(self.histogram_time_to_first_token, ttft)
            if tpot := metrics_dict.get(MetricNames.TPOT, 0):
                self._log_histogram(self.histogram_time_per_output_token, tpot)
            if (request_queue_time := metrics_dict.get(
                    MetricNames.REQUEST_QUEUE_TIME)) is not None:
                self._log_histogram(self.histogram_queue_time_request,
                                    request_queue_time)
            if prefill_time := metrics_dict.get(MetricNames.PREFILL_TIME, 0):
                self._log_histogram(self.histogram_prefill_time_request,
                                    prefill_time)
            if decode_time := metrics_dict.get(MetricNames.DECODE_TIME, 0):
                self._log_histogram(self.histogram_decode_time_request,
                                    decode_time)
            if inference_time := metrics_dict.get(MetricNames.INFERENCE_TIME,
                                                  0):
                self._log_histogram(self.histogram_inference_time_request,
                                    inference_time)
            if prompt_tokens := metrics_dict.get(MetricNames.PROMPT_TOKENS, 0):
                self._log_counter(self.counter_prompt_tokens, {}, prompt_tokens)
            if generation_tokens := metrics_dict.get(
                    MetricNames.GENERATION_TOKENS, 0):
                self._log_counter(self.counter_generation_tokens, {},
                                  generation_tokens)
            if MetricNames.PROMPT_CACHE_CACHED_TOKENS in metrics_dict:
                cached_tokens = metrics_dict[
                    MetricNames.PROMPT_CACHE_CACHED_TOKENS]
                if cached_tokens > 0:
                    self._log_counter(self.counter_tokens_cached_prompt,
                                      self.labels, cached_tokens)
                self._log_histogram(self.histogram_tokens_cached_prompt,
                                    cached_tokens)

            transfer_time = metrics_dict.get(MetricNames.KV_CACHE_TRANSFER_TIME)
            if transfer_time is not None and math.isfinite(
                    transfer_time) and transfer_time > 0:
                self._log_histogram(self.histogram_kv_cache_transfer_duration,
                                    transfer_time)
            transfer_bytes = metrics_dict.get(
                MetricNames.KV_CACHE_TRANSFER_BYTES)
            if transfer_bytes is not None and math.isfinite(
                    transfer_bytes) and transfer_bytes > 0:
                self._log_counter(self.kv_cache_transfer_bytes, {},
                                  transfer_bytes)

            per_pos_drafted = metrics_dict.get(
                MetricNames.SPEC_DEC_DRAFTED_PER_POS)
            per_pos_accepted = metrics_dict.get(
                MetricNames.SPEC_DEC_ACCEPTED_PER_POS)
            if per_pos_drafted is not None and per_pos_accepted is not None:
                last_nonzero = -1
                for i in range(len(per_pos_drafted) - 1, -1, -1):
                    if per_pos_drafted[i] > 0:
                        last_nonzero = i
                        break
                for pos in range(
                        min(last_nonzero + 1, MAX_SPEC_DECODE_POSITION_LABELS)):
                    labels_with_pos = {
                        **self.labels, self.labelname_token_pos: pos
                    }
                    if per_pos_drafted[pos] > 0:
                        self.counter_tokens_drafted_per_position.labels(
                            **labels_with_pos).inc(per_pos_drafted[pos])
                    if per_pos_accepted[pos] > 0:
                        self.counter_tokens_accepted_per_position.labels(
                            **labels_with_pos).inc(per_pos_accepted[pos])

            prefill_ppl = metrics_dict.get(MetricNames.PREFILL_PERPLEXITY)
            if prefill_ppl is not None and math.isfinite(prefill_ppl):
                self._log_histogram(self.histogram_prefill_perplexity,
                                    prefill_ppl)
            gen_ppl = metrics_dict.get(MetricNames.GENERATION_PERPLEXITY)
            if gen_ppl is not None and math.isfinite(gen_ppl):
                self._log_histogram(self.histogram_generation_perplexity,
                                    gen_ppl)

            self.last_log_time = time.time()

    def log_input_processing(
        self,
        stage: str,
        duration_seconds: float,
        modality: str | None = None,
    ) -> None:
        """Observe the same input-stage sample stored in the request record."""
        if modality is not None:
            self.histogram_media_processing.labels(**self.labels,
                                                   stage=stage,
                                                   modality=modality).observe(
                                                       duration_seconds)
        elif stage == "processor_queue":
            self._log_histogram(self.histogram_input_processing_queue,
                                duration_seconds)
        else:
            self.histogram_input_processing.labels(
                **self.labels, stage=stage).observe(duration_seconds)

    def _expose_iteration_stats(self, iteration_stats: dict) -> None:
        """Log iteration-level statistics from TRTLLM engine.

        Updates Prometheus gauges/counters for queue load, memory usage, batch sizes,
        KV cache blocks, inflight batching, and speculative decoding stats.

        Args:
            iteration_stats: A JSON dict returned from `BaseLLM.get_stats()` containing iteration-level statistics.
                Top-level fields: numActiveRequests, numQueuedRequests, numCompletedRequests,
                maxNumActiveRequests, iterLatencyMS, gpuMemUsage, cpuMemUsage, pinnedMemUsage,
                maxBatchSizeStatic, maxBatchSizeRuntime, maxNumTokensRuntime.
                Optional loop timings: hostStepTimeMS, prevDeviceStepTimeMS,
                gpuForwardTimeMS, with schedulerMode describing the scheduler.
                Nested dicts: kvCacheStats, inflightBatchingStats, specDecodingStats,
                sharedPrefixAttnStats.

        Note:
            - Needs `enable_iter_perf_stats: true` in LLM args to collect iteration-level stats.
            - inflightBatchingStats and specDecodingStats are only present when applicable.
            - KV and local scheduling metrics use the dp_rank label, resolved from
              attentionDpRank, then rank, then 0 for unranked rows. Other iteration
              metrics are rank-0-owned measurements, not global aggregates.
            - Timing histograms observe exported rank-0 records only. With
              iter_perf_stats_interval > 1, they describe sampled iterations.
              prevDeviceStepTimeMS lags hostStepTimeMS and must not be
              subtracted from it to estimate CPU overhead.
            - Rows must arrive once, in producer order within each rank. A decrease
              in a rank's cumulative KV count emits a warning and updates its baseline
              without incrementing the counter. Stale or reordered rows are unsupported.
        """
        # PyExecutor's TLLM_METRICS_ALL_RANKS path is gated on attention DP,
        # so its TP `rank` also identifies the attention-DP rank.
        rank = str(
            int(
                iteration_stats.get("attentionDpRank",
                                    iteration_stats.get("rank", 0))))

        if rank == "0":
            self._log_rank0_iteration_stats(iteration_stats)

        self._log_rank_iteration_stats(iteration_stats, rank)
        loop = iteration_stats.get("executorLoop")
        if loop is not None:
            self._expose_loop_metrics(loop.get("per_iter", {}))

    def _log_rank0_iteration_stats(self, iteration_stats: dict) -> None:
        """Log fields owned by rank 0 using the existing model labels.

        Args:
            iteration_stats: Serialized iteration measurements from rank 0.
        """
        encoder_stats = iteration_stats.get("multimodalEncoderStats") or {}
        for elapsed_ms in encoder_stats.get("gpuTimesMS", ()):
            self._log_histogram(self.histogram_multimodal_encoder_gpu_time,
                                elapsed_ms / 1000.0)
        if encoder_cache := encoder_stats.get("cache"):
            self._log_multimodal_encoder_cache(encoder_cache)

        # Top-level queue & load metrics
        if "numActiveRequests" in iteration_stats:
            self._log_gauge(self.num_requests_running,
                            iteration_stats["numActiveRequests"])
        if "numQueuedRequests" in iteration_stats:
            self._log_gauge(self.num_requests_waiting,
                            iteration_stats["numQueuedRequests"])
        if "numCompletedRequests" in iteration_stats:
            completed = iteration_stats["numCompletedRequests"]
            if completed > 0:
                self._log_counter(self.counter_num_requests_completed, {},
                                  completed)
        if "maxNumActiveRequests" in iteration_stats:
            self._log_gauge(self.max_num_active_requests,
                            iteration_stats["maxNumActiveRequests"])

        # Iteration latency (convert ms to seconds)
        if "iterLatencyMS" in iteration_stats:
            self._log_gauge(self.iteration_latency_seconds,
                            iteration_stats["iterLatencyMS"] / 1000.0)

        self._log_iteration_timing(iteration_stats)

        # Memory usage
        if "gpuMemUsage" in iteration_stats:
            self._log_gauge(self.gpu_memory_usage_bytes,
                            iteration_stats["gpuMemUsage"])
        if "cpuMemUsage" in iteration_stats:
            self._log_gauge(self.cpu_memory_usage_bytes,
                            iteration_stats["cpuMemUsage"])
        if "pinnedMemUsage" in iteration_stats:
            self._log_gauge(self.pinned_memory_usage_bytes,
                            iteration_stats["pinnedMemUsage"])

        # Batch size
        if "maxBatchSizeStatic" in iteration_stats:
            self._log_gauge(self.max_batch_size_static,
                            iteration_stats["maxBatchSizeStatic"])
        if "maxBatchSizeRuntime" in iteration_stats:
            self._log_gauge(self.max_batch_size_runtime,
                            iteration_stats["maxBatchSizeRuntime"])
        if "maxNumTokensRuntime" in iteration_stats:
            self._log_gauge(self.max_num_tokens_runtime,
                            iteration_stats["maxNumTokensRuntime"])

        if ifb_stats := iteration_stats.get("inflightBatchingStats"):
            if "avgNumDecodedTokensPerIter" in ifb_stats:
                self._log_gauge(self.avg_decoded_tokens_per_iter,
                                ifb_stats["avgNumDecodedTokensPerIter"])

        # Export speculative decoding counters from the rank-0 report.
        spec_stats = iteration_stats.get("specDecodingStats")
        if spec_stats is not None:
            # Expose zero counters even when the report contains only rejected drafts.
            self._metric_child(self.counter_spec_decode_num_draft_tokens)
            self._metric_child(self.counter_spec_decode_num_accepted_tokens)
            self._metric_child(self.counter_spec_decode_num_drafts)
            rounds = spec_stats.get("numRequestsWithDraftTokens", 0)
            if rounds > 0:
                self._log_counter(self.counter_spec_decode_num_drafts, {},
                                  rounds)
            if "numDraftTokens" in spec_stats:
                draft_tokens = spec_stats["numDraftTokens"]
                if draft_tokens > 0:
                    self._log_counter(self.counter_spec_decode_num_draft_tokens,
                                      {}, draft_tokens)
            if "numAcceptedTokens" in spec_stats:
                accepted_tokens = spec_stats["numAcceptedTokens"]
                if accepted_tokens > 0:
                    self._log_counter(
                        self.counter_spec_decode_num_accepted_tokens, {},
                        accepted_tokens)
            if "acceptanceLength" in spec_stats:
                self._log_gauge(self.spec_decode_acceptance_length,
                                spec_stats["acceptanceLength"])
            if "draftOverhead" in spec_stats:
                self._log_gauge(self.spec_decode_draft_overhead,
                                spec_stats["draftOverhead"])

    def _log_multimodal_encoder_cache(self, cache: dict) -> None:
        """Export one snapshot of rank 0's multimodal encoder cache.

        The counts are totals since the cache was created. Each counter
        advances by the change since the previous snapshot, so a skipped row
        loses nothing and a repeated one adds nothing. A cache never lowers
        its totals, so a total that went down means a new cache reports: all
        three counters then count it from zero.

        Args:
            cache: The ``multimodalEncoderStats.cache`` field of a rank-0 row.
        """
        totals = {
            field: value
            for field in self._multimodal_encoder_cache_counters
            if isinstance(value := cache.get(field), int) and value >= 0
        }
        previous = self._prev_multimodal_encoder_cache_totals
        if any(value < previous.get(field, 0)
               for field, value in totals.items()):
            previous.clear()
        for field, value in totals.items():
            self._log_counter(self._multimodal_encoder_cache_counters[field],
                              {}, self._snapshot_delta(previous, field, value))
        for field, gauge in self._multimodal_encoder_cache_gauges.items():
            value = cache.get(field)
            if isinstance(value, int) and value >= 0:
                self._log_gauge(gauge, value)

    def _log_iteration_timing(self, iteration_stats: dict) -> None:
        """Export rank-0 timing samples without treating lagged GPU time as CPU overhead."""
        if iteration_stats.get("isQueueSnapshot"):
            return
        mode = iteration_stats.get("schedulerMode")
        if mode not in ("overlap", "non_overlap"):
            mode = "unknown"
        labels = {"scheduler_mode": mode}
        for field, gauge, histogram in (
            ("hostStepTimeMS", self.host_step_time_seconds,
             self.histogram_host_step_duration),
            ("prevDeviceStepTimeMS", self.prev_device_step_time_seconds, None),
            ("gpuForwardTimeMS", self.gpu_forward_time_seconds,
             self.histogram_gpu_forward_duration),
        ):
            value_ms = iteration_stats.get(field)
            if value_ms is None or not math.isfinite(value_ms) or value_ms < 0:
                continue
            value_seconds = value_ms / 1000.0
            self._log_gauge(gauge, value_seconds, labels=labels)
            if histogram is not None:
                self._log_histogram(histogram, value_seconds, labels=labels)

    def _log_scheduling_decisions(self, ifb_stats: dict,
                                  rank_labels: Dict[str, str]) -> None:
        """Log one rank's KV scheduling decision counters from its inflightBatchingStats."""
        for key, reason in (("numSkippedForwardCtxChunks", "skipped_forward"),
                            ("numDroppedCtxChunks", "dropped")):
            if ifb_stats.get(key, 0) > 0:
                self._log_counter(self.ctx_chunks_reverted, {
                    **rank_labels, "reason": reason
                }, ifb_stats[key])
        for key, reason in (("numGenInitCapHolds", "admission_cap"),
                            ("numGenInitTransferBudgetHolds",
                             "transfer_budget")):
            if ifb_stats.get(key, 0) > 0:
                self._log_counter(self.gen_init_holds, {
                    **rank_labels, "reason": reason
                }, ifb_stats[key])
        for key, counter in (("numRevertedCtxTokens", self.ctx_tokens_reverted),
                             ("numCtxDecoderHoldPasses",
                              self.ctx_decoder_hold_passes),
                             ("numCtxDecoderHeldRequests",
                              self.ctx_decoder_held_requests)):
            if ifb_stats.get(key, 0) > 0:
                self._log_counter(counter, rank_labels, ifb_stats[key])
        if ifb_stats.get("genReceiveReadyWaitMs", 0) > 0:
            self._log_counter(self.gen_receive_ready_wait_seconds, rank_labels,
                              ifb_stats["genReceiveReadyWaitMs"] / 1e3)
        if "numDeferredGenReceives" in ifb_stats:
            self._log_gauge(self.gen_deferred_receives,
                            ifb_stats["numDeferredGenReceives"],
                            labels=rank_labels)

    def _log_disk_io_stats(self, disk_io: Mapping[str, int | float],
                           rank_labels: dict[str, str]) -> None:
        """Log one rank's KV cache disk tier counters and gauges."""
        for key, counter in self._disk_io_counters:
            value = disk_io.get(key, 0)
            if value > 0:
                self._log_counter(counter, rank_labels, value)
        busy_ms = disk_io.get("busyTimeMs", 0)
        if busy_ms > 0:
            self._log_counter(self.kv_cache_disk_busy_seconds_total,
                              rank_labels, busy_ms / 1e3)
        for key, gauge in self._disk_io_gauges:
            if key in disk_io:
                self._log_gauge(gauge, disk_io[key], labels=rank_labels)

    def _log_kv_movement_window(self, iteration_stats: Mapping,
                                rank_labels: dict) -> None:
        if not isinstance(
                iteration_stats.get("kvCacheIterationStatsByPoolGroup"),
                Mapping):
            return
        hot_pools, movements = kv_pool_rows(iteration_stats)
        groups = set(hot_pools or ()) | set(movements or ())
        rank = rank_labels[self.labelname_dp_rank]
        seen = self._kv_movement_window_pools.setdefault(rank, set())
        seen.update(groups)
        for operation, _, field in KV_MOVEMENT_WINDOW_FIELDS:
            counts = pool_counts(movements, groups, field)
            labels = {**rank_labels, "operation": operation}
            # NaN clears stale pool values for multiprocess scrapes.
            for group in seen:
                count = counts.get(group)
                self._log_gauge(self.kv_cache_movement_window_blocks_by_pool,
                                math.nan if count is None else count,
                                labels={
                                    **rank_labels, "pool_group": str(group),
                                    "operation": operation
                                })
            total = total_pool_count(counts) if movements is not None else None
            self._log_gauge(self.kv_cache_movement_window_blocks,
                            math.nan if total is None else total,
                            labels=labels)

    def _log_rank_iteration_stats(self, iteration_stats: dict,
                                  rank: str) -> None:
        """Log local KV and scheduling measurements for one rank.

        Args:
            iteration_stats: Serialized iteration measurements for this rank.
            rank: Normalized data-parallel rank label.
        """
        rank_labels = {self.labelname_dp_rank: rank}
        self._log_kv_movement_window(iteration_stats, rank_labels)
        activity = iteration_stats.get("conversationActivity", {})
        for window in ("10m", "1h"):
            observation = activity.get(window)
            if observation is None:
                continue
            labels = {**rank_labels, "window": window}
            for field, metric in (("unique", self.conversation_unique_seen),
                                  ("complete",
                                   self.conversation_unique_seen_complete)):
                value = observation.get(field)
                if isinstance(value, int) and not isinstance(
                        value, bool) and value >= 0 and (field != "complete"
                                                         or value in (0, 1)):
                    self._log_gauge(metric, value, labels=labels)
            for reason, field in (("entries", "overflowEntries"),
                                  ("identity_bytes", "overflowIdentityBytes")):
                value = observation.get(field)
                if not isinstance(value, int) or isinstance(value,
                                                            bool) or value < 0:
                    continue
                delta = self._snapshot_delta(self._prev_conversation_overflow,
                                             (rank, window, reason),
                                             value,
                                             reset_to_zero=True)
                self._log_counter(self.conversation_tracking_overflow, {
                    **labels, "reason": reason
                }, delta)

        conversations = iteration_stats.get("kvCacheNumConversations")
        if (isinstance(conversations, int)
                and not isinstance(conversations, bool) and conversations >= 0):
            self._log_gauge(self.kv_cache_num_conversations,
                            conversations,
                            labels=rank_labels)
        outcomes = iteration_stats.get("kvTransferOutcomes", {})
        for outcome in ("success", "error", "timeout"):
            value = outcomes.get(outcome)
            if not isinstance(value, int) or isinstance(value,
                                                        bool) or value < 0:
                continue
            delta = self._snapshot_delta(self._prev_transfer_outcomes,
                                         (rank, outcome), value)
            self._log_counter(self.kv_cache_transfer_requests, {
                **rank_labels, "outcome": outcome
            }, delta)

        for field, counter in self._kv_request_counters.items():
            value = iteration_stats.get(field, 0)
            if value > 0:
                self._log_counter(counter, rank_labels, value)

        # Shared-prefix attention counters (cumulative per rank).
        if attn_stats := iteration_stats.get("sharedPrefixAttnStats"):
            for key, counter in self._shared_prefix_attn_counters().items():
                if key in attn_stats:
                    self._log_cumulative_kv_counter(
                        counter,
                        attn_stats[key],
                        self._prev_shared_prefix_attn[key],
                        rank,
                        field_name=key,
                        source="shared-prefix attention")

        # KV cache stats
        if kv_stats := iteration_stats.get("kvCacheStats"):
            for field, counter, previous in (
                ("allocTotalBlocks", self.kv_cache_allocated_blocks,
                 self._prev_allocated_blocks),
                ("allocNewBlocks", self.kv_cache_new_blocks,
                 self._prev_new_blocks),
            ):
                value = kv_stats.get(field)
                if value is not None:
                    self._log_cumulative_kv_counter(counter,
                                                    value,
                                                    previous,
                                                    rank,
                                                    field_name=field)
            cache_hit_rate = kv_stats.get("cacheHitRate")
            if cache_hit_rate is not None:
                self._log_gauge(self.kv_cache_hit_rate,
                                cache_hit_rate,
                                labels=rank_labels)
            reused_blocks = kv_stats.get("reusedBlocks")
            if reused_blocks is not None:
                self._log_cumulative_kv_counter(self.kv_cache_reused_blocks,
                                                reused_blocks,
                                                self._prev_reused_blocks,
                                                rank,
                                                field_name="reusedBlocks")
            missed_blocks = kv_stats.get("missedBlocks")
            if missed_blocks is not None:
                self._log_cumulative_kv_counter(self.kv_cache_missed_blocks,
                                                missed_blocks,
                                                self._prev_missed_blocks,
                                                rank,
                                                field_name="missedBlocks")
            if "usedNumBlocks" in kv_stats and "maxNumBlocks" in kv_stats:
                max_num_blocks = kv_stats["maxNumBlocks"]
                if max_num_blocks:
                    utilization = kv_cache_utilization(kv_stats)
                    self._log_gauge(self.kv_cache_utilization,
                                    utilization,
                                    labels=rank_labels)
            if "maxNumBlocks" in kv_stats:
                self._log_gauge(self.kv_cache_max_blocks,
                                kv_stats["maxNumBlocks"],
                                labels=rank_labels)
            if "freeNumBlocks" in kv_stats:
                self._log_gauge(self.kv_cache_free_blocks,
                                kv_stats["freeNumBlocks"],
                                labels=rank_labels)
            if "usedNumBlocks" in kv_stats:
                self._log_gauge(self.kv_cache_used_blocks,
                                kv_stats["usedNumBlocks"],
                                labels=rank_labels)
            if "tokensPerBlock" in kv_stats:
                self._log_gauge(self.kv_cache_tokens_per_block,
                                kv_stats["tokensPerBlock"],
                                labels=rank_labels)
            if "hostSlabBytes" in kv_stats:
                self._log_gauge(self.kv_cache_host_slab_bytes,
                                kv_stats["hostSlabBytes"],
                                labels=rank_labels)
            for key, path in (("numPageTableReuses",
                               "reused"), ("numPageTableRowUpdates", "rows"),
                              ("numPageTableFullBuilds", "full")):
                if kv_stats.get(key, 0) > 0:
                    self._log_counter(self.kv_cache_page_table_conversions, {
                        **rank_labels, "path": path
                    }, kv_stats[key])
            if kv_stats.get("pageTableFullBuildMs", 0) > 0:
                self._log_counter(self.kv_cache_page_table_full_build_seconds,
                                  rank_labels,
                                  kv_stats["pageTableFullBuildMs"] / 1e3)

        # Inflight batching stats
        if ifb_stats := iteration_stats.get("inflightBatchingStats"):
            for field, gauge in self._kv_token_gauges.items():
                if field in ifb_stats:
                    self._log_gauge(gauge, ifb_stats[field], labels=rank_labels)
            if "numContextRequests" in ifb_stats:
                self._log_gauge(self.num_context_requests,
                                ifb_stats["numContextRequests"],
                                labels=rank_labels)
            if "numGenRequests" in ifb_stats:
                self._log_gauge(self.num_generation_requests,
                                ifb_stats["numGenRequests"],
                                labels=rank_labels)
            if "numPausedRequests" in ifb_stats:
                self._log_gauge(self.num_paused_requests,
                                ifb_stats["numPausedRequests"],
                                labels=rank_labels)
            if "numScheduledRequests" in ifb_stats:
                self._log_gauge(self.num_scheduled_requests,
                                ifb_stats["numScheduledRequests"],
                                labels=rank_labels)
            if "numCtxTokens" in ifb_stats:
                num_ctx_tokens = ifb_stats["numCtxTokens"]
                self._log_gauge(self.total_context_tokens,
                                num_ctx_tokens,
                                labels=rank_labels)
                if num_ctx_tokens > 0:
                    self._log_histogram(self.histogram_prefill_batch_tokens,
                                        num_ctx_tokens,
                                        labels=rank_labels)
            self._log_scheduling_decisions(ifb_stats, rank_labels)
            # Prefill batch occupancy: context_requests / max_active_requests
            num_context = ifb_stats.get("numContextRequests", 0)
            max_active = iteration_stats.get("maxNumActiveRequests", 0)
            if max_active and max_active > 0:
                self._log_gauge(self.gauge_prefill_batch_occupancy,
                                num_context / max_active,
                                labels=rank_labels)

        # Per-iteration KV cache stats. V2 reports reuse/miss by lifecycle and
        # storage/transfer counters by pool group; legacy V1 uses window stats.
        disk_prefetch_blocks = iteration_stats.get("iterDiskPrefetchBlocks", 0)
        if disk_prefetch_blocks > 0:
            self._log_counter(self.kv_cache_disk_prefetch_blocks_total,
                              rank_labels, disk_prefetch_blocks)
        if disk_io := iteration_stats.get("iterDiskIo"):
            self._log_disk_io_stats(disk_io, rank_labels)

        self._log_cached_tokens_by_level(
            iteration_stats.get("iterCachedTokensByLevel"),
            iteration_stats.get("kvCacheLevelTiers"), rank)
        self._log_connector_cached_tokens(
            iteration_stats.get("iterConnectorCachedTokens"), rank)
        for key, counter in (
            ("iterAlignmentForfeitedConnectorTokens",
             self.kv_cache_alignment_forfeited_connector_tokens_total),
            ("iterAlignmentForfeitedRecomputedTokens",
             self.kv_cache_alignment_forfeited_recomputed_tokens_total),
        ):
            count = iteration_stats.get(key)
            if count:
                self._log_counter(counter, rank_labels, count)

        kv_iter = iteration_stats.get("kvCacheIterationStats")
        kv_iter_by_lifecycle = iteration_stats.get(
            "kvCacheIterationStatsByLifecycle")
        kv_iter_by_pool_group = iteration_stats.get(
            "kvCacheIterationStatsByPoolGroup")
        kv_iter_by_cold_pool_group = iteration_stats.get(
            "kvCacheIterationStatsByColdPoolGroup")
        if (kv_iter or kv_iter_by_lifecycle or kv_iter_by_pool_group
                or kv_iter_by_cold_pool_group):
            # Prefer lifecycle-level attention stats when present. An SSM-only
            # lifecycle report must not hide the legacy/window-level attention
            # aggregate. Missing kind remains attention-compatible.
            attention_lifecycle_stats = {
                key: stats
                for key, stats in (kv_iter_by_lifecycle or {}).items()
                if stats.get("kind", "attention") == "attention"
            }
            reuse_stats = attention_lifecycle_stats or kv_iter or {}
            pool_group_stats = kv_iter_by_pool_group or kv_iter or {}
            # Host/disk blocks come from the cold pool-group view, the only V2 view that reports them:
            # cold levels group lifecycles independently of the hot level, so a hot pool group cannot
            # own a cold one, and this view accounts for every cold block exactly once. Legacy V1 has
            # no such view and keeps its cold counters on the window stats, hence the fallback.
            secondary_stats = kv_iter_by_cold_pool_group or pool_group_stats
            for field, gauge in (
                ("primaryEvictableNumBlocks", self.kv_cache_evictable_blocks),
                ("primaryPeakUsedNumBlocks", self.kv_cache_peak_used_blocks),
            ):
                values = [
                    stats[field] for stats in pool_group_stats.values()
                    if field in stats
                ]
                if values:
                    self._log_gauge(gauge, sum(values), labels=rank_labels)
            dropped_bytes = sum(
                stats.get("iterHostDroppedBytes", 0)
                for stats in pool_group_stats.values())
            if dropped_bytes > 0:
                self._log_counter(self.kv_cache_host_dropped_bytes, rank_labels,
                                  dropped_bytes)
            total_secondary_max = 0
            total_secondary_used = 0
            total_reused = 0
            total_full_reused = 0
            total_partial_reused = 0
            total_missed = 0
            total_connector_reused = 0
            total_gen_alloc = 0
            total_onboard_bytes = 0
            total_offload_bytes = 0
            total_intra_device_copy_bytes = 0

            for stats in reuse_stats.values():
                total_reused += stats.get("iterReusedBlocks", 0)
                total_full_reused += stats.get("iterFullReusedBlocks", 0)
                total_partial_reused += stats.get("iterPartialReusedBlocks", 0)
                total_missed += stats.get("iterMissedBlocks", 0)
                total_connector_reused += stats.get("iterConnectorReusedBlocks",
                                                    0)

            for stats in secondary_stats.values():
                total_secondary_max += stats.get("secondaryMaxNumBlocks", 0)
                total_secondary_used += stats.get("secondaryUsedNumBlocks", 0)

            # The cold view deliberately omits the per-iteration delta fields, so these stay on the
            # hot pool-group view where they are actually tracked.
            for stats in pool_group_stats.values():
                total_gen_alloc += stats.get("iterGenAllocBlocks", 0)
                total_onboard_bytes += stats.get("iterOnboardBytes", 0)
                total_offload_bytes += stats.get("iterOffloadBytes", 0)
                total_intra_device_copy_bytes += stats.get(
                    "iterIntraDeviceCopyBytes", 0)

            # Gauges
            if total_secondary_max > 0:
                self._log_gauge(self.kv_cache_host_utilization,
                                total_secondary_used / total_secondary_max,
                                labels=rank_labels)
            iter_total = total_reused + total_missed
            if iter_total > 0:
                self._log_gauge(self.kv_cache_iter_reuse_rate,
                                total_reused / iter_total,
                                labels=rank_labels)

            # Counters (increment by delta)
            if total_reused > 0:
                self._log_counter(self.kv_cache_iter_reused_blocks, rank_labels,
                                  total_reused)
            if total_full_reused > 0:
                self._log_counter(self.kv_cache_iter_full_reused_blocks,
                                  rank_labels, total_full_reused)
            if total_partial_reused > 0:
                self._log_counter(self.kv_cache_iter_partial_reused_blocks,
                                  rank_labels, total_partial_reused)
            if total_missed > 0:
                self._log_counter(self.kv_cache_iter_missed_blocks, rank_labels,
                                  total_missed)
            if total_connector_reused > 0:
                self._log_counter(self.kv_cache_iter_connector_reused_blocks,
                                  rank_labels, total_connector_reused)
            if total_gen_alloc > 0:
                self._log_counter(self.kv_cache_gen_alloc_blocks_total,
                                  rank_labels, total_gen_alloc)
            if total_onboard_bytes > 0:
                self._log_counter(self.kv_cache_onboard_bytes_total,
                                  rank_labels, total_onboard_bytes)
            if total_offload_bytes > 0:
                self._log_counter(self.kv_cache_offload_bytes_total,
                                  rank_labels, total_offload_bytes)
            if total_intra_device_copy_bytes > 0:
                self._log_counter(self.kv_cache_intra_device_copy_bytes_total,
                                  rank_labels, total_intra_device_copy_bytes)

        self._log_storage_stats(iteration_stats, rank)

    def log_request_error(self, http_code: Union[int, str] = "") -> None:
        """Increment the error counter, labeled by HTTP status code."""
        labels = {**self.labels, self.labelname_http_code: str(http_code)}
        self.counter_request_error.labels(**labels).inc(1)


class MetricsCollector(PrometheusExposure):
    """Compatibility name for the long-lived Prometheus exposure adapter."""
