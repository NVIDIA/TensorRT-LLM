# Copyright (c) 2025-2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prometheus and per-request serving metrics.

Non-streaming request opt-in and response example::

    POST /v1/completions HTTP/1.1
    X-TRTLLM-return-metrics: 1

    HTTP/1.1 200 OK
    Content-Type: application/json
    Server-Timing: server_queue;dur=1.250000, server_ttft;dur=8.500000, server_e2e;dur=24.000000
    X-TRTLLM-Start-End-Time: server-start;ts=12345.123456, server-end;ts=12345.147456,
        server-srv-start;ts=12345.122000, server-srv-ttft;ts=12345.132000
    X-TRTLLM-Step-Metrics: server-step-0-forward;dur=2.100000, server-step-0-sample;dur=0.400000
    X-TRTLLM-Ctx-Chunk-Metrics: server-ctx-chunk-0-forward;dur=4.200000

``X-TRTLLM-Start-End-Time`` carries absolute timestamps. ``start``/``end`` are the
executor's arrival and last-token times; ``srv-start``/``srv-ttft`` are the HTTP
server's arrival and first-token times; ``kv-start``/``kv-end`` bracket the
KV-cache transfer on a disaggregated generation worker. A disaggregated server
needs all of them to reconstruct a request's full lifecycle from a worker
response -- see :func:`build_metrics_record_from_headers`.

Streaming responses carry the same fields in a named SSE event after ``[DONE]``::

    data: [DONE]

    event: trtllm.perf_metrics
    data: {
        "Server-Timing": "server_queue;dur=1.250000, server_ttft;dur=8.500000",
        "X-TRTLLM-Start-End-Time": "server-start;ts=12345.123456, server-end;ts=12345.147456",
        "X-TRTLLM-Step-Metrics": "server-step-0-forward;dur=2.100000",
        "X-TRTLLM-Ctx-Chunk-Metrics": "server-ctx-chunk-0-forward;dur=4.200000",
    }
"""

import json
import math
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

from tensorrt_llm._utils import AdjustedSteadyClock
from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.logger import logger
from tensorrt_llm.metrics.perf_utils import _input_processing_observer
from tensorrt_llm.serve._base.jsonl_writer import JsonlRecordWriter
from tensorrt_llm.serve._perf_metrics_schema import (
    SERVER_TIMING_HEADER,
    DisaggPerfMetricsRecord,
    PerfMetrics,
    PerfMetricsRecord,
    WorkerPerfMetrics,
    WorkerPerfMetricsRecord,
)

COUNTER_METRICS = [
    ("total_requests", "Total number of requests"),
    ("error_requests", "Total number of error requests"),
    ("retry_requests", "Total number of retry requests"),
    ("completed_requests", "Total number of completed requests"),
]
# fmt: off
LONG_TIME_BUCKETS = [
    0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0,
     60.0, 120.0, 240.0, 480.0, 960.0, 1920.0,
]
SHORT_TIME_BUCKETS = [
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0,
    7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
]
# fmt: on
HISTOGRAM_METRICS = [
    (
        "first_token_latency_seconds",
        "Histogram of latency from first token to completion in seconds",
        SHORT_TIME_BUCKETS,
    ),
    (
        "complete_latency_seconds",
        "Histogram of latency from request arrival to last token in seconds",
        LONG_TIME_BUCKETS,
    ),
    (
        "per_token_latency_seconds",
        "Histogram of latency from request arrival to completion in seconds",
        SHORT_TIME_BUCKETS,
    ),
]

MetricsTypeLiteral = Literal["counter", "histogram"]


@dataclass
class MetricsDefinition:
    name: str
    description: str
    type: MetricsTypeLiteral
    buckets: Optional[List[float]] = None


CLIENT_METRICS_DEFINITIONS = [
    MetricsDefinition(name, description, "counter") for name, description in COUNTER_METRICS
] + [
    MetricsDefinition(name, description, "histogram", buckets)
    for name, description, buckets in HISTOGRAM_METRICS
]

ROLE_TO_CLIENT_TYPE = {
    ServerRole.CONTEXT: "ctx",
    ServerRole.GENERATION: "gen",
    ServerRole.MM_ENCODER: "mme",
}


def instance_metric(definition: MetricsDefinition, role: Optional[ServerRole] = None):
    # import lazily to avoid breaking `set_prometheus_multiproc_dir`
    from prometheus_client import Counter, Histogram

    name = (
        f"{ROLE_TO_CLIENT_TYPE[role]}_{definition.name}"
        if role in ROLE_TO_CLIENT_TYPE
        else definition.name
    )
    if definition.type == "counter":
        return Counter(name, definition.description)
    elif definition.type == "histogram":
        return Histogram(name, definition.description, buckets=definition.buckets)
    else:
        raise ValueError(f"Invalid metric type: {definition.type}")


class ClientMetricsCollector:
    def __init__(self, role: ServerRole):
        self._role = role
        self._metrics = {
            definition.name: instance_metric(definition, role)
            for definition in CLIENT_METRICS_DEFINITIONS
        }

    def __getattr__(
        self, key: str
    ):  # no return type hint to not import prometheus_client at module level
        return self._metrics[key]


SERVER_COUNTER_METRICS = (
    ("total_requests", "Total number of requests"),
    ("stream_requests", "Total number of stream requests"),
    ("nonstream_requests", "Total number of non-stream requests"),
    ("validation_exceptions", "Total number of validation exceptions"),
    ("http_exceptions", "Total number of HTTP exceptions"),
    ("internal_errors", "Total number of internal errors"),
    ("total_responses", "Total number of responses"),
)
SERVER_METRICS_DEFINITIONS = [
    MetricsDefinition(name, description, "counter") for name, description in SERVER_COUNTER_METRICS
] + [
    MetricsDefinition(
        "queue_latency_seconds",
        "Histogram of latency from request arrival to being processed in seconds",
        "histogram",
        SHORT_TIME_BUCKETS,
    )
]


class DisaggPerfMetricsCollector:
    """Prometheus metrics owned by one disaggregated HTTP server process."""

    def __init__(self, max_requests: int = 0):
        # Kept for compatibility; per-request retention now belongs to JSONL.
        del max_requests
        self._metrics = {
            definition.name: instance_metric(definition)
            for definition in SERVER_METRICS_DEFINITIONS
        }

    def __getattr__(self, key: str):
        return self._metrics[key]


START_END_TIME_HEADER = "X-TRTLLM-Start-End-Time"
STEP_METRICS_HEADER = "X-TRTLLM-Step-Metrics"
CTX_CHUNK_METRICS_HEADER = "X-TRTLLM-Ctx-Chunk-Metrics"
ENGINE_CLOCK_SYNC_HEADER = "X-TRTLLM-Engine-Clock-Sync"
SSE_METRICS_EVENT = "trtllm.perf_metrics"
RETURN_METRICS_HEADER = "X-TRTLLM-return-metrics"
CLOCK_SYNC_HEADER = "X-TRTLLM-Clock-Sync"
CROSS_HOST_ORDERING_INDETERMINABLE = "indeterminable"
_RETURN_METRICS_HEADER_BYTES = RETURN_METRICS_HEADER.lower().encode()
_CLOCK_SYNC_HEADER_BYTES = CLOCK_SYNC_HEADER.encode()

_SCHEMA_VERSION = 1
_PERF_METRICS_HEADER_BUDGET_BYTES = 80 * 1024
_WRITER_QUEUE_SIZE = 1024
_WRITER_BATCH_SIZE = 64
_WRITER_SHUTDOWN_TIMEOUT_SECONDS = 5


_TIMING_FIELDS = (
    "arrival_time",
    "first_scheduled_time",
    "first_token_time",
    "last_token_time",
    "kv_cache_transfer_start",
    "kv_cache_transfer_end",
)
_KV_FIELDS = (
    "num_total_allocated_blocks",
    "num_new_allocated_blocks",
    "num_reused_blocks",
    "num_missed_blocks",
    "kv_cache_hit_rate",
)
_SPEC_FIELDS = ("acceptance_rate", "total_accepted_draft_tokens", "total_draft_tokens")


def _as_seconds(value: Any) -> Optional[float]:
    try:
        seconds = float(value.total_seconds())
    except (AttributeError, TypeError, ValueError):
        return None
    return seconds if seconds > 0 else None


def _to_reference_time(
    value: Optional[float], adjusted_clock: Optional[AdjustedSteadyClock]
) -> Optional[float]:
    if value is None or adjusted_clock is None:
        return value
    return adjusted_clock.to_reference_time(value)


_CROSS_HOST_EVENT_PAIRS = (
    ("server_arrival_to_engine_arrival", "server_arrival_time", "arrival_time"),
    ("engine_first_token_to_server_first_token", "first_token_time", "server_first_token_time"),
)


def assess_cross_host_ordering(
    ts_a: Optional[float],
    ts_b: Optional[float],
    error_bound_s: Optional[float],
    *,
    calibrated: bool = True,
) -> str:
    """Classify the ordering between two cross-host timestamps under an error bound.

    Returns ``"before"`` when ``ts_a + error_bound_s < ts_b``, ``"after"`` when
    ``ts_b + error_bound_s < ts_a``, and ``"indeterminable"`` when the clock is
    uncalibrated, either timestamp/bound is missing or non-finite, or the error
    bound spans the gap ``|ts_b - ts_a|``.
    """
    if (
        not calibrated
        or ts_a is None
        or ts_b is None
        or error_bound_s is None
        or not (math.isfinite(ts_a) and math.isfinite(ts_b) and math.isfinite(error_bound_s))
        or error_bound_s < 0.0
    ):
        return CROSS_HOST_ORDERING_INDETERMINABLE
    delta = ts_b - ts_a
    if abs(delta) <= error_bound_s:
        return CROSS_HOST_ORDERING_INDETERMINABLE
    return "before" if delta > 0.0 else "after"


_MAX_CLOCK_SYNC_ERROR_BOUND_MS = 1e12
_MAX_CLOCK_SYNC_ERROR_BOUND_S = _MAX_CLOCK_SYNC_ERROR_BOUND_MS / 1000.0


def _finite_float(
    value: object, *, min_value: Optional[float] = None, max_value: Optional[float] = None
) -> Optional[float]:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    out = float(value)
    if not math.isfinite(out):
        return None
    if (min_value is not None and out < min_value) or (max_value is not None and out > max_value):
        return None
    return out


def _evaluate_cross_host_clock_sync(
    timing_metrics: Mapping[str, object],
    *,
    calibrated: bool,
    error_bound_s: Optional[float],
) -> dict[str, object]:
    valid_bound = (
        _finite_float(error_bound_s, min_value=0.0, max_value=_MAX_CLOCK_SYNC_ERROR_BOUND_S)
        if calibrated
        else None
    )
    indeterminable_pairs: List[str] = []
    for pair_name, field_a, field_b in _CROSS_HOST_EVENT_PAIRS:
        val_a = timing_metrics.get(field_a)
        val_b = timing_metrics.get(field_b)
        if val_a is None and val_b is None:
            continue
        verdict = assess_cross_host_ordering(
            _finite_float(val_a),
            _finite_float(val_b),
            valid_bound,
            calibrated=calibrated,
        )
        if verdict == CROSS_HOST_ORDERING_INDETERMINABLE:
            indeterminable_pairs.append(pair_name)
    return {
        "calibrated": bool(calibrated and valid_bound is not None),
        "error_bound_ms": None if valid_bound is None else valid_bound * 1000.0,
        "ordering_indeterminable": (not calibrated)
        or valid_bound is None
        or bool(indeterminable_pairs),
        "indeterminable_pairs": indeterminable_pairs,
    }


def build_engine_clock_sync_header(clock_sync: Mapping[str, object]) -> str:
    """Serialize remote engine clock calibration state for cross-hop propagation."""
    calibrated = bool(clock_sync.get("calibrated"))
    err_ms = _finite_float(
        clock_sync.get("error_bound_ms"), min_value=0.0, max_value=_MAX_CLOCK_SYNC_ERROR_BOUND_MS
    )
    if calibrated and err_ms is not None:
        return f"calibrated=1;err_ms={err_ms:.6f}"
    return "calibrated=0"


def parse_engine_clock_sync_header(value: Optional[str]) -> Optional[tuple[bool, Optional[float]]]:
    """Parse ``X-TRTLLM-Engine-Clock-Sync`` into ``(calibrated, error_bound_s)``.

    Supports comma-joined multi-record headers by taking the conservative
    aggregate (uncalibrated if any segment is uncalibrated, otherwise the
    maximum error bound across segments).
    """
    if not value:
        return None
    seen = False
    all_calibrated = True
    max_err_s: Optional[float] = None
    for segment in value.split(","):
        segment = segment.strip()
        if not segment:
            continue
        parts: Dict[str, str] = {}
        for token in segment.split(";"):
            key, sep, raw = token.strip().partition("=")
            if sep and key:
                parts[key.strip()] = raw.strip()
        if "calibrated" not in parts:
            continue
        seen = True
        if parts["calibrated"] != "1":
            all_calibrated = False
            continue
        raw_err = parts.get("err_ms")
        if raw_err is None:
            all_calibrated = False
            continue
        try:
            err_ms = _finite_float(
                float(raw_err), min_value=0.0, max_value=_MAX_CLOCK_SYNC_ERROR_BOUND_MS
            )
        except ValueError:
            err_ms = None
        if err_ms is None:
            all_calibrated = False
            continue
        err_s = err_ms / 1000.0
        max_err_s = err_s if max_err_s is None else max(max_err_s, err_s)
    if not seen:
        return None
    if not all_calibrated or max_err_s is None:
        return (False, None)
    return (True, max_err_s)


def build_request_metrics_record(
    result: Any,
    raw_request: Any = None,
    phase: str = "server",
    adjusted_clock: Optional[AdjustedSteadyClock] = None,
    engine_clock_calibration: Optional[Mapping[str, object]] = None,
    *,
    omit_uncalibrated_engine_times: bool = False,
) -> Optional[Dict[str, Any]]:
    """Convert a completed RequestOutput metrics snapshot to JSON-safe data."""
    if not result or not getattr(result, "outputs", None):
        return None
    output = result.outputs[0]
    metrics = getattr(output, "request_perf_metrics", None)
    if metrics is None:
        return None

    timing = metrics.timing_metrics
    raw_timings = {name: _as_seconds(getattr(timing, name)) for name in _TIMING_FIELDS}
    if omit_uncalibrated_engine_times:
        timing_metrics: Dict[str, Any] = {name: None for name in _TIMING_FIELDS}
    else:
        timing_metrics = {
            name: _to_reference_time(raw_timings[name], adjusted_clock) for name in _TIMING_FIELDS
        }
    timing_metrics["kv_cache_size"] = timing.kv_cache_size
    if raw_request is not None:
        # Frontend timestamps are captured from this same adjusted clock.
        for name in ("server_arrival_time", "server_first_token_time"):
            value = getattr(raw_request.state, name, None)
            timing_metrics[name] = value

    phase_record: Dict[str, Any] = {
        "first_iter": metrics.first_iter,
        "last_iter": metrics.last_iter,
        "timing_metrics": timing_metrics,
        "kv_cache_metrics": {name: getattr(metrics.kv_cache_metrics, name) for name in _KV_FIELDS},
    }
    if omit_uncalibrated_engine_times:
        local_durations: Dict[str, float] = {}
        for name, start, end in (
            ("queue", "arrival_time", "first_scheduled_time"),
            ("ttft", "arrival_time", "first_token_time"),
            ("e2e", "arrival_time", "last_token_time"),
            ("kv_transfer", "kv_cache_transfer_start", "kv_cache_transfer_end"),
        ):
            dur = _elapsed_ms(raw_timings, start, end)
            if dur is not None:
                local_durations[name] = dur
        if local_durations:
            phase_record["local_durations_ms"] = local_durations
    if raw_request is not None:
        input_metrics = getattr(raw_request.state, "input_processing_metrics", None)
        if input_metrics:
            phase_record["input_processing_metrics"] = dict(input_metrics)
    speculative = metrics.speculative_decoding
    if speculative.total_draft_tokens > 0:
        phase_record["speculative_decoding"] = {
            name: getattr(speculative, name) for name in _SPEC_FIELDS
        }
    if getattr(result, "time_breakdown_metrics", None) is not None:
        phase_record["time_breakdown_metrics"] = result.time_breakdown_metrics
    if engine_clock_calibration is not None and not engine_clock_calibration.get("is_local", False):
        err_ms = _finite_float(
            engine_clock_calibration.get("error_bound_ms"),
            min_value=0.0,
            max_value=_MAX_CLOCK_SYNC_ERROR_BOUND_MS,
        )
        phase_record["clock_sync"] = _evaluate_cross_host_clock_sync(
            timing_metrics,
            calibrated=bool(engine_clock_calibration.get("calibrated", False)),
            error_bound_s=None if err_ms is None else err_ms / 1000.0,
        )

    record: Dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "request_id": str(getattr(result, "request_id", "")),
        "status": "complete",
        "phases": {phase: phase_record},
    }
    disagg = getattr(output, "disaggregated_params", None)
    if disagg:
        for name in ("ctx_request_id", "disagg_request_id"):
            value = getattr(disagg, name, None)
            if value is not None:
                record[name] = value
    return record


def _elapsed_ms(values: Dict[str, Any], start: str, end: Optional[str] = None) -> Optional[float]:
    try:
        value = float(values[start])
        if end is not None:
            value = (float(values[end]) - value) * 1000
    except (KeyError, TypeError, ValueError):
        return None
    return value if value >= 0 and math.isfinite(value) else None


def build_metrics_headers(records: List[Dict[str, Any]]) -> Dict[str, str]:
    """Format completed records as Server-Timing-style metric lists."""
    values = {
        SERVER_TIMING_HEADER: [],
        START_END_TIME_HEADER: [],
        STEP_METRICS_HEADER: [],
        CTX_CHUNK_METRICS_HEADER: [],
        ENGINE_CLOCK_SYNC_HEADER: [],
    }
    for record in records:
        for phase, phase_record in record.get("phases", {}).items():
            timing = phase_record.get("timing_metrics", {})
            # Absolute timestamps forwarded verbatim. The four "srv-"/"kv-" names
            # are what let a disagg server reconstruct the full request lifecycle
            # from a worker response; without them the per-phase breakdown
            # silently collapses to zero-width spans. Names must not contain a
            # second "server-"/"server_" substring, because the receiving side
            # rewrites the phase prefix with an unqualified str.replace().
            for name, field in (
                ("start", "arrival_time"),
                ("end", "last_token_time"),
                ("srv-start", "server_arrival_time"),
                ("srv-ttft", "server_first_token_time"),
                ("kv-start", "kv_cache_transfer_start"),
                ("kv-end", "kv_cache_transfer_end"),
            ):
                timestamp = timing.get(field)
                if timestamp is not None:
                    values[START_END_TIME_HEADER].append(
                        f"{phase}-{name};ts={float(timestamp):.9f}"
                    )
            timing_ranges = (
                (
                    ("queue", "server_arrival_time", "ctx_dispatch_time"),
                    ("ttft", "server_arrival_time", "server_first_token_time"),
                )
                if phase == "disagg"
                else (
                    ("queue", "arrival_time", "first_scheduled_time"),
                    ("ttft", "arrival_time", "first_token_time"),
                    ("e2e", "arrival_time", "last_token_time"),
                    ("kv_transfer", "kv_cache_transfer_start", "kv_cache_transfer_end"),
                )
            )
            local_durations = phase_record.get("local_durations_ms") or {}
            for name, start, end in timing_ranges:
                duration = _elapsed_ms(timing, start, end)
                if duration is None and name in local_durations:
                    raw_dur = local_durations[name]
                    if (
                        isinstance(raw_dur, (int, float))
                        and raw_dur >= 0
                        and math.isfinite(raw_dur)
                    ):
                        duration = float(raw_dur)
                if duration is not None:
                    values[SERVER_TIMING_HEADER].append(f"{phase}_{name};dur={duration:.6f}")

            for name, seconds in phase_record.get("input_processing_metrics", {}).items():
                values[SERVER_TIMING_HEADER].append(
                    f"{phase}_input_{name};dur={seconds * 1000:.6f}"
                )

            breakdown = phase_record.get("time_breakdown_metrics") or {}
            for header, key, label in (
                (STEP_METRICS_HEADER, "step_metrics", "step"),
                (CTX_CHUNK_METRICS_HEADER, "ctx_chunk_metrics", "ctx-chunk"),
            ):
                for index, metrics in enumerate(breakdown.get(key, [])):
                    item = metrics.get("iter", index) if key == "step_metrics" else index
                    durations = (
                        ("forward", _elapsed_ms(metrics, "forward_start_time", "forward_end_time")),
                        ("sample", _elapsed_ms(metrics, "sample_start_time", "sample_end_time")),
                        ("gpu-forward", _elapsed_ms(metrics, "gpu_forward_time")),
                        ("gpu-sample", _elapsed_ms(metrics, "gpu_sample_time")),
                    )
                    values[header].extend(
                        f"{phase}-{label}-{item}-{name};dur={duration:.6f}"
                        for name, duration in durations
                        if duration is not None
                    )

            inherited = phase_record.get("metrics_headers") or {}
            for header in (STEP_METRICS_HEADER, CTX_CHUNK_METRICS_HEADER):
                if inherited.get(header):
                    values[header].append(inherited[header])

            clock_sync = phase_record.get("clock_sync")
            if isinstance(clock_sync, dict):
                values[ENGINE_CLOCK_SYNC_HEADER].append(build_engine_clock_sync_header(clock_sync))

    return {header: ", ".join(items) for header, items in values.items() if items}


def build_metrics_record_from_headers(
    headers: Any,
    phase: str,
    request_id: str = "",
    adjusted_clock: Optional[AdjustedSteadyClock] = None,
    http_error_bound_s: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Build a request-local phase from standard metrics fields."""
    metrics_headers = {}
    for header_name in (
        SERVER_TIMING_HEADER,
        START_END_TIME_HEADER,
        STEP_METRICS_HEADER,
        CTX_CHUNK_METRICS_HEADER,
    ):
        value = headers.get(header_name)
        if value:
            metrics_headers[header_name] = value.replace("server_", f"{phase}_").replace(
                "server-", f"{phase}-"
            )
    parsed_engine_clock = parse_engine_clock_sync_header(headers.get(ENGINE_CLOCK_SYNC_HEADER))
    if parsed_engine_clock is not None:
        eng_calibrated, eng_err_s = parsed_engine_clock
        metrics_headers[ENGINE_CLOCK_SYNC_HEADER] = build_engine_clock_sync_header(
            {
                "calibrated": eng_calibrated,
                "error_bound_ms": None if eng_err_s is None else eng_err_s * 1000.0,
            }
        )
    if not metrics_headers:
        return None
    timing_metrics = {}
    fields = {
        f"{phase}-start": "arrival_time",
        f"{phase}-end": "last_token_time",
        f"{phase}-srv-start": "server_arrival_time",
        f"{phase}-srv-ttft": "server_first_token_time",
        f"{phase}-kv-start": "kv_cache_transfer_start",
        f"{phase}-kv-end": "kv_cache_transfer_end",
    }
    for item in metrics_headers.get(START_END_TIME_HEADER, "").split(","):
        name, separator, timestamp = item.strip().partition(";ts=")
        if separator and name in fields:
            try:
                timing_metrics[fields[name]] = _to_reference_time(float(timestamp), adjusted_clock)
            except ValueError:
                logger.warning("Ignoring invalid %s timestamp: %s", name, timestamp)

    durations = {}
    durations_ms = {}
    prefix = f"{phase}_"
    for item in metrics_headers.get(SERVER_TIMING_HEADER, "").split(","):
        name, separator, duration = item.strip().partition(";dur=")
        if separator and name.startswith(prefix):
            try:
                dur_ms = float(duration)
                key = name[len(prefix) :]
                durations[key] = dur_ms / 1000
                if dur_ms >= 0 and math.isfinite(dur_ms):
                    durations_ms[key] = dur_ms
            except ValueError:
                logger.warning("Ignoring invalid %s duration: %s", name, duration)

    arrival_time = timing_metrics.get("arrival_time")
    if arrival_time is not None:
        for name, field in (
            ("queue", "first_scheduled_time"),
            ("ttft", "first_token_time"),
            ("e2e", "last_token_time"),
        ):
            if name in durations:
                timing_metrics.setdefault(field, arrival_time + durations[name])

    phase_record = {"metrics_headers": metrics_headers}
    local_durations_ms: Dict[str, float] = {}
    for name, start_field, end_field in (
        ("queue", "arrival_time", "first_scheduled_time"),
        ("ttft", "arrival_time", "first_token_time"),
        ("e2e", "arrival_time", "last_token_time"),
        ("kv_transfer", "kv_cache_transfer_start", "kv_cache_transfer_end"),
    ):
        if name in durations_ms and (
            timing_metrics.get(start_field) is None or timing_metrics.get(end_field) is None
        ):
            local_durations_ms[name] = durations_ms[name]
    if local_durations_ms:
        phase_record["local_durations_ms"] = local_durations_ms
    input_metrics = {
        name[len("input_") :]: seconds
        for name, seconds in durations.items()
        if name.startswith("input_")
    }
    if input_metrics:
        phase_record["input_processing_metrics"] = input_metrics
    if timing_metrics:
        phase_record["timing_metrics"] = timing_metrics
    if parsed_engine_clock is not None:
        eng_calibrated, eng_err_s = parsed_engine_clock
        http_bound = _finite_float(
            http_error_bound_s, min_value=0.0, max_value=_MAX_CLOCK_SYNC_ERROR_BOUND_S
        )
        # Both timestamps of each intra-worker pair come from the same worker
        # response and receive the same HTTP clock offset correction, so the
        # HTTP hop cancels out in their difference. Evaluate ordering from the
        # engine-to-frontend bound alone and report the HTTP hop separately.
        clock_sync = _evaluate_cross_host_clock_sync(
            timing_metrics,
            calibrated=eng_calibrated,
            error_bound_s=eng_err_s,
        )
        clock_sync["http_calibrated"] = http_bound is not None
        clock_sync["http_error_bound_ms"] = None if http_bound is None else http_bound * 1000.0
        phase_record["clock_sync"] = clock_sync
    return {
        "schema_version": _SCHEMA_VERSION,
        "request_id": request_id,
        "status": "complete",
        "metrics_headers": metrics_headers,
        "phases": {phase: phase_record},
    }


def _parse_clock_sync_timestamps(
    headers: Mapping[str, str],
    originate_time: float,
    destination_time: float,
) -> Optional[tuple[float, float]]:
    value = headers.get(CLOCK_SYNC_HEADER)
    if not value:
        return None

    timestamps = {}
    for item in value.split(","):
        name, separator, timestamp = item.strip().partition(";ts=")
        if separator:
            try:
                timestamps[name] = float(timestamp)
            except ValueError:
                logger.warning("Ignoring invalid clock sync timestamp: %s", timestamp)
                return None

    try:
        receive_time = timestamps["receive"]
        transmit_time = timestamps["transmit"]
    except KeyError:
        logger.warning("Ignoring incomplete clock sync header: %s", value)
        return None

    values = (originate_time, receive_time, transmit_time, destination_time)
    if not all(math.isfinite(timestamp) for timestamp in values):
        logger.warning("Ignoring non-finite clock sync header: %s", value)
        return None
    if destination_time < originate_time or transmit_time < receive_time:
        logger.warning("Ignoring inconsistent clock sync header: %s", value)
        return None
    return (receive_time, transmit_time)


def clock_sync_from_headers(
    headers: Mapping[str, str],
    originate_time: float,
    destination_time: float,
) -> tuple[AdjustedSteadyClock, Optional[float]]:
    """Parse ``X-TRTLLM-Clock-Sync`` once into ``(adjusted_clock, error_bound_s)``.

    Assumes equal steady-clock rates across the orchestrator and worker. If worker
    dwell exceeds client elapsed time, returns the midpoint offset clock and sets
    ``error_bound_s`` to ``None``.
    """
    parsed = _parse_clock_sync_timestamps(headers, originate_time, destination_time)
    if parsed is None:
        return AdjustedSteadyClock(), None
    receive_time, transmit_time = parsed
    # NTP offset is worker clock minus client clock. Metrics need the inverse
    # correction because combined disaggregated records use the client clock.
    offset = ((receive_time - originate_time) + (transmit_time - destination_time)) / 2
    excess = (destination_time - originate_time) - (transmit_time - receive_time)
    error_bound_s = None if excess < 0.0 else excess / 2.0
    return AdjustedSteadyClock(-offset), error_bound_s


def clock_sync_error_bound_from_headers(
    headers: Mapping[str, str],
    originate_time: float,
    destination_time: float,
) -> Optional[float]:
    """Compute the worst-case asymmetric-delay bound (seconds) from ``X-TRTLLM-Clock-Sync``.

    Assumes equal steady-clock rates across the orchestrator and worker. Returns
    ``None`` when the worker dwell exceeds the client elapsed time (indicating
    differing clock rates or a worker clock-offset step during the request).
    """
    _, error_bound_s = clock_sync_from_headers(headers, originate_time, destination_time)
    return error_bound_s


def build_clock_sync_header(receive_time: float, transmit_time: float) -> str:
    """Serialize worker receive/transmit timestamps for clock normalization."""
    return f"receive;ts={receive_time:.9f}, transmit;ts={transmit_time:.9f}"


def adjusted_clock_from_headers(
    headers: Mapping[str, str],
    originate_time: float,
    destination_time: float,
) -> AdjustedSteadyClock:
    """Build a clock that maps response timestamps to the client clock."""
    adjusted_clock, _ = clock_sync_from_headers(headers, originate_time, destination_time)
    return adjusted_clock


def _limit_metrics_headers(headers: Dict[str, str]) -> Dict[str, str]:
    def size(values: Dict[str, str]) -> int:
        return sum(len(name.encode()) + len(value.encode()) + 4 for name, value in values.items())

    if size(headers) <= _PERF_METRICS_HEADER_BUDGET_BYTES:
        return headers
    logger.warning(
        "Performance metrics payload exceeds %d bytes; omitting step and context-chunk metrics",
        _PERF_METRICS_HEADER_BUDGET_BYTES,
    )
    return {
        name: value
        for name, value in headers.items()
        if name in (SERVER_TIMING_HEADER, START_END_TIME_HEADER, ENGINE_CLOCK_SYNC_HEADER)
    }


def combine_disagg_metrics(
    request_id: str,
    disagg_phase: Dict[str, Any],
    ctx_record: Optional[Dict[str, Any]],
    gen_record: Optional[Dict[str, Any]],
    disagg_request_id: Optional[int] = None,
) -> Dict[str, Any]:
    phases: Dict[str, Any] = {"disagg": disagg_phase}

    def add_worker_phase(name: str, record: Dict[str, Any]) -> None:
        phase_record = dict(next(iter(record.get("phases", {}).values()), {}))
        phase_record["request_id"] = record.get("request_id")
        if record.get("ctx_request_id") is not None:
            phase_record["ctx_request_id"] = record["ctx_request_id"]
        if record.get("metrics_headers"):
            phase_record["metrics_headers"] = record["metrics_headers"]
        phases[name] = phase_record

    if ctx_record:
        add_worker_phase("ctx", ctx_record)
    if gen_record:
        add_worker_phase("gen", gen_record)
    combined = {
        "schema_version": _SCHEMA_VERSION,
        "request_id": request_id,
        "status": "complete",
        "phases": phases,
    }
    if disagg_request_id is not None:
        combined["disagg_request_id"] = disagg_request_id
    return combined


def _jsonl_perf_metrics(phase_record: Dict[str, Any]) -> PerfMetrics:
    perf_metrics: PerfMetrics = {
        "timing_metrics": dict(phase_record.get("timing_metrics", {})),
    }
    if "first_iter" in phase_record:
        perf_metrics["first_iter"] = phase_record["first_iter"]
    if "last_iter" in phase_record:
        perf_metrics["last_iter"] = phase_record["last_iter"]
    if "kv_cache_metrics" in phase_record:
        perf_metrics["kv_cache_metrics"] = phase_record["kv_cache_metrics"]
    if "speculative_decoding" in phase_record:
        perf_metrics["speculative_decoding"] = phase_record["speculative_decoding"]
    if "input_processing_metrics" in phase_record:
        perf_metrics["input_processing_metrics"] = phase_record["input_processing_metrics"]
    if "clock_sync" in phase_record:
        perf_metrics["clock_sync"] = phase_record["clock_sync"]
    if "local_durations_ms" in phase_record:
        perf_metrics["local_durations_ms"] = dict(phase_record["local_durations_ms"])

    timing_metrics = dict(perf_metrics.get("timing_metrics", {}))
    if not timing_metrics.get("kv_cache_size"):
        timing_metrics.pop("kv_cache_size", None)
    # Drop the KV-transfer timestamps only when they were never populated. Keying
    # this off kv_cache_size instead discards timestamps that the Server-Timing
    # header transport carried successfully, because kv_cache_size is worker-local
    # and never reaches a header-derived record -- which zeroed the KV-transfer
    # span for every disaggregated request.
    #
    # Falsy rather than `is None` only for belt-and-braces: both producers already
    # yield None for an absent timestamp (_as_seconds maps <= 0 to None, and the
    # header path emits a field only when the header carried it), and a populated
    # timestamp is a steady-clock reading, so it is never 0.
    for name in ("kv_cache_transfer_start", "kv_cache_transfer_end"):
        if not timing_metrics.get(name):
            timing_metrics.pop(name, None)
    perf_metrics["timing_metrics"] = timing_metrics

    kv_cache_metrics = dict(perf_metrics.get("kv_cache_metrics", {}))
    kv_cache_metrics.pop("kv_cache_hit_rate", None)
    if kv_cache_metrics:
        perf_metrics["kv_cache_metrics"] = kv_cache_metrics
    return perf_metrics


def _jsonl_worker_metrics(
    record: Dict[str, Any], phase_record: Dict[str, Any]
) -> WorkerPerfMetrics:
    request_id = record["request_id"]
    try:
        request_id = int(request_id)
    except (TypeError, ValueError):
        pass
    worker_metrics: WorkerPerfMetrics = {
        "request_id": request_id,
        "perf_metrics": _jsonl_perf_metrics(phase_record),
    }
    if record.get("ctx_request_id") is not None:
        worker_metrics["ctx_request_id"] = record["ctx_request_id"]
    if phase_record.get("time_breakdown_metrics") is not None:
        worker_metrics["time_breakdown_metrics"] = phase_record["time_breakdown_metrics"]
    return worker_metrics


def _jsonl_record(record: Dict[str, Any]) -> PerfMetricsRecord:
    phases = record.get("phases", {})
    if "disagg" not in phases:
        worker_metrics = _jsonl_worker_metrics(record, phases["server"])
        jsonl_record: WorkerPerfMetricsRecord = {
            **worker_metrics,
            "status": record.get("status", "complete"),
        }
        if record.get("disagg_request_id") is not None:
            jsonl_record["disagg_request_id"] = record["disagg_request_id"]
        return jsonl_record

    disagg_phase = phases["disagg"]
    disagg_timing = disagg_phase["timing_metrics"]
    disagg_record: DisaggPerfMetricsRecord = {
        "ctx_server": disagg_phase["ctx_server"],
        "gen_server": disagg_phase["gen_server"],
        "disagg_server_arrival_time": disagg_timing["server_arrival_time"],
        "disagg_ctx_dispatch_time": disagg_timing["ctx_dispatch_time"],
        "disagg_server_first_token_time": disagg_timing["server_first_token_time"],
        "status": record.get("status", "complete"),
    }
    for phase, field in (
        ("ctx", "ctx_perf_metrics"),
        ("gen", "gen_perf_metrics"),
    ):
        phase_record = phases.get(phase)
        if phase_record:
            worker_record = {
                "request_id": phase_record.get("request_id", record["request_id"]),
                "ctx_request_id": phase_record.get("ctx_request_id"),
            }
            worker_metrics = _jsonl_worker_metrics(worker_record, phase_record)
            if field == "ctx_perf_metrics":
                disagg_record["ctx_perf_metrics"] = worker_metrics
            else:
                disagg_record["gen_perf_metrics"] = worker_metrics
    if record.get("disagg_request_id") is not None:
        disagg_record["disagg_request_id"] = record["disagg_request_id"]
    return disagg_record


class PerfMetricsJsonlWriter(JsonlRecordWriter):
    """Best-effort bounded JSONL writer shared by both serving apps.

    One ``perf_metrics-<server_kind>-<hostname>-<pid>-<timestamp>.jsonl`` file per server
    process, each completed request record written in the :mod:`_perf_metrics_schema` shape.
    """

    # ``_jsonl_record`` raises KeyError for a record without the phases the schema needs.
    malformed_record_errors = (KeyError, *JsonlRecordWriter.malformed_record_errors)

    def __init__(self, output_dir: Optional[str], server_kind: str):
        super().__init__(
            output_dir,
            file_prefix=f"perf_metrics-{server_kind}",
            subject="performance metrics",
            queue_size=_WRITER_QUEUE_SIZE,
            batch_size=_WRITER_BATCH_SIZE,
            shutdown_timeout=_WRITER_SHUTDOWN_TIMEOUT_SECONDS,
        )

    def _serialize(self, record: Dict[str, Any]) -> str:
        return super()._serialize(_jsonl_record(record))


def build_metrics_sse_event(headers: Dict[str, str]) -> bytes:
    headers = _limit_metrics_headers(headers)
    if not headers:
        return b""
    payload = json.dumps(headers, separators=(",", ":"))
    return (f"event: {SSE_METRICS_EVENT}\ndata: {payload}\n\n").encode()


@contextmanager
def _input_processing_context(
    state: dict[str, Any],
    observer: Callable[[str, float, str | None], None] | None = None,
) -> Iterator[None]:
    """Keep input timings local to one HTTP request or background batch item."""
    input_metrics: dict[str, float] = {}
    state["input_processing_metrics"] = input_metrics
    input_lock = threading.Lock()

    def observe_input(stage: str, seconds: float, modality: str | None) -> None:
        name = f"media_{stage}_{modality}" if modality is not None else stage
        # Concurrent media decode workers share this bounded request record.
        with input_lock:
            input_metrics[name] = input_metrics.get(name, 0.0) + seconds
        if observer is not None:
            observer(stage, seconds, modality)

    token = _input_processing_observer.set(observe_input)
    try:
        yield
    finally:
        _input_processing_observer.reset(token)
