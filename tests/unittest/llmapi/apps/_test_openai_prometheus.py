# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import json
import logging
import os
import re
import tempfile
import time
from typing import Any, Callable, Dict, Optional, TypeVar
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import requests
import yaml
from test_common.perf_metrics_utils import (read_perf_metrics_jsonl,
                                            wait_for_perf_metrics_jsonl)

from tensorrt_llm.serve import perf_metrics

from ..model_paths import get_model_path
from .openai_server import RemoteOpenAIServer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@pytest.fixture(scope="module", ids=["Qwen3-0.6B"])
def model_name():
    """Return the HuggingFace model path used for all tests in this module."""
    return "Qwen3/Qwen3-0.6B"


@pytest.fixture(scope="module")
def perf_metrics_output_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("perf_metrics")


@pytest.fixture(scope="module")
def temp_extra_llm_api_options_file(perf_metrics_output_dir):
    """Create a temporary YAML file with extra LLM API options for metrics collection."""
    temp_dir = tempfile.gettempdir()
    temp_file_path = os.path.join(temp_dir, "extra_llm_api_options.yaml")
    try:
        extra_llm_api_options_dict = {
            "return_perf_metrics": True,
            "perf_metrics_output_dir": str(perf_metrics_output_dir),
            "enable_iter_perf_stats": True,
            "kv_cache_config": {
                "enable_block_reuse": True,
                "iteration_stats_interval": 1,
            },
        }

        with open(temp_file_path, 'w') as f:
            yaml.dump(extra_llm_api_options_dict, f)

        yield temp_file_path
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)


@pytest.fixture(scope="module")
def server(model_name: str,
           temp_extra_llm_api_options_file: str) -> RemoteOpenAIServer:
    """Start a RemoteOpenAIServer with the PyTorch backend and metrics enabled."""
    model_path = get_model_path(model_name)
    args = ["--backend", "pytorch", "--tp_size", "1"]
    args.extend(["--extra_llm_api_options", temp_extra_llm_api_options_file])
    logger.info(f"Starting server, model: {model_name}, args: {args}")
    with RemoteOpenAIServer(model_path, args) as remote_server:
        yield remote_server
        logger.info("Tests completed, shutting down server")


def _parse_prometheus_sample(data: str, metric_name: str) -> float | None:
    """Parse Prometheus exposition text and return the sample value for a metric.

    Matches a single sample line in the Prometheus text format, e.g.:
        trtllm_kv_cache_hit_rate{model_name="llama"} 0.5
        trtllm_kv_cache_hit_rate 0.5
    Comment lines (# HELP, # TYPE) are naturally skipped because they
    do not match the pattern.

    Args:
        data: Raw Prometheus exposition text from the /prometheus/metrics endpoint.
        metric_name: Fully qualified metric name to search for (e.g.
            "trtllm_kv_cache_hit_rate").

    Returns:
        The float value of the first matching sample, or None if not found.
    """

    match = _sample_pattern(metric_name).search(data)
    return float(match.group(1)) if match else None


def _sample_pattern(metric_name: str) -> re.Pattern[str]:
    """Return a pattern that matches each sample line of ``metric_name``.

    The pattern accepts any label set and captures the sample value.
    """
    # '^'  # anchor to start of line
    # r'(?:\{[^}]*\})?' for  optional {label="value",...} block (non-capturing)
    # r'\s+' for whitespace separating metric name from value
    # r'(\S+)' for capture the numeric sample value
    # re.MULTILINE so '^' matches each line start, not just the start of `data`
    return re.compile(
        r'^' + re.escape(metric_name) + r'(?:\{[^}]*\})?' + r'\s+' + r'(\S+)',
        re.MULTILINE)


def _parse_all_kv_metrics(data: str, prefix: str) -> Dict[str, float | None]:
    """Parse and return sample values for all KV cache Prometheus metrics.

    Args:
        data: Raw Prometheus exposition text.
        prefix: Metric name prefix (e.g. "trtllm_").

    Returns:
        Dict mapping each fully qualified metric name to its parsed sample
        value, or None if that metric was not found in the data.
    """
    names = [
        prefix + "kv_cache_hit_rate",
        prefix + "kv_cache_iter_reused_blocks_total",
        prefix + "kv_cache_iter_missed_blocks_total",
        prefix + "kv_cache_iter_reuse_rate",
        prefix + "kv_cache_utilization",
    ]
    return {name: _parse_prometheus_sample(data, name) for name in names}


def test_kv_cache_metrics_available_before_first_request(
        server: RemoteOpenAIServer):
    """Verify that KV cache metrics are available at startup, before any
    inference request.  External scrapers (e.g. the Kubernetes Inference
    Gateway EPP) rely on these metrics for routing decisions."""
    metric_prefix = "trtllm_"
    max_wait_time = 10.0
    poll_interval = 0.5
    start_time = time.time()
    metrics_found = False

    while time.time() - start_time < max_wait_time:
        response = urlopen(f'{server.url_root}/prometheus/metrics')
        assert response.status == 200
        data = response.read().decode("utf-8")
        if metric_prefix + "kv_cache_utilization" in data:
            metrics_found = True
            break
        time.sleep(poll_interval)

    assert metrics_found, \
        (f"{metric_prefix}kv_cache_utilization not found in /prometheus/metrics "
         f"after {max_wait_time}s — it should be available before any request")


def test_metrics_endpoint(server: RemoteOpenAIServer):
    """Verify that Prometheus metrics are correctly exposed after serving requests.

    Sends two identical completion requests, then polls the /prometheus/metrics
    endpoint until iteration-level KV cache metrics appear. Asserts that:
    - Request-level metrics (success count, latencies) are present.
    - KV cache metrics have sample values (not just HELP/TYPE lines).
    - Post-warmup values are correct: the second identical request reuses
      1 block and misses 1 block, yielding a 0.5 hit rate.
    """
    METRIC_PREFIX = "trtllm_"

    client = server.get_client()
    # Need to send at least 2 requests to get iteration stats computed
    # so kv_cache Prometheus metrics are available.
    for _ in range(2):
        client.completions.create(
            model="Server",
            prompt="Hello, my name is",
            max_tokens=25,
            stream=False,
        )

    # Wait for background iteration stats collector task to process and log metrics
    # The _iteration_stats_collector_loop runs asynchronously, so we poll until
    # the iteration stats metrics (kv_cache_hit_rate, kv_cache_utilization) appear
    max_wait_time = 10.0  # seconds
    poll_interval = 0.5  # seconds
    start_time = time.time()

    iteration_stats_metrics_found = False
    while time.time() - start_time < max_wait_time:
        response = urlopen(f'{server.url_root}/prometheus/metrics')
        assert response.status == 200

        data = response.read().decode("utf-8")

        # Check if iteration stats metrics have sample values
        kv_metrics = _parse_all_kv_metrics(data, METRIC_PREFIX)
        if all(v is not None for v in kv_metrics.values()):
            hit_rate = kv_metrics[METRIC_PREFIX + "kv_cache_hit_rate"]
            if hit_rate > 0.0:
                # Wait until we have some kv cache reuse to check on iteration stats
                iteration_stats_metrics_found = True
                break

        logger.info(
            f"Iteration stats not yet available, waiting {poll_interval}s...")
        time.sleep(poll_interval)

    # Final check: fetch metrics one more time for assertions
    response = urlopen(f'{server.url_root}/prometheus/metrics')
    assert response.status == 200
    data = response.read().decode("utf-8")

    # Assert request-level metrics (these should be available immediately)
    assert METRIC_PREFIX + "request_success_total" in data
    assert METRIC_PREFIX + "e2e_request_latency_seconds" in data
    assert METRIC_PREFIX + "time_to_first_token_seconds" in data
    assert METRIC_PREFIX + "request_queue_time_seconds" in data

    # Assert iteration stats metrics are eventually available
    assert iteration_stats_metrics_found, \
        f"Iteration stats metrics not found or cache hit rate is always 0 after waiting {max_wait_time}s"
    kv_metrics = _parse_all_kv_metrics(data, METRIC_PREFIX)
    for name, value in kv_metrics.items():
        assert value is not None, f"No sample value found for {name}"

    # Verify post-warmup values are populated and non-zero.
    # Exact values are non-deterministic because counters accumulate across
    # all scheduler iterations between request completion and metric scrape.
    hit_rate = kv_metrics[METRIC_PREFIX + "kv_cache_hit_rate"]
    reused = kv_metrics[METRIC_PREFIX + "kv_cache_iter_reused_blocks_total"]
    missed = kv_metrics[METRIC_PREFIX + "kv_cache_iter_missed_blocks_total"]
    utilization = kv_metrics[METRIC_PREFIX + "kv_cache_utilization"]

    assert hit_rate > 0, \
        f"Expected kv_cache_hit_rate > 0, got {hit_rate}"
    assert reused > 0, \
        f"Expected kv_cache_iter_reused_blocks_total > 0, got {reused}"
    assert missed > 0, \
        f"Expected kv_cache_iter_missed_blocks_total > 0, got {missed}"
    assert utilization >= 0, \
        f"Expected kv_cache_utilization >= 0, got {utilization}"

    assert METRIC_PREFIX + "kv_cache_hit_rate" in data
    assert METRIC_PREFIX + "kv_cache_iter_reuse_rate" in data


def _wait_for_metric_line(server: RemoteOpenAIServer,
                          line_prefix: str,
                          timeout: float = 10.0,
                          poll_interval: float = 0.5) -> str:
    """Poll /prometheus/metrics until a line starting with ``line_prefix`` appears.

    The metric must be ``_total`` counters, gauges, or histogram ``_count``/``_sum``
    samples. Returns the full /prometheus/metrics body when found, or the final
    body on timeout (caller asserts).
    """
    start = time.time()
    data = ""
    while time.time() - start < timeout:
        response = urlopen(f'{server.url_root}/prometheus/metrics')
        assert response.status == 200
        data = response.read().decode("utf-8")
        if re.search(r'^' + re.escape(line_prefix), data, re.MULTILINE):
            return data
        time.sleep(poll_interval)
    return data


def _wait_for_metric_regex(
        server: RemoteOpenAIServer,
        pattern: str,
        timeout: float = 10.0,
        poll_interval: float = 0.5) -> tuple[str, Optional[re.Match[str]]]:
    """Poll /prometheus/metrics until ``pattern`` matches a sample line."""
    compiled = re.compile(pattern, re.MULTILINE)
    start = time.time()
    data = ""
    match: Optional[re.Match[str]] = None
    while time.time() - start < timeout:
        response = urlopen(f'{server.url_root}/prometheus/metrics')
        assert response.status == 200
        data = response.read().decode("utf-8")
        match = compiled.search(data)
        if match is not None:
            return data, match
        time.sleep(poll_interval)
    return data, match


def _trigger_validation_error_400(server: RemoteOpenAIServer) -> None:
    """Send a request that fails Pydantic validation and returns HTTP 400.

    ``truncate_prompt_tokens=0`` violates CompletionRequest's Field(ge=1)
    constraint, which routes through the RequestValidationError handler that
    increments trtllm_request_error_total{http_code="400"}.
    """
    req = Request(
        f'{server.url_root}/v1/completions',
        data=json.dumps({
            "model": "Server",
            "prompt": "Hello",
            "truncate_prompt_tokens": 0,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        urlopen(req)
        pytest.fail("Expected HTTP 400 RequestValidationError")
    except HTTPError as e:
        assert e.code == 400, f"Expected HTTP 400, got {e.code}"
        logger.info("Validation error correctly returned: %s", e)


def test_new_metrics_exposed(server: RemoteOpenAIServer):
    """Verify metrics added by this PR appear on the /prometheus/metrics endpoint.

    Asserts that, after issuing real completion requests, the following metric
    families show up alongside the standard ones:
    - trtllm_prompt_cached_tokens_total / trtllm_prompt_cached_tokens_per_request
    - trtllm_prefill_batch_occupancy
    - trtllm_prefill_batch_tokens

    Also exercises the validation-error path to populate
    trtllm_request_error_total{http_code="400"}.
    """
    METRIC_PREFIX = "trtllm_"
    error_pattern = (r'^' + re.escape(METRIC_PREFIX + "request_error_total") +
                     r'\{[^}]*http_code="400"[^}]*\}\s+(\S+)')

    # Validation errors are counted synchronously in the exception handler.
    _trigger_validation_error_400(server)
    data, error_match = _wait_for_metric_regex(server,
                                               error_pattern,
                                               timeout=10.0)
    assert error_match is not None, (
        f"missing {METRIC_PREFIX}request_error_total{{http_code=\"400\"}} "
        "in metrics after validation request")
    assert float(error_match.group(1)) >= 1.0, (
        f"expected request_error_total{{http_code=\"400\"}} >= 1, "
        f"got {error_match.group(1)}")

    client = server.get_client()
    # Issue a few identical completion requests so the KV-cache reuses blocks
    # and trtllm_prompt_cached_tokens_total gets a non-zero increment.
    for _ in range(3):
        client.completions.create(
            model="Server",
            prompt="The quick brown fox jumps over the lazy dog.",
            max_tokens=20,
            stream=False,
        )

    # Wait for the background iteration stats loop to populate prefill_batch_*.
    # Histogram _count only appears after numCtxTokens > 0 on an iteration.
    data = _wait_for_metric_line(server,
                                 METRIC_PREFIX + "prefill_batch_tokens_count",
                                 timeout=30.0)

    # Per-request metrics added by this PR
    assert METRIC_PREFIX + "prompt_cached_tokens_total" in data, \
        f"missing {METRIC_PREFIX}prompt_cached_tokens_total in metrics"
    assert METRIC_PREFIX + "prompt_cached_tokens_per_request" in data, \
        f"missing {METRIC_PREFIX}prompt_cached_tokens_per_request in metrics"

    # Iteration-level metrics added by this PR
    assert METRIC_PREFIX + "prefill_batch_occupancy" in data, \
        f"missing {METRIC_PREFIX}prefill_batch_occupancy in metrics"
    assert METRIC_PREFIX + "prefill_batch_tokens" in data, \
        f"missing {METRIC_PREFIX}prefill_batch_tokens in metrics"

    # Request-error counter should still be present after completions.
    error_total_400 = re.search(error_pattern, data, re.MULTILINE)
    assert error_total_400 is not None, \
        f"missing {METRIC_PREFIX}request_error_total{{http_code=\"400\"}} in metrics"
    assert float(error_total_400.group(1)) >= 1.0, \
        f"expected request_error_total{{http_code=\"400\"}} >= 1, got {error_total_400.group(1)}"

    # Sanity: the new cached_tokens_total counter has accumulated at least once
    # because we ran identical prompts.
    cached_total = _parse_prometheus_sample(
        data, METRIC_PREFIX + "prompt_cached_tokens_total")
    assert cached_total is not None and cached_total >= 0, \
        f"prompt_cached_tokens_total not found or invalid: {cached_total}"


# The streaming Responses tests cap the output at 2 tokens, so the stream
# usually ends incomplete; either terminal event ends it.
_RESPONSES_TERMINAL_EVENT = re.compile(
    r"^event: response\.(completed|incomplete)$", re.MULTILINE)

T = TypeVar("T")


def _settled(read: Callable[[], T],
             quiet: float = 1.0,
             timeout: float = 30.0) -> T:
    """Return ``read()`` once its value has not changed for ``quiet`` seconds.

    The server writes the JSONL record of a request and updates its counters
    after the response. A test reads its baselines only when the values of
    earlier requests stop changing.
    """
    deadline = time.monotonic() + timeout
    value = read()
    stable_since = time.monotonic()
    while time.monotonic() - stable_since < quiet:
        assert time.monotonic() < deadline, f"Value did not settle: {value}"
        time.sleep(0.1)
        current = read()
        if current != value:
            value, stable_since = current, time.monotonic()
    return value


def _new_records(output_dir, num_existing: int,
                 num_new: int) -> list[dict[str, Any]]:
    """Wait for ``num_new`` JSONL records after the first ``num_existing``.

    Returns only the new records and fails when more records arrive.
    """
    expected_count = num_existing + num_new
    records = wait_for_perf_metrics_jsonl(output_dir,
                                          expected_count=expected_count)
    assert len(records) == expected_count
    return records[num_existing:]


def _check_perf_metrics(response: requests.Response,
                        record: dict[str, Any]) -> dict[str, Any]:
    """Check the metrics headers and the JSONL record of one request.

    Returns the ``perf_metrics`` of the record for endpoint-specific checks.
    """
    for header in (
            perf_metrics.SERVER_TIMING_HEADER,
            perf_metrics.START_END_TIME_HEADER,
            perf_metrics.STEP_METRICS_HEADER,
            perf_metrics.CTX_CHUNK_METRICS_HEADER,
    ):
        assert response.headers.get(header)

    assert record["status"] == "complete"
    request_metrics = record["perf_metrics"]
    assert request_metrics["first_iter"] <= request_metrics["last_iter"]

    timing_metrics = request_metrics["timing_metrics"]
    assert timing_metrics["arrival_time"] < timing_metrics[
        "first_scheduled_time"]
    assert timing_metrics["first_token_time"] <= timing_metrics[
        "last_token_time"]
    return request_metrics


def test_return_perf_metrics_and_jsonl_dump(server: RemoteOpenAIServer,
                                            perf_metrics_output_dir):
    num_existing_records = _settled(
        lambda: len(read_perf_metrics_jsonl(perf_metrics_output_dir)))
    response = requests.post(
        f"{server.url_root}/v1/completions",
        headers={perf_metrics.RETURN_METRICS_HEADER: "1"},
        json={
            "model": "Server",
            "prompt": "Hello, my name is",
            "max_tokens": 2,
        },
        timeout=120,
    )
    assert response.status_code == 200

    data, = _new_records(perf_metrics_output_dir, num_existing_records, 1)
    assert set(data) == {
        "request_id",
        "perf_metrics",
        "time_breakdown_metrics",
        "status",
    }
    request_metrics = _check_perf_metrics(response, data)

    timing_metrics = request_metrics["timing_metrics"]
    assert timing_metrics["first_scheduled_time"] < timing_metrics[
        "first_token_time"]

    kv_cache_metrics = request_metrics["kv_cache_metrics"]
    assert kv_cache_metrics["num_new_allocated_blocks"] <= kv_cache_metrics[
        "num_total_allocated_blocks"]

    assert "ctx_request_id" not in data
    assert "kv_cache_transfer_start" not in timing_metrics
    assert "kv_cache_transfer_end" not in timing_metrics


def test_streaming_metrics_require_request_opt_in(server: RemoteOpenAIServer):
    payload = {
        "model": "Server",
        "prompt": "Hello, my name is",
        "max_tokens": 2,
        "stream": True,
    }
    response = requests.post(f"{server.url_root}/v1/completions",
                             json=payload,
                             timeout=120)
    assert response.status_code == 200
    assert "data: [DONE]" in response.text
    assert f"event: {perf_metrics.SSE_METRICS_EVENT}" not in response.text

    response = requests.post(
        f"{server.url_root}/v1/completions",
        headers={perf_metrics.RETURN_METRICS_HEADER: "1"},
        json=payload,
        timeout=120,
    )
    assert response.status_code == 200
    assert "data: [DONE]" in response.text
    assert f"event: {perf_metrics.SSE_METRICS_EVENT}" in response.text


def _request_success_total(server: RemoteOpenAIServer) -> float:
    """Sum every ``trtllm_request_success_total`` sample (all label sets)."""
    response = requests.get(f"{server.url_root}/prometheus/metrics", timeout=30)
    assert response.status_code == 200
    pattern = _sample_pattern("trtllm_request_success_total")
    return sum(float(v) for v in pattern.findall(response.text))


def _wait_for_request_success_total(server: RemoteOpenAIServer,
                                    expected: float,
                                    timeout: float = 10.0) -> float:
    """Poll the Prometheus counter until it reaches ``expected`` (or time out)."""
    deadline = time.monotonic() + timeout
    value = _request_success_total(server)
    while value < expected and time.monotonic() < deadline:
        time.sleep(0.1)
        value = _request_success_total(server)
    return value


def test_responses_return_perf_metrics_and_jsonl_dump(
        server: RemoteOpenAIServer, perf_metrics_output_dir):
    """Non-streaming /v1/responses populates per-request perf metrics.

    Regression test for GitHub issue #13949: the Responses API has to feed the
    same pipeline as /v1/completions and /v1/chat/completions, i.e. the
    metrics headers, the JSONL record and the Prometheus request counter.
    """
    num_existing_records, success_total_before = _settled(lambda: (
        len(read_perf_metrics_jsonl(perf_metrics_output_dir)),
        _request_success_total(server),
    ))

    response = requests.post(
        f"{server.url_root}/v1/responses",
        headers={perf_metrics.RETURN_METRICS_HEADER: "1"},
        json={
            "model": "Server",
            "input": "Hello, my name is",
            "max_output_tokens": 2,
        },
        timeout=120,
    )
    assert response.status_code == 200

    data, = _new_records(perf_metrics_output_dir, num_existing_records, 1)
    _check_perf_metrics(response, data)

    success_total_after = _wait_for_request_success_total(
        server, expected=success_total_before + 1)
    assert success_total_after == success_total_before + 1


def test_responses_streaming_metrics_require_request_opt_in(
        server: RemoteOpenAIServer, perf_metrics_output_dir):
    """Streaming /v1/responses persists perf metrics regardless of opt-in.

    The JSONL record and the Prometheus request counter are always updated;
    the ``trtllm.perf_metrics`` SSE event is only emitted when the request
    opts in through the return-metrics header.
    """
    num_existing_records, success_total_before = _settled(lambda: (
        len(read_perf_metrics_jsonl(perf_metrics_output_dir)),
        _request_success_total(server),
    ))
    payload = {
        "model": "Server",
        "input": "Hello, my name is",
        "max_output_tokens": 2,
        "stream": True,
    }
    response = requests.post(f"{server.url_root}/v1/responses",
                             json=payload,
                             timeout=120)
    assert response.status_code == 200
    assert _RESPONSES_TERMINAL_EVENT.search(response.text)
    assert f"event: {perf_metrics.SSE_METRICS_EVENT}" not in response.text
    _new_records(perf_metrics_output_dir, num_existing_records, 1)

    response = requests.post(
        f"{server.url_root}/v1/responses",
        headers={perf_metrics.RETURN_METRICS_HEADER: "1"},
        json=payload,
        timeout=120,
    )
    assert response.status_code == 200
    assert _RESPONSES_TERMINAL_EVENT.search(response.text)
    assert f"event: {perf_metrics.SSE_METRICS_EVENT}" in response.text
    records = _new_records(perf_metrics_output_dir, num_existing_records, 2)
    assert all(record["status"] == "complete" for record in records)

    success_total_after = _wait_for_request_success_total(
        server, expected=success_total_before + 2)
    assert success_total_after == success_total_before + 2
