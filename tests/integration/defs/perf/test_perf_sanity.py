# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""TensorRT LLM perf sanity tests."""

import copy
import fcntl
import glob
import http.client
import ipaddress
import json
import math
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, NamedTuple, Optional, Tuple

import psutil
import pytest
import yaml
from test_common.error_utils import report_error
from test_common.http_utils import fail_if_proc_died, wait_for_endpoint_ready
from test_common.perf_sanity_matching import get_test_case_match_keys

from defs.common import wait_for_reported_addr
from defs.trt_test_alternative import print_info, print_warning
from tensorrt_llm._torch.disaggregation.native.utils import get_local_ip

from ..conftest import get_device_count, get_llm_root, llm_models_root
from ._model_paths import MODEL_PATH_DICT
from .perf_regression_utils import _percentile, get_job_info, process_and_upload_test_results
from .time_breakdown_metrics import ALL_METRICS as TIME_BREAKDOWN_METRIC_NAMES
from .time_breakdown_metrics import COMPLETION_STABLE_SECONDS as _TB_SETTLE_SECONDS
from .time_breakdown_metrics import COMPLETION_TIMEOUT_SECONDS as _TB_SETTLE_TIMEOUT
from .time_breakdown_metrics import MODE_GROUPS as TIME_BREAKDOWN_MODE_GROUPS
from .time_breakdown_metrics import STATS as TIME_BREAKDOWN_STATS
from .time_breakdown_metrics import (
    compute_time_breakdown_metrics,
    format_metric_log_lines,
    wait_for_perf_metrics_files,
)
from .warmup_pass import (
    build_warmup_pass_cmd,
    count_failed_requests,
    send_warmup_pass,
    warmup_pass_applies,
    warmup_pass_enabled,
    warmup_pass_plan,
)

SUPPORTED_GPU_MAPPING = {
    "GB200": "gb200",
    "GB300": "gb300",
    "B200": "b200",
    "B300": "b300",
    "H200": "h200",
    "VR200": "vr200",
}

# Pre-production boards report the placeholder product name "NVIDIA Graphics
# Device", so they are identified by (compute capability, host CPU) instead.
PLACEHOLDER_GPU_NAME = "Graphics Device"
PLACEHOLDER_GPU_MAPPING = {
    ("10.7", "x86_64"): "gr100",
}

# benchmark_client value selecting the AgentX trace-replay client
# (agentx_client.py). Any other non-empty value is rejected at parse time.
AGENTX_BENCHMARK_CLIENT = "agentx"

# Modes whose measured client sends benchmark_serving's single un-measured test
# request (it omits --no-test-input). Unrelated to the connection warmup
# (DisaggTestCmds._run_connection_warmup) and to the warmup pass (warmup_pass.py).
WARMUP_BENCHMARK_MODES = ("e2e", "ctx_only")


def wants_warmup(benchmark_mode: str) -> bool:
    return benchmark_mode in WARMUP_BENCHMARK_MODES


GEN_ONLY_NO_CONTEXT_MODE = "gen_only_no_context"

DISAGG_BENCHMARK_MODES = ("e2e", "gen_only")

AGGREGATED_DISAGG_YAML_MODES = ("ctx_only", GEN_ONLY_NO_CONTEXT_MODE)

DISAGG_CONFIG_MODES = DISAGG_BENCHMARK_MODES + AGGREGATED_DISAGG_YAML_MODES

GEN_ONLY_MODES = ("gen_only", GEN_ONLY_NO_CONTEXT_MODE)

GEN_ONLY_NO_CONTEXT_RUNTIME = "gen_only_no_context_server"
GEN_ONLY_NO_CONTEXT_ENV = "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY"

DISAGG_CONFIG_RUNTIMES = ("multi_node_disagg_server", GEN_ONLY_NO_CONTEXT_RUNTIME)


def is_gen_only_no_context(benchmark_mode: Optional[str], config: Optional[dict]) -> bool:
    """Return True when this case must run with zero context workers."""
    if benchmark_mode == GEN_ONLY_NO_CONTEXT_MODE:
        return True
    if benchmark_mode != "gen_only":
        return False
    benchmark = (config or {}).get("benchmark") or {}
    return GEN_ONLY_NO_CONTEXT_MODE in str(benchmark.get("mode", ""))


def gen_only_no_context_server_counts() -> Tuple[int, int]:
    """The (num_ctx_servers, num_gen_servers) this mode launches, always (0, 1)."""
    return 0, 1


def disagg_server_num_workers(server_config_extra: Optional[dict]) -> int:
    """Number of worker processes server_config_extra asks the disagg server for.

    Above 1, trtllm-serve starts a fleet: that many SO_REUSEPORT workers on one
    public port, delegating to a coordinator that listens on a second port. It
    refuses port 0 and --report_addr for a fleet.
    """
    return int((server_config_extra or {}).get("num_workers", 1) or 1)


# DISAGG_SERVING_TYPE of the single MPI step that hosts every context server of
# a DWDP case. Its ranks publish hostname files as CTX_<rank>.txt, so readers
# keyed on the "CTX" prefix see one file per context server as usual.
DWDP_CTX_SERVING_TYPE = "CTX_MPI"
# jenkins/scripts/perf/disaggregated/dwdp_ctx_rank.sh hides each MPI/Slurm
# variable of a DWDP ctx task from pytest under this prefix, so pytest's own
# MPI init cannot claim the rank meant for its trtllm-serve child.
DWDP_SAVED_ENV_PREFIX = "TLLM_DWDP_SAVED_"


def dwdp_saved_env(environ: Dict[str, str]) -> Dict[str, str]:
    """The MPI/Slurm variables dwdp_ctx_rank.sh saved, under their real names."""
    return {
        key[len(DWDP_SAVED_ENV_PREFIX) :]: value
        for key, value in environ.items()
        if key.startswith(DWDP_SAVED_ENV_PREFIX)
    }


def dwdp_ctx_size(worker_config: dict) -> int:
    """DWDP group size of the context side, or 0 when it does not use DWDP.

    jenkins/scripts/perf/benchmark_utils.py:dwdp_ctx_size validates the same
    field when the launch script is generated; this side only reads it.
    """
    ctx_config = (worker_config or {}).get("ctx", {}) or {}
    dwdp_size = int((ctx_config.get("dwdp_config") or {}).get("dwdp_size", 1) or 1)
    return dwdp_size if dwdp_size > 1 else 0


BENCH_SERVING_REPO = "https://github.com/kedarpotdar-nv/bench_serving.git"
BENCH_SERVING_COMMIT = "f3ea022a5780de5d0babc5fffa53634e2023d28f"
BENCH_SERVING_DIR = "/tmp/bench_serving"


def ensure_bench_serving_repo() -> str:
    """Clone bench_serving repo if not already present. Returns path to benchmark_serving.py.

    Uses a file lock to avoid race conditions when multiple ranks within the
    same container simultaneously attempt to clone the repository.
    """
    bench_script = os.path.join(BENCH_SERVING_DIR, "benchmark_serving.py")
    lock_file = BENCH_SERVING_DIR + ".lock"

    with open(lock_file, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            if not os.path.exists(bench_script):
                if os.path.exists(BENCH_SERVING_DIR):
                    shutil.rmtree(BENCH_SERVING_DIR)
                subprocess.check_call(
                    ["git", "clone", "--depth", "1", BENCH_SERVING_REPO, BENCH_SERVING_DIR]
                )
                subprocess.check_call(
                    [
                        "git",
                        "-C",
                        BENCH_SERVING_DIR,
                        "fetch",
                        "--depth",
                        "1",
                        "origin",
                        BENCH_SERVING_COMMIT,
                    ]
                )
                subprocess.check_call(
                    ["git", "-C", BENCH_SERVING_DIR, "checkout", BENCH_SERVING_COMMIT]
                )
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)

    return bench_script


DEFAULT_TIMEOUT = 10800
# Defaults for the server *ready* wait, separate from the whole-test timeout:
# a server that is not healthy after this long is not going to be, and failing
# here (with server-log tails, see wait_for_endpoint_ready) instead of at the
# per-test pytest kill both saves GPU-hours and leaves a classifiable failure
# in the CI log. The disagg bound is larger because its /health only answers
# once EVERY ctx/gen worker has finished model load + autotune + warmup.
# 1800 proved too tight for the largest agg cases: gb300 DeepSeek-V4-Pro
# ctx_only (con4301) needs ~2000s of model load + autotune before /health
# answers, so it failed readiness while the server was still coming up
# (nvbugs/6517846). Raised to match the disagg bound.
AGG_SERVER_READY_TIMEOUT = 3600
DISAGG_SERVER_READY_TIMEOUT = 3600
# GEN workers normally reap within seconds after benchmark_status is written.
# Keep this well below the whole-test timeout so a stuck multi-node srun cannot
# turn the optional log-flush synchronization into a pytest/Slurm cancellation.
GEN_LOG_SENTINEL_TIMEOUT = 120
# How long the perf_metrics JSONLs must hold still before the time_breakdown
# aggregation reads them, and the backstop for a writer that never settles. Only
# the GEN workers have a completion sentinel, so this is the ctx workers' and the
# disagg server's equivalent; see wait_for_perf_metrics_files. Named constants
# rather than call-site literals so a test can shorten the window.
PERF_METRICS_SETTLE_SECONDS = _TB_SETTLE_SECONDS
PERF_METRICS_SETTLE_TIMEOUT = _TB_SETTLE_TIMEOUT
# Connection warmup for disagg e2e lanes; see DisaggTestCmds._run_connection_warmup.
# Shape and count follow ucx_warmup_requests in
# examples/disaggregated/slurm/benchmark/{submit.py,run_benchmark.sh}.
CONNECTION_WARMUP_ISL = 100
CONNECTION_WARMUP_OSL = 10
CONNECTION_WARMUP_REQUESTS_PER_RANK_PAIR = 2
# A healthy warmup takes about a minute even on the largest lanes (768 requests to a
# cold 32-rank gen server finished in 42 s on oci-jhb), so reaching this bound means
# the servers are wedged.
CONNECTION_WARMUP_TIMEOUT = 600


def server_ready_timeout(default: int, mode: str) -> int:
    """Ready-wait bound for one serving mode ("AGG" or "DISAGG").

    Agg and disagg servers have very different init times (disagg's /health
    answers only after every ctx/gen worker is up), so each mode has its own
    override var, with the generic one as a shared fallback:
    TRTLLM_TEST_<mode>_SERVER_READY_TIMEOUT > TRTLLM_TEST_SERVER_READY_TIMEOUT
    > the built-in per-mode default.

    Read at call time (not import time) so the env vars can be adjusted per
    invocation, and parsed defensively so a malformed value cannot break
    pytest collection of this module.
    """
    for var in (
        f"TRTLLM_TEST_{mode.upper()}_SERVER_READY_TIMEOUT",
        "TRTLLM_TEST_SERVER_READY_TIMEOUT",
    ):
        raw = os.environ.get(var)
        if not raw:
            continue
        try:
            timeout = int(raw)
        except ValueError:
            timeout = 0
        if timeout > 0:
            return timeout
        print_info(f"Invalid {var}={raw!r}; ignoring it")
    return default


AGG_CONFIG_FOLDER = os.environ.get("AGG_CONFIG_FOLDER", "tests/scripts/perf-sanity/aggregated")
DISAGG_CONFIG_FOLDER = os.environ.get(
    "DISAGG_CONFIG_FOLDER", "tests/scripts/perf-sanity/disaggregated"
)

# Regex patterns for parsing benchmark output metrics
# Key is the metric name used in database (e.g., "mean_e2el", "seq_throughput")
PERF_METRIC_LOG_QUERIES = {
    "seq_throughput": re.compile(r"Request throughput \(req\/s\):\s+(-?[\d\.]+)"),
    "token_throughput": re.compile(r"Output token throughput \(tok\/s\):\s+(-?[\d\.]+)"),
    "total_token_throughput": re.compile(r"Total Token throughput \(tok\/s\):\s+(-?[\d\.]+)"),
    "user_throughput": re.compile(r"User throughput \(tok\/s\):\s+(-?[\d\.]+)"),
    "mean_ttft": re.compile(r"Mean TTFT \(ms\):\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)|N/A)[ \t]*$"),
    "median_ttft": re.compile(r"Median TTFT \(ms\):\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)|N/A)[ \t]*$"),
    "p99_ttft": re.compile(r"P99 TTFT \(ms\):\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)|N/A)[ \t]*$"),
    "mean_itl": re.compile(r"Mean ITL \(ms\):\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)|N/A)[ \t]*$"),
    "median_itl": re.compile(r"Median ITL \(ms\):\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)|N/A)[ \t]*$"),
    "p99_itl": re.compile(r"P99 ITL \(ms\):\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)|N/A)[ \t]*$"),
    "mean_tpot": re.compile(r"Mean TPOT \(ms\):\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)|N/A)[ \t]*$"),
    "median_tpot": re.compile(r"Median TPOT \(ms\):\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)|N/A)[ \t]*$"),
    "p99_tpot": re.compile(r"P99 TPOT \(ms\):\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)|N/A)[ \t]*$"),
    "mean_e2el": re.compile(r"Mean E2EL \(ms\):\s+(-?[\d\.]+)"),
    "median_e2el": re.compile(r"Median E2EL \(ms\):\s+(-?[\d\.]+)"),
    "p99_e2el": re.compile(r"P99 E2EL \(ms\):\s+(-?[\d\.]+)"),
}


# Spec-decoding-only metrics: parsed from benchmark output but only stored
# (and regression-checked) when the test runs with speculative decoding.
SPEC_DECODING_PERF_METRIC_LOG_QUERIES = {
    "al": re.compile(r"Mean Avg Decoded Tokens per Iter:\s+(-?[\d\.]+)"),
}

# E2E breakdown: a server config with `breakdown_configs` in place of `client_configs` runs no
# server and no client. The breakdown tool (python -m tensorrt_llm.tools.e2e_breakdown) builds the
# engine of the server config. The engine has dummy weights, unless the server config sets
# `load_format: auto` for a target that refuses them. It times one forward of the batch of each
# case, split into the segments that the breakdown module of the modeling_v2 target declares
# (E2E_BREAKDOWN_MODULES_DIR). It prints one line for each case and metric. Each metric is a
# time in ms:
# - the forward without probes, the probed forward and its probe overhead;
# - the model segments, the decoder layers and each module over all the layers;
# - for each layer kind: its mean layer, its slowest layer and the means of its modules.
# Each metric uploads as d_eb_<metric>.
# The tool reads data files in place of the data that it makes, when the environment of the tool
# (the test environment and `server_env_var`) sets the variables of E2E_BREAKDOWN_DATA_ENV:
# a checkpoint whose weights the engine loads, input files and KV cache files
# (tensorrt_llm/tools/e2e_breakdown/data_files.py). Each case row uploads their values.
E2E_BREAKDOWN_METRIC_LOG_QUERY = re.compile(
    r"^E2E Breakdown (?P<case>[A-Za-z0-9_.-]+) (?P<metric>[A-Za-z0-9_]+) \(ms\): "
    r"(?P<value>[-+0-9.eE]+)$"
)
# The breakdown modules of the modeling_v2 targets, <family>/<target>.py (--breakdown-dir).
E2E_BREAKDOWN_MODULES_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "e2e_breakdown"
)
# The database field of each environment variable of the data files; "" when it is not set.
E2E_BREAKDOWN_DATA_ENV = {
    "s_breakdown_checkpoint": "TLLM_E2E_BREAKDOWN_CHECKPOINT",
    "s_breakdown_inputs": "TLLM_E2E_BREAKDOWN_INPUTS",
    "s_breakdown_kv_cache": "TLLM_E2E_BREAKDOWN_KV_CACHE",
}
# Every case reports these.
E2E_BREAKDOWN_REQUIRED_METRICS = ("forward", "probed_forward")
# Only the unprobed forward can fail a build. The other metrics get baselines and diff lines, so
# that a regression of the forward shows the layers it lands in.
E2E_BREAKDOWN_REGRESSION_METRICS = ["d_eb_forward"]
# Uploaded, never compared: the probe overhead is the difference of two forwards and close to 0.
E2E_BREAKDOWN_UNCOMPARED_METRICS = ("d_eb_probe_overhead",)


def parse_e2e_breakdown_metrics(output: str) -> Dict[str, Dict[str, float]]:
    """``{case: {metric: ms}}`` from the breakdown tool's summary lines in ``output``."""
    metrics: Dict[str, Dict[str, float]] = {}
    for line in output.splitlines():
        match = E2E_BREAKDOWN_METRIC_LOG_QUERY.match(line.strip())
        if match:
            metrics.setdefault(match["case"], {})[match["metric"]] = float(match["value"])
    return metrics


# Gen-worker device-step-time metrics: appended to each trtllm-benchmark log by
# DisaggTestCmds.run_cmd after parsing gen_server_*.log, and forwarded to the
# database for every mode in DEVICE_STEP_TIME_MODES.
#
# The distribution is published, not just the mean, because the mean alone is
# not self-diagnosing: a single anomalous iteration can move it by >30% while
# the workload is unchanged (nvbugs 6627789), and the only way a reader can
# tell that from a real regression is to see the spread next to it. In gen_only
# the mean and median are both regression-gated (see GEN_ONLY_REGRESSION_METRICS)
# because they fail on different shapes of slowdown; std/p75/p99 are uploaded for
# diagnosis only. In every other mode all five are diagnostic -- see
# DEVICE_STEP_TIME_MODES.
#
# One statistic per line, and the leading words must stay mutually exclusive:
# parse_metrics_from_output breaks out of the regex loop on the first match per
# line, so a shared prefix would silently shadow whichever pattern lost the
# ordering race.
DEVICE_STEP_TIME_LOG_QUERIES = {
    "mean_gen_worker_per_iter_device_step_time": re.compile(
        r"Average Per Iter Device Step Time \(ms\):\s+(-?[\d\.]+)"
    ),
    "median_gen_worker_per_iter_device_step_time": re.compile(
        r"Median Per Iter Device Step Time \(ms\):\s+(-?[\d\.]+)"
    ),
    "std_gen_worker_per_iter_device_step_time": re.compile(
        r"Stdev Per Iter Device Step Time \(ms\):\s+(-?[\d\.]+)"
    ),
    "p75_gen_worker_per_iter_device_step_time": re.compile(
        r"P75 Per Iter Device Step Time \(ms\):\s+(-?[\d\.]+)"
    ),
    "p99_gen_worker_per_iter_device_step_time": re.compile(
        r"P99 Per Iter Device Step Time \(ms\):\s+(-?[\d\.]+)"
    ),
}

# Every gen-worker device-step-time metric, in log-line order. The mean is first
# because it is the one check_test_failure keys on.
#
# The `gen_worker` in the uploaded names is deliberate and frozen: these are live
# OpenSearch columns with baseline history, and renaming one would fork every
# gen_only series and discard its baselines. They describe the *gen worker*, which
# is what emits them, not the gen_only *mode*, which no longer has them to itself.
DEVICE_STEP_TIME_METRICS = (
    "mean_gen_worker_per_iter_device_step_time",
    "median_gen_worker_per_iter_device_step_time",
    "std_gen_worker_per_iter_device_step_time",
    "p75_gen_worker_per_iter_device_step_time",
    "p99_gen_worker_per_iter_device_step_time",
)

# The regression gate for disagg gen_only lanes. Mean and median are both gated
# because they fail on different shapes of slowdown: the mean catches a cost
# spread thinly across many iterations, the median catches a shift in the typical
# iteration while ignoring outliers. A real slowdown moves both; a single
# anomalous iteration moves only the mean, so the pair is self-diagnosing on the
# CI report itself. std/p75/p99 are uploaded for diagnosis but not gated.
#
# Every name here must also appear in MINIMIZE_METRICS (or MAXIMIZE_METRICS):
# check_regression only iterates those two lists, so a gated name absent from
# both is silently never checked.
#
# gen_only ONLY. The other modes in DEVICE_STEP_TIME_MODES upload the same five
# statistics but keep the default REGRESSION_METRICS (throughput), so for them
# these names get a baseline and an s_regression_info diff line and can never set
# b_is_regression. That asymmetry is the point: in gen_only the token-throughput
# numbers are dominated by KV-cache transfer and are not a useful signal, so
# device step time is all there is to gate on; in e2e throughput is meaningful and
# already gates, and device step time is there to attribute a regression rather
# than to declare one.
GEN_ONLY_REGRESSION_METRICS = (
    "d_mean_gen_worker_per_iter_device_step_time",
    "d_median_gen_worker_per_iter_device_step_time",
)

# Oldest ts_created (epoch ms, 2026-10-01T12:09:03Z) whose gen-worker device step
# time may enter a gen_only-mode baseline. From that moment on, the gen_only
# modes describe the expected steady-state num_generation_tokens bucket
# (expected_gen_only_ngen); rows created earlier describe the modal bucket
# instead. Where two buckets are near-tied -- a full-batch wave and a short tail
# wave, both ~420 iterations when concurrency / dp exceeds max_batch_size -- the
# two definitions publish values 3x apart for the same run, so an older row mixed
# into the 90-day history drags the P5 baseline down to the tail wave and flags
# every current run. e2e still describes the modal bucket, so its series is
# continuous and is not floored.
#
# TODO(2026-12-31): remove this floor and GEN_ONLY_METRIC_HISTORY_FLOORS_MS. From
# that day the 90-day history window (QUERY_LOOKBACK_DAYS) starts after the floor,
# so it no longer filters any row.
GEN_ONLY_DEVICE_STEP_TIME_HISTORY_FLOOR_MS = 1790856543000

# Metric -> ts_created floor applied when computing gen_only-mode baselines. Every
# uploaded gen-worker device-step-time statistic is floored, gated or not, so the
# diagnostic diff lines in s_regression_info describe the same definition the
# gate uses.
GEN_ONLY_METRIC_HISTORY_FLOORS_MS = {
    f"d_{name}": GEN_ONLY_DEVICE_STEP_TIME_HISTORY_FLOOR_MS for name in DEVICE_STEP_TIME_METRICS
}

# Test-id modifier that additionally captures the per-request lifecycle
# breakdown. It is a segment of its own, between the benchmark mode and the
# config stem, so that instrumentation and mode stay orthogonal:
# "disagg-e2e-time_breakdown-<stem>" today, "disagg-gen_only-time_breakdown-.."
# or "aggr-ctx_only-time_breakdown-.." with no new grammar.
#
# The run is otherwise the same workload as the unmodified mode; the only
# differences are the three worker_config keys injected in
# _parse_disagg_config_file and the --save-request-time-breakdown flag on the
# client. One of those keys forces num_postprocess_workers to 0 to keep the
# per-step detail, which measurably changes throughput -- so the modifier is
# part of the composed test label (see format_test_label) and therefore of
# s_test_case_name, giving the case its own baseline series. Its aggregate
# numbers are deliberately not comparable to the unmodified sibling's.
TIME_BREAKDOWN_MODIFIER = "time_breakdown"

# Every modifier the test-id grammar recognises, i.e. the closed vocabulary that
# makes "<prefix>-<mode>[-<modifier>]-<stem>" decidable: a third segment is a
# modifier if and only if it is in here, otherwise it is the first segment of the
# config stem. get_disagg_test_cases asserts no config stem can collide.
TEST_ID_MODIFIERS = (TIME_BREAKDOWN_MODIFIER,)

# Benchmark modes whose gen workers produce a per-iter device step time worth
# uploading.
#
# Not ctx_only: it runs aggregated from a disagg yaml with no gen worker at all,
# so there is no gen_server_*.log to read. Not the aggregated lanes either --
# they call add_perf_metric_value without a benchmark_mode, and None is not in
# this tuple.
#
# Orthogonal to the time_breakdown modifier by construction: a modified case
# runs the same mode, so it uploads (and gates) exactly as its unmodified
# sibling does.
#
# Only the gen_only modes gate on these (GEN_ONLY_REGRESSION_METRICS); for e2e
# they are uploaded and baselined but cannot fail a build. In e2e the gen worker
# still does pure decode -- the ctx workers do the prefill -- so the statistic
# means the same thing it does in gen_only and is comparable within its own
# s_test_case_name series.
DEVICE_STEP_TIME_MODES = GEN_ONLY_MODES + ("e2e",)

# Config stems that get a time_breakdown test id. Deliberately an allowlist
# rather than "every disagg yaml": get_disagg_test_cases is a cartesian product,
# so an unconditional entry would add one parametrised id per config (~90) that
# nothing ever runs, and every one of them would still have to be waived,
# durations-seeded, and mapped to a Jenkins stage.
#
# The four entries are every DeepSeek-V4-Pro fp4 8k1k shape perf sanity runs
# disaggregated, i.e. the whole concurrency sweep from single-user latency to max
# throughput: con8 (ctx1/gen4), con180 (ctx3/gen1 dep32), con666 (ctx6/gen1
# dep16), con4301 (ctx12/gen1 dep8). e2e is one of the two modes whose
# regressions land in host overhead (the other is ctx_only), so the breakdown is
# worth its own lane on each shape rather than on one representative -- the host
# work per request is what changes with concurrency, and a single shape cannot
# show that. Each lives in a different multi-node lane list, so each costs one
# additional split in its own Jenkins stage and none of them lengthens another.
#
# Cost scales with requests x decode steps per request, not with nodes: a
# measured con666 run (6660 requests, 1.54M steps) wrote a 386 MB gen-worker
# JSONL that compute_time_breakdown_metrics reduced in 11 s at 1.2 GB peak RSS.
# con4301 is 43010 requests at mtp1 (~2x the steps per request), i.e. ~14x that
# -- order 5 GB on disk and 15-20 GB resident on the benchmark node for a couple
# of minutes. Fine on a GB300, but a config an order of magnitude larger again
# would need the reduction to stream instead of materialising every sample.
E2E_TIME_BREAKDOWN_CONFIGS = (
    "gb300_deepseek-v4-pro-fp4_8k1k_con8_ctx1_dep4_gen4_tep8_eplb0_mtp3_ccb-NIXL",
    "gb300_deepseek-v4-pro-fp4_8k1k_con180_ctx3_dep4_gen1_dep32_eplb384_mtp3_ccb-NIXL",
    "gb300_deepseek-v4-pro-fp4_8k1k_con666_ctx6_dep4_gen1_dep16_eplb384_mtp3_ccb-NIXL",
    "gb300_deepseek-v4-pro-fp4_8k1k_con4301_ctx12_dep4_gen1_dep8_eplb384_mtp1_ccb-NIXL",
)

# Same allowlist discipline for ctx_only. Kept separate from
# E2E_TIME_BREAKDOWN_CONFIGS rather than reused: ctx_only runs on the aggregated
# runtime with a single server on a fraction of the nodes, so whether a config is
# worth a time_breakdown lane is a different question per mode -- and the two
# lists already differ. All four disagg shapes get an e2e lane (they are four
# separate Jenkins stages, so each is one extra split in its own stage), while
# ctx_only has one: every ctx_only case shares the single
# l0_gb300_multi_gpus_perf_sanity stage, where each addition lengthens the same
# serial lane, and a prefill-only run's per-chunk spans vary far less across the
# concurrency sweep than a full e2e run's request lifecycle does.
CTX_ONLY_TIME_BREAKDOWN_CONFIGS = (
    "gb300_deepseek-v4-pro-fp4_8k1k_con666_ctx6_dep4_gen1_dep16_eplb384_mtp3_ccb-NIXL",
)

# The names and statistics come from .time_breakdown_metrics, which is the single
# source of truth for both -- it computes them and formats the log lines this
# module parses back, so the producer and consumer cannot drift.
#
# 27 metrics x 4 statistics = 108 fields, uploaded as d_tb_<metric>_<stat>:
# the per-request lifecycle spans (context, generation, disagg-server) plus the
# per-chunk prefill and per-step decode breakdowns. Which subset is populated
# depends on the case type; the rest upload as 0.0. See MODE_GROUPS there.
#
# .time_breakdown_metrics is deliberately stdlib-only, so importing it here
# never pulls in tensorrt_llm (and with it plotly and the compiled extension)
# during collection.

# One regex with capture groups instead of 108 literal patterns, for two reasons.
# It cannot participate in the leading-word shadowing hazard described above
# parse_metrics_from_output -- it is matched outside that first-match-wins loop.
# And a span this file does not know about still reaches OpenSearch (just
# without a baseline line), so adding a span to the tool is not silently lossy.
TIME_BREAKDOWN_METRIC_LOG_QUERY = re.compile(
    r"Time Breakdown ([A-Za-z_][A-Za-z0-9_]*) "
    rf"({'|'.join(TIME_BREAKDOWN_STATS)}) \(ms\):\s+(-?[\d\.]+)"
)


def time_breakdown_metric_name(span: str, stat: str) -> str:
    """Metric key for one span/statistic pair (uploaded as ``d_<name>``)."""
    return f"tb_{span}_{stat}"


TIME_BREAKDOWN_METRICS = tuple(
    time_breakdown_metric_name(name, stat)
    for name in TIME_BREAKDOWN_METRIC_NAMES
    for stat in TIME_BREAKDOWN_STATS
)

# Per-iter prev_device_step_time logged by each gen worker. Example line:
#   [TRT-LLM] [I] [_torch][RANK 0] iter = 5, global_rank = 0, ...,
#   host_step_time = 6.79ms, prev_device_step_time = 6.94ms, ...,
#   states = {..., 'num_generation_tokens': 512, ...}
# Only the gen worker (decode) emits this. The device value reported at iter N
# is the device step time of iter N-1 (device runs async). Iters 0-4 are
# skipped: iter 0/1 include KV-cache transfer wait time, and iters 2-4 are
# warmup that has not yet reached steady state. prev_device_step_time may be
# 'N/A' (e.g. iter 1); the regex requires a numeric value so those lines do
# not match. num_generation_tokens is captured by a separate regex applied
# to the same line (name is stable, order relative to prev_device_step_time
# is not) so the scanner can bucket rows by ngen without silently dropping
# any line whose states dict is printed before prev_device_step_time. See
# _scan_gen_worker_device_step_time.
_DEVICE_STEP_TIME_RE = re.compile(r"iter\s*=\s*(\d+),.*?prev_device_step_time\s*=\s*([\d.]+)\s*ms")
_NUM_GEN_TOKENS_RE = re.compile(r"'num_generation_tokens':\s*(\d+)")
# num_scheduled_requests from the same line. An iteration that scheduled zero
# requests did no GPU work, so its loop period is pure idle (waiting on KV-cache
# transfer) -- and because the device runs async that period is reported by the
# NEXT iteration's prev_device_step_time. Such a row is excluded; see
# _scan_gen_worker_device_step_time. The ' = ' spelling is what
# py_executor.py's iteration log actually emits (do not copy the ': ' form in
# examples/wide_ep/slurm_scripts/process_gen_iterlog.py, which is stale).
_ITER_NSR_RE = re.compile(r"iter\s*=\s*(\d+),.*?num_scheduled_requests\s*=\s*(\d+)")
# The emitting rank, used to key _scan_gen_worker_device_step_time's predecessor
# bookkeeping so that interleaved ranks in one file cannot be read as each
# other's predecessor.
# py_executor.py only logs rank 0 by default (TLLM_PROFILE_LOG_RANKS, default
# "0"), and no lane sets that variable today -- both artifact sets for nvbug
# 6627789 are 518/518 global_rank = 0. But the variable accepts "all" or a rank
# list and lane YAML can inject arbitrary server env vars, and in a mixed-rank
# file the failure would be silent in the WRONG direction: the contaminated
# row's immediate predecessor line would usually belong to a different rank,
# whose num_scheduled_requests is nonzero, so the exclusion would quietly stop
# excluding while still looking armed. Matching global_rank (not the trailing
# 'rank = ') keeps this unambiguous; a line with neither shares one bucket,
# which is exactly the pre-existing single-rank behaviour.
_ITER_RANK_RE = re.compile(r"global_rank\s*=\s*(\d+)")

# Hard cap on retained per-iteration samples per gen worker. The percentile and
# stdev statistics need the whole sample, so the scan cannot be O(1) memory the
# way a streaming mean could. A steady-state run holds ~512 rows per worker
# (~16 KB), so this bound is ~1000x headroom and exists only to keep a
# pathological log (a runaway worker, a concatenated log) from growing the
# scan without limit. Excess rows are dropped, not sampled: truncating the tail
# keeps the steady-state plateau these statistics describe.
_MAX_RETAINED_ITER_ROWS = 500_000


class _IterRow(NamedTuple):
    """One usable per-iteration sample from a gen worker log.

    ngen is the line's num_generation_tokens, or None when it did not parse
    (see _scan_gen_worker_device_step_time for why such rows are retained).
    """

    ngen: Optional[int]
    device_step_time: float


class _DeviceStepTimeStats(NamedTuple):
    """Distribution of gen-worker per-iter device step time, in ms."""

    mean: float
    median: float
    std: float
    p75: float
    p99: float


def _stdev(values: List[float]) -> float:
    """Sample standard deviation (ddof=1). Returns 0.0 for fewer than 2 values.

    ddof=1 because the iterations are a sample of the workload's steady state,
    not its entire population. A single-sample file reports 0.0 rather than
    raising: the metric is diagnostic, and a run that produced one usable
    iteration has bigger problems than its spread.
    """
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


def gen_worker_log_sizes(output_dir: str, num_gen_servers: int) -> List[int]:
    """Current byte size of each gen_server_{i}.log (0 if missing).

    Used to delimit per-client segments in DisaggTestCmds.run_cmd: snapshot
    sizes before launching a client, then pass the snapshot as that client's
    start_offsets -- and as the *previous* client's end_offsets -- to
    parse_gen_worker_device_step_time once the gen logs are flushed.
    """
    sizes: List[int] = []
    for i in range(num_gen_servers):
        log_path = os.path.join(output_dir, f"gen_server_{i}.log")
        sizes.append(os.path.getsize(log_path) if os.path.isfile(log_path) else 0)
    return sizes


def _scan_gen_worker_device_step_time(
    output_dir: str,
    num_gen_servers: int,
    start_offsets: Optional[List[int]] = None,
    end_offsets: Optional[List[int]] = None,
) -> List[List[_IterRow]]:
    """Single-pass scan of the gen logs.

    start_offsets/end_offsets delimit a half-open byte window per file; either
    may be None (start of file / end of file). Both bounds are needed, not just
    the start: a mode that runs several clients against one gen worker appends
    every client's iterations to the same log, so an unbounded window would
    make the first client's stats describe the whole run.

    Returns one list of _IterRow per file that produced at least one usable
    row. A row is usable when iter >= 5, prev_device_step_time is numeric, and
    the row is not the successor of an empty iteration (below). _IterRow.ngen
    is None when num_generation_tokens did not parse on that line; such rows
    are retained rather than dropped so a worker whose states dict renders it
    unparseably (e.g. tensor(256), nvbugs 6487036 / 6487040) still produces a
    metric instead of None -- PR #16298 began requiring num_generation_tokens
    on every line, and dropping those rows would silently lose the metric.

    Empty-iteration successors are excluded. An iteration with
    num_scheduled_requests == 0 did no GPU work, so its loop period is entirely
    idle -- typically waiting for KV-cache transfer in a disaggregated run --
    and because the device runs one step behind, that idle period is what the
    NEXT iteration reports as prev_device_step_time. Averaging it in credits
    the GPU with hundreds or thousands of milliseconds of "step time" that no
    kernel spent, which is how nvbug 6627789 read a +19% regression out of two
    runs whose steady-state iterations were both ~7.3 ms.

    The row is dropped only when that rank's immediately preceding parsed line
    is provably the predecessor iteration: pred_iter == cur_iter - 1.
    Predecessor state is kept per emitting rank (_ITER_RANK_RE), so ranks
    interleaved in one file are never read as each other's predecessor. If the
    predecessor is missing, unparsable, or non-adjacent (a restarted iteration
    counter, the first line after a seek), the row is KEPT.
    That is the safe direction to fail: the exclusion is an accuracy
    improvement on a metric that must keep reporting, so a scan that cannot
    prove a row is idle-contaminated should behave exactly as it did before.
    Note the num_scheduled_requests == 0 row itself is kept -- its own
    prev_device_step_time describes the previous iteration, which did work.

    Memory is O(retained rows), bounded by _MAX_RETAINED_ITER_ROWS per file:
    the percentile and stdev statistics need the whole sample, unlike the
    streaming mean this replaced.

    The file is read in binary and decoded per line, for two reasons. It makes
    the byte accounting for end_offsets exact and comparable to the
    os.path.getsize snapshots that produce the bounds (a text stream cannot be
    asked its position mid-iteration -- TextIOWrapper.tell raises "telling
    position disabled by next() call" -- and re-encoding a decoded line does not
    reliably recover its byte length). It also confines the errors="replace"
    guard, still needed because tqdm progress bars during model load write
    partial multibyte sequences that would otherwise raise UnicodeDecodeError
    mid-scan, to the lines actually parsed.
    """
    per_file_rows: List[List[_IterRow]] = []
    for i in range(num_gen_servers):
        log_path = os.path.join(output_dir, f"gen_server_{i}.log")
        if not os.path.isfile(log_path):
            continue

        seek_to = (
            start_offsets[i]
            if start_offsets is not None and i < len(start_offsets) and start_offsets[i]
            else 0
        )
        stop_at = end_offsets[i] if end_offsets is not None and i < len(end_offsets) else None

        rows: List[_IterRow] = []
        # rank -> (iter, num_scheduled_requests) of that rank's previous line.
        prev_by_rank: Dict[Optional[int], Tuple[Optional[int], Optional[int]]] = {}
        with open(log_path, "rb") as f:
            if seek_to:
                f.seek(seek_to)
            pos = seek_to
            for raw_line in f:
                pos += len(raw_line)
                if stop_at is not None and pos > stop_at:
                    # This line ends past the window, so it either belongs to a
                    # later client or was still being flushed when the bound was
                    # taken. Dropping one boundary line is the safe direction:
                    # everything after it belongs to another client's segment.
                    break
                # Every iteration line carries this literal, including the ones
                # whose value is 'N/A', so this fast-reject cannot skip a line
                # the num_scheduled_requests tracking below needs to see. Done on
                # bytes so unparsed lines are never decoded.
                if b"prev_device_step_time" not in raw_line:
                    continue
                line = raw_line.decode(errors="replace")
                # Snapshot this rank's predecessor before this line overwrites it.
                rank_m = _ITER_RANK_RE.search(line)
                rank = int(rank_m.group(1)) if rank_m is not None else None
                pred_iter, pred_nsr = prev_by_rank.get(rank, (None, None))
                nsr_m = _ITER_NSR_RE.search(line)
                if nsr_m is None:
                    prev_by_rank[rank] = (None, None)
                else:
                    prev_by_rank[rank] = (int(nsr_m.group(1)), int(nsr_m.group(2)))

                m = _DEVICE_STEP_TIME_RE.search(line)
                if m is None:
                    continue
                cur_iter = int(m.group(1))
                # iter 0/1 include KV-cache transfer wait; 2-4 are warmup.
                if cur_iter < 5:
                    continue
                if pred_nsr == 0 and pred_iter is not None and pred_iter == cur_iter - 1:
                    continue
                if len(rows) >= _MAX_RETAINED_ITER_ROWS:
                    continue
                ngen_m = _NUM_GEN_TOKENS_RE.search(line)
                rows.append(
                    _IterRow(
                        ngen=int(ngen_m.group(1)) if ngen_m is not None else None,
                        device_step_time=float(m.group(2)),
                    )
                )
        if rows:
            per_file_rows.append(rows)
    return per_file_rows


# The expected steady-state bucket must hold at least this fraction of the
# modal bucket's rows to be trusted. A config-derived value that the run never
# settled at (e.g. a scheduler cap the formula does not model) otherwise lands
# on a handful of transient iterations; below the floor the mode is used.
_EXPECTED_NGEN_MIN_MODE_FRACTION = 0.5


def expected_gen_only_ngen(
    gen_config: Optional["ServerConfig"],
    concurrency: int,
    num_gen_servers: int,
) -> Optional[int]:
    """Steady-state num_generation_tokens a gen_only-mode gen worker settles at.

    In the gen_only modes every request is queued on the gen workers before
    decoding starts, so once the iteration log is stable each rank holds a fixed
    share of the concurrency, capped by the batch and token budgets, and emits
    1 + max_draft_len tokens per request:

        per_rank = min(ceil(concurrency / (num_gen_servers * dp)),
                       max_batch_size,
                       max_num_tokens // (1 + max_draft_len))
        ngen     = per_rank * (1 + max_draft_len)

    dp is the attention-DP size (== tp) when enable_attention_dp is on, else 1
    (every TP rank then sees the whole batch). num_gen_servers is always 1 for
    gen_only_no_context and hardware.num_gen_servers for gen_only.

    The inputs are read from the configuration the worker actually receives
    (the perf YAML merged over any extra_llm_api_config_path file), not from
    ServerConfig's reporting defaults. Returns None -- so the caller falls back
    to the modal bucket -- when that configuration cannot be loaded, does not
    set max_batch_size or max_num_tokens, or otherwise cannot determine a value.
    """
    if gen_config is None or concurrency <= 0 or num_gen_servers <= 0:
        return None
    try:
        llm_args = gen_config.merged_llm_api_config_data()
    except (OSError, yaml.YAMLError) as e:
        print_warning(f"Cannot load the gen worker config for the expected ngen: {e}")
        return None
    max_batch_size = llm_args.get("max_batch_size")
    max_num_tokens = llm_args.get("max_num_tokens")
    if max_batch_size is None or max_num_tokens is None:
        return None
    spec_config = llm_args.get("speculative_config") or {}
    max_draft_len = spec_config.get("max_draft_len", spec_config.get("num_nextn_predict_layers", 0))
    tokens_per_request = 1 + max(int(max_draft_len or 0), 0)
    dp = int(llm_args.get("tensor_parallel_size", 1)) if llm_args.get("enable_attention_dp") else 1
    per_rank = min(
        math.ceil(concurrency / (num_gen_servers * max(dp, 1))),
        int(max_batch_size),
        int(max_num_tokens) // tokens_per_request,
    )
    if per_rank <= 0:
        return None
    return per_rank * tokens_per_request


def _select_ngen_bucket(
    by_ngen: Dict[int, List[float]],
    expected_ngen: Optional[int],
) -> List[float]:
    """Pick the steady-state bucket: the expected ngen if trusted, else the mode."""
    mode_ngen, mode_values = max(by_ngen.items(), key=lambda kv: (len(kv[1]), kv[0]))
    if expected_ngen is None or expected_ngen == mode_ngen:
        return mode_values
    expected_values = by_ngen.get(expected_ngen, [])
    if len(expected_values) >= _EXPECTED_NGEN_MIN_MODE_FRACTION * len(mode_values):
        return expected_values
    print_warning(
        f"Expected steady-state num_generation_tokens={expected_ngen} has "
        f"{len(expected_values)} iterations vs {len(mode_values)} at the mode "
        f"({mode_ngen}); falling back to the modal bucket."
    )
    return mode_values


def _stats_at_mode_ngen(
    per_file_rows: List[List[_IterRow]],
    expected_ngen: Optional[int] = None,
) -> Optional[_DeviceStepTimeStats]:
    """Aggregate per-file rows into one set of distribution statistics.

    Within each file pick the num_generation_tokens value with the most
    iterations (the mode) and describe only that bucket; ties break to the
    largest ngen because the steady-state plateau is the upper of any tied
    clusters. Mode is more robust than strict == max -- a one-off spike where
    a single iter's ngen briefly exceeds the sustained batch would otherwise
    collapse the statistics to 1-2 samples. Iterations near the end of a run
    have a shrinking num_generation_tokens as sequences finish and land in
    smaller-ngen buckets, so they do not drag the mean below steady state.
    When a file produced usable rows but no parseable num_generation_tokens on
    any of them, fall back to that file's whole sample so a present metric is
    never lost (nvbugs 6487036 / 6487040).

    When expected_ngen is given (the gen_only modes, see
    expected_gen_only_ngen) that bucket is described instead of the mode,
    provided it holds at least _EXPECTED_NGEN_MIN_MODE_FRACTION of the modal
    bucket's rows. The mode alone is not stable: a workload can have two
    near-tied buckets with very different step times -- the full-batch plateau
    and a smaller tail -- and the mode then flips between them run to run
    (nvbug 6843918: 440 vs 441 iterations, 98 ms vs 32 ms).

    Then average each statistic across workers, unweighted -- one vote per
    worker, matching how the mean has always been combined. Averaging a median
    or a percentile across workers is not itself a median or a percentile of
    the pooled sample; these are per-worker statistics summarised across
    workers, which is the comparison the regression check makes.

    Returns None if no file had a usable row.
    """
    per_file_stats: List[_DeviceStepTimeStats] = []
    for rows in per_file_rows:
        by_ngen: Dict[int, List[float]] = {}
        for row in rows:
            if row.ngen is not None:
                by_ngen.setdefault(row.ngen, []).append(row.device_step_time)
        if by_ngen:
            values = _select_ngen_bucket(by_ngen, expected_ngen)
        else:
            # No parseable ngen anywhere in this worker; use every row.
            values = [row.device_step_time for row in rows]
        if not values:
            continue
        per_file_stats.append(
            _DeviceStepTimeStats(
                mean=sum(values) / len(values),
                median=_percentile(values, 50),
                std=_stdev(values),
                p75=_percentile(values, 75),
                p99=_percentile(values, 99),
            )
        )
    if not per_file_stats:
        return None
    num_files = len(per_file_stats)
    return _DeviceStepTimeStats(*(sum(column) / num_files for column in zip(*per_file_stats)))


def parse_gen_worker_device_step_time(
    output_dir: str,
    num_gen_servers: int,
    start_offsets: Optional[List[int]] = None,
    end_offsets: Optional[List[int]] = None,
    expected_ngen: Optional[int] = None,
) -> Optional[_DeviceStepTimeStats]:
    """Per-iter prev_device_step_time statistics (ms) across all gen workers.

    For each gen_server_{i}.log, take the iter >= 5 rows that are not the
    successor of an empty (num_scheduled_requests == 0) iteration, bucket them
    by num_generation_tokens, pick the expected steady-state bucket when
    expected_ngen is given and trusted, else the bucket with the most rows (the
    mode; ties break to the largest ngen), and describe that bucket with mean,
    median, stdev, P75 and P99. Then average each statistic across the
    num_gen_servers workers. A worker whose num_generation_tokens never parses
    falls back to its whole sample rather than being dropped to None. Returns
    None only if no usable line is found in any file.

    The mean and the median are the regression-gated statistics
    (GEN_ONLY_REGRESSION_METRICS); the other three are uploaded for diagnosis,
    because a mean on its own cannot distinguish a slower workload from one
    anomalous iteration. See
    _scan_gen_worker_device_step_time for the empty-iteration exclusion and
    _stats_at_mode_ngen for the bucket selection.

    start_offsets[i] and end_offsets[i] delimit the byte window read from
    gen_server_{i}.log, slicing out a single client's iteration segment; either
    may be None for start-of-file / end-of-file. A mode with more than one
    client appends every client's iterations to the same worker log, so an
    open-ended window would silently attribute the whole run to the first
    client.

    The log is read exactly once. The caller (DisaggTestCmds.run_cmd) normally
    waits for the gen_server_{i}.done sentinels first, so every gen srun has
    exited and its &> aggregate log is fully flushed. If the dedicated
    sentinel wait expires, the caller parses the current contents instead of
    consuming the whole-test timeout; a missing metric then hard-fails before
    upload. This replaces the earlier settle-poll heuristic, which could
    accept a truncated prefix while the log was still flushing across NFS
    (nvbugs 6487036 / 6487040 / 6487038).
    """
    per_file_rows = _scan_gen_worker_device_step_time(
        output_dir, num_gen_servers, start_offsets, end_offsets
    )
    return _stats_at_mode_ngen(per_file_rows, expected_ngen)


def append_gen_worker_device_step_time(
    output_dir: str,
    num_gen_servers: int,
    pending_device_step_time: List[dict],
    outputs: List[str],
) -> None:
    """Parse each pending client's gen-worker window and append the five lines."""
    for record in pending_device_step_time:
        stats = parse_gen_worker_device_step_time(
            output_dir,
            num_gen_servers,
            start_offsets=record["start_offsets"],
            end_offsets=record.get("end_offsets"),
            expected_ngen=record.get("expected_ngen"),
        )
        if stats is None:
            continue
        summary_lines = "\n".join(
            [
                f"Average Per Iter Device Step Time (ms): {stats.mean:.2f}",
                f"Median Per Iter Device Step Time (ms): {stats.median:.4f}",
                f"Stdev Per Iter Device Step Time (ms): {stats.std:.4f}",
                f"P75 Per Iter Device Step Time (ms): {stats.p75:.4f}",
                f"P99 Per Iter Device Step Time (ms): {stats.p99:.4f}",
            ]
        )
        with open(record["benchmark_file_path"], "a") as benchmark_ctx:
            benchmark_ctx.write(f"\n{summary_lines}\n")
        idx = record["output_index"]
        outputs[idx] = f"{outputs[idx]}\n{summary_lines}\n"


def add_perf_metric_value(
    new_data: dict,
    metrics: dict,
    spec_decoding: bool,
    benchmark_mode: Optional[str] = None,
    time_breakdown: bool = False,
) -> None:
    """Populate `new_data` with per-test perf metrics from `metrics`.

    - Copies available values in PERF_METRIC_LOG_QUERIES as `d_<name>`;
      explicit N/A measurements are omitted from upload and comparison.
    - Adds `d_al` only when spec_decoding=True *and* the value was parsed;
      non-spec rows omit it so OpenSearch baselines don't blend the two
      populations, and spec rows exempted from reporting it (AgentX) omit it
      rather than failing the upload.
    - Adds the `d_*_gen_worker_per_iter_device_step_time` family for every mode
      in DEVICE_STEP_TIME_MODES. Of these the mean and the median are
      regression-gated in gen_only (GEN_ONLY_REGRESSION_METRICS); the rest are
      uploaded for diagnosis.
    - Adds the `d_tb_<metric>_<stat>` family only when time_breakdown=True. Every
      parsed metric is forwarded, including one this module does not list in
      TIME_BREAKDOWN_METRIC_NAMES: an unlisted metric loses its baseline
      comparison but still reaches OpenSearch, which beats dropping it. A metric
      the case type does not support arrives as 0.0 rather than absent, so the
      column exists on every row of the series.

    A missing or non-numeric gen_only statistic is omitted rather than
    forwarded: typeCheckForOpenSearchDB rejects both None and int for a `d_`
    key, so uploading one would fail the whole row instead of just losing a
    diagnostic column. check_test_failure separately hard-fails a gen_only run
    whose mean is absent, before results are uploaded.
    """
    for metric_name in PERF_METRIC_LOG_QUERIES:
        value = metrics[metric_name]
        if value is not None:
            new_data[f"d_{metric_name}"] = value
    if spec_decoding:
        # 'al' is legitimately absent for AgentX lanes: aiperf does not propagate
        # TRT-LLM's non-standard avg_decoded_tokens_per_iter field. Omit the
        # column instead of raising -- check_test_failure runs immediately before
        # upload and has already hard-failed any non-exempt spec-decoding run
        # whose 'al' is missing, so reaching here without it means the run is
        # exempt by design. Omitted rather than defaulted: typeCheckForOpenSearchDB
        # rejects None for a d_ key (losing the whole row), and a substituted 0.0
        # would corrupt the spec-decoding baseline population.
        al = metrics.get("al")
        if al is not None:
            new_data["d_al"] = al
    if benchmark_mode in DEVICE_STEP_TIME_MODES:
        for metric_name in DEVICE_STEP_TIME_METRICS:
            value = metrics.get(metric_name)
            if value is None:
                continue
            new_data[f"d_{metric_name}"] = float(value)
    if time_breakdown:
        for metric_name, value in metrics.items():
            if not metric_name.startswith("tb_") or value is None:
                continue
            new_data[f"d_{metric_name}"] = float(value)


# Metrics where larger is better
MAXIMIZE_METRICS = [
    "d_seq_throughput",
    "d_token_throughput",
    "d_total_token_throughput",
    "d_user_throughput",
    "d_al",
]

# Metrics where smaller is better
MINIMIZE_METRICS = [
    "d_mean_ttft",
    "d_median_ttft",
    "d_p99_ttft",
    "d_mean_itl",
    "d_median_itl",
    "d_p99_itl",
    "d_mean_tpot",
    "d_median_tpot",
    "d_p99_tpot",
    "d_mean_e2el",
    "d_median_e2el",
    "d_p99_e2el",
    # Per-iter device step time across gen workers, uploaded for every mode in
    # DEVICE_STEP_TIME_MODES (gen_only, e2e). Lower is
    # better for all five, including the spread statistics -- a tighter
    # distribution is a more trustworthy measurement as well as a steadier
    # workload. Only in gen_only do mean and median reach regression_metrics
    # (GEN_ONLY_REGRESSION_METRICS); in the other modes all five, and in gen_only
    # std/p75/p99, get baselines but cannot fail a build (see check_regression).
    "d_mean_gen_worker_per_iter_device_step_time",
    "d_median_gen_worker_per_iter_device_step_time",
    "d_std_gen_worker_per_iter_device_step_time",
    "d_p75_gen_worker_per_iter_device_step_time",
    "d_p99_gen_worker_per_iter_device_step_time",
    # time_breakdown-only: the lifecycle spans plus the per-chunk and
    # per-step breakdowns. Every one is a duration, so lower is better for all
    # 108 -- including tb_step_preprocessing_*, which is legitimately negative
    # when the overlap scheduler is on (step N forwards before step N-1's token
    # is emitted), and where more negative genuinely is more overlap.
    # Registered here -- and NOT in
    # REGRESSION_METRICS -- so each gets a baseline and a diff line in
    # s_regression_info (that is what makes a TTFT regression attributable to a
    # phase) without any of them being able to fail a build. check_regression
    # skips a metric absent from new_data, so these names stay inert for every
    # other mode and cannot perturb an existing case.
    *(f"d_{name}" for name in TIME_BREAKDOWN_METRICS),
]

# Default key metrics that determine regression (throughput metrics only).
# d_al is appended at runtime when any client runs spec decoding.
REGRESSION_METRICS = [
    "d_token_throughput",
    "d_total_token_throughput",
]

STARTUP_METRIC_NAMES = (
    "total_model_loading_seconds",
    "checkpoint_preparation_seconds",
    "weight_population_seconds",
    "checkpoint_finalization_seconds",
    "draft_checkpoint_preparation_seconds",
    "draft_weight_population_seconds",
    "draft_checkpoint_finalization_seconds",
    "post_load_processing_seconds",
    "checkpoint_page_cache_release_seconds",
)
CHECKPOINT_PIPELINE_PHASES = (
    "checkpoint_preparation_seconds",
    "weight_population_seconds",
    "checkpoint_finalization_seconds",
)
DRAFT_CHECKPOINT_PIPELINE_PHASES = (
    "draft_checkpoint_preparation_seconds",
    "draft_weight_population_seconds",
    "draft_checkpoint_finalization_seconds",
)
CHECKPOINT_IO_POLICY_PATTERN = re.compile(
    r"Checkpoint I/O policy: requested=(?P<requested>[^,]+), "
    r"selected=(?P<selected>[^,]+), activated=(?P<activated>True|False), "
    r"effective=(?P<effective>[^,]+), fallback_reason=(?P<fallback_reason>.*)\."
)
CHECKPOINT_IO_EXPERIMENT_VERSION = "checkpoint-io-v5-postmerge-50-auto-50-native"
CHECKPOINT_IO_EXPERIMENT_OVERRIDE_ENV = "TRTLLM_PERF_SANITY_CHECKPOINT_IO_POLICY"
CHECKPOINT_IO_EXPERIMENT_BUCKET_COUNT = 2
CHECKPOINT_IO_EXPERIMENT_NATIVE_BUCKET = 0
CHECKPOINT_IO_FALLBACK_REASON_LIMIT = 256
CHECKPOINT_IO_FALLBACK_REASON_COUNT_LIMIT = 4
STARTUP_METADATA_NAMES = (
    "checkpoint_loader_kind",
    "checkpoint_weight_loader_kind",
    "checkpoint_source_kind",
    "load_format",
    "checkpoint_io_policy_source",
)


class CheckpointIoExperimentAssignment(NamedTuple):
    """One launch-wide checkpoint-I/O experiment assignment."""

    version: str
    bucket: int
    assigned_arm: str
    assignment_source: str
    pr_number: Optional[int]
    root_build_number: Optional[int]


def _unassigned_checkpoint_io_experiment(
    assignment_source: str,
) -> CheckpointIoExperimentAssignment:
    return CheckpointIoExperimentAssignment(
        version=CHECKPOINT_IO_EXPERIMENT_VERSION,
        bucket=-1,
        assigned_arm="unassigned",
        assignment_source=assignment_source,
        pr_number=None,
        root_build_number=None,
    )


def _checkpoint_io_experiment_config_eligible(config_data: dict) -> bool:
    backend = str(config_data.get("backend", "pytorch")).lower()
    checkpoint_format = str(config_data.get("checkpoint_format", "HF")).upper()
    load_format = str(config_data.get("load_format", "auto")).lower()
    return (
        backend == "pytorch"
        and checkpoint_format == "HF"
        and load_format == "auto"
        and config_data.get("checkpoint_loader") is None
        and not config_data.get("extra_llm_api_config_path")
    )


def assign_checkpoint_io_experiment(
    config_data: List[dict],
    *,
    telemetry_eligible: bool,
    environment: Optional[dict] = None,
    job_info: Optional[dict] = None,
) -> CheckpointIoExperimentAssignment:
    """Assign one deterministic policy and write it into generated configs.

    Pre-merge runs always exercise auto. Post-merge runs use the root Jenkins
    build number to select native for even builds and auto for odd builds. Explicit
    config policy remains authoritative and excludes the launch from
    assignment. A valid override is intended for reproduction.
    """
    environment = os.environ if environment is None else environment
    override = environment.get(CHECKPOINT_IO_EXPERIMENT_OVERRIDE_ENV, "")
    if override and override not in ("auto", "native"):
        raise ValueError(
            f"{CHECKPOINT_IO_EXPERIMENT_OVERRIDE_ENV} must be 'auto' or 'native', got {override!r}"
        )

    if any("checkpoint_io_policy" in config for config in config_data):
        return _unassigned_checkpoint_io_experiment("explicit_config")
    if not config_data or not all(
        _checkpoint_io_experiment_config_eligible(config) for config in config_data
    ):
        return _unassigned_checkpoint_io_experiment("ineligible_config")

    if override:
        assignment = CheckpointIoExperimentAssignment(
            version=CHECKPOINT_IO_EXPERIMENT_VERSION,
            bucket=-1,
            assigned_arm=override,
            assignment_source="override",
            pr_number=None,
            root_build_number=None,
        )
    elif not telemetry_eligible:
        return _unassigned_checkpoint_io_experiment("non_telemetry")
    else:
        job_info = get_job_info() if job_info is None else job_info
        if job_info.get("b_is_pr_job", False):
            raw_pr_number = str(job_info.get("s_trigger_mr_id", ""))
            pr_number = (
                int(raw_pr_number) if raw_pr_number.isdecimal() and int(raw_pr_number) > 0 else None
            )
            assignment = CheckpointIoExperimentAssignment(
                version=CHECKPOINT_IO_EXPERIMENT_VERSION,
                bucket=-1,
                assigned_arm="auto",
                assignment_source="premerge_default",
                pr_number=pr_number,
                root_build_number=None,
            )
        elif job_info.get("b_is_post_merge", False):
            raw_build_number = str(job_info.get("s_job_id", ""))
            if not raw_build_number.isdecimal() or int(raw_build_number) <= 0:
                return _unassigned_checkpoint_io_experiment("missing_root_build")
            root_build_number = int(raw_build_number)
            bucket = root_build_number % CHECKPOINT_IO_EXPERIMENT_BUCKET_COUNT
            assigned_arm = "native" if bucket == CHECKPOINT_IO_EXPERIMENT_NATIVE_BUCKET else "auto"
            assignment = CheckpointIoExperimentAssignment(
                version=CHECKPOINT_IO_EXPERIMENT_VERSION,
                bucket=bucket,
                assigned_arm=assigned_arm,
                assignment_source="postmerge_build_number",
                pr_number=None,
                root_build_number=root_build_number,
            )
        else:
            return _unassigned_checkpoint_io_experiment("unknown_pipeline")

    for config in config_data:
        config["checkpoint_io_policy"] = assignment.assigned_arm
    return assignment


def checkpoint_io_fallback_category(reason: str) -> str:
    """Map free-form fallback text to a bounded queryable category."""
    normalized = reason.lower()
    if not normalized or normalized == "none":
        return "none"
    categories = (
        ("open_weight_session", "sessionless"),
        ("backend", "backend"),
        ("explicit checkpoint loader", "custom_loader"),
        ("registered hf", "custom_loader"),
        ("checkpoint_format", "checkpoint_format"),
        ("load_format", "load_format"),
        ("partial model loading", "partial_model_loading"),
        ("lazy safetensors", "model_specific_loader"),
        ("raw hf weight cache", "weight_cache"),
        ("safetensors checkpoint files", "checkpoint_files"),
        ("backing files", "checkpoint_discovery"),
        ("discovery", "checkpoint_discovery"),
        ("host memory", "host_memory"),
        ("communicator", "communication"),
        ("reader", "reader_setup"),
        ("materialization", "materialization"),
    )
    return next((category for marker, category in categories if marker in normalized), "other")


def _bounded_checkpoint_io_fallback_reason(reason: str) -> str:
    reason = reason or "unknown"
    if len(reason) <= CHECKPOINT_IO_FALLBACK_REASON_LIMIT:
        return reason
    return reason[: CHECKPOINT_IO_FALLBACK_REASON_LIMIT - 3] + "..."


def parse_checkpoint_io_policies(log_paths: List[str]) -> List[dict]:
    """Return every checkpoint I/O status emitted by the server."""
    statuses = []
    for log_path in log_paths:
        if not os.path.exists(log_path):
            continue
        with open(log_path, "r", encoding="utf-8", errors="replace") as log_file:
            for line in log_file:
                for match in CHECKPOINT_IO_POLICY_PATTERN.finditer(line):
                    status = match.groupdict()
                    status["activated"] = status["activated"] == "True"
                    status["fallback_category"] = checkpoint_io_fallback_category(
                        status["fallback_reason"]
                    )
                    status["fallback_reason"] = _bounded_checkpoint_io_fallback_reason(
                        status["fallback_reason"]
                    )
                    statuses.append(status)
    return statuses


def _normalize_checkpoint_io_policy(policy: object) -> Optional[dict]:
    """Validate a finalized primary-model status without inferring activation.

    Args:
        policy: Structured policy from the primary model's startup metrics.

    Returns:
        A normalized policy with a bounded fallback reason, or None if invalid.
    """
    if not isinstance(policy, dict):
        return None
    policies = ("native", "rank_striped_read_ahead")
    if (
        policy.get("requested") not in (*policies, "auto")
        or policy.get("selected") not in policies
        or policy.get("effective") not in policies
        or not isinstance(policy.get("activated"), bool)
        or "fallback_reason" not in policy
        or not isinstance(policy["fallback_reason"], (str, type(None)))
    ):
        return None
    if (policy["activated"] and policy["selected"] != "rank_striped_read_ahead") or (
        policy["effective"] == "rank_striped_read_ahead" and not policy["activated"]
    ):
        return None
    reason = policy["fallback_reason"] or "none"
    return {
        "requested": policy["requested"],
        "selected": policy["selected"],
        "activated": policy["activated"],
        "effective": policy["effective"],
        "fallback_reason": _bounded_checkpoint_io_fallback_reason(reason),
        "fallback_category": checkpoint_io_fallback_category(reason),
    }


def make_startup_observation(server_info: dict, log_paths: List[str], role: str) -> dict:
    """Normalize startup data from ``/server_info`` and server logs."""
    startup_metrics = server_info.get("startup_metrics", {})
    if not isinstance(startup_metrics, dict):
        startup_metrics = {}
    metrics = {}
    metadata = {}
    for loader_name, metric_prefix in (
        ("model_loader", ""),
        ("draft_model_loader", "draft_model_"),
    ):
        loader_metrics = startup_metrics.get(loader_name, {})
        if not isinstance(loader_metrics, dict):
            continue
        for metric_name in STARTUP_METRIC_NAMES:
            value = loader_metrics.get(metric_name)
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value >= 0
            ):
                metrics[f"{metric_prefix}{metric_name}"] = float(value)
        for metadata_name in STARTUP_METADATA_NAMES:
            value = loader_metrics.get(metadata_name)
            if isinstance(value, str) and value:
                metadata[f"{metric_prefix}{metadata_name}"] = value

        if all(f"{metric_prefix}{name}" in metrics for name in CHECKPOINT_PIPELINE_PHASES):
            metrics[f"{metric_prefix}checkpoint_pipeline_seconds"] = sum(
                metrics[f"{metric_prefix}{name}"] for name in CHECKPOINT_PIPELINE_PHASES
            )
        if all(f"{metric_prefix}{name}" in metrics for name in DRAFT_CHECKPOINT_PIPELINE_PHASES):
            metrics[f"{metric_prefix}draft_checkpoint_pipeline_seconds"] = sum(
                metrics[f"{metric_prefix}{name}"] for name in DRAFT_CHECKPOINT_PIPELINE_PHASES
            )

    primary_loader = startup_metrics.get("model_loader", {})
    if isinstance(primary_loader, dict) and "checkpoint_io_policy" in primary_loader:
        # An explicit unknown status is authoritative. Do not substitute logs
        # that could describe a draft load or a different initialization phase.
        policy = _normalize_checkpoint_io_policy(primary_loader["checkpoint_io_policy"])
        policies = [policy] if policy is not None else []
        policy_source = "server_info"
    else:
        policies = parse_checkpoint_io_policies(log_paths)
        policy_source = "legacy_logs" if policies else "unknown"
    metadata["checkpoint_io_policy_source"] = policy_source

    return {
        "role": role,
        "metrics": metrics,
        "metadata": metadata,
        "checkpoint_io_policies": policies,
    }


def fetch_startup_observation(server_address: str, log_paths: List[str], role: str) -> dict:
    """Fetch one server's startup metrics after it reports ready."""
    request = urllib.request.Request(
        f"http://{server_address}/server_info",
        headers={"Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        server_info = json.load(response)
    if not isinstance(server_info, dict):
        raise ValueError("/server_info did not return a JSON object")
    return make_startup_observation(server_info, log_paths, role)


def collect_startup_observation(
    server_address: str,
    log_paths: List[str],
    role: str,
    server_name: str,
) -> dict:
    """Collect startup data without making optional telemetry fail the test."""
    try:
        observation = fetch_startup_observation(server_address, log_paths, role)
    except (OSError, ValueError, http.client.HTTPException) as error:
        print_warning(
            f"Failed to collect startup metrics from {server_name} ({server_address}): {error}"
        )
        return {
            "role": role,
            "server_name": server_name,
            "error": f"{type(error).__name__}: {error}",
        }
    observation["server_name"] = server_name
    return observation


def write_startup_observations(
    test_output_dir: str,
    server_idx: int,
    observations: List[dict],
    observation_id: Optional[str] = None,
) -> None:
    """Persist observations as a CI artifact for later result upload."""
    path = os.path.join(test_output_dir, f"startup_metrics.{server_idx}.json")
    payload = {
        "startup_observation_id": observation_id or f"startup-{secrets.token_hex(16)}",
        "observations": observations,
    }
    with open(path, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2, sort_keys=True)


def _is_valid_startup_observation(observation: object) -> bool:
    """Return whether an artifact entry is safe for metric aggregation."""
    if not isinstance(observation, dict):
        return False
    metrics = observation.get("metrics", {})
    metadata = observation.get("metadata", {})
    policies = observation.get("checkpoint_io_policies", [])
    if not isinstance(metrics, dict) or not all(
        isinstance(name, str) and isinstance(value, (int, float)) and not isinstance(value, bool)
        for name, value in metrics.items()
    ):
        return False
    if not isinstance(metadata, dict) or not all(
        isinstance(name, str) and isinstance(value, str) for name, value in metadata.items()
    ):
        return False
    if not isinstance(policies, list) or not all(isinstance(policy, dict) for policy in policies):
        return False
    string_fields = ("requested", "selected", "effective", "fallback_category", "fallback_reason")
    return all(
        all(field not in policy or isinstance(policy[field], str) for field in string_fields)
        and ("activated" not in policy or isinstance(policy["activated"], bool))
        for policy in policies
    )


def read_startup_observations(test_output_dir: str, server_idx: int) -> dict:
    """Read observations captured while the server was alive."""
    path = os.path.join(test_output_dir, f"startup_metrics.{server_idx}.json")
    if not os.path.exists(path):
        return {
            "startup_observation_id": f"startup-missing-{secrets.token_hex(16)}",
            "observations": [],
        }
    try:
        with open(path, "r", encoding="utf-8") as input_file:
            payload = json.load(input_file)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        print_warning(f"Failed to read startup observations from {path}: {error}")
        return {
            "startup_observation_id": f"startup-invalid-{secrets.token_hex(16)}",
            "observations": [],
        }
    if not isinstance(payload, dict):
        return {
            "startup_observation_id": f"startup-invalid-{secrets.token_hex(16)}",
            "observations": [],
        }
    observation_id = payload.get("startup_observation_id")
    observations = payload.get("observations")
    if not isinstance(observations, list) or not all(
        _is_valid_startup_observation(observation) for observation in observations
    ):
        print_warning(f"Ignoring malformed startup observations from {path}")
        observations = []
    if not isinstance(observation_id, str) or not observation_id:
        print_warning(f"Replacing invalid startup observation ID from {path}")
        observation_id = f"startup-invalid-{secrets.token_hex(16)}"
    return {
        "startup_observation_id": observation_id,
        "observations": observations,
    }


def add_checkpoint_io_experiment_values(
    new_data: dict,
    assignment: CheckpointIoExperimentAssignment,
    observation_id: str,
    primary_row: bool,
) -> None:
    """Attach intent-to-treat and deduplication fields to one result row."""
    new_data["s_checkpoint_io_experiment_version"] = assignment.version
    new_data["l_checkpoint_io_experiment_bucket"] = assignment.bucket
    new_data["s_checkpoint_io_experiment_assigned_arm"] = assignment.assigned_arm
    new_data["s_checkpoint_io_experiment_assignment_source"] = assignment.assignment_source
    new_data["l_checkpoint_io_experiment_pr_number"] = (
        assignment.pr_number if assignment.pr_number is not None else -1
    )
    new_data["l_checkpoint_io_experiment_root_build_number"] = (
        assignment.root_build_number if assignment.root_build_number is not None else -1
    )
    new_data["s_startup_observation_id"] = observation_id
    new_data["b_startup_observation_primary_row"] = primary_row


def classify_checkpoint_io_experiment(
    assignment: CheckpointIoExperimentAssignment,
    policies: List[dict],
) -> str:
    """Classify execution without moving auto fallbacks into the control arm."""
    if assignment.assigned_arm not in ("auto", "native") or not policies:
        return "unknown"
    required_fields = ("requested", "selected", "activated", "effective")
    if any(policy.get(field) is None for policy in policies for field in required_fields):
        return "unknown"
    values = {field: {policy[field] for policy in policies} for field in required_fields}
    if any(len(field_values) != 1 for field_values in values.values()):
        return "mixed"
    requested_policy = next(iter(values["requested"]))
    effective_policy = next(iter(values["effective"]))
    if requested_policy != assignment.assigned_arm:
        return "mixed"
    if assignment.assigned_arm == "auto":
        if effective_policy == "rank_striped_read_ahead":
            return "rank_striped_activated"
        if effective_policy == "native":
            return "auto_fallback"
    elif effective_policy == "native":
        return "native_control"
    return "mixed"


def add_startup_metric_values(
    new_data: dict,
    observations: List[dict],
    assignment: CheckpointIoExperimentAssignment,
    role: Optional[str] = None,
    expected_server_count: Optional[int] = None,
) -> None:
    """Add informational startup fields to one OpenSearch result row.

    Disaggregated serving can have several servers per role. The maximum time
    is recorded because the slowest server determines fleet readiness.
    """
    selected = [entry for entry in observations if role is None or entry.get("role") == role]
    if expected_server_count is None:
        expected_server_count = len(selected)
    if expected_server_count == 0 and not selected:
        return

    field_prefix = f"{role}_" if role else ""
    failed = [entry for entry in selected if entry.get("error")]
    new_data[f"l_{field_prefix}startup_metrics_expected_server_count"] = expected_server_count
    new_data[f"l_{field_prefix}startup_metrics_discovered_server_count"] = len(selected)
    new_data[f"l_{field_prefix}startup_metrics_failed_server_count"] = len(failed)
    new_data[f"b_{field_prefix}startup_metrics_collection_complete"] = (
        len(selected) == expected_server_count and not failed
    )

    successful = [entry for entry in selected if not entry.get("error")]
    collection_complete = (
        expected_server_count > 0 and len(successful) == expected_server_count and not failed
    )
    required_timings = (*CHECKPOINT_PIPELINE_PHASES, "total_model_loading_seconds")
    new_data[f"b_{field_prefix}startup_metrics_timing_complete"] = collection_complete and all(
        isinstance(value := entry.get("metrics", {}).get(name), (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
        for entry in successful
        for name in required_timings
    )
    new_data[f"b_{field_prefix}checkpoint_io_policy_complete"] = collection_complete and all(
        entry.get("metadata", {}).get("checkpoint_io_policy_source") == "server_info"
        and len(entry.get("checkpoint_io_policies", [])) == 1
        and _normalize_checkpoint_io_policy(entry["checkpoint_io_policies"][0]) is not None
        for entry in successful
    )
    metric_names = {name for entry in successful for name in entry.get("metrics", {})}
    for metric_name in metric_names:
        values = [entry.get("metrics", {}).get(metric_name) for entry in successful]
        numeric_values = [
            float(value)
            for value in values
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
        if numeric_values:
            new_data[f"d_{field_prefix}{metric_name}"] = max(numeric_values)

    metadata_names = {name for entry in successful for name in entry.get("metadata", {})}
    for metadata_name in sorted(set(STARTUP_METADATA_NAMES) | metadata_names):
        values = sorted(
            {
                str(entry.get("metadata", {}).get(metadata_name))
                for entry in successful
                if entry.get("metadata", {}).get(metadata_name)
            }
        )
        new_data[f"s_{field_prefix}{metadata_name}"] = ",".join(values) or "unknown"

    policies = [
        policy for entry in successful for policy in entry.get("checkpoint_io_policies", [])
    ]
    for policy_field in ("requested", "selected", "effective"):
        values = sorted(
            {str(policy[policy_field]) for policy in policies if policy.get(policy_field)}
        )
        new_data[f"s_{field_prefix}checkpoint_io_policy_{policy_field}"] = (
            ",".join(values) or "unknown"
        )
    activated = [
        policy["activated"] for policy in policies if isinstance(policy.get("activated"), bool)
    ]
    activated_values = set(activated)
    if not activated_values:
        activated_status = "unknown"
    elif len(activated_values) > 1:
        activated_status = "mixed"
    else:
        activated_status = str(next(iter(activated_values))).lower()
    new_data[f"s_{field_prefix}checkpoint_io_policy_activated"] = activated_status
    if activated:
        new_data[f"l_{field_prefix}checkpoint_io_policy_status_count"] = len(activated)
        new_data[f"l_{field_prefix}checkpoint_io_policy_activated_status_count"] = sum(activated)
    fallback_categories = sorted(
        {
            str(policy.get("fallback_category"))
            for policy in policies
            if policy.get("fallback_category")
        }
    )
    fallback_reasons = sorted(
        {
            _bounded_checkpoint_io_fallback_reason(str(policy.get("fallback_reason")))
            for policy in policies
            if policy.get("fallback_reason")
        }
    )[:CHECKPOINT_IO_FALLBACK_REASON_COUNT_LIMIT]
    new_data[f"s_{field_prefix}checkpoint_io_fallback_category"] = (
        ",".join(fallback_categories) or "unknown"
    )
    new_data[f"s_{field_prefix}checkpoint_io_fallback_reason"] = (
        " | ".join(fallback_reasons) or "unknown"
    )
    new_data[f"s_{field_prefix}checkpoint_io_experiment_classification"] = (
        classify_checkpoint_io_experiment(assignment, policies)
        if collection_complete and all(entry.get("checkpoint_io_policies") for entry in successful)
        else "unknown"
    )


# Name of the aggregated server in its warmup time file. A disagg worker uses
# its serving type instead (CTX_0, GEN_1, ...).
AGGREGATE_SERVER_NAME = "aggregate"
WARMUP_TIME_POLL_INTERVAL = 1.0


def _warmup_time_path(test_output_dir: str, server_name: str, server_idx: int) -> str:
    return os.path.join(test_output_dir, f"warmup_time.{server_name}.{server_idx}.json")


def write_warmup_time(
    test_output_dir: str, server_name: str, server_idx: int, warmup_time: float
) -> None:
    """Save a server's warmup time for the task that uploads the results.

    The warmup time is the seconds from the server's launch until its /health
    first returns 200, so it includes weight loading and the executor warmup.
    """
    print_info(f"{server_name} warmup time: {warmup_time:.1f}s")
    path = _warmup_time_path(test_output_dir, server_name, server_idx)
    fd, tmp_path = tempfile.mkstemp(
        dir=test_output_dir, prefix=f"{os.path.basename(path)}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output_file:
            json.dump({"warmup_time": warmup_time}, output_file)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def remove_warmup_time(test_output_dir: str, server_name: str, server_idx: int) -> None:
    """Remove the warmup time an earlier attempt saved.

    A retry reuses test_output_dir, and must never upload the previous attempt's value.
    """
    path = _warmup_time_path(test_output_dir, server_name, server_idx)
    if os.path.exists(path):
        os.remove(path)


def record_warmup_time(
    test_output_dir: str, server_name: str, server_idx: int, warmup_time: float
) -> None:
    """Save a server's warmup time for test_e2e, where the field is informational.

    A failure to save it leaves the row without the field instead of failing the benchmark.
    """
    try:
        write_warmup_time(test_output_dir, server_name, server_idx, warmup_time)
    except OSError as error:
        print_warning(f"Failed to save the {server_name} warmup time: {error}")


def warmup_time_fields(
    test_output_dir: str, server_idx: int, server_names: List[str]
) -> Dict[str, float]:
    """Return the OpenSearch fields of the warmup times these servers saved.

    The aggregated server's field is d_warmup_time, and a disagg worker's field
    carries the worker's name, e.g. d_gen_0_warmup_time. A server that saved no
    warmup time gets no field.
    """
    fields = {}
    for server_name in server_names:
        path = _warmup_time_path(test_output_dir, server_name, server_idx)
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as input_file:
                warmup_time = float(json.load(input_file)["warmup_time"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            print_warning(f"Failed to read the warmup time from {path}: {error}")
            continue
        prefix = "" if server_name == AGGREGATE_SERVER_NAME else f"{server_name.lower()}_"
        fields[f"d_{prefix}warmup_time"] = warmup_time
    return fields


def spans_nodes(server_config: "ServerConfig") -> bool:
    """Whether the server has more GPUs than a node."""
    return server_config.gpus > server_config.gpus_per_node


def is_multi_node_case(runtime: str, server_config: "ServerConfig") -> bool:
    """Whether the case runs on more than one node, which CI does alone in a stage.

    A disaggregated case gives each worker nodes of its own; any other case spans
    nodes when its server has more GPUs than a node. Only such a case uploads
    warmup time from test_e2e: a single-node stage runs several cases in one
    process, and each reuses the caches of the cases before it, so test_warmup
    measures single-node servers instead.
    """
    return runtime == "multi_node_disagg_server" or spans_nodes(server_config)


def _server_reports_healthy(addr_path: str) -> bool:
    """Return whether the server whose address is in addr_path answers /health with 200."""
    try:
        with open(addr_path, "r", encoding="utf-8") as addr_file:
            host, _, port = addr_file.read().strip().rpartition(":")
        if not port:
            return False
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=5) as response:
            return response.status == 200
    except (OSError, ValueError, http.client.HTTPException):
        # The address is not reported yet, the server is not listening yet, or
        # /health answers 503 while the server starts.
        return False


class WarmupTimeRecorder:
    """Save a server's warmup time from a background thread.

    For a disagg worker, whose task waits for the benchmark to finish instead of
    for its own server. addr_path is the file the server's host:port is (or will
    be) reported to. Stop the recorder before stopping the server, and before the
    test ends: integration tests fail on a thread that is still running.
    """

    def __init__(
        self,
        server_proc: subprocess.Popen,
        addr_path: str,
        launch_time: float,
        test_output_dir: str,
        server_name: str,
        server_idx: int,
    ):
        remove_warmup_time(test_output_dir, server_name, server_idx)
        self._stop_event = threading.Event()

        def record() -> None:
            while not self._stop_event.is_set() and server_proc.poll() is None:
                if _server_reports_healthy(addr_path):
                    record_warmup_time(
                        test_output_dir, server_name, server_idx, time.monotonic() - launch_time
                    )
                    return
                self._stop_event.wait(WARMUP_TIME_POLL_INTERVAL)

        self._thread = threading.Thread(target=record, name=f"warmup-time-{server_name}")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join()

    def __enter__(self) -> "WarmupTimeRecorder":
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()


#: Compile and tuning caches that a cold start must not inherit even where the
#: job sets an explicit path (CI points TLLM_AUTOTUNER_CACHE_PATH at one file for
#: a whole stage): each one that is set moves into the cold start's own directory.
#: The caches nobody sets derive from HOME, XDG_CACHE_HOME or TMPDIR, which a cold
#: start redirects too.
COLD_START_CACHE_ENV = (
    "TLLM_AUTOTUNER_CACHE_PATH",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "TORCH_EXTENSIONS_DIR",
    "DG_JIT_CACHE_DIR",
    "FLASHINFER_WORKSPACE_BASE",
    "CUDA_CACHE_PATH",
    "TRTLLM_CACHE_DIR",
    "TRTLLM_DG_CACHE_DIR",
    "TRTLLM_GEN_JIT_CACHE_DIR",
    "TRTLLM_CUTE_DSL_CACHE_DIR",
    "CUTE_DSL_CACHE_DIR",
    "MINFER_FMHA_CACHE_DIR",
    "MM_SPARSE_ATTN_AOT_CACHE",
)
#: Lets a server reuse the JIT builds of other processes.
COLD_START_UNSET_ENV = ("TLLM_JIT_SHARE_DIR",)
#: Default homes of those caches under HOME. One that grows during a cold start
#: is a cache the redirection missed.
COLD_START_WATCHED_HOME_PATHS = (
    ".cache/flashinfer",
    ".cache/minfer",
    ".cache/tensorrt_llm",
    ".cache/torch",
    ".cache/trtllm-gen",
    ".triton",
    ".nv/ComputeCache",
    ".deep_gemm",
)


def cold_start_env(env: Dict[str, str], cold_dir: str) -> Dict[str, str]:
    """Return env with every compile and tuning cache moved under the empty cold_dir."""
    env = dict(env)
    # One-letter names: MPI and ZeroMQ create Unix sockets under TMPDIR, and a
    # socket path may not exceed 107 bytes.
    for name, subdir in (("HOME", "h"), ("XDG_CACHE_HOME", "x"), ("TMPDIR", "t")):
        env[name] = os.path.join(cold_dir, subdir)
        os.makedirs(env[name])
    for name in COLD_START_CACHE_ENV:
        if name in env:
            env[name] = os.path.join(cold_dir, name.lower())
    for name in COLD_START_UNSET_ENV:
        env.pop(name, None)
    return env


def drop_page_cache(paths: List[str]) -> None:
    """Drop the page cache of every file under paths, so that a server reads them cold."""
    for path in paths:
        for dirpath, _, filenames in os.walk(path):
            for filename in filenames:
                try:
                    fd = os.open(os.path.join(dirpath, filename), os.O_RDONLY)
                except OSError:
                    continue
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
                finally:
                    os.close(fd)


def _tree_bytes(path: str) -> int:
    if not os.path.isdir(path):
        return os.path.getsize(path)
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for filename in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, filename)).st_size
            except OSError:
                pass
    return total


def _cache_footprint(cold_dir: str) -> Dict[str, int]:
    """Bytes in each place a cold start must not write to.

    The default cache homes, the explicitly set cache paths, and every entry of
    the temp dir but cold_dir.
    """
    home = os.path.expanduser("~")
    paths = [os.path.join(home, path) for path in COLD_START_WATCHED_HOME_PATHS]
    paths += [os.environ[name] for name in COLD_START_CACHE_ENV if name in os.environ]
    tmp = tempfile.gettempdir()
    paths += [os.path.join(tmp, name) for name in os.listdir(tmp)]
    footprint = {}
    for path in paths:
        if path != cold_dir and os.path.exists(path):
            try:
                footprint[path] = _tree_bytes(path)
            except OSError:
                pass
    return footprint


#: Seconds a cold-start server gets to exit after SIGTERM before it is killed.
SERVER_STOP_TIMEOUT = 300


def _stop_procs(procs: List[psutil.Process], timeout: float = 30) -> None:
    """Terminate ``procs``, then kill the ones still alive after ``timeout`` seconds."""
    for proc in procs:
        try:
            proc.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(procs, timeout=timeout)
    for proc in alive:
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=timeout)


def _terminate_descendants(skip_pids: set, timeout: float = 30) -> None:
    """Terminate this process's descendants except ``skip_pids``, then kill stragglers."""
    _stop_procs(
        [p for p in psutil.Process().children(recursive=True) if p.pid not in skip_pids],
        timeout,
    )


def _join_threads(threads: List[threading.Thread], timeout: float) -> None:
    """Join ``threads`` within one shared ``timeout`` budget."""
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))


def stop_server_tree(server_proc: subprocess.Popen, server_name: str) -> None:
    """Stop a server like ``stop_server``, then stop every descendant it started.

    The descendants are collected before the server is signaled, so the ones
    reparented after the server exits are still stopped.
    """
    try:
        descendants = psutil.Process(server_proc.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []
    stop_server(server_proc, server_name)
    _stop_procs(descendants)


def stop_server(server_proc: subprocess.Popen, server_name: str) -> None:
    """Stop a server with SIGTERM, and kill it if it has not exited within SERVER_STOP_TIMEOUT."""
    server_proc.terminate()
    try:
        server_proc.wait(timeout=SERVER_STOP_TIMEOUT)
    except subprocess.TimeoutExpired:
        print_warning(
            f"{server_name} did not exit {SERVER_STOP_TIMEOUT}s after SIGTERM; killing it"
        )
        server_proc.kill()
        server_proc.wait()


def run_cold_warmup(
    server_cmd: List[str],
    server_env: Dict[str, str],
    model_dirs: List[str],
    num_frontends: int,
    test_output_dir: str,
    server_name: str,
    server_idx: int,
) -> None:
    """Start a server cold, save its warmup time once /health returns 200, and stop it.

    Cold means no compile, tuning or page cache left by an earlier server of the
    same job: the checkpoint's page cache is dropped, and the server gets empty
    cache directories of its own, removed afterwards.
    """
    host = "localhost"
    addr_path = os.path.join(test_output_dir, f"trtllm-serve.{server_name}.{server_idx}.addr")
    log_path = os.path.join(test_output_dir, f"trtllm-serve.{server_name}.{server_idx}.log")
    if os.path.exists(addr_path):
        os.remove(addr_path)
    remove_warmup_time(test_output_dir, server_name, server_idx)
    if num_frontends > 1:
        port = reserve_multi_frontend_port(host)
        cmd = add_host_port_to_cmd(server_cmd, host, port)
        publish_addr_file(addr_path, host, port)
    else:
        cmd = add_host_port_to_cmd(server_cmd, host, 0) + ["--report_addr", addr_path]
    timeout = min(DEFAULT_TIMEOUT, server_ready_timeout(AGG_SERVER_READY_TIMEOUT, "AGG"))

    drop_page_cache(model_dirs)
    cold_dir = tempfile.mkdtemp(prefix="psc_")
    try:
        footprint = _cache_footprint(cold_dir)
        env = cold_start_env({**os.environ, **server_env}, cold_dir)
        server_proc = None
        print_info(f"Starting {server_name} cold, caches in {cold_dir}. cmd is {cmd}")
        try:
            with open(log_path, "w") as log_file:
                launch_time = time.monotonic()
                server_proc = subprocess.Popen(
                    cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT
                )
                _, port = wait_for_reported_addr(addr_path, timeout, server_proc)
                wait_for_endpoint_ready(
                    f"http://{host}:{port}/health",
                    timeout=timeout,
                    check_files=[log_path],
                    server_proc=server_proc,
                )
                write_warmup_time(
                    test_output_dir, server_name, server_idx, time.monotonic() - launch_time
                )
        except Exception as error:
            report_error(error_msg=error, log_files=[log_path])
            raise
        finally:
            if server_proc is not None:
                stop_server(server_proc, server_name)
    finally:
        shutil.rmtree(cold_dir, ignore_errors=True)

    grown = [
        path for path, size in _cache_footprint(cold_dir).items() if size > footprint.get(path, -1)
    ]
    if grown:
        print_warning(
            f"{server_name} wrote outside its cold cache directory, so its warmup "
            f"time may not be a cold start: {grown}"
        )


def get_model_dir(model_name: str) -> str:
    """Get model directory path from model name."""
    if model_name in MODEL_PATH_DICT:
        return os.path.join(llm_models_root(), MODEL_PATH_DICT[model_name])
    return ""


def get_dataset_dir(dataset_file: Optional[str]) -> str:
    """Get dataset directory path from dataset file."""
    if not dataset_file or dataset_file == "<dataset_file>":
        return ""

    # return os.path.join(llm_models_root(), "datasets", "ShareGPT_V3_unfiltered_cleaned_split.json")
    llm_models_path = os.path.join(llm_models_root(), dataset_file)
    if os.path.exists(llm_models_path):
        return llm_models_path
    elif os.path.exists(dataset_file):
        return dataset_file
    else:
        print_info(f"Dataset file not found in {llm_models_path} and {dataset_file}")
        return ""


def to_env_dict(env_vars: str) -> Dict[str, str]:
    """Convert env vars string to dict."""
    env = {}
    for env_var in env_vars.split():
        if "=" in env_var:
            key, value = env_var.split("=", 1)
            env[key] = value
    return env


RELEASE_CHECKPOINT_PAGE_CACHE_ENV = "TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE"
# GPU types whose servers the release turns on for by default, on a node whose
# Lustre client drops a file's cached pages once its lock has been idle for at
# most RELEASE_CHECKPOINT_PAGE_CACHE_MAX_LOCK_AGE_MS: for a server started
# shortly before, that drop, and the compaction of the freed memory, land in
# its measurement.
RELEASE_CHECKPOINT_PAGE_CACHE_GPU_TYPES = ("gb300",)
RELEASE_CHECKPOINT_PAGE_CACHE_MAX_LOCK_AGE_MS = 10 * 60 * 1000


def lustre_lock_max_age_ms() -> Optional[int]:
    """The shortest lock lifetime (lru_max_age, ms) of this node's Lustre client.

    None without a Lustre client.
    """
    ages = []
    for path in glob.glob("/sys/fs/lustre/ldlm/namespaces/*/lru_max_age"):
        try:
            with open(path) as f:
                ages.append(int(f.read().strip()))
        except (OSError, ValueError):
            continue
    return min(ages) if ages else None


def default_release_checkpoint_page_cache(gpu_type: str) -> Optional[str]:
    """TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE for servers whose YAML does not set it.

    The job's own value when it exports one, else "1" for the GPU types above on
    a node whose Lustre client ages idle locks out within the limit above.
    """
    value = os.environ.get(RELEASE_CHECKPOINT_PAGE_CACHE_ENV)
    if value is not None:
        return value
    if gpu_type not in RELEASE_CHECKPOINT_PAGE_CACHE_GPU_TYPES:
        return None
    max_age_ms = lustre_lock_max_age_ms()
    if max_age_ms is None or max_age_ms > RELEASE_CHECKPOINT_PAGE_CACHE_MAX_LOCK_AGE_MS:
        return None
    return "1"


# AgentX knobs a ctx_only lane overrides on top of the yaml's client_env_var.
# One ctx server must prefill every trajectory's full-length snapshot primer
# before aiperf measures anything (DSv4 24-GPU: 1232 primers, ~45 min on one
# 8-GPU server), so the optional cache-pressure warmup stage after them is
# dropped and the window is halved to fit a CI stage. 1800 s is above the
# agentx scenario's 900 s minimum, so the export stays submission_valid.
AGENTX_CTX_ONLY_CLIENT_ENV = {"AGENTX_WARMUP_PER_LANE": "0", "AGENTX_DURATION": "1800"}


def agentx_ctx_only_client_env(env_vars: str) -> str:
    """The yaml's agentx client_env_var with the ctx_only overrides applied."""
    env = to_env_dict(env_vars)
    env.update(AGENTX_CTX_ONLY_CLIENT_ENV)
    return " ".join(f"{key}={value}" for key, value in env.items())


def force_num_accepted_tokens_from_env_str(env_vars: str) -> int:
    """Extract TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS from a space-separated KEY=val env-var string.

    Returns 0 when not set.

    The runtime accepts a fractional value (see get_force_num_accepted_tokens_float
    in tensorrt_llm), so parse as float first and truncate. The return value is
    uploaded as l_force_num_accepted_tokens, which is a long, so a fractional
    setting is not preserved in the record. It is reported rather than matched on:
    case identity is keyed on the test case name, so two lanes differing solely in
    the fractional part are already separate cases by name.
    """
    val = to_env_dict(env_vars).get("TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS")
    return int(float(val)) if val is not None else 0


def get_node_address() -> str:
    """Return the address this node's servers bind and publish to the other roles.

    An IP rather than the hostname, so neither binding it nor dialing a published
    address needs DNS. get_local_ip() returns loopback when it finds no routable
    interface, and its hostname-lookup fallback can return a link-local address;
    other nodes cannot dial either, so the hostname is used instead.
    """
    hostname = socket.gethostname()
    ip = get_local_ip()
    address = ipaddress.ip_address(ip)
    if address.is_loopback or address.is_link_local:
        print_warning(f"No routable IP found on {hostname}; using the hostname instead")
        return hostname
    print_info(f"Using {ip} as the server address of {hostname}")
    return ip


def add_host_port_to_cmd(cmd: List[str], host: str, port: int) -> List[str]:
    """Add host and port to command."""
    return cmd + ["--host", host, "--port", str(port)]


# Ports reserved for multi-frontend servers. Module-level so a reservation is
# never garbage-collected: closing the socket would release the port and reopen
# the very race the reservation exists to close.
_RESERVED_PORT_SOCKETS: List[socket.socket] = []


def reserve_multi_frontend_port(host: str) -> int:
    """Reserve a port for a server that runs several HTTP frontends.

    trtllm-serve rejects port 0 / --report_addr when num_serve_frontends > 1:
    the extra frontends re-exec the command line verbatim, so with port 0 each
    would bind its *own* kernel-assigned port instead of sharing one, and each
    would republish its address, leaving the reader with whichever wrote last.
    The port therefore has to be chosen on this side.

    Choosing it by binding and closing would reopen exactly the window the port-0
    scheme was introduced to remove -- anything on the node could take the port
    between the probe and the server's bind. So the socket stays bound instead.
    In multi-frontend mode every frontend binds with SO_REUSEPORT (see
    launch_server), and Linux lets same-uid SO_REUSEPORT sockets share a port
    provided the *first* binder set the flag, which this one does. Before that,
    the launcher probes the port with a plain SO_REUSEADDR bind to refuse a port
    another server already uses (_reserve_multi_frontend_port in serve.py). That
    probe fails with EADDRINUSE against a bound socket that did not set
    SO_REUSEADDR, so this one sets it too; another server still fails the probe,
    because its sockets are listening. So the reservation is transparent to the
    server while still refusing a bind() without SO_REUSEADDR from an unrelated
    process on the node. The reservation is not exclusive: a process that sets
    SO_REUSEADDR can bind the port too, and if it then listens, the launcher's
    probe fails loudly.

    The socket is deliberately never listen()ed: only *listening* SO_REUSEPORT
    sockets join the kernel's accept load-balancing group, so a bound-only socket
    holds the port without ever swallowing a request.
    """
    # Mirror launch_server's family choice; a reservation in a different address
    # family than the server's bind would not share the port.
    addr_info = socket.getaddrinfo(host, 0, socket.AF_UNSPEC, socket.SOCK_STREAM)
    family = (
        socket.AF_INET6
        if addr_info and all(info[0] == socket.AF_INET6 for info in addr_info)
        else socket.AF_INET
    )
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, 0))
    port = sock.getsockname()[1]
    _RESERVED_PORT_SOCKETS.append(sock)
    print_info(
        f"Reserved multi-frontend port {host}:{port} (holding SO_REUSEPORT+SO_REUSEADDR socket)"
    )
    return port


def reserve_mpi_worker_port(host: str, purpose: str = "MPI worker") -> int:
    """Reserve a port for a `trtllm-serve disaggregated_mpi_worker` instance.

    That entry point reads every instance's host:port from its config file and
    has no --report_addr, so the port has to be chosen on this side. As in
    reserve_multi_frontend_port, the socket stays bound so nothing else on the
    node can take the port. It is bound with SO_REUSEADDR and never listen()ed,
    which lets launch_server's own SO_REUSEADDR bind of the same port succeed
    while a plain bind() from any other process is still refused. A disagg
    server fleet's coordinator binds its port the same way, so its port is
    reserved here too (``purpose`` only names the port in the log).
    """
    addr_info = socket.getaddrinfo(host, 0, socket.AF_UNSPEC, socket.SOCK_STREAM)
    family = (
        socket.AF_INET6
        if addr_info and all(info[0] == socket.AF_INET6 for info in addr_info)
        else socket.AF_INET
    )
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, 0))
    port = sock.getsockname()[1]
    _RESERVED_PORT_SOCKETS.append(sock)
    print_info(f"Reserved {purpose} port {host}:{port} (holding SO_REUSEADDR socket)")
    return port


def publish_addr_file(path: str, host: str, port: int) -> None:
    """Write "host:port" to *path* the way trtllm-serve's --report_addr does.

    Used when this side picked the port (multi-frontend), so the disagg server's
    hostname-file reader needs no special case. The write is atomic
    (temp file in the same directory, then rename) with a ".tmp" suffix: the
    reader counts only ".txt" entries, and a partial read on the shared
    filesystem these tests coordinate through would be parsed as a URL.
    """
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    # Bracket IPv6 literals so the value is a usable URL authority: readers build
    # "http://<reported>/..." from it verbatim.
    reported_host = f"[{host}]" if ":" in host else host
    fd, tmp_path = tempfile.mkstemp(dir=parent, prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as addr_file:
            addr_file.write(f"{reported_host}:{port}\n")
            addr_file.flush()
            os.fsync(addr_file.fileno())
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _run_benchmark_with_log(
    cmd: List[str], env: Dict[str, str], log_path: str, timeout: float = DEFAULT_TIMEOUT
) -> str:
    """Run a benchmark while streaming its combined output to an artifact log.

    Args:
        cmd: Benchmark command line.
        env: Subprocess environment; PYTHONUNBUFFERED=1 is added if unset.
        log_path: File that receives the combined stdout and stderr.
        timeout: Seconds before the benchmark is killed.

    Returns:
        The combined output, decoded as UTF-8.

    Raises:
        subprocess.CalledProcessError: The benchmark exited non-zero.
        subprocess.TimeoutExpired: The benchmark ran longer than ``timeout``.
    """
    benchmark_env = env.copy()
    benchmark_env.setdefault("PYTHONUNBUFFERED", "1")
    with open(log_path, "wb") as log_file:
        result = subprocess.run(
            cmd,
            env=benchmark_env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=timeout,
        )

    with open(log_path, "rb") as log_file:
        raw_output = log_file.read()

    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd, output=raw_output)

    return raw_output.decode("utf-8", errors="replace")


def warmup_pass_log_path(test_output_dir: str, server_idx: int, client_idx: int) -> str:
    """Log of the warmup pass that precedes client ``client_idx`` of server ``server_idx``."""
    return os.path.join(
        test_output_dir, f"trtllm-benchmark-warmup-pass.{server_idx}.{client_idx}.log"
    )


def warmup_pass_logs(test_output_dir: str, server_idx: int) -> List[str]:
    """Every warmup pass log present for server ``server_idx``."""
    return sorted(
        glob.glob(os.path.join(test_output_dir, f"trtllm-benchmark-warmup-pass.{server_idx}.*.log"))
    )


def warmup_pass_requests_for(
    client_config: Optional["ClientConfig"], benchmark_mode: Optional[str]
) -> int:
    """Requests in the warmup pass before this client, or 0 when it gets none.

    Args:
        client_config: The measured client's config; None gets no pass.
        benchmark_mode: The case's benchmark mode; None or "" for a plain
            aggregated case.
    """
    if (
        client_config is None
        or not warmup_pass_enabled()
        or not warmup_pass_applies(benchmark_mode)
    ):
        return 0
    return client_config.warmup_pass_requests


def warmup_pass_plan_for(
    client_configs: List[Optional["ClientConfig"]],
    benchmark_mode: Optional[str],
    time_breakdown: bool,
) -> List[int]:
    """Warmup pass size for each client of one server, in run order; 0 for none.

    The run loops send these passes and the uploaded rows report them. While the
    time breakdown is collected, only the first measured client gets one; see
    warmup_pass_plan.

    Args:
        client_configs: The server's client configs in run order; None entries are
            measured clients without a config.
        benchmark_mode: The case's benchmark mode; None or "" for a plain
            aggregated case.
        time_breakdown: Whether the time breakdown is collected for the server.
    """
    return warmup_pass_plan(
        [warmup_pass_requests_for(config, benchmark_mode) for config in client_configs],
        [config is None or not config.only_run_accuracy for config in client_configs],
        time_breakdown,
    )


def warn_skipped_warmup_pass(client_idx: int) -> None:
    """Log that a client gets no warmup pass because the time breakdown is on."""
    print_warning(
        f"Warmup pass: none before client {client_idx}. With the time breakdown on, only "
        "the first measured client gets one: the breakdown cannot leave out the records "
        "of a later pass, so they would count as measured."
    )


def run_warmup_pass(
    client_cmd: List[str],
    client_config: "ClientConfig",
    num_requests: int,
    hostname: str,
    port: int,
    log_path: str,
    timeout: float,
) -> int:
    """Send the warmup pass for one measured client; see warmup_pass.py.

    Args:
        client_cmd: The measured client's command, without host and port.
        client_config: The measured client's config; its env is reused.
        num_requests: Requests to send, from warmup_pass_requests_for.
        hostname: Server host.
        port: Server port.
        log_path: File that receives the pass's output.
        timeout: Seconds before the pass is killed.

    Returns:
        The number of warmup requests that succeeded.

    Raises:
        RuntimeError: benchmark_serving exited non-zero, timed out, or had every
            request fail.
    """
    env = copy.deepcopy(os.environ)
    env.update(client_config.to_env())
    return send_warmup_pass(
        add_host_port_to_cmd(build_warmup_pass_cmd(client_cmd, num_requests), hostname, port),
        num_requests,
        run_benchmark=lambda cmd: _run_benchmark_with_log(cmd, env, log_path, timeout=timeout),
        log_path=log_path,
        timeout=timeout,
        log_info=print_info,
        log_warning=print_warning,
    )


def wait_for_unmeasured_line_counts(
    perf_metrics_output_dir: str, num_unmeasured_requests: int
) -> Dict[str, int]:
    """Wait for the un-measured requests' perf_metrics records; return per-file line counts.

    The time breakdown skips this many leading lines per file, so a warmup record
    written after this snapshot would count as measured. Each server queues a
    request's record before it finishes answering that request, so every warmup
    record is already queued when the warmup client exits; this waits for them to
    be written. First, one server role must hold num_unmeasured_requests records,
    summed over its files: each role (the disagg server, the ctx workers, the gen
    workers, or an aggregated server) sees every request, but writes one file per
    instance and per frontend process. Then the files must hold still for
    PERF_METRICS_SETTLE_SECONDS, so the other roles' queued records are written
    too.

    Args:
        perf_metrics_output_dir: Directory the servers write perf_metrics JSONLs to.
        num_unmeasured_requests: Requests that succeeded before the measured client
            started (connection warmup and warmup pass).

    Returns:
        Line count per perf_metrics JSONL basename.

    Raises:
        RuntimeError: That did not happen within PERF_METRICS_SETTLE_TIMEOUT.
    """
    _, settle_info = wait_for_perf_metrics_files(
        perf_metrics_output_dir,
        expected_requests=num_unmeasured_requests,
        wait_for_expected_requests=True,
        stable_seconds=PERF_METRICS_SETTLE_SECONDS,
        timeout_seconds=PERF_METRICS_SETTLE_TIMEOUT,
    )
    if not settle_info["stable"]:
        raise RuntimeError(
            f"Expected {num_unmeasured_requests} warmup records from one server role "
            f"under {perf_metrics_output_dir}, but the perf_metrics files did not reach "
            f"that count and stop growing within {PERF_METRICS_SETTLE_TIMEOUT:.0f}s "
            f"(line counts: {settle_info['line_counts']}). Failing so that late warmup "
            "records are not counted as measured in d_tb_*."
        )
    return settle_info["line_counts"]


class ServerConfig:
    """Configurations of trtllm-server."""

    def __init__(
        self,
        server_config_data: dict,
        env_vars: str = "",
        checkpoint_io_experiment: Optional[CheckpointIoExperimentAssignment] = None,
    ):
        # Extract required fields
        self.concurrency = server_config_data.get("concurrency", 1)
        self.model_name = server_config_data["model_name"]
        self.model_path = ""
        self.env_vars = env_vars
        self.checkpoint_io_experiment = checkpoint_io_experiment or (
            _unassigned_checkpoint_io_experiment("not_assigned")
        )
        self.force_num_accepted_tokens = force_num_accepted_tokens_from_env_str(env_vars)
        self.disagg_run_type = server_config_data.get("disagg_run_type", "aggr")

        # Extract optional fields with defaults
        self.tp = server_config_data.get("tensor_parallel_size", 1)
        self.ep = server_config_data.get("moe_expert_parallel_size", 1)
        self.pp = server_config_data.get("pipeline_parallel_size", 1)
        self.cp = server_config_data.get("context_parallel_size", 1)
        self.gpus = server_config_data.get("gpus", self.tp * self.cp * self.pp)
        self.gpus_per_node = server_config_data.get("gpus_per_node", 0) or self.gpus
        self.max_num_tokens = server_config_data.get("max_num_tokens", 2048)
        self.max_batch_size = server_config_data.get("max_batch_size", 512)
        self.max_seq_len = server_config_data.get("max_seq_len", 0)
        self.disable_overlap_scheduler = server_config_data.get("disable_overlap_scheduler", False)
        self.num_postprocess_workers = server_config_data.get("num_postprocess_workers", 0)
        self.stream_interval = server_config_data.get("stream_interval", 10)
        self.print_iter_log = server_config_data.get("print_iter_log", False)
        self.attn_backend = server_config_data.get("attn_backend", "TRTLLM")
        self.enable_chunked_prefill = server_config_data.get("enable_chunked_prefill", False)
        self.enable_attention_dp = server_config_data.get("enable_attention_dp", False)
        self.trust_remote_code = server_config_data.get("trust_remote_code", False)
        self.enable_lm_head_tp_in_adp = server_config_data.get("enable_lm_head_tp_in_adp", False)
        self.backend = server_config_data.get("backend", "pytorch")
        self.extra_llm_api_config_path = server_config_data.get("extra_llm_api_config_path", "")

        # attention_dp_config
        attention_dp_config = server_config_data.get("attention_dp_config", {})
        self.attention_dp_balance = attention_dp_config.get("enable_balance", False)
        self.batching_wait_iters = attention_dp_config.get("batching_wait_iters", 0)
        self.timeout_iters = attention_dp_config.get("timeout_iters", 60)

        # moe_config
        moe_config = server_config_data.get("moe_config", {})
        self.moe_backend = moe_config.get("backend", "")
        self.moe_max_num_tokens = moe_config.get("max_num_tokens", 0)
        self.use_low_precision_moe_combine = moe_config.get("use_low_precision_moe_combine", False)
        load_balancer_config = moe_config.get("load_balancer", {})
        # load_balancer may be either an inline dict (num_slots + layer_updates_per_iter)
        # or a path string to an offline-eplb YAML that the TRT-LLM engine loads at
        # runtime. When it is a string, skip the inline attribute extraction — those
        # metrics live inside the referenced YAML and aren't scraped by perf-sanity.
        if isinstance(load_balancer_config, str):
            self.load_balancer_num_slots = 0
            self.load_balancer_layer_updates_per_iter = 0
        else:
            self.load_balancer_num_slots = load_balancer_config.get("num_slots", 0)
            self.load_balancer_layer_updates_per_iter = load_balancer_config.get(
                "layer_updates_per_iter", 0
            )

        # cuda_graph_config
        cuda_graph_config = server_config_data.get("cuda_graph_config", {})
        self.enable_cuda_graph = False
        if cuda_graph_config:
            self.enable_cuda_graph = True
            self.enable_padding = cuda_graph_config.get("enable_padding", True)
            self.cuda_graph_batch_sizes = cuda_graph_config.get("batch_sizes", [])
            self.cuda_graph_max_batch_size = cuda_graph_config.get("max_batch_size", 0)
        else:
            self.enable_padding = True
            self.cuda_graph_batch_sizes = []
            self.cuda_graph_max_batch_size = 0

        # kv_cache_config
        kv_cache_config = server_config_data.get("kv_cache_config", {})
        self.kv_cache_dtype = kv_cache_config.get("dtype", "fp8")
        self.enable_block_reuse = kv_cache_config.get("enable_block_reuse", False)
        self.free_gpu_memory_fraction = kv_cache_config.get("free_gpu_memory_fraction", 0.8)

        # cache_transceiver_config
        cache_transceiver_config = server_config_data.get("cache_transceiver_config", {})
        self.cache_transceiver_backend = cache_transceiver_config.get("backend", "")
        self.cache_transceiver_max_tokens_in_buffer = cache_transceiver_config.get(
            "max_tokens_in_buffer", 0
        )

        # Generate default name if not provided
        self.name = server_config_data.get("name", "")
        if not self.name:
            self.name = (
                f"{self.model_name}_tp{self.tp}_ep{self.ep}_pp{self.pp}_cp{self.cp}"
                f"_bs{self.max_batch_size}_attn{self.attn_backend}_moe{self.moe_backend}"
            )
            if self.cache_transceiver_backend:
                self.name += f"_spec{self.cache_transceiver_backend}"

        # speculative_config
        speculative_config = server_config_data.get("speculative_config", {})
        self.spec_decoding_type = speculative_config.get("decoding_type", "")
        # MTP user config migrated from num_nextn_predict_layers to max_draft_len.
        # Keep both DB field names populated for perf/baseline compatibility while
        # the surrounding reporting pipeline transitions to l_max_draft_len.
        self.max_draft_len = speculative_config.get(
            "max_draft_len", speculative_config.get("num_nextn_predict_layers", 0)
        )
        eagle3_value = speculative_config.get("eagle3_layers_to_capture", [])
        if isinstance(eagle3_value, int):
            self.eagle3_layers_to_capture = [eagle3_value]
        elif isinstance(eagle3_value, list):
            self.eagle3_layers_to_capture = eagle3_value
        else:
            self.eagle3_layers_to_capture = []
        self.speculative_model = speculative_config.get("speculative_model", "")
        self.eagle3_one_model = speculative_config.get("eagle3_one_model", False)

        # match_mode: "config" (default) or "scenario"
        self.match_mode = server_config_data.get("match_mode", "config")

        # Store filtered config for extra_llm_api_config
        exclude_keys = [
            "mode",
            "concurrency",
            "name",
            "model_name",
            "disagg_run_type",
            "gpus",
            "gpus_per_node",
            "match_mode",
            "client_configs",
            "breakdown_configs",
            "backend",
            "extra_llm_api_config_path",
            "server_env_var",
        ]
        self.extra_llm_api_config_data = {
            k: v for k, v in server_config_data.items() if k not in exclude_keys
        }

        # Not a recognized field, so it rides through in extra_llm_api_config_data
        # to the engine. Read it out here too: K > 1 HTTP frontends against one
        # executor is incompatible with the port-0 launch scheme, so the launcher
        # has to know the count before it builds the command line.
        self.num_serve_frontends = self.extra_llm_api_config_data.get("num_serve_frontends", 1)

    def to_cmd(
        self, output_dir: str, numa_bind: bool = False, disagg_serving_type: str = ""
    ) -> List[str]:
        """Generate server command."""
        model_dir = get_model_dir(self.model_name)
        self.model_path = model_dir if os.path.exists(model_dir) else self.model_name
        config_filename = f"extra-llm-api-config.{self.disagg_run_type}.{self.name}.yml"
        config_path = os.path.join(output_dir, config_filename)

        numa_bind_cmd = []
        if numa_bind:
            numa_bind_cmd = ["numactl", "-m 0,1"]

        cmd = numa_bind_cmd + [
            "trtllm-serve",
            self.model_path,
            "--backend",
            self.backend,
            "--config",
            config_path,
        ]
        return cmd

    def breakdown_cases_path(self, output_dir: str) -> str:
        """Where ``_get_aggr_commands`` writes this server config's ``breakdown_configs``."""
        return os.path.join(
            output_dir, f"e2e-breakdown-cases.{self.disagg_run_type}.{self.name}.yml"
        )

    def to_breakdown_cmd(self, output_dir: str) -> List[str]:
        """The E2E breakdown tool's command for this server config's ``breakdown_configs``.

        It reads the engine configuration and the cases from the files that
        ``_get_aggr_commands`` writes to ``output_dir``, and writes its full result there.
        """
        model_dir = get_model_dir(self.model_name)
        self.model_path = model_dir if os.path.exists(model_dir) else self.model_name
        stem = f"{self.disagg_run_type}.{self.name}"
        return [
            sys.executable,
            "-m",
            "tensorrt_llm.tools.e2e_breakdown",
            "--model",
            self.model_path,
            "--config",
            os.path.join(output_dir, f"extra-llm-api-config.{stem}.yml"),
            "--cases",
            self.breakdown_cases_path(output_dir),
            "--breakdown-dir",
            E2E_BREAKDOWN_MODULES_DIR,
            "--output",
            os.path.join(output_dir, f"e2e-breakdown.{stem}.json"),
        ]

    def to_env(self) -> Dict[str, str]:
        return to_env_dict(self.env_vars)

    def to_db_data(self) -> dict:
        """Convert ServerConfig to database data."""
        db_data = {
            "s_server_name": self.name,
            "s_model_name": self.model_name.lower(),
            "l_gpus": self.gpus,
            "l_tp": self.tp,
            "l_ep": self.ep,
            "l_pp": self.pp,
            "l_cp": self.cp,
            "l_gpus_per_node": self.gpus_per_node,
            "l_max_num_tokens": self.max_num_tokens,
            "l_max_batch_size": self.max_batch_size,
            "l_max_seq_len": self.max_seq_len,
            "b_disable_overlap_scheduler": self.disable_overlap_scheduler,
            "l_num_postprocess_workers": self.num_postprocess_workers,
            "l_stream_interval": self.stream_interval,
            "s_attn_backend": self.attn_backend,
            "b_enable_chunked_prefill": self.enable_chunked_prefill,
            "b_enable_attention_dp": self.enable_attention_dp,
            "b_trust_remote_code": self.trust_remote_code,
            "b_enable_lm_head_tp_in_adp": self.enable_lm_head_tp_in_adp,
            "s_serving_backend": self.backend,
            # attention_dp_config
            "b_attention_dp_balance": self.attention_dp_balance,
            "l_batching_wait_iters": self.batching_wait_iters,
            "l_timeout_iters": self.timeout_iters,
            # moe_config
            "s_moe_backend": self.moe_backend,
            "l_moe_max_num_tokens": self.moe_max_num_tokens,
            "b_use_low_precision_moe_combine": self.use_low_precision_moe_combine,
            "l_load_balancer_num_slots": self.load_balancer_num_slots,
            "l_load_balancer_layer_updates_per_iter": self.load_balancer_layer_updates_per_iter,
            # cuda_graph_config
            "b_enable_cuda_graph": self.enable_cuda_graph,
            "b_enable_padding": self.enable_padding,
            "l_cuda_graph_max_batch_size": self.cuda_graph_max_batch_size,
            "s_cuda_graph_batch_sizes": ",".join(map(str, self.cuda_graph_batch_sizes)),
            # kv_cache_config
            "s_kv_cache_dtype": self.kv_cache_dtype,
            "b_enable_block_reuse": self.enable_block_reuse,
            "d_free_gpu_memory_fraction": self.free_gpu_memory_fraction,
            # cache_transceiver_config
            "s_cache_transceiver_backend": self.cache_transceiver_backend,
            "l_cache_transceiver_max_tokens_in_buffer": self.cache_transceiver_max_tokens_in_buffer,
            # speculative_config
            "s_spec_decoding_type": self.spec_decoding_type,
            "l_num_nextn_predict_layers": self.max_draft_len,
            "s_eagle3_layers_to_capture": ",".join(map(str, self.eagle3_layers_to_capture)),
            "l_max_draft_len": self.max_draft_len,
            "l_force_num_accepted_tokens": self.force_num_accepted_tokens,
            "s_speculative_model_dir": self.speculative_model,
            "b_eagle3_one_model": self.eagle3_one_model,
            "s_server_log_link": "",
            "s_server_env_var": self.env_vars,
        }
        return db_data

    def merged_llm_api_config_data(self) -> dict:
        """LLM API fields the worker receives: the perf YAML over the external config."""
        config_data = dict(self.extra_llm_api_config_data)
        if self.extra_llm_api_config_path:
            config_path = self.extra_llm_api_config_path
            if not os.path.isabs(config_path):
                config_path = os.path.join(get_llm_root(), config_path)
            with open(config_path, "r") as f:
                external_config = yaml.safe_load(f) or {}
            # Fields in extra_llm_api_config_data (from perf YAML) take precedence
            config_data = {**external_config, **config_data}
        return config_data

    def generate_extra_llm_api_config(
        self, page_cache_release_default: Optional[str] = None
    ) -> str:
        """Generate extra-llm-api-config.yml content.

        ``page_cache_release_default`` is TRTLLM_RELEASE_CHECKPOINT_PAGE_CACHE
        unless this server's env_vars set it.
        """
        config_data = self.merged_llm_api_config_data()

        # Drop the checkpoint's page cache during startup, so that neither the
        # file system's delayed drop nor the kernel's compaction of the freed
        # memory lands in a measurement. Set through env_overrides, which every
        # rank applies before loading: the MPI ranks of a multi-node server do
        # not inherit this process's environment.
        release = to_env_dict(self.env_vars).get(
            RELEASE_CHECKPOINT_PAGE_CACHE_ENV, page_cache_release_default
        )
        if release is not None:
            env_overrides = dict(config_data.get("env_overrides") or {})
            env_overrides.setdefault(RELEASE_CHECKPOINT_PAGE_CACHE_ENV, release)
            config_data["env_overrides"] = env_overrides

        # Handle speculative_model path conversion
        if (
            "speculative_config" in config_data
            and "speculative_model" in config_data["speculative_config"]
        ):
            spec_model = config_data["speculative_config"]["speculative_model"]
            if spec_model:
                config_data["speculative_config"]["speculative_model"] = os.path.join(
                    llm_models_root(), spec_model
                )

        # Resolve `moe_config.load_balancer` when it is a repo-relative path
        # string. The TRT-LLM engine accepts either a dict (inline) or a path
        # to an offline-eplb YAML. Absolute paths and dicts are left alone.
        moe_cfg = config_data.get("moe_config")
        if isinstance(moe_cfg, dict):
            lb = moe_cfg.get("load_balancer")
            if isinstance(lb, str) and lb and not os.path.isabs(lb):
                moe_cfg["load_balancer"] = os.path.join(get_llm_root(), lb)

        return yaml.dump(config_data, default_flow_style=False, sort_keys=False)


class AccuracyConfig:
    """Accuracy test configuration (lm_eval against the running server).

    Shape mirrors the existing top-level `accuracy:` block in disagg yamls:
        enable_accuracy_test: bool
        env_var: dict[str, str]
        tasks:
          <task_name>:
            model: local-completions | local-chat-completions
            model_args_extra: str
            extra_kwargs: dict   # forwarded to lm_eval as --<k> <v>
    """

    _ENDPOINT_MAP = {
        "local-completions": "v1/completions",
        "local-chat-completions": "v1/chat/completions",
    }

    def __init__(self, accuracy_data: dict):
        self.enable_accuracy_test = bool(accuracy_data.get("enable_accuracy_test", False))
        self.env_var = dict(accuracy_data.get("env_var") or {})
        self.tasks = dict(accuracy_data.get("tasks") or {})

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> Optional["AccuracyConfig"]:
        if not data:
            return None
        # Short-circuit when accuracy is disabled so we don't try to parse
        # legacy-shape `tasks:` (a string instead of the expected dict).
        if not bool(data.get("enable_accuracy_test", False)):
            return None
        return cls(data)

    def build_lm_eval_invocations(
        self,
        model_name: str,
        server_hostname: str,
        server_port: int,
        output_dir: str,
        server_idx: int,
    ) -> List[Tuple[List[str], str, Dict[str, str], str]]:
        """Build (cmd, log_file, env, task_name) tuples for each configured task."""
        model_path = get_model_dir(model_name)
        invocations = []
        for task_name, task_cfg in self.tasks.items():
            model_type = task_cfg.get("model", "local-completions")
            model_args_extra = task_cfg.get("model_args_extra", "")
            extra_kwargs = dict(task_cfg.get("extra_kwargs") or {})
            base_url = (
                f"http://{server_hostname}:{server_port}/"
                f"{self._ENDPOINT_MAP.get(model_type, 'v1/completions')}"
            )
            model_args = f"model={model_path},base_url={base_url},{model_args_extra}"

            acc_output_dir = os.path.join(output_dir, f"accuracy_eval_{task_name}.{server_idx}")
            log_file = os.path.join(output_dir, f"accuracy_eval_{task_name}.{server_idx}.log")
            os.makedirs(acc_output_dir, exist_ok=True)

            cmd = [
                "lm_eval",
                "--model",
                model_type,
                "--tasks",
                task_name,
                "--model_args",
                model_args,
                "--log_samples",
                "--output_path",
                acc_output_dir,
            ]

            include_path = extra_kwargs.pop("include_path", None)
            custom_config = extra_kwargs.pop("custom_config", None)
            if custom_config and not include_path:
                # Substitute LLM_MODELS_ROOT (and other env vars) in the lm_eval
                # task yaml, write to <output_dir>/lm_eval_configs/, and pass the
                # directory to --include_path. lm_eval requires a directory.
                cfg_path = (
                    custom_config
                    if os.path.isabs(custom_config)
                    else os.path.join(get_llm_root(), custom_config)
                )
                lm_eval_dir = os.path.join(output_dir, "lm_eval_configs")
                os.makedirs(lm_eval_dir, exist_ok=True)
                with open(cfg_path, "r", encoding="utf-8") as f:
                    content = f.read()
                content = content.replace("LLM_MODELS_ROOT", llm_models_root())
                out_path = os.path.join(lm_eval_dir, os.path.basename(cfg_path))
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(content)
                # Copy sibling utils.py if present (some tasks like GPQA need it)
                sibling_utils = os.path.join(os.path.dirname(cfg_path), "utils.py")
                if os.path.exists(sibling_utils):
                    shutil.copy(sibling_utils, lm_eval_dir)
                include_path = lm_eval_dir
            if include_path:
                cmd += ["--include_path", include_path]

            for k, v in extra_kwargs.items():
                if isinstance(v, bool):
                    if v:
                        cmd += [f"--{k}"]
                else:
                    cmd += [f"--{k}", str(v)]

            run_env = copy.deepcopy(os.environ)
            run_env.update({k: str(v) for k, v in self.env_var.items()})
            invocations.append((cmd, log_file, run_env, task_name))
        return invocations

    def run(
        self,
        model_name: str,
        server_hostname: str,
        server_port: int,
        output_dir: str,
        server_idx: int,
    ) -> None:
        """Run all configured accuracy tasks against the live server."""
        for cmd, log_file, run_env, task_name in self.build_lm_eval_invocations(
            model_name, server_hostname, server_port, output_dir, server_idx
        ):
            print_info(f"[Accuracy] Running {task_name}, output: {log_file}")
            with open(log_file, "w") as lf:
                ret = subprocess.run(
                    cmd, env=run_env, stdout=lf, stderr=subprocess.STDOUT, timeout=DEFAULT_TIMEOUT
                )
            print_info(f"[Accuracy] {task_name} done, exit_code={ret.returncode}")


class ClientConfig:
    """Configurations of benchmark client."""

    def __init__(
        self,
        client_config_data: dict,
        model_name: str,
        env_vars: str = "",
        spec_decoding: bool = False,
        warmup: bool = False,
    ):
        self.model_name = model_name
        self.concurrency = client_config_data.get("concurrency", 1)
        self.iterations = client_config_data.get("iterations", 1)
        # BOLT knob: extend the measured serving window (num_requests =
        # concurrency * iterations) without touching the shared perf-sanity
        # config, so a longer run dilutes startup in the profile. Set by the
        # BOLT profile-gen job via EXTRA_CONTAINER_EXPORTS; unset/absent
        # (every normal build) is a no-op.
        try:
            _bolt_iter_mult = int(os.environ.get("BOLT_ITER_MULT", "1") or "1")
        except ValueError:
            _bolt_iter_mult = 1
        if _bolt_iter_mult > 1:
            self.iterations *= _bolt_iter_mult
        self.isl = client_config_data.get("isl", 1024)
        self.osl = client_config_data.get("osl", 1024)
        self.random_range_ratio = client_config_data.get("random_range_ratio", 0.0)
        self.backend = client_config_data.get("backend", "openai")
        self.use_chat_template = client_config_data.get("use_chat_template", False)
        self.streaming = client_config_data.get("streaming", True)
        self.trust_remote_code = client_config_data.get("trust_remote_code", True)
        self.model_path = ""
        self.dataset_file = client_config_data.get("dataset_file", "")
        self.use_nv_sa_benchmark = client_config_data.get("use_nv_sa_benchmark", False)
        # Which load generator drives the lane. "" selects the built-in
        # benchmark_serving client; "agentx" selects the trace-replay client in
        # agentx_client.py. Reported only -- see the s_benchmark_client note in
        # to_db_data for why it is not a match key.
        self.benchmark_client = client_config_data.get("benchmark_client", "")
        run_agentx_mode = self.benchmark_client == AGENTX_BENCHMARK_CLIENT
        self.warmup = warmup and not (run_agentx_mode or self.use_nv_sa_benchmark)
        # Directory the servers write per-request perf-metrics JSONLs to. When
        # set, the client reads the combined disagg record back after the run and
        # prints the per-span statistics; see PerfSanityTestConfig.time_breakdown_dir.
        self.save_request_time_breakdown = client_config_data.get("save_request_time_breakdown", "")
        self.env_vars = env_vars
        # spec_decoding flag is retained for DB matching (b_eos column). --ignore-eos
        # is now always passed; output-length stability with spec decoding comes from
        # TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS (set per-yaml).
        self.spec_decoding = spec_decoding

        # Accuracy testing (lm_eval after benchmark). only_run_accuracy is silently
        # ignored when no accuracy_config is present or enable_accuracy_test=False.
        self.accuracy_config = AccuracyConfig.from_dict(client_config_data.get("accuracy_config"))
        only_run_accuracy = bool(client_config_data.get("only_run_accuracy", False))
        self.only_run_accuracy = only_run_accuracy and bool(
            self.accuracy_config and self.accuracy_config.enable_accuracy_test
        )

        # Generate default name if not provided
        self.name = client_config_data.get("name", "")
        if not self.name:
            self.name = f"con{self.concurrency}_iter{self.iterations}_isl{self.isl}_osl{self.osl}"

    @property
    def num_requests(self) -> int:
        """Measured requests the client issues (``--num-prompts``).

        Excludes the warmup request, which ``benchmark_serving`` sends before the measured
        window when ``--no-test-input`` is omitted.
        """
        return self.concurrency * self.iterations

    @property
    def warmup_pass_requests(self) -> int:
        """Requests in the warmup pass before this client, or 0 when it gets none.

        One wave at the client's concurrency, so the pass prefills the same batches
        the measured run starts with. Only benchmark_serving clients get one:
        AgentX runs its own warmup phase, and an accuracy-only client measures no
        performance. Whether the case's mode gets a pass at all is decided by
        warmup_pass_applies and warmup_pass_enabled.
        """
        if self.only_run_accuracy or self.benchmark_client or self.use_nv_sa_benchmark:
            return 0
        return self.concurrency

    def to_cmd(self) -> List[str]:
        """Generate benchmark command."""
        model_dir = get_model_dir(self.model_name)
        self.model_path = model_dir if os.path.exists(model_dir) else self.model_name

        if self.benchmark_client == AGENTX_BENCHMARK_CLIENT:
            return self._to_agentx_cmd()
        elif self.use_nv_sa_benchmark:
            return self._to_sa_benchmark_cmd()
        else:
            return self._to_default_benchmark_cmd()

    def _to_agentx_cmd(self) -> List[str]:
        """Generate AgentX benchmark command (aiperf trace replay).

        AgentX replays a recorded conversation corpus for a fixed wall-clock
        duration, so it takes neither a prompt count nor ISL/OSL; every other
        knob comes from AGENTX_* env vars set in the lane's client_env_var. The
        dataset name is passed through verbatim rather than resolved to a path
        because it names an aiperf loader (which fetches from HF), not a file --
        so get_dataset_dir must not be applied to it.
        """
        if not self.dataset_file:
            raise ValueError(
                f"Client {self.name} uses benchmark_client={AGENTX_BENCHMARK_CLIENT} but sets no "
                "dataset_file; the agentx scenario has no default corpus."
            )
        cmd = [
            "python",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "agentx_client.py"),
            "--model",
            self.model_path,
            "--concurrency",
            str(self.concurrency),
            "--dataset",
            self.dataset_file,
        ]
        # The trace sets each turn's output length, so osl is not passed through
        # in general. osl == 1 is the ctx_only mode's prefill-only request, which
        # the client applies to every turn.
        if self.osl == 1:
            cmd += ["--max-output-tokens", "1"]
        return cmd

    def _to_sa_benchmark_cmd(self) -> List[str]:
        """Generate SA benchmark command (bench_serving repo)."""
        bench_script = ensure_bench_serving_repo()
        benchmark_cmd = [
            "python",
            bench_script,
            "--model",
            self.model_path,
            "--dataset-name",
            "random",
            "--num-prompts",
            str(self.num_requests),
            "--max-concurrency",
            str(self.concurrency),
            "--random-input-len",
            str(self.isl),
            "--random-output-len",
            str(self.osl),
            "--random-range-ratio",
            str(self.random_range_ratio),
            "--save-result",
            "--percentile-metrics",
            "ttft,tpot,itl,e2el",
            "--ignore-eos",
        ]
        if self.backend:
            benchmark_cmd.extend(["--backend", self.backend])
        if self.trust_remote_code:
            benchmark_cmd.append("--trust-remote-code")
        if self.use_chat_template:
            benchmark_cmd.append("--use-chat-template")
        # Note: bench_serving has no --non-streaming flag; streaming is backend-determined
        return benchmark_cmd

    def _to_default_benchmark_cmd(self) -> List[str]:
        """Generate default benchmark command (tensorrt_llm benchmark_serving)."""
        dataset_path = get_dataset_dir(self.dataset_file)
        benchmark_cmd = [
            "python",
            "-m",
            "tensorrt_llm.serve.scripts.benchmark_serving",
            "--model",
            self.model_path,
            "--tokenizer",
            self.model_path,
            "--num-prompts",
            str(self.num_requests),
            "--max-concurrency",
            str(self.concurrency),
            "--percentile-metrics",
            "ttft,tpot,itl,e2el",
            "--ignore-eos",
        ]
        if not self.warmup:
            benchmark_cmd.append("--no-test-input")
        if dataset_path:
            benchmark_cmd.append("--dataset-name")
            benchmark_cmd.append("trtllm_custom")
            benchmark_cmd.append("--dataset-path")
            benchmark_cmd.append(dataset_path)
            print_info(f"Dataset: {dataset_path} exists. Use trtllm_custom dataset for benchmark.")
        else:
            benchmark_cmd.append("--dataset-name")
            benchmark_cmd.append("random")
            benchmark_cmd.append("--random-ids")
            benchmark_cmd.append("--tokenize-on-client")
            benchmark_cmd.append("--random-input-len")
            benchmark_cmd.append(str(self.isl))
            benchmark_cmd.append("--random-output-len")
            benchmark_cmd.append(str(self.osl))
            benchmark_cmd.append("--random-range-ratio")
            benchmark_cmd.append(str(self.random_range_ratio))
            print_info(
                f"Dataset: {dataset_path} is not provided or does not exist. "
                f"Use random dataset (random_range_ratio={self.random_range_ratio}) for benchmark."
            )
        if self.backend:
            benchmark_cmd.append("--backend")
            benchmark_cmd.append(self.backend)
        if self.use_chat_template:
            benchmark_cmd.append("--use-chat-template")
        if not self.streaming:
            benchmark_cmd.append("--non-streaming")
        if self.trust_remote_code:
            benchmark_cmd.append("--trust-remote-code")
        if self.save_request_time_breakdown:
            # Makes the servers write their per-request JSONLs to this directory.
            # The client emits only artifacts from them; the "Time Breakdown
            # <span> <stat> (ms):" lines parse_metrics_from_output scrapes are
            # produced solely by append_time_breakdown_metrics below.
            benchmark_cmd.append("--save-request-time-breakdown")
            benchmark_cmd.append(self.save_request_time_breakdown)
        return benchmark_cmd

    def to_env(self) -> Dict[str, str]:
        return to_env_dict(self.env_vars)

    def to_db_data(self) -> dict:
        """Convert ClientConfig to database data."""
        # b_eos retained for baseline-matching continuity. spec-decoding runs are now
        # further differentiated from non-spec-decoding runs via the
        # l_force_num_accepted_tokens match key on ServerConfig.
        db_data = {
            "s_client_name": self.name,
            "l_concurrency": self.concurrency,
            "l_iterations": self.iterations,
            "l_isl": self.isl,
            "l_osl": self.osl,
            "d_random_range_ratio": self.random_range_ratio,
            "s_dataset_file": self.dataset_file,
            "s_backend": self.backend,
            "b_use_chat_template": self.use_chat_template,
            "b_streaming": self.streaming,
            "b_trust_remote_code": self.trust_remote_code,
            "b_use_nv_sa_benchmark": self.use_nv_sa_benchmark,
            "b_warmup": self.warmup,
            # Reported, not matched. Case identity is keyed on s_test_case_name
            # (plus GPU type, runtime, branch), and a disagg case name embeds its
            # config stem, so an agentx lane already forms its own population by
            # name. Uploaded as "" (not "default") for the built-in client so the
            # column reads consistently against records written before this field.
            "s_benchmark_client": self.benchmark_client,
            "b_eos": self.spec_decoding,
            "s_client_log_link": "",
            "s_client_env_vars": self.env_vars,
        }
        if self.backend:
            db_data["s_backend"] = self.backend
        if self.use_chat_template:
            db_data["b_use_chat_template"] = self.use_chat_template
        return db_data


class BreakdownCaseConfig:
    """A case of a server config's ``breakdown_configs``, timed by the E2E breakdown tool.

    It is one batch, whose forward the tool times on the server config's engine. Its fields are the
    tool's (``tensorrt_llm/tools/e2e_breakdown/cases.py``), which checks them:
    ``batch_size`` requests of ``input_len`` new tokens on ``kv_len`` cached ones (default 0). An
    ``input_len`` of 1 is a decode step, replayed from its CUDA graph; more is a prefill chunk,
    run eagerly. ``samples`` (default 1) is the number of input sets, each with its own seeded
    token ids and cache contents; the times are the means over the sets. ``iterations``
    optionally overrides the tool's number of timed forwards of each set. The requests decode
    greedily, or sample with ``sampling``, a mapping of temperature, top_k, top_p and min_p. The
    caches hold seeded random values, zeros with ``cache_fill: zeros``, or what the model's
    prefill of random prompts writes with ``cache_fill: prefill`` (checkpoint weights only).
    A decode step runs seeded random tokens, or the tokens that the model made in the step
    before with ``decode_inputs: model`` (checkpoint weights only). The prompts hold seeded random
    ids, or with ``prompt_ids: consecutive`` ids that count up from a random id, as the random
    dataset of the serving benchmark makes them. The data files of ``E2E_BREAKDOWN_DATA_ENV`` can
    replace these lengths, token ids and cache contents.
    """

    def __init__(self, case_data: dict):
        self.data = dict(case_data)
        self.name = case_data["name"]
        self.batch_size = case_data["batch_size"]
        self.input_len = case_data["input_len"]
        self.kv_len = case_data.get("kv_len", 0)
        self.samples = case_data.get("samples", 1)
        self.sampling = dict(case_data.get("sampling") or {})

    def to_db_data(self) -> dict:
        return {
            "s_breakdown_case": self.name,
            "s_breakdown_phase": "decode" if self.input_len == 1 else "prefill",
            "l_breakdown_batch_size": self.batch_size,
            "l_breakdown_input_len": self.input_len,
            "l_breakdown_kv_len": self.kv_len,
            "l_breakdown_samples": self.samples,
            "s_breakdown_sampling": ",".join(
                f"{key}={value}" for key, value in sorted(self.sampling.items())
            )
            or "greedy",
            "s_breakdown_cache_fill": self.data.get("cache_fill", "random"),
            "s_breakdown_decode_inputs": self.data.get("decode_inputs", "random"),
            "s_breakdown_prompt_ids": self.data.get("prompt_ids", "random"),
        }


class DisaggConfig:
    """Configurations for disaggregated server."""

    def __init__(
        self,
        name: str,
        disagg_serving_type: str,
        hostname: str,
        numa_bind: bool,
        timeout: int,
        benchmark_mode: str,
        model_name: str,
        hardware: dict,
        server_env_var: str,
        internal_request_auth_key: str | None = None,
        router_config: dict | None = None,
        ctx_router_config: dict | None = None,
        gen_router_config: dict | None = None,
        server_config_extra: dict | None = None,
        checkpoint_io_experiment: CheckpointIoExperimentAssignment | None = None,
        dwdp_size: int = 0,
    ):
        self.name = name
        self.disagg_serving_type = disagg_serving_type
        self.hostname = hostname
        self.numa_bind = numa_bind
        self.timeout = timeout
        self.benchmark_mode = benchmark_mode
        self.model_name = model_name
        self.hardware = hardware
        self.server_env_var = server_env_var
        self.internal_request_auth_key = internal_request_auth_key
        self.router_config = router_config
        self.ctx_router_config = ctx_router_config
        self.gen_router_config = gen_router_config
        self.server_config_extra = server_config_extra
        self.checkpoint_io_experiment = checkpoint_io_experiment or (
            _unassigned_checkpoint_io_experiment("not_assigned")
        )
        self.num_ctx_servers = hardware.get("num_ctx_servers", 0)
        self.num_gen_servers = hardware.get("num_gen_servers", 0)
        # Non-zero when the ctx servers form a DWDP group, which makes all of
        # them ranks of one MPI step (DWDP_CTX_SERVING_TYPE) instead of one
        # srun each.
        self.dwdp_size = dwdp_size


def append_time_breakdown_metrics(
    pending_time_breakdown: List[dict],
    outputs: List[str],
    breakdown_dir: str,
    leading_lines_to_skip: Optional[Dict[str, int]] = None,
) -> None:
    """Aggregate the workers' perf_metrics JSONLs into log lines the parser reads.

    Shared by both runtimes: the disaggregated path (ctx + gen workers each write
    their own file) and the aggregated path used by ctx_only and plain aggr (a
    single server writes one file). The reduction in time_breakdown_metrics is
    mode-agnostic -- it classifies each file by content, not by filename -- so the
    only difference between the two callers is which directory to scan.

    Must be called *after* benchmark_status is written, for the same reason the
    gen_only device step time is (nvbugs 6487036 / 6487040): the workers keep
    appending to their JSONLs until their process exits, and reading early would
    silently aggregate a truncated run. Being last in the sequence is necessary but
    not sufficient -- only the *generation* workers have a completion sentinel, so
    wait_for_perf_metrics_files adds the positive gate for the context workers and
    the disaggregated server before anything is read.

    Failures are reported and skipped rather than raised: the resulting absence of
    parsed ``Time Breakdown ...`` lines is what check_test_failure hard-fails on,
    which keeps the diagnosis in one place instead of tearing down the whole
    session from inside a post-benchmark hook.

    ``leading_lines_to_skip`` maps a JSONL basename to the number of lines it held
    before the measured clients started (the connection warmup's and the warmup
    pass's records); those lines are left out of both the census and the breakdown.
    """
    if not pending_time_breakdown:
        return
    # The largest request count across this directory's clients: every client's
    # records land in the same files, so the census check has to allow for all of them.
    expected_requests = max(
        (record.get("expected_requests") or 0 for record in pending_time_breakdown),
        default=0,
    )
    paths, wait_info = wait_for_perf_metrics_files(
        breakdown_dir,
        expected_requests=expected_requests or None,
        stable_seconds=PERF_METRICS_SETTLE_SECONDS,
        timeout_seconds=PERF_METRICS_SETTLE_TIMEOUT,
        leading_lines_to_skip=leading_lines_to_skip,
    )
    for warning in wait_info["warnings"]:
        print_info(f"Time breakdown: {warning}")
    print_info(
        f"Time breakdown: perf_metrics settled after {wait_info['waited_seconds']:.1f}s "
        f"(stable={wait_info['stable']}, lines={wait_info['line_counts']})"
    )
    if not paths:
        print_info(
            f"No perf_metrics-*.jsonl under {breakdown_dir}; skipping time breakdown aggregation"
        )
        return
    for record in pending_time_breakdown:
        # The benchmark mode *is* the parser's case type now that the
        # time_breakdown modifier is a separate id segment. Checked rather
        # than assumed: an unsupported case type would otherwise upload 108
        # zeros and look exactly like a run that measured nothing.
        case_type = record["benchmark_mode"]
        if case_type not in TIME_BREAKDOWN_MODE_GROUPS:
            print_info(
                f"No time breakdown groups defined for benchmark mode {case_type!r}; "
                "skipping aggregation"
            )
            continue
        try:
            # The client's warmup request is un-measured and absent from every other
            # metric on the row, so it is excluded here too -- see _drop_warmup_record.
            metrics, info = compute_time_breakdown_metrics(
                paths,
                case_type,
                drop_warmup_request=bool(record.get("warmup")),
                leading_lines_to_skip=leading_lines_to_skip,
            )
        except (OSError, ValueError, KeyError) as exc:
            print_info(f"Time breakdown aggregation failed for {breakdown_dir}: {exc}")
            continue

        for warning in info["warnings"]:
            print_info(f"Time breakdown: {warning}")
        print_info(f"Time breakdown ({case_type}) from {len(paths)} file(s): {info['counts']}")
        if info["warmup_dropped"]:
            print_info(f"Time breakdown: excluded the warmup request from {info['warmup_dropped']}")
        if info["leading_lines_skipped"]:
            print_info(
                "Time breakdown: excluded warmup records from "
                f"{json.dumps(info['leading_lines_skipped'])}"
            )

        summary_lines = "\n".join(format_metric_log_lines(metrics))
        with open(record["benchmark_file_path"], "a") as benchmark_ctx:
            benchmark_ctx.write(f"\n{summary_lines}\n")
        idx = record["output_index"]
        outputs[idx] = f"{outputs[idx]}\n{summary_lines}\n"


class AggrTestCmds(NamedTuple):
    """Commands for aggregated server perf sanity tests."""

    server_cmds: List[List[str]]
    client_cmds: Dict[int, List[List[str]]]
    timeout: int
    output_dir: str
    test_output_dir: str
    client_configs: Dict[int, List["ClientConfig"]] = {}
    model_name: str = ""
    server_configs: List["ServerConfig"] = []
    # Non-empty exactly when the time_breakdown modifier is on: it is
    # PerfSanityTestConfig.time_breakdown_dir(), the single master switch. The
    # aggregated runtime serves both plain `aggr*` cases and `ctx_only` (which is
    # parsed by the disagg config parser but executed here), and in both the one
    # server process writes the perf_metrics JSONL this directory collects.
    perf_metrics_output_dir: str = ""
    # Parser case type for the reduction (ctx_only / gen_only / e2e). Carried as a
    # field because the aggregated path has no per-client config to read it from.
    benchmark_mode: str = ""
    # The E2E breakdown tool's command of each server config with breakdown_configs; such a
    # server index runs the tool in place of its server and clients.
    breakdown_cmds: Dict[int, List[str]] = {}

    def breakdown_log_path(self, server_idx: int) -> str:
        return os.path.join(self.test_output_dir, f"e2e-breakdown.{server_idx}.log")

    def get_server_logs(self, server_idx) -> List[str]:
        if server_idx in self.breakdown_cmds:
            return [self.breakdown_log_path(server_idx)]
        server_file_path = os.path.join(self.test_output_dir, f"trtllm-serve.{server_idx}.log")
        benchmark_logs = sorted(
            glob.glob(os.path.join(self.test_output_dir, f"trtllm-benchmark.{server_idx}.*.log"))
        )
        return [
            server_file_path,
            *benchmark_logs,
            *warmup_pass_logs(self.test_output_dir, server_idx),
        ]

    def run_cmd(self, server_idx: int) -> List[str]:
        """Run all clients for a server and return outputs.

        For each client: starts benchmark unless only_run_accuracy=True; runs
        accuracy_config (lm_eval) afterward when configured. Empty string is
        appended to outputs for only_run_accuracy clients to keep client_idx
        aligned with self.client_cmds[server_idx].

        A server config with breakdown_configs runs the E2E breakdown tool instead, and its one
        output holds the summary lines of every case.
        """
        if server_idx in self.breakdown_cmds:
            return [self.run_breakdown(server_idx)]
        outputs = []
        server_proc = None
        server_cmd = self.server_cmds[server_idx]
        client_configs = self.client_configs.get(server_idx, [])
        # Deferred for the same reason as on the disagg path (nvbugs 6487036 /
        # 6487040): PerfMetricsJsonlWriter drains its queue on a background task
        # and only flushes the tail in close(), so the JSONL is complete just
        # after the server exits -- i.e. after the finally below, not before it.
        pending_time_breakdown: List[dict] = []
        collect_time_breakdown = bool(self.perf_metrics_output_dir)
        # Requests the warmup passes completed before the first measured client.
        num_unmeasured_requests = 0
        # Filled only when a warmup pass ran with the time breakdown on.
        unmeasured_line_counts: Dict[str, int] = {}
        unmeasured_lines_counted = False
        for stale_log in warmup_pass_logs(self.test_output_dir, server_idx):
            os.remove(stale_log)

        try:
            server_hostname = "localhost"
            # port 0 + --report_addr: let the server bind a kernel-assigned
            # port and tell us which one, instead of reserving one here and
            # racing whoever takes it before the server binds.
            server_addr_path = os.path.join(self.test_output_dir, f"trtllm-serve.{server_idx}.addr")
            if os.path.exists(server_addr_path):
                os.remove(server_addr_path)
            remove_warmup_time(self.test_output_dir, AGGREGATE_SERVER_NAME, server_idx)
            num_frontends = 1
            if server_idx < len(self.server_configs):
                num_frontends = (
                    getattr(self.server_configs[server_idx], "num_serve_frontends", 1) or 1
                )
            if num_frontends > 1:
                # trtllm-serve refuses port 0 / --report_addr with several
                # frontends (a ctx_only case inherits them from the disagg ctx
                # worker), so reserve the port here and publish it on the
                # server's behalf, as DisaggTestCmds does for its workers.
                server_port = reserve_multi_frontend_port(server_hostname)
                server_cmd_with_port = add_host_port_to_cmd(
                    server_cmd, server_hostname, server_port
                )
                publish_addr_file(server_addr_path, server_hostname, server_port)
            else:
                server_cmd_with_port = add_host_port_to_cmd(server_cmd, server_hostname, 0) + [
                    "--report_addr",
                    server_addr_path,
                ]

            print_info(f"Starting server. cmd is {server_cmd_with_port}")
            server_file_path = os.path.join(self.test_output_dir, f"trtllm-serve.{server_idx}.log")
            server_env = copy.deepcopy(os.environ)
            if server_idx < len(self.server_configs):
                server_env.update(self.server_configs[server_idx].to_env())
            with open(server_file_path, "w") as server_ctx:
                launch_time = time.monotonic()
                server_proc = subprocess.Popen(
                    server_cmd_with_port,
                    env=server_env,
                    stdout=server_ctx,
                    stderr=subprocess.STDOUT,
                )
                _, server_port = wait_for_reported_addr(server_addr_path, self.timeout, server_proc)

                wait_for_endpoint_ready(
                    f"http://{server_hostname}:{server_port}/health",
                    timeout=min(
                        self.timeout, server_ready_timeout(AGG_SERVER_READY_TIMEOUT, "AGG")
                    ),
                    check_files=[server_file_path],
                    server_proc=server_proc,
                )
                # Uploaded only for a server that spans nodes (is_multi_node_case).
                if server_idx < len(self.server_configs) and spans_nodes(
                    self.server_configs[server_idx]
                ):
                    record_warmup_time(
                        self.test_output_dir,
                        AGGREGATE_SERVER_NAME,
                        server_idx,
                        time.monotonic() - launch_time,
                    )
                observation = collect_startup_observation(
                    f"{server_hostname}:{server_port}",
                    [server_file_path],
                    "aggregate",
                    f"aggregate_{server_idx}",
                )
                write_startup_observations(self.test_output_dir, server_idx, [observation])

            client_cmds = self.client_cmds[server_idx]
            loop_configs = [
                client_configs[client_idx] if client_idx < len(client_configs) else None
                for client_idx in range(len(client_cmds))
            ]
            warmup_plan = warmup_pass_plan_for(
                loop_configs, self.benchmark_mode, collect_time_breakdown
            )
            # Run all clients for this server
            for client_idx, client_cmd in enumerate(client_cmds):
                client_config = loop_configs[client_idx]
                only_run_accuracy = bool(client_config and client_config.only_run_accuracy)

                if not only_run_accuracy:
                    num_warmup_requests = warmup_plan[client_idx]
                    if num_warmup_requests:
                        num_unmeasured_requests += run_warmup_pass(
                            client_cmd,
                            client_config,
                            num_warmup_requests,
                            server_hostname,
                            server_port,
                            warmup_pass_log_path(self.test_output_dir, server_idx, client_idx),
                            timeout=min(self.timeout, DEFAULT_TIMEOUT),
                        )
                    elif warmup_pass_requests_for(client_config, self.benchmark_mode):
                        warn_skipped_warmup_pass(client_idx)
                    # The time breakdown skips only leading lines, so count them
                    # once, before the first measured client. warmup_plan gives
                    # the later clients no pass while it is collected.
                    if (
                        collect_time_breakdown
                        and num_unmeasured_requests
                        and not unmeasured_lines_counted
                    ):
                        unmeasured_line_counts = wait_for_unmeasured_line_counts(
                            self.perf_metrics_output_dir, num_unmeasured_requests
                        )
                        unmeasured_lines_counted = True

                    client_file_path = os.path.join(
                        self.test_output_dir, f"trtllm-benchmark.{server_idx}.{client_idx}.log"
                    )
                    client_cmd_with_port = add_host_port_to_cmd(
                        client_cmd, server_hostname, server_port
                    )
                    print_info(f"Starting client. cmd is {client_cmd_with_port}")

                    client_env = copy.deepcopy(os.environ)
                    if client_config:
                        client_env.update(client_config.to_env())
                    output = _run_benchmark_with_log(
                        client_cmd_with_port,
                        client_env,
                        client_file_path,
                    )
                    outputs.append(output)
                    if collect_time_breakdown:
                        pending_time_breakdown.append(
                            {
                                "output_index": len(outputs) - 1,
                                "benchmark_file_path": client_file_path,
                                "benchmark_mode": self.benchmark_mode,
                                "warmup": bool(client_config and client_config.warmup),
                                "expected_requests": (
                                    client_config.num_requests if client_config else 0
                                ),
                            }
                        )
                else:
                    print_info(
                        f"Skipping perf benchmark for client {client_idx}: only_run_accuracy=True"
                    )
                    outputs.append("")

                if (
                    client_config
                    and client_config.accuracy_config
                    and client_config.accuracy_config.enable_accuracy_test
                ):
                    client_config.accuracy_config.run(
                        model_name=self.model_name or client_config.model_name,
                        server_hostname=server_hostname,
                        server_port=server_port,
                        output_dir=self.test_output_dir,
                        server_idx=server_idx,
                    )

        finally:
            if server_proc:
                server_proc.terminate()
                server_proc.wait()

        # The server has been reaped, so its perf_metrics JSONL is closed and
        # complete. terminate() is SIGTERM, which trtllm-serve handles as a
        # graceful shutdown, so PerfMetricsJsonlWriter.close() has run and the
        # tail of the queue is on disk.
        append_time_breakdown_metrics(
            pending_time_breakdown,
            outputs,
            self.perf_metrics_output_dir,
            leading_lines_to_skip=unmeasured_line_counts,
        )

        return outputs

    def run_breakdown(self, server_idx: int) -> str:
        """Run the E2E breakdown tool of ``server_idx`` with the server's environment."""
        cmd = self.breakdown_cmds[server_idx]
        env = copy.deepcopy(os.environ)
        if server_idx < len(self.server_configs):
            env.update(self.server_configs[server_idx].to_env())
        print_info(f"Starting the E2E breakdown. cmd is {cmd}")
        return _run_benchmark_with_log(
            cmd, env, self.breakdown_log_path(server_idx), timeout=self.timeout
        )

    def get_cmd_str(self, server_idx: int) -> List[str]:
        return ["aggr_server tests, please check config files"]


def _attention_dp_size(config: "ServerConfig") -> int:
    """Attention-DP ranks per worker: its TP size with attention DP, else 1."""
    return config.tp if config.enable_attention_dp else 1


class DisaggTestCmds(NamedTuple):
    """Commands for multi-node disaggregated server perf sanity tests."""

    server_cmds: List[Tuple[List[str], List[str], List[str]]]
    client_cmds: Dict[int, List[List[str]]]
    timeout: int
    hostname: str
    disagg_serving_type: str
    num_ctx_servers: int
    num_gen_servers: int
    output_dir: str
    test_output_dir: str
    model_name: str = ""
    internal_request_auth_key: str = ""
    client_configs: Dict[int, List["ClientConfig"]] = {}
    # Per-server-index ServerConfig triples (ctx_config, gen_config, disagg_config).
    # Used by run_cmd() to merge per-config env vars into the appropriate
    # subprocess env based on this rank's disagg_serving_type. For multi-node
    # disagg, only rank-0 pytest goes through this path; multi-rank workers
    # receive env via SLURM env propagation set up by submit.py.
    server_configs: List[Tuple["ServerConfig", "ServerConfig", "DisaggConfig"]] = []
    # Disagg-server-level keys, named as in bench-trtllm-disagg. A generic
    # router applies to both roles; a role-specific one overrides it.
    router_config: Optional[dict] = None
    ctx_router_config: Optional[dict] = None
    gen_router_config: Optional[dict] = None
    server_config_extra: Optional[dict] = None
    # Non-empty only with the time_breakdown modifier: goes into the generated disagg
    # server config so the disagg server writes the combined per-request record.
    # That combined file is the only one the benchmark client reads.
    perf_metrics_output_dir: str = ""
    # DWDP group size of the ctx side, 0 when the ctx servers are separate sruns.
    dwdp_size: int = 0
    # True for a hardware.single_node config that no launcher assigned a role
    # (DISAGG_SERVING_TYPE unset): run_ex then starts every role on this node
    # through run_local().
    local_launch: bool = False
    # Extra env for this role's worker process, e.g. its local GPU slice.
    role_env: Dict[str, str] = {}

    def _hostnames_dir(self, server_idx: int) -> str:
        """Directory the disagg tasks exchange bound addresses through.

        Reused across runs; slurm_launch_draft.sh clears it before each attempt.
        The step id is excluded so all roles (separate srun steps) agree on it.
        Every role reads SLURM_JOB_ID from its own pytest environment. The worker
        launchers (trtllm-llmapi-launch, dwdp_ctx_rank.sh) hide it, and slurm_run.sh
        unsets it for the disagg server and the benchmark, so all roles of a Slurm
        run use "local". A DWDP ctx task must not take the copy that dwdp_ctx_rank.sh
        saves, or its CTX files land where the disagg server never looks.
        """
        run_id = os.environ.get("SLURM_JOB_ID", "local")
        return os.path.join(self.test_output_dir, f"hostnames-{run_id}-{server_idx}")

    def _hostname_file(self, server_idx: int, worker_name: str = "") -> str:
        """Path a server reports its bound address to; defaults to this task's."""
        hostnames_dir = self._hostnames_dir(server_idx)
        os.makedirs(hostnames_dir, exist_ok=True)
        return os.path.join(hostnames_dir, f"{worker_name or self.disagg_serving_type}.txt")

    def _generate_disagg_server_config(self, server_idx: int, port: int = 0) -> str:
        """Generate disagg server config from hostname files.

        ``port`` is 0 unless the config asks for a fleet of disaggregated
        server workers, whose public port the caller has already reserved.
        """
        print_info(f"Generating disagg server config for server index {server_idx}")
        hostnames_folder = self._hostnames_dir(server_idx)
        expected_count = self.num_ctx_servers + self.num_gen_servers
        start_time = time.time()
        hostnames = []

        while True:
            elapsed_time = time.time() - start_time
            print_info(
                f"Waiting for hostnames in {hostnames_folder}, "
                f"elapsed time: {elapsed_time}s, current: {len(hostnames)}, "
                f"expected: {expected_count}"
            )
            if elapsed_time > self.timeout:
                raise RuntimeError(f"Time out. Hostnames files are not ready after {self.timeout}s")
            time.sleep(10)
            if not os.path.exists(hostnames_folder):
                continue
            # Only completed files: trtllm-serve publishes its address by
            # renaming a "<name>.<rand>.tmp" sibling into place, and counting
            # those transient entries would both inflate the count and get
            # parsed as a CTX/GEN url below.
            hostnames = [f for f in os.listdir(hostnames_folder) if f.endswith(".txt")]
            if len(hostnames) >= expected_count:
                break

        print_info(f"All hostnames found in {hostnames_folder} after elapsed time: {elapsed_time}s")

        # Read ctx and gen hostnames
        ctx_hostnames = []
        gen_hostnames = []
        for hostname_file in hostnames:
            hostname_file_path = os.path.join(hostnames_folder, hostname_file)
            with open(hostname_file_path, "r") as f:
                hostname_port = f.read().strip()
            if hostname_file.startswith("CTX"):
                ctx_hostnames.append(hostname_port)
            elif hostname_file.startswith("GEN"):
                gen_hostnames.append(hostname_port)

        # port 0: the disagg server binds a kernel-assigned port and reports it
        # back via --report_addr, so there is no window between choosing a port
        # here and the server binding it. A fleet gets a port reserved by the
        # DISAGG_SERVER launch instead (see _disagg_server_num_workers).
        server_config = {
            "hostname": self.hostname,
            "port": port,
            "backend": "pytorch",
            "internal_request_auth_key": self.internal_request_auth_key,
            "context_servers": {
                "num_instances": self.num_ctx_servers,
                "urls": ctx_hostnames,
            },
            "generation_servers": {
                "num_instances": self.num_gen_servers,
                "urls": gen_hostnames,
            },
        }
        # Router selection, mirroring bench-trtllm-disagg's submit.py: a generic
        # router applies to both roles and a role-specific one overrides it for
        # that role, e.g. ctx_router_config={"type": "conversation"} puts a
        # conversation router only on the context servers. Deep-copied because
        # trtllm-serve pops keys out of this dict while parsing it.
        if self.router_config:
            server_config["context_servers"]["router"] = copy.deepcopy(self.router_config)
            server_config["generation_servers"]["router"] = copy.deepcopy(self.router_config)
        if self.ctx_router_config:
            server_config["context_servers"]["router"] = copy.deepcopy(self.ctx_router_config)
        if self.gen_router_config:
            server_config["generation_servers"]["router"] = copy.deepcopy(self.gen_router_config)

        if self.server_config_extra:
            # Merged last, as bench-trtllm-disagg does, so it wins over
            # everything above. The reserved keys are the exception: the harness
            # owns them, not the config file. port must stay 0 so the server
            # binds a kernel-assigned port and reports it via --report_addr, and
            # the url lists are discovered from the hostname files above.
            # Overriding either surfaces as a hang or a benchmark against the
            # wrong endpoint, a long way from the cause, so reject it here.
            reserved = {
                "port",
                "hostname",
                "internal_request_auth_key",
                "context_servers",
                "generation_servers",
            }
            clobbered = sorted(reserved & set(self.server_config_extra))
            if clobbered:
                raise RuntimeError(
                    f"server_config_extra may not override harness-owned keys {clobbered}: "
                    "the port is kernel-assigned and reported back via --report_addr, and "
                    "the server urls are discovered at runtime."
                )
            # Distinct from the above: these keys override nothing, but they put
            # trtllm-serve into fleet mode, which it refuses to combine with
            # port 0 + --report_addr (see tensorrt_llm/commands/serve.py, "single
            # self-contained disaggregated server"). A fleet hands one port to N
            # SO_REUSEPORT workers; with port 0 each would get a *different*
            # kernel-assigned port. num_workers > 1 works because the
            # DISAGG_SERVER launch reserves the fleet's ports and passes the
            # public one in as `port`. An external coordinator
            # (disagg_coordinator_url) is never started by this harness, so it
            # is rejected. Both are checked here so the cause is named at config
            # time instead of surfacing ~30s later as "DISAGG_SERVER server
            # exited unexpectedly with code 2", which points nowhere near the key.
            if self.server_config_extra.get("disagg_coordinator_url"):
                raise RuntimeError(
                    "server_config_extra sets disagg_coordinator_url, which delegates to a "
                    "coordinator perf-sanity does not start. Remove the key; num_workers > 1 "
                    "starts a fleet together with its own coordinator."
                )
            if self._disagg_server_num_workers() > 1 and port == 0:
                raise RuntimeError(
                    "server_config_extra sets num_workers > 1, which selects a disaggregated "
                    "server fleet, but no port was reserved for it, and trtllm-serve rejects "
                    "port 0 for a fleet."
                )
            server_config.update(copy.deepcopy(self.server_config_extra))

        if self.perf_metrics_output_dir:
            # Also flips the disagg server's _collect_perf_metrics on, which is
            # what makes it send X-TRTLLM-Return-Metrics: 1 to the workers. Both
            # halves are required: without this the workers are never asked for
            # their timings, and without the workers' return_perf_metrics they
            # would not answer.
            #
            # Deliberately after the server_config_extra merge, which otherwise
            # wins over everything above it: the harness owns this path because
            # the client resolves the same directory independently
            # (time_breakdown_dir) to find the combined record. A yaml that
            # redirected it would not fail -- it would upload no breakdown at
            # all, which looks exactly like a case that has none. Non-empty only
            # with the time_breakdown modifier, so no other lane is affected.
            server_config["perf_metrics_output_dir"] = self.perf_metrics_output_dir
        config_path = os.path.join(self.test_output_dir, f"server_config.{server_idx}.yaml")
        with open(config_path, "w") as f:
            yaml.dump(server_config, f)
        print_info(f"Server config file {config_path} generated")
        return config_path

    def _disagg_server_num_workers(self) -> int:
        """disagg_server_num_workers() of this case's server_config_extra.

        For a fleet, the DISAGG_SERVER launch reserves both of its ports and
        publishes the address.
        """
        return disagg_server_num_workers(self.server_config_extra)

    def _disagg_server_addr_file(self, server_idx: int) -> str:
        """Path the disagg server reports its bound address to."""
        return os.path.join(self._hostnames_dir(server_idx), f"DISAGG_SERVER.{server_idx}.addr")

    def _get_disagg_server_hostname_and_port(self, server_idx: int) -> Tuple[str, int]:
        """Wait for the disagg server to report the address it bound.

        The config carries port 0, so the address is only known once the server
        has bound; reading it from the config would yield 0. A fleet's address
        is published by the DISAGG_SERVER launch, which reserved its port.
        """
        addr_path = self._disagg_server_addr_file(server_idx)
        print_info(f"Waiting for disagg server address file {addr_path}")
        return wait_for_reported_addr(addr_path, self.timeout)

    def _collect_worker_startup_observations(self, server_idx: int) -> List[dict]:
        """Collect startup data from every ready context/generation server."""
        observations = []
        worker_requests = []
        hostnames_dir = self._hostnames_dir(server_idx)
        try:
            hostname_files = sorted(os.listdir(hostnames_dir))
        except OSError as error:
            print_warning(
                f"Failed to discover workers for startup metrics in {hostnames_dir}: {error}"
            )
            return observations

        for filename in hostname_files:
            if not filename.endswith(".txt"):
                continue
            worker_name = os.path.splitext(filename)[0]
            if worker_name.startswith("CTX"):
                role = "ctx"
            elif worker_name.startswith("GEN"):
                role = "gen"
            else:
                continue
            try:
                with open(
                    os.path.join(hostnames_dir, filename), "r", encoding="utf-8"
                ) as hostname_file:
                    server_address = hostname_file.read().strip()
            except OSError as error:
                print_warning(f"Failed to read startup metrics address for {worker_name}: {error}")
                observations.append(
                    {
                        "role": role,
                        "server_name": worker_name,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            log_paths = [
                os.path.join(
                    self.test_output_dir,
                    f"trtllm-serve.{worker_name}.{server_idx}.log",
                )
            ]
            worker_requests.append((server_address, log_paths, role, worker_name))

        # A missing or wedged optional endpoint must not serially add one full
        # request timeout per worker to an otherwise healthy benchmark.
        with ThreadPoolExecutor() as executor:
            futures = [
                executor.submit(collect_startup_observation, *request)
                for request in worker_requests
            ]
            observations.extend(future.result() for future in futures)
        return observations

    def wait_for_benchmark_ready(
        self,
        benchmark_status_file: str,
        server_proc: subprocess.Popen | None = None,
        server_log: str | None = None,
    ):
        """Wait for benchmark to complete, failing fast if our server dies.

        The liveness check is event-driven (process exit), not a timeout: a
        ctx/gen/disagg server that dies here raises within one loop iteration
        with its log tail in the CI log, and the rank exits nonzero. Teardown
        of the rest of the stage then follows from the launcher
        (``srun --kill-on-bad-exit=1`` kills this rank's step) plus the
        benchmark rank's bounded ready-wait failing fast on the dead endpoint
        -- instead of every rank sitting in this loop for the full timeout.

        The benchmark-done check runs FIRST so a server exiting just after a
        completed benchmark cannot fail an otherwise-passing test.
        """
        start_time = time.time()
        while True:
            if os.path.exists(benchmark_status_file):
                print_info(
                    f"Benchmark status file found, terminating server {self.disagg_serving_type}"
                )
                break
            fail_if_proc_died(
                server_proc,
                f"{self.disagg_serving_type} server",
                [server_log] if server_log else None,
            )
            elapsed_time = time.time() - start_time
            print_info(f"Waiting for benchmark status file, elapsed time: {elapsed_time}s")
            if elapsed_time > self.timeout:
                raise RuntimeError(
                    f"Timeout waiting for benchmark status file after {self.timeout}s"
                )
            time.sleep(10)

    def wait_for_gen_log_sentinels(
        self,
        timeout: float = GEN_LOG_SENTINEL_TIMEOUT,
        poll_interval: float = 2.0,
    ) -> bool:
        """Block until every gen worker signals that its log is fully written.

        Each gen worker's srun in slurm_launch_draft.sh redirects all of its
        ranks' stdout to gen_server_{i}.log via `&>` and touches
        gen_server_{i}.done only after that srun is reaped (fd closed, log
        flushed). The benchmark writes benchmark_status *before* calling this,
        which is what lets the gen srun exit — so this is not circular.

        Returns True once all sentinels exist, or False if the dedicated
        sentinel timeout is reached first. On False the caller falls back to
        parsing the current log contents. The bounded wait prevents a stuck
        multi-node srun from consuming the whole-test timeout and triggering
        Slurm's kill-on-bad-exit cascade (nvbugs 6487036 / 6487040 / 6487038).
        """
        sentinels = [
            os.path.join(self.test_output_dir, f"gen_server_{i}.done")
            for i in range(self.num_gen_servers)
        ]
        start_time = time.monotonic()
        while True:
            missing = [p for p in sentinels if not os.path.exists(p)]
            if not missing:
                print_info("All gen worker log sentinels present; log flush complete.")
                return True
            elapsed_time = time.monotonic() - start_time
            if elapsed_time > timeout:
                print_info(
                    f"Timeout ({timeout}s) waiting for gen worker log "
                    f"sentinels {missing}; parsing current log contents."
                )
                return False
            print_info(
                f"Waiting for gen worker log sentinels {missing}, elapsed time: {elapsed_time:.0f}s"
            )
            time.sleep(poll_interval)

    def _append_gen_worker_device_step_time(
        self,
        pending_device_step_time: List[dict],
        outputs: List[str],
    ) -> None:
        """Wait for GEN log flush, then append each pending client's metrics.

        A sentinel timeout is a bounded teardown fallback, not a reason to
        discard metrics that are already present in the GEN logs. If the
        fallback parse finds no usable metric, check_test_failure still fails
        the gen_only run before results are uploaded. Other modes in
        DEVICE_STEP_TIME_MODES treat the family as diagnostic, so a fallback
        parse that finds nothing simply omits the columns there.
        """
        if not pending_device_step_time:
            return

        self.wait_for_gen_log_sentinels()
        append_gen_worker_device_step_time(
            self.test_output_dir,
            self.num_gen_servers,
            pending_device_step_time,
            outputs,
        )

    def _append_time_breakdown_metrics(
        self,
        pending_time_breakdown: List[dict],
        outputs: List[str],
        leading_lines_to_skip: Optional[Dict[str, int]] = None,
    ) -> None:
        """Disagg entry point for the shared aggregation; see the module function.

        Deferred to after benchmark_status is written, for the same reason the
        gen_only device step time is (nvbugs 6487036 / 6487040): the ctx and gen
        workers keep appending to their perf_metrics JSONLs until their srun
        exits, and reading early would silently aggregate a truncated run.

        PerfSanityTestConfig.time_breakdown_dir() is what *computed* this path; it
        is handed to DisaggTestCmds as a field (see the construction site) and is
        not a method here. Calling the method on self would raise AttributeError
        after the whole benchmark has already run.
        """
        append_time_breakdown_metrics(
            pending_time_breakdown, outputs, self.perf_metrics_output_dir, leading_lines_to_skip
        )

    def get_server_logs(self, server_idx: int) -> List[str]:
        server_logs = []
        for i in range(self.num_ctx_servers):
            server_logs.append(
                os.path.join(self.test_output_dir, f"trtllm-serve.CTX_{i}.{server_idx}.log")
            )
            server_logs.append(os.path.join(self.test_output_dir, f"ctx_server_{i}.log"))
        for i in range(self.num_gen_servers):
            server_logs.append(
                os.path.join(self.test_output_dir, f"trtllm-serve.GEN_{i}.{server_idx}.log")
            )
            server_logs.append(os.path.join(self.test_output_dir, f"gen_server_{i}.log"))
        server_logs.append(
            os.path.join(self.test_output_dir, f"trtllm-serve.DISAGG_SERVER.{server_idx}.log")
        )
        server_logs.append(os.path.join(self.test_output_dir, "disagg_server.log"))
        server_logs.extend(
            sorted(
                glob.glob(
                    os.path.join(self.test_output_dir, f"trtllm-benchmark.{server_idx}.*.log")
                )
            )
        )
        # Listed only when present, like the benchmark logs above. If the connection warmup
        # fails, report_error then shows its log: the only client-side log at that point.
        connection_warmup_log = self._connection_warmup_log_path(server_idx)
        if os.path.exists(connection_warmup_log):
            server_logs.append(connection_warmup_log)
        server_logs.extend(warmup_pass_logs(self.test_output_dir, server_idx))
        return server_logs

    @staticmethod
    def _wait_for_config_file(config_path: str, timeout: int = 600) -> None:
        """Wait for a config file to be written by the primary (_0) worker."""
        start_time = time.time()
        while not os.path.exists(config_path):
            elapsed = time.time() - start_time
            if elapsed > timeout:
                raise RuntimeError(
                    f"Timed out waiting for config file {config_path} after {timeout}s"
                )
            print_info(f"Waiting for config file {config_path}, elapsed: {elapsed:.0f}s")
            time.sleep(1)

    def _connection_warmup_log_path(self, server_idx: int) -> str:
        return os.path.join(self.test_output_dir, f"trtllm-connection-warmup.{server_idx}.log")

    def _remove_stale_connection_warmup_log(self, server_idx: int) -> None:
        """Delete a previous attempt's connection-warmup log.

        A retry reuses test_output_dir, and get_server_logs feeds this log to the readiness
        wait's error scan, so an error line left by the previous attempt would fail the new
        attempt before it starts.
        """
        log_path = self._connection_warmup_log_path(server_idx)
        if os.path.exists(log_path):
            os.remove(log_path)

    def _measured_client_for_connection_warmup(self, server_idx: int) -> Optional["ClientConfig"]:
        """The measured client whose env, backend and trust_remote_code the warmup reuses.

        Returns None to skip the warmup. Only e2e lanes warm up, as in
        examples/disaggregated/slurm/benchmark/submit.py; gen_only lanes start measuring
        only after the gen queue fills, and warmup requests would count toward that fill.
        AgentX clients run their own warmup phase, and accuracy-only clients measure no
        performance, so a lane with only those skips it.
        """
        configs_for_idx = (
            self.server_configs[server_idx] if server_idx < len(self.server_configs) else None
        )
        if configs_for_idx is None or configs_for_idx[2].benchmark_mode != "e2e":
            return None
        return next(
            (
                client
                for client in self.client_configs.get(server_idx, [])
                if not client.only_run_accuracy
                and client.benchmark_client != AGENTX_BENCHMARK_CLIENT
            ),
            None,
        )

    def _connection_warmup_num_requests(self, server_idx: int) -> int:
        """Two connection-warmup requests per (ctx attention-DP rank, gen attention-DP rank) pair.

        This is the count submit.py sends. The router does not guarantee every pair gets
        one. What matters is that every (gen attention-DP rank, ctx server) pair gets at
        least one: the first such request makes each rank of that ctx server load the gen
        rank's transfer agent. This count averages 2 x (ctx attention-DP size) requests per
        such pair.
        """
        ctx_config, gen_config, _ = self.server_configs[server_idx]
        num_ctx_dp_ranks = self.num_ctx_servers * _attention_dp_size(ctx_config)
        num_gen_dp_ranks = self.num_gen_servers * _attention_dp_size(gen_config)
        return CONNECTION_WARMUP_REQUESTS_PER_RANK_PAIR * num_ctx_dp_ranks * num_gen_dp_ranks

    def _connection_warmup_cmd(
        self, measured_client: "ClientConfig", num_requests: int
    ) -> List[str]:
        """benchmark_serving command that sends all warmup requests at once.

        Uses the lane's model and the measured client's backend and trust_remote_code,
        and tokenizes random ids on the client as the measured client does on the random
        dataset, so it hits the same endpoint the same way; --no-test-input keeps the
        request count exact. The caller adds host and port.
        """
        model_dir = get_model_dir(self.model_name)
        model_path = model_dir if os.path.exists(model_dir) else self.model_name
        cmd = [
            "python",
            "-m",
            "tensorrt_llm.serve.scripts.benchmark_serving",
            "--model",
            model_path,
            "--tokenizer",
            model_path,
            "--dataset-name",
            "random",
            "--random-ids",
            "--tokenize-on-client",
            "--random-input-len",
            str(CONNECTION_WARMUP_ISL),
            "--random-output-len",
            str(CONNECTION_WARMUP_OSL),
            "--num-prompts",
            str(num_requests),
            "--ignore-eos",
            "--non-streaming",
            "--no-test-input",
        ]
        if measured_client.backend:
            cmd += ["--backend", measured_client.backend]
        if measured_client.trust_remote_code:
            cmd.append("--trust-remote-code")
        return cmd

    def _run_connection_warmup(
        self, server_idx: int, hostname: str, port: int, measured_client: "ClientConfig"
    ) -> int:
        """Open the KV-cache transfer connections before the measured clients run.

        Each ctx rank loads a gen rank's transfer agent the first time that gen rank
        requests KV from its ctx server, and it loads agents one at a time on a single
        listener thread. On a large lane the first measured requests would otherwise wait
        tens of seconds behind that queue (nvbugs/6564113: 32 gen ranks, about 1.4 s each
        on oci-jhb). benchmark_serving's single test request (WARMUP_BENCHMARK_MODES)
        reaches only one ctx/gen pair, so it cannot replace this.

        If only some requests fail, the warmup still opened the connections it reached,
        so it logs a warning and the measured clients decide whether the test passes. The
        test fails instead of letting the lane run cold or hang if benchmark_serving exits
        non-zero, runs past CONNECTION_WARMUP_TIMEOUT (capped by the test timeout), or
        every request fails.

        Args:
            server_idx: Index of the disagg server under test.
            hostname: Disagg server host.
            port: Disagg server port.
            measured_client: The client from _measured_client_for_connection_warmup.

        Returns:
            The number of warmup requests that succeeded.

        Raises:
            RuntimeError: benchmark_serving exited non-zero, timed out, or had every
                request fail.
            OSError: benchmark_serving could not be started or its log could not be opened.
        """
        num_requests = self._connection_warmup_num_requests(server_idx)
        cmd = add_host_port_to_cmd(
            self._connection_warmup_cmd(measured_client, num_requests), hostname, port
        )
        log_path = self._connection_warmup_log_path(server_idx)
        timeout_seconds = min(CONNECTION_WARMUP_TIMEOUT, self.timeout)
        # Reuse the measured client's env (proxy settings, HF offline flags, ...):
        # without it the warmup may not reach the server or load the tokenizer.
        env = copy.deepcopy(os.environ)
        env.update(measured_client.to_env())

        print_info(f"Connection warmup: sending {num_requests} short requests. cmd is {cmd}")
        start = time.monotonic()
        try:
            output = _run_benchmark_with_log(cmd, env, log_path, timeout=timeout_seconds)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"Connection warmup: benchmark_serving exited with code {e.returncode}. "
                f"See {log_path}"
            ) from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"Connection warmup: {num_requests} short requests did not finish within "
                f"{timeout_seconds}s, so the servers look wedged. See {log_path}"
            ) from e
        elapsed = time.monotonic() - start
        failed_count = count_failed_requests(output)
        if failed_count >= num_requests:
            raise RuntimeError(
                f"Connection warmup: all {num_requests} requests failed. See {log_path}"
            )
        if failed_count:
            print_warning(
                f"Connection warmup: {failed_count} of {num_requests} requests failed "
                f"({elapsed:.0f}s); connections they missed will open during the measured "
                f"run. See {log_path}"
            )
        else:
            print_info(f"Connection warmup: {num_requests} requests done in {elapsed:.0f}s")
        return num_requests - failed_count

    @staticmethod
    def _dwdp_ctx_rank(saved_env: Dict[str, str]) -> Tuple[int, int]:
        """(rank, world size) of this task inside the DWDP ctx MPI step."""
        try:
            return int(saved_env["SLURM_PROCID"]), int(saved_env["SLURM_NTASKS"])
        except KeyError as error:
            raise RuntimeError(
                f"{DWDP_CTX_SERVING_TYPE} must run under dwdp_ctx_rank.sh inside the DWDP "
                f"ctx srun step, but {DWDP_SAVED_ENV_PREFIX}{error.args[0]} is unset"
            ) from error

    def _dwdp_mpi_worker_config_path(self, server_idx: int) -> str:
        return os.path.join(self.test_output_dir, f"dwdp_ctx_mpi_worker.{server_idx}.yaml")

    def _write_dwdp_mpi_worker_config(
        self, server_idx: int, ctx_cfg: "ServerConfig", world_size: int
    ) -> str:
        """Write the `trtllm-serve disaggregated_mpi_worker` config of the ctx step.

        Rank 0 waits for every rank's reserved address, then lists them as the
        ctx instance urls in world-rank order. disaggregated_mpi_worker assigns
        rank r to the r-th url and runs rank r as that instance's leader, so
        every rank serves the address it reserved itself. Only ctx servers are
        listed: the gen servers are separate sruns, outside this MPI world.
        """
        reserved_dir = os.path.join(self._hostnames_dir(server_idx), "dwdp_reserved")
        deadline = time.time() + self.timeout
        urls = []
        for rank in range(world_size):
            path = os.path.join(reserved_dir, f"{rank}.txt")
            host, port = wait_for_reported_addr(path, max(1, int(deadline - time.time())))
            urls.append(f"{host}:{port}")

        # Same LLM args a plain ctx server gets from its --config file, with
        # the speculative model / load balancer paths already resolved.
        # model_path is set by to_cmd(), which get_commands() runs first.
        # Opt DWDP context instances out of the page-cache release default:
        # each instance is a server of its own, so it would drop the checkpoint
        # files that the other instances on its node are still reading.
        dwdp_page_cache_default = os.environ.get(RELEASE_CHECKPOINT_PAGE_CACHE_ENV, "0")
        ctx_args = (
            yaml.safe_load(ctx_cfg.generate_extra_llm_api_config(dwdp_page_cache_default)) or {}
        )
        ctx_args["backend"] = ctx_cfg.backend
        worker_config = {
            "model": ctx_cfg.model_path,
            "backend": ctx_cfg.backend,
            "internal_request_auth_key": self.internal_request_auth_key,
            "context_servers": {**ctx_args, "num_instances": world_size, "urls": urls},
            "generation_servers": {"num_instances": 0},
        }
        config_path = self._dwdp_mpi_worker_config_path(server_idx)
        tmp_path = f"{config_path}.tmp"
        with open(tmp_path, "w") as f:
            yaml.dump(worker_config, f, default_flow_style=False, sort_keys=False)
        os.replace(tmp_path, config_path)
        print_info(f"DWDP ctx MPI worker config {config_path} generated for {world_size} ranks")
        return config_path

    def _run_dwdp_ctx_worker(
        self,
        server_idx: int,
        configs_for_idx: Optional[Tuple["ServerConfig", "ServerConfig", "DisaggConfig"]],
        benchmark_status_file: str,
    ) -> None:
        """Run one rank of the MPI step hosting every ctx server of a DWDP case.

        DWDP shares expert weights between the ctx servers over MPI, so they
        must be ranks of one MPI world rather than one srun each. This task is
        world rank r and ctx server r: it reserves a port, publishes it as
        CTX_<r>.txt (the hostname file the disagg server reads), and starts
        `trtllm-serve disaggregated_mpi_worker`, which joins MPI_COMM_WORLD.
        dwdp_ctx_rank.sh kept this task's MPI identity away from pytest, so it
        is handed to the child unclaimed.
        """
        if configs_for_idx is None:
            raise RuntimeError(f"No server config for server index {server_idx}")
        ctx_cfg, _, _ = configs_for_idx
        saved_env = dwdp_saved_env(os.environ)
        rank, world_size = self._dwdp_ctx_rank(saved_env)
        if world_size != self.num_ctx_servers:
            raise RuntimeError(
                f"DWDP ctx step has {world_size} tasks but the config declares "
                f"{self.num_ctx_servers} ctx servers"
            )

        # disaggregated_mpi_worker needs each instance's port in its config
        # before any rank starts, so port 0 + --report_addr cannot be used.
        # The reservation stays bound until the server binds the same port.
        worker_port = reserve_mpi_worker_port(self.hostname)
        publish_addr_file(
            os.path.join(self._hostnames_dir(server_idx), "dwdp_reserved", f"{rank}.txt"),
            self.hostname,
            worker_port,
        )
        if rank == 0:
            config_path = self._write_dwdp_mpi_worker_config(server_idx, ctx_cfg, world_size)
        else:
            config_path = self._dwdp_mpi_worker_config_path(server_idx)
            self._wait_for_config_file(config_path, timeout=self.timeout)
        # The disagg server polls for CTX*/GEN* files; publish only once the
        # config exists so it never counts a rank whose step cannot start.
        publish_addr_file(
            self._hostname_file(server_idx, f"CTX_{rank}"), self.hostname, worker_port
        )

        server_cmd = []
        if configs_for_idx[2].numa_bind:
            server_cmd = ["numactl", "-m 0,1"]
        server_cmd += ["trtllm-serve", "disaggregated_mpi_worker", "-c", config_path]
        server_log = os.path.join(self.test_output_dir, f"trtllm-serve.CTX_{rank}.{server_idx}.log")
        worker_env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(DWDP_SAVED_ENV_PREFIX)
        }
        worker_env.update(saved_env)
        worker_env.update(ctx_cfg.to_env())
        server_proc = None
        try:
            print_info(f"Starting DWDP ctx rank {rank}/{world_size}. cmd is {server_cmd}")
            with open(server_log, "w") as log_file:
                launch_time = time.monotonic()
                server_proc = subprocess.Popen(
                    server_cmd, env=worker_env, stdout=log_file, stderr=subprocess.STDOUT
                )
                with WarmupTimeRecorder(
                    server_proc,
                    self._hostname_file(server_idx, f"CTX_{rank}"),
                    launch_time,
                    self.test_output_dir,
                    f"CTX_{rank}",
                    server_idx,
                ):
                    self.wait_for_benchmark_ready(
                        benchmark_status_file, server_proc=server_proc, server_log=server_log
                    )
        finally:
            print_info(f"DWDP ctx rank {rank} stopped")
            if server_proc is not None:
                server_proc.terminate()
                server_proc.wait()

    def run_cmd(self, server_idx: int) -> List[str]:
        """Run commands for a server and return outputs."""
        outputs = []
        benchmark_status_file = os.path.join(
            self.test_output_dir, f"benchmark_status.{server_idx}.txt"
        )
        ctx_cmd, gen_cmd, disagg_cmd = self.server_cmds[server_idx]
        configs_for_idx = (
            self.server_configs[server_idx] if server_idx < len(self.server_configs) else None
        )
        if self.disagg_serving_type == DWDP_CTX_SERVING_TYPE:
            self._run_dwdp_ctx_worker(server_idx, configs_for_idx, benchmark_status_file)
        elif "CTX" in self.disagg_serving_type or "GEN" in self.disagg_serving_type:
            hostname_file = self._hostname_file(server_idx)
            is_ctx = "CTX" in self.disagg_serving_type
            server_cmd = ctx_cmd if is_ctx else gen_cmd

            # Non-primary workers wait for _0 worker to write the config file
            if self.disagg_serving_type not in ("CTX_0", "GEN_0"):
                config_idx = server_cmd.index("--config") + 1
                self._wait_for_config_file(server_cmd[config_idx])

            worker_cfg = None
            if configs_for_idx is not None:
                ctx_cfg, gen_cfg, _ = configs_for_idx
                worker_cfg = ctx_cfg if is_ctx else gen_cfg
            num_frontends = getattr(worker_cfg, "num_serve_frontends", 1) or 1

            if num_frontends > 1:
                # trtllm-serve refuses port 0 / --report_addr with several
                # frontends (each would bind a different port), so reserve the
                # port here and publish it on the worker's behalf; the disagg
                # server's hostname-file reader is unchanged.
                #
                # Publishing before the server is up matches the semantics this
                # replaces rather than loosening them: launch_server publishes at
                # *bind* time, well before it constructs the engine, so a reader
                # has always been able to see the address of a worker that is
                # still loading weights. The disagg server's readiness wait is
                # what covers that, and it is untouched here.
                worker_port = reserve_multi_frontend_port(self.hostname)
                server_cmd = add_host_port_to_cmd(server_cmd, self.hostname, worker_port)
                publish_addr_file(hostname_file, self.hostname, worker_port)
            else:
                # port 0 + --report_addr: the worker binds a kernel-assigned port
                # and publishes host:port itself, so no port is reserved here and
                # left unbound while anything on the node could take it. The disagg
                # server reads these files to build its config, exactly as before.
                server_cmd = add_host_port_to_cmd(server_cmd, self.hostname, 0) + [
                    "--report_addr",
                    hostname_file,
                ]
            try:
                print_info(
                    f"Starting server. disagg_serving_type: {self.disagg_serving_type} cmd is {server_cmd}"
                )
                server_file_path = os.path.join(
                    self.test_output_dir,
                    f"trtllm-serve.{self.disagg_serving_type}.{server_idx}.log",
                )
                worker_env = copy.deepcopy(os.environ)
                if worker_cfg is not None:
                    worker_env.update(worker_cfg.to_env())
                worker_env.update(self.role_env)
                with open(server_file_path, "w") as server_ctx:
                    launch_time = time.monotonic()
                    server_proc = subprocess.Popen(
                        server_cmd,
                        env=worker_env,
                        stdout=server_ctx,
                        stderr=subprocess.STDOUT,
                    )
                    with WarmupTimeRecorder(
                        server_proc,
                        hostname_file,
                        launch_time,
                        self.test_output_dir,
                        self.disagg_serving_type,
                        server_idx,
                    ):
                        self.wait_for_benchmark_ready(
                            benchmark_status_file,
                            server_proc=server_proc,
                            server_log=server_file_path,
                        )
            finally:
                print_info(f"Server {self.disagg_serving_type} stopped")
                stop_server_tree(server_proc, f"Server {self.disagg_serving_type}")

        elif self.disagg_serving_type == "DISAGG_SERVER":
            try:
                # Drop a stale address from a retry so BENCHMARK never sees a dead port.
                disagg_addr_path = self._disagg_server_addr_file(server_idx)
                if os.path.exists(disagg_addr_path):
                    os.remove(disagg_addr_path)
                disagg_env = copy.deepcopy(os.environ)
                if configs_for_idx is not None:
                    _, _, disagg_cfg = configs_for_idx
                    disagg_env.update(to_env_dict(disagg_cfg.server_env_var))
                if self._disagg_server_num_workers() > 1:
                    # A fleet's workers share one public port and its coordinator
                    # listens on a second one. Both stay reserved by this process,
                    # bound but never listened, so the server's own binds share
                    # them while nothing else on the node can take them; the
                    # address is published from this side, which picked it.
                    fleet_port = reserve_multi_frontend_port(self.hostname)
                    disagg_env["TRTLLM_DISAGG_COORDINATOR_PORT"] = str(
                        reserve_mpi_worker_port(self.hostname, purpose="disagg coordinator")
                    )
                    self._generate_disagg_server_config(server_idx, port=fleet_port)
                    publish_addr_file(disagg_addr_path, self.hostname, fleet_port)
                else:
                    self._generate_disagg_server_config(server_idx)
                    # The config carries port 0; publish the resolved address so
                    # the BENCHMARK task can find the server.
                    disagg_cmd = disagg_cmd + ["--report_addr", disagg_addr_path]
                print_info(f"Starting disagg server. cmd is {disagg_cmd}")
                disagg_server_file_path = os.path.join(
                    self.test_output_dir,
                    f"trtllm-serve.{self.disagg_serving_type}.{server_idx}.log",
                )
                with open(disagg_server_file_path, "w") as disagg_server_ctx:
                    disagg_server_proc = subprocess.Popen(
                        disagg_cmd,
                        env=disagg_env,
                        stdout=disagg_server_ctx,
                        stderr=subprocess.STDOUT,
                    )
                    self.wait_for_benchmark_ready(
                        benchmark_status_file,
                        server_proc=disagg_server_proc,
                        server_log=disagg_server_file_path,
                    )
            finally:
                print_info(f"Disagg server {self.disagg_serving_type} stopped")
                stop_server_tree(disagg_server_proc, f"Disagg server {self.disagg_serving_type}")

        elif self.disagg_serving_type == "BENCHMARK":
            # Perf-benchmark clients whose gen-worker device step time must be
            # parsed after the gen-log flush wait. The parse is deferred out of
            # the client loop because gen_server_*.log keeps being written until
            # the gen srun exits, and the gen srun only exits after
            # benchmark_status is written in the finally below. Parsing inside
            # the loop (as before) could read a truncated / not-yet-flushed log
            # and report a wrong mean (nvbugs 6487036 / 6487040).
            pending_device_step_time: List[dict] = []
            benchmark_mode_for_idx = (
                configs_for_idx[2].benchmark_mode if configs_for_idx is not None else None
            )
            collect_device_step_time = benchmark_mode_for_idx in DEVICE_STEP_TIME_MODES
            # Same deferral, same reason: the worker perf_metrics JSONLs are
            # still being written until the workers stop.
            pending_time_breakdown: List[dict] = []
            # perf_metrics_output_dir is non-empty exactly when the
            # time_breakdown modifier is on (PerfSanityTestConfig.time_breakdown_dir
            # is the single master switch), so there is no second predicate to
            # keep in sync with it.
            collect_time_breakdown = bool(self.perf_metrics_output_dir)
            # Requests that succeeded before the measured client started: the
            # connection warmup's and the warmup pass's.
            num_unmeasured_requests = 0
            # Filled only when un-measured requests ran with the time breakdown on.
            unmeasured_line_counts: Dict[str, int] = {}
            unmeasured_lines_counted = False
            try:
                self._remove_stale_connection_warmup_log(server_idx)
                for stale_log in warmup_pass_logs(self.test_output_dir, server_idx):
                    os.remove(stale_log)
                disagg_server_hostname, disagg_server_port = (
                    self._get_disagg_server_hostname_and_port(server_idx)
                )

                wait_for_endpoint_ready(
                    f"http://{disagg_server_hostname}:{disagg_server_port}/health",
                    timeout=min(
                        self.timeout, server_ready_timeout(DISAGG_SERVER_READY_TIMEOUT, "DISAGG")
                    ),
                    check_files=self.get_server_logs(server_idx),
                )
                observations = self._collect_worker_startup_observations(server_idx)
                write_startup_observations(self.test_output_dir, server_idx, observations)

                measured_client = self._measured_client_for_connection_warmup(server_idx)
                if measured_client is not None:
                    num_unmeasured_requests += self._run_connection_warmup(
                        server_idx, disagg_server_hostname, disagg_server_port, measured_client
                    )

                client_configs = self.client_configs.get(server_idx, [])
                client_cmds = self.client_cmds[server_idx]
                loop_configs = [
                    client_configs[client_idx] if client_idx < len(client_configs) else None
                    for client_idx in range(len(client_cmds))
                ]
                warmup_plan = warmup_pass_plan_for(
                    loop_configs, benchmark_mode_for_idx, collect_time_breakdown
                )

                # Run all clients for this server
                for client_idx, client_cmd in enumerate(client_cmds):
                    client_config = loop_configs[client_idx]
                    only_run_accuracy = bool(client_config and client_config.only_run_accuracy)

                    if not only_run_accuracy:
                        num_warmup_requests = warmup_plan[client_idx]
                        if not num_warmup_requests and warmup_pass_requests_for(
                            client_config, benchmark_mode_for_idx
                        ):
                            warn_skipped_warmup_pass(client_idx)
                        if num_warmup_requests:
                            # The pass runs between two clients' gen-log windows,
                            # so neither one's device step time counts its
                            # iterations: close the previous client's window
                            # here, and open this client's after the pass.
                            if collect_device_step_time and pending_device_step_time:
                                pending_device_step_time[-1]["end_offsets"] = gen_worker_log_sizes(
                                    self.test_output_dir, self.num_gen_servers
                                )
                            num_unmeasured_requests += run_warmup_pass(
                                client_cmd,
                                client_config,
                                num_warmup_requests,
                                disagg_server_hostname,
                                disagg_server_port,
                                warmup_pass_log_path(self.test_output_dir, server_idx, client_idx),
                                timeout=min(self.timeout, DEFAULT_TIMEOUT),
                            )
                        # The time breakdown skips only leading lines, so count
                        # them once, before the first measured client. warmup_plan
                        # gives the later clients no pass while it is collected.
                        if (
                            collect_time_breakdown
                            and num_unmeasured_requests
                            and not unmeasured_lines_counted
                        ):
                            unmeasured_line_counts = wait_for_unmeasured_line_counts(
                                self.perf_metrics_output_dir, num_unmeasured_requests
                            )
                            unmeasured_lines_counted = True

                        benchmark_file_path = os.path.join(
                            self.test_output_dir, f"trtllm-benchmark.{server_idx}.{client_idx}.log"
                        )
                        client_cmd_with_port = add_host_port_to_cmd(
                            client_cmd, disagg_server_hostname, disagg_server_port
                        )
                        print_info(f"Starting benchmark. cmd is {client_cmd_with_port}")

                        # Snapshot gen_server log sizes so each client's stats
                        # cover only iterations driven by that client. Unless a
                        # warmup pass closed it above, this is also the *end*
                        # bound of the previous client's window (see the fixup
                        # below): taken here, it is necessarily after that
                        # client returned, so it absorbs whatever the gen
                        # workers flushed late. Modes outside
                        # DEVICE_STEP_TIME_MODES skip this and must not wait for
                        # the GEN teardown sentinel.
                        gen_log_start_offsets = None
                        if collect_device_step_time:
                            gen_log_start_offsets = gen_worker_log_sizes(
                                self.test_output_dir, self.num_gen_servers
                            )
                            if (
                                pending_device_step_time
                                and pending_device_step_time[-1]["end_offsets"] is None
                            ):
                                # Close the previous client's window here rather
                                # than at its own return: this snapshot is the
                                # first byte of the current client's segment, so
                                # it cannot exclude an iteration the previous
                                # client drove, however late it flushed. The
                                # final record keeps end_offsets None and reads
                                # to EOF.
                                pending_device_step_time[-1]["end_offsets"] = gen_log_start_offsets

                        bench_env = copy.deepcopy(os.environ)
                        if client_config:
                            bench_env.update(client_config.to_env())
                        # Keep aiperf's artifacts (its own logs included) with
                        # the rest of the lane's output; ignored by other
                        # clients.
                        bench_env["TRTLLM_AGENTX_ARTIFACT_DIR"] = os.path.join(
                            self.test_output_dir, f"agentx.{server_idx}.{client_idx}"
                        )
                        output = _run_benchmark_with_log(
                            client_cmd_with_port,
                            bench_env,
                            benchmark_file_path,
                        )

                        outputs.append(output)
                        if collect_device_step_time:
                            # Defer the gen-worker device-step-time parse until
                            # the gen logs are flushed (see below); remember
                            # where to write the summary back.
                            pending_device_step_time.append(
                                {
                                    "output_index": len(outputs) - 1,
                                    "benchmark_file_path": benchmark_file_path,
                                    "start_offsets": gen_log_start_offsets,
                                    "end_offsets": None,
                                    # Only the gen_only modes reach a steady
                                    # state the config determines; e2e keeps
                                    # the modal bucket.
                                    "expected_ngen": (
                                        expected_gen_only_ngen(
                                            configs_for_idx[1],
                                            client_config.concurrency,
                                            self.num_gen_servers,
                                        )
                                        if benchmark_mode_for_idx in GEN_ONLY_MODES
                                        and client_config is not None
                                        else None
                                    ),
                                }
                            )
                        if collect_time_breakdown:
                            pending_time_breakdown.append(
                                {
                                    "output_index": len(outputs) - 1,
                                    "benchmark_file_path": benchmark_file_path,
                                    "benchmark_mode": benchmark_mode_for_idx,
                                    "warmup": bool(client_config and client_config.warmup),
                                    "expected_requests": (
                                        client_config.num_requests if client_config else 0
                                    ),
                                }
                            )
                    else:
                        print_info(
                            f"Skipping perf benchmark for client {client_idx}: "
                            "only_run_accuracy=True"
                        )
                        outputs.append("")

                # Prefer per-client AccuracyConfig (sourced from yaml). Fall back
                # to ACCURACY_CONFIG_JSON env-var injected by submit.py for older
                # workflows.
                accuracy_cfg = None
                if client_configs and client_configs[0].accuracy_config:
                    accuracy_cfg = client_configs[0].accuracy_config
                else:
                    acc_cfg_json = os.environ.get("ACCURACY_CONFIG_JSON")
                    if acc_cfg_json:
                        import json as _json

                        accuracy_cfg = AccuracyConfig.from_dict(_json.loads(acc_cfg_json))

                if accuracy_cfg and accuracy_cfg.enable_accuracy_test:
                    accuracy_cfg.run(
                        model_name=self.model_name,
                        server_hostname=disagg_server_hostname,
                        server_port=disagg_server_port,
                        output_dir=self.test_output_dir,
                        server_idx=server_idx,
                    )

            finally:
                with open(benchmark_status_file, "w") as status_file:
                    status_file.write("Done")

            # benchmark_status is written, so the gen workers can now stop and
            # their srun will exit and drop gen_server_{i}.done. Wait once for
            # those sentinels (bounded independently of the whole-test timeout),
            # then parse each benchmark client's gen-worker device step time a
            # single time. A timeout falls back to the current log contents.
            # Every mode in DEVICE_STEP_TIME_MODES (gen_only, e2e) populates this
            # queue, so e2e now pays the sentinel wait too. That is bounded and
            # small: slurm_launch_draft.sh touches gen_server_{i}.done for every
            # disagg mode (only the *ctx* server loop is gated on gen_only), so no
            # mode waits out GEN_LOG_SENTINEL_TIMEOUT for a sentinel that is never
            # written, and the parse itself seeks to this client's byte window
            # instead of rescanning the log. Modes outside the tuple leave the
            # queue empty and skip both steps.
            self._append_gen_worker_device_step_time(pending_device_step_time, outputs)
            self._append_time_breakdown_metrics(
                pending_time_breakdown,
                outputs,
                leading_lines_to_skip=unmeasured_line_counts,
            )

        return outputs

    def _run_local_role(self, server_idx: int, errors: List[Exception]) -> None:
        """Run one non-benchmark role; GEN roles also leave the srun log sentinels."""
        gen_log_link = gen_sentinel = None
        if self.disagg_serving_type.startswith("GEN_"):
            gen_idx = self.disagg_serving_type.split("_", 1)[1]
            gen_log_link = os.path.join(self.test_output_dir, f"gen_server_{gen_idx}.log")
            gen_sentinel = os.path.join(self.test_output_dir, f"gen_server_{gen_idx}.done")
            for stale in (gen_log_link, gen_sentinel):
                if os.path.lexists(stale):
                    os.remove(stale)
            # The device-step-time parser reads gen_server_{i}.log, which on
            # Slurm is the gen srun's output; locally all gen ranks write to
            # the worker's own log.
            os.symlink(f"trtllm-serve.{self.disagg_serving_type}.{server_idx}.log", gen_log_link)
        try:
            self.run_cmd(server_idx)
        except Exception as e:  # re-raised by run_local
            errors.append(e)
        finally:
            if gen_sentinel:
                open(gen_sentinel, "w").close()

    def run_local(self, server_idx: int) -> List[str]:
        """Run every role of one server index on this node and return the outputs.

        Each ctx and gen worker gets its own slice of the visible GPUs. The
        roles run the same run_cmd paths as their Slurm steps, in threads of
        this process, and the benchmark role runs last in the calling thread.
        """
        ctx_cfg, gen_cfg, disagg_cfg = self.server_configs[server_idx]
        if disagg_cfg.benchmark_mode != "e2e" or self.dwdp_size:
            raise ValueError(
                "Single-node disagg runs support the e2e mode without DWDP only; "
                "other modes need the Slurm launcher."
            )
        workers = [(f"CTX_{i}", ctx_cfg.gpus) for i in range(self.num_ctx_servers)]
        workers += [(f"GEN_{i}", gen_cfg.gpus) for i in range(self.num_gen_servers)]
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = (
            [d for d in visible.split(",") if d]
            if visible
            else [str(i) for i in range(get_device_count())]
        )
        required = sum(gpus for _, gpus in workers)
        if required > len(devices):
            pytest.skip(f"Single-node disagg needs {required} GPUs; this node has {len(devices)}.")

        shutil.rmtree(self._hostnames_dir(server_idx), ignore_errors=True)
        benchmark_status_file = os.path.join(
            self.test_output_dir, f"benchmark_status.{server_idx}.txt"
        )
        if os.path.exists(benchmark_status_file):
            os.remove(benchmark_status_file)

        preexisting_pids = {p.pid for p in psutil.Process().children(recursive=True)}
        errors: List[Exception] = []
        threads = []
        role_cmds = []
        start = 0
        for role, gpus in workers:
            role_cmds.append(
                self._replace(
                    disagg_serving_type=role,
                    role_env={"CUDA_VISIBLE_DEVICES": ",".join(devices[start : start + gpus])},
                )
            )
            start += gpus
        role_cmds.append(self._replace(disagg_serving_type="DISAGG_SERVER"))
        for cmds in role_cmds:
            thread = threading.Thread(
                target=cmds._run_local_role,
                args=(server_idx, errors),
                name=f"disagg-{cmds.disagg_serving_type}",
                daemon=True,
            )
            thread.start()
            threads.append(thread)
        benchmark_result: List[List[str]] = []
        benchmark_errors: List[Exception] = []

        def run_benchmark() -> None:
            try:
                benchmark_result.append(
                    self._replace(disagg_serving_type="BENCHMARK").run_cmd(server_idx)
                )
            except BaseException as e:  # re-raised below, incl. pytest outcomes
                benchmark_errors.append(e)

        benchmark_thread = threading.Thread(
            target=run_benchmark, name="disagg-BENCHMARK", daemon=True
        )
        benchmark_thread.start()
        try:
            # A dead role never publishes its address, so the benchmark would
            # sit in its readiness wait; stop as soon as any role fails.
            while benchmark_thread.is_alive() and not errors:
                benchmark_thread.join(timeout=5)
        finally:
            # Normally written by the benchmark role; stops the other roles.
            if not os.path.exists(benchmark_status_file):
                with open(benchmark_status_file, "w") as status_file:
                    status_file.write("Done")
            # After a failure, roles still waiting for a dead peer's address
            # start no process and never see the status file; leave those
            # daemon threads once the roles that did start processes stop.
            # Each started role stops its server within SERVER_STOP_TIMEOUT.
            join_timeout = 120 if errors or benchmark_errors else SERVER_STOP_TIMEOUT + 60
            _join_threads(threads, join_timeout)
            if benchmark_thread.is_alive() or any(t.is_alive() for t in threads):
                # The benchmark client, a server that ignored termination, or
                # its descendants would otherwise keep running past the test.
                _terminate_descendants(preexisting_pids)
                _join_threads([*threads, benchmark_thread], 120)
        if errors:
            raise errors[0]
        if benchmark_errors:
            raise benchmark_errors[0]
        return benchmark_result[0]

    def get_cmd_str(self, server_idx: int) -> List[str]:
        return ["multi-node disaggregated server tests, please check config files"]


class AggrGenOnlyNoContextCmds(NamedTuple):
    """Commands for gen_only_no_context: one gen worker, a proxy, no ctx fleet."""

    server_cmds: List[Tuple[List[str], List[str]]]
    client_cmds: Dict[int, List[List[str]]]
    timeout: int
    num_gen_servers: int
    output_dir: str
    test_output_dir: str
    model_name: str = ""
    internal_request_auth_key: str = ""
    client_configs: Dict[int, List["ClientConfig"]] = {}
    server_configs: List[Tuple["ServerConfig", "ServerConfig", "DisaggConfig"]] = []
    router_config: Optional[dict] = None
    gen_router_config: Optional[dict] = None
    server_config_extra: Optional[dict] = None
    perf_metrics_output_dir: str = ""

    def _gen_worker_log(self, server_idx: int, gen_idx: int = 0) -> str:
        return os.path.join(self.test_output_dir, f"gen_server_{gen_idx}.log")

    def get_server_logs(self, server_idx: int) -> List[str]:
        """Logs wait_for_endpoint_ready scans for a fatal error while polling."""
        server_logs = [self._gen_worker_log(server_idx, i) for i in range(self.num_gen_servers)]
        server_logs.append(os.path.join(self.test_output_dir, "disagg_server.log"))
        server_logs.extend(
            sorted(
                glob.glob(
                    os.path.join(self.test_output_dir, f"trtllm-benchmark.{server_idx}.*.log")
                )
            )
        )
        return server_logs

    def _write_proxy_config(self, server_idx: int, gen_urls: List[str]) -> str:
        """Write the proxy's config: zero context servers, one generation server."""
        server_config = {
            "hostname": "localhost",
            "port": 0,
            "backend": "pytorch",
            "internal_request_auth_key": self.internal_request_auth_key,
            "context_servers": {
                "num_instances": 0,
                "urls": [],
            },
            "generation_servers": {
                "num_instances": self.num_gen_servers,
                "urls": gen_urls,
            },
        }
        if self.router_config:
            server_config["generation_servers"]["router"] = copy.deepcopy(self.router_config)
        if self.gen_router_config:
            server_config["generation_servers"]["router"] = copy.deepcopy(self.gen_router_config)
        if self.server_config_extra:
            reserved = {
                "port",
                "hostname",
                "internal_request_auth_key",
                "context_servers",
                "generation_servers",
            }
            clobbered = sorted(reserved & set(self.server_config_extra))
            if clobbered:
                raise RuntimeError(
                    f"server_config_extra may not override harness-owned keys {clobbered}: "
                    "the port is kernel-assigned and reported back via --report_addr, and "
                    "the server urls are discovered at runtime."
                )
            server_config.update(copy.deepcopy(self.server_config_extra))
        if self.perf_metrics_output_dir:
            server_config["perf_metrics_output_dir"] = self.perf_metrics_output_dir
        config_path = os.path.join(self.test_output_dir, f"server_config.{server_idx}.yaml")
        with open(config_path, "w") as config_file:
            yaml.dump(server_config, config_file)
        print_info(f"Server config file {config_path} generated")
        return config_path

    def run_cmd(self, server_idx: int) -> List[str]:
        """Start the gen worker, then the proxy, then run every client."""
        outputs = []
        gen_cmd, disagg_cmd = self.server_cmds[server_idx]
        configs_for_idx = (
            self.server_configs[server_idx] if server_idx < len(self.server_configs) else None
        )
        gen_cfg = configs_for_idx[1] if configs_for_idx is not None else None
        disagg_cfg = configs_for_idx[2] if configs_for_idx is not None else None

        pending_device_step_time: List[dict] = []
        pending_time_breakdown: List[dict] = []
        collect_time_breakdown = bool(self.perf_metrics_output_dir)

        gen_proc = None
        proxy_proc = None
        gen_warmup_recorder = None
        try:
            num_frontends = getattr(gen_cfg, "num_serve_frontends", 1) or 1
            gen_addr_path = os.path.join(self.test_output_dir, f"GEN_0.{server_idx}.addr")
            if os.path.exists(gen_addr_path):
                os.remove(gen_addr_path)
            if num_frontends > 1:
                # trtllm-serve refuses port 0 / --report_addr with several
                # frontends, so reserve the port here and publish it on the
                # worker's behalf, as DisaggTestCmds does for its workers.
                gen_port = reserve_multi_frontend_port("localhost")
                gen_cmd_with_port = add_host_port_to_cmd(gen_cmd, "localhost", gen_port)
                publish_addr_file(gen_addr_path, "localhost", gen_port)
            else:
                gen_cmd_with_port = add_host_port_to_cmd(gen_cmd, "localhost", 0) + [
                    "--report_addr",
                    gen_addr_path,
                ]
            print_info(f"Starting gen worker. cmd is {gen_cmd_with_port}")
            gen_log_path = self._gen_worker_log(server_idx)
            gen_env = copy.deepcopy(os.environ)
            if gen_cfg is not None:
                gen_env.update(gen_cfg.to_env())
            # With zero context servers, both the gen worker and the proxy must run
            # in benchmark gen-only mode, whichever launcher started this test.
            gen_env[GEN_ONLY_NO_CONTEXT_ENV] = "1"
            with open(gen_log_path, "a") as gen_ctx:
                launch_time = time.monotonic()
                gen_proc = subprocess.Popen(
                    gen_cmd_with_port,
                    env=gen_env,
                    stdout=gen_ctx,
                    stderr=subprocess.STDOUT,
                )
                # Uploaded only for a gen worker that spans nodes (is_multi_node_case).
                if gen_cfg is not None and spans_nodes(gen_cfg):
                    gen_warmup_recorder = WarmupTimeRecorder(
                        gen_proc,
                        gen_addr_path,
                        launch_time,
                        self.test_output_dir,
                        "GEN_0",
                        server_idx,
                    )
                gen_host, gen_port = wait_for_reported_addr(gen_addr_path, self.timeout, gen_proc)

                self._write_proxy_config(server_idx, [f"{gen_host}:{gen_port}"])
                proxy_addr_path = os.path.join(
                    self.test_output_dir, f"DISAGG_SERVER.{server_idx}.addr"
                )
                if os.path.exists(proxy_addr_path):
                    os.remove(proxy_addr_path)
                proxy_cmd = disagg_cmd + ["--report_addr", proxy_addr_path]
                print_info(f"Starting disagg proxy. cmd is {proxy_cmd}")
                proxy_log_path = os.path.join(self.test_output_dir, "disagg_server.log")
                proxy_env = copy.deepcopy(os.environ)
                if disagg_cfg is not None:
                    proxy_env.update(to_env_dict(disagg_cfg.server_env_var))
                proxy_env[GEN_ONLY_NO_CONTEXT_ENV] = "1"
                with open(proxy_log_path, "w") as proxy_ctx:
                    proxy_proc = subprocess.Popen(
                        proxy_cmd,
                        env=proxy_env,
                        stdout=proxy_ctx,
                        stderr=subprocess.STDOUT,
                    )
                    proxy_host, proxy_port = wait_for_reported_addr(
                        proxy_addr_path, self.timeout, proxy_proc
                    )
                    wait_for_endpoint_ready(
                        f"http://{proxy_host}:{proxy_port}/health",
                        timeout=min(
                            self.timeout,
                            server_ready_timeout(DISAGG_SERVER_READY_TIMEOUT, "DISAGG"),
                        ),
                        check_files=self.get_server_logs(server_idx),
                        server_proc=proxy_proc,
                    )
                    observation = collect_startup_observation(
                        f"{gen_host}:{gen_port}",
                        [gen_log_path],
                        "gen",
                        "GEN_0",
                    )
                    write_startup_observations(self.test_output_dir, server_idx, [observation])

                    client_configs = self.client_configs.get(server_idx, [])
                    for client_idx, client_cmd in enumerate(self.client_cmds[server_idx]):
                        client_config = (
                            client_configs[client_idx] if client_idx < len(client_configs) else None
                        )
                        only_run_accuracy = bool(client_config and client_config.only_run_accuracy)
                        if only_run_accuracy:
                            print_info(
                                f"Skipping perf benchmark for client {client_idx}: "
                                "only_run_accuracy=True"
                            )
                            outputs.append("")
                            continue

                        benchmark_file_path = os.path.join(
                            self.test_output_dir,
                            f"trtllm-benchmark.{server_idx}.{client_idx}.log",
                        )
                        client_cmd_with_port = add_host_port_to_cmd(
                            client_cmd, proxy_host, proxy_port
                        )
                        print_info(f"Starting benchmark. cmd is {client_cmd_with_port}")

                        gen_log_start_offsets = gen_worker_log_sizes(
                            self.test_output_dir, self.num_gen_servers
                        )
                        if pending_device_step_time:
                            pending_device_step_time[-1]["end_offsets"] = gen_log_start_offsets

                        bench_env = copy.deepcopy(os.environ)
                        if client_config:
                            bench_env.update(client_config.to_env())
                        bench_env["TRTLLM_AGENTX_ARTIFACT_DIR"] = os.path.join(
                            self.test_output_dir, f"agentx.{server_idx}.{client_idx}"
                        )
                        output = _run_benchmark_with_log(
                            client_cmd_with_port,
                            bench_env,
                            benchmark_file_path,
                        )
                        outputs.append(output)
                        pending_device_step_time.append(
                            {
                                "output_index": len(outputs) - 1,
                                "benchmark_file_path": benchmark_file_path,
                                "start_offsets": gen_log_start_offsets,
                                "end_offsets": None,
                                # One gen worker, by construction of this mode.
                                "expected_ngen": (
                                    expected_gen_only_ngen(gen_cfg, client_config.concurrency, 1)
                                    if client_config is not None
                                    else None
                                ),
                            }
                        )
                        if collect_time_breakdown:
                            pending_time_breakdown.append(
                                {
                                    "output_index": len(outputs) - 1,
                                    "benchmark_file_path": benchmark_file_path,
                                    "benchmark_mode": GEN_ONLY_NO_CONTEXT_MODE,
                                    "warmup": bool(client_config and client_config.warmup),
                                    "expected_requests": (
                                        client_config.num_requests if client_config else 0
                                    ),
                                }
                            )

                    # Prefer the per-client AccuracyConfig, falling back to ACCURACY_CONFIG_JSON.
                    accuracy_cfg = None
                    if client_configs and client_configs[0].accuracy_config:
                        accuracy_cfg = client_configs[0].accuracy_config
                    else:
                        acc_cfg_json = os.environ.get("ACCURACY_CONFIG_JSON")
                        if acc_cfg_json:
                            import json as _json

                            accuracy_cfg = AccuracyConfig.from_dict(_json.loads(acc_cfg_json))

                    if accuracy_cfg and accuracy_cfg.enable_accuracy_test:
                        accuracy_cfg.run(
                            model_name=self.model_name,
                            server_hostname=proxy_host,
                            server_port=proxy_port,
                            output_dir=self.test_output_dir,
                            server_idx=server_idx,
                        )
        finally:
            if gen_warmup_recorder is not None:
                gen_warmup_recorder.stop()
            for proc, name in ((proxy_proc, "disagg proxy"), (gen_proc, "gen worker")):
                if proc:
                    print_info(f"Stopping {name}")
                    proc.terminate()
                    proc.wait()

        append_gen_worker_device_step_time(
            self.test_output_dir,
            self.num_gen_servers,
            pending_device_step_time,
            outputs,
        )
        append_time_breakdown_metrics(pending_time_breakdown, outputs, self.perf_metrics_output_dir)
        return outputs

    def get_cmd_str(self, server_idx: int) -> List[str]:
        return ["gen_only_no_context tests, please check config files"]


def parse_select_pattern(select_pattern: str) -> list:
    """Parse select pattern (server config names).

    Args:
        select_pattern: Server config names separated by comma
            (e.g., "r1_fp4_v2_dep4_mtp1_1k1k,r1_fp4_v2_tep4_mtp3_1k1k,r1_fp4_v2_tp4_mtp3_1k1k").

    Returns:
        List of server config name strings.
    """
    return [name.strip() for name in select_pattern.split(",")]


def format_test_label(benchmark_mode: str, time_breakdown: bool = False) -> str:
    """Compose the mode segments of a test id: "<mode>" or "<mode>-<modifier>".

    The single formatter for both the parametrised test id (get_disagg_test_cases)
    and the DisaggConfig/ServerConfig name that becomes s_test_case_name. Those
    two are built in different places, and a dashboard name that no longer
    reverses into a runnable pytest id is a silent break -- the number is still
    uploaded, it just cannot be reproduced.
    """
    if time_breakdown:
        return f"{benchmark_mode}-{TIME_BREAKDOWN_MODIFIER}"
    return benchmark_mode


def parse_test_string(test_case_name: str):
    """Parse test case name to get config base name, select pattern, runtime, and benchmark_mode.

    Test name formats:
    - Disagg: disagg_upload-{e2e|gen_only}[-{modifier}]-{config_base}
    - ctx_only / gen_only_no_context:
      aggr_upload-{ctx_only|gen_only_no_context}[-{modifier}]-{config_base}
      (runs the aggregated launch path but reads a disagg config)
    - Regular aggr: aggr_upload-{config}-{server_name}

    The modifier segment is optional and drawn from the closed TEST_ID_MODIFIERS
    vocabulary, so mode and instrumentation are orthogonal. It is unambiguous
    against the config stem because no config stem's first "-"-segment is a
    modifier -- get_disagg_test_cases enforces that at collection time.

    Returns:
        tuple: (config_base_name, select_pattern, runtime_mode, benchmark_mode,
                time_breakdown)
            - runtime_mode: "aggregated" or "disaggregated"
            - benchmark_mode: a DISAGG_CONFIG_MODES member, or None (normal aggr)
            - time_breakdown: True when the time_breakdown modifier is present
    """
    labels = test_case_name.split("-")

    # ValueError rather than assert throughout: these are test-id grammar
    # violations, and `python -O` (or a future PYTHONOPTIMIZE in a CI image)
    # removes assert statements, which would turn a malformed id into a silent
    # IndexError or a run against the wrong config instead of a clear rejection.
    if len(labels) <= 1:
        raise ValueError(f"perf_sanity test must have a config file: {test_case_name}")

    prefix = labels[0]
    is_disagg_prefix = "disagg" in prefix
    is_aggr_prefix = "aggr" in prefix

    def split_modifiers(rest: List[str]) -> Tuple[bool, str]:
        """Peel the optional modifier segment off the front of the stem."""
        time_breakdown = bool(rest) and rest[0] == TIME_BREAKDOWN_MODIFIER
        if time_breakdown:
            rest = rest[1:]
        if not rest:
            raise ValueError(f"Test name has a modifier but no config: {test_case_name}")
        return time_breakdown, "-".join(rest)

    if is_disagg_prefix:
        # disagg_upload-{e2e|gen_only}[-{modifier}]-{config_base}
        if len(labels) <= 2:
            raise ValueError(f"Disagg test must have benchmark_mode and config: {test_case_name}")
        benchmark_mode = labels[1]
        if benchmark_mode not in DISAGG_BENCHMARK_MODES:
            raise ValueError(
                f"Invalid benchmark_mode for disagg: {benchmark_mode}. Expected one of "
                f"{', '.join(repr(mode) for mode in DISAGG_BENCHMARK_MODES)}."
            )
        runtime_mode = "disaggregated"
        time_breakdown, config_base_name = split_modifiers(labels[2:])
        select_pattern = None
    elif is_aggr_prefix:
        # Check if this is a disagg config on the aggregated path
        # (aggr_upload-{mode}[-{modifier}]-{config_base})
        if len(labels) > 2 and labels[1] in AGGREGATED_DISAGG_YAML_MODES:
            # Runs in aggregated mode but reads disagg config
            benchmark_mode = labels[1]
            runtime_mode = "aggregated"
            time_breakdown, config_base_name = split_modifiers(labels[2:])
            select_pattern = None
        else:
            # Regular aggr: aggr_upload-config_yml or aggr_upload-config_yml-server_config_name
            benchmark_mode = None
            runtime_mode = "aggregated"
            time_breakdown = False
            config_base_name = labels[1]
            # select_pattern is server config name (e.g., "r1_fp8_dep8_mtp1_1k1k")
            select_pattern = "-".join(labels[2:]) if len(labels) > 2 else None
    else:
        raise ValueError(f"Invalid test name prefix: {prefix}")

    return config_base_name, select_pattern, runtime_mode, benchmark_mode, time_breakdown


def get_config_dir(benchmark_mode: Optional[str]) -> str:
    """Get config directory based on benchmark_mode.

    Args:
        benchmark_mode: a DISAGG_CONFIG_MODES member, or None (for normal aggr)

    Returns:
        str: Absolute config directory path
    """
    if benchmark_mode in DISAGG_CONFIG_MODES:
        config_dir = DISAGG_CONFIG_FOLDER
    else:
        config_dir = AGG_CONFIG_FOLDER
    # If relative path, join with llm root
    if not os.path.isabs(config_dir):
        config_dir = os.path.join(get_llm_root(), config_dir)
    return config_dir


class PerfSanityTestConfig:
    """Configuration for perf sanity tests."""

    def __init__(self, test_case_name: str, output_dir: str):
        self._output_dir = output_dir
        self._perf_results: Dict[int, List[Dict[str, float]]] = {}

        # Initialize server configs
        self.server_configs: List = []
        self.server_client_configs: Dict[int, List[ClientConfig]] = {}
        # Cases of the aggregated server configs with breakdown_configs, which have no clients.
        self.server_breakdown_configs: Dict[int, List[BreakdownCaseConfig]] = {}

        # Parse test case name
        self.parse_test_case_name(test_case_name)

    def parse_test_case_name(self, test_case_name: str):
        """Parse test case name into components."""
        self._test_param_labels = test_case_name

        def get_gpu_type() -> str:
            try:
                output = subprocess.check_output(
                    "nvidia-smi -q | grep 'Product Name' | head -1",
                    shell=True,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                if PLACEHOLDER_GPU_NAME in output:
                    compute_cap = (
                        subprocess.check_output(
                            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                            stderr=subprocess.DEVNULL,
                            text=True,
                        )
                        .splitlines()[0]
                        .strip()
                    )
                    return PLACEHOLDER_GPU_MAPPING.get(
                        (compute_cap, platform.machine()), "unsupported"
                    )
                model = output.split()[-1]
                return SUPPORTED_GPU_MAPPING.get(model, "unsupported")
            except (subprocess.CalledProcessError, FileNotFoundError, IndexError):
                raise RuntimeError("Failed to get GPU type")

        self.upload_to_db = "upload" in test_case_name.split("-")[0] and bool(
            os.environ.get("OPEN_SEARCH_DB_BASE_URL", "")
        )
        self.gpu_type = get_gpu_type()
        self.page_cache_release_default = default_release_checkpoint_page_cache(self.gpu_type)
        if (
            self.page_cache_release_default is not None
            or self.gpu_type in RELEASE_CHECKPOINT_PAGE_CACHE_GPU_TYPES
        ):
            print_info(
                f"{RELEASE_CHECKPOINT_PAGE_CACHE_ENV} for servers whose env_vars do not "
                f"set it: {self.page_cache_release_default or 'unset'} (gpu {self.gpu_type}, "
                f"Lustre lock lru_max_age {lustre_lock_max_age_ms()} ms)"
            )

        # Parse test case name to get config_base_name, select_pattern, runtime,
        # benchmark_mode and the time_breakdown modifier
        (
            config_base_name,
            self.select_pattern,
            runtime,
            self.benchmark_mode,
            self.time_breakdown,
        ) = parse_test_string(test_case_name)

        # Set runtime based on parsed result
        if self.benchmark_mode == GEN_ONLY_NO_CONTEXT_MODE:
            self.runtime = GEN_ONLY_NO_CONTEXT_RUNTIME
        elif runtime == "disaggregated":
            self.runtime = "multi_node_disagg_server"
        else:
            self.runtime = "aggr_server"

        # Set config_file
        self.config_file = (
            f"{config_base_name}.yaml"
            if not config_base_name.endswith(".yaml")
            else config_base_name
        )

        # Get config_dir based on benchmark_mode
        self.config_dir = get_config_dir(self.benchmark_mode)

    def parse_config_file(self):
        """Parse config file based on runtime and benchmark_mode."""
        config_file_path = os.path.join(self.config_dir, self.config_file)

        # benchmark_mode determines which parser to use:
        # - DISAGG_CONFIG_MODES: use _parse_disagg_config_file (reads disagg config)
        # - None (normal aggr): use _parse_aggr_config_file
        if self.benchmark_mode in DISAGG_CONFIG_MODES:
            self._parse_disagg_config_file(config_file_path, self.config_file)
        else:
            # Normal aggregated mode
            self._parse_aggr_config_file(config_file_path)

    def _parse_aggr_config_file(self, config_file_path: str):
        """Parse YAML config file for aggregated server."""
        # Parse selection pattern (server config names)
        if self.select_pattern:
            selected_server_names = parse_select_pattern(self.select_pattern)
        else:
            selected_server_names = None

        with open(config_file_path, "r") as f:
            config = yaml.safe_load(f)

        metadata = config.get("metadata", {})
        hardware = config.get("hardware", {})
        gpus_per_node = hardware.get("gpus_per_node", 0)

        model_name = metadata.get("model_name", "")

        server_configs = []
        server_client_configs = {}
        server_breakdown_configs = {}

        for server_idx, server_config_data in enumerate(config["server_configs"]):
            # Check if this server should be included based on selected_server_names
            if (
                selected_server_names is not None
                and server_config_data.get("name") not in selected_server_names
            ):
                continue

            server_config_data["model_name"] = (
                model_name
                if "model_name" not in server_config_data
                else server_config_data["model_name"]
            )
            server_config_data["concurrency"] = -1
            server_config_data["gpus_per_node"] = gpus_per_node

            # Per-config env vars: server_env_var lives on each server_config entry,
            # client_env_var lives on each client_config entry.
            server_env_var = server_config_data.get("server_env_var", "")
            checkpoint_io_experiment = assign_checkpoint_io_experiment(
                [server_config_data], telemetry_eligible=self.upload_to_db
            )
            server_config = ServerConfig(
                server_config_data, server_env_var, checkpoint_io_experiment
            )
            server_id = len(server_configs)
            server_configs.append(server_config)

            if "breakdown_configs" in server_config_data:
                if "client_configs" in server_config_data:
                    raise ValueError(
                        f"Server config {server_config.name} has both client_configs and "
                        "breakdown_configs; an E2E breakdown starts no server for clients"
                    )
                server_breakdown_configs[server_id] = [
                    BreakdownCaseConfig(case_data)
                    for case_data in server_config_data["breakdown_configs"]
                ]
                server_client_configs[server_id] = []
                continue

            client_configs = []
            for client_config_data in server_config_data["client_configs"]:
                client_env_var = client_config_data.get("client_env_var", "")
                client_config = ClientConfig(
                    client_config_data,
                    server_config_data["model_name"],
                    env_vars=client_env_var,
                    spec_decoding=bool(server_config.spec_decoding_type),
                )
                client_configs.append(client_config)

            server_client_configs[server_id] = client_configs

        self.server_configs = server_configs
        self.server_client_configs = server_client_configs
        self.server_breakdown_configs = server_breakdown_configs

    def _parse_disagg_config_file(self, config_file_path: str, config_file: str):
        """Parse YAML config file for disaggregated server.

        This method handles every DISAGG_CONFIG_MODES member: e2e, gen_only,
        ctx_only and gen_only_no_context.
        For ctx_only: output is on par with _parse_aggr_config_file (single ServerConfig),
                     OSL is set to 1, and cache_transceiver_config is ignored.
        For gen_only_no_context: both server counts come from
                     gen_only_no_context_server_counts() rather than the YAML.
        """
        disagg_serving_type = os.environ.get("DISAGG_SERVING_TYPE", "BENCHMARK")

        # Get config file base name (without extension)
        config_file_base_name = os.path.splitext(config_file)[0]

        with open(config_file_path, "r") as f:
            config = yaml.safe_load(f)

        metadata = config.get("metadata", {})
        hardware = config.get("hardware", {})
        benchmark = config.get("benchmark", {})
        environment = config.get("environment", {})
        slurm_config = config.get("slurm", {})
        worker_config = config.get("worker_config", {})

        timeout = slurm_config.get("timeout", DEFAULT_TIMEOUT)
        numa_bind = slurm_config.get("numa_bind", False)
        gpus_per_node = hardware.get("gpus_per_node", 0)
        model_name = metadata.get("model_name", "")
        assert model_name, "model_name is required in metadata section"

        gen_server_config = None
        # Use self.benchmark_mode instead of reading from config file
        benchmark_mode = self.benchmark_mode
        # The mode segments of the test id, reused verbatim as the config name so
        # s_test_case_name reverses back into a runnable pytest id.
        test_label = format_test_label(benchmark_mode, self.time_breakdown)
        # Check if it's gen_only_no_context from the test id or the config
        if is_gen_only_no_context(benchmark_mode, config):
            (
                hardware["num_ctx_servers"],
                hardware["num_gen_servers"],
            ) = gen_only_no_context_server_counts()

        worker_env_var = environment.get("worker_env_var", "")
        # Optional per-role env vars appended to the shared worker_env_var so
        # ctx and gen workers can diverge (e.g. PYTORCH_CUDA_ALLOC_CONF on ctx
        # only). Absent keys leave the shared value untouched.
        ctx_worker_env_var_extra = environment.get("ctx_worker_env_var", "") or ""
        gen_worker_env_var_extra = environment.get("gen_worker_env_var", "") or ""
        ctx_worker_env_var = " ".join(
            part for part in (worker_env_var, ctx_worker_env_var_extra) if part
        )
        gen_worker_env_var = " ".join(
            part for part in (worker_env_var, gen_worker_env_var_extra) if part
        )
        server_env_var = environment.get("server_env_var", "")
        client_env_var = environment.get("client_env_var", "")
        internal_request_auth_key = self._resolve_internal_request_auth_key(config)
        # Optional disagg-server-level keys, same names as bench-trtllm-disagg's
        # sweep config so a recipe can be carried over unchanged.
        router_config = config.get("router_config", None)
        ctx_router_config = config.get("ctx_router_config", None)
        gen_router_config = config.get("gen_router_config", None)
        server_config_extra = config.get("server_config_extra", None)

        # Parse concurrency_list - can be string or list
        concurrency_str = benchmark.get("concurrency_list", "1")
        if isinstance(concurrency_str, str):
            concurrency_values = [int(x) for x in concurrency_str.split()]
        elif isinstance(concurrency_str, list):
            concurrency_values = [int(x) for x in concurrency_str]
        else:
            concurrency_values = [int(concurrency_str)]

        # Gen only mode only runs the first concurrency
        if benchmark_mode in GEN_ONLY_MODES:
            concurrency_values = [concurrency_values[0]]

        # Handle ctx_only mode specially - output should be on par with _parse_aggr_config_file
        if benchmark_mode == "ctx_only":
            # Get ctx worker config and modify it
            ctx_config = dict(worker_config.get("ctx", {}))
            # Ignore cache_transceiver_config for ctx_only
            ctx_config.pop("cache_transceiver_config", None)
            dwdp_size = dwdp_ctx_size(worker_config)
            if dwdp_size:
                # A DWDP ctx side is num_ctx_servers one-GPU servers sharing
                # experts. Aggregated, the same group is one server with
                # attention DP over all of them: every rank stays a complete
                # replica with one expert slice, which DWDP requires. The MoE
                # parallel sizes stay as configured; DWDP overrides them to 1 in
                # Mapping. The launch script sizes the job by
                # ctx_only_world_size().
                ctx_config.update(
                    tensor_parallel_size=hardware.get("num_ctx_servers", dwdp_size),
                    enable_attention_dp=True,
                )

            # Create server config for ctx_only (single ServerConfig, not tuple)
            ctx_server_config_data = {
                "concurrency": -1,  # Same as aggr
                "name": f"{test_label}-{config_file_base_name}",
                "model_name": model_name,
                "gpus_per_node": gpus_per_node,
                "disagg_run_type": "aggr",  # Run as aggr
                **ctx_config,
                # ctx_only is parsed here but *executed* on the aggregated path,
                # so this lone server is the only process that can emit the
                # per-request timing events. Applied last so the modifier wins
                # over anything the yaml's ctx block happens to set: without it
                # the case would run green and upload 44 zeros.
                **self._time_breakdown_worker_overrides(),
            }
            checkpoint_io_experiment = assign_checkpoint_io_experiment(
                [ctx_server_config_data], telemetry_eligible=self.upload_to_db
            )

            # ctx_only runs the ctx worker in aggregated mode; use the merged
            # ctx-side env var so the aggregated run still gets any ctx-only
            # extras from the disagg yaml.
            ctx_server_config = ServerConfig(
                ctx_server_config_data, ctx_worker_env_var, checkpoint_io_experiment
            )
            self.server_configs = [ctx_server_config]
        else:
            # For e2e and gen_only modes - create ctx and gen server configs
            ctx_server_config_data = {
                "internal_request_auth_key": internal_request_auth_key,
                "concurrency": concurrency_values[0],
                "name": f"{test_label}-{config_file_base_name}",
                "model_name": model_name,
                "gpus_per_node": gpus_per_node,
                "disagg_run_type": "ctx",
                **worker_config.get("ctx", {}),
                **self._time_breakdown_worker_overrides(),
            }

            gen_server_config_data = {
                "internal_request_auth_key": internal_request_auth_key,
                "concurrency": concurrency_values[0],
                "name": f"{test_label}-{config_file_base_name}",
                "model_name": model_name,
                "gpus_per_node": gpus_per_node,
                "disagg_run_type": "gen",
                **worker_config.get("gen", {}),
                **self._time_breakdown_worker_overrides(),
            }

            checkpoint_io_experiment = assign_checkpoint_io_experiment(
                [ctx_server_config_data, gen_server_config_data],
                telemetry_eligible=self.upload_to_db,
            )

            ctx_server_config = ServerConfig(
                ctx_server_config_data, ctx_worker_env_var, checkpoint_io_experiment
            )
            gen_server_config = ServerConfig(
                gen_server_config_data, gen_worker_env_var, checkpoint_io_experiment
            )

            disagg_config = DisaggConfig(
                name=f"{test_label}-{config_file_base_name}",
                disagg_serving_type=disagg_serving_type,
                hostname=get_node_address(),
                numa_bind=numa_bind,
                timeout=timeout,
                benchmark_mode=benchmark_mode,
                model_name=model_name,
                hardware=hardware,
                server_env_var=server_env_var,
                internal_request_auth_key=internal_request_auth_key,
                router_config=router_config,
                ctx_router_config=ctx_router_config,
                gen_router_config=gen_router_config,
                server_config_extra=server_config_extra,
                checkpoint_io_experiment=checkpoint_io_experiment,
                dwdp_size=dwdp_ctx_size(worker_config),
            )

            # server_configs is a list with one element (tuple of ctx, gen, disagg config)
            self.server_configs = [(ctx_server_config, gen_server_config, disagg_config)]

        # Create client configs for each concurrency value
        # For ctx_only: OSL is set to 1 and dataset_file is empty, except for
        # the agentx client, whose dataset is the trace being replayed: it keeps
        # the trace and caps every turn's output to the one token osl == 1 asks for.
        benchmark_client = benchmark.get("benchmark_client", "")
        osl = 1 if benchmark_mode == "ctx_only" else benchmark.get("output_length", 1024)
        dataset_file = (
            ""
            if benchmark_mode == "ctx_only" and benchmark_client != AGENTX_BENCHMARK_CLIENT
            else benchmark.get("dataset_file", "")
        )
        use_nv_sa_benchmark = benchmark.get("use_nv_sa_benchmark", False)
        if benchmark_client not in ("", AGENTX_BENCHMARK_CLIENT):
            # There is no schema validation on these yamls, so an unrecognised
            # value would otherwise fall through to the default client and
            # quietly measure the wrong workload.
            raise ValueError(
                f"Unknown benchmark_client {benchmark_client!r}; "
                f"expected '' or {AGENTX_BENCHMARK_CLIENT!r}."
            )

        # Only benchmark_serving accepts --save-request-time-breakdown. The
        # external bench_serving client and the AgentX trace-replay client are
        # both different programs with no equivalent flag, so neither can produce
        # the lifecycle spans. Fail here naming the reason rather than at upload
        # time with a row of zeros, which reads as "this case has no breakdown".
        save_request_time_breakdown = self.time_breakdown_dir()
        if save_request_time_breakdown:
            unsupported = "use_nv_sa_benchmark: true" if use_nv_sa_benchmark else ""
            if benchmark_client:
                unsupported = f"benchmark_client: {benchmark_client}"
            if unsupported:
                raise ValueError(
                    f"The {TIME_BREAKDOWN_MODIFIER} modifier is incompatible with "
                    f"benchmark.{unsupported}; "
                    "only tensorrt_llm.serve.scripts.benchmark_serving can emit the "
                    "per-request time breakdown"
                )
            # One client only. Every client in a lane hits the same servers, which
            # append every client's requests to one set of perf_metrics JSONLs, and
            # the aggregation runs once after the whole lane. Two clients would
            # therefore both receive the same whole-lane breakdown, so neither row
            # would describe its own concurrency -- and the numbers look perfectly
            # healthy, so nothing downstream could notice. The device-step-time
            # family avoids this with per-client byte windows into the gen log; the
            # JSONLs have no equivalent bound yet, so refuse the case instead.
            if len(concurrency_values) > 1:
                raise ValueError(
                    f"The {TIME_BREAKDOWN_MODIFIER} modifier supports exactly one client, "
                    f"but benchmark.concurrency_list has {len(concurrency_values)} values "
                    f"({concurrency_values}); every client would be uploaded the same "
                    "whole-lane breakdown. Split them into one case per concurrency."
                )

        if benchmark_mode == "ctx_only":
            spec_decoding = bool(ctx_server_config.spec_decoding_type)
        else:
            spec_decoding = bool(ctx_server_config.spec_decoding_type) or bool(
                gen_server_config.spec_decoding_type
            )

        # Accuracy lives at the top of disagg yamls; only_run_accuracy lives inside
        # benchmark: (since `benchmark` is what becomes the disagg ClientConfig).
        accuracy_data = config.get("accuracy") or None
        only_run_accuracy = bool(benchmark.get("only_run_accuracy", False))

        if benchmark_mode == "ctx_only" and benchmark_client == AGENTX_BENCHMARK_CLIENT:
            client_env_var = agentx_ctx_only_client_env(client_env_var)

        client_configs = []
        for concurrency in concurrency_values:
            client_config_data = {
                "concurrency": concurrency,
                "iterations": 1
                if benchmark_mode in GEN_ONLY_MODES
                else benchmark.get("multi_round", 1),
                "isl": benchmark.get("input_length", 1024),
                "osl": osl,
                "random_range_ratio": benchmark.get("benchmark_ratio", 0.0),
                "backend": "openai",
                "use_chat_template": False,
                "streaming": benchmark.get("streaming", True),
                "dataset_file": dataset_file,
                "use_nv_sa_benchmark": use_nv_sa_benchmark,
                "benchmark_client": benchmark_client,
                "accuracy_config": accuracy_data,
                "only_run_accuracy": only_run_accuracy,
                "save_request_time_breakdown": save_request_time_breakdown,
            }
            client_config = ClientConfig(
                client_config_data,
                model_name,
                env_vars=client_env_var,
                spec_decoding=spec_decoding,
                warmup=wants_warmup(benchmark_mode),
            )
            client_configs.append(client_config)

        self.server_client_configs = {0: client_configs}

    def time_breakdown_dir(self) -> str:
        """Directory the per-request perf-metrics JSONLs are written to.

        Empty unless the time_breakdown modifier is present, which is what
        switches the whole feature off elsewhere. A subdirectory of
        test_output_dir rather
        than test_output_dir itself so the ~8 JSONLs (one per HTTP-serving
        worker plus the disagg server's combined file) do not clutter the
        artifact listing. Computed the same way test_output_dir is, because
        every srun role parses the config independently and they must agree.
        """
        if not self.time_breakdown:
            return ""
        return os.path.join(self._output_dir, self._test_param_labels, "perf_metrics")

    def _time_breakdown_worker_overrides(self) -> dict:
        """worker_config keys the time_breakdown modifier forces on each server.

        Applied to the ctx and gen workers of a disaggregated case and to the lone
        aggregated server of a ctx_only case -- in every mode, to whichever
        processes actually serve requests, since those are the only ones that can
        observe a request's timestamps.

        Applied after the yaml's worker_config splat, so these win over the
        shared config -- which is the point: the yaml is shared with the e2e,
        gen_only and ctx_only ids and must not be edited for this mode's sake.

        - return_perf_metrics is what makes a worker attach its Server-Timing
          headers at all (PerfMetricsMiddleware is installed with
          expose_headers=return_perf_metrics), and those headers are the only
          way worker-side timestamps reach the disagg server's combined JSONL,
          which is the one file the benchmark client reads. In ctx_only there is
          no disagg server, so this flag is what makes the single server record
          its own requests at all.
        - perf_metrics_output_dir makes each worker also keep its own record.
          On the disagg path the client ignores these (_perf_metrics_files
          prefers the "disagg" file) but they carry per-step and per-chunk detail
          the header transport cannot express; in ctx_only they are the only
          record, and _perf_metrics_files falls back to the "server" kind.
        - num_postprocess_workers=0 preserves that detail: PostprocWorker.Output
          forwards request_perf_metrics but not time_breakdown_metrics, so a
          non-zero value silently flattens the per-step bars. This measurably
          changes throughput, which is why the mode has its own baseline series.
        """
        perf_metrics_dir = self.time_breakdown_dir()
        if not perf_metrics_dir:
            return {}
        return {
            "return_perf_metrics": True,
            "perf_metrics_output_dir": perf_metrics_dir,
            "num_postprocess_workers": 0,
        }

    def _resolve_internal_request_auth_key(self, config: dict) -> str:
        explicit_key = config.get("internal_request_auth_key")
        if explicit_key:
            return explicit_key

        test_output_dir = os.path.join(self._output_dir, self._test_param_labels)
        os.makedirs(test_output_dir, exist_ok=True)
        key_path = os.path.join(test_output_dir, "internal_request_auth_key.txt")
        lock_path = f"{key_path}.lock"

        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                if os.path.exists(key_path):
                    with open(key_path, "r") as key_file:
                        internal_request_auth_key = key_file.read().strip()
                    if internal_request_auth_key:
                        return internal_request_auth_key

                internal_request_auth_key = secrets.token_hex(32)
                with open(key_path, "w") as key_file:
                    key_file.write(f"{internal_request_auth_key}\n")
                return internal_request_auth_key
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)

    def get_commands(self):
        """Get commands based on runtime and benchmark_mode."""
        self.test_output_dir = os.path.join(self._output_dir, self._test_param_labels)
        os.makedirs(self.test_output_dir, exist_ok=True)

        if self.runtime == GEN_ONLY_NO_CONTEXT_RUNTIME:
            return self._get_gen_only_no_context_commands(self._output_dir, self.test_output_dir)
        # ctx_only runs in aggregated mode (uses _get_aggr_commands)
        if self.runtime == "aggr_server":
            return self._get_aggr_commands(self._output_dir, self.test_output_dir)
        else:
            return self._get_disagg_commands(self._output_dir, self.test_output_dir)

    def _get_aggr_commands(self, output_dir: str, test_output_dir: str):
        """Get commands for aggregated server."""
        server_cmds = []
        client_cmds = {}
        breakdown_cmds = {}

        for server_idx, client_configs in self.server_client_configs.items():
            server_config = self.server_configs[server_idx]
            server_cmd = server_config.to_cmd(test_output_dir)

            # Generate extra-llm-api-config.yml
            config_content = server_config.generate_extra_llm_api_config(
                self.page_cache_release_default
            )
            config_filename = f"extra-llm-api-config.aggr.{server_config.name}.yml"
            config_path = os.path.join(test_output_dir, config_filename)
            with open(config_path, "w") as f:
                f.write(config_content)

            breakdown_configs = self.server_breakdown_configs.get(server_idx)
            if breakdown_configs is not None:
                with open(server_config.breakdown_cases_path(test_output_dir), "w") as f:
                    yaml.safe_dump([case.data for case in breakdown_configs], f, sort_keys=False)
                breakdown_cmds[server_idx] = server_config.to_breakdown_cmd(test_output_dir)

            server_cmds.append(server_cmd)
            client_cmds[server_idx] = []

            for client_config in client_configs:
                client_cmd = client_config.to_cmd()
                client_cmds[server_idx].append(client_cmd)

        # AggrTestCmds needs the model name (for lm_eval --model_args). All
        # server_configs in an agg yaml share the same model_name.
        first_server = self.server_configs[0] if self.server_configs else None
        agg_model_name = first_server.model_name if first_server else ""

        return AggrTestCmds(
            server_cmds=server_cmds,
            client_cmds=client_cmds,
            timeout=DEFAULT_TIMEOUT,
            output_dir=output_dir,
            test_output_dir=test_output_dir,
            client_configs=self.server_client_configs,
            model_name=agg_model_name,
            server_configs=list(self.server_configs),
            # Empty unless the time_breakdown modifier is on, which is what makes
            # run_cmd skip the aggregation entirely. benchmark_mode is None for a
            # plain aggr case; "" then fails the MODE_GROUPS membership check with
            # a diagnostic instead of reducing against an arbitrary mode.
            perf_metrics_output_dir=self.time_breakdown_dir(),
            benchmark_mode=self.benchmark_mode or "",
            breakdown_cmds=breakdown_cmds,
        )

    def _get_disagg_commands(self, output_dir: str, test_output_dir: str):
        """Get commands for disaggregated server."""
        server_cmds = []
        client_cmds = {}
        local_launch = "DISAGG_SERVING_TYPE" not in os.environ and bool(
            self.server_configs[0][2].hardware.get("single_node", False)
        )

        for server_idx, (ctx_config, gen_config, disagg_config) in enumerate(self.server_configs):
            numa_bind = disagg_config.numa_bind
            timeout = disagg_config.timeout
            disagg_serving_type = disagg_config.disagg_serving_type

            # Use the job's value if exported; else "1" on short-lock GB300 nodes
            # (both servers release during startup so lock-expiry compaction stays
            # out of the measurement, at the cost of a re-read by the slower loader);
            # else "0" so co-located servers do not drop each other's shared pages.
            disagg_page_cache_default = (
                (self.page_cache_release_default or "0")
                if local_launch
                else self.page_cache_release_default
            )

            # Generate ctx server command
            ctx_cmd = ctx_config.to_cmd(test_output_dir, numa_bind, "CTX")
            if disagg_serving_type == "CTX_0" or local_launch:
                config_content = ctx_config.generate_extra_llm_api_config(disagg_page_cache_default)
                config_path = os.path.join(
                    test_output_dir, f"extra-llm-api-config.ctx.{ctx_config.name}.yml"
                )
                with open(config_path, "w") as f:
                    f.write(config_content)

            # Generate gen server command
            gen_cmd = gen_config.to_cmd(test_output_dir, numa_bind, "GEN")
            if disagg_serving_type == "GEN_0" or local_launch:
                config_content = gen_config.generate_extra_llm_api_config(disagg_page_cache_default)
                config_path = os.path.join(
                    test_output_dir, f"extra-llm-api-config.gen.{gen_config.name}.yml"
                )
                with open(config_path, "w") as f:
                    f.write(config_content)

            # Generate disagg server command
            disagg_cmd = [
                "trtllm-serve",
                "disaggregated",
                "-c",
                f"{test_output_dir}/server_config.{server_idx}.yaml",
                "-t",
                str(timeout),
                "-r",
                str(timeout),
            ]

            server_cmds.append((ctx_cmd, gen_cmd, disagg_cmd))

            # Add client commands
            client_cmds[server_idx] = []
            for client_config in self.server_client_configs[server_idx]:
                client_cmd = client_config.to_cmd()
                client_cmds[server_idx].append(client_cmd)

        disagg_config = self.server_configs[0][2]
        return DisaggTestCmds(
            server_cmds=server_cmds,
            client_cmds=client_cmds,
            timeout=disagg_config.timeout,
            hostname=disagg_config.hostname,
            disagg_serving_type=disagg_config.disagg_serving_type,
            num_ctx_servers=disagg_config.num_ctx_servers,
            num_gen_servers=disagg_config.num_gen_servers,
            output_dir=output_dir,
            test_output_dir=test_output_dir,
            model_name=disagg_config.model_name,
            internal_request_auth_key=disagg_config.internal_request_auth_key,
            router_config=disagg_config.router_config,
            ctx_router_config=disagg_config.ctx_router_config,
            gen_router_config=disagg_config.gen_router_config,
            server_config_extra=disagg_config.server_config_extra,
            client_configs=self.server_client_configs,
            server_configs=list(self.server_configs),
            perf_metrics_output_dir=self.time_breakdown_dir(),
            dwdp_size=disagg_config.dwdp_size,
            local_launch=local_launch,
        )

    def _get_gen_only_no_context_commands(self, output_dir: str, test_output_dir: str):
        """Get commands for gen_only_no_context: one gen worker plus a proxy."""
        server_cmds = []
        client_cmds = {}

        for server_idx, (_ctx_config, gen_config, disagg_config) in enumerate(self.server_configs):
            numa_bind = disagg_config.numa_bind
            timeout = disagg_config.timeout

            if disagg_config.num_gen_servers != gen_only_no_context_server_counts()[1]:
                raise ValueError(
                    f"{GEN_ONLY_NO_CONTEXT_MODE} launches exactly "
                    f"{gen_only_no_context_server_counts()[1]} gen server, got "
                    f"{disagg_config.num_gen_servers}: the config tuple was built "
                    f"without _parse_disagg_config_file's override."
                )

            gen_cmd = gen_config.to_cmd(test_output_dir, numa_bind, "GEN")
            config_content = gen_config.generate_extra_llm_api_config(
                self.page_cache_release_default
            )
            config_path = os.path.join(
                test_output_dir, f"extra-llm-api-config.gen.{gen_config.name}.yml"
            )
            with open(config_path, "w") as f:
                f.write(config_content)

            disagg_cmd = [
                "trtllm-serve",
                "disaggregated",
                "-c",
                f"{test_output_dir}/server_config.{server_idx}.yaml",
                "-t",
                str(timeout),
                "-r",
                str(timeout),
            ]

            server_cmds.append((gen_cmd, disagg_cmd))

            client_cmds[server_idx] = []
            for client_config in self.server_client_configs[server_idx]:
                client_cmds[server_idx].append(client_config.to_cmd())

        disagg_config = self.server_configs[0][2]
        return AggrGenOnlyNoContextCmds(
            server_cmds=server_cmds,
            client_cmds=client_cmds,
            timeout=disagg_config.timeout,
            num_gen_servers=disagg_config.num_gen_servers,
            output_dir=output_dir,
            test_output_dir=test_output_dir,
            model_name=disagg_config.model_name,
            internal_request_auth_key=disagg_config.internal_request_auth_key,
            router_config=disagg_config.router_config,
            gen_router_config=disagg_config.gen_router_config,
            server_config_extra=disagg_config.server_config_extra,
            client_configs=self.server_client_configs,
            server_configs=list(self.server_configs),
            perf_metrics_output_dir=self.time_breakdown_dir(),
        )

    def _check_benchmark_errors(self, output: str) -> None:
        """Check whether the benchmark output contains error messages."""
        if not output:
            return

        # Check for non-zero failed requests (default benchmark)
        failed_requests_match = re.search(r"Failed requests:\s+(\d+)", output)
        if failed_requests_match:
            failed_count = int(failed_requests_match.group(1))
            if failed_count > 0:
                error_msg = f"Benchmark output contains {failed_count} failed requests."
                raise RuntimeError(error_msg)

        # Check for explicit failure markers (default benchmark)
        if "!FAILED REQUESTS!" in output or "!CHECK LOG FOR ERRORS!" in output:
            error_msg = "Benchmark output contains failure markers."
            raise RuntimeError(error_msg)

        # SA benchmark (bench_serving) only prints "Successful requests:"
        # without "Failed requests:". Detect failures by comparing successful
        # count against num_prompts from the Namespace output.
        if not failed_requests_match:
            successful_match = re.search(r"Successful requests:\s+(\d+)", output)
            num_prompts_match = re.search(r"num_prompts=(\d+)", output)
            if successful_match and num_prompts_match:
                successful_count = int(successful_match.group(1))
                num_prompts = int(num_prompts_match.group(1))
                failed_count = num_prompts - successful_count
                if failed_count > 0:
                    error_msg = (
                        f"SA benchmark: {failed_count} of {num_prompts} requests failed "
                        f"({successful_count} successful)."
                    )
                    raise RuntimeError(error_msg)

    def run_ex(self, commands) -> Dict[int, List[str]]:
        """Run commands and collect outputs."""
        outputs = {}
        for server_idx in range(len(commands.server_cmds)):
            try:
                if getattr(commands, "local_launch", False):
                    server_outputs = commands.run_local(server_idx)
                else:
                    server_outputs = commands.run_cmd(server_idx)
                for output in server_outputs:
                    self._check_benchmark_errors(output)
                outputs[server_idx] = server_outputs

            except Exception as e:
                outputs[server_idx] = []
                # Aggregated mode does not set DISAGG_SERVING_TYPE, so the
                # default "BENCHMARK" applies and report_error is always called.
                # Disagg mode sets DISAGG_SERVING_TYPE per srun; only the
                # BENCHMARK srun reports errors gathered from sibling logs.
                if os.environ.get("DISAGG_SERVING_TYPE", "BENCHMARK") == "BENCHMARK":
                    report_error(
                        error_msg=e,
                        log_files=commands.get_server_logs(server_idx),
                    )
                raise

        return outputs

    def run_cold_warmups(self) -> None:
        """Start each server of the case cold, save its warmup time and stop it.

        No client runs. Outputs go under ``<output_dir>/warmup`` so that they never
        mix with a test_e2e run of the same id.
        """
        self._output_dir = os.path.join(self._output_dir, "warmup")
        commands = self.get_commands()
        device_count = get_device_count()
        launches = []
        for server_idx, server_cmd in enumerate(commands.server_cmds):
            # It runs the E2E breakdown, which starts no server.
            if server_idx in self.server_breakdown_configs:
                continue
            if self.runtime == GEN_ONLY_NO_CONTEXT_RUNTIME:
                server_config = self.server_configs[server_idx][1]
                server_cmd = server_cmd[0]
                server_env = {**server_config.to_env(), GEN_ONLY_NO_CONTEXT_ENV: "1"}
                server_name = "GEN_0"
            else:
                server_config = self.server_configs[server_idx]
                server_env = server_config.to_env()
                server_name = AGGREGATE_SERVER_NAME
            if is_multi_node_case(self.runtime, server_config):
                raise ValueError(
                    f"test_warmup runs single-node servers only; {server_config.name} uses "
                    f"{server_config.gpus} GPUs at {server_config.gpus_per_node} per node."
                )
            if server_config.gpus > device_count:
                pytest.skip(
                    f"{server_config.name} needs {server_config.gpus} GPUs; this node has "
                    f"{device_count}."
                )
            model_dirs = [server_config.model_path]
            if server_config.speculative_model:
                model_dirs.append(os.path.join(llm_models_root(), server_config.speculative_model))
            launches.append(
                (
                    server_cmd,
                    server_env,
                    model_dirs,
                    getattr(server_config, "num_serve_frontends", 1) or 1,
                    server_name,
                    server_idx,
                )
            )
        if not launches:
            pytest.skip(
                "Every server config of the case runs the E2E breakdown, which starts no server"
            )
        for server_cmd, server_env, model_dirs, num_frontends, server_name, server_idx in launches:
            run_cold_warmup(
                server_cmd,
                server_env,
                model_dirs,
                num_frontends,
                self.test_output_dir,
                server_name,
                server_idx,
            )

    def upload_warmup_results_to_database(self) -> None:
        """Upload one row per server with its cold-start warmup time.

        A row is named ``<server>-warmup`` and carries ``b_warmup_only``, so that it
        never shares a series with the server's test_e2e rows, and it has no metric
        that can fail the test.
        """
        new_data_dict = {}
        for server_idx, server_config in enumerate(self.server_configs):
            # It runs the E2E breakdown, which starts no server (run_cold_warmups).
            if server_idx in self.server_breakdown_configs:
                continue
            if self.runtime == GEN_ONLY_NO_CONTEXT_RUNTIME:
                _, gen_config, disagg_config = server_config
                warmup_times = warmup_time_fields(self.test_output_dir, server_idx, ["GEN_0"])
                new_data = {
                    "s_gpu_type": self.gpu_type,
                    "s_runtime": self.runtime,
                    "s_benchmark_mode": disagg_config.benchmark_mode,
                    "s_server_env_var": disagg_config.server_env_var,
                    "l_num_ctx_servers": 0,
                    "l_num_gen_servers": 1,
                    **{
                        f"{key[:2]}gen_{key[2:]}": value
                        for key, value in gen_config.to_db_data().items()
                    },
                    "s_test_case_name": f"{disagg_config.name}-warmup",
                }
            else:
                warmup_times = warmup_time_fields(
                    self.test_output_dir, server_idx, [AGGREGATE_SERVER_NAME]
                )
                new_data = {
                    "s_gpu_type": self.gpu_type,
                    "s_runtime": "aggr_server",
                    **server_config.to_db_data(),
                    "s_test_case_name": f"{server_config.name}-warmup",
                }
            if warmup_times:
                new_data_dict[server_idx] = {**new_data, **warmup_times, "b_warmup_only": True}

        process_and_upload_test_results(
            new_data_dict=new_data_dict,
            match_keys=get_test_case_match_keys(),
            maximize_metrics=MAXIMIZE_METRICS,
            minimize_metrics=MINIMIZE_METRICS,
            regression_metrics=[],
            extra_fields={
                "s_stage_name": os.environ.get("stageName", ""),
                "s_test_list": self._test_param_labels,
            },
            upload_to_db=self.upload_to_db,
            fail_on_regression=False,
        )

    def get_perf_result(self, outputs: Dict[int, List[str]]):
        """Parse performance results from outputs."""

        def parse_metrics_from_output(output: str) -> dict[str, float | None]:
            """Parse all metrics from a single output string."""
            metrics = {}
            all_queries = {
                **PERF_METRIC_LOG_QUERIES,
                **SPEC_DECODING_PERF_METRIC_LOG_QUERIES,
                **DEVICE_STEP_TIME_LOG_QUERIES,
            }
            for line in output.split("\n"):
                # Handled outside the first-match-wins loop below on purpose:
                # one regex covers every metric x statistic, so it cannot
                # shadow (or be shadowed by) a fixed pattern, and a span this
                # module does not know about is still captured.
                tb_match = TIME_BREAKDOWN_METRIC_LOG_QUERY.search(line)
                if tb_match:
                    span, stat, value = tb_match.groups()
                    # append_time_breakdown_metrics is the sole producer of these
                    # lines, so every uploaded field comes from one computation and
                    # the spans tile TTFT exactly on the dashboard. Nothing else may
                    # print them: a second producer would satisfy the
                    # "parsed no 'Time Breakdown ...' lines" check in
                    # check_test_failure and hide an aggregation failure behind a
                    # partial, differently-computed set of spans.
                    metrics[time_breakdown_metric_name(span, stat)] = float(value)
                    continue
                for metric_type, regex in all_queries.items():
                    if metric_type in metrics:
                        continue
                    match = regex.search(line)
                    if match:
                        # Preserve explicit N/A as a present key so validation
                        # can distinguish it from missing or malformed output.
                        value = match.group(1)
                        metrics[metric_type] = None if value == "N/A" else float(value)
                        break
            return metrics

        self._perf_results = {}
        for server_idx, client_configs in self.server_client_configs.items():
            self._perf_results[server_idx] = []
            server_outputs = outputs.get(server_idx, [])
            breakdown_configs = self.server_breakdown_configs.get(server_idx)
            if breakdown_configs is not None:
                # One output for all cases; one result per case, in case order.
                if server_outputs:
                    metrics = parse_e2e_breakdown_metrics("\n".join(server_outputs))
                    self._perf_results[server_idx] = [
                        metrics.get(case.name, {}) for case in breakdown_configs
                    ]
                continue
            for client_idx, output in enumerate(server_outputs):
                # only_run_accuracy clients have no benchmark output to parse;
                # use None sentinel so check/upload paths can skip them.
                if (
                    client_idx < len(client_configs)
                    and client_configs[client_idx].only_run_accuracy
                ):
                    self._perf_results[server_idx].append(None)
                    continue
                metrics = parse_metrics_from_output(output)
                # SA benchmark (bench_serving) doesn't report user_throughput.
                # Use None as sentinel to distinguish "not available" from actual zero.
                if (
                    metrics
                    and "user_throughput" not in metrics
                    and client_idx < len(client_configs)
                    and client_configs[client_idx].use_nv_sa_benchmark
                ):
                    metrics["user_throughput"] = None
                self._perf_results[server_idx].append(metrics)

    def check_test_failure(self):
        """Check if any server failed based on perf results."""
        error_msg = ""
        for server_idx, client_configs in self.server_client_configs.items():
            server_perf_results = self._perf_results.get(server_idx, [])
            breakdown_configs = self.server_breakdown_configs.get(server_idx)
            if breakdown_configs is not None:
                if len(server_perf_results) != len(breakdown_configs):
                    error_msg += (
                        f"Server {server_idx}'s E2E breakdown reported {len(server_perf_results)} "
                        f"cases, not {len(breakdown_configs)}. "
                    )
                for case, metrics in zip(breakdown_configs, server_perf_results):
                    missing = [m for m in E2E_BREAKDOWN_REQUIRED_METRICS if m not in metrics]
                    if missing:
                        error_msg += (
                            f"Server {server_idx}'s E2E breakdown case {case.name} is missing "
                            f"{missing}. The parsed metrics is {metrics}. "
                        )
                continue
            if len(server_perf_results) != len(client_configs):
                error_msg += (
                    f"Server {server_idx}'s perf results number: {len(server_perf_results)} "
                    f"is not equal to client number: {len(client_configs)}. "
                )
            for client_idx, metrics in enumerate(server_perf_results):
                # only_run_accuracy clients produce no perf metrics by design.
                if (
                    client_idx < len(client_configs)
                    and client_configs[client_idx].only_run_accuracy
                ):
                    continue
                missing = [k for k in PERF_METRIC_LOG_QUERIES if k not in (metrics or {})]
                if missing:
                    error_msg += (
                        f"Some metrics in Server {server_idx} Client {client_idx} are missing: "
                        f"{missing}. The parsed metrics is {metrics}. "
                    )
                # Spec-decoding tests must report 'Mean Avg Decoded Tokens per Iter'
                # (parsed as 'al'). If the field is missing the test fails here so the
                # data is never uploaded to OpenSearch.
                # AgentX is exempt: 'al' comes from TRT-LLM's non-standard
                # avg_decoded_tokens_per_iter response field, which aiperf does
                # not propagate. It is not a real loss of signal, because every
                # agentx lane pins the accepted length with
                # TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS -- recorded on the
                # case as l_force_num_accepted_tokens -- so 'al' would
                # be a restatement of a configured constant rather than a
                # measurement. The exemption is conditioned on that forcing
                # actually being in effect rather than merely documented, so an
                # agentx lane that ever runs spec decoding without pinning the
                # accepted count still hard-fails here.
                agentx_al_exempt = False
                if (
                    client_idx < len(client_configs)
                    and client_configs[client_idx].benchmark_client == AGENTX_BENCHMARK_CLIENT
                ):
                    server_entry = self.server_configs[server_idx]
                    # disagg stores (ctx, gen, disagg); aggregated stores one config.
                    candidates = (
                        server_entry if isinstance(server_entry, tuple) else (server_entry,)
                    )
                    agentx_al_exempt = any(
                        getattr(c, "force_num_accepted_tokens", 0) for c in candidates
                    )
                if (
                    client_idx < len(client_configs)
                    and client_configs[client_idx].spec_decoding
                    and not agentx_al_exempt
                    and "al" not in metrics
                ):
                    error_msg += (
                        f"Speculative decoding test Server {server_idx} Client {client_idx} "
                        f"is missing 'Mean Avg Decoded Tokens per Iter' in benchmark output. "
                    )
                # gen_only tests must report mean_gen_worker_per_iter_device_step_time
                # (parsed from gen_server_*.log). It is a regression metric for gen_only,
                # so a missing value must hard-fail rather than silently upload. Checking
                # the mean alone is sufficient: all five statistics come from the same
                # _DeviceStepTimeStats, so the mean is absent only if all of them are.
                #
                # Deliberately GEN_ONLY_MODES and not every mode in
                # DEVICE_STEP_TIME_MODES. In the gen_only modes this family is
                # the only regression signal, so losing it makes the run
                # pointless. In e2e it is diagnostic and throughput still gates,
                # so an absent value costs five columns on one row; hard-failing
                # there would turn a diagnostic addition into a new red-build
                # mode for every e2e case on every cluster, gated on log-scrape
                # plumbing rather than on performance.
                if (
                    self.runtime in DISAGG_CONFIG_RUNTIMES
                    and self.server_configs[server_idx][2].benchmark_mode in GEN_ONLY_MODES
                    and (
                        not metrics
                        or metrics.get("mean_gen_worker_per_iter_device_step_time") is None
                    )
                ):
                    error_msg += (
                        f"gen_only test Server {server_idx} Client {client_idx} is "
                        f"missing 'prev_device_step_time' in gen_server_*.log under "
                        f"{self._output_dir}. "
                    )
                # The time_breakdown modifier exists only to publish the
                # lifecycle spans. If none were parsed the run measured nothing
                # the modifier is for, yet its ordinary metrics are all present --
                # so without this check it would upload as an unremarkable green
                # row and the dashboard would show a gap rather than a failure.
                # Individual spans stay ungated (a span can legitimately be
                # absent when its endpoints were never populated); total absence
                # cannot be.
                #
                # Keyed on the modifier alone, not on the runtime: e2e runs
                # disaggregated while ctx_only runs on the aggregated runtime, and
                # both collect. A runtime predicate here would have silently
                # exempted ctx_only -- the exact failure this check exists to
                # catch. Ids that cannot collect never reach here, because only
                # the two allowlists above mint a modified id.
                if self.time_breakdown and not any(k.startswith("tb_") for k in (metrics or {})):
                    error_msg += (
                        f"{TIME_BREAKDOWN_MODIFIER} test Server {server_idx} Client "
                        f"{client_idx} parsed no 'Time Breakdown ...' lines from the "
                        f"benchmark output. Check that the workers wrote "
                        f"perf_metrics-*.jsonl under {self.time_breakdown_dir()}. "
                    )
        if error_msg:
            raise RuntimeError(error_msg)

    def upload_test_results_to_database(self):
        """Upload test results and baseline to database."""

        def add_prefix(key: str, prefix_name: str) -> str:
            type_prefix = key[0:2]
            rest = key[2:]
            return f"{type_prefix}{prefix_name}_{rest}"

        def add_dict_prefix(config_dict: dict, prefix_name: str) -> dict:
            return {add_prefix(key, prefix_name): value for key, value in config_dict.items()}

        match_keys = get_test_case_match_keys()

        if self.runtime == "aggr_server":
            new_data_dict = {}
            cmd_idx = 0
            for server_idx, client_configs in self.server_client_configs.items():
                server_config = self.server_configs[server_idx]
                server_config_dict = server_config.to_db_data()
                server_perf_results = self._perf_results.get(server_idx, [])
                breakdown_configs = self.server_breakdown_configs.get(server_idx)
                if breakdown_configs is not None:
                    # The data files that the tool read, from the environment of run_breakdown.
                    tool_env = {**os.environ, **server_config.to_env()}
                    data_files = {
                        field: tool_env.get(name, "")
                        for field, name in E2E_BREAKDOWN_DATA_ENV.items()
                    }
                    # One row per case; skipped together if the breakdown failed.
                    if len(server_perf_results) == len(breakdown_configs):
                        for case_idx, (case, metrics) in enumerate(
                            zip(breakdown_configs, server_perf_results)
                        ):
                            new_data_dict[cmd_idx + case_idx] = {
                                "s_gpu_type": self.gpu_type,
                                "s_runtime": "multi_node_aggr_server"
                                if server_config.gpus != server_config.gpus_per_node
                                else "aggr_server",
                                **server_config_dict,
                                **case.to_db_data(),
                                **data_files,
                                "s_test_case_name": f"{server_config.name}-{case.name}",
                                **{f"d_eb_{name}": value for name, value in metrics.items()},
                            }
                    cmd_idx += len(breakdown_configs)
                    continue
                startup_bundle = read_startup_observations(self.test_output_dir, server_idx)
                warmup_times = (
                    warmup_time_fields(self.test_output_dir, server_idx, [AGGREGATE_SERVER_NAME])
                    if is_multi_node_case(self.runtime, server_config)
                    else {}
                )
                startup_primary_row_pending = True
                # Skip if server failed
                if len(server_perf_results) != len(client_configs):
                    cmd_idx += len(client_configs)
                    continue
                warmup_plan = warmup_pass_plan_for(
                    client_configs, self.benchmark_mode, self.time_breakdown
                )

                for client_idx, client_config in enumerate(client_configs):
                    client_config_dict = client_config.to_db_data()

                    # Skip if metrics missing
                    if server_perf_results[client_idx] is None:
                        print_info(
                            f"Skipped posting command {cmd_idx}'s test results since some metrics are missing."
                        )
                        cmd_idx += 1
                        continue

                    new_data = {
                        "s_gpu_type": self.gpu_type,
                        "s_runtime": "multi_node_aggr_server"
                        if server_config.gpus != server_config.gpus_per_node
                        else "aggr_server",
                    }
                    new_data.update(server_config_dict)
                    new_data.update(client_config_dict)
                    new_data["l_warmup_pass_requests"] = warmup_plan[client_idx]
                    # Add test_case_name for convenient filtering on OpenSearch
                    new_data["s_test_case_name"] = f"{server_config.name}-{client_config.name}"

                    add_perf_metric_value(
                        new_data,
                        server_perf_results[client_idx],
                        spec_decoding=client_config.spec_decoding,
                        # ctx_only rides this runtime (see parse_test_string), so
                        # the modifier reaches the aggregated branch too. Both
                        # arguments stay falsy for a plain aggr lane, which is why
                        # they were previously omitted.
                        benchmark_mode=self.benchmark_mode,
                        time_breakdown=self.time_breakdown,
                    )
                    add_checkpoint_io_experiment_values(
                        new_data,
                        server_config.checkpoint_io_experiment,
                        startup_bundle["startup_observation_id"],
                        startup_primary_row_pending,
                    )
                    add_startup_metric_values(
                        new_data,
                        startup_bundle["observations"],
                        server_config.checkpoint_io_experiment,
                        expected_server_count=1,
                    )
                    new_data.update(warmup_times)

                    new_data_dict[cmd_idx] = new_data
                    startup_primary_row_pending = False
                    cmd_idx += 1

        elif self.runtime in DISAGG_CONFIG_RUNTIMES:
            # Only BENCHMARK node uploads
            if (
                self.runtime == "multi_node_disagg_server"
                and self.server_configs[0][2].disagg_serving_type != "BENCHMARK"
            ):
                return

            new_data_dict = {}
            cmd_idx = 0

            for server_idx, (ctx_config, gen_config, disagg_config) in enumerate(
                self.server_configs
            ):
                client_configs = self.server_client_configs[server_idx]
                server_perf_results = self._perf_results.get(server_idx, [])
                startup_bundle = read_startup_observations(self.test_output_dir, server_idx)
                warmup_times = (
                    warmup_time_fields(
                        self.test_output_dir,
                        server_idx,
                        [f"CTX_{i}" for i in range(disagg_config.num_ctx_servers)]
                        + [f"GEN_{i}" for i in range(disagg_config.num_gen_servers)],
                    )
                    if is_multi_node_case(self.runtime, gen_config)
                    else {}
                )
                startup_primary_row_pending = True
                # Skip if server failed
                if len(server_perf_results) != len(client_configs):
                    cmd_idx += len(client_configs)
                    continue
                warmup_plan = warmup_pass_plan_for(
                    client_configs, disagg_config.benchmark_mode, self.time_breakdown
                )

                for client_idx, client_config in enumerate(client_configs):
                    # Skip if metrics missing
                    if server_perf_results[client_idx] is None:
                        print_info(
                            f"Skipped posting command {cmd_idx}'s test results since some metrics are missing."
                        )
                        cmd_idx += 1
                        continue

                    # Get server configs with prefixed keys
                    ctx_server_config_dict = add_dict_prefix(ctx_config.to_db_data(), "ctx")
                    gen_server_config_dict = add_dict_prefix(gen_config.to_db_data(), "gen")
                    client_config_dict = client_config.to_db_data()

                    num_ctx_servers = disagg_config.num_ctx_servers
                    num_gen_servers = disagg_config.num_gen_servers

                    new_data = {
                        "s_gpu_type": self.gpu_type,
                        "s_runtime": self.runtime,
                        # The composed label, not the bare mode, so a
                        # time_breakdown run stays distinguishable by this field
                        # alone. It is reported, never matched on.
                        "s_benchmark_mode": format_test_label(
                            disagg_config.benchmark_mode, self.time_breakdown
                        ),
                        "s_server_env_var": disagg_config.server_env_var,
                        "l_num_ctx_servers": num_ctx_servers,
                        "l_num_gen_servers": num_gen_servers,
                    }
                    if num_ctx_servers > 0:
                        new_data.update(ctx_server_config_dict)
                    if num_gen_servers > 0:
                        new_data.update(gen_server_config_dict)
                    new_data.update(client_config_dict)
                    new_data["l_warmup_pass_requests"] = warmup_plan[client_idx]
                    # Add test_case_name for convenient filtering on OpenSearch
                    new_data["s_test_case_name"] = f"{disagg_config.name}-{client_config.name}"

                    add_perf_metric_value(
                        new_data,
                        server_perf_results[client_idx],
                        spec_decoding=client_config.spec_decoding,
                        benchmark_mode=disagg_config.benchmark_mode,
                        time_breakdown=self.time_breakdown,
                    )
                    add_checkpoint_io_experiment_values(
                        new_data,
                        disagg_config.checkpoint_io_experiment,
                        startup_bundle["startup_observation_id"],
                        startup_primary_row_pending,
                    )
                    add_startup_metric_values(
                        new_data,
                        startup_bundle["observations"],
                        disagg_config.checkpoint_io_experiment,
                        role="ctx",
                        expected_server_count=num_ctx_servers,
                    )
                    add_startup_metric_values(
                        new_data,
                        startup_bundle["observations"],
                        disagg_config.checkpoint_io_experiment,
                        role="gen",
                        expected_server_count=num_gen_servers,
                    )
                    new_data.update(warmup_times)

                    new_data_dict[cmd_idx] = new_data
                    startup_primary_row_pending = False
                    cmd_idx += 1

        else:
            return

        stage_name = os.environ.get("stageName", "")
        extra_fields = {
            "s_stage_name": stage_name,
            "s_test_list": self._test_param_labels,
        }

        # Stages tagged "FUNCTIONAL-ONLY" run the full perf harness (numbers are
        # still uploaded to OpenSearch and dashboards) but do not fail CI on perf
        # regression -- same behavior as post-merge. Used for pre-merge disagg
        # coverage where the goal is functional-failure detection, not gating on
        # perf. Explicit False (not None) so the auto-detect in
        # process_and_upload_test_results does not flip it back on for pre-merge.
        fail_on_regression = False if "FUNCTIONAL-ONLY" in stage_name else None

        # gen_only tests are gated solely on per-iter prev_device_step_time, not
        # token throughput (token-based numbers are dominated by KV cache transfer
        # time in gen_only mode and are not a useful regression signal there).
        # For all other modes, d_al is added when any client runs spec decoding.
        if self.runtime in DISAGG_CONFIG_RUNTIMES and any(
            sc[2].benchmark_mode in GEN_ONLY_MODES for sc in self.server_configs
        ):
            # See GEN_ONLY_REGRESSION_METRICS for why the median is gated too.
            # It has no baseline history yet, and check_regression skips any
            # metric whose baseline is absent or non-positive, so it stays inert
            # until enough runs accrue -- it cannot fail a build before then.
            regression_metrics = list(GEN_ONLY_REGRESSION_METRICS)
            metric_history_floors_ms = GEN_ONLY_METRIC_HISTORY_FLOORS_MS
        else:
            # e2e lands here and keeps the throughput
            # metrics. They upload the same five device-step-time statistics, but
            # no gen_worker name is in REGRESSION_METRICS, so there they can only
            # ever earn a baseline and an s_regression_info diff line -- never set
            # b_is_regression. That is deliberate: in e2e throughput is a
            # meaningful signal and already gates, and device step time is there
            # to attribute a regression rather than to declare one.
            regression_metrics = list(REGRESSION_METRICS)
            metric_history_floors_ms = None
            has_spec_decoding = any(
                cc.spec_decoding
                for clients in self.server_client_configs.values()
                for cc in clients
            )
            if has_spec_decoding:
                regression_metrics.append("d_al")

        # The E2E breakdown metrics are named after the segments of the breakdown spec of the
        # model, so they are registered from the rows. All are times: smaller is better.
        breakdown_metrics = sorted(
            {
                name
                for data in new_data_dict.values()
                for name in data
                if name.startswith("d_eb_") and name not in E2E_BREAKDOWN_UNCOMPARED_METRICS
            }
        )
        regression_metrics += [
            m for m in E2E_BREAKDOWN_REGRESSION_METRICS if m in breakdown_metrics
        ]

        process_and_upload_test_results(
            new_data_dict=new_data_dict,
            match_keys=match_keys,
            maximize_metrics=MAXIMIZE_METRICS,
            minimize_metrics=MINIMIZE_METRICS + breakdown_metrics,
            regression_metrics=regression_metrics,
            extra_fields=extra_fields,
            upload_to_db=self.upload_to_db,
            fail_on_regression=fail_on_regression,
            metric_history_floors_ms=metric_history_floors_ms,
        )


# Perf sanity test case parameters
AGG_TEST_TYPES = ["aggr_upload", "aggr"]
DISAGG_TEST_TYPES = ["disagg_upload", "disagg"]


def get_server_config_names(yaml_path: str) -> List[str]:
    """Read a YAML file and return the list of server_config names."""
    try:
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f)
        if data and "server_configs" in data:
            return [config.get("name", "") for config in data["server_configs"]]
    except Exception:
        pass
    return []


def get_yaml_files_with_server_names(directory: str) -> Dict[str, List[str]]:
    """Scan directory for YAML files and return dict of {basename: [server_config_names]}."""
    yaml_files = glob.glob(os.path.join(directory, "*.yaml"))
    result = {}
    for yaml_path in sorted(yaml_files):
        basename = os.path.splitext(os.path.basename(yaml_path))[0]
        server_names = get_server_config_names(yaml_path)
        result[basename] = server_names
    return result


def get_aggr_test_cases() -> List[str]:
    """Generate aggr test cases based on actual server_config names in YAML files."""
    aggr_config_dir = AGG_CONFIG_FOLDER
    # If relative path, join with llm root
    if not os.path.isabs(aggr_config_dir):
        aggr_config_dir = os.path.join(get_llm_root(), aggr_config_dir)
    yaml_server_names = get_yaml_files_with_server_names(aggr_config_dir)

    test_cases = []
    for config_yml, server_names in yaml_server_names.items():
        for test_type in AGG_TEST_TYPES:
            # Case without select_pattern (runs all server configs)
            test_cases.append(f"{test_type}-{config_yml}")

            # Cases with single server config name
            for server_name in server_names:
                test_cases.append(f"{test_type}-{config_yml}-{server_name}")

    return test_cases


def offers_gen_only_no_context(config_path: str) -> bool:
    """Whether a disagg config can run as gen_only_no_context.

    That launch starts its proxy on port 0 with --report_addr, which trtllm-serve
    refuses for a fleet of disaggregated server workers, so a config that asks
    for one offers no gen_only_no_context id. A file that cannot be read or
    parsed, or whose num_workers is not a number, offers the id anyway: ids are
    generated at import time, and the run of that id reports the error.
    """
    try:
        with open(config_path, "r") as f:
            text = f.read()
        # Only a config that names the key can ask for a fleet; skipping the rest
        # keeps import-time collection from parsing every disagg config.
        config = yaml.safe_load(text) if "num_workers" in text else None
        extra = config.get("server_config_extra") if isinstance(config, dict) else None
        return not isinstance(extra, dict) or disagg_server_num_workers(extra) <= 1
    except (OSError, yaml.YAMLError, TypeError, ValueError):
        return True


def get_disagg_test_cases() -> List[str]:
    """Generate disagg test cases with benchmark modes."""
    disagg_config_dir = DISAGG_CONFIG_FOLDER
    # If relative path, join with llm root
    if not os.path.isabs(disagg_config_dir):
        disagg_config_dir = os.path.join(get_llm_root(), disagg_config_dir)
    yaml_files = glob.glob(os.path.join(disagg_config_dir, "*.yaml"))
    basenames = sorted([os.path.splitext(os.path.basename(f))[0] for f in yaml_files])

    # The modifier segment sits between the mode and the config stem, so a config
    # whose stem started with a modifier word would parse as a modified case
    # against a shorter, wrong filename. Nothing today comes close (every disagg
    # stem starts with a GPU token), and this makes the day someone adds one a
    # loud collection error instead of a run of the wrong config.
    for config_yml in basenames:
        first_segment = config_yml.split("-")[0]
        if first_segment in TEST_ID_MODIFIERS:
            raise ValueError(
                f"Disagg config {config_yml}.yaml starts with the reserved test-id "
                f"modifier {first_segment!r}; rename it or the generated test id is "
                f"ambiguous (see parse_test_string)."
            )

    test_cases = []
    for config_yml in basenames:
        # Disagg e2e and gen_only test cases
        for test_type in DISAGG_TEST_TYPES:
            test_cases.append(f"{test_type}-{format_test_label('e2e')}-{config_yml}")
            test_cases.append(f"{test_type}-{format_test_label('gen_only')}-{config_yml}")
            # Allowlisted rather than universal; see E2E_TIME_BREAKDOWN_CONFIGS.
            if config_yml in E2E_TIME_BREAKDOWN_CONFIGS:
                label = format_test_label("e2e", time_breakdown=True)
                test_cases.append(f"{test_type}-{label}-{config_yml}")

        # ctx_only and gen_only_no_context test cases (use aggr prefix)
        with_gen_only_no_context = offers_gen_only_no_context(
            os.path.join(disagg_config_dir, f"{config_yml}.yaml")
        )
        for test_type in AGG_TEST_TYPES:
            test_cases.append(f"{test_type}-ctx_only-{config_yml}")
            if with_gen_only_no_context:
                test_cases.append(f"{test_type}-{GEN_ONLY_NO_CONTEXT_MODE}-{config_yml}")
            # Allowlisted, for the same reason the e2e ids are.
            if config_yml in CTX_ONLY_TIME_BREAKDOWN_CONFIGS:
                label = format_test_label("ctx_only", time_breakdown=True)
                test_cases.append(f"{test_type}-{label}-{config_yml}")

    return test_cases


# Hardcoded multi-test test cases from test db.
MULTI_TEST_TEST_CASES = []

# Generate all test case combinations
# For aggr: {test_type}-{config_yml}, {test_type}-{config_yml}-{server_config_name}
# For disagg: {test_type}-{config_yml}
PERF_SANITY_TEST_CASES = get_aggr_test_cases() + get_disagg_test_cases() + MULTI_TEST_TEST_CASES


@pytest.mark.parametrize("perf_sanity_test_case", PERF_SANITY_TEST_CASES)
def test_e2e(output_dir, perf_sanity_test_case):
    # Create config and parse test case name
    config = PerfSanityTestConfig(perf_sanity_test_case, output_dir)

    # Parse config file to get server_configs and server_client_configs
    config.parse_config_file()

    # Get commands
    commands = config.get_commands()

    # Run commands and collect outputs
    outputs = config.run_ex(commands)

    # For disagg mode, only BENCHMARK node parses results and uploads
    if config.runtime == "multi_node_disagg_server":
        disagg_config = config.server_configs[0][2]
        if disagg_config.disagg_serving_type != "BENCHMARK":
            print_info(
                f"Disagg serving type is {disagg_config.disagg_serving_type}, skipping perf result parsing and upload."
            )
            return

    # Parse performance results
    config.get_perf_result(outputs)

    # Check for test failures
    config.check_test_failure()

    # Upload results to database
    config.upload_test_results_to_database()


#: The ids of the aggregated launch path: an aggregated server, ctx_only and
#: gen_only_no_context.
WARMUP_TEST_CASES = [
    case for case in PERF_SANITY_TEST_CASES if case.split("-")[0] in AGG_TEST_TYPES
]


@pytest.mark.parametrize("perf_sanity_test_case", WARMUP_TEST_CASES)
def test_warmup(output_dir, perf_sanity_test_case):
    """Upload each single-node server's cold-start warmup time; no benchmark client runs.

    test_e2e uploads warmup time for multi-node cases only (is_multi_node_case):
    in a single-node stage it would reuse the caches of the cases before it.
    """
    config = PerfSanityTestConfig(perf_sanity_test_case, output_dir)
    config.parse_config_file()
    config.run_cold_warmups()
    config.upload_warmup_results_to_database()
