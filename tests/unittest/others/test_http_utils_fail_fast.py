# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
"""Fail-fast endpoint and multi-node coordination helpers (no GPU, no server)."""

import ast
import errno
import os
import socket
import subprocess
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from test_common.error_utils import check_error, report_error
from test_common.http_utils import (
    fail_if_proc_died,
    wait_for_endpoint_down,
    wait_for_endpoint_ready,
)

# The CPU-Generic CI stages select tests with `-m cpu_only`; without this
# marker every test here is deselected and pytest exits with code 5.
pytestmark = pytest.mark.cpu_only

UNITTEST_ROOT = Path(__file__).resolve().parents[1]
MULTINODE_TEST_PATHS = (
    UNITTEST_ROOT / "llmapi/apps/_test_disagg_serving_multi_nodes.py",
    UNITTEST_ROOT / "llmapi/apps/_test_disagg_serving_multi_nodes_service_discovery.py",
)


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch):
    """A corporate HTTP proxy answering 200 would mask a local endpoint."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)


@pytest.fixture
def dead_url() -> Iterator[str]:
    """Keep a local port bound without a listener to force connection refusal."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_socket:
        probe_socket.bind(("127.0.0.1", 0))
        port = probe_socket.getsockname()[1]
        yield f"http://127.0.0.1:{port}/health"


def _server_log(tmp_path, content):
    p = tmp_path / "server.log"
    p.write_text(content)
    return str(p)


def _load_slurm_topology_fixture(path: Path):
    tree = ast.parse(path.read_text())
    selected_nodes = []
    required_assignments = {"RANK", "NODE_RANK", "NODE_LIST", "LOCAL_RANK"}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in required_assignments
            for target in node.targets
        ):
            selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "require_supported_slurm_topology":
            node.decorator_list = []
            selected_nodes.append(node)

    namespace = {
        "os": os,
        "pytest": pytest,
        "expand_slurm_nodelist": lambda value: {
            "node[01-02]": ["node01", "node02"],
            "node[01-04]": ["node01", "node02", "node03", "node04"],
        }[value],
    }
    module = ast.Module(body=selected_nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), path, "exec"), namespace)
    return namespace


@pytest.mark.parametrize("module_path", MULTINODE_TEST_PATHS)
def test_slurm_topology_uses_step_nodelist(monkeypatch, module_path: Path) -> None:
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("SLURM_NODEID", "0")
    monkeypatch.setenv("SLURM_LOCALID", "0")
    monkeypatch.setenv("SLURM_NODELIST", "node[01-04]")
    monkeypatch.setenv("SLURM_STEP_NODELIST", "node[01-02]")
    monkeypatch.setenv("SLURM_STEP_NUM_NODES", "2")
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "2")

    namespace = _load_slurm_topology_fixture(module_path)

    assert namespace["NODE_LIST"] == ["node01", "node02"]
    namespace["require_supported_slurm_topology"]()


def test_dead_server_proc_fails_fast_and_dumps_log(tmp_path, dead_url: str):
    log = _server_log(tmp_path, "loading weights...\nlast server words\n")
    proc = subprocess.Popen(["true"])
    proc.wait()
    with pytest.raises(RuntimeError) as e:
        wait_for_endpoint_ready(dead_url, timeout=30, check_files=[log], server_proc=proc)
    msg = str(e.value)
    assert "exited unexpectedly with code" in msg
    # The server-side story must land in the failure message (CI log).
    assert "last server words" in msg


def test_error_keyword_in_server_log_fails_fast(tmp_path, dead_url: str):
    log = _server_log(tmp_path, "starting\nRuntimeError: engine exploded\n")
    with pytest.raises(RuntimeError) as e:
        wait_for_endpoint_ready(dead_url, timeout=30, check_files=[log], check_interval=0.0)
    msg = str(e.value)
    assert "Found error in server file" in msg
    assert "engine exploded" in msg


def test_additional_server_proc_fails_readiness_wait_fast(tmp_path, dead_url: str) -> None:
    log = _server_log(tmp_path, "context worker failed\n")
    proc = subprocess.Popen(["true"])
    proc.wait()
    with pytest.raises(RuntimeError, match="Context worker.*exited unexpectedly"):
        wait_for_endpoint_ready(
            dead_url,
            timeout=30,
            check_files=[log],
            additional_server_procs=[(proc, "Context worker")],
        )


def test_ready_timeout_dumps_log_tail(tmp_path, dead_url: str):
    log = _server_log(tmp_path, "clean init so far, no error keywords\n")
    with pytest.raises(RuntimeError) as e:
        # check_interval > timeout so the error-scan never trips; we want the
        # timeout path itself.
        wait_for_endpoint_ready(dead_url, timeout=2, check_files=[log], check_interval=60.0)
    msg = str(e.value)
    assert "did not become ready within" in msg
    assert "clean init so far" in msg


@pytest.mark.parametrize(
    ("timeout", "expected_timeouts"),
    [
        (0.02, [0.02]),
        (2.5, [2.5, 1.5, 0.5]),
        (6.5, [5, 5, 4.5, 3.5, 2.5, 1.5, 0.5]),
    ],
    ids=["short-budget", "multiple-polls", "capped-probes"],
)
def test_endpoint_down_wait_retries_a_read_timeout(
    monkeypatch: pytest.MonkeyPatch, timeout: float, expected_timeouts: list[float]
) -> None:
    calls = []
    clock = SimpleNamespace(now=0.0)

    def monotonic() -> float:
        return clock.now

    def sleep(seconds: float) -> None:
        clock.now += seconds

    def get(url: str, timeout: float) -> SimpleNamespace:
        calls.append(timeout)
        raise requests.ReadTimeout("server is still responding")

    monkeypatch.setattr("test_common.http_utils.requests.get", get)
    monkeypatch.setattr(
        "test_common.http_utils.time",
        SimpleNamespace(monotonic=monotonic, sleep=sleep),
    )
    with pytest.raises(RuntimeError, match="did not refuse"):
        wait_for_endpoint_down("http://127.0.0.1:8000/health", timeout=timeout, required_failures=1)

    assert calls == expected_timeouts
    assert clock.now == timeout


def test_endpoint_down_wait_makes_one_request_per_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    clock = SimpleNamespace(now=0.0)

    def monotonic() -> float:
        return clock.now

    def sleep(seconds: float) -> None:
        clock.now += seconds

    def get(url: str, timeout: float) -> SimpleNamespace:
        calls.append(timeout)
        if len(calls) == 1:
            return SimpleNamespace(status_code=503)
        raise requests.ConnectionError(OSError(errno.ECONNREFUSED, "Connection refused"))

    monkeypatch.setattr("test_common.http_utils.requests.get", get)
    monkeypatch.setattr(
        "test_common.http_utils.time",
        SimpleNamespace(monotonic=monotonic, sleep=sleep),
    )
    wait_for_endpoint_down("http://127.0.0.1:8000/health", timeout=2, required_failures=1)

    assert calls == [2, 1]


def test_endpoint_down_wait_retries_a_reset_before_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    clock = SimpleNamespace(now=0.0)
    errors = [
        requests.ConnectionError(OSError(errno.ECONNRESET, "Connection reset")),
        requests.ConnectionError(OSError(errno.ECONNREFUSED, "Connection refused")),
    ]

    def monotonic() -> float:
        return clock.now

    def sleep(seconds: float) -> None:
        clock.now += seconds

    def get(url: str, timeout: float) -> SimpleNamespace:
        calls.append(timeout)
        raise errors.pop(0)

    monkeypatch.setattr("test_common.http_utils.requests.get", get)
    monkeypatch.setattr(
        "test_common.http_utils.time",
        SimpleNamespace(monotonic=monotonic, sleep=sleep),
    )
    wait_for_endpoint_down("http://127.0.0.1:8000/health", timeout=2, required_failures=1)

    assert len(calls) == 2
    assert all(0 < timeout <= 2 for timeout in calls)


def test_endpoint_down_wait_recognizes_real_connection_refused(dead_url: str) -> None:
    wait_for_endpoint_down(dead_url, timeout=2, required_failures=1)


def test_missing_check_file_does_not_crash_the_wait(tmp_path, dead_url: str):
    missing = str(tmp_path / "not-written-yet.log")
    with pytest.raises(RuntimeError) as e:
        wait_for_endpoint_ready(dead_url, timeout=2, check_files=[missing], check_interval=0.0)
    # Reaches the timeout path (not a FileNotFoundError) and reports the
    # missing log in the dump.
    msg = str(e.value)
    assert "did not become ready within" in msg
    assert "Path doesn't exist" in msg


def test_fail_if_proc_died_raises_with_log_tail(tmp_path):
    """Event-driven babysitter check: dead child -> immediate raise + log tail."""
    log = _server_log(tmp_path, "gen server init...\nfinal gen words\n")
    proc = subprocess.Popen(["true"])
    proc.wait()
    with pytest.raises(RuntimeError) as e:
        fail_if_proc_died(proc, "GEN_0 server", [log])
    msg = str(e.value)
    assert "GEN_0 server exited unexpectedly with code 0" in msg
    assert "final gen words" in msg


def test_fail_if_proc_died_noop_when_alive_or_none(tmp_path):
    fail_if_proc_died(None, "no server")  # no-op
    proc = subprocess.Popen(["sleep", "5"])
    try:
        fail_if_proc_died(proc, "alive server")  # no raise
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.parametrize(
    "interruption",
    [
        SimpleNamespace(status_code=200),
        SimpleNamespace(status_code=503),
        requests.ReadTimeout("slow probe"),
        requests.ConnectionError(OSError(errno.ECONNRESET, "Connection reset")),
    ],
    ids=["ok", "unavailable", "read-timeout", "reset"],
)
def test_endpoint_down_requires_default_consecutive_refusals(
    monkeypatch, interruption: SimpleNamespace | requests.RequestException, dead_url: str
) -> None:
    refused = requests.ConnectionError(OSError(errno.ECONNREFUSED, "Connection refused"))
    probes = iter([refused, interruption] + [refused] * 10)
    probe_count = 0

    def get(*args, **kwargs):
        nonlocal probe_count
        probe_count += 1
        result = next(probes)
        if isinstance(result, requests.RequestException):
            raise result
        return result

    monkeypatch.setattr("test_common.http_utils.requests.get", get)
    monkeypatch.setattr("test_common.http_utils.time.sleep", lambda _: None)

    wait_for_endpoint_down(dead_url, timeout=30)

    assert probe_count == 12


def test_endpoint_down_times_out_while_endpoint_responds(monkeypatch, dead_url: str) -> None:
    monotonic_values = iter([0.0, 0.0, 2.0, 2.0])
    monkeypatch.setattr(
        "test_common.http_utils.requests.get",
        lambda *args, **kwargs: SimpleNamespace(status_code=503),
    )
    monkeypatch.setattr("test_common.http_utils.time.monotonic", lambda: next(monotonic_values))
    monkeypatch.setattr("test_common.http_utils.time.sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="did not refuse 10 consecutive probes within 2 seconds"):
        wait_for_endpoint_down(dead_url, timeout=2)


def test_report_error_keyword_scan_fires(tmp_path):
    """Regression: report_error scanned an exhausted handle; keywords never matched."""
    log = _server_log(
        tmp_path,
        "line one\nRuntimeError: boom\nline three\n",
    )
    with pytest.raises(RuntimeError) as e:
        report_error("wrapper message", [log])
    msg = str(e.value)
    assert "wrapper message" in msg
    assert "Error line 2" in msg
    assert "RuntimeError: boom" in msg


def test_check_error_skips_benign_autotuner_lines(tmp_path):
    """Autotuner warmup probe-OOMs are expected on healthy startups."""
    log = _server_log(
        tmp_path,
        "[Autotuner] Single-pair run failed: CUDA out of memory. Tried to allocate...\n"
        "normal progress line\n",
    )
    assert check_error(log) == []
    # A real error outside the benign marker still trips the scan.
    log2 = _server_log(tmp_path, "RuntimeError: engine exploded\n")
    assert len(check_error(log2)) == 1


def test_autotuner_marker_does_not_hide_real_errors(tmp_path):
    """Only the marker+OOM combination is benign; other autotuner errors are real."""
    log = _server_log(
        tmp_path,
        "[Autotuner] Single-pair run failed: CUDA out of memory. Tried to allocate...\n"
        "[Autotuner] RuntimeError: invalid tactic configuration\n",
    )
    hits = check_error(log)
    assert [(idx, "RuntimeError" in line) for idx, line in hits] == [(2, True)]
    # report_error's scanner applies the same boundary.
    with pytest.raises(RuntimeError) as e:
        report_error("wrapper", [log])
    assert "Error line 2" in str(e.value)


PIP_READ_TIMEOUT_RETRY = (
    "WARNING: Retrying (Retry(total=9, connect=None, read=None, redirect=None, status=None)) "
    "after connection broken by 'ReadTimeoutError(\"HTTPSConnectionPool(host='pypi.nvidia.com', "
    "port=443): Read timed out. (read timeout=100.0)\")': "
    "/nvidia-cuda-cupti/nvidia_cuda_cupti-13.1.115-py3-none-manylinux_2_25_aarch64.whl\n"
)


PIP_CONNECT_TIMEOUT_RETRY = (
    "WARNING: Retrying (Retry(total=4, connect=None, read=None, redirect=None, status=None)) "
    "after connection broken by 'ConnectTimeoutError(<pip._vendor.urllib3.connection."
    "HTTPSConnection object at 0x7f3a2c1d5e50>, 'Connection to pypi.nvidia.com timed out. "
    "(connect timeout=15)')': /nvidia-cuda-cupti/\n"
)


@pytest.mark.parametrize(
    "retry",
    [PIP_READ_TIMEOUT_RETRY, PIP_CONNECT_TIMEOUT_RETRY],
    ids=["read-timeout", "connect-timeout"],
)
def test_pip_download_retry_does_not_fail_the_server_log_scan(tmp_path: Path, retry: str) -> None:
    log = _server_log(tmp_path, retry + "Application startup complete.\n")
    assert check_error(log) == []


@pytest.mark.parametrize(
    "retry",
    [PIP_READ_TIMEOUT_RETRY, PIP_CONNECT_TIMEOUT_RETRY],
    ids=["read-timeout", "connect-timeout"],
)
def test_pip_download_retry_does_not_fail_the_readiness_wait(
    tmp_path: Path, retry: str, dead_url: str
) -> None:
    log = _server_log(tmp_path, retry)
    with pytest.raises(RuntimeError) as exc_info:
        # The log is scanned on every poll, so a retry warning taken for an
        # error would end the wait early instead of at its timeout.
        wait_for_endpoint_ready(dead_url, timeout=2, check_files=[log], check_interval=0.0)
    msg = str(exc_info.value)
    assert "did not become ready within" in msg
    assert "Found error in server file" not in msg


@pytest.mark.parametrize(
    "failure",
    [
        "pip._vendor.urllib3.exceptions.ReadTimeoutError: download retries exhausted\n",
        "TimeoutError: model initialization timed out\n",
        "RuntimeError: engine exploded\n",
        "ERROR: " + PIP_READ_TIMEOUT_RETRY,
        PIP_READ_TIMEOUT_RETRY.rstrip() + " RuntimeError: engine exploded\n",
        PIP_READ_TIMEOUT_RETRY.replace("Read timed out.", "RuntimeError: read timed out."),
    ],
    ids=[
        "download-failed",
        "server-timeout",
        "runtime-error",
        "error-prefix",
        "mixed-line",
        "mixed-body",
    ],
)
def test_pip_retry_warning_does_not_hide_terminal_errors(tmp_path: Path, failure: str) -> None:
    log = _server_log(tmp_path, PIP_READ_TIMEOUT_RETRY + failure)
    assert check_error(log) == [(2, failure.strip())]
    with pytest.raises(RuntimeError) as exc_info:
        report_error("server failed", [log])
    assert "Error line 2:" in str(exc_info.value)
    assert "Error line 1:" not in str(exc_info.value)


def test_check_error_skips_the_waits_own_retry_messages(tmp_path):
    """The readiness wait must not fail on its own progress output."""
    log = _server_log(
        tmp_path,
        "endpoint http://h:8000/health is not ready, with exception: "
        "ConnectionRefusedError(111, 'Connection refused')\n"
        "loading weights\n",
    )
    assert check_error(log) == []


def test_the_retry_marker_does_not_hide_a_real_connection_failure(tmp_path):
    """Only the poller's own phrasing is benign, not the keyword on its own."""
    log = _server_log(
        tmp_path,
        "endpoint http://h:8000/health is not ready, with exception: "
        "ConnectionRefusedError(111, 'Connection refused')\n"
        "ConnectionRefusedError: [Errno 111] connect to kv cache peer failed\n",
    )
    hits = check_error(log)
    assert [idx for idx, _ in hits] == [2]


def test_report_error_always_appends_tail_even_on_keyword_hit(tmp_path):
    """The first keyword hit may be noise; the fatal error can sit at EOF."""
    lines = ["ValueError: early benign-looking hit\n"]
    lines += [f"filler {i}\n" for i in range(300)]
    lines += ["the actual fatal last words\n"]
    log = _server_log(tmp_path, "".join(lines))
    with pytest.raises(RuntimeError) as e:
        report_error("wrapper", [log])
    msg = str(e.value)
    assert "Error line 1" in msg  # keyword context present
    assert "the actual fatal last words" in msg  # AND the tail
