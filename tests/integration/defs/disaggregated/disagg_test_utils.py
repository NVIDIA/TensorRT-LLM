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

"""Shared utilities for disaggregated tests."""

import asyncio
import os
import secrets
import shutil
import subprocess
import tempfile
import time
import traceback
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from typing import Any

import aiohttp
import openai
import psutil
import pytest
import requests
import yaml
from defs.common import get_free_port_in_ci as get_free_port
from defs.common import single_host_ucx_env
from defs.trt_test_alternative import cleanup_process_tree, list_process_sid
from test_common.disagg_timeout import ReadinessBudget

from tensorrt_llm.logger import logger

# Service discovery constants
HEARTBEAT_INTERVAL = 1
INACTIVE_TIMEOUT = 2
# Check cluster status with a larger interval than inactive timeout to avoid flaky tests
CHECK_STATUS_INTERVAL = 3

# Default readiness budget for disaggregated test clusters when the caller does
# not pass an explicit timeout. Co-located workers use isolated FlashInfer JIT
# workspaces and can compile `sampling`, `fmha_gen`, and CuTe DSL kernels from
# cold caches; callers pass `processes` to `wait_for_disagg_server_ready` so
# crashed workers still fail fast instead of waiting out the full budget.
DEFAULT_SERVER_START_TIMEOUT = 900


def resolve_server_start_timeout(
    config: dict, server_start_timeout: int | None, sm_version: int | None = None
) -> int:
    """Return the readiness budget for a disagg config.

    An explicit ``server_start_timeout`` wins; otherwise returns
    ``DEFAULT_SERVER_START_TIMEOUT``.
    """
    del config, sm_version
    if server_start_timeout is not None:
        return server_start_timeout
    return DEFAULT_SERVER_START_TIMEOUT


class ProcessWrapper:
    """Wrapper for subprocess with log file and port information."""

    def __init__(self, process, log_file=None, log_path=None, port=0):
        self.process = process
        self.log_file = log_file
        self.log_path = log_path
        self.port = port


def periodic_check(timeout=300, interval=3):
    """Decorator for periodic checking with timeout.

    Retries the decorated async function until it returns True or timeout is reached.
    Sleeps for interval seconds between retries.

    Args:
        timeout: Maximum time to wait in seconds
        interval: Time to sleep between checks in seconds

    Raises:
        TimeoutError: If timeout is reached without success
    """

    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            start_time = time.time()
            while time.time() - start_time < timeout:
                try:
                    result = await func(*args, **kwargs)
                    if result:
                        return result
                except Exception as e:
                    logger.debug(f"Check failed: {e}")
                await asyncio.sleep(interval)
            raise TimeoutError(f"Timeout after {timeout}s waiting for {func.__name__}")

        return wrapper

    return decorator


def _run_worker(
    model_name,
    worker_config,
    role,
    port,
    work_dir,
    device=-1,
    save_log=False,
    env=None,
    worker_index=0,
    *,
    startup_budget: ReadinessBudget | None = None,
):
    """Run a worker process (context or generation).

    Args:
        model_name: Path to the model
        worker_config: Worker configuration dict
        role: Role name (ctx/gen)
        port: Port number
        work_dir: Working directory for config files
        device: CUDA device ID (-1 for default)
        save_log: Whether to save logs to file
        env: Environment variables for the subprocess. single_host_ucx_env()
            replaces its UCX_TLS and UCX_NET_DEVICES.
        worker_index: Index used for log/config filenames (avoids collisions when
            multiple workers share port=0)
        startup_budget: Loading deadline for the optional worker startup probe.

    Returns:
        ProcessWrapper: Wrapped subprocess
    """
    worker_config_path = os.path.join(work_dir, f"{role}_{worker_index}_config.yaml")
    with open(worker_config_path, "w+") as f:
        yaml.dump(worker_config, f)
        f.flush()
        cmd = [
            "trtllm-serve",
            "serve",
            model_name,
            "--host",
            "localhost",
            "--port",
            str(port),
            "--config",
            worker_config_path,
            "--server_role",
            "context" if role.startswith("ctx") else "generation",
        ]
        if env is None:
            env = os.environ.copy()
        else:
            env = env.copy()
        # Every KVCacheManagerV2 worker prefaults a pinned host tier at startup.
        # With transparent huge pages, a fragmented page cache on CI nodes turns
        # each 2 MiB fault into direct compaction, and populating the tiers of
        # several co-located workers can outlast the readiness budget
        # (nvbugs/6888251). Tests only need the tier to exist, so use 4 KiB
        # pages unless the caller asks for THP.
        env.setdefault("TLLM_KV_CACHE_MANAGER_V2_THP", "0")
        # Every worker started here serves on localhost, so its UCX peers all
        # run on this host.
        env.update(single_host_ucx_env())
        if device != -1:
            env["CUDA_VISIBLE_DEVICES"] = str(device)
        if startup_budget is not None:
            startup_budget.require_worker_startup_events(env)
        log_file = None
        log_path = None
        # WAR for QA env (pytest --capture=tee-sys): sys.stdout/sys.stderr lack
        # fileno() and break Popen. Leaving stdout/stderr as None makes the
        # child inherit the parent's real fds. See nvbugs/5821433, PR #11214.
        stdout = None
        stderr = None
        if save_log:
            log_path = os.path.join(work_dir, f"worker_{role}_{worker_index}.log")
            log_file = open(log_path, "w+")
            stdout = log_file
            stderr = log_file
        return ProcessWrapper(
            subprocess.Popen(cmd, env=env, stdout=stdout, stderr=stderr, start_new_session=True),
            log_file=log_file,
            log_path=log_path,
            port=port,
        )


def run_ctx_worker(
    model_name,
    ctx_worker_config,
    work_dir,
    port=0,
    device=0,
    env=None,
    save_log=False,
    worker_index=0,
    *,
    startup_budget: ReadinessBudget | None = None,
):
    """Launch a context worker with service discovery.

    Use port=0 to let the worker choose a free port.
    """
    return _run_worker(
        model_name,
        ctx_worker_config,
        "ctx",
        port,
        work_dir,
        device,
        save_log=save_log,
        env=env,
        worker_index=worker_index,
        startup_budget=startup_budget,
    )


def run_gen_worker(
    model_name,
    gen_worker_config,
    work_dir,
    port=0,
    device=1,
    env=None,
    save_log=False,
    worker_index=0,
    *,
    startup_budget: ReadinessBudget | None = None,
):
    """Launch a generation worker with service discovery.

    Use port=0 to let the worker choose a free port.
    """
    return _run_worker(
        model_name,
        gen_worker_config,
        "gen",
        port,
        work_dir,
        device,
        save_log=save_log,
        env=env,
        worker_index=worker_index,
        startup_budget=startup_budget,
    )


def run_disagg_server(
    disagg_cluster_config, work_dir, port=0, save_log=False, env=None, cwd=None, report_addr=None
):
    """Launch the disaggregated server.

    Args:
        disagg_cluster_config: Server configuration dict
        work_dir: Working directory for config files
        port: Port number
        save_log: Whether to save logs to file
        env: Environment variables for the subprocess
        report_addr: If set, passed as --report_addr: the server writes the
            host:port it bound to this file (read it with wait_for_reported_addr)

    Returns:
        ProcessWrapper: Wrapped subprocess
    """
    disagg_server_config_path = os.path.join(work_dir, "disagg_server_config.yaml")
    disagg_cluster_config["port"] = port
    with open(disagg_server_config_path, "w+") as f:
        yaml.dump(disagg_cluster_config, f)
    cmds = ["trtllm-serve", "disaggregated", "-c", disagg_server_config_path]
    if report_addr:
        cmds += ["--report_addr", report_addr]
    log_file = None
    log_path = None
    # See WAR rationale in _run_worker above (nvbugs/5821433).
    stdout = None
    stderr = None
    if save_log:
        log_path = os.path.join(work_dir, "disagg_server.log")
        log_file = open(log_path, "w+")
        stdout = log_file
        stderr = log_file
    p = subprocess.Popen(
        cmds, env=env, stdout=stdout, stderr=stderr, cwd=cwd, start_new_session=True
    )
    return ProcessWrapper(p, log_file=log_file, log_path=log_path, port=port)


async def _wait_for_disagg_server_status(
    port, ready, min_ctx_workers=-1, min_gen_workers=-1, request_timeout: float = 5
):
    """Check disagg server status via /cluster_info endpoint.

    Args:
        port: Server port
        ready: Whether to check is_ready flag
        min_ctx_workers: Minimum context workers (-1 to skip check)
        min_gen_workers: Minimum generation workers (-1 to skip check)
        request_timeout: HTTP request timeout in seconds

    Returns:
        bool: True if all conditions are met
    """
    try:
        client_timeout = aiohttp.ClientTimeout(total=request_timeout)
        async with aiohttp.ClientSession(timeout=client_timeout) as session:
            async with session.get(f"http://localhost:{port}/cluster_info") as info_resp:
                if info_resp.status != 200:
                    return False
                info = await info_resp.json()

        if ready and not info.get("is_ready", False):
            return False

        if min_ctx_workers != -1:
            ctx_count = len(info.get("current_workers", {}).get("context_servers", []))
            if ctx_count < min_ctx_workers:
                return False

        if min_gen_workers != -1:
            gen_count = len(info.get("current_workers", {}).get("generation_servers", []))
            if gen_count < min_gen_workers:
                return False

        return True
    except Exception as e:
        logger.debug(f"Failed to check server status: {e}")
        return False


async def _poll_disagg_server(
    port: int,
    *,
    ready: bool,
    min_ctx_workers: int = -1,
    min_gen_workers: int = -1,
    timeout: float = DEFAULT_SERVER_START_TIMEOUT,
    processes: Sequence[Any] | None = None,
) -> bool:
    """Poll /cluster_info until ready/worker counts match, failing fast on exits."""
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        for proc_wrapper in processes or ():
            proc = (
                proc_wrapper.process if isinstance(proc_wrapper, ProcessWrapper) else proc_wrapper
            )
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(
                    f"Process {proc.pid} exited early with code {proc.returncode} "
                    f"while waiting for disagg server on port {port}"
                )
        if await _wait_for_disagg_server_status(
            port,
            ready,
            min_ctx_workers=min_ctx_workers,
            min_gen_workers=min_gen_workers,
            request_timeout=min(5.0, remaining),
        ):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await asyncio.sleep(min(3, remaining))
    raise TimeoutError(f"Timeout after {timeout}s waiting for disagg server on port {port}")


async def wait_for_disagg_server_ready(
    port: int,
    timeout: float = DEFAULT_SERVER_START_TIMEOUT,
    processes: Sequence[Any] | None = None,
) -> bool:
    """Wait for disagg server to be ready, failing fast if any child exits."""
    return await _poll_disagg_server(port, ready=True, timeout=timeout, processes=processes)


async def wait_for_disagg_server_status(
    port: int,
    min_ctx_workers: int = -1,
    min_gen_workers: int = -1,
    timeout: float = DEFAULT_SERVER_START_TIMEOUT,
    processes: Sequence[Any] | None = None,
) -> bool:
    """Wait for disagg server to have minimum number of workers."""
    return await _poll_disagg_server(
        port,
        ready=False,
        min_ctx_workers=min_ctx_workers,
        min_gen_workers=min_gen_workers,
        timeout=timeout,
        processes=processes,
    )


@periodic_check(timeout=300, interval=3)
async def wait_for_worker_ready(port):
    """Wait for worker to be ready via /health endpoint."""
    logger.info(f"Waiting for worker {port} to be ready")
    try:
        info_resp = requests.get(f"http://localhost:{port}/health", timeout=5)
        return info_resp.status_code == 200
    except Exception:
        return False


async def wait_for_port_released(port: int, timeout: float = 300) -> bool:
    """Wait for port to be released after killing a process.

    When we kill a server, the port is not released immediately.
    If the port is not released, bind will fail with OSError: [Errno 98] Address already in use.
    """
    import socket

    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("localhost", port))
                print(f"Port {port} is released")
                return True
        except OSError:
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await asyncio.sleep(min(3, remaining))
    raise TimeoutError(f"Timeout after {timeout}s waiting for wait_for_port_released")


def get_registered_worker_urls(port: int) -> tuple[list[str], list[str]]:
    """Return ``(ctx_urls, gen_urls)`` as registered with the disagg server.

    Workers launched with ``port=0`` pick their listening port inside the child
    process, so the cluster registry is the only authoritative source for their
    addresses. Call this once the server reports ready, i.e. once every worker
    the test expects has registered.

    Args:
        port: Disagg server port

    Returns:
        tuple[list[str], list[str]]: Context and generation worker URLs, each
        sorted so the ordering is stable across calls.
    """
    assert port > 0, "port must be positive"
    info_resp = requests.get(f"http://localhost:{port}/cluster_info", timeout=5)
    assert info_resp.status_code == 200, f"cluster_info returned {info_resp.status_code}"
    workers = info_resp.json().get("current_workers", {})

    def _urls(role_key: str) -> list[str]:
        return sorted(f"http://{w['host']}:{w['port']}" for w in workers.get(role_key, []))

    return _urls("context_servers"), _urls("generation_servers")


def verify_cluster_info(ready, ctx_workers=-1, gen_workers=-1, port=0, expected_code=200):
    """Verify cluster info from /cluster_info endpoint.

    Args:
        ready: Expected is_ready status
        ctx_workers: Expected number of context workers (-1 to skip check)
        gen_workers: Expected number of generation workers (-1 to skip check)
        port: Server port
        expected_code: Expected HTTP status code
    """
    assert port > 0, "port must be positive"
    info_resp = requests.get(f"http://localhost:{port}/cluster_info")
    assert info_resp.status_code == expected_code
    info = info_resp.json()
    logger.info(f"verify_cluster_info: {info}, ready={ready}, ctx={ctx_workers}, gen={gen_workers}")
    assert info["is_ready"] == ready
    if ctx_workers != -1:
        assert len(info["current_workers"]["context_servers"]) == ctx_workers
    if gen_workers != -1:
        assert len(info["current_workers"]["generation_servers"]) == gen_workers


def tail(file_path, n):
    """Read last n lines from a file.

    Args:
        file_path: Path to file
        n: Number of lines to read

    Returns:
        str: Last n lines of the file
    """
    try:
        proc = subprocess.Popen(["tail", "-n", str(n), file_path], stdout=subprocess.PIPE)
        return proc.stdout.read().decode("utf-8")
    except Exception as e:
        print(f"Failed to tail {file_path}: {e}")
        print(f"Traceback: {traceback.format_exc()}")
        return ""


def _print_log_tail(wrapper: ProcessWrapper, show_log_lines: int) -> None:
    try:
        if wrapper.log_path and os.path.exists(wrapper.log_path):
            print(f"-------------{wrapper.log_path}---------------")
            try:
                print(tail(wrapper.log_path, show_log_lines))
            except Exception as e:
                print(f"Failed to read log: {e}")
    except Exception as e:
        print(f"Failed to tail {wrapper.log_path}: {e}")


def _kill_session_leader(wrapper: ProcessWrapper) -> bool:
    pid = wrapper.process.pid
    print(f"Killing process {pid}")
    try:
        wrapper.process.kill()
        wrapper.process.wait(timeout=10)
        return True
    except Exception as e:
        print(f"Failed to terminate process {pid}: {e}")
        return False


SESSION_EXIT_TIMEOUT_S = 30


def _is_running(proc: psutil.Process) -> bool:
    """Whether proc still runs.

    A zombie has exited even if nobody reaps it, as under a container init that
    does not reap orphans. A process whose main thread exited while its other
    threads still run also reads as a zombie, but with more than one thread.
    """
    try:
        return proc.status() != psutil.STATUS_ZOMBIE or proc.num_threads() > 1
    except psutil.NoSuchProcess:
        return False


def _wait_for_sessions_to_exit(wrappers: list[ProcessWrapper], timeout: float) -> None:
    """Wait until the processes left in the wrappers' sessions exit or the timeout passes."""
    members = []
    for wrapper in wrappers:
        for pid in list_process_sid(wrapper.process.pid):
            try:
                members.append(psutil.Process(pid))
            except psutil.NoSuchProcess:
                pass
    start = time.monotonic()
    running = [proc for proc in members if _is_running(proc)]
    while running and time.monotonic() - start < timeout:
        time.sleep(0.2)
        running = [proc for proc in running if _is_running(proc)]
    print(
        f"{len(members) - len(running)}/{len(members)} session processes exited "
        f"in {time.monotonic() - start:.1f}s"
    )


def _reap_session(wrapper: ProcessWrapper) -> None:
    pid = wrapper.process.pid
    try:
        cleanup_process_tree(wrapper.process, has_session=True)
        wrapper.process = None
        if wrapper.log_file:
            wrapper.log_file.close()
            wrapper.log_file = None
    except Exception as e:
        print(f"Failed to terminate process {pid}: {e}")


def terminate(*args, show_log_lines=30):
    """Terminate processes and show their logs.

    Every session leader is killed first, then the processes left in the
    sessions (a worker's MPI ranks) get one shared wait to exit on their own,
    and then the sessions are reaped concurrently. cleanup_process_tree waits a
    grace period whenever a session still lists processes (also zombies, which
    a container's init may never reap) and then kills them, so reaping the
    sessions concurrently waits that period at most once.

    Args:
        *args: ProcessWrapper instances to terminate
        show_log_lines: Number of log lines to show for debugging
    """
    wrappers = [arg for arg in args if arg and isinstance(arg, ProcessWrapper)]
    killed = []
    for wrapper in wrappers:
        _print_log_tail(wrapper, show_log_lines)
        if wrapper.process:
            if _kill_session_leader(wrapper):
                killed.append(wrapper)
        else:
            print(f"Process is None on port {wrapper.port}")
    if not killed:
        return
    try:
        _wait_for_sessions_to_exit(killed, SESSION_EXIT_TIMEOUT_S)
    except psutil.Error as e:
        print(f"Failed to wait for the session processes to exit: {e}")
    with ThreadPoolExecutor(max_workers=len(killed)) as pool:
        list(pool.map(_reap_session, killed))


def request_completion(model_name, prompt, port):
    """Make a completion request to the disagg server.

    Args:
        model_name: Model name for the request
        prompt: Prompt text
        port: Server port

    Returns:
        Completion response from OpenAI client
    """
    client = openai.OpenAI(api_key="tensorrt_llm", base_url=f"http://localhost:{port}/v1")
    return client.completions.create(
        model=model_name, prompt=prompt, max_tokens=10, temperature=0.0
    )


# ============================================================================
# Pytest Fixtures
# ============================================================================


@pytest.fixture
def disagg_port():
    """Get a free port for disaggregated server."""
    return get_free_port()


@pytest.fixture
def work_dir():
    """Create a temporary working directory."""
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def router(request):
    """Parameterized router fixture."""
    return request.param


ETCD_START_ATTEMPTS = 3
ETCD_READY_TIMEOUT_S = 30
ETCD_STOP_TIMEOUT_S = 10


def _stop_etcd(proc: subprocess.Popen, data_dir: str) -> None:
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=ETCD_STOP_TIMEOUT_S)
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)


def _wait_for_etcd_ready(proc: subprocess.Popen, client_url: str, peer_url: str) -> bool:
    deadline = time.monotonic() + ETCD_READY_TIMEOUT_S
    with requests.Session() as session:
        # Avoid proxies and redirects so health reflects the local etcd endpoint.
        session.trust_env = False
        while True:
            if proc.poll() is not None:
                return False
            try:
                response = session.get(
                    f"{client_url}/health",
                    timeout=min(1.0, max(0.1, deadline - time.monotonic())),
                    allow_redirects=False,
                )
                if response.status_code == 200:
                    members_response = session.post(
                        f"{client_url}/v3/cluster/member/list",
                        json={},
                        timeout=min(1.0, max(0.1, deadline - time.monotonic())),
                        allow_redirects=False,
                    )
                    if members_response.status_code == 200:
                        members = members_response.json().get("members", [])
                        if any(peer_url in member.get("peerURLs", []) for member in members):
                            return proc.poll() is None
            except requests.RequestException:
                pass
            if time.monotonic() >= deadline:
                if proc.poll() is not None:
                    return False
                raise TimeoutError(
                    f"Timed out after {ETCD_READY_TIMEOUT_S}s waiting for etcd to become healthy"
                )
            time.sleep(0.1)


def _start_etcd(work_dir: str) -> tuple[subprocess.Popen, str, str]:
    """Start healthy etcd, retrying bind-race exits with fresh ports and data.

    Port selection releases each probe socket before etcd can bind it, so another
    process can claim the selected port and make etcd exit during startup.
    """
    attempt = 0
    while True:
        attempt += 1
        data_dir = f"{work_dir}/disagg_test-etcd-{uuid.uuid4()}"
        client_port = get_free_port()
        peer_port = get_free_port()
        client_url = f"http://127.0.0.1:{client_port}"
        peer_url = f"http://127.0.0.1:{peer_port}"
        proc = subprocess.Popen(
            [
                "etcd",
                "--data-dir",
                data_dir,
                "--listen-client-urls",
                client_url,
                "--advertise-client-urls",
                client_url,
                "--listen-peer-urls",
                peer_url,
                "--initial-advertise-peer-urls",
                peer_url,
                "--initial-cluster",
                f"default={peer_url}",
            ]
        )
        try:
            ready = _wait_for_etcd_ready(proc, client_url, peer_url)
        except BaseException:
            _stop_etcd(proc, data_dir)
            raise
        if ready:
            return proc, f"etcd://127.0.0.1:{client_port}", data_dir
        exit_code = proc.returncode
        _stop_etcd(proc, data_dir)
        if attempt < ETCD_START_ATTEMPTS:
            logger.warning(
                f"etcd exited before becoming healthy on client={client_port} "
                f"peer={peer_port} (attempt {attempt}/{ETCD_START_ATTEMPTS}); "
                "retrying with fresh ports."
            )
            continue
        raise RuntimeError(f"etcd exited during startup with code {exit_code}")


@pytest.fixture
def service_discovery(request, disagg_port, work_dir):
    """Setup service discovery (etcd or http).

    Args:
        request.param: "etcd" or "http"

    Yields:
        tuple: (process or None, uri string)
    """
    if request.param == "etcd":
        etcd, uri, data_dir = _start_etcd(work_dir)
        try:
            yield etcd, uri
        finally:
            _stop_etcd(etcd, data_dir)
    else:
        yield None, f"http://localhost:{disagg_port}"


@pytest.fixture
def disagg_cluster_config(service_discovery):
    """Create cluster config for workers and proxy server."""
    _, uri = service_discovery
    return {
        "cluster_uri": uri,
        "cluster_name": "test_cluster",
        "heartbeat_interval_sec": HEARTBEAT_INTERVAL,
        "inactive_timeout_sec": INACTIVE_TIMEOUT,
    }


@pytest.fixture
def internal_request_auth_key():
    """Create one internal auth key shared by proxy and workers."""
    return secrets.token_hex(32)


@pytest.fixture
def disagg_server_config(disagg_cluster_config, router, disagg_port, internal_request_auth_key):
    """Create disaggregated server configuration."""
    return {
        "hostname": "localhost",
        "port": disagg_port,
        "disagg_cluster": disagg_cluster_config,
        "context_servers": {"router": {"type": router}},
        "generation_servers": {"router": {"type": router}},
        "internal_request_auth_key": internal_request_auth_key,
    }


@pytest.fixture
def worker_config(disagg_cluster_config, internal_request_auth_key):
    """Create worker configuration."""
    return {
        "disagg_cluster": disagg_cluster_config,
        "internal_request_auth_key": internal_request_auth_key,
        "disable_overlap_scheduler": True,
        "cache_transceiver_config": {"backend": "DEFAULT"},
        "kv_cache_config": {
            "free_gpu_memory_fraction": 0.2,
            "enable_partial_reuse": False,
        },
        "cuda_graph_config": {},
    }
