# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import ctypes
import importlib.util
import json
import os
import pickle
import shlex
import signal
import subprocess  # nosec B404
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from pathlib import Path
from subprocess import PIPE, Popen
from types import ModuleType
from typing import Literal
from unittest.mock import Mock, patch

import pytest
import zmq
from integration.defs.trt_test_alternative import check_output

from tensorrt_llm.bindings.BuildInfo import ENABLE_MULTI_DEVICE
from tensorrt_llm.executor.ipc import ZeroMqQueue
from tensorrt_llm.executor.mpi_session import (_DEFAULT_IDENTITY_TIMEOUT,
                                               MPINodeState, MpiPoolSession,
                                               RemoteMpiCommSessionClient,
                                               RemoteMpiCommSessionServer,
                                               _identity_barrier_timeout,
                                               split_mpi_env)

_STOP_HELPER = (Path(__file__).parents[3] / "tensorrt_llm" / "llmapi" /
                "_llmapi_mpi_stop.py")
_STOP_HELPER_RUNNER = """
import importlib.util
import sys

forbidden = {"tensorrt_llm", "torch", "mpi4py"}
assert not forbidden.intersection(sys.modules)

def forbid_heavy_imports(event: str, args: tuple[object, ...]) -> None:
    if event == "import" and str(args[0]).split(".")[0] in forbidden:
        raise AssertionError(f"stop helper imported {args[0]}")

sys.addaudithook(forbid_heavy_imports)
spec = importlib.util.spec_from_file_location("stop_helper", sys.argv[1])
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
sys.exit(helper.main(ack_timeout=float(sys.argv[2]),
                     max_attempts=int(sys.argv[3])))
"""


def _stop_helper_command(ack_timeout: float, max_attempts: int) -> list[str]:
    """Return a helper subprocess command with import guards and bounded retries."""
    return [
        sys.executable, "-c", _STOP_HELPER_RUNNER,
        str(_STOP_HELPER),
        str(ack_timeout),
        str(max_attempts)
    ]


def _stop_helper_environment(address: str, hmac_key: bytes) -> dict[str, str]:
    """Return the inherited runtime environment with this server's credentials."""
    env = os.environ.copy()
    env["TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR"] = address
    env["TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY"] = hmac_key.hex()
    return env


def _request_stop(stop_client: Literal["module", "standalone"], address: str,
                  hmac_key: bytes, ack_timeout: float,
                  max_attempts: int) -> bool:
    """Run either stop client and return whether the server acknowledged it."""
    if stop_client == "module":
        from tensorrt_llm.llmapi.mgmn_leader_node import stop_server_main
        return stop_server_main(ack_timeout=ack_timeout,
                                max_attempts=max_attempts)
    result = subprocess.run(
        _stop_helper_command(ack_timeout, max_attempts),
        env=_stop_helper_environment(address, hmac_key),
        capture_output=True,
        text=True,
        timeout=ack_timeout * max_attempts + 10,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return True


def task0() -> int:
    if MPINodeState.state is None:
        MPINodeState.state = 0
    MPINodeState.state += 1
    return MPINodeState.state


def worker_rank():
    from mpi4py import MPI

    return MPI.COMM_WORLD.Get_rank()


def occupy_worker(seconds):
    import time

    time.sleep(seconds)


@pytest.fixture(autouse=True)
def _enable_mpi(monkeypatch):
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)


# Bounds every wait on pool workers. A fresh pool's first task also covers
# worker spawn and import, so reuse the library's bootstrap deadline.
_POOL_TIMEOUT = _identity_barrier_timeout()


@contextlib.contextmanager
def _pool_session(*args, **kwargs):
    """``MpiPoolSession`` that is abandoned instead of joined on failure.

    A failed test may leave workers stuck in a task, and joining them would
    hang the teardown and the interpreter exit.
    """
    session = MpiPoolSession(*args, **kwargs)
    try:
        yield session
    except BaseException:
        session.abandon()
        raise
    session.shutdown()


def _submit_sync(session, task, *args, **kwargs):
    """``session.submit_sync`` with a deadline."""
    futures = session.submit(task, *args, **kwargs)
    _, not_done = futures_wait(futures, timeout=_POOL_TIMEOUT)
    if not_done:
        raise TimeoutError(f"{len(not_done)}/{len(futures)} copies of {task} "
                           f"did not finish within {_POOL_TIMEOUT}s")
    return [future.result() for future in futures]


@pytest.mark.cpu_only
@pytest.mark.skipif(not ENABLE_MULTI_DEVICE, reason="multi-device required")
def test_mpi_session_basic() -> None:
    with _pool_session(4, wait_shutdown=True) as executor:
        results = _submit_sync(executor, task0)
        assert results == [1, 1, 1, 1], results

        results = _submit_sync(executor, task0)
        assert results == [2, 2, 2, 2], results


@pytest.mark.cpu_only
@pytest.mark.skipif(not ENABLE_MULTI_DEVICE, reason="multi-device required")
def test_mpi_pool_session_submit_runs_once_per_worker():
    n_workers = 4
    with _pool_session(n_workers) as executor:
        # Warm the pool so every worker is up before one gets occupied.
        assert sorted(_submit_sync(executor,
                                   worker_rank)) == list(range(n_workers))

        # With one worker busy, the idle workers must not drain its copy.
        busy = executor.mpi_pool.submit(occupy_worker, 3)
        results = _submit_sync(executor, worker_rank)
        busy.result(timeout=_POOL_TIMEOUT)
        assert sorted(results) == list(range(n_workers)), results


@pytest.mark.cpu_only
@pytest.mark.skipif(not ENABLE_MULTI_DEVICE, reason="multi-device required")
def test_mpi_comm_session_submit_runs_once_per_rank():
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    command = [
        "mpirun", "-n", "4", "--allow-run-as-root", "--oversubscribe",
        sys.executable, "_run_mpi_comm_session_pinning.py"
    ]
    stdout = check_output(command, timeout=300, cwd=cur_dir)
    assert "MpiCommSession pinning checks passed" in stdout


@pytest.mark.cpu_only
@pytest.mark.parametrize("outcome", [
    "success", "error", "task_cancel", "unknown", "pending", "cancelled",
    "manager_exit"
])
def test_mpi_comm_reuse_requires_all_ranks_to_finish(
        monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    dispatcher = mpi._Rank0Dispatcher()
    pool = Mock()
    worker = Future()
    pool.submit.return_value = worker
    detach = Mock()
    monkeypatch.setattr(mpi, "_abandon_mpi_pool_threads", detach)
    monkeypatch.setattr(mpi, "ENABLE_MULTI_DEVICE", False)
    monkeypatch.setattr(mpi._utils, "comm", Mock(), raising=False)

    def attach(session: mpi.MpiCommSession) -> None:
        session.mpi_pool = pool
        session._rank0_dispatcher = dispatcher

    monkeypatch.setattr(mpi.MpiCommSession, "_start_mpi_pool", attach)
    session = mpi.MpiCommSession(n_workers=2)
    try:
        leader, peer = session.submit(abs, -1)
        assert leader.result(timeout=2) == 1
        if outcome == "success":
            worker.set_result(1)
        elif outcome in ("error", "task_cancel"):
            task, args, kwargs = (Mock(side_effect=CancelledError()), (),
                                  {}) if outcome == "task_cancel" else (
                                      json.loads, ("{", ), {})
            reply = mpi._run_on_each_rank(task, args, kwargs)
            worker.set_result(pickle.loads(pickle.dumps(reply)))
            expected = CancelledError if outcome == "task_cancel" else json.JSONDecodeError
            assert not peer.cancelled() and isinstance(peer.exception(2),
                                                       expected)
        elif outcome == "unknown":
            error = TypeError("failed to serialize")
            vars(error)["_mpi_rank_returned"] = True
            worker.set_exception(error)
        elif outcome == "cancelled":
            assert worker.cancel()
            assert isinstance(peer.exception(2), CancelledError)
            assert not futures_wait([peer], timeout=0).not_done
        elif outcome == "manager_exit":
            pool._pool.thread.is_alive.return_value = False
            pool._pool = None
            session.shutdown(wait=False)
            with ThreadPoolExecutor(1) as closer:
                try:
                    with pytest.raises(RuntimeError,
                                       match="MPI manager exited"):
                        closer.submit(session.shutdown).result(timeout=2)
                    assert not peer.done()
                finally:
                    session.release_exit_joins()
        # Another borrower can be in the middle of an unrelated enqueue.
        with dispatcher.lock.claim():
            session.abandon()
        with pytest.raises(RuntimeError, match="already shut down"):
            session.submit(abs, -2)
        other = mpi.MpiCommSession(n_workers=2)
        if outcome in ("success", "error", "task_cancel"):
            detach.assert_not_called()
            pool.submit.return_value = Future()
            pool.submit.return_value.set_result(2)
            assert other.submit_sync(abs, -2) == [2, 2]
        else:
            with pytest.raises(RuntimeError, match="already shut down"):
                other.submit(abs, -2)
        other.shutdown()
        pool.shutdown.assert_not_called()
    finally:
        if not worker.done():
            worker.set_result(None)
        dispatcher.executor.shutdown()


@pytest.mark.cpu_only
def test_mpi_pool_session_concurrent_submits_keep_copies_contiguous():
    """Each submission's copies must sit together in the pool's queue.

    The pinning barrier does not tell submissions apart, so interleaved
    copies would let workers of different submissions pass it together.
    """
    queue = []
    entered = threading.Event()
    release = threading.Event()

    def fake_submit(fn, task, *args, **kwargs):
        queue.append(task)
        entered.set()
        assert release.wait(5)
        return Future()

    n_workers = 4
    session = MpiPoolSession.__new__(MpiPoolSession)
    session.n_workers = n_workers
    session.mpi_pool = Mock(submit=fake_submit)
    tasks = [f"task{i}" for i in range(8)]
    contended = threading.Event()
    condition = session._get_submit_lock().condition
    wait = condition.wait

    def observe_wait(timeout=None):
        contended.set()
        return wait(timeout)

    with patch.object(condition, "wait",
                      observe_wait), ThreadPoolExecutor(len(tasks)) as executor:
        submissions = [executor.submit(session.submit, task) for task in tasks]
        try:
            assert entered.wait(3) and contended.wait(3)
        finally:
            release.set()
        for submission in submissions:
            assert len(submission.result(timeout=3)) == n_workers
    session.shutdown()

    runs = [queue[i:i + n_workers] for i in range(0, len(queue), n_workers)]
    assert all(len(set(run)) == 1 for run in runs), queue
    assert sorted(run[0] for run in runs) == tasks


@pytest.mark.cpu_only
def test_mpi_pool_partial_dispatch_never_serializes_a_worker_copy() -> None:
    """A failed second enqueue must keep the first worker out of the barrier."""
    import pickle

    from tensorrt_llm.executor.mpi_session import is_pre_dispatch_failure

    session = MpiPoolSession.__new__(MpiPoolSession)
    session.n_workers = 2
    session.mpi_pool = pool = Mock()
    pool._pool = None
    copies = []

    # Match mpi4py versions where fn is not positional-only.
    def submit(fn, *args, **kwargs):
        if copies:
            raise KeyboardInterrupt("second enqueue")
        copies.append(manager.submit(pickle.dumps, (fn, args, kwargs)))
        return Future()

    pool.submit = submit
    with ThreadPoolExecutor(max_workers=1) as manager:
        with pytest.raises(KeyboardInterrupt, match="second enqueue") as error:
            session.submit(dict, fn=7)
        assert not is_pre_dispatch_failure(error.value)
        with pytest.raises(CancelledError):
            copies[0].result(timeout=2)
        with pytest.raises(RuntimeError, match="already shut down"):
            session.submit(dict)
        pool.shutdown.assert_not_called()
        session.shutdown()
        pool.shutdown.assert_called_once_with(wait=False)


def rendezvous_environment_probe():
    return os.environ.get("MASTER_ADDR"), os.environ.get("MASTER_PORT")


@pytest.mark.cpu_only
@pytest.mark.skipif(not ENABLE_MULTI_DEVICE, reason="multi-device required")
def test_mpi_pool_session_forwards_current_rendezvous(monkeypatch):
    # The MPI launcher may outlive a pool and retain its original environment.
    for address, port in [("127.0.0.1", "33271"), ("localhost", "51003")]:
        monkeypatch.setenv("MASTER_ADDR", address)
        monkeypatch.setenv("MASTER_PORT", port)
        with _pool_session(n_workers=2, wait_shutdown=True) as session:
            assert _submit_sync(session, rendezvous_environment_probe) == [
                (address, port), (address, port)
            ]


_STALE_SPAWN_SCRIPT = """
import json
import os
import sys
from pathlib import Path

from tensorrt_llm.executor import mpi_session
from tensorrt_llm.executor.mpi_session import MpiPoolSession

first, second, first_ws, second_ws, isolated_root = json.loads(sys.argv[2])
mpi_session._FLASHINFER_WORKSPACE_ROOT = isolated_root
read_names = (
    *first,
    "FLASHINFER_WORKSPACE_BASE",
    "TRTLLM_FLASHINFER_WORKSPACE_MANAGED",
)


def spawn_and_read():
    session = MpiPoolSession(n_workers=1)
    try:
        return {
            name: session.submit_sync(os.getenv, name)[0]
            for name in read_names
        }
    finally:
        session.shutdown()


os.environ.update(first)
os.environ["FLASHINFER_WORKSPACE_BASE"] = first_ws
while_set = spawn_and_read()
for name in first:
    del os.environ[name]
del os.environ["FLASHINFER_WORKSPACE_BASE"]
after_unset = spawn_and_read()
os.environ.update(second)
os.environ["FLASHINFER_WORKSPACE_BASE"] = second_ws
after_reset = spawn_and_read()
Path(sys.argv[1]).write_text(json.dumps([while_set, after_unset, after_reset]))
"""


@pytest.mark.cpu_only
@pytest.mark.skipif(not ENABLE_MULTI_DEVICE, reason="multi-device required")
def test_mpi_pool_session_does_not_resurrect_unset_forwarded_env(
        tmp_path: Path) -> None:
    # Exercise all settings in the same three spawns of one MPI runtime.
    settings = {
        "TLLM_TEST_STALE_SPAWN_ENV": ("1", "2"),
        "OVERRIDE_QUANT_ALGO": ("NVFP4_PLUS", "W4A8_MXFP4_MXFP8"),
        "FLASHINFER_CUBIN_DIR": ("/tmp/fi-cubin-first", "/tmp/fi-cubin-second"),
        "CCACHE_REMOTE_STORAGE": ("file:///first", "file:///second"),
        "NVCC_PREPEND_FLAGS": ("-DPRE=1", "-DPRE=2"),
        "NVCC_APPEND_FLAGS": ("-DPOST=1", "-DPOST=2"),
        "NVCC_CCBIN": ("/usr/bin/g++", "/usr/bin/gcc"),
    }
    first = {name: a for name, (a, _) in settings.items()}
    second = {name: b for name, (_, b) in settings.items()}
    first_ws = str(tmp_path / "first-workspace")
    second_ws = str(tmp_path / "second-workspace")
    isolated_root = tmp_path / "isolated-workspaces"
    # A singleton's MPI runtime is forked at the process's first spawn and
    # launches every later worker with that environment, so a fresh process
    # is needed to make the first spawn happen while the variables are set.
    env, _ = split_mpi_env()
    for name in (
            *settings,
            "FLASHINFER_WORKSPACE_BASE",
            "TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS",
            "TRTLLM_FLASHINFER_WORKSPACE_MANAGED",
            "TRTLLM_CACHE_DIR",
    ):
        env.pop(name, None)
    # Keep PMIX_HOSTNAME, which split_mpi_env() drops with the other PMIX_*
    # variables: it only overrides the hostname PMIx uses, and CI sets it on
    # pods whose names are too long for a singleton's MPI_Comm_spawn.
    if "PMIX_HOSTNAME" in os.environ:
        env["PMIX_HOSTNAME"] = os.environ["PMIX_HOSTNAME"]
    worker_env = tmp_path / "worker_env.json"
    check_output(
        [
            sys.executable,
            "-c",
            _STALE_SPAWN_SCRIPT,
            str(worker_env),
            json.dumps([
                first,
                second,
                first_ws,
                second_ws,
                str(isolated_root),
            ]),
        ],
        timeout=300,
        env=env,
    )
    while_set, after_unset, after_reset = json.loads(worker_env.read_text())
    assert while_set == {
        **first,
        "FLASHINFER_WORKSPACE_BASE": first_ws,
        "TRTLLM_FLASHINFER_WORKSPACE_MANAGED": None,
    }
    isolated_ws = after_unset.pop("FLASHINFER_WORKSPACE_BASE")
    assert isolated_ws is not None and Path(isolated_ws).is_dir()
    assert Path(isolated_ws).parent == isolated_root
    assert after_unset == {
        **dict.fromkeys(settings),
        "TRTLLM_FLASHINFER_WORKSPACE_MANAGED": "1",
    }
    assert after_reset == {
        **second,
        "FLASHINFER_WORKSPACE_BASE": second_ws,
        "TRTLLM_FLASHINFER_WORKSPACE_MANAGED": None,
    }


def flashinfer_environment_probe():
    """Return this worker's FlashInfer isolation paths."""
    return (
        os.environ.get("FLASHINFER_WORKSPACE_BASE"),
        os.environ.get("FLASHINFER_CUBIN_DIR"),
    )


@pytest.mark.cpu_only
@pytest.mark.skipif(not ENABLE_MULTI_DEVICE, reason="multi-device required")
@pytest.mark.parametrize("pool_sizes", [(2, ), (1, 1)])
def test_mpi_pool_session_flashinfer_workspace_isolation(
        monkeypatch: pytest.MonkeyPatch, pool_sizes: tuple[int, ...]) -> None:
    # A singleton spawn reuses OpenMPI's already-running DVM once one exists in
    # this process, so a spawned worker's HOME can't be relied on to follow a
    # monkeypatched HOME set here; compare against the real home directory
    # instead.
    monkeypatch.delenv("FLASHINFER_WORKSPACE_BASE", raising=False)
    monkeypatch.delenv("FLASHINFER_CUBIN_DIR", raising=False)
    monkeypatch.delenv("TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS", raising=False)
    monkeypatch.delenv("TRTLLM_FLASHINFER_WORKSPACE_MANAGED", raising=False)
    monkeypatch.delenv("TRTLLM_CACHE_DIR", raising=False)

    # Pools are held open together, so their workers claim slots concurrently.
    with contextlib.ExitStack() as stack:
        sessions = [
            stack.enter_context(
                _pool_session(n_workers=pool_size, wait_shutdown=True))
            for pool_size in pool_sizes
        ]
        worker_envs = [
            worker_env for session in sessions for worker_env in _submit_sync(
                session, flashinfer_environment_probe)
        ]

    workspaces = {workspace for workspace, _ in worker_envs}
    cubin_dirs = {cubin_dir for _, cubin_dir in worker_envs}
    assert None not in workspaces
    assert len(workspaces) == 2
    workspace_root = Path.home() / ".cache" / "tensorrt_llm" / "flashinfer"
    assert all(
        Path(workspace).parent == workspace_root for workspace in workspaces)
    # Unset means FlashInfer derives the artifact cache from each worker's
    # isolated workspace, keeping downloaded compiler inputs per-rank.
    assert cubin_dirs == {None}


@pytest.mark.cpu_only
@pytest.mark.skipif(not ENABLE_MULTI_DEVICE, reason="multi-device required")
@pytest.mark.parametrize("session_kwargs, expected_mpi_info", [
    pytest.param({}, None, id="default"),
    pytest.param({"mpi_info": {
        "oversubscribe": "true"
    }}, {"oversubscribe": "true"},
                 id="caller-info"),
])
def test_mpi_pool_session_spawns_with_caller_mpi_info(
        monkeypatch: pytest.MonkeyPatch, session_kwargs: dict,
        expected_mpi_info: dict[str, str] | None) -> None:
    from tensorrt_llm.executor import mpi_session

    spawns: list[dict[str, object]] = []

    class RecordingPoolExecutor:
        """Records the spawn options of the pool instead of spawning workers."""

        def __init__(self, **kwargs: object) -> None:
            spawns.append(kwargs)

        def shutdown(self, wait: bool = True) -> None:
            pass

    monkeypatch.setattr(mpi_session, "MPIPoolExecutor", RecordingPoolExecutor)

    session = MpiPoolSession(n_workers=2, **session_kwargs)
    session.shutdown()

    (spawn, ) = spawns
    # None leaves mpi4py's default spawn info in place.
    assert spawn.get("mpi_info") == expected_mpi_info


@pytest.mark.cpu_only
def test_mpi_pool_session_sets_comm_when_multi_device_disabled(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from mpi4py import MPI

    from tensorrt_llm.executor import mpi_session

    class FakePoolExecutor:

        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def shutdown(self, wait: bool = True) -> None:
            pass

    orig_start_mpi_pool = MpiPoolSession._start_mpi_pool
    comm_before_start = None

    def checked_start_mpi_pool(self: MpiPoolSession) -> None:
        nonlocal comm_before_start
        comm_before_start = self.get_comm()
        orig_start_mpi_pool(self)

    monkeypatch.setattr(mpi_session, "ENABLE_MULTI_DEVICE", False)
    monkeypatch.setattr(mpi_session, "MPIPoolExecutor", FakePoolExecutor)
    monkeypatch.setattr(MpiPoolSession, "_start_mpi_pool",
                        checked_start_mpi_pool)

    session = MpiPoolSession(n_workers=1)
    try:
        assert comm_before_start is MPI.COMM_WORLD
        assert session.get_comm() is MPI.COMM_WORLD
    finally:
        session.shutdown()


def simple_task(x):
    print(f"** simple_task {x} returns {x * 2}\n", "green")
    res = x * 2
    print(f"simple_task {x} returns {res}")


def run_client(server_addr, values_to_process, hmac_key: bytes):
    """Function to run in a separate process that creates a client and submits tasks"""
    try:
        client = RemoteMpiCommSessionClient(server_addr, hmac_key=hmac_key)

        for val in values_to_process:
            print(f"Client Submitting task for value {val}")
            client.submit(simple_task, val)

        client.shutdown()

    except Exception as e:
        return f"Error in client: {str(e)}"


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "response",
    [[1, 1], RuntimeError("remote task failed"),
     SystemExit(7)],
    ids=["results", "error", "system-exit"])
def test_remote_mpi_submit_sync_response_after_empty_poll(
        monkeypatch: pytest.MonkeyPatch,
        response: list[int] | BaseException) -> None:
    """A response following an empty poll must wake the waiting client."""
    first_empty_poll = threading.Event()
    release_server = threading.Event()
    address: Future[tuple[str, bytes]] = Future()
    empty_poll_at: list[float] = []
    monkeypatch.setattr(RemoteMpiCommSessionClient, "_global_instance", None)

    def send_response() -> None:
        # Each socket is created, used, and closed on its owning thread.
        server = ZeroMqQueue(is_server=True)
        server.socket.setsockopt(zmq.SNDTIMEO, 2000)
        server.socket.setsockopt(zmq.LINGER, 0)
        try:
            address.set_result(server.address)
            request = server.get(timeout=10)
            assert request.sync
            assert request.args == (-1, )
            assert first_empty_poll.wait(10)
            server.put(response)
            assert release_server.wait(10)
        finally:
            server.close()

    with ThreadPoolExecutor(max_workers=1) as executor:
        peer = executor.submit(send_response)
        client = None
        try:
            endpoint, key = address.result(timeout=10)
            client = RemoteMpiCommSessionClient(endpoint, hmac_key=key)
            client.queue.socket.setsockopt(zmq.SNDTIMEO, 2000)
            client.queue.socket.setsockopt(zmq.LINGER, 0)
            poll = client.poll

            def observe_poll() -> object:
                if empty_poll_at and time.monotonic() - empty_poll_at[0] > 10:
                    raise TimeoutError("Client did not receive the response")
                result = poll()
                if not result and not first_empty_poll.is_set():
                    empty_poll_at.append(time.monotonic())
                    first_empty_poll.set()
                return result

            # Observe the real socket poll; do not alter its timeout or result.
            monkeypatch.setattr(client, "poll", observe_poll)
            actual = client.submit_sync(abs, -1)
            elapsed = time.monotonic() - empty_poll_at[0]
        finally:
            release_server.set()
            if client is not None:
                client.queue.close()
            peer.result(timeout=10)

    assert first_empty_poll.is_set()
    assert elapsed < 2, f"Client waited {elapsed:.3f}s after an empty poll"
    if isinstance(response, BaseException):
        assert type(actual) is type(response)
        assert actual.args == response.args
    else:
        assert actual == response


@contextlib.contextmanager
def _remote_mpi_pair_session(monkeypatch: pytest.MonkeyPatch, peer_fn):
    """Run a bounded ZeroMQ PAIR server peer alongside a fresh client."""
    release_server = threading.Event()
    address: Future[tuple[str, bytes]] = Future()
    monkeypatch.setattr(RemoteMpiCommSessionClient, "_global_instance", None)

    def run_peer() -> None:
        server = ZeroMqQueue(is_server=True)
        server.socket.setsockopt(zmq.SNDTIMEO, 2000)
        server.socket.setsockopt(zmq.LINGER, 0)
        try:
            address.set_result(server.address)
            peer_fn(server, release_server)
        finally:
            server.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        peer = executor.submit(run_peer)
        client = None
        try:
            endpoint, key = address.result(timeout=10)
            client = RemoteMpiCommSessionClient(endpoint, hmac_key=key)
            client.queue.socket.setsockopt(zmq.SNDTIMEO, 2000)
            client.queue.socket.setsockopt(zmq.RCVTIMEO, 2000)
            client.queue.socket.setsockopt(zmq.LINGER, 0)
            yield client, executor
        finally:
            release_server.set()
            if client is not None:
                client.queue.close()
            peer.result(timeout=10)


def _bound_client_poll(monkeypatch: pytest.MonkeyPatch,
                       client: RemoteMpiCommSessionClient,
                       seconds: float = 3.0) -> None:
    original_poll = client.poll
    deadline = time.monotonic() + seconds

    def bounded_poll() -> object:
        if time.monotonic() > deadline:
            raise TimeoutError("submit_sync blocked after worker death")
        return original_poll()

    monkeypatch.setattr(client, "poll", bounded_poll)


def _forbid_client_sends(monkeypatch: pytest.MonkeyPatch,
                         client: RemoteMpiCommSessionClient) -> None:
    fail_send = Mock(
        side_effect=AssertionError("unexpected send after worker death"))
    monkeypatch.setattr(client.queue, "put", fail_send)
    monkeypatch.setattr(client.queue, "send_raw", fail_send)


@pytest.mark.cpu_only
def test_remote_mpi_affinity_rejection_and_interrupted_delivery(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.executor.mpi_session import is_pre_dispatch_failure

    monkeypatch.setenv("TLLM_LLMAPI_ZMQ_DEBUG", "1")
    received = threading.Event()

    def receive(server: ZeroMqQueue, release: threading.Event) -> None:
        assert [server.get(timeout=5).args for _ in range(2)] == [(-1, ),
                                                                  (-3, )]
        received.set()
        assert release.wait(5)

    with _remote_mpi_pair_session(monkeypatch, receive) as (client, executor):
        client.submit(abs, -1)
        with pytest.raises(RuntimeError, match="thread safety") as rejected:
            executor.submit(client.submit, abs, -2).result(timeout=2)
        assert is_pre_dispatch_failure(rejected.value)
        send = client.queue.send_raw

        def interrupt(data: bytes) -> None:
            send(data)
            raise KeyboardInterrupt("after send")

        monkeypatch.setattr(client.queue, "send_raw", interrupt)
        with pytest.raises(KeyboardInterrupt) as interrupted:
            client.submit(abs, -3)
        assert not is_pre_dispatch_failure(interrupted.value)
        with pytest.raises(RuntimeError, match="abandoned"):
            client.submit(abs, -4)
        assert received.wait(5)
        assert client.peek_worker_error() is None


@pytest.mark.cpu_only
def test_remote_mpi_submit_sync_raises_on_worker_death(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """submit_sync must raise RemoteWorkerDeath, preserve monitor delivery, and fail fast."""
    from tensorrt_llm.executor.mpi_session import RemoteWorkerDeath

    received_requests: list[object] = []

    def peer(server: ZeroMqQueue, release: threading.Event) -> None:
        received_requests.append(server.get(timeout=10))
        server.put(
            RemoteWorkerDeath.from_exception(
                RuntimeError("rank 0 startup failed")))
        assert release.wait(10)
        assert not server.poll(0.05)

    with _remote_mpi_pair_session(monkeypatch, peer) as (client, _):
        _bound_client_poll(monkeypatch, client)
        expected = "Remote MPI worker died: RuntimeError: rank 0 startup failed"
        with pytest.raises(RuntimeError, match=expected):
            client.submit_sync(abs, -1)
        monitor_error = client.check_worker_error()
        assert isinstance(monitor_error, RuntimeError)
        assert "rank 0 startup failed" in str(monitor_error)
        assert client.check_worker_error() is None
        _forbid_client_sends(monkeypatch, client)
        with pytest.raises(RuntimeError, match=expected):
            client.submit_sync(abs, -1)
        with pytest.raises(RuntimeError, match=expected):
            client.submit(abs, -1)

    assert len(received_requests) == 1


@pytest.mark.cpu_only
def test_remote_mpi_poll_preserves_order_and_nonblocking_monitor(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Deliver earlier replies before later death/decode errors and keep monitor nonblocking."""
    from tensorrt_llm.executor.mpi_session import RemoteWorkerDeath

    # 1. Buffered valid reply is returned before raising a later worker death.
    first_empty_poll = threading.Event()
    messages_sent = threading.Event()

    def reply_then_death(server: ZeroMqQueue, release: threading.Event) -> None:
        request = server.get(timeout=10)
        assert request.sync
        assert first_empty_poll.wait(10)
        server.put([1, 2])
        server.put(
            RemoteWorkerDeath.from_exception(RuntimeError("rank 3 died later")))
        messages_sent.set()
        assert release.wait(10)
        assert not server.poll(0.05)

    with _remote_mpi_pair_session(monkeypatch, reply_then_death) as (client, _):
        original_poll = client.poll
        consumed = False
        initial_deadline = time.monotonic() + 10
        completion_deadline: float | None = None

        def observe_poll() -> object:
            nonlocal consumed, completion_deadline
            if completion_deadline is not None:
                if time.monotonic() > completion_deadline:
                    raise TimeoutError(
                        "submit_sync blocked waiting for buffered reply")
            elif time.monotonic() > initial_deadline:
                raise TimeoutError("submit_sync blocked before initial poll")
            result = original_poll()
            if not result and not consumed:
                first_empty_poll.set()
                assert messages_sent.wait(10)
                wait_until = time.monotonic() + 5
                monitor_error = None
                while monitor_error is None and time.monotonic() < wait_until:
                    monitor_error = client.check_worker_error()
                    if monitor_error is None:
                        time.sleep(0.01)
                assert isinstance(monitor_error, RuntimeError)
                assert "rank 3 died later" in str(monitor_error)
                consumed = True
                completion_deadline = time.monotonic() + 5
            return result

        monkeypatch.setattr(client, "poll", observe_poll)
        assert client.submit_sync(abs, -1) == [1, 2]
        _forbid_client_sends(monkeypatch, client)
        with pytest.raises(
                RuntimeError,
                match="Remote MPI worker died: RuntimeError: rank 3 died later"
        ):
            client.poll()
        with pytest.raises(
                RuntimeError,
                match="Remote MPI worker died: RuntimeError: rank 3 died later"
        ):
            client.submit(abs, -1)

    # 2. Ordinary poll() decodes only one frame so a later decode error does not
    #    overtake an earlier valid reply.
    two_sent = threading.Event()

    def two_frames(server: ZeroMqQueue, release: threading.Event) -> None:
        assert server.get(timeout=10).sync
        server.put([1, 2])
        server.put(["second-frame"])
        two_sent.set()
        assert release.wait(10)

    with _remote_mpi_pair_session(monkeypatch, two_frames) as (client, _):
        client.submit(abs, -1, sync=True)
        assert two_sent.wait(10)
        original_get = client.queue.get
        get_calls = 0

        def fail_on_second_frame() -> object:
            nonlocal get_calls
            get_calls += 1
            if get_calls == 2:
                raise ModuleNotFoundError("unavailable_remote_type")
            return original_get()

        monkeypatch.setattr(client.queue, "get", fail_on_second_frame)
        assert client.poll() == [1, 2]
        assert get_calls == 1
        with pytest.raises(ModuleNotFoundError,
                           match="unavailable_remote_type"):
            client.poll()

    # 3. check_worker_error() stays nonblocking while submit() is paused in send_raw(),
    #    and serialization runs outside _io_lock (allowing reentrant submit and death observation).
    death_sent = threading.Event()
    received_during_send: list[object] = []

    def send_death_before_paused_send(server: ZeroMqQueue,
                                      release: threading.Event) -> None:
        received_during_send.append(server.get(timeout=10))
        server.put(RemoteWorkerDeath.from_exception(
            RuntimeError("rank 6 died")))
        death_sent.set()
        received_during_send.append(server.get(timeout=10))
        assert release.wait(10)
        assert not server.poll(0.05)

    with _remote_mpi_pair_session(monkeypatch,
                                  send_death_before_paused_send) as (client,
                                                                     executor):
        client.submit(abs, -1, sync=True)
        assert death_sent.wait(10)
        wait_until = time.monotonic() + 5
        while not client.queue.poll(0.05):
            assert time.monotonic() < wait_until
        original_send_raw = client.queue.send_raw
        monitor_busy_result: list[object] = []

        def paused_send_raw(data: bytes) -> None:
            monitor_future = executor.submit(client.check_worker_error)
            monitor_busy_result.append(monitor_future.result(timeout=5))
            original_send_raw(data)

        monkeypatch.setattr(client.queue, "send_raw", paused_send_raw)

        class _ReentrantArg:

            def __reduce__(self):
                # Serialization must run outside _io_lock so reentrant submit does not
                # self-deadlock and check_worker_error() can observe a queued death.
                assert not client._io_lock.locked()
                client.submit(abs, -2)
                observed = client.check_worker_error()
                assert isinstance(observed, RuntimeError)
                assert "rank 6 died" in str(observed)
                return (int, (0, ))

        with pytest.raises(
                RuntimeError,
                match="Remote MPI worker died: RuntimeError: rank 6 died"):
            client.submit(abs, _ReentrantArg())
        assert monitor_busy_result == [None]
        assert client.check_worker_error() is None
    assert len(received_during_send) == 2


@pytest.mark.cpu_only
def test_remote_mpi_poll_and_check_worker_error_serialize_single_death(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct poll() and concurrent check_worker_error() must serialize on one death frame."""
    from tensorrt_llm.executor.mpi_session import RemoteWorkerDeath

    death_sent = threading.Event()
    received_requests: list[object] = []

    def send_single_death(server: ZeroMqQueue,
                          release: threading.Event) -> None:
        received_requests.append(server.get(timeout=10))
        server.put(RemoteWorkerDeath.from_exception(
            RuntimeError("rank 5 died")))
        death_sent.set()
        assert release.wait(10)
        assert not server.poll(0.05)

    with _remote_mpi_pair_session(monkeypatch,
                                  send_single_death) as (client, executor):
        client.submit(abs, -1, sync=True)
        assert death_sent.wait(10)
        wait_until = time.monotonic() + 5
        while not client.queue.poll(0.05):
            assert time.monotonic() < wait_until

        original_queue_poll = client.queue.poll
        monitor_started = threading.Event()
        monitor_done = threading.Event()
        monitor_first_result: list[object] = []
        interleaved = False

        def run_monitor() -> None:
            monitor_started.set()
            try:
                monitor_first_result.append(client.check_worker_error())
            finally:
                monitor_done.set()

        def racing_queue_poll(timeout: float) -> bool:
            nonlocal interleaved
            ready = original_queue_poll(timeout)
            if ready and not interleaved:
                interleaved = True
                # Force the monitor call to execute while poll() is between
                # queue.poll() and queue.get(); without mutual exclusion the
                # monitor steals the sole frame and poll()'s get() blocks.
                executor.submit(run_monitor)
                assert monitor_started.wait(5)
                assert monitor_done.wait(5)
            return ready

        monkeypatch.setattr(client.queue, "poll", racing_queue_poll)
        expected = "Remote MPI worker died: RuntimeError: rank 5 died"
        with pytest.raises(RuntimeError, match=expected):
            client.poll()
        assert monitor_first_result == [None]
        monitor_error = client.check_worker_error()
        assert isinstance(monitor_error, RuntimeError)
        assert "rank 5 died" in str(monitor_error)
        assert client.check_worker_error() is None
        _forbid_client_sends(monkeypatch, client)
        with pytest.raises(RuntimeError, match=expected):
            client.submit(abs, -1)

    assert len(received_requests) == 1


@pytest.mark.cpu_only
def test_remote_mpi_submit_after_check_worker_error_raises(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Once check_worker_error consumes RemoteWorkerDeath, later submits must fail fast."""
    from tensorrt_llm.executor.mpi_session import RemoteWorkerDeath

    death_reported = threading.Event()
    trailing_sent = threading.Event()

    def send_death(server: ZeroMqQueue, release: threading.Event) -> None:
        server.put(
            RemoteWorkerDeath.from_exception(RuntimeError("rank 1 crashed")))
        assert death_reported.wait(10)
        server.put("SHUTDOWN_ACK")
        trailing_sent.set()
        assert release.wait(10)
        assert not server.poll(0.05)

    with _remote_mpi_pair_session(monkeypatch, send_death) as (client, _):
        deadline = time.monotonic() + 10
        error = None
        while error is None and time.monotonic() < deadline:
            error = client.peek_worker_error()
            if error is None:
                time.sleep(0.01)
        assert isinstance(error, RuntimeError)
        assert "rank 1 crashed" in str(error)
        assert str(client.peek_worker_error()) == str(error)
        assert str(client.check_worker_error()) == str(error)
        assert client.check_worker_error() is None
        assert str(client.peek_worker_error()) == str(error)
        death_reported.set()
        assert trailing_sent.wait(10)
        wait_until = time.monotonic() + 5
        while not client.queue.poll(0.05):
            assert time.monotonic() < wait_until
        assert client.check_worker_error() is None
        expected = "Remote MPI worker died: RuntimeError: rank 1 crashed"
        with pytest.raises(RuntimeError, match=expected):
            client.poll()
        _forbid_client_sends(monkeypatch, client)
        _bound_client_poll(monkeypatch, client)
        with pytest.raises(RuntimeError, match=expected):
            client.submit_sync(abs, -1)
        with pytest.raises(RuntimeError, match=expected):
            client.submit(abs, -1)


@pytest.mark.cpu_only
def test_remote_mpi_singleton_init_serializes_first_construction(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Concurrent first construction must serialize on _global_instance_lock and init once."""
    from tensorrt_llm.executor.mpi_session import RemoteWorkerDeath

    second_progressed = threading.Event()
    contended = threading.Event()
    second_done = threading.Event()
    init_entered = threading.Event()
    release_init = threading.Event()
    init_calls = 0
    original_zmq_init = ZeroMqQueue.__init__

    class _ObservingLock:

        def __init__(self) -> None:
            self._lock = threading.Lock()

        def __enter__(self) -> None:
            if not self._lock.acquire(blocking=False):
                contended.set()
                second_progressed.set()
                self._lock.acquire()

        def __exit__(self, *exc: object) -> None:
            self._lock.release()

    def paused_first_queue_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        if init_calls == 1:
            init_entered.set()
            assert release_init.wait(5)
        return original_zmq_init(self, *args, **kwargs)

    monkeypatch.setattr(RemoteMpiCommSessionClient, "_global_instance", None)
    monkeypatch.setattr(RemoteMpiCommSessionClient, "_global_instance_lock",
                        _ObservingLock())
    monkeypatch.setattr(ZeroMqQueue, "__init__", paused_first_queue_init)
    endpoint, key = "tcp://127.0.0.1:1", b"k" * 32

    def construct_second() -> RemoteMpiCommSessionClient:
        client = RemoteMpiCommSessionClient(endpoint, key)
        second_done.set()
        second_progressed.set()
        return client

    with ThreadPoolExecutor(max_workers=2) as pool:
        first_client = None
        try:
            first_fut = pool.submit(RemoteMpiCommSessionClient, endpoint, key)
            assert init_entered.wait(5)
            second_fut = pool.submit(construct_second)
            assert second_progressed.wait(5)
            assert contended.is_set()
            assert not second_done.is_set()
            release_init.set()
            first_client = first_fut.result(timeout=5)
            second_client = second_fut.result(timeout=5)
            assert first_client is second_client
            assert init_calls == 1

            # A subsequent construction must keep the recorded death and I/O lock.
            recorded = RemoteWorkerDeath.from_exception(
                RuntimeError("rank 4 crashed"))
            original_lock = first_client._io_lock
            first_client._record_worker_death_locked(recorded)
            reused = RemoteMpiCommSessionClient(endpoint, key)
            assert reused is first_client
            assert reused._io_lock is original_lock
            assert reused._worker_death is recorded
        finally:
            release_init.set()
            if first_client is not None:
                first_client.queue.close()


@pytest.mark.cpu_only
def test_remote_mpi_submit_sync_unblocks_after_check_worker_error(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """An in-flight submit_sync must abort if check_worker_error consumes RemoteWorkerDeath."""
    from tensorrt_llm.executor.mpi_session import RemoteWorkerDeath

    first_empty_poll = threading.Event()
    death_sent = threading.Event()

    def send_death(server: ZeroMqQueue, release: threading.Event) -> None:
        assert server.get(timeout=10).sync
        assert first_empty_poll.wait(10)
        server.put(
            RemoteWorkerDeath.from_exception(RuntimeError("rank 2 crashed")))
        death_sent.set()
        assert release.wait(10)

    with _remote_mpi_pair_session(monkeypatch, send_death) as (client, _):
        original_poll = client.poll
        consumed = False
        initial_deadline = time.monotonic() + 10
        completion_deadline: float | None = None

        def observe_poll() -> object:
            nonlocal consumed, completion_deadline
            if completion_deadline is not None:
                if time.monotonic() > completion_deadline:
                    raise TimeoutError("submit_sync blocked after worker death")
            elif time.monotonic() > initial_deadline:
                raise TimeoutError("submit_sync blocked before initial poll")
            result = original_poll()
            if not result and not consumed:
                first_empty_poll.set()
                assert death_sent.wait(10)
                wait_until = time.monotonic() + 10
                error = None
                while error is None and time.monotonic() < wait_until:
                    error = client.check_worker_error()
                    if error is None:
                        time.sleep(0.01)
                assert isinstance(error, RuntimeError)
                consumed = True
                completion_deadline = time.monotonic() + 5
            return result

        monkeypatch.setattr(client, "poll", observe_poll)
        with pytest.raises(
                RuntimeError,
                match="Remote MPI worker died: RuntimeError: rank 2 crashed"):
            client.submit_sync(abs, -1)


@pytest.mark.cpu_only
def test_lightweight_stop_helper_queue_compatibility() -> None:
    """The standalone sender must receive an ACK through the production queue."""
    server = ZeroMqQueue(is_server=True, socket_type=zmq.PAIR)
    server.socket.setsockopt(zmq.LINGER, 0)
    server.socket.setsockopt(zmq.SNDTIMEO, 5000)
    try:
        endpoint, key = server.address
        with subprocess.Popen(
                _stop_helper_command(5.0, 1),
                env=_stop_helper_environment(endpoint, key),
                stdout=PIPE,
                stderr=PIPE,
                text=True,
        ) as process:
            try:
                assert server.poll(5), "The helper did not send a stop request"
                assert server.get(timeout=5) is None
                server.put(RemoteMpiCommSessionServer.SHUTDOWN_ACK)
                stdout, stderr = process.communicate(timeout=10)
                assert process.returncode == 0, stdout + stderr
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=5)
    finally:
        server.close()


@pytest.fixture
def _stop_credential_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the standalone helper with isolated canonical key and cache state."""
    from tensorrt_llm.executor import utils as executor_utils

    monkeypatch.setattr(executor_utils, "_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY",
                        None)
    monkeypatch.delenv(executor_utils.LlmLauncherEnvs.
                       TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY.value,
                       raising=False)
    spec = importlib.util.spec_from_file_location("stop_credential_test",
                                                  _STOP_HELPER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.cpu_only
@pytest.mark.parametrize(("key", "expected"), [
    pytest.param("ab" * 32, b"\xab" * 32, id="lowercase"),
    pytest.param("AB" * 32, b"\xab" * 32, id="uppercase"),
    pytest.param("", None, id="empty"),
    pytest.param("ab" * 31, None, id="short"),
    pytest.param("ab" * 33, None, id="long"),
    pytest.param("ab" * 31 + " \t", None, id="whitespace"),
    pytest.param("ab" * 32 + "\n", None, id="newline"),
    pytest.param("gg" * 32, None, id="nonhex"),
])
def test_lightweight_stop_key_matches_canonical_validation(
        _stop_credential_module: ModuleType, monkeypatch: pytest.MonkeyPatch,
        key: str, expected: bytes | None) -> None:
    """Match real key validation and consume the canonical enum's environment."""
    from tensorrt_llm.executor import utils as executor_utils

    env_name = executor_utils.LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY.value
    if expected is None:
        with pytest.raises(ValueError):
            executor_utils._normalize_spawn_proxy_process_ipc_hmac_key(key)
    else:
        assert executor_utils._normalize_spawn_proxy_process_ipc_hmac_key(
            key) == expected
    for consume in (executor_utils.get_spawn_proxy_process_ipc_hmac_key_env,
                    _stop_credential_module._consume_hmac_key):
        monkeypatch.setenv(env_name, key)
        if expected is None:
            with pytest.raises(ValueError):
                consume()
        else:
            assert consume() == expected
        assert env_name not in os.environ
    assert executor_utils._SPAWN_PROXY_PROCESS_IPC_HMAC_KEY == expected


@pytest.mark.cpu_only
def test_lightweight_stop_key_is_one_shot_unlike_canonical_cache(
        _stop_credential_module: ModuleType,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the helper's one-shot key and missing-key exception intentional."""
    from tensorrt_llm.executor import utils as executor_utils

    env_name = executor_utils.LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY.value
    with pytest.raises(RuntimeError, match="HMAC encryption is required"):
        executor_utils.get_spawn_proxy_process_ipc_hmac_key_env()
    with pytest.raises(KeyError):
        _stop_credential_module._consume_hmac_key()
    monkeypatch.setenv(env_name, "ab" * 32)
    assert executor_utils.get_spawn_proxy_process_ipc_hmac_key_env(
    ) == b"\xab" * 32
    assert env_name not in os.environ
    assert executor_utils.get_spawn_proxy_process_ipc_hmac_key_env(
    ) == b"\xab" * 32
    monkeypatch.setenv(env_name, "ab" * 32)
    assert _stop_credential_module._consume_hmac_key() == b"\xab" * 32
    assert env_name not in os.environ
    with pytest.raises(KeyError):
        _stop_credential_module._consume_hmac_key()


@pytest.mark.cpu_only
@pytest.mark.skipif(sys.platform != "linux",
                    reason="requires Linux libc getenv")
@pytest.mark.parametrize("key", ["ab" * 32, "bad-\u00e9-value"],
                         ids=["valid", "invalid-nonascii"])
def test_lightweight_stop_key_matches_canonical_libc_scrub(
        _stop_credential_module: ModuleType, monkeypatch: pytest.MonkeyPatch,
        key: str) -> None:
    """Both consumers erase real libc bytes, including rejected multibyte keys."""
    from tensorrt_llm.executor import utils as executor_utils

    env_name = executor_utils.LlmLauncherEnvs.TLLM_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY.value
    key_bytes = os.fsencode(key)
    libc = ctypes.CDLL(None)
    libc.getenv.argtypes = [ctypes.c_char_p]
    libc.getenv.restype = ctypes.c_void_p
    for consume in (executor_utils.get_spawn_proxy_process_ipc_hmac_key_env,
                    _stop_credential_module._consume_hmac_key):
        monkeypatch.setenv(env_name, key)
        value_ptr = libc.getenv(os.fsencode(env_name))
        assert value_ptr
        assert ctypes.string_at(value_ptr, len(key_bytes)) == key_bytes
        if key == "ab" * 32:
            assert consume() == b"\xab" * 32
        else:
            with pytest.raises(ValueError):
                consume()
        assert env_name not in os.environ
        assert ctypes.string_at(value_ptr,
                                len(key_bytes)) == b"\0" * len(key_bytes)


@pytest.mark.cpu_only
@pytest.mark.parametrize("task_type", [
    "submit", "submit_sync", "flashinfer_workspace",
    "flashinfer_temporary_cleanup", "task_kwargs", "client_sys_path",
    "client_relative_sys_path", "client_empty_sys_path"
])
def test_remote_mpi_session(
    task_type: Literal["submit", "submit_sync", "flashinfer_workspace",
                       "flashinfer_temporary_cleanup", "task_kwargs",
                       "client_sys_path", "client_relative_sys_path",
                       "client_empty_sys_path"],
    tmp_path: Path,
) -> None:
    """Test RemoteMpiPoolSessionClient and RemoteMpiPoolSessionServer interaction"""
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    test_file = os.path.join(cur_dir, "_test_remote_mpi_session.sh")
    assert os.path.exists(test_file), f"Test file {test_file} does not exist"
    command = ["bash", test_file, task_type]
    print(' '.join(command))
    env = os.environ.copy()
    if task_type in ("client_sys_path", "client_relative_sys_path",
                     "client_empty_sys_path"):
        env.pop("PYTHONPATH", None)
    if task_type == "flashinfer_workspace":
        env["HOME"] = str(tmp_path)
        env.pop("FLASHINFER_WORKSPACE_BASE", None)
        env.pop("FLASHINFER_CUBIN_DIR", None)
        env.pop("TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS", None)
    elif task_type == "flashinfer_temporary_cleanup":
        invalid_home = tmp_path / "home-file"
        invalid_home.touch()
        env["HOME"] = str(invalid_home)
        env["TMPDIR"] = str(tmp_path)
        # trtllm-llmapi-launch otherwise puts its IPC socket under TMPDIR, and
        # tmp_path can exceed the 107-byte limit on a Unix socket path.
        env["TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR"] = (
            f"ipc://{tempfile.gettempdir()}/rpc_test_{uuid.uuid4()}")

    print(check_output(command, timeout=120, stderr=PIPE, env=env, cwd=cur_dir))

    if task_type == "flashinfer_temporary_cleanup":
        assert not list(tmp_path.glob("trtllm-flashinfer-rank-*"))


@pytest.mark.cpu_only
def test_remote_mpi_submit_resolves_client_sys_path(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    absolute = str(tmp_path / "existing" / ".." / "absolute")
    paths = [absolute, "plugins", "", "./plugins"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", paths.copy())
    client = object.__new__(RemoteMpiCommSessionClient)
    client._is_shutdown = False
    client.addr = "unused"
    client._io_lock = threading.Lock()
    client.queue = Mock()
    client.queue._prepare_data.return_value = b"prepared-frame"

    client.submit(dict)

    request = client.queue._prepare_data.call_args.args[0]
    client.queue.send_raw.assert_called_once_with(b"prepared-frame")
    assert request.sys_path == (absolute, str(tmp_path / "plugins"),
                                str(tmp_path), str(tmp_path / "plugins"))
    assert sys.path == paths


@pytest.mark.cpu_only
def test_remote_task_wrapper_preserves_paths_and_kwargs(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from tensorrt_llm.executor import mpi_session

    existing = str(tmp_path / "existing")
    additional = str(tmp_path / "additional")
    monkeypatch.setattr(sys, "path", [existing])
    monkeypatch.setattr(mpi_session, "mpi_rank", lambda: 0)
    monkeypatch.setattr(mpi_session, "mpi_world_size", lambda: 1)

    result = RemoteMpiCommSessionServer.task_wrapper(
        (existing, additional, additional, "relative", ""),
        dict,
        client_sys_path="task-owned value",
        task="another task-owned value")

    assert sys.path == [existing, additional]
    assert result == {
        "client_sys_path": "task-owned value",
        "task": "another task-owned value"
    }


def task1():
    non_mpi_env, mpi_env = split_mpi_env()
    assert non_mpi_env
    assert mpi_env


@pytest.mark.cpu_only
def test_split_mpi_env():
    with _pool_session(n_workers=4) as session:
        _submit_sync(session, task1)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "task_script", ["_run_mpi_comm_task.py", "_run_multi_mpi_comm_tasks.py"])
def test_llmapi_launch_multiple_tasks(task_script: str):
    """
    Test that the trtllm-llmapi-launch can run multiple tasks.
    """
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    test_file = os.path.join(cur_dir, task_script)
    assert os.path.exists(test_file), f"Test file {test_file} does not exist"
    command = [
        "mpirun", "-n", "2", "--allow-run-as-root", "trtllm-llmapi-launch",
        "python3", test_file
    ]
    print(' '.join(command))

    print(check_output(command, timeout=300, stderr=PIPE, cwd=cur_dir))


_LAUNCHER = (Path(__file__).parents[3] / "tensorrt_llm" / "llmapi" /
             "trtllm-llmapi-launch")

# Variables that would steer the launcher's workspace setup; each launcher test
# starts from an environment without them and adds back only what it exercises.
_LAUNCHER_ENV_SCRUB = (
    "SLURM_NTASKS",
    "SLURM_PROCID",
    "OMPI_COMM_WORLD_SIZE",
    "OMPI_COMM_WORLD_RANK",
    "PMI_SIZE",
    "PMI_ID",
    "FLASHINFER_WORKSPACE_BASE",
    "FLASHINFER_CUBIN_DIR",
    "TRTLLM_FLASHINFER_WORKSPACE_MANAGED",
    "TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS",
    "TRTLLM_CACHE_DIR",
)


def _launcher_env(tmp_path: Path, home: str) -> dict:
    """Environment for a rank-0 launcher-managed run of ``trtllm-llmapi-launch``.

    ``python3`` and ``openssl`` are stubbed so the launcher can hand out an IPC
    address and an HMAC key without importing tensorrt_llm. Stdlib-only
    ``python3 -S`` calls, including the process guard, use the test interpreter
    so launcher registration and cleanup retain their normal behavior.
    """
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir(exist_ok=True)
    python_stub = stub_bin / "python3"
    stop_fifo = tmp_path / "launcher-stop"
    os.mkfifo(stop_fifo)
    python_stub.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = \"-S\" ]; then\n"
        f"    exec {shlex.quote(sys.executable)} \"$@\"\n"
        "elif [ \"$1\" = \"-c\" ]; then\n"
        "    echo ipc:///tmp/trtllm-pmi-workspace-test\n"
        "elif [ \"${1##*/}\" = \"_llmapi_mpi_stop.py\" ]; then\n"
        "    echo stop > \"$LAUNCHER_TEST_STOP_FIFO\"\n"
        "elif [ \"$1\" = \"-m\" ]; then\n"
        "    if [ \"$4\" = \"stop\" ]; then\n"
        "        echo stop > \"$LAUNCHER_TEST_STOP_FIFO\"\n"
        "    else\n"
        "        read message < \"$LAUNCHER_TEST_STOP_FIFO\"\n"
        "    fi\n"
        "fi\n")
    python_stub.chmod(0o755)
    openssl_stub = stub_bin / "openssl"
    openssl_stub.write_text("#!/bin/sh\nprintf '%064d\\n' 0\n")
    openssl_stub.chmod(0o755)

    env = os.environ.copy()
    for name in _LAUNCHER_ENV_SCRUB:
        env.pop(name, None)
    env["PMI_RANK"] = "0"
    env["LAUNCHER_TEST_STOP_FIFO"] = str(stop_fifo)
    env["HOME"] = home
    env["PATH"] = f"{stub_bin}{os.pathsep}{env['PATH']}"
    return env


def _run_launcher_env(env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(  # nosec B603
        ["bash", str(_LAUNCHER), "/usr/bin/env"],
        check=True,
        capture_output=True,
        env=env,
        text=True,
        timeout=10,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("with_pmi_rank", [True, False])
def test_llmapi_launch_isolates_single_rank(tmp_path: Path,
                                            with_pmi_rank: bool) -> None:
    home = tmp_path / "home"
    home.mkdir()
    env = _launcher_env(tmp_path, str(home))
    if not with_pmi_rank:
        env.pop("PMI_RANK")

    result = _run_launcher_env(env)

    workspace = home / ".cache" / "tensorrt_llm" / "flashinfer" / "rank-0"
    assert f"FLASHINFER_WORKSPACE_BASE={workspace}" in result.stdout
    assert "TRTLLM_FLASHINFER_WORKSPACE_MANAGED=1" in result.stdout
    # The artifact cache must follow the per-rank workspace, so the launcher
    # must not pin FLASHINFER_CUBIN_DIR to a shared directory.
    assert "FLASHINFER_CUBIN_DIR=" not in result.stdout


@pytest.mark.cpu_only
@pytest.mark.parametrize("unified_cache", [False, True])
def test_llmapi_launch_single_rank_opt_out(tmp_path: Path,
                                           unified_cache: bool) -> None:
    home = tmp_path / "home"
    home.mkdir()
    env = _launcher_env(tmp_path, str(home))
    env.pop("PMI_RANK")
    env["TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS"] = "0"
    expected_workspaces = []
    if unified_cache:
        env["TRTLLM_CACHE_DIR"] = "~/unified"
        expected_workspaces = [
            f"FLASHINFER_WORKSPACE_BASE={home / 'unified' / 'flashinfer'}"
        ]

    result = _run_launcher_env(env)

    stdout_lines = result.stdout.splitlines()
    assert [
        line for line in stdout_lines
        if line.startswith("FLASHINFER_WORKSPACE_BASE=")
    ] == expected_workspaces
    assert not any(
        line.startswith("TRTLLM_FLASHINFER_WORKSPACE_MANAGED=")
        for line in stdout_lines)


@pytest.mark.cpu_only
def test_llmapi_launch_preserves_explicit_cubin_dir(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    shared = tmp_path / "shared-cubins"
    env = _launcher_env(tmp_path, str(home))
    env["FLASHINFER_CUBIN_DIR"] = str(shared)

    result = _run_launcher_env(env)

    workspace = home / ".cache" / "tensorrt_llm" / "flashinfer" / "rank-0"
    assert f"FLASHINFER_WORKSPACE_BASE={workspace}" in result.stdout
    lines = [
        line for line in result.stdout.splitlines()
        if line.startswith("FLASHINFER_CUBIN_DIR=")
    ]
    assert lines == [f"FLASHINFER_CUBIN_DIR={shared}"]


@pytest.mark.cpu_only
def test_llmapi_launch_temporary_fallback_leaves_cubin_dir_unset(
        tmp_path: Path) -> None:
    # A regular file as HOME makes the persistent workspace root impossible to
    # create, which sends the launcher down the temporary-workspace fallback.
    invalid_home = tmp_path / "home-file"
    invalid_home.touch()
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    env = _launcher_env(tmp_path, str(invalid_home))
    env["TMPDIR"] = str(tmpdir)

    result = _run_launcher_env(env)

    prefix = f"FLASHINFER_WORKSPACE_BASE={tmpdir}/trtllm-flashinfer-rank-0."
    assert any(line.startswith(prefix)
               for line in result.stdout.splitlines()), result.stdout
    assert "TRTLLM_FLASHINFER_WORKSPACE_MANAGED=1" in result.stdout
    assert "FLASHINFER_CUBIN_DIR=" not in result.stdout
    assert "temporary FlashInfer JIT workspace" in result.stderr
    # The fallback workspace, artifacts included, is removed at exit.
    assert list(tmpdir.iterdir()) == []


@pytest.mark.cpu_only
def test_llmapi_launch_respects_unified_cache_root(tmp_path: Path) -> None:
    cache_root = tmp_path / "home" / "unified"
    env = _launcher_env(tmp_path, str(tmp_path / "home"))
    env["TRTLLM_CACHE_DIR"] = "~/unified"
    env["FLASHINFER_WORKSPACE_BASE"] = str(cache_root / "flashinfer")

    result = _run_launcher_env(env)

    workspace = cache_root / "flashinfer" / "rank-0"
    assert f"FLASHINFER_WORKSPACE_BASE={workspace}" in result.stdout
    assert "TRTLLM_FLASHINFER_WORKSPACE_MANAGED=1" in result.stdout
    assert "better cache reuse" in result.stderr


@pytest.mark.cpu_only
def test_llmapi_launch_matches_bootstrap_expansion_with_trailing_home(
        tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    cache_root = home / "unified"
    env = _launcher_env(tmp_path, f"{home}{os.sep}")
    env["TRTLLM_CACHE_DIR"] = "~/unified"
    env["FLASHINFER_WORKSPACE_BASE"] = str(cache_root / "flashinfer")

    result = _run_launcher_env(env)

    workspace = cache_root / "flashinfer" / "rank-0"
    assert f"FLASHINFER_WORKSPACE_BASE={workspace}" in result.stdout
    assert "TRTLLM_FLASHINFER_WORKSPACE_MANAGED=1" in result.stdout


@pytest.mark.cpu_only
def test_llmapi_launch_aborts_when_no_workspace_is_available(
        tmp_path: Path) -> None:
    env = os.environ.copy()
    for name in _LAUNCHER_ENV_SCRUB:
        env.pop(name, None)
    env["PMI_RANK"] = "0"
    env["HOME"] = ""
    env["TMPDIR"] = str(tmp_path / "missing")

    result = subprocess.run(  # nosec B603
        ["/bin/bash", str(_LAUNCHER), "/usr/bin/true"],
        check=False,
        capture_output=True,
        env=env,
        text=True,
        timeout=10,
    )

    assert result.returncode == 1
    assert (
        "Failed to create a temporary FlashInfer JIT workspace; aborting launch"
        in result.stderr)


# ---- wait_shutdown: shutdown blocks until worker processes actually exit ----


def _wait_workers_exit(identities, timeout: float) -> None:
    """Call the unbound method on an inert stand-in (no MPI spawn).

    ``_wait_workers_exit`` only reads ``self._worker_identities``; a real
    ``MpiPoolSession`` shell would trigger the base class's abort machinery
    at garbage collection.
    """
    import types

    stand_in = types.SimpleNamespace(_worker_identities=identities)
    MpiPoolSession._wait_workers_exit(stand_in, timeout=timeout)


def test_process_start_time_live_and_gone():
    from tensorrt_llm.executor.mpi_session import _process_start_time

    assert _process_start_time(os.getpid()) is not None
    child = Popen(["true"])  # nosec B603, B607
    child.wait()
    assert _process_start_time(child.pid) is None  # reaped: /proc entry gone


@pytest.mark.cpu_only
@pytest.mark.skipif(not hasattr(os, "pidfd_open")
                    or not hasattr(signal, "pidfd_send_signal"),
                    reason="requires pidfd support")
def test_terminate_pool_workers_checks_start_time() -> None:
    from tensorrt_llm.executor.mpi_session import (_process_start_time,
                                                   _terminate_pool_workers)

    child = Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                  stdin=PIPE)
    try:
        start = _process_start_time(child.pid)
        assert start is not None
        # poll() alone can race signal delivery.
        with patch.object(signal, "pidfd_send_signal") as send:
            _terminate_pool_workers(((child.pid, b"stale"), ))
            send.assert_not_called()
        assert child.poll() is None
        _terminate_pool_workers(((child.pid, start), ))
        assert child.wait(timeout=5) == -signal.SIGKILL
    finally:
        child.kill()
        child.communicate()


@pytest.mark.cpu_only
def test_worker_identity_requires_matching_pid_domain() -> None:
    from tensorrt_llm.executor.mpi_session import _pid_domain, _worker_identity

    domain = _pid_domain()
    assert domain is not None
    boot_id, namespace = domain
    assert _worker_identity(domain)[1] is not None
    assert _worker_identity((boot_id, namespace + 1))[1] is None
    assert _worker_identity((b"other boot", namespace))[1] is None


def test_wait_workers_exit_returns_once_workers_are_gone():
    from tensorrt_llm.executor.mpi_session import _process_start_time

    child = Popen(["true"])  # nosec B603, B607
    identity = (child.pid, _process_start_time(child.pid))
    child.wait()
    # Dead worker -> returns immediately; a None start_time is skipped
    # (identity collection failed for that worker: nothing to wait on).
    _wait_workers_exit((identity, (os.getpid(), None)), timeout=5.0)


def test_wait_workers_exit_bounded_by_timeout_on_live_worker():
    import time as _time

    from tensorrt_llm.executor.mpi_session import _process_start_time

    me = (os.getpid(), _process_start_time(os.getpid()))
    t0 = _time.monotonic()
    _wait_workers_exit((me, ), timeout=0.2)  # this process will not exit
    waited = _time.monotonic() - t0
    assert 0.2 <= waited < 2.0  # bounded: a wedged worker cannot hang teardown


def _collect_identities(monkeypatch,
                        results,
                        terminate=None,
                        pending=0,
                        n_workers=2,
                        observed_timeouts=None):
    """Drive _collect_worker_identities on an inert stand-in (no MPI spawn)."""
    import types
    from concurrent.futures import Future

    futs = []
    for r in results:
        f = Future()
        f.set_result(r)
        futs.append(f)
    never = [Future() for _ in range(pending)]  # never resolve

    from tensorrt_llm.executor import mpi_session as m

    def _fake_wait(fs, timeout):
        if observed_timeouts is not None:
            observed_timeouts.append(timeout)
        return futs, never

    monkeypatch.setattr(m, "futures_wait", _fake_wait)
    monkeypatch.setattr(m, "_terminate_pool_workers",
                        terminate if terminate is not None else Mock())
    it = iter(futs + never)
    stand_in = MpiPoolSession.__new__(MpiPoolSession)
    stand_in.n_workers = n_workers
    stand_in.mpi_pool = types.SimpleNamespace(
        submit=lambda *args, **kwargs: next(it),
        shutdown=lambda wait=True: None,
    )
    return MpiPoolSession._collect_worker_identities(stand_in)


def test_identity_collection_complete_returns_identities(monkeypatch):
    from tensorrt_llm.executor.mpi_session import _process_start_time

    me = (os.getpid(), _process_start_time(os.getpid()))
    other = (1, b"1")  # pid 1: exists but start_time won't match -> unique pid
    terminate = Mock()
    ids = _collect_identities(monkeypatch, [me, other], terminate=terminate)
    assert set(ids) == {me, other}
    terminate.assert_not_called()


def test_identity_collection_fails_closed_on_timeout(monkeypatch):
    # A pending barrier task means the pool cannot honor wait_shutdown:
    # the session must be torn down and rejected, NOT handed out with the
    # contract silently downgraded (review requirement).
    import pytest as _pytest

    from tensorrt_llm.executor.mpi_session import _process_start_time

    me = (os.getpid(), _process_start_time(os.getpid()))
    terminate = Mock()
    with _pytest.raises(RuntimeError, match="incomplete"):
        _collect_identities(monkeypatch, [me], pending=1, terminate=terminate)
    terminate.assert_called_once_with((me, ))


def test_identity_collection_fails_closed_on_duplicate_pids(monkeypatch):
    import pytest as _pytest

    from tensorrt_llm.executor.mpi_session import _process_start_time

    me = (os.getpid(), _process_start_time(os.getpid()))
    terminate = Mock()
    with _pytest.raises(RuntimeError, match="incomplete"):
        _collect_identities(monkeypatch, [me, me], terminate=terminate)
    terminate.assert_called_once_with((me, me))


def test_identity_collection_uses_configured_timeout(monkeypatch):
    from tensorrt_llm.executor.mpi_session import _process_start_time

    monkeypatch.setenv("TRTLLM_MPI_IDENTITY_TIMEOUT", "123.5")
    observed_timeouts = []
    me = (os.getpid(), _process_start_time(os.getpid()))
    _collect_identities(monkeypatch, [me],
                        n_workers=1,
                        observed_timeouts=observed_timeouts)
    assert observed_timeouts == [123.5]


def test_identity_timeout_covers_worker_bootstrap(monkeypatch):
    # The deadline bounds spawn + `import tensorrt_llm`, not barrier latency:
    # it must exceed the slowest bootstrap the repo measures (~117s busy node).
    monkeypatch.delenv("TRTLLM_MPI_IDENTITY_TIMEOUT", raising=False)
    assert _identity_barrier_timeout() > 117.0


# Invalid values (unparsable, non-positive) fall back to the default rather
# than turning the barrier into a busy-wait or an unbounded block.
@pytest.mark.parametrize("raw, expected",
                         [("90", 90.0), ("0.5", 0.5),
                          ("", _DEFAULT_IDENTITY_TIMEOUT),
                          ("0", _DEFAULT_IDENTITY_TIMEOUT),
                          ("-1", _DEFAULT_IDENTITY_TIMEOUT),
                          ("abc", _DEFAULT_IDENTITY_TIMEOUT),
                          ("nan", _DEFAULT_IDENTITY_TIMEOUT),
                          ("inf", _DEFAULT_IDENTITY_TIMEOUT),
                          ("-inf", _DEFAULT_IDENTITY_TIMEOUT),
                          ("1e309", _DEFAULT_IDENTITY_TIMEOUT)])
def test_identity_timeout_env_override(monkeypatch, raw, expected):
    monkeypatch.setenv("TRTLLM_MPI_IDENTITY_TIMEOUT", raw)
    assert _identity_barrier_timeout() == expected


def test_prefetch_fallback_identity_timeout_matches_mpi_default():
    from test_common.session_prefetcher import _FALLBACK_IDENTITY_TIMEOUT

    assert _FALLBACK_IDENTITY_TIMEOUT == _DEFAULT_IDENTITY_TIMEOUT


class _FakeCommExecutor:
    """Stand-in for the entered MPICommExecutor context manager."""

    def __init__(self, block: bool = False, fail: bool = False):
        self.block = block
        self.fail = fail
        self.release = threading.Event()
        self.exited = threading.Event()

    def __exit__(self, exc_type, exc_value, tb):
        if self.block:
            # A wedged worker rank: the join does not return until the test
            # releases it (so the closer thread does not leak past the test).
            self.release.wait(30)
        self.exited.set()
        if self.fail:
            raise RuntimeError("simulated executor close failure")


def _wait_closer_thread_gone(timeout: float = 5.0) -> None:
    import time as _time
    deadline = _time.monotonic() + timeout
    while _time.monotonic() < deadline:
        if not any(t.name == "MpiCommExecutorCloser"
                   for t in threading.enumerate()):
            return
        _time.sleep(0.02)
    raise AssertionError("MpiCommExecutorCloser remained alive after "
                         f"{timeout}s")


@pytest.fixture
def _global_executor_state():
    """Snapshot/restore the module-global executor slots around a test."""
    saved = (MPINodeState._global_comm_executor, MPINodeState._global_mpi_pool,
             MPINodeState._global_rank0_dispatcher)
    yield
    (MPINodeState._global_comm_executor, MPINodeState._global_mpi_pool,
     MPINodeState._global_rank0_dispatcher) = saved


@pytest.mark.cpu_only
def test_server_close_releases_the_global_comm_executor(_global_executor_state):
    """The server's final shutdown must close the shared COMM_WORLD executor.

    ``MpiCommSession.shutdown()`` deliberately leaves the shared pool running
    (multiple LLM instances reuse it), so without this close the non-leader
    ranks stay blocked in the executor's task loop after the client is gone
    -- the teardown hang behind a serve that could only die by hard kill.
    """
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionServer

    fake = _FakeCommExecutor()
    MPINodeState._global_comm_executor = fake
    MPINodeState._global_mpi_pool = object()
    aborted = []

    RemoteMpiCommSessionServer._close_global_comm_executor(
        grace=5.0, abort=lambda: aborted.append(True))

    assert fake.exited.is_set()
    assert not aborted
    _wait_closer_thread_gone()
    assert MPINodeState._global_comm_executor is None
    assert MPINodeState._global_mpi_pool is None


@pytest.mark.cpu_only
def test_server_close_escalates_to_abort_when_the_join_wedges(
        _global_executor_state):
    """A worker stranded in a collective must not block teardown forever."""
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionServer

    fake = _FakeCommExecutor(block=True)
    MPINodeState._global_comm_executor = fake
    aborted = []

    RemoteMpiCommSessionServer._close_global_comm_executor(
        grace=0.2, abort=lambda: aborted.append(True))

    assert aborted == [True]
    # Release the wedged join so the closer thread ends inside the test
    # (pytest-threadleak checks for leaked threads per test).
    fake.release.set()
    fake.exited.wait(5)
    _wait_closer_thread_gone()


@pytest.mark.cpu_only
def test_server_close_escalates_to_abort_when_exit_raises(
        _global_executor_state):
    """Escalate to abort when the executor's ``__exit__`` raises.

    A raised ``__exit__`` means the executor did not cleanly release, so peers
    can stay blocked; the global refs are already cleared, so nothing else will
    close them -- escalate the same way a timeout does.
    """
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionServer

    fake = _FakeCommExecutor(fail=True)
    MPINodeState._global_comm_executor = fake
    aborted = []

    RemoteMpiCommSessionServer._close_global_comm_executor(
        grace=5.0, abort=lambda: aborted.append(True))

    assert fake.exited.is_set()
    assert aborted == [True]
    _wait_closer_thread_gone()
    assert MPINodeState._global_comm_executor is None


@pytest.mark.cpu_only
def test_server_close_is_a_noop_without_a_global_executor(
        _global_executor_state):
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionServer

    MPINodeState._global_comm_executor = None
    # Must not touch MPI at all (no abort callable is even constructed).
    RemoteMpiCommSessionServer._close_global_comm_executor(grace=0.1)


def _pair_client(addr: str, hmac_key: bytes):
    from tensorrt_llm.executor.ipc import ZeroMqQueue
    return ZeroMqQueue((addr, hmac_key),
                       is_server=False,
                       socket_type=zmq.PAIR,
                       use_hmac_encryption=True)


def _bare_server_on(addr: str, hmac_key: bytes):
    """A RemoteMpiCommSessionServer with a real control socket and no MPI."""
    from tensorrt_llm.executor.ipc import ZeroMqQueue
    server = object.__new__(RemoteMpiCommSessionServer)
    server.addr = addr
    server.queue = ZeroMqQueue((addr, hmac_key),
                               is_server=True,
                               socket_type=zmq.PAIR,
                               use_hmac_encryption=True)
    return server


@pytest.fixture
def _spawn_proxy_ipc(monkeypatch, tmp_path: Path):
    """The IPC address and HMAC key trtllm-llmapi-launch exports."""
    from tensorrt_llm.executor import utils as executor_utils
    addr = f"ipc://{tmp_path / 'server.sock'}"
    hmac_key = os.urandom(32)
    monkeypatch.setenv("TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR", addr)
    monkeypatch.setattr(executor_utils, "_SPAWN_PROXY_PROCESS_IPC_HMAC_KEY",
                        hmac_key)
    return addr, hmac_key


@pytest.mark.cpu_only
@pytest.mark.parametrize("stop_client", ["module", "standalone"])
def test_stop_request_reaches_server_still_waiting_for_workers(
        _spawn_proxy_ipc, monkeypatch,
        stop_client: Literal["module", "standalone"]) -> None:
    """The stop client must stop a server whose workers are still running.

    This is ``trtllm-llmapi-launch``'s teardown: the engine (the PAIR client
    that submitted the worker task) exits, then the stop client connects and
    asks the server to shut down while the server is still waiting for the
    task's worker futures. A PAIR socket only takes the new client once it has
    processed the engine's disconnect, so a single request sent right away was
    dropped and the server, and every follower rank, hung. The request must
    also be acknowledged during the wait: the client gives up on an attempt
    after ``ack_timeout`` and reconnects, so an acknowledgment sent after the
    wait finds no peer and the client resends until it runs out of attempts.
    """
    from concurrent.futures import Future

    from tensorrt_llm.executor import mpi_session
    from tensorrt_llm.executor.mpi_session import RemoteTask

    addr, hmac_key = _spawn_proxy_ipc
    server = _bare_server_on(addr, hmac_key)
    worker_future = Future()
    stopped = threading.Event()

    class _Session:
        """The MPI session the server drives, with one worker."""
        n_workers = 1

        def submit(self, *args, **kwargs):
            return [worker_future]

        def shutdown(self) -> None:
            stopped.set()

        def abort(self) -> None:
            pytest.fail("worker drain unexpectedly required MPI abort")

    server.session = _Session()
    monkeypatch.setattr(mpi_session, "mpi_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(RemoteMpiCommSessionServer,
                        "_close_global_comm_executor",
                        staticmethod(lambda: None))
    server_thread = threading.Thread(target=server.serve, daemon=True)
    server_thread.start()
    try:
        engine = _pair_client(addr, hmac_key)
        engine.put(RemoteTask(print, (), {}))
        engine.close()
        # The worker keeps running until the stop client has its answer.
        assert _request_stop(stop_client,
                             addr,
                             hmac_key,
                             ack_timeout=0.5,
                             max_attempts=20)
        assert not stopped.is_set()
        worker_future.set_result(None)
        assert stopped.wait(10)
    finally:
        if not worker_future.done():
            worker_future.set_result(None)
        server_thread.join(10)
        # Close the socket only once the thread using it has exited.
        if not server_thread.is_alive():
            server.queue.close()


@pytest.mark.cpu_only
@pytest.mark.parametrize("stop_client", ["module", "standalone"])
def test_stop_request_reads_past_other_messages_to_the_ack(
        _spawn_proxy_ipc, stop_client: Literal["module", "standalone"]) -> None:
    """A worker message sent to the stop client must not hide the ack."""
    from tensorrt_llm.executor.mpi_session import RemoteWorkerDeath

    addr, hmac_key = _spawn_proxy_ipc
    server = _bare_server_on(addr, hmac_key)
    stopped = threading.Event()

    def answer_stop_request():
        # Bounded, so a missing request ends the thread instead of leaving it
        # blocked on the socket.
        if server.queue.poll(10) and server.queue.get() is None:
            server.queue.put(
                RemoteWorkerDeath.from_exception(RuntimeError("rank 1 failed")))
            server.queue.put(RemoteMpiCommSessionServer.SHUTDOWN_ACK)
            stopped.set()

    server_thread = threading.Thread(target=answer_stop_request, daemon=True)
    server_thread.start()
    try:
        # One attempt only: a client that read just the first message would
        # miss the ack and give up.
        assert _request_stop(stop_client,
                             addr,
                             hmac_key,
                             ack_timeout=5.0,
                             max_attempts=1)
        assert stopped.wait(10)
    finally:
        server_thread.join(15)
        # Close the socket only once the thread using it has exited.
        if not server_thread.is_alive():
            server.queue.close()


@pytest.mark.cpu_only
def test_stop_request_gives_up_without_a_server(_spawn_proxy_ipc) -> None:
    from tensorrt_llm.llmapi.mgmn_leader_node import stop_server_main

    start = time.monotonic()
    assert not stop_server_main(ack_timeout=0.1, max_attempts=3)
    # Every attempt is dropped with linger 0, so nothing blocks the exit.
    assert time.monotonic() - start < 5


@pytest.mark.cpu_only
@pytest.mark.parametrize("acknowledged, exit_code", [(True, 0), (False, 1)])
def test_stop_cli_exit_code_reports_the_ack(monkeypatch, acknowledged,
                                            exit_code) -> None:
    from click.testing import CliRunner

    from tensorrt_llm.llmapi import mgmn_leader_node

    monkeypatch.setattr(mgmn_leader_node, "stop_server_main",
                        lambda: acknowledged)
    result = CliRunner().invoke(mgmn_leader_node.main, ["--action", "stop"])
    assert result.exit_code == exit_code


@pytest.mark.cpu_only
def test_shutdown_owned_executor_invokes_wait_true_once() -> None:
    session = object.__new__(MpiPoolSession)
    session.mpi_pool = None
    session._pool_dead = False
    calls: list[bool] = []

    class _Resource:

        def shutdown(self, wait: bool = True) -> None:
            calls.append(wait)

    session._shutdown_owned_executor(_Resource(), wait=True)
    assert calls == [True]

    calls.clear()
    session._shutdown_owned_executor(_Resource(), wait=False)
    assert calls == [False]

    calls.clear()
    session._pool_dead = True
    session._shutdown_owned_executor(_Resource(), wait=True)
    assert calls == [False]

    # When wait=True raises from shutdown(wait=True), do not issue a second shutdown(wait=False).
    session._pool_dead = False
    calls.clear()

    class _FailingResource:

        def shutdown(self, wait: bool = True) -> None:
            calls.append(wait)
            if wait:
                raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        session._shutdown_owned_executor(_FailingResource(), wait=True)
    assert calls == [True]

    # When wait is interrupted after thread start but before _join runs, shutdown still runs once.
    calls.clear()
    gate = threading.Event()
    orig_run = threading.Thread.run
    join_threads: list[threading.Thread] = []

    def _delayed_run(thread_self: threading.Thread) -> None:
        if thread_self.name == "MpiSessionJoin":
            join_threads.append(thread_self)
            gate.wait(5)
        orig_run(thread_self)

    cond = session._get_abandon_cond()
    orig_wait = cond.wait

    def _interrupt_wait(*args, **kwargs):
        raise KeyboardInterrupt()

    try:
        threading.Thread.run = _delayed_run  # type: ignore[method-assign]
        cond.wait = _interrupt_wait  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt):
            session._shutdown_owned_executor(_Resource(), wait=True)
    finally:
        threading.Thread.run = orig_run  # type: ignore[method-assign]
        cond.wait = orig_wait  # type: ignore[method-assign]
        gate.set()
        for t in join_threads:
            t.join(timeout=5)
    assert calls == [False]

    # When abandon fires after thread start but before _join claims, shutdown(wait=False) runs before return.
    calls.clear()
    gate = threading.Event()
    join_threads.clear()

    def _abandon_wait(*args, **kwargs):
        session._pool_dead = True
        session._notify_abandoned()

    try:
        threading.Thread.run = _delayed_run  # type: ignore[method-assign]
        cond.wait = _abandon_wait  # type: ignore[method-assign]
        session._shutdown_owned_executor(_Resource(), wait=True)
        assert calls == [False]
    finally:
        threading.Thread.run = orig_run  # type: ignore[method-assign]
        cond.wait = orig_wait  # type: ignore[method-assign]
        gate.set()
        for t in join_threads:
            t.join(timeout=5)
    assert calls == [False]


@pytest.mark.cpu_only
@pytest.mark.parametrize("outcome",
                         ["success", "delivery", "manager", "retire"])
def test_mpi_comm_reuse_defers_native_enqueue(monkeypatch: pytest.MonkeyPatch,
                                              outcome: str) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    session = mpi.MpiCommSession.__new__(mpi.MpiCommSession)
    session.n_workers = 2
    session.owns_mpi_pool = True
    session.mpi_pool = pool = Mock()
    session._rank0_dispatcher = dispatcher = mpi._Rank0Dispatcher()
    monkeypatch.setattr(mpi._utils, "comm", Mock(), raising=False)
    first, second = Future(), Future()
    pool.submit.side_effect = [first, second]
    try:
        initial = session.submit(abs, -1)
        assert initial[0].result(2) == 1
        handles = session.submit(abs, -2)
        deferred = handles.copy()
        handles.clear()
        assert session._rank_futures is not None
        assert session._rank_futures.issuperset(deferred)
        assert pool.submit.call_count == 1
        if outcome == "success":
            session.shutdown(wait=False)
            pool.shutdown.assert_not_called()
            first.set_result(1)
            second.set_result(2)
            assert [f.result(2) for f in deferred] == [2, 2]
            assert pool.submit.call_count == 2
        else:
            if outcome == "manager":
                pool._pool.thread.is_alive.return_value = False
            elif outcome == "delivery":
                first.set_exception(ValueError("cannot decode task"))
            else:
                session.release_exit_joins()
            for future in deferred:
                with pytest.raises(RuntimeError, match="retired"):
                    future.result(2)
            assert pool.submit.call_count == 1
        assert dispatcher.drained.wait(2)
        session.shutdown()
    finally:
        if not first.done():
            first.set_result(None)
        session.abandon()
        dispatcher.executor.shutdown()


@pytest.mark.cpu_only
def test_mpi_comm_reuse_rank_zero_callback_cannot_join_itself(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    session = mpi.MpiCommSession.__new__(mpi.MpiCommSession)
    session.n_workers = 1
    session.owns_mpi_pool = True
    session.mpi_pool = Mock()
    session._rank0_dispatcher = dispatcher = mpi._Rank0Dispatcher()
    monkeypatch.setattr(mpi._utils, "comm", Mock(), raising=False)
    gate = threading.Event()
    done = Future()

    def close(_: Future) -> None:
        try:
            session.shutdown()
        except RuntimeError as error:
            done.set_exception(error)
        else:
            done.set_result(None)

    try:
        task, = session.submit(gate.wait, 3)
        task.add_done_callback(close)
        gate.set()
        with pytest.raises(RuntimeError, match="rank-zero"):
            done.result(2)
        assert session._rank0_dispatcher is dispatcher
        # A finalizer on the same thread must arrange the close elsewhere.
        gate.clear()
        task, = session.submit(gate.wait, 3)
        task.add_done_callback(lambda _: session._finalize())
        gate.set()
        assert session._get_shutdown_wait_done().wait(3)
        assert not session._is_abandoned()
        session.shutdown()
        session.shutdown()
    finally:
        gate.set()
        session.abandon()
        dispatcher.executor.shutdown()


@pytest.mark.cpu_only
def test_mpi_pool_partial_interrupted_manager_registration(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    _core = (sys.modules.get("mpi4py.futures._lib")
             or sys.modules["mpi4py.futures._core"])
    if _core.SharedPool is not None:
        pytest.skip("Requires a private mpi4py spawn manager")
    registered = []

    class InterruptRegistration(dict):

        def __setitem__(self, thread, queue):
            super().__setitem__(thread, queue)
            registered.append(thread)
            raise KeyboardInterrupt("registered before activation")

    registry = InterruptRegistration()
    monkeypatch.setattr(_core, "THREADS_QUEUES", registry)
    manager = Mock()
    monkeypatch.setattr(_core, "_manager_spawn", manager)
    session = mpi.MpiPoolSession(1)
    pool = session.mpi_pool
    try:
        with pytest.raises(KeyboardInterrupt, match="before activation"):
            session.submit(abs, -1)
        assert session._is_abandoned() and getattr(pool, "_shutdown")
        assert getattr(pool, "_pool") is None
        thread, = registered
        thread.join(2)
        assert thread.daemon and not thread.is_alive()
        assert not registry
        manager.assert_not_called()
    finally:
        session.abandon()


@pytest.mark.cpu_only
def test_mpi_pool_partial_admission_interrupt_releases_only_own_token() -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    class Interrupted(mpi._Admission):

        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "owner" and value is not None and self.interrupt:
                self.interrupt = False
                raise KeyboardInterrupt("after claim")

    session = MpiPoolSession.__new__(MpiPoolSession)
    session._submit_lock = gate = Interrupted()
    session.n_workers = 1
    session.mpi_pool = Mock()
    session.mpi_pool.submit.return_value = Future()
    gate.interrupt = True
    with pytest.raises(KeyboardInterrupt) as raised:
        session.submit(abs, -1)
    assert mpi.is_pre_dispatch_failure(raised.value, session)
    assert gate.owner is None
    assert len(session.submit(abs, -2)) == 1
    session.mpi_pool.submit.assert_called_once()
    session.shutdown()


@pytest.mark.cpu_only
def test_remote_mpi_health_preserves_consumed_decode_failure() -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    client = object.__new__(RemoteMpiCommSessionClient)
    client._is_shutdown = False
    client._pending_responses = []
    client._io_lock = threading.Lock()
    client.queue = Mock()
    client.queue.poll.side_effect = [
        zmq.Again(),
        True,
        True,
        True,
        True,
    ]
    client.queue.get.side_effect = [[1],
                                    ModuleNotFoundError("task type"), [3],
                                    mpi.RemoteWorkerDeath("Error", "later")]
    assert client.peek_worker_error() is None
    assert "later" in str(client.peek_worker_error())
    assert client.poll() == [1]
    with pytest.raises(ModuleNotFoundError, match="task type"):
        client.poll()
    assert client.poll() == [3]
    with pytest.raises(RuntimeError, match="later"):
        client.poll()


@pytest.mark.cpu_only
def test_remote_mpi_refusal_retry_and_interrupted_exchange(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    replied = threading.Event()

    def respond(server, release):
        assert server.get(timeout=5).args == (-1, )
        server.put(
            mpi._RemoteRefusal(
                mpi.RemoteWorkerDeath("RuntimeError", "start failed")))
        assert server.get(timeout=5).args == (-2, )
        server.put([2])
        assert server.get(timeout=5).args == (-3, )
        server.put([3])
        replied.set()
        assert release.wait(5)

    with _remote_mpi_pair_session(monkeypatch, respond) as (client, executor):
        with pytest.raises(RuntimeError, match="start failed"):
            client.submit_sync(abs, -1)
        assert client.submit_sync(abs, -2) == [2]
        contended = threading.Event()
        retry = Future()

        def next_loader():
            # The next caller must not be able to send before retirement.
            if client._exchange_lock.acquire(blocking=False):
                client._exchange_lock.release()
                raise AssertionError("concurrent untagged exchanges")
            contended.set()
            return client.submit_sync(abs, -4)

        def interrupt():
            nonlocal retry
            assert replied.wait(5)
            _forbid_client_sends(monkeypatch, client)
            retry = executor.submit(next_loader)
            assert contended.wait(2)
            raise KeyboardInterrupt

        with patch.object(client, "poll", side_effect=interrupt):
            with pytest.raises(KeyboardInterrupt):
                client.submit_sync(abs, -3)
        with pytest.raises(RuntimeError, match="abandoned"):
            retry.result(2)


@pytest.mark.cpu_only
@pytest.mark.parametrize("kind", ["pool", "comm"])
def test_mpi_sync_checks_own_batch_after_manager_exit(
        monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    cls = mpi.MpiCommSession if kind == "comm" else mpi.MpiPoolSession
    session = cls.__new__(cls)
    session.n_workers = 2
    session.mpi_pool = Mock()
    pending = Future()
    manager = Mock()
    manager.is_alive.return_value = False
    session._shutdown_pool_thread = manager
    session.mpi_pool._pool = None
    unrelated = Future()
    unrelated.set_result(None)
    if kind == "comm":
        assert isinstance(session, mpi.MpiCommSession)
        session.owns_mpi_pool = False
        session._rank0_dispatcher = mpi._Rank0Dispatcher()
        session._peer_futures = {pending}
        session._rank_futures = {pending}
        # A pending local rank zero alone does not imply a failed batch.
        assert mpi.check_batch_error(session, [Future(), unrelated]) is None
    assert mpi.check_batch_error(session, [unrelated]) is None
    monkeypatch.setattr(session, "submit", Mock(return_value=[pending]))
    with ThreadPoolExecutor(1) as caller:
        try:
            with pytest.raises(RuntimeError, match="manager"):
                caller.submit(session.submit_sync, abs, -1).result(2)
            assert session._is_abandoned()
        finally:
            pending.set_result(1)
            session.shutdown(wait=False)


@pytest.mark.cpu_only
@pytest.mark.parametrize("entry",
                         ["submit", "start", "size", "retire", "publish"])
def test_mpi_local_owned_manager_rollback(monkeypatch: pytest.MonkeyPatch,
                                          entry: str) -> None:
    """Exercise mpi4py's real exit registry, including its copied thread list."""
    from tensorrt_llm.executor import mpi_session as mpi

    core = sys.modules.get(
        "mpi4py.futures._lib") or sys.modules["mpi4py.futures._core"]
    if core.SharedPool is not None:
        pytest.skip("Requires a private mpi4py spawn manager")
    registry = core.THREADS_QUEUES
    release = threading.Event()
    ready = threading.Event()
    threads = []

    class ObserveRegistry:
        pop = registry.pop

        def __setitem__(self, thread, queue) -> None:
            registry[thread] = queue
            threads.append(thread)
            if entry == "submit":
                raise KeyboardInterrupt("during registration")
            if entry == "publish":
                session.release_exit_joins()

    def spawn(manager, options):
        assert release.wait(5)

    def wait(manager):
        ready.set()
        if entry != "retire":
            raise KeyboardInterrupt("during readiness")
        assert manager.event.wait(5)

    monkeypatch.setattr(core, "THREADS_QUEUES", ObserveRegistry())
    monkeypatch.setattr(core, "_manager_spawn", spawn)
    monkeypatch.setattr(core.Pool, "wait", wait)
    session = mpi.MpiPoolSession(1)
    executor = session.mpi_pool
    assert executor is not None
    try:
        if entry == "retire":
            with ThreadPoolExecutor(2) as callers:
                waiter = callers.submit(executor.bootup)  # codespell:ignore
                assert ready.wait(2)
                thread, = threads
                assert thread in registry
                copied_join = callers.submit(thread.join)
                session.release_exit_joins()
                with pytest.raises(RuntimeError, match="retired"):
                    waiter.result(2)
                copied_join.result(2)
        elif entry == "publish":
            with pytest.raises(RuntimeError, match="retired"):
                executor.submit(abs, -1)
        else:
            with pytest.raises(KeyboardInterrupt, match="during"):
                if entry == "submit":
                    executor.submit(abs, -1)
                elif entry == "start":
                    executor.bootup(wait=True)  # codespell:ignore
                else:
                    getattr(executor, "_max_workers")
        thread, = threads
        assert thread.daemon and thread.name == "MpiPoolManager"
        assert thread not in registry
        assert getattr(executor, "_shutdown")
    finally:
        release.set()
        session.abandon()
        for thread in threads:
            thread.join(2)
            assert not thread.is_alive()


@pytest.mark.cpu_only
@pytest.mark.parametrize("failed", [False, True])
def test_mpi_local_manager_outcome_controls_cleanup(
        monkeypatch: pytest.MonkeyPatch, failed: bool) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    session = mpi.MpiPoolSession.__new__(mpi.MpiPoolSession)
    session.mpi_pool = pool = Mock()
    session.n_workers = 1
    session._worker_identities = ((101, b"local"), )
    pool.submit.return_value = Future()
    terminate = Mock()
    monkeypatch.setattr(mpi, "_terminate_pool_workers", terminate)
    work, = session.submit(abs, -1)
    pool._pool.thread.is_alive.return_value = False
    pool._pool.failed = failed
    pool._pool.disconnected = not failed
    if failed:
        work.set_result(1)
    session.shutdown()
    if failed:
        terminate.assert_called_once_with(session._worker_identities)
    else:
        session._on_shutdown_timeout()
        terminate.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("identity", [(101, None), (101, b"local")])
def test_mpi_local_server_waits_for_unknown_exit(
        monkeypatch: pytest.MonkeyPatch, identity: tuple[int,
                                                         bytes | None]) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    session = mpi.MpiPoolSession.__new__(mpi.MpiPoolSession)
    session._owned_by_server = True
    session.n_workers = 1
    session.mpi_pool = pool = Mock()
    session._identity_futures = (Future(), )
    session._identity_futures[0].set_result(identity)
    clock = [0.0]

    def tick(delay: float) -> None:
        clock[0] += delay
        pool._pool.disconnected = True

    terminate = Mock()
    monkeypatch.setattr(mpi, "_terminate_pool_workers", terminate)
    monkeypatch.setattr(mpi, "_process_record", lambda pid: None)
    monkeypatch.setattr(mpi.os,
                        "pidfd_open",
                        Mock(side_effect=PermissionError()),
                        raising=False)
    monkeypatch.setattr(mpi.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(mpi.time, "sleep", tick)
    session.release_exit_joins()
    session._finish_server_shutdown(0.2)
    assert clock == [0.05]
    terminate.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("stage", ["publication", "callback"])
def test_mpi_local_abort_during_probe_publication(
        monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    class Interrupted(mpi.MpiPoolSession):

        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if name == "_identity_futures" and value and stage == "publication":
                raise KeyboardInterrupt("publishing probes")

    session = Interrupted.__new__(Interrupted)
    session.n_workers = 2
    session.mpi_pool = pool = Mock()
    session._identity_futures = None
    probes = (Future(), Future())
    requests = Mock()
    monkeypatch.setattr(mpi, "_terminate_pool_workers", requests)

    def enqueue(*args):
        if pool.submit.call_count == 1:
            session.abort()
            return probes[0]
        return probes[1]

    pool.submit.side_effect = enqueue
    if stage == "callback":
        add = probes[1].add_done_callback

        def interrupt(fn):
            monkeypatch.setattr(probes[1], "add_done_callback", add)
            raise KeyboardInterrupt("registering callback")

        monkeypatch.setattr(probes[1], "add_done_callback", interrupt)
    with pytest.raises(KeyboardInterrupt,
                       match="publishing probes|registering callback"):
        session.submit(abs, -1)
    assert session._identity_futures == probes and pool.submit.call_count == 2
    for i, probe in enumerate(probes):
        probe.set_result((101 + i, b"local"))
    assert [c.args[0] for c in requests.call_args_list] == [((101, b"local"), ),
                                                            ((102, b"local"), )]
    assert session._get_shutdown_done().wait(2)


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_mpi_local_abort_retries_only_unfinished_workers(
        monkeypatch: pytest.MonkeyPatch, failure: type[BaseException]) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    session = mpi.MpiPoolSession.__new__(mpi.MpiPoolSession)
    session.n_workers = 2
    session.mpi_pool = Mock()
    session._worker_identities = ((101, b"local"), (102, b"local"), (103, None))
    monkeypatch.setattr(os, "getpid", lambda: 999)
    opened = Mock(side_effect=[11, failure(), 12])
    send = Mock()
    monkeypatch.setattr(os, "pidfd_open", opened, raising=False)
    monkeypatch.setattr(signal, "pidfd_send_signal", send, raising=False)
    monkeypatch.setattr(mpi, "_process_start_time", lambda _: b"local")
    with patch.object(os, "close"):
        if failure is KeyboardInterrupt:
            with pytest.raises(KeyboardInterrupt):
                session.abort()
        else:
            session.abort()
        session.abort()
        session.abort()
    assert [c.args[0] for c in opened.call_args_list] == [101, 102, 102]
    assert [c.args[0] for c in send.call_args_list] == [11, 12]


@pytest.mark.cpu_only
@pytest.mark.parametrize("event", ["exit", "delivery", "cancel"])
def test_mpi_local_borrowed_pool_retirement(monkeypatch: pytest.MonkeyPatch,
                                            event: str) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    session = mpi.MpiPoolSession.__new__(mpi.MpiPoolSession)
    session.mpi_pool = pool = Mock()
    session.n_workers = 1
    session._worker_identities = ((101, b"local"), )
    monkeypatch.setattr(mpi, "_process_record", lambda _: (b"S", b"local"))
    monkeypatch.setattr(mpi, "_terminate_pool_workers", Mock())
    monkeypatch.setattr(mpi.threading, "Timer", Mock())
    pool.submit.side_effect = [Future(), Future()]
    work, = session.submit(dict, _return_task_error=True)
    with pytest.raises(RuntimeError, match="still in use"):
        session.submit(abs, -1)
    work.set_result(ValueError("task returned"))
    work, = session.submit(dict, _return_task_error=True)
    if event == "exit":
        work.set_result(None)
        monkeypatch.setattr(mpi, "_process_record", lambda _: (b"Z", b"local"))
    elif event == "cancel":
        assert work.cancel()
    else:
        work.set_exception(TypeError("failed to encode"))
    with pytest.raises(RuntimeError, match="exited|shut down"):
        session.submit(abs, -2)
    session.shutdown()
    assert pool.submit.call_count == 2
    pool.shutdown.assert_called_once_with(wait=False)


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure", ["start", "append", "abandon"])
def test_mpi_comm_reuse_withdraws_only_local_work(
        monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    from collections import deque

    from tensorrt_llm.executor import mpi_session as mpi

    dispatcher = mpi._Rank0Dispatcher()
    pool = Mock()
    first, retry = Future(), Future()
    pool.submit.side_effect = [first, retry]
    monkeypatch.setattr(mpi._utils, "comm", Mock(), raising=False)

    def borrow() -> mpi.MpiCommSession:
        session = mpi.MpiCommSession.__new__(mpi.MpiCommSession)
        session.n_workers = 2
        session.owns_mpi_pool = False
        session.mpi_pool = pool
        session._rank0_dispatcher = dispatcher
        return session

    class InterruptedQueue(deque):

        def append(self, item) -> None:
            super().append(item)
            raise KeyboardInterrupt("after append")

    owner, borrower = borrow(), borrow()
    try:
        leader, peer = owner.submit(abs, -1)
        assert leader.result(2) == 1
        if failure == "abandon":
            queued = borrower.submit(abs, -2)
            borrower.abandon()
            for target in queued:
                with pytest.raises(RuntimeError, match="retired"):
                    target.result(2)
        else:
            with monkeypatch.context() as scoped:
                if failure == "start":
                    scoped.setattr(threading.Thread, "start",
                                   Mock(side_effect=KeyboardInterrupt))
                else:
                    scoped.setattr(dispatcher, "queued", InterruptedQueue())
                with pytest.raises(KeyboardInterrupt) as exc:
                    borrower.submit(abs, -2)
                assert mpi.is_pre_dispatch_failure(exc.value, borrower)
                assert not dispatcher.queued
            borrower.shutdown()
        assert dispatcher.drained.wait(2)
        assert not borrower._rank_futures
        assert not owner._is_abandoned() and pool.submit.call_count == 1
        first.set_result(1)
        assert peer.result(2) == 1
        retry.set_result(3)
        assert owner.submit_sync(abs, -3) == [3, 3]
    finally:
        if not first.done():
            first.set_result(1)
        owner.abandon()
        borrower.abandon()
        dispatcher.executor.shutdown()


@pytest.mark.cpu_only
def test_mpi_comm_reuse_callback_cannot_block_sibling_delivery(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    dispatcher = mpi._Rank0Dispatcher()
    session = mpi.MpiCommSession.__new__(mpi.MpiCommSession)
    session.n_workers = 3
    session.owns_mpi_pool = False
    session.mpi_pool = pool = Mock()
    session._rank0_dispatcher = dispatcher
    monkeypatch.setattr(mpi._utils, "comm", Mock(), raising=False)
    first, second = Future(), Future()
    pool.submit.side_effect = [first, second]
    entered = threading.Event()
    finished = threading.Event()
    release = threading.Event()

    def block(future: Future) -> None:
        entered.set()
        release.wait(5)
        finished.set()

    try:
        leader, peer, sibling = session.submit(abs, -1)
        peer.add_done_callback(block)
        assert leader.result(2) == 1
        first.set_result(1)
        assert entered.wait(2)
        second.set_result(1)
        assert sibling.result(2) == 1
        assert not finished.is_set()
        session.abandon()
        assert not dispatcher.abandoned
    finally:
        release.set()
        assert finished.wait(2)
        dispatcher.executor.shutdown()


@pytest.mark.cpu_only
def test_mpi_local_legacy_health_and_single_pass_batch() -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    class Forward(mpi.MpiCommSession):

        def check_worker_error(self, futures=None):
            return super().check_worker_error(futures)

    session = Forward.__new__(Forward)
    session.n_workers = 2
    session.owns_mpi_pool = False
    session.mpi_pool = pool = Mock()
    session._rank0_dispatcher = mpi._Rank0Dispatcher()
    leader, peer = Future(), Future()
    session._rank_futures = {leader, peer}
    session._peer_futures = {peer}
    pool._pool.thread.is_alive.return_value = False
    assert mpi.check_batch_error(session, [leader]) is None
    session._abandoned = True
    error = mpi.check_batch_error(session, iter([leader]))
    assert isinstance(error, RuntimeError) and "retired" in str(error)
    session._abandoned = False
    calls = []

    def legacy():
        calls.append(True)
        return None

    with patch.object(session, "check_worker_error", legacy):
        assert mpi.check_batch_error(session, [leader]) is None
        leader.set_result(1)
        with pytest.raises(RuntimeError, match="manager exited"):
            session.shutdown()
        assert len(calls) == 2

    def failing(futures=None):
        calls.append(True)
        raise TypeError("inside provider")

    with patch.object(session, "check_worker_error", failing):
        with pytest.raises(TypeError, match="inside provider"):
            mpi.check_batch_error(session, [peer])
    assert len(calls) == 3


@pytest.mark.cpu_only
def test_mpi_local_interrupted_admission_release() -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    gate = mpi._Admission()
    entered = threading.Event()
    wait = gate.condition.wait
    notify = gate.condition.notify_all

    def observe(*args) -> bool:
        entered.set()
        return wait(*args)

    def interrupt() -> None:
        gate.condition.notify_all = notify
        raise KeyboardInterrupt("before notification")

    def claim() -> bool:
        with gate.claim() as claimed:
            return claimed

    with patch.object(gate.condition, "wait",
                      observe), ThreadPoolExecutor(1) as caller:
        with pytest.raises(KeyboardInterrupt, match="before notification"):
            with gate.claim():
                waiter = caller.submit(claim)
                assert entered.wait(2)
                gate.condition.notify_all = interrupt
        try:
            assert waiter.result(2)
        finally:
            gate.wake()


@pytest.mark.cpu_only
def test_mpi_local_nonblocking_close_seals_dispatcher() -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    owner, borrower = (mpi.MpiCommSession.__new__(mpi.MpiCommSession)
                       for _ in range(2))
    dispatcher = mpi._Rank0Dispatcher()
    pool = Mock()
    for session in (owner, borrower):
        session.mpi_pool = pool
        session.n_workers = 2
        session.owns_mpi_pool = session is owner
        session._rank0_dispatcher = dispatcher
    with dispatcher.lock.claim():
        owner.shutdown(wait=False)
        with pytest.raises(RuntimeError, match="shut down"):
            borrower.submit(abs, -1)
    owner.shutdown()
    borrower.shutdown()
    pool.submit.assert_not_called()


@pytest.mark.cpu_only
def test_mpi_local_failed_manager_resubmission(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The initializer failure callback can submit without blocking the manager."""
    from tensorrt_llm.executor import mpi_session as mpi

    core = sys.modules.get(
        "mpi4py.futures._lib") or sys.modules["mpi4py.futures._core"]
    if core.SharedPool is not None:
        pytest.skip("Requires a private mpi4py spawn manager")
    release = threading.Event()
    finished = threading.Event()

    def fail(manager, options) -> None:
        assert release.wait(3)
        manager.broken("initializer failed")
        finished.set()

    monkeypatch.setattr(core, "_manager_spawn", fail)
    executor = mpi.create_mpi_pool_executor(1)
    retry = Future()

    def resubmit(future: Future) -> None:
        try:
            executor.submit(abs, -2)
        except RuntimeError as error:
            retry.set_result(error)

    try:
        first = executor.submit(abs, -1)
        first.add_done_callback(resubmit)
        release.set()
        assert "initializer failed" in str(retry.result(2))
        assert finished.wait(2)
    finally:
        release.set()
        if finished.is_set():
            executor.shutdown()
        else:
            mpi._abandon_mpi_pool_threads(executor)


@pytest.mark.cpu_only
def test_mpi_local_grouped_mpi_failure_is_not_a_task_reply(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    if sys.version_info < (3, 11):
        pytest.skip("Exception groups require Python 3.11")
    import builtins

    monkeypatch.setattr(mpi._utils, "comm", Mock(), raising=False)
    group = getattr(builtins, "ExceptionGroup")
    nested = group("outer", [group("inner", [mpi.MPI.Exception(1)])])
    with pytest.raises(group) as caught:
        mpi._run_on_each_rank(Mock(side_effect=nested), (), {})
    assert caught.value is nested


@pytest.mark.cpu_only
def test_mpi_local_failed_reply_encoding_releases_frames(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.executor import mpi_session as mpi

    monkeypatch.setattr(mpi._utils, "comm", Mock(), raising=False)

    def fail() -> None:
        raise ValueError(lambda: None)

    reply = mpi._run_on_each_rank(fail, (), {})
    assert isinstance(reply, mpi._RankFailure)
    with pytest.raises((AttributeError, pickle.PicklingError)):
        pickle.dumps(reply)
    assert reply.error.__traceback__ is None
