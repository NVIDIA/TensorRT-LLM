# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only lifecycle contracts for retryable Ray and RPC shutdown."""

import ast
import gc
import sys
import threading
import types
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[3]


def _extract_function(source, function_name, namespace):
    tree = ast.parse(source.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(module, str(source), "exec"), namespace)
    return namespace[function_name]


def _extract_class(source, class_name, methods, namespace, bases=()):
    tree = ast.parse(source.read_text())
    original = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    body = [
        node
        for node in original.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in methods
    ]
    derived = ast.ClassDef(
        name=class_name,
        bases=[ast.Name(id=base, ctx=ast.Load()) for base in bases],
        keywords=[],
        body=body,
        decorator_list=[],
        type_params=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[derived], type_ignores=[]))
    exec(compile(module, str(source), "exec"), namespace)
    return namespace[class_name]


class _FakeSyncQueue:
    def __init__(self, loop=None):
        self.loop = loop
        self.items = []
        self.notified = False

    def put_nowait(self, item):
        self.items.append(item)

    @classmethod
    def notify_many(cls, loop, queues):
        del loop
        for q in queues:
            q.notified = True


class _FakeErrorResponse:
    def __init__(self, client_id, error_msg, request_id):
        self.client_id = client_id
        self.error_msg = error_msg
        self.request_id = request_id


_RpcExecutorMixin = _extract_class(
    _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy_mixin.py",
    "RpcExecutorMixin",
    {
        "_prefer_shutdown_error",
        "_get_shutdown_lock",
        "_close_rpc_client",
        "_stop_main_loop",
        "setup_mainloop",
        "_get_admission_lock",
        "_close_request_admission",
    },
    {
        "asyncio": __import__("asyncio"),
        "atexit": __import__("atexit"),
        "threading": threading,
        "time": __import__("time"),
        "Any": object,
        "Callable": object,
        "List": list,
        "Optional": __import__("typing").Optional,
        "_SyncQueue": _FakeSyncQueue,
        "ErrorResponse": _FakeErrorResponse,
        "logger": SimpleNamespace(
            warning=lambda *args, **kwargs: None,
            debug=lambda *args, **kwargs: None,
        ),
    },
)


_uses_collective_shutdown = _extract_function(
    _ROOT / "tensorrt_llm/executor/_load_balance_env.py",
    "uses_collective_shutdown",
    {"Any": object},
)


def _llm_args(per_layer_dynamic=True, mode=None, **fields):
    if mode is None and per_layer_dynamic:
        mode = "per_layer_dynamic"
    load_balancer = SimpleNamespace(mode=mode) if mode is not None else None
    fields.setdefault("env_overrides", None)
    return SimpleNamespace(moe_config=SimpleNamespace(load_balancer=load_balancer), **fields)


def test_collective_shutdown_is_limited_to_the_balancers_that_need_it():
    args = _llm_args()
    assert _uses_collective_shutdown(args)
    assert _uses_collective_shutdown(_llm_args(mode="adaptive"))
    placement = args.moe_config.load_balancer
    placement.mode = "standard"
    # Standard EPLB keeps rank-local teardown even when weight updates are enabled.
    placement.layer_updates_per_iter = 1
    assert not _uses_collective_shutdown(args)
    placement.layer_updates_per_iter = 0
    assert not _uses_collective_shutdown(args)
    assert not _uses_collective_shutdown(_llm_args(per_layer_dynamic=False))
    assert not _uses_collective_shutdown(SimpleNamespace(backend="pytorch"))
    assert not _uses_collective_shutdown(None)


class _Timeout(Exception):
    pass


class _ActorDied(Exception):
    pass


class _Ref:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)

    def get(self):
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _RemoteShutdown:
    def __init__(self, refs):
        self.refs = list(refs)
        self.calls = 0

    def remote(self):
        ref = self.refs[min(self.calls, len(self.refs) - 1)]
        self.calls += 1
        return ref


class _RayWorker:
    def __init__(self, refs):
        self.shutdown = _RemoteShutdown(refs)


class _FakeRay:
    def __init__(self):
        self.exceptions = SimpleNamespace(GetTimeoutError=_Timeout, RayActorError=_ActorDied)
        self.util = SimpleNamespace(remove_placement_group=lambda group: None)
        self.killed = []

    @staticmethod
    def get(ref, timeout=None):
        if isinstance(ref, list):
            return [value.get() for value in ref]
        return ref.get()

    def kill(self, worker, no_restart=True):
        self.killed.append(worker)

    @staticmethod
    def is_initialized():
        return False

    @staticmethod
    def shutdown():
        return None


def _ray_executor(ray, per_layer_dynamic=True):
    import atexit

    cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/ray_executor.py",
        "RayExecutor",
        {
            "_kill_workers",
            "shutdown_complete",
            "_unregister_atexit_if_clean",
            "shutdown",
            "_shutdown_workers_collectively",
            "_cleanup_ray_resources",
        },
        {
            "RpcExecutorMixin": _RpcExecutorMixin,
            "Optional": object,
            "atexit": atexit,
            "ray": ray,
            "uses_collective_shutdown": _uses_collective_shutdown,
            "time": __import__("time"),
            "logger": SimpleNamespace(
                warning=lambda *args, **kwargs: None, debug=lambda *args, **kwargs: None
            ),
            "logger_debug": lambda *args, **kwargs: None,
        },
        bases=("RpcExecutorMixin",),
    )
    executor = cls()
    executor.worker_kwargs = {"llm_args": _llm_args(per_layer_dynamic)}
    executor._shutdown_event = threading.Event()
    executor.main_loop = None
    executor.main_loop_task_obj = None
    executor.rpc_client = SimpleNamespace(close=lambda: None)
    executor.placement_group = None
    executor.bundle_indices = None
    executor.has_start_local_cluser = False
    executor._wait_for_cluster_resource_release = lambda timeout: None
    return executor


def test_ray_shutdown_failure_preserves_actors_for_retry():
    ray = _FakeRay()
    worker = _RayWorker([_Ref([RuntimeError("cleanup failed")]), _Ref([None])])
    executor = _ray_executor(ray)
    executor.workers = [worker]

    with pytest.raises(RuntimeError, match="cleanup failed"):
        executor.shutdown()

    assert executor.workers == [worker]
    assert not executor._shutdown_event.is_set()
    assert ray.killed == []

    executor.shutdown()
    assert worker.shutdown.calls == 2
    assert ray.killed == [worker]
    assert executor.workers is None


def test_ray_shutdown_timeout_reuses_pending_ref():
    ray = _FakeRay()
    pending = _Ref([_Timeout("still running"), None])
    worker = _RayWorker([pending])
    executor = _ray_executor(ray)
    executor.workers = [worker]

    with pytest.raises(_Timeout, match="still running"):
        executor.shutdown()
    assert executor._pending_shutdown_refs == [pending]

    executor.shutdown()
    assert worker.shutdown.calls == 1
    assert executor.workers is None


def test_ray_dead_actor_falls_through_to_forced_teardown():
    ray = _FakeRay()
    dead = _RayWorker([_Ref([_ActorDied("actor died")])])
    live = _RayWorker([_Ref([None])])
    executor = _ray_executor(ray)
    executor.workers = [dead, live]

    executor.shutdown()

    assert ray.killed == [dead, live]
    assert executor.workers is None
    assert executor._pending_shutdown_refs is None


def test_ray_shutdown_without_per_layer_eplb_tears_down_best_effort():
    ray = _FakeRay()
    worker = _RayWorker([_Ref([RuntimeError("cleanup failed")])])
    executor = _ray_executor(ray, per_layer_dynamic=False)
    executor.workers = [worker]

    executor.shutdown()

    assert ray.killed == [worker]
    assert executor.workers is None


@pytest.mark.parametrize("per_layer_dynamic", [False, True])
def test_ray_client_close_failure_retries_only_client(per_layer_dynamic: bool) -> None:
    ray = _FakeRay()
    ray.is_initialized = lambda: True
    ray.util.remove_placement_group = Mock()
    ray.shutdown = Mock()
    worker = _RayWorker([_Ref([None])])
    executor = _ray_executor(ray, per_layer_dynamic)
    executor.workers = [worker]
    executor.placement_group = object()
    executor.has_start_local_cluser = True
    executor._wait_for_cluster_resource_release = Mock()
    close_error = ConnectionError("client close failed")
    executor.rpc_client.close = Mock(side_effect=[close_error, None])

    with pytest.raises(ConnectionError) as raised:
        executor.shutdown()
    assert raised.value is close_error
    assert executor._shutdown_event.is_set()
    assert executor.workers is None
    assert worker.shutdown.calls == 1
    assert ray.killed == [worker]
    ray.util.remove_placement_group.assert_called_once()
    executor._wait_for_cluster_resource_release.assert_called_once_with(timeout=30.0)
    ray.shutdown.assert_called_once()

    executor.shutdown()
    executor.shutdown()
    assert executor.rpc_client.close.call_count == 2
    assert worker.shutdown.calls == 1
    assert ray.killed == [worker]
    ray.util.remove_placement_group.assert_called_once()
    executor._wait_for_cluster_resource_release.assert_called_once()
    ray.shutdown.assert_called_once()


def test_ray_initialization_preserves_error_when_client_cleanup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_error = ConnectionError("Ray initialization failed")
    ray = SimpleNamespace(init=Mock(side_effect=initial_error))
    cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/ray_executor.py",
        "RayExecutor",
        {"__init__"},
        {
            "Base": type("Base", (), {"__init__": lambda self, *args: None}),
            "Dict": dict,
            "PostprocWorkerConfig": object,
            "os": __import__("os"),
            "ray": ray,
            "threading": threading,
            "logger": SimpleNamespace(warning=Mock(), error=Mock()),
        },
        bases=("Base",),
    )
    cls.shutdown = Mock(side_effect=RuntimeError("client close failed"))
    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RAY_DEDUP_LOGS", "0")
    monkeypatch.setenv("TLLM_RAY_FORCE_LOCAL_CLUSTER", "1")

    with pytest.raises(ConnectionError) as raised:
        cls({}, 1, object(), True)
    assert raised.value is initial_error
    cls.shutdown.assert_called_once()


class _BaseWorker:
    base_outcomes: list[BaseException | None]

    def shutdown(self):
        outcome = self.base_outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome


class _Comm:
    def __init__(self, gathered):
        self.gathered = list(gathered)
        self.broadcasts = []

    def allgather(self, value):
        return self.gathered.pop(0)

    def bcast(self, value, root):
        self.broadcasts.append(value)
        return value


def _rpc_worker(comm):
    cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/rpc_worker.py",
        "RpcWorker",
        {"shutdown", "commit_shutdown", "_complete_shutdown_commit"},
        {
            "Base": _BaseWorker,
            "mpi_rank": lambda: 0,
            "mpi_comm": lambda: comm,
            "logger_debug": lambda *args, **kwargs: None,
            "_RPC_SHUTDOWN_RETRY": "retry",
            "_RPC_SHUTDOWN_COMMIT": "commit",
        },
        bases=("Base",),
    )
    worker = cls()
    worker._rpc_collective_shutdown = True
    worker._rpc_shutdown_attempted = False
    worker._rpc_shutdown_ready = False
    worker._rpc_shutdown_committed = False
    worker.shutdown_event = threading.Event()
    return worker


def test_rpc_cleanup_retry_and_commit_are_rank_aligned_and_idempotent():
    comm = _Comm([["RuntimeError: local failure", None], [None, None]])
    worker = _rpc_worker(comm)
    worker.base_outcomes = [RuntimeError("local failure"), None]

    with pytest.raises(RuntimeError, match="local failure"):
        worker.shutdown()
    assert not worker._rpc_shutdown_ready
    assert comm.broadcasts == []

    worker.shutdown()
    assert worker._rpc_shutdown_ready
    assert comm.broadcasts == ["retry"]

    worker.commit_shutdown()
    worker.commit_shutdown()
    assert comm.broadcasts == ["retry", "commit"]
    assert not worker.shutdown_event.is_set()

    worker._complete_shutdown_commit()
    assert worker.shutdown_event.is_set()


def test_rpc_peer_failure_is_propagated_to_rank_zero():
    comm = _Comm([[None, "RuntimeError: peer failure"]])
    worker = _rpc_worker(comm)
    worker.base_outcomes = [None]

    with pytest.raises(RuntimeError, match="rank 1: RuntimeError: peer failure"):
        worker.shutdown()
    assert not worker._rpc_shutdown_ready


class _RemoteCall:
    def __init__(self, name, calls, error=None):
        self.name = name
        self.calls = calls
        self.error = error

    def remote(self, *, need_response, timeout=None):
        self.calls.append((self.name, need_response, timeout))
        if self.error is not None:
            raise self.error


class _RpcClient:
    def __init__(self, calls, shutdown_error=None):
        self.calls = calls
        self.shutdown_error = shutdown_error

    def shutdown(self):
        return _RemoteCall("cleanup", self.calls, self.shutdown_error)

    def commit_shutdown(self):
        return _RemoteCall("commit", self.calls)

    def close(self):
        self.calls.append(("close", True, None))


def _rpc_proxy(per_layer_dynamic=True):
    import atexit
    import concurrent.futures
    import copy
    import os
    import time
    from typing import Any, Optional

    detach_exc_fn = _extract_function(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        "_detach_future_exception",
        {"copy": copy},
    )
    cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        "GenerationExecutorRpcProxy",
        {
            "_finalize_failed_init_cleanup",
            "_uses_collective_shutdown",
            "shutdown_remote",
            "_is_worker_process_gone",
            "_is_mpi_worker_world_dead",
            "_collect_pending_futures_on_interrupt",
            "_probe_mpi_worker_world_dead",
            "_abandon_mpi_session",
            "_register_shared_pool_exit_hook",
            "_register_owned_mpi_exit_abandon",
            "shutdown_complete",
            "_release_exit_hooks_if_clean",
            "_release_shared_pool_at_exit",
            "_wait_for_worker_futures",
            "shutdown",
            "_shutdown_collective",
            "_shutdown_rank_local",
        },
        {
            "RpcExecutorMixin": _RpcExecutorMixin,
            "Any": Any,
            "Optional": Optional,
            "atexit": atexit,
            "_detach_future_exception": detach_exc_fn,
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger_debug": lambda *args, **kwargs: None,
            "logger": SimpleNamespace(
                warning=lambda *args, **kwargs: None,
                debug=lambda *args, **kwargs: None,
            ),
            "os": os,
            "threading": threading,
            "concurrent": concurrent,
            "time": time,
        },
        bases=("RpcExecutorMixin",),
    )
    cls._COLLECTIVE_SHUTDOWN_TIMEOUT_S = 300.0
    cls._RANK_LOCAL_SHUTDOWN_TIMEOUT_S = 30.0
    cls._WORKER_SHUTDOWN_TIMEOUT_S = 180.0
    proxy = cls()
    proxy.worker_kwargs = {"llm_args": _llm_args(per_layer_dynamic)}
    proxy._shutdown_event = threading.Event()
    proxy._rpc_client_close_pending = False
    proxy.main_loop = None
    proxy.main_loop_task_obj = None
    proxy.main_loop_thread = None
    proxy.mpi_session = None
    proxy._owns_mpi_session = True
    return proxy


def test_rpc_proxy_requires_cleanup_and_commit_responses():
    calls = []
    proxy = _rpc_proxy()
    proxy.rpc_client = _RpcClient(calls)

    proxy.shutdown_remote()

    assert calls == [("cleanup", True, 300.0), ("commit", True, 300.0)]


def test_rpc_proxy_without_per_layer_eplb_sends_one_unacknowledged_shutdown():
    calls = []
    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy.rpc_client = _RpcClient(calls)

    proxy.shutdown_remote()

    assert calls == [("cleanup", False, 30.0)]


def test_rpc_proxy_cleanup_failure_keeps_retry_gate_and_resources_live():
    calls = []
    proxy = _rpc_proxy()
    proxy._shutdown_event = threading.Event()
    proxy.rpc_client = _RpcClient(calls, RuntimeError("remote cleanup failed"))
    proxy.main_loop = None
    proxy.main_loop_task_obj = None
    proxy.main_loop_thread = None
    proxy.mpi_session = object()

    with pytest.raises(RuntimeError, match="remote cleanup failed"):
        proxy.shutdown()

    assert not proxy._shutdown_event.is_set()
    assert proxy.mpi_session is not None
    assert calls == [("cleanup", True, 300.0)]


@pytest.mark.parametrize(
    ("per_layer_dynamic", "prior_failure"),
    [(False, None), (True, None), (True, "mpi"), (True, "worker_future")],
)
def test_rpc_proxy_client_close_failure_retries_only_client(
    per_layer_dynamic: bool, prior_failure: str | None
) -> None:
    calls = []
    proxy = _rpc_proxy(per_layer_dynamic)
    proxy.rpc_client = _RpcClient(calls)
    close_error = ConnectionError("client close failed")
    prior_error = RuntimeError("worker teardown failed")
    proxy.rpc_client.close = Mock(side_effect=[close_error, None])
    session = SimpleNamespace(
        shutdown=Mock(side_effect=[prior_error, None] if prior_failure == "mpi" else None),
        abandon=Mock(),
    )
    proxy.mpi_session = session
    worker_future = SimpleNamespace(
        result=Mock(side_effect=prior_error if prior_failure == "worker_future" else None)
    )
    proxy.worker_futures = [worker_future]
    proxy.main_loop = SimpleNamespace(call_soon_threadsafe=Mock())
    proxy.main_loop_task_obj = SimpleNamespace(cancel=Mock())
    proxy.main_loop_thread = SimpleNamespace(join=Mock(), is_alive=lambda: False)

    expected_error = prior_error if prior_failure else close_error
    with pytest.raises(type(expected_error)) as raised:
        proxy.shutdown()
    assert raised.value is expected_error
    assert proxy._shutdown_event.is_set()
    if prior_failure == "mpi":
        assert proxy.mpi_session is session
        assert proxy._mpi_session_graceful_shutdown_pending is True
        assert not getattr(proxy, "_mpi_session_abandon_pending", False)
    else:
        assert proxy.mpi_session is None
    assert calls == (
        [("cleanup", True, 300.0), ("commit", True, 300.0)]
        if per_layer_dynamic
        else [("cleanup", False, 30.0)]
    )
    session.shutdown.assert_called_once()
    session.abandon.assert_not_called()
    assert worker_future.result.call_count == int(per_layer_dynamic)

    proxy.shutdown()
    proxy.shutdown()
    assert proxy.rpc_client.close.call_count == 2
    assert session.shutdown.call_count == (2 if prior_failure == "mpi" else 1)
    session.abandon.assert_not_called()
    assert proxy.mpi_session is None
    assert not getattr(proxy, "_mpi_session_graceful_shutdown_pending", False)
    assert not getattr(proxy, "_mpi_session_abandon_pending", False)
    proxy.main_loop.call_soon_threadsafe.assert_called_once()
    proxy.main_loop_thread.join.assert_called_once()
    assert len(calls) == (2 if per_layer_dynamic else 1)


@pytest.mark.parametrize("failure_site", ["remote", "mpi"])
@pytest.mark.parametrize("close_fails", [False, True])
def test_rpc_rank_local_prior_failure_cleans_local_resources_and_retries_failed_client_close(
    failure_site: str, close_fails: bool
) -> None:
    error = RuntimeError("worker teardown failed")
    close_error = ConnectionError("client close failed")
    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy.rpc_client = _RpcClient([])
    proxy.rpc_client.close = Mock(side_effect=[close_error, None] if close_fails else None)
    session = SimpleNamespace(
        shutdown=Mock(side_effect=[error, None]),
        abandon=Mock(),
    )
    proxy.mpi_session = session
    proxy.main_loop = SimpleNamespace(call_soon_threadsafe=Mock())
    proxy.main_loop_task_obj = SimpleNamespace(cancel=Mock())
    proxy.main_loop_thread = SimpleNamespace(join=Mock(), is_alive=lambda: False)
    teardown_entered = threading.Event()
    release_teardown = threading.Event()
    errors = []

    def shutdown_remote() -> None:
        teardown_entered.set()
        assert release_teardown.wait(timeout=5)
        if failure_site == "remote":
            raise error

    proxy.shutdown_remote = Mock(side_effect=shutdown_remote)

    def shutdown() -> None:
        try:
            proxy.shutdown()
        except BaseException as caught:
            errors.append(caught)

    thread = threading.Thread(target=shutdown)
    thread.start()
    try:
        assert teardown_entered.wait(timeout=5)
        assert proxy._shutdown_event.is_set()
        # A concurrent caller must not close the client during worker teardown.
        shutdown()
        assert errors == []
        proxy.rpc_client.close.assert_not_called()
        assert not getattr(proxy, "_rpc_client_close_pending", False)
    finally:
        release_teardown.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert len(errors) == 1 and errors[0] is error
    if failure_site == "remote":
        # Remote shutdown failed: owned MPI session is abandoned non-blockingly immediately.
        assert proxy.mpi_session is None
        session.abandon.assert_called_once()
        session.shutdown.assert_not_called()
    else:
        # Graceful mpi_session.shutdown() failed after convergence: retained for graceful retry.
        assert proxy.mpi_session is session
        session.shutdown.assert_called_once()
        session.abandon.assert_not_called()
        assert proxy._mpi_session_graceful_shutdown_pending is True
        assert not getattr(proxy, "_mpi_session_abandon_pending", False)
    # Local loop and RPC client cleanup still ran on the first call.
    proxy.main_loop.call_soon_threadsafe.assert_called_once()
    proxy.main_loop_thread.join.assert_called_once()
    proxy.rpc_client.close.assert_called_once()
    assert proxy._rpc_client_close_pending is close_fails
    assert proxy._shutdown_event.is_set()

    proxy.shutdown()
    proxy.shutdown()
    assert proxy.rpc_client.close.call_count == (2 if close_fails else 1)
    assert not proxy._rpc_client_close_pending
    assert proxy.mpi_session is None
    assert not getattr(proxy, "_mpi_session_graceful_shutdown_pending", False)
    assert not getattr(proxy, "_mpi_session_abandon_pending", False)
    proxy.shutdown_remote.assert_called_once()
    if failure_site == "remote":
        session.abandon.assert_called_once()
        session.shutdown.assert_not_called()
    else:
        session.abandon.assert_not_called()
        assert session.shutdown.call_count == 2


@pytest.mark.parametrize("worker_world_dead", [False, True])
def test_rpc_rank_local_remote_failure_preserves_pending_shared_worker_teardown(
    worker_world_dead: bool,
) -> None:
    """Failed shutdown_remote on a shared pool retries remote send if alive, or releases joins if dead."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02
    session = SimpleNamespace(
        shutdown=Mock(),
        abandon=Mock(),
        release_exit_joins=Mock(),
        check_worker_error=Mock(
            return_value=RuntimeError("pool died") if worker_world_dead else None
        ),
    )
    proxy.mpi_session = session
    stuck_future: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [stuck_future]
    proxy.rpc_client = _RpcClient([])
    proxy.rpc_client.close = Mock()
    remote_attempts = 0

    def flaky_remote() -> None:
        nonlocal remote_attempts
        remote_attempts += 1
        if remote_attempts <= 2:
            raise RuntimeError(f"remote timed out #{remote_attempts}")

    proxy.shutdown_remote = Mock(side_effect=flaky_remote)

    with pytest.raises(RuntimeError, match="remote timed out #1"):
        proxy.shutdown()

    session.abandon.assert_not_called()
    session.shutdown.assert_not_called()
    assert session.release_exit_joins.call_count == int(worker_world_dead)
    assert proxy.mpi_session is session
    assert proxy._worker_futures_wait_pending is True

    if worker_world_dead:
        assert not getattr(proxy, "_remote_shutdown_pending", False)
        proxy.rpc_client.close.assert_called_once()
        # Retrying while the dead pool's future is still pending must NOT silently succeed.
        with pytest.raises(TimeoutError, match="RPC MPI worker future"):
            proxy.shutdown()
        assert proxy.mpi_session is session
        assert proxy._worker_futures_wait_pending is True
        assert proxy.shutdown_remote.call_count == 1
        stuck_future.set_result(None)
        proxy.shutdown()
        assert proxy.mpi_session is None
        assert not proxy._worker_futures_wait_pending
        assert proxy.shutdown_remote.call_count == 1
    else:
        # Shared pool is still alive: rpc_client stays open so retry can re-send shutdown_remote().
        assert proxy._remote_shutdown_pending is True
        assert proxy._rpc_client_close_pending is True
        proxy.rpc_client.close.assert_not_called()

        # Second attempt still fails remote send: rpc_client remains open and retry stays pending.
        with pytest.raises(RuntimeError, match="remote timed out #2"):
            proxy.shutdown()
        assert proxy.shutdown_remote.call_count == 2
        assert proxy._remote_shutdown_pending is True
        assert proxy._worker_futures_wait_pending is True
        assert proxy._rpc_client_close_pending is True
        proxy.rpc_client.close.assert_not_called()

        # Third attempt delivers shutdown_remote(); worker still takes a bit -> times out,
        # remote retry clears, and rpc_client closes now that rank 0 received shutdown.
        with pytest.raises(TimeoutError, match="RPC MPI worker future"):
            proxy.shutdown()
        assert proxy.shutdown_remote.call_count == 3
        assert not proxy._remote_shutdown_pending
        assert proxy._worker_futures_wait_pending is True
        proxy.rpc_client.close.assert_called_once()

        # Once the worker future finishes, final retry completes cleanly without resending RPC.
        stuck_future.set_result(None)
        proxy.shutdown()
        assert proxy.mpi_session is None
        assert not proxy._worker_futures_wait_pending
        assert proxy.shutdown_remote.call_count == 3
        proxy.rpc_client.close.assert_called_once()


def test_rpc_rank_local_concurrent_shutdown_retry_raises_instead_of_false_success() -> None:
    """Concurrent caller during an active shutdown retry must not return None prematurely."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02
    proxy.rpc_client = _RpcClient([])
    proxy.rpc_client.close = Mock()
    stuck_future: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [stuck_future]
    session = SimpleNamespace(
        shutdown=Mock(),
        abandon=Mock(),
        release_exit_joins=Mock(),
        check_worker_error=Mock(return_value=None),
    )
    proxy.mpi_session = session

    # First shutdown delivers RPC but worker wait times out, arming retry state.
    with pytest.raises(TimeoutError, match="RPC MPI worker future"):
        proxy.shutdown()
    assert proxy._worker_futures_wait_pending is True

    # Pause thread 1 inside its retry worker wait; thread 2 must get an error, not None.
    retry_entered = threading.Event()
    allow_retry_exit = threading.Event()
    orig_wait = proxy._wait_for_worker_futures

    def blocking_retry_wait(timeout: float):
        retry_entered.set()
        assert allow_retry_exit.wait(timeout=5)
        return orig_wait(timeout)

    proxy._wait_for_worker_futures = blocking_retry_wait
    retry_errors: list[BaseException] = []

    def run_retry() -> None:
        try:
            proxy.shutdown()
        except BaseException as exc:
            retry_errors.append(exc)

    t = threading.Thread(target=run_retry)
    t.start()
    try:
        assert retry_entered.wait(timeout=5)
        with pytest.raises(RuntimeError, match="already in progress"):
            proxy.shutdown()
        assert proxy.mpi_session is session
    finally:
        allow_retry_exit.set()
        t.join(timeout=5)

    assert not t.is_alive()
    assert len(retry_errors) == 1 and isinstance(retry_errors[0], TimeoutError)
    assert proxy._worker_futures_wait_pending is True


@pytest.mark.parametrize(
    "signal_kind",
    [
        "worker_identity_gone",
        "worker_identity_recycled",
        "broken_executor_future",
        "broken_executor_all_done_initial",
        "broken_executor_on_retry",
        "pool_dead_flag",
    ],
)
def test_rpc_rank_local_detects_dead_shared_worker_even_if_manager_thread_alive(
    monkeypatch: pytest.MonkeyPatch,
    signal_kind: str,
) -> None:
    """Dead-world detection catches vanished/recycled PIDs, BrokenExecutor (initial or retry), and _pool_dead."""
    import builtins
    import concurrent.futures
    import io

    dead_pid = 999999
    orig_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if str(path) == f"/proc/{dead_pid}/stat":
            if signal_kind == "worker_identity_gone":
                raise FileNotFoundError(path)
            if signal_kind == "worker_identity_recycled":
                fields = " ".join(["0"] * 19 + ["99999"])
                return io.BytesIO(f"{dead_pid} (worker) S {fields}\n".encode())
        return orig_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02
    proxy.rpc_client = _RpcClient([])
    proxy.rpc_client.close = Mock()

    stuck_future: concurrent.futures.Future = concurrent.futures.Future()
    late_broken: concurrent.futures.Future | None = None
    identities: tuple = ()
    pool_dead = False
    if signal_kind in ("worker_identity_gone", "worker_identity_recycled"):
        proxy.worker_futures = [stuck_future]
        identities = ((dead_pid, b"12345"),)
    elif signal_kind == "broken_executor_future":
        broken_future: concurrent.futures.Future = concurrent.futures.Future()
        broken_future.set_exception(concurrent.futures.BrokenExecutor("worker crashed"))
        proxy.worker_futures = [broken_future, stuck_future]
    elif signal_kind == "broken_executor_all_done_initial":
        broken_only: concurrent.futures.Future = concurrent.futures.Future()
        broken_only.set_exception(concurrent.futures.BrokenExecutor("worker crashed immediately"))
        proxy.worker_futures = [broken_only]
    elif signal_kind == "broken_executor_on_retry":
        late_broken = concurrent.futures.Future()
        proxy.worker_futures = [late_broken, stuck_future]
    else:
        proxy.worker_futures = [stuck_future]
        pool_dead = True

    session = SimpleNamespace(
        shutdown=Mock(),
        abandon=Mock(),
        release_exit_joins=Mock(),
        # Simulate MPIPoolExecutor whose manager thread stays alive blocked in MPI.
        check_worker_error=Mock(return_value=None),
        _worker_identities=identities,
        _pool_dead=pool_dead,
    )
    proxy.mpi_session = session

    if signal_kind == "broken_executor_all_done_initial":
        proxy.shutdown()
        session.release_exit_joins.assert_called_once()
        assert proxy.mpi_session is None
        assert not getattr(proxy, "_worker_futures_wait_pending", False)
        return

    with pytest.raises(TimeoutError, match="RPC MPI worker future"):
        proxy.shutdown()

    if signal_kind == "broken_executor_on_retry":
        # Initial timeout saw no death signal yet; BrokenExecutor arrives before retry.
        session.release_exit_joins.assert_not_called()
        assert late_broken is not None
        late_broken.set_exception(concurrent.futures.BrokenExecutor("worker crashed later"))
        with pytest.raises(TimeoutError, match="RPC MPI worker future"):
            proxy.shutdown()

    session.release_exit_joins.assert_called_once()
    assert proxy._worker_futures_wait_pending is True


@pytest.mark.parametrize("proc_err", [PermissionError("EACCES"), OSError(24, "EMFILE")])
def test_rpc_rank_local_proc_read_error_does_not_poison_healthy_shared_pool(
    monkeypatch: pytest.MonkeyPatch,
    proc_err: OSError,
) -> None:
    """Transient/permission errors reading /proc/<pid>/stat must not mark a live shared pool dead."""
    import builtins
    import concurrent.futures

    live_pid = 888888
    orig_open = builtins.open

    def flaky_open(path, *args, **kwargs):
        if str(path) == f"/proc/{live_pid}/stat":
            raise proc_err
        return orig_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", flaky_open)

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02
    proxy.rpc_client = _RpcClient([])
    proxy.rpc_client.close = Mock()
    proxy.shutdown_remote = Mock(side_effect=[RuntimeError("transient send"), None])
    stuck_future: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [stuck_future]
    session = SimpleNamespace(
        shutdown=Mock(),
        abandon=Mock(),
        release_exit_joins=Mock(),
        check_worker_error=Mock(return_value=None),
        _worker_identities=((live_pid, b"12345"),),
    )
    proxy.mpi_session = session

    with pytest.raises(RuntimeError, match="transient send"):
        proxy.shutdown()

    session.release_exit_joins.assert_not_called()
    assert proxy._remote_shutdown_pending is True
    assert proxy._rpc_client_close_pending is True
    proxy.rpc_client.close.assert_not_called()

    # Recovery still succeeds once worker finishes.
    stuck_future.set_result(None)
    proxy.shutdown()
    session.release_exit_joins.assert_not_called()
    proxy.rpc_client.close.assert_called_once()
    assert proxy.mpi_session is None


def test_rpc_rank_local_concurrent_remote_retry_keeps_client_open_and_restores_flags() -> None:
    """Concurrent shutdown during active remote retry raises, leaves client open, and preserves flags."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02
    proxy.rpc_client = _RpcClient([])
    proxy.rpc_client.close = Mock()
    stuck_future: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [stuck_future]
    session = SimpleNamespace(
        shutdown=Mock(),
        abandon=Mock(),
        release_exit_joins=Mock(),
        check_worker_error=Mock(return_value=None),
    )
    proxy.mpi_session = session

    second_entered = threading.Event()
    release_second = threading.Event()
    attempts = 0

    def flaky_remote() -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("remote fail #1")
        if attempts == 2:
            second_entered.set()
            assert release_second.wait(timeout=5)
            raise RuntimeError("remote fail #2")

    proxy.shutdown_remote = Mock(side_effect=flaky_remote)

    with pytest.raises(RuntimeError, match="remote fail #1"):
        proxy.shutdown()
    assert proxy._remote_shutdown_pending is True
    assert proxy._worker_futures_wait_pending is True
    assert proxy._rpc_client_close_pending is True
    proxy.rpc_client.close.assert_not_called()

    retry_errors: list[BaseException] = []

    def run_second() -> None:
        try:
            proxy.shutdown()
        except BaseException as exc:
            retry_errors.append(exc)

    t = threading.Thread(target=run_second)
    t.start()
    try:
        assert second_entered.wait(timeout=5)
        with pytest.raises(RuntimeError, match="already in progress"):
            proxy.shutdown()
        proxy.rpc_client.close.assert_not_called()
    finally:
        release_second.set()
        t.join(timeout=5)

    assert not t.is_alive()
    assert len(retry_errors) == 1 and "remote fail #2" in str(retry_errors[0])
    assert proxy._remote_shutdown_pending is True
    assert proxy._worker_futures_wait_pending is True
    assert proxy._rpc_client_close_pending is True
    assert proxy._mpi_retry_inflight == 0
    proxy.rpc_client.close.assert_not_called()

    # Final retry succeeds and closes client exactly once.
    stuck_future.set_result(None)
    proxy.shutdown()
    assert proxy.mpi_session is None
    assert not proxy._remote_shutdown_pending
    assert not proxy._worker_futures_wait_pending
    assert not proxy._rpc_client_close_pending
    proxy.rpc_client.close.assert_called_once()


@pytest.mark.parametrize(
    "transition",
    [
        "alive_to_dead",
        "alive_to_pool_dead",
        "pending_to_all_done",
        "remote_ok_then_close_fails",
    ],
)
def test_rpc_rank_local_shared_remote_retry_state_transitions(
    transition: str,
) -> None:
    """Verify live->dead, live->_pool_dead, pending->done, and remote-success->close-failure transitions."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02
    proxy.rpc_client = _RpcClient([])
    close_err = ConnectionError("close failed")
    proxy.rpc_client.close = Mock(
        side_effect=[close_err, None] if transition == "remote_ok_then_close_fails" else None
    )
    stuck_future: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [stuck_future]
    worker_err: list[BaseException | None] = [None]
    session = SimpleNamespace(
        shutdown=Mock(),
        abandon=Mock(),
        release_exit_joins=Mock(),
        check_worker_error=Mock(side_effect=lambda: worker_err[0]),
        _pool_dead=False,
    )
    proxy.mpi_session = session
    proxy.shutdown_remote = Mock(side_effect=[RuntimeError("send timed out"), None])

    with pytest.raises(RuntimeError, match="send timed out"):
        proxy.shutdown()
    assert proxy._remote_shutdown_pending is True
    proxy.rpc_client.close.assert_not_called()

    if transition in ("alive_to_dead", "alive_to_pool_dead"):
        if transition == "alive_to_dead":
            worker_err[0] = RuntimeError("worker crashed")
        else:
            session._pool_dead = True
        with pytest.raises(TimeoutError, match="worker world died"):
            proxy.shutdown()
        assert proxy.shutdown_remote.call_count == 1
        session.release_exit_joins.assert_called_once()
        assert not proxy._remote_shutdown_pending
        assert proxy._worker_futures_wait_pending is True
        proxy.rpc_client.close.assert_called_once()
    elif transition == "pending_to_all_done":
        stuck_future.set_result(None)
        proxy.shutdown()
        assert proxy.shutdown_remote.call_count == 1
        session.release_exit_joins.assert_not_called()
        assert proxy.mpi_session is None
        proxy.rpc_client.close.assert_called_once()
    else:

        def send_and_finish() -> None:
            stuck_future.set_result(None)

        proxy.shutdown_remote = Mock(side_effect=send_and_finish)
        with pytest.raises(ConnectionError, match="close failed"):
            proxy.shutdown()
        assert proxy.shutdown_remote.call_count == 1
        assert proxy.mpi_session is None
        assert not proxy._remote_shutdown_pending
        assert not proxy._worker_futures_wait_pending
        assert proxy._rpc_client_close_pending is True
        assert proxy.rpc_client.close.call_count == 1

        # Next retry only retries client close without resending RPC.
        proxy.shutdown()
        assert proxy.shutdown_remote.call_count == 1
        assert proxy.rpc_client.close.call_count == 2
        assert not proxy._rpc_client_close_pending


@pytest.mark.parametrize("owns_session", [True, False])
def test_rpc_rank_local_bounds_stuck_worker_future_after_send_success(
    owns_session: bool,
) -> None:
    """Rank-local shutdown bounds worker completion without poisoning a recovering shared pool."""
    import concurrent.futures
    from collections.abc import Callable
    from typing import List, Optional

    mpi_ns = {
        "Callable": Callable,
        "List": List,
        "Optional": Optional,
        "threading": threading,
        "_SESSION_SYNC_INIT_LOCK": threading.Lock(),
        "logger": SimpleNamespace(info=lambda *args, **kwargs: None),
        "_abandon_mpi_pool_threads": lambda pool: None,
        "_abandon_mpi_thread": lambda thread: None,
    }
    _extract_class(
        _ROOT / "tensorrt_llm/executor/mpi_session.py",
        "MpiSession",
        {
            "_is_abandoned",
            "_get_abandon_cond",
            "_notify_abandoned",
            "_get_abort_lock",
            "_shutdown_owned_executor",
            "_run_interruptible_join",
        },
        mpi_ns,
    )
    mpi_pool_session_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/mpi_session.py",
        "MpiPoolSession",
        {
            "_get_submit_lock",
            "_get_shutdown_done",
            "_get_shutdown_wait_done",
            "shutdown",
            "release_exit_joins",
            "check_worker_error",
        },
        mpi_ns,
        bases=("MpiSession",),
    )

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = owns_session
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.05
    calls: list[tuple[str, bool, float]] = []
    proxy.rpc_client = _RpcClient(calls)
    proxy.rpc_client.close = Mock()
    fake_pool = SimpleNamespace(
        shutdown=Mock(),
        _shutdown=False,
        _pool=SimpleNamespace(thread=SimpleNamespace(is_alive=lambda: True)),
    )
    if owns_session:
        session = SimpleNamespace(
            shutdown=Mock(),
            abandon=Mock(),
            release_exit_joins=Mock(),
        )
    else:
        session = mpi_pool_session_cls()
        session.n_workers = 1
        session.mpi_pool = fake_pool
        session._wait_shutdown = False
        session._pool_dead = False
    proxy.mpi_session = session
    stuck_future: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [stuck_future]
    proxy.main_loop = SimpleNamespace(call_soon_threadsafe=Mock())
    proxy.main_loop_task_obj = SimpleNamespace(cancel=Mock())
    proxy.main_loop_thread = SimpleNamespace(join=Mock(), is_alive=lambda: False)

    with pytest.raises(TimeoutError, match="RPC MPI worker future"):
        proxy.shutdown()

    # Send succeeded, local teardown still ran, and blocking session.shutdown was skipped.
    assert calls == [("cleanup", False, 30.0)]
    proxy.rpc_client.close.assert_called_once()

    if owns_session:
        session.shutdown.assert_not_called()
        session.abandon.assert_called_once()
        assert proxy.mpi_session is None
        proxy.shutdown()
        assert len(calls) == 1
    else:
        # A timeout alone must NOT mark the shared MpiPoolSession dead.
        assert session._pool_dead is False
        assert proxy.mpi_session is session
        assert proxy._worker_futures_wait_pending is True
        with pytest.raises(TimeoutError, match="RPC MPI worker future"):
            proxy.shutdown()
        assert session._pool_dead is False
        assert proxy.mpi_session is session
        assert proxy._worker_futures_wait_pending is True
        assert len(calls) == 1

        # Once the slow worker recovers, retry completes and the shared owner's
        # later shutdown(wait=True) still requests a blocking join on the pool.
        stuck_future.set_result(None)
        proxy.shutdown()
        assert proxy.mpi_session is None
        assert not proxy._worker_futures_wait_pending
        assert len(calls) == 1
        proxy.rpc_client.close.assert_called_once()

        session.shutdown(wait=True)
        fake_pool.shutdown.assert_called_once_with(wait=True)


def test_rpc_rank_local_shared_session_releases_exit_joins_at_interpreter_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exit hook releases shared MPI pool exit joins across rank-local, collective, retry, GC, and MpiCommSession."""
    import atexit
    import concurrent.futures
    import concurrent.futures.thread as cf_thread
    import subprocess
    import sys
    from typing import Optional

    # 1. Timed-out rank-local shared-session shutdown leaves pool live during normal execution.
    #    A 1-time transient release_exit_joins() failure recovers within the exit hook itself;
    #    a persistent failure preserves retry state for a subsequent attempt.
    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02
    proxy.rpc_client = _RpcClient([])
    proxy.rpc_client.close = Mock()
    release_calls = 0

    def _persistent_then_ok() -> None:
        nonlocal release_calls
        release_calls += 1
        if release_calls <= 2:
            raise RuntimeError("persistent release error")

    session = SimpleNamespace(
        shutdown=Mock(),
        abandon=Mock(),
        release_exit_joins=_persistent_then_ok,
        check_worker_error=Mock(return_value=None),
    )
    proxy.mpi_session = session
    stuck_future: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [stuck_future]

    with pytest.raises(TimeoutError, match="RPC MPI worker future"):
        proxy.shutdown()
    assert release_calls == 0
    assert proxy._worker_futures_wait_pending is True
    assert proxy.mpi_session is session

    # Persistent failure (both attempts raise) -> preserves worker_futures and retry flags.
    proxy._release_shared_pool_at_exit()
    assert release_calls == 2
    assert proxy.worker_futures == [stuck_future]
    assert proxy._worker_futures_wait_pending is True

    # Next invocation succeeds and clears pending state; subsequent call is an idempotent no-op.
    proxy._release_shared_pool_at_exit()
    assert release_calls == 3
    session.abandon.assert_not_called()
    session.shutdown.assert_not_called()
    assert proxy.mpi_session is session
    assert proxy.worker_futures == []
    assert not proxy._worker_futures_wait_pending
    assert not proxy._remote_shutdown_pending

    proxy._release_shared_pool_at_exit()
    assert release_calls == 3

    # 1b. Single transient failure recovers automatically within one exit hook call.
    flaky_proxy = _rpc_proxy(per_layer_dynamic=False)
    flaky_proxy._owns_mpi_session = False
    flaky_proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02
    flaky_proxy.rpc_client = _RpcClient([])
    flaky_proxy.rpc_client.close = Mock()
    flaky_calls = 0

    def _flaky_once() -> None:
        nonlocal flaky_calls
        flaky_calls += 1
        if flaky_calls == 1:
            raise RuntimeError("transient release error")

    flaky_proxy.mpi_session = SimpleNamespace(
        shutdown=Mock(),
        abandon=Mock(),
        release_exit_joins=_flaky_once,
        check_worker_error=Mock(return_value=None),
    )
    flaky_proxy.worker_futures = [concurrent.futures.Future()]
    with pytest.raises(TimeoutError, match="RPC MPI worker future"):
        flaky_proxy.shutdown()
    flaky_proxy._release_shared_pool_at_exit()
    assert flaky_calls == 2
    assert flaky_proxy.worker_futures == []
    assert not flaky_proxy._worker_futures_wait_pending

    # 2. Collective shutdown RPC timeout clears _shutdown_event for retry, yet exit hook
    #    still releases shared-pool exit joins because _shutdown_started remains True.
    coll_proxy = _rpc_proxy(per_layer_dynamic=True)
    coll_proxy._owns_mpi_session = False
    coll_proxy.rpc_client = _RpcClient([], shutdown_error=TimeoutError("cleanup hung"))
    coll_session = SimpleNamespace(release_exit_joins=Mock())
    coll_proxy.mpi_session = coll_session
    coll_proxy.worker_futures = [concurrent.futures.Future()]
    with pytest.raises(TimeoutError, match="cleanup hung"):
        coll_proxy.shutdown()
    assert not coll_proxy._shutdown_event.is_set()
    assert coll_proxy._shutdown_started is True
    coll_proxy._release_shared_pool_at_exit()
    coll_session.release_exit_joins.assert_called_once()
    assert coll_proxy.worker_futures == []

    # 2b. Collective shutdown post-commit wedged worker future is bounded by
    #     _WORKER_SHUTDOWN_TIMEOUT_S (does not block forever) and preserves shared session
    #     for retry or exit-join release.
    coll_stuck = _rpc_proxy(per_layer_dynamic=True)
    coll_stuck._owns_mpi_session = False
    coll_stuck._WORKER_SHUTDOWN_TIMEOUT_S = 0.02
    coll_stuck.rpc_client = _RpcClient([])
    coll_stuck.rpc_client.close = Mock()
    coll_stuck_session = SimpleNamespace(
        shutdown=Mock(),
        abandon=Mock(),
        release_exit_joins=Mock(),
        check_worker_error=Mock(return_value=None),
    )
    coll_stuck.mpi_session = coll_stuck_session
    coll_stuck.worker_futures = [concurrent.futures.Future()]
    with pytest.raises(TimeoutError, match="RPC MPI worker future"):
        coll_stuck.shutdown()
    assert coll_stuck.mpi_session is coll_stuck_session
    assert coll_stuck._worker_futures_wait_pending is True
    coll_stuck._release_shared_pool_at_exit()
    coll_stuck_session.release_exit_joins.assert_called_once()
    assert coll_stuck.worker_futures == []

    # 3. Healthy shared session (shutdown not started, or worker futures finished) is untouched.
    healthy = _rpc_proxy(per_layer_dynamic=False)
    healthy._owns_mpi_session = False
    healthy_session = SimpleNamespace(release_exit_joins=Mock())
    healthy.mpi_session = healthy_session
    healthy.worker_futures = [concurrent.futures.Future()]
    healthy._release_shared_pool_at_exit()
    healthy_session.release_exit_joins.assert_not_called()

    done_fut: concurrent.futures.Future = concurrent.futures.Future()
    done_fut.set_result(None)
    healthy._shutdown_event.set()
    healthy.worker_futures = [done_fut]
    healthy._release_shared_pool_at_exit()
    healthy_session.release_exit_joins.assert_not_called()

    # 4. Exit hook registers bound _release_shared_pool_at_exit via threading._register_atexit
    #    (falling back to atexit.register) only for externally owned sessions, keeps strong
    #    atexit.register(self.shutdown) in RpcExecutorMixin.setup_mainloop() so an LLM's shared
    #    MpiPoolSession is not GC'd into shutdown_abort()/MPI_Abort after a timed-out shutdown,
    #    and __init__ invokes it after launch_workers() and before _setup_mainloop_with_tasks().
    registered: list[tuple[str, object]] = []
    monkeypatch.setattr(
        threading,
        "_register_atexit",
        lambda fn: registered.append(("threading", fn)),
    )
    monkeypatch.setattr(
        atexit,
        "register",
        lambda fn, *args: registered.append(("atexit", (fn, args))),
    )
    owned = _rpc_proxy(per_layer_dynamic=False)
    owned._owns_mpi_session = True
    owned.mpi_session = healthy_session
    owned._register_shared_pool_exit_hook()
    assert registered == []

    shared_proxy = _rpc_proxy(per_layer_dynamic=False)
    shared_proxy._owns_mpi_session = False
    shared_proxy.mpi_session = healthy_session
    shared_proxy._register_shared_pool_exit_hook()
    assert len(registered) == 1
    assert registered[0][0] == "threading"
    assert callable(registered[0][1])
    # Idempotent: second registration does not append a duplicate hook.
    shared_proxy._register_shared_pool_exit_hook()
    assert len(registered) == 1
    # Healthy proxy with shutdown not started -> safe no-op.
    registered[0][1]()
    healthy_session.release_exit_joins.assert_not_called()

    # Verify RpcExecutorMixin.setup_mainloop keeps strong atexit.register(self.shutdown).
    mixin_src = (_ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy_mixin.py").read_text()
    assert "atexit.register(self.shutdown)" in mixin_src
    assert "_atexit_shutdown_rpc_proxy" not in mixin_src

    registered.clear()
    monkeypatch.delattr(threading, "_register_atexit")
    healthy._register_shared_pool_exit_hook()
    assert len(registered) == 1
    assert registered[0][0] == "atexit"
    assert callable(registered[0][1][0])
    assert registered[0][1][1] == ()
    assert registered[0][1][0] is healthy._shared_pool_atexit_cb

    init_tree = ast.parse((_ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py").read_text())
    rpc_cls = next(
        n
        for n in init_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "GenerationExecutorRpcProxy"
    )
    init_fn = next(
        n for n in rpc_cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )

    def _iter_self_calls(stmts):
        for stmt in stmts:
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and isinstance(stmt.value.func.value, ast.Name)
                and stmt.value.func.value.id == "self"
            ):
                yield stmt.value.func.attr
            elif isinstance(stmt, ast.Try):
                yield from _iter_self_calls(stmt.body)

    call_order = list(_iter_self_calls(init_fn.body))
    assert call_order.index("launch_workers") < call_order.index("_register_shared_pool_exit_hook")
    assert call_order.index("_register_shared_pool_exit_hook") < call_order.index(
        "_setup_mainloop_with_tasks"
    )

    # 5. Real MpiCommSession overrides release_exit_joins(): GenerationExecutorProxy._mark_engine_dead()
    #    deregisters the dead COMM_WORLD manager thread from mpi4py's THREADS_QUEUES and deregisters
    #    the rank-0 dispatcher thread from concurrent.futures.thread._threads_queues when owned or
    #    when rank-0 futures are pending, while preserving a shared idle dispatcher and never calling
    #    shutdown() on the underlying pool.
    from collections.abc import Callable
    from typing import List

    comm_ns = {
        "Callable": Callable,
        "Future": concurrent.futures.Future,
        "List": List,
        "Optional": Optional,
        "_Rank0Dispatcher": object,
        "sys": sys,
        "threading": threading,
        "_SESSION_SYNC_INIT_LOCK": threading.Lock(),
        "logger": SimpleNamespace(
            info=lambda *args, **kwargs: None,
            debug=lambda *args, **kwargs: None,
        ),
        "futures_wait": concurrent.futures.wait,
    }
    for helper_name in (
        "_abandon_mpi_thread",
        "_abandon_mpi_pool_threads",
        "_abandon_thread_pool_threads",
    ):
        _extract_function(_ROOT / "tensorrt_llm/executor/mpi_session.py", helper_name, comm_ns)
    _extract_class(
        _ROOT / "tensorrt_llm/executor/mpi_session.py",
        "MpiSession",
        {
            "_is_abandoned",
            "_get_abandon_cond",
            "_notify_abandoned",
            "_get_abort_lock",
            "_shutdown_owned_executor",
            "_run_interruptible_join",
            "release_exit_joins",
            "abandon",
        },
        comm_ns,
    )
    _RealMpiCommSession = _extract_class(
        _ROOT / "tensorrt_llm/executor/mpi_session.py",
        "MpiCommSession",
        {
            "_get_shutdown_lock",
            "_get_shutdown_done",
            "_get_shutdown_wait_done",
            "_wait_rank0_futures",
            "_has_pending_rank0_futures",
            "release_exit_joins",
            "shutdown",
        },
        comm_ns,
        bases=("MpiSession",),
    )

    proxy_dead_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py",
        "GenerationExecutorProxy",
        {"_mark_engine_dead"},
        {
            "Optional": Optional,
            "EngineDeadError": RuntimeError,
            "_unique_results": lambda results: list({id(r): r for r in list(results)}.values()),
            "logger": SimpleNamespace(debug=lambda *args, **kwargs: None),
        },
    )
    fake_mpi_core = SimpleNamespace(THREADS_QUEUES={})
    monkeypatch.setitem(sys.modules, "mpi4py.futures._core", fake_mpi_core)

    for owns_mpi_pool, has_pending_rank0 in ((False, True), (False, False), (True, True)):
        rank0_started = threading.Event()
        rank0_release = threading.Event()
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            if has_pending_rank0:
                rank0_fut = executor.submit(
                    lambda: (rank0_started.set(), rank0_release.wait(timeout=5.0))
                )
                assert rank0_started.wait(timeout=2.0)
                rank0_futures = {rank0_fut}
            else:
                executor.submit(lambda: None).result(timeout=2.0)
                rank0_futures = set()
            worker_threads = tuple(executor._threads)
            assert worker_threads
            assert any(t in cf_thread._threads_queues for t in worker_threads)

            manager_thread = threading.Thread(name=f"mpi-comm-mgr-{owns_mpi_pool}")
            fake_mpi_core.THREADS_QUEUES[manager_thread] = object()
            fake_mpi_pool = SimpleNamespace(
                shutdown=Mock(),
                _pool=SimpleNamespace(thread=manager_thread),
            )
            comm_session = _RealMpiCommSession()
            comm_session.n_workers = 2
            comm_session.mpi_pool = fake_mpi_pool
            comm_session.owns_mpi_pool = owns_mpi_pool
            comm_session._rank0_dispatcher = SimpleNamespace(executor=executor)
            comm_session._rank0_futures = rank0_futures

            dead_proxy = proxy_dead_cls()
            dead_proxy._admission_lock = threading.Lock()
            dead_proxy._get_admission_lock = lambda p=dead_proxy: p._admission_lock
            dead_proxy._engine_dead = False
            dead_proxy._results = {}
            dead_proxy._frontend_postproc_pool = None
            dead_proxy.mpi_session = comm_session
            dead_proxy._cleanup_proxy_pending_shm = Mock()
            dead_proxy._fail_results_once = Mock()

            dead_proxy._mark_engine_dead(RuntimeError("worker died"))
            assert manager_thread not in fake_mpi_core.THREADS_QUEUES
            if owns_mpi_pool or has_pending_rank0:
                assert not any(t in cf_thread._threads_queues for t in worker_threads)
            else:
                assert any(t in cf_thread._threads_queues for t in worker_threads)
            fake_mpi_pool.shutdown.assert_not_called()
            dead_proxy._cleanup_proxy_pending_shm.assert_called_once()
        finally:
            fake_mpi_core.THREADS_QUEUES.clear()
            rank0_release.set()
            executor.shutdown(wait=True)

    # 6. Real subprocess interpreter-exit verification using an MpiPoolSession-shaped double
    #    whose manager thread sits in a fake mpi4py.futures._core.THREADS_QUEUES joined by a
    #    threading._register_atexit hook (simulating mpi4py's join_threads), plus collective
    #    worker-exception retry modes.
    sub_code = f"""
import ast, atexit, concurrent.futures, copy, os, pathlib, sys, threading, time, weakref
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

root = pathlib.Path({str(_ROOT)!r})
def load_defs(path, names, ns):
    tree = ast.parse((root / path).read_text())
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), 'exec'), ns)
    return ns

ns = {{
    'sys': sys, 'threading': threading, 'weakref': weakref,
    'Callable': Callable, 'List': List, 'Tuple': Tuple, 'Optional': Optional, 'Any': Any,
    'T': Any, '_SESSION_SYNC_INIT_LOCK': threading.Lock(),
    '_MPI_POOL_START_LOCK': threading.Lock(),
    'logger': SimpleNamespace(debug=lambda *a, **k: None, info=lambda *a, **k: None),
}}
load_defs('tensorrt_llm/executor/mpi_session.py', {{
    '_abandon_mpi_thread', '_abandon_mpi_pool_threads',
    '_DaemonMpiManagerThread', '_MpiPoolThreading', '_start_mpi_pool_with_daemon_manager',
}}, ns)
tree = ast.parse((root / 'tensorrt_llm/executor/mpi_session.py').read_text())
base_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MpiSession')
base_cls.bases = []
base_cls.body = [
    n for n in base_cls.body
    if isinstance(n, ast.FunctionDef) and n.name in {{
        '_is_abandoned', '_get_abandon_cond', '_notify_abandoned',
        '_get_abort_lock', '_shutdown_owned_executor', '_run_interruptible_join',
    }}
]
pool_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MpiPoolSession')
pool_cls.bases = [ast.Name(id='MpiSession', ctx=ast.Load())]
pool_cls.body = [
    n for n in pool_cls.body
    if isinstance(n, ast.FunctionDef) and n.name in {{
        '_get_submit_lock', '_get_shutdown_done', '_get_shutdown_wait_done',
        'release_exit_joins', 'shutdown', 'check_worker_error',
    }}
]
mod = ast.fix_missing_locations(ast.Module(body=[base_cls, pool_cls], type_ignores=[]))
exec(compile(mod, 'mpi_session.py', 'exec'), ns)
MpiPoolSession = ns['MpiPoolSession']

mode = sys.argv[1]
collective_modes = (
    'collective_error',
    'collective_retry_error',
    'collective_mixed_retry_error',
)
pns = {{
    'Any': Any, 'Optional': Optional, 'MpiSession': object, 'atexit': atexit, 'copy': copy,
    'os': os, 'threading': threading, 'concurrent': concurrent, 'time': time,
    'uses_collective_shutdown': lambda _args: mode in collective_modes,
    'logger_debug': lambda *a, **k: None,
    'logger': SimpleNamespace(warning=lambda *a, **k: None, debug=lambda *a, **k: None),
}}
load_defs(
    'tensorrt_llm/llmapi/engine_client/rpc_proxy.py',
    {{'_detach_future_exception'}},
    pns,
)
mtree = ast.parse((root / 'tensorrt_llm/llmapi/engine_client/rpc_proxy_mixin.py').read_text())
mcls = next(n for n in mtree.body if isinstance(n, ast.ClassDef) and n.name == 'RpcExecutorMixin')
mcls.bases = []
mcls.body = [n for n in mcls.body if isinstance(n, ast.FunctionDef) and n.name == '_prefer_shutdown_error']
exec(compile(ast.fix_missing_locations(ast.Module(body=[mcls], type_ignores=[])), 'rpc_proxy_mixin.py', 'exec'), pns)
ptree = ast.parse((root / 'tensorrt_llm/llmapi/engine_client/rpc_proxy.py').read_text())
pcls = next(n for n in ptree.body if isinstance(n, ast.ClassDef) and n.name == 'GenerationExecutorRpcProxy')
pcls.bases = [ast.Name(id='RpcExecutorMixin', ctx=ast.Load())]
keep = {{
    '_uses_collective_shutdown', 'shutdown_remote', '_is_worker_process_gone',
    '_is_mpi_worker_world_dead', '_collect_pending_futures_on_interrupt',
    '_probe_mpi_worker_world_dead',
    '_abandon_mpi_session', '_register_shared_pool_exit_hook',
    '_release_exit_hooks_if_clean', '_release_shared_pool_at_exit', '_wait_for_worker_futures',
    'shutdown', '_shutdown_collective', '_shutdown_rank_local',
}}
pcls.body = [n for n in pcls.body if isinstance(n, ast.FunctionDef) and n.name in keep]
exec(compile(ast.fix_missing_locations(ast.Module(body=[pcls], type_ignores=[])), 'rpc_proxy.py', 'exec'), pns)
Proxy = pns['GenerationExecutorRpcProxy']
Proxy._COLLECTIVE_SHUTDOWN_TIMEOUT_S = 300.0
Proxy._RANK_LOCAL_SHUTDOWN_TIMEOUT_S = 30.0
Proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02

# Simulate mpi4py.futures._core.THREADS_QUEUES + its threading._register_atexit join_threads hook.
fake_core = SimpleNamespace(THREADS_QUEUES={{}}, threading=threading)
sys.modules['mpi4py.futures._core'] = fake_core

mgr_started = threading.Event()
mgr_stop = threading.Event()

def _start_manager():
    thread = fake_core.threading.Thread(
        target=lambda: (mgr_started.set(), mgr_stop.wait()),
        name='fake-mpi-pool-manager',
    )
    thread.daemon = False
    thread.start()
    return thread

mgr_thread = ns['_start_mpi_pool_with_daemon_manager'](_start_manager)
assert mgr_thread.daemon == (sys.version_info >= (3, 13))
assert fake_core.threading is threading
assert mgr_started.wait(timeout=2.0)
fake_core.THREADS_QUEUES[mgr_thread] = object()

def _fake_mpi4py_join_threads():
    for t in list(fake_core.THREADS_QUEUES.keys()):
        t.join()

threading._register_atexit(_fake_mpi4py_join_threads)

fut = concurrent.futures.Future()
second = concurrent.futures.Future() if mode == 'collective_mixed_retry_error' else None
if mode == 'collective_error':
    fut.set_exception(RuntimeError('worker failed'))

s = MpiPoolSession()
s.n_workers = 2
s._wait_shutdown = False
s._pool_dead = False
s.mpi_pool = SimpleNamespace(
    shutdown=lambda wait=True: None,
    _shutdown=False,
    _pool=SimpleNamespace(thread=mgr_thread),
)

p = Proxy()
p.llm_args = SimpleNamespace()
p._shutdown_event = threading.Event()
p._shutdown_lock = threading.Lock()
p._get_shutdown_lock = lambda lock=p._shutdown_lock: lock
p._close_request_admission = lambda: None
p._close_rpc_client = lambda: None
p._rpc_client_close_pending = False
p._stop_main_loop = lambda: None
p._main_loop_join_pending = False
p.main_loop = None
p.main_loop_task_obj = None
p.main_loop_thread = None
p._owns_mpi_session = False
p.mpi_session = s
p.worker_futures = [fut, second] if mode == 'collective_mixed_retry_error' else [fut]
p.rpc_client = SimpleNamespace(
    shutdown=lambda: SimpleNamespace(remote=lambda **k: None),
    commit_shutdown=lambda: SimpleNamespace(remote=lambda **k: None),
    close=lambda: None,
)
p._register_shared_pool_exit_hook()
atexit.register(p.shutdown)

if mode == 'collective_error':
    try:
        p.shutdown()
        raise AssertionError('expected RuntimeError')
    except RuntimeError as exc:
        assert str(exc) == 'worker failed'
    assert p.mpi_session is None
    p_ref = weakref.ref(p)
    del p
    import gc
    gc.collect()
    assert p_ref() is None, 'completed shutdown must release strong exit-hook refs'
    mgr_stop.set()
    mgr_thread.join(timeout=2.0)
elif mode == 'collective_retry_error':
    try:
        p.shutdown()
        raise AssertionError('expected TimeoutError')
    except TimeoutError:
        pass
    fut.set_exception(RuntimeError('worker failed'))
    try:
        p.shutdown()
        raise AssertionError('expected RuntimeError on retry')
    except RuntimeError as exc:
        assert str(exc) == 'worker failed'
    assert p.mpi_session is None
    p_ref = weakref.ref(p)
    del p
    import gc
    gc.collect()
    assert p_ref() is None, 'completed retry must release strong exit-hook refs'
    mgr_stop.set()
    mgr_thread.join(timeout=2.0)
elif mode == 'collective_mixed_retry_error':
    try:
        p.shutdown()
        raise AssertionError('expected TimeoutError on attempt 1')
    except TimeoutError:
        pass
    fut.set_exception(RuntimeError('worker failed'))
    try:
        p.shutdown()
        raise AssertionError('expected TimeoutError on retry 1 while second pending')
    except TimeoutError:
        pass
    second.set_result(None)
    try:
        p.shutdown()
        raise AssertionError('expected deferred RuntimeError on retry 2')
    except RuntimeError as exc:
        assert str(exc) == 'worker failed'
    assert p.mpi_session is None
    p.shutdown()  # subsequent idempotent shutdown succeeds cleanly
    p_ref = weakref.ref(p)
    del p
    import gc
    gc.collect()
    assert p_ref() is None, 'completed mixed retry must release strong exit-hook refs'
    mgr_stop.set()
    mgr_thread.join(timeout=2.0)
else:
    try:
        p.shutdown()
        raise AssertionError('expected TimeoutError')
    except TimeoutError:
        pass
    # Simulate caller dropping references to proxy & session after timed-out shutdown:
    # strong atexit.register(p.shutdown) and shared-pool exit holder keep both alive
    # until exit so MpiPoolSession.__del__ cannot fire shutdown_abort()/MPI_Abort;
    # _release_shared_pool_at_exit runs before _fake_mpi4py_join_threads and clears
    # THREADS_QUEUES + _shutdown_locks.
    p_ref = weakref.ref(p)
    s_ref = weakref.ref(s)
    if mode == 'closed':
        s.shutdown(wait=False)
    elif mode == 'flaky':
        orig_release = s.release_exit_joins
        def _flaky(session=s):
            session.release_exit_joins = orig_release
            raise RuntimeError('transient exit failure')
        s.release_exit_joins = _flaky
    del p, s
    import gc
    gc.collect()
    assert p_ref() is not None and s_ref() is not None, 'atexit must keep proxy and session pinned'
"""
    for mode in (
        "open",
        "closed",
        "flaky",
        "collective_error",
        "collective_retry_error",
        "collective_mixed_retry_error",
    ):
        proc = subprocess.run(
            [sys.executable, "-B", "-c", sub_code, mode],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        assert proc.returncode == 0, f"mode={mode} rc={proc.returncode} stderr={proc.stderr}"
        assert "Exception ignored" not in proc.stderr and "Traceback" not in proc.stderr, (
            f"mode={mode} unexpected stderr={proc.stderr}"
        )


def test_clean_shutdown_releases_atexit_strong_refs_for_gc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clean shutdown releases strong atexit/threading-atexit refs so proxies can be GC'd."""
    import atexit
    import concurrent.futures
    import gc
    import importlib.util
    import types
    import weakref

    fhr_name = "tensorrt_llm._torch.pyexecutor.forward_hot_reload"
    if fhr_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            fhr_name, _ROOT / "tensorrt_llm/_torch/pyexecutor/forward_hot_reload.py"
        )
        assert spec is not None and spec.loader is not None
        fhr_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fhr_mod)
        for pkg in (
            "tensorrt_llm",
            "tensorrt_llm._torch",
            "tensorrt_llm._torch.pyexecutor",
            "tensorrt_llm.llmapi",
            "tensorrt_llm.llmapi.engine_client",
        ):
            if pkg not in sys.modules:
                stub_pkg = types.ModuleType(pkg)
                stub_pkg.__path__ = []
                monkeypatch.setitem(sys.modules, pkg, stub_pkg)
        monkeypatch.setitem(sys.modules, fhr_name, fhr_mod)

    # 1. RpcProxy clean shutdown (shared pool): releases both atexit and shared-pool exit holder.
    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    session = SimpleNamespace(release_exit_joins=Mock())
    proxy.mpi_session = session
    done_future: concurrent.futures.Future = concurrent.futures.Future()
    done_future.set_result(None)
    proxy.worker_futures = [done_future]
    proxy.rpc_client = SimpleNamespace(
        shutdown=lambda: SimpleNamespace(remote=lambda **k: None),
        close=lambda: None,
    )
    proxy._register_shared_pool_exit_hook()
    atexit.register(proxy.shutdown)
    proxy_ref = weakref.ref(proxy)
    proxy.shutdown()
    del proxy
    gc.collect()
    assert proxy_ref() is None

    # 2. RayExecutor: failed cleanup keeps atexit pinned for retry; succeeding retry allows GC.
    ray = _FakeRay()
    ray_exec = _ray_executor(ray, per_layer_dynamic=False)
    ray_exec.workers = []
    close_calls = [0]

    def _flaky_close():
        close_calls[0] += 1
        if close_calls[0] == 1:
            raise RuntimeError("transient rpc close error")

    ray_exec.rpc_client = SimpleNamespace(close=_flaky_close)
    atexit.register(ray_exec.shutdown)
    ray_ref = weakref.ref(ray_exec)
    with pytest.raises(RuntimeError, match="transient rpc close error"):
        ray_exec.shutdown()
    del ray_exec
    gc.collect()
    assert ray_ref() is not None
    ray_exec = ray_ref()
    assert ray_exec is not None
    ray_exec.shutdown()
    del ray_exec
    gc.collect()
    assert ray_ref() is None

    # 3. RpcProxy __init__ failure on shared pool:
    #    - completed worker futures release the exit-hook holder so failed proxy is GC'd;
    #    - still-pending worker futures stay pinned so MpiPoolSession.__del__ cannot abort.
    import copy
    import os
    import time
    from typing import Any, Optional

    detach_exc_fn = _extract_function(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        "_detach_future_exception",
        {"copy": copy},
    )
    created_refs: list[weakref.ReferenceType] = []

    class _InitBase(_RpcExecutorMixin):
        def __init__(self, **kwargs):
            pass

        def init_rpc_executor(self):
            created_refs.append(weakref.ref(self))
            self.hmac_key = b"k"
            self._shutdown_event = threading.Event()
            self._rpc_client_close_pending = False
            self.main_loop = None
            self.main_loop_task_obj = None
            self.main_loop_thread = None
            self.rpc_client = SimpleNamespace(
                setup_engine=lambda: SimpleNamespace(
                    remote=lambda **k: (_ for _ in ()).throw(RuntimeError("setup failed"))
                ),
                shutdown=lambda: SimpleNamespace(
                    remote=lambda **k: (_ for _ in ()).throw(RuntimeError("rpc dead"))
                ),
                close=lambda: None,
            )

        def _create_mpi_session(self, n, s):
            self.mpi_session = s
            self._owns_mpi_session = False

        def launch_workers(self):
            self.worker_futures = list(self._test_futures)

    init_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        "GenerationExecutorRpcProxy",
        {
            "__init__",
            "_cleanup_failed_init",
            "_finalize_failed_init_cleanup",
            "_uses_collective_shutdown",
            "shutdown_remote",
            "setup_engine_remote",
            "_is_worker_process_gone",
            "_is_mpi_worker_world_dead",
            "_collect_pending_futures_on_interrupt",
            "_probe_mpi_worker_world_dead",
            "_abandon_mpi_session",
            "_register_shared_pool_exit_hook",
            "_register_owned_mpi_exit_abandon",
            "shutdown_complete",
            "_release_exit_hooks_if_clean",
            "_release_shared_pool_at_exit",
            "_wait_for_worker_futures",
            "shutdown",
            "_shutdown_collective",
            "_shutdown_rank_local",
        },
        {
            "__name__": "tensorrt_llm.llmapi.engine_client.rpc_proxy",
            "__package__": "tensorrt_llm.llmapi.engine_client",
            "_InitBase": _InitBase,
            "Any": Any,
            "Optional": Optional,
            "MpiSession": object,
            "PostprocWorkerConfig": lambda **k: SimpleNamespace(
                num_postprocess_workers=0, postprocess_tokenizer_dir=None
            ),
            "atexit": atexit,
            "_detach_future_exception": detach_exc_fn,
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger_debug": lambda *a, **k: None,
            "logger": SimpleNamespace(
                warning=lambda *a, **k: None,
                debug=lambda *a, **k: None,
            ),
            "os": os,
            "sys": sys,
            "threading": threading,
            "concurrent": concurrent,
            "time": time,
        },
        bases=("_InitBase",),
    )
    init_cls._COLLECTIVE_SHUTDOWN_TIMEOUT_S = 0.01
    init_cls._RANK_LOCAL_SHUTDOWN_TIMEOUT_S = 0.01
    init_cls._WORKER_SHUTDOWN_TIMEOUT_S = 0.01

    # 3a. Completed futures (even with collective shutdown_remote failing): proxy is GC'd.
    done_init_fut: concurrent.futures.Future = concurrent.futures.Future()
    done_init_fut.set_result(None)
    init_cls._test_futures = [done_init_fut]
    created_refs.clear()
    with pytest.raises(RuntimeError, match="setup failed"):
        init_cls(
            worker_kwargs={"llm_args": _llm_args(per_layer_dynamic=True)},
            model_world_size=2,
            mpi_session=SimpleNamespace(release_exit_joins=Mock()),
        )
    gc.collect()
    assert len(created_refs) == 1
    assert created_refs[0]() is None

    # 3b. Pending futures on shared pool: proxy stays pinned while workers are still
    #     running, and automatically closes client + releases strong refs once they finish.
    pending_init_fut: concurrent.futures.Future = concurrent.futures.Future()
    init_cls._test_futures = [pending_init_fut]
    created_refs.clear()
    with pytest.raises(RuntimeError, match="setup failed"):
        init_cls(
            worker_kwargs={"llm_args": _llm_args(per_layer_dynamic=False)},
            model_world_size=2,
            mpi_session=SimpleNamespace(release_exit_joins=Mock()),
        )
    gc.collect()
    assert len(created_refs) == 1
    assert created_refs[0]() is not None
    pending_init_fut.set_result(None)
    deadline = time.monotonic() + 2.0
    while created_refs[0]() is not None and time.monotonic() < deadline:
        gc.collect()
        time.sleep(0.01)
    assert created_refs[0]() is None

    # 3c. Offloaded cleanup runs off the ThreadPoolExecutor worker thread so dropping the
    #     last reference to an external MpiCommSession in __del__ can join that worker
    #     thread without raising RuntimeError("cannot join current thread").
    del_errors: list[BaseException] = []
    del_done = threading.Event()
    worker_thread_id: list[int] = []

    class _JoiningSession:
        def __init__(self, executor: concurrent.futures.ThreadPoolExecutor):
            self._executor = executor

        def release_exit_joins(self) -> None:
            pass

        def __del__(self) -> None:
            try:
                assert threading.get_ident() != worker_thread_id[0]
                self._executor.shutdown(wait=True)
            except BaseException as exc:  # pragma: no cover - regression assertion
                del_errors.append(exc)
            finally:
                del_done.set()

    gate = threading.Event()
    worker_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def _run_worker() -> None:
        worker_thread_id.append(threading.get_ident())
        gate.wait(timeout=5.0)

    worker_fut = worker_pool.submit(_run_worker)
    init_cls._test_futures = [worker_fut]
    created_refs.clear()
    joining_session = _JoiningSession(worker_pool)
    session_ref = weakref.ref(joining_session)
    with pytest.raises(RuntimeError, match="setup failed"):
        init_cls(
            worker_kwargs={"llm_args": _llm_args(per_layer_dynamic=False)},
            model_world_size=2,
            mpi_session=joining_session,
        )
    del joining_session
    gc.collect()
    assert created_refs[0]() is not None
    assert session_ref() is not None
    gate.set()
    worker_fut.result(timeout=2.0)
    assert del_done.wait(timeout=2.0), "offloaded cleanup did not finalize session"
    assert del_errors == []
    deadline = time.monotonic() + 2.0
    while (created_refs[0]() is not None or session_ref() is not None) and (
        time.monotonic() < deadline
    ):
        gc.collect()
        time.sleep(0.01)
    assert created_refs[0]() is None
    assert session_ref() is None

    # 3d. If Thread.start() raises RuntimeError while not finalizing, stay pinned instead
    #     of running finalization synchronously on the worker thread (avoiding self-join).
    del_errors.clear()
    del_done.clear()
    worker_thread_id.clear()
    gate2 = threading.Event()
    worker_pool2 = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def _run_worker2() -> None:
        worker_thread_id.append(threading.get_ident())
        gate2.wait(timeout=5.0)

    worker_fut2 = worker_pool2.submit(_run_worker2)
    init_cls._test_futures = [worker_fut2]
    created_refs.clear()
    joining_session2 = _JoiningSession(worker_pool2)
    session_ref2 = weakref.ref(joining_session2)
    orig_start = threading.Thread.start

    def _fail_cleanup_thread_start(self_thread: threading.Thread) -> None:
        if self_thread.name == "rpc_failed_init_cleanup":
            raise RuntimeError("cannot start new thread")
        return orig_start(self_thread)

    threading.Thread.start = _fail_cleanup_thread_start
    try:
        with pytest.raises(RuntimeError, match="setup failed"):
            init_cls(
                worker_kwargs={"llm_args": _llm_args(per_layer_dynamic=False)},
                model_world_size=2,
                mpi_session=joining_session2,
            )
        del joining_session2
        callbacks_done = threading.Event()
        worker_fut2.add_done_callback(lambda _f: callbacks_done.set())
        gate2.set()
        worker_fut2.result(timeout=2.0)
        assert callbacks_done.wait(timeout=2.0)
        gc.collect()
        assert del_errors == []
        assert not del_done.is_set()
        assert created_refs[0]() is not None
        assert session_ref2() is not None
    finally:
        threading.Thread.start = orig_start
        pinned2 = created_refs[0]()
        if pinned2 is not None:
            pinned2._finalize_failed_init_cleanup()
            del pinned2
        gc.collect()
    assert del_done.wait(timeout=2.0)
    assert del_errors == []
    assert created_refs[0]() is None
    assert session_ref2() is None


def test_rpc_rank_local_shared_session_concurrent_retry_preserves_failed_release_exit_joins() -> (
    None
):
    """Concurrent shutdown during failed release_exit_joins() on a dead pool preserves MPI abandon retry."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02
    proxy.rpc_client = _RpcClient([])
    proxy.rpc_client.close = Mock()
    stuck_future: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [stuck_future]

    release_entered = threading.Event()
    resume_release = threading.Event()
    release_attempts = 0

    def flaky_release() -> None:
        nonlocal release_attempts
        release_attempts += 1
        if release_attempts == 1:
            release_entered.set()
            assert resume_release.wait(timeout=5)
            raise RuntimeError("release_exit_joins failed")

    session = SimpleNamespace(
        shutdown=Mock(),
        abandon=Mock(),
        release_exit_joins=flaky_release,
        check_worker_error=Mock(return_value=RuntimeError("pool died")),
    )
    proxy.mpi_session = session

    first_errors: list[BaseException] = []

    def first_shutdown() -> None:
        try:
            proxy.shutdown()
        except BaseException as exc:
            first_errors.append(exc)

    thread = threading.Thread(target=first_shutdown)
    thread.start()
    try:
        assert release_entered.wait(timeout=5)
        # Worker completes and a concurrent caller invokes shutdown() while
        # thread 1 is still inside release_exit_joins().
        stuck_future.set_result(None)
        proxy.shutdown()
        assert proxy.mpi_session is session
    finally:
        resume_release.set()
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert len(first_errors) == 1 and isinstance(first_errors[0], TimeoutError)
    assert proxy.mpi_session is session
    assert proxy._worker_futures_wait_pending is True
    assert proxy._mpi_session_abandon_pending is True

    # Retry converges both the now-finished worker future and the failed release_exit_joins().
    proxy.shutdown()
    assert release_attempts == 2
    assert proxy.mpi_session is None
    assert not proxy._worker_futures_wait_pending
    assert not proxy._mpi_session_abandon_pending


@pytest.mark.parametrize("interrupt_on_retry", [False, True])
def test_rpc_rank_local_worker_wait_interrupt_preserves_retry_and_closes_client(
    monkeypatch: pytest.MonkeyPatch,
    interrupt_on_retry: bool,
) -> None:
    """BaseException during worker-future wait preserves MPI/worker retry state and still closes RPC client."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02
    proxy.rpc_client = _RpcClient([])
    proxy.rpc_client.close = Mock()
    stuck_future: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [stuck_future]

    release_attempts = 0

    def flaky_release() -> None:
        nonlocal release_attempts
        release_attempts += 1
        if release_attempts == 1:
            raise RuntimeError("release_exit_joins failed")

    session = SimpleNamespace(
        shutdown=Mock(),
        abandon=Mock(),
        release_exit_joins=flaky_release,
        check_worker_error=Mock(return_value=RuntimeError("pool died")),
    )
    proxy.mpi_session = session

    orig_wait = concurrent.futures.wait
    wait_calls = 0

    def interrupting_wait(fs, timeout=None, return_when=concurrent.futures.ALL_COMPLETED):
        nonlocal wait_calls
        wait_calls += 1
        target_call = 2 if interrupt_on_retry else 1
        if wait_calls == target_call:
            raise KeyboardInterrupt("wait interrupted")
        return orig_wait(fs, timeout=timeout, return_when=return_when)

    monkeypatch.setattr(concurrent.futures, "wait", interrupting_wait)

    if interrupt_on_retry:
        # First call times out on a dead pool and fails release_exit_joins; RPC client closes.
        with pytest.raises(TimeoutError, match="RPC MPI worker future"):
            proxy.shutdown()
        assert proxy.mpi_session is session
        assert proxy._worker_futures_wait_pending is True
        assert proxy._mpi_session_abandon_pending is True
        proxy.rpc_client.close.assert_called_once()

        # Retry is interrupted inside worker wait; retry flags and session must remain intact.
        with pytest.raises(KeyboardInterrupt, match="wait interrupted"):
            proxy.shutdown()
        assert proxy.mpi_session is session
        assert proxy._worker_futures_wait_pending is True
        assert not proxy._mpi_session_abandon_pending
        assert release_attempts == 2
    else:
        # First call is interrupted inside worker wait; release_exit_joins and RPC close still run.
        with pytest.raises(KeyboardInterrupt, match="wait interrupted"):
            proxy.shutdown()
        assert proxy.mpi_session is session
        assert proxy._worker_futures_wait_pending is True
        assert proxy._mpi_session_abandon_pending is True
        assert release_attempts == 1
        proxy.rpc_client.close.assert_called_once()

    # Once the worker future finishes, a subsequent shutdown() converges cleanly.
    stuck_future.set_result(None)
    proxy.shutdown()
    assert proxy.mpi_session is None
    assert not proxy._worker_futures_wait_pending
    assert not proxy._mpi_session_abandon_pending
    assert release_attempts == 2
    proxy.rpc_client.close.assert_called_once()


def test_rpc_server_completes_commit_only_after_response_send():
    source = _ROOT / "tensorrt_llm/executor/rpc/rpc_server.py"
    tree = ast.parse(source.read_text())
    server = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RPCServer"
    )
    process = next(
        node
        for node in server.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "_process_requests"
    )
    send_line = min(
        node.lineno
        for node in ast.walk(process)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_send_response"
    )
    complete_line = min(
        node.lineno
        for node in ast.walk(process)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "complete_commit"
    )
    method_source = ast.get_source_segment(source.read_text(), process)

    assert send_line < complete_line
    assert 'req.method_name == "commit_shutdown"' in method_source
    assert "response.error is None" in method_source


def test_symm_buffer_release_retains_failures_for_retry():
    cache = {
        "failed": ("bad", object()),
        "released": ("good", object()),
    }
    attempts = {"bad": 0}

    def free(buffer):
        if buffer == "bad" and attempts["bad"] == 0:
            attempts["bad"] += 1
            raise RuntimeError("destroy failed")
        return 16

    release = _extract_function(
        _ROOT / "tensorrt_llm/_torch/moe/fused_moe/mega_moe/mega_moe_deepgemm.py",
        "release_symm_buffer_cache",
        {
            "_MEGA_MOE_SYMM_BUFFER_CACHE": cache,
            "_free_symm_buffer": free,
            "logger": SimpleNamespace(
                error=lambda *args, **kwargs: None, info=lambda *args, **kwargs: None
            ),
        },
    )

    with pytest.raises(RuntimeError, match="failed to release 1"):
        release()
    assert list(cache) == ["failed"]

    release()
    assert cache == {}


def test_mpi_worker_retries_symm_release_before_destroying_process_group():
    events = []
    module_name = "test_retryable_megamoe_symm_release"
    release_attempts = 0

    def release_symm_buffer_cache():
        nonlocal release_attempts
        release_attempts += 1
        events.append("release_symm")
        if release_attempts == 1:
            raise RuntimeError("symm release failed")

    mega_moe = types.ModuleType(module_name)
    mega_moe.release_symm_buffer_cache = release_symm_buffer_cache
    fake_distributed = types.ModuleType("torch.distributed")
    fake_distributed.is_initialized = lambda: True
    fake_distributed.destroy_process_group = lambda: events.append("destroy_pg")
    fake_torch = types.ModuleType("torch")
    fake_torch.distributed = fake_distributed
    fake_torch.cuda = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    previous = {name: sys.modules.get(name) for name in (module_name, "torch", "torch.distributed")}
    sys.modules[module_name] = mega_moe
    sys.modules["torch"] = fake_torch
    sys.modules["torch.distributed"] = fake_distributed
    try:
        worker_cls = _extract_class(
            _ROOT / "tensorrt_llm/executor/worker.py",
            "GenerationExecutorWorker",
            {"shutdown"},
            {
                "uses_collective_shutdown": _uses_collective_shutdown,
                "logger_debug": lambda *args, **kwargs: None,
                "mpi_rank": lambda: 0,
                "mpi_comm": lambda: SimpleNamespace(allgather=lambda value: [value]),
                "sys": sys,
                "_MEGA_MOE_DEEPGEMM_MODULE": module_name,
                "_MEGA_MOE_CUTEDSL_MODULE": "missing_symm_retry_cutedsl",
                "_PY_EXECUTOR_MODULE": "missing_symm_retry_py_exec",
                "gc": SimpleNamespace(collect=lambda: events.append("gc")),
            },
        )
        engine = SimpleNamespace(
            shutdown_all_ranks=True,
            can_enqueue_requests=lambda: False,
            shutdown=lambda: events.append("engine_shutdown"),
            terminal_cleanup=lambda *, local_safe: events.append(("terminal_cleanup", local_safe)),
        )
        worker = worker_cls()
        worker.doing_shutdown = False
        worker.rpc_server = None
        worker.engine = engine
        worker.llm_args = _llm_args(backend="pytorch")
        worker._handle_background_error = lambda: events.append("background")

        with pytest.raises(RuntimeError, match="symm release failed"):
            worker.shutdown()
        assert events == [
            "engine_shutdown",
            ("terminal_cleanup", True),
            "release_symm",
        ]
        assert worker.engine is engine
        assert not worker.doing_shutdown

        worker.shutdown()
        assert events == [
            "engine_shutdown",
            ("terminal_cleanup", True),
            "release_symm",
            ("terminal_cleanup", True),
            "release_symm",
            "destroy_pg",
            "gc",
            "empty_cache",
            "background",
        ]
        assert worker.engine is None
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def test_mpi_worker_peer_cleanup_failure_blocks_later_collectives():
    events = []
    outcomes = [
        [None, "RuntimeError: peer cleanup failed"],
        [None, None],
        [None, None],
    ]

    class Comm:
        def allgather(self, value):
            events.append(("allgather", value))
            return outcomes.pop(0)

    fake_distributed = types.ModuleType("torch.distributed")
    fake_distributed.is_initialized = lambda: True
    fake_distributed.destroy_process_group = lambda: events.append("destroy_pg")
    fake_torch = types.ModuleType("torch")
    fake_torch.distributed = fake_distributed
    fake_torch.cuda = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    previous = {name: sys.modules.get(name) for name in ("torch", "torch.distributed")}
    sys.modules["torch"] = fake_torch
    sys.modules["torch.distributed"] = fake_distributed
    try:
        worker_cls = _extract_class(
            _ROOT / "tensorrt_llm/executor/worker.py",
            "GenerationExecutorWorker",
            {"shutdown"},
            {
                "uses_collective_shutdown": _uses_collective_shutdown,
                "logger_debug": lambda *args, **kwargs: None,
                "mpi_rank": lambda: 0,
                "mpi_comm": lambda: Comm(),
                "sys": sys,
                "_MEGA_MOE_DEEPGEMM_MODULE": "missing_peer_failure_megamoe",
                "_MEGA_MOE_CUTEDSL_MODULE": "missing_peer_failure_cutedsl",
                "_PY_EXECUTOR_MODULE": "missing_peer_failure_py_exec",
                "gc": SimpleNamespace(collect=lambda: events.append("gc")),
            },
        )
        engine = SimpleNamespace(
            shutdown_all_ranks=True,
            can_enqueue_requests=lambda: False,
            shutdown=lambda: events.append("engine_shutdown"),
            terminal_cleanup=lambda *, local_safe: events.append(("terminal_cleanup", local_safe)),
        )
        worker = worker_cls()
        worker.doing_shutdown = False
        worker.rpc_server = None
        worker.engine = engine
        worker.llm_args = _llm_args(backend="pytorch")
        worker._handle_background_error = lambda: events.append("background")

        with pytest.raises(RuntimeError, match="rank 1.*peer cleanup failed"):
            worker.shutdown()
        assert events == [
            "engine_shutdown",
            ("terminal_cleanup", True),
            ("allgather", None),
        ]
        assert worker.engine is engine
        assert not worker.doing_shutdown

        worker.shutdown()
        assert events == [
            "engine_shutdown",
            ("terminal_cleanup", True),
            ("allgather", None),
            ("terminal_cleanup", True),
            ("allgather", None),
            ("allgather", None),
            "destroy_pg",
            "gc",
            "empty_cache",
            "background",
        ]
        assert outcomes == []
        assert worker.engine is None
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def test_mpi_worker_background_error_keeps_shutdown_committed(monkeypatch):
    cleanups = []
    fake_distributed = types.ModuleType("torch.distributed")
    fake_distributed.is_initialized = lambda: True
    fake_distributed.destroy_process_group = lambda: None
    fake_torch = types.ModuleType("torch")
    fake_torch.distributed = fake_distributed
    fake_torch.cuda = SimpleNamespace(empty_cache=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_distributed)
    worker_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/worker.py",
        "GenerationExecutorWorker",
        {"shutdown"},
        {
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger_debug": lambda *args, **kwargs: None,
            "mpi_rank": lambda: 0,
            "mpi_comm": lambda: SimpleNamespace(allgather=lambda value: [value]),
            "sys": sys,
            "_MEGA_MOE_DEEPGEMM_MODULE": "missing_background_error_megamoe",
            "_MEGA_MOE_CUTEDSL_MODULE": "missing_background_error_cutedsl",
            "_PY_EXECUTOR_MODULE": "missing_background_error_py_exec",
            "gc": SimpleNamespace(collect=lambda: None),
        },
    )
    worker = worker_cls()
    worker.doing_shutdown = False
    worker.rpc_server = None
    worker.engine = SimpleNamespace(
        shutdown_all_ranks=True,
        can_enqueue_requests=lambda: False,
        shutdown=lambda: None,
        terminal_cleanup=lambda *, local_safe: cleanups.append(local_safe),
    )
    worker.llm_args = _llm_args(backend="pytorch")

    def background_error():
        raise RuntimeError("background")

    worker._handle_background_error = background_error

    with pytest.raises(RuntimeError, match="background"):
        worker.shutdown()
    # Peers have committed teardown; a retry must not re-enter its collectives.
    assert worker.doing_shutdown and worker.engine is None
    worker.shutdown()
    assert cleanups == [True]


def test_mpi_worker_without_per_layer_eplb_keeps_best_effort_teardown(monkeypatch):
    events = []
    module_name = "test_best_effort_megamoe_symm_release"

    def release_symm_buffer_cache():
        events.append("release_symm")
        raise RuntimeError("symm release failed")

    def no_collectives():
        raise AssertionError("rank-local teardown must not enter MPI collectives")

    mega_moe = types.ModuleType(module_name)
    mega_moe.release_symm_buffer_cache = release_symm_buffer_cache
    fake_distributed = types.ModuleType("torch.distributed")
    fake_distributed.is_initialized = lambda: True
    fake_distributed.destroy_process_group = lambda: events.append("destroy_pg")
    fake_torch = types.ModuleType("torch")
    fake_torch.distributed = fake_distributed
    fake_torch.cuda = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))
    monkeypatch.setitem(sys.modules, module_name, mega_moe)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_distributed)
    worker_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/worker.py",
        "GenerationExecutorWorker",
        {"shutdown", "_shutdown_rank_local"},
        {
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger_debug": lambda *args, **kwargs: None,
            "logger": SimpleNamespace(error=lambda *args, **kwargs: events.append("logged")),
            "mpi_rank": lambda: 0,
            "mpi_comm": no_collectives,
            "sys": sys,
            "_MEGA_MOE_DEEPGEMM_MODULE": module_name,
            "_MEGA_MOE_CUTEDSL_MODULE": "missing_best_effort_cutedsl",
            "_PY_EXECUTOR_MODULE": "missing_best_effort_py_exec",
            "gc": SimpleNamespace(collect=lambda: events.append("gc")),
        },
    )
    worker = worker_cls()
    worker.doing_shutdown = False
    worker.rpc_server = None
    worker.engine = SimpleNamespace(
        can_enqueue_requests=lambda: False,
        shutdown=lambda: events.append("engine_shutdown"),
        local_cleanup=lambda: events.append("local_cleanup"),
        terminal_cleanup=lambda **kwargs: events.append("terminal_cleanup"),
    )
    worker.llm_args = _llm_args(per_layer_dynamic=False, backend="pytorch")
    worker._handle_background_error = lambda: events.append("background")

    worker.shutdown()

    assert events == [
        "engine_shutdown",
        "local_cleanup",
        "release_symm",
        "logged",
        "destroy_pg",
        "gc",
        "empty_cache",
        "background",
    ]
    assert worker.doing_shutdown and worker.engine is None


@pytest.mark.parametrize(
    "per_layer_dynamic, expected_calls",
    [
        (False, ["shutdown", "local_cleanup"]),
        (True, ["shutdown", ("terminal_cleanup", True)]),
    ],
    ids=["rank_local", "collective"],
)
def test_mpi_worker_teardown_frees_engine_before_empty_cache(
    monkeypatch: pytest.MonkeyPatch,
    per_layer_dynamic: bool,
    expected_calls: list[str | tuple[str, bool]],
) -> None:
    """The MPI worker teardown frees the engine before it returns GPU memory.

    A long-lived MPI worker hosts successive LLMs, so GPU memory that the engine
    still holds when ``empty_cache()`` runs carries into the next LLM.
    """

    class CyclicEngine:
        # The self-reference makes the engine collectable only by the garbage
        # collector, as for an executor whose threads and callbacks point back
        # at it.
        shutdown_all_ranks = True

        def __init__(self) -> None:
            self.cycle = self
            self.calls: list[str | tuple[str, bool]] = []

        def can_enqueue_requests(self) -> bool:
            return False

        def shutdown(self) -> None:
            self.calls.append("shutdown")

        def local_cleanup(self) -> None:
            self.calls.append("local_cleanup")

        def terminal_cleanup(self, *, local_safe: bool) -> None:
            self.calls.append(("terminal_cleanup", local_safe))

    engine = CyclicEngine()
    engine_ref = weakref.ref(engine)
    engine_calls = engine.calls
    engine_alive_at_empty_cache = []
    fake_distributed = types.ModuleType("torch.distributed")
    fake_distributed.is_initialized = lambda: False
    fake_torch = types.ModuleType("torch")
    fake_torch.distributed = fake_distributed
    fake_torch.cuda = SimpleNamespace(
        empty_cache=lambda: engine_alive_at_empty_cache.append(engine_ref() is not None)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_distributed)
    worker_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/worker.py",
        "GenerationExecutorWorker",
        {"shutdown", "_shutdown_rank_local"},
        {
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger_debug": lambda *args, **kwargs: None,
            "mpi_rank": lambda: 0,
            "mpi_comm": lambda: SimpleNamespace(allgather=lambda value: [value]),
            "sys": sys,
            "_MEGA_MOE_DEEPGEMM_MODULE": "missing_teardown_gc_megamoe",
            "_MEGA_MOE_CUTEDSL_MODULE": "missing_teardown_gc_cutedsl",
            "_PY_EXECUTOR_MODULE": "missing_teardown_gc_py_exec",
            "gc": gc,
        },
    )
    worker = worker_cls()
    worker.doing_shutdown = False
    worker.rpc_server = None
    worker.engine = engine
    del engine
    worker.llm_args = _llm_args(per_layer_dynamic=per_layer_dynamic, backend="pytorch")
    worker._handle_background_error = lambda: None

    # Only the teardown's own collection may free the engine.
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        worker.shutdown()
    finally:
        if gc_was_enabled:
            gc.enable()

    assert engine_calls == expected_calls
    assert engine_alive_at_empty_cache == [False]
    assert worker.engine is None


def test_finalizer_does_not_retry_a_failed_collective_shutdown():
    calls = []
    worker_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/base_worker.py", "BaseWorker", {"__del__"}, {}
    )
    worker = worker_cls()
    worker.shutdown = lambda: calls.append("shutdown")

    worker._collective_shutdown_failed = True
    worker.__del__()
    assert calls == []

    worker._collective_shutdown_failed = False
    worker.__del__()
    assert calls == ["shutdown"]
    worker.shutdown = lambda: None


def test_ray_shutdown_placement_group_failure_still_closes_rpc_client() -> None:
    """If remove_placement_group() raises, RayExecutor.shutdown() still closes rpc_client."""
    pg_error = RuntimeError("placement group removal failed")
    ray = _FakeRay()
    ray.is_initialized = lambda: True
    ray.util.remove_placement_group = Mock(side_effect=pg_error)
    worker = _RayWorker([_Ref([None])])
    executor = _ray_executor(ray, per_layer_dynamic=False)
    executor.workers = [worker]
    executor.placement_group = object()
    executor.rpc_client.close = Mock()

    with pytest.raises(RuntimeError) as raised:
        executor.shutdown()

    assert raised.value is pg_error
    executor.rpc_client.close.assert_called_once()


def test_concurrent_rpc_proxy_shutdown_executes_remote_teardown_once() -> None:
    """Two threads calling GenerationExecutorRpcProxy.shutdown() concurrently run remote shutdown once."""
    import concurrent.futures

    barrier = threading.Barrier(2)
    remote_calls = 0
    remote_lock = threading.Lock()
    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy.rpc_client = SimpleNamespace(close=lambda: None)

    def _remote_shutdown():
        nonlocal remote_calls
        with remote_lock:
            remote_calls += 1

    proxy.shutdown_remote = _remote_shutdown

    def _run():
        barrier.wait(timeout=2.0)
        proxy.shutdown()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run) for _ in range(2)]
        for fut in futs:
            fut.result(timeout=5.0)

    assert remote_calls == 1


def test_concurrent_ray_executor_shutdown_executes_worker_teardown_once() -> None:
    """Two threads calling RayExecutor.shutdown() concurrently run worker shutdown once."""
    import concurrent.futures

    barrier = threading.Barrier(2)
    ray = _FakeRay()
    worker = _RayWorker([_Ref([None])])
    executor = _ray_executor(ray, per_layer_dynamic=True)
    executor.workers = [worker]

    def _run():
        barrier.wait(timeout=2.0)
        executor.shutdown()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_run) for _ in range(2)]
        for fut in futs:
            fut.result(timeout=5.0)

    assert worker.shutdown.calls == 1
    assert ray.killed == [worker]


def test_ray_collective_partial_submission_failure_reopens_retry_and_preserves_refs() -> None:
    """Synchronous .remote() failure clears _shutdown_event and preserves already-submitted refs."""
    ray = _FakeRay()
    submit_err = RuntimeError("rank 1 remote submission failed")
    rank0 = _RayWorker([_Ref([None])])

    class _FlakySubmitWorker:
        def __init__(self) -> None:
            self.calls = 0
            self.ref = _Ref([None])
            self.shutdown = SimpleNamespace(remote=self._remote)

        def _remote(self):
            self.calls += 1
            if self.calls == 1:
                raise submit_err
            return self.ref

    rank1 = _FlakySubmitWorker()
    executor = _ray_executor(ray, per_layer_dynamic=True)
    executor.workers = [rank0, rank1]

    with pytest.raises(RuntimeError) as raised:
        executor.shutdown()
    assert raised.value is submit_err
    assert not executor._shutdown_event.is_set()
    assert rank0.shutdown.calls == 1
    assert rank1.calls == 1
    assert executor._pending_shutdown_refs[0] is not None
    assert executor._pending_shutdown_refs[1] is None
    assert ray.killed == []

    # Retry submits only rank 1 and reuses rank 0's pending ref.
    executor.shutdown()
    assert rank0.shutdown.calls == 1
    assert rank1.calls == 2
    assert ray.killed == [rank0, rank1]


def test_rpc_rank_local_client_close_failure_publishes_retry_once() -> None:
    """Client close failure in rank-local shutdown does not double-publish retry permission."""
    close_calls = 0
    second_entered = threading.Event()
    release_second = threading.Event()
    close_err = ConnectionError("first close failed")

    def flaky_close() -> None:
        nonlocal close_calls
        close_calls += 1
        if close_calls == 1:
            raise close_err
        if close_calls == 2:
            second_entered.set()
            assert release_second.wait(timeout=5)

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy.rpc_client = _RpcClient([])
    proxy.rpc_client.close = flaky_close
    proxy.mpi_session = SimpleNamespace(shutdown=Mock())

    with pytest.raises(ConnectionError) as raised:
        proxy.shutdown()
    assert raised.value is close_err
    assert proxy._rpc_client_close_pending is True

    t2 = threading.Thread(target=proxy.shutdown)
    t2.start()
    try:
        assert second_entered.wait(timeout=5)
        # While T2 is running the single claimed retry, T3 must NOT start a third close.
        proxy.shutdown()
        assert close_calls == 2
    finally:
        release_second.set()
        t2.join(timeout=5)
    assert close_calls == 2
    assert not proxy._rpc_client_close_pending


def test_ray_placement_group_cleanup_failure_retries_only_ray_resources_without_rerunning_workers():
    """Placement-group cleanup failure closes rpc_client and lets retry finish Ray cleanup only."""
    ray = _FakeRay()
    ray.is_initialized = lambda: True
    pg_calls = 0
    ray_shutdown_calls = 0
    wait_calls = 0

    def flaky_remove_pg(pg):
        nonlocal pg_calls
        pg_calls += 1
        if pg_calls == 1:
            raise RuntimeError("pg remove failed")

    def count_ray_shutdown():
        nonlocal ray_shutdown_calls
        ray_shutdown_calls += 1

    def count_wait(timeout):
        nonlocal wait_calls
        del timeout
        wait_calls += 1

    ray.util = SimpleNamespace(remove_placement_group=flaky_remove_pg)
    ray.shutdown = count_ray_shutdown

    worker = _RayWorker([_Ref([None])])
    executor = _ray_executor(ray)
    executor.workers = [worker]
    executor.placement_group = object()
    executor.has_start_local_cluser = True
    executor._wait_for_cluster_resource_release = count_wait
    rpc_close = Mock()
    executor.rpc_client = SimpleNamespace(close=rpc_close)

    with pytest.raises(RuntimeError, match="pg remove failed"):
        executor.shutdown()

    assert worker.shutdown.calls == 1
    assert ray.killed == [worker]
    assert executor.workers is None
    assert rpc_close.call_count == 1
    assert executor.placement_group is not None
    assert executor._ray_resources_cleanup_pending is True
    assert wait_calls == 0
    assert ray_shutdown_calls == 0

    # Retry skips worker shutdown and rpc_client.close(), finishing Ray resource cleanup.
    executor.shutdown()
    assert worker.shutdown.calls == 1
    assert rpc_close.call_count == 1
    assert pg_calls == 2
    assert wait_calls == 1
    assert ray_shutdown_calls == 1
    assert executor.placement_group is None
    assert executor.has_start_local_cluser is False
    assert executor._ray_resources_cleanup_pending is False


def test_rpc_mixin_shutdown_closes_admission_and_terminates_pending_results():
    """Shutdown stops admitting new requests and wakes both sync and async pending results."""
    sync_q = []

    class _PlainQueue:
        def put(self, item):
            sync_q.append(item)

    async_q = _FakeSyncQueue(loop=object())

    mixin_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy_mixin.py",
        "RpcExecutorMixin",
        {"_get_admission_lock", "_close_request_admission", "submit"},
        {
            "threading": threading,
            "Any": object,
            "_SyncQueue": _FakeSyncQueue,
            "ErrorResponse": _FakeErrorResponse,
            "RequestError": RuntimeError,
            "GenerationRequest": object,
            "GenerationResult": lambda req, **kwargs: SimpleNamespace(
                request=req, queue=_PlainQueue()
            ),
            "nvtx_range_debug": lambda *a, **k: __import__("contextlib").nullcontext(),
            "logger": SimpleNamespace(warning=lambda *args, **kwargs: None),
        },
    )
    inst = mixin_cls()
    inst._accepting_requests = True
    inst._shutdown_event = threading.Event()
    inst._results = {
        1: SimpleNamespace(queue=_PlainQueue()),
        2: SimpleNamespace(queue=async_q),
    }
    inst._get_next_client_id = lambda: 3
    inst._get_logprob_params = lambda req: None
    inst._handle_background_error = lambda: None
    inst.rpc_client = SimpleNamespace(submit=lambda req: SimpleNamespace(remote=lambda **kw: None))

    inst._close_request_admission()

    assert inst._results == {}
    assert len(sync_q) == 1 and sync_q[0].client_id == 1
    assert len(async_q.items) == 1 and async_q.items[0].client_id == 2
    assert async_q.notified is True

    # Even if collective shutdown retry clears _shutdown_event, admission stays closed.
    inst._shutdown_event.clear()
    req = SimpleNamespace(
        id=None,
        prompt_adapter_request=None,
        disaggregated_params=None,
        set_id=lambda v: None,
    )
    with pytest.raises(RuntimeError, match="Executor is shutting down"):
        inst.submit(req)


def test_rpc_mixin_handle_responses_concurrent_with_shutdown_notifies_all_enqueued_results():
    """Interleaving handle_responses with _close_request_admission neither raises KeyError nor drops notifies."""
    released: list[object] = []
    entered_r1 = threading.Event()
    resume_r1 = threading.Event()

    def pause_before_r2(r):
        if r.client_id == 2:
            entered_r1.set()
            assert resume_r1.wait(timeout=5)
        return False

    mixin_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy_mixin.py",
        "RpcExecutorMixin",
        {"_get_admission_lock", "_close_request_admission", "handle_responses"},
        {
            "threading": threading,
            "_SyncQueue": _FakeSyncQueue,
            "AsyncQueue": SimpleNamespace(EventLoopShutdownError=RuntimeError),
            "ErrorResponse": _FakeErrorResponse,
            "PostprocWorker": SimpleNamespace(Output=type("Output", (), {})),
            "GenerationResult": object,
            "is_llm_response": pause_before_r2,
            "release_undelivered_response": released.append,
            "global_tracer": lambda: SimpleNamespace(log_instant=lambda *a: None),
            "logger": SimpleNamespace(
                warning=lambda *args, **kwargs: None, debug=lambda *args, **kwargs: None
            ),
        },
    )
    inst = mixin_cls()
    loop = object()
    q1 = _FakeSyncQueue(loop=loop)
    q2 = _FakeSyncQueue(loop=loop)
    inst._results = {1: SimpleNamespace(queue=q1), 2: SimpleNamespace(queue=q2)}

    errors: list[BaseException] = []

    def deliver():
        try:
            inst.handle_responses(
                [_FakeErrorResponse(1, "done1", 1), _FakeErrorResponse(2, "done2", 2)]
            )
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=deliver)
    t.start()
    try:
        assert entered_r1.wait(timeout=5)
        # While dispatcher is mid-batch after removing req 1, shutdown drains remaining _results (req 2).
        inst._close_request_admission()
        resume_r1.set()
        t.join(timeout=5)
    finally:
        resume_r1.set()
        t.join(timeout=5)

    assert errors == []
    assert len(q1.items) == 1 and q1.notified is True
    assert (
        len(q2.items) == 1 and q2.items[0].error_msg == "Executor shut down" and q2.notified is True
    )
    assert len(released) == 1 and released[0].client_id == 2


@pytest.mark.parametrize("executor_kind", ["rpc", "ray"])
def test_submit_accepts_unconfigured_magicmock_and_rejects_explicit_shutdown(executor_kind):
    """submit() treats only boolean True from _shutdown_event.is_set() as shutdown (MagicMock-safe)."""
    from unittest.mock import MagicMock

    if executor_kind == "rpc":
        executor_cls = _extract_class(
            _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy_mixin.py",
            "RpcExecutorMixin",
            {"submit"},
            {
                "RequestError": RuntimeError,
                "GenerationRequest": object,
                "GenerationResult": lambda req, **kwargs: SimpleNamespace(request=req),
                "nvtx_range_debug": lambda *a, **k: __import__("contextlib").nullcontext(),
            },
        )
    else:
        executor_cls = _extract_class(
            _ROOT / "tensorrt_llm/llmapi/engine_client/ray_executor.py",
            "RayExecutor",
            {"submit"},
            {
                "RequestError": RuntimeError,
                "GenerationResult": lambda req, **kwargs: SimpleNamespace(request=req),
                "nvtx_range_debug": lambda *a, **k: __import__("contextlib").nullcontext(),
            },
        )

    def _make_req():
        req = SimpleNamespace(
            id=None,
            prompt_adapter_request=None,
            disaggregated_params=None,
        )
        req.set_id = lambda v: setattr(req, "id", v)
        return req

    peer_result = object()
    proxy = MagicMock(_results={8: peer_result}, _handle_background_error=None)
    proxy._get_next_client_id.return_value = 7
    proxy._get_logprob_params.return_value = None

    req = _make_req()
    result = executor_cls.submit(proxy, req)
    proxy.rpc_client.submit.assert_called_once_with(req)
    proxy.rpc_client.submit.return_value.remote.assert_called_once_with(need_response=False)
    assert req.id == 7
    assert proxy._results == {7: result, 8: peer_result}

    # Explicit boolean True from mocked _shutdown_event.is_set() still blocks admission.
    shutting_mock = MagicMock(_results={8: peer_result}, _handle_background_error=None)
    shutting_mock._get_next_client_id.return_value = 9
    shutting_mock._get_logprob_params.return_value = None
    shutting_mock._shutdown_event.is_set.return_value = True
    with pytest.raises(RuntimeError, match="Executor is shutting down"):
        executor_cls.submit(shutting_mock, _make_req())
    shutting_mock.rpc_client.submit.assert_not_called()
    assert shutting_mock._results == {8: peer_result}

    # Real set threading.Event also blocks admission.
    ev = threading.Event()
    ev.set()
    shutting_real = MagicMock(
        _results={8: peer_result}, _handle_background_error=None, _shutdown_event=ev
    )
    shutting_real._get_next_client_id.return_value = 10
    shutting_real._get_logprob_params.return_value = None
    with pytest.raises(RuntimeError, match="Executor is shutting down"):
        executor_cls.submit(shutting_real, _make_req())
    shutting_real.rpc_client.submit.assert_not_called()
    assert shutting_real._results == {8: peer_result}


def test_mpi_worker_releases_cutedsl_megamoe_caches_before_destroying_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[object] = []
    allgather_votes: list[object] = []
    cutedsl_module_name = "test_cutedsl_megamoe_custom_op_module"
    py_executor_module_name = "test_cutedsl_py_executor_module"
    release_attempts = 0
    other_executor_live = [False]

    def release_megamoe_caches() -> None:
        nonlocal release_attempts
        release_attempts += 1
        events.append("release_cutedsl_megamoe")
        if release_attempts == 1:
            raise RuntimeError("cutedsl release failed")

    fake_cutedsl = types.ModuleType(cutedsl_module_name)
    fake_cutedsl.IS_MEGAMOE_OP_AVAILABLE = True
    fake_cutedsl.release_megamoe_caches = release_megamoe_caches
    fake_py_exec = types.ModuleType(py_executor_module_name)
    fake_py_exec.has_live_py_executors = lambda: other_executor_live[0]
    fake_distributed = types.ModuleType("torch.distributed")
    fake_distributed.is_initialized = lambda: True
    fake_distributed.destroy_process_group = lambda: events.append("destroy_pg")
    fake_torch = types.ModuleType("torch")
    fake_torch.distributed = fake_distributed
    fake_torch.cuda = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))
    monkeypatch.setitem(sys.modules, cutedsl_module_name, fake_cutedsl)
    monkeypatch.setitem(sys.modules, py_executor_module_name, fake_py_exec)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_distributed)

    def record_allgather(value: object) -> list[object]:
        allgather_votes.append(value)
        return [value]

    # 1. Collective shutdown retries CuteDSL MegaMoE release before destroying the process group.
    worker_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/worker.py",
        "GenerationExecutorWorker",
        {"shutdown", "_shutdown_rank_local"},
        {
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger_debug": lambda *args, **kwargs: None,
            "logger": SimpleNamespace(error=lambda *args, **kwargs: events.append("logged")),
            "mpi_rank": lambda: 0,
            "mpi_comm": lambda: SimpleNamespace(allgather=record_allgather),
            "sys": sys,
            "_MEGA_MOE_DEEPGEMM_MODULE": "missing_cutedsl_test_dg_module",
            "_MEGA_MOE_CUTEDSL_MODULE": cutedsl_module_name,
            "_PY_EXECUTOR_MODULE": py_executor_module_name,
            "gc": SimpleNamespace(collect=lambda: events.append("gc")),
        },
    )
    engine = SimpleNamespace(
        shutdown_all_ranks=True,
        can_enqueue_requests=lambda: False,
        shutdown=lambda: events.append("engine_shutdown"),
        terminal_cleanup=lambda *, local_safe: events.append(("terminal_cleanup", local_safe)),
    )
    worker = worker_cls()
    worker.doing_shutdown = False
    worker.rpc_server = None
    worker.engine = engine
    worker.llm_args = _llm_args(backend="pytorch")
    worker._handle_background_error = lambda: events.append("background")

    with pytest.raises(RuntimeError, match="cutedsl release failed"):
        worker.shutdown()
    assert events == ["engine_shutdown", ("terminal_cleanup", True), "release_cutedsl_megamoe"]
    assert allgather_votes == [None, "RuntimeError: cutedsl release failed"]
    assert worker.engine is engine

    worker.shutdown()
    assert events[-6:] == [
        ("terminal_cleanup", True),
        "release_cutedsl_megamoe",
        "destroy_pg",
        "gc",
        "empty_cache",
        "background",
    ]
    assert worker.engine is None

    # 2. Rank-local shutdown logs CuteDSL release failures without blocking destroy_process_group.
    events.clear()
    fake_cutedsl.release_megamoe_caches = lambda: (
        events.append("release_cutedsl_rank_local"),
        (_ for _ in ()).throw(RuntimeError("rank local failure")),
    )
    worker2 = worker_cls()
    worker2.doing_shutdown = False
    worker2.rpc_server = None
    worker2.engine = SimpleNamespace(
        shutdown_all_ranks=False,
        can_enqueue_requests=lambda: False,
        shutdown=lambda: events.append("engine_shutdown"),
        local_cleanup=lambda: events.append("local_cleanup"),
    )
    worker2.llm_args = _llm_args(per_layer_dynamic=False, backend="pytorch")
    worker2._handle_background_error = lambda: events.append("background")
    worker2.shutdown()
    assert events == [
        "engine_shutdown",
        "local_cleanup",
        "release_cutedsl_rank_local",
        "logged",
        "destroy_pg",
        "gc",
        "empty_cache",
        "background",
    ]

    # 3. When another open PyExecutor remains in the process, worker shutdown skips process-wide
    #    CuteDSL cache eviction so the sibling executor's captured graphs stay intact.
    events.clear()
    other_executor_live[0] = True
    worker3 = worker_cls()
    worker3.doing_shutdown = False
    worker3.rpc_server = None
    worker3.engine = SimpleNamespace(
        shutdown_all_ranks=False,
        can_enqueue_requests=lambda: False,
        shutdown=lambda: events.append("engine_shutdown"),
        local_cleanup=lambda: events.append("local_cleanup"),
    )
    worker3.llm_args = _llm_args(per_layer_dynamic=False, backend="pytorch")
    worker3._handle_background_error = lambda: events.append("background")
    worker3.shutdown()
    assert events == [
        "engine_shutdown",
        "local_cleanup",
        "destroy_pg",
        "gc",
        "empty_cache",
        "background",
    ]

    # 4. When CuteDSL MegaMoE is loaded with IS_MEGAMOE_OP_AVAILABLE=False (no release hook
    #    defined), both collective and rank-local shutdown complete cleanly.
    other_executor_live[0] = False
    unavailable_cutedsl = types.ModuleType(cutedsl_module_name)
    unavailable_cutedsl.IS_MEGAMOE_OP_AVAILABLE = False
    monkeypatch.setitem(sys.modules, cutedsl_module_name, unavailable_cutedsl)
    for per_layer_dynamic, expected_cleanup in (
        (True, ("terminal_cleanup", True)),
        (False, "local_cleanup"),
    ):
        events.clear()
        w = worker_cls()
        w.doing_shutdown = False
        w.rpc_server = None
        w.engine = SimpleNamespace(
            shutdown_all_ranks=per_layer_dynamic,
            can_enqueue_requests=lambda: False,
            shutdown=lambda: events.append("engine_shutdown"),
            terminal_cleanup=lambda *, local_safe: events.append(("terminal_cleanup", local_safe)),
            local_cleanup=lambda: events.append("local_cleanup"),
        )
        w.llm_args = _llm_args(per_layer_dynamic=per_layer_dynamic, backend="pytorch")
        w._handle_background_error = lambda: events.append("background")
        w.shutdown()
        assert events == [
            "engine_shutdown",
            expected_cleanup,
            "destroy_pg",
            "gc",
            "empty_cache",
            "background",
        ]
        assert w.engine is None

    # 5. Verify the live PyExecutor helper tracks open executors without iterating WeakSet.
    class _FakeExecutor:
        pass

    live_set: weakref.WeakSet[object] = weakref.WeakSet()
    has_live = _extract_function(
        _ROOT / "tensorrt_llm/_torch/pyexecutor/py_executor.py",
        "has_live_py_executors",
        {"_LIVE_EXECUTORS": live_set},
    )
    open_ex = _FakeExecutor()
    assert not has_live()
    live_set.add(open_ex)
    assert has_live()
    live_set.discard(open_ex)
    assert not has_live()


def _extract_proxy_abort_classes():
    import contextlib
    import time
    from typing import Callable, Optional

    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"

    class _RequestSendCancelled(Exception):
        pass

    class _StrictProtoWireError(Exception):
        pass

    class _GenerationRequest:
        pass

    class _CancellingRequest:
        def __init__(self, request_id: int) -> None:
            self.id = request_id

    shared_ns = {
        "Callable": Callable,
        "Optional": Optional,
        "contextlib": contextlib,
        "pickle": SimpleNamespace(
            HIGHEST_PROTOCOL=5,
            dumps=lambda obj, _proto=None: f"cancel:{obj.id}".encode(),
        ),
        "threading": threading,
        "time": time,
        "RequestSendCancelled": _RequestSendCancelled,
        "StrictProtoWireError": _StrictProtoWireError,
        "EngineDeadError": RuntimeError,
        "GenerationRequest": _GenerationRequest,
        "CancellingRequest": _CancellingRequest,
        "_REQUEST_SEND_LOCK_POLL_S": 0.01,
        "_unique_results": lambda vals: list({id(r): r for r in list(vals)}.values()),
        "zmq": SimpleNamespace(ZMQError=OSError),
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
        "logger_debug": lambda *a, **k: None,
    }
    base_methods = {
        "_engine_unreachable",
        "_request_send_stopped",
        "_direct_request_send_stopped",
        "_get_request_send_lock",
        "_acquire_request_send_lock",
        "_send_request",
        "_arm_request_shutdown_deadline",
        "_get_admission_lock",
        "_mark_engine_dead",
        "_record_deferred_abort_id",
        "_discard_deferred_abort_id",
        "_cancel_thinking_candidate",
        "_abort_thinking_candidates",
        "abort_request",
        "_abort_all_requests",
        "pre_shutdown",
        "_shutdown_locked_with_deadline",
    }
    front_methods = {
        "_engine_unreachable",
        "_record_deferred_abort_id",
        "_record_deferred_aborts_locked",
        "pre_shutdown",
    }
    base_cls = _extract_class(proxy_src, "GenerationExecutorProxy", base_methods, shared_ns)
    front_cls = _extract_class(
        proxy_src,
        "GenerationExecutorFrontendProxy",
        front_methods,
        shared_ns,
        bases=("GenerationExecutorProxy",),
    )
    return base_cls, front_cls, _RequestSendCancelled


@pytest.mark.parametrize(
    ("is_frontend", "op"),
    [
        (False, "death"),
        (False, "pre_shutdown"),
        (False, "shutdown"),
        (True, "death"),
        (True, "pre_shutdown"),
    ],
)
@pytest.mark.parametrize("contend_lock", [False, True])
def test_proxy_contended_death_and_shutdown_unblock_direct_sends(is_frontend, op, contend_lock):
    import time

    base_cls, front_cls, cancel_cls = _extract_proxy_abort_classes()
    proxy_cls = front_cls if is_frontend else base_cls

    class _StopAfterAdmission(Exception):
        pass

    p = proxy_cls()
    p.__dict__.update(
        _engine_dead=False,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=0.03,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={1: SimpleNamespace(request_id=1, _aborted=False)},
        _thinking_requests={},
        _request_sender=None,
        _serve_engine_wire_mode="off",
        _adapt_legacy_whisper_request=lambda r: r,
        doing_shutdown=False,
        workers_started=True,
        mpi_futures=[],
        _shutdown_sentinel_dispatched=True,
        _request_queue_closed=False,
    )
    entered = threading.Event()
    b_acquired = threading.Event()
    release_fallback = threading.Event()
    a_done = threading.Event()
    sweeps = []
    p._fail_results_once = lambda *a, **k: sweeps.append(1)
    p._wait_inflight_submits = lambda: (_ for _ in ()).throw(_StopAfterAdmission())

    def _put_interruptible(req, stop):
        entered.set()
        while not stop() and not release_fallback.wait(0.001):
            pass
        raise cancel_cls()

    p.request_queue = SimpleNamespace(put_interruptible=_put_interruptible)
    send_lock = p._get_request_send_lock()
    if contend_lock:
        send_lock.acquire()
        orig_stop = p._direct_request_send_stopped

        def _stop_with_signal():
            entered.set()
            return orig_stop()

        p._direct_request_send_stopped = _stop_with_signal

    def _thread_a():
        p.abort_request(1)
        a_done.set()

    def _thread_b():
        with p._admission_lock:
            b_acquired.set()
            with p._thinking_lock:
                pass

    def _thread_c():
        try:
            if op == "death":
                p._mark_engine_dead(RuntimeError("death"), unlink_pending_shm=False)
            elif op == "pre_shutdown":
                p.pre_shutdown()
            else:
                p._shutdown_locked_with_deadline(
                    workers_started=True,
                    request_lane_deadline=time.monotonic() + 0.03,
                )
        except _StopAfterAdmission:
            pass

    t_a = threading.Thread(target=_thread_a, daemon=True)
    t_b = threading.Thread(target=_thread_b, daemon=True)
    t_c = threading.Thread(target=_thread_c, daemon=True)
    try:
        t_a.start()
        assert entered.wait(1.0)
        t_b.start()
        assert b_acquired.wait(1.0)
        t_c.start()
        assert a_done.wait(0.5), (
            f"3-thread {proxy_cls.__name__} {op} lock={contend_lock} deadlocked"
        )
        t_a.join(0.5)
        t_b.join(0.5)
        t_c.join(0.5)
        assert not t_a.is_alive() and not t_b.is_alive() and not t_c.is_alive()
    finally:
        release_fallback.set()
        if contend_lock:
            send_lock.release()

    if op == "death":
        p._mark_engine_dead(RuntimeError("duplicate"), unlink_pending_shm=False)
        assert len(sweeps) == 1
        if is_frontend:
            assert p._engine_unreachable() is False
            assert p._deferred_abort_ids == {1}
            assert not p._request_send_stopped()


def test_attached_frontend_interrupted_aborts_preserve_deferred_cancels():
    base_cls, front_cls, cancel_cls = _extract_proxy_abort_classes()
    _ = base_cls

    # 1. Normal request: GenerationResult.abort() calls abort_request() then sets _aborted = True.
    f_norm = front_cls()
    entered = threading.Event()
    delivered = []

    class _FakeResult:
        def __init__(self, req_id: int) -> None:
            self.request_id = req_id
            self._aborted = False

        def abort(self) -> None:
            f_norm.abort_request(self.request_id)
            self._aborted = True

    res_norm = _FakeResult(7)

    def _put_norm(req, stop):
        if not f_norm.doing_shutdown:
            entered.set()
            while not stop():
                threading.Event().wait(0.001)
            raise cancel_cls()
        if stop():
            raise cancel_cls()
        delivered.append(req.id)

    f_norm.__dict__.update(
        _engine_dead=False,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=0.5,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={7: res_norm},
        _thinking_requests={},
        _request_sender=None,
        _serve_engine_wire_mode="off",
        _adapt_legacy_whisper_request=lambda r: r,
        doing_shutdown=False,
        request_queue=SimpleNamespace(put_interruptible=_put_norm),
        _fail_results_once=lambda *a, **k: f_norm._results.clear(),
        _wait_inflight_submits=lambda: None,
    )
    t_abort = threading.Thread(target=res_norm.abort, daemon=True)
    t_abort.start()
    assert entered.wait(1.0)
    f_norm._mark_engine_dead(RuntimeError("local frontend err"), unlink_pending_shm=False)
    t_abort.join(1.0)
    assert not t_abort.is_alive()
    assert res_norm._aborted is True
    assert f_norm._deferred_abort_ids == {7}
    assert not f_norm._request_send_stopped()
    f_norm.pre_shutdown()
    assert delivered == [7]

    # 2. Multi-candidate thinking-budget request: candidate 101 delivered before interrupt,
    #    102 blocked & interrupted, 103 submitted-but-unattempted, 104 not submitted.
    f_think = front_cls()
    entered_102 = threading.Event()
    delivered_think = []
    budgets = {
        101: SimpleNamespace(submitted=True, aborted=False),
        102: SimpleNamespace(submitted=True, aborted=False),
        103: SimpleNamespace(submitted=True, aborted=False),
        104: SimpleNamespace(submitted=False, aborted=False),
    }
    res_think = SimpleNamespace(request_id=100, _aborted=False)

    def _put_think(req, stop):
        if not f_think.doing_shutdown and req.id == 102:
            entered_102.set()
            while not stop():
                threading.Event().wait(0.001)
            raise cancel_cls()
        if stop():
            raise cancel_cls()
        delivered_think.append(req.id)

    f_think.__dict__.update(
        _engine_dead=False,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=0.5,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={101: res_think, 102: res_think, 103: res_think, 104: res_think},
        _thinking_requests={100: budgets},
        _request_sender=None,
        _serve_engine_wire_mode="off",
        _adapt_legacy_whisper_request=lambda r: r,
        doing_shutdown=False,
        request_queue=SimpleNamespace(put_interruptible=_put_think),
        _fail_results_once=lambda *a, **k: f_think._results.clear(),
        _wait_inflight_submits=lambda: None,
    )
    t_think = threading.Thread(target=f_think.abort_request, args=(100,), daemon=True)
    t_think.start()
    assert entered_102.wait(1.0)
    f_think._mark_engine_dead(RuntimeError("local frontend err"), unlink_pending_shm=False)
    t_think.join(1.0)
    assert not t_think.is_alive()
    assert delivered_think == [101]
    assert f_think._deferred_abort_ids == {102, 103}
    f_think.pre_shutdown()
    assert delivered_think == [101, 102, 103]

    # 3. Supervised frontend with confirmed worker death stays stopped and clears deferred aborts.
    f_sup = front_cls()
    f_sup.__dict__.update(
        _is_supervised=True,
        _engine_dead=False,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=0.5,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={9: SimpleNamespace(request_id=9, _aborted=False)},
        _thinking_requests={},
        _request_sender=None,
        _serve_engine_wire_mode="off",
        _adapt_legacy_whisper_request=lambda r: r,
        doing_shutdown=False,
        _fail_results_once=lambda *a, **k: None,
        _cleanup_proxy_pending_shm=lambda: None,
    )
    f_sup._mark_engine_dead(RuntimeError("worker confirmed dead"), unlink_pending_shm=True)
    assert f_sup._request_send_stopped() is True
    assert not getattr(f_sup, "_deferred_abort_ids", set())


def test_attached_frontend_local_death_keeps_request_sender_open_for_deferred_aborts():
    import collections
    import errno
    import math
    import pickle
    import queue
    import time
    from typing import Any, Callable, List, Optional, Tuple, Union

    _, front_cls, cancel_cls = _extract_proxy_abort_classes()
    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"

    class _RawServeEngineFrame:
        pass

    sender_ns: dict[str, Any] = {
        "Callable": Callable,
        "IpcQueue": object,
        "List": List,
        "Optional": Optional,
        "Queue": queue.Queue,
        "Tuple": Tuple,
        "Union": Union,
        "collections": collections,
        "errno": errno,
        "math": math,
        "pickle": pickle,
        "sys": sys,
        "threading": threading,
        "time": time,
        "zmq": SimpleNamespace(ZMQError=OSError),
        "RequestSendCancelled": cancel_cls,
        "RawServeEngineFrame": _RawServeEngineFrame,
        "_RequestSendTimeoutError": TimeoutError,
        "_send_shutdown_sentinel": lambda *a, **k: True,
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    _extract_function(proxy_src, "_join_thread_bounded", sender_ns)
    sender_tree = ast.parse(proxy_src.read_text())
    sender_node = next(
        node
        for node in sender_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_RequestSender"
    )
    exec(
        compile(ast.Module(body=[sender_node], type_ignores=[]), str(proxy_src), "exec"), sender_ns
    )
    request_sender_cls = sender_ns["_RequestSender"]

    p = front_cls()
    entered = threading.Event()
    release_first = threading.Event()
    sent_payloads = []

    def _put_interruptible(payload, stop):
        if not release_first.is_set():
            entered.set()
            while not release_first.wait(0.001):
                if stop():
                    raise cancel_cls()
        if stop():
            raise cancel_cls()
        sent_payloads.append(payload)

    sender = request_sender_cls(
        SimpleNamespace(put_interruptible=_put_interruptible),
        queue.Queue(),
        "off",
        batch_requests=False,
        should_stop=p._request_send_stopped,
    )
    p.__dict__.update(
        _engine_dead=False,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={7: SimpleNamespace(request_id=7, _aborted=False)},
        _thinking_requests={},
        _request_sender=sender,
        _serve_engine_wire_mode="off",
        _adapt_legacy_whisper_request=lambda r: r,
        doing_shutdown=False,
        _fail_results_once=lambda *a, **k: p._results.clear(),
        _wait_inflight_submits=lambda: None,
    )

    sender_thread = None
    try:
        with p._admission_lock:
            assert sender.send(b"in_flight")
            sender_thread = sender._thread
            assert entered.wait(1.0)
            t_dead = threading.Thread(
                target=lambda: p._mark_engine_dead(
                    RuntimeError("local frontend err"), unlink_pending_shm=False
                ),
                daemon=True,
            )
            t_dead.start()
            # Wait until _mark_engine_dead has armed the transient interrupt token.
            deadline = time.monotonic() + 1.0
            while not getattr(p, "_engine_dead_interrupt_tokens", None):
                assert time.monotonic() < deadline
                time.sleep(0.001)
            assert p._direct_request_send_stopped() is True
            assert p._request_send_stopped() is False
            assert sender._closed is False
        t_dead.join(1.0)
        assert not t_dead.is_alive()
        release_first.set()
        assert sender._closed is False
        assert p._deferred_abort_ids == {7}
        p.pre_shutdown()
        assert sender.close(timeout=1.0, send_sentinel=False) is False
        assert not sender.is_alive()
    finally:
        release_first.set()
        sender.close(timeout=1.0, send_sentinel=False)
        if sender_thread is not None:
            sender_thread.join(timeout=1.0)

    assert sent_payloads == [[b"in_flight"], [b"cancel:7"]]


def test_attached_frontend_pre_shutdown_deferred_retry_ignores_transient_death_token():
    _, front_cls, cancel_cls = _extract_proxy_abort_classes()
    p = front_cls()
    entered = threading.Event()
    armed = threading.Event()
    resume_death = threading.Event()
    delivered = []

    class _FakeResult:
        request_id = 7
        _aborted = False

        def abort(self) -> None:
            p.abort_request(7)
            self._aborted = True

    def _get_admission_lock():
        if threading.current_thread() is t_death:
            armed.set()
            assert resume_death.wait(2.0)
        return p._admission_lock

    def _put_interruptible(req, stop):
        entered.set()
        assert armed.wait(1.0)
        if stop():
            raise cancel_cls()
        delivered.append(req.id)

    p.__dict__.update(
        _engine_dead=False,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=5.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _get_admission_lock=_get_admission_lock,
        _results={7: _FakeResult()},
        _thinking_requests={},
        _request_sender=None,
        _serve_engine_wire_mode="off",
        _adapt_legacy_whisper_request=lambda r: r,
        doing_shutdown=False,
        request_queue=SimpleNamespace(put_interruptible=_put_interruptible),
        _fail_results_once=lambda *a, **k: p._results.clear(),
        _wait_inflight_submits=lambda: None,
    )

    t_death = threading.Thread(
        target=lambda: (
            entered.wait(1.0),
            p._mark_engine_dead(RuntimeError("local err"), unlink_pending_shm=False),
        ),
        daemon=True,
    )
    t_death.start()
    try:
        p.pre_shutdown()
    finally:
        resume_death.set()
        t_death.join(2.0)
    assert not t_death.is_alive()
    assert delivered == [7]
    assert p._deferred_abort_ids == set()
    assert p._shutdown_aborts_completed is True


def test_attached_frontend_deferred_flush_and_unbound_shutdown_contracts():
    from typing import Any, Optional

    _, front_cls, _ = _extract_proxy_abort_classes()
    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"

    # 1. pre_shutdown deferred cancel flush accepts 1-arg monkeypatched _send_request
    #    and tolerates EngineDeadError without aborting shutdown.
    sent_ids: list[int] = []
    p1 = front_cls()
    p1.__dict__.update(
        _engine_dead=False,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={11: SimpleNamespace(request_id=11, _aborted=False)},
        _thinking_requests={},
        _request_sender=None,
        doing_shutdown=False,
        _fail_results_once=lambda *a, **k: p1._results.clear(),
        _wait_inflight_submits=lambda: None,
        _send_request=lambda req: sent_ids.append(req.id),
    )
    p1._mark_engine_dead(RuntimeError("local err"), unlink_pending_shm=False)
    p1.pre_shutdown()
    assert sent_ids == [11]

    p2 = front_cls()
    p2.__dict__.update(
        _engine_dead=False,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={12: SimpleNamespace(request_id=12, _aborted=False)},
        _thinking_requests={},
        _request_sender=None,
        doing_shutdown=False,
        _fail_results_once=lambda *a, **k: p2._results.clear(),
        _wait_inflight_submits=lambda: None,
        _send_request=lambda req: (_ for _ in ()).throw(RuntimeError("worker died")),
    )
    p2._mark_engine_dead(RuntimeError("worker died"), unlink_pending_shm=False)
    p2.pre_shutdown()
    assert p2._shutdown_aborts_completed is True

    # Transport errors on one deferred cancel must not abort flushing remaining IDs.
    flushed: list[int] = []
    p3 = front_cls()

    def _flaky_send(req):
        if req.id == 21:
            raise OSError("transient send failure")
        flushed.append(req.id)

    p3.__dict__.update(
        _engine_dead=False,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={
            21: SimpleNamespace(request_id=21, _aborted=False),
            22: SimpleNamespace(request_id=22, _aborted=False),
        },
        _thinking_requests={},
        _request_sender=None,
        doing_shutdown=False,
        _fail_results_once=lambda *a, **k: p3._results.clear(),
        _wait_inflight_submits=lambda: None,
        _send_request=_flaky_send,
    )
    p3._mark_engine_dead(RuntimeError("local err"), unlink_pending_shm=False)
    p3.pre_shutdown()
    assert flushed == [22]

    # 2. Unbound GenerationExecutorFrontendProxy.shutdown(base_proxy) dispatches to
    #    GenerationExecutorFrontendProxy._shutdown_locked rather than base _shutdown_locked.
    ns: dict[str, Any] = {
        "Optional": Optional,
        "contextlib": __import__("contextlib"),
        "threading": threading,
        "EngineDeadError": RuntimeError,
        "_RequestSendTimeoutError": TimeoutError,
        "_unique_results": lambda vals: list({id(r): r for r in list(vals)}.values()),
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    base_sd = _extract_class(proxy_src, "GenerationExecutorProxy", {"_get_shutdown_lock"}, ns)
    front_sd = _extract_class(
        proxy_src,
        "GenerationExecutorFrontendProxy",
        {"shutdown", "_shutdown_locked"},
        ns,
        bases=("GenerationExecutorProxy",),
    )
    called: list[str] = []

    class _BaseDouble(base_sd):
        _shutdown_complete = False
        _shutdown_lock = None
        _is_supervised = False
        _results = None
        _worker_process_monitor = None
        _error_queue = None
        doing_shutdown = False

        def _shutdown_locked(self):
            called.append("base")

        def pre_shutdown(self):
            self.doing_shutdown = True
            called.append("frontend_pre_shutdown")

        def _close_frontend_services(self, error):
            pass

        def _close_request_lane(self):
            return True

        def _abandon_request_queue_if_sender_alive(self):
            return False

        def _close_rpc_client(self):
            return True

        def _reset_proxy_wire_state(self, **kwargs):
            pass

    base_obj = _BaseDouble()
    front_sd.shutdown(base_obj)
    assert called == ["frontend_pre_shutdown"]
    assert base_obj.doing_shutdown is True
    assert base_obj._shutdown_complete is True


def test_mark_engine_dead_does_not_deadlock_with_thinking_lock_holder_waiting_for_death():
    import queue
    from typing import Any, Optional

    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"

    class _AsyncQueue:
        class EventLoopShutdownError(Exception):
            pass

    ns: dict[str, Any] = {
        "Optional": Optional,
        "GenerationResult": Any,
        "contextlib": __import__("contextlib"),
        "threading": threading,
        "AsyncQueue": _AsyncQueue,
        "EngineDeadError": RuntimeError,
        "_unique_results": lambda vals: list({id(r): r for r in list(vals)}.values()),
        "_signal_terminal_published": lambda _r: None,
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    _extract_class(
        proxy_src,
        "GenerationExecutorProxy",
        {
            "_get_admission_lock",
            "_fail_results_once",
            "_retire_postprocessed_result",
            "_mark_engine_dead",
        },
        ns,
    )
    front_cls = _extract_class(
        proxy_src,
        "GenerationExecutorFrontendProxy",
        {"_record_deferred_aborts_locked"},
        ns,
        bases=("GenerationExecutorProxy",),
    )

    p = front_cls()
    b_notified = threading.Event()
    q_a: queue.Queue = queue.Queue()

    class _SignalQueue(queue.Queue):
        def put(self, item, *args, **kwargs):
            super().put(item, *args, **kwargs)
            b_notified.set()

    q_b: queue.Queue = _SignalQueue()
    res_a = SimpleNamespace(request_id="req-a", queue=q_a, _aborted=False)
    res_b = SimpleNamespace(request_id="req-b", queue=q_b, _aborted=False)
    p.__dict__.update(
        _is_supervised=True,
        _engine_dead=False,
        _worker_confirmed_dead=False,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _wire_decode_logged_handles=set(),
        _results={1: res_a, 2: res_b, 3: res_b},
        _thinking_requests={
            "req-a": {1: SimpleNamespace(submitted=True, aborted=False)},
            "req-b": {2: SimpleNamespace(submitted=True, aborted=False)},
        },
        _frontend_postproc_pool=None,
        doing_shutdown=False,
    )

    # Holding _thinking_lock while waiting for the SECOND result's notification must
    # not deadlock on the FIRST result's retirement.
    with p._thinking_lock:
        t_dead = threading.Thread(
            target=lambda: p._mark_engine_dead(
                RuntimeError("worker died"), unlink_pending_shm=False
            ),
            daemon=True,
        )
        t_dead.start()
        assert b_notified.wait(timeout=2.0)
        p._results.pop(3, None)

    t_dead.join(timeout=2.0)
    assert not t_dead.is_alive()
    assert p._engine_dead is True
    assert p._results == {}
    assert p._thinking_requests == {}
    assert isinstance(q_a.get_nowait(), RuntimeError)
    assert isinstance(q_b.get_nowait(), RuntimeError)
    assert q_a.empty() and q_b.empty()


def test_initial_thinking_submit_racing_local_death_records_deferred_abort(monkeypatch):
    import contextlib
    import copy as copy_mod
    import types
    from typing import Any, Callable, Optional

    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"

    class _GenerationRequest:
        def __init__(self, cid: int) -> None:
            self.id = cid
            self.client_id = cid
            self.prompt_token_ids = [1, 2]
            self.disaggregated_params = None
            self.streaming = False
            self.sampling_params = SimpleNamespace(
                n=1,
                best_of=1,
                max_tokens=8,
                _decoder_output_token_prefix=[],
                logprobs=None,
                seed=None,
                logits_processor=SimpleNamespace(thinking_token_budget=4),
            )

        def set_id(self, cid: int) -> None:
            self.id = cid

    class _CancellingRequest:
        def __init__(self, cid: int) -> None:
            self.id = cid

    class _FakeBudget:
        @staticmethod
        def validate_request(_req: Any) -> None:
            pass

        def __init__(self, candidate: Any, processor: Any, max_tokens: Any, index: int) -> None:
            self.submitted = False
            self.aborted = False
            self.sequence_index = index

    fake_pkg = "_fake_proxy_submit_pkg"
    fake_wire = types.ModuleType(f"{fake_pkg}.zmq_wire")
    fake_wire.ProxyThinkingBudget = _FakeBudget  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, fake_pkg, types.ModuleType(fake_pkg))
    monkeypatch.setitem(sys.modules, f"{fake_pkg}.zmq_wire", fake_wire)

    ns: dict[str, Any] = {
        "__package__": fake_pkg,
        "Optional": Optional,
        "Callable": Callable,
        "Any": Any,
        "copy": copy_mod.copy,
        "contextlib": contextlib,
        "threading": threading,
        "time": __import__("time"),
        "zmq": SimpleNamespace(ZMQError=OSError),
        "GenerationRequest": _GenerationRequest,
        "CancellingRequest": _CancellingRequest,
        "GenerationResult": lambda req, background_error_handler=None, executor=None, **kw: (
            SimpleNamespace(request_id=req.id, _aborted=False)
        ),
        "EngineDeadError": RuntimeError,
        "RequestSendCancelled": type("RequestSendCancelled", (Exception,), {}),
        "StrictProtoWireError": type("StrictProtoWireError", (Exception,), {}),
        "nvtx_range_debug": lambda _name: contextlib.nullcontext(),
        "split_thinking_budget_processor": lambda lp: (lp, None),
        "_signal_terminal_published": lambda _r: None,
        "_unique_results": lambda vals: list({id(r): r for r in list(vals)}.values()),
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    _extract_class(
        proxy_src,
        "GenerationExecutorProxy",
        {
            "_engine_unreachable",
            "_request_send_stopped",
            "_arm_request_shutdown_deadline",
            "_get_admission_lock",
            "_get_admission_cond",
            "_mark_engine_dead",
            "_record_deferred_abort_id",
            "_discard_deferred_abort_id",
            "_cancel_thinking_candidate",
            "_abort_thinking_candidates",
            "_abort_all_requests",
            "_send_request",
            "submit",
        },
        ns,
    )
    front_cls = _extract_class(
        proxy_src,
        "GenerationExecutorFrontendProxy",
        {
            "_engine_unreachable",
            "_record_deferred_abort_id",
            "_record_deferred_aborts_locked",
            "pre_shutdown",
        },
        ns,
        bases=("GenerationExecutorProxy",),
    )

    p = front_cls()
    cancelled: list[int] = []
    death_thread: list[threading.Thread] = []
    death_snapshot_done = threading.Event()

    def _fail_results_once(*a, **k):
        p._results.clear()
        death_snapshot_done.set()

    def _send_request(req):
        if isinstance(req, _CancellingRequest):
            cancelled.append(req.id)
            return True
        # Trigger local death right after request is sent but before budget.submitted=True.
        t = threading.Thread(
            target=lambda: p._mark_engine_dead(RuntimeError("local err"), unlink_pending_shm=False),
            daemon=True,
        )
        death_thread.append(t)
        t.start()
        assert death_snapshot_done.wait(timeout=2.0)
        return True

    req = _GenerationRequest(55)
    p.__dict__.update(
        _is_supervised=False,
        _engine_dead=False,
        _fatal_error=None,
        _engine_max_seq_len=None,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={1: SimpleNamespace(request_id=1, _aborted=False)},
        _thinking_requests={},
        _request_sender=None,
        _frontend_postproc_pool=None,
        _serve_engine_wire_mode="strict",
        _prompt_tail=None,
        _wire_decode_logged_handles=None,
        doing_shutdown=False,
        _get_next_client_id=lambda: 55,
        _handle_background_error=lambda: None,
        _get_logprob_params=lambda _r: None,
        _start_dispatch_threads=lambda: None,
        _fail_results_once=_fail_results_once,
        _wait_inflight_submits=lambda: None,
        _send_request=_send_request,
    )

    p.submit(req)
    assert len(death_thread) == 1
    death_thread[0].join(timeout=2.0)
    assert not death_thread[0].is_alive()
    assert {1, 55}.issubset(p._deferred_abort_ids)
    p.pre_shutdown()
    assert cancelled == [1, 55]


def test_mark_engine_dead_with_frontend_postproc_pool_does_not_deadlock_with_thinking_lock_holder():
    import queue
    from typing import Any, Optional
    from weakref import WeakKeyDictionary

    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"
    postproc_src = _ROOT / "tensorrt_llm/llmapi/engine_client/frontend_postproc.py"

    class _EngineDeadError(RuntimeError):
        pass

    class _AsyncQueue:
        class EventLoopShutdownError(RuntimeError):
            pass

    class _FakeResult:
        def __init__(self, request_id: int) -> None:
            self.request_id = request_id
            self.queue: queue.Queue = queue.Queue()
            self._postproc_terminal_published: Optional[threading.Event] = None

    postproc_ns: dict[str, Any] = {
        "Event": threading.Event,
        "Lock": threading.Lock,
        "WeakKeyDictionary": WeakKeyDictionary,
        "Empty": queue.Empty,
        "monotonic": __import__("time").monotonic,
        "AsyncQueue": _AsyncQueue,
        "EngineDeadError": _EngineDeadError,
        "ErrorResponse": _FakeErrorResponse,
        "GenerationResult": _FakeResult,
        "PostprocWorker": SimpleNamespace(Output=object),
        "Response": object,
        "Retire": Any,
        "_DiscardRecord": lambda client_id, reason: SimpleNamespace(
            client_id=client_id, reason=reason
        ),
        "release_undelivered_response": lambda _r: None,
        "logger": SimpleNamespace(debug=lambda *a, **k: None),
    }
    pool_cls = _extract_class(
        postproc_src,
        "FrontendPostprocPool",
        {
            "_put_output",
            "_put_terminal_once",
            "_claim_final_locked",
            "_publish_terminal",
            "fail",
            "deliver_many",
            "retire_many",
            "fail_many",
            "shutdown",
        },
        postproc_ns,
    )

    proxy_ns: dict[str, Any] = {
        "Optional": Optional,
        "contextlib": __import__("contextlib"),
        "threading": threading,
        "AsyncQueue": _AsyncQueue,
        "EngineDeadError": _EngineDeadError,
        "GenerationResult": _FakeResult,
        "_unique_results": lambda vals: list({id(r): r for r in list(vals)}.values()),
        "_signal_terminal_published": _extract_function(
            proxy_src, "_signal_terminal_published", {}
        ),
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    proxy_cls = _extract_class(
        proxy_src,
        "GenerationExecutorProxy",
        {
            "_get_admission_lock",
            "_close_frontend_services",
            "_retire_postprocessed_result",
            "_fail_results_once",
            "_mark_engine_dead",
        },
        proxy_ns,
    )

    def _make_proxy(with_pool: bool):
        pool = None
        if with_pool:
            pool = pool_cls.__new__(pool_cls)
            pool._lock = threading.Lock()
            pool._closed = False
            pool._finished = WeakKeyDictionary()
            pool._pending = {}
            pool._shards = [
                SimpleNamespace(
                    dead=False,
                    queue=queue.SimpleQueue(),
                    thread=SimpleNamespace(join=lambda **kw: None, is_alive=lambda: False),
                )
            ]
            pool._publishing_terminal = WeakKeyDictionary()
            pool._terminal_delivery_events = WeakKeyDictionary()
        p = proxy_cls.__new__(proxy_cls)
        p._admission_lock = threading.Lock()
        p._thinking_lock = threading.Lock()
        p._engine_dead = False
        p._fatal_error = None
        p._frontend_postproc_pool = pool
        p._FRONTEND_POSTPROC_SHUTDOWN_TIMEOUT_S = 1.0
        p._proto_admin_client = None
        p._proto_control_client = None
        p._request_sender = None
        p._wire_decode_logged_handles = None
        p._worker_confirmed_dead = False
        p._cleanup_proxy_pending_shm = lambda: None
        return p, pool

    # Scenario 1: direct pool.fail_many two-phase delivery before retirement.
    p, pool = _make_proxy(with_pool=True)
    assert pool is not None
    result_a = _FakeResult(1)
    result_b = _FakeResult(2)
    already_done = _FakeResult(3)
    pool._finished[already_done] = "done"
    p._results = {1: result_a, 2: result_b, 3: already_done}
    p._thinking_requests = {1: {1: object()}, 2: {2: object()}}

    holder_acquired = threading.Event()
    holder_saw_death = threading.Event()

    def _thinking_lock_holder() -> None:
        with p._thinking_lock:
            holder_acquired.set()
            item = result_b.queue.get(timeout=2.0)
            assert isinstance(item, _EngineDeadError)
            holder_saw_death.set()

    holder = threading.Thread(target=_thinking_lock_holder, daemon=True)
    holder.start()
    assert holder_acquired.wait(timeout=2.0)

    death_done = threading.Event()

    def _mark_dead() -> None:
        p._mark_engine_dead(RuntimeError("worker crashed"))
        death_done.set()

    death_thread = threading.Thread(target=_mark_dead, daemon=True)
    death_thread.start()

    assert holder_saw_death.wait(timeout=2.0), "thinking lock holder starved waiting for pool death"
    assert death_done.wait(timeout=2.0), "_mark_engine_dead deadlocked via pool.fail_many"
    holder.join(timeout=2.0)
    death_thread.join(timeout=2.0)

    assert isinstance(result_a.queue.get_nowait(), _EngineDeadError)
    assert result_a.queue.empty() and result_b.queue.empty()
    assert already_done.queue.empty()
    assert result_a._postproc_terminal_published is not None
    assert result_a._postproc_terminal_published.is_set()
    assert result_b._postproc_terminal_published is not None
    assert result_b._postproc_terminal_published.is_set()
    assert set(p._results) == {3}
    assert not p._thinking_requests

    # Scenario 2: pool.fail() already claimed result_b and is blocked inside retire()
    # waiting on _thinking_lock while _mark_engine_dead runs fail_many().
    p2, pool2 = _make_proxy(with_pool=True)
    assert pool2 is not None
    res2_a = _FakeResult(11)
    res2_b = _FakeResult(12)
    deferred_unavailable = _FakeResult(13)
    pool2._finished[deferred_unavailable] = "shard_exit"
    p2._results = {11: res2_a, 12: res2_b, 13: deferred_unavailable}
    p2._thinking_requests = {11: {11: object()}, 12: {12: object()}}

    fail_retire_entered = threading.Event()
    orig_retire = p2._retire_postprocessed_result

    def _retire_signalling(cid: int, res: Any) -> None:
        if cid == 12:
            fail_retire_entered.set()
        orig_retire(cid, res)

    holder2_acquired = threading.Event()
    holder2_item: list[Any] = []

    def _holder2() -> None:
        with p2._thinking_lock:
            holder2_acquired.set()
            holder2_item.append(res2_b.queue.get(timeout=2.0))

    t_holder2 = threading.Thread(target=_holder2, daemon=True)
    t_holder2.start()
    assert holder2_acquired.wait(timeout=2.0)

    fail_b_err = _EngineDeadError(RuntimeError("shard fail on B"))
    fail_b_done = threading.Event()

    def _fail_b() -> None:
        pool2.fail(res2_b, fail_b_err, _retire_signalling)
        fail_b_done.set()

    t_fail_b = threading.Thread(target=_fail_b, daemon=True)
    t_fail_b.start()
    assert fail_retire_entered.wait(timeout=2.0)

    death2_done = threading.Event()
    t_death2 = threading.Thread(
        target=lambda: (p2._mark_engine_dead(RuntimeError("worker crashed")), death2_done.set()),
        daemon=True,
    )
    t_death2.start()

    assert fail_b_done.wait(timeout=2.0), "pool.fail() deadlocked waiting on _thinking_lock"
    assert death2_done.wait(timeout=2.0), "_mark_engine_dead deadlocked on claimed-in-flight result"
    t_holder2.join(timeout=2.0)
    t_fail_b.join(timeout=2.0)
    t_death2.join(timeout=2.0)

    assert holder2_item == [fail_b_err]
    assert res2_b.queue.empty()
    assert isinstance(res2_a.queue.get_nowait(), _EngineDeadError)
    assert res2_a.queue.empty()
    assert deferred_unavailable.queue.empty()
    assert set(p2._results) == {13}
    assert not p2._thinking_requests

    # Scenario 3: three-thread deadlock breaker — Thread A holds _thinking_lock
    # waiting for death notification, Thread B (submit) holds _admission_lock
    # waiting for _thinking_lock, Thread C calls _mark_engine_dead().
    for with_pool in (False, True):
        p3, _pool3 = _make_proxy(with_pool=with_pool)
        res3_a = _FakeResult(21)
        res3_b = _FakeResult(22)
        p3._results = {21: res3_a, 22: res3_b}
        p3._thinking_requests = {21: {21: object()}, 22: {22: object()}}

        h3_acquired = threading.Event()
        h3_woke = threading.Event()
        submit_holding_admission = threading.Event()
        submit_done = threading.Event()
        death3_done = threading.Event()

        def _holder3(_p=p3, _rb=res3_b, _acq=h3_acquired, _woke=h3_woke) -> None:
            with _p._thinking_lock:
                _acq.set()
                item = _rb.queue.get(timeout=2.0)
                assert isinstance(item, _EngineDeadError)
                _woke.set()

        def _submit_order(_p=p3, _held=submit_holding_admission, _done=submit_done) -> None:
            with _p._get_admission_lock():
                _held.set()
                with _p._thinking_lock:
                    pass
            _done.set()

        t_h3 = threading.Thread(target=_holder3, daemon=True)
        t_h3.start()
        assert h3_acquired.wait(timeout=2.0)

        t_sub = threading.Thread(target=_submit_order, daemon=True)
        t_sub.start()
        assert submit_holding_admission.wait(timeout=2.0)

        t_d3 = threading.Thread(
            target=lambda _p=p3, _done=death3_done: (
                _p._mark_engine_dead(RuntimeError("worker crashed")),
                _done.set(),
            ),
            daemon=True,
        )
        t_d3.start()

        assert h3_woke.wait(timeout=2.0), (
            f"3-thread deadlock (with_pool={with_pool}): holder starved"
        )
        assert submit_done.wait(timeout=2.0), (
            f"3-thread deadlock (with_pool={with_pool}): submit stuck"
        )
        assert death3_done.wait(timeout=2.0), (
            f"3-thread deadlock (with_pool={with_pool}): death stuck"
        )
        t_h3.join(timeout=2.0)
        t_sub.join(timeout=2.0)
        t_d3.join(timeout=2.0)

        assert p3._engine_dead is True
        assert isinstance(res3_a.queue.get_nowait(), _EngineDeadError)
        assert res3_a.queue.empty() and res3_b.queue.empty()
        assert not p3._results and not p3._thinking_requests

    # Scenario 4: pool.fail() claims result_b under pool._lock and pauses BEFORE
    # entering _publish_terminal(); deliver_many() must still wake the _thinking_lock holder.
    p4, pool4 = _make_proxy(with_pool=True)
    assert pool4 is not None
    res4_b = _FakeResult(31)
    p4._results = {31: res4_b}
    p4._thinking_requests = {31: {31: object()}}

    fail_claimed = threading.Event()
    release_publish = threading.Event()
    orig_pub4 = pool4._publish_terminal

    def _paused_publish(res: Any, out: Any, retire: Any, *, front: bool = False) -> None:
        fail_claimed.set()
        assert release_publish.wait(timeout=2.0)
        orig_pub4(res, out, retire, front=front)

    pool4._publish_terminal = _paused_publish
    h4_acquired = threading.Event()
    h4_got: list[Any] = []

    def _holder4() -> None:
        with p4._thinking_lock:
            h4_acquired.set()
            h4_got.append(res4_b.queue.get(timeout=2.0))

    t_h4 = threading.Thread(target=_holder4, daemon=True)
    t_h4.start()
    assert h4_acquired.wait(timeout=2.0)

    err4 = _EngineDeadError(RuntimeError("fail before publish"))
    t_f4 = threading.Thread(
        target=lambda: pool4.fail(res4_b, err4, p4._retire_postprocessed_result),
        daemon=True,
    )
    t_f4.start()
    assert fail_claimed.wait(timeout=2.0)

    death4_done = threading.Event()
    t_d4 = threading.Thread(
        target=lambda: (p4._mark_engine_dead(RuntimeError("worker death")), death4_done.set()),
        daemon=True,
    )
    t_d4.start()

    t_h4.join(timeout=2.0)
    assert not t_h4.is_alive(), (
        "deliver_many missed result claimed by fail() before _publish_terminal"
    )
    release_publish.set()
    t_f4.join(timeout=2.0)
    assert death4_done.wait(timeout=2.0)
    t_d4.join(timeout=2.0)
    assert h4_got == [err4]
    assert res4_b.queue.empty()
    assert not p4._results

    # Scenario 5: _close_frontend_services() + real pool.shutdown() runs AFTER
    # _results.values() snapshots res5 (and detaches _frontend_postproc_pool to None)
    # before returning to _mark_engine_dead()'s contended pre-delivery loop.
    # Because pre_pool is captured BEFORE _results.values(), res5 still routes
    # through pool5 (never bypassing to direct path) -> strictly 1 error.
    p5, pool5 = _make_proxy(with_pool=True)
    assert pool5 is not None
    res5 = _FakeResult(41)
    snap_taken = threading.Event()
    close_done = threading.Event()

    class _SnapshotPauseDict(dict):
        def values(self):
            vals = list(super().values())
            if vals and not snap_taken.is_set():
                snap_taken.set()
                assert close_done.wait(timeout=2.0)
            return vals

    p5._results = _SnapshotPauseDict({41: res5})
    p5._thinking_requests = {41: {41: object()}}
    pool5._pending[res5] = p5._retire_postprocessed_result

    p5._admission_lock.acquire()
    death5_done = threading.Event()
    t_d5 = threading.Thread(
        target=lambda: (p5._mark_engine_dead(RuntimeError("death")), death5_done.set()),
        daemon=True,
    )
    t_d5.start()
    assert snap_taken.wait(timeout=2.0)

    p5._close_frontend_services(_EngineDeadError(RuntimeError("Frontend shut down")))
    assert p5._frontend_postproc_pool is None
    close_done.set()
    p5._admission_lock.release()

    assert death5_done.wait(timeout=2.0)
    t_d5.join(timeout=2.0)
    delivered5 = []
    while not res5.queue.empty():
        delivered5.append(res5.queue.get_nowait())
    assert len(delivered5) == 1
    assert isinstance(delivered5[0], _EngineDeadError)

    # Scenario 6: _postproc_terminal_published must NOT be set while a racing
    # deliver_many() owns _put_terminal_once() and has not yet enqueued the error.
    p6, pool6 = _make_proxy(with_pool=True)
    assert pool6 is not None
    res6 = _FakeResult(51)
    res6._postproc_terminal_published = threading.Event()
    p6._results = {51: res6}
    p6._thinking_requests = {51: {51: object()}}

    put_entered = threading.Event()
    release_put = threading.Event()
    orig_put6 = pool6._put_output

    def _slow_put(res: Any, out: Any, *, front: bool = False) -> None:
        put_entered.set()
        assert release_put.wait(timeout=2.0)
        orig_put6(res, out, front=front)

    pool6._put_output = _slow_put

    err6 = _EngineDeadError(RuntimeError("fail6"))
    with pool6._lock:
        claimed_retire6 = pool6._claim_final_locked(
            res6, p6._retire_postprocessed_result, reason="error", pending_output=err6
        )
    assert claimed_retire6 is not None

    # Death thread takes delivery ownership and pauses inside _put_output().
    t_deliver6 = threading.Thread(
        target=lambda: pool6.deliver_many(
            [res6], _EngineDeadError(RuntimeError("death6")), p6._retire_postprocessed_result
        ),
        daemon=True,
    )
    t_deliver6.start()
    assert put_entered.wait(timeout=2.0)

    # Original publisher completes retire() and enters _put_terminal_once(wait_if_in_flight=True).
    pub6_done = threading.Event()
    t_pub6 = threading.Thread(
        target=lambda: (pool6._publish_terminal(res6, err6, claimed_retire6), pub6_done.set()),
        daemon=True,
    )
    t_pub6.start()

    # Wait until retire() has unmapped res6; published MUST still be unset while queue is empty.
    deadline6 = __import__("time").monotonic() + 2.0
    while 51 in p6._results:
        assert __import__("time").monotonic() < deadline6
        threading.Event().wait(0.001)
    assert res6.queue.empty()
    assert not res6._postproc_terminal_published.is_set()

    release_put.set()
    assert pub6_done.wait(timeout=2.0)
    t_deliver6.join(timeout=2.0)
    t_pub6.join(timeout=2.0)
    assert res6._postproc_terminal_published.is_set()
    assert res6.queue.get_nowait() is err6
    assert res6.queue.empty()


def test_dispatch_result_task_thinking_cancel_works_on_minimal_proxy_double():
    import queue
    from typing import Any, Optional

    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"

    class _CancellingRequest:
        def __init__(self, req_id: int) -> None:
            self.id = req_id

    ns: dict[str, Any] = {
        "Optional": Optional,
        "Empty": queue.Empty,
        "contextlib": __import__("contextlib"),
        "pickle": __import__("pickle"),
        "threading": threading,
        "zmq": SimpleNamespace(ZMQError=OSError),
        "CancellingRequest": _CancellingRequest,
        "EngineDeadError": RuntimeError,
        "ErrorResponse": type("ErrorResponse", (), {}),
        "PackedResponses": type("PackedResponses", (), {}),
        "PostprocWorker": SimpleNamespace(Output=type("Output", (), {})),
        "RawServeEngineFrame": type("RawServeEngineFrame", (), {}),
        "RequestSendCancelled": type("RequestSendCancelled", (Exception,), {}),
        "StrictProtoWireError": type("StrictProtoWireError", (Exception,), {}),
        "_SyncQueue": type("_SyncQueue", (), {}),
        "global_tracer": lambda: SimpleNamespace(log_instant=lambda *a, **k: None),
        "is_llm_response": lambda _r: True,
        "release_undelivered_response": lambda _r: None,
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    base_cls = _extract_class(proxy_src, "GenerationExecutorProxy", {"dispatch_result_task"}, ns)
    sent: list[Any] = []

    class _MinimalProxy:
        _serve_engine_wire_mode = "off"
        _engine_dead = False
        _fatal_error = None
        doing_shutdown = False
        _frontend_id = 0
        _wire_decode_logged_handles = None
        dispatch_result_task = base_cls.dispatch_result_task

        def __init__(self) -> None:
            self._thinking_lock = threading.Lock()
            self.result_queue: queue.Queue = queue.Queue()
            self.budget = SimpleNamespace(
                submitted=True,
                aborted=False,
                sequence_index=0,
                consume=lambda _res: (None, True, None),
            )
            res_obj = SimpleNamespace(
                request_id=101,
                sampling_params=SimpleNamespace(logprobs=None),
                queue=queue.Queue(),
            )
            self._results = {101: res_obj}
            self._thinking_requests = {101: {101: self.budget}}

        def _send_request(self, request: object) -> None:
            sent.append(request)

    minimal = _MinimalProxy()
    assert not hasattr(minimal, "_discard_deferred_abort_id")
    minimal.result_queue.put(SimpleNamespace(client_id=101))
    assert minimal.dispatch_result_task() is True
    assert len(sent) == 1 and isinstance(sent[0], _CancellingRequest) and sent[0].id == 101
    assert minimal.budget.submitted is False


@pytest.mark.parametrize("use_sync_queue", [False, True])
def test_dispatch_result_task_drops_non_final_chunk_after_concurrent_engine_death(use_sync_queue):
    import queue
    from typing import Any, Optional

    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"

    class _EngineDeadError(RuntimeError):
        pass

    class _AsyncQueue:
        class EventLoopShutdownError(RuntimeError):
            pass

    class _FakeSyncQueue:
        def __init__(self) -> None:
            self.items: list[Any] = []
            self.loop = SimpleNamespace(
                is_closed=lambda: False,
                call_soon_threadsafe=lambda fn, *a: fn(*a),
            )

        def put(self, item: Any) -> None:
            self.items.append(item)

        def put_nowait(self, item: Any) -> None:
            self.items.append(item)

        def sync_q(self) -> Any:
            return self

    released: list[Any] = []
    ns: dict[str, Any] = {
        "Optional": Optional,
        "Empty": queue.Empty,
        "contextlib": __import__("contextlib"),
        "pickle": __import__("pickle"),
        "threading": threading,
        "zmq": SimpleNamespace(ZMQError=OSError),
        "AsyncQueue": _AsyncQueue,
        "CancellingRequest": type("CancellingRequest", (), {}),
        "EngineDeadError": _EngineDeadError,
        "ErrorResponse": type("ErrorResponse", (), {}),
        "GenerationResult": object,
        "PackedResponses": type("PackedResponses", (), {}),
        "PostprocWorker": SimpleNamespace(Output=type("Output", (), {})),
        "RawServeEngineFrame": type("RawServeEngineFrame", (), {}),
        "RequestSendCancelled": type("RequestSendCancelled", (Exception,), {}),
        "StrictProtoWireError": type("StrictProtoWireError", (Exception,), {}),
        "_SyncQueue": _FakeSyncQueue,
        "_unique_results": lambda vals: list({id(r): r for r in list(vals)}.values()),
        "_signal_terminal_published": _extract_function(
            proxy_src, "_signal_terminal_published", {}
        ),
        "global_tracer": lambda: SimpleNamespace(log_instant=lambda *a, **k: None),
        "is_llm_response": lambda _r: True,
        "release_undelivered_response": lambda r: released.append(r),
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    proxy_cls = _extract_class(
        proxy_src,
        "GenerationExecutorProxy",
        {
            "_get_admission_lock",
            "_retire_postprocessed_result",
            "_fail_results_once",
            "_mark_engine_dead",
            "dispatch_result_task",
        },
        ns,
    )

    p = proxy_cls.__new__(proxy_cls)
    p._admission_lock = threading.Lock()
    p._thinking_lock = threading.Lock()
    p._serve_engine_wire_mode = "off"
    p._engine_dead = False
    p._fatal_error = None
    p.doing_shutdown = False
    p._frontend_id = 0
    p._frontend_postproc_pool = None
    p._request_sender = None
    p._wire_decode_logged_handles = None
    p._worker_confirmed_dead = False
    p._cleanup_proxy_pending_shm = lambda: None
    p.result_queue = queue.Queue()

    res_q: Any = _FakeSyncQueue() if use_sync_queue else queue.Queue()
    result_obj = SimpleNamespace(
        request_id=1,
        sampling_params=SimpleNamespace(logprobs=None),
        queue=res_q,
    )
    p._results = {1: result_obj}

    consume_entered = threading.Event()
    chunk = SimpleNamespace(
        client_id=1,
        result=SimpleNamespace(is_final=False, is_request_done=False),
        has_error=lambda: False,
    )

    def _consume(res: Any):
        consume_entered.set()
        # Wait until _mark_engine_dead delivers EngineDeadError without needing _thinking_lock.
        deadline = __import__("time").monotonic() + 2.0
        while True:
            has_item = (len(res_q.items) > 0) if use_sync_queue else (not res_q.empty())
            if has_item:
                break
            assert __import__("time").monotonic() < deadline
            threading.Event().wait(0.001)
        return res, False, None

    p._thinking_requests = {1: {1: SimpleNamespace(consume=_consume, sequence_index=0)}}
    p.result_queue.put(chunk)

    t_disp = threading.Thread(target=p.dispatch_result_task, daemon=True)
    t_disp.start()
    assert consume_entered.wait(timeout=2.0)

    p._mark_engine_dead(RuntimeError("dead"), unlink_pending_shm=False)
    t_disp.join(timeout=2.0)
    assert not t_disp.is_alive()

    items = res_q.items if use_sync_queue else [res_q.get_nowait() for _ in range(res_q.qsize())]
    assert len(items) == 1 and isinstance(items[0], _EngineDeadError)
    assert released == [chunk]


def test_thinking_abort_racing_local_death_does_not_duplicate_cancel_on_shutdown():
    import queue

    base_cls, front_cls, _cancel_cls = _extract_proxy_abort_classes()
    _ = base_cls

    p = front_cls()
    sent: list[int] = []
    res_q: queue.Queue = queue.Queue()
    result_obj = SimpleNamespace(request_id=100, _aborted=False, queue=res_q)
    budget = SimpleNamespace(submitted=True, aborted=False)

    p.__dict__.update(
        _is_supervised=False,
        _engine_dead=False,
        _fatal_error=None,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={101: result_obj},
        _thinking_requests={100: {101: budget}},
        _request_sender=None,
        _frontend_postproc_pool=None,
        _serve_engine_wire_mode="off",
        doing_shutdown=False,
        _wait_inflight_submits=lambda: None,
        _fail_results_once=lambda rs, err, **_kw: (
            [r.queue.put(err) for r in rs],
            p._results.clear(),
        ),
        _send_request=lambda req, **_kw: (sent.append(req.id), True)[1],
    )

    orig_discard = p._discard_deferred_abort_id
    death_thread: list[threading.Thread] = []

    def _race_death_during_discard(req_id: int) -> None:
        orig_discard(req_id)
        t = threading.Thread(
            target=lambda: p._mark_engine_dead(RuntimeError("local"), unlink_pending_shm=False),
            daemon=True,
        )
        death_thread.append(t)
        t.start()
        # Give death thread time to attempt _record_deferred_aborts_locked while
        # abort_request holds _deferred_abort_lock.
        threading.Event().wait(0.05)

    p._discard_deferred_abort_id = _race_death_during_discard
    p.abort_request(100)
    assert len(death_thread) == 1
    death_thread[0].join(timeout=2.0)
    assert not death_thread[0].is_alive()
    assert budget.aborted is True
    assert not getattr(p, "_deferred_abort_ids", set())
    assert sent == [101]

    p.pre_shutdown()
    assert sent == [101]


def test_thinking_continuation_id_handoff_racing_local_death_does_not_re_record_old_id():
    import queue
    from typing import Any, Callable, Optional

    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"

    class _CancellingRequest:
        def __init__(self, cid: int) -> None:
            self.id = cid

    ns: dict[str, Any] = {
        "Callable": Callable,
        "Optional": Optional,
        "Empty": queue.Empty,
        "contextlib": __import__("contextlib"),
        "pickle": __import__("pickle"),
        "threading": threading,
        "time": __import__("time"),
        "zmq": SimpleNamespace(ZMQError=OSError),
        "CancellingRequest": _CancellingRequest,
        "EngineDeadError": RuntimeError,
        "ErrorResponse": type("ErrorResponse", (), {}),
        "GenerationResult": object,
        "PackedResponses": type("PackedResponses", (), {}),
        "PostprocWorker": SimpleNamespace(Output=type("Output", (), {})),
        "RawServeEngineFrame": type("RawServeEngineFrame", (), {}),
        "RequestSendCancelled": type("RequestSendCancelled", (Exception,), {}),
        "StrictProtoWireError": type("StrictProtoWireError", (Exception,), {}),
        "_SyncQueue": type("_SyncQueue", (), {}),
        "_unique_results": lambda vals: list({id(r): r for r in list(vals)}.values()),
        "_signal_terminal_published": lambda _r: None,
        "global_tracer": lambda: SimpleNamespace(log_instant=lambda *a, **k: None),
        "is_llm_response": lambda _r: True,
        "release_undelivered_response": lambda _r: None,
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    _extract_class(
        proxy_src,
        "GenerationExecutorProxy",
        {
            "_engine_unreachable",
            "_request_send_stopped",
            "_arm_request_shutdown_deadline",
            "_get_admission_lock",
            "_mark_engine_dead",
            "_record_deferred_abort_id",
            "_discard_deferred_abort_id",
            "_cancel_thinking_candidate",
            "_abort_thinking_candidates",
            "_abort_all_requests",
            "_send_request",
            "dispatch_result_task",
        },
        ns,
    )
    front_cls = _extract_class(
        proxy_src,
        "GenerationExecutorFrontendProxy",
        {
            "_engine_unreachable",
            "_record_deferred_abort_id",
            "_record_deferred_aborts_locked",
            "pre_shutdown",
        },
        ns,
        bases=("GenerationExecutorProxy",),
    )

    p = front_cls()
    cancelled: list[int] = []
    res_q: queue.Queue = queue.Queue()
    result_obj = SimpleNamespace(
        request_id=101,
        sampling_params=SimpleNamespace(logprobs=None),
        queue=res_q,
    )
    continuation = SimpleNamespace(id=0, set_id=lambda cid: setattr(continuation, "id", cid))

    class _SwitchBudget:
        def __init__(self) -> None:
            self.submitted = True
            self.aborted = False
            self.sequence_index = 0

        def consume(self, _res: Any):
            return None, True, continuation

    budget = _SwitchBudget()
    death_threads: list[threading.Thread] = []

    class _PopPauseDict(dict):
        def pop(self, key, *args):
            val = super().pop(key, *args)
            if key == 101 and not death_threads:
                t = threading.Thread(
                    target=lambda: p._mark_engine_dead(
                        RuntimeError("local"), unlink_pending_shm=False
                    ),
                    daemon=True,
                )
                death_threads.append(t)
                t.start()
                threading.Event().wait(0.05)
            return val

    def _send_request(req: Any, **_kw: Any) -> bool:
        if isinstance(req, _CancellingRequest):
            cancelled.append(req.id)
        return True

    p.__dict__.update(
        _is_supervised=False,
        _engine_dead=False,
        _fatal_error=None,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results=_PopPauseDict({101: result_obj}),
        _thinking_requests={101: {101: budget}},
        _request_sender=None,
        _frontend_postproc_pool=None,
        _serve_engine_wire_mode="off",
        _frontend_id=0,
        _wire_decode_logged_handles=None,
        doing_shutdown=False,
        result_queue=queue.Queue(),
        _get_next_client_id=lambda: 102,
        _wait_inflight_submits=lambda: None,
        _fail_results_once=lambda rs, err, **_kw: p._results.clear(),
        _send_request=_send_request,
    )
    p.result_queue.put(SimpleNamespace(client_id=101))
    assert p.dispatch_result_task() is True
    assert len(death_threads) == 1
    death_threads[0].join(timeout=2.0)
    assert not death_threads[0].is_alive()
    assert 101 not in getattr(p, "_deferred_abort_ids", set())
    assert 102 in getattr(p, "_deferred_abort_ids", set())

    p.pre_shutdown()
    assert cancelled == [101, 102]


def test_thinking_continuation_was_done_no_cancel_racing_local_death_during_send():
    import queue
    from typing import Any, Callable, Optional

    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"

    class _CancellingRequest:
        def __init__(self, cid: int) -> None:
            self.id = cid

    ns: dict[str, Any] = {
        "Callable": Callable,
        "Optional": Optional,
        "Empty": queue.Empty,
        "contextlib": __import__("contextlib"),
        "pickle": __import__("pickle"),
        "threading": threading,
        "time": __import__("time"),
        "zmq": SimpleNamespace(ZMQError=OSError),
        "CancellingRequest": _CancellingRequest,
        "EngineDeadError": RuntimeError,
        "ErrorResponse": type("ErrorResponse", (), {}),
        "GenerationResult": object,
        "PackedResponses": type("PackedResponses", (), {}),
        "PostprocWorker": SimpleNamespace(Output=type("Output", (), {})),
        "RawServeEngineFrame": type("RawServeEngineFrame", (), {}),
        "RequestSendCancelled": type("RequestSendCancelled", (Exception,), {}),
        "StrictProtoWireError": type("StrictProtoWireError", (Exception,), {}),
        "_SyncQueue": type("_SyncQueue", (), {}),
        "_unique_results": lambda vals: list({id(r): r for r in list(vals)}.values()),
        "_signal_terminal_published": lambda _r: None,
        "global_tracer": lambda: SimpleNamespace(log_instant=lambda *a, **k: None),
        "is_llm_response": lambda _r: True,
        "release_undelivered_response": lambda _r: None,
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    _extract_class(
        proxy_src,
        "GenerationExecutorProxy",
        {
            "_engine_unreachable",
            "_request_send_stopped",
            "_arm_request_shutdown_deadline",
            "_get_admission_lock",
            "_mark_engine_dead",
            "_fail_results_once",
            "_retire_postprocessed_result",
            "_record_deferred_abort_id",
            "_discard_deferred_abort_id",
            "_cancel_thinking_candidate",
            "_abort_thinking_candidates",
            "_abort_all_requests",
            "_send_request",
            "dispatch_result_task",
        },
        ns,
    )
    front_cls = _extract_class(
        proxy_src,
        "GenerationExecutorFrontendProxy",
        {
            "_engine_unreachable",
            "_record_deferred_abort_id",
            "_record_deferred_aborts_locked",
            "pre_shutdown",
        },
        ns,
        bases=("GenerationExecutorProxy",),
    )

    p = front_cls()
    cancelled: list[int] = []
    res_q: queue.Queue = queue.Queue()
    result_obj = SimpleNamespace(
        request_id=101,
        sampling_params=SimpleNamespace(logprobs=None),
        queue=res_q,
    )
    continuation = SimpleNamespace(id=0, set_id=lambda cid: setattr(continuation, "id", cid))

    class _DoneSwitchBudget:
        def __init__(self) -> None:
            self.submitted = True
            self.aborted = False
            self.sequence_index = 0

        def consume(self, _res: Any):
            return (
                SimpleNamespace(
                    has_error=lambda: False,
                    result=SimpleNamespace(is_final=False),
                ),
                False,
                continuation,
            )

    budget = _DoneSwitchBudget()
    death_threads: list[threading.Thread] = []

    def _send_request(req: Any, **_kw: Any) -> bool:
        if isinstance(req, _CancellingRequest):
            cancelled.append(req.id)
        else:
            t = threading.Thread(
                target=lambda: p._mark_engine_dead(RuntimeError("local"), unlink_pending_shm=False),
                daemon=True,
            )
            death_threads.append(t)
            t.start()
            assert isinstance(res_q.get(timeout=2.0), RuntimeError)
        return True

    p.__dict__.update(
        _is_supervised=False,
        _engine_dead=False,
        _fatal_error=None,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={101: result_obj},
        _thinking_requests={101: {101: budget}},
        _request_sender=None,
        _frontend_postproc_pool=None,
        _serve_engine_wire_mode="off",
        _frontend_id=0,
        _wire_decode_logged_handles=None,
        doing_shutdown=False,
        result_queue=queue.Queue(),
        _get_next_client_id=lambda: 102,
        _wait_inflight_submits=lambda: None,
        _send_request=_send_request,
    )
    p.result_queue.put(SimpleNamespace(client_id=101))
    assert p.dispatch_result_task() is True
    assert len(death_threads) == 1
    death_threads[0].join(timeout=2.0)
    assert not death_threads[0].is_alive()
    assert getattr(p, "_deferred_abort_ids", set()) == {102}

    p.pre_shutdown()
    assert cancelled == [102]


def test_thinking_continuation_was_done_no_cancel_racing_local_death_before_send():
    import queue
    from typing import Any, Callable, Optional

    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"

    class _CancellingRequest:
        def __init__(self, cid: int) -> None:
            self.id = cid

    ns: dict[str, Any] = {
        "Callable": Callable,
        "Optional": Optional,
        "Empty": queue.Empty,
        "contextlib": __import__("contextlib"),
        "pickle": __import__("pickle"),
        "threading": threading,
        "time": __import__("time"),
        "zmq": SimpleNamespace(ZMQError=OSError),
        "CancellingRequest": _CancellingRequest,
        "EngineDeadError": RuntimeError,
        "ErrorResponse": type("ErrorResponse", (), {}),
        "GenerationResult": object,
        "PackedResponses": type("PackedResponses", (), {}),
        "PostprocWorker": SimpleNamespace(Output=type("Output", (), {})),
        "RawServeEngineFrame": type("RawServeEngineFrame", (), {}),
        "RequestSendCancelled": type("RequestSendCancelled", (Exception,), {}),
        "StrictProtoWireError": type("StrictProtoWireError", (Exception,), {}),
        "_SyncQueue": type("_SyncQueue", (), {}),
        "_unique_results": lambda vals: list({id(r): r for r in list(vals)}.values()),
        "_signal_terminal_published": lambda _r: None,
        "global_tracer": lambda: SimpleNamespace(log_instant=lambda *a, **k: None),
        "is_llm_response": lambda _r: True,
        "release_undelivered_response": lambda _r: None,
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    _extract_class(
        proxy_src,
        "GenerationExecutorProxy",
        {
            "_engine_unreachable",
            "_request_send_stopped",
            "_arm_request_shutdown_deadline",
            "_get_admission_lock",
            "_mark_engine_dead",
            "_fail_results_once",
            "_retire_postprocessed_result",
            "_record_deferred_abort_id",
            "_discard_deferred_abort_id",
            "_cancel_thinking_candidate",
            "_abort_thinking_candidates",
            "_abort_all_requests",
            "_send_request",
            "dispatch_result_task",
        },
        ns,
    )
    front_cls = _extract_class(
        proxy_src,
        "GenerationExecutorFrontendProxy",
        {
            "_engine_unreachable",
            "_record_deferred_abort_id",
            "_record_deferred_aborts_locked",
            "pre_shutdown",
        },
        ns,
        bases=("GenerationExecutorProxy",),
    )

    p = front_cls()
    cancelled: list[int] = []
    res_q: queue.Queue = queue.Queue()
    result_obj = SimpleNamespace(
        request_id=101,
        sampling_params=SimpleNamespace(logprobs=None),
        queue=res_q,
    )
    continuation = SimpleNamespace(id=0, set_id=lambda cid: setattr(continuation, "id", cid))
    death_threads: list[threading.Thread] = []

    class _DoneBeforeSendBudget:
        def __init__(self) -> None:
            self.submitted = True
            self.aborted = False
            self.sequence_index = 0

        def consume(self, _res: Any):
            t = threading.Thread(
                target=lambda: p._mark_engine_dead(RuntimeError("local"), unlink_pending_shm=False),
                daemon=True,
            )
            death_threads.append(t)
            t.start()
            assert isinstance(res_q.get(timeout=2.0), RuntimeError)
            return (
                SimpleNamespace(
                    has_error=lambda: False,
                    result=SimpleNamespace(is_final=False),
                ),
                False,
                continuation,
            )

    budget = _DoneBeforeSendBudget()

    def _send_request(req: Any, **_kw: Any) -> bool:
        if isinstance(req, _CancellingRequest):
            cancelled.append(req.id)
            return True
        raise AssertionError("unexpected continuation send after engine death")

    p.__dict__.update(
        _is_supervised=False,
        _engine_dead=False,
        _fatal_error=None,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={101: result_obj},
        _thinking_requests={101: {101: budget}},
        _request_sender=None,
        _frontend_postproc_pool=None,
        _serve_engine_wire_mode="off",
        _frontend_id=0,
        _wire_decode_logged_handles=None,
        doing_shutdown=False,
        result_queue=queue.Queue(),
        _get_next_client_id=lambda: 102,
        _wait_inflight_submits=lambda: None,
        _send_request=_send_request,
    )
    p.result_queue.put(SimpleNamespace(client_id=101))
    assert p.dispatch_result_task() is True
    assert len(death_threads) == 1
    death_threads[0].join(timeout=2.0)
    assert not death_threads[0].is_alive()
    assert not getattr(p, "_deferred_abort_ids", set())

    p.pre_shutdown()
    assert cancelled == []


def test_thinking_normal_terminal_completion_racing_local_death_does_not_cancel():
    import queue
    from typing import Any, Callable, Optional

    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"

    class _CancellingRequest:
        def __init__(self, cid: int) -> None:
            self.id = cid

    ns: dict[str, Any] = {
        "Callable": Callable,
        "Optional": Optional,
        "Empty": queue.Empty,
        "contextlib": __import__("contextlib"),
        "pickle": __import__("pickle"),
        "threading": threading,
        "time": __import__("time"),
        "zmq": SimpleNamespace(ZMQError=OSError),
        "CancellingRequest": _CancellingRequest,
        "EngineDeadError": RuntimeError,
        "ErrorResponse": type("ErrorResponse", (), {}),
        "GenerationResult": object,
        "PackedResponses": type("PackedResponses", (), {}),
        "PostprocWorker": SimpleNamespace(Output=type("Output", (), {})),
        "RawServeEngineFrame": type("RawServeEngineFrame", (), {}),
        "RequestSendCancelled": type("RequestSendCancelled", (Exception,), {}),
        "StrictProtoWireError": type("StrictProtoWireError", (Exception,), {}),
        "_SyncQueue": type("_SyncQueue", (), {}),
        "_unique_results": lambda vals: list({id(r): r for r in list(vals)}.values()),
        "_signal_terminal_published": lambda _r: None,
        "global_tracer": lambda: SimpleNamespace(log_instant=lambda *a, **k: None),
        "is_llm_response": lambda _r: True,
        "release_undelivered_response": lambda _r: None,
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    _extract_class(
        proxy_src,
        "GenerationExecutorProxy",
        {
            "_engine_unreachable",
            "_request_send_stopped",
            "_arm_request_shutdown_deadline",
            "_get_admission_lock",
            "_mark_engine_dead",
            "_fail_results_once",
            "_retire_postprocessed_result",
            "_record_deferred_abort_id",
            "_discard_deferred_abort_id",
            "_cancel_thinking_candidate",
            "_abort_thinking_candidates",
            "_abort_all_requests",
            "_send_request",
            "dispatch_result_task",
        },
        ns,
    )
    front_cls = _extract_class(
        proxy_src,
        "GenerationExecutorFrontendProxy",
        {
            "_engine_unreachable",
            "_record_deferred_abort_id",
            "_record_deferred_aborts_locked",
            "pre_shutdown",
        },
        ns,
        bases=("GenerationExecutorProxy",),
    )

    p = front_cls()
    cancelled: list[int] = []
    res_q: queue.Queue = queue.Queue()
    result_obj = SimpleNamespace(
        request_id=101,
        sampling_params=SimpleNamespace(logprobs=None),
        queue=res_q,
    )
    death_threads: list[threading.Thread] = []

    class _NormalFinalBudget:
        def __init__(self) -> None:
            self.submitted = True
            self.aborted = False
            self.sequence_index = 0

        def consume(self, _res: Any):
            t = threading.Thread(
                target=lambda: p._mark_engine_dead(RuntimeError("local"), unlink_pending_shm=False),
                daemon=True,
            )
            death_threads.append(t)
            t.start()
            assert isinstance(res_q.get(timeout=2.0), RuntimeError)
            return (
                SimpleNamespace(
                    has_error=lambda: False,
                    result=SimpleNamespace(is_final=True, is_request_done=True),
                ),
                False,
                None,
            )

    budget = _NormalFinalBudget()

    def _send_request(req: Any, **_kw: Any) -> bool:
        if isinstance(req, _CancellingRequest):
            cancelled.append(req.id)
            return True
        raise AssertionError("unexpected request send")

    p.__dict__.update(
        _is_supervised=False,
        _engine_dead=False,
        _fatal_error=None,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={101: result_obj},
        _thinking_requests={101: {101: budget}},
        _request_sender=None,
        _frontend_postproc_pool=None,
        _serve_engine_wire_mode="off",
        _frontend_id=0,
        _wire_decode_logged_handles=None,
        doing_shutdown=False,
        result_queue=queue.Queue(),
        _get_next_client_id=lambda: 102,
        _wait_inflight_submits=lambda: None,
        _send_request=_send_request,
    )
    p.result_queue.put(SimpleNamespace(client_id=101))
    assert p.dispatch_result_task() is True
    assert len(death_threads) == 1
    death_threads[0].join(timeout=2.0)
    assert not death_threads[0].is_alive()
    assert budget.submitted is False
    assert not getattr(p, "_deferred_abort_ids", set())

    p.pre_shutdown()
    assert cancelled == []


def test_engine_error_response_and_postproc_terminal_and_retirement_avoid_spurious_cancel():
    import queue
    from typing import Any, Callable, Optional
    from weakref import WeakKeyDictionary

    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"
    postproc_src = _ROOT / "tensorrt_llm/llmapi/engine_client/frontend_postproc.py"

    class _CancellingRequest:
        def __init__(self, cid: int) -> None:
            self.id = cid

    class _ErrorResponse:
        def __init__(
            self, client_id: int = 101, err: str = "engine err", req_id: int = 101
        ) -> None:
            self.client_id = client_id
            self.error_msg = err
            self.request_id = req_id

    ns: dict[str, Any] = {
        "Callable": Callable,
        "Optional": Optional,
        "Empty": queue.Empty,
        "contextlib": __import__("contextlib"),
        "pickle": __import__("pickle"),
        "threading": threading,
        "time": __import__("time"),
        "zmq": SimpleNamespace(ZMQError=OSError),
        "CancellingRequest": _CancellingRequest,
        "EngineDeadError": RuntimeError,
        "ErrorResponse": _ErrorResponse,
        "GenerationResult": object,
        "PackedResponses": type("PackedResponses", (), {}),
        "PostprocWorker": SimpleNamespace(Output=type("Output", (), {})),
        "RawServeEngineFrame": type("RawServeEngineFrame", (), {}),
        "RequestSendCancelled": type("RequestSendCancelled", (Exception,), {}),
        "StrictProtoWireError": type("StrictProtoWireError", (Exception,), {}),
        "_SyncQueue": type("_SyncQueue", (), {}),
        "_unique_results": lambda vals: list({id(r): r for r in list(vals)}.values()),
        "_signal_terminal_published": lambda _r: None,
        "global_tracer": lambda: SimpleNamespace(log_instant=lambda *a, **k: None),
        "is_llm_response": lambda r: not isinstance(r, _ErrorResponse),
        "release_undelivered_response": lambda _r: None,
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    _extract_class(
        proxy_src,
        "GenerationExecutorProxy",
        {
            "_engine_unreachable",
            "_request_send_stopped",
            "_arm_request_shutdown_deadline",
            "_get_admission_lock",
            "_mark_engine_dead",
            "_fail_results_once",
            "_retire_postprocessed_result",
            "_record_deferred_abort_id",
            "_discard_deferred_abort_id",
            "_cancel_thinking_candidate",
            "_abort_thinking_candidates",
            "_abort_all_requests",
            "_send_request",
            "dispatch_result_task",
        },
        ns,
    )
    front_cls = _extract_class(
        proxy_src,
        "GenerationExecutorFrontendProxy",
        {
            "_engine_unreachable",
            "_record_deferred_abort_id",
            "_record_deferred_aborts_locked",
            "pre_shutdown",
        },
        ns,
        bases=("GenerationExecutorProxy",),
    )

    # Case 1: Engine-returned ErrorResponse on a thinking candidate clears deferred abort.
    p1 = front_cls()
    cancelled1: list[int] = []
    res_q1: queue.Queue = queue.Queue()
    result1 = SimpleNamespace(
        request_id=101,
        sampling_params=SimpleNamespace(logprobs=None),
        queue=res_q1,
    )
    death_threads: list[threading.Thread] = []

    class _EngineErrBudget:
        def __init__(self) -> None:
            self.submitted = True
            self.aborted = False
            self.sequence_index = 0

        def consume(self, _res: Any):
            t = threading.Thread(
                target=lambda: p1._mark_engine_dead(
                    RuntimeError("local"), unlink_pending_shm=False
                ),
                daemon=True,
            )
            death_threads.append(t)
            t.start()
            assert isinstance(res_q1.get(timeout=2.0), RuntimeError)
            return _ErrorResponse(101, "engine rejected", 101), False, None

    budget1 = _EngineErrBudget()
    p1.__dict__.update(
        _is_supervised=False,
        _engine_dead=False,
        _fatal_error=None,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={101: result1},
        _thinking_requests={101: {101: budget1}},
        _request_sender=None,
        _frontend_postproc_pool=None,
        _serve_engine_wire_mode="off",
        _frontend_id=0,
        _wire_decode_logged_handles=None,
        doing_shutdown=False,
        result_queue=queue.Queue(),
        _get_next_client_id=lambda: 102,
        _wait_inflight_submits=lambda: None,
        _send_request=lambda req, **_kw: cancelled1.append(req.id) or True,
    )
    p1.result_queue.put(_ErrorResponse(101, "engine rejected", 101))
    assert p1.dispatch_result_task() is True
    death_threads[0].join(timeout=2.0)
    assert budget1.submitted is False
    assert not getattr(p1, "_deferred_abort_ids", set())
    p1.pre_shutdown()
    assert cancelled1 == []

    # Case 2: Non-thinking request with frontend_postproc terminal response skips deferred abort.
    pool_ns: dict[str, Any] = {
        "Event": threading.Event,
        "WeakKeyDictionary": WeakKeyDictionary,
        "EngineDeadError": RuntimeError,
        "GenerationResult": object,
        "Response": object,
        "PostprocWorker": SimpleNamespace(Output=type("Output", (), {})),
        "Retire": Any,
        "AsyncQueue": type("AsyncQueue", (), {"EventLoopShutdownError": RuntimeError}),
        "release_undelivered_response": lambda _r: None,
    }
    pool_cls = _extract_class(
        postproc_src,
        "FrontendPostprocPool",
        {
            "submit",
            "deliver_many",
            "retire_many",
            "fail_many",
            "_claim_final_locked",
            "_put_terminal_once",
            "_put_output",
        },
        pool_ns,
    )
    pool = pool_cls.__new__(pool_cls)
    pool._lock = threading.Lock()
    pool._closed = False
    pool._finished = WeakKeyDictionary()
    pool._pending = {}
    pool._shards = [SimpleNamespace(index=0, dead=False, queue=queue.Queue())]

    class _WeakResult:
        def __init__(self, request_id: int) -> None:
            self.request_id = request_id
            self.sampling_params = SimpleNamespace(logprobs=None)
            self.queue: queue.Queue = queue.Queue()

        def abort(self) -> None:
            pass

    p2 = front_cls()
    cancelled2: list[int] = []
    r2 = _WeakResult(201)
    p2.__dict__.update(
        _is_supervised=False,
        _engine_dead=False,
        _fatal_error=None,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={201: r2},
        _thinking_requests={},
        _request_sender=None,
        _frontend_postproc_pool=pool,
        _serve_engine_wire_mode="off",
        _frontend_id=0,
        _wire_decode_logged_handles=None,
        doing_shutdown=False,
        result_queue=queue.Queue(),
        _wait_inflight_submits=lambda: None,
        _send_request=lambda req, **_kw: cancelled2.append(req.id) or True,
    )
    p2.result_queue.put(
        SimpleNamespace(
            client_id=201,
            has_error=lambda: False,
            result=SimpleNamespace(is_final=True),
        )
    )
    assert p2.dispatch_result_task() is True
    p2._mark_engine_dead(RuntimeError("local"), unlink_pending_shm=False)
    assert not getattr(p2, "_deferred_abort_ids", set())
    p2.pre_shutdown()
    assert cancelled2 == []

    # Case 3: _retire_postprocessed_result pops _thinking_requests and _results atomically
    # under _deferred_abort_lock so a concurrent death scan cannot see an orphaned _results entry.
    p3 = front_cls()
    cancelled3: list[int] = []
    r3 = _WeakResult(301)
    budget3 = SimpleNamespace(submitted=False, aborted=False)
    scan_threads: list[threading.Thread] = []

    class _SplitPopDict(dict):
        def pop(self, key, *args):
            val = super().pop(key, *args)
            if key == 301 and not scan_threads:
                t = threading.Thread(target=p3._record_deferred_aborts_locked, daemon=True)
                scan_threads.append(t)
                t.start()
                threading.Event().wait(0.05)
            return val

    p3.__dict__.update(
        _is_supervised=False,
        _engine_dead=False,
        _fatal_error=None,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={301: r3},
        _thinking_requests=_SplitPopDict({301: {301: budget3}}),
        _request_sender=None,
        _frontend_postproc_pool=None,
        _wire_decode_logged_handles=None,
        doing_shutdown=False,
        _wait_inflight_submits=lambda: None,
        _send_request=lambda req, **_kw: cancelled3.append(req.id) or True,
    )
    p3._retire_postprocessed_result(301, r3)
    assert len(scan_threads) == 1
    scan_threads[0].join(timeout=2.0)
    assert not scan_threads[0].is_alive()
    assert not getattr(p3, "_deferred_abort_ids", set())
    p3.pre_shutdown()
    assert cancelled3 == []

    # Case 4: Thinking cancel send rejection records deferred abort ID for shutdown retry.
    p4 = front_cls()
    cancelled4: list[int] = []
    res_q4: queue.Queue = queue.Queue()
    r4 = _WeakResult(401)
    r4.queue = res_q4
    budget4 = SimpleNamespace(
        submitted=True,
        aborted=False,
        sequence_index=0,
        consume=lambda _res: (None, True, None),
    )
    p4.__dict__.update(
        _is_supervised=False,
        _engine_dead=False,
        _fatal_error=None,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={401: r4},
        _thinking_requests={401: {401: budget4}},
        _request_sender=None,
        _frontend_postproc_pool=None,
        _serve_engine_wire_mode="off",
        _frontend_id=0,
        _wire_decode_logged_handles=None,
        doing_shutdown=False,
        result_queue=queue.Queue(),
        _wait_inflight_submits=lambda: None,
        _send_request=lambda _req, **_kw: False,
    )
    p4.result_queue.put(SimpleNamespace(client_id=401))
    assert p4.dispatch_result_task() is True
    err_item = res_q4.get_nowait()
    assert isinstance(err_item, _ErrorResponse)
    assert getattr(p4, "_deferred_abort_ids", set()) == {401}
    p4._send_request = lambda req, **_kw: cancelled4.append(req.id) or True
    p4.pre_shutdown()
    assert cancelled4 == [401]

    # Case 5: Active shutdown (_abort_all_requests) skips non-thinking results already
    # marked _engine_request_done while queued in frontend_postproc.
    p5 = front_cls()
    cancelled5: list[int] = []
    r5 = _WeakResult(501)
    r5.abort = lambda: cancelled5.append(501)  # type: ignore[method-assign]
    p5.__dict__.update(
        _is_supervised=False,
        _engine_dead=False,
        _fatal_error=None,
        _request_transport_closed=False,
        _request_shutdown_deadline=None,
        _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
        _thinking_lock=threading.Lock(),
        _admission_lock=threading.Lock(),
        _results={501: r5},
        _thinking_requests={},
        _request_sender=None,
        _frontend_postproc_pool=pool,
        _serve_engine_wire_mode="off",
        _frontend_id=0,
        _wire_decode_logged_handles=None,
        doing_shutdown=False,
        result_queue=queue.Queue(),
        _wait_inflight_submits=lambda: None,
        _send_request=lambda req, **_kw: cancelled5.append(req.id) or True,
    )
    p5.result_queue.put(
        SimpleNamespace(
            client_id=501,
            has_error=lambda: False,
            result=SimpleNamespace(is_final=True),
        )
    )
    assert p5.dispatch_result_task() is True
    assert getattr(r5, "_engine_request_done", False) is True
    p5.pre_shutdown()
    assert cancelled5 == []

    # Case 6: Local proto row decode error whose immediate cancel is rejected preserves
    # the deferred abort ID so pre_shutdown retries cancellation once capacity clears.
    ns["__package__"] = "_fake_decode_pkg"
    decode_mod = types.ModuleType("_fake_decode_pkg.zmq_wire")

    def _fake_decode(*_args: Any, failed_handles_out: list, **_kwargs: Any):
        failed_handles_out.append((601, ValueError("bad row")))
        return [_ErrorResponse(601, "Failed to decode response payload", 601)]

    decode_mod.proxy_decode_raw_frame = _fake_decode  # type: ignore[attr-defined]
    prev_mod = sys.modules.get("_fake_decode_pkg.zmq_wire")
    sys.modules["_fake_decode_pkg.zmq_wire"] = decode_mod
    try:
        ns_decode = dict(ns)
        _extract_class(
            proxy_src,
            "GenerationExecutorProxy",
            {
                "_engine_unreachable",
                "_request_send_stopped",
                "_arm_request_shutdown_deadline",
                "_get_admission_lock",
                "_mark_engine_dead",
                "_fail_results_once",
                "_retire_postprocessed_result",
                "_record_deferred_abort_id",
                "_discard_deferred_abort_id",
                "_cancel_thinking_candidate",
                "_abort_thinking_candidates",
                "_abort_all_requests",
                "_send_request",
                "abort_request",
                "dispatch_result_task",
            },
            ns_decode,
        )
        front_decode_cls = _extract_class(
            proxy_src,
            "GenerationExecutorFrontendProxy",
            {
                "_engine_unreachable",
                "_record_deferred_abort_id",
                "_record_deferred_aborts_locked",
                "pre_shutdown",
            },
            ns_decode,
            bases=("GenerationExecutorProxy",),
        )
        p6 = front_decode_cls()
        attempts6: list[int] = []

        def _send6(req: Any, **_kw: Any) -> bool:
            attempts6.append(req.id)
            return len(attempts6) > 1

        frame6 = ns["RawServeEngineFrame"]()
        frame6.data = b""
        r6 = _WeakResult(601)
        p6.__dict__.update(
            _is_supervised=False,
            _engine_dead=False,
            _fatal_error=None,
            _request_transport_closed=False,
            _request_shutdown_deadline=None,
            _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
            _thinking_lock=threading.Lock(),
            _admission_lock=threading.Lock(),
            _results={601: r6},
            _thinking_requests={},
            _request_sender=object(),
            _frontend_postproc_pool=None,
            _serve_engine_wire_mode="off",
            _frontend_id=0,
            _wire_decode_logged_handles=None,
            doing_shutdown=False,
            result_queue=SimpleNamespace(get=lambda: frame6, queue=SimpleNamespace(hmac_key=None)),
            _wait_inflight_submits=lambda: None,
            _send_request=_send6,
        )
        assert p6.dispatch_result_task() is True
        assert attempts6 == [601]
        assert getattr(p6, "_deferred_abort_ids", set()) == {601}
        p6.pre_shutdown()
        assert attempts6 == [601, 601]

        # Same decode failure when _request_sender is None records deferred abort
        # directly so pre_shutdown still cancels the request on the shared engine.
        p6b = front_decode_cls()
        attempts6b: list[int] = []
        r6b = _WeakResult(601)
        p6b.__dict__.update(
            _is_supervised=False,
            _engine_dead=False,
            _fatal_error=None,
            _request_transport_closed=False,
            _request_shutdown_deadline=None,
            _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
            _thinking_lock=threading.Lock(),
            _admission_lock=threading.Lock(),
            _results={601: r6b},
            _thinking_requests={},
            _request_sender=None,
            _frontend_postproc_pool=None,
            _serve_engine_wire_mode="off",
            _frontend_id=0,
            _wire_decode_logged_handles=None,
            doing_shutdown=False,
            result_queue=SimpleNamespace(get=lambda: frame6, queue=SimpleNamespace(hmac_key=None)),
            _wait_inflight_submits=lambda: None,
            _send_request=lambda req, **_kw: attempts6b.append(req.id) or True,
        )
        assert p6b.dispatch_result_task() is True
        assert attempts6b == []
        assert getattr(p6b, "_deferred_abort_ids", set()) == {601}
        p6b.pre_shutdown()
        assert attempts6b == [601]

        # Multi-candidate sibling cancel hitting transient OSError records deferred
        # abort so pre_shutdown retries cancellation for both failed and sibling IDs.
        p6c = front_decode_cls()
        attempts6c: list[int] = []
        r6c = _WeakResult(601)

        def _send6c(req: Any, **_kw: Any) -> bool:
            attempts6c.append(req.id)
            if attempts6c == [602]:
                raise OSError("transient transport error")
            return True

        p6c.__dict__.update(
            _is_supervised=False,
            _engine_dead=False,
            _fatal_error=None,
            _request_transport_closed=False,
            _request_shutdown_deadline=None,
            _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
            _thinking_lock=threading.Lock(),
            _admission_lock=threading.Lock(),
            _results={601: r6c, 602: r6c},
            _thinking_requests={
                601: {
                    cid: SimpleNamespace(
                        submitted=True,
                        aborted=False,
                        consume=lambda response: (response, False, None),
                    )
                    for cid in (601, 602)
                }
            },
            _request_sender=None,
            _frontend_postproc_pool=None,
            _serve_engine_wire_mode="off",
            _frontend_id=0,
            _wire_decode_logged_handles=None,
            doing_shutdown=False,
            result_queue=SimpleNamespace(get=lambda: frame6, queue=SimpleNamespace(hmac_key=None)),
            _wait_inflight_submits=lambda: None,
            _send_request=_send6c,
        )
        assert p6c.dispatch_result_task() is True
        assert attempts6c == [602]
        assert getattr(p6c, "_deferred_abort_ids", set()) == {601, 602}
        p6c.pre_shutdown()
        assert attempts6c == [602, 601, 602]

        # Non-thinking decode error with _request_sender present whose cancel
        # raises transient OSError records deferred abort for pre_shutdown retry.
        p6d = front_decode_cls()
        attempts6d: list[int] = []
        r6d = _WeakResult(601)

        def _send6d(req: Any, **_kw: Any) -> bool:
            attempts6d.append(req.id)
            if len(attempts6d) == 1:
                raise OSError("transient transport error")
            return True

        p6d.__dict__.update(
            _is_supervised=False,
            _engine_dead=False,
            _fatal_error=None,
            _request_transport_closed=False,
            _request_shutdown_deadline=None,
            _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
            _thinking_lock=threading.Lock(),
            _admission_lock=threading.Lock(),
            _results={601: r6d},
            _thinking_requests={},
            _request_sender=object(),
            _frontend_postproc_pool=None,
            _serve_engine_wire_mode="off",
            _frontend_id=0,
            _wire_decode_logged_handles=None,
            doing_shutdown=False,
            result_queue=SimpleNamespace(get=lambda: frame6, queue=SimpleNamespace(hmac_key=None)),
            _wait_inflight_submits=lambda: None,
            _send_request=_send6d,
        )
        assert p6d.dispatch_result_task() is True
        assert attempts6d == [601]
        assert getattr(p6d, "_deferred_abort_ids", set()) == {601}
        p6d.pre_shutdown()
        assert attempts6d == [601, 601]

        # Multi-candidate decode error with _request_sender present cancels each
        # candidate once (already-aborted siblings are not re-cancelled).
        p6e = front_decode_cls()
        attempts6e: list[int] = []
        r6e = _WeakResult(601)
        p6e.__dict__.update(
            _is_supervised=False,
            _engine_dead=False,
            _fatal_error=None,
            _request_transport_closed=False,
            _request_shutdown_deadline=None,
            _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
            _thinking_lock=threading.Lock(),
            _admission_lock=threading.Lock(),
            _results={601: r6e, 602: r6e},
            _thinking_requests={
                601: {
                    cid: SimpleNamespace(
                        submitted=True,
                        aborted=False,
                        consume=lambda response: (response, False, None),
                    )
                    for cid in (601, 602)
                }
            },
            _request_sender=object(),
            _frontend_postproc_pool=None,
            _serve_engine_wire_mode="off",
            _frontend_id=0,
            _wire_decode_logged_handles=None,
            doing_shutdown=False,
            result_queue=SimpleNamespace(get=lambda: frame6, queue=SimpleNamespace(hmac_key=None)),
            _wait_inflight_submits=lambda: None,
            _send_request=lambda req, **_kw: attempts6e.append(req.id) or True,
        )
        assert p6e.dispatch_result_task() is True
        assert attempts6e == [601, 602]
        assert not getattr(p6e, "_deferred_abort_ids", set())
        p6e.pre_shutdown()
        assert attempts6e == [601, 602]

        # Non-primary thinking candidate (602 under parent 601) abort_request
        # resolves the parent thinking group and marks candidates aborted so a
        # subsequent engine-death deferred snapshot does not re-queue them.
        p6f = front_decode_cls()
        attempts6f: list[int] = []
        r6f = _WeakResult(601)
        p6f.__dict__.update(
            _is_supervised=False,
            _engine_dead=False,
            _fatal_error=None,
            _request_transport_closed=False,
            _request_shutdown_deadline=None,
            _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
            _thinking_lock=threading.Lock(),
            _admission_lock=threading.Lock(),
            _results={601: r6f, 602: r6f},
            _thinking_requests={
                601: {
                    cid: SimpleNamespace(
                        submitted=True,
                        aborted=False,
                        consume=lambda response: (response, False, None),
                    )
                    for cid in (601, 602)
                }
            },
            _request_sender=object(),
            _frontend_postproc_pool=None,
            _serve_engine_wire_mode="off",
            _frontend_id=0,
            _wire_decode_logged_handles=None,
            doing_shutdown=False,
            _wait_inflight_submits=lambda: None,
            _send_request=lambda req, **_kw: attempts6f.append(req.id) or True,
        )
        p6f.abort_request(602)
        p6f._record_deferred_aborts_locked()
        assert attempts6f == [601, 602]
        assert not getattr(p6f, "_deferred_abort_ids", set())

        # Transient OSError during _abort_all_requests in pre_shutdown must not
        # abort the shutdown loop or skip remaining active and deferred cancels,
        # including when _abort_all_requests is transparently wrapped.
        for wrap_abort in (False, True):
            p6g = front_decode_cls()
            attempts6g: list[int] = []

            def _send6g(req: Any, _attempts: list[int] = attempts6g, **_kw: Any) -> bool:
                _attempts.append(req.id)
                if len(_attempts) == 1:
                    raise OSError("transient transport error")
                return True

            p6g.__dict__.update(
                _is_supervised=False,
                _engine_dead=False,
                _fatal_error=None,
                _request_transport_closed=False,
                _request_shutdown_deadline=None,
                _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
                _thinking_lock=threading.Lock(),
                _admission_lock=threading.Lock(),
                _results={
                    i: SimpleNamespace(
                        request_id=i,
                        _aborted=False,
                        abort=lambda i=i, p=p6g: p.abort_request(i),
                    )
                    for i in (1, 2)
                },
                _thinking_requests={},
                _deferred_abort_ids={3},
                _request_sender=None,
                _frontend_postproc_pool=None,
                _serve_engine_wire_mode="off",
                _frontend_id=0,
                _wire_decode_logged_handles=None,
                doing_shutdown=False,
                _wait_inflight_submits=lambda: None,
                _send_request=_send6g,
            )
            if wrap_abort:
                orig_abort_all = p6g._abort_all_requests
                p6g._abort_all_requests = lambda _orig=orig_abort_all: _orig()
            p6g.pre_shutdown()
            assert attempts6g == [1, 2, 1, 3]
            assert not getattr(p6g, "_deferred_abort_ids", set())
            assert not getattr(p6g, "_defer_abort_transport_errors", False)

        # Transient queue saturation (sent is False) during pre_shutdown's
        # deferred flush retries within the shutdown deadline until accepted.
        p6h = front_decode_cls()
        attempts6h: list[int] = []
        accepted6h: list[int] = []

        def _send6h(req: Any, **_kw: Any) -> bool:
            attempts6h.append(req.id)
            if len(attempts6h) <= 2:
                return False
            accepted6h.append(req.id)
            return True

        p6h.__dict__.update(
            _is_supervised=False,
            _engine_dead=False,
            _fatal_error=None,
            _request_transport_closed=False,
            _request_shutdown_deadline=None,
            _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
            _thinking_lock=threading.Lock(),
            _admission_lock=threading.Lock(),
            _results={},
            _thinking_requests={},
            _deferred_abort_ids={701, 702},
            _request_sender=SimpleNamespace(_closed=False),
            _frontend_postproc_pool=None,
            _serve_engine_wire_mode="off",
            _frontend_id=0,
            _wire_decode_logged_handles=None,
            doing_shutdown=False,
            _wait_inflight_submits=lambda: None,
            _send_request=_send6h,
        )
        p6h.pre_shutdown()
        assert accepted6h == [701, 702]
        assert attempts6h == [701, 702, 701, 702]
        assert not getattr(p6h, "_deferred_abort_ids", set())

        # Transient InterruptedError during pre_shutdown's deferred flush
        # retries the failed request within the shutdown deadline.
        p6i = front_decode_cls()
        attempts6i: list[int] = []
        accepted6i: list[int] = []

        def _send6i(req: Any, **_kw: Any) -> bool:
            attempts6i.append(req.id)
            if len(attempts6i) == 1:
                raise InterruptedError("interrupted before send")
            accepted6i.append(req.id)
            return True

        p6i.__dict__.update(
            _is_supervised=False,
            _engine_dead=False,
            _fatal_error=None,
            _request_transport_closed=False,
            _request_shutdown_deadline=None,
            _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
            _thinking_lock=threading.Lock(),
            _admission_lock=threading.Lock(),
            _results={},
            _thinking_requests={},
            _deferred_abort_ids={701, 702},
            _request_sender=None,
            _frontend_postproc_pool=None,
            _serve_engine_wire_mode="off",
            _frontend_id=0,
            _wire_decode_logged_handles=None,
            doing_shutdown=False,
            _wait_inflight_submits=lambda: None,
            _send_request=_send6i,
        )
        p6i.pre_shutdown()
        assert accepted6i == [702, 701]
        assert attempts6i == [701, 702, 701]
        assert not getattr(p6i, "_deferred_abort_ids", set())

        # Real _RequestSender background thread retries transient InterruptedError
        # on cancel frames within the shutdown deadline without closing or dropping
        # subsequent queued cancels.
        import collections
        import errno
        import math
        from typing import Callable, List, Optional, Tuple, Union

        class _RawFrame6j:
            def __init__(self, data: bytes) -> None:
                self.data = data

        sender_ns6j: dict[str, Any] = {
            "Callable": Callable,
            "IpcQueue": object,
            "List": List,
            "Optional": Optional,
            "Queue": queue.Queue,
            "Tuple": Tuple,
            "Union": Union,
            "collections": collections,
            "errno": errno,
            "math": math,
            "pickle": __import__("pickle"),
            "sys": sys,
            "threading": threading,
            "time": __import__("time"),
            "zmq": SimpleNamespace(ZMQError=OSError),
            "RequestSendCancelled": ns["RequestSendCancelled"],
            "RawServeEngineFrame": _RawFrame6j,
            "_RequestSendTimeoutError": TimeoutError,
            "_send_shutdown_sentinel": lambda *a, **k: True,
            "logger": SimpleNamespace(
                debug=lambda *a, **k: None,
                warning=lambda *a, **k: None,
                error=lambda *a, **k: None,
            ),
        }
        _extract_function(proxy_src, "_join_thread_bounded", sender_ns6j)
        sender_tree6j = ast.parse(proxy_src.read_text())
        sender_node6j = next(
            node
            for node in sender_tree6j.body
            if isinstance(node, ast.ClassDef) and node.name == "_RequestSender"
        )
        exec(
            compile(ast.Module(body=[sender_node6j], type_ignores=[]), str(proxy_src), "exec"),
            sender_ns6j,
        )
        sender_cls6j = sender_ns6j["_RequestSender"]
        attempts6j: list[bytes] = []
        delivered6j: list[bytes] = []
        all_delivered6j = threading.Event()

        class _Transport6j:
            def send_raw_interruptible(self, data: bytes, _stop: Any) -> None:
                attempts6j.append(data)
                if len(attempts6j) == 1:
                    raise InterruptedError(errno.EINTR, "interrupted before send")
                delivered6j.append(data)
                if len(delivered6j) == 2:
                    all_delivered6j.set()

        p6j = front_decode_cls()
        err_q6j: queue.Queue = queue.Queue()
        sender6j = sender_cls6j(
            _Transport6j(),
            err_q6j,
            "strict",
            batch_requests=False,
            should_stop=p6j._request_send_stopped,
        )
        p6j.__dict__.update(
            _is_supervised=False,
            _engine_dead=False,
            _fatal_error=None,
            _request_transport_closed=False,
            _request_shutdown_deadline=None,
            _REQUEST_SHUTDOWN_TIMEOUT_S=1.0,
            _thinking_lock=threading.Lock(),
            _admission_lock=threading.Lock(),
            _results={},
            _thinking_requests={},
            _deferred_abort_ids={701, 702},
            _request_sender=sender6j,
            _frontend_postproc_pool=None,
            _serve_engine_wire_mode="off",
            _frontend_id=0,
            _wire_decode_logged_handles=None,
            doing_shutdown=False,
            _wait_inflight_submits=lambda: None,
            _send_request=lambda req, **_kw: sender6j.send(
                _RawFrame6j(f"cancel:{req.id}".encode()),
                dedup_key=("cancel", req.id),
            ),
        )
        try:
            p6j.pre_shutdown()
            assert all_delivered6j.wait(timeout=2.0)
            assert delivered6j == [b"cancel:701", b"cancel:702"]
            assert attempts6j == [b"cancel:701", b"cancel:701", b"cancel:702"]
            assert err_q6j.empty()
            assert sender6j._closed is False
        finally:
            sender6j.close(send_sentinel=False, timeout=1.0)

        # Bounded send_timeout_ms=1 preserves exact 1 ms budget on first send
        # (never floors to 0), and EINTR retry uses ceil while time remains.
        seen_timeouts6k: list[int] = []

        class _BoundedTransport6k:
            def __init__(self, fail_once: bool) -> None:
                self._fail_once = fail_once

            def send_raw_noblock(self, _data: bytes, *, timeout_ms: int) -> bool:
                seen_timeouts6k.append(timeout_ms)
                if self._fail_once and len(seen_timeouts6k) == 1:
                    raise InterruptedError(errno.EINTR, "interrupted")
                return True

        sender6k = sender_cls6j(
            _BoundedTransport6k(fail_once=False),
            queue.Queue(),
            "strict",
            batch_requests=False,
            send_timeout_ms=1,
        )
        try:
            sender6k._send_raw_bytes(b"frame")
            assert seen_timeouts6k == [1]
        finally:
            sender6k.close(send_sentinel=False, timeout=1.0)

        seen_timeouts6k.clear()
        sender6k_retry = sender_cls6j(
            _BoundedTransport6k(fail_once=True),
            queue.Queue(),
            "strict",
            batch_requests=False,
            send_timeout_ms=500,
        )
        try:
            sender6k_retry._send_raw_bytes(b"frame")
            assert seen_timeouts6k[0] == 500
            assert len(seen_timeouts6k) == 2
            assert 1 <= seen_timeouts6k[1] <= 500
        finally:
            sender6k_retry.close(send_sentinel=False, timeout=1.0)
    finally:
        if prev_mod is None:
            sys.modules.pop("_fake_decode_pkg.zmq_wire", None)
        else:
            sys.modules["_fake_decode_pkg.zmq_wire"] = prev_mod


def test_postproc_final_abort_pending_does_not_expose_abort_sent_false_to_deliver_many():
    import queue
    from typing import Any, Optional
    from weakref import WeakKeyDictionary

    postproc_src = _ROOT / "tensorrt_llm/llmapi/engine_client/frontend_postproc.py"

    class _EngineDeadError(RuntimeError):
        pass

    class _AsyncQueue:
        class EventLoopShutdownError(RuntimeError):
            pass

    class _FakeOutput:
        def __init__(
            self,
            *,
            is_final: bool,
            should_abort: bool,
            abort_sent: bool = False,
            stop_string_matched: bool = False,
        ) -> None:
            self.res = "done"
            self.metrics = None
            self.is_final = is_final
            self.should_abort = should_abort
            self.abort_sent = abort_sent
            self.stop_string_matched = stop_string_matched

        def _replace(self, **kw: Any) -> "_FakeOutput":
            return _FakeOutput(
                is_final=kw.get("is_final", self.is_final),
                should_abort=kw.get("should_abort", self.should_abort),
                abort_sent=kw.get("abort_sent", self.abort_sent),
                stop_string_matched=kw.get("stop_string_matched", self.stop_string_matched),
            )

    class _FakeResult:
        def __init__(self, request_id: int) -> None:
            self.request_id = request_id
            self.queue: queue.Queue = queue.Queue()
            self._postproc_terminal_published: Optional[threading.Event] = None
            self._aborted = False
            self.sampling_params = None
            self.postproc_params = None
            self.disaggregated_params = None
            self._streaming = False
            self._generation_request = None
            self._multimodal_hashes = None

        def abort(self) -> None:
            self._aborted = True

    postproc_ns: dict[str, Any] = {
        "asyncio": SimpleNamespace(CancelledError=Exception),
        "Event": threading.Event,
        "Lock": threading.Lock,
        "WeakKeyDictionary": WeakKeyDictionary,
        "AsyncQueue": _AsyncQueue,
        "CompletionOutput": type("CompletionOutput", (), {}),
        "EngineDeadError": _EngineDeadError,
        "ErrorResponse": _FakeErrorResponse,
        "GenerationResult": _FakeResult,
        "PostprocWorker": SimpleNamespace(
            Input=lambda **kw: SimpleNamespace(**kw),
            Output=_FakeOutput,
            SequenceOutputs=type("SequenceOutputs", (), {}),
        ),
        "Response": object,
        "Retire": Any,
        "_Shard": Any,
        "StrictProtoWireError": type("StrictProtoWireError", (Exception,), {}),
        "zmq": SimpleNamespace(ZMQError=OSError),
        "_clear_completion_state": lambda *_a: None,
        "_snapshot_formatter_output": lambda v: v,
        "release_undelivered_response": lambda _r: None,
        "logger": SimpleNamespace(debug=lambda *a, **k: None, error=lambda *a, **k: None),
    }
    pool_cls = _extract_class(
        postproc_src,
        "FrontendPostprocPool",
        {
            "_put_output",
            "_put_terminal_once",
            "_claim_final_locked",
            "_publish_terminal",
            "deliver_many",
            "_process",
        },
        postproc_ns,
    )

    pool = pool_cls.__new__(pool_cls)
    pool._lock = threading.Lock()
    pool._closed = False
    pool._finished = WeakKeyDictionary()
    pool._pending = {}
    pool._publishing_terminal = WeakKeyDictionary()
    pool._terminal_delivery_events = WeakKeyDictionary()

    res = _FakeResult(77)
    pool._pending[res] = lambda _cid, _r: None

    abort_entered = threading.Event()
    release_abort = threading.Event()

    def _paused_abort(r: Any) -> None:
        abort_entered.set()
        assert release_abort.wait(timeout=2.0)
        r.abort()

    pool._abort_result_best_effort = _paused_abort
    process_calls: list[int] = []

    def _process_ok(_inp: Any, cid: int, request: Any = None) -> _FakeOutput:
        process_calls.append(cid)
        return _FakeOutput(is_final=True, should_abort=True, abort_sent=False)

    shard = SimpleNamespace(
        completion_state={},
        processor=SimpleNamespace(
            process=_process_ok,
            end_record=lambda *_a: None,
        ),
    )
    rsp = SimpleNamespace(has_error=lambda: False)

    t_proc = threading.Thread(target=lambda: pool._process(shard, rsp, res), daemon=True)
    t_proc.start()
    assert abort_entered.wait(timeout=2.0)

    death_err = _EngineDeadError(RuntimeError("worker dead"))
    pool.deliver_many([res], death_err, lambda _cid, _r: None)
    release_abort.set()
    t_proc.join(timeout=2.0)
    assert not t_proc.is_alive()
    assert process_calls == [77]

    items = []
    while not res.queue.empty():
        items.append(res.queue.get_nowait())
    assert items == [death_err]

    # When abort raises RuntimeError (e.g. request queue saturated), _process must
    # still retire mappings, deliver output, and set _postproc_terminal_published.
    pool_cls_full = _extract_class(
        postproc_src,
        "FrontendPostprocPool",
        {
            "_put_output",
            "_abort_result_best_effort",
            "_put_terminal_once",
            "_claim_final_locked",
            "_publish_terminal",
            "_process",
        },
        postproc_ns,
    )
    pool2 = pool_cls_full.__new__(pool_cls_full)
    pool2._lock = threading.Lock()
    pool2._closed = False
    pool2._finished = WeakKeyDictionary()
    pool2._pending = {}
    pool2._publishing_terminal = WeakKeyDictionary()
    pool2._terminal_delivery_events = WeakKeyDictionary()

    res2 = _FakeResult(88)
    res2._postproc_terminal_published = threading.Event()
    retired2: list[int] = []
    pool2._pending[res2] = lambda cid, _r: retired2.append(cid)

    def _saturated_abort() -> None:
        raise RuntimeError("request queue is saturated")

    res2.abort = _saturated_abort  # type: ignore[method-assign]
    pool2._process(shard, rsp, res2)
    assert retired2 == [88]
    assert process_calls == [77, 88]
    assert res2._postproc_terminal_published.is_set()
    assert res2.queue.qsize() == 1
    assert isinstance(res2.queue.get_nowait(), _FakeOutput)


def test_llm_shutdown_resources_retains_incomplete_executors_and_clears_when_complete() -> None:
    """BaseLLM._shutdown_resources retains executors with shutdown_complete=False until retry finishes."""
    from unittest.mock import MagicMock

    llm_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/llm.py",
        "BaseLLM",
        {"_shutdown_resources"},
        {},
    )

    class _DeferredRpcClient:
        def __init__(self) -> None:
            self._closed = False
            self.allow_close = False
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            if self.allow_close:
                self._closed = True

    # 1. RayExecutor with deferred rpc_client.close()
    ray_rpc = _DeferredRpcClient()
    ray_exec = _ray_executor(_FakeRay(), per_layer_dynamic=False)
    ray_exec.workers = None
    ray_exec.rpc_client = ray_rpc
    llm_ray = llm_cls()
    llm_ray._executor = ray_exec
    llm_ray._shutdown_resources()
    assert ray_exec.shutdown_complete is False
    assert ray_exec.doing_shutdown is True
    assert llm_ray._executor is ray_exec
    assert ray_rpc.close_calls == 1
    ray_rpc.allow_close = True
    llm_ray._shutdown_resources()
    assert ray_exec.shutdown_complete is True
    assert llm_ray._executor is None
    assert ray_rpc.close_calls == 2
    llm_ray._shutdown_resources()
    assert ray_rpc.close_calls == 2

    # 2. GenerationExecutorRpcProxy with deferred rpc_client.close()
    rpc_client = _DeferredRpcClient()
    rpc_exec = _rpc_proxy(per_layer_dynamic=False)
    rpc_exec.mpi_session = None
    rpc_exec.shutdown_remote = lambda: None
    rpc_exec.rpc_client = rpc_client
    llm_rpc = llm_cls()
    llm_rpc._executor = rpc_exec
    llm_rpc._shutdown_resources()
    assert rpc_exec.shutdown_complete is False
    assert rpc_exec.doing_shutdown is True
    assert llm_rpc._executor is rpc_exec
    assert rpc_client.close_calls == 1
    rpc_client.allow_close = True
    llm_rpc._shutdown_resources()
    assert rpc_exec.shutdown_complete is True
    assert llm_rpc._executor is None
    assert rpc_client.close_calls == 2
    llm_rpc._shutdown_resources()
    assert rpc_client.close_calls == 2

    # 3. MagicMock executor (no explicit shutdown_complete=False) is cleared on first shutdown
    mock_exec = MagicMock()
    llm_mock = llm_cls()
    llm_mock._executor = mock_exec
    llm_mock._shutdown_resources()
    mock_exec.shutdown.assert_called_once_with()
    assert llm_mock._executor is None

    # 4. Encoder executor is also retained while shutdown_complete is False
    class _TwoStepEncoder:
        def __init__(self) -> None:
            self.calls = 0
            self.shutdown_complete = False

        def shutdown(self) -> None:
            self.calls += 1
            if self.calls >= 2:
                self.shutdown_complete = True

    enc = _TwoStepEncoder()
    llm_enc = llm_cls()
    llm_enc._encoder_executor = enc
    llm_enc._shutdown_resources()
    assert llm_enc._encoder_executor is enc
    llm_enc._shutdown_resources()
    assert llm_enc._encoder_executor is None
    llm_enc._shutdown_resources()
    assert enc.calls == 2


def test_llm_shutdown_resources_defers_owned_mpi_session_until_executors_complete() -> None:
    """BaseLLM._shutdown_resources defers LLM-owned mpi_session teardown while an executor is incomplete."""
    from unittest.mock import MagicMock

    llm_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/llm.py",
        "BaseLLM",
        {"_shutdown_resources", "check_health"},
        {"set_api_status": lambda _status: (lambda fn: fn)},
    )

    # 1. Concurrent / re-entrant shutdown while RPC remote shutdown is in flight
    entered_remote = threading.Event()
    release_remote = threading.Event()
    rpc_exec = _rpc_proxy(per_layer_dynamic=False)
    mpi_session = MagicMock()
    rpc_exec.mpi_session = mpi_session
    rpc_exec._owns_mpi_session = False
    rpc_exec.rpc_client = SimpleNamespace(close=lambda: None, _closed=True)

    def _blocking_remote_shutdown() -> None:
        entered_remote.set()
        assert release_remote.wait(timeout=5.0)

    rpc_exec.shutdown_remote = _blocking_remote_shutdown
    llm = llm_cls()
    llm._executor = rpc_exec
    llm._encode_only = False
    llm.mpi_session = mpi_session
    llm._owns_mpi_session = True

    errors: list[BaseException] = []

    def _thread_a() -> None:
        try:
            llm._shutdown_resources()
        except BaseException as exc:  # pragma: no cover - diagnostic
            errors.append(exc)

    thread_a = threading.Thread(target=_thread_a)
    thread_a.start()
    assert entered_remote.wait(timeout=5.0)

    # Thread B re-enters while Thread A is in flight: must NOT tear down mpi_session
    llm._shutdown_resources()
    assert rpc_exec._shutdown_inflight == 1
    assert rpc_exec.shutdown_complete is False
    assert llm._executor is rpc_exec
    assert llm.mpi_session is mpi_session
    assert mpi_session.shutdown.call_count == 0

    release_remote.set()
    thread_a.join(timeout=5.0)
    assert not thread_a.is_alive()
    assert errors == []
    assert rpc_exec.shutdown_complete is True
    assert llm._executor is None
    assert llm.mpi_session is None
    assert mpi_session.shutdown.call_count == 1

    # Subsequent call is a clean no-op
    llm._shutdown_resources()
    assert mpi_session.shutdown.call_count == 1

    # 2. Sequential deferred teardown also retains LLM-owned mpi_session until retry completes
    class _DeferredRpcClient:
        def __init__(self) -> None:
            self._closed = False
            self.allow_close = False

        def close(self) -> None:
            if self.allow_close:
                self._closed = True

    seq_rpc_client = _DeferredRpcClient()
    seq_exec = _rpc_proxy(per_layer_dynamic=False)
    seq_mpi = MagicMock()
    seq_exec.mpi_session = seq_mpi
    seq_exec._owns_mpi_session = False
    seq_exec.shutdown_remote = lambda: None
    seq_exec.rpc_client = seq_rpc_client

    llm_seq = llm_cls()
    llm_seq._executor = seq_exec
    llm_seq._encode_only = False
    llm_seq.mpi_session = seq_mpi
    llm_seq._owns_mpi_session = True

    llm_seq._shutdown_resources()
    assert seq_exec.shutdown_complete is False
    assert llm_seq._executor is seq_exec
    assert llm_seq.mpi_session is seq_mpi
    assert seq_mpi.shutdown.call_count == 0

    seq_rpc_client.allow_close = True
    llm_seq._shutdown_resources()
    assert seq_exec.shutdown_complete is True
    assert llm_seq._executor is None
    assert llm_seq.mpi_session is None
    assert seq_mpi.shutdown.call_count == 1

    # 3. encode_only check_health() reports unhealthy while retained encoder is shutting down
    llm_enc = llm_cls()
    llm_enc._encode_only = True
    llm_enc._encoder_executor = MagicMock()
    assert llm_enc.check_health() is True
    llm_enc._encoder_executor = SimpleNamespace(doing_shutdown=True)
    assert llm_enc.check_health() is False
    llm_enc._encoder_executor = None
    assert llm_enc.check_health() is False


def test_ray_shutdown_retains_executor_and_retries_pending_main_loop_join() -> None:
    """When RayExecutor's response thread outlives the 2s join, retry joins it without repeating Ray cleanup."""
    import atexit

    llm_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/llm.py",
        "BaseLLM",
        {"_shutdown_resources"},
        {},
    )
    ray = _FakeRay()
    ray.is_initialized = lambda: True
    ray.util.remove_placement_group = Mock()
    ray.shutdown = Mock()

    class _SlowMainLoopThread:
        def __init__(self, alive_after_joins: list[bool]) -> None:
            self._alive_after_joins = list(alive_after_joins)
            self.join_timeouts: list[float | None] = []
            self._alive = True

        def join(self, timeout: float | None = None) -> None:
            self.join_timeouts.append(timeout)
            self._alive = self._alive_after_joins.pop(0)

        def is_alive(self) -> bool:
            return self._alive

    worker = _RayWorker([_Ref([None])])
    executor = _ray_executor(ray, per_layer_dynamic=False)
    executor.workers = [worker]
    executor.placement_group = object()
    executor.has_start_local_cluser = True
    executor._wait_for_cluster_resource_release = Mock()
    executor.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    cancel_calls: list[object] = []
    executor.main_loop = SimpleNamespace(
        call_soon_threadsafe=lambda fn: (cancel_calls.append(fn), fn())
    )
    executor.main_loop_task_obj = SimpleNamespace(cancel=Mock())
    thread = _SlowMainLoopThread([True, True, False])
    executor.main_loop_thread = thread
    atexit.register(executor.shutdown)
    ref = weakref.ref(executor)

    llm = llm_cls()
    llm._executor = executor

    # Initial shutdown: Ray/worker/RPC teardown complete, but response thread outlives the 2s join.
    llm._shutdown_resources()
    assert executor.shutdown_complete is False
    assert llm._executor is executor
    assert worker.shutdown.calls == 1
    assert ray.killed == [worker]
    ray.util.remove_placement_group.assert_called_once()
    executor._wait_for_cluster_resource_release.assert_called_once_with(timeout=30.0)
    ray.shutdown.assert_called_once()
    executor.rpc_client.close.assert_called_once()
    assert thread.join_timeouts == [2.0]

    # Second shutdown: response thread still alive -> stays retained, completed Ray/RPC cleanup not repeated.
    llm._shutdown_resources()
    assert executor.shutdown_complete is False
    assert llm._executor is executor
    assert thread.join_timeouts == [2.0, 2.0]
    assert worker.shutdown.calls == 1
    ray.util.remove_placement_group.assert_called_once()
    ray.shutdown.assert_called_once()
    executor.rpc_client.close.assert_called_once()

    # Third shutdown: response thread exits during bounded join -> complete, atexit unregistered, executor dropped.
    llm._shutdown_resources()
    assert executor.shutdown_complete is True
    assert llm._executor is None
    assert thread.join_timeouts == [2.0, 2.0, 2.0]
    assert worker.shutdown.calls == 1
    ray.util.remove_placement_group.assert_called_once()
    ray.shutdown.assert_called_once()
    executor.rpc_client.close.assert_called_once()

    # Subsequent shutdown is a no-op and atexit no longer pins the executor.
    executor.shutdown()
    assert thread.join_timeouts == [2.0, 2.0, 2.0]
    del executor
    gc.collect()
    assert ref() is None


def test_ray_shutdown_from_main_loop_thread_defers_join_for_retry() -> None:
    """Calling RayExecutor.shutdown() from main_loop_thread marks the join pending until another thread retries."""
    ray = _FakeRay()
    executor = _ray_executor(ray, per_layer_dynamic=False)
    executor.workers = None
    executor.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    entered = threading.Event()
    release = threading.Event()

    def _run() -> None:
        executor.shutdown()
        entered.set()
        assert release.wait(timeout=5.0)

    thread = threading.Thread(target=_run, daemon=True)
    executor.main_loop_thread = thread
    thread.start()
    assert entered.wait(timeout=5.0)
    assert executor.shutdown_complete is False

    release.set()
    executor.shutdown()
    assert executor.shutdown_complete is True
    assert not thread.is_alive()
    executor.rpc_client.close.assert_called_once()


def test_rpc_proxy_shutdown_retains_executor_and_retries_pending_main_loop_join() -> None:
    """RpcProxy tracks pending response-thread join and retries without repeating remote/MPI teardown."""
    llm_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/llm.py",
        "BaseLLM",
        {"_shutdown_resources"},
        {},
    )
    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy.mpi_session = None
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)

    class _SlowMainLoopThread:
        def __init__(self) -> None:
            self.join_timeouts: list[float | None] = []
            self._alive = True

        def join(self, timeout: float | None = None) -> None:
            self.join_timeouts.append(timeout)
            if len(self.join_timeouts) >= 2:
                self._alive = False

        def is_alive(self) -> bool:
            return self._alive

    thread = _SlowMainLoopThread()
    proxy.main_loop_thread = thread
    llm = llm_cls()
    llm._executor = proxy

    llm._shutdown_resources()
    assert proxy.shutdown_complete is False
    assert llm._executor is proxy
    proxy.shutdown_remote.assert_called_once()
    proxy.rpc_client.close.assert_called_once()
    assert thread.join_timeouts == [2.0]

    llm._shutdown_resources()
    assert proxy.shutdown_complete is True
    assert llm._executor is None
    proxy.shutdown_remote.assert_called_once()
    proxy.rpc_client.close.assert_called_once()
    assert thread.join_timeouts == [2.0, 2.0]


@pytest.mark.parametrize("kind", ["ray", "rpc_rank_local", "rpc_collective"])
def test_main_loop_stop_interrupts_preserve_retry_and_complete_other_teardown(kind: str) -> None:
    """BaseException during main-loop cancel or initial join preserves retry and still cleans up resources."""
    # 1. KeyboardInterrupt during initial thread.join() still tears down workers/MPI/RPC and preserves join retry.
    if kind == "ray":
        ray = _FakeRay()
        worker = _RayWorker([_Ref([None])])
        executor = _ray_executor(ray, per_layer_dynamic=False)
        executor.workers = [worker]
    else:
        executor = _rpc_proxy(per_layer_dynamic=(kind == "rpc_collective"))
        executor.mpi_session = SimpleNamespace(shutdown=Mock())
        executor.shutdown_remote = Mock()
    executor.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    executor.main_loop = SimpleNamespace(call_soon_threadsafe=Mock())
    executor.main_loop_task_obj = SimpleNamespace(cancel=Mock())
    executor.main_loop_thread = SimpleNamespace(
        join=Mock(side_effect=KeyboardInterrupt()),
        is_alive=Mock(return_value=True),
    )

    with pytest.raises(KeyboardInterrupt):
        executor.shutdown()

    assert executor.shutdown_complete is False
    executor.rpc_client.close.assert_called_once()
    if kind == "ray":
        assert executor.workers is None
    else:
        assert executor.mpi_session is None

    # 2. KeyboardInterrupt during cancel on retry keeps _main_loop_join_pending set so a later retry still joins.
    executor.main_loop.call_soon_threadsafe.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        executor.shutdown()

    assert executor.shutdown_complete is False

    # 3. Subsequent clean retry finishes the join without repeating RPC/worker/MPI cleanup.
    executor.main_loop.call_soon_threadsafe.side_effect = None
    executor.main_loop_thread.join.side_effect = None
    executor.main_loop_thread.is_alive.return_value = False
    executor.shutdown()
    assert executor.shutdown_complete is True
    executor.rpc_client.close.assert_called_once()


def test_real_main_loop_thread_signal_interrupt_does_not_report_shutdown_complete_early() -> None:
    """Signal-interrupted main-loop wait keeps shutdown_complete=False while the real thread runs."""
    import asyncio
    import signal

    started = threading.Event()
    release = threading.Event()

    async def _stubborn_task() -> None:
        started.set()
        try:
            while not release.is_set():
                await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            release.wait(timeout=5.0)

    ray = _FakeRay()
    executor = _ray_executor(ray, per_layer_dynamic=False)
    executor.workers = None
    executor.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    executor.setup_mainloop(tasks=[_stubborn_task], thread_name="test_stubborn_main_loop")
    assert started.wait(timeout=5.0)

    def _raise_interrupt(_signum, _frame) -> None:
        raise KeyboardInterrupt()

    prev_handler = signal.signal(signal.SIGALRM, _raise_interrupt)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.05)
        with pytest.raises(KeyboardInterrupt):
            executor.shutdown()
        assert executor.shutdown_complete is False
        assert executor.main_loop_thread.is_alive()

        # Short retry while the thread is still blocked must still observe pending completion.
        executor._stop_main_loop(timeout=0.02)
        assert executor.shutdown_complete is False
        assert not executor._main_loop_done_event.is_set()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)
        release.set()

    executor.shutdown()
    assert executor.shutdown_complete is True
    assert executor._main_loop_done_event.is_set()
    assert not executor.main_loop_thread.is_alive()
    executor.rpc_client.close.assert_called_once()


def test_rpc_rank_local_propagates_keyboard_interrupt_over_remote_exception() -> None:
    """Control-flow BaseException from _stop_main_loop is not masked by an earlier remote Exception."""
    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy.mpi_session = None
    proxy.shutdown_remote = Mock(side_effect=RuntimeError("remote shutdown failed"))
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy.main_loop = SimpleNamespace(call_soon_threadsafe=Mock())
    proxy.main_loop_task_obj = SimpleNamespace(cancel=Mock())
    proxy.main_loop_thread = SimpleNamespace(
        join=Mock(side_effect=KeyboardInterrupt()),
        is_alive=Mock(return_value=True),
    )

    with pytest.raises(KeyboardInterrupt):
        proxy.shutdown()
    assert proxy.shutdown_complete is False


def test_ray_collective_shutdown_propagates_keyboard_interrupt_over_worker_exception() -> None:
    """Ray collective shutdown keeps KeyboardInterrupt priority while preserving retry state."""
    ray = _FakeRay()
    executor = _ray_executor(ray, per_layer_dynamic=True)
    executor.workers = [_RayWorker([_Ref([RuntimeError("worker failed")]), _Ref([None])])]
    executor.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    executor.main_loop = SimpleNamespace(call_soon_threadsafe=Mock())
    executor.main_loop_task_obj = SimpleNamespace(cancel=Mock())
    executor.main_loop_thread = SimpleNamespace(
        join=Mock(side_effect=KeyboardInterrupt("join interrupted")),
        is_alive=Mock(return_value=True),
    )

    with pytest.raises(KeyboardInterrupt):
        executor.shutdown()
    assert executor._main_loop_join_pending is True
    assert not executor._shutdown_event.is_set()
    assert executor.workers is not None
    assert executor.shutdown_complete is False

    executor.main_loop_thread.join.side_effect = None
    executor.main_loop_thread.is_alive.return_value = False
    executor.shutdown()
    assert executor.shutdown_complete is True
    executor.rpc_client.close.assert_called_once()


def test_rpc_mpi_retry_propagates_keyboard_interrupt_over_timeout_error() -> None:
    """MPI retry abandon KeyboardInterrupt is not masked by an earlier worker wait TimeoutError."""
    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy._shutdown_event.set()
    proxy._worker_futures_wait_pending = True
    proxy._wait_for_worker_futures = Mock(return_value=([object()], TimeoutError("wait timed out")))
    proxy._is_mpi_worker_world_dead = lambda: True
    proxy._abandon_mpi_session = Mock(side_effect=KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        proxy.shutdown()
    assert proxy._mpi_session_abandon_pending is True
    assert proxy.shutdown_complete is False


@pytest.mark.parametrize("stage", ["before", "after"])
def test_rpc_mpi_remote_retry_propagates_keyboard_interrupt_from_worker_future(stage: str) -> None:
    """Zero-timeout worker polls around remote shutdown retry preserve control-flow BaseExceptions."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy.mpi_session = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy._owns_mpi_session = False
    proxy._is_mpi_worker_world_dead = lambda: False
    fut: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [fut]
    proxy.shutdown_remote = Mock(side_effect=RuntimeError("remote shutdown failed"))

    with pytest.raises(RuntimeError, match="remote shutdown failed"):
        proxy.shutdown()
    assert proxy._remote_shutdown_pending is True

    if stage == "before":
        fut.set_exception(KeyboardInterrupt())
    else:

        def _fail_and_interrupt() -> None:
            fut.set_exception(KeyboardInterrupt())
            raise RuntimeError("remote retry failed")

        proxy.shutdown_remote = _fail_and_interrupt

    with pytest.raises(KeyboardInterrupt):
        proxy.shutdown()
    assert proxy.shutdown_complete is True
    proxy.rpc_client.close.assert_called_once()


@pytest.mark.parametrize("site", ["remote_retry", "worker_retry"])
def test_rpc_mpi_multi_future_keyboard_interrupt_retires_done_future_for_convergence(
    site: str,
) -> None:
    """A KeyboardInterrupt on one worker future does not permanently wedge subsequent retries."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy.mpi_session = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02
    proxy._is_mpi_worker_world_dead = lambda: False
    fut_a: concurrent.futures.Future = concurrent.futures.Future()
    fut_b: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [fut_a, fut_b]

    if site == "remote_retry":
        proxy.shutdown_remote = Mock(side_effect=[RuntimeError("remote failed"), None])
        with pytest.raises(RuntimeError, match="remote failed"):
            proxy.shutdown()
        assert proxy._remote_shutdown_pending is True
    else:
        proxy.shutdown_remote = Mock(return_value=None)
        with pytest.raises(TimeoutError):
            proxy.shutdown()
        assert proxy._worker_futures_wait_pending is True

    fut_a.set_exception(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        proxy.shutdown()
    assert proxy.shutdown_complete is False
    assert proxy.worker_futures == [fut_b]

    fut_b.set_result(None)
    proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy.worker_futures == []
    assert proxy.mpi_session is None
    proxy.rpc_client.close.assert_called_once()


def test_setup_mainloop_thread_start_failure_does_not_wedge_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed Thread.start() in setup_mainloop cleans up thread/done_event so shutdown completes."""
    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy.mpi_session = SimpleNamespace()
    proxy.worker_futures = []
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy._register_shared_pool_exit_hook()
    holder = proxy._shared_pool_exit_holder

    monkeypatch.setattr(
        threading.Thread,
        "start",
        Mock(side_effect=RuntimeError("can't start new thread")),
    )
    with pytest.raises(RuntimeError, match="can't start new thread"):
        proxy.setup_mainloop(tasks=[])
    assert proxy.main_loop_thread is None
    assert proxy._main_loop_done_event is None

    proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy._main_loop_join_pending is False
    assert holder[0] is None
    assert proxy._shared_pool_exit_holder is None


def test_setup_mainloop_start_keyboard_interrupt_retains_running_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KeyboardInterrupt during Thread.start() keeps tracking the live main-loop thread."""
    started = threading.Event()
    release = threading.Event()

    async def _blocking_task() -> None:
        started.set()
        release.wait(timeout=5.0)

    ray = _FakeRay()
    executor = _ray_executor(ray, per_layer_dynamic=False)
    executor.workers = None
    executor.rpc_client = SimpleNamespace(close=Mock(), _closed=True)

    orig_start = threading.Thread.start

    def _start_then_interrupt(self_thread: threading.Thread) -> None:
        orig_start(self_thread)
        assert started.wait(timeout=5.0)
        raise KeyboardInterrupt("interrupted during start wait")

    monkeypatch.setattr(threading.Thread, "start", _start_then_interrupt)
    try:
        with pytest.raises(KeyboardInterrupt, match="interrupted during start wait"):
            executor.setup_mainloop(tasks=[_blocking_task], thread_name="test_start_interrupt")
        assert executor.main_loop_thread is not None
        assert executor._main_loop_done_event is not None
        assert executor.main_loop_thread.is_alive()

        orig_stop = executor._stop_main_loop
        executor._stop_main_loop = lambda timeout=0.05: orig_stop(timeout=timeout)
        executor.shutdown()
        assert executor.shutdown_complete is False
        assert executor._main_loop_join_pending is True
    finally:
        release.set()

    executor._stop_main_loop = orig_stop
    executor.shutdown()
    assert executor.shutdown_complete is True
    assert executor._main_loop_join_pending is False
    assert not executor.main_loop_thread.is_alive()


@pytest.mark.parametrize("interrupt_point", ["entry", "before_os_spawn"])
def test_setup_mainloop_pre_start_keyboard_interrupt_clears_unstarted_thread(
    interrupt_point: str,
) -> None:
    """KeyboardInterrupt before Thread.start() spawns an OS thread does not wedge shutdown."""
    import inspect

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy.mpi_session = SimpleNamespace()
    proxy.worker_futures = []
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy._register_shared_pool_exit_hook()
    holder = proxy._shared_pool_exit_holder

    spawn_lineno: int | None = None
    if interrupt_point == "before_os_spawn":
        src_lines, start_lineno = inspect.getsourcelines(threading.Thread.start)
        spawn_idx = next(
            (
                idx
                for idx, line in enumerate(src_lines)
                if "_start_new_thread(" in line or "_start_joinable_thread(" in line
            ),
            None,
        )
        assert spawn_idx is not None
        spawn_lineno = start_lineno + spawn_idx

    prev_trace = sys.gettrace()
    interrupted_threads: list[threading.Thread] = []

    def _trace(frame, event, _arg):
        if frame.f_code is threading.Thread.start.__code__:
            if interrupt_point == "entry" and event == "call":
                raise KeyboardInterrupt("interrupted before OS thread spawn")
            if (
                interrupt_point == "before_os_spawn"
                and event == "line"
                and frame.f_lineno == spawn_lineno
            ):
                thread_obj = frame.f_locals.get("self")
                if isinstance(thread_obj, threading.Thread):
                    interrupted_threads.append(thread_obj)
                raise KeyboardInterrupt("interrupted before OS thread spawn")
        return _trace

    sys.settrace(_trace)
    try:
        try:
            with pytest.raises(KeyboardInterrupt, match="interrupted before OS thread spawn"):
                proxy.setup_mainloop(tasks=[])
        finally:
            sys.settrace(prev_trace)

        assert proxy.main_loop_thread is None
        assert getattr(proxy, "_main_loop_done_event", None) is None

        proxy.shutdown()
        assert proxy.shutdown_complete is True
        assert proxy._main_loop_join_pending is False
        assert holder[0] is None
        assert proxy._shared_pool_exit_holder is None
    finally:
        # CPython's Thread.start() only cleans threading._limbo on `except Exception`,
        # so injecting KeyboardInterrupt before _start_new_thread leaves a synthetic limbo entry.
        limbo = getattr(threading, "_limbo", None)
        limbo_lock = getattr(threading, "_active_limbo_lock", None)
        if limbo is not None and interrupted_threads:
            if limbo_lock is not None:
                with limbo_lock:
                    for thread_obj in interrupted_threads:
                        limbo.pop(thread_obj, None)
            else:
                for thread_obj in interrupted_threads:
                    limbo.pop(thread_obj, None)


@pytest.mark.parametrize("kind", ["ray", "rpc_rank_local", "rpc_collective"])
@pytest.mark.parametrize("interrupt_on_retry", [False, True])
def test_stop_main_loop_entry_interrupt_preserves_pending_join(
    kind: str,
    interrupt_on_retry: bool,
) -> None:
    """KeyboardInterrupt at _stop_main_loop() entry retains pending join on initial & retry shutdown."""
    if kind == "ray":
        executor = _ray_executor(_FakeRay(), per_layer_dynamic=False)
        executor.workers = None
    else:
        executor = _rpc_proxy(per_layer_dynamic=kind == "rpc_collective")
        executor.mpi_session = None
        executor.shutdown_remote = Mock()
    executor.rpc_client = SimpleNamespace(close=Mock(), _closed=True)

    started = threading.Event()
    release = threading.Event()

    async def _blocking_task():
        started.set()
        release.wait(10.0)

    executor.setup_mainloop(tasks=[_blocking_task])
    assert started.wait(timeout=3.0)
    thread = executor.main_loop_thread
    assert thread is not None

    stop_code = executor._stop_main_loop.__func__.__code__

    def _trace(frame, event, _arg):
        if frame.f_code is stop_code and event == "call":
            raise KeyboardInterrupt("interrupted at _stop_main_loop entry")
        return _trace

    prev_trace = sys.gettrace()
    try:
        if interrupt_on_retry:
            orig_stop = executor._stop_main_loop
            executor._stop_main_loop = lambda: orig_stop(timeout=0.001)
            executor.shutdown()
            assert executor.shutdown_complete is False
            assert executor._main_loop_join_pending is True
            executor._stop_main_loop = orig_stop

        sys.settrace(_trace)
        try:
            with pytest.raises(KeyboardInterrupt, match="interrupted at _stop_main_loop entry"):
                executor.shutdown()
        finally:
            sys.settrace(prev_trace)

        assert thread.is_alive() is True
        assert executor._main_loop_join_pending is True
        assert executor.shutdown_complete is False
    finally:
        release.set()
        thread.join(timeout=2.0)

    executor.shutdown()
    assert executor.shutdown_complete is True
    assert executor._main_loop_join_pending is False


@pytest.mark.parametrize("per_layer_dynamic", [False, True])
def test_rpc_mpi_retry_client_close_entry_interrupt_preserves_pending(
    per_layer_dynamic: bool,
) -> None:
    """Entry KeyboardInterrupt in _close_rpc_client() during MPI retry retains close-pending."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=per_layer_dynamic)
    proxy.mpi_session = SimpleNamespace()
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.001
    proxy._is_mpi_worker_world_dead = lambda: False
    worker_future: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [worker_future]
    proxy.shutdown_remote = Mock()

    close_calls = 0

    def _close_client():
        nonlocal close_calls
        close_calls += 1
        if close_calls == 1:
            raise RuntimeError("close failed")
        proxy.rpc_client._closed = True

    proxy.rpc_client = SimpleNamespace(close=_close_client, _closed=False)

    with pytest.raises(TimeoutError):
        proxy.shutdown()
    assert proxy._worker_futures_wait_pending is True
    assert proxy._rpc_client_close_pending is True
    assert proxy.shutdown_complete is False

    worker_future.set_result(None)
    close_code = proxy._close_rpc_client.__func__.__code__

    def _trace(frame, event, _arg):
        if frame.f_code is close_code and event == "call":
            raise KeyboardInterrupt("interrupted at _close_rpc_client entry")
        return _trace

    prev_trace = sys.gettrace()
    sys.settrace(_trace)
    try:
        with pytest.raises(KeyboardInterrupt, match="interrupted at _close_rpc_client entry"):
            proxy.shutdown()
    finally:
        sys.settrace(prev_trace)

    assert proxy.rpc_client._closed is False
    assert proxy._rpc_client_close_pending is True
    assert proxy.shutdown_complete is False

    proxy.shutdown()
    assert proxy.rpc_client._closed is True
    assert proxy._rpc_client_close_pending is False
    assert proxy.shutdown_complete is True
    assert close_calls == 2


@pytest.mark.parametrize("all_done_before_interrupt", [False, True])
def test_rpc_collective_worker_retry_interrupt_preserves_done_worker_error(
    monkeypatch: pytest.MonkeyPatch,
    all_done_before_interrupt: bool,
) -> None:
    """Interrupting collective worker retry wait does not lose a done worker future's exception."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = False
    proxy.mpi_session = SimpleNamespace()
    fut_a: concurrent.futures.Future = concurrent.futures.Future()
    fut_b: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [fut_a] if all_done_before_interrupt else [fut_a, fut_b]
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.01

    with pytest.raises(TimeoutError):
        proxy.shutdown()
    assert proxy.shutdown_complete is False

    fut_a.set_exception(RuntimeError("lost worker error"))
    orig_wait = concurrent.futures.wait
    monkeypatch.setattr(concurrent.futures, "wait", Mock(side_effect=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        proxy.shutdown()
    assert proxy.worker_futures == ([] if all_done_before_interrupt else [fut_b])
    assert proxy.shutdown_complete is False
    assert proxy._worker_futures_wait_pending is True

    monkeypatch.setattr(concurrent.futures, "wait", orig_wait)
    if not all_done_before_interrupt:
        fut_b.set_result(None)
    with pytest.raises(RuntimeError, match="lost worker error"):
        proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy._worker_futures_wait_pending is False
    assert proxy.mpi_session is None


def test_rpc_collective_initial_wait_interrupt_recovers_on_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KeyboardInterrupt in initial collective worker wait still closes client and converges on retry."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = False
    proxy.mpi_session = SimpleNamespace()
    proxy._is_mpi_worker_world_dead = lambda: False
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)

    worker_future: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [worker_future]

    orig_wait = concurrent.futures.wait
    monkeypatch.setattr(
        concurrent.futures, "wait", Mock(side_effect=KeyboardInterrupt("wait interrupted"))
    )
    with pytest.raises(KeyboardInterrupt, match="wait interrupted"):
        proxy.shutdown()
    assert proxy.rpc_client.close.call_count == 1
    assert proxy._worker_futures_wait_pending is True
    assert proxy.shutdown_complete is False

    monkeypatch.setattr(concurrent.futures, "wait", orig_wait)
    worker_future.set_result(None)
    proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy._worker_futures_wait_pending is False
    assert proxy.mpi_session is None
    assert proxy.shutdown_remote.call_count == 1


@pytest.mark.parametrize("case", ["done_race", "initial_close_interrupt", "retry_close_interrupt"])
def test_rpc_collective_worker_error_not_lost_on_race_or_subsequent_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Collective worker errors survive single-pass done() partitioning and later close interrupts."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = False
    proxy.mpi_session = SimpleNamespace()
    proxy._is_mpi_worker_world_dead = lambda: False
    proxy.shutdown_remote = Mock()
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.001

    worker_future: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [worker_future]

    if case == "done_race":
        proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)

        def _done_completes_on_first_check() -> bool:
            was_done = concurrent.futures.Future.done(worker_future)
            if not was_done:
                worker_future.set_exception(RuntimeError("worker failed"))
            return was_done

        worker_future.done = _done_completes_on_first_check  # type: ignore[method-assign]
        orig_wait = concurrent.futures.wait
        monkeypatch.setattr(concurrent.futures, "wait", Mock(side_effect=KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            proxy.shutdown()
        assert proxy.shutdown_complete is False
        monkeypatch.setattr(concurrent.futures, "wait", orig_wait)
    elif case == "initial_close_interrupt":
        close_mock = Mock(side_effect=[KeyboardInterrupt(), None])
        proxy.rpc_client = SimpleNamespace(close=close_mock, _closed=True)
        worker_future.set_exception(RuntimeError("worker failed"))
        with pytest.raises(KeyboardInterrupt):
            proxy.shutdown()
        assert proxy.shutdown_complete is False
    else:
        close_mock = Mock(side_effect=[RuntimeError("close failed"), KeyboardInterrupt(), None])
        proxy.rpc_client = SimpleNamespace(close=close_mock, _closed=True)
        with pytest.raises(TimeoutError):
            proxy.shutdown()
        assert proxy.shutdown_complete is False
        worker_future.set_exception(RuntimeError("worker failed"))
        with pytest.raises(KeyboardInterrupt):
            proxy.shutdown()
        assert proxy.shutdown_complete is False

    with pytest.raises(RuntimeError, match="worker failed"):
        proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy.mpi_session is None
    proxy.shutdown()
    assert proxy.shutdown_complete is True


@pytest.mark.parametrize("owns_session", [True, False])
def test_rpc_collective_interrupt_with_done_and_pending_workers_preserves_error(
    monkeypatch: pytest.MonkeyPatch,
    owns_session: bool,
) -> None:
    """Wait KeyboardInterrupt with a done failing worker preserves its error for both owned and shared MPI."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = owns_session
    proxy.mpi_session = SimpleNamespace(abandon=Mock())
    proxy._is_mpi_worker_world_dead = lambda: False
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)

    fut_a: concurrent.futures.Future = concurrent.futures.Future()
    fut_b: concurrent.futures.Future = concurrent.futures.Future()
    fut_a.set_exception(RuntimeError("worker failed"))
    proxy.worker_futures = [fut_a, fut_b]

    orig_wait = concurrent.futures.wait
    monkeypatch.setattr(concurrent.futures, "wait", Mock(side_effect=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        proxy.shutdown()
    assert proxy.shutdown_complete is False

    monkeypatch.setattr(concurrent.futures, "wait", orig_wait)
    fut_b.set_result(None)
    with pytest.raises(RuntimeError, match="worker failed"):
        proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy._collective_worker_error is None
    proxy.shutdown()
    assert proxy.shutdown_complete is True


def test_rpc_collective_retry_future_exception_keyboard_interrupt_precedes_prior_worker_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KeyboardInterrupt while reading a completed worker future is not masked by a prior worker RuntimeError."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = False
    proxy.mpi_session = SimpleNamespace()
    proxy._is_mpi_worker_world_dead = lambda: False
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.001

    fut_a: concurrent.futures.Future = concurrent.futures.Future()
    fut_b: concurrent.futures.Future = concurrent.futures.Future()
    fut_a.set_exception(RuntimeError("worker failed"))
    proxy.worker_futures = [fut_a, fut_b]

    with pytest.raises(RuntimeError, match="worker failed"):
        proxy.shutdown()
    assert proxy.shutdown_complete is False

    fut_b.set_result(None)
    monkeypatch.setattr(
        fut_b, "exception", Mock(side_effect=KeyboardInterrupt("interrupted reading worker B"))
    )
    with pytest.raises(KeyboardInterrupt, match="interrupted reading worker B"):
        proxy.shutdown()
    assert proxy.shutdown_complete is False

    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="worker failed"):
        proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy._collective_worker_error is None
    proxy.shutdown()
    assert proxy.shutdown_complete is True


@pytest.mark.parametrize("mode", ["owned", "shared", "pending", "fallback"])
def test_rpc_collective_mixed_done_worker_error_and_keyboard_interrupt_preserves_error(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Simultaneous done worker RuntimeError and KeyboardInterrupt raises interrupt first, then RuntimeError."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = mode == "owned"
    proxy.mpi_session = SimpleNamespace(shutdown=Mock(), abandon=Mock())
    proxy.shutdown_remote = Mock()
    proxy._is_mpi_worker_world_dead = lambda: False
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.0

    fut_a: concurrent.futures.Future = concurrent.futures.Future()
    fut_b: concurrent.futures.Future = concurrent.futures.Future()
    fut_c: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [fut_a, fut_b] + ([fut_c] if mode == "pending" else [])

    if mode == "fallback":
        with pytest.raises(TimeoutError):
            proxy.shutdown()
        assert proxy.shutdown_complete is False

    fut_a.set_exception(RuntimeError("worker failed"))
    fut_b.set_result(None)
    monkeypatch.setattr(fut_b, "exception", Mock(side_effect=KeyboardInterrupt("read")))

    if mode == "fallback":
        orig_wait = concurrent.futures.wait
        monkeypatch.setattr(concurrent.futures, "wait", Mock(side_effect=KeyboardInterrupt("wait")))
        with pytest.raises(KeyboardInterrupt, match="wait"):
            proxy.shutdown()
        monkeypatch.setattr(concurrent.futures, "wait", orig_wait)
    else:
        with pytest.raises(KeyboardInterrupt, match="read"):
            proxy.shutdown()
    assert proxy.shutdown_complete is False

    monkeypatch.undo()
    fut_c.set_result(None)
    with pytest.raises(RuntimeError, match="worker failed"):
        proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy._collective_worker_error is None
    proxy.shutdown()
    assert proxy.shutdown_complete is True


@pytest.mark.parametrize("mode", ["initial_owned", "initial_shared", "retry", "fallback"])
def test_rpc_collective_same_future_exception_read_interrupt_retains_future_for_retry(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """KeyboardInterrupt while reading a failing future's exception retains that future for retry."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = mode == "initial_owned"
    proxy.mpi_session = SimpleNamespace(shutdown=Mock(), abandon=Mock())
    proxy.shutdown_remote = Mock()
    proxy._is_mpi_worker_world_dead = lambda: False
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.0

    fut: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [fut]

    if mode in ("retry", "fallback"):
        with pytest.raises(TimeoutError):
            proxy.shutdown()
        assert proxy.shutdown_complete is False

    fut.set_exception(RuntimeError("worker failed"))
    monkeypatch.setattr(fut, "exception", Mock(side_effect=KeyboardInterrupt("read")))
    if mode == "fallback":
        monkeypatch.setattr(concurrent.futures, "wait", Mock(side_effect=KeyboardInterrupt("wait")))
        with pytest.raises(KeyboardInterrupt, match="wait"):
            proxy.shutdown()
    else:
        with pytest.raises(KeyboardInterrupt, match="read"):
            proxy.shutdown()
    assert proxy.shutdown_complete is False

    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="worker failed"):
        proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy._collective_worker_error is None
    proxy.shutdown()
    assert proxy.shutdown_complete is True


@pytest.mark.parametrize("mode", ["initial", "retry"])
def test_rpc_collective_world_dead_probe_keyboard_interrupt_preserves_retry_and_error(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """KeyboardInterrupt inside _is_mpi_worker_world_dead() does not skip retry registration or client close."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = False
    proxy.mpi_session = SimpleNamespace()
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.0

    fut_a: concurrent.futures.Future = concurrent.futures.Future()
    fut_b: concurrent.futures.Future = concurrent.futures.Future()
    fut_a.set_exception(RuntimeError("A failed"))
    proxy.worker_futures = [fut_a, fut_b]

    if mode == "initial":
        monkeypatch.setattr(
            fut_a, "exception", Mock(side_effect=[RuntimeError("A failed"), KeyboardInterrupt()])
        )
        with pytest.raises(KeyboardInterrupt):
            proxy.shutdown()
        assert proxy.shutdown_complete is False
        assert proxy._worker_futures_wait_pending is True
        proxy.rpc_client.close.assert_called_once()

        monkeypatch.undo()
        fut_b.set_result(None)
        with pytest.raises(RuntimeError, match="A failed"):
            proxy.shutdown()
        assert proxy.shutdown_complete is True
        assert proxy.mpi_session is None
    else:
        with pytest.raises(RuntimeError, match="A failed"):
            proxy.shutdown()
        assert proxy.shutdown_complete is False
        assert proxy._worker_futures_wait_pending is True
        proxy.rpc_client.close.assert_called_once()

        fut_b.set_result(None)
        monkeypatch.setattr(
            fut_b, "exception", Mock(side_effect=[None, KeyboardInterrupt(), None, None])
        )
        with pytest.raises(KeyboardInterrupt):
            proxy.shutdown()
        assert proxy.shutdown_complete is False
        assert proxy._worker_futures_wait_pending is True

        monkeypatch.undo()
        with pytest.raises(RuntimeError, match="A failed"):
            proxy.shutdown()
        assert proxy.shutdown_complete is True
        assert proxy.mpi_session is None

    proxy.shutdown()
    assert proxy.shutdown_complete is True


@pytest.mark.parametrize("collective", [False, True])
def test_rpc_broken_executor_death_signal_survives_world_dead_probe_interrupt(
    collective: bool,
) -> None:
    """BrokenExecutor on a done future latches dead-world state even if check_worker_error is interrupted."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=collective)
    proxy._owns_mpi_session = False
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.0
    session = SimpleNamespace(
        check_worker_error=Mock(side_effect=[KeyboardInterrupt(), None]),
        release_exit_joins=Mock(),
    )
    proxy.mpi_session = session

    fut_a: concurrent.futures.Future = concurrent.futures.Future()
    fut_b: concurrent.futures.Future = concurrent.futures.Future()
    fut_a.set_exception(concurrent.futures.BrokenExecutor("dead"))
    proxy.worker_futures = [fut_a, fut_b]

    expected_first = concurrent.futures.BrokenExecutor if collective else TimeoutError
    with pytest.raises(expected_first):
        proxy.shutdown()
    assert proxy.shutdown_complete is False
    assert session.release_exit_joins.call_count == 1

    fut_b.set_result(None)
    if collective:
        with pytest.raises(concurrent.futures.BrokenExecutor, match="dead"):
            proxy.shutdown()
    else:
        proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert session.release_exit_joins.call_count >= 1


@pytest.mark.parametrize("mode", ["all_done", "close_interrupt", "race"])
def test_rpc_collective_shared_all_done_broken_executor_and_atomic_unread_publish(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Shared collective shutdown releases exit joins on BrokenExecutor and publishes unread futures atomically."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = False
    proxy.shutdown_remote = Mock()
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.0
    session = SimpleNamespace(release_exit_joins=Mock())
    proxy.mpi_session = session

    fut_a: concurrent.futures.Future = concurrent.futures.Future()
    fut_b: concurrent.futures.Future = concurrent.futures.Future()
    fut_a.set_exception(concurrent.futures.BrokenExecutor("dead"))

    if mode == "all_done":
        proxy.worker_futures = [fut_a]
        proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
        with pytest.raises(concurrent.futures.BrokenExecutor, match="dead"):
            proxy.shutdown()
        assert proxy.shutdown_complete is True
        assert proxy.mpi_session is None
        session.release_exit_joins.assert_called_once()
        return

    if mode == "close_interrupt":
        proxy.worker_futures = [fut_a]
        close_calls = 0

        def _close_interrupt_once() -> None:
            nonlocal close_calls
            close_calls += 1
            if close_calls == 1:
                raise KeyboardInterrupt()

        proxy.rpc_client = SimpleNamespace(close=_close_interrupt_once, _closed=True)
        with pytest.raises(KeyboardInterrupt):
            proxy.shutdown()
        assert proxy.shutdown_complete is False
        assert proxy.mpi_session is session
        session.release_exit_joins.assert_called_once()

        with pytest.raises(concurrent.futures.BrokenExecutor, match="dead"):
            proxy.shutdown()
        assert proxy.shutdown_complete is True
        assert proxy.mpi_session is None
        session.release_exit_joins.assert_called_once()
        return

    proxy.worker_futures = [fut_a, fut_b]
    monkeypatch.setattr(fut_a, "exception", Mock(side_effect=KeyboardInterrupt()))

    race_errors: list[BaseException] = []
    observed_before_race: list[object] = []

    def _close_with_concurrent_retry() -> None:
        observed_before_race.extend(proxy.worker_futures)
        fut_b.set_result(None)

        def _runner() -> None:
            try:
                proxy.shutdown()
            except BaseException as exc:
                race_errors.append(exc)

        t = threading.Thread(target=_runner)
        t.start()
        t.join(timeout=5.0)
        assert not t.is_alive()

    proxy.rpc_client = SimpleNamespace(close=_close_with_concurrent_retry, _closed=True)
    with pytest.raises(KeyboardInterrupt):
        proxy.shutdown()
    assert observed_before_race == [fut_a, fut_b]
    assert any(isinstance(err, KeyboardInterrupt) for err in race_errors)
    assert proxy.shutdown_complete is False
    assert proxy.mpi_session is session

    monkeypatch.undo()
    with pytest.raises(concurrent.futures.BrokenExecutor, match="dead"):
        proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy.mpi_session is None
    session.release_exit_joins.assert_called_once()


def test_rpc_rank_local_ordinary_wait_exception_preserves_pending_futures_and_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ordinary Exception from wait() in rank-local shutdown is not swallowed as None."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    session = SimpleNamespace(release_exit_joins=Mock())
    proxy.mpi_session = session

    fut: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [fut]

    monkeypatch.setattr(concurrent.futures, "wait", Mock(side_effect=TimeoutError("alarm")))
    with pytest.raises(TimeoutError, match="alarm"):
        proxy.shutdown()
    assert proxy.shutdown_complete is False
    assert proxy.mpi_session is session
    assert proxy.worker_futures == [fut]
    assert proxy._worker_futures_wait_pending is True

    monkeypatch.undo()
    fut.set_result(None)
    proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy.mpi_session is None


@pytest.mark.parametrize("mode", ["pending_retry", "all_done_retry", "all_done_exit_hook"])
def test_rpc_probe_call_entry_interrupt_preserves_mpi_retry_and_closes_client(
    mode: str,
) -> None:
    """A KeyboardInterrupt on _probe_mpi_worker_world_dead() call entry preserves retry state."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = False
    proxy.shutdown_remote = Mock()
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.0
    close_mock = Mock()
    proxy.rpc_client = SimpleNamespace(close=close_mock, _closed=True)
    session = SimpleNamespace(release_exit_joins=Mock())
    proxy.mpi_session = session

    fut: concurrent.futures.Future = concurrent.futures.Future()
    if mode != "pending_retry":
        fut.set_exception(concurrent.futures.BrokenExecutor("dead"))
    proxy.worker_futures = [fut]

    probe_code = proxy._probe_mpi_worker_world_dead.__func__.__code__
    injected = False

    def _trace(frame, event, arg):
        nonlocal injected
        del arg
        if not injected and event == "call" and frame.f_code is probe_code:
            injected = True
            sys.settrace(None)
            raise KeyboardInterrupt()
        return _trace

    sys.settrace(_trace)
    try:
        with pytest.raises(KeyboardInterrupt):
            proxy.shutdown()
    finally:
        sys.settrace(None)

    assert injected is True
    assert close_mock.call_count == 1
    assert proxy.shutdown_complete is False
    assert proxy.mpi_session is session
    assert proxy._worker_futures_wait_pending is True

    if mode == "pending_retry":
        fut.set_result(None)
        proxy.shutdown()
        assert proxy.shutdown_complete is True
        assert proxy.mpi_session is None
    elif mode == "all_done_retry":
        with pytest.raises(concurrent.futures.BrokenExecutor, match="dead"):
            proxy.shutdown()
        session.release_exit_joins.assert_called_once()
        assert proxy.shutdown_complete is True
        assert proxy.mpi_session is None
    else:
        proxy._release_shared_pool_at_exit()
        session.release_exit_joins.assert_called_once()


@pytest.mark.parametrize("interrupt_stage", ["ray_get", "ray_kill", "ray_kill_retry_error"])
def test_ray_non_collective_shutdown_and_kill_interrupts_recover_on_retry(
    interrupt_stage: str,
) -> None:
    """Non-collective Ray shutdown recovers from KeyboardInterrupt and kill errors on retry."""
    ray = _FakeRay()
    executor = _ray_executor(ray, per_layer_dynamic=False)
    executor.placement_group = object()
    close_mock = Mock()
    executor.rpc_client = SimpleNamespace(close=close_mock, _closed=True)
    w0 = SimpleNamespace(shutdown=SimpleNamespace(remote=Mock(return_value="ref0")))
    w1 = SimpleNamespace(shutdown=SimpleNamespace(remote=Mock(return_value="ref1")))
    executor.workers = [w0, w1]

    if interrupt_stage == "ray_get":
        ray.get = Mock(side_effect=KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            executor.shutdown()
        assert ray.killed == [w0, w1]
        assert executor.workers is None
        assert executor.placement_group is None
        assert close_mock.call_count == 1
        assert executor.shutdown_complete is True
        return

    ray.get = Mock(return_value=None)
    orig_kill = ray.kill
    kill_calls = 0

    def _kill_with_faults(worker, no_restart=True):
        nonlocal kill_calls
        kill_calls += 1
        if kill_calls == 2:
            raise KeyboardInterrupt()
        if interrupt_stage == "ray_kill_retry_error" and kill_calls == 3:
            raise RuntimeError("transient kill failure")
        return orig_kill(worker, no_restart=no_restart)

    ray.kill = _kill_with_faults
    with pytest.raises(KeyboardInterrupt):
        executor.shutdown()
    assert ray.killed == [w0]
    assert executor.workers == [w1]
    assert executor._workers_kill_pending is True
    assert executor._ray_resources_cleanup_pending is True
    assert executor.placement_group is not None
    assert close_mock.call_count == 1
    assert executor.shutdown_complete is False

    if interrupt_stage == "ray_kill_retry_error":
        with pytest.raises(RuntimeError, match="transient kill failure"):
            executor.shutdown()
        assert ray.killed == [w0]
        assert executor.workers == [w1]
        assert executor.placement_group is not None
        assert executor.shutdown_complete is False

    executor.shutdown()
    assert ray.killed == [w0, w1]
    assert executor.workers is None
    assert executor.placement_group is None
    assert executor.shutdown_complete is True


def test_setup_mainloop_concurrent_shutdown_does_not_leak_atexit_strong_ref(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent shutdown finishing before setup_mainloop() returns does not re-register atexit."""
    import asyncio
    import atexit

    ray = _FakeRay()
    executor = _ray_executor(ray, per_layer_dynamic=False)
    executor._rpc_client_close_pending = False
    executor.workers = None

    started = threading.Event()
    triggered = False
    holder = [executor]

    async def _run() -> None:
        started.set()
        await asyncio.Event().wait()

    orig_start = threading.Thread.start

    def _start_then_concurrent_shutdown(self_thread: threading.Thread) -> None:
        nonlocal triggered
        orig_start(self_thread)
        if not triggered and self_thread.name == "rpc_proxy_main_loop":
            triggered = True
            assert started.wait(timeout=5.0)
            t = threading.Thread(target=holder[0].shutdown)
            orig_start(t)
            t.join(timeout=5.0)
            assert not t.is_alive()

    monkeypatch.setattr(threading.Thread, "start", _start_then_concurrent_shutdown)
    executor.setup_mainloop(tasks=[_run])
    monkeypatch.undo()

    assert triggered is True
    assert executor.shutdown_complete is True
    assert executor.main_loop_thread is not None
    assert not executor.main_loop_thread.is_alive()
    ref = weakref.ref(executor)
    holder.clear()
    del executor
    gc.collect()
    try:
        assert ref() is None
    finally:
        if ref() is not None:
            atexit.unregister(ref().shutdown)


@pytest.mark.parametrize("collective", [False, True])
def test_rpc_late_broken_executor_releases_shared_pool_exit_joins(collective: bool) -> None:
    """A pending future failing with BrokenExecutor after timeout still releases joins at exit."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=collective)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.0
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    session = SimpleNamespace(release_exit_joins=Mock())
    proxy.mpi_session = session

    fut: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [fut]

    with pytest.raises(TimeoutError):
        proxy.shutdown()
    assert session.release_exit_joins.call_count == 0

    fut.set_exception(concurrent.futures.BrokenExecutor("late death"))
    proxy._release_shared_pool_at_exit()
    session.release_exit_joins.assert_called_once()


def test_rpc_collective_ordinary_wait_error_preserves_worker_error_and_detach_interrupt_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary wait errors do not mask collective worker errors, and detach interrupts stay retriable."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.0
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy.mpi_session = SimpleNamespace(release_exit_joins=Mock())
    fut: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [fut]

    with pytest.raises(TimeoutError):
        proxy.shutdown()

    fut.set_exception(RuntimeError("worker failed"))
    monkeypatch.setattr(concurrent.futures, "wait", Mock(side_effect=TimeoutError("alarm")))
    with pytest.raises(TimeoutError, match="alarm"):
        proxy.shutdown()
    assert proxy.shutdown_complete is False

    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="worker failed"):
        proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy.mpi_session is None

    proxy2 = _rpc_proxy(per_layer_dynamic=True)
    proxy2._owns_mpi_session = False
    proxy2._WORKER_SHUTDOWN_TIMEOUT_S = 0.0
    proxy2.shutdown_remote = Mock()
    close2 = Mock()
    proxy2.rpc_client = SimpleNamespace(close=close2, _closed=True)
    session2 = SimpleNamespace(release_exit_joins=Mock())
    proxy2.mpi_session = session2
    fut2: concurrent.futures.Future = concurrent.futures.Future()
    fut2.set_exception(RuntimeError("worker failed 2"))
    proxy2.worker_futures = [fut2]

    orig_detach = proxy2._shutdown_collective.__globals__["_detach_future_exception"]
    monkeypatch.setitem(
        proxy2._shutdown_collective.__globals__,
        "_detach_future_exception",
        Mock(side_effect=KeyboardInterrupt()),
    )
    with pytest.raises(KeyboardInterrupt):
        proxy2.shutdown()
    assert close2.call_count == 1
    assert proxy2.shutdown_complete is False
    assert proxy2.mpi_session is session2

    monkeypatch.setitem(
        proxy2._shutdown_collective.__globals__,
        "_detach_future_exception",
        orig_detach,
    )
    with pytest.raises(RuntimeError, match="worker failed 2"):
        proxy2.shutdown()
    assert proxy2.shutdown_complete is True
    assert proxy2.mpi_session is None


@pytest.mark.parametrize("abandon_fails", [False, True])
def test_rpc_finalize_failed_init_cleanup_releases_exit_joins_on_broken_executor(
    abandon_fails: bool,
) -> None:
    """Failed-init finalizer releases shared MPI exit joins when the last worker fails with BrokenExecutor."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = False
    proxy._shutdown_event.set()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    release_mock = (
        Mock(side_effect=[RuntimeError("transient release error"), None])
        if abandon_fails
        else Mock()
    )
    session = SimpleNamespace(release_exit_joins=release_mock)
    proxy.mpi_session = session
    holder = [proxy]
    proxy._shared_pool_exit_holder = holder

    fut: concurrent.futures.Future = concurrent.futures.Future()
    fut.set_exception(concurrent.futures.BrokenExecutor("late init death"))
    proxy.worker_futures = [fut]

    proxy._finalize_failed_init_cleanup()

    if not abandon_fails:
        release_mock.assert_called_once()
        assert proxy.mpi_session is None
        assert holder[0] is None
    else:
        assert release_mock.call_count == 1
        assert proxy._mpi_session_abandon_pending is True
        assert proxy.mpi_session is session
        assert holder[0] is proxy
        proxy._release_shared_pool_at_exit()
        assert release_mock.call_count == 2
        assert proxy._mpi_session_abandon_pending is False


@pytest.mark.parametrize("retry_also_fails", [False, True])
def test_ray_init_failure_retries_kill_and_releases_ray_resources(
    monkeypatch: pytest.MonkeyPatch,
    retry_also_fails: bool,
) -> None:
    """Failed RayExecutor.__init__ retries transient kill failure and still releases Ray resources."""
    fake_atexit = SimpleNamespace(register=Mock(), unregister=Mock())

    ray = _FakeRay()
    setattr(ray, "init", Mock())
    ray.is_initialized = lambda: True
    ray.util = SimpleNamespace(
        remove_placement_group=Mock(),
        get_node_ip_address=Mock(return_value="127.0.0.1"),
    )
    ray.shutdown = Mock()

    class _FakeBase:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._shutdown_event = threading.Event()
            self.shutdown_event = self._shutdown_event

    init_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/ray_executor.py",
        "RayExecutor",
        {
            "__init__",
            "_kill_workers",
            "shutdown_complete",
            "_unregister_atexit_if_clean",
            "shutdown",
            "_shutdown_workers_collectively",
            "_cleanup_ray_resources",
        },
        {
            "RpcExecutorMixin": _RpcExecutorMixin,
            "_FakeBase": _FakeBase,
            "Dict": dict,
            "Optional": object,
            "PostprocWorkerConfig": object,
            "atexit": fake_atexit,
            "os": __import__("os"),
            "ray": ray,
            "threading": threading,
            "time": __import__("time"),
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger": SimpleNamespace(warning=Mock(), error=Mock(), debug=Mock(), info=Mock()),
            "logger_debug": lambda *a, **k: None,
        },
        bases=("RpcExecutorMixin", "_FakeBase"),
    )
    init_cls._wait_for_cluster_resource_release = lambda self, timeout=30.0: None

    w0 = SimpleNamespace(shutdown=SimpleNamespace(remote=Mock(return_value="r0")))
    orig_kill = ray.kill
    kill_calls = 0

    def _flaky_kill(worker, no_restart=True):
        nonlocal kill_calls
        kill_calls += 1
        if kill_calls == 1 or (retry_also_fails and kill_calls == 2):
            raise RuntimeError("transient kill error")
        return orig_kill(worker, no_restart=no_restart)

    ray.kill = _flaky_kill
    ray.get = Mock(return_value=None)

    def _fake_init_rpc(self):
        self.hmac_key = b"k"
        self.rpc_addr = "ipc://fake"

    def _fake_init_workers(self):
        self.workers = [w0]
        self.placement_group = object()
        self.rpc_client = SimpleNamespace(close=Mock(), _closed=True)

    init_cls.init_rpc_executor = _fake_init_rpc
    init_cls.init_workers_sync = _fake_init_workers
    init_cls.setup_engine_remote = Mock(side_effect=RuntimeError("remote init failed"))

    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RAY_DEDUP_LOGS", "0")
    monkeypatch.setenv("TLLM_RAY_FORCE_LOCAL_CLUSTER", "1")

    with pytest.raises(RuntimeError, match="remote init failed"):
        init_cls({"llm_args": _llm_args(False)}, 1, object(), True)

    assert kill_calls == 2
    ray.util.remove_placement_group.assert_called_once()
    ray.shutdown.assert_called_once()


@pytest.mark.parametrize("backend", ["ray", "rpc_collective", "rpc_rank_local"])
def test_client_close_failure_publishes_pending_once_under_concurrent_retry(
    backend: str,
) -> None:
    """_close_rpc_client() failure does not double-publish _rpc_client_close_pending."""
    if backend == "ray":
        executor = _ray_executor(_FakeRay(), per_layer_dynamic=False)
        executor.workers = None
    else:
        executor = _rpc_proxy(per_layer_dynamic=(backend == "rpc_collective"))
        executor.shutdown_remote = Mock()
        executor.mpi_session = None

    close_calls = 0

    def _close_fail_once() -> None:
        nonlocal close_calls
        close_calls += 1
        if close_calls == 1:
            raise RuntimeError("close failed once")

    executor.rpc_client = SimpleNamespace(close=_close_fail_once, _closed=True)
    orig_close = executor._close_rpc_client
    pending_on_inner_raise: list[bool] = []

    def _observe_inner_raise() -> None:
        try:
            orig_close()
        except BaseException:
            pending_on_inner_raise.append(
                bool(getattr(executor, "_rpc_client_close_pending", False))
            )
            raise

    executor._close_rpc_client = _observe_inner_raise

    with pytest.raises(RuntimeError, match="close failed once"):
        executor.shutdown()
    assert pending_on_inner_raise == [False]
    assert close_calls == 1
    assert executor._rpc_client_close_pending is True
    assert executor.shutdown_complete is False

    executor.shutdown()
    assert close_calls == 2
    assert executor._rpc_client_close_pending is False
    assert executor.shutdown_complete is True


@pytest.mark.parametrize("phase", ["initial", "retry", "fallback"])
def test_rpc_collective_future_exception_ordinary_read_error_preserves_worker_error(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """An ordinary TimeoutError raised by future.exception() retains the unread future for retry."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.0
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy.mpi_session = SimpleNamespace(release_exit_joins=Mock())
    fut: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [fut]

    if phase != "initial":
        with pytest.raises(TimeoutError):
            proxy.shutdown()

    fut.set_exception(RuntimeError("worker failed"))
    monkeypatch.setattr(fut, "exception", Mock(side_effect=TimeoutError("read alarm")))
    if phase == "fallback":
        monkeypatch.setattr(
            concurrent.futures, "wait", Mock(side_effect=TimeoutError("wait alarm"))
        )

    with pytest.raises(TimeoutError):
        proxy.shutdown()
    assert proxy.shutdown_complete is False
    assert proxy.worker_futures == [fut]

    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="worker failed"):
        proxy.shutdown()
    assert proxy.shutdown_complete is True
    assert proxy.mpi_session is None


@pytest.mark.parametrize("interrupt_on", ["first", "second"])
def test_ray_init_failure_keyboard_interrupt_in_kill_still_releases_ray_resources(
    monkeypatch: pytest.MonkeyPatch,
    interrupt_on: str,
) -> None:
    """KeyboardInterrupt during failed-init ray.kill() still releases placement group and Ray."""
    fake_atexit = SimpleNamespace(register=Mock(), unregister=Mock())

    ray = _FakeRay()
    setattr(ray, "init", Mock())
    ray.is_initialized = lambda: True
    ray.util = SimpleNamespace(
        remove_placement_group=Mock(),
        get_node_ip_address=Mock(return_value="127.0.0.1"),
    )
    ray.shutdown = Mock()

    class _FakeBase:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._shutdown_event = threading.Event()
            self.shutdown_event = self._shutdown_event

    init_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/ray_executor.py",
        "RayExecutor",
        {
            "__init__",
            "_kill_workers",
            "shutdown_complete",
            "_unregister_atexit_if_clean",
            "shutdown",
            "_shutdown_workers_collectively",
            "_cleanup_ray_resources",
        },
        {
            "RpcExecutorMixin": _RpcExecutorMixin,
            "_FakeBase": _FakeBase,
            "Dict": dict,
            "Optional": object,
            "PostprocWorkerConfig": object,
            "atexit": fake_atexit,
            "os": __import__("os"),
            "ray": ray,
            "threading": threading,
            "time": __import__("time"),
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger": SimpleNamespace(warning=Mock(), error=Mock(), debug=Mock(), info=Mock()),
            "logger_debug": lambda *a, **k: None,
        },
        bases=("RpcExecutorMixin", "_FakeBase"),
    )
    init_cls._wait_for_cluster_resource_release = lambda self, timeout=30.0: None

    w0 = SimpleNamespace(shutdown=SimpleNamespace(remote=Mock(return_value="r0")))
    kill_calls = 0

    def _interrupting_kill(worker, no_restart=True):
        nonlocal kill_calls
        kill_calls += 1
        if interrupt_on == "first" and kill_calls == 1:
            raise KeyboardInterrupt("kill interrupted 1")
        if interrupt_on == "second" and kill_calls == 1:
            raise RuntimeError("transient kill error")
        if interrupt_on == "second" and kill_calls == 2:
            raise KeyboardInterrupt("kill interrupted 2")

    ray.kill = _interrupting_kill
    ray.get = Mock(return_value=None)

    def _fake_init_rpc(self):
        self.hmac_key = b"k"
        self.rpc_addr = "ipc://fake"

    def _fake_init_workers(self):
        self.workers = [w0]
        self.placement_group = object()
        self.rpc_client = SimpleNamespace(close=Mock(), _closed=True)

    init_cls.init_rpc_executor = _fake_init_rpc
    init_cls.init_workers_sync = _fake_init_workers
    init_cls.setup_engine_remote = Mock(side_effect=RuntimeError("remote init failed"))

    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RAY_DEDUP_LOGS", "0")
    monkeypatch.setenv("TLLM_RAY_FORCE_LOCAL_CLUSTER", "1")

    with pytest.raises(KeyboardInterrupt):
        init_cls({"llm_args": _llm_args(False)}, 1, object(), True)

    ray.util.remove_placement_group.assert_called_once()
    ray.shutdown.assert_called_once()


def test_rpc_finalize_failed_init_cleanup_preserves_retry_on_probe_or_close_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed-init finalizer preserves exit hooks on transient future read or RPC close failures."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy._shutdown_event.set()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    release_mock = Mock()
    session = SimpleNamespace(release_exit_joins=release_mock)
    proxy.mpi_session = session
    holder = [proxy]
    proxy._shared_pool_exit_holder = holder
    fut: concurrent.futures.Future = concurrent.futures.Future()
    fut.set_exception(concurrent.futures.BrokenExecutor("late init death"))
    proxy.worker_futures = [fut]

    monkeypatch.setattr(fut, "exception", Mock(side_effect=TimeoutError("transient read")))
    proxy._finalize_failed_init_cleanup()
    assert proxy.shutdown_complete is False
    assert proxy.mpi_session is session
    assert holder[0] is proxy
    assert release_mock.call_count == 0

    monkeypatch.undo()
    proxy._release_shared_pool_at_exit()
    release_mock.assert_called_once()

    proxy2 = _rpc_proxy(per_layer_dynamic=False)
    proxy2._owns_mpi_session = False
    proxy2._shutdown_event.set()
    proxy2.mpi_session = None
    proxy2.worker_futures = []
    close_calls = 0

    def _flaky_close() -> None:
        nonlocal close_calls
        close_calls += 1
        if close_calls == 1:
            raise RuntimeError("close failed")

    proxy2.rpc_client = SimpleNamespace(close=_flaky_close, _closed=False)
    registered: list[object] = []
    unregistered: list[object] = []
    monkeypatch.setattr(
        proxy2._finalize_failed_init_cleanup.__globals__["atexit"],
        "register",
        registered.append,
    )
    monkeypatch.setattr(
        proxy2._finalize_failed_init_cleanup.__globals__["atexit"],
        "unregister",
        unregistered.append,
    )
    proxy2._finalize_failed_init_cleanup()
    assert proxy2._rpc_client_close_pending is True
    assert proxy2.shutdown_complete is False
    assert registered == [proxy2.shutdown]


def test_ray_init_failure_collective_keyboard_interrupt_still_releases_all_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """KeyboardInterrupt in collective ray.get() during failed init still cleans all Ray resources."""
    fake_atexit = SimpleNamespace(register=Mock(), unregister=Mock())

    ray = _FakeRay()
    setattr(ray, "init", Mock())
    ray.is_initialized = lambda: True
    ray.util = SimpleNamespace(
        remove_placement_group=Mock(),
        get_node_ip_address=Mock(return_value="127.0.0.1"),
    )
    ray.shutdown = Mock()

    class _FakeBase:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._shutdown_event = threading.Event()
            self.shutdown_event = self._shutdown_event

    init_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/ray_executor.py",
        "RayExecutor",
        {
            "__init__",
            "_kill_workers",
            "shutdown_complete",
            "_unregister_atexit_if_clean",
            "shutdown",
            "_shutdown_workers_collectively",
            "_cleanup_ray_resources",
        },
        {
            "RpcExecutorMixin": _RpcExecutorMixin,
            "_FakeBase": _FakeBase,
            "Dict": dict,
            "Optional": object,
            "PostprocWorkerConfig": object,
            "atexit": fake_atexit,
            "os": __import__("os"),
            "ray": ray,
            "threading": threading,
            "time": __import__("time"),
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger": SimpleNamespace(warning=Mock(), error=Mock(), debug=Mock(), info=Mock()),
            "logger_debug": lambda *a, **k: None,
        },
        bases=("RpcExecutorMixin", "_FakeBase"),
    )
    init_cls._wait_for_cluster_resource_release = lambda self, timeout=30.0: None

    close_mock = Mock()
    ref = _Ref([KeyboardInterrupt("collective wait interrupted")])
    w0 = _RayWorker([ref])

    def _fake_init_rpc(self):
        self.hmac_key = b"k"
        self.rpc_addr = "ipc://fake"
        self.rpc_client = SimpleNamespace(
            close=Mock(
                side_effect=lambda: (
                    close_mock(),
                    setattr(self.rpc_client, "_closed", True),
                )
            ),
            _closed=False,
        )

    def _fake_init_workers(self):
        self.workers = [w0]
        self.placement_group = object()

    init_cls.init_rpc_executor = _fake_init_rpc
    init_cls.init_workers_sync = _fake_init_workers
    init_cls.setup_engine_remote = Mock(side_effect=RuntimeError("remote init failed"))

    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RAY_DEDUP_LOGS", "0")
    monkeypatch.setenv("TLLM_RAY_FORCE_LOCAL_CLUSTER", "1")

    with pytest.raises(KeyboardInterrupt, match="collective wait interrupted"):
        init_cls({"llm_args": _llm_args(True)}, 1, object(), True)

    assert ray.killed == [w0]
    ray.util.remove_placement_group.assert_called_once()
    ray.shutdown.assert_called_once()
    close_mock.assert_called_once()


@pytest.mark.parametrize("phase", ["initial", "fallback"])
def test_rpc_rank_local_fallback_propagates_worker_keyboard_interrupt_after_read_error(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Rank-local fallback paths propagate KeyboardInterrupt returned by future.exception()."""
    import concurrent.futures

    proxy = _rpc_proxy(per_layer_dynamic=False)
    proxy._owns_mpi_session = False
    proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.0
    proxy.shutdown_remote = Mock()
    proxy.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy.mpi_session = SimpleNamespace(release_exit_joins=Mock())
    fut: concurrent.futures.Future = concurrent.futures.Future()
    proxy.worker_futures = [fut]

    if phase == "fallback":
        with pytest.raises(TimeoutError):
            proxy.shutdown()
        fut.set_exception(KeyboardInterrupt("worker interrupted"))
        monkeypatch.setattr(
            concurrent.futures, "wait", Mock(side_effect=TimeoutError("wait alarm"))
        )
    else:
        fut.set_exception(KeyboardInterrupt("worker interrupted"))
        orig_exception = fut.exception
        calls = 0

        def _flaky_exception(timeout: float | None = None) -> BaseException | None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise TimeoutError("read alarm")
            return orig_exception(timeout=timeout)

        monkeypatch.setattr(fut, "exception", _flaky_exception)

    with pytest.raises(KeyboardInterrupt, match="worker interrupted"):
        proxy.shutdown()


def test_failed_init_fallback_kill_interrupt_and_bounded_close_retry_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback kill interrupt still releases Ray resources, and bounded close overruns register strong exit retry."""
    import concurrent.futures

    fake_atexit = SimpleNamespace(register=Mock(), unregister=Mock())

    # 1. Ray failed-init: collective error -> fallback _kill_workers raises KeyboardInterrupt ->
    #    placement group, Ray cluster, and RPC client are still cleaned up.
    ray = _FakeRay()
    setattr(ray, "init", Mock())
    ray.is_initialized = lambda: True
    ray.util = SimpleNamespace(
        remove_placement_group=Mock(),
        get_node_ip_address=Mock(return_value="127.0.0.1"),
    )
    ray.shutdown = Mock()
    ray.kill = Mock(side_effect=KeyboardInterrupt("fallback kill interrupted"))

    class _FakeBase:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._shutdown_event = threading.Event()
            self.shutdown_event = self._shutdown_event

    init_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/ray_executor.py",
        "RayExecutor",
        {
            "__init__",
            "_kill_workers",
            "shutdown_complete",
            "_unregister_atexit_if_clean",
            "shutdown",
            "_shutdown_workers_collectively",
            "_cleanup_ray_resources",
        },
        {
            "RpcExecutorMixin": _RpcExecutorMixin,
            "_FakeBase": _FakeBase,
            "Dict": dict,
            "Optional": object,
            "PostprocWorkerConfig": object,
            "atexit": fake_atexit,
            "os": __import__("os"),
            "ray": ray,
            "threading": threading,
            "time": __import__("time"),
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger": SimpleNamespace(warning=Mock(), error=Mock(), debug=Mock(), info=Mock()),
            "logger_debug": lambda *a, **k: None,
        },
        bases=("RpcExecutorMixin", "_FakeBase"),
    )
    init_cls._wait_for_cluster_resource_release = lambda self, timeout=30.0: None
    close_mock = Mock()
    w0 = _RayWorker([_Ref([RuntimeError("collective shutdown failed")])])

    def _fake_init_rpc(self):
        self.hmac_key = b"k"
        self.rpc_addr = "ipc://fake"
        self.rpc_client = SimpleNamespace(
            close=Mock(
                side_effect=lambda: (
                    close_mock(),
                    setattr(self.rpc_client, "_closed", True),
                )
            ),
            _closed=False,
        )

    def _fake_init_workers(self):
        self.workers = [w0]
        self.placement_group = object()

    init_cls.init_rpc_executor = _fake_init_rpc
    init_cls.init_workers_sync = _fake_init_workers
    init_cls.setup_engine_remote = Mock(side_effect=RuntimeError("setup failed"))
    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RAY_DEDUP_LOGS", "0")
    monkeypatch.setenv("TLLM_RAY_FORCE_LOCAL_CLUSTER", "1")

    with pytest.raises(KeyboardInterrupt, match="fallback kill interrupted"):
        init_cls({"llm_args": _llm_args(True)}, 1, object(), True)
    ray.util.remove_placement_group.assert_called_once()
    ray.shutdown.assert_called_once()
    close_mock.assert_called_once()

    # 2. Collective RPC failed-init with bounded close overrun sets _shutdown_event and retries only close().
    proxy = _rpc_proxy(per_layer_dynamic=True)
    proxy._owns_mpi_session = False
    proxy.mpi_session = SimpleNamespace(release_exit_joins=Mock())
    fut: concurrent.futures.Future = concurrent.futures.Future()
    fut.set_result(None)
    proxy.worker_futures = [fut]
    proxy.shutdown_remote = Mock(side_effect=TimeoutError("rank offline"))
    close_calls = 0

    def _bounded_close() -> None:
        nonlocal close_calls
        close_calls += 1
        if close_calls >= 2:
            proxy.rpc_client._closed = True

    proxy.rpc_client = SimpleNamespace(close=_bounded_close, _closed=False)
    registered: list[object] = []
    monkeypatch.setattr(
        proxy._finalize_failed_init_cleanup.__globals__["atexit"],
        "register",
        registered.append,
    )
    monkeypatch.setattr(
        proxy._finalize_failed_init_cleanup.__globals__["atexit"],
        "unregister",
        lambda *_a, **_k: None,
    )
    cleanup_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        "GenerationExecutorRpcProxy",
        {"_cleanup_failed_init"},
        {"atexit": proxy._finalize_failed_init_cleanup.__globals__["atexit"], "logger": Mock()},
    )
    cleanup_cls._cleanup_failed_init(proxy)
    assert proxy._shutdown_event.is_set() is True
    assert proxy._rpc_client_close_pending is True
    assert registered == [proxy.shutdown]
    proxy.shutdown()
    assert proxy.shutdown_remote.call_count == 1
    assert close_calls == 2
    assert proxy.shutdown_complete is True

    # 3. Owned RPC failed-init where shutdown() returns normally with bounded close overrun registers strong retry.
    proxy_owned = _rpc_proxy(per_layer_dynamic=False)
    proxy_owned._owns_mpi_session = True
    proxy_owned.mpi_session = SimpleNamespace(shutdown=Mock())
    proxy_owned.worker_futures = []
    proxy_owned.shutdown_remote = Mock()
    proxy_owned.rpc_client = SimpleNamespace(close=Mock(), _closed=False)
    registered.clear()
    cleanup_cls._cleanup_failed_init(proxy_owned)
    assert proxy_owned._rpc_client_close_pending is True
    assert registered == [proxy_owned.shutdown]

    # 4. Shared RPC failed-init finalizer retains strong retry for _main_loop_join_pending
    #    and does not double-close an already-closed rpc_client.
    proxy_loop = _rpc_proxy(per_layer_dynamic=False)
    proxy_loop._owns_mpi_session = False
    proxy_loop.mpi_session = SimpleNamespace(release_exit_joins=Mock())
    proxy_loop.worker_futures = []
    proxy_loop.shutdown_remote = Mock(side_effect=RuntimeError("remote boom"))
    proxy_loop.rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    proxy_loop.main_loop_thread = SimpleNamespace(join=Mock(), is_alive=lambda: True)
    registered.clear()
    cleanup_cls._cleanup_failed_init(proxy_loop)
    assert proxy_loop._main_loop_join_pending is True
    assert proxy_loop.shutdown_complete is False
    assert proxy_loop.rpc_client.close.call_count == 1
    assert registered == [proxy_loop.shutdown]

    # 5. Owned RPC failed-init KeyboardInterrupt during client close registers strong retry and propagates.
    proxy_ki = _rpc_proxy(per_layer_dynamic=False)
    proxy_ki._owns_mpi_session = True
    proxy_ki.mpi_session = SimpleNamespace(shutdown=Mock())
    proxy_ki.worker_futures = []
    proxy_ki.shutdown_remote = Mock()
    proxy_ki.rpc_client = SimpleNamespace(
        close=Mock(side_effect=KeyboardInterrupt("close interrupted")),
        _closed=False,
    )
    registered.clear()
    with pytest.raises(KeyboardInterrupt, match="close interrupted"):
        cleanup_cls._cleanup_failed_init(proxy_ki)
    assert proxy_ki._rpc_client_close_pending is True
    assert proxy_ki.shutdown_complete is False
    assert registered == [proxy_ki.shutdown]

    # 6. Pre-launch / partial launch_workers() failure:
    #    - owned pre-launch: graceful session.shutdown()
    #    - owned partial launch: non-blocking abandon() via _abandon_mpi_session()
    #    - shared pre-launch: detach without touching external pool
    #    - shared partial launch: release_exit_joins() without blocking on collective shutdown_remote()
    for owned_case, launch_started in [(True, False), (True, True), (False, False), (False, True)]:
        proxy_pre = _rpc_proxy(per_layer_dynamic=True)
        proxy_pre._owns_mpi_session = owned_case
        session_mock = SimpleNamespace(
            shutdown=Mock(),
            abandon=Mock(),
            release_exit_joins=Mock(),
        )
        proxy_pre.mpi_session = session_mock
        proxy_pre.worker_futures = []
        proxy_pre.shutdown_remote = Mock(side_effect=AssertionError("must not call remote"))
        proxy_pre.rpc_client = SimpleNamespace(
            close=Mock(side_effect=lambda p=proxy_pre: setattr(p.rpc_client, "_closed", True)),
            _closed=False,
        )
        registered.clear()
        cleanup_cls._cleanup_failed_init(
            proxy_pre,
            workers_launched=False,
            launch_workers_started=launch_started,
        )
        assert proxy_pre.shutdown_remote.call_count == 0
        assert proxy_pre.rpc_client.close.call_count == 1
        assert proxy_pre.mpi_session is None
        assert proxy_pre.shutdown_complete is True
        assert registered == []
        if owned_case and not launch_started:
            session_mock.shutdown.assert_called_once_with()
            session_mock.abandon.assert_not_called()
        elif owned_case and launch_started:
            session_mock.shutdown.assert_not_called()
            session_mock.abandon.assert_called_once_with()
        elif launch_started:
            session_mock.release_exit_joins.assert_called_once()
        else:
            session_mock.release_exit_joins.assert_not_called()

    # 7. Ray failed-init fallback resource cleanup KeyboardInterrupt still closes rpc_client
    #    and registers strong atexit retry for pending Ray resource cleanup.
    ray2 = _FakeRay()
    setattr(ray2, "init", Mock())
    ray2.is_initialized = lambda: True
    ray2.util = SimpleNamespace(
        remove_placement_group=Mock(side_effect=KeyboardInterrupt("pg interrupt")),
        get_node_ip_address=lambda: "127.0.0.1",
    )
    setattr(ray2, "shutdown", Mock())
    ray2.kill = Mock()
    fake_atexit2 = SimpleNamespace(register=Mock(), unregister=Mock())
    created2: list[object] = []

    class _FakeBase2:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    init_cls2 = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/ray_executor.py",
        "RayExecutor",
        {
            "__init__",
            "shutdown",
            "shutdown_complete",
            "_unregister_atexit_if_clean",
            "_shutdown_workers_collectively",
            "_kill_workers",
            "_cleanup_ray_resources",
            "_wait_for_cluster_resource_release",
        },
        {
            "RpcExecutorMixin": _RpcExecutorMixin,
            "_FakeBase": _FakeBase2,
            "Dict": dict,
            "Optional": object,
            "PostprocWorkerConfig": object,
            "atexit": fake_atexit2,
            "os": __import__("os"),
            "ray": ray2,
            "threading": threading,
            "time": __import__("time"),
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger_debug": lambda *a, **k: None,
            "logger": SimpleNamespace(
                info=lambda *a, **k: None,
                warning=lambda *a, **k: None,
                debug=lambda *a, **k: None,
                error=lambda *a, **k: None,
            ),
        },
        bases=("RpcExecutorMixin", "_FakeBase"),
    )

    def _init_rpc2(self) -> None:
        self.hmac_key = b"k"
        self.rpc_addr = "inproc://test2"
        self._shutdown_event = threading.Event()
        self.rpc_client = SimpleNamespace(
            close=Mock(side_effect=lambda: setattr(self.rpc_client, "_closed", True)),
            _closed=False,
        )
        self.main_loop = None
        self.main_loop_task_obj = None
        self.main_loop_thread = None

    def _init_workers2(self) -> None:
        created2.append(self)
        self.placement_group = object()
        self.workers = [_RayWorker([_Ref([RuntimeError("collective boom")])])]

    setattr(init_cls2, "init_rpc_executor", _init_rpc2)
    setattr(init_cls2, "init_workers_sync", _init_workers2)
    setattr(init_cls2, "setup_engine_remote", Mock(side_effect=RuntimeError("init boom")))
    setattr(init_cls2, "setup_mainloop", Mock())

    with pytest.raises(KeyboardInterrupt, match="pg interrupt"):
        init_cls2({"llm_args": _llm_args(True)}, 1, object(), True)

    inst2 = created2[0]
    assert getattr(inst2, "_ray_resources_cleanup_pending") is True
    assert getattr(inst2, "rpc_client").close.call_count == 1
    assert getattr(inst2, "shutdown_complete") is False
    fake_atexit2.register.assert_called_once_with(getattr(inst2, "shutdown"))

    # 8. Owned collective RPC failed-init where shutdown_remote() fails falls back to
    #    non-blocking _abandon_mpi_session() + rpc_client.close() so exit never hangs on MPI joins.
    proxy_owned_coll = _rpc_proxy(per_layer_dynamic=True)
    proxy_owned_coll._owns_mpi_session = True
    owned_session = SimpleNamespace(shutdown=Mock(), abandon=Mock())
    proxy_owned_coll.mpi_session = owned_session
    proxy_owned_coll.worker_futures = []
    proxy_owned_coll.shutdown_remote = Mock(side_effect=TimeoutError("rank 0 unreachable"))
    proxy_owned_coll.rpc_client = SimpleNamespace(
        close=Mock(side_effect=lambda: setattr(proxy_owned_coll.rpc_client, "_closed", True)),
        _closed=False,
    )
    registered.clear()
    cleanup_cls._cleanup_failed_init(proxy_owned_coll)
    owned_session.abandon.assert_called_once_with()
    owned_session.shutdown.assert_not_called()
    assert proxy_owned_coll.rpc_client.close.call_count == 1
    assert proxy_owned_coll.mpi_session is None
    assert proxy_owned_coll.shutdown_complete is True
    assert registered == []

    # 9. Interrupted owned MPI abandon() during failed-init registers early threading._register_atexit
    #    hook (so exit never hangs before atexit runs), and clean retry releases the hook holder.
    proxy_owned_ki = _rpc_proxy(per_layer_dynamic=True)
    proxy_owned_ki._owns_mpi_session = True
    abandon_calls = 0

    def _flaky_abandon() -> None:
        nonlocal abandon_calls
        abandon_calls += 1
        if abandon_calls == 1:
            raise KeyboardInterrupt("abandon interrupted")

    owned_ki_session = SimpleNamespace(shutdown=Mock(), abandon=_flaky_abandon)
    proxy_owned_ki.mpi_session = owned_ki_session
    proxy_owned_ki.worker_futures = []
    proxy_owned_ki.shutdown_remote = Mock(side_effect=TimeoutError("rank 0 unreachable"))
    proxy_owned_ki.rpc_client = SimpleNamespace(
        close=Mock(side_effect=lambda: setattr(proxy_owned_ki.rpc_client, "_closed", True)),
        _closed=False,
    )
    early_hooks: list[object] = []
    monkeypatch.setattr(threading, "_register_atexit", early_hooks.append)
    registered.clear()
    with pytest.raises(KeyboardInterrupt, match="abandon interrupted"):
        cleanup_cls._cleanup_failed_init(proxy_owned_ki)
    assert proxy_owned_ki._mpi_session_abandon_pending is True
    assert proxy_owned_ki.mpi_session is owned_ki_session
    assert len(early_hooks) == 1
    assert registered == [proxy_owned_ki.shutdown]
    # Simulate early threading._shutdown() hook firing before mpi4py's manager thread join.
    early_hook = early_hooks[0]
    assert callable(early_hook)
    early_hook()
    assert abandon_calls == 2
    assert proxy_owned_ki.mpi_session is None
    assert proxy_owned_ki.shutdown_complete is True
    proxy_owned_ki._release_exit_hooks_if_clean()
    assert getattr(proxy_owned_ki, "_owned_mpi_exit_holder", None) is None


def test_supervised_frontend_shutdown_retries_deferred_result_queue_after_exit_close_error() -> (
    None
):
    import contextlib
    import errno
    from typing import Any, Optional

    proxy_src = _ROOT / "tensorrt_llm/llmapi/engine_client/proxy.py"
    ns: dict[str, Any] = {
        "Optional": Optional,
        "contextlib": contextlib,
        "threading": threading,
        "EngineDeadError": RuntimeError,
        "_RequestSendTimeoutError": TimeoutError,
        "_unique_results": lambda vals: list({id(r): r for r in list(vals)}.values()),
        "logger": SimpleNamespace(
            debug=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
        ),
    }
    _extract_class(
        proxy_src,
        "GenerationExecutorProxy",
        {
            "_get_shutdown_lock",
            "_get_admission_lock",
            "_get_request_send_lock",
            "_mark_shutdown_sentinel_dispatched",
            "_close_request_lane",
            "_close_rpc_client",
            "_close_result_queue_if_ready",
            "_on_dispatch_thread_exit",
            "shutdown_complete",
        },
        ns,
    )
    front_cls = _extract_class(
        proxy_src,
        "GenerationExecutorFrontendProxy",
        {"shutdown", "_shutdown_locked"},
        ns,
        bases=("GenerationExecutorProxy",),
    )

    result_close_calls = 0

    def _flaky_result_close() -> None:
        nonlocal result_close_calls
        result_close_calls += 1
        if result_close_calls == 1:
            raise OSError(errno.EIO, "deferred result queue close failed")

    req_queue = SimpleNamespace(close=Mock())
    rpc_client = SimpleNamespace(close=Mock(), _closed=True)
    monitor = SimpleNamespace(close=Mock())
    result_queue = SimpleNamespace(
        close=Mock(side_effect=_flaky_result_close),
        abandon_on_del=Mock(),
    )
    pre_shutdown_calls = 0

    class _FrontendDouble(front_cls):
        def __init__(self) -> None:
            self._is_supervised = True
            self._shutdown_complete = False
            self._shutdown_lock = threading.RLock()
            self._admission_lock = threading.RLock()
            self._request_send_lock = threading.RLock()
            self._thinking_lock = threading.Lock()
            self.doing_shutdown = False
            self._request_transport_closed = False
            self._shutdown_sentinel_pending = False
            self._request_queue_closed = False
            self._request_sender = None
            self._dispatcher_exited = False
            self._result_queue_close_state = "none"
            self._result_queue_close_deferred = False
            self.dispatch_result_thread = None
            self._results = {}
            self._thinking_requests = {}
            self._error_queue = None
            self._worker_confirmed_dead = False
            self.request_queue = req_queue
            self.rpc_client = rpc_client
            self._worker_process_monitor = monitor
            self.result_queue = result_queue
            self._frontend_services_closed = 0

        def pre_shutdown(self) -> None:
            nonlocal pre_shutdown_calls
            if self.doing_shutdown:
                return
            self.doing_shutdown = True
            pre_shutdown_calls += 1

        def _stop_dispatch_thread(self, *, drain: bool) -> bool:
            assert drain is False
            return self._dispatcher_exited

        def _finish_pending_requests(self) -> None:
            pass

        def _close_frontend_services(self, error: Any = None) -> None:
            self._frontend_services_closed += 1

        def _sentinel_retry_required(self) -> bool:
            return False

        def _close_request_sender(self, *, deadline_override: Any = None) -> bool:
            return True

        def _abandon_request_queue_if_sender_alive(self) -> bool:
            return False

        def _check_supervised_engine_dead_marker(self) -> None:
            pass

        def _reset_proxy_wire_state(self, *, unlink_pending_shm: bool = True) -> None:
            pass

    proxy = _FrontendDouble()
    proxy.shutdown()
    assert proxy.shutdown_complete is False
    assert proxy._result_queue_close_state == "pending"
    assert proxy._result_queue_close_deferred is True
    assert pre_shutdown_calls == 1
    result_queue.close.assert_not_called()
    result_queue.abandon_on_del.assert_called_once()
    req_queue.close.assert_called_once()
    rpc_client.close.assert_called_once()
    monitor.close.assert_called_once()

    with pytest.raises(OSError) as exc_info:
        proxy._on_dispatch_thread_exit()
    assert exc_info.value.errno == errno.EIO
    assert result_close_calls == 1
    assert proxy._dispatcher_exited is True
    assert proxy._result_queue_close_state == "pending"
    assert proxy._result_queue_close_deferred is True
    assert proxy.shutdown_complete is False

    proxy.shutdown()
    assert result_close_calls == 2
    assert proxy._result_queue_close_state == "closed"
    assert proxy._result_queue_close_deferred is False
    assert proxy.shutdown_complete is True
    assert pre_shutdown_calls == 1
    req_queue.close.assert_called_once()
    rpc_client.close.assert_called_once()
    monitor.close.assert_called_once()

    # Subsequent shutdown is a no-op once all lanes completed.
    proxy.shutdown()
    assert result_close_calls == 2
    req_queue.close.assert_called_once()
    rpc_client.close.assert_called_once()
    monitor.close.assert_called_once()
