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
        "_get_shutdown_lock",
        "_close_rpc_client",
        "_get_admission_lock",
        "_close_request_admission",
    },
    {
        "threading": threading,
        "Any": object,
        "_SyncQueue": _FakeSyncQueue,
        "ErrorResponse": _FakeErrorResponse,
        "logger": SimpleNamespace(warning=lambda *args, **kwargs: None),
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
            "_uses_collective_shutdown",
            "shutdown_remote",
            "_is_worker_process_gone",
            "_is_mpi_worker_world_dead",
            "_abandon_mpi_session",
            "_register_shared_pool_exit_hook",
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
    'Callable': Callable, 'List': List, 'Tuple': Tuple, 'Optional': Optional,
    '_SESSION_SYNC_INIT_LOCK': threading.Lock(),
    'logger': SimpleNamespace(debug=lambda *a, **k: None, info=lambda *a, **k: None),
}}
load_defs('tensorrt_llm/executor/mpi_session.py', {{
    '_abandon_mpi_thread', '_abandon_mpi_pool_threads',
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
ptree = ast.parse((root / 'tensorrt_llm/llmapi/engine_client/rpc_proxy.py').read_text())
pcls = next(n for n in ptree.body if isinstance(n, ast.ClassDef) and n.name == 'GenerationExecutorRpcProxy')
pcls.bases = []
keep = {{
    '_uses_collective_shutdown', 'shutdown_remote', '_is_worker_process_gone',
    '_is_mpi_worker_world_dead', '_abandon_mpi_session', '_register_shared_pool_exit_hook',
    '_release_exit_hooks_if_clean', '_release_shared_pool_at_exit', '_wait_for_worker_futures',
    'shutdown', '_shutdown_collective', '_shutdown_rank_local',
}}
pcls.body = [n for n in pcls.body if isinstance(n, ast.FunctionDef) and n.name in keep]
exec(compile(ast.Module(body=[pcls], type_ignores=[]), 'rpc_proxy.py', 'exec'), pns)
Proxy = pns['GenerationExecutorRpcProxy']
Proxy._COLLECTIVE_SHUTDOWN_TIMEOUT_S = 300.0
Proxy._RANK_LOCAL_SHUTDOWN_TIMEOUT_S = 30.0
Proxy._WORKER_SHUTDOWN_TIMEOUT_S = 0.02

# Simulate mpi4py.futures._core.THREADS_QUEUES + its threading._register_atexit join_threads hook.
fake_core = SimpleNamespace(THREADS_QUEUES={{}})
sys.modules['mpi4py.futures._core'] = fake_core

mgr_started = threading.Event()
mgr_stop = threading.Event()
mgr_thread = threading.Thread(
    target=lambda: (mgr_started.set(), mgr_stop.wait()),
    daemon=False,
    name='fake-mpi-pool-manager',
)
mgr_thread.start()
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
            "_abandon_mpi_session",
            "_register_shared_pool_exit_hook",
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
        "pickle": pickle,
        "sys": sys,
        "threading": threading,
        "time": time,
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
