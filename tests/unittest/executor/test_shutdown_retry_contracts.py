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
from typing import Any, Optional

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


_uses_collective_shutdown = _extract_function(
    _ROOT / "tensorrt_llm/executor/_load_balance_env.py",
    "uses_collective_shutdown",
    {"Any": object},
)


def _llm_args(per_layer_dynamic=True, mode=None, **fields):
    if mode is None and per_layer_dynamic:
        mode = "per_layer_dynamic"
    load_balancer = SimpleNamespace(mode=mode) if mode is not None else None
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


def test_collective_shutdown_negotiated_for_csa2_peer_offload_without_eplb(monkeypatch):
    # Static uses_collective_shutdown() stays deterministic (EPLB only) and ignores rank-local env
    # vars and raw sparse_attention_config so proxy and workers can never disagree on protocol.
    monkeypatch.setenv("TRTLLM_CSA2_PEER_OFFLOAD_V2", "1")
    args_no_sparse = _llm_args(
        per_layer_dynamic=False,
        sparse_attention_config=None,
        tensor_parallel_size=2,
        enable_attention_dp=True,
    )
    args_csa2 = _llm_args(
        per_layer_dynamic=False,
        sparse_attention_config=SimpleNamespace(
            algorithm="csa2", get_kv_cache_offload_config=lambda: None
        ),
        tensor_parallel_size=2,
        enable_attention_dp=True,
        max_num_tokens=4096,
    )
    assert not _uses_collective_shutdown(args_no_sparse)
    assert not _uses_collective_shutdown(args_csa2)

    # 1) BaseWorker + RpcWorker derive collective shutdown from the constructed engine's
    #    uses_collective_shutdown capability (covering auto-populated CSA2 where
    #    llm_args.sparse_attention_config is None AND declined negotiation where
    #    _peer_offload_session is None) without issuing a post-setup MPI allgather.
    class _FakeBase:
        def _engine_uses_collective_shutdown(self) -> bool:
            raise NotImplementedError

        def setup_engine(self):
            self._setup_failed = False
            self._collective_shutdown = self._engine_uses_collective_shutdown()
            return self._collective_shutdown

    base_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/base_worker.py",
        "BaseWorker",
        {
            "_engine_uses_collective_shutdown",
            "_should_use_collective_shutdown",
            "_quarantine_failed_setup_engine",
        },
        {"uses_collective_shutdown": _uses_collective_shutdown, "_FakeBase": _FakeBase},
        bases=("_FakeBase",),
    )
    comm_calls: list[str] = []
    fake_comm = SimpleNamespace(
        Get_size=lambda: 2,
        barrier=lambda: comm_calls.append("barrier"),
        allgather=lambda _v: (_ for _ in ()).throw(
            AssertionError("setup_engine must not run post-start MPI allgather")
        ),
    )
    rpc_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/rpc_worker.py",
        "RpcWorker",
        {"setup_engine", "shutdown"},
        {
            "mpi_comm": lambda: fake_comm,
            "mpi_rank": lambda: 0,
            "logger_debug": lambda *_a, **_kw: None,
            "_BaseWorker": base_cls,
            "Optional": Optional,
        },
        bases=("_BaseWorker",),
    )
    rpc_w = rpc_cls()
    rpc_w.llm_args = args_no_sparse
    rpc_w.engine = SimpleNamespace(uses_collective_shutdown=True, _peer_offload_session=object())
    agreed_on = rpc_w.setup_engine()
    assert agreed_on is True
    assert rpc_w._collective_shutdown is True and rpc_w._rpc_collective_shutdown is True
    assert comm_calls == ["barrier"]

    rpc_w.llm_args = args_csa2
    rpc_w.engine = SimpleNamespace(uses_collective_shutdown=False, _peer_offload_session=None)
    agreed_off = rpc_w.setup_engine()
    assert agreed_off is False
    assert rpc_w._collective_shutdown is False and rpc_w._rpc_collective_shutdown is False

    # 1b) Early or post-create setup failure on BaseWorker / RpcWorker propagates the original
    #     error immediately without entering a mismatched allgather, quarantines any peer session,
    #     and forces subsequent shutdown() to skip collective allgather/terminal_cleanup.
    quarantined: list[bool] = []

    class _FailingBase:
        def _quarantine_failed_setup_engine(self) -> None:
            raise NotImplementedError

        def setup_engine(self):
            self._setup_failed = True
            self._collective_shutdown = False
            self._quarantine_failed_setup_engine()
            raise RuntimeError("tail lora failure")

    fail_base_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/base_worker.py",
        "BaseWorker",
        {
            "_engine_uses_collective_shutdown",
            "_should_use_collective_shutdown",
            "_quarantine_failed_setup_engine",
        },
        {"uses_collective_shutdown": _uses_collective_shutdown, "_FailingBase": _FailingBase},
        bases=("_FailingBase",),
    )
    rpc_fail_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/rpc_worker.py",
        "RpcWorker",
        {"setup_engine", "shutdown"},
        {
            "mpi_comm": lambda: fake_comm,
            "mpi_rank": lambda: 0,
            "logger_debug": lambda *_a, **_kw: None,
            "_BaseWorker": fail_base_cls,
            "Optional": Optional,
        },
        bases=("_BaseWorker",),
    )
    rpc_wf = rpc_fail_cls()
    rpc_wf.llm_args = args_no_sparse
    rpc_wf.shutdown_event = threading.Event()
    rpc_wf.engine = SimpleNamespace(
        _peer_offload_session=SimpleNamespace(quarantine=lambda: quarantined.append(True))
    )
    with pytest.raises(RuntimeError, match="tail lora failure"):
        rpc_wf.setup_engine()
    assert quarantined == [True]
    assert rpc_wf.engine._peer_offload_session is None
    assert rpc_wf._setup_failed is True
    assert rpc_wf._collective_shutdown is False and rpc_wf._rpc_collective_shutdown is False
    # Subsequent shutdown on a failed-setup RpcWorker must NOT enter mpi_comm().allgather().
    rpc_wf.shutdown()
    assert rpc_wf.shutdown_event.is_set()

    # 2) GenerationExecutorRpcProxy records the startup-agreed bool from setup_engine_remote().
    proxy_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        "GenerationExecutorRpcProxy",
        {
            "_check_setup_worker_error",
            "setup_engine_remote",
            "_uses_collective_shutdown",
            "shutdown_remote",
            "shutdown",
            "_shutdown_failed_setup",
        },
        {
            "Optional": Optional,
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger_debug": lambda *_a, **_kw: None,
            "logger": SimpleNamespace(warning=lambda *_a, **_kw: None),
            "threading": threading,
        },
    )
    proxy = proxy_cls()
    proxy.worker_kwargs = {"llm_args": args_no_sparse}
    proxy.rpc_client = SimpleNamespace(
        setup_engine=lambda: SimpleNamespace(remote=lambda need_response=True: True)
    )
    assert proxy._uses_collective_shutdown() is False
    assert proxy.setup_engine_remote() is True
    assert proxy._uses_collective_shutdown() is True

    # 3) RayGPUWorker returns its constructed engine capability without running a post-start
    #    torch.distributed.all_gather_object (which would race with executor idle broadcasts),
    #    uses engine capability / _peer_offload_session fallback if _collective_shutdown is None,
    #    and RayExecutor records the bool list.
    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        get_world_size=lambda: 2,
        barrier=lambda: None,
        all_gather_object=lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("RayGPUWorker.setup_engine must not race an object allgather")
        ),
    )
    ray_w_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/ray/gpu_worker.py",
        "RayGPUWorker",
        {"setup_engine", "shutdown"},
        {
            "Any": Any,
            "Optional": Optional,
            "uses_collective_shutdown": _uses_collective_shutdown,
            "torch": SimpleNamespace(
                distributed=fake_dist, cuda=SimpleNamespace(empty_cache=lambda: None)
            ),
            "logger": SimpleNamespace(debug=lambda *_a, **_kw: None, info=lambda *_a, **_kw: None),
            "logger_debug": lambda *_a, **_kw: None,
            "gc": SimpleNamespace(collect=lambda: None),
            "sys": sys,
            "_MEGA_MOE_DEEPGEMM_MODULE": "missing_ray_megamoe",
            "_BaseWorker": base_cls,
        },
        bases=("_BaseWorker",),
    )
    ray_w = ray_w_cls()
    ray_w.llm_args = args_no_sparse
    ray_w.engine = SimpleNamespace(uses_collective_shutdown=True, _peer_offload_session=object())
    assert ray_w.setup_engine() is True
    assert ray_w._collective_shutdown is True

    # Shutdown fallback when _collective_shutdown is None must still route a session-owning
    # RayGPUWorker through collective teardown instead of rank-local.
    rank_local_called: list[bool] = []
    terminal_called: list[bool] = []
    ray_w_fb = ray_w_cls()
    ray_w_fb.doing_shutdown = False
    ray_w_fb._collective_shutdown = None
    ray_w_fb.rank = 0
    ray_w_fb.global_rank = 0
    ray_w_fb.rpc_server = None
    ray_w_fb.llm_args = args_no_sparse
    ray_w_fb._shutdown_rank_local = lambda: rank_local_called.append(True)
    ray_w_fb._handle_background_error = lambda: None
    ray_w_fb.engine = SimpleNamespace(
        _peer_offload_session=object(),
        shutdown_all_ranks=True,
        can_enqueue_requests=lambda: False,
        shutdown=lambda: None,
        terminal_cleanup=lambda *, local_safe: terminal_called.append(local_safe),
    )
    ray_w_fb.shutdown()
    assert not rank_local_called
    assert terminal_called == [True]

    ray_exec_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/ray_executor.py",
        "RayExecutor",
        {"_record_collective_shutdown", "setup_engine_remote", "shutdown"},
        {
            "Any": Any,
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger_debug": lambda *_a, **_kw: None,
            "logger": SimpleNamespace(warning=lambda *_a, **_kw: None),
            "ray": SimpleNamespace(get=lambda refs, **_kw: refs, kill=lambda *_a, **_kw: None),
        },
    )
    ray_exec = ray_exec_cls()
    ray_exec.worker_kwargs = {"llm_args": args_no_sparse}
    ray_exec._shutdown_event = threading.Event()
    ray_exec.main_loop = None
    ray_exec.main_loop_task_obj = None
    ray_exec.rpc_client = SimpleNamespace(close=lambda: None)
    ray_exec.placement_group = None
    ray_exec.bundle_indices = None
    ray_exec.has_start_local_cluser = False
    ray_exec._wait_for_cluster_resource_release = lambda timeout: None
    ray_exec.collective_rpc = lambda _m, non_block=False: [True, True]
    assert ray_exec.setup_engine_remote() == [True, True]
    assert ray_exec._collective_shutdown is True
    collective_called: list[bool] = []
    ray_exec.workers = []
    ray_exec._shutdown_workers_collectively = lambda: collective_called.append(True)
    ray_exec.shutdown()
    assert collective_called == [True]


def test_failed_setup_after_peer_offload_aborts_cleanly_across_rpc_and_ray():
    import concurrent.futures

    # 1) RPC proxy: setup error (even when static EPLB would return True) disables collective
    #    shutdown, skips shutdown/commit RPCs, and calls shutdown_abort on owned MPI sessions
    #    or release_exit_joins on externally owned pools.
    proxy_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        "GenerationExecutorRpcProxy",
        {
            "_check_setup_worker_error",
            "setup_engine_remote",
            "_uses_collective_shutdown",
            "shutdown_remote",
            "shutdown",
            "_shutdown_failed_setup",
        },
        {
            "Optional": Optional,
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger_debug": lambda *_a, **_kw: None,
            "logger": SimpleNamespace(warning=lambda *_a, **_kw: None),
            "threading": threading,
        },
    )
    eplb_args = _llm_args(per_layer_dynamic=True)

    # 1a) Rank-0 RPC setup failure on an owned MPI session.
    rpc_calls: list[str] = []
    aborted: list[str] = []
    proxy_owned = proxy_cls()
    proxy_owned.worker_kwargs = {"llm_args": eplb_args}
    proxy_owned._shutdown_event = threading.Event()
    proxy_owned._owns_mpi_session = True
    proxy_owned.mpi_session = SimpleNamespace(
        shutdown_abort=lambda *, reason=None: aborted.append(str(reason)),
    )
    proxy_owned.rpc_client = SimpleNamespace(
        setup_engine=lambda: SimpleNamespace(
            remote=lambda need_response=True: (_ for _ in ()).throw(
                RuntimeError("setup failed after peer offload")
            )
        ),
        shutdown=lambda: rpc_calls.append("shutdown"),
        commit_shutdown=lambda: rpc_calls.append("commit"),
        close=lambda: rpc_calls.append("close"),
    )
    with pytest.raises(RuntimeError, match="setup failed after peer offload"):
        proxy_owned.setup_engine_remote()
    assert proxy_owned._setup_failed is True
    assert proxy_owned._uses_collective_shutdown() is False
    proxy_owned.shutdown()
    assert aborted == ["RPC worker setup_engine failed"]
    assert rpc_calls == ["close"] and proxy_owned.mpi_session is None

    # 1b) Follower worker_future fails while rank-0 setup RPC is still pending on an externally
    #     owned pool -> original follower error propagates and pool is marked unusable via
    #     release_exit_joins() without sending shutdown RPCs or blocking on worker futures.
    released: list[bool] = []
    pending_setup: concurrent.futures.Future = concurrent.futures.Future()
    failed_follower: concurrent.futures.Future = concurrent.futures.Future()
    failed_follower.set_exception(RuntimeError("follower cuda set_device failed"))
    rpc_calls_ext: list[str] = []
    proxy_ext = proxy_cls()
    proxy_ext.worker_kwargs = {"llm_args": eplb_args}
    proxy_ext._shutdown_event = threading.Event()
    proxy_ext._owns_mpi_session = False
    proxy_ext.worker_futures = [failed_follower]
    proxy_ext.mpi_session = SimpleNamespace(release_exit_joins=lambda: released.append(True))
    proxy_ext.rpc_client = SimpleNamespace(
        setup_engine=lambda: SimpleNamespace(
            remote_future=lambda need_response=True: pending_setup
        ),
        shutdown=lambda: rpc_calls_ext.append("shutdown"),
        commit_shutdown=lambda: rpc_calls_ext.append("commit"),
        close=lambda: rpc_calls_ext.append("close"),
    )
    with pytest.raises(RuntimeError, match="follower cuda set_device failed"):
        proxy_ext.setup_engine_remote()
    assert proxy_ext._setup_failed is True
    proxy_ext.shutdown()
    assert released == [True]
    assert rpc_calls_ext == ["close"] and proxy_ext.mpi_session is None

    # 2) RayExecutor: setup_engine_remote failure skips worker.shutdown.remote() on all actors
    #    (preventing a surviving rank with a live engine from deadlocking in terminal_cleanup)
    #    and immediately kills every worker actor.
    ray_fake = _FakeRay()
    ray_exec_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/ray_executor.py",
        "RayExecutor",
        {"_record_collective_shutdown", "setup_engine_remote", "shutdown"},
        {
            "Any": Any,
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger_debug": lambda *_a, **_kw: None,
            "logger": SimpleNamespace(warning=lambda *_a, **_kw: None),
            "ray": ray_fake,
        },
    )
    ray_exec = ray_exec_cls()
    ray_exec.worker_kwargs = {"llm_args": eplb_args}
    ray_exec._shutdown_event = threading.Event()
    ray_exec.main_loop = None
    ray_exec.main_loop_task_obj = None
    ray_exec.rpc_client = SimpleNamespace(close=lambda: None)
    ray_exec.placement_group = None
    ray_exec.bundle_indices = None
    ray_exec.has_start_local_cluser = False
    ray_exec._wait_for_cluster_resource_release = lambda timeout: None
    w0_calls: list[str] = []
    w1_calls: list[str] = []
    w0 = SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: w0_calls.append("shutdown")))
    w1 = SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: w1_calls.append("shutdown")))
    ray_exec.workers = [w0, w1]
    ray_exec.collective_rpc = lambda _m, non_block=False: (_ for _ in ()).throw(
        RuntimeError("rank 1 setup failed")
    )
    with pytest.raises(RuntimeError, match="rank 1 setup failed"):
        ray_exec.setup_engine_remote()
    assert ray_exec._setup_failed is True and ray_exec._collective_shutdown is False
    ray_exec.shutdown()
    assert w0_calls == [] and w1_calls == []
    assert ray_fake.killed == [w0, w1]


def test_py_executor_uses_collective_shutdown_and_retained_quarantine_retry():
    py_cls = _extract_class(
        _ROOT / "tensorrt_llm/_torch/pyexecutor/py_executor.py",
        "PyExecutor",
        {"uses_collective_shutdown", "terminal_cleanup"},
        {"uses_collective_shutdown": _uses_collective_shutdown},
    )
    ex = py_cls()
    ex.llm_args = _llm_args(per_layer_dynamic=False)
    ex._peer_offload_session = None
    assert ex.uses_collective_shutdown is False
    ex._peer_offload_session = object()
    assert ex.uses_collective_shutdown is True
    ex._peer_offload_session = None
    ex.llm_args = _llm_args(per_layer_dynamic=True)
    assert ex.uses_collective_shutdown is True

    # If PeerOffload teardown fails and quarantines buffers for process lifetime, a later retry
    # of terminal_cleanup must NOT silently succeed and report full GPU capacity reclaimed.
    close_calls = [0]

    def _fail_close(*, collective_safe=True):
        close_calls[0] += 1
        raise RuntimeError("drain boom")

    ex_q = py_cls()
    ex_q._terminal_model_engines = ()
    ex_q._peer_offload_session = SimpleNamespace(
        mapping=SimpleNamespace(tp_rank=0, tp_size=2),
        close_collective=_fail_close,
    )
    fake_dist_mod = types.ModuleType("tensorrt_llm._torch.distributed.communicator")
    fake_dist_mod.Distributed = SimpleNamespace(
        get=lambda _m: SimpleNamespace(tp_allgather=lambda ok: [ok, ok])
    )
    prev_dist = sys.modules.get("tensorrt_llm._torch.distributed.communicator")
    sys.modules["tensorrt_llm._torch.distributed.communicator"] = fake_dist_mod
    try:
        with pytest.raises(RuntimeError, match="drain boom"):
            ex_q.terminal_cleanup(local_safe=True)
        assert close_calls == [1] and ex_q._peer_offload_session is None
        with pytest.raises(RuntimeError, match="retained for process lifetime"):
            ex_q.terminal_cleanup(local_safe=True)
        assert close_calls == [1]
    finally:
        if prev_dist is None:
            sys.modules.pop("tensorrt_llm._torch.distributed.communicator", None)
        else:
            sys.modules["tensorrt_llm._torch.distributed.communicator"] = prev_dist


def test_engine_runner_lifecycle_runs_terminal_and_local_cleanup():
    # Coordinated shutdown must invoke terminal_cleanup(local_safe=...) even if executor.shutdown()
    # raises, while constructor error rollback must guarantee local_cleanup() in finally.
    runner_cls = _extract_class(
        _ROOT / "tensorrt_llm/tools/layer_wise_benchmarks/engine_runner.py",
        "EngineRunner",
        {"shutdown"},
        {
            "Optional": Optional,
            "logger": SimpleNamespace(info=lambda *_a, **_kw: None),
        },
    )
    events_ok: list[object] = []
    r_ok = runner_cls()
    r_ok.release_batch = lambda: events_ok.append("release_batch")
    r_ok.executor = SimpleNamespace(
        shutdown_all_ranks=True,
        shutdown=lambda: events_ok.append("shutdown"),
        terminal_cleanup=lambda *, local_safe: events_ok.append(("terminal_cleanup", local_safe)),
    )
    r_ok.shutdown()
    assert events_ok == ["release_batch", "shutdown", ("terminal_cleanup", True)]

    events_fail: list[object] = []
    r_fail = runner_cls()
    r_fail.release_batch = lambda: events_fail.append("release_batch")
    r_fail.executor = SimpleNamespace(
        shutdown_all_ranks=True,
        shutdown=lambda: (
            events_fail.append("shutdown"),
            (_ for _ in ()).throw(RuntimeError("executor shutdown failed")),
        ),
        terminal_cleanup=lambda *, local_safe: events_fail.append(("terminal_cleanup", local_safe)),
    )
    with pytest.raises(RuntimeError, match="executor shutdown failed"):
        r_fail.shutdown()
    assert events_fail == ["release_batch", "shutdown", ("terminal_cleanup", False)]

    # Verify EngineRunner.__init__ error path runs local_cleanup() in finally.
    source = (_ROOT / "tensorrt_llm/tools/layer_wise_benchmarks/engine_runner.py").read_text()
    assert 'getattr(executor, "local_cleanup", None)' in source


def test_py_executor_local_cleanup_quarantines_peer_offload_session():
    cls = _extract_class(
        _ROOT / "tensorrt_llm/_torch/pyexecutor/py_executor.py",
        "PyExecutor",
        {"local_cleanup"},
        {},
    )
    closed: list[bool] = []
    released: list[bool] = []
    executor = cls()
    executor._peer_offload_session = SimpleNamespace(
        close_collective=lambda *, collective_safe=True: closed.append(collective_safe)
    )
    executor._terminal_model_engines = (object(),)
    executor.release_rank_local_caches = lambda: released.append(True)

    executor.local_cleanup()

    assert closed == [False]
    assert executor._peer_offload_session is None
    assert released == [True]
    assert executor._terminal_model_engines == ()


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
    cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/ray_executor.py",
        "RayExecutor",
        {"shutdown", "_shutdown_workers_collectively"},
        {
            "ray": ray,
            "uses_collective_shutdown": _uses_collective_shutdown,
            "time": __import__("time"),
            "logger": SimpleNamespace(
                warning=lambda *args, **kwargs: None, debug=lambda *args, **kwargs: None
            ),
            "logger_debug": lambda *args, **kwargs: None,
        },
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
    cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        "GenerationExecutorRpcProxy",
        {"_uses_collective_shutdown", "shutdown_remote", "shutdown", "_shutdown_rank_local"},
        {
            "uses_collective_shutdown": _uses_collective_shutdown,
            "logger_debug": lambda *args, **kwargs: None,
            "logger": SimpleNamespace(warning=lambda *args, **kwargs: None),
            "threading": threading,
        },
    )
    cls._COLLECTIVE_SHUTDOWN_TIMEOUT_S = 300.0
    proxy = cls()
    proxy.worker_kwargs = {"llm_args": _llm_args(per_layer_dynamic)}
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

    assert calls == [("cleanup", False, None)]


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
