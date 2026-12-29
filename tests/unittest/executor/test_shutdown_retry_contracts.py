# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only lifecycle contracts for retryable Ray and RPC shutdown."""

import ast
import gc
import queue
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

    # 1) Real BaseWorker.setup_engine() + RpcWorker.setup_engine() derive collective shutdown from
    #    the constructed engine's uses_collective_shutdown capability without issuing a post-setup
    #    MPI allgather, and handle both early and post-construction failures cleanly.
    base_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/base_worker.py",
        "BaseWorker",
        {
            "setup_engine",
            "_engine_uses_collective_shutdown",
            "_should_use_collective_shutdown",
            "_quarantine_failed_setup_engine",
        },
        {
            "uses_collective_shutdown": _uses_collective_shutdown,
            "Optional": Optional,
            "LoraManager": object,
        },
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
        {"setup_engine", "shutdown", "_complete_shutdown_commit", "_on_rpc_response_sent"},
        {
            "mpi_comm": lambda: fake_comm,
            "mpi_rank": lambda: 0,
            "logger_debug": lambda *_a, **_kw: None,
            "_BaseWorker": base_cls,
            "Optional": Optional,
            "Lock": threading.Lock,
        },
        bases=("_BaseWorker",),
    )

    def _make_worker_llm_args(base_args):
        return SimpleNamespace(
            backend=getattr(base_args, "backend", "pytorch"),
            moe_config=base_args.moe_config,
            sparse_attention_config=getattr(base_args, "sparse_attention_config", None),
            parallel_config=SimpleNamespace(to_mapping=lambda: SimpleNamespace(tp_size=2)),
            checkpoint_loader=None,
            checkpoint_format=None,
            mx_config=None,
            checkpoint_io_policy=None,
            load_format=None,
            is_partial_model_loading=False,
            max_seq_len=128,
            speculative_config=None,
        )

    def _make_rpc_worker(llm_args, *, lora_config=None, configure_fn=lambda: None):
        w = rpc_cls()
        w.llm_args = _make_worker_llm_args(llm_args)
        w._backend = "pytorch"
        w._hf_model_dir = None
        w._tokenizer = None
        w._resource_governor_queue = None
        w._lora_config = lora_config
        w._configure_device = configure_fn
        w.shutdown_event = threading.Event()
        w.engine = None
        return w

    next_engine: list[object] = []
    fake_loader_mod = types.ModuleType("tensorrt_llm._torch.pyexecutor.model_loader")
    fake_loader_mod.construct_checkpoint_loader = lambda *_a, **_kw: object()

    def _fake_create_py_executor(**_kw):
        item = next_engine.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    fake_creator_mod = types.ModuleType("tensorrt_llm._torch.pyexecutor.py_executor_creator")
    fake_creator_mod.create_py_executor = _fake_create_py_executor
    fake_rm_mod = types.ModuleType("tensorrt_llm._torch.pyexecutor.resource_manager")
    fake_rm_mod.PeftCacheManager = object
    fake_rm_mod.ResourceManager = object
    fake_rm_mod.ResourceManagerType = SimpleNamespace(PEFT_CACHE_MANAGER="peft")
    prev_mods = {
        k: sys.modules.get(k)
        for k in (
            "tensorrt_llm._torch.pyexecutor.model_loader",
            "tensorrt_llm._torch.pyexecutor.py_executor_creator",
            "tensorrt_llm._torch.pyexecutor.resource_manager",
        )
    }
    sys.modules["tensorrt_llm._torch.pyexecutor.model_loader"] = fake_loader_mod
    sys.modules["tensorrt_llm._torch.pyexecutor.py_executor_creator"] = fake_creator_mod
    sys.modules["tensorrt_llm._torch.pyexecutor.resource_manager"] = fake_rm_mod
    try:
        rpc_w = _make_rpc_worker(args_no_sparse)
        next_engine.append(
            SimpleNamespace(
                uses_collective_shutdown=True, _peer_offload_session=object(), max_seq_len=256
            )
        )
        agreed_on = rpc_w.setup_engine()
        assert agreed_on is True
        assert rpc_w._setup_failed is False
        assert rpc_w._collective_shutdown is True and rpc_w._rpc_collective_shutdown is True
        assert comm_calls == ["barrier"]

        rpc_w2 = _make_rpc_worker(args_csa2)
        next_engine.append(
            SimpleNamespace(
                uses_collective_shutdown=False, _peer_offload_session=None, max_seq_len=256
            )
        )
        agreed_off = rpc_w2.setup_engine()
        assert agreed_off is False
        assert rpc_w2._setup_failed is False
        assert rpc_w2._collective_shutdown is False and rpc_w2._rpc_collective_shutdown is False

        # 1b) Early setup failure (_configure_device raises) propagates the original error without
        #     entering any collective and forces subsequent shutdown() to short-circuit.
        rpc_early = _make_rpc_worker(
            args_no_sparse,
            configure_fn=lambda: (_ for _ in ()).throw(RuntimeError("device init boom")),
        )
        with pytest.raises(RuntimeError, match="device init boom"):
            rpc_early.setup_engine()
        assert rpc_early._setup_failed is True
        assert rpc_early._collective_shutdown is False
        assert rpc_early._rpc_collective_shutdown is False
        rpc_early.shutdown()
        assert rpc_early.shutdown_event.is_set()

        # 1c) Post-construction failure (tail LoRA init raises after create_py_executor) quarantines
        #     the peer session, clears _peer_offload_session, and wakes shutdown_event once
        #     RPCServer calls _on_rpc_response_sent() after sending the error response.
        quarantined: list[bool] = []
        rpc_wf = _make_rpc_worker(args_no_sparse, lora_config=object())
        next_engine.append(
            SimpleNamespace(
                uses_collective_shutdown=True,
                _peer_offload_session=SimpleNamespace(quarantine=lambda: quarantined.append(True)),
                max_seq_len=256,
                resource_manager=SimpleNamespace(
                    resource_managers={
                        "peft": SimpleNamespace(
                            get_lora_manager=lambda: (_ for _ in ()).throw(
                                RuntimeError("tail lora failure")
                            )
                        )
                    }
                ),
            )
        )
        with pytest.raises(RuntimeError, match="tail lora failure"):
            rpc_wf.setup_engine()
        assert quarantined == [True]
        assert rpc_wf.engine._peer_offload_session is None
        assert rpc_wf._setup_failed is True
        assert rpc_wf._collective_shutdown is False and rpc_wf._rpc_collective_shutdown is False
        assert not rpc_wf.shutdown_event.is_set()
        # Post-send hook wakes main_task whether sent is True or False, and always records an
        # error so main_task fails visibly even if ZMQ drops a sent reply during server teardown.
        setup_err = RuntimeError("tail lora failure")
        rpc_wf._on_rpc_response_sent("setup_engine", True, setup_err)
        assert rpc_wf.shutdown_event.is_set()
        assert rpc_wf._rpc_setup_delivery_error is setup_err
        rpc_wf.shutdown_event.clear()
        rpc_wf._on_rpc_response_sent("setup_engine", False, setup_err)
        assert rpc_wf.shutdown_event.is_set()
        assert isinstance(rpc_wf._rpc_setup_delivery_error, RuntimeError)
        # Once commit_shutdown has broadcast _RPC_SHUTDOWN_COMMIT, rank 0 still wakes main_task
        # even if delivering the commit RPC reply fails (sent=False).
        rpc_wf.shutdown_event.clear()
        rpc_wf._rpc_shutdown_committed = True
        rpc_wf._on_rpc_response_sent("commit_shutdown", False, None)
        assert rpc_wf.shutdown_event.is_set()
        rpc_wf._rpc_shutdown_committed = False
        # Subsequent shutdown on a failed-setup RpcWorker must NOT enter mpi_comm().allgather().
        rpc_wf.shutdown_event.clear()
        rpc_wf.shutdown()
        assert rpc_wf.shutdown_event.is_set()

        # 1d) Asymmetric failure inside create_py_executor() (one rank constructs self.engine
        #     while a peer raises inside create_py_executor() leaving self.engine=None) must NOT
        #     invoke any post-engine Dup() or allgather() collective in RpcWorker.setup_engine().
        dup_or_ag_calls: list[str] = []
        fake_comm.Dup = lambda: dup_or_ag_calls.append("dup")
        rpc_ok_rank = _make_rpc_worker(args_no_sparse)
        next_engine.append(
            SimpleNamespace(
                uses_collective_shutdown=True,
                _peer_offload_session=SimpleNamespace(quarantine=lambda: None),
                max_seq_len=256,
            )
        )
        assert rpc_ok_rank.setup_engine() is True
        rpc_fail_rank = _make_rpc_worker(args_no_sparse)
        next_engine.append(RuntimeError("rank-local create_py_executor failure"))
        with pytest.raises(RuntimeError, match="rank-local create_py_executor failure"):
            rpc_fail_rank.setup_engine()
        assert rpc_fail_rank._setup_failed is True
        assert rpc_fail_rank._rpc_collective_shutdown is False
        assert getattr(rpc_fail_rank, "engine", None) is None
        assert dup_or_ag_calls == []
        del fake_comm.Dup
    finally:
        for mod_name, prev in prev_mods.items():
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev

    # 2) GenerationExecutorRpcProxy records the startup-agreed bool from setup_engine_remote()
    #    and logs startup errors before calling shutdown_abort() on failed setup.
    proxy_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        "GenerationExecutorRpcProxy",
        {
            "_check_setup_worker_error",
            "setup_engine_remote",
            "_uses_collective_shutdown",
            "shutdown_remote",
            "shutdown",
            "_abort_or_abandon_resources",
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

    order_events: list[str] = []
    fake_startup_mod = types.ModuleType("tensorrt_llm._startup_errors")
    fake_startup_mod.log_startup_error = lambda err, msg: order_events.append(f"log:{msg}:{err}")
    prev_startup = sys.modules.get("tensorrt_llm._startup_errors")
    sys.modules["tensorrt_llm._startup_errors"] = fake_startup_mod
    try:
        proxy_err = proxy_cls()
        proxy_err._shutdown_event = threading.Event()
        proxy_err._owns_mpi_session = True
        proxy_err._setup_error = RuntimeError("rank 0 oom")
        proxy_err.mpi_session = SimpleNamespace(
            shutdown_abort=lambda *, reason="": order_events.append(f"abort:{reason}")
        )
        proxy_err.rpc_client = SimpleNamespace(close=lambda: order_events.append("close"))
        proxy_err._shutdown_failed_setup()
        assert order_events == [
            "log:LLM initialization failed:rank 0 oom",
            "abort:RPC worker setup_engine failed",
            "close",
        ]
    finally:
        if prev_startup is None:
            sys.modules.pop("tensorrt_llm._startup_errors", None)
        else:
            sys.modules["tensorrt_llm._startup_errors"] = prev_startup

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
    ray_w.llm_args = _make_worker_llm_args(args_no_sparse)
    ray_w._backend = "pytorch"
    ray_w._hf_model_dir = None
    ray_w._tokenizer = None
    ray_w._resource_governor_queue = None
    ray_w._lora_config = None
    ray_w._configure_device = lambda: None
    ray_w.engine = None
    next_ray_engine = [
        SimpleNamespace(
            uses_collective_shutdown=True, _peer_offload_session=object(), max_seq_len=256
        )
    ]
    fake_creator_mod.create_py_executor = lambda **_kw: next_ray_engine.pop(0)
    prev_ray_mods = {
        k: sys.modules.get(k)
        for k in (
            "tensorrt_llm._torch.pyexecutor.model_loader",
            "tensorrt_llm._torch.pyexecutor.py_executor_creator",
            "tensorrt_llm._torch.pyexecutor.resource_manager",
        )
    }
    sys.modules["tensorrt_llm._torch.pyexecutor.model_loader"] = fake_loader_mod
    sys.modules["tensorrt_llm._torch.pyexecutor.py_executor_creator"] = fake_creator_mod
    sys.modules["tensorrt_llm._torch.pyexecutor.resource_manager"] = fake_rm_mod
    try:
        assert ray_w.setup_engine() is True
        assert ray_w._collective_shutdown is True
    finally:
        for mod_name, prev in prev_ray_mods.items():
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev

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
            "_abort_or_abandon_resources",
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

    # If PeerOffload teardown fails and quarantines buffers on the first attempt, that attempt
    # raises while PeerBuffers logs the retained MiB warning, and a subsequent retry of
    # terminal_cleanup() finishes remaining _terminal_model_engines and rank-local caches cleanly
    # so Ray/RPC teardown can commit and terminate workers.
    close_calls = [0]
    engine_events: list[str] = []

    def _fail_close(*, collective_safe=True):
        close_calls[0] += 1
        raise RuntimeError("drain boom")

    ex_q = py_cls()
    ex_q._terminal_model_engines = (
        SimpleNamespace(
            prepare_cleanup=lambda: engine_events.append("prepare"),
            shutdown_moe_load_balancer=lambda *, local_safe: (
                engine_events.append(f"moe:{local_safe}"),
                True,
            )[1],
            finish_cleanup=lambda: engine_events.append("finish"),
        ),
    )
    ex_q.release_rank_local_caches = lambda: engine_events.append("release_caches")
    ex_q._peer_offload_session = SimpleNamespace(
        mapping=SimpleNamespace(tp_rank=0, tp_size=2),
        close_collective=_fail_close,
    )
    fake_dist_mod = types.ModuleType("tensorrt_llm._torch.distributed.communicator")
    fake_dist_mod.Distributed = SimpleNamespace(
        get=lambda _m: SimpleNamespace(tp_allgather=lambda ok: [ok, ok])
    )
    fake_dist_mod.MPIDist = type("MPIDist", (), {})
    fake_dist_mod.TorchDist = type("TorchDist", (), {})
    fake_pb_mod = types.ModuleType("tensorrt_llm._torch.distributed.peer_buffers")
    fake_pb_mod.tp_allgather_host = lambda d, obj: list(d.tp_allgather(obj))
    prev_dist = sys.modules.get("tensorrt_llm._torch.distributed.communicator")
    prev_pb = sys.modules.get("tensorrt_llm._torch.distributed.peer_buffers")
    sys.modules["tensorrt_llm._torch.distributed.communicator"] = fake_dist_mod
    sys.modules["tensorrt_llm._torch.distributed.peer_buffers"] = fake_pb_mod
    try:
        with pytest.raises(RuntimeError, match="drain boom"):
            ex_q.terminal_cleanup(local_safe=True)
        assert close_calls == [1] and ex_q._peer_offload_session is None
        assert engine_events == ["prepare", "moe:True"]
        # Retry completes remaining engine cleanup and rank-local cache release cleanly.
        ex_q.terminal_cleanup(local_safe=True)
        assert close_calls == [1]
        assert engine_events == [
            "prepare",
            "moe:True",
            "prepare",
            "moe:True",
            "finish",
            "release_caches",
        ]
        assert ex_q._terminal_model_engines == ()
    finally:
        if prev_dist is None:
            sys.modules.pop("tensorrt_llm._torch.distributed.communicator", None)
        else:
            sys.modules["tensorrt_llm._torch.distributed.communicator"] = prev_dist
        if prev_pb is None:
            sys.modules.pop("tensorrt_llm._torch.distributed.peer_buffers", None)
        else:
            sys.modules["tensorrt_llm._torch.distributed.peer_buffers"] = prev_pb


def test_engine_runner_lifecycle_runs_terminal_and_local_cleanup():
    # Coordinated shutdown must invoke terminal_cleanup(local_safe=...) even if executor.shutdown()
    # raises, while real EngineRunner.__init__ error rollback must guarantee local_cleanup() in finally.
    import contextlib

    class _DummyPyExecutor:
        pass

    next_exec: list[object] = []
    runner_cls = _extract_class(
        _ROOT / "tensorrt_llm/tools/layer_wise_benchmarks/engine_runner.py",
        "EngineRunner",
        {"__init__", "shutdown"},
        {
            "Any": object,
            "Optional": Optional,
            "TorchLlmArgs": object,
            "PyExecutor": _DummyPyExecutor,
            "prefix_num_layers": lambda idxs: len(idxs),
            "layer_truncation": SimpleNamespace(checkpoint_num_layers=lambda _p: 4),
            "Runner": SimpleNamespace(
                truncate_layers_ctx=lambda *_a, **_kw: contextlib.nullcontext()
            ),
            "create_py_executor": lambda *_a, **_kw: next_exec.pop(0),
            "logger": SimpleNamespace(info=lambda *_a, **_kw: None),
        },
    )
    events_ok: list[object] = []
    r_ok = runner_cls.__new__(runner_cls)
    r_ok.release_batch = lambda: events_ok.append("release_batch")
    r_ok.executor = SimpleNamespace(
        shutdown_all_ranks=True,
        shutdown=lambda: events_ok.append("shutdown"),
        terminal_cleanup=lambda *, local_safe: events_ok.append(("terminal_cleanup", local_safe)),
    )
    r_ok.shutdown()
    assert events_ok == ["release_batch", "shutdown", ("terminal_cleanup", True)]

    events_fail: list[object] = []
    r_fail = runner_cls.__new__(runner_cls)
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

    # Exercise real EngineRunner.__init__ rollback when create_py_executor returns a non-PyExecutor:
    # (a) shutdown() succeeds -> both shutdown() and local_cleanup() run, TypeError propagates.
    init_ev_a: list[str] = []
    next_exec.append(
        SimpleNamespace(
            shutdown=lambda: init_ev_a.append("shutdown"),
            local_cleanup=lambda: init_ev_a.append("local_cleanup"),
        )
    )
    with pytest.raises(TypeError, match="builds a"):
        runner_cls(
            "/tmp/fake_ckpt", llm_args=SimpleNamespace(load_format="DUMMY"), layer_indices=[0]
        )
    assert init_ev_a == ["shutdown", "local_cleanup"]

    # (b) shutdown() raises -> local_cleanup() STILL runs in finally before error propagates.
    init_ev_b: list[str] = []
    next_exec.append(
        SimpleNamespace(
            shutdown=lambda: (
                init_ev_b.append("shutdown"),
                (_ for _ in ()).throw(RuntimeError("rollback shutdown boom")),
            ),
            local_cleanup=lambda: init_ev_b.append("local_cleanup"),
        )
    )
    with pytest.raises(RuntimeError, match="rollback shutdown boom"):
        runner_cls(
            "/tmp/fake_ckpt", llm_args=SimpleNamespace(load_format="DUMMY"), layer_indices=[0]
        )
    assert init_ev_b == ["shutdown", "local_cleanup"]


def test_mpi_sessions_reject_submit_after_release_exit_joins():
    # Once release_exit_joins() marks an external MPI session dead/abandoned, subsequent submit()
    # and submit_sync() calls must fail fast instead of queueing work behind a wedged rank.
    from tensorrt_llm.executor.mpi_session import MpiCommSession, MpiPoolSession

    pool_submit_called = [False]
    pool_sess = MpiPoolSession.__new__(MpiPoolSession)
    pool_sess.n_workers = 2
    pool_sess._shutting_down = False
    pool_sess._pool_dead = False
    pool_sess._submit_lock = threading.Lock()
    pool_sess.mpi_pool = SimpleNamespace(
        submit=lambda *_a, **_kw: pool_submit_called.__setitem__(0, True),
        shutdown=lambda wait=False: None,
    )
    pool_sess.release_exit_joins()
    assert pool_sess._pool_dead is True
    with pytest.raises(RuntimeError, match="MpiPoolSession is already shut down"):
        pool_sess.submit(lambda: None)
    with pytest.raises(RuntimeError, match="MpiPoolSession is already shut down"):
        pool_sess.submit_sync(lambda: None)
    assert pool_submit_called == [False]

    comm_submit_called = [False]
    shared_dispatcher = SimpleNamespace(
        lock=threading.Lock(),
        abandoned=False,
        executor=SimpleNamespace(submit=lambda *_a, **_kw: comm_submit_called.__setitem__(0, True)),
    )
    comm_sess = MpiCommSession.__new__(MpiCommSession)
    comm_sess.n_workers = 2
    comm_sess.owns_mpi_pool = False
    comm_sess._shutting_down = False
    comm_sess._abandoned = False
    comm_sess._rank0_futures = set()
    comm_sess._rank0_dispatcher = shared_dispatcher
    comm_sess.mpi_pool = SimpleNamespace(
        submit=lambda *_a, **_kw: comm_submit_called.__setitem__(0, True),
        shutdown=lambda wait=False: None,
    )
    # A second MpiCommSession wrapper sharing the same dispatcher must ALSO fail fast once
    # wrapper 1 abandons the dispatcher.
    comm_sess_sibling = MpiCommSession.__new__(MpiCommSession)
    comm_sess_sibling.n_workers = 2
    comm_sess_sibling.owns_mpi_pool = False
    comm_sess_sibling._shutting_down = False
    comm_sess_sibling._abandoned = False
    comm_sess_sibling._rank0_futures = set()
    comm_sess_sibling._rank0_dispatcher = shared_dispatcher
    comm_sess_sibling.mpi_pool = comm_sess.mpi_pool
    # release_exit_joins() must not block on dispatcher.lock (which submit() holds across
    # blocking pool.submit() calls), and must still poison sibling wrappers sharing the dispatcher.
    with shared_dispatcher.lock:
        comm_sess.release_exit_joins()
    assert comm_sess._abandoned is True
    assert shared_dispatcher.abandoned is True
    for s in (comm_sess, comm_sess_sibling):
        with pytest.raises(RuntimeError, match="MpiCommSession is already shut down"):
            s.submit(lambda: None)
        with pytest.raises(RuntimeError, match="MpiCommSession is already shut down"):
            s.submit_sync(lambda: None)
    assert comm_submit_called == [False]

    # RemoteMpiCommSessionClient singleton must also reject submissions after release_exit_joins()
    # or shutdown_abort() even without a RemoteWorkerDeath frame, and must not block on _io_lock.
    from tensorrt_llm.executor.mpi_session import RemoteMpiCommSessionClient

    remote_send_called = [False]
    remote_client = object.__new__(RemoteMpiCommSessionClient)
    remote_client._is_shutdown = False
    remote_client._abandoned = False
    remote_client._worker_death = None
    remote_client._io_lock = threading.Lock()
    remote_client.addr = "tcp://127.0.0.1:0"
    remote_client.queue = SimpleNamespace(
        _prepare_data=lambda x: x,
        send_raw=lambda _f: remote_send_called.__setitem__(0, True),
    )
    with remote_client._io_lock:
        remote_client.shutdown_abort()
    assert remote_client._abandoned is True
    with pytest.raises(RuntimeError, match="abandoned"):
        remote_client.submit(lambda: None)
    with pytest.raises(RuntimeError, match="abandoned"):
        remote_client.submit_sync(lambda: None)
    assert remote_send_called == [False]

    # Sibling MpiCommSession sharing a dispatcher: while session B is blocked inside pool.submit()
    # holding dispatcher.lock, session A calling release_exit_joins() must not deadlock and must
    # cause session B's submit() finally block to deregister late-created pool & rank-0 threads.
    from concurrent.futures import Future, ThreadPoolExecutor

    import tensorrt_llm.executor.mpi_session as mpi_session_mod

    fake_reg: dict[object, int] = {}
    pool_submit_entered = threading.Event()
    release_pool_submit = threading.Event()
    rank0_started = threading.Event()
    rank0_release = threading.Event()
    fake_pool_thread = object()

    class _LazyPool:
        def __init__(self):
            self._pool = None

        def submit(self, fn, *args, **kwargs):
            pool_submit_entered.set()
            assert release_pool_submit.wait(5)
            self._pool = SimpleNamespace(thread=fake_pool_thread)
            fake_reg[fake_pool_thread] = 1
            fut: Future = Future()
            fut.set_result(None)
            return fut

        def shutdown(self, wait: bool = True) -> None:
            pass

    orig_dereg = mpi_session_mod._abandon_mpi_thread
    orig_run = mpi_session_mod._run_on_each_rank
    tpe = ThreadPoolExecutor(max_workers=1)
    shared_disp2 = SimpleNamespace(lock=threading.Lock(), executor=tpe, abandoned=False)
    lazy_pool = _LazyPool()

    def _mk_comm_session():
        s = MpiCommSession.__new__(MpiCommSession)
        s.n_workers = 2
        s.owns_mpi_pool = False
        s._shutting_down = False
        s._abandoned = False
        s._rank0_futures = set()
        s._rank0_dispatcher = shared_disp2
        s.mpi_pool = lazy_pool
        return s

    sess_a = _mk_comm_session()
    sess_b = _mk_comm_session()

    def _blocking_rank0():
        rank0_started.set()
        rank0_release.wait(5)

    submit_done = threading.Event()
    submit_err: list[BaseException] = []

    def _run_b_submit():
        try:
            sess_b.submit(_blocking_rank0)
        except BaseException as exc:
            submit_err.append(exc)
        finally:
            submit_done.set()

    t_sub = threading.Thread(target=_run_b_submit, daemon=True)
    try:
        mpi_session_mod._abandon_mpi_thread = lambda th: fake_reg.pop(th, None)
        mpi_session_mod._run_on_each_rank = lambda task, args, kwargs: task(*args, **kwargs)
        t_sub.start()
        assert pool_submit_entered.wait(3)
        sess_a.release_exit_joins()
        assert shared_disp2.abandoned is True
        release_pool_submit.set()
        assert submit_done.wait(3)
        assert not submit_err
        assert rank0_started.wait(3)
        cft = sys.modules.get("concurrent.futures.thread")
        threads_queues = getattr(cft, "_threads_queues", {})
        for th in list(tpe._threads):
            assert th not in threads_queues
        assert fake_pool_thread not in fake_reg
    finally:
        release_pool_submit.set()
        rank0_release.set()
        t_sub.join(timeout=3)
        mpi_session_mod._abandon_mpi_thread = orig_dereg
        mpi_session_mod._run_on_each_rank = orig_run
        tpe.shutdown(wait=True)

    # shutdown() abandoned branch must also mark dispatcher.abandoned = True even if
    # release_exit_joins() raced before observing _rank0_dispatcher / _shutdown_dispatcher.
    disp_race = SimpleNamespace(
        lock=threading.Lock(),
        executor=SimpleNamespace(shutdown=lambda wait=False: None),
        abandoned=False,
    )
    sess_race = MpiCommSession.__new__(MpiCommSession)
    sess_race.n_workers = 2
    sess_race.owns_mpi_pool = False
    sess_race._shutting_down = False
    sess_race._abandoned = True
    sess_race._rank0_futures = set()
    sess_race._rank0_dispatcher = disp_race
    sess_race.mpi_pool = SimpleNamespace(shutdown=lambda wait=False: None)
    sess_race.shutdown(wait=False)
    assert disp_race.abandoned is True


def test_rpc_proxy_threading_atexit_skips_forked_children(monkeypatch):
    import multiprocessing
    import os

    atexits: list[Any] = []
    monkeypatch.setattr(threading, "_threading_atexits", atexits)

    ns: dict[str, Any] = {"os": os, "threading": threading}
    exit_fn = _extract_function(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        "_shutdown_rpc_proxy_at_exit",
        ns,
    )
    proxy_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        "GenerationExecutorRpcProxy",
        {"_setup_mainloop_with_tasks"},
        {
            "os": os,
            "threading": threading,
            "_shutdown_rpc_proxy_at_exit": exit_fn,
        },
    )

    unblock_parent = threading.Event()
    parent_shutdown_pids: list[int] = []
    proxy = proxy_cls.__new__(proxy_cls)
    proxy._fetch_responses_loop_async = lambda: None
    proxy.setup_mainloop = lambda *, tasks, thread_name: None

    def _blocking_shutdown():
        # Blocks forever in any child that ignores owner_pid; parent unblocks before direct check.
        unblock_parent.wait()
        parent_shutdown_pids.append(os.getpid())

    proxy.shutdown = _blocking_shutdown
    proxy._setup_mainloop_with_tasks()
    assert len(atexits) == 1

    ctx = multiprocessing.get_context("fork")
    proc = ctx.Process(target=lambda: None)
    proc.start()
    try:
        proc.join(timeout=10)
        assert not proc.is_alive(), "forked child hung in inherited RPC proxy threading exit hook"
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2)

    unblock_parent.set()
    atexits[0]()
    assert parent_shutdown_pids == [os.getpid()]


def test_rpc_server_notifies_worker_after_failed_setup_engine_response():
    # Real RPCServer._process_requests must invoke _on_rpc_response_sent AFTER _send_response
    # finishes (for both sent=True and sent=False) so a failed setup_engine RPC delivers its reply
    # and wakes main_task() cleanly.
    import asyncio
    import traceback

    server_cls = _extract_class(
        _ROOT / "tensorrt_llm/executor/rpc/rpc_server.py",
        "RPCServer",
        {"_process_requests"},
        {
            "asyncio": asyncio,
            "traceback": traceback,
            "RPCRequest": object,
            "RPCResponse": SimpleNamespace,
            "RPCError": RuntimeError,
            "RPCStreamingError": RuntimeError,
            "logger": SimpleNamespace(error=lambda *_a, **_kw: None),
            "logger_debug": lambda *_a, **_kw: None,
            "logger_debug_enabled": lambda: False,
        },
    )
    events: list[object] = []

    async def _run_case(send_result: bool):
        events.clear()
        srv = server_cls.__new__(server_cls)
        srv._shutdown_event = asyncio.Event()
        srv._num_pending_requests = 0
        srv._functions = {"setup_engine": object()}
        err = RuntimeError("rank 0 setup boom")
        req = SimpleNamespace(
            method_name="setup_engine",
            is_streaming=False,
            need_response=True,
            routing_id=None,
        )
        delivered = [False]

        async def _get_req(*, return_identity=True):
            if delivered[0]:
                srv._shutdown_event.set()
                raise asyncio.TimeoutError()
            delivered[0] = True
            return req, b"cid"

        async def _handle_shutdown(_req):
            return False

        async def _proc(_req):
            events.append("process")
            return SimpleNamespace(error=err)

        async def _send(_req, _resp):
            events.append(("send", send_result))
            return send_result

        srv._client_socket = SimpleNamespace(get_async_noblock=_get_req)
        srv._handle_shutdown_request = _handle_shutdown
        srv._process_request = _proc
        srv._send_response = _send
        srv._instance = SimpleNamespace(
            _on_rpc_response_sent=lambda method, sent, error: (
                events.append(("post_send", method, sent, error is err)),
                srv._shutdown_event.set(),
            )
        )
        await srv._process_requests()
        assert events == [
            "process",
            ("send", send_result),
            ("post_send", "setup_engine", send_result, True),
        ]
        assert srv._num_pending_requests == 0

    asyncio.run(_run_case(True))
    asyncio.run(_run_case(False))


def test_rpc_proxy_setup_does_not_busy_loop_on_exited_worker_without_response(monkeypatch):
    # 1) Non-collective follower completing cleanly > 2s before rank 0's reply arrives must be
    #    pruned from the wait set (no busy loop) and must NOT falsely abort healthy startup.
    # 2) Rank 0 failing after a lost setup_engine response completes its worker future with an
    #    exception and is surfaced immediately even while a follower stays blocked.
    # 3) If ALL workers exit cleanly without a reply, setup_engine_remote prunes done futures
    #    and fails after the 2s grace window instead of hanging forever.
    import concurrent.futures
    import time

    proxy_cls = _extract_class(
        _ROOT / "tensorrt_llm/llmapi/engine_client/rpc_proxy.py",
        "GenerationExecutorRpcProxy",
        {"_check_setup_worker_error", "setup_engine_remote"},
        {"Optional": Optional, "logger": SimpleNamespace(warning=lambda *_a, **_kw: None)},
    )

    # Case 1: Healthy non-collective startup where follower returns > 5s before rank 0 replies.
    proxy_healthy = proxy_cls()
    proxy_healthy._setup_failed = False
    proxy_healthy._collective_shutdown = False
    done_follower: concurrent.futures.Future[object] = concurrent.futures.Future()
    done_follower.set_result(None)
    live_rank0: concurrent.futures.Future[object] = concurrent.futures.Future()
    setup_future_ok: concurrent.futures.Future[object] = concurrent.futures.Future()
    proxy_healthy.worker_futures = [done_follower, live_rank0]
    proxy_healthy.mpi_session = None
    proxy_healthy.rpc_client = SimpleNamespace(
        setup_engine=lambda: SimpleNamespace(
            remote_future=lambda *, need_response=True: setup_future_ok
        )
    )
    watch_lens_ok: list[int] = []
    fake_now = [0.0]

    def _fake_wait_ok(fs, timeout=None, return_when=None):
        watch_lens_ok.append(len(fs))
        assert done_follower not in fs, "completed follower future must be pruned from watch list"
        fake_now[0] += 1.5
        if fake_now[0] >= 6.0:
            setup_future_ok.set_result(False)
            return {setup_future_ok}, set(fs) - {setup_future_ok}
        return set(), set(fs)

    monkeypatch.setattr(concurrent.futures, "wait", _fake_wait_ok)
    monkeypatch.setattr(time, "monotonic", lambda: fake_now[0])
    assert proxy_healthy.setup_engine_remote() is False
    assert proxy_healthy._setup_failed is False
    assert len(watch_lens_ok) >= 4 and all(n == 2 for n in watch_lens_ok)

    # Case 2: Rank 0 exits exceptionally after failed response delivery while follower stays stuck.
    proxy_delivery_err = proxy_cls()
    proxy_delivery_err._setup_failed = False
    proxy_delivery_err._collective_shutdown = False
    failed_rank0: concurrent.futures.Future[object] = concurrent.futures.Future()
    failed_rank0.set_exception(RuntimeError("Failed to deliver setup_engine RPC response"))
    stuck_follower: concurrent.futures.Future[object] = concurrent.futures.Future()
    pending_setup: concurrent.futures.Future[object] = concurrent.futures.Future()
    proxy_delivery_err.worker_futures = [failed_rank0, stuck_follower]
    proxy_delivery_err.mpi_session = None
    proxy_delivery_err.rpc_client = SimpleNamespace(
        setup_engine=lambda: SimpleNamespace(
            remote_future=lambda *, need_response=True: pending_setup
        )
    )
    with pytest.raises(RuntimeError, match="Failed to deliver setup_engine RPC response"):
        proxy_delivery_err.setup_engine_remote()
    assert proxy_delivery_err._setup_failed is True

    # Case 3: All worker futures exit cleanly without any reply -> bounded failure, no busy loop.
    proxy_all_done = proxy_cls()
    proxy_all_done._setup_failed = False
    proxy_all_done._collective_shutdown = False
    done_w0: concurrent.futures.Future[object] = concurrent.futures.Future()
    done_w1: concurrent.futures.Future[object] = concurrent.futures.Future()
    done_w0.set_result(None)
    done_w1.set_result(None)
    never_setup: concurrent.futures.Future[object] = concurrent.futures.Future()
    proxy_all_done.worker_futures = [done_w0, done_w1]
    proxy_all_done.mpi_session = None
    proxy_all_done.rpc_client = SimpleNamespace(
        setup_engine=lambda: SimpleNamespace(
            remote_future=lambda *, need_response=True: never_setup
        )
    )
    watch_lens_done: list[int] = []
    fake_now[0] = 0.0

    def _fake_wait_done(fs, timeout=None, return_when=None):
        watch_lens_done.append(len(fs))
        assert fs == [never_setup], "all completed worker futures must be pruned"
        fake_now[0] += 1.0
        return set(), set(fs)

    monkeypatch.setattr(concurrent.futures, "wait", _fake_wait_done)
    with pytest.raises(RuntimeError, match="All RPC worker tasks exited before setup_engine"):
        proxy_all_done.setup_engine_remote()
    assert proxy_all_done._setup_failed is True
    assert watch_lens_done and all(n == 1 for n in watch_lens_done)


def test_py_executor_abandoned_shutdown_quarantines_peer_offload_without_collectives():
    # Once hang detection abandons worker threads (_shutdown_abandoned=True), terminal_cleanup()
    # must quarantine any live _peer_offload_session without calling _drain_local() or collectives
    # and raise RuntimeError.
    cls = _extract_class(
        _ROOT / "tensorrt_llm/_torch/pyexecutor/py_executor.py",
        "PyExecutor",
        {"terminal_cleanup", "local_cleanup"},
        {},
    )
    quarantined: list[bool] = []
    ex = cls()
    ex._shutdown_abandoned = True
    ex._terminal_model_engines = (object(),)
    ex._peer_offload_session = SimpleNamespace(
        quarantine=lambda: quarantined.append(True),
        close_collective=lambda **_kw: (_ for _ in ()).throw(
            AssertionError("close_collective must not run after abandoned shutdown")
        ),
    )
    with pytest.raises(RuntimeError, match="abandoned hung worker threads"):
        ex.terminal_cleanup()
    assert quarantined == [True]
    assert ex._peer_offload_session is None
    assert ex._terminal_model_engines == ()


def test_engine_runner_init_rollback_and_shutdown_release_batch_failure():
    # EngineRunner.__init__ must roll back executor.shutdown()+local_cleanup() if post-executor
    # setup (e.g. cache_regions) fails, and shutdown() must still invoke executor.shutdown() and
    # terminal_cleanup(local_safe=False) when release_batch() raises.
    import contextlib

    events: list[object] = []

    class _FakePyExecutor:
        def __init__(self, *, shutdown_all_ranks=True):
            self.shutdown_all_ranks = shutdown_all_ranks
            self.model_engine = SimpleNamespace(
                model=SimpleNamespace(model_config=SimpleNamespace()), cuda_graph_runner=None
            )
            self.resource_manager = SimpleNamespace(get_resource_manager=lambda _t: object())

        def shutdown(self):
            events.append("executor.shutdown")

        def local_cleanup(self):
            events.append("executor.local_cleanup")

        def terminal_cleanup(self, *, local_safe=True):
            events.append(("executor.terminal_cleanup", local_safe))

    runner_cls = _extract_class(
        _ROOT / "tensorrt_llm/tools/layer_wise_benchmarks/engine_runner.py",
        "EngineRunner",
        {"__init__", "release_batch", "shutdown"},
        {
            "Any": Any,
            "Optional": Optional,
            "Path": Path,
            "contextlib": contextlib,
            "torch": SimpleNamespace(Tensor=object, cuda=SimpleNamespace(Event=object)),
            "logger": SimpleNamespace(info=lambda *_a, **_kw: None),
            "PyExecutor": _FakePyExecutor,
            "ResourceManagerType": SimpleNamespace(KV_CACHE_MANAGER="kv"),
            "Runner": SimpleNamespace(
                truncate_layers_ctx=lambda *_a, **_kw: contextlib.nullcontext()
            ),
            "create_py_executor": lambda *_a, **_kw: _FakePyExecutor(),
            "cache_regions": lambda _kv: (_ for _ in ()).throw(RuntimeError("cache_regions boom")),
            "prefix_num_layers": lambda idx: len(idx),
            "layer_truncation": SimpleNamespace(checkpoint_num_layers=lambda _p: 4),
            "TorchLlmArgs": object,
        },
    )
    with pytest.raises(RuntimeError, match="cache_regions boom"):
        runner_cls(
            "/tmp/fake",
            llm_args=SimpleNamespace(load_format="DUMMY"),
            layer_indices=[0, 1],
        )
    assert events == ["executor.shutdown", "executor.local_cleanup"]

    # shutdown() still calls executor.shutdown() + terminal_cleanup(local_safe=False) when
    # release_batch() raises, and preserves the original release_batch error.
    events.clear()
    r = runner_cls.__new__(runner_cls)
    r.executor = _FakePyExecutor(shutdown_all_ranks=True)
    r._batch_stack = SimpleNamespace(
        close=lambda: (_ for _ in ()).throw(RuntimeError("release_batch boom"))
    )
    with pytest.raises(RuntimeError, match="release_batch boom"):
        r.shutdown()
    assert events == ["executor.shutdown", ("executor.terminal_cleanup", False)]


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
    submit_hook: Any = None

    def submit(self, request):
        if self.submit_hook is not None:
            return self.submit_hook(request)
        return request

    def shutdown(self):
        outcome = self.base_outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome


class _RequestError(RuntimeError):
    pass


class _ErrorResponse:
    def __init__(self, client_id, error_msg, request_id):
        self.client_id = client_id
        self.error_msg = error_msg
        self.request_id = request_id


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
        {
            "submit",
            "_reject_closed_submit",
            "_release_rejected_request_handles",
            "shutdown",
            "commit_shutdown",
            "_complete_shutdown_commit",
        },
        {
            "Base": _BaseWorker,
            "mpi_rank": lambda: 0,
            "mpi_comm": lambda: comm,
            "logger_debug": lambda *args, **kwargs: None,
            "_RPC_SHUTDOWN_RETRY": "retry",
            "_RPC_SHUTDOWN_COMMIT": "commit",
            "Condition": threading.Condition,
            "Lock": threading.Lock,
            "GenerationRequest": object,
            "RequestError": _RequestError,
            "ErrorResponse": _ErrorResponse,
        },
        bases=("Base",),
    )
    worker = cls()
    worker._rpc_collective_shutdown = True
    worker._rpc_shutdown_attempted = False
    worker._rpc_shutdown_converged = False
    worker._rpc_shutdown_ready = False
    worker._rpc_shutdown_committed = False
    worker._rpc_shutdown_lock = threading.Lock()
    worker._rpc_admission_cond = threading.Condition(threading.Lock())
    worker._rpc_admission_closed = False
    worker._rpc_inflight_submits = 0
    worker._results_lock = threading.RLock()
    worker.shutdown_event = threading.Event()
    return worker


def test_rpc_shutdown_waits_for_in_flight_attempt_and_skips_ready_retry():
    # A concurrent shutdown() waits on _rpc_shutdown_lock until the in-flight attempt finishes
    # and returns cleanly when _rpc_shutdown_ready is True without broadcasting _RPC_SHUTDOWN_RETRY.
    # A later retry after _rpc_shutdown_ready (e.g. after commit_shutdown failed before broadcast)
    # is also an idempotent no-op with zero broadcasts.
    started = threading.Event()
    release = threading.Event()
    comm = _Comm([[None, None]])
    worker = _rpc_worker(comm)
    worker.base_outcomes = [None]
    t_err: list[BaseException] = []
    second_done = threading.Event()

    def _run_first():
        try:
            with worker._rpc_shutdown_lock:
                started.set()
                release.wait(timeout=5.0)
                worker._rpc_shutdown_attempted = True
                worker._rpc_shutdown_converged = True
                worker._rpc_shutdown_ready = True
        except BaseException as exc:
            t_err.append(exc)

    def _run_second():
        try:
            worker.shutdown()
        except BaseException as exc:
            t_err.append(exc)
        finally:
            second_done.set()

    th1 = threading.Thread(target=_run_first)
    th1.start()
    assert started.wait(timeout=2.0)
    th2 = threading.Thread(target=_run_second)
    th2.start()
    assert not second_done.wait(timeout=0.05)
    release.set()
    th1.join(timeout=2.0)
    th2.join(timeout=2.0)
    assert second_done.is_set()
    assert not t_err
    assert comm.broadcasts == []

    # Repeat shutdown() after _rpc_shutdown_ready is True must not broadcast _RPC_SHUTDOWN_RETRY.
    worker.shutdown()
    assert comm.broadcasts == []


def test_rpc_worker_collective_shutdown_aborts_pending_requests_before_base_shutdown():
    events: list[object] = []
    comm = _Comm([[None, None]])
    worker = _rpc_worker(comm)
    worker.engine = object()
    worker._results = {101: object(), 102: object(), 103: object()}

    def _abort_request(client_id):
        events.append(("abort", client_id))
        if client_id == 102:
            raise RuntimeError("transient cancel failure")

    worker.abort_request = _abort_request

    orig_base_shutdown = _BaseWorker.shutdown

    def _recording_base_shutdown(self):
        events.append("base_shutdown")
        orig_base_shutdown(self)

    worker.base_outcomes = [None]
    _BaseWorker.shutdown = _recording_base_shutdown
    try:
        worker.shutdown()
    finally:
        _BaseWorker.shutdown = orig_base_shutdown

    assert events == [
        ("abort", 101),
        ("abort", 102),
        ("abort", 103),
        "base_shutdown",
    ]
    assert worker._rpc_shutdown_ready is True


def test_rpc_worker_shutdown_closes_admission_and_waits_for_inflight_submits():
    events: list[object] = []
    inflight_entered = threading.Event()
    release_inflight = threading.Event()
    shutdown_done = threading.Event()
    errors: list[BaseException] = []

    comm = _Comm([[None, None]])
    worker = _rpc_worker(comm)
    worker.engine = object()
    worker._results = {}
    worker._client_id_to_request_id = {}
    worker._response_queue = queue.Queue()
    worker._await_response_helper = SimpleNamespace(temp_error_responses=queue.Queue())
    worker.base_outcomes = [None]

    def _submit_hook(request):
        worker._results[request.id] = object()
        events.append(("submit_enter", request.id))
        inflight_entered.set()
        assert release_inflight.wait(timeout=5.0)
        with worker._results_lock:
            worker._client_id_to_request_id[request.id] = 9001
        events.append(("submit_registered", request.id, 9001))
        return "ok"

    worker.submit_hook = _submit_hook
    worker.abort_request = lambda cid: events.append(
        ("abort", cid, worker._client_id_to_request_id.get(cid))
    )

    orig_base_shutdown = _BaseWorker.shutdown

    def _recording_base_shutdown(self):
        events.append("base_shutdown")
        orig_base_shutdown(self)

    req_inflight = SimpleNamespace(id=501, multimodal_params=None, disaggregated_params=None)
    released_handles: list[str] = []
    req_late = SimpleNamespace(
        id=502,
        multimodal_params=SimpleNamespace(
            release_handles=lambda: released_handles.append("mm_released"),
            multimodal_data=None,
            _require_verified_handles=False,
        ),
        disaggregated_params=None,
    )

    def _run_inflight():
        try:
            assert worker.submit(req_inflight) == "ok"
        except BaseException as exc:
            errors.append(exc)

    def _run_shutdown():
        try:
            worker.shutdown()
        except BaseException as exc:
            errors.append(exc)
        finally:
            shutdown_done.set()

    _BaseWorker.shutdown = _recording_base_shutdown
    try:
        t_submit = threading.Thread(target=_run_inflight)
        t_submit.start()
        assert inflight_entered.wait(timeout=5.0)

        t_shutdown = threading.Thread(target=_run_shutdown)
        t_shutdown.start()

        # Wait until shutdown has closed admission while waiting on the in-flight submit.
        deadline = __import__("time").monotonic() + 5.0
        while not worker._rpc_admission_closed:
            assert __import__("time").monotonic() < deadline
            __import__("time").sleep(0.005)
        assert not shutdown_done.wait(timeout=0.05)

        # New submits arriving while shutdown waits are refused immediately without reaching base submit.
        assert worker.submit(req_late) is None
        err_resp = worker._await_response_helper.temp_error_responses.get_nowait()
        assert (err_resp.client_id, err_resp.error_msg, err_resp.request_id) == (
            502,
            "Worker is shutting down",
            502,
        )
        assert released_handles == ["mm_released"]
        assert 502 not in worker._results

        # Releasing the in-flight submit lets it register request_id before shutdown aborts and drains.
        release_inflight.set()
        t_submit.join(timeout=5.0)
        t_shutdown.join(timeout=5.0)
        assert shutdown_done.is_set()
        assert not errors
    finally:
        _BaseWorker.shutdown = orig_base_shutdown

    assert events == [
        ("submit_enter", 501),
        ("submit_registered", 501, 9001),
        ("abort", 501, 9001),
        "base_shutdown",
    ]
    assert worker._rpc_shutdown_ready is True

    # Without a response queue, closed admission raises RequestError directly.
    worker._response_queue = None
    with pytest.raises(_RequestError, match="Worker is shutting down"):
        worker.submit(SimpleNamespace(id=503, multimodal_params=None, disaggregated_params=None))


def test_rpc_worker_shutdown_unblocks_when_inflight_submit_raises_and_keeps_gate_closed_on_retry():
    inflight_entered = threading.Event()
    release_inflight = threading.Event()
    shutdown_done = threading.Event()
    submit_errors: list[BaseException] = []
    shutdown_errors: list[BaseException] = []

    comm = _Comm([["RuntimeError: first shutdown failed", None], [None, None]])
    worker = _rpc_worker(comm)
    worker.engine = object()
    worker._results = {}
    worker._response_queue = queue.Queue()
    worker._await_response_helper = SimpleNamespace(temp_error_responses=queue.Queue())
    worker.base_outcomes = [RuntimeError("first shutdown failed"), None]

    def _failing_submit(request):
        inflight_entered.set()
        assert release_inflight.wait(timeout=5.0)
        raise RuntimeError("enqueue exploded")

    worker.submit_hook = _failing_submit

    def _run_submit():
        try:
            worker.submit(
                SimpleNamespace(id=601, multimodal_params=None, disaggregated_params=None)
            )
        except BaseException as exc:
            submit_errors.append(exc)

    def _run_shutdown():
        try:
            worker.shutdown()
        except BaseException as exc:
            shutdown_errors.append(exc)
        finally:
            shutdown_done.set()

    t_submit = threading.Thread(target=_run_submit)
    t_submit.start()
    assert inflight_entered.wait(timeout=5.0)

    t_shutdown = threading.Thread(target=_run_shutdown)
    t_shutdown.start()

    deadline = __import__("time").monotonic() + 5.0
    while not worker._rpc_admission_closed:
        assert __import__("time").monotonic() < deadline
        __import__("time").sleep(0.005)
    assert not shutdown_done.wait(timeout=0.05)

    release_inflight.set()
    t_submit.join(timeout=5.0)
    t_shutdown.join(timeout=5.0)
    assert len(submit_errors) == 1 and "enqueue exploded" in str(submit_errors[0])
    assert len(shutdown_errors) == 1 and "first shutdown failed" in str(shutdown_errors[0])
    assert worker._rpc_inflight_submits == 0
    assert worker._rpc_admission_closed is True

    # Admission stays closed between failed collective shutdown and retry.
    assert (
        worker.submit(SimpleNamespace(id=602, multimodal_params=None, disaggregated_params=None))
        is None
    )
    err_resp = worker._await_response_helper.temp_error_responses.get_nowait()
    assert err_resp.client_id == 602
    assert err_resp.error_msg == "Worker is shutting down"

    worker.shutdown()
    assert worker._rpc_shutdown_ready is True
    assert comm.broadcasts == ["retry"]


def test_rpc_proxy_timeout_keeps_shutdown_gate_closed():
    # An RPCTimeout / TimeoutError during collective shutdown leaves worker state unknown:
    # the proxy must NOT reopen _shutdown_event to an overlapping retry, and must immediately
    # transition to terminal abort (owned session) or abandon (external session) + close
    # rpc_client so resources are never stranded on subsequent idempotent shutdown() calls.
    class RPCTimeout(TimeoutError):
        pass

    # 1) Owned MPI session: bounded shutdown_abort() + rpc_client.close(), no retry on repeat call.
    calls_owned = []
    aborted: list[str] = []
    proxy_owned = _rpc_proxy()
    proxy_owned._shutdown_event = threading.Event()
    proxy_owned._owns_mpi_session = True
    proxy_owned.rpc_client = _RpcClient(calls_owned, RPCTimeout("timed out waiting for shutdown"))
    proxy_owned.main_loop = None
    proxy_owned.main_loop_task_obj = None
    proxy_owned.main_loop_thread = None
    proxy_owned.mpi_session = SimpleNamespace(
        shutdown_abort=lambda *, reason=None: aborted.append(str(reason))
    )

    with pytest.raises(RPCTimeout):
        proxy_owned.shutdown()

    assert proxy_owned._shutdown_event.is_set()
    assert aborted == ["Collective RPC shutdown timed out"]
    assert proxy_owned.mpi_session is None
    assert calls_owned == [("cleanup", True, 300.0), ("close", True, None)]
    # Repeat shutdown() is an idempotent no-op and never broadcasts an overlapping retry.
    proxy_owned.shutdown()
    assert calls_owned == [("cleanup", True, 300.0), ("close", True, None)]

    # 2) Externally owned MPI session: release_exit_joins() + rpc_client.close(), no retry.
    calls_ext = []
    released: list[bool] = []
    proxy_ext = _rpc_proxy()
    proxy_ext._shutdown_event = threading.Event()
    proxy_ext._owns_mpi_session = False
    proxy_ext.rpc_client = _RpcClient(calls_ext, RPCTimeout("timed out waiting for shutdown"))
    proxy_ext.main_loop = None
    proxy_ext.main_loop_task_obj = None
    proxy_ext.main_loop_thread = None
    proxy_ext.mpi_session = SimpleNamespace(release_exit_joins=lambda: released.append(True))

    with pytest.raises(RPCTimeout):
        proxy_ext.shutdown()

    assert proxy_ext._shutdown_event.is_set()
    assert released == [True]
    assert proxy_ext.mpi_session is None
    assert calls_ext == [("cleanup", True, 300.0), ("close", True, None)]
    proxy_ext.shutdown()
    assert calls_ext == [("cleanup", True, 300.0), ("close", True, None)]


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
        {
            "_uses_collective_shutdown",
            "shutdown_remote",
            "shutdown",
            "_shutdown_rank_local",
            "_abort_or_abandon_resources",
        },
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
