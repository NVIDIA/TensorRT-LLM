# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU ownership and cleanup contracts; real NCCL ordering needs GPU validation."""

from __future__ import annotations
import __future__

import ast
import contextlib
import gc
import importlib.util
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.cpu_only
_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(events=[], device=0, retired=True, stack=[], policy="split")

    class Lease:
        pass

    def record(name: str, *args: Any) -> None:
        state.events.append((name, *args))

    def push(mode: str, owner: int) -> None:
        state.stack.append((mode, owner))
        record(mode, owner)

    def pop() -> None:
        state.stack.pop()
        record("pop")

    def create() -> int:
        record("create")
        return 7

    def lease(owner: int) -> Lease:
        record("lease", owner)
        return Lease()

    def retire(owner: int) -> bool:
        record("retire", owner)
        return state.retired

    cuda = SimpleNamespace(
        current_device=lambda: state.device,
        synchronize=lambda device: record("sync", device),
        empty_cache=lambda: record("empty_cache"),
    )
    ops = SimpleNamespace(
        nccl_graph_comm_isolation_enabled=lambda: state.policy == "split",
        nccl_graph_transition_sync_enabled=lambda: state.policy == "sync",
        create_nccl_graph_comm_owner=create,
        push_nccl_graph_warmup=lambda owner: push("warmup", owner),
        push_nccl_graph_capture=lambda owner: push("capture", owner),
        pop_nccl_graph_comm_owner=pop,
        lease_nccl_graph_communicators=lease,
        release_nccl_graph_comm_owner=retire,
    )
    state.torch = SimpleNamespace(cuda=cuda, ops=SimpleNamespace(trtllm=ops))
    spec = importlib.util.spec_from_file_location(
        "tested_nccl_utils", _ROOT / "tensorrt_llm/_torch/nccl_utils.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "torch", state.torch)
        spec.loader.exec_module(module)
    state.module = module
    state.owner = module.NcclGraphCommunicators()
    return state


def test_preparation_and_capture_restore_nested_scopes(runtime: SimpleNamespace) -> None:
    with runtime.owner.prepare():
        assert runtime.module.preparing_nccl_communicators() is runtime.owner
        with runtime.owner.capturing():
            assert runtime.stack == [("warmup", 7), ("capture", 7)]
        assert runtime.stack == [("warmup", 7)]
    assert runtime.stack == []
    assert runtime.module.preparing_nccl_communicators() is None
    assert runtime.events == [
        ("sync", 0),
        ("create",),
        ("warmup", 7),
        ("capture", 7),
        ("pop",),
        ("sync", 0),
        ("pop",),
    ]


def test_failed_capture_restores_scope_and_retains_owner(runtime: SimpleNamespace) -> None:
    with pytest.raises(ValueError, match="capture failed"):
        with runtime.owner.prepare(), runtime.owner.capturing():
            raise ValueError("capture failed")
    assert runtime.owner._owner == 7
    assert runtime.stack == []
    assert not any(event[0] == "retire" for event in runtime.events)


def test_graph_holds_native_lease_after_python_owner_dies(runtime: SimpleNamespace) -> None:
    graph = SimpleNamespace(reset=lambda: None)
    with runtime.owner.prepare():
        runtime.owner.retain(graph)
    lease = weakref.ref(graph._nccl_communicator_lease)
    runtime.owner = None
    gc.collect()
    assert lease() is not None
    runtime.module.NcclGraphCommunicators.reset(graph)
    assert lease() is None
    assert not any(event[0] == "retire" for event in runtime.events)


def test_failed_graph_reset_keeps_lease(runtime: SimpleNamespace) -> None:
    def fail() -> None:
        raise RuntimeError("reset failed")

    graph = SimpleNamespace(reset=fail)
    with runtime.owner.prepare():
        runtime.owner.retain(graph)
    lease = graph._nccl_communicator_lease
    with pytest.raises(RuntimeError, match="reset failed"):
        runtime.owner.reset(graph)
    assert graph._nccl_communicator_lease is lease


def test_retirement_retries_while_native_leases_live(runtime: SimpleNamespace) -> None:
    with runtime.owner.prepare():
        pass
    runtime.retired = False
    runtime.owner.release()
    assert runtime.owner._owner == 7
    runtime.retired = True
    runtime.owner.release()
    assert runtime.owner._owner is None
    assert runtime.owner._device is None


def test_disabled_owner_does_no_cuda_or_native_work(runtime: SimpleNamespace) -> None:
    owner = runtime.module.NcclGraphCommunicators(enabled=False)
    graph = SimpleNamespace()
    with owner.prepare(), owner.capturing():
        owner.retain(graph)
    owner.synchronize()
    owner.release()
    assert runtime.events == []
    assert not hasattr(graph, "_nccl_communicator_lease")


def test_owner_cannot_switch_cuda_devices(runtime: SimpleNamespace) -> None:
    with runtime.owner.prepare():
        pass
    runtime.device = 1
    with pytest.raises(RuntimeError, match="one CUDA device"):
        with runtime.owner.prepare():
            pytest.fail("device change must fail before entering scope")
    assert runtime.owner._device == 0
    assert runtime.stack == []


def _runner_methods(runtime: SimpleNamespace, class_name: str) -> type:
    source = _ROOT / "tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py"
    original = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    original.body = [
        node
        for node in original.body
        if isinstance(node, ast.FunctionDef) and node.name in {"capture", "clear", "retire_graphs"}
    ]
    for node in original.body:
        node.decorator_list = []
    namespace: dict[str, Any] = {
        "torch": runtime.torch,
        "contextlib": contextlib,
        "release_nccl_window_graph_owner": lambda pool: runtime.events.append(("pool",)),
    }
    module = ast.fix_missing_locations(ast.Module(body=[original], type_ignores=[]))
    exec(
        compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace
    )
    return namespace[class_name]


@pytest.mark.parametrize("class_name", ["CUDAGraphRunner", "EncoderCUDAGraphRunner"])
def test_capture_prepares_before_delegating(runtime: SimpleNamespace, class_name: str) -> None:
    runner = _runner_methods(runtime, class_name)()
    runner._nccl_graph_comms = runtime.owner

    def capture(*args: Any) -> int:
        assert runtime.stack == [("warmup", 7)]
        return 42

    runner._capture = capture
    assert runner.capture("key", None, {}) == 42
    assert runtime.stack == []


@pytest.mark.parametrize("failure", [None, "sync", "reset"])
def test_clear_drains_then_resets_then_retires(
    runtime: SimpleNamespace, failure: str | None
) -> None:
    runner = _runner_methods(runtime, "EncoderCUDAGraphRunner")()
    runner._nccl_graph_comms = runtime.owner

    def reset() -> None:
        runtime.events.append(("reset",))
        if failure == "reset":
            raise RuntimeError("reset")

    graph = SimpleNamespace(reset=reset)
    with runtime.owner.prepare():
        runtime.owner.retain(graph)
    runtime.events.clear()
    runner.memory_pool = (1, 2)
    runner.graphs = {"key": graph}
    runner.graph_outputs = {}
    runner.graph_metadata = {}
    if failure == "sync":

        def fail_sync(device: int) -> None:
            raise RuntimeError("sync")

        runtime.torch.cuda.synchronize = fail_sync
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            runner.clear()
        assert runtime.owner._owner == 7
        assert hasattr(graph, "_nccl_communicator_lease")
        assert not any(event[0] == "retire" for event in runtime.events)
    else:
        runner.clear()
        assert runtime.events == [
            ("sync", 0),
            ("reset",),
            ("pool",),
            ("retire", 7),
            ("empty_cache",),
        ]
        assert not hasattr(graph, "_nccl_communicator_lease")


def test_late_break_capture_keeps_owner_and_steady_replay_is_async(
    runtime: SimpleNamespace,
) -> None:
    source = _ROOT / "tensorrt_llm/_torch/pyexecutor/breakable_cuda_graph/breakable_cuda_graph.py"
    original = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "_GraphedBreak"
    )

    class Graph:
        def capture_begin(self, **kwargs: Any) -> None:
            assert runtime.stack == [("warmup", 7), ("capture", 7)]
            assert not gc.isenabled()

        def capture_end(self) -> None:
            assert not gc.isenabled()

        def replay(self) -> None:
            runtime.events.append(("replay",))

        def reset(self) -> None:
            runtime.events.append(("reset",))

    runtime.torch.cuda.CUDAGraph = Graph
    namespace: dict[str, Any] = {
        "torch": runtime.torch,
        "nullcontext": contextlib.nullcontext,
        "preparing_nccl_communicators": runtime.module.preparing_nccl_communicators,
        "NcclGraphCommunicators": runtime.module.NcclGraphCommunicators,
        "contextlib": contextlib,
        "gc": gc,
        "_capture_gc_lock": threading.Lock(),
        "_capture_gc_depth": 0,
        "_capture_gc_was_enabled": False,
    }
    window_source = _ROOT / "tensorrt_llm/_torch/nccl_window_graph.py"
    defer_gc = next(
        node
        for node in ast.parse(window_source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "defer_capture_gc"
    )
    module = ast.fix_missing_locations(ast.Module(body=[defer_gc, original], type_ignores=[]))
    exec(
        compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace
    )
    calls = []
    with runtime.owner.prepare():
        graph_break = namespace["_GraphedBreak"](
            lambda: pytest.fail("capture must use the graph body"),
            lambda: calls.append(tuple(runtime.stack)),
            lambda: 1,
        )
    runtime.events.clear()
    gc_was_enabled = gc.isenabled()
    graph_break(capture_pool=(1, 2))
    assert gc.isenabled() == gc_was_enabled
    assert calls == [(("warmup", 7),), (("warmup", 7), ("capture", 7))]
    graph = graph_break.graphs[1]
    lease = weakref.ref(graph._nccl_communicator_lease)
    assert lease() is not None
    runtime.events.clear()
    graph_break(capture_pool=(1, 2))
    assert runtime.events == [("replay",)]
    graph_break.reset()
    assert lease() is None


@pytest.mark.parametrize(
    "policy,expect_wait,expect_isolation",
    [("sync", True, False), ("auto", False, False), ("split", False, True)],
)
def test_policy_selects_one_protection_strategy(
    runtime: SimpleNamespace, policy: str, expect_wait: bool, expect_isolation: bool
) -> None:
    runtime.policy = policy
    comms = runtime.module.NcclGraphCommunicators()
    sync = runtime.module.NcclForwardSync()
    stream = SimpleNamespace(
        cuda_stream=1,
        device=SimpleNamespace(index=0),
        synchronize=lambda: runtime.events.append(("transition_wait",)),
    )
    runtime.torch.cuda.current_stream = lambda: stream
    sync.synchronize(graph=True)
    sync.synchronize(graph=False)
    assert (("transition_wait",) in runtime.events) is expect_wait
    runtime.events.clear()
    with comms.prepare(), comms.capturing():
        assert bool(runtime.stack) is expect_isolation
    assert (("create",) in runtime.events) is expect_isolation
    if not expect_isolation:
        assert runtime.events == []


def _piecewise_runner(runtime: SimpleNamespace, owner: Any = None) -> Any:
    source = _ROOT / "tensorrt_llm/_torch/compilation/piecewise_optimizer.py"
    original = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "PiecewiseRunner"
    )
    runtime.capturing = False
    runtime.attrs = {}

    class Graph:
        def reset(self) -> None:
            runtime.events.append(("reset",))
            if getattr(runtime, "fail_reset", False):
                raise RuntimeError("reset")

        def replay(self) -> None:
            runtime.events.append(("replay",))

    @contextlib.contextmanager
    def capture(graph: Any, pool: Any) -> Any:
        assert runtime.stack[-1] == ("capture", 7)
        runtime.capturing = True
        try:
            yield
        finally:
            runtime.capturing = False

    runtime.torch.Tensor = type("Tensor", (), {})
    runtime.torch.cuda.CUDAGraph = Graph
    runtime.torch.cuda.current_stream = lambda: "stream"
    runtime.torch.cuda.is_current_stream_capturing = lambda: runtime.capturing

    def entry(shape: int, **kwargs: Any) -> Any:
        return SimpleNamespace(
            shape=shape,
            compiled=False,
            warmup_count=0,
            cuda_graph=None,
            input_addresses=None,
            output_addresses=None,
            output=None,
            **kwargs,
        )

    namespace: dict[str, Any] = {
        "torch": runtime.torch,
        "Entry": entry,
        "NcclGraphCommunicators": runtime.module.NcclGraphCommunicators,
        "preparing_nccl_communicators": runtime.module.preparing_nccl_communicators,
        "get_piecewise_cuda_graph_flag": lambda: True,
        "get_per_request_prefill_cuda_graph_flag": lambda: True,
        "get_capture_piecewise_cuda_graph_flag": lambda: True,
        "set_piecewise_running": lambda _: None,
        "get_model_extra_attrs": lambda: runtime.attrs,
        "nccl_window_graph_capture": capture,
        "make_weak_ref": lambda output: output,
        "enable_llm_debug": lambda: False,
        "_PWCG_NVTX_PROBE": False,
        "patch": patch,
    }
    module = ast.fix_missing_locations(ast.Module(body=[original], type_ignores=[]))
    exec(
        compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace
    )

    def body() -> list:
        if runtime.capturing:
            assert runtime.stack[-1] == ("capture", 7)
            runtime.events.append(("captured_body",))
        else:
            runtime.events.append(("eager_body",))
        return []

    options = {} if owner is None else {"nccl_graph_comms": owner}
    return namespace["PiecewiseRunner"](
        graph=None,
        name="piece",
        compile_time_num_tokens=1,
        runtime_num_tokens_idx=None,
        capture_num_tokens=[1],
        graph_pool_handle=(1, 2),
        default_callable=body,
        enable_inductor=False,
        is_first_runner=True,
        is_last_runner=True,
        **options,
    )


def _capture_piece(runner: Any) -> Any:
    for _ in range(runner.WARMUP_STEPS + 1):
        runner()
    return runner.entries[1].cuda_graph


def test_piecewise_capture_owns_comms_and_eager_miss_is_async(runtime: SimpleNamespace) -> None:
    runner = _piecewise_runner(runtime)
    graph = _capture_piece(runner)
    assert graph is not None
    assert hasattr(graph, "_nccl_communicator_lease")
    assert runtime.stack == []
    assert sum(event[0] == "create" for event in runtime.events) == 1
    assert sum(event[0] == "captured_body" for event in runtime.events) == 1
    runtime.events.clear()
    runner()
    runner.compile_time_num_tokens = 2
    runner()
    assert runtime.events == [("replay",), ("eager_body",)]
    runner.clear_cuda_graphs()
    assert not hasattr(graph, "_nccl_communicator_lease")
    assert runner._nccl_graph_comms._owner is None


def test_piecewise_nested_capture_uses_outer_owner(runtime: SimpleNamespace) -> None:
    runner = _piecewise_runner(runtime)
    _capture_piece(runner)
    with runtime.owner.prepare(), runtime.owner.capturing():
        runtime.events.clear()
        runtime.capturing = True
        try:
            runner()
        finally:
            runtime.capturing = False
        assert runtime.events == [("captured_body",)]


def _piecewise_backend(runtime: SimpleNamespace, runners: list[Any]) -> Any:
    source = _ROOT / "tensorrt_llm/_torch/compilation/backend.py"
    original = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "Backend"
    )
    original.body = [
        node
        for node in original.body
        if isinstance(node, ast.FunctionDef) and node.name == "clear_piecewise_cuda_graphs"
    ]
    runtime.torch.cuda.graph_pool_handle = lambda: (3, 4)
    namespace: dict[str, Any] = {
        "torch": runtime.torch,
        "release_nccl_window_graph_owner": lambda pool: runtime.events.append(("pool", pool)),
    }
    module = ast.fix_missing_locations(ast.Module(body=[original], type_ignores=[]))
    exec(
        compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace
    )
    backend = namespace["Backend"]()
    backend._piecewise_runners = runners
    backend._piecewise_nccl_comms = runtime.owner
    return backend


@pytest.mark.parametrize("release", [True, False])
def test_piecewise_backend_resets_every_graph_before_retirement(
    runtime: SimpleNamespace, release: bool
) -> None:
    runners = [_piecewise_runner(runtime, runtime.owner) for _ in range(2)]
    graphs = [_capture_piece(runner) for runner in runners]
    assert sum(event[0] == "create" for event in runtime.events) == 1
    backend = _piecewise_backend(runtime, runners)
    runtime.events.clear()
    backend.clear_piecewise_cuda_graphs(release_nccl_window_owners=release)
    expected = [("sync", 0), ("reset",), ("reset",)]
    if release:
        expected += [("pool", (1, 2)), ("retire", 7)]
    assert runtime.events == expected
    assert all(not hasattr(graph, "_nccl_communicator_lease") for graph in graphs)
    assert all(runner.entries[1].warmup_count == 0 for runner in runners)
    assert all(runner.graph_pool_handle == (3, 4) for runner in runners)
    if not release:
        assert runtime.owner._owner == 7
        for runner in runners:
            _capture_piece(runner)
        assert sum(event[0] == "create" for event in runtime.events) == 0


def test_piecewise_failed_reset_preserves_lease_and_owner(runtime: SimpleNamespace) -> None:
    runner = _piecewise_runner(runtime, runtime.owner)
    graph = _capture_piece(runner)
    backend = _piecewise_backend(runtime, [runner])
    runtime.fail_reset = True
    runtime.events.clear()
    with pytest.raises(RuntimeError, match="reset"):
        backend.clear_piecewise_cuda_graphs()
    assert hasattr(graph, "_nccl_communicator_lease")
    assert runtime.owner._owner == 7
    assert not any(event[0] == "retire" for event in runtime.events)


def test_piecewise_outer_preparation_warms_outer_owner(runtime: SimpleNamespace) -> None:
    runner = _piecewise_runner(runtime)
    with runtime.owner.prepare():
        runtime.events.clear()
        runner()
        assert runtime.stack == [("warmup", 7)]
        assert runtime.events == [("eager_body",)]
        assert runner.entries[1].warmup_count == 0
        assert runner._nccl_graph_comms._owner is None


def test_piecewise_capture_failure_keeps_owner_and_can_retry(runtime: SimpleNamespace) -> None:
    runner = _piecewise_runner(runtime, runtime.owner)
    for _ in range(runner.WARMUP_STEPS):
        runner()
    original = runner.entries[1].callable

    def fail() -> None:
        assert runtime.capturing
        raise RuntimeError("capture")

    runner.entries[1].callable = fail
    with pytest.raises(RuntimeError, match="capture"):
        runner()
    assert runtime.stack == []
    assert runner.entries[1].cuda_graph is None
    assert runtime.owner._owner == 7
    runner.entries[1].callable = original
    runner()
    assert hasattr(runner.entries[1].cuda_graph, "_nccl_communicator_lease")
