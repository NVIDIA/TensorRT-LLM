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
    namespace = {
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
    namespace = {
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
