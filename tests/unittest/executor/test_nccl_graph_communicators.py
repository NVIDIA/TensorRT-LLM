# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU ownership and cleanup contracts; real NCCL ordering needs GPU validation."""

from __future__ import annotations
import __future__

import ast
import bisect
import contextlib
import gc
import importlib.util
import sys
import threading
import weakref
from collections import namedtuple
from collections.abc import Iterator
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.cpu_only
_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(
        events=[],
        device=0,
        retired=True,
        stack=[],
        policy="split",
        next_owner=7,
        capture_scopes=[],
        capturing=False,
    )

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
        owner = state.next_owner
        state.next_owner += 1
        record("create")
        return owner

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
        is_current_stream_capturing=lambda: state.capturing,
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
        push_nccl_graph_profiling=lambda: record("profile_push"),
        pop_nccl_graph_profiling=lambda: record("profile_pop"),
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


@pytest.mark.parametrize("fail", [False, True])
def test_profiling_scope_restores_permission_without_waiting(
    runtime: SimpleNamespace, fail: bool
) -> None:
    error = pytest.raises(ValueError, match="profile failed") if fail else contextlib.nullcontext()
    with error:
        with runtime.module.nccl_graph_profiling():
            runtime.events.append(("profile",))
            if fail:
                raise ValueError("profile failed")
    assert runtime.events == [("profile_push",), ("profile",), ("profile_pop",)]


def test_profiling_scope_cannot_be_enabled_inside_capture(runtime: SimpleNamespace) -> None:
    runtime.capturing = True
    with pytest.raises(RuntimeError, match="outside CUDA capture"):
        with runtime.module.nccl_graph_profiling():
            pytest.fail("Must reject before profiling code runs")
    assert runtime.events == []


def test_nccl_graph_mixing_profiling_scope_does_not_query_cuda(runtime: SimpleNamespace) -> None:
    runtime.policy = "nccl_graph_mixing"
    runtime.torch.cuda.is_current_stream_capturing = lambda: pytest.fail("Unexpected CUDA query")
    with runtime.module.nccl_graph_profiling():
        pass
    assert runtime.events == []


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


def _runner_methods(
    runtime: SimpleNamespace, class_name: str, *, capture_globals: dict[str, Any] | None = None
) -> type:
    filename = (
        "breakable_cuda_graph_runner.py"
        if class_name == "BreakableCUDAGraphRunner"
        else "cuda_graph_runner.py"
    )
    source = _ROOT / "tensorrt_llm/_torch/pyexecutor" / filename
    original = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    methods = [
        node
        for node in original.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"capture", "_capture", "clear", "retire_graphs"}
    ]
    original.body = list(methods)
    for node in methods:
        node.decorator_list = []
    namespace: dict[str, Any] = {
        "torch": runtime.torch,
        "contextlib": contextlib,
        "release_guard": contextlib.nullcontext,
        "os": SimpleNamespace(environ={}),
        "CUDAGraphRunner": SimpleNamespace(_drop_retired_block_offset_copies=lambda _: None),
        "nccl_window_graph_owner": lambda _: contextlib.nullcontext(),
        "release_nccl_window_graph_owner": lambda pool: runtime.events.append(("pool",)),
    }
    definitions: list[ast.stmt] = [original]
    if class_name == "BreakableCUDAGraphRunner":
        definitions.insert(
            0,
            next(
                node
                for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.ClassDef) and node.name == "BreakableCUDAGraphRunnerState"
            ),
        )
        namespace["Enum"] = Enum
    if capture_globals is not None:
        namespace.update(capture_globals)
    module = ast.fix_missing_locations(ast.Module(body=definitions, type_ignores=[]))
    exec(
        compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace
    )
    return namespace[class_name]


@pytest.mark.parametrize(
    "class_name,allow_steady",
    [("CUDAGraphRunner", False), ("CUDAGraphRunner", True), ("EncoderCUDAGraphRunner", None)],
)
def test_capture_prepares_before_delegating(
    runtime: SimpleNamespace, class_name: str, allow_steady: bool | None
) -> None:
    runner = _runner_methods(runtime, class_name)()
    runner._nccl_graph_comms = runtime.owner

    def capture(*args: Any) -> int:
        assert runtime.stack == [("warmup", 7)]
        if allow_steady is not None:
            assert args[-1] is allow_steady
        return 42

    runner._capture = capture
    kwargs = {} if allow_steady is None else {"allow_steady": allow_steady}
    assert runner.capture("key", None, {}, **kwargs) == 42
    assert runtime.stack == []


def _capture_body_runner(runtime: SimpleNamespace, class_name: str) -> Any:
    runtime.capturing = False
    runtime.created_graphs = []

    class Graph:
        def __init__(self) -> None:
            runtime.created_graphs.append(self)

        def pool(self) -> tuple[int, int]:
            return (1, 2)

        def reset(self) -> None:
            runtime.events.append(("reset",))

    class Tensor:
        def __getitem__(self, index: object) -> "Tensor":
            return self

    @contextlib.contextmanager
    def capture(*args: Any, **kwargs: Any) -> Iterator[None]:
        assert runtime.stack == [
            ("warmup", runtime.owner._owner),
            ("capture", runtime.owner._owner),
        ]
        runtime.capturing = True
        try:
            yield
        finally:
            runtime.capturing = False

    stream = SimpleNamespace(cuda_stream=1)
    runtime.torch.cuda.CUDAGraph = Graph
    runtime.torch.cuda.current_stream = lambda: stream
    runtime.torch.cuda.stream = lambda _: contextlib.nullcontext()
    runtime.torch.cuda.graph_pool_handle = lambda: (1, 2)
    runtime.torch.cuda.synchronize = lambda device=0: runtime.events.append(("sync", device))
    runtime.torch.is_tensor = lambda output: isinstance(output, Tensor)
    runtime.output = Tensor()
    capture_globals = {
        "with_multi_stream": lambda _: contextlib.nullcontext(),
        "piecewise_cuda_graph": lambda _: contextlib.nullcontext(),
        "discard_nccl_window_tensor_outputs": lambda _: contextlib.nullcontext(),
        "nccl_window_graph_capture": capture,
        "make_weak_ref": lambda output: output,
        "_save_spec_decode_capture_state": lambda *_, **__: None,
        "_restore_spec_decode_capture_state": lambda *_: None,
        "_capture_warmup_steps": lambda runner: runner.WARMUP_STEPS,
        "HOSTFUNC_USER_DATA_HANDLES": [],
        "QSASparseAttentionConfig": type("QSASparseAttentionConfig", (), {}),
        "_STRICT_BUFFER_CHECK": False,
        "step_inputs": SimpleNamespace(capture_prologue=lambda: None),
        "device_copy": SimpleNamespace(capture_prologue=lambda: None),
        "bisect": bisect,
        "promote_synchronized_nccl_window_releases": lambda: None,
        "timing_metric": lambda *_: contextlib.nullcontext(),
        "enable_parent_moe_graph": contextlib.nullcontext,
        "enable_breakable_cuda_graph": capture,
        "BreakableCUDAGraph": Graph,
    }
    runner_type = _runner_methods(runtime, class_name, capture_globals=capture_globals)
    runner = runner_type()
    runner._nccl_graph_comms = runtime.owner
    runner.WARMUP_STEPS = 1
    runner.is_warmup_only = False
    runner.memory_pool = (1, 2)
    runner.graphs = {}
    runner.graph_outputs = {}
    runner.graph_metadata = {}
    if class_name == "CUDAGraphRunner":
        runner.config = SimpleNamespace(use_mrope=False)
        runner.shared_static_tensors = {"input_ids": Tensor(), "position_ids": Tensor()}
        runner._get_num_tokens_for_key = lambda _: 1
        runner.skip_capture_warmup = False
        runner._multistep_key_eligible = lambda _: False
        runner.sparse_config = None
        runner._pre_replay_hooks = []
        runner._priority_capture_stream = lambda: stream
    elif class_name == "EncoderCUDAGraphRunner":
        runner.feature_mode = False
        runner._prepare_token_capture = lambda key, inputs: (inputs, None)
        runner._get_capture_stream = lambda: stream
        runner._contains_nested_tensor = lambda _: False
    else:
        runner._state = runner_type._capture.__globals__["BreakableCUDAGraphRunnerState"].IDLE
        runner._metrics = {}
        runner.CUDA_GRAPH_WARMUP_METRIC = "warmup"
        runner.CUDA_GRAPH_CAPTURE_METRIC = "capture"
        runner._capture_on_current_stream = True
        runner._capture_stream = None
        runner._memory_pool = None
        runner._graphs = {}
        runner._outputs = {}
        runner._captured_num_tokens = []
        runner.warmup = lambda forward, inputs: forward()
    return runner


@pytest.mark.parametrize(
    "class_name", ["CUDAGraphRunner", "EncoderCUDAGraphRunner", "BreakableCUDAGraphRunner"]
)
def test_actual_capture_body_attaches_graph_lease(
    runtime: SimpleNamespace, class_name: str
) -> None:
    runner = _capture_body_runner(runtime, class_name)
    inputs = {"attn_metadata": object()}
    calls = []

    def forward(capture_inputs: dict[str, object]) -> object:
        assert capture_inputs["attn_metadata"] is inputs["attn_metadata"]
        expected = [("warmup", runtime.owner._owner)]
        if runtime.capturing:
            expected.append(("capture", runtime.owner._owner))
        assert runtime.stack == expected
        calls.append("capture" if runtime.capturing else "warmup")
        return runtime.output

    if class_name == "BreakableCUDAGraphRunner":
        assert runner.capture(1, lambda: forward(inputs))
        graph = runner._graphs[1]
        output = runner._outputs[1]
    else:
        key = namedtuple("Key", "batch_size num_encoder_tokens")(1, 0)
        output = runner.capture(key, forward, inputs)
        graph = runner.graphs[key]
        assert runner.graph_outputs[key] is output
    assert output is runtime.output
    assert calls == ["warmup", "capture"]
    assert runtime.created_graphs == [graph]
    assert runtime.stack == []
    assert runtime.module.preparing_nccl_communicators() is None
    assert ("lease", runtime.owner._owner) in runtime.events
    lease = weakref.ref(graph._nccl_communicator_lease)
    assert lease() is not None
    runtime.owner.reset(graph)
    assert lease() is None


@pytest.mark.parametrize("class_name", ["CUDAGraphRunner", "EncoderCUDAGraphRunner"])
@pytest.mark.parametrize("failure", [None, "sync", "reset"])
def test_clear_drains_then_resets_then_retires(
    runtime: SimpleNamespace, failure: str | None, class_name: str
) -> None:
    runner = _runner_methods(runtime, class_name)()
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
    if class_name == "CUDAGraphRunner":
        runner._close_multistep_chain = lambda: None
        runner._drop_retired_block_offset_copies = lambda _: None
        runner.steady_graphs = SimpleNamespace(
            clear=lambda: runtime.events.append(("steady_clear",))
        )
        runner.forward_scratch_buffers = SimpleNamespace(clear_all=lambda: None)
        runner._hostfunc_graph_keys = set()
        runner._step_input_prologue_keys = {}
        runner._prologue_copiers = {}
        runner.reset_padding_dummies = lambda: None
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
        expected = [("sync", 0)]
        if class_name == "CUDAGraphRunner":
            expected += [("steady_clear",)]
        expected += [
            ("reset",),
            ("pool",),
            ("retire", 7),
            ("empty_cache",),
        ]
        assert runtime.events == expected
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
            assert runtime.stack == [("warmup", saved_owner), ("capture", saved_owner)]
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
        "release_guard": contextlib.nullcontext,
        "os": SimpleNamespace(environ={}),
        "CUDAGraphRunner": SimpleNamespace(_drop_retired_block_offset_copies=lambda _: None),
        "nccl_window_graph_owner": lambda _: contextlib.nullcontext(),
        "gc": gc,
        "_capture_gc_lock": threading.Lock(),
        "_capture_gc_depth": 0,
        "_capture_gc_was_enabled": False,
        "sys": sys,
        "threading": threading,
        "_gc_defer_lock": threading.RLock(),
        "_gc_defer_depth": 0,
        "_gc_defer_was_enabled": False,
        "_gc_deferred_enable": False,
        "_gc_enable_epoch": 0,
        "_gc_waiters": set(),
    }
    window_source = _ROOT / "tensorrt_llm/_torch/nccl_window_graph.py"
    defer_gc = next(
        node
        for node in ast.parse(window_source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "defer_capture_gc"
    )
    memory_source = ast.parse((_ROOT / "tensorrt_llm/_torch/memory_buffer_utils.py").read_text())
    gc_nodes = [
        node
        for node in memory_source.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.name in {"_DeferCyclicGC", "defer_cyclic_gc"}
        or isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_DEFER_CYCLIC_GC"
            for target in node.targets
        )
    ]
    module = ast.fix_missing_locations(
        ast.Module(body=[*gc_nodes, defer_gc, original], type_ignores=[])
    )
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
    saved_owner = runtime.owner._owner
    assert saved_owner is not None
    assert graph_break._nccl_graph_comms is runtime.owner
    other = runtime.module.NcclGraphCommunicators()
    with other.prepare():
        assert other._owner is not None
        assert other._owner != saved_owner
    runtime.events.clear()
    gc_was_enabled = gc.isenabled()
    graph_break(capture_pool=(1, 2))
    assert gc.isenabled() == gc_was_enabled
    assert calls == [
        (("warmup", saved_owner),),
        (("warmup", saved_owner), ("capture", saved_owner)),
    ]
    assert ("create",) not in runtime.events
    assert ("lease", saved_owner) in runtime.events
    assert graph_break._nccl_graph_comms is runtime.owner
    graph = graph_break.graphs[1]
    lease = weakref.ref(graph._nccl_communicator_lease)
    assert lease() is not None
    runtime.events.clear()
    graph_break(capture_pool=(1, 2))
    assert runtime.events == [("replay",)]
    graph_break.reset()
    assert lease() is None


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
        assert runtime.stack[-1][0] == "capture"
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
            assert runtime.stack[-1][0] == "capture"
            runtime.capture_scopes.append(tuple(runtime.stack))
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
        world_size=2,
        **options,
    )


def _capture_piece(runner: Any) -> Any:
    for _ in range(runner.WARMUP_STEPS + 1):
        runner()
    return runner.entries[1].cuda_graph


@pytest.mark.parametrize(
    "reason",
    [
        "unknown_tokens",
        "empty_buckets",
        "missing_bucket",
        "graphs_disabled",
        "request_graphs_disabled",
    ],
)
def test_piecewise_ineligible_calls_do_not_query_cuda(
    runtime: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    runner = _piecewise_runner(runtime)
    if reason == "unknown_tokens":
        runner.compile_time_num_tokens = None
    elif reason == "empty_buckets":
        runner.entries.clear()
    elif reason == "missing_bucket":
        runner.compile_time_num_tokens = 2
    elif reason == "graphs_disabled":
        monkeypatch.setitem(
            runner._call.__globals__, "get_piecewise_cuda_graph_flag", lambda: False
        )
    else:
        monkeypatch.setitem(
            runner._call.__globals__, "get_per_request_prefill_cuda_graph_flag", lambda: False
        )

    def unexpected_cuda_query() -> bool:
        pytest.fail("Ineligible piecewise call queried CUDA capture state")

    monkeypatch.setattr(runtime.torch.cuda, "is_current_stream_capturing", unexpected_cuda_query)
    assert runner() == []
    assert runtime.events == [("eager_body",)]


def test_piecewise_eligible_call_checks_external_capture(runtime: SimpleNamespace) -> None:
    runner = _piecewise_runner(runtime)
    output = object()
    runner.default_callable = lambda: output

    def capturing() -> bool:
        runtime.events.append(("capture_query",))
        return True

    runtime.torch.cuda.is_current_stream_capturing = capturing
    assert runner() is output
    assert runtime.events == [("capture_query",)]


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
    inner_owner = runner._nccl_graph_comms._owner
    assert inner_owner is not None
    with runtime.owner.prepare(), runtime.owner.capturing():
        outer_owner = runtime.owner._owner
        assert outer_owner is not None
        assert outer_owner != inner_owner
        runtime.events.clear()
        runtime.capture_scopes.clear()
        runtime.capturing = True
        try:
            runner()
        finally:
            runtime.capturing = False
        assert runtime.capture_scopes == [(("warmup", outer_owner), ("capture", outer_owner))]
        assert runtime.events == [("captured_body",)]
        assert runner._nccl_graph_comms._owner == inner_owner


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
        "retire_memory_buffers_for_pool": lambda pool: runtime.events.append(("retire_pool", pool)),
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
    else:
        expected += [("retire_pool", (1, 2))]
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


def _multimodal_runner(runtime: SimpleNamespace, *, world_size: int = 2) -> Any:
    source = _ROOT / "tensorrt_llm/_torch/models/multimodal_encoder_graph.py"
    original = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "MultimodalEncoderGraphRunner"
    )
    original.bases = []
    original.body = [
        node
        for node in original.body
        if isinstance(node, ast.FunctionDef) and node.name in {"__init__", "_capture_key", "clear"}
    ]
    runtime.capturing = False

    class Graph:
        def pool(self) -> tuple[int, int]:
            return (1, 2)

        def reset(self) -> None:
            runtime.events.append(("reset",))
            if getattr(runtime, "fail_reset", False):
                raise RuntimeError("reset")

    @contextlib.contextmanager
    def capture(*_: Any) -> Any:
        if world_size > 1:
            assert runtime.stack[-1] == ("capture", 7)
        runtime.capturing = True
        try:
            yield
        finally:
            runtime.capturing = False

    runtime.torch.cuda.CUDAGraph = Graph
    runtime.torch.cuda.graph_pool_handle = lambda: (1, 2)
    runtime.torch.cuda.synchronize = lambda device=0: runtime.events.append(("sync", device))
    runtime.torch.inference_mode = contextlib.nullcontext
    namespace: dict[str, Any] = {
        "torch": runtime.torch,
        "NcclGraphCommunicators": runtime.module.NcclGraphCommunicators,
        "EncoderGraphKey": namedtuple("EncoderGraphKey", "total_tokens num_contexts"),
        "torch_compiling": lambda _: contextlib.nullcontext(),
        "logger": SimpleNamespace(info=lambda _: None),
        "discard_nccl_window_tensor_outputs": lambda _: contextlib.nullcontext(),
        "nccl_window_graph_capture": capture,
        "make_weak_ref": lambda tensor: tensor,
        "_CapturedGraph": SimpleNamespace,
        "release_nccl_window_graph_owner": lambda pool: runtime.events.append(("pool", pool)),
        "retire_memory_buffers_for_pool": lambda pool: runtime.events.append(("retire_pool", pool)),
    }
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[original], type_ignores=[])),
            str(source),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )

    def body(*_: Any) -> dict:
        if world_size > 1:
            expected = [("warmup", 7)]
            if runtime.capturing:
                expected.append(("capture", 7))
            assert runtime.stack == expected
        runtime.events.append(("captured_body" if runtime.capturing else "eager_body",))
        return {"x": object()}

    runner_type = namespace["MultimodalEncoderGraphRunner"]
    runner_type._log_cuda_graph_memory_warning = lambda _: None
    runner = runner_type(
        encoder_fn=body,
        metadata_provider=SimpleNamespace(
            build=lambda _: None,
            refresh_in_place=lambda *_: None,
            graph_critical_attrs=(),
        ),
        config=SimpleNamespace(buckets=[(16, 1)], warmup_steps=1, enable_replay_stats=False),
        io_adapter=SimpleNamespace(allocate_inputs=lambda *_: {}),
        world_size=world_size,
    )
    runner._snapshot_metadata_tensor_ptrs = lambda *_: {}
    return runner


@pytest.mark.parametrize("release", [False, True])
def test_multimodal_capture_retains_lease_until_reset(
    runtime: SimpleNamespace, release: bool
) -> None:
    runner = _multimodal_runner(runtime)
    runner._capture_key("key", [16], "cuda:0")
    graph = runner._captured["key"].graph
    assert hasattr(graph, "_nccl_communicator_lease")
    assert runtime.stack == []
    assert sum(event[0] == "eager_body" for event in runtime.events) == 1
    assert sum(event[0] == "captured_body" for event in runtime.events) == 1
    runtime.events.clear()
    runner.clear(release_nccl_window_owners=release)
    expected = [("sync", 0), ("reset",)]
    if release:
        expected += [("pool", (1, 2)), ("retire", 7)]
    else:
        expected += [("retire_pool", (1, 2))]
    assert runtime.events == expected
    assert not hasattr(graph, "_nccl_communicator_lease")
    assert runner._nccl_graph_comms._owner == (None if release else 7)


def test_multimodal_failed_reset_keeps_communicators_alive(runtime: SimpleNamespace) -> None:
    runner = _multimodal_runner(runtime)
    runner._capture_key("key", [16], "cuda:0")
    graph = runner._captured["key"].graph
    runtime.fail_reset = True
    runtime.events.clear()
    with pytest.raises(RuntimeError, match="reset"):
        runner.clear()
    assert hasattr(graph, "_nccl_communicator_lease")
    assert runner._nccl_graph_comms._owner == 7
    assert not any(event[0] == "retire" for event in runtime.events)


@pytest.mark.parametrize("world_size", [1, 2], ids=["local-encoder", "tp-encoder"])
def test_multimodal_encoder_world_size_controls_split_comms(
    runtime: SimpleNamespace, world_size: int
) -> None:
    runner = _multimodal_runner(runtime, world_size=world_size)
    assert runtime.events == []
    assert runner._nccl_graph_comms._owner is None
    runner._capture_key("key", [16], "cuda:0")
    graph = runner._captured["key"].graph
    operations = {event[0] for event in runtime.events} & {"create", "warmup", "capture", "lease"}
    if world_size == 1:
        assert operations == set()
        assert runner._nccl_graph_comms._owner is None
        assert not hasattr(graph, "_nccl_communicator_lease")
    else:
        assert operations == {"create", "warmup", "capture", "lease"}
        assert runner._nccl_graph_comms._owner is not None
        assert hasattr(graph, "_nccl_communicator_lease")
    assert runtime.stack == []
    assert sum(event[0] == "eager_body" for event in runtime.events) == 1
    assert sum(event[0] == "captured_body" for event in runtime.events) == 1


@pytest.mark.parametrize(
    "tp_size,attention_dp,expected", [(1, False, 1), (4, False, 4), (4, True, 1)]
)
def test_radio_builder_passes_encoder_collective_world_size(
    tp_size: int, attention_dp: bool, expected: int
) -> None:
    source = _ROOT / "tensorrt_llm/_torch/models/modeling_radio.py"
    cls = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "VisionTransformer"
    )
    method = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_build_blocks_graph_runner"
    )
    namespace: dict[str, Any] = {
        "EncoderGraphTensorSpec": lambda **kwargs: kwargs,
        "_VisionEncoderMetadataProvider": lambda model: model,
        "MultimodalEncoderGraphRunner": lambda **kwargs: kwargs,
    }
    exec(
        compile(
            ast.Module(body=[method], type_ignores=[]),
            str(source),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    model = SimpleNamespace(
        embed_dim=16,
        model_config=SimpleNamespace(
            torch_dtype="bf16",
            mapping=SimpleNamespace(tp_size=tp_size, enable_attention_dp=attention_dp),
        ),
        _encoder_graph_fn=lambda: None,
    )
    result = namespace["_build_blocks_graph_runner"](model, object())
    assert result["world_size"] == expected
    assert result["encoder_fn"] is model._encoder_graph_fn


def test_multimodal_encoder_requires_explicit_collective_world_size(
    runtime: SimpleNamespace,
) -> None:
    runner = _multimodal_runner(runtime)
    with pytest.raises(TypeError, match="world_size"):
        type(runner)(encoder_fn=None, metadata_provider=None, config=None)
