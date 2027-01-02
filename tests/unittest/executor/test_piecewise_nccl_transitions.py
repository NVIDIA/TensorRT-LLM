# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU ordering contracts for piecewise NCCL graph replay."""

from __future__ import annotations
import __future__

import ast
import contextlib
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.cpu_only


def make_runner(*, sync: bool, captured: bool, world_size: int = 2) -> SimpleNamespace:
    # Execute the real runner without importing its GPU-only dependencies.
    source = Path(__file__).resolve().parents[3] / (
        "tensorrt_llm/_torch/compilation/piecewise_optimizer.py"
    )
    runner_class = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "PiecewiseRunner"
    )
    state = SimpleNamespace(events=[], capturing=False)

    class Stream:
        def synchronize(self) -> None:
            assert not state.capturing
            state.events.append("wait")

    class Graph:
        def replay(self) -> None:
            state.events.append("replay")

    def eager() -> tuple[()]:
        state.events.append("eager")
        return ()

    stream = Stream()
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            CUDAGraph=Graph,
            current_stream=lambda: stream,
            is_current_stream_capturing=lambda: state.capturing,
        ),
        ops=SimpleNamespace(
            trtllm=SimpleNamespace(nccl_graph_transition_sync_enabled=lambda: sync)
        ),
        Tensor=type("Tensor", (), {}),
    )
    namespace: dict[str, Any] = {
        "torch": torch,
        "Entry": lambda shape, **kwargs: SimpleNamespace(
            shape=shape, **kwargs, compiled=True, warmup_count=3, cuda_graph=None
        ),
        "get_piecewise_cuda_graph_flag": lambda: True,
        "get_per_request_prefill_cuda_graph_flag": lambda: True,
        "get_capture_piecewise_cuda_graph_flag": lambda: True,
        "get_model_extra_attrs": lambda: {},
        "nccl_window_graph_capture": lambda *args: contextlib.nullcontext(),
        "make_weak_ref": lambda output: output,
        "enable_llm_debug": lambda: False,
        "patch": patch,
    }
    module = ast.fix_missing_locations(ast.Module(body=[runner_class], type_ignores=[]))
    exec(
        compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace
    )
    runner = namespace["PiecewiseRunner"](
        None, "test", 16, None, [16], None, eager, False, False, False, world_size=world_size
    )
    if captured:
        runner.entries[16].cuda_graph = Graph()
        runner.entries[16].output = ()
    state.runner = runner
    state.namespace = namespace
    return state


@pytest.mark.parametrize("sync", [True, False], ids=["sync", "auto"])
@pytest.mark.parametrize("captured", [True, False], ids=["cached", "first-replay"])
@pytest.mark.parametrize("world_size", [1, 2], ids=["single-rank", "multi-rank"])
def test_piecewise_replays_bracket_eager_bucket_miss(
    sync: bool, captured: bool, world_size: int
) -> None:
    state = make_runner(sync=sync, captured=captured, world_size=world_size)
    state.runner._call()
    state.runner.compile_time_num_tokens = 32
    state.runner._call()
    state.runner.compile_time_num_tokens = 16
    state.runner._call()
    replay = ["wait", "replay", "wait"] if sync and world_size > 1 else ["replay"]
    assert state.events == ([] if captured else ["eager"]) + replay + ["eager"] + replay


def test_piecewise_nested_capture_does_not_host_wait() -> None:
    state = make_runner(sync=True, captured=True)
    state.capturing = True
    state.runner._call()
    assert state.events == ["replay"]


@pytest.mark.parametrize(
    ("mapping_size", "mpi_size", "expected_size"),
    [(1, 8, 1), (2, 1, 2), (None, 1, 1), (None, 2, 2)],
    ids=["single-rank-mapping", "ray-multi-rank", "mpi-single-rank", "mpi-multi-rank"],
)
def test_compiler_propagates_model_world_size_to_replay_guard(
    mapping_size: int | None, mpi_size: int, expected_size: int
) -> None:
    state = make_runner(sync=True, captured=False)
    namespace = state.namespace
    root = Path(__file__).resolve().parents[3] / "tensorrt_llm/_torch/compilation"

    class Interpreter:
        def __init__(self, module: Any, *_: Any) -> None:
            self.module = module

        def run(self) -> Any:
            return self.call_module("submod_0", (), {})

        def call_module(self, *_: Any) -> tuple[()]:
            return ()

        def fetch_attr(self, _: str) -> Any:
            return self.module

    namespace.update(
        Interpreter=Interpreter,
        detect_fake_mode=contextlib.nullcontext,
        OrderedDict=OrderedDict,
        tensorrt_llm=SimpleNamespace(mpi_world_size=lambda: mpi_size),
        lower_nccl_window_tensor_scope_effects=lambda _: None,
        mark_add_norm_aliases=lambda _: None,
        remove_copy_for_mutates_args=lambda _: None,
        _piecewise_boundary_ops=lambda: [],
        is_call_function=lambda *_: False,
        split_module=lambda module, *_args, **_kwargs: module,
    )
    namespace["torch"].SymInt = type("SymInt", (), {})
    namespace["torch"].cuda.graph_pool_handle = lambda: None
    namespace["torch"].ops.aten = SimpleNamespace(
        index=SimpleNamespace(Tensor=object()), cumsum=SimpleNamespace(default=object())
    )
    optimizer_source = ast.parse((root / "piecewise_optimizer.py").read_text())
    nodes = [
        node
        for node in optimizer_source.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and node.name in {"PiecewiseInterpreter", "piecewise_optimizer"}
    ]
    backend = next(
        node
        for node in ast.parse((root / "backend.py").read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "Backend"
    )
    nodes.extend(
        node
        for node in backend.body
        if isinstance(node, ast.FunctionDef) and node.name == "optimize"
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(root),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    compiler = SimpleNamespace(
        mapping=None if mapping_size is None else SimpleNamespace(world_size=mapping_size),
        custom_passes=[],
        _ub_passes_provisional=False,
        enable_inductor=False,
        num_streams=1,
        piecewise_cuda_graph=True,
        input_num_tokens=16,
        capture_num_tokens=[16],
        _piecewise_runners=set(),
        generate_events=lambda _: None,
    )

    class Node:
        op = "call_function"

    module = SimpleNamespace(
        graph=SimpleNamespace(nodes=[Node()], eliminate_dead_code=lambda: None),
        recompile=lambda: None,
    )
    namespace["optimize"](compiler, module, [])
    (runner,) = compiler._piecewise_runners
    assert runner._sync_nccl_replay is (expected_size > 1)
    runner._replay(SimpleNamespace(replay=lambda: state.events.append("replay")))
    assert state.events == (["wait", "replay", "wait"] if expected_size > 1 else ["replay"])
