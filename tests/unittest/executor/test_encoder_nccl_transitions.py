# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU ordering contracts for token encoder NCCL submissions."""

from __future__ import annotations
import __future__

import ast
import contextlib
import functools
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.cpu_only


@pytest.fixture(params=["EncoderRunner", "EncoderStage"])
def encoder(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    root = Path(__file__).resolve().parents[3]
    runners = root / "tensorrt_llm/_torch/pyexecutor/engine/runners"
    state = SimpleNamespace(capturing=False, enabled=True, events=[])

    class Stream:
        device = SimpleNamespace(index=0)
        cuda_stream = 1

        def synchronize(self) -> None:
            assert not state.capturing
            state.events.append("wait")

    class Tensor:
        def clone(self) -> Tensor:
            return self

    stream = Stream()
    namespace: dict[str, Any] = {
        "partial": functools.partial,
        "nullcontext": contextlib.nullcontext,
        "with_shared_pool": lambda _: contextlib.nullcontext(),
        "MoeLoadBalancerIterContext": lambda _: contextlib.nullcontext(),
        "torch": SimpleNamespace(
            Tensor=Tensor,
            cuda=SimpleNamespace(
                current_stream=lambda: stream,
                is_current_stream_capturing=lambda: state.capturing,
            ),
            ops=SimpleNamespace(
                trtllm=SimpleNamespace(
                    nccl_graph_transition_sync_enabled=lambda: state.enabled,
                )
            ),
        ),
    }

    def load(file: str, name: str, methods: set[str]) -> type:
        source = runners / file
        node = next(
            n
            for n in ast.parse(source.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == name
        )
        node.bases = []
        node.keywords = []
        node.decorator_list = []
        node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
        for method in node.body:
            assert isinstance(method, ast.FunctionDef)
            method.decorator_list = []
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                str(source),
                "exec",
                flags=__future__.annotations.compiler_flag,
            ),
            namespace,
        )
        return namespace[name]

    mixin = load(
        "encoder.py",
        "EncoderMixin",
        {
            "_execute_encoder_cuda_graph",
            "_synchronize_encoder_forward_transition",
        },
    )
    dispatcher = load(
        "encoder.py" if request.param == "EncoderRunner" else "encoder_decoder.py",
        request.param,
        {"_execute_prepared"},
    )
    runner = type("TestEncoder", (dispatcher, mixin), {})()
    spec = importlib.util.spec_from_file_location(
        "encoder_test_nccl", root / "tensorrt_llm/_torch/nccl_utils.py"
    )
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "torch", namespace["torch"])
        spec.loader.exec_module(helper)
    state.new_sync = helper.NcclForwardSync
    runner._encoder_nccl_forward_sync = state.new_sync()
    runner._mapping = SimpleNamespace(world_size=2)
    runner._moe_load_balancer = None
    output = {} if request.param == "EncoderRunner" else Tensor()

    def eager(*_: Any, **__: Any) -> Any:
        state.events.append("eager")
        return output

    def replay(*_: Any) -> Any:
        state.events.append("graph")
        return output

    runner._forward_step = eager
    runner._forward_encoder_stack = eager
    runner._forward_graph_inputs = eager
    runner._forward_feature_graph_inputs = eager
    runner._encoder_cuda_graph_runner = SimpleNamespace(
        feature_mode=False,
        get_graph_pool=lambda: None,
        needs_capture=lambda _: False,
        is_warmup_only=False,
        replay=replay,
        restore_encoder_decoder_output=lambda _, value, __: value,
    )
    state.runner = runner
    state.submit = lambda graph: runner._execute_prepared(
        SimpleNamespace(graph_key="key" if graph else None, kwargs={}, sequence_lengths=[1])
    )
    return state


def test_encoder_transitions_wait_but_same_mode_submissions_do_not(
    encoder: SimpleNamespace,
) -> None:
    for graph in [True, True, False, False, True]:
        encoder.submit(graph)
    assert encoder.events == ["graph", "graph", "wait", "eager", "eager", "wait", "graph"]


@pytest.mark.parametrize("warmup_only", [False, True])
def test_encoder_capture_warmup_observes_transitions(
    encoder: SimpleNamespace,
    warmup_only: bool,
) -> None:
    graph_runner = encoder.runner._encoder_cuda_graph_runner
    encoder.submit(True)
    encoder.events.clear()
    graph_runner.needs_capture = lambda _: True
    graph_runner.is_warmup_only = warmup_only

    def capture(_: Any, forward: Any, inputs: Any) -> Any:
        output = forward(inputs)
        if not warmup_only:
            encoder.capturing = True
            try:
                forward(inputs)
            finally:
                encoder.capturing = False
        return output

    graph_runner.capture = capture
    encoder.submit(True)
    expected = ["wait", "eager"]
    if not warmup_only:
        expected += ["eager", "wait", "graph"]
    assert encoder.events == expected


@pytest.mark.parametrize("reason", ["single_rank", "capture", "policy_disabled"])
def test_encoder_skips_inapplicable_waits(encoder: SimpleNamespace, reason: str) -> None:
    if reason == "single_rank":
        encoder.runner._mapping.world_size = 1
    elif reason == "capture":
        encoder.capturing = True
    else:
        encoder.enabled = False
        encoder.runner._encoder_nccl_forward_sync = encoder.new_sync()
    encoder.submit(True)
    encoder.submit(False)
    encoder.submit(True)
    assert encoder.events == ["graph", "eager", "graph"]
