# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for NCCL ordering at decoder execution transitions."""

from __future__ import annotations
import __future__

import ast
import contextlib
import functools
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def decoder(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    # Load the real dispatcher methods without importing GPU-only dependencies.
    source = Path(__file__).resolve().parents[3] / (
        "tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/graphs.py"
    )
    original = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "DecoderCudaGraphs"
    )
    methods = [
        node
        for node in original.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_synchronize_forward_transition", "captures_model_body", "run", "_run"}
    ]
    original.body = methods
    module = ast.fix_missing_locations(ast.Module(body=[original], type_ignores=[]))
    state = SimpleNamespace(capturing=False, events=[], stream_id=1, sync_enabled=True)

    class Stream:
        def __init__(self, identifier: int) -> None:
            self.cuda_stream = identifier
            self.device = SimpleNamespace(index=0)

        def synchronize(self) -> None:
            assert not state.capturing
            state.events.append(("sync", self.cuda_stream))

    state.streams = {identifier: Stream(identifier) for identifier in (1, 2)}
    namespace: dict[str, Any] = {
        "torch": SimpleNamespace(
            ops=SimpleNamespace(
                trtllm=SimpleNamespace(
                    nccl_graph_transition_sync_enabled=lambda: state.sync_enabled,
                )
            ),
            cuda=SimpleNamespace(
                current_stream=lambda: state.streams[state.stream_id],
                is_current_stream_capturing=lambda: state.capturing,
            ),
        ),
        "functools": functools,
        "with_shared_pool": lambda _: contextlib.nullcontext(),
        "moe_comm_serving_timeouts": lambda **_: contextlib.nullcontext(),
        "get_per_request_prefill_cuda_graph_flag": lambda: True,
        "MoeLoadBalancerIterContext": lambda _: contextlib.nullcontext(),
        "prepare_attn_metadata_for_draft_replay": lambda *_: None,
        "restore_attn_metadata_after_draft_replay": lambda *_: None,
    }
    steady_source = source.parents[3] / "steady_graph.py"
    steady_stage = next(
        node
        for node in ast.parse(steady_source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "SteadyStage"
    )
    namespace["NamedTuple"] = NamedTuple
    namespace["current_cuda_stream"] = namespace["torch"].cuda.current_stream
    steady_module = ast.fix_missing_locations(ast.Module(body=[steady_stage], type_ignores=[]))
    exec(
        compile(
            steady_module, str(steady_source), "exec", flags=__future__.annotations.compiler_flag
        ),
        namespace,
    )
    state.steady_stage = namespace["SteadyStage"]
    exec(
        compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace
    )
    runner = namespace["DecoderCudaGraphs"]()
    runner.mapping = SimpleNamespace(world_size=2)
    helper_source = source.parents[4] / "nccl_utils.py"
    spec = importlib.util.spec_from_file_location("tested_nccl_utils", helper_source)
    assert spec is not None and spec.loader is not None
    helper = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "torch", namespace["torch"])
        spec.loader.exec_module(helper)
    runner._nccl_forward_sync = helper.NcclForwardSync()
    state.new_sync = helper.NcclForwardSync
    runner.breakable_cuda_graph_runner = None
    runner._inputs = None
    runner._capturing_in_one_pass = False
    runner._torch_compile_bypass = contextlib.nullcontext
    runner.cuda_graph_runner = SimpleNamespace(
        get_graph_pool=lambda: None,
        is_warmup_only=False,
        needs_capture=lambda _: False,
        replay=lambda *_, **__: state.events.append(("graph", state.stream_id)),
    )
    state.runner = runner
    return state


@pytest.mark.parametrize("graph", [False, True])
def test_steady_execution_does_not_synchronize(decoder: SimpleNamespace, graph: bool) -> None:
    for _ in range(5):
        decoder.runner._synchronize_forward_transition(graph=graph)
    assert decoder.events == []


@pytest.mark.parametrize("first", [False, True])
def test_mode_transition_synchronizes_once(decoder: SimpleNamespace, first: bool) -> None:
    for graph in [first, not first, not first]:
        decoder.runner._synchronize_forward_transition(graph=graph)
    assert decoder.events == [("sync", 1)]


def test_graph_stream_transition_waits_on_previous_stream(decoder: SimpleNamespace) -> None:
    graph = True
    decoder.runner._synchronize_forward_transition(graph=graph)
    decoder.stream_id = 2
    decoder.runner._synchronize_forward_transition(graph=graph)
    decoder.runner._synchronize_forward_transition(graph=graph)
    assert decoder.events == [("sync", 1)]


def test_capture_does_not_wait_or_replace_prior_state(decoder: SimpleNamespace) -> None:
    decoder.runner._synchronize_forward_transition(graph=True)
    decoder.capturing = True
    decoder.stream_id = 2
    decoder.runner._synchronize_forward_transition(graph=False)
    assert decoder.events == []
    decoder.capturing = False
    decoder.runner._synchronize_forward_transition(graph=False)
    assert decoder.events == [("sync", 1)]


def test_failed_wait_preserves_prior_state_for_retry(
    decoder: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    decoder.runner._synchronize_forward_transition(graph=True)
    previous = decoder.streams[1]
    with monkeypatch.context() as patch:

        def fail() -> None:
            raise RuntimeError("CUDA wait failed")

        patch.setattr(previous, "synchronize", fail)
        with pytest.raises(RuntimeError, match="CUDA wait failed"):
            decoder.runner._synchronize_forward_transition(graph=False)
    assert decoder.events == []
    decoder.runner._synchronize_forward_transition(graph=False)
    assert decoder.events == [("sync", 1)]


def test_dispatch_waits_before_eager_after_graph(decoder: SimpleNamespace) -> None:
    def dispatch(key: str | None) -> None:
        decoder.runner._run(
            key,
            {"input_ids": SimpleNamespace(shape=(1,))},
            lambda _: decoder.events.append(("eager", decoder.stream_id)),
            lambda _: None,
            attn_metadata=None,
            draft_kv_cache_manager=None,
            moe_load_balancer=None,
            enable_spec_decode=False,
            gather_context_logits=False,
            position_id_offsets=None,
        )

    dispatch("decode")
    dispatch("decode")
    dispatch(None)
    dispatch(None)
    assert decoder.events == [("graph", 1), ("graph", 1), ("sync", 1), ("eager", 1), ("eager", 1)]


@pytest.mark.parametrize("warming_up", [False, True])
def test_breakable_dispatch_tracks_actual_execution(
    decoder: SimpleNamespace, warming_up: bool
) -> None:
    runner = decoder.runner
    runner.breakable_cuda_graph_runner = SimpleNamespace(
        is_capturing_break_graphs=False,
        is_warming_up=warming_up,
        has_graph=lambda _: True,
        execute=lambda *args, **kwargs: decoder.events.append(("breakable", decoder.stream_id)),
    )
    runner._synchronize_forward_transition(graph=warming_up)
    runner._run(
        None,
        {"input_ids": SimpleNamespace(shape=(1,))},
        lambda _: decoder.events.append(("eager", decoder.stream_id)),
        lambda _: None,
        attn_metadata=None,
        draft_kv_cache_manager=None,
        moe_load_balancer=None,
        enable_spec_decode=False,
        gather_context_logits=False,
        position_id_offsets=None,
    )
    assert decoder.events == [("sync", 1), ("eager" if warming_up else "breakable", 1)]


def test_breakable_capture_entry_drains_prior_eager_work(decoder: SimpleNamespace) -> None:
    runner = decoder.runner
    inputs = {"input_ids": SimpleNamespace(shape=(1,))}
    output = object()

    def forward(values: dict[str, object]) -> object:
        assert values is inputs
        decoder.events.append(("forward", decoder.stream_id))
        return output

    def run() -> object:
        return runner.run(
            None,
            inputs,
            forward,
            lambda _: None,
            attn_metadata=None,
            draft_kv_cache_manager=None,
            moe_load_balancer=None,
            enable_spec_decode=False,
            gather_context_logits=False,
            position_id_offsets=None,
        )

    assert run() is output
    assert decoder.events == [("forward", 1)]

    def capture(body: Callable[[], object]) -> object:
        assert decoder.events == [("forward", 1), ("sync", 1)]
        decoder.events.append(("capture", decoder.stream_id))
        return body()

    runner.breakable_cuda_graph_runner = SimpleNamespace(
        is_capturing=True,
        capture_model_body=capture,
    )
    assert runner.captures_model_body(None)
    assert run() is output
    assert decoder.events == [("forward", 1), ("sync", 1), ("capture", 1), ("forward", 1)]


def test_single_rank_does_not_synchronize(decoder: SimpleNamespace) -> None:
    decoder.runner.mapping.world_size = 1
    decoder.runner._synchronize_forward_transition(graph=True)
    decoder.stream_id = 2
    decoder.runner._synchronize_forward_transition(graph=False)
    assert decoder.events == []
    assert decoder.runner._nccl_forward_sync._states == {}


def test_coordinators_sharing_a_device_order_each_others_work(decoder: SimpleNamespace) -> None:
    first = decoder.runner._nccl_forward_sync
    second = decoder.new_sync()
    first.synchronize(graph=True)
    second.synchronize(graph=False)
    first.synchronize(graph=False)
    assert decoder.events == [("sync", 1)]


def test_devices_have_independent_transition_state(decoder: SimpleNamespace) -> None:
    sync = decoder.runner._nccl_forward_sync
    sync.synchronize(graph=True)
    decoder.stream_id = 2
    decoder.streams[2].device = SimpleNamespace(index=1)
    sync.synchronize(graph=False)
    assert decoder.events == []
    decoder.stream_id = 1
    sync.synchronize(graph=False)
    assert decoder.events == [("sync", 1)]


@pytest.mark.parametrize("warmup_only", [False, True])
def test_graph_miss_orders_eager_warmup_before_capture_and_replay(
    decoder: SimpleNamespace, warmup_only: bool
) -> None:
    runner = decoder.runner
    runner.cuda_graph_runner.needs_capture = lambda _: True
    runner.cuda_graph_runner.is_warmup_only = warmup_only

    def capture(key: Any, forward: Any, inputs: Any, **kwargs: Any) -> Any:
        return forward(inputs)

    runner.cuda_graph_runner.capture = capture
    runner._synchronize_forward_transition(graph=True)
    runner._run(
        "new_shape",
        {"input_ids": SimpleNamespace(shape=(1,))},
        lambda _: decoder.events.append(("eager", decoder.stream_id)),
        lambda _: None,
        attn_metadata=None,
        draft_kv_cache_manager=None,
        moe_load_balancer=None,
        enable_spec_decode=False,
        gather_context_logits=False,
        position_id_offsets=None,
        pre_replay_staged=decoder.steady_stage(
            (),
            lambda: decoder.events.append(("stage",)),
            SimpleNamespace(record=lambda _: decoder.events.append(("stage_ready",))),
            (0, 0),
        ),
    )
    expected = [("stage",), ("stage_ready",), ("sync", 1), ("eager", 1)]
    if not warmup_only:
        expected += [("sync", 1), ("graph", 1)]
    assert decoder.events == expected


def test_eager_streams_stay_async_and_all_drain_before_graph(decoder: SimpleNamespace) -> None:
    runner = decoder.runner
    runner._synchronize_forward_transition(graph=False)
    decoder.stream_id = 2
    runner._synchronize_forward_transition(graph=False)
    assert decoder.events == []
    runner._synchronize_forward_transition(graph=True)
    assert decoder.events == [("sync", 1), ("sync", 2)]


def test_auto_policy_skips_transition_waits_and_tracking(decoder: SimpleNamespace) -> None:
    decoder.sync_enabled = False
    sync = decoder.new_sync()
    for graph, stream in [(True, 1), (False, 2), (True, 1)]:
        decoder.stream_id = stream
        sync.synchronize(graph=graph)
    assert decoder.events == []
    assert sync._states == {}


def test_policy_is_frozen_when_coordinator_is_created(decoder: SimpleNamespace) -> None:
    sync = decoder.runner._nccl_forward_sync
    decoder.sync_enabled = False
    sync.synchronize(graph=True)
    sync.synchronize(graph=False)
    assert decoder.events == [("sync", 1)]


def _breakable_fallback_runner(decoder: SimpleNamespace, mismatch: str | None, vote: bool) -> Any:
    source = Path(__file__).resolve().parents[3] / (
        "tensorrt_llm/_torch/pyexecutor/breakable_cuda_graph_runner.py"
    )
    original = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "BreakableCUDAGraphRunner"
    )
    original.body = [
        node
        for node in original.body
        if isinstance(node, ast.FunctionDef) and node.name == "execute"
    ]
    states = SimpleNamespace(IDLE="idle", REPLAY="replay")
    namespace: dict[str, Any] = {
        "BreakableCUDAGraphRunnerState": states,
        "_find_input_mismatch": lambda *args, **kwargs: mismatch,
        "_copy_inputs": lambda *args: None,
        "enable_breakable_cuda_graph": contextlib.nullcontext,
        "logger": SimpleNamespace(info_once=lambda *args, **kwargs: None),
    }
    module = ast.fix_missing_locations(ast.Module(body=[original], type_ignores=[]))
    exec(
        compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace
    )
    runner = namespace["BreakableCUDAGraphRunner"]()
    runner._state = states.IDLE
    runner.is_capturing_break_graphs = False
    runner.is_warming_up = False
    runner.has_graph = lambda bucket: bucket in runner._graphs
    runner._graphs = {1: object()}
    runner._inputs = {1: {}}
    runner._buffer_inputs = {1: set()}
    runner._prepare_inputs = True
    runner._prepare_body_inputs = lambda *args: {}
    runner._agree_replay = lambda replayable: vote and replayable
    runner._prepare_replay = None
    runner.num_eager_fallbacks = 0
    runner.layer_model = SimpleNamespace(
        forward=lambda **kwargs: decoder.events.append(("body_eager", decoder.stream_id))
    )
    runner.replay = lambda bucket: decoder.events.append(("body_graph", decoder.stream_id))
    return runner


@pytest.mark.parametrize("mismatch,vote", [("dtype", True), (None, False)])
def test_breakable_input_mismatch_orders_and_tracks_real_eager_fallback(
    decoder: SimpleNamespace, mismatch: str | None, vote: bool
) -> None:
    runner = _breakable_fallback_runner(decoder, mismatch, vote)
    original = runner.layer_model.forward
    decoder.runner._synchronize_forward_transition(graph=True)
    decoder.runner.breakable_cuda_graph_runner = runner
    decoder.runner._run(
        None,
        {"input_ids": SimpleNamespace(shape=(1,))},
        lambda _: runner.layer_model.forward(),
        lambda _: None,
        attn_metadata=None,
        draft_kv_cache_manager=None,
        moe_load_balancer=None,
        enable_spec_decode=False,
        gather_context_logits=False,
        position_id_offsets=None,
    )
    assert decoder.events == [("sync", 1), ("body_eager", 1)]
    assert runner.num_eager_fallbacks == 1
    assert runner.layer_model.forward is original and runner._state == "idle"
    decoder.runner._synchronize_forward_transition(graph=True)
    assert decoder.events[-1] == ("sync", 1)


def test_breakable_matching_inputs_replay_without_fallback_wait(decoder: SimpleNamespace) -> None:
    runner = _breakable_fallback_runner(decoder, None, True)
    decoder.runner._synchronize_forward_transition(graph=True)
    runner.execute(
        1,
        lambda: runner.layer_model.forward(),
        before_eager_fallback=lambda: pytest.fail("matching inputs must replay"),
    )
    assert decoder.events == [("body_graph", 1)]
    assert runner.num_eager_fallbacks == 0


def test_breakable_failed_fallback_wait_prevents_eager_submission(decoder: SimpleNamespace) -> None:
    runner = _breakable_fallback_runner(decoder, "dtype", True)
    original = runner.layer_model.forward

    def fail() -> None:
        raise RuntimeError("wait")

    with pytest.raises(RuntimeError, match="wait"):
        runner.execute(1, lambda: runner.layer_model.forward(), before_eager_fallback=fail)
    assert decoder.events == []
    assert runner.layer_model.forward is original and runner._state == "idle"


def _run_breakable_with_head(decoder: SimpleNamespace, runner: Any) -> None:
    def outer_forward(_: dict[str, Any]) -> None:
        runner.layer_model.forward()
        decoder.events.append(("lm_head", decoder.stream_id))

    decoder.runner.breakable_cuda_graph_runner = runner
    decoder.runner._run(
        None,
        {"input_ids": SimpleNamespace(shape=(1,))},
        outer_forward,
        lambda _: None,
        attn_metadata=None,
        draft_kv_cache_manager=None,
        moe_load_balancer=None,
        enable_spec_decode=False,
        gather_context_logits=False,
        position_id_offsets=None,
    )


@pytest.mark.parametrize("skip_wait", [None, "policy_disabled", "capture", "single_rank"])
def test_breakable_replay_orders_eager_head_and_next_replay(
    decoder: SimpleNamespace, skip_wait: str | None
) -> None:
    if skip_wait == "policy_disabled":
        decoder.sync_enabled = False
        decoder.runner._nccl_forward_sync = decoder.new_sync()
    elif skip_wait == "capture":
        decoder.capturing = True
    elif skip_wait == "single_rank":
        decoder.runner.mapping.world_size = 1
    runner = _breakable_fallback_runner(decoder, None, True)
    _run_breakable_with_head(decoder, runner)
    _run_breakable_with_head(decoder, runner)
    if skip_wait is None:
        assert decoder.events == [
            ("body_graph", 1),
            ("sync", 1),
            ("lm_head", 1),
            ("sync", 1),
            ("body_graph", 1),
            ("sync", 1),
            ("lm_head", 1),
        ]
    else:
        assert decoder.events == [("body_graph", 1), ("lm_head", 1)] * 2


def test_breakable_failed_replay_wait_prevents_eager_head(decoder: SimpleNamespace) -> None:
    runner = _breakable_fallback_runner(decoder, None, True)
    original = runner.layer_model.forward

    def fail() -> None:
        raise RuntimeError("replay wait")

    decoder.streams[1].synchronize = fail
    with pytest.raises(RuntimeError, match="replay wait"):
        _run_breakable_with_head(decoder, runner)
    assert decoder.events == [("body_graph", 1)]
    assert runner.layer_model.forward is original and runner._state == "idle"


def test_breakable_eager_fallback_skips_replay_callback(decoder: SimpleNamespace) -> None:
    runner = _breakable_fallback_runner(decoder, "dtype", True)
    runner.execute(
        1,
        lambda: runner.layer_model.forward(),
        after_graph_replay=lambda: pytest.fail("eager fallback did not replay a graph"),
    )
    assert decoder.events == [("body_eager", 1)]
