# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Workspace lifecycle regressions for token-sharded users of the shared CE transport.

Real copy/signal ordering, recovery and graph replay are covered by test_ce_transport and
by the token-sharded collective GPU tests. These CPU checks protect workspace ownership
and the allocation addresses held by captured graphs.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.visual_gen.parallel import token_sharded_ce_workspace as ws
from tensorrt_llm._torch.visual_gen.parallel.symm_mem_pool import PoolLayout

pytestmark = pytest.mark.cpu_only


class _Pool:
    def __init__(self):
        self.align = 256
        self.world_size = 2
        self.layout = None
        self.channels = 8
        self.timeout_ms = ws.DEFAULT_TIMEOUT_MS
        self.released = False
        self.group = None

    @property
    def reserved(self):
        return self.layout is not None

    @property
    def slots(self):
        return 0 if self.layout is None else self.layout.slots

    @property
    def slot_nbytes(self):
        return 0 if self.layout is None else self.layout.slot_nbytes

    def release(self):
        self.released = True

    def peer_region(self, peer: int, slot: int, offset: int, nbytes: int) -> torch.Tensor:
        return torch.empty(nbytes, dtype=torch.uint8)

    def reserve(self, slot_nbytes, slots, min_channels):
        assert min_channels <= self.channels
        want = PoolLayout.for_request(slot_nbytes, slots, self.world_size, self.align)
        if self.layout is not None and self.layout.covers(want):
            return False
        self.layout = want
        return True


class _Transport:
    def __init__(self):
        self.pool = _Pool()
        self.events = []
        self.recoverable = True

    @contextmanager
    def boundary(self, expected):
        self.events.append(("open", tuple(expected)))
        try:
            yield
        except RuntimeError:
            self.events.append("interrupted")
            raise
        else:
            self.events.append("completion fence")

    def ready(self, *, control_group=None):
        self.events.append("recover")
        return self.recoverable

    def push(
        self, channel: int, copy_to: Callable[[int], None], *, destinations: tuple[int, ...]
    ) -> None:
        for peer in destinations:
            copy_to(peer)

    def close(self):
        self.pool.release()


@pytest.fixture(autouse=True)
def _symmetric_close(monkeypatch: pytest.MonkeyPatch) -> None:
    def gather(states: list, state: tuple, group: object) -> None:
        states[:] = [state] * len(states)

    monkeypatch.setattr(ws.dist, "all_gather_object", gather)
    monkeypatch.setattr(ws.dist, "get_backend", lambda group: "gloo")


def _workspace():
    ce = _Transport()
    return ws.CeWorkspace(ce, 2, 0, torch.device("cpu"), slots=2), ce


def test_workspace_completion_precedes_slot_reuse():
    workspace, ce = _workspace()
    workspace.open(0, [(1, 0)])
    with pytest.raises(RuntimeError, match="in flight"):
        workspace.open(1, [(1, 1)])
    with pytest.raises(RuntimeError, match="in flight"):
        workspace._reserve(512, 2, 3)
    workspace.done(0)
    workspace.open(1, [(1, 1)])
    workspace.done(1)
    assert workspace.ce_use_count == 2
    assert ce.events == [
        ("open", ((1, 0),)),
        "completion fence",
        ("open", ((1, 1),)),
        "completion fence",
    ]
    workspace.close()
    assert ce.pool.released


@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "capture"])
@pytest.mark.parametrize("collective", ["gather", "reduce_scatter"])
def test_workspace_retained_sources_need_no_stream_records(
    monkeypatch: pytest.MonkeyPatch, capturing: bool, collective: str
) -> None:
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_gather import (
        CeAllGather,
        RegionLayout,
    )
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_reduce_scatter import (
        Bf16RowsRegionLayout,
        CeReduceScatter,
    )

    stream = object()
    recorded: list[torch.dtype] = []

    def record_stream(tensor: torch.Tensor, copy_stream: object) -> None:
        assert copy_stream is stream
        recorded.append(tensor.dtype)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream)
    ce = _Transport()
    device = torch.device("cpu")
    if collective == "gather":
        gather = CeAllGather(ce, 2, 0, device)
        gather.reserve(RegionLayout(1, 128))
        assert gather.pool.slots == 1
        with patch.object(ws, "_is_capturing", return_value=capturing), gather.boundary(0):
            fp8 = torch.zeros((1, 128), dtype=torch.float8_e4m3fn)
            scales = torch.zeros((1, 1), dtype=torch.int32)
            gather.issue(fp8, scales, 0)
    else:
        reduce_scatter = CeReduceScatter(ce, 2, 0, device)
        layout = Bf16RowsRegionLayout(1, 8)
        reduce_scatter.reserve(layout)
        with patch.object(ws, "_is_capturing", return_value=capturing), reduce_scatter.boundary(0):
            reduce_scatter.begin(0, layout)
            reduce_scatter.push(1, 0, torch.zeros((1, 8), dtype=torch.bfloat16))

    assert recorded == []
    assert ce.events[-1] == "completion fence"


@pytest.mark.parametrize("recoverable", [False, True])
def test_workspace_recovers_at_collective_checkpoint(recoverable):
    workspace, ce = _workspace()
    ce.recoverable = recoverable
    workspace.open(0, [(1, 0)])
    workspace.reset()
    assert ce.events == [("open", ((1, 0),)), "interrupted"]
    if recoverable:
        workspace.drain()
        workspace.open(1, [(1, 1)])
        workspace.done(1)
        assert ce.events[-3:] == ["recover", ("open", ((1, 1),)), "completion fence"]
    else:
        with pytest.raises(ws.CeRestartRequiredError, match="could not recover"):
            workspace.drain()
        assert ce.events[-1] == "recover"
        assert not any(workspace._in_flight)


@pytest.mark.parametrize("recoverable", [False, True])
def test_gather_recovery_releases_abandoned_operands(recoverable: bool) -> None:
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_gather import CeAllGather

    ce = _Transport()
    workspace = CeAllGather(ce, 2, 0, torch.device("cpu"), slots=2)
    operands = (torch.ones(4), torch.ones(4))
    workspace.open(1, [])
    workspace._local[1] = operands
    workspace.reset()
    ce.recoverable = recoverable
    if not recoverable:
        with pytest.raises(ws.CeRestartRequiredError):
            workspace.drain()
        assert workspace._local[1] is operands
        return
    workspace.drain()
    assert workspace._local == [None, None]
    workspace.open(0, [])
    workspace.done(0)
    assert workspace._local == [None, None]
    workspace.close()


@pytest.mark.parametrize("failure_at", ["open", "body", "done"])
def test_workspace_boundary_propagates_interrupt_and_recovers(
    monkeypatch: pytest.MonkeyPatch, failure_at: str
) -> None:
    workspace, ce = _workspace()
    interruption = KeyboardInterrupt("injected boundary interruption")
    operation = workspace.done if failure_at == "done" else workspace.open
    original_open = workspace.open

    def interrupt(slot: int, expected: list[tuple[int, int]] | None = None) -> None:
        if failure_at == "open":
            original_open(slot, expected or [])
        raise interruption

    if failure_at != "body":
        monkeypatch.setattr(workspace, failure_at, interrupt)
    with pytest.raises(KeyboardInterrupt) as caught:
        with workspace.boundary(0):
            workspace.open(0, [(1, 0)])
            if failure_at == "body":
                raise interruption
    assert caught.value is interruption
    assert not any(workspace._in_flight)
    assert workspace._boundary is None and workspace._needs_recovery
    assert ce.events == [("open", ((1, 0),)), "interrupted"]
    if failure_at != "body":
        monkeypatch.setattr(workspace, failure_at, operation)
    workspace.drain()
    assert ce.events[-1] == "recover" and not workspace._needs_recovery
    with workspace.boundary(1):
        workspace.open(1, [(1, 1)])
    assert ce.events[-2:] == [("open", ((1, 1),)), "completion fence"]


def test_workspace_boundary_preserves_interrupt_when_reset_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, ce = _workspace()
    interruption = KeyboardInterrupt("injected boundary interruption")

    @contextmanager
    def boundary(expected: list[tuple[int, int]]) -> Iterator[None]:
        try:
            yield
        finally:
            raise RuntimeError("boundary cleanup failed")

    monkeypatch.setattr(ce, "boundary", boundary)
    with pytest.raises(KeyboardInterrupt) as caught:
        with workspace.boundary(0):
            workspace.open(0, [])
            raise interruption
    assert caught.value is interruption
    assert not any(workspace._in_flight)
    assert workspace._boundary is None and workspace._needs_recovery


def _tp_with_workspace(monkeypatch: pytest.MonkeyPatch, protocol: str, workspace: ws.CeWorkspace):
    from tensorrt_llm._torch.visual_gen.parallel import token_sharded_tp as tp_module
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_gather import CeGatherState
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_reduce_scatter import (
        CeReduceScatterState,
    )

    monkeypatch.setattr(ws.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(ws.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    state_type = CeGatherState if protocol == "gather" else CeReduceScatterState
    state = state_type(object(), "workspace-test")
    state.transport, state.ce, state.pool = workspace, workspace.ce, workspace.pool
    state._probe_status = "complete"
    state._available = state.effective = True
    monkeypatch.setattr(state_type, "_registry", {state.group_name: state})
    tp = tp_module.TokenShardedTP.__new__(tp_module.TokenShardedTP)
    tp.group_name = state.group_name
    tp._control_group = None
    tp.gather_mode = "copy_engine" if protocol == "gather" else "nccl"
    tp.reduce_scatter_mode = "copy_engine" if protocol == "reduce_scatter" else "nccl"
    tp._ce_state = state if protocol == "gather" else None
    tp._rs_state = state if protocol == "reduce_scatter" else None
    return tp, state


@pytest.mark.parametrize("protocol", ["gather", "reduce_scatter"])
def test_workspace_handoff_precedes_slot_reset_and_graph_input_copy(
    monkeypatch: pytest.MonkeyPatch, protocol: str
) -> None:
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
    )

    workspace, ce = _workspace()
    tp, state = _tp_with_workspace(monkeypatch, protocol, workspace)
    workspace.device = torch.device("cuda", 0)
    streams = [SimpleNamespace(name=i, wait_stream=lambda previous: None) for i in range(2)]
    current = streams[0]

    def current_stream(device: torch.device) -> object:
        assert device == workspace.device
        return current

    def wait_stream(previous: object) -> None:
        ce.events.append(("handoff", previous, state._counter))

    for stream in streams:
        stream.wait_stream = wait_stream
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    state.begin_forward()
    with workspace.boundary(state.next_slot()):
        workspace.open(0, [])
    assert workspace._last_stream is streams[0]
    ce.events.clear()

    current = streams[1]
    state.begin_forward()
    assert ce.events == [("handoff", streams[0], 1)]
    assert state._counter == 0
    with workspace.boundary(state.next_slot()):
        workspace.open(0, [])
    assert len([event for event in ce.events if event[0] == "handoff"]) == 1

    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    forward = runner.wrap(
        lambda x: pytest.fail("expected a cached graph"), replay_guard=tp.graph_replay
    )
    tensor, static = torch.ones(4), torch.zeros(4)
    key = runner.get_graph_key(tensor)
    runner.graphs[key] = SimpleNamespace(replay=lambda: ce.events.append("replay"))
    runner.static_inputs[key] = ([static], {})
    runner.graph_outputs[key] = static
    copy = static.copy_

    def copy_input(source: torch.Tensor) -> torch.Tensor:
        ce.events.append("copy")
        return copy(source)

    monkeypatch.setattr(static, "copy_", copy_input)
    ce.events.clear()
    current = streams[0]
    assert forward(tensor) is static
    assert ce.events == [("handoff", streams[1], 1), "copy", "replay"]
    assert torch.equal(static, tensor)
    ce.events.clear()
    forward(tensor)
    assert ce.events == ["copy", "replay"]  # No wait on the same stream.
    ce.events.clear()
    current = streams[1]
    state.begin_forward()
    assert ce.events == [("handoff", streams[0], 1)]
    assert workspace._last_stream is streams[1]
    tp.close()


@pytest.mark.parametrize("failure_at", ["current_stream", "wait_stream"])
def test_workspace_stream_handoff_failure_is_fatal(
    monkeypatch: pytest.MonkeyPatch, failure_at: str
) -> None:
    workspace, ce = _workspace()
    workspace.device = torch.device("cuda", 0)
    previous = object()
    monkeypatch.setattr(workspace, "_last_stream", previous)

    def fail(*_args: object) -> None:
        raise RuntimeError("injected stream handoff failure")

    current = SimpleNamespace(wait_stream=fail)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        fail if failure_at == "current_stream" else lambda device: current,
    )
    with pytest.raises(ws.CeRestartRequiredError, match="stream handoff failed"):
        with workspace.graph_replay():
            pytest.fail("graph input copies must not start after a failed handoff")
    assert workspace._last_stream is previous
    assert not workspace._replay_pending and workspace._replays == 0
    assert not ce.events
    with pytest.raises(ws.CeRestartRequiredError, match="stream handoff failed"):
        workspace.require_ready()


def test_workspace_capture_preserves_last_eager_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    workspace, _ = _workspace()
    workspace.device = torch.device("cuda", 0)
    previous = object()
    monkeypatch.setattr(workspace, "_last_stream", previous)
    monkeypatch.setattr(ws, "_is_capturing", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device: pytest.fail("capture must not change stream ownership"),
    )
    with workspace.boundary(0):
        workspace.open(0, [])
    assert workspace._captured and workspace._last_stream is previous


def test_pipeline_visits_shared_workspaces_once(monkeypatch: pytest.MonkeyPatch):
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_tp import TokenShardedSequenceSharder
    from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline, token_sharded_ce_workspaces

    workspace, _ = _workspace()
    tp, _ = _tp_with_workspace(monkeypatch, "gather", workspace)
    models = [
        (name, SimpleNamespace(sharder=TokenShardedSequenceSharder(tp)))
        for name in ("transformer_quantized", "transformer_bf16")
    ]
    pipeline = SimpleNamespace(
        pipeline_config=SimpleNamespace(parallel=SimpleNamespace(token_sharded_tp=True)),
        transformer_quant_models=lambda: iter(models),
    )
    assert token_sharded_ce_workspaces(pipeline) == (workspace,)
    count = BasePipeline.token_sharded_ce_use_count.fget
    assert count(pipeline) == 0
    phases = []

    def agree(states, local, group):
        phases.append(local.phase)
        states[:] = [local] * len(states)

    monkeypatch.setattr(ws.dist, "all_gather_object", agree)

    for current in token_sharded_ce_workspaces(pipeline):
        current.drain()
    tp.before_forward(None, ())
    for slot in (0, 1):
        with workspace.boundary(slot):
            workspace.open(slot, [])
    with workspace.graph_replay():
        pass
    assert phases == ["drain"]
    assert count(pipeline) == 2


@pytest.mark.parametrize("protocol", ["gather", "reduce_scatter"])
def test_failed_prepare_requires_worker_restart(monkeypatch: pytest.MonkeyPatch, protocol: str):
    workspace, ce = _workspace()
    tp, state = _tp_with_workspace(monkeypatch, protocol, workspace)
    workspace.open(0, [])
    workspace.reset()
    ce.recoverable = False
    # The old forward must be recovered at a collective checkpoint before reuse.
    with pytest.raises(ws.CeRestartRequiredError, match="restart the process group") as caught:
        state.prepare(SimpleNamespace(local_rows=4))
    assert isinstance(caught.value, ws.CeTransportUnrecoverableError)
    assert "recover" not in ce.events

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("fatal workspaces must not enter another collective or release their pool")

    monkeypatch.setattr(ws.dist, "all_gather_object", unexpected)
    monkeypatch.setattr(ce, "close", unexpected)
    for retry in (lambda: state.prepare(None), lambda: tp.before_forward(None, ()), tp.close):
        with pytest.raises(ws.CeRestartRequiredError, match="restart the process group"):
            retry()
    assert not ce.pool.released and "recover" not in ce.events


@pytest.mark.parametrize(
    "failure_at", ["agreement", "agreement_interrupt", "recovery", "interrupt"]
)
def test_failed_recovery_cannot_be_retried(monkeypatch: pytest.MonkeyPatch, failure_at: str):
    workspace, ce = _workspace()
    workspace.open(0, [])
    workspace.reset()
    error = (
        KeyboardInterrupt("recovery interrupted")
        if failure_at.endswith("interrupt")
        else RuntimeError("control timeout or unmatched CE signal")
    )

    def fail(*args: object, **kwargs: object) -> None:
        raise error

    if failure_at.startswith("agreement"):
        monkeypatch.setattr(ws.dist, "all_gather_object", fail)
    else:
        monkeypatch.setattr(ce, "ready", fail)
    if failure_at.endswith("interrupt"):
        with pytest.raises(KeyboardInterrupt) as caught:
            workspace.drain()
        assert caught.value is error
    else:
        with pytest.raises(ws.CeRestartRequiredError):
            workspace.drain()

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("fatal recovery must never retry control or device collectives")

    monkeypatch.setattr(ws.dist, "all_gather_object", unexpected)
    monkeypatch.setattr(ce, "ready", unexpected)
    with pytest.raises(ws.CeRestartRequiredError):
        workspace.drain()


@pytest.mark.parametrize("protocol", ["gather", "reduce_scatter"])
def test_tp_close_release_fence_failure_requires_restart(monkeypatch, protocol):
    workspace, ce = _workspace()
    tp, state = _tp_with_workspace(monkeypatch, protocol, workspace)
    workspace._reserve(512, 2, 1)
    attempts = []

    def failed_release():
        # Model the shared pool clearing its allocation in the fence's finally block.
        ce.pool.layout = None
        ce.pool.released = True
        attempts.append("release")
        raise RuntimeError("release fence failed")

    monkeypatch.setattr(ce.pool, "release", failed_release)
    with pytest.raises(ws.CeRestartRequiredError, match="release fence failed"):
        tp.close()
    assert not workspace._closed and not state._closed
    assert type(state).get(state.group_name) is state
    assert (tp._ce_state if protocol == "gather" else tp._rs_state) is state
    for retry in (tp.close, workspace.drain, lambda: workspace._reserve(512, 2, 1)):
        with pytest.raises(ws.CeRestartRequiredError, match="release fence failed"):
            retry()
    assert attempts == ["release"]


@pytest.mark.parametrize("protocol", ["gather", "reduce_scatter"])
def test_tp_close_retries_refused_release(monkeypatch: pytest.MonkeyPatch, protocol: str):
    workspace, ce = _workspace()
    tp, state = _tp_with_workspace(monkeypatch, protocol, workspace)
    gather_ce = None
    if protocol == "reduce_scatter":
        # Gather may close successfully before reduce-scatter refuses its release.
        gather_workspace, gather_ce = _workspace()
        gather_tp, gather_state = _tp_with_workspace(monkeypatch, "gather", gather_workspace)
        tp._ce_state = gather_state
    workspace.open(0, [])
    with pytest.raises(RuntimeError, match="in flight"):
        tp.close()
    if protocol == "reduce_scatter":
        assert gather_ce is not None
        assert tp._ce_state is None and gather_ce.pool.released
    assert (tp._ce_state if protocol == "gather" else tp._rs_state) is state
    assert type(state).get(state.group_name) is state
    assert not ce.pool.released
    workspace.reset()
    tp.close()
    tp.close()
    assert tp._ce_state is tp._rs_state is None
    assert state._closed and ce.pool.released
    with pytest.raises(KeyError):
        type(state).get(state.group_name)


@pytest.mark.parametrize("protocol", ["gather", "reduce_scatter"])
@pytest.mark.parametrize("outcome", ["recover", "refuse", "mixed"])
def test_model_checks_recovery_before_cached_graph_replay(
    monkeypatch: pytest.MonkeyPatch, protocol: str, outcome: str
):
    from tensorrt_llm._torch.visual_gen.models.modeling import BaseDiffusionModel
    from tensorrt_llm._torch.visual_gen.parallel import token_sharded_modules, token_sharded_tp
    from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline

    workspace, ce = _workspace()
    tp, state = _tp_with_workspace(monkeypatch, protocol, workspace)
    monkeypatch.setattr(token_sharded_tp.TokenShardedTP, "from_model_config", lambda config: tp)
    monkeypatch.setattr(
        token_sharded_modules, "convert_to_token_sharded_tp", lambda *args, **kwargs: None
    )
    model = BaseDiffusionModel.__new__(BaseDiffusionModel)
    torch.nn.Module.__init__(model)
    model.model_config = SimpleNamespace(parallel=SimpleNamespace(token_sharded_tp=True))
    model._apply_tp_layout()

    model.forward = lambda x: pytest.fail("expected a graph cache hit")
    model.register_cuda_graph_extra_key_fns = lambda runner: None
    pipeline = SimpleNamespace(
        transformer=model,
        transformer_components=["transformer"],
        pipeline_config=SimpleNamespace(
            cuda_graph=SimpleNamespace(enable=True), torch_compile=SimpleNamespace(enable=False)
        ),
        offloader=SimpleNamespace(stages=lambda: []),
        _uses_blockwise_cuda_graphs=lambda: False,
        _cuda_graph_runners={},
        _transformer_quant_dispatchers={},
    )
    BasePipeline._setup_cuda_graphs(pipeline)
    runner = pipeline._cuda_graph_runners["transformer"]
    assert runner._capture_guard == model.sharder.graph_capture
    tensor, static = torch.ones(4), torch.zeros(4)
    key = runner.get_graph_key(tensor)
    runner.graphs[key] = SimpleNamespace(replay=lambda: ce.events.append("replay"))
    runner.static_inputs[key] = ([static], {})
    runner.graph_outputs[key] = static
    state_agreements = []

    def agree(states, local, group):
        state_agreements.append(local.phase)
        states[:] = [local] * len(states)

    monkeypatch.setattr(ws.dist, "all_gather_object", agree)
    assert model(tensor) is static
    assert state_agreements == []
    assert ce.events[-1] == "replay" and torch.equal(static, tensor)
    assert workspace._replays == 1

    # An uncached/eager call interrupts while the old graph remains available.
    workspace.open(0, [])
    workspace.reset()
    ce.recoverable = outcome == "recover"
    if outcome == "mixed":

        def mixed(states: list, local: ws._WorkspaceState, group: object) -> None:
            states[:] = [local, local._replace(needs_recovery=False)]

        monkeypatch.setattr(ws.dist, "all_gather_object", mixed)
    tensor.fill_(2)
    if outcome == "recover":
        workspace.drain()
        model(tensor)
        assert state_agreements == ["drain"]
        assert ce.events[-2:] == ["recover", "replay"]
        assert torch.equal(static, tensor)
        tp.close()
    else:
        with pytest.raises(ws.CeRestartRequiredError):
            workspace.drain()
        with pytest.raises(ws.CeRestartRequiredError):
            model(tensor)
        assert ce.events.count("replay") == 1
        assert ce.events[-1] == ("recover" if outcome == "refuse" else "interrupted")
        assert torch.equal(static, torch.ones(4))  # no input copy submitted either


@pytest.mark.parametrize("blockwise", [False, True])
@pytest.mark.parametrize(
    "failure_at",
    [
        "capture_setup",
        "capture_uninitialized",
        "capture_init",
        "capture_exit",
        "first_submit",
        "copy",
        "submit",
        "interrupt",
    ],
)
def test_graph_submission_failure_requires_restart(monkeypatch, blockwise, failure_at):
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
        wrap_blocks_with_cuda_graphs,
    )

    workspace, ce = _workspace()
    tp, _ = _tp_with_workspace(monkeypatch, "gather", workspace)
    rs_workspace, _ = _workspace()
    rs_tp, _ = _tp_with_workspace(monkeypatch, "reduce_scatter", rs_workspace)
    tp.reduce_scatter_mode = rs_tp.reduce_scatter_mode
    tp._rs_state = rs_tp._rs_state

    def capture_guard(*_args: object, **_kwargs: object):
        return tp.graph_capture()

    if blockwise:
        model = torch.nn.Module()
        model.blocks = torch.nn.ModuleList([torch.nn.Identity()])
        model.sharder = SimpleNamespace(graph_replay=tp.graph_replay, graph_capture=capture_guard)
        runner = wrap_blocks_with_cuda_graphs(model, ["blocks"])["transformer.blocks.0"]
        forward = model.blocks[0]
    else:
        runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
        forward = runner.wrap(
            lambda x: x, replay_guard=tp.graph_replay, capture_guard=capture_guard
        )
    first_capture = failure_at.startswith("capture_") or failure_at == "first_submit"
    if failure_at in ("capture_init", "capture_uninitialized"):
        for state in (tp._ce_state, tp._rs_state):
            state.transport = None
            state._probe_status = "pending"
            state._available = state.effective = False
    failing = first_capture
    error = (
        KeyboardInterrupt("submission interrupted")
        if failure_at == "interrupt"
        else RuntimeError("injected graph submission failure")
    )

    def submit():
        if failing and failure_at != "copy":
            raise error
        ce.events.append("replay")

    def capture(key, fn, args, kwargs):
        if failure_at == "capture_uninitialized":
            raise error
        # Capture warmup can initialize CE and must still allow eager host agreement.
        tp._ce_state.transport = workspace
        tp._rs_state.transport = rs_workspace
        workspace.drain()
        rs_workspace.drain()
        if failure_at == "capture_setup":
            raise error
        workspace._captured = rs_workspace._captured = True
        runner.graphs[key] = SimpleNamespace(replay=submit)
        runner.static_inputs[key] = ([torch.zeros_like(args[0])], {})
        runner.graph_outputs[key] = runner.static_inputs[key][0][0]
        if failure_at in ("capture_init", "capture_exit"):
            raise error
        return runner.replay(key, args, kwargs)

    monkeypatch.setattr(runner, "capture", capture)
    if first_capture:
        with pytest.raises(ws.CeRestartRequiredError, match="graph .*submission"):
            forward(torch.ones(4))
        if failure_at == "capture_uninitialized":
            assert tp._ce_state.transport is tp._rs_state.transport is None
            assert "replay" not in ce.events
            return
        for current in (workspace, rs_workspace):
            assert current._replays == 0 and not current._replay_pending
            with pytest.raises(ws.CeRestartRequiredError):
                current.drain()
            with pytest.raises(ws.CeRestartRequiredError):
                current.close()
        assert "replay" not in ce.events
        return
    forward(torch.ones(4))
    submitted = workspace._replays
    assert submitted == rs_workspace._replays == ce.events.count("replay") > 0
    assert workspace.ce_use_count == rs_workspace.ce_use_count == submitted
    assert not workspace._needs_recovery  # replay does not execute the captured Python body
    failing = True
    if failure_at == "copy":

        def fail_copy(*args):
            raise error

        static = next(iter(runner.static_inputs.values()))[0][0]
        monkeypatch.setattr(static, "copy_", fail_copy)
    with pytest.raises(ws.CeRestartRequiredError, match="graph replay submission failed"):
        forward(torch.ones(4))
    for current in (workspace, rs_workspace):
        assert current._restart_reason is not None and not current._replay_pending
        with pytest.raises(ws.CeRestartRequiredError):
            current.drain()
    assert workspace._replays == submitted


@pytest.mark.parametrize(
    "gather,reduce_scatter",
    [
        ("declined", "nccl"),
        ("nccl", "declined"),
        ("declined", "declined"),
        ("pending", "declined"),
        ("declined", "pending"),
    ],
)
def test_graph_capture_failure_after_ce_probe_declines(
    monkeypatch: pytest.MonkeyPatch, gather: str, reduce_scatter: str
) -> None:
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_tp import TokenShardedTP

    monkeypatch.setattr(ws.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(ws.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(ws.CeTransport, "create", lambda *args, **kwargs: None)
    group = SimpleNamespace(group_name="capture-fallback-test")
    tp = TokenShardedTP(
        group,
        gather_mode="nccl" if gather == "nccl" else "auto",
        reduce_scatter_mode="nccl" if reduce_scatter == "nccl" else "auto",
    )
    error = RuntimeError("injected capture failure")
    try:
        for outcome, ensure_state in (
            (gather, tp._ensure_ce_state),
            (reduce_scatter, tp._ensure_rs_state),
        ):
            if outcome == "declined":
                assert not ensure_state().probe_once(min_channels=3, what="test")
        if "pending" in (gather, reduce_scatter):
            with pytest.raises(ws.CeRestartRequiredError) as caught, tp.graph_capture():
                raise error
            assert caught.value.__cause__ is error
        else:
            with pytest.raises(RuntimeError) as caught, tp.graph_capture():
                raise error
            assert caught.value is error
    finally:
        tp.close()


@pytest.mark.parametrize(
    "below_threshold,gather_mode,restart_required",
    [(True, "nccl", False), (False, "nccl", True), (True, "auto", True)],
)
def test_auto_reduce_scatter_capture_oom_before_warmup(
    monkeypatch: pytest.MonkeyPatch,
    below_threshold: bool,
    gather_mode: str,
    restart_required: bool,
) -> None:
    from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
        CUDAGraphRunner,
        CUDAGraphRunnerConfig,
    )
    from tensorrt_llm._torch.visual_gen.models.wan.transformer_wan import WanTransformer3DModel
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_tp import (
        MIN_CE_REDUCE_SCATTER_ROWS,
        TokenShardedSequenceSharder,
        TokenShardedTP,
    )

    monkeypatch.setattr(ws.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(ws.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        ws.dist,
        "all_gather_object",
        lambda out, obj, group: out.__setitem__(slice(None), [obj, obj]),
    )
    probes = []

    def decline_transport(*args: object, timeout_ms: int) -> None:
        probes.append(args)

    monkeypatch.setattr(ws.CeTransport, "create", decline_transport)
    group = SimpleNamespace(group_name="auto-rs-capture-test")
    tp = TokenShardedTP(group, gather_mode=gather_mode, reduce_scatter_mode="auto")
    model = WanTransformer3DModel.__new__(WanTransformer3DModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(patch_size=(1, 2, 2))
    model.sharder = TokenShardedSequenceSharder(tp)
    model.register_forward_pre_hook(tp.before_forward)
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    model.forward = runner.wrap(model.forward, capture_guard=model.cuda_graph_capture_guard)

    rows = MIN_CE_REDUCE_SCATTER_ROWS - int(below_threshold)
    # Pad the odd token count across two TP ranks. At the threshold, CE can run.
    seq_len = 2 * rows - 1
    latent = torch.empty(1, 1, 1, 2, seq_len * 2)
    error = torch.OutOfMemoryError("injected capture input clone failure")
    original_clone = torch.Tensor.clone

    def clone(tensor: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if tensor is latent:
            raise error
        return original_clone(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", clone)
    try:
        with pytest.raises(
            ws.CeRestartRequiredError if restart_required else type(error)
        ) as caught:
            model(hidden_states=latent)
        assert (caught.value.__cause__ if restart_required else caught.value) is error
        assert tp._rs_state is not None and tp._rs_state.transport is None
        assert not probes

        if not restart_required:
            tp.begin(1, seq_len)
            assert not probes
            tp.begin(1, 2 * MIN_CE_REDUCE_SCATTER_ROWS)
            assert len(probes) == 1
    finally:
        tp.close()


@pytest.mark.parametrize("state_exists", [False, True])
@pytest.mark.parametrize("include_fp8", [False, True])
def test_gather_pool_sizes_only_eligible_fp8_consumers(monkeypatch, state_exists, include_fp8):
    from tensorrt_llm._torch.modules.linear import (
        FP8BlockScalesLinearMethod,
        Linear,
        NVFP4LinearMethod,
        UnquantizedLinearMethod,
    )
    from tensorrt_llm._torch.visual_gen.parallel import token_sharded_tp as tp_module
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_gather import (
        CeAllGather,
        RegionLayout,
    )

    # Only dispatch metadata is needed: no weights, native ops or GPU allocation.
    def consumer(k, method, **kwargs):
        linear = Linear.__new__(Linear)
        vars(linear).update(
            in_features=k,
            quant_method=method.__new__(method),
            _weights_created=state_exists,
            use_cute_dsl_blockscaling_mm=False,
            disable_deep_gemm=False,
        )
        vars(linear).update(kwargs)
        return linear

    ce = _Transport()
    workspace = CeAllGather(ce, 2, 0, torch.device("cpu"))
    tp, state = _tp_with_workspace(monkeypatch, "gather", workspace)
    monkeypatch.setattr(tp_module, "is_sm_100f", lambda: True)
    tp._ce_consumers, tp._ce_validated = [], False
    if not state_exists:
        tp._ce_state = None
    consumers = [
        consumer(512, UnquantizedLinearMethod),
        consumer(1024, NVFP4LinearMethod),
        consumer(640, FP8BlockScalesLinearMethod, disable_deep_gemm=True),
        consumer(768, FP8BlockScalesLinearMethod, use_cute_dsl_blockscaling_mm=True),
        consumer(192, FP8BlockScalesLinearMethod),
    ]
    if include_fp8:
        consumers.append(consumer(128, FP8BlockScalesLinearMethod))
    for linear in consumers:
        tp.note_consumer(linear)
    if not state_exists:
        # Conversion precedes weight loading; eligibility is resolved at state creation.
        assert not state.consumer_ks
        for linear in consumers:
            linear._weights_created = True
    assert tp._ensure_ce_state() is state
    assert state.consumer_ks == ({128} if include_fp8 else set())
    state.prepare(SimpleNamespace(local_rows=4))
    if include_fp8:
        assert workspace.covers(RegionLayout(4, 128))
        assert not workspace.covers(RegionLayout(4, 512))
    else:
        assert ce.pool.layout is None
    tp.close()


@pytest.mark.parametrize(
    "protocol,reduce_scatter_mode",
    [
        ("gather", "nccl"),
        ("gather", "auto"),
        ("gather", "copy_engine"),
        ("reduce_scatter", "copy_engine"),
    ],
)
def test_oversized_shape_keeps_captured_pool_and_uses_nccl(
    monkeypatch: pytest.MonkeyPatch, protocol: str, reduce_scatter_mode: str
) -> None:
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_gather import CeAllGather
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_reduce_scatter import (
        CeReduceScatter,
    )
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_tp import (
        TokenShardedSequenceSharder,
        TokenShardPlan,
    )

    warmed = TokenShardPlan.build(1, 8, 2, 0)
    oversized = TokenShardPlan.build(1, 32, 2, 0)
    ce = _Transport()
    cls = CeAllGather if protocol == "gather" else CeReduceScatter
    workspace = cls(ce, 2, 0, torch.device("cpu"))
    tp, state = _tp_with_workspace(monkeypatch, protocol, workspace)
    tp.reduce_scatter_mode = reduce_scatter_mode
    tp._plans = {(1, 8): warmed, (1, 32): oversized}
    sharder = TokenShardedSequenceSharder(tp)
    if protocol == "gather" and reduce_scatter_mode == "copy_engine":
        other_workspace = CeReduceScatter(_Transport(), 2, 0, torch.device("cpu"))
        _, other_state = _tp_with_workspace(monkeypatch, "reduce_scatter", other_workspace)
        other_state.note_row_consumer(128, 128)
        other_state.prepare(warmed)
        other_workspace._captured = True
        tp._rs_state = other_state
    if protocol == "gather":
        state.note_consumer(128)
    else:
        state.note_row_consumer(128, 128)
    state.prepare(SimpleNamespace(local_rows=4))
    allocation = ce.pool.layout
    view = workspace.view((0, "captured"), lambda: torch.ones(4))
    workspace._captured = True  # simulate a graph retaining the warmed-up addresses
    error = torch.OutOfMemoryError("NCCL capture setup failed")
    with pytest.raises(RuntimeError) as caught, sharder.graph_capture_for_shape(1, 32):
        raise error
    assert caught.value is error
    for capturing in (False, True):
        with patch.object(ws, "_is_capturing", return_value=capturing):
            with sharder.graph_capture_for_shape(1, 32):
                if protocol == "gather":
                    tp._ce_begin(SimpleNamespace(local_rows=16))
                else:
                    tp._rs_begin(SimpleNamespace(local_rows=16))
        mode = (
            tp.effective_gather_mode if protocol == "gather" else tp.effective_reduce_scatter_mode
        )
        assert mode == "nccl" and state._available
        assert ce.pool.layout is allocation
        assert workspace.view((0, "captured"), lambda: None) is view
    state.prepare(SimpleNamespace(local_rows=4))
    mode = tp.effective_gather_mode if protocol == "gather" else tp.effective_reduce_scatter_mode
    assert mode == "copy_engine" and state.reason == ""
    with tp.graph_replay():
        assert view.data_ptr() == workspace.view((0, "captured"), lambda: None).data_ptr()
    state.disable("permanently disabled")
    state.prepare(SimpleNamespace(local_rows=4))
    assert not state.effective and not state._available
    tp.close()


@pytest.mark.parametrize("path", ["gather", "shared_gather", "reduce_scatter"])
@pytest.mark.parametrize("failure_at", ["open", "gemm", "done", "cleanup"])
def test_fused_paths_preserve_interrupt_and_clear_slots(
    monkeypatch: pytest.MonkeyPatch, path: str, failure_at: str
) -> None:
    from tensorrt_llm._torch.visual_gen.parallel import token_sharded_ce_gather as gather
    from tensorrt_llm._torch.visual_gen.parallel import token_sharded_ce_reduce_scatter as rs

    workspace, ce = _workspace()
    interruption = KeyboardInterrupt("injected fused-path interruption")
    failing = True
    x = torch.zeros((8, 128), dtype=torch.float8_e4m3fn)
    scales = torch.zeros((8, 1), dtype=torch.int32)
    weight = torch.zeros((8, 128), dtype=torch.float8_e4m3fn)
    weight_scales = torch.zeros((1, 8), dtype=torch.int32).t()

    def begin(slot: int, expected: object) -> None:
        workspace.open(slot, [(1, 0)])
        if failing and failure_at == "open":
            raise interruption

    def issue(x_fp8: torch.Tensor, x_sf: torch.Tensor, slot: int) -> None:
        begin(slot, None)

    def gemm(*args: object) -> None:
        if failing and failure_at in ("gemm", "cleanup"):
            raise interruption

    original_done = workspace.done

    def done(slot: int) -> None:
        if failing and failure_at == "done":
            raise interruption
        original_done(slot)

    original_boundary = ce.boundary

    @contextmanager
    def boundary(expected: list[tuple[int, int]]) -> Iterator[None]:
        with original_boundary(expected):
            try:
                yield
            finally:
                if failing and failure_at == "cleanup":
                    raise RuntimeError("injected cleanup failure")

    # Keep the real workspace lifecycle; replace only device data movement and math.
    transport = SimpleNamespace(
        boundary=workspace.boundary,
        tp_size=2,
        rank=0,
        consume_order=(1,),
        dest_order=(1,),
        issue=issue,
        chunk=lambda src, slot: (x[:4], scales[:4]),
        covers=lambda layout: True,
        begin=begin,
        push=lambda dst, slot, block: None,
        own_view=lambda slot: torch.empty((4, 8), dtype=torch.bfloat16),
        wait_all=lambda slot: None,
        partials=lambda slot: torch.empty((2, 4, 8), dtype=torch.bfloat16),
    )
    state = SimpleNamespace(transport=transport, next_slot=lambda: 1)
    monkeypatch.setattr(workspace, "done", done)
    monkeypatch.setattr(ce, "boundary", boundary)
    monkeypatch.setattr(gather, "get_state", lambda group: state)
    monkeypatch.setattr(rs, "get_rs_state", lambda group: state)
    monkeypatch.setattr(gather, "_check_op_operands", lambda *args, **kwargs: None)
    monkeypatch.setattr(rs, "_check_op_operands", lambda *args, **kwargs: None)
    monkeypatch.setattr(gather, "fp8_block_gemm_out", gemm)
    monkeypatch.setattr(rs, "fp8_block_gemm_out", gemm)
    monkeypatch.setattr(rs, "fixed_order_reduce_bf16", lambda *args, **kwargs: None)

    def run() -> None:
        if path == "reduce_scatter":
            rs.ce_gemm_reduce_scatter_impl(
                x, scales, weight, weight_scales, None, "cpu", 0, 2, 1, 8, 8
            )
        elif path == "shared_gather":
            gather.ce_gather_gemms_impl(
                x[:4],
                scales[:4],
                [weight, weight],
                [weight_scales, weight_scales],
                "cpu",
                0,
                2,
                1,
                8,
                8,
            )
        else:
            gather.ce_gather_gemm_impl(
                x[:4], scales[:4], weight, weight_scales, "cpu", 0, 2, 1, 8, 8
            )

    with pytest.raises(KeyboardInterrupt) as caught:
        run()
    assert caught.value is interruption
    assert not any(workspace._in_flight)
    assert workspace._boundary is None and workspace._needs_recovery
    assert "completion fence" not in ce.events
    failing = False
    workspace.drain()
    run()
    assert ce.events[-3:] == ["recover", ("open", ((1, 0),)), "completion fence"]
    assert not any(workspace._in_flight) and not workspace._needs_recovery
    workspace.close()


def test_workspace_owns_cpu_control_group(monkeypatch: pytest.MonkeyPatch) -> None:
    ce = _Transport()
    ce.pool.timeout_ms = 1000
    ce.pool.group = object()
    control = object()
    created, destroyed, used = [], [], []

    def create(**kwargs: object) -> object:
        created.append(kwargs)
        return control

    def gather(states: list, state: tuple, group: object) -> None:
        used.append(group)
        states[:] = [state] * len(states)

    monkeypatch.setattr(ws.dist, "get_backend", lambda group: "nccl")
    monkeypatch.setattr(ws.dist, "get_process_group_ranks", lambda group: [2, 3])
    monkeypatch.setattr(ws.dist, "new_group", create)
    monkeypatch.setattr(ws.dist, "destroy_process_group", destroyed.append)
    monkeypatch.setattr(ws.dist, "all_gather_object", gather)
    workspace = ws.CeWorkspace(ce, 2, 0, torch.device("cpu"), slots=2)
    workspace.drain()
    workspace.close()
    workspace.close()
    assert created == [
        dict(
            ranks=[2, 3],
            backend="gloo",
            timeout=timedelta(seconds=1),
            use_local_synchronization=True,
        )
    ]
    assert used == [control, control] and destroyed == [control]


def test_workspace_borrows_shared_control_group(monkeypatch: pytest.MonkeyPatch) -> None:
    control = object()
    used = []

    def unexpected(*args, **kwargs):
        pytest.fail("A borrowed control group must not be created or destroyed by a workspace")

    def gather(states, state, group):
        used.append(group)
        states[:] = [state] * len(states)

    monkeypatch.setattr(ws.dist, "get_backend", lambda group: "nccl")
    monkeypatch.setattr(ws.dist, "new_group", unexpected)
    monkeypatch.setattr(ws.dist, "destroy_process_group", unexpected)
    monkeypatch.setattr(ws.dist, "all_gather_object", gather)
    for _ in range(2):
        workspace = ws.CeWorkspace(
            _Transport(), 2, 0, torch.device("cpu"), slots=2, control_group=control
        )
        workspace.drain()
        workspace.close()
    assert used == [control] * 4


@pytest.mark.parametrize("protocol", ["gather", "reduce_scatter"])
def test_state_passes_control_group_to_workspace(monkeypatch, protocol):
    from tensorrt_llm._torch.visual_gen.parallel import token_sharded_ce_gather as gather
    from tensorrt_llm._torch.visual_gen.parallel import token_sharded_ce_reduce_scatter as rs

    monkeypatch.setattr(ws.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(ws.dist, "get_rank", lambda group: 0)
    state_type = gather.CeGatherState if protocol == "gather" else rs.CeReduceScatterState
    control = object()
    state = state_type(object(), "test-control", control_group=control)
    state.ce = _Transport()
    state._make_transport()
    assert state.transport._control_group is control
    assert not state.transport._owns_control_group
    state.close()


def test_workspace_capture_has_no_host_collectives(monkeypatch: pytest.MonkeyPatch) -> None:
    workspace, ce = _workspace()

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("capture must not enter host agreement or recovery")

    monkeypatch.setattr(ws, "_is_capturing", lambda: True)
    monkeypatch.setattr(ws.dist, "all_gather_object", unexpected)
    monkeypatch.setattr(ce, "ready", unexpected)
    with workspace.boundary(0):
        workspace.open(0, [])
    assert workspace._captured
    workspace._needs_recovery = True
    with pytest.raises(RuntimeError, match="Recover CE eagerly"):
        workspace.drain()


def test_workspace_capture_blocks_growth_and_recovery(monkeypatch):
    workspace, ce = _workspace()
    assert workspace._reserve(512, 2, 3)
    cached = workspace.view((0, "payload"), lambda: torch.ones(8))
    monkeypatch.setattr(ws, "_is_capturing", lambda: True)
    workspace.open(0, [(1, 0)])
    workspace.done(0)
    assert workspace._captured
    monkeypatch.setattr(ws, "_is_capturing", lambda: False)
    assert not workspace._reserve(512, 2, 3)
    assert workspace.view((0, "payload"), lambda: None) is cached
    with pytest.raises(RuntimeError, match="grow after a CUDA graph"):
        workspace._reserve(4096, 2, 3)
    monkeypatch.setattr(ws, "_is_capturing", lambda: True)
    workspace.open(1, [(1, 1)])
    workspace.reset()
    with pytest.raises(RuntimeError, match="Recover CE eagerly"):
        workspace.open(0, [(1, 0)])
    with pytest.raises(RuntimeError, match="Close CE eagerly"):
        workspace.close()
    assert "recover" not in ce.events
    monkeypatch.setattr(ws, "_is_capturing", lambda: False)
    ce.recoverable = False
    workspace.close()
    workspace.close()
    assert ce.pool.released and not workspace._views
    assert "recover" not in ce.events


def test_workspace_growth_discards_views(monkeypatch: pytest.MonkeyPatch):
    workspace, ce = _workspace()
    workspace._reserve(512, 2, 3)
    old = workspace.view((0, "payload"), lambda: torch.ones(8))
    reserve = ce.pool.reserve

    def check_reserve(*args):
        assert not workspace._views
        return reserve(*args)

    monkeypatch.setattr(ce.pool, "reserve", check_reserve)
    assert workspace._reserve(4096, 2, 3)
    new = workspace.view((0, "payload"), lambda: torch.zeros(8))
    assert new is not old


@pytest.mark.parametrize("case", ["normal", "eager", "capture", "unsupported_peer", "setup_failed"])
def test_state_uses_collective_transport_factory(monkeypatch, case):
    ce = _Transport()
    calls = []

    class State(ws.CeState):
        def _make_transport(self):
            if case == "setup_failed":
                raise RuntimeError("injected local setup failure")
            self.transport = ws.CeWorkspace(self.ce, 2, 0, torch.device("cpu"), slots=2)

    def create(group, device, min_channels, *, timeout_ms):
        calls.append((group, device, min_channels, timeout_ms))
        return ce

    monkeypatch.setattr(ws.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(ws.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(ws.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(ws.CeTransport, "create", create)
    message = "protocol device requirement not met"

    def agree_capability(results, local_error, *, group):
        assert case == "unsupported_peer" and local_error is None
        results[:] = [None, message]

    group = SimpleNamespace(group_name="test")
    state = State(group, "test", timeout_ms=123_456)
    supported = case != "unsupported_peer"
    with monkeypatch.context() as probe:
        probe.setattr(ws.dist, "all_gather_object", agree_capability)
        if case == "setup_failed":
            with pytest.raises(RuntimeError, match="injected local setup failure"):
                state.probe_once(min_channels=3, what="gather")
            assert state.may_have_live_transport
            assert not state.probe_once(min_channels=3, what="gather")
            assert ce.pool.released and state.transport is state.ce is state.pool is None
            assert len(calls) == 1
            return
        device_error = None if supported else lambda device: None
        assert (
            state.probe_once(min_channels=3, what="gather", device_error=device_error) is supported
        )
        assert state.probe_once(min_channels=3, what="gather") is supported
    assert calls == [(group, torch.device("cpu"), 3, 123_456)]
    assert state.may_have_live_transport is supported
    if not supported:
        assert state.reason == message
        assert ce.pool.released and state.transport is state.ce is state.pool is None
        return
    assert state.transport.ce is ce and state.pool is ce.pool
    State.register(state)
    workspace = state.transport
    workspace._reserve(512, 2, 3)
    workspace.view((0, "payload"), lambda: torch.ones(8))
    if case != "normal":
        monkeypatch.setattr(ws, "_is_capturing", lambda: case == "capture")
        workspace.open(0, [(1, 0)])
        workspace.reset()
        monkeypatch.setattr(ws, "_is_capturing", lambda: False)
        ce.recoverable = case == "eager"
    State.release("test")
    assert ce.pool.released and not workspace._views
    assert state._closed and state.transport is state.ce is state.pool is None
    with pytest.raises(KeyError):
        State.get("test")
    assert ("recover" in ce.events) == (case == "eager")
    state.close()
    State.release("test")


@pytest.mark.parametrize("recoverable", [False, True])
def test_workspace_close_recovers_eager_work(monkeypatch, recoverable):
    workspace, ce = _workspace()
    # A previous successful capture must not make a later eager interruption discardable.
    monkeypatch.setattr(ws, "_is_capturing", lambda: True)
    workspace.open(0, [(1, 0)])
    workspace.done(0)
    monkeypatch.setattr(ws, "_is_capturing", lambda: False)
    workspace.open(1, [(1, 1)])
    workspace.reset()
    ce.recoverable = recoverable
    if recoverable:
        workspace.close()
    else:
        with pytest.raises(ws.CeRestartRequiredError, match="could not recover"):
            workspace.close()
    assert "recover" in ce.events
    assert ce.pool.released == recoverable


@pytest.mark.parametrize("operation", ["reset", "done"])
def test_workspace_records_failed_boundary_exit(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    workspace, ce = _workspace()

    @contextmanager
    def boundary(expected: list):
        try:
            yield
        finally:
            raise RuntimeError("capture exit failed")

    monkeypatch.setattr(ce, "boundary", boundary)
    monkeypatch.setattr(ws, "_is_capturing", lambda: True)
    workspace.open(0, [])
    with pytest.raises(RuntimeError, match="capture exit failed"):
        if operation == "reset":
            workspace.reset()
        else:
            workspace.done(0)
    assert workspace._needs_recovery and workspace._interrupted_capture
    assert not any(workspace._in_flight)
    monkeypatch.setattr(ws, "_is_capturing", lambda: False)
    ce.recoverable = False
    workspace.close()
    assert ce.pool.released and "recover" not in ce.events


class _CollectivePool(_Pool):
    def release(self) -> None:
        ws.dist.barrier(group=self.group)
        super().release()


class _CollectiveTransport(_Transport):
    def ready(self, *, control_group=None) -> bool:
        self.events.append("recover")
        verdicts = [False] * self.pool.world_size
        ws.dist.all_gather_object(verdicts, self.recoverable, group=control_group)
        return all(verdicts)


def _exercise_collective_drain(rank: int, control_group: ws.dist.ProcessGroup) -> None:
    for outcome in (
        "idle",
        "completed",
        "recover",
        "refuse",
        "mixed",
        "active",
        "capture",
        "close",
        "replay",
        "replay_pending",
    ):
        ce = _CollectiveTransport()
        ce.recoverable = outcome != "refuse" or rank == 0
        workspace = ws.CeWorkspace(ce, 2, rank, torch.device("cpu"), slots=2)
        workspace._control_group = control_group
        if outcome in ("replay", "replay_pending"):
            workspace._replays = rank if outcome == "replay" else 0
            workspace._replay_pending = outcome == "replay_pending" and rank == 1
        elif outcome != "idle":
            with patch.object(ws, "_is_capturing", return_value=outcome == "capture"):
                workspace.open(0, [(1 - rank, 0)])
                if outcome == "completed" or (outcome == "mixed" and rank == 1):
                    workspace.done(0)
                elif outcome != "active" or rank == 0:
                    workspace.reset()
        with torch.inference_mode():
            if outcome == "active":
                with pytest.raises(RuntimeError, match="in flight"):
                    workspace.drain()
            elif outcome == "close":
                with pytest.raises(
                    ws.CeRestartRequiredError, match="different lifecycle operations"
                ):
                    if rank == 0:
                        workspace.drain()
                    else:
                        workspace.close()
            elif outcome in ("replay", "replay_pending"):
                with pytest.raises(ws.CeRestartRequiredError, match="replay submissions differ"):
                    workspace.drain()
            elif outcome in ("mixed", "capture"):
                with pytest.raises(
                    ws.CeRestartRequiredError, match="restart the process group"
                ) as caught:
                    workspace.drain()
                assert not isinstance(caught.value, ws.CeUnavailableError)
            elif outcome == "refuse":
                with pytest.raises(ws.CeRestartRequiredError, match="could not recover"):
                    workspace.drain()
            else:
                workspace.drain()
        assert ("recover" in ce.events) == (outcome in ("recover", "refuse"))
        if outcome in ("idle", "completed", "recover"):
            assert not workspace._needs_recovery
            with workspace.boundary(1):
                workspace.open(1, [(1 - rank, 1)])
            workspace.close()
            assert ce.pool.released


def _exercise_transport_recovery(rank: int, control_group: ws.dist.ProcessGroup) -> None:
    # Run the transport's host preflight with simulated GPU work and real Gloo agreement.
    for outcome in ("recover", "disabled", "epoch", "launch", "unmatched"):
        transport = ws.CeTransport.__new__(ws.CeTransport)
        transport.pool = SimpleNamespace(world_size=2, rank=rank, group=object())
        transport._expected = None
        transport._enabled = outcome != "disabled" or rank == 0
        transport._completed = int(outcome == "epoch" and rank == 1)
        transport._unfinished = True
        transport._can_drain = True
        transport._launch_pending = outcome == "launch" and rank == 1
        transport._sent = set()
        transport._received = {(1, 0)} if outcome == "unmatched" and rank == 0 else set()
        finished = []
        with (
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(transport, "_finish", lambda: finished.append(True)),
        ):
            if outcome == "unmatched":
                with pytest.raises(RuntimeError, match="lacks a matching signal"):
                    transport.ready(control_group=control_group)
            else:
                assert transport.ready(control_group=control_group) == (outcome == "recover")
        assert bool(finished) == (outcome == "recover")


def _collective_shutdown_worker(rank: int, rendezvous: str) -> None:
    ws.dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        control_group = ws.dist.new_group(backend="gloo", timeout=timedelta(seconds=20))
        try:
            _exercise_collective_drain(rank, control_group)
            _exercise_transport_recovery(rank, control_group)
        finally:
            ws.dist.destroy_process_group(control_group)
        for peer_state in (
            "interrupted_capture",
            "completed_capture",
            "both_eager",
            "eager",
            "active",
            "idle",
        ):
            ce = _CollectiveTransport()
            ce.pool = _CollectivePool()
            ce.recoverable = peer_state == "both_eager"
            workspace = ws.CeWorkspace(ce, 2, rank, torch.device("cpu"), slots=2)
            # Seed uneven prior capture/eager states without entering eager agreement.
            with patch.object(ws, "_is_capturing", return_value=True):
                if rank == 0 or peer_state != "idle":
                    workspace.open(0, [(1 - rank, 0)])
                    workspace._capturing = not (
                        peer_state == "both_eager" or (rank == 1 and peer_state == "eager")
                    )
                    if rank == 1 and peer_state == "completed_capture":
                        workspace.done(0)
                    elif rank == 0 or peer_state != "active":
                        workspace.reset()
            with torch.inference_mode():
                if peer_state == "active":
                    with pytest.raises(RuntimeError, match="in flight"):
                        workspace.close()
                elif peer_state in ("eager", "idle"):
                    with pytest.raises(ws.CeRestartRequiredError, match="inconsistent"):
                        workspace.close()
                else:
                    workspace.close()
                    workspace.close()
            assert ce.pool.released == (
                peer_state in ("interrupted_capture", "completed_capture", "both_eager")
            )
            assert ("recover" in ce.events) == (peer_state == "both_eager")
    finally:
        ws.dist.destroy_process_group()


def test_workspace_close_agrees_across_ranks(tmp_path: Path) -> None:
    # One two-rank CPU launch checks both release/barrier agreement and collective refusals.
    torch.multiprocessing.spawn(
        _collective_shutdown_worker,
        args=((tmp_path / "shutdown-store").as_uri(),),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("blockwise", [False, True])
def test_graph_guard_counts_only_captured_ce_work(
    monkeypatch: pytest.MonkeyPatch, blockwise: bool
) -> None:
    from contextlib import nullcontext

    from tensorrt_llm._torch.visual_gen import cuda_graph_runner as graphs
    from tensorrt_llm._torch.visual_gen.parallel.token_sharded_tp import TokenShardedSequenceSharder

    workspace, ce = _workspace()
    tp, _ = _tp_with_workspace(monkeypatch, "gather", workspace)
    tp._plan = None
    sharder = TokenShardedSequenceSharder(tp)
    capturing = False
    stream = SimpleNamespace(wait_stream=lambda other: None)

    @contextmanager
    def capture(*args: object, **kwargs: object) -> Iterator[None]:
        nonlocal capturing
        capturing = True
        try:
            yield
        finally:
            capturing = False

    class Graph:
        def replay(self) -> None:
            ce.events.append("replay")

        def reset(self) -> None:
            pass

    monkeypatch.setattr(ws, "_is_capturing", lambda: capturing)
    monkeypatch.setattr(graphs, "nccl_window_graph_capture", capture)
    monkeypatch.setattr(graphs, "make_weak_ref", lambda value: value)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (0, 0))

    class Block(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.numel() == 4:
                with workspace.boundary(0):
                    workspace.open(0, [])
            return x + 1

    model = torch.nn.Module()
    model.sharder = sharder
    model.blocks = torch.nn.ModuleList([Block()])
    if blockwise:
        runner = graphs.wrap_blocks_with_cuda_graphs(model, ["blocks"])["transformer.blocks.0"]
        forward = model.blocks[0]
    else:
        runner = graphs.CUDAGraphRunner(graphs.CUDAGraphRunnerConfig(use_cuda_graph=True))
        forward = runner.wrap(
            model.blocks[0].forward,
            replay_guard=sharder.graph_replay,
            replay_use_counts=sharder.graph_ce_use_counts,
            capture_guard=sharder.graph_capture,
        )
    runner.before_replay = lambda: ce.events.append("before replay")
    forward(torch.ones(4))
    before = workspace.ce_use_count
    forward(torch.ones(4))
    assert workspace.ce_use_count == before + 1
    # Capture another key after CE capture, including its first replay.
    forward(torch.ones(8))
    before = workspace.ce_use_count
    replays = workspace._replays
    forward(torch.ones(8))
    assert workspace.ce_use_count == before
    assert workspace._replays == replays
    assert sorted(runner._graph_requires_replay_guard.values()) == [False, True]
    static = next(
        values[0][0] for values in runner.static_inputs.values() if values[0][0].numel() == 8
    )
    error = torch.OutOfMemoryError("NCCL graph input copy failed")
    original_copy = torch.Tensor.copy_

    def copy(tensor: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if tensor is static:
            raise error
        return original_copy(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    with pytest.raises(torch.OutOfMemoryError) as caught:
        forward(torch.ones(8))
    assert caught.value is error
    assert workspace.ce_use_count == before
    assert workspace._restart_reason is None
    runner.clear()
    assert runner._graph_requires_replay_guard == {}
    tp.close()


@pytest.mark.parametrize("capturing", [False, True])
def test_interrupted_transport_boundary_joins_copy_streams(
    monkeypatch: pytest.MonkeyPatch, capturing: bool
) -> None:
    from contextlib import nullcontext

    events = []
    copy_stream = SimpleNamespace(wait_event=lambda event: None)
    compute_stream = SimpleNamespace(
        record_event=lambda: object(),
        wait_stream=lambda stream: events.append(("join", stream)),
    )
    transport = ws.CeTransport.__new__(ws.CeTransport)
    transport.pool = SimpleNamespace(
        reserved=True,
        channels=2,
        device=torch.device("cpu"),
        signal=lambda peer, channel: events.append("signal"),
    )
    transport._streams = {1: copy_stream}
    transport._enabled = True
    transport._unfinished = transport._launch_pending = False
    transport._expected = None
    transport._sent, transport._received, transport._forked = set(), set(), set()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: compute_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    error = KeyboardInterrupt("interrupt after publishing a copy")
    with pytest.raises(KeyboardInterrupt) as caught:
        with transport.boundary([]):
            transport.push(0, lambda peer: events.append("copy"), destinations=(1,))
            raise error
    events.append("release source")
    assert caught.value is error
    assert events == ["copy", "signal", ("join", copy_stream), "release source"]
    assert transport._unfinished and transport._expected is None
