# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model engine must switch the MoE communication timeouts at its warmup transitions.

A relaxed warmup timeout that latches on into serving would leave hang detection permanently
slow, and CUDA graphs record their launch arguments, so capture must use the serving timeouts.
"""

import contextlib
from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.moe.fused_moe import moe_comm_timeout_guard
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import (
    DEFAULT_WARMUP_TIMEOUT_SEC,
    MoECommTimeoutGuard,
)
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.warmup import WarmupAgreement
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def guard(monkeypatch: pytest.MonkeyPatch) -> MoECommTimeoutGuard:
    guard = MoECommTimeoutGuard(environ={}, is_capturing=lambda: False)
    monkeypatch.setattr(moe_comm_timeout_guard, "_DEFAULT_GUARD", guard)
    return guard


class _RecordingProxy:
    name = "recording"

    def __init__(self) -> None:
        self.calls: list[int | None] = []

    def set_timeout_seconds(self, seconds: int | None) -> None:
        self.calls.append(seconds)


class _WarmupScopeStub:
    """Borrows the engine's warmup scope without building a model.

    The scope only touches ``_warmup_depth``, the MoE communication timeouts, and
    ``moe_load_balancer``, which it skips when there is no load balancer.
    """

    warmup_scope = ModelEngine.warmup_scope
    _set_warmup_effects = ModelEngine._set_warmup_effects
    moe_load_balancer = None

    def __init__(self) -> None:
        self._warmup_depth = 0


class _GraphRunnerStub:
    reset_padding_dummies = CUDAGraphRunner.reset_padding_dummies

    def __init__(self) -> None:
        self.enabled = True
        self.is_warmup_only = False
        self.padding_dummy_requests: dict[str, object] = {"stale": object()}

    @contextlib.contextmanager
    def allow_capture(self) -> Iterator[None]:
        yield


class _CaptureGraphsStub(DecoderCudaGraphs):
    """Records the runner mode and the timeout guard state of each CUDA-graph warmup pass."""

    def __init__(self, guard: MoECommTimeoutGuard) -> None:
        self.cuda_graph_runner = _GraphRunnerStub()
        self._agreement = WarmupAgreement(None, Mapping())
        self.passes: list[tuple[bool, bool]] = []
        self._guard = guard
        self._moe_load_balancer = None  # no load balancer: no work between the warmup passes

    def run_cuda_graph_warmup(self, resource_manager: object) -> None:
        self.passes.append((self.cuda_graph_runner.is_warmup_only, self._guard.in_warmup))

    def _warm_inforward_split(self, resource_manager: object) -> None:
        pass


def test_warmup_scope_switches_the_timeouts_both_ways(guard: MoECommTimeoutGuard) -> None:
    proxy = _RecordingProxy()
    guard.register(proxy)
    stub = _WarmupScopeStub()

    with stub.warmup_scope():
        with stub.warmup_scope():
            assert guard.in_warmup
        assert guard.in_warmup
    assert not guard.in_warmup

    with pytest.raises(RuntimeError):
        with stub.warmup_scope():
            raise RuntimeError("warmup failure")

    assert not guard.in_warmup
    assert stub._warmup_depth == 0
    assert proxy.calls == [
        None,
        DEFAULT_WARMUP_TIMEOUT_SEC,
        None,
        DEFAULT_WARMUP_TIMEOUT_SEC,
        None,
    ]


def test_a_load_balancer_prepares_between_the_warmup_pass_and_the_capture(
    guard: MoECommTimeoutGuard,
) -> None:
    """A load balancer's ``before_capture`` (adaptive EPLB's calibration) runs once, after the
    warmup-only pass launched every shape and before the pass that captures."""
    graphs = _CaptureGraphsStub(guard)
    graphs._moe_load_balancer = SimpleNamespace(
        before_capture=lambda: graphs.passes.append("before_capture")
    )
    graphs.warmup_and_capture(resource_manager=None)
    assert graphs.passes == [(True, False), "before_capture", (False, False)]


def test_only_the_capturing_pass_uses_the_serving_timeouts(guard: MoECommTimeoutGuard) -> None:
    graphs = _CaptureGraphsStub(guard)
    guard.set_warmup(True)

    graphs.warmup_and_capture(resource_manager=None)

    assert graphs.passes == [(True, True), (False, False)]
    assert guard.in_warmup
    assert graphs.cuda_graph_runner.padding_dummy_requests == {}
