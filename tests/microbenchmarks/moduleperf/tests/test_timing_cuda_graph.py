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

"""CPU tests for NCCL-window graph-pool ownership in CUDA-graph timing."""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from moduleperf.runner import timing

pytestmark = pytest.mark.cpu_only

_POOL = (7, 11)


class _Event:
    def record(self):
        pass

    def elapsed_time(self, _other):
        return 1.5


class _Graph:
    def __init__(self, log):
        self._log = log

    def replay(self):
        self._log.append("replay")

    def reset(self):
        self._log.append("reset")


def _fake_torch(log):
    @contextmanager
    def unowned_graph(_graph):
        log.append("unowned_capture")
        yield

    @contextmanager
    def inference_mode():
        yield

    cuda = SimpleNamespace(
        CUDAGraph=lambda: _Graph(log),
        Event=lambda enable_timing=False: _Event(),
        graph=unowned_graph,
        graph_pool_handle=lambda: _POOL,
        synchronize=lambda: None,
    )
    return SimpleNamespace(cuda=cuda, inference_mode=inference_mode)


def _fake_nccl_window_graph(log):
    module = types.ModuleType("tensorrt_llm._torch.nccl_window_graph")
    module.owner = None

    @contextmanager
    def nccl_window_graph_capture(graph, pool):
        assert isinstance(graph, _Graph)
        module.owner = pool
        log.append(("capture", pool))
        try:
            yield
        finally:
            module.owner = None

    module.nccl_window_graph_capture = nccl_window_graph_capture
    module.release_nccl_window_graph_owner = lambda pool: log.append(("release", pool))
    module.abandon_nccl_window_graph_owner = lambda pool: log.append(("abandon", pool))
    return module


def _time(torch, fn):
    return timing._time_cuda_graph(
        fn, torch=torch, device=None, warmup=1, iters=2, flush_l2=False, nsys=False
    )


@pytest.fixture
def no_event_recorder(monkeypatch):
    monkeypatch.setattr(timing, "_cuda_event_external_recorder", lambda torch: lambda event: None)


def test_capture_binds_nccl_window_owner_and_releases_after_reset(monkeypatch, no_event_recorder):
    log = []
    module = _fake_nccl_window_graph(log)
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.nccl_window_graph", module)
    owners = []

    times, _ = _time(_fake_torch(log), lambda: owners.append(module.owner))

    assert times == [1.5, 1.5]
    # The pre-capture eager pass is unowned; every captured call is pool-owned.
    assert owners == [None, _POOL, _POOL]
    assert "unowned_capture" not in log
    assert log.index("reset") < log.index(("release", _POOL))
    assert ("abandon", _POOL) not in log


def test_failed_capture_abandons_nccl_window_owner(monkeypatch, no_event_recorder):
    log = []
    monkeypatch.setitem(
        sys.modules, "tensorrt_llm._torch.nccl_window_graph", _fake_nccl_window_graph(log)
    )
    calls = []

    def fn():
        calls.append(None)
        if len(calls) > 1:
            raise RuntimeError("capture failed")

    with pytest.raises(RuntimeError, match="capture failed"):
        _time(_fake_torch(log), fn)

    assert log.index("reset") < log.index(("abandon", _POOL))
    assert ("release", _POOL) not in log


def test_capture_without_tensorrt_llm_uses_plain_torch_graph(monkeypatch, no_event_recorder):
    log = []
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.nccl_window_graph", None)

    times, _ = _time(_fake_torch(log), lambda: None)

    assert times == [1.5, 1.5]
    assert log[0] == "unowned_capture"
    assert log[-1] == "reset"


def test_external_recorder_accepts_optional_stream(monkeypatch):
    recorded = []

    class FakeCudart:
        class _Fn:
            restype = None
            argtypes = None

            def __call__(self, ev, stream, flags):
                recorded.append((ev, stream, flags))
                return 0

        cudaEventRecordWithFlags = _Fn()

    monkeypatch.setattr(timing.ctypes, "CDLL", lambda *_args, **_kwargs: FakeCudart())
    default_stream = SimpleNamespace(cuda_stream=111)
    side_stream = SimpleNamespace(cuda_stream=222)
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda: default_stream))
    recorder = timing._cuda_event_external_recorder(fake_torch)

    recorder(SimpleNamespace(cuda_event=10))
    recorder(SimpleNamespace(cuda_event=20), side_stream)
    assert recorded == [(10, 111, 0x1), (20, 222, 0x1)]


def test_timing_hooks_fire_in_order_for_eager_and_cuda_graph(monkeypatch, no_event_recorder):
    log = []
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.nccl_window_graph", None)
    fake_torch = _fake_torch(log)

    eager_events = []
    timing._time_eager(
        lambda: eager_events.append("fn"),
        torch=fake_torch,
        device=None,
        warmup=1,
        iters=2,
        flush_l2=False,
        collect_kernels=False,
        nsys=False,
        on_warmup_start=lambda: eager_events.append("warmup_start"),
        on_timed_start=lambda: eager_events.append("timed_start"),
        on_iteration_start=lambda i: eager_events.append(("iter", i)),
    )
    assert eager_events == [
        "warmup_start",
        "fn",
        "timed_start",
        ("iter", 0),
        "fn",
        ("iter", 1),
        "fn",
    ]

    graph_events = []
    timing._time_cuda_graph(
        lambda: graph_events.append("fn"),
        torch=fake_torch,
        device=None,
        warmup=1,
        iters=2,
        flush_l2=False,
        nsys=False,
        on_warmup_start=lambda: graph_events.append("warmup_start"),
        on_timed_start=lambda: graph_events.append("timed_start"),
        on_iteration_start=lambda i: graph_events.append(("iter", i)),
    )
    assert graph_events == [
        "warmup_start",
        "fn",
        "timed_start",
        ("iter", 0),
        "fn",
        ("iter", 1),
        "fn",
    ]
