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

"""CPU-only unit tests for in-chain declarative stage probes."""

from __future__ import annotations

import contextlib
import copy
import functools
import subprocess
import sys
import types
from pathlib import Path
from types import FunctionType, SimpleNamespace

import pytest
from moduleperf.adapters.base import ModuleHandle
from moduleperf.runner import timing as timing_module
from moduleperf.runner.probes import (
    ProbeRecorder,
    StageProbe,
    install_stage_probes,
    time_stage_probes,
)

pytestmark = pytest.mark.cpu_only

_MICROBENCHMARKS_DIR = Path(__file__).resolve().parents[2]


class _FakeStream:
    def __init__(self, stream_id: int) -> None:
        self.cuda_stream = stream_id


class _FakeEvent:
    def __init__(self, env: "_FakeCudaEnv", event_id: int) -> None:
        self._env = env
        self.cuda_event = event_id
        self.timestamp: float | None = None
        self.prerecorded = False
        self.recorded_streams: list[int] = []
        self.external_streams: list[int] = []

    def record(self, stream: _FakeStream | None = None) -> None:
        active = self._env.active_stream if stream is None else stream
        self.recorded_streams.append(active.cuda_stream)
        if not self._env.in_capture:
            self.prerecorded = True
            self.timestamp = self._env.clock.setdefault(active.cuda_stream, 0.0)
        else:
            raise AssertionError("CUDA graph capture must use external event recording")

    def elapsed_time(self, end: "_FakeEvent") -> float:
        assert self.timestamp is not None and end.timestamp is not None
        return float(end.timestamp - self.timestamp)


class _FakeGraph:
    def __init__(self, env: "_FakeCudaEnv") -> None:
        self._env = env

    def replay(self) -> None:
        self._env.replay_count += 1
        for entry in self._env.captured:
            kind = entry[0]
            if kind == "op":
                _, stream_id, ms = entry
                self._env.clock[stream_id] = self._env.clock.get(stream_id, 0.0) + ms
            elif kind == "fork":
                _, src_id, dst_id = entry
                self._env.clock[dst_id] = self._env.clock.get(src_id, 0.0)
            elif kind == "join":
                _, dst_id, src_id = entry
                self._env.clock[dst_id] = max(
                    self._env.clock.get(dst_id, 0.0), self._env.clock.get(src_id, 0.0)
                )
            elif kind == "ext_event":
                _, event, stream_id = entry
                event.timestamp = self._env.clock.get(stream_id, 0.0)

    def reset(self) -> None:
        self._env.graph_reset = True


class _FakeCudaEnv:
    """Lightweight CPU double for torch.cuda streams, events, and CUDA graphs."""

    def __init__(self) -> None:
        self.main_stream = _FakeStream(100)
        self.side_stream = _FakeStream(200)
        self.active_stream = self.main_stream
        self.clock: dict[int, float] = {100: 0.0, 200: 0.0}
        self.in_capture = False
        self.captured: list[tuple] = []
        self.events_created: list[_FakeEvent] = []
        self.events_created_in_capture: list[_FakeEvent] = []
        self.external_calls: list[tuple[int, int, int]] = []
        self.sync_before_capture = False
        self.synced_event_count_before_capture = 0
        self.replay_count = 0
        self.graph_reset = False

    def advance(self, ms: float) -> None:
        sid = self.active_stream.cuda_stream
        if self.in_capture:
            self.captured.append(("op", sid, float(ms)))
        else:
            self.clock[sid] = self.clock.get(sid, 0.0) + float(ms)

    def fork_side_stream(self) -> None:
        if self.in_capture:
            self.captured.append(
                ("fork", self.main_stream.cuda_stream, self.side_stream.cuda_stream)
            )
        else:
            self.clock[self.side_stream.cuda_stream] = self.clock.get(
                self.main_stream.cuda_stream, 0.0
            )

    def join_side_stream(self) -> None:
        if self.in_capture:
            self.captured.append(
                ("join", self.main_stream.cuda_stream, self.side_stream.cuda_stream)
            )
        else:
            self.clock[self.main_stream.cuda_stream] = max(
                self.clock.get(self.main_stream.cuda_stream, 0.0),
                self.clock.get(self.side_stream.cuda_stream, 0.0),
            )

    @contextlib.contextmanager
    def use_stream(self, stream: _FakeStream):
        prev = self.active_stream
        self.active_stream = stream
        try:
            yield
        finally:
            self.active_stream = prev

    def make_torch(self) -> SimpleNamespace:
        env = self

        def _event(enable_timing: bool = False) -> _FakeEvent:
            ev = _FakeEvent(env, len(env.events_created) + 1)
            env.events_created.append(ev)
            if env.in_capture:
                env.events_created_in_capture.append(ev)
            return ev

        def _sync() -> None:
            if not env.in_capture:
                env.sync_before_capture = True
                env.synced_event_count_before_capture = sum(
                    1 for ev in env.events_created if ev.prerecorded
                )

        @contextlib.contextmanager
        def _graph_ctx(_graph: _FakeGraph):
            env.captured.clear()
            env.in_capture = True
            try:
                yield
            finally:
                env.in_capture = False

        @contextlib.contextmanager
        def _device_ctx(_device):
            yield

        @contextlib.contextmanager
        def _inference_mode():
            yield

        cuda = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            current_stream=lambda: env.active_stream,
            device=_device_ctx,
            synchronize=_sync,
            Event=_event,
            CUDAGraph=lambda: _FakeGraph(env),
            graph=_graph_ctx,
            graph_pool_handle=lambda: (1, 2),
        )
        return SimpleNamespace(
            cuda=cuda,
            device=lambda *args: SimpleNamespace(index=0, type="cuda"),
            inference_mode=_inference_mode,
        )

    def make_external_recorder(self):
        env = self

        def _record(event: _FakeEvent, stream: _FakeStream | None = None) -> None:
            active = env.active_stream if stream is None else stream
            assert event.prerecorded, "CUDA graph probe event must be pre-recorded before capture"
            event.external_streams.append(active.cuda_stream)
            env.external_calls.append((event.cuda_event, active.cuda_stream, 0x1))
            if env.in_capture:
                env.captured.append(("ext_event", event, active.cuda_stream))
            else:
                event.timestamp = env.clock.get(active.cuda_stream, 0.0)

        return _record


def _install_fake_cuda(monkeypatch) -> _FakeCudaEnv:
    env = _FakeCudaEnv()
    fake_torch = env.make_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(timing_module, "_require_torch", lambda: fake_torch)
    monkeypatch.setattr(
        timing_module, "_cuda_event_external_recorder", lambda _t: env.make_external_recorder()
    )
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.nccl_window_graph", None)
    return env


def _rebind(fn: FunctionType, **bindings) -> FunctionType:
    return FunctionType(
        fn.__code__, {**fn.__globals__, **bindings}, fn.__name__, fn.__defaults__, fn.__closure__
    )


def test_probes_module_imports_without_torch():
    code = (
        "import sys\n"
        "from moduleperf.runner.probes import StageProbe, time_stage_probes\n"
        "assert StageProbe('router', 'mod:fn').stage == 'router'\n"
        "assert 'torch' not in sys.modules and 'tensorrt_llm' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=_MICROBENCHMARKS_DIR, check=True)


def test_stage_probe_validation():
    with pytest.raises(ValueError, match="non-empty"):
        StageProbe("", "mod:fn")
    with pytest.raises(ValueError, match="<root>:<attr>"):
        StageProbe("router", "mod.fn")
    with pytest.raises(ValueError, match="non-empty root and attr"):
        StageProbe("router", ":fn")
    with pytest.raises(ValueError, match="non-negative"):
        StageProbe("router", "mod:fn", call_indices=(-1,))
    with pytest.raises(ValueError, match="non-negative"):
        StageProbe("router", "mod:fn", call_indices=())


def test_module_global_probe_and_exitstack_restoration(monkeypatch):
    env = _install_fake_cuda(monkeypatch)
    mod_name = "_moduleperf_test_probe_mod_global"
    mod = types.ModuleType(mod_name)

    def router(x):
        env.advance(1.25)
        return x + 1

    def experts(x):
        env.advance(2.5)
        return x * 2

    def chain_body():
        env.advance(0.25)
        y = mod.router(1)
        return mod.experts(y)

    mod.router = router
    mod.experts = experts
    monkeypatch.setitem(sys.modules, mod_name, mod)

    probes = (
        StageProbe("router", f"{mod_name}:router"),
        StageProbe("experts", f"{mod_name}:experts"),
    )
    res = time_stage_probes(
        chain_body, probes, handle=None, mode="eager", warmup=1, iters=3, flush_l2=False
    )

    assert mod.router is router
    assert mod.experts is experts
    assert res["stage_timing_mode"] == "in_chain_probe"
    assert res["fired_stages"] == ["router", "experts"]
    assert res["stage_times_ms"]["router"] == pytest.approx([1.25, 1.25, 1.25])
    assert res["stage_times_ms"]["experts"] == pytest.approx([2.5, 2.5, 2.5])
    assert res["probed_chain_times_ms"] == pytest.approx([4.0, 4.0, 4.0])
    assert res["other_times_ms"] == pytest.approx([0.25, 0.25, 0.25])


def test_rebind_detached_globals_discovery_and_restoration(monkeypatch):
    env = _install_fake_cuda(monkeypatch)
    mod_name = "_moduleperf_test_probe_rebind_mod"
    mod = types.ModuleType(mod_name)

    exec(
        """
def route_fn(x):
    _env.advance(1.0)
    return x + 1

def expert_fn(x):
    _env.advance(3.0)
    return x * 10

def inner_moe(x):
    r = route_fn(x)
    return expert_fn(r)

def outer_moe(x):
    _env.advance(0.5)
    return inner_moe(x)
""",
        mod.__dict__,
    )
    mod._env = env
    monkeypatch.setitem(sys.modules, mod_name, mod)

    orig_route = mod.route_fn
    orig_expert = mod.expert_fn
    forced_calls = []

    def forced_route(x):
        forced_calls.append(x)
        env.advance(1.5)
        return x + 100

    # Nested rebind chain + SimpleNamespace(**vars(mod)) like faked Kimi/Inkling recipes.
    rebound_inner = _rebind(mod.inner_moe, route_fn=forced_route)
    rebound_outer = _rebind(mod.outer_moe, inner_moe=rebound_inner)
    mod_ns = SimpleNamespace(**{**vars(mod), "outer_moe": rebound_outer})

    def chain():
        return mod_ns.outer_moe(5)

    # Also test partial wrapper around chain like AttentionFakedAdapter.run.
    wrapped_chain = functools.partial(lambda f: f(), chain)
    handle = ModuleHandle(module=mod_ns, state={}, introspection={})
    probes = (
        StageProbe("router", f"{mod_name}:route_fn"),
        StageProbe("experts", f"{mod_name}:expert_fn"),
    )

    res = time_stage_probes(
        wrapped_chain, probes, handle, mode="eager", warmup=1, iters=2, flush_l2=False
    )

    # Discovery (1) + warmup (1) + iters (2) = 4 calls, all preserving forced_route!
    assert len(forced_calls) == 4
    assert res["fired_stages"] == ["router", "experts"]
    assert res["stage_times_ms"]["router"] == pytest.approx([1.5, 1.5])
    assert res["stage_times_ms"]["experts"] == pytest.approx([3.0, 3.0])
    assert res["other_times_ms"] == pytest.approx([0.5, 0.5])

    # Every module global and detached __globals__ dict restored identically.
    assert mod.route_fn is orig_route
    assert mod.expert_fn is orig_expert
    assert rebound_inner.__globals__["route_fn"] is forced_route
    assert rebound_inner.__globals__["expert_fn"] is orig_expert
    assert rebound_outer.__globals__["inner_moe"] is rebound_inner


def test_instance_class_static_nn_module_and_dict_targets(monkeypatch):
    env = _install_fake_cuda(monkeypatch)
    mod_name = "_moduleperf_test_probe_class_mod"
    mod = types.ModuleType(mod_name)

    class SubModule:
        def __call__(self, x):
            return self.forward(x)

        def forward(self, x):
            env.advance(1.0)
            return x + 1

    class OpsClass:
        tag = "ops"

        def inst_op(self, x):
            env.advance(2.0)
            return (self.tag, x)

        @classmethod
        def cls_op(cls, x):
            env.advance(0.5)
            return (cls.tag, x)

        @staticmethod
        def static_op(x):
            env.advance(0.25)
            return x * 2

    class ParentModule:
        def __init__(self):
            self._modules = {"q_proj": SubModule()}
            self.ops = OpsClass()
            self.custom_fn = lambda x: (env.advance(0.75), x)[1]

        def __getattr__(self, name):
            if name in self._modules:
                return self._modules[name]
            raise AttributeError(name)

    mod.OpsClass = OpsClass
    monkeypatch.setitem(sys.modules, mod_name, mod)

    parent = ParentModule()
    orig_custom_fn = parent.custom_fn
    orig_dict_fn = lambda x: (env.advance(0.5), x)[1]  # noqa: E731
    handle = ModuleHandle(module=parent, state={"helper": orig_dict_fn}, introspection={})

    def chain():
        y = parent.q_proj(1)
        assert parent.ops.inst_op(y) == ("ops", 2)
        assert OpsClass.cls_op(y) == ("ops", 2)
        assert OpsClass.static_op(y) == 4
        parent.custom_fn(y)
        handle.state["helper"](y)

    probes = (
        StageProbe("q_proj", "handle.module:q_proj"),
        StageProbe("inst_op", "handle.module.ops:inst_op"),
        StageProbe("cls_op", f"{mod_name}:OpsClass.cls_op"),
        StageProbe("static_op", f"{mod_name}:OpsClass.static_op"),
        StageProbe("custom", "handle.module:custom_fn"),
        StageProbe("helper", "handle.state:helper"),
    )

    res = time_stage_probes(chain, probes, handle, mode="eager", warmup=0, iters=2, flush_l2=False)

    assert res["fired_stages"] == ["q_proj", "inst_op", "cls_op", "static_op", "custom", "helper"]
    assert res["stage_times_ms"]["q_proj"] == pytest.approx([1.0, 1.0])
    assert res["stage_times_ms"]["inst_op"] == pytest.approx([2.0, 2.0])
    assert res["stage_times_ms"]["cls_op"] == pytest.approx([0.5, 0.5])
    assert res["stage_times_ms"]["static_op"] == pytest.approx([0.25, 0.25])
    assert res["stage_times_ms"]["custom"] == pytest.approx([0.75, 0.75])
    assert res["stage_times_ms"]["helper"] == pytest.approx([0.5, 0.5])
    assert res["other_times_ms"] == pytest.approx([0.0, 0.0])

    # Restoration checks: inherited methods deleted from instance __dict__; own attrs restored.
    assert "forward" not in vars(parent._modules["q_proj"])
    assert "inst_op" not in vars(parent.ops)
    assert isinstance(OpsClass.__dict__["cls_op"], classmethod)
    assert isinstance(OpsClass.__dict__["static_op"], staticmethod)
    assert parent.custom_fn is orig_custom_fn
    assert handle.state["helper"] is orig_dict_fn


def test_shallow_copied_instance_discovery_and_restoration(monkeypatch):
    env = _install_fake_cuda(monkeypatch)

    class MoeLayer:
        def router_logits(self, x):
            env.advance(1.0)
            return x

        def partial(self, x):
            logits = self.router_logits(x)
            env.advance(2.0)
            return logits

    native_layer = MoeLayer()
    copied_layer = copy.copy(native_layer)
    native_router = native_layer.router_logits
    forced_calls = []

    def forced_router(x):
        forced_calls.append(x)
        native_router(x)
        env.advance(0.5)
        return x

    copied_layer.router_logits = forced_router
    handle = ModuleHandle(module={"layer": native_layer}, state={}, introspection={})

    def chain():
        return copied_layer.partial(1)

    probes = (StageProbe("router", "handle.module.layer:router_logits"),)
    res = time_stage_probes(chain, probes, handle, mode="eager", warmup=0, iters=2, flush_l2=False)

    assert len(forced_calls) == 3  # 1 discovery + 2 timed
    assert res["fired_stages"] == ["router"]
    assert res["stage_times_ms"]["router"] == pytest.approx([1.5, 1.5])
    assert res["other_times_ms"] == pytest.approx([2.0, 2.0])
    # native_layer had inherited router_logits; copied_layer had forced_router in __dict__.
    assert "router_logits" not in vars(native_layer)
    assert copied_layer.router_logits is forced_router


def test_exception_inside_fn_restores_all_patched_targets(monkeypatch):
    env = _install_fake_cuda(monkeypatch)
    mod_name = "_moduleperf_test_probe_exc_mod"
    mod = types.ModuleType(mod_name)

    def op():
        env.advance(1.0)

    class Layer:
        def step(self):
            op()

    mod.op = op
    mod.Layer = Layer
    monkeypatch.setitem(sys.modules, mod_name, mod)

    layer = Layer()
    copied = copy.copy(layer)
    handle = ModuleHandle(module=layer, state={}, introspection={})
    calls = {"n": 0}

    def failing_chain():
        calls["n"] += 1
        copied.step()
        if calls["n"] == 2:
            raise RuntimeError("boom during timed pass")

    probes = (
        StageProbe("step", "handle.module:step"),
        StageProbe("op", f"{mod_name}:op"),
    )

    with pytest.raises(RuntimeError, match="boom during timed pass"):
        time_stage_probes(
            failing_chain, probes, handle, mode="eager", warmup=0, iters=2, flush_l2=False
        )

    assert mod.op is op
    assert "step" not in vars(layer)
    assert "step" not in vars(copied)


def test_call_indices_routing_and_multi_call_aggregation(monkeypatch):
    env = _install_fake_cuda(monkeypatch)
    mod_name = "_moduleperf_test_probe_call_indices"
    mod = types.ModuleType(mod_name)

    def gemm(ms):
        env.advance(ms)

    mod.gemm = gemm
    monkeypatch.setitem(sys.modules, mod_name, mod)

    def chain():
        mod.gemm(1.0)  # idx 0 -> q_proj
        mod.gemm(2.5)  # idx 1 -> o_proj
        mod.gemm(0.5)  # idx 2 -> q_proj (summed with idx 0 -> 1.5)
        mod.gemm(0.75)  # idx 3 -> unmatched -> lands in other

    probes = (
        StageProbe("q_proj", f"{mod_name}:gemm", call_indices=(0, 2)),
        StageProbe("o_proj", f"{mod_name}:gemm", call_indices=(1,)),
    )
    res = time_stage_probes(
        chain, probes, handle=None, mode="eager", warmup=1, iters=3, flush_l2=False
    )

    assert res["fired_stages"] == ["q_proj", "o_proj"]
    assert res["stage_times_ms"]["q_proj"] == pytest.approx([1.5, 1.5, 1.5])
    assert res["stage_times_ms"]["o_proj"] == pytest.approx([2.5, 2.5, 2.5])
    assert res["other_times_ms"] == pytest.approx([0.75, 0.75, 0.75])


def test_nesting_guard_prevents_double_counting(monkeypatch):
    env = _install_fake_cuda(monkeypatch)
    mod_name = "_moduleperf_test_probe_nesting"
    mod = types.ModuleType(mod_name)

    def inner(ms):
        env.advance(ms)

    def outer():
        env.advance(1.0)
        mod.inner(2.0)  # nested inside outer: must NOT double-count or shift inner's idx!

    mod.inner = inner
    mod.outer = outer
    monkeypatch.setitem(sys.modules, mod_name, mod)

    def chain():
        mod.outer()  # total 3.0 ms
        mod.inner(0.5)  # top-level idx 0 -> 0.5 ms

    probes = (
        StageProbe("outer", f"{mod_name}:outer"),
        StageProbe("inner", f"{mod_name}:inner", call_indices=(0,)),
    )
    res = time_stage_probes(
        chain, probes, handle=None, mode="eager", warmup=0, iters=2, flush_l2=False
    )

    assert res["fired_stages"] == ["outer", "inner"]
    assert res["stage_times_ms"]["outer"] == pytest.approx([3.0, 3.0])
    assert res["stage_times_ms"]["inner"] == pytest.approx([0.5, 0.5])
    assert res["other_times_ms"] == pytest.approx([0.0, 0.0])


def test_multi_stream_recording_and_negative_other_preserved(monkeypatch):
    env = _install_fake_cuda(monkeypatch)
    mod_name = "_moduleperf_test_probe_multistream"
    mod = types.ModuleType(mod_name)

    def routed():
        env.advance(2.0)

    def shared():
        env.advance(3.0)

    mod.routed = routed
    mod.shared = shared
    monkeypatch.setitem(sys.modules, mod_name, mod)

    def chain():
        env.fork_side_stream()
        with env.use_stream(env.side_stream):
            mod.shared()  # 3.0 ms on stream 200
        mod.routed()  # 2.0 ms on stream 100 (concurrent with stream 200)
        env.join_side_stream()  # main stream finishes at 3.0 ms

    probes = (
        StageProbe("routed", f"{mod_name}:routed"),
        StageProbe("shared", f"{mod_name}:shared"),
    )
    res = time_stage_probes(
        chain, probes, handle=None, mode="eager", warmup=0, iters=2, flush_l2=False
    )

    assert res["fired_stages"] == ["routed", "shared"]
    assert res["stage_times_ms"]["routed"] == pytest.approx([2.0, 2.0])
    assert res["stage_times_ms"]["shared"] == pytest.approx([3.0, 3.0])
    assert res["probed_chain_times_ms"] == pytest.approx([3.0, 3.0])
    # Overlap yields negative other_times_ms (-2.0 ms); must NOT be clamped.
    assert res["other_times_ms"] == pytest.approx([-2.0, -2.0])

    # Confirm events were actually recorded on both streams (100 and 200).
    recorded_streams = {stream_id for ev in env.events_created for stream_id in ev.recorded_streams}
    assert recorded_streams == {100, 200}


def test_cuda_graph_mode_preallocates_prerecords_syncs_and_uses_external_events(monkeypatch):
    env = _install_fake_cuda(monkeypatch)
    mod_name = "_moduleperf_test_probe_graph"
    mod = types.ModuleType(mod_name)

    def router():
        env.advance(1.0)

    def experts():
        env.advance(2.5)

    mod.router = router
    mod.experts = experts
    monkeypatch.setitem(sys.modules, mod_name, mod)

    def chain():
        env.advance(0.5)
        mod.router()
        with env.use_stream(env.side_stream):
            env.fork_side_stream()
            mod.experts()
        env.join_side_stream()

    probes = (
        StageProbe("router", f"{mod_name}:router"),
        StageProbe("experts", f"{mod_name}:experts"),
    )
    res = time_stage_probes(
        chain, probes, handle=None, mode="cuda_graph", warmup=1, iters=3, flush_l2=False
    )

    assert env.events_created_in_capture == []
    assert env.sync_before_capture is True
    assert env.synced_event_count_before_capture == len(env.events_created)
    assert env.replay_count == 2  # 1 warmup replay + 1 timed replay
    assert env.graph_reset is True
    # Every external event call used flag 0x1; probe events used both stream 100 and 200.
    assert env.external_calls
    assert all(flag == 0x1 for _, _, flag in env.external_calls)
    assert {stream_id for _, stream_id, _ in env.external_calls} == {100, 200}

    assert res["stage_timing_mode"] == "in_chain_probe"
    assert res["fired_stages"] == ["router", "experts"]
    assert res["stage_times_ms"]["router"] == pytest.approx([1.0, 1.0, 1.0])
    assert res["stage_times_ms"]["experts"] == pytest.approx([2.5, 2.5, 2.5])
    # Chain runs 0.5 + 1.0 = 1.5 on stream 100, then forks stream 200 for 2.5 and joins -> 4.0 ms
    assert res["probed_chain_times_ms"] == pytest.approx([4.0, 4.0, 4.0])
    assert res["other_times_ms"] == pytest.approx([0.5, 0.5, 0.5])


def test_empty_and_unfired_probes(monkeypatch):
    called = []
    res = time_stage_probes(lambda: called.append(1), (), handle=None)
    assert called == []
    assert res == {
        "stage_timing_mode": "in_chain_probe",
        "fired_stages": [],
        "stage_times_ms": {},
        "probed_chain_times_ms": [],
        "other_times_ms": [],
    }

    mod_name = "_moduleperf_test_probe_unfired"
    mod = types.ModuleType(mod_name)
    mod.unused = lambda: None
    monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.setattr(
        timing_module,
        "time_callable",
        lambda *a, **kw: pytest.fail("time_callable should not run when no probe fires"),
    )

    discovery_calls = []
    res = time_stage_probes(
        lambda: discovery_calls.append(1),
        (StageProbe("unused", f"{mod_name}:unused"),),
        handle=None,
    )
    assert len(discovery_calls) == 1
    assert res["fired_stages"] == []
    assert res["stage_times_ms"] == {}


def test_install_stage_probes_rolls_back_on_partial_failure(monkeypatch):
    mod_name = "_moduleperf_test_probe_partial_fail"
    mod = types.ModuleType(mod_name)
    orig = lambda: None  # noqa: E731
    mod.ok_fn = orig
    monkeypatch.setitem(sys.modules, mod_name, mod)

    recorder = ProbeRecorder()
    with pytest.raises(AttributeError):
        with contextlib.ExitStack() as stack:
            install_stage_probes(
                stack,
                (
                    StageProbe("ok", f"{mod_name}:ok_fn"),
                    StageProbe("missing", f"{mod_name}:does_not_exist"),
                ),
                handle=None,
                fn=lambda: None,
                recorder=recorder,
            )

    assert mod.ok_fn is orig
