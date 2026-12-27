# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Modeling V2 EPLB: slot layouts, layer registration, each expert call's routing,
the routing op and, under online EPLB, the layer's part in moving experts between slots.

Slot layouts, registration, the routing of an expert call (`eplb_call`) and the online
protocol a layer follows with the balancer are plain Python and run on the CPU. The
routing op, the sum over EP ranks of a slot-routed MoE layer and a real online balancer
moving experts need a GPU.
"""

from __future__ import annotations

import gc
import os
import weakref
import zlib
from collections.abc import Iterator
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from torch import nn

import tensorrt_llm.bindings.internal.runtime as _tbr
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.eplb import eplb as eplb_runtime
from tensorrt_llm._torch.modeling_v2.eplb.eplb import (
    EplbLayer,
    EplbLayers,
    EplbSlots,
    TokenView,
    eplb_call,
    rows_within,
)
from tensorrt_llm._torch.modeling_v2.eplb.eplb_route import eplb_route as op
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
from tensorrt_llm._torch.moe.core.eplb import MoeLoadBalancerIterContext, get_moe_load_balancer
from tensorrt_llm._torch.moe.core.eplb.standard import MoeLoadBalancer, SingleLayerMoeLoadBalancer
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig

__extra_import_path__ = ["..", "~/tests/unittest/_torch/modeling_v2"]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import validating  # noqa: E402 — needs the path declared above

requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
requires_host_accessible = pytest.mark.skipif(
    not torch.cuda.is_available() or not _tbr.is_host_accessible_device_memory_supported(),
    reason="online EPLB needs host-accessible device memory",
)
# The NVFP4 MoE runner the numerical test drives is certified on sm_100 and sm_103 only.
requires_sm10x = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="the NVFP4 MoE runner runs on sm_100 and sm_103 only",
)


# --- slot layouts (CPU) ---------------------------------------------------------------------


@pytest.mark.cpu_only
@pytest.mark.parametrize("ep_rank", range(4))
def test_without_eplb_a_rank_holds_a_contiguous_window(ep_rank):
    slots = EplbSlots.without_eplb(256, 4, ep_rank)
    assert (slots.num_slots, slots.local_slots, slots.slot_offset) == (256, 64, 64 * ep_rank)
    assert slots.slot_experts == tuple(range(64 * ep_rank, 64 * ep_rank + 64))


@pytest.mark.cpu_only
def test_the_default_placement_is_the_builtin_moes():
    """Without assignments, rank r's slots hold the experts from r * E / ep on, wrapping:
    at 288 slots over 4 ranks each rank's 72 slots repeat the next rank's first 8 experts,
    and the last rank's wrap to experts 0-7."""
    config = MoeLoadBalancerConfig(num_slots=288)
    layouts = [EplbSlots.from_config(config, 3, 256, 4, rank) for rank in range(4)]
    for rank, slots in enumerate(layouts):
        assert (slots.num_slots, slots.local_slots, slots.slot_offset) == (288, 72, 72 * rank)
    assert layouts[0].slot_experts == tuple(range(72))
    assert layouts[3].slot_experts == tuple(range(192, 256)) + tuple(range(8))
    assert layouts[0].global_assignments == sum((s.slot_experts for s in layouts), ())


@pytest.mark.cpu_only
def test_given_assignments_place_each_layer():
    a3 = [3, 0, 1, 3, 2, 3, 1, 0]
    a4 = [0, 1, 2, 3, 0, 1, 2, 3]
    config = MoeLoadBalancerConfig(num_slots=8, initial_global_assignments={3: a3, 4: a4})
    assert EplbSlots.from_config(config, 3, 4, 2, 0).slot_experts == (3, 0, 1, 3)
    assert EplbSlots.from_config(config, 3, 4, 2, 1).slot_experts == (2, 3, 1, 0)
    assert EplbSlots.from_config(config, 4, 4, 2, 1).slot_experts == (0, 1, 2, 3)
    with pytest.raises(KeyError):
        EplbSlots.from_config(config, 5, 4, 2, 0)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "assignments, missed",
    [
        ([0, 1, 2, 0, 1, 2], "every one of the 4 experts"),  # expert 3 has no slot
        ([0, 1, 2, 3, 4, 0], "every one of the 4 experts"),  # an expert that does not exist
        ([0, 1, 2, 3, 0], "do not split evenly"),
    ],
)
def test_a_placement_that_loses_an_expert_is_refused(assignments, missed):
    with pytest.raises(ValueError, match=missed):
        EplbSlots.from_assignments(assignments, 4, 2, 0)


@pytest.fixture
def mocked_runtime() -> Iterator[MagicMock]:
    """The C++ balancer and the node's MPI communicator, mocked: registration is the
    Python side's contract."""
    shared_comm = MagicMock()
    shared_comm.Get_rank.return_value = 1
    shared_comm.Get_size.return_value = 4
    with (
        patch("tensorrt_llm.bindings.internal.runtime.MoeLoadBalancer") as runtime,
        patch.object(
            MoeLoadBalancer,
            "_setup_mpi_comm",
            lambda self: setattr(self, "shared_mpi_comm", shared_comm),
        ),
    ):
        yield runtime


@pytest.mark.cpu_only
def test_registering_without_the_engines_balancer_is_an_error():
    assert get_moe_load_balancer() is None
    with pytest.raises(RuntimeError, match="no MoE load balancer is active"):
        EplbLayer.register(EplbSlots.without_eplb(8, 2, 0), top_k=2)


@pytest.mark.cpu_only
@pytest.mark.parametrize("updates", [0, 2], ids=["static", "online"])
def test_registering_adds_the_layer_with_its_placement(
    mocked_runtime: MagicMock, updates: int
) -> None:
    """Trunk and MTP layers have distinct handles but share one stream under online EPLB."""
    placements = [[0, 1, 2, 3, 0, 1, 2, 3], [3, 2, 1, 0, 3, 2, 1, 0]]
    slots = [EplbSlots.from_assignments(p, 4, 4, 1) for p in placements]
    native_layers = [MagicMock(), MagicMock()]
    add_layer = mocked_runtime.return_value.add_layer
    add_layer.side_effect = native_layers
    layers = EplbLayers()
    balancer = MoeLoadBalancer(ep_rank=1, ep_size=4, layer_updates_per_iter=updates)
    try:
        with (
            balancer,
            patch.object(torch.cuda, "Stream", side_effect=MagicMock) as stream,
            patch.object(torch.cuda, "Event"),
        ):
            assert eplb_runtime.get_moe_load_balancer() is balancer
            trunk = layers.register(slots[0], top_k=1)
            mtp = layers.register(slots[1], top_k=1, repeat_count=3)
        assert add_layer.call_args_list == [call(4, 1, 2)] * 2
        for native, placement in zip(native_layers, placements):
            native.set_initial_weight_assignments.assert_called_once_with(placement)
        assert trunk.slots is slots[0] and mtp.slots is slots[1]
        first, second = trunk.balancer_layer, mtp.balancer_layer
        assert first is not second
        assert balancer.single_layer_load_balancers == [first, second]
        assert (first.get_repeat_count(), second.get_repeat_count()) == (1, 3)
        assert first.is_static_routing() == (updates == 0)
        assert stream.call_count == int(updates > 0)
        assert first.aux_stream is second.aux_stream
        assert (first.aux_stream is not None) == (updates > 0)
    finally:
        balancer.shutdown()
    assert get_moe_load_balancer() is None


# --- online EPLB: what a layer tells the balancer (CPU) -----------------------------------------


class _Layer:
    """A balancer layer that records what `EplbLayer` asks of it, in order; with `log`, also
    `(name, step)` in a log several layers share, the order a forward asks them in."""

    def __init__(self, online: bool, load_expert_ids=(), *, log=None, name=None):
        self.online = online
        self.load_expert_ids = list(load_expert_ids)
        self.calls: list = []
        self.log, self.name = log, name
        self.host_tensor_sharer = MagicMock()
        self.slots: dict = {}

    def _record(self, call) -> None:
        self.calls.append(call)
        if self.log is not None:
            self.log.append((self.name, call if isinstance(call, str) else call[0]))

    def is_dynamic_routing(self):
        return self.online

    def get_load_expert_ids(self):
        return self.load_expert_ids

    def start_wait_gpu_stage(self):
        self._record("wait")

    def done_wait_gpu_stage(self):
        self._record("waited")

    def update_statistic_with_global_ids(self, ids, is_first_stage, is_last_stage):
        self._record(("count", ids.tolist(), is_first_stage, is_last_stage))

    def update_local_statistic(self, ids, is_first_stage, is_last_stage):
        self._record(("count_own", ids.tolist(), is_first_stage, is_last_stage))

    def get_local_statistic_tensor(self):
        self._record("histogram")
        return self.histogram

    def update_statistic_with_gathered_statistic(self, statistic):
        self._record(("gathered", statistic.tolist()))

    histogram = torch.tensor([3, 1, 0, 2, 0, 0, 0, 0], dtype=torch.int32)

    def start_set_cpu_stage(self):
        self._record("set")

    def done_set_cpu_stage(self):
        self._record("done")

    def make_tensor_host_accessible(self, t):
        # New storage with the same contents, as the engine's migration gives.
        t.set_(t.clone())
        self._record(("migrate", t.data_ptr()))

    def register_weight_slot(self, local, name, t):
        self.slots[(local, name)] = t


@pytest.fixture
def no_route(monkeypatch) -> list:
    """The routing op returns the ids it is given, and the fixture the replica rule each call
    asked for (`offset_by_ep_rank`): the protocol is the subject here."""
    offsets: list = []

    def route(ids, layer, offset):
        offsets.append(offset)
        return ids

    monkeypatch.setattr(eplb_runtime, "eplb_route", route)
    return offsets


def _ids(*rows):
    return torch.tensor(rows, dtype=torch.int32)


def _route(eplb, ids, **kwargs):
    """One expert call's routing, as a target runs it: the slot ids `eplb_call` yields.
    Static and online EPLB hold no plan."""
    with eplb_call(eplb, ids, **kwargs) as (slot_ids, plan):
        assert plan is None
        return slot_ids


def _online(load_expert_ids=(), **kwargs) -> tuple[EplbLayer, _Layer]:
    """An online layer of 8 experts at EP 2 on rank 0, top-2; `kwargs` go to `EplbLayer`."""
    layer = _Layer(online=True, load_expert_ids=load_expert_ids)
    return EplbLayer(layer, EplbSlots.without_eplb(8, 2, 0), top_k=2, **kwargs), layer


@pytest.mark.cpu_only
def test_a_layer_run_once_a_forward_counts_and_hands_back_once(no_route):
    """A trunk layer: taken on its first chunk, every chunk counted, the statistic complete on
    the last chunk, then handed back -- and the next forward takes it again."""
    eplb, layer = _online()
    _route(eplb, _ids([0, 1], [2, 3]))
    _route(eplb, _ids([4, 5]), last=True)
    eplb.close()
    assert layer.calls == [
        "wait",
        "waited",
        ("count", [[0, 1], [2, 3]], True, False),
        ("count", [[4, 5]], False, True),
        "set",
        "done",
    ]
    layer.calls.clear()
    _route(eplb, _ids([6, 7]), last=True)
    eplb.close()
    assert layer.calls == ["wait", "waited", ("count", [[6, 7]], True, True), "set", "done"]


@pytest.mark.cpu_only
def test_a_layer_run_once_a_draft_step_completes_its_count_when_handed_back(no_route):
    """The MTP layer runs once per draft step and does not know which step is the last, so
    `close` completes the statistic with a call that counts no rows."""
    eplb, layer = _online()
    for step in range(3):
        _route(eplb, _ids([step, 7]))
    eplb.close()
    assert layer.calls == [
        "wait",
        "waited",
        ("count", [[0, 7]], True, False),
        ("count", [[1, 7]], False, False),
        ("count", [[2, 7]], False, False),
        ("count", [], False, True),
        "set",
        "done",
    ]


@pytest.mark.cpu_only
def test_a_layer_that_ran_no_tokens_is_still_taken_and_handed_back(no_route):
    """A forward that drafted nothing: the balancer waits for every layer every forward."""
    eplb, layer = _online()
    eplb.close()
    assert layer.calls == ["wait", "waited", "set", "done"]


@pytest.mark.cpu_only
def test_padding_rows_are_left_out_of_the_count(no_route):
    """Rows `rows` does not name are padding: counted out, whatever their ids; a chunk of
    padding alone is routed but not counted."""
    eplb, layer = _online()
    ids = _ids([0, 1], [2, 3], [7, 7], [4, 5], [7, 7])
    assert torch.equal(_route(eplb, ids, rows=((0, 2), (3, 4))), ids)
    _route(eplb, _ids([7, 7]), rows=(), last=True)
    eplb.close()
    assert layer.calls == [
        "wait",
        "waited",
        ("count", [[0, 1], [2, 3], [4, 5]], True, False),
        ("count", [], False, True),
        "set",
        "done",
    ]


@pytest.mark.cpu_only
def test_prepare_starts_the_wait_that_the_first_call_finishes(no_route):
    """`prepare`, before the router, starts waiting on the balancer's stream; the first call
    finishes the wait, and neither repeats within the forward."""
    eplb, layer = _online()
    eplb.prepare()
    assert layer.calls == ["wait"]
    eplb.prepare()
    _route(eplb, _ids([0, 1]))
    _route(eplb, _ids([2, 3]), last=True)
    assert layer.calls == [
        "wait",
        "waited",
        ("count", [[0, 1]], True, False),
        ("count", [[2, 3]], False, True),
    ]


@pytest.mark.cpu_only
def test_release_hands_back_without_joining_and_close_joins(no_route):
    """`release` hands the layer back on the balancer's stream, once, and leaves the forward's
    stream running; `close` joins it. A call after the release would race the balancer's
    rewrite of the slots, so it is refused."""
    eplb, layer = _online()
    _route(eplb, _ids([0, 1]), last=True)
    eplb.release()
    eplb.release()
    assert layer.calls[-1] == "set" and "done" not in layer.calls
    with pytest.raises(RuntimeError, match="after the layer was released"):
        _route(eplb, _ids([2, 3]))
    eplb.close()
    assert layer.calls == ["wait", "waited", ("count", [[0, 1]], True, True), "set", "done"]


@pytest.mark.cpu_only
def test_a_call_routes_with_the_replica_rule_it_asks_for(no_route):
    """Gathered rows keep the replica choice rank-independent; a layer whose ranks route their
    own tokens can offset it by the rank, which a gathered layer refuses. Without EPLB
    nothing is routed."""
    gathered, _ = _online()
    alltoall, _ = _online(view=TokenView.ALLTOALL)
    _route(gathered, _ids([0, 1]))
    _route(alltoall, _ids([2, 3]), offset_by_ep_rank=True)
    _route(None, _ids([4, 5]), offset_by_ep_rank=True)
    assert no_route == [False, True]
    with pytest.raises(ValueError, match="offset_by_ep_rank"):
        _route(gathered, _ids([6, 7]), offset_by_ep_rank=True)


def _layers(*online: bool) -> tuple[EplbLayers, list]:
    """A target's layers in run order, each on a recording balancer layer, and the log of
    `(layer, step)` they share."""
    log: list = []
    layers = EplbLayers()
    for i, on in enumerate(online):
        layers.add(EplbLayer(_Layer(on, log=log, name=i), EplbSlots.without_eplb(8, 2, 0)))
    return layers, log


@pytest.mark.cpu_only
def test_a_scope_hands_every_layer_back_in_order_and_joins_at_its_end(no_route):
    """Two trunk layers that release themselves after their expert call, and a draft layer run
    twice that nothing releases: the scope hands the draft layer back at its end, after the
    trunk's, and the forward's stream joins the balancer's there, once per layer. The next
    forward takes every layer afresh."""
    layers, log = _layers(True, True, True)
    trunk0, trunk1, draft = layers
    with layers.forward_scope():
        assert layers.in_scope
        for layer in (trunk0, trunk1):
            layer.prepare()
            _route(layer, _ids([0, 1]), last=True)
            layer.release()
        for step in range(2):
            draft.prepare()
            _route(draft, _ids([step, 7]))
        assert all(step != "done" for _, step in log)
    assert not layers.in_scope
    trunk = ["wait", "waited", "count", "set"]
    assert log == [
        *[(0, s) for s in trunk],
        *[(1, s) for s in trunk],
        *[(2, s) for s in ("wait", "waited", "count", "count", "count", "set")],
        (0, "done"),
        (1, "done"),
        (2, "done"),
    ]
    log.clear()
    with layers.forward_scope():
        trunk0.prepare()
    assert log[0] == (0, "wait")


@pytest.mark.cpu_only
def test_a_layer_left_open_goes_back_before_a_later_layer_is_taken(no_route):
    """A layer its target did not release, and one the forward skipped: the next layer's first
    step hands both back first, in order, so the GPU never waits for a layer the balancer
    cannot reach -- which would hang the forward."""
    layers, log = _layers(True, True, True)
    first, _skipped, third = layers
    with layers.forward_scope():
        _route(first, _ids([0, 1]))
        log.clear()
        third.prepare()
        assert log == [
            (0, "count"),
            (0, "set"),
            (1, "wait"),
            (1, "waited"),
            (1, "set"),
            (2, "wait"),
        ]


@pytest.mark.cpu_only
def test_a_forward_that_raises_still_hands_every_layer_back(no_route):
    """An error the engine recovers from, such as a first out-of-memory, ends the forward
    half-run: the scope still hands every layer back in order and joins, so the balancer is
    not left waiting on a layer, and the next forward takes every layer afresh."""
    layers, log = _layers(True, True)
    first, _second = layers
    with pytest.raises(MemoryError):
        with layers.forward_scope():
            _route(first, _ids([0, 1]))
            raise MemoryError("the first forward ran out of memory")
    assert log == [
        *[(0, s) for s in ("wait", "waited", "count", "count", "set")],
        *[(1, s) for s in ("wait", "waited", "set")],
        (0, "done"),
        (1, "done"),
    ]
    log.clear()
    with layers.forward_scope():
        _route(first, _ids([0, 1]), last=True)
    assert log[:2] == [(0, "wait"), (0, "waited")]


class _FailingLayer(_Layer):
    """A balancer layer whose `fail` step raises once, after the balancer has counted it, as
    the engine's stage calls count a step before they run it."""

    def __init__(self, *args, fail: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.fail = fail

    def _record(self, call) -> None:
        super()._record(call)
        if call == self.fail:
            self.fail = None
            raise RuntimeError(f"layer {self.name}: {call} failed")


def _slots() -> EplbSlots:
    return EplbSlots.without_eplb(8, 2, 0)


@pytest.mark.cpu_only
def test_a_wait_that_raised_is_handed_back_and_not_started_again(no_route):
    """A wait the balancer counted but that raised is finished and handed back when the scope
    ends, not started again -- a second start the balancer refuses with an error of its own,
    in place of the first -- and the next forward takes the layer afresh."""
    log: list = []
    layers = EplbLayers()
    layer = layers.add(EplbLayer(_FailingLayer(True, log=log, name=0, fail="wait"), _slots()))
    with pytest.raises(RuntimeError, match="wait failed"):
        with layers.forward_scope():
            layer.prepare()
    assert log == [(0, "wait"), (0, "waited"), (0, "set"), (0, "done")]
    log.clear()
    with layers.forward_scope():
        _route(layer, _ids([0, 1]), last=True)
    assert log == [(0, "wait"), (0, "waited"), (0, "count"), (0, "set"), (0, "done")]


@pytest.mark.cpu_only
def test_a_finished_wait_that_raised_is_not_finished_again(no_route):
    """The same for the end of the wait: a `done` step that raised is not issued again when
    the scope hands the layer back, and the next forward runs as usual."""
    log: list = []
    layers = EplbLayers()
    layer = layers.add(EplbLayer(_FailingLayer(True, log=log, name=0, fail="waited"), _slots()))
    with pytest.raises(RuntimeError, match="waited failed"):
        with layers.forward_scope():
            _route(layer, _ids([0, 1]), last=True)
    assert log == [(0, "wait"), (0, "waited"), (0, "set"), (0, "done")]
    log.clear()
    with layers.forward_scope():
        _route(layer, _ids([0, 1]), last=True)
    assert log == [(0, "wait"), (0, "waited"), (0, "count"), (0, "set"), (0, "done")]


@pytest.mark.cpu_only
def test_a_hand_back_that_failed_refuses_every_later_forward(no_route):
    """A hand-back that raises leaves the balancer waiting for that layer: the layers handed
    back before it are still joined, and every later scope fails at once, naming why, rather
    than running a forward that would wait forever or trip the balancer's stage checks."""
    log: list = []
    layers = EplbLayers()
    first = layers.add(EplbLayer(_Layer(True, log=log, name=0), _slots()))
    layers.add(EplbLayer(_FailingLayer(True, log=log, name=1, fail="set"), _slots()))
    with pytest.raises(RuntimeError, match="set failed"):
        with layers.forward_scope():
            _route(first, _ids([0, 1]), last=True)
    assert log == [
        *[(0, s) for s in ("wait", "waited", "count", "set")],
        *[(1, s) for s in ("wait", "waited", "set")],
        (0, "done"),
    ]
    log.clear()
    with pytest.raises(RuntimeError, match="earlier forward"):
        with layers.forward_scope():
            pass
    assert log == []


@pytest.mark.cpu_only
def test_a_release_that_raised_is_not_issued_again(no_route):
    """A target's own `release` whose hand-back raised: the scope does not issue the hand-back
    a second time -- which the balancer would refuse with an error of its own -- but says the
    hand-back failed, and later scopes are refused."""
    log: list = []
    layers = EplbLayers()
    layer = layers.add(EplbLayer(_FailingLayer(True, log=log, name=0, fail="set"), _slots()))
    with pytest.raises(RuntimeError, match="failed earlier in this forward") as raised:
        with layers.forward_scope():
            _route(layer, _ids([0, 1]), last=True)
            layer.release()
    assert "set failed" in str(raised.value.__context__)
    assert log == [(0, "wait"), (0, "waited"), (0, "count"), (0, "set")]
    with pytest.raises(RuntimeError, match="earlier forward"):
        with layers.forward_scope():
            pass


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure", ["first", "second", "tail", "scope-tail"])
def test_failed_statistic_hands_back_without_retry(no_route: list[bool], failure: str) -> None:
    error = RuntimeError("statistic submission failed")
    attempts = []

    class FailingCount(_Layer):
        def update_statistic_with_global_ids(
            self, ids: torch.Tensor, is_first_stage: bool, is_last_stage: bool
        ) -> None:
            super().update_statistic_with_global_ids(ids, is_first_stage, is_last_stage)
            attempts.append((ids.tolist(), is_first_stage, is_last_stage))
            if len(attempts) == (1 if failure == "first" else 2):
                raise error

    layers = EplbLayers()
    log = []
    layer = layers.add(EplbLayer(FailingCount(True, log=log, name=0), _slots()))
    layers.add(EplbLayer(_Layer(True, log=log, name=1), _slots()))
    with pytest.raises(RuntimeError) as raised:
        with layers.forward_scope():
            _route(layer, _ids([0, 1]))
            if failure == "second":
                _route(layer, _ids([2, 3]), last=True)
            if failure == "tail":
                _route(layer, _ids([7, 7]), rows=(), last=True)
                layer.release()

    assert raised.value is error
    expected = [([[0, 1]], True, False)]
    if failure == "second":
        expected.append(([[2, 3]], False, True))
    elif failure in ("tail", "scope-tail"):
        expected.append(([], False, True))
    assert attempts == expected
    assert log == [
        (0, "wait"),
        (0, "waited"),
        *[(0, "count") for _ in expected],
        (0, "set"),
        (1, "wait"),
        (1, "waited"),
        (1, "set"),
        (0, "done"),
        (1, "done"),
    ]
    with pytest.raises(RuntimeError, match="earlier forward"):
        with layers.forward_scope():
            pass


@pytest.mark.cpu_only
def test_failed_statistic_stops_before_next_native_iteration(
    mocked_runtime: MagicMock, no_route: list[bool]
) -> None:
    """An interrupted forward can recover. A failed count must not strand the native worker."""
    layers = EplbLayers()
    balancer = MoeLoadBalancer(0, 2, 1)
    handle = MagicMock(spec=SingleLayerMoeLoadBalancer)
    handle.is_dynamic_routing.return_value = True
    native = mocked_runtime.return_value
    try:
        with (
            balancer,
            patch.object(torch.cuda, "Stream"),
            patch.object(balancer, "add_layer", return_value=handle),
        ):
            layer = layers.register(_slots(), top_k=2)

        balancer.set_iter_info(enable_statistic=True, enable_update_weights=True)
        with pytest.raises(MemoryError, match="interrupted forward"):
            with MoeLoadBalancerIterContext(balancer), layers.forward_scope():
                _route(layer, _ids([0, 1]), last=True)
                raise MemoryError("interrupted forward")

        handle.update_statistic_with_global_ids.side_effect = RuntimeError("count failed")
        with pytest.raises(RuntimeError, match="count failed"):
            with MoeLoadBalancerIterContext(balancer), layers.forward_scope():
                _route(layer, _ids([0, 1]), last=True)
        assert handle.start_set_cpu_stage.call_count == handle.done_set_cpu_stage.call_count == 2

        # Graph replay also enters the iteration context but does not run the Python scope.
        with pytest.raises(RuntimeError, match="earlier forward"):
            with MoeLoadBalancerIterContext(balancer):
                pytest.fail("entered a new iteration after a failed statistic")
        assert native.start_iter.call_count == native.end_iter.call_count == 2
        assert not balancer.in_iter
    finally:
        balancer.shutdown()
    native.shutdown.assert_called_once_with()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("fail", "statistic_message", "cleanup_message"),
    [
        ("done", "illegal memory access while closing statistic", "join failed"),
        ("set", "statistic failed", "illegal memory access during hand-back"),
    ],
)
def test_cleanup_failure_preserves_both_errors(
    no_route: list[bool], fail: str, statistic_message: str, cleanup_message: str
) -> None:
    from tensorrt_llm._torch.pyexecutor.error_classification import classify_error

    class FailingTail(_Layer):
        def _record(self, call: str | tuple) -> None:
            super()._record(call)
            if call == fail:
                raise RuntimeError(cleanup_message)

        def update_statistic_with_global_ids(
            self, ids: torch.Tensor, is_first_stage: bool, is_last_stage: bool
        ) -> None:
            super().update_statistic_with_global_ids(ids, is_first_stage, is_last_stage)
            if is_last_stage:
                raise RuntimeError(statistic_message)

    layers = EplbLayers()
    handle = FailingTail(True)
    layer = layers.add(EplbLayer(handle, _slots()))
    with pytest.raises(RuntimeError) as raised:
        with layers.forward_scope():
            _route(layer, _ids([0, 1]))
            layer.release()
    message = str(raised.value)
    assert statistic_message in message and cleanup_message in message
    assert classify_error(message) == "immediate_fatal"
    assert str(raised.value.__cause__) == cleanup_message
    assert handle.calls.count(("count", [], False, True)) == 1
    with pytest.raises(RuntimeError, match="earlier forward"):
        with layers.forward_scope():
            pass


@pytest.mark.cpu_only
def test_scope_tail_failure_releases_ids_without_cycle_collection(no_route: list[bool]) -> None:
    class FailingTail(_Layer):
        def update_statistic_with_global_ids(
            self, ids: torch.Tensor, is_first_stage: bool, is_last_stage: bool
        ) -> None:
            if is_last_stage:
                self.tail = weakref.ref(ids)
                raise RuntimeError("tail statistic failed")

    layers = EplbLayers()
    handle = FailingTail(True)
    layer = layers.add(EplbLayer(handle, _slots()))
    enabled = gc.isenabled()
    gc.disable()
    try:
        with pytest.raises(RuntimeError, match="tail statistic failed"):
            with layers.forward_scope():
                _route(layer, _ids([0, 1]))
        assert handle.tail() is None
    finally:
        if enabled:
            gc.enable()


@pytest.mark.cpu_only
@pytest.mark.parametrize("fail", [None, "set", "join"])
def test_counted_ids_stay_alive_until_the_stream_joins(
    no_route: list[bool], fail: str | None
) -> None:
    class Reader(_Layer):
        def update_statistic_with_global_ids(
            self, ids: torch.Tensor, is_first_stage: bool, is_last_stage: bool
        ) -> None:
            self.ids = weakref.ref(ids)

        def start_set_cpu_stage(self) -> None:
            if self.name == 1 and fail == "set":
                raise RuntimeError("set failed")

        def done_set_cpu_stage(self) -> None:
            assert self.ids() is not None
            if self.name == 1 and fail == "join":
                raise RuntimeError("join failed")

    layers = EplbLayers()
    first, second = Reader(True, name=0), Reader(True, name=1)
    for reader in (first, second):
        layers.add(EplbLayer(reader, _slots()))

    def forward() -> None:
        with layers.forward_scope():
            for layer in layers:
                _route(layer, _ids([0, 1], [7, 7], [2, 3]), rows=((0, 1), (2, 3)), last=True)

    if fail:
        with pytest.raises(RuntimeError, match=f"{fail} failed"):
            forward()
        gc.collect()
        assert second.ids() is not None
        with pytest.raises(RuntimeError, match="earlier forward"):
            forward()
    else:
        forward()
        assert second.ids() is None
    assert first.ids() is None


@pytest.mark.cpu_only
def test_nested_scopes_end_the_forward_once(no_route):
    """The core's scope inside the shell's: only the outer one hands back and joins."""
    layers, log = _layers(True)
    (layer,) = layers
    with layers.forward_scope():
        with layers.forward_scope():
            _route(layer, _ids([0, 1]), last=True)
        assert layers.in_scope and (0, "set") not in log
    assert log[-2:] == [(0, "set"), (0, "done")]


@pytest.mark.cpu_only
def test_layers_go_with_their_registry_without_a_cycle_collection():
    """A layer refers to its registry weakly: once the model drops the registry, the layers
    and their balancer handles go at once, not at some later cycle collection that would
    tear a dead balancer's layers down in the middle of another one's work."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        layers, _ = _layers(True, True)
        gone = [weakref.ref(layer) for layer in layers]
        del layers
        assert all(ref() is None for ref in gone)
    finally:
        if enabled:
            gc.enable()


@pytest.mark.cpu_only
def test_without_online_eplb_the_scope_does_nothing(no_route):
    """Static EPLB: the layers only route, inside a scope or not."""
    layers, log = _layers(False, False)
    first, _second = layers
    with layers.forward_scope():
        assert not layers.in_scope
        first.prepare()
        _route(first, _ids([0, 1]), last=True)
        first.release()
    assert log == []


@pytest.mark.cpu_only
def test_static_eplb_routes_alike_and_records_nothing_in_either_view(no_route):
    """Gathered, the ranks route the same rows and keep the replica choice rank-independent;
    an alltoall target asks for it offset by the rank. Static EPLB routes the same way and
    records nothing, with no histogram to carry."""
    for view in (TokenView.GATHERED, TokenView.ALLTOALL):
        offset = view is TokenView.ALLTOALL
        eplb, _ = _online(view=view)
        _route(eplb, _ids([0, 1]), last=True, offset_by_ep_rank=offset)
        eplb.close()
        layer = _Layer(online=False)
        static = EplbLayer(layer, EplbSlots.without_eplb(8, 2, 0), view=view)
        _route(static, _ids([0, 1]), last=True, offset_by_ep_rank=offset)
        assert static.local_statistic() is None
        static.close()
        assert layer.calls == []
    assert no_route == [False, False, True, True]


@pytest.mark.cpu_only
def test_alltoall_counts_own_tokens_and_hands_the_histogram_to_the_last_dispatch(no_route):
    """A trunk layer over two alltoall rounds: each round counts this rank's experts, the
    histogram goes to the dispatch after the last round only, and the balancer takes every
    rank's back. Releasing then only hands the layer back."""
    eplb, layer = _online(view=TokenView.ALLTOALL)
    _route(eplb, _ids([0, 1], [2, 3]))
    assert eplb.local_statistic() is None
    _route(eplb, _ids([4, 5]), last=True)
    histogram = eplb.local_statistic()
    assert torch.equal(histogram, layer.histogram)
    every_rank = torch.stack([histogram, histogram.flip(0)])
    eplb.gathered(every_rank)
    assert eplb.local_statistic() is None
    with pytest.raises(AssertionError, match="once"):
        eplb.gathered(every_rank)
    eplb.close()
    assert layer.calls == [
        "wait",
        "waited",
        ("count_own", [[0, 1], [2, 3]], True, False),
        ("count_own", [[4, 5]], False, True),
        "histogram",
        ("gathered", every_rank.tolist()),
        "set",
        "done",
    ]


@pytest.mark.cpu_only
def test_the_gathered_histogram_outlives_the_caller_until_the_layer_closes(no_route):
    """The balancer sums the gathered histogram on its own stream, which joins the forward's
    only when the layer closes, so the layer holds it until then: a copy the caller drops
    right after `gathered` cannot be freed and reused before the balancer reads it."""
    eplb, _ = _online(view=TokenView.ALLTOALL)
    _route(eplb, _ids([0, 1]), last=True)
    histogram = eplb.local_statistic()
    every_rank = torch.stack([histogram, histogram])
    held = weakref.ref(every_rank)
    eplb.gathered(every_rank)
    del every_rank
    assert held() is not None
    eplb.close()
    assert held() is None


@pytest.mark.cpu_only
def test_alltoall_draft_steps_add_up_to_one_histogram(no_route):
    """The MTP layer under an alltoall: each draft step is a pass that ends on `last`, and
    the histogram completes on the last of `repeat_count` passes, so one dispatch carries
    every draft step's experts."""
    eplb, layer = _online(view=TokenView.ALLTOALL, repeat_count=3)
    for step in range(3):
        _route(eplb, _ids([step, 7]), last=True)
        assert (eplb.local_statistic() is None) == (step < 2)
    eplb.gathered(torch.zeros(2, 8, dtype=torch.int32))
    eplb.close()
    assert [c for c in layer.calls if isinstance(c, tuple)] == [
        ("count_own", [[0, 7]], True, False),
        ("count_own", [[1, 7]], False, False),
        ("count_own", [[2, 7]], False, True),
        ("gathered", [[0] * 8, [0] * 8]),
    ]


@pytest.mark.cpu_only
def test_an_alltoall_rank_without_tokens_still_carries_a_histogram(no_route):
    """A rank with no tokens of its own counts no rows, which still starts and completes its
    histogram, so it holds a histogram of nothing when the dispatch carries every rank's;
    nothing is routed."""
    eplb, layer = _online(view=TokenView.ALLTOALL)
    _route(eplb, torch.empty((0, 2), dtype=torch.int32), last=True, offset_by_ep_rank=True)
    assert eplb.local_statistic() is not None
    assert layer.calls[2] == ("count_own", [], True, True)
    assert no_route == []


@pytest.mark.cpu_only
@pytest.mark.parametrize("passes", [0, 1])
def test_an_alltoall_histogram_no_dispatch_carried_is_completed_empty_on_every_rank(
    no_route, passes
):
    """No rank ran the layer (a forward that drafted nothing), or every rank ran fewer passes
    than `repeat_count`: no dispatch carried this forward's histogram, so every rank hands
    the balancer the same empty one -- the window ages -- rather than each rank its own."""
    eplb, layer = _online(view=TokenView.ALLTOALL, repeat_count=3)
    for step in range(passes):
        _route(eplb, _ids([step, 7]), last=True)
    eplb.close()
    counted = [("count_own", [[0, 7]], True, False)] * passes
    assert layer.calls == [
        "wait",
        "waited",
        *counted,
        ("count_own", [], passes == 0, True),
        "histogram",
        ("gathered", [[0] * 8, [0] * 8]),
        "set",
        "done",
    ]


@pytest.mark.cpu_only
def test_an_alltoall_histogram_a_dispatch_carried_but_nothing_gathered_is_refused(no_route):
    """A forward that raised between the dispatch that carried this rank's histogram and
    `gathered`: the other ranks may have handed the balancer what that dispatch returned, so
    the hand-back refuses to complete an empty histogram in its place, and later scopes are
    refused, rather than this rank placing its slots by other data than theirs."""
    log: list = []
    layers = EplbLayers()
    layer = layers.add(
        EplbLayer(_Layer(True, log=log, name=0), _slots(), top_k=2, view=TokenView.ALLTOALL)
    )
    with pytest.raises(RuntimeError, match=r"gathered\(\) did not take"):
        with layers.forward_scope():
            _route(layer, _ids([0, 1]), last=True)
            assert layer.local_statistic() is not None
            raise MemoryError("the forward failed after the dispatch")
    assert (0, "gathered") not in log and (0, "set") not in log, log
    with pytest.raises(RuntimeError, match="could not hand every EPLB layer back"):
        with layers.forward_scope():
            pass


@pytest.mark.cpu_only
def test_rows_within_a_chunk():
    tokens = ((0, 5), (8, 13), (16, 18))
    assert rows_within(None, 0, 4) is None
    assert rows_within(tokens, 0, 4) == ((0, 4),)
    assert rows_within(tokens, 4, 12) == ((0, 1), (4, 8))
    assert rows_within(tokens, 13, 16) == ()
    assert rows_within(tokens, 12, 20) == ((0, 1), (4, 6))


@pytest.mark.cpu_only
def test_without_online_eplb_a_layer_only_routes(no_route):
    """Static EPLB: no statistic, no hand-over, no host copies, no binding."""
    layer = _Layer(online=False, load_expert_ids=range(8))
    eplb = EplbLayer(layer, EplbSlots.without_eplb(8, 2, 0))
    weight = nn.Parameter(torch.arange(8.0).reshape(4, 2), requires_grad=False)
    before = weight.data_ptr()
    _route(eplb, _ids([0, 1]), last=True)
    eplb.close()
    eplb.share_experts({"w": weight}, lambda name, expert: pytest.fail("read an expert"))
    eplb.bind_slots({"w": weight})
    assert layer.calls == [] and layer.slots == {} and eplb.host_experts == ()
    assert weight.data_ptr() == before
    assert not layer.host_tensor_sharer.method_calls


@pytest.mark.cpu_only
def test_host_copies_are_this_ranks_share_of_the_experts():
    """Each name: this rank's share of the experts handed over in the slot layout, every
    other expert announced with a slot's shape and dtype; then the layer's copies go to
    shared memory, once."""
    eplb, layer = _online(load_expert_ids=(2, 3))
    slot_weights = {"w": torch.zeros(4, 3, 2, dtype=torch.uint8), "s": torch.zeros(4)}
    read = []

    def expert_weight(name, expert):
        read.append((name, expert))
        return torch.full((3, 2), expert, dtype=torch.uint8) if name == "w" else torch.tensor(1.0)

    eplb.share_experts(slot_weights, expert_weight)
    assert eplb.host_experts == (2, 3)
    assert read == [("w", 2), ("w", 3), ("s", 2), ("s", 3)]
    calls = layer.host_tensor_sharer.method_calls
    shared = [c.args[:2] for c in calls if c[0] == "share_host_tensor_with_shape"]
    announced = [c.args for c in calls if c[0] == "pre_register_host_tensor_with_shape"]
    assert shared == [(2, "w"), (3, "w"), (2, "s"), (3, "s")]
    assert [a[:2] for a in announced] == [
        (e, n) for n in ("w", "s") for e in range(8) if e not in (2, 3)
    ]
    assert {(a[1], a[2], tuple(a[3])) for a in announced} == {
        ("w", torch.uint8, (3, 2)),
        ("s", torch.float32, ()),
    }
    assert calls[-1][0] == "finalize_layer_weights"
    assert [c[0] for c in calls].count("finalize_layer_weights") == 1


@pytest.mark.cpu_only
def test_a_copy_unlike_a_slot_is_refused():
    eplb, _ = _online(load_expert_ids=(0,))
    with pytest.raises(AssertionError, match="a slot is"):
        eplb.share_experts({"w": torch.zeros(4, 3)}, lambda name, expert: torch.zeros(2))


@pytest.mark.cpu_only
def test_binding_moves_every_slot_weight_and_registers_each_slot():
    """A parameter keeps its identity and takes the new storage; a plain tensor moves in
    place; each slot is registered as a view of the new storage."""
    eplb, layer = _online()
    param = nn.Parameter(torch.arange(24.0).reshape(4, 6), requires_grad=False)
    scale = torch.arange(4.0)
    old = param.data_ptr(), scale.data_ptr()
    eplb.bind_slots({"w": param, "s": scale})
    assert param.data_ptr() != old[0] and scale.data_ptr() != old[1]
    assert [c[1] for c in layer.calls] == [param.data_ptr(), scale.data_ptr()]
    assert torch.equal(param, torch.arange(24.0).reshape(4, 6))
    assert torch.equal(scale, torch.arange(4.0))
    for local in range(4):
        assert layer.slots[(local, "w")].data_ptr() == param[local].data_ptr()
        assert layer.slots[(local, "s")].data_ptr() == scale[local].data_ptr()
    assert len(layer.slots) == 8

    # The loader may run a target's post-load hook twice: the slots stay as registered.
    calls, ptrs = len(layer.calls), (param.data_ptr(), scale.data_ptr())
    eplb.bind_slots({"w": param, "s": scale})
    assert len(layer.calls) == calls and (param.data_ptr(), scale.data_ptr()) == ptrs
    with pytest.raises(AssertionError, match="moved after the balancer registered them"):
        eplb.bind_slots({"w": param, "s": torch.arange(4.0)})


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "bad_scale, error, message",
    [
        (torch.zeros(8, 3)[:4], AssertionError, "storage"),
        (torch.zeros(3, 4).T, ValueError, "contiguous slots"),
        (torch.zeros(3), ValueError, "contiguous slots"),
        (torch.tensor(1.0), ValueError, "contiguous slots"),
        (torch.empty(4, device="meta"), ValueError, "no storage"),
    ],
    ids=["partial-storage", "strided", "slot-count", "scalar", "meta"],
)
def test_binding_checks_every_slot_before_moving_any_weight(
    bad_scale: torch.Tensor, error: type[Exception], message: str
) -> None:
    eplb, layer = _online()
    weight = nn.Parameter(torch.arange(12.0).view(4, 3), requires_grad=False)
    before = weight.data_ptr()
    with pytest.raises(error, match=message):
        eplb.bind_slots({"weight": weight, "scale": bad_scale})
    assert weight.data_ptr() == before
    assert not eplb.bound and not layer.slots and not layer.calls


@pytest.mark.cpu_only
def test_binding_rejects_two_names_for_the_same_storage() -> None:
    eplb, layer = _online()
    scale = torch.ones(4)
    with pytest.raises(ValueError, match="distinct storage"):
        eplb.bind_slots({"gate": scale, "up": scale.view(4)})
    assert not eplb.bound and not layer.slots and not layer.calls


@pytest.mark.cpu_only
def test_binding_matches_the_shared_expert_layout_before_migration() -> None:
    eplb, layer = _online()
    weight, scale = torch.zeros(4, 3), torch.zeros(4)
    slots = {"weight": weight, "scale": scale}
    eplb.share_experts(slots, lambda name, expert: slots[name][0])
    for wrong in (
        {"weight": weight},
        {**slots, "scale": scale.view(4, 1)},
        {**slots, "scale": scale.half()},
    ):
        with pytest.raises(ValueError, match="expert layout"):
            eplb.bind_slots(wrong)
    assert not eplb.bound and not layer.slots and not layer.calls
    eplb.bind_slots(slots)
    assert eplb.bound and len(layer.slots) == 8
    with pytest.raises(ValueError, match="expert layout"):
        eplb.bind_slots({**slots, "scale": scale.view(4, 1)})


# --- the routing of one expert call (CPU) ---------------------------------------------------


@pytest.mark.cpu_only
def test_without_eplb_a_call_routes_to_the_expert_ids():
    ids = torch.tensor([[3, 1], [0, 2]], dtype=torch.int32)
    with eplb_call(None, ids) as (slot_ids, plan):
        assert slot_ids is ids
        assert plan is None


@pytest.mark.cpu_only
def test_a_registered_layer_routes_each_call_through_its_balancer(mocked_runtime, monkeypatch):
    """Each call routes its own ids with the layer's balancer handle and the same slot on
    every rank (`offset_by_ep_rank=False`), and static EPLB has no plan to hold."""
    assert eplb_runtime.eplb_route is op
    routed = []

    def route(ids, balancer_layer, offset_by_ep_rank):
        routed.append((ids, balancer_layer, offset_by_ep_rank))
        return ids + 100

    monkeypatch.setattr(eplb_runtime, "eplb_route", route)
    slots = EplbSlots.from_config(MoeLoadBalancerConfig(num_slots=288), 3, 256, 4, 1)
    balancer = MoeLoadBalancer(ep_rank=1, ep_size=4, layer_updates_per_iter=0)
    try:
        with balancer:
            layer = EplbLayer.register(slots, top_k=8)
        first = torch.tensor([[5, 6]], dtype=torch.int32)
        second = torch.tensor([[7, 8], [9, 10]], dtype=torch.int32)
        for ids in (first, second):
            with eplb_call(layer, ids) as (slot_ids, plan):
                assert torch.equal(slot_ids, ids + 100)
                assert plan is None
    finally:
        balancer.shutdown()
    assert len(routed) == 2
    for (ids, handle, offset), want in zip(routed, (first, second)):
        assert ids is want
        assert handle is layer.balancer_layer
        assert offset is False


# --- the routing op (GPU) ---------------------------------------------------------------------


def _placement(experts: int, slots: int, ep_size: int, hot_replicas: int, seed: int) -> list:
    """`slots` global slots over `ep_size` ranks, unlike the default placement.

    Every expert once, in a shuffled order; then the spare slots: the hottest expert
    `hot_replicas` times in all, one more copy of others, and on rank 0 a second copy of
    an expert rank 0 already holds.
    """
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(experts, generator=g).tolist()
    per_rank, spare = experts // ep_size, (slots - experts) // ep_size
    hot = order[-1]
    # Rank 0's first spare slot is kept for its second copy, so no copy of `hot` lands there.
    kept = 1 if spare else 0
    copies = min(hot_replicas - 1, ep_size * spare - kept)
    extra = [None] * kept + [hot] * copies
    extra += [e for e in order if e != hot][: ep_size * spare - len(extra)]
    out = []
    for rank in range(ep_size):
        own = order[rank * per_rank : (rank + 1) * per_rank]
        mine = extra[rank * spare : (rank + 1) * spare]
        if rank == 0 and spare:
            mine[0] = own[0]
        out += own + mine
    assert out.count(hot) == 1 + copies, (out.count(hot), hot_replicas)
    return out


def _expert_ids(tokens: int, experts: int, top_k: int, seed: int) -> torch.Tensor:
    """`[tokens, top_k]` int32: each token's distinct experts, as a router emits them."""
    g = torch.Generator().manual_seed(seed)
    rows = [torch.randperm(experts, generator=g)[:top_k] for _ in range(tokens)]
    return torch.stack(rows).to(torch.int32).cuda()


class _Balancers:
    """One static load balancer per EP rank, each holding the layer at `placement`: what
    every rank of an EP group builds."""

    def __init__(self, experts: int, top_k: int, placement: list, ep_size: int):
        self.balancers = [MoeLoadBalancer(rank, ep_size, 0) for rank in range(ep_size)]
        self.layers = []
        for balancer in self.balancers:
            layer = balancer.add_layer(experts, top_k, len(placement) // ep_size)
            layer.set_initial_weight_assignments(placement)
            self.layers.append(layer)

    def shutdown(self) -> None:
        for balancer in self.balancers:
            balancer.shutdown()


# The shapes the default deepseek target routes, by target directory under `models/`: the
# 8192-row chunk its attention-DP gather fills, at the two layouts it runs EPLB at.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "deepseek_v3/r1_0528_nvfp4__sm_10x__default": (
        Cell(
            why="deepseek default at dep4: 288 slots, an 8192-row chunk",
            spec=dict(experts=256, slots=288, ep_size=4, top_k=8, tokens=8192),
        ),
        Cell(
            why="deepseek default at dep8: 288 slots, 36 a rank, an 8192-row chunk",
            spec=dict(experts=256, slots=288, ep_size=8, top_k=8, tokens=8192),
        ),
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


@requires_gpu
@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell) -> None:
    """Every rank routes the same ids to the same slots; each slot holds the token's expert;
    an expert held once maps to its slot; and within each 1024-id block the kernel
    arbitrates, an expert's occurrences are spread over its replicas round-robin."""
    spec = cell.spec
    seed = zlib.crc32(cell.why.encode()) % 2**31
    placement = _placement(
        spec["experts"], spec["slots"], spec["ep_size"], spec.get("hot_replicas", 2), seed
    )
    ids = _expert_ids(spec["tokens"], spec["experts"], spec["top_k"], seed)
    group = _Balancers(spec["experts"], spec["top_k"], placement, spec["ep_size"])
    try:
        with validating(op):
            routed = [op(ids, layer) for layer in group.layers]
        ref = op.reference(ids, group.layers[0])
    finally:
        group.shutdown()

    got = routed[0]
    assert got.dtype is torch.int32 and got.shape == ids.shape
    for other in routed[1:]:
        assert torch.equal(other, got), "EP ranks routed the same ids to different slots"
    slot_expert = torch.tensor(placement, dtype=torch.int32, device="cuda")
    assert torch.equal(slot_expert[got.long()], ids), "a slot does not hold the token's expert"
    assert torch.equal(slot_expert[ref.long()], ids), "the reference's slot does not either"

    replicas = torch.bincount(slot_expert.long(), minlength=spec["experts"])
    single = replicas[ids.long()] == 1
    assert torch.equal(got[single], ref[single]), "an expert held once left its slot"

    flat_ids, flat_slots = ids.flatten().tolist(), got.flatten().tolist()
    for start in range(0, len(flat_ids), 1024):
        block = list(zip(flat_ids[start : start + 1024], flat_slots[start : start + 1024]))
        for expert in {e for e, _ in block if replicas[e] > 1}:
            counts = [0] * len(placement)
            for e, s in block:
                if e == expert:
                    counts[s] += 1
            held = [counts[s] for s, e in enumerate(placement) if e == expert]
            assert max(held) - min(held) <= 1, (expert, held)


@requires_gpu
def test_an_id_outside_the_experts_routes_to_no_slot() -> None:
    placement = _placement(16, 24, 4, 2, seed=7)
    ids = torch.tensor([[0, 15], [-1, 3], [16, 4]], dtype=torch.int32, device="cuda")
    group = _Balancers(16, 2, placement, 4)
    try:
        got = op(ids, group.layers[0])
        ref = op.reference(ids, group.layers[0])
    finally:
        group.shutdown()
    assert got[1, 0].item() == got[2, 0].item() == ref[1, 0].item() == len(placement)


# --- a slot-routed layer sums to the layer (GPU) ---------------------------------------------


@requires_sm10x
def test_slot_windows_sum_to_the_layer() -> None:
    """Under EPLB each rank runs its slot window on slot-routed ids, and the windows add up
    to the layer: the DeepSeek-V3-Lite routed geometry (72 experts, H 2560, I 1536, top-6)
    at 80 slots over 4 ranks, with replicas across and within ranks, against the 72-expert
    layer without EPLB.

    The slot weights are the expert stack's own rows, gathered by the placement, and the
    route is the engine's kernel on one balancer per rank -- so this checks, independently
    of any target, that slot ids, slot windows and replicated weights compose: a slot id
    landing in the wrong window, or a window loaded with another slot's expert, moves the
    sum by far more than the kernel's own error.
    """
    from _fp4_moe_test_utils import (
        _assert_moe_close,
        _build,
        _calibrate_g2,
        _call,
        _rand_activation,
        _ref_moe,
        _routing,
        _scalars,
    )

    experts, slots, ep_size, hidden, top_k = 72, 80, 4, 2560, 6
    args, ref = _build(experts, hidden, 1536, seed=7280)
    placement = _placement(experts, slots, ep_size, hot_replicas=3, seed=80)
    local = slots // ep_size
    gen = torch.Generator(device="cuda").manual_seed(8072)
    g1 = 137.0
    data, sf, x = _rand_activation(1024, hidden, g1, gen)
    ids, wts = _routing(1024, experts, top_k, gen)
    g2 = _calibrate_g2(x, ids, ref)
    s1, sg, s2 = _scalars(experts, g1, g2)

    full = _call(
        data,
        sf,
        args,
        experts,
        top_k,
        topk_ids=ids,
        topk_weights=wts,
        output1_scale_scalar=s1,
        output1_scale_gate_scalar=sg,
        output2_scale_scalar=s2,
    )[0]
    want = _ref_moe(x, ids, wts, ref, g2).to(torch.bfloat16)
    _assert_moe_close(full, want)

    group = _Balancers(experts, top_k, placement, ep_size)
    try:
        routed = [op(ids, layer) for layer in group.layers]
    finally:
        group.shutdown()
    parts = []
    for rank in range(ep_size):
        assert torch.equal(routed[rank], routed[0])
        held = torch.tensor(placement[rank * local : (rank + 1) * local], device="cuda")
        window = {
            k: args[k][held].contiguous()
            for k in (
                "gemm1_weights",
                "gemm1_weights_scale",
                "gemm2_weights",
                "gemm2_weights_scale",
            )
        }
        window["intermediate_size"] = args["intermediate_size"]
        parts.append(
            _call(
                data,
                sf,
                window,
                slots,
                top_k,
                local_expert_offset=rank * local,
                local_num_experts=local,
                topk_ids=routed[rank],
                topk_weights=wts,
                output1_scale_scalar=s1[held].contiguous(),
                output1_scale_gate_scalar=sg[held].contiguous(),
                output2_scale_scalar=s2[held].contiguous(),
            )[0]
        )
    summed = sum(p.float() for p in parts).to(torch.bfloat16)
    _assert_moe_close(summed, want)


# --- a real online balancer moves experts into slots (GPU) -----------------------------------


@requires_host_accessible
def test_an_online_balancer_moves_experts_into_slots() -> None:
    """Rank 0 of two under online EPLB, through `EplbLayer` alone: host copies, binding, one
    forward over two calls -- the first one's tokens all pick experts 6 and 7, the second
    one's 2 and 3 -- whose statistic `close` completes, then a forward without updates,
    which waits for the move.

    The default placement holds 6 and 7 only on rank 1, and 2 and 3 only on rank 0. The
    spare slots replicate experts of both calls -- a statistic that dropped either call, or
    kept only the last, would replicate only one pair -- rank 0 holds some of the replicas
    of 6 and 7, every one of its slots holds exactly the host copy of the expert the
    balancer placed there -- the bytes and the scalar -- and the route sends each id to a
    slot that holds it.
    """
    experts, ep_size, top_k = 8, 2, 2
    config = MoeLoadBalancerConfig(num_slots=12, layer_updates_per_iter=1)
    slots = EplbSlots.from_config(config, 3, experts, ep_size, 0)

    def expert_weight(name: str, expert: int) -> torch.Tensor:
        if name == "w":
            return torch.full((4, 16), 10 + expert, dtype=torch.uint8, device="cuda")
        return torch.tensor(0.5 + expert, dtype=torch.float32, device="cuda")

    weights = {
        "w": torch.stack([expert_weight("w", e) for e in slots.slot_experts]).contiguous(),
        "s": torch.stack([expert_weight("s", e) for e in slots.slot_experts]).contiguous(),
    }
    balancer = MoeLoadBalancer(0, ep_size, 1, shared_memory_base_name=f"mv2_eplb_{os.getpid()}")
    try:
        with balancer:
            eplb = EplbLayer.register(slots, top_k)
        assert eplb.online and eplb.host_experts == tuple(range(experts))
        eplb.share_experts(weights, expert_weight)
        eplb.bind_slots(weights)
        balancer.register_weight_slots_after_to_cuda()
        balancer.finalize_model()

        hot = torch.tensor([[6, 7]] * 40 + [[2, 3]] * 24, dtype=torch.int32, device="cuda")
        for updates in (True, False):
            balancer.set_iter_info(enable_statistic=True, enable_update_weights=updates)
            with MoeLoadBalancerIterContext(balancer):
                # Hand the layer back even when a call fails, or shutting the balancer down
                # waits for it forever.
                try:
                    if updates:
                        _route(eplb, hot[:40])
                        _route(eplb, hot[40:])
                    else:
                        routed = _route(eplb, hot, last=True)
                finally:
                    eplb.close()
        torch.cuda.synchronize()

        placement = eplb.balancer_layer.get_old_rank_expert_ids()
        mine = list(placement[0])
        held = sum(placement, [])
        replicated = {e for e in held if held.count(e) > 1}
        assert replicated & {6, 7} and replicated & {2, 3}, placement
        assert {6, 7} & set(mine), placement
        for local, expert in enumerate(mine):
            assert torch.equal(weights["w"][local], expert_weight("w", expert)), (local, expert)
            assert torch.equal(weights["s"][local], expert_weight("s", expert)), (local, expert)
        slot_expert = torch.tensor(sum(placement, []), dtype=torch.int32, device="cuda")
        assert torch.equal(slot_expert[routed.long()], hot)
    finally:
        balancer.shutdown()


@requires_host_accessible
@pytest.mark.parametrize("serving", [False, True], ids=["warmup", "serving"])
def test_scoped_layers_on_one_stream_move_experts_under_multi_stream(serving: bool) -> None:
    """Two layers registered through `EplbLayers` share one balancer stream. Under multi-stream
    -- as in a captured forward -- each forward runs in a scope: the first layer prepares before
    its router stand-in, routes and releases; the second only routes, and the scope hands it
    back. The waits and hand-backs run on the shared stream and the forward's joins once at
    the scope's end; both layers' hot experts still move, and nothing waits forever."""
    experts, ep_size, top_k = 8, 2, 2
    config = MoeLoadBalancerConfig(num_slots=12, layer_updates_per_iter=2)
    slots = [EplbSlots.from_config(config, i, experts, ep_size, 0) for i in (3, 4)]

    def expert_weight(name: str, expert: int) -> torch.Tensor:
        return torch.full((4, 16), 10 + expert, dtype=torch.uint8, device="cuda")

    weights = [
        {"w": torch.stack([expert_weight("w", e) for e in s.slot_experts]).contiguous()}
        for s in slots
    ]
    balancer = MoeLoadBalancer(0, ep_size, 2, shared_memory_base_name=f"mv2_scope_{os.getpid()}")
    try:
        layers = EplbLayers()
        with balancer:
            first, second = (layers.register(s, top_k) for s in slots)
        stream = first.balancer_layer.aux_stream
        assert stream is not None and second.balancer_layer.aux_stream is stream
        for eplb, w in zip((first, second), weights):
            eplb.share_experts(w, expert_weight)
            eplb.bind_slots(w)
        balancer.register_weight_slots_after_to_cuda()
        balancer.finalize_model()

        hot = torch.tensor([[6, 7]] * 64, dtype=torch.int32, device="cuda")
        hot_cpu = hot.cpu()

        def assert_routed_weights(
            layer: EplbLayer, weight: torch.Tensor, routed: torch.Tensor
        ) -> list[int]:
            # Wait for this forward's route before reading the host placement it used.
            slot_ids = routed.cpu().long()
            placement = layer.balancer_layer.get_old_rank_expert_ids()
            slot_experts = torch.tensor(sum(placement, []), dtype=hot.dtype)
            assert torch.all((slot_ids >= 0) & (slot_ids < len(slot_experts)))
            assert torch.equal(slot_experts[slot_ids], hot_cpu)
            for local, expert in enumerate(placement[0]):
                assert torch.equal(weight[local], expert_weight("w", expert)), (local, expert)
            return torch.bincount(slot_experts, minlength=experts).tolist()

        # Abort before the second layer runs. The following forwards must still
        # take both layers, including the one the failed forward never used.
        with pytest.raises(MemoryError, match="interrupted forward"):
            with MoeLoadBalancerIterContext(
                balancer, enable_statistic=serving, enable_updates=serving
            ):
                with with_multi_stream(True), layers.forward_scope():
                    _route(first, hot)
                    raise MemoryError("interrupted forward")

        if serving:
            # The interrupted iteration consumed the two-layer update group. The next
            # group is empty. Check each layer while the recovered forward owns its slots.
            with MoeLoadBalancerIterContext(balancer, enable_statistic=True, enable_updates=True):
                with with_multi_stream(True), layers.forward_scope():
                    hot_counts = [1, 1, 1, 1, 1, 1, 3, 3]
                    for layer, w in zip(layers, weights):
                        counts = assert_routed_weights(layer, w["w"], _route(layer, hot, last=True))
                        if layer is first:
                            assert counts == hot_counts
                        else:
                            assert counts == [2, 2, 2, 2, 1, 1, 1, 1]

        routed = {}
        for updates in (True, False):
            balancer.set_iter_info(enable_statistic=True, enable_update_weights=updates)
            with MoeLoadBalancerIterContext(balancer), with_multi_stream(True):
                with layers.forward_scope():
                    first.prepare()
                    torch.cuda._sleep(1000)  # the router's work, which hides the wait
                    routed[0] = _route(first, hot, last=True)
                    first.release()
                    routed[1] = _route(second, hot, last=True)
        torch.cuda.synchronize()

        for i, (eplb, w) in enumerate(zip((first, second), weights)):
            placement = eplb.balancer_layer.get_old_rank_expert_ids()
            assert {6, 7} & set(placement[0]), (i, placement)
            assert_routed_weights(eplb, w["w"], routed[i])
    finally:
        balancer.shutdown()


@requires_host_accessible
def test_an_alltoall_layer_places_by_every_ranks_histogram() -> None:
    """Rank 0 of two under online EPLB and an alltoall: its own tokens pick only experts 0
    and 1, and the histogram the dispatch brings back from rank 1 picks only 6 and 7, as
    often. The balancer places by their sum, so the spare slots replicate experts of both
    histograms -- a balancer that kept either one alone would replicate only its pair -- and
    every slot holds the host copy of the expert placed there. A later round with no tokens
    of rank 0's own counts nothing in its histogram."""
    experts, ep_size, top_k = 8, 2, 2
    config = MoeLoadBalancerConfig(num_slots=12, layer_updates_per_iter=1)
    slots = EplbSlots.from_config(config, 3, experts, ep_size, 0)

    def expert_weight(name: str, expert: int) -> torch.Tensor:
        return torch.full((4, 16), 10 + expert, dtype=torch.uint8, device="cuda")

    weights = {"w": torch.stack([expert_weight("w", e) for e in slots.slot_experts]).contiguous()}
    balancer = MoeLoadBalancer(0, ep_size, 1, shared_memory_base_name=f"mv2_eplb_a2a_{os.getpid()}")
    try:
        with balancer:
            eplb = EplbLayer.register(slots, top_k, view=TokenView.ALLTOALL)
        eplb.share_experts(weights, expert_weight)
        eplb.bind_slots(weights)
        balancer.register_weight_slots_after_to_cuda()
        balancer.finalize_model()

        own = torch.tensor([[0, 1]] * 64, dtype=torch.int32, device="cuda")
        theirs = torch.zeros(experts, dtype=torch.int32, device="cuda")
        theirs[6] = theirs[7] = 64
        for updates in (True, False):
            balancer.set_iter_info(enable_statistic=True, enable_update_weights=updates)
            with MoeLoadBalancerIterContext(balancer):
                # Hand the layer back even when a step fails, or shutting the balancer down
                # waits for it forever.
                try:
                    routed = _route(eplb, own, last=True, offset_by_ep_rank=True)
                    mine = eplb.local_statistic()
                    assert mine is not None
                    eplb.gathered(torch.stack([mine, theirs]))
                finally:
                    eplb.close()
        torch.cuda.synchronize()

        placement = eplb.balancer_layer.get_old_rank_expert_ids()
        held = sum(placement, [])
        replicated = {e for e in held if held.count(e) > 1}
        assert replicated & {0, 1} and replicated & {6, 7}, placement
        for local, expert in enumerate(placement[0]):
            assert torch.equal(weights["w"][local], expert_weight("w", expert)), (local, expert)
        slot_expert = torch.tensor(held, dtype=torch.int32, device="cuda")
        assert torch.equal(slot_expert[routed.long()], own)

        balancer.set_iter_info(enable_statistic=True, enable_update_weights=False)
        with MoeLoadBalancerIterContext(balancer):
            try:
                no_tokens = torch.empty((0, top_k), dtype=torch.int32, device="cuda")
                _route(eplb, no_tokens, last=True, offset_by_ep_rank=True)
                mine = eplb.local_statistic()
                assert mine is not None and not torch.count_nonzero(mine), mine
                eplb.gathered(torch.stack([mine, theirs]))
            finally:
                eplb.close()
        torch.cuda.synchronize()
    finally:
        balancer.shutdown()
