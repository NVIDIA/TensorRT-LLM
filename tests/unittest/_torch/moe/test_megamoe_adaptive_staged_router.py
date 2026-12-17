# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the adaptive route in the MegaMoE dispatch router for layers whose routing runs
apart from a fused route+quant (``routes_adaptive_in_router_staged``): sigmoid routings such as
Kimi K3.1's ``DeepSeekV3MoeRoutingMethod`` and DeepSeek-V4's hashed layers keep their expert ids
in the launch bucket, and the bucket's router maps and counts them, in place of the balancer's
route op."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe import moe_scheduler as ms
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import balancer as balancer_module
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import AdaptiveMoeLayerLoadBalancer
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as mm

pytestmark = pytest.mark.cpu_only

IMPL = mm.TrtllmCutedslMegaMoeNvfp4Impl


def _backend(**overrides):
    backend = SimpleNamespace(
        _slot_of_expert=None,
        _active_launch_max_tokens=8,
        tactic_autotune=False,
        _select_launch_max_tokens=lambda hint: 256,
        _adaptive_router_buckets={256},
        _route_quant_fuses=lambda: False,  # a routing the fused route+quant does not implement
        _adaptive_route_launch=None,
    )
    vars(backend).update(overrides)
    for name in (
        "_router_launch_max_tokens",
        "routes_adaptive_in_router",
        "routes_adaptive_in_router_staged",
        "set_adaptive_route_launch",
    ):
        setattr(backend, name, getattr(IMPL, name).__get__(backend))
    return backend


def test_a_bucket_with_the_adaptive_route_takes_the_ids_of_any_routing(monkeypatch):
    logged = []
    monkeypatch.setattr(mm, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(mm.logger, "info_once", lambda *msg, key: logged.append(key))
    backend = _backend()
    # The fused route+quant does not take this routing; the router takes its staged ids all the
    # same.
    assert not backend.routes_adaptive_in_router(8)
    assert backend.routes_adaptive_in_router_staged(8)
    assert logged == [("megamoe_staged_router", 256)]
    # No row, no bucket hint, tactic autotuning, a static placement: the route op, as before.
    assert not backend.routes_adaptive_in_router_staged(0)
    backend._active_launch_max_tokens = None
    assert not backend.routes_adaptive_in_router_staged(8)
    backend._active_launch_max_tokens = 8
    backend.tactic_autotune = True
    assert not backend.routes_adaptive_in_router_staged(8)
    backend.tactic_autotune = False
    backend._slot_of_expert = torch.arange(4)
    assert not backend.routes_adaptive_in_router_staged(8)
    backend._slot_of_expert = None
    # A bucket whose kernel has no adaptive route falls back to the route op, with a log line.
    backend._adaptive_router_buckets = set()
    assert not backend.routes_adaptive_in_router_staged(8)
    assert logged[-1] == ("megamoe_staged_router_fallback", 256)


def test_the_staged_launch_gets_the_arguments_of_a_fused_one():
    backend = _backend()
    backend.set_adaptive_route_launch(("table", "rows", "fw", "on", True), 8)
    assert backend._adaptive_route_launch == ("table", "rows", "fw", "on", 8, True)


def _separately_routed(balancer, router_takes, ids, weights, trace):
    """A ``FusedCommMoEScheduler`` over an adaptive layer whose routing runs apart from a fused
    route+quant, with ``balancer`` and a backend whose bucket router takes the staged ids when
    ``router_takes``; ``trace`` records what the forward calls."""
    backend = SimpleNamespace(
        fused_route_quant_enabled=True,
        replica_plan_fuses_route_quant=True,
        takes_router_logit_partials=lambda: False,
        routes_adaptive_in_router=lambda num_tokens: False,
        routes_adaptive_in_router_staged=lambda num_tokens: router_takes,
        set_adaptive_route_launch=lambda r, n: trace.append(("launch_route", r, n)),
        set_adaptive_launch_tokens=lambda tokens, output_dtype: trace.append(("bucket", tokens)),
        supports_fused_prepare=lambda: True,
        takes_before_launch=True,
        run_moe=lambda ctx: (
            trace.append(("run_moe", ctx.token_selected_experts, ctx.route)) or "out"
        ),
    )
    moe = SimpleNamespace(
        apply_router_weight_on_input=False,
        mapping=SimpleNamespace(moe_ep_rank=0),
        layer_idx=3,
        num_experts=4,
        num_slots=6,
        use_dp=True,
        layer_load_balancer=balancer,
        backend=backend,
        routing_method=SimpleNamespace(apply=lambda logits, input_ids: (ids, weights)),
        _maybe_get_perfect_router_expert_ids=lambda routes: routes,
        _load_balancer_start_wait_gpu_stage=lambda first: None,
        _load_balancer_done_wait_gpu_stage=lambda first: trace.append("done_wait_gpu"),
        _load_balancer_update_statistic=lambda routes, *a, **k: trace.append("update_statistic"),
        _load_balancer_wait_for_statistic_allreduce=lambda: None,
        _load_balancer_uses_replica_plan=lambda: False,
        _load_balancer_route=lambda routes, use_dp, token_final_scales=None: (
            trace.append("route") or routes
        ),
        _load_balancer_start_set_cpu_stage=lambda last: None,
        _load_balancer_done_set_cpu_stage=lambda last: None,
        _using_dynamic_load_balancer=lambda: False,
        _warmup_placement_route_counters=lambda row_offset: None,
        _load_balancer_count_warmup=lambda *args: None,
    )
    return ms.FusedCommMoEScheduler(moe)


def _forward(scheduler, rows: int = 2):
    return scheduler._forward_chunk(
        torch.zeros((rows, 8), dtype=torch.bfloat16),
        torch.zeros((rows, 4)),
        output_dtype=torch.bfloat16,
        all_rank_num_tokens=[rows, rows],
        do_finalize=True,
    )


@pytest.mark.parametrize("router_takes", [True, False])
def test_a_separately_routed_adaptive_layer_skips_the_route_op_where_the_router_maps(
    monkeypatch, router_takes
):
    monkeypatch.setattr(ms, "_routes_recorded", lambda: False)
    monkeypatch.setattr(ms, "get_active_route_capture", lambda: None)
    trace = []
    ids = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32)
    weights = torch.full((2, 2), 0.5)
    route = ("table", "rows", "fw", "on", True)
    balancer = SimpleNamespace(
        stages_routes=True,
        router_route=lambda first: trace.append(("router_route", first)) or route,
    )
    out = _forward(_separately_routed(balancer, router_takes, ids, weights, trace))
    assert out == "out"
    if router_takes:
        # The expert ids reach run_moe as they are; the launch's router maps and counts them.
        assert trace == [
            ("bucket", 2),
            ("router_route", True),
            "done_wait_gpu",
            ("launch_route", route, 2),
            ("run_moe", ids, None),
        ]
    else:
        # The balancer's route op maps them, deferred into run_moe's staging, as on the head.
        assert trace[:3] == [("bucket", 2), "done_wait_gpu", "update_statistic"]
        assert trace[3][0] == "run_moe" and trace[3][1] is ids and trace[3][2] is not None
        assert "launch_route" not in [t[0] for t in trace if isinstance(t, tuple)]


def test_a_separately_routed_mixed_batch_counts_its_generation_rows_through_the_scheduler(
    monkeypatch,
):
    """A batch with context requests on a generation server, through the scheduler and the real
    adaptive layer: the bucket's router maps every row without counting them (the launch's route
    points at the layer's off flag), and the scheduler's callback counts the generation rows (the
    second of two) once, as the forward's first call."""
    monkeypatch.setattr(ms, "_routes_recorded", lambda: False)
    monkeypatch.setattr(ms, "get_active_route_capture", lambda: None)
    trace = []
    ids = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32)
    layer = make_layer((1, 2))
    out = _forward(_separately_routed(layer, True, ids, torch.full((2, 2), 0.5), trace))
    assert out == "out" and "update_statistic" not in trace and "route" not in trace
    ((_, route, rows),) = [t for t in trace if isinstance(t, tuple) and t[0] == "launch_route"]
    assert rows == 2 and route[3] is layer._off  # mapped, not counted, by the router
    ((counted, first),) = layer.statistics.recorded
    assert first is True and torch.equal(counted, ids[1:2])


def test_replayed_slots_reach_the_launch_with_the_gate_weights(monkeypatch):
    """A recorder that may replace the slots (the layer-wise calibrator replaying, expert
    statistics) gets them outside the launch bucket: the route op is given no gate weights to stage
    beside them, and run_moe gets the replayed slots with the original gate weights, which it
    stages together."""
    monkeypatch.setattr(ms, "_routes_recorded", lambda: True)
    monkeypatch.setattr(ms, "get_active_route_capture", lambda: None)
    ids = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32)
    weights = torch.full((2, 2), 0.5)  # contiguous float32: a route op could stage them
    live = torch.tensor([[5, 1], [2, 4]], dtype=torch.int32)
    replay = torch.tensor([[0, 4], [5, 3]], dtype=torch.int32)  # not the live slots
    staged_weights, recorded, launches = [], [], []
    monkeypatch.setattr(
        ms, "_record_routes", lambda moe, routes, num_slots: recorded.append(routes) or replay
    )
    backend = SimpleNamespace(
        fused_route_quant_enabled=True,
        replica_plan_fuses_route_quant=True,
        takes_router_logit_partials=lambda: False,
        routes_adaptive_in_router=lambda num_tokens: True,
        routes_adaptive_in_router_staged=lambda num_tokens: True,
        set_adaptive_launch_tokens=lambda tokens, output_dtype: None,
        supports_fused_prepare=lambda: True,
        takes_before_launch=True,
        run_moe=lambda ctx: launches.append(ctx) or "out",
    )
    moe = SimpleNamespace(
        apply_router_weight_on_input=False,
        mapping=SimpleNamespace(moe_ep_rank=0),
        layer_idx=3,
        num_experts=4,
        num_slots=6,
        use_dp=True,
        layer_load_balancer=SimpleNamespace(stages_routes=True, router_route=lambda first: None),
        backend=backend,
        routing_method=SimpleNamespace(apply=lambda logits, input_ids: (ids, weights)),
        _maybe_get_perfect_router_expert_ids=lambda routes: routes,
        _load_balancer_start_wait_gpu_stage=lambda first: None,
        _load_balancer_done_wait_gpu_stage=lambda first: None,
        _load_balancer_update_statistic=lambda routes, *a, **k: None,
        _load_balancer_wait_for_statistic_allreduce=lambda: None,
        _load_balancer_uses_replica_plan=lambda: False,
        _load_balancer_route=lambda routes, use_dp, token_final_scales=None: (
            staged_weights.append(token_final_scales) or live
        ),
        _load_balancer_start_set_cpu_stage=lambda last: None,
        _load_balancer_done_set_cpu_stage=lambda last: None,
        _using_dynamic_load_balancer=lambda: False,
        _warmup_placement_route_counters=lambda row_offset: None,
        _load_balancer_count_warmup=lambda *args: None,
    )
    out = ms.FusedCommMoEScheduler(moe)._forward_chunk(
        torch.zeros((2, 8), dtype=torch.bfloat16),
        torch.zeros((2, 4)),
        output_dtype=torch.bfloat16,
        all_rank_num_tokens=[2, 2],
        do_finalize=True,
    )
    assert out == "out" and staged_weights == [None]
    assert len(recorded) == 1 and recorded[0] is live
    (ctx,) = launches
    assert ctx.token_selected_experts is replay and ctx.token_final_scales is weights
    assert ctx.route is None  # routed here, not deferred into the launch's staging


def _priming_backend(trace, route, fail_at=None):
    """A backend whose priming launches record the route that is handed to the next launch."""
    backend = SimpleNamespace(
        _maxt_buckets=[8, 16, 32],
        _parent_graph_bucket=16,
        ep_size=1,
        ep_rank=0,
        tactic_autotune=False,
        _slot_of_expert=None,
        _adaptive_router_buckets=set(),
        layer_load_balancer=None,
        _adaptive_route_launch=route,
        _acquire_buffers=lambda **kwargs: SimpleNamespace(
            topk_idx_local=torch.zeros((0, 2), dtype=torch.int32),
            topk_weights=torch.zeros((0, 2)),
            activation=None,
            activation_sf=None,
            combine_output=None,
            shared_workspace=None,
            peer_offsets=None,
        ),
        _stage_inputs=lambda **kwargs: None,
    )

    def launch(**kwargs):
        # As the launch does: it takes the route handed to it, if any.
        trace.append((kwargs["launch_max_T"], backend._adaptive_route_launch))
        backend._adaptive_route_launch = None
        if kwargs["launch_max_T"] == fail_at:
            raise RuntimeError("a priming launch failed")

    backend._launch_megamoe_kernel = launch
    backend._prime_ladder_buckets = IMPL._prime_ladder_buckets.__get__(backend)
    return backend


def _prime(backend, primed):
    backend._prime_ladder_buckets(
        live_T=8,
        top_k=2,
        hidden=4,
        device="cpu",
        output_dtype=torch.bfloat16,
        weight_view=None,
        primed=primed,
    )


def test_priming_the_other_buckets_leaves_the_route_handed_to_the_live_launch():
    route = ("table", "rows", "fw", "on", 8, True)
    trace, primed = [], []
    backend = _priming_backend(trace, route)
    _prime(backend, primed)
    # No priming launch carries the route, so none consumes it; the live launch still finds it.
    assert primed == [16, 32] and trace == [(16, None), (32, None)]
    assert backend._adaptive_route_launch is route
    # Without a route handed over, priming leaves none.
    trace.clear()
    backend._adaptive_route_launch = None
    _prime(backend, [])
    assert trace == [(16, None), (32, None)] and backend._adaptive_route_launch is None


def test_a_failing_priming_launch_drops_the_route():
    """The failure leaves the forward before its live launch, so no later launch takes its route."""
    route = ("table", "rows", "fw", "on", 8, True)
    backend = _priming_backend([], route, fail_at=32)
    with pytest.raises(RuntimeError, match="priming launch failed"):
        _prime(backend, [])
    assert backend._adaptive_route_launch is None


# ------ Router route of mixed batches (was test_adaptive_eplb_mixed_route.py) ---------------------


E, R, LOCAL = 8, 2, 6


# --- The router route of a batch with context requests ---


class FakeStatistics(SimpleNamespace):
    def record(self, ids, first=True, live_row_word=None):
        self.recorded.append((ids.clone(), first))


def make_layer(counted_rows, recording=True):
    manager = SimpleNamespace(ep_size=R, ep_rank=0, counted_rows=counted_rows, recording=recording)
    layer = AdaptiveMoeLayerLoadBalancer(
        manager, layer_idx=0, expert_count=E, slot_count_per_rank=LOCAL
    )
    layer.statistics = FakeStatistics(
        rows=torch.zeros(E),
        forwards=torch.zeros(1, dtype=torch.int64),
        enabled=torch.ones(1, dtype=torch.int32),
        recorded=[],
    )
    layer._off = torch.zeros(1, dtype=torch.int32)
    layer._table_row = torch.zeros(2 * (E + R * LOCAL), dtype=torch.int32)
    return layer


def test_a_decode_batch_routes_and_counts_in_the_router():
    layer = make_layer(None)
    route = layer.router_route(True, records_rows=True)
    assert route[3] is layer.statistics.enabled and route[4] is True
    layer.record_routed_rows(torch.arange(12, dtype=torch.int32).view(6, 2))
    assert layer.statistics.recorded == []  # the router counted


def test_a_mixed_batch_maps_in_the_router_and_counts_its_generation_rows_apart():
    ids = torch.arange(20, dtype=torch.int32).view(10, 2) % E
    stock = make_layer((6, 10))
    assert stock.router_route(True) is None  # a caller that does not record keeps the stock path
    layer = make_layer((6, 10))
    route = layer.router_route(True, records_rows=True)
    assert route is not None and route[3] is layer._off  # mapped, not counted, by the router
    layer.record_routed_rows(ids)
    ((counted, first),) = layer.statistics.recorded
    assert first is True and torch.equal(counted, ids[6:10])
    # A second chunk of the same forward: its rows follow the first chunk's 10.
    layer.manager.counted_rows = (6, 14)
    layer.router_route(False, records_rows=True)
    layer.record_routed_rows(ids[:6])
    counted, first = layer.statistics.recorded[1]
    assert first is False and torch.equal(counted, ids[:4])
    # Not recording: nothing is counted; a later call of another path drops the pending record.
    idle = make_layer((0, 4), recording=False)
    idle.router_route(True, records_rows=True)
    idle.record_routed_rows(ids)
    assert idle.statistics.recorded == []
    stale = make_layer((0, 4))
    stale.router_route(True, records_rows=True)
    stale.update_local_statistic(ids, True, True)
    stale.record_routed_rows(ids)
    assert len(stale.statistics.recorded) == 0 and stale._pending is not None


def test_a_router_record_that_is_dropped_is_counted_and_warned_about_once(monkeypatch):
    warnings = []
    monkeypatch.setattr(balancer_module.logger, "warning", warnings.append)
    ids = torch.arange(20, dtype=torch.int32).view(10, 2) % E
    layer = make_layer((6, 10))
    assert layer.dropped_routed_rows == 0
    # A record that record_routed_rows consumed is not a drop, nor is a decode batch's (no record).
    layer.router_route(True, records_rows=True)
    layer.record_routed_rows(ids)
    make_layer(None).router_route(True, records_rows=True)
    assert layer.dropped_routed_rows == 0 and warnings == []
    # A caller that skips record_routed_rows: the next router_route replaces the record.
    layer.router_route(True, records_rows=True)
    layer.router_route(True, records_rows=True)
    assert layer.dropped_routed_rows == 1 and len(warnings) == 1
    assert "layer 0" in warnings[0] and "record_routed_rows" in warnings[0]
    # Another path's call (update_local_statistic) drops it too: counted, not logged again.
    layer.update_local_statistic(ids, True, True)
    assert layer.dropped_routed_rows == 2 and len(warnings) == 1
    # Nothing pending, nothing dropped.
    layer.update_local_statistic(ids, True, True)
    assert layer.dropped_routed_rows == 2
