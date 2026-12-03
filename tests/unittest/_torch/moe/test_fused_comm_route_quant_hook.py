# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FusedCommMoEScheduler's ``try_fused_route_quant`` hook: an accepted fused result replaces routing and the input
quantize only; outside the contract (no rows, routing aux) the backend is not consulted, since its result would poison
the step. Every collaborator is a spy appending to one ordered log."""

from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm._torch.moe.fused_moe.moe_resolution  # noqa: F401  (registers every impl)
from tensorrt_llm._torch.moe.fused_moe import moe_scheduler as ms
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoEFusedRouteQuant
from tensorrt_llm._torch.moe.fused_moe.interface import MoESchedulerKind
from tensorrt_llm.tools.layer_wise_benchmarks.calibrator import Mode

pytestmark = pytest.mark.cpu_only

NUM_SLOTS, TOP_K, HIDDEN, PADDED_ROWS = 16, 4, 8, 9


def _routing_outputs(num_tokens: int):
    ids = torch.arange(num_tokens * TOP_K, dtype=torch.int64).reshape(num_tokens, TOP_K) % NUM_SLOTS
    scales = torch.linspace(0.1, 0.9, num_tokens * TOP_K, dtype=torch.bfloat16)
    return ids, scales.reshape(num_tokens, TOP_K)


def _run(monkeypatch, num_tokens=6, aux=False, fused=None):
    """One chunk through the scheduler; returns the call log and what reached run_moe."""
    log = []

    def spy(name, result=None):
        return lambda *args, **kwargs: log.append(name) or result

    def route(name):
        return lambda logits, *args: log.append(name) or _routing_outputs(logits.shape[0])

    quantized = (torch.full((1, HIDDEN), 7, dtype=torch.uint8), torch.ones(1))
    ran = []
    backend = SimpleNamespace(
        scheduler_kind=MoESchedulerKind.FUSED_COMM,
        fused_route_quant_enabled=True,
        try_fused_route_quant=spy("try_fused_route_quant", fused),
        supports_fused_prepare=lambda: False,
        quantize_input=spy("quantize_input", quantized),
        set_adaptive_launch_tokens=spy("set_adaptive_launch_tokens"),
        run_moe=lambda ctx: ran.append(ctx) or torch.zeros(1),
    )
    moe = SimpleNamespace(
        apply_router_weight_on_input=False,
        mapping=SimpleNamespace(moe_ep_rank=0),
        layer_idx=3,
        num_slots=NUM_SLOTS,
        use_dp=True,
        routing_method=SimpleNamespace(
            experts_per_token=TOP_K, apply=route("apply"), apply_with_aux=route("apply_with_aux")
        ),
        backend=backend,
        layer_load_balancer=None,
        _using_load_balancer=lambda: False,
        _using_dynamic_load_balancer=lambda: False,
        _load_balancer_uses_replica_plan=lambda: False,
        _warmup_placement_route_counters=lambda row_offset: None,
        _maybe_get_perfect_router_expert_ids=lambda ids: ids,
    )
    for name in (
        "count_warmup",
        "start_wait_gpu_stage",
        "done_wait_gpu_stage",
        "update_statistic",
        "route",
        "start_set_cpu_stage",
        "done_set_cpu_stage",
    ):
        setattr(moe, f"_load_balancer_{name}", spy(f"lb_{name}"))
    stats = []
    monkeypatch.setattr(ms, "get_active_route_capture", lambda: None)
    monkeypatch.setattr(
        ms,
        "ExpertStatistic",
        SimpleNamespace(
            set_layer=lambda i: None, maybe_add_info=lambda n, slots: stats.append(slots)
        ),
    )
    calibrator = SimpleNamespace(
        mode=Mode.NONE, maybe_collect_or_replay_slots=lambda n, slots: slots
    )
    monkeypatch.setattr(ms, "get_calibrator", lambda: calibrator)
    x = torch.randn(PADDED_ROWS, HIDDEN, dtype=torch.bfloat16)
    ms.FusedCommMoEScheduler(moe)._forward_chunk(
        x,
        torch.randn(PADDED_ROWS, NUM_SLOTS, dtype=torch.float32),
        output_dtype=torch.bfloat16,
        all_rank_num_tokens=[num_tokens, PADDED_ROWS],
        do_finalize=True,
        input_ids=torch.arange(PADDED_ROWS),
        row_offset=5,
        routing_aux=torch.randn(PADDED_ROWS, 2) if aux else None,
    )
    (ctx,) = ran
    return [n for n in log if not n.startswith("lb_")], ctx, quantized, stats


@pytest.mark.parametrize(
    "num_tokens, aux, consulted",
    [(6, False, True), (0, False, False), (6, True, False)],
    ids=["declines", "zero_rows", "aux"],
)
def test_outside_the_contract_the_two_call_path_runs(monkeypatch, num_tokens, aux, consulted):
    # A backend outside the contract would offer a result; it must not be asked.
    fused = (
        None
        if consulted
        else MoEFusedRouteQuant(*_routing_outputs(1), torch.empty(0), torch.empty(0))
    )
    log, ctx, quantized, _ = _run(monkeypatch, num_tokens, aux, fused)
    expected = ["set_adaptive_launch_tokens"] + ["try_fused_route_quant"] * consulted
    expected += ["apply_with_aux" if aux else "apply"] * (num_tokens > 0) + ["quantize_input"]
    assert log == expected
    ref_ids, ref_scales = _routing_outputs(num_tokens)
    assert torch.equal(ctx.token_selected_experts, ref_ids.to(torch.int32))
    assert torch.equal(ctx.token_final_scales, ref_scales.to(torch.float32))
    assert ctx.x is quantized[0] and ctx.x_sf is quantized[1]


def test_accepted_fused_result_replaces_routing_and_quantize_only(monkeypatch):
    ids, scales = _routing_outputs(6)
    fused_x = torch.full((6, HIDDEN // 2), 3, dtype=torch.uint8)
    fused_sf = torch.full((6,), 2, dtype=torch.uint8)
    log, ctx, _, stats = _run(monkeypatch, fused=MoEFusedRouteQuant(ids, scales, fused_x, fused_sf))
    assert log == ["set_adaptive_launch_tokens", "try_fused_route_quant"]
    assert torch.equal(stats[0], ids.to(torch.int32))
    assert ctx.token_selected_experts.dtype == torch.int32
    assert torch.equal(ctx.token_selected_experts, ids.to(torch.int32))
    assert torch.equal(ctx.token_final_scales, scales.to(torch.float32))
    assert ctx.x is fused_x and ctx.x_sf is fused_sf
