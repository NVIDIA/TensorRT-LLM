# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host tests of the opt-in early routing tables (``early_route_tables``).

The hooks of one layer on stand-ins (no GPU, no TRT-LLM op): the MoE preparation arms the next
routing call on the served row counts only; the armed routing call launches the BF16 cast and the
table op at the tactic the layer's previous call of as many rows ran; the op backend runs the
prerouted call only for the call those tables were built for (same ids tensor, same arguments and
tactic) and otherwise the stock call, with the BF16 weights the scheduler used to cast; the
backend asks the scheduler for no cast; ``install`` refuses a build without the ops.
The prerouted op against the stock op is ``tests/unittest/_torch/modeling_v2/moe/
test_modeling_v2_fp4_block_scale_moe_route.py`` (GPU).
"""

import types

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__tep.kernels.early_route_tables import (  # noqa: E501
    route,
)
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoEInputRequirement


class _OpBackend:
    """The op backend's call signature (``TRTLLMOpBackend.run_fp4_block_scale_moe``)."""

    def __init__(self):
        self.calls = []

    def run_fp4_block_scale_moe(
        self,
        router_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm1_bias,
        gemm1_alpha,
        gemm1_beta,
        gemm1_clamp_limit,
        gemm2_weights,
        gemm2_weights_scale,
        gemm2_bias,
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        do_finalize=True,
        topk_weights=None,
        topk_ids=None,
        valid_hidden_size=None,
        valid_intermediate_size=None,
        enable_pdl=None,
        gated_act_type=0,
        output=None,
        tune_max_num_tokens=8192,
        use_dp=False,
    ):
        self.calls.append(dict(topk_weights=topk_weights, topk_ids=topk_ids))
        return ["stock"]


class _Routing:
    def __init__(self, rows):
        self.selected = torch.randint(0, 256, (rows, 8), dtype=torch.int32)
        self.weights = torch.rand(rows, 8, dtype=torch.float32)

    def apply(self, router_logits, input_ids=None):
        return self.selected, self.weights


def _layer(rows, monkeypatch, min_rows=33, max_rows=1024):
    """One hooked layer on stand-ins: (layer state, moe, op backend, routing, route calls)."""
    layer = route._Layer(5, min_rows, max_rows)
    op_backend = _OpBackend()
    routing = _Routing(rows)
    experts = types.SimpleNamespace(routing_method=routing, comm=None)

    def prepare_moe_inputs(self, hidden_states):
        # The built-in order: the routing on the current stream, then the pool branch.
        self.experts.routing_method.apply(None)
        return None, "pooled"

    moe = types.SimpleNamespace(experts=experts)
    moe.prepare_moe_inputs = types.MethodType(prepare_moe_inputs, moe)
    route_calls = []

    def fake_route(*args):
        route_calls.append(args)
        return [torch.zeros(1, dtype=torch.int32) for _ in range(7)]

    monkeypatch.setattr(route, "_route", fake_route)
    monkeypatch.setattr(route, "_overlaps", lambda moe, hidden_states: True)
    monkeypatch.setattr(route, "_stock_tactic", lambda a: (64, 26))
    monkeypatch.setattr(route, "_prerouted_call", lambda a, early: ["prerouted", early])
    route._wrap_prepare(moe, layer)
    route._wrap_apply(routing, layer)
    route._wrap_op_backend(op_backend, layer)
    return layer, moe, op_backend, routing, route_calls


def _call(op_backend, rows, ids, weights, **overrides):
    kwargs = dict(
        router_logits=None,
        routing_bias=None,
        hidden_states=torch.zeros(rows, 2048, dtype=torch.uint8),
        hidden_states_scale=torch.zeros(rows, 256, dtype=torch.uint8),
        gemm1_weights=None,
        gemm1_weights_scale=torch.zeros(64, 8192, 256, dtype=torch.uint8),
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=None,
        gemm2_weights_scale=None,
        gemm2_bias=None,
        output1_scale_scalar=None,
        output1_scale_gate_scalar=None,
        output2_scale_scalar=None,
        num_experts=256,
        top_k=8,
        n_group=None,
        topk_group=None,
        intermediate_size=4096,
        local_expert_offset=64,
        local_num_experts=64,
        routed_scaling_factor=None,
        routing_method_type=2,
        do_finalize=False,
        topk_weights=weights,
        topk_ids=ids,
    )
    kwargs.update(overrides)
    return op_backend.run_fp4_block_scale_moe(**kwargs)


def _step(moe, op_backend, routing, rows, **overrides):
    """One MoE layer of a step: the preparation, then the scheduler's expert call (memo hit)."""
    moe.prepare_moe_inputs(torch.zeros(rows, 8))
    selected, weights = routing.apply(None)
    return _call(op_backend, rows, selected, weights, **overrides)


def test_the_first_call_of_a_row_count_runs_the_stock_call_and_teaches_the_tactic(monkeypatch):
    layer, moe, op_backend, routing, route_calls = _layer(768, monkeypatch)
    out = _step(moe, op_backend, routing, 768)
    assert out == ["stock"] and route_calls == []
    # The scheduler's cast, now done by the wrapper: BF16 values of the same FP32 weights.
    sent = op_backend.calls[-1]["topk_weights"]
    assert sent.dtype == torch.bfloat16
    assert torch.equal(sent, routing.weights.to(torch.bfloat16))
    assert layer.calls[768].tile == 64 and layer.calls[768].config == 26
    assert route.census[768][1] >= 1


def test_a_learned_row_count_runs_on_early_tables(monkeypatch):
    layer, moe, op_backend, routing, route_calls = _layer(768, monkeypatch)
    _step(moe, op_backend, routing, 768)
    stock_calls = len(op_backend.calls)
    out = _step(moe, op_backend, routing, 768)
    assert out[0] == "prerouted"
    early = out[1]
    assert early.selected is routing.selected and early.weights is routing.weights
    assert torch.equal(early.weights_bf16, routing.weights.to(torch.bfloat16))
    assert len(op_backend.calls) == stock_calls, "the stock call ran too"
    # The table op ran once, at the learned call's routing arguments and tile.
    (args,) = route_calls
    assert args[0] is routing.selected
    assert args[2:] == (256, 8, None, None, 64, 64, None, 64, 2)
    assert layer.early is None and not layer.armed


def test_other_ids_or_another_call_run_the_stock_call(monkeypatch):
    layer, moe, op_backend, routing, route_calls = _layer(768, monkeypatch)
    _step(moe, op_backend, routing, 768)
    # The tables were built for the memo's ids; a call on another ids tensor runs the stock call.
    moe.prepare_moe_inputs(torch.zeros(768, 8))
    other = routing.selected.clone()
    assert _call(op_backend, 768, other, routing.weights) == ["stock"]
    assert layer.early is None
    # A finalizing call is not served; BF16 weights pass through uncast.
    bf16 = routing.weights.to(torch.bfloat16)
    assert _call(op_backend, 768, routing.selected, bf16, do_finalize=True) == ["stock"]
    assert op_backend.calls[-1]["topk_weights"] is bf16


def test_only_the_served_row_counts_are_armed(monkeypatch):
    for rows in (32, 1032):
        layer, moe, op_backend, routing, route_calls = _layer(rows, monkeypatch)
        _step(moe, op_backend, routing, rows)
        _step(moe, op_backend, routing, rows)
        assert route_calls == [] and rows not in layer.calls
    layer, moe, op_backend, routing, route_calls = _layer(520, monkeypatch, 520, 768)
    _step(moe, op_backend, routing, 520)
    assert _step(moe, op_backend, routing, 520)[0] == "prerouted"


def test_the_backend_asks_the_scheduler_for_no_cast():
    backend = types.SimpleNamespace(
        input_requirement=MoEInputRequirement(routing_scales_dtype=torch.bfloat16)
    )
    route._no_scheduler_cast(backend)
    assert backend.input_requirement.routing_scales_dtype is None
    with pytest.raises(ValueError, match="routing weights"):
        route._no_scheduler_cast(
            types.SimpleNamespace(
                input_requirement=MoEInputRequirement(routing_scales_dtype=torch.float32)
            )
        )


def test_install_refuses_a_build_without_the_ops(monkeypatch):
    monkeypatch.setattr(route, "op_registered", lambda: False)
    with pytest.raises(ValueError, match="registers no"):
        route.install(types.SimpleNamespace(layers=[]))
    monkeypatch.setattr(route, "op_registered", lambda: True)
    with pytest.raises(ValueError, match="no layer"):
        route.install(types.SimpleNamespace(layers=[]), layers=[])
