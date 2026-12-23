# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep2 routed experts (the CuTe-DSL grouped GEMMs) take fp32 routing weights, as stock's CuTe-DSL grouped GEMMs do
(`routing_scales_dtype=torch.float32`; `try_fused_route` routes in fp32). Weights rounded to bf16 moved every row's
layer-0 FFN output by ~2e-3 (relative) against stock, which later layers amplified (ctx17). Host-only: the real
`_route_quant` around stub ops."""

import importlib
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

modeling = importlib.import_module(
    "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__dep2.modeling"
)


def _moe():
    moe = object.__new__(modeling._Moe)
    nn.Module.__init__(moe)
    moe.cfg, moe.topk = NS(routed_scaling_factor=1.5), 6
    moe.placement = None
    moe.weights_dtype = torch.float32
    moe.gate_weight, moe.gate_bias, moe.g1 = torch.zeros(384, 8), torch.zeros(384), torch.ones(1)
    return moe


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(
        modeling, "cublas_mm", lambda x, w, b, dt: torch.zeros(x.shape[0], w.shape[1], dtype=dt)
    )
    monkeypatch.setattr(
        modeling, "dsv4_route", lambda *a: seen.append(("route", a[-1])) or ("ids", "w")
    )
    monkeypatch.setattr(
        modeling, "dsv4_route_nvfp4_quant", lambda *a: seen.append(("route_quant", a[-1])) or "rq"
    )
    return seen


def test_routing_weights_are_fp32(calls):
    moe, x = _moe(), torch.zeros(3, 8, dtype=torch.bfloat16)
    moe._route_quant(x)
    moe._route_quant(x, pre=("fp4", "sf"))
    assert calls == [("route_quant", torch.float32), ("route", torch.float32)]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the constructor creates the overlap's CUDA events"
)
def test_the_constructor_selects_fp32_routing_weights():
    """The value `_route_quant` forwards is the one `_Moe.__init__` sets (the stub above only proves the forwarding)."""
    cfg = NS(num_experts_per_tok=6, n_routed_experts=8, moe_intermediate_size=256, hidden_size=512,
             routed_scaling_factor=1.5)  # fmt: skip
    mapping = NS(
        enable_attention_dp=True,
        world_size=2,
        moe_tp_size=1,
        moe_tp_rank=0,
        moe_ep_size=2,
        moe_ep_rank=0,
    )
    assert modeling._Moe(cfg, mapping).weights_dtype == torch.float32


@pytest.mark.cpu_only
def test_placement_exposes_all_expert_operands_and_updates_captured_slots():
    from tensorrt_llm._torch.moe.fused_moe.moe_warmup_placement import WarmupPlacementController
    from tensorrt_llm.llmapi.llm_args import MoeWarmupPlacementConfig

    controller = WarmupPlacementController(
        MoeWarmupPlacementConfig(start_step=0, interval_steps=10), ep_rank=0, ep_size=2
    )
    moe = _moe()
    moe.cfg.n_routed_experts = 8
    moe.local = 4
    for name in ("fc1_w", "fc1_s", "fc2_w", "fc2_s", "o1_gate", "fc2_alpha"):
        moe.register_buffer(name, torch.arange(4))
    moe.register_buffer("expert_to_slot", None, persistent=False)
    moe.register_placement(controller)
    moe._placement_changed(list(range(8)))
    captured = moe.expert_to_slot
    owner = controller.layers[0].moe()
    assert dict(owner.named_buffers()) == {
        "w3_w1_weight": moe.fc1_w,
        "w3_w1_weight_scale": moe.fc1_s,
        "w2_weight": moe.fc2_w,
        "w2_weight_scale": moe.fc2_s,
        "fc31_alpha": moe.o1_gate,
        "fc2_alpha": moe.fc2_alpha,
        "expert_to_slot": captured,
    }
    assignment = [4, 3, 0, 2, 6, 1, 7, 5]
    owner.on_expert_placement_changed(assignment)
    assert torch.equal(torch.tensor(assignment)[captured], torch.arange(8))
    with pytest.raises(ValueError, match="one copy"):
        owner.on_expert_placement_changed([0] * 8)
    assert torch.equal(torch.tensor(assignment)[captured], torch.arange(8))
