# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing refuses the NVFP4 combine wire where the SM107 dep16 MegaMoE cannot take it, on CPU."""

import importlib
from types import SimpleNamespace as NS

import pytest

pytestmark = pytest.mark.cpu_only

_FAMILY = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41"
limits = importlib.import_module(f"{_FAMILY}.limits")

CFG = NS(
    n_routed_experts=384, hidden_size=5120, moe_intermediate_size=2304, num_experts_per_tok=6,
    swiglu_limit=10.0, n_shared_experts=1, routed_scaling_factor=1.5,
)  # fmt: skip


def _model_config(ep=16, slots=384, max_num_tokens=2048):
    balancer = NS(
        mode="standard", num_slots=slots, layer_updates_per_iter=0, warmup_placement=None,
        initial_global_assignments=None,
    )  # fmt: skip
    mapping = NS(
        enable_attention_dp=True, moe_tp_size=1, moe_ep_size=ep, world_size=ep, moe_ep_rank=0
    )
    return NS(
        moe_backend="MEGAMOE_CUTEDSL", mapping=mapping, moe_load_balancer=balancer, megamoe_fuse_shared_expert=False,
        moe_max_num_tokens=max_num_tokens, max_num_tokens=max_num_tokens, use_low_precision_moe_combine=True,
        pretrained_config=CFG,
    )  # fmt: skip


def test_routing_refuses_what_the_target_refuses():
    ok = _model_config()
    assert not [r for r in limits._megamoe_refused(ok, None, sm_version=107) if "combine" in r]
    for kw in (dict(ep=8), dict(slots=416), dict(max_num_tokens=768)):
        refused = limits._megamoe_refused(_model_config(**kw), None, sm_version=107)
        assert any("NVFP4 combine wire" in r for r in refused), (kw, refused)
    # a wrong shape (another model on the same target) is refused too
    assert limits.megamoe_nvfp4_wire_unmet(
        ep=16, hidden=4096, inter=2304, top_k=6, experts=384, num_slots=384, max_tokens=2048
    )
    assert not limits.megamoe_nvfp4_wire_unmet(
        ep=16, hidden=5120, inter=2304, top_k=6, experts=384, num_slots=400, max_tokens=0
    )
