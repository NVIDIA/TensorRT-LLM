# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the dep target's MegaMoE takes the NVFP4 combine wire, on CPU with synthetic engine configs."""

import importlib
from types import SimpleNamespace as NS

import pytest

pytestmark = pytest.mark.cpu_only

_FAMILY = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41"
mega = importlib.import_module(f"{_FAMILY}.flash_nvfp4__sm_103__dep.megamoe")
limits = importlib.import_module(f"{_FAMILY}.limits")
ws_op = importlib.import_module(f"{_FAMILY}.ops.moe.megamoe_workspace")

CFG = NS(
    n_routed_experts=384, hidden_size=5120, moe_intermediate_size=2304, num_experts_per_tok=6,
    swiglu_limit=10.0, n_shared_experts=1, routed_scaling_factor=1.5,
)  # fmt: skip


def _model_config(ep=16, slots=384, max_num_tokens=2048, wire=True):
    balancer = NS(
        mode="standard", num_slots=slots, layer_updates_per_iter=0, warmup_placement=None,
        initial_global_assignments=None,
    )  # fmt: skip
    mapping = NS(
        enable_attention_dp=True, moe_tp_size=1, moe_ep_size=ep, world_size=ep, moe_ep_rank=0
    )
    return NS(
        moe_backend="MEGAMOE_CUTEDSL", mapping=mapping, moe_load_balancer=balancer, megamoe_fuse_shared_expert=False,
        moe_max_num_tokens=max_num_tokens, max_num_tokens=max_num_tokens, use_low_precision_moe_combine=wire,
        pretrained_config=CFG,
    )  # fmt: skip


@pytest.mark.parametrize("slots", [384, 400])
def test_the_wire_takes_the_1024_bucket_only(slots):
    mc = mega.resolve_megamoe_config(_model_config(slots=slots), CFG, sm_version=107)
    assert mc.wire_buckets == frozenset({1024})
    ladder = ws_op.megamoe_token_buckets(mc.max_tokens, 107)
    assert ladder == [32, 64, 128, 192, 256, 384, 512, 1024, 2048]
    # every rank picks the step's bucket from the largest row count: asymmetric ranks agree
    for rows, bucket in (
        (512, 512),
        (513, 1024),
        (768, 1024),
        (769, 1024),
        (1024, 1024),
        (1025, 2048),
    ):
        for ranks in ([rows, 0, 1, rows // 2], [1, rows, rows, 0]):
            picked = ws_op.megamoe_pick_bucket(ladder, max(ranks))
            assert picked == bucket
            assert (picked in mc.wire_buckets) == (bucket == 1024)


def test_without_the_request_every_bucket_is_bf16():
    mc = mega.resolve_megamoe_config(_model_config(wire=False), CFG, sm_version=107)
    assert mc.wire_buckets == frozenset() and mc.combine_format == "bf16"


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
