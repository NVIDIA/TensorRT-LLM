# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa._glm53_tp16_contract import (
    REQUIRED_FIELDS,
    model_rejection_reasons,
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "change", ["none", "wrong_arch", "wrong_experts", "ep16", "attention_dp", "wrong_leader"]
)
def test_sm103_tp16_megakernel_geometry(change):
    config = SimpleNamespace(
        indexer_types=["full" if i < 3 or i % 4 == 2 else "shared" for i in range(78)],
        architectures=["GlmMoeDsaForCausalLM"],
        model_type="deepseek_v32",
        **REQUIRED_FIELDS,
    )
    mapping = SimpleNamespace(
        tp_size=16, pp_size=1, cp_size=1, moe_tp_size=16, moe_ep_size=1, enable_attention_dp=False
    )
    if change == "wrong_arch":
        config.architectures = ["DeepseekV32ForCausalLM"]
    if change == "wrong_experts":
        config.n_routed_experts = 128
    if change == "ep16":
        mapping.moe_ep_size = 16
    if change == "attention_dp":
        mapping.enable_attention_dp = True
    if change == "wrong_leader":
        config.indexer_types[6] = "shared"
    assert bool(model_rejection_reasons(config, mapping)) == (change != "none")
