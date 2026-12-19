# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prevent silent truncation, packing mistakes and loss of router precision."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.eka_v1.bf16__sm_90__tp1.weights import load_eka_weights

pytestmark = pytest.mark.cpu_only


def _decoder() -> nn.Module:
    model = nn.Module()
    config = SimpleNamespace(
        hybrid_override_pattern="ME",
        mamba_num_heads=1,
        mamba_head_dim=2,
        mamba_num_groups=1,
        mamba_state_dim=1,
    )
    model.model_config = SimpleNamespace(pretrained_config=config)
    decoder = nn.Module()
    model.model = decoder
    mamba, moe = nn.Module(), nn.Module()
    decoder.layers = nn.ModuleList([mamba, moe])
    mamba.in_proj = nn.Linear(2, 7, bias=False)
    mamba.conv1d = nn.Conv1d(4, 4, 4, groups=4)
    expert = nn.Module()
    expert.linear_fc1 = nn.Linear(2, 6, bias=False)
    moe.experts = nn.ModuleDict({"127": expert})
    model.bfloat16()
    mamba.A = nn.Parameter(torch.empty(1, dtype=torch.float32))
    moe.router_bias = nn.Parameter(torch.empty(2, dtype=torch.float32))
    return model


def _weights() -> dict[str, torch.Tensor]:
    m = "model.decoder.layers.0.mixer."
    e = "model.decoder.layers.1.mlp."
    values = {m + "A_log": torch.zeros(1, dtype=torch.bfloat16)}
    for i, (section, rows) in enumerate(zip(("z", "x", "B", "C", "dt"), (2, 2, 1, 1, 1))):
        values[m + "in_proj.weight." + section] = torch.full((rows, 2), i, dtype=torch.bfloat16)
        if section in ("x", "B", "C"):
            values[m + "conv1d.weight." + section] = torch.full(
                (rows, 1, 4), i, dtype=torch.bfloat16
            )
            values[m + "conv1d.bias." + section] = torch.full((rows,), -i, dtype=torch.bfloat16)
    for i, proj in enumerate(("gate_proj", "up_proj")):
        values[e + f"experts.127.linear_fc1.{proj}.weight"] = torch.full(
            (3, 2), i, dtype=torch.bfloat16
        )
    values[e + "router.e_score_correction_bias"] = torch.tensor([38.01, 38.02])
    return values


def test_pack_order():
    model = _decoder()
    weights = _weights()
    load_eka_weights(model, weights)
    params = model.state_dict()
    assert params["model.layers.0.in_proj.weight"][:, 0].tolist() == [0, 0, 1, 1, 2, 3, 4]
    assert params["model.layers.0.conv1d.weight"][:, 0, 0].tolist() == [1, 1, 2, 3]
    assert params["model.layers.0.conv1d.bias"].tolist() == [-1, -1, -2, -3]
    assert params["model.layers.0.A"].item() == -1.0
    packed = params["model.layers.1.experts.127.linear_fc1.weight"]
    assert packed[:, 1].tolist() == [0, 0, 0, 1, 1, 1]
    bias = params["model.layers.1.router_bias"]
    torch.testing.assert_close(bias, torch.tensor([38.01, 38.02]), rtol=0, atol=0)


@pytest.mark.parametrize("fault", ["missing", "extra", "downcast", "transpose", "bad_mtp"])
def test_reject_partial_checkpoint(fault):
    model = _decoder()
    weights = _weights()
    key = "model.decoder.layers.1.mlp.experts.127.linear_fc1.gate_proj.weight"
    if fault == "missing":
        del weights[key]
    elif fault == "extra":
        weights["unknown.weight"] = weights[key]
    elif fault == "downcast":
        bias = "model.decoder.layers.1.mlp.router.e_score_correction_bias"
        weights[bias] = weights[bias].bfloat16()
    elif fault == "transpose":
        weights[key] = weights[key].T
    else:
        weights["mtp.layers.0.unexpected"] = weights[key]
    with pytest.raises(ValueError):
        load_eka_weights(model, weights)
