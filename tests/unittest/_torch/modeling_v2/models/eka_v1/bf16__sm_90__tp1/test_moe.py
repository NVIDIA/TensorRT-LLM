# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the FP32 routing decision and the order of the two expert branches."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.eka_v1.bf16__sm_90__tp1.layers import EkaMoE

pytestmark = pytest.mark.cpu_only


def _moe() -> EkaMoE:
    config = SimpleNamespace(
        hidden_size=8,
        rms_norm_eps=1e-6,
        n_routed_experts=8,
        n_shared_experts=2,
        num_experts_per_tok=6,
        routed_scaling_factor=2.5,
        moe_latent_size=4,
        moe_intermediate_size=5,
    )
    torch.manual_seed(17)
    return EkaMoE(SimpleNamespace(pretrained_config=config), 1).eval()


@torch.no_grad()
def test_bias_is_selection_only():
    layer = _moe()
    layer.router.weight.copy_(torch.eye(8))
    layer.router_bias.fill_(38.0)
    layer.router_bias[7] = 38.1
    assert layer.router_bias.bfloat16().unique().numel() == 1
    x = torch.tensor([[0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0625, 0]], dtype=torch.bfloat16)
    ids, weights = layer.route(x)
    assert ids.tolist() == [[0, 1, 2, 7, 3, 4]]
    scores = x.float().sigmoid()[:, [0, 1, 2, 7, 3, 4]]
    torch.testing.assert_close(weights, scores / scores.sum() * 2.5, rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_weight_precedes_down_projection():
    expert = _moe().experts[0]
    x = torch.randn(5, 4, dtype=torch.bfloat16)
    scores = torch.tensor([0.12345, 0.678, 0.92, 0.555, 0.4321])
    gate, up = F.linear(x, expert.get_parameter("linear_fc1.weight")).chunk(2, -1)
    activation = F.silu(gate) * up
    down = expert.get_parameter("linear_fc2.weight")
    expected = F.linear((activation.float() * scores[:, None]).bfloat16(), down)
    late = (F.linear(activation, down).float() * scores[:, None]).bfloat16()
    assert not torch.equal(expected, late)
    assert torch.equal(expert(x, scores), expected)


@torch.no_grad()
def test_latent_and_shared_paths():
    layer = _moe().float()
    x = torch.randn(3, 8)
    md = SimpleNamespace(seq_lens=torch.tensor([len(x)]))
    normalized = layer.pre_norm(x)
    ids, probs = layer.route(normalized)
    latent = layer.fc1_latent_norm(layer.fc1_latent_proj(normalized))
    expected = torch.stack(
        [
            torch.stack(
                [
                    layer.experts[i](row[None], score[None])[0]
                    for i, score in zip(chosen, weights, strict=True)
                ]
            ).sum(0)
            for row, chosen, weights in zip(latent, ids.tolist(), probs, strict=True)
        ]
    )
    routed = layer.fc2_latent_proj(layer.fc2_latent_norm(expected))
    shared = layer.shared_experts(normalized)
    torch.testing.assert_close(layer(x, None, md), x + (routed + shared))
    layer.shared_experts.linear_fc2.weight.zero_()
    torch.testing.assert_close(layer(x, None, md), x + routed)
    layer.fc2_latent_proj.weight.zero_()
    torch.testing.assert_close(layer(x, None, md), x)
    with pytest.raises(ValueError, match="request lengths"):
        layer(x, None, SimpleNamespace(seq_lens=None))
