# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.models.qwen_image_21.transformer_qwen_image_21 import (
    QwenImage21Attention,
    QwenImage21KVCache,
    QwenImage21Rope,
    QwenImage21Transformer2DModel,
    QwenImage21TransformerBlock,
)

pytestmark = pytest.mark.cpu_only


def _dense_attention(attention, x, mask=None):
    def project(layer):
        return F.linear(x, layer.weight).unflatten(-1, (2, 8)).transpose(1, 2)

    q = F.rms_norm(project(attention.to_q), (8,), attention.norm_q.weight, eps=1e-6)
    k = F.rms_norm(project(attention.to_k), (8,), attention.norm_k.weight, eps=1e-6)
    scores = (q @ k.transpose(-1, -2)) / (8**0.5)
    if mask is not None:
        scores = scores.masked_fill(~mask, -torch.inf)
    context = scores.softmax(dim=-1) @ project(attention.to_v)
    return F.linear(context.transpose(1, 2).flatten(2), attention.to_out[0].weight)


def test_qwen_image_21_attention_forward_is_finite_with_nondefault_qk_norm_weights():
    """Numerical parity guard for the attention norm scale path.

    A small deterministic attention module with non-default Q/K norm weights
    must produce finite, shape-preserving output. This test is intentionally
    independent of checkpoints so it catches wiring regressions in the native
    TRTLLM implementation before E2E generation.
    """

    torch.manual_seed(7)
    attention = QwenImage21Attention(dim=16, heads=2, dim_head=8, eps=1e-6)
    with torch.no_grad():
        attention.norm_q.weight.fill_(0.25)
        attention.norm_k.weight.fill_(0.5)

    hidden_states = torch.randn(2, 5, 16)
    output = attention(hidden_states)

    assert output.shape == hidden_states.shape
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, _dense_attention(attention, hidden_states))


@torch.no_grad()
def test_reference_attention_matches_dense_block_mask():
    torch.manual_seed(13)
    attention = QwenImage21Attention(dim=16, heads=2, dim_head=8)
    x = torch.randn(1, 6, 16)
    # Two causal text tokens, two bidirectional reference tokens, two targets.
    mask = torch.tensor(
        [
            [1, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    layer_cache = QwenImage21KVCache(1).get_layer(0)
    actual = attention(
        x,
        segments=[(0, 2, True), (2, 4, False)],
        layer_cache=layer_cache,
        kv_cache_mode="extract",
        cache_write_slice=slice(0, 4),
    )
    torch.testing.assert_close(actual, _dense_attention(attention, x, mask))

    x[:, 4:] = torch.randn_like(x[:, 4:])
    cached = attention(x[:, 4:], layer_cache=layer_cache, kv_cache_mode="cached")
    torch.testing.assert_close(cached, _dense_attention(attention, x, mask)[:, 4:])


@pytest.mark.parametrize("height,width", [(2, 2), (3, 4), (4, 3)])
def test_text_to_image_rope_matches_mask_layout(height, width):
    rope = QwenImage21Rope(theta=10000, axes_dim=[4, 6, 6])
    shape = (1, height, width)
    prefix_len = 5
    mask = torch.arange(prefix_len + height * width) >= prefix_len
    expected = rope([shape], mask, mask.device)
    actual = rope.text_to_image(prefix_len, shape, mask.device)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("with_reference", [False, True])
@torch.no_grad()
def test_prefix_cache_matches_uncached_second_step_with_padding(with_reference):
    torch.manual_seed(42)
    model = QwenImage21Transformer2DModel(
        num_layers=2,
        num_attention_heads=2,
        attention_head_dim=16,
        context_in_dim=16,
        in_channels=4,
        out_channels=4,
        axes_dims_rope=(4, 6, 6),
    ).eval()
    reference = torch.randn(2, 4 if with_reference else 0, 4)
    shapes = [(1, 2, 2)] * (2 if with_reference else 1)
    conditioning = dict(
        encoder_hidden_states=torch.randn(2, 3, 16),
        encoder_hidden_states_mask=torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.bool),
        img_shapes=[shapes] * 2,
        img_mask=torch.tensor([[False, with_reference, False, True]] * 2),
        return_dict=False,
    )
    cache = QwenImage21KVCache(len(model.transformer_blocks))
    model(
        hidden_states=torch.cat([reference, torch.randn(2, 4, 4)], dim=1),
        timestep=torch.ones(2),
        kv_cache=cache,
        kv_cache_mode="extract",
        **conditioning,
    )
    second_step = dict(
        hidden_states=torch.cat([reference, torch.randn(2, 4, 4)], dim=1),
        timestep=torch.full((2,), 0.5),
    )
    expected = model(**second_step, **conditioning)[0][:, -4:]
    with patch.object(model, "_prepare_joint_inputs", wraps=model._prepare_joint_inputs) as prepare:
        actual = model(**second_step, **conditioning, kv_cache=cache, kv_cache_mode="cached")[0]
        prepare.assert_not_called()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_qwen_image_21_transformer_block_forward_is_finite_without_rope():
    """Synthetic one-block coverage for modulation, attention, and MLP paths."""

    torch.manual_seed(11)
    block = QwenImage21TransformerBlock(
        dim=16,
        num_attention_heads=2,
        attention_head_dim=8,
        mlp_ratio=2,
        eps=1e-6,
    )
    hidden_states = torch.randn(2, 5, 16)
    modulation = torch.randn(2, 64)

    output = block(hidden_states=hidden_states, modulation=modulation)

    assert output.shape == hidden_states.shape
    assert torch.isfinite(output).all()

    scale1, gate1, scale2, gate2 = modulation[:, None].chunk(4, dim=-1)
    x = F.layer_norm(hidden_states, (16,), eps=1e-6) * (1 + scale1)
    residual = hidden_states + gate1.tanh() * _dense_attention(block.attn, x)
    x = F.layer_norm(residual, (16,), eps=1e-6) * (1 + scale2)
    mlp = block.img_mlp
    gated = F.silu(F.linear(x, mlp.gate_layer.weight)) * F.linear(x, mlp.proj.weight)
    expected = residual + gate2.tanh() * F.linear(gated, mlp.out.weight)
    torch.testing.assert_close(output, expected)
