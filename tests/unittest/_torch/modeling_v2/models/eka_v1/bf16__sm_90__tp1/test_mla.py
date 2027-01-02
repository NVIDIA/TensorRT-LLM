# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test rotary coordinates, causal masking and request-local compressed histories."""

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.eka_v1.bf16__sm_90__tp1.layers import EkaMLA


def _attention(heads=2):
    config = SimpleNamespace(
        hidden_size=32,
        rms_norm_eps=1e-6,
        num_attention_heads=heads,
        q_lora_rank=16,
        kv_lora_rank=256,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        rope_parameters={
            "factor": 16.0,
            "rope_theta": 10000.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale_all_dim": 1.0,
            "mscale": 1.0,
        },
    )
    torch.manual_seed(17)
    return EkaMLA(SimpleNamespace(pretrained_config=config), 5).float().eval()


class _Pages:
    tokens_per_block = 32

    def __init__(self):
        # The second layer shares storage. The active view is not contiguous.
        self.pool = torch.full((6, 2, 1, 32, 1, 320), torch.nan)
        self.tables = {10: [3, 1, 4], 20: [2, 5, 0]}

    def get_buffers(self, layer_idx):
        assert layer_idx == 5
        return self.pool[:, 0]

    def get_batch_cache_indices(self, request_ids, layer_idx):
        assert layer_idx == 5
        return [self.tables[rid] for rid in request_ids]

    def metadata(self, ids, sizes, past):
        return SimpleNamespace(
            kv_cache_manager=self,
            request_ids=ids,
            seq_lens=torch.tensor(sizes),
            kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=past),
        )


@pytest.mark.cpu_only
def test_missing_runtime_inputs():
    with pytest.raises(ValueError, match="pretrained_config"):
        EkaMLA(SimpleNamespace(pretrained_config=None), 5)
    layer = _attention()
    md = _Pages().metadata([10], [1], [0])
    md.kv_cache_params = None
    with pytest.raises(ValueError, match="cache metadata"):
        layer(torch.ones(1, 32), torch.zeros(1), md)


@pytest.mark.cpu_only
def test_yarn_coordinates():
    attention = _attention()
    positions = torch.tensor([0, 1, 4095, 4096, 4097, 65535])
    x = torch.arange(64).float().expand(6, 1, -1)
    rotated = attention.rotate(x, positions)
    assert torch.equal(rotated[0, 0], torch.cat((x[0, 0, ::2], x[0, 0, 1::2])))
    # FP32 inverse frequencies from the published EKA-1 YaRN implementation.
    for pair, frequency in {
        0: 1.0,
        10: 0.05623412877321243,
        16: 0.005673076957464218,
        23: 8.334509038832039e-05,
        31: 8.33450940262992e-06,
    }.items():
        angle = positions.float() * frequency
        expected = 2 * pair * angle.cos() - (2 * pair + 1) * angle.sin()
        torch.testing.assert_close(rotated[:, 0, pair], expected)
    assert attention.scale == pytest.approx((1 + 0.1 * math.log(16)) ** 2 / math.sqrt(192))


@pytest.mark.cpu_only
@pytest.mark.parametrize("length", [31, 32, 33])
@torch.no_grad()
def test_cached_mla_matches_full_attention(length):
    attention = _attention()
    x = torch.randn(length + 1, 32)
    pages = _Pages()
    attention(x[:-1], torch.arange(length), pages.metadata([10], [length], [0]))
    cached = attention(x[-1:], torch.tensor([length]), pages.metadata([10], [1], [length]))
    fresh = attention(x, torch.arange(length + 1), _Pages().metadata([10], [length + 1], [0]))
    torch.testing.assert_close(cached, fresh[-1:], atol=1e-5, rtol=1e-5)
    assert pages.pool[:, 1].isnan().all()


@pytest.mark.cpu_only
@torch.no_grad()
def test_packed_attention_is_causal():
    attention = _attention()
    x = torch.randn(7, 32)
    positions = torch.tensor([0, 1, 2, 0, 1, 2, 3])
    actual = attention(x, positions, _Pages().metadata([10, 20], [3, 4], [0, 0]))
    expected = attention(x[:2], positions[:2], _Pages().metadata([10], [2], [0]))
    torch.testing.assert_close(actual[:2], expected)
    expected = attention(x[3:], positions[3:], _Pages().metadata([20], [4], [0]))
    torch.testing.assert_close(actual[3:], expected)
    broken = _Pages()
    broken.tables[10][0] = -1
    with pytest.raises(ValueError):
        attention(x, positions, broken.metadata([10, 20], [3, 4], [0, 0]))


def _dense_attention(attention, query, history):
    tokens, heads, _ = query.shape
    expanded = attention.linear_kv_up_proj(history[:, :256]).view(tokens, heads, 256)
    key = torch.cat((expanded[:, :, :128], history[:, None, 256:].expand(-1, heads, -1)), -1)
    scores = torch.einsum("thd,shd->hts", query.float(), key.float()) * attention.scale
    future = torch.ones(tokens, tokens, device=query.device, dtype=torch.bool).triu_(1)
    probs = scores.masked_fill_(future, -torch.inf).softmax(-1).to(query.dtype)
    return torch.einsum("hts,shd->thd", probs, expanded[:, :, 128:]).flatten(1)


@pytest.mark.cpu_only
@torch.no_grad()
def test_full_masked_attention_width():
    """Retain the masked columns so reductions see the same width on every row."""
    attention = _attention()
    history = torch.randn(513, 320)
    query = torch.randn(513, 2, 192)
    expected = _dense_attention(attention, query, history)
    torch.testing.assert_close(attention._attend(query, history), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA BF16")
@torch.no_grad()
def test_bf16_yarn_ramp():
    """The reference rounds 6/13 to FP32 before interpolating frequency 16."""
    positions = torch.arange(65536, device="cuda")
    x = torch.zeros(len(positions), 1, 64, dtype=torch.bfloat16, device="cuda")
    x[:, 0, 32] = 1
    actual = _attention().rotate(x, positions)
    angles = positions.float() * 0.005673076957464218
    torch.testing.assert_close(actual[:, 0, 16], angles.cos().bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(actual[:, 0, 48], angles.sin().bfloat16(), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA BF16")
@torch.no_grad()
def test_bf16_expanded_attention():
    """Check prefill and decode against one dense, expanded causal product."""
    attention = _attention(heads=32).to("cuda", torch.bfloat16)
    history = torch.randn(289, 320, device="cuda", dtype=torch.bfloat16)
    query = torch.randn(289, 32, 192, device="cuda", dtype=torch.bfloat16)
    expected = _dense_attention(attention, query, history)
    for length in (289, 1):
        actual = attention._attend(query[-length:], history)
        assert actual.shape == (length, 4096) and actual.dtype == torch.bfloat16
        error = (actual.float() - expected[-length:].float()).norm(dim=1)
        assert (error <= 0.01 * expected[-length:].float().norm(dim=1)).all()
