# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test Mamba-2 grouping, convolution carry and recurrent slot ownership."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.eka_v1.bf16__sm_90__tp1.layers import EkaMamba2


def _mixer() -> EkaMamba2:
    cfg = SimpleNamespace(
        hidden_size=8,
        rms_norm_eps=1e-6,
        mamba_num_heads=4,
        mamba_head_dim=2,
        n_groups=2,
        ssm_state_size=3,
        conv_kernel=4,
        chunk_size=128,
    )
    torch.manual_seed(17)
    layer = EkaMamba2(SimpleNamespace(pretrained_config=cfg), 0).float().eval()
    with torch.no_grad():
        layer.A.copy_(torch.tensor([-1.0, -0.5, -0.7, -2.0]))
        layer.dt_bias.fill_(-0.5)
    return layer


class _Slots:
    def __init__(self):
        self.conv = torch.full((3, 20, 3), torch.nan)
        self.temporal = torch.full((3, 4, 2, 3), torch.nan)

    def mamba_layer_cache(self, layer_idx):
        assert layer_idx == 0
        return self

    def metadata(self, slots, lengths, past):
        return SimpleNamespace(
            kv_cache_manager=self,
            seq_lens=torch.tensor(lengths),
            prompt_lens=[n or size for n, size in zip(past, lengths, strict=True)],
            kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=past),
            mamba_metadata=SimpleNamespace(
                state_indices=torch.tensor(slots, dtype=torch.int32, device=self.conv.device)
            ),
        )


@pytest.mark.cpu_only
@torch.no_grad()
def test_gated_group_norm():
    layer = _mixer()
    x = torch.randn(3, 8)
    proj = layer.in_proj(layer.pre_norm(x))
    z, raw, dt = proj.split([8, 20, 4], dim=-1)
    convolved = F.silu(layer.conv1d(F.pad(raw.T, (3, 0))).T)
    values, b, c = convolved.split([8, 6, 6], dim=-1)
    state = torch.zeros(4, 2, 3)
    result = torch.empty(3, 8)
    for i in range(3):
        for h in range(4):
            group = h // 2
            delta = F.softplus(dt[i, h] + layer.dt_bias[h])
            u = values[i, 2 * h : 2 * h + 2]
            state[h] = (delta * layer.A[h]).exp() * state[h] + delta * torch.outer(
                u, b[i].view(2, 3)[group]
            )
            y = state[h] @ c[i].view(2, 3)[group] + u * layer.D[h]
            result[i, 2 * h : 2 * h + 2] = y
    gated = (result * F.silu(z)).view(3, 2, 4)
    expected = F.rms_norm(gated, (4,), eps=1e-5).flatten(1) * layer.norm.weight
    slots = _Slots()
    actual = layer(x, None, slots.metadata([2], [3], [0]))
    torch.testing.assert_close(actual, x + layer.out_proj(expected))
    torch.testing.assert_close(slots.temporal[2], state)
    torch.testing.assert_close(slots.conv[2], raw.T)
    assert slots.temporal[:2].isnan().all()


@pytest.mark.parametrize("length", [1, 3, 4, 127, 128, 129, 257])
@pytest.mark.cpu_only
@torch.no_grad()
def test_prefill_step_and_reset(length):
    layer = _mixer()
    x = torch.randn(length + 1, 8)
    other = torch.randn(3, 8)
    slots = _Slots()
    layer(torch.cat((x[:-1], other[:2])), None, slots.metadata([2, 0], [length, 2], [0, 0]))
    step = layer(torch.cat((other[-1:], x[-1:])), None, slots.metadata([0, 2], [1, 1], [2, length]))
    fresh = _Slots()
    expected = layer(x, None, fresh.metadata([1], [length + 1], [0]))
    torch.testing.assert_close(step[1], expected[-1])
    torch.testing.assert_close(slots.temporal[2], fresh.temporal[1])
    torch.testing.assert_close(slots.conv[2], fresh.conv[1])
    other_full = layer(other, None, fresh.metadata([0], [3], [0]))
    torch.testing.assert_close(step[0], other_full[-1])
    replacement = layer(other, None, slots.metadata([2], [3], [0]))
    torch.testing.assert_close(replacement, other_full)
    torch.testing.assert_close(slots.temporal[0], fresh.temporal[0])


@pytest.mark.cpu_only
@torch.no_grad()
def test_bf16_decode_reduction():
    """The published one-token path rounds products before the four-tap sum."""
    layer = _mixer().bfloat16()
    layer.A.data = layer.A.float()
    x = torch.randn(1, 8, dtype=torch.bfloat16)
    slots = _Slots()
    slots.conv = torch.randn(3, 20, 3, dtype=torch.bfloat16)
    slots.temporal = torch.zeros(3, 4, 2, 3, dtype=torch.bfloat16)
    z, raw, dt = layer.in_proj(layer.pre_norm(x)).split([8, 20, 4], dim=1)
    window = torch.cat((slots.conv[2], raw.T), dim=1)
    update = F.silu((window * layer.conv1d.weight[:, 0]).sum(-1) + layer.conv1d.bias)
    _, expected = layer._scan(update[None], dt, slots.temporal[2])
    layer(x, None, slots.metadata([2], [1], [4]))
    torch.testing.assert_close(slots.temporal[2], expected, rtol=0, atol=0)


@pytest.mark.cpu_only
def test_decode_requires_prompt_lengths():
    metadata = _Slots().metadata([0], [1], [6])
    metadata.prompt_lens = None
    with pytest.raises(ValueError, match="prompt lengths"):
        _mixer()(torch.zeros(1, 8), None, metadata)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA BF16")
@torch.no_grad()
def test_bf16_decode_prompt_layout():
    """Equal past lengths can come from different initial convolution layouts."""
    layer = _mixer().to("cuda", torch.bfloat16)
    layer.A.data = layer.A.float()
    layer.conv1d.weight.fill_(1)
    layer.conv1d.weight[:, :, -1].zero_()
    x = torch.randn(1, 8, device="cuda", dtype=torch.bfloat16)
    slots = _Slots()
    # Cancellation makes the four-tap CUDA reduction sensitive to summation order.
    taps = x.new_tensor([2**24, 1, -(2**24)])
    slots.conv = taps.expand(3, 20, 3).contiguous()
    slots.temporal = x.new_zeros((3, 4, 2, 3))
    _, raw, dt = layer.in_proj(layer.pre_norm(x)).split([8, 20, 4], dim=1)
    window = torch.cat((slots.conv[0], raw.T), dim=1)
    expected = []
    for history in (window, window.T.contiguous().T):
        value = (history * layer.conv1d.weight[:, 0]).sum(-1) + layer.conv1d.bias
        _, state = layer._scan(F.silu(value)[None], dt, slots.temporal[0])
        expected.append(state)
    md = slots.metadata([2, 0], [1, 1], [6, 6])
    md.prompt_lens = [3, 4]
    layer(x.repeat(2, 1), None, md)
    torch.testing.assert_close(slots.temporal[[2, 0]], torch.stack(expected), rtol=0, atol=0)
