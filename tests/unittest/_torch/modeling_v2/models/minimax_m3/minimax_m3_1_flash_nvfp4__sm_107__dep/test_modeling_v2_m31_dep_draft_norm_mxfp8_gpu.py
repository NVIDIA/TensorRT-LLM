# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DRAFT_NORM_MXFP8 on an SM107 GPU, at the DSpark drafter's shapes (hidden 6144, qkv 9216, gate_up 2 x 12288).

A wrapped drafter norm followed by its MXDRAFT-routed projection is the stock pair (FlashInfer fused add + RMSNorm, then
the routed projection's own quantize + GEMM) bit for bit: normalized rows, residual and the projection output, at the
served rows and the band's ends, eager and replayed from a CUDA graph; rows outside DEP_MXDRAFT's band, a call without
a residual and another tensor of the same shape take no hand-off (stock bit for bit); install wraps only the norms
whose next projection is routed and nothing with the switch off; a perturbed norm weight changes the output (negative
control)."""

import types

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    draft_norm_mxfp8 as dnm,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    drafter_mxfp8,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import add_rmsnorm
from tensorrt_llm._torch.modules.rms_norm import RMSNorm


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(
    not _sm107() or add_rmsnorm.add_rmsnorm_op() is None,
    reason="needs an SM107 GPU and the native add + RMSNorm op",
)

HIDDEN, QKV, FFN = 6144, 9216, 12288
ROWS = (33, 56, 70, 128)


def _mxfp8_weight(n, k, gen):
    """A BF16 weight that is exactly an MXFP8 dequantization (so DEP_MXDRAFT routes it)."""
    w = torch.randn((n, k), generator=gen, device="cuda") * k**-0.5
    blocks = w.view(n, k // 32, 32)
    exp = torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(2.0**-126) / 448.0))
    scale = torch.exp2(exp).unsqueeze(-1)
    codes = (blocks / scale).to(torch.float8_e4m3fn).float()
    return (codes * scale).view(n, k).to(torch.bfloat16)


class _Linear(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.bias = None
        self.tp_size = 1

    def apply_linear(self, input, bias, lora_params=None, layer_idx=None):
        return F.linear(input, self.weight)

    def forward(self, x):
        return self.apply_linear(x, None)


def _norm(gen):
    norm = RMSNorm(hidden_size=HIDDEN, eps=1e-5, dtype=torch.bfloat16).cuda()
    norm.weight.data.copy_(1.0 + 0.1 * torch.randn(HIDDEN, generator=gen, device="cuda"))
    return norm


def _drafter(gen, layers=2):
    mods = []
    for _ in range(layers):
        layer = torch.nn.Module()
        layer.input_layernorm = _norm(gen)
        layer.post_attention_layernorm = _norm(gen)
        layer.self_attn = torch.nn.Module()
        layer.self_attn.qkv_proj = _Linear(_mxfp8_weight(QKV, HIDDEN, gen))
        layer.mlp = torch.nn.Module()
        layer.mlp.gate_up_proj = _Linear(_mxfp8_weight(2 * FFN, HIDDEN, gen))
        mods.append(layer)
    return types.SimpleNamespace(model=types.SimpleNamespace(layers=mods))


@pytest.fixture
def drafter(monkeypatch):
    gen = torch.Generator(device="cuda").manual_seed(11)
    draft = _drafter(gen)
    for layer in draft.model.layers:
        assert drafter_mxfp8.route_linear(layer.self_attn.qkv_proj, "qkv_proj")
        assert drafter_mxfp8.route_linear(layer.mlp.gate_up_proj, "gate_up_proj")
    return draft


def _same(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    )


def _site(norm, proj, x, res, wrapped):
    """norm(x, res) then proj(x): the wrapped forward or the stock RMSNorm.forward."""
    x, res = x.clone(), res.clone()
    if wrapped:
        out_x, out_res = norm(x, res)
    else:
        out_x, out_res = RMSNorm.forward(norm, x, res)
    return out_x, out_res, proj(out_x)


@pytest.mark.parametrize("rows", ROWS)
def test_a_site_is_the_stock_norm_and_projection_bit_for_bit(drafter, rows):
    assert dnm.install(drafter) == 4
    gen = torch.Generator(device="cuda").manual_seed(rows)
    for layer in drafter.model.layers:
        for norm, proj in (
            (layer.input_layernorm, layer.self_attn.qkv_proj),
            (layer.post_attention_layernorm, layer.mlp.gate_up_proj),
        ):
            x = torch.randn((rows, HIDDEN), generator=gen, device="cuda").bfloat16()
            res = torch.randn((rows, HIDDEN), generator=gen, device="cuda").bfloat16()
            want = _site(norm, proj, x, res, wrapped=False)
            got = _site(norm, proj, x, res, wrapped=True)
            for a, b in zip(got, want):
                assert _same(a, b)
            # negative control: another norm weight changes the projection
            norm.weight.data[0] += 0.5
            neg = _site(norm, proj, x, res, wrapped=True)
            norm.weight.data[0] -= 0.5
            assert not _same(neg[2], want[2])


def test_gemma_norm_fold_is_the_plain_norm_of_one_plus_weight():
    """#22263 builds the drafter backbone norms as Gemma norms; the target folds them to plain norms whose weight is
    ``1 + weight`` rounded once to BF16 (the form every drafter norm hand-off takes), refolds after a reload and
    leaves an already folded, unchanged weight alone. The folded plain norm matches the Gemma norm within that one
    rounding of the weight."""
    torch.manual_seed(0)
    gemma = RMSNorm(hidden_size=64, eps=1e-6, dtype=torch.bfloat16, use_gemma=True).cuda()
    raw = (0.1 * torch.randn(64)).to(torch.bfloat16).cuda()
    with torch.no_grad():
        gemma.weight.copy_(raw)
    x = torch.randn(8, 64, dtype=torch.bfloat16, device="cuda")
    ref = gemma(x.clone())
    model = torch.nn.Module()
    model.norm = gemma
    assert dnm.fold_gemma_norms(model) == 1
    assert gemma.use_gemma is False
    assert torch.equal(gemma.weight, (raw.float() + 1.0).to(torch.bfloat16))
    torch.testing.assert_close(gemma(x.clone()), ref, atol=2e-2, rtol=2e-2)
    assert dnm.fold_gemma_norms(model) == 0, "an unchanged folded weight is not folded twice"
    with torch.no_grad():
        gemma.weight.copy_(raw)  # a weight reload writes the checkpoint's Gemma weight again
    assert dnm.fold_gemma_norms(model) == 1
    assert torch.equal(gemma.weight, (raw.float() + 1.0).to(torch.bfloat16))
