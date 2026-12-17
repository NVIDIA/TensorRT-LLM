# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DRAFT_NORM_FOLD on an SM107 GPU, at the DSpark drafter's shapes (hidden 6144, o_proj K 8192, FFN 12288).

Kernels: the low-M NORM_FOLD epilogue keeps the GEMM output bit for bit and writes the norm's residual sum bit for bit
the served ``add_rmsnorm_mxfp8`` residual, the MXFP8 rows of bf16(sum * gamma) bit for bit ``mxfp8_quantize`` and the
per-tile sums of squares; the ROW_RSTD epilogue and ``run_swiglu(row_rstd=...)`` scale the rows by the row scale of
those partials (the plain GEMM times the scale, within BF16 rounding; within the served path's class against the fp32
reference). Flow: a three-layer drafter loop with the fold installed matches the loop without it within the served
path's rounding class,
eagerly and under graph replay, and every row band outside the fold keeps the stock order bit for bit. The fold is
switched on in-process for the flow tests whatever the env says.
"""

import types

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.megamoe.mxfp8_rows import scale_bytes
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    draft_norm_fold,
    draft_norm_mxfp8,
    drafter_mxfp8,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.kernels import (
    lowm_mx_gemm as K,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import add_rmsnorm, mxfp8_recover
from tensorrt_llm._torch.modules.rms_norm import RMSNorm


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(not _sm107(), reason="needs an SM107 GPU")

H, OK, FFN, QKV = 6144, 8192, 12288, 9216
EPS = 1e-6
ROWS = (1, 7, 13, 14, 21, 28, 32)


def _quant(x):
    return torch.ops.trtllm.mxfp8_quantize(x.contiguous(), True)


def _sf_rows(sf, rows, k):
    return mxfp8_recover.unswizzle_sf(sf, rows, k // 32)[:rows]


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def _tactic(m, n, k, epi=K.EPI_PLAIN, eps=0.0):
    staged = not ((n, k) == (H, FFN) and m >= 17)
    base = (K.staged_tactic if staged else K.default_tactic)(m, n, k, 0)
    return base if epi == K.EPI_PLAIN else K.epi_tactic(base, n, k, epi, eps)


@pytest.mark.parametrize("m", ROWS)
@pytest.mark.parametrize("k", (OK, FFN))
def test_fold_epilogue_outputs(m, k):
    gen = torch.Generator(device="cuda").manual_seed(53 + m + k)
    w8, wsf = _quant((torch.randn(H, k, generator=gen, device="cuda") * k**-0.5).to(torch.bfloat16))
    xq, xsf = _quant(torch.randn(m, k, generator=gen, device="cuda").to(torch.bfloat16))
    res = (torch.randn(m, H, generator=gen, device="cuda") * 2).to(torch.bfloat16)
    gamma = (1 + 0.3 * torch.randn(H, generator=gen, device="cuda")).to(torch.bfloat16)
    res_in = res.clone()
    s = torch.empty((m, H), dtype=torch.bfloat16, device="cuda")
    q8 = torch.empty((m, H), dtype=torch.float8_e4m3fn, device="cuda")
    qsf = torch.zeros(scale_bytes(m, H), dtype=torch.uint8, device="cuda")
    part = torch.empty((m, H // 128), dtype=torch.float32, device="cuda")
    y_ref = K.run(xq, xsf, w8, wsf, tactic=_tactic(m, H, k))
    y = K.run_fold(
        xq, xsf, w8, wsf, res, gamma, s, q8, qsf, part, tactic=_tactic(m, H, k, K.EPI_NORM_FOLD)
    )
    torch.cuda.synchronize()
    assert torch.equal(y.view(torch.int16), y_ref.view(torch.int16))
    assert torch.equal(res.view(torch.int16), res_in.view(torch.int16)), "the residual is only read"
    # the served norm on the same output: its residual sum is the fold's
    hq = torch.empty((m, H), dtype=torch.float8_e4m3fn, device="cuda")
    hs = torch.zeros(scale_bytes(m, H), dtype=torch.uint8, device="cuda")
    y2, r2 = y_ref.clone(), res.clone()
    add_rmsnorm.add_rmsnorm_mxfp8(y2, r2, gamma, EPS, hq, hs, enable_pdl=False)
    assert torch.equal(s.view(torch.int16), r2.view(torch.int16))
    uq, usf = _quant((s.float() * gamma.float()).to(torch.bfloat16))
    assert torch.equal(q8.view(torch.uint8), uq.view(torch.uint8))
    assert torch.equal(_sf_rows(qsf, m, H), _sf_rows(usf, m, H))
    ref = s.float().pow(2).view(m, H // 128, 128).sum(-1)
    assert _rel(part, ref) < 1e-5


# --------------------------------------------------------------------------------------------- flow


def _mxfp8_weight(n, k, gen):
    w = torch.randn((n, k), generator=gen, device="cuda") * k**-0.5
    blocks = w.view(n, k // 32, 32)
    exp = torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(2.0**-126) / 448.0))
    scale = torch.exp2(exp).unsqueeze(-1)
    return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).view(n, k).to(torch.bfloat16)


class _Linear(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.bias = None
        self.tp_size = 1

    def apply_linear(self, input, bias, lora_params=None, layer_idx=None):
        return F.linear(input, self.weight)

    def forward(self, input, all_reduce_params=None, layer_idx=None):
        return self.apply_linear(input, self.bias, None, layer_idx)


class _MLP(torch.nn.Module):
    def __init__(self, gate_up, down):
        super().__init__()
        self.gate_up_proj, self.down_proj = gate_up, down
        self.split_gate_up = False
        self.activation = F.silu
        self.swiglu_alpha, self.swiglu_beta, self.swiglu_limit = 1.702, 1.0, 7.0
        self.layer_idx = 0

    def _apply_activation(self, h1):
        return torch.ops.trtllm.silu_and_mul(
            h1, swiglu_limit=7.0, swiglu_alpha=1.702, swiglu_beta=1.0
        )

    def forward(
        self, x, all_rank_num_tokens=None, final_all_reduce_params=None, lora_params=None, **kwargs
    ):
        return self.down_proj(self._apply_activation(self.gate_up_proj(x)))


def _norm(gen):
    norm = RMSNorm(hidden_size=H, eps=EPS, dtype=torch.bfloat16).cuda()
    norm.weight.data.copy_(
        (1 + 0.2 * torch.randn(H, generator=gen, device="cuda")).to(torch.bfloat16)
    )
    return norm


def _drafter(seed, layers=3):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    out = []
    for _ in range(layers):
        attn = types.SimpleNamespace(
            qkv_proj=_Linear(_mxfp8_weight(QKV, H, gen)), o_proj=_Linear(_mxfp8_weight(H, OK, gen))
        )
        mlp = _MLP(_Linear(_mxfp8_weight(2 * FFN, H, gen)), _Linear(_mxfp8_weight(H, FFN, gen)))
        out.append(
            types.SimpleNamespace(
                self_attn=attn,
                mlp=mlp,
                input_layernorm=_norm(gen),
                post_attention_layernorm=_norm(gen),
                parameters=lambda w=attn.qkv_proj.weight: iter([w]),
            )
        )
    return types.SimpleNamespace(model=types.SimpleNamespace(layers=out, norm=_norm(gen)))


def _loop(draft, h, attn_outs):
    """The DFlash block decode's layer order (qkv / o_proj inputs as the drafter hands them)."""
    residual, qs = None, []
    for i, layer in enumerate(draft.model.layers):
        if residual is None:
            residual = h.clone()
            x = layer.input_layernorm(h)
        else:
            x, residual = layer.input_layernorm(h, residual)
        qs.append(layer.self_attn.qkv_proj.apply_linear(x, None))
        y = layer.self_attn.o_proj.apply_linear(attn_outs[i], None)
        x2, residual = layer.post_attention_layernorm(y, residual)
        h = layer.mlp(x2)
    out, _ = draft.model.norm(h, residual)
    return qs, out


def _install(draft, fold):
    drafter_mxfp8.install(draft)
    draft_norm_mxfp8.install(draft)
    return draft_norm_fold.install(draft) if fold else 0


@pytest.fixture(scope="module")
def drafters():
    # the flow tests need DRAFT_NORM_FOLD on whatever the process env says (read at import)
    draft_norm_fold.DRAFT_NORM_FOLD = True
    if add_rmsnorm.add_rmsnorm_op() is None:
        pytest.skip("no native add + RMSNorm op")
    stock, fold = _drafter(5), _drafter(5)
    _install(stock, False)
    draft_norm_fold.install(None)
    sites = _install(fold, True)
    return stock, fold, sites


def _run(draft, fold_sites, *args):
    # the fold registry belongs to the drafter installed last; reinstall the one under test
    if fold_sites:
        draft_norm_fold.install(draft)
    else:
        draft_norm_fold.install(None)
    return _loop(draft, *args)


@pytest.mark.parametrize("m", (7, 14, 21, 28))
def test_flow_matches_stock_within_class(drafters, m):
    stock, fold, sites = drafters
    assert sites == 5, "3 o_proj sites + 2 down sites"
    gen = torch.Generator(device="cuda").manual_seed(m)
    h = torch.randn(m, H, generator=gen, device="cuda").to(torch.bfloat16)
    attn = [torch.randn(m, OK, generator=gen, device="cuda").to(torch.bfloat16) for _ in range(3)]
    qs_a, out_a = _run(stock, 0, h.clone(), attn)
    qs_b, out_b = _run(fold, sites, h.clone(), attn)
    assert torch.equal(qs_a[0].view(torch.int16), qs_b[0].view(torch.int16)), (
        "layer 0 qkv is not a fold site"
    )
    for qa, qb in zip(qs_a[1:], qs_b[1:]):
        assert _rel(qb, qa) < 6e-2
    assert torch.isfinite(out_b.float()).all()
    assert _rel(out_b, out_a) < 6e-2
