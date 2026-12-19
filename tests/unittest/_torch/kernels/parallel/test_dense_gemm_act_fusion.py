# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the dense NVFP4 GEMM + activation epilogue-fusion kernels.

Covers the dense (non-MoE) CuteDSL act-fusion ops, which share one kernel
(``dense_blockscaled_gemm_act_fusion.py``) dispatched on the activation type:

  GELU(tanh)  (MLP, non-gated, optional per-N bias):
    - ``cute_dsl_nvfp4_dense_gemm_gelu_blackwell``         (bf16 out)
    - ``cute_dsl_nvfp4_dense_gemm_gelu_fp4out_blackwell``  (fp4 out + SFC)
  SwiGLU      (GatedMLP, gated, bias-free):
    - ``cute_dsl_nvfp4_dense_gemm_swiglu_blackwell``        (bf16 out)
    - ``cute_dsl_nvfp4_dense_gemm_swiglu_fp4out_blackwell`` (fp4 out + SFC)

The GELU kernel computes ``gelu_tanh(alpha * (A @ B.T) + bias)``; SwiGLU computes
``up * silu(gate)`` over ``alpha * (A @ B.T)`` (gate/up interleaved at group 64).
The fp4-out variants additionally quantize to NVFP4 with scale-factor generation.
The reference uses ``nvfp4_gemm`` (fp4-precision GEMM matching the kernel operands)
followed by the activation. fp4-out cases use M >= 128 (the kernel's _FP4OUT_MIN_M
floor); the small-M (m=64) bf16-out cases exercise the path the MLP/GatedMLP
fall back to below that floor.
"""

from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from utils.util import skip_pre_blackwell, skip_rubin

from tensorrt_llm._torch.moe.fused_moe.quantization import interleave_linear_and_gate
from tensorrt_llm._torch.utils import swizzle_sf, unswizzle_sf
from tensorrt_llm.math_utils import pad_up

FP4_E2M1_MAX = 6.0
FP8_E4M3_MAX = 448.0
SF_VEC = 16


@pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(torch, "_addmm_activation"),
    reason="requires CUDA torch._addmm_activation",
)
def test_mlp_gelu_tanh_backward_uses_unfused_path() -> None:
    """Autograd keeps eager linear + GELU so bf16 backward remains valid."""
    from tensorrt_llm._torch.modules.mlp import MLP
    from tensorrt_llm._torch.utils import gelu_tanh

    mlp = MLP(
        hidden_size=64,
        intermediate_size=128,
        bias=True,
        activation=gelu_tanh,
        dtype=torch.bfloat16,
        reduce_output=False,
    ).cuda()
    with torch.no_grad():
        for parameter in mlp.parameters():
            parameter.normal_(std=0.02)

    x = torch.randn(2, 4, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    with mock.patch.object(
        torch,
        "_addmm_activation",
        side_effect=AssertionError("inference-only fusion used with autograd"),
    ):
        mlp(x).float().sum().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(torch, "_addmm_activation"),
    reason="requires CUDA torch._addmm_activation",
)
@pytest.mark.parametrize(
    "excluded_linear_path",
    ["gather_output", "use_custom_cublas_mm", "use_cute_dsl_bf16_gemm"],
)
def test_mlp_gelu_tanh_excluded_linear_path_uses_unfused_path(
    excluded_linear_path: str,
) -> None:
    """Linear post-processing and alternate GEMM backends keep their dispatch."""
    from tensorrt_llm._torch.modules.mlp import MLP
    from tensorrt_llm._torch.utils import gelu_tanh

    mlp = MLP(
        hidden_size=64,
        intermediate_size=128,
        bias=True,
        activation=gelu_tanh,
        dtype=torch.bfloat16,
        reduce_output=False,
    )
    setattr(mlp.up_proj, excluded_linear_path, True)

    x = torch.randn(2, 4, 64, dtype=torch.bfloat16, device="cuda")
    x_up = torch.randn(2, 4, 128, dtype=torch.bfloat16, device="cuda")
    x_down = torch.randn_like(x)
    with (
        torch.no_grad(),
        mock.patch.object(
            mlp,
            "_fused_up_proj_gelu",
            side_effect=AssertionError("fusion bypassed Linear dispatch"),
        ),
        mock.patch.object(mlp.up_proj, "forward", return_value=x_up) as up_forward,
        mock.patch.object(mlp.down_proj, "forward", return_value=x_down),
    ):
        output = mlp(x)

    up_forward.assert_called_once_with(x)
    assert output is x_down


@pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(torch, "_addmm_activation"),
    reason="requires CUDA torch._addmm_activation",
)
def test_mlp_gelu_tanh_eligible_path_uses_fused_epilogue() -> None:
    """An eligible bf16 inference MLP engages the fused epilogue and stays
    close to the unfused reference."""
    from tensorrt_llm._torch.modules.mlp import MLP
    from tensorrt_llm._torch.utils import gelu_tanh

    mlp = MLP(
        hidden_size=64,
        intermediate_size=128,
        bias=True,
        activation=gelu_tanh,
        dtype=torch.bfloat16,
        reduce_output=False,
    ).cuda()
    with torch.no_grad():
        for parameter in mlp.parameters():
            parameter.normal_(std=0.02)

    x = torch.randn(2, 4, 64, dtype=torch.bfloat16, device="cuda")
    with (
        torch.no_grad(),
        mock.patch.object(mlp, "_fused_up_proj_gelu", wraps=mlp._fused_up_proj_gelu) as fused,
    ):
        fused_out = mlp(x)
    fused.assert_called_once_with(x)

    with (
        torch.no_grad(),
        mock.patch.object(mlp, "_unquantized_gelu_fusion_eligible", return_value=False),
    ):
        unfused_out = mlp(x)

    assert fused_out.shape == unfused_out.shape
    torch.testing.assert_close(fused_out.float(), unfused_out.float(), atol=2e-2, rtol=2e-2)


def test_mlp_nvfp4_gelu_gather_output_is_ineligible() -> None:
    """The direct NVFP4 GELU kernels must not bypass column all-gather."""
    from tensorrt_llm._torch.modules.mlp import MLP
    from tensorrt_llm._torch.utils import gelu_tanh

    mlp = MLP(
        hidden_size=64,
        intermediate_size=128,
        bias=True,
        activation=gelu_tanh,
        dtype=torch.bfloat16,
        reduce_output=False,
    )
    up = torch.nn.Identity()
    up.gather_output = True
    up.has_nvfp4_activation_quantization = True
    mlp.up_proj = up
    down = torch.nn.Identity()
    down.has_nvfp4_activation_quantization = True
    down.force_dynamic_quantization = False
    down.input_scale = torch.ones(1)
    down.pre_quant_scale = None
    mlp.down_proj = down

    with (
        mock.patch("tensorrt_llm._torch.modules.mlp.get_sm_version", return_value=100),
        mock.patch.object(
            torch.ops.trtllm,
            "cute_dsl_nvfp4_dense_gemm_gelu_blackwell",
            object(),
            create=True,
        ),
        mock.patch.object(
            torch.ops.trtllm,
            "cute_dsl_nvfp4_dense_gemm_gelu_fp4out_blackwell",
            object(),
            create=True,
        ),
    ):
        assert mlp._nvfp4_gelu_fusion_eligibility() == (False, False, False)


@pytest.mark.parametrize(
    "sm_version,has_nvfp4,static_input,expected",
    [
        (100, True, True, True),
        (103, True, True, True),
        (90, True, True, False),
        (100, False, True, False),
        (100, True, False, False),
    ],
)
def test_mlp_nvfp4_gelu_compiler_disabled_activation_eligibility(
    sm_version: int,
    has_nvfp4: bool,
    static_input: bool,
    expected: bool,
) -> None:
    """The guarded fallback fuses only eligible static NVFP4 projections."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modules.mlp import is_nvfp4_gemm_gelu_fusion_eligible
    from tensorrt_llm._torch.utils import gelu_tanh

    activation = torch.compiler.disable(gelu_tanh)
    up_proj = SimpleNamespace(
        gather_output=False,
        has_nvfp4_activation_quantization=has_nvfp4,
        force_dynamic_quantization=not static_input,
        input_scale=torch.ones(1) if static_input else None,
        pre_quant_scale=None,
    )
    with (
        mock.patch("tensorrt_llm._torch.modules.mlp.get_sm_version", return_value=sm_version),
        mock.patch.object(
            torch.ops.trtllm,
            "cute_dsl_nvfp4_dense_gemm_gelu_blackwell",
            object(),
            create=True,
        ),
    ):
        assert is_nvfp4_gemm_gelu_fusion_eligible(up_proj, activation) is expected

    assert getattr(activation, "_torchdynamo_disable", False)
    assert activation.__wrapped__ is gelu_tanh


def _quantize_nvfp4(x_bf16: torch.Tensor):
    """Quantize [., K] bf16 -> (fp4 packed, swizzled SF, global_sf scalar)."""
    global_sf = x_bf16.abs().max().float() / (FP8_E4M3_MAX * FP4_E2M1_MAX)
    fp4, sf = torch.ops.trtllm.fp4_quantize(x_bf16, 1.0 / global_sf, SF_VEC, False, True)
    return fp4, sf, global_sf


def _gemm_ref(a, b, a_sf, b_sf, alpha):
    """alpha * (A @ B.T) in fp4 precision (bf16 out), full N."""
    return torch.ops.trtllm.nvfp4_gemm(
        a.view(torch.uint8), b.view(torch.uint8), a_sf, b_sf, alpha, torch.bfloat16
    ).float()


def _nibble_match(c, ref_fp4, *, worst_column=False):
    """Fraction of fp4 nibbles within +/-1 (two nibbles per uint8 byte)."""
    c_u8 = c.view(torch.uint8).int()
    r_u8 = ref_fp4.view(torch.uint8).reshape_as(c_u8).int()
    lo = ((c_u8 & 0xF) - (r_u8 & 0xF)).abs()
    hi = ((c_u8 >> 4) - (r_u8 >> 4)).abs()
    if worst_column:
        # Each nibble position is a separate output column. An overall average
        # can hide corruption confined to the overlapping accumulator columns.
        lo_min = (lo <= 1).float().mean(dim=0).amin()
        hi_min = (hi <= 1).float().mean(dim=0).amin()
        return torch.minimum(lo_min, hi_min).item()
    return ((lo <= 1).sum().item() + (hi <= 1).sum().item()) / (c_u8.numel() * 2)


def _sf_match(c_sf, ref_sf, m, n, *, worst_column=False):
    """Fraction of scale factors within +/-1 on the valid (first m) rows."""
    c_un = unswizzle_sf(c_sf.view(-1), pad_up(m, 128), n)[:m, :].view(torch.uint8)
    r_un = unswizzle_sf(ref_sf.view(-1), pad_up(m, 128), n)[:m, :].view(torch.uint8)
    matches = (c_un.int() - r_un.int()).abs() <= 1
    if worst_column:
        return matches.float().mean(dim=0).amin().item()
    return matches.sum().item() / matches.numel()


# ---------------------------------------------------------------------------
# GELU (non-gated, optional bias)
# ---------------------------------------------------------------------------
@skip_pre_blackwell
@skip_rubin
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("m, k, n", [(64, 256, 512), (128, 256, 512), (256, 512, 2048)])
def test_dense_gemm_gelu_bf16out(m: int, k: int, n: int, use_bias: bool):
    """bf16-out fused up-GEMM + bias + GELU(tanh). m=64 < _FP4OUT_MIN_M (fallback)."""
    torch.manual_seed(0)
    a_bf16 = torch.randint(-5, 5, (m, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    b_bf16 = torch.randint(-5, 5, (n, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    a, a_sf, a_gsf = _quantize_nvfp4(a_bf16)
    b, b_sf, b_gsf = _quantize_nvfp4(b_bf16)
    alpha = (a_gsf * b_gsf).view(1)
    bias = (torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1) if use_bias else None

    gemm = _gemm_ref(a, b, a_sf, b_sf, alpha)
    ref = F.gelu(gemm + (bias.float() if bias is not None else 0.0), approximate="tanh")

    c = torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_gelu_blackwell(
        a, b, a_sf, b_sf, alpha, torch.bfloat16, bias
    )[..., :n]

    assert c.shape == (m, n) and c.dtype == torch.bfloat16
    ratio = torch.isclose(c.float(), ref, rtol=0.1, atol=0.05).float().mean().item()
    assert ratio > 0.90, f"bf16-out GELU match {ratio * 100:.2f}% < 90%"


@skip_pre_blackwell
@skip_rubin
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("m, k, n", [(128, 256, 512), (256, 512, 2048)])
def test_dense_gemm_gelu_fp4out(m: int, k: int, n: int, use_bias: bool):
    """fp4-out fused up-GEMM + bias + GELU(tanh) + NVFP4 quant (m >= _FP4OUT_MIN_M)."""
    torch.manual_seed(0)
    a_bf16 = torch.randint(-5, 5, (m, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    b_bf16 = torch.randint(-5, 5, (n, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    a, a_sf, a_gsf = _quantize_nvfp4(a_bf16)
    b, b_sf, b_gsf = _quantize_nvfp4(b_bf16)
    alpha = (a_gsf * b_gsf).view(1)
    bias = (torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1) if use_bias else None

    gemm = _gemm_ref(a, b, a_sf, b_sf, alpha)
    ref = F.gelu(gemm + (bias.float() if bias is not None else 0.0), approximate="tanh").to(
        torch.bfloat16
    )
    norm_const = (1.0 / (ref.abs().max().float() / (FP8_E4M3_MAX * FP4_E2M1_MAX))).view(1)
    ref_fp4, ref_sf = torch.ops.trtllm.fp4_quantize(ref, norm_const, SF_VEC, False, True)

    c, c_sf = torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_gelu_fp4out_blackwell(
        a, b, a_sf, b_sf, alpha, norm_const, bias
    )

    assert c.shape == (m, n // 2)
    assert _nibble_match(c, ref_fp4) > 0.95, "fp4-out GELU nibble match < 95%"
    assert _sf_match(c_sf, ref_sf, m, n) > 0.95, "fp4-out GELU SF match < 95%"


# ---------------------------------------------------------------------------
# SwiGLU (gated, bias-free). Weight is [2*inter, k] (linear||gate); the kernel
# takes it gate/up-interleaved at group 64 (as GatedMLP stores it), the
# reference uses the non-interleaved layout and chunks it.
# ---------------------------------------------------------------------------
def _swiglu_weight(inter: int, k: int):
    """Build [2*inter, k] NVFP4 weight; return (non-interleaved, interleaved) forms."""
    w = torch.randint(-5, 5, (2 * inter, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    b, b_sf, b_gsf = _quantize_nvfp4(w)
    n2 = 2 * inter
    b_il = interleave_linear_and_gate(b.view(torch.uint8), group_size=64, dim=0).view(b.dtype)
    b_sf_un = unswizzle_sf(b_sf, n2, k)
    b_sf_il = swizzle_sf(interleave_linear_and_gate(b_sf_un, group_size=64, dim=0), n2, k)
    return b, b_sf, b_il, b_sf_il, b_gsf


def _swiglu_ref(a, b, a_sf, b_sf, alpha):
    """up * silu(gate) over alpha*(A@B.T); [linear, gate] = chunk(gemm, 2)."""
    gemm = _gemm_ref(a, b, a_sf, b_sf, alpha)
    up, gate = gemm.chunk(2, dim=-1)
    return up * F.silu(gate)


@skip_pre_blackwell
@skip_rubin
@pytest.mark.parametrize("m, k, inter", [(64, 256, 512), (128, 256, 512), (256, 512, 1024)])
def test_dense_gemm_swiglu_bf16out(m: int, k: int, inter: int):
    """bf16-out fused gate-up GEMM + SwiGLU. m=64 < _FP4OUT_MIN_M (fallback)."""
    torch.manual_seed(0)
    a_bf16 = torch.randint(-5, 5, (m, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    a, a_sf, a_gsf = _quantize_nvfp4(a_bf16)
    b, b_sf, b_il, b_sf_il, b_gsf = _swiglu_weight(inter, k)
    alpha = (a_gsf * b_gsf).view(1)

    ref = _swiglu_ref(a, b, a_sf, b_sf, alpha)

    c = torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_swiglu_blackwell(
        a, b_il, a_sf, b_sf_il, alpha, torch.bfloat16
    )[..., :inter]

    assert c.shape == (m, inter) and c.dtype == torch.bfloat16
    ratio = torch.isclose(c.float(), ref, rtol=0.1, atol=0.05).float().mean().item()
    assert ratio > 0.90, f"bf16-out SwiGLU match {ratio * 100:.2f}% < 90%"


@skip_pre_blackwell
@skip_rubin
@pytest.mark.parametrize("m, k, inter", [(128, 256, 512), (256, 512, 1024)])
def test_dense_gemm_swiglu_fp4out(m: int, k: int, inter: int):
    """fp4-out fused gate-up GEMM + SwiGLU + NVFP4 quant (m >= _FP4OUT_MIN_M)."""
    torch.manual_seed(0)
    a_bf16 = torch.randint(-5, 5, (m, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    a, a_sf, a_gsf = _quantize_nvfp4(a_bf16)
    b, b_sf, b_il, b_sf_il, b_gsf = _swiglu_weight(inter, k)
    alpha = (a_gsf * b_gsf).view(1)

    ref = _swiglu_ref(a, b, a_sf, b_sf, alpha).to(torch.bfloat16)
    norm_const = (1.0 / (ref.abs().max().float() / (FP8_E4M3_MAX * FP4_E2M1_MAX))).view(1)
    ref_fp4, ref_sf = torch.ops.trtllm.fp4_quantize(ref, norm_const, SF_VEC, False, True)

    c, c_sf = torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_swiglu_fp4out_blackwell(
        a, b_il, a_sf, b_sf_il, alpha, norm_const
    )

    assert c.shape == (m, inter // 2)
    assert _nibble_match(c, ref_fp4) > 0.95, "fp4-out SwiGLU nibble match < 95%"
    assert _sf_match(c_sf, ref_sf, m, inter) > 0.95, "fp4-out SwiGLU SF match < 95%"


def _mma_n256_tactics(runner, inputs):
    """The runner's valid tactics with a 256-wide MMA N tile, one per tile shape."""
    tactics = {}
    for tactic in runner.get_valid_tactics(inputs, profile=None):
        mma_tiler_mn, _, use_prefetch = tactic
        if mma_tiler_mn[1] == 256 and not use_prefetch:
            tactics.setdefault(mma_tiler_mn, tactic)
    assert tactics, "no valid tactic with a 256-wide MMA N tile"
    return list(tactics.values())


# A 256-wide MMA N tile overlaps the two TMEM accumulator buffers
# (overlapping_accum): every other tile walks its epilogue subtiles in reverse
# and releases the accumulator early. The ops' default tactic uses a 128-wide
# N tile, so these tests force N=256 and use shapes with more tiles than SMs,
# so that each persistent CTA also runs reversed tiles.
@skip_pre_blackwell
@skip_rubin
@pytest.mark.parametrize("m, k, inter", [(4096, 512, 8192)])
def test_dense_gemm_swiglu_fp4out_mma_n256(m: int, k: int, inter: int):
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        CuteDSLNVFP4SwigluFP4OutBlackwellRunner,
    )

    torch.manual_seed(0)
    a_bf16 = torch.randint(-5, 5, (m, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    a, a_sf, a_gsf = _quantize_nvfp4(a_bf16)
    b, b_sf, b_il, b_sf_il, b_gsf = _swiglu_weight(inter, k)
    alpha = (a_gsf * b_gsf).view(1)

    ref = _swiglu_ref(a, b, a_sf, b_sf, alpha).to(torch.bfloat16)
    norm_const = (1.0 / (ref.abs().max().float() / (FP8_E4M3_MAX * FP4_E2M1_MAX))).view(1)
    ref_fp4, ref_sf = torch.ops.trtllm.fp4_quantize(ref, norm_const, SF_VEC, False, True)

    runner = CuteDSLNVFP4SwigluFP4OutBlackwellRunner()
    inputs = [a, b_il, a_sf, b_sf_il, alpha, norm_const]
    for tactic in _mma_n256_tactics(runner, inputs):
        c, c_sf = runner.forward(inputs, tactic=tactic)
        assert c.shape == (m, inter // 2)
        nibble_match = _nibble_match(c, ref_fp4, worst_column=True)
        sf_match = _sf_match(c_sf, ref_sf, m, inter, worst_column=True)
        assert nibble_match > 0.95, f"{tactic}: worst SwiGLU nibble column {nibble_match:.2%}"
        assert sf_match > 0.95, f"{tactic}: worst SwiGLU SF column {sf_match:.2%}"


@skip_pre_blackwell
@skip_rubin
@pytest.mark.parametrize("m, k, n", [(4096, 512, 8192)])
def test_dense_gemm_gelu_fp4out_mma_n256(m: int, k: int, n: int):
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        CuteDSLNVFP4GeluFP4OutBlackwellRunner,
    )

    torch.manual_seed(0)
    a_bf16 = torch.randint(-5, 5, (m, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    b_bf16 = torch.randint(-5, 5, (n, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    a, a_sf, a_gsf = _quantize_nvfp4(a_bf16)
    b, b_sf, b_gsf = _quantize_nvfp4(b_bf16)
    alpha = (a_gsf * b_gsf).view(1)

    ref = F.gelu(_gemm_ref(a, b, a_sf, b_sf, alpha), approximate="tanh").to(torch.bfloat16)
    norm_const = (1.0 / (ref.abs().max().float() / (FP8_E4M3_MAX * FP4_E2M1_MAX))).view(1)
    ref_fp4, ref_sf = torch.ops.trtllm.fp4_quantize(ref, norm_const, SF_VEC, False, True)

    runner = CuteDSLNVFP4GeluFP4OutBlackwellRunner()
    inputs = [a, b, a_sf, b_sf, alpha, norm_const]
    for tactic in _mma_n256_tactics(runner, inputs):
        c, c_sf = runner.forward(inputs, tactic=tactic)
        assert c.shape == (m, n // 2)
        nibble_match = _nibble_match(c, ref_fp4, worst_column=True)
        sf_match = _sf_match(c_sf, ref_sf, m, n, worst_column=True)
        assert nibble_match > 0.95, f"{tactic}: worst GELU nibble column {nibble_match:.2%}"
        assert sf_match > 0.95, f"{tactic}: worst GELU SF column {sf_match:.2%}"


# ---------------------------------------------------------------------------
# fp4-out fallback / switching condition (module-level dispatch in MLP.forward).
# fp4-out is selected only when m >= _FP4OUT_MIN_M; below it the (still-fused)
# bf16-out path is used (the kernel's SFC epilogue is unsafe on a partial tile).
# This is HW-independent (no kernel is launched), so it is not Blackwell-gated.
# ---------------------------------------------------------------------------
def test_mlp_fp4out_min_m_switch():
    """MLP.forward picks fp4-out only at m >= _FP4OUT_MIN_M, else bf16-out fallback."""
    import types

    from tensorrt_llm._torch.modules.mlp import MLP
    from tensorrt_llm._torch.utils import gelu_tanh

    mlp = MLP(hidden_size=64, intermediate_size=128, bias=True, activation=gelu_tanh)
    # forward() reaches the fp4-out vs bf16-out switch only when the static
    # eligibility flags AND a runtime NVFP4 quant_method (exposing _input_prepare)
    # are present on up/down. Force all of that here; _fused_gelu is stubbed, so no
    # kernel runs and the test stays HW-independent (hence no skip_pre_blackwell).
    fake_qm = types.SimpleNamespace(_input_prepare=lambda *a, **k: None)
    mlp._use_fused_gelu = True
    mlp._use_fused_gelu_fp4out = True
    up = torch.nn.Identity()
    up.quant_method = fake_qm
    up.has_nvfp4_activation_quantization = True
    mlp.up_proj = up
    down = torch.nn.Identity()  # skip the real down GEMM
    down.quant_method = fake_qm
    down.has_nvfp4_activation_quantization = True
    down.force_dynamic_quantization = False
    down.input_scale = torch.ones(1)
    down.pre_quant_scale = None
    mlp.down_proj = down
    seen = {}

    def _spy(x, fp4_out=False):
        seen["fp4_out"] = fp4_out
        return torch.zeros(MLP._token_count(x), mlp.intermediate_size)

    mlp._fused_gelu = _spy

    assert MLP._FP4OUT_MIN_M == 128
    for m, expected in [(64, False), (127, False), (128, True), (256, True)]:
        mlp.forward(torch.randn(m, 64))
        assert seen["fp4_out"] == expected, (
            f"m={m}: expected fp4_out={expected}, got {seen['fp4_out']}"
        )


@pytest.mark.parametrize(
    "sm_version, partitioned, expected",
    [
        (100, False, True),
        (103, False, True),
        (100, True, False),
        (107, False, False),
    ],
)
def test_nvfp4_swiglu_blackwell_capability(monkeypatch, sm_version, partitioned, expected):
    """SM107 and locality domain shards must keep gate/up weights in the Rubin layout."""
    import types

    from tensorrt_llm._torch.modules import linear as linear_module
    from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
    from tensorrt_llm._torch.modules.linear import Linear

    layer = Linear.__new__(Linear)
    torch.nn.Module.__init__(layer)
    layer.use_cute_dsl_blockscaling_mm = True
    layer.use_cute_dsl_nvfp4_swiglu_blackwell = True
    layer.has_bias = False
    layer.partition_plan = types.SimpleNamespace(enabled=partitioned)
    layer._weights_created = True
    layer.quant_method = types.SimpleNamespace(quantizes_nvfp4_activations=True)
    layer.quant_config = types.SimpleNamespace(
        layer_quant_mode=types.SimpleNamespace(has_nvfp4=lambda: True),
    )

    monkeypatch.setattr(linear_module, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(linear_module, "get_sm_version", lambda: sm_version)

    mlp = GatedMLP.__new__(GatedMLP)
    torch.nn.Module.__init__(mlp)
    mlp.split_gate_up = False
    mlp.gate_up_proj = layer
    mlp.activation = F.silu
    mlp.swiglu_alpha = None
    mlp.swiglu_beta = None

    assert layer.can_use_cute_dsl_nvfp4_swiglu_blackwell() is expected
    assert mlp._can_fuse_gate_up_swiglu() is expected


# ---------------------------------------------------------------------------
# The fused MLP flattens a rank-3 Fp4QuantizedTensor to 2D before the (2D-only)
# GEMM. A fused rmsnorm hands it [B, S, D/2]; the path previously flattened only
# plain tensors, tripping `assert inputs[0].dim() == 2`.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["gelu", "swiglu"])
def test_fused_act_flattens_3d_fp4_input(kind):
    """Fused NVFP4 MLP flattens a rank-3 Fp4QuantizedTensor to 2D before the GEMM."""
    import types

    from tensorrt_llm._torch.utils import Fp4QuantizedTensor, gelu_tanh

    B, S, K = 2, 8, 64
    if kind == "gelu":
        from tensorrt_llm._torch.modules.mlp import MLP

        mod = MLP(hidden_size=K, intermediate_size=128, bias=False, activation=gelu_tanh)
        proj = mod.up_proj
        run = lambda x: mod._fused_gelu(x)  # noqa: E731
    else:
        from tensorrt_llm._torch.modules.gated_mlp import GatedMLP

        mod = GatedMLP(hidden_size=K, intermediate_size=128, bias=False)
        proj = mod.gate_up_proj
        run = lambda x: mod._fused_gate_up_swiglu(x)  # noqa: E731

    captured = {}

    class _Stop(Exception):
        pass

    def fake_input_prepare(module, x):
        captured["dim"] = x.fp4_tensor.dim() if isinstance(x, Fp4QuantizedTensor) else x.dim()
        captured["shape"] = (
            tuple(x.fp4_tensor.shape) if isinstance(x, Fp4QuantizedTensor) else tuple(x.shape)
        )
        raise _Stop  # short-circuit before the real (HW-only) GEMM

    proj.quant_method = types.SimpleNamespace(_input_prepare=fake_input_prepare)

    fp4_3d = Fp4QuantizedTensor(
        fp4_tensor=torch.zeros(B, S, K // 2, dtype=torch.uint8),
        scaling_factor=torch.zeros(B * S, K // 16, dtype=torch.uint8),
    )
    with pytest.raises(_Stop):
        run(fp4_3d)

    assert captured["dim"] == 2, (
        f"{kind}: rank-3 Fp4QuantizedTensor not flattened before the GEMM "
        f"(kernel would see rank {captured['dim']})"
    )
    assert captured["shape"] == (B * S, K // 2)


@skip_pre_blackwell
@skip_rubin
@pytest.mark.parametrize("all_zeros", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("m, k, n", [(128, 256, 512), (129, 256, 512), (256, 512, 2048)])
def test_dense_gemm_gelu_deferred_fp4out(
    m: int, k: int, n: int, use_bias: bool, all_zeros: bool
) -> None:
    """deferred fp4-out fused up-GEMM + bias + GELU(tanh) with nvfp4_sfc_finalize."""
    torch.manual_seed(0)
    a_bf16 = torch.randint(-5, 5, (m, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    b_bf16 = torch.randint(-5, 5, (n, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    a, a_sf, a_gsf = _quantize_nvfp4(a_bf16)
    b, b_sf, b_gsf = _quantize_nvfp4(b_bf16)
    alpha = (a_gsf * b_gsf).view(1)
    bias = (torch.randn(n, dtype=torch.bfloat16, device="cuda") * 0.1) if use_bias else None

    if all_zeros:
        # Zero the packed activation after quantizing at a finite input scale.
        a.zero_()
        if bias is not None:
            bias.zero_()

    c, raw_sf = torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_gelu_deferred_fp4out_blackwell(
        a, b, a_sf, b_sf, alpha, bias
    )
    assert c.shape == (m, n // 2)
    assert raw_sf.shape == (m, n // 16)

    sf, s, max_raw = torch.ops.trtllm.nvfp4_sfc_finalize(raw_sf)
    reciprocal_scale = max_raw / 448.0
    assert sf.numel() == pad_up(m, 128) * pad_up(n // 16, 4)
    assert torch.isfinite(reciprocal_scale).all()
    assert torch.isfinite(s).all()

    if all_zeros:
        # The zero-gmax branch must emit zero payload and finite zero scales.
        for output in (c, raw_sf, sf, s, max_raw, reciprocal_scale):
            assert torch.count_nonzero(output) == 0
        return

    # Compare with static reference at the matching dynamic scale
    gemm = _gemm_ref(a, b, a_sf, b_sf, alpha)
    ref = F.gelu(gemm + (bias.float() if bias is not None else 0.0), approximate="tanh").to(
        torch.bfloat16
    )
    norm_const = (1.0 / (ref.abs().max().float() / (FP8_E4M3_MAX * FP4_E2M1_MAX))).view(1)
    ref_fp4, ref_sf = torch.ops.trtllm.fp4_quantize(ref, norm_const, SF_VEC, False, True)

    assert _nibble_match(c, ref_fp4) > 0.95, "deferred fp4-out GELU nibble match < 95%"
    assert _sf_match(sf, ref_sf, m, n) > 0.95, "deferred fp4-out GELU SF match < 95%"

    if m % 128:
        # Check the partial tile separately: a missed final row could otherwise
        # pass the aggregate 95% threshold across all 129 rows.
        assert _nibble_match(c[-1:], ref_fp4[-1:]) > 0.95
        sf_rows = unswizzle_sf(sf.view(-1), pad_up(m, 128), n).view(torch.uint8)
        ref_sf_rows = unswizzle_sf(ref_sf.view(-1), pad_up(m, 128), n).view(torch.uint8)
        tail_match = (sf_rows[m - 1].int() - ref_sf_rows[m - 1].int()).abs() <= 1
        assert tail_match.float().mean().item() > 0.95
        assert torch.count_nonzero(sf_rows[m:]) == 0


def test_mlp_deferred_fp4out_min_m_switch():
    """MLP.forward picks deferred_fp4_out only at m >= _FP4OUT_MIN_M when down_proj is dynamic."""
    import types

    from tensorrt_llm._torch.modules.mlp import MLP
    from tensorrt_llm._torch.utils import gelu_tanh

    mlp = MLP(hidden_size=64, intermediate_size=128, bias=True, activation=gelu_tanh)
    fake_qm = types.SimpleNamespace(_input_prepare=lambda *a, **k: None)
    mlp._use_fused_gelu = True
    mlp._use_fused_gelu_fp4out = False
    mlp._use_fused_gelu_deferred_fp4out = True
    up = torch.nn.Identity()
    up.quant_method = fake_qm
    up.has_nvfp4_activation_quantization = True
    mlp.up_proj = up

    down = torch.nn.Identity()
    down.quant_method = fake_qm
    down.has_nvfp4_activation_quantization = True
    down.force_dynamic_quantization = True
    down.input_scale = torch.ones(1)
    down.pre_quant_scale = None
    down.weight_scale_2 = torch.ones(1)
    mlp.down_proj = down

    seen = {}

    def _spy(x, fp4_out=False, deferred_fp4_out=False):
        seen["deferred_fp4_out"] = deferred_fp4_out
        return torch.zeros(MLP._token_count(x), mlp.intermediate_size)

    mlp._fused_gelu = _spy

    assert MLP._FP4OUT_MIN_M == 128
    for m, expected in [(64, False), (127, False), (128, True), (256, True)]:
        mlp.forward(torch.randn(m, 64))
        assert seen["deferred_fp4_out"] == expected, (
            f"m={m}: expected deferred_fp4_out={expected}, got {seen['deferred_fp4_out']}"
        )

    # Fallback case 1: Static down_proj (not eligible for dynamic deferred scaling)
    down_static = torch.nn.Identity()
    down_static.quant_method = fake_qm
    down_static.has_nvfp4_activation_quantization = True
    down_static.input_scale = torch.tensor(1.0)
    down_static.force_dynamic_quantization = False
    down_static.pre_quant_scale = None
    down_static.weight_scale_2 = torch.ones(1)
    mlp.down_proj = down_static
    seen["deferred_fp4_out"] = None
    mlp.forward(torch.randn(256, 64))
    assert seen["deferred_fp4_out"] is False

    # Fallback case 2: Dynamic down_proj lacking quant_method._input_prepare
    down_no_prep = torch.nn.Identity()
    down_no_prep.quant_method = types.SimpleNamespace()
    down_no_prep.has_nvfp4_activation_quantization = True
    down_no_prep.force_dynamic_quantization = True
    down_no_prep.input_scale = torch.ones(1)
    down_no_prep.pre_quant_scale = None
    down_no_prep.weight_scale_2 = torch.ones(1)
    mlp.down_proj = down_no_prep
    seen["deferred_fp4_out"] = None
    mlp.forward(torch.randn(256, 64))
    assert seen["deferred_fp4_out"] is False


def test_nvfp4_linear_reciprocal_scale_alpha():
    """NVFP4LinearMethod._input_prepare computes alpha = reciprocal_scale * weight_scale_2."""
    from tensorrt_llm._torch.modules.linear import Linear, NVFP4LinearMethod
    from tensorrt_llm._torch.utils import Fp4QuantizedTensor

    linear = Linear.__new__(Linear)
    linear.pre_quant_scale = None
    linear.force_dynamic_quantization = True
    linear.weight_scale_2 = torch.tensor(0.5)

    qm = NVFP4LinearMethod()
    recip = torch.tensor(0.25)
    fp4_in = Fp4QuantizedTensor(
        fp4_tensor=torch.zeros(4, 32, dtype=torch.uint8),
        scaling_factor=torch.zeros(4, 4, dtype=torch.uint8),
        reciprocal_scale=recip,
    )

    act_fp4, act_sf, alpha = qm._input_prepare(linear, fp4_in)
    assert act_fp4 is fp4_in.fp4_tensor
    assert act_sf is fp4_in.scaling_factor
    assert torch.isclose(alpha, torch.tensor(0.125))


def test_nvfp4_linear_apply_preserves_3d_deferred_metadata() -> None:
    """Flattening in apply preserves deferred metadata and derives the GEMM alpha."""
    from tensorrt_llm._torch.modules.linear import Linear, NVFP4LinearMethod
    from tensorrt_llm._torch.utils import Fp4QuantizedTensor

    linear = Linear.__new__(Linear)
    torch.nn.Module.__init__(linear)
    linear.pre_quant_scale = None
    linear.force_dynamic_quantization = True
    linear.weight_scale_2 = torch.tensor(0.5)
    linear.nvfp4_allowed_backends = []
    linear.all_reduce = None
    linear.mapping = None
    linear.out_features = 7
    linear.dtype = torch.bfloat16
    linear.weight = torch.zeros(7, 32, dtype=torch.uint8)
    linear.weight_scale = torch.zeros(512, dtype=torch.uint8)

    qm = NVFP4LinearMethod()
    fp4_in = Fp4QuantizedTensor(
        fp4_tensor=torch.zeros(2, 3, 32, dtype=torch.uint8),
        scaling_factor=torch.zeros(512, dtype=torch.uint8),
        unquantized_hidden_states=torch.zeros(2, 3, 64, dtype=torch.bfloat16),
        reciprocal_scale=torch.tensor(0.25),
    )
    gemm_output = torch.arange(6 * 7, dtype=torch.float32).reshape(6, 7).to(linear.dtype)

    with (
        mock.patch.object(qm, "_input_prepare", wraps=qm._input_prepare) as prepare,
        mock.patch.object(torch.ops.trtllm, "nvfp4_gemm", return_value=gemm_output) as gemm,
    ):
        output = qm.apply(linear, fp4_in, bias=None)

    prepare.assert_called_once()
    flattened = prepare.call_args.args[1]
    assert flattened.fp4_tensor.shape == (6, 32)
    assert flattened.scaling_factor is fp4_in.scaling_factor
    assert flattened.is_sf_swizzled is fp4_in.is_sf_swizzled
    assert flattened.unquantized_hidden_states is fp4_in.unquantized_hidden_states
    assert flattened.reciprocal_scale is fp4_in.reciprocal_scale
    gemm.assert_called_once()
    act_fp4, _, act_sf, _, alpha, dtype = gemm.call_args.args
    assert act_fp4 is flattened.fp4_tensor
    assert act_sf is fp4_in.scaling_factor
    torch.testing.assert_close(alpha, torch.tensor(0.125))
    assert dtype == linear.dtype
    torch.testing.assert_close(output, gemm_output.reshape(2, 3, 7))


@skip_pre_blackwell
@skip_rubin
def test_sfc_finalize_all_zeros():
    """All-zero raw scales must produce finite, zero-valued scale metadata (no NaN/Inf)."""
    if not hasattr(torch.ops.trtllm, "nvfp4_sfc_finalize"):
        pytest.skip("op nvfp4_sfc_finalize not loaded")

    raw = torch.zeros(128, 8, dtype=torch.float32, device="cuda")
    sf, s, max_raw = torch.ops.trtllm.nvfp4_sfc_finalize(raw)

    assert torch.isfinite(s), f"s must be finite for all-zero raw, got {s}"
    assert torch.isfinite(max_raw), f"max_raw must be finite, got {max_raw}"
    assert s == 0.0
    assert max_raw == 0.0
    # The consumer GEMM's reciprocal_scale collapses to zero, not NaN/Inf.
    assert (max_raw / FP8_E4M3_MAX) == 0.0
    assert (sf == 0).all()


@skip_pre_blackwell
@skip_rubin
@pytest.mark.parametrize("all_zeros", [False, True])
def test_sfc_finalize_cuda_graph(all_zeros: bool) -> None:
    """Capture and replay finalization with changing zero/nonzero raw scales."""
    if not hasattr(torch.ops.trtllm, "nvfp4_sfc_finalize"):
        pytest.skip("op nvfp4_sfc_finalize not loaded")

    torch.manual_seed(0)
    raw = torch.rand(129, 9, dtype=torch.float32, device="cuda")
    if all_zeros:
        raw.zero_()

    # Warm up the custom op and Triton kernel before capture.
    torch.ops.trtllm.nvfp4_sfc_finalize(raw)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = torch.ops.trtllm.nvfp4_sfc_finalize(raw)

    for zero_input in (all_zeros, not all_zeros):
        if zero_input:
            raw.zero_()
        else:
            raw.uniform_()
        expected = torch.ops.trtllm.nvfp4_sfc_finalize(raw)
        graph.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(captured, expected, rtol=0, atol=0)
        assert torch.isfinite(captured[1])
        assert torch.isfinite(captured[2])
        if zero_input:
            assert all(torch.count_nonzero(output) == 0 for output in captured)


@skip_pre_blackwell
@skip_rubin
def test_sfc_finalize_rejects_invalid_raw():
    """nvfp4_sfc_finalize rejects non-2D, non-fp32, non-CUDA and non-row-major raw scales."""
    if not hasattr(torch.ops.trtllm, "nvfp4_sfc_finalize"):
        pytest.skip("op nvfp4_sfc_finalize not loaded")

    with pytest.raises(ValueError, match="2D"):
        torch.ops.trtllm.nvfp4_sfc_finalize(
            torch.zeros(2, 128, 8, dtype=torch.float32, device="cuda")
        )

    with pytest.raises(ValueError, match="fp32"):
        torch.ops.trtllm.nvfp4_sfc_finalize(
            torch.zeros(128, 8, dtype=torch.bfloat16, device="cuda")
        )

    with pytest.raises(ValueError, match="CUDA"):
        torch.ops.trtllm.nvfp4_sfc_finalize(torch.zeros(128, 8, dtype=torch.float32))

    # Row-major but padded: stride(0) exceeds the row width, so the kernel's
    # flat [M, K/16] indexing would read the wrong elements.
    padded = torch.zeros(128, 16, dtype=torch.float32, device="cuda")[:, :8]
    assert padded.stride() == (16, 1)
    with pytest.raises(ValueError, match="row-major contiguous"):
        torch.ops.trtllm.nvfp4_sfc_finalize(padded)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")
@pytest.mark.parametrize("shape", [(0, 8), (128, 0), (0, 0)])
def test_sfc_finalize_rejects_empty_raw(shape: tuple[int, int]) -> None:
    """Eager finalization rejects either zero-sized dimension before reduction."""
    raw = torch.empty(shape, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="dimensions must be non-zero"):
        torch.ops.trtllm.nvfp4_sfc_finalize(raw)


@pytest.mark.parametrize("shape", [(0, 8), (128, 0), (0, 0)])
def test_sfc_finalize_fake_rejects_empty_raw(shape: tuple[int, int]) -> None:
    """Fake finalization enforces the same non-empty shape contract as eager."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        raw = torch.empty(shape, dtype=torch.float32, device="cuda")
        with pytest.raises(ValueError, match="dimensions must be non-zero"):
            torch.ops.trtllm.nvfp4_sfc_finalize(raw)


def test_cute_dsl_nvfp4_dense_gemm_gelu_deferred_fp4out_fake():
    """Test fake tensor registration for cute_dsl_nvfp4_dense_gemm_gelu_deferred_fp4out_blackwell."""
    if not hasattr(torch.ops.trtllm, "cute_dsl_nvfp4_dense_gemm_gelu_deferred_fp4out_blackwell"):
        pytest.skip("op cute_dsl_nvfp4_dense_gemm_gelu_deferred_fp4out_blackwell not loaded")

    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        a = torch.empty(128, 256, dtype=torch.uint8, device="cuda")
        b = torch.empty(512, 256, dtype=torch.uint8, device="cuda")
        a_sf = torch.empty(128 * 4, dtype=torch.uint8, device="cuda")
        b_sf = torch.empty(512 * 4, dtype=torch.uint8, device="cuda")
        alpha = torch.empty(1, dtype=torch.float32, device="cuda")

        c, raw_sf = torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_gelu_deferred_fp4out_blackwell(
            a, b, a_sf, b_sf, alpha
        )
        assert c.shape == (128, 256)
        assert raw_sf.shape == (128, 32)
        assert raw_sf.dtype == torch.float32
