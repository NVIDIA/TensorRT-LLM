# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cute_dsl_nvfp4_dense_gemm_gelu_blackwell catalog entry."""

from __future__ import annotations

import zlib
from dataclasses import replace

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cute_dsl_nvfp4_dense_gemm_gelu_blackwell import (
    CuteDslNvfp4DenseGemmGeluBlackwell,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cute_dsl_nvfp4_dense_gemm_gelu_blackwell import (
    cute_dsl_nvfp4_dense_gemm_gelu_blackwell as op,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import GemmWeights

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "cute_dsl_nvfp4_dense_gemm_gelu_blackwell requires CUDA"
if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
    pytest.skip("requires Blackwell SM100/SM103", allow_module_level=True)


def _quantize_nvfp4(x_bf16: torch.Tensor):
    gs = (448.0 * 6.0 / x_bf16.abs().max().float().clamp_min(1e-6)).reshape(1)
    fp4, sf = torch.ops.trtllm.fp4_quantize(x_bf16, gs, 16, False, True)
    return fp4, sf, (1.0 / gs).reshape(1)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    m, k, n, use_bias = s["m"], s["k"], s["n"], s["bias"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    a_bf16 = torch.randint(-4, 5, (m, k), generator=g, device="cuda", dtype=torch.int32).bfloat16()
    w_bf16 = torch.randint(-4, 5, (n, k), generator=g, device="cuda", dtype=torch.int32).bfloat16()
    a, a_sf, a_gs = _quantize_nvfp4(a_bf16)
    b, b_sf, b_gs = _quantize_nvfp4(w_bf16)
    alpha = (a_gs * b_gs).float().reshape(1)
    bias = (torch.randn(n, generator=g, device="cuda") * 0.1).bfloat16() if use_bias else None

    out = op(a, b, a_sf, b_sf, alpha, torch.bfloat16, bias)[..., :n]
    layout = CuteDslNvfp4DenseGemmGeluBlackwell.weight_layout(
        bias_dtype=torch.bfloat16 if use_bias else None
    )
    bundle = GemmWeights(
        weight=b,
        weight_scale=b_sf,
        alpha=alpha,
        bias=bias,
        hidden_size=k,
        out_features=n,
        layout=layout,
    )
    with validating(op):
        out_b = op(a, None, a_sf, None, None, torch.bfloat16, weights=bundle)[..., :n]
    assert torch.equal(out_b, out)
    with true_fp32_matmul():
        ref = op.reference(a, b, a_sf, b_sf, alpha, torch.bfloat16, bias)
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    rel = ((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)).item()
    assert rel < 2e-2, f"rel err {rel:.3e}"


def test_bias_isolated_matches_gelu_of_bias() -> None:
    m, k, n = 64, 256, 256
    g = torch.Generator(device="cuda").manual_seed(99)
    a = torch.zeros((m, k // 2), dtype=torch.uint8, device="cuda")
    b = torch.zeros((n, k // 2), dtype=torch.uint8, device="cuda")
    sfa = torch.ones((128, k // 16), dtype=torch.float8_e4m3fn, device="cuda")
    sfb = torch.ones((256, k // 16), dtype=torch.float8_e4m3fn, device="cuda")
    alpha = torch.ones((1,), dtype=torch.float32, device="cuda")
    bias = (torch.randn(n, generator=g, device="cuda") * 1.5).bfloat16()
    got = op(a, b, sfa, sfb, alpha, torch.bfloat16, bias)[..., :n]
    ref = (
        torch.nn.functional.gelu(bias.float(), approximate="tanh")
        .bfloat16()
        .unsqueeze(0)
        .expand_as(got)
    )
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


def test_guards_refuse_bad_bias_shape_and_unaligned_k() -> None:
    a = torch.zeros((64, 128), dtype=torch.uint8, device="cuda")
    w = torch.zeros((512, 128), dtype=torch.uint8, device="cuda")
    sfa = torch.zeros((128, 16), dtype=torch.uint8, device="cuda")
    sfw = torch.zeros((512, 16), dtype=torch.uint8, device="cuda")
    alpha = torch.ones((1,), dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="bias must be"):
        with validating(op):
            op(
                a,
                w,
                sfa,
                sfw,
                alpha,
                torch.bfloat16,
                bias=torch.zeros((256,), dtype=torch.bfloat16, device="cuda"),
            )
    with pytest.raises(AssertionError, match="K % 128 == 0"):
        with validating(op):
            op(
                torch.zeros((64, 32), dtype=torch.uint8, device="cuda"),
                torch.zeros((512, 32), dtype=torch.uint8, device="cuda"),
                sfa,
                sfw,
                alpha,
                torch.bfloat16,
            )
    bad_bundle = GemmWeights(
        weight=w,
        weight_scale=sfw,
        alpha=alpha,
        hidden_size=256,
        out_features=512,
        layout=replace(CuteDslNvfp4DenseGemmGeluBlackwell.weight_layout(), weight_order="up_gate"),
    )
    with pytest.raises(AssertionError, match="GEMM weight layout mismatch"):
        with validating(op):
            op(a, None, sfa, None, None, torch.bfloat16, weights=bad_bundle)
