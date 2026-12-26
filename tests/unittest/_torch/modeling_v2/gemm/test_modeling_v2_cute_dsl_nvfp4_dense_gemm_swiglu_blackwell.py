# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cute_dsl_nvfp4_dense_gemm_swiglu_blackwell catalog entry."""

from __future__ import annotations

import zlib
from dataclasses import replace

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cute_dsl_nvfp4_dense_gemm_swiglu_blackwell import (
    CuteDslNvfp4DenseGemmSwigluBlackwell,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cute_dsl_nvfp4_dense_gemm_swiglu_blackwell import (
    cute_dsl_nvfp4_dense_gemm_swiglu_blackwell as op,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import GemmWeights
from tensorrt_llm._torch.moe.fused_moe.quantization import interleave_linear_and_gate
from tensorrt_llm._torch.utils import swizzle_sf, unswizzle_sf

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "cute_dsl_nvfp4_dense_gemm_swiglu_blackwell requires CUDA"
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
    m, k, inter = s["m"], s["k"], s["inter"]
    n2 = 2 * inter
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    a_bf16 = torch.randint(-4, 5, (m, k), generator=g, device="cuda", dtype=torch.int32).bfloat16()
    w_bf16 = torch.randint(-4, 5, (n2, k), generator=g, device="cuda", dtype=torch.int32).bfloat16()
    a, a_sf, a_gs = _quantize_nvfp4(a_bf16)
    b, b_sf, b_gs = _quantize_nvfp4(w_bf16)
    b_il = interleave_linear_and_gate(b.view(torch.uint8), group_size=64, dim=0).view(b.dtype)
    b_sf_il = swizzle_sf(
        interleave_linear_and_gate(unswizzle_sf(b_sf, n2, k), group_size=64, dim=0), n2, k
    )
    alpha = (a_gs * b_gs).float().reshape(1)

    out = op(a, b_il, a_sf, b_sf_il, alpha, torch.bfloat16)[..., :inter]
    layout = CuteDslNvfp4DenseGemmSwigluBlackwell.weight_layout()
    bundle = GemmWeights(
        weight=b_il,
        weight_scale=b_sf_il,
        alpha=alpha,
        hidden_size=k,
        out_features=n2,
        layout=layout,
    )
    with validating(op):
        out_b = op(a, None, a_sf, None, None, torch.bfloat16, weights=bundle)[..., :inter]
    assert torch.equal(out_b, out)
    with true_fp32_matmul():
        ref = op.reference(a, b_il, a_sf, b_sf_il, alpha, torch.bfloat16)
    assert out.shape == (m, inter) and out.dtype == torch.bfloat16
    rel = ((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)).item()
    assert rel < 2e-2, f"rel err {rel:.3e}"


def test_guards_refuse_bad_inter_and_dtype() -> None:
    a = torch.zeros((64, 128), dtype=torch.uint8, device="cuda")
    w = torch.zeros((160, 128), dtype=torch.uint8, device="cuda")
    sfa = torch.zeros((128, 16), dtype=torch.uint8, device="cuda")
    sfw = torch.zeros((256, 16), dtype=torch.uint8, device="cuda")
    alpha = torch.ones((1,), dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="multiple of 128"):
        with validating(op):
            op(a, w, sfa, sfw, alpha, torch.bfloat16)
    with pytest.raises(AssertionError, match="bfloat16"):
        with validating(op):
            op(
                a,
                torch.zeros((256, 128), dtype=torch.uint8, device="cuda"),
                sfa,
                sfw,
                alpha,
                torch.float16,
            )
    bad_bundle = GemmWeights(
        weight=torch.zeros((256, 128), dtype=torch.uint8, device="cuda"),
        weight_scale=sfw,
        alpha=alpha,
        hidden_size=256,
        out_features=256,
        layout=replace(
            CuteDslNvfp4DenseGemmSwigluBlackwell.weight_layout(), weight_order="row_major"
        ),
    )
    with pytest.raises(AssertionError, match="GEMM weight layout mismatch"):
        with validating(op):
            op(a, None, sfa, None, None, torch.bfloat16, weights=bad_bundle)
