# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the fp8_prequantized_swap_ab_gemm catalog entry."""

from __future__ import annotations

import zlib
from dataclasses import replace

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.modeling_v2.catalog.gemm.fp8_prequantized_swap_ab_gemm import (
    Fp8PrequantizedSwapAbGemm,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.fp8_prequantized_swap_ab_gemm import (
    fp8_prequantized_swap_ab_gemm as op,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import GemmWeights
from tensorrt_llm.quantization.utils.fp8_utils import transform_sf_into_required_layout

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "fp8_prequantized_swap_ab_gemm requires a CUDA device"


def _make_inputs(m: int, n: int, k: int, g: torch.Generator):
    x_bf16 = (torch.randn(m, k, generator=g, device="cuda") * 2.0).bfloat16()
    a, a_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(x_bf16, use_r128c4_layout=False)

    w_raw = torch.randn(n, k, generator=g, device="cuda") * 0.05
    w_blocks = w_raw.view(n // 128, 128, k // 128, 128)
    amax = w_blocks.abs().amax(dim=(1, 3)).clamp(min=1e-4)
    w_scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0))).float()
    w = (w_blocks / w_scale[:, None, :, None]).to(torch.float8_e4m3fn).reshape(n, k)
    w_sf = transform_sf_into_required_layout(w_scale, mn=n, k=k, recipe=(1, 128, 128), is_sfa=False)
    return a, a_sf, w, w_sf


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    a, a_sf, w, w_sf = _make_inputs(s["m"], s["n"], s["k"], g)
    out = op(a, a_sf, w, w_sf, disable_ue8m0_cast=s["disable_ue8m0_cast"])
    ref = op.reference(a, a_sf, w, w_sf, disable_ue8m0_cast=s["disable_ue8m0_cast"])
    assert out.shape == (s["m"], s["n"]) and out.dtype == torch.bfloat16
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0, ulp=ULP[torch.bfloat16])


def test_guards_refuse_r128c4_scale_and_bad_output_dtype() -> None:
    g = torch.Generator(device="cuda").manual_seed(9)
    a, a_sf, w, w_sf = _make_inputs(8, 256, 512, g)
    _, bad_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
        torch.randn(8, 512, dtype=torch.bfloat16, device="cuda"), use_r128c4_layout=True
    )
    with pytest.raises(AssertionError, match="int32 UE8M0"):
        with validating(op):
            op(a, bad_sf, w, w_sf)
    with pytest.raises(AssertionError, match="bfloat16 output"):
        with validating(op):
            op(a, a_sf, w, w_sf, output_dtype=torch.float32)

    layout = Fp8PrequantizedSwapAbGemm.weight_layout()
    bundle = GemmWeights(
        weight=w, weight_scale=w_sf, hidden_size=512, out_features=256, layout=layout
    )
    with validating(op):
        out_b = op(a, a_sf, None, None, weights=bundle)
    assert_within_ulp(
        out_b,
        op.reference(a, a_sf, None, None, weights=bundle),
        element_ulp=4.0,
        rms_ulp=2.0,
        ulp=ULP[torch.bfloat16],
    )
    bad_bundle = replace(bundle, layout=replace(layout, weight_order="col_major"))
    with pytest.raises(AssertionError, match="GEMM weight layout mismatch"):
        with validating(op):
            op(a, a_sf, None, None, weights=bad_bundle)
