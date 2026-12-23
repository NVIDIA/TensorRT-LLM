# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference value tests for Nvfp4PreqRelu2QuantGemm across its certified CELLS."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_preq_relu2_quant_gemm import (
    nvfp4_preq_relu2_quant_gemm,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", nvfp4_preq_relu2_quant_gemm.CELLS, ids=lambda c: c.why)
def test_nvfp4_preq_relu2_quant_gemm_values_match_reference(cell) -> None:
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 required")
    spec = cell.spec
    rows = spec["rows"]
    in_f = spec["in_features"]
    out_f = spec["out_features"]
    clamp = spec["clamp"]
    g = torch.Generator(device="cuda").manual_seed(2026 + rows)
    x = torch.randn((rows, in_f), generator=g, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn((out_f, in_f), generator=g, device="cuda", dtype=torch.bfloat16) * 0.25
    probe = torch.randn((128, out_f), generator=g, device="cuda", dtype=torch.bfloat16) * 0.25
    inv_in = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    inv_out = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    alpha = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    x_q, x_sf = fp4_quantize(x, inv_in, 16)
    w_q, w_sf = fp4_quantize(w, inv_in, 16)
    p_q, p_sf = fp4_quantize(probe, inv_in, 16)
    nvfp4_preq_relu2_quant_gemm.is_valid(x_q, x_sf, w_q, w_sf, alpha, inv_out, clamp, tuned=False)
    got = nvfp4_preq_relu2_quant_gemm(x_q, x_sf, w_q, w_sf, alpha, inv_out, clamp, tuned=False)
    assert got is not None
    ref = nvfp4_preq_relu2_quant_gemm.reference(x_q, x_sf, w_q, w_sf, alpha, inv_out, clamp)
    got_proj = nvfp4_gemm.reference(got[0], p_q, got[1], p_sf, alpha, torch.bfloat16)
    ref_proj = nvfp4_gemm.reference(ref[0], p_q, ref[1], p_sf, alpha, torch.bfloat16)
    torch.testing.assert_close(got_proj, ref_proj, rtol=3e-2, atol=3e-2)
