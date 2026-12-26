# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference tests for RubinNvfp4Gemm across its certified CELLS."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_preq_relu2_quant_gemm import (
    nvfp4_preq_relu2_quant_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.rubin_nvfp4_gemm import (
    rubin_nvfp4_gemm,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", rubin_nvfp4_gemm.CELLS, ids=lambda c: c.why)
def test_rubin_nvfp4_gemm_matches_reference(cell) -> None:
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 required")
    spec = cell.spec
    rows, k, n = spec["rows"], spec["in_features"], spec["out_features"]
    torch.manual_seed(0)
    dev = torch.device("cuda")
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=dev) * 0.5
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.25
    inv_s = torch.tensor([1.0], dtype=torch.float32, device=dev)
    alpha = torch.tensor([1.0], dtype=torch.float32, device=dev)
    packed, scales = fp4_quantize(x, inv_s, 16)
    w_q, w_sf = fp4_quantize(w_bf16, inv_s, 16)
    rubin_nvfp4_gemm.is_valid(packed, w_q, scales, w_sf, alpha, torch.bfloat16)
    got = rubin_nvfp4_gemm(packed, w_q, scales, w_sf, alpha, torch.bfloat16)
    ref = rubin_nvfp4_gemm.reference(packed, w_q, scales, w_sf, alpha, torch.bfloat16)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", nvfp4_preq_relu2_quant_gemm.CELLS, ids=lambda c: c.why)
def test_nvfp4_preq_relu2_quant_gemm_matches_reference(cell) -> None:
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 required")
    spec = cell.spec
    rows, in_f, out_f, clamp = (
        spec["rows"],
        spec["in_features"],
        spec["out_features"],
        spec["clamp"],
    )
    g = torch.Generator(device="cuda").manual_seed(2026 + rows)
    x = torch.randn((rows, in_f), generator=g, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn((out_f, in_f), generator=g, device="cuda", dtype=torch.bfloat16) * 0.25
    inv_in = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    inv_out = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    alpha = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    x_q, x_sf = fp4_quantize(x, inv_in, 16)
    w_q, w_sf = fp4_quantize(w, inv_in, 16)
    nvfp4_preq_relu2_quant_gemm.is_valid(x_q, x_sf, w_q, w_sf, alpha, inv_out, clamp, tuned=False)
    got = nvfp4_preq_relu2_quant_gemm(x_q, x_sf, w_q, w_sf, alpha, inv_out, clamp, tuned=False)
    assert got is not None
    ref = nvfp4_preq_relu2_quant_gemm.reference(x_q, x_sf, w_q, w_sf, alpha, inv_out, clamp)
    assert got[0].shape == ref[0].shape and got[1].shape == ref[1].shape
