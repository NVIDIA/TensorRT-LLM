# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 private mid-M MXFP8 codes and padded scales for the KDA output."""

import pytest
import torch

__extra_import_path__ = ["../.."]
from _k31_utils import on_sm  # noqa: E402

pytestmark = on_sm(103)


@pytest.mark.parametrize(
    ("rows", "pdl"), [(119, True), (120, False), (129, True), (192, True), (193, True)]
)
def test_kda_output_quant(rows: int, pdl: bool) -> None:
    import cuda.bindings.driver as cuda
    import cutlass

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as mx

    k = 12288
    blocks = (rows + 127) // 128
    rng = torch.Generator(device="cuda").manual_seed(20261211)
    storage = torch.randn(rows * k + 8, dtype=torch.bfloat16, device="cuda", generator=rng)
    x = storage[8:].view(rows, k)
    x[0, :128] = 0
    x[0, 128:160] = 2.0**-20
    x[0, 160:192] = -448
    x[0, 192:224] = 450
    codes = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.zeros(blocks * 128 * (k // 32), dtype=torch.uint8, device="cuda")
    mx._compiled_mid_quant(k, blocks, pdl)(
        mx._gmem_ptr(cutlass.BFloat16, x),
        mx._gmem_ptr(cutlass.Float8E4M3FN, codes),
        mx._gmem_ptr(cutlass.Uint8, scales),
        cutlass.Int32(rows),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )

    values = x.float().reshape(rows, k // 32, 32)
    amax = values.abs().amax(dim=2).clamp_min(1.0e-4)
    exponent = (amax / 448).log2().ceil().int()
    expected_codes = torch.ldexp(values, -exponent.unsqueeze(2)).to(torch.float8_e4m3fn)
    assert torch.equal(codes.view(torch.uint8), expected_codes.reshape_as(x).view(torch.uint8))

    padded = torch.full((blocks * 128, k // 32), 127, dtype=torch.uint8, device="cuda")
    padded[:rows] = (exponent + 127).to(torch.uint8)
    expected_scales = padded.view(blocks, 4, 32, k // 128, 4).permute(3, 0, 2, 1, 4)
    assert torch.equal(scales, expected_scales.reshape(-1))
