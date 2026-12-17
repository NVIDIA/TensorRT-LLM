# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the flashinfer_gemma_fused_add_rmsnorm catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_gemma_fused_add_rmsnorm import (
    flashinfer_gemma_fused_add_rmsnorm as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or not IS_FLASHINFER_AVAILABLE:
    pytest.skip(
        "flashinfer_gemma_fused_add_rmsnorm requires CUDA and FlashInfer", allow_module_level=True
    )


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    shape, dtype = spec["shape"], spec["dtype"]
    x = torch.randn(shape, generator=g, device="cuda").to(dtype)
    residual = torch.randn(shape, generator=g, device="cuda").to(dtype)
    weight = torch.randn(shape[-1], generator=g, device="cuda").to(dtype)
    return x, residual, weight, spec["eps"]


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    x, residual, weight, eps = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    ref_x, ref_residual = op.reference(x, residual, weight, eps)
    out_x, out_residual = op(x, residual, weight, eps)
    assert out_x is x and out_residual is residual
    torch.testing.assert_close(residual, ref_residual)
    torch.testing.assert_close(x, ref_x)


def test_guards_refuse_fp8_strided_and_aliased() -> None:
    x_fp8 = torch.randn(4, 256, device="cuda").to(torch.float8_e4m3fn)
    r_fp8 = torch.randn(4, 256, device="cuda").to(torch.float8_e4m3fn)
    w_fp8 = torch.randn(256, device="cuda").to(torch.float8_e4m3fn)
    with pytest.raises(AssertionError, match="dequantize"):
        with validating(op):
            op(x_fp8, r_fp8, w_fp8, 1e-6)

    buf = torch.randn(8, 256, 2, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(256, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="contiguous"):
        with validating(op):
            op(buf[..., 0], buf[..., 1], w, 1e-6)

    x = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="distinct buffers"):
        with validating(op):
            op(x, x, w, 1e-6)
