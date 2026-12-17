# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the flashinfer_gemma_rmsnorm catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_gemma_rmsnorm import (
    flashinfer_gemma_rmsnorm as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or not IS_FLASHINFER_AVAILABLE:
    pytest.skip("flashinfer_gemma_rmsnorm requires CUDA and FlashInfer", allow_module_level=True)


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    shape, dtype = spec["shape"], spec["dtype"]
    if "row_width" in spec:
        buf = torch.randn(shape[0], spec["row_width"], generator=g, device="cuda").to(dtype)
        offset = spec["col_offset"]
        x = buf[:, offset : offset + shape[1]]
    else:
        x = torch.randn(*shape, generator=g, device="cuda").to(dtype)
    weight = torch.randn(shape[-1], generator=g, device="cuda").to(dtype)
    return x, weight, spec["eps"]


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    x, weight, eps = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    x_before = x.clone()
    out = op(x, weight, eps)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert out.data_ptr() != x.data_ptr()
    assert torch.equal(x, x_before)
    torch.testing.assert_close(out, op.reference(x, weight, eps))


def test_gemma_bias_is_applied() -> None:
    """Confirm `(1 + w)` semantics rather than plain `w` (at weight=0 output equals normalized x)."""
    x = torch.randn(8, 256, dtype=torch.bfloat16, device="cuda")
    zero_w = torch.zeros(256, dtype=torch.bfloat16, device="cuda")
    out = op(x, zero_w, 1e-6)
    assert out.abs().mean().item() > 0.5
    torch.testing.assert_close(out, op.reference(x, zero_w, 1e-6))


def test_guard_refuses_fp8() -> None:
    x = torch.randn(4, 256, device="cuda").to(torch.float8_e4m3fn)
    w = torch.randn(256, device="cuda").to(torch.float8_e4m3fn)
    with pytest.raises(AssertionError, match="dequantize"):
        with validating(op):
            op(x, w, 1e-6)
