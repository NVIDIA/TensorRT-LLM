# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the flashinfer_gelu_tanh_and_mul catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch
from torch.nn import functional as F

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_gelu_tanh_and_mul import (
    flashinfer_gelu_tanh_and_mul as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or not IS_FLASHINFER_AVAILABLE:
    pytest.skip(
        "flashinfer_gelu_tanh_and_mul requires CUDA and FlashInfer", allow_module_level=True
    )


def _build(spec: dict, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(spec["shape"], generator=g, device="cuda").to(spec["dtype"])


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    x = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    out = op(x)
    assert out.shape == (*x.shape[:-1], x.shape[-1] // 2)
    assert out.dtype == x.dtype and out.is_contiguous()
    assert out.data_ptr() != x.data_ptr()
    torch.testing.assert_close(out, op.reference(x))


def test_tanh_vs_erf_identity() -> None:
    """Confirm tanh-GELU rather than erf-GELU in the divergence peak [-3.5, -1.5]."""
    g = torch.Generator(device="cuda").manual_seed(7)
    gate = torch.empty(128, 256, device="cuda").uniform_(-3.5, -1.5, generator=g).bfloat16()
    up = torch.ones_like(gate)
    x = torch.cat([gate, up], dim=-1)
    out = op(x)
    ref_tanh = op.reference(x)
    ref_erf = (F.gelu(gate.float(), approximate="none") * up.float()).to(torch.bfloat16)
    err_tanh = (out.float() - ref_tanh.float()).abs().mean().item()
    err_erf = (out.float() - ref_erf.float()).abs().mean().item()
    assert err_tanh < err_erf


@pytest.mark.parametrize(
    "width,match",
    [
        (4095, "must be even"),
        (24, "16-byte vectors"),
        (0, "at least one 16-byte vector"),
    ],
)
def test_guard_refuses_bad_widths(width: int, match: str) -> None:
    x = torch.randn(4, width, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match=match):
        with validating(op):
            op(x)


def test_guard_refuses_strided_and_misaligned() -> None:
    strided = torch.randn(8, 3072, dtype=torch.bfloat16, device="cuda")[::2]
    with pytest.raises(AssertionError, match="contiguous"):
        with validating(op):
            op(strided)

    misaligned = torch.randn(4, 3074, dtype=torch.bfloat16, device="cuda")[:, 1:-1]
    with pytest.raises(AssertionError, match="contiguous|16-byte aligned"):
        with validating(op):
            op(misaligned)
