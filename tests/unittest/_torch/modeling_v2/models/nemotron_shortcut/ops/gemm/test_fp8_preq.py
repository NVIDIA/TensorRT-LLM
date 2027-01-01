# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify Fp8PreqProjection against its plain-Torch reference."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.fp8_preq import (
    fp8_preq_projection,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not archs.is_sm10x(),
    reason=f"Fp8PreqProjection requires {archs.sm10x_names()}",
)


@pytest.mark.parametrize("cell", fp8_preq_projection.CELLS, ids=lambda cell: cell.why)
def test_fp8_preq_projection_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    in_features = cell.spec["in_features"]
    out_features = cell.spec["out_features"]
    out_dtype = cell.spec["out_dtype"]
    gen = torch.Generator(device="cuda").manual_seed(404 + rows)
    x_fp8 = torch.randn((rows, in_features), device="cuda", generator=gen).to(torch.float8_e4m3fn)
    weight = torch.randn((out_features, in_features), device="cuda", generator=gen).to(
        torch.float8_e4m3fn
    )
    input_scale = torch.tensor([0.25], device="cuda", dtype=torch.float32)
    weight_scale = torch.tensor([0.5], device="cuda", dtype=torch.float32)
    args = (x_fp8, weight, input_scale, weight_scale, out_dtype)
    certifying(fp8_preq_projection)
    with true_fp32_matmul():
        actual = fp8_preq_projection(*args)
        expected = fp8_preq_projection.reference(*args)
    assert actual.dtype == out_dtype
    tol = 1e-3 if out_dtype == torch.float32 else 0.015625
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
