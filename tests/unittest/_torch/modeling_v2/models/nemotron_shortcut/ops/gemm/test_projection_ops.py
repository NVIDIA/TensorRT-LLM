# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive every precision-specific GEMM contract against its plain-Torch reference."""

import math
from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.fp8 import fp8_projection
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.mxfp8 import (
    mxfp8_gemm,
    mxfp8_masked_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4 import (
    nvfp4_masked_gemm,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"block-scaled grouped GEMMs require {archs.served_names()}",
)


def _input(*shape: int) -> torch.Tensor:
    # Exactly representable values avoid the FP4 quantizer's documented tie window.
    return ((torch.arange(math.prod(shape), device="cuda").reshape(shape) % 31 - 15) / 8).bfloat16()


def _weights(nvfp4: bool, k: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    experts, width = 3, 256
    row = torch.arange(width, device="cuda")
    block = torch.arange(k // (16 if nvfp4 else 32), device="cuda")
    weights, scales = [], []
    for expert in range(experts):
        columns = (row + 13 * expert) % k
        if nvfp4:
            weight = torch.zeros(width, k // 2, dtype=torch.uint8, device="cuda")
            weight[row, columns // 2] = (2 << (4 * (columns % 2))).byte()
            sf = (0.5 + ((row[:, None] + block + expert) % 4) / 4).to(torch.float8_e4m3fn)
            scale = fp4_quantize._swizzle(sf.view(torch.uint8))
        else:
            weight = torch.zeros(width, k, device="cuda")
            weight[row, columns] = 1
            weight = weight.to(torch.float8_e4m3fn)
            sf = ((row[:, None] + block + expert) % 4 + 125).byte()
            scale = mxfp8_quantize._swizzle(sf)
        weights.append(weight)
        scales.append(scale)
    return torch.stack(weights), torch.stack(scales)


def _assert_active(actual: torch.Tensor, expected: torch.Tensor, counts: torch.Tensor) -> None:
    # Both references accumulate in true FP32. A single BF16 output rounding can
    # straddle a quantization boundary, so permit two BF16 ulps at unit magnitude.
    for group, count in enumerate(counts.tolist()):
        torch.testing.assert_close(
            actual[group, :count], expected[group, :count], rtol=0.015625, atol=0.015625
        )


@pytest.mark.parametrize("cell", fp8_projection.CELLS, ids=lambda cell: cell.why)
def test_fp8_projection_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    x = _input(rows, 128)
    weight = torch.eye(128, device="cuda").to(torch.float8_e4m3fn)
    args = x, weight, torch.tensor(0.125, device="cuda"), torch.tensor(0.75, device="cuda")
    certifying(fp8_projection)
    with true_fp32_matmul():
        actual, expected = fp8_projection(*args), fp8_projection.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.015625)


@pytest.mark.parametrize("cell", mxfp8_gemm.CELLS, ids=lambda cell: cell.why)
def test_mxfp8_gemm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    weight, scales = _weights(False)
    act, act_scale = mxfp8_quantize(_input(cell.spec["rows"], 256), alignment=128)
    args = act, act_scale, weight[1], scales[1], torch.bfloat16
    certifying(mxfp8_gemm)
    with true_fp32_matmul():
        actual, expected = mxfp8_gemm(*args), mxfp8_gemm.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.015625)


@pytest.mark.parametrize("cell", mxfp8_masked_gemm.CELLS, ids=lambda cell: cell.why)
def test_mxfp8_masked_gemm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    counts = torch.tensor([rows, 0, rows // 2], device="cuda", dtype=torch.int32)
    weight, scales = _weights(False)
    args = _input(3, rows, 160), counts, weight, scales
    certifying(mxfp8_masked_gemm)
    with true_fp32_matmul():
        actual, expected = mxfp8_masked_gemm(*args), mxfp8_masked_gemm.reference(*args)
    _assert_active(actual, expected, counts)


@pytest.mark.parametrize("cell", nvfp4_masked_gemm.CELLS, ids=lambda cell: cell.why)
def test_nvfp4_masked_gemm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    counts = torch.tensor([rows, 0, rows // 2], device="cuda", dtype=torch.int32)
    k = cell.spec.get("k", 256)
    weight, scales = _weights(True, k)
    inverse = torch.tensor([8, 16, 4], device="cuda", dtype=torch.float32)
    alpha = torch.tensor([0.125, 0.0625, 0.25], device="cuda")
    args = _input(3, rows, min(160, k)), counts, weight, scales, inverse, alpha
    certifying(nvfp4_masked_gemm)
    with true_fp32_matmul():
        actual, expected = nvfp4_masked_gemm(*args), nvfp4_masked_gemm.reference(*args)
    _assert_active(actual, expected, counts)
