# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the one-kernel clamped squared ReLU of the NVFP4 SM90 ModelCore against the family code.

The op claims the bits of the family `soft_clamped_relu2` for every clamp. Each cell compares the op
with its reference bit for bit, with NaN where the reference has NaN: shaped activations, every
BF16 value for eight clamps, and every finite BF16 value for 4096 clamps.
"""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.moe.nvfp4_sm90_clamped_relu2 import (  # noqa: E501
    nvfp4_sm90_clamped_relu2,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the clamped squared ReLU kernel is certified on SM90",
)


def _activation_case(spec: dict) -> tuple[torch.Tensor, float]:
    rows, width = spec["rows"], spec["width"]
    clamp = spec.get("clamp", 16.0)
    n = rows * width
    # Values from -4 * clamp to 4 * clamp in scattered order: tanh's linear part, its bend
    # and its saturation, each rounded to BF16.
    pos = (torch.arange(n, device="cuda") * 7919) % n
    x = (pos.float() / max(n - 1, 1) * 8 - 4) * clamp
    x = x.to(torch.bfloat16).view(rows, width)
    if spec.get("nan"):
        x[:, ::97] = float("nan")
    return x, clamp


def _differing(actual: torch.Tensor, expected: torch.Tensor) -> int:
    """The elements whose NaN state or, where the reference is not NaN, whose BF16 bits differ."""
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    nan = expected.isnan()
    bits = (actual.view(torch.int16) != expected.view(torch.int16)) & ~nan
    return int((actual.isnan() != nan).sum()) + int(bits.sum())


def _scan_clamps(count: int, low: float, high: float, seed: int) -> list[float]:
    """`count` clamps drawn from [low, high], rounded to three decimals, without repeats."""
    gen = torch.Generator().manual_seed(seed)
    return sorted(
        {round(c, 3) for c in torch.empty(count).uniform_(low, high, generator=gen).tolist()}
    )


def _cell_cases(cell: Cell) -> list[tuple[torch.Tensor, float]]:
    """The `(x, clamp)` calls of a cell: shaped activations, or every BF16 value for its clamps."""
    spec = cell.spec
    if not spec.get("every_bf16"):
        return [_activation_case(spec)]
    x = torch.arange(-(2**15), 2**15, dtype=torch.int32, device="cuda").to(torch.int16)
    x = x.view(torch.bfloat16)
    x = (x[x.isfinite()] if spec.get("finite") else x).view(1, -1)
    scan = spec.get("clamp_scan")
    clamps = [spec["clamp"]] if scan is None else _scan_clamps(**scan, seed=cell.seed_base())
    return [(x, clamp) for clamp in clamps]


@requires_sm90
@pytest.mark.parametrize("cell", nvfp4_sm90_clamped_relu2.CELLS, ids=lambda c: c.why)
def test_clamped_relu2_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    certifying(nvfp4_sm90_clamped_relu2)
    cases = _cell_cases(cell)
    differ = []
    for x, clamp in cases:
        expected = nvfp4_sm90_clamped_relu2.reference(x, clamp)
        count = _differing(nvfp4_sm90_clamped_relu2(x, clamp), expected)
        if not cell.spec.get("every_bf16"):
            # A transposed view goes through a contiguous copy with the same values.
            transposed = nvfp4_sm90_clamped_relu2(x.t(), clamp)
            count += _differing(transposed, expected.t().contiguous())
        if count:
            differ.append((clamp, count))
    assert not differ, f"{len(differ)} of {len(cases)} clamps differ: {differ[:8]}"


@pytest.mark.cpu_only
def test_empty_activations_keep_the_family_result() -> None:
    """A step without rows launches nothing and returns the family result."""
    x = torch.empty((0, 64), dtype=torch.bfloat16)
    out = nvfp4_sm90_clamped_relu2(x, 16.0)
    assert out.shape == (0, 64) and out.dtype == torch.bfloat16


@pytest.mark.cpu_only
def test_is_valid_rejects_activations_the_kernel_misreads() -> None:
    """The kernel reads the stored BF16 bits; other activations would be read wrong."""
    x = torch.zeros((2, 64), dtype=torch.bfloat16)
    nvfp4_sm90_clamped_relu2.is_valid(x, 16.0)
    for dtype in (torch.float16, torch.float32):
        with pytest.raises(ValueError, match="BF16"):
            nvfp4_sm90_clamped_relu2.is_valid(x.to(dtype), 16.0)
    # A negated view is contiguous, so the op gives the kernel its stored bits as they are.
    with pytest.raises(AssertionError, match="negated"):
        nvfp4_sm90_clamped_relu2.is_valid(torch._neg_view(x), 16.0)
