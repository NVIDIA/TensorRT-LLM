# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for ClampedRelu2, ClampedRelu2Fp8, and ClampedRelu2Nvfp4."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.activation.clamped_relu2 import (
    clamped_relu2,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.activation.clamped_relu2_fp8 import (
    clamped_relu2_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.activation.clamped_relu2_nvfp4 import (
    clamped_relu2_nvfp4,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _make_x(rows: int, cols: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn((rows, cols), generator=g, device="cuda") * 4.0).to(torch.bfloat16)


@pytest.mark.parametrize("cell", clamped_relu2.CELLS, ids=[c.why[:48] for c in clamped_relu2.CELLS])
def test_clamped_relu2_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Bit-identical to ATen soft-clamped squared ReLU across scaled and empty inputs."""
    certifying(clamped_relu2)
    s = cell.spec
    x = _make_x(s["rows"], s["cols"], cell.seed_base())
    row_scale = (
        torch.rand((s["rows"],), device="cuda", dtype=torch.float32) if s["scaled"] else None
    )
    got = clamped_relu2(x, s["clamp"], row_scale=row_scale)
    ref = clamped_relu2.reference(x, s["clamp"], row_scale=row_scale)
    torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "cell", clamped_relu2_fp8.CELLS, ids=[c.why[:48] for c in clamped_relu2_fp8.CELLS]
)
def test_clamped_relu2_fp8_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Bit-identical BF16 output and static FP8 E4M3 quantized output."""
    certifying(clamped_relu2_fp8)
    s = cell.spec
    x = _make_x(s["rows"], s["cols"], cell.seed_base())
    q_scale = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    out, q_data = clamped_relu2_fp8(x, s["clamp"], q_scale)
    ref_out, ref_q = clamped_relu2_fp8.reference(x, s["clamp"], q_scale)
    torch.testing.assert_close(out, ref_out, rtol=0.0, atol=0.0)
    assert torch.equal(q_data.view(torch.uint8), ref_q.view(torch.uint8))


@pytest.mark.parametrize(
    "cell", clamped_relu2_nvfp4.CELLS, ids=[c.why[:48] for c in clamped_relu2_nvfp4.CELLS]
)
def test_clamped_relu2_nvfp4_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Bit-identical BF16 output, NVFP4 codes, and 128x4-swizzled E4M3 scales."""
    certifying(clamped_relu2_nvfp4)
    s = cell.spec
    x = _make_x(s["rows"], s["cols"], cell.seed_base())
    q_scale = torch.tensor([1.5], dtype=torch.float32, device="cuda")
    out, q_data, q_sf = clamped_relu2_nvfp4(x, s["clamp"], q_scale)
    ref_out, ref_q, ref_sf = clamped_relu2_nvfp4.reference(x, s["clamp"], q_scale)
    torch.testing.assert_close(out, ref_out, rtol=0.0, atol=0.0)
    assert torch.equal(q_data, ref_q)
    assert torch.equal(q_sf.view(torch.uint8).reshape(-1), ref_sf.view(torch.uint8).reshape(-1))


def test_clamped_relu2_nan_and_guards() -> None:
    x = _make_x(4, 256, seed=11)
    x[0, 0] = float("nan")
    x[0, 1] = -3.0
    got = clamped_relu2(x, 7.0)
    ref = clamped_relu2.reference(x, 7.0)
    assert bool(got[0, 0].isnan()) and float(got[0, 1]) == 0.0
    mask = ~ref.isnan()
    assert torch.equal(got[mask], ref[mask])

    with pytest.raises(AssertionError, match="clamp"):
        with validating(clamped_relu2):
            clamped_relu2(x, -1.0)
