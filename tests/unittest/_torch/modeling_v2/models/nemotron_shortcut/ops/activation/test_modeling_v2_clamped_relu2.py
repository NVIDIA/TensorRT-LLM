# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for ClampedRelu2, ClampedRelu2Fp8, and ClampedRelu2Nvfp4."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.dense.clamped_relu2 import (
    supports_clamped_relu2,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.activation import (
    clamped_relu2 as clamped_relu2_mod,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.activation import (
    clamped_relu2_fp8 as clamped_relu2_fp8_mod,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.activation import (
    clamped_relu2_nvfp4 as clamped_relu2_nvfp4_mod,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.activation.clamped_relu2 import (
    clamped_relu2,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.activation.clamped_relu2_fp8 import (
    clamped_relu2_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.activation.clamped_relu2_nvfp4 import (
    clamped_relu2_nvfp4,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="requires Blackwell SM100/SM103/SM107 GPU",
)


def _make_x(rows: int, cols: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn((rows, cols), generator=g, device="cuda") * 4.0).to(torch.bfloat16)


def _forbid_eager_fallback(*_args, **_kwargs):
    raise AssertionError("fused ClampedRelu2 kernel unexpectedly fell back to eager reference")


@pytest.mark.parametrize("cell", clamped_relu2.CELLS, ids=[c.why[:48] for c in clamped_relu2.CELLS])
def test_clamped_relu2_certified_cells(cell, certifying, monkeypatch) -> None:  # noqa: F811
    """Bit-identical to ATen soft-clamped squared ReLU across scaled and empty inputs."""
    certifying(clamped_relu2)
    s = cell.spec
    x = _make_x(s["rows"], s["cols"], cell.seed_base())
    row_scale = (
        torch.rand((s["rows"],), device="cuda", dtype=torch.float32) if s["scaled"] else None
    )
    ref = clamped_relu2.reference(x, s["clamp"], row_scale=row_scale)
    if s["rows"] > 0 and s["clamp"] == 7.0:
        monkeypatch.setattr(clamped_relu2_mod, "_clamped_relu2_ref", _forbid_eager_fallback)
    got = clamped_relu2(x, s["clamp"], row_scale=row_scale)
    torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "cell", clamped_relu2_fp8.CELLS, ids=[c.why[:48] for c in clamped_relu2_fp8.CELLS]
)
def test_clamped_relu2_fp8_certified_cells(cell, certifying, monkeypatch) -> None:  # noqa: F811
    """Bit-identical BF16 output and static FP8 E4M3 quantized output."""
    certifying(clamped_relu2_fp8)
    s = cell.spec
    x = _make_x(s["rows"], s["cols"], cell.seed_base())
    fp8_scale = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    ref_out, ref_q = clamped_relu2_fp8.reference(x, s["clamp"], fp8_scale)
    if s["rows"] > 0 and s["clamp"] == 7.0:
        monkeypatch.setattr(clamped_relu2_fp8_mod, "_clamped_relu2_ref", _forbid_eager_fallback)
    out, q_data = clamped_relu2_fp8(x, s["clamp"], fp8_scale)
    torch.testing.assert_close(out, ref_out, rtol=0.0, atol=0.0)
    assert q_data.dtype == torch.float8_e4m3fn and ref_q.dtype == torch.float8_e4m3fn
    assert torch.equal(q_data.view(torch.uint8), ref_q.view(torch.uint8))


@pytest.mark.parametrize(
    "cell", clamped_relu2_nvfp4.CELLS, ids=[c.why[:48] for c in clamped_relu2_nvfp4.CELLS]
)
def test_clamped_relu2_nvfp4_certified_cells(cell, certifying, monkeypatch) -> None:  # noqa: F811
    """Bit-identical BF16 output, NVFP4 codes, and 128x4-swizzled E4M3 scales."""
    certifying(clamped_relu2_nvfp4)
    s = cell.spec
    x = _make_x(s["rows"], s["cols"], cell.seed_base())
    nvfp4_scale = torch.tensor([1.5], dtype=torch.float32, device="cuda")
    ref_out, ref_q, ref_sf = clamped_relu2_nvfp4.reference(x, s["clamp"], nvfp4_scale)
    if s["rows"] > 0 and s["clamp"] == 7.0:
        monkeypatch.setattr(clamped_relu2_nvfp4_mod, "_clamped_relu2_ref", _forbid_eager_fallback)
    out, q_data, q_sf = clamped_relu2_nvfp4(x, s["clamp"], nvfp4_scale)
    torch.testing.assert_close(out, ref_out, rtol=0.0, atol=0.0)
    assert q_data.dtype == torch.uint8 and ref_q.dtype == torch.uint8
    assert q_sf.dtype == ref_sf.dtype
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

    transposed = torch.randn((2, 3, 512), device="cuda", dtype=torch.bfloat16).transpose(0, 1)
    assert not supports_clamped_relu2(transposed, 7.0)

    with pytest.raises(AssertionError, match="clamp"):
        with validating(clamped_relu2):
            clamped_relu2(x, -1.0)
