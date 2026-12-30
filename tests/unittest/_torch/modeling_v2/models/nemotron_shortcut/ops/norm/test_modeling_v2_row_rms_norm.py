# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for RowRmsNorm, RowRmsNormFp8, and RowRmsNormNvfp4."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.norm.row_rms_norm import (
    row_rms_norm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.norm.row_rms_norm_fp8 import (
    row_rms_norm_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.norm.row_rms_norm_nvfp4 import (
    row_rms_norm_nvfp4,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="requires Blackwell SM100/SM103/SM107 GPU",
)


def _make_inputs(rows: int, width: int, dtype: torch.dtype, seed: int, num_addends: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((rows, width), generator=g, device="cuda", dtype=dtype)
    weight = torch.randn((width,), generator=g, device="cuda", dtype=torch.bfloat16)
    addends = tuple(
        torch.randn((rows, width), generator=g, device="cuda", dtype=torch.bfloat16)
        for _ in range(num_addends)
    )
    return x, weight, addends


@pytest.mark.parametrize("cell", row_rms_norm.CELLS, ids=[c.why[:48] for c in row_rms_norm.CELLS])
def test_row_rms_norm_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Bit-identical to ATen RMSNorm across BF16/FP32 inputs, 0-2 addends, and explicit out=."""
    certifying(row_rms_norm)
    s = cell.spec
    x, weight, addends = _make_inputs(
        s["rows"], s["width"], s["dtype"], cell.seed_base(), s["addends"]
    )
    use_out = not s["keep_sum"] and s["rows"] == 1
    out_buf = (
        torch.empty((s["rows"], s["width"]), dtype=torch.bfloat16, device="cuda")
        if use_out
        else None
    )
    ref_buf = torch.empty_like(out_buf) if out_buf is not None else None
    got = row_rms_norm(x, weight, 1e-6, addends=addends, keep_sum=s["keep_sum"], out=out_buf)
    ref = row_rms_norm.reference(
        x, weight, 1e-6, addends=addends, keep_sum=s["keep_sum"], out=ref_buf
    )
    if s["keep_sum"]:
        torch.testing.assert_close(got[0], ref[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(got[1], ref[1], rtol=0.0, atol=0.0)
    else:
        if out_buf is not None:
            assert got is out_buf and ref is ref_buf
        torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "cell", row_rms_norm_fp8.CELLS, ids=[c.why[:48] for c in row_rms_norm_fp8.CELLS]
)
def test_row_rms_norm_fp8_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Bit-identical BF16 output and static FP8 E4M3 quantized output."""
    certifying(row_rms_norm_fp8)
    s = cell.spec
    x, weight, _ = _make_inputs(s["rows"], s["width"], s["dtype"], cell.seed_base())
    fp8_scale = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    out, q_data = row_rms_norm_fp8(x, weight, 1e-6, fp8_scale)
    ref_out, ref_q = row_rms_norm_fp8.reference(x, weight, 1e-6, fp8_scale)
    torch.testing.assert_close(out, ref_out, rtol=0.0, atol=0.0)
    assert q_data.dtype == torch.float8_e4m3fn and ref_q.dtype == torch.float8_e4m3fn
    assert torch.equal(q_data.view(torch.uint8), ref_q.view(torch.uint8))


@pytest.mark.parametrize(
    "cell", row_rms_norm_nvfp4.CELLS, ids=[c.why[:48] for c in row_rms_norm_nvfp4.CELLS]
)
def test_row_rms_norm_nvfp4_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Bit-identical BF16 output, packed NVFP4 codes, and 128x4-swizzled E4M3 scales."""
    certifying(row_rms_norm_nvfp4)
    s = cell.spec
    use_addends = s["rows"] == 1
    x, weight, addends = _make_inputs(
        s["rows"], s["width"], s["dtype"], cell.seed_base(), num_addends=2 if use_addends else 0
    )
    out_buf = (
        torch.empty((s["rows"], s["width"]), dtype=torch.bfloat16, device="cuda")
        if use_addends
        else None
    )
    ref_buf = torch.empty_like(out_buf) if out_buf is not None else None
    nvfp4_scale = torch.tensor([1.5], dtype=torch.float32, device="cuda")
    out, q_data, q_sf = row_rms_norm_nvfp4(
        x, weight, 1e-6, nvfp4_scale, addends=addends, out=out_buf
    )
    ref_out, ref_q, ref_sf = row_rms_norm_nvfp4.reference(
        x, weight, 1e-6, nvfp4_scale, addends=addends, out=ref_buf
    )
    if out_buf is not None:
        assert out is out_buf and ref_out is ref_buf
    torch.testing.assert_close(out, ref_out, rtol=0.0, atol=0.0)
    assert q_data.dtype == torch.uint8 and ref_q.dtype == torch.uint8
    assert q_sf.dtype == ref_sf.dtype
    assert torch.equal(q_data, ref_q)
    assert torch.equal(q_sf.view(torch.uint8).reshape(-1), ref_sf.view(torch.uint8).reshape(-1))


def test_row_rms_norm_guards() -> None:
    x, weight, _ = _make_inputs(4, 512, torch.bfloat16, seed=1)
    with pytest.raises(AssertionError, match="keep_sum"):
        with validating(row_rms_norm):
            row_rms_norm(x, weight, 1e-6, keep_sum=True)
    with pytest.raises(AssertionError, match="unsupported"):
        with validating(row_rms_norm_fp8):
            row_rms_norm_fp8(
                x, weight, 1e-6, torch.tensor([1.0], dtype=torch.float16, device="cuda")
            )

    # Shifted overlapping out view must be rejected to prevent inter-CTA input overwrite.
    backing = torch.randn((5, 512), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="unsupported"):
        with validating(row_rms_norm):
            row_rms_norm(backing[:-1], weight, 1e-6, out=backing[1:])

    # Overlapping output rows (stride 0) must be rejected.
    row_alias_out = torch.empty((1, 512), dtype=torch.bfloat16, device="cuda").expand(4, 512)
    with pytest.raises(AssertionError, match="unsupported"):
        with validating(row_rms_norm):
            row_rms_norm(x, weight, 1e-6, out=row_alias_out)

    # 8-byte-aligned (non-16B-aligned) out must be rejected on quantized paths.
    flat = torch.empty((516,), dtype=torch.bfloat16, device="cuda")
    misaligned_out = flat[4:].view(1, 512)
    fp8_scale = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="unsupported"):
        with validating(row_rms_norm_fp8):
            row_rms_norm_fp8(x[:1], weight, 1e-6, fp8_scale, out=misaligned_out)
