# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 GPU test for the sm_107 dep target's silu_and_mul_fp8_quantize entry."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.activation.silu_and_mul_fp8_quantize import (  # noqa: E501
    silu_and_mul_fp8_quantize as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires VR200/SM107",
)


def _logical_r128c4(scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    padded = (rows + 127) // 128 * 128
    return (
        scale[: padded * k // 32]
        .reshape(padded // 128, k // 128, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(padded, k // 32)
    )


def _dequant_r128c4(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    m, k = codes.shape
    exps = _logical_r128c4(scale, m, k)[:m]
    scales_f32 = (exps.to(torch.int32) << 23).contiguous().view(torch.float32)
    return codes.float() * scales_f32.repeat_interleave(32, dim=1)


def _check_close(
    got_c: torch.Tensor, got_s: torch.Tensor, ref_c: torch.Tensor, ref_s: torch.Tensor
):
    m, k = ref_c.shape
    assert got_c.shape == ref_c.shape and got_c.dtype == torch.float8_e4m3fn
    assert got_s.shape == ref_s.shape and got_s.dtype == torch.uint8
    # Padding scale rows past m must be zeroed.
    logical = _logical_r128c4(got_s, m, k)
    assert not bool(logical[m:].any()), "R128c4 padding rows hold non-zero scales"
    got = _dequant_r128c4(got_c, got_s)
    ref = _dequant_r128c4(ref_c, ref_s)
    rel = float((got - ref).norm() / ref.norm().clamp_min(1e-12))
    assert rel < 1e-2, f"relative dequant error {rel}"


@pytest.mark.parametrize("cell", op.CELLS, ids=[cell.why[:48] for cell in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    inter = spec["inter"]
    for rows in spec["rows"]:
        g = torch.Generator(device="cuda").manual_seed(cell.seed_base() + rows)
        x = (torch.randn(rows, 2 * inter, device="cuda", generator=g) * 2.0).to(torch.bfloat16)
        got_c, got_s = op(x)
        ref_c, ref_s = op.reference(x)
        _check_close(got_c, got_s, ref_c, ref_s)

    if spec["graph"]:
        rows = spec["rows"][-1]
        g = torch.Generator(device="cuda").manual_seed(cell.seed_base() + 1000)
        x = (torch.randn(rows, 2 * inter, device="cuda", generator=g) * 2.0).to(torch.bfloat16)
        op(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_c, out_s = op(x)
        x.copy_((torch.randn(rows, 2 * inter, device="cuda", generator=g) * 2.0).to(torch.bfloat16))
        graph.replay()
        ref_c, ref_s = op.reference(x)
        _check_close(out_c, out_s, ref_c, ref_s)


def test_guard_refusals() -> None:
    bad_cases = (
        torch.zeros(4, 256, dtype=torch.float32, device="cuda"),
        torch.zeros(4, 512, dtype=torch.bfloat16, device="cuda")[:, ::2],
        torch.zeros(2, 4, 256, dtype=torch.bfloat16, device="cuda"),
        torch.zeros(4, 128, dtype=torch.bfloat16, device="cuda"),
    )
    for bad_x in bad_cases:
        with validating(op), pytest.raises(ValueError):
            op(bad_x)
