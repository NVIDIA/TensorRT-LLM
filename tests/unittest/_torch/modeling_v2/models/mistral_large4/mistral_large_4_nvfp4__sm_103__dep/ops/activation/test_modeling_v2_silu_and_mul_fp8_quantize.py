# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 GPU test for the sm_103 dep target's silu_and_mul_fp8_quantize entry."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.activation.silu_and_mul_fp8_quantize import (  # noqa: E501
    silu_and_mul_fp8_quantize as op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E501
    _per_element_scale,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires GB300/SM103",
)


def _dequant(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    m, k = codes.shape
    return codes.float() * _per_element_scale(scale, m, k)


def _check_close(
    got_c: torch.Tensor, got_s: torch.Tensor, ref_c: torch.Tensor, ref_s: torch.Tensor
):
    assert got_c.shape == ref_c.shape and got_c.dtype == torch.float8_e4m3fn
    assert got_s.shape == ref_s.shape and got_s.dtype == torch.int32
    assert got_s.stride() == (1, (got_c.shape[0] + 3) // 4 * 4)
    got = _dequant(got_c, got_s)
    ref = _dequant(ref_c, ref_s)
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
        torch.zeros(4, 64, dtype=torch.float32, device="cuda"),
        torch.zeros(4, 128, dtype=torch.bfloat16, device="cuda")[:, ::2],
        torch.zeros(2, 4, 64, dtype=torch.bfloat16, device="cuda"),
        torch.zeros(4, 30, dtype=torch.bfloat16, device="cuda"),
    )
    for bad_x in bad_cases:
        with validating(op), pytest.raises(ValueError):
            op(bad_x)
