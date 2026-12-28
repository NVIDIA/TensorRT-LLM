# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 GPU reference, CUDA-graph, and guard tests for silu_and_mul_fp8_quantize_1x128_packed_ue8m0."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.activation.silu_and_mul_fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    silu_and_mul_fp8_quantize_1x128_packed_ue8m0 as op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    scale_leading_dim,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="silu_and_mul_fp8_quantize_1x128_packed_ue8m0 requires an SM100-family GPU",
)


def _dequant(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    m, n = codes.shape
    shifts = torch.tensor((0, 8, 16, 24), dtype=torch.int32, device=scale.device)
    exps = ((scale.contiguous().unsqueeze(-1) >> shifts) & 0xFF).reshape(m, -1)[:, : n // 128]
    sf = (exps << 23).view(torch.float32).repeat_interleave(128, dim=1)
    return codes.float() * sf


def _check_close(
    actual: tuple[torch.Tensor, torch.Tensor],
    ref: tuple[torch.Tensor, torch.Tensor],
) -> None:
    codes, scale = actual
    ref_codes, ref_scale = ref
    m, n = ref_codes.shape
    assert codes.dtype == torch.float8_e4m3fn and codes.shape == (m, n) and codes.is_contiguous()
    assert scale.dtype == torch.int32 and scale.shape == ref_scale.shape
    assert scale.stride() == (1, scale_leading_dim(m))
    got_f = _dequant(codes, scale)
    ref_f = _dequant(ref_codes, ref_scale)
    rel_l2 = float((got_f - ref_f).norm() / ref_f.norm().clamp_min(1e-12))
    assert rel_l2 < 1e-2, f"relative L2 {rel_l2} exceeds 1e-2"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:56] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    m, n = cell.spec["m"], cell.spec["n"]
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    x = torch.randn((m, 2 * n), dtype=torch.bfloat16, device="cuda", generator=g)
    actual = op(x)
    ref = op.reference(x)
    _check_close(actual, ref)

    if cell.spec.get("graph"):
        op(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_codes, g_scale = op(x)
        x.copy_(torch.randn((m, 2 * n), dtype=torch.bfloat16, device="cuda", generator=g))
        graph.replay()
        torch.cuda.synchronize()
        _check_close((g_codes, g_scale), op.reference(x))


def test_guard_refuses_invalid_inputs() -> None:
    x = torch.randn((4, 256), dtype=torch.bfloat16, device="cuda")
    with validating(op):
        with pytest.raises(ValueError, match="bfloat16"):
            op(x.float())
        with pytest.raises(ValueError, match="contiguous"):
            op(x[:, ::2])
        with pytest.raises(ValueError, match="multiple of 32"):
            op(torch.randn((4, 24), dtype=torch.bfloat16, device="cuda"))
