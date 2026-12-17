# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the fp8_quantize_1x128 catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp8_quantize_1x128 import (
    BLOCK,
    block_scales,
)
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp8_quantize_1x128 import (
    fp8_quantize_1x128 as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying  # noqa: E402,F401

if not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107):
    pytest.skip(
        "fp8_quantize_1x128 SM100-family layout requires SM100/SM103/SM107",
        allow_module_level=True,
    )

_SCALE_ULP_GATE = 4
_TIE_REL_GATE = 2.0 * 2.0**-23


def _ordinal(codes: torch.Tensor) -> torch.Tensor:
    b = codes.view(torch.uint8).int()
    return torch.where(b >= 128, -(b & 0x7F), b & 0x7F)


def _build(spec: dict, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(spec["rows"], spec["cols"], generator=g, device="cuda") * 3.0).to(
        torch.bfloat16
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    x = _build(s, seed=zlib.crc32(cell.why.encode()) % 2**31)
    data, scales = op(x, s["use_ue8m0"])
    ref_data, ref_scales = op.reference(x, s["use_ue8m0"])

    assert data.shape == ref_data.shape and data.dtype == torch.float8_e4m3fn
    assert scales.shape == ref_scales.shape and scales.dtype == torch.float32
    assert scales.is_contiguous()
    ulp = (
        scales.contiguous().view(torch.int32).long()
        - ref_scales.contiguous().view(torch.int32).long()
    )
    assert int(ulp.abs().max()) <= _SCALE_ULP_GATE
    step = (_ordinal(data) - _ordinal(ref_data)).abs()
    assert int(step.max()) <= 1, f"code {int(step.max())} e4m3 steps off"

    diff = data.float() != ref_data.float()
    if bool(diff.any()):
        qs, _ = block_scales(x, s["use_ue8m0"])
        prod = x.float() * qs.repeat_interleave(BLOCK, dim=1)[:, : x.shape[1]]
        mid = ((data.float() + ref_data.float()) / 2.0).double()
        rel = ((prod.double()[diff] - mid[diff]).abs() / mid[diff].abs()).max().item()
        assert rel <= _TIE_REL_GATE, f"code miss {rel:.3e} from midpoint is not a rounding tie"
