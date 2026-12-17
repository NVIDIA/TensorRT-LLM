# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the fp8_quantize_1x128_packed_ue8m0 catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp8_quantize_1x128_packed_ue8m0 import (
    fp8_quantize_1x128_packed_ue8m0 as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107):
    pytest.skip(
        "fp8_quantize_1x128_packed_ue8m0 requires SM100/SM103/SM107", allow_module_level=True
    )


def _activation(m: int, k: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    nb = k // 128
    x = torch.randn(m, nb, 128, device="cuda", generator=g).to(torch.bfloat16).float()
    sh = torch.randint(-20, 21, (m, nb, 1), device="cuda", generator=g).float()
    return (x * torch.exp2(sh)).reshape(m, k).to(torch.bfloat16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    x = _activation(s["m"], s["k"], seed=zlib.crc32(cell.why.encode()) % 2**31)
    codes, scale = op(x, s["use_r128c4_layout"])
    ref_codes, ref_scale = op.reference(x, s["use_r128c4_layout"])

    assert codes.dtype == torch.float8_e4m3fn and codes.is_contiguous()
    assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert scale.dtype == ref_scale.dtype
    assert scale.shape == ref_scale.shape
    assert scale.stride() == ref_scale.stride()
    assert torch.equal(scale, ref_scale)


def test_guards_refuse_empty_and_misaligned() -> None:
    empty = torch.empty(0, 128, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="M must be positive"):
        with validating(op):
            op(empty, False)

    misaligned = torch.randn(4, 136, dtype=torch.bfloat16, device="cuda")[:, 1:-7].contiguous()
    if misaligned.data_ptr() % 16 != 0:
        with pytest.raises(AssertionError, match="16-byte aligned"):
            with validating(op):
                op(misaligned, False)
