# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the mxfp8_swapab_gemm catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.modeling_v2.catalog.gemm.mxfp8_swapab_gemm import mxfp8_swapab_gemm as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "mxfp8_swapab_gemm requires a CUDA device"


def _make_mxfp8(rows: int, k: int, g: torch.Generator):
    vals = (torch.randn(rows, k, generator=g, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    lin = torch.randint(121, 127, (rows, k // 32), generator=g, device="cuda", dtype=torch.uint8)
    sw = torch.ops.trtllm.block_scale_interleave(lin).reshape(-1)
    return vals, sw


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    a, a_sf = _make_mxfp8(s["m"], s["k"], g)
    w, w_sf = _make_mxfp8(s["n"], s["k"], g)
    out = op(a, a_sf, w, w_sf)
    ref = op.reference(a, a_sf, w, w_sf)
    assert out.shape == (s["m"], s["n"]) and out.dtype == torch.bfloat16
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0, ulp=ULP[torch.bfloat16])


def test_guards_refuse_small_scale_and_bad_output_dtype() -> None:
    g = torch.Generator(device="cuda").manual_seed(11)
    a, a_sf = _make_mxfp8(4, 128, g)
    w, w_sf = _make_mxfp8(64, 128, g)
    with pytest.raises(AssertionError, match="scale buffers smaller"):
        with validating(op):
            op(a, a_sf[:-1].contiguous(), w, w_sf)
    with pytest.raises(AssertionError, match="bfloat16 output"):
        with validating(op):
            op(a, a_sf, w, w_sf, output_dtype=torch.float32)
