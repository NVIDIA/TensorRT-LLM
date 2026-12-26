# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cute_dsl_fp8_gemm_blackwell catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.cute_dsl_fp8_gemm_blackwell import _ceil_blocks
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cute_dsl_fp8_gemm_blackwell import (
    cute_dsl_fp8_gemm_blackwell as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "cute_dsl_fp8_gemm_blackwell requires a CUDA device"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    m, n, k = s["m"], s["n"], s["k"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = (2.0 * torch.randn(m, k, generator=g, device="cuda")).to(torch.float8_e4m3fn)
    x_sf = 0.5 + torch.rand(_ceil_blocks(k), m, generator=g, device="cuda")
    w = torch.randn(n, k, generator=g, device="cuda").to(torch.float8_e4m3fn)
    w_sf = (0.5 + torch.rand(_ceil_blocks(n), _ceil_blocks(k), generator=g, device="cuda")) / k**0.5
    out = op(x, w, x_sf, w_sf)
    ref = op.reference(x, w, x_sf, w_sf)
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0, ulp=ULP[torch.bfloat16])


def test_guards_refuse_transposed_input_scale() -> None:
    g = torch.Generator(device="cuda").manual_seed(3)
    m, n, k = 32, 256, 512
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.float8_e4m3fn)
    w = torch.randn(n, k, generator=g, device="cuda").to(torch.float8_e4m3fn)
    x_sf_bad = torch.ones(m, _ceil_blocks(k), dtype=torch.float32, device="cuda")
    w_sf = torch.ones(_ceil_blocks(n), _ceil_blocks(k), dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="input_scale must be"):
        with validating(op):
            op(x, w, x_sf_bad, w_sf)
