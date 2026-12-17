# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cute_dsl_bf16_gemm_blackwell catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.cute_dsl_bf16_gemm_blackwell import (
    cute_dsl_bf16_gemm_blackwell as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "cute_dsl_bf16_gemm_blackwell requires a CUDA device"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = (torch.randn(spec["m"], spec["k"], generator=g, device="cuda") * 0.5).bfloat16()
    w = (torch.randn(spec["n"], spec["k"], generator=g, device="cuda") * 0.1).bfloat16()
    out = torch.empty((spec["m"], spec["n"]), dtype=spec["out_dtype"], device="cuda")
    got = op(x, w, out)
    ref = op.reference(x, w, out)
    assert got is out
    if spec["out_dtype"] == torch.float32:
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
    else:
        assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=1.0, ulp=ULP[torch.bfloat16])


def test_guards_refuse_wrong_output_shape_and_dtype() -> None:
    x = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(16, 64, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="output shape"):
        with validating(op):
            op(x, w, torch.empty((4, 32), dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(AssertionError, match="bfloat16 or float32"):
        with validating(op):
            op(x, w, torch.empty((4, 16), dtype=torch.float16, device="cuda"))
