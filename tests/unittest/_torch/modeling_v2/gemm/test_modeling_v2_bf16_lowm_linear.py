# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the bf16_lowm_linear catalog entry."""

from __future__ import annotations

import zlib
from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.bf16_lowm_linear import Bf16LowmLinear
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bf16_lowm_linear import bf16_lowm_linear as op
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import GemmWeights

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "bf16_lowm_linear requires a CUDA device"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = (torch.randn(spec["m"], spec["k"], generator=g, device="cuda") * 0.5).bfloat16()
    w = (torch.randn(spec["n"], spec["k"], generator=g, device="cuda") * 0.1).bfloat16()
    out = op(x, w, out_dtype=spec["out_dtype"])
    ref = op.reference(x, w, out_dtype=spec["out_dtype"])
    assert out.shape == (spec["m"], spec["n"])
    assert out.dtype == spec["out_dtype"]
    if spec["out_dtype"] == torch.float32:
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    else:
        assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=1.0, ulp=ULP[torch.bfloat16])


def test_guards_refuse_bad_rows_and_unaligned_k() -> None:
    x = torch.randn(2, 64, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(16, 64, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="1 <= M <= 64"):
        with validating(op):
            op(torch.randn(65, 64, dtype=torch.bfloat16, device="cuda"), w)
    with pytest.raises(AssertionError, match="multiple of 64"):
        with validating(op):
            op(
                torch.randn(2, 96, dtype=torch.bfloat16, device="cuda"),
                torch.randn(16, 96, dtype=torch.bfloat16, device="cuda"),
            )
    with pytest.raises(AssertionError, match="contiguous"):
        with validating(op):
            op(x, torch.randn(16, 128, dtype=torch.bfloat16, device="cuda")[:, :64])

    layout = Bf16LowmLinear.weight_layout()
    bundle = GemmWeights(weight=w, hidden_size=64, out_features=16, layout=layout)
    with validating(op):
        out_b = op(x, None, weights=bundle)
    torch.testing.assert_close(out_b, op.reference(x, None, weights=bundle), rtol=1e-4, atol=1e-4)
    bad_bundle = replace(bundle, layout=replace(layout, weight_order="col_major"))
    with pytest.raises(AssertionError, match="GEMM weight layout mismatch"):
        with validating(op):
            op(x, None, weights=bad_bundle)
    with pytest.raises(AssertionError, match="disagrees with weights.hidden_size"):
        with validating(op):
            op(torch.randn(2, 128, dtype=torch.bfloat16, device="cuda"), None, weights=bundle)
