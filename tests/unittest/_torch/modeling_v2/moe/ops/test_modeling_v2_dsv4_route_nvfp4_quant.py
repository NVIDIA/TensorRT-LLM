# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dsv4_route_nvfp4_quant catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.moe.dsv4_route_nvfp4_quant import (
    dsv4_route_nvfp4_quant as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "dsv4_route_nvfp4_quant requires a CUDA device"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    logits = torch.randn((s["n"], s["experts"]), dtype=torch.float32, device="cuda", generator=g)
    bias = torch.randn((s["experts"],), dtype=torch.float32, device="cuda", generator=g) * 0.05
    x = torch.randn((s["n"], s["hidden"]), dtype=torch.bfloat16, device="cuda", generator=g)
    gs = torch.tensor([s["scale"]], dtype=torch.float32, device="cuda")

    ids, weights, xq, xsf = op(logits, bias, x, gs, s["top_k"], 2.5)
    ref_ids, ref_weights, ref_xq, ref_xsf = op.reference(logits, bias, x, gs, s["top_k"], 2.5)
    assert ids.shape == ref_ids.shape and weights.shape == ref_weights.shape
    for row in range(s["n"]):
        assert set(ids[row].tolist()) == set(ref_ids[row].tolist())
    torch.testing.assert_close(
        weights.float().sort(dim=-1).values,
        ref_weights.float().sort(dim=-1).values,
        rtol=1e-2,
        atol=1e-2,
    )
    assert torch.equal(xsf, ref_xsf)
    fp4_xq, fp4_xsf = torch.ops.trtllm.fp4_quantize(x, gs, 16, False, False)
    assert torch.equal(xq, fp4_xq.view(torch.uint8))
    assert torch.equal(xsf, fp4_xsf.view(x.shape[0], -1))
    mismatch_rate = float((xq != ref_xq).float().mean())
    assert mismatch_rate < 1e-3, f"e2m1 tie mismatch rate {mismatch_rate:.3e}"


def test_guards_refuse_bad_dtypes_and_hidden_alignment() -> None:
    logits = torch.randn((2, 128), dtype=torch.float32, device="cuda")
    bias = torch.zeros((128,), dtype=torch.float32, device="cuda")
    x = torch.randn((2, 64), dtype=torch.bfloat16, device="cuda")
    gs = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError):
        with validating(op):
            op(logits, bias, x[:, :56].contiguous(), gs, 4, 1.0)
    with pytest.raises(AssertionError):
        with validating(op):
            op(logits.bfloat16(), bias, x, gs, 4, 1.0)
