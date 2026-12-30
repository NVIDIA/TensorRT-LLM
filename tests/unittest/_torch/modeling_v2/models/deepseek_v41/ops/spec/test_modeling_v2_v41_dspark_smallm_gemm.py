# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the DeepSeek-V4.1 v41_dspark_smallm_gemm: the DSpark draft's BF16 wq_b and grouped wo_a at attention-DP
rows on one SM107 small-M GEMM launch."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.spec.dspark_smallm_gemm import (
    WO_A,
    WQ_B,
    stock,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.spec.dspark_smallm_gemm import (
    v41_dspark_smallm_gemm as op,
)

if (
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or not op.available()
):
    pytest.skip("v41_dspark_smallm_gemm requires SM107 and the CuTe DSL", allow_module_level=True)

SHAPES = {"wq_b": WQ_B, "wo_a": WO_A}


def _bits(a, b):
    return int((a.view(torch.int16) != b.view(torch.int16)).sum().item())


def _operands(shape, rows, seed, dist="normal", x_stride=None, out_stride=None):
    n, k, groups = SHAPES[shape]
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(groups * n, k, generator=g, device="cuda") * 0.02).bfloat16().contiguous()
    xs = x_stride or groups * k
    xbuf = torch.randn(rows, xs, generator=g, device="cuda")
    if dist == "heavy":
        xbuf = xbuf * torch.exp(2 * torch.randn(rows, xs, generator=g, device="cuda"))
        w = (
            (w.float() * torch.exp(torch.randn(w.shape, generator=g, device="cuda")))
            .bfloat16()
            .contiguous()
        )
    elif dist == "positive":
        xbuf = torch.rand(rows, xs, generator=g, device="cuda")
    x = xbuf.bfloat16()[:, : groups * k]
    os_ = out_stride or groups * n
    out = torch.full((rows, os_), float("nan"), device="cuda", dtype=torch.bfloat16)[
        :, : groups * n
    ]
    ref = torch.empty((rows, groups * n), device="cuda", dtype=torch.bfloat16)
    return x, w, out, ref, groups


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
@pytest.mark.parametrize("dist", ["normal", "heavy", "positive"])
def test_cells_bitwise_vs_stock(cell, dist):
    spec = cell.spec
    x, w, out, ref, groups = _operands(
        spec["shape"],
        spec["rows"],
        cell.seed_base(),
        dist,
        spec.get("x_stride"),
        spec.get("out_stride"),
    )
    assert op.takes(x, w, out, groups)
    op.is_valid(x, w, out, groups)
    op(x, w, out, groups)
    stock(x.contiguous(), w, ref, groups)
    torch.cuda.synchronize()
    assert _bits(out, ref) == 0
    # both within one BF16 ulp of the true-FP32 product (the stock and the op differ from it in rounding order only)
    true = op.reference(x, w, out, groups).float()
    m = x.shape[0]
    n, k = w.shape[0] // groups, w.shape[1]
    absprod = (
        torch.bmm(
            x.float().abs().view(m, groups, k).transpose(0, 1),
            w.float().abs().view(groups, n, k).transpose(1, 2),
        )
        .transpose(0, 1)
        .reshape(m, groups * n)
    )
    # one BF16 ulp of the result plus the FP32 summation-order error (relative to the sum of |products|)
    tol = true.abs() * 2.0**-7 + absprod * 2.0**-18
    assert bool(((out.float() - true).abs() <= tol).all())
