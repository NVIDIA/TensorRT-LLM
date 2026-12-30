# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`dsv4_router_gemm_topk` (SM107's one-launch prefill router): bitwise the `cublas_mm` + `dsv4_route` pair, eagerly and
from a CUDA graph, ties included; picks against the fp32 reference."""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.dsv4_route_nvfp4_quant import (
    dsv4_route,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.dsv4_router_gemm_topk import (
    MIN_ROWS,
    dsv4_router_gemm_topk,
    dsv4_router_gemm_topk_min_rows,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or dsv4_router_gemm_topk_min_rows(torch.cuda.current_device(), 5120, 384, 6) is None,
    reason="SM107 with the Rubin CuTe DSL",
)


def _inputs(s, gen, ties: bool):
    x = (torch.randn(s["n"], s["hidden"], generator=gen, device=DEV) * 2).bfloat16()
    w = (torch.randn(s["experts"], s["hidden"], generator=gen, device=DEV) * 0.02).bfloat16()
    bias = torch.randn(s["experts"], generator=gen, device=DEV) * 0.05
    if ties:  # expert pairs with equal logits and biases, across the halves too
        w[1::2] = w[0::2]
        bias[1::2] = bias[0::2]
        half = s["experts"] // 2
        w[half::7] = w[0:half:7]
        bias[half::7] = bias[0:half:7]
    return x, w, bias


def _mv2_pair(x, w, bias, top_k, scale):
    logits = cublas_mm(x, w.t(), None, torch.float32)
    return dsv4_route(logits, bias, top_k, scale, x.shape[1], torch.float32)


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize(
    "cell", dsv4_router_gemm_topk.CELLS, ids=[c.why[:44] for c in dsv4_router_gemm_topk.CELLS]
)
def test_router_gemm_topk_cells(cell, ties, certifying):  # noqa: F811
    certifying(dsv4_router_gemm_topk)
    s = cell.spec
    x, w, bias = _inputs(s, gen_for(cell, int(ties)), ties)
    assert x.shape[0] >= MIN_ROWS
    ids, wts = dsv4_router_gemm_topk(x, w, bias, s["top_k"], s["scale"])
    want_ids, want_w = _mv2_pair(x, w, bias, s["top_k"], s["scale"])
    assert torch.equal(ids, want_ids) and torch.equal(wts, want_w.float())
    # against the fp32 reference: only rows whose k-th and (k+1)-th scores are within the GEMM's FP32 summation noise
    # may swap one pick; exact ties are left to the bitwise gate above
    ref_ids, ref_w = dsv4_router_gemm_topk.reference(x, w, bias, s["top_k"], s["scale"])
    if not ties:
        same = (ids.sort(-1)[0] == ref_ids.sort(-1)[0]).all(-1)
        assert same.float().mean().item() > 0.999, same.float().mean().item()
        torch.testing.assert_close(
            wts[same].sort(-1)[0], ref_w[same].sort(-1)[0], rtol=1e-5, atol=1e-6
        )


def test_router_gemm_topk_rejects_unserved_shapes():
    dev = torch.cuda.current_device()
    assert dsv4_router_gemm_topk_min_rows(dev, 5120, 384, 6) == MIN_ROWS
    assert dsv4_router_gemm_topk_min_rows(dev, 5120, 256, 6) is None
    assert dsv4_router_gemm_topk_min_rows(dev, 4096, 384, 6) is None
    assert dsv4_router_gemm_topk_min_rows(dev, 5120, 384, 8) is None
    cell = dsv4_router_gemm_topk.CELLS[0]
    x, w, bias = _inputs(dict(cell.spec, experts=256), gen_for(cell), False)
    with pytest.raises(AssertionError):
        dsv4_router_gemm_topk.is_valid(x, w, bias, 6, 2.5)
