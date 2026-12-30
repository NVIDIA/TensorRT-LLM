# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`hc_polled_fold` on SM107: the polled reduce, shared add and split entry boundary in one launch, bit for bit the ops
it replaces; `hc_polled_close` likewise for the stream close."""

import time

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_collapse import hc_collapse
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_polled_fold import (
    hc_polled_close,
    hc_polled_fold,
    polled_rows_sum,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (  # noqa: E501
    hc_post_collapse_norm,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
    hc_post_mapping,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)),
    reason="the fold kernel is SM107's",
)
NORM_EPS, HC, EXPERTS = 1e-6, 4, 384


def _inputs(n, k, d, cell):
    gen = gen_for(cell)
    vals = (torch.randn(n, k, d, generator=gen, device=DEV) * 0.3).bfloat16()
    ids = torch.randint(0, EXPERTS, (n, k), generator=gen, device=DEV, dtype=torch.int32)
    ids[::7, k - 1] = -1  # routes the plane does not carry: their cells never arrive
    ids[3::11, 0] = EXPERTS
    valid = (ids >= 0) & (ids < EXPERTS)
    vals[:, 0, :4] = -0.0  # signed zeros through the reduce and the add
    cells = torch.where(
        valid.unsqueeze(-1), ~vals.view(torch.int16), torch.zeros_like(vals.view(torch.int16))
    )
    shared = (torch.randn(n, d, generator=gen, device=DEV) * 0.25).bfloat16()
    shared[:, :2] = -0.0
    res = torch.randn(n, HC, d, generator=gen, device=DEV).bfloat16()
    pre = torch.rand(n, HC, generator=gen, device=DEV) + 0.05
    post = 2 * torch.rand(n, HC, generator=gen, device=DEV)
    comb = torch.softmax(torch.randn(n, HC, HC, generator=gen, device=DEV), dim=-1)
    w = (1 + 0.1 * torch.randn(d, generator=gen, device=DEV)).bfloat16()
    return cells.contiguous(), ids, valid, shared, res, post, comb, pre, w


def _two_launches(cells, ids, shared, res, post, comb, pre, w):
    x = torch.add(polled_rows_sum(cells, ids, EXPERTS), shared).to(torch.bfloat16)
    return hc_post_collapse_norm(x, res, post, comb, pre, w, NORM_EPS, mxfp8=True)


def _bits(out):
    res, h, (q, sf) = out
    return [res.view(torch.int16), h.view(torch.int16), q.view(torch.uint8), sf.view(torch.uint8)]


@pytest.mark.parametrize(
    "cell", hc_polled_fold.CELLS, ids=[c.why[:44] for c in hc_polled_fold.CELLS]
)
def test_fold_cells(cell, certifying):  # noqa: F811
    certifying(hc_polled_fold)
    s = cell.spec
    cells, ids, valid, shared, res, post, comb, pre, w = _inputs(s["n"], s["k"], s["d"], cell)
    want = _two_launches(cells.clone(), ids, shared, res, post, comb, pre, w)
    plane = cells.clone()
    got = hc_polled_fold(plane, ids, EXPERTS, shared, res, post, comb, pre, w, NORM_EPS)
    for a, b in zip(_bits(got), _bits(want)):
        assert torch.equal(a, b)
    # the valid slots' cells are consumed (zero: not arrived for the next launch), the others untouched
    assert torch.equal(plane[valid], torch.zeros_like(plane[valid]))
    assert torch.equal(plane[~valid], cells[~valid])
    ref = hc_polled_fold.reference(cells, ids, EXPERTS, shared, res, post, comb, pre, w, NORM_EPS)
    assert_within_ulp(got[0], ref[0], element_ulp=2.0, rms_ulp=0.2)


@pytest.mark.parametrize(
    "cell", hc_polled_close.CELLS, ids=[c.why[:44] for c in hc_polled_close.CELLS]
)
def test_close_cells(cell, certifying):  # noqa: F811
    certifying(hc_polled_close)
    s = cell.spec
    cells, ids, valid, shared, res, post, comb, pre, _ = _inputs(s["n"], s["k"], s["d"], cell)
    # the stream close it replaces: the reduce, the shared add, the post mapping and the collapse launches
    x = torch.add(polled_rows_sum(cells, ids, EXPERTS), shared).to(torch.bfloat16)
    want = hc_collapse(hc_post_mapping(x, res, post, comb), pre)
    plane = cells.clone()
    got = hc_polled_close(plane, ids, EXPERTS, shared, res, post, comb, pre)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert torch.equal(plane[valid], torch.zeros_like(plane[valid]))
    assert torch.equal(plane[~valid], cells[~valid])
    ref = hc_polled_close.reference(cells, ids, EXPERTS, shared, res, post, comb, pre)
    assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.2)


def test_late_cells_are_polled():
    """The fold starts before the plane's cells land: cells copied in by the copy engine after the host waits give the
    same bits as cells present from the start."""
    cell = hc_polled_fold.CELLS[0]
    s = cell.spec
    cells, ids, _, shared, res, post, comb, pre, w = _inputs(s["n"], s["k"], s["d"], cell)
    want = _two_launches(cells.clone(), ids, shared, res, post, comb, pre, w)
    plane = torch.zeros_like(cells)
    side = torch.cuda.Stream()
    torch.cuda.synchronize()
    got = hc_polled_fold(plane, ids, EXPERTS, shared, res, post, comb, pre, w, NORM_EPS)
    time.sleep(0.05)
    with torch.cuda.stream(side):
        plane.copy_(cells)  # a device-to-device copy: cudaMemcpyAsync on the copy engine
    torch.cuda.synchronize()
    for a, b in zip(_bits(got), _bits(want)):
        assert torch.equal(a, b)
