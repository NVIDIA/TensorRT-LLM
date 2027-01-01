# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the single-step Hyper-Connections entries: `hc_pre` (collapse of the hc residual copies), `hc_collapse`
(the engine's one-launch collapse), `hc_post` (expand a sub-layer output to hc copies and mix the residual in),
`hc_post_mapping` (the engine's `mhc_post_mapping`) and `hc_mixes` (the pre / post / Sinkhorn comb mixes).

Bands:

* collapse and post update: fp32 accumulation of at most 5 products vs float64, then one cast. fp32 outputs: 4 fp32
  ulp. bf16 outputs: `element_ulp` is in units of ULP[bf16] = 2**-8, the spacing at the top of a binade; a value at the
  bottom of a binade has spacing 2**-7 and the row maximum that scales the band can sit there, so one bf16 rounding
  step is up to 2 units (the 4097-row cells had 1-2 elements land one step apart). 2 units elementwise, 0.2 ulp RMS.
* `hc_mixes`: the reference is the whole batch in float64. Under IEEE fp32 the op's only error is the fp32
  accumulation of a K = hc * d product carried through a sigmoid / softmax / 20 normalizations, which contract errors:
  atol 2e-5 + rtol 2e-4. Under torch's TF32 default each product carries 2^-11 relative error: atol 5e-3.
"""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _precision import true_fp32_matmul  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_collapse import hc_collapse
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_mixes import hc_mixes
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post import hc_post
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (
    shared_add_pair,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
    hc_post_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pre import hc_pre

_SM10X = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10),
    reason="the mHC kernels are Blackwell (sm_10x) kernels",
)
# the engine's post mapping, certified on sm_10x and sm_120 (the RTX PRO 6000 target's boundaries)
_POST_MAPPING_ARCHS = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and (
            torch.cuda.get_device_capability()[0] == 10
            or torch.cuda.get_device_capability() == (12, 0)
        )
    ),
    reason="mhc_post_mapping is certified on sm_10x and sm_120",
)
_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="sm_103 (GB300)",
)

NORM_EPS, HC_EPS = 1e-6, 1e-6


def _assert_close_to_ref(got, ref):
    if got.dtype == torch.float32:
        assert_within_ulp(got, ref, element_ulp=4.0, rms_ulp=1.0)
    else:
        assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.2)


@pytest.mark.parametrize("cell", hc_pre.CELLS, ids=[c.why[:44] for c in hc_pre.CELLS])
def test_hc_pre_cells(cell, certifying):  # noqa: F811
    certifying(hc_pre)
    s = cell.spec
    gen = gen_for(cell)
    x = torch.randn(s["n"], s["hc"], s["d"], generator=gen, device=DEV).to(s["dtype"])
    pre = torch.rand(s["n"], s["hc"], generator=gen, device=DEV)
    got = hc_pre(x, pre)
    assert got.dtype == x.dtype and got.shape == (s["n"], s["d"])
    _assert_close_to_ref(got, hc_pre.reference(x, pre))


@_SM103
@pytest.mark.parametrize("cell", hc_collapse.CELLS, ids=[c.why[:44] for c in hc_collapse.CELLS])
def test_hc_collapse_cells(cell, certifying):  # noqa: F811
    """Also against `hc_pre` (the same function; the two differ at most in the fp32 summation order)."""
    certifying(hc_collapse)
    s = cell.spec
    gen = gen_for(cell)
    x = torch.randn(s["n"], s["hc"], s["d"], generator=gen, device=DEV).bfloat16()
    pre = torch.rand(s["n"], s["hc"], generator=gen, device=DEV)
    got = hc_collapse(x, pre)
    assert got.dtype == x.dtype and got.shape == (s["n"], s["d"])
    assert_within_ulp(got, hc_collapse.reference(x, pre), element_ulp=2.0, rms_ulp=0.2)
    assert_within_ulp(got, hc_pre(x, pre), element_ulp=2.0, rms_ulp=0.2)


@_SM103
def test_hc_collapse_refuses_a_strided_residual():
    """The kernel reads the residual as dense `[n, hc, d]` rows: a transposed view would be read as other rows."""
    x = torch.zeros(2, 4, 8, device=DEV).bfloat16()
    hc_collapse.is_valid(x, torch.zeros(2, 4, device=DEV))
    with pytest.raises(AssertionError):
        hc_collapse.is_valid(x.transpose(0, 1), torch.zeros(4, 2, device=DEV))


def _post_inputs(n, hc, d, dtype, gen):
    x = torch.randn(n, d, generator=gen, device=DEV).to(dtype)
    res = torch.randn(n, hc, d, generator=gen, device=DEV).to(dtype)
    post = 2 * torch.rand(n, hc, generator=gen, device=DEV)
    comb = torch.softmax(torch.randn(n, hc, hc, generator=gen, device=DEV), dim=-1)
    return x, res, post, comb


@pytest.mark.parametrize("cell", hc_post.CELLS, ids=[c.why[:44] for c in hc_post.CELLS])
def test_hc_post_cells(cell, certifying):  # noqa: F811
    certifying(hc_post)
    s = cell.spec
    args = _post_inputs(s["n"], s["hc"], s["d"], s["dtype"], gen_for(cell))
    got = hc_post(*args)
    assert got.dtype == args[0].dtype and got.shape == args[1].shape
    _assert_close_to_ref(got, hc_post.reference(*args))


@_POST_MAPPING_ARCHS
@pytest.mark.parametrize(
    "cell", hc_post_mapping.CELLS, ids=[c.why[:44] for c in hc_post_mapping.CELLS]
)
def test_hc_post_mapping_cells(cell, certifying):  # noqa: F811
    """With an FFN's (routed, shared) pair, also the bits of `torch.add` followed by the C++ post mapping."""
    s = cell.spec
    if s.get("pair") and torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the pair's one-launch post update is an sm_10x kernel")
    certifying(hc_post_mapping)
    gen = gen_for(cell)
    args = _post_inputs(s["n"], s["hc"], s["d"], torch.bfloat16, gen)
    if s.get("pair"):
        routed = torch.randn(s["n"], s["d"], generator=gen, device=DEV).bfloat16()
        summed = hc_post_mapping(torch.add(routed, args[0]), *args[1:])
        args = (shared_add_pair(routed, args[0]), *args[1:])
    got, ref = hc_post_mapping(*args), hc_post_mapping.reference(*args)
    assert got.dtype == torch.bfloat16 and got.shape == args[1].shape
    if s["n"] == 0:
        return
    assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.2)
    if s.get("pair"):
        assert torch.equal(got, summed)


@pytest.mark.parametrize(
    "op",
    [hc_post, pytest.param(hc_post_mapping, marks=_POST_MAPPING_ARCHS)],
    ids=["hc_post", "hc_post_mapping"],
)
def test_comb_is_indexed_source_then_destination(op):
    """Copy 0 feeds only copy 1: out[:, 1] = residual[:, 0], everything else zero (a transposed comb would pass a
    symmetric reference check)."""
    res = torch.randn(3, 4, 64, device=DEV).bfloat16()
    comb = torch.zeros(3, 4, 4, device=DEV)
    comb[:, 0, 1] = 1.0
    out = op(torch.zeros(3, 64, device=DEV).bfloat16(), res, torch.zeros(3, 4, device=DEV), comb)
    assert torch.equal(out[:, 1], res[:, 0]) and not out[:, 0].any() and not out[:, 2:].any()


def _mixes_inputs(n, hc, d, cell):
    gen = gen_for(cell)
    x = torch.randn(n, hc, d, generator=gen, device=DEV).bfloat16()
    mix = (2 + hc) * hc
    fn = torch.randn(mix, hc * d, generator=gen, device=DEV) * (
        2.0 / (hc * d) ** 0.5
    )  # mixes of order 2
    scale = torch.tensor([0.5, 0.5, 0.5], device=DEV)
    base = torch.randn(mix, generator=gen, device=DEV) * 0.1
    return x, fn, scale, base


@pytest.mark.parametrize("cell", hc_mixes.CELLS, ids=[c.why[:44] for c in hc_mixes.CELLS])
def test_hc_mixes_cells(cell, certifying):  # noqa: F811
    certifying(hc_mixes)
    s = cell.spec
    x, fn, scale, base = _mixes_inputs(s["n"], s["hc"], s["d"], cell)
    args = (x, fn, scale, base, s["hc"], s["iters"], NORM_EPS, HC_EPS)
    with true_fp32_matmul():
        got = hc_mixes(*args)
        ref = hc_mixes.reference(*args)
    n, hc = s["n"], s["hc"]
    assert [t.shape for t in got] == [(n, hc), (n, hc), (n, hc, hc)]
    assert all(t.dtype == torch.float32 for t in got)
    for g, r in zip(got, ref):
        torch.testing.assert_close(g, r, atol=2e-5, rtol=2e-4)


def test_hc_mixes_default_matmul_policy_is_bounded():
    """Under torch's TF32 default (what a target runs with) the mixes stay within atol 5e-3."""
    cell = hc_mixes.CELLS[1]
    x, fn, scale, base = _mixes_inputs(5, 4, 5120, cell)
    args = (x, fn, scale, base, 4, 20, NORM_EPS, HC_EPS)
    ref = hc_mixes.reference(*args)
    matmul = torch.backends.cuda.matmul
    prev = matmul.fp32_precision
    try:
        matmul.fp32_precision = "tf32"
        got = hc_mixes(*args)
    finally:
        matmul.fp32_precision = prev
    for g, r in zip(got, ref):
        torch.testing.assert_close(g, r, atol=5e-3, rtol=0)
