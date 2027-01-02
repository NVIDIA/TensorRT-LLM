# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep16 target's SM107 FP32 K-plane O-B -> mHC FFN-entry boundary (`ob_mhc_kplane`)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # _v41_util
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))  # _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_107__dep16.ops.residual.ob_mhc_kplane import (  # noqa: E402,E501
    ob_mhc_kplane,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (  # noqa: E402,E501
    _quantized_gemm,
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modules.linear import mxfp8_quantize_activation  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 FP32 K-plane O-B -> mHC fusion",
)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return (
        (a.float() - b.float()).square().mean().sqrt() / b.float().square().mean().sqrt()
    ).item()


def _assert_within_one_ulp_of_y(res_got, res_ref, h_got, h_ref, args):
    """Only y's FP32 K-sum order moves: y within one BF16 ulp, the residual within that ulp times |post| plus its own
    rounding, both within rel_rms 1e-4."""
    eps = torch.finfo(torch.bfloat16).eps
    y = _quantized_gemm(*args[:5]).float()
    post = args[6].float()
    got, ref = res_got.float(), res_ref.float()
    bound = (
        eps * (torch.maximum(got.abs(), ref.abs()) + post.abs()[:, :, None] * y.abs()[:, None, :])
        + 1e-6
    )
    excess = ((got - ref).abs() - bound).max().item()
    assert excess <= 0, f"residual beyond 1 BF16 ulp of y by {excess}"
    assert _rel(res_got, res_ref) <= 1e-4, _rel(res_got, res_ref)
    assert _rel(h_got, h_ref) <= 1e-4, _rel(h_got, h_ref)


def _inputs(m: int, gen: torch.Generator):
    n, k = 5120, 8192
    x = (torch.randn(m, k, generator=gen, device=DEV) * 0.25).bfloat16()
    o_lat, o_lat_sf = mxfp8_quantize_activation(x)
    wo_b = (torch.randn(n, k, generator=gen, device=DEV) * 0.2).to(torch.float8_e4m3fn).contiguous()
    # Non-uniform UE8M0 weight scales (2^-8..2^-4), as a checkpoint's are
    wo_b_sw = mxfp8_swizzled_scales(
        torch.randint(119, 124, (n, k // 32), generator=gen, device=DEV, dtype=torch.uint8)
    )
    alpha = torch.ones(1, dtype=torch.float32, device=DEV)
    res = (torch.randn(m, 4, n, generator=gen, device=DEV) * 0.25).bfloat16()
    post = torch.rand(m, 4, generator=gen, device=DEV, dtype=torch.float32) * 0.5
    comb = torch.randn(m, 4, 4, generator=gen, device=DEV, dtype=torch.float32) * 0.25
    pre = torch.rand(m, 4, generator=gen, device=DEV, dtype=torch.float32) * 0.5
    norm_w = (torch.randn(n, generator=gen, device=DEV) * 0.2 + 1.0).bfloat16()
    return o_lat, o_lat_sf, wo_b, wo_b_sw, alpha, res, post, comb, pre, norm_w, 1e-6


def _check(got, ref, args, m):
    (res_got, h_got), (res_ref, h_ref) = got, ref
    assert res_got.shape == res_ref.shape and h_got.shape == h_ref.shape
    assert _rel(res_got, res_ref) < 5e-4, _rel(res_got, res_ref)
    assert _rel(h_got, h_ref) < 5e-4, _rel(h_got, h_ref)
    if m > 192:
        _assert_within_one_ulp_of_y(res_got, res_ref, h_got, h_ref, args)


@pytest.mark.parametrize("cell", ob_mhc_kplane.CELLS, ids=[c.why[:48] for c in ob_mhc_kplane.CELLS])
@torch.inference_mode()
def test_cells(cell, certifying):  # noqa: F811
    certifying(ob_mhc_kplane)
    s, gen = cell.spec, gen_for(cell)
    m = s["m"]
    args = _inputs(m, gen)
    raw = s.get("residual_after_wait", False)
    with validating(ob_mhc_kplane):
        got = ob_mhc_kplane(*args, residual_after_wait=raw)
    _check(got, ob_mhc_kplane.reference(*args, residual_after_wait=raw), args, m)


def test_refuses_out_of_range_rows():
    gen = torch.Generator(device=DEV).manual_seed(17)
    args = _inputs(32, gen)
    with pytest.raises(AssertionError, match="outside 33..276"):
        ob_mhc_kplane.is_valid(*args)
    args = _inputs(277, gen)
    with pytest.raises(AssertionError, match="outside 33..276"):
        ob_mhc_kplane.is_valid(*args)
