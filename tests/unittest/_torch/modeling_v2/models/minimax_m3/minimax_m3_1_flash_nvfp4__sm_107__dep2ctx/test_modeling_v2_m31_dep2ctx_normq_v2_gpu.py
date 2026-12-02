# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP2CTX_NORMQ's two boundary forms that no op wraps, against plain-PyTorch references. GPU (SM107).

- residual None (the left-out norm's materialization): the RMSNorm of the summed rows, which it does not write.
- DEP2CTX_TOPK_FOLD: minimax_m31_ctx_boundary_normq_topk's new residual is the top-k reduce plus the shared and residual
  adds (on FP32-subnormal, +-65504, signed-zero and infinite stress rows: no flush to zero), its norm the RMSNorm of
  that new residual, its MXFP8 rows the MXFP8 quantize of that norm (the catalog reference), at 1 .. 16384 rows, PDL
  on; the plane, the scores and the residual are not written.

The ring boundary and its out form (every flavor, the stage and its tail) are the ``m31_dep2ctx_boundary_norm`` op's
kernels and are held to its reference over its CELLS in ``norm/test_modeling_v2_m31_dep2ctx_boundary_norm.py``.
"""

import pytest
import torch

import tensorrt_llm  # noqa: F401
import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import Mxfp8Quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep2ctx import (  # noqa: E501
    native_ops,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

H = 6144
EPS = 1e-6
TOPK = 4
RSF = 2.0

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")


class _Ops:
    """The dep2ctx target's native ops, then the family's shared ones."""

    def __getattr__(self, name):
        for ops in (native_ops, family_ops()):
            if hasattr(ops, name):
                return getattr(ops, name)
        raise AttributeError(f"neither the dep2ctx target nor the family library has {name}")


_ops = _Ops()


def _bf16(rows, cols, kind, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, cols, device="cuda", generator=gen)
    if kind == "stress":
        e = torch.randint(-12, 13, (rows, cols // 32, 1), device="cuda", generator=gen).float()
        x = (x.view(rows, cols // 32, 32) * torch.exp2(e)).view(rows, cols)
    return x.to(torch.bfloat16)


def _u8(t):
    return t.contiguous().view(torch.uint8).reshape(-1)


def _inputs(rows, kind, seed):
    x, r = _bf16(rows, H, kind, seed), _bf16(rows, H, "randn", seed + 1)
    w = (
        torch.rand(H, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed + 2))
        + 0.5
    ).to(torch.bfloat16)
    return x, r, w


def _rmsnorm(rows: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """fp32 RMSNorm of BF16 rows, rounded once to BF16."""
    x = rows.float()
    return (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS) * w.float()).to(
        torch.bfloat16
    )


def _scale_bytes(rows: int) -> int:
    return (rows + 127) // 128 * 128 * (H // 32)


def _swizzled_at(rows: torch.Tensor, groups: int) -> torch.Tensor:
    """Byte index of each (row, 32-column group) UE8M0 scale of ``rows`` in the 128 x 4 swizzled tiles."""
    r = rows.view(-1, 1)
    k = torch.arange(groups, device=rows.device).view(1, -1)
    tile = (groups + 3) // 4 * 512
    return (r // 128) * tile + (k // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + k % 4


# Tolerance of a norm against _rmsnorm: atol=2**-126, rtol=2**-6 (two bf16 ulps). Both normalize the same BF16 rows in
# fp32 (the sum of squares in another order and rsqrtf's approximation: a few fp32 ulps) and round to BF16; a kernel
# that rounds x * rstd before the weight multiply rounds twice: at most two ulps. A norm below the smallest normal may
# be flushed to zero by FTZ arithmetic: under 2**-126, invisible next to a row of unit RMS.
_NORM_ATOL, _NORM_RTOL = 2.0**-126, 2.0**-6


@pytest.mark.parametrize("rows", [129, 8192])
def test_materialize_is_the_rmsnorm_of_the_summed_rows(rows):
    x, r, w = _inputs(rows, "stress", 900 + rows)
    inter = x.clone()
    q = torch.empty(rows, H, dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.empty(_scale_bytes(rows), dtype=torch.uint8, device="cuda")
    _ops.minimax_m31_ctx_boundary_normq_out(inter, r, w, EPS, None, q, sf)  # the norm left out
    summed = inter.clone()
    norm = torch.empty(rows, H, dtype=torch.bfloat16, device="cuda")
    _ops.minimax_m31_ctx_boundary_normq_out(inter, None, w, EPS, norm, None, None)
    torch.cuda.synchronize()
    # Tolerance: exact; the norm-only form does not write the summed rows (no arithmetic).
    assert torch.equal(_u8(inter), _u8(summed)), "the norm-only form must not touch the summed rows"
    # Tolerance: _NORM_ATOL / _NORM_RTOL (derived there).
    assert_close_to_reference(
        norm, _rmsnorm(summed, w), atol=_NORM_ATOL, rtol=_NORM_RTOL, what="materialized norm"
    )


def _fold_inputs(rows, kind, seed):
    """(plane [rows, 4, H], scores [rows, 4], shared, residual) at served scales: plane / shared N(0, 0.05^2), scores
    sigmoid x 2 (top-4 weights), residual N(0, 1). Stress: the first min(rows, 3) rows are finite FP32-subnormal rows
    (subnormal plane values; smallest-normal plane values times scores below 1, i.e. subnormal products; subnormal
    shared values over a zero plane; a shared + routed cancellation into the subnormal range), with zero residual in
    those columns so the new residual keeps the subnormals and an .ftz difference between the stock reduce and the
    fold shows in it; rows 1 .. 3 also take +-65504 and +-0, and row 3 (rows >= 4) +-inf."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    plane = (0.05 * torch.randn(rows, TOPK, H, device="cuda", generator=g)).to(torch.bfloat16)
    scores = torch.sigmoid(torch.randn(rows, TOPK, device="cuda", generator=g)) * RSF
    shared = (0.05 * torch.randn(rows, H, device="cuda", generator=g)).to(torch.bfloat16)
    residual = torch.randn(rows, H, device="cuda", generator=g).to(torch.bfloat16)
    if kind == "stress":
        n = min(rows, 4)
        e = torch.randint(-12, 13, (rows, H // 32, 1), device="cuda", generator=g).float()
        shared = (
            (shared.float().view(rows, H // 32, 32) * torch.exp2(e))
            .view(rows, H)
            .to(torch.bfloat16)
        )
        sub = min(rows, 3)  # finite subnormal rows
        scores[:sub] = torch.tensor([0.75, 0.5, 1.25, 0.3], device="cuda")
        plane[:sub, :, :32] = 2.0**-130  # subnormal BF16 / FP32 inputs
        shared[:sub, :32] = 0.0
        plane[:sub, :, 32:64] = 2.0**-126  # the smallest normal: subnormal products for scores < 1
        shared[:sub, 32:48] = 0.0
        shared[:sub, 48:64] = -(2.0**-125)  # shared + routed cancels into the subnormal range
        plane[:sub, :, 208:240] = 0.0
        shared[:sub, 208:240] = 3 * 2.0**-133  # subnormal shared rows over a zero plane
        residual[:sub, :64] = 0.0  # the new residual keeps the subnormals
        residual[:sub, 208:240] = 0.0
        if rows > 1:
            plane[1:n, 0, 64:128] = 65504.0
            plane[1:n, 1, 64:128] = -65504.0
            plane[1:n, :, 128:192] = -0.0
            shared[1:n, 128:192] = -0.0
            residual[1:n, 128:192] = -0.0
        if rows > 3:
            plane[3, 2, 192:200] = float("inf")
            shared[3, 200:208] = float("-inf")
    return plane, scores, shared, residual


def _subnormal_f32(t: torch.Tensor) -> torch.Tensor:
    """Elements that are FP32 subnormals (non-zero, below the smallest normal 2^-126 in magnitude)."""
    a = t.double().abs()
    return (a > 0) & (a < 2.0**-126)


@pytest.mark.parametrize("rows", [1, 129, 16384])
@pytest.mark.parametrize("kind", ["stress"])
@pytest.mark.parametrize("pdl", [True])
def test_topk_fold_is_the_reduce_then_the_boundary(rows, kind, pdl):
    """DEP2CTX_TOPK_FOLD: the fold op's new residual (the shared buffer) is shared + sum_k scores_k * plane_k rounded
    to BF16, plus the residual rounded to BF16; its norm the RMSNorm of that, its MXFP8 rows and swizzled scales the
    MXFP8 quantize of its norm; the plane, the scores and the residual are not written."""
    plane, scores, shared, residual = _fold_inputs(rows, kind, 4000 + rows)
    if kind == "stress":
        # the stress rows really reach the FP32 subnormal range (inputs, products, the shared add)
        products = plane.double() * scores.double()[:, :, None]
        assert _subnormal_f32(plane).any() and _subnormal_f32(shared).any()
        assert _subnormal_f32(products.float()).any()
        assert _subnormal_f32((shared.double() + products.sum(1)).float()).any()
    w = (
        torch.rand(H, device="cuda", generator=torch.Generator(device="cuda").manual_seed(rows))
        + 0.5
    ).to(torch.bfloat16)
    plane0, scores0, residual0 = plane.clone(), scores.clone(), residual.clone()
    got_shared = shared.clone()
    got = _ops.minimax_m31_ctx_boundary_normq_topk(
        got_shared, plane, scores, residual, w, EPS, True, pdl
    )
    torch.cuda.synchronize()
    what = f"rows {rows} {kind} pdl {pdl}"
    # Tolerance: exact; the fold does not write its inputs (no arithmetic).
    assert torch.equal(_u8(plane), _u8(plane0)) and torch.equal(_u8(scores), _u8(scores0))
    assert torch.equal(_u8(residual), _u8(residual0))

    terms = shared.float().abs() + (plane.float().abs() * scores[:, :, None]).sum(dim=1)
    reduced = (shared.float() + (plane.float() * scores[:, :, None]).sum(dim=1)).to(torch.bfloat16)
    want = (reduced.float() + residual.float()).to(torch.bfloat16)
    # Tolerance (new residual): exact where the reference is not finite (an infinity passes through both adds);
    # elsewhere |got - want| <= 2**-7 * (|routed| + |reduced| + |want|) + 2**-20 * terms + 2**-133. The five-term fp32
    # sum differs from the reference's only in order (at most 9 roundings, < 16 * 2**-24 of the sum of the magnitudes
    # ``terms``), which can move its BF16 rounding by one ulp (<= 2**-7 of |reduced|); the fold may round the routed
    # sum to BF16 before adding the shared row, as the stock megamoe_topk_reduce_shared_add it replaces does (one ulp
    # of |routed|: a VR200 run measured up to 1.1e-3 past the bound without this term); the residual
    # add then rounds once more (one ulp of |want|). 2**-133 is one BF16 subnormal step: a flush to zero of a
    # subnormal sum (up to 2**-126) fails.
    finite = torch.isfinite(want)
    assert torch.equal(got_shared[~finite].float(), want[~finite].float()), f"{what}: non-finite"
    routed = (plane.float() * scores[:, :, None]).sum(dim=1)
    bound = (
        2.0**-7 * (routed.abs() + reduced.float().abs() + want.float().abs())
        + 2.0**-20 * terms
        + 2.0**-133
    )
    excess = (got_shared.float() - want.float()).abs()[finite] - bound[finite]
    assert bool((excess <= 0).all()), (f"{what}: new residual", float(excess.max()))

    # The norm and its MXFP8 rows of the op's own new residual, on the rows that are finite.
    ok = torch.isfinite(got_shared.float()).all(dim=-1)
    # Tolerance: _NORM_ATOL / _NORM_RTOL (derived there).
    assert_close_to_reference(
        got[0][ok], _rmsnorm(got_shared, w)[ok], atol=_NORM_ATOL, rtol=_NORM_RTOL, what="norm"
    )
    # The MXFP8 check skips the first 4 rows: their FP32-subnormal and non-finite blocks sit at UE8M0's floor (byte 0)
    # or have no finite amax, which the quantize's own test covers; the rows past them carry the block-scale stress.
    ok[: min(rows, 4)] = False
    if bool(ok.any()):
        want_q, want_sf = Mxfp8Quantize().reference(got[0], True, 32)
        at = _swizzled_at(torch.nonzero(ok).view(-1), H // 32)
        # Tolerance: exact on the scales; each UE8M0 scale is chosen from the exact amax of its 32 BF16 values (a
        # power of two, no rounding).
        assert_close_to_reference(
            _u8(got[2])[at], _u8(want_sf)[at], atol=0, rtol=0, what="MXFP8 swizzled scales"
        )
        # Tolerance: one E4M3 code (rtol=2**-3, atol=2**-9 the subnormal step) on the codes, which share those
        # scales: x / 2^k is exact, so both sides round the same value and differ by at most one code.
        assert_close_to_reference(
            got[1].view(torch.float8_e4m3fn).float()[ok],
            want_q.view(torch.float8_e4m3fn).float()[ok],
            atol=2.0**-9,
            rtol=2.0**-3,
            what="MXFP8 rows",
        )
