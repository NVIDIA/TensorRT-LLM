# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""minimax_m31_ctx_residual_rmsnorm_mxfp8_out (the TP2 CTXNORMQ boundary writing into caller buffers, e.g. the owned
rows of the SP gather views): the residual add, RMSNorm and the MXFP8 / NVFP4 / FP32 copies of the norm, written into
caller rows, and nothing outside them.

The op has no op wrapper (a rule-4 issue in the model code), so the test holds it to a plain torch reference of what
the kernel computes (csrc/m31/ctxResidualRmsNormMxfp8Sm103.cu): inter = bf16(x + residual); norm = bf16(inter * rsqrt(
mean(inter^2) + eps) * w), here in float64; the MXFP8 copy of the norm (UE8M0 per 32, swizzled), the NVFP4 copy (E4M3
per 16 under the global scale, linear) and the FP32 copy (the norm widened). GPU (an sm_10x build carrying the ops).
"""

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

H = 6144
EPS = 1e-6
SENT = 0xA5

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)
_ops = family_ops()


def _bf16(rows, cols, kind, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, cols, device="cuda", generator=gen)
    if kind == "stress":
        # 2^-12..2^12 per 32-element block: every MXFP8 / NVFP4 scale exponent the boundary meets, and then some
        e = torch.randint(-12, 13, (rows, cols // 32, 1), device="cuda", generator=gen).float()
        x = (x.view(rows, cols // 32, 32) * torch.exp2(e)).view(rows, cols)
    return x.to(torch.bfloat16)


def _u8(t):
    return t.contiguous().view(torch.uint8).reshape(-1)


def _sentinel(shape, dtype):
    return torch.full(shape, SENT, dtype=torch.uint8, device="cuda").view(dtype)


def _sf_bytes(rows):
    return (rows + 127) // 128 * 128 * (H // 32)


def _sf_index(rows):
    """Byte offsets of rows' [rows, H / 32] UE8M0 scales in the 128x4-swizzled block of ``mxfp8_quantize(.., True)``."""
    kb = H // 32
    r = torch.arange(rows, device="cuda").view(-1, 1)
    c = torch.arange(kb, device="cuda").view(1, -1)
    return (
        (r // 128) * (kb // 4) * 512
        + (c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + c % 4
    )


def _reference(x, r, w):
    """inter = bf16(x + r) and the RMSNorm of it times w, in float64, rounded once to bf16."""
    inter = (x.float() + r.float()).to(torch.bfloat16)
    f = inter.double()
    denom = torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + EPS)
    return inter, (f * denom * w.double()).to(torch.bfloat16)


def _check_inter_and_norm(inter, ref_inter, norm, ref_norm):
    # Tolerance: atol=0, rtol=2^-7 (one BF16 ulp at worst): inter is one BF16 rounding of the fp32 sum of two BF16
    # values on both sides (the same rounding unless the sum is inexact in fp32, where it can move one ulp).
    assert_close_to_reference(inter, ref_inter, atol=0.0, rtol=2.0**-7, what="inter")
    if norm is not None:
        # Tolerance: atol=0, rtol=2^-7 (one BF16 ulp): the kernel's fp32 statistic (6144 squares, another order, and
        # rsqrtf) is within 6144 * 2^-24 < 2^-11 of the float64 one, below a BF16 ulp, so the single BF16 rounding of
        # each normed element lands at most one ulp from the reference's.
        assert_close_to_reference(norm, ref_norm, atol=0.0, rtol=2.0**-7, what="norm")


def _check_mxfp8(q, sf, rows, norm, ref_norm):
    """The MXFP8 copy: from the kernel's own BF16 norm when it wrote one, else against the reference norm."""
    kb = H // 32
    e_got = sf.view(torch.uint8).reshape(-1)[_sf_index(rows)].long()
    codes = q.view(torch.float8_e4m3fn).float().view(rows, kb, 32)
    if norm is not None:
        x = norm.float().view(rows, kb, 32)
        amax = x.abs().amax(-1)
        bits = (amax * torch.tensor(1.0 / 448.0, device="cuda")).view(torch.int32)
        e = (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)).clamp(max=254).long()
        # Tolerance: exact for the scales: the UE8M0 exponent is chosen from the exact amax of the kernel's own BF16
        # block (a max, then the exponent of amax / 448 rounded up), so it is the same power of two.
        assert_close_to_reference(e_got, e, atol=0, rtol=0, what="mxfp8 scales")
        scale = torch.where(amax != 0, torch.exp2(127.0 - e.float()), torch.zeros_like(amax))
        want = (x * scale[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        # Tolerance: one E4M3 code (2^-3 relative, or the subnormal step 2^-9) in code units: under the same exact
        # scale each code is one rounding of an exactly scaled BF16 value.
        assert_close_to_reference(codes, want, atol=2.0**-9, rtol=2.0**-3, what="mxfp8 codes")
        return
    scale = torch.exp2(e_got.float() - 127.0)[..., None]
    got = codes * scale
    ref = ref_norm.float().view(rows, kb, 32)
    # Tolerance: one E4M3 code of the kernel's block scale (2^-3 relative, or 2^-9 of the scale), plus the one BF16 ulp
    # (2^-7) its unwritten norm may sit from the reference's.
    bound = (2.0**-3 + 2.0**-7) * ref.abs() + 2.0**-9 * scale
    assert bool(((got - ref).abs() <= bound).all()), float(((got - ref).abs() - bound).max())


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _check_nvfp4(fq, fsf, gs, rows, ref_norm):
    """The NVFP4 copy (E2M1 nibbles, low first; E4M3 scales per 16 in the linear layout, under the global scale)."""
    nib = torch.stack([fq & 0xF, fq >> 4], dim=-1).reshape(rows, H).long()
    vals = _E2M1.to(fq.device)[nib & 7] * torch.where(nib >= 8, -1.0, 1.0)
    unit = fsf.view(torch.float8_e4m3fn).float().reshape(rows, H // 16) / float(gs[0])
    got = (vals.view(rows, H // 16, 16) * unit[..., None]).view(rows, H)
    ref = ref_norm.float()
    amax = ref.view(rows, H // 16, 16).abs().amax(-1)
    # Tolerance: round to nearest E2M1 under the block's E4M3-rounded scale (in value units ``unit``): at most half the
    # widest E2M1 step (one unit), 15% more for the scale's own E4M3 rounding and the kernel's approximate reciprocals,
    # plus the clip at 6 units when the scale rounded down (amax - 6 * unit); a block whose scale underflows E4M3 is
    # zero (error amax). Plus the one BF16 ulp (2^-7) the kernel's norm may sit from the reference's.
    bound = torch.where(unit > 0, 1.15 * unit + (amax - 6.0 * unit).clamp_min(0.0), amax)
    bound = bound.repeat_interleave(16, dim=1) + 2.0**-7 * ref.abs() + 1e-30
    assert bool(((got - ref).abs() <= bound).all()), float(((got - ref).abs() - bound).max())


@pytest.mark.parametrize("T", [8192])
@pytest.mark.parametrize("kind", ["stress"])
@pytest.mark.parametrize("fp4", [False, True])
@pytest.mark.parametrize("f32", [False, True])
@pytest.mark.parametrize("half", [1])
def test_out_into_the_owned_gather_rows(T, kind, fp4, f32, half):
    n = T // 2
    rows = slice(half * n, (half + 1) * n)
    x, r = _bf16(n, H, kind, T + 3 * half + fp4), _bf16(n, H, "randn", T + 7)
    w = (torch.rand(H, device="cuda") + 0.5).to(torch.bfloat16)
    gs = torch.tensor([448.0 * 6.0 / 64.0], device="cuda") if fp4 else None
    ref_inter, ref_norm = _reference(x, r, w)
    # full-T gather-style destinations prefilled with a sentinel; the op writes the owned rows only
    norm = _sentinel((T, H * 2), torch.uint8).view(torch.bfloat16)
    q = _sentinel((T, H), torch.uint8)
    per = _sf_bytes(n)
    sf = _sentinel((2 * per,), torch.uint8)
    fq = _sentinel((T, H // 2), torch.uint8)
    fsf = _sentinel((T, H // 16), torch.uint8)
    f32o = _sentinel((T, H * 4), torch.uint8).view(torch.float32)
    inter = x.clone()
    _ops.minimax_m31_ctx_residual_rmsnorm_mxfp8_out(
        inter,
        r,
        w,
        EPS,
        norm[rows],
        q[rows],
        sf[half * per : (half + 1) * per],
        fq[rows] if fp4 else None,
        fsf[rows] if fp4 else None,
        gs,
        f32o[rows] if f32 else None,
    )
    torch.cuda.synchronize()
    _check_inter_and_norm(inter, ref_inter, norm[rows], ref_norm)
    _check_mxfp8(q[rows], sf[half * per : (half + 1) * per], n, norm[rows], ref_norm)
    if fp4:
        _check_nvfp4(fq[rows], fsf[rows], gs, n, ref_norm)
    if f32:
        # Tolerance: exact; the FP32 copy is the kernel's BF16 norm widened (no floating point arithmetic).
        assert torch.equal(f32o[rows], norm[rows].float()), "the FP32 copy is not the norm widened"
    # Exact: the op stores nothing outside the owned rows (no arithmetic).
    peer = slice((1 - half) * n, (2 - half) * n)
    untouched = [_u8(norm[peer]), _u8(q[peer]), _u8(sf[(1 - half) * per : (2 - half) * per])]
    untouched += [_u8(fq[peer]), _u8(fsf[peer])] if fp4 else [_u8(fq), _u8(fsf)]
    untouched.append(_u8(f32o[peer]) if f32 else _u8(f32o))
    assert all(bool((u == SENT).all()) for u in untouched), "the op wrote outside the owned rows"


@pytest.mark.parametrize("rows", [1, 129, 4097])
@pytest.mark.parametrize("fp4", [True])
@pytest.mark.parametrize("write_norm", [False, True])
@pytest.mark.parametrize("pdl", [True])
def test_out_edge_rows_and_norm_off(rows, fp4, write_norm, pdl):
    """Partial 128-row scale tiles, no norm output (norm_out None) and the programmatic launch."""
    x, r = _bf16(rows, H, "stress", rows), _bf16(rows, H, "randn", rows + 1)
    w = (torch.rand(H, device="cuda") + 0.5).to(torch.bfloat16)
    gs = torch.tensor([448.0 * 6.0 / 64.0], device="cuda") if fp4 else None
    ref_inter, ref_norm = _reference(x, r, w)
    norm = torch.empty(rows, H, dtype=torch.bfloat16, device="cuda") if write_norm else None
    q = torch.empty(rows, H, dtype=torch.uint8, device="cuda")
    sf = _sentinel((_sf_bytes(rows),), torch.uint8)
    fq = torch.empty(rows, H // 2, dtype=torch.uint8, device="cuda") if fp4 else None
    fsf = torch.empty(rows, H // 16, dtype=torch.uint8, device="cuda") if fp4 else None
    inter = x.clone()
    _ops.minimax_m31_ctx_residual_rmsnorm_mxfp8_out(
        inter, r, w, EPS, norm, q, sf, fq, fsf, gs, None, pdl
    )
    torch.cuda.synchronize()
    _check_inter_and_norm(inter, ref_inter, norm, ref_norm)
    _check_mxfp8(q, sf, rows, norm, ref_norm)
    if fp4:
        _check_nvfp4(fq, fsf, gs, rows, ref_norm)
    # Exact: the scale rows that pad the row count to a multiple of 128 are zero-filled (a store, no arithmetic).
    written = torch.zeros(_sf_bytes(rows), dtype=torch.bool, device="cuda")
    written[_sf_index(rows).reshape(-1)] = True
    assert not bool(sf[~written].any()), "a padding scale row is not zero"
