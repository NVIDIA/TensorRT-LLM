# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hyper-connection stream ops in single Triton launches (czie ``kernels/stream.py``).

Ported from cz-inference-engine 04989526, ``recipes/deepseek_v41/kernels/stream.py``:
  * :func:`hc_post`        post update ``h[k] = post[k] * x + sum_j comb[j, k] * r[j]`` (one BF16 round),
                           with the TP-combine epilogue as a prologue (PROLOGUE 0 BF16 x as is,
                           1 FP32 x -> BF16, 2 FP32 x + BF16 a -> BF16): czie ``combine_*_hc_post`` "fused";
  * :func:`hc_pre_norm`    lagged collapse ``sum_j mix[j] * h[j]`` -> BF16 -> RMSNorm (one program per row);
  * :func:`post_collapse`  post update + collapse without a norm (the last layer's resolve + final
                           ``pre``; a composition of czie's two launches ``combine_moe_hc_post`` + ``hc_pre``);
  * :func:`final_collapse` czie ``hc_pre`` "triton" at any M: the same arithmetic as this target's
                           ``mhc_final_collapse`` (bitwise ``mHC.collapse``), which is gated to M <= 8;
  * :func:`rmsnorm` / :func:`rmsnorm_fp8_swz` czie ``dsv41.rmsnorm`` "triton" and its fused MXFP8
                           1x32 UE8M0 quantize in the 128x4-swizzled scale layout.

ARITH (constexpr in every kernel with a post update / collapse / norm) selects the arithmetic:
  * ``ARITH_TRT`` (1, default here): TensorRT-LLM's mhc kernels' expressions. Post update
    ``post * x`` then ``fma(comb[j][k], r[j], .)`` for j = 0..3 (``mhcPostMappingKernel``,
    ``fused_pmap_*``, K1 of ``mhc_lagged_split.py``); collapse ``fma(mix[j], bf16 h[j], .)`` from 0;
    norm ``rsqrt.approx(fma(sumsq, rcp.approx(D), eps))``, ``bf16((x * r) * w)``. The stream ``h``
    and the BF16 collapse are then BITWISE TensorRT-LLM's; the norm output differs only by the order
    of the D-length sum of squares (Triton tree here, the tactic's thread/warp order there):
    class *reordered* (a rare 1-ulp BF16 difference in ``layer_input``).
  * ``ARITH_CZIE`` (0): czie's bits. Every product / sum one IEEE op (PTX ``mul.rn`` / ``add.rn``,
    no FMA), collapse ``((0 + p0) + p1) + p2) + p3``, norm ``libdevice.rsqrt(sumsq * fl32(1/D) + eps)``,
    ``bf16(w * (x * r))``. Bitwise czie's served chain; vs TensorRT-LLM: the FMA contractions differ,
    so ``h`` can differ by 1 BF16 ulp on rare elements (class *reordered*).
Both are FP32-accurate transcriptions of the reference (model.py ``hc_post`` / ``hc_pre`` / ``rmsnorm``).

No host syncs; allocations are ``torch.empty`` of shapes only (CUDA-graph safe). Kernels used only
under capture must be compiled eagerly first (``czie_boundary.warm``).
"""

from typing import Optional

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

ARITH_CZIE = 0
ARITH_TRT = 1
ARITH_DEFAULT = ARITH_TRT

_POST_BLOCK = 1024  # czie hc_post / hc_pre: grid (T, D / 1024), 4 warps


# ---- scalar IEEE ops (czie: inline asm pins each op to one scalar instruction; ptxas otherwise
# emitted a packed f32x2 path that differed from torch's chain on ~3e-6 of the outputs) ------------


@triton.jit
def _mul(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _add(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _rcp_approx(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


# ---- shared row pieces (imported by czie_boundary.py) ---------------------------------------------


@triton.jit
def _post_prologue(x_ptr, a_ptr, t, offs, m, sx, sa, PROLOGUE: tl.constexpr):
    """The TP combine's epilogue on one row tile, as FP32 (the BF16 combine output widened):
    0: x as is; 1: FP32 x -> BF16 (RNE) -> FP32; 2: add.rn(FP32 x, FP32(BF16 a)) -> BF16 -> FP32."""
    xv = tl.load(x_ptr + t * sx + offs, mask=m, other=0.0).to(tl.float32)
    if PROLOGUE == 1:
        xv = xv.to(tl.bfloat16).to(tl.float32)
    elif PROLOGUE == 2:
        av = tl.load(a_ptr + t * sa + offs, mask=m, other=0.0).to(tl.float32)
        xv = _add(xv, av).to(tl.bfloat16).to(tl.float32)
    return xv


@triton.jit
def _post_term(acc, c, r, ARITH: tl.constexpr):
    if ARITH == 1:
        return tl.fma(c, r, acc)
    else:
        return _add(acc, _mul(c, r))


@triton.jit
def _post_start(p, x, ARITH: tl.constexpr):
    if ARITH == 1:
        return p * x  # fp fusion is off at every launch: a plain mul.rn
    else:
        return _mul(p, x)


@triton.jit
def _post4(xf, res_ptr, post_ptr, comb_ptr, t, offs, m, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k, ARITH: tl.constexpr):
    """Post update of one row tile -> four FP32 accumulators (before the BF16 round), j-outer:
    per output k, start(post_k, x) then term(comb_jk, r_j) for j = 0..3 (the same op sequence as
    czie's k-outer loop and TensorRT-LLM's fma chain)."""
    rb = res_ptr + t * sr_t + offs
    cb = comb_ptr + t * sc_t
    pb = post_ptr + t * sp_t
    a0 = _post_start(tl.load(pb).to(tl.float32), xf, ARITH)
    a1 = _post_start(tl.load(pb + sp_c).to(tl.float32), xf, ARITH)
    a2 = _post_start(tl.load(pb + 2 * sp_c).to(tl.float32), xf, ARITH)
    a3 = _post_start(tl.load(pb + 3 * sp_c).to(tl.float32), xf, ARITH)
    for j in tl.static_range(4):
        rj = tl.load(rb + j * sr_c, mask=m, other=0.0).to(tl.float32)
        cj = cb + j * sc_j
        a0 = _post_term(a0, tl.load(cj).to(tl.float32), rj, ARITH)
        a1 = _post_term(a1, tl.load(cj + sc_k).to(tl.float32), rj, ARITH)
        a2 = _post_term(a2, tl.load(cj + 2 * sc_k).to(tl.float32), rj, ARITH)
        a3 = _post_term(a3, tl.load(cj + 3 * sc_k).to(tl.float32), rj, ARITH)
    return a0, a1, a2, a3


@triton.jit
def _collapse4(h0, h1, h2, h3, mix_ptr, t, sm_t, sm_c, ARITH: tl.constexpr):
    """Lagged collapse of four BF16 tiles with mix [T, 4] FP32 -> FP32 (before the BF16 round)."""
    mb = mix_ptr + t * sm_t
    m0 = tl.load(mb).to(tl.float32)
    m1 = tl.load(mb + sm_c).to(tl.float32)
    m2 = tl.load(mb + 2 * sm_c).to(tl.float32)
    m3 = tl.load(mb + 3 * sm_c).to(tl.float32)
    f0 = h0.to(tl.float32)
    f1 = h1.to(tl.float32)
    f2 = h2.to(tl.float32)
    f3 = h3.to(tl.float32)
    if ARITH == 1:
        s = tl.fma(m0, f0, tl.zeros_like(f0))
        s = tl.fma(m1, f1, s)
        s = tl.fma(m2, f2, s)
        s = tl.fma(m3, f3, s)
    else:
        p0 = _mul(m0, f0)
        p1 = _mul(m1, f1)
        p2 = _mul(m2, f2)
        p3 = _mul(m3, f3)
        z = _add(p0, tl.zeros_like(p0))  # torch's accumulator starts at 0
        s = _add(_add(_add(z, p1), p2), p3)  # czie XP_ORDER 0
    return s


@triton.jit
def _norm_store(xf, w_ptr, out_ptr, offs, m, inv_d, d_f, eps, ARITH: tl.constexpr):
    """RMSNorm of one full row xf [BLOCK] (masked lanes 0) -> BF16 stored at out_ptr + offs."""
    ss = tl.sum(xf * xf, axis=0)
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    if ARITH == 1:
        # mhcKernels (--use_fast_math): FFMA total * MUFU.RCP(hidden) + eps, MUFU.RSQ; bf16((x * r) * w)
        rcp = _rcp_approx(tl.full([1], 0.0, tl.float32) + d_f)
        arg = tl.fma(tl.full([1], 0.0, tl.float32) + ss, rcp, tl.full([1], 0.0, tl.float32) + eps)
        r = tl.math.rsqrt(arg)
        yb = ((xf * r) * w).to(out_ptr.dtype.element_ty)
    else:
        r = libdevice.rsqrt(ss * inv_d + eps)
        yb = (w * (xf * r)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, yb, mask=m)
    return yb


def _inv(d: int) -> float:
    """torch's MeanOps factor for a last-dim mean: fl32(1/d)."""
    return float(np.float32(1.0) / np.float32(d))


def _eps(eps: float) -> float:
    return float(np.float32(eps))


def _warps(block: int) -> int:
    return 4 if block <= 1024 else (8 if block <= 4096 else 16)


# ---- kernels ---------------------------------------------------------------------------------------


@triton.jit
def _hc_post_kernel(
    x_ptr, a_ptr, res_ptr, post_ptr, comb_ptr, out_ptr, D, sx, sa, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k,
    so_t, so_c, PROLOGUE: tl.constexpr, ARITH: tl.constexpr, BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < D
    xf = _post_prologue(x_ptr, a_ptr, t, offs, m, sx, sa, PROLOGUE)
    a0, a1, a2, a3 = _post4(xf, res_ptr, post_ptr, comb_ptr, t, offs, m, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k,
                            ARITH)
    ob = out_ptr + t * so_t + offs
    tl.store(ob, a0.to(tl.bfloat16), mask=m)
    tl.store(ob + so_c, a1.to(tl.bfloat16), mask=m)
    tl.store(ob + 2 * so_c, a2.to(tl.bfloat16), mask=m)
    tl.store(ob + 3 * so_c, a3.to(tl.bfloat16), mask=m)


@triton.jit
def _hc_pre_norm_kernel(
    h_ptr, mix_ptr, w_ptr, out_ptr, D, sh_t, sh_c, sm_t, sm_c, so, inv_d, d_f, eps,
    ARITH: tl.constexpr, BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    hb = h_ptr + t * sh_t + offs
    h0 = tl.load(hb, mask=m, other=0.0)
    h1 = tl.load(hb + sh_c, mask=m, other=0.0)
    h2 = tl.load(hb + 2 * sh_c, mask=m, other=0.0)
    h3 = tl.load(hb + 3 * sh_c, mask=m, other=0.0)
    xf = _collapse4(h0, h1, h2, h3, mix_ptr, t, sm_t, sm_c, ARITH).to(tl.bfloat16).to(tl.float32)
    _norm_store(xf, w_ptr, out_ptr + t * so, offs, m, inv_d, d_f, eps, ARITH)


@triton.jit
def _post_collapse_kernel(
    x_ptr, a_ptr, res_ptr, post_ptr, comb_ptr, mix_ptr, h_ptr, out_ptr, D, sx, sa, sr_t, sr_c, sp_t, sp_c,
    sc_t, sc_j, sc_k, sm_t, sm_c, sh_t, sh_c, so, PROLOGUE: tl.constexpr, ARITH: tl.constexpr,
    STORE_H: tl.constexpr, BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < D
    xf = _post_prologue(x_ptr, a_ptr, t, offs, m, sx, sa, PROLOGUE)
    a0, a1, a2, a3 = _post4(xf, res_ptr, post_ptr, comb_ptr, t, offs, m, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k,
                            ARITH)
    h0 = a0.to(tl.bfloat16)
    h1 = a1.to(tl.bfloat16)
    h2 = a2.to(tl.bfloat16)
    h3 = a3.to(tl.bfloat16)
    if STORE_H:
        hb = h_ptr + t * sh_t + offs
        tl.store(hb, h0, mask=m)
        tl.store(hb + sh_c, h1, mask=m)
        tl.store(hb + 2 * sh_c, h2, mask=m)
        tl.store(hb + 3 * sh_c, h3, mask=m)
    # the final collapse is mHC.collapse's order (separate products, ((p0 + p1) + p2) + p3, no FMA)
    # whatever ARITH the post update uses: bitwise mHC.collapse of this h
    s = _collapse4(h0, h1, h2, h3, mix_ptr, t, sm_t, sm_c, 0)
    tl.store(out_ptr + t * so + offs, s.to(tl.bfloat16), mask=m)


# ---- MXFP8 1x32 UE8M0 epilogue (czie quant_kernels / stream._fp8_epi SWZ) --------------------------

_INV_FP8_MAX = tl.constexpr(1.0 / 448.0)


@triton.jit
def _pow2_ceil_exp(v):
    """Biased exponent of 2**ceil(log2(v)) for positive normal FP32 v (int32)."""
    bits = v.to(tl.int32, bitcast=True)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)


@triton.jit
def _swz_scale_offs(r, kb, KBP):
    """Flat offset of scale entry (row r, 32-block kb) in the padded 128x4 interleaved layout."""
    return (r // 128) * (KBP * 128) + (kb // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + kb % 4


@triton.jit
def _rmsnorm_kernel(
    x_ptr, w_ptr, out_ptr, D, sx, so, inv_d, eps, BLOCK: tl.constexpr, q_ptr=None, e_ptr=None, M=0, KBP=0,
    SWZ: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    if SWZ:
        # grid = the scale layout's padded rows MP: rows >= M only write their zero scale entries
        if row < M:
            xf = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
            yb = _norm_store(xf, w_ptr, out_ptr + row * so, offs, m, inv_d, 0.0, eps, 0)
            yf = yb.to(tl.float32)
            x2 = tl.reshape(yf, (BLOCK // 32, 32))
            o2 = tl.reshape(offs, (BLOCK // 32, 32))
            m2 = tl.reshape(m, (BLOCK // 32, 32))
            amax = tl.maximum(tl.max(tl.abs(x2), axis=1), 1e-4)
            e = _pow2_ceil_exp(amax * _INV_FP8_MAX)
            s = (e << 23).to(tl.float32, bitcast=True)
            q = tl.math.div_rn(x2, s[:, None])
            q = tl.minimum(tl.maximum(q, -448.0), 448.0)
            tl.store(q_ptr + row * D + o2, q.to(tl.float8e4nv), mask=m2)
            kb = tl.min(o2, axis=1) // 32
            so_ = _swz_scale_offs(row, kb, KBP)
            tl.store(e_ptr + so_, tl.where(kb < D // 32, e, 0).to(tl.uint8), mask=kb < KBP)
        else:
            kb = tl.arange(0, BLOCK // 32)
            tl.store(e_ptr + _swz_scale_offs(row, kb, KBP), tl.zeros_like(kb).to(tl.uint8), mask=kb < KBP)
    else:
        xf = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
        _norm_store(xf, w_ptr, out_ptr + row * so, offs, m, inv_d, 0.0, eps, 0)


# ---- host wrappers (each returns None for a shape it does not take: the caller keeps its path) -----


def _stream_ok(residual: torch.Tensor) -> bool:
    return (
        residual.is_cuda
        and residual.dim() == 3
        and residual.shape[1] == 4
        and residual.stride(2) == 1
        and residual.dtype == torch.bfloat16
    )


def _x_ok(x: torch.Tensor, a: Optional[torch.Tensor], t: int, d: int, prologue: int) -> bool:
    if x.dim() != 2 or tuple(x.shape) != (t, d) or x.stride(-1) != 1:
        return False
    if prologue == 0:
        return x.dtype == torch.bfloat16
    if prologue == 1:
        return x.dtype in (torch.float32, torch.bfloat16)
    if prologue == 2:
        return (
            x.dtype in (torch.float32, torch.bfloat16)
            and a is not None
            and a.dtype == torch.bfloat16
            and a.dim() == 2
            and tuple(a.shape) == (t, d)
            and a.stride(-1) == 1
        )
    return False


def _mix_ok(v: torch.Tensor, t: int) -> bool:
    return v.dim() == 2 and tuple(v.shape) == (t, 4) and v.dtype == torch.float32


def _comb_ok(c: torch.Tensor, t: int) -> bool:
    return c.dim() == 3 and tuple(c.shape) == (t, 4, 4) and c.dtype == torch.float32


def hc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    prologue: int = 0,
    a: Optional[torch.Tensor] = None,
    arith: int = ARITH_DEFAULT,
) -> Optional[torch.Tensor]:
    """Post update ``[T, 4, D]`` BF16 from x [T, D] (after ``prologue``), residual [T, 4, D] BF16,
    post [T, 4] and comb [T, 4, 4] FP32. Grid (T, D / 1024). None: not a shape it takes."""
    if not _stream_ok(residual):
        return None
    t, hc, d = residual.shape
    if not (_x_ok(x, a, t, d, prologue) and _mix_ok(post, t) and _comb_ok(comb, t)):
        return None
    out = torch.empty(t, hc, d, dtype=torch.bfloat16, device=residual.device)
    if t == 0:
        return out
    aa = a if a is not None else x
    _hc_post_kernel[(t, triton.cdiv(d, _POST_BLOCK))](
        x, aa, residual, post, comb, out, d, x.stride(0), aa.stride(0), residual.stride(0), residual.stride(1),
        post.stride(0), post.stride(1), comb.stride(0), comb.stride(1), comb.stride(2), out.stride(0),
        out.stride(1), PROLOGUE=prologue, ARITH=arith, BLOCK=_POST_BLOCK, num_warps=4, enable_fp_fusion=False,
    )
    return out


def hc_pre_norm(
    h: torch.Tensor,
    mix: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    arith: int = ARITH_DEFAULT,
) -> Optional[torch.Tensor]:
    """``rmsnorm(bf16(collapse(h, mix)), weight, eps)``: h [T, 4, D] BF16, mix [T, 4] FP32 (any
    strides) -> [T, D] BF16. One program per row, BLOCK = next_pow2(D). The drop-in for
    ``mHC.pre_mapping_lagged``'s ``layer_input`` (with the coefficients from ``czie_hc_mixes``)."""
    if not _stream_ok(h):
        return None
    t, _, d = h.shape
    if not _mix_ok(mix, t) or weight.numel() != d or weight.dtype != torch.bfloat16:
        return None
    out = torch.empty(t, d, dtype=torch.bfloat16, device=h.device)
    if t == 0:
        return out
    w = weight if weight.is_contiguous() else weight.contiguous()
    block = triton.next_power_of_2(d)
    _hc_pre_norm_kernel[(t,)](
        h, mix, w, out, d, h.stride(0), h.stride(1), mix.stride(0), mix.stride(1), out.stride(0), _inv(d),
        float(d), _eps(eps), ARITH=arith, BLOCK=block, num_warps=_warps(block), enable_fp_fusion=False,
    )
    return out


def post_collapse(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    prologue: int = 0,
    a: Optional[torch.Tensor] = None,
    store_h: bool = False,
    arith: int = ARITH_DEFAULT,
) -> Optional[tuple]:
    """Resolve a deferred stream and collapse it with ``pre`` in one launch (no norm):
    -> (h [T, 4, D] BF16 or None, out [T, D] BF16). The collapse is always ``mHC.collapse``'s order
    (bitwise ``mHC.collapse(h, pre)``); with ARITH_TRT the post update is bitwise
    ``mHC.post_mapping`` (``mhcPostMappingKernel``), so ``out`` is bitwise TensorRT-LLM's
    ``_resolve_hc_state`` + ``_finalize_hc_state`` (``pre`` [T, 4] FP32 = the state's pre_mix)."""
    if not _stream_ok(residual):
        return None
    t, hc, d = residual.shape
    if not (_x_ok(x, a, t, d, prologue) and _mix_ok(post, t) and _comb_ok(comb, t) and _mix_ok(pre, t)):
        return None
    out = torch.empty(t, d, dtype=torch.bfloat16, device=residual.device)
    h = torch.empty(t, hc, d, dtype=torch.bfloat16, device=residual.device) if store_h else None
    if t == 0:
        return h, out
    aa = a if a is not None else x
    hh = h if h is not None else out
    _post_collapse_kernel[(t, triton.cdiv(d, _POST_BLOCK))](
        x, aa, residual, post, comb, pre, hh, out, d, x.stride(0), aa.stride(0), residual.stride(0),
        residual.stride(1), post.stride(0), post.stride(1), comb.stride(0), comb.stride(1), comb.stride(2),
        pre.stride(0), pre.stride(1), h.stride(0) if h is not None else 0, h.stride(1) if h is not None else 0,
        out.stride(0), PROLOGUE=prologue, ARITH=arith, STORE_H=store_h, BLOCK=_POST_BLOCK, num_warps=4,
        enable_fp_fusion=False,
    )
    return h, out


def final_collapse_supported_any_m(x: torch.Tensor, pre_mix: torch.Tensor) -> bool:
    """``mhc_final_collapse.final_collapse_supported`` without its M <= 8 cap (czie runs its Triton
    ``hc_pre`` at every T). The kernel has no M dependence (grid (M, D / 1024)); the warm-key
    rule (no first JIT inside a capture) is the original module's."""
    from . import mhc_final_collapse as _fc

    if x.dim() != 3 or not x.is_cuda:
        return False
    m, mult, _ = x.shape
    if m < 1 or mult != 4 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return False
    if pre_mix.dtype != torch.float32 or tuple(pre_mix.shape) != (m, mult, 1) or pre_mix.device != x.device:
        return False
    if torch.compiler.is_compiling():
        return False
    if _fc._compile_key(x, pre_mix) not in _fc._WARM_KEYS and torch.cuda.is_current_stream_capturing():
        return False
    return True


def final_collapse(x: torch.Tensor, pre_mix: torch.Tensor) -> Optional[torch.Tensor]:
    """Bitwise ``mHC.collapse(x, pre_mix)`` in one launch at any M, or None (keep ``mHC.collapse``)."""
    if not final_collapse_supported_any_m(x, pre_mix):
        return None
    from . import mhc_final_collapse as _fc

    return _fc.mhc_final_collapse(x, pre_mix)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> Optional[torch.Tensor]:
    """czie ``dsv41.rmsnorm`` "triton" (BF16 x [T, D], one program per row; reordered vs torch)."""
    if x.dim() != 2 or x.dtype != torch.bfloat16 or x.stride(-1) != 1 or weight.numel() != x.shape[1]:
        return None
    t, d = x.shape
    out = torch.empty(t, d, dtype=x.dtype, device=x.device)
    if t == 0:
        return out
    w = weight if weight.is_contiguous() else weight.contiguous()
    block = triton.next_power_of_2(d)
    _rmsnorm_kernel[(t,)](
        x, w, out, d, x.stride(0), d, _inv(d), _eps(eps), BLOCK=block, num_warps=_warps(block),
        enable_fp_fusion=False,
    )
    return out


def rmsnorm_fp8_swz(x: torch.Tensor, weight: torch.Tensor, eps: float) -> Optional[tuple]:
    """:func:`rmsnorm` plus the MXFP8 quantization of its BF16 output from the same registers:
    -> (y BF16 [M, D], codes E4M3 [M, D], scales uint8 [MP * KBP]) with MP = ceil128(M),
    KBP = ceil4(D / 32), scales in the 128x4-interleaved (cuBLASLt / CUTLASS block-scaled) layout,
    padding entries 0. Scale rule: DeepSeek's UE8M0 ``2^ceil(log2(max(amax, 1e-4) / 448))``, codes
    ``clamp(div_rn(y, s), +-448)`` RNE to E4M3. None: not a shape it takes (BF16 contiguous 2-D x,
    D % 32 == 0, M >= 1). Before use, check the consumer GEMM's scale rule and layout match."""
    if (
        x.dim() != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.shape[0] == 0
        or x.shape[1] % 32
        or weight.numel() != x.shape[1]
    ):
        return None
    t, d = x.shape
    block = triton.next_power_of_2(d)
    kb = d // 32
    mp, kbp = (t + 127) // 128 * 128, (kb + 3) // 4 * 4
    if kbp * 32 > block:
        return None
    out = torch.empty(t, d, dtype=x.dtype, device=x.device)
    q = torch.empty(t, d, dtype=torch.float8_e4m3fn, device=x.device)
    e = torch.empty(mp * kbp, dtype=torch.uint8, device=x.device)
    w = weight if weight.is_contiguous() else weight.contiguous()
    _rmsnorm_kernel[(mp,)](
        x, w, out, d, x.stride(0), d, _inv(d), _eps(eps), BLOCK=block, q_ptr=q, e_ptr=e, M=t, KBP=kbp, SWZ=True,
        num_warps=_warps(block), enable_fp_fusion=False,
    )
    return out, q, e
