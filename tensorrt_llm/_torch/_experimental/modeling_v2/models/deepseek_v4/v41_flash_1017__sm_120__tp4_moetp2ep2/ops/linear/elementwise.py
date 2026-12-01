# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RMSNorm and SwiGLU in one Triton launch each, with optional fused MXFP8 activation epilogues.

Port of the engine's kernels/stream.py (rmsnorm "triton", rmsnorm_fp8_swz) and kernels/ffn.py (swiglu,
swiglu_fp8_swz); the hyper-connection kernels of stream.py are not ported (another port owns ops/mhc).

rmsnorm (one program per row, FP32 math, enable_fp_fusion=False):
  ss = sum(x*x) (tl.sum tree over the row; fixed by D alone, so a row's result does not depend on M),
  r = libdevice.rsqrt(ss * fp32(1/D) + fp32(eps)), y = bf16(w * (x * r)).
  Against TRT-LLM's FlashInfer RMSNorm: the same formula in another summation order (class 'reordered').
rmsnorm_fp8_swz: the same launch also writes quant.quant_act(y, swizzle=True)'s codes / scales from y's registers
  (bitwise rmsnorm then quant_act): the next GEMM's activation without a quantize launch.
swiglu (TRT-LLM silu_and_mul semantics with swiglu_limit): u clamped to [-limit, limit], g to max=limit (limit > 0),
  silu(g) = g / (1 + exp(-g)) (div_rn, libdevice exp), h = bf16(silu(g) * u).
swiglu_fp8_swz: quant_act(swiglu(g, u), swizzle=True) from swiglu's launch (h never stored).
No host syncs; allocations from shapes only (CUDA-graph safe).
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover - older layout
    from triton.language.extra.cuda import libdevice

from .quant import _INV_FP8_MAX, _pow2_ceil_exp


@triton.jit
def _swz_scale_offs(r, kb, KBP):
    """Flat offset of scale entry (row r, 32-block kb) in mm_mxfp8's padded 128x4 interleaved layout:
    quant._fp8_quant_kernel's SWIZZLE expression, unchanged."""
    return (r // 128) * (KBP * 128) + (kb // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + kb % 4


@triton.jit
def _fp8_swz_epi(yf, offs, m, q_ptr, e_ptr, KB, row, KBP):
    """quant_act(y, swizzle=True) of one row tile: yf is the row's stored BF16 y widened to FP32, offs its absolute
    columns (a 32-aligned tile; masked columns are 0); codes at q_ptr + offs (q_ptr = the row's start), the E8M0
    bytes at row ``row`` of the flat padded [MP * KBP] layout (e_ptr = its base); entries kb in [KB, KBP) are 0."""
    x = tl.reshape(yf, (yf.shape[0] // 32, 32))
    o2 = tl.reshape(offs, (yf.shape[0] // 32, 32))
    m2 = tl.reshape(m, (yf.shape[0] // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    e = _pow2_ceil_exp(amax * _INV_FP8_MAX)
    s = (e << 23).to(tl.float32, bitcast=True)
    q = tl.math.div_rn(x, s[:, None])
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    tl.store(q_ptr + o2, q.to(tl.float8e4nv), mask=m2)
    kb = tl.min(o2, axis=1) // 32
    so = _swz_scale_offs(row, kb, KBP)
    tl.store(e_ptr + so, tl.where(kb < KB, e, 0).to(tl.uint8), mask=kb < KBP)


@triton.jit
def _norm_row(
    xf,
    w_ptr,
    out_ptr,
    offs,
    m,
    inv_d,
    eps,
    row,
    q_ptr=None,
    e_ptr=None,
    KB=0,
    SWZ: tl.constexpr = False,
    KBP=0,
):
    ss = tl.sum(xf * xf, axis=0)
    r = libdevice.rsqrt(ss * inv_d + eps)
    xn = xf * r
    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
    yb = (w * xn).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offs, yb, mask=m)
    if SWZ:
        _fp8_swz_epi(yb.to(tl.float32), offs, m, q_ptr, e_ptr, KB, row, KBP)


@triton.jit
def _rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    D,
    sx,
    so,
    inv_d,
    eps,
    BLOCK: tl.constexpr,
    q_ptr=None,
    e_ptr=None,
    M=0,
    KBP=0,
    SWZ: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    if SWZ:
        # grid = the scale layout's padded rows MP: rows >= M only write their zero scale entries
        if row < M:
            xf = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
            _norm_row(
                xf, w_ptr, out_ptr + row * so, offs, m, inv_d, eps, row, q_ptr + row * D, e_ptr, D // 32, True, KBP
            )
        else:
            kb = tl.arange(0, BLOCK // 32)
            tl.store(e_ptr + _swz_scale_offs(row, kb, KBP), tl.zeros_like(kb).to(tl.uint8), mask=kb < KBP)
    else:
        xf = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
        _norm_row(xf, w_ptr, out_ptr + row * so, offs, m, inv_d, eps, row)


def _inv(d: int) -> float:
    """torch's MeanOps factor for a last-dim mean: fl32(1/d)."""
    return float(np.float32(1.0) / np.float32(d))


def _eps(eps: float) -> float:
    return float(np.float32(eps))


def _warps(block: int) -> int:
    return 4 if block <= 1024 else (8 if block <= 4096 else 16)


def rmsnorm_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and weight.numel() == x.shape[1]
        and weight.dtype in (torch.bfloat16, torch.float32)
    )


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """[M, D] BF16 (unit last stride, any row stride) -> rmsnorm(x) [M, D] BF16 contiguous."""
    assert rmsnorm_supported(x, weight)
    t, d = x.shape
    out = torch.empty((t, d), dtype=x.dtype, device=x.device)
    if t == 0:
        return out
    w = weight if weight.is_contiguous() else weight.contiguous()
    block = triton.next_power_of_2(d)
    _rmsnorm_kernel[(t,)](
        x, w, out, d, x.stride(0), d, _inv(d), _eps(eps), BLOCK=block, num_warps=_warps(block), enable_fp_fusion=False
    )
    return out


def rmsnorm_fp8_swz(x: torch.Tensor, weight: torch.Tensor, eps: float):
    """rmsnorm(x) plus quant_act(y, swizzle=True) from the same registers -> (y BF16 [M, D], codes E4M3 [M, D],
    scales uint8 [MP * KBP] zero-padded), bitwise rmsnorm then quant_act. None when the shape is not one the
    epilogue takes (BF16 contiguous 2-D x, D % 32 == 0, M >= 1)."""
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
        x,
        w,
        out,
        d,
        x.stride(0),
        d,
        _inv(d),
        _eps(eps),
        BLOCK=block,
        q_ptr=q,
        e_ptr=e,
        M=t,
        KBP=kbp,
        SWZ=True,
        num_warps=_warps(block),
        enable_fp_fusion=False,
    )
    return out, q, e


# ---- SwiGLU ----------------------------------------------------------------------------------------------------


@triton.jit
def _swiglu_math(g, u, limit, CLAMP: tl.constexpr):
    if CLAMP:
        u = tl.minimum(tl.maximum(u, -limit), limit)
        g = tl.minimum(g, limit)
    silu = tl.div_rn(g, 1.0 + libdevice.exp(-g))
    return silu * u


@triton.jit
def _swiglu_kernel(
    g_ptr,
    u_ptr,
    out_ptr,
    n,
    cols,
    limit,
    CLAMP: tl.constexpr,
    BLOCK: tl.constexpr,
    e_ptr=None,
    KBP=0,
    NP=0,
    SWZ: tl.constexpr = False,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
    h = _swiglu_math(g, u, limit, CLAMP)
    if SWZ:
        # the next linear's activation quant instead of h: quant_act(h_bf16, swizzle=True)'s codes (out_ptr: E4M3
        # [rows, cols]) and its flat zero-padded scales (e_ptr, [MP * KBP], KBP = cols / 32); the grid covers
        # MP * cols, so the padded rows' scale entries are written 0 here
        hb = h.to(tl.bfloat16).to(tl.float32)  # swiglu's BF16 output
        x = tl.reshape(hb, (BLOCK // 32, 32))
        o2 = tl.reshape(offs, (BLOCK // 32, 32))
        m2 = tl.reshape(m, (BLOCK // 32, 32))
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
        e = _pow2_ceil_exp(amax * _INV_FP8_MAX)
        s = (e << 23).to(tl.float32, bitcast=True)
        q = tl.math.div_rn(x, s[:, None])
        q = tl.minimum(tl.maximum(q, -448.0), 448.0)
        tl.store(out_ptr + o2, q.to(tl.float8e4nv), mask=m2)
        ob = tl.min(o2, axis=1)  # each 32-block lies in one row
        r = ob // cols
        kb = (ob - r * cols) // 32
        so = (r // 128) * (KBP * 128) + (kb // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + kb % 4
        tl.store(e_ptr + so, tl.where(ob < n, e, 0).to(tl.uint8), mask=ob < NP)
    else:
        tl.store(out_ptr + offs, h.to(tl.bfloat16), mask=m)


def clamp_limit(limit) -> float:
    """TRT-LLM's swiglu_limit (None / inf / float) as the kernels' limit (<= 0: no clamp)."""
    if limit is None:
        return 0.0
    limit = float(limit)
    return 0.0 if limit != limit else limit  # NaN: no clamp (TRT-LLM rejects NaN upstream)


def swiglu(g: torch.Tensor, u: torch.Tensor, limit) -> torch.Tensor:
    """[R, C] BF16 g (gate), u (up) -> swiglu [R, C] BF16."""
    limit = clamp_limit(limit)
    g, u = g.contiguous(), u.contiguous()
    out = torch.empty(g.shape, dtype=torch.bfloat16, device=g.device)
    n = g.numel()
    if n == 0:
        return out
    cols = g.shape[-1]
    block = 1024
    _swiglu_kernel[(triton.cdiv(n, block),)](g, u, out, n, cols, limit, CLAMP=limit > 0, BLOCK=block)
    return out


def swiglu_fp8_swz(g: torch.Tensor, u: torch.Tensor, limit):
    """quant_act(swiglu(g, u, limit), swizzle=True) from swiglu's launch: (E4M3 [R, C], uint8 [MP * C/32]
    zero-padded), bitwise swiglu then quant_act. None when the shape is not one it takes (BF16 contiguous [R, C],
    R >= 1, C % 128 == 0)."""
    if (
        g.dim() != 2
        or g.shape != u.shape
        or g.dtype != torch.bfloat16
        or u.dtype != torch.bfloat16
        or not g.is_contiguous()
        or not u.is_contiguous()
        or g.shape[0] == 0
        or g.shape[1] % 128
    ):
        return None
    limit = clamp_limit(limit)
    rows, cols = g.shape
    mp, kbp = (rows + 127) // 128 * 128, cols // 32
    q = torch.empty(rows, cols, dtype=torch.float8_e4m3fn, device=g.device)
    e = torch.empty(mp * kbp, dtype=torch.uint8, device=g.device)
    block = 1024
    n_pad = mp * cols
    _swiglu_kernel[(triton.cdiv(n_pad, block),)](
        g, u, q, rows * cols, cols, limit, CLAMP=limit > 0, BLOCK=block, e_ptr=e, KBP=kbp, NP=n_pad, SWZ=True
    )
    return q, e
