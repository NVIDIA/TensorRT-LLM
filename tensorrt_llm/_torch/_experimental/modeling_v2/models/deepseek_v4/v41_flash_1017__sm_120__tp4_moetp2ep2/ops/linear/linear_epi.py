# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Split-K reduce epilogues for the small-M FP8 linear (port of the engine's kernels/linear_epi.py).

linear_fp8_smallm(partials=True) leaves its [S, M, N] FP32 partials unreduced; each kernel here sums them in index
order s = 0..S-1 exactly as _splitk_reduce_kernel does (acc = p[0]; acc += p[s]), rounds to BF16 (the linear's
output) and runs the next op of the chain on that BF16 value in the same launch. Every epilogue is BITWISE the
unfused chain (linear_fp8_smallm, then elementwise.rmsnorm / swiglu / .float()):

  * reduce_rmsnorm (grid (M,)): the BF16 row is written to a scratch row and re-read with the same load
    expression, BLOCK (next_pow2(N)) and num_warps as elementwise.rmsnorm, so the FP32 row feeding _norm_row has the
    same layout and the D-length tl.sum runs the same tree. enable_fp_fusion=False as rmsnorm.
  * reduce_swiglu (flat over M*N): g = bf16(sum p1), u = bf16(sum p3), then _swiglu_math, BF16 out.
  * reduce_widen (flat): bf16(sum p) widened to FP32.
  * fold_swiglu / fold_widen (M <= 16): the same epilogues inside the GEMM's folded reduce (one launch; fold_swiglu
    runs w1 and w3 in one dual-weight grid).
A side given as split == 1 (a BF16 tensor) is read as is (bf16 -> fp32 -> bf16 is exact).
Outputs are torch.empty per call (graph-pool safe); no host syncs.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import linear_fp8_smallm as _lsm
from . import pdl as _pdl
from .elementwise import _eps, _inv, _norm_row, _swiglu_math, _warps, clamp_limit

_BLOCK = 512  # _splitk_reduce_kernel's block (elementwise kernels: any block is bitwise)
_SW_BLOCK = 1024


@triton.jit
def _sum_split(p_ptr, offs, m, MN, S: tl.constexpr):
    acc = tl.load(p_ptr + offs, mask=m, other=0.0).to(tl.float32)
    for i in tl.static_range(1, S):
        acc += tl.load(p_ptr + i * MN + offs, mask=m, other=0.0)
    return acc


@triton.jit
def _reduce_norm_kernel(
    p_ptr,
    w_ptr,
    xb_ptr,
    out_ptr,
    M,
    D,
    sx,
    so,
    inv_d,
    eps,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL_TRIGGER_LIN: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()  # "reduce_norm": first statement, every CTA (R1, R2)
    if PDL_TRIGGER_LIN:
        tl.extra.cuda.gdc_launch_dependents()  # trigger_kwargs: the next GEMV's (wq_b) weight prefetch
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    acc = _sum_split(p_ptr + row * D, offs, m, M * D, SPLIT)
    tl.store(xb_ptr + row * sx + offs, acc.to(tl.bfloat16), mask=m)
    tl.debug_barrier()  # the CTA's BF16 row is visible to all its threads
    xf = tl.load(xb_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
    _norm_row(xf, w_ptr, out_ptr + row * so, offs, m, inv_d, eps, row)


@triton.jit
def _reduce_swiglu_kernel(
    p1_ptr,
    p3_ptr,
    out_ptr,
    n,
    limit,
    S1: tl.constexpr,
    S3: tl.constexpr,
    CLAMP: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL_TRIGGER_LIN: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()  # "reduce_swiglu": first statement, every CTA (R1, R2)
    if PDL_TRIGGER_LIN:
        tl.extra.cuda.gdc_launch_dependents()  # trigger_kwargs: w2's weight prefetch
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = _sum_split(p1_ptr, offs, m, n, S1).to(tl.bfloat16).to(tl.float32)
    u = _sum_split(p3_ptr, offs, m, n, S3).to(tl.bfloat16).to(tl.float32)
    h = _swiglu_math(g, u, limit, CLAMP)
    tl.store(out_ptr + offs, h.to(tl.bfloat16), mask=m)


@triton.jit
def _reduce_widen_kernel(p_ptr, out_ptr, n, SPLIT: tl.constexpr, BLOCK: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()  # "reduce_widen": first statement, every CTA (R1, R2)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    acc = _sum_split(p_ptr, offs, m, n, SPLIT)
    tl.store(out_ptr + offs, acc.to(tl.bfloat16).to(tl.float32), mask=m)


def reduce_rmsnorm(part: torch.Tensor, weight: torch.Tensor, eps: float, k: int | None = None) -> torch.Tensor:
    """part [S, M, N] FP32 partials -> rmsnorm(bf16(sum_s part[s]), weight, eps) [M, N] BF16.
    k: the GEMV's K (the PDL wait gate; None: decided on (N, BM))."""
    split, m, d = part.shape
    out = torch.empty((m, d), dtype=torch.bfloat16, device=part.device)
    if m == 0:
        return out
    xb = torch.empty((m, d), dtype=torch.bfloat16, device=part.device)
    w = weight if weight.is_contiguous() else weight.contiguous()
    block = triton.next_power_of_2(d)
    _reduce_norm_kernel[(m,)](
        part,
        w,
        xb,
        out,
        m,
        d,
        d,
        d,
        _inv(d),
        _eps(eps),
        SPLIT=split,
        BLOCK=block,
        **_lsm.trigger_kwargs(),
        **_pdl.wait_kwargs("reduce_norm", (d, k, _lsm._bm(m))),
        num_warps=_warps(block),
        enable_fp_fusion=False,
    )
    return out


def _side(r):
    """(tensor, S) for a linear_fp8_smallm(partials=True) result: partials or a BF16 output."""
    return r if isinstance(r, tuple) else (r, 1)


def reduce_swiglu(r1, r3, limit, k: int | None = None) -> torch.Tensor:
    """r1, r3: linear_fp8_smallm(partials=True) results for w1 and w3 (same [M, N]) -> swiglu(g, u) [M, N] BF16."""
    limit = clamp_limit(limit)
    p1, s1 = _side(r1)
    p3, s3 = _side(r3)
    m, n = p1.shape[-2:]
    assert tuple(p3.shape[-2:]) == (m, n)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=p1.device)
    mn = m * n
    if mn == 0:
        return out
    _reduce_swiglu_kernel[(triton.cdiv(mn, _SW_BLOCK),)](
        p1,
        p3,
        out,
        mn,
        limit,
        S1=s1,
        S3=s3,
        CLAMP=limit > 0,
        BLOCK=_SW_BLOCK,
        **_lsm.trigger_kwargs(),
        **_pdl.wait_kwargs("reduce_swiglu", (n, k, _lsm._bm(m))),
    )
    return out


def reduce_widen(part: torch.Tensor, k: int | None = None) -> torch.Tensor:
    """part [S, M, N] FP32 -> bf16(sum_s part[s]).float() [M, N]."""
    split, m, n = part.shape
    out = torch.empty((m, n), dtype=torch.float32, device=part.device)
    mn = m * n
    if mn:
        _reduce_widen_kernel[(triton.cdiv(mn, _BLOCK),)](
            part,
            out,
            mn,
            SPLIT=split,
            BLOCK=_BLOCK,
            num_warps=4,
            **_pdl.wait_kwargs("reduce_widen", (n, k, _lsm._bm(m))),
        )
    return out


def _fold_cfg(x2: torch.Tensor, n: int, override):
    """linear_fp8_smallm's cached pick() for (M, N, K, override), or None when its split-K reduce cannot fold into
    the GEMM (split 1, FOLD off, BM > FOLD_MAX_BM outside stage B's BM = 32 shapes: _lsm.fold_bm_ok)."""
    m, k = x2.shape
    c = _lsm.config(m, n, k, x2.device, override)
    if not (_lsm.FOLD and c[3] > 1 and _lsm.fold_bm_ok(c[0], n, k) and m > 0):
        return None
    return c


def _launch(x2, w, s, part, out, cnt, c, n, grid=None, **kw):
    bm, bn, bk, split, kps, warps, stages, grid1, _, mx = c
    m, k = x2.shape
    # the folded GEMM: linear_fp8_smallm's launch at (N, K, BM) (FOLD, MX, PDL kwargs) + EPI / DUAL
    _lsm._lin_fp8_splitk_kernel[grid or grid1](
        x2,
        w,
        s.view(torch.uint8),
        part,
        out,
        out,
        out,
        cnt,
        m,
        n,
        k,
        s.shape[1],
        kps,
        BM=bm,
        BN=bn,
        BK=bk,
        ONE=False,
        DEBUG=False,
        FOLD=True,
        SPLIT=split,
        RR=_lsm.fold_rr(bm, n, k),
        **({"MX": True, "PROMOTE": mx == 2} if mx else {}),
        **(_lsm.pdl_kwargs("linear_fp8_smallm", (n, k, bm)) if (n, k) not in _lsm.NO_PDL_NK else {}),
        **kw,
        num_warps=warps,
        num_stages=stages,
    )


def fold_widen(x2: torch.Tensor, w: torch.Tensor, s: torch.Tensor, override=None) -> torch.Tensor | None:
    """One launch (M <= 16, split > 1): bf16(x @ w^T).float() [M, N] FP32, bitwise linear_fp8_smallm(partials=True)
    + reduce_widen. None: not foldable here (the caller runs the two-launch path)."""
    n = w.shape[0]
    c = _fold_cfg(x2, n, override)
    if c is None or c[7][0] * c[7][2] > _lsm._CNT_TILES:
        return None
    cnt = _lsm._counters(x2.device)
    if cnt is None:
        return None
    m = x2.shape[0]
    out = torch.empty((m, n), dtype=torch.float32, device=x2.device)
    part = torch.empty((c[3], m, n), dtype=torch.float32, device=x2.device)
    _launch(x2, w, s, part, out, cnt, c, n, EPI=1)
    return out


def fold_swiglu(
    x2: torch.Tensor, w1: torch.Tensor, s1: torch.Tensor, w3: torch.Tensor, s3: torch.Tensor, limit, override=None
) -> torch.Tensor | None:
    """One dual-weight launch (M <= 16, split > 1): swiglu(bf16(x @ w1^T), bf16(x @ w3^T)) [M, N] BF16, bitwise
    linear_fp8_smallm(partials=True) on w1 and on w3 (same pick() row) + reduce_swiglu. None: not foldable here."""
    limit = clamp_limit(limit)
    n = w1.shape[0]
    if w3.shape != w1.shape or s3.shape != s1.shape or not _lsm.supported(w1, s1) or not _lsm.supported(w3, s3):
        return None
    c = _fold_cfg(x2, n, override)
    if c is None:
        return None
    grid = c[7]
    if grid[0] * grid[2] > _lsm._CNT_TILES:
        return None
    cnt = _lsm._counters(x2.device)
    if cnt is None:
        return None
    m = x2.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x2.device)
    part = torch.empty((2 * c[3], m, n), dtype=torch.float32, device=x2.device)
    _launch(
        x2,
        w1,
        s1,
        part,
        out,
        cnt,
        c,
        n,
        grid=(2 * grid[0], grid[1], grid[2]),
        EPI=2,
        DUAL=True,
        w3_ptr=w3,
        ws3_ptr=s3.view(torch.uint8),
        limit=limit,
        CLAMP=limit > 0,
    )
    return out


def linear_fp8_rmsnorm(
    x2: torch.Tensor, w: torch.Tensor, s: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """rmsnorm(linear_fp8_smallm(x2, w, s), weight, eps): the split-K reduce and the norm in one launch (split > 1),
    bitwise the unfused chain."""
    r = _lsm.linear_fp8_smallm(x2, w, s, partials=True)
    if isinstance(r, tuple):
        return reduce_rmsnorm(r[0], weight, eps, k=w.shape[1])
    from .elementwise import rmsnorm

    return rmsnorm(r, weight, eps)


def linear_fp8_swiglu(
    x2: torch.Tensor, w1: torch.Tensor, s1: torch.Tensor, w3: torch.Tensor, s3: torch.Tensor, limit
) -> torch.Tensor:
    """swiglu(linear_fp8_smallm(x2, w1), linear_fp8_smallm(x2, w3)): one dual launch (fold_swiglu) where the fold
    applies (M <= 16; M <= 32 at stage B's FOLD_LIN32 shapes), else two partial GEMMs + one reduce_swiglu; bitwise the
    unfused chain either way."""
    if _lsm.fold_bm_ok(_lsm._bm(x2.shape[0]), w1.shape[0], x2.shape[1]):
        h = fold_swiglu(x2, w1, s1, w3, s3, limit)
        if h is not None:
            return h
    r1 = _lsm.linear_fp8_smallm(x2, w1, s1, partials=True)
    r3 = _lsm.linear_fp8_smallm(x2, w3, s3, partials=True)
    return reduce_swiglu(r1, r3, limit, k=w3.shape[1])


def linear_fp8_widen(x2: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """linear_fp8_smallm(x2, w, s).float() (folded where _lsm.fold_bm_ok, else partials + reduce_widen), bitwise."""
    if _lsm.fold_bm_ok(_lsm._bm(x2.shape[0]), w.shape[0], x2.shape[1]):
        y = fold_widen(x2, w, s)
        if y is not None:
            return y
    r = _lsm.linear_fp8_smallm(x2, w, s, partials=True)
    if isinstance(r, tuple):
        return reduce_widen(r[0], k=w.shape[1])
    return r.float()
