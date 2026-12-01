# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""mHC coefficients of a materialized stream in two launches (czie ``dsv41.hc_mixes`` impl "fused").

Ported from cz-inference-engine 04989526, ``recipes/deepseek_v41/kernels/hc.py`` (``hc_mixes_fused``,
``hc_front``, ``_hc_tail_kernel``, the lane-parallel Sinkhorn) with its shipped configuration.

    pre, post, comb = hc_mixes_fused(h, fn, scale, base, norm_eps, iters, eps, post_mult)

h [M, 4, D] BF16 (the post-updated residual stream), fn [24, 4*D] FP32, scale [3], base [24] FP32 ->
pre [M, 4], post [M, 4], comb [M, 4, 4] FP32 (comb[t, j, k]: source stream j, output stream k, the
layout ``mHC`` / ``mhc_fused_hc`` use). This is exactly the coefficient half of TensorRT-LLM's
``mHC.fused_hc_lagged`` / ``pre_mapping_lagged`` (their ``pre_cur, post_cur, comb_cur``), without the
post update or the collapse: in czie the boundary kernel on the main stream writes the stream and
the next layer input (``czie_boundary.py``) and this op runs on a side stream on its output.

Kernel 1 (front), grid (row blocks, K splits): reads h once in BF16 and accumulates in FP32
  ``proj = h @ fn^T`` and ``sumsq = sum h*h``, with fn held as a cached exact 3-way BF16 split
  ``fn = hi + mid + lo`` (each BF16; h is BF16, so every tensor-core product is exact and only the
  FP32 accumulation rounds). MODE 1 (shipped): the hi part's dot runs in a fresh accumulator per BK
  chunk added with an IEEE add (the MMA's internal accumulation truncates). Partials [S, M, 32]
  (cols 0..23 proj, col 24 sumsq), plain stores, no atomics.
Kernel 2 (tail), 16 lanes per token: sums the S partials in fixed order, ``r = rsqrt(sumsq/K + norm_eps)``,
  the scale/base affines, ``pre = sigmoid + eps``, ``post = post_mult * sigmoid``, softmax over each
  row of 4 (warp shuffles), then the Sinkhorn: ``comb = softmax + eps``, column normalize, then
  ``iters - 1`` (row, column) passes, every division ``div_rn``, FMA contraction off.

Numerics class vs TensorRT-LLM's ``mhc_fused_hc`` coefficients: *reordered* (and approximation
differences), never bitwise. Both are FP32-accurate transcriptions of the same reference
(``hc_mixes`` / ``hc_split_sinkhorn``) with the same constants (``norm_eps`` = rms_norm_eps,
``eps`` = hc_eps for both the pre offset and the Sinkhorn, ``iters`` = hc_sinkhorn_iters,
``post_mult`` = 2). They differ in: the GEMM's FP32 accumulation order (3-way BF16 MMA split here,
FP32 FMA split-K there); exp (libdevice ``expf`` here, ``__expf`` there: mhcKernels build with
--use_fast_math); divisions (``div_rn`` here, multiply by an approximate reciprocal there); the
4-term sum orders (row ``(a + c) + (b + d)``, column ``((a + b) + c) + d`` here; row
``((a + b) + c) + d``, column ``(a + b) + (c + d)`` there). Expect |delta| ~1e-6 relative on pre/post
and ~1e-5 on comb; both sit well inside TensorRT-LLM's own reference tolerances (rtol 1e-4 pre/post,
1e-3 comb). czie's bitwise oracle for this op is its ``hc_mixes`` "triton" impl, not ported.

Capture rules: the weight split is cached per fn tensor and must be filled EAGERLY
(:func:`prepare`, or any eager call) before a CUDA-graph capture; a capture that finds no cache
returns None (fallback) instead of allocating in the graph pool. Allocations per call are
``torch.empty`` of shapes only; no host syncs.

PDL (czie pdl_succ "hc_tail", shipped on for M <= 32): the front triggers its dependents at entry,
the tail launches with the programmatic attribute and waits first thing; the tail's wait still
blocks until the whole front grid completed. Off unless TensorRT-LLM's PDL switch is on.
"""

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

HC = 4
NMIX = (2 + HC) * HC  # 24
_NPAD = 32
_NSS = NMIX  # partials column holding the sum of squares
HC_TAIL_PDL_MAX_T = 32  # czie: decode buckets only (front grid ceil(T/BM) x 160 CTAs: one wave)
FRONT_MODE = 1  # czie shipped MODE (see the module docstring)


# ---- lane-parallel Sinkhorn: 16 lanes per token, lane 4i+j holds comb[i][j] -----------------------
# A 1-D block of exactly 32*num_warps elements has one element per thread (element g -> thread g), so
# lane = g % 32 and a token's 16 entries sit in lanes 16*(t%2) .. 16*(t%2)+15 of one warp. Row sums
# (comb.sum(-1)) use the xor tree (a + c) + (b + d); column sums (comb.sum(-2)) gather rows 0..3 of
# column j and add ((a + b) + c) + d: the association orders of torch's CUDA reductions, so the
# Sinkhorn is bitwise the torch reference body on the same softmax input.


@triton.jit
def _shfl_xor1(x):
    y = tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, 1, 0x1f, 0xffffffff;",
        "=r,r",
        [x.to(tl.int32, bitcast=True)],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return y.to(tl.float32, bitcast=True)


@triton.jit
def _shfl_xor2(x):
    y = tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, 2, 0x1f, 0xffffffff;",
        "=r,r",
        [x.to(tl.int32, bitcast=True)],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return y.to(tl.float32, bitcast=True)


@triton.jit
def _shfl_idx(x, src):
    y = tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
        "=r,r,r",
        [x.to(tl.int32, bitcast=True), src],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return y.to(tl.float32, bitcast=True)


@triton.jit
def _rowsum4(c):
    u = c + _shfl_xor2(c)
    return u + _shfl_xor1(u)


@triton.jit
def _colsum4(c, src0):
    v0 = _shfl_idx(c, src0)
    v1 = _shfl_idx(c, src0 + 4)
    v2 = _shfl_idx(c, src0 + 8)
    v3 = _shfl_idx(c, src0 + 12)
    return ((v0 + v1) + v2) + v3


@triton.jit
def _sinkhorn_lanes(c, lane, eps, ITERS):
    """c = softmax + eps in the 16-lane layout -> Sinkhorn-normalized comb (same layout)."""
    src0 = lane & 19  # token base (lane & 16) + column (lane & 3)
    c = tl.math.div_rn(c, _colsum4(c, src0) + eps)
    for _ in range(ITERS - 1):
        c = tl.math.div_rn(c, _rowsum4(c) + eps)
        c = tl.math.div_rn(c, _colsum4(c, src0) + eps)
    return c


@triton.jit
def _sinkhorn4_lanes_kernel(s_ptr, out_ptr, N, eps, ITERS, NL: tl.constexpr):
    g = tl.program_id(0) * NL + tl.arange(0, NL)
    m = g < N
    lane = tl.arange(0, NL) % 32
    c = tl.load(s_ptr + g, mask=m, other=1.0) + eps
    c = _sinkhorn_lanes(c, lane, eps, ITERS)
    tl.store(out_ptr + g, c, mask=m)


def _lanes_warps(t: int) -> int:
    return 1 if t <= 16 else (2 if t <= 128 else 4)


def sinkhorn4(s: torch.Tensor, eps: float, iters: int) -> torch.Tensor:
    """The reference's post-softmax tail on ``s`` [T, 4, 4] FP32 contiguous (one launch): bitwise
    ``c = s + eps; c /= c.sum(-2) + eps; (c /= c.sum(-1) + eps; c /= c.sum(-2) + eps) x (iters - 1)``
    in torch on CUDA. Test hook for the tail's Sinkhorn."""
    t = s.shape[0]
    out = torch.empty_like(s)
    nw = _lanes_warps(t)
    nl = 32 * nw
    n = t * 16
    _sinkhorn4_lanes_kernel[(triton.cdiv(n, nl),)](
        s, out, n, float(eps), int(iters), NL=nl, num_warps=nw, enable_fp_fusion=False
    )
    return out


# ---- weight split cache (eager fill only) ---------------------------------------------------------

_SPLIT3: dict = {}  # key -> ([3, K, 32] BF16, fn)  (holding fn keeps data_ptr unique)
_FN32: dict = {}  # key -> ([K, 32] FP32, fn)


def _key(fn: torch.Tensor) -> tuple:
    return (fn.data_ptr(), tuple(fn.shape), tuple(fn.stride()), fn.dtype, fn.device, fn._version)


def _split3(fn: torch.Tensor) -> Optional[torch.Tensor]:
    """fn [N, K] FP32 -> [3, K, 32] BF16 (hi, mid, lo; columns N..31 zero), cached per weight."""
    key = _key(fn)
    v = _SPLIT3.get(key)
    if v is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # never fill inside a capture (graph pool / side stream)
        w = fn.float()
        parts = []
        for _ in range(3):
            p = w.to(torch.bfloat16)
            parts.append(p)
            w = w - p.float()
        out = torch.zeros(3, fn.shape[1], _NPAD, dtype=torch.bfloat16, device=fn.device)
        out[:, :, : fn.shape[0]] = torch.stack(parts).transpose(1, 2)
        v = _SPLIT3[key] = (out, fn)
    return v[0]


def _fn32(fn: torch.Tensor) -> Optional[torch.Tensor]:
    """fn [N, K] FP32 -> [K, 32] FP32 (columns N..31 zero), cached per weight (MODE 2 only)."""
    key = _key(fn)
    v = _FN32.get(key)
    if v is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        out = torch.zeros(fn.shape[1], _NPAD, dtype=torch.float32, device=fn.device)
        out[:, : fn.shape[0]] = fn.float().t()
        v = _FN32[key] = (out, fn)
    return v[0]


def prepare(fn: torch.Tensor) -> None:
    """Fill the split cache for ``fn`` eagerly (post_load_weights / warmup, outside any capture)."""
    _split3(fn)


def clear_cache() -> None:
    """Drop every cached split (after a weight reload that reuses storage)."""
    _SPLIT3.clear()
    _FN32.clear()


# ---- kernels ---------------------------------------------------------------------------------------


@triton.jit
def _hc_front_kernel(
    h_ptr,
    w_ptr,
    p_ptr,
    M,
    stride_h,
    zero,
    K: tl.constexpr,
    NSS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    TPS: tl.constexpr,
    MODE: tl.constexpr,
    PDL_TRIGGER_ENTRY: tl.constexpr = False,
):
    """MODE 0: 3-way BF16 tensor-core dots, one accumulator chain; MODE 1 (shipped): same, but the
    hi part's dot runs in a fresh accumulator per BK chunk added with an IEEE add; MODE 2: FP32
    IEEE dot on the FP32 weight (w_ptr is then [K, 32] FP32).
    PDL_TRIGGER_ENTRY: trigger only, at entry (no attribute, no wait: on the side stream it follows
    the fork's event wait); the PDL-launched tail's wait still blocks until this grid completed."""
    if PDL_TRIGGER_ENTRY:
        tl.extra.cuda.gdc_launch_dependents()
    pid_m = tl.program_id(0)
    s = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    rm = rows < M
    n = tl.arange(0, 32)
    kk = tl.arange(0, BK)
    acc_h = tl.zeros([BM, 32], dtype=tl.float32)
    acc_l = tl.zeros([BM, 32], dtype=tl.float32)
    zacc = tl.full([BM, 32], zero, dtype=tl.float32)  # runtime zero: keeps the add out of the MMA
    ss = tl.zeros([BM], dtype=tl.float32)
    hrow = h_ptr + rows.to(tl.int64)[:, None] * stride_h
    for it in range(TPS):
        k = (s * TPS + it) * BK + kk
        a = tl.load(hrow + k[None, :], mask=rm[:, None], other=0.0)
        af = a.to(tl.float32)
        ss += tl.sum(af * af, axis=1)
        wp = w_ptr + k[:, None] * 32 + n[None, :]
        if MODE == 2:
            acc_h = tl.dot(af, tl.load(wp), acc_h, input_precision="ieee")
        else:
            bh = tl.load(wp)
            bm = tl.load(wp + K * 32)
            bl = tl.load(wp + 2 * K * 32)
            if MODE == 1:
                acc_h = acc_h + tl.dot(a, bh, zacc)
            else:
                acc_h = tl.dot(a, bh, acc_h)
            acc_l = tl.dot(a, bm, acc_l)
            acc_l = tl.dot(a, bl, acc_l)
    out = acc_h + acc_l
    out = tl.where(n[None, :] == NSS, ss[:, None], out)
    tl.store(p_ptr + (s * M + rows.to(tl.int64))[:, None] * 32 + n[None, :], out, mask=rm[:, None])


@triton.jit
def _hc_tail_kernel(
    p_ptr,
    sc_ptr,
    b_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    T,
    kf,
    norm_eps,
    eps,
    post_mult,
    ITERS,
    S: tl.constexpr,
    NSS: tl.constexpr,
    NL: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        gdc_wait_with_memory_clobber()  # first statement, every program
    g = tl.program_id(0) * NL + tl.arange(0, NL)
    lane = tl.arange(0, NL) % 32
    t = g // 16
    e = g % 16
    valid = t < T
    pm = valid & (e < 8)
    rowp = p_ptr + t.to(tl.int64) * 32
    v = tl.load(rowp + 8 + e, mask=valid, other=0.0)
    ss = tl.load(rowp + NSS, mask=valid, other=1.0)
    pp = tl.load(rowp + e, mask=pm, other=0.0)
    for s in tl.static_range(1, S):
        q = rowp + s * T * 32
        v += tl.load(q + 8 + e, mask=valid, other=0.0)
        ss += tl.load(q + NSS, mask=valid, other=0.0)
        pp += tl.load(q + e, mask=pm, other=0.0)
    r = libdevice.rsqrt(ss / kf + norm_eps)
    # comb logits -> softmax over the row's 4 lanes
    z = (v * r) * tl.load(sc_ptr + 2) + tl.load(b_ptr + 8 + e)
    mx = tl.maximum(z, _shfl_xor1(z))
    mx = tl.maximum(mx, _shfl_xor2(mx))
    ex = libdevice.exp(z - mx)
    den = ex + _shfl_xor1(ex)
    den = den + _shfl_xor2(den)
    c = tl.math.div_rn(ex, den) + eps
    c = _sinkhorn_lanes(c, lane, eps, ITERS)
    tl.store(comb_ptr + g, c, mask=valid)
    # pre (lanes 0..3) / post (lanes 4..7)
    y = (pp * r) * tl.load(sc_ptr + e // 4, mask=pm, other=0.0) + tl.load(b_ptr + e, mask=pm, other=0.0)
    sg = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-y))
    tl.store(pre_ptr + t * 4 + e, sg + eps, mask=valid & (e < 4))
    tl.store(post_ptr + t * 4 + (e - 4), post_mult * sg, mask=pm & (e >= 4))


def _front_cfg(m: int, k: int) -> tuple:
    """(BM, BK, splits, num_warps, num_stages, MODE) from shapes only (czie graph-replay sweep, jobs
    401/411: decode wants ~160 short K splits; large M wants 128-row blocks and ~2 programs per SM)."""
    if m <= 128:
        bm, bk, s, nw = (16 if m <= 16 else 32 if m <= 32 else 64), 128, 160, 4
    else:
        bm, bk, nw = 128, 64, 8
        rb = triton.cdiv(m, bm)
        s = 1
        for d in (1, 2, 4, 5, 8, 10, 16, 20, 32, 40, 64, 80, 160):
            if rb * d <= 400:
                s = d
    tiles = k // bk
    while tiles % s:
        s -= 1
    return bm, bk, s, nw, 2, FRONT_MODE


def supported(h: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor) -> bool:
    """Host gate (shapes / dtypes only, no sync)."""
    if not h.is_cuda or h.dim() != 3 or h.shape[1] != HC or h.dtype != torch.bfloat16 or h.shape[0] == 0:
        return False
    k = h.shape[1] * h.shape[2]
    if fn.dtype != torch.float32 or tuple(fn.shape) != (NMIX, k) or k % 256:
        return False
    if scale.numel() != 3 or base.numel() != NMIX:
        return False
    return h.stride(2) == 1 and h.stride(1) == h.shape[2]


def hc_front(h: torch.Tensor, fn: torch.Tensor, trigger: bool = False) -> Optional[torch.Tensor]:
    """Kernel 1 alone: h [T, 4, D] BF16, fn [24, 4*D] FP32 -> partials [S, T, 32] FP32 (cols 0..23 =
    partial h @ fn^T, col 24 = partial sum of h*h); None when the weight cache is missing in a capture."""
    t, k = h.shape[0], h.shape[1] * h.shape[2]
    bm, bk, s, nw, ns, mode = _front_cfg(t, k)
    w = _fn32(fn) if mode == 2 else _split3(fn)
    if w is None:
        return None
    part = torch.empty(s, t, 32, dtype=torch.float32, device=h.device)
    _hc_front_kernel[(triton.cdiv(t, bm), s)](
        h,
        w,
        part,
        t,
        h.stride(0),
        0.0,
        K=k,
        NSS=_NSS,
        BM=bm,
        BK=bk,
        TPS=k // bk // s,
        MODE=mode,
        **({"PDL_TRIGGER_ENTRY": True} if trigger else {}),
        num_warps=nw,
        num_stages=ns,
    )
    return part


def _pdl_default(t: int) -> bool:
    if not 0 < t <= HC_TAIL_PDL_MAX_T:
        return False
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    return get_env_enable_pdl()


def hc_mixes_fused(
    h: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_eps: float,
    iters: int,
    eps: float,
    post_mult: float = 2.0,
    pdl: Optional[bool] = None,
) -> Optional[tuple]:
    """(pre [M, 4], post [M, 4], comb [M, 4, 4]) FP32 of the stream ``h`` [M, 4, D] BF16, or None
    when the shape is not one the kernels take or the weight split is not cached during a capture
    (the caller then runs TensorRT-LLM's ``mhc_fused_hc``). ``pdl`` None: czie's shipped rule
    (M <= 32 and TensorRT-LLM's PDL switch)."""
    if not supported(h, fn, scale, base):
        return None
    t = h.shape[0]
    k = h.shape[1] * h.shape[2]
    use_pdl = _pdl_default(t) if pdl is None else (bool(pdl) and 0 < t <= HC_TAIL_PDL_MAX_T)
    part = hc_front(h, fn, trigger=use_pdl)
    if part is None:
        return None
    s = part.shape[0]
    sc = scale.float().contiguous()
    b = base.float().contiguous()
    pre = torch.empty(t, 4, dtype=torch.float32, device=h.device)
    post = torch.empty(t, 4, dtype=torch.float32, device=h.device)
    comb = torch.empty(t, 4, 4, dtype=torch.float32, device=h.device)
    tw = _lanes_warps(t)
    nl = 32 * tw
    _hc_tail_kernel[(triton.cdiv(t * 16, nl),)](
        part,
        sc,
        b,
        pre,
        post,
        comb,
        t,
        float(k),
        float(norm_eps),
        float(eps),
        float(post_mult),
        int(iters),
        S=s,
        NSS=_NSS,
        NL=nl,
        **({"USE_PDL": True, "launch_pdl": True} if use_pdl else {}),
        num_warps=tw,
        enable_fp_fusion=False,
    )
    return pre, post, comb


def hc_mixes_for(mhc, h: torch.Tensor, pdl: Optional[bool] = None) -> Optional[tuple]:
    """:func:`hc_mixes_fused` with an ``mHC`` module's parameters and constants (hyper_connection.py:
    ``norm_eps`` for the mixer RMS, ``eps`` for pre, ``sinkhorn_eps`` for the Sinkhorn: czie uses one
    hc_eps for both, so they must be equal), returned in ``mHC``'s shapes:
    (pre [M, 4, 1], post [M, 4, 1], comb [M, 4, 4]) or None."""
    if mhc.mult != HC or float(mhc.eps) != float(mhc.sinkhorn_eps):
        return None
    out = hc_mixes_fused(
        h.reshape(-1, HC, mhc.hidden_size),
        mhc.fn,
        mhc.scale,
        mhc.base,
        mhc.norm_eps,
        mhc.sinkhorn_iters,
        mhc.eps,
        mhc.post_mult_value,
        pdl=pdl,
    )
    if out is None:
        return None
    pre, post, comb = out
    return pre.unsqueeze(-1), post.unsqueeze(-1), comb


def hc_mixes_reference(
    h: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_eps: float,
    iters: int,
    eps: float,
    post_mult: float = 2.0,
) -> tuple:
    """czie's ``dsv41.hc_mixes`` reference body (torch; FP32-accurate even under TF32 cuBLAS: h is
    BF16-exact, fn is split into a BF16-exact high part and the remainder). Test oracle."""
    x = h.flatten(-2).float()
    w = fn.float()
    hi = w.to(torch.bfloat16).float()
    mixes = torch.nn.functional.linear(x, hi) + torch.nn.functional.linear(x, w - hi)
    mixes = mixes * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    sc, b = scale.float(), base.float()
    pre = torch.sigmoid(mixes[:, :HC] * sc[0] + b[:HC]) + eps
    post = post_mult * torch.sigmoid(mixes[:, HC : 2 * HC] * sc[1] + b[HC : 2 * HC])
    comb = (mixes[:, 2 * HC :] * sc[2] + b[2 * HC :]).view(-1, HC, HC)
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb
