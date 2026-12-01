# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sublayer boundary: post update + the next sublayer's lagged collapse + RMSNorm (czie A0 / hc_split).

Ported from cz-inference-engine 04989526, ``recipes/deepseek_v41/kernels/boundary.py``
(``_hc_post_norm_kernel``, ``hc_post_norm``, the ``_fuse`` policy) and ``kernels/hc_split.py``
(the captured split-row kernel), with their shipped constants.

    h, y = boundary(x, residual, post, comb, pre_lag, norm_w, eps, prologue=0, a=None)
      h = post update of residual with x          [T, 4, D] BF16, the new stream (TRT: residual_cur)
      y = rmsnorm(bf16(collapse(h, pre_lag)))      [T, D] BF16, the next sublayer input (TRT: layer_input)

That is ``mHC.fused_hc_lagged``'s ``residual_cur`` and ``layer_input`` WITHOUT the coefficient
GEMM / Sinkhorn: in V4.1's lagged wiring ``layer_input`` needs only the previous sublayer's ``pre``.
The coefficients of ``h`` come from ``czie_hc_mixes.hc_mixes_fused(h, ...)`` on a side stream;
:func:`lagged_boundary` / :func:`lagged_pre` wire both halves with TensorRT-LLM's return contract.

Launch policy (czie shipped values, host-side, shape + capture state only):
  * captured, T <= SPLIT_MAX_T (64): the split-row kernel, grid (T, S) with S = 10 for T <= 16 else 5
    (D / S columns per CTA, a power of two); each CTA writes its h columns and its BF16 collapse
    columns to a [T, D] scratch, then ONE acq_rel +1 on the row's counter; the last of the row's S
    CTAs to arrive (old == S - 1) re-reads the scratch row (.cg) and runs the norm, then resets the
    counter. No CTA waits on another. Needs T int32 counters (``ops/common/counters.py``, tag
    ``hc_split``); without counters it takes the two-launch form;
  * captured, SPLIT_MAX_T < T < GRAPH_MIN_ROWS (128): two launches, ``czie_stream.hc_post`` (grid
    (T, 5)) then ``czie_stream.hc_pre_norm`` (czie job 1250: one 16-warp program per row loses there);
  * otherwise (eager, or T >= 128): ONE launch, one program per row (BLOCK = next_pow2(D), 16 warps),
    h never re-read from memory.
Every form computes the same bits (same op sequence per element; the norm's D-length tl.sum tree is
fixed by BLOCK and num_warps, identical in all three).

czie measured (graph replay, us per boundary, job 2175 / 2174): split S=10 at T = 4 / 8 / 16: 4.14 /
4.11 / 4.28, S=5 at T = 32 / 64: 4.56 / 5.51, versus its two launches 4.42 / 5.98 / 5.99 / 6.20 / 6.79.

Prologue (TP-combine epilogue folded in): 0 x BF16 as is (TensorRT-LLM's all-reduced x_prev);
1 x FP32 (an FP32 all-reduce output) -> BF16; 2 x FP32 + a BF16 (routed partial sum + shared expert)
-> BF16. Interface for the shared-expert TP port (czie ``shared_tp.combine_moe_hc_post_norm_tpsh`` /
``boundary_f32``): reduce the FP32 routed + shared-slice partial, then call :func:`boundary` with
``prologue=1`` (or with ``prologue=0`` on a BF16 wire sum).

Numerics: see ``czie_stream.py`` (ARITH_TRT default: ``h`` bitwise TensorRT-LLM's post update, ``y``
reordered by the D-length sum of squares only; ARITH_CZIE: czie's bits).

PDL: the split kernel can trigger its dependents at entry (czie ``hc_split_trigger``, shipped on:
the successor wq_a / FFN GEMV stages weights before its own wait, which still blocks until this
grid completed). It never takes the PDL attribute and never waits (its predecessor is the all-reduce).
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from ..common import counters as _counters
from . import czie_hc_mixes as _mixes
from . import czie_stream as _st
from .czie_stream import ARITH_DEFAULT, _collapse4, _eps, _inv, _norm_store, _post4, _post_prologue, _warps

SPLIT_TAG = "hc_split"
GRAPH_MIN_ROWS = 128  # czie DSV41_BOUNDARY_GRAPH_MIN_ROWS
SPLIT_MAX_T = 64  # czie DSV41_BOUNDARY_SPLIT_MAX_T
HC_SIDE_MAX_T = 128  # czie CZ_HC_SIDE_MAX_T: hc_mixes forks to the side stream at T <= 128


# ---- kernels ---------------------------------------------------------------------------------------


@triton.jit
def _store4(h_ptr, t, offs, m, sh_t, sh_c, a0, a1, a2, a3):
    hb = h_ptr + t * sh_t + offs
    h0 = a0.to(tl.bfloat16)
    tl.store(hb, h0, mask=m)
    h1 = a1.to(tl.bfloat16)
    tl.store(hb + sh_c, h1, mask=m)
    h2 = a2.to(tl.bfloat16)
    tl.store(hb + 2 * sh_c, h2, mask=m)
    h3 = a3.to(tl.bfloat16)
    tl.store(hb + 3 * sh_c, h3, mask=m)
    return h0, h1, h2, h3


@triton.jit
def _hc_post_norm_kernel(
    x_ptr, a_ptr, res_ptr, post_ptr, comb_ptr, mix_ptr, w_ptr, h_ptr, y_ptr, D, sx, sa, sr_t, sr_c, sp_t, sp_c,
    sc_t, sc_j, sc_k, sm_t, sm_c, sh_t, sh_c, sy, inv_d, d_f, eps, PROLOGUE: tl.constexpr, ARITH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per row: prologue, post update (h stored), BF16 collapse, norm (y stored)."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < D
    xf = _post_prologue(x_ptr, a_ptr, t, offs, m, sx, sa, PROLOGUE)
    a0, a1, a2, a3 = _post4(xf, res_ptr, post_ptr, comb_ptr, t, offs, m, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k,
                            ARITH)
    h0, h1, h2, h3 = _store4(h_ptr, t, offs, m, sh_t, sh_c, a0, a1, a2, a3)
    # masked lanes: h is 0 there, so the collapse is 0 (only its sign can differ; the square hides it)
    xf2 = _collapse4(h0, h1, h2, h3, mix_ptr, t, sm_t, sm_c, ARITH).to(tl.bfloat16).to(tl.float32)
    _norm_store(xf2, w_ptr, y_ptr + t * sy, offs, m, inv_d, d_f, eps, ARITH)


@triton.jit
def _hc_split_kernel(
    x_ptr, a_ptr, res_ptr, post_ptr, comb_ptr, mix_ptr, w_ptr, h_ptr, y_ptr, xp_ptr, cnt_ptr, D, sx, sa, sr_t,
    sr_c, sp_t, sp_c, sc_t, sc_j, sc_k, sm_t, sm_c, sh_t, sh_c, sy, sxp, inv_d, d_f, eps, S: tl.constexpr,
    PROLOGUE: tl.constexpr, ARITH: tl.constexpr, BC: tl.constexpr, BLOCK: tl.constexpr,
    PDL_TRIGGER_ENTRY: tl.constexpr = False,
):
    """CTA (t, s) owns columns [s * BC, (s + 1) * BC) of row t; the row's last arriver runs the norm."""
    if PDL_TRIGGER_ENTRY:
        # trigger only, no attribute / wait (the predecessor is the cross-GPU all-reduce); the
        # dependent's entry wait still blocks until this whole grid completed. No CTA here spins.
        tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BC + tl.arange(0, BC)
    m = offs < D
    xf = _post_prologue(x_ptr, a_ptr, t, offs, m, sx, sa, PROLOGUE)
    a0, a1, a2, a3 = _post4(xf, res_ptr, post_ptr, comb_ptr, t, offs, m, sr_t, sr_c, sp_t, sp_c, sc_t, sc_j, sc_k,
                            ARITH)
    h0, h1, h2, h3 = _store4(h_ptr, t, offs, m, sh_t, sh_c, a0, a1, a2, a3)
    xpb = _collapse4(h0, h1, h2, h3, mix_ptr, t, sm_t, sm_c, ARITH).to(tl.bfloat16)
    tl.store(xp_ptr + t * sxp + offs, xpb, mask=m)
    # arrive: every store of this CTA is before the barrier; the acq_rel add releases them
    tl.debug_barrier()
    old = tl.atomic_add(cnt_ptr + t, 1, sem="acq_rel", scope="gpu")
    if old == S - 1:
        full = tl.arange(0, BLOCK)
        fm = full < D
        xr = tl.load(xp_ptr + t * sxp + full, mask=fm, other=0.0, cache_modifier=".cg").to(tl.float32)
        _norm_store(xr, w_ptr, y_ptr + t * sy, full, fm, inv_d, d_f, eps, ARITH)
        tl.store(cnt_ptr + t, 0)


# ---- host --------------------------------------------------------------------------------------------


def _split_cfg(t: int, d: int) -> Optional[tuple]:
    """(S, BC) for t rows of width d (czie: S = 10 for T <= 16, else 5), or None when D / S is not
    a power of two."""
    s = 10 if t <= 16 else 5
    if d % s or (d // s) & (d // s - 1):
        return None
    return s, d // s


def _inputs_ok(x, a, residual, post, comb, pre_lag, norm_w, prologue) -> bool:
    if not _st._stream_ok(residual):
        return False
    t, _, d = residual.shape
    return (
        _st._x_ok(x, a, t, d, prologue)
        and _st._mix_ok(post, t)
        and _st._comb_ok(comb, t)
        and _st._mix_ok(pre_lag, t)
        and norm_w.numel() == d
        and norm_w.dtype == torch.bfloat16
    )


def _launch_rows(x, a, residual, post, comb, pre_lag, w, h, y, eps, prologue, arith) -> None:
    t, _, d = residual.shape
    aa = a if a is not None else x
    block = triton.next_power_of_2(d)
    _hc_post_norm_kernel[(t,)](
        x, aa, residual, post, comb, pre_lag, w, h, y, d, x.stride(0), aa.stride(0), residual.stride(0),
        residual.stride(1), post.stride(0), post.stride(1), comb.stride(0), comb.stride(1), comb.stride(2),
        pre_lag.stride(0), pre_lag.stride(1), h.stride(0), h.stride(1), y.stride(0), _inv(d), float(d), _eps(eps),
        PROLOGUE=prologue, ARITH=arith, BLOCK=block, num_warps=_warps(block), enable_fp_fusion=False,
    )


def _launch_split(x, a, residual, post, comb, pre_lag, w, h, y, eps, prologue, arith, cnt, trigger) -> None:
    t, _, d = residual.shape
    sp, bc = _split_cfg(t, d)
    xp = torch.empty(t, d, dtype=torch.bfloat16, device=residual.device)
    aa = a if a is not None else x
    block = triton.next_power_of_2(d)
    _hc_split_kernel[(t, sp)](
        x, aa, residual, post, comb, pre_lag, w, h, y, xp, cnt, d, x.stride(0), aa.stride(0), residual.stride(0),
        residual.stride(1), post.stride(0), post.stride(1), comb.stride(0), comb.stride(1), comb.stride(2),
        pre_lag.stride(0), pre_lag.stride(1), h.stride(0), h.stride(1), y.stride(0), xp.stride(0), _inv(d),
        float(d), _eps(eps), S=sp, PROLOGUE=prologue, ARITH=arith, BC=bc, BLOCK=block,
        **({"PDL_TRIGGER_ENTRY": True} if trigger else {}),
        num_warps=_warps(block), enable_fp_fusion=False,
    )


def boundary(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_lag: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    prologue: int = 0,
    a: Optional[torch.Tensor] = None,
    arith: int = ARITH_DEFAULT,
    trigger_first: bool = False,
    form: Optional[str] = None,
) -> Optional[tuple]:
    """(h, y) of one boundary (module docstring), or None for inputs it does not take.

    x [T, D] (see ``prologue``), residual [T, 4, D] BF16 (any row slice with unit inner stride),
    post / pre_lag [T, 4] FP32, comb [T, 4, 4] FP32, norm_w [D] BF16. ``trigger_first``: the split
    form's entry PDL trigger. ``form`` (tests): force "rows", "split" or "two"."""
    if not _inputs_ok(x, a, residual, post, comb, pre_lag, norm_w, prologue):
        return None
    t, hc, d = residual.shape
    if form is None:
        capturing = torch.cuda.is_current_stream_capturing()
        form = "rows"
        if capturing and t < GRAPH_MIN_ROWS:
            form = "split" if t <= SPLIT_MAX_T and _split_cfg(t, d) is not None else "two"
    cnt = None
    if form == "split":
        cnt = _counters.counters(residual.device, t, tag=SPLIT_TAG) if _split_cfg(t, d) is not None else None
        if cnt is None:
            form = "two"  # czie: no pool (or pool full) keeps the two launches
    if form == "two":
        h = _st.hc_post(x, residual, post, comb, prologue=prologue, a=a, arith=arith)
        return h, _st.hc_pre_norm(h, pre_lag, norm_w, eps, arith=arith)
    h = torch.empty(t, hc, d, dtype=torch.bfloat16, device=residual.device)
    y = torch.empty(t, d, dtype=torch.bfloat16, device=residual.device)
    if t == 0:
        return h, y
    w = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
    if form == "split":
        _launch_split(x, a, residual, post, comb, pre_lag, w, h, y, eps, prologue, arith, cnt, trigger_first)
    else:
        _launch_rows(x, a, residual, post, comb, pre_lag, w, h, y, eps, prologue, arith)
    return h, y


def warm(device, hidden: int, eps: float = 1e-6, arith: int = ARITH_DEFAULT, prologues=(0,)) -> None:
    """Compile every boundary form eagerly (before any capture) on tiny zero inputs, and create the
    counter pool. The split and two-launch forms run only under capture, so the CUDA-graph
    runner's eager warmup never compiles them; a first JIT inside a capture invalidates it.
    Uses a private zeroed counter row (the shared pool rows are untouched)."""
    if torch.cuda.is_current_stream_capturing():
        return
    dev = torch.device(device)
    _counters.ensure_pool(dev)
    for t in (1, 17):  # both split classes (T <= 16: S = 10, else 5); T is not a kernel argument
        res = torch.zeros(t, 4, hidden, dtype=torch.bfloat16, device=dev)
        post = torch.zeros(t, 4, dtype=torch.float32, device=dev)
        comb = torch.zeros(t, 4, 4, dtype=torch.float32, device=dev)
        pre = torch.zeros(t, 4, dtype=torch.float32, device=dev)
        w = torch.ones(hidden, dtype=torch.bfloat16, device=dev)
        for prologue in prologues:
            x = torch.zeros(t, hidden, dtype=torch.bfloat16 if prologue == 0 else torch.float32, device=dev)
            a = torch.zeros(t, hidden, dtype=torch.bfloat16, device=dev) if prologue == 2 else None
            cnt = torch.zeros(t, dtype=torch.int32, device=dev)
            if _split_cfg(t, hidden) is not None:
                h = torch.empty_like(res)
                y = torch.empty(t, hidden, dtype=torch.bfloat16, device=dev)
                for trig in (False, True):
                    _launch_split(x, a, res, post, comb, pre, w, h, y, eps, prologue, arith, cnt, trig)
            boundary(x, res, post, comb, pre, w, eps, prologue=prologue, a=a, arith=arith, form="two")
            boundary(x, res, post, comb, pre, w, eps, prologue=prologue, a=a, arith=arith, form="rows")
    torch.cuda.synchronize(dev)


# ---- TensorRT-LLM-shaped entry points (mHC module + side stream) -----------------------------------


def _side_ok(aux_stream, t: int) -> bool:
    if aux_stream is None or not 0 < t <= HC_SIDE_MAX_T or torch.compiler.is_compiling():
        return False
    from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream

    return do_multi_stream()


def _mixes_ready(mhc, t: int) -> bool:
    """Host check before launching anything: the coefficient half will not fall back."""
    if mhc.mult != 4 or float(mhc.eps) != float(mhc.sinkhorn_eps) or t == 0:
        return False
    fn = mhc.fn
    if fn.dtype != torch.float32 or tuple(fn.shape) != (24, 4 * mhc.hidden_size) or (4 * mhc.hidden_size) % 256:
        return False
    if torch.cuda.is_current_stream_capturing() and _mixes._key(fn) not in _mixes._SPLIT3:
        return False
    return True


def _fork_mixes(mhc, h: torch.Tensor, aux_stream, events, keep: tuple):
    """hc_mixes of h on aux_stream once the current stream reaches this point -> (pre, post, comb), join."""
    from .mhc_lagged_split import MhcSplitJoin

    ev0, ev1 = events
    cur = torch.cuda.current_stream()
    ev0.record()
    with torch.cuda.stream(aux_stream):
        ev0.wait()
        out = _mixes.hc_mixes_for(mhc, h)
        ev1.record()
    if out is None:  # unreachable after _mixes_ready; keep the stream order sane anyway
        ev1.wait()
        raise RuntimeError("czie hc_mixes fell back on the side stream")
    if not torch.cuda.is_current_stream_capturing():
        for o in out:
            o.record_stream(cur)
    return out, MhcSplitJoin(ev1, keep + (h,))


def lagged_boundary(
    mhc,
    x_prev: torch.Tensor,
    residual_prev: torch.Tensor,
    post_mix_prev: torch.Tensor,
    comb_mix_prev: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    aux_stream: Optional[torch.cuda.Stream] = None,
    events: Optional[tuple] = None,
    prologue: int = 0,
    a: Optional[torch.Tensor] = None,
    arith: int = ARITH_DEFAULT,
    trigger_first: bool = False,
) -> Optional[tuple]:
    """Drop-in for ``mHC.fused_hc_lagged`` / ``fused_hc_lagged_split`` (same arguments, same output
    shapes): -> ``((residual_cur, pre_cur, post_cur, comb_cur, layer_input), join)`` or None.

    ``residual_cur`` and ``layer_input`` come from :func:`boundary` on the current stream and are
    usable at once. ``pre/post/comb_cur`` come from ``czie_hc_mixes`` on ``aux_stream`` (when given,
    multi-stream is on and M <= 128: czie's hc side stream) and are valid on the calling stream only
    after ``join.join()``; ``join`` is None when they ran on the current stream."""
    n, hidden = mhc.mult, mhc.hidden_size
    if n != 4 or residual_prev.dtype != torch.bfloat16:
        return None
    outer = residual_prev.shape[:-2]
    res = residual_prev.reshape(-1, n, hidden)
    b = res.shape[0]
    if not _mixes_ready(mhc, b):
        return None
    if res.stride(2) != 1:
        res = res.contiguous()
    x = x_prev.reshape(b, -1)
    post = post_mix_prev.reshape(b, n)
    comb = comb_mix_prev.reshape(b, n, n)
    pre = pre_mix.reshape(b, n)
    hy = boundary(x, res, post, comb, pre, norm_weight, norm_eps, prologue=prologue, a=a, arith=arith,
                  trigger_first=trigger_first)
    if hy is None:
        return None
    h, y = hy
    if _side_ok(aux_stream, b) and events is not None:
        (pre_cur, post_cur, comb_cur), join = _fork_mixes(mhc, h, aux_stream, events, ())
    else:
        pre_cur, post_cur, comb_cur = _mixes.hc_mixes_for(mhc, h)
        join = None
    return (
        (
            h.view(*outer, n, hidden),
            pre_cur.view(*outer, n, 1),
            post_cur.view(*outer, n, 1),
            comb_cur.view(*outer, n, n),
            y.view(*outer, hidden),
        ),
        join,
    )


def lagged_pre(
    mhc,
    residual: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    aux_stream: Optional[torch.cuda.Stream] = None,
    events: Optional[tuple] = None,
    arith: int = ARITH_DEFAULT,
) -> Optional[tuple]:
    """Drop-in for ``mHC.pre_mapping_lagged`` with a norm (resolved stream, e.g. after Engram):
    -> ``((pre_own, post, comb, layer_input), join)`` or None. layer_input = ``czie_stream.hc_pre_norm``
    on the current stream; the coefficients as in :func:`lagged_boundary`."""
    n, hidden = mhc.mult, mhc.hidden_size
    if n != 4 or residual.dtype != torch.bfloat16:
        return None
    outer = residual.shape[:-2]
    res = residual.reshape(-1, n, hidden)
    b = res.shape[0]
    if not _mixes_ready(mhc, b):
        return None
    if res.stride(2) != 1 or res.stride(1) != hidden:
        res = res.contiguous()
    y = _st.hc_pre_norm(res, pre_mix.reshape(b, n), norm_weight, norm_eps, arith=arith)
    if y is None:
        return None
    if _side_ok(aux_stream, b) and events is not None:
        (pre_own, post, comb), join = _fork_mixes(mhc, res, aux_stream, events, (residual,))
    else:
        pre_own, post, comb = _mixes.hc_mixes_for(mhc, res)
        join = None
    return (
        (pre_own.view(*outer, n, 1), post.view(*outer, n, 1), comb.view(*outer, n, n), y.view(*outer, hidden)),
        join,
    )


def warm_hc_mixes(device, hidden: int, sizes=(1, 2, 4, 8, 16, 32, 64, 128), iters: int = 20) -> None:
    """Compile czie_hc_mixes' launch classes eagerly for the given row counts (a dummy weight: the
    per-layer split caches are filled by ``czie_hc_mixes.prepare(mhc.fn)``)."""
    if torch.cuda.is_current_stream_capturing():
        return
    dev = torch.device(device)
    fn = torch.zeros(24, 4 * hidden, dtype=torch.float32, device=dev)
    sc = torch.ones(3, dtype=torch.float32, device=dev)
    base = torch.zeros(24, dtype=torch.float32, device=dev)
    for t in sizes:
        h = torch.zeros(t, 4, hidden, dtype=torch.bfloat16, device=dev)
        _mixes.hc_mixes_fused(h, fn, sc, base, 1e-6, iters, 1e-6)
    _mixes._SPLIT3.pop(_mixes._key(fn), None)
    torch.cuda.synchronize(dev)
