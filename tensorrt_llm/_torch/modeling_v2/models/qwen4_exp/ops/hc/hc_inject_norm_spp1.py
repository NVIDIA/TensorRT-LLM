# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bitwise-exact CuTe `SPP=1` (`grid=(HC, rows)`) `hc_inject_norm`
with early `griddepcontrol_launch_dependents()` at TOP so `HC1` prefetches weights concurrently!
Extended with `WITH_SHARED=True` (`routed + sigmoid(gate) * shared`, exact fp32->bf16
rounding matching `_stock_hc_inject_norm`) so all 103/103 HC sites take the fast SPP=1 PDL path."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm as _lv
from cutlass.cutlass_dsl import T as _TT
from cutlass.cutlass_dsl import dsl_user_op as _du

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import dep_a2a_combine_fold as _cf
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import dep_lamport_rs_inject as _rs

_hn = _cf._hn
_SPLIT_T = _cf._SPLIT_T
_RED_W = _cf._RED_W
_VEC = _cf._VEC


@_du
def _ld_bf16_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _lv.inline_asm(
            _TT.f32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; ld.global.nc.u16 h, [$1]; cvt.f32.bf16 $0, h; }",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_lv.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@_du
def _ld_bf16_f32_coh(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Coherent (non-.nc) load with side effects so ptxas/LLVM cannot hoist above griddepcontrol_wait()."""
    return Float32(
        _lv.inline_asm(
            _TT.f32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; ld.global.u16 h, [$1]; cvt.f32.bf16 $0, h; }",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_lv.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# ---- Cross-layer L2 prefetch PTX primitives (pure cache hints, 0 bit diff) ----
@_du
def _bulk_pf(addr: Int64, nbytes: Int32, *, loc=None, ip=None) -> None:
    _lv.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), nbytes.ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_lv.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@_du
def _policy_evl(*, loc=None, ip=None) -> Int64:
    return Int64(
        _lv.inline_asm(
            _TT.i64(),
            [],
            "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_lv.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@_du
def _bulk_pf_evl(addr: Int64, nbytes: Int32, pol: Int64, *, loc=None, ip=None) -> None:
    _lv.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            nbytes.ir_value(loc=loc, ip=ip),
            pol.ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.prefetch.L2.global.L2::cache_hint [$0], $1, $2;",
        "l,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_lv.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@_du
def _pf_line(addr: Int64, *, loc=None, ip=None) -> None:
    _lv.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_lv.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@_du
def _pf_line_evl(addr: Int64, *, loc=None, ip=None) -> None:
    _lv.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2::evict_last [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_lv.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.kernel
def _hc_inj_spp1_k(
    hc_b: Int64,
    blk_b: Int64,
    inj_b: Int64,
    sh_b: Int64,
    gate_b: Int64,
    w_b: Int64,
    hco_b: Int64,
    nrm_b: Int64,
    s_hc: Int32,
    s_blk: Int32,
    s_inj: Int32,
    s_sh: Int32,
    s_gate: Int32,
    eps: Float32,
    N: cutlass.Constexpr[int],
    HC: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    WITH_SHARED: cutlass.Constexpr[bool],
):
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    s_idx, row, _ = cute.arch.block_idx()
    one = Int32(1)
    row64 = Int64(row)
    col = Int64(tidx * _VEC)
    width = Int64(HC * N)
    n_b: cutlass.Constexpr = N // _VEC - _SPLIT_T
    pb = cutlass.Array(Float32, 2 * n_b, space=cutlass.AddressSpace.smem, alignment=16)
    red = cutlass.Array(Float32, _RED_W, space=cutlass.AddressSpace.smem, alignment=16)

    # Load hc, norm weight & inject BEFORE PDL wait (all ready before producer!)
    xw = _hn._ldg_v4(hc_b + (row64 * Int64(s_hc) + Int64(s_idx) * Int64(N) + col) * 2, one)
    ww = _hn._ldg_v4(w_b + (Int64(s_idx) * Int64(N) + col) * 2, one)
    g = _ld_bf16_f32(inj_b + (row64 * Int64(s_inj) + Int64(s_idx)) * 2)
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()

    bv = _hn._vals(_hn._ldg_v4(blk_b + (row64 * Int64(s_blk) + col) * 2, one))
    if cutlass.const_expr(WITH_SHARED):
        sg = _hn._sigmoid(_ld_bf16_f32_coh(gate_b + row64 * Int64(s_gate) * 2))
        shv = _hn._vals(_hn._ldg_v4(sh_b + (row64 * Int64(s_sh) + col) * 2, one))
        bv = [_hn._round_bf16(_hn._fma(sg, shv[e], bv[e])) for e in range(_VEC)]
    xv = _hn._vals(xw)
    ra = [_hn._round_bf16(_hn._fma(g, bv[e], xv[e])) for e in range(_VEC)]
    _hn._stg_v4(
        hco_b + (row64 * width + Int64(s_idx) * Int64(N) + col) * 2,
        one,
        *[_hn._bf16x2(ra[2 * i], ra[2 * i + 1]) for i in range(4)],
    )
    p0 = _hn._add(
        _hn._fma(ra[0], ra[0], _hn._mul(ra[2], ra[2])),
        _hn._fma(ra[4], ra[4], _hn._mul(ra[6], ra[6])),
    )
    p1 = _hn._add(
        _hn._fma(ra[1], ra[1], _hn._mul(ra[3], ra[3])),
        _hn._fma(ra[5], ra[5], _hn._mul(ra[7], ra[7])),
    )
    if tidx >= _SPLIT_T:
        bi = tidx - _SPLIT_T
        pb[bi] = p0
        pb[n_b + bi] = p1
    cute.arch.sync_threads()
    if tidx < _SPLIT_T:
        warp = tidx // 32
        q0 = Float32(0.0)
        q1 = Float32(0.0)
        if tidx < n_b:
            q0 = pb[tidx]
            q1 = pb[n_b + tidx]
        v = _hn._add(_hn._add(p0, q0), _hn._add(p1, q1))
        for off in cutlass.range_constexpr(5):
            v = _hn._add(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> off))
        if tidx % 32 == 0:
            red[warp] = v
    cute.arch.sync_threads()
    v = red[tidx % (_SPLIT_T // 32)]
    for off in cutlass.range_constexpr(3):
        v = _hn._add(v, cute.arch.shuffle_sync_bfly(v, offset=4 >> off))
    rstd = _hn._rstd(v, eps, _rs._hidden_hex(N))
    wv = _hn._vals(ww)
    ya = [_hn._mul(_hn._mul(rstd, ra[e]), _hn._add(wv[e], Float32(1.0))) for e in range(_VEC)]
    _hn._stg_v4(
        nrm_b + (row64 * width + Int64(s_idx) * Int64(N) + col) * 2,
        one,
        *[_hn._bf16x2(ya[2 * i], ya[2 * i + 1]) for i in range(4)],
    )


@cute.jit
def _hc_inj_spp1_e(
    hcb: Int64,
    blkb: Int64,
    injb: Int64,
    shb: Int64,
    gateb: Int64,
    wb: Int64,
    hcob: Int64,
    nrmb: Int64,
    shc: Int32,
    sblk: Int32,
    sinj: Int32,
    ssh: Int32,
    sgate: Int32,
    eps: Float32,
    rows: Int32,
    st: cuda.CUstream,
    N: cutlass.Constexpr[int],
    HC: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    WITH_SHARED: cutlass.Constexpr[bool],
):
    _hc_inj_spp1_k(
        hcb,
        blkb,
        injb,
        shb,
        gateb,
        wb,
        hcob,
        nrmb,
        shc,
        sblk,
        sinj,
        ssh,
        sgate,
        eps,
        N,
        HC,
        PDL,
        WITH_SHARED,
    ).launch(grid=(HC, rows, 1), block=(N // _VEC, 1, 1), stream=st, use_pdl=PDL)


@cute.kernel
def _hc_inj_spp1_pf_k(
    hc_b: Int64,
    blk_b: Int64,
    inj_b: Int64,
    sh_b: Int64,
    gate_b: Int64,
    w_b: Int64,
    hco_b: Int64,
    nrm_b: Int64,
    p0: Int64,
    n0: Int32,
    p1: Int64,
    n1: Int32,
    p2: Int64,
    n2: Int32,
    p3: Int64,
    n3: Int32,
    s_hc: Int32,
    s_blk: Int32,
    s_inj: Int32,
    s_sh: Int32,
    s_gate: Int32,
    eps: Float32,
    N: cutlass.Constexpr[int],
    HC: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    WITH_SHARED: cutlass.Constexpr[bool],
    PF_MODE: cutlass.Constexpr[int],
    CHUNK: cutlass.Constexpr[int],
):
    """Mechanism A2: `_hc_inj_spp1_k` with pre-PDL-wait cross-layer L2 prefetch over up to 4 static weight spans.
    PF_MODE: 1=bulk_1l (tidx==0), 2=bulk_evl (tidx==0 + evict_last), 3=pf_line, 4=pf_evl, 5=bulk_4w."""
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    s_idx, row, _ = cute.arch.block_idx()
    _, rows_g, _ = cute.arch.grid_dim()
    one = Int32(1)
    row64 = Int64(row)
    col = Int64(tidx * _VEC)
    width = Int64(HC * N)
    n_b: cutlass.Constexpr = N // _VEC - _SPLIT_T
    pb = cutlass.Array(Float32, 2 * n_b, space=cutlass.AddressSpace.smem, alignment=16)
    red = cutlass.Array(Float32, _RED_W, space=cutlass.AddressSpace.smem, alignment=16)

    xw = _hn._ldg_v4(hc_b + (row64 * Int64(s_hc) + Int64(s_idx) * Int64(N) + col) * 2, one)
    ww = _hn._ldg_v4(w_b + (Int64(s_idx) * Int64(N) + col) * 2, one)
    g = _ld_bf16_f32(inj_b + (row64 * Int64(s_inj) + Int64(s_idx)) * 2)

    cta_id = row * Int32(HC) + s_idx
    n_ctas = rows_g * Int32(HC)
    pol = _policy_evl() if cutlass.const_expr(PF_MODE == 2) else Int64(0)
    for ptr, nb in ((p0, n0), (p1, n1), (p2, n2), (p3, n3)):
        if nb > Int32(0):
            if cutlass.const_expr(PF_MODE == 1 or PF_MODE == 2):
                if tidx == Int32(0):
                    nchunks = (nb + Int32(CHUNK - 1)) // Int32(CHUNK)
                    idx = cta_id
                    while idx < nchunks:
                        off = Int64(idx) * Int64(CHUNK)
                        rem = nb - Int32(off)
                        sz = Int32(CHUNK)
                        if rem < Int32(CHUNK):
                            sz = rem
                        if sz >= Int32(16):
                            if cutlass.const_expr(PF_MODE == 1):
                                _bulk_pf(ptr + off, sz)
                            else:
                                _bulk_pf_evl(ptr + off, sz, pol)
                        idx = idx + n_ctas
            elif cutlass.const_expr(PF_MODE == 5):
                if tidx < Int32(128):
                    if (tidx & Int32(31)) == Int32(0):
                        w_id = tidx >> Int32(5)
                        nchunks = (nb + Int32(CHUNK - 1)) // Int32(CHUNK)
                        idx = cta_id * Int32(4) + w_id
                        stride = n_ctas * Int32(4)
                        while idx < nchunks:
                            off = Int64(idx) * Int64(CHUNK)
                            rem = nb - Int32(off)
                            sz = Int32(CHUNK)
                            if rem < Int32(CHUNK):
                                sz = rem
                            if sz >= Int32(16):
                                _bulk_pf(ptr + off, sz)
                            idx = idx + stride
            else:
                nlines = (nb + Int32(127)) // Int32(128)
                tid = cta_id * Int32(N // _VEC) + tidx
                stride = n_ctas * Int32(N // _VEC)
                idx = tid
                while idx < nlines:
                    off = Int64(idx) * Int64(128)
                    if cutlass.const_expr(PF_MODE == 3):
                        _pf_line(ptr + off)
                    else:
                        _pf_line_evl(ptr + off)
                    idx = idx + stride

    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()

    bv = _hn._vals(_hn._ldg_v4(blk_b + (row64 * Int64(s_blk) + col) * 2, one))
    if cutlass.const_expr(WITH_SHARED):
        sg = _hn._sigmoid(_ld_bf16_f32_coh(gate_b + row64 * Int64(s_gate) * 2))
        shv = _hn._vals(_hn._ldg_v4(sh_b + (row64 * Int64(s_sh) + col) * 2, one))
        bv = [_hn._round_bf16(_hn._fma(sg, shv[e], bv[e])) for e in range(_VEC)]
    xv = _hn._vals(xw)
    ra = [_hn._round_bf16(_hn._fma(g, bv[e], xv[e])) for e in range(_VEC)]
    _hn._stg_v4(
        hco_b + (row64 * width + Int64(s_idx) * Int64(N) + col) * 2,
        one,
        *[_hn._bf16x2(ra[2 * i], ra[2 * i + 1]) for i in range(4)],
    )
    p0s = _hn._add(
        _hn._fma(ra[0], ra[0], _hn._mul(ra[2], ra[2])),
        _hn._fma(ra[4], ra[4], _hn._mul(ra[6], ra[6])),
    )
    p1s = _hn._add(
        _hn._fma(ra[1], ra[1], _hn._mul(ra[3], ra[3])),
        _hn._fma(ra[5], ra[5], _hn._mul(ra[7], ra[7])),
    )
    if tidx >= _SPLIT_T:
        bi = tidx - _SPLIT_T
        pb[bi] = p0s
        pb[n_b + bi] = p1s
    cute.arch.sync_threads()
    if tidx < _SPLIT_T:
        warp = tidx // 32
        q0 = Float32(0.0)
        q1 = Float32(0.0)
        if tidx < n_b:
            q0 = pb[tidx]
            q1 = pb[n_b + tidx]
        v = _hn._add(_hn._add(p0s, q0), _hn._add(p1s, q1))
        for off in cutlass.range_constexpr(5):
            v = _hn._add(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> off))
        if tidx % 32 == 0:
            red[warp] = v
    cute.arch.sync_threads()
    v = red[tidx % (_SPLIT_T // 32)]
    for off in cutlass.range_constexpr(3):
        v = _hn._add(v, cute.arch.shuffle_sync_bfly(v, offset=4 >> off))
    rstd = _hn._rstd(v, eps, _rs._hidden_hex(N))
    wv = _hn._vals(ww)
    ya = [_hn._mul(_hn._mul(rstd, ra[e]), _hn._add(wv[e], Float32(1.0))) for e in range(_VEC)]
    _hn._stg_v4(
        nrm_b + (row64 * width + Int64(s_idx) * Int64(N) + col) * 2,
        one,
        *[_hn._bf16x2(ya[2 * i], ya[2 * i + 1]) for i in range(4)],
    )


@cute.jit
def _hc_inj_spp1_pf_e(
    hcb: Int64,
    blkb: Int64,
    injb: Int64,
    shb: Int64,
    gateb: Int64,
    wb: Int64,
    hcob: Int64,
    nrmb: Int64,
    p0: Int64,
    n0: Int32,
    p1: Int64,
    n1: Int32,
    p2: Int64,
    n2: Int32,
    p3: Int64,
    n3: Int32,
    shc: Int32,
    sblk: Int32,
    sinj: Int32,
    ssh: Int32,
    sgate: Int32,
    eps: Float32,
    rows: Int32,
    st: cuda.CUstream,
    N: cutlass.Constexpr[int],
    HC: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    WITH_SHARED: cutlass.Constexpr[bool],
    PF_MODE: cutlass.Constexpr[int],
    CHUNK: cutlass.Constexpr[int],
):
    _hc_inj_spp1_pf_k(
        hcb,
        blkb,
        injb,
        shb,
        gateb,
        wb,
        hcob,
        nrmb,
        p0,
        n0,
        p1,
        n1,
        p2,
        n2,
        p3,
        n3,
        shc,
        sblk,
        sinj,
        ssh,
        sgate,
        eps,
        N,
        HC,
        PDL,
        WITH_SHARED,
        PF_MODE,
        CHUNK,
    ).launch(grid=(HC, rows, 1), block=(N // _VEC, 1, 1), stream=st, use_pdl=PDL)


@cute.kernel
def _side_l2_pf_k(
    p0: Int64,
    n0: Int32,
    p1: Int64,
    n1: Int32,
    p2: Int64,
    n2: Int32,
    p3: Int64,
    n3: Int32,
    CHUNK: cutlass.Constexpr[int],
    MODE: cutlass.Constexpr[int],
):
    """Mechanism B: Lightweight 1-warp (32-thread) side-stream L2 prefetch (no PDL, no carveout)."""
    tidx, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    pol = _policy_evl() if cutlass.const_expr(MODE == 2) else Int64(0)
    for ptr, nb in ((p0, n0), (p1, n1), (p2, n2), (p3, n3)):
        if nb > Int32(0):
            if cutlass.const_expr(MODE == 1 or MODE == 2):
                if tidx == Int32(0):
                    nchunks = (nb + Int32(CHUNK - 1)) // Int32(CHUNK)
                    idx = cta
                    while idx < nchunks:
                        off = Int64(idx) * Int64(CHUNK)
                        rem = nb - Int32(off)
                        sz = Int32(CHUNK)
                        if rem < Int32(CHUNK):
                            sz = rem
                        if sz >= Int32(16):
                            if cutlass.const_expr(MODE == 1):
                                _bulk_pf(ptr + off, sz)
                            else:
                                _bulk_pf_evl(ptr + off, sz, pol)
                        idx = idx + gdim
            else:
                nlines = (nb + Int32(127)) // Int32(128)
                tid = cta * Int32(32) + tidx
                stride = gdim * Int32(32)
                idx = tid
                while idx < nlines:
                    off = Int64(idx) * Int64(128)
                    if cutlass.const_expr(MODE == 3):
                        _pf_line(ptr + off)
                    else:
                        _pf_line_evl(ptr + off)
                    idx = idx + stride


@cute.jit
def _side_l2_pf_e(
    p0: Int64,
    n0: Int32,
    p1: Int64,
    n1: Int32,
    p2: Int64,
    n2: Int32,
    p3: Int64,
    n3: Int32,
    ctas: Int32,
    st: cuda.CUstream,
    CHUNK: cutlass.Constexpr[int],
    MODE: cutlass.Constexpr[int],
):
    _side_l2_pf_k(p0, n0, p1, n1, p2, n2, p3, n3, CHUNK, MODE).launch(
        grid=(ctas, 1, 1), block=(32, 1, 1), stream=st, use_pdl=False
    )


_CACHE: dict = {}
_PF_CACHE: dict = {}
_SIDE_PF_CACHE: dict = {}


def _get_fn(dev_idx: int, n: int, hc_count: int, pdl: bool, with_shared: bool, device):
    key = (dev_idx, n, hc_count, pdl, with_shared)
    fn = _CACHE.get(key)
    if fn is None:
        cutlass.cuda.initialize_cuda_context(dev_idx)
        st0 = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        fn = cute.compile(
            _hc_inj_spp1_e,
            *([Int64(1 << 20)] * 8),
            Int32(hc_count * n),
            Int32(n),
            Int32(hc_count),
            Int32(n),
            Int32(1),
            Float32(1e-6),
            Int32(32),
            st0,
            n,
            hc_count,
            pdl,
            with_shared,
            options="--enable-tvm-ffi",
        )
        _CACHE[key] = fn
    return fn


def _get_pf_fn(
    dev_idx: int,
    n: int,
    hc_count: int,
    pdl: bool,
    with_shared: bool,
    pf_mode: int,
    chunk: int,
    device,
):
    key = (dev_idx, n, hc_count, pdl, with_shared, pf_mode, chunk)
    fn = _PF_CACHE.get(key)
    if fn is None:
        cutlass.cuda.initialize_cuda_context(dev_idx)
        st0 = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        fn = cute.compile(
            _hc_inj_spp1_pf_e,
            *([Int64(1 << 20)] * 8),
            Int64(1 << 20),
            Int32(0),
            Int64(1 << 20),
            Int32(0),
            Int64(1 << 20),
            Int32(0),
            Int64(1 << 20),
            Int32(0),
            Int32(hc_count * n),
            Int32(n),
            Int32(hc_count),
            Int32(n),
            Int32(1),
            Float32(1e-6),
            Int32(32),
            st0,
            n,
            hc_count,
            pdl,
            with_shared,
            pf_mode,
            chunk,
            options="--enable-tvm-ffi",
        )
        _PF_CACHE[key] = fn
    return fn


def precompile_hc_inj_pf(device, n: int, hc_count: int, pf_mode: int, chunk: int = 16384):
    dev_idx = device.index
    pdl = bool(get_env_enable_pdl())
    _get_pf_fn(dev_idx, n, hc_count, pdl, False, pf_mode, chunk, device)
    _get_pf_fn(dev_idx, n, hc_count, pdl, True, pf_mode, chunk, device)


def precompile_side_pf(device, pf_mode: int, chunk: int = 16384):
    dev_idx = device.index
    key = (dev_idx, pf_mode, chunk)
    if key not in _SIDE_PF_CACHE:
        cutlass.cuda.initialize_cuda_context(dev_idx)
        st0 = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        _SIDE_PF_CACHE[key] = cute.compile(
            _side_l2_pf_e,
            Int64(1 << 20),
            Int32(0),
            Int64(1 << 20),
            Int32(0),
            Int64(1 << 20),
            Int32(0),
            Int64(1 << 20),
            Int32(0),
            Int32(64),
            st0,
            chunk,
            pf_mode,
            options="--enable-tvm-ffi",
        )
    return _SIDE_PF_CACHE[key]


def side_l2_prefetch(
    spans: tuple,
    stream: torch.cuda.Stream,
    device,
    pf_mode: int = 1,
    ctas: int = 64,
    chunk: int = 16384,
):
    """Launch lightweight side-stream L2 prefetch over up to 4 `(ptr, nbytes)` spans."""
    if not spans:
        return
    fn = precompile_side_pf(device, pf_mode, chunk)
    s4 = list(spans[:4]) + [(0, 0)] * (4 - min(len(spans), 4))
    fn(
        s4[0][0],
        s4[0][1],
        s4[1][0],
        s4[1][1],
        s4[2][0],
        s4[2][1],
        s4[3][0],
        s4[3][1],
        int(ctas),
        cuda.CUstream(stream.cuda_stream),
    )


def hc_inject_norm_spp1(
    hc: torch.Tensor,
    blk: torch.Tensor,
    inj: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    hc_count: int,
    shared: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    pf_cfg: tuple | None = None,
):
    rows = int(hc.shape[0])
    n = int(hc.shape[1]) // int(hc_count)
    with_shared = shared is not None and gate is not None
    dev_idx = hc.device.index
    pdl = bool(get_env_enable_pdl())
    # Precompile both variants during eager warmup so graph capture never JIT-compiles.
    if not torch.cuda.is_current_stream_capturing():
        _get_fn(dev_idx, n, int(hc_count), pdl, False, hc.device)
        _get_fn(dev_idx, n, int(hc_count), pdl, True, hc.device)
    hc_out = torch.empty_like(hc)
    normed = torch.empty_like(hc)
    st = cuda.CUstream(torch.cuda.current_stream(hc.device).cuda_stream)
    sh_p = shared.data_ptr() if with_shared else blk.data_ptr()
    gt_p = gate.data_ptr() if with_shared else inj.data_ptr()
    s_sh = int(shared.stride(0)) if with_shared else int(blk.stride(0))
    s_gt = int(gate.stride(0)) if with_shared else int(inj.stride(0))
    if pf_cfg is not None:
        pf_mode, spans, chunk = pf_cfg
        if spans:
            fn = _get_pf_fn(
                dev_idx, n, int(hc_count), pdl, with_shared, int(pf_mode), int(chunk), hc.device
            )
            s4 = list(spans[:4]) + [(0, 0)] * (4 - min(len(spans), 4))
            fn(
                hc.data_ptr(),
                blk.data_ptr(),
                inj.data_ptr(),
                sh_p,
                gt_p,
                w.data_ptr(),
                hc_out.data_ptr(),
                normed.data_ptr(),
                s4[0][0],
                s4[0][1],
                s4[1][0],
                s4[1][1],
                s4[2][0],
                s4[2][1],
                s4[3][0],
                s4[3][1],
                int(hc.stride(0)),
                int(blk.stride(0)),
                int(inj.stride(0)),
                s_sh,
                s_gt,
                float(eps),
                rows,
                st,
            )
            return hc_out, normed
    fn = _get_fn(dev_idx, n, int(hc_count), pdl, with_shared, hc.device)
    fn(
        hc.data_ptr(),
        blk.data_ptr(),
        inj.data_ptr(),
        sh_p,
        gt_p,
        w.data_ptr(),
        hc_out.data_ptr(),
        normed.data_ptr(),
        int(hc.stride(0)),
        int(blk.stride(0)),
        int(inj.stride(0)),
        s_sh,
        s_gt,
        float(eps),
        rows,
        st,
    )
    return hc_out, normed
