# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 decode router with sigmoid scoring and bias-adjusted top-8 selection.

The two-stage path partitions projection columns across CTAs. Eleven warps
select eight candidates each and the first warp merges the 88 candidates.
Equal scores favor smaller expert IDs. In the single-stage path the last
CTA to publish its projection also selects the experts for that token.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

from .step5_elementwise_cute import _dev_anchor


def _asm(res, operands, text, constraints, loc, ip, side: bool = False):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _struct(n: int, ty):
    return llvm.StructType.get_literal([ty] * n)


def _unpack(res, n: int, cls, ty, loc, ip):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ldg_cs_v4(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, Uint32, T.i32(), loc, ip)


@dsl_user_op
def _ldg_nc_v4(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, Uint32, T.i32(), loc, ip)


@dsl_user_op
def _ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_v(addr, loc, ip)], "ld.global.f32 $0, [$1];", "=f,l", loc, ip, side=True)
    )


@dsl_user_op
def _ldg_nc_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_v(addr, loc, ip)], "ld.global.nc.f32 $0, [$1];", "=f,l", loc, ip, side=True)
    )


@dsl_user_op
def _ldg_gpu_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(addr, loc, ip)],
            "ld.relaxed.gpu.global.f32 $0, [$1];",
            "=f,l",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _stg_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_v2_f32(addr: Int64, a: Float32, b: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip)],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_v4_f32(
    addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip), _v(c, loc, ip), _v(d, loc, ip)],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_gpu_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.relaxed.gpu.global.f32 [$0], $1;",
        "l,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_gpu_v2_f32(addr: Int64, a: Float32, b: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip)],
        "st.relaxed.gpu.global.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_gpu_v4_f32(
    addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip), _v(c, loc, ip), _v(d, loc, ip)],
        "st.relaxed.gpu.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_bf16_from_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }",
        "l,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _dot8_bf16_u32x4(
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    acc: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """8-element BF16 dot-product into FP32 accumulator (2-way ILP tree)."""
    return Float32(
        _asm(
            T.f32(),
            [_v(v, loc, ip) for v in (x0, x1, x2, x3, w0, w1, w2, w3, acc)],
            "{\n"
            "  .reg .b32 t0, t1, t2, t3;\n"
            "  .reg .f32 f0, f1, g0, g1, s0, s1;\n"
            "  mov.f32 s0, $9;\n"
            "  shl.b32 t0, $1, 16; and.b32 t1, $1, 0xffff0000; mov.b32 f0, t0; mov.b32 f1, t1;\n"
            "  shl.b32 t2, $5, 16; and.b32 t3, $5, 0xffff0000; mov.b32 g0, t2; mov.b32 g1, t3;\n"
            "  fma.rn.f32 s0, f0, g0, s0; mul.rn.f32 s1, f1, g1;\n"
            "  shl.b32 t0, $2, 16; and.b32 t1, $2, 0xffff0000; mov.b32 f0, t0; mov.b32 f1, t1;\n"
            "  shl.b32 t2, $6, 16; and.b32 t3, $6, 0xffff0000; mov.b32 g0, t2; mov.b32 g1, t3;\n"
            "  fma.rn.f32 s0, f0, g0, s0; fma.rn.f32 s1, f1, g1, s1;\n"
            "  shl.b32 t0, $3, 16; and.b32 t1, $3, 0xffff0000; mov.b32 f0, t0; mov.b32 f1, t1;\n"
            "  shl.b32 t2, $7, 16; and.b32 t3, $7, 0xffff0000; mov.b32 g0, t2; mov.b32 g1, t3;\n"
            "  fma.rn.f32 s0, f0, g0, s0; fma.rn.f32 s1, f1, g1, s1;\n"
            "  shl.b32 t0, $4, 16; and.b32 t1, $4, 0xffff0000; mov.b32 f0, t0; mov.b32 f1, t1;\n"
            "  shl.b32 t2, $8, 16; and.b32 t3, $8, 0xffff0000; mov.b32 g0, t2; mov.b32 g1, t3;\n"
            "  fma.rn.f32 s0, f0, g0, s0; fma.rn.f32 s1, f1, g1, s1;\n"
            "  add.rn.f32 $0, s0, s1;\n"
            "}",
            "=f,r,r,r,r,r,r,r,r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _mma_bf16_m16n8k16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    out = _asm(
        _struct(4, T.f32()),
        [_v(Uint32(x), loc, ip) for x in (a0, a1, a2, a3, b0, b1)]
        + [_v(Float32(x), loc, ip) for x in (c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc,
        ip,
    )
    return _unpack(out, 4, Float32, T.f32(), loc, ip)


@dsl_user_op
def _tanh_approx_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(x, loc, ip)], "tanh.approx.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _f32_to_ord_u32(x: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [_v(x, loc, ip)],
            "{ .reg .b32 b, m; .reg .pred p; "
            "mov.b32 b, $1; and.b32 m, b, 0x80000000; setp.ne.u32 p, m, 0; "
            "selp.b32 m, 0xFFFFFFFF, 0x80000000, p; xor.b32 $0, b, m; }",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _redux_max_u32(x: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [_v(x, loc, ip)],
            "redux.sync.max.u32 $0, $1, 0xffffffff;",
            "=r,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _am_first_match_i32(
    val: Uint32, target: Uint32, lane_bit: Uint32, *, loc=None, ip=None
) -> Int32:
    """Return 1 ONLY for the lowest lane where `val == target`, else 0.

    Uses `vote.ballot + (m & -m) == lane_bit` (pure 2-cycle ALU — ZERO BREV, ZERO FLO!).
    """
    return Int32(
        _asm(
            T.i32(),
            [_v(val, loc, ip), _v(target, loc, ip), _v(lane_bit, loc, ip)],
            "{ .reg .pred p, pw; .reg .b32 m, nm, lb; "
            "setp.eq.u32 p, $1, $2; "
            "vote.sync.ballot.b32 m, p, 0xffffffff; "
            "neg.s32 nm, m; "
            "and.b32 lb, m, nm; "
            "setp.eq.u32 pw, lb, $3; "
            "selp.s32 $0, 1, 0, pw; }",
            "=r,r,r,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _mask1_if_win(is_win: Int32, o0: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [_v(is_win, loc, ip), _v(o0, loc, ip)],
            "{ .reg .pred p; setp.ne.s32 p, $1, 0; selp.b32 $0, 0, $2, p; }",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _mask3_if_win(
    is_win: Int32,
    best_s: Int32,
    o0: Uint32,
    o1: Uint32,
    o2: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Branchless zeroing of winning slot in winning lane only (no lane compare needed!)."""
    res = _asm(
        _struct(3, T.i32()),
        [_v(x, loc, ip) for x in (is_win, best_s, o0, o1, o2)],
        "{\n"
        "  .reg .pred pw, p0, p1, p2;\n"
        "  setp.ne.s32 pw, $3, 0;\n"
        "  setp.eq.and.s32 p0, $4, 0, pw;\n"
        "  setp.eq.and.s32 p1, $4, 1, pw;\n"
        "  setp.eq.and.s32 p2, $4, 2, pw;\n"
        "  selp.b32 $0, 0, $5, p0;\n"
        "  selp.b32 $1, 0, $6, p1;\n"
        "  selp.b32 $2, 0, $7, p2;\n"
        "}",
        "=r,=r,=r,r,r,r,r,r",
        loc,
        ip,
    )
    return _unpack(res, 3, Uint32, T.i32(), loc, ip)


@dsl_user_op
def _pick3_u32(
    o0: Uint32,
    o1: Uint32,
    o2: Uint32,
    r0: Float32,
    r1: Float32,
    r2: Float32,
    i0: Int32,
    i1: Int32,
    i2: Int32,
    *,
    loc=None,
    ip=None,
):
    """Return (best_o, best_r, best_i, best_s) for three slots, preferring the lowest slot on ties."""
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.f32(), T.i32(), T.i32()]),
        [_v(x, loc, ip) for x in (o0, o1, o2, r0, r1, r2, i0, i1, i2)],
        "{\n"
        "  .reg .pred p1, p2;\n"
        "  .reg .b32 bo, bi, bs;\n"
        "  .reg .f32 br;\n"
        "  setp.gt.u32 p1, $5, $4;\n"
        "  selp.b32 bo, $5, $4, p1;\n"
        "  selp.f32 br, $8, $7, p1;\n"
        "  selp.b32 bi, $11, $10, p1;\n"
        "  selp.b32 bs, 1, 0, p1;\n"
        "  setp.gt.u32 p2, $6, bo;\n"
        "  selp.b32 $0, $6, bo, p2;\n"
        "  selp.f32 $1, $9, br, p2;\n"
        "  selp.b32 $2, $12, bi, p2;\n"
        "  selp.b32 $3, 2, bs, p2;\n"
        "}",
        "=r,=f,=r,=r,r,r,r,f,f,f,r,r,r",
        loc,
        ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _mask3_u32(
    lane: Int32,
    win_lane: Int32,
    best_s: Int32,
    o0: Uint32,
    o1: Uint32,
    o2: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Branchless zeroing of winning slot in winning lane only."""
    res = _asm(
        _struct(3, T.i32()),
        [_v(x, loc, ip) for x in (lane, win_lane, best_s, o0, o1, o2)],
        "{\n"
        "  .reg .pred pw, p0, p1, p2;\n"
        "  setp.eq.s32 pw, $3, $4;\n"
        "  setp.eq.and.s32 p0, $5, 0, pw;\n"
        "  setp.eq.and.s32 p1, $5, 1, pw;\n"
        "  setp.eq.and.s32 p2, $5, 2, pw;\n"
        "  selp.b32 $0, 0, $6, p0;\n"
        "  selp.b32 $1, 0, $7, p1;\n"
        "  selp.b32 $2, 0, $8, p2;\n"
        "}",
        "=r,=r,=r,r,r,r,r,r,r",
        loc,
        ip,
    )
    return _unpack(res, 3, Uint32, T.i32(), loc, ip)


@dsl_user_op
def _atom_acq_rel_gpu_add_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(addr, loc, ip), _v(val, loc, ip)],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _st_relaxed_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.relaxed.gpu.global.s32 [$0], $1;",
        "l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _fp64_route_weight(
    s: Float32, red_norm: Float32, scale: Float32, *, loc=None, ip=None
) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(s, loc, ip), _v(red_norm, loc, ip), _v(scale, loc, ip)],
            "{ .reg .f64 ds, dS, dc, num, den, q; "
            "cvt.f64.f32 ds, $1; cvt.f64.f32 dS, $2; cvt.f64.f32 dc, $3; "
            "mul.rn.f64 num, ds, dc; add.rn.f64 den, dS, 0d3BC79CA10C924223; "
            "div.rn.f64 q, num, den; cvt.rn.f32.f64 $0, q; }",
            "=f,f,f,f",
            loc,
            ip,
        )
    )


@cute.jit
def _warp_sum_f32(x: Float32) -> Float32:
    x = x + cute.arch.shuffle_sync_bfly(x, 16)
    x = x + cute.arch.shuffle_sync_bfly(x, 8)
    x = x + cute.arch.shuffle_sync_bfly(x, 4)
    x = x + cute.arch.shuffle_sync_bfly(x, 2)
    x = x + cute.arch.shuffle_sync_bfly(x, 1)
    return x


@cute.jit
def _warp_emit_top8(
    my_final_id: Int32,
    my_final_raw: Float32,
    lane: Int32,
    tok: Int32,
    routed_scale: Float32,
    out_ids_ptr: Int64,
    out_wts_ptr: Int64,
    top_k: cutlass.Constexpr,
    out_bf16: cutlass.Constexpr,
):
    # Only lanes 0..7 hold non-zero raw weights -> 3 butterfly shuffles (4, 2, 1) suffice!
    red_norm = my_final_raw
    red_norm = red_norm + cute.arch.shuffle_sync_bfly(red_norm, 4)
    red_norm = red_norm + cute.arch.shuffle_sync_bfly(red_norm, 2)
    red_norm = red_norm + cute.arch.shuffle_sync_bfly(red_norm, 1)
    if lane < Int32(top_k):
        w_f32 = _fp64_route_weight(my_final_raw, red_norm, routed_scale)
        out_idx = Int64(tok) * Int64(top_k) + Int64(lane)
        _stg_i32(out_ids_ptr + out_idx * Int64(4), my_final_id)
        if const_expr(out_bf16):
            _stg_bf16_from_f32(out_wts_ptr + out_idx * Int64(2), w_f32)
        else:
            _stg_f32(out_wts_ptr + out_idx * Int64(4), w_f32)


@cute.jit
def _warp_topk1_from_32(
    o0: Uint32,
    r0: Float32,
    i0: Int32,
    s_win_id,
    s_win_raw,
    lane: Int32,
    tok: Int32,
    routed_scale: Float32,
    out_ids_ptr: Int64,
    out_wts_ptr: Int64,
    top_k: cutlass.Constexpr,
    out_bf16: cutlass.Constexpr,
):
    """1-slot-per-lane ZERO-LOOP ZERO-BREV ZERO-FLO ZERO-SHFL Top-8 across 32 candidates!"""
    lane_bit = Uint32(1) << Uint32(lane)
    for kk in cutlass.range_constexpr(top_k):
        max_o = _redux_max_u32(o0)
        is_win = _am_first_match_i32(o0, max_o, lane_bit)
        if is_win != Int32(0):
            s_win_id[kk] = i0
            s_win_raw[kk] = r0
        o0 = _mask1_if_win(is_win, o0)
    cute.arch.sync_warp()
    my_final_id = Int32(0)
    my_final_raw = Float32(0.0)
    if lane < Int32(top_k):
        my_final_id = s_win_id[lane]
        my_final_raw = s_win_raw[lane]
    _warp_emit_top8(
        my_final_id,
        my_final_raw,
        lane,
        tok,
        routed_scale,
        out_ids_ptr,
        out_wts_ptr,
        top_k,
        out_bf16,
    )


@cute.jit
def _warp_topk3_branchless(
    o0: Uint32,
    o1: Uint32,
    o2: Uint32,
    r0: Float32,
    r1: Float32,
    r2: Float32,
    i0: Int32,
    i1: Int32,
    i2: Int32,
    s_win_id,
    s_win_raw,
    lane: Int32,
    tok: Int32,
    routed_scale: Float32,
    out_ids_ptr: Int64,
    out_wts_ptr: Int64,
    top_k: cutlass.Constexpr,
    out_bf16: cutlass.Constexpr,
):
    """3-slot-per-lane ZERO-BREV ZERO-FLO ZERO-SHFL branchless Top-8 across <=96 candidates!"""
    lane_bit = Uint32(1) << Uint32(lane)
    for kk in cutlass.range_constexpr(top_k):
        bo, br, bi, bs = _pick3_u32(o0, o1, o2, r0, r1, r2, i0, i1, i2)
        max_o = _redux_max_u32(bo)
        is_win = _am_first_match_i32(bo, max_o, lane_bit)
        if is_win != Int32(0):
            s_win_id[kk] = bi
            s_win_raw[kk] = br
        o0, o1, o2 = _mask3_if_win(is_win, bs, o0, o1, o2)
    cute.arch.sync_warp()
    my_final_id = Int32(0)
    my_final_raw = Float32(0.0)
    if lane < Int32(top_k):
        my_final_id = s_win_id[lane]
        my_final_raw = s_win_raw[lane]
    _warp_emit_top8(
        my_final_id,
        my_final_raw,
        lane,
        tok,
        routed_scale,
        out_ids_ptr,
        out_wts_ptr,
        top_k,
        out_bf16,
    )


# ======================================================================================
# ARCHITECTURE R1 (2-Kernel PDL-Overlapped, ZERO clusters, ZERO atomics, 11-warp Top-K!)
# ======================================================================================


class Step5RouterGemvPdlCute:
    """Zero-cluster, zero-atomic, all-loads-upfront BF16 Router GEMV for small M (1..8) -> L2 logits."""

    def __init__(
        self,
        *,
        num_experts: int = 352,
        k_extent: int = 4096,
        max_m: int = 4,
        epg: int = 1,
        k_warps: int = 16,
    ):
        assert k_extent % (256 * k_warps) == 0
        assert 1 <= max_m <= 8 and epg in (1, 2, 3, 4)
        self.num_experts = num_experts
        self.k_extent = k_extent
        self.max_m = max_m
        self.epg = epg
        self.k_warps = k_warps
        self.n_iters = k_extent // (256 * k_warps)
        self.num_e_groups = (num_experts + epg - 1) // epg

    @cute.jit
    def __call__(
        self,
        _anchor: cute.Tensor,
        x_ptr: Int64,
        w_ptr: Int64,
        logits_ptr: Int64,
        num_rows: Int32,
        stream: cuda_drv.CUstream,
    ):
        smem_bytes = self.k_warps * self.max_m * self.epg * 4 + 64
        self.kernel(x_ptr, w_ptr, logits_ptr, num_rows).launch(
            grid=[self.num_e_groups, 1, 1],
            block=[32 * self.k_warps, 1, 1],
            smem=smem_bytes,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, x_ptr: Int64, w_ptr: Int64, logits_ptr: Int64, num_rows: Int32):
        griddepcontrol_wait()
        # SM103 PDL: unlock dependent Top-K grid launch IMMEDIATELY so Top-K CTAs sit resident
        # with `bias[0..351]` preloaded in registers and wake the instant GEMV retires!
        griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx >> 5
        lane = tidx & 31

        max_m: cutlass.Constexpr = self.max_m
        epg: cutlass.Constexpr = self.epg
        k_warps: cutlass.Constexpr = self.k_warps
        n_iters: cutlass.Constexpr = self.n_iters
        k_extent: cutlass.Constexpr = self.k_extent
        num_experts: cutlass.Constexpr = self.num_experts

        smem = SmemAllocator()
        s_red = smem.allocate_tensor(
            Float32,
            cute.make_layout((k_warps, max_m, epg), stride=(max_m * epg, epg, 1)),
            byte_alignment=16,
        )

        e0 = bidx * Int32(epg)
        k_warp_b = Int64(warp) * Int64(n_iters * 512) + Int64(lane) * Int64(16)
        last_row = num_rows - Int32(1)
        last_e = Int32(num_experts - 1)

        # Issue ALL weight loads upfront!
        w_buf = cute.make_rmem_tensor(
            cute.make_layout((n_iters, epg, 4), stride=(epg * 4, 4, 1)), Uint32
        )
        for it in cutlass.range_constexpr(n_iters):
            off_it = k_warp_b + Int64(it * 512)
            for e in cutlass.range_constexpr(epg):
                ee = cutlass.min(e0 + Int32(e), last_e)
                w_addr = w_ptr + Int64(ee) * Int64(k_extent * 2) + off_it
                u0, u1, u2, u3 = _ldg_cs_v4(w_addr)
                w_buf[it, e, 0] = u0
                w_buf[it, e, 1] = u1
                w_buf[it, e, 2] = u2
                w_buf[it, e, 3] = u3

        acc = cute.make_rmem_tensor(cute.make_layout((max_m, epg), stride=(epg, 1)), Float32)
        acc.fill(Float32(0.0))

        for it in cutlass.range_constexpr(n_iters):
            off_it = k_warp_b + Int64(it * 512)
            for m in cutlass.range_constexpr(max_m):
                r_idx = cutlass.min(Int32(m), last_row)
                x0, x1, x2, x3 = _ldg_nc_v4(x_ptr + Int64(r_idx) * Int64(k_extent * 2) + off_it)
                for e in cutlass.range_constexpr(epg):
                    acc[m, e] = _dot8_bf16_u32x4(
                        x0,
                        x1,
                        x2,
                        x3,
                        w_buf[it, e, 0],
                        w_buf[it, e, 1],
                        w_buf[it, e, 2],
                        w_buf[it, e, 3],
                        acc[m, e],
                    )

        for m in cutlass.range_constexpr(max_m):
            for e in cutlass.range_constexpr(epg):
                s = _warp_sum_f32(acc[m, e])
                if lane == Int32(0):
                    s_red[warp, m, e] = s

        cute.arch.sync_threads()

        # Parallel reduction across max_m * epg threads (1 thread per (m, e)!)
        if tidx < Int32(max_m * epg):
            tm = tidx // Int32(epg)
            te = tidx % Int32(epg)
            ee = e0 + te
            if tm < num_rows:
                if ee < Int32(num_experts):
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(k_warps):
                        tot = tot + s_red[w, tm, te]
                    _stg_f32(
                        logits_ptr + (Int64(tm) * Int64(num_experts) + Int64(ee)) * Int64(4), tot
                    )


Step5RouterGemvPdlCute.kernel.set_name_prefix(
    Step5RouterGemvPdlCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class Step5RouterMmaPdlCute:
    """Zero-cluster, zero-atomic, 2-stage software-pipelined MMA Router GEMM for M = 1..64 -> L2 logits."""

    def __init__(
        self,
        *,
        num_experts: int = 352,
        k_extent: int = 4096,
        epg: int = 16,
        k_warps: int = 16,
    ):
        assert epg in (16, 32) and num_experts % epg == 0
        assert k_extent % (64 * k_warps) == 0
        self.num_experts = num_experts
        self.k_extent = k_extent
        self.epg = epg
        self.n_pairs = epg // 16
        self.k_warps = k_warps
        self.chunks = k_extent // (64 * k_warps)
        self.num_e_groups = num_experts // epg
        self.bm = 8

    @cute.jit
    def __call__(
        self,
        _anchor: cute.Tensor,
        x_ptr: Int64,
        w_ptr: Int64,
        logits_ptr: Int64,
        num_rows: Int32,
        m_tiles: Int32,
        stream: cuda_drv.CUstream,
    ):
        smem_stride = self.epg + 1
        smem_bytes = self.k_warps * self.bm * smem_stride * 4 + 64
        self.kernel(x_ptr, w_ptr, logits_ptr, num_rows).launch(
            grid=[self.num_e_groups, m_tiles, 1],
            block=[32 * self.k_warps, 1, 1],
            smem=smem_bytes,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, x_ptr: Int64, w_ptr: Int64, logits_ptr: Int64, num_rows: Int32):
        griddepcontrol_wait()
        griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        warp = tidx >> 5
        lane = tidx & 31
        r = lane >> 2
        q = lane & 3

        bm: cutlass.Constexpr = self.bm
        epg: cutlass.Constexpr = self.epg
        n_pairs: cutlass.Constexpr = self.n_pairs
        k_warps: cutlass.Constexpr = self.k_warps
        chunks: cutlass.Constexpr = self.chunks
        k_extent: cutlass.Constexpr = self.k_extent
        num_experts: cutlass.Constexpr = self.num_experts
        smem_stride: cutlass.Constexpr = epg + 1

        smem = SmemAllocator()
        red = smem.allocate_tensor(
            Float32,
            cute.make_layout((k_warps, bm, epg), stride=(bm * smem_stride, smem_stride, 1)),
            byte_alignment=16,
        )

        e0 = bidx * Int32(epg)
        row_base = bidy * Int32(bm)
        valid_rows = cutlass.min(Int32(bm), num_rows - row_base)
        last_row = num_rows - Int32(1)
        k_warp0 = warp * Int32(chunks * 64) + Int32(16) * q

        act_row = cutlass.min(row_base + r, last_row)
        act_base = x_ptr + Int64(act_row) * Int64(k_extent * 2)
        wb0 = w_ptr + Int64(e0 + r) * Int64(k_extent * 2)
        wb1 = w_ptr + Int64(e0 + Int32(8) + r) * Int64(k_extent * 2)
        wb2 = w_ptr + Int64(e0 + Int32(16) + r) * Int64(k_extent * 2)
        wb3 = w_ptr + Int64(e0 + Int32(24) + r) * Int64(k_extent * 2)

        acc = cute.make_rmem_tensor(cute.make_layout((n_pairs, 4), stride=(4, 1)), Float32)
        acc.fill(Float32(0.0))

        off0 = Int64(k_warp0) * Int64(2)
        a0, a1, a2, a3 = _ldg_nc_v4(act_base + off0)
        a4, a5, a6, a7 = _ldg_nc_v4(act_base + off0 + Int64(16))
        w00, w01, w02, w03 = _ldg_cs_v4(wb0 + off0)
        w04, w05, w06, w07 = _ldg_cs_v4(wb0 + off0 + Int64(16))
        w10, w11, w12, w13 = _ldg_cs_v4(wb1 + off0)
        w14, w15, w16, w17 = _ldg_cs_v4(wb1 + off0 + Int64(16))
        w20 = w21 = w22 = w23 = w24 = w25 = w26 = w27 = Uint32(0)
        w30 = w31 = w32 = w33 = w34 = w35 = w36 = w37 = Uint32(0)
        if const_expr(n_pairs == 2):
            w20, w21, w22, w23 = _ldg_cs_v4(wb2 + off0)
            w24, w25, w26, w27 = _ldg_cs_v4(wb2 + off0 + Int64(16))
            w30, w31, w32, w33 = _ldg_cs_v4(wb3 + off0)
            w34, w35, w36, w37 = _ldg_cs_v4(wb3 + off0 + Int64(16))

        for c in cutlass.range_constexpr(chunks):
            na0 = na1 = na2 = na3 = na4 = na5 = na6 = na7 = Uint32(0)
            nw00 = nw01 = nw02 = nw03 = nw04 = nw05 = nw06 = nw07 = Uint32(0)
            nw10 = nw11 = nw12 = nw13 = nw14 = nw15 = nw16 = nw17 = Uint32(0)
            nw20 = nw21 = nw22 = nw23 = nw24 = nw25 = nw26 = nw27 = Uint32(0)
            nw30 = nw31 = nw32 = nw33 = nw34 = nw35 = nw36 = nw37 = Uint32(0)
            if const_expr(c + 1 < chunks):
                noff = Int64(k_warp0 + Int32((c + 1) * 64)) * Int64(2)
                na0, na1, na2, na3 = _ldg_nc_v4(act_base + noff)
                na4, na5, na6, na7 = _ldg_nc_v4(act_base + noff + Int64(16))
                nw00, nw01, nw02, nw03 = _ldg_cs_v4(wb0 + noff)
                nw04, nw05, nw06, nw07 = _ldg_cs_v4(wb0 + noff + Int64(16))
                nw10, nw11, nw12, nw13 = _ldg_cs_v4(wb1 + noff)
                nw14, nw15, nw16, nw17 = _ldg_cs_v4(wb1 + noff + Int64(16))
                if const_expr(n_pairs == 2):
                    nw20, nw21, nw22, nw23 = _ldg_cs_v4(wb2 + noff)
                    nw24, nw25, nw26, nw27 = _ldg_cs_v4(wb2 + noff + Int64(16))
                    nw30, nw31, nw32, nw33 = _ldg_cs_v4(wb3 + noff)
                    nw34, nw35, nw36, nw37 = _ldg_cs_v4(wb3 + noff + Int64(16))

            c0, c1, c2, c3 = acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3]
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(w00, w10, w01, w11, a0, a1, c0, c1, c2, c3)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(w02, w12, w03, w13, a2, a3, c0, c1, c2, c3)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(w04, w14, w05, w15, a4, a5, c0, c1, c2, c3)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(w06, w16, w07, w17, a6, a7, c0, c1, c2, c3)
            acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = c0, c1, c2, c3

            if const_expr(n_pairs == 2):
                d0, d1, d2, d3 = acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3]
                d0, d1, d2, d3 = _mma_bf16_m16n8k16(w20, w30, w21, w31, a0, a1, d0, d1, d2, d3)
                d0, d1, d2, d3 = _mma_bf16_m16n8k16(w22, w32, w23, w33, a2, a3, d0, d1, d2, d3)
                d0, d1, d2, d3 = _mma_bf16_m16n8k16(w24, w34, w25, w35, a4, a5, d0, d1, d2, d3)
                d0, d1, d2, d3 = _mma_bf16_m16n8k16(w26, w36, w27, w37, a6, a7, d0, d1, d2, d3)
                acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3] = d0, d1, d2, d3

            a0, a1, a2, a3, a4, a5, a6, a7 = na0, na1, na2, na3, na4, na5, na6, na7
            w00, w01, w02, w03, w04, w05, w06, w07 = nw00, nw01, nw02, nw03, nw04, nw05, nw06, nw07
            w10, w11, w12, w13, w14, w15, w16, w17 = nw10, nw11, nw12, nw13, nw14, nw15, nw16, nw17
            w20, w21, w22, w23, w24, w25, w26, w27 = nw20, nw21, nw22, nw23, nw24, nw25, nw26, nw27
            w30, w31, w32, w33, w34, w35, w36, w37 = nw30, nw31, nw32, nw33, nw34, nw35, nw36, nw37

        for pair in cutlass.range_constexpr(n_pairs):
            col = Int32(16 * pair) + r
            red[warp, Int32(2) * q, col] = acc[pair, 0]
            red[warp, Int32(2) * q + Int32(1), col] = acc[pair, 1]
            red[warp, Int32(2) * q, col + Int32(8)] = acc[pair, 2]
            red[warp, Int32(2) * q + Int32(1), col + Int32(8)] = acc[pair, 3]

        cute.arch.sync_threads()

        for idx in cutlass.range(tidx, bm * epg, 32 * k_warps):
            t_row = idx // Int32(epg)
            t_col = idx % Int32(epg)
            if t_row < valid_rows:
                tot = Float32(0.0)
                for w in cutlass.range_constexpr(k_warps):
                    tot = tot + red[w, t_row, t_col]
                _stg_f32(
                    logits_ptr
                    + (Int64(row_base + t_row) * Int64(num_experts) + Int64(e0 + t_col)) * Int64(4),
                    tot,
                )


Step5RouterMmaPdlCute.kernel.set_name_prefix(
    Step5RouterMmaPdlCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class Step5RouterTopk1StageCute:
    """Ultra-fast 11-warp (1 expert/thread!) PDL-chained Top-K from L2 `logits[M, 352]` (~600 cycles!).

    - `grid = [num_rows, 1, 1]`, `block = [352, 1, 1]` (11 warps, 1 expert per thread!).
    - Prefetches `bias[tid]` BEFORE `griddepcontrol_wait()` to overlap with GEMV tail.
    - Pass A (all 11 warps in parallel, ZERO SMEM transpose, ZERO inner loop!):
      8x `(CREDUX.MAX + VOTE.BALLOT + CLZ + selp)` -> 88 monotonic candidates in 1.1 KB SMEM.
    - 1 `sync_threads()` (~20 cycles).
    - Pass B (Warp 0 only, 3 branchless slots/lane across 88 candidates):
      8x `(_pick3 + CREDUX.MAX + BALLOT + CLZ + _mask3)` -> FP64 renorm -> store!
    """

    def __init__(
        self,
        *,
        num_experts: int = 352,
        top_k: int = 8,
        out_bf16: bool = True,
        accurate_tanh: bool = False,
    ):
        assert num_experts == 352 and top_k == 8
        self.accurate_tanh = accurate_tanh
        self.num_experts = num_experts
        self.top_k = top_k
        self.out_bf16 = bool(out_bf16)

    @cute.jit
    def __call__(
        self,
        _anchor: cute.Tensor,
        logits_ptr: Int64,
        bias_ptr: Int64,
        out_ids_ptr: Int64,
        out_wts_ptr: Int64,
        num_rows: Int32,
        routed_scale: Float32,
        stream: cuda_drv.CUstream,
    ):
        # 88 candidates * 12B (padded to 96) + 8 winners * 8B
        smem_bytes = 96 * 12 + 128
        self.kernel(logits_ptr, bias_ptr, out_ids_ptr, out_wts_ptr, routed_scale).launch(
            grid=[num_rows, 1, 1],
            block=[352, 1, 1],
            smem=smem_bytes,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        logits_ptr: Int64,
        bias_ptr: Int64,
        out_ids_ptr: Int64,
        out_wts_ptr: Int64,
        routed_scale: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tok, _, _ = cute.arch.block_idx()
        warp = tidx >> 5
        lane = tidx & 31
        lane_bit = Uint32(1) << Uint32(lane)

        top_k: cutlass.Constexpr = self.top_k
        num_experts: cutlass.Constexpr = self.num_experts

        # Prefetch bias BEFORE griddepcontrol_wait()!
        bv = _ldg_nc_f32(bias_ptr + Int64(tidx) * Int64(4))

        smem = SmemAllocator()
        s_ord = smem.allocate_tensor(Uint32, cute.make_layout((96,)), byte_alignment=16)
        s_raw = smem.allocate_tensor(Float32, cute.make_layout((96,)), byte_alignment=16)
        s_id = smem.allocate_tensor(Int32, cute.make_layout((96,)), byte_alignment=16)
        s_win_id = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)
        s_win_raw = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)

        if tidx < Int32(8):
            s_ord[Int32(88) + tidx] = Uint32(0)
            s_raw[Int32(88) + tidx] = Float32(0.0)
            s_id[Int32(88) + tidx] = Int32(0)

        griddepcontrol_wait()

        # 1 coalesced load per warp!
        lg = _ldg_f32(logits_ptr + (Int64(tok) * Int64(num_experts) + Int64(tidx)) * Int64(4))
        # Preserve noaux_tc_op's libdevice tanhf for logits supplied by cuBLAS.
        if const_expr(self.accurate_tanh):
            # CuTe registers tanh dynamically.
            # pyrefly: ignore [missing-attribute]
            th = cute.math.tanh(Float32(0.5) * lg, fastmath=False)
        else:
            th = _tanh_approx_f32(Float32(0.5) * lg)
        my_raw = Float32(0.5) * th + Float32(0.5)
        my_ord = _f32_to_ord_u32(my_raw + bv)

        # Pass A: all 11 warps in parallel, 1 expert/lane, ZERO BREV/FLO/SHFL!
        for kk in cutlass.range_constexpr(top_k):
            max_o = _redux_max_u32(my_ord)
            is_win = _am_first_match_i32(my_ord, max_o, lane_bit)
            if is_win != Int32(0):
                dst = warp * Int32(top_k) + Int32(kk)
                s_ord[dst] = my_ord
                s_raw[dst] = my_raw
                s_id[dst] = tidx
            my_ord = _mask1_if_win(is_win, my_ord)

        cute.arch.sync_threads()

        # Pass B: Warp 0 merges 88 monotonic candidates (3 branchless slots/lane, ZERO BREV/FLO/SHFL!)
        if warp == Int32(0):
            base = lane * Int32(3)
            o0 = s_ord[base]
            o1 = s_ord[base + Int32(1)]
            o2 = s_ord[base + Int32(2)]
            r0 = s_raw[base]
            r1 = s_raw[base + Int32(1)]
            r2 = s_raw[base + Int32(2)]
            i0 = s_id[base]
            i1 = s_id[base + Int32(1)]
            i2 = s_id[base + Int32(2)]
            _warp_topk3_branchless(
                o0,
                o1,
                o2,
                r0,
                r1,
                r2,
                i0,
                i1,
                i2,
                s_win_id,
                s_win_raw,
                lane,
                tok,
                routed_scale,
                out_ids_ptr,
                out_wts_ptr,
                top_k,
                self.out_bf16,
            )
        griddepcontrol_launch_dependents()


Step5RouterTopk1StageCute.kernel.set_name_prefix(
    Step5RouterTopk1StageCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ======================================================================================
# ARCHITECTURE R2 (Single-Launch Zero-Cluster + Atomic Last-CTA Parallel Zero-Loop Top-K!)
# ======================================================================================


class Step5RouterFused1StageCute:
    """Single-launch zero-cluster Router GEMV + Atomic Last-CTA Parallel Multi-Warp Top-K (M <= 4).

    Uses `k_warps = 16` (512 threads/CTA) so:
    - GEMV has ONLY `1` unrolled iteration per warp (ZERO loop, all loads upfront!).
    - Last CTA allocates `4` warps per token (128 threads/token for M<=4, or 11 warps for M=1!):
      * For `max_m == 1`: 11 warps = 1 expert/thread (identical to `Step5RouterTopk1StageCute`!).
      * For `max_m == 4`: 4 warps/token -> 3 branchless slots/lane in Pass A -> 32 candidates
        -> **1-slot ZERO-LOOP Pass B** (`_warp_topk1_from_32`) across all 4 tokens IN PARALLEL!
    """

    def __init__(
        self,
        *,
        num_experts: int = 352,
        k_extent: int = 4096,
        max_m: int = 4,
        epg: int = 2,
        k_warps: int = 16,
        top_k: int = 8,
        out_bf16: bool = True,
    ):
        assert num_experts == 352 and top_k == 8
        assert k_extent % (256 * k_warps) == 0
        assert max_m in (1, 4) and epg in (1, 2, 3, 4) and k_warps == 16
        self.num_experts = num_experts
        self.k_extent = k_extent
        self.max_m = max_m
        self.epg = epg
        self.k_warps = k_warps
        self.n_iters = k_extent // (256 * k_warps)  # 1!
        self.num_e_groups = (num_experts + epg - 1) // epg
        self.top_k = top_k
        self.out_bf16 = bool(out_bf16)

    @cute.jit
    def __call__(
        self,
        _anchor: cute.Tensor,
        x_ptr: Int64,
        w_ptr: Int64,
        bias_ptr: Int64,
        logits_ptr: Int64,
        counter_ptr: Int64,
        out_ids_ptr: Int64,
        out_wts_ptr: Int64,
        num_rows: Int32,
        routed_scale: Float32,
        stream: cuda_drv.CUstream,
    ):
        # s_red + s_flag + s_cand (max_m*96*12) + s_tmp (max_m*352*8)
        smem_bytes = 24 * 1024
        self.kernel(
            x_ptr,
            w_ptr,
            bias_ptr,
            logits_ptr,
            counter_ptr,
            out_ids_ptr,
            out_wts_ptr,
            num_rows,
            routed_scale,
        ).launch(
            grid=[self.num_e_groups, 1, 1],
            block=[32 * self.k_warps, 1, 1],
            smem=smem_bytes,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: Int64,
        w_ptr: Int64,
        bias_ptr: Int64,
        logits_ptr: Int64,
        counter_ptr: Int64,
        out_ids_ptr: Int64,
        out_wts_ptr: Int64,
        num_rows: Int32,
        routed_scale: Float32,
    ):
        griddepcontrol_wait()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx >> 5
        lane = tidx & 31

        max_m: cutlass.Constexpr = self.max_m
        epg: cutlass.Constexpr = self.epg
        k_warps: cutlass.Constexpr = self.k_warps
        n_iters: cutlass.Constexpr = self.n_iters
        k_extent: cutlass.Constexpr = self.k_extent
        num_experts: cutlass.Constexpr = self.num_experts
        num_e_groups: cutlass.Constexpr = self.num_e_groups
        top_k: cutlass.Constexpr = self.top_k

        smem = SmemAllocator()
        s_red = smem.allocate_tensor(
            Float32,
            cute.make_layout((k_warps, max_m, epg), stride=(max_m * epg, epg, 1)),
            byte_alignment=16,
        )
        s_flag = smem.allocate_tensor(Int32, cute.make_layout((1,)), byte_alignment=16)
        s_cand_ord = smem.allocate_tensor(
            Uint32, cute.make_layout((max_m, 96), stride=(96, 1)), byte_alignment=16
        )
        s_cand_raw = smem.allocate_tensor(
            Float32, cute.make_layout((max_m, 96), stride=(96, 1)), byte_alignment=16
        )
        s_cand_id = smem.allocate_tensor(
            Int32, cute.make_layout((max_m, 96), stride=(96, 1)), byte_alignment=16
        )
        s_tmp_ord = smem.allocate_tensor(
            Uint32,
            cute.make_layout((max_m, num_experts), stride=(num_experts, 1)),
            byte_alignment=16,
        )
        s_tmp_raw = smem.allocate_tensor(
            Float32,
            cute.make_layout((max_m, num_experts), stride=(num_experts, 1)),
            byte_alignment=16,
        )
        s_win_id = smem.allocate_tensor(
            Int32, cute.make_layout((max_m, 8), stride=(8, 1)), byte_alignment=16
        )
        s_win_raw = smem.allocate_tensor(
            Float32, cute.make_layout((max_m, 8), stride=(8, 1)), byte_alignment=16
        )
        lane_bit = Uint32(1) << Uint32(lane)

        e0 = bidx * Int32(epg)
        k_warp_b = Int64(warp) * Int64(n_iters * 512) + Int64(lane) * Int64(16)
        last_row = num_rows - Int32(1)
        last_e = Int32(num_experts - 1)

        # Issue ALL weight loads upfront (n_iters == 1!)
        w_buf = cute.make_rmem_tensor(
            cute.make_layout((n_iters, epg, 4), stride=(epg * 4, 4, 1)), Uint32
        )
        for it in cutlass.range_constexpr(n_iters):
            off_it = k_warp_b + Int64(it * 512)
            for e in cutlass.range_constexpr(epg):
                ee = cutlass.min(e0 + Int32(e), last_e)
                w_addr = w_ptr + Int64(ee) * Int64(k_extent * 2) + off_it
                u0, u1, u2, u3 = _ldg_cs_v4(w_addr)
                w_buf[it, e, 0] = u0
                w_buf[it, e, 1] = u1
                w_buf[it, e, 2] = u2
                w_buf[it, e, 3] = u3

        acc = cute.make_rmem_tensor(cute.make_layout((max_m, epg), stride=(epg, 1)), Float32)
        acc.fill(Float32(0.0))

        for it in cutlass.range_constexpr(n_iters):
            off_it = k_warp_b + Int64(it * 512)
            for m in cutlass.range_constexpr(max_m):
                r_idx = cutlass.min(Int32(m), last_row)
                x0, x1, x2, x3 = _ldg_nc_v4(x_ptr + Int64(r_idx) * Int64(k_extent * 2) + off_it)
                for e in cutlass.range_constexpr(epg):
                    acc[m, e] = _dot8_bf16_u32x4(
                        x0,
                        x1,
                        x2,
                        x3,
                        w_buf[it, e, 0],
                        w_buf[it, e, 1],
                        w_buf[it, e, 2],
                        w_buf[it, e, 3],
                        acc[m, e],
                    )

        for m in cutlass.range_constexpr(max_m):
            for e in cutlass.range_constexpr(epg):
                s = _warp_sum_f32(acc[m, e])
                if lane == Int32(0):
                    s_red[warp, m, e] = s

        cute.arch.sync_threads()

        # Parallel reduction across max_m * epg threads!
        if tidx < Int32(max_m * epg):
            tm = tidx // Int32(epg)
            te = tidx % Int32(epg)
            ee = e0 + te
            if tm < num_rows:
                if ee < Int32(num_experts):
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(k_warps):
                        tot = tot + s_red[w, tm, te]
                    _stg_gpu_f32(
                        logits_ptr + (Int64(tm) * Int64(num_experts) + Int64(ee)) * Int64(4), tot
                    )

        cute.arch.sync_threads()
        if tidx == Int32(0):
            old = _atom_acq_rel_gpu_add_i32(counter_ptr, Int32(1))
            is_last = Int32(0)
            if old == Int32(num_e_groups - 1):
                is_last = Int32(1)
                _st_relaxed_gpu_i32(counter_ptr, Int32(0))
            s_flag[0] = is_last
        cute.arch.sync_threads()

        if s_flag[0] == Int32(1):
            if const_expr(max_m == 1):
                # 11 warps = 1 expert/thread (ZERO SMEM transpose, ZERO Pass A loop!)
                if tidx < Int32(8):
                    s_cand_ord[0, Int32(88) + tidx] = Uint32(0)
                    s_cand_raw[0, Int32(88) + tidx] = Float32(0.0)
                    s_cand_id[0, Int32(88) + tidx] = Int32(0)
                if warp < Int32(11):
                    lg = _ldg_gpu_f32(logits_ptr + Int64(tidx) * Int64(4))
                    bv = _ldg_nc_f32(bias_ptr + Int64(tidx) * Int64(4))
                    my_raw = Float32(0.5) * _tanh_approx_f32(Float32(0.5) * lg) + Float32(0.5)
                    my_ord = _f32_to_ord_u32(my_raw + bv)
                    for kk in cutlass.range_constexpr(top_k):
                        max_o = _redux_max_u32(my_ord)
                        is_win = _am_first_match_i32(my_ord, max_o, lane_bit)
                        if is_win != Int32(0):
                            dst = warp * Int32(top_k) + Int32(kk)
                            s_cand_ord[0, dst] = my_ord
                            s_cand_raw[0, dst] = my_raw
                            s_cand_id[0, dst] = tidx
                        my_ord = _mask1_if_win(is_win, my_ord)
                cute.arch.sync_threads()
                if warp == Int32(0):
                    base = lane * Int32(3)
                    _warp_topk3_branchless(
                        s_cand_ord[0, base],
                        s_cand_ord[0, base + Int32(1)],
                        s_cand_ord[0, base + Int32(2)],
                        s_cand_raw[0, base],
                        s_cand_raw[0, base + Int32(1)],
                        s_cand_raw[0, base + Int32(2)],
                        s_cand_id[0, base],
                        s_cand_id[0, base + Int32(1)],
                        s_cand_id[0, base + Int32(2)],
                        s_win_id[0, None],
                        s_win_raw[0, None],
                        lane,
                        Int32(0),
                        routed_scale,
                        out_ids_ptr,
                        out_wts_ptr,
                        top_k,
                        self.out_bf16,
                    )
            else:
                # Four warps per token load into shared memory. Passes A and B handle three slots and one slot.
                tok = warp >> 2
                sw = warp & 3
                if tok < num_rows:
                    row_logits = logits_ptr + Int64(tok) * Int64(num_experts) * Int64(4)
                    # Coalesced strided-128 load across the 4 warps of this token (3 loads/thread, 100% coalesced!)
                    for sl in cutlass.range_constexpr(3):
                        ee = Int32(sl * 128) + sw * Int32(32) + lane
                        if ee < Int32(num_experts):
                            lg = _ldg_gpu_f32(row_logits + Int64(ee) * Int64(4))
                            bv = _ldg_nc_f32(bias_ptr + Int64(ee) * Int64(4))
                            rv = Float32(0.5) * _tanh_approx_f32(Float32(0.5) * lg) + Float32(0.5)
                            s_tmp_ord[tok, ee] = _f32_to_ord_u32(rv + bv)
                            s_tmp_raw[tok, ee] = rv
                cute.arch.sync_threads()
                if tok < num_rows:
                    e_base = sw * Int32(88) + lane * Int32(3)
                    lim = sw * Int32(88) + Int32(88)
                    o0 = Uint32(0)
                    r0 = Float32(0.0)
                    i0 = e_base
                    o1 = Uint32(0)
                    r1 = Float32(0.0)
                    i1 = e_base + Int32(1)
                    o2 = Uint32(0)
                    r2 = Float32(0.0)
                    i2 = e_base + Int32(2)
                    if i0 < lim:
                        o0 = s_tmp_ord[tok, i0]
                        r0 = s_tmp_raw[tok, i0]
                    if i1 < lim:
                        o1 = s_tmp_ord[tok, i1]
                        r1 = s_tmp_raw[tok, i1]
                    if i2 < lim:
                        o2 = s_tmp_ord[tok, i2]
                        r2 = s_tmp_raw[tok, i2]
                    for kk in cutlass.range_constexpr(top_k):
                        bo, br, bi, bs = _pick3_u32(o0, o1, o2, r0, r1, r2, i0, i1, i2)
                        max_o = _redux_max_u32(bo)
                        is_win = _am_first_match_i32(bo, max_o, lane_bit)
                        if is_win != Int32(0):
                            dst = sw * Int32(top_k) + Int32(kk)
                            s_cand_ord[tok, dst] = bo
                            s_cand_raw[tok, dst] = br
                            s_cand_id[tok, dst] = bi
                        o0, o1, o2 = _mask3_if_win(is_win, bs, o0, o1, o2)
                cute.arch.sync_threads()
                if tok < num_rows:
                    if sw == Int32(0):
                        _warp_topk1_from_32(
                            s_cand_ord[tok, lane],
                            s_cand_raw[tok, lane],
                            s_cand_id[tok, lane],
                            s_win_id[tok, None],
                            s_win_raw[tok, None],
                            lane,
                            tok,
                            routed_scale,
                            out_ids_ptr,
                            out_wts_ptr,
                            top_k,
                            self.out_bf16,
                        )
        griddepcontrol_launch_dependents()


Step5RouterFused1StageCute.kernel.set_name_prefix(
    Step5RouterFused1StageCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@dataclass
class Step5RouterV2Runtime:
    device: torch.device
    num_experts: int
    k_extent: int
    max_tokens: int
    logits: torch.Tensor
    counter: torch.Tensor
    cache: dict

    @classmethod
    def create(
        cls,
        device: torch.device,
        num_experts: int = 352,
        k_extent: int = 4096,
        max_tokens: int = 64,
    ):
        logits = torch.empty((max_tokens, num_experts), dtype=torch.float32, device=device)
        counter = torch.zeros((1,), dtype=torch.int32, device=device)
        return cls(device, num_experts, k_extent, max_tokens, logits, counter, {})

    def _compile_gemv_pdl(self, max_m: int, epg: int, k_warps: int):
        key = ("gemv_pdl", max_m, epg, k_warps)
        fn = self.cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"Warm up Step5RouterGemvPdlCute{key} before CUDA graph capture")
            kern = Step5RouterGemvPdlCute(
                num_experts=self.num_experts,
                k_extent=self.k_extent,
                max_m=max_m,
                epg=epg,
                k_warps=k_warps,
            )
            anchor = _dev_anchor(self.device)
            fn = cute.compile(
                kern,
                from_dlpack(anchor, assumed_align=4),
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(1),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            self.cache[key] = fn
        return fn

    def _compile_mma_pdl(self, epg: int, k_warps: int):
        key = ("mma_pdl", epg, k_warps)
        fn = self.cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"Warm up Step5RouterMmaPdlCute{key} before CUDA graph capture")
            kern = Step5RouterMmaPdlCute(
                num_experts=self.num_experts,
                k_extent=self.k_extent,
                epg=epg,
                k_warps=k_warps,
            )
            anchor = _dev_anchor(self.device)
            fn = cute.compile(
                kern,
                from_dlpack(anchor, assumed_align=4),
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(1),
                Int32(1),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            self.cache[key] = fn
        return fn

    def _compile_topk1(self, top_k: int, out_bf16: bool, *, accurate_tanh: bool = False):
        key = ("topk1", top_k, out_bf16, accurate_tanh)
        fn = self.cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Warm up Step5RouterTopk1StageCute{key} before CUDA graph capture"
                )
            kern = Step5RouterTopk1StageCute(
                accurate_tanh=accurate_tanh,
                num_experts=self.num_experts,
                top_k=top_k,
                out_bf16=out_bf16,
            )
            anchor = _dev_anchor(self.device)
            fn = cute.compile(
                kern,
                from_dlpack(anchor, assumed_align=4),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(1),
                Float32(3.0),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            self.cache[key] = fn
        return fn

    def _compile_fused1(self, max_m: int, epg: int, k_warps: int, top_k: int, out_bf16: bool):
        key = ("fused1", max_m, epg, k_warps, top_k, out_bf16)
        fn = self.cache.get(key)
        if fn is None:
            kern = Step5RouterFused1StageCute(
                num_experts=self.num_experts,
                k_extent=self.k_extent,
                max_m=max_m,
                epg=epg,
                k_warps=k_warps,
                top_k=top_k,
                out_bf16=out_bf16,
            )
            anchor = _dev_anchor(self.device)
            fn = cute.compile(
                kern,
                from_dlpack(anchor, assumed_align=4),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(1),
                Float32(3.0),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            self.cache[key] = fn
        return fn

    def topk_bf16(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select eight experts from FP32 logits and round the normalized FP32 weights to BF16."""
        rows = logits.shape[0]
        assert logits.shape == (rows, self.num_experts) and bias.shape == (self.num_experts,)
        assert logits.device == bias.device
        ids = torch.empty((rows, 8), dtype=torch.int32, device=self.device)
        weights = torch.empty_like(ids, dtype=torch.bfloat16)
        fn = self._compile_topk1(8, True, accurate_tanh=True)
        fn(
            _dev_anchor(self.device),
            logits.data_ptr(),
            bias.data_ptr(),
            ids.data_ptr(),
            weights.data_ptr(),
            rows,
            routed_scaling_factor,
        )
        return weights, ids

    def run_pdl2(
        self,
        x_bf16: torch.Tensor,
        w_bf16: torch.Tensor,
        bias_fp32: torch.Tensor,
        *,
        top_k: int = 8,
        routed_scaling_factor: float = 3.0,
        out_bf16: bool = True,
        epg: int = 1,
        k_warps: int = 16,
        use_mma: bool = False,
        out_ids: Optional[torch.Tensor] = None,
        out_wts: Optional[torch.Tensor] = None,
    ):
        num_rows = x_bf16.shape[0]
        if out_ids is None:
            out_ids = torch.empty((num_rows, top_k), dtype=torch.int32, device=self.device)
        if out_wts is None:
            out_wts = torch.empty(
                (num_rows, top_k),
                dtype=torch.bfloat16 if out_bf16 else torch.float32,
                device=self.device,
            )
        anchor = _dev_anchor(self.device)
        if use_mma or num_rows > 8:
            m_tiles = (num_rows + 7) // 8
            fn_g = self._compile_mma_pdl(epg, k_warps)
            fn_g(
                anchor,
                x_bf16.data_ptr(),
                w_bf16.data_ptr(),
                self.logits.data_ptr(),
                num_rows,
                m_tiles,
            )
        else:
            max_m = 1 if num_rows == 1 else (4 if num_rows <= 4 else 8)
            fn_g = self._compile_gemv_pdl(max_m, epg, k_warps)
            fn_g(anchor, x_bf16.data_ptr(), w_bf16.data_ptr(), self.logits.data_ptr(), num_rows)
        fn_t = self._compile_topk1(top_k, out_bf16)
        fn_t(
            anchor,
            self.logits.data_ptr(),
            bias_fp32.data_ptr(),
            out_ids.data_ptr(),
            out_wts.data_ptr(),
            num_rows,
            float(routed_scaling_factor),
        )
        return out_ids, out_wts

    def run_fused1(
        self,
        x_bf16: torch.Tensor,
        w_bf16: torch.Tensor,
        bias_fp32: torch.Tensor,
        *,
        top_k: int = 8,
        routed_scaling_factor: float = 3.0,
        out_bf16: bool = True,
        epg: int = 2,
        k_warps: int = 16,
        out_ids: Optional[torch.Tensor] = None,
        out_wts: Optional[torch.Tensor] = None,
    ):
        num_rows = x_bf16.shape[0]
        assert num_rows <= 4
        if out_ids is None:
            out_ids = torch.empty((num_rows, top_k), dtype=torch.int32, device=self.device)
        if out_wts is None:
            out_wts = torch.empty(
                (num_rows, top_k),
                dtype=torch.bfloat16 if out_bf16 else torch.float32,
                device=self.device,
            )
        max_m = 1 if num_rows == 1 else 4
        fn = self._compile_fused1(max_m, epg, k_warps, top_k, out_bf16)
        fn(
            _dev_anchor(self.device),
            x_bf16.data_ptr(),
            w_bf16.data_ptr(),
            bias_fp32.data_ptr(),
            self.logits.data_ptr(),
            self.counter.data_ptr(),
            out_ids.data_ptr(),
            out_wts.data_ptr(),
            num_rows,
            float(routed_scaling_factor),
        )
        return out_ids, out_wts
