# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vectorized register-resident `_conv_lean_v4` (zero smem, zero sync_threads).

Supports `CPTH` in `(1, 2, 4, 8)` contiguous BF16 channels per thread across `T_LEN` verify tokens:
- `CPTH=8`: 128-bit `v4` loads/stores (3x `v4` state, 4x `v4` weight, 1x `v4` x/out/xsave per tok).
- `CPTH=4`: 64-bit `v2` loads/stores for x/state/out/xsave, 2x `v4` weight (2x more CTAs at low n).
- `CPTH=2`: 32-bit `b32` loads/stores for x/state/out/xsave, 1x `v4` weight (4x more CTAs at low n,
  100% coalesced 128B warp transactions, low register pressure).
- `CPTH=1`: 16-bit `b16` loads/stores for x/state/out/xsave, 1x `v2` weight (default for `n <= 4`,
  `c <= 2560`, minimal per-thread critical path inside one SM103 PDL wave).

Arithmetic matches Triton `causal_conv1d_triton_update` / `_conv_lean_kernel` bit for bit:
each tap product rounded in `bf16` (`mul.rn.bf16x2`), widened to `fp32`, accumulated in tap order,
and passed through `acc / (1 + ex2(-log2(e) * acc))` with one `cvt.rn.bf16.f32` rounding.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T as _T
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def _ldg_u16(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            _T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 h; ld.global.u16 h, [$1]; cvt.u32.u16 $0, h; }",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_u16(addr: Int64, w0: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), w0.ir_value(loc=loc, ip=ip)],
        "{ .reg .u16 h; cvt.u16.u32 h, $1; st.global.u16 [$0], h; }",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_u32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            _T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_u32(addr: Int64, w0: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), w0.ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_v2(addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        llvm.StructType.get_literal([_T.i32(), _T.i32()]),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v2.b32 {$0,$1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(_T.i32(), st, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _stg_v2(addr: Int64, w0: Int32, w1: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1,$2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_v4(addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        llvm.StructType.get_literal([_T.i32(), _T.i32(), _T.i32(), _T.i32()]),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(_T.i32(), st, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _stg_v4(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
            w2.ir_value(loc=loc, ip=ip),
            w3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1,$2,$3,$4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            _T.i32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _conv4_silu_bf16(
    c0: Int32, c1: Int32, c2: Int32, c3: Int32, w01: Int32, w23: Int32, *, loc=None, ip=None
) -> Int32:
    """Bitwise-exact width-4 conv + SiLU in BF16-product / FP32-accum / single-rounding order."""
    return Int32(
        llvm.inline_asm(
            _T.i32(),
            [
                c0.ir_value(loc=loc, ip=ip),
                c1.ir_value(loc=loc, ip=ip),
                c2.ir_value(loc=loc, ip=ip),
                c3.ir_value(loc=loc, ip=ip),
                w01.ir_value(loc=loc, ip=ip),
                w23.ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .b32 p01, p23, m0, m1;
                .reg .f32 f0, f1, f2, f3, acc, neg, ex, den, y;
                .reg .b16 h0, h1, h2, h3, yh;
                prmt.b32 p01, $1, $2, 0x5410;
                prmt.b32 p23, $3, $4, 0x5410;
                mul.rn.bf16x2 m0, p01, $5;
                mul.rn.bf16x2 m1, p23, $6;
                mov.b32 {h0, h1}, m0;
                mov.b32 {h2, h3}, m1;
                cvt.f32.bf16 f0, h0;
                cvt.f32.bf16 f1, h1;
                cvt.f32.bf16 f2, h2;
                cvt.f32.bf16 f3, h3;
                add.rn.f32 acc, f0, 0f00000000;
                add.rn.f32 acc, acc, f1;
                add.rn.f32 acc, acc, f2;
                add.rn.f32 acc, acc, f3;
                mul.rn.f32 neg, acc, 0fBFB8AA3B;
                ex2.approx.ftz.f32 ex, neg;
                add.rn.f32 den, ex, 0f3F800000;
                div.approx.f32 y, acc, den;
                cvt.rn.bf16.f32 yh, y;
                mov.b32 $0, {yh, 0};
            }""",
            "=r,r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.kernel
def _conv_lean_v4_kernel(
    x_base: Int64,
    w_base: Int64,
    cs_base: Int64,
    sl_base: Int64,
    xr_base: Int64,
    o_base: Int64,
    xs_base: Int64,
    x_stride: Int64,
    cs_stride: Int64,
    pad_slot: Int32,
    C: cutlass.Constexpr[int],
    T_LEN: cutlass.Constexpr[int],
    TH: cutlass.Constexpr[int],
    CPTH: cutlass.Constexpr[int],
    WAIT: cutlass.Constexpr[bool],
    RELEASE: cutlass.Constexpr[bool],
):
    """Register-resident `conv_lean`: 1 thread owns `CPTH` (2, 4, or 8) contiguous BF16 channels
    across all `T_LEN` verify tokens. Early `griddepcontrol_launch_dependents()` at kernel top when
    `RELEASE`, and `griddepcontrol_wait()` deferred after `conv_state` & `weight` loads when `WAIT`.
    All `T_LEN` rows of `x` are loaded in flight before the first store."""
    if cutlass.const_expr(RELEASE):
        cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    b, cb, _ = cute.arch.block_idx()
    slot = _ldg_i32(sl_base + Int64(b) * 4)
    if slot != pad_slot:
        xrow = _ldg_i32(xr_base + Int64(b) * 4)
        c0 = (cb * Int32(TH) + tidx) * Int32(CPTH)
        c0_64 = Int64(c0)

        cs_addr = cs_base + (Int64(slot) * cs_stride + c0_64 * 3) * 2
        w_addr = w_base + c0_64 * 8

        if cutlass.const_expr(CPTH == 8):
            sv0 = _ldg_v4(cs_addr)
            sv1 = _ldg_v4(cs_addr + 16)
            sv2 = _ldg_v4(cs_addr + 32)
            pw = [
                sv0[0],
                sv0[1],
                sv0[2],
                sv0[3],
                sv1[0],
                sv1[1],
                sv1[2],
                sv1[3],
                sv2[0],
                sv2[1],
                sv2[2],
                sv2[3],
            ]
            wv0 = _ldg_v4(w_addr)
            wv1 = _ldg_v4(w_addr + 16)
            wv2 = _ldg_v4(w_addr + 32)
            wv3 = _ldg_v4(w_addr + 48)
            tw = [
                wv0[0],
                wv0[1],
                wv0[2],
                wv0[3],
                wv1[0],
                wv1[1],
                wv1[2],
                wv1[3],
                wv2[0],
                wv2[1],
                wv2[2],
                wv2[3],
                wv3[0],
                wv3[1],
                wv3[2],
                wv3[3],
            ]
        elif cutlass.const_expr(CPTH == 4):
            sv0 = _ldg_v2(cs_addr)
            sv1 = _ldg_v2(cs_addr + 8)
            sv2 = _ldg_v2(cs_addr + 16)
            pw = [sv0[0], sv0[1], sv1[0], sv1[1], sv2[0], sv2[1]]
            wv0 = _ldg_v4(w_addr)
            wv1 = _ldg_v4(w_addr + 16)
            tw = [wv0[0], wv0[1], wv0[2], wv0[3], wv1[0], wv1[1], wv1[2], wv1[3]]
        elif cutlass.const_expr(CPTH == 2):
            # CPTH == 2: 6 bf16 state (3 x b32), 8 bf16 weights (1 x v4)
            pw = [_ldg_u32(cs_addr), _ldg_u32(cs_addr + 4), _ldg_u32(cs_addr + 8)]
            wv0 = _ldg_v4(w_addr)
            tw = [wv0[0], wv0[1], wv0[2], wv0[3]]
        else:
            # CPTH == 1: 3 bf16 state (3 x u16), 4 bf16 weights (1 x v2)
            pw = [_ldg_u16(cs_addr), _ldg_u16(cs_addr + 2), _ldg_u16(cs_addr + 4)]
            wv0 = _ldg_v2(w_addr)
            tw = [wv0[0], wv0[1]]

        if cutlass.const_expr(WAIT):
            cute.arch.griddepcontrol_wait()

        # Issue all T_LEN global loads of x before any global store.
        xs = []
        for t in cutlass.range_constexpr(T_LEN):
            row_in = Int64(b * Int32(T_LEN) + Int32(t))
            xa = x_base + (row_in * x_stride + c0_64) * 2
            if cutlass.const_expr(CPTH == 8):
                xs.append(_ldg_v4(xa))
            elif cutlass.const_expr(CPTH == 4):
                xs.append(_ldg_v2(xa))
            elif cutlass.const_expr(CPTH == 2):
                xs.append((_ldg_u32(xa),))
            else:
                xs.append((_ldg_u16(xa),))

        # Store raw x rows to xsave.
        for t in cutlass.range_constexpr(T_LEN):
            xs_row = Int64(xrow * Int32(T_LEN) + Int32(t))
            xsa = xs_base + (xs_row * Int64(C) + c0_64) * 2
            v = xs[t]
            if cutlass.const_expr(CPTH == 8):
                _stg_v4(xsa, v[0], v[1], v[2], v[3])
            elif cutlass.const_expr(CPTH == 4):
                _stg_v2(xsa, v[0], v[1])
            elif cutlass.const_expr(CPTH == 2):
                _stg_u32(xsa, v[0])
            else:
                _stg_u16(xsa, v[0])

        # Compute exact width-4 conv + SiLU per channel across all T_LEN tokens.
        mask16 = Int32(0xFFFF)
        out_r = [[] for _ in range(T_LEN)]
        if cutlass.const_expr(CPTH == 1):
            cc0, cc1, cc2 = pw[0], pw[1], pw[2]
            w01, w23 = tw[0], tw[1]
            for t in cutlass.range_constexpr(T_LEN):
                xv = xs[t][0]
                y = _conv4_silu_bf16(cc0, cc1, cc2, xv, w01, w23)
                out_r[t].append(y)
                cc0 = cc1
                cc1 = cc2
                cc2 = xv
        else:
            for j in cutlass.range_constexpr(CPTH):
                h0: cutlass.Constexpr = 3 * j
                h1: cutlass.Constexpr = 3 * j + 1
                h2: cutlass.Constexpr = 3 * j + 2
                cc0 = (pw[h0 // 2] >> Int32(16 * (h0 % 2))) & mask16
                cc1 = (pw[h1 // 2] >> Int32(16 * (h1 % 2))) & mask16
                cc2 = (pw[h2 // 2] >> Int32(16 * (h2 % 2))) & mask16
                w01 = tw[2 * j]
                w23 = tw[2 * j + 1]
                for t in cutlass.range_constexpr(T_LEN):
                    xv = (xs[t][j // 2] >> Int32(16 * (j % 2))) & mask16
                    y = _conv4_silu_bf16(cc0, cc1, cc2, xv, w01, w23)
                    out_r[t].append(y)
                    cc0 = cc1
                    cc1 = cc2
                    cc2 = xv

        # Store packed bf16 outputs.
        for t in cutlass.range_constexpr(T_LEN):
            row_in = Int64(b * Int32(T_LEN) + Int32(t))
            oa = o_base + (row_in * Int64(C) + c0_64) * 2
            if cutlass.const_expr(CPTH == 8):
                ow = [out_r[t][2 * i] | (out_r[t][2 * i + 1] << Int32(16)) for i in range(4)]
                _stg_v4(oa, ow[0], ow[1], ow[2], ow[3])
            elif cutlass.const_expr(CPTH == 4):
                ow0 = out_r[t][0] | (out_r[t][1] << Int32(16))
                ow1 = out_r[t][2] | (out_r[t][3] << Int32(16))
                _stg_v2(oa, ow0, ow1)
            elif cutlass.const_expr(CPTH == 2):
                ow0 = out_r[t][0] | (out_r[t][1] << Int32(16))
                _stg_u32(oa, ow0)
            else:
                _stg_u16(oa, out_r[t][0])
    else:
        if cutlass.const_expr(WAIT):
            cute.arch.griddepcontrol_wait()


@cute.jit
def _conv_v4_entry(
    xb: Int64,
    wb: Int64,
    csb: Int64,
    slb: Int64,
    xrb: Int64,
    ob: Int64,
    xsb: Int64,
    xst: Int64,
    csst: Int64,
    pad: Int32,
    n: Int32,
    st: cuda.CUstream,
    C: cutlass.Constexpr[int],
    T_LEN: cutlass.Constexpr[int],
    TH: cutlass.Constexpr[int],
    CPTH: cutlass.Constexpr[int],
    WAIT: cutlass.Constexpr[bool],
    RELEASE: cutlass.Constexpr[bool],
):
    _conv_lean_v4_kernel(
        xb, wb, csb, slb, xrb, ob, xsb, xst, csst, pad, C, T_LEN, TH, CPTH, WAIT, RELEASE
    ).launch(
        grid=(n, C // (TH * CPTH), 1),
        block=(TH, 1, 1),
        stream=st,
        use_pdl=(WAIT or RELEASE),
    )
