#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU1: 128-bit `v4` REGISTER-RESIDENT `_conv_lean_v4` (ZERO smem, ZERO sync_threads, 3x `v4` loads
 for 8 channels x 3 taps = 48 B!)
targeting `0.313 ms -> ~0.11-0.13 ms` (-0.19 ms FREE, bit_mism=0!) on exact D16b96 (N=96, T=4, C=102
40, x_stride=16480)!"""

import json
import statistics

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T as _T
from cutlass.cutlass_dsl import dsl_user_op

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.gdn_conv_lean import gdn_conv_lean


@dsl_user_op
def _ldg_v4(addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        llvm.StructType.get_literal([_T.i32(), _T.i32(), _T.i32(), _T.i32()]),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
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
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_to_f32x2(w: Int32, *, loc=None, ip=None):
    st = llvm.inline_asm(
        llvm.StructType.get_literal([_T.f32(), _T.f32()]),
        [w.ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $2; cvt.f32.bf16 $0, h0; cvt.f32.bf16 $1, h1; }",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(llvm.extractvalue(_T.f32(), st, [0], loc=loc, ip=ip)), Float32(
        llvm.extractvalue(_T.f32(), st, [1], loc=loc, ip=ip)
    )


@dsl_user_op
def _f32x2_to_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            _T.i32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16_mul_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Exact Triton `a.to(bf16) * b.to(bf16)` -> rounded to bf16 then widened to f32!"""
    return Float32(
        llvm.inline_asm(
            _T.f32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 ah, bh, ch; cvt.rn.bf16.f32 ah, $1; cvt.rn.bf16.f32 bh, $2; mul.rn.bf16 ch, ah, bh; cvt.f32.bf16 $0, ch; }",  # noqa: E501
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _silu_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            _T.f32(),
            [x.ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 nx, e, d, r; neg.f32 nx, $1; mul.f32 nx, nx, 0f3FB8AA3B; ex2.approx.ftz.f32 e, nx; add.f32 d, 0f3F800000, e; div.approx.f32 r, $1, d; mov.f32 $0, r; }",  # noqa: E501
            "=f,f",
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
    PDL: cutlass.Constexpr[bool],
):
    """1 thread = 8 contiguous BF16 channels (`v4`) across ALL `T_LEN=4` verify tokens!
    Matches exact stock Triton PDL ordering: early `griddepcontrol_launch_dependents()` at TOP so
    `gdn_cached_replay` prefetches `h0` immediately, and deferred `griddepcontrol_wait()` AFTER
    `conv_state` & `weight` loads (right before reading `x` from `gdn_in`)!"""
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    b, cb, _ = cute.arch.block_idx()
    slot = _ldg_i32(sl_base + Int64(b) * 4)
    if slot != pad_slot:
        xrow = _ldg_i32(xr_base + Int64(b) * 4)
        c0 = (cb * Int32(TH) + tidx) * Int32(8)
        c0_64 = Int64(c0)

        cs_addr = cs_base + (Int64(slot) * cs_stride + c0_64 * 3) * 2
        sv0 = _ldg_v4(cs_addr)
        sv1 = _ldg_v4(cs_addr + 16)
        sv2 = _ldg_v4(cs_addr + 32)
        s_flat = []
        for sv in (sv0, sv1, sv2):
            for w in sv:
                a, bb = _bf16x2_to_f32x2(w)
                s_flat.append(a)
                s_flat.append(bb)
        col0 = [s_flat[3 * e + 0] for e in range(8)]
        col1 = [s_flat[3 * e + 1] for e in range(8)]
        col2 = [s_flat[3 * e + 2] for e in range(8)]

        w_addr = w_base + c0_64 * 8
        wv0 = _ldg_v4(w_addr)
        wv1 = _ldg_v4(w_addr + 16)
        wv2 = _ldg_v4(w_addr + 32)
        wv3 = _ldg_v4(w_addr + 48)
        w_flat = []
        for wv in (wv0, wv1, wv2, wv3):
            for w in wv:
                a, bb = _bf16x2_to_f32x2(w)
                w_flat.append(a)
                w_flat.append(bb)
        w0 = [w_flat[4 * e + 0] for e in range(8)]
        w1 = [w_flat[4 * e + 1] for e in range(8)]
        w2 = [w_flat[4 * e + 2] for e in range(8)]
        w3 = [w_flat[4 * e + 3] for e in range(8)]

        if cutlass.const_expr(PDL):
            cute.arch.griddepcontrol_wait()

        # Stream T_LEN=4 tokens: 1 v4 read from x, compute exact bf16-product conv+silu, 1 v4 write to out + 1 v4 write to xsave!  # noqa: E501
        for t in cutlass.range_constexpr(T_LEN):
            row_in = Int64(b * Int32(T_LEN) + Int32(t))
            xw = _ldg_v4(x_base + (row_in * x_stride + c0_64) * 2)
            xs_row = Int64(xrow * Int32(T_LEN) + Int32(t))
            _stg_v4(xs_base + (xs_row * Int64(C) + c0_64) * 2, xw[0], xw[1], xw[2], xw[3])
            xv = []
            for w in xw:
                a, bb = _bf16x2_to_f32x2(w)
                xv.append(a)
                xv.append(bb)
            ov = []
            for e in cutlass.range_constexpr(8):
                acc = (
                    _bf16_mul_f32(col0[e], w0[e])
                    + _bf16_mul_f32(col1[e], w1[e])
                    + _bf16_mul_f32(col2[e], w2[e])
                    + _bf16_mul_f32(xv[e], w3[e])
                )
                col0[e] = col1[e]
                col1[e] = col2[e]
                col2[e] = xv[e]
                ov.append(_silu_f32(acc))
            _stg_v4(
                o_base + (row_in * Int64(C) + c0_64) * 2,
                _f32x2_to_bf16x2(ov[0], ov[1]),
                _f32x2_to_bf16x2(ov[2], ov[3]),
                _f32x2_to_bf16x2(ov[4], ov[5]),
                _f32x2_to_bf16x2(ov[6], ov[7]),
            )
    else:
        if cutlass.const_expr(PDL):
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
    PDL: cutlass.Constexpr[bool],
):
    _conv_lean_v4_kernel(xb, wb, csb, slb, xrb, ob, xsb, xst, csst, pad, C, T_LEN, TH, PDL).launch(
        grid=(n, C // (TH * 8), 1), block=(TH, 1, 1), stream=st, use_pdl=PDL
    )


if __name__ == "__main__":
    DEV = "cuda"
    N, T_L, C, X_ST, NL = 96, 4, 10240, 16480, 36
    g = torch.Generator(device=DEV).manual_seed(111)
    xs = [
        torch.randn((N * T_L, X_ST), generator=g, device=DEV, dtype=torch.bfloat16) * 0.5
        for _ in range(NL)
    ]
    ws = [
        torch.randn((C, 4), generator=g, device=DEV, dtype=torch.bfloat16) * 0.2 for _ in range(NL)
    ]
    cs = [
        torch.randn((N + 4, C, 3), generator=g, device=DEV, dtype=torch.bfloat16) * 0.5
        for _ in range(NL)
    ]
    slots = torch.arange(N, device=DEV, dtype=torch.int32)
    xrows = torch.arange(N, device=DEV, dtype=torch.int32)
    xsave_r = [torch.empty((N, T_L, C), device=DEV, dtype=torch.bfloat16) for _ in range(NL)]
    xsave_v = [torch.empty((N, T_L, C), device=DEV, dtype=torch.bfloat16) for _ in range(NL)]
    outs_v = [torch.empty((N * T_L, C), device=DEV, dtype=torch.bfloat16) for _ in range(NL)]

    def time_36(fn):
        fn()
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        for _ in range(4):
            gr.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(25):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            gr.replay()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        return statistics.median(ts)

    ref_o = gdn_conv_lean(
        xs[0][:, :C], ws[0], cs[0], slots, xrows, xsave_r[0], T_L, -1, wait=False, release=False
    )
    t_ref = time_36(
        lambda: [
            gdn_conv_lean(
                xs[i][:, :C],
                ws[i],
                cs[i],
                slots,
                xrows,
                xsave_r[i],
                T_L,
                -1,
                wait=False,
                release=False,
            )
            for i in range(NL)
        ]
    )
    print(
        "[conv_v4]",
        json.dumps(
            {"cfg": "REF_triton_36L", "ms36": round(t_ref / 1e3, 4), "us_L": round(t_ref / 36, 3)}
        ),
        flush=True,
    )

    for th in (64, 128, 256):
        if C % (th * 8) != 0:
            continue
        st0 = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        fn = cute.compile(
            _conv_v4_entry,
            *([Int64(1 << 20)] * 9),
            Int32(-1),
            Int32(N),
            st0,
            C,
            T_L,
            th,
            True,
            options="--enable-tvm-ffi",
        )

        def run_one(i, fn=fn):
            st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            fn(
                xs[i].data_ptr(),
                ws[i].data_ptr(),
                cs[i].data_ptr(),
                slots.data_ptr(),
                xrows.data_ptr(),
                outs_v[i].data_ptr(),
                xsave_v[i].data_ptr(),
                xs[i].stride(0),
                cs[i].stride(0),
                -1,
                N,
                st,
            )

        run_one(0)
        torch.cuda.synchronize()
        md = float((outs_v[0] - ref_o).abs().max().item())
        bm = int((outs_v[0].view(torch.int16) != ref_o.view(torch.int16)).sum().item())
        xm = int((xsave_v[0].view(torch.int16) != xsave_r[0].view(torch.int16)).sum().item())
        t_v = time_36(lambda: [run_one(i) for i in range(NL)])
        print(
            "[conv_v4]",
            json.dumps(
                {
                    "cfg": f"v4_th{th}_cta{N * (C // (th * 8))}",
                    "ms36": round(t_v / 1e3, 4),
                    "us_L": round(t_v / 36, 3),
                    "delta_ms36": round((t_v - t_ref) / 1e3, 4),
                    "max_diff": round(md, 6),
                    "bit_mism": bm,
                    "xs_mism": xm,
                }
            ),
            flush=True,
        )
