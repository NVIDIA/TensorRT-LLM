#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU2: Ultra-fast CuTe warp-per-head `rms_norm_gated_v4` (ZERO smem, ZERO sync_threads, warp-shuffle only!)
replacing `_rms_norm_gated_fwd_multirow_kernel` (`0.151 ms` for 36L at M=384, HV=48, D=128) -> target `~0.08 ms`!"""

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

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.norm.rms_norm_gated_token_major import (
    rms_norm_gated_token_major,
)


@dsl_user_op
def _ldg_v2(addr: Int64, *, loc=None, ip=None):
    st = llvm.inline_asm(
        llvm.StructType.get_literal([_T.i32(), _T.i32()]),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.b32 {$0,$1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(llvm.extractvalue(_T.i32(), st, [0], loc=loc, ip=ip)), Int32(
        llvm.extractvalue(_T.i32(), st, [1], loc=loc, ip=ip)
    )


@dsl_user_op
def _stg_v2(addr: Int64, w0: Int32, w1: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), w0.ir_value(loc=loc, ip=ip), w1.ir_value(loc=loc, ip=ip)],
        "st.global.v2.b32 [$0], {$1,$2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bf16x2_f32x2(w: Int32, *, loc=None, ip=None):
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
def _f32x2_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Int32:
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
def _rsqrt_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            _T.f32(),
            [x.ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sigmoid_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            _T.f32(),
            [x.ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 nx, e, d, r; neg.f32 nx, $1; mul.f32 nx, nx, 0f3FB8AA3B; ex2.approx.ftz.f32 e, nx; add.f32 d, 0f3F800000, e; rcp.approx.ftz.f32 r, d; mov.f32 $0, r; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.kernel
def _rng_v4_kernel(
    x_base: Int64,
    z_base: Int64,
    w_base: Int64,
    o_base: Int64,
    z_row_stride: Int64,
    eps: Float32,
    total_heads: Int32,
    HV: cutlass.Constexpr[int],
    WPB: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
):
    """1 warp (32 lanes) = 1 head (D=128 BF16 -> 4 BF16/lane = 1x 64-bit `v2` load/store)!
    ZERO smem, ZERO sync_threads, pure warp shuffle reduction!"""
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    hid = bidx * Int32(WPB) + warp
    if hid < total_heads:
        tok = hid // Int32(HV)
        h = hid % Int32(HV)
        c0 = Int64(lane * 4)
        # x is contiguous [T * HV, 128]; z is [T, HV, 128] with row stride `z_row_stride` (e.g. 16480)!
        xw0, xw1 = _ldg_v2(x_base + (Int64(hid) * 128 + c0) * 2)
        zw0, zw1 = _ldg_v2(z_base + (Int64(tok) * z_row_stride + Int64(h) * 128 + c0) * 2)
        ww0, ww1 = _ldg_v2(w_base + c0 * 2)
        x0, x1 = _bf16x2_f32x2(xw0)
        x2, x3 = _bf16x2_f32x2(xw1)
        z0, z1 = _bf16x2_f32x2(zw0)
        z2, z3 = _bf16x2_f32x2(zw1)
        w0, w1 = _bf16x2_f32x2(ww0)
        w2, w3 = _bf16x2_f32x2(ww1)
        s = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
        for off in (16, 8, 4, 2, 1):
            s = s + cute.arch.shuffle_sync_bfly(s, offset=off)
        rstd = _rsqrt_f32(s * Float32(1.0 / 128.0) + eps)
        o0 = x0 * rstd * w0 * _sigmoid_f32(z0)
        o1 = x1 * rstd * w1 * _sigmoid_f32(z1)
        o2 = x2 * rstd * w2 * _sigmoid_f32(z2)
        o3 = x3 * rstd * w3 * _sigmoid_f32(z3)
        _stg_v2(o_base + (Int64(hid) * 128 + c0) * 2, _f32x2_bf16x2(o0, o1), _f32x2_bf16x2(o2, o3))
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _rng_v4_entry(
    xb: Int64,
    zb: Int64,
    wb: Int64,
    ob: Int64,
    zst: Int64,
    eps: Float32,
    th: Int32,
    st: cuda.CUstream,
    HV: cutlass.Constexpr[int],
    WPB: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
):
    _rng_v4_kernel(xb, zb, wb, ob, zst, eps, th, HV, WPB, PDL).launch(
        grid=((th + WPB - 1) // WPB, 1, 1), block=(WPB * 32, 1, 1), stream=st, use_pdl=PDL
    )


if __name__ == "__main__":
    DEV = "cuda"
    T_TOK, HV, D, Z_ST, NL = 384, 48, 128, 16480, 36
    g = torch.Generator(device=DEV).manual_seed(111)
    xs = [
        torch.randn((T_TOK * HV, D), generator=g, device=DEV, dtype=torch.bfloat16) * 0.5
        for _ in range(NL)
    ]
    proj = [
        torch.randn((T_TOK, Z_ST), generator=g, device=DEV, dtype=torch.bfloat16) * 0.5
        for _ in range(NL)
    ]
    zs = [p[:, 10240 : 10240 + HV * D].view(T_TOK, HV, D) for p in proj]
    ws = [
        torch.ones((D,), device=DEV, dtype=torch.bfloat16)
        + 0.1 * torch.randn((D,), generator=g, device=DEV, dtype=torch.bfloat16)
        for _ in range(NL)
    ]
    outs = [torch.empty((T_TOK * HV, D), device=DEV, dtype=torch.bfloat16) for _ in range(NL)]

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

    ref = rms_norm_gated_token_major(
        xs[0], zs[0], weight=ws[0], eps=1e-6, fp8_scale=None, gate_activation="sigmoid", pdl=True
    )
    t_ref = time_36(
        lambda: [
            rms_norm_gated_token_major(
                xs[i],
                zs[i],
                weight=ws[i],
                eps=1e-6,
                fp8_scale=None,
                gate_activation="sigmoid",
                pdl=True,
            )
            for i in range(NL)
        ]
    )
    print(
        "[rng_v4]",
        json.dumps(
            {"cfg": "REF_triton_36L", "ms36": round(t_ref / 1e3, 4), "us_L": round(t_ref / 36, 3)}
        ),
        flush=True,
    )

    for wpb in (4, 8, 12, 16, 24, 32):
        st0 = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        fn = cute.compile(
            _rng_v4_entry,
            *([Int64(1 << 20)] * 5),
            Float32(1e-6),
            Int32(T_TOK * HV),
            st0,
            HV,
            wpb,
            True,
            options="--enable-tvm-ffi",
        )

        def run_one(i, fn=fn):
            st = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            fn(
                xs[i].data_ptr(),
                zs[i].data_ptr(),
                ws[i].data_ptr(),
                outs[i].data_ptr(),
                zs[i].stride(0),
                1e-6,
                T_TOK * HV,
                st,
            )

        run_one(0)
        torch.cuda.synchronize()
        md = float((outs[0] - ref).abs().max().item())
        bm = int((outs[0].view(torch.int16) != ref.view(torch.int16)).sum().item())
        t_v = time_36(lambda: [run_one(i) for i in range(NL)])
        print(
            "[rng_v4]",
            json.dumps(
                {
                    "cfg": f"v4_wpb{wpb}",
                    "ms36": round(t_v / 1e3, 4),
                    "us_L": round(t_v / 36, 3),
                    "delta_ms36": round((t_v - t_ref) / 1e3, 4),
                    "md": round(md, 6),
                    "bm": bm,
                }
            ),
            flush=True,
        )
