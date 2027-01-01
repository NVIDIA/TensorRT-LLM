# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Track 3: Pure SM103 CuTe DSL 4-GPU Fused NVLink-5 AllReduce + Residual + Zero-Centred RMSNorm + NVFP4 Quantize.

Supports BOTH hardware NVLink-5 collective transports on 4x GB300 (SM103) up to B=512 (deadlock-free
persistent CTA grid capped at MAX_CTAS=128 <= 152 SMs on GB300):
  1. `Step5Tp4LamportArRmsNormFp4Cute`:
     One-shot 3-slot Lamport P2P IPC (exact FP32-wire and 2x-lighter BF16-wire->FP32-acc)
     fused with FP32 Residual Add + Zero-Centred RMSNorm + SM103 hardware `cvt.rn.satfinite.e2m1x2.f32`
     NVFP4 quantization (linear and 128x4 swizzled UE4M3 block scales with 4-byte vectorized SF stores,
     optional BF16 output, optional FP4 output for honest 2-kernel baseline comparison).
  2. `Step5Tp4MultimemArRmsNormFp4Cute`:
     Hardware NVLS / NVSwitch-5 SHARP in-switch multicast reduction (`multimem.ld_reduce.relaxed.sys.global.add`
     in both `v4.f32` and `v4.bf16x2.acc::f32` modes) with 128B-padded (zero false-sharing) per-CTA
     release/acquire barriers and 3-slot rotation, fused with Residual + RMSNorm + NVFP4 quantization.
  3. `Step5Tp4GpuBarrierCute`:
     Tiny 1-CTA NVLink-5 GPU-side barrier (touches 16B in `sig_pad`) for skew-free Cold-L2 collective timing.

All kernel classes comply with TRT-LLM profiler naming via
`set_name_prefix(..., remove_cutlass_symbol=True, keep_mangled_name=False)`
and are 100% CUDA-Graph capture & mutated-replay safe (device-side slot/epoch counters, device-side `global_scale`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

WORLD = 4
HIDDEN = 4096
SLOTS = 3
MAX_CTAS = (
    128  # <= 152 SMs on GB300 -> 100% guaranteed co-resident across all 4 GPUs (deadlock-free!)
)
MAX_ROWS = 512  # supports decode B=1..128 AND medium/large batch B=256..512!
SIG_STRIDE_B = 64  # 2 full 32B GPU L2 sectors per CTA -> ZERO false sharing & 129*64=8256B <= 9216B signal_pad!
_SPIN_LIMIT = 1 << 27
_NEG_ZERO_F32 = -2147483648  # 0x80000000
_NEG_ZERO_BF16X2 = -2147450880  # 0x80008000


def _asm(res, operands, text, constraints, loc, ip):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _struct(n, ty):
    return llvm.StructType.get_literal([ty] * n)


def _unpack(res, n, cls, ty, loc, ip):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


# --------------------------------------------------------------------------------------
# Inline PTX Primitives (Memory, Barriers, NVLS Multimem, FP4/E4M3 SM103 Hardware Casts)
# --------------------------------------------------------------------------------------
@dsl_user_op
def _ld_b32_volatile(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [_v(addr, loc, ip)], "ld.volatile.global.b32 $0, [$1];", "=r,l", loc, ip)
    )


@dsl_user_op
def _st_b32_volatile(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.volatile.global.b32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def _ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(addr, loc, ip)], "ld.global.f32 $0, [$1];", "=f,l", loc, ip))


@dsl_user_op
def _ldg_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ldg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.f32()),
        [_v(addr, loc, ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
    )
    return _unpack(res, 4, Float32, T.f32(), loc, ip)


@dsl_user_op
def _stg_u32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [_v(addr, loc, ip), _v(val, loc, ip)], "st.global.b32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def _stg_v4_u32(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip), _v(c, loc, ip), _v(d, loc, ip)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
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
    )


@dsl_user_op
def _st_v4_wt_u32(
    addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip), _v(c, loc, ip), _v(d, loc, ip)],
        "st.global.wt.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _st_v4_wt_f32(
    addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip), _v(c, loc, ip), _v(d, loc, ip)],
        "st.global.wt.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        loc,
        ip,
    )


@dsl_user_op
def _b32_to_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(x, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip))


@dsl_user_op
def _sanitize_f32_bits(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(x, loc, ip)],
            "{ .reg .b32 b; .reg .pred p; mov.b32 b, $1; setp.eq.u32 p, b, 0x80000000; selp.b32 $0, 0, b, p; }",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sanitize_bf16x2(w: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(w, loc, ip)],
            "{ .reg .b32 lo, hi; .reg .pred pl, ph; "
            "and.b32 lo, $1, 0xFFFF; setp.eq.u32 pl, lo, 0x8000; selp.b32 lo, 0, lo, pl; "
            "and.b32 hi, $1, 0xFFFF0000; setp.eq.u32 ph, hi, 0x80000000; selp.b32 hi, 0, hi, ph; "
            "or.b32 $0, lo, hi; }",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf16x2_to_f32x2(w: Int32, *, loc=None, ip=None):
    res = _asm(
        _struct(2, T.f32()),
        [_v(w, loc, ip)],
        "{ .reg .b16 l, h; mov.b32 {l, h}, $2; cvt.f32.bf16 $0, l; cvt.f32.bf16 $1, h; }",
        "=f,=f,r",
        loc,
        ip,
    )
    return _unpack(res, 2, Float32, T.f32(), loc, ip)


@dsl_user_op
def _f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(lo, loc, ip), _v(hi, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _rsqrt_exact_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(x, loc, ip)],
            "{ .reg .f32 s; sqrt.rn.f32 s, $1; div.rn.f32 $0, 0f3f800000, s; }",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _rcp_approx_ftz(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(x, loc, ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _abs_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(x, loc, ip)], "abs.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_v(a, loc, ip), _v(b, loc, ip)], "max.f32 $0, $1, $2;", "=f,f,f", loc, ip)
    )


@dsl_user_op
def _f32_to_e4m3_byte_and_f32(val: Float32, *, loc=None, ip=None):
    """Convert non-negative FP32 -> (saturating E4M3FN byte in u32, exact FP32 value of that E4M3FN)."""
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [_v(val, loc, ip)],
        "{ .reg .b16 e2; .reg .b32 h2; .reg .b16 h0, h1; "
        "cvt.rn.satfinite.e4m3x2.f32 e2, $2, $2; "
        "cvt.u32.u16 $0, e2; "
        "and.b32 $0, $0, 0xFF; "
        "cvt.rn.f16x2.e4m3x2 h2, e2; "
        "mov.b32 {h0, h1}, h2; "
        "cvt.f32.f16 $1, h0; }",
        "=r,=f,f",
        loc,
        ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _f32x8_to_e2m1x8_u32(
    f0: Float32,
    f1: Float32,
    f2: Float32,
    f3: Float32,
    f4: Float32,
    f5: Float32,
    f6: Float32,
    f7: Float32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """SM103 hardware FP4 quantization: 8 FP32 -> 8 packed E2M1 nibbles in 1 u32 (4 instructions!)."""
    return Int32(
        _asm(
            T.i32(),
            [_v(x, loc, ip) for x in (f0, f1, f2, f3, f4, f5, f6, f7)],
            "{ .reg .b8 b0, b1, b2, b3; "
            "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; "
            "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; "
            "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5; "
            "cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7; "
            "mov.b32 $0, {b0, b1, b2, b3}; }",
            "=r,f,f,f,f,f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _fence_sys(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.acq_rel.sys;", "", loc, ip)


@dsl_user_op
def _st_release_sys_u32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.release.sys.global.u32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def _poll3_flags_ge(
    f0: Int64, f1: Int64, f2: Int64, target: Int32, *, tag: str = "FGE", loc=None, ip=None
) -> None:
    lbl = f"S5_POLL_FGE_{tag}"
    text = (
        "{\n.reg .u32 v0, v1, v2, sp;\n.reg .pred p0, p1, p2, pt;\nmov.u32 sp, 0;\n"
        f"{lbl}:\n"
        "ld.acquire.sys.global.u32 v0, [$0];\n"
        "ld.acquire.sys.global.u32 v1, [$1];\n"
        "ld.acquire.sys.global.u32 v2, [$2];\n"
        "setp.lt.s32 p0, v0, $3;\n"
        "setp.lt.s32 p1, v1, $3;\n"
        "setp.lt.s32 p2, v2, $3;\n"
        "or.pred p0, p0, p1;\n"
        "or.pred p0, p0, p2;\n"
        f"@!p0 bra {lbl}_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        f"bra {lbl};\n{lbl}_DONE:\n}}\n"
    )
    _asm(
        None,
        [_v(f0, loc, ip), _v(f1, loc, ip), _v(f2, loc, ip), _v(target, loc, ip)],
        text,
        "l,l,l,r",
        loc,
        ip,
    )


@dsl_user_op
def _poll3_f32(a0: Int64, a1: Int64, a2: Int64, *, tag: str = "F32", loc=None, ip=None):
    lbl = f"S5_P3F_{tag}"
    loads = "".join(
        f"ld.volatile.global.v4.b32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, [${12 + i}];\n"
        for i in range(3)
    )
    checks = []
    for g in range(3):
        w0 = 4 * g
        checks.append(f"setp.eq.u32 p{g}, ${w0}, 0x80000000;\n")
        for off in range(1, 4):
            checks.append(f"setp.eq.or.u32 p{g}, ${w0 + off}, 0x80000000, p{g};\n")
    checks.append("or.pred p0, p0, p1;\nor.pred p0, p0, p2;\n")
    text = (
        "{\n.reg .pred p0, p1, p2, pt;\n.reg .u32 sp;\nmov.u32 sp, 0;\n"
        f"{lbl}:\n" + loads + "".join(checks) + f"@!p0 bra {lbl}_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        f"bra {lbl};\n{lbl}_DONE:\n}}\n"
    )
    res = _asm(
        _struct(12, T.i32()),
        [_v(a0, loc, ip), _v(a1, loc, ip), _v(a2, loc, ip)],
        text,
        ",".join(["=r"] * 12 + ["l"] * 3),
        loc,
        ip,
    )
    return _unpack(res, 12, Int32, T.i32(), loc, ip)


@dsl_user_op
def _poll3_bf16(a0: Int64, a1: Int64, a2: Int64, *, tag: str = "BF16", loc=None, ip=None):
    lbl = f"S5_P3B_{tag}"
    loads = "".join(
        f"ld.volatile.global.v4.b32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, [${12 + i}];\n"
        for i in range(3)
    )
    checks = []
    for g in range(3):
        w0 = 4 * g
        checks.append(f"and.b32 t, ${w0}, 0xFFFF0000;\nsetp.eq.u32 p{g}, t, 0x80000000;\n")
        for off in range(1, 4):
            checks.append(
                f"and.b32 t, ${w0 + off}, 0xFFFF0000;\nsetp.eq.or.u32 p{g}, t, 0x80000000, p{g};\n"
            )
    checks.append("or.pred p0, p0, p1;\nor.pred p0, p0, p2;\n")
    text = (
        "{\n.reg .pred p0, p1, p2, pt;\n.reg .b32 t;\n.reg .u32 sp;\nmov.u32 sp, 0;\n"
        f"{lbl}:\n" + loads + "".join(checks) + f"@!p0 bra {lbl}_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        f"bra {lbl};\n{lbl}_DONE:\n}}\n"
    )
    res = _asm(
        _struct(12, T.i32()),
        [_v(a0, loc, ip), _v(a1, loc, ip), _v(a2, loc, ip)],
        text,
        ",".join(["=r"] * 12 + ["l"] * 3),
        loc,
        ip,
    )
    return _unpack(res, 12, Int32, T.i32(), loc, ip)


@dsl_user_op
def _multimem_ld_reduce_add_v4_f32(mc_addr: Int64, *, loc=None, ip=None):
    """Hardware NVLS / NVSwitch-5 SHARP in-switch 4-GPU FP32 reduction!"""
    res = _asm(
        _struct(4, T.f32()),
        [_v(mc_addr, loc, ip)],
        "multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc,
        ip,
    )
    return _unpack(res, 4, Float32, T.f32(), loc, ip)


@dsl_user_op
def _multimem_ld_reduce_add_v4_bf16x2_f32acc(mc_addr: Int64, *, loc=None, ip=None):
    """Hardware NVLS / NVSwitch-5 SHARP in-switch 4-GPU BF16x2 reduction with FP32 accumulator!"""
    res = _asm(
        _struct(4, T.i32()),
        [_v(mc_addr, loc, ip)],
        "multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2.acc::f32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@cute.jit
def _warp_sum_f32(x: Float32) -> Float32:
    x = x + cute.arch.shuffle_sync_bfly(x, 16)
    x = x + cute.arch.shuffle_sync_bfly(x, 8)
    x = x + cute.arch.shuffle_sync_bfly(x, 4)
    x = x + cute.arch.shuffle_sync_bfly(x, 2)
    x = x + cute.arch.shuffle_sync_bfly(x, 1)
    return x


def _peers_of(rank: int) -> tuple[int, int, int]:
    return tuple(p for p in range(WORLD) if p != rank)


@cute.jit
def _rmsnorm_and_nvfp4_epilogue(
    row: Int32,
    tid: Int32,
    warp: Int32,
    lane: Int32,
    s_sums,
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
    s4: Float32,
    s5: Float32,
    s6: Float32,
    s7: Float32,
    res_base: Int64,
    w_base: Int64,
    gs_ptr: Int64,
    out_bf16_base: Int64,
    out_fp4_base: Int64,
    out_sf_base: Int64,
    eps: Float32,
    write_bf16: cutlass.Constexpr,
    write_fp4: cutlass.Constexpr,
    is_swizzled: cutlass.Constexpr,
    preloaded=None,
):
    """512-thread (16-warp) fused Residual + Zero-Centred RMSNorm + Hardware SM103 NVFP4 Quantize.

    Every thread owns 8 contiguous elements; adjacent lanes `(lane, lane ^ 1)` form one 16-element NVFP4 block,
    and 4 adjacent blocks `(lane & 7) == 0` pack 4 E4M3 scale bytes into a single aligned 32-bit store!
    Callers may supply the two residual and two weight vectors.
    """
    e0 = Int64(tid) * 8
    r_row = res_base + Int64(row) * Int64(HIDDEN * 4)
    if const_expr(preloaded is None):
        r0, r1, r2, r3 = _ldg_v4_f32(r_row + e0 * 4)
        r4, r5, r6, r7 = _ldg_v4_f32(r_row + (e0 + 4) * 4)
    else:
        r0, r1, r2, r3 = preloaded[0]
        r4, r5, r6, r7 = preloaded[1]

    h0, h1, h2, h3 = r0 + s0, r1 + s1, r2 + s2, r3 + s3
    h4, h5, h6, h7 = r4 + s4, r5 + s5, r6 + s6, r7 + s7
    _stg_v4_f32(r_row + e0 * 4, h0, h1, h2, h3)
    _stg_v4_f32(r_row + (e0 + 4) * 4, h4, h5, h6, h7)

    ssq = _warp_sum_f32(
        h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3 + h4 * h4 + h5 * h5 + h6 * h6 + h7 * h7
    )
    if lane == Int32(0):
        s_sums[warp] = ssq
    cute.arch.sync_threads()

    tot = Float32(0.0)
    for wi in cutlass.range_constexpr(16):
        tot = tot + s_sums[wi]
    rstd = _rsqrt_exact_f32(tot * Float32(1.0 / HIDDEN) + eps)

    if const_expr(preloaded is None):
        w0, w1, w2, w3 = _ldg_v4_f32(w_base + e0 * 4)
        w4, w5, w6, w7 = _ldg_v4_f32(w_base + (e0 + 4) * 4)
    else:
        w0, w1, w2, w3 = preloaded[2]
        w4, w5, w6, w7 = preloaded[3]
    one = Float32(1.0)
    y0 = h0 * rstd * (one + w0)
    y1 = h1 * rstd * (one + w1)
    y2 = h2 * rstd * (one + w2)
    y3 = h3 * rstd * (one + w3)
    y4 = h4 * rstd * (one + w4)
    y5 = h5 * rstd * (one + w5)
    y6 = h6 * rstd * (one + w6)
    y7 = h7 * rstd * (one + w7)

    # Round to BF16 to match `triton_add_zero_centred_rmsnorm -> trtllm::fp4_quantize` bit-for-bit!
    b01 = _f32x2_to_bf16x2(y0, y1)
    b23 = _f32x2_to_bf16x2(y2, y3)
    b45 = _f32x2_to_bf16x2(y4, y5)
    b67 = _f32x2_to_bf16x2(y6, y7)
    if const_expr(write_bf16):
        o_b = out_bf16_base + Int64(row) * Int64(HIDDEN * 2) + e0 * 2
        _stg_v4_u32(o_b, b01, b23, b45, b67)

    if const_expr(write_fp4):
        q0, q1 = _bf16x2_to_f32x2(b01)
        q2, q3 = _bf16x2_to_f32x2(b23)
        q4, q5 = _bf16x2_to_f32x2(b45)
        q6, q7 = _bf16x2_to_f32x2(b67)

        # 16-element NVFP4 block max across adjacent pair (lane, lane ^ 1) -> 1 shuffle!
        m01 = _max_f32(_abs_f32(q0), _abs_f32(q1))
        m23 = _max_f32(_abs_f32(q2), _abs_f32(q3))
        m45 = _max_f32(_abs_f32(q4), _abs_f32(q5))
        m67 = _max_f32(_abs_f32(q6), _abs_f32(q7))
        lmax = _max_f32(_max_f32(m01, m23), _max_f32(m45, m67))
        vecmax = _max_f32(lmax, cute.arch.shuffle_sync_bfly(lmax, 1))

        # Exact TRT-LLM quantization.cuh:438-445 recipe (1-cycle SFU rcp.approx.ftz.f32 -> bit-identical SF & FP4!)
        gs = _ldg_f32(gs_ptr)
        sf_raw = gs * (vecmax * _rcp_approx_ftz(Float32(6.0)))
        sf_u8, sf_f32 = _f32_to_e4m3_byte_and_f32(sf_raw)
        out_scale = cutlass.select_(
            (vecmax > Float32(0.0)) & (sf_f32 > Float32(0.0)),
            _rcp_approx_ftz(sf_f32 * _rcp_approx_ftz(gs)),
            Float32(0.0),
        )

        packed_u32 = _f32x8_to_e2m1x8_u32(
            q0 * out_scale,
            q1 * out_scale,
            q2 * out_scale,
            q3 * out_scale,
            q4 * out_scale,
            q5 * out_scale,
            q6 * out_scale,
            q7 * out_scale,
        )
        fp4_addr = out_fp4_base + Int64(row) * Int64(HIDDEN // 2) + Int64(tid) * 4
        _stg_u32(fp4_addr, packed_u32)

        # Pack 4 consecutive E4M3 scale bytes (blocks c, c+1, c+2, c+3) via 2 shuffles -> 1 aligned u32 store!
        # In BOTH linear AND 128x4 swizzled layouts, blocks c..c+3 (for c % 4 == 0) are 4 contiguous bytes!
        sf_p2 = cute.arch.shuffle_sync_bfly(sf_u8, 2)
        pair_u16 = sf_u8 | (sf_p2 << Int32(8))
        pair_p4 = cute.arch.shuffle_sync_bfly(pair_u16, 4)
        quad_u32 = pair_u16 | (pair_p4 << Int32(16))
        if (lane & Int32(7)) == Int32(0):
            c = tid >> 1  # multiple of 4 in 0..252
            if const_expr(is_swizzled):
                r = row
                idx = (
                    Int64(c >> 2) * Int64(512)
                    + Int64(r & Int32(31)) * Int64(16)
                    + Int64((r & Int32(127)) >> 5) * Int64(4)
                    + Int64(r >> 7) * Int64(128 * 256)
                )
                _stg_u32(out_sf_base + idx, quad_u32)
            else:
                _stg_u32(out_sf_base + Int64(row) * Int64(256) + Int64(c), quad_u32)


# ======================================================================================
# Kernel 1: 4-GPU One-Shot Lamport NVLink-5 IPC AR + Residual + RMSNorm + NVFP4 Quantize
# ======================================================================================
class Step5Tp4LamportArRmsNormFp4Cute:
    """Single-launch deadlock-free 4-GPU Lamport IPC AR + Residual + Zero-Centred RMSNorm + NVFP4 Quantize."""

    def __init__(
        self,
        rank: int,
        wire_bf16: bool = True,
        with_shared: bool = False,
        write_bf16: bool = True,
        write_fp4: bool = True,
        is_swizzled: bool = True,
    ):
        assert not (wire_bf16 and with_shared), (
            "wire_bf16 requires no shared_bf16 (use FP32-wire when fusing shared)"
        )
        self.rank = rank
        self.peers = _peers_of(rank)
        self.wire_bf16 = bool(wire_bf16)
        self.with_shared = bool(with_shared)
        self.write_bf16 = bool(write_bf16)
        self.write_fp4 = bool(write_fp4)
        self.is_swizzled = bool(is_swizzled)

    @cute.jit
    def __call__(
        self,
        part_base: Int64,
        shared_base: Int64,
        res_base: Int64,
        w_base: Int64,
        gs_ptr: Int64,
        out_bf16_base: Int64,
        out_fp4_base: Int64,
        out_sf_base: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        rows: Int32,
        grid_x: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            warp_sums: cute.struct.MemRange[Float32, 16]

        self.shared_storage = SharedStorage
        self.kernel(
            part_base,
            shared_base,
            res_base,
            w_base,
            gs_ptr,
            out_bf16_base,
            out_fp4_base,
            out_sf_base,
            buf_local,
            buf_p0,
            buf_p1,
            buf_p2,
            state_ptr,
            rows,
            grid_x,
            slot_bytes,
            rank_bytes,
            eps,
        ).launch(grid=[grid_x, 1, 1], block=[512, 1, 1], stream=stream)

    @cute.jit
    def run_tvm_ffi(
        self,
        _dev_anchor: cute.Tensor,
        part_base: Int64,
        shared_base: Int64,
        res_base: Int64,
        w_base: Int64,
        gs_ptr: Int64,
        out_bf16_base: Int64,
        out_fp4_base: Int64,
        out_sf_base: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        rows: Int32,
        grid_x: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ):
        self(
            part_base,
            shared_base,
            res_base,
            w_base,
            gs_ptr,
            out_bf16_base,
            out_fp4_base,
            out_sf_base,
            buf_local,
            buf_p0,
            buf_p1,
            buf_p2,
            state_ptr,
            rows,
            grid_x,
            slot_bytes,
            rank_bytes,
            eps,
            stream,
        )

    @cute.kernel
    def kernel(
        self,
        part_base: Int64,
        shared_base: Int64,
        res_base: Int64,
        w_base: Int64,
        gs_ptr: Int64,
        out_bf16_base: Int64,
        out_fp4_base: Int64,
        out_sf_base: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        rows: Int32,
        grid_x: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        s_sums = cute.make_tensor(storage.warp_sums.data_ptr(), cute.make_layout((16,)))

        p0, p1, p2 = self.peers
        e0 = Int64(tid) * 8

        # Phase 1: push ALL rows owned by this CTA upfront to maximize NVLink-5 pipelining.
        # Per-row slot counter `state[row]` guarantees sentinel safety under arbitrary variable
        # batch sizes across consecutive calls and CUDA graph captures.
        row_p = bid
        while row_p < rows:
            slot_p = _ld_b32_volatile(state_ptr + Int64(row_p) * 4)
            my_rank_off = Int64(slot_p) * slot_bytes + Int64(self.rank) * rank_bytes
            in_off_b = Int64(row_p) * Int64(HIDDEN * 2) + e0 * 2
            pw0, pw1, pw2, pw3 = _ldg_v4_u32(part_base + in_off_b)
            if const_expr(self.wire_bf16):
                sw0 = _sanitize_bf16x2(pw0)
                sw1 = _sanitize_bf16x2(pw1)
                sw2 = _sanitize_bf16x2(pw2)
                sw3 = _sanitize_bf16x2(pw3)
                msg_off = my_rank_off + in_off_b
                _st_v4_wt_u32(buf_p0 + msg_off, sw0, sw1, sw2, sw3)
                _st_v4_wt_u32(buf_p1 + msg_off, sw0, sw1, sw2, sw3)
                _st_v4_wt_u32(buf_p2 + msg_off, sw0, sw1, sw2, sw3)
            else:
                v0, v1 = _bf16x2_to_f32x2(pw0)
                v2, v3 = _bf16x2_to_f32x2(pw1)
                v4, v5 = _bf16x2_to_f32x2(pw2)
                v6, v7 = _bf16x2_to_f32x2(pw3)
                if const_expr(self.with_shared):
                    sw0, sw1, sw2, sw3 = _ldg_v4_u32(shared_base + in_off_b)
                    sh0, sh1 = _bf16x2_to_f32x2(sw0)
                    sh2, sh3 = _bf16x2_to_f32x2(sw1)
                    sh4, sh5 = _bf16x2_to_f32x2(sw2)
                    sh6, sh7 = _bf16x2_to_f32x2(sw3)
                    v0, v1, v2, v3 = v0 + sh0, v1 + sh1, v2 + sh2, v3 + sh3
                    v4, v5, v6, v7 = v4 + sh4, v5 + sh5, v6 + sh6, v7 + sh7
                f_off0 = Int64(row_p) * Int64(HIDDEN * 4) + e0 * 4
                f_off1 = f_off0 + Int64(16)
                u0, u1 = _sanitize_f32_bits(v0), _sanitize_f32_bits(v1)
                u2, u3 = _sanitize_f32_bits(v2), _sanitize_f32_bits(v3)
                u4, u5 = _sanitize_f32_bits(v4), _sanitize_f32_bits(v5)
                u6, u7 = _sanitize_f32_bits(v6), _sanitize_f32_bits(v7)
                _st_v4_wt_u32(buf_p0 + my_rank_off + f_off0, u0, u1, u2, u3)
                _st_v4_wt_u32(buf_p0 + my_rank_off + f_off1, u4, u5, u6, u7)
                _st_v4_wt_u32(buf_p1 + my_rank_off + f_off0, u0, u1, u2, u3)
                _st_v4_wt_u32(buf_p1 + my_rank_off + f_off1, u4, u5, u6, u7)
                _st_v4_wt_u32(buf_p2 + my_rank_off + f_off0, u0, u1, u2, u3)
                _st_v4_wt_u32(buf_p2 + my_rank_off + f_off1, u4, u5, u6, u7)
            row_p = row_p + grid_x

        cute.arch.sync_threads()

        # Phase 2: poll, accumulate in EXACT FP32, clear (slot-1) sentinel, and run RMSNorm+NVFP4 epilogue!
        row = bid
        while row < rows:
            ctr_addr = state_ptr + Int64(row) * 4
            slot = _ld_b32_volatile(ctr_addr)
            slot_off = Int64(slot) * slot_bytes
            clr_slot = (slot + Int32(SLOTS - 1)) % Int32(SLOTS)
            clr_off = Int64(clr_slot) * slot_bytes
            r0_off = slot_off + Int64(p0) * rank_bytes
            r1_off = slot_off + Int64(p1) * rank_bytes
            r2_off = slot_off + Int64(p2) * rank_bytes
            c0_off = clr_off + Int64(p0) * rank_bytes
            c1_off = clr_off + Int64(p1) * rank_bytes
            c2_off = clr_off + Int64(p2) * rank_bytes
            in_off_b = Int64(row) * Int64(HIDDEN * 2) + e0 * 2
            pw0, pw1, pw2, pw3 = _ldg_v4_u32(part_base + in_off_b)
            v0, v1 = _bf16x2_to_f32x2(pw0)
            v2, v3 = _bf16x2_to_f32x2(pw1)
            v4, v5 = _bf16x2_to_f32x2(pw2)
            v6, v7 = _bf16x2_to_f32x2(pw3)

            if const_expr(self.wire_bf16):
                (
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                    b2,
                    b3,
                    c0,
                    c1,
                    c2,
                    c3,
                ) = _poll3_bf16(
                    buf_local + r0_off + in_off_b,
                    buf_local + r1_off + in_off_b,
                    buf_local + r2_off + in_off_b,
                    tag="B16",
                )
                nz = Int32(_NEG_ZERO_BF16X2)
                _st_v4_wt_u32(buf_local + c0_off + in_off_b, nz, nz, nz, nz)
                _st_v4_wt_u32(buf_local + c1_off + in_off_b, nz, nz, nz, nz)
                _st_v4_wt_u32(buf_local + c2_off + in_off_b, nz, nz, nz, nz)

                a0f, a1f = _bf16x2_to_f32x2(a0)
                a2f, a3f = _bf16x2_to_f32x2(a1)
                a4f, a5f = _bf16x2_to_f32x2(a2)
                a6f, a7f = _bf16x2_to_f32x2(a3)
                b0f, b1f = _bf16x2_to_f32x2(b0)
                b2f, b3f = _bf16x2_to_f32x2(b1)
                b4f, b5f = _bf16x2_to_f32x2(b2)
                b6f, b7f = _bf16x2_to_f32x2(b3)
                c0f, c1f = _bf16x2_to_f32x2(c0)
                c2f, c3f = _bf16x2_to_f32x2(c1)
                c4f, c5f = _bf16x2_to_f32x2(c2)
                c6f, c7f = _bf16x2_to_f32x2(c3)
                s0 = v0 + a0f + b0f + c0f
                s1 = v1 + a1f + b1f + c1f
                s2 = v2 + a2f + b2f + c2f
                s3 = v3 + a3f + b3f + c3f
                s4 = v4 + a4f + b4f + c4f
                s5 = v5 + a5f + b5f + c5f
                s6 = v6 + a6f + b6f + c6f
                s7 = v7 + a7f + b7f + c7f
            else:
                if const_expr(self.with_shared):
                    sw0, sw1, sw2, sw3 = _ldg_v4_u32(shared_base + in_off_b)
                    sh0, sh1 = _bf16x2_to_f32x2(sw0)
                    sh2, sh3 = _bf16x2_to_f32x2(sw1)
                    sh4, sh5 = _bf16x2_to_f32x2(sw2)
                    sh6, sh7 = _bf16x2_to_f32x2(sw3)
                    v0, v1, v2, v3 = v0 + sh0, v1 + sh1, v2 + sh2, v3 + sh3
                    v4, v5, v6, v7 = v4 + sh4, v5 + sh5, v6 + sh6, v7 + sh7
                f_off0 = Int64(row) * Int64(HIDDEN * 4) + e0 * 4
                f_off1 = f_off0 + Int64(16)
                (
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                    b2,
                    b3,
                    c0,
                    c1,
                    c2,
                    c3,
                ) = _poll3_f32(
                    buf_local + r0_off + f_off0,
                    buf_local + r1_off + f_off0,
                    buf_local + r2_off + f_off0,
                    tag="F32A",
                )
                (
                    a4,
                    a5,
                    a6,
                    a7,
                    b4,
                    b5,
                    b6,
                    b7,
                    c4,
                    c5,
                    c6,
                    c7,
                ) = _poll3_f32(
                    buf_local + r0_off + f_off1,
                    buf_local + r1_off + f_off1,
                    buf_local + r2_off + f_off1,
                    tag="F32B",
                )
                nz = Int32(_NEG_ZERO_F32)
                _st_v4_wt_u32(buf_local + c0_off + f_off0, nz, nz, nz, nz)
                _st_v4_wt_u32(buf_local + c0_off + f_off1, nz, nz, nz, nz)
                _st_v4_wt_u32(buf_local + c1_off + f_off0, nz, nz, nz, nz)
                _st_v4_wt_u32(buf_local + c1_off + f_off1, nz, nz, nz, nz)
                _st_v4_wt_u32(buf_local + c2_off + f_off0, nz, nz, nz, nz)
                _st_v4_wt_u32(buf_local + c2_off + f_off1, nz, nz, nz, nz)

                s0 = v0 + _b32_to_f32(a0) + _b32_to_f32(b0) + _b32_to_f32(c0)
                s1 = v1 + _b32_to_f32(a1) + _b32_to_f32(b1) + _b32_to_f32(c1)
                s2 = v2 + _b32_to_f32(a2) + _b32_to_f32(b2) + _b32_to_f32(c2)
                s3 = v3 + _b32_to_f32(a3) + _b32_to_f32(b3) + _b32_to_f32(c3)
                s4 = v4 + _b32_to_f32(a4) + _b32_to_f32(b4) + _b32_to_f32(c4)
                s5 = v5 + _b32_to_f32(a5) + _b32_to_f32(b5) + _b32_to_f32(c5)
                s6 = v6 + _b32_to_f32(a6) + _b32_to_f32(b6) + _b32_to_f32(c6)
                s7 = v7 + _b32_to_f32(a7) + _b32_to_f32(b7) + _b32_to_f32(c7)

            _rmsnorm_and_nvfp4_epilogue(
                row,
                tid,
                warp,
                lane,
                s_sums,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                res_base,
                w_base,
                gs_ptr,
                out_bf16_base,
                out_fp4_base,
                out_sf_base,
                eps,
                self.write_bf16,
                self.write_fp4,
                self.is_swizzled,
            )
            # Advance this row's rotating slot counter after all threads finish reading `slot`.
            next_slot = slot + Int32(1)
            if next_slot >= Int32(SLOTS):
                next_slot = Int32(0)
            cute.arch.sync_threads()
            if tid == Int32(0):
                _st_b32_volatile(ctr_addr, next_slot)
            row = row + grid_x
            if row < rows:
                cute.arch.sync_threads()


Step5Tp4LamportArRmsNormFp4Cute.kernel.set_name_prefix(
    Step5Tp4LamportArRmsNormFp4Cute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ======================================================================================
# Kernel 1b: 4-GPU One-Shot Lamport NVLink-5 IPC MoE FP32 AR + Residual + RMSNorm (BF16 out)
# ======================================================================================
class Step5Tp4LamportMoeArRmsNormCute:
    """Single-launch 512-thread 4-GPU Lamport FP32-wire AR (+ optional shared) + Residual + RMSNorm.

    Pushes all 4096 elements per row upfront in Phase 1 (single NVLink RTT instead of two),
    accumulates in exact fixed rank order (0, 1, 2, 3) for bit-exact TP4 parity, and
    immediately re-arms the consumed local slot so it shares ``ipc_tp4`` with zero extra VRAM.
    """

    def __init__(self, rank: int, with_shared: bool = True):
        self.rank = int(rank)
        self.peers = _peers_of(self.rank)
        self.with_shared = bool(with_shared)

    @cute.jit
    def __call__(
        self,
        part_base: Int64,
        shared_base: Int64,
        res_base: Int64,
        w_base: Int64,
        out_bf16_base: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        rows: Int32,
        grid_x: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            warp_sums: cute.struct.MemRange[Float32, 16]

        self.shared_storage = SharedStorage
        self.kernel(
            part_base,
            shared_base,
            res_base,
            w_base,
            out_bf16_base,
            buf_local,
            buf_p0,
            buf_p1,
            buf_p2,
            state_ptr,
            rows,
            grid_x,
            slot_bytes,
            rank_bytes,
            eps,
        ).launch(grid=[grid_x, 1, 1], block=[512, 1, 1], stream=stream)

    @cute.jit
    def run_tvm_ffi(
        self,
        _dev_anchor: cute.Tensor,
        part_base: Int64,
        shared_base: Int64,
        res_base: Int64,
        w_base: Int64,
        out_bf16_base: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        rows: Int32,
        grid_x: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ):
        self(
            part_base,
            shared_base,
            res_base,
            w_base,
            out_bf16_base,
            buf_local,
            buf_p0,
            buf_p1,
            buf_p2,
            state_ptr,
            rows,
            grid_x,
            slot_bytes,
            rank_bytes,
            eps,
            stream,
        )

    @cute.kernel
    def kernel(
        self,
        part_base: Int64,
        shared_base: Int64,
        res_base: Int64,
        w_base: Int64,
        out_bf16_base: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        rows: Int32,
        grid_x: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        s_sums = cute.make_tensor(storage.warp_sums.data_ptr(), cute.make_layout((16,)))

        p0, p1, p2 = self.peers
        e0 = Int64(tid) * 8

        # Phase 1: push all rows owned by this CTA upfront (1 full pass across 512 threads = 4096 dims)
        row_p = bid
        while row_p < rows:
            slot_p = _ld_b32_volatile(state_ptr + Int64(row_p) * 4)
            my_rank_off = Int64(slot_p) * slot_bytes + Int64(self.rank) * rank_bytes
            in_off_b = Int64(row_p) * Int64(HIDDEN * 2) + e0 * 2
            pw0, pw1, pw2, pw3 = _ldg_v4_u32(part_base + in_off_b)
            v0, v1 = _bf16x2_to_f32x2(pw0)
            v2, v3 = _bf16x2_to_f32x2(pw1)
            v4, v5 = _bf16x2_to_f32x2(pw2)
            v6, v7 = _bf16x2_to_f32x2(pw3)
            if const_expr(self.with_shared):
                sw0, sw1, sw2, sw3 = _ldg_v4_u32(shared_base + in_off_b)
                sh0, sh1 = _bf16x2_to_f32x2(sw0)
                sh2, sh3 = _bf16x2_to_f32x2(sw1)
                sh4, sh5 = _bf16x2_to_f32x2(sw2)
                sh6, sh7 = _bf16x2_to_f32x2(sw3)
                v0, v1, v2, v3 = v0 + sh0, v1 + sh1, v2 + sh2, v3 + sh3
                v4, v5, v6, v7 = v4 + sh4, v5 + sh5, v6 + sh6, v7 + sh7
            f_off0 = Int64(row_p) * Int64(HIDDEN * 4) + e0 * 4
            f_off1 = f_off0 + Int64(16)
            u0, u1 = _sanitize_f32_bits(v0), _sanitize_f32_bits(v1)
            u2, u3 = _sanitize_f32_bits(v2), _sanitize_f32_bits(v3)
            u4, u5 = _sanitize_f32_bits(v4), _sanitize_f32_bits(v5)
            u6, u7 = _sanitize_f32_bits(v6), _sanitize_f32_bits(v7)
            _st_v4_wt_u32(buf_p0 + my_rank_off + f_off0, u0, u1, u2, u3)
            _st_v4_wt_u32(buf_p0 + my_rank_off + f_off1, u4, u5, u6, u7)
            _st_v4_wt_u32(buf_p1 + my_rank_off + f_off0, u0, u1, u2, u3)
            _st_v4_wt_u32(buf_p1 + my_rank_off + f_off1, u4, u5, u6, u7)
            _st_v4_wt_u32(buf_p2 + my_rank_off + f_off0, u0, u1, u2, u3)
            _st_v4_wt_u32(buf_p2 + my_rank_off + f_off1, u4, u5, u6, u7)
            row_p = row_p + grid_x

        cute.arch.sync_threads()

        # Phase 2: poll, immediately re-arm consumed slot, exact rank-ordered FP32 sum + RMSNorm
        nz = Int32(_NEG_ZERO_F32)
        row = bid
        while row < rows:
            ctr_addr = state_ptr + Int64(row) * 4
            slot = _ld_b32_volatile(ctr_addr)
            slot_off = Int64(slot) * slot_bytes
            r0_off = slot_off + Int64(p0) * rank_bytes
            r1_off = slot_off + Int64(p1) * rank_bytes
            r2_off = slot_off + Int64(p2) * rank_bytes

            in_off_b = Int64(row) * Int64(HIDDEN * 2) + e0 * 2
            pw0, pw1, pw2, pw3 = _ldg_v4_u32(part_base + in_off_b)
            v0, v1 = _bf16x2_to_f32x2(pw0)
            v2, v3 = _bf16x2_to_f32x2(pw1)
            v4, v5 = _bf16x2_to_f32x2(pw2)
            v6, v7 = _bf16x2_to_f32x2(pw3)
            if const_expr(self.with_shared):
                sw0, sw1, sw2, sw3 = _ldg_v4_u32(shared_base + in_off_b)
                sh0, sh1 = _bf16x2_to_f32x2(sw0)
                sh2, sh3 = _bf16x2_to_f32x2(sw1)
                sh4, sh5 = _bf16x2_to_f32x2(sw2)
                sh6, sh7 = _bf16x2_to_f32x2(sw3)
                v0, v1, v2, v3 = v0 + sh0, v1 + sh1, v2 + sh2, v3 + sh3
                v4, v5, v6, v7 = v4 + sh4, v5 + sh5, v6 + sh6, v7 + sh7

            f_off0 = Int64(row) * Int64(HIDDEN * 4) + e0 * 4
            f_off1 = f_off0 + Int64(16)
            la0_0 = buf_local + r0_off + f_off0
            la1_0 = buf_local + r1_off + f_off0
            la2_0 = buf_local + r2_off + f_off0
            la0_1 = buf_local + r0_off + f_off1
            la1_1 = buf_local + r1_off + f_off1
            la2_1 = buf_local + r2_off + f_off1

            a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3 = _poll3_f32(
                la0_0, la1_0, la2_0, tag="MOEA"
            )
            a4, a5, a6, a7, b4, b5, b6, b7, c4, c5, c6, c7 = _poll3_f32(
                la0_1, la1_1, la2_1, tag="MOEB"
            )
            _st_v4_wt_u32(la0_0, nz, nz, nz, nz)
            _st_v4_wt_u32(la0_1, nz, nz, nz, nz)
            _st_v4_wt_u32(la1_0, nz, nz, nz, nz)
            _st_v4_wt_u32(la1_1, nz, nz, nz, nz)
            _st_v4_wt_u32(la2_0, nz, nz, nz, nz)
            _st_v4_wt_u32(la2_1, nz, nz, nz, nz)

            fa0, fa1, fa2, fa3 = _b32_to_f32(a0), _b32_to_f32(a1), _b32_to_f32(a2), _b32_to_f32(a3)
            fa4, fa5, fa6, fa7 = _b32_to_f32(a4), _b32_to_f32(a5), _b32_to_f32(a6), _b32_to_f32(a7)
            fb0, fb1, fb2, fb3 = _b32_to_f32(b0), _b32_to_f32(b1), _b32_to_f32(b2), _b32_to_f32(b3)
            fb4, fb5, fb6, fb7 = _b32_to_f32(b4), _b32_to_f32(b5), _b32_to_f32(b6), _b32_to_f32(b7)
            fc0, fc1, fc2, fc3 = _b32_to_f32(c0), _b32_to_f32(c1), _b32_to_f32(c2), _b32_to_f32(c3)
            fc4, fc5, fc6, fc7 = _b32_to_f32(c4), _b32_to_f32(c5), _b32_to_f32(c6), _b32_to_f32(c7)

            # Strict left-to-right rank order (((r0 + r1) + r2) + r3) for bit-exact TP4 parity.
            if const_expr(self.rank == 0):
                s0 = ((v0 + fa0) + fb0) + fc0
                s1 = ((v1 + fa1) + fb1) + fc1
                s2 = ((v2 + fa2) + fb2) + fc2
                s3 = ((v3 + fa3) + fb3) + fc3
                s4 = ((v4 + fa4) + fb4) + fc4
                s5 = ((v5 + fa5) + fb5) + fc5
                s6 = ((v6 + fa6) + fb6) + fc6
                s7 = ((v7 + fa7) + fb7) + fc7
            elif const_expr(self.rank == 1):
                s0 = ((fa0 + v0) + fb0) + fc0
                s1 = ((fa1 + v1) + fb1) + fc1
                s2 = ((fa2 + v2) + fb2) + fc2
                s3 = ((fa3 + v3) + fb3) + fc3
                s4 = ((fa4 + v4) + fb4) + fc4
                s5 = ((fa5 + v5) + fb5) + fc5
                s6 = ((fa6 + v6) + fb6) + fc6
                s7 = ((fa7 + v7) + fb7) + fc7
            elif const_expr(self.rank == 2):
                s0 = ((fa0 + fb0) + v0) + fc0
                s1 = ((fa1 + fb1) + v1) + fc1
                s2 = ((fa2 + fb2) + v2) + fc2
                s3 = ((fa3 + fb3) + v3) + fc3
                s4 = ((fa4 + fb4) + v4) + fc4
                s5 = ((fa5 + fb5) + v5) + fc5
                s6 = ((fa6 + fb6) + v6) + fc6
                s7 = ((fa7 + fb7) + v7) + fc7
            else:
                s0 = ((fa0 + fb0) + fc0) + v0
                s1 = ((fa1 + fb1) + fc1) + v1
                s2 = ((fa2 + fb2) + fc2) + v2
                s3 = ((fa3 + fb3) + fc3) + v3
                s4 = ((fa4 + fb4) + fc4) + v4
                s5 = ((fa5 + fb5) + fc5) + v5
                s6 = ((fa6 + fb6) + fc6) + v6
                s7 = ((fa7 + fb7) + fc7) + v7

            _rmsnorm_and_nvfp4_epilogue(
                row,
                tid,
                warp,
                lane,
                s_sums,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                res_base,
                w_base,
                out_bf16_base,
                out_bf16_base,
                out_bf16_base,
                out_bf16_base,
                eps,
                True,
                False,
                False,
            )
            next_slot = slot + Int32(1)
            if next_slot >= Int32(SLOTS):
                next_slot = Int32(0)
            cute.arch.sync_threads()
            if tid == Int32(0):
                _st_b32_volatile(ctr_addr, next_slot)
            row = row + grid_x
            if row < rows:
                cute.arch.sync_threads()


Step5Tp4LamportMoeArRmsNormCute.kernel.set_name_prefix(
    Step5Tp4LamportMoeArRmsNormCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ======================================================================================
# Kernel 2: Hardware NVLS / SHARP Multimem AR + Residual + RMSNorm + NVFP4 Quantize
# ======================================================================================
class Step5Tp4MultimemArRmsNormFp4Cute:
    """Single-launch deadlock-free 4-GPU NVLS Hardware `multimem.ld_reduce` AR + Residual + RMSNorm + NVFP4."""

    def __init__(
        self,
        rank: int,
        use_bf16_mc: bool = False,
        with_shared: bool = False,
        write_bf16: bool = True,
        write_fp4: bool = True,
        is_swizzled: bool = True,
    ):
        assert not (use_bf16_mc and with_shared)
        self.rank = rank
        self.peers = _peers_of(rank)
        self.use_bf16_mc = bool(use_bf16_mc)
        self.with_shared = bool(with_shared)
        self.write_bf16 = bool(write_bf16)
        self.write_fp4 = bool(write_fp4)
        self.is_swizzled = bool(is_swizzled)

    @cute.jit
    def __call__(
        self,
        part_base: Int64,
        shared_base: Int64,
        res_base: Int64,
        w_base: Int64,
        gs_ptr: Int64,
        out_bf16_base: Int64,
        out_fp4_base: Int64,
        out_sf_base: Int64,
        local_sym_base: Int64,
        mc_base: Int64,
        sig_local: Int64,
        sig_p0: Int64,
        sig_p1: Int64,
        sig_p2: Int64,
        epoch_ptr: Int64,
        rows: Int32,
        grid_x: Int32,
        slot_bytes: Int64,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            warp_sums: cute.struct.MemRange[Float32, 16]

        self.shared_storage = SharedStorage
        self.kernel(
            part_base,
            shared_base,
            res_base,
            w_base,
            gs_ptr,
            out_bf16_base,
            out_fp4_base,
            out_sf_base,
            local_sym_base,
            mc_base,
            sig_local,
            sig_p0,
            sig_p1,
            sig_p2,
            epoch_ptr,
            rows,
            grid_x,
            slot_bytes,
            eps,
        ).launch(grid=[grid_x, 1, 1], block=[512, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        part_base: Int64,
        shared_base: Int64,
        res_base: Int64,
        w_base: Int64,
        gs_ptr: Int64,
        out_bf16_base: Int64,
        out_fp4_base: Int64,
        out_sf_base: Int64,
        local_sym_base: Int64,
        mc_base: Int64,
        sig_local: Int64,
        sig_p0: Int64,
        sig_p1: Int64,
        sig_p2: Int64,
        epoch_ptr: Int64,
        rows: Int32,
        grid_x: Int32,
        slot_bytes: Int64,
        eps: Float32,
    ):
        bid, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        s_sums = cute.make_tensor(storage.warp_sums.data_ptr(), cute.make_layout((16,)))

        ep_addr = epoch_ptr + Int64(bid) * 4
        ep = _ld_b32_volatile(ep_addr)
        slot = ep % Int32(SLOTS)
        slot_off = Int64(slot) * slot_bytes

        e0 = Int64(tid) * 8

        # 1. Local symmetric-memory write for ALL rows owned by this CTA (ZERO P2P fanout!)
        row_w = bid
        while row_w < rows:
            in_off_b = Int64(row_w) * Int64(HIDDEN * 2) + e0 * 2
            pw0, pw1, pw2, pw3 = _ldg_v4_u32(part_base + in_off_b)
            if const_expr(self.use_bf16_mc):
                _st_v4_wt_u32(local_sym_base + slot_off + in_off_b, pw0, pw1, pw2, pw3)
            else:
                v0, v1 = _bf16x2_to_f32x2(pw0)
                v2, v3 = _bf16x2_to_f32x2(pw1)
                v4, v5 = _bf16x2_to_f32x2(pw2)
                v6, v7 = _bf16x2_to_f32x2(pw3)
                if const_expr(self.with_shared):
                    sw0, sw1, sw2, sw3 = _ldg_v4_u32(shared_base + in_off_b)
                    sh0, sh1 = _bf16x2_to_f32x2(sw0)
                    sh2, sh3 = _bf16x2_to_f32x2(sw1)
                    sh4, sh5 = _bf16x2_to_f32x2(sw2)
                    sh6, sh7 = _bf16x2_to_f32x2(sw3)
                    v0, v1, v2, v3 = v0 + sh0, v1 + sh1, v2 + sh2, v3 + sh3
                    v4, v5, v6, v7 = v4 + sh4, v5 + sh5, v6 + sh6, v7 + sh7
                f_off0 = Int64(row_w) * Int64(HIDDEN * 4) + e0 * 4
                _st_v4_wt_f32(local_sym_base + slot_off + f_off0, v0, v1, v2, v3)
                _st_v4_wt_f32(local_sym_base + slot_off + f_off0 + Int64(16), v4, v5, v6, v7)
            row_w = row_w + grid_x

        # 2. ONE 128B-padded (zero false-sharing!) per-CTA NVLink-5 release/acquire barrier across the 4 ranks
        cute.arch.sync_threads()
        if tid == Int32(0):
            p0, p1, p2 = self.peers
            cta_sig_off = Int64(bid) * Int64(SIG_STRIDE_B)
            my_sig = cta_sig_off + Int64(self.rank) * 4
            _fence_sys()
            _st_release_sys_u32(sig_p0 + my_sig, ep)
            _st_release_sys_u32(sig_p1 + my_sig, ep)
            _st_release_sys_u32(sig_p2 + my_sig, ep)
            _poll3_flags_ge(
                sig_local + cta_sig_off + Int64(p0) * 4,
                sig_local + cta_sig_off + Int64(p1) * 4,
                sig_local + cta_sig_off + Int64(p2) * 4,
                ep,
                tag="MC",
            )
            _st_b32_volatile(ep_addr, ep + Int32(1))
        cute.arch.sync_threads()

        # 3. Hardware NVLS / NVSwitch-5 SHARP in-switch reduction + fused Residual/RMSNorm/NVFP4 per row!
        row = bid
        while row < rows:
            if const_expr(self.use_bf16_mc):
                in_off_b = Int64(row) * Int64(HIDDEN * 2) + e0 * 2
                mw0, mw1, mw2, mw3 = _multimem_ld_reduce_add_v4_bf16x2_f32acc(
                    mc_base + slot_off + in_off_b
                )
                s0, s1 = _bf16x2_to_f32x2(mw0)
                s2, s3 = _bf16x2_to_f32x2(mw1)
                s4, s5 = _bf16x2_to_f32x2(mw2)
                s6, s7 = _bf16x2_to_f32x2(mw3)
            else:
                f_off0 = Int64(row) * Int64(HIDDEN * 4) + e0 * 4
                s0, s1, s2, s3 = _multimem_ld_reduce_add_v4_f32(mc_base + slot_off + f_off0)
                s4, s5, s6, s7 = _multimem_ld_reduce_add_v4_f32(
                    mc_base + slot_off + f_off0 + Int64(16)
                )

            _rmsnorm_and_nvfp4_epilogue(
                row,
                tid,
                warp,
                lane,
                s_sums,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                res_base,
                w_base,
                gs_ptr,
                out_bf16_base,
                out_fp4_base,
                out_sf_base,
                eps,
                self.write_bf16,
                self.write_fp4,
                self.is_swizzled,
            )
            row = row + grid_x
            if row < rows:
                cute.arch.sync_threads()


Step5Tp4MultimemArRmsNormFp4Cute.kernel.set_name_prefix(
    Step5Tp4MultimemArRmsNormFp4Cute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ======================================================================================
# Kernel 3: Tiny 1-CTA GPU-Side 4-Rank Barrier (for Skew-Free Cold-L2 Collective Timing)
# ======================================================================================
class Step5Tp4GpuBarrierCute:
    """1-CTA, 1-thread NVLink-5 release/acquire barrier (touches only 16B in sig_pad)."""

    def __init__(self, rank: int):
        self.rank = rank
        self.peers = _peers_of(rank)

    @cute.jit
    def __call__(
        self,
        sig_local: Int64,
        sig_p0: Int64,
        sig_p1: Int64,
        sig_p2: Int64,
        epoch_ptr: Int64,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(sig_local, sig_p0, sig_p1, sig_p2, epoch_ptr).launch(
            grid=[1, 1, 1], block=[32, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        sig_local: Int64,
        sig_p0: Int64,
        sig_p1: Int64,
        sig_p2: Int64,
        epoch_ptr: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        if tid == Int32(0):
            ep = _ld_b32_volatile(epoch_ptr)
            p0, p1, p2 = self.peers
            bar_off = Int64(MAX_CTAS) * Int64(SIG_STRIDE_B)
            my_sig = bar_off + Int64(self.rank) * 4
            _st_release_sys_u32(sig_p0 + my_sig, ep)
            _st_release_sys_u32(sig_p1 + my_sig, ep)
            _st_release_sys_u32(sig_p2 + my_sig, ep)
            _poll3_flags_ge(
                sig_local + bar_off + Int64(p0) * 4,
                sig_local + bar_off + Int64(p1) * 4,
                sig_local + bar_off + Int64(p2) * 4,
                ep,
                tag="BAR",
            )
            _st_b32_volatile(epoch_ptr, ep + Int32(1))


Step5Tp4GpuBarrierCute.kernel.set_name_prefix(
    Step5Tp4GpuBarrierCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ======================================================================================
# Runtime Handle (PyTorch Symmetric Memory + Compiled Kernel Cache)
# ======================================================================================
@dataclass
class Step5CommFp4Runtime:
    rank: int
    device: torch.device
    # Lamport P2P symmetric buffer (3 * 4 * 512 * 4096 * 4B = 96 MiB)
    lamp_buf: torch.Tensor
    lamp_hdl: object
    lamp_ptrs: tuple[int, int, int, int]
    lamp_state: torch.Tensor
    # Multimem NVLS symmetric buffer (3 * 512 * 4096 * 4B = 24 MiB)
    mc_buf: torch.Tensor
    mc_hdl: object
    mc_local_ptr: int
    mc_ptr: int
    mc_sig_ptrs: tuple[int, int, int, int]
    mc_epoch: torch.Tensor
    bar_epoch: torch.Tensor
    cache: dict

    @classmethod
    def create(cls, group=None) -> "Step5CommFp4Runtime":
        if group is None:
            group = dist.group.WORLD
        rank = dist.get_rank(group)
        world = dist.get_world_size(group)
        assert world == WORLD, f"Step5CommFp4Runtime requires TP=4, got {world}"
        dev = torch.device(f"cuda:{rank}")
        peers = _peers_of(rank)

        lamp_n_i32 = SLOTS * WORLD * MAX_ROWS * HIDDEN
        lamp_buf = symm_mem.empty((lamp_n_i32,), dtype=torch.int32, device=dev)
        lamp_buf.fill_(_NEG_ZERO_BF16X2)
        lamp_hdl = symm_mem.rendezvous(lamp_buf, group=group)
        lamp_ptrs = (
            lamp_hdl.buffer_ptrs[rank],
            lamp_hdl.buffer_ptrs[peers[0]],
            lamp_hdl.buffer_ptrs[peers[1]],
            lamp_hdl.buffer_ptrs[peers[2]],
        )
        lamp_state = torch.zeros((MAX_ROWS,), dtype=torch.int32, device=dev)

        mc_n_i32 = SLOTS * MAX_ROWS * HIDDEN
        mc_buf = symm_mem.empty((mc_n_i32,), dtype=torch.int32, device=dev)
        mc_buf.zero_()
        mc_hdl = symm_mem.rendezvous(mc_buf, group=group)
        # 128B per CTA * (MAX_CTAS + 1) = 16,512 B << signal_pad_size
        sig_pad = mc_hdl.get_signal_pad(
            rank, sizes=(MAX_CTAS + 1, SIG_STRIDE_B // 4), dtype=torch.int32
        )
        sig_pad.zero_()
        mc_sig_ptrs = (
            mc_hdl.signal_pad_ptrs[rank],
            mc_hdl.signal_pad_ptrs[peers[0]],
            mc_hdl.signal_pad_ptrs[peers[1]],
            mc_hdl.signal_pad_ptrs[peers[2]],
        )
        mc_epoch = torch.ones((MAX_CTAS,), dtype=torch.int32, device=dev)
        bar_epoch = torch.ones((1,), dtype=torch.int32, device=dev)
        dist.barrier(group=group)
        torch.cuda.synchronize(dev)

        return cls(
            rank=rank,
            device=dev,
            lamp_buf=lamp_buf,
            lamp_hdl=lamp_hdl,
            lamp_ptrs=lamp_ptrs,
            lamp_state=lamp_state,
            mc_buf=mc_buf,
            mc_hdl=mc_hdl,
            mc_local_ptr=mc_hdl.buffer_ptrs[rank],
            mc_ptr=int(mc_hdl.multicast_ptr),
            mc_sig_ptrs=mc_sig_ptrs,
            mc_epoch=mc_epoch,
            bar_epoch=bar_epoch,
            cache={},
        )

    def reset_lamport_sentinels(self, wire_bf16: bool) -> None:
        fill = _NEG_ZERO_BF16X2 if wire_bf16 else _NEG_ZERO_F32
        self.lamp_buf.fill_(fill)
        self.lamp_state.zero_()
        dist.barrier()
        torch.cuda.synchronize(self.device)

    def _stream(self) -> cuda_drv.CUstream:
        return cuda_drv.CUstream(torch.cuda.current_stream(self.device).cuda_stream)

    def gpu_barrier(self) -> None:
        fn = self.cache.get("gpu_barrier")
        if fn is None:
            kern = Step5Tp4GpuBarrierCute(self.rank)
            fn = cute.compile(
                kern, Int64(0), Int64(0), Int64(0), Int64(0), Int64(0), cuda_drv.CUstream(0)
            )
            self.cache["gpu_barrier"] = fn
        fn(*(Int64(p) for p in self.mc_sig_ptrs), Int64(self.bar_epoch.data_ptr()), self._stream())

    def _alloc_outputs(
        self,
        rows: int,
        write_bf16: bool,
        is_swizzled: bool,
        out_bf16: Optional[torch.Tensor],
        out_fp4: Optional[torch.Tensor],
        out_sf: Optional[torch.Tensor],
    ):
        if out_bf16 is None:
            out_bf16 = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=self.device)
        if out_fp4 is None:
            out_fp4 = torch.empty((rows, HIDDEN // 2), dtype=torch.uint8, device=self.device)
        if out_sf is None:
            if is_swizzled:
                padded_rows = ((rows + 127) // 128) * 128
                out_sf = torch.zeros((padded_rows * 256,), dtype=torch.uint8, device=self.device)
            else:
                out_sf = torch.empty((rows * 256,), dtype=torch.uint8, device=self.device)
        return out_bf16, out_fp4, out_sf

    def lamport_ar_rmsnorm_fp4(
        self,
        partial_bf16: torch.Tensor,
        residual_fp32: torch.Tensor,
        weight_fp32: torch.Tensor,
        global_scale: torch.Tensor,
        eps: float = 1e-5,
        *,
        shared_bf16: Optional[torch.Tensor] = None,
        wire_bf16: bool = True,
        write_bf16: bool = True,
        write_fp4: bool = True,
        is_swizzled: bool = True,
        out_bf16: Optional[torch.Tensor] = None,
        out_fp4: Optional[torch.Tensor] = None,
        out_sf: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = partial_bf16.shape[0]
        assert 1 <= rows <= MAX_ROWS and partial_bf16.shape[1] == HIDDEN
        with_shared = shared_bf16 is not None
        if with_shared:
            wire_bf16 = False
        out_bf16, out_fp4, out_sf = self._alloc_outputs(
            rows, write_bf16, is_swizzled, out_bf16, out_fp4, out_sf
        )
        key = ("lamp", wire_bf16, with_shared, write_bf16, write_fp4, is_swizzled)
        fn = self.cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Warm up Step5Tp4LamportArRmsNormFp4Cute{key} before CUDA graph capture"
                )
            kern = Step5Tp4LamportArRmsNormFp4Cute(
                rank=self.rank,
                wire_bf16=wire_bf16,
                with_shared=with_shared,
                write_bf16=write_bf16,
                write_fp4=write_fp4,
                is_swizzled=is_swizzled,
            )
            fn = cute.compile(
                kern,
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(1),
                Int32(1),
                Int64(0),
                Int64(0),
                Float32(1e-5),
                cuda_drv.CUstream(0),
            )
            self.cache[key] = fn
        elem_b = 2 if wire_bf16 else 4
        rank_bytes = MAX_ROWS * HIDDEN * elem_b
        slot_bytes = WORLD * rank_bytes
        grid_x = min(rows, MAX_CTAS)
        sh_ptr = shared_bf16.data_ptr() if with_shared else partial_bf16.data_ptr()
        fn(
            Int64(partial_bf16.data_ptr()),
            Int64(sh_ptr),
            Int64(residual_fp32.data_ptr()),
            Int64(weight_fp32.data_ptr()),
            Int64(global_scale.data_ptr()),
            Int64(out_bf16.data_ptr()),
            Int64(out_fp4.data_ptr()),
            Int64(out_sf.data_ptr()),
            *(Int64(p) for p in self.lamp_ptrs),
            Int64(self.lamp_state.data_ptr()),
            Int32(rows),
            Int32(grid_x),
            Int64(slot_bytes),
            Int64(rank_bytes),
            Float32(eps),
            self._stream(),
        )
        return out_bf16, out_fp4, out_sf

    def multimem_ar_rmsnorm_fp4(
        self,
        partial_bf16: torch.Tensor,
        residual_fp32: torch.Tensor,
        weight_fp32: torch.Tensor,
        global_scale: torch.Tensor,
        eps: float = 1e-5,
        *,
        shared_bf16: Optional[torch.Tensor] = None,
        use_bf16_mc: bool = False,
        write_bf16: bool = True,
        write_fp4: bool = True,
        is_swizzled: bool = True,
        out_bf16: Optional[torch.Tensor] = None,
        out_fp4: Optional[torch.Tensor] = None,
        out_sf: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.mc_ptr != 0, "NVLS multicast_ptr is not available on this host"
        rows = partial_bf16.shape[0]
        assert 1 <= rows <= MAX_ROWS and partial_bf16.shape[1] == HIDDEN
        with_shared = shared_bf16 is not None
        if with_shared:
            use_bf16_mc = False
        out_bf16, out_fp4, out_sf = self._alloc_outputs(
            rows, write_bf16, is_swizzled, out_bf16, out_fp4, out_sf
        )
        key = ("mc", use_bf16_mc, with_shared, write_bf16, write_fp4, is_swizzled)
        fn = self.cache.get(key)
        if fn is None:
            kern = Step5Tp4MultimemArRmsNormFp4Cute(
                rank=self.rank,
                use_bf16_mc=use_bf16_mc,
                with_shared=with_shared,
                write_bf16=write_bf16,
                write_fp4=write_fp4,
                is_swizzled=is_swizzled,
            )
            fn = cute.compile(
                kern,
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(1),
                Int32(1),
                Int64(0),
                Float32(1e-5),
                cuda_drv.CUstream(0),
            )
            self.cache[key] = fn
        slot_bytes = MAX_ROWS * HIDDEN * 4
        grid_x = min(rows, MAX_CTAS)
        sh_ptr = shared_bf16.data_ptr() if with_shared else partial_bf16.data_ptr()
        fn(
            Int64(partial_bf16.data_ptr()),
            Int64(sh_ptr),
            Int64(residual_fp32.data_ptr()),
            Int64(weight_fp32.data_ptr()),
            Int64(global_scale.data_ptr()),
            Int64(out_bf16.data_ptr()),
            Int64(out_fp4.data_ptr()),
            Int64(out_sf.data_ptr()),
            Int64(self.mc_local_ptr),
            Int64(self.mc_ptr),
            *(Int64(p) for p in self.mc_sig_ptrs),
            Int64(self.mc_epoch.data_ptr()),
            Int32(rows),
            Int32(grid_x),
            Int64(slot_bytes),
            Float32(eps),
            self._stream(),
        )
        return out_bf16, out_fp4, out_sf
