# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused epilogue CuTe DSL kernels emitting MN-major 1x128 packed UE8M0 FP8 activations.

Eliminates intermediate BF16 HBM round-trips and standalone `fp8_quantize_1x128_packed_ue8m0`
launches across both TP4 and DEP4 forward passes:

1. `SiluAndMulFp8Quant`:
   `gate_up [M, 2*K] bf16 -> (codes [M, K] e4m3, scale [M, K/512] int32 MN-major)`.
   64-thread (4 half-warp) CTAs, 1 CTA per (row, 512-col tile), 16-byte v4 vectorized loads.
2. `LayerNormFp8Quant`:
   `x [M, 6144] bf16, w [6144], b [6144] -> (codes [M, 6144] e4m3, scale [M, 12] int32 MN-major)`.
   384-thread (12 warp = 24 half-warp) CTAs, 1 CTA per row, single-pass register-resident.
3. `AddRmsnormFp8Quant`:
   `a [M, 6144] bf16, residual [M, 6144] bf16 (in-place), w [6144] ->
   (out_bf16 [M, 6144] bf16, codes [M, 6144] e4m3, scale [M, 12] int32 MN-major)`.
   384-thread CTAs, 1 CTA per row, single-pass register-resident.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims


@dsl_user_op
def _ld_v4_u32(addr: cutlass.Int64, *, loc=None, ip=None):
    words = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(T.i32(), words, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(T.i32(), words, [1], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(T.i32(), words, [2], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(T.i32(), words, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_v4_u32(
    addr: cutlass.Int64,
    w0: cutlass.Int32,
    w1: cutlass.Int32,
    w2: cutlass.Int32,
    w3: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
            w2.ir_value(loc=loc, ip=ip),
            w3.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v2_u32(addr: cutlass.Int64, w0: cutlass.Int32, w1: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            addr.ir_value(loc=loc, ip=ip),
            w0.ir_value(loc=loc, ip=ip),
            w1.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_u32(addr: cutlass.Int64, w0: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), w0.ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _unpack_bf16x2(word: cutlass.Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [word.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 lo, hi; shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000; "
        "mov.b32 $0, lo; mov.b32 $1, hi; }",
        "=f,=f,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pack_bf16x2(f0: cutlass.Float32, f1: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [f0.ir_value(loc=loc, ip=ip), f1.ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ue8m0_exp_byte(amax: cutlass.Float32, *, loc=None, ip=None):
    """Exact ceil(log2(max(amax, 1e-10) / 448.0)) + 127, clamped to [0, 254]."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [amax.ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 flr, raw; .reg .b32 bits, mant, inc, exp; .reg .pred p; "
            "max.f32 flr, $1, 0f2edbe6ff; "
            "div.rn.f32 raw, flr, 0f43e00000; "
            "mov.b32 bits, raw; "
            "and.b32 mant, bits, 0x7fffff; "
            "setp.ne.u32 p, mant, 0; "
            "selp.u32 inc, 1, 0, p; "
            "shr.u32 bits, bits, 23; "
            "add.u32 exp, bits, inc; "
            "min.u32 $0, exp, 254; }",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ue8m0_inv_scale(exp_byte: cutlass.Int32, *, loc=None, ip=None):
    """Compute 2^(127 - exp_byte) as exact FP32 power-of-two."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [exp_byte.ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 inv_e, bits; sub.u32 inv_e, 254, $1; max.u32 inv_e, inv_e, 1; "
            "shl.b32 bits, inv_e, 23; mov.b32 $0, bits; }",
            "=f,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_e4m3x4(
    f0: cutlass.Float32,
    f1: cutlass.Float32,
    f2: cutlass.Float32,
    f3: cutlass.Float32,
    *,
    loc=None,
    ip=None,
):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                f0.ir_value(loc=loc, ip=ip),
                f1.ir_value(loc=loc, ip=ip),
                f2.ir_value(loc=loc, ip=ip),
                f3.ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b16 lo, hi; "
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; "
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; "
            "mov.b32 $0, {lo, hi}; }",
            "=r,f,f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fabs(x: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [x.ir_value(loc=loc, ip=ip)],
            "abs.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmax(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _warp_sum_f32(val: cutlass.Float32) -> cutlass.Float32:
    val = val + cute.arch.shuffle_sync_bfly(val, 16)
    val = val + cute.arch.shuffle_sync_bfly(val, 8)
    val = val + cute.arch.shuffle_sync_bfly(val, 4)
    val = val + cute.arch.shuffle_sync_bfly(val, 2)
    return val + cute.arch.shuffle_sync_bfly(val, 1)


@dsl_user_op
def _ld_f32(addr: cutlass.Int64, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [addr.ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_u8(addr: cutlass.Int64, val: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _decode_positive_e4m3(code: cutlass.Int32) -> cutlass.Float32:
    exponent = (code >> cutlass.Int32(3)) & cutlass.Int32(0xF)
    mantissa = code & cutlass.Int32(0x7)
    value = cutlass.Float32(mantissa) * cutlass.Float32(1.0 / 512.0)
    if exponent != cutlass.Int32(0):
        value = ((exponent + cutlass.Int32(120)) << cutlass.Int32(23)).bitcast(cutlass.Float32) * (
            cutlass.Float32(1.0) + cutlass.Float32(mantissa) * cutlass.Float32(0.125)
        )
    return value


_HIDDEN = 6144
_NORM_THREADS = 384  # 12 warps = 24 half-warps; 2 iters x 24 = 48 x 128-col blocks
_NORM_WARPS = _NORM_THREADS // 32
_SILU_THREADS = 64  # 2 warps = 4 half-warps = 1 x 512-col tile = 1 int32 scale word


@dsl_user_op
def _silu_f32(x: cutlass.Float32, *, loc=None, ip=None):
    """Exact fp32 SiLU: x / (1 + exp(-x)) using fast ex2.approx (-x * log2(e))."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [x.ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 negx, e, denom; "
            "mul.f32 negx, $1, 0fbfb8aa3b; "  # -log2(e) = -1.4426950408889634
            "ex2.approx.ftz.f32 e, negx; "
            "add.f32 denom, e, 0f3f800000; "
            "div.approx.ftz.f32 $0, $1, denom; }",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rsqrt_f32(x: cutlass.Float32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [x.ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _halfwarp_max_f32(val: cutlass.Float32) -> cutlass.Float32:
    val = _fmax(val, cute.arch.shuffle_sync_bfly(val, 8))
    val = _fmax(val, cute.arch.shuffle_sync_bfly(val, 4))
    val = _fmax(val, cute.arch.shuffle_sync_bfly(val, 2))
    return _fmax(val, cute.arch.shuffle_sync_bfly(val, 1))


@cute.jit
def _quant8_and_store(
    y0: cutlass.Float32,
    y1: cutlass.Float32,
    y2: cutlass.Float32,
    y3: cutlass.Float32,
    y4: cutlass.Float32,
    y5: cutlass.Float32,
    y6: cutlass.Float32,
    y7: cutlass.Float32,
    dst_addr: cutlass.Int64,
) -> cutlass.Int32:
    """Half-warp 1x128 UE8M0 quantization of 8 fp32 values per lane; returns UE8M0 exp byte."""
    amax = _fmax(_fmax(_fabs(y0), _fabs(y1)), _fmax(_fabs(y2), _fabs(y3)))
    amax = _fmax(amax, _fmax(_fmax(_fabs(y4), _fabs(y5)), _fmax(_fabs(y6), _fabs(y7))))
    blk_amax = _halfwarp_max_f32(amax)
    eb = _ue8m0_exp_byte(blk_amax)
    inv_s = _ue8m0_inv_scale(eb)
    q0 = _pack_e4m3x4(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s)
    q1 = _pack_e4m3x4(y4 * inv_s, y5 * inv_s, y6 * inv_s, y7 * inv_s)
    _st_v2_u32(dst_addr, q0, q1)
    return eb


@cute.jit
def _quant8_dual_and_store(
    y0: cutlass.Float32,
    y1: cutlass.Float32,
    y2: cutlass.Float32,
    y3: cutlass.Float32,
    y4: cutlass.Float32,
    y5: cutlass.Float32,
    y6: cutlass.Float32,
    y7: cutlass.Float32,
    gscale: cutlass.Float32,
    fp8_dst: cutlass.Int64,
    fp4_dst: cutlass.Int64,
    sf_fp4_dst: cutlass.Int64,
    write_sf_fp4: cutlass.Boolean,
) -> cutlass.Int32:
    """Simultaneously emit 1x128 UE8M0 FP8 and 1x16 linear-SF NVFP4 from 8 fp32 values/lane."""
    amax8 = _fmax(_fmax(_fabs(y0), _fabs(y1)), _fmax(_fabs(y2), _fabs(y3)))
    amax8 = _fmax(amax8, _fmax(_fmax(_fabs(y4), _fabs(y5)), _fmax(_fabs(y6), _fabs(y7))))

    # Adjacent lanes form a 16-element NVFP4 scale block.
    blk_amax16 = _fmax(amax8, cute.arch.shuffle_sync_bfly(amax8, 1))

    # Finish 128-element FP8 block max across the half-warp (lanes 0..15).
    blk_amax128 = _fmax(blk_amax16, cute.arch.shuffle_sync_bfly(blk_amax16, 8))
    blk_amax128 = _fmax(blk_amax128, cute.arch.shuffle_sync_bfly(blk_amax128, 4))
    blk_amax128 = _fmax(blk_amax128, cute.arch.shuffle_sync_bfly(blk_amax128, 2))
    eb = _ue8m0_exp_byte(blk_amax128)
    inv_s = _ue8m0_inv_scale(eb)
    q0 = _pack_e4m3x4(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s)
    q1 = _pack_e4m3x4(y4 * inv_s, y5 * inv_s, y6 * inv_s, y7 * inv_s)
    _st_v2_u32(fp8_dst, q0, q1)

    # NVFP4 1x16 quantization matching fp4_quantize(x, gscale, 16, False, False).
    sf_unq = gscale * blk_amax16 * cutlass.Float32(1.0 / 6.0)
    sf_code = cutlass.Int32(
        prims.cvt_f32x2_to_f8x2(
            sf_unq,
            sf_unq,
            cutlass.Float8E4M3FN,
            rnd=prims.FPRoundingMode.RN,
            sat=prims.SaturationMode.SATFINITE,
        )
    ) & cutlass.Int32(0xFF)
    if write_sf_fp4:
        _st_u8(sf_fp4_dst, sf_code)
    narrowed_sf = _decode_positive_e4m3(sf_code)
    out_scale = cutlass.Float32(0.0)
    if blk_amax16 != cutlass.Float32(0.0):
        out_scale = cute.arch.rcp_approx(narrowed_sf * cute.arch.rcp_approx(gscale))
    b0 = prims.cvt_f32x2_to_f4x2(
        y1 * out_scale, y0 * out_scale, cutlass.Float4E2M1FN, rnd=prims.FPRoundingMode.RN
    ) & cutlass.Int32(0xFF)
    b1 = prims.cvt_f32x2_to_f4x2(
        y3 * out_scale, y2 * out_scale, cutlass.Float4E2M1FN, rnd=prims.FPRoundingMode.RN
    ) & cutlass.Int32(0xFF)
    b2 = prims.cvt_f32x2_to_f4x2(
        y5 * out_scale, y4 * out_scale, cutlass.Float4E2M1FN, rnd=prims.FPRoundingMode.RN
    ) & cutlass.Int32(0xFF)
    b3 = prims.cvt_f32x2_to_f4x2(
        y7 * out_scale, y6 * out_scale, cutlass.Float4E2M1FN, rnd=prims.FPRoundingMode.RN
    ) & cutlass.Int32(0xFF)
    packed_fp4 = (
        b0 | (b1 << cutlass.Int32(8)) | (b2 << cutlass.Int32(16)) | (b3 << cutlass.Int32(24))
    )
    _st_u32(fp4_dst, packed_fp4)
    return eb


class SiluAndMulFp8Quant:
    """Fused SwiGLU (`silu(gate) * up`) + 1x128 MN-major packed UE8M0 FP8 quantization."""

    @cute.kernel
    def kernel(
        self,
        gate_up_ptr: cutlass.Int64,
        fp8_out_ptr: cutlass.Int64,
        sf_out_ptr: cutlass.Int64,
        k_cols: cutlass.Int32,
        scale_ld: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tile_idx, row, _ = cute.arch.block_idx()
        _, num_rows, _ = cute.arch.grid_dim()
        cute.arch.griddepcontrol_wait()

        smem = cutlass.utils.SmemAllocator()
        s_eb = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), byte_alignment=16)

        hw = tidx >> cutlass.Int32(4)  # 0..3 (4 x 128-col blocks in this 512-col tile)
        hlane = tidx & cutlass.Int32(15)  # 0..15 (8 elements each -> 128 cols)

        col = tile_idx * cutlass.Int32(512) + hw * cutlass.Int32(128) + hlane * cutlass.Int32(8)
        row64 = cutlass.Int64(row)
        k64 = cutlass.Int64(k_cols)
        in_row_base = gate_up_ptr + row64 * (k64 * cutlass.Int64(4))
        col_bytes = cutlass.Int64(col) * cutlass.Int64(2)

        g0, g1, g2, g3 = _ld_v4_u32(in_row_base + col_bytes)
        u0, u1, u2, u3 = _ld_v4_u32(in_row_base + k64 * cutlass.Int64(2) + col_bytes)

        ga0, ga1 = _unpack_bf16x2(g0)
        ga2, ga3 = _unpack_bf16x2(g1)
        ga4, ga5 = _unpack_bf16x2(g2)
        ga6, ga7 = _unpack_bf16x2(g3)
        ua0, ua1 = _unpack_bf16x2(u0)
        ua2, ua3 = _unpack_bf16x2(u1)
        ua4, ua5 = _unpack_bf16x2(u2)
        ua6, ua7 = _unpack_bf16x2(u3)

        y0 = _silu_f32(ga0) * ua0
        y1 = _silu_f32(ga1) * ua1
        y2 = _silu_f32(ga2) * ua2
        y3 = _silu_f32(ga3) * ua3
        y4 = _silu_f32(ga4) * ua4
        y5 = _silu_f32(ga5) * ua5
        y6 = _silu_f32(ga6) * ua6
        y7 = _silu_f32(ga7) * ua7

        dst_addr = fp8_out_ptr + row64 * k64 + cutlass.Int64(col)
        eb = _quant8_and_store(y0, y1, y2, y3, y4, y5, y6, y7, dst_addr)

        if hlane == cutlass.Int32(0):
            s_eb[hw] = eb
        cute.arch.barrier()

        if tidx == cutlass.Int32(0):
            packed = (
                (s_eb[0] & cutlass.Int32(0xFF))
                | ((s_eb[1] & cutlass.Int32(0xFF)) << cutlass.Int32(8))
                | ((s_eb[2] & cutlass.Int32(0xFF)) << cutlass.Int32(16))
                | ((s_eb[3] & cutlass.Int32(0xFF)) << cutlass.Int32(24))
            )
            sf_base = cutlass.Int64(tile_idx) * cutlass.Int64(scale_ld)
            _st_u32(sf_out_ptr + (sf_base + row64) * cutlass.Int64(4), packed)
            if row == num_rows - cutlass.Int32(1):
                pad_r = num_rows
                while pad_r < scale_ld:
                    _st_u32(
                        sf_out_ptr + (sf_base + cutlass.Int64(pad_r)) * cutlass.Int64(4),
                        cutlass.Int32(0),
                    )
                    pad_r = pad_r + cutlass.Int32(1)
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        gate_up_ptr: cutlass.Int64,
        fp8_out_ptr: cutlass.Int64,
        sf_out_ptr: cutlass.Int64,
        dev_anchor: cute.Tensor,
        num_tiles: cutlass.Int32,
        num_rows: cutlass.Int32,
        k_cols: cutlass.Int32,
        scale_ld: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            gate_up_ptr,
            fp8_out_ptr,
            sf_out_ptr,
            k_cols,
            scale_ld,
        ).launch(
            grid=(num_tiles, num_rows, 1),
            block=(_SILU_THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )


class LayerNormFp8Quant:
    """Fused LayerNorm(6144) + 1x128 MN-major packed UE8M0 FP8 quantization (single pass)."""

    @cute.kernel
    def kernel(
        self,
        x_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        b_ptr: cutlass.Int64,
        fp8_out_ptr: cutlass.Int64,
        sf_out_ptr: cutlass.Int64,
        scale_ld: cutlass.Int32,
        eps: cutlass.Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        num_rows, _, _ = cute.arch.grid_dim()
        cute.arch.griddepcontrol_wait()

        smem = cutlass.utils.SmemAllocator()
        s_sum = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((_NORM_WARPS,)), byte_alignment=16
        )
        s_sq = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((_NORM_WARPS,)), byte_alignment=16
        )
        s_eb = smem.allocate_tensor(cutlass.Int32, cute.make_layout((48,)), byte_alignment=16)

        warp_id = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        hw = tidx >> cutlass.Int32(4)  # 0..23
        hlane = tidx & cutlass.Int32(15)

        row64 = cutlass.Int64(row)
        x_row_base = x_ptr + row64 * cutlass.Int64(_HIDDEN * 2)
        fp8_row_base = fp8_out_ptr + row64 * cutlass.Int64(_HIDDEN)

        # Two 128-col blocks per half-warp (24 * 2 = 48 blocks = 6144 cols), register-resident.
        c0 = hw * cutlass.Int32(128) + hlane * cutlass.Int32(8)
        c1 = (hw + cutlass.Int32(24)) * cutlass.Int32(128) + hlane * cutlass.Int32(8)
        c0_b = cutlass.Int64(c0) * cutlass.Int64(2)
        c1_b = cutlass.Int64(c1) * cutlass.Int64(2)

        xw0, xw1, xw2, xw3 = _ld_v4_u32(x_row_base + c0_b)
        xv0, xv1, xv2, xv3 = _ld_v4_u32(x_row_base + c1_b)

        a0, a1 = _unpack_bf16x2(xw0)
        a2, a3 = _unpack_bf16x2(xw1)
        a4, a5 = _unpack_bf16x2(xw2)
        a6, a7 = _unpack_bf16x2(xw3)
        b0, b1 = _unpack_bf16x2(xv0)
        b2, b3 = _unpack_bf16x2(xv1)
        b4, b5 = _unpack_bf16x2(xv2)
        b6, b7 = _unpack_bf16x2(xv3)

        lsum = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7
        wsum = _warp_sum_f32(lsum)
        if lane == cutlass.Int32(0):
            s_sum[warp_id] = wsum
        cute.arch.barrier()

        tot_sum = cutlass.Float32(0.0)
        for wi in cutlass.range_constexpr(_NORM_WARPS):
            tot_sum = tot_sum + s_sum[wi]
        inv_n = cutlass.Float32(1.0 / float(_HIDDEN))
        mean = tot_sum * inv_n

        a0 = a0 - mean
        a1 = a1 - mean
        a2 = a2 - mean
        a3 = a3 - mean
        a4 = a4 - mean
        a5 = a5 - mean
        a6 = a6 - mean
        a7 = a7 - mean
        b0 = b0 - mean
        b1 = b1 - mean
        b2 = b2 - mean
        b3 = b3 - mean
        b4 = b4 - mean
        b5 = b5 - mean
        b6 = b6 - mean
        b7 = b7 - mean
        lsq = (
            a0 * a0
            + a1 * a1
            + a2 * a2
            + a3 * a3
            + a4 * a4
            + a5 * a5
            + a6 * a6
            + a7 * a7
            + b0 * b0
            + b1 * b1
            + b2 * b2
            + b3 * b3
            + b4 * b4
            + b5 * b5
            + b6 * b6
            + b7 * b7
        )
        wsq = _warp_sum_f32(lsq)
        if lane == cutlass.Int32(0):
            s_sq[warp_id] = wsq
        cute.arch.barrier()

        tot_sq = cutlass.Float32(0.0)
        for wi in cutlass.range_constexpr(_NORM_WARPS):
            tot_sq = tot_sq + s_sq[wi]
        rstd = _rsqrt_f32(tot_sq * inv_n + eps)

        # Block 0
        ww0, ww1, ww2, ww3 = _ld_v4_u32(w_ptr + c0_b)
        bw0, bw1, bw2, bw3 = _ld_v4_u32(b_ptr + c0_b)
        wf0, wf1 = _unpack_bf16x2(ww0)
        wf2, wf3 = _unpack_bf16x2(ww1)
        wf4, wf5 = _unpack_bf16x2(ww2)
        wf6, wf7 = _unpack_bf16x2(ww3)
        bf0, bf1 = _unpack_bf16x2(bw0)
        bf2, bf3 = _unpack_bf16x2(bw1)
        bf4, bf5 = _unpack_bf16x2(bw2)
        bf6, bf7 = _unpack_bf16x2(bw3)
        eb0 = _quant8_and_store(
            a0 * rstd * wf0 + bf0,
            a1 * rstd * wf1 + bf1,
            a2 * rstd * wf2 + bf2,
            a3 * rstd * wf3 + bf3,
            a4 * rstd * wf4 + bf4,
            a5 * rstd * wf5 + bf5,
            a6 * rstd * wf6 + bf6,
            a7 * rstd * wf7 + bf7,
            fp8_row_base + cutlass.Int64(c0),
        )
        if hlane == cutlass.Int32(0):
            s_eb[hw] = eb0

        # Block 1
        ww0, ww1, ww2, ww3 = _ld_v4_u32(w_ptr + c1_b)
        bw0, bw1, bw2, bw3 = _ld_v4_u32(b_ptr + c1_b)
        wf0, wf1 = _unpack_bf16x2(ww0)
        wf2, wf3 = _unpack_bf16x2(ww1)
        wf4, wf5 = _unpack_bf16x2(ww2)
        wf6, wf7 = _unpack_bf16x2(ww3)
        bf0, bf1 = _unpack_bf16x2(bw0)
        bf2, bf3 = _unpack_bf16x2(bw1)
        bf4, bf5 = _unpack_bf16x2(bw2)
        bf6, bf7 = _unpack_bf16x2(bw3)
        eb1 = _quant8_and_store(
            b0 * rstd * wf0 + bf0,
            b1 * rstd * wf1 + bf1,
            b2 * rstd * wf2 + bf2,
            b3 * rstd * wf3 + bf3,
            b4 * rstd * wf4 + bf4,
            b5 * rstd * wf5 + bf5,
            b6 * rstd * wf6 + bf6,
            b7 * rstd * wf7 + bf7,
            fp8_row_base + cutlass.Int64(c1),
        )
        if hlane == cutlass.Int32(0):
            s_eb[hw + cutlass.Int32(24)] = eb1

        cute.arch.barrier()
        if tidx < cutlass.Int32(12):
            base_b = tidx * cutlass.Int32(4)
            packed = (
                (s_eb[base_b] & cutlass.Int32(0xFF))
                | ((s_eb[base_b + cutlass.Int32(1)] & cutlass.Int32(0xFF)) << cutlass.Int32(8))
                | ((s_eb[base_b + cutlass.Int32(2)] & cutlass.Int32(0xFF)) << cutlass.Int32(16))
                | ((s_eb[base_b + cutlass.Int32(3)] & cutlass.Int32(0xFF)) << cutlass.Int32(24))
            )
            sf_base = cutlass.Int64(tidx) * cutlass.Int64(scale_ld)
            _st_u32(sf_out_ptr + (sf_base + row64) * cutlass.Int64(4), packed)
            if row == num_rows - cutlass.Int32(1):
                pad_r = num_rows
                while pad_r < scale_ld:
                    _st_u32(
                        sf_out_ptr + (sf_base + cutlass.Int64(pad_r)) * cutlass.Int64(4),
                        cutlass.Int32(0),
                    )
                    pad_r = pad_r + cutlass.Int32(1)
        if tidx == cutlass.Int32(0):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        x_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        b_ptr: cutlass.Int64,
        fp8_out_ptr: cutlass.Int64,
        sf_out_ptr: cutlass.Int64,
        dev_anchor: cute.Tensor,
        num_rows: cutlass.Int32,
        scale_ld: cutlass.Int32,
        eps: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr,
            w_ptr,
            b_ptr,
            fp8_out_ptr,
            sf_out_ptr,
            scale_ld,
            eps,
        ).launch(
            grid=(num_rows, 1, 1),
            block=(_NORM_THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )


class AddRmsnormFp8Quant:
    """Fused in-place Residual Add + RMSNorm(6144) + BF16 & 1x128 MN-major UE8M0 FP8 output."""

    @cute.kernel
    def kernel(
        self,
        a_ptr: cutlass.Int64,
        res_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        bf16_out_ptr: cutlass.Int64,
        fp8_out_ptr: cutlass.Int64,
        sf_out_ptr: cutlass.Int64,
        scale_ld: cutlass.Int32,
        eps: cutlass.Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        num_rows, _, _ = cute.arch.grid_dim()
        cute.arch.griddepcontrol_wait()

        smem = cutlass.utils.SmemAllocator()
        s_sq = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((_NORM_WARPS,)), byte_alignment=16
        )
        s_eb = smem.allocate_tensor(cutlass.Int32, cute.make_layout((48,)), byte_alignment=16)

        warp_id = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        hw = tidx >> cutlass.Int32(4)
        hlane = tidx & cutlass.Int32(15)

        row64 = cutlass.Int64(row)
        row_b = row64 * cutlass.Int64(_HIDDEN * 2)
        fp8_row_base = fp8_out_ptr + row64 * cutlass.Int64(_HIDDEN)

        c0 = hw * cutlass.Int32(128) + hlane * cutlass.Int32(8)
        c1 = (hw + cutlass.Int32(24)) * cutlass.Int32(128) + hlane * cutlass.Int32(8)
        c0_b = cutlass.Int64(c0) * cutlass.Int64(2)
        c1_b = cutlass.Int64(c1) * cutlass.Int64(2)

        # Load a + residual for block 0, update residual in-place, keep fp32 sum in regs
        aw0, aw1, aw2, aw3 = _ld_v4_u32(a_ptr + row_b + c0_b)
        rw0, rw1, rw2, rw3 = _ld_v4_u32(res_ptr + row_b + c0_b)
        af0, af1 = _unpack_bf16x2(aw0)
        af2, af3 = _unpack_bf16x2(aw1)
        af4, af5 = _unpack_bf16x2(aw2)
        af6, af7 = _unpack_bf16x2(aw3)
        rf0, rf1 = _unpack_bf16x2(rw0)
        rf2, rf3 = _unpack_bf16x2(rw1)
        rf4, rf5 = _unpack_bf16x2(rw2)
        rf6, rf7 = _unpack_bf16x2(rw3)
        s0 = af0 + rf0
        s1 = af1 + rf1
        s2 = af2 + rf2
        s3 = af3 + rf3
        s4 = af4 + rf4
        s5 = af5 + rf5
        s6 = af6 + rf6
        s7 = af7 + rf7
        _st_v4_u32(
            res_ptr + row_b + c0_b,
            _pack_bf16x2(s0, s1),
            _pack_bf16x2(s2, s3),
            _pack_bf16x2(s4, s5),
            _pack_bf16x2(s6, s7),
        )

        # Block 1
        aw0, aw1, aw2, aw3 = _ld_v4_u32(a_ptr + row_b + c1_b)
        rw0, rw1, rw2, rw3 = _ld_v4_u32(res_ptr + row_b + c1_b)
        af0, af1 = _unpack_bf16x2(aw0)
        af2, af3 = _unpack_bf16x2(aw1)
        af4, af5 = _unpack_bf16x2(aw2)
        af6, af7 = _unpack_bf16x2(aw3)
        rf0, rf1 = _unpack_bf16x2(rw0)
        rf2, rf3 = _unpack_bf16x2(rw1)
        rf4, rf5 = _unpack_bf16x2(rw2)
        rf6, rf7 = _unpack_bf16x2(rw3)
        t0 = af0 + rf0
        t1 = af1 + rf1
        t2 = af2 + rf2
        t3 = af3 + rf3
        t4 = af4 + rf4
        t5 = af5 + rf5
        t6 = af6 + rf6
        t7 = af7 + rf7
        _st_v4_u32(
            res_ptr + row_b + c1_b,
            _pack_bf16x2(t0, t1),
            _pack_bf16x2(t2, t3),
            _pack_bf16x2(t4, t5),
            _pack_bf16x2(t6, t7),
        )

        lsq = (
            s0 * s0
            + s1 * s1
            + s2 * s2
            + s3 * s3
            + s4 * s4
            + s5 * s5
            + s6 * s6
            + s7 * s7
            + t0 * t0
            + t1 * t1
            + t2 * t2
            + t3 * t3
            + t4 * t4
            + t5 * t5
            + t6 * t6
            + t7 * t7
        )
        wsq = _warp_sum_f32(lsq)
        if lane == cutlass.Int32(0):
            s_sq[warp_id] = wsq
        cute.arch.barrier()

        tot_sq = cutlass.Float32(0.0)
        for wi in cutlass.range_constexpr(_NORM_WARPS):
            tot_sq = tot_sq + s_sq[wi]
        rstd = _rsqrt_f32(tot_sq * cutlass.Float32(1.0 / float(_HIDDEN)) + eps)

        # Block 0 output: BF16 + FP8 1x128
        ww0, ww1, ww2, ww3 = _ld_v4_u32(w_ptr + c0_b)
        wf0, wf1 = _unpack_bf16x2(ww0)
        wf2, wf3 = _unpack_bf16x2(ww1)
        wf4, wf5 = _unpack_bf16x2(ww2)
        wf6, wf7 = _unpack_bf16x2(ww3)
        y0 = s0 * rstd * wf0
        y1 = s1 * rstd * wf1
        y2 = s2 * rstd * wf2
        y3 = s3 * rstd * wf3
        y4 = s4 * rstd * wf4
        y5 = s5 * rstd * wf5
        y6 = s6 * rstd * wf6
        y7 = s7 * rstd * wf7
        yw0 = _pack_bf16x2(y0, y1)
        yw1 = _pack_bf16x2(y2, y3)
        yw2 = _pack_bf16x2(y4, y5)
        yw3 = _pack_bf16x2(y6, y7)
        _st_v4_u32(bf16_out_ptr + row_b + c0_b, yw0, yw1, yw2, yw3)
        q0, q1 = _unpack_bf16x2(yw0)
        q2, q3 = _unpack_bf16x2(yw1)
        q4, q5 = _unpack_bf16x2(yw2)
        q6, q7 = _unpack_bf16x2(yw3)
        eb0 = _quant8_and_store(q0, q1, q2, q3, q4, q5, q6, q7, fp8_row_base + cutlass.Int64(c0))
        if hlane == cutlass.Int32(0):
            s_eb[hw] = eb0

        # Block 1 output: BF16 + FP8 1x128
        ww0, ww1, ww2, ww3 = _ld_v4_u32(w_ptr + c1_b)
        wf0, wf1 = _unpack_bf16x2(ww0)
        wf2, wf3 = _unpack_bf16x2(ww1)
        wf4, wf5 = _unpack_bf16x2(ww2)
        wf6, wf7 = _unpack_bf16x2(ww3)
        y0 = t0 * rstd * wf0
        y1 = t1 * rstd * wf1
        y2 = t2 * rstd * wf2
        y3 = t3 * rstd * wf3
        y4 = t4 * rstd * wf4
        y5 = t5 * rstd * wf5
        y6 = t6 * rstd * wf6
        y7 = t7 * rstd * wf7
        yw0 = _pack_bf16x2(y0, y1)
        yw1 = _pack_bf16x2(y2, y3)
        yw2 = _pack_bf16x2(y4, y5)
        yw3 = _pack_bf16x2(y6, y7)
        _st_v4_u32(bf16_out_ptr + row_b + c1_b, yw0, yw1, yw2, yw3)
        q0, q1 = _unpack_bf16x2(yw0)
        q2, q3 = _unpack_bf16x2(yw1)
        q4, q5 = _unpack_bf16x2(yw2)
        q6, q7 = _unpack_bf16x2(yw3)
        eb1 = _quant8_and_store(q0, q1, q2, q3, q4, q5, q6, q7, fp8_row_base + cutlass.Int64(c1))
        if hlane == cutlass.Int32(0):
            s_eb[hw + cutlass.Int32(24)] = eb1

        cute.arch.barrier()
        if tidx < cutlass.Int32(12):
            base_b = tidx * cutlass.Int32(4)
            packed = (
                (s_eb[base_b] & cutlass.Int32(0xFF))
                | ((s_eb[base_b + cutlass.Int32(1)] & cutlass.Int32(0xFF)) << cutlass.Int32(8))
                | ((s_eb[base_b + cutlass.Int32(2)] & cutlass.Int32(0xFF)) << cutlass.Int32(16))
                | ((s_eb[base_b + cutlass.Int32(3)] & cutlass.Int32(0xFF)) << cutlass.Int32(24))
            )
            sf_base = cutlass.Int64(tidx) * cutlass.Int64(scale_ld)
            _st_u32(sf_out_ptr + (sf_base + row64) * cutlass.Int64(4), packed)
            if row == num_rows - cutlass.Int32(1):
                pad_r = num_rows
                while pad_r < scale_ld:
                    _st_u32(
                        sf_out_ptr + (sf_base + cutlass.Int64(pad_r)) * cutlass.Int64(4),
                        cutlass.Int32(0),
                    )
                    pad_r = pad_r + cutlass.Int32(1)
        if tidx == cutlass.Int32(0):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        a_ptr: cutlass.Int64,
        res_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        bf16_out_ptr: cutlass.Int64,
        fp8_out_ptr: cutlass.Int64,
        sf_out_ptr: cutlass.Int64,
        dev_anchor: cute.Tensor,
        num_rows: cutlass.Int32,
        scale_ld: cutlass.Int32,
        eps: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            a_ptr,
            res_ptr,
            w_ptr,
            bf16_out_ptr,
            fp8_out_ptr,
            sf_out_ptr,
            scale_ld,
            eps,
        ).launch(
            grid=(num_rows, 1, 1),
            block=(_NORM_THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )


def compile_silu_mul_fp8(device_index: int):
    cutlass.cuda.initialize_cuda_context(device_index)
    op = SiluAndMulFp8Quant()
    op.kernel.set_name_prefix(
        SiluAndMulFp8Quant.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    anchor = make_fake_compact_tensor(cutlass.Int32, (1,))
    i64 = cutlass.Int64(0)
    i32 = cutlass.Int32(0)
    return cute.compile(
        op, i64, i64, i64, anchor, i32, i32, i32, i32, stream, options="--enable-tvm-ffi"
    )


def compile_layernorm_fp8(device_index: int):
    cutlass.cuda.initialize_cuda_context(device_index)
    op = LayerNormFp8Quant()
    op.kernel.set_name_prefix(
        LayerNormFp8Quant.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    anchor = make_fake_compact_tensor(cutlass.Int32, (1,))
    i64 = cutlass.Int64(0)
    i32 = cutlass.Int32(0)
    return cute.compile(
        op,
        i64,
        i64,
        i64,
        i64,
        i64,
        anchor,
        i32,
        i32,
        cutlass.Float32(1e-6),
        stream,
        options="--enable-tvm-ffi",
    )


def compile_add_rmsnorm_fp8(device_index: int):
    cutlass.cuda.initialize_cuda_context(device_index)
    op = AddRmsnormFp8Quant()
    op.kernel.set_name_prefix(
        AddRmsnormFp8Quant.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    anchor = make_fake_compact_tensor(cutlass.Int32, (1,))
    i64 = cutlass.Int64(0)
    i32 = cutlass.Int32(0)
    return cute.compile(
        op,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        anchor,
        i32,
        i32,
        cutlass.Float32(1e-5),
        stream,
        options="--enable-tvm-ffi",
    )


class AddRmsnormDualNvfp4Fp8:
    """Fused in-place `residual += a`, `RMSNorm(6144)` + dual 1x128 FP8 and 1x16 NVFP4 quant."""

    @cute.kernel
    def kernel(
        self,
        a_ptr: cutlass.Int64,
        res_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        gscale_ptr: cutlass.Int64,
        bf16_out_ptr: cutlass.Int64,
        fp8_out_ptr: cutlass.Int64,
        sf_fp8_ptr: cutlass.Int64,
        fp4_out_ptr: cutlass.Int64,
        sf_fp4_ptr: cutlass.Int64,
        scale_ld: cutlass.Int32,
        eps: cutlass.Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        num_rows, _, _ = cute.arch.grid_dim()
        cute.arch.griddepcontrol_wait()

        gscale = _ld_f32(gscale_ptr)

        smem = cutlass.utils.SmemAllocator()
        s_sq = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((_NORM_WARPS,)), byte_alignment=16
        )
        s_eb = smem.allocate_tensor(cutlass.Int32, cute.make_layout((48,)), byte_alignment=16)

        warp_id = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        hw = tidx >> cutlass.Int32(4)
        hlane = tidx & cutlass.Int32(15)
        write_sf_fp4 = (hlane & cutlass.Int32(1)) == cutlass.Int32(0)

        row64 = cutlass.Int64(row)
        row_b = row64 * cutlass.Int64(_HIDDEN * 2)
        fp8_row_base = fp8_out_ptr + row64 * cutlass.Int64(_HIDDEN)
        fp4_row_base = fp4_out_ptr + row64 * cutlass.Int64(_HIDDEN // 2)
        sf_fp4_row_base = sf_fp4_ptr + row64 * cutlass.Int64(_HIDDEN // 16)

        c0 = hw * cutlass.Int32(128) + hlane * cutlass.Int32(8)
        c1 = c0 + cutlass.Int32(3072)
        c0_b = cutlass.Int64(c0) * cutlass.Int64(2)
        c1_b = cutlass.Int64(c1) * cutlass.Int64(2)

        aw0, aw1, aw2, aw3 = _ld_v4_u32(a_ptr + row_b + c0_b)
        rw0, rw1, rw2, rw3 = _ld_v4_u32(res_ptr + row_b + c0_b)
        af0, af1 = _unpack_bf16x2(aw0)
        af2, af3 = _unpack_bf16x2(aw1)
        af4, af5 = _unpack_bf16x2(aw2)
        af6, af7 = _unpack_bf16x2(aw3)
        rf0, rf1 = _unpack_bf16x2(rw0)
        rf2, rf3 = _unpack_bf16x2(rw1)
        rf4, rf5 = _unpack_bf16x2(rw2)
        rf6, rf7 = _unpack_bf16x2(rw3)
        s0 = af0 + rf0
        s1 = af1 + rf1
        s2 = af2 + rf2
        s3 = af3 + rf3
        s4 = af4 + rf4
        s5 = af5 + rf5
        s6 = af6 + rf6
        s7 = af7 + rf7
        _st_v4_u32(
            res_ptr + row_b + c0_b,
            _pack_bf16x2(s0, s1),
            _pack_bf16x2(s2, s3),
            _pack_bf16x2(s4, s5),
            _pack_bf16x2(s6, s7),
        )

        aw0, aw1, aw2, aw3 = _ld_v4_u32(a_ptr + row_b + c1_b)
        rw0, rw1, rw2, rw3 = _ld_v4_u32(res_ptr + row_b + c1_b)
        af0, af1 = _unpack_bf16x2(aw0)
        af2, af3 = _unpack_bf16x2(aw1)
        af4, af5 = _unpack_bf16x2(aw2)
        af6, af7 = _unpack_bf16x2(aw3)
        rf0, rf1 = _unpack_bf16x2(rw0)
        rf2, rf3 = _unpack_bf16x2(rw1)
        rf4, rf5 = _unpack_bf16x2(rw2)
        rf6, rf7 = _unpack_bf16x2(rw3)
        t0 = af0 + rf0
        t1 = af1 + rf1
        t2 = af2 + rf2
        t3 = af3 + rf3
        t4 = af4 + rf4
        t5 = af5 + rf5
        t6 = af6 + rf6
        t7 = af7 + rf7
        _st_v4_u32(
            res_ptr + row_b + c1_b,
            _pack_bf16x2(t0, t1),
            _pack_bf16x2(t2, t3),
            _pack_bf16x2(t4, t5),
            _pack_bf16x2(t6, t7),
        )

        lsq = (
            s0 * s0
            + s1 * s1
            + s2 * s2
            + s3 * s3
            + s4 * s4
            + s5 * s5
            + s6 * s6
            + s7 * s7
            + t0 * t0
            + t1 * t1
            + t2 * t2
            + t3 * t3
            + t4 * t4
            + t5 * t5
            + t6 * t6
            + t7 * t7
        )
        wsq = _warp_sum_f32(lsq)
        if lane == cutlass.Int32(0):
            s_sq[warp_id] = wsq
        cute.arch.barrier()

        tot_sq = cutlass.Float32(0.0)
        for wi in cutlass.range_constexpr(_NORM_WARPS):
            tot_sq = tot_sq + s_sq[wi]
        rstd = _rsqrt_f32(tot_sq * cutlass.Float32(1.0 / float(_HIDDEN)) + eps)

        # Block 0: BF16 + FP8 1x128 + NVFP4 1x16
        ww0, ww1, ww2, ww3 = _ld_v4_u32(w_ptr + c0_b)
        wf0, wf1 = _unpack_bf16x2(ww0)
        wf2, wf3 = _unpack_bf16x2(ww1)
        wf4, wf5 = _unpack_bf16x2(ww2)
        wf6, wf7 = _unpack_bf16x2(ww3)
        yw0 = _pack_bf16x2(s0 * rstd * wf0, s1 * rstd * wf1)
        yw1 = _pack_bf16x2(s2 * rstd * wf2, s3 * rstd * wf3)
        yw2 = _pack_bf16x2(s4 * rstd * wf4, s5 * rstd * wf5)
        yw3 = _pack_bf16x2(s6 * rstd * wf6, s7 * rstd * wf7)
        _st_v4_u32(bf16_out_ptr + row_b + c0_b, yw0, yw1, yw2, yw3)
        q0, q1 = _unpack_bf16x2(yw0)
        q2, q3 = _unpack_bf16x2(yw1)
        q4, q5 = _unpack_bf16x2(yw2)
        q6, q7 = _unpack_bf16x2(yw3)
        eb0 = _quant8_dual_and_store(
            q0,
            q1,
            q2,
            q3,
            q4,
            q5,
            q6,
            q7,
            gscale,
            fp8_row_base + cutlass.Int64(c0),
            fp4_row_base + cutlass.Int64(c0 >> cutlass.Int32(1)),
            sf_fp4_row_base + cutlass.Int64(c0 >> cutlass.Int32(4)),
            write_sf_fp4,
        )
        if hlane == cutlass.Int32(0):
            s_eb[hw] = eb0

        # Block 1: BF16 + FP8 1x128 + NVFP4 1x16
        ww0, ww1, ww2, ww3 = _ld_v4_u32(w_ptr + c1_b)
        wf0, wf1 = _unpack_bf16x2(ww0)
        wf2, wf3 = _unpack_bf16x2(ww1)
        wf4, wf5 = _unpack_bf16x2(ww2)
        wf6, wf7 = _unpack_bf16x2(ww3)
        yw0 = _pack_bf16x2(t0 * rstd * wf0, t1 * rstd * wf1)
        yw1 = _pack_bf16x2(t2 * rstd * wf2, t3 * rstd * wf3)
        yw2 = _pack_bf16x2(t4 * rstd * wf4, t5 * rstd * wf5)
        yw3 = _pack_bf16x2(t6 * rstd * wf6, t7 * rstd * wf7)
        _st_v4_u32(bf16_out_ptr + row_b + c1_b, yw0, yw1, yw2, yw3)
        q0, q1 = _unpack_bf16x2(yw0)
        q2, q3 = _unpack_bf16x2(yw1)
        q4, q5 = _unpack_bf16x2(yw2)
        q6, q7 = _unpack_bf16x2(yw3)
        eb1 = _quant8_dual_and_store(
            q0,
            q1,
            q2,
            q3,
            q4,
            q5,
            q6,
            q7,
            gscale,
            fp8_row_base + cutlass.Int64(c1),
            fp4_row_base + cutlass.Int64(c1 >> cutlass.Int32(1)),
            sf_fp4_row_base + cutlass.Int64(c1 >> cutlass.Int32(4)),
            write_sf_fp4,
        )
        if hlane == cutlass.Int32(0):
            s_eb[hw + cutlass.Int32(24)] = eb1

        cute.arch.barrier()
        if tidx < cutlass.Int32(12):
            base_b = tidx * cutlass.Int32(4)
            packed = (
                (s_eb[base_b] & cutlass.Int32(0xFF))
                | ((s_eb[base_b + cutlass.Int32(1)] & cutlass.Int32(0xFF)) << cutlass.Int32(8))
                | ((s_eb[base_b + cutlass.Int32(2)] & cutlass.Int32(0xFF)) << cutlass.Int32(16))
                | ((s_eb[base_b + cutlass.Int32(3)] & cutlass.Int32(0xFF)) << cutlass.Int32(24))
            )
            sf_base = cutlass.Int64(tidx) * cutlass.Int64(scale_ld)
            _st_u32(sf_fp8_ptr + (sf_base + row64) * cutlass.Int64(4), packed)
            if row == num_rows - cutlass.Int32(1):
                pad_r = num_rows
                while pad_r < scale_ld:
                    _st_u32(
                        sf_fp8_ptr + (sf_base + cutlass.Int64(pad_r)) * cutlass.Int64(4),
                        cutlass.Int32(0),
                    )
                    pad_r = pad_r + cutlass.Int32(1)
        if tidx == cutlass.Int32(0):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        a_ptr: cutlass.Int64,
        res_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        gscale_ptr: cutlass.Int64,
        bf16_out_ptr: cutlass.Int64,
        fp8_out_ptr: cutlass.Int64,
        sf_fp8_ptr: cutlass.Int64,
        fp4_out_ptr: cutlass.Int64,
        sf_fp4_ptr: cutlass.Int64,
        dev_anchor: cute.Tensor,
        num_rows: cutlass.Int32,
        scale_ld: cutlass.Int32,
        eps: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            a_ptr,
            res_ptr,
            w_ptr,
            gscale_ptr,
            bf16_out_ptr,
            fp8_out_ptr,
            sf_fp8_ptr,
            fp4_out_ptr,
            sf_fp4_ptr,
            scale_ld,
            eps,
        ).launch(
            grid=(num_rows, 1, 1),
            block=(_NORM_THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )


def compile_add_rmsnorm_dual_nvfp4_fp8(device_index: int):
    cutlass.cuda.initialize_cuda_context(device_index)
    op = AddRmsnormDualNvfp4Fp8()
    op.kernel.set_name_prefix(
        AddRmsnormDualNvfp4Fp8.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    anchor = make_fake_compact_tensor(cutlass.Int32, (1,))
    i64 = cutlass.Int64(0)
    i32 = cutlass.Int32(0)
    return cute.compile(
        op,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        i64,
        anchor,
        i32,
        i32,
        cutlass.Float32(1e-5),
        stream,
        options="--enable-tvm-ffi",
    )
