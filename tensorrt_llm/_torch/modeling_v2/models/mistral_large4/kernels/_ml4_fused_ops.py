# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SM103 MoE front-end, shared-expert, and tail CuTe DSL kernels for Mistral-Large-4.

Includes:
- `fused_router_topk_nvfp4_quant`: 1-launch (high-M after cuBLAS) or 2-stage PDL (low-M)
  BF16 router GEMV + exact top-4 softmax-renorm + native Blackwell NVFP4 quantization
  (linear or 128x4 swizzled scales).
- `fused_swiglu_fp8_quant`: single-launch SwiGLU + 1x128 packed UE8M0 FP8 quantization
  (MN-major int32 packed scales matching `fp8_quantize_1x128_packed_ue8m0`).
- `fused_add_shared_residual_rmsnorm`: single-launch DEP4 tail
  (`residual += routed + shared; out = rmsnorm(residual) * weight`).
- `fused_fp8_shared_expert_low_m`: SM103 low-M fused FP8 shared expert (`M <= 16`)
  using `FusedFp8QuantGemv` with fused split-K reduce + SwiGLU.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils.smem_allocator import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.utils import (
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm

Int32 = cutlass.Int32
Int64 = cutlass.Int64
Uint8 = cutlass.Uint8
Uint32 = cutlass.Uint32
Float32 = cutlass.Float32
BFloat16 = cutlass.BFloat16

_HIDDEN = 6144
_NUM_EXPERTS = 128
_TOP_K = 4
_SF_VEC = 16


def _asm(
    result_type, operands, code: str, constraints: str, loc, ip, *, side_effects: bool = False
):
    return llvm.inline_asm(
        result_type,
        [op.ir_value(loc=loc, ip=ip) for op in operands],
        code,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_v4_b32(addr: Int64, *, loc=None, ip=None):
    st = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side_effects=True,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), st, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_v4_b32_noalloc(addr: Int64, *, loc=None, ip=None):
    st = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr],
        "ld.global.nc.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side_effects=True,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), st, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _st_v4_b32(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [addr, w0, w1, w2, w3],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _st_v2_b32(addr: Int64, w0: Int32, w1: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [addr, w0, w1],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _st_u8(addr: Int64, v: Int32, *, loc=None, ip=None):
    _asm(None, [addr, v], "st.global.u8 [$0], $1;", "l,r", loc, ip, side_effects=True)


@dsl_user_op
def _bf16x2_to_f32x2(word: Int32, *, loc=None, ip=None):
    st = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [word],
        "{\n.reg .b32 lo, hi;\nshl.b32 lo, $2, 16;\nand.b32 hi, $2, 0xffff0000;\n"
        "mov.b32 $0, lo;\nmov.b32 $1, hi;\n}",
        "=f,=f,r",
        loc,
        ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), st, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), st, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _f32x2_to_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [a, b], "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", loc, ip))


@dsl_user_op
def _bf16x2_dot_f32(a: Int32, b: Int32, acc: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [a, b, acc],
            "{\n.reg .b32 a0, a1, b0, b1;\n.reg .f32 fa0, fa1, fb0, fb1, t;\n"
            "shl.b32 a0, $1, 16; and.b32 a1, $1, 0xffff0000;\n"
            "shl.b32 b0, $2, 16; and.b32 b1, $2, 0xffff0000;\n"
            "mov.b32 fa0, a0; mov.b32 fa1, a1; mov.b32 fb0, b0; mov.b32 fb1, b1;\n"
            "fma.rn.f32 t, fa0, fb0, $3;\nfma.rn.f32 $0, fa1, fb1, t;\n}",
            "=f,r,r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _abs_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [x], "abs.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [a, b], "max.f32 $0, $1, $2;", "=f,f,f", loc, ip))


@dsl_user_op
def _rcp_approx_ftz(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [x], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _rsqrt_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [x], "rsqrt.approx.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _ex2_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [x], "ex2.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _to_e4m3_u32(val: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [val],
            "{\n.reg .b16 p;\ncvt.rn.satfinite.e4m3x2.f32 p, 0f00000000, $1;\ncvt.u32.u16 $0, p;\n}",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _e4m3_u32_to_f32(code: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [code],
            "{\n.reg .b16 p, lo, hi;\n.reg .b32 h;\ncvt.u16.u32 p, $1;\n"
            "cvt.rn.f16x2.e4m3x2 h, p;\nmov.b32 {lo, hi}, h;\ncvt.f32.f16 $0, lo;\n}",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _to_e2m1x8(v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Float32(v) for v in (v0, v1, v2, v3, v4, v5, v6, v7)],
            "{\n.reg .b8 b0, b1, b2, b3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;\n"
            "mov.b32 $0, {b0, b1, b2, b3};\n}",
            "=r,f,f,f,f,f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _to_e4m3x4(v0, v1, v2, v3, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Float32(v) for v in (v0, v1, v2, v3)],
            "{\n.reg .b16 lo, hi;\n"
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
            "mov.b32 $0, {lo, hi};\n}",
            "=r,f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ue8m0_exp_byte(amax: Float32, *, loc=None, ip=None) -> Int32:
    """Exact ceil(log2(max(amax, 1e-10) / 448.0)) + 127, clamped to [0, 254]."""
    return Int32(
        _asm(
            T.i32(),
            [amax],
            "{\n.reg .f32 a, q;\n.reg .b32 bits, mant, exp, inc;\n.reg .pred p;\n"
            "max.f32 a, $1, 0f2edbe6ff;\n"  # 1e-10f
            "div.rn.f32 q, a, 0f43e00000;\n"  # / 448.0f
            "mov.b32 bits, q;\n"
            "and.b32 mant, bits, 0x007fffff;\n"
            "setp.ne.u32 p, mant, 0;\n"
            "selp.u32 inc, 1, 0, p;\n"
            "shr.u32 exp, bits, 23;\n"
            "add.u32 exp, exp, inc;\n"
            "min.u32 $0, exp, 254;\n}",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _exp_byte_to_rcp_f32(exp_byte: Int32, *, loc=None, ip=None) -> Float32:
    """Return 2^(-(exp_byte - 127)) = 2^(127 - exp_byte) as float32."""
    return Float32(
        _asm(
            T.f32(),
            [exp_byte],
            "{\n.reg .u32 inv, bits;\n"
            "sub.u32 inv, 254, $1;\n"
            "shl.b32 bits, inv, 23;\n"
            "mov.b32 $0, bits;\n}",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _shfl_down_f32(val: Float32, delta: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [val, delta],
            "shfl.sync.down.b32 $0, $1, $2, 31, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _shfl_xor_f32(val: Float32, mask: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [val, mask],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _shfl_xor_i32(val: Int32, mask: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [val, mask],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _shfl_idx_f32(val: Float32, lane: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [val, lane],
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
        )
    )


# ---------------------------------------------------------------------------
# 1a. Low-M Router GEMV (128 CTAs = 1 expert per CTA, reads 1.57 MB at ~6 TB/s)
# ---------------------------------------------------------------------------


class ML4RouterGemvLowM:
    """Computes `logits [M, 128] fp32 = x [M, 6144] bf16 @ gate_w [128, 6144].T` for M <= 32."""

    def __init__(self, m_static: int, hidden: int = _HIDDEN):
        self.m_static = m_static
        self.hidden = hidden
        self.threads = 256  # 8 warps, each processes 16B (8 bf16) -> 2048 elems/iter, 3 iters!

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,  # [M, H] bf16
        w: cute.Tensor,  # [128, H] bf16
        logits: cute.Tensor,  # [M, 128] fp32
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        e, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        # 8 warps * m_static partial sums
        s_part = smem.allocate_tensor(
            Float32,
            cute.make_layout((8, self.m_static), stride=(self.m_static, 1)),
            byte_alignment=16,
        )

        x_base = x.iterator.toint()
        w_base = w.iterator.toint() + Int64(e) * Int64(self.hidden * 2)
        iters = self.hidden // (self.threads * 8)  # 6144 / 2048 = 3

        # Load all 3 weight chunks for this thread into registers first (reused across all M tokens!)
        w_regs = []
        for it in cutlass.range_constexpr(iters):
            off = Int64((it * self.threads + tid) * 16)
            w_regs.append(_ld_v4_b32_noalloc(w_base + off))

        for r in cutlass.range_constexpr(self.m_static):
            acc = Float32(0.0)
            row_base = x_base + Int64(r) * Int64(self.hidden * 2)
            for it in cutlass.range_constexpr(iters):
                off = Int64((it * self.threads + tid) * 16)
                xv = _ld_v4_b32(row_base + off)
                wv = w_regs[it]
                acc = _bf16x2_dot_f32(xv[0], wv[0], acc)
                acc = _bf16x2_dot_f32(xv[1], wv[1], acc)
                acc = _bf16x2_dot_f32(xv[2], wv[2], acc)
                acc = _bf16x2_dot_f32(xv[3], wv[3], acc)

            # Warp reduction
            acc = acc + _shfl_xor_f32(acc, Int32(16))
            acc = acc + _shfl_xor_f32(acc, Int32(8))
            acc = acc + _shfl_xor_f32(acc, Int32(4))
            acc = acc + _shfl_xor_f32(acc, Int32(2))
            acc = acc + _shfl_xor_f32(acc, Int32(1))
            if lane == Int32(0):
                s_part[warp, r] = acc

        cute.arch.barrier()

        # First m_static threads reduce 8 warps and store logits[r, e]
        if tid < Int32(self.m_static):
            s = Float32(0.0)
            for wp in cutlass.range_constexpr(8):
                s = s + s_part[wp, tid]
            logits[tid, e] = s

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, logits: cute.Tensor, stream: cuda.CUstream):
        self.kernel(x, w, logits).launch(
            grid=(_NUM_EXPERTS, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4RouterGemvLowM.kernel.set_name_prefix(
    ML4RouterGemvLowM.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# 1b. Fused Top-4 Softmax-Renorm + Native SM103 NVFP4 Quantize (linear or 128x4 swizzled)
# ---------------------------------------------------------------------------


class ML4TopKQuantFused:
    """One CTA per token: Warp 0 does exact top-4 softmax-renorm over 128 logits while
    all 128 threads quantize `x[row, :6144]` to NVFP4 (3 groups of 16 per thread = 384 groups).
    """

    def __init__(self, hidden: int, swizzled_sf: bool, bf16_weights: bool):
        self.hidden = hidden
        self.swizzled_sf = swizzled_sf
        self.bf16_weights = bf16_weights
        self.threads = 128  # 384 groups / 128 threads = 3 groups per thread
        self.groups = hidden // _SF_VEC  # 384
        self.col_tiles = self.groups // 4  # 96

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,  # [M, 128] fp32
        x: cute.Tensor,  # [M, H] bf16
        gscale: cute.Tensor,  # [1] fp32
        out_ids: cute.Tensor,  # [M, 4] int32
        out_w: cute.Tensor,  # [M, 4] bf16 or fp32
        out_xq: cute.Tensor,  # [M, H//2] uint8
        out_xs: cute.Tensor,  # flat uint8 (linear [M*384] or swizzled [ceil(M/128)*128*384])
        m_rows: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()

        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        # ---- NVFP4 Quantization across all 128 threads (3 groups of 16 per thread) ----
        gs = gscale[Int32(0)]
        x_row_ptr = x.iterator.toint() + Int64(row) * Int64(self.hidden * 2)
        xq_row_ptr = out_xq.iterator.toint() + Int64(row) * Int64(self.hidden // 2)
        xs_base_ptr = out_xs.iterator.toint()

        row_tile = row >> Int32(7)
        r_in = row & Int32(127)
        outer = r_in & Int32(31)
        inner = r_in >> Int32(5)

        for gi in cutlass.range_constexpr(3):
            g = tid + Int32(gi * 128)  # 0..383
            # Load 16 bf16 = 32 bytes = two 16B loads
            p0 = x_row_ptr + Int64(g) * Int64(32)
            v0 = _ld_v4_b32(p0)
            v1 = _ld_v4_b32(p0 + Int64(16))

            f0, f1 = _bf16x2_to_f32x2(v0[0])
            f2, f3 = _bf16x2_to_f32x2(v0[1])
            f4, f5 = _bf16x2_to_f32x2(v0[2])
            f6, f7 = _bf16x2_to_f32x2(v0[3])
            f8, f9 = _bf16x2_to_f32x2(v1[0])
            f10, f11 = _bf16x2_to_f32x2(v1[1])
            f12, f13 = _bf16x2_to_f32x2(v1[2])
            f14, f15 = _bf16x2_to_f32x2(v1[3])

            # Group amax
            m0 = _max_f32(_abs_f32(f0), _abs_f32(f1))
            m1 = _max_f32(_abs_f32(f2), _abs_f32(f3))
            m2 = _max_f32(_abs_f32(f4), _abs_f32(f5))
            m3 = _max_f32(_abs_f32(f6), _abs_f32(f7))
            m4 = _max_f32(_abs_f32(f8), _abs_f32(f9))
            m5 = _max_f32(_abs_f32(f10), _abs_f32(f11))
            m6 = _max_f32(_abs_f32(f12), _abs_f32(f13))
            m7 = _max_f32(_abs_f32(f14), _abs_f32(f15))
            amax = _max_f32(
                _max_f32(_max_f32(m0, m1), _max_f32(m2, m3)),
                _max_f32(_max_f32(m4, m5), _max_f32(m6, m7)),
            )

            sf_val = gs * (amax * _rcp_approx_ftz(Float32(6.0)))
            sf_code = _to_e4m3_u32(sf_val)
            sf_f32 = _e4m3_u32_to_f32(sf_code)
            inv_scale = Float32(0.0)
            if sf_f32 != Float32(0.0):
                inv_scale = gs * _rcp_approx_ftz(sf_f32)

            q0 = _to_e2m1x8(
                f0 * inv_scale,
                f1 * inv_scale,
                f2 * inv_scale,
                f3 * inv_scale,
                f4 * inv_scale,
                f5 * inv_scale,
                f6 * inv_scale,
                f7 * inv_scale,
            )
            q1 = _to_e2m1x8(
                f8 * inv_scale,
                f9 * inv_scale,
                f10 * inv_scale,
                f11 * inv_scale,
                f12 * inv_scale,
                f13 * inv_scale,
                f14 * inv_scale,
                f15 * inv_scale,
            )
            _st_v2_b32(xq_row_ptr + Int64(g) * Int64(8), q0, q1)

            if cutlass.const_expr(self.swizzled_sf):
                col_tile = g >> Int32(2)
                c_in = g & Int32(3)
                sw_idx = (
                    (Int64(row_tile) * Int64(self.col_tiles) + Int64(col_tile)) * Int64(32)
                    + Int64(outer)
                ) * Int64(16) + Int64(inner * Int32(4) + c_in)
                _st_u8(xs_base_ptr + sw_idx, sf_code)
            else:
                _st_u8(xs_base_ptr + Int64(row) * Int64(self.groups) + Int64(g), sf_code)

        # ---- Top-4 Softmax-Renorm on Warp 0 (32 lanes x 4 experts = 128 experts) ----
        # Because softmax(logits)[top4] / sum(softmax(logits)[top4]) == softmax(logits[top4]),
        # we find exact top-4 logits (lower expert ID wins ties, matching renorm_moe_routing_op)
        # and evaluate softmax on just those 4 values!
        if warp == Int32(0):
            lv0 = logits[row, lane]
            lv1 = logits[row, lane + Int32(32)]
            lv2 = logits[row, lane + Int32(64)]
            lv3 = logits[row, lane + Int32(96)]
            i0 = lane
            i1 = lane + Int32(32)
            i2 = lane + Int32(64)
            i3 = lane + Int32(96)

            top_vals = []
            top_ids = []
            neg_inf = Float32(-3.402823466e38)

            for _k in cutlass.range_constexpr(_TOP_K):
                # Best among this lane's 4 candidates (strictly greater, or equal with smaller id)
                bv = lv0
                bi = i0
                if (lv1 > bv) or (lv1 == bv and i1 < bi):
                    bv = lv1
                    bi = i1
                if (lv2 > bv) or (lv2 == bv and i2 < bi):
                    bv = lv2
                    bi = i2
                if (lv3 > bv) or (lv3 == bv and i3 < bi):
                    bv = lv3
                    bi = i3

                # Warp-wide butterfly argmax (lower id wins ties)
                for shift in cutlass.range_constexpr(5):
                    mask = Int32(16 >> shift)
                    ov = _shfl_xor_f32(bv, mask)
                    oi = _shfl_xor_i32(bi, mask)
                    if (ov > bv) or (ov == bv and oi < bi):
                        bv = ov
                        bi = oi

                top_vals.append(bv)
                top_ids.append(bi)

                # Mask out winning expert in its owning lane
                if i0 == bi:
                    lv0 = neg_inf
                if i1 == bi:
                    lv1 = neg_inf
                if i2 == bi:
                    lv2 = neg_inf
                if i3 == bi:
                    lv3 = neg_inf

            if lane == Int32(0):
                # Exact softmax over top-4 values: exp(v - max) using ex2(log2(e) * (v - max))
                log2e = Float32(1.4426950408889634)
                vmax = top_vals[0]
                e0 = Float32(1.0)
                e1 = _ex2_approx((top_vals[1] - vmax) * log2e)
                e2 = _ex2_approx((top_vals[2] - vmax) * log2e)
                e3 = _ex2_approx((top_vals[3] - vmax) * log2e)
                inv_sum = Float32(1.0) / (e0 + e1 + e2 + e3)

                out_ids[row, Int32(0)] = top_ids[0]
                out_ids[row, Int32(1)] = top_ids[1]
                out_ids[row, Int32(2)] = top_ids[2]
                out_ids[row, Int32(3)] = top_ids[3]

                w0 = e0 * inv_sum
                w1 = e1 * inv_sum
                w2 = e2 * inv_sum
                w3 = e3 * inv_sum
                if cutlass.const_expr(self.bf16_weights):
                    out_w[row, Int32(0)] = w0.to(BFloat16)
                    out_w[row, Int32(1)] = w1.to(BFloat16)
                    out_w[row, Int32(2)] = w2.to(BFloat16)
                    out_w[row, Int32(3)] = w3.to(BFloat16)
                else:
                    out_w[row, Int32(0)] = w0
                    out_w[row, Int32(1)] = w1
                    out_w[row, Int32(2)] = w2
                    out_w[row, Int32(3)] = w3

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        x: cute.Tensor,
        gscale: cute.Tensor,
        out_ids: cute.Tensor,
        out_w: cute.Tensor,
        out_xq: cute.Tensor,
        out_xs: cute.Tensor,
        m_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(logits, x, gscale, out_ids, out_w, out_xq, out_xs, m_rows).launch(
            grid=(m_rows, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4TopKQuantFused.kernel.set_name_prefix(
    ML4TopKQuantFused.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@lru_cache(maxsize=64)
def _compile_router_gemv(m_static: int, hidden: int, device: int):
    x = make_fake_compact_tensor(
        BFloat16, (m_static, hidden), stride_order=(1, 0), assumed_align=16
    )
    w = make_fake_compact_tensor(
        BFloat16, (_NUM_EXPERTS, hidden), stride_order=(1, 0), assumed_align=16
    )
    logits = make_fake_compact_tensor(
        Float32, (m_static, _NUM_EXPERTS), stride_order=(1, 0), assumed_align=16
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        ML4RouterGemvLowM(m_static, hidden),
        x,
        w,
        logits,
        stream,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=16)
def _compile_topk_quant(hidden: int, swizzled_sf: bool, bf16_weights: bool, device: int):
    m = cute.sym_int32()
    xs_len = cute.sym_int64()
    w_dtype = BFloat16 if bf16_weights else Float32
    logits = make_fake_compact_tensor(
        Float32, (m, _NUM_EXPERTS), stride_order=(1, 0), assumed_align=16
    )
    x = make_fake_compact_tensor(BFloat16, (m, hidden), stride_order=(1, 0), assumed_align=16)
    gs = make_fake_compact_tensor(Float32, (1,), stride_order=(0,), assumed_align=4)
    ids = make_fake_compact_tensor(Int32, (m, _TOP_K), stride_order=(1, 0), assumed_align=16)
    ws = make_fake_compact_tensor(w_dtype, (m, _TOP_K), stride_order=(1, 0), assumed_align=8)
    xq = make_fake_compact_tensor(Uint8, (m, hidden // 2), stride_order=(1, 0), assumed_align=16)
    xs = make_fake_compact_tensor(Uint8, (xs_len,), stride_order=(0,), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        ML4TopKQuantFused(hidden, swizzled_sf, bf16_weights),
        logits,
        x,
        gs,
        ids,
        ws,
        xq,
        xs,
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )


def fused_router_topk_nvfp4_quant(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    gscale: torch.Tensor,
    *,
    swizzled_sf: bool = False,
    weights_dtype: torch.dtype = torch.bfloat16,
    out_xq: Optional[torch.Tensor] = None,
    out_xs: Optional[torch.Tensor] = None,
    out_ids: Optional[torch.Tensor] = None,
    out_w: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused router GEMM + exact top-4 softmax-renorm + native SM103 NVFP4 quantize.

    Returns `(ids [M, 4] int32, weights [M, 4], xq [M, H//2] uint8, xs uint8)`.
    When `swizzled_sf=True`, `xs` is flat `[ceil(M/128)*128 * (H//16)]` in 128x4 layout.
    When `swizzled_sf=False`, `xs` is `[M, H//16]` row-major uint8.
    """
    m, h = x.shape
    dev = x.device
    if m == 0:
        ids = torch.empty((0, _TOP_K), dtype=torch.int32, device=dev)
        w = torch.empty((0, _TOP_K), dtype=weights_dtype, device=dev)
        xq = torch.empty((0, h // 2), dtype=torch.uint8, device=dev)
        xs = torch.empty((0, h // _SF_VEC), dtype=torch.uint8, device=dev)
        return ids, w, xq, xs

    if m <= 32:
        logits = torch.empty((m, _NUM_EXPERTS), dtype=torch.float32, device=dev)
        _compile_router_gemv(m, h, dev.index)(x, gate_w, logits)
    else:
        logits = cublas_mm(x, gate_w.t(), None, torch.float32)

    if out_ids is None:
        out_ids = torch.empty((m, _TOP_K), dtype=torch.int32, device=dev)
    if out_w is None:
        out_w = torch.empty((m, _TOP_K), dtype=weights_dtype, device=dev)
    if out_xq is None:
        out_xq = torch.empty((m, h // 2), dtype=torch.uint8, device=dev)
    if out_xs is None:
        if swizzled_sf:
            padded_m = ((m + 127) // 128) * 128
            out_xs_flat = torch.empty((padded_m * (h // _SF_VEC),), dtype=torch.uint8, device=dev)
        else:
            out_xs_flat = torch.empty((m * (h // _SF_VEC),), dtype=torch.uint8, device=dev)
    else:
        out_xs_flat = out_xs.reshape(-1)

    fn = _compile_topk_quant(h, swizzled_sf, weights_dtype == torch.bfloat16, dev.index)
    fn(logits, x, gscale, out_ids, out_w, out_xq, out_xs_flat, m)

    if swizzled_sf:
        return out_ids, out_w, out_xq, out_xs_flat
    return out_ids, out_w, out_xq, out_xs_flat.view(m, h // _SF_VEC)


# ---------------------------------------------------------------------------
# 2. Fused SwiGLU + 1x128 Packed UE8M0 FP8 Quantize (for Shared Expert)
# ---------------------------------------------------------------------------


class ML4FusedSwiGLUFP8Quant:
    """Single-launch `silu(gate) * up` -> FP8 E4M3 codes + MN-major packed UE8M0 int32 scales.

    One warp processes one row x 512 columns (4 consecutive 128-element blocks = 1 packed int32
    scale word); 4 warps per CTA process 4 rows simultaneously.
    """

    def __init__(self, inter: int):
        assert inter % 512 == 0, f"inter={inter} must be a multiple of 512"
        self.inter = inter
        self.scale_cols = inter // 512

    @cute.kernel
    def kernel(
        self,
        gate_up: cute.Tensor,  # [M, 2*I] bf16
        codes: cute.Tensor,  # [M, I] uint8 (view of float8_e4m3fn)
        scales: cute.Tensor,  # flat [scale_cols * align(M, 4)] int32
        m_rows: Int32,
        m_stride: Int32,  # align(M, 4)
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)  # 0..3 -> 4 rows per CTA

        row = by * Int32(4) + warp
        if row < m_rows:
            sc_col = bx  # 0 .. scale_cols-1; covers 512 output columns
            gu_base = gate_up.iterator.toint() + Int64(row) * Int64(self.inter * 4)
            c_base = codes.iterator.toint() + Int64(row) * Int64(self.inter)

            packed_exp = Int32(0)
            log2e = Float32(1.4426950408889634)

            for blk in cutlass.range_constexpr(4):
                col0 = sc_col * Int32(512) + Int32(blk * 128) + lane * Int32(4)
                # Load 4 gate bf16 (8 bytes) and 4 up bf16 (8 bytes)
                gp = gu_base + Int64(col0) * Int64(2)
                up = gu_base + Int64(self.inter + col0) * Int64(2)

                # Use 64-bit loads via inline asm for clean 8B vectorized reads
                g_w = _asm_ld_v2_b32(gp)
                u_w = _asm_ld_v2_b32(up)

                g0, g1 = _bf16x2_to_f32x2(g_w[0])
                g2, g3 = _bf16x2_to_f32x2(g_w[1])
                u0, u1 = _bf16x2_to_f32x2(u_w[0])
                u2, u3 = _bf16x2_to_f32x2(u_w[1])

                # silu(g) * u = (g / (1 + exp(-g))) * u
                s0 = (g0 * _rcp_approx_ftz(Float32(1.0) + _ex2_approx(-g0 * log2e))) * u0
                s1 = (g1 * _rcp_approx_ftz(Float32(1.0) + _ex2_approx(-g1 * log2e))) * u1
                s2 = (g2 * _rcp_approx_ftz(Float32(1.0) + _ex2_approx(-g2 * log2e))) * u2
                s3 = (g3 * _rcp_approx_ftz(Float32(1.0) + _ex2_approx(-g3 * log2e))) * u3

                amax = _max_f32(
                    _max_f32(_abs_f32(s0), _abs_f32(s1)),
                    _max_f32(_abs_f32(s2), _abs_f32(s3)),
                )
                # Warp-wide max across all 32 lanes (= 128 elements)
                amax = _max_f32(amax, _shfl_xor_f32(amax, Int32(16)))
                amax = _max_f32(amax, _shfl_xor_f32(amax, Int32(8)))
                amax = _max_f32(amax, _shfl_xor_f32(amax, Int32(4)))
                amax = _max_f32(amax, _shfl_xor_f32(amax, Int32(2)))
                amax = _max_f32(amax, _shfl_xor_f32(amax, Int32(1)))

                eb = _ue8m0_exp_byte(amax)
                inv_s = _exp_byte_to_rcp_f32(eb)
                qword = _to_e4m3x4(s0 * inv_s, s1 * inv_s, s2 * inv_s, s3 * inv_s)
                _asm_st_b32(c_base + Int64(col0), qword)

                packed_exp = packed_exp | (eb << Int32(blk * 8))

            if lane == Int32(0):
                scales[Int64(sc_col) * Int64(m_stride) + Int64(row)] = packed_exp

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        gate_up: cute.Tensor,
        codes: cute.Tensor,
        scales: cute.Tensor,
        m_rows: Int32,
        m_stride: Int32,
        stream: cuda.CUstream,
    ):
        grid_y = (m_rows + Int32(3)) >> Int32(2)
        self.kernel(gate_up, codes, scales, m_rows, m_stride).launch(
            grid=(self.scale_cols, grid_y, 1),
            block=(128, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )


@dsl_user_op
def _asm_ld_v2_b32(addr: Int64, *, loc=None, ip=None):
    st = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [addr],
        "ld.global.nc.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        loc,
        ip,
        side_effects=True,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), st, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), st, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _asm_st_b32(addr: Int64, w: Int32, *, loc=None, ip=None):
    _asm(None, [addr, w], "st.global.b32 [$0], $1;", "l,r", loc, ip, side_effects=True)


ML4FusedSwiGLUFP8Quant.kernel.set_name_prefix(
    ML4FusedSwiGLUFP8Quant.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@lru_cache(maxsize=8)
def _compile_swiglu_fp8_quant(inter: int, device: int):
    m = cute.sym_int32()
    s_len = cute.sym_int64()
    gu = make_fake_compact_tensor(BFloat16, (m, inter * 2), stride_order=(1, 0), assumed_align=16)
    c = make_fake_compact_tensor(Uint8, (m, inter), stride_order=(1, 0), assumed_align=16)
    s = make_fake_compact_tensor(Int32, (s_len,), stride_order=(0,), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        ML4FusedSwiGLUFP8Quant(inter),
        gu,
        c,
        s,
        Int32(1),
        Int32(4),
        stream,
        options="--enable-tvm-ffi",
    )


def fused_swiglu_fp8_quant(gate_up: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU + 1x128 packed UE8M0 FP8 quantize for DeepGEMM."""
    m, two_i = gate_up.shape
    inter = two_i // 2
    dev = gate_up.device
    scale_cols = inter // 512
    m_stride = ((m + 3) // 4) * 4
    codes = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=dev)
    scales_flat = torch.empty((scale_cols * m_stride,), dtype=torch.int32, device=dev)
    if m > 0:
        _compile_swiglu_fp8_quant(inter, dev.index)(
            gate_up, codes.view(torch.uint8), scales_flat, m, m_stride
        )
    scales = scales_flat.as_strided((m, scale_cols), (1, m_stride))
    return codes, scales


# ---------------------------------------------------------------------------
# 3. Fused DEP4 Tail: residual += routed + shared; out = rmsnorm(residual) * w
# ---------------------------------------------------------------------------


class ML4FusedAddSharedResNorm:
    """Single-launch `res = (residual + routed + shared).bf16; out = rmsnorm(res) * weight`.

    1 CTA per row, 256 threads (8 warps); each thread holds 24 bf16 = 3 x 16B vectors in registers!
    Reads routed/shared/residual ONCE, writes residual + norm_out ONCE.
    """

    def __init__(self, hidden: int = _HIDDEN, eps: float = 1e-5):
        assert hidden == 6144
        self.hidden = hidden
        self.eps = float(eps)
        self.threads = 256  # 256 * 8 = 2048 elems/vec -> 3 vecs = 6144!

    @cute.kernel
    def kernel(
        self,
        routed: cute.Tensor,  # [M, H] bf16
        shared: cute.Tensor,  # [M, H] bf16
        residual: cute.Tensor,  # [M, H] bf16 (in-place updated)
        weight: cute.Tensor,  # [H] bf16
        out: cute.Tensor,  # [M, H] bf16
        m_rows: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()

        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(
            Float32, cute.make_layout((8,), stride=(1,)), byte_alignment=16
        )

        row_bytes = Int64(row) * Int64(self.hidden * 2)
        p_rt = routed.iterator.toint() + row_bytes
        p_sh = shared.iterator.toint() + row_bytes
        p_res = residual.iterator.toint() + row_bytes
        p_out = out.iterator.toint() + row_bytes
        p_w = weight.iterator.toint()

        sum_sq = Float32(0.0)
        res_vecs = []

        for v in cutlass.range_constexpr(3):
            off = Int64((v * 256 + tid) * 16)
            rt = _ld_v4_b32(p_rt + off)
            sh = _ld_v4_b32(p_sh + off)
            rs = _ld_v4_b32(p_res + off)

            packed = []
            vals = []
            for j in cutlass.range_constexpr(4):
                r0, r1 = _bf16x2_to_f32x2(rt[j])
                s0, s1 = _bf16x2_to_f32x2(sh[j])
                x0, x1 = _bf16x2_to_f32x2(rs[j])
                # Match Stock order: mlp = bf16(rt + sh); res = bf16(rs + mlp)
                m01 = _f32x2_to_bf16x2(r0 + s0, r1 + s1)
                m0, m1 = _bf16x2_to_f32x2(m01)
                n01 = _f32x2_to_bf16x2(x0 + m0, x1 + m1)
                n0, n1 = _bf16x2_to_f32x2(n01)
                sum_sq = sum_sq + n0 * n0 + n1 * n1
                packed.append(n01)
                vals.append((n0, n1))

            _st_v4_b32(p_res + off, packed[0], packed[1], packed[2], packed[3])
            res_vecs.append(vals)

        # Warp + block sum-of-squares reduction
        sum_sq = sum_sq + _shfl_xor_f32(sum_sq, Int32(16))
        sum_sq = sum_sq + _shfl_xor_f32(sum_sq, Int32(8))
        sum_sq = sum_sq + _shfl_xor_f32(sum_sq, Int32(4))
        sum_sq = sum_sq + _shfl_xor_f32(sum_sq, Int32(2))
        sum_sq = sum_sq + _shfl_xor_f32(sum_sq, Int32(1))
        if lane == Int32(0):
            s_warp[warp] = sum_sq
        cute.arch.barrier()

        total = Float32(0.0)
        for wp in cutlass.range_constexpr(8):
            total = total + s_warp[wp]
        inv_rms = _rsqrt_approx(total * Float32(1.0 / float(self.hidden)) + Float32(self.eps))

        for v in cutlass.range_constexpr(3):
            off = Int64((v * 256 + tid) * 16)
            wv = _ld_v4_b32(p_w + off)
            vals = res_vecs[v]
            out_w = []
            for j in cutlass.range_constexpr(4):
                w0, w1 = _bf16x2_to_f32x2(wv[j])
                n0, n1 = vals[j]
                out_w.append(_f32x2_to_bf16x2((n0 * inv_rms) * w0, (n1 * inv_rms) * w1))
            _st_v4_b32(p_out + off, out_w[0], out_w[1], out_w[2], out_w[3])

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        routed: cute.Tensor,
        shared: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        out: cute.Tensor,
        m_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(routed, shared, residual, weight, out, m_rows).launch(
            grid=(m_rows, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4FusedAddSharedResNorm.kernel.set_name_prefix(
    ML4FusedAddSharedResNorm.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@lru_cache(maxsize=8)
def _compile_add_shared_res_norm(hidden: int, eps: float, device: int):
    m = cute.sym_int32()
    rt = make_fake_compact_tensor(BFloat16, (m, hidden), stride_order=(1, 0), assumed_align=16)
    sh = make_fake_compact_tensor(BFloat16, (m, hidden), stride_order=(1, 0), assumed_align=16)
    rs = make_fake_compact_tensor(BFloat16, (m, hidden), stride_order=(1, 0), assumed_align=16)
    w = make_fake_compact_tensor(BFloat16, (hidden,), stride_order=(0,), assumed_align=16)
    out = make_fake_compact_tensor(BFloat16, (m, hidden), stride_order=(1, 0), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        ML4FusedAddSharedResNorm(hidden, eps),
        rt,
        sh,
        rs,
        w,
        out,
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )


def fused_add_shared_residual_rmsnorm(
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Fused `residual += routed + shared; return rmsnorm(residual, weight, eps)`."""
    m, h = residual.shape
    out = torch.empty_like(residual)
    if m > 0:
        _compile_add_shared_res_norm(h, float(eps), residual.device.index)(
            routed, shared, residual, weight, out, m
        )
    return out


# ---------------------------------------------------------------------------
# 4. Low/Mid-M SM103 tcgen05 FP8 Shared Expert (Zero Extra Scale Memory!)
# ---------------------------------------------------------------------------


def fused_fp8_shared_expert_low_m(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    ws_gu: torch.Tensor,
    w_dn: torch.Tensor,
    ws_dn: torch.Tensor,
) -> torch.Tensor:
    """SM103 tcgen05 Split-K DSMEM cluster FP8 shared expert (`M <= 256`).

    Consumes the exact stock DeepGEMM-packed UE8M0 scales (`ws_gu`, `ws_dn` with
    strides `(1, N)`), eliminating separate activation quantization for `M <= 64`
    and chaining PDL weight prefetching across both projections.
    """
    from tensorrt_llm._torch.kernels.blackwell.fp8_block_scale_low_m_gemm import run_low_m_gemm
    from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
        flashinfer_silu_and_mul,
    )

    m = x.shape[0]
    gu_out = torch.empty((m, w_gu.shape[0]), dtype=torch.bfloat16, device=x.device)
    run_low_m_gemm(x, w_gu, ws_gu, gu_out)
    act = flashinfer_silu_and_mul(gu_out)
    dn_out = torch.empty((m, w_dn.shape[0]), dtype=torch.bfloat16, device=x.device)
    run_low_m_gemm(act, w_dn, ws_dn, dn_out)
    return dn_out
