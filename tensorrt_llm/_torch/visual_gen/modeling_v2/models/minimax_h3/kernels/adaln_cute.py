# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blackwell SM100+ CuTe-DSL fused AdaLN kernels (BF16 and fused static per-tensor FP8 E4M3).

SM100 Blackwell CuTe-DSL fused AdaLN kernels for ``D = 5376``, ``eps = 1e-5`` in
``torch.compile(fullgraph=True)``-safe custom ops:
  - ``trtllm::minimax_h3_v2_adaln_cute``: mid-block pre-FFN BF16 (cols 2/3/4)
  - ``trtllm::minimax_h3_v2_adaln_fp8_cute``: mid-block pre-FFN + static FP8 E4M3 quant (cols 2/3/4)
  - ``trtllm::minimax_h3_v2_adaln_ext_cute``: cross-block pre-QKV BF16 with external ``prev_gate`` (cols 1/0)
  - ``trtllm::minimax_h3_v2_adaln_ext_fp8_cute``: cross-block pre-QKV + static FP8 E4M3 quant (cols 1/0)
  - ``trtllm::minimax_h3_v2_adaln_norm_mod_fp8_cute``: block-0 pre-QKV RMSNorm+mod + static FP8 E4M3 quant (cols 1/0)

All variants support arbitrary modulation row counts (``mod.shape[0] >= 1``) without padding copies,
and the cross-block ``ext`` variants accept arbitrary 32-byte-aligned row strides for ``prev_gate``
(including non-contiguous ``mod[:, 5*D : 6*D]`` slices) with zero copies.
"""

import torch

from tensorrt_llm.logger import logger

from . import fused_adaln

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    _CUTE_AVAILABLE = True
except ImportError:
    cute = None
    dsl_user_op = None
    _CUTE_AVAILABLE = False

D = 5376
M_ROWS = 6
MOD_D = 6 * D
EPS = 1e-5
MINB = 6
CARVE = 0
VEC = 8  # bf16 elements per 16-byte vector
NVEC = D // VEC  # 672 vectors per row
THREADS = 224  # 7 warps per CTA, all consumers
NWARPS = THREADS // 32
VPT = NVEC // THREADS  # 3 vectors per thread
WPT = VPT * 4  # 12 bf16x2 words per thread
ROW_BYTES = D * 2
Q_ROW_BYTES = D
MOD_ROW_BYTES = MOD_D * 2
GATE_OFF = 2 * D * 2
SHIFT_OFF = 3 * D * 2
SCALE_OFF = 4 * D * 2
SHIFT_EXT_OFF = 0
SCALE_EXT_OFF = 1 * D * 2

PF_GRP = 8
PF_DIST = 925  # rows ahead to prefetch into L2 (about one generation of resident CTAs)
STREAM = ".L1::no_allocate"
KEEP = ".L1::evict_last"
PART2 = THREADS * 32  # byte offset of the 16B-per-thread tail segment (BF16)
Q_PART2 = THREADS * 16  # byte offset of the 8B-per-thread tail segment (FP8)


if _CUTE_AVAILABLE and cute is not None and dsl_user_op is not None:

    def _asm(ret, args, s, cons, side=False, loc=None, ip=None):
        return llvm.inline_asm(
            ret,
            args,
            s,
            cons,
            has_side_effects=side,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _ext(res, ty, n, cls, loc=None, ip=None):
        return [cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n)]

    @dsl_user_op
    def ld_cached_v4(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_f32_nc(addr: Int64, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.f32 $0, [$1];",
                "=f,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def rcp_rn_f32(v: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Float32(v).ir_value(loc=loc, ip=ip)],
                "rcp.rn.f32 $0, $1;",
                "=f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_shared_v4(addr: Int32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,r",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_shared_v4f(addr: Int32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,r",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.f32(), 4, Float32, loc=loc, ip=ip)

    @dsl_user_op
    def st_shared_f32(addr: Int32, v: Float32, *, loc=None, ip=None):
        _asm(
            None,
            [Int32(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
            "st.shared.f32 [$0], $1;",
            "r,f",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_v4(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def bulk_g2s(dst: Int32, src: Int64, nbytes: Int32, mbar: Int32, *, loc=None, ip=None):
        _asm(
            None,
            [
                Int32(dst).ir_value(loc=loc, ip=ip),
                Int64(src).ir_value(loc=loc, ip=ip),
                Int32(nbytes).ir_value(loc=loc, ip=ip),
                Int32(mbar).ir_value(loc=loc, ip=ip),
            ],
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
            "r,l,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def atom_add_shared(addr: Int32, v: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            _asm(
                T.i32(),
                [Int32(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
                "atom.shared.add.u32 $0, [$1], $2;",
                "=r,r,r",
                side=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def fma_bf16x2(a: Uint32, b: Uint32, c: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(a).ir_value(loc=loc, ip=ip),
                    Uint32(b).ir_value(loc=loc, ip=ip),
                    Uint32(c).ir_value(loc=loc, ip=ip),
                ],
                "fma.rn.bf16x2 $0, $1, $2, $3;",
                "=r,r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def unpack_bf16x2(v: Uint32, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [Uint32(v).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b32 t0, t1;\nshl.b32 t0, $2, 16;\nand.b32 t1, $2, 0xFFFF0000;\n"
            "mov.b32 $0, t0;\nmov.b32 $1, t1;\n}",
            "=f,=f,r",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                "=r,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def pack_e4m3x4(
        f0: Float32,
        f1: Float32,
        f2: Float32,
        f3: Float32,
        *,
        loc=None,
        ip=None,
    ) -> Uint32:
        # Pack 4 f32 values into 4 e4m3fn bytes [f0, f1, f2, f3] in little-endian u32.
        # PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b puts a in upper byte and b in lower byte.
        return Uint32(
            _asm(
                T.i32(),
                [
                    Float32(f0).ir_value(loc=loc, ip=ip),
                    Float32(f1).ir_value(loc=loc, ip=ip),
                    Float32(f2).ir_value(loc=loc, ip=ip),
                    Float32(f3).ir_value(loc=loc, ip=ip),
                ],
                "{\n.reg .b16 lo, hi;\n"
                "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
                "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
                "mov.b32 $0, {lo, hi};\n}",
                "=r,f,f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def fma2(a, b, c, *, loc=None, ip=None):
        # (a0, a1) * (b0, b1) + (c0, c1) with one packed FFMA2
        args = [Float32(v).ir_value(loc=loc, ip=ip) for v in (a[0], a[1], b[0], b[1], c[0], c[1])]
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            args,
            "{\n.reg .b64 ra, rb, rc, rd;\nmov.b64 ra, {$2, $3};\nmov.b64 rb, {$4, $5};\n"
            "mov.b64 rc, {$6, $7};\nfma.rn.f32x2 rd, ra, rb, rc;\nmov.b64 {$0, $1}, rd;\n}",
            "=f,=f,f,f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def mul2(a, b, *, loc=None, ip=None):
        args = [Float32(v).ir_value(loc=loc, ip=ip) for v in (a[0], a[1], b[0], b[1])]
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            args,
            "{\n.reg .b64 ra, rb, rd;\nmov.b64 ra, {$2, $3};\nmov.b64 rb, {$4, $5};\n"
            "mul.rn.f32x2 rd, ra, rb;\nmov.b64 {$0, $1}, rd;\n}",
            "=f,=f,f,f,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def ld_stream_v4(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_keep_v4(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::evict_last.v4.u32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_v8(addr: Int64, hint: str, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc" + hint + ".v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_v4h(addr: Int64, hint: str, *, loc=None, ip=None):
        if hint == ".L1::no_allocate":
            txt = (
                "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
                "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], pol;\n}"
            )
        else:
            txt = "ld.global.nc" + hint + ".v4.u32 {$0, $1, $2, $3}, [$4];"
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            txt,
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def st_v2_ef(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "st.global.L1::no_allocate.L2::cache_hint.v2.u32 [$0], {$1, $2}, pol;\n}",
            "l,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_v4_ef(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, pol;\n}",
            "l,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_v8(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.L1::no_allocate.L2::evict_first.v8.u32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
            "l,r,r,r,r,r,r,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def prefetch_l2(addr: Int64, nbytes: Int32, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
            "cp.async.bulk.prefetch.L2.global.L2::cache_hint [$0], $1, pol;\n}",
            "l,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _ld_row(base: Int64, off8: Int64, off4: Int64, hint: cutlass.Constexpr):
        v8 = ld_v8(base + off8, hint + (".L2::evict_first" if hint == STREAM else ""))
        v4 = ld_v4h(base + PART2 + off4, hint)
        return tuple(v8) + tuple(v4)

    @cute.jit
    def _st_row(base: Int64, off8: Int64, off4: Int64, w):
        st_v8(base + off8, [w[i] for i in range(8)])
        st_v4_ef(base + PART2 + off4, [w[8 + i] for i in range(4)])

    @cute.jit
    def _st_row_fp8(base: Int64, q_off8: Int64, q_off4: Int64, q4):
        st_v4_ef(base + q_off8, [q4[i] for i in range(4)])
        st_v2_ef(base + Q_PART2 + q_off4, [q4[4 + i] for i in range(2)])

    @dsl_user_op
    def sumsq_bf16x2(v: Uint32, acc0: Float32, acc1: Float32, *, loc=None, ip=None):
        # acc0 += lo(v)^2, acc1 += hi(v)^2 using sm_100 mixed-precision fma.rn.f32.bf16
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                Uint32(v).ir_value(loc=loc, ip=ip),
                Float32(acc0).ir_value(loc=loc, ip=ip),
                Float32(acc1).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b16 l, h;\nmov.b32 {l, h}, $2;\n"
            "fma.rn.f32.bf16 $0, l, l, $3;\nfma.rn.f32.bf16 $1, h, h, $4;\n}",
            "=f,=f,r,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def fhfma2(a: Uint32, b: Uint32, c0, c1, *, loc=None, ip=None):
        # (lo(a)*lo(b) + c0, hi(a)*hi(b) + c1) in f32 from bf16x2 inputs (sm_100 mixed precision)
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Uint32(b).ir_value(loc=loc, ip=ip),
                Float32(c0).ir_value(loc=loc, ip=ip),
                Float32(c1).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b16 al, ah, bl, bh;\nmov.b32 {al, ah}, $2;\nmov.b32 {bl, bh}, $3;\n"
            "fma.rn.f32.bf16 $0, al, bl, $4;\nfma.rn.f32.bf16 $1, ah, bh, $5;\n}",
            "=f,=f,r,r,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def fhmul2(a: Uint32, b: Uint32, *, loc=None, ip=None):
        # exact f32 products lo(a)*lo(b), hi(a)*hi(b) of bf16x2 inputs
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [Uint32(a).ir_value(loc=loc, ip=ip), Uint32(b).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 al, ah, bl, bh;\nmov.b32 {al, ah}, $2;\nmov.b32 {bl, bh}, $3;\n"
            "fma.rn.f32.bf16 $0, al, bl, 0f80000000;\nfma.rn.f32.bf16 $1, ah, bh, 0f80000000;\n}",
            "=f,=f,r,r",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def fhadd2(a: Uint32, c0, c1, *, loc=None, ip=None):
        # (lo(a) + c0, hi(a) + c1) in f32 from a bf16x2 input
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Float32(c0).ir_value(loc=loc, ip=ip),
                Float32(c1).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .b16 al, ah;\nmov.b32 {al, ah}, $2;\n"
            "add.rn.f32.bf16 $0, al, $3;\nadd.rn.f32.bf16 $1, ah, $4;\n}",
            "=f,=f,r,f,f",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    # ---- Kernel 1: Mid-block pre-FFN BF16 (gate=2, shift=3, scale=4) ----

    @cute.kernel
    def h3_gate_res_norm_mod_cute(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_base = red.iterator.toint()

        k = cutlass.min(cutlass.max(mIdx[row], Int32(0)), mMod.shape[0] - Int32(1))

        off8 = Int64(tidx * 32)
        off4 = Int64(tidx * 16)
        row_off = Int64(row) * ROW_BYTES
        x_p = mX.iterator.toint() + row_off
        a_p = mA.iterator.toint() + row_off
        x1_p = mX1.iterator.toint() + row_off
        m_p = mM.iterator.toint() + row_off
        w_p = mW.iterator.toint()
        mod_p = mMod.iterator.toint() + Int64(k) * MOD_ROW_BYTES

        if tidx == 0:
            if row % PF_GRP == 0:
                rp = row + PF_DIST
                nrow = cutlass.min(mX.shape[0] - rp, PF_GRP)
                if nrow > 0:
                    pf_off = Int64(rp) * ROW_BYTES
                    prefetch_l2(mX.iterator.toint() + pf_off, nrow * ROW_BYTES)
                    prefetch_l2(mA.iterator.toint() + pf_off, nrow * ROW_BYTES)
        xv = _ld_row(x_p, off8, off4, STREAM)
        av = _ld_row(a_p, off8, off4, STREAM)
        gv = _ld_row(mod_p + GATE_OFF, off8, off4, KEEP)

        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
        _st_row(x1_p, off8, off4, x1w)
        for q in cutlass.range_constexpr(WPT):
            if q % 2 == 0:
                acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
            else:
                acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
        ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
        ss = cute.arch.warp_reduction_sum(ss)
        if lane == 0:
            red[warp] = ss
        if tidx == 7:
            red[7] = Float32(0.0)
        cute.arch.barrier()
        r0 = ld_shared_v4f(red_base)
        r1 = ld_shared_v4f(red_base + 16)
        tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
        rstd = cute.math.rsqrt(tot * (1.0 / D) + EPS, fastmath=True)
        rs2 = (rstd, rstd)

        wv = _ld_row(w_p, off8, off4, KEEP)
        sv = _ld_row(mod_p + SCALE_OFF, off8, off4, KEEP)
        hv = _ld_row(mod_p + SHIFT_OFF, off8, off4, KEEP)
        o2 = []
        for q in cutlass.range_constexpr(WPT):
            t = mul2(fhmul2(x1w[q], wv[q]), rs2)
            nb = pack_bf16x2(t[0], t[1])
            u = fhmul2(nb, sv[q])
            v = fhadd2(nb, u[0], u[1])
            mm = fhadd2(hv[q], v[0], v[1])
            o2.append(pack_bf16x2(mm[0], mm[1]))
        _st_row(m_p, off8, off4, o2)

    @cute.jit
    def _launch(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
        stream: cuda.CUstream,
    ):
        S = mX.shape[0]
        h3_gate_res_norm_mod_cute(mX, mA, mW, mMod, mIdx, mX1, mM).launch(
            grid=[S, 1, 1],
            block=[THREADS, 1, 1],
            min_blocks_per_mp=5,
            preferred_smem_carveout=0,
            stream=stream,
        )

    # ---- Kernel 2: Mid-block pre-FFN + static FP8 E4M3 quant (gate=2, shift=3, scale=4) ----

    @cute.kernel
    def h3_gate_res_norm_mod_fp8_cute(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mScale: cute.Tensor,
        mX1: cute.Tensor,
        mQ: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_base = red.iterator.toint()

        k = cutlass.min(cutlass.max(mIdx[row], Int32(0)), mMod.shape[0] - Int32(1))

        off8 = Int64(tidx * 32)
        off4 = Int64(tidx * 16)
        q_off8 = Int64(tidx * 16)
        q_off4 = Int64(tidx * 8)
        row_off = Int64(row) * ROW_BYTES
        x_p = mX.iterator.toint() + row_off
        a_p = mA.iterator.toint() + row_off
        x1_p = mX1.iterator.toint() + row_off
        q_p = mQ.iterator.toint() + Int64(row) * Q_ROW_BYTES
        w_p = mW.iterator.toint()
        mod_p = mMod.iterator.toint() + Int64(k) * MOD_ROW_BYTES

        if tidx == 0:
            if row % PF_GRP == 0:
                rp = row + PF_DIST
                nrow = cutlass.min(mX.shape[0] - rp, PF_GRP)
                if nrow > 0:
                    pf_off = Int64(rp) * ROW_BYTES
                    prefetch_l2(mX.iterator.toint() + pf_off, nrow * ROW_BYTES)
                    prefetch_l2(mA.iterator.toint() + pf_off, nrow * ROW_BYTES)
        inv_scale = rcp_rn_f32(ld_f32_nc(mScale.iterator.toint()))
        inv_s2 = (inv_scale, inv_scale)

        xv = _ld_row(x_p, off8, off4, STREAM)
        av = _ld_row(a_p, off8, off4, STREAM)
        gv = _ld_row(mod_p + GATE_OFF, off8, off4, KEEP)

        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
        _st_row(x1_p, off8, off4, x1w)
        for q in cutlass.range_constexpr(WPT):
            if q % 2 == 0:
                acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
            else:
                acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
        ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
        ss = cute.arch.warp_reduction_sum(ss)
        if lane == 0:
            red[warp] = ss
        if tidx == 7:
            red[7] = Float32(0.0)
        cute.arch.barrier()
        r0 = ld_shared_v4f(red_base)
        r1 = ld_shared_v4f(red_base + 16)
        tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
        rstd = cute.math.rsqrt(tot * (1.0 / D) + EPS, fastmath=True)
        rs2 = (rstd, rstd)

        wv = _ld_row(w_p, off8, off4, KEEP)
        sv = _ld_row(mod_p + SCALE_OFF, off8, off4, KEEP)
        hv = _ld_row(mod_p + SHIFT_OFF, off8, off4, KEEP)
        q4 = []
        for p in cutlass.range_constexpr(WPT // 2):
            q0 = 2 * p
            q1 = 2 * p + 1

            t0 = mul2(fhmul2(x1w[q0], wv[q0]), rs2)
            nb0 = pack_bf16x2(t0[0], t0[1])
            u0 = fhmul2(nb0, sv[q0])
            v0 = fhadd2(nb0, u0[0], u0[1])
            m0 = fhadd2(hv[q0], v0[0], v0[1])
            mf0 = unpack_bf16x2(pack_bf16x2(m0[0], m0[1]))
            qs0 = mul2(mf0, inv_s2)

            t1 = mul2(fhmul2(x1w[q1], wv[q1]), rs2)
            nb1 = pack_bf16x2(t1[0], t1[1])
            u1 = fhmul2(nb1, sv[q1])
            v1 = fhadd2(nb1, u1[0], u1[1])
            m1 = fhadd2(hv[q1], v1[0], v1[1])
            mf1 = unpack_bf16x2(pack_bf16x2(m1[0], m1[1]))
            qs1 = mul2(mf1, inv_s2)

            q4.append(pack_e4m3x4(qs0[0], qs0[1], qs1[0], qs1[1]))
        _st_row_fp8(q_p, q_off8, q_off4, q4)

    @cute.jit
    def _launch_fp8(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mScale: cute.Tensor,
        mX1: cute.Tensor,
        mQ: cute.Tensor,
        stream: cuda.CUstream,
    ):
        S = mX.shape[0]
        h3_gate_res_norm_mod_fp8_cute(mX, mA, mW, mMod, mIdx, mScale, mX1, mQ).launch(
            grid=[S, 1, 1],
            block=[THREADS, 1, 1],
            min_blocks_per_mp=5,
            preferred_smem_carveout=0,
            stream=stream,
        )

    # ---- Kernel 3: Cross-block pre-QKV BF16 with external prev_gate (scale=1, shift=0) ----

    @cute.kernel
    def h3_gate_res_norm_mod_ext_cute(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mGate: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_base = red.iterator.toint()

        max_rows = cutlass.min(mMod.shape[0], mGate.shape[0])
        k = cutlass.min(cutlass.max(mIdx[row], Int32(0)), max_rows - Int32(1))

        off8 = Int64(tidx * 32)
        off4 = Int64(tidx * 16)
        row_off = Int64(row) * ROW_BYTES
        x_p = mX.iterator.toint() + row_off
        a_p = mA.iterator.toint() + row_off
        x1_p = mX1.iterator.toint() + row_off
        m_p = mM.iterator.toint() + row_off
        w_p = mW.iterator.toint()
        mod_p = mMod.iterator.toint() + Int64(k) * MOD_ROW_BYTES
        gate_p = mGate.iterator.toint() + Int64(k) * (Int64(mGate.stride[0]) * 2)

        if tidx == 0:
            if row % PF_GRP == 0:
                rp = row + PF_DIST
                nrow = cutlass.min(mX.shape[0] - rp, PF_GRP)
                if nrow > 0:
                    pf_off = Int64(rp) * ROW_BYTES
                    prefetch_l2(mX.iterator.toint() + pf_off, nrow * ROW_BYTES)
                    prefetch_l2(mA.iterator.toint() + pf_off, nrow * ROW_BYTES)
        xv = _ld_row(x_p, off8, off4, STREAM)
        av = _ld_row(a_p, off8, off4, STREAM)
        gv = _ld_row(gate_p, off8, off4, KEEP)

        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
        _st_row(x1_p, off8, off4, x1w)
        for q in cutlass.range_constexpr(WPT):
            if q % 2 == 0:
                acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
            else:
                acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
        ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
        ss = cute.arch.warp_reduction_sum(ss)
        if lane == 0:
            red[warp] = ss
        if tidx == 7:
            red[7] = Float32(0.0)
        cute.arch.barrier()
        r0 = ld_shared_v4f(red_base)
        r1 = ld_shared_v4f(red_base + 16)
        tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
        rstd = cute.math.rsqrt(tot * (1.0 / D) + EPS, fastmath=True)
        rs2 = (rstd, rstd)

        wv = _ld_row(w_p, off8, off4, KEEP)
        sv = _ld_row(mod_p + SCALE_EXT_OFF, off8, off4, KEEP)
        hv = _ld_row(mod_p + SHIFT_EXT_OFF, off8, off4, KEEP)
        o2 = []
        for q in cutlass.range_constexpr(WPT):
            t = mul2(fhmul2(x1w[q], wv[q]), rs2)
            nb = pack_bf16x2(t[0], t[1])
            u = fhmul2(nb, sv[q])
            v = fhadd2(nb, u[0], u[1])
            mm = fhadd2(hv[q], v[0], v[1])
            o2.append(pack_bf16x2(mm[0], mm[1]))
        _st_row(m_p, off8, off4, o2)

    @cute.jit
    def _launch_ext(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mGate: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mX1: cute.Tensor,
        mM: cute.Tensor,
        stream: cuda.CUstream,
    ):
        S = mX.shape[0]
        h3_gate_res_norm_mod_ext_cute(mX, mA, mGate, mW, mMod, mIdx, mX1, mM).launch(
            grid=[S, 1, 1],
            block=[THREADS, 1, 1],
            min_blocks_per_mp=5,
            preferred_smem_carveout=0,
            stream=stream,
        )

    # ---- Kernel 4: Cross-block pre-QKV + static FP8 E4M3 quant (scale=1, shift=0) ----

    @cute.kernel
    def h3_gate_res_norm_mod_ext_fp8_cute(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mGate: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mScale: cute.Tensor,
        mX1: cute.Tensor,
        mQ: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_base = red.iterator.toint()

        max_rows = cutlass.min(mMod.shape[0], mGate.shape[0])
        k = cutlass.min(cutlass.max(mIdx[row], Int32(0)), max_rows - Int32(1))

        off8 = Int64(tidx * 32)
        off4 = Int64(tidx * 16)
        q_off8 = Int64(tidx * 16)
        q_off4 = Int64(tidx * 8)
        row_off = Int64(row) * ROW_BYTES
        x_p = mX.iterator.toint() + row_off
        a_p = mA.iterator.toint() + row_off
        x1_p = mX1.iterator.toint() + row_off
        q_p = mQ.iterator.toint() + Int64(row) * Q_ROW_BYTES
        w_p = mW.iterator.toint()
        mod_p = mMod.iterator.toint() + Int64(k) * MOD_ROW_BYTES
        gate_p = mGate.iterator.toint() + Int64(k) * (Int64(mGate.stride[0]) * 2)

        if tidx == 0:
            if row % PF_GRP == 0:
                rp = row + PF_DIST
                nrow = cutlass.min(mX.shape[0] - rp, PF_GRP)
                if nrow > 0:
                    pf_off = Int64(rp) * ROW_BYTES
                    prefetch_l2(mX.iterator.toint() + pf_off, nrow * ROW_BYTES)
                    prefetch_l2(mA.iterator.toint() + pf_off, nrow * ROW_BYTES)
        inv_scale = rcp_rn_f32(ld_f32_nc(mScale.iterator.toint()))
        inv_s2 = (inv_scale, inv_scale)

        xv = _ld_row(x_p, off8, off4, STREAM)
        av = _ld_row(a_p, off8, off4, STREAM)
        gv = _ld_row(gate_p, off8, off4, KEEP)

        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(WPT)]
        _st_row(x1_p, off8, off4, x1w)
        for q in cutlass.range_constexpr(WPT):
            if q % 2 == 0:
                acc0 = sumsq_bf16x2(x1w[q], acc0[0], acc0[1])
            else:
                acc1 = sumsq_bf16x2(x1w[q], acc1[0], acc1[1])
        ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
        ss = cute.arch.warp_reduction_sum(ss)
        if lane == 0:
            red[warp] = ss
        if tidx == 7:
            red[7] = Float32(0.0)
        cute.arch.barrier()
        r0 = ld_shared_v4f(red_base)
        r1 = ld_shared_v4f(red_base + 16)
        tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
        rstd = cute.math.rsqrt(tot * (1.0 / D) + EPS, fastmath=True)
        rs2 = (rstd, rstd)

        wv = _ld_row(w_p, off8, off4, KEEP)
        sv = _ld_row(mod_p + SCALE_EXT_OFF, off8, off4, KEEP)
        hv = _ld_row(mod_p + SHIFT_EXT_OFF, off8, off4, KEEP)
        q4 = []
        for p in cutlass.range_constexpr(WPT // 2):
            q0 = 2 * p
            q1 = 2 * p + 1

            t0 = mul2(fhmul2(x1w[q0], wv[q0]), rs2)
            nb0 = pack_bf16x2(t0[0], t0[1])
            u0 = fhmul2(nb0, sv[q0])
            v0 = fhadd2(nb0, u0[0], u0[1])
            m0 = fhadd2(hv[q0], v0[0], v0[1])
            mf0 = unpack_bf16x2(pack_bf16x2(m0[0], m0[1]))
            qs0 = mul2(mf0, inv_s2)

            t1 = mul2(fhmul2(x1w[q1], wv[q1]), rs2)
            nb1 = pack_bf16x2(t1[0], t1[1])
            u1 = fhmul2(nb1, sv[q1])
            v1 = fhadd2(nb1, u1[0], u1[1])
            m1 = fhadd2(hv[q1], v1[0], v1[1])
            mf1 = unpack_bf16x2(pack_bf16x2(m1[0], m1[1]))
            qs1 = mul2(mf1, inv_s2)

            q4.append(pack_e4m3x4(qs0[0], qs0[1], qs1[0], qs1[1]))
        _st_row_fp8(q_p, q_off8, q_off4, q4)

    @cute.jit
    def _launch_ext_fp8(
        mX: cute.Tensor,
        mA: cute.Tensor,
        mGate: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mScale: cute.Tensor,
        mX1: cute.Tensor,
        mQ: cute.Tensor,
        stream: cuda.CUstream,
    ):
        S = mX.shape[0]
        h3_gate_res_norm_mod_ext_fp8_cute(mX, mA, mGate, mW, mMod, mIdx, mScale, mX1, mQ).launch(
            grid=[S, 1, 1],
            block=[THREADS, 1, 1],
            min_blocks_per_mp=5,
            preferred_smem_carveout=0,
            stream=stream,
        )

    # ---- Kernel 5: Block-0 pre-QKV RMSNorm+mod + static FP8 E4M3 quant (scale=1, shift=0) ----

    @cute.kernel
    def h3_norm_mod_fp8_cute(
        mX: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mScale: cute.Tensor,
        mQ: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        red_base = red.iterator.toint()

        k = cutlass.min(cutlass.max(mIdx[row], Int32(0)), mMod.shape[0] - Int32(1))

        off8 = Int64(tidx * 32)
        off4 = Int64(tidx * 16)
        q_off8 = Int64(tidx * 16)
        q_off4 = Int64(tidx * 8)
        row_off = Int64(row) * ROW_BYTES
        x_p = mX.iterator.toint() + row_off
        q_p = mQ.iterator.toint() + Int64(row) * Q_ROW_BYTES
        w_p = mW.iterator.toint()
        mod_p = mMod.iterator.toint() + Int64(k) * MOD_ROW_BYTES

        if tidx == 0:
            if row % PF_GRP == 0:
                rp = row + PF_DIST
                nrow = cutlass.min(mX.shape[0] - rp, PF_GRP)
                if nrow > 0:
                    pf_off = Int64(rp) * ROW_BYTES
                    prefetch_l2(mX.iterator.toint() + pf_off, nrow * ROW_BYTES)
        inv_scale = rcp_rn_f32(ld_f32_nc(mScale.iterator.toint()))
        inv_s2 = (inv_scale, inv_scale)

        xv = _ld_row(x_p, off8, off4, STREAM)
        acc0 = (Float32(0.0), Float32(0.0))
        acc1 = (Float32(0.0), Float32(0.0))
        for q in cutlass.range_constexpr(WPT):
            if q % 2 == 0:
                acc0 = sumsq_bf16x2(xv[q], acc0[0], acc0[1])
            else:
                acc1 = sumsq_bf16x2(xv[q], acc1[0], acc1[1])
        ss = (acc0[0] + acc1[0]) + (acc0[1] + acc1[1])
        ss = cute.arch.warp_reduction_sum(ss)
        if lane == 0:
            red[warp] = ss
        if tidx == 7:
            red[7] = Float32(0.0)
        cute.arch.barrier()
        r0 = ld_shared_v4f(red_base)
        r1 = ld_shared_v4f(red_base + 16)
        tot = ((r0[0] + r0[1]) + (r0[2] + r0[3])) + ((r1[0] + r1[1]) + (r1[2] + r1[3]))
        rstd = cute.math.rsqrt(tot * (1.0 / D) + EPS, fastmath=True)
        rs2 = (rstd, rstd)

        wv = _ld_row(w_p, off8, off4, KEEP)
        sv = _ld_row(mod_p + SCALE_EXT_OFF, off8, off4, KEEP)
        hv = _ld_row(mod_p + SHIFT_EXT_OFF, off8, off4, KEEP)
        q4 = []
        for p in cutlass.range_constexpr(WPT // 2):
            q0 = 2 * p
            q1 = 2 * p + 1

            t0 = mul2(fhmul2(xv[q0], wv[q0]), rs2)
            nb0 = pack_bf16x2(t0[0], t0[1])
            u0 = fhmul2(nb0, sv[q0])
            v0 = fhadd2(nb0, u0[0], u0[1])
            m0 = fhadd2(hv[q0], v0[0], v0[1])
            mf0 = unpack_bf16x2(pack_bf16x2(m0[0], m0[1]))
            qs0 = mul2(mf0, inv_s2)

            t1 = mul2(fhmul2(xv[q1], wv[q1]), rs2)
            nb1 = pack_bf16x2(t1[0], t1[1])
            u1 = fhmul2(nb1, sv[q1])
            v1 = fhadd2(nb1, u1[0], u1[1])
            m1 = fhadd2(hv[q1], v1[0], v1[1])
            mf1 = unpack_bf16x2(pack_bf16x2(m1[0], m1[1]))
            qs1 = mul2(mf1, inv_s2)

            q4.append(pack_e4m3x4(qs0[0], qs0[1], qs1[0], qs1[1]))
        _st_row_fp8(q_p, q_off8, q_off4, q4)

    @cute.jit
    def _launch_norm_mod_fp8(
        mX: cute.Tensor,
        mW: cute.Tensor,
        mMod: cute.Tensor,
        mIdx: cute.Tensor,
        mScale: cute.Tensor,
        mQ: cute.Tensor,
        stream: cuda.CUstream,
    ):
        S = mX.shape[0]
        h3_norm_mod_fp8_cute(mX, mW, mMod, mIdx, mScale, mQ).launch(
            grid=[S, 1, 1],
            block=[THREADS, 1, 1],
            min_blocks_per_mp=5,
            preferred_smem_carveout=0,
            stream=stream,
        )

    _compiled: dict[int, object] = {}
    _compiled_fp8: dict[int, object] = {}
    _compiled_ext: dict[int, object] = {}
    _compiled_ext_fp8: dict[int, object] = {}
    _compiled_norm_mod_fp8: dict[int, object] = {}

    def _get_compiled(device_idx: int):
        fn = _compiled.get(device_idx)
        if fn is None:
            s = cute.sym_int()
            m_rows = cute.sym_int()
            bf = cutlass.BFloat16
            fx = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fa = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fw = cute.runtime.make_fake_tensor(bf, (D,), stride=(1,), assumed_align=16)
            fmod = cute.runtime.make_fake_tensor(
                bf, (m_rows, MOD_D), stride=(MOD_D, 1), assumed_align=16
            )
            fidx = cute.runtime.make_fake_tensor(cutlass.Int32, (s,), stride=(1,), assumed_align=4)
            fx1 = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fm = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fn = cute.compile(
                _launch,
                fx,
                fa,
                fw,
                fmod,
                fidx,
                fx1,
                fm,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled[device_idx] = fn
        return fn

    def _get_compiled_fp8(device_idx: int):
        fn = _compiled_fp8.get(device_idx)
        if fn is None:
            s = cute.sym_int()
            m_rows = cute.sym_int()
            bf = cutlass.BFloat16
            fp8 = cutlass.Float8E4M3FN
            fx = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fa = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fw = cute.runtime.make_fake_tensor(bf, (D,), stride=(1,), assumed_align=16)
            fmod = cute.runtime.make_fake_tensor(
                bf, (m_rows, MOD_D), stride=(MOD_D, 1), assumed_align=16
            )
            fidx = cute.runtime.make_fake_tensor(cutlass.Int32, (s,), stride=(1,), assumed_align=4)
            fscale = cute.runtime.make_fake_tensor(
                cutlass.Float32, (1,), stride=(1,), assumed_align=4
            )
            fx1 = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fq = cute.runtime.make_fake_tensor(fp8, (s, D), stride=(D, 1), assumed_align=16)
            fn = cute.compile(
                _launch_fp8,
                fx,
                fa,
                fw,
                fmod,
                fidx,
                fscale,
                fx1,
                fq,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_fp8[device_idx] = fn
        return fn

    def _get_compiled_ext(device_idx: int):
        fn = _compiled_ext.get(device_idx)
        if fn is None:
            s = cute.sym_int()
            m_rows = cute.sym_int()
            g_rows = cute.sym_int()
            g_ld = cute.sym_int(divisibility=16)
            bf = cutlass.BFloat16
            fx = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fa = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fgate = cute.runtime.make_fake_tensor(
                bf, (g_rows, D), stride=(g_ld, 1), assumed_align=16
            )
            fw = cute.runtime.make_fake_tensor(bf, (D,), stride=(1,), assumed_align=16)
            fmod = cute.runtime.make_fake_tensor(
                bf, (m_rows, MOD_D), stride=(MOD_D, 1), assumed_align=16
            )
            fidx = cute.runtime.make_fake_tensor(cutlass.Int32, (s,), stride=(1,), assumed_align=4)
            fx1 = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fm = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fn = cute.compile(
                _launch_ext,
                fx,
                fa,
                fgate,
                fw,
                fmod,
                fidx,
                fx1,
                fm,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_ext[device_idx] = fn
        return fn

    def _get_compiled_ext_fp8(device_idx: int):
        fn = _compiled_ext_fp8.get(device_idx)
        if fn is None:
            s = cute.sym_int()
            m_rows = cute.sym_int()
            g_rows = cute.sym_int()
            g_ld = cute.sym_int(divisibility=16)
            bf = cutlass.BFloat16
            fp8 = cutlass.Float8E4M3FN
            fx = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fa = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fgate = cute.runtime.make_fake_tensor(
                bf, (g_rows, D), stride=(g_ld, 1), assumed_align=16
            )
            fw = cute.runtime.make_fake_tensor(bf, (D,), stride=(1,), assumed_align=16)
            fmod = cute.runtime.make_fake_tensor(
                bf, (m_rows, MOD_D), stride=(MOD_D, 1), assumed_align=16
            )
            fidx = cute.runtime.make_fake_tensor(cutlass.Int32, (s,), stride=(1,), assumed_align=4)
            fscale = cute.runtime.make_fake_tensor(
                cutlass.Float32, (1,), stride=(1,), assumed_align=4
            )
            fx1 = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fq = cute.runtime.make_fake_tensor(fp8, (s, D), stride=(D, 1), assumed_align=16)
            fn = cute.compile(
                _launch_ext_fp8,
                fx,
                fa,
                fgate,
                fw,
                fmod,
                fidx,
                fscale,
                fx1,
                fq,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_ext_fp8[device_idx] = fn
        return fn

    def _get_compiled_norm_mod_fp8(device_idx: int):
        fn = _compiled_norm_mod_fp8.get(device_idx)
        if fn is None:
            s = cute.sym_int()
            m_rows = cute.sym_int()
            bf = cutlass.BFloat16
            fp8 = cutlass.Float8E4M3FN
            fx = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=16)
            fw = cute.runtime.make_fake_tensor(bf, (D,), stride=(1,), assumed_align=16)
            fmod = cute.runtime.make_fake_tensor(
                bf, (m_rows, MOD_D), stride=(MOD_D, 1), assumed_align=16
            )
            fidx = cute.runtime.make_fake_tensor(cutlass.Int32, (s,), stride=(1,), assumed_align=4)
            fscale = cute.runtime.make_fake_tensor(
                cutlass.Float32, (1,), stride=(1,), assumed_align=4
            )
            fq = cute.runtime.make_fake_tensor(fp8, (s, D), stride=(D, 1), assumed_align=16)
            fn = cute.compile(
                _launch_norm_mod_fp8,
                fx,
                fw,
                fmod,
                fidx,
                fscale,
                fq,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_norm_mod_fp8[device_idx] = fn
        return fn


_FAILED_DEVICES: set[int] = set()


def adaln_cute_available(device: torch.device) -> bool:
    """Return True when SM100 Blackwell CuTe-DSL AdaLN kernel is usable on ``device``."""
    if not (
        _CUTE_AVAILABLE
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (10, 0)
    ):
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return dev_idx not in _FAILED_DEVICES


def _pad_mod_rows(mod: torch.Tensor) -> torch.Tensor:
    """Extend ``mod`` to ``M_ROWS`` rows without zero-filling (kept for compatibility)."""
    rows = mod.shape[0]
    if rows == M_ROWS:
        return mod
    pad_rows = M_ROWS - rows
    if pad_rows <= rows:
        return torch.cat((mod, mod[:pad_rows]), dim=0)
    reps = (M_ROWS + rows - 1) // rows
    return mod.repeat(reps, 1)[:M_ROWS].contiguous()


def _ensure_aligned_32(t: torch.Tensor) -> torch.Tensor:
    """Ensure ``t`` is contiguous and 32-byte aligned for 256-bit ld/st.v8.u32 instructions."""
    if not t.is_contiguous():
        t = t.contiguous()
    if t.data_ptr() % 32 != 0:
        t = t.clone()
    return t


def _ensure_gate_aligned_32(t: torch.Tensor) -> torch.Tensor:
    """Ensure 2D BF16 ``prev_gate`` has stride[-1]==1 and 32-byte aligned base/row stride."""
    if (
        t.stride(1) != 1
        or t.stride(0) <= 0
        or (t.stride(0) * 2) % 32 != 0
        or t.data_ptr() % 32 != 0
    ):
        t = t.contiguous()
        if t.data_ptr() % 32 != 0:
            t = t.clone()
    return t


def _prep_scale(input_scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    if input_scale.device != device or input_scale.numel() != 1:
        raise ValueError(
            f"Expected 1-element input_scale on {device}, "
            f"got shape={tuple(input_scale.shape)} device={input_scale.device}"
        )
    s = input_scale.reshape(1)
    if s.dtype != torch.float32:
        s = s.float()
    if not s.is_contiguous():
        s = s.contiguous()
    return s


def _prep_idx(idx: torch.Tensor, rows: int, device: torch.device) -> torch.Tensor:
    if idx.ndim != 1 or idx.dtype not in (torch.int32, torch.int64) or idx.device != device:
        raise ValueError(
            f"Expected 1D int32/int64 idx on {device}, got shape={tuple(idx.shape)} dtype={idx.dtype}"
        )
    if idx.shape[0] != rows:
        raise ValueError(
            f"Expected idx length {rows} matching flattened x rows, got {idx.shape[0]}"
        )
    idx1 = idx if idx.dtype == torch.int32 else idx.to(torch.int32)
    if not idx1.is_contiguous():
        idx1 = idx1.contiguous()
    return idx1


def _validate_common(
    x: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    a: torch.Tensor | None = None,
    prev_gate: torch.Tensor | None = None,
) -> None:
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or mod.dtype != torch.bfloat16
    ):
        raise ValueError("CuTe-DSL AdaLN requires CUDA BF16 tensors x, w, mod")
    if x.shape[-1] != D:
        raise ValueError(f"Expected x last dim {D}, got {tuple(x.shape)}")
    if w.ndim != 1 or w.shape[0] != D or w.device != x.device:
        raise ValueError(f"Expected w of shape ({D},) on {x.device}, got {tuple(w.shape)}")
    if mod.ndim != 2 or mod.shape[1] != MOD_D or mod.shape[0] < 1 or mod.device != x.device:
        raise ValueError(
            f"Expected mod of shape [>=1, {MOD_D}] on {x.device}, got {tuple(mod.shape)}"
        )
    if a is not None:
        if a.dtype != torch.bfloat16 or a.device != x.device or a.shape != x.shape:
            raise ValueError(
                f"Expected CUDA BF16 a of shape {tuple(x.shape)}, got {tuple(a.shape)} ({a.dtype})"
            )
    if prev_gate is not None:
        if (
            prev_gate.dtype != torch.bfloat16
            or prev_gate.device != x.device
            or prev_gate.ndim != 2
            or prev_gate.shape[0] < 1
            or prev_gate.shape[1] != D
        ):
            raise ValueError(
                f"Expected CUDA BF16 prev_gate of shape [>=1, {D}], got {tuple(prev_gate.shape)}"
            )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_cute",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_gate_res_norm_mod_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque Blackwell SM100+ CuTe-DSL custom op for gate_res_norm_mod (D=5376, cols 2/3/4)."""
    _validate_common(x, w, mod, a=a)
    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    idx1 = _prep_idx(idx, rows, x2.device)

    if rows == 0:
        return (
            torch.empty(x.shape, dtype=torch.bfloat16, device=x.device),
            torch.empty(x.shape, dtype=torch.bfloat16, device=x.device),
        )

    device_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    if not adaln_cute_available(x.device):
        return fused_adaln.h3_gate_res_norm_mod(x, a, w, mod, idx, EPS, 2, 4, 3)

    try:
        with torch.cuda.device(x.device):
            fn = _get_compiled(device_idx)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _FAILED_DEVICES.add(device_idx)
        logger.warning(
            "MiniMax-H3 CuTe-DSL AdaLN compile failed on cuda:%d (%s); falling back to Triton.",
            device_idx,
            exc,
        )
        return fused_adaln.h3_gate_res_norm_mod(x, a, w, mod, idx, EPS, 2, 4, 3)

    x1 = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    m = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    a2 = _ensure_aligned_32(a.reshape(-1, D))
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(mod)

    with torch.cuda.device(x2.device):
        fn(x2, a2, w1, mod2, idx1, x1, m)
    return x1.view(x.shape), m.view(x.shape)


@_adaln_gate_res_norm_mod_cute_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), x.new_empty(x.shape)


def adaln_gate_res_norm_mod_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL fused gate-residual + RMSNorm + indexed AdaLN modulation."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, w, mod)):
        raise ValueError("MiniMax-H3 CuTe-DSL gate_res_norm_mod does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_cute(x, a, w, mod, idx)


def _get_or_disable_compiled(device: torch.device, getter, op_label: str):
    """Compile via ``getter(device_idx)`` or record compile failure on ``device`` and return None."""
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    if not adaln_cute_available(device):
        return None
    try:
        with torch.cuda.device(device):
            return getter(device_idx)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        _FAILED_DEVICES.add(device_idx)
        logger.warning(
            "MiniMax-H3 CuTe-DSL %s compile failed on cuda:%d (%s); falling back to Triton.",
            op_label,
            device_idx,
            exc,
        )
        return None


def _static_fp8_triton_fallback(m: torch.Tensor, input_scale: torch.Tensor) -> torch.Tensor:
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization.fp8_quantize import (
        native_static_fp8_per_tensor_quantize,
    )

    m2 = m.reshape(-1, m.shape[-1])
    if not m2.is_contiguous():
        m2 = m2.contiguous()
    return native_static_fp8_per_tensor_quantize(m2, input_scale).view(m.shape)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_fp8_cute",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_gate_res_norm_mod_fp8_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque SM100 CuTe-DSL op: gate_res_norm_mod (cols 2/3/4) + static per-tensor FP8 quant."""
    _validate_common(x, w, mod, a=a)
    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    idx1 = _prep_idx(idx, rows, x2.device)
    scale1 = _prep_scale(input_scale, x2.device)

    if rows == 0:
        return (
            torch.empty(x.shape, dtype=torch.bfloat16, device=x2.device),
            torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x2.device),
        )

    fn = _get_or_disable_compiled(x2.device, _get_compiled_fp8, "AdaLN-FP8")
    if fn is None:
        x1_fb, m_fb = fused_adaln.h3_gate_res_norm_mod(x, a, w, mod, idx, EPS, 2, 4, 3)
        return x1_fb, _static_fp8_triton_fallback(m_fb, input_scale)

    x1 = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    q = torch.empty((rows, D), dtype=torch.float8_e4m3fn, device=x2.device)
    a2 = _ensure_aligned_32(a.reshape(-1, D))
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(mod)

    with torch.cuda.device(x2.device):
        fn(x2, a2, w1, mod2, idx1, scale1, x1, q)
    return x1.view(x.shape), q.view(x.shape)


@_adaln_gate_res_norm_mod_fp8_cute_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), x.new_empty(x.shape, dtype=torch.float8_e4m3fn)


def adaln_gate_res_norm_mod_fp8_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL fused gate-residual + RMSNorm + AdaLN + static FP8 E4M3 quant."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, w, mod, input_scale)):
        raise ValueError("MiniMax-H3 CuTe-DSL gate_res_norm_mod_fp8 does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_fp8_cute(x, a, w, mod, idx, input_scale)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_ext_cute",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_gate_res_norm_mod_ext_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    prev_gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque SM100+ CuTe-DSL op: cross-block gate_res_norm_mod with external prev_gate (cols 1/0)."""
    _validate_common(x, w, mod, a=a, prev_gate=prev_gate)
    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    idx1 = _prep_idx(idx, rows, x2.device)

    if rows == 0:
        return (
            torch.empty(x.shape, dtype=torch.bfloat16, device=x2.device),
            torch.empty(x.shape, dtype=torch.bfloat16, device=x2.device),
        )

    fn = _get_or_disable_compiled(x2.device, _get_compiled_ext, "AdaLN-ext")
    if fn is None:
        return fused_adaln.h3_gate_res_norm_mod_ext(x, a, prev_gate, w, mod, idx, EPS, 1, 0)

    x1 = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    m = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    a2 = _ensure_aligned_32(a.reshape(-1, D))
    gate2 = _ensure_gate_aligned_32(prev_gate)
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(mod)

    with torch.cuda.device(x2.device):
        fn(x2, a2, gate2, w1, mod2, idx1, x1, m)
    return x1.view(x.shape), m.view(x.shape)


@_adaln_gate_res_norm_mod_ext_cute_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    prev_gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), x.new_empty(x.shape)


def adaln_gate_res_norm_mod_ext_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    prev_gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL cross-block gate-residual + RMSNorm + indexed AdaLN modulation."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, prev_gate, w, mod)):
        raise ValueError("MiniMax-H3 CuTe-DSL gate_res_norm_mod_ext does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_ext_cute(x, a, prev_gate, w, mod, idx)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_ext_fp8_cute",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_gate_res_norm_mod_ext_fp8_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    prev_gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque SM100+ CuTe-DSL op: cross-block gate_res_norm_mod (cols 1/0) + static FP8 quant."""
    _validate_common(x, w, mod, a=a, prev_gate=prev_gate)
    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    idx1 = _prep_idx(idx, rows, x2.device)
    scale1 = _prep_scale(input_scale, x2.device)

    if rows == 0:
        return (
            torch.empty(x.shape, dtype=torch.bfloat16, device=x2.device),
            torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x2.device),
        )

    fn = _get_or_disable_compiled(x2.device, _get_compiled_ext_fp8, "AdaLN-ext-FP8")
    if fn is None:
        x1_fb, m_fb = fused_adaln.h3_gate_res_norm_mod_ext(x, a, prev_gate, w, mod, idx, EPS, 1, 0)
        return x1_fb, _static_fp8_triton_fallback(m_fb, input_scale)

    x1 = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    q = torch.empty((rows, D), dtype=torch.float8_e4m3fn, device=x2.device)
    a2 = _ensure_aligned_32(a.reshape(-1, D))
    gate2 = _ensure_gate_aligned_32(prev_gate)
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(mod)

    with torch.cuda.device(x2.device):
        fn(x2, a2, gate2, w1, mod2, idx1, scale1, x1, q)
    return x1.view(x.shape), q.view(x.shape)


@_adaln_gate_res_norm_mod_ext_fp8_cute_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    prev_gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape), x.new_empty(x.shape, dtype=torch.float8_e4m3fn)


def adaln_gate_res_norm_mod_ext_fp8_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    prev_gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL cross-block gate-residual + RMSNorm + AdaLN + static FP8 quant."""
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (x, a, prev_gate, w, mod, input_scale)
    ):
        raise ValueError("MiniMax-H3 CuTe-DSL gate_res_norm_mod_ext_fp8 does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_ext_fp8_cute(
        x, a, prev_gate, w, mod, idx, input_scale
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_norm_mod_fp8_cute",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_norm_mod_fp8_cute_op(
    x: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
) -> torch.Tensor:
    """Opaque SM100+ CuTe-DSL op: block-0 RMSNorm + AdaLN (cols 1/0) + static FP8 E4M3 quant."""
    _validate_common(x, w, mod)
    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    idx1 = _prep_idx(idx, rows, x2.device)
    scale1 = _prep_scale(input_scale, x2.device)

    if rows == 0:
        return torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x2.device)

    fn = _get_or_disable_compiled(x2.device, _get_compiled_norm_mod_fp8, "AdaLN-norm-mod-FP8")
    if fn is None:
        m_fb = fused_adaln.h3_norm_mod(x, w, mod, idx, EPS, 1, 0)
        return _static_fp8_triton_fallback(m_fb, input_scale)

    q = torch.empty((rows, D), dtype=torch.float8_e4m3fn, device=x2.device)
    w1 = _ensure_aligned_32(w)
    mod2 = _ensure_aligned_32(mod)

    with torch.cuda.device(x2.device):
        fn(x2, w1, mod2, idx1, scale1, q)
    return q.view(x.shape)


@_adaln_norm_mod_fp8_cute_op.register_fake
def _(
    x: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty(x.shape, dtype=torch.float8_e4m3fn)


def adaln_norm_mod_fp8_cute(
    x: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
) -> torch.Tensor:
    """Blackwell SM100+ CuTe-DSL block-0 RMSNorm + indexed AdaLN + static FP8 E4M3 quant."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, w, mod, input_scale)):
        raise ValueError("MiniMax-H3 CuTe-DSL norm_mod_fp8 does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_norm_mod_fp8_cute(x, w, mod, idx, input_scale)
