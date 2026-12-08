# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blackwell SM100+ CuTe-DSL bit-exact fused AdaLN + static NVFP4 quantization kernels.

Covers all three MiniMax-H3 NVFP4 AdaLN sites at ``D = 5376`` with **instruction-level
and reduction-tree-level bit-exact alignment** to stock MiniMax-H3 + TRT-LLM
``quantization.cuh:499-534`` (targeting ``|cand - ctrl| = 0.0`` and E2E ``LPIPS = 0.0000``
for zero-drift multi-candidate combine):

1. ``gate_res_norm_mod_nvfp4`` (pre-FFN, 43 calls/step; stock = ``adaln_cute.py`` + ``quantization.cuh``):
   - Exact ``THREADS = 224`` (7 warps, ``min_blocks_per_mp = 5``, 760 resident CTAs, 100% active).
   - Exact ``PART2 = 7168`` byte split: Segment 1 (microblocks ``0..223``, 1 microblock/thread via
     ``v8``) + Segment 2 (microblocks ``224..335``, 2 threads/microblock via ``v4`` + 1 warp shuffle).
   - Exact ``adaln_cute.py`` 7-warp ``sum_sq`` reduction tree, ``rsqrt(tot*(1/D)+eps, fastmath=True)``,
     ``bf16((x1 * w) * rstd)``, ``bf16((n + n * scale) + shift)``, and verbatim ``quantization.cuh``.

2. ``gate_res_norm_mod_ext_nvfp4`` (cross-block pre-QKV, 38 calls/step; stock = live Triton
   ``_minimax_h3_adaln_pow2_bf16_kernel.ptx`` + ``quantization.cuh``):
   - Exact ``THREADS = 256`` (8 warps, ``min_blocks_per_mp = 4``, 608 resident CTAs), ``BLOCK_D = 8192``:
     Chunk 0 (``0..2047``), Chunk 1 (``2048..4095``), Chunk 2 (``4096..5375``, warps ``0..4`` =
     ``tidx < 160``, warp-uniform zero divergence), Chunk 3 (``0.0``).
   - Exact Triton PTX ``fma.rn.f32x2(a, gate, x) -> bf16``, exact binary ``sum_sq`` tree
     (``mul.f32x2`` + ``fma.rn.f32x2`` + ``add.f32x2``), exact butterfly warp sum ``16,8,4,2,1``,
     exact 8-warp butterfly ``4,2,1``, exact ``div.full.f32(tot, 5376.0f) + eps -> rsqrt.approx.ftz.f32``,
     ``bf16((rstd * x1) * w)``, ``bf16(fma.rn.f32x2(scale + 1.0f, nb, shift))``, and verbatim
     ``quantization.cuh``.

3. ``norm_mod_nvfp4`` (block-0 pre-QKV, 1 call/step; stock = live Triton
   ``_minimax_h3_adaln_kernel.ptx`` + ``quantization.cuh``):
   - ``THREADS = 128`` (4 warps, ``min_blocks_per_mp = 8``), 6 chunks of ``CH = 1024`` elements
     matching Triton's 4-warp per-chunk reduction + ``div.full.f32`` + ``rsqrt.approx.ftz.f32`` +
     verbatim ``quantization.cuh``.
"""

from __future__ import annotations

import torch

from tensorrt_llm._utils import get_sm_version

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64, Uint32
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    _CUTE_AVAILABLE = True
except ImportError:
    _CUTE_AVAILABLE = False

D = 5376
MOD_COLS = 6
MOD_D = MOD_COLS * D
SF_VEC_SIZE = 16
NBLK = D // SF_VEC_SIZE  # 336 microblocks of 16 elements
ROW_BYTES = D * 2  # 10752 bytes
MOD_ROW_BYTES = MOD_D * 2  # 64512 bytes
Q_ROW_BYTES = D // 2  # 2688 bytes
SF_TILE_BYTES = 128 * NBLK  # 43008 bytes per 128-row swizzle tile

# Pre-FFN kernel (matches stock adaln_cute.py 7-warp layout & reduction)
THREADS_FFN = 224  # 7 warps, 100% active
PART2_FFN = THREADS_FFN * 32  # 7168 bytes (224 microblocks in seg 1, 112 in seg 2)
MIN_BLOCKS_FFN = 5  # 1120 threads/SM = 35 warps/SM, 760 resident CTAs

# Cross-block ext kernel (matches live Triton _minimax_h3_adaln_pow2_bf16_kernel 8-warp layout)
THREADS_EXT = 256  # 8 warps; chunk 2 active for tidx < 160 (warps 0..4, warp-uniform)
MIN_BLOCKS_EXT = 4  # 1024 threads/SM = 32 warps/SM, 608 resident CTAs

# Block-0 norm_mod kernel (matches live Triton _minimax_h3_adaln_kernel 4-warp 6x1024 layout)
THREADS_NM = 128  # 4 warps; chunk 5 active for tidx < 32 (warp 0, warp-uniform)
MIN_BLOCKS_NM = 8

PF_GRP = 8
PF_DIST = 925  # rows ahead to prefetch into L2 (matches proven adaln_cute.py)


def _pad_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


if _CUTE_AVAILABLE:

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
    def ld_stream_v8(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 "
            "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_keep_v8(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.L1::evict_last.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 8, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_stream_v4(addr: Int64, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b64 pol;\ncreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], pol;\n}",
            "=r,=r,=r,=r,l",
            side=True,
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
            side=True,
            loc=loc,
            ip=ip,
        )
        return _ext(res, T.i32(), 4, Uint32, loc=loc, ip=ip)

    @dsl_user_op
    def ld_keep_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.L1::evict_last.f32 $0, [$1];",
                "=f,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_v8_ef(addr: Int64, v, *, loc=None, ip=None):
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip)]
            + [Uint32(t).ir_value(loc=loc, ip=ip) for t in v],
            "st.global.L1::no_allocate.L2::evict_first.v8.u32 "
            "[$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
            "l,r,r,r,r,r,r,r,r",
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
    def st_q_v2(addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
        """Store 8 bytes of packed E2M1 bypassing L1 (``.cg``) while keeping L2 warm for GEMM."""
        _asm(
            None,
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(v0).ir_value(loc=loc, ip=ip),
                Uint32(v1).ir_value(loc=loc, ip=ip),
            ],
            "st.global.cg.v2.u32 [$0], {$1, $2};",
            "l,r,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_q_u32(addr: Int64, v: Uint32, *, loc=None, ip=None):
        """Store 4 bytes of packed E2M1 bypassing L1 (``.cg``) while keeping L2 warm for GEMM."""
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(v).ir_value(loc=loc, ip=ip)],
            "st.global.cg.u32 [$0], $1;",
            "l,r",
            side=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_sf_u32(addr: Int64, v: Uint32, *, loc=None, ip=None):
        """Store 4 swizzled E4M3 scale bytes bypassing L1 (``.cg``) while coalescing in L2."""
        _asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(v).ir_value(loc=loc, ip=ip)],
            "st.global.cg.u32 [$0], $1;",
            "l,r",
            side=True,
            loc=loc,
            ip=ip,
        )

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
    def ld_shared_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(
                T.f32(),
                [Int32(addr).ir_value(loc=loc, ip=ip)],
                "ld.shared.f32 $0, [$1];",
                "=f,r",
                side=True,
                loc=loc,
                ip=ip,
            )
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
    def fma_f32_to_bf16x2(a: Uint32, g: Uint32, x: Uint32, *, loc=None, ip=None) -> Uint32:
        """Exact live-Triton PTX residual: ``cvt.rn.bf16x2(fma.rn.f32x2(a.f32, g.f32, x.f32))``."""
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(a).ir_value(loc=loc, ip=ip),
                    Uint32(g).ir_value(loc=loc, ip=ip),
                    Uint32(x).ir_value(loc=loc, ip=ip),
                ],
                "{\n"
                ".reg .b32 a0, a1, g0, g1, x0, x1;\n"
                ".reg .f32 r0, r1;\n"
                ".reg .b64 ra, rg, rx, rr;\n"
                "shl.b32 a0, $1, 16; and.b32 a1, $1, 0xffff0000;\n"
                "shl.b32 g0, $2, 16; and.b32 g1, $2, 0xffff0000;\n"
                "shl.b32 x0, $3, 16; and.b32 x1, $3, 0xffff0000;\n"
                "mov.b64 ra, {a0, a1}; mov.b64 rg, {g0, g1}; mov.b64 rx, {x0, x1};\n"
                "fma.rn.f32x2 rr, ra, rg, rx;\n"
                "mov.b64 {r0, r1}, rr;\n"
                "cvt.rn.bf16x2.f32 $0, r1, r0;\n}",
                "=r,r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def sumsq_bf16x2(v: Uint32, acc0: Float32, acc1: Float32, *, loc=None, ip=None):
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
    def sumsq_chunk_triton(w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, *, loc=None, ip=None):
        """Exact live-Triton PTX 8-element chunk sum-of-squares pair ``(t_lo, t_hi)``.

        Matches ``_minimax_h3_adaln_pow2_bf16_kernel.ptx:767-789``:
            s0 = fma.rn.f32x2(w0, w0, mul.f32x2(w1, w1))
            s1 = fma.rn.f32x2(w2, w2, mul.f32x2(w3, w3))
            t  = add.f32x2(s0, s1)
        """
        res = _asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [Uint32(v).ir_value(loc=loc, ip=ip) for v in (w0, w1, w2, w3)],
            "{\n"
            ".reg .b32 lo, hi;\n"
            ".reg .b64 r0, r1, r2, r3, p1, p3, s0, s1, t;\n"
            "shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000; mov.b64 r0, {lo, hi};\n"
            "shl.b32 lo, $3, 16; and.b32 hi, $3, 0xffff0000; mov.b64 r1, {lo, hi};\n"
            "shl.b32 lo, $4, 16; and.b32 hi, $4, 0xffff0000; mov.b64 r2, {lo, hi};\n"
            "shl.b32 lo, $5, 16; and.b32 hi, $5, 0xffff0000; mov.b64 r3, {lo, hi};\n"
            "mul.rn.f32x2 p1, r1, r1;\n"
            "mul.rn.f32x2 p3, r3, r3;\n"
            "fma.rn.f32x2 s0, r0, r0, p1;\n"
            "fma.rn.f32x2 s1, r2, r2, p3;\n"
            "add.f32x2 t, s0, s1;\n"
            "mov.b64 {$0, $1}, t;\n}",
            "=f,=f,r,r,r,r",
            loc=loc,
            ip=ip,
        )
        return tuple(_ext(res, T.f32(), 2, Float32, loc=loc, ip=ip))

    @dsl_user_op
    def warp_sum_bfly_16_8_4_2_1(v: Float32, *, loc=None, ip=None) -> Float32:
        """Exact live-Triton PTX warp butterfly sum (deltas 16, 8, 4, 2, 1)."""
        return Float32(
            _asm(
                T.f32(),
                [Float32(v).ir_value(loc=loc, ip=ip)],
                "{\n.reg .f32 t, s;\nmov.f32 s, $1;\n"
                "shfl.sync.bfly.b32 t, s, 16, 0x1f, 0xffffffff; add.f32 s, s, t;\n"
                "shfl.sync.bfly.b32 t, s,  8, 0x1f, 0xffffffff; add.f32 s, s, t;\n"
                "shfl.sync.bfly.b32 t, s,  4, 0x1f, 0xffffffff; add.f32 s, s, t;\n"
                "shfl.sync.bfly.b32 t, s,  2, 0x1f, 0xffffffff; add.f32 s, s, t;\n"
                "shfl.sync.bfly.b32 t, s,  1, 0x1f, 0xffffffff; add.f32 $0, s, t;\n}",
                "=f,f",
                side=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def warp_sum_bfly_4_2_1(v: Float32, *, loc=None, ip=None) -> Float32:
        """Exact live-Triton PTX 8-warp butterfly sum (deltas 4, 2, 1)."""
        return Float32(
            _asm(
                T.f32(),
                [Float32(v).ir_value(loc=loc, ip=ip)],
                "{\n.reg .f32 t, s;\nmov.f32 s, $1;\n"
                "shfl.sync.bfly.b32 t, s, 4, 0x1f, 0xffffffff; add.f32 s, s, t;\n"
                "shfl.sync.bfly.b32 t, s, 2, 0x1f, 0xffffffff; add.f32 s, s, t;\n"
                "shfl.sync.bfly.b32 t, s, 1, 0x1f, 0xffffffff; add.f32 $0, s, t;\n}",
                "=f,f",
                side=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def warp_sum_bfly_2_1(v: Float32, *, loc=None, ip=None) -> Float32:
        """Exact live-Triton PTX 4-warp butterfly sum (deltas 2, 1)."""
        return Float32(
            _asm(
                T.f32(),
                [Float32(v).ir_value(loc=loc, ip=ip)],
                "{\n.reg .f32 t, s;\nmov.f32 s, $1;\n"
                "shfl.sync.bfly.b32 t, s, 2, 0x1f, 0xffffffff; add.f32 s, s, t;\n"
                "shfl.sync.bfly.b32 t, s, 1, 0x1f, 0xffffffff; add.f32 $0, s, t;\n}",
                "=f,f",
                side=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def fhmul2(a: Uint32, b: Uint32, *, loc=None, ip=None):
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
    def fhadd2(a: Uint32, c0: Float32, c1: Float32, *, loc=None, ip=None):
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
    def triton_rsqrt_mean_5376(tot: Float32, eps: Float32, *, loc=None, ip=None) -> Float32:
        """Exact live-Triton PTX lowering: ``div.full.f32(tot, 5376.0f) + eps -> rsqrt.approx.ftz.f32``."""
        return Float32(
            _asm(
                T.f32(),
                [Float32(tot).ir_value(loc=loc, ip=ip), Float32(eps).ir_value(loc=loc, ip=ip)],
                "{\n.reg .f32 m;\n"
                "div.full.f32 m, $1, 0f45A80000;\n"
                "add.f32 m, m, $2;\n"
                "rsqrt.approx.ftz.f32 $0, m;\n}",
                "=f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def norm_bf16x2_triton(x: Uint32, w: Uint32, rstd: Float32, *, loc=None, ip=None) -> Uint32:
        """Exact live-Triton PTX lowering: ``bf16((rstd * x.f32) * w.f32)``."""
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(x).ir_value(loc=loc, ip=ip),
                    Uint32(w).ir_value(loc=loc, ip=ip),
                    Float32(rstd).ir_value(loc=loc, ip=ip),
                ],
                "{\n"
                ".reg .b32 x0, x1, w0, w1;\n"
                ".reg .f32 t0, t1;\n"
                ".reg .b64 rx, rw, rrs, rt;\n"
                "shl.b32 x0, $1, 16; and.b32 x1, $1, 0xffff0000;\n"
                "shl.b32 w0, $2, 16; and.b32 w1, $2, 0xffff0000;\n"
                "mov.b64 rx, {x0, x1}; mov.b64 rw, {w0, w1}; mov.b64 rrs, {$3, $3};\n"
                "mul.rn.f32x2 rt, rrs, rx;\n"
                "mul.rn.f32x2 rt, rt, rw;\n"
                "mov.b64 {t0, t1}, rt;\n"
                "cvt.rn.bf16x2.f32 $0, t1, t0;\n}",
                "=r,r,r,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def mod_bf16x2_triton(nb: Uint32, sv: Uint32, hv: Uint32, *, loc=None, ip=None) -> Uint32:
        """Exact live-Triton PTX lowering: ``bf16(fma.rn.f32x2(sv.f32 + 1.0f, nb.f32, hv.f32))``."""
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(nb).ir_value(loc=loc, ip=ip),
                    Uint32(sv).ir_value(loc=loc, ip=ip),
                    Uint32(hv).ir_value(loc=loc, ip=ip),
                ],
                "{\n"
                ".reg .b32 n0, n1, s0, s1, h0, h1;\n"
                ".reg .f32 one, y0, y1;\n"
                ".reg .b64 rn, rs, rh, rone, ry;\n"
                "shl.b32 n0, $1, 16; and.b32 n1, $1, 0xffff0000;\n"
                "shl.b32 s0, $2, 16; and.b32 s1, $2, 0xffff0000;\n"
                "shl.b32 h0, $3, 16; and.b32 h1, $3, 0xffff0000;\n"
                "mov.f32 one, 0f3F800000;\n"
                "mov.b64 rn, {n0, n1}; mov.b64 rs, {s0, s1}; mov.b64 rh, {h0, h1};\n"
                "mov.b64 rone, {one, one};\n"
                "add.f32x2 rs, rs, rone;\n"
                "fma.rn.f32x2 ry, rs, rn, rh;\n"
                "mov.b64 {y0, y1}, ry;\n"
                "cvt.rn.bf16x2.f32 $0, y1, y0;\n}",
                "=r,r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def bf16x2_absmax4(
        w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, *, loc=None, ip=None
    ) -> Uint32:
        """Per-half BF16x2 absmax across 4 bf16x2 words (8 BF16 elements)."""
        return Uint32(
            _asm(
                T.i32(),
                [Uint32(v).ir_value(loc=loc, ip=ip) for v in (w0, w1, w2, w3)],
                "{\n.reg .b32 a, t;\n"
                "abs.bf16x2 a, $1;\nabs.bf16x2 t, $2;\nmax.bf16x2 a, a, t;\n"
                "abs.bf16x2 t, $3;\nmax.bf16x2 a, a, t;\nabs.bf16x2 t, $4;\n"
                "max.bf16x2 $0, a, t;\n}",
                "=r,r,r,r,r",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def shfl_xor1_u32(v: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Uint32(v).ir_value(loc=loc, ip=ip)],
                "shfl.sync.bfly.b32 $0, $1, 1, 0x1f, 0xffffffff;",
                "=r,r",
                side=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def nvfp4_sf_and_os_stock(
        yb0: Uint32,
        yb1: Uint32,
        yb2: Uint32,
        yb3: Uint32,
        yb4: Uint32,
        yb5: Uint32,
        yb6: Uint32,
        yb7: Uint32,
        gs: Float32,
        *,
        loc=None,
        ip=None,
    ):
        """Exact stock ``quantization.cuh:499-506`` scale + outputScale for 16 elements in 1 thread."""
        ptx = "\n".join(
            [
                "{",
                ".reg .b32 m0, m1, m2, t, mu, sfw;",
                ".reg .b16 hlo, hhi, mh, sfh;",
                ".reg .f32 vmax, r6, rgs, s, sff, os, zero;",
                ".reg .pred z;",
                "abs.bf16x2 m0, $2; abs.bf16x2 t, $3; max.bf16x2 m0, m0, t;",
                "abs.bf16x2 m1, $4; abs.bf16x2 t, $5; max.bf16x2 m1, m1, t;",
                "max.bf16x2 m0, m0, m1;",
                "abs.bf16x2 m1, $6; abs.bf16x2 t, $7; max.bf16x2 m1, m1, t;",
                "abs.bf16x2 m2, $8; abs.bf16x2 t, $9; max.bf16x2 m2, m2, t;",
                "max.bf16x2 m1, m1, m2;",
                "max.bf16x2 m0, m0, m1;",
                "mov.b32 {hlo, hhi}, m0; max.bf16 mh, hlo, hhi;",
                "cvt.u32.u16 mu, mh; shl.b32 mu, mu, 16; mov.b32 vmax, mu;",
                "rcp.approx.ftz.f32 r6, 0f40C00000;",
                "mul.rn.f32 s, vmax, r6; mul.rn.f32 s, $10, s;",
                "mov.f32 zero, 0f00000000;",
                "cvt.rn.satfinite.e4m3x2.f32 sfh, zero, s;",
                "cvt.u32.u16 $0, sfh; and.b32 $0, $0, 255;",
                "cvt.rn.f16x2.e4m3x2 sfw, sfh; mov.b32 {hlo, hhi}, sfw; cvt.f32.f16 sff, hlo;",
                "rcp.approx.ftz.f32 rgs, $10;",
                "mul.rn.f32 os, sff, rgs; rcp.approx.ftz.f32 os, os;",
                "setp.eq.f32 z, vmax, zero; selp.f32 $1, zero, os, z;",
                "}",
            ]
        )
        res = _asm(
            llvm.StructType.get_literal([T.i32(), T.f32()]),
            [Uint32(v).ir_value(loc=loc, ip=ip) for v in (yb0, yb1, yb2, yb3, yb4, yb5, yb6, yb7)]
            + [Float32(gs).ir_value(loc=loc, ip=ip)],
            ptx,
            "=r,=f,r,r,r,r,r,r,r,r,f",
            loc=loc,
            ip=ip,
        )
        sf_b = Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip))
        os = Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip))
        return sf_b, os

    @dsl_user_op
    def nvfp4_sf_and_os_pair_stock(
        amax_a: Uint32,
        amax_b: Uint32,
        gs: Float32,
        *,
        loc=None,
        ip=None,
    ):
        """Exact stock ``quantization.cuh:473-506`` scale + outputScale from paired 8-element absmaxes."""
        ptx = "\n".join(
            [
                "{",
                ".reg .b32 a, mu, sfw;",
                ".reg .b16 hlo, hhi, mh, sfh;",
                ".reg .f32 vmax, r6, rgs, s, sff, os, zero;",
                ".reg .pred z;",
                "max.bf16x2 a, $2, $3;",
                "mov.b32 {hlo, hhi}, a; max.bf16 mh, hlo, hhi;",
                "cvt.u32.u16 mu, mh; shl.b32 mu, mu, 16; mov.b32 vmax, mu;",
                "rcp.approx.ftz.f32 r6, 0f40C00000;",
                "mul.rn.f32 s, vmax, r6; mul.rn.f32 s, $4, s;",
                "mov.f32 zero, 0f00000000;",
                "cvt.rn.satfinite.e4m3x2.f32 sfh, zero, s;",
                "cvt.u32.u16 $0, sfh; and.b32 $0, $0, 255;",
                "cvt.rn.f16x2.e4m3x2 sfw, sfh; mov.b32 {hlo, hhi}, sfw; cvt.f32.f16 sff, hlo;",
                "rcp.approx.ftz.f32 rgs, $4;",
                "mul.rn.f32 os, sff, rgs; rcp.approx.ftz.f32 os, os;",
                "setp.eq.f32 z, vmax, zero; selp.f32 $1, zero, os, z;",
                "}",
            ]
        )
        res = _asm(
            llvm.StructType.get_literal([T.i32(), T.f32()]),
            [
                Uint32(amax_a).ir_value(loc=loc, ip=ip),
                Uint32(amax_b).ir_value(loc=loc, ip=ip),
                Float32(gs).ir_value(loc=loc, ip=ip),
            ],
            ptx,
            "=r,=f,r,r,f",
            loc=loc,
            ip=ip,
        )
        sf_b = Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip))
        os = Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip))
        return sf_b, os

    @dsl_user_op
    def nvfp4_pack8(
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        os: Float32,
        *,
        loc=None,
        ip=None,
    ) -> Uint32:
        """Scale 8 BF16 elements (4 bf16x2 words) by ``os`` and pack to 1 uint32 (8x E2M1)."""
        body = [
            "{",
            ".reg .b32 lo, hi;",
            ".reg .f32 f0, f1;",
            ".reg .b64 rv, ros;",
            ".reg .b8 b0, b1, b2, b3;",
            "mov.b64 ros, {$5, $5};",
        ]
        for j in range(4):
            body.append(f"shl.b32 lo, ${1 + j}, 16;")
            body.append(f"and.b32 hi, ${1 + j}, 0xffff0000;")
            body.append("mov.b64 rv, {lo, hi};")
            body.append("mul.rn.f32x2 rv, rv, ros;")
            body.append("mov.b64 {f0, f1}, rv;")
            body.append(f"cvt.rn.satfinite.e2m1x2.f32 b{j}, f1, f0;")
        body.append("mov.b32 $0, {b0, b1, b2, b3};")
        body.append("}")
        return Uint32(
            _asm(
                T.i32(),
                [Uint32(v).ir_value(loc=loc, ip=ip) for v in (w0, w1, w2, w3)]
                + [Float32(os).ir_value(loc=loc, ip=ip)],
                "\n".join(body),
                "=r,r,r,r,r,f",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def pack_sf4_warp(sf_byte: Uint32, *, loc=None, ip=None) -> Uint32:
        """Pack 4 adjacent lanes' E4M3 scale bytes (lanes 4g..4g+3) into one u32 on lane 4g."""
        return Uint32(
            _asm(
                T.i32(),
                [Uint32(sf_byte).ir_value(loc=loc, ip=ip)],
                "{\n"
                ".reg .b32 s1, t, p, hi;\n"
                "shfl.sync.bfly.b32 s1, $1, 1, 0x1f, 0xffffffff;\n"
                "shl.b32 t, s1, 8;\n"
                "or.b32 p, $1, t;\n"
                "shfl.sync.bfly.b32 hi, p, 2, 0x1f, 0xffffffff;\n"
                "shl.b32 hi, hi, 16;\n"
                "or.b32 $0, p, hi;\n}",
                "=r,r",
                side=True,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def pack_sf4_even_lanes(sf_byte: Uint32, *, loc=None, ip=None) -> Uint32:
        """Pack 4 paired-microblock E4M3 scales on lanes (8g, 8g+2, 8g+4, 8g+6) into one u32 on lane 8g."""
        return Uint32(
            _asm(
                T.i32(),
                [Uint32(sf_byte).ir_value(loc=loc, ip=ip)],
                "{\n"
                ".reg .b32 s1, t, p, hi;\n"
                "shfl.sync.bfly.b32 s1, $1, 2, 0x1f, 0xffffffff;\n"
                "shl.b32 t, s1, 8;\n"
                "or.b32 p, $1, t;\n"
                "shfl.sync.bfly.b32 hi, p, 4, 0x1f, 0xffffffff;\n"
                "shl.b32 hi, hi, 16;\n"
                "or.b32 $0, p, hi;\n}",
                "=r,r",
                side=True,
                loc=loc,
                ip=ip,
            )
        )

    class _GateResNormModFfnBitExactKernel:
        """Bit-exact pre-FFN AdaLN + NVFP4 kernel matching stock ``adaln_cute.py`` (224 thr, 7 warps)
        + verbatim ``quantization.cuh:499-534``."""

        @cute.kernel
        def h3_gate_res_norm_mod_nvfp4_cute_kernel(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mScale: cute.Tensor,
            mX1: cute.Tensor,
            mQ: cute.Tensor,
            mSF: cute.Tensor,
            gate_ptr: Int64,
            gate_stride_bytes: Int64,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            row, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()
            M = mX.shape[0]

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            red_base = red.iterator.toint()

            if row >= M:
                r_tile = row // 128
                r_rem = row % 128
                r_sub = r_rem // 32
                r_mod = r_rem % 32
                sf_row_base = (
                    mSF.iterator.toint()
                    + Int64(r_tile) * Int64(SF_TILE_BYTES)
                    + Int64(r_mod * 16 + r_sub * 4)
                )
                if (tidx % 4) == 0:
                    st_sf_u32(sf_row_base + Int64((tidx // 4) * 512), Uint32(0))
                if (tidx % 8) == 0:
                    st_sf_u32(sf_row_base + Int64((56 + tidx // 8) * 512), Uint32(0))
            else:
                k = Int64(mIdx[row])
                off8 = Int64(tidx * 32)
                off4 = Int64(tidx * 16)
                row_off = Int64(row) * Int64(ROW_BYTES)

                if tidx == 0:
                    if row % PF_GRP == 0:
                        rp = row + PF_DIST
                        nrow = cutlass.min(M - rp, PF_GRP)
                        if nrow > 0:
                            pf_off = Int64(rp) * Int64(ROW_BYTES)
                            prefetch_l2(mX.iterator.toint() + pf_off, nrow * ROW_BYTES)
                            prefetch_l2(mA.iterator.toint() + pf_off, nrow * ROW_BYTES)

                x_p = mX.iterator.toint() + row_off
                a_p = mA.iterator.toint() + row_off
                g_p = gate_ptr + k * gate_stride_bytes
                xv = tuple(ld_stream_v8(x_p + off8)) + tuple(
                    ld_stream_v4(x_p + Int64(PART2_FFN) + off4)
                )
                av = tuple(ld_stream_v8(a_p + off8)) + tuple(
                    ld_stream_v4(a_p + Int64(PART2_FFN) + off4)
                )
                gv = tuple(ld_keep_v8(g_p + off8)) + tuple(
                    ld_keep_v4(g_p + Int64(PART2_FFN) + off4)
                )

                x1w = [fma_bf16x2(gv[q], av[q], xv[q]) for q in range(12)]
                x1_p = mX1.iterator.toint() + row_off
                st_v8_ef(x1_p + off8, [x1w[i] for i in range(8)])
                st_v4_ef(x1_p + Int64(PART2_FFN) + off4, [x1w[8 + i] for i in range(4)])

                acc0 = (Float32(0.0), Float32(0.0))
                acc1 = (Float32(0.0), Float32(0.0))
                for q in cutlass.range_constexpr(12):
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
                rstd = cute.math.rsqrt(tot * Float32(1.0 / D) + eps, fastmath=True)
                rs2 = (rstd, rstd)

                w_p = mW.iterator.toint()
                mod_p = mMod.iterator.toint() + k * Int64(MOD_ROW_BYTES)
                gs = ld_keep_f32(mScale.iterator.toint())
                q_row = mQ.iterator.toint() + Int64(row) * Int64(Q_ROW_BYTES)
                r_tile = row // 128
                r_rem = row % 128
                r_sub = r_rem // 32
                r_mod = r_rem % 32
                sf_row_base = (
                    mSF.iterator.toint()
                    + Int64(r_tile) * Int64(SF_TILE_BYTES)
                    + Int64(r_mod * 16 + r_sub * 4)
                )

                # Segment 1: 8 bf16x2 words = 1 complete 16-element microblock (blks 0..223)
                wv0 = ld_keep_v8(w_p + off8)
                nb0 = []
                for q in cutlass.range_constexpr(8):
                    t = mul2(fhmul2(x1w[q], wv0[q]), rs2)
                    nb0.append(pack_bf16x2(t[0], t[1]))
                sv0 = ld_keep_v8(mod_p + scale_off_bytes + off8)
                hv0 = ld_keep_v8(mod_p + shift_off_bytes + off8)
                yb0 = []
                for q in cutlass.range_constexpr(8):
                    u = fhmul2(nb0[q], sv0[q])
                    v = fhadd2(nb0[q], u[0], u[1])
                    mm = fhadd2(hv0[q], v[0], v[1])
                    yb0.append(pack_bf16x2(mm[0], mm[1]))
                sf_b0, os0 = nvfp4_sf_and_os_stock(
                    yb0[0], yb0[1], yb0[2], yb0[3], yb0[4], yb0[5], yb0[6], yb0[7], gs
                )
                q0 = nvfp4_pack8(yb0[0], yb0[1], yb0[2], yb0[3], os0)
                q1 = nvfp4_pack8(yb0[4], yb0[5], yb0[6], yb0[7], os0)
                st_q_v2(q_row + Int64(tidx * 8), q0, q1)
                packed4_0 = pack_sf4_warp(sf_b0)
                if (tidx % 4) == 0:
                    st_sf_u32(sf_row_base + Int64((tidx // 4) * 512), packed4_0)

                # Segment 2: 4 bf16x2 words = half microblock (blks 224..335, paired lanes 2m, 2m+1)
                wv1 = ld_keep_v4(w_p + Int64(PART2_FFN) + off4)
                nb1 = []
                for q in cutlass.range_constexpr(4):
                    t = mul2(fhmul2(x1w[8 + q], wv1[q]), rs2)
                    nb1.append(pack_bf16x2(t[0], t[1]))
                sv1 = ld_keep_v4(mod_p + scale_off_bytes + Int64(PART2_FFN) + off4)
                hv1 = ld_keep_v4(mod_p + shift_off_bytes + Int64(PART2_FFN) + off4)
                yb1 = []
                for q in cutlass.range_constexpr(4):
                    u = fhmul2(nb1[q], sv1[q])
                    v = fhadd2(nb1[q], u[0], u[1])
                    mm = fhadd2(hv1[q], v[0], v[1])
                    yb1.append(pack_bf16x2(mm[0], mm[1]))
                amax8 = bf16x2_absmax4(yb1[0], yb1[1], yb1[2], yb1[3])
                other8 = shfl_xor1_u32(amax8)
                sf_b1, os1 = nvfp4_sf_and_os_pair_stock(amax8, other8, gs)
                q2 = nvfp4_pack8(yb1[0], yb1[1], yb1[2], yb1[3], os1)
                st_q_u32(q_row + Int64(THREADS_FFN * 8 + tidx * 4), q2)
                packed4_1 = pack_sf4_even_lanes(sf_b1)
                if (tidx % 8) == 0:
                    st_sf_u32(sf_row_base + Int64((56 + tidx // 8) * 512), packed4_1)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mScale: cute.Tensor,
            mX1: cute.Tensor,
            mQ: cute.Tensor,
            mSF: cute.Tensor,
            gate_ptr: Int64,
            gate_stride_bytes: Int64,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            m_pad = mSF.shape[0]
            self.h3_gate_res_norm_mod_nvfp4_cute_kernel(
                mX,
                mA,
                mW,
                mMod,
                mIdx,
                mScale,
                mX1,
                mQ,
                mSF,
                gate_ptr,
                gate_stride_bytes,
                scale_off_bytes,
                shift_off_bytes,
                eps,
            ).launch(
                grid=[m_pad, 1, 1],
                block=[THREADS_FFN, 1, 1],
                min_blocks_per_mp=MIN_BLOCKS_FFN,
                preferred_smem_carveout=0,
                stream=stream,
            )

    class _GateResNormModExtBitExactKernel:
        """Bit-exact cross-block ext AdaLN + NVFP4 kernel matching live Triton
        ``_minimax_h3_adaln_pow2_bf16_kernel.ptx`` (256 thr, 8 warps, BLOCK_D=8192)
        + verbatim ``quantization.cuh:499-534``."""

        @cute.kernel
        def h3_gate_res_norm_mod_nvfp4_cute_kernel(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mScale: cute.Tensor,
            mX1: cute.Tensor,
            mQ: cute.Tensor,
            mSF: cute.Tensor,
            gate_ptr: Int64,
            gate_stride_bytes: Int64,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            row, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()
            M = mX.shape[0]

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
            red_base = red.iterator.toint()

            if row >= M:
                r_tile = row // 128
                r_rem = row % 128
                r_sub = r_rem // 32
                r_mod = r_rem % 32
                sf_row_base = (
                    mSF.iterator.toint()
                    + Int64(r_tile) * Int64(SF_TILE_BYTES)
                    + Int64(r_mod * 16 + r_sub * 4)
                )
                if (tidx % 8) == 0:
                    g = tidx // 8
                    st_sf_u32(sf_row_base + Int64(g * 512), Uint32(0))
                    st_sf_u32(sf_row_base + Int64((32 + g) * 512), Uint32(0))
                    if tidx < 160:
                        st_sf_u32(sf_row_base + Int64((64 + g) * 512), Uint32(0))
            else:
                k = Int64(mIdx[row])
                off4 = Int64(tidx * 16)
                row_off = Int64(row) * Int64(ROW_BYTES)

                if tidx == 0:
                    if row % PF_GRP == 0:
                        rp = row + PF_DIST
                        nrow = cutlass.min(M - rp, PF_GRP)
                        if nrow > 0:
                            pf_off = Int64(rp) * Int64(ROW_BYTES)
                            prefetch_l2(mX.iterator.toint() + pf_off, nrow * ROW_BYTES)
                            prefetch_l2(mA.iterator.toint() + pf_off, nrow * ROW_BYTES)

                x_p = mX.iterator.toint() + row_off
                a_p = mA.iterator.toint() + row_off
                g_p = gate_ptr + k * gate_stride_bytes
                x1_p = mX1.iterator.toint() + row_off

                # Chunk 0: elements 0..2047 (bytes 0..4095)
                x0v = ld_stream_v4(x_p + off4)
                a0v = ld_stream_v4(a_p + off4)
                g0v = ld_keep_v4(g_p + off4)
                c0 = [fma_f32_to_bf16x2(a0v[q], g0v[q], x0v[q]) for q in range(4)]
                st_v4_ef(x1_p + off4, c0)
                t0_0, t0_1 = sumsq_chunk_triton(c0[0], c0[1], c0[2], c0[3])

                # Chunk 1: elements 2048..4095 (bytes 4096..8191)
                x1v = ld_stream_v4(x_p + Int64(4096) + off4)
                a1v = ld_stream_v4(a_p + Int64(4096) + off4)
                g1v = ld_keep_v4(g_p + Int64(4096) + off4)
                c1 = [fma_f32_to_bf16x2(a1v[q], g1v[q], x1v[q]) for q in range(4)]
                st_v4_ef(x1_p + Int64(4096) + off4, c1)
                t1_0, t1_1 = sumsq_chunk_triton(c1[0], c1[1], c1[2], c1[3])

                # Chunk 2: elements 4096..5375 (bytes 8192..10751, active for warps 0..4: tidx < 160)
                c2_0 = Uint32(0)
                c2_1 = Uint32(0)
                c2_2 = Uint32(0)
                c2_3 = Uint32(0)
                t2_0 = Float32(0.0)
                t2_1 = Float32(0.0)
                if tidx < 160:
                    x2v = ld_stream_v4(x_p + Int64(8192) + off4)
                    a2v = ld_stream_v4(a_p + Int64(8192) + off4)
                    g2v = ld_keep_v4(g_p + Int64(8192) + off4)
                    c2_0 = fma_f32_to_bf16x2(a2v[0], g2v[0], x2v[0])
                    c2_1 = fma_f32_to_bf16x2(a2v[1], g2v[1], x2v[1])
                    c2_2 = fma_f32_to_bf16x2(a2v[2], g2v[2], x2v[2])
                    c2_3 = fma_f32_to_bf16x2(a2v[3], g2v[3], x2v[3])
                    st_v4_ef(x1_p + Int64(8192) + off4, [c2_0, c2_1, c2_2, c2_3])
                    t2_0, t2_1 = sumsq_chunk_triton(c2_0, c2_1, c2_2, c2_3)

                # Exact Triton pow2 binary tree (lines 790-858): u0 = t0 + t1; v = u0 + t2; ss = v.lo + v.hi
                u0_0 = t0_0 + t1_0
                u0_1 = t0_1 + t1_1
                v_0 = u0_0 + t2_0
                v_1 = u0_1 + t2_1
                ss = warp_sum_bfly_16_8_4_2_1(v_0 + v_1)
                if lane == 0:
                    red[warp] = ss
                cute.arch.barrier()
                wval = ld_shared_f32(red_base + Int32((lane % 8) * 4))
                tot = warp_sum_bfly_4_2_1(wval)
                rstd = triton_rsqrt_mean_5376(tot, eps)

                w_p = mW.iterator.toint()
                mod_p = mMod.iterator.toint() + k * Int64(MOD_ROW_BYTES)
                gs = ld_keep_f32(mScale.iterator.toint())
                q_row = mQ.iterator.toint() + Int64(row) * Int64(Q_ROW_BYTES)
                r_tile = row // 128
                r_rem = row % 128
                r_sub = r_rem // 32
                r_mod = r_rem % 32
                sf_row_base = (
                    mSF.iterator.toint()
                    + Int64(r_tile) * Int64(SF_TILE_BYTES)
                    + Int64(r_mod * 16 + r_sub * 4)
                )

                # Quantize Chunk 0 (microblocks 0..127 -> q[0..1023], sf groups 0..31)
                w0v = ld_keep_v4(w_p + off4)
                nb0 = [norm_bf16x2_triton(c0[q], w0v[q], rstd) for q in range(4)]
                s0v = ld_keep_v4(mod_p + scale_off_bytes + off4)
                h0v = ld_keep_v4(mod_p + shift_off_bytes + off4)
                yb0 = [mod_bf16x2_triton(nb0[q], s0v[q], h0v[q]) for q in range(4)]
                am0 = bf16x2_absmax4(yb0[0], yb0[1], yb0[2], yb0[3])
                sf0, os0 = nvfp4_sf_and_os_pair_stock(am0, shfl_xor1_u32(am0), gs)
                st_q_u32(q_row + Int64(tidx * 4), nvfp4_pack8(yb0[0], yb0[1], yb0[2], yb0[3], os0))
                p0 = pack_sf4_even_lanes(sf0)
                if (tidx % 8) == 0:
                    st_sf_u32(sf_row_base + Int64((tidx // 8) * 512), p0)

                # Quantize Chunk 1 (microblocks 128..255 -> q[1024..2047], sf groups 32..63)
                w1v = ld_keep_v4(w_p + Int64(4096) + off4)
                nb1 = [norm_bf16x2_triton(c1[q], w1v[q], rstd) for q in range(4)]
                s1v = ld_keep_v4(mod_p + scale_off_bytes + Int64(4096) + off4)
                h1v = ld_keep_v4(mod_p + shift_off_bytes + Int64(4096) + off4)
                yb1 = [mod_bf16x2_triton(nb1[q], s1v[q], h1v[q]) for q in range(4)]
                am1 = bf16x2_absmax4(yb1[0], yb1[1], yb1[2], yb1[3])
                sf1, os1 = nvfp4_sf_and_os_pair_stock(am1, shfl_xor1_u32(am1), gs)
                st_q_u32(
                    q_row + Int64(1024 + tidx * 4),
                    nvfp4_pack8(yb1[0], yb1[1], yb1[2], yb1[3], os1),
                )
                p1 = pack_sf4_even_lanes(sf1)
                if (tidx % 8) == 0:
                    st_sf_u32(sf_row_base + Int64((32 + tidx // 8) * 512), p1)

                # Quantize Chunk 2 (microblocks 256..335 -> q[2048..2687], sf groups 64..83; warps 0..4)
                if tidx < 160:
                    w2v = ld_keep_v4(w_p + Int64(8192) + off4)
                    nb2_0 = norm_bf16x2_triton(c2_0, w2v[0], rstd)
                    nb2_1 = norm_bf16x2_triton(c2_1, w2v[1], rstd)
                    nb2_2 = norm_bf16x2_triton(c2_2, w2v[2], rstd)
                    nb2_3 = norm_bf16x2_triton(c2_3, w2v[3], rstd)
                    s2v = ld_keep_v4(mod_p + scale_off_bytes + Int64(8192) + off4)
                    h2v = ld_keep_v4(mod_p + shift_off_bytes + Int64(8192) + off4)
                    yb2_0 = mod_bf16x2_triton(nb2_0, s2v[0], h2v[0])
                    yb2_1 = mod_bf16x2_triton(nb2_1, s2v[1], h2v[1])
                    yb2_2 = mod_bf16x2_triton(nb2_2, s2v[2], h2v[2])
                    yb2_3 = mod_bf16x2_triton(nb2_3, s2v[3], h2v[3])
                    am2 = bf16x2_absmax4(yb2_0, yb2_1, yb2_2, yb2_3)
                    sf2, os2 = nvfp4_sf_and_os_pair_stock(am2, shfl_xor1_u32(am2), gs)
                    st_q_u32(
                        q_row + Int64(2048 + tidx * 4),
                        nvfp4_pack8(yb2_0, yb2_1, yb2_2, yb2_3, os2),
                    )
                    p2 = pack_sf4_even_lanes(sf2)
                    if (tidx % 8) == 0:
                        st_sf_u32(sf_row_base + Int64((64 + tidx // 8) * 512), p2)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mA: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mScale: cute.Tensor,
            mX1: cute.Tensor,
            mQ: cute.Tensor,
            mSF: cute.Tensor,
            gate_ptr: Int64,
            gate_stride_bytes: Int64,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            m_pad = mSF.shape[0]
            self.h3_gate_res_norm_mod_nvfp4_cute_kernel(
                mX,
                mA,
                mW,
                mMod,
                mIdx,
                mScale,
                mX1,
                mQ,
                mSF,
                gate_ptr,
                gate_stride_bytes,
                scale_off_bytes,
                shift_off_bytes,
                eps,
            ).launch(
                grid=[m_pad, 1, 1],
                block=[THREADS_EXT, 1, 1],
                min_blocks_per_mp=MIN_BLOCKS_EXT,
                preferred_smem_carveout=0,
                stream=stream,
            )

    class _NormModBitExactKernel:
        """Bit-exact block-0 norm_mod + NVFP4 kernel matching live Triton ``_minimax_h3_adaln_kernel``
        (128 thr, 4 warps, 6x1024 chunks) + verbatim ``quantization.cuh:499-534``."""

        @cute.kernel
        def h3_norm_mod_nvfp4_cute_kernel(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mScale: cute.Tensor,
            mQ: cute.Tensor,
            mSF: cute.Tensor,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            row, _, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()
            M = mX.shape[0]

            smem = cutlass.utils.SmemAllocator()
            red = smem.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
            red_base = red.iterator.toint()

            if row >= M:
                r_tile = row // 128
                r_rem = row % 128
                r_sub = r_rem // 32
                r_mod = r_rem % 32
                sf_row_base = (
                    mSF.iterator.toint()
                    + Int64(r_tile) * Int64(SF_TILE_BYTES)
                    + Int64(r_mod * 16 + r_sub * 4)
                )
                if (tidx % 8) == 0:
                    g = tidx // 8
                    for ch in cutlass.range_constexpr(5):
                        st_sf_u32(sf_row_base + Int64((ch * 16 + g) * 512), Uint32(0))
                    if tidx < 32:
                        st_sf_u32(sf_row_base + Int64((80 + g) * 512), Uint32(0))
            else:
                k = Int64(mIdx[row])
                off4 = Int64(tidx * 16)
                row_off = Int64(row) * Int64(ROW_BYTES)

                if tidx == 0:
                    if row % PF_GRP == 0:
                        rp = row + PF_DIST
                        nrow = cutlass.min(M - rp, PF_GRP)
                        if nrow > 0:
                            pf_off = Int64(rp) * Int64(ROW_BYTES)
                            prefetch_l2(mX.iterator.toint() + pf_off, nrow * ROW_BYTES)

                x_p = mX.iterator.toint() + row_off
                tot = Float32(0.0)
                c_list = []
                for ch in cutlass.range_constexpr(5):
                    xv = ld_stream_v4(x_p + Int64(ch * 2048) + off4)
                    c_list.append(xv)
                    t_lo, t_hi = sumsq_chunk_triton(xv[0], xv[1], xv[2], xv[3])
                    ws = warp_sum_bfly_16_8_4_2_1(t_lo + t_hi)
                    if lane == 0:
                        red[warp] = ws
                    cute.arch.barrier()
                    cs = warp_sum_bfly_2_1(ld_shared_f32(red_base + Int32((lane % 4) * 4)))
                    tot = tot + cs
                    cute.arch.barrier()

                c5_0 = Uint32(0)
                c5_1 = Uint32(0)
                c5_2 = Uint32(0)
                c5_3 = Uint32(0)
                t5_lo = Float32(0.0)
                t5_hi = Float32(0.0)
                if tidx < 32:
                    x5v = ld_stream_v4(x_p + Int64(10240) + off4)
                    c5_0, c5_1, c5_2, c5_3 = x5v[0], x5v[1], x5v[2], x5v[3]
                    t5_lo, t5_hi = sumsq_chunk_triton(c5_0, c5_1, c5_2, c5_3)
                ws5 = warp_sum_bfly_16_8_4_2_1(t5_lo + t5_hi)
                if lane == 0:
                    red[warp] = ws5
                cute.arch.barrier()
                cs5 = warp_sum_bfly_2_1(ld_shared_f32(red_base + Int32((lane % 4) * 4)))
                tot = tot + cs5
                rstd = triton_rsqrt_mean_5376(tot, eps)

                w_p = mW.iterator.toint()
                mod_p = mMod.iterator.toint() + k * Int64(MOD_ROW_BYTES)
                gs = ld_keep_f32(mScale.iterator.toint())
                q_row = mQ.iterator.toint() + Int64(row) * Int64(Q_ROW_BYTES)
                r_tile = row // 128
                r_rem = row % 128
                r_sub = r_rem // 32
                r_mod = r_rem % 32
                sf_row_base = (
                    mSF.iterator.toint()
                    + Int64(r_tile) * Int64(SF_TILE_BYTES)
                    + Int64(r_mod * 16 + r_sub * 4)
                )

                for ch in cutlass.range_constexpr(5):
                    ch_off = Int64(ch * 2048) + off4
                    xv = c_list[ch]
                    wv = ld_keep_v4(w_p + ch_off)
                    nb = [norm_bf16x2_triton(xv[q], wv[q], rstd) for q in range(4)]
                    sv = ld_keep_v4(mod_p + scale_off_bytes + ch_off)
                    hv = ld_keep_v4(mod_p + shift_off_bytes + ch_off)
                    yb = [mod_bf16x2_triton(nb[q], sv[q], hv[q]) for q in range(4)]
                    am = bf16x2_absmax4(yb[0], yb[1], yb[2], yb[3])
                    sf_b, os = nvfp4_sf_and_os_pair_stock(am, shfl_xor1_u32(am), gs)
                    st_q_u32(
                        q_row + Int64(ch * 512 + tidx * 4),
                        nvfp4_pack8(yb[0], yb[1], yb[2], yb[3], os),
                    )
                    pk = pack_sf4_even_lanes(sf_b)
                    if (tidx % 8) == 0:
                        st_sf_u32(sf_row_base + Int64((ch * 16 + tidx // 8) * 512), pk)

                if tidx < 32:
                    ch5_off = Int64(10240) + off4
                    w5v = ld_keep_v4(w_p + ch5_off)
                    nb5_0 = norm_bf16x2_triton(c5_0, w5v[0], rstd)
                    nb5_1 = norm_bf16x2_triton(c5_1, w5v[1], rstd)
                    nb5_2 = norm_bf16x2_triton(c5_2, w5v[2], rstd)
                    nb5_3 = norm_bf16x2_triton(c5_3, w5v[3], rstd)
                    s5v = ld_keep_v4(mod_p + scale_off_bytes + ch5_off)
                    h5v = ld_keep_v4(mod_p + shift_off_bytes + ch5_off)
                    yb5_0 = mod_bf16x2_triton(nb5_0, s5v[0], h5v[0])
                    yb5_1 = mod_bf16x2_triton(nb5_1, s5v[1], h5v[1])
                    yb5_2 = mod_bf16x2_triton(nb5_2, s5v[2], h5v[2])
                    yb5_3 = mod_bf16x2_triton(nb5_3, s5v[3], h5v[3])
                    am5 = bf16x2_absmax4(yb5_0, yb5_1, yb5_2, yb5_3)
                    sf5, os5 = nvfp4_sf_and_os_pair_stock(am5, shfl_xor1_u32(am5), gs)
                    st_q_u32(
                        q_row + Int64(2560 + tidx * 4),
                        nvfp4_pack8(yb5_0, yb5_1, yb5_2, yb5_3, os5),
                    )
                    pk5 = pack_sf4_even_lanes(sf5)
                    if (tidx % 8) == 0:
                        st_sf_u32(sf_row_base + Int64((80 + tidx // 8) * 512), pk5)

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mMod: cute.Tensor,
            mIdx: cute.Tensor,
            mScale: cute.Tensor,
            mQ: cute.Tensor,
            mSF: cute.Tensor,
            scale_off_bytes: Int64,
            shift_off_bytes: Int64,
            eps: Float32,
            stream: cuda.CUstream,
        ):
            m_pad = mSF.shape[0]
            self.h3_norm_mod_nvfp4_cute_kernel(
                mX,
                mW,
                mMod,
                mIdx,
                mScale,
                mQ,
                mSF,
                scale_off_bytes,
                shift_off_bytes,
                eps,
            ).launch(
                grid=[m_pad, 1, 1],
                block=[THREADS_NM, 1, 1],
                min_blocks_per_mp=MIN_BLOCKS_NM,
                preferred_smem_carveout=0,
                stream=stream,
            )

    _compiled_ffn: dict[int, object] = {}
    _compiled_ext: dict[int, object] = {}
    _compiled_norm_mod: dict[int, object] = {}

    def _compile_gate_res_kernel(kernel_obj):
        s = cute.sym_int()
        m_pad = cute.sym_int()
        n_mod = cute.sym_int()
        bf = cutlass.BFloat16
        fx = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=32)
        fa = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=32)
        fw = cute.runtime.make_fake_tensor(bf, (D,), stride=(1,), assumed_align=32)
        fmod = cute.runtime.make_fake_tensor(
            bf, (n_mod, MOD_D), stride=(MOD_D, 1), assumed_align=32
        )
        fidx = cute.runtime.make_fake_tensor(cutlass.Int32, (s,), stride=(1,), assumed_align=4)
        fscale = cute.runtime.make_fake_tensor(cutlass.Float32, (1,), stride=(1,), assumed_align=4)
        fx1 = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=32)
        fq = cute.runtime.make_fake_tensor(
            cutlass.Uint8, (s, D // 2), stride=(D // 2, 1), assumed_align=16
        )
        fsf = cute.runtime.make_fake_tensor(
            cutlass.Uint8, (m_pad, NBLK), stride=(NBLK, 1), assumed_align=16
        )
        return cute.compile(
            kernel_obj,
            fx,
            fa,
            fw,
            fmod,
            fidx,
            fscale,
            fx1,
            fq,
            fsf,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            Float32(0.0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    def _get_compiled_ffn(device_idx: int):
        fn = _compiled_ffn.get(device_idx)
        if fn is None:
            fn = _compile_gate_res_kernel(_GateResNormModFfnBitExactKernel())
            _compiled_ffn[device_idx] = fn
        return fn

    def _get_compiled_ext(device_idx: int):
        fn = _compiled_ext.get(device_idx)
        if fn is None:
            fn = _compile_gate_res_kernel(_GateResNormModExtBitExactKernel())
            _compiled_ext[device_idx] = fn
        return fn

    def _get_compiled_norm_mod(device_idx: int):
        fn = _compiled_norm_mod.get(device_idx)
        if fn is None:
            s = cute.sym_int()
            m_pad = cute.sym_int()
            n_mod = cute.sym_int()
            bf = cutlass.BFloat16
            fx = cute.runtime.make_fake_tensor(bf, (s, D), stride=(D, 1), assumed_align=32)
            fw = cute.runtime.make_fake_tensor(bf, (D,), stride=(1,), assumed_align=32)
            fmod = cute.runtime.make_fake_tensor(
                bf, (n_mod, MOD_D), stride=(MOD_D, 1), assumed_align=32
            )
            fidx = cute.runtime.make_fake_tensor(cutlass.Int32, (s,), stride=(1,), assumed_align=4)
            fscale = cute.runtime.make_fake_tensor(
                cutlass.Float32, (1,), stride=(1,), assumed_align=4
            )
            fq = cute.runtime.make_fake_tensor(
                cutlass.Uint8, (s, D // 2), stride=(D // 2, 1), assumed_align=16
            )
            fsf = cute.runtime.make_fake_tensor(
                cutlass.Uint8, (m_pad, NBLK), stride=(NBLK, 1), assumed_align=16
            )
            fn = cute.compile(
                _NormModBitExactKernel(),
                fx,
                fw,
                fmod,
                fidx,
                fscale,
                fq,
                fsf,
                Int64(0),
                Int64(0),
                Float32(0.0),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_norm_mod[device_idx] = fn
        return fn


def adaln_nvfp4_cute_available(device: torch.device | None = None) -> bool:
    """Return True when SM100+ Blackwell CuTe-DSL AdaLN+NVFP4 kernels are usable."""
    if not _CUTE_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    return get_sm_version() >= 100


def _ensure_aligned_32(t: torch.Tensor) -> torch.Tensor:
    """Ensure ``t`` is contiguous and 32-byte aligned for 256-bit ``ld/st.v8.u32`` instructions."""
    if not t.is_contiguous():
        t = t.contiguous()
    if t.data_ptr() % 32 != 0:
        t = t.clone()
    return t


def _ensure_gate_aligned_32(t: torch.Tensor) -> torch.Tensor:
    """Ensure 2D ``gate`` has unit inner stride and 32-byte-aligned base and row stride."""
    if (
        t.stride(-1) != 1
        or (t.data_ptr() % 32) != 0
        or ((t.stride(0) * t.element_size()) % 32) != 0
    ):
        t = t.contiguous()
        if t.data_ptr() % 32 != 0:
            t = t.clone()
    return t


def _prepare_scale(input_scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    if input_scale.device != device or input_scale.numel() != 1:
        raise ValueError(
            f"adaln_nvfp4_cute requires 1-element input_scale on {device}, "
            f"got device={input_scale.device} numel={input_scale.numel()}"
        )
    gs = input_scale if input_scale.dtype == torch.float32 else input_scale.float()
    if gs.ndim != 1 or gs.shape[0] != 1 or not gs.is_contiguous():
        gs = gs.reshape(1).contiguous()
    return gs


def _prepare_idx(idx: torch.Tensor, rows: int, device: torch.device) -> torch.Tensor:
    if idx.device != device or idx.ndim != 1 or idx.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"Expected 1D int32/int64 idx on {device}, "
            f"got device={idx.device} shape={tuple(idx.shape)} dtype={idx.dtype}"
        )
    if idx.shape[0] != rows:
        raise ValueError(
            f"Expected idx length {rows} matching flattened x rows, got {idx.shape[0]}"
        )
    idx1 = idx if idx.dtype == torch.int32 else idx.to(torch.int32)
    if not idx1.is_contiguous():
        idx1 = idx1.contiguous()
    return idx1


def _prepare_mod(mod: torch.Tensor, device: torch.device) -> torch.Tensor:
    if mod.device != device or mod.dtype != torch.bfloat16:
        raise ValueError(
            f"Expected CUDA BF16 mod on {device}, got device={mod.device} dtype={mod.dtype}"
        )
    if mod.ndim == 3 and mod.shape[1:] == (MOD_COLS, D):
        mod = mod.reshape(mod.shape[0], MOD_D)
    if mod.ndim != 2 or mod.shape[1] != MOD_D or mod.shape[0] < 1:
        raise ValueError(f"Expected mod of shape [>=1, {MOD_D}], got {tuple(mod.shape)}")
    return _ensure_aligned_32(mod)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_gate_res_norm_mod_nvfp4_cute",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_gate_res_norm_mod_nvfp4_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
    gate_col: int,
    scale_col: int,
    shift_col: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque SM100+ CuTe-DSL custom op for pre-FFN gate_res_norm_mod + static NVFP4 quant (D=5376)."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
    ):
        raise ValueError("adaln_gate_res_norm_mod_nvfp4_cute requires CUDA BF16 x, a, w")
    if (
        a.shape != x.shape
        or x.shape[-1] != D
        or x.ndim not in (2, 3)
        or (x.ndim == 3 and x.shape[0] != 1)
    ):
        raise ValueError(
            f"Expected x and a of shape [M, {D}] or [1, M, {D}], "
            f"got {tuple(x.shape)} vs {tuple(a.shape)}"
        )
    if w.ndim != 1 or w.shape[0] != D or a.device != x.device or w.device != x.device:
        raise ValueError(f"Expected w of shape ({D},) on {x.device}, got {tuple(w.shape)}")
    if not (0 <= gate_col < MOD_COLS and 0 <= scale_col < MOD_COLS and 0 <= shift_col < MOD_COLS):
        raise ValueError(f"Invalid modulation columns ({gate_col}, {scale_col}, {shift_col})")

    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    idx1 = _prepare_idx(idx, rows, x2.device)
    gs = _prepare_scale(input_scale, x2.device)
    mod2 = _prepare_mod(mod, x2.device)

    m_pad = _pad_up(rows, 128)
    x1 = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    q = torch.empty((rows, D // 2), dtype=torch.uint8, device=x2.device)
    sf = torch.empty((m_pad * NBLK,), dtype=torch.uint8, device=x2.device)
    if rows == 0:
        return x1.view(x.shape), q, sf

    a2 = _ensure_aligned_32(a.reshape(-1, D))
    w1 = _ensure_aligned_32(w)
    gate_ptr = mod2.data_ptr() + gate_col * ROW_BYTES
    gate_stride_bytes = mod2.stride(0) * 2
    scale_off_bytes = scale_col * ROW_BYTES
    shift_off_bytes = shift_col * ROW_BYTES

    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled_ffn(device_idx)(
            x2,
            a2,
            w1,
            mod2,
            idx1,
            gs,
            x1,
            q,
            sf.view(m_pad, NBLK),
            gate_ptr,
            gate_stride_bytes,
            scale_off_bytes,
            shift_off_bytes,
            float(eps),
        )
    return x1.view(x.shape), q, sf


@_adaln_gate_res_norm_mod_nvfp4_cute_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
    gate_col: int,
    scale_col: int,
    shift_col: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del a, w, mod, idx, input_scale, gate_col, scale_col, shift_col, eps
    rows = x.shape[0] if x.ndim == 2 else x.shape[-2]
    m_pad = ((rows + 127) // 128) * 128
    return (
        x.new_empty(x.shape),
        x.new_empty((rows, D // 2), dtype=torch.uint8),
        x.new_empty((m_pad * NBLK,), dtype=torch.uint8),
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_gate_res_norm_mod_ext_nvfp4_cute",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_gate_res_norm_mod_ext_nvfp4_cute_op(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
    scale_col: int,
    shift_col: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque SM100+ CuTe-DSL custom op for cross-block gate_res_norm_mod_ext + static NVFP4 quant (D=5376)."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
    ):
        raise ValueError("adaln_gate_res_norm_mod_ext_nvfp4_cute requires CUDA BF16 x, a, gate, w")
    if (
        a.shape != x.shape
        or x.shape[-1] != D
        or x.ndim not in (2, 3)
        or (x.ndim == 3 and x.shape[0] != 1)
    ):
        raise ValueError(
            f"Expected x and a of shape [M, {D}] or [1, M, {D}], "
            f"got {tuple(x.shape)} vs {tuple(a.shape)}"
        )
    if gate.ndim != 2 or gate.shape[1] != D or gate.shape[0] < 1 or gate.device != x.device:
        raise ValueError(
            f"Expected gate of shape [>=1, {D}] on {x.device}, got {tuple(gate.shape)}"
        )
    if w.ndim != 1 or w.shape[0] != D or a.device != x.device or w.device != x.device:
        raise ValueError(f"Expected w of shape ({D},) on {x.device}, got {tuple(w.shape)}")
    if not (0 <= scale_col < MOD_COLS and 0 <= shift_col < MOD_COLS):
        raise ValueError(f"Invalid modulation columns ({scale_col}, {shift_col})")

    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    idx1 = _prepare_idx(idx, rows, x2.device)
    gs = _prepare_scale(input_scale, x2.device)
    mod2 = _prepare_mod(mod, x2.device)

    m_pad = _pad_up(rows, 128)
    x1 = torch.empty((rows, D), dtype=torch.bfloat16, device=x2.device)
    q = torch.empty((rows, D // 2), dtype=torch.uint8, device=x2.device)
    sf = torch.empty((m_pad * NBLK,), dtype=torch.uint8, device=x2.device)
    if rows == 0:
        return x1.view(x.shape), q, sf

    a2 = _ensure_aligned_32(a.reshape(-1, D))
    gate2 = _ensure_gate_aligned_32(gate)
    w1 = _ensure_aligned_32(w)
    gate_ptr = gate2.data_ptr()
    gate_stride_bytes = gate2.stride(0) * 2
    scale_off_bytes = scale_col * ROW_BYTES
    shift_off_bytes = shift_col * ROW_BYTES

    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled_ext(device_idx)(
            x2,
            a2,
            w1,
            mod2,
            idx1,
            gs,
            x1,
            q,
            sf.view(m_pad, NBLK),
            gate_ptr,
            gate_stride_bytes,
            scale_off_bytes,
            shift_off_bytes,
            float(eps),
        )
    return x1.view(x.shape), q, sf


@_adaln_gate_res_norm_mod_ext_nvfp4_cute_op.register_fake
def _(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
    scale_col: int,
    shift_col: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del a, gate, w, mod, idx, input_scale, scale_col, shift_col, eps
    rows = x.shape[0] if x.ndim == 2 else x.shape[-2]
    m_pad = ((rows + 127) // 128) * 128
    return (
        x.new_empty(x.shape),
        x.new_empty((rows, D // 2), dtype=torch.uint8),
        x.new_empty((m_pad * NBLK,), dtype=torch.uint8),
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_adaln_norm_mod_nvfp4_cute",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _adaln_norm_mod_nvfp4_cute_op(
    x: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
    scale_col: int,
    shift_col: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opaque SM100+ CuTe-DSL custom op for norm_mod + static NVFP4 quant (D=5376)."""
    if not _CUTE_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if not x.is_cuda or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise ValueError("adaln_norm_mod_nvfp4_cute requires CUDA BF16 x, w")
    if x.shape[-1] != D or x.ndim not in (2, 3) or (x.ndim == 3 and x.shape[0] != 1):
        raise ValueError(f"Expected x of shape [M, {D}] or [1, M, {D}], got {tuple(x.shape)}")
    if w.ndim != 1 or w.shape[0] != D or w.device != x.device:
        raise ValueError(f"Expected w of shape ({D},) on {x.device}, got {tuple(w.shape)}")
    if not (0 <= scale_col < MOD_COLS and 0 <= shift_col < MOD_COLS):
        raise ValueError(f"Invalid modulation columns ({scale_col}, {shift_col})")

    x2 = _ensure_aligned_32(x.reshape(-1, D))
    rows = x2.shape[0]
    idx1 = _prepare_idx(idx, rows, x2.device)
    gs = _prepare_scale(input_scale, x2.device)
    mod2 = _prepare_mod(mod, x2.device)

    m_pad = _pad_up(rows, 128)
    q = torch.empty((rows, D // 2), dtype=torch.uint8, device=x2.device)
    sf = torch.empty((m_pad * NBLK,), dtype=torch.uint8, device=x2.device)
    if rows == 0:
        return q, sf

    w1 = _ensure_aligned_32(w)
    scale_off_bytes = scale_col * ROW_BYTES
    shift_off_bytes = shift_col * ROW_BYTES

    device_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled_norm_mod(device_idx)(
            x2,
            w1,
            mod2,
            idx1,
            gs,
            q,
            sf.view(m_pad, NBLK),
            scale_off_bytes,
            shift_off_bytes,
            float(eps),
        )
    return q, sf


@_adaln_norm_mod_nvfp4_cute_op.register_fake
def _(
    x: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
    scale_col: int,
    shift_col: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del w, mod, idx, input_scale, scale_col, shift_col, eps
    rows = x.shape[0] if x.ndim == 2 else x.shape[-2]
    m_pad = ((rows + 127) // 128) * 128
    return (
        x.new_empty((rows, D // 2), dtype=torch.uint8),
        x.new_empty((m_pad * NBLK,), dtype=torch.uint8),
    )


def adaln_gate_res_norm_mod_nvfp4_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
    gate_col: int,
    scale_col: int,
    shift_col: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL fused gate-residual + RMSNorm + AdaLN + static NVFP4 quant."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, w, mod)):
        raise ValueError("MiniMax-H3 CuTe-DSL gate_res_norm_mod_nvfp4 does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_gate_res_norm_mod_nvfp4_cute(
        x, a, w, mod, idx, input_scale, gate_col, scale_col, shift_col, eps
    )


def adaln_gate_res_norm_mod_ext_nvfp4_cute(
    x: torch.Tensor,
    a: torch.Tensor,
    gate: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
    scale_col: int,
    shift_col: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL fused ext gate-residual + RMSNorm + AdaLN + static NVFP4 quant."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, gate, w, mod)):
        raise ValueError(
            "MiniMax-H3 CuTe-DSL gate_res_norm_mod_ext_nvfp4 does not support autograd"
        )
    return torch.ops.trtllm.minimax_h3_v2_adaln_gate_res_norm_mod_ext_nvfp4_cute(
        x, a, gate, w, mod, idx, input_scale, scale_col, shift_col, eps
    )


def adaln_norm_mod_nvfp4_cute(
    x: torch.Tensor,
    w: torch.Tensor,
    mod: torch.Tensor,
    idx: torch.Tensor,
    input_scale: torch.Tensor,
    scale_col: int,
    shift_col: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blackwell SM100+ CuTe-DSL fused RMSNorm + AdaLN + static NVFP4 quant (no residual)."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, w, mod)):
        raise ValueError("MiniMax-H3 CuTe-DSL norm_mod_nvfp4 does not support autograd")
    return torch.ops.trtllm.minimax_h3_v2_adaln_norm_mod_nvfp4_cute(
        x, w, mod, idx, input_scale, scale_col, shift_col, eps
    )
