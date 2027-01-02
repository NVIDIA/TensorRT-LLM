# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL W8A16 rowwise tensor-core GEMM of the Hopper (SM90) ModelCore: 3 to 16 BF16 rows.

The kernel launches without programmatic dependent launch (PDL). ``compile_tc`` compiles one
variant and ``launch_tc`` runs it. ``w8a8.rowwise_w8a16_variant`` chooses the variant.

``mma.sync.m16n8k16`` takes the weight as A (16 rows of N) and the activations as B (8 rows of
M), both BF16: E4M3 widens to BF16 exactly and the BF16 activations are not quantized. Each
warp takes 64 consecutive K elements every ``num_warps * 64`` and accumulates its products in
FP32 tensor-core accumulators; the warps' partial sums add in warp order in shared memory, the
FP32 row scale multiplies the sum and it rounds once to BF16. No atomics, no workspace: two
calls on one input give the same bits. K must be a multiple of 64.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.memory import SmemAllocator


@dsl_user_op
def _ld_f32(addr: Uint64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Uint64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_bf16(addr: Uint64, v: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Uint64(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 h;\n\tcvt.rn.bf16.f32 h, $1;\n\tst.global.b16 [$0], h;\n\t}",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_v4_u32_stream(addr: Uint64, *, loc=None, ip=None):
    """Streaming 128-bit weight load: L1 no-allocate + L2 evict_first + 256B prefetch."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 4),
        [Uint64(addr).ir_value(loc=loc, ip=ip)],
        """{
        .reg .u64 pol;
        createpolicy.fractional.L2::evict_first.b64 pol, 1.0;
        ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], pol;
        }""",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _ld_v4_u32_keep(addr: Uint64, *, loc=None, ip=None):
    """Cached 128-bit activation load: L1 evict_last + L2 evict_last + 256B prefetch."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 4),
        [Uint64(addr).ir_value(loc=loc, ip=ip)],
        """{
        .reg .u64 pol;
        createpolicy.fractional.L2::evict_last.b64 pol, 1.0;
        ld.global.nc.L1::evict_last.L2::256B.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], pol;
        }""",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _e4m3x4_to_bf16x2_pair_fast(w4: Uint32, *, loc=None, ip=None):
    """Exact E4M3x4 -> BF16x2 pair using 2x F2FP + 4x HADD2.F32 + 2x PRMT.

    Every E4M3FN value has at most 3 mantissa bits, so the lower 16 bits of its FP32
    representation are identically zero and top-half byte extraction via `prmt.b32 0x7632`
    is bit-exact for all finite E4M3FN values (including subnormals and +/-0) while
    preserving quiet NaNs.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type, Uint32.mlir_type]),
        [Uint32(w4).ir_value(loc=loc, ip=ip)],
        """{
        .reg .b16 wlo, whi, h0, h1, h2, h3;
        .reg .b32 f16_01, f16_23, b0, b1, b2, b3;
        .reg .f32 f0, f1, f2, f3;
        mov.b32 {wlo, whi}, $2;
        cvt.rn.f16x2.e4m3x2 f16_01, wlo;
        cvt.rn.f16x2.e4m3x2 f16_23, whi;
        mov.b32 {h0, h1}, f16_01;
        mov.b32 {h2, h3}, f16_23;
        cvt.f32.f16 f0, h0;
        cvt.f32.f16 f1, h1;
        cvt.f32.f16 f2, h2;
        cvt.f32.f16 f3, h3;
        mov.b32 b0, f0;
        mov.b32 b1, f1;
        mov.b32 b2, f2;
        mov.b32 b3, f3;
        prmt.b32 $0, b0, b1, 0x7632;
        prmt.b32 $1, b2, b3, 0x7632;
        }""",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(Uint32.mlir_type, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _mma_m16n8k16_bf16(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([Float32.mlir_type] * 4),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Float32(c0).ir_value(loc=loc, ip=ip),
            Float32(c1).ir_value(loc=loc, ip=ip),
            Float32(c2).ir_value(loc=loc, ip=ip),
            Float32(c3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4)
    )


class _Fp8RowwiseTcKSplitKernel:
    """N-warp K-split W8A16 ``mma.sync.m16n8k16`` BF16 GEMM (BN = 16 or 32, BM = 8 * m_tiles).

    The row and token pointers are clamped once, so the K loop has no bounds branch. The weight
    loads stream (L1::no_allocate, L2::evict_first, L2::256B); the activation loads stay resident
    (L1::evict_last, L2::evict_last, L2::256B). PRMT packs the top halves of FP32 values into BF16
    pairs. The weight loads of the next K step issue one step ahead, into two register buffers when
    ``m_tiles == 1``. The warps reduce in shared memory without bank conflicts and store BF16 rows
    coalesced.
    """

    def __init__(
        self,
        bn: int = 16,
        m_tiles: int = 1,
        num_warps: int = 8,
    ) -> None:
        self.bn = bn
        self.n_tiles = bn // 16
        self.m_tiles = m_tiles
        self.num_warps = num_warps
        self.bm = 8 * m_tiles
        self.smem_stride_m = bn + 4
        self.use_pingpong = m_tiles == 1

    @cute.kernel
    def kernel(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        s_ptr: Uint64,
        out_ptr: Uint64,
        m_dim: Int32,
        n_dim: Int32,
        k_dim: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        cta_n, _, _ = cute.arch.block_idx()
        warp = tid // Int32(32)
        lane = tid & Int32(31)
        gid = lane // Int32(4)
        tid4 = lane & Int32(3)

        smem = SmemAllocator()
        part = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.num_warps * self.bm * self.smem_stride_m,)),
            byte_alignment=16,
        )

        row0_cta = cta_n * Int32(self.bn)
        n_max = n_dim - Int32(1)
        k_col = warp * Int32(64) + tid4 * Int32(16)
        k_step = Int32(self.num_warps * 64)
        k_step2 = Int32(self.num_warps * 128)
        w_stride = Uint64(self.num_warps * 64)
        w_stride2 = Uint64(self.num_warps * 128)
        x_stride = Uint64(self.num_warps * 128)
        x_stride2 = Uint64(self.num_warps * 256)
        k_u64 = Uint64(k_dim)
        k_col_u64 = Uint64(k_col)

        wp_lo = []
        wp_hi = []
        for nt in cutlass.range_constexpr(self.n_tiles):
            r_lo = row0_cta + Int32(nt * 16) + gid
            r_hi = r_lo + Int32(8)
            r_lo_c = r_lo if r_lo < n_dim else n_max
            r_hi_c = r_hi if r_hi < n_dim else n_max
            wp_lo.append(w_ptr + Uint64(r_lo_c) * k_u64 + k_col_u64)
            wp_hi.append(w_ptr + Uint64(r_hi_c) * k_u64 + k_col_u64)

        xp = []
        for mt in cutlass.range_constexpr(self.m_tiles):
            m_row = Int32(mt * 8) + gid
            m_row_c = m_row if m_row < m_dim else Int32(0)
            xp.append(x_ptr + (Uint64(m_row_c) * k_u64 + k_col_u64) * Uint64(2))

        total_tiles = self.n_tiles * self.m_tiles
        c0 = [Float32(0.0) for _ in range(total_tiles)]
        c1 = [Float32(0.0) for _ in range(total_tiles)]
        c2 = [Float32(0.0) for _ in range(total_tiles)]
        c3 = [Float32(0.0) for _ in range(total_tiles)]

        if k_col < k_dim:
            wlo0 = []
            whi0 = []
            for nt in cutlass.range_constexpr(self.n_tiles):
                wlo0.append(_ld_v4_u32_stream(wp_lo[nt]))
                whi0.append(_ld_v4_u32_stream(wp_hi[nt]))
            xa = []
            xb = []
            for mt in cutlass.range_constexpr(self.m_tiles):
                xa.append(_ld_v4_u32_keep(xp[mt]))
                xb.append(_ld_v4_u32_keep(xp[mt] + Uint64(16)))

            for nt in cutlass.range_constexpr(self.n_tiles):
                wp_lo[nt] = wp_lo[nt] + w_stride
                wp_hi[nt] = wp_hi[nt] + w_stride
            for mt in cutlass.range_constexpr(self.m_tiles):
                xp[mt] = xp[mt] + x_stride
            k_col = k_col + k_step

            if cutlass.const_expr(self.use_pingpong):
                k_limit2 = k_dim - k_step
                while k_col < k_limit2:
                    wlo1 = []
                    whi1 = []
                    for nt in cutlass.range_constexpr(self.n_tiles):
                        wlo1.append(_ld_v4_u32_stream(wp_lo[nt]))
                        whi1.append(_ld_v4_u32_stream(wp_hi[nt]))

                    for j in cutlass.range_constexpr(2):
                        for nt in cutlass.range_constexpr(self.n_tiles):
                            a0, a2 = _e4m3x4_to_bf16x2_pair_fast(wlo0[nt][j])
                            a1, a3 = _e4m3x4_to_bf16x2_pair_fast(whi0[nt][j])
                            for mt in cutlass.range_constexpr(self.m_tiles):
                                idx = nt * self.m_tiles + mt
                                c0[idx], c1[idx], c2[idx], c3[idx] = _mma_m16n8k16_bf16(
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    xa[mt][j * 2],
                                    xa[mt][j * 2 + 1],
                                    c0[idx],
                                    c1[idx],
                                    c2[idx],
                                    c3[idx],
                                )
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        xa[mt] = _ld_v4_u32_keep(xp[mt])

                    for j in cutlass.range_constexpr(2):
                        for nt in cutlass.range_constexpr(self.n_tiles):
                            a0, a2 = _e4m3x4_to_bf16x2_pair_fast(wlo0[nt][j + 2])
                            a1, a3 = _e4m3x4_to_bf16x2_pair_fast(whi0[nt][j + 2])
                            for mt in cutlass.range_constexpr(self.m_tiles):
                                idx = nt * self.m_tiles + mt
                                c0[idx], c1[idx], c2[idx], c3[idx] = _mma_m16n8k16_bf16(
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    xb[mt][j * 2],
                                    xb[mt][j * 2 + 1],
                                    c0[idx],
                                    c1[idx],
                                    c2[idx],
                                    c3[idx],
                                )
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        xb[mt] = _ld_v4_u32_keep(xp[mt] + Uint64(16))

                    for nt in cutlass.range_constexpr(self.n_tiles):
                        wlo0[nt] = _ld_v4_u32_stream(wp_lo[nt] + w_stride)
                        whi0[nt] = _ld_v4_u32_stream(wp_hi[nt] + w_stride)

                    for j in cutlass.range_constexpr(2):
                        for nt in cutlass.range_constexpr(self.n_tiles):
                            a0, a2 = _e4m3x4_to_bf16x2_pair_fast(wlo1[nt][j])
                            a1, a3 = _e4m3x4_to_bf16x2_pair_fast(whi1[nt][j])
                            for mt in cutlass.range_constexpr(self.m_tiles):
                                idx = nt * self.m_tiles + mt
                                c0[idx], c1[idx], c2[idx], c3[idx] = _mma_m16n8k16_bf16(
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    xa[mt][j * 2],
                                    xa[mt][j * 2 + 1],
                                    c0[idx],
                                    c1[idx],
                                    c2[idx],
                                    c3[idx],
                                )
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        xa[mt] = _ld_v4_u32_keep(xp[mt] + x_stride)

                    for j in cutlass.range_constexpr(2):
                        for nt in cutlass.range_constexpr(self.n_tiles):
                            a0, a2 = _e4m3x4_to_bf16x2_pair_fast(wlo1[nt][j + 2])
                            a1, a3 = _e4m3x4_to_bf16x2_pair_fast(whi1[nt][j + 2])
                            for mt in cutlass.range_constexpr(self.m_tiles):
                                idx = nt * self.m_tiles + mt
                                c0[idx], c1[idx], c2[idx], c3[idx] = _mma_m16n8k16_bf16(
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    xb[mt][j * 2],
                                    xb[mt][j * 2 + 1],
                                    c0[idx],
                                    c1[idx],
                                    c2[idx],
                                    c3[idx],
                                )
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        xb[mt] = _ld_v4_u32_keep(xp[mt] + x_stride + Uint64(16))

                    for nt in cutlass.range_constexpr(self.n_tiles):
                        wp_lo[nt] = wp_lo[nt] + w_stride2
                        wp_hi[nt] = wp_hi[nt] + w_stride2
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        xp[mt] = xp[mt] + x_stride2
                    k_col = k_col + k_step2

                if k_col < k_dim:
                    wlo1 = []
                    whi1 = []
                    for nt in cutlass.range_constexpr(self.n_tiles):
                        wlo1.append(_ld_v4_u32_stream(wp_lo[nt]))
                        whi1.append(_ld_v4_u32_stream(wp_hi[nt]))
                    for j in cutlass.range_constexpr(2):
                        for nt in cutlass.range_constexpr(self.n_tiles):
                            a0, a2 = _e4m3x4_to_bf16x2_pair_fast(wlo0[nt][j])
                            a1, a3 = _e4m3x4_to_bf16x2_pair_fast(whi0[nt][j])
                            for mt in cutlass.range_constexpr(self.m_tiles):
                                idx = nt * self.m_tiles + mt
                                c0[idx], c1[idx], c2[idx], c3[idx] = _mma_m16n8k16_bf16(
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    xa[mt][j * 2],
                                    xa[mt][j * 2 + 1],
                                    c0[idx],
                                    c1[idx],
                                    c2[idx],
                                    c3[idx],
                                )
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        xa[mt] = _ld_v4_u32_keep(xp[mt])
                    for j in cutlass.range_constexpr(2):
                        for nt in cutlass.range_constexpr(self.n_tiles):
                            a0, a2 = _e4m3x4_to_bf16x2_pair_fast(wlo0[nt][j + 2])
                            a1, a3 = _e4m3x4_to_bf16x2_pair_fast(whi0[nt][j + 2])
                            for mt in cutlass.range_constexpr(self.m_tiles):
                                idx = nt * self.m_tiles + mt
                                c0[idx], c1[idx], c2[idx], c3[idx] = _mma_m16n8k16_bf16(
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    xb[mt][j * 2],
                                    xb[mt][j * 2 + 1],
                                    c0[idx],
                                    c1[idx],
                                    c2[idx],
                                    c3[idx],
                                )
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        xb[mt] = _ld_v4_u32_keep(xp[mt] + Uint64(16))
                    for nt in cutlass.range_constexpr(self.n_tiles):
                        wlo0[nt] = wlo1[nt]
                        whi0[nt] = whi1[nt]
            else:
                while k_col < k_dim:
                    wlo1 = []
                    whi1 = []
                    for nt in cutlass.range_constexpr(self.n_tiles):
                        wlo1.append(_ld_v4_u32_stream(wp_lo[nt]))
                        whi1.append(_ld_v4_u32_stream(wp_hi[nt]))
                    for j in cutlass.range_constexpr(2):
                        for nt in cutlass.range_constexpr(self.n_tiles):
                            a0, a2 = _e4m3x4_to_bf16x2_pair_fast(wlo0[nt][j])
                            a1, a3 = _e4m3x4_to_bf16x2_pair_fast(whi0[nt][j])
                            for mt in cutlass.range_constexpr(self.m_tiles):
                                idx = nt * self.m_tiles + mt
                                c0[idx], c1[idx], c2[idx], c3[idx] = _mma_m16n8k16_bf16(
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    xa[mt][j * 2],
                                    xa[mt][j * 2 + 1],
                                    c0[idx],
                                    c1[idx],
                                    c2[idx],
                                    c3[idx],
                                )
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        xa[mt] = _ld_v4_u32_keep(xp[mt])
                    for j in cutlass.range_constexpr(2):
                        for nt in cutlass.range_constexpr(self.n_tiles):
                            a0, a2 = _e4m3x4_to_bf16x2_pair_fast(wlo0[nt][j + 2])
                            a1, a3 = _e4m3x4_to_bf16x2_pair_fast(whi0[nt][j + 2])
                            for mt in cutlass.range_constexpr(self.m_tiles):
                                idx = nt * self.m_tiles + mt
                                c0[idx], c1[idx], c2[idx], c3[idx] = _mma_m16n8k16_bf16(
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    xb[mt][j * 2],
                                    xb[mt][j * 2 + 1],
                                    c0[idx],
                                    c1[idx],
                                    c2[idx],
                                    c3[idx],
                                )
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        xb[mt] = _ld_v4_u32_keep(xp[mt] + Uint64(16))
                    for nt in cutlass.range_constexpr(self.n_tiles):
                        wlo0[nt] = wlo1[nt]
                        whi0[nt] = whi1[nt]
                        wp_lo[nt] = wp_lo[nt] + w_stride
                        wp_hi[nt] = wp_hi[nt] + w_stride
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        xp[mt] = xp[mt] + x_stride
                    k_col = k_col + k_step

            for j in cutlass.range_constexpr(2):
                for nt in cutlass.range_constexpr(self.n_tiles):
                    a0, a2 = _e4m3x4_to_bf16x2_pair_fast(wlo0[nt][j])
                    a1, a3 = _e4m3x4_to_bf16x2_pair_fast(whi0[nt][j])
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        idx = nt * self.m_tiles + mt
                        c0[idx], c1[idx], c2[idx], c3[idx] = _mma_m16n8k16_bf16(
                            a0,
                            a1,
                            a2,
                            a3,
                            xa[mt][j * 2],
                            xa[mt][j * 2 + 1],
                            c0[idx],
                            c1[idx],
                            c2[idx],
                            c3[idx],
                        )
            for j in cutlass.range_constexpr(2):
                for nt in cutlass.range_constexpr(self.n_tiles):
                    a0, a2 = _e4m3x4_to_bf16x2_pair_fast(wlo0[nt][j + 2])
                    a1, a3 = _e4m3x4_to_bf16x2_pair_fast(whi0[nt][j + 2])
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        idx = nt * self.m_tiles + mt
                        c0[idx], c1[idx], c2[idx], c3[idx] = _mma_m16n8k16_bf16(
                            a0,
                            a1,
                            a2,
                            a3,
                            xb[mt][j * 2],
                            xb[mt][j * 2 + 1],
                            c0[idx],
                            c1[idx],
                            c2[idx],
                            c3[idx],
                        )

        stride_m = Int32(self.smem_stride_m)
        stride_w = Int32(self.bm * self.smem_stride_m)
        w_off = warp * stride_w
        for nt in cutlass.range_constexpr(self.n_tiles):
            rl0 = Int32(nt * 16) + gid
            rl1 = rl0 + Int32(8)
            for mt in cutlass.range_constexpr(self.m_tiles):
                idx = nt * self.m_tiles + mt
                m0 = Int32(mt * 8) + tid4 * Int32(2)
                m1 = m0 + Int32(1)
                part[w_off + m0 * stride_m + rl0] = c0[idx]
                part[w_off + m1 * stride_m + rl0] = c1[idx]
                part[w_off + m0 * stride_m + rl1] = c2[idx]
                part[w_off + m1 * stride_m + rl1] = c3[idx]

        cute.arch.sync_threads()

        total_out = self.bn * self.bm
        n_threads = Int32(self.num_warps * 32)
        elem = tid
        while elem < Int32(total_out):
            ml = elem // Int32(self.bn)
            rl = elem % Int32(self.bn)
            row = row0_cta + rl
            if row < n_dim and ml < m_dim:
                base_off = ml * stride_m + rl
                s_val = Float32(0.0)
                for w_i in cutlass.range_constexpr(self.num_warps):
                    s_val = s_val + part[Int32(w_i) * stride_w + base_off]
                sw = _ld_f32(s_ptr + Uint64(row) * Uint64(4))
                out_v = s_val * sw
                _st_bf16(
                    out_ptr + (Uint64(ml) * Uint64(n_dim) + Uint64(row)) * Uint64(2),
                    out_v,
                )
            elem = elem + n_threads

    @cute.jit
    def __call__(
        self,
        x_ptr: Uint64,
        w_ptr: Uint64,
        s_ptr: Uint64,
        out_ptr: Uint64,
        m_dim: Int32,
        n_dim: Int32,
        k_dim: Int32,
        grid_n: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(x_ptr, w_ptr, s_ptr, out_ptr, m_dim, n_dim, k_dim).launch(
            grid=(grid_n, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
        )


_Fp8RowwiseTcKSplitKernel.kernel.set_name_prefix(
    _Fp8RowwiseTcKSplitKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def compile_tc(bn: int, m_tiles: int, num_warps: int) -> object:
    """Compile the GEMM for ``bn`` weight rows and ``8 * m_tiles`` activation rows per CTA.

    Runs on the current CUDA device and stream; the arguments only fix the signature.
    """
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        _Fp8RowwiseTcKSplitKernel(bn=bn, m_tiles=m_tiles, num_warps=num_warps),
        Uint64(0),
        Uint64(0),
        Uint64(0),
        Uint64(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(1),
        stream,
    )


def launch_tc(
    kernel: object,
    x: torch.Tensor,
    weight: torch.Tensor,
    row_scales: torch.Tensor,
    out: torch.Tensor,
    bn: int,
) -> None:
    """Write ``out[M, N] = (x @ weight[:N].T) * row_scales[:N]`` on the current stream.

    ``x`` is a contiguous, 16-byte aligned [M, K] BF16 tensor with M at most the kernel's
    ``8 * m_tiles`` rows, ``weight`` a contiguous [rows padded to a multiple of 16, K] E4M3
    tensor, ``row_scales`` its contiguous FP32 row scales and ``out`` a contiguous [M, N] BF16
    tensor. Rows past N read row N - 1 and store nothing.
    """
    (m, k), n = x.shape, out.shape[1]
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    kernel(
        Uint64(x.data_ptr()),
        Uint64(weight.data_ptr()),
        Uint64(row_scales.data_ptr()),
        Uint64(out.data_ptr()),
        Int32(m),
        Int32(n),
        Int32(k),
        Int32((n + bn - 1) // bn),
        stream,
    )
