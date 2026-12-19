# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hardware tcgen05.mma.kind::mxf4nvf4 paged NVFP4 index-key scoring kernel (CuTe DSL).

Computes ``logits[row0 + r, pos] = sum_d Q_nvfp4(q[row0 + r, d]) * K_nvfp4(req, pos, d)`` using
Blackwell SM100/SM103 native block-scaled FP4 Tensor Cores (``tcgen05.mma.kind::mxf4nvf4``,
M=128, N=tile_n, K=64) in a 3-stage SMEM + 2-stage TMEM warp-specialized pipeline:
  - Warps 0..3 (128 threads): quantize BF16 query rows online into ``sB``/``sSFB``, then stream
    128-token paged NVFP4 key tiles (for any ``tpb in {32, 64, 128}`` and ``dim in {64, 128, 256}``)
    into 3-stage swizzled ``sA``/``sSFA``.
  - Warps 4..7 (128 threads): drain TMEM FP32 scores directly to FP16 or FP32 ``logits``.
  - Warp 8 (32 threads): allocate 2-stage TMEM accumulators + scale columns, copy ``sSFB`` once,
    then issue ``s2t_copy(sSFA)`` + ``dim // 64`` ``tcgen05.mma.kind::mxf4nvf4`` phases per tile.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.kernels.blackwell.ptx_helpers import s2t_copy


@dsl_user_op
def _quantize_block(
    w0, w1, w2, w3, w4, w5, w6, w7, sf_scale, rcp_sf_scale, rcp_six, *, loc=None, ip=None
):
    """NVFP4 codes of 16 BF16 values (eight bf16x2 words, element 0 in the low half), and scale.

    Matches ``cvt_warp_fp16_to_fp4`` (``fp4_quantize`` with E4M3 scales): takes the block's
    absolute maximum in BF16, computes ``sf = e4m3(sf_scale * (vmax * rcp(6)))``, computes the
    output scale ``rcp(f32(sf) * rcp(sf_scale))`` (0 when vmax is 0), and converts each scaled
    element in pairs to E2M1 with element 0 in the low nibble.
    """
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 3),
        [Int32(v).ir_value(loc=loc, ip=ip) for v in (w0, w1, w2, w3, w4, w5, w6, w7)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in (sf_scale, rcp_sf_scale, rcp_six)],
        "{\n\t"
        ".reg .b32 a0, a1, a2, a3, a4, a5, a6, a7, mx, vb, sfh;\n\t"
        ".reg .b16 ml, mh, zz, sfp, sl, sh;\n\t"
        ".reg .f32 vmax, t, sfv, sfb, os, l0, h0;\n\t"
        ".reg .pred pz;\n\t"
        ".reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;\n\t"
        "abs.bf16x2 a0, $3;\n\t"
        "abs.bf16x2 a1, $4;\n\t"
        "abs.bf16x2 a2, $5;\n\t"
        "abs.bf16x2 a3, $6;\n\t"
        "abs.bf16x2 a4, $7;\n\t"
        "abs.bf16x2 a5, $8;\n\t"
        "abs.bf16x2 a6, $9;\n\t"
        "abs.bf16x2 a7, $10;\n\t"
        "max.bf16x2 mx, a0, a1;\n\t"
        "max.bf16x2 mx, mx, a2;\n\t"
        "max.bf16x2 mx, mx, a3;\n\t"
        "max.bf16x2 mx, mx, a4;\n\t"
        "max.bf16x2 mx, mx, a5;\n\t"
        "max.bf16x2 mx, mx, a6;\n\t"
        "max.bf16x2 mx, mx, a7;\n\t"
        "mov.b32 {ml, mh}, mx;\n\t"
        "max.bf16 ml, ml, mh;\n\t"
        "mov.b16 zz, 0;\n\t"
        "mov.b32 vb, {zz, ml};\n\t"
        "mov.b32 vmax, vb;\n\t"
        "mul.rn.f32 t, vmax, $13;\n\t"
        "mul.rn.f32 sfv, $11, t;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 sfp, 0f00000000, sfv;\n\t"
        "cvt.rn.f16x2.e4m3x2 sfh, sfp;\n\t"
        "mov.b32 {sl, sh}, sfh;\n\t"
        "cvt.f32.f16 sfb, sl;\n\t"
        "mul.rn.f32 t, sfb, $12;\n\t"
        "rcp.approx.ftz.f32 os, t;\n\t"
        "setp.eq.f32 pz, vmax, 0f00000000;\n\t"
        "selp.f32 os, 0f00000000, os, pz;\n\t"
        + "".join(
            f"shl.b32 vb, ${3 + i}, 16;\n\t"
            "mov.b32 l0, vb;\n\t"
            f"and.b32 vb, ${3 + i}, 0xFFFF0000;\n\t"
            "mov.b32 h0, vb;\n\t"
            "mul.rn.f32 l0, l0, os;\n\t"
            "mul.rn.f32 h0, h0, os;\n\t"
            f"cvt.rn.satfinite.e2m1x2.f32 q{i}, h0, l0;\n\t"
            for i in range(8)
        )
        + "mov.b32 $0, {q0, q1, q2, q3};\n\t"
        "mov.b32 $1, {q4, q5, q6, q7};\n\t"
        "cvt.u32.u16 $2, sfp;\n\t"
        "and.b32 $2, $2, 0xFF;\n\t"
        "}\n",
        "=r,=r,=r,r,r,r,r,r,r,r,r,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(3))


def _rcp_approx_ftz(a):
    return cute.arch.inline_ptx(
        "rcp.approx.ftz.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[a]
    )


def _st_shared_v2(addr, a, b):
    cute.arch.inline_ptx(
        "st.shared.v2.b32 [{$r0}], {{$r1}, {$r2}};",
        read_only_args=[Int32(addr), Int32(a), Int32(b)],
    )


def _st_shared_v4_zero(addr):
    cute.arch.inline_ptx(
        "st.shared.v4.b32 [{$r0}], {{$r1}, {$r1}, {$r1}, {$r1}};",
        read_only_args=[Int32(addr), Int32(0)],
    )


def _st_shared_u8(addr, v):
    cute.arch.inline_ptx(
        "{ .reg .b16 t; cvt.u16.u32 t, {$r1}; st.shared.u8 [{$r0}], t; }",
        read_only_args=[Int32(addr), Int32(v)],
    )


def _fence_proxy_async_smem():
    cute.arch.inline_ptx("fence.proxy.async.shared::cta;")


def _bar_sync(bar_id, n):
    """Named barrier ``bar_id`` over ``n`` threads (a compile-time count)."""
    cute.arch.inline_ptx(f"bar.sync {{$r0}}, {n};", read_only_args=[Int32(bar_id)])


TILE_M = 128
TILE_K = 256
SF_VEC = 16
BLOCKS_STAGE = TILE_K // SF_VEC
ROW_BYTES = TILE_K // 2
A_STAGE_BYTES = TILE_M * ROW_BYTES
SFB_ROWS = 128
SF_STAGE_BYTES = SFB_ROWS * BLOCKS_STAGE
STAGES = 3
LOADER_THREADS = 128
EPI_WARP0 = 4
MMA_WARP = 8
EPI_THREADS = 128
THREADS = 288
TMEM_COLS = 64
ACC0_COL = 0
ACC1_COL = 16
SFA_COL = 32
SFB_COL = 48


@dsl_user_op
def _ld_global_nc_v4(addr, *, loc=None, ip=None):
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_global_nc_v2(addr, *, loc=None, ip=None):
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _ld_global_nc_u32(addr, *, loc=None, ip=None):
    out = llvm.inline_asm(
        T.i32(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.u32 $0, [$1];",
        "=r,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(out)


def _st_shared_v4(addr, v0, v1, v2, v3):
    cute.arch.inline_ptx(
        "st.shared.v4.u32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[Int32(addr), Int32(v0), Int32(v1), Int32(v2), Int32(v3)],
    )


def _st_shared_u32(addr, v):
    cute.arch.inline_ptx(
        "st.shared.u32 [{$r0}], {$r1};",
        read_only_args=[Int32(addr), Int32(v)],
    )


def _st_global_cs_f32(addr, v):
    cute.arch.inline_ptx(
        "st.global.cs.f32 [{$r0}], {$r1};",
        read_only_args=[Int64(addr), Float32(v)],
    )


def _st_global_cs_f16(addr, v):
    cute.arch.inline_ptx(
        "{ .reg .b16 h; cvt.rn.f16.f32 h, {$r1}; st.global.cs.u16 [{$r0}], h; }",
        read_only_args=[Int64(addr), Float32(v)],
    )


class Nvfp4IndexTcgen05Kernel:
    """Warp-specialized SM100/SM103 tcgen05.mma.kind::mxf4nvf4 paged index scoring kernel."""

    def __init__(self, dim: int, tpb: int, tile_n: int, out_fp16: bool = False):
        assert dim in (64, 128, 256) and tpb in (32, 64, 128) and tile_n in (8, 16, 32, 64)
        self.dim = dim
        self.tpb = tpb
        self.tile_n = tile_n
        self.out_fp16 = out_fp16
        self.tile_k = 128 if dim <= 128 else TILE_K
        self.row_bytes = self.tile_k // 2
        self.blocks_stage = self.tile_k // SF_VEC
        self.a_stage_bytes = TILE_M * self.row_bytes
        self.sf_stage_bytes = SFB_ROWS * self.blocks_stage
        acc_cols = max(16, tile_n)
        self.acc0_col = 0
        self.acc1_col = acc_cols
        self.sfa_col = 2 * acc_cols
        self.sfb_col = 2 * acc_cols + 16
        self.tmem_cols = 64 if tile_n <= 16 else (128 if tile_n == 32 else 256)
        self.k_phases = dim // 64
        self.blocks_d = dim // SF_VEC
        self.chunks_16b = (dim // 2) // 16
        self.ab_dtype = cutlass.Float4E2M1FN
        self.sf_dtype = cutlass.Float8E4M3FN
        self.major = tcgen05.OperandMajorMode.K
        self.cta_group = tcgen05.CtaGroup.ONE
        self.b_stage_bytes = tile_n * self.row_bytes

    def _setup(self):
        tiler = (TILE_M, self.tile_n, self.tile_k)
        self.tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            self.major,
            self.major,
            self.sf_dtype,
            SF_VEC,
            self.cta_group,
            (TILE_M, self.tile_n),
        )
        self.tiled_mma_epi = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            self.major,
            self.major,
            self.sf_dtype,
            SF_VEC,
            self.cta_group,
            (TILE_M, self.tile_n),
        )
        self.tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.ab_dtype,
            self.ab_dtype,
            self.major,
            self.major,
            self.sf_dtype,
            SF_VEC,
            self.cta_group,
            (TILE_M, SFB_ROWS),
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, tiler, self.ab_dtype, STAGES
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, tiler, self.ab_dtype, 1
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, tiler, SF_VEC, STAGES
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma_sfb, (TILE_M, SFB_ROWS, self.tile_k), SF_VEC, 1
        )

    @cute.jit
    def __call__(
        self,
        q_addr: Int64,
        q_stride: Int64,
        cache_addr: Int64,
        cache_slot_stride: Int64,
        offsets: cute.Tensor,
        row_req: cute.Tensor,
        row_len: cute.Tensor,
        tile_row0: cute.Tensor,
        tile_rows: cute.Tensor,
        logits_addr: Int64,
        logits_stride: Int64,
        slot_scale: Int32,
        num_tiles: Int32,
        num_splits: Int32,
        stream: cuda.CUstream,
    ):
        self._setup()
        self.kernel(
            self.tiled_mma,
            self.tiled_mma_epi,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            q_addr,
            q_stride,
            cache_addr,
            cache_slot_stride,
            offsets,
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            logits_addr,
            logits_stride,
            slot_scale,
            num_splits,
        ).launch(
            grid=(num_tiles, num_splits, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_epi: cute.TiledMma,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        q_addr: Int64,
        q_stride: Int64,
        cache_addr: Int64,
        cache_slot_stride: Int64,
        offsets: cute.Tensor,
        row_req: cute.Tensor,
        row_len: cute.Tensor,
        tile_row0: cute.Tensor,
        tile_rows: cute.Tensor,
        logits_addr: Int64,
        logits_stride: Int64,
        slot_scale: Int32,
        num_splits: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        tile, split, _ = cute.arch.block_idx()

        row0 = Int32(tile_row0[tile])
        nrows = Int32(tile_rows[tile])
        b = Int64(row_req[row0])
        extent = Int32(row_len[row0 + nrows - 1])
        num_kt = (extent + TILE_M - 1) // TILE_M
        num_steps = Int32(0)
        if split < num_kt:
            num_steps = (num_kt - 1 - split) // num_splits + 1

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, STAGES]
            a_empty: cute.struct.MemRange[cutlass.Int64, STAGES]
            acc_full: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
            b_full: cutlass.Int64
            tmem_bar: cutlass.Int64
            tmem_base: cutlass.Int32

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        a_full = storage.a_full.data_ptr()
        a_empty = storage.a_empty.data_ptr()
        acc_full = storage.acc_full.data_ptr()
        acc_empty = storage.acc_empty.data_ptr()
        b_full = storage.b_full.ptr
        tmem_bar = storage.tmem_bar.ptr
        tmem_base_smem_ptr = storage.tmem_base.ptr

        if warp_idx == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(STAGES):
                    cute.arch.mbarrier_init(a_full + s, LOADER_THREADS)
                    cute.arch.mbarrier_init(a_empty + s, 1)
                for ab in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(acc_full + ab, 1)
                    cute.arch.mbarrier_init(acc_empty + ab, EPI_THREADS)
                cute.arch.mbarrier_init(b_full, LOADER_THREADS)
                cute.arch.mbarrier_init(tmem_bar, 32 + EPI_THREADS)
        cute.arch.mbarrier_init_fence()

        sA = smem.allocate_tensor(
            element_type=self.ab_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.ab_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_staged.inner,
        )
        sSFA = smem.allocate_tensor(
            element_type=self.sf_dtype, layout=sfa_smem_layout_staged, byte_alignment=128
        )
        sSFB = smem.allocate_tensor(
            element_type=self.sf_dtype, layout=sfb_smem_layout_staged, byte_alignment=128
        )
        cute.arch.barrier()

        if num_steps > 0:
            if warp_idx < EPI_WARP0:
                self._loader(
                    tidx,
                    b,
                    row0,
                    nrows,
                    extent,
                    split,
                    num_splits,
                    num_steps,
                    q_addr,
                    q_stride,
                    cache_addr,
                    cache_slot_stride,
                    offsets,
                    slot_scale,
                    sA.iterator.toint(),
                    sSFA.iterator.toint(),
                    sB.iterator.toint(),
                    sSFB.iterator.toint(),
                    b_full,
                    a_full,
                    a_empty,
                )
            elif warp_idx < MMA_WARP:
                self._epilogue(
                    tidx - EPI_WARP0 * 32,
                    row0,
                    nrows,
                    split,
                    num_splits,
                    num_steps,
                    row_len,
                    logits_addr,
                    logits_stride,
                    acc_full,
                    acc_empty,
                    tmem_bar,
                    tmem_base_smem_ptr,
                    tiled_mma_epi,
                )
            else:
                self._mma(
                    num_steps,
                    b_full,
                    a_full,
                    a_empty,
                    acc_full,
                    acc_empty,
                    tmem_bar,
                    tmem_base_smem_ptr,
                    tiled_mma,
                    sA,
                    sB,
                    sSFA,
                    sSFB,
                    sfa_smem_layout_staged,
                    sfb_smem_layout_staged,
                )

        cute.arch.barrier()
        if num_steps > 0 and warp_idx == MMA_WARP:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)

    @cute.jit
    def _loader(
        self,
        lt: Int32,
        b: Int64,
        row0: Int32,
        nrows: Int32,
        extent: Int32,
        split: Int32,
        num_splits: Int32,
        num_steps: Int32,
        q_addr: Int64,
        q_stride: Int64,
        cache_addr: Int64,
        cache_slot_stride: Int64,
        offsets: cute.Tensor,
        slot_scale: Int32,
        sa_base: Int32,
        sfa_base: Int32,
        sb_base: Int32,
        sfb_base: Int32,
        b_full,
        a_full,
        a_empty,
    ):
        for off in cutlass.range(lt * 16, self.b_stage_bytes, LOADER_THREADS * 16, unroll=1):
            _st_shared_v4_zero(sb_base + off)
        for off in cutlass.range(lt * 16, self.sf_stage_bytes, LOADER_THREADS * 16, unroll=1):
            _st_shared_v4_zero(sfb_base + off)
        _bar_sync(1, LOADER_THREADS)

        rcp_six = _rcp_approx_ftz(Float32(6.0))
        one_f32 = Float32(1.0)
        eff_rows = cutlass.select_(nrows < self.tile_n, nrows, Int32(self.tile_n))
        total_qb = eff_rows * self.blocks_d
        for qb in cutlass.range(lt, total_qb, LOADER_THREADS, unroll=1):
            m = qb // self.blocks_d
            jb = qb - m * self.blocks_d
            src = q_addr + (Int64(row0 + m) * q_stride + Int64(jb * SF_VEC)) * 2
            v0, v1, v2, v3 = _ld_global_nc_v4(src)
            v4, v5, v6, v7 = _ld_global_nc_v4(src + 16)
            lo, hi, sf = _quantize_block(v0, v1, v2, v3, v4, v5, v6, v7, one_f32, one_f32, rcp_six)
            if cutlass.const_expr(self.tile_k == 128):
                chunk = (jb // 2) ^ ((m // 2) % 4)
                dst = sb_base + m * 64 + chunk * 16 + (jb % 2) * 8
            else:
                chunk = (jb // 2) ^ (m % 8)
                dst = sb_base + (m // 8) * 1024 + (m % 8) * ROW_BYTES + chunk * 16 + (jb % 2) * 8
            _st_shared_v2(dst, lo, hi)
            sf_dst = sfb_base + (jb // 4) * 512 + (m % 32) * 16 + (m // 32) * 4 + (jb % 4)
            _st_shared_u8(sf_dst, sf)
        _fence_proxy_async_smem()
        cute.arch.mbarrier_arrive(b_full)

        # Page SoA layout: [0, TPB*HALF) packed E2M1 (16-B aligned),
        # [TPB*HALF, TPB*(HALF+GROUPS)) E4M3 scales (4-B aligned for D=64, 8-B+ for D>=128).
        HALF = self.dim // 2
        GROUPS = self.dim // SF_VEC
        TPB = self.tpb
        m = lt
        m_div8 = m // 8
        m_mod8 = m % 8
        m_sf_row = (m % 32) * 16 + (m // 32) * 4
        m_a_row = (
            (m * 64)
            if cutlass.const_expr(self.tile_k == 128)
            else (m_div8 * 1024 + m_mod8 * ROW_BYTES)
        )
        m_sw = ((m // 2) % 4) if cutlass.const_expr(self.tile_k == 128) else m_mod8

        if cutlass.const_expr(self.chunks_16b == 4 and TPB == 32):
            w_id = lt // 32
            lane = lt % 32
            sub_tok = lane // 4
            chunk = lane % 4
            lane_byte = Int64(lane * 16)
            sf_byte = Int64(TPB * HALF + lane * GROUPS)
            a_off_base = sub_tok * 64 + (chunk ^ ((sub_tok // 2) % 4)) * 16
            w_a_base = w_id * 2048 + a_off_base

            for step in cutlass.range(num_steps, unroll=1):
                s = step % STAGES
                if step >= STAGES:
                    cute.arch.mbarrier_wait(a_empty + s, ((step // STAGES) - 1) % 2)
                kt = split + step * num_splits
                w_pos0 = kt * TILE_M + w_id * 32
                a_s = sa_base + s * self.a_stage_bytes + w_a_base
                sf_s = sfa_base + s * self.sf_stage_bytes + m_sf_row

                if w_pos0 + 32 <= extent:
                    pg = kt * 4 + w_id
                    slot = Int64(Int32(offsets[b, pg]) // slot_scale)
                    page_ptr = cache_addr + slot * cache_slot_stride
                    a0, a1, a2, a3 = _ld_global_nc_v4(page_ptr + lane_byte)
                    b0, b1, b2, b3 = _ld_global_nc_v4(page_ptr + Int64(512) + lane_byte)
                    c0, c1, c2, c3 = _ld_global_nc_v4(page_ptr + Int64(1024) + lane_byte)
                    d0, d1, d2, d3 = _ld_global_nc_v4(page_ptr + Int64(1536) + lane_byte)
                    s0, s1 = _ld_global_nc_v2(page_ptr + sf_byte)
                    _st_shared_v4(a_s, a0, a1, a2, a3)
                    _st_shared_v4(a_s + 512, b0, b1, b2, b3)
                    _st_shared_v4(a_s + 1024, c0, c1, c2, c3)
                    _st_shared_v4(a_s + 1536, d0, d1, d2, d3)
                    _st_shared_u32(sf_s, s0)
                    _st_shared_u32(sf_s + 512, s1)
                elif w_pos0 < extent:
                    pg = kt * 4 + w_id
                    slot = Int64(Int32(offsets[b, pg]) // slot_scale)
                    page_ptr = cache_addr + slot * cache_slot_stride
                    for p in cutlass.range_constexpr(4):
                        if w_pos0 + p * 8 + sub_tok < extent:
                            v0, v1, v2, v3 = _ld_global_nc_v4(page_ptr + Int64(p * 512) + lane_byte)
                            _st_shared_v4(a_s + p * 512, v0, v1, v2, v3)
                        else:
                            _st_shared_v4_zero(a_s + p * 512)
                    if w_pos0 + lane < extent:
                        s0, s1 = _ld_global_nc_v2(page_ptr + sf_byte)
                        _st_shared_u32(sf_s, s0)
                        _st_shared_u32(sf_s + 512, s1)
                    else:
                        _st_shared_u32(sf_s, Int32(0))
                        _st_shared_u32(sf_s + 512, Int32(0))
                else:
                    for p in cutlass.range_constexpr(4):
                        _st_shared_v4_zero(a_s + p * 512)
                    _st_shared_u32(sf_s, Int32(0))
                    _st_shared_u32(sf_s + 512, Int32(0))

                _fence_proxy_async_smem()
                cute.arch.mbarrier_arrive(a_full + s)
        else:
            for step in cutlass.range(num_steps, unroll=1):
                s = step % STAGES
                if step >= STAGES:
                    cute.arch.mbarrier_wait(a_empty + s, ((step // STAGES) - 1) % 2)
                kt = split + step * num_splits
                n0 = kt * TILE_M
                pos = n0 + m
                a_stage = sa_base + s * self.a_stage_bytes + m_a_row
                sf_stage = sfa_base + s * self.sf_stage_bytes + m_sf_row

                if pos < extent:
                    page = pos // TPB
                    within = pos - page * TPB
                    slot = Int64(Int32(offsets[b, page]) // slot_scale)
                    page_ptr = cache_addr + slot * cache_slot_stride
                    data_ptr = page_ptr + Int64(within) * HALF
                    sf_ptr = page_ptr + Int64(TPB * HALF) + Int64(within) * GROUPS

                    if cutlass.const_expr(self.chunks_16b == 4):
                        a0, a1, a2, a3 = _ld_global_nc_v4(data_ptr)
                        b0, b1, b2, b3 = _ld_global_nc_v4(data_ptr + 16)
                        c0, c1, c2, c3 = _ld_global_nc_v4(data_ptr + 32)
                        d0, d1, d2, d3 = _ld_global_nc_v4(data_ptr + 48)
                        s0, s1 = _ld_global_nc_v2(sf_ptr)
                        _st_shared_v4(a_stage + (0 ^ m_sw) * 16, a0, a1, a2, a3)
                        _st_shared_v4(a_stage + (1 ^ m_sw) * 16, b0, b1, b2, b3)
                        _st_shared_v4(a_stage + (2 ^ m_sw) * 16, c0, c1, c2, c3)
                        _st_shared_v4(a_stage + (3 ^ m_sw) * 16, d0, d1, d2, d3)
                        _st_shared_u32(sf_stage, s0)
                        _st_shared_u32(sf_stage + 512, s1)
                    else:
                        for c in cutlass.range_constexpr(self.chunks_16b):
                            w0, w1, w2, w3 = _ld_global_nc_v4(data_ptr + c * 16)
                            _st_shared_v4(a_stage + (c ^ m_sw) * 16, w0, w1, w2, w3)
                        if cutlass.const_expr(self.blocks_d == 4):
                            s0 = _ld_global_nc_u32(sf_ptr)
                            _st_shared_u32(sf_stage, s0)
                        else:
                            s0, s1 = _ld_global_nc_v2(sf_ptr)
                            s2, s3 = _ld_global_nc_v2(sf_ptr + 8)
                            _st_shared_u32(sf_stage, s0)
                            _st_shared_u32(sf_stage + 512, s1)
                            _st_shared_u32(sf_stage + 1024, s2)
                            _st_shared_u32(sf_stage + 1536, s3)
                else:
                    for c in cutlass.range_constexpr(self.chunks_16b):
                        _st_shared_v4_zero(a_stage + (c ^ m_sw) * 16)
                    for g in cutlass.range_constexpr(self.blocks_d // 4):
                        _st_shared_u32(sf_stage + g * 512, Int32(0))

                _fence_proxy_async_smem()
                cute.arch.mbarrier_arrive(a_full + s)

    @cute.jit
    def _mma(
        self,
        num_steps: Int32,
        b_full,
        a_full,
        a_empty,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        sSFA: cute.Tensor,
        sSFB: cute.Tensor,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
    ):
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, self.tile_n))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)

        cute.arch.alloc_tmem(self.tmem_cols, tmem_base_smem_ptr)
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.relinquish_tmem_alloc_permit()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)

        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            (TILE_M, self.tile_n, self.tile_k),
            SF_VEC,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            (TILE_M, self.tile_n, self.tile_k),
            SF_VEC,
            cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.sfa_col, dtype=self.sf_dtype), tCtSFA_layout
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.sfb_col, dtype=self.sf_dtype), tCtSFB_layout
        )
        copy_sfa, tCsSFA_s2t, tCtSFA_s2t = s2t_copy(sSFA, tCtSFA, self.cta_group, self.sf_dtype)
        copy_sfb, tCsSFB_s2t, tCtSFB_s2t = s2t_copy(sSFB, tCtSFB, self.cta_group, self.sf_dtype)

        tCtAcc0 = cute.make_tensor(tmem_ptr + self.acc0_col, tCtAcc_fake.layout)
        tCtAcc1 = cute.make_tensor(tmem_ptr + self.acc1_col, tCtAcc_fake.layout)

        cute.arch.mbarrier_wait(b_full, 0)
        cute.copy(copy_sfb, tCsSFB_s2t[(None, None, None, None, 0)], tCtSFB_s2t)

        for step in cutlass.range(num_steps, unroll=1):
            s = step % STAGES
            ab = step % 2
            cute.arch.mbarrier_wait(a_full + s, (step // STAGES) % 2)
            if step >= 2:
                cute.arch.mbarrier_wait(acc_empty + ab, ((step // 2) - 1) % 2)
            cute.copy(copy_sfa, tCsSFA_s2t[(None, None, None, None, s)], tCtSFA_s2t)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            if ab == 0:
                for kp in cutlass.range_constexpr(self.k_phases):
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                    tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc0,
                        tCrA[(None, None, kp, s)],
                        tCrB[(None, None, kp, 0)],
                        tCtAcc0,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            else:
                for kp in cutlass.range_constexpr(self.k_phases):
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                    tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc1,
                        tCrA[(None, None, kp, s)],
                        tCrB[(None, None, kp, 0)],
                        tCtAcc1,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(a_empty + s, None, self.cta_group)
                tcgen05.commit(acc_full + ab, None, self.cta_group)

    @cute.jit
    def _epilogue(
        self,
        epi_tid: Int32,
        row0: Int32,
        nrows: Int32,
        split: Int32,
        num_splits: Int32,
        num_steps: Int32,
        row_len: cute.Tensor,
        logits_addr: Int64,
        logits_stride: Int64,
        acc_full,
        acc_empty,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
    ):
        thr_mma = tiled_mma.get_slice(0)
        acc_shape = tiled_mma.partition_shape_C((TILE_M, self.tile_n))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tCcL = thr_mma.partition_C(cute.make_identity_tensor((TILE_M, self.tile_n)))

        r_lens = []
        for j in cutlass.range_constexpr(self.tile_n):
            r_idx = cutlass.select_(j < nrows, row0 + j, row0)
            r_lens.append(Int32(row_len[r_idx]))

        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.mbarrier_wait(tmem_bar, 0)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_base_smem_ptr)

        copy_atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(self.tile_n), tcgen05.Pack.NONE), Float32
        )
        epi_tile = (TILE_M, self.tile_n)
        tAcc0 = cute.flat_divide(
            cute.make_tensor(tmem_ptr + self.acc0_col, tCtAcc_fake.layout)[((None, None), 0, 0)],
            epi_tile,
        )
        tAcc1 = cute.flat_divide(
            cute.make_tensor(tmem_ptr + self.acc1_col, tCtAcc_fake.layout)[((None, None), 0, 0)],
            epi_tile,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc0[(None, None, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tTR_cL = thr_copy_t2r.partition_D(cute.flat_divide(tCcL[((None, None), 0, 0)], epi_tile))
        rAcc = cute.make_rmem_tensor(tTR_cL[(None, None, None, 0, 0)].shape, Float32)
        crd = tTR_cL[(None, None, None, 0, 0)]
        tok_in_tile, _c0 = crd[0]

        for step in cutlass.range(num_steps, unroll=1):
            ab = step % 2
            cute.arch.mbarrier_wait(acc_full + ab, (step // 2) % 2)
            if ab == 0:
                cute.copy(
                    tiled_copy_t2r,
                    thr_copy_t2r.partition_S(tAcc0)[(None, None, None, 0, 0)],
                    rAcc,
                )
            else:
                cute.copy(
                    tiled_copy_t2r,
                    thr_copy_t2r.partition_S(tAcc1)[(None, None, None, 0, 0)],
                    rAcc,
                )
            cute.arch.fence_view_async_tmem_load()
            cute.arch.mbarrier_arrive(acc_empty + ab)

            pos = (split + step * num_splits) * TILE_M + tok_in_tile
            for j in cutlass.range_constexpr(self.tile_n):
                if (j < nrows) & (pos < r_lens[j]):
                    if cutlass.const_expr(self.out_fp16):
                        _st_global_cs_f16(
                            logits_addr + (Int64(row0 + j) * logits_stride + Int64(pos)) * 2,
                            rAcc[j],
                        )
                    else:
                        _st_global_cs_f32(
                            logits_addr + (Int64(row0 + j) * logits_stride + Int64(pos)) * 4,
                            rAcc[j],
                        )


Nvfp4IndexTcgen05Kernel.kernel.set_name_prefix(
    Nvfp4IndexTcgen05Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_tcgen05(dim: int, tpb: int, tile_n: int, out_fp16: bool = False):
    k = Nvfp4IndexTcgen05Kernel(dim, tpb, tile_n, out_fp16=out_fp16)
    return cute.compile(
        k,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        cute.runtime.make_fake_tensor(
            Int32, (cute.sym_int(), cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
        ),
        cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4),
        cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4),
        cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4),
        cute.runtime.make_fake_compact_tensor(Int32, (cute.sym_int(),), assumed_align=4),
        Int64(0),
        Int64(0),
        Int32(1),
        Int32(1),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def index_scores_nvfp4_tcgen05(
    q: torch.Tensor,
    cache: torch.Tensor,
    k_offsets: torch.Tensor,
    slot_scale: int,
    row_req: torch.Tensor,
    row_len: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    logits: torch.Tensor,
    splits: int = 1,
    tile_n: int = 16,
    is_decode: bool | None = None,
) -> torch.Tensor:
    if logits.dtype not in (torch.float16, torch.float32) or logits.stride(1) != 1:
        raise ValueError(
            "index_scores_nvfp4_tcgen05 requires contiguous-last-dim float16 or float32 logits, "
            f"got {logits.dtype} with stride {logits.stride()}"
        )
    if q.dtype != torch.bfloat16 or q.stride(1) != 1 or q.stride(0) % 8 != 0:
        raise ValueError(
            "index_scores_nvfp4_tcgen05 requires BF16 queries with unit last-dim stride and "
            "16-byte aligned row stride"
        )
    num_tiles = tile_row0.numel()
    if num_tiles == 0:
        return logits
    d = q.shape[1]
    tpb = cache.shape[1]
    from ...ops.attention.index_nvfp4 import compute_target_ctas

    target_ctas = compute_target_ctas(d, tile_n, num_tiles, is_decode=is_decode)
    max_splits = max(1, (target_ctas + num_tiles - 1) // num_tiles)
    eff_splits = max(1, min(int(splits), max_splits))
    out_fp16 = logits.dtype == torch.float16
    fn = _compile_tcgen05(d, tpb, tile_n, out_fp16=out_fp16)
    fn(
        int(q.data_ptr()),
        int(q.stride(0)),
        int(cache.data_ptr()),
        int(cache.stride(0)),
        k_offsets,
        row_req,
        row_len,
        tile_row0,
        tile_rows,
        int(logits.data_ptr()),
        int(logits.stride(0)),
        int(slot_scale),
        int(num_tiles),
        int(eff_splits),
    )
    return logits
