# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One DSpark Markov-chain position on SM107 in one tcgen05 launch: the W2 bias GEMM, its BF16 rounding, the FP32 add
of the base logits and the per-part (NaN first, max, lowest id) candidates of ``tp_argmax.local_candidates``."""

# The tensor core's FP32 summation order can put a bias one BF16 ulp from F.linear's; draft-only, verification decides.

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.kernel import (
    _asm,
    _tma_desc,
    tcgen05_after_thread_sync,
    tcgen05_before_thread_sync,
    tma_load_tile,
)
from tensorrt_llm._torch.kernels.blackwell.utils import (
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.kernels._ptx import (
    ld_shared_v4_u32,
    mbar_wait,
    not_le_f32,
    tmem_ld_x16_issue,
    tmem_wait_ld,
)


@dsl_user_op
def tma_load_tile_ef(atom, dst, mbar, col, row, *, loc=None, ip=None):
    _asm(
        [
            Int32(dst).ir_value(loc=loc, ip=ip),
            _tma_desc(atom, loc, ip),
            Int32(mbar).ir_value(loc=loc, ip=ip),
            Int32(col).ir_value(loc=loc, ip=ip),
            Int32(row).ir_value(loc=loc, ip=ip),
            Int64(0x12F0000000000000).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [$0], [$1, {$3, $4}], [$2], $5;",
        "r, l, r, r, r, l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def bf16x2_filter16_only(
    b0: Uint32,
    b1: Uint32,
    b2: Uint32,
    b3: Uint32,
    b4: Uint32,
    b5: Uint32,
    b6: Uint32,
    b7: Uint32,
    t0: Float32,
    t1: Float32,
    t2: Float32,
    t3: Float32,
    t4: Float32,
    t5: Float32,
    t6: Float32,
    t7: Float32,
    t8: Float32,
    t9: Float32,
    t10: Float32,
    t11: Float32,
    t12: Float32,
    t13: Float32,
    t14: Float32,
    t15: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    args = [
        Uint32(b0).ir_value(loc=loc, ip=ip),
        Uint32(b1).ir_value(loc=loc, ip=ip),
        Uint32(b2).ir_value(loc=loc, ip=ip),
        Uint32(b3).ir_value(loc=loc, ip=ip),
        Uint32(b4).ir_value(loc=loc, ip=ip),
        Uint32(b5).ir_value(loc=loc, ip=ip),
        Uint32(b6).ir_value(loc=loc, ip=ip),
        Uint32(b7).ir_value(loc=loc, ip=ip),
        Float32(t0).ir_value(loc=loc, ip=ip),
        Float32(t1).ir_value(loc=loc, ip=ip),
        Float32(t2).ir_value(loc=loc, ip=ip),
        Float32(t3).ir_value(loc=loc, ip=ip),
        Float32(t4).ir_value(loc=loc, ip=ip),
        Float32(t5).ir_value(loc=loc, ip=ip),
        Float32(t6).ir_value(loc=loc, ip=ip),
        Float32(t7).ir_value(loc=loc, ip=ip),
        Float32(t8).ir_value(loc=loc, ip=ip),
        Float32(t9).ir_value(loc=loc, ip=ip),
        Float32(t10).ir_value(loc=loc, ip=ip),
        Float32(t11).ir_value(loc=loc, ip=ip),
        Float32(t12).ir_value(loc=loc, ip=ip),
        Float32(t13).ir_value(loc=loc, ip=ip),
        Float32(t14).ir_value(loc=loc, ip=ip),
        Float32(t15).ir_value(loc=loc, ip=ip),
    ]
    ptx = (
        "{\n"
        ".reg .b32 h0, h1, h2, h3, h4, h5, h6, h7;\n"
        ".reg .b32 s0, s1, s2, s3, s4, s5, s6, s7;\n"
        ".reg .b32 m0, m1, m2, m3, m4, m5, m6;\n"
        ".reg .b16 lo, hi, z;\n"
        ".reg .f32 f0, f1, cm, acm, cap;\n"
        "cvt.rn.bf16x2.f32 h0, $10, $9;\n"
        "cvt.rn.bf16x2.f32 h1, $12, $11;\n"
        "cvt.rn.bf16x2.f32 h2, $14, $13;\n"
        "cvt.rn.bf16x2.f32 h3, $16, $15;\n"
        "cvt.rn.bf16x2.f32 h4, $18, $17;\n"
        "cvt.rn.bf16x2.f32 h5, $20, $19;\n"
        "cvt.rn.bf16x2.f32 h6, $22, $21;\n"
        "cvt.rn.bf16x2.f32 h7, $24, $23;\n"
        "add.rn.bf16x2 s0, $1, h0;\n"
        "add.rn.bf16x2 s1, $2, h1;\n"
        "add.rn.bf16x2 s2, $3, h2;\n"
        "add.rn.bf16x2 s3, $4, h3;\n"
        "add.rn.bf16x2 s4, $5, h4;\n"
        "add.rn.bf16x2 s5, $6, h5;\n"
        "add.rn.bf16x2 s6, $7, h6;\n"
        "add.rn.bf16x2 s7, $8, h7;\n"
        "max.NaN.bf16x2 m0, s0, s1;\n"
        "max.NaN.bf16x2 m1, s2, s3;\n"
        "max.NaN.bf16x2 m2, s4, s5;\n"
        "max.NaN.bf16x2 m3, s6, s7;\n"
        "max.NaN.bf16x2 m4, m0, m1;\n"
        "max.NaN.bf16x2 m5, m2, m3;\n"
        "max.NaN.bf16x2 m6, m4, m5;\n"
        "mov.b16 z, 0;\n"
        "mov.b32 {lo, hi}, m6;\n"
        "mov.b32 f0, {z, lo};\n"
        "mov.b32 f1, {z, hi};\n"
        "max.NaN.f32 cm, f0, f1;\n"
        "abs.f32 acm, cm;\n"
        "min.f32 cap, acm, 0f7D70D800;\n"
        "fma.rn.f32 cm, cap, 0f3C000000, cm;\n"
        "add.rn.f32 $0, cm, 0f05A00000;\n"
        "}"
    )
    cons = "=f," + ",".join(["r"] * 8 + ["f"] * 16)
    return Float32(_asm(args, ptx, cons, result=T.f32(), loc=loc, ip=ip, pure=True))


@dsl_user_op
def exact_argmax16_update(
    best_in: Float32,
    id_in: Int32,
    c0_global: Int32,
    global_vocab: Int32,
    b0: Uint32,
    b1: Uint32,
    b2: Uint32,
    b3: Uint32,
    b4: Uint32,
    b5: Uint32,
    b6: Uint32,
    b7: Uint32,
    t0: Float32,
    t1: Float32,
    t2: Float32,
    t3: Float32,
    t4: Float32,
    t5: Float32,
    t6: Float32,
    t7: Float32,
    t8: Float32,
    t9: Float32,
    t10: Float32,
    t11: Float32,
    t12: Float32,
    t13: Float32,
    t14: Float32,
    t15: Float32,
    *,
    loc=None,
    ip=None,
):
    f32 = T.f32()
    i32 = T.i32()
    args = [
        Float32(best_in).ir_value(loc=loc, ip=ip),
        Int32(id_in).ir_value(loc=loc, ip=ip),
        Int32(c0_global).ir_value(loc=loc, ip=ip),
        Int32(global_vocab).ir_value(loc=loc, ip=ip),
        Uint32(b0).ir_value(loc=loc, ip=ip),
        Uint32(b1).ir_value(loc=loc, ip=ip),
        Uint32(b2).ir_value(loc=loc, ip=ip),
        Uint32(b3).ir_value(loc=loc, ip=ip),
        Uint32(b4).ir_value(loc=loc, ip=ip),
        Uint32(b5).ir_value(loc=loc, ip=ip),
        Uint32(b6).ir_value(loc=loc, ip=ip),
        Uint32(b7).ir_value(loc=loc, ip=ip),
        Float32(t0).ir_value(loc=loc, ip=ip),
        Float32(t1).ir_value(loc=loc, ip=ip),
        Float32(t2).ir_value(loc=loc, ip=ip),
        Float32(t3).ir_value(loc=loc, ip=ip),
        Float32(t4).ir_value(loc=loc, ip=ip),
        Float32(t5).ir_value(loc=loc, ip=ip),
        Float32(t6).ir_value(loc=loc, ip=ip),
        Float32(t7).ir_value(loc=loc, ip=ip),
        Float32(t8).ir_value(loc=loc, ip=ip),
        Float32(t9).ir_value(loc=loc, ip=ip),
        Float32(t10).ir_value(loc=loc, ip=ip),
        Float32(t11).ir_value(loc=loc, ip=ip),
        Float32(t12).ir_value(loc=loc, ip=ip),
        Float32(t13).ir_value(loc=loc, ip=ip),
        Float32(t14).ir_value(loc=loc, ip=ip),
        Float32(t15).ir_value(loc=loc, ip=ip),
    ]
    lines = [
        "{",
        ".reg .f32 best, f0, f1, g0, g1, v0, v1;",
        ".reg .s32 bid, gid;",
        ".reg .b32 hp;",
        ".reg .b16 b0, b1, h0, h1, z;",
        ".reg .pred p_init, p_bnum, p_gtu, p_take;",
        "mov.b16 z, 0;",
        "mov.f32 best, $2;",
        "mov.s32 bid, $3;",
        "mov.s32 gid, $4;",
    ]
    for j in range(8):
        b_op = f"${6 + j}"
        t_lo = f"${14 + 2 * j}"
        t_hi = f"${15 + 2 * j}"
        lines.extend(
            [
                f"cvt.rn.bf16x2.f32 hp, {t_hi}, {t_lo};",
                f"mov.b32 {{b0, b1}}, {b_op};",
                "mov.b32 {h0, h1}, hp;",
                "mov.b32 f0, {z, b0};",
                "mov.b32 f1, {z, b1};",
                "mov.b32 g0, {z, h0};",
                "mov.b32 g1, {z, h1};",
                "add.rn.f32 v0, f0, g0;",
                "add.rn.f32 v1, f1, g1;",
                "setp.eq.s32 p_init, bid, $5;",
                "setp.eq.f32 p_bnum, best, best;",
                "setp.gtu.f32 p_gtu, v0, best;",
                "and.pred p_take, p_bnum, p_gtu;",
                "or.pred p_take, p_take, p_init;",
                "selp.f32 best, v0, best, p_take;",
                "selp.s32 bid, gid, bid, p_take;",
                "add.s32 gid, gid, 1;",
                "setp.eq.s32 p_init, bid, $5;",
                "setp.eq.f32 p_bnum, best, best;",
                "setp.gtu.f32 p_gtu, v1, best;",
                "and.pred p_take, p_bnum, p_gtu;",
                "or.pred p_take, p_take, p_init;",
                "selp.f32 best, v1, best, p_take;",
                "selp.s32 bid, gid, bid, p_take;",
                "add.s32 gid, gid, 1;",
            ]
        )
    lines.extend(["mov.f32 $0, best;", "mov.s32 $1, bid;", "}"])
    ptx = "\n".join(lines)
    res_ty = llvm.StructType.get_literal([f32, i32])
    cons = "=f,=r,f,r,r,r," + ",".join(["r"] * 8 + ["f"] * 16)
    res = _asm(args, ptx, cons, result=res_ty, loc=loc, ip=ip, pure=True)
    return (
        Float32(llvm.extractvalue(f32, res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip)),
    )


class DSparkW2LocalCandidatesKernel:
    """The launch: grid (parts, ceil(B / 128)), 320 threads (8 epilogue warps, a TMA warp, an MMA warp), PDL."""

    def __init__(
        self, local_vocab: int, global_vocab: int, offset: int, n_units: int, use_pdl: bool
    ):
        assert local_vocab % 128 == 0
        self.local_vocab = local_vocab
        self.global_vocab = global_vocab
        self.offset = offset
        self.n_units = n_units
        self.cta_n = 128
        self.n_tiles = local_vocab // 128
        self.use_pdl = use_pdl
        self.b_stages = 4
        self.base_stages = 3
        self.t_stages = 4

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        base_ptr: cute.Pointer,
        pkt_ptr: cute.Pointer,
        M: Int32,
        base_stride: Int64,
        stream: cuda_drv.CUstream,
    ):
        a_ten = cute.make_tensor(a_ptr, cute.make_layout((M, 256), stride=(256, 1)))
        a_box = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16),
            (128, 64),
            (0, 1),
        )
        b_ten = cute.make_tensor(b_ptr, cute.make_layout((self.local_vocab, 256), stride=(256, 1)))
        b_box = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16),
            (self.cta_n, 64),
            (0, 1),
        )
        base_ten = cute.make_tensor(
            base_ptr, cute.make_layout((M, self.local_vocab), stride=(base_stride, 1))
        )
        base_box = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16),
            (128, 64),
            (0, 1),
        )
        base_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), base_ten, base_box, (128, 64)
        )
        K_maj = OperandMajorMode.K
        a_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), a_ten, a_box, (128, 64)
        )
        b_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), b_ten, b_box, (128, 64)
        )
        mma = utils.sm100.make_trivial_tiled_mma(
            BFloat16, BFloat16, K_maj, K_maj, Float32, tcgen05.CtaGroup.ONE, (128, 128)
        )
        m_blocks = (M + 127) // 128
        self.kernel(a_atom, b_atom, base_atom, mma, pkt_ptr, M).launch(
            grid=[self.n_units, m_blocks, 1],
            block=[320, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        a_atom: cute.CopyAtom,
        b_atom: cute.CopyAtom,
        base_atom: cute.CopyAtom,
        mma: cute.TiledMma,
        pkt_ptr: cute.Pointer,
        M: Int32,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        bx, by, _ = cute.arch.block_idx()
        # One CTA per (vocabulary part, 128-row M block).
        u_bid = bx
        m0 = by * 128

        B_STAGES = self.b_stages
        BASE_STAGES = self.base_stages
        T_STAGES = self.t_stages
        CTA_N = self.cta_n
        A_BYTES = 128 * 256 * 2
        B_BYTES = CTA_N * 64 * 2
        BASE_BYTES = 128 * 128 * 2

        A_FULL = 0
        B_FULL = 1
        B_EMPTY = B_FULL + B_STAGES
        BASE_FULL = B_EMPTY + B_STAGES
        BASE_EMPTY = BASE_FULL + BASE_STAGES
        T_FULL = BASE_EMPTY + BASE_STAGES
        T_EMPTY = T_FULL + T_STAGES
        NUM_BARS = T_EMPTY + T_STAGES

        TMA_WARP = 8
        MMA_WARP = 9

        smem = SmemAllocator()
        bars = smem.allocate_array(Int64, NUM_BARS, byte_alignment=8)
        tmem_holder = smem.allocate_array(Int32, 1, byte_alignment=4)
        sMergeVal = smem.allocate_array(Float32, 128, byte_alignment=16)
        sMergeId = smem.allocate_array(Int32, 128, byte_alignment=16)

        k128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16)
        a_layout = cute.tile_to_shape(k128, (128, 64, 4), (0, 1, 2))
        b_layout = cute.tile_to_shape(k128, (CTA_N, 64, B_STAGES), (0, 1, 2))
        sA = smem.allocate_tensor(BFloat16, a_layout.outer, 1024, a_layout.inner)
        sB = smem.allocate_tensor(BFloat16, b_layout.outer, 1024, b_layout.inner)
        sBase = smem.allocate_array(cutlass.Uint8, BASE_STAGES * BASE_BYTES, byte_alignment=1024)

        if warp == 0:
            if lane == 0:
                cute.arch.mbarrier_init(bars + A_FULL, 1)
                for s in cutlass.range_constexpr(B_STAGES):
                    cute.arch.mbarrier_init(bars + B_FULL + s, 1)
                    cute.arch.mbarrier_init(bars + B_EMPTY + s, 1)
                for s in cutlass.range_constexpr(BASE_STAGES):
                    cute.arch.mbarrier_init(bars + BASE_FULL + s, 1)
                    cute.arch.mbarrier_init(bars + BASE_EMPTY + s, 8)
                for s in cutlass.range_constexpr(T_STAGES):
                    cute.arch.mbarrier_init(bars + T_FULL + s, 1)
                    cute.arch.mbarrier_init(bars + T_EMPTY + s, 8)
                cute.arch.mbarrier_init_fence()

        if warp == MMA_WARP:
            cute.arch.alloc_tmem(512, tmem_holder)
            cute.arch.relinquish_tmem_alloc_permit()
            tcgen05_before_thread_sync()

        if (warp == TMA_WARP) & (lane == 0):
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
            cpasync.prefetch_descriptor(base_atom)

        # PDL: the prologue overlaps the predecessor; nothing reads its outputs or stores packets before this wait.
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()

        cute.arch.sync_threads()
        tcgen05_after_thread_sync()

        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holder)
        tmem_base = cute.make_tensor(tmem_holder, cute.make_layout(1))[0]

        thr_mma = mma.get_slice(0)
        tCrA = mma.make_fragment_A(thr_mma.partition_A(sA))
        tCrB = mma.make_fragment_B(thr_mma.partition_B(sB))
        tC_layout = mma.make_fragment_C(mma.partition_shape_C((128, 128))).layout

        base_n = Int32(self.n_tiles // self.n_units)
        rem_n = Int32(self.n_tiles - self.n_tiles // self.n_units * self.n_units)
        nt_start = u_bid * base_n + (u_bid if u_bid < rem_n else rem_n)
        nt_count = base_n + (Int32(1) if u_bid < rem_n else Int32(0))
        nt_end = nt_start + nt_count

        if warp == TMA_WARP:
            if lane == 0:
                a_base = sA.iterator.toint()
                cute.arch.mbarrier_arrive_and_expect_tx(bars + A_FULL, A_BYTES)
                for ks in cutlass.range_constexpr(4):
                    tma_load_tile(a_atom, a_base + ks * 16384, (bars + A_FULL).toint(), ks * 64, m0)

                b_base = sB.iterator.toint()
                sbase_addr = sBase.toint()
                it = Int32(0)
                k_it = Int32(0)
                for nt in cutlass.range(nt_start, nt_end, unroll=1):
                    n0 = nt * 128
                    ms = it % BASE_STAGES
                    if it >= BASE_STAGES:
                        mbar_wait((bars + BASE_EMPTY + ms).toint(), (it // BASE_STAGES - 1) & 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(bars + BASE_FULL + ms, BASE_BYTES)
                    sm_off = sbase_addr + ms * BASE_BYTES
                    # The base logits are read once: L2 evict-first keeps them from displacing W2's tiles.
                    tma_load_tile_ef(base_atom, sm_off, (bars + BASE_FULL + ms).toint(), n0, m0)
                    tma_load_tile_ef(
                        base_atom, sm_off + 16384, (bars + BASE_FULL + ms).toint(), n0 + 64, m0
                    )

                    b_n0 = n0
                    for ks in cutlass.range_constexpr(4):
                        bs = k_it % B_STAGES
                        if k_it >= B_STAGES:
                            mbar_wait((bars + B_EMPTY + bs).toint(), (k_it // B_STAGES - 1) & 1)
                        cute.arch.mbarrier_arrive_and_expect_tx(bars + B_FULL + bs, B_BYTES)
                        tma_load_tile(
                            b_atom,
                            b_base + bs * B_BYTES,
                            (bars + B_FULL + bs).toint(),
                            ks * 64,
                            b_n0,
                        )
                        k_it = k_it + 1
                    it = it + 1

        if warp == MMA_WARP:
            mbar_wait((bars + A_FULL).toint(), 0)
            it = Int32(0)
            k_it = Int32(0)
            for nt in cutlass.range(nt_start, nt_end, unroll=1):
                ts = it % T_STAGES
                if it >= T_STAGES:
                    mbar_wait((bars + T_EMPTY + ts).toint(), (it // T_STAGES - 1) & 1)
                tC = cute.make_tensor(tmem_ptr + ts * 128, tC_layout)
                mma.set(tcgen05.Field.ACCUMULATE, False)
                for ks in cutlass.range_constexpr(4):
                    bs = k_it % B_STAGES
                    mbar_wait((bars + B_FULL + bs).toint(), (k_it // B_STAGES) & 1)
                    tcgen05_after_thread_sync()
                    for kb in cutlass.range_constexpr(4):
                        cute.gemm(mma, tC, tCrA[None, None, kb, ks], tCrB[None, None, kb, bs], tC)
                        mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(bars + B_EMPTY + bs)
                    k_it = k_it + 1
                with cute.arch.elect_one():
                    tcgen05.commit(bars + T_FULL + ts)
                it = it + 1

        best = Float32(-math.inf)
        best_id = Int32(self.global_vocab)
        if warp < 8:
            wg = warp // 4
            w_in = warp % 4
            r_loc = w_in * 32 + lane
            lane_addr = (w_in * 32) << 16
            r_in_8 = r_loc % 8
            s_row_off = sBase.toint() + wg * 16384 + (r_loc // 8) * 1024 + r_in_8 * 128
            col_wg_off = wg * 64

            it = Int32(0)
            for nt in cutlass.range(nt_start, nt_end, unroll=1):
                ts = it % T_STAGES
                ms = it % BASE_STAGES
                mbar_wait((bars + T_FULL + ts).toint(), (it // T_STAGES) & 1)
                mbar_wait((bars + BASE_FULL + ms).toint(), (it // BASE_STAGES) & 1)
                tcgen05_after_thread_sync()
                col_base = nt * 128 + col_wg_off + self.offset
                tcol_addr = tmem_base + ts * 128 + col_wg_off + lane_addr
                box_row = s_row_off + ms * BASE_BYTES

                for q4 in cutlass.range_constexpr(4):
                    tv = tmem_ld_x16_issue(tcol_addr + q4 * 16)
                    u0 = (2 * q4) ^ r_in_8
                    u1 = (2 * q4 + 1) ^ r_in_8
                    b_lo = ld_shared_v4_u32(box_row + u0 * 16)
                    b_hi = ld_shared_v4_u32(box_row + u1 * 16)
                    tmem_wait_ld()
                    cmax_up = bf16x2_filter16_only(
                        b_lo[0],
                        b_lo[1],
                        b_lo[2],
                        b_lo[3],
                        b_hi[0],
                        b_hi[1],
                        b_hi[2],
                        b_hi[3],
                        tv[0],
                        tv[1],
                        tv[2],
                        tv[3],
                        tv[4],
                        tv[5],
                        tv[6],
                        tv[7],
                        tv[8],
                        tv[9],
                        tv[10],
                        tv[11],
                        tv[12],
                        tv[13],
                        tv[14],
                        tv[15],
                    )
                    if (best_id == self.global_vocab) | (
                        (best == best) & (not_le_f32(cmax_up, best) != 0)
                    ):
                        best, best_id = exact_argmax16_update(
                            best,
                            best_id,
                            col_base + q4 * 16,
                            Int32(self.global_vocab),
                            b_lo[0],
                            b_lo[1],
                            b_lo[2],
                            b_lo[3],
                            b_hi[0],
                            b_hi[1],
                            b_hi[2],
                            b_hi[3],
                            tv[0],
                            tv[1],
                            tv[2],
                            tv[3],
                            tv[4],
                            tv[5],
                            tv[6],
                            tv[7],
                            tv[8],
                            tv[9],
                            tv[10],
                            tv[11],
                            tv[12],
                            tv[13],
                            tv[14],
                            tv[15],
                        )

                tcgen05_before_thread_sync()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(bars + T_EMPTY + ts)
                    cute.arch.mbarrier_arrive(bars + BASE_EMPTY + ms)
                it = it + 1

            if wg == 1:
                sMergeVal[r_loc] = best
                sMergeId[r_loc] = best_id

        cute.arch.sync_threads()

        if warp < 4:
            r_loc = warp * 32 + lane
            row = m0 + r_loc
            if row < M:
                v1 = sMergeVal[r_loc]
                i1 = sMergeId[r_loc]
                a_num = best == best
                b_num = v1 == v1
                b_nan = not b_num
                sm = i1 < best_id
                take1 = (
                    (a_num & b_nan)
                    | ((not a_num) & b_nan & sm)
                    | (a_num & b_num & ((v1 > best) | ((v1 == best) & sm)))
                )
                if take1:
                    best = v1
                    best_id = i1
                pkt = cute.make_tensor(
                    pkt_ptr, cute.make_layout((M, self.n_units, 2), stride=(self.n_units * 2, 2, 1))
                )
                pkt[row, u_bid, 0] = best
                pkt[row, u_bid, 1] = best_id.to(Float32)

        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()

        cute.arch.sync_threads()
        if warp == MMA_WARP:
            cute.arch.dealloc_tmem(tmem_ptr, 512)


DSparkW2LocalCandidatesKernel.kernel.set_name_prefix(
    DSparkW2LocalCandidatesKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


_COMPILED: dict = {}


def supported_shape(latent: torch.Tensor, w2: torch.Tensor, base_step: torch.Tensor) -> bool:
    """Whether the layouts fit: contiguous BF16 CUDA ``latent`` [B, 256] and ``w2`` [V, 256] (V % 128 == 0),
    ``base_step`` [B, V] with unit column stride and an 8-element row multiple, all 16-byte aligned."""
    return (
        latent.is_cuda
        and w2.is_cuda
        and base_step.is_cuda
        and latent.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
        and base_step.dtype == torch.bfloat16
        and latent.dim() == 2
        and w2.dim() == 2
        and base_step.dim() == 2
        and latent.is_contiguous()
        and w2.is_contiguous()
        and base_step.stride(1) == 1
        and base_step.stride(0) % 8 == 0
        and latent.shape[0] == base_step.shape[0]
        and latent.shape[1] == 256
        and w2.shape[1] == 256
        and w2.shape[0] == base_step.shape[1]
        and w2.shape[0] % 128 == 0
        and latent.data_ptr() % 16 == 0
        and w2.data_ptr() % 16 == 0
        and base_step.data_ptr() % 16 == 0
    )


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def num_parts(batch: int, device: torch.device) -> int:
    """The packet's part count: one CTA per (part, 128-row M block), balanced to whole waves over the SMs."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    return max(1, _sm_count(index) // ((batch + 127) // 128))


def w2_local_candidates(
    latent: torch.Tensor,
    w2: torch.Tensor,
    base_step: torch.Tensor,
    offset: int,
    global_vocab: int,
    packet: torch.Tensor,
) -> None:
    """``tp_argmax.local_candidates(base_step, F.linear(latent, w2), ...)`` in one launch over ``packet.shape[1]``.
    Compiled per (V, global vocabulary, offset, parts, PDL) on the first eager call; a capture before it raises."""
    batch = latent.shape[0]
    local_vocab = w2.shape[0]
    n_units = packet.shape[1]
    use_pdl = TRTLLM_ENABLE_PDL  # read once at import, not per call
    key = (local_vocab, global_vocab, offset, n_units, use_pdl)
    fn = _COMPILED.get(key)
    a_ptr = make_ptr(BFloat16, latent.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
    b_ptr = make_ptr(BFloat16, w2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
    base_ptr = make_ptr(BFloat16, base_step.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
    pkt_ptr = make_ptr(Float32, packet.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
    stream = cuda_drv.CUstream(torch.cuda.current_stream(latent.device).cuda_stream)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("compile DSparkW2LocalCandidatesKernel before CUDA graph capture")
        kern = DSparkW2LocalCandidatesKernel(
            local_vocab=local_vocab,
            global_vocab=global_vocab,
            offset=offset,
            n_units=n_units,
            use_pdl=use_pdl,
        )
        fn = cute.compile(
            kern, a_ptr, b_ptr, base_ptr, pkt_ptr, Int32(batch), Int64(base_step.stride(0)), stream
        )
        _COMPILED[key] = fn
    fn(a_ptr, b_ptr, base_ptr, pkt_ptr, Int32(batch), Int64(base_step.stride(0)), stream)
