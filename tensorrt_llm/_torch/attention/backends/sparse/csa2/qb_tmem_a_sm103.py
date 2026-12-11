# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 CSA2 Q-B with persistent TMEM A and a fused GPT-J RoPE epilogue."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as prims
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass._mlir import ir as _mlir_ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import CtaGroup, OperandSource
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr
from tensorrt_llm._torch.modules.mxfp8_swapab import cached_max_active_clusters

_DESC_K_SW128 = 0x4000404000010000
_K_TILES = 10
_K_GROUPS = 5
_QB_N = 32768
_QB_K = 1280
_N_TILES = _QB_N // 128
_CLUSTER_M = 2
_ACC_STAGES = 2
_K_TMEM_TILES = 7
_B_GROUPS = 4
_C_STAGES = 2
# 256 columns of accumulators, 224 of A, and 8 each for the current A/B scales.
_A_TMEM_COL = 256
_SFA_COL = 480
_SFB_COL = 488
_COMPILED: dict = {}


@dsl_user_op
def _load_four_f32(gaddr: cutlass.Int64, *, loc=None, ip=None):
    st = _mlir_ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    r = llvm.inline_asm(
        st,
        [cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), r, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _rope_bf16x2(
    pair: cutlass.Uint32, cosine: cutlass.Float32, sine: cutlass.Float32, *, loc=None, ip=None
) -> cutlass.Uint32:
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [v.ir_value(loc=loc, ip=ip) for v in (pair, cosine, sine)],
            "{ .reg .b32 lo, hi; .reg .f32 x, y, ns, p, q, nx, ny;"
            " shl.b32 lo, $1, 16; and.b32 hi, $1, 0xFFFF0000; mov.b32 x, lo; mov.b32 y, hi;"
            " neg.f32 ns, $3; mul.rn.f32 p, ns, y; fma.rn.f32 nx, $2, x, p;"
            " mul.rn.f32 q, $2, y; fma.rn.f32 ny, $3, x, q;"
            " cvt.rn.bf16x2.f32 $0, ny, nx; }",
            "=r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _load_rope(
    rope: cute.Tensor,
    positions: cute.Tensor,
    cos_sin: cute.Tensor,
    row: cutlass.Int32,
):
    pos = cutlass.Int64(positions[row])
    row_addr = cutlass.Int64(cos_sin.iterator.toint()) + pos * cutlass.Int64(256)
    for chunk in cutlass.range_constexpr(16):
        v0, v1, v2, v3 = _load_four_f32(row_addr + cutlass.Int64(chunk) * cutlass.Int64(16))
        rope[chunk, 0] = v0
        rope[chunk, 1] = v1
        rope[chunk, 2] = v2
        rope[chunk, 3] = v3


@cute.jit
def _make_s2t_sf_1cta(sSF, tSF):
    sf_dt = cutlass.Float8E8M0FNU
    tCs = cute.filter_zeros(sSF)
    tCt = cute.filter_zeros(tSF)
    atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(CtaGroup.ONE), sf_dt)
    tc = tcgen05.make_s2t_copy(atom, tCt)
    thr = tc.get_slice(0)
    sl = tCs.layout
    mn = cute.append(cute.get(sl, mode=[0, 0]), cute.make_layout((4), stride=(0)))
    l2 = cute.append(cute.group_modes(mn, 0), cute.get(sl, mode=[0, 1]))
    l2 = cute.append(cute.group_modes(l2, 0), cute.get(sl, mode=[1]))
    l2 = cute.append(l2, cute.get(sl, mode=[2]))
    l2 = cute.append(l2, cute.get(sl, mode=[3]))
    tCs_b = cute.make_tensor(tCs.iterator, l2)
    src = tcgen05.get_s2t_smem_desc_tensor(tc, thr.partition_S(tCs_b))
    dst = thr.partition_D(tCt)
    return tc, src, dst


@cute.jit
def _copy_s2t_sf_1cta(sSF, tSF, stage_idx):
    c_sf, src_sf, dst_sf = _make_s2t_sf_1cta(sSF, tSF)
    cute.copy(c_sf, src_sf[(None, None, None, None, stage_idx)], dst_sf)


class _QbTmemAKernel:
    @cute.kernel
    def kernel(
        self,
        mma_tmem: cute.TiledMma,
        mma_smem: cute.TiledMma,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_sfa: cute.CopyAtom,
        mSFA: cute.Tensor,
        tma_sfb: cute.CopyAtom,
        mSFB: cute.Tensor,
        tma_c: cute.CopyAtom,
        mC: cute.Tensor,
        positions: cute.Tensor,
        cos_sin: cute.Tensor,
        m_rows: cutlass.Int32,
        alpha: cute.Tensor,
        base_work: cutlass.Int32,
        rem_work: cutlass.Int32,
        a_tail_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        b_smem_layout: cute.ComposedLayout,
        sfb_smem_layout: cute.Layout,
        c_smem_layout: cute.ComposedLayout,
        tCtSFA_layout: cute.Layout,
        tCtSFB_layout: cute.Layout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        cta_rank_in_cluster = cute.arch.block_idx_in_cluster()
        mcast_mask = cutlass.Uint16((1 << _CLUSTER_M) - 1)

        fp8 = cutlass.Float8E4M3FN
        sf_dt = cutlass.Float8E8M0FNU
        smem = cutlass.utils.SmemAllocator()
        sB = smem.allocate_tensor(fp8, b_smem_layout.outer, 1024, b_smem_layout.inner)
        # A occupies the B ring until MMA copies A to TMEM and releases those stages.
        sA_load = sB
        sA_tail = smem.allocate_tensor(fp8, a_tail_layout.outer, 1024, a_tail_layout.inner)
        sSFA = smem.allocate_tensor(sf_dt, sfa_layout, 1024)
        sSFB = smem.allocate_tensor(sf_dt, sfb_smem_layout, 1024)
        sC = smem.allocate_tensor(fp8, c_smem_layout.outer, 1024, c_smem_layout.inner)

        tmem_buf = smem.allocate_array(cutlass.Int32, 1)
        mbar_a_full = smem.allocate_array(cutlass.Int64, _K_GROUPS)
        mbar_a_rel = smem.allocate_array(cutlass.Int64, _B_GROUPS)
        mbar_b_full = smem.allocate_array(cutlass.Int64, _B_GROUPS)
        mbar_b_empty = smem.allocate_array(cutlass.Int64, _B_GROUPS)
        mbar_acc_full = smem.allocate_array(cutlass.Int64, _ACC_STAGES)
        mbar_acc_empty = smem.allocate_array(cutlass.Int64, _ACC_STAGES)
        mbar_m_done = smem.allocate_array(cutlass.Int64, 1)

        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(_K_GROUPS):
                    cute.arch.mbarrier_init(mbar_a_full + i, 1)
                for i in cutlass.range_constexpr(_B_GROUPS):
                    cute.arch.mbarrier_init(mbar_a_rel + i, _CLUSTER_M)
                for i in cutlass.range_constexpr(_B_GROUPS):
                    cute.arch.mbarrier_init(mbar_b_full + i, 1)
                    cute.arch.mbarrier_init(mbar_b_empty + i, _CLUSTER_M)
                for i in cutlass.range_constexpr(_ACC_STAGES):
                    cute.arch.mbarrier_init(mbar_acc_full + i, 1)
                    cute.arch.mbarrier_init(mbar_acc_empty + i, 1)
                cute.arch.mbarrier_init(mbar_m_done + 0, _CLUSTER_M)
        cute.arch.mbarrier_init_fence()

        tmem = cutlass.utils.TmemAllocator(
            tmem_buf,
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=192),
            allocator_warp_id=0,
            is_two_cta=False,
        )
        tmem.allocate(512)
        tmem.wait_for_alloc()
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()

        tmem.relinquish_alloc_permit()
        tmem_f32 = tmem.retrieve_ptr(cutlass.Float32)
        tb = tmem_f32.toint()

        # Every phase and both CTAs traverse the same N spans and barrier phases.
        # Divide the linear (M-cluster, N-tile) range evenly over resident clusters.
        cid = bidx // _CLUSTER_M
        w_start = cid * base_work + cutlass.min(cid, rem_work)
        w_end = w_start + (base_work + 1 if cid < rem_work else base_work)

        gA = cute.local_tile(mA, (128, 128), (None, None, None))
        gB = cute.local_tile(mB, (128, 128), (None, None, None))
        gSFA = cute.local_tile(mSFA, (128, 128), (None, None, None))
        gSFB = cute.local_tile(mSFB, (128, 128), (None, None, None))

        thr_smem = mma_smem.get_slice(0)
        tCgA = thr_smem.partition_A(gA)
        tCgB = thr_smem.partition_B(gB)
        tCgSFA = thr_smem.partition_A(gSFA)
        tCgSFB = thr_smem.partition_B(gSFB)

        tAsA_load, tAgA_load = cpasync.tma_partition(
            tma_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA_load, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tAsA_tail, tAgA_tail = cpasync.tma_partition(
            tma_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA_tail, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_sfa,
            0,
            cute.make_layout(1),
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)

        b_cl_layout = cute.make_layout((_CLUSTER_M,))
        tBsB, tBgB = cpasync.tma_partition(
            tma_b,
            cta_rank_in_cluster,
            b_cl_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_sfb,
            cta_rank_in_cluster,
            b_cl_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        gC_mn = cute.local_tile(mC, (128, 64), (None, None))
        bSG_sC, bSG_gC = cpasync.tma_partition(
            tma_c,
            0,
            cute.make_layout(1),
            cute.group_modes(sC, 0, 2),
            cute.group_modes(gC_mn, 0, 2),
        )

        a_bytes_grp = 2 * (
            cute.size_in_bytes(fp8, cute.slice_(b_smem_layout, (None, None, None, 0)))
            + cute.size_in_bytes(sf_dt, cute.slice_(sfa_layout, (None, None, None, 0)))
        )
        b_bytes_grp = 2 * (
            cute.size_in_bytes(fp8, cute.slice_(b_smem_layout, (None, None, None, 0)))
            + cute.size_in_bytes(sf_dt, cute.slice_(sfb_smem_layout, (None, None, None, 0)))
        )

        # WARP 5: TMA PRODUCER
        if warp == 5:
            a_rel_ph = cutlass.Int32(0)
            m_done_ph = cutlass.Int32(0)
            b_g = cutlass.Int32(0)
            b_ph = cutlass.Int32(1)
            w = w_start
            while w < w_end:
                n_begin = w % _N_TILES
                n_count = cutlass.min(_N_TILES - n_begin, w_end - w)
                w_next = w + n_count
                m_tile = (w // _N_TILES) * _CLUSTER_M + cta_rank_in_cluster
                has_more = w_next < w_end
                for kg in cutlass.range_constexpr(_K_GROUPS):
                    sg = (b_g + kg) % _B_GROUPS
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar_a_full + kg, a_bytes_grp)
                    for sub_k in cutlass.range_constexpr(2):
                        kt = kg * 2 + sub_k
                        if cutlass.const_expr(kt < _K_TMEM_TILES):
                            cute.copy(
                                tma_a,
                                tAgA_load[(None, m_tile, kt, 0)],
                                tAsA_load[(None, sg * 2 + sub_k)],
                                tma_bar_ptr=mbar_a_full + kg,
                            )
                        else:
                            cute.copy(
                                tma_a,
                                tAgA_tail[(None, m_tile, kt, 0)],
                                tAsA_tail[(None, kt - _K_TMEM_TILES)],
                                tma_bar_ptr=mbar_a_full + kg,
                            )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, m_tile, kt, 0)],
                            tAsSFA[(None, kt)],
                            tma_bar_ptr=mbar_a_full + kg,
                        )

                b_emit = cutlass.Int32(0)
                for ni in range(n_count):
                    nt = n_begin + ni
                    for kg in cutlass.range_constexpr(_K_GROUPS):
                        cute.arch.mbarrier_wait(mbar_b_empty + b_g, b_ph)
                        if b_emit < _B_GROUPS:
                            cute.arch.mbarrier_wait(mbar_a_rel + b_emit, a_rel_ph)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(mbar_b_full + b_g, b_bytes_grp)
                        for sub_k in cutlass.range_constexpr(2):
                            stage = b_g * 2 + sub_k
                            kt = kg * 2 + sub_k
                            cute.copy(
                                tma_b,
                                tBgB[(None, nt, kt, 0)],
                                tBsB[(None, stage)],
                                tma_bar_ptr=mbar_b_full + b_g,
                                mcast_mask=mcast_mask,
                            )
                            cute.copy(
                                tma_sfb,
                                tBgSFB[(None, nt, kt, 0)],
                                tBsSFB[(None, stage)],
                                tma_bar_ptr=mbar_b_full + b_g,
                                mcast_mask=mcast_mask,
                            )
                        b_emit = b_emit + 1
                        b_g = b_g + 1
                        if b_g == _B_GROUPS:
                            b_g = cutlass.Int32(0)
                            b_ph = b_ph ^ 1

                a_rel_ph = a_rel_ph ^ 1
                if has_more:
                    cute.arch.mbarrier_wait(mbar_m_done + 0, m_done_ph)
                    m_done_ph = m_done_ph ^ 1
                w = w_next

        # WARP 4: MMA WARP
        elif warp == 4:
            acc_l = mma_tmem.make_fragment_C(mma_tmem.partition_shape_C((128, 128))).layout
            a_tmem_l = mma_tmem.make_fragment_A(mma_tmem.partition_shape_A((128, 128))).layout
            tCrA_tail = mma_smem.make_fragment_A(sA_tail)
            tCrB = mma_tmem.make_fragment_B(sB)

            a_full_ph = cutlass.Int32(0)
            b_g = cutlass.Int32(0)
            b_ph = cutlass.Int32(0)
            acc_st = cutlass.Int32(0)
            acc_empty_ph = cutlass.Int32(1)

            sB_base = cutlass.Int64(sB.iterator.toint())
            sB_stage_bytes = cutlass.Int64(
                cute.size_in_bytes(fp8, cute.slice_(b_smem_layout, (None, None, None, 0)))
            )

            w = w_start
            while w < w_end:
                n_begin = w % _N_TILES
                n_count = cutlass.min(_N_TILES - n_begin, w_end - w)
                w_next = w + n_count
                has_more = w_next < w_end
                for kg in cutlass.range_constexpr(_K_GROUPS):
                    sg = (b_g + kg) % _B_GROUPS
                    cute.arch.mbarrier_wait(mbar_a_full + kg, a_full_ph)
                    for sub_k in cutlass.range_constexpr(2):
                        kt = kg * 2 + sub_k
                        if cutlass.const_expr(kt < _K_TMEM_TILES):
                            st_idx = sg * 2 + sub_k
                            desc_base = (
                                ((sB_base + cutlass.Int64(st_idx) * sB_stage_bytes) >> 4) & 0x7FFF
                            ) | cutlass.Int64(_DESC_K_SW128)
                            with cute.arch.elect_one():
                                for sub in cutlass.range_constexpr(4):
                                    dst = cutlass.inttoptr(
                                        tb + _A_TMEM_COL + kt * 32 + sub * 8, 6, cutlass.Uint32
                                    )
                                    prims.tcgen05_cp(
                                        prims.Tcgen05CpShape.SHAPE_128X256B,
                                        dst,
                                        desc_base + sub * 2,
                                    )
                    if cutlass.const_expr(kg < _B_GROUPS):
                        with cute.arch.elect_one():
                            tcgen05.commit(mbar_a_rel + kg, mcast_mask, CtaGroup.ONE)
                a_full_ph = a_full_ph ^ 1

                for _ in range(n_count):
                    cute.arch.mbarrier_wait(mbar_acc_empty + acc_st, acc_empty_ph)
                    tCtAcc = cute.make_tensor(tmem_f32 + acc_st * 128, acc_l)

                    for kg in cutlass.range_constexpr(_K_GROUPS):
                        cute.arch.mbarrier_wait(mbar_b_full + b_g, b_ph)
                        for sub_k in cutlass.range_constexpr(2):
                            kt = kg * 2 + sub_k
                            st_idx = b_g * 2 + sub_k
                            tCtSFA_k = cute.make_tensor(
                                cute.recast_ptr(tmem_f32 + _SFA_COL + sub_k * 4, dtype=sf_dt),
                                tCtSFA_layout,
                            )
                            _copy_s2t_sf_1cta(sSFA, tCtSFA_k, kt)
                            tCtSFB_cur = cute.make_tensor(
                                cute.recast_ptr(tmem_f32 + _SFB_COL + sub_k * 4, dtype=sf_dt),
                                tCtSFB_layout,
                            )
                            _copy_s2t_sf_1cta(sSFB, tCtSFB_cur, st_idx)
                            if cutlass.const_expr(kt < _K_TMEM_TILES):
                                tCtA_k = cute.make_tensor(
                                    cute.recast_ptr(tmem_f32 + _A_TMEM_COL + kt * 32, dtype=fp8),
                                    a_tmem_l,
                                )
                                for kb in cutlass.range_constexpr(4):
                                    mma_tmem.set(tcgen05.Field.ACCUMULATE, (kt != 0) or (kb != 0))
                                    cute.gemm(
                                        mma_tmem,
                                        tCtAcc,
                                        [tCtA_k[(None, None, kb)], tCtSFA_k[(None, None, kb)]],
                                        [
                                            tCrB[(None, None, kb, st_idx)],
                                            tCtSFB_cur[(None, None, kb)],
                                        ],
                                        tCtAcc,
                                    )
                            else:
                                a_tail_idx = kt - _K_TMEM_TILES
                                for kb in cutlass.range_constexpr(4):
                                    mma_smem.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(
                                        mma_smem,
                                        tCtAcc,
                                        [
                                            tCrA_tail[(None, None, kb, a_tail_idx)],
                                            tCtSFA_k[(None, None, kb)],
                                        ],
                                        [
                                            tCrB[(None, None, kb, st_idx)],
                                            tCtSFB_cur[(None, None, kb)],
                                        ],
                                        tCtAcc,
                                    )
                        with cute.arch.elect_one():
                            tcgen05.commit(mbar_b_empty + b_g, mcast_mask, CtaGroup.ONE)
                            if cutlass.const_expr(kg == _K_GROUPS - 1):
                                tcgen05.commit(mbar_acc_full + acc_st, None, CtaGroup.ONE)
                        b_g = b_g + 1
                        if b_g == _B_GROUPS:
                            b_g = cutlass.Int32(0)
                            b_ph = b_ph ^ 1

                    acc_st = acc_st ^ 1
                    if acc_st == 0:
                        acc_empty_ph = acc_empty_ph ^ 1

                if has_more:
                    with cute.arch.elect_one():
                        tcgen05.commit(mbar_m_done + 0, mcast_mask, CtaGroup.ONE)
                w = w_next

        # WARPS 0..3: EPILOGUE + ONCE-PER-M-BLOCK DIRECT RoPE
        else:
            epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
            c_pipe = pipeline.PipelineTmaStore.create(
                num_stages=_C_STAGES,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            )
            tAcc0_2d = cute.make_tensor(tmem_f32, cute.make_layout((128, 128), stride=(65536, 1)))
            acc_epi_0 = cute.flat_divide(tAcc0_2d, (128, 64))
            ld_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), cutlass.Float32
            )
            t_copy = tcgen05.make_tmem_copy(ld_atom, acc_epi_0[(None, None, 0, 0)])
            thr_ld = t_copy.get_slice(tidx)
            id_epi = cute.flat_divide(cute.make_identity_tensor((128, 128)), (128, 64))
            tTR_g = thr_ld.partition_D(id_epi[(None, None, 0, 0)])
            rAcc = cute.make_rmem_tensor(tTR_g.shape, cutlass.Float32)
            r2s_atom = sm100_utils.get_smem_store_op(
                utils.LayoutEnum.ROW_MAJOR, fp8, cutlass.Float32, t_copy
            )
            tiled_r2s = cute.make_tiled_copy_D(r2s_atom, t_copy)
            thr_r2s = tiled_r2s.get_slice(tidx)
            tRS_sC = thr_r2s.partition_D(sC)
            rQ = cute.make_rmem_tensor(tTR_g.shape, cutlass.BFloat16)
            rC = cute.make_rmem_tensor(tTR_g.shape, fp8)
            tRS_rC = tiled_r2s.retile(rC)
            tRS_rQ = tiled_r2s.retile(rQ)
            tRS_rAcc = tiled_r2s.retile(rAcc)
            packed = cute.recast_tensor(
                cute.make_tensor(rQ.iterator, cute.make_layout(64)), cutlass.Uint32
            )
            rope = cute.make_rmem_tensor((16, 4), cutlass.Float32)

            alpha_value = alpha[0].to(cutlass.BFloat16)
            acc_st = cutlass.Int32(0)
            acc_full_ph = cutlass.Int32(0)
            c_idx = cutlass.Int32(0)

            w = w_start
            while w < w_end:
                n_begin = w % _N_TILES
                n_count = cutlass.min(_N_TILES - n_begin, w_end - w)
                w_next = w + n_count
                m_tile = (w // _N_TILES) * _CLUSTER_M + cta_rank_in_cluster
                row = m_tile * 128 + tidx
                if row < m_rows:
                    _load_rope(rope, positions, cos_sin, row)

                for ni in range(n_count):
                    nt = n_begin + ni
                    cute.arch.mbarrier_wait(mbar_acc_full + acc_st, acc_full_ph)
                    tAcc_cur_2d = cute.make_tensor(
                        tmem_f32 + acc_st * 128, cute.make_layout((128, 128), stride=(65536, 1))
                    )
                    tCtAcc_epi = cute.flat_divide(tAcc_cur_2d, (128, 64))
                    tTR_tAcc = thr_ld.partition_S(tCtAcc_epi)
                    for sub_n in range(2):
                        cute.copy(t_copy, tTR_tAcc[(None, None, None, 0, sub_n)], rAcc)
                        cute.arch.fence_view_async_tmem_load()
                        if sub_n == 1:
                            epi_bar.arrive_and_wait()
                            if warp == 0:
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive(mbar_acc_empty + acc_st)
                        tRS_rQ.store(alpha_value * tRS_rAcc.load().to(cutlass.BFloat16))
                        if row < m_rows and nt % 4 == 3 and sub_n == 1:
                            for pair in cutlass.range_constexpr(32):
                                c = pair
                                s = pair + 32
                                packed[pair] = _rope_bf16x2(
                                    packed[pair], rope[c // 4, c % 4], rope[s // 4, s % 4]
                                )
                        tRS_rC.store(tRS_rQ.load().to(fp8))
                        c_buf = c_idx % _C_STAGES
                        if sub_n == 0:
                            epi_bar.arrive_and_wait()
                        cute.copy(tiled_r2s, tRS_rC, tRS_sC[(None, None, None, c_buf)])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epi_bar.arrive_and_wait()
                        if warp == 0:
                            cute.copy(
                                tma_c,
                                bSG_sC[(None, c_buf)],
                                bSG_gC[(None, m_tile, nt * 2 + sub_n)],
                            )
                            c_pipe.producer_commit()
                            c_pipe.producer_acquire()
                        c_idx = c_idx + 1
                    acc_st = acc_st ^ 1
                    if acc_st == 0:
                        acc_full_ph = acc_full_ph ^ 1
                w = w_next
            c_pipe.producer_tail()

        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
        # All multicast and epilogue stores have drained before either CTA frees TMEM.
        tmem.free(tmem_f32)

    @cute.jit
    def launch_wrapper(
        self,
        m: cutlass.Int32,
        cos_sin_rows: cutlass.Int32,
        pA: cute.Pointer,
        pB: cute.Pointer,
        pSFA: cute.Pointer,
        pSFB: cute.Pointer,
        pC: cute.Pointer,
        pPos: cute.Pointer,
        pCosSin: cute.Pointer,
        alpha: cute.Tensor,
        grid_x: cutlass.Int32,
        base_work: cutlass.Int32,
        rem_work: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        fp8 = cutlass.Float8E4M3FN
        sf_dt = cutlass.Float8E8M0FNU
        tiler = (128, 128, 128)
        n, k = _QB_N, _QB_K
        mA = cute.make_tensor(pA, cute.make_layout((m, k, 1), stride=(k, 1, 0)))
        mB = cute.make_tensor(pB, cute.make_layout((n, k, 1), stride=(k, 1, 0)))
        mSFA = cute.make_tensor(pSFA, blockscaled_utils.tile_atom_to_shape_SF((m, k, 1), 32))
        mSFB = cute.make_tensor(pSFB, blockscaled_utils.tile_atom_to_shape_SF((n, k, 1), 32))
        mC = cute.make_tensor(pC, cute.make_layout((m, n), stride=(n, 1)))
        pos_tensor = cute.make_tensor(pPos, cute.make_layout((m,)))
        cos_sin_tensor = cute.make_tensor(
            pCosSin, cute.make_layout((cos_sin_rows, 64), stride=(64, 1))
        )

        mma_tmem = sm100_utils.make_blockscaled_trivial_tiled_mma(
            fp8,
            fp8,
            OperandMajorMode.K,
            OperandMajorMode.K,
            sf_dt,
            32,
            CtaGroup.ONE,
            (128, 128),
            OperandSource.TMEM,
        )
        mma_smem = sm100_utils.make_blockscaled_trivial_tiled_mma(
            fp8,
            fp8,
            OperandMajorMode.K,
            OperandMajorMode.K,
            sf_dt,
            32,
            CtaGroup.ONE,
            (128, 128),
            OperandSource.SMEM,
        )
        a_tail_layout = sm100_utils.make_smem_layout_a(
            mma_smem, tiler, fp8, _K_TILES - _K_TMEM_TILES
        )
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(mma_smem, tiler, 32, _K_TILES)
        b_smem_layout = sm100_utils.make_smem_layout_b(mma_smem, tiler, fp8, _B_GROUPS * 2)
        sfb_smem_layout = blockscaled_utils.make_smem_layout_sfb(mma_smem, tiler, 32, _B_GROUPS * 2)
        c_smem_layout = sm100_utils.make_smem_layout_epi(
            fp8, utils.LayoutEnum.ROW_MAJOR, (128, 64), _C_STAGES
        )

        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            mma_smem, tiler, 32, cute.slice_(sfa_layout, (None, None, None, 0))
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            mma_smem, tiler, 32, cute.slice_(sfb_smem_layout, (None, None, None, 0))
        )

        a_sl = cute.slice_(b_smem_layout, (None, None, None, 0))
        sfa_sl = cute.slice_(sfa_layout, (None, None, None, 0))
        b_sl = cute.slice_(b_smem_layout, (None, None, None, 0))
        sfb_sl = cute.slice_(sfb_smem_layout, (None, None, None, 0))
        c_sl = cute.slice_(c_smem_layout, (None, None, 0))

        cl1 = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma_smem.thr_id.shape,))
        clM = cute.tiled_divide(cute.make_layout((_CLUSTER_M, 1, 1)), (mma_smem.thr_id.shape,))
        b_op = cpasync.CopyBulkTensorTileG2SMulticastOp(CtaGroup.ONE)

        tma_a, tma_mA = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(CtaGroup.ONE), mA, a_sl, tiler, mma_smem, cl1.shape
        )
        tma_sfa, tma_mSFA = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(CtaGroup.ONE),
            mSFA,
            sfa_sl,
            tiler,
            mma_smem,
            cl1.shape,
            internal_type=cutlass.Int16,
        )
        tma_b, tma_mB = cute.nvgpu.make_tiled_tma_atom_B(b_op, mB, b_sl, tiler, mma_smem, clM.shape)
        tma_sfb, tma_mSFB = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mSFB, sfb_sl, tiler, mma_smem, clM.shape, internal_type=cutlass.Int16
        )
        tma_c, tma_mC = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), mC, c_sl, (128, 64)
        )

        self.kernel(
            mma_tmem,
            mma_smem,
            tma_a,
            tma_mA,
            tma_b,
            tma_mB,
            tma_sfa,
            tma_mSFA,
            tma_sfb,
            tma_mSFB,
            tma_c,
            tma_mC,
            pos_tensor,
            cos_sin_tensor,
            m,
            alpha,
            base_work,
            rem_work,
            a_tail_layout,
            sfa_layout,
            b_smem_layout,
            sfb_smem_layout,
            c_smem_layout,
            tCtSFA_layout,
            tCtSFB_layout,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(192, 1, 1),
            cluster=(_CLUSTER_M, 1, 1),
            stream=stream,
            use_pdl=False,
        )


def run_qb_tmem_a_sm103(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    quant_q: torch.Tensor,
) -> bool:
    """Write the E4M3 Q-B output for an eligible SM103 problem, or decline a cold capture."""
    m = activation.shape[0]
    m_tiles = (m + 127) // 128
    if m < 16384 or m_tiles % _CLUSTER_M:
        return False
    device = activation.get_device()
    clusters = cached_max_active_clusters(device, _CLUSTER_M)
    if clusters is None:
        return False
    base_work, rem_work = divmod(m_tiles // _CLUSTER_M * _N_TILES, clusters)
    shape = (m, cos_sin.numel() // 64)
    grid = (clusters * _CLUSTER_M, base_work, rem_work)
    tensors = (activation, weight, activation_scale, weight_scale, quant_q, positions, cos_sin)
    key = (device, positions.dtype)
    if key not in _COMPILED:
        if torch.cuda.is_current_stream_capturing():
            return False
        dtypes = (
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            cutlass.Float8E8M0FNU,
            cutlass.Float8E4M3FN,
            cutlass.Int32 if positions.dtype == torch.int32 else cutlass.Int64,
            cutlass.Float32,
        )
        pointers = [
            make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)
            for dtype, tensor, align in zip(
                dtypes, tensors, (16, 16, 16, 16, 16, positions.element_size(), 16)
            )
        ]
        _COMPILED[key] = cute.compile(
            _QbTmemAKernel().launch_wrapper,
            *(cutlass.Int32(value) for value in shape),
            *pointers,
            cute.runtime.from_dlpack(alpha),
            *(cutlass.Int32(value) for value in grid),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
    _COMPILED[key](*shape, *(t.data_ptr() for t in tensors), alpha, *grid)
    return True
