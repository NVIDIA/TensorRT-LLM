# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SM107 MXFP8 Q-B with GPT-J RoPE on a persistent TMEM-A kernel (DeepSeek-V4.1's 64-head query): the same E4M3
bytes as ``query_projection``'s K64 Q-B tile; from ``QB_2CTA_MIN_ROWS`` rows a 2-CTA form with the same bytes."""

from __future__ import annotations

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as prims
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.rubin_helpers as sm107_utils
import torch
from cutlass._mlir import ir as _mlir_ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import CtaGroup, OperandSource
from cutlass.cute.runtime import make_fake_stream, make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

DESC_K_SW128 = 0x4000404000010000
L2_EVICT_FIRST = 0x12F0000000000000
L2_EVICT_LAST = 0x14F0000000000000
K_TILES = 10
K_GROUPS = 5
K_TMEM_GROUPS = 4
_QB_N = 32768
_QB_K = 1280


@dsl_user_op
def _ld_g_nc_v4_f32(gaddr: cutlass.Int64, *, loc=None, ip=None):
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
def _load_rope_transposed_v4(
    rope: cute.Tensor, cos_sin: cute.Tensor, safe_row: cutlass.Int32, m_rows: cutlass.Int32
):
    base_addr = cutlass.Int64(cos_sin.iterator.toint())
    chunk_stride = cutlass.Int64(m_rows) * cutlass.Int64(16)
    row_bytes = cutlass.Int64(safe_row) * cutlass.Int64(16)
    for chunk in cutlass.range_constexpr(16):
        v0, v1, v2, v3 = _ld_g_nc_v4_f32(
            base_addr + cutlass.Int64(chunk) * chunk_stride + row_bytes
        )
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


class Sm107QbTmemAKernel:
    """SM107 1-CTA 128x128x64 MXFP8 TMEM-A persistent Q-B kernel with fused GPT-J RoPE."""

    def __init__(
        self,
        cluster_m: int,
        strided_n: bool,
        use_pdl: bool,
        early_ld_mode: int,
        b_evict_first: bool,
    ):
        self.cluster_m = cluster_m
        self.num_b_groups = 8
        self.num_b_stages = self.num_b_groups * 2
        self.num_c_stages = 2
        self.strided_n = strided_n
        self.use_pdl = bool(use_pdl)
        # 2: the TMA warp releases dependents after its last load; 0: the kernel's end
        self.early_ld_mode = int(early_ld_mode) if self.use_pdl else 0
        self.b_evict_first = bool(b_evict_first)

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
        cos_sin: cute.Tensor,
        m_rows: cutlass.Int32,
        m_tiles_total: cutlass.Int32,
        n_splits: cutlass.Int32,
        base_n: cutlass.Int32,
        rem_n: cutlass.Int32,
        a_tail_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        b_smem_layout: cute.ComposedLayout,
        sfb_smem_layout: cute.Layout,
        c_smem_layout: cute.ComposedLayout,
        tCtSFA_layout: cute.Layout,
        tCtSFB_layout: cute.Layout,
        cluster_m: cutlass.Constexpr,
        strided_n: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, bidy, _ = cute.arch.block_idx()
        gdim_x, _, _ = cute.arch.grid_dim()
        cta_rank_in_cluster = cute.arch.block_idx_in_cluster()
        mcast_mask = cutlass.Uint16((1 << cluster_m) - 1)

        fp8 = cutlass.Float8E4M3FN
        sf_dt = cutlass.Float8E8M0FNU

        smem = cutlass.memory.SmemAllocator()
        sA_tail = smem.allocate_tensor(fp8, a_tail_layout.outer, 1024, a_tail_layout.inner)
        sB = smem.allocate_tensor(fp8, b_smem_layout.outer, 1024, b_smem_layout.inner)
        sA_load = sB
        sSFA = smem.allocate_tensor(sf_dt, sfa_layout, 1024)
        sSFB = smem.allocate_tensor(sf_dt, sfb_smem_layout, 1024)
        sC = smem.allocate_tensor(fp8, c_smem_layout.outer, 1024, c_smem_layout.inner)

        n_bg = self.num_b_groups
        mbar_a_full = smem.allocate_array(cutlass.Int64, K_GROUPS)
        mbar_a_rel = smem.allocate_array(cutlass.Int64, K_TMEM_GROUPS)
        mbar_b_full = smem.allocate_array(cutlass.Int64, n_bg)
        mbar_b_empty = smem.allocate_array(cutlass.Int64, n_bg)
        mbar_acc_full = smem.allocate_array(cutlass.Int64, 2)
        mbar_acc_empty = smem.allocate_array(cutlass.Int64, 2)
        mbar_m_done = smem.allocate_array(cutlass.Int64, 1)

        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(K_GROUPS):
                    cute.arch.mbarrier_init(mbar_a_full + i, 1)
                for i in cutlass.range_constexpr(K_TMEM_GROUPS):
                    cute.arch.mbarrier_init(mbar_a_rel + i, cluster_m)
                for i in cutlass.range_constexpr(n_bg):
                    cute.arch.mbarrier_init(mbar_b_full + i, 1)
                    cute.arch.mbarrier_init(mbar_b_empty + i, cluster_m)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(mbar_acc_full + i, 1)
                    cute.arch.mbarrier_init(mbar_acc_empty + i, 1)
                cute.arch.mbarrier_init(mbar_m_done + 0, cluster_m)
        cute.arch.mbarrier_init_fence()

        tmem = cutlass.memory.TmemAllocator(
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=192),
            arch="sm_107",
        )
        tmem.allocate(576)
        cute.arch.sync_threads()
        if cutlass.const_expr(cluster_m > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

        tmem.relinquish_alloc_permit()
        tmem_f32 = tmem.retrieve_ptr(cutlass.Float32)
        tb = tmem_f32.toint()

        n_count = base_n
        n_start = rem_n * (base_n + 1) + (bidy - rem_n) * base_n
        if bidy < rem_n:
            n_count = base_n + 1
            n_start = bidy * (base_n + 1)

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

        b_cl_layout = cute.make_layout((cluster_m,))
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
            cute.size_in_bytes(fp8, cute.slice_(a_tail_layout, (None, None, None, 0)))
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
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_wait()
            cur_iter = bidx
            end_iter = m_tiles_total
            while cur_iter < end_iter:
                m_tile = cur_iter
                n_start_it = n_start
                n_count_it = n_count
                next_iter = cur_iter + gdim_x
                if n_count_it > 0:
                    a_base_g = (b_g + 4) & (n_bg - 1)
                    for kg in cutlass.range_constexpr(K_TMEM_GROUPS):
                        sg = (a_base_g + kg) & (n_bg - 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(mbar_a_full + kg, a_bytes_grp)
                        cute.copy(
                            tma_a,
                            tAgA_load[(None, m_tile, kg * 2, 0)],
                            tAsA_load[(None, sg * 2)],
                            tma_bar_ptr=mbar_a_full + kg,
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, m_tile, kg * 2, 0)],
                            tAsSFA[(None, kg * 2)],
                            tma_bar_ptr=mbar_a_full + kg,
                        )
                        cute.copy(
                            tma_a,
                            tAgA_load[(None, m_tile, kg * 2 + 1, 0)],
                            tAsA_load[(None, sg * 2 + 1)],
                            tma_bar_ptr=mbar_a_full + kg,
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, m_tile, kg * 2 + 1, 0)],
                            tAsSFA[(None, kg * 2 + 1)],
                            tma_bar_ptr=mbar_a_full + kg,
                        )
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar_a_full + 4, a_bytes_grp)
                    cute.copy(
                        tma_a,
                        tAgA_tail[(None, m_tile, 8, 0)],
                        tAsA_tail[(None, 0)],
                        tma_bar_ptr=mbar_a_full + 4,
                    )
                    cute.copy(
                        tma_sfa,
                        tAgSFA[(None, m_tile, 8, 0)],
                        tAsSFA[(None, 8)],
                        tma_bar_ptr=mbar_a_full + 4,
                    )
                    cute.copy(
                        tma_a,
                        tAgA_tail[(None, m_tile, 9, 0)],
                        tAsA_tail[(None, 1)],
                        tma_bar_ptr=mbar_a_full + 4,
                    )
                    cute.copy(
                        tma_sfa,
                        tAgSFA[(None, m_tile, 9, 0)],
                        tAsSFA[(None, 9)],
                        tma_bar_ptr=mbar_a_full + 4,
                    )

                    b_emit = cutlass.Int32(0)
                    _b_kw = (
                        {"cache_policy": cutlass.Int64(L2_EVICT_FIRST)}
                        if self.b_evict_first
                        else {}
                    )
                    for ni in range(n_count_it):
                        nt = (
                            bidy + ni * n_splits
                            if cutlass.const_expr(strided_n)
                            else n_start_it + ni
                        )
                        for kg in cutlass.range_constexpr(K_GROUPS):
                            cute.arch.mbarrier_wait(mbar_b_empty + b_g, b_ph)
                            if (b_emit >= 4) and (b_emit < 8):
                                cute.arch.mbarrier_wait(mbar_a_rel + (b_emit - 4), a_rel_ph)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    mbar_b_full + b_g, b_bytes_grp
                                )
                            if cutlass.const_expr(cluster_m > 1):
                                cute.copy(
                                    tma_b,
                                    tBgB[(None, nt, kg * 2, 0)],
                                    tBsB[(None, b_g * 2)],
                                    tma_bar_ptr=mbar_b_full + b_g,
                                    mcast_mask=mcast_mask,
                                    **_b_kw,
                                )
                                cute.copy(
                                    tma_sfb,
                                    tBgSFB[(None, nt, kg * 2, 0)],
                                    tBsSFB[(None, b_g * 2)],
                                    tma_bar_ptr=mbar_b_full + b_g,
                                    mcast_mask=mcast_mask,
                                    **_b_kw,
                                )
                                cute.copy(
                                    tma_b,
                                    tBgB[(None, nt, kg * 2 + 1, 0)],
                                    tBsB[(None, b_g * 2 + 1)],
                                    tma_bar_ptr=mbar_b_full + b_g,
                                    mcast_mask=mcast_mask,
                                    **_b_kw,
                                )
                                cute.copy(
                                    tma_sfb,
                                    tBgSFB[(None, nt, kg * 2 + 1, 0)],
                                    tBsSFB[(None, b_g * 2 + 1)],
                                    tma_bar_ptr=mbar_b_full + b_g,
                                    mcast_mask=mcast_mask,
                                    **_b_kw,
                                )
                            else:
                                cute.copy(
                                    tma_b,
                                    tBgB[(None, nt, kg * 2, 0)],
                                    tBsB[(None, b_g * 2)],
                                    tma_bar_ptr=mbar_b_full + b_g,
                                    **_b_kw,
                                )
                                cute.copy(
                                    tma_sfb,
                                    tBgSFB[(None, nt, kg * 2, 0)],
                                    tBsSFB[(None, b_g * 2)],
                                    tma_bar_ptr=mbar_b_full + b_g,
                                    **_b_kw,
                                )
                                cute.copy(
                                    tma_b,
                                    tBgB[(None, nt, kg * 2 + 1, 0)],
                                    tBsB[(None, b_g * 2 + 1)],
                                    tma_bar_ptr=mbar_b_full + b_g,
                                    **_b_kw,
                                )
                                cute.copy(
                                    tma_sfb,
                                    tBgSFB[(None, nt, kg * 2 + 1, 0)],
                                    tBsSFB[(None, b_g * 2 + 1)],
                                    tma_bar_ptr=mbar_b_full + b_g,
                                    **_b_kw,
                                )
                            b_emit = b_emit + 1
                            b_g = (b_g + 1) & (n_bg - 1)
                            if b_g == 0:
                                b_ph = b_ph ^ 1

                    a_rel_ph = a_rel_ph ^ 1
                    if next_iter < end_iter:
                        cute.arch.mbarrier_wait(mbar_m_done + 0, m_done_ph)
                        m_done_ph = m_done_ph ^ 1
                cur_iter = next_iter
            if cutlass.const_expr(self.use_pdl and self.early_ld_mode == 2):
                griddepcontrol_launch_dependents()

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

            cur_iter = bidx
            end_iter = m_tiles_total
            while cur_iter < end_iter:
                n_count_it = n_count
                next_iter = cur_iter + gdim_x
                if n_count_it > 0:
                    a_base_g = (b_g + 4) & (n_bg - 1)
                    for kg in cutlass.range_constexpr(K_TMEM_GROUPS):
                        sg = (a_base_g + kg) & (n_bg - 1)
                        cute.arch.mbarrier_wait(mbar_a_full + kg, a_full_ph)
                        for sub_k in cutlass.range_constexpr(2):
                            kt = kg * 2 + sub_k
                            st_idx = sg * 2 + sub_k
                            tCtSFA_k = cute.make_tensor(
                                cute.recast_ptr(tmem_f32 + 512 + kt * 4, dtype=sf_dt), tCtSFA_layout
                            )
                            c_sfa, src_sfa, dst_sfa = _make_s2t_sf_1cta(sSFA, tCtSFA_k)
                            cute.copy(c_sfa, src_sfa[(None, None, None, None, kt)], dst_sfa)
                            desc_base = (
                                ((sB_base + cutlass.Int64(st_idx) * sB_stage_bytes) >> 4) & 0x7FFF
                            ) | cutlass.Int64(DESC_K_SW128)
                            with cute.arch.elect_one():
                                for sub in cutlass.range_constexpr(4):
                                    dst = cutlass.inttoptr(
                                        tb + 256 + kt * 32 + sub * 8, 6, cutlass.Uint32
                                    )
                                    prims.tcgen05_cp(
                                        prims.Tcgen05CpShape.SHAPE_128X256B,
                                        dst,
                                        desc_base + sub * 2,
                                    )
                        with cute.arch.elect_one():
                            if cutlass.const_expr(cluster_m > 1):
                                tcgen05.commit(mbar_a_rel + kg, mcast_mask, CtaGroup.ONE)
                            else:
                                tcgen05.commit(mbar_a_rel + kg, None, CtaGroup.ONE)

                    cute.arch.mbarrier_wait(mbar_a_full + 4, a_full_ph)
                    for sub_k in cutlass.range_constexpr(2):
                        kt = 8 + sub_k
                        tCtSFA_k = cute.make_tensor(
                            cute.recast_ptr(tmem_f32 + 512 + kt * 4, dtype=sf_dt), tCtSFA_layout
                        )
                        c_sfa, src_sfa, dst_sfa = _make_s2t_sf_1cta(sSFA, tCtSFA_k)
                        cute.copy(c_sfa, src_sfa[(None, None, None, None, kt)], dst_sfa)
                    a_full_ph = a_full_ph ^ 1

                    for ni in range(n_count_it):
                        cute.arch.mbarrier_wait(mbar_acc_empty + acc_st, acc_empty_ph)
                        tCtAcc = cute.make_tensor(tmem_f32 + acc_st * 128, acc_l)

                        for kg in cutlass.range_constexpr(K_TMEM_GROUPS):
                            cute.arch.mbarrier_wait(mbar_b_full + b_g, b_ph)
                            for sub_k in cutlass.range_constexpr(2):
                                kt = kg * 2 + sub_k
                                st_idx = b_g * 2 + sub_k
                                tCtSFA_k = cute.make_tensor(
                                    cute.recast_ptr(tmem_f32 + 512 + kt * 4, dtype=sf_dt),
                                    tCtSFA_layout,
                                )
                                tCtSFB_cur = cute.make_tensor(
                                    cute.recast_ptr(tmem_f32 + 552 + sub_k * 4, dtype=sf_dt),
                                    tCtSFB_layout,
                                )
                                c_sfb, src_sfb, dst_sfb = _make_s2t_sf_1cta(sSFB, tCtSFB_cur)
                                cute.copy(c_sfb, src_sfb[(None, None, None, None, st_idx)], dst_sfb)
                                tCtA_k = cute.make_tensor(
                                    cute.recast_ptr(tmem_f32 + 256 + kt * 32, dtype=fp8), a_tmem_l
                                )
                                for kb in cutlass.range_constexpr(2):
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
                            with cute.arch.elect_one():
                                if cutlass.const_expr(cluster_m > 1):
                                    tcgen05.commit(mbar_b_empty + b_g, mcast_mask, CtaGroup.ONE)
                                else:
                                    tcgen05.commit(mbar_b_empty + b_g, None, CtaGroup.ONE)
                            b_g = (b_g + 1) & (n_bg - 1)
                            if b_g == 0:
                                b_ph = b_ph ^ 1

                        cute.arch.mbarrier_wait(mbar_b_full + b_g, b_ph)
                        for sub_k in cutlass.range_constexpr(2):
                            kt = 8 + sub_k
                            st_idx = b_g * 2 + sub_k
                            tCtSFA_k = cute.make_tensor(
                                cute.recast_ptr(tmem_f32 + 512 + kt * 4, dtype=sf_dt), tCtSFA_layout
                            )
                            tCtSFB_cur = cute.make_tensor(
                                cute.recast_ptr(tmem_f32 + 552 + sub_k * 4, dtype=sf_dt),
                                tCtSFB_layout,
                            )
                            c_sfb, src_sfb, dst_sfb = _make_s2t_sf_1cta(sSFB, tCtSFB_cur)
                            cute.copy(c_sfb, src_sfb[(None, None, None, None, st_idx)], dst_sfb)
                            for kb in cutlass.range_constexpr(2):
                                mma_smem.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(
                                    mma_smem,
                                    tCtAcc,
                                    [
                                        tCrA_tail[(None, None, kb, sub_k)],
                                        tCtSFA_k[(None, None, kb)],
                                    ],
                                    [tCrB[(None, None, kb, st_idx)], tCtSFB_cur[(None, None, kb)]],
                                    tCtAcc,
                                )
                        with cute.arch.elect_one():
                            if cutlass.const_expr(cluster_m > 1):
                                tcgen05.commit(mbar_b_empty + b_g, mcast_mask, CtaGroup.ONE)
                            else:
                                tcgen05.commit(mbar_b_empty + b_g, None, CtaGroup.ONE)
                            tcgen05.commit(mbar_acc_full + acc_st, None, CtaGroup.ONE)
                        b_g = (b_g + 1) & (n_bg - 1)
                        if b_g == 0:
                            b_ph = b_ph ^ 1
                        acc_st = acc_st ^ 1
                        if acc_st == 0:
                            acc_empty_ph = acc_empty_ph ^ 1

                    if next_iter < end_iter:
                        with cute.arch.elect_one():
                            if cutlass.const_expr(cluster_m > 1):
                                tcgen05.commit(mbar_m_done + 0, mcast_mask, CtaGroup.ONE)
                            else:
                                tcgen05.commit(mbar_m_done + 0, None, CtaGroup.ONE)
                cur_iter = next_iter

        # WARPS 0..3: EPILOGUE + ONCE-PER-M-BLOCK RoPE
        else:
            epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
            c_pipe = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stages,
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

            acc_st = cutlass.Int32(0)
            acc_full_ph = cutlass.Int32(0)
            c_idx = cutlass.Int32(0)

            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_wait()
            cur_iter = bidx
            end_iter = m_tiles_total
            while cur_iter < end_iter:
                m_tile = cur_iter
                n_start_it = n_start
                n_count_it = n_count
                next_iter = cur_iter + gdim_x
                if n_count_it > 0:
                    row = m_tile * 128 + tidx
                    safe_row = row
                    if row >= m_rows:
                        safe_row = m_rows - 1
                    if row < m_rows:
                        _load_rope_transposed_v4(rope, cos_sin, safe_row, m_rows)

                    for ni in range(n_count_it):
                        nt = (
                            bidy + ni * n_splits
                            if cutlass.const_expr(strided_n)
                            else n_start_it + ni
                        )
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
                            tRS_rQ.store(tRS_rAcc.load().to(cutlass.BFloat16))
                            if ((nt & 3) == 3) and (sub_n == 1):
                                for pair in cutlass.range_constexpr(32):
                                    c = pair
                                    s = pair + 32
                                    packed[pair] = _rope_bf16x2(
                                        packed[pair], rope[c // 4, c % 4], rope[s // 4, s % 4]
                                    )
                            tRS_rC.store(tRS_rQ.load().to(fp8))
                            c_buf = c_idx % self.num_c_stages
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
                cur_iter = next_iter
            c_pipe.producer_tail()

        cute.arch.sync_threads()
        if cutlass.const_expr(cluster_m > 1):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        tmem.free(tmem_f32)

    @cute.jit
    def launch_wrapper(
        self,
        m: cutlass.Int32,
        n: cutlass.Constexpr,
        k: cutlass.Constexpr,
        pA: cute.Pointer,
        pB: cute.Pointer,
        pSFA: cute.Pointer,
        pSFB: cute.Pointer,
        pC: cute.Pointer,
        pRope: cute.Pointer,
        grid_m: cutlass.Int32,
        n_splits: cutlass.Int32,
        base_n: cutlass.Int32,
        rem_n: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        fp8 = cutlass.Float8E4M3FN
        sf_dt = cutlass.Float8E8M0FNU
        tiler = (128, 128, 128)
        mA = cute.make_tensor(pA, cute.make_layout((m, k, 1), stride=(k, 1, 0)))
        mB = cute.make_tensor(pB, cute.make_layout((n, k, 1), stride=(k, 1, 0)))
        mSFA = cute.make_tensor(pSFA, blockscaled_utils.tile_atom_to_shape_SF((m, k, 1), 32))
        mSFB = cute.make_tensor(pSFB, blockscaled_utils.tile_atom_to_shape_SF((n, k, 1), 32))
        mC = cute.make_tensor(pC, cute.make_layout((m, n), stride=(n, 1)))
        rope_table = cute.make_tensor(pRope, cute.make_layout((16, m, 4), stride=(4 * m, 4, 1)))

        mma_tmem = sm107_utils.make_blockscaled_trivial_tiled_mma(
            fp8,
            fp8,
            OperandMajorMode.K,
            OperandMajorMode.K,
            sf_dt,
            32,
            CtaGroup.ONE,
            (128, 128, 64),
            a_source=OperandSource.TMEM,
        )
        mma_smem = sm107_utils.make_blockscaled_trivial_tiled_mma(
            fp8,
            fp8,
            OperandMajorMode.K,
            OperandMajorMode.K,
            sf_dt,
            32,
            CtaGroup.ONE,
            (128, 128, 64),
            a_source=OperandSource.SMEM,
        )
        a_tail_layout = sm100_utils.make_smem_layout_a(mma_smem, tiler, fp8, 2)
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(mma_smem, tiler, 32, K_TILES)
        b_smem_layout = sm100_utils.make_smem_layout_b(mma_smem, tiler, fp8, self.num_b_stages)
        sfb_smem_layout = blockscaled_utils.make_smem_layout_sfb(
            mma_smem, tiler, 32, self.num_b_stages
        )
        c_smem_layout = sm100_utils.make_smem_layout_epi(
            fp8, utils.LayoutEnum.ROW_MAJOR, (128, 64), self.num_c_stages
        )

        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            mma_smem, tiler, 32, cute.slice_(sfa_layout, (None, None, None, 0))
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            mma_smem, tiler, 32, cute.slice_(sfb_smem_layout, (None, None, None, 0))
        )

        a_sl = cute.slice_(a_tail_layout, (None, None, None, 0))
        sfa_sl = cute.slice_(sfa_layout, (None, None, None, 0))
        b_sl = cute.slice_(b_smem_layout, (None, None, None, 0))
        sfb_sl = cute.slice_(sfb_smem_layout, (None, None, None, 0))
        c_sl = cute.slice_(c_smem_layout, (None, None, 0))

        cl1 = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma_smem.thr_id.shape,))
        clM = cute.tiled_divide(cute.make_layout((self.cluster_m, 1, 1)), (mma_smem.thr_id.shape,))
        b_op = (
            cpasync.CopyBulkTensorTileG2SMulticastOp(CtaGroup.ONE)
            if self.cluster_m > 1
            else cpasync.CopyBulkTensorTileG2SOp(CtaGroup.ONE)
        )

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

        m_tiles_total = (m + 127) // 128

        _launch_kw = {"use_pdl": True} if self.use_pdl else {}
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
            rope_table,
            m,
            m_tiles_total,
            n_splits,
            base_n,
            rem_n,
            a_tail_layout,
            sfa_layout,
            b_smem_layout,
            sfb_smem_layout,
            c_smem_layout,
            tCtSFA_layout,
            tCtSFB_layout,
            self.cluster_m,
            self.strided_n,
        ).launch(
            grid=(grid_m, n_splits, 1),
            block=(192, 1, 1),
            cluster=(self.cluster_m, 1, 1),
            stream=stream,
            **_launch_kw,
        )


Sm107QbTmemAKernel.kernel.set_name_prefix(
    Sm107QbTmemAKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@dsl_user_op
def _tcgen05_cp_2cta_128x256b(
    tmem_addr: cutlass.Int32, s_desc: cutlass.Int64, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(tmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(s_desc).ir_value(loc=loc, ip=ip),
        ],
        "tcgen05.cp.cta_group::2.128x256b [$0], $1;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_arrive_cluster_relaxed(mbar_ptr, dst_rank: cutlass.Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(mbar_ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int32(dst_rank).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u32 m_addr; mapa.shared::cluster.u32 m_addr, $0, $1; "
        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [m_addr], 1; }",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _make_s2t_sf_2cta(sSF, tSF):
    sf_dt = cutlass.Float8E8M0FNU
    tCs = cute.filter_zeros(sSF)
    tCt = cute.filter_zeros(tSF)
    atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(CtaGroup.TWO), sf_dt)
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


class Sm107Qb2CtaTmemAKernel:
    """2-CTA 256x128x64 form of ``Sm107QbTmemAKernel`` for prefill rows: each CTA streams half of every B tile, with
    the 1-CTA kernel's K order and epilogue (bitwise its output)."""

    def __init__(self):
        self.num_b_groups = 8
        self.num_b_stages = self.num_b_groups * 2
        self.num_c_stages = 4

    @cute.kernel
    def kernel(
        self,
        mma_tmem: cute.TiledMma,
        mma_smem: cute.TiledMma,
        mma_sfb: cute.TiledMma,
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
        cos_sin: cute.Tensor,
        m_rows: cutlass.Int32,
        m_tiles_total: cutlass.Int32,
        a_load_layout: cute.ComposedLayout,
        a_tail_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        b_smem_layout: cute.ComposedLayout,
        sfb_smem_layout: cute.Layout,
        c_smem_layout: cute.ComposedLayout,
        tCtSFA_layout: cute.Layout,
        tCtSFB_layout: cute.Layout,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        gdim_x, _, _ = cute.arch.grid_dim()
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        is_leader = cta_rank == 0
        mcast_mask = cutlass.Uint16(3)
        block_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank)
        block_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(cta_rank)

        fp8 = cutlass.Float8E4M3FN
        sf_dt = cutlass.Float8E8M0FNU

        smem = cutlass.memory.SmemAllocator()
        sA_load = smem.allocate_tensor(
            fp8, a_load_layout.outer, 1024, a_load_layout.inner
        )  # 4 x 16 KiB = 64 KiB
        sA_tail = smem.allocate_tensor(
            fp8, a_tail_layout.outer, 1024, a_tail_layout.inner
        )  # 2 x 16 KiB = 32 KiB
        sB = smem.allocate_tensor(
            fp8, b_smem_layout.outer, 1024, b_smem_layout.inner
        )  # 16 x 8 KiB = 128 KiB
        sSFA = smem.allocate_tensor(sf_dt, sfa_layout, 1024)  # 5 KiB
        sSFB = smem.allocate_tensor(sf_dt, sfb_smem_layout, 1024)  # 8 KiB
        sC = smem.allocate_tensor(
            fp8, c_smem_layout.outer, 1024, c_smem_layout.inner
        )  # 4 x 8 KiB = 32 KiB

        n_bg = self.num_b_groups
        # Use CUTLASS PipelineTmaUmma for rock-solid CtaGroup.TWO TMA -> UMMA synchronization!
        a_mbar_storage = smem.allocate_array(
            cutlass.Int64, 2 * 2
        )  # 2 stages (full + empty) for sA_load
        a_tail_mbar_storage = smem.allocate_array(
            cutlass.Int64, 1 * 2
        )  # 1 stage (full + empty) for sA_tail
        b_mbar_storage = smem.allocate_array(
            cutlass.Int64, n_bg * 2
        )  # n_bg stages (full + empty) for sB+sSFB
        mbar_acc_full = smem.allocate_array(cutlass.Int64, 2)
        mbar_acc_empty = smem.allocate_array(cutlass.Int64, 2)

        a_bytes_grp = (
            2
            * 2
            * (
                cute.size_in_bytes(fp8, cute.slice_(a_tail_layout, (None, None, None, 0)))
                + cute.size_in_bytes(sf_dt, cute.slice_(sfa_layout, (None, None, None, 0)))
            )
        )
        b_bytes_grp = (
            2
            * 2
            * (
                cute.size_in_bytes(fp8, cute.slice_(b_smem_layout, (None, None, None, 0)))
                + cute.size_in_bytes(sf_dt, cute.slice_(sfb_smem_layout, (None, None, None, 0)))
            )
        )

        prod_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        cons_grp = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        a_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=a_mbar_storage,
            num_stages=2,
            producer_group=prod_grp,
            consumer_group=cons_grp,
            tx_count=a_bytes_grp,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        a_tail_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=a_tail_mbar_storage,
            num_stages=1,
            producer_group=prod_grp,
            consumer_group=cons_grp,
            tx_count=a_bytes_grp,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        b_pipe = pipeline.PipelineTmaUmma.create(
            barrier_storage=b_mbar_storage,
            num_stages=n_bg,
            producer_group=prod_grp,
            consumer_group=cons_grp,
            tx_count=b_bytes_grp,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(mbar_acc_full + i, 1)
                    cute.arch.mbarrier_init(mbar_acc_empty + i, 256)
        cute.arch.mbarrier_init_fence()

        tmem = cutlass.memory.TmemAllocator(
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=192),
            arch="sm_107",
            is_two_cta=True,
        )
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
        tmem.allocate(576)
        cute.arch.sync_threads()
        tmem.relinquish_alloc_permit()
        tmem_f32 = tmem.retrieve_ptr(cutlass.Float32)
        tb = tmem_f32.toint()

        # flat persistent over every 2-CTA cluster that fits
        cl_id = bidx // 2
        n_cl = gdim_x // 2
        # an odd tile count pairs its last tile with an empty one (the epilogue reads no RoPE row for it)
        m_pairs = (m_tiles_total + 1) // 2
        total_tiles = m_pairs * 256
        base_t = total_tiles // n_cl
        rem_t = total_tiles - base_t * n_cl
        t_start = cutlass.Int32(0)
        t_end = cutlass.Int32(0)
        if cl_id < rem_t:
            t_start = cl_id * (base_t + 1)
            t_end = t_start + base_t + 1
        else:
            t_start = rem_t * (base_t + 1) + (cl_id - rem_t) * base_t
            t_end = t_start + base_t

        gA = cute.local_tile(mA, (256, 128), (None, None, None))
        gB = cute.local_tile(mB, (128, 128), (None, None, None))
        gSFA = cute.local_tile(mSFA, (256, 128), (None, None, None))
        gSFB = cute.local_tile(mSFB, (128, 128), (None, None, None))

        thr_smem = mma_smem.get_slice(cta_rank)
        thr_sfb = mma_sfb.get_slice(0)
        tCgA = thr_smem.partition_A(gA)
        tCgB = thr_smem.partition_B(gB)
        tCgSFA = thr_smem.partition_A(gSFA)
        tCgSFB = thr_sfb.partition_B(gSFB)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )

        tAsA_load, tAgA_load = cpasync.tma_partition(
            tma_a,
            block_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA_load, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tAsA_tail, tAgA_tail = cpasync.tma_partition(
            tma_a,
            block_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA_tail, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_sfa,
            block_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)

        tBsB, tBgB = cpasync.tma_partition(
            tma_b,
            block_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_sfb,
            block_coord_sfb_vmnk[1],
            sfb_cta_layout,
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

        # WARP 5: TMA PRODUCER (BOTH CTAs — exact CUTLASS PipelineTmaUmma protocol!)
        if warp == 5:
            a_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
            at_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
            b_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, n_bg)
            _b_kw = {"cache_policy": cutlass.Int64(L2_EVICT_LAST)}

            cur_iter = t_start
            while cur_iter < t_end:
                m_pair = cur_iter // 256
                n_start_it = cur_iter - m_pair * 256
                n_count_it = 256 - n_start_it
                if t_end - cur_iter < n_count_it:
                    n_count_it = t_end - cur_iter
                next_iter = cur_iter + n_count_it
                if n_count_it > 0:
                    # Wait for previous M-pair's tail (and sSFA) to finish before loading new A/SFA!
                    a_tail_pipe.producer_acquire(at_prod)
                    # Load A K[0..7] into 2-slot sA_load ring
                    for kg in cutlass.range_constexpr(K_TMEM_GROUPS):
                        a_pipe.producer_acquire(a_prod)
                        mbar_a = a_pipe.producer_get_barrier(a_prod)
                        sl = a_prod.index
                        cute.copy(
                            tma_a,
                            tAgA_load[(None, m_pair, kg * 2, 0)],
                            tAsA_load[(None, sl * 2)],
                            tma_bar_ptr=mbar_a,
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, m_pair, kg * 2, 0)],
                            tAsSFA[(None, kg * 2)],
                            tma_bar_ptr=mbar_a,
                        )
                        cute.copy(
                            tma_a,
                            tAgA_load[(None, m_pair, kg * 2 + 1, 0)],
                            tAsA_load[(None, sl * 2 + 1)],
                            tma_bar_ptr=mbar_a,
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, m_pair, kg * 2 + 1, 0)],
                            tAsSFA[(None, kg * 2 + 1)],
                            tma_bar_ptr=mbar_a,
                        )
                        a_prod.advance()

                    # Load A tail K[8..9] into sA_tail
                    mbar_at = a_tail_pipe.producer_get_barrier(at_prod)
                    cute.copy(
                        tma_a,
                        tAgA_tail[(None, m_pair, 8, 0)],
                        tAsA_tail[(None, 0)],
                        tma_bar_ptr=mbar_at,
                    )
                    cute.copy(
                        tma_sfa,
                        tAgSFA[(None, m_pair, 8, 0)],
                        tAsSFA[(None, 8)],
                        tma_bar_ptr=mbar_at,
                    )
                    cute.copy(
                        tma_a,
                        tAgA_tail[(None, m_pair, 9, 0)],
                        tAsA_tail[(None, 1)],
                        tma_bar_ptr=mbar_at,
                    )
                    cute.copy(
                        tma_sfa,
                        tAgSFA[(None, m_pair, 9, 0)],
                        tAsSFA[(None, 9)],
                        tma_bar_ptr=mbar_at,
                    )
                    at_prod.advance()

                    # Stream B (half per CTA, NO multicast!) + SFB (both CTAs load half & mcast to both!)
                    for ni in range(n_count_it):
                        nt = n_start_it + ni
                        for kg in cutlass.range_constexpr(K_GROUPS):
                            b_pipe.producer_acquire(b_prod)
                            mbar_b = b_pipe.producer_get_barrier(b_prod)
                            bg = b_prod.index
                            cute.copy(
                                tma_b,
                                tBgB[(None, nt, kg * 2, 0)],
                                tBsB[(None, bg * 2)],
                                tma_bar_ptr=mbar_b,
                                **_b_kw,
                            )
                            cute.copy(
                                tma_b,
                                tBgB[(None, nt, kg * 2 + 1, 0)],
                                tBsB[(None, bg * 2 + 1)],
                                tma_bar_ptr=mbar_b,
                                **_b_kw,
                            )
                            cute.copy(
                                tma_sfb,
                                tBgSFB[(None, nt, kg * 2, 0)],
                                tBsSFB[(None, bg * 2)],
                                tma_bar_ptr=mbar_b,
                                mcast_mask=mcast_mask,
                                **_b_kw,
                            )
                            cute.copy(
                                tma_sfb,
                                tBgSFB[(None, nt, kg * 2 + 1, 0)],
                                tBsSFB[(None, bg * 2 + 1)],
                                tma_bar_ptr=mbar_b,
                                mcast_mask=mcast_mask,
                                **_b_kw,
                            )
                            b_prod.advance()
                cur_iter = next_iter
            a_pipe.producer_tail(a_prod)
            a_tail_pipe.producer_tail(at_prod)
            b_pipe.producer_tail(b_prod)

        # WARP 4: MMA WARP (LEADER CTA 0 ONLY!)
        elif warp == 4:
            if is_leader:
                acc_l = mma_tmem.make_fragment_C(mma_tmem.partition_shape_C((256, 128))).layout
                a_tmem_l = mma_tmem.make_fragment_A(mma_tmem.partition_shape_A((256, 128))).layout
                tCrA_tail = mma_smem.make_fragment_A(sA_tail)
                tCrB = mma_tmem.make_fragment_B(sB)

                a_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
                at_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                b_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, n_bg)
                acc_st = cutlass.Int32(0)
                acc_empty_ph = cutlass.Int32(1)

                sA_base = cutlass.Int64(sA_load.iterator.toint())
                sA_stage_bytes = cutlass.Int64(
                    cute.size_in_bytes(fp8, cute.slice_(a_load_layout, (None, None, None, 0)))
                )

                cur_iter = t_start
                while cur_iter < t_end:
                    m_pair = cur_iter // 256
                    n_off_it = cur_iter - m_pair * 256
                    n_count_it = 256 - n_off_it
                    if t_end - cur_iter < n_count_it:
                        n_count_it = t_end - cur_iter
                    next_iter = cur_iter + n_count_it
                    if n_count_it > 0:
                        for kg in cutlass.range_constexpr(K_TMEM_GROUPS):
                            a_pipe.consumer_wait(a_cons)
                            sl = a_cons.index
                            for sub_k in cutlass.range_constexpr(2):
                                kt = kg * 2 + sub_k
                                st_idx = sl * 2 + sub_k
                                tCtSFA_k = cute.make_tensor(
                                    cute.recast_ptr(tmem_f32 + 512 + kt * 4, dtype=sf_dt),
                                    tCtSFA_layout,
                                )
                                c_sfa, src_sfa, dst_sfa = _make_s2t_sf_2cta(sSFA, tCtSFA_k)
                                cute.copy(c_sfa, src_sfa[(None, None, None, None, kt)], dst_sfa)
                                desc_base = (
                                    ((sA_base + cutlass.Int64(st_idx) * sA_stage_bytes) >> 4)
                                    & 0x7FFF
                                ) | cutlass.Int64(DESC_K_SW128)
                                with cute.arch.elect_one():
                                    for sub in cutlass.range_constexpr(4):
                                        _tcgen05_cp_2cta_128x256b(
                                            tb + 256 + kt * 32 + sub * 8, desc_base + sub * 2
                                        )
                            a_pipe.consumer_release(a_cons)
                            a_cons.advance()

                        a_tail_pipe.consumer_wait(at_cons)
                        for sub_k in cutlass.range_constexpr(2):
                            kt = 8 + sub_k
                            tCtSFA_k = cute.make_tensor(
                                cute.recast_ptr(tmem_f32 + 512 + kt * 4, dtype=sf_dt), tCtSFA_layout
                            )
                            c_sfa, src_sfa, dst_sfa = _make_s2t_sf_2cta(sSFA, tCtSFA_k)
                            cute.copy(c_sfa, src_sfa[(None, None, None, None, kt)], dst_sfa)

                        for ni in range(n_count_it):
                            cute.arch.mbarrier_wait(mbar_acc_empty + acc_st, acc_empty_ph)
                            tCtAcc = cute.make_tensor(tmem_f32 + acc_st * 128, acc_l)
                            for kg in cutlass.range_constexpr(K_TMEM_GROUPS):
                                b_pipe.consumer_wait(b_cons)
                                bg = b_cons.index
                                for sub_k in cutlass.range_constexpr(2):
                                    kt = kg * 2 + sub_k
                                    st_idx = bg * 2 + sub_k
                                    tCtSFA_k = cute.make_tensor(
                                        cute.recast_ptr(tmem_f32 + 512 + kt * 4, dtype=sf_dt),
                                        tCtSFA_layout,
                                    )
                                    tCtSFB_cur = cute.make_tensor(
                                        cute.recast_ptr(tmem_f32 + 552 + sub_k * 4, dtype=sf_dt),
                                        tCtSFB_layout,
                                    )
                                    c_sfb, src_sfb, dst_sfb = _make_s2t_sf_2cta(sSFB, tCtSFB_cur)
                                    cute.copy(
                                        c_sfb, src_sfb[(None, None, None, None, st_idx)], dst_sfb
                                    )
                                    tCtA_k = cute.make_tensor(
                                        cute.recast_ptr(tmem_f32 + 256 + kt * 32, dtype=fp8),
                                        a_tmem_l,
                                    )
                                    for kb in cutlass.range_constexpr(2):
                                        mma_tmem.set(
                                            tcgen05.Field.ACCUMULATE, (kt != 0) or (kb != 0)
                                        )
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
                                b_pipe.consumer_release(b_cons)
                                b_cons.advance()

                            b_pipe.consumer_wait(b_cons)
                            bg = b_cons.index
                            for sub_k in cutlass.range_constexpr(2):
                                kt = 8 + sub_k
                                st_idx = bg * 2 + sub_k
                                tCtSFA_k = cute.make_tensor(
                                    cute.recast_ptr(tmem_f32 + 512 + kt * 4, dtype=sf_dt),
                                    tCtSFA_layout,
                                )
                                tCtSFB_cur = cute.make_tensor(
                                    cute.recast_ptr(tmem_f32 + 552 + sub_k * 4, dtype=sf_dt),
                                    tCtSFB_layout,
                                )
                                c_sfb, src_sfb, dst_sfb = _make_s2t_sf_2cta(sSFB, tCtSFB_cur)
                                cute.copy(c_sfb, src_sfb[(None, None, None, None, st_idx)], dst_sfb)
                                for kb in cutlass.range_constexpr(2):
                                    mma_smem.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(
                                        mma_smem,
                                        tCtAcc,
                                        [
                                            tCrA_tail[(None, None, kb, sub_k)],
                                            tCtSFA_k[(None, None, kb)],
                                        ],
                                        [
                                            tCrB[(None, None, kb, st_idx)],
                                            tCtSFB_cur[(None, None, kb)],
                                        ],
                                        tCtAcc,
                                    )
                            b_pipe.consumer_release(b_cons)
                            b_cons.advance()
                            with cute.arch.elect_one():
                                tcgen05.commit(mbar_acc_full + acc_st, mcast_mask, CtaGroup.TWO)
                            acc_st = acc_st ^ 1
                            if acc_st == 0:
                                acc_empty_ph = acc_empty_ph ^ 1

                        # Release sA_tail + sSFA for the next M-pair!
                        a_tail_pipe.consumer_release(at_cons)
                        at_cons.advance()
                    cur_iter = next_iter

        # WARPS 0..3: UNBLOCKED EPILOGUE (BOTH CTAs!)
        else:
            epi_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=128)
            c_pipe = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stages,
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

            acc_st = cutlass.Int32(0)
            acc_full_ph = cutlass.Int32(0)
            c_idx = cutlass.Int32(0)

            cur_iter = t_start
            while cur_iter < t_end:
                m_pair = cur_iter // 256
                m_tile = m_pair * 2 + cta_rank
                n_start_it = cur_iter - m_pair * 256
                n_count_it = 256 - n_start_it
                if t_end - cur_iter < n_count_it:
                    n_count_it = t_end - cur_iter
                next_iter = cur_iter + n_count_it
                if n_count_it > 0:
                    row = m_tile * 128 + tidx
                    safe_row = row
                    if row >= m_rows:
                        safe_row = m_rows - 1
                    if row < m_rows:
                        _load_rope_transposed_v4(rope, cos_sin, safe_row, m_rows)

                    for ni in range(n_count_it):
                        nt = n_start_it + ni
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
                                _mbar_arrive_cluster_relaxed(
                                    mbar_acc_empty + acc_st, cutlass.Int32(0)
                                )
                            tRS_rQ.store(tRS_rAcc.load().to(cutlass.BFloat16))
                            if ((nt & 3) == 3) and (sub_n == 1):
                                for pair in cutlass.range_constexpr(32):
                                    c = pair
                                    s = pair + 32
                                    packed[pair] = _rope_bf16x2(
                                        packed[pair], rope[c // 4, c % 4], rope[s // 4, s % 4]
                                    )
                            tRS_rC.store(tRS_rQ.load().to(fp8))
                            c_buf = c_idx % self.num_c_stages
                            if c_idx >= self.num_c_stages:
                                if warp == 0:
                                    c_pipe.producer_acquire()
                                epi_bar.arrive_and_wait()
                            cute.copy(tiled_r2s, tRS_rC, tRS_sC[(None, None, None, c_buf)])
                            cute.arch.fence_proxy("async.shared", space="cta")
                            epi_bar.arrive_and_wait()
                            if warp == 0:
                                cute.copy(
                                    tma_c,
                                    bSG_sC[(None, c_buf)],
                                    bSG_gC[(None, m_tile, nt * 2 + sub_n)],
                                    cache_policy=cutlass.Int64(L2_EVICT_FIRST),
                                )
                                c_pipe.producer_commit()
                            c_idx = c_idx + 1
                        acc_st = acc_st ^ 1
                        if acc_st == 0:
                            acc_full_ph = acc_full_ph ^ 1
                cur_iter = next_iter
            c_pipe.producer_tail()

        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
        tmem.free(tmem_f32)

    @cute.jit
    def launch_wrapper(
        self,
        m: cutlass.Int32,
        n: cutlass.Constexpr,
        k: cutlass.Constexpr,
        pA: cute.Pointer,
        pB: cute.Pointer,
        pSFA: cute.Pointer,
        pSFB: cute.Pointer,
        pC: cute.Pointer,
        pRope: cute.Pointer,
        grid_m: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        fp8 = cutlass.Float8E4M3FN
        sf_dt = cutlass.Float8E8M0FNU
        tiler = (256, 128, 128)
        tiler_sfb = (128, 128, 128)
        mA = cute.make_tensor(pA, cute.make_layout((m, k, 1), stride=(k, 1, 0)))
        mB = cute.make_tensor(pB, cute.make_layout((n, k, 1), stride=(k, 1, 0)))
        mSFA = cute.make_tensor(pSFA, blockscaled_utils.tile_atom_to_shape_SF((m, k, 1), 32))
        mSFB = cute.make_tensor(pSFB, blockscaled_utils.tile_atom_to_shape_SF((n, k, 1), 32))
        mC = cute.make_tensor(pC, cute.make_layout((m, n), stride=(n, 1)))
        rope_table = cute.make_tensor(pRope, cute.make_layout((16, m, 4), stride=(4 * m, 4, 1)))

        mma_tmem = sm107_utils.make_blockscaled_trivial_tiled_mma(
            fp8,
            fp8,
            OperandMajorMode.K,
            OperandMajorMode.K,
            sf_dt,
            32,
            CtaGroup.TWO,
            (256, 128, 64),
            a_source=OperandSource.TMEM,
        )
        mma_smem = sm107_utils.make_blockscaled_trivial_tiled_mma(
            fp8,
            fp8,
            OperandMajorMode.K,
            OperandMajorMode.K,
            sf_dt,
            32,
            CtaGroup.TWO,
            (256, 128, 64),
            a_source=OperandSource.SMEM,
        )
        mma_sfb = sm107_utils.make_blockscaled_trivial_tiled_mma(
            fp8,
            fp8,
            OperandMajorMode.K,
            OperandMajorMode.K,
            sf_dt,
            32,
            CtaGroup.ONE,
            (128, 128, 64),
            a_source=OperandSource.SMEM,
        )

        a_load_layout = sm100_utils.make_smem_layout_a(mma_smem, tiler, fp8, 4)
        a_tail_layout = sm100_utils.make_smem_layout_a(mma_smem, tiler, fp8, 2)
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(mma_smem, tiler, 32, K_TILES)
        b_smem_layout = sm100_utils.make_smem_layout_b(mma_smem, tiler, fp8, self.num_b_stages)
        # Match dense_blockscaled_gemm_persistent.py: sfb_smem_layout uses mma_smem & tiler!
        sfb_smem_layout = blockscaled_utils.make_smem_layout_sfb(
            mma_smem, tiler, 32, self.num_b_stages
        )
        c_smem_layout = sm100_utils.make_smem_layout_epi(
            fp8, utils.LayoutEnum.ROW_MAJOR, (128, 64), self.num_c_stages
        )

        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            mma_smem, tiler, 32, cute.slice_(sfa_layout, (None, None, None, 0))
        )
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            mma_smem, tiler, 32, cute.slice_(sfb_smem_layout, (None, None, None, 0))
        )

        cl_vmnk = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma_smem.thr_id.shape,))
        cl_sfb = cute.tiled_divide(cute.make_layout((2, 1, 1)), (mma_sfb.thr_id.shape,))

        a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), mma_smem.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((2, 1), mma_smem.thr_id)
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB((2, 1), mma_smem.thr_id)

        tma_a, tma_mA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            mA,
            cute.slice_(a_tail_layout, (None, None, None, 0)),
            tiler,
            mma_smem,
            cl_vmnk.shape,
        )
        tma_sfa, tma_mSFA = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            mSFA,
            cute.slice_(sfa_layout, (None, None, None, 0)),
            tiler,
            mma_smem,
            cl_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_b, tma_mB = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            mB,
            cute.slice_(b_smem_layout, (None, None, None, 0)),
            tiler,
            mma_smem,
            cl_vmnk.shape,
        )
        tma_sfb, tma_mSFB = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            mSFB,
            cute.slice_(sfb_smem_layout, (None, None, None, 0)),
            tiler_sfb,
            mma_sfb,
            cl_sfb.shape,
            internal_type=cutlass.Int16,
        )
        tma_c, tma_mC = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            mC,
            cute.slice_(c_smem_layout, (None, None, 0)),
            (128, 64),
        )

        m_tiles_total = (m + 127) // 128
        self.kernel(
            mma_tmem,
            mma_smem,
            mma_sfb,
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
            rope_table,
            m,
            m_tiles_total,
            a_load_layout,
            a_tail_layout,
            sfa_layout,
            b_smem_layout,
            sfb_smem_layout,
            c_smem_layout,
            tCtSFA_layout,
            tCtSFB_layout,
            cl_vmnk,
            cl_sfb,
        ).launch(grid=(grid_m, 1, 1), block=(192, 1, 1), cluster=(2, 1, 1), stream=stream)


Sm107Qb2CtaTmemAKernel.kernel.set_name_prefix(
    Sm107Qb2CtaTmemAKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# Compiled kernels, by (device, cluster_m, strided_n, use_pdl, early_ld_mode, b_evict_first).
_COMPILED: dict[tuple[int, int, bool, bool, int, bool], object] = {}
# The 2-CTA kernel, by device.
_COMPILED_2CTA: dict[int, object] = {}
# Rows from which the 2-CTA 256x128x64 kernel runs (the 1-CTA kernel's bytes).
QB_2CTA_MIN_ROWS = 4096


@cache
def _max_active_clusters_for_cm(device_idx: int, cm: int) -> int:
    _ = device_idx  # one value per device (the cache key)
    return cutlass.utils.HardwareInfo().get_max_active_clusters(cm)


def select_qb_tmem_a_grid(m: int, device_idx: int) -> tuple[int, int, int, bool]:
    """``(cluster_m, grid_m, n_splits, strided_n)`` of an ``m``-row launch within the device's cluster caps."""
    m_tiles = (m + 127) // 128
    n_tiles = _QB_N // 128  # 256

    if m_tiles == 12:
        cm = 4
        max_cl = _max_active_clusters_for_cm(device_idx, cm)
        gm = 12
        ns = min(12, max(1, (max_cl * cm) // gm))
        return cm, gm, ns, False

    cm = 2 if (m_tiles % 2 == 0) else 1
    max_cl = _max_active_clusters_for_cm(device_idx, cm)
    max_ctas = max_cl * cm
    gm = max(cm, min(m_tiles, (max_ctas // cm) * cm))
    ns = max(1, min(128, min(n_tiles, max_ctas // gm)))
    return cm, gm, ns, (m_tiles == 8)


def qb_2cta_applies(m: int, use_pdl: bool = False, b_evict_first: bool = False) -> bool:
    """Whether ``run_qb_tmem_a_sm107`` routes ``m`` rows to the 2-CTA kernel: from ``QB_2CTA_MIN_ROWS`` rows, unless
    a 1-CTA-only form (PDL, B evict-first) was asked for."""
    return m >= QB_2CTA_MIN_ROWS and not use_pdl and not b_evict_first


def select_qb_2cta_grid(m: int, device_idx: int) -> int:
    """CTAs of the 2-CTA kernel's flat persistent grid: every 2-CTA cluster that fits, at most one per 256x128 tile
    (an odd tile count's last pair is half empty)."""
    m_tiles = (m + 127) // 128
    max_cl = _max_active_clusters_for_cm(device_idx, 2)
    return 2 * max(1, min(max_cl, ((m_tiles + 1) // 2) * (_QB_N // 128)))


def _launch_form(m: int, device_idx: int, use_pdl: bool, early_ld_mode: int, b_evict_first: bool):
    """``(key, grid_m, n_splits)`` of an ``m``-row launch: the compiled-kernel key and the runtime grid."""
    cm, grid_m, n_splits, strided_n = select_qb_tmem_a_grid(m, device_idx)
    eff_pdl = bool(use_pdl)
    key = (
        device_idx,
        cm,
        strided_n,
        eff_pdl,
        int(early_ld_mode) if eff_pdl else 0,
        bool(b_evict_first),
    )
    return key, grid_m, n_splits


def qb_tmem_a_sm107_compiled(
    m: int,
    device_idx: int,
    *,
    use_pdl: bool = False,
    early_ld_mode: int = 0,
    b_evict_first: bool = False,
) -> bool:
    """Whether the kernel ``run_qb_tmem_a_sm107`` launches for ``m`` rows is compiled: a graph capture cannot
    compile."""
    if qb_2cta_applies(m, use_pdl, b_evict_first):
        return device_idx in _COMPILED_2CTA
    key, _, _ = _launch_form(m, device_idx, use_pdl, early_ld_mode, b_evict_first)
    return key in _COMPILED


def run_qb_tmem_a_sm107(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    rope_rows: torch.Tensor,
    quant_q: torch.Tensor,
    *,
    use_pdl: bool = False,
    early_ld_mode: int = 0,
    b_evict_first: bool = False,
) -> bool:
    """Launch the Q-B kernel: ``quant_q[:M]`` = the unit-scale E4M3 RoPE'd ``activation @ weight.T``; False (nothing
    launched) inside a capture before compilation. Routes by rows (``qb_2cta_applies``)."""
    m = activation.shape[0]
    dev_idx = activation.device.index
    if qb_2cta_applies(m, use_pdl, b_evict_first):
        return _run_qb_2cta_tmem_a(
            activation, activation_scale, weight, weight_scale, rope_rows, quant_q
        )
    key, grid_m, n_splits = _launch_form(m, dev_idx, use_pdl, early_ld_mode, b_evict_first)
    if key not in _COMPILED:
        if torch.cuda.is_current_stream_capturing():
            return False
        _, cm, strided_n, eff_pdl, eff_eld, eff_ev = key
        kern = Sm107QbTmemAKernel(
            cluster_m=cm,
            strided_n=strided_n,
            use_pdl=eff_pdl,
            early_ld_mode=eff_eld,
            b_evict_first=eff_ev,
        )
        _COMPILED[key] = cute.compile(
            kern.launch_wrapper,
            cutlass.Int32(m),
            _QB_N,
            _QB_K,
            make_ptr(
                cutlass.Float8E4M3FN,
                activation.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float8E4M3FN, weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.Float8E8M0FNU,
                activation_scale.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float8E8M0FNU,
                weight_scale.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float8E4M3FN, quant_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.Float32, rope_rows.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            cutlass.Int32(grid_m),
            cutlass.Int32(n_splits),
            cutlass.Int32((_QB_N // 128) // n_splits),
            cutlass.Int32((_QB_N // 128) % n_splits),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--opt-level 2 --enable-tvm-ffi",
        )

    n_tiles = _QB_N // 128
    base_n = n_tiles // n_splits
    rem_n = n_tiles - base_n * n_splits
    stream = cuda.CUstream(torch.cuda.current_stream(activation.device).cuda_stream)
    _COMPILED[key](
        m,
        activation.data_ptr(),
        weight.data_ptr(),
        activation_scale.data_ptr(),
        weight_scale.data_ptr(),
        quant_q.data_ptr(),
        rope_rows.data_ptr(),
        grid_m,
        n_splits,
        base_n,
        rem_n,
        stream,
    )
    return True


def _run_qb_2cta_tmem_a(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    rope_rows: torch.Tensor,
    quant_q: torch.Tensor,
) -> bool:
    """Compile (outside graph capture) and launch ``Sm107Qb2CtaTmemAKernel`` on the current stream."""
    m = activation.shape[0]
    dev_idx = activation.device.index
    grid_m = select_qb_2cta_grid(m, dev_idx)
    key = dev_idx
    if key not in _COMPILED_2CTA:
        if torch.cuda.is_current_stream_capturing():
            return False
        kern = Sm107Qb2CtaTmemAKernel()
        _COMPILED_2CTA[key] = cute.compile(
            kern.launch_wrapper,
            cutlass.Int32(m),
            _QB_N,
            _QB_K,
            make_ptr(
                cutlass.Float8E4M3FN,
                activation.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float8E4M3FN, weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.Float8E8M0FNU,
                activation_scale.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float8E8M0FNU,
                weight_scale.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16,
            ),
            make_ptr(
                cutlass.Float8E4M3FN, quant_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.Float32, rope_rows.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            cutlass.Int32(grid_m),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        from tensorrt_llm.logger import logger

        logger.info_once(
            f"CSA2 Q-B [{_QB_N}, {_QB_K}]: SM107 2-CTA 256x128x64 TMEM-A kernel from {QB_2CTA_MIN_ROWS} rows "
            f"(first {m} rows, {grid_m} CTAs)",
            key=("csa2_qb_2cta_tmem_a", dev_idx),
        )
    stream = cuda.CUstream(torch.cuda.current_stream(activation.device).cuda_stream)
    _COMPILED_2CTA[key](
        m,
        activation.data_ptr(),
        weight.data_ptr(),
        activation_scale.data_ptr(),
        weight_scale.data_ptr(),
        quant_q.data_ptr(),
        rope_rows.data_ptr(),
        grid_m,
        stream,
    )
    return True
