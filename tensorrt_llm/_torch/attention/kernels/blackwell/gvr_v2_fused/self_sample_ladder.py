# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused authentic GVR V2 P1+P2 Self-Sampling & Triple-Target Threshold Ladder kernel.

512-thread / 256-TMEM-col / 2-CTAs-per-SM single-wave SM100 kernel (296 CTAs/wave on B200!):
- All 512 threads cooperatively gather 16 strided 128-key K-tiles (S=2048 independent sites) via
  L1-cached 16B cp.async (1 instruction/thread/tile) into double-buffered sA[2], fully overlapped
  with tcgen05 MXFP4 UMMA (M=128, N=224, K=128) and exact FP32 score accumulation into SMEM s_sc.
- All 7 queries run authentic GVR V2 P2 (256-bin sample histogram Hs + triple-target suffix scan
  for [T, Tk, HIC, TSH] with tshg=True) + certified Higham depth-18 FP16 metadata in parallel
  across warps 0..6, while releasing TMEM cols early.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Float4E2M1FN, Float8E8M0FNU
from cutlass.cute.nvgpu import tcgen05

from .primitives import (
    clz32,
    cp_async_ca_4b,
    cp_async_ca_16b,
    cp_async_commit,
    cp_async_wait_0,
    cvt_rm_f16_bits,
    cvt_rp_f16_bits,
    f32_to_i32_floor,
    f32_to_u32,
    fence_mbar_init,
    large_scale_word,
    ldtm_x16_nowait,
    mbar_init,
    mbar_wait,
    relu_f32,
    smem_atomic_add_i32,
    sqrt_approx_f32,
    tmem_alloc_cols,
    tmem_dealloc_cols,
    tmem_fence_after,
    tmem_fence_before,
    tmem_relinquish_alloc,
    tmem_wait_ld,
    u32_to_f32,
    utccp_smem_warp_transpose,
)


class GvrV2SelfSampleAndLadder:
    """Authentic GVR V2 P1 self-sampling + P2 256-bin Hs and [T, Tk, HIC, TSH] ladder.

    Fused with certified Higham FP16 metadata into a 512-thread 2-CTAs/SM SM100 kernel.
    """

    def __init__(self, num_sample_tiles: int = 16, aim: int = 1152) -> None:
        assert num_sample_tiles in (8, 12, 16, 20, 24)
        self.num_sample_tiles = num_sample_tiles
        self.num_samples = num_sample_tiles * 128
        self.aim = aim
        self.q_per_cta = 7
        self.N = 224
        self.mma_tiler_mn = (128, 224)
        self.mma_tiler = (128, 224, 128)
        self.threads_per_cta = 512

    @cute.jit
    def __call__(
        self,
        k_u8: cute.Tensor,  # [padded_keys * 64] uint8
        ks_i32: cute.Tensor,  # [padded_keys] int32
        q_u8: cute.Tensor,  # [padded_rows * 32 * 64] uint8
        qs_i32: cute.Tensor,  # [padded_rows, 32] int32
        w_f32: cute.Tensor,  # [padded_rows, 32] float32
        ends_i32: cute.Tensor,  # [padded_rows] int32
        bad_key: cute.Tensor,  # [512] int32
        w_meta: cute.Tensor,  # [num_q_blocks, 128] int32
        ladder_meta: cute.Tensor,  # [padded_rows, 4] float32 -> (T_stage, Tk, HIC, SMIN)
        q_max_end: cute.Tensor,  # [num_q_blocks] int32
        row_bad: cute.Tensor,  # [padded_rows] int32
        num_q: cutlass.Int32,
        num_k: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        num_q_blocks = (num_q + 6) // 7
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            Float4E2M1FN,
            Float4E2M1FN,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            Float8E8M0FNU,
            32,
            tcgen05.CtaGroup.ONE,
            self.mma_tiler_mn,
        )
        a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, Float4E2M1FN, 2)
        b_smem_layout = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, Float4E2M1FN, 1)
        sfa_c = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, 32, 1)
        sfb_c = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, 32, 1)
        tsfa_r3 = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma, self.mma_tiler, 32, cute.slice_(sfa_c, (None, None, None, 0))
        )
        tsfb_r3 = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma, self.mma_tiler, 32, cute.slice_(sfb_c, (None, None, None, 0))
        )
        tsfa_l = cute.append(tsfa_r3, cute.make_layout(1, stride=0))
        tsfb_l = cute.append(tsfb_r3, cute.make_layout(1, stride=0))
        sf_k_step = cute.size(tsfa_r3, mode=[2]) // 2
        copy_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), Float8E8M0FNU)

        self.kernel(
            tiled_mma,
            k_u8,
            ks_i32,
            q_u8,
            qs_i32,
            w_f32,
            ends_i32,
            bad_key,
            w_meta,
            ladder_meta,
            q_max_end,
            row_bad,
            num_q,
            num_k,
            a_smem_layout,
            b_smem_layout,
            tsfa_l,
            tsfb_l,
            sfa_c,
            sfb_c,
            copy_s2t,
            sf_k_step,
        ).launch(
            grid=(num_q_blocks, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            min_blocks_per_mp=2,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        k_u8: cute.Tensor,
        ks_i32: cute.Tensor,
        q_u8: cute.Tensor,
        qs_i32: cute.Tensor,
        w_f32: cute.Tensor,
        ends_i32: cute.Tensor,
        bad_key: cute.Tensor,
        w_meta: cute.Tensor,
        ladder_meta: cute.Tensor,
        q_max_end: cute.Tensor,
        row_bad: cute.Tensor,
        num_q: cutlass.Int32,
        num_k: cutlass.Int32,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        tsfa_l: cute.Layout,
        tsfb_l: cute.Layout,
        sfa_c: cute.Layout,
        sfb_c: cute.Layout,
        copy_s2t: cute.CopyAtom,
        sf_k_step: cutlass.Constexpr[int],
    ):
        tid = cute.arch.thread_idx()[0]
        qb = cute.arch.block_idx()[0]
        wg = tid >> 7  # 0..3 (4 warpgroups of 128 threads)
        ltid = tid & 127  # 0..127 within warpgroup
        lwarp = ltid >> 5  # 0..3 within warpgroup
        lane = tid & 31
        warp_idx = tid >> 5  # 0..15 within CTA

        smem = utils.SmemAllocator()
        # Total SMEM ~90 KB -> 2 CTAs/SM on B200 (180 KB <= 228 KB)!
        sA = smem.allocate_tensor(
            Float4E2M1FN, a_smem_layout.outer, 128, swizzle=a_smem_layout.inner
        )
        sB = smem.allocate_tensor(
            Float4E2M1FN, b_smem_layout.outer, 128, swizzle=b_smem_layout.inner
        )
        sSFA0 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)), 512)
        sSFA1 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)), 512)
        sSFB = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), 512)
        s_sc = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((7, self.num_samples), stride=(self.num_samples, 1)),
            128,
        )
        s_w = smem.allocate_tensor(cutlass.Float32, cute.make_layout((7, 32), stride=(32, 1)), 16)
        s_wmin = smem.allocate_tensor(cutlass.Float32, cute.make_layout((7, 4), stride=(4, 1)), 16)
        s_wmax = smem.allocate_tensor(cutlass.Float32, cute.make_layout((7, 4), stride=(4, 1)), 16)
        s_wcnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((7, 4), stride=(4, 1)), 16)
        s_smin = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8,)), 16)
        s_inv = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8,)), 16)
        s_raw_end = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), 16)
        s_end = smem.allocate_tensor(cutlass.Int32, cute.make_layout((8,)), 16)
        s_tau16 = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((8,)), 16)
        s_tmem_addr = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), 16)
        s_mbar_full = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), 16)

        # Startup: init mbarrier, allocate 256 TMEM cols (2 CTAs/SM!), load ends & weights
        if tid == 0:
            mbar_init(s_mbar_full.iterator, cutlass.Int32(1))
            fence_mbar_init()
        if tid < 8:
            s_tau16[tid] = cutlass.Uint32(0x7C00)
            s_end[tid] = cutlass.Int32(0)
            if tid < 7:
                r_init = qb * 7 + tid
                e_init = ends_i32[r_init] if r_init < num_q else cutlass.Int32(0)
                if e_init > num_k:
                    e_init = num_k
                if e_init < 0:
                    e_init = cutlass.Int32(0)
                s_raw_end[tid] = e_init
            else:
                s_raw_end[tid] = cutlass.Int32(0)
        if warp_idx < 7:
            r_w = qb * 7 + warp_idx
            s_w[warp_idx, lane] = w_f32[r_w, lane] if r_w < num_q else cutlass.Float32(0.0)
        if warp_idx == 0:
            tmem_alloc_cols(s_tmem_addr.iterator, 256)
            tmem_relinquish_alloc()
        cute.arch.sync_threads()

        n_span = s_raw_end[0]
        for qi in cutlass.range_constexpr(1, 7):
            eq_i = s_raw_end[qi]
            if eq_i > n_span:
                n_span = eq_i

        do_sample = n_span > 512
        stride_span = num_k if n_span >= (num_k >> 1) else n_span
        n_span_64 = cutlass.Int64(stride_span)
        n_half_64 = n_span_64 >> cutlass.Int64(1)
        s_shift = cutlass.Int64(self.num_samples.bit_length() - 1)
        use_pow2_stride = cutlass.const_expr((self.num_samples & (self.num_samples - 1)) == 0)

        tmem_base_u32 = cutlass.Uint32(s_tmem_addr[0])
        tmem_base = cute.make_ptr(
            cutlass.Float32,
            tmem_base_u32,
            cute.AddressSpace.tmem,
            assumed_align=16,
        )

        # =====================================================================
        # P1: Cooperative 512-thread L1-cached cp.async + 1-stage TMEM UMMA
        #     Each WG tracks running (min, max, valid_cnt) for its 1..2 queries!
        # =====================================================================
        q_a = wg * 2  # 0, 2, 4, 6
        q_b = q_a + 1  # 1, 3, 5, (7 unused)
        has_qb = wg < 3
        row_a = qb * 7 + q_a
        row_b = qb * 7 + q_b
        valid_qa = row_a < num_q
        valid_qb = has_qb & (row_b < num_q)
        end_qa = s_raw_end[q_a]
        end_qb = s_raw_end[q_b] if has_qb else cutlass.Int32(0)

        tmin_a = cutlass.Float32(3.402823466e38)
        tmax_a = cutlass.Float32(-3.402823466e38)
        tcnt_a = cutlass.Int32(0)
        tmin_b = cutlass.Float32(3.402823466e38)
        tmax_b = cutlass.Float32(-3.402823466e38)
        tcnt_b = cutlass.Int32(0)

        if do_sample:
            sA_u8 = cute.recast_tensor(sA, cutlass.Uint8)
            sB_u8 = cute.recast_tensor(sB, cutlass.Uint8)
            q_row_base = qb * 7

            # Cooperative load of sB (224 heads x 64B = 896 x 16B) across all 512 threads!
            row_cp = tid >> 2  # 0..127
            sub_cp = tid & 3  # 0..3
            # Pass 1: heads 0..127 (queries 0..3)
            qi0 = row_cp >> 5
            hd0 = row_cp & 31
            r0 = q_row_base + qi0
            if r0 >= num_q:
                r0 = num_q - 1
            sw0 = sub_cp ^ ((row_cp >> 1) & 3)
            cp_async_ca_16b(
                q_u8.iterator
                + (cutlass.Int64(r0 * 32 + hd0) * cutlass.Int64(64) + cutlass.Int64(sub_cp * 16)),
                sB_u8.iterator + (row_cp * 64 + sw0 * 16),
            )
            # Pass 2: heads 128..223 (queries 4..6)
            if tid < 384:
                col1 = 128 + row_cp
                qi1 = 4 + (row_cp >> 5)
                hd1 = row_cp & 31
                r1 = q_row_base + qi1
                if r1 >= num_q:
                    r1 = num_q - 1
                sw1 = sub_cp ^ ((col1 >> 1) & 3)
                cp_async_ca_16b(
                    q_u8.iterator
                    + (
                        cutlass.Int64(r1 * 32 + hd1) * cutlass.Int64(64)
                        + cutlass.Int64(sub_cp * 16)
                    ),
                    sB_u8.iterator + (col1 * 64 + sw1 * 16),
                )

            # Load sSFB (224 int32 + 32 zeros)
            if tid < 256:
                if tid < 224:
                    rq_sf = q_row_base + (tid >> 5)
                    if rq_sf >= num_q:
                        rq_sf = num_q - 1
                    cp_async_ca_4b(qs_i32.iterator + (rq_sf * 32 + lane), sSFB.iterator + tid)
                else:
                    sSFB[tid] = cutlass.Int32(0)

            # Prefetch K-tile 0 into sA[0] + sSFA0 (1 16B cp.async per thread, ZERO shuffle!)
            s_idx0 = cutlass.Int64(row_cp)
            if cutlass.const_expr(use_pow2_stride):
                k_id0 = cutlass.Int32((s_idx0 * n_span_64 + n_half_64) >> s_shift)
            else:
                k_id0 = cutlass.Int32(
                    (s_idx0 * n_span_64 + n_half_64) // cutlass.Int64(self.num_samples)
                )
            if k_id0 >= stride_span:
                k_id0 = stride_span - 1
            sw_a = sub_cp ^ ((row_cp >> 1) & 3)
            cp_async_ca_16b(
                k_u8.iterator
                + (cutlass.Int64(k_id0) * cutlass.Int64(64) + cutlass.Int64(sub_cp * 16)),
                sA_u8.iterator + (row_cp * 64 + sw_a * 16),
            )
            if sub_cp == 0:
                cp_async_ca_4b(ks_i32.iterator + k_id0, sSFA0.iterator + row_cp)
            cp_async_commit()
            cp_async_wait_0()
            cute.arch.sync_threads()

            # TMEM views (224 acc + 4 SFA + 8 SFB = 236 <= 256 cols -> 2 CTAs/SM!)
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc = cute.make_tensor(tmem_base, tiled_mma.make_fragment_C(acc_shape).layout)
            tCtSFA = cute.make_tensor(cute.recast_ptr(tmem_base + 224, dtype=Float8E8M0FNU), tsfa_l)
            tCtSFB = cute.make_tensor(cute.recast_ptr(tmem_base + 232, dtype=Float8E8M0FNU), tsfb_l)
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)

            if warp_idx == 0:
                utccp_smem_warp_transpose(sSFB.iterator)
                utccp_smem_warp_transpose(sSFB.iterator + 128)
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp(-1)
                sSFB_u8 = cute.recast_tensor(sSFB, Float8E8M0FNU)
                sSFB_c = cute.make_tensor(sSFB_u8.iterator, sfb_c)
                tCsSFB_f = cute.filter_zeros(sSFB_c)
                tCtSFB_f = cute.filter_zeros(tCtSFB)
                tc_sfb = tcgen05.make_s2t_copy(copy_s2t, tCtSFB_f)
                th_sfb = tc_sfb.get_slice(0)
                cute.copy(
                    tc_sfb,
                    tcgen05.get_s2t_smem_desc_tensor(tc_sfb, th_sfb.partition_S(tCsSFB_f)),
                    th_sfb.partition_D(tCtSFB_f),
                )
                tmem_fence_before()
            cute.arch.sync_threads()

            row_off = cutlass.Uint32((lwarp * 32) << 16)
            t_addr_a = tmem_base_u32 + row_off + cutlass.Uint32(q_a * 32)
            t_addr_b = t_addr_a + cutlass.Uint32(32)
            full_phase = cutlass.Int32(0)

            for tile in range(self.num_sample_tiles):
                st = tile & 1
                # 1. Warp 0 issues UMMA for current tile from sA[st] + sSFA[st]
                if warp_idx == 0:
                    tmem_fence_after()
                    if st == 0:
                        utccp_smem_warp_transpose(sSFA0.iterator)
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp(-1)
                        sSFA_u8 = cute.recast_tensor(sSFA0, Float8E8M0FNU)
                        sSFA_ch = cute.make_tensor(sSFA_u8.iterator, sfa_c)
                        tCsSFA_f = cute.filter_zeros(sSFA_ch)
                        tCtSFA_f = cute.filter_zeros(tCtSFA)
                        tc_sfa = tcgen05.make_s2t_copy(copy_s2t, tCtSFA_f)
                        th_sfa = tc_sfa.get_slice(0)
                        cute.copy(
                            tc_sfa,
                            tcgen05.get_s2t_smem_desc_tensor(tc_sfa, th_sfa.partition_S(tCsSFA_f)),
                            th_sfa.partition_D(tCtSFA_f),
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(2):
                            tCtSFA_k = cute.slice_(tCtSFA, (None, None, kb * sf_k_step, None))
                            tCtSFB_k = cute.slice_(tCtSFB, (None, None, kb * sf_k_step, None))
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_k.iterator)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[None, None, kb, 0],
                                tCrB[None, None, kb, 0],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    else:
                        utccp_smem_warp_transpose(sSFA1.iterator)
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp(-1)
                        sSFA_u8 = cute.recast_tensor(sSFA1, Float8E8M0FNU)
                        sSFA_ch = cute.make_tensor(sSFA_u8.iterator, sfa_c)
                        tCsSFA_f = cute.filter_zeros(sSFA_ch)
                        tCtSFA_f = cute.filter_zeros(tCtSFA)
                        tc_sfa = tcgen05.make_s2t_copy(copy_s2t, tCtSFA_f)
                        th_sfa = tc_sfa.get_slice(0)
                        cute.copy(
                            tc_sfa,
                            tcgen05.get_s2t_smem_desc_tensor(tc_sfa, th_sfa.partition_S(tCsSFA_f)),
                            th_sfa.partition_D(tCtSFA_f),
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(2):
                            tCtSFA_k = cute.slice_(tCtSFA, (None, None, kb * sf_k_step, None))
                            tCtSFB_k = cute.slice_(tCtSFB, (None, None, kb * sf_k_step, None))
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_k.iterator)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[None, None, kb, 1],
                                tCrB[None, None, kb, 0],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(s_mbar_full.iterator)

                # 2. All 512 threads prefetch next K-tile into the OTHER sA stage while UMMA runs!
                nxt = tile + 1
                if nxt < self.num_sample_tiles:
                    nxt_st = nxt & 1
                    s_idx_n = cutlass.Int64(nxt * 128 + row_cp)
                    if cutlass.const_expr(use_pow2_stride):
                        k_id_n = cutlass.Int32((s_idx_n * n_span_64 + n_half_64) >> s_shift)
                    else:
                        k_id_n = cutlass.Int32(
                            (s_idx_n * n_span_64 + n_half_64) // cutlass.Int64(self.num_samples)
                        )
                    if k_id_n >= stride_span:
                        k_id_n = stride_span - 1
                    cp_async_ca_16b(
                        k_u8.iterator
                        + (cutlass.Int64(k_id_n) * cutlass.Int64(64) + cutlass.Int64(sub_cp * 16)),
                        sA_u8.iterator + (nxt_st * 8192 + row_cp * 64 + sw_a * 16),
                    )
                    if sub_cp == 0:
                        if nxt_st == 0:
                            cp_async_ca_4b(ks_i32.iterator + k_id_n, sSFA0.iterator + row_cp)
                        else:
                            cp_async_ca_4b(ks_i32.iterator + k_id_n, sSFA1.iterator + row_cp)
                    cp_async_commit()

                # 3. Wait for UMMA -> exact FP32 score for q_a (all WGs) and q_b (WGs 0..2)
                mbar_wait(s_mbar_full.iterator, full_phase)
                tmem_fence_after()
                full_phase = full_phase ^ 1

                s_pos = tile * 128 + ltid
                s_idx_c = cutlass.Int64(s_pos)
                if cutlass.const_expr(use_pow2_stride):
                    k_cur = cutlass.Int32((s_idx_c * n_span_64 + n_half_64) >> s_shift)
                else:
                    k_cur = cutlass.Int32(
                        (s_idx_c * n_span_64 + n_half_64) // cutlass.Int64(self.num_samples)
                    )
                if k_cur >= stride_span:
                    k_cur = stride_span - 1

                d_lo = ldtm_x16_nowait(t_addr_a)
                d_hi = ldtm_x16_nowait(t_addr_a + cutlass.Uint32(16))
                tmem_wait_ld()
                acc0 = cutlass.Float32(0.0)
                acc1 = cutlass.Float32(0.0)
                for h in cutlass.range_constexpr(0, 16, 2):
                    acc0 = acc0 + relu_f32(d_lo[h]) * s_w[q_a, h]
                    acc1 = acc1 + relu_f32(d_lo[h + 1]) * s_w[q_a, h + 1]
                for h in cutlass.range_constexpr(0, 16, 2):
                    acc0 = acc0 + relu_f32(d_hi[h]) * s_w[q_a, 16 + h]
                    acc1 = acc1 + relu_f32(d_hi[h + 1]) * s_w[q_a, 17 + h]
                sc_a = acc0 + acc1
                s_sc[q_a, s_pos] = sc_a
                if valid_qa & (k_cur < end_qa):
                    if sc_a < tmin_a:
                        tmin_a = sc_a
                    if sc_a > tmax_a:
                        tmax_a = sc_a
                    tcnt_a = tcnt_a + 1

                if has_qb:
                    d_lo = ldtm_x16_nowait(t_addr_b)
                    d_hi = ldtm_x16_nowait(t_addr_b + cutlass.Uint32(16))
                    tmem_wait_ld()
                    acc0 = cutlass.Float32(0.0)
                    acc1 = cutlass.Float32(0.0)
                    for h in cutlass.range_constexpr(0, 16, 2):
                        acc0 = acc0 + relu_f32(d_lo[h]) * s_w[q_b, h]
                        acc1 = acc1 + relu_f32(d_lo[h + 1]) * s_w[q_b, h + 1]
                    for h in cutlass.range_constexpr(0, 16, 2):
                        acc0 = acc0 + relu_f32(d_hi[h]) * s_w[q_b, 16 + h]
                        acc1 = acc1 + relu_f32(d_hi[h + 1]) * s_w[q_b, 17 + h]
                    sc_b = acc0 + acc1
                    s_sc[q_b, s_pos] = sc_b
                    if valid_qb & (k_cur < end_qb):
                        if sc_b < tmin_b:
                            tmin_b = sc_b
                        if sc_b > tmax_b:
                            tmax_b = sc_b
                        tcnt_b = tcnt_b + 1

                tmem_fence_before()
                if nxt < self.num_sample_tiles:
                    cp_async_wait_0()
                cute.arch.sync_threads()

        # Early TMEM release! Frees 256 TMEM cols before P2 histogram & metadata!
        if warp_idx == 0:
            tmem_dealloc_cols(tmem_base_u32, 256)

        # =====================================================================
        # P2: Authentic GVR V2 256-bin Hs (aliased on freed sA!) + Ladder + Meta
        # =====================================================================
        s_hist = cute.make_tensor(
            cute.recast_ptr(sA.iterator, dtype=cutlass.Int32),
            cute.make_layout((7, 256), stride=(256, 1)),
        )
        # Zero s_hist[7, 256] (1792 ints) across all 512 threads + warp-reduce min/max/cnt
        for j in cutlass.range_constexpr(4):
            h_idx = j * 512 + tid
            if h_idx < 1792:
                s_hist[h_idx >> 8, h_idx & 255] = cutlass.Int32(0)

        for sh in cutlass.range_constexpr(5):
            omn = cute.arch.shuffle_sync_bfly(tmin_a, offset=1 << sh)
            omx = cute.arch.shuffle_sync_bfly(tmax_a, offset=1 << sh)
            ocn = cute.arch.shuffle_sync_bfly(tcnt_a, offset=1 << sh)
            if omn < tmin_a:
                tmin_a = omn
            if omx > tmax_a:
                tmax_a = omx
            tcnt_a = tcnt_a + ocn
        if lane == 0:
            s_wmin[q_a, lwarp] = tmin_a
            s_wmax[q_a, lwarp] = tmax_a
            s_wcnt[q_a, lwarp] = tcnt_a

        if has_qb:
            for sh in cutlass.range_constexpr(5):
                omn = cute.arch.shuffle_sync_bfly(tmin_b, offset=1 << sh)
                omx = cute.arch.shuffle_sync_bfly(tmax_b, offset=1 << sh)
                ocn = cute.arch.shuffle_sync_bfly(tcnt_b, offset=1 << sh)
                if omn < tmin_b:
                    tmin_b = omn
                if omx > tmax_b:
                    tmax_b = omx
                tcnt_b = tcnt_b + ocn
            if lane == 0:
                s_wmin[q_b, lwarp] = tmin_b
                s_wmax[q_b, lwarp] = tmax_b
                s_wcnt[q_b, lwarp] = tcnt_b
        cute.arch.sync_threads()

        # Finalize per-query (smin, smax, inv_bw, s_valid) in tid 0..6
        if tid < 7:
            q_i = tid
            smn = s_wmin[q_i, 0]
            smx = s_wmax[q_i, 0]
            sv = s_wcnt[q_i, 0]
            for wi in cutlass.range_constexpr(1, 4):
                vmn = s_wmin[q_i, wi]
                vmx = s_wmax[q_i, wi]
                if vmn < smn:
                    smn = vmn
                if vmx > smx:
                    smx = vmx
                sv = sv + s_wcnt[q_i, wi]
            sp_f = smx - smn
            s_smin[q_i] = smn
            s_wmax[q_i, 0] = smx
            s_wcnt[q_i, 0] = sv
            s_inv[q_i] = (
                cutlass.Float32(256.0) / sp_f
                if sp_f > cutlass.Float32(0.0)
                else cutlass.Float32(0.0)
            )
        cute.arch.sync_threads()

        # Build 256-bin Hs histograms in SMEM (all 512 threads!)
        if do_sample:
            smin_a = s_smin[q_a]
            inv_a = s_inv[q_a]
            if valid_qa & (end_qa > 512) & (inv_a > cutlass.Float32(0.0)):
                h_base_a = s_hist.iterator + q_a * 256
                for tile in cutlass.range_constexpr(self.num_sample_tiles):
                    s_pos = tile * 128 + ltid
                    s_idx_c = cutlass.Int64(s_pos)
                    if cutlass.const_expr(use_pow2_stride):
                        k_cur = cutlass.Int32((s_idx_c * n_span_64 + n_half_64) >> s_shift)
                    else:
                        k_cur = cutlass.Int32(
                            (s_idx_c * n_span_64 + n_half_64) // cutlass.Int64(self.num_samples)
                        )
                    if k_cur >= stride_span:
                        k_cur = stride_span - 1
                    if k_cur < end_qa:
                        b = f32_to_i32_floor((s_sc[q_a, s_pos] - smin_a) * inv_a)
                        if b < 0:
                            b = cutlass.Int32(0)
                        if b > 255:
                            b = cutlass.Int32(255)
                        smem_atomic_add_i32(h_base_a + b, cutlass.Int32(1))

            if has_qb:
                smin_b = s_smin[q_b]
                inv_b = s_inv[q_b]
                if valid_qb & (end_qb > 512) & (inv_b > cutlass.Float32(0.0)):
                    h_base_b = s_hist.iterator + q_b * 256
                    for tile in cutlass.range_constexpr(self.num_sample_tiles):
                        s_pos = tile * 128 + ltid
                        s_idx_c = cutlass.Int64(s_pos)
                        if cutlass.const_expr(use_pow2_stride):
                            k_cur = cutlass.Int32((s_idx_c * n_span_64 + n_half_64) >> s_shift)
                        else:
                            k_cur = cutlass.Int32(
                                (s_idx_c * n_span_64 + n_half_64) // cutlass.Int64(self.num_samples)
                            )
                        if k_cur >= stride_span:
                            k_cur = stride_span - 1
                        if k_cur < end_qb:
                            b = f32_to_i32_floor((s_sc[q_b, s_pos] - smin_b) * inv_b)
                            if b < 0:
                                b = cutlass.Int32(0)
                            if b > 255:
                                b = cutlass.Int32(255)
                            smem_atomic_add_i32(h_base_b + b, cutlass.Int32(1))
        cute.arch.sync_threads()

        # Wait for Stage-0 bad_key write via PDL (100% overlapped with P1 UMMA + P2 hist!)
        cute.arch.griddepcontrol_wait()
        # Reduce global max_k_byte ONCE in warp 0 (broadcast via s_end[7]!)
        if warp_idx == 0:
            n_slots = bad_key[2]
            max_k_byte = cutlass.Int32(0)
            if n_slots > 0:
                idx_k = lane
                while idx_k < n_slots:
                    v_k = bad_key[16 + idx_k]
                    if v_k > max_k_byte:
                        max_k_byte = v_k
                    idx_k = idx_k + 32
                for sh in cutlass.range_constexpr(5):
                    o_k = cute.arch.shuffle_sync_bfly(max_k_byte, offset=1 << sh)
                    if o_k > max_k_byte:
                        max_k_byte = o_k
            else:
                max_k_byte = bad_key[1]
            if lane == 0:
                s_end[7] = max_k_byte
                if qb == 0:
                    bad_key[0] = cutlass.Int32(1) if max_k_byte > 159 else cutlass.Int32(0)
                    bad_key[1] = max_k_byte
        cute.arch.sync_threads()

        # Warps 0..6 process ALL 7 queries in parallel: Triple-Target Ladder + Certified Higham Meta!
        if warp_idx < 7:
            q_i = warp_idx
            row = qb * 7 + q_i
            valid_row = row < num_q
            end_q = s_raw_end[q_i]
            max_k_byte = s_end[7]

            if valid_row & (end_q > 512):
                smin = s_smin[q_i]
                smax = s_wmax[q_i, 0]
                s_valid = s_wcnt[q_i, 0]
                span_f = smax - smin
                has_span = span_f > cutlass.Float32(0.0)

                c_arr = cute.make_rmem_tensor((8,), cutlass.Int32)
                run = cutlass.Int32(0)
                bin_top = cutlass.Int32(255) - lane * 8
                for j in cutlass.range_constexpr(8):
                    run = run + s_hist[q_i, bin_top - j]
                    c_arr[j] = run
                w_tot = run
                for sh in cutlass.range_constexpr(5):
                    up = cute.arch.shuffle_sync_up(w_tot, offset=1 << sh, mask_and_clamp=0)
                    if lane >= (1 << sh):
                        w_tot = w_tot + up
                base_suf = w_tot - run

                tgt1 = cutlass.Int32(
                    (cutlass.Int64(self.aim) * cutlass.Int64(s_valid)) // cutlass.Int64(end_q)
                )
                if tgt1 < 1:
                    tgt1 = cutlass.Int32(1)
                tgt2 = cutlass.Int32(
                    (cutlass.Int64(512) * cutlass.Int64(s_valid) + cutlass.Int64(end_q - 1))
                    // cutlass.Int64(end_q)
                )
                if tgt2 < 1:
                    tgt2 = cutlass.Int32(1)
                tgt2_f = cutlass.Float32(512.0) * cutlass.Float32(s_valid) / cutlass.Float32(end_q)
                if tgt2_f < cutlass.Float32(1.0):
                    tgt2_f = cutlass.Float32(1.0)
                tgt3 = f32_to_i32_floor(
                    tgt2_f + cutlass.Float32(4.5) * sqrt_approx_f32(tgt2_f) + cutlass.Float32(2.0)
                )
                if tgt3 < tgt2 + 1:
                    tgt3 = tgt2 + 1
                if tgt3 > s_valid:
                    tgt3 = s_valid

                b1 = cutlass.Int32(0)
                b2 = cutlass.Int32(0)
                b3 = cutlass.Int32(0)

                m1 = cute.arch.vote_ballot_sync(w_tot >= tgt1)
                if m1 != cutlass.Uint32(0):
                    lsb1 = m1 & (cutlass.Uint32(0) - m1)
                    wl1 = cutlass.Int32(31) - clz32(lsb1)
                    lb1 = bin_top - 7
                    for j in cutlass.range_constexpr(8):
                        jj = 7 - j
                        if base_suf + c_arr[jj] >= tgt1:
                            lb1 = bin_top - jj
                    b1 = cute.arch.shuffle_sync(lb1, wl1)

                m2 = cute.arch.vote_ballot_sync(w_tot >= tgt2)
                if m2 != cutlass.Uint32(0):
                    lsb2 = m2 & (cutlass.Uint32(0) - m2)
                    wl2 = cutlass.Int32(31) - clz32(lsb2)
                    lb2 = bin_top - 7
                    for j in cutlass.range_constexpr(8):
                        jj = 7 - j
                        if base_suf + c_arr[jj] >= tgt2:
                            lb2 = bin_top - jj
                    b2 = cute.arch.shuffle_sync(lb2, wl2)

                m3 = cute.arch.vote_ballot_sync(w_tot >= tgt3)
                if m3 != cutlass.Uint32(0):
                    lsb3 = m3 & (cutlass.Uint32(0) - m3)
                    wl3 = cutlass.Int32(31) - clz32(lsb3)
                    lb3 = bin_top - 7
                    for j in cutlass.range_constexpr(8):
                        jj = 7 - j
                        if base_suf + c_arr[jj] >= tgt3:
                            lb3 = bin_top - jj
                    b3 = cute.arch.shuffle_sync(lb3, wl3)

                bw = span_f * cutlass.Float32(1.0 / 256.0)
                t_rung = smin + cutlass.Float32(b1) * bw
                tk_rung = smin + cutlass.Float32(b2) * bw
                tsh_rung = smin + cutlass.Float32(b3) * bw

                hic_a = t_rung + cutlass.Float32(4.0) * (tk_rung - t_rung)
                hic_b = t_rung + cutlass.Float32(8.0) * bw
                hic = hic_a if hic_a >= hic_b else hic_b
                if hic > smax:
                    hic = smax

                t_stage = tsh_rung if tsh_rung < t_rung else t_rung
                if not has_span:
                    t_stage = smin
                    tk_rung = smin
                    hic = smax
                if (s_valid < 32) | (end_q <= 2048):
                    t_stage = cutlass.Float32(-3.402823466e38)

                # Certified Higham depth-8 FP16 metadata matching 4-chain HFMA2 (32 lanes = 32 heads!)
                k_max_f = cutlass.Float32(0.0)
                if (max_k_byte > 0) & (max_k_byte < 255):
                    k_max_f = u32_to_f32(cutlass.Uint32(max_k_byte) << cutlass.Uint32(23))

                qs_val = qs_i32[row, lane]
                w_val = s_w[q_i, lane]
                w_bits = f32_to_u32(w_val) & cutlass.Uint32(0x7FFFFFFF)
                bad_lane = (
                    (w_bits >= cutlass.Uint32(0x7F800000))
                    | (w_bits > cutlass.Uint32(0x45800000))
                    | large_scale_word(qs_val)
                )
                bad_mask = cute.arch.vote_ballot_sync(bad_lane)

                q_s_sum = cutlass.Float32(0.0)
                for sh in cutlass.range_constexpr(4):
                    b_q = (qs_val >> (sh * 8)) & 255
                    if (b_q > 0) & (b_q < 255):
                        q_s_sum = q_s_sum + u32_to_f32(cutlass.Uint32(b_q) << cutlass.Uint32(23))
                dot_ub = cutlass.Float32(1152.0) * q_s_sum * k_max_f
                abs_w = w_val if w_val >= cutlass.Float32(0.0) else -w_val
                term_ub = abs_w * dot_ub

                max_dot_ub = dot_ub
                sum_term_ub = term_ub
                sum_abs_w = abs_w
                for sh in cutlass.range_constexpr(5):
                    o_d = cute.arch.shuffle_sync_bfly(max_dot_ub, offset=1 << sh)
                    if o_d > max_dot_ub:
                        max_dot_ub = o_d
                    sum_term_ub = sum_term_ub + cute.arch.shuffle_sync_bfly(
                        sum_term_ub, offset=1 << sh
                    )
                    sum_abs_w = sum_abs_w + cute.arch.shuffle_sync_bfly(sum_abs_w, offset=1 << sh)

                pair_p = lane >> 1
                d_h = cutlass.Int32(18) if pair_p == 0 else (cutlass.Int32(18) - pair_p)
                eps_h = cutlass.Float32(d_h) * cutlass.Float32(0.00050) + cutlass.Float32(0.00010)
                w16 = cutlass.Uint32(0)
                if w_val > cutlass.Float32(0.0):
                    w16 = cvt_rp_f16_bits(w_val * (cutlass.Float32(1.0) + eps_h))
                elif w_val < cutlass.Float32(0.0):
                    w16 = cvt_rp_f16_bits(w_val * (cutlass.Float32(1.0) - eps_h))

                w16_hi = cute.arch.shuffle_sync_down(w16, offset=1)
                if (lane & 1) == 0:
                    packed = w16 | (w16_hi << cutlass.Uint32(16))
                    w_meta[qb, q_i * 16 + (lane >> 1)] = cutlass.Int32(packed.ir_value())

                if lane == 0:
                    t_bits = f32_to_u32(t_stage) & cutlass.Uint32(0x7FFFFFFF)
                    is_neg_sentinel = t_stage < cutlass.Float32(-1.0e30)
                    ovf_risk = (
                        (max_dot_ub >= cutlass.Float32(65000.0))
                        | (sum_term_ub * cutlass.Float32(1.02) >= cutlass.Float32(65000.0))
                        | (max_k_byte > 159)
                    )
                    is_bad = (
                        cutlass.Int32(1)
                        if (
                            (bad_mask != cutlass.Uint32(0))
                            | ((not is_neg_sentinel) & (t_bits >= cutlass.Uint32(0x476A6000)))
                            | ovf_risk
                        )
                        else cutlass.Int32(0)
                    )
                    row_bad[row] = is_bad
                    end_s1 = cutlass.Int32(0) if is_bad != 0 else end_q
                    s_end[q_i] = end_s1
                    t16 = cutlass.Uint32(0x7C00)
                    if is_bad == 0:
                        if is_neg_sentinel:
                            t16 = cutlass.Uint32(0xFC00)
                        else:
                            sub_m = sum_abs_w * cutlass.Float32(2.0e-6) + cutlass.Float32(1.0e-3)
                            t16 = cvt_rm_f16_bits(t_stage - sub_m)
                    s_tau16[q_i] = t16
                    w_meta[qb, 116 + q_i] = end_s1
                    ladder_meta[row, 0] = t_stage
                    ladder_meta[row, 1] = tk_rung
                    ladder_meta[row, 2] = hic
                    ladder_meta[row, 3] = u32_to_f32(t16 | cutlass.Uint32(0x3F800000))
            else:
                if (lane & 1) == 0:
                    w_meta[qb, q_i * 16 + (lane >> 1)] = cutlass.Int32(0)
                if lane == 0:
                    w_meta[qb, 116 + q_i] = cutlass.Int32(0)
                    if valid_row:
                        row_bad[row] = cutlass.Int32(0)
                        ladder_meta[row, 0] = cutlass.Float32(0.0)
                        ladder_meta[row, 1] = cutlass.Float32(0.0)
                        ladder_meta[row, 2] = cutlass.Float32(0.0)
                        ladder_meta[row, 3] = cutlass.Float32(0.0)

        cute.arch.sync_threads()
        if tid == 0:
            w_meta[qb, 112] = cutlass.Int32(
                (s_tau16[0] | (s_tau16[1] << cutlass.Uint32(16))).ir_value()
            )
            w_meta[qb, 113] = cutlass.Int32(
                (s_tau16[2] | (s_tau16[3] << cutlass.Uint32(16))).ir_value()
            )
            w_meta[qb, 114] = cutlass.Int32(
                (s_tau16[4] | (s_tau16[5] << cutlass.Uint32(16))).ir_value()
            )
            w_meta[qb, 115] = cutlass.Int32(
                (s_tau16[6] | (s_tau16[7] << cutlass.Uint32(16))).ir_value()
            )
            me = s_end[0]
            for s in cutlass.range_constexpr(1, 7):
                if s_end[s] > me:
                    me = s_end[s]
            q_max_end[qb] = me
        cute.arch.griddepcontrol_launch_dependents()


GvrV2SelfSampleAndLadder.kernel.set_name_prefix(
    GvrV2SelfSampleAndLadder.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
