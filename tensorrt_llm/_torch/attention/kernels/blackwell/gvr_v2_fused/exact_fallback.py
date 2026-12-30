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

"""Recover queued MXFP4 rows with FP32 scoring and streaming radix selection.

The model workspace uses DeepGEMM's mixed ReLU epilogue. Standalone calls
preserve NaNs through ReLU. Both rank NaN scores below negative infinity
and insert -1 only when fewer than 512 keys are visible.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Float4E2M1FN, Float8E8M0FNU
from cutlass.cute.nvgpu import tcgen05

from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL, griddepcontrol_wait

from .primitives import (
    clz32,
    cp_async_ca_4b,
    cp_async_cg_16b,
    cp_async_commit,
    cp_async_wait_0,
    f32_to_ord32_nan_low,
    fence_mbar_init,
    get_lt_mask,
    ldtm_x32,
    mbar_init,
    mbar_wait,
    popc32,
    relu_f32,
    relu_f32_keep_nan,
    smem_atomic_add_i32,
    smem_atomic_add_ret_i32,
    tmem_alloc_cols,
    tmem_dealloc_cols,
    tmem_fence_after,
    tmem_fence_before,
    u32_gt,
    u32_lt,
    utccp_smem_warp_transpose,
)


class GvrV2ExactStreamFallback:
    """Single-pass exact FP32 MXFP4 streaming Top-512 kernel (queue or direct mode)."""

    def __init__(self, use_queue: bool = True, num_sms: int = 148, packed: bool = False) -> None:
        self.packed = packed
        self.use_queue = use_queue
        self.num_sms = num_sms
        self.threads = 128
        self.mma_tiler_mn = (128, 32)
        self.mma_tiler = (128, 32, 128)
        self.tmem_cols = 64  # 32 acc + 4 SFA + 4 SFB (rounded to 64)

    @cute.jit
    def _accumulate(
        self,
        acc: cutlass.Float32,
        dot: cutlass.Float32,
        weight: cutlass.Float32,
        head: cutlass.Constexpr[int],
    ) -> cutlass.Float32:
        if cutlass.const_expr(self.packed):
            # Match deepgemm_mqa_logits_relu24.patch even for overflowing dots and NaNs.
            if cutlass.const_expr(head < 24):
                value = dot + cute.math.abs(dot)
            else:
                value = relu_f32(dot)
            result = cute.math.fma(value, weight, acc)
        else:
            result = acc + relu_f32_keep_nan(dot) * weight
        return result

    @cute.jit
    def __call__(
        self,
        k_u8: cute.Tensor,  # [N*64] uint8
        ks_i32: cute.Tensor,  # [N] int32
        q_u8: cute.Tensor,  # [M*32*64] uint8
        qs_i32: cute.Tensor,  # [M, 32] int32
        w_f32: cute.Tensor,  # [M, 32] float32
        ends: cute.Tensor,  # [M] int32
        miss_q: cute.Tensor,  # [M+8] int32 (miss_q[0] = count; unused if not use_queue)
        out_ids: cute.Tensor,  # [M, 512] int32
        M: cutlass.Int32,
        N: cutlass.Int32,
        stream: cuda.CUstream,
    ):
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
        a_smem_l = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, Float4E2M1FN, 1)
        b_smem_l = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, Float4E2M1FN, 1)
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

        grid_x = self.num_sms if self.use_queue else M
        if self.use_queue and M < self.num_sms:
            grid_x = M

        self.kernel(
            tiled_mma,
            a_smem_l,
            b_smem_l,
            sfa_c,
            sfb_c,
            tsfa_l,
            tsfb_l,
            copy_s2t,
            sf_k_step,
            k_u8,
            ks_i32,
            q_u8,
            qs_i32,
            w_f32,
            ends,
            miss_q,
            out_ids,
            M,
            N,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        a_smem_l,
        b_smem_l,
        sfa_c,
        sfb_c,
        tsfa_l,
        tsfb_l,
        copy_s2t,
        sf_k_step: cutlass.Constexpr[int],
        k_u8: cute.Tensor,
        ks_i32: cute.Tensor,
        q_u8: cute.Tensor,
        qs_i32: cute.Tensor,
        w_f32: cute.Tensor,
        ends: cute.Tensor,
        miss_q: cute.Tensor,
        out_ids: cute.Tensor,
        M: cutlass.Int32,
        N: cutlass.Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()
        tid = cute.arch.thread_idx()[0]
        warp = tid // 32
        lane = tid & 31
        bidx = cute.arch.block_idx()[0]
        gdim = cute.arch.grid_dim()[0]
        lt_mask = get_lt_mask()

        n_tasks = M
        if cutlass.const_expr(self.use_queue):
            n_tasks = miss_q[0]
            if n_tasks > M:
                n_tasks = M

        smem = cutlass.utils.SmemAllocator()
        sA_fp4 = smem.allocate_tensor(
            Float4E2M1FN, a_smem_l.outer, byte_alignment=128, swizzle=a_smem_l.inner
        )
        sB_fp4 = smem.allocate_tensor(
            Float4E2M1FN, b_smem_l.outer, byte_alignment=128, swizzle=b_smem_l.inner
        )
        s_k = cute.recast_tensor(sA_fp4, cutlass.Uint8)
        s_q = cute.recast_tensor(sB_fp4, cutlass.Uint8)
        s_ks = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)), byte_alignment=512)
        s_qs = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)), byte_alignment=512)
        s_w = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32,)), byte_alignment=16)

        s_ord = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((1024,)), byte_alignment=16)
        s_id = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1024,)), byte_alignment=16)
        s_tmp_ord = smem.allocate_tensor(
            cutlass.Uint32, cute.make_layout((1024,)), byte_alignment=16
        )
        s_tmp_id = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1024,)), byte_alignment=16)
        s_top_ord = smem.allocate_tensor(
            cutlass.Uint32, cute.make_layout((512,)), byte_alignment=16
        )
        s_top_id = smem.allocate_tensor(cutlass.Int32, cute.make_layout((512,)), byte_alignment=16)
        s_hist = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)
        s_meta = smem.allocate_tensor(cutlass.Int32, cute.make_layout((16,)), byte_alignment=16)
        s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=16)
        s_tmem = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((4,)), byte_alignment=16)

        # Ultra-fast exit when queue is empty (or CTA has no assigned task)
        if bidx < n_tasks:
            # Init mbar & allocate TMEM once per active CTA
            if tid == 0:
                mbar_init(s_mbar.iterator, cutlass.Int32(1))
                fence_mbar_init()
            if warp == 0:
                tmem_alloc_cols(s_tmem.iterator, self.tmem_cols)
            cute.arch.sync_threads()

            tmem_base = s_tmem[0]
            tmem_ptr = cute.make_ptr(
                cutlass.Float32, tmem_base, cute.AddressSpace.tmem, assumed_align=16
            )

            tCrA = tiled_mma.make_fragment_A(sA_fp4)
            tCrB = tiled_mma.make_fragment_B(sB_fp4)
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler_mn)
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 1))
            tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[(None, None, None, 0)]

            tSFA = cute.make_tensor(cute.recast_ptr(tmem_ptr + 32, dtype=Float8E8M0FNU), tsfa_l)
            tSFB = cute.make_tensor(cute.recast_ptr(tmem_ptr + 40, dtype=Float8E8M0FNU), tsfb_l)
            tCtSFA_k0 = cute.slice_(tSFA, (None, None, 0, None)).iterator
            tCtSFA_k1 = cute.slice_(tSFA, (None, None, sf_k_step, None)).iterator
            tCtSFB_k0 = cute.slice_(tSFB, (None, None, 0, None)).iterator
            tCtSFB_k1 = cute.slice_(tSFB, (None, None, sf_k_step, None)).iterator

            tC_a = cute.filter_zeros(tSFA)
            cp_a = tcgen05.make_s2t_copy(copy_s2t, tC_a)
            dst_a = cp_a.get_slice(0).partition_D(tC_a)
            src_a = tcgen05.get_s2t_smem_desc_tensor(
                cp_a,
                cp_a.get_slice(0).partition_S(
                    cute.filter_zeros(
                        cute.make_tensor(cute.recast_ptr(s_ks.iterator, dtype=Float8E8M0FNU), sfa_c)
                    )
                ),
            )
            tC_b = cute.filter_zeros(tSFB)
            cp_b = tcgen05.make_s2t_copy(copy_s2t, tC_b)
            dst_b = cp_b.get_slice(0).partition_D(tC_b)
            src_b = tcgen05.get_s2t_smem_desc_tensor(
                cp_b,
                cp_b.get_slice(0).partition_S(
                    cute.filter_zeros(
                        cute.make_tensor(cute.recast_ptr(s_qs.iterator, dtype=Float8E8M0FNU), sfb_c)
                    )
                ),
            )

            s_k_i32 = cute.make_tensor(
                cute.recast_ptr(s_k.iterator, dtype=cutlass.Int32), cute.make_layout((128 * 16,))
            )
            mbar_phase = cutlass.Int32(0)

            qi = bidx
            while qi < n_tasks:
                row = miss_q[1 + qi] if cutlass.const_expr(self.use_queue) else qi
                if row >= 0 and row < M:
                    end = ends[row]
                    if end > N:
                        end = N
                    if end <= 512:
                        for j in cutlass.range_constexpr(4):
                            idx = tid + j * 128
                            out_ids[row, idx] = idx if idx < end else cutlass.Int32(-1)
                    else:
                        # Load Q (2048 B = 128 x 16B with S<2,4,3> swizzle), QS (32 i32), W (32 f32)
                        q_h = tid >> 2
                        q_c = tid & 3
                        q_c_swiz = q_c ^ ((q_h >> 1) & 3)
                        cp_async_cg_16b(
                            q_u8.iterator
                            + (
                                cutlass.Int64(row * 32 + q_h) * cutlass.Int64(64)
                                + cutlass.Int64(q_c * 16)
                            ),
                            s_q.iterator + (q_h * 64 + q_c_swiz * 16),
                        )
                        if tid < 32:
                            s_qs[tid] = qs_i32[row, tid]
                            weight = w_f32[row, tid]
                            if cutlass.const_expr(self.packed):
                                # Halve before the FMA so small weights round as in DeepGEMM.
                                if tid < 24:
                                    weight = weight * cutlass.Float32(0.5)
                            s_w[tid] = weight
                        else:
                            s_qs[tid] = cutlass.Int32(0)
                        cp_async_commit()
                        cp_async_wait_0()
                        cute.arch.sync_threads()

                        if warp == 0:
                            utccp_smem_warp_transpose(s_qs.iterator)
                            cute.arch.fence_view_async_shared()
                            cute.arch.sync_warp(-1)
                            cute.copy(cp_b, src_b, dst_b)
                            tmem_fence_before()
                        cute.arch.sync_threads()

                        cur = cutlass.Int32(0)
                        has_cut = cutlass.Int32(0)
                        cutoff_ord = cutlass.Uint32(0)

                        k_base = cutlass.Int32(0)
                        while k_base < end:
                            # Load 128 keys (128 x 64B = 512 x 16B = 4 x 16B per thread, S<2,4,3> swizzled)
                            for c4 in cutlass.range_constexpr(4):
                                lin16 = tid + c4 * 128
                                kl = lin16 >> 2
                                kc = lin16 & 3
                                kc_swiz = kc ^ ((kl >> 1) & 3)
                                dst_u8_off = kl * 64 + kc_swiz * 16
                                kg = k_base + kl
                                if kg < end:
                                    cp_async_cg_16b(
                                        k_u8.iterator
                                        + (
                                            cutlass.Int64(kg) * cutlass.Int64(64)
                                            + cutlass.Int64(kc * 16)
                                        ),
                                        s_k.iterator + dst_u8_off,
                                    )
                                else:
                                    off_i32 = dst_u8_off >> 2
                                    s_k_i32[off_i32] = cutlass.Int32(0)
                                    s_k_i32[off_i32 + 1] = cutlass.Int32(0)
                                    s_k_i32[off_i32 + 2] = cutlass.Int32(0)
                                    s_k_i32[off_i32 + 3] = cutlass.Int32(0)
                            kg_s = k_base + tid
                            if kg_s < end:
                                cp_async_ca_4b(ks_i32.iterator + kg_s, s_ks.iterator + tid)
                            else:
                                s_ks[tid] = cutlass.Int32(0)
                            cp_async_commit()
                            cp_async_wait_0()
                            cute.arch.sync_threads()

                            if warp == 0:
                                tmem_fence_after()
                                utccp_smem_warp_transpose(s_ks.iterator)
                                cute.arch.fence_view_async_shared()
                                cute.arch.sync_warp(-1)
                                cute.copy(cp_a, src_a, dst_a)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k0)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB_k0)
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc,
                                    tCrA[None, None, 0, 0],
                                    tCrB[None, None, 0, 0],
                                    tCtAcc,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k1)
                                tiled_mma.set(tcgen05.Field.SFB, tCtSFB_k1)
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc,
                                    tCrA[None, None, 1, 0],
                                    tCrB[None, None, 1, 0],
                                    tCtAcc,
                                )
                                with cute.arch.elect_one():
                                    tcgen05.commit(s_mbar.iterator)
                            mbar_wait(s_mbar.iterator, mbar_phase)
                            mbar_phase = mbar_phase ^ 1
                            tmem_fence_after()

                            # Load 32 exact FP32 head dots for key (k_base + tid)
                            row_addr = tmem_base + (cutlass.Uint32(warp * 32) << cutlass.Uint32(16))
                            dots = ldtm_x32(row_addr)
                            tmem_fence_before()

                            # Match refinement at the cutoff, including the final FP32 pairing.
                            acc0 = cutlass.Float32(0.0)
                            acc1 = cutlass.Float32(0.0)
                            acc2 = cutlass.Float32(0.0)
                            acc3 = cutlass.Float32(0.0)
                            for h in cutlass.range_constexpr(0, 32, 4):
                                acc0 = self._accumulate(acc0, dots[h], s_w[h], h)
                                acc1 = self._accumulate(acc1, dots[h + 1], s_w[h + 1], h + 1)
                                acc2 = self._accumulate(acc2, dots[h + 2], s_w[h + 2], h + 2)
                                acc3 = self._accumulate(acc3, dots[h + 3], s_w[h + 3], h + 3)
                            acc = (acc0 + acc2) + (acc1 + acc3)

                            ord32 = f32_to_ord32_nan_low(acc)
                            valid_k = (k_base + tid) < end
                            keep = valid_k & ((has_cut == 0) | u32_gt(ord32, cutoff_ord))

                            if tid == 0:
                                s_meta[6] = cur
                            cute.arch.sync_threads()

                            mk = cute.arch.vote_ballot_sync(keep)
                            if mk != cutlass.Uint32(0):
                                kb_off = cutlass.Int32(0)
                                if lane == 0:
                                    kb_off = smem_atomic_add_ret_i32(
                                        s_meta.iterator + 6, popc32(mk)
                                    )
                                kb_off = cute.arch.shuffle_sync(kb_off, 0)
                                if keep:
                                    dst_i = kb_off + popc32(mk & lt_mask)
                                    s_ord[dst_i] = ord32
                                    s_id[dst_i] = k_base + tid
                            cute.arch.sync_threads()
                            cur = s_meta[6]

                            is_last = (k_base + 128) >= end
                            if (cur >= 896) or (is_last and cur > 512):
                                # In-SMEM 4-pass 256-bin GVR exact radix-select: cur -> 512
                                cur_n = cur
                                rem = cutlass.Int32(512)
                                w_off = cutlass.Int32(0)
                                for pp in cutlass.range_constexpr(4):
                                    shift_b = cutlass.Uint32(24 - 8 * pp)
                                    if rem > 0:
                                        s_hist[tid] = cutlass.Int32(0)
                                        s_hist[tid + 128] = cutlass.Int32(0)
                                        cute.arch.sync_threads()

                                        i_p = tid
                                        while i_p < cur_n:
                                            ov = (
                                                cutlass.Uint32(s_ord[i_p])
                                                if (pp & 1) == 0
                                                else cutlass.Uint32(s_tmp_ord[i_p])
                                            )
                                            bb = cutlass.Int32(
                                                (ov >> shift_b) & cutlass.Uint32(255)
                                            )
                                            smem_atomic_add_i32(
                                                s_hist.iterator + bb, cutlass.Int32(1)
                                            )
                                            i_p = i_p + 128
                                        cute.arch.sync_threads()

                                        if warp == 0:
                                            c8p = cute.make_rmem_tensor((8,), cutlass.Int32)
                                            rp = cutlass.Int32(0)
                                            btp = cutlass.Int32(255) - lane * 8
                                            for j in cutlass.range_constexpr(8):
                                                rp = rp + s_hist[btp - j]
                                                c8p[j] = rp
                                            wtp = rp
                                            for sh in cutlass.range_constexpr(5):
                                                up = cute.arch.shuffle_sync_up(
                                                    wtp, offset=1 << sh, mask_and_clamp=0
                                                )
                                                if lane >= (1 << sh):
                                                    wtp = wtp + up
                                            bsp = wtp - rp
                                            mbp = cute.arch.vote_ballot_sync(wtp >= rem)
                                            lsbp = mbp & (cutlass.Uint32(0) - mbp)
                                            wlp = cutlass.Int32(31) - clz32(lsbp)
                                            if lane == wlp:
                                                bxp = btp - 7
                                                sbp = bsp + c8p[7]
                                                for j in cutlass.range_constexpr(8):
                                                    jj = 7 - j
                                                    if bsp + c8p[jj] >= rem:
                                                        bxp = btp - jj
                                                        sbp = bsp + c8p[jj]
                                                cntp = s_hist[bxp]
                                                abvp = sbp - cntp
                                                s_meta[0] = bxp
                                                s_meta[1] = abvp
                                                s_meta[2] = cntp
                                                s_meta[4] = w_off
                                                s_meta[5] = cutlass.Int32(0)
                                        cute.arch.sync_threads()

                                        bxp = s_meta[0]
                                        abvp = s_meta[1]
                                        cntp = s_meta[2]

                                        base_p = cutlass.Int32(0)
                                        while base_p < cur_n:
                                            i_p = base_p + tid
                                            v_p = i_p < cur_n
                                            ov = cutlass.Uint32(0)
                                            kv = cutlass.Int32(0)
                                            if v_p:
                                                if (pp & 1) == 0:
                                                    ov = cutlass.Uint32(s_ord[i_p])
                                                    kv = s_id[i_p]
                                                else:
                                                    ov = cutlass.Uint32(s_tmp_ord[i_p])
                                                    kv = s_tmp_id[i_p]
                                            bb = cutlass.Int32(
                                                (ov >> shift_b) & cutlass.Uint32(255)
                                            )
                                            g_p = v_p & (bb > bxp)
                                            e_p = v_p & (bb == bxp)
                                            mgp = cute.arch.vote_ballot_sync(g_p)
                                            if mgp != cutlass.Uint32(0):
                                                gbp = cutlass.Int32(0)
                                                if lane == 0:
                                                    gbp = smem_atomic_add_ret_i32(
                                                        s_meta.iterator + 4, popc32(mgp)
                                                    )
                                                gbp = cute.arch.shuffle_sync(gbp, 0)
                                                if g_p:
                                                    dp = gbp + popc32(mgp & lt_mask)
                                                    s_top_ord[dp] = ov
                                                    s_top_id[dp] = kv
                                            mep = cute.arch.vote_ballot_sync(e_p)
                                            if mep != cutlass.Uint32(0):
                                                ebp = cutlass.Int32(0)
                                                if lane == 0:
                                                    ebp = smem_atomic_add_ret_i32(
                                                        s_meta.iterator + 5, popc32(mep)
                                                    )
                                                ebp = cute.arch.shuffle_sync(ebp, 0)
                                                if e_p:
                                                    dstp = ebp + popc32(mep & lt_mask)
                                                    if (pp & 1) == 0:
                                                        s_tmp_ord[dstp] = ov
                                                        s_tmp_id[dstp] = kv
                                                    else:
                                                        s_ord[dstp] = ov
                                                        s_id[dstp] = kv
                                            base_p = base_p + 128
                                        cute.arch.sync_threads()
                                        w_off = w_off + abvp
                                        rem = rem - abvp
                                        cur_n = cntp

                                if rem > 0:
                                    # After 4 passes (pp=3 writes eq into s_ord/s_id!), fill remaining ties
                                    i_t = tid
                                    while i_t < rem:
                                        s_top_ord[w_off + i_t] = s_ord[i_t]
                                        s_top_id[w_off + i_t] = s_id[i_t]
                                        i_t = i_t + 128
                                cute.arch.sync_threads()

                                # Copy s_top[0..512) -> s_ord/s_id[0..512) and compute exact cutoff_ord = min
                                my_min = cutlass.Uint32(0xFFFFFFFF)
                                for j in cutlass.range_constexpr(4):
                                    idx = tid + j * 128
                                    vo = cutlass.Uint32(s_top_ord[idx])
                                    vi = s_top_id[idx]
                                    s_ord[idx] = vo
                                    s_id[idx] = vi
                                    if u32_lt(vo, my_min):
                                        my_min = vo
                                for sh in cutlass.range_constexpr(5):
                                    off_s = 16 >> sh
                                    o2 = cutlass.Uint32(cute.arch.shuffle_sync_bfly(my_min, off_s))
                                    if u32_lt(o2, my_min):
                                        my_min = o2
                                if lane == 0:
                                    s_hist[warp] = cutlass.Int32(my_min)
                                cute.arch.sync_threads()
                                cmin = cutlass.Uint32(s_hist[0])
                                for ww in cutlass.range_constexpr(1, 4):
                                    cw = cutlass.Uint32(s_hist[ww])
                                    if u32_lt(cw, cmin):
                                        cmin = cw
                                cutoff_ord = cmin
                                has_cut = cutlass.Int32(1)
                                cur = cutlass.Int32(512)
                                cute.arch.sync_threads()

                            k_base = k_base + 128

                        # Emit final 512 exact key IDs
                        for j in cutlass.range_constexpr(4):
                            idx = tid + j * 128
                            out_ids[row, idx] = s_id[idx]

                cute.arch.sync_threads()
                qi = qi + gdim

            cute.arch.sync_threads()
            if warp == 0:
                tmem_dealloc_cols(tmem_base, self.tmem_cols)


GvrV2ExactStreamFallback.kernel.set_name_prefix(
    GvrV2ExactStreamFallback.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
