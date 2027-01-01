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

"""Clean-Room Native GVR V2 Verify + Crossing-Bin Refinement Kernel.

Original B200 (SM100) CuTe DSL implementation for native GVR V2 prefill Top-512:
  - Step A (Verify): check global/row guards, bank overflow, and underflow (< 512).
    Short rows (end <= 512) emit exact [0..end) + (-1) padding directly.
    Any missed row appends to miss_queue for zero-host-sync exact fallback.
  - Step B (0.0-ULP Exact FP32 MXFP4 Rescore):
      1. 4096-bin raw12 histogram (aliased on 16 KB sA_pool) -> u12_512 cutoff.
      2. Harvest Phase B (u12 >= u12_512) + pre-buffer [u12_lo, u12_512) into s_kids.
      3. Single-stage 128x32x128 MXFP4 tcgen05 UMMA rescore of Phase B + Phase C
         with streaming 2x16 TMEM loads (<=64 regs/thread, 25.7 KB SMEM -> 8 CTAs/SM!).
      4. Early TMEM deallocation before Step C.
  - Step C (Authentic GVR V2 P4/P5/P6 Exact Crossing-Bin Refinement):
      - P4: 256-bin exact FP32 histogram over [smin_e, smax_e] in SMEM.
      - P5: High-to-low suffix scan -> crossing bin Bx, emit keys strictly > Bx,
        compact keys inside Bx into SMEM.
      - P6: Exact crossing-bin tie-aware refinement:
          * Fast path (in_bin <= 128, 99.9%+ of real rows): O(1)-barrier SMEM rank count.
          * Clustered-tie path (128 < in_bin <= 1024): 4-pass 8-bit MSB radix select in SMEM.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.typing import Float4E2M1FN, Float8E8M0FNU
from cutlass.cutlass_dsl import dsl_user_op

from tensorrt_llm._torch.kernels.blackwell.utils import (
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

from .primitives import (
    BANK_HEADER,
    clz32,
    cp_async_ca_4b,
    cp_async_ca_16b,
    cp_async_cg_16b,
    cp_async_commit,
    cp_async_wait_0,
    cvt_rm_f16_bits,
    f32_to_i32_floor,
    f32_to_ord32_exact,
    f32_to_u32,
    fence_mbar_init,
    ldg_v4_i32,
    ldtm_x16,
    mbar_init,
    mbar_wait,
    popc32,
    relu_f32,
    smem_atomic_add_i32,
    smem_atomic_add_ret_i32,
    tmem_alloc_cols,
    tmem_dealloc_cols,
    tmem_fence_after,
    tmem_fence_before,
    tmem_relinquish_alloc,
    u32_gt,
    u32_to_f32,
    utccp_smem_warp_transpose,
)


@dsl_user_op
def _sts_zero_v4(smem_ptr, *, loc=None, ip=None):
    addr = smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [addr],
        "st.shared.v4.u32 [$0], {0, 0, 0, 0};",
        "r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _global_atomic_add_ret_i32(gmem_ptr, val: cutlass.Int32, *, loc=None, ip=None):
    addr = gmem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
    return cutlass.Int32(
        llvm.inline_asm(
            ir.IntegerType.get_signless(32),
            [addr, cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _unpack_u12_kid(packed: cutlass.Int32, *, loc=None, ip=None):
    """Branchless unpack: raw12_u12 = r12 ^ (0xFFF if neg else 0x800) and 20-bit key_id."""
    p_u = cutlass.Uint32(packed.ir_value(loc=loc, ip=ip))
    r12 = (p_u >> cutlass.Uint32(20)) & cutlass.Uint32(0xFFF)
    neg = (r12 >> cutlass.Uint32(11)) & cutlass.Uint32(1)
    mask = cutlass.Uint32(0x800) | ((cutlass.Uint32(0) - neg) & cutlass.Uint32(0x7FF))
    u12 = cutlass.Int32((r12 ^ mask).ir_value(loc=loc, ip=ip))
    kid = packed & cutlass.Int32(0xFFFFF)
    return u12, kid


class GvrV2VerifyAndRefine:
    """Native GVR V2 Verify + Exact FP32 Rescore + P4/P5/P6 Crossing-Bin Refinement.

    SMEM budget: ~25.7 KB/CTA -> 8 CTAs/SM on Blackwell SM100 (matches 512/64 TMEM cols).
    """

    def __init__(
        self,
        num_banks: int = 4,
        kids_cap: int = 1536,
        kept_cap: int = 1024,
    ) -> None:
        assert num_banks in (4, 8, 16)
        self.num_banks = num_banks
        self.banks_per_warp = num_banks // 4
        self.kids_cap = kids_cap
        self.kept_cap = kept_cap
        self.mma_tiler_mn = (128, 32)
        self.mma_tiler = (128, 32, 128)
        self.sf_dtype = Float8E8M0FNU

    @cute.jit
    def __call__(
        self,
        k_u8: cute.Tensor,  # [N * 64] uint8
        ks_i32: cute.Tensor,  # [N] int32
        q_u8: cute.Tensor,  # [M * 32 * 64] uint8
        qs_i32: cute.Tensor,  # [M, 32] int32
        w_f32: cute.Tensor,  # [M, 32] float32
        ends_i32: cute.Tensor,  # [M] int32
        ladder_meta: cute.Tensor,  # [padded_rows, 4] float32
        cand_banks: cute.Tensor,  # [padded_rows, row_words] int32
        bad_key: cute.Tensor,  # [512] int32
        row_bad: cute.Tensor,  # [padded_rows] int32
        miss_queue: cute.Tensor,  # [M + 8] int32
        out_ids: cute.Tensor,  # [M, 512] int32
        num_q: cutlass.Int32,
        row_words: cutlass.Int32,
        span: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            Float4E2M1FN,
            Float4E2M1FN,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            self.sf_dtype,
            32,
            tcgen05.CtaGroup.ONE,
            self.mma_tiler_mn,
        )
        # 2-stage layout = 16 KB:
        #   Pass 1: full 16 KB = 4096-bin raw12 histogram (s_hist)
        #   Step B: stage 0 (0..8 KB) = 1-stage sA; stage 1 (8..16 KB) = s_kept_val[1024] + s_kept_id[1024]
        #   Step C: stage 0 = h256[256] + cross_ord[1024]; stage 1 = s_kept_val + s_kept_id; s_kids = cross_id[1024]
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
        tmem_sfa_layout = cute.append(tsfa_r3, cute.make_layout(1, stride=0))
        tmem_sfb_layout = cute.append(tsfb_r3, cute.make_layout(1, stride=0))
        sf_k_step = cute.size(tsfa_r3, mode=[2]) // 2

        self.kernel(
            tiled_mma,
            k_u8,
            ks_i32,
            q_u8,
            qs_i32,
            w_f32,
            ends_i32,
            ladder_meta,
            cand_banks,
            bad_key,
            row_bad,
            miss_queue,
            out_ids,
            num_q,
            row_words,
            span,
            a_smem_layout,
            b_smem_layout,
            tmem_sfa_layout,
            tmem_sfb_layout,
            sfa_c,
            sfb_c,
            sf_k_step,
        ).launch(
            grid=(num_q, 1, 1),
            block=(128, 1, 1),
            cluster=(1, 1, 1),
            min_blocks_per_mp=8,
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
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
        ladder_meta: cute.Tensor,
        cand_banks: cute.Tensor,
        bad_key: cute.Tensor,
        row_bad: cute.Tensor,
        miss_queue: cute.Tensor,
        out_ids: cute.Tensor,
        num_q: cutlass.Int32,
        row_words: cutlass.Int32,
        span: cutlass.Int32,
        a_smem_layout: cute.ComposedLayout,
        b_smem_layout: cute.ComposedLayout,
        tmem_sfa_layout: cute.Layout,
        tmem_sfb_layout: cute.Layout,
        sfa_c: cute.Layout,
        sfb_c: cute.Layout,
        sf_k_step: cutlass.Constexpr[int],
    ):
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        warp = tid >> 5
        lane = tid & 31
        lt_mask = (cutlass.Uint32(1) << lane) - cutlass.Uint32(1)

        smem = utils.SmemAllocator()
        # Total SMEM ~25.7 KB -> 8 CTAs/SM on B200!
        sA = smem.allocate_tensor(
            Float4E2M1FN, a_smem_layout.outer, 128, swizzle=a_smem_layout.inner
        )
        sB = smem.allocate_tensor(
            Float4E2M1FN, b_smem_layout.outer, 128, swizzle=b_smem_layout.inner
        )
        sSFA = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)), 512)
        sSFB = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)), 512)
        s_kids = smem.allocate_tensor(cutlass.Int32, cute.make_layout((self.kids_cap,)), 16)
        s_w = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32,)), 16)
        s_bank_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((16,)), 16)
        s_meta = smem.allocate_tensor(cutlass.Int32, cute.make_layout((16,)), 16)
        s_mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), 16)
        s_tmem_addr = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((4,)), 16)

        # Preload Q/W/ends while waiting for Stage-1 PDL tail!
        end_q = ends_i32[row]
        is_short = end_q <= 512

        if not is_short:
            q_h = tid >> 2
            q_c = tid & 3
            q_c_swiz = q_c ^ ((q_h >> 1) & 3)
            sB_u8 = cute.recast_tensor(sB, cutlass.Uint8)
            cp_async_cg_16b(
                q_u8.iterator
                + (cutlass.Int64(row * 32 + q_h) * cutlass.Int64(64) + cutlass.Int64(q_c * 16)),
                sB_u8.iterator + (q_h * 64 + q_c_swiz * 16),
            )
            cp_async_commit()
            if tid < 32:
                sSFB[tid] = qs_i32[row, tid]
                wv = w_f32[row, tid]
                s_w[tid] = wv
                aw = wv if wv >= cutlass.Float32(0.0) else -wv
                for sh in cutlass.range_constexpr(5):
                    aw = aw + cute.arch.shuffle_sync_bfly(aw, offset=1 << sh)
                if tid == 0:
                    s_meta[7] = cutlass.Int32(
                        f32_to_u32(
                            aw * cutlass.Float32(2.0e-6) + cutlass.Float32(1.0e-3)
                        ).ir_value()
                    )
            else:
                sSFB[tid] = cutlass.Int32(0)

        # All candidate loads must follow completion of the streaming grid.
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()
            griddepcontrol_launch_dependents()

        # =====================================================================
        # Step A: Short-row fast emit OR GVR V2 Verification
        # =====================================================================
        if is_short:
            for k_i in cutlass.range_constexpr(4):
                pos = k_i * 128 + tid
                out_ids[row, pos] = pos if pos < end_q else cutlass.Int32(-1)
        else:
            if tid < 16:
                s_bank_cnt[tid] = cutlass.Int32(0)
                if tid != 7:
                    s_meta[tid] = cutlass.Int32(0)
            if tid < self.num_banks:
                s_bank_cnt[tid] = cand_banks[row, tid]
            cute.arch.sync_threads()

            if warp == 0:
                bc_l = s_bank_cnt[lane] if lane < self.num_banks else cutlass.Int32(0)
                ovf_l = (
                    cutlass.Int32(1)
                    if ((lane < self.num_banks) & (bc_l > span))
                    else cutlass.Int32(0)
                )
                tot_c = bc_l
                tot_o = ovf_l
                for sh in cutlass.range_constexpr(5):
                    tot_c = tot_c + cute.arch.shuffle_sync_bfly(tot_c, offset=1 << sh)
                    tot_o = tot_o | cute.arch.shuffle_sync_bfly(tot_o, offset=1 << sh)
                if lane == 0:
                    s_meta[0] = tot_c
                    s_meta[1] = tot_o
            cute.arch.sync_threads()

            raw_cands = s_meta[0]
            bank_ovf = s_meta[1]
            is_miss = (bad_key[0] != 0) | (row_bad[row] != 0) | (bank_ovf != 0) | (raw_cands < 512)
            row_ok = cutlass.Int32(0)

            if not is_miss:
                # Allocate 64 TMEM cols and IMMEDIATELY relinquish alloc permit -> 8 CTAs/SM!
                if warp == 0:
                    tmem_alloc_cols(s_tmem_addr.iterator, 64)
                    tmem_relinquish_alloc()
                if tid == 0:
                    mbar_init(s_mbar.iterator, cutlass.Int32(1))
                    fence_mbar_init()

                # Zero 4096-bin raw12 histogram aliased on full 16 KB sA
                sA_i32 = cute.make_tensor(
                    cute.recast_ptr(sA.iterator, dtype=cutlass.Int32),
                    cute.make_layout((4096,)),
                )
                for j in cutlass.range_constexpr(8):
                    _sts_zero_v4(sA_i32.iterator + ((j * 128 + tid) << 2))
                cute.arch.sync_threads()

                # -------------------------------------------------------------
                # Step B Pass 1: 4096-bin raw12 histogram via LDG.128
                # -------------------------------------------------------------
                row_base_ptr = cand_banks.iterator + (row * row_words + BANK_HEADER)
                for bi in cutlass.range_constexpr(self.banks_per_warp):
                    b = warp * self.banks_per_warp + bi
                    bc = s_bank_cnt[b]
                    b_ptr = row_base_ptr + b * span
                    bc4 = bc >> 2
                    base4 = cutlass.Int32(0)
                    while base4 < bc4:
                        i0 = base4 + lane
                        if i0 < bc4:
                            e0, e1, e2, e3 = ldg_v4_i32(b_ptr + (i0 << 2))
                            u0, _ = _unpack_u12_kid(e0)
                            u1, _ = _unpack_u12_kid(e1)
                            u2, _ = _unpack_u12_kid(e2)
                            u3, _ = _unpack_u12_kid(e3)
                            smem_atomic_add_i32(sA_i32.iterator + u0, cutlass.Int32(1))
                            smem_atomic_add_i32(sA_i32.iterator + u1, cutlass.Int32(1))
                            smem_atomic_add_i32(sA_i32.iterator + u2, cutlass.Int32(1))
                            smem_atomic_add_i32(sA_i32.iterator + u3, cutlass.Int32(1))
                        base4 = base4 + 32
                    tail_i = (bc4 << 2) + lane
                    if tail_i < bc:
                        ut, _ = _unpack_u12_kid(cand_banks[row, BANK_HEADER + b * span + tail_i])
                        smem_atomic_add_i32(sA_i32.iterator + ut, cutlass.Int32(1))
                cute.arch.sync_threads()

                # Bank-conflict-free suffix scan of 4096-bin raw12 histogram (4 warps x 1024 bins)
                w_hi = cutlass.Int32(4095) - warp * 1024
                t_sum = cutlass.Int32(0)
                for j in cutlass.range_constexpr(32):
                    t_sum = t_sum + sA_i32[w_hi - j * 32 - lane]
                for sh in cutlass.range_constexpr(5):
                    t_sum = t_sum + cute.arch.shuffle_sync_bfly(t_sum, offset=1 << sh)
                if lane == 0:
                    s_meta[8 + warp] = t_sum
                cute.arch.sync_threads()

                w_base = cutlass.Int32(0)
                for wp in cutlass.range_constexpr(4):
                    if wp < warp:
                        w_base = w_base + s_meta[8 + wp]
                w_tot = s_meta[8 + warp]
                if (w_base < 512) & (w_base + w_tot >= 512):
                    run_c = w_base
                    found = cutlass.Int32(0)
                    j = cutlass.Int32(0)
                    while (j < 32) & (found == 0):
                        idx_b = w_hi - j * 32 - lane
                        v_b = sA_i32[idx_b]
                        if cute.arch.vote_ballot_sync(v_b != 0) != cutlass.Uint32(0):
                            ps = v_b
                            for sh in cutlass.range_constexpr(5):
                                up = cute.arch.shuffle_sync_up(ps, offset=1 << sh, mask_and_clamp=0)
                                if lane >= (1 << sh):
                                    ps = ps + up
                            c_tot = cute.arch.shuffle_sync(ps, 31)
                            if run_c + c_tot >= 512:
                                m_hit = cute.arch.vote_ballot_sync((run_c + ps) >= 512)
                                lsb_h = m_hit & (cutlass.Uint32(0) - m_hit)
                                wl_h = cutlass.Int32(31) - clz32(lsb_h)
                                if lane == wl_h:
                                    s_meta[2] = idx_b
                                    s_meta[3] = run_c + ps
                                found = cutlass.Int32(1)
                            else:
                                run_c = run_c + c_tot
                        j = j + 1
                cute.arch.sync_threads()

                u12_512 = s_meta[2]
                b_total = s_meta[3]
                tmem_base_u32 = s_tmem_addr[0]

                if b_total <= self.kept_cap:
                    # ---------------------------------------------------------
                    # Step B Pass 2: Parallel warp-0 data-adaptive u12_lo from s_hist
                    # Pre-buffer up to 64 bins in two warp scans, subject to kids_cap.
                    # If the certified cutoff falls below this window, reread the banks.
                    # ---------------------------------------------------------
                    if warp == 0:
                        avail = self.kids_cap - b_total
                        u_a = u12_512 - 1 - lane
                        c_a = sA_i32[u_a] if u_a >= 0 else cutlass.Int32(0)
                        ps_a = c_a
                        for sh in cutlass.range_constexpr(5):
                            up = cute.arch.shuffle_sync_up(ps_a, offset=1 << sh, mask_and_clamp=0)
                            if lane >= (1 << sh):
                                ps_a = ps_a + up
                        tot_a = cute.arch.shuffle_sync(ps_a, 31)
                        if (tot_a <= avail) & (u12_512 > 32):
                            u_b = u12_512 - 33 - lane
                            c_b = sA_i32[u_b] if u_b >= 0 else cutlass.Int32(0)
                            ps_b = c_b
                            for sh in cutlass.range_constexpr(5):
                                up = cute.arch.shuffle_sync_up(
                                    ps_b, offset=1 << sh, mask_and_clamp=0
                                )
                                if lane >= (1 << sh):
                                    ps_b = ps_b + up
                            m_ok = cute.arch.vote_ballot_sync(
                                (u_b >= 0) & ((tot_a + ps_b) <= avail)
                            )
                            n_b = popc32(m_ok)
                            if lane == 0:
                                u_lo_val = u12_512 - 32 - n_b
                                if u_lo_val < 0:
                                    u_lo_val = cutlass.Int32(0)
                                s_meta[4] = u_lo_val
                                s_meta[5] = cutlass.Int32(0)
                                s_meta[6] = b_total
                        else:
                            m_ok = cute.arch.vote_ballot_sync((u_a >= 0) & (ps_a <= avail))
                            n_a = popc32(m_ok)
                            if lane == 0:
                                u_lo_val = u12_512 - n_a
                                if u_lo_val < 0:
                                    u_lo_val = cutlass.Int32(0)
                                s_meta[4] = u_lo_val
                                s_meta[5] = cutlass.Int32(0)
                                s_meta[6] = b_total
                    cute.arch.sync_threads()
                    u12_lo = s_meta[4]

                    for bi in cutlass.range_constexpr(self.banks_per_warp):
                        b = warp * self.banks_per_warp + bi
                        bc = s_bank_cnt[b]
                        b_ptr = row_base_ptr + b * span
                        bc4 = bc >> 2
                        base4 = cutlass.Int32(0)
                        while base4 < bc4:
                            i0 = base4 + lane
                            p0 = i0 < bc4
                            e0, e1, e2, e3 = (
                                ldg_v4_i32(b_ptr + (i0 << 2))
                                if p0
                                else (
                                    cutlass.Int32(0),
                                    cutlass.Int32(0),
                                    cutlass.Int32(0),
                                    cutlass.Int32(0),
                                )
                            )
                            u0, k0 = _unpack_u12_kid(e0)
                            u1, k1 = _unpack_u12_kid(e1)
                            u2, k2 = _unpack_u12_kid(e2)
                            u3, k3 = _unpack_u12_kid(e3)

                            hb0 = p0 & (u0 >= u12_512)
                            hb1 = p0 & (u1 >= u12_512)
                            hb2 = p0 & (u2 >= u12_512)
                            hb3 = p0 & (u3 >= u12_512)
                            hc0 = p0 & (u0 >= u12_lo) & (u0 < u12_512)
                            hc1 = p0 & (u1 >= u12_lo) & (u1 < u12_512)
                            hc2 = p0 & (u2 >= u12_lo) & (u2 < u12_512)
                            hc3 = p0 & (u3 >= u12_lo) & (u3 < u12_512)

                            mb = (
                                cutlass.Int32(hb0)
                                + cutlass.Int32(hb1)
                                + cutlass.Int32(hb2)
                                + cutlass.Int32(hb3)
                            )
                            mc = (
                                cutlass.Int32(hc0)
                                + cutlass.Int32(hc1)
                                + cutlass.Int32(hc2)
                                + cutlass.Int32(hc3)
                            )
                            if cute.arch.vote_ballot_sync((mb | mc) != 0) != cutlass.Uint32(0):
                                wp_b = mb
                                wp_c = mc
                                for sh in cutlass.range_constexpr(5):
                                    ub = cute.arch.shuffle_sync_up(
                                        wp_b, offset=1 << sh, mask_and_clamp=0
                                    )
                                    uc = cute.arch.shuffle_sync_up(
                                        wp_c, offset=1 << sh, mask_and_clamp=0
                                    )
                                    if lane >= (1 << sh):
                                        wp_b = wp_b + ub
                                        wp_c = wp_c + uc
                                base_b = cutlass.Int32(0)
                                base_c = cutlass.Int32(0)
                                if lane == 31:
                                    if wp_b > 0:
                                        base_b = smem_atomic_add_ret_i32(s_meta.iterator + 5, wp_b)
                                    if wp_c > 0:
                                        base_c = smem_atomic_add_ret_i32(s_meta.iterator + 6, wp_c)
                                base_b = cute.arch.shuffle_sync(base_b, 31)
                                base_c = cute.arch.shuffle_sync(base_c, 31)
                                pb = base_b + (wp_b - mb)
                                pc = base_c + (wp_c - mc)
                                if hb0:
                                    s_kids[pb] = k0
                                    pb = pb + 1
                                elif hc0:
                                    if pc < self.kids_cap:
                                        s_kids[pc] = (u0 << 20) | k0
                                    pc = pc + 1
                                if hb1:
                                    s_kids[pb] = k1
                                    pb = pb + 1
                                elif hc1:
                                    if pc < self.kids_cap:
                                        s_kids[pc] = (u1 << 20) | k1
                                    pc = pc + 1
                                if hb2:
                                    s_kids[pb] = k2
                                    pb = pb + 1
                                elif hc2:
                                    if pc < self.kids_cap:
                                        s_kids[pc] = (u2 << 20) | k2
                                    pc = pc + 1
                                if hb3:
                                    s_kids[pb] = k3
                                elif hc3:
                                    if pc < self.kids_cap:
                                        s_kids[pc] = (u3 << 20) | k3
                            base4 = base4 + 32
                        tail_i = (bc4 << 2) + lane
                        valid_t = tail_i < bc
                        et = (
                            cand_banks[row, BANK_HEADER + b * span + tail_i]
                            if valid_t
                            else cutlass.Int32(0)
                        )
                        ut, kt = _unpack_u12_kid(et)
                        hbt = valid_t & (ut >= u12_512)
                        hct = valid_t & (ut >= u12_lo) & (ut < u12_512)
                        mbt = cute.arch.vote_ballot_sync(hbt)
                        if mbt != cutlass.Uint32(0):
                            bw_i = cutlass.Int32(0)
                            if lane == 0:
                                bw_i = smem_atomic_add_ret_i32(s_meta.iterator + 5, popc32(mbt))
                            bw_i = cute.arch.shuffle_sync(bw_i, 0)
                            if hbt:
                                s_kids[bw_i + popc32(mbt & lt_mask)] = kt
                        mct = cute.arch.vote_ballot_sync(hct)
                        if mct != cutlass.Uint32(0):
                            cw_i = cutlass.Int32(0)
                            if lane == 0:
                                cw_i = smem_atomic_add_ret_i32(s_meta.iterator + 6, popc32(mct))
                            cw_i = cute.arch.shuffle_sync(cw_i, 0)
                            if hct:
                                p_ct = cw_i + popc32(mct & lt_mask)
                                if p_ct < self.kids_cap:
                                    s_kids[p_ct] = (ut << 20) | kt

                    # Setup TMEM & SFB once (s_hist is now dead!)
                    tmem_ptr = cute.make_ptr(
                        cutlass.Float32, tmem_base_u32, cute.AddressSpace.tmem, assumed_align=16
                    )
                    acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
                    tCtAcc = cute.make_tensor(tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
                    tCtSFA = cute.make_tensor(
                        cute.recast_ptr(tmem_ptr + 32, dtype=self.sf_dtype), tmem_sfa_layout
                    )
                    tCtSFB = cute.make_tensor(
                        cute.recast_ptr(tmem_ptr + 40, dtype=self.sf_dtype), tmem_sfb_layout
                    )
                    tCrA = tiled_mma.make_fragment_A(sA)
                    tCrB = tiled_mma.make_fragment_B(sB)
                    copy_atom_s2t = cute.make_copy_atom(
                        tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), self.sf_dtype
                    )
                    cp_async_wait_0()  # ensure initial sB Q prefetch has landed!
                    if warp == 0:
                        utccp_smem_warp_transpose(sSFB.iterator)
                        cute.arch.fence_view_async_shared()
                        cute.arch.sync_warp(-1)
                        sSFB_u8 = cute.recast_tensor(sSFB, Float8E8M0FNU)
                        sSFB_ch = cute.make_tensor(sSFB_u8.iterator, sfb_c)
                        tCsSFB_f = cute.filter_zeros(sSFB_ch)
                        tCtSFB_f = cute.filter_zeros(tCtSFB)
                        tc_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFB_f)
                        th_sfb = tc_sfb.get_slice(0)
                        cute.copy(
                            tc_sfb,
                            tcgen05.get_s2t_smem_desc_tensor(tc_sfb, th_sfb.partition_S(tCsSFB_f)),
                            th_sfb.partition_D(tCtSFB_f),
                        )
                        tmem_fence_before()
                    cute.arch.sync_threads()

                    # Alias s_kept_val[1024] & s_kept_id[1024] onto sA stage 1 (bytes 8192..16384)!
                    # Step B UMMA only uses sA stage 0 (bytes 0..8192) -> ZERO overlap!
                    s_kept_val = cute.make_tensor(
                        cute.recast_ptr(sA_i32.iterator + 2048, dtype=cutlass.Float32),
                        cute.make_layout((self.kept_cap,)),
                    )
                    s_kept_id = cute.make_tensor(
                        sA_i32.iterator + 3072,
                        cute.make_layout((self.kept_cap,)),
                    )

                    # ---------------------------------------------------------
                    # Step B: Single-stage 0.0-ULP Exact FP32 MXFP4 Rescore
                    #   (8 CTAs/SM hides cp.async latency while slashing regs!)
                    # ---------------------------------------------------------
                    sA_u8 = cute.recast_tensor(sA, cutlass.Uint8)
                    grp = lane >> 2
                    sub = lane & 3
                    lo_end = s_meta[6]
                    batch_cnt = s_meta[5]  # == b_total
                    out_cnt = cutlass.Int32(0)
                    out_ovf = cutlass.Int32(0)
                    tau_b_min = cutlass.Float32(-3.402823466e38)
                    mbar_phase = cutlass.Int32(0)
                    phase = cutlass.Int32(0)
                    t_row_off = cutlass.Uint32((warp * 32) << 16)
                    t_ld_lo = tmem_base_u32 + t_row_off
                    t_ld_hi = t_ld_lo + cutlass.Uint32(16)
                    sub_margin = u32_to_f32(cutlass.Uint32(s_meta[7]))

                    while phase < 2:
                        n_tiles = (batch_cnt + 127) >> 7
                        if (n_tiles > 0) & (out_ovf == 0):
                            # Prefetch tile 0 into sA + sSFA
                            valid_k = tid < batch_cnt
                            k_id = s_kids[tid] if valid_k else cutlass.Int32(0)
                            for g in cutlass.range_constexpr(4):
                                src_l = g * 8 + grp
                                row_s = warp * 32 + src_l
                                k_g = cute.arch.shuffle_sync(k_id, src_l)
                                sw = sub ^ ((row_s >> 1) & 3)
                                cp_async_ca_16b(
                                    k_u8.iterator
                                    + (
                                        cutlass.Int64(k_g) * cutlass.Int64(64)
                                        + cutlass.Int64(sub * 16)
                                    ),
                                    sA_u8.iterator + (row_s * 64 + sw * 16),
                                )
                            cp_async_ca_4b(ks_i32.iterator + k_id, sSFA.iterator + tid)
                            cp_async_commit()

                            for t_idx in range(n_tiles):
                                k_off = t_idx * 128
                                cp_async_wait_0()
                                cute.arch.sync_threads()

                                if warp == 0:
                                    tmem_fence_after()
                                    utccp_smem_warp_transpose(sSFA.iterator)
                                    cute.arch.fence_view_async_shared()
                                    cute.arch.sync_warp(-1)
                                    sSFA_u8 = cute.recast_tensor(sSFA, Float8E8M0FNU)
                                    sSFA_ch = cute.make_tensor(sSFA_u8.iterator, sfa_c)
                                    tCsSFA_f = cute.filter_zeros(sSFA_ch)
                                    tCtSFA_f = cute.filter_zeros(tCtSFA)
                                    tc_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_f)
                                    th_sfa = tc_sfa.get_slice(0)
                                    cute.copy(
                                        tc_sfa,
                                        tcgen05.get_s2t_smem_desc_tensor(
                                            tc_sfa, th_sfa.partition_S(tCsSFA_f)
                                        ),
                                        th_sfa.partition_D(tCtSFA_f),
                                    )
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                    for kb in cutlass.range_constexpr(2):
                                        tCtSFA_k = cute.slice_(
                                            tCtSFA, (None, None, kb * sf_k_step, None)
                                        )
                                        tCtSFB_k = cute.slice_(
                                            tCtSFB, (None, None, kb * sf_k_step, None)
                                        )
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
                                    with cute.arch.elect_one():
                                        tcgen05.commit(s_mbar.iterator)

                                mbar_wait(s_mbar.iterator, mbar_phase)
                                tmem_fence_after()
                                mbar_phase = mbar_phase ^ 1

                                # UMMA is done reading sA + sSFA: immediately prefetch tile t+1
                                # so its L2/DRAM latency overlaps 100% with LDTM + 32x FP32 FMA!
                                nxt_t = t_idx + 1
                                k_id_nxt = cutlass.Int32(0)
                                valid_nxt = False
                                if nxt_t < n_tiles:
                                    nxt_off = nxt_t * 128
                                    valid_nxt = (nxt_off + tid) < batch_cnt
                                    k_id_nxt = (
                                        s_kids[nxt_off + tid] if valid_nxt else cutlass.Int32(0)
                                    )
                                    for g in cutlass.range_constexpr(4):
                                        src_l = g * 8 + grp
                                        row_s = warp * 32 + src_l
                                        k_g = cute.arch.shuffle_sync(k_id_nxt, src_l)
                                        sw = sub ^ ((row_s >> 1) & 3)
                                        cp_async_ca_16b(
                                            k_u8.iterator
                                            + (
                                                cutlass.Int64(k_g) * cutlass.Int64(64)
                                                + cutlass.Int64(sub * 16)
                                            ),
                                            sA_u8.iterator + (row_s * 64 + sw * 16),
                                        )
                                    cp_async_ca_4b(ks_i32.iterator + k_id_nxt, sSFA.iterator + tid)
                                    cp_async_commit()

                                # Match the four FP32 accumulation chains and final pairings of the reference.
                                d_lo = ldtm_x16(t_ld_lo)
                                acc0 = cutlass.Float32(0.0)
                                acc1 = cutlass.Float32(0.0)
                                acc2 = cutlass.Float32(0.0)
                                acc3 = cutlass.Float32(0.0)
                                for h in cutlass.range_constexpr(0, 16, 4):
                                    acc0 = acc0 + relu_f32(d_lo[h + 0]) * s_w[h + 0]
                                    acc1 = acc1 + relu_f32(d_lo[h + 1]) * s_w[h + 1]
                                    acc2 = acc2 + relu_f32(d_lo[h + 2]) * s_w[h + 2]
                                    acc3 = acc3 + relu_f32(d_lo[h + 3]) * s_w[h + 3]
                                d_hi = ldtm_x16(t_ld_hi)
                                tmem_fence_before()
                                for h in cutlass.range_constexpr(0, 16, 4):
                                    acc0 = acc0 + relu_f32(d_hi[h + 0]) * s_w[h + 16]
                                    acc1 = acc1 + relu_f32(d_hi[h + 1]) * s_w[h + 17]
                                    acc2 = acc2 + relu_f32(d_hi[h + 2]) * s_w[h + 18]
                                    acc3 = acc3 + relu_f32(d_hi[h + 3]) * s_w[h + 19]
                                acc = (acc0 + acc2) + (acc1 + acc3)

                                if phase == 0:
                                    if valid_k:
                                        idx_out = k_off + tid
                                        s_kept_val[idx_out] = acc
                                        s_kept_id[idx_out] = k_id
                                else:
                                    # Phase B already holds at least 512 keys at or above this
                                    # lower bound. Ties from C cannot improve the selected scores.
                                    keep_c = valid_k & (acc > tau_b_min)
                                    m_keep = cute.arch.vote_ballot_sync(keep_c)
                                    if m_keep != cutlass.Uint32(0):
                                        wb = cutlass.Int32(0)
                                        if lane == 0:
                                            wb = smem_atomic_add_ret_i32(
                                                s_meta.iterator + 6, popc32(m_keep)
                                            )
                                        wb = cute.arch.shuffle_sync(wb, 0)
                                        if keep_c:
                                            dst = wb + popc32(m_keep & lt_mask)
                                            if dst < self.kept_cap:
                                                s_kept_val[dst] = acc
                                                s_kept_id[dst] = k_id
                                k_id = k_id_nxt
                                valid_k = valid_nxt
                            cute.arch.sync_threads()
                            if phase == 1:
                                out_cnt = s_meta[6]
                                if out_cnt > self.kept_cap:
                                    out_ovf = cutlass.Int32(1)

                        if phase == 0:
                            out_cnt = batch_cnt
                            # Exact 0-ULP lower bound tau_512_lb <= exact 512th score in Phase B!
                            l_min = cutlass.Float32(3.402823466e38)
                            l_max = cutlass.Float32(-3.402823466e38)
                            idx_m = tid
                            while idx_m < out_cnt:
                                vm = s_kept_val[idx_m]
                                if vm < l_min:
                                    l_min = vm
                                if vm > l_max:
                                    l_max = vm
                                idx_m = idx_m + 128
                            for sh in cutlass.range_constexpr(5):
                                om = cute.arch.shuffle_sync_bfly(l_min, offset=1 << sh)
                                ox = cute.arch.shuffle_sync_bfly(l_max, offset=1 << sh)
                                if om < l_min:
                                    l_min = om
                                if ox > l_max:
                                    l_max = ox
                            if lane == 0:
                                s_meta[8 + warp] = cutlass.Int32(f32_to_u32(l_min).ir_value())
                                s_meta[12 + warp] = cutlass.Int32(f32_to_u32(l_max).ir_value())
                            cute.arch.sync_threads()
                            smin_b = u32_to_f32(cutlass.Uint32(s_meta[8]))
                            smax_b = u32_to_f32(cutlass.Uint32(s_meta[12]))
                            for ww in cutlass.range_constexpr(1, 4):
                                vw = u32_to_f32(cutlass.Uint32(s_meta[8 + ww]))
                                vx = u32_to_f32(cutlass.Uint32(s_meta[12 + ww]))
                                if vw < smin_b:
                                    smin_b = vw
                                if vx > smax_b:
                                    smax_b = vx
                            tau_b_min = smin_b
                            span_b = smax_b - smin_b
                            if (out_cnt > 512) & (span_b > cutlass.Float32(0.0)):
                                # 1-pass 256-bin hist in free sA_i32[0..256) -> tighten tau to exact 512th bin min!
                                sA_i32[tid] = cutlass.Int32(0)
                                sA_i32[tid + 128] = cutlass.Int32(0)
                                cute.arch.sync_threads()
                                inv_b = cutlass.Float32(256.0) / span_b
                                idx_m = tid
                                while idx_m < out_cnt:
                                    vm = s_kept_val[idx_m]
                                    bb = f32_to_i32_floor((vm - smin_b) * inv_b)
                                    if bb < 0:
                                        bb = cutlass.Int32(0)
                                    if bb > 255:
                                        bb = cutlass.Int32(255)
                                    smem_atomic_add_i32(sA_i32.iterator + bb, cutlass.Int32(1))
                                    idx_m = idx_m + 128
                                cute.arch.sync_threads()
                                if warp == 0:
                                    run_b = cutlass.Int32(0)
                                    fnd_b = cutlass.Int32(0)
                                    jb = cutlass.Int32(0)
                                    while (jb < 8) & (fnd_b == 0):
                                        idx_bb = cutlass.Int32(255) - jb * 32 - lane
                                        v_bb = sA_i32[idx_bb]
                                        if cute.arch.vote_ballot_sync(v_bb != 0) != cutlass.Uint32(
                                            0
                                        ):
                                            ps_bb = v_bb
                                            for sh in cutlass.range_constexpr(5):
                                                up = cute.arch.shuffle_sync_up(
                                                    ps_bb, offset=1 << sh, mask_and_clamp=0
                                                )
                                                if lane >= (1 << sh):
                                                    ps_bb = ps_bb + up
                                            ct_bb = cute.arch.shuffle_sync(ps_bb, 31)
                                            if run_b + ct_bb >= 512:
                                                mbb = cute.arch.vote_ballot_sync(
                                                    (run_b + ps_bb) >= 512
                                                )
                                                lsbb = mbb & (cutlass.Uint32(0) - mbb)
                                                wlb = cutlass.Int32(31) - clz32(lsbb)
                                                if lane == wlb:
                                                    s_meta[0] = idx_bb
                                                fnd_b = cutlass.Int32(1)
                                            else:
                                                run_b = run_b + ct_bb
                                        jb = jb + 1
                                cute.arch.sync_threads()
                                bxb = s_meta[0]
                                # Exact 0-ULP min over all Phase-B keys in bins >= bxb (at least 512 keys!)
                                t512 = cutlass.Float32(3.402823466e38)
                                idx_m = tid
                                while idx_m < out_cnt:
                                    vm = s_kept_val[idx_m]
                                    bb = f32_to_i32_floor((vm - smin_b) * inv_b)
                                    if bb < 0:
                                        bb = cutlass.Int32(0)
                                    if bb > 255:
                                        bb = cutlass.Int32(255)
                                    if (bb >= bxb) & (vm < t512):
                                        t512 = vm
                                    idx_m = idx_m + 128
                                for sh in cutlass.range_constexpr(5):
                                    om = cute.arch.shuffle_sync_bfly(t512, offset=1 << sh)
                                    if om < t512:
                                        t512 = om
                                if lane == 0:
                                    s_meta[8 + warp] = cutlass.Int32(f32_to_u32(t512).ir_value())
                                cute.arch.sync_threads()
                                tau_b_min = u32_to_f32(cutlass.Uint32(s_meta[8]))
                                for ww in cutlass.range_constexpr(1, 4):
                                    vw = u32_to_f32(cutlass.Uint32(s_meta[8 + ww]))
                                    if vw < tau_b_min:
                                        tau_b_min = vw

                            # Deterministic exactness certificate:
                            # verify cvt_rm_f16(tau_b_min - sub_margin) >= tau16_s1.
                            # Guarantees NO rejected key can have exact score >= tau_b_min (even ties!).
                            h16_ts = cvt_rm_f16_bits(tau_b_min - sub_margin)
                            t16_s1 = f32_to_u32(ladder_meta[row, 3]) & cutlass.Uint32(0xFFFF)
                            h16_c = (
                                cutlass.Uint32(0)
                                if (h16_ts & cutlass.Uint32(0x7FFF)) == cutlass.Uint32(0)
                                else h16_ts
                            )
                            t16_c = (
                                cutlass.Uint32(0)
                                if (t16_s1 & cutlass.Uint32(0x7FFF)) == cutlass.Uint32(0)
                                else t16_s1
                            )
                            ord_ts = h16_c ^ (
                                cutlass.Uint32(0xFFFF)
                                if (h16_c & cutlass.Uint32(0x8000)) != cutlass.Uint32(0)
                                else cutlass.Uint32(0x8000)
                            )
                            ord_s1 = t16_c ^ (
                                cutlass.Uint32(0xFFFF)
                                if (t16_c & cutlass.Uint32(0x8000)) != cutlass.Uint32(0)
                                else cutlass.Uint32(0x8000)
                            )
                            if u32_gt(ord_s1, ord_ts):
                                out_ovf = cutlass.Int32(1)
                                phase = cutlass.Int32(2)
                            else:
                                # Certified exact Phase C raw12 lower bound: ord16 >> 4 is monotone;
                                # for +-0.0, lower to 0x7FF so -0.0 FP16 upper bounds are never dropped.
                                r12_ts = (h16_c >> cutlass.Uint32(4)) & cutlass.Uint32(0xFFF)
                                msk_ts = (
                                    cutlass.Uint32(0xFFF)
                                    if (r12_ts & cutlass.Uint32(0x800)) != cutlass.Uint32(0)
                                    else cutlass.Uint32(0x800)
                                )
                                ts_u12 = (
                                    cutlass.Int32(0x7FF)
                                    if (h16_c & cutlass.Uint32(0x7FFF)) == cutlass.Uint32(0)
                                    else cutlass.Int32((r12_ts ^ msk_ts).ir_value())
                                )

                                if (b_total == raw_cands) | (ts_u12 >= u12_512):
                                    phase = cutlass.Int32(2)
                                else:
                                    if tid == 0:
                                        s_meta[5] = cutlass.Int32(0)
                                    cute.arch.sync_threads()
                                    if (ts_u12 >= u12_lo) & (lo_end <= self.kids_cap):
                                        # Fast path (99.9%+): compact s_kids[b_total..lo_end) -> sA_i32 -> s_kids.
                                        base_c = b_total
                                        while base_c < lo_end:
                                            i_c = base_c + tid
                                            v_c = i_c < lo_end
                                            packed_c = s_kids[i_c] if v_c else cutlass.Int32(0)
                                            uc = (packed_c >> 20) & cutlass.Int32(0xFFF)
                                            kc = packed_c & cutlass.Int32(0xFFFFF)
                                            hit_c = v_c & (uc >= ts_u12)
                                            mc_b = cute.arch.vote_ballot_sync(hit_c)
                                            if mc_b != cutlass.Uint32(0):
                                                cb = cutlass.Int32(0)
                                                if lane == 0:
                                                    cb = smem_atomic_add_ret_i32(
                                                        s_meta.iterator + 5, popc32(mc_b)
                                                    )
                                                cb = cute.arch.shuffle_sync(cb, 0)
                                                if hit_c:
                                                    sA_i32[cb + popc32(mc_b & lt_mask)] = kc
                                            base_c = base_c + 128
                                        cute.arch.sync_threads()
                                        c_tot = s_meta[5]
                                        i_cp = tid
                                        while i_cp < c_tot:
                                            s_kids[i_cp] = sA_i32[i_cp]
                                            i_cp = i_cp + 128
                                    else:
                                        for bi in cutlass.range_constexpr(self.banks_per_warp):
                                            b = warp * self.banks_per_warp + bi
                                            bc = s_bank_cnt[b]
                                            b_ptr = row_base_ptr + b * span
                                            bc4 = bc >> 2
                                            base4 = cutlass.Int32(0)
                                            while base4 < bc4:
                                                i0 = base4 + lane
                                                p0 = i0 < bc4
                                                e0, e1, e2, e3 = (
                                                    ldg_v4_i32(b_ptr + (i0 << 2))
                                                    if p0
                                                    else (
                                                        cutlass.Int32(0),
                                                        cutlass.Int32(0),
                                                        cutlass.Int32(0),
                                                        cutlass.Int32(0),
                                                    )
                                                )
                                                u0, k0 = _unpack_u12_kid(e0)
                                                u1, k1 = _unpack_u12_kid(e1)
                                                u2, k2 = _unpack_u12_kid(e2)
                                                u3, k3 = _unpack_u12_kid(e3)
                                                h0 = p0 & (u0 >= ts_u12) & (u0 < u12_512)
                                                h1 = p0 & (u1 >= ts_u12) & (u1 < u12_512)
                                                h2 = p0 & (u2 >= ts_u12) & (u2 < u12_512)
                                                h3 = p0 & (u3 >= ts_u12) & (u3 < u12_512)
                                                mc4 = (
                                                    cutlass.Int32(h0)
                                                    + cutlass.Int32(h1)
                                                    + cutlass.Int32(h2)
                                                    + cutlass.Int32(h3)
                                                )
                                                if cute.arch.vote_ballot_sync(
                                                    mc4 != 0
                                                ) != cutlass.Uint32(0):
                                                    wp = mc4
                                                    for sh in cutlass.range_constexpr(5):
                                                        up = cute.arch.shuffle_sync_up(
                                                            wp, offset=1 << sh, mask_and_clamp=0
                                                        )
                                                        if lane >= (1 << sh):
                                                            wp = wp + up
                                                    base_c = cutlass.Int32(0)
                                                    if lane == 31:
                                                        base_c = smem_atomic_add_ret_i32(
                                                            s_meta.iterator + 5, wp
                                                        )
                                                    base_c = cute.arch.shuffle_sync(base_c, 31)
                                                    pc = base_c + (wp - mc4)
                                                    if h0:
                                                        if pc < self.kids_cap:
                                                            s_kids[pc] = k0
                                                        pc = pc + 1
                                                    if h1:
                                                        if pc < self.kids_cap:
                                                            s_kids[pc] = k1
                                                        pc = pc + 1
                                                    if h2:
                                                        if pc < self.kids_cap:
                                                            s_kids[pc] = k2
                                                        pc = pc + 1
                                                    if h3:
                                                        if pc < self.kids_cap:
                                                            s_kids[pc] = k3
                                                base4 = base4 + 32
                                            tail_i = (bc4 << 2) + lane
                                            vt = tail_i < bc
                                            et = (
                                                cand_banks[row, BANK_HEADER + b * span + tail_i]
                                                if vt
                                                else cutlass.Int32(0)
                                            )
                                            ut, kt = _unpack_u12_kid(et)
                                            ht = vt & (ut >= ts_u12) & (ut < u12_512)
                                            mt = cute.arch.vote_ballot_sync(ht)
                                            if mt != cutlass.Uint32(0):
                                                cb = cutlass.Int32(0)
                                                if lane == 0:
                                                    cb = smem_atomic_add_ret_i32(
                                                        s_meta.iterator + 5, popc32(mt)
                                                    )
                                                cb = cute.arch.shuffle_sync(cb, 0)
                                                if ht:
                                                    p_t = cb + popc32(mt & lt_mask)
                                                    if p_t < self.kids_cap:
                                                        s_kids[p_t] = kt
                                    cute.arch.sync_threads()
                                    batch_cnt = s_meta[5]
                                    if batch_cnt > self.kids_cap:
                                        out_ovf = cutlass.Int32(1)
                                    if tid == 0:
                                        s_meta[6] = out_cnt
                                    cute.arch.sync_threads()
                                    phase = cutlass.Int32(1)
                        else:
                            phase = cutlass.Int32(2)

                    # Early TMEM release! Frees 64 TMEM cols BEFORE Step C runs!
                    cute.arch.sync_threads()
                    if warp == 0:
                        tmem_dealloc_cols(tmem_base_u32, 64)

                    # =========================================================
                    # Step C: Authentic GVR V2 P4/P5/P6 Exact Crossing-Bin Bx
                    #   sA stage 0 (0..8 KB): h256 = sA_i32[0..256), cross_ord = sA_u32[1024..2048)
                    #   sA stage 1 (8..16 KB): s_kept_val[0..1024), s_kept_id[0..1024)
                    #   s_kids[0..1024): cross_id[0..1024)
                    # =========================================================
                    if (out_ovf == 0) & (out_cnt >= 512):
                        row_ok = cutlass.Int32(1)
                        if out_cnt == 512:
                            for j in cutlass.range_constexpr(4):
                                idx_w = j * 128 + tid
                                out_ids[row, idx_w] = s_kept_id[idx_w]
                        else:
                            sA_u32 = cute.make_tensor(
                                cute.recast_ptr(sA.iterator, dtype=cutlass.Uint32),
                                cute.make_layout((2048,)),
                            )
                            sA_i32[tid] = cutlass.Int32(0)
                            sA_i32[tid + 128] = cutlass.Int32(0)

                            # Compute exact [smin_e, smax_e] of s_kept_val[0..out_cnt)
                            lmin = cutlass.Float32(3.402823466e38)
                            lmax = cutlass.Float32(-3.402823466e38)
                            i_e = tid
                            while i_e < out_cnt:
                                ve = s_kept_val[i_e]
                                if ve < lmin:
                                    lmin = ve
                                if ve > lmax:
                                    lmax = ve
                                i_e = i_e + 128
                            for sh in cutlass.range_constexpr(5):
                                omn = cute.arch.shuffle_sync_bfly(lmin, offset=1 << sh)
                                omx = cute.arch.shuffle_sync_bfly(lmax, offset=1 << sh)
                                if omn < lmin:
                                    lmin = omn
                                if omx > lmax:
                                    lmax = omx
                            if lane == 0:
                                s_meta[8 + warp] = cutlass.Int32(f32_to_u32(lmin).ir_value())
                                s_meta[12 + warp] = cutlass.Int32(f32_to_u32(lmax).ir_value())
                            cute.arch.sync_threads()

                            smin_e = u32_to_f32(cutlass.Uint32(s_meta[8]))
                            smax_e = u32_to_f32(cutlass.Uint32(s_meta[12]))
                            for ww in cutlass.range_constexpr(1, 4):
                                vn = u32_to_f32(cutlass.Uint32(s_meta[8 + ww]))
                                vx = u32_to_f32(cutlass.Uint32(s_meta[12 + ww]))
                                if vn < smin_e:
                                    smin_e = vn
                                if vx > smax_e:
                                    smax_e = vx
                            span_e = smax_e - smin_e
                            inv_e = (
                                cutlass.Float32(256.0) / span_e
                                if span_e > cutlass.Float32(0.0)
                                else cutlass.Float32(0.0)
                            )

                            # P4: 256-bin histogram in sA_i32[0..256)
                            i_e = tid
                            while i_e < out_cnt:
                                ve = s_kept_val[i_e]
                                b_e = (
                                    f32_to_i32_floor((ve - smin_e) * inv_e)
                                    if span_e > cutlass.Float32(0.0)
                                    else cutlass.Int32(0)
                                )
                                if b_e < 0:
                                    b_e = cutlass.Int32(0)
                                if b_e > 255:
                                    b_e = cutlass.Int32(255)
                                smem_atomic_add_i32(sA_i32.iterator + b_e, cutlass.Int32(1))
                                i_e = i_e + 128
                            cute.arch.sync_threads()

                            # P5: Bank-conflict-free high-to-low suffix scan -> crossing bin Bx
                            if warp == 0:
                                run_h = cutlass.Int32(0)
                                fnd_h = cutlass.Int32(0)
                                jh = cutlass.Int32(0)
                                while (jh < 8) & (fnd_h == 0):
                                    idx_h = cutlass.Int32(255) - jh * 32 - lane
                                    v_h = sA_i32[idx_h]
                                    if cute.arch.vote_ballot_sync(v_h != 0) != cutlass.Uint32(0):
                                        ps_h = v_h
                                        for sh in cutlass.range_constexpr(5):
                                            up = cute.arch.shuffle_sync_up(
                                                ps_h, offset=1 << sh, mask_and_clamp=0
                                            )
                                            if lane >= (1 << sh):
                                                ps_h = ps_h + up
                                        ct_h = cute.arch.shuffle_sync(ps_h, 31)
                                        if run_h + ct_h >= 512:
                                            mb = cute.arch.vote_ballot_sync((run_h + ps_h) >= 512)
                                            lsb = mb & (cutlass.Uint32(0) - mb)
                                            wl = cutlass.Int32(31) - clz32(lsb)
                                            if lane == wl:
                                                s_meta[0] = idx_h
                                                s_meta[1] = run_h + ps_h - v_h
                                                s_meta[2] = v_h
                                                s_meta[4] = cutlass.Int32(0)
                                                s_meta[5] = cutlass.Int32(0)
                                            fnd_h = cutlass.Int32(1)
                                        else:
                                            run_h = run_h + ct_h
                                    jh = jh + 1
                            cute.arch.sync_threads()

                            bx = s_meta[0]
                            above = s_meta[1]
                            in_bin = s_meta[2]
                            need = cutlass.Int32(512) - above

                            # Emit keys strictly above Bx directly to out_ids & compact Bx keys into SMEM
                            base_h = cutlass.Int32(0)
                            while base_h < out_cnt:
                                i_h = base_h + tid
                                v_h = i_h < out_cnt
                                ve = s_kept_val[i_h] if v_h else cutlass.Float32(0.0)
                                ki = s_kept_id[i_h] if v_h else cutlass.Int32(0)
                                b_e = (
                                    f32_to_i32_floor((ve - smin_e) * inv_e)
                                    if (v_h & (span_e > cutlass.Float32(0.0)))
                                    else cutlass.Int32(0)
                                )
                                if b_e < 0:
                                    b_e = cutlass.Int32(0)
                                if b_e > 255:
                                    b_e = cutlass.Int32(255)
                                is_gt = v_h & (b_e > bx)
                                is_eq = v_h & (b_e == bx)
                                m_gt = cute.arch.vote_ballot_sync(is_gt)
                                if m_gt != cutlass.Uint32(0):
                                    gb = cutlass.Int32(0)
                                    if lane == 0:
                                        gb = smem_atomic_add_ret_i32(
                                            s_meta.iterator + 4, popc32(m_gt)
                                        )
                                    gb = cute.arch.shuffle_sync(gb, 0)
                                    if is_gt:
                                        out_ids[row, gb + popc32(m_gt & lt_mask)] = ki
                                m_eq = cute.arch.vote_ballot_sync(is_eq)
                                if m_eq != cutlass.Uint32(0):
                                    eb = cutlass.Int32(0)
                                    if lane == 0:
                                        eb = smem_atomic_add_ret_i32(
                                            s_meta.iterator + 5, popc32(m_eq)
                                        )
                                    eb = cute.arch.shuffle_sync(eb, 0)
                                    if is_eq:
                                        p_eq = eb + popc32(m_eq & lt_mask)
                                        sA_u32[1024 + p_eq] = f32_to_ord32_exact(ve)
                                        s_kids[p_eq] = ki
                                base_h = base_h + 128
                            cute.arch.sync_threads()

                            # P6: Exact Crossing-Bin Refinement!
                            if need > 0:
                                if (in_bin == need) | (smin_e == smax_e):
                                    # No ranking is needed if the bin fits or all scores are tied.
                                    i_bin = tid
                                    while i_bin < need:
                                        out_ids[row, above + i_bin] = s_kids[i_bin]
                                        i_bin = i_bin + 128
                                elif in_bin <= 128:
                                    if tid < in_bin:
                                        my_ord = cutlass.Uint32(sA_u32[1024 + tid])
                                        my_id = s_kids[tid]
                                        rk = cutlass.Int32(0)
                                        j_r = cutlass.Int32(0)
                                        while j_r < in_bin:
                                            oj = cutlass.Uint32(sA_u32[1024 + j_r])
                                            if u32_gt(oj, my_ord) | ((oj == my_ord) & (j_r < tid)):
                                                rk = rk + 1
                                            j_r = j_r + 1
                                        if rk < need:
                                            out_ids[row, above + rk] = my_id
                                else:
                                    # Clustered-tie fallback (128 < in_bin <= 1024):
                                    # 4-pass 8-bit MSB radix select in SMEM
                                    #   buf0: ord = sA_u32[1024..2048), id = s_kids[0..1024)
                                    #   buf1: ord = s_kept_val (recast u32), id = s_kept_id
                                    s_tmp_ord = cute.make_tensor(
                                        cute.recast_ptr(s_kept_val.iterator, dtype=cutlass.Uint32),
                                        cute.make_layout((self.kept_cap,)),
                                    )
                                    cur_n = in_bin
                                    rem = need
                                    w_off = above
                                    pp = cutlass.Int32(0)
                                    for p_idx in cutlass.range_constexpr(4):
                                        shift_b = cutlass.Uint32(24 - p_idx * 8)
                                        if rem > 0:
                                            sA_i32[tid] = cutlass.Int32(0)
                                            sA_i32[tid + 128] = cutlass.Int32(0)
                                            cute.arch.sync_threads()
                                            i_p = tid
                                            while i_p < cur_n:
                                                ov = (
                                                    cutlass.Uint32(sA_u32[1024 + i_p])
                                                    if pp == 0
                                                    else cutlass.Uint32(s_tmp_ord[i_p])
                                                )
                                                bb = cutlass.Int32(
                                                    (ov >> shift_b) & cutlass.Uint32(255)
                                                )
                                                smem_atomic_add_i32(
                                                    sA_i32.iterator + bb, cutlass.Int32(1)
                                                )
                                                i_p = i_p + 128
                                            cute.arch.sync_threads()

                                            if warp == 0:
                                                run_p = cutlass.Int32(0)
                                                fnd_p = cutlass.Int32(0)
                                                jp = cutlass.Int32(0)
                                                while (jp < 8) & (fnd_p == 0):
                                                    idx_p = cutlass.Int32(255) - jp * 32 - lane
                                                    v_p = sA_i32[idx_p]
                                                    if cute.arch.vote_ballot_sync(
                                                        v_p != 0
                                                    ) != cutlass.Uint32(0):
                                                        ps_p = v_p
                                                        for sh in cutlass.range_constexpr(5):
                                                            up = cute.arch.shuffle_sync_up(
                                                                ps_p,
                                                                offset=1 << sh,
                                                                mask_and_clamp=0,
                                                            )
                                                            if lane >= (1 << sh):
                                                                ps_p = ps_p + up
                                                        ct_p = cute.arch.shuffle_sync(ps_p, 31)
                                                        if run_p + ct_p >= rem:
                                                            mbp = cute.arch.vote_ballot_sync(
                                                                (run_p + ps_p) >= rem
                                                            )
                                                            lsbp = mbp & (cutlass.Uint32(0) - mbp)
                                                            wlp = cutlass.Int32(31) - clz32(lsbp)
                                                            if lane == wlp:
                                                                s_meta[0] = idx_p
                                                                s_meta[1] = run_p + ps_p - v_p
                                                                s_meta[2] = v_p
                                                                s_meta[4] = w_off
                                                                s_meta[5] = cutlass.Int32(0)
                                                            fnd_p = cutlass.Int32(1)
                                                        else:
                                                            run_p = run_p + ct_p
                                                    jp = jp + 1
                                            cute.arch.sync_threads()

                                            bxp = s_meta[0]
                                            abvp = s_meta[1]
                                            cntp = s_meta[2]

                                            base_p = cutlass.Int32(0)
                                            while base_p < cur_n:
                                                i_p = base_p + tid
                                                vp = i_p < cur_n
                                                ov = (
                                                    (
                                                        cutlass.Uint32(sA_u32[1024 + i_p])
                                                        if pp == 0
                                                        else cutlass.Uint32(s_tmp_ord[i_p])
                                                    )
                                                    if vp
                                                    else cutlass.Uint32(0)
                                                )
                                                idv = (
                                                    (s_kids[i_p] if pp == 0 else s_kept_id[i_p])
                                                    if vp
                                                    else cutlass.Int32(0)
                                                )
                                                bb = cutlass.Int32(
                                                    (ov >> shift_b) & cutlass.Uint32(255)
                                                )
                                                gtp = vp & (bb > bxp)
                                                eqp = vp & (bb == bxp)
                                                mgt = cute.arch.vote_ballot_sync(gtp)
                                                if mgt != cutlass.Uint32(0):
                                                    gp = cutlass.Int32(0)
                                                    if lane == 0:
                                                        gp = smem_atomic_add_ret_i32(
                                                            s_meta.iterator + 4, popc32(mgt)
                                                        )
                                                    gp = cute.arch.shuffle_sync(gp, 0)
                                                    if gtp:
                                                        out_ids[row, gp + popc32(mgt & lt_mask)] = (
                                                            idv
                                                        )
                                                meq = cute.arch.vote_ballot_sync(eqp)
                                                if meq != cutlass.Uint32(0):
                                                    ep = cutlass.Int32(0)
                                                    if lane == 0:
                                                        ep = smem_atomic_add_ret_i32(
                                                            s_meta.iterator + 5, popc32(meq)
                                                        )
                                                    ep = cute.arch.shuffle_sync(ep, 0)
                                                    if eqp:
                                                        pe = ep + popc32(meq & lt_mask)
                                                        if pp == 0:
                                                            s_tmp_ord[pe] = ov
                                                            s_kept_id[pe] = idv
                                                        else:
                                                            sA_u32[1024 + pe] = ov
                                                            s_kids[pe] = idv
                                                base_p = base_p + 128
                                            cute.arch.sync_threads()
                                            w_off = w_off + abvp
                                            rem = rem - abvp
                                            cur_n = cntp
                                            pp = pp ^ 1

                                    if rem > 0:
                                        i_t = tid
                                        while i_t < rem:
                                            out_ids[row, w_off + i_t] = (
                                                s_kids[i_t] if pp == 0 else s_kept_id[i_t]
                                            )
                                            i_t = i_t + 128
                else:
                    # b_total > kept_cap: release TMEM before queuing fallback!
                    cute.arch.sync_threads()
                    if warp == 0:
                        tmem_dealloc_cols(tmem_base_u32, 64)

            if (row_ok == 0) & (tid == 0):
                q_slot = _global_atomic_add_ret_i32(miss_queue.iterator, cutlass.Int32(1))
                miss_queue[1 + q_slot] = row


GvrV2VerifyAndRefine.kernel.set_name_prefix(
    GvrV2VerifyAndRefine.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
