# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic ragged split-K self-sampling GVR top-K decode kernel (CuTe DSL, SM100/SM103/SM107).

Launches a fixed single-wave CTA grid sized automatically from device SM count
(``(num_sms // next_n) * next_n``, e.g. 212 CTAs on 212-SM SM107 or 152 CTAs on 152-SM SM103)
and computes a minimax-optimal per-request split factor ``r_b >= 1`` on-device in warp 0 from
``kv_lens`` (before waiting on PDL). Short requests and uniform batches where extra SMs cannot
reduce makespan stay at ``r_b = 1`` with zero workspace writes or atomics; long / straggler rows
in ragged batches dynamically split across idle SMs using the shared 20 MiB GVR scratch slab,
merging in the last-arriving CTA and restoring all workspace counters to zero before exit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cmath
import torch
from cutlass import Int32, Int64, Uint32, Uint64
from cutlass.cute import runtime as _crt
from cutlass.utils.smem_allocator import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.top_k import gvr_topk_decode_self_sampling as _gvr_dev
from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling import (
    _fmaf,
    _pdl_release,
    _pdl_wait,
    _pin_i32,
    _pin_i64,
    _red_shared_add1,
    _smem_addr_reg,
    _st_g_u32,
    _st_g_u64,
    _st_s_v2_u32,
)
from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host import (
    WS_BYTES,
    kernel_view,
)

__all__ = [
    "DEFAULT_MAX_R",
    "DEFAULT_MIN_SPLIT_LEN",
    "MAX_REQS_PER_LAUNCH",
    "TOP_K",
    "CompiledGvrRaggedTopk",
    "GvrRaggedSplitTopkDecodeKernel",
    "build_gvr_ragged_topk",
    "compute_single_wave_grid_ctas",
    "run_gvr_ragged_topk",
]

TOP_K = 2048
BLK = 1024
NW = BLK // 32
U = 8
PFD = 4
NBS = 256
LB = 8  # log2(NBS)
SCPB = 16384
CMPB = 4096
GCAP = _gvr_dev.GCAP  # 16384
MAXC = _gvr_dev.MAXC  # 160
QUADC_CLUS = _gvr_dev.QUADC_CLUS  # 288
MAX_REQS_PER_LAUNCH = 32  # 1 warp = 32 requests = 128 rows at next_n=4
DEFAULT_MIN_SPLIT_LEN = 65536
DEFAULT_MAX_R = 16
_NEG_INF = float("-inf")
_POS_INF = float("inf")


class GvrRaggedSplitTopkDecodeKernel:
    """Single-wave dynamic ragged split-K GVR top-K decode kernel (FP32, k=2048, hint-free)."""

    def __init__(self, next_n: int = 4, top_k: int = TOP_K, use_pdl: bool = True) -> None:
        assert next_n in (1, 2, 4, 8), f"next_n must be a power of 2 in 1..8, got {next_n}"
        assert top_k == TOP_K, f"top_k must be {TOP_K}, got {top_k}"
        self.next_n = int(next_n)
        self.next_n_shift = self.next_n.bit_length() - 1
        self.next_n_mask = self.next_n - 1
        self.top_k = int(top_k)
        self.pdl = bool(use_pdl)
        self.ck_off = 4 * 2 * (SCPB + 4)  # 131,104 B (16B aligned)
        self.dyn_bytes = self.ck_off + (CMPB + 1) * 8  # 163,880 B

    @cute.jit
    def _emitc(self, xv, idx, pos, TF, SC, hb, cb2, is_split):
        if is_split == Int32(0):
            bn_u = _gvr_dev.f2u_rz((xv - TF) * SC)
            if bn_u > Uint32(NBS - 1):
                bn_u = Uint32(NBS - 1)
            _red_shared_add1(hb + (Int32(bn_u) << Int32(2)))
        ps = pos
        if ps > Int32(SCPB):
            ps = Int32(SCPB)
        _st_s_v2_u32(cb2 + ps * Int32(8), _gvr_dev.u32_of_f32(xv), Uint32(idx))
        return pos + Int32(1)

    @cute.jit
    def _ballot_pair_emit(self, p1, p2, idv, base1, cap1, base2, cap2, out_row, s_scal, lane):
        n1 = _gvr_dev.ballot(p1 != Int32(0))
        n2 = _gvr_dev.ballot(p2 != Int32(0))
        b1 = Int32(0)
        b2 = Int32(0)
        if lane == Int32(0):
            if n1 != Int32(0):
                b1 = _gvr_dev.atomic_add_cta(s_scal.iterator + 1, Int32(_gvr_dev.popc(n1)))
            if n2 != Int32(0):
                b2 = _gvr_dev.atomic_add_cta(s_scal.iterator + 2, Int32(_gvr_dev.popc(n2)))
        b1 = cute.arch.shuffle_sync(b1, Int32(0))
        b2 = cute.arch.shuffle_sync(b2, Int32(0))
        lm = Int32(cute.arch.lanemask_lt())
        if p1 != Int32(0):
            p = b1 + Int32(_gvr_dev.popc(n1 & lm))
            if p < cap1:
                out_row[base1 + p] = idv
        if p2 != Int32(0):
            p = b2 + Int32(_gvr_dev.popc(n2 & lm))
            if p < cap2:
                out_row[base2 + p] = idv

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,
        kv_lens: cute.Tensor,
        out: cute.Tensor,
        ws: cute.Tensor,
        num_rows: Int32,
        npad: Int32,
        n_cap: Int32,
        grid_ctas: Int32,
        min_split_len: Int32,
        max_r: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        lane = tidx & Int32(31)
        k = Int32(self.top_k)

        smem = SmemAllocator()
        s_hist = smem.allocate_tensor(
            Int32, cute.make_ordered_layout((NBS,), order=(0,)), byte_alignment=16
        )
        s_wmn = smem.allocate_tensor(
            Uint32, cute.make_ordered_layout((NW,), order=(0,)), byte_alignment=16
        )
        s_wmx = smem.allocate_tensor(
            Uint32, cute.make_ordered_layout((NW,), order=(0,)), byte_alignment=16
        )
        s_res = smem.allocate_tensor(
            Int32, cute.make_ordered_layout((8,), order=(0,)), byte_alignment=16
        )
        s_scal = smem.allocate_tensor(
            Int32, cute.make_ordered_layout((4,), order=(0,)), byte_alignment=16
        )
        s_pk = smem.allocate_tensor(
            Int64, cute.make_ordered_layout((1,), order=(0,)), byte_alignment=8
        )
        s_tsh = smem.allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((1,), order=(0,)), byte_alignment=4
        )
        s_kmm = smem.allocate_tensor(
            Uint32, cute.make_ordered_layout((2,), order=(0,)), byte_alignment=8
        )
        s_lad = smem.allocate_tensor(
            Int32, cute.make_ordered_layout((4,), order=(0,)), byte_alignment=16
        )
        # [0]=row, [1]=part, [2]=r_row, [3]=active_cta
        s_plan = smem.allocate_tensor(
            Int32, cute.make_ordered_layout((4,), order=(0,)), byte_alignment=16
        )
        out_row = smem.allocate_tensor(
            Int32, cute.make_ordered_layout((self.top_k,), order=(0,)), byte_alignment=16
        )
        blob = smem.allocate_tensor(
            cutlass.Int8, cute.make_ordered_layout((self.dyn_bytes,), order=(0,)), byte_alignment=16
        )
        sbase = blob.iterator.toint()
        s_cbuf2 = cute.make_tensor(
            cute.make_ptr(Uint64, sbase, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((SCPB + 4,)),
        )
        ck_addr = sbase + Int32(self.ck_off)
        s_ck64 = cute.make_tensor(
            cute.make_ptr(Uint64, ck_addr, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((CMPB + 1,)),
        )

        hb_pin = _smem_addr_reg(s_hist.iterator.toint())
        cb2_pin = _smem_addr_reg(s_cbuf2.iterator.toint())

        # ---- Stage 0 (pre-PDL): 1-warp minimax ragged split planner ----
        # kv_lens is ready before the predecessor MQA kernel completes, so the entire
        # dynamic split assignment overlaps with MQA's tail behind _pdl_wait().
        if tidx < Int32(32):
            num_reqs = num_rows >> Int32(self.next_n_shift)
            max_slots = grid_ctas >> Int32(self.next_n_shift)
            kvl_b = Int32(0)
            r_b = Int32(0)
            if lane < num_reqs:
                kvl_b = kv_lens[lane]
                if kvl_b < Int32(0):
                    kvl_b = Int32(0)
                if kvl_b > n_cap:
                    kvl_b = n_cap
                r_b = Int32(1)
            eff_len = Int32(0)
            if lane < num_reqs:
                if kvl_b > k:
                    eff_len = kvl_b
            orig_max = _gvr_dev.warp_max_u32(Uint32(eff_len))
            rem = max_slots - num_reqs
            if rem < Int32(0):
                rem = Int32(0)
            while rem > Int32(0):
                load = Int32(0)
                if r_b > Int32(0):
                    if r_b < max_r:
                        if eff_len > Int32(0):
                            load = (eff_len + r_b - Int32(1)) // r_b
                score = Uint32(0)
                if load > min_split_len:
                    score = (Uint32(load) << Uint32(5)) | Uint32(Int32(31) - lane)
                best = _gvr_dev.warp_max_u32(score)
                if best == Uint32(0):
                    rem = Int32(0)
                else:
                    winner = Int32(31) - Int32(best & Uint32(31))
                    if lane == winner:
                        r_b = r_b + Int32(1)
                    rem = rem - Int32(1)
            cur_load = Int32(0)
            if r_b > Int32(0):
                if eff_len > Int32(0):
                    cur_load = (eff_len + r_b - Int32(1)) // r_b
            new_max = _gvr_dev.warp_max_u32(Uint32(cur_load))
            if new_max >= orig_max:
                if lane < num_reqs:
                    r_b = Int32(1)
            else:
                if new_max > Uint32(0):
                    if lane < num_reqs:
                        nm = Int32(new_max)
                        need_r = Int32(1)
                        if eff_len > Int32(0):
                            need_r = (eff_len + nm - Int32(1)) // nm
                            if need_r < Int32(1):
                                need_r = Int32(1)
                        if need_r < r_b:
                            r_b = need_r
            my_ctas = r_b << Int32(self.next_n_shift)
            end_cta = _gvr_dev.warp_incl_scan_add(my_ctas, lane)
            start_cta = end_cta - my_ctas
            hit = Int32(0)
            if lane < num_reqs:
                if bx >= start_cta:
                    if bx < end_cta:
                        hit = Int32(1)
            mask = _gvr_dev.ballot(hit != Int32(0))
            req_idx = Int32(0)
            if mask != Int32(0):
                req_idx = _gvr_dev.ffs_m1(mask)
            s_cta = cute.arch.shuffle_sync(start_cta, req_idx)
            r_sel = cute.arch.shuffle_sync(r_b, req_idx)
            if tidx == Int32(0):
                if mask == Int32(0):
                    s_plan[0] = Int32(0)
                    s_plan[1] = Int32(0)
                    s_plan[2] = Int32(1)
                    s_plan[3] = Int32(0)
                else:
                    local = bx - s_cta
                    s_plan[0] = (req_idx << Int32(self.next_n_shift)) | (
                        local & Int32(self.next_n_mask)
                    )
                    s_plan[1] = local >> Int32(self.next_n_shift)
                    s_plan[2] = r_sel
                    s_plan[3] = Int32(1)

        if tidx == Int32(0):
            s_scal[0] = Int32(0)
            s_res[_gvr_dev.RES_B2] = Int32(-1)
            s_res[_gvr_dev.RES_B3] = Int32(-1)
        if tidx < Int32(NBS):
            s_hist[tidx] = Int32(0)
        cute.arch.barrier()

        row = s_plan[0]
        part = s_plan[1]
        r_row = s_plan[2]
        active = s_plan[3]
        is_split = Int32(0)
        if r_row > Int32(1):
            is_split = Int32(1)

        if cutlass.const_expr(self.pdl):
            _pdl_wait()
            _pdl_release()

        if active != Int32(0):
            req = row >> Int32(self.next_n_shift)
            rr = row & Int32(self.next_n_mask)
            kvl = kv_lens[req]
            nv = kvl - Int32(self.next_n) + rr + Int32(1)
            if nv < Int32(0):
                nv = Int32(0)
            if nv > n_cap:
                nv = n_cap
            n_row = nv

            short = Int32(0)
            n = n_row
            if nv <= k:
                short = Int32(1)
                n = Int32(0)

            row64 = Int64(row)
            x_addr = _pin_i64(logits.iterator.toint() + row64 * Int64(npad) * Int64(4))
            ws_addr = ws.iterator.toint()
            gdon_addr = ws_addr
            goff_addr = ws_addr + Int64(_gvr_dev.GVR_WS_OFF_OFF)
            gbuf_addr = ws_addr + Int64(_gvr_dev.GVR_WS_BUF_OFF)
            gbuf_row = _pin_i64(gbuf_addr + row64 * Int64(GCAP) * Int64(8))

            if short == Int32(0):
                n4 = n >> Int32(2)
                c0 = Int32(0)
                c1 = n4
                if is_split != Int32(0):
                    q_slice = (n4 + r_row - Int32(1)) // r_row
                    c0 = part * q_slice
                    c1 = c0 + q_slice
                    if c1 > n4:
                        c1 = n4
                tail0 = n4 << Int32(2)
                tailn = Int32(0)
                if part == Int32(0):
                    tailn = n - tail0

                # ---- Warp-0 sampling ladder + L2 prefetch hints ----
                if tidx < Int32(32):
                    SMP_w = Int32(0)
                    SS2_w = Int32(1)
                    TGT_w = Int32(0)
                    TGT2_w = Int32(0)
                    x6 = Int32(6) * n
                    ri = Int32(cmath.sqrt(cutlass.Float32(x6)))
                    if ri * ri > x6:
                        ri = ri - Int32(1)
                    if (ri + Int32(1)) * (ri + Int32(1)) <= x6:
                        ri = ri + Int32(1)
                    r6 = ri
                    if x6 - ri * ri > ri:
                        r6 = ri + Int32(1)
                    scap_c = Int32(SCPB)
                    aim = Int32(4 * self.top_k)
                    sfac = Int32(64)
                    if is_split != Int32(0):
                        scap_c = Int32(8192)
                        aim = Int32(2 * self.top_k)
                        sfac = Int32(48)
                    if r6 > aim:
                        aim = r6
                    if is_split != Int32(0):
                        amin = Int32((7 * self.top_k) // 2)
                        if aim < amin:
                            aim = amin
                    if aim > (scap_c >> Int32(1)):
                        aim = scap_c >> Int32(1)
                    if aim < k:
                        aim = k
                    if n > scap_c:
                        if n4 >= Int32(4):
                            sel = Int32(
                                cutlass.Float32(sfac * n)
                                * cute.arch.rcp_approx(cutlass.Float32(aim))
                            )
                            if sel < Int32(256):
                                sel = Int32(256)
                            nh = n >> Int32(1)
                            if sel > nh:
                                sel = nh
                            pairs = sel >> Int32(3)
                            if pairs < Int32(1):
                                pairs = Int32(1)
                            half = n4 >> Int32(1)
                            if half < Int32(1):
                                half = Int32(1)
                            if pairs > half:
                                pairs = half
                            SS2_w = Int32(
                                cutlass.Float32(half) * cute.arch.rcp_approx(cutlass.Float32(pairs))
                            )
                            if SS2_w < Int32(1):
                                SS2_w = Int32(1)
                            SMP_w = Int32(
                                cutlass.Float32(half) * cute.arch.rcp_approx(cutlass.Float32(SS2_w))
                            )
                            if SMP_w * SS2_w > half:
                                SMP_w = SMP_w - Int32(1)
                            if SMP_w < Int32(1):
                                SMP_w = Int32(1)
                            rn_ = cute.arch.rcp_approx(cutlass.Float32(n))
                            smp8f = cutlass.Float32(SMP_w) * cutlass.Float32(8.0)
                            TGT_w = Int32(cutlass.Float32(aim) * smp8f * rn_)
                            if TGT_w < Int32(1):
                                TGT_w = Int32(1)
                            TGT2_w = Int32(cutlass.Float32(k) * smp8f * rn_)
                            if TGT2_w < Int32(1):
                                TGT2_w = Int32(1)
                    if tidx == Int32(0):
                        s_lad[0] = SMP_w
                        s_lad[1] = SS2_w
                        s_lad[2] = TGT_w
                        s_lad[3] = TGT2_w

                plim4 = (npad >> Int32(2)) - Int32(1)
                for uu in cutlass.range_constexpr(U):
                    pic = c0 + tidx + Int32(uu * BLK)
                    if pic >= c1:
                        pic = plim4
                    _gvr_dev._prefetch_l2(x_addr + Int64(pic) * Int64(16))
                cute.arch.barrier()

                SMP = s_lad[0]
                SS2 = s_lad[1]
                TGT = s_lad[2]
                TGT2 = s_lad[3]

                # ---- P1: sample min/max + PRIME-LATE register prefetch ----
                atom128 = _gvr_dev.g2r_atom_f32(128, invariant=True)
                fsa = cute.make_rmem_tensor((4,), cutlass.Float32)
                fsb = cute.make_rmem_tensor((4,), cutlass.Float32)
                shas = Int32(0)
                if tidx < SMP:
                    shas = Int32(1)
                if shas != Int32(0):
                    p4 = tidx * SS2 * Int32(2)
                    _gvr_dev.ld_g_f32x4(atom128, x_addr, p4, fsa)
                    _gvr_dev.ld_g_f32x4(atom128, x_addr, p4 + Int32(1), fsb)

                smn = cutlass.Float32(float("inf"))
                smx = cutlass.Float32(_NEG_INF)
                if shas != Int32(0):
                    for t in cutlass.range_constexpr(4):
                        smn = _gvr_dev.fmin_f32(smn, fsa[t])
                        smx = _gvr_dev.fmax_f32(smx, fsa[t])
                    for t in cutlass.range_constexpr(4):
                        smn = _gvr_dev.fmin_f32(smn, fsb[t])
                        smx = _gvr_dev.fmax_f32(smx, fsb[t])
                fma_ = cute.make_rmem_tensor((4,), cutlass.Float32)
                fmb_ = cute.make_rmem_tensor((4,), cutlass.Float32)
                j = tidx + Int32(BLK)
                while j < SMP:
                    p4 = j * SS2 * Int32(2)
                    _gvr_dev.ld_g_f32x4(atom128, x_addr, p4, fma_)
                    _gvr_dev.ld_g_f32x4(atom128, x_addr, p4 + Int32(1), fmb_)
                    for t in cutlass.range_constexpr(4):
                        smn = _gvr_dev.fmin_f32(smn, fma_[t])
                        smx = _gvr_dev.fmax_f32(smx, fma_[t])
                    for t in cutlass.range_constexpr(4):
                        smn = _gvr_dev.fmin_f32(smn, fmb_[t])
                        smx = _gvr_dev.fmax_f32(smx, fmb_[t])
                    j = j + Int32(BLK)
                a0 = _gvr_dev.warp_min_u32(_gvr_dev.fkey(smn))
                c0m = _gvr_dev.warp_max_u32(_gvr_dev.fkey(smx))
                if lane == Int32(0):
                    s_wmn[tidx >> Int32(5)] = a0
                    s_wmx[tidx >> Int32(5)] = c0m
                cute.arch.barrier()

                lim4 = plim4
                pf = [cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(PFD)]
                fullsl = Int32(0)
                if (c1 - c0) >= Int32(BLK * U):
                    fullsl = Int32(1)
                if fullsl != Int32(0):
                    for uu in cutlass.range_constexpr(PFD):
                        _gvr_dev.ld_g_f32x4(atom128, x_addr, c0 + tidx + Int32(uu * BLK), pf[uu])
                else:
                    for uu in cutlass.range_constexpr(PFD):
                        i_ = c0 + tidx + Int32(uu * BLK)
                        ic = i_
                        if ic >= c1:
                            ic = lim4
                        _gvr_dev.ld_g_f32x4(atom128, x_addr, ic, pf[uu])
                if (c1 - c0) >= Int32(2 * BLK * U):
                    if SMP >= Int32(160):
                        for uu in cutlass.range_constexpr(PFD, U):
                            _gvr_dev._prefetch_l2(
                                x_addr + Int64(c0 + tidx + Int32(uu * BLK)) * Int64(16)
                            )

                av = Uint32(0xFFFFFFFF)
                cv = Uint32(0)
                if lane < Int32(NW):
                    av = s_wmn[lane]
                    cv = s_wmx[lane]
                SMIN = _gvr_dev.invkey(_gvr_dev.warp_min_u32(av))
                SMAX = _gvr_dev.invkey(_gvr_dev.warp_max_u32(cv))

                GMIN = cutlass.Float32(_gvr_dev.SENT_LO)
                GMAX = cutlass.Float32(_gvr_dev.SENT_HI)
                T = cutlass.Float32(_NEG_INF)
                HIC = cutlass.Float32(_NEG_INF)
                w = cutlass.Float32(0.0)
                sok = Int32(0)
                if SMP > Int32(0):
                    if SMAX > SMIN:
                        if SMIN > cutlass.Float32(_NEG_INF):
                            if SMAX < cutlass.Float32(_POS_INF):
                                w_try = (SMAX - SMIN) * cutlass.Float32(1.0 / 256.0)
                                if w_try > cutlass.Float32(0.0):
                                    if w_try < cutlass.Float32(_POS_INF):
                                        w = w_try
                                        sok = Int32(1)
                if sok != Int32(0):
                    sc_s = cute.arch.rcp_approx(w)
                    if shas != Int32(0):
                        for t in cutlass.range_constexpr(4):
                            bq_u = _gvr_dev.f2u_rz((fsa[t] - SMIN) * sc_s)
                            if bq_u > Uint32(NBS - 1):
                                bq_u = Uint32(NBS - 1)
                            _gvr_dev.atomic_add_cta(s_hist.iterator + Int32(bq_u), Int32(1))
                        for t in cutlass.range_constexpr(4):
                            bq_u = _gvr_dev.f2u_rz((fsb[t] - SMIN) * sc_s)
                            if bq_u > Uint32(NBS - 1):
                                bq_u = Uint32(NBS - 1)
                            _gvr_dev.atomic_add_cta(s_hist.iterator + Int32(bq_u), Int32(1))
                    j = tidx + Int32(BLK)
                    while j < SMP:
                        p4 = j * SS2 * Int32(2)
                        _gvr_dev.ld_g_f32x4(atom128, x_addr, p4, fma_)
                        _gvr_dev.ld_g_f32x4(atom128, x_addr, p4 + Int32(1), fmb_)
                        for t in cutlass.range_constexpr(4):
                            bq_u = _gvr_dev.f2u_rz((fma_[t] - SMIN) * sc_s)
                            if bq_u > Uint32(NBS - 1):
                                bq_u = Uint32(NBS - 1)
                            _gvr_dev.atomic_add_cta(s_hist.iterator + Int32(bq_u), Int32(1))
                        for t in cutlass.range_constexpr(4):
                            bq_u = _gvr_dev.f2u_rz((fmb_[t] - SMIN) * sc_s)
                            if bq_u > Uint32(NBS - 1):
                                bq_u = Uint32(NBS - 1)
                            _gvr_dev.atomic_add_cta(s_hist.iterator + Int32(bq_u), Int32(1))
                        j = j + Int32(BLK)
                cute.arch.barrier()

                _gvr_dev.scan_cross0(
                    s_hist,
                    TGT,
                    tidx,
                    s_res,
                    TGT2,
                    TGT * Int32(2),
                    s_hist,
                    nb=NBS,
                    zero=True,
                    two=True,
                    three=True,
                )
                cute.arch.barrier()

                tot0 = s_res[_gvr_dev.RES_TOT]
                b1v = s_res[_gvr_dev.RES_B]
                if sok != Int32(0):
                    if tot0 >= TGT:
                        T = _fmaf(cutlass.Float32(b1v), w, SMIN)
                t_ok = Int32(0)
                if T > cutlass.Float32(_NEG_INF):
                    if T < cutlass.Float32(_POS_INF):
                        t_ok = Int32(1)
                if t_ok == Int32(0):
                    T = GMIN
                if sok != Int32(0):
                    if tot0 >= TGT:
                        b2v = s_res[_gvr_dev.RES_B2]
                        if b2v >= Int32(0):
                            Tk = _fmaf(cutlass.Float32(b2v), w, SMIN)
                            d_ = _gvr_dev.fmax_f32(Tk - T, cutlass.Float32(0.0))
                            HIC = _gvr_dev.fmax_f32(
                                _fmaf(cutlass.Float32(4.0), d_, T),
                                _fmaf(cutlass.Float32(8.0), w, T),
                            )
                if tidx == Int32(0):
                    t5 = cutlass.Float32(_NEG_INF)
                    if sok != Int32(0):
                        if tot0 >= TGT * Int32(2):
                            b3v = s_res[_gvr_dev.RES_B3]
                            if b3v >= Int32(0):
                                if T > GMIN:
                                    T3 = _fmaf(cutlass.Float32(b3v), w, SMIN)
                                    if T3 < T:
                                        t5 = T3
                    s_tsh[0] = t5

                # ---- P3: single-pass streaming filter (and retry on r_row==1 if needed) ----
                listN = Int32(0)
                above = Int32(0)
                m = Int32(0)
                need = Int32(0)
                B_bin = Int32(0)
                SC = cutlass.Float32(1.0)
                TF = T
                complete = Int32(0)
                valid = Int32(0)
                alive = Int32(1)
                fr = [cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(U - PFD)]

                att = Int32(0)
                running = Int32(1)
                while running != Int32(0):
                    if att > Int32(0):
                        if fullsl != Int32(0):
                            for uu in cutlass.range_constexpr(PFD):
                                _gvr_dev.ld_g_f32x4(
                                    atom128, x_addr, c0 + tidx + Int32(uu * BLK), pf[uu]
                                )
                        else:
                            for uu in cutlass.range_constexpr(PFD):
                                i_ = c0 + tidx + Int32(uu * BLK)
                                ic = i_
                                if ic >= c1:
                                    ic = lim4
                                _gvr_dev.ld_g_f32x4(atom128, x_addr, ic, pf[uu])
                        if tidx < Int32(NBS):
                            s_hist[tidx] = Int32(0)
                        if tidx == Int32(0):
                            s_scal[0] = Int32(0)
                        cute.arch.barrier()

                    TF = T
                    hi = _gvr_dev.fmax_f32(GMAX, T)
                    if HIC > T:
                        if HIC < hi:
                            hi = HIC
                    WD = (hi - T) * cutlass.Float32(1.0 / 256.0)
                    if WD <= cutlass.Float32(0.0):
                        WD = cutlass.Float32(1e-30)
                    SC = cute.arch.rcp_approx(WD)

                    span = c1 - c0
                    step = Int32(BLK * U)
                    nFull = Int32(0)
                    rem_v = Int32(0)
                    if span > Int32(0):
                        nFull = span // step
                        rem_v = span - nFull * step
                    nFull = _pin_i32(nFull)
                    nIt = nFull
                    if rem_v > Int32(0):
                        nIt = nIt + Int32(1)
                    nIt = _pin_i32(nIt)

                    it = Int32(0)
                    while it < nIt:
                        i0 = c0 + it * step + tidx
                        M = Int32(0)
                        if it < nFull:
                            for uu in cutlass.range_constexpr(PFD, U):
                                _gvr_dev.ld_g_f32x4(
                                    atom128, x_addr, i0 + Int32(uu * BLK), fr[uu - PFD]
                                )
                            for uu in cutlass.range_constexpr(U):
                                vv = pf[uu] if uu < PFD else fr[uu - PFD]
                                for q in cutlass.range_constexpr(4):
                                    M = M | (Int32(vv[q] >= TF) << Int32(uu * 4 + q))
                        else:
                            for uu in cutlass.range_constexpr(PFD, U):
                                i_ = i0 + Int32(uu * BLK)
                                ic = i_
                                if ic >= c1:
                                    ic = lim4
                                _gvr_dev.ld_g_f32x4(atom128, x_addr, ic, fr[uu - PFD])
                            for uu in cutlass.range_constexpr(U):
                                vv = pf[uu] if uu < PFD else fr[uu - PFD]
                                if i0 + Int32(uu * BLK) < c1:
                                    for q in cutlass.range_constexpr(4):
                                        M = M | (Int32(vv[q] >= TF) << Int32(uu * 4 + q))

                        if it + Int32(1) < nIt:
                            j0 = i0 + step
                            if it + Int32(1) < nFull:
                                for uu in cutlass.range_constexpr(PFD):
                                    _gvr_dev.ld_g_f32x4(
                                        atom128, x_addr, j0 + Int32(uu * BLK), pf[uu]
                                    )
                            else:
                                for uu in cutlass.range_constexpr(PFD):
                                    j_ = j0 + Int32(uu * BLK)
                                    jc = j_
                                    if jc >= c1:
                                        jc = lim4
                                    _gvr_dev.ld_g_f32x4(atom128, x_addr, jc, pf[uu])

                        cnt = Int32(_gvr_dev.popc(M))
                        inc = _gvr_dev.warp_incl_scan_add(cnt, lane)
                        bpos = Int32(0)
                        if lane == Int32(31):
                            if inc != Int32(0):
                                bpos = _gvr_dev.atomic_add_cta(s_scal.iterator + 0, inc)
                        pos = cute.arch.shuffle_sync(bpos, Int32(31)) + (inc - cnt)

                        if M != Int32(0):
                            bp = _gvr_dev.ffs_m1(M)
                            M = M & (M - Int32(1))
                            idx = ((i0 + (bp >> Int32(2)) * Int32(BLK)) << Int32(2)) + (
                                bp & Int32(3)
                            )
                            xv = _gvr_dev.ldg_f32(x_addr, idx)
                            while M != Int32(0):
                                bp2 = _gvr_dev.ffs_m1(M)
                                M = M & (M - Int32(1))
                                idx2 = ((i0 + (bp2 >> Int32(2)) * Int32(BLK)) << Int32(2)) + (
                                    bp2 & Int32(3)
                                )
                                xv2 = _gvr_dev.ldg_f32(x_addr, idx2)
                                pos = self._emitc(xv, idx, pos, TF, SC, hb_pin, cb2_pin, is_split)
                                idx = idx2
                                xv = xv2
                            pos = self._emitc(xv, idx, pos, TF, SC, hb_pin, cb2_pin, is_split)
                        it = it + Int32(1)

                    # Scalar tail (part 0 only)
                    i_t = tidx
                    while i_t < tailn:
                        x_t = _gvr_dev.ldg_f32(x_addr, tail0 + i_t)
                        if x_t >= TF:
                            post = _gvr_dev.atomic_add_cta(s_scal.iterator + 0, Int32(1))
                            self._emitc(x_t, tail0 + i_t, post, TF, SC, hb_pin, cb2_pin, is_split)
                        i_t = i_t + Int32(BLK)

                    cute.arch.barrier()
                    myn = s_scal[0]

                    if is_split != Int32(0):
                        # ---- Multi-CTA split hand-off via shared 20 MiB workspace ----
                        if tidx == Int32(0):
                            pgo = cute.make_ptr(
                                Int32,
                                goff_addr + row64 * Int64(4),
                                cute.AddressSpace.gmem,
                                assumed_align=4,
                            )
                            s_scal[3] = Int32(cute.arch.atomic_add(pgo, myn))
                        cute.arch.barrier()
                        base = s_scal[3]
                        if myn <= Int32(SCPB):
                            i_p = tidx
                            while i_p < myn:
                                p_dst = base + i_p
                                if p_dst < Int32(GCAP):
                                    _st_g_u64(
                                        gbuf_row + Int64(p_dst) * Int64(8),
                                        s_cbuf2[i_p],
                                    )
                                i_p = i_p + Int32(BLK)
                        else:
                            if tidx == Int32(0):
                                s_scal[0] = Int32(0)
                            cute.arch.barrier()
                            lo2 = c0 << Int32(2)
                            hi2 = c1 << Int32(2)
                            i_p = lo2 + tidx
                            while i_p < hi2:
                                x_o = _gvr_dev.ldg_f32(x_addr, i_p)
                                if x_o >= TF:
                                    pq = _gvr_dev.atomic_add_cta(s_scal.iterator + 0, Int32(1))
                                    p_dst = base + pq
                                    if p_dst < Int32(GCAP):
                                        _st_g_u64(
                                            gbuf_row + Int64(p_dst) * Int64(8),
                                            (Uint64(Uint32(i_p)) << Uint64(32))
                                            | Uint64(_gvr_dev.u32_of_f32(x_o)),
                                        )
                                i_p = i_p + Int32(BLK)
                            i_p = tidx
                            while i_p < tailn:
                                x_o = _gvr_dev.ldg_f32(x_addr, tail0 + i_p)
                                if x_o >= TF:
                                    pq = _gvr_dev.atomic_add_cta(s_scal.iterator + 0, Int32(1))
                                    p_dst = base + pq
                                    if p_dst < Int32(GCAP):
                                        _st_g_u64(
                                            gbuf_row + Int64(p_dst) * Int64(8),
                                            (Uint64(Uint32(tail0 + i_p)) << Uint64(32))
                                            | Uint64(_gvr_dev.u32_of_f32(x_o)),
                                        )
                                i_p = i_p + Int32(BLK)
                        cute.arch.barrier()
                        if tidx == Int32(0):
                            _gvr_dev.threadfence_gpu()
                            pdon = cute.make_ptr(
                                Int64,
                                gdon_addr + row64 * Int64(8),
                                cute.AddressSpace.gmem,
                                assumed_align=8,
                            )
                            s_pk[0] = _gvr_dev.atomic_add_u64_gpu(pdon, Int64(1 << 32) + Int64(myn))
                        cute.arch.barrier()
                        pk = s_pk[0]
                        alive = Int32(0)
                        if Int32(pk >> Int64(32)) == r_row - Int32(1):
                            alive = Int32(1)
                        if alive != Int32(0):
                            _gvr_dev.threadfence_gpu()
                            if tidx == Int32(0):
                                _st_g_u32(goff_addr + row64 * Int64(4), Int32(0))
                                _st_g_u64(gdon_addr + row64 * Int64(8), Uint64(0))
                            total = Int32(pk & Int64(0xFFFFFFFF)) + myn
                            if total <= Int32(GCAP):
                                listN = total
                                i_m = tidx
                                while i_m < listN:
                                    gvx, gvy = _gvr_dev._ldcg_v2_i32(
                                        gbuf_row + Int64(i_m) * Int64(8)
                                    )
                                    s_cbuf2[i_m] = (Uint64(Uint32(gvy)) << Uint64(32)) | Uint64(
                                        Uint32(gvx)
                                    )
                                    bq_u = _gvr_dev.f2u_rz((_gvr_dev.f32_of_i32(gvx) - TF) * SC)
                                    if bq_u > Uint32(NBS - 1):
                                        bq_u = Uint32(NBS - 1)
                                    bq = Int32(bq_u)
                                    _red_shared_add1(hb_pin + (bq << Int32(2)))
                                    i_m = i_m + Int32(BLK)
                                cute.arch.barrier()
                                _gvr_dev.scan_cross0(
                                    s_hist,
                                    k,
                                    tidx,
                                    s_res,
                                    Int32(0),
                                    Int32(0),
                                    s_hist,
                                    nb=NBS,
                                    zero=False,
                                )
                                cute.arch.barrier()
                                if s_res[_gvr_dev.RES_TOT] >= k:
                                    valid = Int32(1)
                                    complete = Int32(1)
                                    above = s_res[_gvr_dev.RES_ABOVE]
                                    m = s_res[_gvr_dev.RES_M]
                                    need = k - above
                                    B_bin = s_res[_gvr_dev.RES_B]
                        running = Int32(0)
                    else:
                        # ---- Single-CTA fast path (zero workspace traffic) ----
                        _gvr_dev.scan_cross0(
                            s_hist,
                            k,
                            tidx,
                            s_res,
                            Int32(0),
                            Int32(0),
                            s_hist,
                            nb=NBS,
                            zero=False,
                        )
                        cute.arch.barrier()
                        if s_res[_gvr_dev.RES_TOT] >= k:
                            valid = Int32(1)
                            complete = Int32(0)
                            if myn <= Int32(SCPB):
                                complete = Int32(1)
                            listN = myn
                            above = s_res[_gvr_dev.RES_ABOVE]
                            m = s_res[_gvr_dev.RES_M]
                            need = k - above
                            B_bin = s_res[_gvr_dev.RES_B]
                            running = Int32(0)
                        else:
                            if att >= Int32(2):
                                running = Int32(0)
                            else:
                                tshtaken = Int32(0)
                                if att == Int32(0):
                                    T5 = s_tsh[0]
                                    if T5 > cutlass.Float32(_NEG_INF):
                                        if T5 < TF:
                                            T = T5
                                            tshtaken = Int32(1)
                                if tshtaken != Int32(0):
                                    cute.arch.barrier()
                                else:
                                    if T <= GMIN:
                                        running = Int32(0)
                                    else:
                                        T = GMIN
                                        cute.arch.barrier()
                    att = att + Int32(1)

                # ---- P5/P6/Degen classification & emit into SMEM out_row ----
                if alive != Int32(0):
                    whole = Int32(0)
                    if valid != Int32(0):
                        if need >= m:
                            whole = Int32(1)
                    lim1 = above
                    if whole != Int32(0):
                        lim1 = above + m
                    degen = Int32(0)
                    if valid == Int32(0):
                        degen = Int32(1)
                    if m > Int32(CMPB):
                        degen = Int32(1)
                    mc = Int32(0)
                    if degen == Int32(0):
                        mc = m

                    if degen == Int32(0):
                        if complete != Int32(0):
                            i_e = tidx
                            while i_e < listN:
                                pk64 = s_cbuf2[i_e]
                                vx = Int32(Uint32(pk64 & Uint64(0xFFFFFFFF)))
                                idv = Int32(pk64 >> Uint64(32))
                                xv = _gvr_dev.f32_of_i32(vx)
                                bq_u = _gvr_dev.f2u_rz((xv - TF) * SC)
                                if bq_u > Uint32(NBS - 1):
                                    bq_u = Uint32(NBS - 1)
                                bq = Int32(bq_u)
                                if bq >= B_bin:
                                    p = _gvr_dev.atomic_add_cta(s_hist.iterator + bq, Int32(1))
                                    if p < lim1:
                                        out_row[p] = idv
                                    else:
                                        if whole == Int32(0):
                                            q2 = p - above
                                            if q2 < Int32(CMPB):
                                                kk = _gvr_dev.fkey(xv)
                                                s_ck64[q2] = (Uint64(kk) << Uint64(32)) | Uint64(
                                                    Uint32(idv)
                                                )
                                i_e = i_e + Int32(BLK)
                        else:
                            # Incomplete single-CTA re-sweep over [0, n)
                            i_e = tidx
                            while i_e < n:
                                xv = _gvr_dev.ldg_f32(x_addr, i_e)
                                if xv >= TF:
                                    bq_u = _gvr_dev.f2u_rz((xv - TF) * SC)
                                    if bq_u > Uint32(NBS - 1):
                                        bq_u = Uint32(NBS - 1)
                                    bq = Int32(bq_u)
                                    if bq >= B_bin:
                                        p = _gvr_dev.atomic_add_cta(s_hist.iterator + bq, Int32(1))
                                        if p < lim1:
                                            out_row[p] = i_e
                                        else:
                                            if whole == Int32(0):
                                                q2 = p - above
                                                if q2 < Int32(CMPB):
                                                    s_ck64[q2] = (
                                                        Uint64(_gvr_dev.fkey(xv)) << Uint64(32)
                                                    ) | Uint64(Uint32(i_e))
                                i_e = i_e + Int32(BLK)

                        # ---- P6: crossing-bin exact refinement ----
                        if whole == Int32(0):
                            cute.arch.barrier()
                            if mc <= Int32(QUADC_CLUS):
                                if mc <= Int32(32):
                                    rank_lane = lane
                                    rank_i = tidx >> Int32(5)
                                    if rank_i < mc:
                                        vote_hi = Uint32(0)
                                        vote_lo = Uint32(0)
                                        if rank_lane < mc:
                                            vote64 = Uint64(s_ck64[rank_lane])
                                            vote_hi = Uint32(vote64 >> Uint64(32))
                                            vote_lo = Uint32(vote64 & Uint64(0xFFFFFFFF))
                                        while rank_i < mc:
                                            target_hi = cute.arch.shuffle_sync(vote_hi, rank_i)
                                            target_lo = cute.arch.shuffle_sync(vote_lo, rank_i)
                                            rank_vote = Int32(0)
                                            if rank_lane < mc:
                                                if vote_hi > target_hi:
                                                    rank_vote = Int32(1)
                                                if vote_hi == target_hi:
                                                    if vote_lo > target_lo:
                                                        rank_vote = Int32(1)
                                            rank_count = _gvr_dev.popc(
                                                _gvr_dev.ballot(rank_vote != Int32(0))
                                            )
                                            if rank_lane == Int32(0):
                                                if rank_count < need:
                                                    out_row[above + rank_count] = Int32(target_lo)
                                            rank_i = rank_i + Int32(NW)
                                else:
                                    mc2 = mc & Int32(~1)
                                    i_r = tidx
                                    while i_r < mc:
                                        u64v = s_ck64[i_r]
                                        r_ = Int32(0)
                                        jq = Int32(0)
                                        while jq < mc2:
                                            vlo, vhi = _gvr_dev._lds_v2_u64(ck_addr + jq * Int32(8))
                                            r_ = (
                                                r_
                                                + Int32(vlo > Uint64(u64v))
                                                + Int32(vhi > Uint64(u64v))
                                            )
                                            jq = jq + Int32(2)
                                        if mc2 < mc:
                                            r_ = r_ + Int32(Uint64(s_ck64[mc2]) > Uint64(u64v))
                                        if r_ < need:
                                            out_row[above + r_] = Int32(
                                                Uint32(Uint64(u64v) & Uint64(0xFFFFFFFF))
                                            )
                                        i_r = i_r + Int32(BLK)
                            else:
                                if tidx == Int32(0):
                                    s_kmm[0] = Uint32(0xFFFFFFFF)
                                    s_kmm[1] = Uint32(0)
                                if tidx < Int32(NBS):
                                    s_hist[tidx] = Int32(0)
                                cute.arch.barrier()
                                i_k = tidx
                                while i_k < mc:
                                    kk = Uint32(s_ck64[i_k] >> Uint64(32))
                                    _gvr_dev.atomic_min_cta(s_kmm.iterator + 0, kk)
                                    _gvr_dev.atomic_max_cta(s_kmm.iterator + 1, kk)
                                    i_k = i_k + Int32(BLK)
                                cute.arch.barrier()
                                rlo = s_kmm[0]
                                rhi = s_kmm[1]
                                ethr = Int64(Uint32(rlo))
                                aboveC = Int32(0)
                                needC = need
                                mm = mc
                                brk = Int32(0)
                                lev = Int32(0)
                                while brk == Int32(0):
                                    if needC == mm:
                                        ethr = Int64(Uint32(rlo)) - Int64(1)
                                        aboveC = aboveC + mm
                                        needC = Int32(0)
                                        brk = Int32(1)
                                    elif Uint32(rlo) >= Uint32(rhi):
                                        ethr = Int64(Uint32(rlo))
                                        brk = Int32(1)
                                    elif lev >= Int32(6):
                                        ethr = Int64(Uint32(rlo))
                                        brk = Int32(1)
                                    else:
                                        d2 = Uint32(rhi) - Uint32(rlo)
                                        b2_ = Int32(32) - _gvr_dev.clz_i32(Int32(d2 | Uint32(1)))
                                        sh2 = b2_ - Int32(LB)
                                        if sh2 < Int32(0):
                                            sh2 = Int32(0)
                                        sh2u = Uint32(sh2)
                                        i_k = tidx
                                        while i_k < mc:
                                            uq = Uint32(s_ck64[i_k] >> Uint64(32))
                                            if uq >= Uint32(rlo):
                                                if uq <= Uint32(rhi):
                                                    du = (uq - Uint32(rlo)) >> sh2u
                                                    if du > Uint32(NBS - 1):
                                                        du = Uint32(NBS - 1)
                                                    _gvr_dev.atomic_add_cta(
                                                        s_hist.iterator + Int32(du), Int32(1)
                                                    )
                                            i_k = i_k + Int32(BLK)
                                        cute.arch.barrier()
                                        _gvr_dev.scan_cross0(
                                            s_hist,
                                            needC,
                                            tidx,
                                            s_res,
                                            Int32(0),
                                            Int32(0),
                                            s_hist,
                                            nb=NBS,
                                            zero=True,
                                        )
                                        cute.arch.barrier()
                                        aboveC = aboveC + s_res[_gvr_dev.RES_ABOVE]
                                        needC = needC - s_res[_gvr_dev.RES_ABOVE]
                                        mm = s_res[_gvr_dev.RES_M]
                                        sB = s_res[_gvr_dev.RES_B]
                                        nlo = Uint32(rlo) + (Uint32(sB) << sh2u)
                                        if sB != Int32(NBS - 1):
                                            rhi = nlo + ((Uint32(1) << sh2u) - Uint32(1))
                                        rlo = nlo
                                        lev = lev + Int32(1)
                                if tidx == Int32(0):
                                    s_scal[1] = Int32(0)
                                    s_scal[2] = Int32(0)
                                cute.arch.barrier()
                                it2 = (mc + Int32(BLK - 1)) // Int32(BLK)
                                it_e = Int32(0)
                                while it_e < it2:
                                    i_k = it_e * Int32(BLK) + tidx
                                    p1 = Int32(0)
                                    p2 = Int32(0)
                                    idv_k = Int32(0)
                                    if i_k < mc:
                                        w64 = s_ck64[i_k]
                                        iu = Int64(Uint32(w64 >> Uint64(32)))
                                        idv_k = Int32(Uint32(w64 & Uint64(0xFFFFFFFF)))
                                        if iu > ethr:
                                            p1 = Int32(1)
                                        if iu == ethr:
                                            p2 = Int32(1)
                                    self._ballot_pair_emit(
                                        p1,
                                        p2,
                                        idv_k,
                                        above,
                                        aboveC,
                                        above + aboveC,
                                        needC,
                                        out_row,
                                        s_scal,
                                        lane,
                                    )
                                    it_e = it_e + Int32(1)
                    else:
                        # ---- Degen A (over staged s_cbuf2) or Degen B (exact whole-row radix) ----
                        dga = Int32(0)
                        if valid != Int32(0):
                            if complete != Int32(0):
                                dga = Int32(1)
                        if dga != Int32(0):
                            rlo = Uint32(0)
                            rhi = Uint32(0xFFFFFFFF)
                            above2 = Int32(0)
                            need2 = k
                            m2 = listN
                            ethr = Int64(0)
                            tie_m = Int32(1)
                            if tidx < Int32(NBS):
                                s_hist[tidx] = Int32(0)
                            cute.arch.barrier()
                            brk = Int32(0)
                            lev = Int32(0)
                            while brk == Int32(0):
                                if need2 == m2:
                                    ethr = Int64(Uint32(rlo)) - Int64(1)
                                    above2 = above2 + m2
                                    need2 = Int32(0)
                                    tie_m = Int32(0)
                                    brk = Int32(1)
                                elif Uint32(rlo) >= Uint32(rhi):
                                    ethr = Int64(Uint32(rlo))
                                    brk = Int32(1)
                                elif lev >= Int32(8):
                                    ethr = Int64(Uint32(rlo))
                                    brk = Int32(1)
                                else:
                                    d2 = Uint32(rhi) - Uint32(rlo)
                                    b2_ = Int32(32) - _gvr_dev.clz_i32(Int32(d2 | Uint32(1)))
                                    sh2 = b2_ - Int32(LB)
                                    if sh2 < Int32(0):
                                        sh2 = Int32(0)
                                    sh2u = Uint32(sh2)
                                    i_d = tidx
                                    while i_d < listN:
                                        pk64 = s_cbuf2[i_d]
                                        uq = _gvr_dev.fkey_bits(Uint32(pk64 & Uint64(0xFFFFFFFF)))
                                        if uq >= Uint32(rlo):
                                            if uq <= Uint32(rhi):
                                                du = (uq - Uint32(rlo)) >> sh2u
                                                if du > Uint32(NBS - 1):
                                                    du = Uint32(NBS - 1)
                                                _gvr_dev.atomic_add_cta(
                                                    s_hist.iterator + Int32(du), Int32(1)
                                                )
                                        i_d = i_d + Int32(BLK)
                                    cute.arch.barrier()
                                    _gvr_dev.scan_cross0(
                                        s_hist,
                                        need2,
                                        tidx,
                                        s_res,
                                        Int32(0),
                                        Int32(0),
                                        s_hist,
                                        nb=NBS,
                                        zero=True,
                                    )
                                    cute.arch.barrier()
                                    above2 = above2 + s_res[_gvr_dev.RES_ABOVE]
                                    need2 = need2 - s_res[_gvr_dev.RES_ABOVE]
                                    m2 = s_res[_gvr_dev.RES_M]
                                    sB = s_res[_gvr_dev.RES_B]
                                    nlo = Uint32(rlo) + (Uint32(sB) << sh2u)
                                    if sB != Int32(NBS - 1):
                                        rhi = nlo + ((Uint32(1) << sh2u) - Uint32(1))
                                    rlo = nlo
                                    lev = lev + Int32(1)
                            if tidx == Int32(0):
                                s_scal[1] = Int32(0)
                                s_scal[2] = Int32(0)
                            cute.arch.barrier()
                            nA = k
                            nT = Int32(0)
                            if tie_m != Int32(0):
                                nA = above2
                                nT = need2
                            it2 = (listN + Int32(BLK - 1)) // Int32(BLK)
                            it_d = Int32(0)
                            while it_d < it2:
                                i_d = it_d * Int32(BLK) + tidx
                                p1 = Int32(0)
                                p2 = Int32(0)
                                idv_d = Int32(0)
                                if i_d < listN:
                                    pk64 = s_cbuf2[i_d]
                                    uq = _gvr_dev.fkey_bits(Uint32(pk64 & Uint64(0xFFFFFFFF)))
                                    idv_d = Int32(pk64 >> Uint64(32))
                                    iu = Int64(uq)
                                    if iu > ethr:
                                        p1 = Int32(1)
                                    if tie_m != Int32(0):
                                        if iu == ethr:
                                            p2 = Int32(1)
                                self._ballot_pair_emit(
                                    p1, p2, idv_d, Int32(0), nA, nA, nT, out_row, s_scal, lane
                                )
                                it_d = it_d + Int32(1)
                        else:
                            rlo = Uint32(0)
                            rhi = Uint32(0xFFFFFFFF)
                            above2 = Int32(0)
                            need2 = k
                            m2 = n
                            ethr = Int64(0)
                            tie_m = Int32(1)
                            if tidx < Int32(NBS):
                                s_hist[tidx] = Int32(0)
                            cute.arch.barrier()
                            brk = Int32(0)
                            lev = Int32(0)
                            while brk == Int32(0):
                                if need2 == m2:
                                    ethr = Int64(Uint32(rlo)) - Int64(1)
                                    above2 = above2 + m2
                                    need2 = Int32(0)
                                    tie_m = Int32(0)
                                    brk = Int32(1)
                                elif Uint32(rlo) >= Uint32(rhi):
                                    ethr = Int64(Uint32(rlo))
                                    brk = Int32(1)
                                elif lev >= Int32(8):
                                    ethr = Int64(Uint32(rlo))
                                    brk = Int32(1)
                                else:
                                    d2 = Uint32(rhi) - Uint32(rlo)
                                    b2_ = Int32(32) - _gvr_dev.clz_i32(Int32(d2 | Uint32(1)))
                                    sh2 = b2_ - Int32(LB)
                                    if sh2 < Int32(0):
                                        sh2 = Int32(0)
                                    sh2u = Uint32(sh2)
                                    i_d = tidx
                                    while i_d < n:
                                        uq = _gvr_dev.fkey(_gvr_dev.ldg_f32(x_addr, i_d))
                                        if uq >= Uint32(rlo):
                                            if uq <= Uint32(rhi):
                                                du = (uq - Uint32(rlo)) >> sh2u
                                                if du > Uint32(NBS - 1):
                                                    du = Uint32(NBS - 1)
                                                _gvr_dev.atomic_add_cta(
                                                    s_hist.iterator + Int32(du), Int32(1)
                                                )
                                        i_d = i_d + Int32(BLK)
                                    cute.arch.barrier()
                                    _gvr_dev.scan_cross0(
                                        s_hist,
                                        need2,
                                        tidx,
                                        s_res,
                                        Int32(0),
                                        Int32(0),
                                        s_hist,
                                        nb=NBS,
                                        zero=True,
                                    )
                                    cute.arch.barrier()
                                    above2 = above2 + s_res[_gvr_dev.RES_ABOVE]
                                    need2 = need2 - s_res[_gvr_dev.RES_ABOVE]
                                    m2 = s_res[_gvr_dev.RES_M]
                                    sB = s_res[_gvr_dev.RES_B]
                                    nlo = Uint32(rlo) + (Uint32(sB) << sh2u)
                                    if sB != Int32(NBS - 1):
                                        rhi = nlo + ((Uint32(1) << sh2u) - Uint32(1))
                                    rlo = nlo
                                    lev = lev + Int32(1)
                            if tidx == Int32(0):
                                s_scal[1] = Int32(0)
                                s_scal[2] = Int32(0)
                            cute.arch.barrier()
                            nA = k
                            nT = Int32(0)
                            if tie_m != Int32(0):
                                nA = above2
                                nT = need2
                            it2 = (n + Int32(BLK - 1)) // Int32(BLK)
                            it_d = Int32(0)
                            while it_d < it2:
                                i_d = it_d * Int32(BLK) + tidx
                                p1 = Int32(0)
                                p2 = Int32(0)
                                if i_d < n:
                                    iu = Int64(_gvr_dev.fkey(_gvr_dev.ldg_f32(x_addr, i_d)))
                                    if iu > ethr:
                                        p1 = Int32(1)
                                    if tie_m != Int32(0):
                                        if iu == ethr:
                                            p2 = Int32(1)
                                self._ballot_pair_emit(
                                    p1, p2, i_d, Int32(0), nA, nA, nT, out_row, s_scal, lane
                                )
                                it_d = it_d + Int32(1)

                    # ---- Coalesced 16-byte copy-out from SMEM out_row to out[row] ----
                    cute.arch.barrier()
                    output_atom = _gvr_dev.smem_atom_i32_128()
                    output_fragment = cute.make_rmem_tensor((4,), Int32)
                    output_i = tidx * Int32(4)
                    while output_i + Int32(3) < k:
                        _gvr_dev.lds128_i32(
                            output_atom,
                            out_row.iterator.toint(),
                            output_i * Int32(4),
                            output_fragment,
                        )
                        output_span = cute.make_tensor(
                            cute.make_ptr(
                                Int32,
                                out[row, None].iterator.toint() + Int64(output_i * Int32(4)),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout((4,)),
                        )
                        cute.copy(output_atom, output_fragment, output_span)
                        output_i = output_i + Int32(4 * BLK)
            else:
                # ---- Short-row epilogue (n_row <= k): identity 0..n_row-1 then -1 ----
                if part == Int32(0):
                    i_s = tidx
                    while i_s < n_row:
                        out[row, i_s] = i_s
                        i_s = i_s + Int32(BLK)
                    j_s = n_row + tidx
                    while j_s < k:
                        out[row, j_s] = Int32(-1)
                        j_s = j_s + Int32(BLK)

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        kv_lens: cute.Tensor,
        out: cute.Tensor,
        ws: cute.Tensor,
        num_rows: Int32,
        npad: Int32,
        n_cap: Int32,
        grid_ctas: Int32,
        min_split_len: Int32,
        max_r: Int32,
        stream,
    ):
        self.kernel(
            logits,
            kv_lens,
            out,
            ws,
            num_rows,
            npad,
            n_cap,
            grid_ctas,
            min_split_len,
            max_r,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(BLK, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.pdl,
        )


GvrRaggedSplitTopkDecodeKernel.kernel.set_name_prefix(
    GvrRaggedSplitTopkDecodeKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@dataclass(frozen=True)
class CompiledGvrRaggedTopk:
    """Load-time compiled dynamic ragged split-K GVR top-K decode launcher."""

    launcher: Any
    next_n: int
    top_k: int
    use_pdl: bool
    grid_ctas: int


_RAGGED_CACHE: dict[tuple[int, int, int, bool, int], CompiledGvrRaggedTopk] = {}


def compute_single_wave_grid_ctas(sm_count: int, next_n: int = 4) -> int:
    """Return single-wave CTA count aligned to ``next_n`` (e.g. 212 = 53 * 4 on 212-SM SM107)."""
    if next_n <= 0:
        raise ValueError(f"next_n must be positive, got {next_n}")
    grid_ctas = (int(sm_count) // int(next_n)) * int(next_n)
    return max(int(next_n), grid_ctas)


def build_gvr_ragged_topk(
    device_id: int,
    *,
    next_n: int = 4,
    top_k: int = TOP_K,
    use_pdl: bool = True,
    sm_count: int | None = None,
) -> CompiledGvrRaggedTopk:
    """Compile the single-wave dynamic ragged split-K GVR decode kernel once before capture."""
    sms = (
        int(sm_count)
        if sm_count is not None
        else int(torch.cuda.get_device_properties(device_id).multi_processor_count)
    )
    grid_ctas = compute_single_wave_grid_ctas(sms, next_n)
    key = (int(device_id), int(next_n), int(top_k), bool(use_pdl), int(grid_ctas))
    hit = _RAGGED_CACHE.get(key)
    if hit is not None:
        return hit

    kern = GvrRaggedSplitTopkDecodeKernel(next_n=next_n, top_k=top_k, use_pdl=use_pdl)
    r0, c0 = cute.sym_int(), cute.sym_int()
    v0 = cute.sym_int()
    r2 = cute.sym_int()
    w0 = cute.sym_int()
    logits_fake = _crt.make_fake_compact_tensor(
        cutlass.Float32, (r0, c0), stride_order=(1, 0), assumed_align=16
    )
    kv_fake = _crt.make_fake_compact_tensor(
        cutlass.Int32, (v0,), stride_order=(0,), assumed_align=4
    )
    out_fake = _crt.make_fake_compact_tensor(
        cutlass.Int32, (r2, top_k), stride_order=(1, 0), assumed_align=16
    )
    ws_fake = _crt.make_fake_compact_tensor(
        cutlass.Int32, (w0,), stride_order=(0,), assumed_align=16
    )
    fake_stream = _crt.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device_id):
        launcher = cute.compile(
            kern,
            logits_fake,
            kv_fake,
            out_fake,
            ws_fake,
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(grid_ctas),
            Int32(DEFAULT_MIN_SPLIT_LEN),
            Int32(DEFAULT_MAX_R),
            stream=fake_stream,
            options="--enable-tvm-ffi",
        )
    compiled = CompiledGvrRaggedTopk(
        launcher=launcher,
        next_n=int(next_n),
        top_k=int(top_k),
        use_pdl=bool(use_pdl),
        grid_ctas=int(grid_ctas),
    )
    _RAGGED_CACHE[key] = compiled
    return compiled


def run_gvr_ragged_topk(
    logits: torch.Tensor,
    kv_lens: torch.Tensor,
    indices: torch.Tensor,
    workspace: torch.Tensor,
    compiled: CompiledGvrRaggedTopk,
    *,
    min_split_len: int = DEFAULT_MIN_SPLIT_LEN,
    max_r: int = DEFAULT_MAX_R,
    grid_ctas: int | None = None,
) -> torch.Tensor:
    """Execute the compiled dynamic ragged split-K GVR decode top-K kernel."""
    num_rows, n_cap = int(logits.shape[0]), int(logits.shape[1])
    if num_rows == 0:
        return indices
    if num_rows % compiled.next_n != 0:
        raise RuntimeError(f"logits rows {num_rows} must be a multiple of next_n={compiled.next_n}")
    if num_rows // compiled.next_n > MAX_REQS_PER_LAUNCH:
        raise RuntimeError(
            f"request count {num_rows // compiled.next_n} exceeds MAX_REQS_PER_LAUNCH={MAX_REQS_PER_LAUNCH}"
        )
    if (
        indices.shape != (num_rows, compiled.top_k)
        or indices.dtype != torch.int32
        or not indices.is_contiguous()
    ):
        raise RuntimeError(
            f"indices must be contiguous int32 [{num_rows}, {compiled.top_k}], "
            f"got {tuple(indices.shape)} {indices.dtype}"
        )
    if logits.stride(1) != 1:
        raise RuntimeError(f"logits inner stride must be 1, got {logits.stride(1)}")
    npad = int(logits.stride(0)) if num_rows > 1 else n_cap
    lg = logits
    if not logits.is_contiguous():
        need = int(logits.storage_offset()) + num_rows * npad
        if logits.untyped_storage().size() // 4 < need:
            raise RuntimeError("logits view storage too small to widen to its row stride")
        lg = logits.as_strided((num_rows, npad), (npad, 1), logits.storage_offset())
    if npad & 3:
        raise RuntimeError(f"npad must be a multiple of 4, got {npad}")
    if lg.data_ptr() & 15 or indices.data_ptr() & 15:
        raise RuntimeError("logits and indices bases must be 16-byte aligned")
    if workspace.numel() * workspace.element_size() < WS_BYTES:
        raise RuntimeError(f"workspace too small: need {WS_BYTES} bytes")
    ws = kernel_view(workspace)
    g_ctas = compiled.grid_ctas if grid_ctas is None else int(grid_ctas)
    compiled.launcher(
        lg,
        kv_lens,
        indices,
        ws,
        num_rows,
        npad,
        n_cap,
        g_ctas,
        int(min_split_len),
        int(max_r),
    )
    return indices
