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
"""Hop-routing head kernel for GLM-5.2 sm_103 TP8 three-kernel MoE.

    hop_route(transport, flags, residual, gamma, eps, router_weight, bias, residual_out, norm_out,
              route_ids, route_idw, x_codes, x_sf, x_ready, tag=..., global_scale=...,
              routed_scaling_factor=2.5)

The attention output projection (in front of this kernel on the stream) stores every rank's partial
of the ``T`` rows into the current buffer of the post-attention hop's Lamport transport
(``[row][rank][6144]`` BF16 in each of three rotating buffers; ``flags`` = {current buffer, bytes
to clear in the previous one, arrivals, 0}). Per rank the kernel computes, for the routed-expert
kernel (K2) behind it:

* the hop: ``residual_out = bf16(bf16(sum of the 8 partials in rank order) + residual)`` and the
  normed rows ``norm_out = bf16((residual_out * rsqrt(mean(bf16(residual_out^2)) + eps)) * gamma)``
  (for the shared expert);
* the routing: ``logits = norm_out @ router_weight.T`` (FP32 sums; with ``fact=True``, the router
  multiplies ``bf16(residual_out * gamma)`` and owners multiply the sums by the row's rsqrt),
  ``score = 0.5 tanh(logit / 2) + 0.5 + bias``, the eight largest (ties: the smaller expert) and
  their weights ``bf16((score - bias) * scale / sum)``, stored as K2's tagged words
  ``route_ids`` / ``route_idw``;
* the NVFP4 copy of ``norm_out``: ``x_codes`` / ``x_sf`` and the 8 words of ``x_ready``.

Grid: four clusters of eight CTAs (384 threads). Cluster ``q`` owns experts ``[64 q, 64 q + 64)``,
CTA ``s`` of a cluster columns ``[768 s, 768 s + 768)``. Before the grid dependency wait it copies
its slice of the router weight (64 rows of 1536 bytes) into shared memory; behind it, it polls its
columns of every row and rank in the transport, sums them, exchanges per-row sums of squares across
its cluster through distributed shared memory, runs warp-level BF16 MMAs for the router, and hands
the partial logits of experts ``8 s' ..`` to CTA ``s'`` of its cluster, which completes them and
stores the scores. CTA ``t`` of cluster 3 ranks token ``t``. Cluster 0 stores ``residual_out``,
``norm_out``, and the NVFP4 rows. Every CTA clears its share of the previous call's buffer and
counts itself in ``flags[2]`` behind its read of the protocol state; CTA 0 advances the state once
all CTAs have read it.

``gather`` ([8, 256] 8-byte words, every lower half 0x80000000 at first) carries the scores to the
ranking CTAs, which empty it again. Calls on a device must not overlap.
"""

import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_ptr

from . import ptx_hop as px

HID, EXPERTS, TOPK, RANKS = 6144, 256, 8, 8
T_MAX = 8
CL = 8  # CTAs of a cluster: column slices
COLS = HID // CL  # 768 columns a CTA
VECS = COLS // 8  # 16-byte vectors of a row slice
QS = 4  # clusters: expert groups
EPQ = EXPERTS // QS  # 64 experts a cluster
EPO = EPQ // CL  # 8 experts a CTA completes
THREADS = 384
WARPS = THREADS // 32
GRID = QS * CL
ROW_BYTES = COLS * 2
STRIDE = ROW_BYTES + 16  # shared-memory row stride (conflict-free ldmatrix)
BUF_BYTES = T_MAX * RANKS * HID * 2  # one Lamport buffer
N_BUF = 3
KSPLIT = WARPS // 4  # warps a 16-expert tile of the router
K_STEPS = COLS // 16 // KSPLIT  # mma k-steps a warp
SENT = -2147483648  # 0x80000000
EMPTY64 = -9223372034707292160  # 0x8000000080000000
INT_MIN = -2147483648
RANKER_Q = 3


def _lo_word(w: Int64) -> Int32:
    return Int32(w & Int64(0xFFFFFFFF))


def _hi_word(w: Int64) -> Int32:
    return Int32((w >> Int64(32)) & Int64(0xFFFFFFFF))


def _sortable(bits: Int32) -> Int32:
    """Signed order of the FP32 ``bits``' values (flip the magnitude bits of a negative one)."""
    return bits ^ ((bits >> 31) & Int32(0x7FFFFFFF))


class GlmMoeHopRoute:
    """One compiled variant: ``tokens`` rows."""

    def __init__(self, tokens: int, *, pdl: bool = True, fact: bool = True):
        assert 1 <= tokens <= T_MAX
        self.T = tokens
        self.pdl = pdl
        # ``fact``: the router multiplies bf16(residual_out * gamma) and the owners scale the sums
        # by the row's rsqrt, so the MMAs do not wait for the cluster's sums of squares.
        self.FACT = fact
        self.ITEMS = tokens * VECS
        self.PASSES = -(-self.ITEMS // THREADS)

    @cute.jit
    def __call__(
        self,
        ws: cute.Pointer,
        flags: cute.Pointer,
        residual: cute.Pointer,
        gamma: cute.Pointer,
        router_w: cute.Pointer,
        bias: cute.Pointer,
        residual_out: cute.Pointer,
        norm_out: cute.Pointer,
        gather: cute.Pointer,
        route_ids: cute.Pointer,
        route_idw: cute.Pointer,
        x_codes: cute.Pointer,
        x_sf: cute.Pointer,
        x_ready: cute.Pointer,
        tag: Int32,
        gsf_bits: Int32,
        eps_bits: Int32,
        scale_bits: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            ws,
            flags,
            residual,
            gamma,
            router_w,
            bias,
            residual_out,
            norm_out,
            gather,
            route_ids,
            route_idw,
            x_codes,
            x_sf,
            x_ready,
            tag,
            gsf_bits,
            eps_bits,
            scale_bits,
        ).launch(
            grid=(GRID, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(CL, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        ws: cute.Pointer,
        flags: cute.Pointer,
        residual: cute.Pointer,
        gamma: cute.Pointer,
        router_w: cute.Pointer,
        bias: cute.Pointer,
        residual_out: cute.Pointer,
        norm_out: cute.Pointer,
        gather: cute.Pointer,
        route_ids: cute.Pointer,
        route_idw: cute.Pointer,
        x_codes: cute.Pointer,
        x_sf: cute.Pointer,
        x_ready: cute.Pointer,
        tag: Int32,
        gsf_bits: Int32,
        eps_bits: Int32,
        scale_bits: Int32,
    ):
        T = self.T
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        q = bidx // CL
        s = bidx % CL
        smem = utils.SmemAllocator()
        s_w = smem.allocate_tensor(
            element_type=Int64, layout=cute.make_layout((EPQ * STRIDE // 8,)), byte_alignment=128
        )
        s_x = smem.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((T_MAX * STRIDE // 4,)), byte_alignment=128
        )
        s_sq = smem.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((CL * T_MAX,)), byte_alignment=16
        )
        s_lg = smem.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((CL * EPO * T_MAX,)), byte_alignment=16
        )
        s_k = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((KSPLIT * EPQ * T_MAX,)),
            byte_alignment=16,
        )
        s_ws = smem.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((WARPS * 2,)), byte_alignment=16
        )
        s_bar = smem.allocate_tensor(
            element_type=Int64, layout=cute.make_layout((4,)), byte_alignment=16
        )
        s_sb = smem.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((EXPERTS,)), byte_alignment=16
        )
        s_sel = smem.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((TOPK,)), byte_alignment=16
        )
        s_val = smem.allocate_tensor(
            element_type=Float32, layout=cute.make_layout((TOPK,)), byte_alignment=16
        )
        s_gm = smem.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((16,)), byte_alignment=16
        )
        s_kh = smem.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((EXPERTS,)), byte_alignment=16
        )
        s_ck = smem.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((EXPERTS,)), byte_alignment=16
        )
        s_ce = smem.allocate_tensor(
            element_type=Int32, layout=cute.make_layout((EXPERTS,)), byte_alignment=16
        )

        bar_base = s_bar.iterator.toint()
        bar_w = bar_base
        bar_sq = bar_base + Int32(8)
        bar_lg = bar_base + Int32(16)
        w_base = s_w.iterator.toint()
        x_base = s_x.iterator.toint()
        sq_base = s_sq.iterator.toint()
        lg_base = s_lg.iterator.toint()

        if warp == WARPS - 1:
            cute.arch.griddepcontrol_launch_dependents()
        # ---- Before the dependency wait: barriers, the router slice, gamma, zero rows beyond T.
        if tidx == 0:
            px.mbar_init(bar_w, Int32(1))
            px.mbar_init(bar_sq, Int32(1))
            px.mbar_init(bar_lg, Int32(1))
            px.fence_mbar_init_cluster()
        cute.arch.sync_threads()
        if tidx == 0:
            px.mbar_expect_tx(bar_w, Int32(EPQ * ROW_BYTES))
            px.mbar_expect_tx(bar_sq, Int32(CL * T * 4))
            px.mbar_expect_tx(bar_lg, Int32(CL * EPO * T * 4))
        if tidx < EPQ:
            px.bulk_g2s(
                w_base + tidx * STRIDE,
                router_w.toint() + Int64((EPQ * q + tidx) * HID + COLS * s) * 2,
                Int32(ROW_BYTES),
                bar_w,
            )
        for i in range(tidx, (T_MAX - T) * STRIDE // 4, THREADS):
            s_x[T * STRIDE // 4 + i] = Int32(0)
        # A thread beyond the rows takes the last vector again (stores nothing, adds no square):
        # no state changes inside a branch, and no poll of words nobody stores.
        rows_ = []
        vecs_ = []
        cols_ = []
        valid_ = []
        gws = []
        for p in cutlass.range_constexpr(self.PASSES):
            item = tidx + p * THREADS
            valid_.append(item < self.ITEMS)
            item = cutlass.min(item, Int32(self.ITEMS - 1))
            rows_.append(item // VECS)
            vecs_.append(item % VECS)
            cols_.append(COLS * s + (item % VECS) * 8)
            gws.append(px.ld_vol_v4(gamma.toint() + Int64(COLS * s + (item % VECS) * 8) * 2))
        cute.arch.cluster_arrive_relaxed()

        cute.arch.griddepcontrol_wait()
        fw = px.ld_vol_v4(flags.toint())
        cur = fw[0]
        clear_bytes = fw[1]
        cur_base = ws.toint() + Int64(cur) * BUF_BYTES
        cute.arch.sync_threads()
        if tidx == 0:
            # Every thread of this CTA has read the protocol state; CTA 0 advances it once all CTAs
            # count in.
            px.red_release_add(flags.toint() + Int64(8), Int32(1))

        # ---- Transport: every rank's partial of this CTA's columns of each row; residual add.
        poll_all = px.make_poll_ranks(RANKS * self.PASSES)
        addrs = []
        for p in cutlass.range_constexpr(self.PASSES):
            for k in cutlass.range_constexpr(RANKS):
                addrs.append(cur_base + Int64((rows_[p] * RANKS + k) * HID + cols_[p]) * 2)
        w_all = poll_all(addrs)
        yw = []
        sqv = []
        for p in cutlass.range_constexpr(self.PASSES):
            row = rows_[p]
            col = cols_[p]
            w = w_all[32 * p : 32 * p + 32]
            acc = [Float32(0.0)] * 8
            for k in cutlass.range_constexpr(RANKS):
                for j in cutlass.range_constexpr(4):
                    acc[2 * j] = acc[2 * j] + px.bf16_lo(w[4 * k + j])
                    acc[2 * j + 1] = acc[2 * j + 1] + px.bf16_hi(w[4 * k + j])
            rw = px.ld_vol_v4(residual.toint() + Int64(row * HID + col) * 2)
            sq = Float32(0.0)
            yv = []
            for j in cutlass.range_constexpr(4):
                sw = px.bf16x2_bits(acc[2 * j], acc[2 * j + 1])
                lo = px.bf16_lo(sw) + px.bf16_lo(rw[j])
                hi = px.bf16_hi(sw) + px.bf16_hi(rw[j])
                yj = px.bf16x2_bits(lo, hi)
                yv.append(yj)
                ylo = px.bf16_lo(yj)
                yhi = px.bf16_hi(yj)
                p2 = px.bf16x2_bits(ylo * ylo, yhi * yhi)
                sq = px.add_rn(px.add_rn(sq, px.bf16_lo(p2)), px.bf16_hi(p2))
            yw.append(yv)
            sqv.append(Float32(cutlass.select_(valid_[p], sq, Float32(0.0))))

        if cutlass.const_expr(self.FACT):
            # Router operand: bf16(residual_out * gamma), scaled by the row's rsqrt at the owners.
            for p in cutlass.range_constexpr(self.PASSES):
                if valid_[p]:
                    for j in cutlass.range_constexpr(4):
                        s_x[(rows_[p] * STRIDE + vecs_[p] * 16) // 4 + j] = px.bf16x2_bits(
                            px.bf16_lo(yw[p][j]) * px.bf16_lo(gws[p][j]),
                            px.bf16_hi(yw[p][j]) * px.bf16_hi(gws[p][j]),
                        )
        # ---- Sums of squares: a warp covers 32 vectors of one row; the cluster's eight CTAs
        # exchange theirs through distributed shared memory.
        for p in cutlass.range_constexpr(self.PASSES):
            v = sqv[p]
            for off in cutlass.range_constexpr(5):
                v = px.add_rn(v, px.bfly_f32(v, 1 << off))
            if lane == 0:
                s_ws[p * WARPS + warp] = v
        cute.arch.sync_threads()
        cute.arch.cluster_wait()
        if tidx < T:
            p = tidx // (THREADS // VECS)
            w0 = (tidx % (THREADS // VECS)) * (VECS // 32)
            part = px.add_rn(
                px.add_rn(s_ws[p * WARPS + w0], s_ws[p * WARPS + w0 + 1]),
                s_ws[p * WARPS + w0 + 2],
            )
            for t in cutlass.range_constexpr(CL):
                px.st_async_f32(
                    px.mapa(sq_base + (s * T_MAX + tidx) * 4, Int32(t)),
                    part,
                    px.mapa(bar_sq, Int32(t)),
                )
        if cutlass.const_expr(not self.FACT):
            px.mbar_wait_cluster(bar_sq, Int32(0))

        # ---- Normalize (into the token operand unless ``fact``).
        eps = px.bits_f32(eps_bits)
        nws = []
        for p in cutlass.range_constexpr(0 if self.FACT else self.PASSES):
            row = rows_[p]
            vec = vecs_[p]
            tot = Float32(0.0)
            for t in cutlass.range_constexpr(CL):
                tot = px.add_rn(tot, s_sq[t * T_MAX + row])
            rr = px.rsqrt(px.add_rn(tot / Float32(HID), eps))
            nw = []
            for j in cutlass.range_constexpr(4):
                lo = (px.bf16_lo(yw[p][j]) * rr) * px.bf16_lo(gws[p][j])
                hi = (px.bf16_hi(yw[p][j]) * rr) * px.bf16_hi(gws[p][j])
                nw.append(px.bf16x2_bits(lo, hi))
            nws.append(nw)
            if valid_[p]:
                for j in cutlass.range_constexpr(4):
                    s_x[(row * STRIDE + vec * 16) // 4 + j] = nw[j]
        if cutlass.const_expr(not self.FACT):
            cute.arch.sync_threads()
        px.mbar_wait_cta(bar_w, Int32(0))

        # ---- Router partials of this CTA's columns: warp = (expert tile, K split), mma.sync
        # m16n8k16 in two accumulator chains.
        tile = warp % 4
        ks = warp // 4
        ca = [Float32(0.0)] * 4
        cb = [Float32(0.0)] * 4
        for kk in cutlass.range_constexpr(K_STEPS):
            k0 = (ks * K_STEPS + kk) * 16
            a = px.ldmatrix_x4(
                w_base + (tile * 16 + lane % 16) * STRIDE + (k0 + 8 * (lane // 16)) * 2
            )
            b = px.ldmatrix_x2(x_base + (lane % 8) * STRIDE + (k0 + 8 * ((lane // 8) % 2)) * 2)
            if kk % 2 == 0:
                ca = px.mma_16816(a, b, ca)
            else:
                cb = px.mma_16816(a, b, cb)
        e0 = tile * 16 + lane // 4
        t0 = 2 * (lane % 4)
        s_k[(ks * EPQ + e0) * T_MAX + t0] = ca[0] + cb[0]
        s_k[(ks * EPQ + e0) * T_MAX + t0 + 1] = ca[1] + cb[1]
        s_k[(ks * EPQ + e0 + 8) * T_MAX + t0] = ca[2] + cb[2]
        s_k[(ks * EPQ + e0 + 8) * T_MAX + t0 + 1] = ca[3] + cb[3]
        cute.arch.sync_threads()
        for i in range(tidx, EPQ * T, THREADS):
            e = i // T
            t = i % T
            v = px.add_rn(
                px.add_rn(s_k[e * T_MAX + t], s_k[(EPQ + e) * T_MAX + t]),
                s_k[(2 * EPQ + e) * T_MAX + t],
            )
            own = e // EPO
            px.st_async_f32(
                px.mapa(lg_base + ((s * EPO + e % EPO) * T_MAX + t) * 4, own),
                v,
                px.mapa(bar_lg, own),
            )

        # ---- The owner of experts 8 s .. completes their logits and stores the scores.
        if cutlass.const_expr(self.FACT):
            px.mbar_wait_cluster(bar_sq, Int32(0))
        px.mbar_wait_cluster(bar_lg, Int32(0))
        if tidx < EPO * T:
            e8 = tidx // T
            t = tidx % T
            lg = Float32(0.0)
            for src in cutlass.range_constexpr(CL):
                lg = px.add_rn(lg, s_lg[(src * EPO + e8) * T_MAX + t])
            if cutlass.const_expr(self.FACT):
                tot_t = Float32(0.0)
                for src in cutlass.range_constexpr(CL):
                    tot_t = px.add_rn(tot_t, s_sq[src * T_MAX + t])
                lg = lg * px.rsqrt(px.add_rn(tot_t / Float32(HID), eps))
            ex = EPQ * q + EPO * s + e8
            bv = px.ld_f32(bias.toint() + Int64(ex) * 4)
            sc = px.add_rn(Float32(0.5) * cute.math.tanh(Float32(0.5) * lg) + Float32(0.5), bv)
            sb = sc - bv
            word = (Int64(px.f32_bits(sb)) & Int64(0xFFFFFFFF)) | (
                Int64(px.f32_bits(sc)) << Int64(32)
            )
            px.st_u64(gather.toint() + Int64(t * EXPERTS + ex) * 8, word)

        # ---- Cluster 0: residual_out, the normed rows and their NVFP4 copy, then its x_ready word.
        if q == 0:
            gsf = px.bits_f32(gsf_bits)
            rgsf = px.rcp_approx(gsf)
            rcp6 = px.rcp_approx(Float32(6.0))
            for p in cutlass.range_constexpr(self.PASSES):
                qrow = rows_[p]
                qvec = vecs_[p]
                qcol = cols_[p]
                if cutlass.const_expr(self.FACT):
                    tot_r = Float32(0.0)
                    for t in cutlass.range_constexpr(CL):
                        tot_r = px.add_rn(tot_r, s_sq[t * T_MAX + qrow])
                    rr_r = px.rsqrt(px.add_rn(tot_r / Float32(HID), eps))
                    qnw = [
                        px.bf16x2_bits(
                            (px.bf16_lo(yw[p][j]) * rr_r) * px.bf16_lo(gws[p][j]),
                            (px.bf16_hi(yw[p][j]) * rr_r) * px.bf16_hi(gws[p][j]),
                        )
                        for j in range(4)
                    ]
                else:
                    qnw = nws[p]
                qvals = []
                for j in cutlass.range_constexpr(4):
                    qvals.append(px.bf16_lo(qnw[j]))
                    qvals.append(px.bf16_hi(qnw[j]))
                qamax = px.abs_max_f32(qvals)
                qamax = px.max_f32(qamax, px.bfly_f32(qamax, 1))
                qsf, qmult = px.nvfp4_scale(qamax, gsf, rgsf, rcp6)
                qcodes = px.e2m1x8(qvals, qmult)
                if valid_[p]:
                    px.st_u32(x_codes.toint() + Int64(qrow * (HID // 2) + qcol // 2), qcodes)
                    if qvec % 2 == 0:
                        px.st_u8(x_sf.toint() + Int64(qrow * (HID // 16) + qcol // 16), qsf)
                    px.st_v4(
                        norm_out.toint() + Int64(qrow * HID + qcol) * 2,
                        qnw[0],
                        qnw[1],
                        qnw[2],
                        qnw[3],
                    )
                    px.st_v4(
                        residual_out.toint() + Int64(qrow * HID + qcol) * 2,
                        yw[p][0],
                        yw[p][1],
                        yw[p][2],
                        yw[p][3],
                    )
            px.fence_gpu()
            cute.arch.fence_proxy("async.global")
            cute.arch.sync_threads()
            if tidx == 0:
                px.st_release_gpu_u32(x_ready.toint() + Int64(s) * 4, tag)

        # ---- Ranking: CTA t of cluster 3 takes token t. Every expert's thread polls its score;
        # warp 0 bounds the eighth best from below by the eighth best of the 16 group maxima,
        # gathers the experts at or above the bound, and ranks them (score, then smaller expert).
        if q == RANKER_Q:
            if s < T:
                if tidx < EXPERTS:
                    gw_ = px.poll_lo_u64(gather.toint() + Int64(s * EXPERTS + tidx) * 8)
                    s_sb[tidx] = px.bits_f32(_lo_word(gw_))
                    kh0 = _sortable(_hi_word(gw_))
                    s_kh[tidx] = kh0
                    rgm = kh0
                    for off in cutlass.range_constexpr(4):
                        rgm = cutlass.max(rgm, px.bfly_i32(rgm, 1 << off))
                    if tidx % 16 == 0:
                        s_gm[tidx // 16] = rgm
                cute.arch.sync_threads()
                if warp == 0:
                    rgms = [s_gm[j] for j in range(16)]
                    rg_me = s_gm[lane % 16]
                    rabove = Int32(0)
                    for j in cutlass.range_constexpr(16):
                        rabove = rabove + Int32(
                            cutlass.select_(
                                (rgms[j] > rg_me) | ((rgms[j] == rg_me) & (Int32(j) < lane)),
                                Int32(1),
                                Int32(0),
                            )
                        )
                    rbound = Int32(
                        cutlass.select_((rabove == TOPK - 1) & (lane < 16), rg_me, Int32(INT_MIN))
                    )
                    for off in cutlass.range_constexpr(5):
                        rbound = cutlass.max(rbound, px.bfly_i32(rbound, 1 << off))
                    # Lane l checks experts l + 32 i; candidate (i, l) goes to slot
                    # (hits of rounds before i) + (hits of round i in lanes below l).
                    rkh = [s_kh[lane + 32 * i] for i in range(8)]
                    rlt = (Int32(1) << lane) - Int32(1)
                    rbase = Int32(0)
                    for i in cutlass.range_constexpr(8):
                        rhit = rkh[i] >= rbound
                        rbal = cute.arch.vote_ballot_sync(rhit)
                        if rhit:
                            slot = rbase + cute.arch.popc(rbal & rlt)
                            s_ck[slot] = rkh[i]
                            s_ce[slot] = lane + 32 * i
                        rbase = rbase + cute.arch.popc(rbal)
                    rn_cand = rbase
                    if lane >= rn_cand:
                        s_ck[lane] = Int32(INT_MIN)
                        s_ce[lane] = Int32(EXPERTS)
                    px.warp_sync()
                    for c0 in range(0, rn_cand, 32):
                        if c0 + lane < rn_cand:
                            h_me = s_ck[c0 + lane]
                            e_me = s_ce[c0 + lane]
                            rrank = Int32(0)
                            for j in cutlass.range_constexpr(32):
                                hj = s_ck[j]
                                rrank = rrank + Int32(
                                    cutlass.select_(
                                        (hj > h_me) | ((hj == h_me) & (s_ce[j] < e_me)),
                                        Int32(1),
                                        Int32(0),
                                    )
                                )
                            for j in range(32, rn_cand):
                                hj = s_ck[j]
                                rrank = rrank + Int32(
                                    cutlass.select_(
                                        (hj > h_me) | ((hj == h_me) & (s_ce[j] < e_me)),
                                        Int32(1),
                                        Int32(0),
                                    )
                                )
                            if rrank < TOPK:
                                s_sel[rrank] = e_me
                                s_val[rrank] = s_sb[e_me]
                    px.warp_sync()
                    if lane < TOPK:
                        rsv = [s_val[k] for k in range(TOPK)]
                        wtot = px.add_rn(
                            px.add_rn(px.add_rn(rsv[0], rsv[4]), px.add_rn(rsv[2], rsv[6])),
                            px.add_rn(px.add_rn(rsv[1], rsv[5]), px.add_rn(rsv[3], rsv[7])),
                        )
                        rex = s_sel[lane]
                        rwb = px.weight_bits_f32(s_val[lane], wtot, px.bits_f32(scale_bits))
                        px.st_relaxed_gpu_u32(
                            route_idw.toint() + Int64(s * TOPK + lane) * 4,
                            rex | (rwb << 10) | (tag << 26),
                        )
                        px.st_relaxed_gpu_u32(
                            route_ids.toint() + Int64(s * TOPK + lane) * 4,
                            rex | (tag << 26),
                        )
                cute.arch.sync_threads()
                if tidx < EXPERTS:
                    px.st_u64(gather.toint() + Int64(s * EXPERTS + tidx) * 8, Int64(EMPTY64))

        # ---- Clear the previous call's buffer back to the sentinel, off the critical path.
        dirty = ws.toint() + Int64((cur + 2) % N_BUF) * BUF_BYTES
        for i in range(bidx * THREADS + tidx, clear_bytes // 16, GRID * THREADS):
            px.st_v4(dirty + Int64(i) * 16, Int32(SENT), Int32(SENT), Int32(SENT), Int32(SENT))

        # ---- CTA 0 advances the protocol state once every CTA has read it.
        if bidx == 0:
            if tidx == 0:
                px.wait_acquire_ge(flags.toint() + Int64(8), Int32(GRID))
                px.st_relaxed_v4(
                    flags.toint(),
                    (cur + 1) % N_BUF,
                    Int32(T * RANKS * HID * 2),
                    Int32(0),
                    Int32(0),
                )


GlmMoeHopRoute.kernel.set_name_prefix(
    GlmMoeHopRoute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ------------------------------------------------------------------------------------------------- op & buffers
_kernels = {}
_lock = threading.Lock()
_gather = {}


def _ptr(t: torch.Tensor):
    return make_ptr(cutlass.Int32, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def _f32_bits(v: float) -> int:
    return int(torch.tensor([float(v)], dtype=torch.float32).view(torch.int32).item())


def make_handover(device, max_rows: int = T_MAX) -> dict:
    """Allocate the head -> routed hand-over buffers on ``device`` (reused across layers)."""
    return dict(
        route_ids=torch.zeros(max_rows * TOPK, dtype=torch.int32, device=device),
        route_idw=torch.zeros(max_rows * TOPK, dtype=torch.int32, device=device),
        x_codes=torch.empty((max_rows, HID // 2), dtype=torch.uint8, device=device),
        x_sf=torch.empty((max_rows, HID // 16), dtype=torch.uint8, device=device),
        x_ready=torch.zeros(CL, dtype=torch.int32, device=device),
    )


def gather_buffer(device) -> torch.Tensor:
    """Inter-CTA score buffer (one per device; calls must not overlap)."""
    key = torch.device(device).index
    g = _gather.get(key)
    if g is None:
        g = torch.full((T_MAX, EXPERTS), EMPTY64, dtype=torch.int64, device=device)
        _gather[key] = g
    return g


def hop_route(
    transport: torch.Tensor,
    flags: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    router_weight: torch.Tensor,
    bias: torch.Tensor,
    residual_out: torch.Tensor,
    norm_out: torch.Tensor,
    route_ids: torch.Tensor,
    route_idw: torch.Tensor,
    x_codes: torch.Tensor,
    x_sf: torch.Tensor,
    x_ready: torch.Tensor,
    *,
    tag: int,
    global_scale: float,
    routed_scaling_factor: float = 2.5,
    pdl: bool = True,
    fact: bool = True,
) -> None:
    """Run one hop-routing head call for ``T = residual.shape[0]`` rows."""
    tokens = residual.shape[0]
    device = residual.device
    assert router_weight.dtype == torch.bfloat16 and bias.dtype == torch.float32
    args = (
        _ptr(transport),
        _ptr(flags),
        _ptr(residual),
        _ptr(gamma),
        _ptr(router_weight),
        _ptr(bias),
        _ptr(residual_out),
        _ptr(norm_out),
        _ptr(gather_buffer(device)),
        _ptr(route_ids),
        _ptr(route_idw),
        _ptr(x_codes),
        _ptr(x_sf),
        _ptr(x_ready),
        Int32(int(tag)),
        Int32(_f32_bits(global_scale)),
        Int32(_f32_bits(eps)),
        Int32(_f32_bits(routed_scaling_factor)),
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
    key = (device.index, tokens, bool(pdl), bool(fact))
    kern = _kernels.get(key)
    if kern is None:
        with _lock:
            kern = _kernels.get(key)
            if kern is None:
                k = GlmMoeHopRoute(tokens, pdl=pdl, fact=fact)
                kern = _kernels[key] = cute.compile(k, *args)
    kern(*args)


def hop_route_writers(tokens: int) -> int:
    """Number of ``x_ready`` words stored by a call (one per CTA of cluster 0)."""
    del tokens
    return CL
