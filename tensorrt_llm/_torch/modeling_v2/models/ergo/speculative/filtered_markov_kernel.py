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
"""Cluster sampling for eight conditional draws from a replicated Markov head.

One cluster holds a complete vocabulary row. A radix search selects the cutoff from
integer histogram masses. The FP32 scan follows the native scalar-split or float4 order.
The persistent version adds three projection clusters per rank. Each rank pushes
its BF16 bias shard to every peer before those peers draw the next token.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.utils import SmemAllocator

from . import filtered_markov_ptx as P

VOCAB = 262144
WIDTH = 256
DEPTH = 8
RANKS = 16
NBINS = 2048
CPP_THREADS = 1024
# Each bin stores a count and two sums of 12-bit mantissa halves. Both sums fit
# signed 32 bits across the full vocabulary, so shared reductions need no CAS.
HW = 4 * NBINS
BIG = 0x7FFFFFFF


class FilteredMarkovKernel:
    """Sample DSpark rows locally, or shard one request's bias projection over TP16."""

    def __init__(
        self, distributed: bool, pdl: bool, greedy_threshold: float, *, split_neutral: bool = False
    ) -> None:
        self.distributed = distributed
        self.split_neutral = split_neutral
        self.pdl = pdl
        self.greedy_threshold = greedy_threshold
        self.ctas = 16
        self.threads = 512
        self.per_cta = VOCAB // self.ctas
        self.vpt = self.per_cta // (self.threads * 4)
        # Histogram copies rotate. The next slot is cleared while the current round runs.
        self.o_sw = 0
        self.o_lh = 4 * self.per_cta
        self.o_ch = self.o_lh + 3 * HW
        self.o_tp = self.o_ch + 3 * 3 * HW
        self.o_xs = self.o_tp + 4 * CPP_THREADS
        self.o_rw = self.o_xs + 64
        self.o_sa = self.o_rw + 32 * 16
        self.o_sb = self.o_sa + 8 * self.threads
        self.o_dc = self.o_sb + 8 * self.threads
        self.smem_bytes = self.o_dc + 8 * 64 + 128
        self.groups = 3 if distributed else 0
        if distributed:
            # Each projection CTA owns whole vectors of eight rows of the local W2 shard.
            self.local_vocab = VOCAB // RANKS
            n = self.groups * self.ctas
            self.rpc = ((self.local_vocab + n - 1) // n + 7) // 8 * 8
            self.passes = (self.rpc + 63) // 64
            self.push_iters = (RANKS * (self.rpc // 8) + self.threads - 1) // self.threads
            self.g_st = self.rpc * 2 * WIDTH
            self.g_pe = self.g_st + 2 * self.rpc * 2
            self.g_tk = self.g_pe + 8 * RANKS
            self.g_mb = self.g_tk + 8
            self.smem_bytes = max(self.smem_bytes, self.g_mb + 8 + 128)

    @cute.jit
    def __call__(
        self,
        logits: Int64,
        projection: Int64,
        anchor: Int64,
        w1: Int64,
        peers: Int64,
        rx: Int64,
        ctl: Int64,
        flags: Int64,
        temps: Int64,
        topks: Int64,
        topps: Int64,
        minps: Int64,
        seeds: Int64,
        offs: Int64,
        slots: Int64,
        probs: Int64,
        toks: Int64,
        timeout_ns: Int64,
        rank_off: Int32,
        step: Int32,
        capacity: Int32,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            logits,
            projection,
            anchor,
            w1,
            peers,
            rx,
            ctl,
            flags,
            temps,
            topks,
            topps,
            minps,
            seeds,
            offs,
            slots,
            probs,
            toks,
            timeout_ns,
            rank_off,
            step,
            capacity,
        ).launch(
            grid=[self.ctas * (self.groups + 1) * rows, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[self.ctas, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            # The sampling cluster and three projection clusters wait for one another.
            cooperative=self.distributed,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        logits: Int64,
        projection: Int64,
        anchor: Int64,
        w1: Int64,
        peers: Int64,
        rx: Int64,
        ctl: Int64,
        flags: Int64,
        temps: Int64,
        topks: Int64,
        topps: Int64,
        minps: Int64,
        seeds: Int64,
        offs: Int64,
        slots: Int64,
        probs: Int64,
        toks: Int64,
        timeout_ns: Int64,
        rank_off: Int32,
        step: Int32,
        capacity: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        tid = Int32(tid)
        crank = P.cluster_ctarank()
        smem = SmemAllocator()
        base = Int32(smem.allocate(self.smem_bytes - 128, 128).toint())
        if const_expr(self.distributed):
            cid = P.cluster_id_x()
            if cid == 0:
                self._sample(
                    base,
                    tid,
                    crank,
                    logits,
                    rx,
                    anchor,
                    w1,
                    ctl,
                    flags,
                    temps,
                    topks,
                    topps,
                    minps,
                    seeds,
                    offs,
                    slots,
                    probs,
                    toks,
                    timeout_ns,
                    step,
                    Int32(DEPTH),
                    capacity,
                )
            else:
                self._project(
                    base,
                    tid,
                    (cid - 1) * self.ctas + crank,
                    projection,
                    anchor,
                    w1,
                    peers,
                    ctl,
                    flags,
                    timeout_ns,
                    rank_off,
                )
            # Advance the slot epoch only after every CTA consumed its current inputs.
            P.cta_sync()
            if tid == 0:
                old = P.atom_add_acq_rel(ctl + 4, Int32(1))
                if old == (self.groups + 1) * self.ctas - 1:
                    P.st_relaxed_s32(ctl + 4, Int32(0))
                    P.st_relaxed_s32(ctl, P.ld_relaxed_s32(ctl) + 1)
        else:
            # One independent cluster reads one BF16 bias row, samples it and writes the next embedding.
            row = Int64(P.cluster_id_x())
            self._sample(
                base,
                tid,
                crank,
                logits + row * (4 * DEPTH * VOCAB),
                projection + row * (2 * VOCAB),
                anchor + row * (2 * WIDTH),
                w1,
                ctl,
                flags,
                temps + row * 4,
                topks + row * 4,
                topps + row * 4,
                minps + row * 4,
                seeds + row * 8,
                offs + row * (8 * DEPTH),
                slots + row * 8,
                probs,
                toks + row * (4 * DEPTH),
                timeout_ns,
                step,
                Int32(1),
                capacity,
            )

    @cute.jit
    def _project(
        self,
        base: Int32,
        tid: Int32,
        gi: Int32,
        w2s: Int64,
        anchor: Int64,
        w1: Int64,
        peers: Int64,
        ctl: Int64,
        flags: Int64,
        timeout_ns: Int64,
        rank_off: Int32,
    ) -> None:
        """Keep the local bias shard in shared memory across all eight positions."""
        R: cutlass.Constexpr = WIDTH
        RPC: cutlass.Constexpr = self.rpc
        LV: cutlass.Constexpr = self.local_vocab
        V: cutlass.Constexpr = VOCAB
        NT: cutlass.Constexpr = self.threads
        TP: cutlass.Constexpr = RANKS
        row0 = gi * RPC
        nrows = LV - row0
        if nrows > RPC:
            nrows = Int32(RPC)
        if nrows < 0:
            nrows = Int32(0)
        mb = base + self.g_mb
        # pre-wait prologue: this CTA's W2 rows -> shared memory (weights), the peer table
        if tid == 0:
            P.mbar_init(mb, Int32(1))
            P.mbar_init_fence()
        P.cta_sync()
        if (tid == 0) & (nrows > 0):
            P.bulk_load(base, w2s + Int64(row0) * (2 * R), nrows * (2 * R), mb)
        if tid < TP:
            P.st_s_u64(base + self.g_pe + 8 * tid, P.ld_g_s64(peers + 8 * Int64(tid)))
        if const_expr(self.pdl):
            P.griddep_wait()
        epoch = P.ld_relaxed_s32(ctl)
        h = epoch & 1
        g = tid // 8
        q = tid % 8
        if nrows > 0:
            P.mbar_wait(mb, Int32(0))
        P.cta_sync()
        for k in range(DEPTH):
            if k > 0:
                if tid == 0:
                    token, ok = P.poll_flag(flags, epoch * 16 + k - 1, timeout_ns)
                    if ok == 0:
                        P.trap()
                    P.st_s_s32(base + self.g_tk, token)
            P.cta_sync()
            src = anchor
            if k > 0:
                src = w1 + Int64(2 * R) * Int64(P.ld_s_s32(base + self.g_tk))
            xs = []
            for i in cutlass.range_constexpr(4):
                xs.append(P.ld_nc_v4b32(src + 16 * Int64(q + 8 * i)))
            # Eight lanes reduce a 256-term dot. Round once to BF16 after the butterfly.
            sto = base + self.g_st + 2 * RPC * (k % 2)
            for p in cutlass.range_constexpr(self.passes):
                rr = Int32(p * (NT // 8)) + g
                if rr < nrows:
                    ws = []
                    for i in cutlass.range_constexpr(4):
                        ws.append(P.ld_s_v4b32(base + rr * (2 * R) + 16 * (q + 8 * i)))
                    acc = Float32(0.0)
                    for i in cutlass.range_constexpr(4):
                        for c in cutlass.range_constexpr(4):
                            wv = ws[i][c]
                            xv = xs[i][c]
                            acc = P.add_rn(
                                acc, P.mul_rn(P.bits_f32(wv << 16), P.bits_f32(xv << 16))
                            )
                            acc = P.add_rn(
                                acc,
                                P.mul_rn(
                                    P.bits_f32(wv & Int32(-65536)), P.bits_f32(xv & Int32(-65536))
                                ),
                            )
                    for d in cutlass.range_constexpr(3):
                        acc = P.add_rn(
                            acc, P.bits_f32(P.shfl_xor_b32(P.f32_bits(acc), Int32(4 >> d)))
                        )
                    if q == 0:
                        P.st_s_bf16_rn(sto + 2 * rr, acc)
            P.cta_sync()
            # A receiver consumes and clears each bias word before its slot is reused.
            vectors = nrows // 8
            for it in cutlass.range_constexpr(self.push_iters):
                idx = tid + Int32(NT * it)
                if idx < TP * vectors:
                    peer = idx // vectors
                    j = idx - peer * vectors
                    v = P.ld_s_v4b32(sto + 16 * j)
                    dst = P.ld_s_u64(base + self.g_pe + 8 * peer) + 2 * (
                        Int64(h * DEPTH + k) * Int64(V) + Int64(rank_off + row0 + 8 * j)
                    )
                    P.st_vol_v4b32(dst, v[0], v[1], v[2], v[3])
        if const_expr(self.pdl):
            P.griddep_launch()

    @cute.jit
    def _warp_sum_f32(self, v: Float32) -> Float32:
        for d in cutlass.range_constexpr(5):
            o = P.bits_f32(P.shfl_xor_b32(P.f32_bits(v), Int32(16 >> d)))
            v = P.add_rn(v, o)
        return v

    @cute.jit
    def _warp_sum_s32(self, v: Int32) -> Int32:
        for d in cutlass.range_constexpr(5):
            v = v + P.shfl_xor_b32(v, Int32(16 >> d))
        return v

    @cute.jit
    def _warp_scan_f32(self, v: Float32, lane: Int32) -> Float32:
        for d in cutlass.range_constexpr(5):
            up = P.bits_f32(P.shfl_up_b32(P.f32_bits(v), Int32(1 << d)))
            if lane >= Int32(1 << d):
                v = P.add_rn(up, v)
        return v

    @cute.jit
    def _block_incl_scan_f32(self, v: Float32, tid: Int32, sbase: Int32) -> Float32:
        """All threads participate in the inclusive FP32 scan."""
        lane = tid % 32
        warp = tid // 32
        NW: cutlass.Constexpr = self.threads // 32
        v = self._warp_scan_f32(v, lane)
        if lane == 31:
            P.st_s_f32(sbase + 4 * warp, v)
        P.cta_sync()
        if warp == 0:
            t = Float32(0.0)
            if lane < NW:
                t = P.ld_s_f32(sbase + 4 * lane)
            for d in cutlass.range_constexpr(5):
                if const_expr((1 << d) < NW):
                    up = P.bits_f32(P.shfl_up_b32(P.f32_bits(t), Int32(1 << d)))
                    if lane >= Int32(1 << d):
                        t = P.add_rn(up, t)
            if lane < NW:
                P.st_s_f32(sbase + 4 * (32 + lane), t)
        P.cta_sync()
        if warp > 0:
            v = P.add_rn(P.ld_s_f32(sbase + 4 * (32 + warp - 1)), v)
        P.cta_sync()
        return v

    @cute.jit
    def _cta_sum_f32(self, v: Float32, tid: Int32, rw: Int32) -> Float32:
        """Warp xor butterfly, then the warp sums sequentially (thread 0); returns the CTA sum in every thread."""
        lane = tid % 32
        warp = tid // 32
        NW: cutlass.Constexpr = self.threads // 32
        v = self._warp_sum_f32(v)
        if lane == 0:
            P.st_s_f32(rw + 16 * warp, v)
        P.cta_sync()
        acc = Float32(0.0)
        for w in cutlass.range_constexpr(NW):
            acc = P.add_rn(acc, P.ld_s_f32(rw + 16 * w))
        P.cta_sync()
        return acc

    @cute.jit
    def _cta_sum_s32(self, v: Int32, tid: Int32, rw: Int32) -> Int32:
        lane = tid % 32
        warp = tid // 32
        NW: cutlass.Constexpr = self.threads // 32
        v = self._warp_sum_s32(v)
        if lane == 0:
            P.st_s_s32(rw + 16 * warp + 4, v)
        P.cta_sync()
        acc = Int32(0)
        for w in cutlass.range_constexpr(NW):
            acc = acc + P.ld_s_s32(rw + 16 * w + 4)
        P.cta_sync()
        return acc

    @cute.jit
    def _cluster_seq_f32(self, addr: Int32, tid: Int32, dcw: Int32) -> Float32:
        """Sum of the f32 at ``addr`` of CTAs 0..CL-1 in CTA order (lane 0 of warp 0), broadcast through ``dcw``."""
        CL: cutlass.Constexpr = self.ctas
        if tid < 32:
            # lanes 0..CL-1 load their CTA's value at once; lane 0 then adds them in CTA order (same sums)
            v = Float32(0.0)
            if tid < CL:
                v = P.ld_c_f32(P.mapa(addr, tid))
            acc = Float32(0.0)
            for c in cutlass.range_constexpr(CL):
                acc = P.add_rn(acc, P.bits_f32(P.shfl_idx_b32(P.f32_bits(v), Int32(c))))
            if tid == 0:
                P.st_s_f32(dcw, acc)
        P.cta_sync()
        r = P.ld_s_f32(dcw)
        P.cta_sync()
        return r

    @cute.jit
    def _cluster_sum_s32(self, addr: Int32, tid: Int32, dcw: Int32) -> Int32:
        CL: cutlass.Constexpr = self.ctas
        if tid < 32:
            v = Int32(0)
            if tid < CL:
                v = P.ld_c_s32(P.mapa(addr, tid))
            acc = self._warp_sum_s32(v)
            if tid == 0:
                P.st_s_s32(dcw, acc)
        P.cta_sync()
        r = P.ld_s_s32(dcw)
        P.cta_sync()
        return r

    @cute.jit
    def _round(
        self,
        base: Int32,
        tid: Int32,
        crank: Int32,
        r: Int32,
        lo: Int32,
        shift: Int32,
        nbins: Int32,
        floor_key: Int32,
        phi: Float32,
        by_count: Int32,
        base_v: Int64,
        tgt_v: Int64,
    ):
        """Accumulate counts or masses in units of 2^-45.
        Returns ``(f, base_next, kept)``; f = -1 when no bin fires. Every thread of every CTA of the cluster calls
        it."""
        NT: cutlass.Constexpr = self.threads
        VPT: cutlass.Constexpr = self.vpt
        lh = base + self.o_lh
        ch = base + self.o_ch + 3 * HW * (r % 3)
        ch_next = base + self.o_ch + 3 * HW * ((r + 1) % 3)
        dc = base + self.o_dc
        sa = base + self.o_sa
        # 1. clear the local histogram (and, CTA 0, the slot of round r + 1 once the initial three are used)
        z0 = Int32(0)
        for pl in cutlass.range_constexpr(3):
            P.st_s_v4b32(lh + HW * pl + 16 * tid, z0, z0, z0, z0)
            if crank == 0:
                if r >= 2:
                    P.st_s_v4b32(ch_next + HW * pl + 16 * tid, z0, z0, z0, z0)
        if tid == 0:
            P.st_s_s32(
                dc + 8 * 8, Int32(-1)
            )  # the chosen bin (written by its owner thread on CTA 0)
        P.cta_sync()
        # 2. members -> local histogram, run-length aggregated in the thread's element order. Branch-free per element
        # (selects; one predicated flush), and a vector a warp skips when none of its lanes holds a member.
        hi_key = lo + (nbins << shift)
        cur = Int32(-1)
        an = Int32(0)
        ah = Int32(0)
        al = Int32(0)
        for m in cutlass.range_constexpr(VPT):
            w4 = P.ld_s_v4f32(base + self.o_sw + 16 * (tid + NT * m))
            mems = []
            keys = []
            for element in cutlass.range_constexpr(4):
                key = P.f32_bits(w4[element])
                mm = Int32(0)
                if (w4[element] >= phi) & (key >= floor_key) & (key >= lo) & (key < hi_key):
                    mm = Int32(1)
                mems.append(mm)
                keys.append(key)
            anym = P.vote_any(mems[0] | mems[1] | mems[2] | mems[3])
            if anym != 0:
                for element in cutlass.range_constexpr(4):
                    key = keys[element]
                    mm = mems[element]
                    b = (key - lo) >> shift
                    mant = P.sel_s32(
                        key >> 23, (key & Int32(0x7FFFFF)) | Int32(0x800000), key & Int32(0x7FFFFF)
                    )
                    same = mm & P.sel_s32(b == cur, Int32(1), Int32(0))
                    newrun = mm & (Int32(1) - same)
                    flush = newrun & P.sel_s32(cur >= 0, Int32(1), Int32(0))
                    if flush != 0:
                        P.atom_s_add_u32(lh + 4 * cur, an)
                        P.atom_s_add_u32(lh + HW + 4 * cur, ah)
                        P.atom_s_add_u32(lh + 2 * HW + 4 * cur, al)
                    mh = mant >> 12
                    ml = mant & Int32(0xFFF)
                    an = P.sel_s32(same, an + 1, P.sel_s32(newrun, Int32(1), an))
                    ah = P.sel_s32(same, ah + mh, P.sel_s32(newrun, mh, ah))
                    al = P.sel_s32(same, al + ml, P.sel_s32(newrun, ml, al))
                    cur = P.sel_s32(newrun, b, cur)
        if cur >= 0:
            P.atom_s_add_u32(lh + 4 * cur, an)
            P.atom_s_add_u32(lh + HW + 4 * cur, ah)
            P.atom_s_add_u32(lh + 2 * HW + 4 * cur, al)
        P.cta_sync()
        # 3. push the non-empty bins into CTA 0's slot
        for i in cutlass.range_constexpr(NBINS // NT):
            bi = tid + NT * i
            n = P.ld_s_s32(lh + 4 * bi)
            if n != 0:
                P.red_c_add_u32(P.mapa(ch + 4 * bi, Int32(0)), n)
                P.red_c_add_u32(P.mapa(ch + HW + 4 * bi, Int32(0)), P.ld_s_s32(lh + HW + 4 * bi))
                P.red_c_add_u32(
                    P.mapa(ch + 2 * HW + 4 * bi, Int32(0)), P.ld_s_s32(lh + 2 * HW + 4 * bi)
                )
        P.cluster_sync()
        # 4. CTA 0 decides from its own slot (the other CTAs wait at the broadcast barrier): thread th owns bins
        # 4th .. 4th + 3. Exact integers, so the suffix sums may associate freely: a warp shuffle suffix scan plus
        # the warp totals. Exactly one thread holds the chosen bin (its suffix fires, the one above it does not):
        # it writes (f, base_next, kept) straight into every CTA's decision words (pre-set to f = -1 in step 1).
        if crank == 0:
            nthr = (nbins + 3) // 4
            tc = tid
            if tc >= nthr:
                tc = nthr - 1
            vn = P.ld_s_v4b32(ch + 16 * tc)
            vh = P.ld_s_v4b32(ch + HW + 16 * tc)
            vl = P.ld_s_v4b32(ch + 2 * HW + 16 * tc)
            vs = []
            for j in cutlass.range_constexpr(4):
                bj = 4 * tid + j
                vj = Int64(vn[j])
                if by_count == 0:
                    fj = (Int64(vh[j]) << 12) + Int64(vl[j])
                    vj = P.fixed_of(fj, (lo + (bj << shift)) >> 23)
                if (bj >= nbins) | (tid >= nthr):
                    vj = Int64(0)
                vs.append(vj)
            tot = (vs[0] + vs[1]) + (vs[2] + vs[3])
            lane = tid % 32
            warp = tid // 32
            sfx = tot
            for d in cutlass.range_constexpr(5):
                up = P.shfl_down_b64(sfx, Int32(1 << d))
                if lane + Int32(1 << d) < 32:
                    sfx = sfx + up
            if lane == 0:
                P.st_s_u64(sa + 8 * warp, sfx)
            P.cta_sync()
            for wv in cutlass.range_constexpr(NT // 32):
                if Int32(wv) > warp:
                    sfx = sfx + P.ld_s_u64(sa + 8 * wv)
            excl = sfx - tot
            if (base_v + sfx > tgt_v) & (base_v + excl <= tgt_v):
                f_here = Int32(-1)
                b_next = Int64(0)
                k_here = Int64(0)
                run = base_v + excl
                for jj in cutlass.range_constexpr(4):
                    j = 3 - jj
                    above = run
                    run = run + vs[j]
                    if run > tgt_v:
                        if f_here < 0:
                            f_here = 4 * tid + j
                            b_next = above
                            k_here = run
                for c in cutlass.range_constexpr(self.ctas):
                    P.st_c_u64(P.mapa(dc + 8 * 9, Int32(c)), b_next)
                    P.st_c_u64(P.mapa(dc + 8 * 10, Int32(c)), k_here)
                    P.st_c_s32(P.mapa(dc + 8 * 8, Int32(c)), f_here)
        P.cluster_sync()
        fstar = P.ld_s_s32(dc + 8 * 8)
        bn = Int64(0)
        kp = Int64(0)
        if fstar >= 0:
            bn = P.ld_s_u64(dc + 8 * 9)
            kp = P.ld_s_u64(dc + 8 * 10)
        P.cta_sync()
        return fstar, bn, kp

    @cute.jit
    def _select(
        self,
        base: Int32,
        tid: Int32,
        crank: Int32,
        r: Int32,
        lo0: Int32,
        shift0: Int32,
        floor_key: Int32,
        phi: Float32,
        by_count: Int32,
        tgt_v: Int64,
    ):
        """Resolve the cutoff key in at most three radix rounds."""
        f1, b1, k1 = self._round(
            base,
            tid,
            crank,
            r,
            lo0,
            shift0,
            Int32(NBINS),
            floor_key,
            phi,
            by_count,
            Int64(0),
            tgt_v,
        )
        r = r + 1
        theta = Int32(0)
        kept = Int64(0)
        found = Int32(0)
        f2 = Int32(-1)
        f3 = Int32(-1)
        if f1 >= 0:
            found = Int32(1)
            lo2 = lo0 + (f1 << shift0)
            sh2 = shift0 - 11
            f2, b2, k2 = self._round(
                base, tid, crank, r, lo2, sh2, Int32(NBINS), floor_key, phi, by_count, b1, tgt_v
            )
            r = r + 1
            if f2 < 0:
                theta = lo2
                kept = k1
            else:
                lo3 = lo2 + (f2 << sh2)
                f3, b3, k3 = self._round(
                    base,
                    tid,
                    crank,
                    r,
                    lo3,
                    Int32(0),
                    Int32(1) << sh2,
                    floor_key,
                    phi,
                    by_count,
                    b2,
                    tgt_v,
                )
                r = r + 1
                if f3 < 0:
                    theta = lo3
                    kept = k2
                else:
                    theta = lo3 + f3
                    kept = k3
        return theta, kept, found, r

    @cute.jit
    def _neutral_draw(
        self,
        sw: Int32,
        tid: Int32,
        xs: Int32,
        dc: Int32,
        scan: Int32,
        rw: Int32,
        target: Float32,
        uniform: Float32,
        argmax: Int32,
    ) -> Int32:
        """Traverse the eight native splits in order, with 1024 scalar columns per split."""
        # Each adjacent CTA pair owns 32768 entries. All masses use the same softmax scale.
        if tid == 0:
            before = Float32(0.0)
            chosen = Int32(0)
            remaining = target
            for i in cutlass.range_constexpr(8):
                a = P.ld_c_f32(P.mapa(xs + 24, Int32(2 * i)))
                b = P.ld_c_f32(P.mapa(xs + 24, Int32(2 * i + 1)))
                mass = P.add_rn(a, b)
                if (mass > Float32(0.0)) & (target >= before):
                    chosen = Int32(2 * i)
                    remaining = P.sub_rn(target, before)
                before = P.add_rn(before, mass)
            # At u == 1 the native scan exhausts all eight splits and starts at
            # zero in the final split. An empty split leaves the argmax intact.
            if uniform == Float32(1.0):
                chosen = Int32(14)
                remaining = Float32(0.0)
            P.st_s_s32(dc + 48, chosen)
            P.st_s_f32(dc + 52, remaining)
            P.st_s_s32(dc + 56, Int32(BIG))
            P.st_s_s32(dc + 60, Int32(-1))
            P.st_s_s32(dc + 64, argmax)
        P.cta_sync()
        first = P.ld_s_s32(dc + 48)
        # One thread owns two adjacent scalar columns across both CTAs.
        a0 = Float32(0.0)
        a1 = Float32(0.0)
        for j in cutlass.range_constexpr(32):
            addr = P.mapa(sw + 8 * tid + 4096 * (j % 16), first + (j // 16))
            pair = P.ld_c_v2f32(addr)
            a0 = P.add_rn(a0, pair[0])
            a1 = P.add_rn(a1, pair[1])
        incl = self._block_incl_scan_f32(P.add_rn(a0, a1), tid, rw)
        P.st_s_f32(scan + 4 * tid, incl)
        threshold = P.ld_s_f32(dc + 52)
        if (a0 > 0.0) | (a1 > 0.0):
            if threshold < incl:
                P.atom_s_min_s32(dc + 56, tid)
            else:
                P.atom_s_max_s32(dc + 60, tid)
        P.cta_sync()
        winner = P.ld_s_s32(dc + 56)
        if winner == BIG:
            winner = P.ld_s_s32(dc + 60)
        if tid == winner:
            base = Float32(0.0)
            if tid > 0:
                base = P.ld_s_f32(scan + 4 * (tid - 1))
            mid = P.add_rn(base, a0)
            column = 2 * tid
            if (a0 == 0.0) | ((a1 > 0.0) & (threshold >= mid)):
                base = mid
                column = column + 1
            # The lane scan and the scalar walk round at different points. Cover the
            # final rounding gap with the last positive element of this column.
            hit = Int32(-1)
            last = Int32(-1)
            for j in cutlass.range_constexpr(32):
                addr = P.mapa(sw + 4 * column + 4096 * (j % 16), first + (j // 16))
                w = P.ld_c_f32(addr)
                base = P.add_rn(base, w)
                if w > Float32(0.0):
                    last = first * self.per_cta + column + 1024 * j
                    if (hit < 0) & (base > threshold):
                        hit = last
            if hit < 0:
                hit = last
            P.st_s_s32(dc + 64, hit)
        P.cta_sync()
        return P.ld_s_s32(dc + 64)

    @cute.jit
    def _sample(
        self,
        base: Int32,
        tid: Int32,
        crank: Int32,
        logits: Int64,
        projection: Int64,
        embedding: Int64,
        w1: Int64,
        ctl: Int64,
        flags: Int64,
        temps: Int64,
        topks: Int64,
        topps: Int64,
        minps: Int64,
        seeds: Int64,
        offs: Int64,
        slots: Int64,
        probs: Int64,
        toks: Int64,
        timeout_ns: Int64,
        first_step: Int32,
        steps: Int32,
        capacity: Int32,
    ) -> None:
        """Filter each biased row, write its proposal and sample along the same prefix."""
        NT: cutlass.Constexpr = self.threads
        VPT: cutlass.Constexpr = self.vpt
        CL: cutlass.Constexpr = self.ctas
        V: cutlass.Constexpr = VOCAB
        PCV: cutlass.Constexpr = self.per_cta // 4
        sw = base + self.o_sw
        tp = base + self.o_tp
        xs = base + self.o_xs
        rw = base + self.o_rw
        dc = base + self.o_dc
        if const_expr(self.pdl):
            P.griddep_wait()
        epoch = Int32(0)
        if const_expr(self.distributed):
            epoch = P.ld_relaxed_s32(ctl)
        temp = P.ld_g_f32(temps)
        top_k = P.ld_g_s32(topks)
        top_p = P.ld_g_f32(topps)
        min_p = P.ld_g_f32(minps)
        t_inv = Float32(1.0)
        if temp > Float32(self.greedy_threshold):
            t_inv = P.div_rn(Float32(1.0), temp)
        phi = Float32(0.0)
        if min_p > Float32(0.0):
            phi = min_p
            if phi > Float32(1.0):
                phi = Float32(1.0)
        slot = P.ld_g_s64(slots)
        valid_slot = (slot >= Int64(0)) & (slot < Int64(capacity))
        if (slot < Int64(0)) | (slot >= Int64(capacity)):
            slot = Int64(0)
        for step_index in range(steps):
            k = first_step + step_index
            k64 = Int64(k)
            # The prior step finished reading the cluster histograms before this clear.
            if crank == 0:
                zz = Int32(0)
                for i in cutlass.range_constexpr(9 * NBINS // (4 * NT)):
                    P.st_s_v4b32(base + self.o_ch + 16 * (tid + NT * i), zz, zz, zz, zz)
            g_row = logits + 4 * k64 * Int64(V)
            if const_expr(self.distributed):
                entry = (
                    projection
                    + 2 * Int64((epoch & 1) * DEPTH + k) * Int64(V)
                    + 8 * (Int64(PCV) * Int64(crank) + Int64(tid))
                )
                bw = P.poll_bias(entry, timeout_ns, VPT, 8 * NT)
                if bw[2 * VPT] == 0:
                    P.trap()
                P.reset_bias(entry, VPT, 8 * NT)
            else:
                bw = ()
            best = Float32(float("-inf"))
            best_i = Int32(BIG)
            for m in cutlass.range_constexpr(VPT):
                j = tid + NT * m
                gv = Int64(PCV) * Int64(crank) + Int64(j)
                g4 = P.ld_g_v4f32(g_row + 16 * gv)
                if const_expr(self.distributed):
                    w0 = bw[2 * m]
                    w1_ = bw[2 * m + 1]
                else:
                    bias = P.ld_g_v2b32(projection + 8 * gv)
                    w0 = bias[0]
                    w1_ = bias[1]
                bf = (
                    P.bits_f32(w0 << 16),
                    P.bits_f32(w0 & Int32(-65536)),
                    P.bits_f32(w1_ << 16),
                    P.bits_f32(w1_ & Int32(-65536)),
                )
                sv = []
                for element in cutlass.range_constexpr(4):
                    s = P.mul_rn(P.add_rn(g4[element], bf[element]), t_inv)
                    sv.append(s)
                    if s > best:
                        best = s
                        best_i = Int32(gv) * 4 + element
                P.st_s_v4f32(sw + 16 * j, sv[0], sv[1], sv[2], sv[3])
            for d in cutlass.range_constexpr(5):
                ov = P.bits_f32(P.shfl_xor_b32(P.f32_bits(best), Int32(16 >> d)))
                oi = P.shfl_xor_b32(best_i, Int32(16 >> d))
                if (ov > best) | ((ov == best) & (oi < best_i)):
                    best = ov
                    best_i = oi
            lane = tid % 32
            warp = tid // 32
            if lane == 0:
                P.st_s_f32(rw + 16 * warp, best)
                P.st_s_s32(rw + 16 * warp + 4, best_i)
            P.cta_sync()
            if tid == 0:
                cb = Float32(float("-inf"))
                ci = Int32(BIG)
                for w in cutlass.range_constexpr(NT // 32):
                    ov = P.ld_s_f32(rw + 16 * w)
                    oi = P.ld_s_s32(rw + 16 * w + 4)
                    if (ov > cb) | ((ov == cb) & (oi < ci)):
                        cb = ov
                        ci = oi
                P.st_s_f32(xs + 0, cb)
                P.st_s_s32(xs + 4, ci)
            P.cluster_sync()
            if tid < 32:
                mb = Float32(float("-inf"))
                mi = Int32(BIG)
                if tid < CL:
                    mb = P.ld_c_f32(P.mapa(xs + 0, tid))
                    mi = P.ld_c_s32(P.mapa(xs + 4, tid))
                for d in cutlass.range_constexpr(5):
                    ov = P.bits_f32(P.shfl_xor_b32(P.f32_bits(mb), Int32(16 >> d)))
                    oi = P.shfl_xor_b32(mi, Int32(16 >> d))
                    if (ov > mb) | ((ov == mb) & (oi < mi)):
                        mb = ov
                        mi = oi
                if tid == 0:
                    P.st_s_f32(dc + 0, mb)
                    P.st_s_s32(dc + 4, mi)
            P.cta_sync()
            row_max = P.ld_s_f32(dc + 0)
            argmax = P.ld_s_s32(dc + 4)
            # A fully masked or nonfinite row must never index the embedding table
            # with the invalid maximum sentinel. Greedy requests use the unscaled maximum.
            one_hot = (
                (temp <= Float32(self.greedy_threshold))
                | (argmax == BIG)
                | (row_max == Float32(float("inf")))
            )
            if argmax == BIG:
                argmax = Int32(0)
            # B: w = __expf(s - M) -> SMEM; Z and live count partials
            zt = Float32(0.0)
            nl = Int32(0)
            for m in cutlass.range_constexpr(VPT):
                j = tid + NT * m
                s4 = P.ld_s_v4f32(sw + 16 * j)
                gv = Int64(PCV) * Int64(crank) + Int64(j)
                wv = []
                for element in cutlass.range_constexpr(4):
                    w = P.fast_expf(P.sub_rn(s4[element], row_max))
                    if one_hot:
                        w = cutlass.select_(
                            Int32(gv) * 4 + element == argmax, Float32(1.0), Float32(0.0)
                        )
                    wv.append(w)
                    if w >= phi:
                        zt = P.add_rn(zt, w)
                        nl = nl + 1
                P.st_s_v4f32(sw + 16 * j, wv[0], wv[1], wv[2], wv[3])
            zc = self._cta_sum_f32(zt, tid, rw)
            nc = self._cta_sum_s32(nl, tid, rw)
            if tid == 0:
                P.st_s_f32(xs + 8, zc)
                P.st_s_s32(xs + 12, nc)
            P.cluster_sync()
            z = self._cluster_seq_f32(xs + 8, tid, dc + 16)
            n_live = self._cluster_sum_s32(xs + 12, tid, dc + 20)
            if const_expr(self.pdl):
                if step_index == steps - 1:
                    P.griddep_launch()

            need_k = (~one_hot) & (top_k > 0) & (top_k < V) & (n_live > top_k)
            need_p = (~one_hot) & (top_p < Float32(1.0))
            theta_key = Int32(-1)
            kk = z
            target = Float32(0.0)
            zk = Float32(0.0)
            r = Int32(0)
            if need_k:
                thk, _kc, _fd, r = self._select(
                    base,
                    tid,
                    crank,
                    r,
                    Int32(0),
                    Int32(19),
                    Int32(0),
                    phi,
                    Int32(1),
                    Int64(top_k - 1),
                )
                zt2 = Float32(0.0)
                for m in cutlass.range_constexpr(VPT):
                    s4 = P.ld_s_v4f32(sw + 16 * (tid + NT * m))
                    for element in cutlass.range_constexpr(4):
                        w = s4[element]
                        if (w >= phi) & (P.f32_bits(w) >= thk):
                            zt2 = P.add_rn(zt2, w)
                zc2 = self._cta_sum_f32(zt2, tid, rw)
                if tid == 0:
                    P.st_s_f32(xs + 16, zc2)
                P.cluster_sync()
                zk = self._cluster_seq_f32(xs + 16, tid, dc + 24)
                theta_key = thk
                kk = zk
                if need_p:
                    target = P.mul_rn(top_p, zk)
                    lo0 = (thk >> 23) << 23
                    sh0 = Int32(19)
                    if (lo0 > 0) & ((128 - (lo0 >> 23)) * 64 <= NBINS):
                        sh0 = Int32(17)
                    thp, kp, fd, r = self._select(
                        base, tid, crank, r, lo0, sh0, thk, phi, Int32(0), P.fixed_target(target)
                    )
                    if fd != 0:
                        theta_key = thp
                        if thk > thp:
                            theta_key = thk
                        kk = P.f32_of_fixed(kp)
            else:
                if need_p:
                    target = P.mul_rn(top_p, z)
                    x = P.mul_rn(P.sub_rn(Float32(1.0), top_p), Float32(1.0 / V))
                    e_tau = P.f32_bits(x) >> 23
                    if e_tau < 1:
                        e_tau = Int32(1)
                    lo0 = e_tau << 23
                    sh0 = Int32(19)
                    if (128 - e_tau) * 64 <= NBINS:
                        sh0 = Int32(17)
                    th, kp, fd, r = self._select(
                        base,
                        tid,
                        crank,
                        r,
                        lo0,
                        sh0,
                        Int32(0),
                        phi,
                        Int32(0),
                        P.fixed_target(target),
                    )
                    if fd == 0:
                        th, kp, fd, r = self._select(
                            base,
                            tid,
                            crank,
                            r,
                            Int32(0),
                            Int32(19),
                            Int32(0),
                            phi,
                            Int32(0),
                            P.fixed_target(target),
                        )
                    if fd != 0:
                        theta_key = th
                        kk = P.f32_of_fixed(kp)
            theta = phi
            if theta_key >= 0:
                theta = P.bits_f32(theta_key)
                if phi > theta:
                    theta = phi
            inv_k = P.div_rn(Float32(1.0), kk)
            q_row = probs + 4 * (slot * Int64(DEPTH) + k64) * Int64(V)
            ta = Float32(0.0)
            tb = Float32(0.0)
            for m in cutlass.range_constexpr(VPT):
                j = tid + NT * m
                gv = Int64(PCV) * Int64(crank) + Int64(j)
                w4 = P.ld_s_v4f32(sw + 16 * j)
                qv = []
                live = []
                for element in cutlass.range_constexpr(4):
                    w = w4[element]
                    qq = P.mul_rn(w, inv_k)
                    if const_expr(self.split_neutral):
                        # Even a positive softmax weight can round to zero in the stored
                        # proposal. Never let a CDF endpoint select such a token.
                        w = cutlass.select_(qq > Float32(0.0), w, Float32(0.0))
                        live.append(w)
                    if (w >= phi) & (w >= theta):
                        if const_expr(m % 2 == 0):
                            ta = P.add_rn(ta, w)
                        else:
                            tb = P.add_rn(tb, w)
                    else:
                        qq = Float32(0.0)
                    qv.append(qq)
                if const_expr(self.split_neutral):
                    P.st_s_v4f32(sw + 16 * j, live[0], live[1], live[2], live[3])
                if valid_slot:
                    P.st_g_v4f32(q_row + 16 * gv, qv[0], qv[1], qv[2], qv[3])
            if const_expr(self.split_neutral):
                # Exclude empty splits without changing the summation order for nonempty ones.
                surviving = self._cta_sum_f32(P.add_rn(ta, tb), tid, rw)
                if tid == 0:
                    P.st_s_f32(xs + 24, cutlass.select_(surviving > Float32(0.0), zc, Float32(0.0)))
            P.st_s_f32(tp + 4 * tid, ta)
            P.st_s_f32(tp + 4 * (tid + NT), tb)
            P.cluster_sync()

            tu = Float32(0.0)
            token = Int32(-1)
            drawn = Int32(0)
            if crank == 0:
                seed = P.ld_g_s64(seeds)
                off = P.ld_g_s64(offs + 8 * k64)
                k0 = Int32(seed & Int64(0xFFFFFFFF))
                k1 = Int32((seed >> 32) & Int64(0xFFFFFFFF))
                c0 = Int32(0)
                c1 = Int32(0)
                c2 = Int32(off & Int64(0xFFFFFFFF))
                c3 = Int32((off >> 32) & Int64(0xFFFFFFFF)) | Int32(-2147483648)
                for _ in cutlass.range_constexpr(10):
                    n0 = P.xor_u32(
                        P.xor_u32(P.mulhi_u32(Int32(-845247145), c2), c1), k0
                    )  # B = 0xCD9E8D57
                    n2 = P.xor_u32(
                        P.xor_u32(P.mulhi_u32(Int32(-766435501), c0), c3), k1
                    )  # A = 0xD2511F53
                    n1 = P.mullo_u32(Int32(-845247145), c2)
                    n3 = P.mullo_u32(Int32(-766435501), c0)
                    c0, c1, c2, c3 = n0, n1, n2, n3
                    k0 = P.add_u32(k0, Int32(-1640531527))  # 0x9E3779B9
                    k1 = P.add_u32(k1, Int32(-1150833019))  # 0xBB67AE85
                u = P.add_rn(
                    P.mul_rn(P.u32_to_f32_rn(c0), Float32(2.3283064365386963e-10)),
                    Float32(1.1641532182693481e-10),
                )
                tu = P.mul_rn(u, kk)
                if const_expr(self.split_neutral):
                    if (
                        (top_p >= Float32(1.0))
                        & ((top_k <= 0) | (top_k >= V))
                        & (phi == Float32(0.0))
                    ):
                        drawn = Int32(1)
                        token = self._neutral_draw(
                            sw, tid, xs, dc, base + self.o_sa, rw, tu, u, argmax
                        )
                    elif u == Float32(1.0):
                        # The filtered scan's right endpoint is exclusive.
                        drawn = Int32(1)
                        token = argmax
            if (crank == 0) & (drawn == 0):
                pa = Float32(0.0)
                pb = Float32(0.0)
                for c in cutlass.range_constexpr(CL):
                    v2 = P.ld_c_v2f32(P.mapa(tp + 8 * tid, Int32(c)))
                    pa = P.add_rn(pa, v2[0])
                    pb = P.add_rn(pb, v2[1])
                bsum = P.add_rn(pa, pb)
                incl = self._block_incl_scan_f32(bsum, tid, rw)
                P.st_s_f32(base + self.o_sa + 4 * tid, incl)
                P.cta_sync()
                ex = Float32(0.0)
                if tid > 0:
                    ex = P.ld_s_f32(base + self.o_sa + 4 * (tid - 1))
                cum0 = P.add_rn(ex, pa)
                cum1 = P.add_rn(ex, bsum)
                if tid == 0:
                    P.st_s_s32(dc + 8 * 12, Int32(BIG))
                    P.st_s_s32(dc + 8 * 12 + 4, Int32(-1))
                P.cta_sync()
                hit = Int32(BIG)
                if (cum1 > tu) & (pb > Float32(0.0)):
                    hit = 2 * tid + 1
                if (cum0 > tu) & (pa > Float32(0.0)):
                    hit = 2 * tid
                lastp = Int32(-1)
                if pa > Float32(0.0):
                    lastp = 2 * tid
                if pb > Float32(0.0):
                    lastp = 2 * tid + 1
                if hit < BIG:
                    P.atom_s_min_s32(dc + 8 * 12, hit)
                if lastp >= 0:
                    P.atom_s_max_s32(dc + 8 * 12 + 4, lastp)
                P.cta_sync()
                ts = P.ld_s_s32(dc + 8 * 12)
                if ts == BIG:
                    ts = P.ld_s_s32(dc + 8 * 12 + 4)
                    if ts < 0:
                        ts = Int32(0)
                if ts > 0:
                    if tid == (ts - 1) // 2:
                        bv = cum0
                        if (ts - 1) % 2 == 1:
                            bv = cum1
                        P.st_s_f32(dc + 8 * 13, bv)
                if tid < CL:
                    P.st_s_f32(base + self.o_sb + 4 * tid, P.ld_c_f32(P.mapa(tp + 4 * ts, tid)))
                P.cta_sync()
                if tid == 0:
                    bse = Float32(0.0)
                    if ts > 0:
                        bse = P.ld_s_f32(dc + 8 * 13)
                    run = bse
                    cs = Int32(-1)
                    bc = bse
                    lc = Int32(-1)
                    lp = bse
                    for c in cutlass.range_constexpr(CL):
                        pc = P.ld_s_f32(base + self.o_sb + 4 * c)
                        prev = run
                        run = P.add_rn(run, pc)
                        if cs < 0:
                            if pc > Float32(0.0):
                                lc = Int32(c)
                                lp = prev
                                if run > tu:
                                    cs = Int32(c)
                                    bc = prev
                    if cs < 0:
                        cs = lc
                        bc = lp
                    P.st_s_s32(dc + 8 * 14, cs)
                    P.st_s_f32(dc + 8 * 14 + 4, bc)
                P.cta_sync()
                cs = P.ld_s_s32(dc + 8 * 14)
                NVT: cutlass.Constexpr = (
                    VPT * NT // CPP_THREADS
                )  # vectors of a C++ thread in one CTA
                if (tid < NVT) & (cs >= 0):
                    v4 = P.ld_c_v4f32(P.mapa(sw + 16 * (ts + CPP_THREADS * tid), cs))
                    P.st_s_v4f32(base + self.o_sb + 64 + 16 * tid, v4[0], v4[1], v4[2], v4[3])
                P.cta_sync()
                if tid == 0:
                    token = Int32(-1)
                    if cs >= 0:
                        run = P.ld_s_f32(dc + 8 * 14 + 4)
                        last = Int32(-1)
                        for ip in cutlass.range_constexpr(NVT):
                            e4 = P.ld_s_v4f32(base + self.o_sb + 64 + 16 * ip)
                            for element in cutlass.range_constexpr(4):
                                w = e4[element]
                                if token < 0:
                                    if (w >= phi) & (w >= theta) & (w > Float32(0.0)):
                                        e = 4 * (Int32(PCV) * cs + ts + CPP_THREADS * ip) + element
                                        last = e
                                        run = P.add_rn(run, w)
                                        if run > tu:
                                            token = e
                        if token < 0:
                            token = last
                    if token < 0:
                        token = argmax
            if crank == 0:
                if tid == 0:
                    P.st_g_s32(toks + 4 * k64, token)
                    if const_expr(self.distributed):
                        P.st_release_flag(flags, epoch * 16 + k, token)
                    else:
                        P.st_s_s32(dc + 8 * 15, token)
                if const_expr(not self.distributed):
                    P.cta_sync()
                    if tid < WIDTH // 8:
                        selected = P.ld_s_s32(dc + 8 * 15)
                        src = w1 + Int64(2 * WIDTH) * Int64(selected) + 16 * Int64(tid)
                        vector = P.ld_g_v4b32(src)
                        P.st_g_v4b32(
                            embedding + 16 * Int64(tid), vector[0], vector[1], vector[2], vector[3]
                        )
            P.cluster_sync()


FilteredMarkovKernel.kernel.set_name_prefix(
    FilteredMarkovKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
