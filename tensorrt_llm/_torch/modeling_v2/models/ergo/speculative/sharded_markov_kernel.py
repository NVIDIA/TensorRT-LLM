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
"""One temperature-only Markov draft position over a TP8 vocabulary shard: two of filtered_markov_kernel's
sixteen CTA slices per rank, in its order, with packet rounds in place of its cluster reductions."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.utils import SmemAllocator

from . import filtered_markov_ptx as P
from . import sharded_ptx as S

VOCAB = 262144
WIDTH = 256
DEPTH = 8
RANKS = 8
SHARD = VOCAB // RANKS
CTAS = 2
THREADS = 512
PER_CTA = SHARD // CTAS
VPT = PER_CTA // (THREADS * 4)
PCV = PER_CTA // 4
GCTAS = RANKS * CTAS
BIG = 0x7FFFFFFF

# Packets of one (position, row): CTA maxima (value, index), CTA masses (mass, largest
# weight), and the drawn token.
RA = 0
RB = 2 * GCTAS
RC = 4 * GCTAS
ROW_PACKETS = 72


class ShardedMarkovKernel:
    """Draw one position of a temperature-only Markov block on this rank's vocabulary shard."""

    def __init__(self, pdl: bool, greedy_threshold: float, max_rows: int) -> None:
        self.pdl = pdl
        self.greedy_threshold = greedy_threshold
        self.max_rows = max_rows
        self.threads = THREADS
        self.o_sw = 0
        self.o_sa = self.o_sw + 4 * PER_CTA
        self.o_rw = self.o_sa + 4 * THREADS
        self.o_xs = self.o_rw + 32 * 16
        self.o_dc = self.o_xs + 4 * 4 * GCTAS
        self.smem_bytes = self.o_dc + 8 * 32 + 128

    @cute.jit
    def __call__(
        self,
        logits: Int64,
        bias: Int64,
        w1: Int64,
        anchor: Int64,
        peers: Int64,
        rx: Int64,
        ctl: Int64,
        temps: Int64,
        seeds: Int64,
        offs: Int64,
        slots: Int64,
        probs: Int64,
        toks: Int64,
        timeout_ns: Int64,
        region: Int64,
        rank: Int32,
        step: Int32,
        capacity: Int32,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            logits,
            bias,
            w1,
            anchor,
            peers,
            rx,
            ctl,
            temps,
            seeds,
            offs,
            slots,
            probs,
            toks,
            timeout_ns,
            region,
            rank,
            step,
            capacity,
        ).launch(
            grid=[CTAS * rows, 1, 1],
            block=[self.threads, 1, 1],
            cluster=[CTAS, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def _warp_sum_f32(self, v: Float32) -> Float32:
        for d in cutlass.range_constexpr(5):
            o = P.bits_f32(P.shfl_xor_b32(P.f32_bits(v), Int32(16 >> d)))
            v = P.add_rn(v, o)
        return v

    @cute.jit
    def _cta_sum_f32(self, v: Float32, tid: Int32, rw: Int32) -> Float32:
        lane = tid % 32
        warp = tid // 32
        NW: cutlass.Constexpr = self.threads // 32
        v = self._warp_sum_f32(v)
        if lane == 0:
            P.st_s_f32(rw + 16 * warp, v)
        S.cta_sync()
        acc = Float32(0.0)
        for w in cutlass.range_constexpr(NW):
            acc = P.add_rn(acc, P.ld_s_f32(rw + 16 * w))
        S.cta_sync()
        return acc

    @cute.jit
    def _cta_max_f32(self, v: Float32, tid: Int32, rw: Int32) -> Float32:
        lane = tid % 32
        warp = tid // 32
        NW: cutlass.Constexpr = self.threads // 32
        for d in cutlass.range_constexpr(5):
            o = P.bits_f32(P.shfl_xor_b32(P.f32_bits(v), Int32(16 >> d)))
            if o > v:
                v = o
        if lane == 0:
            P.st_s_f32(rw + 16 * warp + 8, v)
        S.cta_sync()
        acc = Float32(0.0)
        for w in cutlass.range_constexpr(NW):
            o = P.ld_s_f32(rw + 16 * w + 8)
            if o > acc:
                acc = o
        S.cta_sync()
        return acc

    @cute.jit
    def _block_incl_scan_f32(self, v: Float32, tid: Int32, sbase: Int32) -> Float32:
        lane = tid % 32
        warp = tid // 32
        NW: cutlass.Constexpr = self.threads // 32
        for d in cutlass.range_constexpr(5):
            up = P.bits_f32(P.shfl_up_b32(P.f32_bits(v), Int32(1 << d)))
            if lane >= Int32(1 << d):
                v = P.add_rn(up, v)
        if lane == 31:
            P.st_s_f32(sbase + 4 * warp, v)
        S.cta_sync()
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
        S.cta_sync()
        if warp > 0:
            v = P.add_rn(P.ld_s_f32(sbase + 4 * (32 + warp - 1)), v)
        S.cta_sync()
        return v

    @cute.jit
    def _push(self, peers: Int64, offset: Int64, word: Int32, tag: Int32) -> None:
        """Store one packet at ``offset`` of every rank's receive buffer."""
        for r in cutlass.range_constexpr(RANKS):
            dst = P.ld_g_s64(peers + 8 * r) + offset
            S.st_pkt(dst, word, tag)

    @cute.kernel
    def kernel(
        self,
        logits: Int64,
        bias: Int64,
        w1: Int64,
        anchor: Int64,
        peers: Int64,
        rx: Int64,
        ctl: Int64,
        temps: Int64,
        seeds: Int64,
        offs: Int64,
        slots: Int64,
        probs: Int64,
        toks: Int64,
        timeout_ns: Int64,
        region: Int64,
        rank: Int32,
        step: Int32,
        capacity: Int32,
    ) -> None:
        NT: cutlass.Constexpr = self.threads
        V: cutlass.Constexpr = VOCAB
        tid, _, _ = cute.arch.thread_idx()
        tid = Int32(tid)
        crank = P.cluster_ctarank()
        row = Int64(P.cluster_id_x())
        smem = SmemAllocator()
        base = Int32(smem.allocate(self.smem_bytes - 128, 128).toint())
        sw = base + self.o_sw
        rw = base + self.o_rw
        xs = base + self.o_xs
        dc = base + self.o_dc
        lane = tid % 32
        warp = tid // 32
        g = Int32(CTAS) * rank + crank
        k64 = Int64(step)
        g_row = logits + row * Int64(4 * DEPTH * SHARD) + 4 * k64 * Int64(SHARD)
        b_row = bias + row * Int64(2 * SHARD)
        if const_expr(self.pdl):
            P.griddep_wait()
        epoch = P.ld_relaxed_s32(ctl)
        # Packets of this position and row, in the half of the receive buffer this epoch owns.
        pk = region + 8 * (
            (Int64(epoch & 1) * Int64(DEPTH) + k64) * Int64(self.max_rows) + row
        ) * Int64(ROW_PACKETS)
        temp = P.ld_g_f32(temps + 4 * row)
        t_inv = Float32(1.0)
        if temp > Float32(self.greedy_threshold):
            t_inv = P.div_rn(Float32(1.0), temp)
        slot = P.ld_g_s64(slots + 8 * row)
        valid_slot = (slot >= Int64(0)) & (slot < Int64(capacity))
        if (slot < Int64(0)) | (slot >= Int64(capacity)):
            slot = Int64(0)

        # 1. Biased, temperature-scaled scores and the CTA maximum (lowest index on ties).
        best = Float32(float("-inf"))
        best_i = Int32(BIG)
        for m in cutlass.range_constexpr(VPT):
            j = tid + NT * m
            gv = Int64(PCV) * Int64(g) + Int64(j)
            lv = Int64(PCV) * Int64(crank) + Int64(j)
            g4 = P.ld_g_v4f32(g_row + 16 * lv)
            bw = P.ld_g_v2b32(b_row + 8 * lv)
            bf = (
                P.bits_f32(bw[0] << 16),
                P.bits_f32(bw[0] & Int32(-65536)),
                P.bits_f32(bw[1] << 16),
                P.bits_f32(bw[1] & Int32(-65536)),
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
        if lane == 0:
            P.st_s_f32(rw + 16 * warp, best)
            P.st_s_s32(rw + 16 * warp + 4, best_i)
        S.cta_sync()
        if tid == 0:
            cb = Float32(float("-inf"))
            ci = Int32(BIG)
            for w in cutlass.range_constexpr(NT // 32):
                ov = P.ld_s_f32(rw + 16 * w)
                oi = P.ld_s_s32(rw + 16 * w + 4)
                if (ov > cb) | ((ov == cb) & (oi < ci)):
                    cb = ov
                    ci = oi
            self._push(peers, pk + 8 * (RA + 2 * g), P.f32_bits(cb), epoch)
            self._push(peers, pk + 8 * (RA + 2 * g + 1), ci, epoch)
        # Round A: the row maximum over the sixteen CTA slices.
        if tid < 32:
            mb = Float32(float("-inf"))
            mi = Int32(BIG)
            if tid < GCTAS:
                wv, ok0 = S.poll_pkt(rx + pk + 8 * (RA + 2 * tid), epoch, timeout_ns)
                wi, ok1 = S.poll_pkt(rx + pk + 8 * (RA + 2 * tid + 1), epoch, timeout_ns)
                if (ok0 & ok1) == 0:
                    P.trap()
                mb = P.bits_f32(wv)
                mi = wi
            for d in cutlass.range_constexpr(5):
                ov = P.bits_f32(P.shfl_xor_b32(P.f32_bits(mb), Int32(16 >> d)))
                oi = P.shfl_xor_b32(mi, Int32(16 >> d))
                if (ov > mb) | ((ov == mb) & (oi < mi)):
                    mb = ov
                    mi = oi
            if tid == 0:
                P.st_s_f32(dc + 0, mb)
                P.st_s_s32(dc + 4, mi)
        S.cta_sync()
        row_max = P.ld_s_f32(dc + 0)
        argmax = P.ld_s_s32(dc + 4)
        one_hot = (
            (temp <= Float32(self.greedy_threshold))
            | (argmax == BIG)
            | (row_max == Float32(float("inf")))
        )
        if argmax == BIG:
            argmax = Int32(0)

        # 2. Softmax weights, the CTA mass and the CTA's largest weight.
        zt = Float32(0.0)
        wm = Float32(0.0)
        for m in cutlass.range_constexpr(VPT):
            j = tid + NT * m
            s4 = P.ld_s_v4f32(sw + 16 * j)
            gv = Int64(PCV) * Int64(g) + Int64(j)
            wv = []
            for element in cutlass.range_constexpr(4):
                w = P.fast_expf(P.sub_rn(s4[element], row_max))
                if one_hot:
                    w = cutlass.select_(
                        Int32(gv) * 4 + element == argmax, Float32(1.0), Float32(0.0)
                    )
                wv.append(w)
                if w >= Float32(0.0):
                    zt = P.add_rn(zt, w)
                if w > wm:
                    wm = w
            P.st_s_v4f32(sw + 16 * j, wv[0], wv[1], wv[2], wv[3])
        zc = self._cta_sum_f32(zt, tid, rw)
        wmax = self._cta_max_f32(wm, tid, rw)
        if tid == 0:
            self._push(peers, pk + 8 * (RB + 2 * g), P.f32_bits(zc), epoch)
            self._push(peers, pk + 8 * (RB + 2 * g + 1), P.f32_bits(wmax), epoch)
        # Round B: the masses in CTA order, as the replicated sampler sums them.
        if tid < GCTAS:
            wz, ok0 = S.poll_pkt(rx + pk + 8 * (RB + 2 * tid), epoch, timeout_ns)
            ww, ok1 = S.poll_pkt(rx + pk + 8 * (RB + 2 * tid + 1), epoch, timeout_ns)
            if (ok0 & ok1) == 0:
                P.trap()
            P.st_s_f32(xs + 4 * tid, P.bits_f32(wz))
            P.st_s_f32(xs + 4 * (GCTAS + tid), P.bits_f32(ww))
        S.cta_sync()
        z = Float32(0.0)
        for c in cutlass.range_constexpr(GCTAS):
            z = P.add_rn(z, P.ld_s_f32(xs + 4 * c))
        inv_k = P.div_rn(Float32(1.0), z)

        # 3. Proposal probabilities. A weight whose stored probability underflows cannot be drawn.
        q_row = probs + 4 * (slot * Int64(DEPTH) + k64) * Int64(V)
        for m in cutlass.range_constexpr(VPT):
            j = tid + NT * m
            gv = Int64(PCV) * Int64(g) + Int64(j)
            w4 = P.ld_s_v4f32(sw + 16 * j)
            qv = []
            live = []
            for element in cutlass.range_constexpr(4):
                w = w4[element]
                qq = P.mul_rn(w, inv_k)
                w = cutlass.select_(qq > Float32(0.0), w, Float32(0.0))
                live.append(w)
                qv.append(qq)
            P.st_s_v4f32(sw + 16 * j, live[0], live[1], live[2], live[3])
            if valid_slot:
                P.st_g_v4f32(q_row + 16 * gv, qv[0], qv[1], qv[2], qv[3])

        # 4. The draw: every rank selects the same split, its owner walks the columns.
        if tid == 0:
            seed = P.ld_g_s64(seeds + 8 * row)
            off = P.ld_g_s64(offs + 8 * (row * Int64(DEPTH) + k64))
            k0 = Int32(seed & Int64(0xFFFFFFFF))
            k1 = Int32((seed >> 32) & Int64(0xFFFFFFFF))
            c0 = Int32(0)
            c1 = Int32(0)
            c2 = Int32(off & Int64(0xFFFFFFFF))
            c3 = Int32((off >> 32) & Int64(0xFFFFFFFF)) | Int32(-2147483648)
            for _ in cutlass.range_constexpr(10):
                n0 = P.xor_u32(P.xor_u32(P.mulhi_u32(Int32(-845247145), c2), c1), k0)
                n2 = P.xor_u32(P.xor_u32(P.mulhi_u32(Int32(-766435501), c0), c3), k1)
                n1 = P.mullo_u32(Int32(-845247145), c2)
                n3 = P.mullo_u32(Int32(-766435501), c0)
                c0, c1, c2, c3 = n0, n1, n2, n3
                k0 = P.add_u32(k0, Int32(-1640531527))
                k1 = P.add_u32(k1, Int32(-1150833019))
            u = P.add_rn(
                P.mul_rn(P.u32_to_f32_rn(c0), Float32(2.3283064365386963e-10)),
                Float32(1.1641532182693481e-10),
            )
            target = P.mul_rn(u, z)
            before = Float32(0.0)
            chosen = Int32(0)
            remaining = target
            for i in cutlass.range_constexpr(GCTAS // 2):
                a = Float32(0.0)
                b = Float32(0.0)
                if P.mul_rn(P.ld_s_f32(xs + 4 * (GCTAS + 2 * i)), inv_k) > Float32(0.0):
                    a = P.ld_s_f32(xs + 4 * (2 * i))
                if P.mul_rn(P.ld_s_f32(xs + 4 * (GCTAS + 2 * i + 1)), inv_k) > Float32(0.0):
                    b = P.ld_s_f32(xs + 4 * (2 * i + 1))
                mass = P.add_rn(a, b)
                if (mass > Float32(0.0)) & (target >= before):
                    chosen = Int32(2 * i)
                    remaining = P.sub_rn(target, before)
                before = P.add_rn(before, mass)
            # At u == 1 the native scan exhausts every split and starts the last one at zero.
            if u == Float32(1.0):
                chosen = Int32(GCTAS - 2)
                remaining = Float32(0.0)
            P.st_s_s32(dc + 48, chosen)
            P.st_s_f32(dc + 52, remaining)
            P.st_s_s32(dc + 56, Int32(BIG))
            P.st_s_s32(dc + 60, Int32(-1))
            P.st_s_s32(dc + 64, argmax)
        S.cluster_sync()
        first = P.ld_s_s32(dc + 48)
        owner = first // CTAS
        if (owner == rank) & (crank == 0):
            # One thread owns two adjacent scalar columns across both CTAs of the split.
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            for j in cutlass.range_constexpr(32):
                addr = P.mapa(sw + 8 * tid + 4096 * (j % 16), Int32(j // 16))
                pair = P.ld_c_v2f32(addr)
                a0 = P.add_rn(a0, pair[0])
                a1 = P.add_rn(a1, pair[1])
            incl = self._block_incl_scan_f32(P.add_rn(a0, a1), tid, rw)
            P.st_s_f32(base + self.o_sa + 4 * tid, incl)
            threshold = P.ld_s_f32(dc + 52)
            if (a0 > 0.0) | (a1 > 0.0):
                if threshold < incl:
                    P.atom_s_min_s32(dc + 56, tid)
                else:
                    P.atom_s_max_s32(dc + 60, tid)
            S.cta_sync()
            winner = P.ld_s_s32(dc + 56)
            if winner == BIG:
                winner = P.ld_s_s32(dc + 60)
            if tid == winner:
                start = Float32(0.0)
                if tid > 0:
                    start = P.ld_s_f32(base + self.o_sa + 4 * (tid - 1))
                mid = P.add_rn(start, a0)
                column = 2 * tid
                if (a0 == 0.0) | ((a1 > 0.0) & (threshold >= mid)):
                    start = mid
                    column = column + 1
                # The lane scan and the scalar walk round at different points. Cover the
                # final rounding gap with the last positive element of this column.
                hit = Int32(-1)
                lastp = Int32(-1)
                for j in cutlass.range_constexpr(32):
                    addr = P.mapa(sw + 4 * column + 4096 * (j % 16), Int32(j // 16))
                    w = P.ld_c_f32(addr)
                    start = P.add_rn(start, w)
                    if w > Float32(0.0):
                        lastp = first * PER_CTA + column + 1024 * j
                        if (hit < 0) & (start > threshold):
                            hit = lastp
                if hit < 0:
                    hit = lastp
                P.st_s_s32(dc + 64, hit)
            S.cta_sync()
            if tid == 0:
                token = P.ld_s_s32(dc + 64)
                if token < 0:
                    token = argmax
                self._push(peers, pk + 8 * RC, token, epoch)
        # Round C: the owner's token.
        if tid == 0:
            wt, ok = S.poll_pkt(rx + pk + 8 * RC, epoch, timeout_ns)
            if ok == 0:
                P.trap()
            P.st_s_s32(dc + 68, wt)
            if crank == 0:
                P.st_g_s32(toks + 4 * (row * Int64(DEPTH) + k64), wt)
        S.cta_sync()
        if crank == 0:
            if tid < WIDTH // 8:
                selected = P.ld_s_s32(dc + 68)
                src = w1 + Int64(2 * WIDTH) * Int64(selected) + 16 * Int64(tid)
                vector = P.ld_g_v4b32(src)
                P.st_g_v4b32(
                    anchor + row * Int64(2 * WIDTH) + 16 * Int64(tid),
                    vector[0],
                    vector[1],
                    vector[2],
                    vector[3],
                )
        if const_expr(self.pdl):
            P.griddep_launch()
        # The column walk reads the peer CTA's scores: keep both CTAs resident until it ends.
        S.cluster_sync()


ShardedMarkovKernel.kernel.set_name_prefix(
    ShardedMarkovKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
