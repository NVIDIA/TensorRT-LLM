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
"""A temperature-only Markov draft over TP8 vocabulary shards, one packet round per position.

``ShardedDrawKernel`` draws one position by Gumbel-max: each temperature-scaled score plus its own
Gumbel noise, the largest wins, so one round of per-rank maxima settles the token (a sample of the
softmax over the scores). Greedy rows and rows without a finite maximum take the lowest-index largest
score. The round also carries the plain maxima, and ``ShardedProbsKernel`` then writes every
position's proposal probabilities in one launch: two of filtered_markov_kernel's sixteen CTA slices
per rank, in its order, so they match the replicated sampler bit for bit.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from . import filtered_markov_ptx as P
from . import sharded_ptx as S
from .filtered_markov_ptx import _asm, _f

VOCAB = 262144
WIDTH = 256
DEPTH = 8
RANKS = 8
SHARD = VOCAB // RANKS
CTAS = 2
THREADS = 512
# Two proposal CTAs per SM (at most 64 registers a thread, what the kernel needs): a TP8 batch's grid fits at once.
PROBS_CTAS_PER_SM = 2
PER_CTA = SHARD // CTAS
VPT = PER_CTA // (THREADS * 4)
PCV = PER_CTA // 4
GCTAS = RANKS * CTAS
BIG = 0x7FFFFFFF

# Packets of one (position, row): word q of rank r's draw at RA + 4 * r + q, the proposal mass of
# global CTA c at RB + 2 * c.
RA = 0
RB = 2 * GCTAS
ROW_PACKETS = 72

# The draw spreads a row over a cluster of eight CTAs per rank: the noise is the costly part.
DRAW_CTAS = 8
DRAW_THREADS = 512
DRAW_PCV = SHARD // DRAW_CTAS // 4
DRAW_VPT = DRAW_PCV // DRAW_THREADS
NEG_LN2 = -0.6931471805599453
# The packets of one draw: four words per rank (noisy max, its index, plain max, its index).
DRAW_PACKETS = 4


@dsl_user_op
def lg2_approx(x, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(T.f32(), [_f(x, loc, ip)], "lg2.approx.f32 $0, $1;", "=f,f", False, loc, ip)
    )


@dsl_user_op
def ctaid_x(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %ctaid.x;", "=r", False, loc, ip))


@dsl_user_op
def ctaid_y(*, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [], "mov.u32 $0, %ctaid.y;", "=r", False, loc, ip))


def _better(v, i, ov, oi):
    """The larger value, the lower index on ties; a NaN never wins."""
    take = (ov > v) | ((ov == v) & (oi < i))
    return cutlass.select_(take, ov, v), cutlass.select_(take, oi, i)


def _warp_best(v, i):
    for d in range(5):
        ov = P.bits_f32(P.shfl_xor_b32(P.f32_bits(v), Int32(16 >> d)))
        oi = P.shfl_xor_b32(i, Int32(16 >> d))
        v, i = _better(v, i, ov, oi)
    return v, i


def _philox(k0, k1, c0, c1, c2, c3):
    """Philox-4x32-10 of the counter (c0, c1, c2, c3) under the key (k0, k1)."""
    for _ in range(10):
        n0 = P.xor_u32(P.xor_u32(P.mulhi_u32(Int32(-845247145), c2), c1), k0)
        n2 = P.xor_u32(P.xor_u32(P.mulhi_u32(Int32(-766435501), c0), c3), k1)
        n1 = P.mullo_u32(Int32(-845247145), c2)
        n3 = P.mullo_u32(Int32(-766435501), c0)
        c0, c1, c2, c3 = n0, n1, n2, n3
        k0 = P.add_u32(k0, Int32(-1640531527))
        k1 = P.add_u32(k1, Int32(-1150833019))
    return c0, c1, c2, c3


def _gumbel(x):
    """-log(-log(u)) for u = (x + 1/2) / 2^32, accurate in both tails of u."""
    upper = x < Int32(0)
    # t is the distance of u from its nearer end, held at full precision.
    y = cutlass.select_(upper, P.xor_u32(x, Int32(-1)), x)
    t = P.add_rn(
        P.mul_rn(P.u32_to_f32_rn(y), Float32(2.3283064365386963e-10)),
        Float32(1.1641532182693481e-10),
    )
    u = cutlass.select_(upper, P.sub_rn(Float32(1.0), t), t)
    e = P.mul_rn(lg2_approx(u), Float32(NEG_LN2))
    # -log1p(-t) near u = 1, where 1 - t has dropped t's low bits.
    p = P.add_rn(Float32(0.2), P.mul_rn(t, Float32(1.0 / 6.0)))
    p = P.add_rn(Float32(0.25), P.mul_rn(t, p))
    p = P.add_rn(Float32(1.0 / 3.0), P.mul_rn(t, p))
    p = P.add_rn(Float32(0.5), P.mul_rn(t, p))
    p = P.add_rn(Float32(1.0), P.mul_rn(t, p))
    e = cutlass.select_(upper & (t < Float32(0.0625)), P.mul_rn(t, p), e)
    return P.mul_rn(lg2_approx(e), Float32(NEG_LN2))


class ShardedDrawKernel:
    """Draw one Markov position from this rank's shard with one packet round (Gumbel-max).

    ``ranks``: ranks sharing the vocabulary (8 for TP8, 4 for a DEP16 tray), each with ``VOCAB / ranks``.
    ``ctas_per_sm``: a launch bound of that many CTAs per SM (0: none).
    """

    def __init__(
        self,
        pdl: bool,
        greedy_threshold: float,
        max_rows: int,
        ranks: int = RANKS,
        ctas_per_sm: int = 0,
    ) -> None:
        if ranks not in (4, 8):
            raise ValueError("The draw exchanges four words with each of four or eight ranks")
        self.pdl = pdl
        self.greedy_threshold = greedy_threshold
        self.max_rows = max_rows
        self.ranks = ranks
        self.ctas_per_sm = ctas_per_sm
        self.shard = VOCAB // ranks
        self.draw_pcv = self.shard // DRAW_CTAS // 4
        self.draw_vpt = self.draw_pcv // DRAW_THREADS
        self.o_rw = 0
        self.o_cp = self.o_rw + 16 * (DRAW_THREADS // 32)
        self.smem_bytes = self.o_cp + 16 + 128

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
        toks: Int64,
        stats: Int64,
        timeout_ns: Int64,
        region: Int64,
        rank: Int32,
        step: Int32,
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
            toks,
            stats,
            timeout_ns,
            region,
            rank,
            step,
        ).launch(
            grid=[DRAW_CTAS * rows, 1, 1],
            block=[DRAW_THREADS, 1, 1],
            cluster=[DRAW_CTAS, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=self.ctas_per_sm,
        )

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
        toks: Int64,
        stats: Int64,
        timeout_ns: Int64,
        region: Int64,
        rank: Int32,
        step: Int32,
    ) -> None:
        tid, _, _ = cute.arch.thread_idx()
        tid = Int32(tid)
        crank = P.cluster_ctarank()
        row = Int64(P.cluster_id_x())
        smem = SmemAllocator()
        base = Int32(smem.allocate(self.smem_bytes - 128, 128).toint())
        rw = base + self.o_rw
        cp = base + self.o_cp
        lane = tid % 32
        warp = tid // 32
        k64 = Int64(step)
        shard = self.shard
        g_row = logits + row * Int64(4 * DEPTH * shard) + 4 * k64 * Int64(shard)
        b_row = bias + row * Int64(2 * shard)
        if const_expr(self.pdl):
            P.griddep_wait()
        epoch = P.ld_relaxed_s32(ctl)
        pk = region + 8 * (
            (Int64(epoch & 1) * Int64(DEPTH) + k64) * Int64(self.max_rows) + row
        ) * Int64(ROW_PACKETS)
        temp = P.ld_g_f32(temps + 4 * row)
        sampled = temp > Float32(self.greedy_threshold)
        t_inv = Float32(1.0)
        if sampled:
            t_inv = P.div_rn(Float32(1.0), temp)
        seed = P.ld_g_s64(seeds + 8 * row)
        off = P.ld_g_s64(offs + 8 * (row * Int64(DEPTH) + k64))
        k0 = Int32(seed & Int64(0xFFFFFFFF))
        k1 = Int32((seed >> 32) & Int64(0xFFFFFFFF))
        c2 = Int32(off & Int64(0xFFFFFFFF))
        c3 = Int32((off >> 32) & Int64(0xFFFFFFFF)) | Int32(-2147483648)

        # Scores as the replicated sampler forms them; the plain and the noisy maximum.
        pb = Float32(float("-inf"))
        pi = Int32(BIG)
        nb = Float32(float("-inf"))
        ni = Int32(BIG)
        for m in cutlass.range_constexpr(self.draw_vpt):
            lv = Int32(self.draw_pcv) * crank + tid + Int32(DRAW_THREADS * m)
            gv = Int32(shard // 4) * rank + lv
            g4 = P.ld_g_v4f32(g_row + 16 * Int64(lv))
            bw = P.ld_g_v2b32(b_row + 8 * Int64(lv))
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
                if s > pb:
                    pb = s
                    pi = gv * 4 + element
            if sampled:
                # One Philox block per four columns; the second counter word marks the Gumbel stream.
                r = _philox(k0, k1, gv, Int32(1), c2, c3)
                for element in cutlass.range_constexpr(4):
                    v = P.add_rn(sv[element], _gumbel(r[element]))
                    if v > nb:
                        nb = v
                        ni = gv * 4 + element
        pb, pi = _warp_best(pb, pi)
        nb, ni = _warp_best(nb, ni)
        if lane == 0:
            P.st_s_f32(rw + 16 * warp, nb)
            P.st_s_s32(rw + 16 * warp + 4, ni)
            P.st_s_f32(rw + 16 * warp + 8, pb)
            P.st_s_s32(rw + 16 * warp + 12, pi)
        S.cta_sync()
        if warp == 0:
            nb = Float32(float("-inf"))
            ni = Int32(BIG)
            pb = Float32(float("-inf"))
            pi = Int32(BIG)
            if lane < DRAW_THREADS // 32:
                nb = P.ld_s_f32(rw + 16 * lane)
                ni = P.ld_s_s32(rw + 16 * lane + 4)
                pb = P.ld_s_f32(rw + 16 * lane + 8)
                pi = P.ld_s_s32(rw + 16 * lane + 12)
            nb, ni = _warp_best(nb, ni)
            pb, pi = _warp_best(pb, pi)
            if lane == 0:
                P.st_s_f32(cp + 0, nb)
                P.st_s_s32(cp + 4, ni)
                P.st_s_f32(cp + 8, pb)
                P.st_s_s32(cp + 12, pi)
        S.cluster_sync()
        # The rank's maxima over its eight CTAs, read by CTA 0 before the others may leave.
        if (crank == 0) & (warp == 0):
            nb = Float32(float("-inf"))
            ni = Int32(BIG)
            pb = Float32(float("-inf"))
            pi = Int32(BIG)
            if lane < DRAW_CTAS:
                remote = P.mapa(cp, lane)
                nb = P.ld_c_f32(remote)
                ni = P.ld_c_s32(remote + 4)
                pb = P.ld_c_f32(remote + 8)
                pi = P.ld_c_s32(remote + 12)
            nb, ni = _warp_best(nb, ni)
            pb, pi = _warp_best(pb, pi)
            if lane == 0:
                P.st_s_f32(cp + 0, nb)
                P.st_s_s32(cp + 4, ni)
                P.st_s_f32(cp + 8, pb)
                P.st_s_s32(cp + 12, pi)
        S.cluster_sync()
        if crank == 0:
            if warp == 0:
                # Lane t sends word t % 4 to rank t / 4, then reads word t % 4 of rank t / 4; with
                # four ranks the upper half of the warp repeats the lower half's packets.
                slot_lane = lane % Int32(DRAW_PACKETS * self.ranks)
                q = slot_lane % DRAW_PACKETS
                word = P.ld_s_s32(cp + 4 * q)
                dst = P.ld_g_s64(peers + 8 * Int64(slot_lane // DRAW_PACKETS)) + pk
                S.st_pkt(dst + 8 * Int64(RA + DRAW_PACKETS * rank + q), word, epoch)
                got, ok = S.poll_pkt(rx + pk + 8 * Int64(RA + slot_lane), epoch, timeout_ns)
                if ok == 0:
                    P.trap()
                first = lane - q
                nb = P.bits_f32(P.shfl_idx_b32(got, first))
                ni = P.shfl_idx_b32(got, first + 1)
                pb = P.bits_f32(P.shfl_idx_b32(got, first + 2))
                pi = P.shfl_idx_b32(got, first + 3)
                for d in cutlass.range_constexpr(self.ranks.bit_length() - 1):
                    span = Int32(DRAW_PACKETS << d)
                    onb = P.bits_f32(P.shfl_xor_b32(P.f32_bits(nb), span))
                    oni = P.shfl_xor_b32(ni, span)
                    opb = P.bits_f32(P.shfl_xor_b32(P.f32_bits(pb), span))
                    opi = P.shfl_xor_b32(pi, span)
                    nb, ni = _better(nb, ni, onb, oni)
                    pb, pi = _better(pb, pi, opb, opi)
                one_hot = (
                    (temp <= Float32(self.greedy_threshold))
                    | (pi == BIG)
                    | (pb == Float32(float("inf")))
                    | (ni == BIG)
                )
                token = cutlass.select_(one_hot, cutlass.select_(pi == BIG, Int32(0), pi), ni)
                if lane == 0:
                    P.st_g_s32(toks + 4 * (row * Int64(DEPTH) + k64), token)
                    entry = stats + 8 * (k64 * Int64(self.max_rows) + row)
                    P.st_g_s32(entry, P.f32_bits(pb))
                    P.st_g_s32(entry + 4, pi)
                src = w1 + Int64(2 * WIDTH) * Int64(token) + 16 * Int64(lane)
                vector = P.ld_g_v4b32(src)
                P.st_g_v4b32(
                    anchor + row * Int64(2 * WIDTH) + 16 * Int64(lane),
                    vector[0],
                    vector[1],
                    vector[2],
                    vector[3],
                )
            S.cta_sync()
            if const_expr(self.pdl):
                P.griddep_launch()


# A CTA waits on the CTAs of its row and position on every rank: TP8 plans check at init that the whole grid
# fits on a GPU at once; a larger grid claims its items in order (``claim``).
class ShardedProbsKernel:
    """Proposal probabilities of all eight positions, bit for bit those of the replicated sampler.

    ``ranks`` share the vocabulary with ``16 / ranks`` CTAs each (the replicated sampler's sixteen).
    ``local``: the proposal store holds only this rank's columns, ``[slots, 8, VOCAB / ranks]``.
    ``claim``: CTAs take (position, row, CTA) items in order from the counters at ``ctl`` words 4-5,
    so a grid larger than the GPU holds still makes progress; the work of each item is unchanged.
    """

    def __init__(
        self,
        pdl: bool,
        greedy_threshold: float,
        max_rows: int,
        ranks: int = RANKS,
        local: bool = False,
        claim: bool = False,
    ) -> None:
        if GCTAS % ranks:
            raise ValueError("Each rank takes a whole number of the sixteen CTAs")
        self.pdl = pdl
        self.greedy_threshold = greedy_threshold
        self.max_rows = max_rows
        self.ranks = ranks
        self.shard = VOCAB // ranks
        self.ctas = GCTAS // ranks
        self.local = local
        self.claim = claim
        self.threads = THREADS
        self.o_rw = 0
        self.o_xs = self.o_rw + 32 * 16
        self.o_item = self.o_xs + 4 * GCTAS
        self.smem_bytes = self.o_item + (16 if claim else 0) + 128

    @cute.jit
    def __call__(
        self,
        logits: Int64,
        bias: Int64,
        peers: Int64,
        rx: Int64,
        ctl: Int64,
        temps: Int64,
        slots: Int64,
        probs: Int64,
        stats: Int64,
        timeout_ns: Int64,
        region: Int64,
        rank: Int32,
        capacity: Int32,
        rows: Int32,
        stream: cuda.CUstream,
    ) -> None:
        grid = [self.ctas * rows, DEPTH, 1]
        if const_expr(self.claim):
            grid = [self.ctas * rows * DEPTH, 1, 1]
        self.kernel(
            logits,
            bias,
            peers,
            rx,
            ctl,
            temps,
            slots,
            probs,
            stats,
            timeout_ns,
            region,
            rank,
            capacity,
        ).launch(
            grid=grid,
            block=[self.threads, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=PROBS_CTAS_PER_SM,
        )

    @cute.jit
    def _cta_sum_f32(self, v: Float32, tid: Int32, rw: Int32) -> Float32:
        """The replicated sampler's CTA sum: butterfly per warp, then the warps in order."""
        lane = tid % 32
        warp = tid // 32
        NW: cutlass.Constexpr = self.threads // 32
        for d in cutlass.range_constexpr(5):
            o = P.bits_f32(P.shfl_xor_b32(P.f32_bits(v), Int32(16 >> d)))
            v = P.add_rn(v, o)
        if lane == 0:
            P.st_s_f32(rw + 16 * warp, v)
        S.cta_sync()
        acc = Float32(0.0)
        for w in cutlass.range_constexpr(NW):
            acc = P.add_rn(acc, P.ld_s_f32(rw + 16 * w))
        S.cta_sync()
        return acc

    @cute.kernel
    def kernel(
        self,
        logits: Int64,
        bias: Int64,
        peers: Int64,
        rx: Int64,
        ctl: Int64,
        temps: Int64,
        slots: Int64,
        probs: Int64,
        stats: Int64,
        timeout_ns: Int64,
        region: Int64,
        rank: Int32,
        capacity: Int32,
    ) -> None:
        NT: cutlass.Constexpr = self.threads
        # Columns of a proposal row in the store: the whole vocabulary, or this rank's shard.
        V: cutlass.Constexpr = self.shard if self.local else VOCAB
        ctas = self.ctas
        shard = self.shard
        tid, _, _ = cute.arch.thread_idx()
        tid = Int32(tid)
        smem = SmemAllocator()
        base = Int32(smem.allocate(self.smem_bytes - 128, 128).toint())
        rw = base + self.o_rw
        xs = base + self.o_xs
        if const_expr(self.claim):
            if const_expr(self.pdl):
                P.griddep_wait()
            # Items in claim order: the CTA fastest, then the row, then the position.
            if tid == 0:
                P.st_s_s32(base + self.o_item, S.atom_add_u32(ctl + 16, Int32(1)))
            S.cta_sync()
            item = P.ld_s_s32(base + self.o_item)
            per_position = S.nctaid_x() // Int32(DEPTH)
            crank = item % ctas
            row = Int64((item % per_position) // ctas)
            k64 = Int64(item // per_position)
        else:
            block = ctaid_x()
            crank = block % ctas
            row = Int64(block // ctas)
            k64 = Int64(ctaid_y())
        g = Int32(ctas) * rank + crank
        g_row = logits + row * Int64(4 * DEPTH * shard) + 4 * k64 * Int64(shard)
        b_row = bias + (k64 * Int64(self.max_rows) + row) * Int64(2 * shard)
        if const_expr(self.pdl and not self.claim):
            P.griddep_wait()
        epoch = P.ld_relaxed_s32(ctl)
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
        entry = stats + 8 * (k64 * Int64(self.max_rows) + row)
        row_max = P.bits_f32(P.ld_g_s32(entry))
        argmax = P.ld_g_s32(entry + 4)
        one_hot = (
            (temp <= Float32(self.greedy_threshold))
            | (argmax == BIG)
            | (row_max == Float32(float("inf")))
        )
        if argmax == BIG:
            argmax = Int32(0)

        # Softmax weights and the CTA mass, in the replicated sampler's order.
        zt = Float32(0.0)
        weights = []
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
            for element in cutlass.range_constexpr(4):
                s = P.mul_rn(P.add_rn(g4[element], bf[element]), t_inv)
                w = P.fast_expf(P.sub_rn(s, row_max))
                if one_hot:
                    w = cutlass.select_(
                        Int32(gv) * 4 + element == argmax, Float32(1.0), Float32(0.0)
                    )
                weights.append(w)
                if w >= Float32(0.0):
                    zt = P.add_rn(zt, w)
        zc = self._cta_sum_f32(zt, tid, rw)
        if tid == 0:
            for r in cutlass.range_constexpr(self.ranks):
                dst = P.ld_g_s64(peers + 8 * r) + pk
                S.st_pkt(dst + 8 * (RB + 2 * g), P.f32_bits(zc), epoch)
        # The masses in CTA order, as the replicated sampler sums them.
        if tid < GCTAS:
            wz, ok = S.poll_pkt(rx + pk + 8 * (RB + 2 * tid), epoch, timeout_ns)
            if ok == 0:
                P.trap()
            P.st_s_f32(xs + 4 * tid, P.bits_f32(wz))
        S.cta_sync()
        z = Float32(0.0)
        for c in cutlass.range_constexpr(GCTAS):
            z = P.add_rn(z, P.ld_s_f32(xs + 4 * c))
        inv_k = P.div_rn(Float32(1.0), z)
        q_row = probs + 4 * (slot * Int64(DEPTH) + k64) * Int64(V)
        if valid_slot:
            for m in cutlass.range_constexpr(VPT):
                j = tid + NT * m
                if const_expr(self.local):
                    gv = Int64(PCV) * Int64(crank) + Int64(j)
                else:
                    gv = Int64(PCV) * Int64(g) + Int64(j)
                P.st_g_v4f32(
                    q_row + 16 * gv,
                    P.mul_rn(weights[4 * m], inv_k),
                    P.mul_rn(weights[4 * m + 1], inv_k),
                    P.mul_rn(weights[4 * m + 2], inv_k),
                    P.mul_rn(weights[4 * m + 3], inv_k),
                )
        if const_expr(self.claim):
            # Every CTA has claimed once the last one counts itself done: it rearms the counters for the next launch.
            if tid == 0:
                if S.atom_add_u32(ctl + 20, Int32(1)) == S.nctaid_x() - 1:
                    S.st_u32(ctl + 16, Int32(0))
                    S.st_u32(ctl + 20, Int32(0))
        if const_expr(self.pdl):
            P.griddep_launch()


ShardedDrawKernel.kernel.set_name_prefix(
    ShardedDrawKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
ShardedProbsKernel.kernel.set_name_prefix(
    ShardedProbsKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
