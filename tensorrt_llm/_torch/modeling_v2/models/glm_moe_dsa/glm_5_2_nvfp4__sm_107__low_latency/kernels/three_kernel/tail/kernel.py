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
"""Tail of the GLM-5.2 MoE block under TP8 over MNNVL (three-kernel form), as one CuTe DSL kernel.

Per rank ``r`` of 8 and row ``t < T`` (``T <= 8``) of the call:

    c[t]            = h[t] @ down.T                        this rank's shared partial, FP32, rounded to BF16
    summed[t]       = (xch[t, 0] + ... + xch[t, 15]) + residual[t]     FP32, slot by slot in this order
    residual_out[t] = bf16(summed[t])
    norm_out[t]     = bf16(summed[t] * rsqrt(mean(summed[t] ** 2) + eps) * gamma)

Slot ``s < 8`` of row ``t`` of the exchange rows is rank ``s``'s routed partial (stored by that rank's K2 kernel),
slot ``8 + s`` rank ``s``'s shared partial (stored by that rank's tail, this kernel). Every rank stores its slots
through the multicast view, so every rank's copy receives them; a word holds 0x80000000 while empty (no stored
BF16 pair can: a -0.0 is stored as +0.0). Every rank adds the same 16 BF16 rows in the same order to the same
residual, so the ranks' outputs are the same bits.

The grid is ``G = hidden / 64`` column CTAs (96), 64 output columns each, of 16 warps:

* MW issues, before anything else, the TMA loads of the CTA's down tile ``[64, I]`` BF16 (128-byte swizzle,
  K-major: the A operand of a 64 x 8 tcgen05 product), allocates TMEM and, once ``h`` is staged, issues the
  ``I / 16`` MMAs of ``C = down_tile @ h.T`` (FP32 in TMEM).
* HW polls the ``m`` words of ``h_ready`` with acquire loads until each holds the call's tag, loads ``h`` and
  stores it as the K-major B operand (8 rows, the rows from ``T`` on are not read back), fences it for the
  tensor cores and arrives on ``B_H``.
* Warps 0-3 read ``C`` from TMEM (16 TMEM lanes a warp; the two half-warps take half of the rows each), round it
  to BF16, stage it as slot ``8 + rank`` of the CTA's staging area and store it, 16 bytes a thread, through the
  multicast view into slot ``8 + rank`` of every rank's exchange rows. The kernel never polls its own copy of
  that slot (it takes the staged rows), so the slot need not be emptied.
* Once ``B_H`` completes every thread ``i < 64 T`` polls 32-byte block ``i`` of the CTA's piece of the slots
  (row ``i // 64``, slot ``(i // 4) % 16``, quarter ``i % 4`` of the CTA's 128 bytes), every block but those of
  slot ``8 + rank``: it loads the block again while any of its eight 32-bit words is empty, then stages it in
  shared memory. Warp ``t < T`` loads its row's residual (a pair of columns a lane) at the same point.
* Behind a CTA barrier warp ``t < T`` sums row ``t`` (lane ``j``: columns ``2j, 2j + 1``) and adds up the squares
  of its 64 columns. Lane 0 of every warp ``t < 8`` stores ``(part, tag)`` as one 8-byte word, word ``t`` of the
  CTA's 128-byte line of ``aux`` (rows from ``T`` on: part 0, so that every call rewrites every word).
* Warp ``t < T`` polls word ``t`` of every CTA's line (``G / 32`` lines a lane) until each holds the call's tag,
  adds the parts in one fixed order (every CTA of every rank gets the same ``r``), waits for the grid dependency
  and stores ``norm_out`` and ``residual_out`` (32-bit words, 128 bytes a warp).
* Last, behind a CTA barrier, every polling thread restores the empty pattern in the block it read.

Ordering between calls. ``B_H`` completes only once the head of this call has stored ``h_ready``, which it does
behind its own grid-dependency wait; through the stream order (every kernel between two tails waits for the one
before it) the tail of the call before this one has then ended on this GPU, so the polls cannot see rows that an
earlier tail still has to empty, and an ``aux`` word holds either the previous call's tag or this one's. The tag
of consecutive calls must differ. The exchange-set rule (which set a call may use, given what the other ranks
still read) is the op's: see op.py.

The kernel triggers its dependents at its start. ``residual`` and ``h`` are read once ``h_ready`` holds the tag;
``norm_out`` and ``residual_out`` are stored after the grid-dependency wait.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import Float32, Int32, Int64

from . import ptx

BF16 = cutlass.BFloat16
EMPTY_I32 = -2147483648  # 0x80000000: an empty 32-bit word of the exchange rows
EMPTY64 = -9223372034707292160  # 0x8000000080000000 as a signed 64-bit integer
_LOW15 = 0x7FFF7FFF7FFF7FFF
_NEG_ZEROS = -9223231297218904064  # 0x8000800080008000 as a signed 64-bit integer
# An operand descriptor of a tcgen05 MMA for a K-major operand of 8-row groups: the operand's shared address / 16
# in the low 14 bits, a leading offset of 1, from bit 32 the distance / 16 between groups of eight rows, the
# version in bit 46 and the 128-byte swizzle from bit 61.
DESC_SW128 = 0x4000400000010000

RMAX = 8  # rows of a call at most
RANKS = 8
SLOTS = 2 * RANKS  # exchange slots of a row: the ranks' routed partials, then their shared partials
COLS = 64  # output columns of a CTA: the M of the C product
NT = 8  # the N of the C product: the rows, padded
KB = 64  # elements of K of one TMA box (128 bytes a row)
WARPS = 16
THREADS = 32 * WARPS
HW, MW = 12, 13  # the warp that stages h, the warp that issues the TMA loads and the MMAs
TMEM_COLS = 32
# Bytes of a CTA's line of aux: word t (8 bytes) holds row t's part of the sum of squares.
AUX_LINE = 128
B_W, B_H, B_C, B_W2, B_C0 = range(5)  # mbarriers: down tile 0, h, C done, down tile 1, C half 0
NBAR = 5
N_STAMPS = 16


def _pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _add(x, y):
    return x + y


def _unpack2(w: Int32):
    """The two BF16 of a 32-bit word as FP32: a BF16 is the high half of the FP32 of the same value."""
    return [ptx.bits_f32(w << 16), ptx.bits_f32(w & Int32(-65536))]


def _no_negative_zero(w: Int64) -> Int64:
    """``w`` with each of its four BF16 that is -0.0 replaced by +0.0, without a branch."""
    y = w ^ Int64(_NEG_ZEROS)  # a lane is zero where the BF16 was -0.0
    z = (((y & Int64(_LOW15)) + Int64(_LOW15)) | y | Int64(_LOW15)) ^ Int64(-1)
    lanes = ((z >> 15) & Int64(0x0001000100010001)) * Int64(0xFFFF)
    return w & (lanes ^ Int64(-1))


def _has_empty(w: Int64):
    """Whether either 32-bit half of ``w`` holds the empty pattern."""
    x = w ^ Int64(EMPTY64)
    return ((x & Int64(0xFFFFFFFF)) == Int64(0)) | (((x >> 32) & Int64(0xFFFFFFFF)) == Int64(0))


def aux_bytes(hidden: int = 6144) -> int:
    """Bytes of the kernel's local memory between calls: a 128-byte line per CTA, all zero at first."""
    return (hidden // COLS) * AUX_LINE


class GlmMoeTail:
    """One compiled variant: ``tokens`` rows (1-8), ``hidden`` columns (a multiple of 2048), shared-expert width
    ``shared`` (a multiple of 64, at most 256), ``h_words`` words of ``h_ready``.

    ``prof``: the CTAs store the GPU's globaltimer at their stages into ``stamps`` ([grid, N_STAMPS] int64; see
    the kernel for which column is which stage; column 15 holds the CTA's SM).
    """

    def __init__(
        self,
        tokens: int,
        *,
        hidden: int = 6144,
        shared: int = 256,
        h_words: int = 64,
        pdl: bool = True,
        prof: bool = False,
        min_blocks: int = 1,
        res_pf: bool = False,
        trig: int = 0,
        res_gpu: bool = False,
        res_skip: bool = False,
        compact_smem: bool = False,
        cols: int = COLS,
        mc_out: bool = True,
    ):
        assert 1 <= tokens <= RMAX and min_blocks >= 1
        assert cols >= COLS and cols % COLS == 0 and hidden % cols == 0
        assert shared % KB == 0 and 0 < shared <= 256 and h_words >= 1
        self.T, self.H, self.IS, self.M = tokens, hidden, shared, h_words
        self.COLS_CTA = int(cols)
        self.NC = self.COLS_CTA // COLS
        self.pdl, self.prof = bool(pdl), bool(prof)
        self.mc_out = bool(mc_out)
        # CTAs of this size an SM must hold by registers (the launch bound): 4 keeps a thread at 32 registers
        # where the register file is 64K, so a CTA fits beside a kernel that leaves 16K registers of an SM.
        self.min_blocks = int(min_blocks)
        # ``res_pf``: at its start the CTA moves its residual lines (one per row) into the L2, so that the load
        # behind the shared expert's hand-over does not wait for memory.
        self.res_pf = bool(res_pf)
        # ``trig``: where the CTA triggers its dependents: 0 at its start, 1 once its slots are staged, 2 once its
        # parts of the sums of squares are stored (later: what comes next streams its weights after the hand-overs).
        assert trig in (0, 1, 2)
        self.trig = int(trig)
        # ``res_gpu``: read the residual (stored by a kernel of this GPU) with a GPU-scope load,
        # not a system-scope one.
        self.res_gpu = bool(res_gpu)
        self.res_skip = bool(
            res_skip
        )  # (diagnostics only: the residual is neither loaded nor added)
        # ``compact_smem``: stage the down tile in two halves (16 KB) and alias the staged exchange slots over the
        # down + h buffers after the down MMA finishes, keeping SMEM ~21 KB (single-chunk cols=64 only).
        self.compact_smem = bool(compact_smem)
        assert not (self.compact_smem and self.NC > 1)
        self.G = hidden // self.COLS_CTA
        assert 1 <= self.G <= 128
        self.SD = shared // KB  # TMA boxes of the down tile
        self.SD_BUF = 2 if (self.compact_smem and self.SD > 2) else self.SD
        assert self.SD - self.SD_BUF <= self.SD_BUF
        self.SD_STAGE = self.NC * self.SD_BUF
        self.tmem_cols = 32
        while self.tmem_cols < self.NC * NT:
            self.tmem_cols *= 2
        self.til_d = (COLS, NT, KB)
        self.HPR = shared // 16  # 32-byte blocks of a row of h
        self.HB = tokens * self.HPR
        self.PB = tokens * SLOTS * (COLS // 16)  # 32-byte blocks per 64-col chunk of the slots
        assert self.PB <= THREADS and self.HB <= 32 * 8
        # Shared memory: the down tile, the B operand (h), the staged slots.
        self.O_AD = 0
        self.O_BH = self.SD_STAGE * COLS * KB * 2
        if self.compact_smem:
            self.O_ST = 0
            self.POOL = max(self.O_BH + NT * shared * 2, tokens * SLOTS * self.COLS_CTA * 2)
        else:
            self.O_ST = self.O_BH + NT * shared * 2
            st_rows = tokens if self.NC > 1 else RMAX
            self.POOL = self.O_ST + st_rows * SLOTS * self.COLS_CTA * 2
        self.smem_bytes = self.POOL + 1024 + 64

    # ------------------------------------------------------------------------------------------------------
    @cute.jit
    def __call__(
        self,
        h: cute.Pointer,
        h_ready: cute.Pointer,
        down_w: cute.Pointer,
        xch: cute.Pointer,
        residual: cute.Pointer,
        gamma: cute.Pointer,
        aux: cute.Pointer,
        norm_out: cute.Pointer,
        res_out: cute.Pointer,
        stamps: cute.Pointer,
        xch_mc: Int64,
        rank: Int32,
        tag: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        H, IS = self.H, self.IS
        op = tcgen05.MmaF16BF16Op(
            BF16,
            Float32,
            (COLS, NT, 16),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            OperandMajorMode.K,
            OperandMajorMode.K,
        )
        mma = cute.make_tiled_mma(op)
        cl_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id.shape,))
        g2s = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        ad_sl = sm100_utils.make_smem_layout_a(mma, self.til_d, BF16, self.SD_STAGE)
        dn_t = cute.make_tensor(
            cute.recast_ptr(down_w, dtype=BF16),
            cute.make_layout((H, IS, 1), stride=(IS, 1, H * IS)),
        )
        tma_d, tma_d_t = cute.nvgpu.make_tiled_tma_atom_A(
            g2s, dn_t, cute.slice_(ad_sl, (None, None, None, 0)), self.til_d, mma, cl_vmnk.shape
        )
        self.kernel(
            mma,
            tma_d,
            tma_d_t,
            ad_sl,
            h,
            h_ready,
            xch,
            residual,
            gamma,
            aux,
            norm_out,
            res_out,
            stamps,
            xch_mc,
            rank,
            tag,
            eps,
        ).launch(
            grid=(self.G, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=self.min_blocks,
        )

    # ------------------------------------------------------------------------------------------------------
    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        tma_d: cute.CopyAtom,
        mDn: cute.Tensor,
        ad_sl: cute.ComposedLayout,
        h: cute.Pointer,
        h_ready: cute.Pointer,
        xch: cute.Pointer,
        residual: cute.Pointer,
        gamma: cute.Pointer,
        aux: cute.Pointer,
        norm_out: cute.Pointer,
        res_out: cute.Pointer,
        stamps: cute.Pointer,
        xch_mc: Int64,
        rank: Int32,
        tag: Int32,
        eps: Float32,
    ):
        T, H, IS, G, SD, M, HPR, HB, PB, NC, COLS_CTA = (
            self.T,
            self.H,
            self.IS,
            self.G,
            self.SD,
            self.M,
            self.HPR,
            self.HB,
            self.PB,
            self.NC,
            self.COLS_CTA,
        )
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        @cute.struct
        class Sync:
            bars: cute.struct.MemRange[cutlass.Int64, NBAR]
            tmem_hold: cutlass.Int32

        smem = utils.SmemAllocator()
        sync = smem.allocate(Sync)
        pool = smem.allocate_tensor(
            element_type=cutlass.Int8, layout=cute.make_layout((self.POOL,)), byte_alignment=1024
        )
        pool_addr = Int32(pool.iterator.toint())
        bar = sync.bars.data_ptr()
        ad_addr = pool_addr + self.O_AD
        bh_addr = pool_addr + self.O_BH
        st_addr = pool_addr + self.O_ST
        col0 = bidx * COLS_CTA
        if cutlass.const_expr(self.res_pf):
            if tidx < T * NC:
                ptx.prefetch_l2(
                    residual.toint()
                    + (Int64(tidx // NC) * H + Int64(col0 + (tidx % NC) * COLS)) * 2
                )
        st = cute.make_tensor(
            cute.recast_ptr(stamps, dtype=cutlass.Int64),
            cute.make_layout((G, N_STAMPS), stride=(N_STAMPS, 1)),
        )
        if cutlass.const_expr(self.prof):
            if tidx == 0:
                st[bidx, 0] = ptx.globaltimer()
                st[bidx, 15] = Int64(cute.arch.smid())

        # The next kernel may start: what this one hands it is complete when this grid has ended.
        if cutlass.const_expr(self.trig == 0):
            cute.arch.griddepcontrol_launch_dependents()

        sAd = cute.make_tensor(
            cute.recast_ptr(pool.iterator + self.O_AD, ad_sl.inner, dtype=BF16), ad_sl.outer
        )
        thr = mma.get_slice(0)
        gD = cute.local_tile(mDn, cute.slice_(self.til_d, (None, 0, None)), (None, None, None))
        tDs, tDg = cpasync.tma_partition(
            tma_d,
            0,
            cute.make_layout(1),
            cute.group_modes(sAd, 0, 3),
            cute.group_modes(thr.partition_A(gD), 0, 3),
        )
        idesc = 0x00000490 | ((NT // 8) << 17) | ((COLS // 16) << 24)  # BF16 A and B, FP32 D, N, M
        d_ad = Int64((ad_addr >> 4) & 0x3FFF) | Int64(DESC_SW128 | (64 << 32))
        d_bh = Int64((bh_addr >> 4) & 0x3FFF) | Int64(DESC_SW128)

        # ---------------------------------------------------------------- the down tile, before anything else
        if warp == MW:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(bar + B_W, 1)
                cute.arch.mbarrier_init(bar + B_H, 32)
                cute.arch.mbarrier_init(bar + B_C, 1)
                if cutlass.const_expr(self.SD_BUF < SD):
                    cute.arch.mbarrier_init(bar + B_W2, 1)
                    cute.arch.mbarrier_init(bar + B_C0, 1)
            cute.arch.mbarrier_init_fence()
            cpasync.prefetch_descriptor(tma_d)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar + B_W, self.SD_STAGE * COLS * KB * 2)
            for c in cutlass.range_constexpr(NC):
                for s in cutlass.range_constexpr(self.SD_BUF):
                    cute.copy(
                        tma_d,
                        tDg[(None, bidx * NC + c, s, 0)],
                        tDs[(None, c * self.SD_BUF + s)],
                        tma_bar_ptr=bar + B_W,
                    )

        # This thread's block of the CTA's piece of the slots, and where it is staged.
        pt = tidx // (SLOTS * 4)
        ps = (tidx // 4) % SLOTS
        pq = tidx % 4
        polls = (tidx < PB) & (ps != RANKS + rank)
        src = xch.toint() + (Int64(pt * SLOTS + ps) * H + Int64(col0 + 16 * pq)) * 2
        dst = st_addr + (pt * SLOTS + ps) * (COLS_CTA * 2) + pq * 32
        # gamma of this lane's two columns per 64-col chunk, for the warps that store a row.
        g_w = [Int32(0) for _ in range(NC)]
        if warp < T:
            for c in cutlass.range_constexpr(NC):
                g_w[c] = ptx.ld_u32(gamma.toint() + Int64(col0 + c * COLS + 2 * lane) * 2)

        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS)
        tmem = utils.TmemAllocator(
            sync.tmem_hold, barrier_for_retrieve=tmem_bar, allocator_warp_id=MW
        )
        tmem.allocate(self.tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tm0 = Int32(tmem_ptr.toint())

        # ---------------------------------------------------------------- HW: h_ready, then h
        if warp == HW:
            for i in cutlass.range_constexpr((M + 31) // 32):
                if lane + 32 * i < M:
                    a_rdy = h_ready.toint() + Int64(lane + 32 * i) * 4
                    v = ptx.ld_acquire_u32(a_rdy)
                    while v != tag:
                        v = ptx.ld_acquire_u32(a_rdy)
            # (bar.warp.sync orders the lanes' acquires before every lane's loads of h)
            cute.arch.sync_warp()
            if cutlass.const_expr(self.prof):
                if lane == 0:
                    st[bidx, 2] = ptx.globaltimer()
            # h: 32 bytes are two 16-byte pieces of the K-major B operand (128-byte swizzle).
            if lane < HB:
                h_blk = []
                for it in cutlass.range_constexpr((HB + 31) // 32):
                    hidx = lane + it * 32
                    if hidx >= HB:
                        hidx = lane
                    h_blk.append(
                        ptx.ld_sys_v4u64(
                            h.toint() + Int64(hidx // HPR) * (IS * 2) + Int64(hidx % HPR) * 32
                        )
                    )
                for it in cutlass.range_constexpr(len(h_blk)):
                    hidx = lane + it * 32
                    if hidx < HB:
                        hn = hidx // HPR
                        hk = hidx % HPR  # elements 16 * hk ..
                        hd = bh_addr + (hk // 4) * (NT * 128) + hn * 128
                        hc = (hk % 4) * 2
                        ptx.st_shared_v2u64(hd + ((hc ^ (hn & 7)) * 16), h_blk[it][0], h_blk[it][1])
                        ptx.st_shared_v2u64(
                            hd + (((hc + 1) ^ (hn & 7)) * 16), h_blk[it][2], h_blk[it][3]
                        )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.mbarrier_arrive(bar + B_H)
            if cutlass.const_expr(self.prof):
                if lane == 0:
                    st[bidx, 3] = ptx.globaltimer()

        # ---------------------------------------------------------------- MW: C = down_tile @ h.T
        if warp == MW:
            cute.arch.mbarrier_wait(bar + B_W, 0)
            if cutlass.const_expr(self.prof):
                if lane == 0:
                    st[bidx, 1] = ptx.globaltimer()
            cute.arch.mbarrier_wait(bar + B_H, 0)
            with cute.arch.elect_one():
                for c in cutlass.range_constexpr(NC):
                    for s in cutlass.range_constexpr(self.SD_BUF):
                        for kb in cutlass.range_constexpr(KB // 16):
                            ptx.mma_bf16(
                                tm0 + c * NT,
                                d_ad + Int64(((c * self.SD_BUF + s) * COLS * 128 + kb * 32) // 16),
                                d_bh + Int64((s * NT * 128 + kb * 32) // 16),
                                Int32(idesc),
                                Int32(1 if s + kb > 0 else 0),
                            )
                if cutlass.const_expr(self.SD_BUF < SD):
                    tcgen05.commit(bar + B_C0)
                else:
                    tcgen05.commit(bar + B_C)
            if cutlass.const_expr(self.SD_BUF < SD):
                cute.arch.mbarrier_wait(bar + B_C0, 0)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar + B_W2, (SD - self.SD_BUF) * COLS * KB * 2
                    )
                for s in cutlass.range_constexpr(self.SD_BUF, SD):
                    cute.copy(
                        tma_d,
                        tDg[(None, bidx, s, 0)],
                        tDs[(None, s - self.SD_BUF)],
                        tma_bar_ptr=bar + B_W2,
                    )
                cute.arch.mbarrier_wait(bar + B_W2, 0)
                with cute.arch.elect_one():
                    for s in cutlass.range_constexpr(self.SD_BUF, SD):
                        for kb in cutlass.range_constexpr(KB // 16):
                            ptx.mma_bf16(
                                tm0,
                                d_ad + Int64(((s - self.SD_BUF) * COLS * 128 + kb * 32) // 16),
                                d_bh + Int64((s * NT * 128 + kb * 32) // 16),
                                Int32(idesc),
                                Int32(1),
                            )
                    tcgen05.commit(bar + B_C)

        # ---------------------------------------------------------------- warps 0-3: this rank's shared rows
        if warp < 4:
            # Lanes 0-15 hold columns 16 * warp + lane for the first TH rows, lanes 16-31 the same columns for
            # the other rows.
            TH = (T + 1) // 2
            NL = _pow2(TH)
            hsel = lane // 16
            mrow = warp * 16 + lane % 16
            cute.arch.mbarrier_wait(bar + B_C, 0)
            cute.arch.sync_warp()
            for c in cutlass.range_constexpr(NC):
                cv = ptx.tmem_ld_16x32bx2(tm0 + warp * (32 << 16) + c * NT, NL, TH)
                cute.arch.fence_view_async_tmem_load()
                bs = []
                for j in cutlass.range_constexpr(TH):
                    b0 = ptx.bf16_bits(cv[j])
                    z = b0 ^ Int32(0x8000)  # zero for a -0.0, which is stored as +0.0
                    bs.append(b0 & ((z | (Int32(0) - z)) >> 31))
                words = []
                for j in cutlass.range_constexpr(TH):
                    words.append(bs[j] | (ptx.shfl_xor1(bs[j]) << 16))
                for j in cutlass.range_constexpr(TH):
                    t = hsel * TH + j
                    if (lane % 2 == 0) & (t < T):
                        ptx.st_shared_u32(
                            st_addr
                            + (t * SLOTS + RANKS + rank) * (COLS_CTA * 2)
                            + (c * COLS + mrow) * 2,
                            words[j],
                        )
            cute.arch.barrier(barrier_id=2, number_of_threads=128)
            # 16-byte pieces to slot 8 + rank of every rank's exchange rows.
            if tidx < T * 8:
                ct = tidx // 8
                cp = tidx % 8
                for c in cutlass.range_constexpr(NC):
                    pc = ptx.ld_shared_volatile_v2u64(
                        st_addr
                        + (ct * SLOTS + RANKS + rank) * (COLS_CTA * 2)
                        + (c * COLS + 8 * cp) * 2
                    )
                    dst_mc = (
                        xch_mc
                        + (Int64(ct * SLOTS + RANKS + rank) * H + Int64(col0 + c * COLS + 8 * cp))
                        * 2
                    )
                    if cutlass.const_expr(self.mc_out):
                        ptx.multimem_st_v2u64(dst_mc, pc[0], pc[1])
                    else:
                        ptx.st_v2u64(dst_mc, pc[0], pc[1])
            if cutlass.const_expr(self.prof):
                if tidx == 0:
                    st[bidx, 4] = ptx.globaltimer()

        # ---------------------------------------------------------------- every thread: the slots
        # B_H: h_ready holds the tag, so the residual is complete and the tails of earlier calls have ended.
        # With compact_smem, O_ST aliases O_AD/O_BH so wait for B_C (down MMA done) before staging slots.
        if cutlass.const_expr(self.compact_smem):
            cute.arch.mbarrier_wait(bar + B_C, 0)
        else:
            cute.arch.mbarrier_wait(bar + B_H, 0)
        res_w = [Int32(0) for _ in range(NC)]
        if cutlass.const_expr(not self.res_skip):
            if warp < T:
                for c in cutlass.range_constexpr(NC):
                    r_addr = (
                        residual.toint() + (Int64(warp) * H + Int64(col0 + c * COLS + 2 * lane)) * 2
                    )
                    if cutlass.const_expr(self.res_gpu):
                        res_w[c] = ptx.ld_gpu_u32(r_addr)
                    else:
                        res_w[c] = ptx.ld_sys_u32(r_addr)
        if polls:
            for c in cutlass.range_constexpr(NC):
                src_c = src + Int64(c * COLS * 2)
                dst_c = dst + c * (COLS * 2)
                v0 = Int64(0)
                v1 = Int64(0)
                v2 = Int64(0)
                v3 = Int64(0)
                pending = Int32(1)
                while pending != 0:
                    w4 = ptx.ld_sys_v4u64(src_c)
                    v0 = w4[0]
                    v1 = w4[1]
                    v2 = w4[2]
                    v3 = w4[3]
                    bad = Int32(0)
                    if _has_empty(v0) | _has_empty(v1) | _has_empty(v2) | _has_empty(v3):
                        bad = Int32(1)
                    pending = bad
                ptx.st_shared_v2u64(dst_c, v0, v1)
                ptx.st_shared_v2u64(dst_c + 16, v2, v3)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.trig == 1):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.prof):
            if tidx == 0:
                st[bidx, 5] = ptx.globaltimer()

        # ---------------------------------------------------------------- warp t: row t
        s0 = [Float32(0.0) for _ in range(NC)]
        s1 = [Float32(0.0) for _ in range(NC)]
        part = Float32(0.0)
        if warp < T:
            row_base = st_addr + warp * (SLOTS * COLS_CTA * 2) + lane * 4
            sq_acc = Float32(0.0)
            for c in cutlass.range_constexpr(NC):
                row = row_base + c * (COLS * 2)
                first = _unpack2(ptx.ld_shared_volatile_u32(row))
                a0 = first[0]
                a1 = first[1]
                for s in cutlass.range_constexpr(1, SLOTS):
                    vals = _unpack2(ptx.ld_shared_volatile_u32(row + s * (COLS_CTA * 2)))
                    a0 = ptx.add_rn(a0, vals[0])
                    a1 = ptx.add_rn(a1, vals[1])
                if cutlass.const_expr(self.prof and c == 0):
                    if tidx == 0:
                        if a0 != Float32(1.2345e-38):
                            st[bidx, 12] = ptx.globaltimer()  # row 0's slots summed
                rv = _unpack2(res_w[c])
                sc0 = ptx.add_rn(a0, rv[0])
                sc1 = ptx.add_rn(a1, rv[1])
                s0[c] = sc0
                s1[c] = sc1
                if cutlass.const_expr(self.prof and c == 0):
                    if tidx == 0:
                        if sc0 != Float32(1.2345e-38):
                            st[bidx, 13] = ptx.globaltimer()  # the residual added
                sq_acc = sq_acc + (sc0 * sc0 + sc1 * sc1)
            part = cute.arch.warp_reduction(sq_acc, _add)
            if cutlass.const_expr(self.prof):
                if tidx == 0:
                    if part != Float32(1.2345e-38):
                        st[bidx, 14] = ptx.globaltimer()  # the warp's part
        if warp < RMAX:
            if lane == 0:
                ptx.st_u64(
                    aux.toint() + Int64(bidx) * AUX_LINE + Int64(warp) * 8,
                    (Int64(tag) << 32) | (Int64(ptx.f32_bits(part)) & Int64(0xFFFFFFFF)),
                )
        if cutlass.const_expr(self.trig == 2):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.prof):
            if tidx == 0:
                st[bidx, 9] = ptx.globaltimer()  # this CTA's part of row 0 stored
        if warp < T:
            # Every CTA's part of the row's sum of squares: ceil(G / 32) lines a lane, loaded again while one still
            # holds an earlier call's tag.
            NLN = (G + 31) // 32
            base = aux.toint() + Int64(warp) * 8
            q0 = Int64(0)
            q1 = Int64(0)
            q2 = Int64(0)
            q3 = Int64(0)
            ok_tag = Int64(tag) << 32
            pend = Int32(1)
            rounds = Int32(0)
            while pend != 0:
                rounds = rounds + Int32(1)
                bad = Int32(0)
                if cutlass.const_expr(G >= 32):
                    q0 = ptx.ld_gpu_u64(base + Int64(lane) * AUX_LINE)
                else:
                    q0 = ptx.ld_gpu_u64(base + Int64(lane) * AUX_LINE) if lane < G else ok_tag
                if cutlass.const_expr(NLN > 1):
                    if cutlass.const_expr(G >= 64):
                        q1 = ptx.ld_gpu_u64(base + Int64(lane + 32) * AUX_LINE)
                    else:
                        q1 = (
                            ptx.ld_gpu_u64(base + Int64(lane + 32) * AUX_LINE)
                            if lane + 32 < G
                            else ok_tag
                        )
                if cutlass.const_expr(NLN > 2):
                    if cutlass.const_expr(G >= 96):
                        q2 = ptx.ld_gpu_u64(base + Int64(lane + 64) * AUX_LINE)
                    else:
                        q2 = (
                            ptx.ld_gpu_u64(base + Int64(lane + 64) * AUX_LINE)
                            if lane + 64 < G
                            else ok_tag
                        )
                if cutlass.const_expr(NLN > 3):
                    if cutlass.const_expr(G >= 128):
                        q3 = ptx.ld_gpu_u64(base + Int64(lane + 96) * AUX_LINE)
                    else:
                        q3 = (
                            ptx.ld_gpu_u64(base + Int64(lane + 96) * AUX_LINE)
                            if lane + 96 < G
                            else ok_tag
                        )
                if Int32((q0 >> 32) & Int64(0xFFFFFFFF)) != tag:
                    bad = Int32(1)
                if cutlass.const_expr(NLN > 1):
                    if Int32((q1 >> 32) & Int64(0xFFFFFFFF)) != tag:
                        bad = Int32(1)
                if cutlass.const_expr(NLN > 2):
                    if Int32((q2 >> 32) & Int64(0xFFFFFFFF)) != tag:
                        bad = Int32(1)
                if cutlass.const_expr(NLN > 3):
                    if Int32((q3 >> 32) & Int64(0xFFFFFFFF)) != tag:
                        bad = Int32(1)
                pend = bad
            if cutlass.const_expr(self.prof):
                if tidx == 0:
                    st[bidx, 10] = Int64(
                        rounds
                    )  # poll rounds of lane 0 of warp 0 (a count, not a time)
                    st[bidx, 11] = ptx.globaltimer()  # lane 0 of warp 0 left its poll
            tot = ptx.bits_f32(Int32(q0 & Int64(0xFFFFFFFF)))
            if cutlass.const_expr(NLN > 1):
                tot = tot + ptx.bits_f32(Int32(q1 & Int64(0xFFFFFFFF)))
            if cutlass.const_expr(NLN > 2):
                tot = tot + ptx.bits_f32(Int32(q2 & Int64(0xFFFFFFFF)))
            if cutlass.const_expr(NLN > 3):
                tot = tot + ptx.bits_f32(Int32(q3 & Int64(0xFFFFFFFF)))
            # (a butterfly: every lane ends with the same sum)
            tot = cute.arch.warp_reduction(tot, _add)
            r = ptx.rsqrt(tot * Float32(1.0 / H) + eps)
            if cutlass.const_expr(self.prof):
                if tidx == 0:
                    st[bidx, 6] = ptx.globaltimer()
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            for c in cutlass.range_constexpr(NC):
                gv = _unpack2(g_w[c])
                o_off = (Int64(warp) * H + Int64(col0 + c * COLS + 2 * lane)) * 2
                ptx.st_u32(
                    norm_out.toint() + o_off,
                    ptx.bf16x2_bits(
                        ptx.mul_rn(ptx.mul_rn(s0[c], r), gv[0]),
                        ptx.mul_rn(ptx.mul_rn(s1[c], r), gv[1]),
                    ),
                )
                ptx.st_u32(res_out.toint() + o_off, ptx.bf16x2_bits(s0[c], s1[c]))
            if cutlass.const_expr(self.prof):
                if tidx == 0:
                    st[bidx, 7] = ptx.globaltimer()

        # ---------------------------------------------------------------- the empty pattern, then the exit
        cute.arch.sync_threads()
        if polls:
            for c in cutlass.range_constexpr(NC):
                ptx.st_v4u64(src + Int64(c * COLS * 2), Int64(EMPTY64))
        tmem.relinquish_alloc_permit()
        tmem.free(tmem_ptr)
        if cutlass.const_expr(self.prof):
            if tidx == 0:
                st[bidx, 8] = ptx.globaltimer()


GlmMoeTail.kernel.set_name_prefix(
    GlmMoeTail.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
