# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Persistent BF16 expert kernel for the BF16 edge layers (layers 0, 59 and 61), CuTe DSL, SM100 family.
# ruff: noqa: E501
"""``ntok`` 64 (MUSESPARK_OPEN_TOPK_EDGE40) builds N = 64 token columns for 33..64-row calls (columns are independent, so
every routed row keeps its bits); ntok 32 is the 1..32-row build unchanged. The FC1 image area is sized for 64 columns in
both builds.

One launch per BF16 edge MoE layer: in-kernel routing of the [T, 8] local ids, then every CTA claims work units from
ONE atomic queue (all FC1 units, slot-major, then all FC2 units) and streams their weights through a TMA ring into
tcgen05 kind::f16 MMAs (M = 128 weight rows, N = NTOK = 32 token columns, K = 16 per instruction, FP32 accumulator in
TMEM, K ascending within a unit).

Units. An FC1 tile (slot s, mt) is 128 rows x K 4096; with s1 > 1 it is split into s1 K-ranges (units), an FC2 tile
(s, mt2) into s2 K-ranges. A split unit stores its FP32 partial [128 x 32] to the workspace and bumps the tile's
monotone counter (release); the unit that completes the count (count % s == 0) sums the s partials in K-range order
(FP32, fixed order: deterministic, a reordered accumulation) and runs the tile's epilogue. s = 1: one accumulator
over the whole K (the served pair's accumulation order).

FC1 tile mt covers intermediate columns 64 mt .. 64 mt + 63: tile row 32 w + l is gate column 64 mt + 16 w + l (l < 16)
or up column 64 mt + 16 w + l - 16 (l >= 16) (pack_w13), so lane l < 16 of epilogue warp w finds its up value at lane
l + 16 (one shuffle). SwiGLU in FP32 (ex2.approx / rcp.approx), BF16 RN, written for all 32 tokens as the pre-swizzled
shared-memory image of FC2's B operand k-block mt (4 KB, 128-byte swizzle) into the workspace; then flag[s][mt] =
epoch (fence.proxy.async.global per writer, CTA barrier, fence.acq_rel.gpu, relaxed store). An FC2 unit's k-block kb:
weight box issued at once, B image bulk-copied after flag[s][kb] reads this launch's epoch (ld.acquire +
fence.proxy.async.global). Every FC1 unit is claimed before any FC2 unit by a running CTA that waits on nothing, so any
number of resident CTAs completes the launch (no grid barrier; split units only wait at the end of their own tile).
FC2 rows are stored unfinalized: out[(t * 8 + k) * 4096 + hidden] (BF16, RN), routed (t, k) only.
Epochs: per-CTA counters in the workspace (the pex scheme); claim counters in 3 sets by epoch % 3.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32

try:
    from . import ptx
except ImportError:  # run as a top-level module
    import ptx

HIDDEN = 4096
INTER = 4096
NTOK = 32
TOP_K = 8
WIN = 64
KT = 64  # K per ring stage (128 bytes of BF16: one 128-byte swizzle atom)
KB = HIDDEN // KT  # 64 k-blocks per tile (FC1 K = HIDDEN, FC2 K = INTER)
FC1_MT = 2 * INTER // 128  # 64
FC2_MT = HIDDEN // 128  # 32
A_BYTES = 128 * KT * 2
B_BYTES = NTOK * KT * 2
PART_BYTES = 128 * NTOK * 4
L2_EVICT_FIRST = 0x12F0000000000000

EPI_WARPS = 4
MMA_WARP = 4
TMA_WARP = 5
NUM_THREADS = 256
BAR_EPI = 1
CLAIM_RING = 8
CLAIM_CONSUMERS = 1 + EPI_WARPS
TMEM_COLS = 64

MAX_CTAS = 1024
WS_EPOCH = 0  # MAX_CTAS words
WS_CLAIM = 4096  # 3 words
WS_FLAG = 8192  # WIN * 128 words (FC1 tiles per slot: 64 at mr 128, 128 at mr 64)
WS_CNT1 = WS_FLAG + WIN * 128 * 4
WS_CNT2 = WS_CNT1 + WIN * 128 * 4
WS_IMG = 131072  # WIN * KB * (64-column) B bytes (32 MB)
NTOK_MAX = 64
WS_PART = WS_IMG + WIN * KB * (NTOK_MAX * KT * 2)
TRACE_WORDS = 64
TR_ENTRY, TR_WAITED, TR_ROUTED, TR_EXIT, TR_TILES, TR_SMID, TR_FIRST, TR_T0 = 0, 1, 2, 3, 4, 5, 6, 8
TR_MAX = TRACE_WORDS - TR_T0
LOG2E = 1.4426950408889634


def ws_bytes(s1, s2):
    part1 = WIN * FC1_MT * s1 * PART_BYTES if s1 > 1 else 0
    part2 = WIN * FC2_MT * s2 * PART_BYTES if s2 > 1 else 0
    return WS_PART + part1 + part2


class Bf16Pex:
    def __init__(
        self,
        num_ctas: int,
        num_stages: int = 10,
        acc_stages: int = 2,
        evict_first: int = 1,
        s1: int = 1,
        s2: int = 1,
        trace: int = 0,
        blk: int = 0,
        pf: int = 0,
        tail: int = 0,
        mr: int = 128,
        served: int = 0,
        early_trigger: int = 0,
        ntok: int = NTOK,
    ):
        assert num_ctas <= MAX_CTAS
        assert s1 in (1, 2, 4) and s2 in (1, 2, 4, 8)
        self.num_ctas = num_ctas
        self.num_stages = num_stages
        self.acc_stages = acc_stages
        self.evict_first = evict_first
        self.s1 = s1
        self.s2 = s2
        self.trace = trace
        # blk 1: weights pre-blocked + pre-swizzled ([E][mt][kb][128][64], 128-byte swizzle applied, pack_blocked), each
        # A stage one contiguous bulk copy; pf > 0: L2 prefetch pf blocks ahead within the unit.
        self.blk = blk
        self.pf = pf
        # tail T > 0 (needs s2 > 1): only the LAST min(T, 32 d) FC2 tiles of the queue are split into s2 K-range units (reordered
        # accumulation for those tiles' rows); every other tile is one full-K unit (the served accumulation, bitwise).
        self.tail = tail
        assert tail == 0 or s2 > 1
        assert pf == 0 or blk == 1
        self.part1 = WS_PART
        self.part2 = WS_PART + (WIN * FC1_MT * s1 * PART_BYTES if s1 > 1 else 0)
        # mr: weight rows per tile (MMA M). 64: half-size units (tail), TMEM D rows 16 per warp quadrant; no split units.
        assert mr in (64, 128) and (mr == 128 or (s1 == 1 and s2 == 1))
        self.mr = mr
        self.fc1_mt = 2 * INTER // mr
        self.fc2_mt = HIDDEN // mr
        self.a_bytes = mr * KT * 2
        self.rw = mr // 4  # accumulator rows per epilogue warp
        self.h2 = self.rw // 2  # gate lanes per warp (up at lane + h2)
        self.cpt = mr // 2  # intermediate columns per FC1 tile
        self.tpk = 64 // self.cpt  # FC1 tiles per FC2 k-block
        self.mma_tiler = (mr, ntok, KT)
        # served 1: the weights are the served stacks in TRTLLM-gen's shuffled BlockMajorK layout ([E, K/64, R, 64],
        # BF16TRTLLMGenFusedMoEMethod's row permutation), read in place by TMA; FC1 tile row 32 w + q is the up row of tile
        # column 16 w + 2 (q % 8) + q // 16 when q % 16 < 8, its gate row at lane q + 8; FC2 tile row 32 w + q is hidden
        # 32 w + 4 (q % 8) + q // 8.
        # The call's token count M (1..32) is a RUNTIME argument (m_rows): x is a TMA tensor of DYNAMIC shape [M, H] (TMA
        # zero-fills rows M..31), one compiled build for every M. Earlier per-M builds took M as a
        # static shape; a static extent-1 row mode (M = 1) gave a TMA atom that faults on its first copy
        # (cudaErrorIllegalInstruction 715, the in-server warmup crash); M 2..32 were fine.
        assert served in (0, 1) and (
            served == 0 or (blk == 0 and mr == 128 and s1 == 1 and s2 == 1)
        )
        self.served = served
        # early_trigger 1: griddepcontrol.launch_dependents right after the routing (every CTA), so the dependent grid's
        # CTAs launch onto SMs as this grid's CTAs retire (its prologue overlaps this grid's tail); the dependent's
        # griddepcontrol.wait still waits for this grid's completion and memory flush, so it is bitwise / order-safe.
        self.early_trigger = early_trigger
        # token columns per MMA (32: the 1..32-row build; 64: 33..64-row calls, the served path only, no split units)
        assert ntok in (32, 64) and (ntok == 32 or (served == 1 and s1 == 1 and s2 == 1))
        self.ntok = ntok
        self.b_bytes = ntok * KT * 2
        self.tmem_cols = acc_stages * ntok
        assert self.tmem_cols in (64, 128)

    def _setup(self):
        try:
            self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
                cutlass.BFloat16,
                tcgen05.OperandMajorMode.K,
                tcgen05.OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (self.mr, self.ntok),
            )
        except TypeError:
            self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
                cutlass.BFloat16,
                cutlass.BFloat16,
                tcgen05.OperandMajorMode.K,
                tcgen05.OperandMajorMode.K,
                Float32,
                tcgen05.CtaGroup.ONE,
                (self.mr, self.ntok),
            )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        self.a_sl = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, cutlass.BFloat16, self.num_stages
        )
        self.b_sl = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, cutlass.BFloat16, self.num_stages
        )

    @cute.jit
    def run(
        self,
        w13_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        ids_addr: Int64,
        out_addr: Int64,
        ws_addr: Int64,
        trace_addr: Int64,
        w13_addr: Int64,
        w2_addr: Int64,
        index_addr: Int64,
        m_rows: Int32,
        stream,
    ):
        self._setup()
        if cutlass.const_expr(self.served != 0):
            # BlockMajorK [E, K / 64, R, 64]: row r, k -> (k % 64) + 64 r + R * 64 (k // 64)
            w13 = cute.make_tensor(
                w13_ptr,
                cute.make_layout(
                    (2 * INTER, (64, HIDDEN // 64), WIN),
                    stride=(64, (1, 2 * INTER * 64), 2 * INTER * HIDDEN),
                ),
            )
            w2 = cute.make_tensor(
                w2_ptr,
                cute.make_layout(
                    (HIDDEN, (64, INTER // 64), WIN), stride=(64, (1, HIDDEN * 64), HIDDEN * INTER)
                ),
            )
        else:
            w13 = cute.make_tensor(
                w13_ptr, cute.make_ordered_layout((2 * INTER, HIDDEN, WIN), order=(1, 0, 2))
            )
            w2 = cute.make_tensor(
                w2_ptr, cute.make_ordered_layout((HIDDEN, INTER, WIN), order=(1, 0, 2))
            )
        xt = cute.make_tensor(x_ptr, cute.make_ordered_layout((m_rows, HIDDEN, 1), order=(1, 0, 2)))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), self.tiled_mma.thr_id)
        a_sl0 = cute.slice_(self.a_sl, (None, None, None, 0))
        b_sl0 = cute.slice_(self.b_sl, (None, None, None, 0))
        tma_a1, gA1 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, w13, a_sl0, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_a2, gA2 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, w2, a_sl0, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_b, gB = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, xt, b_sl0, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )

        @cute.struct
        class SharedStorage:
            ring_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.num_stages]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.acc_stages]
            cl_mbar: cute.struct.MemRange[cutlass.Int64, 2 * CLAIM_RING]
            claim_q: cute.struct.MemRange[cutlass.Int32, CLAIM_RING]
            tmem_holding: cutlass.Int32
            misc: cute.struct.MemRange[cutlass.Int32, 8]
            bitmap: cute.struct.MemRange[cutlass.Uint32, 2]
            ids: cute.struct.MemRange[cutlass.Int32, self.ntok * TOP_K]
            slot_expert: cute.struct.MemRange[cutlass.Int32, WIN]
            expert_slot: cute.struct.MemRange[cutlass.Int32, WIN]
            slot_mask: cute.struct.MemRange[cutlass.Uint32, WIN]
            slot_mask_hi: cute.struct.MemRange[cutlass.Uint32, WIN]
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(self.a_sl.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(self.b_sl.outer)], 1024
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            self.tiled_mma,
            tma_a1,
            gA1,
            tma_a2,
            gA2,
            tma_b,
            gB,
            self.cluster_layout_vmnk,
            self.a_sl,
            self.b_sl,
            ids_addr,
            out_addr,
            ws_addr,
            trace_addr,
            w13_addr,
            w2_addr,
            index_addr,
            m_rows,
        ).launch(
            grid=[self.num_ctas, 1, 1],
            block=[NUM_THREADS, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=True,
        )

    # ------------------------------------------------------------------
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB: cute.Tensor,
        cl_vmnk: cute.Layout,
        a_sl: cute.ComposedLayout,
        b_sl: cute.ComposedLayout,
        ids_addr: Int64,
        out_addr: Int64,
        ws_addr: Int64,
        trace_addr: Int64,
        w13_addr: Int64,
        w2_addr: Int64,
        index_addr: Int64,
        m_rows: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        cta, _, _ = cute.arch.block_idx()
        cta = Int32(cta)
        if cutlass.const_expr(self.trace != 0):
            if tidx == 0:
                self._stamp(trace_addr, cta, TR_ENTRY)
        if warp_idx == TMA_WARP:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_a1)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_a2)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_b)
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        ring = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ring_mbar.data_ptr(),
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.a_bytes + self.b_bytes,
            cta_layout_vmnk=cl_vmnk,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, EPI_WARPS),
            cta_layout_vmnk=cl_vmnk,
        )
        cl_mbar = storage.cl_mbar.data_ptr()
        if warp_idx == MMA_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(CLAIM_RING):
                    cute.arch.mbarrier_init(cl_mbar + i, 1)
                    cute.arch.mbarrier_init(cl_mbar + CLAIM_RING + i, CLAIM_CONSUMERS)
        cute.arch.mbarrier_init_fence()
        if warp_idx == 0:
            cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding)

        s_misc = storage.misc.get_tensor(cute.make_layout(8))
        s_bitmap = storage.bitmap.get_tensor(cute.make_layout(2))
        s_ids = storage.ids.get_tensor(cute.make_layout(self.ntok * TOP_K))
        s_slot_expert = storage.slot_expert.get_tensor(cute.make_layout(WIN))
        s_expert_slot = storage.expert_slot.get_tensor(cute.make_layout(WIN))
        s_slot_mask = storage.slot_mask.get_tensor(cute.make_layout(WIN))
        s_slot_mask_hi = storage.slot_mask_hi.get_tensor(cute.make_layout(WIN))
        if tidx < WIN:
            s_slot_mask[tidx] = Uint32(0)
            s_slot_mask_hi[tidx] = Uint32(0)
            s_expert_slot[tidx] = Int32(-1)
            s_slot_expert[tidx] = Int32(0)
        if tidx < 2:
            s_bitmap[tidx] = Uint32(0)
        # this grid's own workspace (written only by earlier launches of it, complete before our release)
        epoch = self._next_epoch(ws_addr, cta)
        cnt = ws_addr + Int64(WS_CLAIM) + Int64(epoch % Uint32(3)) * 4
        if (cta == 0) & (tidx == 0):
            nxt = epoch + Uint32(1)
            if nxt == Uint32(0):
                nxt = Uint32(1)
            ptx.st_relaxed_gpu_u32(
                ws_addr + Int64(WS_CLAIM) + Int64(nxt % Uint32(3)) * 4, Uint32(0)
            )
        cute.arch.sync_threads()
        if tidx == 0:
            ptx.st_relaxed_gpu_u32(ws_addr + Int64(WS_EPOCH) + Int64(cta) * 4, epoch)
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.trace != 0):
            if tidx == 0:
                self._stamp(trace_addr, cta, TR_WAITED)

        # -------- routing: [NTOK, 8] local ids -> sorted slots of the active local experts --------
        bm = Int32(storage.bitmap.data_ptr().toint())
        for rr in cutlass.range_constexpr(self.ntok * TOP_K // NUM_THREADS):
            si = tidx + rr * NUM_THREADS
            gid = Int32(-1)
            if si < m_rows * TOP_K:
                gid = Int32(ptx.ld_u32(ids_addr + Int64(si) * 4))
            lid = Int32(-1)
            if (gid >= 0) & (gid < WIN):
                lid = gid
                ptx.atom_or_shared_u32(bm + (gid // 32) * 4, Uint32(1) << Uint32(gid % 32))
            s_ids[si] = lid
            if index_addr != Int64(0):
                # the finalize's row map (pex call_ids contract): row t * 8 + k for a local slot, else -1
                if (cta == 0) & (si < m_rows * TOP_K):
                    rmap = Int32(-1)
                    if lid >= 0:
                        rmap = Int32(si)
                    ptx.st_u32(index_addr + Int64(si) * 4, Uint32(rmap))
        cute.arch.sync_threads()
        if tidx == 0:
            s_misc[0] = ptx.popc_u32(s_bitmap[0]) + ptx.popc_u32(s_bitmap[1])
        if tidx < WIN:
            e = tidx
            word = s_bitmap[e // 32]
            if ((word >> Uint32(e % 32)) & Uint32(1)) != Uint32(0):
                prefix = ptx.popc_u32(word & ((Uint32(1) << Uint32(e % 32)) - Uint32(1)))
                if e >= 32:
                    prefix = prefix + ptx.popc_u32(s_bitmap[0])
                s_slot_expert[prefix] = e
                s_expert_slot[e] = prefix
        cute.arch.sync_threads()
        for rr in cutlass.range_constexpr(self.ntok * TOP_K // NUM_THREADS):
            si = tidx + rr * NUM_THREADS
            lid2 = s_ids[si]
            if lid2 >= 0:
                sl = s_expert_slot[lid2]
                tok = si // TOP_K
                if cutlass.const_expr(rr * NUM_THREADS // TOP_K < 32):
                    ptx.atom_or_shared_u32(
                        Int32(storage.slot_mask.data_ptr().toint()) + sl * 4,
                        Uint32(1) << Uint32(tok),
                    )
                else:
                    ptx.atom_or_shared_u32(
                        Int32(storage.slot_mask_hi.data_ptr().toint()) + sl * 4,
                        Uint32(1) << Uint32(tok - 32),
                    )
        cute.arch.sync_threads()
        num_slots = s_misc[0]
        if cutlass.const_expr(self.early_trigger != 0):
            cute.arch.griddepcontrol_launch_dependents()
        total = self._total(num_slots)
        sq = Int32(storage.claim_q.data_ptr().toint())
        if cutlass.const_expr(self.trace != 0):
            if tidx == 0:
                self._stamp(trace_addr, cta, TR_ROUTED)
                ptx.st_u64(
                    trace_addr + (Int64(cta) * TRACE_WORDS + TR_SMID) * 8,
                    Int64(Int32(ptx.smid_u32())),
                )

        if warp_idx == TMA_WARP:
            self._producer(
                tiled_mma,
                tma_a1,
                mA1,
                tma_a2,
                mA2,
                tma_b,
                mB,
                cl_vmnk,
                a_sl,
                b_sl,
                storage,
                ring,
                s_slot_expert,
                num_slots,
                total,
                cnt,
                cl_mbar,
                sq,
                lane,
                ws_addr,
                epoch,
                w13_addr,
                w2_addr,
            )
        if warp_idx == MMA_WARP:
            self._mma(
                tiled_mma,
                storage,
                ring,
                acc_pipe,
                a_sl,
                b_sl,
                cl_mbar,
                sq,
                lane,
                num_slots,
                trace_addr,
                cta,
            )
        if warp_idx < EPI_WARPS:
            self._epilogue(
                tiled_mma,
                tidx,
                warp_idx,
                lane,
                storage,
                acc_pipe,
                s_slot_mask,
                s_slot_mask_hi,
                s_slot_expert,
                s_ids,
                s_misc,
                num_slots,
                cl_mbar,
                sq,
                out_addr,
                ws_addr,
                epoch,
                trace_addr,
                cta,
            )
            if cutlass.const_expr(self.early_trigger == 0):
                cute.arch.griddepcontrol_launch_dependents()
            ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
            if warp_idx == 0:
                tmem_ptr = cute.arch.retrieve_tmem_ptr(
                    Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
                )
                cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)

    # ------------------------------------------------------------------
    @cute.jit
    def _stamp(self, trace_addr, cta, word):
        ptx.st_u64(trace_addr + (Int64(cta) * TRACE_WORDS + word) * 8, ptx.globaltimer_u64())

    @cute.jit
    def _next_epoch(self, ws_addr, cta):
        e = ptx.ld_u32(ws_addr + Int64(WS_EPOCH) + Int64(cta) * 4) + Uint32(1)
        if e == Uint32(0):
            e = Uint32(1)
        return e

    @cute.jit
    def _nsplit(self, num_slots):
        """FC2 tiles split into s2 units: all (tail 0) or the last min(tail, 32 d)."""
        n2 = num_slots * self.fc2_mt
        if cutlass.const_expr(self.tail > 0):
            if n2 > self.tail:
                n2 = Int32(self.tail)
        return n2

    @cute.jit
    def _total(self, num_slots):
        ns = self._nsplit(num_slots)
        return num_slots * self.fc1_mt * self.s1 + (num_slots * self.fc2_mt - ns) + ns * self.s2

    @cute.jit
    def _decode(self, code, num_slots):
        """unit code -> (is_fc2, slot, mt, tile, ks, kb0, nkb)"""
        n1 = num_slots * self.fc1_mt * self.s1
        is_fc2 = Int32(0)
        tile = code // self.s1
        ks = code % self.s1
        slot = tile // self.fc1_mt
        mt = tile % self.fc1_mt
        nkb = Int32(KB // self.s1)
        if code >= n1:
            q = code - n1
            is_fc2 = Int32(1)
            nfull = num_slots * self.fc2_mt - self._nsplit(num_slots)
            if q < nfull:
                tile = q
                ks = Int32(0)
                nkb = Int32(KB)
            else:
                tile = nfull + (q - nfull) // self.s2
                ks = (q - nfull) % self.s2
                nkb = Int32(KB // self.s2)
            slot = tile // self.fc2_mt
            mt = tile % self.fc2_mt
        return is_fc2, slot, mt, tile, ks, ks * nkb, nkb

    @cute.jit
    def _kb_ready(self, flag0, slot, kb, epoch):
        """1 when every FC1 tile feeding FC2 k-block kb (tpk tiles) is published in this epoch."""
        ok = Int32(1)
        for q in cutlass.range_constexpr(self.tpk):
            if (
                ptx.ld_acquire_gpu_u32(flag0 + Int64(slot * self.fc1_mt + kb * self.tpk + q) * 4)
                != epoch
            ):
                ok = Int32(0)
        return ok

    @cute.jit
    def _claim(self, cnt, total, lane):
        p = Uint32(0)
        if lane == 0:
            p = ptx.atom_add_relaxed_gpu_u32(cnt, Uint32(1))
        p = Int32(ptx.shfl_idx0_u32(p))
        code = Int32(-1)
        if p < total:
            code = p
        return code

    @cute.jit
    def _claim_put(self, cl_mbar, sq, j, code, lane):
        e = j % CLAIM_RING
        ph = (j // CLAIM_RING) % 2
        cute.arch.mbarrier_wait(cl_mbar + CLAIM_RING + e, ph ^ 1)
        if lane == 0:
            ptx.sts_u32(sq + e * 4, Uint32(code))
            cute.arch.mbarrier_arrive(cl_mbar + e)

    @cute.jit
    def _claim_get(self, cl_mbar, sq, j, lane):
        e = j % CLAIM_RING
        ph = (j // CLAIM_RING) % 2
        cute.arch.mbarrier_wait(cl_mbar + e, ph)
        code = Int32(ptx.lds_u32(sq + e * 4))
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(cl_mbar + CLAIM_RING + e)
        return code

    # ------------------------------------------------------------------
    @cute.jit
    def _producer(
        self,
        tiled_mma,
        tma_a1,
        mA1,
        tma_a2,
        mA2,
        tma_b,
        mB,
        cl_vmnk,
        a_sl,
        b_sl,
        storage,
        ring,
        s_slot_expert,
        num_slots,
        total,
        cnt,
        cl_mbar,
        sq,
        lane,
        ws_addr,
        epoch,
        w13_addr,
        w2_addr,
    ):
        sA = storage.sA.get_tensor(a_sl.outer, swizzle=a_sl.inner)
        sB = storage.sB.get_tensor(b_sl.outer, swizzle=b_sl.inner)
        thr_mma = tiled_mma.get_slice(0)
        a_cta_layout = cute.make_layout(cute.slice_(cl_vmnk, (0, 0, None, 0)).shape)
        b_cta_layout = cute.make_layout(cute.slice_(cl_vmnk, (0, None, 0, 0)).shape)
        gA1 = cute.local_tile(mA1, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gA2 = cute.local_tile(mA2, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB = cute.local_tile(mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        tAsA, tAgA1 = cute.nvgpu.cpasync.tma_partition(
            tma_a1,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA1), 0, 3),
        )
        _, tAgA2 = cute.nvgpu.cpasync.tma_partition(
            tma_a2,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA2), 0, 3),
        )
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(
            tma_b,
            0,
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(thr_mma.partition_B(gB), 0, 3),
        )
        sb0 = Int32(storage.sB.data_ptr().toint())
        sa0 = Int32(storage.sA.data_ptr().toint())
        img0 = ws_addr + Int64(WS_IMG)
        flag0 = ws_addr + Int64(WS_FLAG)
        state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
        j = Int32(0)
        code = self._claim(cnt, total, lane)
        while code >= 0:
            self._claim_put(cl_mbar, sq, j, code, lane)
            is_fc2, slot, mt, tile, ks, kb0, nkb = self._decode(code, num_slots)
            expert = s_slot_expert[slot]
            wblk = w13_addr + (Int64(expert * self.fc1_mt + mt) * KB) * self.a_bytes
            if is_fc2 != 0:
                wblk = w2_addr + (Int64(expert * self.fc2_mt + mt) * KB) * self.a_bytes
            if cutlass.const_expr(self.pf > 0):
                if lane == 0:
                    npf = Int32(self.pf)
                    if npf > nkb:
                        npf = nkb
                    ptx.bulk_prefetch_l2(wblk + Int64(kb0) * self.a_bytes, npf * self.a_bytes)
            # FC2: one warp-wide round of the unit's flags (lane l: k-blocks kb0 + l, kb0 + 32 + l); k-blocks already
            # published are never polled again (one ld.acquire round trip per unit instead of one per k-block)
            rdy_lo = Uint32(0)
            rdy_hi = Uint32(0)
            if is_fc2 != 0:
                f_lo = Int32(0)
                f_hi = Int32(0)
                if lane < nkb:
                    f_lo = self._kb_ready(flag0, slot, kb0 + lane, epoch)
                if lane + 32 < nkb:
                    f_hi = self._kb_ready(flag0, slot, kb0 + 32 + lane, epoch)
                rdy_lo = ptx.ballot_u32(f_lo)
                rdy_hi = ptx.ballot_u32(f_hi)
            kb = kb0
            while kb < kb0 + nkb:
                if cutlass.const_expr(self.pf > 0):
                    if lane == 0:
                        if kb + self.pf < kb0 + nkb:
                            ptx.bulk_prefetch_l2(
                                wblk + Int64(kb + self.pf) * self.a_bytes, Int32(self.a_bytes)
                            )
                ring.producer_acquire(state)
                bar = ring.producer_get_barrier(state)
                if cutlass.const_expr(self.blk != 0):
                    if lane == 0:
                        ptx.bulk_g2s(
                            sa0 + state.index * self.a_bytes,
                            wblk + Int64(kb) * self.a_bytes,
                            Int32(self.a_bytes),
                            Int32(bar.toint()),
                        )
                    cute.arch.sync_warp()
                if is_fc2 != 0:
                    if cutlass.const_expr(self.blk != 0):
                        pass
                    elif cutlass.const_expr(self.evict_first != 0):
                        cute.copy(
                            tma_a2,
                            tAgA2[(None, mt, kb, expert)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=Int64(L2_EVICT_FIRST),
                        )
                    else:
                        cute.copy(
                            tma_a2,
                            tAgA2[(None, mt, kb, expert)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=bar,
                        )
                    if lane == 0:
                        i = kb - kb0
                        seen = (rdy_lo >> Uint32(i % 32)) & Uint32(1)
                        if i >= 32:
                            seen = (rdy_hi >> Uint32(i % 32)) & Uint32(1)
                        if seen == Uint32(0):
                            for q in cutlass.range_constexpr(self.tpk):
                                fa = flag0 + Int64(slot * self.fc1_mt + kb * self.tpk + q) * 4
                                while ptx.ld_acquire_gpu_u32(fa) != epoch:
                                    ptx.nanosleep(20)
                        ptx.fence_proxy_async_global()
                        ptx.bulk_g2s(
                            sb0 + state.index * self.b_bytes,
                            img0 + Int64(slot * KB + kb) * self.b_bytes,
                            Int32(self.b_bytes),
                            Int32(bar.toint()),
                        )
                    cute.arch.sync_warp()
                else:
                    if cutlass.const_expr(self.blk != 0):
                        pass
                    elif cutlass.const_expr(self.evict_first != 0):
                        cute.copy(
                            tma_a1,
                            tAgA1[(None, mt, kb, expert)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=Int64(L2_EVICT_FIRST),
                        )
                    else:
                        cute.copy(
                            tma_a1,
                            tAgA1[(None, mt, kb, expert)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=bar,
                        )
                    cute.copy(
                        tma_b, tBgB[(None, 0, kb, 0)], tBsB[(None, state.index)], tma_bar_ptr=bar
                    )
                state.advance()
                kb = kb + 1
            j = j + 1
            code = self._claim(cnt, total, lane)
        self._claim_put(cl_mbar, sq, j, Int32(-1), lane)
        ring.producer_tail(state)

    # ------------------------------------------------------------------
    @cute.jit
    def _mma(
        self,
        tiled_mma,
        storage,
        ring,
        acc_pipe,
        a_sl,
        b_sl,
        cl_mbar,
        sq,
        lane,
        num_slots,
        trace_addr,
        cta,
    ):
        sA = storage.sA.get_tensor(a_sl.outer, swizzle=a_sl.inner)
        sB = storage.sB.get_tensor(b_sl.outer, swizzle=b_sl.inner)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        tCtAcc_base = cute.make_tensor(acc_ptr, tCtAcc_fake.layout)
        num_kp = cute.size(tCrA, mode=[2])
        ring_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_stages
        )
        acc_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.acc_stages
        )
        j = Int32(0)
        code = self._claim_get(cl_mbar, sq, j, lane)
        while code >= 0:
            is_fc2, slot, mt, tile, ks, kb0, nkb = self._decode(code, num_slots)
            acc_pipe.producer_acquire(acc_state)
            tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
            kb = Int32(0)
            while kb < nkb:
                ring.consumer_wait(ring_state)
                if cutlass.const_expr(self.trace != 0):
                    if (j == 0) & (kb == 0) & (lane == 0):
                        self._stamp(trace_addr, cta, TR_FIRST)
                for kp in cutlass.range_constexpr(num_kp):
                    if cutlass.const_expr(kp == 0):
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        tCrA[(None, None, kp, ring_state.index)],
                        tCrB[(None, None, kp, ring_state.index)],
                        tCtAcc,
                    )
                ring.consumer_release(ring_state)
                ring_state.advance()
                kb = kb + 1
            acc_pipe.producer_commit(acc_state)
            acc_state.advance()
            j = j + 1
            code = self._claim_get(cl_mbar, sq, j, lane)
        acc_pipe.producer_tail(acc_state)

    # ------------------------------------------------------------------
    @cute.jit
    def _reduce(
        self, v, tidx, lane, warp_idx, s_misc, ws_addr, part_base, cnt_base, tile, ks, S: int
    ):
        """Split unit: store this unit's FP32 partial, count it; the unit completing the count sums all S partials in
        K-range order (FP32, fixed order). Returns 1 on the completing unit (v then holds the sum), else 0."""
        row = warp_idx * 32 + lane
        pb = (
            ws_addr + Int64(part_base) + Int64(tile * S) * PART_BYTES + Int64(row) * (self.ntok * 4)
        )
        own = pb + Int64(ks) * PART_BYTES
        for q in cutlass.range_constexpr(self.ntok // 4):
            ptx.st_v4_u32(
                own + q * 16,
                ptx.f32_bits(v[4 * q]),
                ptx.f32_bits(v[4 * q + 1]),
                ptx.f32_bits(v[4 * q + 2]),
                ptx.f32_bits(v[4 * q + 3]),
            )
        ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
        if tidx == 0:
            ptx.fence_acq_rel_gpu()
            old = ptx.atom_add_relaxed_gpu_u32(
                ws_addr + Int64(cnt_base) + Int64(tile) * 4, Uint32(1)
            )
            ptx.fence_acq_rel_gpu()
            s_misc[2] = Int32(old)
        ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
        last = Int32(0)
        if (Uint32(s_misc[2]) + Uint32(1)) % Uint32(S) == Uint32(0):
            last = Int32(1)
        if last != 0:
            acc = cute.make_rmem_tensor((self.ntok,), Float32)
            for t in cutlass.range_constexpr(self.ntok):
                acc[t] = Float32(0.0)
            for p in cutlass.range_constexpr(S):
                if ks == p:
                    for t in cutlass.range_constexpr(self.ntok):
                        if cutlass.const_expr(p == 0):
                            acc[t] = v[t]
                        else:
                            acc[t] = ptx.add_rn(acc[t], v[t])
                else:
                    src = pb + p * PART_BYTES
                    for q in cutlass.range_constexpr(self.ntok // 4):
                        w4 = ptx.ld_relaxed_sys_v4(src + q * 16)
                        for r in cutlass.range_constexpr(4):
                            if cutlass.const_expr(p == 0):
                                acc[4 * q + r] = ptx.f32_from_bits(w4[r])
                            else:
                                acc[4 * q + r] = ptx.add_rn(
                                    acc[4 * q + r], ptx.f32_from_bits(w4[r])
                                )
            for t in cutlass.range_constexpr(self.ntok):
                v[t] = acc[t]
        return last

    @cute.jit
    def _epilogue(
        self,
        tiled_mma,
        tidx,
        warp_idx,
        lane,
        storage,
        acc_pipe,
        s_slot_mask,
        s_slot_mask_hi,
        s_slot_expert,
        s_ids,
        s_misc,
        num_slots,
        cl_mbar,
        sq,
        out_addr,
        ws_addr,
        epoch,
        trace_addr,
        cta,
    ):
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        tCtAcc_base = cute.make_tensor(acc_ptr, tCtAcc_fake.layout)
        lane_off = (warp_idx * 32) << 16
        acc_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.acc_stages
        )
        row = warp_idx * self.rw + lane  # valid for lane < rw
        img0 = ws_addr + Int64(WS_IMG)
        flag0 = ws_addr + Int64(WS_FLAG)
        neg_l2e = Float32(-LOG2E)
        one = Float32(1.0)
        v = cute.make_rmem_tensor((self.ntok,), Float32)
        j = Int32(0)
        code = self._claim_get(cl_mbar, sq, j, lane)
        while code >= 0:
            is_fc2, slot, mt, tile, ks, kb0, nkb = self._decode(code, num_slots)
            acc_pipe.consumer_wait(acc_state)
            taddr = (
                Int32(tCtAcc_base[(None, None, None, acc_state.index)].iterator.toint()) + lane_off
            )
            vals = ptx.tmem_ld_32x32b_xn(taddr, self.ntok)
            for t in cutlass.range_constexpr(self.ntok):
                v[t] = vals[t]
            cute.arch.fence_view_async_tmem_load()
            with cute.arch.elect_one():
                acc_pipe.consumer_release(acc_state)
            acc_state.advance()
            if is_fc2 != 0:
                last = Int32(1)
                if cutlass.const_expr(self.s2 > 1):
                    if nkb < KB:
                        last = self._reduce(
                            v,
                            tidx,
                            lane,
                            warp_idx,
                            s_misc,
                            ws_addr,
                            self.part2,
                            WS_CNT2,
                            tile,
                            ks,
                            self.s2,
                        )
                if last != 0:
                    mask = s_slot_mask[slot]
                    mask_hi = s_slot_mask_hi[slot]
                    expert = s_slot_expert[slot]
                    hrow = Int64(mt * self.mr + row)
                    if cutlass.const_expr(self.served != 0):
                        hrow = Int64(mt * 128 + warp_idx * 32 + (lane % 8) * 4 + lane // 8)
                    for t in cutlass.range_constexpr(self.ntok):
                        mw = mask
                        tb = t
                        if cutlass.const_expr(t >= 32):
                            mw = mask_hi
                            tb = t - 32
                        if (((mw >> Uint32(tb)) & Uint32(1)) != Uint32(0)) & (lane < self.rw):
                            kk = Int32(0)
                            for k in cutlass.range_constexpr(TOP_K):
                                if s_ids[t * TOP_K + k] == expert:
                                    kk = Int32(k)
                            ptx.st_u16(
                                out_addr + (Int64(t * TOP_K + kk) * HIDDEN + hrow) * 2,
                                ptx.bf16_bits(v[t]),
                            )
            else:
                last = Int32(1)
                if cutlass.const_expr(self.s1 > 1):
                    last = self._reduce(
                        v,
                        tidx,
                        lane,
                        warp_idx,
                        s_misc,
                        ws_addr,
                        self.part1,
                        WS_CNT1,
                        tile,
                        ks,
                        self.s1,
                    )
                if last != 0:
                    ic = (
                        mt * self.cpt + warp_idx * self.h2 + lane
                    )  # intermediate column (lane < h2)
                    if cutlass.const_expr(self.served != 0):
                        ic = (
                            mt * 64 + warp_idx * 16 + 2 * (lane % 8) + lane // 16
                        )  # (lane % 16 < 8: the up lane)
                    c = ic % 64
                    img = img0 + Int64(slot * KB + ic // 64) * self.b_bytes
                    for t in cutlass.range_constexpr(self.ntok):
                        g = v[t]
                        u = cute.arch.shuffle_sync_down(v[t], self.h2)
                        if cutlass.const_expr(self.served != 0):
                            u = v[t]
                            g = cute.arch.shuffle_sync_down(v[t], 8)
                        sig = ptx.rcp_approx_ftz(
                            ptx.add_rn(ptx.ex2_approx(ptx.mul_rn(g, neg_l2e)), one)
                        )
                        h = ptx.mul_rn(u, ptx.mul_rn(g, sig))
                        wl = lane < self.h2
                        if cutlass.const_expr(self.served != 0):
                            wl = (lane % 16) < 8
                        if wl:
                            ptx.st_u16(
                                img + Int64(t * 128 + (((c // 8) ^ (t % 8)) * 16) + (c % 8) * 2),
                                ptx.bf16_bits(h),
                            )
                    ptx.fence_proxy_async_global()
                    ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
                    if tidx == 0:
                        ptx.fence_acq_rel_gpu()
                        ptx.st_relaxed_gpu_u32(flag0 + Int64(slot * self.fc1_mt + mt) * 4, epoch)
            if cutlass.const_expr(self.trace != 0):
                if tidx == 0:
                    if j < TR_MAX:
                        ptx.st_u64(
                            trace_addr + (Int64(cta) * TRACE_WORDS + TR_T0 + j) * 8,
                            ptx.globaltimer_u64() | (Int64(is_fc2) << Int64(62)),
                        )
            j = j + 1
            code = self._claim_get(cl_mbar, sq, j, lane)
        if cutlass.const_expr(self.trace != 0):
            if tidx == 0:
                self._stamp(trace_addr, cta, TR_EXIT)
                ptx.st_u64(trace_addr + (Int64(cta) * TRACE_WORDS + TR_TILES) * 8, Int64(j))
