# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight-streaming swap-AB tcgen05 BF16 GEMM for 33-96 token rows with split-K inside a cluster (DSMEM push
reduce) and per-stage TMA activation blocks.

``y[r, n] = bf16(sum_k x[r, k] * w[n, k])``. Grid ``(CK, NM)``, clusters of ``CK`` CTAs along K: CTA ``(c, t)`` owns
weight tile ``t`` (128 rows) and K chunks ``[c * NK // CK, (c + 1) * NK // CK)``. Ring stage = the CTA's weight chunk
(16 KB, TMA, evict-first) + the activation block of the same K chunk (``n_mma`` x 64, TMA, rows >= R zero-filled). The
first ring fill of weight chunks is issued before ``griddepcontrol.wait`` and the rest of the CTA's weight slice is
bulk-prefetched into L2 then, so DRAM streams the whole slice while the PDL predecessor finishes; activation blocks
follow the wait. Split-K reduce: row ``r``'s FP32 partials go to CTA ``r % CK`` of the cluster over DSMEM
(``st.async`` + mbarrier), which sums them in rank order and rounds once to BF16 (deterministic; no global round trip).
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05

from .stream_gemm import ptx

TILE_M = 128
KC = 64
EPI_WARPS = 4
MMA_WARP = 4
TMA_WARP = 5
NUM_THREADS = 192
L2_EVICT_FIRST = 0x12F0000000000000


class WsgCkKernel:
    def __init__(
        self,
        n: int,
        k: int,
        n_mma: int,
        ck: int,
        stages: int,
        ldy: int,
        use_pdl: bool = True,
        l2_prefetch: bool = True,
    ):
        assert (
            k % KC == 0 and n % 8 == 0 and n_mma % 16 == 0 and 16 <= n_mma <= 128 and 1 <= ck <= 8
        )
        self.n, self.k, self.n_mma, self.CK, self.S = n, k, n_mma, ck, stages
        self.nk = k // KC
        assert self.nk >= ck
        self.nm = (n + TILE_M - 1) // TILE_M
        self.ldy = ldy
        self.use_pdl = use_pdl
        self.l2_prefetch = l2_prefetch
        self.wbytes = TILE_M * KC * 2
        self.abytes = n_mma * KC * 2
        self.own_max = (n_mma + ck - 1) // ck
        self.mbox_floats = max(4, ck * self.own_max * TILE_M) if ck > 1 else 4
        self.tmem_cols = 32
        while self.tmem_cols < n_mma:
            self.tmem_cols *= 2

    @staticmethod
    def smem_bytes(n_mma, ck, stages):
        own_max = (n_mma + ck - 1) // ck
        return (
            stages * (TILE_M + n_mma) * KC * 2
            + (ck * own_max * TILE_M * 4 if ck > 1 else 16)
            + 2048
        )

    def _setup(self):
        self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (TILE_M, self.n_mma),
        )
        self.mma_tiler = (TILE_M, self.n_mma, KC)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, BFloat16, self.S
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, BFloat16, self.S
        )

    @cute.jit
    def run(
        self,
        w_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        y_addr: Int64,
        rows: Int32,
        ldx: Int32,
        stream,
    ):
        self._setup()
        mW = cute.make_tensor(w_ptr, cute.make_ordered_layout((self.n, self.k), order=(1, 0)))
        mX = cute.make_tensor(x_ptr, cute.make_layout((rows, self.k), stride=(ldx, 1)))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), self.tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_w, tma_w = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mW, a_smem_layout, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_atom_x, tma_x = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mX, b_smem_layout, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )

        @cute.struct
        class SharedStorage:
            full: cute.struct.MemRange[cutlass.Int64, self.S]
            empty: cute.struct.MemRange[cutlass.Int64, self.S]
            accf: cute.struct.MemRange[cutlass.Int64, 1]
            mbox_bar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding: cutlass.Int32
            mbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.mbox_floats], 16]
            sA: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(self.a_smem_layout_staged.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(self.b_smem_layout_staged.outer)], 1024
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            self.tiled_mma,
            tma_atom_w,
            tma_w,
            tma_atom_x,
            tma_x,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            y_addr,
            rows,
            w_ptr.toint(),
        ).launch(
            grid=[self.CK, self.nm, 1],
            block=[NUM_THREADS, 1, 1],
            cluster=[self.CK, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_w: cute.CopyAtom,
        mW: cute.Tensor,
        tma_atom_x: cute.CopyAtom,
        mX: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        y_addr: Int64,
        rows: Int32,
        w_addr: Int64,
    ):
        CK, S, n_mma = self.CK, self.S, self.n_mma
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        crank, tile, _ = cute.arch.block_idx()
        crank = Int32(crank)
        tile = Int32(tile)
        kc0 = (crank * Int32(self.nk)) // Int32(CK)
        kc1 = ((crank + Int32(1)) * Int32(self.nk)) // Int32(CK)
        total = kc1 - kc0

        if warp == TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_w)
            cpasync.prefetch_descriptor(tma_atom_x)
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        full = storage.full.data_ptr()
        empty = storage.empty.data_ptr()
        accf = storage.accf.data_ptr()
        mbox_bar = storage.mbox_bar.data_ptr()
        if warp == MMA_WARP:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(full + s, 1)
                    cute.arch.mbarrier_init(empty + s, 1)
                cute.arch.mbarrier_init(accf, 1)
                if cutlass.const_expr(CK > 1):
                    cute.arch.mbarrier_init(mbox_bar, 1)
                    own = cutlass.max((rows - crank + Int32(CK - 1)) // Int32(CK), Int32(0))
                    cute.arch.mbarrier_arrive_and_expect_tx(mbox_bar, own * Int32(CK * TILE_M * 4))
        cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding)
            cute.arch.relinquish_tmem_alloc_permit()
        if cutlass.const_expr(CK > 1):
            ptx.cluster_arrive_relaxed()
        cute.arch.sync_threads()

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

        if warp == TMA_WARP:
            thr_mma = tiled_mma.get_slice(0)
            gW = cute.local_tile(mW, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
            gX = cute.local_tile(mX, cute.slice_(self.mma_tiler, (0, None, None)), (None, None))
            tWs, tWg = cpasync.tma_partition(
                tma_atom_w,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(thr_mma.partition_A(gW), 0, 3),
            )
            tXs, tXg = cpasync.tma_partition(
                tma_atom_x,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(thr_mma.partition_B(gX), 0, 3),
            )
            n_pre = cutlass.min(Int32(S), total)
            wi = Int32(0)
            while wi < n_pre:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + wi, self.wbytes + self.abytes)
                cute.copy(
                    tma_atom_w,
                    tWg[(None, tile, kc0 + wi)],
                    tWs[(None, wi)],
                    tma_bar_ptr=full + wi,
                    cache_policy=Int64(L2_EVICT_FIRST),
                )
                wi = wi + 1
            if cutlass.const_expr(self.l2_prefetch):
                # The rest of this CTA's weight slice into L2 now: one bulk prefetch per weight row's remaining run.
                if n_pre < total:
                    lane = cute.arch.lane_idx()
                    nbytes = (total - n_pre) * Int32(KC * 2)
                    r = lane
                    while r < Int32(TILE_M):
                        row = tile * Int32(TILE_M) + r
                        if row < Int32(self.n):
                            ptx.prefetch_l2_bulk(
                                w_addr
                                + (Int64(row) * Int64(self.k) + Int64((kc0 + n_pre) * Int32(KC)))
                                * Int64(2),
                                nbytes,
                            )
                        r = r + Int32(32)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            xi = Int32(0)
            while xi < n_pre:
                cute.copy(
                    tma_atom_x, tXg[(None, 0, kc0 + xi)], tXs[(None, xi)], tma_bar_ptr=full + xi
                )
                xi = xi + 1
            while wi < total:
                ws = wi % Int32(S)
                cute.arch.mbarrier_wait(empty + ws, ((wi // Int32(S)) - Int32(1)) & Int32(1))
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + ws, self.wbytes + self.abytes)
                cute.copy(
                    tma_atom_w,
                    tWg[(None, tile, kc0 + wi)],
                    tWs[(None, ws)],
                    tma_bar_ptr=full + ws,
                    cache_policy=Int64(L2_EVICT_FIRST),
                )
                cute.copy(
                    tma_atom_x, tXg[(None, 0, kc0 + wi)], tXs[(None, ws)], tma_bar_ptr=full + ws
                )
                wi = wi + 1
            cute.arch.griddepcontrol_launch_dependents()

        if warp == MMA_WARP:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            num_kphases = cute.size(tCrA, mode=[2])
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            mi = Int32(0)
            while mi < total:
                ms = mi % Int32(S)
                cute.arch.mbarrier_wait(full + ms, (mi // Int32(S)) & Int32(1))
                for kp in cutlass.range_constexpr(num_kphases):
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        tCrA[(None, None, kp, ms)],
                        tCrB[(None, None, kp, ms)],
                        tCtAcc,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty + ms)
                mi = mi + 1
            with cute.arch.elect_one():
                tcgen05.commit(accf)

        if warp < EPI_WARPS:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            cute.arch.mbarrier_wait(accf, 0)
            ptx.tcgen05_fence_after()
            lane_off = (warp * Int32(32)) << 16
            taddr = Int32(tCtAcc.iterator.toint()) + lane_off
            vals = ptx.tmem_ld_32x32b(taddr, n_mma)
            n_out = tile * Int32(TILE_M) + tidx
            if cutlass.const_expr(CK == 1):
                if n_out < Int32(self.n):
                    for r in cutlass.range_constexpr(n_mma):
                        if Int32(r) < rows:
                            ptx.st_global_u16(
                                y_addr + Int64(Int32(r) * Int32(self.ldy) + n_out) * Int64(2),
                                ptx.bf16_bits(vals[r]),
                            )
            else:
                ptx.cluster_wait()
                mb = Int32(storage.mbox.data_ptr().toint())
                mbar = Int32(mbox_bar.toint())
                for r in cutlass.range_constexpr(n_mma):
                    if Int32(r) < rows:
                        owner = Int32(r % CK)
                        slot = (crank * Int32(self.own_max) + Int32(r // CK)) * Int32(TILE_M) + tidx
                        ptx.st_async_cluster_f32(
                            ptx.mapa_u32(mb + slot * Int32(4), owner),
                            vals[r],
                            ptx.mapa_u32(mbar, owner),
                        )
                cute.arch.mbarrier_wait(mbox_bar, 0)
                if n_out < Int32(self.n):
                    i = Int32(0)
                    r = crank
                    while r < rows:
                        acc = ptx.lds_f32(mb + (i * Int32(TILE_M) + tidx) * Int32(4))
                        for c in cutlass.range_constexpr(1, CK):
                            acc = ptx.add_rn_f32(
                                acc,
                                ptx.lds_f32(
                                    mb
                                    + ((Int32(c * self.own_max) + i) * Int32(TILE_M) + tidx)
                                    * Int32(4)
                                ),
                            )
                        ptx.st_global_u16(
                            y_addr + Int64(r * Int32(self.ldy) + n_out) * Int64(2),
                            ptx.bf16_bits(acc),
                        )
                        i = i + Int32(1)
                        r = r + Int32(CK)
            ptx.tcgen05_fence_before()
        elif cutlass.const_expr(CK > 1):
            ptx.cluster_wait()

        if cutlass.const_expr(CK > 1):
            # Mailboxes stay alive until every push has landed and been read.
            ptx.cluster_arrive_release()
            ptx.cluster_wait_acquire()
        else:
            cute.arch.sync_threads()
        if warp == 0:
            ptx.tcgen05_fence_after()
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)
