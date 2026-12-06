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
"""Weight-streaming swap-AB tcgen05 BF16 GEMM for decode row counts (CuTe DSL, SM100 family).

``y[r, n] = bf16(sum_k x[r, k] * w[n, k])`` for ``R <= n_mma`` token rows, with FP32
accumulation in TMEM and one BF16 rounding. The weight ``w [N, K]`` is the MMA's A operand
(128-row M tiles, K-major), the activation ``x [R, K]`` its B operand (``n_mma`` rows, the
instruction's N; rows ``>= R`` are TMA zero fill).

Geometry. The grid is ``(C, G)`` with thread block clusters of ``C`` CTAs along K: CTA
``(c, g)`` owns K chunks ``[c * NK // C, (c + 1) * NK // C)`` (64 columns each, one 128-byte
swizzle atom) of the M tiles ``[g * T, min(g * T + T, NM))``. Each CTA computes one FP32
partial per (tile, row, column) of its K slice; the ``C`` partials are added in rank order
``((0 + p_0) + p_1) + ...`` through distributed shared memory and rounded once to BF16.

With ``C = 8`` and ``K = 2048`` every CTA's K slice is 256 columns and each partial is one
16-step ``k16`` MMA chain in k order starting from zero: the per-warp chain and warp-order
sum of the attention tail's ``mma.sync`` o_proj, so its output is bit-identical to it.

Schedule (one CTA per SM; 6 warps):

* warp 5 (TMA): issues the weight chunks of this CTA into an ``S``-stage ring at entry,
  *before* ``griddepcontrol.wait`` (the weights are immutable, so they stream while the
  PDL predecessor still runs); after the wait it loads this CTA's activation slice (one
  barrier) and keeps the ring full as the MMAs free stages.
* warp 4 (MMA): per tile, one ``tcgen05.mma`` chain over the CTA's K chunks into the tile's
  TMEM accumulator (``n_mma`` columns), then ``tcgen05.commit`` on the tile's barrier.
* warps 0-3 (epilogue, one TMEM lane = one output column each): wait for every tile, load
  the accumulators (``tcgen05.ld 32x32b``) and either store BF16 directly (``C = 1``) or
  write FP32 partials over the (by then idle) weight ring; one cluster barrier; then all
  six warps reduce this CTA's share of the outputs over the cluster's partials and store
  them; one more cluster barrier keeps every partial alive until its readers are done.

``trigger`` sets when the kernel releases its own PDL dependents: ``"entry"``,
``"issued"`` (once every weight chunk is issued), ``"end"`` or ``"none"``.
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05

from . import ptx

TILE_M = 128
KC = 64  # K elements per chunk: one 128-byte swizzle atom per row
CHUNK_BYTES = TILE_M * KC * 2
EPI_WARPS = 4
MMA_WARP = 4
TMA_WARP = 5
NUM_THREADS = 192
L2_EVICT_FIRST = 0x12F0000000000000
TRACE_POINTS = 12
TRIGGERS = ("entry", "issued", "end", "none")


class StreamGemmKernel:
    """One compiled instance per (shape, schedule); see the module docstring."""

    def __init__(
        self,
        n: int,
        k: int,
        n_mma: int,
        cluster_k: int,
        tiles_per_cta: int,
        stages: int,
        ldy: int,
        use_pdl: bool = True,
        trigger: str = "issued",
        evict_first: bool = True,
        trace: bool = False,
        b_lsu: bool = True,
        l2_prefetch: bool = True,
        reduce: str = "push",
        b_ring: bool = False,
        batch_n: int = 0,
        ceil_split: bool = False,
        fp8_out: bool = False,
        tile_m: int = TILE_M,
    ):
        assert k % KC == 0 and n % 8 == 0 and ldy % 4 == 0
        assert n_mma % 8 == 0 and 8 <= n_mma <= 128
        assert trigger in TRIGGERS
        self.n, self.k = n, k
        self.nk = k // KC
        # tile_m 64 (FA): 64-row weight tiles on the M = 64 tcgen05 MMA, twice the CTAs of a 128-row tiling for a
        # short-N projection (fused_a: 41 tiles). Its accumulator holds 16 rows in lanes 0-15 of each warp's TMEM
        # sub-partition (row 16 w + l in lane 32 w + l); only the store epilogues (C = 1, partials) take it.
        assert tile_m in (64, TILE_M)
        self.tile_m = tile_m
        self.chunk_bytes = tile_m * KC * 2
        self.nm = (n + tile_m - 1) // tile_m
        self.C = cluster_k
        self.T = tiles_per_cta
        self.G = (self.nm + self.T - 1) // self.T
        assert self.nk >= self.C
        self.kc_max = (self.nk + self.C - 1) // self.C
        self.S = stages
        self.n_mma = n_mma
        self.ldy = ldy
        self.use_pdl = use_pdl
        self.trigger = trigger
        self.evict_first = evict_first
        self.trace = trace
        self.b_lsu = b_lsu
        self.l2_prefetch = l2_prefetch
        # b_ring: the activation enters per ring stage beside its weight chunk (loaded by the
        # epilogue warps with cp.async) instead of whole into SMEM, so a long-K projection
        # (o_proj, K = 16384) keeps a deep weight ring at any row count.
        self.b_ring = b_ring
        assert not b_ring or b_lsu
        self.b_stages = stages if b_ring else self.kc_max
        # ceil_split: CTA c of a cluster owns K chunks [c * ceil(NK / C), min(NK, (c + 1) * ceil(NK / C))) -- cuBLAS's
        # split-K partition of 64-wide K blocks -- instead of [c * NK // C, (c + 1) * NK // C). With the rank-order
        # FP32 sum and one BF16 rounding, a cluster of cuBLAS's split count S then reproduces its split-K GEMM bit for
        # bit.
        self.ceil_split = ceil_split
        # batch_n > 0: a batch of GEMMs (one per head) whose weights are stacked as [batch x batch_n, K]
        # rows; a CTA's tiles stay inside one head, whose activation / output start ``xhs`` / ``yhs``
        # elements past the previous head's (the MLA w_uk / w_uv BMMs).
        self.batch_n = batch_n
        # fp8_out (C = 1 only): besides the BF16 output, store e4m3(bf16(y)) at ``ws_addr`` + the same element offset
        # (one byte per element): the MLA absorbed-Q FP8 buffer, laid out like the BF16 fused Q.
        self.fp8_out = fp8_out
        assert not fp8_out or cluster_k == 1
        assert batch_n == 0 or (
            batch_n % TILE_M == 0 and (batch_n // TILE_M) % tiles_per_cta == 0 and b_lsu
        )
        # partials: no cluster and no reduction here; CTA (c, g) writes its FP32 partial of split c to a global
        # [C, rows, N] workspace and ``splitk_reduce`` (or the consumer) sums the splits in order and rounds once.
        # With cuBLAS's split count and ceil partition this is cuBLAS's split-K GEMM bit for bit, and with no
        # cluster every CTA is independent (no co-residency requirement, any number of splits).
        assert reduce in ("push", "pull", "partials")
        self.reduce = reduce if cluster_k > 1 else "none"
        assert tile_m == TILE_M or (self.reduce in ("none", "partials") and batch_n == 0)
        # push: owner CTA c of a tile receives rows r % C == c from every CTA of the cluster.
        self.own_max = (n_mma + cluster_k - 1) // cluster_k
        self.mbox_floats = (
            cluster_k * tiles_per_cta * self.own_max * TILE_M if self.reduce == "push" else 4
        )
        self.tmem_cols = 32
        while self.tmem_cols < self.T * n_mma:
            self.tmem_cols *= 2
        assert self.tmem_cols <= 512
        # The FP32 partials overwrite the weight ring once every MMA is done.
        self.red_bytes = self.T * n_mma * TILE_M * 4
        assert self.reduce != "pull" or self.red_bytes <= self.S * self.chunk_bytes

    def _setup(self):
        self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (self.tile_m, self.n_mma),
        )
        self.mma_tiler = (self.tile_m, self.n_mma, KC)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, BFloat16, self.S
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, BFloat16, self.b_stages
        )

    def smem_bytes(self) -> int:
        """Shared memory of the operand buffers (plus barriers), host-side estimate."""
        return (
            self.S * self.chunk_bytes
            + self.b_stages * self.n_mma * KC * 2
            + self.mbox_floats * 4
            + 2048
        )

    @cute.jit
    def run(
        self,
        w_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        y_addr: Int64,
        tr_addr: Int64,
        rows: Int32,
        ldx: Int32,
        xhs: Int32,
        yhs: Int32,
        ws_addr: Int64,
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
            accf: cute.struct.MemRange[cutlass.Int64, self.T]
            bfull: cute.struct.MemRange[cutlass.Int64, self.S if self.b_ring else 1]
            mbox_bar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding: cutlass.Int32
            mbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.mbox_floats], 16]
            sA: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(self.a_smem_layout_staged.outer)],
                1024,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(self.b_smem_layout_staged.outer)],
                1024,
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
            tr_addr,
            rows,
            x_ptr.toint(),
            ldx,
            w_ptr.toint(),
            xhs,
            yhs,
            ws_addr,
        ).launch(
            grid=[self.C, self.G, 1],
            block=[NUM_THREADS, 1, 1],
            cluster=[1 if self.reduce == "partials" else self.C, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _yoff(self, r, n_out, yhs):
        """Element offset of output (row ``r``, column ``n_out``); batched: column ``n_out`` of the
        stacked weight is column ``n_out % batch_n`` of head ``n_out // batch_n``."""
        if cutlass.const_expr(self.batch_n > 0):
            h = n_out // Int32(self.batch_n)
            return h * yhs + r * Int32(self.ldy) + (n_out - h * Int32(self.batch_n))
        else:
            return r * Int32(self.ldy) + n_out

    @cute.jit
    def _lane_row(self, tile, warp, tidx):
        """(output column, valid) of this epilogue thread's TMEM lane for M tile ``tile``: lane = row at M = 128;
        at M = 64 lanes 0-15 of each warp's sub-partition hold rows 16 w .. 16 w + 15."""
        if cutlass.const_expr(self.tile_m == TILE_M):
            return tile * Int32(TILE_M) + tidx, True
        else:
            lane = tidx - warp * Int32(32)
            return tile * Int32(self.tile_m) + warp * Int32(16) + lane, lane < Int32(16)

    def _stamp(self, tr_addr, crank, gidx, slot):
        if cutlass.const_expr(self.trace):
            cta = gidx * Int32(self.C) + crank
            ptx.st_global_u64(
                tr_addr + Int64(cta * Int32(TRACE_POINTS) + Int32(slot)) * Int64(8),
                ptx.globaltimer_u64(),
            )

    @cute.jit
    def _load_b(self, storage, x_addr, ldx, rows, kc0, nkc, tidx):
        """This CTA's activation slice into the B operand stages with ``cp.async`` (LSU path:
        it does not queue behind the weight stream's TMA requests): K-major, 128-byte swizzle
        (8-row atoms of 1024 bytes; 16-byte chunk ``c`` of row ``r`` at ``c ^ (r % 8)``), rows
        ``>= R`` zero-filled. All copies are in flight at once; the caller fences and
        arrives once they landed."""
        sb = Int32(storage.sB.data_ptr().toint())
        n_mma = self.n_mma
        pieces = nkc * Int32(n_mma * 8)
        p = tidx
        while p < pieces:
            j = p // Int32(n_mma * 8)
            rem = p - j * Int32(n_mma * 8)
            r = rem // Int32(8)
            c = rem - r * Int32(8)
            src_bytes = Int32(16)
            rr = r
            if r >= rows:
                src_bytes = Int32(0)
                rr = Int32(0)
            src = x_addr + Int64(rr * ldx + (kc0 + j) * Int32(KC) + c * Int32(8)) * Int64(2)
            r8 = r % Int32(8)
            dst = (
                sb
                + j * Int32(n_mma * KC * 2)
                + (r // Int32(8)) * Int32(1024)
                + r8 * Int32(128)
                + (c ^ r8) * Int32(16)
            )
            ptx.cp_async_cg_16(dst, src, src_bytes)
            p = p + Int32(EPI_WARPS * 32)
        ptx.cp_async_wait_all()

    @cute.jit
    def _produce_b_ring(self, storage, x_addr, ldx, rows, kc0, nkc, total, tidx, empty, bfull):
        """b_ring: the activation chunk of every ring stage, by the four epilogue warps with
        ``cp.async`` (K-major, 128-byte swizzle, as ``_load_b``), ``lag`` stages in flight. Stage
        ``wi`` reuses slot ``wi % S`` once the MMA of stage ``wi - S`` released it (the weight
        ring's ``empty`` barrier frees both operands); it is published on ``bfull[slot]`` after
        its copies landed and a proxy fence. Rows ``>= R`` are not loaded: an MMA column reads
        only its own row, and those columns are never stored."""
        S = self.S
        n_mma = self.n_mma
        lag = min(S - 1, 4)
        sb = Int32(storage.sB.data_ptr().toint())
        wi = Int32(0)
        while wi < total:
            ws = wi % Int32(S)
            if wi >= Int32(S):
                cute.arch.mbarrier_wait(empty + ws, ((wi // Int32(S)) - Int32(1)) & Int32(1))
            j = wi % nkc
            p = tidx
            while p < Int32(n_mma * 8):
                r = p // Int32(8)
                c = p - r * Int32(8)
                if r < rows:
                    src = x_addr + Int64(r * ldx + (kc0 + j) * Int32(KC) + c * Int32(8)) * Int64(2)
                    r8 = r % Int32(8)
                    dst = (
                        sb
                        + ws * Int32(n_mma * KC * 2)
                        + (r // Int32(8)) * Int32(1024)
                        + r8 * Int32(128)
                        + (c ^ r8) * Int32(16)
                    )
                    ptx.cp_async_cg_16(dst, src, Int32(16))
                p = p + Int32(EPI_WARPS * 32)
            ptx.cp_async_commit_group()
            if wi >= Int32(lag):
                ptx.cp_async_wait_group(lag)
                ptx.fence_proxy_async_shared()
                cute.arch.mbarrier_arrive(bfull + (wi - Int32(lag)) % Int32(S))
            wi = wi + Int32(1)
        ptx.cp_async_wait_all()
        ptx.fence_proxy_async_shared()
        w = cutlass.max(total - Int32(lag), Int32(0))
        while w < total:
            cute.arch.mbarrier_arrive(bfull + w % Int32(S))
            w = w + Int32(1)

    @cute.jit
    def _prefetch_rest(self, w_addr, t0, ntile, kc0, nkc, n_pre):
        """``cp.async.bulk.prefetch.L2`` of chunks ``[n_pre, ntile * nkc)``: per tile, one
        contiguous run of each weight row (lane ``l`` takes rows ``l, l + 32, ...``)."""
        lane = cute.arch.lane_idx()
        tt = Int32(0)
        while tt < ntile:
            a = cutlass.max(n_pre - tt * nkc, Int32(0))
            if a < nkc:
                row0 = (t0 + tt) * Int32(self.tile_m)
                nbytes = (nkc - a) * Int32(KC * 2)
                r = lane
                while r < Int32(self.tile_m):
                    if row0 + r < Int32(self.n):
                        ptx.prefetch_l2_bulk(
                            w_addr
                            + (Int64(row0 + r) * Int64(self.k) + Int64((kc0 + a) * Int32(KC)))
                            * Int64(2),
                            nbytes,
                        )
                    r = r + Int32(32)
            tt = tt + Int32(1)

    def _copy_w(self, tma_atom_w, tWg, tWs, tile, kchunk, stage, bar):
        if cutlass.const_expr(self.evict_first):
            cute.copy(
                tma_atom_w,
                tWg[(None, tile, kchunk)],
                tWs[(None, stage)],
                tma_bar_ptr=bar,
                cache_policy=Int64(L2_EVICT_FIRST),
            )
        else:
            cute.copy(tma_atom_w, tWg[(None, tile, kchunk)], tWs[(None, stage)], tma_bar_ptr=bar)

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
        tr_addr: Int64,
        rows: Int32,
        x_addr: Int64,
        ldx: Int32,
        w_addr: Int64,
        xhs: Int32,
        yhs: Int32,
        ws_addr: Int64,
    ):
        C = self.C
        S = self.S
        n_mma = self.n_mma
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        crank, gidx, _ = cute.arch.block_idx()
        crank = Int32(crank)
        gidx = Int32(gidx)

        if cutlass.const_expr(self.trigger == "entry"):
            cute.arch.griddepcontrol_launch_dependents()
        if tidx == 0:
            self._stamp(tr_addr, crank, gidx, 0)

        if cutlass.const_expr(self.ceil_split):
            kc0 = cutlass.min(crank * Int32(self.kc_max), Int32(self.nk))
            kc1 = cutlass.min(kc0 + Int32(self.kc_max), Int32(self.nk))
        else:
            kc0 = (crank * Int32(self.nk)) // Int32(C)
            kc1 = ((crank + Int32(1)) * Int32(self.nk)) // Int32(C)
        nkc = kc1 - kc0
        t0 = gidx * Int32(self.T)
        ntile = cutlass.min(Int32(self.T), Int32(self.nm) - t0)
        total = ntile * nkc
        xb = x_addr
        if cutlass.const_expr(self.batch_n > 0):
            xb = x_addr + Int64(((t0 * Int32(TILE_M)) // Int32(self.batch_n)) * xhs) * Int64(2)

        if warp == TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_w)
            cpasync.prefetch_descriptor(tma_atom_x)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        full = storage.full.data_ptr()
        empty = storage.empty.data_ptr()
        accf = storage.accf.data_ptr()
        bfull = storage.bfull.data_ptr()
        mbox_bar = storage.mbox_bar.data_ptr()

        if warp == MMA_WARP:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(full + s, 1)
                    cute.arch.mbarrier_init(empty + s, 1)
                for t in cutlass.range_constexpr(self.T):
                    cute.arch.mbarrier_init(accf + t, 1)
                if cutlass.const_expr(self.b_ring):
                    for s in cutlass.range_constexpr(S):
                        cute.arch.mbarrier_init(bfull + s, EPI_WARPS * 32)
                else:
                    cute.arch.mbarrier_init(bfull, EPI_WARPS * 32 if self.b_lsu else 1)
                if cutlass.const_expr(self.reduce == "push"):
                    cute.arch.mbarrier_init(mbox_bar, 1)
                    # Rows r % C == crank of every tile of this CTA, from all C CTAs.
                    own = (rows - crank + Int32(C - 1)) // Int32(C)
                    own = cutlass.max(own, Int32(0))
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbox_bar, own * ntile * Int32(C * TILE_M * 4)
                    )
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.reduce == "push"):
            # Peers push into this CTA's mailbox only after its barrier is initialized.
            ptx.cluster_arrive_relaxed()
        if warp == 0:
            cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.sync_threads()

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.T))
        tmem_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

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
            # Weight chunks before the dependency wait: immutable data only.
            wi = Int32(0)
            while wi < n_pre:
                wt = wi // nkc
                wj = wi - wt * nkc
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + wi, self.chunk_bytes)
                self._copy_w(tma_atom_w, tWg, tWs, t0 + wt, kc0 + wj, wi, full + wi)
                wi = wi + 1
            if cutlass.const_expr(self.l2_prefetch):
                # The chunks the ring cannot hold yet go to L2 now, so DRAM streams the whole
                # slice while the predecessor runs; their ring loads later hit L2.
                self._prefetch_rest(w_addr, t0, ntile, kc0, nkc, n_pre)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if cute.arch.lane_idx() == 0:
                self._stamp(tr_addr, crank, gidx, 1)
            if cutlass.const_expr(not self.b_lsu):
                # This CTA's activation slice (rows >= R are zero fill).
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bfull, nkc * Int32(n_mma * KC * 2))
                xj = Int32(0)
                while xj < nkc:
                    cute.copy(
                        tma_atom_x, tXg[(None, 0, kc0 + xj)], tXs[(None, xj)], tma_bar_ptr=bfull
                    )
                    xj = xj + 1
            # The rest of the weight stream, as the MMAs free ring stages.
            while wi < total:
                ws = wi % Int32(S)
                cute.arch.mbarrier_wait(empty + ws, ((wi // Int32(S)) - Int32(1)) & Int32(1))
                if cute.arch.lane_idx() == 0:
                    if wi == n_pre:
                        self._stamp(tr_addr, crank, gidx, 8)
                    if wi == total - Int32(1):
                        self._stamp(tr_addr, crank, gidx, 9)
                wt = wi // nkc
                wj = wi - wt * nkc
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + ws, self.chunk_bytes)
                self._copy_w(tma_atom_w, tWg, tWs, t0 + wt, kc0 + wj, ws, full + ws)
                wi = wi + 1
            if cutlass.const_expr(self.trigger == "issued"):
                cute.arch.griddepcontrol_launch_dependents()

        if warp == MMA_WARP:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            num_kphases = cute.size(tCrA, mode=[2])
            if cutlass.const_expr(not self.b_ring):
                cute.arch.mbarrier_wait(bfull, 0)
            if cute.arch.lane_idx() == 0:
                self._stamp(tr_addr, crank, gidx, 2)
            mi = Int32(0)
            mt = Int32(0)
            while mt < ntile:
                tCtAcc = tCtAcc_base[(None, None, None, mt)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                mj = Int32(0)
                while mj < nkc:
                    ms = mi % Int32(S)
                    cute.arch.mbarrier_wait(full + ms, (mi // Int32(S)) & Int32(1))
                    if cutlass.const_expr(self.b_ring):
                        cute.arch.mbarrier_wait(bfull + ms, (mi // Int32(S)) & Int32(1))
                        for kp in cutlass.range_constexpr(num_kphases):
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[(None, None, kp, ms)],
                                tCrB[(None, None, kp, ms)],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    else:
                        for kp in cutlass.range_constexpr(num_kphases):
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[(None, None, kp, ms)],
                                tCrB[(None, None, kp, mj)],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(empty + ms)
                    if cute.arch.lane_idx() == 0:
                        if mi == Int32(S - 1):
                            self._stamp(tr_addr, crank, gidx, 7)
                        if mi == Int32(S):
                            self._stamp(tr_addr, crank, gidx, 10)
                    mi = mi + 1
                    mj = mj + 1
                with cute.arch.elect_one():
                    tcgen05.commit(accf + mt)
                mt = mt + 1

        red = Int32(storage.sA.data_ptr().toint())
        if warp < EPI_WARPS:
            if cutlass.const_expr(self.use_pdl):
                # Activation reads and global writes follow the predecessor's completion.
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.b_ring):
                self._produce_b_ring(storage, xb, ldx, rows, kc0, nkc, total, tidx, empty, bfull)
            elif cutlass.const_expr(self.b_lsu):
                self._load_b(storage, xb, ldx, rows, kc0, nkc, tidx)
                ptx.fence_proxy_async_shared()
                cute.arch.mbarrier_arrive(bfull)
            et = Int32(0)
            while et < ntile:
                cute.arch.mbarrier_wait(accf + et, 0)
                et = et + 1
            ptx.tcgen05_fence_after()
            if tidx == 0:
                self._stamp(tr_addr, crank, gidx, 3)
            lane_off = (warp * Int32(32)) << 16
            if cutlass.const_expr(self.reduce == "pull"):
                ptx.fence_proxy_async_shared()
            if cutlass.const_expr(self.reduce == "push"):
                ptx.cluster_wait()
            et = Int32(0)
            while et < ntile:
                taddr = Int32(tCtAcc_base[(None, None, None, et)].iterator.toint()) + lane_off
                vals = ptx.tmem_ld_32x32b(taddr, n_mma)
                if cutlass.const_expr(C == 1):
                    n_out, live = self._lane_row(t0 + et, warp, tidx)
                    if live and n_out < Int32(self.n):
                        for r in cutlass.range_constexpr(n_mma):
                            if Int32(r) < rows:
                                ptx.st_global_u16(
                                    y_addr + Int64(self._yoff(Int32(r), n_out, yhs)) * Int64(2),
                                    ptx.bf16_bits(vals[r]),
                                )
                                if cutlass.const_expr(self.fp8_out):
                                    ptx.st_global_e4m3_of_bf16(
                                        ws_addr + Int64(self._yoff(Int32(r), n_out, yhs)), vals[r]
                                    )
                elif cutlass.const_expr(self.reduce == "push"):
                    # Row r goes to CTA r % C, slot [crank][tile][r // C][lane].
                    mb = Int32(storage.mbox.data_ptr().toint())
                    for r in cutlass.range_constexpr(n_mma):
                        if Int32(r) < rows:
                            owner = Int32(r % C)
                            slot = (
                                (crank * Int32(self.T) + et) * Int32(self.own_max) + Int32(r // C)
                            ) * Int32(TILE_M) + tidx
                            ptx.st_async_cluster_f32(
                                ptx.mapa_u32(mb + slot * Int32(4), owner),
                                vals[r],
                                ptx.mapa_u32(Int32(mbox_bar.toint()), owner),
                            )
                elif cutlass.const_expr(self.reduce == "partials"):
                    # partial[split][r][n] in the global workspace (coalesced over the lanes' columns)
                    n_out, live = self._lane_row(t0 + et, warp, tidx)
                    if live and n_out < Int32(self.n):
                        for r in cutlass.range_constexpr(n_mma):
                            if Int32(r) < rows:
                                ptx.st_global_f32(
                                    ws_addr
                                    + Int64((crank * rows + Int32(r)) * Int32(self.n) + n_out)
                                    * Int64(4),
                                    vals[r],
                                )
                else:
                    # partial[tt][r][lane], FP32, over the idle weight ring
                    base = red + (et * Int32(n_mma * TILE_M) + tidx) * Int32(4)
                    for r in cutlass.range_constexpr(n_mma):
                        ptx.sts_f32(base + Int32(r * TILE_M * 4), vals[r])
                et = et + 1
            ptx.tcgen05_fence_before()

        if cutlass.const_expr(self.reduce == "push"):
            if warp >= EPI_WARPS:
                ptx.cluster_wait()
            else:
                # Owner: rows r % C == crank of each tile, summed over the senders in rank order.
                cute.arch.mbarrier_wait(mbox_bar, 0)
                if tidx == 0:
                    self._stamp(tr_addr, crank, gidx, 4)
                mb = Int32(storage.mbox.data_ptr().toint())
                et = Int32(0)
                while et < ntile:
                    n_out = (t0 + et) * Int32(TILE_M) + tidx
                    i = Int32(0)
                    r = crank
                    while r < rows:
                        # Rank-order sum starting from rank 0's partial (not 0.0 + p0, which turns a -0.0 into +0.0).
                        acc = ptx.lds_f32(
                            mb
                            + (et * Int32(self.own_max) + i) * Int32(TILE_M * 4)
                            + tidx * Int32(4)
                        )
                        for c in cutlass.range_constexpr(1, C):
                            slot = ((Int32(c * self.T) + et) * Int32(self.own_max) + i) * Int32(
                                TILE_M
                            ) + tidx
                            acc = ptx.add_rn_f32(acc, ptx.lds_f32(mb + slot * Int32(4)))
                        if n_out < Int32(self.n):
                            ptx.st_global_u16(
                                y_addr + Int64(self._yoff(r, n_out, yhs)) * Int64(2),
                                ptx.bf16_bits(acc),
                            )
                        i = i + Int32(1)
                        r = r + Int32(C)
                    et = et + 1
                if tidx == 0:
                    self._stamp(tr_addr, crank, gidx, 6)
            if cutlass.const_expr(self.trigger == "end"):
                cute.arch.griddepcontrol_launch_dependents()
            cute.arch.sync_threads()
        elif cutlass.const_expr(self.reduce == "partials"):
            if cutlass.const_expr(self.trigger == "end"):
                cute.arch.griddepcontrol_launch_dependents()
            cute.arch.sync_threads()
        elif cutlass.const_expr(C > 1):
            ptx.cluster_arrive_release()
            ptx.cluster_wait_acquire()
            if tidx == 0:
                self._stamp(tr_addr, crank, gidx, 4)
            # This CTA's share of (tile, row, 4-column quad) tasks, summed over the cluster's
            # partials in rank order and rounded once.
            tasks = ntile * rows * Int32(TILE_M // 4)
            q0 = (crank * tasks) // Int32(C)
            q1 = ((crank + Int32(1)) * tasks) // Int32(C)
            q = q0 + tidx
            while q < q1:
                qtr = q // Int32(TILE_M // 4)
                quad = q - qtr * Int32(TILE_M // 4)
                qt = qtr // rows
                qr = qtr - qt * rows
                off = red + ((qt * Int32(n_mma) + qr) * Int32(TILE_M) + quad * Int32(4)) * Int32(4)
                v = ptx.ld_cluster_v4_f32_multi([ptx.mapa_u32(off, Int32(c)) for c in range(C)])
                acc = [v[e] for e in range(4)]
                for c in cutlass.range_constexpr(1, C):
                    for e in cutlass.range_constexpr(4):
                        acc[e] = ptx.add_rn_f32(acc[e], v[4 * c + e])
                q_n = (t0 + qt) * Int32(TILE_M) + quad * Int32(4)
                if q_n < Int32(self.n):
                    ptx.st_global_v2_u32(
                        y_addr + Int64(self._yoff(qr, q_n, yhs)) * Int64(2),
                        ptx.pack_bf16x2(acc[0], acc[1]),
                        ptx.pack_bf16x2(acc[2], acc[3]),
                    )
                q = q + Int32(NUM_THREADS)
            if tidx == 0:
                self._stamp(tr_addr, crank, gidx, 6)
            if cutlass.const_expr(self.trigger == "end"):
                cute.arch.griddepcontrol_launch_dependents()
            # Partials stay alive until every reader in the cluster is done.
            ptx.cluster_arrive_release()
            ptx.cluster_wait_acquire()
        else:
            if cutlass.const_expr(self.trigger == "end"):
                cute.arch.griddepcontrol_launch_dependents()
            cute.arch.sync_threads()
        if tidx == 0:
            self._stamp(tr_addr, crank, gidx, 5)
        if warp == 0:
            ptx.tcgen05_fence_after()
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)
