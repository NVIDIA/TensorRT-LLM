# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sliding-window DFlash verify attention on tcgen05 (CuTe DSL): ``SwaTcDecodeKernel``.

The call it serves is the trtllm-gen decode FMHA call of a sliding-window layer's verify step
(``FlashInferTrtllmGenFmha.run_generation``): ``B`` requests x 8 query rows (one accepted token and 7 drafts), 128
query heads over 16 KV heads, head dim 64, the E4M3 Q of the generation preprocess, one E4M3 pool
``[blocks, 16, 32, 64]`` read through separate K and V page ids (``block_tables [B, 2, pages]``), a 2,048-key window
(``window_left`` 2,047), fp32 device scales, BF16 output.

Work: one CTA per (request, pair of KV heads) item, the item's whole window (no page split, no partials, no combine),
the output (times ``bmm2_scale``) written by the epilogue. Grid ``(B, 8)``; small enough that two CTAs share an SM
(``min_blocks_per_mp=2``): 192 threads -- one softmax warpgroup (thread = TMEM lane = query row of the pair), one MMA
warp, one TMA warp; TMEM 2 x 64 (S / P, double-buffered) + 128 (O) = 256 columns, relinquished right after the
allocation so the SM's second CTA can allocate its own; shared memory: a ring of ``STAGES`` (8) pages of K and V
(8 KB each) and the 16 KB Q' (~83 KB).

Per item (the dep8 split-KV kernel's per-tile machinery, ``ops/attention/multi_request_split_kv_kernel``): TMA boxes of
the paged E4M3 K / V (2 KB per K head-page, 4 KB per V pair-page; L2 evict-first; an id past the request's pages reads
as zeros); Q' block-diagonal over the pair (row = head x 64 + token x 8 + query head, the other head's half zero), so
one M=128 tcgen05 MMA scores both heads of a 64-key tile (two pages); S in TMEM, the softmax rows' P rounded to E4M3
into the S buffer, P.V reads P from TMEM (``OperandSource.TMEM``). MMA warp order: QK(0), QK(1), then per tile t:
P.V(t) after P(t), QK(t + 2) into t's buffer. Barriers: kv_full / kv_empty per ring stage, s_full / p_full per S
buffer, o_done per tile parity (two P.V can be in flight when the epilogue waits: one barrier's parity could match a
phase two tiles back), q_full.

Masking: row ``t`` of request ``b`` (position ``qpos = L_b - 8 + t``, ``L_b = seq_lens[b]`` with the step's rows)
attends keys ``qpos - 2047 .. qpos``; scores outside are replaced by -inf (a select: K bytes there never reach the
result). The pages read are ``[max(L_b - 8 - 2047, 0) // 32, ceil(L_b / 32))``, those the trtllm-gen kernel reads; as
there, the masked rows of the first page are multiplied by P = 0 (``TRTLLM_FP8_GEN_SCRUB_WINDOW_START`` scrubs their
non-finite V bytes for both kernels), and the V rows at or past ``L_b`` of the last page are zeroed in shared memory
before the P.V (any bytes there, finite or not, never reach the result). A row with no key in its window (``L_b <
8``: CUDA-graph padding) writes zeros.

Numerics (accuracy-gated, not bitwise the trtllm-gen kernel): S and P.V accumulate in fp32 (tcgen05); P = 2^(s x
scale x log2 e - m + 8) rounded to E4M3 (RN, satfinite) against the running row maximum m, raised whenever it grows
(the rescale of O by 2^(m_old - m_new) before P.V(t) adds P(t), after P.V(t - 1)): the largest P is exactly 2^8; the
denominator sums the unrounded fp32 P; output O / l x ``bmm2_scale`` in BF16. Deterministic (fixed order, no atomics).
Measured on GB300: relative L2 error against an fp64
attention of the same E4M3 bytes at 22, 24, 28, 30, 32 requests of 20k-key contexts 2.5914 / 2.6084 / 2.6129 /
2.5914 / 2.6115 e-2 against the trtllm-gen kernel's 2.5931 / 2.6090 / 2.6165 / 2.5945 / 2.6131 e-2.

PDL memory-order record (``enable_pdl``): before ``griddepcontrol.wait`` the kernel reads only ``seq_lens`` (every
warp, the item's page range), the TMA descriptors and its own shared memory; the block table, every page (the loader
warp), Q, ``bmm1_scale`` and ``bmm2_scale`` (the softmax warps) are read after the wait, and the output is written
after it. ``seq_lens`` is the step's metadata, final before the layer's preprocess runs (the contract of
``multi_request_split_kv``). Every CTA's softmax warps wait, so the grid cannot complete before its predecessor. The
kernel does not trigger its dependents early.
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.cute.typing import Float32, Int32

from ...ops.attention.full_attention_split_kv_kernel import (
    BF16,
    EVICT_FIRST_POLICY,
    F8,
    HKV,
    PAGE,
    ROWS,
    D,
    G,
    _ab_layout,
    _fence_after,
    _fence_before,
    _private_mma,
    fmax3,
    pack_e4m3x4,
    rcp_approx,
)

LOG2E = 1.4426950408889634
#: Keys of the sliding window (``window_left`` + 1), KV heads per rank, query rows per request.
WINDOW = 2048
KV_HEADS = 16
MAX_ROWS = 8
HEAD_DIM = D
#: Pages per 64-key tile, keys per tile, pages in the shared-memory ring.
PPT = 2
TILE = PAGE * PPT
STAGES = 8
#: P = 2^(s x scale - m + P_PRE_LOG2) (the largest P is 2^8, exact in E4M3); the running maximum is raised when it
#: grows by more than RESCALE_LOG2 (log2 units).
P_PRE_LOG2 = 8.0
RESCALE_LOG2 = 0.0
REGS_SOFTMAX = 160
REGS_OTHER = 64


class SwaTcDecodeKernel:
    def __init__(
        self, enable_pdl: bool, kv_heads: int = KV_HEADS, window: int = WINDOW, stages: int = STAGES
    ):
        assert stages % PPT == 0
        self.enable_pdl = enable_pdl
        self.kv_heads = kv_heads
        self.pairs = kv_heads // HKV
        self.hq = kv_heads * G
        self.window = window
        self.stages = stages
        self.mma_warp = 4
        self.load_warp = 5
        self.threads = 32 * 6
        self.tmem_warps = 5
        self.tmem_cols = 256

    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        pool_ptr: cute.Pointer,
        table_ptr: cute.Pointer,
        seq_lens_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        scale_ptr: cute.Pointer,
        bmm2_ptr: cute.Pointer,
        num_requests: Int32,
        num_blocks: Int32,
        table_width: Int32,
        table_stride_b: Int32,
        table_stride_kv: Int32,
        stream,
    ):
        NKV = self.kv_heads
        rows = MAX_ROWS
        q = cute.make_tensor(
            q_ptr, cute.make_layout((num_requests * rows, self.hq * D), stride=(self.hq * D, 1))
        )
        out = cute.make_tensor(
            out_ptr, cute.make_layout((num_requests * rows, self.hq * D), stride=(self.hq * D, 1))
        )
        pool = cute.make_tensor(
            pool_ptr,
            cute.make_layout((num_blocks, NKV, PAGE, D), stride=(NKV * PAGE * D, PAGE * D, D, 1)),
        )
        table = cute.make_tensor(
            table_ptr,
            cute.make_layout(
                (num_requests, 2, table_width), stride=(table_stride_b, table_stride_kv, 1)
            ),
        )
        seq_lens = cute.make_tensor(seq_lens_ptr, cute.make_layout(num_requests))
        scale = cute.make_tensor(scale_ptr, cute.make_layout(1))
        bmm2 = cute.make_tensor(bmm2_ptr, cute.make_layout(1))

        one = tcgen05.CtaGroup.ONE
        K = OperandMajorMode.K
        MN = OperandMajorMode.MN
        qk_mma = sm100_utils.make_trivial_tiled_mma(F8, F8, K, K, Float32, one, (128, PAGE))
        qk_mma_tile = sm100_utils.make_trivial_tiled_mma(F8, F8, K, K, Float32, one, (128, TILE))
        pv_mma = sm100_utils.make_trivial_tiled_mma(
            F8, F8, K, MN, Float32, one, (128, ROWS), tcgen05.OperandSource.TMEM
        )
        qk_tiler = (128, PAGE, ROWS)
        pv_tiler = (128, ROWS, PAGE)
        kinds = sm100_utils.SmemLayoutAtomKind
        sQ_layout = _ab_layout(qk_mma, qk_tiler, "A", kinds.K_SW64, 1)
        box_tiler = (128, PAGE, D)
        sK_layout = _ab_layout(
            qk_mma_tile, (128, TILE, ROWS), "B", kinds.K_SW64, self.stages // PPT
        )
        sKb_layout = _ab_layout(qk_mma, box_tiler, "B", kinds.K_SW64, HKV * self.stages)
        sV_layout = _ab_layout(pv_mma, pv_tiler, "B", kinds.MN_SW64, self.stages)
        p_layout = sm100_utils.make_smem_layout_a(pv_mma, pv_tiler, F8, 1)

        mV = cute.make_tensor(
            pool.iterator,
            cute.make_layout(
                ((D, HKV), PAGE, self.pairs * num_blocks), stride=((1, PAGE * D), D, HKV * PAGE * D)
            ),
        )
        mKb = cute.make_tensor(
            pool.iterator, cute.make_layout((PAGE, D, NKV * num_blocks), stride=(D, 1, PAGE * D))
        )
        tma_op = cpasync.CopyBulkTensorTileG2SOp(one)
        sV_one = cute.select(sV_layout, mode=[0, 1, 2])
        assert cute.cosize(sKb_layout) == cute.cosize(sK_layout)
        sKb_one = cute.select(sKb_layout, mode=[0, 1, 2])
        tma_atom_k, tma_k = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mKb, sKb_one, box_tiler, qk_mma, (1, 1, 1)
        )
        k_bytes = HKV * cute.size_in_bytes(F8, sKb_one)
        tma_atom_v, tma_v = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mV, sV_one, pv_tiler, pv_mma, (1, 1, 1)
        )
        self.page_bytes = k_bytes + cute.size_in_bytes(F8, sV_one)
        stages = self.stages

        @cute.struct
        class SharedStorage:
            kv_full: cute.struct.MemRange[cutlass.Int64, stages]
            kv_empty: cute.struct.MemRange[cutlass.Int64, stages]
            s_full: cute.struct.MemRange[cutlass.Int64, 2]
            p_full: cute.struct.MemRange[cutlass.Int64, 2]
            o_done: cute.struct.MemRange[cutlass.Int64, 2]
            q_full: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding_buf: Int32
            sQ: cute.struct.Align[cute.struct.MemRange[F8, cute.cosize(sQ_layout)], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[F8, cute.cosize(sK_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[F8, cute.cosize(sV_layout)], 1024]

        self.shared_storage = SharedStorage
        self.kernel(
            qk_mma_tile,
            qk_mma,
            pv_mma,
            tma_atom_k,
            tma_k,
            tma_atom_v,
            tma_v,
            q,
            out,
            table,
            seq_lens,
            scale,
            bmm2,
            sQ_layout,
            sK_layout,
            sKb_layout,
            sV_layout,
            p_layout,
        ).launch(
            grid=(num_requests, self.pairs, 1),
            block=[self.threads, 1, 1],
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=2,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        qk_mma_tile: cute.TiledMma,
        qk_mma_box: cute.TiledMma,
        pv_mma: cute.TiledMma,
        tma_atom_k: cute.CopyAtom,
        tma_k: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        tma_v: cute.Tensor,
        q: cute.Tensor,
        out: cute.Tensor,
        table: cute.Tensor,
        seq_lens: cute.Tensor,
        scale: cute.Tensor,
        bmm2: cute.Tensor,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sKb_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        p_layout: cute.ComposedLayout,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        b, pair, _ = cute.arch.block_idx()
        if warp == self.load_warp:
            cpasync.prefetch_descriptor(tma_atom_k)
            cpasync.prefetch_descriptor(tma_atom_v)
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        kv_full = storage.kv_full.data_ptr()
        kv_empty = storage.kv_empty.data_ptr()
        s_full = storage.s_full.data_ptr()
        p_full = storage.p_full.data_ptr()
        o_done = storage.o_done.data_ptr()
        q_full = storage.q_full.data_ptr()
        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(kv_full + i, 1)
                    cute.arch.mbarrier_init(kv_empty + i, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(s_full + i, 1)
                    cute.arch.mbarrier_init(p_full + i, 128)
                # one per tile parity: two P.V can be in flight when the epilogue waits, so a single barrier's
                # parity could match a completed phase two tiles back
                cute.arch.mbarrier_init(o_done, 1)
                cute.arch.mbarrier_init(o_done + 1, 1)
                cute.arch.mbarrier_init(q_full, 128)
            cute.arch.mbarrier_init_fence()
        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * self.tmem_warps)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_bar,
            allocator_warp_id=self.mma_warp,
        )
        cute.arch.barrier()

        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        bars = (kv_full, kv_empty, s_full, p_full, o_done, q_full)

        # the item: request b's window pages [p_lo, p_hi)
        L = seq_lens[b]
        p_lo = cutlass.max(L - MAX_ROWS - self.window + 1, Int32(0)) // PAGE
        p_hi = (L + PAGE - 1) // PAGE
        n_pages = p_hi - p_lo
        n_tiles = (n_pages + PPT - 1) // PPT
        item = (L, p_lo, p_hi, n_tiles)

        pv_thr = pv_mma.get_slice(0)
        qk_tile_thr = qk_mma_tile.get_slice(0)
        sKb = storage.sK.get_tensor(sKb_layout.outer, swizzle=sKb_layout.inner)
        gK = cute.flat_divide(tma_k, (PAGE, D))
        tKsK, tKgK = cpasync.tma_partition(
            tma_atom_k,
            0,
            cute.make_layout(1),
            cute.group_modes(sKb, 0, 3),
            cute.group_modes(qk_mma_box.get_slice(0).partition_B(gK), 0, 3),
        )
        gV = cute.flat_divide(tma_v, (ROWS, PAGE))
        tVsV, tVgV = cpasync.tma_partition(
            tma_atom_v,
            0,
            cute.make_layout(1),
            cute.group_modes(sV, 0, 3),
            cute.group_modes(pv_thr.partition_B(gV), 0, 3),
        )
        tOrV = pv_thr.make_fragment_B(sV)
        o_acc_layout = pv_thr.make_fragment_C(pv_thr.partition_shape_C((128, ROWS))).layout
        s_tile_layout = qk_tile_thr.make_fragment_C(
            qk_tile_thr.partition_shape_C((128, TILE))
        ).layout
        tSrQ = qk_tile_thr.make_fragment_A(sQ)
        tSrK = qk_tile_thr.make_fragment_B(sK)
        tScS = qk_tile_thr.partition_C(cute.make_identity_tensor((128, TILE)))
        tOcO = pv_thr.partition_C(cute.make_identity_tensor((128, ROWS)))
        frags = (tSrQ, tSrK, tOrV, s_tile_layout, o_acc_layout, p_layout)

        if warp == self.load_warp:
            cute.arch.setmaxregister_decrease(REGS_OTHER)
            self.load_role(
                tma_atom_k, tKsK, tKgK, tma_atom_v, tVsV, tVgV, table, b, pair, item, bars
            )
        if warp == self.mma_warp:
            cute.arch.setmaxregister_decrease(REGS_OTHER)
            self.mma_role(qk_mma_tile, pv_mma, frags, tmem, storage.sV.data_ptr(), bars, item)
            tmem_bar.arrive_and_wait()
            tmem_end = tmem.retrieve_ptr(Float32)
            tmem.free(tmem_end)
        if warp < self.mma_warp:
            cute.arch.setmaxregister_increase(REGS_SOFTMAX)
            self.softmax_role(
                q,
                out,
                s_tile_layout,
                tScS,
                o_acc_layout,
                tOcO,
                storage.sQ.data_ptr(),
                tmem,
                scale,
                bmm2,
                tidx,
                b,
                pair,
                bars,
                item,
            )
            tmem_bar.arrive_and_wait()

    # ---------------------------------------------------------------- loader
    @cute.jit
    def load_role(self, tma_atom_k, tKsK, tKgK, tma_atom_v, tVsV, tVgV, table, b, pair, item, bars):
        S = self.stages
        kv_full, kv_empty, s_full, p_full, o_done, q_full = bars
        L, p_lo, p_hi, n_tiles = item
        lane = cute.arch.lane_idx()
        policy = cutlass.Int64(EVICT_FIRST_POLICY)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        n_slots = n_tiles * PPT
        n_mine = p_hi - p_lo
        for ch in cutlass.range((n_slots + 31) // 32, unroll=1):
            base = ch * 32
            src = cutlass.min(p_lo + base + lane, p_hi - 1)
            rk = table[b, 0, src]
            rv = table[b, 1, src]
            cnt = cutlass.min(Int32(32), n_slots - base)
            for jj in cutlass.range(cnt, unroll=1):
                g = base + jj
                st = g % S
                cute.arch.mbarrier_wait(kv_empty + st, (g // S + 1) % 2)
                kid = cute.arch.shuffle_sync(rk, jj)
                vid = cute.arch.shuffle_sync(rv, jj)
                valid = g < n_mine
                kid = cutlass.select_(valid, kid, Int32(-1))
                vid = cutlass.select_(valid, vid, Int32(-1))
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(kv_full + st, self.page_bytes)
                kpair = self.pairs * kid + pair
                vpair = self.pairs * vid + pair
                box = (st // PPT) * (HKV * PPT) + st % PPT
                for h in cutlass.range_constexpr(HKV):
                    cute.copy(
                        tma_atom_k,
                        tKgK[None, 0, 0, HKV * kpair + h],
                        tKsK[None, box + h * PPT],
                        tma_bar_ptr=kv_full + st,
                        cache_policy=policy,
                    )
                cute.copy(
                    tma_atom_v,
                    tVgV[None, 0, 0, vpair],
                    tVsV[None, st],
                    tma_bar_ptr=kv_full + st,
                    cache_policy=policy,
                )

    # ---------------------------------------------------------------- MMA warp
    @cute.jit
    def qk_tile(self, qk_mma_in, tmem_ptr, buf, tSrQ, tSrK, kv_full, t, s_acc_layout):
        S = self.stages
        qk_mma = _private_mma(qk_mma_in)
        for p in cutlass.range_constexpr(PPT):
            g = t * PPT + p
            cute.arch.mbarrier_wait(kv_full + g % S, (g // S) % 2)
        slot = t % (S // PPT)
        acc = cute.make_tensor(tmem_ptr + buf * TILE, s_acc_layout)
        for k in cutlass.range_constexpr(4):
            qk_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
            cute.gemm(qk_mma, acc, tSrQ[None, None, k, 0], tSrK[None, None, k, slot], acc)

    @cute.jit
    def pv_tile(self, pv_mma_in, tmem_ptr, buf, tOrP0, tOrV, o_acc_layout, t):
        S = self.stages
        pv_mma = _private_mma(pv_mma_in)
        tOtO = cute.make_tensor(tmem_ptr + 2 * TILE, o_acc_layout)
        for p in cutlass.range_constexpr(PPT):
            st = (t * PPT + p) % S
            a = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + buf * TILE + 8 * p, dtype=F8), tOrP0.layout
            )
            pv_mma.set(tcgen05.Field.ACCUMULATE, (t > 0) | (p != 0))
            cute.gemm(pv_mma, tOtO, a[None, None, 0], tOrV[None, None, 0, st], tOtO)

    @cute.jit
    def mma_role(self, qk_mma, pv_mma, frags, tmem, sv_ptr, bars, item):
        S = self.stages
        kv_full, kv_empty, s_full, p_full, o_done, q_full = bars
        L, p_lo, p_hi, n_tiles = item
        tSrQ, tSrK, tOrV, s_acc_layout, o_acc_layout, p_layout = frags
        tmem.allocate(self.tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        # no further allocation by this CTA: let a second CTA of the SM allocate its columns now (a CTA that
        # holds the permit keeps the SM from starting another TMEM-allocating CTA)
        tmem.relinquish_alloc_permit()
        tP = cute.make_tensor(tmem_ptr, p_layout.outer)
        tOrP0 = pv_mma.get_slice(0).make_fragment_A(tP)[None, None, None, 0]
        lane = cute.arch.lane_idx()
        sv_i32 = cute.make_tensor(cute.recast_ptr(sv_ptr, dtype=Int32), cute.make_layout(S * 1024))
        last_idx = (L - 1) // PAGE - p_lo
        last_tail = (L % PAGE) != 0
        vfix_tile = last_idx // PPT
        cute.arch.mbarrier_wait(q_full, 0)
        _fence_after()
        if n_tiles > 0:
            self.qk_tile(qk_mma, tmem_ptr, 0, tSrQ, tSrK, kv_full, 0, s_acc_layout)
            with cute.arch.elect_one():
                tcgen05.commit(s_full)
        if n_tiles > 1:
            self.qk_tile(qk_mma, tmem_ptr, 1, tSrQ, tSrK, kv_full, 1, s_acc_layout)
            with cute.arch.elect_one():
                tcgen05.commit(s_full + 1)
        for t in cutlass.range(n_tiles, unroll=1):
            buf = t % 2
            cute.arch.mbarrier_wait(p_full + buf, (t // 2) % 2)
            if last_tail & (t == vfix_tile):
                # V rows at or past L in the last page may hold any bytes: zero them (both heads)
                st = (last_idx) % S
                r0 = L % PAGE
                n_words = (PAGE - r0) * (D // 4)
                for i in cutlass.range(lane, 2 * n_words, 32, unroll=1):
                    sv_i32[st * 1024 + (i // n_words) * 512 + r0 * 16 + i % n_words] = Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
            _fence_after()
            self.pv_tile(pv_mma, tmem_ptr, buf, tOrP0, tOrV, o_acc_layout, t)
            with cute.arch.elect_one():
                tcgen05.commit(o_done + buf)
                for p in cutlass.range_constexpr(PPT):
                    tcgen05.commit(kv_empty + (t * PPT + p) % S)
            if t + 2 < n_tiles:
                self.qk_tile(qk_mma, tmem_ptr, buf, tSrQ, tSrK, kv_full, t + 2, s_acc_layout)
                with cute.arch.elect_one():
                    tcgen05.commit(s_full + buf)

    # ---------------------------------------------------------------- softmax warpgroup
    @cute.jit
    def build_q(self, q, b, sq_ptr, r, h, tok, qh):
        """Row r's 64 E4M3 Q bytes in the block-diagonal Q' (the other head's half zero)."""
        sq_i32 = cute.make_tensor(cute.recast_ptr(sq_ptr, dtype=Int32), cute.make_layout(4096))
        qoff = cute.assume((b * MAX_ROWS + tok) * q.stride[0] + qh * D, divby=16)
        src = cute.make_tensor(
            cute.recast_ptr(q.iterator + qoff, dtype=Int32), cute.make_layout(16)
        )
        rqw = cute.make_rmem_tensor((16,), Int32)
        rqw.store(src.load())
        zero4 = cute.make_rmem_tensor((4,), Int32)
        zero4.fill(0)
        for c4 in cutlass.range_constexpr(4):  # the row's four 16-byte chunks
            cs = c4 ^ ((r >> 1) & 3)
            base = cute.assume(r * 16 + cs * 4, divby=4)
            own = cute.make_tensor(sq_i32.iterator + base + h * 2048, cute.make_layout(4))
            oth = cute.make_tensor(sq_i32.iterator + base + (1 - h) * 2048, cute.make_layout(4))
            vals = cute.make_rmem_tensor((4,), Int32)
            for w in cutlass.range_constexpr(4):
                vals[w] = rqw[4 * c4 + w]
            own.store(vals.load())
            oth.store(zero4.load())

    @cute.jit
    def softmax_role(
        self,
        q,
        out,
        s_tile_layout,
        tScS,
        o_acc_layout,
        tOcO,
        sq_ptr,
        tmem,
        scale,
        bmm2,
        tidx,
        b,
        pair,
        bars,
        item,
    ):
        kv_full, kv_empty, s_full, p_full, o_done, q_full = bars
        L, p_lo, p_hi, n_tiles = item
        r = tidx % 128
        h = r // D
        ri = r % D
        tok = ri // G
        gq = ri % G
        qh = pair * (HKV * G) + h * G + gq
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        self.build_q(q, b, sq_ptr, r, h, tok, qh)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.mbarrier_arrive(q_full)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)

        tStS0 = cute.make_tensor(tmem_ptr, s_tile_layout)
        ld_s = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32),
            tStS0,
        )
        thr_ld_s = ld_s.get_slice(r)
        tLcS = thr_ld_s.partition_D(tScS)
        rS = cute.make_rmem_tensor(tLcS.shape, Float32)
        # P (64 E4M3 = 16 words) into the first 16 columns of the S buffer
        tStP0 = cute.make_tensor(
            tmem_ptr, cute.composition(s_tile_layout, cute.make_layout((128, 16)))
        )
        st_p = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32),
            tStP0,
        )
        thr_st_p = st_p.get_slice(r)
        tScP = cute.make_tensor(
            tScS.iterator, cute.composition(tScS.layout, cute.make_layout((128, 16)))
        )
        tPcP = thr_st_p.partition_S(tScP)
        rP = cute.make_rmem_tensor(tPcP.shape, Float32)
        rP_i32 = cute.recast_tensor(rP, Int32)
        # O: this row's head's 64 columns, in 16-column chunks
        RC = 16
        o_chunk_layout = cute.composition(o_acc_layout, cute.make_layout((128, RC)))
        tOtO_ref = cute.make_tensor(tmem_ptr + 2 * TILE, o_chunk_layout)
        ld_o = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(RC)), Float32),
            tOtO_ref,
        )
        st_o = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(RC)), Float32),
            tOtO_ref,
        )
        thr_ld_o = ld_o.get_slice(r)
        thr_st_o = st_o.get_slice(r)
        tOcO_h = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((128, RC)))
        )
        tLcO = thr_ld_o.partition_D(tOcO_h)
        rO = cute.make_rmem_tensor(tLcO.shape, Float32)
        o_col0 = 2 * TILE + h * D

        sc = scale[0] * Float32(LOG2E)
        neg_inf = -Float32.inf
        qpos = L - MAX_ROWS + tok
        lim = qpos
        low = qpos - self.window + 1
        m = neg_inf
        l = Float32(0.0)  # noqa: E741
        key_lo = p_lo * PAGE
        for t in cutlass.range(n_tiles, unroll=1):
            buf = t % 2
            cute.arch.mbarrier_wait(s_full + buf, (t // 2) % 2)
            _fence_after()
            tLtS = thr_ld_s.partition_S(cute.make_tensor(tmem_ptr + buf * TILE, s_tile_layout))
            cute.copy(ld_s, tLtS, rS)
            cute.arch.fence_view_async_tmem_load()
            key0 = key_lo + t * TILE
            if (key0 + TILE - 1 > lim) | (key0 < low):
                for jj in cutlass.range_constexpr(TILE):
                    rS[jj] = cutlass.select_(
                        (key0 + jj <= lim) & (key0 + jj >= low), rS[jj], neg_inf
                    )
            mx0 = fmax3(rS[0], rS[1], rS[2])
            mx1 = fmax3(rS[3], rS[4], rS[5])
            for jj in cutlass.range_constexpr(6, TILE - 2, 4):
                mx0 = fmax3(mx0, rS[jj], rS[jj + 1])
                mx1 = fmax3(mx1, rS[jj + 2], rS[jj + 3])
            m_new = fmax3(fmax3(mx0, rS[TILE - 2], rS[TILE - 1]), mx1, m)
            need = (m_new - m) * sc > Float32(RESCALE_LOG2)
            do_rescale = need & (t > 0) & (m != neg_inf)
            factor = cutlass.select_(
                do_rescale, cute.math.exp2((m - m_new) * sc, fastmath=True), Float32(1.0)
            )
            any_rescale = cute.arch.vote_any_sync(do_rescale)
            m = cutlass.select_(need, m_new, m)
            m_safe = cutlass.select_(m == neg_inf, Float32(0.0), m)
            bias = Float32(P_PRE_LOG2) - m_safe * sc
            for jj in cutlass.range_constexpr(0, TILE, 2):
                rS[jj], rS[jj + 1] = cute.arch.fma_packed_f32x2(
                    (rS[jj], rS[jj + 1]), (sc, sc), (bias, bias)
                )
                rS[jj] = cute.math.exp2(rS[jj], fastmath=True)
                rS[jj + 1] = cute.math.exp2(rS[jj + 1], fastmath=True)
            for w in cutlass.range_constexpr(16):
                rP_i32[w] = pack_e4m3x4(rS[4 * w], rS[4 * w + 1], rS[4 * w + 2], rS[4 * w + 3])
            cute.copy(
                st_p,
                rP,
                thr_st_p.partition_D(
                    cute.make_tensor(
                        tmem_ptr + buf * TILE,
                        cute.composition(s_tile_layout, cute.make_layout((128, 16))),
                    )
                ),
            )
            if any_rescale:
                # O (relative to the old max) times 2^(old - new) before P.V(t) adds P(t): after P.V(t - 1); P(t) was
                # computed meanwhile
                cute.arch.mbarrier_wait(o_done + (t - 1) % 2, ((t - 1) // 2) % 2)
                _fence_after()
                for c in cutlass.range_constexpr(D // RC):
                    tOc = cute.make_tensor(tmem_ptr + o_col0 + c * RC, o_chunk_layout)
                    cute.copy(ld_o, thr_ld_o.partition_S(tOc), rO)
                    cute.arch.fence_view_async_tmem_load()
                    for jj in cutlass.range_constexpr(0, RC, 2):
                        rO[jj], rO[jj + 1] = cute.arch.mul_packed_f32x2(
                            (rO[jj], rO[jj + 1]), (factor, factor)
                        )
                    cute.copy(st_o, rO, thr_st_o.partition_D(tOc))
                l = l * factor  # noqa: E741
            cute.arch.fence_view_async_tmem_store()
            _fence_before()
            cute.arch.mbarrier_arrive(p_full + buf)
            acc0 = (Float32(0.0), Float32(0.0))
            acc1 = (Float32(0.0), Float32(0.0))
            for jj in cutlass.range_constexpr(0, TILE, 4):
                acc0 = cute.arch.add_packed_f32x2(acc0, (rS[jj], rS[jj + 1]))
                acc1 = cute.arch.add_packed_f32x2(acc1, (rS[jj + 2], rS[jj + 3]))
            l = l + ((acc0[0] + acc0[1]) + (acc1[0] + acc1[1]))  # noqa: E741

        # ---- epilogue: out = O / l * bmm2 (this row's head's 64 columns); zeros for a row without a key
        if n_tiles > 0:
            cute.arch.mbarrier_wait(o_done + (n_tiles - 1) % 2, ((n_tiles - 1) // 2) % 2)
        _fence_after()
        has_keys = l > Float32(0.0)
        inv = cutlass.select_(has_keys, rcp_approx(l), Float32(0.0)) * bmm2[0]
        res = cute.make_rmem_tensor((D,), Float32)
        for c in cutlass.range_constexpr(D // RC):
            tOc = cute.make_tensor(tmem_ptr + o_col0 + c * RC, o_chunk_layout)
            cute.copy(ld_o, thr_ld_o.partition_S(tOc), rO)
            cute.arch.fence_view_async_tmem_load()
            for jj in cutlass.range_constexpr(RC):
                res[c * RC + jj] = cutlass.select_(has_keys, rO[jj] * inv, Float32(0.0))
        ooff = cute.assume((b * MAX_ROWS + tok) * out.stride[0] + qh * D, divby=8)
        cute.make_tensor(out.iterator + ooff, cute.make_layout(D)).store(res.load().to(BF16))
        _fence_before()


@functools.lru_cache(maxsize=8)
def _compiled_kernel(device_index: int, enable_pdl: bool):
    """The compiled kernel (16 KV heads, the 2,048-key window, an 8-page ring) for one device and PDL setting."""
    import cuda.bindings.driver as cuda
    from cutlass.cute.runtime import make_ptr

    kernel = SwaTcDecodeKernel(enable_pdl=enable_pdl)
    dtypes = (
        cutlass.Float8E4M3FN,
        cutlass.Float8E4M3FN,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.BFloat16,
        cutlass.Float32,
        cutlass.Float32,
    )  # q, pool, block table, seq_lens, out, bmm1_scale, bmm2_scale
    aligns = (16, 16, 16, 16, 16, 4, 4)
    with torch.cuda.device(device_index):
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile(
            kernel,
            *[
                make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=al)
                for dt, al in zip(dtypes, aligns)
            ],
            *[cutlass.Int32(1)] * 5,
            stream,
            options="--enable-tvm-ffi",
        )


#: Builds compiled so far (``compiled_key``); a capture may only launch one of these.
_compiled_keys: set = set()


def compiled_key(device_index: int, enable_pdl: bool) -> tuple:
    return (int(device_index), bool(enable_pdl))


def precompile(device_index: int, enable_pdl: bool) -> tuple:
    """Compile the kernel for ``device_index`` (outside any CUDA-graph capture); returns its key."""
    key = compiled_key(device_index, enable_pdl)
    _compiled_kernel(*key)
    _compiled_keys.add(key)
    return key


def swa_tc_decode(
    q: torch.Tensor,
    kv_pool: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    bmm1_scale: torch.Tensor,
    bmm2_scale: torch.Tensor,
    out: torch.Tensor,
    enable_pdl: bool = True,
) -> None:
    """``out [8 B, 128, 64]`` (BF16) = the sliding-window verify attention of ``q [8 B, 128, 64]`` (E4M3) over
    ``kv_pool [blocks, 16, 32, 64]`` (E4M3) through ``block_tables [>= B, 2, pages]`` (int32, last dim contiguous) and
    ``seq_lens [B]`` (int32); ``bmm1_scale[0]`` (the raw score scale) and ``bmm2_scale[0]`` fp32 on the device.

    Raises:
        RuntimeError: during a CUDA-graph capture, for a build ``precompile`` has not compiled.
    """
    import cuda.bindings.driver as cuda

    key = compiled_key(q.device.index, enable_pdl)
    if torch.cuda.is_current_stream_capturing() and key not in _compiled_keys:
        raise RuntimeError(
            f"swa_tc_decode: build {key} was not compiled before this CUDA-graph capture"
        )
    compiled = _compiled_kernel(*key)
    _compiled_keys.add(key)
    stream = torch.cuda.current_stream(q.device)
    compiled(
        q.data_ptr(),
        kv_pool.data_ptr(),
        block_tables.data_ptr(),
        seq_lens.data_ptr(),
        out.data_ptr(),
        bmm1_scale.data_ptr(),
        bmm2_scale.data_ptr(),
        int(seq_lens.numel()),
        int(kv_pool.shape[0]),
        int(block_tables.shape[2]),
        int(block_tables.stride(0)),
        int(block_tables.stride(1)),
        cuda.CUstream(stream.cuda_stream),
    )
