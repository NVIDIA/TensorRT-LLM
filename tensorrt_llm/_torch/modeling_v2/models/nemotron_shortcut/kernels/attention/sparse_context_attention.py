# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sparse attention of context rows over the step's decoded f16 K/V, one CTA pair per row item.

An item is a run of consecutive context rows of one request: its rows times the query heads of
one KV head fill the 256-row tile of a CTA pair (2-CTA tcgen05 MMA), `128 // heads` rows per
CTA. The item reads the ascending union of its rows' selections (``index_union``) in tiles of
128 keys, each key once for all of its rows, and masks per row the keys that row did not select
(membership words). Warp roles per CTA:

- three load warps: Q by TMA, then the K and V rows of every key tile by 16-byte cp.async
  gathers from the decoded K/V into 128B-swizzled stages of one shared ring;
- one MMA warp (it issues in the leader CTA): S = Q K^T into TMEM, two stages, and O += P V
  with P in TMEM;
- four softmax warps: the membership mask, an online softmax whose reference maximum lags while
  it grows by less than 2^8 (the output is rescaled only when it moves), P into TMEM;
- four correction warps: those rescales, then the epilogue.

Operands are f16 (an e2m1 value times its e4m3 scale is exact in f16), products accumulate in
fp32, and P is prescaled by ``2^(15 - ceil(max(rescale_threshold, 0)))`` before rounding to f16
for P.V; the second-level K scale acts on the scores and the V scale on the normalized output.
At the default ``rescale_threshold=8.0`` (prescale ``2^7``), f16 P is subnormal from 14.6 nats
below the reference maximum and flushes to zero beyond 22.2 nats.

``SparseContextAttention`` packs each item's K and V row lists (padded to whole key tiles), its
membership words per key tile and its tile count from the unions and the rows' membership words,
then runs the kernel once per KV head.
"""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import triton
import triton.language as tl
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.typing import Float32, Int32, Int64, Uint32

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

#: Keys per K/V tile.
_BN = 128
#: A list entry that copies nothing: its stage row is zero.
_PAD_ROW = 0x7FFFFFFF
_PAD = tl.constexpr(_PAD_ROW)
#: Pack programs per call (spread over the items).
_PACK_PROGRAMS = 1024
#: Tensor-memory columns of a CTA: two score stages of a key tile, then the output.
_TMEM_COLS = 512


def _sel(c, a, b):
    return type(a)(cutlass.select_(c, a, b))


def _group(n):
    return pipeline.CooperativeGroup(pipeline.Agent.Thread, n)


@cute.jit
def _cp16(dst, kv_base, row, col, row_bytes: cutlass.Constexpr):
    """Issue a 16-byte cp.async of K/V row bytes, zero-filling padding rows (`_PAD_ROW`)."""
    ok = row != Int32(_PAD_ROW)
    src = kv_base + Int64(_sel(ok, row, Int32(0))) * row_bytes + col
    cute.arch.inline_ptx(
        "cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};",
        read_only_args=[Int32(dst), Int64(src), _sel(ok, Int32(16), Int32(0))],
    )


class SparseCtxFmhaSm100:
    """The item kernel: one CTA pair per item, every shape but the head geometry dynamic."""

    def __init__(
        self,
        heads: int,
        head_dim: int,
        dtype,
        out_dtype,
        rescale_threshold: float = 0.0,
        kv_stages: int = 8,
        load_warps: int = 3,
        depth: int = 2,
        use_pdl: bool = True,
        rolled: int = 0,
        chunked: bool = False,
        lag_bound: bool = True,
    ):
        # A CTA pair's 256-row tile: `tokens_per_cta` rows of `heads` query heads per CTA.
        assert 128 % heads == 0 and head_dim % 128 == 0
        self.heads = heads
        self.head_dim = head_dim
        self.tokens_per_cta = 128 // heads
        self.rows = 2 * self.tokens_per_cta
        self.dtype = dtype
        self.out_dtype = out_dtype
        #: the chunked step settles a lagging maximum from an unmasked bound when it can
        self.lag_bound = lag_bound
        #: the softmax step as loops over 32-key chunks (``softmax_step_chunked``)
        self.chunked = chunked
        #: the load warps' copy loops as dynamic loops (a smaller hot loop for the instruction cache)
        self.rolled = rolled > 0
        # rolled 2: the loops over a tile's K / V stages too
        self.it_unroll = 1 if rolled > 1 else 2
        self.qk_acc_dtype = Float32
        self.pv_acc_dtype = Float32
        self.qk_mma_tiler = (256, _BN, 128)
        self.pv_mma_tiler = (256, 128, _BN)
        self.iterations_qk = head_dim // self.qk_mma_tiler[2]
        self.iterations_pv = head_dim // self.pv_mma_tiler[1]
        self.cluster_shape_mnk = (2, 1, 1)
        self.softmax_warp_ids = (0, 1, 2, 3)
        self.correction_warp_ids = (4, 5, 6, 7)
        self.mma_warp_id = 8
        self.load_warp_id = 9
        # warps 9-11 load: Q, and the K/V stages in turn
        # warps 9-11: they complete warpgroup 2 (with the MMA warp), whose warps change their
        # register count together
        assert load_warps == 3
        self.load_warps = load_warps
        # Track at most two in-flight cp.async stages per load warp (`prev` and `prev2`).
        if depth not in (1, 2):
            raise ValueError(f"SparseCtxFmhaSm100 supports depth in (1, 2), got {depth}")
        # Each of the three load warps keeps 1 + depth stages in the shared ring.
        assert 3 * (1 + depth) <= kv_stages
        self.depth = depth
        self.threads_per_cta = 32 * (9 + load_warps)
        self.tmem_alloc_cols = _TMEM_COLS
        self.tmem_s_offset = 0
        self.tmem_o_offset = 2 * _BN
        assert self.tmem_o_offset + head_dim <= self.tmem_alloc_cols
        self.num_regs_softmax = 256
        self.num_regs_correction = 160
        # the MMA and load warps' registers (the load warps hold a tile's K/V rows ahead)
        self.num_regs_other = 48
        self.q_stage = self.iterations_qk
        # K and V tiles take turns in one ring of 16 KB stages per CTA (same bytes and swizzle).
        self.kv_stage = kv_stages
        self.qk_acc_stage = 2
        self.mma_corr_stage = 1
        self.rescale_threshold = rescale_threshold
        if dtype == cutlass.Float16 and rescale_threshold > 15.0:
            raise ValueError(
                f"rescale_threshold must be <= 15.0 for FP16 P, got {rescale_threshold}"
            )
        # Shift FP16 P into the upper half of its exponent range so small weights
        # (for example exp(-18)) stay above subnormal underflow while lagged tiles
        # up to 2^rescale_threshold remain strictly below FP16 max (65504).
        # The constant factor cancels out identically between P*V and row_sum.
        self.p_scale_log2 = (
            float(15 - math.ceil(max(float(rescale_threshold), 0.0)))
            if dtype == cutlass.Float16
            else 0.0
        )
        self.use_pdl = use_pdl
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=self.threads_per_cta
        )

    @cute.jit
    def __call__(
        self,
        mQKV: cute.Tensor,  # (T, W) q heads in columns [0, H * D)
        mOut: cute.Tensor,  # (T, Wo)
        kv_base: Int64,  # the decoded K/V's base: K/V rows count D elements from it
        mRow0: cute.Tensor,  # (I,) int32 first row
        mRows: cute.Tensor,  # (I,) int32 rows
        mUK: cute.Tensor,  # (I, CAP) int32 K rows
        mUV: cute.Tensor,  # (I, CAP) int32 V rows
        mMask: cute.Tensor,  # (I, TILES * rows * 4) int32 membership words
        mTiles: cute.Tensor,  # (I,) int32
        mScale: cute.Tensor,  # (3,) float32: [1] scales the scores, [2] the output
        num_items: Int32,
        scale_log2: Float32,
        stream: cuda.CUstream,
    ):
        op_dtype = self.dtype
        num_tok = mQKV.shape[0]
        q = cute.make_tensor(
            mQKV.iterator,
            cute.make_layout(
                (self.heads, num_tok, self.head_dim), stride=(self.head_dim, mQKV.stride[0], 1)
            ),
        )
        cta_group = tcgen05.CtaGroup.TWO
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            op_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.qk_acc_dtype,
            cta_group,
            self.qk_mma_tiler[:2],
        )
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            op_dtype,
            OperandMajorMode.K,
            OperandMajorMode.MN,
            self.pv_acc_dtype,
            cta_group,
            self.pv_mma_tiler[:2],
            tcgen05.OperandSource.TMEM,
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (qk_tiled_mma.thr_id.shape,)
        )
        q_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma, self.qk_mma_tiler, op_dtype, self.q_stage
        )
        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma, self.qk_mma_tiler, op_dtype, self.kv_stage
        )
        p_tmem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma, self.pv_mma_tiler, op_dtype, self.qk_acc_stage
        )
        p_tmem_layout = cute.select(p_tmem_layout_staged, mode=[0, 1, 2])
        v_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma, self.pv_mma_tiler, op_dtype, self.kv_stage
        )

        # Q: 64 columns (one 128B swizzle atom) of 128 rows (tokens x heads) per box.
        sw = cute.make_swizzle(3, 4, 3)
        q_box = cute.make_composed_layout(
            sw,
            0,
            cute.make_layout(
                (self.heads, self.tokens_per_cta, 64), stride=(64, 64 * self.heads, 1)
            ),
        )
        op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_atom_q, tma_q = cute.nvgpu.cpasync.make_tiled_tma_atom(
            op, q, q_box, (self.heads, self.tokens_per_cta, 64)
        )
        self.tma_copy_q_bytes = 128 * 128 * 2 * 2  # per stage, both CTAs

        @cute.struct
        class SharedStorage:
            load_q_mbar_ptr: cute.struct.MemRange[Int64, self.q_stage * 2]
            load_kv_mbar_ptr: cute.struct.MemRange[Int64, self.kv_stage * 2]
            mma_s_mbar_ptr: cute.struct.MemRange[Int64, self.qk_acc_stage * 2]
            p_mma_mbar_ptr: cute.struct.MemRange[Int64, self.qk_acc_stage * 2]
            s_corr_mbar_ptr: cute.struct.MemRange[Int64, self.qk_acc_stage * 2]
            sum_mbar_ptr: cute.struct.MemRange[Int64, 2]
            mma_corr_mbar_ptr: cute.struct.MemRange[Int64, self.mma_corr_stage * 2]
            tmem_dealloc_mbar_ptr: Int64
            tmem_holding_buf: Int32

        self.shared_storage = SharedStorage
        self.kernel(
            qk_tiled_mma,
            pv_tiled_mma,
            tma_atom_q,
            tma_q,
            kv_base,
            mOut,
            mRow0,
            mRows,
            mUK,
            mUV,
            mMask,
            mTiles,
            mScale,
            scale_log2,
            self.cluster_layout_vmnk,
            q_smem_layout_staged,
            k_smem_layout_staged,
            p_tmem_layout,
            v_smem_layout_staged,
        ).launch(
            grid=(2 * num_items, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        qk_tiled_mma: cute.TiledMma,
        pv_tiled_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        tma_q: cute.Tensor,
        kv_base: Int64,
        mOut: cute.Tensor,
        mRow0: cute.Tensor,
        mRows: cute.Tensor,
        mUK: cute.Tensor,
        mUV: cute.Tensor,
        mMask: cute.Tensor,
        mTiles: cute.Tensor,
        mScale: cute.Tensor,
        scale_log2: Float32,
        cluster_layout_vmnk: cute.Layout,
        q_smem_layout_staged: cute.ComposedLayout,
        k_smem_layout_staged: cute.ComposedLayout,
        p_tmem_layout: cute.ComposedLayout,
        v_smem_layout_staged: cute.ComposedLayout,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        if warp_idx == self.load_warp_id:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_q)
        bidx, _, _ = cute.arch.block_idx()
        cta_v = bidx % 2  # rank in the CTA pair
        item = bidx // 2

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        load_q_producer, load_q_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_stage,
            producer_group=_group(1),
            consumer_group=_group(1),
            tx_count=self.tma_copy_q_bytes,
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        # a stage is full once the owning load warp's 32 lanes of both CTAs saw their copies land
        kv_pipe = pipeline.PipelineAsyncUmma.create(
            num_stages=self.kv_stage,
            producer_group=_group(32 * 2),
            consumer_group=_group(1),
            barrier_storage=storage.load_kv_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        load_kv_producer, load_kv_consumer = kv_pipe.make_participants()
        mma_s_producer, mma_s_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.qk_acc_stage,
            producer_group=_group(1),
            consumer_group=_group(128 * 2),
            barrier_storage=storage.mma_s_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        p_mma_producer, p_mma_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=self.qk_acc_stage,
            producer_group=_group(128 * 2),
            consumer_group=_group(1),
            barrier_storage=storage.p_mma_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        s_corr_producer, s_corr_consumer = pipeline.PipelineAsync.create(
            num_stages=self.qk_acc_stage,
            producer_group=_group(128),
            consumer_group=_group(128),
            barrier_storage=storage.s_corr_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        sum_producer, sum_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=_group(128),
            consumer_group=_group(128),
            barrier_storage=storage.sum_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        mma_corr_producer, mma_corr_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.mma_corr_stage,
            producer_group=_group(1),
            consumer_group=_group(128 * 2),
            barrier_storage=storage.mma_corr_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.correction_warp_ids[0],
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr,
        )
        tmem.allocate(self.tmem_alloc_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        sQ = smem.allocate_tensor(
            element_type=self.dtype,
            layout=q_smem_layout_staged.outer,
            swizzle=q_smem_layout_staged.inner,
            byte_alignment=1024,
        )
        sK = smem.allocate_tensor(
            element_type=self.dtype,
            layout=k_smem_layout_staged.outer,
            swizzle=k_smem_layout_staged.inner,
            byte_alignment=1024,
        )
        sV = cute.make_tensor(sK.iterator, v_smem_layout_staged.outer)
        sSum = smem.allocate_tensor(
            element_type=Float32, layout=cute.make_layout(128), byte_alignment=128
        )

        qk_thr_mma = qk_tiled_mma.get_slice(cta_v)
        pv_thr_mma = pv_tiled_mma.get_slice(cta_v)
        tSrQ = qk_thr_mma.make_fragment_A(sQ)
        tSrK = qk_thr_mma.make_fragment_B(sK)
        tOrV = pv_thr_mma.make_fragment_B(sV)
        qk_acc_shape = qk_thr_mma.partition_shape_C((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
        tStS = qk_thr_mma.make_fragment_C(cute.append(qk_acc_shape, self.qk_acc_stage))
        pv_acc_shape = pv_thr_mma.partition_shape_C((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOtO = pv_thr_mma.make_fragment_C(pv_acc_shape)
        tOtO_layout = cute.append(
            tOtO.layout, cute.make_layout(self.iterations_pv, stride=self.pv_mma_tiler[1])
        )
        tStS = cute.make_tensor(tStS.iterator + self.tmem_s_offset, tStS.layout)
        tOtO_staged = cute.make_tensor(tOtO.iterator + self.tmem_o_offset, tOtO_layout)

        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)
        if cutlass.const_expr(self.use_pdl):
            # Everything below reads the pack kernel's lists and masks.
            cute.arch.griddepcontrol_wait()
        row0 = mRow0[item]
        n = mRows[item]
        n_tiles = mTiles[item]
        # the second-level K scale scales the scores, the V scale the normalized output
        scale_log2 = scale_log2 * mScale[1]
        out_scale = mScale[2]
        mask_tiles = mMask.shape[1] // (4 * self.rows)

        # Warpgroup 2 (MMA warp 8 and load warps 9-11) must execute one shared reg dealloc.
        if warp_idx // 4 == self.mma_warp_id // 4:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_other)

        # ── load warps ────────────────────────────────────────────────────────────────────────────
        if warp_idx >= self.load_warp_id:
            lane = cute.arch.lane_idx()
            lw = warp_idx - self.load_warp_id
            if lw == 0:
                q_box_layout = cute.make_layout(
                    (self.heads, self.tokens_per_cta, 64), stride=(64, 64 * self.heads, 1)
                )
                tok0 = row0 + self.tokens_per_cta * cta_v
                gQ = cute.flat_divide(
                    cute.domain_offset((0, tok0, 0), tma_q), (self.heads, self.tokens_per_cta, 64)
                )
                for it in cutlass.range(self.iterations_qk, unroll=1):
                    q_handle = load_q_producer.acquire_and_advance()
                    for a in cutlass.range_constexpr(2):
                        sbox = cute.make_tensor(
                            sQ[None, None, None, q_handle.index].iterator + a * 8192,
                            q_box_layout,
                        )
                        tQs, tQg = cute.nvgpu.cpasync.tma_partition(
                            tma_atom_q,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sbox, 0, 3),
                            cute.group_modes(gQ, 0, 3),
                        )
                        cute.copy(
                            tma_atom_q,
                            tQg[None, 0, 0, 2 * it + a],
                            tQs,
                            tma_bar_ptr=q_handle.barrier,
                        )
            # The ring's stages in order: per tile j the K stages of tile j, then the V stages of
            # tile j - 1; the load warps take them in turn. A K stage holds this CTA's 64 keys of
            # the tile, a V stage the tile's 128 keys of this CTA's 64 columns.
            # 16-byte cp.async copies, a warp instruction per 512 bytes, at their place in
            # the 128B-swizzled stage; a stage is announced full (an arrive on the leader
            # CTA's barrier) once its copies landed and are fenced for the tensor cores,
            # checked after the warp issued its next stage (two of its stages in flight)
            k_half = lane // 16
            k_atom = (lane % 16) // 8
            unit = lane % 8
            prev = Int32(-1)
            prev2 = Int32(-1)
            c = Int32(0)
            # the K/V rows a tile's stages copy are loaded one tile ahead (their latency would
            # otherwise open every stage): K rows of tile j + 1 and V rows of tile j during tile j
            kp0 = mUK[item, 64 * cta_v + lane]
            kp1 = mUK[item, 64 * cta_v + 32 + lane]
            vp = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.rmem)
            for m in cutlass.range_constexpr(4):
                vp[m] = Int32(0)
            for j in cutlass.range(0, n_tiles + 1, unroll=1):
                r0 = kp0
                r1 = kp1
                rv = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.rmem)
                for m in cutlass.range_constexpr(4):
                    rv[m] = vp[m]
                if j + 1 < n_tiles:
                    kp0 = mUK[item, _BN * (j + 1) + 64 * cta_v + lane]
                    kp1 = mUK[item, _BN * (j + 1) + 64 * cta_v + 32 + lane]
                if j < n_tiles:
                    for m in cutlass.range_constexpr(4):
                        vp[m] = mUV[item, _BN * j + lane + 32 * m]
                if j < n_tiles:
                    for it in cutlass.range(self.iterations_qk, unroll=self.it_unroll):
                        if c % self.load_warps == lw:
                            # this CTA's 64 keys of tile j: lane l holds keys l and l + 32
                            handle = load_kv_producer.acquire_and_advance()
                            stage = Int32(sK[None, None, None, handle.index].iterator.toint())
                            col = it * 256 + k_atom * 128 + unit * 16
                            if cutlass.const_expr(self.rolled):
                                for h in cutlass.range_constexpr(2):
                                    src_rows = r0 if h == 0 else r1
                                    for i in cutlass.range(16 * h, 16 * h + 16, unroll=4):
                                        k = 2 * i + k_half
                                        row = cute.arch.shuffle_sync(src_rows, k & 31)
                                        dst = (
                                            stage
                                            + k_atom * 8192
                                            + k * 128
                                            + ((unit ^ (k & 7)) << 4)
                                        )
                                        _cp16(dst, kv_base, row, col, self.head_dim * 2)
                            else:
                                for i in cutlass.range_constexpr(32):
                                    # lanes 0-15 copy key 2i, lanes 16-31 key 2i + 1: 256 bytes
                                    # each
                                    k = 2 * i + k_half
                                    row = cute.arch.shuffle_sync(r0 if i < 16 else r1, k & 31)
                                    dst = stage + k_atom * 8192 + k * 128 + ((unit ^ (k & 7)) << 4)
                                    _cp16(dst, kv_base, row, col, self.head_dim * 2)
                            cute.arch.cp_async_commit_group()
                            if prev >= 0:
                                cute.arch.cp_async_wait_group(self.depth - 1)
                                cute.arch.fence_view_async_shared()
                                kv_pipe.sync_object_full.arrive(prev, kv_pipe.producer_mask)
                            if cutlass.const_expr(self.depth == 2):
                                prev = prev2
                                prev2 = handle.index
                            else:
                                prev = handle.index
                        else:
                            load_kv_producer.advance()
                        c = c + 1
                if j > 0:
                    for it in cutlass.range(self.iterations_pv, unroll=self.it_unroll):
                        if c % self.load_warps == lw:
                            # tile j - 1's 128 keys: lane l holds keys l, l + 32, l + 64, l + 96
                            handle = load_kv_producer.acquire_and_advance()
                            stage = Int32(sV[None, None, None, handle.index].iterator.toint())
                            col = (2 * it + cta_v) * 128 + unit * 16
                            if cutlass.const_expr(self.rolled):
                                for h in cutlass.range_constexpr(4):
                                    for i in cutlass.range(8 * h, 8 * h + 8, unroll=4):
                                        k = 4 * i + lane // 8
                                        row = cute.arch.shuffle_sync(rv[h], k & 31)
                                        dst = stage + k * 128 + ((unit ^ (k & 7)) << 4)
                                        _cp16(dst, kv_base, row, col, self.head_dim * 2)
                            else:
                                for i in cutlass.range_constexpr(32):
                                    # lanes 8q..8q+7 copy key 4i + q: 128 bytes each
                                    k = 4 * i + lane // 8
                                    row = cute.arch.shuffle_sync(rv[i // 8], k & 31)
                                    dst = stage + k * 128 + ((unit ^ (k & 7)) << 4)
                                    _cp16(dst, kv_base, row, col, self.head_dim * 2)
                            cute.arch.cp_async_commit_group()
                            if prev >= 0:
                                cute.arch.cp_async_wait_group(self.depth - 1)
                                cute.arch.fence_view_async_shared()
                                kv_pipe.sync_object_full.arrive(prev, kv_pipe.producer_mask)
                            if cutlass.const_expr(self.depth == 2):
                                prev = prev2
                                prev2 = handle.index
                            else:
                                prev = handle.index
                        else:
                            load_kv_producer.advance()
                        c = c + 1
            if cutlass.const_expr(self.depth == 2):
                if prev >= 0:
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.fence_view_async_shared()
                    kv_pipe.sync_object_full.arrive(prev, kv_pipe.producer_mask)
                prev = prev2
            if prev >= 0:
                cute.arch.cp_async_wait_group(0)
                cute.arch.fence_view_async_shared()
                kv_pipe.sync_object_full.arrive(prev, kv_pipe.producer_mask)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            load_kv_producer.tail()
            if lw == 0:
                load_q_producer.tail()

        # ── MMA warp ──────────────────────────────────────────────────────────────────────────────
        if warp_idx == self.mma_warp_id:
            is_leader_cta = cta_v == 0
            load_q_releaser = load_q_consumer.clone()
            pv_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for j in cutlass.range(0, n_tiles + 1, unroll=1):
                if is_leader_cta:
                    if j < n_tiles:
                        s_handle = mma_s_producer.acquire_and_advance()
                        tStS_slice = tStS[None, None, None, s_handle.index]
                        qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for it in cutlass.range(self.iterations_qk, unroll=1):
                            if j == 0:
                                load_q_consumer.wait_and_advance()
                            tSrQ_slice = tSrQ[None, None, None, it]
                            k_handle = load_kv_consumer.wait_and_advance()
                            tSrK_slice = tSrK[None, None, None, k_handle.index]
                            for kp in cutlass.range(
                                cute.size(tSrQ_slice, mode=[2]), unroll_full=True
                            ):
                                cute.gemm(
                                    qk_tiled_mma,
                                    tStS_slice,
                                    tSrQ_slice[None, None, kp],
                                    tSrK_slice[None, None, kp],
                                    tStS_slice,
                                )
                                qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            k_handle.release()
                            if j == n_tiles - 1:
                                load_q_releaser.release()
                                load_q_releaser.advance()
                        s_handle.commit()
                    if j > 0:
                        p_handle = p_mma_consumer.wait_and_advance()
                        o_handle = mma_corr_producer.acquire_and_advance()
                        pv_acc = pv_tiled_mma.get(tcgen05.Field.ACCUMULATE)
                        for it in cutlass.range(self.iterations_pv, unroll=1):
                            v_handle = load_kv_consumer.wait_and_advance()
                            pv_tiled_mma.set(tcgen05.Field.ACCUMULATE, pv_acc)
                            tOtO_slice = tOtO_staged[None, None, None, it]
                            tStS_slice = tStS[None, None, None, p_handle.index]
                            tP = cute.make_tensor(tStS_slice.iterator, p_tmem_layout.outer)
                            tOrP = pv_thr_mma.make_fragment_A(tP)
                            tOrP_slice = cute.make_tensor(
                                cute.recast_ptr(tStS_slice.iterator, dtype=self.dtype),
                                tOrP.layout,
                            )
                            tOrV_slice = tOrV[None, None, None, v_handle.index]
                            for kp in cutlass.range(
                                cute.size(tOrV_slice, mode=[2]), unroll_full=True
                            ):
                                cute.gemm(
                                    pv_tiled_mma,
                                    tOtO_slice,
                                    tOrP_slice[None, None, kp],
                                    tOrV_slice[None, None, kp],
                                    tOtO_slice,
                                )
                                pv_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            v_handle.release()
                        o_handle.commit()
                        p_handle.release()
            mma_s_producer.tail()
            mma_corr_producer.tail()

        # ── softmax warps ─────────────────────────────────────────────────────────────────────────
        if warp_idx < self.correction_warp_ids[0]:
            cute.arch.warpgroup_reg_alloc(self.num_regs_softmax)
            thread_idx = tidx % 128
            # this thread's row: head thread_idx % heads of the item's token
            # tokens_per_cta * v + thread_idx // heads
            tok = self.tokens_per_cta * cta_v + thread_idx // self.heads
            row_max = -Float32.inf
            row_sum = Float32(0.0)
            # the row's mask words of tile j + 1 load while tile j's scores are worked on
            n0 = Uint32(mMask[item, tok * 4])
            n1 = Uint32(mMask[item, tok * 4 + 1])
            n2 = Uint32(mMask[item, tok * 4 + 2])
            n3 = Uint32(mMask[item, tok * 4 + 3])
            for j in cutlass.range(0, n_tiles, unroll=1):
                m0, m1, m2, m3 = n0, n1, n2, n3
                base = cutlass.min(j + 1, mask_tiles - 1) * (4 * self.rows) + tok * 4
                n0 = Uint32(mMask[item, base])
                n1 = Uint32(mMask[item, base + 1])
                n2 = Uint32(mMask[item, base + 2])
                n3 = Uint32(mMask[item, base + 3])
                step = self.softmax_step_chunked if self.chunked else self.softmax_step
                row_max, row_sum, mma_s_consumer, p_mma_producer, s_corr_producer = step(
                    j > 0,
                    (m0, m1, m2, m3),
                    row_max,
                    row_sum,
                    scale_log2,
                    tStS,
                    mma_s_consumer,
                    p_mma_producer,
                    s_corr_producer,
                    thread_idx,
                )
            sum_handle = sum_producer.acquire_and_advance()
            sSum[thread_idx] = row_sum
            cute.arch.fence_view_async_shared()
            sum_handle.commit()
            p_mma_producer.tail()
            s_corr_producer.tail()

        # ── correction / epilogue warps ───────────────────────────────────────────────────────────
        if warp_idx >= self.correction_warp_ids[0] and warp_idx < self.mma_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.num_regs_correction)
            thread_idx = tidx % 128
            stats_handle = s_corr_consumer.wait_and_advance()
            stats_handle.release()
            for j in cutlass.range(1, n_tiles, unroll=1):
                mma_corr_consumer, s_corr_consumer = self.correction_rescale(
                    tStS,
                    s_corr_consumer,
                    mma_corr_consumer,
                    tOtO_staged,
                    scale_log2,
                    thread_idx,
                )
            t_local = self.tokens_per_cta * cta_v + thread_idx // self.heads
            mma_corr_consumer, sum_consumer = self.correction_epilog(
                sum_consumer,
                sSum,
                mma_corr_consumer,
                tOtO_staged,
                mOut,
                row0 + t_local,
                thread_idx % self.heads,
                t_local < n,
                out_scale,
                thread_idx,
            )

        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tmem.relinquish_alloc_permit()
        tmem.free(tmem_ptr)

    @cute.jit
    def softmax_step(
        self,
        not_first,
        words,
        row_max,
        row_sum,
        scale_log2,
        tStS,
        mma_s_consumer,
        p_mma_producer,
        s_corr_producer,
        thread_idx,
    ):
        s_handle = mma_s_consumer.wait_and_advance()
        tStS_slice = tStS[(None, None), 0, 0, s_handle.index]
        tScS_slice = cute.make_identity_tensor((128, self.qk_mma_tiler[1]))
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), self.qk_acc_dtype
        )
        tmem_tiled_load = tcgen05.make_tmem_copy(tmem_load_atom, tStS_slice)
        thr_load = tmem_tiled_load.get_slice(thread_idx)
        tTMEM_LOADtS = thr_load.partition_S(tStS_slice)
        tTMEM_LOADcS = thr_load.partition_D(tScS_slice)
        tTMEM_LOADrS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, self.qk_acc_dtype)
        old_row_max = row_max
        cute.copy(tmem_tiled_load, tTMEM_LOADtS, tTMEM_LOADrS)
        cute.arch.fence_view_async_tmem_load()
        s_handle.release()
        # keys the row did not select score -inf
        for i in cutlass.range_constexpr(cute.size(tTMEM_LOADrS)):
            k = tTMEM_LOADcS[i][1]
            w = words[3]
            if k < 96:
                w = words[2]
            if k < 64:
                w = words[1]
            if k < 32:
                w = words[0]
            if (w >> Uint32(k % 32)) & Uint32(1) == Uint32(0):
                tTMEM_LOADrS[i] = -Float32.inf
        row_max = tTMEM_LOADrS.load().reduce(cute.ReductionOp.MAX, row_max, 0)
        row_max_safe = row_max
        if row_max == -Float32.inf:
            row_max_safe = Float32(0.0)
        if cutlass.const_expr(self.rescale_threshold > 0.0):
            # Let the reference max lag while it grows by less than 2^threshold: the correction
            # warps then skip rescaling the output, and P stays below 2^threshold.
            if not_first and old_row_max != -Float32.inf:
                if (old_row_max - row_max_safe) * scale_log2 >= -self.rescale_threshold:
                    row_max = old_row_max
                    row_max_safe = old_row_max
        # stats (old max, new max) for the correction warps, beside the probabilities in TMEM
        stats_handle = s_corr_producer.acquire_and_advance()
        tile_p_fp32 = self.qk_mma_tiler[1] // 2  # 16-bit P occupies the first half of the columns
        stats_layout = cute.composition(
            tStS_slice.layout, cute.make_layout((tStS_slice.shape[0], 2))
        )
        stats_c_layout = cute.composition(
            tScS_slice.layout, cute.make_layout((tScS_slice.shape[0], 2))
        )
        tOtStats = cute.make_tensor(tStS_slice.iterator + tile_p_fp32, stats_layout)
        tOcStats = cute.make_tensor(tScS_slice.iterator, stats_c_layout)
        st_stats = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(2)), self.qk_acc_dtype
            ),
            tOtStats,
        )
        thr_st_stats = st_stats.get_slice(thread_idx)
        rStats = cute.make_rmem_tensor(thr_st_stats.partition_S(tOcStats).shape, self.qk_acc_dtype)
        rStats[0] = old_row_max
        rStats[1] = row_max_safe
        cute.copy(st_stats, rStats, thr_st_stats.partition_D(tOtStats))
        cute.arch.fence_view_async_tmem_store()
        stats_handle.commit()

        minus_max = (Float32(0.0) - row_max_safe) * scale_log2 + Float32(self.p_scale_log2)
        p_handle = p_mma_producer.acquire_and_advance()
        frg = 32
        cnt = cute.size(tTMEM_LOADrS) // frg
        rS = cute.logical_divide(tTMEM_LOADrS, cute.make_layout(frg))
        rP = cute.make_rmem_tensor(tTMEM_LOADrS.shape, self.dtype)
        rP_frg = cute.logical_divide(rP, cute.make_layout(frg))
        for jj in cutlass.range_constexpr(cnt):
            for k in cutlass.range_constexpr(0, frg, 2):
                rS[k, jj], rS[k + 1, jj] = cute.arch.fma_packed_f32x2(
                    (rS[k, jj], rS[k + 1, jj]), (scale_log2, scale_log2), (minus_max, minus_max)
                )
                rS[k, jj] = cute.math.exp2(rS[k, jj], fastmath=True)
                rS[k + 1, jj] = cute.math.exp2(rS[k + 1, jj], fastmath=True)
            rP_frg[None, jj].store(rS[None, jj].load().to(self.dtype))
        st_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(32)), self.qk_acc_dtype)
        tStS_P = cute.make_tensor(
            tStS_slice.iterator,
            cute.composition(
                tStS_slice.layout, cute.make_layout((tStS_slice.shape[0], tile_p_fp32))
            ),
        )
        tScS_P = cute.make_tensor(
            tScS_slice.iterator,
            cute.composition(
                tScS_slice.layout, cute.make_layout((tScS_slice.shape[0], tile_p_fp32))
            ),
        )
        st_p = tcgen05.make_tmem_copy(st_atom, tStS_P)
        thr_st = st_p.get_slice(thread_idx)
        tTMEM_STOREtP = thr_st.partition_D(tStS_P)
        tTMEM_STOREcS = thr_st.partition_S(tScS_P)
        rP32 = cute.make_tensor(
            cute.recast_ptr(rP.iterator, dtype=self.qk_acc_dtype), tTMEM_STOREcS.shape
        )
        cute.copy(st_p, rP32, tTMEM_STOREtP)
        cute.arch.fence_view_async_tmem_store()
        p_handle.commit()

        acc_scale = cute.math.exp2(scale_log2 * (old_row_max - row_max_safe), fastmath=True)
        row_sum *= acc_scale
        s0 = (row_sum, Float32(0.0))
        s1 = (Float32(0.0), Float32(0.0))
        s2 = (Float32(0.0), Float32(0.0))
        s3 = (Float32(0.0), Float32(0.0))
        q4 = cute.size(tTMEM_LOADrS) // 4
        rS4 = cute.logical_divide(tTMEM_LOADrS, cute.make_layout(q4))
        for k in cutlass.range_constexpr(0, q4, 2):
            s0 = cute.arch.add_packed_f32x2(s0, (rS4[k, 0], rS4[k + 1, 0]))
            s1 = cute.arch.add_packed_f32x2(s1, (rS4[k, 1], rS4[k + 1, 1]))
            s2 = cute.arch.add_packed_f32x2(s2, (rS4[k, 2], rS4[k + 1, 2]))
            s3 = cute.arch.add_packed_f32x2(s3, (rS4[k, 3], rS4[k + 1, 3]))
        s0 = cute.arch.add_packed_f32x2(s0, s1)
        s2 = cute.arch.add_packed_f32x2(s2, s3)
        s0 = cute.arch.add_packed_f32x2(s0, s2)
        row_sum = s0[0] + s0[1]
        return row_max, row_sum, mma_s_consumer, p_mma_producer, s_corr_producer

    @cute.jit
    def softmax_step_chunked(
        self,
        not_first,
        words,
        row_max,
        row_sum,
        scale_log2,
        tStS,
        mma_s_consumer,
        p_mma_producer,
        s_corr_producer,
        thread_idx,
    ):
        """Run ``softmax_step`` as dynamic loops over the tile's four 32-key chunks.

        Performs one pass of TMEM loads for the row maximum, emits stats, then a second pass of
        loads for the probabilities, storing each chunk's 16-bit P behind chunks already read.
        """
        ch = 32
        s_handle = mma_s_consumer.wait_and_advance()
        tStS_slice = tStS[(None, None), 0, 0, s_handle.index]
        ld_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(ch)), Float32)
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, cute.local_tile(tStS_slice, (128, ch), (0, 0)))
        thr_ld = tiled_ld.get_slice(thread_idx)
        cS = thr_ld.partition_D(cute.make_identity_tensor((128, ch)))
        r = cute.make_rmem_tensor(cS.shape, self.qk_acc_dtype)
        m0, m1, m2, m3 = words
        old_row_max = row_max
        keep0 = Float32(0.0)
        keep1 = Float32(0.0)
        settled = False
        if cutlass.const_expr(self.rescale_threshold > 0.0 and self.lag_bound):
            # Reuse the old row maximum when all unmasked scores stay within the rescale threshold.
            # Fall back to the masked pass when that bound fails or on a row's first tile.
            lag = Uint32(cute.arch.vote_ballot_sync(not_first & (old_row_max != -Float32.inf)))
            if lag == Uint32(0xFFFFFFFF):
                bound = old_row_max
                for c in cutlass.range(4, unroll=1):
                    cute.copy(
                        tiled_ld,
                        thr_ld.partition_S(cute.local_tile(tStS_slice, (128, ch), (0, c))),
                        r,
                    )
                    cute.arch.fence_view_async_tmem_load()
                    if c == 2:
                        keep0 = r[0]
                        keep1 = r[1]
                    bound = r.load().reduce(cute.ReductionOp.MAX, bound, 0)
                ok = (old_row_max - bound) * scale_log2 >= -self.rescale_threshold
                settled = Uint32(cute.arch.vote_ballot_sync(ok)) == Uint32(0xFFFFFFFF)
        row_max_safe = old_row_max
        if not settled:
            for c in cutlass.range(4, unroll=1):
                cute.copy(
                    tiled_ld, thr_ld.partition_S(cute.local_tile(tStS_slice, (128, ch), (0, c))), r
                )
                cute.arch.fence_view_async_tmem_load()
                w = _sel(c == 1, m1, m0)
                w = _sel(c == 2, m2, w)
                w = _sel(c == 3, m3, w)
                for i in cutlass.range_constexpr(cute.size(r)):
                    if (w >> Uint32(cS[i][1])) & Uint32(1) == Uint32(0):
                        r[i] = -Float32.inf
                if c == 2:
                    keep0 = r[0]
                    keep1 = r[1]
                row_max = r.load().reduce(cute.ReductionOp.MAX, row_max, 0)
            row_max_safe = row_max
            if row_max == -Float32.inf:
                row_max_safe = Float32(0.0)
            if cutlass.const_expr(self.rescale_threshold > 0.0):
                if not_first and old_row_max != -Float32.inf:
                    if (old_row_max - row_max_safe) * scale_log2 >= -self.rescale_threshold:
                        row_max = old_row_max
                        row_max_safe = old_row_max
        stats_handle = s_corr_producer.acquire_and_advance()
        tile_p_fp32 = self.qk_mma_tiler[1] // 2
        tScS_slice = cute.make_identity_tensor((128, self.qk_mma_tiler[1]))
        stats_layout = cute.composition(
            tStS_slice.layout, cute.make_layout((tStS_slice.shape[0], 2))
        )
        stats_c_layout = cute.composition(
            tScS_slice.layout, cute.make_layout((tScS_slice.shape[0], 2))
        )
        tOtStats = cute.make_tensor(tStS_slice.iterator + tile_p_fp32, stats_layout)
        tOcStats = cute.make_tensor(tScS_slice.iterator, stats_c_layout)
        st_stats = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(2)), self.qk_acc_dtype
            ),
            tOtStats,
        )
        thr_st_stats = st_stats.get_slice(thread_idx)
        rStats = cute.make_rmem_tensor(thr_st_stats.partition_S(tOcStats).shape, self.qk_acc_dtype)
        rStats[0] = old_row_max
        rStats[1] = row_max_safe
        cute.copy(st_stats, rStats, thr_st_stats.partition_D(tOtStats))
        cute.arch.fence_view_async_tmem_store()
        stats_handle.commit()

        minus_max = (Float32(0.0) - row_max_safe) * scale_log2 + Float32(self.p_scale_log2)
        p_handle = p_mma_producer.acquire_and_advance()
        tStS_P = cute.make_tensor(
            tStS_slice.iterator,
            cute.composition(
                tStS_slice.layout, cute.make_layout((tStS_slice.shape[0], tile_p_fp32))
            ),
        )
        pch = ch // 2  # a chunk's 16-bit P in fp32 columns
        st_atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(pch)), Float32)
        st_p = tcgen05.make_tmem_copy(st_atom, cute.local_tile(tStS_P, (128, pch), (0, 0)))
        thr_st = st_p.get_slice(thread_idx)
        cP = thr_st.partition_S(cute.make_identity_tensor((128, pch)))
        rP = cute.make_rmem_tensor(cS.shape, self.dtype)
        rP32 = cute.make_tensor(cute.recast_ptr(rP.iterator, dtype=Float32), cP.shape)
        acc_scale = cute.math.exp2(scale_log2 * (old_row_max - row_max_safe), fastmath=True)
        # chunk c's probabilities sum into its own pair of chains (chunk 0's from the rescaled
        # running sum), combined as ``softmax_step`` combines its four quarters
        q0a, q0b, q1a, q1b = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        q2a, q2b, q3a, q3b = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        for c in cutlass.range(4, unroll=1):
            cute.copy(
                tiled_ld, thr_ld.partition_S(cute.local_tile(tStS_slice, (128, ch), (0, c))), r
            )
            cute.arch.fence_view_async_tmem_load()
            if c == 2:
                r[0] = keep0
                r[1] = keep1
            w = _sel(c == 1, m1, m0)
            w = _sel(c == 2, m2, w)
            w = _sel(c == 3, m3, w)
            for i in cutlass.range_constexpr(cute.size(r)):
                if (w >> Uint32(cS[i][1])) & Uint32(1) == Uint32(0):
                    r[i] = -Float32.inf
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.fma_packed_f32x2(
                    (r[k], r[k + 1]), (scale_log2, scale_log2), (minus_max, minus_max)
                )
                r[k] = cute.math.exp2(r[k], fastmath=True)
                r[k + 1] = cute.math.exp2(r[k + 1], fastmath=True)
            rP.store(r.load().to(self.dtype))
            cute.copy(st_p, rP32, thr_st.partition_D(cute.local_tile(tStS_P, (128, pch), (0, c))))
            t = (_sel(c == 0, row_sum * acc_scale, Float32(0.0)), Float32(0.0))
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                t = cute.arch.add_packed_f32x2(t, (r[k], r[k + 1]))
            q0a, q0b = _sel(c == 0, t[0], q0a), _sel(c == 0, t[1], q0b)
            q1a, q1b = _sel(c == 1, t[0], q1a), _sel(c == 1, t[1], q1b)
            q2a, q2b = _sel(c == 2, t[0], q2a), _sel(c == 2, t[1], q2b)
            q3a, q3b = _sel(c == 3, t[0], q3a), _sel(c == 3, t[1], q3b)
        cute.arch.fence_view_async_tmem_store()
        p_handle.commit()
        s_handle.release()

        s01 = cute.arch.add_packed_f32x2((q0a, q0b), (q1a, q1b))
        s23 = cute.arch.add_packed_f32x2((q2a, q2b), (q3a, q3b))
        s0 = cute.arch.add_packed_f32x2(s01, s23)
        row_sum = s0[0] + s0[1]
        return row_max, row_sum, mma_s_consumer, p_mma_producer, s_corr_producer

    @cute.jit
    def correction_rescale(
        self, tStS, s_corr_consumer, mma_o_consumer, tOtO_staged, scale_log2, thread_idx
    ):
        stats_handle = s_corr_consumer.wait_and_advance()
        tStS_slice = tStS[(None, None), 0, 0, stats_handle.index]
        tScS_slice = cute.make_identity_tensor((128, self.qk_mma_tiler[1]))
        tile_p_fp32 = self.qk_mma_tiler[1] // 2
        stats_layout = cute.composition(
            tStS_slice.layout, cute.make_layout((tStS_slice.shape[0], 2))
        )
        stats_c_layout = cute.composition(
            tScS_slice.layout, cute.make_layout((tScS_slice.shape[0], 2))
        )
        tOtStats = cute.make_tensor(tStS_slice.iterator + tile_p_fp32, stats_layout)
        tOcStats = cute.make_tensor(tScS_slice.iterator, stats_c_layout)
        ld_stats = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(2)), self.qk_acc_dtype
            ),
            tOtStats,
        )
        thr_ld_stats = ld_stats.get_slice(thread_idx)
        rStats = cute.make_rmem_tensor(thr_ld_stats.partition_D(tOcStats).shape, self.qk_acc_dtype)
        cute.copy(ld_stats, thr_ld_stats.partition_S(tOtStats), rStats)
        scale = cute.math.exp2(scale_log2 * (rStats[0] - rStats[1]), fastmath=True)
        # The stats loaded before the release lets the softmax warps reuse their columns.
        cute.arch.fence_view_async_tmem_load()
        stats_handle.release()
        o_handle = mma_o_consumer.wait_and_advance()
        should = True
        if cutlass.const_expr(self.rescale_threshold > 0.0):
            should = cute.arch.vote_any_sync(scale != Float32(1.0))
        if should:
            self._rescale_o(tOtO_staged, scale, thread_idx)
        o_handle.release()
        return mma_o_consumer, s_corr_consumer

    @cute.jit
    def _rescale_o(self, tOtO_staged, scale, thread_idx):
        epi_tile = (128, 128)
        for it in cutlass.range(self.iterations_pv, unroll_full=True):
            tOtO = tOtO_staged[(None, None), 0, 0, it]
            tOtO_epi = cute.zipped_divide(tOtO, epi_tile)
            cO_epi = cute.zipped_divide(cute.make_identity_tensor((128, 128)), epi_tile)
            ld = tcgen05.make_tmem_copy(
                cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(16)), self.pv_acc_dtype),
                tOtO_epi,
            )
            st = tcgen05.make_tmem_copy(
                cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(16)), self.pv_acc_dtype),
                tOtO_epi,
            )
            thr_ld = ld.get_slice(thread_idx)
            thr_st = st.get_slice(thread_idx)
            tLtO = thr_ld.partition_S(tOtO_epi)
            tLcO = thr_ld.partition_D(cO_epi)
            tStO = thr_st.partition_D(tOtO_epi)
            rO = cute.make_rmem_tensor_like(
                cute.append(
                    cute.make_layout(tLcO[None, 0, 0].shape),
                    cute.make_layout(2, stride=cute.size(tLcO[None, 0, 0].shape)),
                ),
                self.pv_acc_dtype,
            )
            cute.copy(ld, tLtO[None, 0, 0], rO[None, 0])
            n_ld = cute.size(tLtO, mode=[1])
            for i in cutlass.range(1, n_ld, unroll_full=True):
                cute.copy(ld, tLtO[None, i, 0], rO[None, i % 2])
                for e in cutlass.range(0, cute.size(rO, mode=[0]), 2, unroll_full=True):
                    rO[e, (i - 1) % 2], rO[e + 1, (i - 1) % 2] = cute.arch.mul_packed_f32x2(
                        (rO[e, (i - 1) % 2], rO[e + 1, (i - 1) % 2]), (scale, scale)
                    )
                cute.copy(st, rO[None, (i - 1) % 2], tStO[None, i - 1, 0])
            for e in cutlass.range(0, cute.size(rO, mode=[0]), 2, unroll_full=True):
                rO[e, (n_ld - 1) % 2], rO[e + 1, (n_ld - 1) % 2] = cute.arch.mul_packed_f32x2(
                    (rO[e, (n_ld - 1) % 2], rO[e + 1, (n_ld - 1) % 2]), (scale, scale)
                )
            cute.copy(st, rO[None, (n_ld - 1) % 2], tStO[None, n_ld - 1, 0])
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def correction_epilog(
        self,
        sum_consumer,
        sSum,
        mma_o_consumer,
        tOtO_staged,
        mOut,
        out_row,
        head,
        valid,
        out_scale,
        thread_idx,
    ):
        sum_handle = sum_consumer.wait_and_advance()
        row_sum = sSum[thread_idx]
        cute.arch.fence_view_async_shared()
        sum_handle.release()
        scale = Float32(0.0)
        if row_sum != Float32(0.0) and row_sum == row_sum:
            scale = out_scale / row_sum
        o_handle = mma_o_consumer.wait_and_advance()
        epi_tile = (128, 128)
        for it in cutlass.range(self.iterations_pv):
            tOtO = tOtO_staged[(None, None), 0, 0, it]
            tOtO_epi = cute.zipped_divide(tOtO, epi_tile)
            # this row's 128 output columns of stage `it`, 16-byte aligned
            g_row = cute.make_tensor(
                cute.make_ptr(
                    self.out_dtype,
                    (
                        mOut.iterator
                        + Int64(out_row) * Int64(mOut.stride[0])
                        + head * self.head_dim
                        + it * 128
                    ).toint(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                cute.make_layout((128, 128), stride=(0, 1)),
            )
            g_epi = cute.zipped_divide(g_row, epi_tile)
            ld = tcgen05.make_tmem_copy(
                cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.pv_acc_dtype
                ),
                tOtO_epi,
            )
            thr_ld = ld.get_slice(thread_idx)
            tLtO = thr_ld.partition_S(tOtO_epi)
            tLgO = thr_ld.partition_D(g_epi)
            for i in cutlass.range(cute.size(tLtO, mode=[1]), unroll_full=True):
                rO = cute.make_rmem_tensor(tLgO[None, i, 0].shape, self.pv_acc_dtype)
                cute.copy(ld, tLtO[None, i, 0], rO)
                for e in cutlass.range(0, cute.size(rO), 2, unroll_full=True):
                    rO[e], rO[e + 1] = cute.arch.mul_packed_f32x2(
                        (rO[e], rO[e + 1]), (scale, scale)
                    )
                rOb = cute.make_rmem_tensor(rO.shape, self.out_dtype)
                rOb.store(rO.load().to(self.out_dtype))
                if valid:
                    cute.autovec_copy(rOb, tLgO[None, i, 0])
        o_handle.release()
        return mma_o_consumer, sum_consumer


SparseCtxFmhaSm100.kernel.set_name_prefix(
    SparseCtxFmhaSm100.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)

#: Kernel options: a reference maximum that lags by up to 2^8, ten K/V stages with two in flight
#: per load warp, the softmax step in 32-key chunks.
DEFAULT_CONFIG = dict(
    rescale_threshold=8.0,
    kv_stages=10,
    load_warps=3,
    depth=2,
    use_pdl=True,
    rolled=0,
    chunked=True,
    lag_bound=True,
)


def supports(heads: int, head_dim: int) -> bool:
    """Whether the kernel takes `heads` query heads per KV head of `head_dim` elements."""
    return (
        0 < heads <= 128
        and 128 % heads == 0
        and head_dim % 128 == 0
        and 2 * _BN + head_dim <= _TMEM_COLS
    )


def rows_per_item(heads: int) -> int:
    """Rows of an item: a CTA pair's 256-row tile over `heads` query heads per KV head."""
    return 256 // heads


@functools.cache
def _compile(heads: int, head_dim: int, options: tuple):
    sym, sym64 = cute.sym_int, cute.sym_int64
    mk = cute.runtime.make_fake_tensor

    def matrix(dtype, divisibility, align):
        stride = sym64(divisibility=divisibility) if divisibility > 1 else sym64()
        return mk(dtype, (sym(), sym()), stride=(stride, 1), assumed_align=align)

    def vector(dtype):
        return mk(dtype, (sym(),), stride=(1,), assumed_align=4)

    return cute.compile(
        SparseCtxFmhaSm100(heads, head_dim, cutlass.Float16, cutlass.BFloat16, **dict(options)),
        matrix(cutlass.Float16, 8, 16),
        matrix(cutlass.BFloat16, 8, 16),
        Int64(0),
        vector(Int32),
        vector(Int32),
        matrix(Int32, 1, 4),
        matrix(Int32, 1, 4),
        matrix(Int32, 1, 4),
        vector(Int32),
        vector(Float32),
        Int32(1),
        Float32(1.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def compiled(heads: int, head_dim: int, **config):
    """Compile and cache the kernel for this head geometry and effective options."""
    opts = {**DEFAULT_CONFIG, **config}
    if "use_pdl" not in config:
        opts["use_pdl"] = bool(opts["use_pdl"] and get_env_enable_pdl())
    else:
        opts["use_pdl"] = bool(opts["use_pdl"])
    return _compile(heads, head_dim, tuple(sorted(opts.items())))


# Integer arguments and the int32 tables a pass slices at any item are not specialized.
@triton.jit(
    do_not_specialize=[
        "item_row0",
        "item_rows",
        "item_kv_base",
        "union",
        "union_stride",
        "union_count",
        "bits",
        "bits_stride",
        "list_stride",
        "mask_stride",
        "kv_heads",
        "v_offset",
    ]
)
def _pack_kernel(
    item_row0,
    item_rows,
    item_kv_base,
    union,
    union_stride,
    union_count,
    bits,
    bits_stride,
    k_rows,
    v_rows,
    list_stride,
    mask,
    mask_stride,
    tiles,
    kv_heads,
    v_offset,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    count = tl.load(union_count + i)
    n_tiles = tl.maximum(tl.cdiv(count, BLOCK), 1)
    if j == 0:
        tl.store(tiles + i, n_tiles)
    kv_row0 = tl.load(item_kv_base + i)
    r = tl.arange(0, ROWS)
    valid = r < tl.load(item_rows + i)
    first = tl.load(item_row0 + i).to(tl.int64)
    w = tl.arange(0, BLOCK // 32)
    # The item's key tiles, shared by its programs.
    for t in range(j, n_tiles, tl.num_programs(1)):
        e = t * BLOCK + tl.arange(0, BLOCK)
        ok = e < count
        pos = tl.load(union + i * union_stride + e, mask=ok, other=0)
        row = (kv_row0 + pos) * kv_heads
        tl.store(k_rows + i * list_stride + e, tl.where(ok, row, _PAD))
        tl.store(v_rows + i * list_stride + e, tl.where(ok, row + v_offset, _PAD))
        word = tl.load(
            bits + (first + r)[:, None] * bits_stride + (pos >> 5)[None, :],
            mask=valid[:, None] & ok[None, :],
            other=0,
        )
        member = tl.reshape((word >> (pos & 31)[None, :]) & 1, [ROWS, BLOCK // 32, 32])
        # Distinct bits: their sum is their OR.
        words = tl.sum(member << tl.arange(0, 32)[None, None, :], axis=2)
        tl.store(
            mask
            + i * mask_stride
            + t * (ROWS * (BLOCK // 32))
            + r[:, None] * (BLOCK // 32)
            + w[None, :],
            words,
        )
