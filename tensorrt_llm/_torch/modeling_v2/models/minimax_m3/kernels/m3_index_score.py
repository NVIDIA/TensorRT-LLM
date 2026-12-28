# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# Vendored from vLLM (Apache-2.0):
# https://github.com/vllm-project/vllm/blob/6f91edf96d3f3272945809c04702380053bff4de/vllm/models/minimax_m3/nvidia/ops/index_decode_score.py
"""MiniMax-M3 index decode block scorer (CuTe DSL, Blackwell) with its pre-wait schedule.

The kernel of ``tensorrt_llm/_torch/attention/kernels/blackwell/minimax_m3_index_decode_score.py`` (the same scores, bit
for bit) with four schedule options a target compiles in:

* ``prefetch_old``: before the grid-dependency wait, the TMA warp L2-prefetches this CTA's index-K pages that hold only
  tokens older than this step (the producer ahead writes only this step's tokens), up to ``prefetch_depth`` blocks per
  CTA (0 = all of them).
* ``early_issue``: the TMA warp reads a ``seq_lens`` hint and its first page id before the wait and issues the Q tile
  and the first K tile right after it. The tiles are read after the wait, so their contents are final; the block table
  is only written between graph replays, so the early page id is the right one whenever the block is valid. A CTA
  whose early tiles lie past the request's true length drains them before it exits.
* ``prestage_old`` (with ``early_issue``; ``IndexScoreRunner.PRESTAGE_OLD``): when the CTA's first block holds only
  tokens older than this step (block < (seq_lens hint - decode query length) / 128), its K tile is TMA-loaded into its
  stage before the wait; Q (and a first block that is not all old) is still loaded after it.
* ``early_trigger`` (``IndexScoreRunner.EARLY_TRIGGER``): every CTA releases the dependent block selector right after
  its setup, so the selector launches and makes its pre-wait reads while this grid scores; the selector still waits
  for this whole grid before it reads a score, so the scores and the selection are unchanged.

``IndexScoreRunner`` compiles neither of the last two; a target that does subclasses it with its own ``kernel_cache``.

Every kernel is compiled before the executor's warmup (``layers.prebuild_index_scorer``) through ``IndexScoreRunner``
and called through the target's ``m3_index_score`` entry.
"""

from pathlib import Path

import cutlass
import torch
from cuda.bindings.driver import CUstream
from cutlass import Float8E4M3FN, Float16, Float32, Int32, Int64, Uint32, cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims
from cutlass.utils.smem_allocator import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.cute_ptx_utils import (
    EVICT_FIRST,
    fp8x4_to_fp16x4,
    mma_sync,
    simple_tma_copy,
)
from tensorrt_llm._torch.kernels.blackwell.utils import (
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import cute_aot

__all__ = ["IndexDecodeScoreKernel", "IndexScoreRunner"]


@dsl_user_op
def _l2_prefetch_bulk(addr: Int64, size: Int32, *, loc=None, ip=None) -> None:
    """Prefetch ``size`` contiguous bytes (multiple of 16) at global ``addr`` into L2."""
    llvm.inline_asm(
        res=None,
        operands_=[Int64(addr).ir_value(loc=loc, ip=ip), Int32(size).ir_value(loc=loc, ip=ip)],
        asm_string="cp.async.bulk.prefetch.L2.global [$0], $1;",
        constraints="l,r",
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _fp8_to_f16_mma_fragments(src: cute.Tensor):
    """Split an FP8 ldmatrix fragment into the two FP16 k-fragments MMA wants."""
    src_elems = cute.size(src)
    src_u32 = cute.recast_tensor(src, Uint32)
    src_f16 = cute.make_rmem_tensor(src_elems, Float16)
    src_f16_u32 = cute.recast_tensor(src_f16, Uint32)
    # Packed conversion; faster and fewer SASS instructions than
    # src.load().to(Float16).
    for i in cutlass.range_constexpr(src_elems // 4):
        converted = fp8x4_to_fp16x4(src_u32[i])
        src_f16_u32[i * 2] = converted[0]
        src_f16_u32[i * 2 + 1] = converted[1]
    lower = cute.make_rmem_tensor(src_elems // 2, Float16)
    upper = cute.make_rmem_tensor(src_elems // 2, Float16)

    # FP8 ldmatrix yields four consecutive values along K. Split each group
    # into the lower two and upper two for the two FP16 MMA k-fragments.
    for i in cutlass.range_constexpr(src_elems // 2):
        lower[i] = src_f16[(i // 2) * 4 + i % 2]
        upper[i] = src_f16[(i // 2) * 4 + 2 + i % 2]
    return lower, upper


class IndexDecodeScoreKernel:
    """Per-block max index score for one decode step.

    Grid is (batch, split_k): CTA (b, s) walks KV blocks
    s, s + split_k, s + 2 * split_k, ... of request b and writes each block's
    score directly, so no cross-CTA reduction is needed. CTAs whose split_id
    exceeds the request's block count exit immediately.
    """

    BLOCK_K = 128
    BAR_MMA = 1
    num_stages = 2

    def __init__(
        self,
        dtype: type[cutlass.Numeric],
        num_heads: int,
        max_decode_query_len: int,
        split_k: int,
        head_dim: int = 128,
        prefetch_old: bool = False,
        early_issue: bool = False,
        prefetch_depth: int = 0,
        prestage_old: bool = False,
        early_trigger: bool = False,
    ):
        # prefetch_old: before the grid dependency wait, the TMA warp L2-prefetches this CTA's index-K pages that
        # hold only tokens older than this step (the predecessor writes only this step's tokens).
        self.prefetch_old = prefetch_old
        # early_issue: the TMA warp reads a seq_lens hint and this CTA's first page id before the grid dependency
        # wait, then issues the Q tile and the first K tile right after it, overlapping the post-wait seq_lens load.
        # The tiles are read after the wait, so their contents are final; the block table is only written between
        # graph replays, so the early page id is the right one whenever the block is valid. A CTA whose early tiles
        # turn out to lie past the request's true length drains them before exiting.
        self.early_issue = early_issue
        # prefetch_depth: blocks per CTA that prefetch_old covers (0 = all of them). Prefetching every older page at
        # large batches floods L2; the first few per CTA are the ones whose latency the pipeline cannot hide.
        self.prefetch_depth = prefetch_depth
        # prestage_old (with early_issue): when this CTA's first block holds only tokens older than this step, its K
        # tile is TMA-loaded into its stage BEFORE the grid dependency wait (the predecessor writes only this step's
        # tokens; the block table and the seq_lens hint are final before the grid starts). Q stays after the wait.
        self.prestage_old = prestage_old and early_issue
        # early_trigger: release the dependent block selector right after this CTA's setup (see the module docstring).
        self.early_trigger = early_trigger
        self.dtype = dtype
        self.num_heads = num_heads
        self.max_decode_query_len = max_decode_query_len
        self.split_k = split_k
        self.head_dim = head_dim

    def _swizzle_elems(self) -> int:
        """Elements spanned by one 128-byte swizzle atom."""
        return 128 * 8 // self.dtype.width

    def _sq_layout(self):
        """Composed SMEM layout for the Q tile, shared by the descriptor and the kernel."""
        elems = self._swizzle_elems()
        head_dim = self.head_dim
        block_q = self.num_heads * self.max_decode_query_len
        layout = cute.make_layout(
            (self.max_decode_query_len, self.num_heads, (elems, head_dim // elems)),
            stride=(elems, self.max_decode_query_len * elems, (1, block_q * elems)),
        )
        return cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, layout)

    def _sk_layout(self):
        """Composed SMEM layout for the pipelined K tiles."""
        elems = self._swizzle_elems()
        head_dim = self.head_dim
        block_k = self.BLOCK_K
        layout = cute.make_layout(
            (1, block_k, (elems, head_dim // elems), self.num_stages),
            stride=(0, elems, (1, block_k * elems), block_k * head_dim),
        )
        return cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, layout)

    @cute.jit
    def __call__(
        self,
        gQ: cute.Tensor,  # [bs * runtime_decode_query_len, num_heads, head_dim]
        gK_cache: cute.Tensor,  # [num_pages, page_size, head_dim]
        block_table: cute.Tensor,  # [bs, max_pages]
        score: cute.Tensor,  # [num_heads, bs * runtime_decode_query_len, max_pages]
        seq_lens: cute.Tensor,  # [bs]
        stream: CUstream,
    ):
        num_heads = self.num_heads
        head_dim = self.head_dim
        MAX_DQL = self.max_decode_query_len
        assert num_heads * MAX_DQL <= 32

        batch = seq_lens.shape[0]
        decode_query_len = gQ.shape[0] // batch
        grid = (batch, self.split_k, 1)
        block = (32 * 5, 1, 1)

        tma_g2s = cpasync.CopyBulkTensorTileG2SOp()
        elems = self._swizzle_elems()

        q_tma_atom, q_tma_tensor = cpasync.make_tiled_tma_atom(
            tma_g2s,
            cute.logical_divide(gQ, (None, None, elems)),
            self._sq_layout(),
            (MAX_DQL, num_heads, head_dim),
        )
        k_tma_atom, k_tma_tensor = cpasync.make_tiled_tma_atom(
            tma_g2s,
            cute.logical_divide(gK_cache, (None, None, elems)),
            self._sk_layout(),
            (1, self.BLOCK_K, head_dim),
        )

        self.kernel(
            q_tma_atom,
            q_tma_tensor,
            k_tma_atom,
            k_tma_tensor,
            gK_cache,
            block_table,
            score,
            seq_lens,
            decode_query_len,
        ).launch(grid=grid, block=block, stream=stream, use_pdl=TRTLLM_ENABLE_PDL)

    @cute.kernel
    def kernel(
        self,
        q_tma_atom: cute.CopyAtom,
        q_tma_tensor: cute.Tensor,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        gK_cache: cute.Tensor,
        block_table: cute.Tensor,
        score: cute.Tensor,
        seq_lens: cute.Tensor,
        decode_query_len,
    ):
        batch_id, split_id, _ = cute.arch.block_idx()
        _, split_k, _ = cute.arch.grid_dim()
        warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_id = cute.arch.lane_idx()

        NUM_HEADS = self.num_heads
        MAX_DQL = self.max_decode_query_len
        BLOCK_Q = NUM_HEADS * MAX_DQL
        BLOCK_K = self.BLOCK_K
        head_dim = self.head_dim
        dtype = self.dtype
        MMA_N = 8
        num_stages = self.num_stages
        Q_TILES = cute.ceil_div(BLOCK_Q, MMA_N)
        EPI_Q = Q_TILES * MMA_N

        sq_layout = self._sq_layout()
        sk_layout = self._sk_layout()

        smem = SmemAllocator()
        sK = smem.allocate_tensor(
            dtype,
            sk_layout.outer,
            byte_alignment=128,
            swizzle=sk_layout.inner,
        )[0, None, None, None]
        # sQ aliases the first K stage: Q is consumed into registers before the
        # first K tile is needed, so the two never overlap in time.
        sQ_tma = cute.make_tensor(sK[None, None, 0].iterator, layout=sq_layout.outer)
        # TMA sees Q as (query, head, dim) while ldmatrix consumes a flattened Q
        # column mode. The target profile keeps the rank-2 view even for
        # degenerate shapes such as MAX_DQL == 1.
        q_tma_elems = self._swizzle_elems()
        sQ = cute.coalesce(
            cute.group_modes(sQ_tma, 0, 2),
            target_profile=(BLOCK_Q, (q_tma_elems, head_dim // q_tma_elems)),
        )
        epi_buffer = smem.allocate_tensor(Float32, cute.make_layout((EPI_Q, 4)))

        tma_full_mbar = smem.allocate_array(Int64, num_stages)
        tma_empty_mbar = smem.allocate_array(Int64, num_stages)

        # Barrier init and descriptor prefetch do not depend on the predecessor
        # grid, so they are the work PDL can overlap. Every CTA runs them, even
        # the ones that own no blocks, since ownership is not known until
        # seq_lens is read below.
        if warp_id == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(num_stages):
                    cute.arch.mbarrier_init(tma_full_mbar + i, 1)
                    cute.arch.mbarrier_init(tma_empty_mbar + i, 128)
                cute.arch.mbarrier_init_fence()
        elif warp_id == 1:
            cpasync.prefetch_descriptor(q_tma_atom)
            cpasync.prefetch_descriptor(k_tma_atom)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.early_trigger):
            griddepcontrol_launch_dependents()

        if cutlass.const_expr(self.prefetch_old):
            if warp_id == 4:
                with cute.arch.elect_one():
                    seqlen0 = seq_lens[batch_id]
                    num_blocks0 = cute.ceil_div(seqlen0, BLOCK_K)
                    stable = (seqlen0 - decode_query_len) // BLOCK_K
                    if stable > num_blocks0:
                        stable = num_blocks0
                    if cutlass.const_expr(self.prefetch_depth > 0):
                        if stable > split_id + self.prefetch_depth * split_k:
                            stable = split_id + self.prefetch_depth * split_k
                    for block_id in range(split_id, stable, split_k):
                        page = block_table[batch_id, block_id]
                        _l2_prefetch_bulk(
                            gK_cache[page, None, None].iterator.toint().to(Int64),
                            Int32(BLOCK_K * head_dim * (dtype.width // 8)),
                        )

        # Without early_trigger there is no explicit launch_dependents: the only consumer is the block selector,
        # which reduces over every block this grid writes, so triggering it early leaves it resident and spinning in
        # its own wait. The implicit trigger as the CTAs exit still gives it the launch overlap.
        early_q = False
        if cutlass.const_expr(self.prestage_old):
            early_k = False
        early_page = Int32(0)
        if cutlass.const_expr(self.prestage_old):
            if warp_id == 4:
                seqlen_hint = seq_lens[batch_id]
                hint_blocks = cute.ceil_div(seqlen_hint, BLOCK_K)
                if hint_blocks > block_table.shape[1]:
                    hint_blocks = block_table.shape[1]
                if split_id < hint_blocks:
                    early_q = True
                    early_page = block_table[batch_id, split_id]
                    # Stage the first K tile now when every token of the block predates this step.
                    if split_id < (seqlen_hint - decode_query_len) // BLOCK_K:
                        early_k = True
                        cute.arch.mbarrier_wait(tma_empty_mbar + 1 % num_stages, 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                tma_full_mbar + 1 % num_stages,
                                BLOCK_K * head_dim * (dtype.width // 8),
                            )
                        simple_tma_copy(
                            k_tma_atom,
                            k_tma_tensor[early_page, None, None],
                            sK[None, None, 1 % num_stages],
                            tma_full_mbar + 1 % num_stages,
                            cache_policy=EVICT_FIRST,
                        )
        elif cutlass.const_expr(self.early_issue):
            if warp_id == 4:
                hint_blocks = cute.ceil_div(seq_lens[batch_id], BLOCK_K)
                if hint_blocks > block_table.shape[1]:
                    hint_blocks = block_table.shape[1]
                if split_id < hint_blocks:
                    early_q = True
                    early_page = block_table[batch_id, split_id]

        griddepcontrol_wait()

        if cutlass.const_expr(self.prestage_old):
            if warp_id == 4:
                if early_q:
                    gQ_early = cute.local_tile(
                        cute.domain_offset((batch_id * decode_query_len, 0, 0), q_tma_tensor),
                        tiler=(MAX_DQL, NUM_HEADS, head_dim),
                        coord=(0, 0, 0),
                    )
                    cute.arch.mbarrier_wait(tma_empty_mbar, 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            tma_full_mbar, BLOCK_Q * head_dim * (dtype.width // 8)
                        )
                    simple_tma_copy(q_tma_atom, gQ_early, sQ_tma, tma_full_mbar)
                    if not early_k:
                        cute.arch.mbarrier_wait(tma_empty_mbar + 1 % num_stages, 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                tma_full_mbar + 1 % num_stages,
                                BLOCK_K * head_dim * (dtype.width // 8),
                            )
                        simple_tma_copy(
                            k_tma_atom,
                            k_tma_tensor[early_page, None, None],
                            sK[None, None, 1 % num_stages],
                            tma_full_mbar + 1 % num_stages,
                            cache_policy=EVICT_FIRST,
                        )
        elif cutlass.const_expr(self.early_issue):
            if warp_id == 4:
                if early_q:
                    gQ_early = cute.local_tile(
                        cute.domain_offset((batch_id * decode_query_len, 0, 0), q_tma_tensor),
                        tiler=(MAX_DQL, NUM_HEADS, head_dim),
                        coord=(0, 0, 0),
                    )
                    cute.arch.mbarrier_wait(tma_empty_mbar, 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            tma_full_mbar, BLOCK_Q * head_dim * (dtype.width // 8)
                        )
                    simple_tma_copy(q_tma_atom, gQ_early, sQ_tma, tma_full_mbar)
                    cute.arch.mbarrier_wait(tma_empty_mbar + 1 % num_stages, 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            tma_full_mbar + 1 % num_stages, BLOCK_K * head_dim * (dtype.width // 8)
                        )
                    simple_tma_copy(
                        k_tma_atom,
                        k_tma_tensor[early_page, None, None],
                        sK[None, None, 1 % num_stages],
                        tma_full_mbar + 1 % num_stages,
                        cache_policy=EVICT_FIRST,
                    )

        # seq_lens must be read after the wait. It is a graph-stable buffer that
        # on_update_kv_lens patches every step, and num_blocks bounds an unmasked
        # block_table load and an unmasked score store, so a stale length is an
        # out-of-bounds write rather than just a wrong answer.
        seqlen = seq_lens[batch_id]
        num_blocks = cute.ceil_div(seqlen, BLOCK_K)

        if split_id < num_blocks:
            if warp_id == 4:
                # TMA warp
                tma_stage = 0
                tma_parity = 1
                first_block = split_id

                if not early_q:
                    gQ_tile = cute.local_tile(
                        cute.domain_offset((batch_id * decode_query_len, 0, 0), q_tma_tensor),
                        tiler=(MAX_DQL, NUM_HEADS, head_dim),
                        coord=(0, 0, 0),
                    )
                    cute.arch.mbarrier_wait(tma_empty_mbar, tma_parity)
                    with cute.arch.elect_one():
                        Q_size = BLOCK_Q * head_dim * (dtype.width // 8)
                        cute.arch.mbarrier_arrive_and_expect_tx(tma_full_mbar, Q_size)
                    # TMA bounds-checks rows when the runtime decode_query_len is
                    # below MAX_DQL; padded Q columns are masked before the stores.
                    simple_tma_copy(q_tma_atom, gQ_tile, sQ_tma, tma_full_mbar)

                tma_stage = (tma_stage + 1) % num_stages
                if tma_stage == 0:
                    tma_parity ^= 1

                if early_q:
                    # The first K tile was issued right after the wait.
                    first_block = split_id + split_k
                    tma_stage = (tma_stage + 1) % num_stages
                    if tma_stage == 0:
                        tma_parity ^= 1

                for block_id in range(first_block, num_blocks, split_k):
                    page_id = block_table[batch_id, block_id]
                    gK_tile = k_tma_tensor[page_id, None, None]
                    k_mbar = tma_full_mbar + tma_stage

                    cute.arch.mbarrier_wait(tma_empty_mbar + tma_stage, tma_parity)
                    with cute.arch.elect_one():
                        K_size = BLOCK_K * head_dim * (dtype.width // 8)
                        cute.arch.mbarrier_arrive_and_expect_tx(k_mbar, K_size)
                    simple_tma_copy(
                        k_tma_atom,
                        gK_tile,
                        sK[None, None, tma_stage],
                        k_mbar,
                        cache_policy=EVICT_FIRST,
                    )

                    tma_stage = (tma_stage + 1) % num_stages
                    if tma_stage == 0:
                        tma_parity ^= 1

            else:
                # MMA warps; each handles K[32, head_dim] @ Q[BLOCK_Q, head_dim].T
                sK_warp = cute.local_tile(sK, (32, head_dim, num_stages), (warp_id, 0, 0))
                q_start = seqlen - decode_query_len

                elems = 128 // dtype.width  # 16B
                MMA_K = 32 * 8 // dtype.width  # 32B

                # Pre-compute ldmatrix addresses.
                # sK loads a [16 x 16B] tile:
                #   ((16, (16B, 2), 1), (32 / 16, head_dim / 32B, num_stages))
                # sQ loads an [8 x 32B] tile:
                #   ((8, (16B, 4)), (BLOCK_Q / MMA_N, head_dim / 64B))
                sK_ldsm = cute.zipped_divide(sK_warp, (16, cute.make_layout((elems, 2)), 1))
                sQ_ldsm = cute.zipped_divide(sQ, (MMA_N, cute.make_layout((elems, 4))))

                # sK: (16B, (32 / 16, head_dim / 32B, num_stages))
                # sQ: (16B, (BLOCK_Q / MMA_N, head_dim / 64B))
                sK_ldsm = sK_ldsm[(lane_id % 16, (None, lane_id // 16), 0), None]
                sQ_ldsm = sQ_ldsm[(lane_id % MMA_N, (None, lane_id // 8)), None]

                ldsm_op = warp.LdMatrix8x8x16bOp(num_matrices=4)
                ldsm_atom = cute.make_copy_atom(ldsm_op, dtype)

                rQ = cute.make_rmem_tensor(
                    ((elems // 2, 2), head_dim // (MMA_K * 2), Q_TILES), dtype
                )
                rK = cute.make_rmem_tensor((elems, 2, head_dim // MMA_K), dtype)
                rC = cute.make_rmem_tensor((4, 2, Q_TILES), Float32)

                if warp_id == 0:
                    cute.arch.mbarrier_wait(tma_full_mbar, 0)
                prims.barrier_cta_sync(self.BAR_MMA, thread_count=128)
                for q in cutlass.range_constexpr(Q_TILES):
                    cute.copy(ldsm_atom, sQ_ldsm[None, (q, None)], rQ[None, None, q])
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(tma_empty_mbar)

                tma_stage = 1 % self.num_stages
                tma_parity = 0
                if tma_stage == 0:
                    tma_parity ^= 1

                if cutlass.const_expr(dtype is Float8E4M3FN):
                    rQ_f16 = cute.make_rmem_tensor((4, head_dim // MMA_K, Q_TILES, 2), Float16)
                    q_lower, q_upper = _fp8_to_f16_mma_fragments(rQ)
                    rQ_f16[None, None, None, 0].store(q_lower.load())
                    rQ_f16[None, None, None, 1].store(q_upper.load())

                for block_id in range(split_id, num_blocks, split_k):
                    rC.fill(0.0)

                    if warp_id == 0:
                        cute.arch.mbarrier_wait(tma_full_mbar + tma_stage, tma_parity)
                    prims.barrier_cta_sync(self.BAR_MMA, thread_count=128)

                    for k in cutlass.range_constexpr(head_dim // MMA_K):
                        cute.copy(
                            ldsm_atom,
                            sK_ldsm[None, (None, k, tma_stage)],
                            rK[None, None, k],
                        )
                        for m in cutlass.range_constexpr(2):
                            if cutlass.const_expr(dtype is Float8E4M3FN):
                                rK_lower, rK_upper = _fp8_to_f16_mma_fragments(rK[None, m, k])
                                for n in cutlass.range_constexpr(Q_TILES):
                                    rC[None, m, n] = mma_sync(
                                        rK_lower,
                                        rQ_f16[None, k, n, 0],
                                        rC[None, m, n],
                                    )
                                    rC[None, m, n] = mma_sync(
                                        rK_upper,
                                        rQ_f16[None, k, n, 1],
                                        rC[None, m, n],
                                    )
                            else:
                                for n in cutlass.range_constexpr(Q_TILES):
                                    rC[None, m, n] = mma_sync(
                                        rK[None, m, k],
                                        rQ[(None, k % 2), k // 2, n],
                                        rC[None, m, n],
                                    )

                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(tma_empty_mbar + tma_stage)

                    k_start = block_id * BLOCK_K + warp_id * 32

                    for q in cutlass.range_constexpr(Q_TILES):
                        for i in cutlass.range_constexpr(4):
                            for j in cutlass.range_constexpr(2):
                                col = q * 8 + (lane_id % 4) * 2 + j
                                q_local_pos = col % MAX_DQL
                                q_pos = q_start + q_local_pos
                                k_pos = k_start + i * 8 + lane_id // 4
                                rC[q * 8 + i * 2 + j] = (
                                    rC[q * 8 + i * 2 + j] if q_pos >= k_pos else float("-inf")
                                )

                    for q in cutlass.range_constexpr(Q_TILES):
                        # Thread-local reduction along the BLOCK_K dim.
                        rScore = cute.make_rmem_tensor(2, Float32)
                        rScore.fill(float("-inf"))
                        for i in cutlass.range_constexpr(4):
                            rScore[0] = cute.arch.fmax(rScore[0], rC[i * 2 + 0 + q * 8])
                            rScore[1] = cute.arch.fmax(rScore[1], rC[i * 2 + 1 + q * 8])

                        # Warp reduction among lanes 0, 4, 8, 12, ...
                        for i in cutlass.range_constexpr(3):
                            offset = 4 << i
                            other0 = cute.arch.shuffle_sync_bfly(
                                rScore[0], offset=offset, mask=-1, mask_and_clamp=31
                            )
                            other1 = cute.arch.shuffle_sync_bfly(
                                rScore[1], offset=offset, mask=-1, mask_and_clamp=31
                            )
                            rScore[0] = cute.arch.fmax(rScore[0], other0)
                            rScore[1] = cute.arch.fmax(rScore[1], other1)

                        if lane_id * 2 < MMA_N:
                            epi_buffer[q * MMA_N + lane_id * 2 + 0, warp_id] = rScore[0]
                            epi_buffer[q * MMA_N + lane_id * 2 + 1, warp_id] = rScore[1]
                    prims.barrier_cta_sync(self.BAR_MMA, thread_count=128)

                    head_id = lane_id // MAX_DQL
                    q_local_pos = lane_id - head_id * MAX_DQL
                    valid_q = head_id < NUM_HEADS and q_local_pos < decode_query_len
                    # Warp 1 writes the scores while warp 0 waits for the next tile.
                    if warp_id == 1 and lane_id < BLOCK_Q and valid_q:
                        final_score = epi_buffer[lane_id, 0]
                        for i in cutlass.range_constexpr(1, 4):
                            final_score = cute.arch.fmax(final_score, epi_buffer[lane_id, i])

                        t = batch_id * decode_query_len + q_local_pos
                        score[head_id, t, block_id] = final_score

                    tma_stage = (tma_stage + 1) % self.num_stages
                    if tma_stage == 0:
                        tma_parity ^= 1
        else:
            if cutlass.const_expr(self.early_issue):
                if warp_id == 4:
                    if early_q:
                        # Early tiles past the request's true length: let them land before the CTA exits.
                        cute.arch.mbarrier_wait(tma_full_mbar, 0)
                        cute.arch.mbarrier_wait(tma_full_mbar + 1 % num_stages, 0)


class IndexScoreRunner:
    """Compiled ``IndexDecodeScoreKernel`` variants, keyed by (index dtype, index heads, decode query length, head dim,
    split_k, early issue). Batch, query-token count, page count and block-table width stay symbolic, so one compile
    serves every decode step of its key. ``prefetch_old`` is always on; ``early`` also caps the prefetch at one block
    per CTA. ``PRESTAGE_OLD`` (with ``early``) and ``EARLY_TRIGGER`` hold for every key of a runner, so a runner that
    sets them carries its own ``kernel_cache``."""

    kernel_cache: dict = {}
    #: Compile ``prestage_old`` into the ``early`` kernels and ``early_trigger`` into every kernel.
    PRESTAGE_OLD = False
    EARLY_TRIGGER = False
    SUPPORTED_HEAD_DIM = 128  # capacity: fixed: the checkpoint's index head dim
    SUPPORTED_PAGE_SIZE = IndexDecodeScoreKernel.BLOCK_K
    # BLOCK_Q must fit one warp's worth of epilogue lanes.
    MAX_BLOCK_Q = 32  # capacity: fixed: the scorer's query tile
    EARLY_PREFETCH_DEPTH = 1

    @classmethod
    def is_supported(
        cls,
        *,
        q_dtype: torch.dtype,
        num_heads: int,
        head_dim: int,
        page_size: int,
        max_decode_query_len: int,
    ) -> bool:
        from tensorrt_llm._torch.kernels.blackwell.cute_ptx_utils import TORCH_TO_CUTE_DTYPE
        from tensorrt_llm._utils import is_sm_100f

        return (
            is_sm_100f()
            and q_dtype in TORCH_TO_CUTE_DTYPE
            and head_dim == cls.SUPPORTED_HEAD_DIM
            and page_size == cls.SUPPORTED_PAGE_SIZE
            and num_heads * max_decode_query_len <= cls.MAX_BLOCK_Q
            and max_decode_query_len >= 1
        )

    @classmethod
    def _compile(
        cls,
        q_dtype: torch.dtype,
        num_heads: int,
        max_decode_query_len: int,
        head_dim: int,
        split_k: int,
        early: bool,
    ) -> None:
        from tensorrt_llm._torch.kernels.blackwell.cute_ptx_utils import TORCH_TO_CUTE_DTYPE

        key = (q_dtype, num_heads, max_decode_query_len, head_dim, split_k, early)
        if key in cls.kernel_cache:
            return
        cute_dtype = TORCH_TO_CUTE_DTYPE[q_dtype]
        page_size = cls.SUPPORTED_PAGE_SIZE
        sym_total_tokens = cute.sym_int()
        sym_batch = cute.sym_int()

        # 16-element divisibility on every non-innermost stride is what the TMA descriptors for Q and K assume.
        def _sym_stride():
            return cute.sym_int64(divisibility=16)

        q_fake = cute.runtime.make_fake_tensor(
            cute_dtype,
            (sym_total_tokens, num_heads, head_dim),
            stride=(_sym_stride(), _sym_stride(), 1),
        )
        # The index-K pool may be coalesced with the main K/V cache (per-page stride above page_size * head_dim).
        k_fake = cute.runtime.make_fake_tensor(
            cute_dtype,
            (cute.sym_int(), page_size, head_dim),
            stride=(_sym_stride(), _sym_stride(), 1),
        )
        bt_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (sym_batch, cute.sym_int()), stride_order=(1, 0)
        )
        # The target passes a transposed view of the [heads, blocks, tokens] selector buffer.
        score_fake = cute.runtime.make_fake_tensor(
            cutlass.Float32,
            (num_heads, sym_total_tokens, cute.sym_int()),
            stride=(cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
        )
        sl_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (sym_batch,), stride_order=(0,)
        )
        fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        kernel = IndexDecodeScoreKernel(
            cute_dtype,
            num_heads,
            max_decode_query_len,
            split_k,
            head_dim,
            prefetch_old=True,
            early_issue=early,
            prefetch_depth=cls.EARLY_PREFETCH_DEPTH if early else 0,
            prestage_old=early and cls.PRESTAGE_OLD,
            early_trigger=cls.EARLY_TRIGGER,
        )
        # The two runner-wide options name the shipped object only when on (the base runner's names are unchanged).
        schedule = "".join(
            f" {name}"
            for name, on in (
                ("prestage_old", cls.PRESTAGE_OLD),
                ("early_trigger", cls.EARLY_TRIGGER),
            )
            if on
        )
        cls.kernel_cache[key] = cute_aot.compile_or_load(
            f"m3_index_score {key}{schedule}",
            lambda: cute.compile(
                kernel,
                q_fake,
                k_fake,
                bt_fake,
                score_fake,
                sl_fake,
                fake_stream,
                options="--enable-tvm-ffi",
            ),
            sources=_aot_sources(),
            tvm_ffi=True,
        )


def _aot_sources():
    """The ``sources`` of this module's shipped AOT objects: the Python files of the model family package (its
    targets and the family code they import) and of the shared Blackwell kernel helpers."""
    family = Path(__file__).resolve().parents[1]
    shared = cute_aot.BLACKWELL_DIR
    return cute_aot.py_files(str(family), str(shared))
