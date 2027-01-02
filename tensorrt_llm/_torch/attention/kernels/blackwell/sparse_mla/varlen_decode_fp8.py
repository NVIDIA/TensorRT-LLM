# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import functools
import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.arch import Arch
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.cutlass_dsl import BaseDSL, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from tensorrt_llm._torch.cute_dsl_barrier import cluster_pipeline
from tensorrt_llm._torch.kernels.blackwell.utils import wait_for_tmem_alloc

from ..mla.mla_helpers import (
    LOG2_E,
    MAX_SPLITS,
    MLAStaticTileScheduler,
    MLAStaticTileSchedulerParams,
    WorkTileInfo,
    compute_q_tile_layout,
    create_mla_static_tile_scheduler,
    create_mla_static_tile_scheduler_params,
)
from .cp_async import (
    bulk_copy_s2s,
    bulk_prefetch_l2,
    cluster_arrive,
    cluster_wait,
    cp_async_16_zfill,
    map_shared_rank,
    st_global_v8_b32,
)
from .runner import PAIR_BIT_0, STATE_WORDS, SparseMlaRunner
from .umma_issue import umma_2cta_f8

_P_SCALE = 448.0
_P_HEADROOM = 3
_P_LOW_SCALE = _P_SCALE / (2**_P_HEADROOM)


class _VarlenSparseMlaBaseFP8:
    """Warp-specialized FP8 MLA over lists of global KV pool rows.

    Each query token or pair is a separate batch entry. The K loader gathers
    64 keys per CTA with 16-byte asynchronous copies and zero-fills padding.
    The V warp assembles the latent blocks from both CTAs in shared memory.
    Two softmax groups alternate tiles and exchange their running statistics
    in tensor memory. A standalone reducer merges splits that do not fit in
    the resident grid.
    """

    def __init__(
        self,
        acc_dtype: type[cutlass.Numeric],
        mma_qk_tiler_mn: tuple[int, int],
        mma_pv_tiler_mn: tuple[int, int],
        max_active_clusters: int,
        num_heads: int = 128,
        seq_len_q: int = 1,
        reducer_d_tiles: int = 1,
        reducer_max_splits: int = MAX_SPLITS,
        load_k_stage: int = 3,
        load_v_stage: int = 2,
        reg_nums: tuple = (152, 152, 56),
        umma_ptx: bool = False,
    ) -> None:
        """Configure QK/PV tiles, pipeline depths, and split reduction."""
        self.latent_dim = 512
        self.rope_dim = 64
        self.acc_dtype = acc_dtype
        self.mma_qk_tiler_mn = mma_qk_tiler_mn
        self.mma_pv_tiler_mn = mma_pv_tiler_mn
        self.max_active_clusters = max_active_clusters
        if not 1 <= reducer_max_splits <= MAX_SPLITS:
            raise ValueError(
                f"reducer_max_splits must be in [1, {MAX_SPLITS}], got {reducer_max_splits}"
            )
        self.reducer_max_splits = reducer_max_splits
        self.num_heads = num_heads
        self.seq_len_q = seq_len_q
        self.k_stages = load_k_stage
        self.v_stages = load_v_stage
        # Issues each tile's QK and PV MMAs as single PTX blocks (umma_issue.umma_2cta_f8) instead
        # of one cute.gemm per MMA: through cute.gemm each MMA costs ~90 cycles of issue in the
        # MMA warps, about three times its execution (see _mma_qk_ptx).
        self.umma_ptx = umma_ptx
        (
            self.total_q_rows,
            self.num_q_tiles,
            self.tail_q_rows,
        ) = compute_q_tile_layout(num_heads, seq_len_q, mma_qk_tiler_mn[0])
        self.cluster_shape_mnk = (2, 1, 1)
        # When using 2 CTAs with m=128: warps 0-1 handle accumulation for first half [0, n/2),
        # while warps 2-3 handle accumulation for second half [n/2, n)
        self.warps_in_n = 2
        self.num_compute_warps = 4
        self.threads_per_warp = 32
        if reducer_d_tiles not in (1, 2, 4):
            raise ValueError(f"unsupported reducer_d_tiles={reducer_d_tiles}")
        self.reducer_d_tiles = reducer_d_tiles
        self.reducer_d_tile = self.latent_dim // reducer_d_tiles
        mma_qk_tiler_k = self.rope_dim * 2
        self.mma_qk_tiler = (
            self.mma_qk_tiler_mn[0],
            self.mma_qk_tiler_mn[1],
            mma_qk_tiler_k,
        )
        self.mma_qk_rope_tiler = (
            self.mma_qk_tiler_mn[0],
            self.mma_qk_tiler_mn[1],
            self.rope_dim,
        )
        self.mma_pv_tiler = (
            self.mma_pv_tiler_mn[0],
            self.mma_pv_tiler_mn[1],
            self.mma_qk_tiler[1] * self.mma_qk_tiler[2] // self.mma_pv_tiler_mn[1],
        )
        self.iterations_qk_latent = self.latent_dim // self.mma_qk_tiler[2]
        self.iterations_qk_rope = 1
        self.iterations_pv_k = self.mma_qk_tiler[1] // self.mma_pv_tiler[2]
        self.iterations_pv_n = self.latent_dim // self.mma_pv_tiler[1]

        # Set specialized warp ids
        self.compute_warp_ids = (0, 1, 2, 3)
        self.correction_warp_ids = (4, 5, 6, 7)
        self.mma_qk_warp_id = 8
        self.load_tma_k_warp_id = 9
        self.load_tma_v_warp_id = 10
        self.mma_pv_warp_id = 11
        self.second_compute_warp_ids = (12, 13, 14, 15)
        self.num_total_compute_warps = self.num_compute_warps + len(self.second_compute_warp_ids)
        self.threads_per_cta = self.threads_per_warp * len(
            (
                self.mma_qk_warp_id,
                self.load_tma_k_warp_id,
                self.load_tma_v_warp_id,
                *self.compute_warp_ids,
                *self.second_compute_warp_ids,
                *self.correction_warp_ids,
                self.mma_pv_warp_id,
            )
        )

        # register settings
        self.softmax_reg_num, self.correction_reg_num, self.producer_reg_num = reg_nums
        # Named barriers
        # tmem_ptr_sync_bar: mma_qk(1) + mma_pv(1) + 8 compute + 4 correction = 14 warps * 32
        self.tmem_ptr_sync_bar = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=(
                self.threads_per_warp * 2  # mma_qk + mma_pv
                + self.threads_per_warp * self.num_total_compute_warps  # 8 compute
                + self.threads_per_warp * self.num_compute_warps  # 4 correction
            ),
        )
        # Each softmax group reduces its own two halves before consulting its peer.
        self.softmax_exchange_sync_bar_0 = pipeline.NamedBarrier(
            barrier_id=2, num_threads=(self.threads_per_warp * self.num_compute_warps)
        )
        self.softmax_exchange_sync_bar_1 = pipeline.NamedBarrier(
            barrier_id=3, num_threads=(self.threads_per_warp * self.num_compute_warps)
        )
        self.epilogue_exchange_sync_bar = pipeline.NamedBarrier(
            barrier_id=4, num_threads=(self.threads_per_warp * self.num_compute_warps)
        )
        # Pingpong order barriers (OrderedSequenceBarrier<1,2> pattern). Each
        # group waits on its own bar via arrive_and_wait (= bar.sync); the OTHER
        # group signals via arrive_unaligned(). num_threads
        # MUST cover both groups (256 = wait-side 128 + signal-side 128) so the
        # bar releases only after BOTH have arrived - that's the cross-group
        # serialization that gives the TMEM peer-read its happens-before.
        # Init-phase trick: g1 pre-arrives bar_0 once at warp setup so g0's
        # first arrive_and_wait completes without waiting for g1's loop arrive.
        self.softmax_order_bar_0 = pipeline.NamedBarrier(
            barrier_id=5,
            num_threads=(self.threads_per_warp * self.num_total_compute_warps),
        )
        self.softmax_order_bar_1 = pipeline.NamedBarrier(
            barrier_id=6,
            num_threads=(self.threads_per_warp * self.num_total_compute_warps),
        )
        # A finite seed below every E4M3 dot product (576 * 448² < 2²⁸)
        # gives masked logits exactly zero mass even when the whole split is empty.
        self.init_row_max = -float(1 << 28)
        # Each stage stores the mass, raw reference, correction factor and peak.
        # A finite peak tracks the true maximum while the reference can lag behind it.
        # Infinity marks full scale. Then the reference is the maximum.
        self.tmem_corr_stage_cols = 4
        self.exchange_words = self.num_total_compute_warps * (self.threads_per_warp + 1)

    def _setup_attributes(self):
        """Set up configurations and parameters for the MLA kernel operation.

        This method initializes and configures various attributes required for the
        execution of the multi-head latent attention kernel, mainly about the pipeline stages:

        - Sets up staging parameters for Q, K, V inputs and accumulator data
        - Configures pipeline stages for softmax, correction, and epilogue operations
        """

        self.load_q_stage = 1
        self.load_k_stage = self.k_stages
        self.load_v_stage = self.v_stages
        self.mma_s_stage = 2
        self.p_mma_stage = 2
        self.p_cor_stage = 2
        self.mma_o_stage = 2

        self.tmem_o_offset = self.mma_s_stage * self.mma_qk_tiler[1] // self.warps_in_n
        self.correction_factor_offset = self.tmem_o_offset + self.latent_dim // self.warps_in_n

    @cute.kernel
    def reduction_kernel(
        self,
        mO: cute.Tensor,
        log2_scale: Float32,
        mAccO: cute.Tensor,
        mStats: cute.Tensor,
        split_kv: cutlass.Int32,
        states: cute.Tensor,
    ) -> None:
        """Combine FP32 partials with their maximum and mass in a common exponent frame."""
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        bidx, bidy, bidz = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        # Reducer blocks cover one D band of one logical output row.
        d_tile_idx = bidx % self.reducer_d_tiles
        head_idx = bidx // self.reducer_d_tiles
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.reducer_max_splits * self.acc_dtype.width // 8, 16)
        weight_ptr = cute.recast_ptr(storage, dtype=self.acc_dtype)
        weights = cute.make_tensor(weight_ptr, cute.make_layout(self.reducer_max_splits))

        flat_q_row = bidy * self.num_heads + head_idx
        # The physical M tile is fixed at 128 rows, so map with shift/mask.
        q_tile = flat_q_row >> 7
        q_tile_row = flat_q_row & 127
        local_split_kv = split_kv
        k_tile_total = self._kept_tiles(states, bidz)
        k_tile_per_cta = cute.ceil_div(k_tile_total, local_split_kv)
        local_split_kv = cute.ceil_div(k_tile_total, k_tile_per_cta)

        stats = mStats[q_tile_row, None, q_tile, bidz, None]
        gAccO = mAccO[q_tile_row, None, None, q_tile, bidz]
        if cutlass.const_expr(self.prefetch_splits):
            # Each of 128 threads owns four adjacent FP32 columns. Start
            # the live loads before warp zero computes the split weights.
            values = []
            for i in cutlass.range_constexpr(self.prefetch_splits):
                partial = gAccO[i, None].iterator.toint() + 16 * tidx
                values.append(ldg_f32x4_if(partial, Int32(i < local_split_kv)))
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == 0:
            # One lane per split. Subtract maxima before scaling to preserve small differences.
            maximum = Float32(-self.acc_dtype.inf)
            mass = Float32(0.0)
            if tidx < local_split_kv:
                maximum = stats[tidx, 0]
                mass = stats[tidx, 1]
            peak = cute.arch.warp_reduction_max(maximum)
            if peak == -self.acc_dtype.inf:
                peak = Float32(0.0)
            weight = mass * cute.math.exp2((maximum - peak) * log2_scale, fastmath=True)
            total = cute.arch.warp_reduction_sum(weight)
            if tidx < local_split_kv:
                weights[tidx] = weight / (total if total != 0.0 else Float32(1.0))

        pipeline.sync(barrier_id=4)

        elements_per_thread = cute.ceil_div(
            self.reducer_d_tile,
            self.threads_per_warp * self.num_compute_warps,
        )
        rAccO = cute.make_rmem_tensor(cute.make_layout(elements_per_thread), self.acc_dtype)
        rO = cute.make_rmem_tensor(cute.make_layout(elements_per_thread), self.o_dtype)
        rAccO.fill(0.0)
        if cutlass.const_expr(self.prefetch_splits):
            for i in cutlass.range_constexpr(self.prefetch_splits):
                if i < local_split_kv:
                    for j in cutlass.range_constexpr(4):
                        rAccO[j] += values[i][j] * weights[i]
        else:
            for i in range(local_split_kv):
                for j in cutlass.range_constexpr(elements_per_thread):
                    element_idx = (
                        d_tile_idx * self.reducer_d_tile
                        + tidx
                        + j * self.threads_per_warp * self.num_compute_warps
                    )
                    rAccO[j] += gAccO[i, element_idx] * weights[i]
        rO.store(rAccO.load().to(self.o_dtype))
        for j in cutlass.range_constexpr(elements_per_thread):
            if cutlass.const_expr(self.prefetch_splits):
                element_idx = tidx * 4 + j
            else:
                element_idx = (
                    d_tile_idx * self.reducer_d_tile
                    + tidx
                    + j * self.threads_per_warp * self.num_compute_warps
                )
            mO[head_idx, element_idx, bidy, bidz] = rO[j]

    @cute.jit
    def get_valid_q_rows(self, q_tile_idx: cutlass.Int32) -> cutlass.Int32:
        """Number of valid flattened query rows in one fixed-Q M tile."""
        valid_rows = self.mma_qk_tiler_mn[0]
        if q_tile_idx == self.num_q_tiles - 1:
            valid_rows = self.tail_q_rows
        return valid_rows

    @cute.jit
    def load_tma_v(
        self,
        common_params: SimpleNamespace,
        v_params: SimpleNamespace,
        k_tile_count: cutlass.Int32,
        load_v_producer_state: pipeline.PipelineState,
        k_full_state: pipeline.PipelineState,
        v_full_state: pipeline.PipelineState,
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]:
        """Build this work item's V tiles from its K tiles in shared memory (DSMEM bulk copies).

        V block ``(j, k_iter)`` of CTA ``c`` (keys ``[64 k_iter, +64)``, dims ``256 j + 128 c``
        onwards) holds the same bytes, in the same 64 x 128 SW128 layout, as K latent block
        ``2 j + c`` of CTA ``k_iter``. Once its own K tile has landed, each CTA copies its blocks
        ``2 j + c`` into its own V stage and its blocks ``2 j + 1 - c`` into the peer's, both at
        V block ``(j, c)``. When this CTA's V stage has landed, the copies out of this CTA's K
        stage into it and the peer's copies into it are done: the warp then arrives on the K
        stage's empty barrier here and in the peer. Returns the V producer state and the K / V
        full-barrier read states.
        """
        load_k_pipeline = common_params.load_k_pipeline
        load_v_pipeline = common_params.load_v_pipeline
        cta_v = common_params.blk_coord[0] % 2
        peer = cute.arch.block_idx_in_cluster() ^ 1
        blk_bytes = (self.mma_qk_tiler[1] // 2) * self.mma_qk_tiler[2]
        while k_tile_count > 0:
            load_k_pipeline.sync_object_full.wait(k_full_state.index, k_full_state.phase)
            load_v_pipeline.producer_acquire(load_v_producer_state)
            # arrive_and_expect_tx for the four incoming blocks (elects its own thread).
            load_v_pipeline.producer_commit(load_v_producer_state)
            with cute.arch.elect_one():
                # The K stage was written by cp.async (generic proxy); bulk copies read it through
                # the async proxy.
                cute.arch.fence_view_async_shared()
                mbar = cutlass.Int32(
                    load_v_pipeline.producer_get_barrier(load_v_producer_state).toint()
                )
                peer_mbar = map_shared_rank(mbar, peer)
                k_stage_addr = v_params.sKC_addr + (
                    self.iterations_qk_latent * k_full_state.index * blk_bytes
                )
                for j in cutlass.range_constexpr(self.iterations_pv_n):
                    v_blk = j + self.iterations_pv_n * (
                        cta_v + self.iterations_pv_k * load_v_producer_state.index
                    )
                    dst = v_params.sVC_addr + v_blk * blk_bytes
                    bulk_copy_s2s(dst, k_stage_addr + (2 * j + cta_v) * blk_bytes, blk_bytes, mbar)
                    bulk_copy_s2s(
                        map_shared_rank(dst, peer),
                        k_stage_addr + (2 * j + 1 - cta_v) * blk_bytes,
                        blk_bytes,
                        peer_mbar,
                    )
            load_v_pipeline.sync_object_full.wait(v_full_state.index, v_full_state.phase)
            with cute.arch.elect_one():
                k_empty = load_k_pipeline.sync_object_empty.get_barrier(k_full_state.index)
                cute.arch.mbarrier_arrive(k_empty)
                cluster_arrive(k_empty, peer, publish_smem=False)
            k_full_state.advance()
            v_full_state.advance()
            load_v_producer_state.advance()
            k_tile_count -= 1
        return load_v_producer_state, k_full_state, v_full_state

    @cute.jit
    def issue_q_tma_load(
        self,
        tma_atom_q_latent: cute.CopyAtom,
        tQLgQL: cute.Tensor,
        tQsQ: cute.Tensor,
        tma_atom_q_rope: cute.CopyAtom,
        tQRgQR: cute.Tensor,
        tQsQ_rope: cute.Tensor,
        tma_bar_ptr,
    ):
        """Issue one bounded flattened query-tile load into shared Q stages."""
        for i in cutlass.range_constexpr(self.iterations_qk_latent):
            cute.copy(
                tma_atom_q_latent,
                tQLgQL[None, i],
                tQsQ[None, (i, 0)],
                tma_bar_ptr=tma_bar_ptr,
            )
        for i in cutlass.range_constexpr(self.iterations_qk_rope):
            cute.copy(
                tma_atom_q_rope,
                tQRgQR[None, i],
                tQsQ_rope[None, i],
                tma_bar_ptr=tma_bar_ptr,
            )

    @cute.jit
    def _row_or_zero_fill(self, row: cutlass.Int32):
        """Padding entries (``-1``) read nothing and zero fill: returns ``(row, src_bytes)``."""
        nbytes = cutlass.Int32(16)
        if row < cutlass.Int32(0):
            row = cutlass.Int32(0)
            nbytes = cutlass.Int32(0)
        return row, nbytes

    @cute.jit
    def copy_k_rows(
        self,
        kv_base: cutlass.Int64,
        sKC_addr: cutlass.Int32,
        sKR_addr: cutlass.Int32,
        stage: cutlass.Int32,
        row: cutlass.Int32,
        half: int,
    ):
        """Copy keys ``[32 half, 32 half + 32)`` of this CTA's half of a K tile into K ``stage``.

        Lane ``l`` holds the row id of key ``32 half + l``. Latent: four keys per instruction,
        eight lanes per key; each lane computes its key's address once and copies 16-byte unit
        ``l % 8`` of all four 128-column chunks (SW128: the unit is XORed with ``key % 8``).
        Rope: eight keys per instruction, four lanes per key (SW64: unit XOR ``(key // 2) % 4``).
        """
        lane = cute.arch.lane_idx()
        keys = self.mma_qk_tiler[1] // 2
        lat_cols = self.mma_qk_tiler[2]
        blk_bytes = keys * lat_cols
        row_bytes = self.latent_dim + self.rope_dim
        unit = lane % 8
        sub = lane // 8
        lat_base = sKC_addr + self.iterations_qk_latent * stage * blk_bytes
        for g in cutlass.range_constexpr(8):
            r, nbytes = self._row_or_zero_fill(cute.arch.shuffle_sync(row, 4 * g + sub))
            kk = 32 * half + 4 * g + sub
            src = kv_base + cutlass.Int64(r) * row_bytes + unit * 16
            dst = lat_base + kk * lat_cols + (unit ^ (kk % 8)) * 16
            for i in cutlass.range_constexpr(self.iterations_qk_latent):
                cp_async_16_zfill(dst + i * blk_bytes, src + i * lat_cols, nbytes)
        rope_unit = lane % 4
        rope_sub = lane // 4
        rope_base = sKR_addr + stage * (keys * self.rope_dim)
        for g in cutlass.range_constexpr(4):
            r, nbytes = self._row_or_zero_fill(cute.arch.shuffle_sync(row, 8 * g + rope_sub))
            kk = 32 * half + 8 * g + rope_sub
            cp_async_16_zfill(
                rope_base + kk * self.rope_dim + (rope_unit ^ ((kk // 2) % 4)) * 16,
                kv_base + cutlass.Int64(r) * row_bytes + self.latent_dim + rope_unit * 16,
                nbytes,
            )

    @cute.jit
    def _mask_pair(self, tTR_rAcc, tTR_tS, tTR_tS0, list_bound, keep_words):
        """Mask the scores of keys this thread's row did not select (``keep_words``, see
        ``_pair_keep_words``) or past the list (``list_bound`` in the column's 64-key half).
        ``tTR_tS0`` is thread 0's partition: a thread's columns are thread 0's in its half, so
        each element's bit position is static."""
        half = self.mma_qk_tiler[1] // 2
        upper = (tTR_tS[0][1] // half) & 1
        w_lo = keep_words[0] + (keep_words[2] - keep_words[0]) * upper
        w_hi = keep_words[1] + (keep_words[3] - keep_words[1]) * upper
        lo_n = cutlass.max(cutlass.min(list_bound, 32), 0)
        hi_n = cutlass.max(cutlass.min(list_bound - 32, 32), 0)
        lo_keep = cutlass.Int32(-1)
        if lo_n < 32:
            lo_keep = (cutlass.Int32(1) << lo_n) - cutlass.Int32(1)
        hi_keep = cutlass.Int32(-1)
        if hi_n < 32:
            hi_keep = (cutlass.Int32(1) << hi_n) - cutlass.Int32(1)
        w_lo = w_lo & lo_keep
        w_hi = w_hi & hi_keep
        for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
            c = cutlass.const_expr(tTR_tS0[i][1] % half)
            w = w_lo if cutlass.const_expr(c < 32) else w_hi
            bit = cutlass.const_expr((1 << (c % 32)) - ((1 << 32) if c % 32 == 31 else 0))
            keep = (w & cutlass.Int32(bit)) != 0
            tTR_rAcc[i] = tTR_rAcc[i] if keep else self.acc_dtype(-self.acc_dtype.inf)

    @cute.jit
    def mma(
        self,
        common_params: SimpleNamespace,
        qk_params: SimpleNamespace,
        k_tile_count: cutlass.Int32,
        tiled_mma_qk: cute.TiledMma,
        load_q_consumer_state: pipeline.PipelineState,
        load_k_consumer_state: pipeline.PipelineState,
        mma_s_producer_state: pipeline.PipelineState,
    ) -> tuple[
        cute.TiledMma,
        pipeline.PipelineState,
        pipeline.PipelineState,
        pipeline.PipelineState,
    ]:
        """Warp 8 issues QK MMAs and publishes score tiles in TMEM."""

        tSrQ = tiled_mma_qk.make_fragment_A(qk_params.sQ)
        tSrQ_rope = tiled_mma_qk.make_fragment_A(qk_params.sQ_rope)
        tSrKC = tiled_mma_qk.make_fragment_B(qk_params.sKC)
        tSrKC_rope = tiled_mma_qk.make_fragment_B(qk_params.sKC_rope)

        tStS_shape = tiled_mma_qk.partition_shape_C(cute.select(self.mma_qk_tiler, mode=[0, 1]))
        tStS_staged_fake = tiled_mma_qk.make_fragment_C(cute.append(tStS_shape, self.mma_s_stage))
        # use real tmem ptr for tStS
        tStS_staged = cute.make_tensor(common_params.tmem_ptr, tStS_staged_fake.layout)

        # set more parameters
        qk_params.tSrQ = tSrQ
        qk_params.tSrQ_rope = tSrQ_rope
        qk_params.tSrKC = tSrKC
        qk_params.tSrKC_rope = tSrKC_rope
        qk_params.tStS_staged = tStS_staged

        load_q_pipeline = common_params.load_q_pipeline
        if common_params.is_leader_cta:
            load_q_release_state = load_q_consumer_state.clone()

            load_q_pipeline.consumer_wait(load_q_consumer_state)
            load_q_consumer_state.advance()
            while k_tile_count > 0:
                (
                    tiled_mma_qk,
                    load_q_consumer_state,
                    load_k_consumer_state,
                    mma_s_producer_state,
                ) = self.mma_qk(
                    common_params,
                    qk_params,
                    tiled_mma_qk,
                    load_q_consumer_state,
                    load_k_consumer_state,
                    mma_s_producer_state,
                )
                k_tile_count = k_tile_count - 1
            # release q consumer states
            load_q_pipeline.consumer_release(load_q_release_state)
            load_q_release_state.advance()
        else:
            load_k_consumer_state = self.forward_stage_completion(
                common_params.load_k_pipeline,
                common_params.load_k_peer,
                load_k_consumer_state,
                k_tile_count,
            )

        return (
            tiled_mma_qk,
            load_q_consumer_state,
            load_k_consumer_state,
            mma_s_producer_state,
        )

    @cute.jit
    def forward_stage_completion(
        self,
        load_pipeline: pipeline.PipelineAsyncUmma,
        peer_full: pipeline.MbarrierArray,
        state: pipeline.PipelineState,
        k_tile_count: cutlass.Int32,
    ) -> pipeline.PipelineState:
        """Peer CTA: signal the leader's ``peer_full`` barrier once each local stage has landed."""
        leader_rank = cute.arch.block_idx_in_cluster() // 2 * 2
        while k_tile_count > 0:
            load_pipeline.consumer_wait(state)
            with cute.arch.elect_one():
                cute.arch.fence_view_async_shared()
                cluster_arrive(peer_full.get_barrier(state.index), leader_rank)
            state.advance()
            k_tile_count = k_tile_count - 1
        return state

    @cute.jit
    def mma_pv_warp_body(
        self,
        common_params: SimpleNamespace,
        pv_params: SimpleNamespace,
        k_tile_count: cutlass.Int32,
        tiled_mma_pv: cute.TiledMma,
        load_v_consumer_state: pipeline.PipelineState,
        p_mma_consumer_state: pipeline.PipelineState,
        mma_o_producer_state: pipeline.PipelineState,
    ) -> tuple[
        cute.TiledMma,
        pipeline.PipelineState,
        pipeline.PipelineState,
        pipeline.PipelineState,
    ]:
        """PV-only MMA warp body (W11). Runs K mma_pv calls - one per k-tile.

        W11 owns TMEM lifetime; allocate/free happen in the caller __call__
        branch around this loop. ACCUMULATE=False is set once before the loop;
        each mma_pv accumulates into the same TMEM O region across k-tiles.
        """
        tOrP = tiled_mma_pv.make_fragment_A(pv_params.sP)
        tOrVC = tiled_mma_pv.make_fragment_B(pv_params.sVC)

        tOtO_shape = tiled_mma_pv.partition_shape_C(cute.select(self.mma_pv_tiler, mode=[0, 1]))
        tOtO = tiled_mma_pv.make_fragment_C(tOtO_shape)
        tOtO_layout = cute.append(
            tOtO.layout,
            cute.make_layout(
                common_params.L // self.mma_pv_tiler[1],
                stride=self.mma_pv_tiler[1] // self.warps_in_n,
            ),
        )
        tOtO_staged = cute.make_tensor(common_params.tmem_ptr + self.tmem_o_offset, tOtO_layout)

        pv_params.tOrP = tOrP
        pv_params.tOrVC = tOrVC
        pv_params.tOtO_staged = tOtO_staged

        # mma O accumulates across k-tiles, set ACCUMULATE=False once before loop.
        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, False)

        if common_params.is_leader_cta:
            while k_tile_count > 0:
                (
                    tiled_mma_pv,
                    load_v_consumer_state,
                    p_mma_consumer_state,
                    mma_o_producer_state,
                ) = self.mma_pv(
                    common_params,
                    pv_params,
                    tiled_mma_pv,
                    load_v_consumer_state,
                    p_mma_consumer_state,
                    mma_o_producer_state,
                )
                k_tile_count = k_tile_count - 1
        else:
            load_v_consumer_state = self.forward_stage_completion(
                common_params.load_v_pipeline,
                common_params.load_v_peer,
                load_v_consumer_state,
                k_tile_count,
            )

        return (
            tiled_mma_pv,
            load_v_consumer_state,
            p_mma_consumer_state,
            mma_o_producer_state,
        )

    @cute.jit
    def mma_qk(
        self,
        common_params: SimpleNamespace,
        qk_params: SimpleNamespace,
        tiled_mma_qk: cute.TiledMma,
        load_q_consumer_state: pipeline.PipelineState,
        load_k_consumer_state: pipeline.PipelineState,
        mma_s_producer_state: pipeline.PipelineState,
    ) -> tuple[
        cute.TiledMma,
        pipeline.PipelineState,
        pipeline.PipelineState,
        pipeline.PipelineState,
    ]:
        """Compute one k-tile of mma for Q*K^T. Updates the tiled MMA QK and pipeline states.

        :param qk_params: The qk parameters
        :type qk_params: SimpleNamespace
        :param tiled_mma_qk: The tiled mma qk
        :type tiled_mma_qk: cute.TiledMma
        :param load_q_consumer_state: The load q consumer state
        :type load_q_consumer_state: pipeline.PipelineState
        :param load_k_consumer_state: The load k consumer state
        :type load_k_consumer_state: pipeline.PipelineState
        :param mma_s_producer_state: The mma s producer state
        :type mma_s_producer_state: pipeline.PipelineState

        :return: The tiled mma qk, the load q consumer state, the load k consumer state, and the mma s producer state
        :rtype: tuple[cute.TiledMma, pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]
        """
        tStS = qk_params.tStS_staged[None, None, None, mma_s_producer_state.index]

        qk_params.mma_s_pipeline.producer_acquire(mma_s_producer_state)
        tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
        load_k_pipeline = common_params.load_k_pipeline
        load_k_pipeline.consumer_wait(load_k_consumer_state)
        cluster_wait(
            common_params.load_k_peer.get_barrier(load_k_consumer_state.index),
            load_k_consumer_state.phase,
        )
        # The stages were written by cp.async (generic proxy) and are read by UMMA (async proxy).
        cute.arch.fence_view_async_shared()
        if cutlass.const_expr(self.umma_ptx):
            self._mma_qk_ptx(
                qk_params, tStS, load_k_consumer_state.index, load_k_consumer_state.count
            )
        else:
            for q_stage in range(self.iterations_qk_latent):
                kc_stage = load_k_consumer_state.index
                for k_block in cutlass.range_constexpr(cute.size(qk_params.tSrQ.shape[2])):
                    cute.gemm(
                        tiled_mma_qk,
                        tStS,
                        qk_params.tSrQ[None, None, k_block, (q_stage, 0)],
                        qk_params.tSrKC[None, None, k_block, (q_stage, kc_stage)],
                        tStS,
                    )
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)

            for q_stage in range(self.iterations_qk_rope):
                kc_stage = load_k_consumer_state.index
                for k_block in cutlass.range_constexpr(self.rope_dim // tiled_mma_qk.shape_mnk[2]):
                    cute.gemm(
                        tiled_mma_qk,
                        tStS,
                        qk_params.tSrQ_rope[None, None, k_block, q_stage],
                        qk_params.tSrKC_rope[None, None, k_block, kc_stage],
                        tStS,
                    )
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
        self._qk_release(common_params, load_k_consumer_state)
        load_k_consumer_state.advance()

        qk_params.mma_s_pipeline.producer_commit(mma_s_producer_state)
        mma_s_producer_state.advance()
        return (
            tiled_mma_qk,
            load_q_consumer_state,
            load_k_consumer_state,
            mma_s_producer_state,
        )

    def _qk_release(self, common_params: SimpleNamespace, load_k_consumer_state):
        """The QK MMA's commit of K stage ``load_k_consumer_state``: it frees the stage, or with
        ``kv_inplace`` marks its QK done (the V pipeline's empty barrier)."""
        if cutlass.const_expr(self.kv_inplace):
            common_params.load_v_pipeline.consumer_release(load_k_consumer_state)
        else:
            common_params.load_k_pipeline.consumer_release(load_k_consumer_state)

    @cute.jit
    def mma_pv(
        self,
        common_params: SimpleNamespace,
        pv_params: SimpleNamespace,
        tiled_mma_pv: cute.TiledMma,
        load_v_consumer_state: pipeline.PipelineState,
        p_mma_consumer_state: pipeline.PipelineState,
        mma_o_producer_state: pipeline.PipelineState,
    ) -> tuple[
        cute.TiledMma,
        pipeline.PipelineState,
        pipeline.PipelineState,
        pipeline.PipelineState,
    ]:
        """Compute one k-tile of mma for P*V. Updates the tiled mma pv and pipeline states.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param pv_params: The pv parameters
        :type pv_params: SimpleNamespace
        :param tiled_mma_pv: The tiled mma pv
        :type tiled_mma_pv: cute.TiledMma
        :param load_v_consumer_state: The load v consumer state
        :type load_v_consumer_state: pipeline.PipelineState
        :param p_mma_consumer_state: The P MMA consumer state
        :type p_mma_consumer_state: pipeline.PipelineState
        :param mma_o_producer_state: The MMA o producer state
        :type mma_o_producer_state: pipeline.PipelineState

        :return: The tiled mma pv, the load v consumer state, the P MMA consumer state, and the MMA o producer state
        :rtype: tuple[cute.TiledMma, pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]
        """

        pv_params.p_mma_pipeline.consumer_wait(p_mma_consumer_state)
        load_v_pipeline = common_params.load_v_pipeline
        accumulate_flag = tiled_mma_pv.get(tcgen05.Field.ACCUMULATE)
        mma_o_pipeline = pv_params.mma_o_pipeline

        load_v_pipeline.consumer_wait(load_v_consumer_state)
        cluster_wait(
            common_params.load_v_peer.get_barrier(load_v_consumer_state.index),
            load_v_consumer_state.phase,
        )
        if cutlass.const_expr(self.kv_inplace):
            # Written by cp.async (generic proxy), read by UMMA (async proxy).
            cute.arch.fence_view_async_shared()
        vc_stage = load_v_consumer_state.index
        for acc_stage in cutlass.range_constexpr(self.iterations_pv_n):
            mma_o_pipeline.producer_acquire(mma_o_producer_state)
            if cutlass.const_expr(self.umma_ptx):
                self._mma_pv_ptx(
                    pv_params,
                    acc_stage,
                    p_mma_consumer_state.index,
                    vc_stage,
                    cutlass.Int32(accumulate_flag),
                )
                # Later tiles accumulate into O.
                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
            else:
                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, accumulate_flag)
                for p_stage in range(self.iterations_pv_k):
                    tOtO = pv_params.tOtO_staged[None, None, None, acc_stage]
                    for k_block in cutlass.range_constexpr(pv_params.tOrP.shape[2]):
                        cute.gemm(
                            tiled_mma_pv,
                            tOtO,
                            pv_params.tOrP[
                                None,
                                None,
                                k_block,
                                (p_stage, p_mma_consumer_state.index),
                            ],
                            pv_params.tOrVC[None, None, k_block, ((acc_stage, p_stage), vc_stage)],
                            tOtO,
                        )
                        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)

            mma_o_pipeline.producer_commit(mma_o_producer_state)
            mma_o_producer_state.advance()
        if cutlass.const_expr(self.kv_inplace):
            common_params.load_k_pipeline.consumer_release(load_v_consumer_state)
        else:
            load_v_pipeline.consumer_release(load_v_consumer_state)
        load_v_consumer_state.advance()
        pv_params.p_mma_pipeline.consumer_release(p_mma_consumer_state)
        p_mma_consumer_state.advance()

        return (
            tiled_mma_pv,
            load_v_consumer_state,
            p_mma_consumer_state,
            mma_o_producer_state,
        )

    # Shared-memory descriptor high words (layout type, SBO, version, LBO) of the attention's
    # MMA operands, as cute builds them for these layouts: 128-byte swizzled K-major tiles of 8
    # rows x 128 B (Q / K latent, SBO 1024 B), 64-byte swizzled ones (Q / K rope, P; SBO 512 B),
    # and V read MN-major from its 128-byte swizzled stage.
    DESC_SW128_K = 0x4000404000010000
    DESC_SW64_K = 0x8000402000010000
    DESC_SW128_MN = 0x4000404000000000

    def _check_umma_ptx(self):
        """The operand geometry the PTX issue (_mma_qk_ptx / _mma_pv_ptx) encodes."""
        assert self.mma_qk_tiler in ((128, 128, 128), (128, 64, 128)), self.mma_qk_tiler
        assert self.mma_pv_tiler == (128, 256, self.mma_qk_tiler[1] // 2), self.mma_pv_tiler
        assert (self.latent_dim, self.rope_dim) == (512, 64)
        assert self.q_dtype.width == 8 and self.k_dtype.width == 8 and self.v_dtype.width == 8
        assert self.acc_dtype == cutlass.Float32

    def _mma_qk_ptx(self, qk_params: SimpleNamespace, tStS: cute.Tensor, kc_stage, k_count=None):
        """A tile's 18 QK MMAs (16 latent, 2 rope; M 128 over the pair, N 128 keys, K 32 each) in
        one PTX block from one elected thread. Each CTA holds 64 rows of A and 64 keys of B: a
        latent K block (128 B of K) of either is 64 x 128 B = 0x200 descriptor units (16 B), a
        k-block step 32 B; a K stage is ``iterations_qk_latent`` blocks, a rope stage 64 x 64 B.
        The first MMA overwrites S."""
        u = cute.arch.make_warp_uniform
        kc_stage = u(kc_stage)
        # Keys per CTA: a latent block of K is ``keys`` x 128 B (8 descriptor units per key).
        keys = self.mma_qk_tiler[1] // 2
        latent = [
            (0, qs * 0x200 + kb * 2, 2, qs * (8 * keys) + kb * 2)
            for qs in range(self.iterations_qk_latent)
            for kb in range(4)
        ]
        rope = [(1, kb * 2, 3, kb * 2) for kb in range(self.rope_dim // 32)]
        # Warp-collective: computed by the whole warp, before electing the issuing thread.
        d_tmem = u(tStS.iterator.toint())
        addrs = [
            u(qk_params.sQ.iterator.toint()),
            u(qk_params.sQ_rope.iterator.toint()),
            u(qk_params.sKC.iterator.toint()) + kc_stage * (self.iterations_qk_latent * keys * 128),
            u(qk_params.sKC_rope.iterator.toint()) + kc_stage * (keys * self.rope_dim),
        ]
        with cute.arch.elect_one():
            umma_2cta_f8(
                d_tmem,
                addrs,
                [self.DESC_SW128_K, self.DESC_SW64_K, self.DESC_SW128_K, self.DESC_SW64_K],
                latent + rope,
                # Instruction descriptor: F32 D, E4M3 A / B, both K-major, N keys, M 128.
                (1 << 4) | ((self.mma_qk_tiler[1] >> 3) << 17) | ((128 >> 4) << 24),
                0,
            )

    def _mma_pv_ptx(
        self, pv_params: SimpleNamespace, acc_stage: int, p_stage, vc_stage, accumulate
    ):
        """O half ``acc_stage``'s 4 PV MMAs (M 128 over the pair, N 256 dims, K 32 keys each) in
        one PTX block from one elected thread: A = P (64 heads x 64 keys per p-stage block, 4 KB,
        two blocks per P stage of 8 KB), B = V read MN-major (per CTA 128 dims of this O half
        over 128 keys; a k-block of 32 keys is 4 KB, a p-stage 16 KB, an O half 8 KB, a V stage
        32 KB). The first MMA accumulates into O iff ``accumulate``."""
        u = cute.arch.make_warp_uniform
        mmas = [
            (0, ps * 256 + kb * 2, 1, acc_stage * 512 + ps * 1024 + kb * 256)
            for ps in range(self.iterations_pv_k)
            for kb in range(2)
        ]
        # Warp-collective: computed by the whole warp, before electing the issuing thread.
        d_tmem = u(pv_params.tOtO_staged[None, None, None, acc_stage].iterator.toint())
        addrs = [
            u(pv_params.sP.iterator.toint()) + u(p_stage) * 8192,
            u(pv_params.sVC.iterator.toint()) + u(vc_stage) * 32768,
        ]
        with cute.arch.elect_one():
            umma_2cta_f8(
                d_tmem,
                addrs,
                [self.DESC_SW64_K, self.DESC_SW128_MN],
                mmas,
                # F32 D, E4M3 A / B, A K-major, B MN-major, N 256, M 128.
                (1 << 4) | (1 << 16) | ((256 >> 3) << 17) | ((128 >> 4) << 24),
                accumulate,
            )

    @cute.jit
    def softmax_advance_to_next_group(
        self,
        common_params: SimpleNamespace,
        p_mma_producer_state: pipeline.PipelineState,
        mma_s_consumer_state: pipeline.PipelineState,
        p_cor_producer_state: pipeline.PipelineState,
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]:
        """Advance the P MMA producer, MMA s consumer and P correction producer states to the next group."""
        p_mma_producer_state.advance()
        mma_s_consumer_state.advance()
        p_cor_producer_state.advance()
        common_params.p_cor_pipeline.producer_acquire(p_cor_producer_state)
        return p_mma_producer_state, mma_s_consumer_state, p_cor_producer_state

    @cute.jit
    def compute(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        k_index: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        mma_s_consumer_state: pipeline.PipelineState,
        p_mma_producer_state: pipeline.PipelineState,
        p_cor_producer_state: pipeline.PipelineState,
        is_second_compute_warp: bool | cutlass.Boolean,
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]:
        """Compute warp to compute the result of softmax, rescale, and epilogue. Updates the related pipeline states.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param softmax_params: The softmax parameters
        :type softmax_params: SimpleNamespace
        :param k_index: The index of the k-tile
        :type k_index: cutlass.Int32
        :param k_tile_count: The number of k-tiles
        :type k_tile_count: cutlass.Int32
        :param mma_s_consumer_state: The MMA s consumer state
        :type mma_s_consumer_state: pipeline.PipelineState
        :param p_mma_producer_state: The P MMA producer state
        :type p_mma_producer_state: pipeline.PipelineState
        :param p_cor_producer_state: The P correction producer state
        :type p_cor_producer_state: pipeline.PipelineState
        :param is_second_compute_warp: True for g1 (odd k-tiles), False for g0
        :type is_second_compute_warp: bool | cutlass.Boolean

        :return: The MMA s consumer state, the P MMA producer state, and the P correction producer state
        :rtype: tuple[pipeline.PipelineState, pipeline.PipelineState, pipeline.PipelineState]
        """

        row_max = self.acc_dtype(self.init_row_max)
        row_sum = self.acc_dtype(0)
        correction_factor = self.acc_dtype(1)
        k_tile_count_init = k_tile_count
        odd_k_tile = k_tile_count_init % 2 == 1
        # 2softmax: g0 takes even k-tiles, g1 takes odd k-tiles. g1 advances all
        # pipeline states once at entry to start on stage 1 (one stage per group).
        if is_second_compute_warp:
            k_index = k_index + 1
            k_tile_count = k_tile_count // 2
        else:
            k_tile_count = (k_tile_count + 1) // 2  # g0 takes the extra tile if odd
        common_params.p_cor_pipeline.producer_acquire(p_cor_producer_state)

        # Group one seeds the peer slot before group zero processes the first tile.
        if is_second_compute_warp:
            self.init_p_cor_metadata(common_params, softmax_params, p_cor_producer_state)
            self.softmax_order_bar_0.arrive_unaligned()
        first_mask_tile_idx = self._list_first_masked_tile(common_params)

        # Each group visits alternate tiles. Complete tiles need only the pair membership mask.
        while k_tile_count > 0 and k_index < first_mask_tile_idx:
            # g0 owns the chain's last tile when the tile count is odd, g1 when it is even.
            is_order_chain_last_tile = (k_tile_count == 1) & (odd_k_tile != is_second_compute_warp)
            (
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
            ) = self.softmax(
                common_params,
                softmax_params,
                k_index,
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
                is_second_compute_warp,
                False,
                is_order_chain_last_tile,
            )
            k_index = k_index + 2
            k_tile_count = k_tile_count - 1
            if k_tile_count > 0:
                p_mma_producer_state, mma_s_consumer_state, p_cor_producer_state = (
                    self.softmax_advance_to_next_group(
                        common_params,
                        p_mma_producer_state,
                        mma_s_consumer_state,
                        p_cor_producer_state,
                    )
                )

        # Only the last partial tile can extend beyond the list.
        while k_tile_count > 0:
            # g0 owns the chain's last tile when the tile count is odd, g1 when it is even.
            is_order_chain_last_tile = (k_tile_count == 1) & (odd_k_tile != is_second_compute_warp)
            (
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
            ) = self.softmax(
                common_params,
                softmax_params,
                k_index,
                mma_s_consumer_state,
                p_mma_producer_state,
                p_cor_producer_state,
                row_max,
                row_sum,
                correction_factor,
                is_second_compute_warp,
                True,
                is_order_chain_last_tile,
            )
            k_index = k_index + 2
            k_tile_count = k_tile_count - 1
            if k_tile_count > 0:
                p_mma_producer_state, mma_s_consumer_state, p_cor_producer_state = (
                    self.softmax_advance_to_next_group(
                        common_params,
                        p_mma_producer_state,
                        mma_s_consumer_state,
                        p_cor_producer_state,
                    )
                )

        if odd_k_tile:
            if is_second_compute_warp:
                # Keep g1 exactly one pipeline entry ahead of g0 at the next
                # logical work item.  When this split has one tile, g1 owns no
                # tile and needs only this single advance.  For larger odd
                # splits it also skips the final g0-owned stage below.
                p_mma_producer_state.advance()
                mma_s_consumer_state.advance()
                p_cor_producer_state.advance()
                if k_tile_count_init > 1:
                    p_mma_producer_state.advance()
                    mma_s_consumer_state.advance()
                    p_cor_producer_state.advance()
        else:
            p_mma_producer_state.advance()
            mma_s_consumer_state.advance()
            p_cor_producer_state.advance()
        if is_second_compute_warp:
            if odd_k_tile:
                self.softmax_order_bar_1.arrive_and_wait()
        else:
            if not odd_k_tile:
                self.softmax_order_bar_0.arrive_and_wait()
        return mma_s_consumer_state, p_mma_producer_state, p_cor_producer_state

    @cute.jit
    def correction(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        k_tile_count: cutlass.Int32,
        p_cor_consumer_state: pipeline.PipelineState,
        mma_o_consumer_state: pipeline.PipelineState,
    ) -> tuple[pipeline.PipelineState, pipeline.PipelineState]:
        """Compute warp to compute the result of softmax, rescale, and epilogue. Updates the related pipeline states.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param epilogue_params: The epilogue parameters
        :type epilogue_params: SimpleNamespace
        :param k_index: The index of the k-tile
        :type k_index: cutlass.Int32
        :param k_tile_count: The number of k-tiles
        :type k_tile_count: cutlass.Int32
        :param p_cor_consumer_state: The P correction consumer state
        :type p_cor_consumer_state: pipeline.PipelineState
        :param mma_o_consumer_state: The MMA o consumer state
        :type mma_o_consumer_state: pipeline.PipelineState

        :return: The P correction consumer state, and the MMA o consumer state
        :rtype: tuple[pipeline.PipelineState, pipeline.PipelineState]
        """

        k_tile_count_init = k_tile_count
        while k_tile_count > 0:
            p_cor_consumer_state, row_sum, row_max, correction_factor, no_correction = (
                self.get_correction_factor(common_params, p_cor_consumer_state)
            )
            if k_tile_count_init != k_tile_count:
                mma_o_consumer_state = self.rescale(
                    common_params,
                    mma_o_consumer_state,
                    correction_factor,
                    no_correction,
                )
            k_tile_count = k_tile_count - 1
            if k_tile_count == 0:
                mma_o_consumer_state = self.epilogue(
                    common_params,
                    epilogue_params,
                    mma_o_consumer_state,
                    row_sum,
                    row_max,
                )
        return p_cor_consumer_state, mma_o_consumer_state

    @cute.jit
    def exchange_p_cor_metadata(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        correction_factor: cutlass.Float32,
        row_sum: cutlass.Float32,
        peak: cutlass.Float32,
        row_max_new: cutlass.Float32,
        tAcc: cute.Tensor,
        tidx: cutlass.Int32,
        p_cor_producer_state: pipeline.PipelineState,
    ) -> tuple[pipeline.PipelineState, cutlass.Float32]:
        """Publish the completed softmax statistics for this tile."""

        corr_layout = cute.make_layout(
            (tAcc.shape[0], (4, tAcc.shape[1][1]), self.mma_s_stage),
            stride=(tAcc.stride[0], (1, tAcc.stride[1][1]), 4),
        )
        tCor = cute.make_tensor(
            common_params.tmem_ptr + self.correction_factor_offset,
            corr_layout,
        )
        cCor = cute.make_identity_tensor(tCor.shape)
        corr_tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(4)), self.acc_dtype
        )
        corr_tmem_store_tiled_copy = tcgen05.make_tmem_copy(corr_tmem_store_atom, tCor)
        corr_tmem_store_thr_copy = corr_tmem_store_tiled_copy.get_slice(tidx)
        cCor_for_copy = corr_tmem_store_thr_copy.partition_S(cCor)
        tCor_for_copy = corr_tmem_store_thr_copy.partition_D(tCor)
        rCor = cute.make_fragment_like(cCor_for_copy[None, None, None, 0], self.acc_dtype)
        rCor[0] = row_sum
        rCor[1] = row_max_new
        rCor[2] = correction_factor
        rCor[3] = peak

        cute.copy(
            corr_tmem_store_tiled_copy,
            rCor,
            tCor_for_copy[None, None, None, p_cor_producer_state.index],
        )
        # fence between tmem store and correction warp
        cute.arch.fence_view_async_tmem_store()
        common_params.p_cor_pipeline.producer_commit(p_cor_producer_state)
        p_cor_producer_state.advance()
        return p_cor_producer_state, row_max_new

    @cute.jit
    def init_p_cor_metadata(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        p_cor_producer_state: pipeline.PipelineState,
    ) -> None:
        """Initialize the first peer read with the softmax seed and zero mass."""
        init_tidx = common_params.tidx % (self.num_compute_warps * self.threads_per_warp)
        init_tStS_shape = softmax_params.tiled_mma_qk.partition_shape_C(
            cute.select(self.mma_qk_tiler, mode=[0, 1])
        )
        init_tStS_layout = softmax_params.tiled_mma_qk.make_fragment_C(
            cute.append(init_tStS_shape, self.mma_s_stage)
        ).layout
        init_tStS = cute.make_tensor(common_params.tmem_ptr, init_tStS_layout)
        init_tAcc = init_tStS[(None, None), 0, 0, 0]

        init_corr_layout = cute.make_layout(
            (init_tAcc.shape[0], 4, self.mma_s_stage),
            stride=(init_tAcc.stride[0], 1, self.tmem_corr_stage_cols),
        )
        init_tCor = cute.make_tensor(
            common_params.tmem_ptr + self.correction_factor_offset,
            init_corr_layout,
        )
        init_cCor = cute.make_identity_tensor(init_tCor.shape)
        init_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(4)), self.acc_dtype
        )
        init_tiled_copy = tcgen05.make_tmem_copy(init_store_atom, init_tCor)
        init_thr_copy = init_tiled_copy.get_slice(init_tidx)
        init_cCor_part = init_thr_copy.partition_S(init_cCor)
        init_tCor_part = init_thr_copy.partition_D(init_tCor)
        init_rCor = cute.make_fragment_like(init_cCor_part[None, None, None, 0], self.acc_dtype)
        init_rCor[0] = self.acc_dtype(0.0)
        init_rCor[1] = self.acc_dtype(self.init_row_max)
        init_rCor[2] = self.acc_dtype(1.0)
        init_rCor[3] = self.acc_dtype(self.init_row_max)
        cute.copy(
            init_tiled_copy,
            init_rCor,
            init_tCor_part[None, None, None, p_cor_producer_state.index],
        )
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def load_other_group_metadata(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        p_cor_producer_state: pipeline.PipelineState,
    ) -> tuple[Float32, Float32, Float32]:
        """Read the preceding tile's raw reference, mass and peak after the group barrier."""
        other_stage = (p_cor_producer_state.index + 1) % self.mma_s_stage

        tidx = common_params.tidx % (self.num_compute_warps * self.threads_per_warp)
        tStS_shape = softmax_params.tiled_mma_qk.partition_shape_C(
            cute.select(self.mma_qk_tiler, mode=[0, 1])
        )
        tStS_layout = softmax_params.tiled_mma_qk.make_fragment_C(
            cute.append(tStS_shape, self.mma_s_stage)
        ).layout
        tStS = cute.make_tensor(common_params.tmem_ptr, tStS_layout)
        tAcc = tStS[(None, None), 0, 0, 0]

        corr_layout = cute.make_layout(
            (tAcc.shape[0], 4, self.mma_s_stage),
            stride=(tAcc.stride[0], 1, self.tmem_corr_stage_cols),
        )
        tCor = cute.make_tensor(common_params.tmem_ptr + self.correction_factor_offset, corr_layout)
        cCor = cute.make_identity_tensor(tCor.shape)
        load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(4)), self.acc_dtype
        )
        load_tiled_copy = tcgen05.make_tmem_copy(load_atom, tCor)
        load_thr_copy = load_tiled_copy.get_slice(tidx)
        tCor_part = load_thr_copy.partition_S(tCor)
        cCor_part = load_thr_copy.partition_D(cCor)
        rCor = cute.make_fragment_like(cCor_part[None, None, None, 0], self.acc_dtype)
        cute.copy(
            load_tiled_copy,
            tCor_part[None, None, None, other_stage],
            rCor,
        )
        return rCor[1], rCor[0], rCor[3]

    @cute.jit
    def softmax(
        self,
        common_params: SimpleNamespace,
        softmax_params: SimpleNamespace,
        k_index: cutlass.Int32,
        mma_s_consumer_state: pipeline.PipelineState,
        p_mma_producer_state: pipeline.PipelineState,
        p_cor_producer_state: pipeline.PipelineState,
        row_max: cutlass.Float32,
        row_sum: cutlass.Float32,
        correction_factor: cutlass.Float32,
        is_second_compute_warp: bool | cutlass.Boolean,
        apply_mask: bool,
        is_order_chain_last_tile: cutlass.Boolean,
    ) -> tuple[
        pipeline.PipelineState,
        pipeline.PipelineState,
        pipeline.PipelineState,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Float32,
    ]:
        """Softmax for one k-tile. Updates the related pipeline states and returns the computed results.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param softmax_params: The softmax parameters
        :type softmax_params: SimpleNamespace
        :param k_index: The index of the k-tile
        :type k_index: cutlass.Int32
        :param mma_s_consumer_state: The MMA s consumer state
        :type mma_s_consumer_state: pipeline.PipelineState
        :param p_mma_producer_state: The P MMA producer state
        :type p_mma_producer_state: pipeline.PipelineState
        :param p_cor_producer_state: The P correction producer state
        :type p_cor_producer_state: pipeline.PipelineState
        :param row_max: The row max
        :type row_max: cutlass.Float32
        :param row_sum: The row sum
        :type row_sum: cutlass.Float32
        :param correction_factor: The correction factor
        :type correction_factor: cutlass.Float32
        :param apply_mask: Whether the tile can extend beyond the list
        :type apply_mask: bool | cutlass.Boolean
        :param is_order_chain_last_tile: Whether this group owns the final tile
            in the logical work item's cross-group order chain
        :type is_order_chain_last_tile: cutlass.Boolean

        :return: The MMA s consumer, P MMA producer and P correction producer states, the row max,
            the row sum, and the correction factor.
        """

        keep_words = None
        if cutlass.const_expr(self.pair_rows):
            # Loaded before the S wait, which hides their latency.
            keep_words = self._pair_keep_words(common_params, k_index)
        softmax_params.mma_s_pipeline.consumer_wait(mma_s_consumer_state)

        # load S from tmem
        tStS_shape = softmax_params.tiled_mma_qk.partition_shape_C(
            cute.select(self.mma_qk_tiler, mode=[0, 1])
        )
        tStS_staged_fake = softmax_params.tiled_mma_qk.make_fragment_C(
            cute.append(tStS_shape, self.mma_s_stage)
        )
        tStS_staged = cute.make_tensor(common_params.tmem_ptr, tStS_staged_fake.layout)
        tStS = tStS_staged[None, None, None, mma_s_consumer_state.index]

        tAcc = tStS[(None, None), 0, 0]
        cta_qk_tiler = (
            self.mma_qk_tiler[0] // self.cluster_shape_mnk[0],
            self.mma_qk_tiler[1],
            self.mma_qk_tiler[2],
        )
        cS = cute.make_identity_tensor(cute.select(cta_qk_tiler, mode=[0, 1]))

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        tmem_tiled_copy = tcgen05.make_tmem_copy(tmem_load_atom, tAcc)

        tidx = common_params.tidx % (self.num_compute_warps * self.threads_per_warp)

        tmem_thr_copy = tmem_tiled_copy.get_slice(tidx)
        tTR_tAcc = tmem_thr_copy.partition_S(tAcc)
        tTR_tS = tmem_thr_copy.partition_D(cS)
        tTR_tS0 = tmem_tiled_copy.get_slice(0).partition_D(cS)
        if cutlass.const_expr(self.pair_rows):
            keep_words = self._pair_keep_ballot(keep_words)

        tTR_rAcc = cute.make_fragment_like(tTR_tS, self.acc_dtype)

        row_max_new = row_max
        list_bound = cutlass.Int32(0)
        if cutlass.const_expr(self.pair_rows):
            list_bound = self._list_bound(common_params, k_index, tTR_tS[0][1])
        elif apply_mask:
            list_bound = self._list_bound(common_params, k_index, tTR_tS[0][1])
        arch = BaseDSL._get_dsl().get_arch_enum()
        if cutlass.const_expr(arch >= Arch.sm_100 and arch <= Arch.sm_100f):
            cute.copy(tmem_tiled_copy, tTR_tAcc, tTR_rAcc)
            if cutlass.const_expr(self.pair_rows):
                self._mask_pair(tTR_rAcc, tTR_tS, tTR_tS0, list_bound, keep_words)
            for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                if cutlass.const_expr(not self.pair_rows) and apply_mask:
                    tTR_rAcc[i] = (
                        tTR_rAcc[i]
                        if tTR_tS[i][1] % (self.mma_qk_tiler[1] // 2) < list_bound
                        else self.acc_dtype(-self.acc_dtype.inf)
                    )
            # reduction for row_max
            row_max_new = tTR_rAcc.load().reduce(cute.ReductionOp.MAX, row_max_new, 0)
        elif cutlass.const_expr(arch >= Arch.sm_103 and arch <= Arch.sm_103f):
            tmem_load_red_atom = cute.make_copy_atom(
                tcgen05.copy.LdRed32x32bOp(
                    tcgen05.copy.Repetition(self.mma_qk_tiler[1] // 2),
                    redOp=tcgen05.TmemLoadRedOp.MAX,
                ),
                self.acc_dtype,
            )
            tmem_red_tiled_copy = tcgen05.make_tmem_copy(tmem_load_red_atom, tAcc)
            tmem_red_thr_copy = tmem_red_tiled_copy.get_slice(tidx)
            tTR_tAcc_red = tmem_red_thr_copy.partition_S(tAcc)
            tTR_tS_red = tmem_red_thr_copy.partition_D(cS)
            tTR_rAcc_red = cute.make_fragment_like(tTR_tS_red, self.acc_dtype)
            tTR_rMax = cute.make_rmem_tensor(
                cute.make_layout((1, tTR_tS_red.shape[1], tTR_tS_red.shape[2])),
                self.acc_dtype,
            )
            cute.copy(
                tmem_red_tiled_copy,
                tTR_tAcc_red,
                (tTR_rAcc_red, tTR_rMax),
            )
            tTR_rAcc = cute.make_tensor(tTR_rAcc_red.iterator, tTR_rAcc.layout)
            if cutlass.const_expr(self.pair_rows):
                # Use the hardware maximum only if the entire half belongs to this query.
                members = keep_words[0] & keep_words[1] & keep_words[2] & keep_words[3]
                if members == -1 and list_bound >= self.mma_qk_tiler[1] // 2:
                    row_max_new = cute.arch.fmax(row_max_new, tTR_rMax[0])
                else:
                    self._mask_pair(tTR_rAcc, tTR_tS, tTR_tS0, list_bound, keep_words)
                    row_max_new = tTR_rAcc.load().reduce(cute.ReductionOp.MAX, row_max_new, 0)
            elif apply_mask:
                for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                    tTR_rAcc[i] = (
                        tTR_rAcc[i]
                        if tTR_tS[i][1] % (self.mma_qk_tiler[1] // 2) < list_bound
                        else self.acc_dtype(-self.acc_dtype.inf)
                    )
                # reduction for row_max after manual masking
                row_max_new = tTR_rAcc.load().reduce(cute.ReductionOp.MAX, row_max_new, 0)
            else:
                row_max_new = cute.arch.fmax(row_max_new, tTR_rMax[0])
        # fence between tmem load and mma s
        cute.arch.fence_view_async_tmem_load()

        softmax_params.mma_s_pipeline.consumer_release(mma_s_consumer_state)

        beta = softmax_params.softmax_scale_log2
        # Four warps exchange maxima within their own half of shared memory.
        _group_offset = self.num_compute_warps * self.threads_per_warp
        _my_base = cutlass.Int32(0)
        if is_second_compute_warp:
            _my_base = cutlass.Int32(_group_offset)
        has_tail = Int32(1)
        if cutlass.const_expr(self.warps_in_n == 2):
            warp = (_my_base + tidx) // self.threads_per_warp
            masks = cute.recast_tensor(common_params.smem_exchange, Int32)
            mask_base = self.num_total_compute_warps * self.threads_per_warp
            tails = Int32(0)
            if not is_order_chain_last_tile:
                # One bit per head reports a tail that can require the full FP8 range.
                minimum = tTR_rAcc.load().reduce(cute.ReductionOp.MIN, Float32(0.0), 0)
                tails = Int32(cute.arch.vote_ballot_sync(minimum * beta < -5.0))
                if cute.arch.lane_idx() == 0:
                    masks[mask_base + warp] = tails
            common_params.smem_exchange[_my_base + tidx] = row_max_new
            if is_second_compute_warp:
                self.softmax_exchange_sync_bar_1.arrive_and_wait()
            else:
                self.softmax_exchange_sync_bar_0.arrive_and_wait()
            row_max_new = cute.arch.fmax(
                row_max_new,
                common_params.smem_exchange[
                    _my_base + (tidx + 64) % (self.num_compute_warps * self.threads_per_warp)
                ],
            )

            # The two warps for a head share the scale of the same PV accumulator.
            if not is_order_chain_last_tile:
                mask = tails | masks[mask_base + (warp ^ 2)]
                has_tail = (mask >> cute.arch.lane_idx()) & 1

        # Each group waits for the previous tile's statistics in TMEM.
        # Group one pre-arrives at the first order barrier to start the chain.
        if is_second_compute_warp:
            self.softmax_order_bar_1.arrive_and_wait()
        else:
            self.softmax_order_bar_0.arrive_and_wait()

        other_row_max, other_row_sum, prior_peak = self.load_other_group_metadata(
            common_params, softmax_params, p_cor_producer_state
        )
        row_max_new = cute.arch.fmax(row_max_new, other_row_max)
        row_max = other_row_max
        row_sum = other_row_sum

        # In [-5, 5], even 56 * 2**-10 stays normal in E4M3.
        # The last tile restores the true raw maximum and scale 448 for the split reducer.
        p_scale = Float32(_P_SCALE)
        peak = Float32(math.inf)
        has_headroom = prior_peak != math.inf
        if has_headroom:
            row_max_new = cute.arch.fmax(row_max_new, prior_peak)
            if not is_order_chain_last_tile and has_tail == 0 and row_max_new * beta <= 5.0:
                peak = row_max_new
                p_scale = Float32(_P_LOW_SCALE)
                if row_max != self.init_row_max and (peak - row_max) * beta <= _P_HEADROOM:
                    row_max_new = row_max

        # Center before scaling to preserve differences between large logits.
        correction_factor = cute.math.exp2((row_max - row_max_new) * beta, fastmath=True)
        if has_headroom and p_scale == _P_SCALE:
            # Convert the prior mass and PV accumulator to the full scale together.
            correction_factor = correction_factor * (_P_SCALE / _P_LOW_SCALE)
        for i in cutlass.range(cute.size(tTR_rAcc), vectorize=True, unroll_full=True):
            centered = tTR_rAcc[i] - row_max_new
            tTR_rAcc[i] = cute.math.exp2(centered * beta, fastmath=True) * p_scale

        tTR_rS = cute.make_fragment_like(tTR_tS, self.q_dtype)

        tTR_rS.store(tTR_rAcc.load().to(self.q_dtype))

        # create sP
        p_stage = p_mma_producer_state.index
        sP = softmax_params.sP[None, None, None, (None, p_stage)]
        sP_mk_view = cute.make_tensor(
            sP.iterator,
            cute.make_layout(
                (
                    (sP.shape[0][0], sP.shape[1]),
                    (sP.shape[0][1], sP.shape[2], sP.shape[3]),
                ),
                stride=(
                    (sP.stride[0][0], sP.stride[1]),
                    (sP.stride[0][1], sP.stride[2], sP.stride[3]),
                ),
            ),
        )
        # change to PISL
        sP_wo_swizzle_iter = cute.recast_ptr(sP.iterator, swizzle_=None)
        swizzle_bits = int(math.log2(self.mma_pv_tiler[2] * self.q_dtype.width // 8 // 32)) + 1
        swizzle_base = 3 if self.q_dtype.width == 16 else 4
        sP_swizzle = cute.make_swizzle(swizzle_bits, swizzle_base, 3)
        sP_mk_view = cute.make_tensor(
            sP_wo_swizzle_iter,
            cute.make_composed_layout(sP_swizzle, 0, sP_mk_view.layout),
        )
        universal_copy_bits = 128
        smem_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.q_dtype,
            num_bits_per_copy=universal_copy_bits,
        )
        smem_tiled_copy = cute.make_tiled_copy_D(smem_copy_atom, tmem_tiled_copy)
        smem_thr_copy = smem_tiled_copy.get_slice(tidx)
        rP_copy_view = smem_thr_copy.retile(tTR_rS)
        sP_copy_view = smem_thr_copy.partition_D(sP_mk_view)

        # Preserve the FP32 mass of the tails. Only the PV tensor core input uses E4M3.
        mass = tTR_rAcc.load().reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
        row_sum = row_sum * correction_factor + mass

        # Publish an immutable record to the correction warps and the next softmax tile.
        p_cor_producer_state, row_max_new = self.exchange_p_cor_metadata(
            common_params,
            softmax_params,
            correction_factor,
            row_sum,
            peak,
            row_max_new,
            tAcc,
            tidx,
            p_cor_producer_state,
        )
        if is_second_compute_warp:
            if is_order_chain_last_tile:
                self.softmax_order_bar_0.arrive_and_wait()  # g1 -> g0, final even tile
            else:
                self.softmax_order_bar_0.arrive_unaligned()  # g1 -> g0
        else:
            if is_order_chain_last_tile:
                self.softmax_order_bar_1.arrive_and_wait()  # g0 -> g1, final odd tile
            else:
                self.softmax_order_bar_1.arrive_unaligned()  # g0 -> g1

        softmax_params.p_mma_pipeline.producer_acquire(p_mma_producer_state)
        cute.copy(smem_tiled_copy, rP_copy_view, sP_copy_view)

        # fence between smem store and mma o
        cute.arch.fence_view_async_shared()
        softmax_params.p_mma_pipeline.producer_commit(p_mma_producer_state)
        p_mma_producer_state.advance()

        mma_s_consumer_state.advance()

        return (
            mma_s_consumer_state,
            p_mma_producer_state,
            p_cor_producer_state,
            row_max_new,
            row_sum,
            correction_factor,
        )

    @cute.jit
    def _tmem_load_partition(
        self, common_params: SimpleNamespace, tiled_mma_pv: cute.TiledMma, iter_n: int
    ) -> tuple[cute.TiledMma, cute.TiledMma, cute.TiledMma, cute.TiledMma, cute.TiledMma]:
        """Tensor memory load partition for rescale and epilogue.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param tiled_mma_pv: The tiled mma pv
        :type tiled_mma_pv: cute.TiledMma
        :param iter_n: The iteration number
        :type iter_n: int

        :return: The tiled mma pv, the tiled mma pv, the tiled mma pv, the tiled mma pv, the tiled mma pv
        :rtype: tuple[cute.TiledMma, cute.TiledMma, cute.TiledMma, cute.TiledMma, cute.TiledMma]
        """

        tOtO_shape = tiled_mma_pv.partition_shape_C(cute.select(self.mma_pv_tiler, mode=[0, 1]))
        tOtO = tiled_mma_pv.make_fragment_C(tOtO_shape)
        tOtO_layout = cute.append(
            tOtO.layout,
            cute.make_layout(
                common_params.L // self.mma_pv_tiler[1],
                stride=self.mma_pv_tiler[1] // self.warps_in_n,
            ),
        )
        tOtO = cute.make_tensor(common_params.tmem_ptr + self.tmem_o_offset, tOtO_layout)
        tOtO = tOtO[None, None, None, iter_n]

        tAcc = tOtO[(None, None), 0, 0]

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        tmem_load_tiled_copy = tcgen05.make_tmem_copy(tmem_load_atom, tAcc)
        tmem_load_thr_copy = tmem_load_tiled_copy.get_slice(
            common_params.tidx % (self.num_compute_warps * self.threads_per_warp)
        )

        cta_pv_tiler = (
            self.mma_pv_tiler[0] // self.cluster_shape_mnk[0],
            self.mma_pv_tiler[1],
            self.mma_pv_tiler[2],
        )
        # Flatten divide and partition global tensors for O
        cta_pv_tiler_mn = cute.select(cta_pv_tiler, mode=[0, 1])

        gO = None
        if cutlass.const_expr(common_params.mAccO is not None):
            gO = cute.local_tile(
                common_params.mAccO[None, common_params.blk_coord[3], None, None, None],
                cta_pv_tiler_mn,
                (
                    common_params.blk_coord[0],
                    iter_n,
                    common_params.blk_coord[1],
                    common_params.blk_coord[2],
                ),
            )
            cO = cute.local_tile(
                cute.make_identity_tensor(
                    common_params.mAccO[None, common_params.blk_coord[3], None, None, None].shape
                ),
                cta_pv_tiler_mn,
                (
                    common_params.blk_coord[0],
                    iter_n,
                    common_params.blk_coord[1],
                    common_params.blk_coord[2],
                ),
            )
        else:
            gO = cute.local_tile(
                common_params.mO,
                cta_pv_tiler_mn,
                (
                    common_params.blk_coord[0],
                    iter_n,
                    common_params.blk_coord[1],
                    common_params.blk_coord[2],
                ),
            )
            cO = cute.local_tile(
                cute.make_identity_tensor(common_params.mO.shape),
                cta_pv_tiler_mn,
                (
                    common_params.blk_coord[0],
                    iter_n,
                    common_params.blk_coord[1],
                    common_params.blk_coord[2],
                ),
            )
        tTR_tAcc = tmem_load_thr_copy.partition_S(tAcc)
        tTR_gO = tmem_load_thr_copy.partition_D(gO)
        tTR_cO = tmem_load_thr_copy.partition_D(cO)
        tTR_rAcc = cute.make_fragment_like(tTR_gO, self.acc_dtype)
        return tmem_load_tiled_copy, tAcc, tTR_tAcc, tTR_gO, tTR_cO, tTR_rAcc

    def get_correction_factor(
        self,
        common_params: SimpleNamespace,
        p_cor_consumer_state: pipeline.PipelineState,
    ) -> tuple[
        pipeline.PipelineState,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Float32,
        cutlass.Int32,
    ]:
        """Get the correction factor from the P correction consumer state.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param p_cor_consumer_state: The P correction consumer state
        :type p_cor_consumer_state: pipeline.PipelineState

        :return: The P correction consumer state, the row_sum, the row_max, and the correction factor
        :rtype: tuple[pipeline.PipelineState, cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Int32]
        """
        common_params.p_cor_pipeline.consumer_wait(p_cor_consumer_state)
        tidx = common_params.tidx % (self.num_compute_warps * self.threads_per_warp)
        # load correction factor
        _, tAcc, _, _, _, _ = self._tmem_load_partition(
            common_params, common_params.tiled_mma_pv, 0
        )
        corr_layout = cute.make_layout(
            (tAcc.shape[0], (4, tAcc.shape[1][1]), self.p_cor_stage),
            stride=(tAcc.stride[0], (1, tAcc.stride[1][1]), 4),
        )
        tCor = cute.make_tensor(common_params.tmem_ptr + self.correction_factor_offset, corr_layout)
        cCor = cute.make_identity_tensor(tCor.shape)
        corr_tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(4)), self.acc_dtype
        )
        corr_tmem_load_tiled_copy = tcgen05.make_tmem_copy(corr_tmem_load_atom, tCor)
        corr_tmem_load_thr_copy = corr_tmem_load_tiled_copy.get_slice(tidx)
        tCor_for_copy = corr_tmem_load_thr_copy.partition_S(tCor)
        cCor_for_copy = corr_tmem_load_thr_copy.partition_D(cCor)
        rCor = cute.make_fragment_like(cCor_for_copy[None, None, None, 0], self.acc_dtype)
        cute.copy(
            corr_tmem_load_tiled_copy,
            tCor_for_copy[None, None, None, p_cor_consumer_state.index],
            rCor,
        )
        row_sum = rCor[0]
        row_max = rCor[1]
        correction_factor = rCor[2]
        no_correction = Int32(correction_factor == 1.0)

        cute.arch.fence_view_async_tmem_load()
        common_params.p_cor_pipeline.consumer_release(p_cor_consumer_state)
        p_cor_consumer_state.advance()
        return p_cor_consumer_state, row_sum, row_max, correction_factor, no_correction

    @cute.jit
    def _rescale_d_tile(
        self,
        common_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        iter_n: cutlass.Int32,
        correction_factor: cutlass.Float32,
        skip_correction: cutlass.Boolean,
    ):
        """Wait for the O accumulator's D tile ``iter_n``, scale it in TMEM by
        ``correction_factor`` (unless ``skip_correction``) and release it."""
        common_params.mma_o_pipeline.consumer_wait(mma_o_consumer_state)
        if not skip_correction:
            self._rescale_tmem(common_params, iter_n, correction_factor)
        cute.arch.fence_view_async_tmem_store()
        common_params.mma_o_pipeline.consumer_release(mma_o_consumer_state)

    @cute.jit
    def _rescale_tmem(
        self,
        common_params: SimpleNamespace,
        iter_n: cutlass.Int32,
        correction_factor: cutlass.Float32,
    ):
        """Scale the O accumulator's D tile ``iter_n`` in TMEM by ``correction_factor``."""
        # tmem load tiled copy and partition results.
        tmem_load_tiled_copy, tAcc, tTR_tAcc, tTR_gO, tTR_cO, tTR_rAcc = self._tmem_load_partition(
            common_params, common_params.tiled_mma_pv, iter_n
        )

        # tmem store tiled copy
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)), self.acc_dtype
        )
        tmem_store_tiled_copy = tcgen05.make_tmem_copy(tmem_store_atom, tAcc)

        # load o
        cute.copy(tmem_load_tiled_copy, tTR_tAcc, tTR_rAcc)
        # rescale, using `mul_packed_f32x2` to reduce the number of instructions
        for i in cutlass.range(cute.size(tTR_rAcc), vectorize=True, unroll_full=True):
            tTR_rAcc[i] = tTR_rAcc[i] * correction_factor

        # store o to tensor memory for next k tile
        cute.copy(tmem_store_tiled_copy, tTR_rAcc, tTR_tAcc)

    @cute.jit
    def rescale(
        self,
        common_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        correction_factor: cutlass.Float32,
        no_correction: cutlass.Int32,
    ) -> pipeline.PipelineState:
        """Rescale for one k-tile. Updates the related pipeline state.

        :param common_params: The common parameters
        :type common_params: SimpleNamespace
        :param mma_o_consumer_state: The mma o consumer state
        :type mma_o_consumer_state: pipeline.PipelineState
        :param correction_factor: The correction factor
        :type correction_factor: cutlass.Float32
        :param no_correction: Whether to apply correction factor
        :type no_correction: cutlass.Int32

        :return: The MMA o consumer state
        :rtype: pipeline.PipelineState
        """
        skip_correction = cute.arch.vote_all_sync(no_correction == 1)
        for iter_n in cutlass.range(self.iterations_pv_n, unroll=1):
            self._rescale_d_tile(
                common_params,
                mma_o_consumer_state,
                iter_n,
                correction_factor,
                skip_correction,
            )
            mma_o_consumer_state.advance()

        return mma_o_consumer_state

    @cute.jit
    def _store_row_segment(self, src: cute.Tensor, dst: cute.Tensor):
        """Store a thread's output segment (one row's contiguous columns, 32-byte aligned)
        with 256-bit stores: half the instructions of 128-bit ones, each touching one line, so
        the epilogue holds the LSU (shared with the K loader's gathers) half as long."""
        words = cute.make_tensor(
            cute.recast_ptr(src.iterator, dtype=cutlass.Int32),
            cute.make_layout(cute.size(src) * src.element_type.width // 32),
        )
        addr = dst.iterator.toint()
        for v in cutlass.range_constexpr(cute.size(words) // 8):
            st_global_v8_b32(addr + v * 32, [words[8 * v + i] for i in range(8)])

    @cute.jit
    def _epilogue_store(
        self,
        common_params: SimpleNamespace,
        epilogue_params: SimpleNamespace,
        mma_o_consumer_state: pipeline.PipelineState,
        row_sum: cutlass.Float32,
        row_max: cutlass.Float32,
    ) -> pipeline.PipelineState:
        """Store one normalized FP32 partial, its raw maximum and its FP32 mass."""
        tidx = common_params.tidx % (self.num_compute_warps * self.threads_per_warp)

        row_sum = self._sum_halves(common_params, row_sum)
        inv_sum = cute.arch.rcp_approx(cute.arch.fmax(row_sum, Float32(1e-30)))
        # FP8 PV commits each D tile separately; consume every pipeline entry.
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            common_params.mma_o_pipeline.consumer_wait(mma_o_consumer_state)
            # tmem load tiled copy and partition results.
            tmem_load_tiled_copy, tAcc, tTR_tAcc, tTR_gO, tTR_cO, tTR_rAcc = (
                self._tmem_load_partition(common_params, common_params.tiled_mma_pv, iter_n)
            )

            # load o
            cute.copy(tmem_load_tiled_copy, tTR_tAcc, tTR_rAcc)

            # apply output scale and normalize by row_sum
            for i in cutlass.range(cute.size(tTR_rAcc), vectorize=True, unroll_full=True):
                tTR_rAcc[i] = (tTR_rAcc[i] * inv_sum) * epilogue_params.output_scale

            if cute.elem_less(tTR_cO[0][0], common_params.H):
                self._store_row_segment(tTR_rAcc, tTR_gO)

            if cutlass.const_expr(iter_n == 0):
                head = common_params.blk_coord[0] * self.cta_heads + tidx
                if tidx < self.cta_heads and head < common_params.H:
                    _, tile, batch, split = common_params.blk_coord
                    stats = epilogue_params.mStats
                    stats[head, split, tile, batch, 0] = row_max
                    stats[head, split, tile, batch, 1] = row_sum
            cute.arch.fence_view_async_tmem_load()
            common_params.mma_o_pipeline.consumer_release(mma_o_consumer_state)
            mma_o_consumer_state.advance()

        return mma_o_consumer_state

    @staticmethod
    def _compute_grid(
        batch_size: cutlass.Int32,
        num_q_tiles: cutlass.Int32,
        split_kv: cutlass.Int32,
        cluster_shape_mnk: tuple[int, int, int],
        max_active_clusters: int,
        is_persistent: bool,
    ) -> tuple[MLAStaticTileSchedulerParams, tuple[int, int, int]]:
        """Build the persistent split-KV tile schedule and launch grid."""
        tile_sched_params = create_mla_static_tile_scheduler_params(
            is_persistent,
            batch_size,
            num_q_tiles,
            cluster_shape_mnk,
            split_kv,
        )
        grid = MLAStaticTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)

        return tile_sched_params, grid

    @staticmethod
    def get_workspace_size(
        H: int,
        S: int,
        D: int,
        B: int,
        split_kv: int,
        acc_dtype: type[cutlass.Numeric],
    ) -> int:
        """Get the extra workspace(device memory) size for the MLA kernel when split_kv is not 1.

        :param H: The height of the output tensor C
        :type H: int
        :param S: The sequence length of the output tensor C
        :type S: int
        :param D: The depth of the output tensor C
        :type D: int
        :param B: The batch size of the output tensor C
        :type B: int
        :param split_kv: The split key-value of the output tensor C
        :type split_kv: int
        :param acc_dtype: The data type of the output tensor C
        :type acc_dtype: type[cutlass.Numeric]

        :return: The workspace size for the MLA kernel
        :rtype: int
        """
        if split_kv == 1:
            return 0
        # The first workspace mode is the physical MMA-M row extent. Direct
        # callers may still pass a logical H < 128, so preserve the M128 floor
        # used by initialize_workspace(). The flat internal path passes 128.
        workspace_rows = max(H, 128)
        elements = B * workspace_rows * S * split_kv
        if elements * D >= 1 << 31:
            raise ValueError("Padded split workspace exceeds INT32 element offsets")
        return elements * (D + 2) * acc_dtype.width // 8

    @cute.jit
    def initialize_workspace(
        self,
        H: cutlass.Int32,
        D: cutlass.Int32,
        S: cutlass.Int32,
        B: cutlass.Int32,
        split_kv: cutlass.Int32,
        acc_dtype: type[cutlass.Numeric],
        workspace: cute.Tensor,
    ) -> tuple[cute.Tensor, cute.Tensor]:
        """Initialize the workspace for the MLA kernel. Construct the intermediate tensors
        acc_o and acc_stats.

        :param H: The height of the output tensor C
        :type H: cutlass.Int32
        :param D: The depth of the output tensor C
        :type D: cutlass.Int32
        :param S: The sequence length of the output tensor C
        :type S: cutlass.Int32
        :param B: The batch size of the output tensor C
        :type B: cutlass.Int32
        :param split_kv: The split key-value of the output tensor C
        :type split_kv: cutlass.Int32
        :param acc_dtype: The data type of the output tensor C
        :type acc_dtype: type[cutlass.Numeric]
        :param workspace: The workspace tensor
        :type workspace: cute.Tensor

        :return: The output tensor C and the workspace tensor
        :rtype: tuple[cute.Tensor, cute.Tensor]
        """
        acc_o, acc_stats = None, None
        if cutlass.const_expr(workspace is not None):
            # The first workspace mode is the physical MMA-M row extent.
            # Preserve the M128 floor for direct callers that pass H < 128.
            workspace_rows = cutlass.max(H, cutlass.Int32(128))
            align = 256 // self.q_dtype.width
            acc_o_layout = cute.make_layout(
                (workspace_rows, split_kv, D, S, B),
                stride=(
                    cute.assume(split_kv * D, align),
                    cute.assume(D, align),
                    1,
                    cute.assume(split_kv * workspace_rows * D, align),
                    cute.assume(workspace_rows * split_kv * S * D, align),
                ),
            )
            acc_o_iter = cute.recast_ptr(workspace.iterator, dtype=acc_dtype)
            acc_o = cute.make_tensor(acc_o_iter, acc_o_layout)
            acc_stats_layout = cute.make_layout(
                (workspace_rows, split_kv, S, B, 2),
                stride=(
                    2 * split_kv,
                    2,
                    2 * workspace_rows * split_kv,
                    2 * workspace_rows * split_kv * S,
                    1,
                ),
            )
            # Stream-K stores BF16 vectors. All schedules store pairs of FP32 statistics.
            elements = cute.cosize(acc_o_layout)
            if cutlass.const_expr(self.stream_k):
                elements = elements // 2
            acc_stats = cute.make_tensor(acc_o_iter + elements, acc_stats_layout)
        return acc_o, acc_stats


# --- Variable-length sparse MLA decode specialization ---

__all__ = ["VarlenSparseMlaDecodeRunner"]

_LATENT, _ROPE = 512, 64
SC_TINY_SPLITS = 9
SC_HELPERS_MIN_IDLE = 16
SC_HELPERS_MAX_TASKS_PER_CTA = 12
PAIR_MAX_SPLITS = 8


def _asm(
    result: ir.Type | None,
    operands: list[cutlass.Numeric],
    text: str,
    constraints: str,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> ir.Value | None:
    return llvm.inline_asm(
        result,
        [x.ir_value(loc=loc, ip=ip) for x in operands],
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _i32(
    op: str,
    args: list[cutlass.Numeric],
    constraints: str,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> Int32:
    return Int32(_asm(Int32.mlir_type, args, op, "=r," + constraints, loc, ip))


def _vector_load(
    dtype: type[cutlass.Numeric],
    size: int,
    args: list[cutlass.Numeric],
    op: str,
    constraints: str,
    loc: ir.Location | None,
    ip: ir.InsertionPoint | None,
) -> list:
    ty = llvm.StructType.get_literal([dtype.mlir_type] * size)
    result = _asm(ty, args, op, constraints, loc, ip)
    return [
        dtype(llvm.extractvalue(dtype.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(size)
    ]


@dsl_user_op
def ldg_f32x4_if(
    addr: cutlass.Int64,
    pred: cutlass.Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> list[Float32]:
    op = (
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; "
        "mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
        "@p ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4]; }"
    )
    return _vector_load(Float32, 4, [Int64(addr), Int32(pred)], op, "=f,=f,=f,=f,l,r", loc, ip)


@dsl_user_op
def ldg_cg(
    addr: cutlass.Int64, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> Int32:
    return _i32("ld.global.cg.b32 $0, [$1];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def ld_acquire_gpu(
    addr: cutlass.Int64, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> Int32:
    return _i32("ld.acquire.gpu.global.b32 $0, [$1];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def ld_relaxed_gpu(
    addr: cutlass.Int64, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> Int32:
    return _i32("ld.relaxed.gpu.global.b32 $0, [$1];", [Int64(addr)], "l", loc, ip)


@dsl_user_op
def st_relaxed_gpu(
    addr: cutlass.Int64,
    val: cutlass.Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    _asm(None, [Int64(addr), Int32(val)], "st.relaxed.gpu.global.b32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def st_global_i32(
    addr: cutlass.Int64,
    val: cutlass.Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    _asm(None, [Int64(addr), Int32(val)], "st.global.b32 [$0], $1;", "l,r", loc, ip)


@dsl_user_op
def red_add_release_global(
    addr: cutlass.Int64,
    val: cutlass.Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    _asm(
        None, [Int64(addr), Int32(val)], "red.release.gpu.global.add.s32 [$0], $1;", "l,r", loc, ip
    )


@dsl_user_op
def _increment(
    addr: cutlass.Int64,
    order: str,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Int32:
    op = f"atom.{order}.gpu.global.add.s32 $0, [$1], $2;"
    return _i32(op, [Int64(addr), Int32(1)], "l,r", loc, ip)


@dsl_user_op
def fence_gpu(*, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None) -> None:
    _asm(None, [], "fence.acq_rel.gpu;", "", loc, ip)


@dsl_user_op
def nanosleep(
    ns: cutlass.Int32, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> None:
    _asm(None, [Int32(ns)], "nanosleep.u32 $0;", "r", loc, ip)


@dsl_user_op
def pack_bf16x2(
    lo: Float32, hi: Float32, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> Int32:
    return _i32("cvt.rn.bf16x2.f32 $0, $1, $2;", [Float32(hi), Float32(lo)], "f,f", loc, ip)


@dsl_user_op
def pack_f16x2_rn(
    lo: Float32, hi: Float32, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> Int32:
    return _i32("cvt.rn.f16x2.f32 $0, $1, $2;", [Float32(hi), Float32(lo)], "f,f", loc, ip)


@dsl_user_op
def bf16_lo(
    word: cutlass.Int32, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> Float32:
    return Float32(_asm(Float32.mlir_type, [Int32(word)], "shl.b32 $0, $1, 16;", "=f,r", loc, ip))


@dsl_user_op
def bf16_hi(
    word: cutlass.Int32, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> Float32:
    return Float32(
        _asm(Float32.mlir_type, [Int32(word)], "and.b32 $0, $1, 0xffff0000;", "=f,r", loc, ip)
    )


@dsl_user_op
def st_global_f32(
    addr: cutlass.Int64,
    val: cutlass.Float32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    _asm(None, [Int64(addr), Float32(val)], "st.global.f32 [$0], $1;", "l,f", loc, ip)


@dsl_user_op
def ldg_cg_f32(
    addr: cutlass.Int64, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> Float32:
    return Float32(
        _asm(Float32.mlir_type, [Int64(addr)], "ld.global.cg.f32 $0, [$1];", "=f,l", loc, ip)
    )


@dsl_user_op
def ldg_cg_f32_if(
    addr: cutlass.Int64,
    pred: cutlass.Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> Float32:
    op = "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; @p ld.global.cg.f32 $0, [$1]; }"
    return Float32(_asm(Float32.mlir_type, [Int64(addr), Int32(pred)], op, "=f,l,r", loc, ip))


@dsl_user_op
def ld_shared_v4(
    addr: cutlass.Int32, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> list[Int32]:
    op = "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];"
    return _vector_load(Int32, 4, [Int32(addr)], op, "=r," * 4 + "r", loc, ip)


@dsl_user_op
def ldg_v8_no_alloc(
    addr: cutlass.Int64, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> list[Int32]:
    op = "ld.global.L1::no_allocate.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];"
    return _vector_load(Int32, 8, [Int64(addr)], op, "=r," * 8 + "l", loc, ip)


@dsl_user_op
def ldg_partial_if(
    addr: Int64,
    pred: Int32,
    width: int,
    words_per_lane: int,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> list[Int32]:
    """Load this lane's partial as one or two vectors, zeroing inactive splits."""
    regs = ", ".join(f"${i}" for i in range(width))
    zero = "".join(f"mov.b32 ${i}, 0; " for i in range(width))
    op = (
        f"{{ .reg .pred p; setp.ne.b32 p, ${width + 1}, 0; "
        f"{zero}@p ld.global.cg.v{width}.b32 {{{regs}}}, [${width}]; }}"
    )
    words = []
    for offset in range(0, words_per_lane * 4, 4 * width):
        args = [Int64(addr + offset), Int32(pred)]
        words.extend(_vector_load(Int32, width, args, op, "=r," * width + "l,r", loc, ip))
    return words


@dsl_user_op
def st_global_output_if(
    addr: Int64,
    words: list[Int32],
    pred: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Write four or eight packed pairs for a live head."""
    width = len(words)
    regs = ", ".join(f"${i + 1}" for i in range(width))
    op = (
        f"{{ .reg .pred p; setp.ne.b32 p, ${width + 1}, 0; "
        f"@p st.global.L1::no_allocate.v{width}.b32 [$0], {{{regs}}}; }}"
    )
    args = [Int64(addr), *[Int32(w) for w in words], Int32(pred)]
    _asm(None, args, op, "l" + ",r" * (width + 1), loc, ip)


@dsl_user_op
def tmem_ld_x16(
    addr: cutlass.Int32, *, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None
) -> list[Float32]:
    regs = ", ".join(f"${i}" for i in range(16))
    op = "tcgen05.ld.sync.aligned.32x32b.x16.b32 {" + regs + "}, [$16];"
    return _vector_load(Float32, 16, [Int32(addr)], op, "=f," * 16 + "r", loc, ip)


@dsl_user_op
def tmem_wait_ld(*, loc: ir.Location | None = None, ip: ir.InsertionPoint | None = None) -> None:
    _asm(None, [], "tcgen05.wait::ld.sync.aligned;", "", loc, ip)


class StreamKScheduler:
    """Walk one cluster's contiguous share of planned tiles, one row at a time."""

    def __init__(
        self,
        kernel: "VarlenSparseMlaDecodeFP8",
        lens: cute.Tensor,
        row: Int32,
        off: Int32,
        p: Int32,
        rem: Int32,
        states: cute.Tensor | None = None,
    ) -> None:
        self.kernel, self.lens, self.states = kernel, lens, states
        self.row, self.off, self.p, self.rem = row, off, p, rem

    def __extract_mlir_values__(self) -> list[ir.Value]:
        return [x.ir_value() for x in (self.row, self.off, self.p, self.rem)]

    def __new_from_mlir_values__(self, values: list[ir.Value]) -> "StreamKScheduler":
        return StreamKScheduler(self.kernel, self.lens, *map(Int32, values), states=self.states)

    def take(self) -> Int32:
        """Planned tiles of the current unit."""
        return cutlass.min(self.p - self.off, self.rem)

    def get_current_work(self) -> WorkTileInfo:
        cta = cute.arch.block_idx()[0] % 2
        return WorkTileInfo((cta, Int32(0), self.row, Int32(0)), self.rem > 0)

    def advance_to_next_work(self) -> None:
        u = cute.arch.make_warp_uniform
        take = self.take()
        end = self.off + take
        step = end // self.p
        self.rem = u(self.rem - take)
        self.row = u(self.row + step)
        self.off = u(end - step * self.p)
        nxt_row = cutlass.min(self.row, self.lens.shape[0] - 1)
        if cutlass.const_expr(self.states is None):
            nxt = self.kernel._plan_tiles(self.lens[nxt_row])
        else:
            nxt = self.kernel._kept_tiles(self.states, nxt_row)
        self.p = u(self.p + step * (u(nxt) - self.p))


class VarlenSparseMlaDecodeFP8(_VarlenSparseMlaBaseFP8):
    """Two-CTA sparse attention over precomputed lists of global KV pool rows."""

    PAIR_ROW_MASK = (1 << PAIR_BIT_0) - 1
    SC_ARRIVED_WORD = 9
    SC_GEN_WORD = 11
    SC_HELPER_WORD = 18
    SC_HELPER_ALT_WORD = 13
    SC_MAX_SPLITS = 12
    SK_SNAP = 4
    Q_PREFETCH_TILES = 6
    SK_SHARE_WORDS = 16
    SK_TABLE_LANE_ROWS = 16

    def __init__(
        self, max_active_clusters: int, k_cap: int, num_heads: int, topk: int,
        reg_nums: tuple,
        pair_rows: bool,
        stream_k: bool, sk_kept: bool,
        kv_inplace: bool, kv_stages: int, umma_ptx: bool,
        q_by_k_loader: bool, q_first: bool, pdl: bool, attend_q_early: bool,
        shared_list_early: bool, split_combine: bool, split_combine_tmem: bool,
        sc_helpers: bool, sc_helper_group: int, sc_single: bool, sc_vec: int,
        sc_pair: bool, table_rows: int, cache_counts: bool, prefetch_splits: int,
    ) -> None:  # fmt: skip
        assert kv_stages in (4, 5)
        super().__init__(
            Float32, (128, 128), (128, 256), max_active_clusters,
            num_heads=num_heads, seq_len_q=1, reducer_max_splits=32,
            load_k_stage=kv_stages if kv_inplace else 3,
            load_v_stage=kv_stages if kv_inplace else 2,
            reg_nums=reg_nums, umma_ptx=umma_ptx,
        )  # fmt: skip
        assert k_cap % self.mma_qk_tiler[1] == 0, "k_cap must be a multiple of 128"
        self.pdl = pdl
        assert (self.mma_qk_warp_id, self.load_tma_k_warp_id) == (8, 9)
        assert self.threads_per_cta == 16 * 32
        self.group_threads = self.num_compute_warps * self.threads_per_warp
        self.cta_heads = self.mma_pv_tiler[0] // self.cluster_shape_mnk[0]
        self.thread_cols = self.mma_pv_tiler[1] // self.warps_in_n
        self.k_cap, self.half_tile = k_cap, self.mma_qk_tiler[1] // 2
        self.pair_rows = pair_rows
        self.attn_mult = 2 if pair_rows else 1
        self.list_cap = k_cap * self.attn_mult
        self.kv_inplace = kv_inplace
        self.k_ring_stages, self.v_ring_stages = 3, 2
        self.kv_rope_ring = kv_inplace and kv_stages == 5
        self.topk = topk
        self.stream_k, self.sk_kept = stream_k, sk_kept
        tile = self.mma_qk_tiler[1]
        self.sk_min_share = self.sk_plan_max(topk, pair_rows, self.list_cap // tile)
        self.q_by_k_loader, self.q_first = q_by_k_loader, q_first
        self.attend_q_early = attend_q_early
        self.shared_list_early = shared_list_early

        self.launch_reg_num = 65536 // self.threads_per_cta // 8 * 8
        # The two softmax groups, correction group and producer group share the CTA pool.
        compute_regs = 2 * self.softmax_reg_num + self.correction_reg_num
        producer_budget = 4 * self.launch_reg_num - compute_regs
        assert self.producer_reg_num <= producer_budget

        self.split_combine, self.split_combine_tmem = split_combine, split_combine_tmem
        self.sc_helpers, self.sc_helper_group = sc_helpers, sc_helper_group
        assert not prefetch_splits or self.reducer_d_tiles == 1, (
            "Prefetching split vectors requires one reducer tile across the latent dimension"
        )
        self.prefetch_splits = prefetch_splits
        self.cache_counts = cache_counts
        self.table_rows = table_rows
        self.sc_single, self.sc_vec, self.sc_pair = sc_single, sc_vec, sc_pair

    @cute.jit
    def _state_addr(self, states_base: Int64, row) -> Int64:
        return states_base + Int64(row) * (STATE_WORDS * 4)

    @cute.jit
    def _list_addr(self, lists_base: Int64, row) -> Int64:
        return lists_base + Int64(row) * (self.k_cap * 4)

    def _kv_pipeline(
        self, ptr, layout, stages: int, *, is_v: bool = False
    ) -> pipeline.PipelineAsyncUmma:
        """The in-place path reuses a K stage for V after QK consumes its keys.

        With separate rings both V loaders also release the K stage after
        copying its data. One V stage receives four 8 KiB blocks.
        """
        bulk = is_v and not self.kv_inplace
        producer = (
            pipeline.PipelineOp.TmaLoad if bulk else pipeline.PipelineOp.AsyncLoad,
            pipeline.CooperativeGroup(pipeline.Agent.Thread, 1 if bulk else self.threads_per_warp),
        )
        consumer = (
            pipeline.PipelineOp.TCGen05Mma,
            pipeline.CooperativeGroup(pipeline.Agent.Thread, 1 if self.kv_inplace or is_v else 3),
        )
        full = (
            pipeline.MbarrierArray(ptr, stages, producer, tx_count=self.half_tile * self.latent_dim)
            if bulk
            else pipeline.MbarrierArray(ptr, stages, producer)
        )
        return cluster_pipeline(
            pipeline.PipelineAsyncUmma(
                full,
                pipeline.MbarrierArray(ptr + stages, stages, consumer),
                stages,
                None,
                pipeline.PipelineAsyncUmma._compute_peer_cta_mask(layout),
                tcgen05.CtaGroup.TWO,
            )
        )

    @cute.jit
    def copy_peer_v(self, kv_base: Int64, stage_lat: Int32, rows: tuple, cta: Int32):
        """Fill the K blocks freed by QK with this CTA's V columns for the peer's keys."""
        lane = cute.arch.lane_idx()
        keys = self.mma_qk_tiler[1] // 2
        lat_cols = self.mma_qk_tiler[2]
        blk_bytes = keys * lat_cols
        row_bytes = self.latent_dim + self.rope_dim
        unit = lane % 8
        sub = lane // 8
        for half in cutlass.range_constexpr(keys // 32):
            for g in cutlass.range_constexpr(8):
                (r, nbytes) = self._row_or_zero_fill(
                    cute.arch.shuffle_sync(rows[half], 4 * g + sub)
                )
                kk = 32 * half + 4 * g + sub
                src = kv_base + Int64(r) * row_bytes + (cta * lat_cols + unit * 16)
                dst = stage_lat + (1 - cta) * blk_bytes + kk * lat_cols + (unit ^ kk % 8) * 16
                for j in cutlass.range_constexpr(2):
                    cp_async_16_zfill(dst + 2 * j * blk_bytes, src + 2 * j * lat_cols, nbytes)

    @cute.jit
    def gather_peer_v(self, p, rows, split_kv, tile_sched, work_tile, v_state):
        """Read list entries two tiles ahead and wait for QK before overwriting K."""
        load_v_pipeline = p.load_v_pipeline
        tile_n = self.mma_qk_tiler[1]
        lane = cute.arch.lane_idx()
        cta = Int32(cute.arch.block_idx_in_cluster() % 2)
        qk_done0 = load_v_pipeline.sync_object_empty.get_barrier(0)
        seq = Int32(0)
        while work_tile.is_valid_tile:
            blk_coord = work_tile.tile_idx
            k_index, k_tile_count = self._tile_range(rows, blk_coord, tile_sched, split_kv)
            row = blk_coord[2] * self.attn_mult
            total = self._unit_total(rows, blk_coord[2])
            list_addr = self._list_addr(p.lists_base, row)
            pos = k_index * tile_n + (1 - cta) * self.half_tile + lane
            r0 = self._list_entry(list_addr, pos, total)
            r1 = self._list_entry(list_addr, pos + 32, total)
            pos = pos + tile_n
            n0 = self._list_entry(list_addr, pos, total)
            n1 = self._list_entry(list_addr, pos + 32, total)
            t = Int32(0)
            while t < k_tile_count:
                pos = pos + tile_n
                m0, m1 = Int32(-1), Int32(-1)
                if t + 2 < k_tile_count:
                    m0 = self._list_entry(list_addr, pos, total)
                    m1 = self._list_entry(list_addr, pos + 32, total)
                stage = v_state.index
                cluster_wait(qk_done0 + stage, seq // self.load_k_stage % 2)
                stage_lat = self._k_stage_latent(p.sKC_addr, p.sVC_addr, stage)
                self.copy_peer_v(
                    p.kv_base, stage_lat, (self._pool_row(r0), self._pool_row(r1)), cta
                )
                load_v_pipeline.producer_commit(v_state)
                v_state.advance()
                seq = seq + 1
                t = t + 1
                r0, r1, n0, n1 = n0, n1, m0, m1
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        return v_state

    @cute.jit
    def _prefetch_q(self, kv: SimpleNamespace, next_row: Int32):
        """Prefetch the next query for this CTA into L2."""
        cta_rows = self.mma_qk_tiler[0] // 2
        head0 = kv.cta * cta_rows
        heads = cutlass.min(self.num_heads - head0, cta_rows)
        if next_row >= 0 and heads > 0 and (cute.arch.lane_idx() == 0):
            row_bytes = self.latent_dim + self.rope_dim
            bulk_prefetch_l2(
                kv.q_base + (Int64(next_row) * self.num_heads + head0) * row_bytes,
                heads * row_bytes,
            )

    @cute.jit
    def _pool_row(self, e: Int32) -> Int32:
        """Strip pair membership bits, preserving the -1 padding value."""
        if cutlass.const_expr(self.pair_rows):
            neg = Int32(0) - (e >> 31 & Int32(1))
            e = e & (Int32(self.PAIR_ROW_MASK) | neg)
        return e

    @cute.jit
    def _list_entry(self, list_addr: Int64, p: Int32, total: Int32) -> Int32:
        """Return -1 for padding so the loader zero fills the destination."""
        e = Int32(-1)
        if p < total:
            e = ldg_cg(list_addr + Int64(p) * 4)
        return e

    @cute.jit
    def _list_entry_any(self, list_addr: Int64, p: Int32) -> Int32:
        """Clamp speculative reads to the allocated list, then mask them before use."""
        return ldg_cg(list_addr + Int64(cutlass.min(p, self.list_cap - 1)) * 4)

    @cute.jit
    def _mask_entry(self, e: Int32, p: Int32, total: Int32):
        """Entry ``e`` of key ``p``, or -1 (a zero-filled padding row) past the ``total`` keys."""
        if p >= total:
            e = Int32(-1)
        return e

    @cute.jit
    def _issue_unit_q(self, coord: cute.Coord, q: SimpleNamespace, state: pipeline.PipelineState):
        """Issue both halves of Q once QK has released the previous stage."""
        thread = q.tiled_mma_qk.get_slice(coord[0] % cute.size(q.tiled_mma_qk.thr_id))

        def partition(atom, tensor, smem, tiler):
            tile = cute.flat_divide(tensor, cute.select(tiler, mode=[0, 2]))
            src = cute.group_modes(thread.partition_A(tile), 0, 3)
            dst = cute.group_modes(smem, 0, 3)
            target, source = cpasync.tma_partition(atom, 0, cute.make_layout(1), dst, src)
            return atom, source[None, coord[1], None, coord[2]], target

        latent = partition(q.tma_atom_q_latent, q.mQL, q.sQ, self.mma_qk_tiler)
        rope = partition(q.tma_atom_q_rope, q.mQR, q.sQ_rope, self.mma_qk_rope_tiler)
        barrier = q.load_q_pipeline.producer_get_barrier(state)
        q.load_q_pipeline.producer_acquire(state)
        self.issue_q_tma_load(*latent, *rope, barrier)

    def _k_stage_latent(self, sKC_addr, sVC_addr, stage):
        lat_bytes = self.iterations_qk_latent * (self.mma_qk_tiler[1] // 2) * self.mma_qk_tiler[2]
        lat = sKC_addr + stage * lat_bytes
        if cutlass.const_expr(self.kv_inplace):
            past = Int32(stage >= self.k_ring_stages)
            lat = lat + past * (sVC_addr - sKC_addr - self.k_ring_stages * lat_bytes)
        return lat

    def _k_stage_rope(self, sKR_addr, sVC_addr, stage, count):
        lat_bytes = self.iterations_qk_latent * (self.mma_qk_tiler[1] // 2) * self.mma_qk_tiler[2]
        rope_bytes = self.mma_qk_tiler[1] // 2 * self.rope_dim
        rope = sKR_addr + stage * rope_bytes
        if cutlass.const_expr(self.kv_rope_ring):
            rope = sKR_addr + count % self.k_ring_stages * rope_bytes
        elif cutlass.const_expr(self.kv_inplace):
            last = Int32(stage == self.k_ring_stages)
            rope = rope + last * (sVC_addr + lat_bytes - sKR_addr - self.k_ring_stages * rope_bytes)
        return rope

    def _mma_qk_ptx(self, qk_params: SimpleNamespace, tStS: cute.Tensor, kc_stage, k_count=None):
        """Address the K operands in the shared K, V and RoPE rings."""
        if cutlass.const_expr(not self.kv_inplace):
            return super()._mma_qk_ptx(qk_params, tStS, kc_stage)
        u = cute.arch.make_warp_uniform
        kc_stage = u(kc_stage)
        latent = [
            (0, qs * 0x200 + kb * 2, 2, qs * (8 * self.half_tile) + kb * 2)
            for qs in range(self.iterations_qk_latent)
            for kb in range(4)
        ]
        rope = [(1, kb * 2, 3, kb * 2) for kb in range(self.rope_dim // 32)]
        d_tmem = u(tStS.iterator.toint())
        sVC_addr = u(qk_params.sVC_addr)
        k_lat = self._k_stage_latent(u(qk_params.sKC.iterator.toint()), sVC_addr, kc_stage)
        k_rope = self._k_stage_rope(
            u(qk_params.sKC_rope.iterator.toint()), sVC_addr, kc_stage, u(k_count)
        )
        addrs = [
            u(qk_params.sQ.iterator.toint()),
            u(qk_params.sQ_rope.iterator.toint()),
            u(k_lat),
            u(k_rope),
        ]
        with cute.arch.elect_one():
            umma_2cta_f8(
                d_tmem,
                addrs,
                [self.DESC_SW128_K, self.DESC_SW64_K, self.DESC_SW128_K, self.DESC_SW64_K],
                latent + rope,
                (1 << 4) | ((self.mma_qk_tiler[1] >> 3) << 17) | ((128 >> 4) << 24),
                0,
            )

    def _qk_release(self, common_params: SimpleNamespace, load_k_consumer_state):
        super()._qk_release(common_params, load_k_consumer_state)
        if cutlass.const_expr(self.kv_rope_ring):
            n = self.k_ring_stages
            count = load_k_consumer_state.count
            stage, turn = count % n, (count // n) % 2
            common_params.kv_rope_pipeline.consumer_release(
                pipeline.PipelineState(n, count, stage, turn)
            )

    def _mma_pv_ptx(
        self, pv_params: SimpleNamespace, acc_stage: int, p_stage, vc_stage, accumulate
    ):
        """Address the V operand in the K stage after the peer gather."""
        if cutlass.const_expr(not self.kv_inplace):
            return super()._mma_pv_ptx(pv_params, acc_stage, p_stage, vc_stage, accumulate)
        u = cute.arch.make_warp_uniform
        # Each P block has 64 heads and 64 keys. Each MMA consumes 32 keys.
        keys = self.half_tile
        mmas = [
            (0, ps * (4 * keys) + kb * 2, 1, acc_stage * (16 * keys) + ps * (8 * keys) + kb * 256)
            for ps in range(self.iterations_pv_k)
            for kb in range(keys // 32)
        ]
        d_tmem = u(pv_params.tOtO_staged[None, None, None, acc_stage].iterator.toint())
        k_lat = self._k_stage_latent(u(pv_params.sKC_addr), u(pv_params.sVC_addr), u(vc_stage))
        addrs = [
            u(pv_params.sP.iterator.toint()) + u(p_stage) * (self.iterations_pv_k * 64 * keys),
            u(k_lat),
        ]
        with cute.arch.elect_one():
            umma_2cta_f8(
                d_tmem,
                addrs,
                [self.DESC_SW64_K, self.DESC_SW128_MN],
                mmas,
                (1 << 4) | (1 << 16) | ((256 >> 3) << 17) | ((128 >> 4) << 24),
                accumulate,
            )

    @cute.jit
    def _load_k_tile(self, kv, state, rows) -> pipeline.PipelineState:
        """Load the 64 keys owned by this CTA, zero filling lanes past the row count."""
        load_k_pipeline = kv.load_k_pipeline
        load_k_pipeline.producer_acquire(state)
        sKC_addr = kv.sKC_addr
        sKR_addr = kv.sKR_addr
        stage = state.index
        if cutlass.const_expr(self.kv_inplace):
            count = state.count
            if cutlass.const_expr(self.kv_rope_ring):
                cluster_wait(
                    kv.rope_empty + count % self.k_ring_stages,
                    count // self.k_ring_stages % 2 ^ 1,
                )
            sKR_addr = self._k_stage_rope(sKR_addr, kv.sVC_addr, stage, count)
            sKC_addr = self._k_stage_latent(sKC_addr, kv.sVC_addr, stage)
            stage = 0
        for half in cutlass.range_constexpr(2):
            self.copy_k_rows(kv.kv_base, sKC_addr, sKR_addr, stage, rows[half], half)
        load_k_pipeline.producer_commit(state)
        state.advance()
        return state

    @cute.jit
    def _key_entries(
        self, kv: SimpleNamespace, row: Int32, k_index: Int32, total: Int32
    ) -> tuple[Int32, Int32, Int32, Int32]:
        """Read the first two tiles, keeping pair membership bits until the copy."""
        lane = cute.arch.lane_idx()
        list_addr = self._list_addr(kv.lists_base, row * self.attn_mult)
        p = k_index * self.mma_qk_tiler[1] + kv.cta * self.half_tile + lane
        r0 = self._list_entry_any(list_addr, p)
        r1 = self._list_entry_any(list_addr, p + 32)
        p = p + self.mma_qk_tiler[1]
        n0 = self._list_entry_any(list_addr, p)
        n1 = self._list_entry_any(list_addr, p + 32)
        r0 = self._mask_entry(r0, p - self.mma_qk_tiler[1], total)
        r1 = self._mask_entry(r1, p - self.mma_qk_tiler[1] + 32, total)
        n0 = self._mask_entry(n0, p, total)
        n1 = self._mask_entry(n1, p + 32, total)
        return r0, r1, n0, n1

    @cute.jit
    def _load_keys(
        self,
        kv: SimpleNamespace,
        row: Int32,
        k_index: Int32,
        k_tile_count: Int32,
        entries: tuple,
        state: pipeline.PipelineState,
        next_row: Int32,
    ) -> pipeline.PipelineState:
        """Pipeline KV pool index loads two iterations ahead of the copies."""
        total, r0, r1, n0, n1 = entries
        list_addr = self._list_addr(kv.lists_base, row * self.attn_mult)
        p = (k_index + 1) * self.mma_qk_tiler[1] + kv.cta * self.half_tile + cute.arch.lane_idx()
        initial_count = k_tile_count
        while k_tile_count > 0:
            p = p + self.mma_qk_tiler[1]
            m0, m1 = Int32(-1), Int32(-1)
            if k_tile_count > 2:
                m0 = self._list_entry(list_addr, p, total)
                m1 = self._list_entry(list_addr, p + 32, total)
            # Decoding the lookahead entries here would stall this copy on their global loads.
            state = self._load_k_tile(kv, state, (self._pool_row(r0), self._pool_row(r1)))
            if cutlass.const_expr(not self.split_combine):
                if k_tile_count == cutlass.min(initial_count, self.Q_PREFETCH_TILES):
                    self._prefetch_q(kv, next_row)
            k_tile_count -= 1
            r0, r1, n0, n1 = n0, n1, m0, m1
        return state

    @cute.jit
    def _list_bound(self, common_params, k_index: Int32, col: Int32) -> Int32:
        bound = common_params.total - k_index * self.mma_qk_tiler[1]
        if col >= self.half_tile:
            bound = bound - self.half_tile
        return bound

    @cute.jit
    def _pair_keep_words(self, common_params: SimpleNamespace, k_index: Int32):
        base = common_params.list_base + Int64(k_index * self.mma_qk_tiler[1]) * 4
        lane = cute.arch.lane_idx()
        return [ldg_cg(base + Int64(lane + 32 * q) * 4) for q in range(4)]

    @cute.jit
    def _pair_keep_ballot(self, entries: list):
        bit = PAIR_BIT_0 + cute.arch.block_idx_in_cluster() % 2
        return [Int32(cute.arch.vote_ballot_sync(((e >> bit) & Int32(1)) != 0)) for e in entries]

    @cute.jit
    def _list_first_masked_tile(self, common_params: SimpleNamespace) -> Int32:
        """Only the row's last tile can hold columns past its ``total`` keys."""
        return common_params.total // self.mma_qk_tiler[1]

    @cute.jit
    def _row_total(self, rows: SimpleNamespace, row: Int32) -> Int32:
        state = self._state_addr(rows.states_base, row * self.attn_mult)
        return cutlass.min(ldg_cg(state), Int32(self.list_cap))

    @cute.jit
    def _unit_total(self, rows: SimpleNamespace, row: Int32) -> Int32:
        if cutlass.const_expr(self.cache_counts):
            return cute.arch.shuffle_sync(rows.counts, row // self.max_active_clusters)
        if cutlass.const_expr(self.sc_helpers):
            return rows.total
        return self._row_total(rows, row)

    @cute.jit
    def _tile_range(self, rows, coord, sched, split_kv) -> tuple[Int32, Int32]:
        """Return the live tile range for this work unit."""
        if cutlass.const_expr(self.sc_helpers):
            return self._split_range(self._tile_count(rows.total), coord[3], split_kv)
        if cutlass.const_expr(self.cache_counts):
            return Int32(0), self._tile_count(self._unit_total(rows, coord[2]))
        if cutlass.const_expr(self.sk_kept):
            # The scheduler already partitioned the exact (padded) tile counts.
            return sched.off, sched.take()
        row = coord[2]
        n = Int32(0)
        if cute.arch.lane_idx() == 0:
            n = self._tile_count(self._row_total(rows, row))
        cute.arch.sync_warp()
        n = cute.arch.make_warp_uniform(cute.arch.shuffle_sync(n, 0))
        if cutlass.const_expr(self.stream_k):
            end = sched.off + sched.take()
            last = Int32(end == sched.p)
            end = cutlass.min(end, n) * (1 - last) + n * last
            return sched.off, cute.arch.make_warp_uniform(cutlass.max(end - sched.off, 0))
        return self._split_range(n, coord[3], split_kv)

    @cute.jit
    def _split_range(self, n: Int32, split: Int32, split_kv: Int32) -> tuple[Int32, Int32]:
        """Partition the live tiles across splits."""
        per = (n + split_kv - 1) // split_kv
        start = split * per
        return start, cutlass.max(cutlass.min(n, start + per) - start, 0)

    def _take_regs(self, n):
        """Pick the legal register instruction relative to the launch allocation."""
        if n >= self.launch_reg_num:
            cute.arch.setmaxregister_increase(n)
        else:
            cute.arch.setmaxregister_decrease(n)

    @cute.jit
    def _tile_count(self, total: Int32) -> Int32:
        """Every row consumes at least one tile, even when all its keys are masked."""
        tile = self.mma_qk_tiler[1]
        return cutlass.max((total + tile - 1) // tile, 1)

    @cute.jit
    def _plan_tiles(self, length: Int32) -> Int32:
        """Estimate work from the causal length and top-k, bounded by the list capacity."""
        kept = cutlass.min(length, Int32(self.topk * (3 if self.pair_rows else 2) // 2))
        return cutlass.min(self._tile_count(kept), Int32(self.list_cap // self.mma_qk_tiler[1]))

    @cute.jit
    def _row_at(self, mCtxLens: cute.Tensor, x: Int32):
        """Locate a planned tile by walking 32 rows at a time."""
        lane, batch = cute.arch.lane_idx(), mCtxLens.shape[0]
        row, start0, p0 = batch, Int32(0), Int32(1)
        carry = Int32(0)
        for base in cutlass.range(0, batch, 32, unroll=4):
            r = base + lane
            n = Int32(0)
            if r < batch:
                n = self._plan_tiles(mCtxLens[r])
            incl = n
            for d in cutlass.range_constexpr(5):
                up = cute.arch.shuffle_sync_up(incl, 1 << d)
                if lane >= 1 << d:
                    incl += up
            start = carry + incl - n
            hit = cute.arch.vote_ballot_sync(n > 0 and start <= x and (x < start + n))
            if hit != 0 and row == batch:
                first = Int32(cute.arch.popc((hit & -hit) - 1))
                row = base + first
                start0 = cute.arch.shuffle_sync(start, first)
                p0 = cute.arch.shuffle_sync(n, first)
            carry = carry + cute.arch.shuffle_sync(incl, 31)
        return (row, start0, p0)

    @staticmethod
    def sk_plan_max(topk: int, pair_rows: bool, list_tiles: int) -> int:
        """Plan up to 1.5 times top-k keys for a paired union."""
        plan_keys = topk * 3 // 2 if pair_rows else topk
        return min(max((plan_keys + 127) // 128, 1), list_tiles)

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def sk_max_units(rows: int, clusters: int, plan: int) -> int:
        """Bound the rows touched by one cluster after rounding share boundaries."""
        total = rows * plan
        sharing = min(clusters, max(total // plan, 1))
        snap = VarlenSparseMlaDecodeFP8.SK_SNAP

        def edge(x):
            start = x // plan * plan
            if x < total:
                if x - start < snap:
                    return start
                if start + plan - x < snap:
                    return start + plan
            return x

        most = 0
        for c in range(sharing):
            g0 = edge(min(c * total // sharing, total))
            g1 = edge(min((c + 1) * total // sharing, total))
            if g1 > g0:
                most = max(most, (g1 - 1) // plan - g0 // plan + 1)
        return most

    @cute.jit
    def _kept_tiles(self, mStates: cute.Tensor, row) -> Int32:
        state = self._state_addr(mStates.iterator.toint(), row * self.attn_mult)
        return self._tile_count(cutlass.min(ldg_cg(state), Int32(self.list_cap)))

    @cute.jit
    def _row_table(self, mCtxLens: cute.Tensor) -> SimpleNamespace:
        """Load all lengths before computing tile counts to hide global memory latency."""
        lane, batch = cute.arch.lane_idx(), mCtxLens.shape[0]
        r = self.table_rows
        lens = [mCtxLens[cutlass.min(r * lane + j, batch - 1)] for j in range(r)]
        return self._tile_table([self._plan_tiles(x) for x in lens], batch)

    @cute.jit
    def _kept_table(self, rows: SimpleNamespace) -> SimpleNamespace:
        """Count actual tiles and find the longest row to bound the size of each share."""
        lane = cute.arch.lane_idx()
        batch = rows.lens.shape[0]
        r = self.table_rows
        # Issue all reads before consuming them to overlap the L2 accesses.
        counts = [self._row_total(rows, cutlass.min(r * lane + j, batch - 1)) for j in range(r)]
        tiles = [self._tile_count(count) for count in counts]
        table = self._tile_table(tiles, batch)
        most = Int32(1)
        for j in cutlass.range_constexpr(r):
            most = cutlass.max(most, table.ns[j])
        for d in cutlass.range_constexpr(5):
            most = cutlass.max(most, cute.arch.shuffle_sync_bfly(most, offset=1 << d))
        table.most = most
        return table

    @cute.jit
    def _tile_table(self, tiles, batch) -> SimpleNamespace:
        """Prefix-sum the tile counts across lanes, with a contiguous run of rows per lane."""
        lane = cute.arch.lane_idx()
        r = self.table_rows
        ns = [tiles[j] * Int32(r * lane + j < batch) for j in range(r)]
        own = Int32(0)
        for j in cutlass.range_constexpr(r):
            own = own + ns[j]
        incl = own
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= 1 << d:
                incl += up
        base = incl - own
        starts = []
        acc = base
        for j in cutlass.range_constexpr(r):
            starts.append(acc)
            acc = acc + ns[j]
        return SimpleNamespace(
            ns=ns, starts=starts, base=base, sum=own, total=cute.arch.shuffle_sync(incl, 31)
        )

    @cute.jit
    def _row_find(self, mCtxLens: cute.Tensor, x: Int32, table=None):
        """Return the row, its starting tile and size, using the register table if available."""
        row = Int32(mCtxLens.shape[0])
        start0 = Int32(0)
        p0 = Int32(1)
        if cutlass.const_expr(table is None):
            (row, start0, p0) = self._row_at(mCtxLens, x)
        else:
            lane = cute.arch.lane_idx()
            r = self.table_rows
            hit = cute.arch.vote_ballot_sync(
                table.sum > 0 and table.base <= x and (x < table.base + table.sum)
            )
            mine_row = Int32(0)
            mine_start = Int32(0)
            mine_p = Int32(1)
            for j in cutlass.range_constexpr(r):
                n = table.ns[j]
                start = table.starts[j]
                if n > 0 and start <= x and (x < start + n):
                    mine_row = r * lane + j
                    mine_start = start
                    mine_p = n
            if hit != 0:
                first = Int32(cute.arch.popc((hit & -hit) - 1))
                row = cute.arch.shuffle_sync(mine_row, first)
                start0 = cute.arch.shuffle_sync(mine_start, first)
                p0 = cute.arch.shuffle_sync(mine_p, first)
        return (row, start0, p0)

    @cute.jit
    def _snap(self, mCtxLens: cute.Tensor, x: Int32, table=None) -> Int32:
        """Move a boundary to a nearby row edge to avoid very small pieces."""
        (row, start, p) = self._row_find(mCtxLens, x, table)
        y = x
        if row < mCtxLens.shape[0]:
            if x - start < self.SK_SNAP:
                y = start
            elif start + p - x < self.SK_SNAP:
                y = start + p
        return y

    @cute.jit
    def _attn_range(self, mCtxLens: cute.Tensor, cluster, clusters, table=None):
        """Divide the planned tiles among clusters, snapping both ends to nearby row edges.

        The minimum share ensures at most two clusters touch any row."""
        lane, batch = cute.arch.lane_idx(), mCtxLens.shape[0]
        total = Int32(0)
        if cutlass.const_expr(table is not None):
            total = table.total
        else:
            for r in cutlass.range(lane, batch, 32, unroll=4):
                total = total + self._plan_tiles(mCtxLens[r])
            for s in cutlass.range_constexpr(5):
                total = total + cute.arch.shuffle_sync_bfly(total, offset=1 << s)
        mins = Int32(self.sk_min_share)
        if cutlass.const_expr(self.sk_kept and table is not None):
            mins = table.most
        sharing = cutlass.min(clusters, cutlass.max(total // mins, 1))
        g0 = self._snap(mCtxLens, cutlass.min(cluster * total // sharing, total), table)
        g1 = self._snap(mCtxLens, cutlass.min((cluster + 1) * total // sharing, total), table)
        (row0, start0, p0) = self._row_find(mCtxLens, g0, table)
        u = cute.arch.make_warp_uniform
        return (u(row0), u(g0 - start0), u(p0), u(g0), u(g1))

    @cute.jit
    def _attn_scheduler(self, tile_sched_params, rows: SimpleNamespace):
        """Read the share published by the K loader, or use the persistent static scheduler."""
        if cutlass.const_expr(self.stream_k):
            u = cute.arch.make_warp_uniform
            row0, off0, p0, g0, g1 = [u(rows.sk_pre[8 + i]) for i in range(5)]
            states = rows.states if cutlass.const_expr(self.sk_kept) else None
            return StreamKScheduler(self, rows.lens, row0, off0, p0, g1 - g0, states=states)
        return create_mla_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )

    @cute.jit
    def _sk_arrive(self, states_base: Int64, tile_sched, share, tidx: Int32):
        """Record arrival order for a cut row before the first tile hides the atomic latency."""
        cut = (tile_sched.off != 0) | (tile_sched.rem < tile_sched.p)
        if cut & (tidx % (self.group_threads) == 0):
            row = tile_sched.row * self.attn_mult
            cta = cute.arch.block_idx()[0] % 2
            share[4] = _increment(self._state_addr(states_base, row) + (7 + cta) * 4, "relaxed")

    def _split_combine_ring_bytes(self) -> int:
        """Reserve one 32-byte chunk per thread per staged piece."""
        nthr = self.group_threads
        chunks = self.iterations_pv_n * (self.thread_cols // 16)
        most = max((n * ((chunks + n - 1) // n) for n in range(1, self.SC_MAX_SPLITS + 1)))
        return most * nthr * 32

    @cute.jit
    def epilogue(self, common_params, epilogue_params, mma_o_consumer_state, row_sum, row_max):
        """Dispatch to the whole-row, stream-K, split-KV or standalone reduction path."""
        p, epi, state = common_params, epilogue_params, mma_o_consumer_state
        if cutlass.const_expr(self.split_combine):
            return self._split_combine_epilogue(p, epi, state, row_sum, row_max)
        if cutlass.const_expr(not self.stream_k and p.mAccO is not None):
            return self._epilogue_store(p, epi, state, row_sum, row_max)
        row_sum = self._sum_halves(p, row_sum)
        if cutlass.const_expr(self.stream_k):
            if p.sched.off == 0 and p.sched.rem >= p.sched.p:
                whole = SimpleNamespace(**{**vars(p), "mAccO": None})
                state = self._whole_epilogue(whole, epi, state, row_sum)
            else:
                state = self._sk_cut_epilogue(p, epi, state, row_sum, row_max)
            return state
        return self._whole_epilogue(p, epi, state, row_sum)

    @cute.jit
    def _sum_halves(self, p: SimpleNamespace, row_sum: Float32) -> Float32:
        # Each half of the correction group owns half the columns for the same heads.
        tidx = p.tidx % self.group_threads
        p.smem_exchange[tidx] = row_sum
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        peer = p.smem_exchange[(tidx + self.group_threads // 2) % self.group_threads]
        if cutlass.const_expr(not self.split_combine):
            # Persistent work can reuse this slot as soon as a warp advances.
            self.epilogue_exchange_sync_bar.arrive_and_wait()
        return row_sum + peer

    @cute.jit
    def _whole_epilogue(self, p, epi, state, row_sum) -> pipeline.PipelineState:
        scale = epi.output_scale * cute.arch.rcp_approx(cute.arch.fmax(row_sum, Float32(1e-30)))
        for i in cutlass.range(self.iterations_pv_n, unroll=1):
            self._whole_store_d_tile(p, state, i, scale)
            state.advance()
        return state

    @cute.jit
    def _whole_store_d_tile(self, p, o_state, iter_n: Int32, scale: Float32) -> None:
        """Release the output stage as soon as the tile is in registers."""
        p.mma_o_pipeline.consumer_wait(o_state)
        copy, _, src, dst, coords, frag_o = self._tmem_load_partition(p, p.tiled_mma_pv, iter_n)
        cute.copy(copy, src, frag_o)
        cute.arch.fence_view_async_tmem_load()
        p.mma_o_pipeline.consumer_release(o_state)
        for i in cutlass.range(cute.size(frag_o), vectorize=True, unroll_full=True):
            frag_o[i] = frag_o[i] * scale
        result = cute.make_fragment_like(dst, self.o_dtype)
        result.store(frag_o.load().to(self.o_dtype))
        if cute.elem_less(coords[0][0], p.H):
            self._store_row_segment(result, dst)

    @cute.jit
    def _sk_cut_epilogue(self, p, epi, state, row_sum, row_max) -> pipeline.PipelineState:
        """The last piece to start combines the other piece with its own TMEM output."""
        # Cluster c owns its first row's tail in slot 2c and its last row's head in 2c+1.
        cluster = cute.arch.block_idx()[0] // 2
        tail = Int32(p.sched.off > 0)
        sk = SimpleNamespace(
            row=p.sched.row,
            cta=cute.arch.block_idx()[0] % 2,
            slot=2 * cluster + 1 - tail,
            other_slot=2 * cluster + 2 - 3 * tail,
            states_base=p.states_base,
            ws_o=p.mAccO.iterator.toint(),
            ws_stats=epi.mStats.iterator.toint(),
            out=p.mO.iterator.toint(),
        )
        piece = SimpleNamespace(**{**vars(p), "mAccO": None}, sk=sk)
        # The row-sum barrier orders thread zero's arrival before these reads.
        arrived = cute.arch.make_warp_uniform(p.sk_share[4])
        live = Int32(2)
        if tail == 0 and p.sched.off + p.sched.take() >= p.K // self.mma_qk_tiler[1]:
            live = Int32(1)
        if arrived == live - 1:
            if live == 1:
                state = self._sk_combine(piece, epi, state, row_sum, row_max, 1)
            else:
                state = self._sk_combine(piece, epi, state, row_sum, row_max, 2)
        else:
            tidx = p.tidx % self.group_threads
            if tidx < self.cta_heads:
                addr = sk.ws_stats + Int64(sk.slot * 128 + sk.cta * self.cta_heads + tidx) * 8
                st_global_f32(addr, row_max)
                st_global_f32(addr + 4, row_sum)
            scale = epi.output_scale * cute.arch.rcp_approx(cute.arch.fmax(row_sum, Float32(1e-30)))
            for i in cutlass.range_constexpr(self.iterations_pv_n):
                self._write_partial(piece, state, i, sk.ws_o, sk.slot, scale, True)
                state.advance()
            written = self._state_addr(sk.states_base, sk.row * self.attn_mult) + (5 + sk.cta) * 4
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            if tidx == 0:
                red_add_release_global(written, Int32(1))
        return state

    def _sk_part(self, ws_o, slot, cta, tidx, iter_n: int, c):
        """Interleave 16 BF16 values per thread so each warp accesses a contiguous KiB."""
        nthr, cols = self.group_threads, self.thread_cols
        chunks = self.cta_heads * self.latent_dim // 16
        k = iter_n * (cols // 16) + c
        return ws_o + ((Int64(slot) * 2 + cta) * chunks + k * nthr + tidx) * 32

    @cute.jit
    def _piece_weights(
        self, maximum: Float32, mass: Float32, peer: Int64, scale: Float32, log2_scale: Float32
    ) -> tuple[Float32, Float32]:
        other = ldg_cg_f32(peer)
        other_mass = ldg_cg_f32(peer + 4)
        peak = cute.arch.fmax(maximum, other)
        a = mass * cute.math.exp2((maximum - peak) * log2_scale, fastmath=True)
        b = other_mass * cute.math.exp2((other - peak) * log2_scale, fastmath=True)
        inv = cute.arch.rcp_approx(cute.arch.fmax(a + b, Float32(1e-30)))
        return scale * (a * inv), b * inv

    @cute.jit
    def _sk_combine(
        self, p, epi, o_state, row_sum, row_max, n: cutlass.Constexpr
    ) -> pipeline.PipelineState:
        """Prefetch the neighboring piece in chunks while reading TMEM."""
        sk = p.sk
        nthr = self.group_threads
        tidx = p.tidx % nthr
        half_heads = self.cta_heads
        state = self._state_addr(sk.states_base, sk.row * self.attn_mult)
        if cutlass.const_expr(n > 1):
            if tidx == 0:
                while ld_acquire_gpu(state + (5 + sk.cta) * 4) < n - 1:
                    nanosleep(Int32(100))
        if tidx == 0:
            st_relaxed_gpu(state + (5 + sk.cta) * 4, Int32(0))
            st_relaxed_gpu(state + (7 + sk.cta) * 4, Int32(0))
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        head = sk.cta * half_heads + tidx % half_heads
        w_own = epi.output_scale * cute.arch.rcp_approx(cute.arch.fmax(row_sum, Float32(1e-30)))
        w_other = Float32(0.0)
        slot = Int32(0)
        cols = self.thread_cols
        reps = cols // 32
        order = [(i, j) for i in range(self.iterations_pv_n) for j in range(reps)]
        # Stagger the next load ahead of the TMEM read to keep the unpaired
        # Stream-K scheduler's row pointer in registers.
        depth = 2

        def chunk(k):
            i, j = order[k]
            return [
                w
                for c in range(2)
                for w in ldg_v8_no_alloc(self._sk_part(sk.ws_o, slot, sk.cta, tidx, i, 2 * j + c))
            ]

        pend = []
        if cutlass.const_expr(n > 1):
            slot = sk.other_slot
            pend = [chunk(k) for k in range(depth)]
            peer = sk.ws_stats + Int64(slot * 128 + head) * 8
            w_own, w_other = self._piece_weights(
                row_max, row_sum, peer, w_own, epi.softmax_scale_log2
            )
        out = sk.out + (Int64(sk.row) * self.num_heads + head) * self.latent_dim * 2
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            p.mma_o_pipeline.consumer_wait(o_state)
            copy, _, src, _, _, frag_o = self._tmem_load_partition(p, p.tiled_mma_pv, iter_n)
            assert cute.size(frag_o, mode=[2]) == reps
            frag = cute.make_fragment_like(frag_o[None, None, 0])
            vals = cute.size(frag)
            d0 = iter_n * self.mma_pv_tiler[1] + (tidx // half_heads) * cols
            for j in cutlass.range_constexpr(reps):
                k = iter_n * reps + j
                cur = []
                if cutlass.const_expr(n > 1):
                    cur = pend[0]
                    pend = pend[1:]
                    if cutlass.const_expr(k + depth < len(order)):
                        pend = pend + [chunk(k + depth)]
                cute.copy(copy, src[None, None, j], frag)
                cute.arch.fence_view_async_tmem_load()
                for q in cutlass.range_constexpr(vals // 16):
                    o = [w_own * frag[16 * q + e] for e in range(16)]
                    if cutlass.const_expr(n > 1):
                        for e in cutlass.range_constexpr(8):
                            o[2 * e] = o[2 * e] + w_other * bf16_lo(cur[8 * q + e])
                            o[2 * e + 1] = o[2 * e + 1] + w_other * bf16_hi(cur[8 * q + e])
                    if head < self.num_heads:
                        st_global_v8_b32(
                            out + (d0 + vals * j + 16 * q) * 2,
                            [self._pack_out2(o[2 * e], o[2 * e + 1]) for e in range(8)],
                        )
            cute.arch.fence_view_async_tmem_load()
            p.mma_o_pipeline.consumer_release(o_state)
            o_state.advance()
        return o_state

    @cute.jit
    def _sc_arrive_wait(self, arrived_addr, gen_addr, gen0, live):
        """The last split resets the arrival count and advances the generation."""
        prior = _increment(arrived_addr, "acq_rel")
        if prior == live - 1:
            st_relaxed_gpu(arrived_addr, Int32(0))
            red_add_release_global(gen_addr, Int32(1))
        else:
            # Either the full count or the new generation ends the wait.
            # The fence gives the preceding relaxed polls acquire semantics.
            done = Int32(0)
            while done == 0:
                n_arrived = ld_relaxed_gpu(arrived_addr)
                gen = ld_relaxed_gpu(gen_addr)
                if n_arrived == live or gen != gen0:
                    done = Int32(1)
                else:
                    nanosleep(Int32(32))
            fence_gpu()

    @cute.jit
    def _combine_two(
        self,
        p,
        o_state,
        ws_o,
        ws_stats,
        slot0,
        head,
        scale,
        row_max,
        row_sum,
        log2_scale,
        arrived_addr,
        gen_addr,
        gen0,
    ):
        """Split s keeps D tile s in TMEM and sends tile 1-s to its peer via the workspace."""
        nthr, half_heads, cols = self.group_threads, self.cta_heads, self.thread_cols
        cpd = cols // 16
        tidx = p.tidx % nthr
        cta = cute.arch.block_idx()[0] % 2
        row, split = p.blk_coord[2:4]
        other = 1 - split
        st = [o_state.clone(), o_state.clone()]
        st[1].advance()
        o_state.advance()
        o_state.advance()
        for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
            p.mma_o_pipeline.consumer_wait(st[iter_n])
        whole = SimpleNamespace(**{**vars(p), "mAccO": None})
        piece = SimpleNamespace(**vars(p))
        ring = p.ring
        out = p.mO.iterator.toint()
        # This thread's lane (its warp's quarter) and D tile 0's first column.
        taddr = Int32(p.tmem_ptr.toint()) + ((tidx // 32 * 32) << 16) + self.tmem_o_offset
        if p.K <= self.mma_qk_tiler[1]:
            self._whole_store_d_tile(whole, st[0], 0, scale)
            self._whole_store_d_tile(whole, st[1], 1, scale)
        else:
            for v in cutlass.range(cpd, unroll=1):
                x = tmem_ld_x16(taddr + other * cols + v * 16)
                tmem_wait_ld()
                st_global_v8_b32(
                    self._sk_part(ws_o, slot0 + split, cta, tidx, other, v),
                    [pack_bf16x2(x[2 * i] * scale, x[2 * i + 1] * scale) for i in range(8)],
                )
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            if tidx == 0:
                self._sc_arrive_wait(arrived_addr, gen_addr, gen0, Int32(2))
            self.epilogue_exchange_sync_bar.arrive_and_wait()
            for v in cutlass.range_constexpr(cpd):
                src = self._sk_part(ws_o, slot0 + other, cta, tidx, 0, split * cpd + v)
                cp_async_16_zfill(ring + (v * nthr + tidx) * 32, src, 16)
                cp_async_16_zfill(ring + (v * nthr + tidx) * 32 + 16, src + 16, 16)
            cute.arch.cp_async_commit_group()
            peer = ws_stats + Int64((slot0 + other) * 128 + head) * 8
            w_own, w_other = self._piece_weights(row_max, row_sum, peer, scale, log2_scale)
            cute.arch.cp_async_wait_group(0)
            d0 = split * self.mma_pv_tiler[1] + (tidx // half_heads) * cols
            base = out + ((Int64(row) * self.num_heads + head) * self.latent_dim + d0) * 2
            for v in cutlass.range(cpd, unroll=1):
                x = tmem_ld_x16(taddr + split * cols + v * 16)
                a8 = ring + (v * nthr + tidx) * 32
                w8 = ld_shared_v4(a8) + ld_shared_v4(a8 + 16)
                tmem_wait_ld()
                if head < self.num_heads:
                    self._store_weighted(base + 32 * v, x, w8, w_own, w_other)
            self._release_pair(piece, st[0], st[1])
        return o_state

    @cute.jit
    def _release_pair(self, p, first, second) -> None:
        cute.arch.fence_view_async_tmem_load()
        p.mma_o_pipeline.consumer_release(first)
        p.mma_o_pipeline.consumer_release(second)

    @cute.jit
    def _write_partial(self, p, state, i, ws, slot, scale, active) -> None:
        """Release each PV stage once its normalized partial can be stored from registers."""
        if cutlass.const_expr(not self.split_combine_tmem):
            p.mma_o_pipeline.consumer_wait(state)
        copy, _, src, _, _, frag = self._tmem_load_partition(p, p.tiled_mma_pv, i)
        cute.copy(copy, src, frag)
        cute.arch.fence_view_async_tmem_load()
        p.mma_o_pipeline.consumer_release(state)
        if active:
            self._sc_store_partial(
                frag, ws, slot, cute.arch.block_idx()[0] % 2, p.tidx % self.group_threads, i, scale
            )

    @cute.jit
    def _sc_store_partial(self, frag: cute.Tensor, ws_o, slot, cta, tidx, iter_n, scale):
        """Store BF16 partials in the split-combine layout."""
        for i in cutlass.range(cute.size(frag), vectorize=True, unroll_full=True):
            frag[i] = frag[i] * scale
        for v in cutlass.range_constexpr(cute.size(frag) // 16):
            addr = self._sk_part(ws_o, slot, cta, tidx, iter_n, v)
            words = [pack_bf16x2(frag[16 * v + 2 * i], frag[16 * v + 2 * i + 1]) for i in range(8)]
            st_global_v8_b32(addr, words)

    @cute.jit
    def _store_weighted(self, dst, x, words, a, b) -> None:
        pairs = [
            self._pack_out2(
                a * x[2 * i] + b * bf16_lo(words[i]), a * x[2 * i + 1] + b * bf16_hi(words[i])
            )
            for i in range(8)
        ]
        st_global_v8_b32(dst, pairs)

    @cute.jit
    def _split_combine_epilogue(self, p, epi, o_state, row_sum, row_max) -> pipeline.PipelineState:
        """Store each split and combine only the live splits of a row.

        The cooperative grid keeps all splits resident. The helpers round normalized
        partials to BF16 and accumulate them in FP32 with maximum-shifted weights.
        Cancellation can amplify the relative error of the BF16 rounding.
        """
        nthr, half_heads, cols = self.group_threads, self.cta_heads, self.thread_cols
        tidx = p.tidx % nthr
        cpd = cols // 16
        chunks = self.iterations_pv_n * cpd
        cta = cute.arch.block_idx()[0] % 2
        row, split = p.blk_coord[2:4]
        n_split = p.split_kv
        state = self._state_addr(p.states_base, row * self.attn_mult)
        arrived_addr = state + (self.SC_ARRIVED_WORD + cta) * 4
        gen_addr = state + (self.SC_GEN_WORD + cta) * 4
        gen0 = Int32(0)
        if cutlass.const_expr(not self.sc_helpers):
            if tidx == 0:
                gen0 = ld_relaxed_gpu(gen_addr)
        row_sum = self._sum_halves(p, row_sum)
        ws_o = p.mAccO.iterator.toint()
        ws_stats = epi.mStats.iterator.toint()
        slot0 = row * n_split
        head = cta * half_heads + tidx % half_heads
        # A CTA whose heads are all padding (64 heads, odd CTAs) only drains its pipeline.
        active = cta * half_heads < self.num_heads
        slot = slot0 + split
        log2_scale = epi.softmax_scale_log2
        if tidx < half_heads and (active or self.split_combine_tmem):
            addr = ws_stats + Int64(slot * 128 + head) * 8
            st_global_f32(addr, row_max)
            st_global_f32(addr + 4, row_sum)
        scale = epi.output_scale * cute.arch.rcp_approx(cute.arch.fmax(row_sum, Float32(1e-30)))
        if cutlass.const_expr(self.split_combine_tmem):
            return self._combine_two(
                p,
                o_state,
                ws_o,
                ws_stats,
                slot0,
                head,
                scale,
                row_max,
                row_sum,
                log2_scale,
                arrived_addr,
                gen_addr,
                gen0,
            )
        if cutlass.const_expr(not self.sc_helpers):
            for iter_n in cutlass.range(self.iterations_pv_n, unroll=1):
                self._write_partial(p, o_state, iter_n, ws_o, slot, scale, active)
                o_state.advance()
        else:
            for iter_n in cutlass.range_constexpr(self.iterations_pv_n):
                self._write_partial(p, o_state, iter_n, ws_o, slot, scale, active)
                o_state.advance()
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        n_tiles = p.K // self.mma_qk_tiler[1]
        per = (n_tiles + n_split - 1) // n_split
        live = (n_tiles + per - 1) // per
        if cutlass.const_expr(self.sc_helpers):
            if tidx == 0 and active:
                red_add_release_global(state + (p.sc_word + cta) * 4, Int32(1) + (live << 16))
            return o_state
        if tidx == 0 and active:
            self._sc_arrive_wait(arrived_addr, gen_addr, gen0, live)
        self.epilogue_exchange_sync_bar.arrive_and_wait()
        ring = p.ring
        # The splits' weights in the (now free) V ring, read back per split.
        sW = cute.make_tensor(
            cute.recast_ptr(p.vring, dtype=Float32),
            cute.make_layout(self.SC_MAX_SPLITS * nthr),
        )
        out = p.mO.iterator.toint()
        if active:
            c0 = split * chunks // live
            nc = (split + 1) * chunks // live - c0
            # Interleave each chunk across all live splits in the freed K ring.
            for j in cutlass.range(nc, unroll=1):
                for q in cutlass.range(live, unroll=1):
                    src = self._sk_part(ws_o, slot0 + q, cta, tidx, 0, c0 + j)
                    dst = ring + ((j * live + q) * nthr + tidx) * 32
                    cp_async_16_zfill(dst, src, 16)
                    cp_async_16_zfill(dst + 16, src + 16, 16)
            cute.arch.cp_async_commit_group()
            maxima = []
            masses = []
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                v = Float32(-self.acc_dtype.inf)
                addr = ws_stats + Int64((slot0 + q) * 128 + head) * 8
                if q < live:
                    v = ldg_cg_f32(addr)
                maxima.append(v)
                masses.append(ldg_cg_f32_if(addr + 4, Int32(q < live)))
            lmax = Float32(-self.acc_dtype.inf)
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                lmax = cute.arch.fmax(lmax, maxima[q])
            if lmax == -self.acc_dtype.inf:
                lmax = Float32(0.0)
            wts = [
                masses[q] * cute.math.exp2((maxima[q] - lmax) * log2_scale, fastmath=True)
                for q in range(self.SC_MAX_SPLITS)
            ]
            total = Float32(0.0)
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                total = total + wts[q]
            inv = Float32(0.0)
            if total > 0.0:
                inv = cute.arch.rcp_approx(total)
            for q in cutlass.range_constexpr(self.SC_MAX_SPLITS):
                sW[q * nthr + tidx] = wts[q] * inv
            cute.arch.cp_async_wait_group(0)
            acc = cute.make_rmem_tensor(cute.make_layout(16), Float32)
            for j in cutlass.range(nc, unroll=1):
                acc.fill(0.0)
                for q in cutlass.range(live, unroll=1):
                    a = ring + ((j * live + q) * nthr + tidx) * 32
                    w8 = ld_shared_v4(a) + ld_shared_v4(a + 16)
                    w = sW[q * nthr + tidx]
                    for e in cutlass.range_constexpr(8):
                        acc[2 * e] = acc[2 * e] + w * bf16_lo(w8[e])
                        acc[2 * e + 1] = acc[2 * e + 1] + w * bf16_hi(w8[e])
                o = [acc[e] for e in range(16)]
                k = c0 + j
                d = (k // cpd) * self.mma_pv_tiler[1] + (tidx // half_heads) * cols + (k % cpd) * 16
                if head < self.num_heads:
                    o_addr = out + ((Int64(row) * self.num_heads + head) * self.latent_dim + d) * 2
                    o_words = [self._pack_out2(o[2 * e], o[2 * e + 1]) for e in range(8)]
                    st_global_v8_b32(o_addr, o_words)
        return o_state

    @cute.jit
    def _sc_helpers_role(self, tile_sched_params, rows, mAccO, mStats, mO, split_kv, local_warp):
        """Distribute merge tasks among the compute and correction warps of idle CTAs."""
        per_cta = self.num_total_compute_warps + len(self.correction_warp_ids)
        batch = tile_sched_params.problem_shape_b * tile_sched_params.problem_shape_s
        first_idle = 2 * batch * split_kv
        idle = cute.arch.grid_dim()[0] - first_idle
        bidx = cute.arch.block_idx()[0]
        if bidx >= first_idle:
            warp = local_warp * idle + bidx - first_idle
            self._sc_helper_combine(batch, rows, mAccO, mStats, mO, split_kv, warp, idle * per_cta)

    @cute.jit
    def _sc_helper_combine(self, batch, rows, mAccO, mStats, mO, split_kv, warp, n_warps):
        """Merge a 16-column chunk for 16 or 32 heads per warp.

        Adjacent lanes can share a head, reading consecutive 16-byte halves
        of its 32-byte partial and accumulating independent FP32 pairs.

        Each arriving split adds one to the low half of its counter and the live
        split count to the high half. The high half equals the square of the low
        half when all splits have arrived.
        """
        ws_o, ws_stats, out = mAccO.iterator.toint(), mStats.iterator.toint(), mO.iterator.toint()
        half_heads, cols = self.cta_heads, self.thread_cols
        chunks = half_heads * self.latent_dim // 16
        nthr = self.group_threads
        parities = 2 if self.num_heads > half_heads else 1
        lanes_per_head = 2 if self.sc_pair else 1
        heads_per_warp = 32 // lanes_per_head
        values = 16 // lanes_per_head
        groups = half_heads // heads_per_warp
        dchunks = self.latent_dim // 16
        per_row = parities * dchunks * groups
        lane = cute.arch.lane_idx()

        for t in cutlass.range(warp, batch * per_row, n_warps, unroll=1):
            row = t // per_row
            cta = t // (dchunks * groups) % parities
            kd = t // groups % dchunks
            head = t % groups * heads_per_warp + lane // lanes_per_head
            offset = lane % lanes_per_head * values
            d = kd * 16
            col = d % self.mma_pv_tiler[1]
            k = d // self.mma_pv_tiler[1] * (cols // 16) + col % cols // 16
            tid = col // cols * half_heads + head
            state = self._state_addr(rows.states_base, row * self.attn_mult)
            count_addr = state + (rows.sc_word + cta) * 4
            live = Int32(0)
            done = Int32(0)
            while done == 0:
                v = ld_acquire_gpu(count_addr)
                n = v & Int32(65535)
                if n != 0 and v >> 16 == n * n:
                    done = Int32(1)
                    live = n
                else:
                    nanosleep(Int32(32))
            slot0 = row * split_kv
            stats_base = ws_stats + Int64(slot0 * 128 + cta * half_heads + head) * 8
            o_base = ws_o + ((Int64(slot0) * 2 + cta) * chunks + k * nthr + tid) * 32
            o_base = o_base + offset * 2
            stats_step = 128 * 8
            o_step = 2 * chunks * 32
            group = self.sc_helper_group
            neg_inf = Float32(-self.acc_dtype.inf)
            acc = cute.make_rmem_tensor(cute.make_layout(values), Float32)
            acc.fill(0.0)
            lmax = neg_inf
            total = Float32(0.0)
            # The acquire guarantees 0 < live <= split_kv. A group covering
            # split_kv has exactly one iteration and no previous sum to rescale.
            stop = 1 if cutlass.const_expr(self.sc_single) else live
            for g in cutlass.range(0, stop, group, unroll=1):
                gl = stats_base + Int64(g) * stats_step
                go = o_base + Int64(g) * o_step
                maxima = []
                masses = []
                pieces = []
                for q in cutlass.range_constexpr(group):
                    ok = Int32(g + q < live)
                    maximum = ldg_cg_f32_if(gl + q * stats_step, ok)
                    if g + q >= live:
                        maximum = neg_inf
                    maxima.append(maximum)
                    masses.append(ldg_cg_f32_if(gl + q * stats_step + 4, ok))
                    pieces.append(ldg_partial_if(go + q * o_step, ok, self.sc_vec, values // 2))
                gmax = lmax
                for q in cutlass.range_constexpr(group):
                    gmax = cute.arch.fmax(gmax, maxima[q])
                ref = gmax
                if ref == neg_inf:
                    ref = Float32(0.0)
                if cutlass.const_expr(not self.sc_single):
                    alpha = cute.math.exp2((lmax - ref) * rows.log2_scale, fastmath=True)
                    total = total * alpha
                    for e in cutlass.range_constexpr(values):
                        acc[e] = acc[e] * alpha
                for q in cutlass.range_constexpr(group):
                    w = masses[q] * cute.math.exp2(
                        (maxima[q] - ref) * rows.log2_scale, fastmath=True
                    )
                    total = total + w
                    for e in cutlass.range_constexpr(values // 2):
                        if cutlass.const_expr(self.sc_pair):
                            pair = (bf16_lo(pieces[q][e]), bf16_hi(pieces[q][e]))
                            acc[2 * e], acc[2 * e + 1] = cute.arch.fma_packed_f32x2(
                                pair, (w, w), (acc[2 * e], acc[2 * e + 1]), rnd="rn"
                            )
                        else:
                            acc[2 * e] = acc[2 * e] + w * bf16_lo(pieces[q][e])
                            acc[2 * e + 1] = acc[2 * e + 1] + w * bf16_hi(pieces[q][e])
                lmax = gmax
            inv = Float32(0.0)
            if total > 0.0:
                inv = cute.arch.rcp_approx(total)
            o = [acc[e] * inv for e in range(values)]

            logical_head = cta * half_heads + head
            index = (Int64(row) * self.num_heads + logical_head) * self.latent_dim + d
            words = [self._pack_out2(o[2 * e], o[2 * e + 1]) for e in range(values // 2)]
            st_global_output_if(
                out + (index + offset) * 2, words, Int32(logical_head < self.num_heads)
            )

    @cute.jit
    def _pack_out2(self, lo: Float32, hi: Float32) -> Int32:
        """Two output values packed in the output dtype (bf16 or fp16, ``lo`` in the low half)."""
        if cutlass.const_expr(self.o_dtype == cutlass.Float16):
            return pack_f16x2_rn(lo, hi)
        return pack_bf16x2(lo, hi)

    @cute.jit
    def __call__(
        self, q_latent: cute.Tensor, q_rope: cute.Tensor, kv_pool: cute.Tensor,
        o: cute.Tensor, workspace: Optional[cute.Tensor],
        split_kv: Int32, attn_lens: cute.Tensor,
        lists: cute.Tensor, states: cute.Tensor, softmax_scale: Float32, output_scale: Float32,
        helper_word: Int32, stream: cuda.CUstream,
    ) -> None:  # fmt: skip
        """Prepare the two-CTA MMA layouts and launch attention and any final reduction."""
        self.q_dtype = q_latent.element_type
        self.k_dtype = self.v_dtype = kv_pool.element_type
        self.o_dtype = o.element_type
        if cutlass.const_expr(self.umma_ptx):
            self._check_umma_ptx()
        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Q and KV types differ ({self.q_dtype}, {self.k_dtype})")
        if cutlass.const_expr(q_latent.stride[1] != 1 or q_rope.stride[1] != 1):
            raise ValueError("q_latent and q_rope must have leading dimension 1")
        if cutlass.const_expr(kv_pool.stride[1] != 1 or o.stride[1] != 1):
            raise ValueError("Expected contiguous KV and O columns")

        def flatten_q(t):
            shape = (self.total_q_rows, t.shape[1], t.shape[3])
            stride = (t.stride[0], t.stride[1], t.stride[3])
            return cute.make_tensor(t.iterator, cute.make_layout(shape, stride=stride))

        q_latent, q_rope = flatten_q(q_latent), flatten_q(q_rope)
        o_unpacked = o
        m, batch = self.mma_qk_tiler[0], o.shape[3]
        q_tiles = cute.ceil_div(o.shape[0] * o.shape[2], m)
        o_stride = (o.stride[0], o.stride[1], o.stride[0] * m, o.stride[3])
        o = cute.make_tensor(
            o.iterator, cute.make_layout((m, o.shape[1], q_tiles, batch), stride=o_stride)
        )
        slots = 2 * self.max_active_clusters if self.stream_k else batch
        acc_o, acc_stats = self.initialize_workspace(
            m, o.shape[1], q_tiles, slots, split_kv, Float32, workspace
        )
        self._setup_attributes()
        cta_group = tcgen05.CtaGroup.TWO
        dtype = self.q_dtype
        k_major, mn_major = OperandMajorMode.K, OperandMajorMode.MN
        tiled_mma_qk = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, k_major, k_major, Float32, cta_group, self.mma_qk_tiler[:2]
        )
        tiled_mma_pv = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, k_major, mn_major, Float32, cta_group, self.mma_pv_tiler[:2]
        )
        cta_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (tiled_mma_qk.thr_id.shape,)
        )

        def staged(make_layout, mma, tiler, iterations, stages):
            layout = make_layout(mma, tiler, dtype, iterations * stages)
            return cute.logical_divide(layout, (None, None, None, iterations))

        layout_a = sm100_utils.make_smem_layout_a
        layout_b = sm100_utils.make_smem_layout_b
        qk, rope, pv = self.mma_qk_tiler, self.mma_qk_rope_tiler, self.mma_pv_tiler
        iters = self.iterations_qk_latent
        q_layout = staged(layout_a, tiled_mma_qk, qk, iters, self.load_q_stage)
        k_layout = staged(layout_b, tiled_mma_qk, qk, iters, self.k_ring_stages)
        qr_layout = layout_a(tiled_mma_qk, rope, dtype, self.load_q_stage)
        kr_layout = layout_b(tiled_mma_qk, rope, dtype, self.k_ring_stages)
        p_layout = staged(layout_a, tiled_mma_pv, pv, self.iterations_pv_k, self.p_mma_stage)
        v_iters = self.iterations_pv_k * self.iterations_pv_n
        v_layout = staged(layout_b, tiled_mma_pv, pv, v_iters, self.v_ring_stages)
        v_layout = cute.logical_divide(v_layout, (None, None, None, (self.iterations_pv_n, None)))

        def query_tma(tensor, layout, tiler):
            smem = cute.select(layout, mode=[0, 1, 2])
            op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
            return cute.nvgpu.make_tiled_tma_atom_A(
                op, tensor, smem, tiler, tiled_mma_qk, cta_layout_vmnk.shape
            )

        tma_atom_q_latent, tma_q = query_tma(q_latent, q_layout, qk)
        tma_atom_q_rope, tma_qr = query_tma(q_rope, qr_layout, rope)
        self.tma_copy_q_bytes = (
            cute.size_in_bytes(dtype, q_layout) + cute.size_in_bytes(dtype, qr_layout)
        ) * cute.size(tiled_mma_qk.thr_id.shape)
        params, grid = self._compute_grid(
            batch, q_tiles, split_kv, self.cluster_shape_mnk, self.max_active_clusters, True
        )
        if cutlass.const_expr(self.sc_helpers or self.stream_k):
            grid = (2 * self.max_active_clusters, 1, 1)
        kc_bytes = cute.cosize(k_layout)
        assert not self.split_combine or kc_bytes >= self._split_combine_ring_bytes()

        def aligned(layout):
            return cute.struct.Align[cute.struct.MemRange[dtype, cute.cosize(layout)], 1024]

        @cute.struct
        class SplitKVKernelSharedStorage:
            load_q_bar: cute.struct.MemRange[Int64, self.load_q_stage * 2]
            load_k_bar: cute.struct.MemRange[Int64, self.load_k_stage * 2]
            load_v_bar: cute.struct.MemRange[Int64, self.load_v_stage * 2]
            load_k_peer_bar: cute.struct.MemRange[Int64, self.load_k_stage]
            load_v_peer_bar: cute.struct.MemRange[Int64, self.load_v_stage]
            kv_rope_bar: cute.struct.MemRange[Int64, self.k_ring_stages * 2]
            mma_s_bar: cute.struct.MemRange[Int64, self.mma_s_stage * 2]
            p_mma_bar: cute.struct.MemRange[Int64, self.p_mma_stage * 2]
            p_cor_bar: cute.struct.MemRange[Int64, self.p_cor_stage * 2]
            mma_o_bar: cute.struct.MemRange[Int64, self.mma_o_stage * 2]
            smem_p: aligned(p_layout)
            smem_kc_latent: aligned(k_layout)
            smem_kc_rope: aligned(kr_layout)
            smem_q_latent: aligned(q_layout)
            smem_q_rope: aligned(qr_layout)
            smem_vc: aligned(v_layout)
            # Each softmax warp shares 32 maxima and one ballot with its peer.
            softmax_exchange: cute.struct.MemRange[self.acc_dtype, self.exchange_words]
            epilogue_exchange: cute.struct.MemRange[self.acc_dtype, self.group_threads]
            sk_share: cute.struct.MemRange[Int32, self.SK_SHARE_WORDS]
            tmem_dealloc_bar: Int64
            tmem_holding_buf: Int32

        layouts = (q_layout, qr_layout, k_layout, kr_layout, p_layout, v_layout)
        split_kv_kernel = self.attend_only_kernel(
            (tiled_mma_qk, tiled_mma_pv), (tma_atom_q_latent, tma_q, tma_atom_q_rope, tma_qr),
            kv_pool, (o, acc_o, acc_stats), split_kv,
            softmax_scale * LOG2_E, output_scale, layouts, cta_layout_vmnk, params,
            (attn_lens, lists, states), q_latent.iterator.toint(), helper_word,
            SplitKVKernelSharedStorage,
        )  # fmt: skip
        split_kv_kernel.launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            smem=SplitKVKernelSharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            # The fused reducer waits for other clusters. Reserve the grid on every replay.
            cooperative=self.split_combine,
            use_pdl=self.pdl,
        )
        if cutlass.const_expr(acc_o is not None and not self.stream_k and not self.split_combine):
            reduction_kernel = self.reduction_kernel(
                o_unpacked, softmax_scale * LOG2_E, acc_o, acc_stats, split_kv, states
            )
            reduction_kernel.launch(
                grid=(o_unpacked.shape[0] * self.reducer_d_tiles, self.seq_len_q, batch),
                block=[self.group_threads, 1, 1],
                smem=self.reducer_max_splits * self.acc_dtype.width // 8,
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=self.pdl,
            )

    @cute.kernel
    def attend_only_kernel(
        self, mmas: tuple, query_tma: tuple, mKV: cute.Tensor, outputs: tuple,
        split_kv: Int32,
        softmax_scale_log2: Float32, output_scale: Float32,
        layouts: tuple, cta_layout_vmnk: cute.Layout, params: MLAStaticTileSchedulerParams,
        selection: tuple, q_base: Int64, helper_word: Int32, SharedStorage: cutlass.Constexpr,
    ) -> None:  # fmt: skip
        """Warp-specialized QK, PV, softmax and correction over a common tile schedule."""
        tiled_mma_qk, tiled_mma_pv = mmas
        tma_atom_q_latent, mQL, tma_atom_q_rope, mQR = query_tma
        mO, mAccO, mStats = outputs
        mAttnLens, mLists, mStates = selection
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        (tidx, _, _) = cute.arch.thread_idx()
        (bidx, _, _) = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma_qk.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        if warp_idx == self.mma_qk_warp_id:
            cpasync.prefetch_descriptor(tma_atom_q_latent)
            cpasync.prefetch_descriptor(tma_atom_q_rope)
        storage = utils.SmemAllocator().allocate(SharedStorage)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_ptr_sync_bar,
            allocator_warp_id=self.mma_pv_warp_id,
            is_two_cta=True,
            num_allocated_columns=cute.arch.get_max_tmem_alloc_cols("sm_100"),
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_bar,
        )
        kv_base = mKV.iterator.toint()

        # Both CTAs participate in each MMA. One warpgroup per CTA consumes
        # each score tile and produces its probabilities and correction factors.
        issuer = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.group_threads)
        pair = pipeline.CooperativeGroup(pipeline.Agent.Thread, 2 * self.group_threads)

        def make_pipe(kind, bar, stages, producer, consumer, **kwargs):
            return cluster_pipeline(
                kind.create(
                    barrier_storage=bar.data_ptr(),
                    num_stages=stages,
                    producer_group=producer,
                    consumer_group=consumer,
                    defer_sync=True,
                    cta_layout_vmnk=cta_layout_vmnk,
                    **kwargs,
                )
            )

        layout = cta_layout_vmnk
        load_q_pipeline = make_pipe(
            pipeline.PipelineTmaUmma,
            storage.load_q_bar,
            self.load_q_stage,
            issuer,
            issuer,
            tx_count=self.tma_copy_q_bytes,
        )
        load_k_pipeline = self._kv_pipeline(
            storage.load_k_bar.data_ptr(), layout, self.load_k_stage
        )
        load_v_pipeline = self._kv_pipeline(
            storage.load_v_bar.data_ptr(), layout, self.load_v_stage, is_v=True
        )
        kv_rope_pipeline = None
        if cutlass.const_expr(self.kv_rope_ring):
            kv_rope_pipeline = self._kv_pipeline(
                storage.kv_rope_bar.data_ptr(), layout, self.k_ring_stages
            )
        peer = (pipeline.PipelineOp.AsyncThread, issuer)
        barriers = pipeline.MbarrierArray
        load_k_peer = barriers(storage.load_k_peer_bar.data_ptr(), self.load_k_stage, peer)
        load_v_peer = barriers(storage.load_v_peer_bar.data_ptr(), self.load_v_stage, peer)
        mma_out, mma_in = pipeline.PipelineUmmaAsync, pipeline.PipelineAsyncUmma
        mma_s_pipeline = make_pipe(mma_out, storage.mma_s_bar, self.mma_s_stage, issuer, pair)
        mma_o_pipeline = make_pipe(mma_out, storage.mma_o_bar, self.mma_o_stage, issuer, pair)
        p_mma_pipeline = make_pipe(mma_in, storage.p_mma_bar, self.p_mma_stage, pair, issuer)
        p_cor_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.p_cor_bar.data_ptr(),
            num_stages=self.p_cor_stage,
            producer_group=group,
            consumer_group=group,
            defer_sync=True,
        )

        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mnk, is_relaxed=True)
        q_layout, qr_layout, k_layout, kr_layout, p_layout, v_layout = layouts
        sQ = storage.smem_q_latent.get_tensor(q_layout.outer, swizzle=q_layout.inner)
        sQ_rope = storage.smem_q_rope.get_tensor(qr_layout.outer, swizzle=qr_layout.inner)
        sKC = storage.smem_kc_latent.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sKC_rope = storage.smem_kc_rope.get_tensor(kr_layout.outer, swizzle=kr_layout.inner)
        sVC = storage.smem_vc.get_tensor(v_layout.outer, swizzle=v_layout.inner)
        sP = storage.smem_p.get_tensor(p_layout.outer, swizzle=p_layout.inner)
        softmax_exchange = storage.softmax_exchange.get_tensor(
            cute.make_layout(self.exchange_words)
        )
        epilogue_exchange = storage.epilogue_exchange.get_tensor(
            cute.make_layout(self.group_threads)
        )

        rows = SimpleNamespace(
            states_base=mStates.iterator.toint(), states=mStates,
            lists_base=mLists.iterator.toint(), lens=mAttnLens, sc_word=helper_word, log2_scale=softmax_scale_log2,
            sk_pre=storage.sk_share.get_tensor(cute.make_layout(self.SK_SHARE_WORDS)),
        )  # fmt: skip
        sKC_addr = Int32(storage.smem_kc_latent.data_ptr().toint())
        sKR_addr = Int32(storage.smem_kc_rope.data_ptr().toint())
        sVC_addr = Int32(storage.smem_vc.data_ptr().toint())
        query = SimpleNamespace(
            tiled_mma_qk=tiled_mma_qk, load_q_pipeline=load_q_pipeline,
            tma_atom_q_latent=tma_atom_q_latent, tma_atom_q_rope=tma_atom_q_rope,
            mQL=mQL, mQR=mQR, sQ=sQ, sQ_rope=sQ_rope,
        )  # fmt: skip
        rope_empty = None
        if cutlass.const_expr(self.kv_rope_ring):
            rope_empty = kv_rope_pipeline.sync_object_empty.get_barrier(0)
        kv = SimpleNamespace(
            kv_base=kv_base, q_base=q_base, cta=bidx % 2, rope_empty=rope_empty,
            sKC_addr=sKC_addr, sKR_addr=sKR_addr, sVC_addr=sVC_addr,
            lists_base=rows.lists_base, states_base=rows.states_base,
            load_k_pipeline=load_k_pipeline, load_v_pipeline=load_v_pipeline,
        )  # fmt: skip
        Producer = pipeline.PipelineUserType.Producer
        Consumer = pipeline.PipelineUserType.Consumer
        make_state = pipeline.make_pipeline_state
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mnk)
        if warp_idx == self.mma_pv_warp_id:
            cute.arch.alloc_tmem(
                cute.arch.get_max_tmem_alloc_cols("sm_100"),
                storage.tmem_holding_buf,
                is_two_cta=True,
            )
        # The first selecting scan can publish causal lengths along with the lists.
        plan_from_lengths = self.stream_k and not self.sk_kept
        if cutlass.const_expr(plan_from_lengths):
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
            if warp_idx == self.load_tma_k_warp_id:
                clusters_k = cute.arch.grid_dim()[0] // 2
                zero = Int32(0)
                (pre0, pre1, pre2, pre3, pre4) = (zero, zero, zero, zero, zero)
                if rows.lens.shape[0] <= 32 * self.SK_TABLE_LANE_ROWS:
                    (pre0, pre1, pre2, pre3, pre4) = self._attn_range(
                        rows.lens, bidx // 2, clusters_k, self._row_table(rows.lens)
                    )
                else:
                    (pre0, pre1, pre2, pre3, pre4) = self._attn_range(
                        rows.lens, bidx // 2, clusters_k
                    )
                pre = (pre0, pre1, pre2, pre3, pre4)
                if cute.arch.lane_idx() == 0:
                    for i in cutlass.range_constexpr(5):
                        rows.sk_pre[8 + i] = pre[i]
        # Helper launches have one work unit per active CTA and no shared plan.
        # The TMEM users synchronize separately at the counted allocation barrier.
        if cutlass.const_expr(not self.sc_helpers):
            cute.arch.barrier()

        # A shared layer reuses the selection, but its Q and KV still depend on RoPE.
        first_start, first_count = Int32(0), Int32(0)
        first_entries = (Int32(0),) * 5
        if cutlass.const_expr(self.pdl and not self.shared_list_early):
            if cutlass.const_expr(self.attend_q_early):
                if warp_idx == self.mma_qk_warp_id:
                    first_tile = self._attn_scheduler(params, rows).get_current_work()
                    if first_tile.is_valid_tile:
                        state = make_state(Producer, self.load_q_stage)
                        self._issue_unit_q(first_tile.tile_idx, query, state)
            if cutlass.const_expr(not plan_from_lengths):
                cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.sc_pair or self.shared_list_early):
            if warp_idx == self.load_tma_k_warp_id:
                first_sched = self._attn_scheduler(params, rows)
                first_tile = first_sched.get_current_work()
                if first_tile.is_valid_tile:
                    row, split = first_tile.tile_idx[2:4]
                    total = self._row_total(kv, row)
                    # Read the common two-tile partition while the count is in flight.
                    # _key_entries clamps reads to the list and masks its unused tail.
                    if cutlass.const_expr(self.sc_pair):
                        entries = self._key_entries(kv, row, split * 2, total)
                    first_start, first_count = self._split_range(
                        self._tile_count(total), split, split_kv
                    )
                    if cutlass.const_expr(self.sc_pair):
                        if first_count > 0 and first_start != split * 2:
                            entries = self._key_entries(kv, row, first_start, total)
                        first_entries = (total, *entries)
                    elif first_count > 0:
                        first_entries = (total, *self._key_entries(kv, row, first_start, total))
        if cutlass.const_expr(self.shared_list_early):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.sc_helpers):
            # All active splits fit in one wave, so a warp handles at most one
            # row. Reuse its count for the split bounds, masking and epilogue.
            work = self._attn_scheduler(params, rows).get_current_work()
            helper_total = first_entries[0]
            read_count = work.is_valid_tile
            if cutlass.const_expr(self.sc_pair or self.shared_list_early):
                read_count = read_count & (warp_idx != self.load_tma_k_warp_id)
            if read_count:
                helper_total = self._row_total(rows, work.tile_idx[2])
            rows = SimpleNamespace(**vars(rows), total=cute.arch.make_warp_uniform(helper_total))
            # Clear the other epoch's pair of counters for the next shared layer.
            if bidx == cute.arch.grid_dim()[0] - 1 and warp_idx == 0:
                other = self.SC_HELPER_WORD + self.SC_HELPER_ALT_WORD - rows.sc_word
                for r in cutlass.range(cute.arch.lane_idx(), mStates.shape[0], 32):
                    zero = Int32(0)
                    st_global_i32(self._state_addr(rows.states_base, r) + other * 4, zero)
                    st_global_i32(self._state_addr(rows.states_base, r) + (other + 1) * 4, zero)
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.stream_k and self.sk_kept):
            if warp_idx == self.load_tma_k_warp_id:
                clusters_k = cute.arch.grid_dim()[0] // 2
                table = self._kept_table(rows)
                pre = self._attn_range(rows.lens, bidx // 2, clusters_k, table)
                if cute.arch.lane_idx() == 0:
                    for i in cutlass.range_constexpr(5):
                        rows.sk_pre[8 + i] = pre[i]
            cute.arch.barrier()

        if cutlass.const_expr(self.cache_counts):
            # A whole-row cluster advances by one grid width. Each warp can fetch
            # its counts in one instruction, one lane per successive row.
            r = bidx // 2 + cute.arch.lane_idx() * self.max_active_clusters
            counts = Int32(0)
            if r < rows.lens.shape[0]:
                counts = self._row_total(rows, r)
            rows = SimpleNamespace(**vars(rows), counts=counts)

        # All four producer warps must execute the same setmaxnreg instruction.
        if warp_idx // 4 == self.mma_qk_warp_id // 4:
            cute.arch.setmaxregister_decrease(self.producer_reg_num)

        # All roles walk the same tiles, each advancing its own pipeline state.
        if warp_idx == self.load_tma_k_warp_id:
            k_write = pipeline.make_pipeline_state(Producer, self.load_k_stage)
            if cutlass.const_expr(self.q_by_k_loader):
                q_write = make_state(Producer, self.load_q_stage)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            # Split-combine fits in one wave, so there is no next Q to prefetch.
            if cutlass.const_expr(not self.split_combine):
                ahead = self._attn_scheduler(params, rows)
                ahead.advance_to_next_work()
            prefetched = Int32(self.sc_pair or self.shared_list_early)
            while tile.is_valid_tile:
                next_row = Int32(-1)
                if cutlass.const_expr(not self.split_combine):
                    nxt = ahead.get_current_work()
                    if nxt.is_valid_tile:
                        next_row = nxt.tile_idx[2]
                start, count = first_start, first_count
                if prefetched == 0:
                    start, count = self._tile_range(rows, tile.tile_idx, sched, split_kv)
                if count > 0:
                    if cutlass.const_expr(self.q_by_k_loader):
                        self._issue_unit_q(tile.tile_idx, query, q_write)
                        q_write.advance()
                    row = tile.tile_idx[2]
                    entries = first_entries
                    if prefetched == 0:
                        total = self._unit_total(rows, row)
                        entries = (total, *self._key_entries(kv, row, start, total))
                    k_write = self._load_keys(kv, row, start, count, entries, k_write, next_row)
                prefetched = Int32(0)
                sched.advance_to_next_work()
                if cutlass.const_expr(not self.split_combine):
                    ahead.advance_to_next_work()
                tile = sched.get_current_work()
            if cutlass.const_expr(self.q_by_k_loader):
                load_q_pipeline.producer_tail(q_write)
            load_k_pipeline.producer_tail(k_write)

        if warp_idx == self.load_tma_v_warp_id:
            v_write = make_state(Producer, self.load_v_stage)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            if cutlass.const_expr(self.kv_inplace):
                v_write = self.gather_peer_v(kv, rows, split_kv, sched, tile, v_write)
            else:
                k_full = make_state(Consumer, self.load_k_stage)
                v_full = make_state(Consumer, self.load_v_stage)
                while tile.is_valid_tile:
                    _, count = self._tile_range(rows, tile.tile_idx, sched, split_kv)
                    if count > 0:
                        common = SimpleNamespace(
                            blk_coord=tile.tile_idx,
                            load_k_pipeline=load_k_pipeline,
                            load_v_pipeline=load_v_pipeline,
                        )
                        v_write, k_full, v_full = self.load_tma_v(
                            common, kv, count, v_write, k_full, v_full
                        )
                    sched.advance_to_next_work()
                    tile = sched.get_current_work()
            load_v_pipeline.producer_tail(v_write)

        # The leader issues both MMAs. Its peer forwards stage completion.
        if warp_idx == self.mma_qk_warp_id:
            wait_for_tmem_alloc(self.tmem_ptr_sync_bar)
            common = SimpleNamespace(
                load_q_pipeline=load_q_pipeline, load_k_pipeline=load_k_pipeline,
                load_v_pipeline=load_v_pipeline, kv_rope_pipeline=kv_rope_pipeline,
                load_k_peer=load_k_peer, tmem_ptr=tmem.retrieve_ptr(self.acc_dtype),
                is_leader_cta=is_leader_cta,
            )  # fmt: skip
            q_write = make_state(Producer, self.load_q_stage)
            q_read = make_state(Consumer, self.load_q_stage)
            k_read = pipeline.make_pipeline_state(Consumer, self.load_k_stage)
            s_write = make_state(Producer, self.mma_s_stage)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            q_done = Int32(0)
            if cutlass.const_expr(self.attend_q_early):
                if tile.is_valid_tile:
                    q_done = Int32(1)
                    q_write.advance()
            while tile.is_valid_tile:
                if cutlass.const_expr(self.q_first):
                    if q_done == 0:
                        self._issue_unit_q(tile.tile_idx, query, q_write)
                        q_write.advance()
                _, count = self._tile_range(rows, tile.tile_idx, sched, split_kv)
                if count > 0:
                    qk = SimpleNamespace(
                        mma_s_pipeline=mma_s_pipeline, sVC_addr=sVC_addr,
                        sQ=sQ, sQ_rope=sQ_rope, sKC=sKC, sKC_rope=sKC_rope,
                    )  # fmt: skip
                    if cutlass.const_expr(not self.q_by_k_loader and not self.q_first):
                        if q_done == 0:
                            self._issue_unit_q(tile.tile_idx, query, q_write)
                            q_write.advance()
                    tiled_mma_qk, q_read, k_read, s_write = self.mma(
                        common, qk, count, tiled_mma_qk, q_read, k_read, s_write
                    )
                elif cutlass.const_expr(self.q_first or self.attend_q_early):
                    # Even an empty split must retire an already issued Q load.
                    if is_leader_cta and (q_done != 0 or self.q_first):
                        load_q_pipeline.consumer_wait(q_read)
                        load_q_pipeline.consumer_release(q_read)
                        q_read.advance()
                q_done = Int32(0)
                sched.advance_to_next_work()
                tile = sched.get_current_work()
            mma_s_pipeline.producer_tail(s_write)
            if cutlass.const_expr(not self.q_by_k_loader):
                load_q_pipeline.producer_tail(q_write)

        if warp_idx == self.mma_pv_warp_id:
            wait_for_tmem_alloc(self.tmem_ptr_sync_bar)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            common = SimpleNamespace(
                load_v_pipeline=load_v_pipeline, load_k_pipeline=load_k_pipeline,
                load_v_peer=load_v_peer, tmem_ptr=tmem_ptr,
                is_leader_cta=is_leader_cta, L=self.latent_dim,
            )  # fmt: skip
            v_read = make_state(Consumer, self.load_v_stage)
            p_read = make_state(Consumer, self.p_mma_stage)
            o_write = make_state(Producer, self.mma_o_stage)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            while tile.is_valid_tile:
                _, count = self._tile_range(rows, tile.tile_idx, sched, split_kv)
                if count > 0:
                    pv = SimpleNamespace(
                        p_mma_pipeline=p_mma_pipeline, mma_o_pipeline=mma_o_pipeline,
                        sP=sP, sVC=sVC, sKC_addr=sKC_addr, sVC_addr=sVC_addr,
                    )  # fmt: skip
                    tiled_mma_pv, v_read, p_read, o_write = self.mma_pv_warp_body(
                        common, pv, count, tiled_mma_pv, v_read, p_read, o_write
                    )
                sched.advance_to_next_work()
                tile = sched.get_current_work()
            mma_o_pipeline.producer_tail(o_write)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

        # The softmax groups alternate tiles. The second starts one stage later.
        second = warp_idx >= self.second_compute_warp_ids[0]
        if warp_idx <= self.compute_warp_ids[-1] or second:
            self._take_regs(self.softmax_reg_num)
            s_read = make_state(Consumer, self.mma_s_stage)
            p_write = make_state(Producer, self.p_mma_stage)
            cor_write = make_state(Producer, self.p_cor_stage)
            wait_for_tmem_alloc(self.tmem_ptr_sync_bar)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            if second:
                s_read.advance()
                p_write.advance()
                cor_write.advance()
            softmax = SimpleNamespace(
                tiled_mma_qk=tiled_mma_qk,
                sP=sP,
                mma_s_pipeline=mma_s_pipeline,
                p_mma_pipeline=p_mma_pipeline,
                softmax_scale_log2=softmax_scale_log2,
            )
            while tile.is_valid_tile:
                coord = tile.tile_idx
                start, count = self._tile_range(rows, coord, sched, split_kv)
                if count > 0:
                    total = self._unit_total(rows, coord[2])
                    keys = self._tile_count(total) * self.mma_qk_tiler[1]
                    if cutlass.const_expr(self.stream_k):
                        keys = (start + count) * self.mma_qk_tiler[1]
                    common = SimpleNamespace(
                        blk_coord=coord, smem_exchange=softmax_exchange,
                        mAccO=None if cutlass.const_expr(self.stream_k) else mAccO,
                        K=keys, total=total,
                        tmem_ptr=tmem_ptr, tidx=tidx, p_cor_pipeline=p_cor_pipeline,
                        list_base=self._list_addr(rows.lists_base, coord[2] * self.attn_mult),
                    )  # fmt: skip
                    args = (common, softmax, start, count, s_read, p_write, cor_write)
                    s_read, p_write, cor_write = self.compute(*args, second)
                sched.advance_to_next_work()
                tile = sched.get_current_work()
            if cutlass.const_expr(self.sc_helpers):
                local = warp_idx + len(self.correction_warp_ids)
                if second:
                    local = warp_idx - self.second_compute_warp_ids[0] + 2 * self.num_compute_warps
                self._sc_helpers_role(params, rows, mAccO, mStats, mO, split_kv, local)

        # Correction warps rescale O and write complete rows or split partials.
        if warp_idx >= self.correction_warp_ids[0] and warp_idx <= self.correction_warp_ids[-1]:
            self._take_regs(self.correction_reg_num)
            cor_read = make_state(Consumer, self.p_cor_stage)
            o_read = make_state(Consumer, self.mma_o_stage)
            wait_for_tmem_alloc(self.tmem_ptr_sync_bar)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            share = rows.sk_pre if cutlass.const_expr(self.stream_k) else None
            sched = self._attn_scheduler(params, rows)
            tile = sched.get_current_work()
            epilogue = SimpleNamespace(
                output_scale=output_scale,
                softmax_scale_log2=softmax_scale_log2,
                mStats=mStats,
            )
            while tile.is_valid_tile:
                coord = tile.tile_idx
                _, count = self._tile_range(rows, coord, sched, split_kv)
                if count > 0:
                    if cutlass.const_expr(self.stream_k):
                        self._sk_arrive(rows.states_base, sched, share, tidx)
                    common = SimpleNamespace(
                        blk_coord=coord, split_kv=split_kv, sched=sched, sk_share=share,
                        states_base=rows.states_base, sc_word=rows.sc_word,
                        smem_exchange=epilogue_exchange, mAccO=mAccO, mO=mO,
                        K=self._tile_count(self._unit_total(rows, coord[2])) * self.mma_qk_tiler[1],
                        L=self.latent_dim,
                        H=self.get_valid_q_rows(coord[1]), tmem_ptr=tmem_ptr, tidx=tidx,
                        tiled_mma_pv=tiled_mma_pv, p_cor_pipeline=p_cor_pipeline,
                        mma_o_pipeline=mma_o_pipeline,
                        ring=sKC_addr, vring=storage.smem_vc.data_ptr(),
                    )  # fmt: skip
                    cor_read, o_read = self.correction(common, epilogue, count, cor_read, o_read)
                sched.advance_to_next_work()
                tile = sched.get_current_work()
            if cutlass.const_expr(self.sc_helpers):
                local = warp_idx - self.correction_warp_ids[0]
                self._sc_helpers_role(params, rows, mAccO, mStats, mO, split_kv, local)


_VarlenSparseMlaBaseFP8.reduction_kernel.set_name_prefix(
    _VarlenSparseMlaBaseFP8.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
VarlenSparseMlaDecodeFP8.attend_only_kernel.set_name_prefix(
    VarlenSparseMlaDecodeFP8.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def _split_limit(
    ta: int, ha: int, n_tiles: int, max_clusters: int, pair_rows: bool, combine_heads: bool
) -> int:
    """Fill a wave while keeping tiny batches eligible for split combination."""
    if combine_heads and ta * VarlenSparseMlaDecodeFP8.SC_MAX_SPLITS <= max_clusters:
        splits = min(max_clusters // ta, VarlenSparseMlaDecodeFP8.SC_MAX_SPLITS, n_tiles // 2)
    else:
        min_tiles = 3 if not pair_rows and 128 < ta * ha <= 256 else 4
        splits = min(max_clusters // ta, 32, n_tiles // min_tiles)
    if pair_rows and ta >= 2:
        splits = min(splits, PAIR_MAX_SPLITS)
    return max(1, splits)


def _split_count(
    ta: int, ha: int, n_tiles: int, max_clusters: int, pair_rows: bool, combine_heads: bool
) -> int:
    splits = _split_limit(ta, ha, n_tiles, max_clusters, pair_rows, combine_heads)
    per_split = math.ceil(n_tiles / splits)
    return math.ceil(n_tiles / per_split)


def _split_tiles(cap: int, topk: int, paired: bool, combine: bool) -> int:
    tiles = cap // 128 * (2 if paired else 1)
    return min(tiles, (9 * topk + 1023) // 1024) if combine and not paired else tiles


def _stream_k_bytes(clusters: int) -> int:
    return 2 * clusters * 128 * (_LATENT * 2 + 2 * 4)


class VarlenSparseMlaDecodeRunner(SparseMlaRunner):
    """Cache and launch the attention kernel for each static decode configuration."""

    kernel_cache: dict[tuple, Callable] = {}
    switches: dict[str, object] = {}

    @staticmethod
    def workspace_bound(
        rows: int, width: int, heads: int, cap: int, topk: int, clusters: int
    ) -> int:
        """Bound auto-split and Stream-K storage across all smaller serving batches."""
        # A smaller SM partition can select Stream-K when the full device would not.
        size = _stream_k_bytes(min(clusters, rows - 1)) if rows > 1 else 0
        for paired in (False, True):
            if paired and (heads != 64 or width < 2 or rows < 16):
                continue
            ha = 2 * heads if paired else heads
            tiles = _split_tiles(cap, topk, paired, ha >= 64)
            # Tile consolidation can reduce the split count at a larger list capacity.
            # The limit before consolidation increases monotonically with tiles and clusters.
            for ta in range(1, min(rows // (2 if paired else 1), clusters // 2) + 1):
                splits = _split_limit(ta, ha, tiles, clusters, paired, ha >= 64)
                size = max(
                    size,
                    VarlenSparseMlaDecodeFP8.get_workspace_size(
                        ha, 1, _LATENT, ta, splits, Float32
                    ),
                )
        return size

    @classmethod
    def run(
        cls, q: torch.Tensor, kv_pool: torch.Tensor, ctx_lens: torch.Tensor,
        out: torch.Tensor, softmax_scale: float, k_cap: int, output_scale: float = 1.0,
        lists: torch.Tensor | None = None, states: torch.Tensor | None = None, *,
        sample_stride: int = 0, topk: int = 2048, split_kv: int | None = None,
        workspace: torch.Tensor | None = None, max_clusters: int | None = None,
        stream_k: bool | None = None, sk_kept: bool | None = None,
        rows_per_request: int = 1, scan_rows: int = 0, attend_only: bool = False,
        pair_rows: bool = False, kv_inplace: bool | None = None,
        umma_ptx: bool | None = None, pdl: bool = False,
        split_combine: bool | None = None, split_combine_helpers: bool | None = None,
        sc_helper_group: int | None = None,
        attend_epoch: int = 0, attend_q_early: bool = False, fresh_counters: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """Attend to the selected KV pool rows and return the input lists and states.

        FP8 q [T, H, 576] and kv_pool [pool_rows, 576] produce BF16 or FP16
        out [T, H, 512]. INT32 lists [T, k_cap] hold global pool indices and
        states [T, 288] hold their counts in column zero. ctx_lens [T] gives
        the causal lengths for planning.
        Pass pair_rows=True only for a paired scan. Set fresh_counters only when
        a scan or the preceding opposite epoch clears this launch's helper counters.
        """
        if not attend_only:
            raise ValueError("Expected precomputed lists for attend_only")
        t, h, d = q.shape
        max_clusters = cls._clusters(q.device, max_clusters)
        if t <= 0 or rows_per_request <= 0 or t % rows_per_request or scan_rows < 0:
            raise ValueError("Invalid query grouping for rows_per_request")
        if k_cap <= 0 or k_cap % 128 or topk <= 0:
            raise ValueError("Expected positive topk and k_cap divisible by 128")
        if not q.is_contiguous() or q.data_ptr() % 16:
            raise ValueError("q must be contiguous and 16-byte aligned")
        if out.shape != (t, h, _LATENT) or not out.is_contiguous() or out.data_ptr() % 32:
            raise ValueError("out must be a contiguous 32-byte aligned [T, H, 512] tensor")
        if (
            not 0 < h <= 128
            or h % 16
            or d != _LATENT + _ROPE
            or kv_pool.shape[1] != d
            or q.dtype != torch.float8_e4m3fn
            or kv_pool.dtype != q.dtype
            or out.dtype not in (torch.bfloat16, torch.float16)
            or ctx_lens.dtype != torch.int32
            or ctx_lens.shape != (t,)
            or not ctx_lens.is_contiguous()
            or any(x.device != q.device for x in (kv_pool, out, ctx_lens))
        ):
            raise ValueError("Invalid sparse MLA input geometry, dtype or device")
        if lists is None or states is None:
            raise ValueError("Expected precomputed lists and states")
        cls._check_scratch(lists, "lists", t, k_cap, q.device)
        cls._check_scratch(states, "states", t, STATE_WORDS, q.device)
        group_rows = scan_rows or (2 if rows_per_request % 2 == 0 else rows_per_request)
        if rows_per_request % group_rows:
            raise ValueError("scan_rows must divide rows_per_request")
        if pair_rows and (group_rows not in (2, 4) or h != 64):
            raise ValueError("pair_rows requires two or four rows scanned together and 64 heads")
        ta, ha = (t // 2, 2 * h) if pair_rows else (t, h)
        n_tiles = k_cap // 128 * (2 if pair_rows else 1)
        kernel_cls = VarlenSparseMlaDecodeFP8
        fits = ta <= 32 * kernel_cls.SK_TABLE_LANE_ROWS
        auto_splits = split_kv is None
        if split_kv is not None and not 1 <= split_kv <= 32:
            raise ValueError("split_kv must be between 1 and 32")

        # Stream-K balances incomplete waves when the cuts add no extra work units.
        auto_pair = sk_kept is None and auto_splits and pair_rows and not sample_stride and fits
        if auto_pair and k_cap > topk and ta >= 2 * max_clusters:
            sk_kept = True
            if stream_k is None:
                stream_k = True
        if stream_k is None:
            stream_k = auto_splits and ta > max_clusters
            if stream_k:
                waves = ta / max_clusters
                stream_k = math.ceil(waves) - waves >= 0.5
                if stream_k and not pair_rows:
                    plan = kernel_cls.sk_plan_max(topk, False, n_tiles)
                    units = kernel_cls.sk_max_units(ta, max_clusters, plan)
                    stream_k = (rows_per_request == 1 or waves <= 8) and units <= math.ceil(waves)
                sk_kept = sk_kept is not False
        if auto_pair and k_cap <= topk and ta >= 3 * max_clusters:
            sk_kept = True
        sk_kept = bool(sk_kept and stream_k and fits)
        combine_heads = ha >= 64
        if stream_k:
            split_kv = 1
        elif split_kv is None:
            # Estimate live tiles at 9/8 of top-k. The row count still bounds every gather.
            split_tiles = _split_tiles(k_cap, topk, pair_rows, combine_heads)
            split_kv = _split_count(ta, ha, split_tiles, max_clusters, pair_rows, combine_heads)
        fits_wave = ta * split_kv <= max_clusters
        # Preserve the 48-head split boundaries. With two splits, each keeps
        # one output tile in TMEM. Eight splits use parallel FP32 loads.
        narrow = ha == 48 and rows_per_request == 1
        merge_48 = narrow and split_kv == 2
        can_combine = (
            (combine_heads or merge_48) and fits_wave and 1 < split_kv <= kernel_cls.SC_MAX_SPLITS
        )
        split_combine = can_combine and (split_combine is None or bool(split_combine))
        tmem = split_combine and split_kv == 2

        # Fewer partials leave more idle CTAs to merge them. Preserve explicit split
        # counts and the original schedule whenever helpers cannot run.
        helper_splits = min(split_kv, SC_TINY_SPLITS) if auto_splits and ta <= 4 else split_kv
        idle_ctas = 2 * (max_clusters - ta * helper_splits)
        helper_tasks = ta * (2 if ha > 64 else 1) * (_LATENT // 16) * 2
        enough_idle = helper_tasks <= SC_HELPERS_MAX_TASKS_PER_CTA * idle_ctas
        # Paired rows use the column-partitioned merger to bound helper register use.
        helpers = (
            split_combine
            and not pair_rows
            and not tmem
            and idle_ctas >= SC_HELPERS_MIN_IDLE
            and (enough_idle if split_combine_helpers is None else split_combine_helpers)
        )
        if helpers:
            split_kv = helper_splits
        correction_regs = 152
        if split_combine and not helpers:
            correction_regs = 160 if tmem else 168
        if kv_inplace is None:
            kv_inplace = n_tiles > 2 * split_kv
        if umma_ptx is None:
            umma_ptx = kv_inplace or not (
                h == 128 and (rows_per_request == 1 and 2 <= split_kv <= 3 or ta >= 512)
            )
        kv_inplace = kv_inplace and bool(umma_ptx)
        kv_stages = 5 if split_kv == 1 else 4

        # Epoch parity is dynamic so subsequent shared layers reuse the compiled kernel.
        words = (kernel_cls.SC_HELPER_WORD, kernel_cls.SC_HELPER_ALT_WORD)
        helper_word = words[attend_epoch % 2]
        if sc_helper_group is None:
            sc_helper_group = min(split_kv, kernel_cls.SC_MAX_SPLITS)
        if not 1 <= sc_helper_group <= kernel_cls.SC_MAX_SPLITS:
            raise ValueError("Invalid split-combine helper group size")
        # Four-way helpers leave Q with the MMA warp to bound the K loader's live registers.
        four_way = helpers and sc_helper_group == 4
        q_by_k_loader = (
            group_rows == 4 and not (pair_rows or stream_k or four_way) and ta <= 2 * max_clusters
        )
        q_first = split_kv == 1 and not (stream_k or q_by_k_loader)
        compact_producer = (
            (pair_rows and q_first) or merge_48 or (four_way and rows_per_request > 1)
        )
        producer_regs = 56 if compact_producer or correction_regs == 168 else 64
        if stream_k:
            # The cut-row merger holds the peer's maximum and mass during prefetch.
            correction_regs = 160
        reg_nums = (144, correction_regs, producer_regs)
        shared_list_early = pdl and attend_epoch > 0 and not stream_k
        sc_single = helpers and sc_helper_group == SC_TINY_SPLITS and split_kv <= sc_helper_group
        # Two lanes per head must fit the idle warps in a single iteration.
        sc_pair = (
            sc_single
            and split_kv == SC_TINY_SPLITS
            and rows_per_request == 1
            and ta * ha <= 128
            and 2 * helper_tasks <= SC_HELPERS_MAX_TASKS_PER_CTA * idle_ctas
        )
        sc_vec = 8 if sc_single and not (shared_list_early or sc_pair) else 4
        attend_q_early = (
            bool(attend_q_early) and pdl and attend_epoch == 0 and not sk_kept and not q_by_k_loader
        )
        config = dict(
            max_active_clusters=max_clusters, k_cap=k_cap, num_heads=ha, topk=topk,
            reg_nums=reg_nums,
            pair_rows=pair_rows,
            stream_k=stream_k, sk_kept=sk_kept,
            kv_inplace=kv_inplace, kv_stages=kv_stages, umma_ptx=umma_ptx,
            q_by_k_loader=q_by_k_loader, q_first=q_first, pdl=pdl, attend_q_early=attend_q_early,
            shared_list_early=shared_list_early, split_combine=split_combine,
            split_combine_tmem=tmem,
            sc_helpers=helpers, sc_helper_group=sc_helper_group,
            sc_single=sc_single, sc_vec=sc_vec, sc_pair=sc_pair,
            prefetch_splits=8 if narrow and auto_splits and split_kv == 8 else 0,
            table_rows=8 if sk_kept and ta <= 256 else kernel_cls.SK_TABLE_LANE_ROWS,
            cache_counts=(
                not stream_k and split_kv == 1 and max_clusters < ta <= 32 * max_clusters
            ),
        )  # fmt: skip
        cls.switches = config

        ws = None
        if stream_k or split_kv > 1:
            need = (
                _stream_k_bytes(max_clusters)
                if stream_k
                else kernel_cls.get_workspace_size(ha, 1, _LATENT, ta, split_kv, Float32)
            )
            # Both partial stores and v8 helper loads address 32-byte chunks
            # relative to the workspace base, including every split stride.
            if (
                workspace is None
                or workspace.numel() < need
                or workspace.data_ptr() % 32
                or workspace.dtype != torch.uint8
                or workspace.device != q.device
                or workspace.ndim != 1
                or not workspace.is_contiguous()
            ):
                workspace = torch.empty(need, dtype=torch.uint8, device=q.device)
            ws = workspace[:need]
        q4 = q.view(ta, 1, ha, d)
        q_latent = q4[..., :_LATENT].permute(2, 3, 1, 0)
        q_rope = q4[..., _LATENT:].permute(2, 3, 1, 0)
        o4 = out.view(ta, 1, ha, _LATENT).permute(2, 3, 1, 0)
        attn_lens = ctx_lens[1::2] if pair_rows else ctx_lens
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        key = (tuple(config.items()), split_kv > 1, out.dtype)
        if key not in cls.kernel_cache:
            kernel = kernel_cls(**config)

            def dyn(x: torch.Tensor, lead: int | None = None, *, align: int = 16) -> cute.Tensor:
                tensor = cute.runtime.from_dlpack(x, assumed_align=align)
                return tensor.mark_layout_dynamic(leading_dim=lead)

            output = dyn(o4, 1).mark_compact_shape_dynamic(
                mode=1, stride_order=(3, 2, 0, 1), divisibility=8
            )
            args = (
                dyn(q_latent, 1), dyn(q_rope, 1), dyn(kv_pool, 1), output,
                dyn(ws, align=32) if ws is not None else None, split_kv,
                dyn(attn_lens, align=4), dyn(lists, 1), dyn(states, 1),
                Float32(softmax_scale), Float32(output_scale), Int32(helper_word), stream,
            )  # fmt: skip
            cls.kernel_cache[key] = cute.compile(kernel, *args, options="--opt-level 2")
        if helpers and not fresh_counters:
            # Record the reset in attention-only graphs, including repeated same-epoch replays.
            states[:, helper_word : helper_word + 2].zero_()
        cls.kernel_cache[key](
            q_latent, q_rope, kv_pool, o4, ws, split_kv,
            attn_lens, lists, states, softmax_scale, output_scale, helper_word, stream,
        )  # fmt: skip
        return lists, states
