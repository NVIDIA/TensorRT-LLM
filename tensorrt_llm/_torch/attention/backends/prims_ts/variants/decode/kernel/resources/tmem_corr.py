# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``TmemCorrResource`` — correction and output resource.

LOOP stages rescale an in-flight O tile when the running max changes;
TAIL stages combine the two BMM2 instances, normalize by the final
denominator, and either store the final O tile or write partial O for a
split-KV reduction.
"""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.enums import WorkAttr
from cutlass.experimental.task_scheduling.memory import (
    ResourceContext,
    SmemAllocation,
    TmemAllocation,
)
from cutlass.experimental.task_scheduling.resources import (
    StageInfo,
    producer_work,
)

from .....device.placeholders import placeholder_smem_array
from .....device.quant_output import fragment_block_amax, quant_store_row_fragment
from ..config import FmhaDecodeConfig
from ..device.common import (
    TASK_CACHE_LANE_IDX,
    TASK_CACHE_TMEM_BASE_OFFSET,
    TASK_CACHE_WARP_GRP_THREAD_IDX,
    TASK_CACHE_WARP_IDX,
    Constexpr,
    ResourceVars,
    get_task_cache,
    fadd2,
    ffma2,
    fmul2,
    warp_broadcast_i32,
)
from .common import DecodeGenResourceBase
from ..device.q_rows import (
    attention_sink_head_stride,
    local_head_from_q_output_row,
    logical_head_batch,
    resolve_logical_q_group_idx,
    q_group_token_base,
    q_physical_output_row,
    q_physical_output_row_from_logical,
    q_row_is_valid_for_seq,
    q_logical_output_row_is_valid_for_seq,
    q_tile_output_row_base,
    q_tile_valid_rows_for_seq,
)
from ..device.keeps_layout import (
    keeps_col_base,
    keeps_row_idx,
    keeps_tcgen05_ld,
    keeps_tcgen05_st,
    keeps_o_tail_tcgen05_ld,
)
from ..device.softmax_math import masked_weighted_sum
from .....device.softmax import neg_max_f32
from .....device.packing import pack_float2_to_bf16, pack_float2_to_fp16
from ..device.kv_tile_idx import (
    load_runtime_seq_len_kv,
    logical_cta_kv_idx,
    runtime_execution_splits_kv,
)
from ..device.output_layout import (
    copy_transposed_smem8b_to_gmem,
    fp16_o_reorg_offsets,
    store_transposed_smem8b,
)
from .....device.lse_merge import unpack_normalized_vec8
from ..device.softmax_math import final_output_lse
from .....device.packing import pack_float4_to_fp8_e4m3
from .sage_scales import SageVScalesResource
from .smem_p import SmemPResource
from .tmem_softmax_stats import TmemSoftmaxLocalResource

# Swaps loop correction keeps at most this many FP32 O values live per lane;
# wider O stages (H512 TileQ32) are rescaled in streamed chunk groups.
SWAPS_RESCALE_MAX_LIVE_F32_REGS = 64

KV_TILE_256_CORRECTION_THREADS = 128
KV_TILE_256_LOGICAL_OUTPUT_ROWS = 64
# One D32 fragment slot, padded by four floats so adjacent slots fall on
# different bank groups: one per logical output row (row-owner exchange) or
# per lane (column-owner exchange).
KV_TILE_256_EXCHANGE_FRAGMENT_STRIDE = 36
KV_TILE_256_STATS_PER_THREAD = 4


@dataclass(kw_only=True)
class TmemCorrResource(DecodeGenResourceBase):
    """Correction and output resource.

    Loop stages rescale an in-flight O tile when the running softmax max
    changes. Tail stages combine the two BMM2 instances, normalize by the final
    denominator, and either store the final O tile or write partial results for
    a split-KV reduction.
    """

    # Static configuration
    cfg: Constexpr[FmhaDecodeConfig] = None
    inst_id: Constexpr[int] = 0
    static_full_split_prefix: Constexpr[bool] = False
    store_barrier_id: Constexpr[int] = 6
    sum_barrier_id: Constexpr[int] = 7

    # Linked resources
    # The ``sfV`` / ``v_mean`` block the correction task stages per work tile;
    # the schedule waits and releases it, the epilogue only reads it. ``None``
    # without Sage attention.
    sage_v_scales_ref: Constexpr[SageVScalesResource | None] = None
    smem_p0_ref: Constexpr[SmemPResource] = None
    smem_p1_ref: Constexpr[SmemPResource] = None
    softmax_local0_ref: Constexpr[TmemSoftmaxLocalResource] = None
    softmax_local1_ref: Constexpr[TmemSoftmaxLocalResource] = None
    tmem_o_ref: object = None

    # Runtime scalars
    active_splits_kv: Int32 = None
    b_idx: Int32 = None
    h_k_idx: Int32 = None
    h_r: Int32 = None
    # Launch bound in Q tokens; h_r separately carries partial-output row capacity.
    max_q_len: Int32 = 1
    max_seq_len_kv: Int32 = 0
    num_heads_kv: Int32 = None
    output_scale: Float32 = None
    # Runtime launch fanout used as the GMEM partial split stride; None keeps
    # the configured capacity stride.
    partial_split_stride: Int32 = None
    q_group_idx: Int32 = None
    q_token_offset: Int32 = None
    scale_softmax_log2: Float32 = None
    seq_len_q: Int32 = None

    # GMEM pointers and tensors
    attention_sinks_ptr: cute.Pointer = None
    lse_ptr: cute.Pointer | None = None
    # A quantized output's flat swizzled block-scale buffer; None otherwise.
    o_sf_ptr: cute.Pointer | None = None
    o_ptr: cute.Pointer = None
    partial_o_ptr: cute.Pointer = None
    partial_stats_ptr: cute.Pointer = None
    seqlens_kv: cute.Pointer = None
    split_kv_counter_ptr: cute.Pointer = None

    # Allocations
    alloc: Constexpr[SmemAllocation | None] = None
    cluster_mbarrier_alloc: Constexpr[SmemAllocation | None] = None
    cluster_partial_o_alloc: Constexpr[SmemAllocation | None] = None
    cluster_partial_stats_alloc: Constexpr[SmemAllocation | None] = None
    gmem_reducer_rank_alloc: Constexpr[SmemAllocation | None] = None
    kv_tile_256_exchange_alloc: Constexpr[SmemAllocation | None] = None
    sum_alloc: Constexpr[SmemAllocation | None] = None

    # Per-task state
    cluster_mbarrier: cutlass.Array = None
    cluster_partial_o_i32: cutlass.Array = None
    cluster_partial_stats: cutlass.Array = None
    gmem_reducer_rank: cutlass.Array = None
    kv_tile_256_exchange: cutlass.Array = None
    sage_v_scales: cutlass.Array = None
    smem_base_o_i32: cutlass.Array = None
    sum_scratch: cutlass.Array = None

    @cute.jit
    def apply_sage_channel_scales(
        self,
        output_vals: cutlass.Array,
        norm_scale: Float32 | None,
        *,
        first_col: Int32,
        count: Constexpr[int],
        row_has_mass: cutlass.Boolean,
    ) -> Float32 | None:
        """Dequantize ``count`` output columns per V channel in place.

        Column ``c`` becomes ``value * norm_scale * sfV[c] + output_scale * v_mean[c]``, read
        from the work tile's staged ``SageVScalesResource`` block, so the
        normalization is consumed here and the caller continues with the unit
        scale. A row without mass has no V contribution and keeps a zero
        mean. ``None`` is the unit scale on both sides: the packed multiply
        does not fold a constant one, so it is skipped explicitly. Without
        Sage attention the values and ``norm_scale`` pass through.
        """
        cfg = self.cfg
        if cutlass.const_expr(not cfg.use_sage_attention):
            return norm_scale
        v_scales, v_means = self.sage_v_scales_ref.channel_scales(
            self.sage_v_scales, first_col=first_col, count=count
        )
        if cutlass.const_expr(cfg.sage_v_mean):
            for value_idx in cutlass.range_constexpr(count):
                v_means[value_idx] *= self.output_scale
            if not row_has_mass:
                for value_idx in cutlass.range_constexpr(count):
                    v_means[value_idx] = Float32(0.0)
        for pair_idx in cutlass.range_constexpr(count // 2):
            val_base = pair_idx * 2
            column_scales = (v_scales[val_base], v_scales[val_base + 1])
            if cutlass.const_expr(norm_scale is not None):
                column_scales = fmul2((norm_scale, norm_scale), column_scales)
            scaled = ffma2(
                (output_vals[val_base], output_vals[val_base + 1]),
                column_scales,
                (v_means[val_base], v_means[val_base + 1]),
            )
            output_vals[val_base] = scaled[0]
            output_vals[val_base + 1] = scaled[1]
        return None

    def can_alias_o_smem(self) -> bool:
        """Whether final O staging can reuse the two contiguous P buffers."""
        # Persistent CTAs can start the next work tile while correction is still
        # draining the final O staging path. Keep O staging separate from SmemP
        # there so the next tile's P producer cannot overwrite the copy source.
        o_stage_dtype_bytes = self.get_o_stage_dtype_bytes()
        required_o_bytes = (
            self.cfg.tile_size_q
            * self.cfg.swaps_output_staging_head_dim
            * o_stage_dtype_bytes
        )
        available_p_bytes = 2 * self.cfg.smem_p_tile_bytes
        return (
            self.smem_p0_ref is not None
            and self.smem_p1_ref is not None
            and not self.cfg.use_persistent_scheduler
            and available_p_bytes >= required_o_bytes
        )

    @cute.jit
    def cluster_complete_inactive_row_bytes(
        self,
        mbarrier,
        cta_idx_kv: Int32,
        splits_kv: Int32,
        logical_q_group_idx: Int32,
        warp_grp_thread_idx: Int32,
    ) -> None:
        """Complete transaction bytes suppressed for inactive owner rows.

        The barrier is initialized with the physical owner-band upper bound.
        Partial O and stats stores are issued only for valid token/head rows, so
        one correction lane reports the remaining bytes before the owner waits.
        """
        cfg = self.cfg
        rows_per_cta = self.cluster_reduction_rows_per_cta(splits_kv)
        valid_tile_rows = q_tile_valid_rows_for_seq(
            cfg,
            self.h_r,
            logical_q_group_idx,
            self.seq_len_q,
        )
        owner_row_start = cta_idx_kv * rows_per_cta
        valid_owner_rows = cute.math.min(
            cute.math.max(valid_tile_rows - owner_row_start, Int32(0)),
            rows_per_cta,
        )
        bytes_per_row = Int32(cfg.headdim * 2 + 8)
        actual_transaction_bytes = splits_kv * valid_owner_rows * bytes_per_row
        completion_bytes = (
            Int32(cfg.cluster_transaction_bytes) - actual_transaction_bytes
        )
        if warp_grp_thread_idx == Int32(0) and completion_bytes > Int32(0):
            prims.mbarrier_complete_tx(mbarrier, completion_bytes)

    @cute.jit
    def cluster_init_transaction_barrier(
        self, mbarrier, transaction_bytes: Constexpr[int]
    ) -> None:
        """Initialize the owner CTA mbarrier for peer async partial stores."""
        _ = self
        tidx, _, _ = cute.arch.thread_idx()
        if tidx == Int32(0):
            # One lane initializes the owner CTA's transaction mbarrier. The
            # expected byte count is the total peer partial-O + stats traffic
            # this owner receives before it can reduce local distributed SMEM.
            prims.mbarrier_init(mbarrier, 1)
            prims.mbarrier_arrive_expect_tx(mbarrier, transaction_bytes)

    @cute.jit
    def cluster_partial_o_i32_offset(
        self, row_idx: Int32, col_offset_bytes: Int32
    ) -> Int32:
        """Return the int32 offset for a cluster partial-O fragment."""
        return (row_idx * Int32(self.cfg.headdim * 2) + col_offset_bytes) >> Int32(2)

    @cute.jit
    def cluster_partial_row_idx(
        self, split_idx: Int32, local_row_idx: Int32, splits_kv: Int32
    ) -> Int32:
        """Linearize a split/local-row pair in cluster partial buffers."""
        return (
            split_idx * self.cluster_reduction_rows_per_cta(splits_kv) + local_row_idx
        )

    @cute.jit
    def cluster_partial_stats_offset(self, row_idx: Int32) -> Int32:
        """Return the float offset for a cluster partial max/sum pair."""
        _ = self
        return row_idx * Int32(2)

    @cute.jit
    def cluster_reduction_cta_for_row(self, row_idx: Int32, splits_kv: Int32) -> Int32:
        """Map an output row to its owning cluster split CTA."""
        return row_idx // self.cluster_reduction_rows_per_cta(splits_kv)

    @cute.jit
    def cluster_reduction_local_row(self, row_idx: Int32, splits_kv: Int32) -> Int32:
        """Return the row index inside the owning cluster reducer band."""
        rows_per_cta = self.cluster_reduction_rows_per_cta(splits_kv)
        return row_idx - (row_idx // rows_per_cta) * rows_per_cta

    @cute.jit
    def cluster_reduction_row_is_owned(
        self, cta_idx_kv: Int32, row_idx: Int32, splits_kv: Int32
    ) -> bool:
        """Test whether this split CTA owns one cluster reducer row."""
        return self.split_reduction_row_is_owned(
            cta_idx_kv, row_idx, Int32(self.cfg.tile_size_q), splits_kv
        )

    @cute.jit
    def cluster_reduction_rows_per_cta(self, splits_kv: Int32) -> Int32:
        """Return the cluster owner row-band height for active splits."""
        return self.split_reduction_rows_per_cta(Int32(self.cfg.tile_size_q), splits_kv)

    @cute.jit
    def cluster_store_async_vec2_f32(
        self, dst_ptr, val0: Float32, val1: Float32, mbarrier
    ) -> None:
        """Async-store one partial max/sum pair into owner distributed SMEM."""
        _ = self
        # Peer CTA writes one float2 (max, sum) stats record and signals the
        # same owner mbarrier used by the matching partial-O vectors.
        cute.arch.inline_ptx(
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 "
            "[{$r0}], {{$r1}, {$r2}}, [{$r3}];",
            read_only_args=[
                dst_ptr.ir_value(),
                val0,
                val1,
                mbarrier.ir_value(),
            ],
        )

    @cute.jit
    def cluster_store_async_vec4_i32(self, dst_ptr, vals, mbarrier) -> None:
        """Async-store one packed partial-O vector into owner distributed SMEM."""
        _ = self
        # Peer CTA writes one 16-byte partial-O vector into owner distributed
        # SMEM and charges the bytes to the owner's transaction mbarrier.
        # Keep the vectorized publication on the public inline-PTX API so the
        # operation remains one 16-byte store instead of four scalar stores.
        cute.arch.inline_ptx(
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
            "[{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}}, [{$r5}];",
            read_only_args=[
                dst_ptr.ir_value(),
                vals[0],
                vals[1],
                vals[2],
                vals[3],
                mbarrier.ir_value(),
            ],
        )

    @cute.jit
    def cluster_wait_transaction_barrier(
        self,
        mbarrier,
        warp_grp_thread_idx: Int32,
        barrier_id: Constexpr[int],
        barrier_threads: Constexpr[int],
    ) -> None:
        """Wait for all peer async cluster partial stores before local reduction."""
        _ = self
        # Every correction thread waits on the transaction mbarrier itself, the
        # same shape as a pipeline consumer wait. A lane-0-only spin here makes
        # ptxas compile the MMA warp of the same kernel as possibly divergent
        # (FlashInfer #9602). The correction-group barrier below still orders
        # all reducer lanes after the wait.
        # The peers' st.async complete-tx releases at cluster scope, so the
        # wait must observe it at cluster scope; the default CTA scope does
        # not synchronize with a thread of another CTA. The wait itself is
        # relaxed and the acquire is a fence restricted to shared::cluster,
        # which orders the distributed-SMEM reads without the L1 invalidation
        # an acquire.cluster wait would cost.
        cluster_transaction_ready = prims.mbarrier_try_wait_parity(
            mbarrier,
            0,
            time_limit=0,
            scope=prims.MBarrierScope.CLUSTER,
            order=prims.MemOrder.RELAXED,
        )
        while not cluster_transaction_ready:
            cluster_transaction_ready = prims.mbarrier_try_wait_parity(
                mbarrier,
                0,
                time_limit=10_000_000,
                scope=prims.MBarrierScope.CLUSTER,
                order=prims.MemOrder.RELAXED,
            )
        prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
        prims.barrier_cta_sync(barrier_id, thread_count=barrier_threads)

    @cute.jit
    def copy_staged_fp16_o_segments(
        self,
        cfg: Constexpr[FmhaDecodeConfig],
        logical_kv_idx: Int32,
        cta_idx_kv: Int32,
        splits_kv: Int32,
        row_offset: Int32,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        logical_q_group_idx: Int32,
        warp_grp_thread_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        *,
        num_copy_segments: Constexpr[int],
        copy_to_partial: Constexpr[bool],
        enable_cluster: Constexpr[bool],
        full_prefix: Constexpr[bool],
    ) -> None:
        """Copy STSM-reorganized FP16/BF16 O fragments to partial or final GMEM.

        Each 2 KiB segment is covered by 128 lanes x 16 bytes. For split-KV the
        destination is either GMEM partial storage or owner-CTA distributed SMEM
        for cluster reduction; otherwise it is the final output tensor.
        """
        publication_splits_kv = splits_kv
        if cutlass.const_expr(enable_cluster and full_prefix):
            publication_splits_kv = Int32(cfg.splits_kv)
        for copy_segment_idx in cutlass.range_constexpr(num_copy_segments):
            _, load_smem_offset, dst_row_idx, dst_col_offset = fp16_o_reorg_offsets(
                cfg,
                warp_grp_thread_idx,
                warp_idx,
                lane_idx,
                0,
                copy_segment_idx,
            )
            if cutlass.const_expr(copy_to_partial):
                partial_o_row_idx = row_offset + dst_row_idx
                valid_partial_row = q_row_is_valid_for_seq(
                    cfg,
                    self.h_r,
                    logical_q_group_idx,
                    dst_row_idx,
                    self.seq_len_q,
                )
                # Only padded STSM head bands need a runtime column check.
                if valid_partial_row and (
                    cfg.swaps_output_head_dim == cfg.headdim
                    or dst_col_offset < Int32(cfg.headdim * 2)
                ):
                    smem_src = self.smem_base_o_i32.subview(
                        load_smem_offset >> Int32(2)
                    ).data_ptr()
                    if cutlass.const_expr(enable_cluster):
                        # Peers async-store partial O into the owner CTA's SMEM
                        # and signal its transaction mbarrier.
                        cluster_owner = self.cluster_reduction_cta_for_row(
                            dst_row_idx, publication_splits_kv
                        )
                        cluster_local = self.cluster_reduction_local_row(
                            dst_row_idx, publication_splits_kv
                        )
                        partial_o_dst = prims.mapa(
                            self.cluster_partial_o_i32.subview(
                                self.cluster_partial_o_i32_offset(
                                    self.cluster_partial_row_idx(
                                        cta_idx_kv,
                                        cluster_local,
                                        publication_splits_kv,
                                    ),
                                    dst_col_offset,
                                )
                            ).data_ptr(),
                            cluster_owner,
                        )
                        self.cluster_store_async_vec4_i32(
                            partial_o_dst,
                            smem_src.load(count=4, alignment=16),
                            prims.mapa(
                                self.cluster_mbarrier.data_ptr(),
                                cluster_owner,
                            ),
                        )
                    else:
                        partial_o_row_base = self.gmem_partial_row_offset(
                            logical_kv_idx,
                            cta_idx_kv,
                            partial_o_row_idx,
                        ) * Int64(cfg.headdim * 2)
                        partial_o_dst = cutlass.inttoptr(
                            self.partial_o_ptr.toint()
                            + partial_o_row_base
                            + Int64(dst_col_offset),
                            mem_space=1,
                            dtype=Int32,
                        )
                        partial_o_dst.store(
                            smem_src.load(count=4, alignment=16),
                            alignment=16,
                        )
            elif cutlass.const_expr(cfg.quant_output is not None):
                # A quantized output stages O in its 16-bit carrier. Adjacent
                # lanes hold the 16-byte fragments of one scale block of one
                # row, which share its row and padded-band validity. Every
                # lane quantizes, because the block maximum is a full-warp
                # shuffle (``group_amax``), and validity predicates only the
                # stores. The 128 lanes cover the whole staged segment, so the
                # load stays in bounds for padded rows.
                store_ok = q_row_is_valid_for_seq(
                    cfg,
                    self.h_r,
                    logical_q_group_idx,
                    dst_row_idx,
                    self.seq_len_q,
                )
                if cutlass.const_expr(cfg.swaps_output_head_dim != cfg.headdim):
                    store_ok = store_ok & (
                        dst_col_offset < Int32(cfg.headdim * cfg.o_dtype_bytes)
                    )
                staged_regs = (
                    self.smem_base_o_i32.subview(load_smem_offset >> Int32(2))
                    .data_ptr()
                    .load(count=4, alignment=16)
                )
                staged_vals = unpack_normalized_vec8(
                    staged_regs, cfg.use_bf16_stage_output
                )
                physical_dst_row_idx = q_physical_output_row(
                    cfg,
                    self.h_r,
                    self.num_heads_kv,
                    logical_b_idx,
                    logical_h_k_idx,
                    logical_q_group_idx,
                    dst_row_idx,
                    self.q_token_offset,
                )
                # Staged without ``output_scale`` (``staged_output_scale``).
                self.store_quant_columns(
                    staged_vals,
                    self.output_scale,
                    Int64(physical_dst_row_idx) * Int64(cfg.headdim)
                    + Int64(dst_col_offset // Int32(cfg.o_dtype_bytes)),
                    count=8,
                    store_ok=store_ok,
                )
            else:
                if q_row_is_valid_for_seq(
                    cfg,
                    self.h_r,
                    logical_q_group_idx,
                    dst_row_idx,
                    self.seq_len_q,
                ) and (
                    cfg.swaps_output_head_dim == cfg.headdim
                    or dst_col_offset < Int32(cfg.headdim * cfg.o_dtype_bytes)
                ):
                    smem_src = self.smem_base_o_i32.subview(
                        load_smem_offset >> Int32(2)
                    ).data_ptr()
                    physical_dst_row_idx = q_physical_output_row(
                        cfg,
                        self.h_r,
                        self.num_heads_kv,
                        logical_b_idx,
                        logical_h_k_idx,
                        logical_q_group_idx,
                        dst_row_idx,
                        self.q_token_offset,
                    )
                    dst_row_base = Int64(physical_dst_row_idx) * Int64(
                        cfg.headdim * cfg.o_dtype_bytes
                    )
                    dst_ptr = cutlass.inttoptr(
                        self.o_ptr.toint() + dst_row_base + Int64(dst_col_offset),
                        mem_space=1,
                        dtype=Int32,
                    )
                    dst_ptr.store(smem_src.load(count=4, alignment=16), alignment=16)

    @cute.jit
    def copy_staged_fp16_o_to_output(
        self,
        cfg: Constexpr[FmhaDecodeConfig],
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        logical_q_group_idx: Int32,
        warp_grp_thread_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        *,
        num_copy_segments: Constexpr[int],
    ) -> None:
        """Copy staged FP16/BF16 O fragments to the final output tensor."""
        self.copy_staged_fp16_o_segments(
            cfg,
            Int32(0),
            Int32(0),
            Int32(1),
            Int32(0),
            logical_h_k_idx,
            logical_b_idx,
            logical_q_group_idx,
            warp_grp_thread_idx,
            warp_idx,
            lane_idx,
            num_copy_segments=num_copy_segments,
            copy_to_partial=False,
            enable_cluster=False,
            full_prefix=False,
        )

    @cute.jit
    def copy_staged_fp16_o_to_partial(
        self,
        cfg: Constexpr[FmhaDecodeConfig],
        logical_kv_idx: Int32,
        cta_idx_kv: Int32,
        splits_kv: Int32,
        row_offset: Int32,
        logical_q_group_idx: Int32,
        warp_grp_thread_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        *,
        num_copy_segments: Constexpr[int],
        enable_cluster: Constexpr[bool],
        full_prefix: Constexpr[bool],
    ) -> None:
        """Publish staged partial O to GMEM, or owner CTA SMEM for cluster reduction."""
        self.copy_staged_fp16_o_segments(
            cfg,
            logical_kv_idx,
            cta_idx_kv,
            splits_kv,
            row_offset,
            Int32(0),
            Int32(0),
            logical_q_group_idx,
            warp_grp_thread_idx,
            warp_idx,
            lane_idx,
            num_copy_segments=num_copy_segments,
            copy_to_partial=True,
            enable_cluster=enable_cluster,
            full_prefix=full_prefix,
        )

    @cute.jit
    def copy_swaps_o_band(
        self, stage_info: StageInfo, head_band: Constexpr[int]
    ) -> None:
        """Drain one swizzled D128 band, then let the next band reuse SMEM."""
        cfg = self.cfg
        task_cache = get_task_cache(stage_info)
        thread_idx = task_cache[TASK_CACHE_WARP_GRP_THREAD_IDX]
        logical_h_k_idx, logical_b_idx = logical_head_batch(
            stage_info, self.h_k_idx, self.b_idx
        )
        q_group = resolve_logical_q_group_idx(cfg, stage_info, self.q_group_idx)
        logical_kv_idx = logical_b_idx * self.num_heads_kv + logical_h_k_idx
        cta_idx_kv = logical_cta_kv_idx(cfg, stage_info)
        row_offset = q_tile_output_row_base(cfg, q_group)
        prims.barrier_cta_sync(
            self.store_barrier_id, thread_count=cfg.correction_barrier_threads
        )
        for segment in cutlass.range_constexpr(cfg.tile_size_q // 8):
            offset = thread_idx * Int32(16) + Int32(segment * 2048)
            smem_row = offset // Int32(128)
            row = smem_row % Int32(cfg.tile_size_q)
            col_bytes = (
                (smem_row // Int32(cfg.tile_size_q)) * Int32(128)
                + offset % Int32(128)
                + Int32(head_band * 256)
            )
            if cutlass.const_expr(
                cfg.quant_output is not None and not cfg.use_split_kv
            ):
                # As in the compact Swaps copy, four adjacent lanes hold the
                # 16-byte fragments of one 32-column scale block of one row.
                # Every lane quantizes, because the block maximum is a
                # full-warp shuffle (``group_amax``), and validity predicates
                # only the stores. The band is staged without
                # ``output_scale`` (``staged_output_scale``).
                store_ok = q_row_is_valid_for_seq(
                    cfg, self.h_r, q_group, row, self.seq_len_q
                ) & (col_bytes < Int32(cfg.headdim * 2))
                staged_vals = unpack_normalized_vec8(
                    self.smem_base_o_i32.subview(
                        (offset ^ ((smem_row & Int32(7)) * Int32(16))) >> Int32(2)
                    )
                    .data_ptr()
                    .load(count=4, alignment=16),
                    cfg.use_bf16_stage_output,
                )
                physical_row = q_physical_output_row(
                    cfg,
                    self.h_r,
                    self.num_heads_kv,
                    logical_b_idx,
                    logical_h_k_idx,
                    q_group,
                    row,
                    self.q_token_offset,
                )
                self.store_quant_columns(
                    staged_vals,
                    self.output_scale,
                    Int64(physical_row) * Int64(cfg.headdim)
                    + Int64(col_bytes // Int32(2)),
                    count=8,
                    store_ok=store_ok,
                )
            elif q_row_is_valid_for_seq(
                cfg, self.h_r, q_group, row, self.seq_len_q
            ) and col_bytes < Int32(cfg.headdim * 2):
                src = self.smem_base_o_i32.subview(
                    (offset ^ ((smem_row & Int32(7)) * Int32(16))) >> Int32(2)
                ).data_ptr()
                if cutlass.const_expr(cfg.use_split_kv):
                    dst_row = self.gmem_partial_row_offset(
                        logical_kv_idx, cta_idx_kv, row_offset + row
                    )
                    dst_base = self.partial_o_ptr.toint()
                else:
                    dst_row = Int64(
                        q_physical_output_row(
                            cfg,
                            self.h_r,
                            self.num_heads_kv,
                            logical_b_idx,
                            logical_h_k_idx,
                            q_group,
                            row,
                            self.q_token_offset,
                        )
                    )
                    dst_base = self.o_ptr.toint()
                dst = cutlass.inttoptr(
                    dst_base + dst_row * Int64(cfg.headdim * 2) + Int64(col_bytes),
                    mem_space=1,
                    dtype=Int32,
                )
                dst.store(src.load(count=4, alignment=16), alignment=16)
        # Every lane must finish reading this band before any warp overwrites it.
        prims.barrier_cta_sync(
            self.store_barrier_id, thread_count=cfg.correction_barrier_threads
        )

    @producer_work
    @cute.jit
    def correction_loop_epilogue(
        self,
        stage_info: StageInfo,
        *,
        o_stage_idx: Int32,
        tail_o_stage_idx_0: Int32,
        tail_o_stage_idx_1: Int32,
        old_max_arr: cutlass.Array,
        new_max_arr: cutlass.Array,
    ) -> None:
        """Rescale the live O stage before later BMM2 waves accumulate into it."""
        # ProdWork: correction owns the live O TMEM stage after loop stats
        # arrive. Rescale it in place so later PV waves accumulate in the
        # updated online-softmax frame.
        cfg = self.cfg
        # Resolve the live TMEM O stage from the allocator.  This is equivalent
        # to the historical fixed two-inst Swaps offset, and also remains
        # correct when a one-inst pipeline changes the preceding S/stats rings.
        task_cache = get_task_cache(stage_info)
        tmem_row_base = task_cache[TASK_CACHE_TMEM_BASE_OFFSET]
        o_base_col = self.tmem_o_ref.alloc.offset

        if cutlass.const_expr(cfg.use_keeps_mma_ab):
            # KeepsMmaAb has one softmax scale group for this path. Compute the
            # rescale once, then apply it independently to every P-by-V
            # head-dimension slice in TMEM.
            corr_chunk_regs = cfg.keeps_loop_correction_chunk_regs

            old_max_0 = old_max_arr[0]
            new_max_0 = new_max_arr[0]
            scale_0, scale_is_identity = self.online_softmax_correction_scale(
                old_max_0,
                new_max_0,
            )
            skip_correction = self.warp_can_skip_o_correction(scale_is_identity)
            scale_pair = (scale_0, scale_0)
            scaled_chunk = cutlass.Array(
                Float32, corr_chunk_regs, space=cutlass.AddressSpace.rmem
            )
            if not skip_correction:
                # Each correction warp owns disjoint Keeps rows. When every
                # row retains its running maximum, the scale is exactly one
                # and the in-place TMEM rescale is a no-op.
                for (
                    head_dim_stage_offset,
                    keeps_o_ldst_offset,
                    num_corr_chunks,
                ) in cfg.keeps_loop_correction_stage_layout:
                    stage_base_addr = tmem_row_base + Int32(
                        o_base_col
                        + o_stage_idx * cfg.tmem_o_stage_cols
                        + head_dim_stage_offset
                    )
                    for chunk_idx in cutlass.range_constexpr(num_corr_chunks):
                        # Load one O chunk, multiply by
                        # exp(old_max-new_max), and store it before the next PV
                        # wave accumulates into this head-dimension slice.
                        chunk_col = chunk_idx * corr_chunk_regs
                        chunk_addr = stage_base_addr + Int32(chunk_col)
                        loaded = keeps_tcgen05_ld(
                            cfg,
                            prims.make_tmem_ptr(chunk_addr, Float32),
                            num=corr_chunk_regs,
                            offset=keeps_o_ldst_offset,
                        )
                        prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                        for reg_pair_idx in cutlass.range_constexpr(
                            corr_chunk_regs // 2
                        ):
                            reg_base = reg_pair_idx * 2
                            scaled_pair = fmul2(
                                scale_pair,
                                (loaded[reg_base], loaded[reg_base + 1]),
                            )
                            scaled_chunk[reg_base] = scaled_pair[0]
                            scaled_chunk[reg_base + 1] = scaled_pair[1]
                        keeps_tcgen05_st(
                            cfg,
                            prims.make_tmem_ptr(chunk_addr, Float32),
                            scaled_chunk.data_ptr().load(
                                count=corr_chunk_regs, alignment=4
                            ),
                            offset=keeps_o_ldst_offset,
                        )
            # The chunks store to disjoint TMEM columns, so one wait retires
            # them all before the O stage returns to PV; it also keeps the
            # task's TMEM ordering when this warp issued no correction store.
            prims.tcgen05_wait(kind=prims.Tcgen05Wait.STORE)
            return

        # Preserve the straight-line Q32 and streamed D128/Q128 profiles.
        self.rescale_swaps_o_stage(
            tmem_row_base,
            o_base_col,
            o_stage_idx,
            old_max_arr,
            new_max_arr,
            skip_identity=(
                cfg.tile_size_q < 32
                or cfg.skips_unchanged_max_work
                or (cfg.tile_size_q >= 48 and cfg.headdim >= 256)
            ),
        )

    @producer_work
    @cute.jit
    def correction_tail_epilogue(
        self,
        stage_info: StageInfo,
        *,
        o_stage_idx: Int32,
        tail_o_stage_idx_0: Int32,
        tail_o_stage_idx_1: Int32,
        old_max_arr: cutlass.Array,
        new_max_arr: cutlass.Array,
        inst0_new_max_arr: cutlass.Array,
        inst0_sum_arr: cutlass.Array,
        inst1_new_max_arr: cutlass.Array,
        inst1_sum_arr: cutlass.Array,
    ) -> None:
        """Normalize the final O stages and publish the output tile."""
        self.correction_tail_epilogue_impl(
            stage_info,
            o_stage_idx=o_stage_idx,
            tail_o_stage_idx_0=tail_o_stage_idx_0,
            tail_o_stage_idx_1=tail_o_stage_idx_1,
            old_max_arr=old_max_arr,
            new_max_arr=new_max_arr,
            inst0_new_max_arr=inst0_new_max_arr,
            inst0_sum_arr=inst0_sum_arr,
            inst1_new_max_arr=inst1_new_max_arr,
            inst1_sum_arr=inst1_sum_arr,
        )

    @cute.jit
    def correction_tail_epilogue_impl(
        self,
        stage_info: StageInfo,
        *,
        o_stage_idx: Int32,
        tail_o_stage_idx_0: Int32,
        tail_o_stage_idx_1: Int32,
        old_max_arr: cutlass.Array,
        new_max_arr: cutlass.Array,
        inst0_new_max_arr: cutlass.Array,
        inst0_sum_arr: cutlass.Array,
        inst1_new_max_arr: cutlass.Array,
        inst1_sum_arr: cutlass.Array,
    ) -> None:
        """Normalize final O stages and store or publish the output tile."""
        _ = o_stage_idx
        _ = old_max_arr
        _ = new_max_arr
        cfg = self.cfg
        # ProdWork: consume final per-instruction softmax stats, normalize the
        # tail O stages, then route the tile to direct output or the active
        # split-KV reduction path.
        # Final per-instance stats are explicit correction-task loop-carried
        # values. Keeping them in the captured schedule avoids relying on
        # private resource attributes across a persistent work-tile loop.
        task_cache = get_task_cache(stage_info)
        tmem_row_base = task_cache[TASK_CACHE_TMEM_BASE_OFFSET]
        o_base_col = self.tmem_o_ref.alloc.offset
        warp_grp_thread_idx = task_cache[TASK_CACHE_WARP_GRP_THREAD_IDX]

        if cutlass.const_expr(not self.owns_final_epilogue()):
            return

        if cutlass.const_expr(cfg.use_keeps_mma_ab):
            # KeepsMmaAb finalization is owned by the last active K/V instance.
            # Earlier instances publish stats but do not write the final output.
            if cutlass.const_expr(
                (cfg.num_insts_kv == 1 and self.inst_id == 0)
                or (cfg.num_insts_kv != 1 and self.inst_id == 1)
            ):
                # Derive the per-lane output row/column ownership before
                # entering the common Keeps tail helper.
                output_f32_regs = cfg.keeps_output_f32_regs
                output_pair_regs = output_f32_regs // 2
                keeps_o_ldst_offset = cfg.headdim // 2
                lane_idx = task_cache[TASK_CACHE_LANE_IDX]
                row_idx = keeps_row_idx(cfg, warp_grp_thread_idx)
                col_base = keeps_col_base(cfg, lane_idx, cfg.headdim // 2)
                if cutlass.const_expr(cfg.tile_size_kv == 256):
                    self.kv_tile_256_tail_epilogue(
                        stage_info,
                        tail_o_stage_idx_0=tail_o_stage_idx_0,
                        tail_o_stage_idx_1=tail_o_stage_idx_1,
                        inst0_new_max_arr=inst0_new_max_arr,
                        inst0_sum_arr=inst0_sum_arr,
                        inst1_new_max_arr=inst1_new_max_arr,
                        inst1_sum_arr=inst1_sum_arr,
                        tmem_row_base=tmem_row_base,
                        o_base_col=o_base_col,
                        warp_grp_thread_idx=warp_grp_thread_idx,
                    )
                    return
                self.keeps_tail_epilogue(
                    stage_info,
                    tail_o_stage_idx_0=tail_o_stage_idx_0,
                    tail_o_stage_idx_1=tail_o_stage_idx_1,
                    inst0_new_max_arr=inst0_new_max_arr,
                    inst0_sum_arr=inst0_sum_arr,
                    inst1_new_max_arr=inst1_new_max_arr,
                    inst1_sum_arr=inst1_sum_arr,
                    tmem_row_base=tmem_row_base,
                    o_base_col=o_base_col,
                    output_pair_regs=output_pair_regs,
                    keeps_o_ldst_offset=keeps_o_ldst_offset,
                    row_idx=row_idx,
                    col_base=col_base,
                    warp_grp_thread_idx=warp_grp_thread_idx,
                )
            return

        if cutlass.const_expr(not self.owns_final_epilogue()):
            # Two-inst Swaps uses instance 1 for the final merge; one-inst
            # Swaps is finalized directly by its sole correction instance.
            return

        if cutlass.const_expr(cfg.tile_size_q >= 16):
            # Wide tile-Q Swaps path has multiple softmax scale groups and may
            # span several 64-column O chunks.
            q_repeats = max(cfg.tile_size_q // 8, 1)
            num_scale_groups = cfg.num_softmax_scale_groups
            output_pair_regs = cfg.num_fp16_output_regs
            output_f32_regs = output_pair_regs * 2
            num_o_chunks = cfg.swaps_output_head_dim // 64
            self.swaps_wide_tail_epilogue(
                stage_info,
                tail_o_stage_idx_0=tail_o_stage_idx_0,
                tail_o_stage_idx_1=tail_o_stage_idx_1,
                inst0_new_max_arr=inst0_new_max_arr,
                inst0_sum_arr=inst0_sum_arr,
                inst1_new_max_arr=inst1_new_max_arr,
                inst1_sum_arr=inst1_sum_arr,
                tmem_row_base=tmem_row_base,
                o_base_col=o_base_col,
                q_repeats=q_repeats,
                num_scale_groups=num_scale_groups,
                output_pair_regs=output_pair_regs,
                output_f32_regs=output_f32_regs,
                num_o_chunks=num_o_chunks,
            )
            return

        # Tile-Q=8 Swaps path has exactly two scale groups and a compact tail
        # helper specialized for that register layout.
        self.swaps_q8_tail_epilogue(
            stage_info,
            tail_o_stage_idx_0=tail_o_stage_idx_0,
            tail_o_stage_idx_1=tail_o_stage_idx_1,
            inst0_new_max_arr=inst0_new_max_arr,
            inst0_sum_arr=inst0_sum_arr,
            inst1_new_max_arr=inst1_new_max_arr,
            inst1_sum_arr=inst1_sum_arr,
            tmem_row_base=tmem_row_base,
            o_base_col=o_base_col,
        )
        return

    @cute.jit
    def create_function_variables(
        self, context: ResourceContext | None = None
    ) -> ResourceVars:
        """Bind epilogue SMEM buffers and initialize cluster reduction barriers."""
        alias_offset = self.resolve_o_smem_offset()
        o_stage_dtype_bytes = self.get_o_stage_dtype_bytes()
        if cutlass.const_expr(
            context is not None
            and context.smem_base is not None
            and (alias_offset is not None or self.alloc is not None)
        ):
            # SMEM O staging is addressed as int32 because both stmatrix output
            # and vectorized GMEM stores move packed 16-byte fragments.
            self.smem_base_o_i32 = cutlass.Array(
                context.smem_base.data_ptr()
                + (alias_offset if alias_offset is not None else self.alloc.offset),
                dtype=Int32,
                shape=(
                    self.cfg.tile_size_q
                    * self.cfg.swaps_output_staging_head_dim
                    * o_stage_dtype_bytes
                    // 4,
                ),
                addrspace=3,
            )
        if cutlass.const_expr(
            context is not None
            and context.smem_base is not None
            and self.sum_alloc is not None
        ):
            # Sum scratch combines the four correction warps' denominator
            # partials before normalization.
            self.sum_scratch = cutlass.Array(
                context.smem_base.data_ptr() + self.sum_alloc.offset,
                dtype=Float32,
                shape=(self.sum_alloc.size_bytes // 4,),
                addrspace=3,
            )
        if cutlass.const_expr(
            context is not None
            and context.smem_base is not None
            and self.gmem_reducer_rank_alloc is not None
        ):
            self.gmem_reducer_rank = cutlass.Array(
                context.smem_base.data_ptr() + self.gmem_reducer_rank_alloc.offset,
                dtype=Int32,
                shape=(1,),
                addrspace=3,
            )
        if cutlass.const_expr(
            context is not None
            and context.smem_base is not None
            and self.cluster_partial_o_alloc is not None
        ):
            # cluster distributed-SMEM partial-O staging, addressed as int32 because
            # peers deliver packed 16-byte fp16 fragments via prims.mapa.
            self.cluster_partial_o_i32 = cutlass.Array(
                context.smem_base.data_ptr() + self.cluster_partial_o_alloc.offset,
                dtype=Int32,
                shape=(self.cluster_partial_o_alloc.size_bytes // 4,),
                addrspace=3,
            )
        if cutlass.const_expr(
            context is not None
            and context.smem_base is not None
            and self.cluster_partial_stats_alloc is not None
        ):
            # cluster distributed-SMEM stats staging (float2 max/sum per owned row
            # and split).
            self.cluster_partial_stats = cutlass.Array(
                context.smem_base.data_ptr() + self.cluster_partial_stats_alloc.offset,
                dtype=Float32,
                shape=(self.cluster_partial_stats_alloc.size_bytes // 4,),
                addrspace=3,
            )
        if cutlass.const_expr(
            context is not None
            and context.smem_base is not None
            and self.cluster_mbarrier_alloc is not None
        ):
            # Per-owner transaction mbarrier, initialised once to expect the full
            # cross-split partial byte count before any peer async-stores into it
            # (the cluster_arrive/cluster_wait at kernel start makes it visible).
            self.cluster_mbarrier = cutlass.Array(
                context.smem_base.data_ptr() + self.cluster_mbarrier_alloc.offset,
                dtype=cutlass.Int64,
                shape=(1,),
                addrspace=3,
            )
            self.cluster_init_transaction_barrier(
                self.cluster_mbarrier.data_ptr(),
                self.cfg.cluster_transaction_bytes,
            )
        if cutlass.const_expr(
            context is not None
            and context.smem_base is not None
            and self.kv_tile_256_exchange_alloc is not None
        ):
            self.kv_tile_256_exchange = cutlass.Array(
                context.smem_base.data_ptr() + self.kv_tile_256_exchange_alloc.offset,
                dtype=Float32,
                shape=(self.kv_tile_256_exchange_entries(),),
                addrspace=3,
            )
        if cutlass.const_expr(
            context is not None
            and context.smem_base is not None
            and self.sage_v_scales_ref is not None
        ):
            self.sage_v_scales = self.sage_v_scales_ref.staged(context)
        return {}

    @cute.jit
    def final_row_weight(self, head_kv, batch, row, row_sum, row_max, writer):
        cfg = self.cfg
        weight = Float32(1.0)
        if cutlass.const_expr(cfg.use_attention_sinks or cfg.lse_mode != "none"):
            local_head = local_head_from_q_output_row(cfg, self.h_r, row)
            head_stride = attention_sink_head_stride(cfg, self.h_r)
            physical_row = q_physical_output_row_from_logical(
                cfg,
                self.h_r,
                self.num_heads_kv,
                batch,
                head_kv,
                row,
                self.q_token_offset,
            )
            # This compact-row check excludes tail queries. Direct scale-group
            # callers also mask CTA-local padding, which can alias the next tile.
            valid = q_logical_output_row_is_valid_for_seq(
                cfg, self.h_r, row, self.seq_len_q
            )
            mass_lse = Float32(-Float32.inf)
            if row_sum > Float32(0.0):
                mass_lse = self.scale_softmax_log2 * row_max + cute.math.log2(
                    row_sum, fastmath=True
                )
            weight = final_output_lse(
                cfg,
                self.attention_sinks_ptr,
                self.lse_ptr,
                mass_lse,
                physical_row,
                head_kv * head_stride + local_head,
                writer and valid,
            )
        return weight

    @cute.jit
    def fold_split_o_vec8(
        self,
        output_vals: cutlass.Array,
        sum_val: Float32,
        old_max_val: Float32,
        max_val: Float32,
        local_max: Float32,
        local_sum: Float32,
        loaded_partial_regs: cutlass.Array,
    ) -> tuple[cutlass.Array, Float32, Float32, Float32]:
        """Fold one split-KV partial into the online-softmax reducer state."""
        cfg = self.cfg
        new_max = cute.math.max(max_val, local_max, ftz=True)
        corr_scale0 = cute.math.exp2(
            self.scale_softmax_log2 * (old_max_val - new_max),
            fastmath=True,
        )
        corr_scale1 = cute.math.exp2(
            self.scale_softmax_log2 * (local_max - new_max),
            fastmath=True,
        )
        partial_vals = unpack_normalized_vec8(
            loaded_partial_regs,
            cfg.use_bf16_output and not cfg.use_fp8_output,
        )
        sum_val = sum_val * corr_scale0 + local_sum * corr_scale1
        for pair_idx in cutlass.range_constexpr(4):
            val_base = pair_idx * 2
            folded_pair = ffma2(
                (corr_scale1, corr_scale1),
                (partial_vals[val_base], partial_vals[val_base + 1]),
                fmul2(
                    (corr_scale0, corr_scale0),
                    (output_vals[val_base], output_vals[val_base + 1]),
                ),
            )
            output_vals[val_base] = folded_pair[0]
            output_vals[val_base + 1] = folded_pair[1]
        return output_vals, sum_val, new_max, new_max

    def get_o_stage_dtype_bytes(self) -> int:
        """Return the element width used by the final O staging buffer."""

        return (
            2
            if self.cfg.use_split_kv and self.cfg.use_fp8_output
            else self.cfg.o_dtype_bytes
        )

    def get_smem_requirements(self) -> list[SmemAllocation]:
        """Allocate correction SMEM scratch, staging, and cluster partial buffers."""
        if not self.owns_final_epilogue():
            return []
        o_stage_dtype_bytes = self.get_o_stage_dtype_bytes()
        needs_o_staging = not self.cfg.use_keeps_mma_ab and not self.can_alias_o_smem()
        if needs_o_staging and self.alloc is None:
            # O staging is only needed for the final correction/output path and
            # lives on inst1, which owns the final two-instance reduction.
            self.alloc = SmemAllocation(
                name=f"{self.name}",
                size_bytes=self.cfg.tile_size_q
                * self.cfg.swaps_output_staging_head_dim
                * o_stage_dtype_bytes,
                alignment=self.cfg.stensor_align,
            )
        sum_entries = self.cfg.correction_sum_scratch_entries
        if self.sum_alloc is None and sum_entries > 0:
            self.sum_alloc = SmemAllocation(
                name=f"{self.name}_sumScratch",
                size_bytes=sum_entries * 4,
                alignment=16,
            )
        if (
            self.cfg.use_split_kv
            and not self.cfg.use_separate_reduction_kernel
            and not self.cfg.supports_cluster_smem_reduction
            and self.gmem_reducer_rank_alloc is None
        ):
            self.gmem_reducer_rank_alloc = SmemAllocation(
                name=f"{self.name}_gmemReducerRank",
                size_bytes=4,
                alignment=4,
            )
        if self.cfg.supports_cluster_smem_reduction:
            # Owner-CTA distributed-SMEM staging for the cluster reducer: every
            # split's partial O (fp16) and stats (float2) for the rows this CTA
            # owns. Peers write into these via prims.mapa; the owner reads them
            # locally instead of round-tripping the partials through GMEM.
            max_partial_rows = self.cfg.cluster_max_runtime_partial_rows
            if self.cluster_partial_o_alloc is None:
                self.cluster_partial_o_alloc = SmemAllocation(
                    name=f"{self.name}_clusterPartialO",
                    size_bytes=max_partial_rows * self.cfg.headdim * 2,
                    alignment=16,
                )
            if self.cluster_partial_stats_alloc is None:
                self.cluster_partial_stats_alloc = SmemAllocation(
                    name=f"{self.name}_clusterPartialStats",
                    size_bytes=max_partial_rows * 2 * 4,
                    alignment=16,
                )
            if self.cluster_mbarrier_alloc is None:
                # One transaction mbarrier per owner CTA; peers async-store into
                # this CTA's partial buffers and signal it.
                self.cluster_mbarrier_alloc = SmemAllocation(
                    name=f"{self.name}_clusterTransactionBarrier",
                    size_bytes=8,
                    alignment=8,
                )
        if self.cfg.tile_size_kv == 256 and self.kv_tile_256_exchange_alloc is None:
            # Tail correction exchanges all lane-local stats, then D32
            # fragments one at a time (see ``kv_tile_256_tail_epilogue``).
            # The buffer is dedicated, so the shared KV ring keeps streaming
            # the next tile's routes while the tail runs.
            self.kv_tile_256_exchange_alloc = SmemAllocation(
                name=f"{self.name}_kvTile256Exchange",
                size_bytes=self.kv_tile_256_exchange_entries() * 4,
                alignment=16,
            )
        allocs = []
        if self.alloc is not None:
            allocs.append(self.alloc)
        if self.sum_alloc is not None:
            allocs.append(self.sum_alloc)
        if self.gmem_reducer_rank_alloc is not None:
            allocs.append(self.gmem_reducer_rank_alloc)
        if self.cluster_partial_o_alloc is not None:
            allocs.append(self.cluster_partial_o_alloc)
        if self.cluster_partial_stats_alloc is not None:
            allocs.append(self.cluster_partial_stats_alloc)
        if self.cluster_mbarrier_alloc is not None:
            allocs.append(self.cluster_mbarrier_alloc)
        if self.kv_tile_256_exchange_alloc is not None:
            allocs.append(self.kv_tile_256_exchange_alloc)
        return allocs

    def get_tmem_requirements(self) -> list[TmemAllocation]:
        """Correction consumes TMEM O but does not allocate new TMEM."""
        return []

    @cute.jit
    def gmem_partial_row_offset(
        self,
        logical_kv_idx: Int32,
        cta_idx_kv: Int32,
        row_idx: Int32,
    ) -> Int64:
        """Return a split/row workspace offset using 64-bit arithmetic."""

        split_stride = Int64(self.cfg.max_splits_kv)
        if cutlass.const_expr(self.partial_split_stride is not None):
            split_stride = Int64(self.partial_split_stride)
        return (Int64(logical_kv_idx) * split_stride + Int64(cta_idx_kv)) * Int64(
            self.h_r
        ) + Int64(row_idx)

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_epilogue_state(self, stage_info: StageInfo) -> None:
        """Preserve the correction init schedule slot after eager SMEM binding."""
        # ProdAuxWork: function variables are materialized before TaskManager.run()
        # so cluster mbarriers are visible before peer async stores. Keep this as
        # a captured-schedule placeholder for existing task structure.
        return

    def init_placeholder_state(self) -> None:
        """Create placeholder SMEM views for correction and split reduction."""
        o_stage_dtype_bytes = self.get_o_stage_dtype_bytes()
        o_entries = max(
            self.cfg.tile_size_q
            * self.cfg.swaps_output_staging_head_dim
            * o_stage_dtype_bytes
            // 4,
            1,
        )
        # Keeps reduces each row's denominator in registers (plus the q64
        # xor-16 lane pair) and never enters either Swaps scratch reducer.
        # Retain a one-element placeholder for construction-time tracing, but
        # do not reserve physical SMEM for it.
        sum_entries = max(self.cfg.correction_sum_scratch_entries, 1)
        cluster_o_entries = max(
            self.cfg.cluster_max_runtime_partial_rows * self.cfg.headdim * 2 // 4,
            1,
        )
        cluster_stats_entries = max(
            self.cfg.cluster_max_runtime_partial_rows * 2,
            1,
        )
        self.smem_base_o_i32 = placeholder_smem_array(Int32, o_entries)
        self.sum_scratch = placeholder_smem_array(Float32, sum_entries)
        self.gmem_reducer_rank = placeholder_smem_array(Int32, 1)
        self.cluster_partial_o_i32 = placeholder_smem_array(Int32, cluster_o_entries)
        self.cluster_partial_stats = placeholder_smem_array(
            Float32, cluster_stats_entries
        )
        self.cluster_mbarrier = placeholder_smem_array(cutlass.Int64, 1)
        self.kv_tile_256_exchange = placeholder_smem_array(
            Float32,
            self.kv_tile_256_exchange_entries(),
        )
        self.sage_v_scales = placeholder_smem_array(
            Float32,
            self.sage_v_scales_ref.entries if self.sage_v_scales_ref is not None else 1,
        )

    @cute.jit
    def keeps_tail_epilogue(
        self,
        stage_info: StageInfo,
        *,
        tail_o_stage_idx_0: Int32,
        tail_o_stage_idx_1: Int32,
        inst0_new_max_arr: cutlass.Array,
        inst0_sum_arr: cutlass.Array,
        inst1_new_max_arr: cutlass.Array,
        inst1_sum_arr: cutlass.Array,
        tmem_row_base: Int32,
        o_base_col: Constexpr[int],
        output_pair_regs: Constexpr[int],
        keeps_o_ldst_offset: Constexpr[int],
        row_idx: Int32,
        col_base: Int32,
        warp_grp_thread_idx: Int32,
    ) -> None:
        """Finish the KeepsMmaAb tail stage and optional split-KV reduction."""
        cfg = self.cfg
        # Tail stats are already final per-instance sums and maxima. Combine
        # inst0/inst1 first, then either publish split-KV partials or normalize
        # directly to the output tensor.
        inst0_sum_0 = inst0_sum_arr[0]
        inst0_new_max_0 = inst0_new_max_arr[0]
        inst1_sum_0 = inst1_sum_arr[0]
        inst1_new_max_0 = inst1_new_max_arr[0]

        if cutlass.const_expr(cfg.tile_size_q == 64):
            # The q64 16dp32bitx2 layout keeps the two 64-K half-row sums
            # separate throughout the online recurrence.  Pair them only at
            # finalization, after which both lanes use the same denominator
            # while continuing to own disjoint O-column halves.
            inst0_sum_0 += Float32(
                prims.shfl_sync(
                    thread_mask=0xFFFFFFFF,
                    val=inst0_sum_0,
                    offset=16,
                    mask_and_clamp=0x1F,
                    kind=prims.Shfl.BFLY,
                )
            )
            if cutlass.const_expr(cfg.num_insts_kv != 1):
                inst1_sum_0 += Float32(
                    prims.shfl_sync(
                        thread_mask=0xFFFFFFFF,
                        val=inst1_sum_0,
                        offset=16,
                        mask_and_clamp=0x1F,
                        kind=prims.Shfl.BFLY,
                    )
                )

        if cutlass.const_expr(
            cfg.use_fp8_pv
            and cfg.use_fp8_output
            and cfg.tile_size_q == 128
            and cfg.headdim == 128
            and cfg.num_insts_kv == 2
            and cfg.fixed_seqlen
            and cfg.max_seq_len_q == 1
            and cfg.has_static_dense_full_kv_tiles
        ):
            final_max_0 = cute.math.max(inst0_new_max_0, inst1_new_max_0, ftz=True)
            exp_scale0_0 = cute.math.exp2(
                self.scale_softmax_log2 * (inst0_new_max_0 - final_max_0),
                fastmath=True,
            )
            exp_scale1_0 = cute.math.exp2(
                self.scale_softmax_log2 * (inst1_new_max_0 - final_max_0),
                fastmath=True,
            )
            reduced_sum_0 = inst0_sum_0 * exp_scale0_0 + inst1_sum_0 * exp_scale1_0
        else:
            uses_inst0 = inst0_new_max_0 != neg_max_f32()
            uses_inst1 = False
            if cutlass.const_expr(cfg.num_insts_kv != 1):
                uses_inst1 = inst1_new_max_0 != neg_max_f32()
            final_max_0 = neg_max_f32()
            if uses_inst0:
                final_max_0 = inst0_new_max_0
            if uses_inst1:
                final_max_0 = cute.math.max(final_max_0, inst1_new_max_0, ftz=True)

            exp_scale0_0 = Float32(0.0)
            exp_scale1_0 = Float32(0.0)
            reduced_sum_0 = Float32(0.0)
            if uses_inst0:
                exp_scale0_0 = cute.math.exp2(
                    self.scale_softmax_log2 * (inst0_new_max_0 - final_max_0),
                    fastmath=True,
                )
                reduced_sum_0 += inst0_sum_0 * exp_scale0_0
            if uses_inst1:
                exp_scale1_0 = cute.math.exp2(
                    self.scale_softmax_log2 * (inst1_new_max_0 - final_max_0),
                    fastmath=True,
                )
                reduced_sum_0 += inst1_sum_0 * exp_scale1_0

        logical_h_k_idx, logical_b_idx = logical_head_batch(
            stage_info, self.h_k_idx, self.b_idx
        )
        logical_q_group_idx = resolve_logical_q_group_idx(
            cfg, stage_info, self.q_group_idx
        )
        # The physical MMA tile may end with structural padding. Scratch rows
        # omit that padding, so advance Q groups by the complete token/head rows
        # represented by the Q tensor map rather than by ``tile_size_q``.
        q_row_offset = q_tile_output_row_base(cfg, logical_q_group_idx)
        logical_output_row_idx = q_row_offset + row_idx
        valid_output_row = q_row_is_valid_for_seq(
            cfg,
            self.h_r,
            logical_q_group_idx,
            row_idx,
            self.seq_len_q,
        )
        if cutlass.const_expr(cfg.use_split_kv):
            logical_kv_idx = logical_b_idx * self.num_heads_kv + logical_h_k_idx
            splits_kv = self.runtime_splits_kv(stage_info)
            cta_idx_kv = logical_cta_kv_idx(cfg, stage_info)
            base_addr0 = tmem_row_base + Int32(
                o_base_col + tail_o_stage_idx_0 * cfg.tmem_o_stage_cols
            )
            base_addr1 = tmem_row_base + Int32(
                o_base_col + tail_o_stage_idx_1 * cfg.tmem_o_stage_cols
            )
            if cutlass.const_expr(cfg.num_insts_kv == 1):
                base_addr1 = base_addr0
            partial_dst_col_offset = col_base * Int32(2)
            partial_norm_scale = self.split_partial_scale(reduced_sum_0)
            # Retain the narrow fallback for low-level pointers whose base
            # does not satisfy the public workspace's 32-byte alignment.
            partial_misalignment = self.partial_o_ptr.toint() & Int64(31)
            store_sectors = valid_output_row & (partial_misalignment == Int64(0))
            store_halves = valid_output_row & (partial_misalignment != Int64(0))
            chunk_cols = min(16, output_pair_regs * 2)
            regs_o_chunk = cutlass.Array(
                Int32, chunk_cols // 2, space=cutlass.AddressSpace.rmem
            )
            partial_o_row_base = self.gmem_partial_row_offset(
                logical_kv_idx,
                cta_idx_kv,
                logical_output_row_idx,
            ) * Int64(cfg.headdim * 2)
            for store_idx in cutlass.range_constexpr(
                output_pair_regs * 2 // chunk_cols
            ):
                chunk_col = store_idx * chunk_cols
                # Load O0/O1 from the tail TMEM slots, combine with
                # max-correction scales, then store normalized 16-bit O for
                # standalone reduction or unnormalized O for fused reduction.
                o0_vals = keeps_o_tail_tcgen05_ld(
                    cfg,
                    prims.make_tmem_ptr(base_addr0 + Int32(chunk_col), Float32),
                    num=chunk_cols,
                    offset=keeps_o_ldst_offset,
                )
                if cutlass.const_expr(cfg.num_insts_kv != 1):
                    o1_vals = keeps_o_tail_tcgen05_ld(
                        cfg,
                        prims.make_tmem_ptr(base_addr1 + Int32(chunk_col), Float32),
                        num=chunk_cols,
                        offset=keeps_o_ldst_offset,
                    )
                prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                for chunk_idx in cutlass.range_constexpr(chunk_cols // 2):
                    reg_base = chunk_idx * 2
                    if cutlass.const_expr(cfg.num_insts_kv == 1):
                        partial_pair = fmul2(
                            (exp_scale0_0, exp_scale0_0),
                            (
                                o0_vals[reg_base],
                                o0_vals[reg_base + 1],
                            ),
                        )
                    else:
                        partial_pair = ffma2(
                            (exp_scale1_0, exp_scale1_0),
                            (o1_vals[reg_base], o1_vals[reg_base + 1]),
                            fmul2(
                                (exp_scale0_0, exp_scale0_0),
                                (
                                    o0_vals[reg_base],
                                    o0_vals[reg_base + 1],
                                ),
                            ),
                        )
                    if cutlass.const_expr(
                        cfg.use_separate_reduction_kernel or cfg.use_fp8_pv
                    ):
                        partial_pair = fmul2(
                            (partial_norm_scale, partial_norm_scale), partial_pair
                        )
                    if cutlass.const_expr(cfg.use_separate_reduction_kernel):
                        regs_o_chunk[chunk_idx] = self.pack_separate_partial_o_pair(
                            partial_pair[0], partial_pair[1]
                        )
                    elif cutlass.const_expr(cfg.use_bf16_output):
                        regs_o_chunk[chunk_idx] = pack_float2_to_bf16(
                            partial_pair[0], partial_pair[1]
                        )
                    else:
                        regs_o_chunk[chunk_idx] = pack_float2_to_fp16(
                            partial_pair[0], partial_pair[1]
                        )
                partial_o_dst = cutlass.inttoptr(
                    self.partial_o_ptr.toint()
                    + partial_o_row_base
                    + Int64(partial_dst_col_offset)
                    + Int64(store_idx * chunk_cols * 2),
                    mem_space=1,
                    dtype=Int32,
                )
                if cutlass.const_expr(chunk_cols == 16):
                    if store_sectors:
                        partial_o_dst.store(
                            regs_o_chunk.data_ptr().load(count=8, alignment=4),
                            alignment=32,
                        )
                    if store_halves:
                        self.store_16bit_output_chunks(
                            partial_o_dst, regs_o_chunk, chunk_cols
                        )
                else:
                    if valid_output_row:
                        self.store_16bit_output_chunks(
                            partial_o_dst, regs_o_chunk, chunk_cols
                        )

            if col_base == Int32(0) and valid_output_row:
                # One state record per output row accompanies all partial-O
                # vector chunks for that row.
                if cutlass.const_expr(cfg.use_separate_reduction_kernel):
                    stats_row = self.gmem_partial_row_offset(
                        logical_kv_idx,
                        cta_idx_kv,
                        logical_output_row_idx,
                    )
                    stats_ptr = cutlass.inttoptr(
                        self.partial_stats_ptr.toint() + stats_row * Int64(4),
                        mem_space=1,
                        dtype=Float32,
                    )
                    stats_ptr.store(
                        self.separate_partial_lse(final_max_0, reduced_sum_0),
                        alignment=4,
                    )
                else:
                    stats_row = self.gmem_partial_row_offset(
                        logical_kv_idx,
                        cta_idx_kv,
                        logical_output_row_idx,
                    )
                    stats_ptr = cutlass.inttoptr(
                        self.partial_stats_ptr.toint() + stats_row * Int64(2 * 4),
                        mem_space=1,
                        dtype=Float32,
                    )
                    stats_ptr.store(
                        cutlass.Vector.from_elements(
                            (final_max_0, reduced_sum_0), Float32
                        ),
                        alignment=8,
                    )

            if cutlass.const_expr(cfg.use_separate_reduction_kernel):
                # Separate reducer kernel will consume the partial O/stats
                # written above; this CTA has no in-kernel reduction work.
                return

            # In-kernel GMEM reducer: all split CTAs publish partials, then
            # synchronize before each owner CTA reduces its 2-KiB slice band.
            counter_q_groups = self.multi_cta_counter_q_groups(self.h_r)
            counter_group_idx = logical_kv_idx * counter_q_groups + logical_q_group_idx
            self.reduce_fused_gmem_partials(
                logical_h_k_idx,
                logical_b_idx,
                logical_kv_idx,
                q_row_offset,
                logical_q_group_idx,
                counter_group_idx,
                splits_kv,
                warp_grp_thread_idx,
            )
            return

        final_weight = self.final_row_weight(
            logical_h_k_idx,
            logical_b_idx,
            logical_output_row_idx,
            reduced_sum_0,
            final_max_0,
            col_base == Int32(0) and valid_output_row,
        )
        # Apply public bmm2_scale in the final direct-output normalization.
        # The split-KV branch above returns before reaching this point, so its
        # partial O remains unscaled for the selected reducer.
        norm_scale_0 = (
            self.output_scale * self.safe_norm_rcp(reduced_sum_0) * final_weight
        )
        # Direct-output path: fold attention sinks into the denominator, then
        # bake normalization and per-instance max correction into the O scales.
        final_scale0_0 = norm_scale_0 * exp_scale0_0
        final_scale1_0 = norm_scale_0 * exp_scale1_0

        base_addr0 = tmem_row_base + Int32(
            o_base_col + tail_o_stage_idx_0 * cfg.tmem_o_stage_cols
        )
        base_addr1 = tmem_row_base + Int32(
            o_base_col + tail_o_stage_idx_1 * cfg.tmem_o_stage_cols
        )
        if cutlass.const_expr(cfg.num_insts_kv == 1):
            base_addr1 = base_addr0
        physical_dst_row_idx = q_physical_output_row(
            cfg,
            self.h_r,
            self.num_heads_kv,
            logical_b_idx,
            logical_h_k_idx,
            logical_q_group_idx,
            row_idx,
            self.q_token_offset,
        )
        if cutlass.const_expr(cfg.quant_output is not None):
            # Each lane owns 32-column multiples of one row, so every scale
            # block is lane-local: load 32 columns from each tail O stage,
            # combine the instances, and quantize.
            assert 32 % cfg.quant_output.sf_vec_size == 0
            for store_idx in cutlass.range_constexpr(output_pair_regs * 2 // 32):
                chunk_col = store_idx * 32
                o0_vals = keeps_tcgen05_ld(
                    cfg,
                    prims.make_tmem_ptr(base_addr0 + Int32(chunk_col), Float32),
                    num=32,
                    offset=keeps_o_ldst_offset,
                )
                if cutlass.const_expr(cfg.num_insts_kv != 1):
                    o1_vals = keeps_tcgen05_ld(
                        cfg,
                        prims.make_tmem_ptr(base_addr1 + Int32(chunk_col), Float32),
                        num=32,
                        offset=keeps_o_ldst_offset,
                    )
                prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                final_vals = cutlass.Array(Float32, 32, space=cutlass.AddressSpace.rmem)
                for pair_idx in cutlass.range_constexpr(16):
                    reg_base = pair_idx * 2
                    if cutlass.const_expr(cfg.num_insts_kv == 1):
                        final_pair = fmul2(
                            (final_scale0_0, final_scale0_0),
                            (o0_vals[reg_base], o0_vals[reg_base + 1]),
                        )
                    else:
                        final_pair = ffma2(
                            (final_scale1_0, final_scale1_0),
                            (o1_vals[reg_base], o1_vals[reg_base + 1]),
                            fmul2(
                                (final_scale0_0, final_scale0_0),
                                (o0_vals[reg_base], o0_vals[reg_base + 1]),
                            ),
                        )
                    final_vals[reg_base] = final_pair[0]
                    final_vals[reg_base + 1] = final_pair[1]
                self.store_quant_columns(
                    final_vals,
                    None,
                    Int64(physical_dst_row_idx) * Int64(cfg.headdim)
                    + Int64(col_base + Int32(chunk_col)),
                    count=32,
                    store_ok=valid_output_row,
                )
            return
        dst_row_base = Int64(physical_dst_row_idx) * Int64(
            cfg.headdim * cfg.o_dtype_bytes
        )
        dst_col_offset = Int64(col_base) * Int64(cfg.o_dtype_bytes)
        if cutlass.const_expr(
            cfg.use_fp8_output and cfg.tile_size_q == 128 and cfg.headdim == 128
        ):
            regs_o_chunk = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.rmem)
            for store_idx in cutlass.range_constexpr(output_pair_regs // 8):
                chunk_col = store_idx * 16
                # FP8 output path: load a wider O chunk, apply final scales,
                # pack four values per register, and store directly to GMEM.
                o0_vals = keeps_o_tail_tcgen05_ld(
                    cfg,
                    prims.make_tmem_ptr(base_addr0 + Int32(chunk_col), Float32),
                    num=16,
                    offset=keeps_o_ldst_offset,
                )
                if cutlass.const_expr(cfg.num_insts_kv != 1):
                    o1_vals = keeps_o_tail_tcgen05_ld(
                        cfg,
                        prims.make_tmem_ptr(base_addr1 + Int32(chunk_col), Float32),
                        num=16,
                        offset=keeps_o_ldst_offset,
                    )
                prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
                for packed_idx in cutlass.range_constexpr(4):
                    reg_base = packed_idx * 4
                    if cutlass.const_expr(cfg.num_insts_kv == 1):
                        final_pair0 = fmul2(
                            (final_scale0_0, final_scale0_0),
                            (o0_vals[reg_base], o0_vals[reg_base + 1]),
                        )
                        final_pair1 = fmul2(
                            (final_scale0_0, final_scale0_0),
                            (
                                o0_vals[reg_base + 2],
                                o0_vals[reg_base + 3],
                            ),
                        )
                    else:
                        final_pair0 = ffma2(
                            (final_scale1_0, final_scale1_0),
                            (o1_vals[reg_base], o1_vals[reg_base + 1]),
                            fmul2(
                                (final_scale0_0, final_scale0_0),
                                (o0_vals[reg_base], o0_vals[reg_base + 1]),
                            ),
                        )
                        final_pair1 = ffma2(
                            (final_scale1_0, final_scale1_0),
                            (
                                o1_vals[reg_base + 2],
                                o1_vals[reg_base + 3],
                            ),
                            fmul2(
                                (final_scale0_0, final_scale0_0),
                                (
                                    o0_vals[reg_base + 2],
                                    o0_vals[reg_base + 3],
                                ),
                            ),
                        )
                    regs_o_chunk[packed_idx] = pack_float4_to_fp8_e4m3(
                        final_pair0[0],
                        final_pair0[1],
                        final_pair1[0],
                        final_pair1[1],
                    )
                dst_ptr = cutlass.inttoptr(
                    self.o_ptr.toint()
                    + dst_row_base
                    + dst_col_offset
                    + Int64(store_idx * 16),
                    mem_space=1,
                    dtype=Int32,
                )
                if valid_output_row:
                    dst_ptr.store(
                        regs_o_chunk.data_ptr().load(count=4, alignment=4),
                        alignment=16,
                    )
            return

        # Lanes store disjoint output rows, so every store instruction
        # touches one cache line per lane, and those line touches bound the
        # tail. A 16-bit output chunk is one 32-byte sector (16 columns):
        # whole-sector stores halve the touches of 16-byte stores, and plain
        # predicated stores (no branch) let the next chunk's TMEM loads issue
        # ahead of the current chunk's store. FP8 output keeps 8 columns.
        chunk_cols = 8 if cfg.use_fp8_output else 16
        assert (output_pair_regs * 2) % chunk_cols == 0
        # Row strides and lane column bases are multiples of 32 bytes, so
        # sector-wide stores are legal exactly when the output base is.
        o_misalignment = self.o_ptr.toint() & Int64(31)
        store_sectors = valid_output_row & (o_misalignment == Int64(0))
        store_halves = valid_output_row & (o_misalignment != Int64(0))
        regs_o_chunk = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.rmem)
        for store_idx in cutlass.range_constexpr(output_pair_regs * 2 // chunk_cols):
            chunk_col = store_idx * chunk_cols
            # FP16/BF16 or generic FP8 path: load one output chunk from each
            # tail O stage, combine the two instances, then pack to output type.
            o0_vals = keeps_o_tail_tcgen05_ld(
                cfg,
                prims.make_tmem_ptr(base_addr0 + Int32(chunk_col), Float32),
                num=chunk_cols,
                offset=keeps_o_ldst_offset,
            )
            if cutlass.const_expr(cfg.num_insts_kv != 1):
                o1_vals = keeps_o_tail_tcgen05_ld(
                    cfg,
                    prims.make_tmem_ptr(base_addr1 + Int32(chunk_col), Float32),
                    num=chunk_cols,
                    offset=keeps_o_ldst_offset,
                )
            prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
            if cutlass.const_expr(cfg.use_fp8_output):
                for packed_idx in cutlass.range_constexpr(2):
                    reg_base = packed_idx * 4
                    if cutlass.const_expr(cfg.num_insts_kv == 1):
                        final_pair0 = fmul2(
                            (final_scale0_0, final_scale0_0),
                            (o0_vals[reg_base], o0_vals[reg_base + 1]),
                        )
                        final_pair1 = fmul2(
                            (final_scale0_0, final_scale0_0),
                            (
                                o0_vals[reg_base + 2],
                                o0_vals[reg_base + 3],
                            ),
                        )
                    else:
                        final_pair0 = ffma2(
                            (final_scale1_0, final_scale1_0),
                            (o1_vals[reg_base], o1_vals[reg_base + 1]),
                            fmul2(
                                (final_scale0_0, final_scale0_0),
                                (o0_vals[reg_base], o0_vals[reg_base + 1]),
                            ),
                        )
                        final_pair1 = ffma2(
                            (final_scale1_0, final_scale1_0),
                            (
                                o1_vals[reg_base + 2],
                                o1_vals[reg_base + 3],
                            ),
                            fmul2(
                                (final_scale0_0, final_scale0_0),
                                (
                                    o0_vals[reg_base + 2],
                                    o0_vals[reg_base + 3],
                                ),
                            ),
                        )
                    regs_o_chunk[packed_idx] = pack_float4_to_fp8_e4m3(
                        final_pair0[0],
                        final_pair0[1],
                        final_pair1[0],
                        final_pair1[1],
                    )
            else:
                final_vals = cutlass.Array(
                    Float32, chunk_cols, space=cutlass.AddressSpace.rmem
                )
                for chunk_idx in cutlass.range_constexpr(chunk_cols // 2):
                    reg_base = chunk_idx * 2
                    if cutlass.const_expr(cfg.num_insts_kv == 1):
                        final_pair = fmul2(
                            (final_scale0_0, final_scale0_0),
                            (o0_vals[reg_base], o0_vals[reg_base + 1]),
                        )
                    else:
                        final_pair = ffma2(
                            (final_scale1_0, final_scale1_0),
                            (o1_vals[reg_base], o1_vals[reg_base + 1]),
                            fmul2(
                                (final_scale0_0, final_scale0_0),
                                (o0_vals[reg_base], o0_vals[reg_base + 1]),
                            ),
                        )
                    final_vals[reg_base] = final_pair[0]
                    final_vals[reg_base + 1] = final_pair[1]
                # The per-instance scales above already normalized the row.
                self.apply_sage_channel_scales(
                    final_vals,
                    None,
                    first_col=col_base + Int32(chunk_col),
                    count=chunk_cols,
                    row_has_mass=reduced_sum_0 > Float32(0.0),
                )
                regs_o_chunk = self.pack_final_o_regs(final_vals, None, chunk_cols)
            dst_ptr = cutlass.inttoptr(
                self.o_ptr.toint()
                + dst_row_base
                + dst_col_offset
                + Int64(chunk_col * cfg.o_dtype_bytes),
                mem_space=1,
                dtype=Int32,
            )
            if cutlass.const_expr(cfg.use_fp8_output):
                if valid_output_row:
                    dst_ptr.store(
                        regs_o_chunk.data_ptr().load(count=2, alignment=4),
                        alignment=8,
                    )
            else:
                if store_sectors:
                    dst_ptr.store(
                        regs_o_chunk.data_ptr().load(count=8, alignment=4),
                        alignment=32,
                    )
                if store_halves:
                    self.store_16bit_output_chunks(dst_ptr, regs_o_chunk, chunk_cols)
        return

    def kv_tile_256_exchange_entries(self) -> int:
        """Return the KV256 exchange floats.

        Every lane owns four stats slots, then one padded D32 fragment slot per
        logical output row (the row-owner exchange) or per lane (the
        column-owner exchange of the byte-wide tail).
        """
        fragment_slots = (
            KV_TILE_256_CORRECTION_THREADS
            if self.cfg.splits_kv_tile_256_tail_columns
            else KV_TILE_256_LOGICAL_OUTPUT_ROWS
        )
        return (
            KV_TILE_256_CORRECTION_THREADS * KV_TILE_256_STATS_PER_THREAD
            + fragment_slots * KV_TILE_256_EXCHANGE_FRAGMENT_STRIDE
        )

    @cute.jit
    def kv_tile_256_merge_owned_columns(
        self,
        *,
        exchange: cutlass.Array,
        exchange_idx: Int32,
        base_addr0: Int32,
        base_addr1: Int32,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        logical_kv_idx: Int32,
        cta_idx_kv: Int32,
        logical_q_group_idx: Int32,
        q_row_offset: Int32,
        weight00: Float32,
        weight10: Float32,
        denominator: Float32,
        global_max: Float32,
    ) -> None:
        """Merge and store the 64 output columns each lane owns, one D32 at a time.

        Lanes below 64 own columns [0, 64) of their logical row, lanes 64..127
        own [64, 128); the peer lane (index xor 64) holds the other spatial
        partial of the row. Each round a lane publishes the temporal
        combination of the D32 its peer owns, combines its own D32 from TMEM,
        adds the peer's published fragment and stores the direct or split-KV
        output.
        """
        cfg = self.cfg
        output_exchange_base = Int32(
            KV_TILE_256_CORRECTION_THREADS * KV_TILE_256_STATS_PER_THREAD
        )
        # Lane bit 6 selects the spatial half and, since the logical row count
        # equals headdim / 2, is also the first column of the lane's half.
        half_cols = cfg.headdim // 2
        assert half_cols == KV_TILE_256_LOGICAL_OUTPUT_ROWS
        exchange_row_idx = exchange_idx & Int32(KV_TILE_256_LOGICAL_OUTPUT_ROWS - 1)
        peer_idx = exchange_idx ^ Int32(KV_TILE_256_LOGICAL_OUTPUT_ROWS)
        owned_col_base = exchange_idx & Int32(half_cols)
        peer_col_base = owned_col_base ^ Int32(half_cols)
        own_slot = output_exchange_base + exchange_idx * Int32(
            KV_TILE_256_EXCHANGE_FRAGMENT_STRIDE
        )
        peer_slot = output_exchange_base + peer_idx * Int32(
            KV_TILE_256_EXCHANGE_FRAGMENT_STRIDE
        )
        logical_output_row_idx = q_row_offset + exchange_row_idx
        valid_output_row, row_base, row_scale = self.kv_tile_256_output_row_state(
            resolves=cutlass.Boolean(True),
            lse_writer=owned_col_base == Int32(0),
            logical_h_k_idx=logical_h_k_idx,
            logical_b_idx=logical_b_idx,
            logical_kv_idx=logical_kv_idx,
            cta_idx_kv=cta_idx_kv,
            logical_q_group_idx=logical_q_group_idx,
            exchange_row_idx=exchange_row_idx,
            logical_output_row_idx=logical_output_row_idx,
            denominator=denominator,
            global_max=global_max,
        )
        # Row strides are multiples of 32 bytes for D128, so sector-wide
        # stores are legal exactly when the output base pointer is.
        o_is_32b_aligned = (self.o_ptr.toint() & Int64(31)) == Int64(0)

        # A rolled loop keeps one copy of the round body in the instruction
        # stream, so it does not compete with the softmax warps' rolled
        # fragment loops for instruction fetch.
        for round_idx in cutlass.range(cfg.headdim // 64, unroll=1):
            fragment_offset = Int32(round_idx) * Int32(32)
            published_vals = self.kv_tile_256_temporal_fragment(
                base_addr0=base_addr0,
                base_addr1=base_addr1,
                fragment_col=peer_col_base + fragment_offset,
                weight00=weight00,
                weight10=weight10,
            )
            (exchange.data_ptr() + own_slot).store(published_vals, alignment=16)
            own_vals = self.kv_tile_256_temporal_fragment(
                base_addr0=base_addr0,
                base_addr1=base_addr1,
                fragment_col=owned_col_base + fragment_offset,
                weight00=weight00,
                weight10=weight10,
            )
            # Every lane's published fragment becomes visible to its peer.
            prims.barrier_cta_sync(
                self.store_barrier_id,
                thread_count=cfg.correction_barrier_threads,
            )
            peer_vals = (exchange.data_ptr() + peer_slot).load(count=32, alignment=16)
            if cutlass.const_expr(not cfg.use_split_kv):
                self.store_kv_tile_256_direct_fragment(
                    own_vals,
                    peer_vals,
                    fragment_col=owned_col_base + fragment_offset,
                    dst_row_base=row_base,
                    norm_scale=row_scale,
                    row_has_mass=denominator > Float32(0.0),
                    valid_output_row=valid_output_row,
                    o_is_32b_aligned=o_is_32b_aligned,
                )
            else:
                self.store_kv_tile_256_partial_fragment(
                    own_vals,
                    peer_vals,
                    fragment_col=owned_col_base + fragment_offset,
                    partial_row_base=row_base,
                    partial_scale=row_scale,
                    valid_output_row=valid_output_row,
                )
            # Every lane finishes reading before the next round's publish or
            # the next work tile's stats exchange reuses the exchange.
            prims.barrier_cta_sync(
                self.store_barrier_id,
                thread_count=cfg.correction_barrier_threads,
            )

        if cutlass.const_expr(cfg.use_split_kv):
            # One stats record per logical row: the lower spatial half writes it.
            if valid_output_row and exchange_idx < Int32(
                KV_TILE_256_LOGICAL_OUTPUT_ROWS
            ):
                self.store_kv_tile_256_partial_stats(
                    logical_kv_idx,
                    cta_idx_kv,
                    logical_output_row_idx,
                    global_max,
                    denominator,
                )

    @cute.jit
    def kv_tile_256_merge_spatial_output(
        self,
        *,
        exchange: cutlass.Array,
        exchange_idx: Int32,
        base_addr0: Int32,
        base_addr1: Int32,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        logical_kv_idx: Int32,
        cta_idx_kv: Int32,
        logical_q_group_idx: Int32,
        q_row_offset: Int32,
        weight00: Float32,
        weight10: Float32,
        denominator: Float32,
        global_max: Float32,
    ) -> None:
        """Merge KV256 spatial halves one D32 fragment at a time.

        All four correction warps compute their temporal partial before each
        barrier. Upper lanes publish their D32 fragment while lower lanes keep
        the matching D32 in registers, then consume the peer and write either
        the direct or split-KV ABI. This preserves the 64-row exchange without
        serializing the complete D128 upper and lower halves.
        """
        cfg = self.cfg
        output_exchange_base = Int32(
            KV_TILE_256_CORRECTION_THREADS * KV_TILE_256_STATS_PER_THREAD
        )
        output_lane = exchange_idx < Int32(KV_TILE_256_LOGICAL_OUTPUT_ROWS)
        exchange_row_idx = exchange_idx & Int32(KV_TILE_256_LOGICAL_OUTPUT_ROWS - 1)
        output_exchange_row_base = output_exchange_base + exchange_row_idx * Int32(
            KV_TILE_256_EXCHANGE_FRAGMENT_STRIDE
        )
        logical_output_row_idx = q_row_offset + exchange_row_idx
        valid_output_row, row_base, row_scale = self.kv_tile_256_output_row_state(
            resolves=output_lane,
            lse_writer=output_lane,
            logical_h_k_idx=logical_h_k_idx,
            logical_b_idx=logical_b_idx,
            logical_kv_idx=logical_kv_idx,
            cta_idx_kv=cta_idx_kv,
            logical_q_group_idx=logical_q_group_idx,
            exchange_row_idx=exchange_row_idx,
            logical_output_row_idx=logical_output_row_idx,
            denominator=denominator,
            global_max=global_max,
        )
        # Row strides are multiples of 32 bytes for D128, so sector-wide
        # stores are legal exactly when the output base pointer is.
        o_is_32b_aligned = (self.o_ptr.toint() & Int64(31)) == Int64(0)

        for fragment in cutlass.range_constexpr(cfg.headdim // 32):
            fragment_col = fragment * 32
            own_vals = self.kv_tile_256_temporal_fragment(
                base_addr0=base_addr0,
                base_addr1=base_addr1,
                fragment_col=fragment_col,
                weight00=weight00,
                weight10=weight10,
            )
            if cutlass.const_expr(fragment != 0):
                # The single fragment buffer is reused: lower lanes must have
                # consumed the previous peer fragment before it is overwritten.
                prims.barrier_cta_sync(
                    self.store_barrier_id,
                    thread_count=cfg.correction_barrier_threads,
                )
            if exchange_idx >= Int32(KV_TILE_256_LOGICAL_OUTPUT_ROWS):
                (exchange.data_ptr() + output_exchange_row_base).store(
                    own_vals, alignment=16
                )

            # Lower lanes keep ``own_vals`` live across the barrier. Once every
            # lane arrives, upper lanes may prepare the next fragment while
            # lower lanes consume the current peer fragment.
            prims.barrier_cta_sync(
                self.store_barrier_id,
                thread_count=cfg.correction_barrier_threads,
            )

            if output_lane:
                peer_vals = (exchange.data_ptr() + output_exchange_row_base).load(
                    count=32, alignment=16
                )
                if cutlass.const_expr(not cfg.use_split_kv):
                    self.store_kv_tile_256_direct_fragment(
                        own_vals,
                        peer_vals,
                        fragment_col=fragment_col,
                        dst_row_base=row_base,
                        norm_scale=row_scale,
                        row_has_mass=denominator > Float32(0.0),
                        valid_output_row=valid_output_row,
                        o_is_32b_aligned=o_is_32b_aligned,
                    )
                else:
                    self.store_kv_tile_256_partial_fragment(
                        own_vals,
                        peer_vals,
                        fragment_col=fragment_col,
                        partial_row_base=row_base,
                        partial_scale=row_scale,
                        valid_output_row=valid_output_row,
                    )

        if cutlass.const_expr(cfg.use_split_kv):
            if valid_output_row:
                self.store_kv_tile_256_partial_stats(
                    logical_kv_idx,
                    cta_idx_kv,
                    logical_output_row_idx,
                    global_max,
                    denominator,
                )

    @cute.jit
    def kv_tile_256_output_row_state(
        self,
        *,
        resolves: cutlass.Boolean,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        logical_kv_idx: Int32,
        cta_idx_kv: Int32,
        logical_q_group_idx: Int32,
        exchange_row_idx: Int32,
        logical_output_row_idx: Int32,
        denominator: Float32,
        global_max: Float32,
        lse_writer: cutlass.Boolean,
    ) -> tuple[cutlass.Boolean, Int64, Float32]:
        """Return ``(valid_output_row, row_base, row_scale)`` of a lane's output row.

        Lanes outside ``resolves`` return the defaults. A split-KV row gets its
        partial row byte offset and the partial scale, a direct row its
        destination byte offset and the normalization scale.
        """
        cfg = self.cfg
        valid_output_row = cutlass.Boolean(False)
        row_base = Int64(0)
        row_scale = Float32(1.0)
        if resolves:
            valid_output_row = q_row_is_valid_for_seq(
                cfg,
                self.h_r,
                logical_q_group_idx,
                exchange_row_idx,
                self.seq_len_q,
            )
            if cutlass.const_expr(cfg.use_split_kv):
                row_scale = self.split_partial_scale(denominator)
                row_base = self.gmem_partial_row_offset(
                    logical_kv_idx,
                    cta_idx_kv,
                    logical_output_row_idx,
                ) * Int64(cfg.headdim * 2)
            else:
                row_base, row_scale = self.softmax_output_row_state(
                    logical_h_k_idx,
                    logical_b_idx,
                    logical_output_row_idx,
                    denominator,
                    global_max,
                    lse_writer=lse_writer and valid_output_row,
                )
        return valid_output_row, row_base, row_scale

    @cute.jit
    def kv_tile_256_tail_epilogue(
        self,
        stage_info: StageInfo,
        *,
        tail_o_stage_idx_0: Int32,
        tail_o_stage_idx_1: Int32,
        inst0_new_max_arr: cutlass.Array,
        inst0_sum_arr: cutlass.Array,
        inst1_new_max_arr: cutlass.Array,
        inst1_sum_arr: cutlass.Array,
        tmem_row_base: Int32,
        o_base_col: Constexpr[int],
        warp_grp_thread_idx: Int32,
    ) -> None:
        """Merge KV256's two temporal and two spatial output partials.

        The standard decode schedule still owns the two temporal instances.
        KV256 adds one physical spatial split per instance. Correction exchanges
        their stats, then merges the halves through its dedicated SMEM exchange
        one D32 fragment at a time into the logical Q64xD128 output. With
        16-bit K/V the upper lanes publish and the lower lanes store whole
        rows (row-owner mode); with byte-wide K/V every lane stores its own 64
        columns (column-owner mode, ``cfg.splits_kv_tile_256_tail_columns``).
        """
        cfg = self.cfg
        assert cfg.headdim == 128
        exchange = self.kv_tile_256_exchange

        exchange_idx = warp_grp_thread_idx
        peer_idx = exchange_idx ^ Int32(KV_TILE_256_LOGICAL_OUTPUT_ROWS)
        stats_base = exchange_idx * Int32(KV_TILE_256_STATS_PER_THREAD)
        exchange[stats_base] = inst0_new_max_arr[0]
        exchange[stats_base + Int32(1)] = inst0_sum_arr[0]
        exchange[stats_base + Int32(2)] = inst1_new_max_arr[0]
        exchange[stats_base + Int32(3)] = inst1_sum_arr[0]
        prims.barrier_cta_sync(
            self.store_barrier_id,
            thread_count=cfg.correction_barrier_threads,
        )

        peer_stats_base = peer_idx * Int32(KV_TILE_256_STATS_PER_THREAD)
        max00 = inst0_new_max_arr[0]
        sum00 = inst0_sum_arr[0]
        max10 = inst1_new_max_arr[0]
        sum10 = inst1_sum_arr[0]
        max01 = Float32(exchange[peer_stats_base])
        sum01 = Float32(exchange[peer_stats_base + Int32(1)])
        max11 = Float32(exchange[peer_stats_base + Int32(2)])
        sum11 = Float32(exchange[peer_stats_base + Int32(3)])

        uses00 = max00 != neg_max_f32()
        uses10 = max10 != neg_max_f32()
        uses01 = max01 != neg_max_f32()
        uses11 = max11 != neg_max_f32()
        global_max = neg_max_f32()
        if uses00:
            global_max = max00
        if uses10:
            global_max = cute.math.max(global_max, max10, ftz=True)
        if uses01:
            global_max = cute.math.max(global_max, max01, ftz=True)
        if uses11:
            global_max = cute.math.max(global_max, max11, ftz=True)

        weight00 = Float32(0.0)
        weight10 = Float32(0.0)
        weight01 = Float32(0.0)
        weight11 = Float32(0.0)
        if uses00:
            weight00 = cute.math.exp2(
                self.scale_softmax_log2 * (max00 - global_max),
                fastmath=True,
            )
        if uses10:
            weight10 = cute.math.exp2(
                self.scale_softmax_log2 * (max10 - global_max),
                fastmath=True,
            )
        if uses01:
            weight01 = cute.math.exp2(
                self.scale_softmax_log2 * (max01 - global_max),
                fastmath=True,
            )
        if uses11:
            weight11 = cute.math.exp2(
                self.scale_softmax_log2 * (max11 - global_max),
                fastmath=True,
            )
        # Sum in one fixed order per row (lower spatial half first), so both
        # column-owner lanes of a row get a bitwise-identical denominator.
        own_terms = ((uses00, sum00, weight00), (uses10, sum10, weight10))
        peer_terms = ((uses01, sum01, weight01), (uses11, sum11, weight11))
        own_first = cutlass.Boolean(True)
        if cutlass.const_expr(cfg.splits_kv_tile_256_tail_columns):
            own_first = exchange_idx < Int32(KV_TILE_256_LOGICAL_OUTPUT_ROWS)
        denominator = Float32(0.0)
        if own_first:
            denominator = masked_weighted_sum(own_terms + peer_terms)
        else:
            denominator = masked_weighted_sum(peer_terms + own_terms)

        base_addr0 = tmem_row_base + Int32(
            o_base_col + tail_o_stage_idx_0 * cfg.tmem_o_stage_cols
        )
        base_addr1 = tmem_row_base + Int32(
            o_base_col + tail_o_stage_idx_1 * cfg.tmem_o_stage_cols
        )
        logical_h_k_idx, logical_b_idx = logical_head_batch(
            stage_info, self.h_k_idx, self.b_idx
        )
        logical_q_group_idx = resolve_logical_q_group_idx(
            cfg, stage_info, self.q_group_idx
        )
        q_row_offset = q_tile_output_row_base(cfg, logical_q_group_idx)
        logical_kv_idx = logical_b_idx * self.num_heads_kv + logical_h_k_idx
        splits_kv = Int32(1)
        cta_idx_kv = Int32(0)
        if cutlass.const_expr(cfg.use_split_kv):
            splits_kv = self.runtime_splits_kv(stage_info)
            cta_idx_kv = logical_cta_kv_idx(cfg, stage_info)

        merge_spatial_halves = (
            self.kv_tile_256_merge_owned_columns
            if cfg.splits_kv_tile_256_tail_columns
            else self.kv_tile_256_merge_spatial_output
        )
        merge_spatial_halves(
            exchange=exchange,
            exchange_idx=exchange_idx,
            base_addr0=base_addr0,
            base_addr1=base_addr1,
            logical_h_k_idx=logical_h_k_idx,
            logical_b_idx=logical_b_idx,
            logical_kv_idx=logical_kv_idx,
            cta_idx_kv=cta_idx_kv,
            logical_q_group_idx=logical_q_group_idx,
            q_row_offset=q_row_offset,
            weight00=weight00,
            weight10=weight10,
            denominator=denominator,
            global_max=global_max,
        )

        if cutlass.const_expr(
            cfg.use_split_kv and not cfg.use_separate_reduction_kernel
        ):
            # Every correction lane joins the generic fused-GMEM completion
            # protocol after every logical row's partial has been published.
            counter_q_groups = self.multi_cta_counter_q_groups(self.h_r)
            counter_group_idx = logical_kv_idx * counter_q_groups + logical_q_group_idx
            self.reduce_fused_gmem_partials(
                logical_h_k_idx,
                logical_b_idx,
                logical_kv_idx,
                q_row_offset,
                logical_q_group_idx,
                counter_group_idx,
                splits_kv,
                warp_grp_thread_idx,
            )

        if cutlass.const_expr(not cfg.splits_kv_tile_256_tail_columns):
            # The next persistent work tile may reuse this exchange allocation.
            # The column-owner tail closed its last round with this barrier.
            prims.barrier_cta_sync(
                self.store_barrier_id,
                thread_count=cfg.correction_barrier_threads,
            )

    @cute.jit
    def kv_tile_256_temporal_fragment(
        self,
        *,
        base_addr0: Int32,
        base_addr1: Int32,
        fragment_col: Int32,
        weight00: Float32,
        weight10: Float32,
    ):
        """Load one D32 fragment and combine active temporal stages."""
        cfg = self.cfg
        o0_vals = keeps_tcgen05_ld(
            cfg,
            prims.make_tmem_ptr(base_addr0 + Int32(fragment_col), Float32),
            num=32,
            offset=cfg.headdim // 2,
        )
        o1_vals = keeps_tcgen05_ld(
            cfg,
            prims.make_tmem_ptr(base_addr1 + Int32(fragment_col), Float32),
            num=32,
            offset=cfg.headdim // 2,
        )
        prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
        combined: tuple = ()
        for elem in cutlass.range_constexpr(0, 32, 2):
            combined += ffma2(
                (weight10, weight10),
                (o1_vals[elem], o1_vals[elem + 1]),
                fmul2(
                    (weight00, weight00),
                    (o0_vals[elem], o0_vals[elem + 1]),
                ),
            )
        return cutlass.Vector.from_elements(combined, Float32)

    @cute.jit
    def merge_kv_tile_256_peer_fragment(
        self,
        own_vals: cutlass.Array,
        peer_vals,
        first_col: Constexpr[int],
        count: Constexpr[int],
    ) -> cutlass.Array:
        """Add the peer spatial half to ``count`` own columns from ``first_col``."""
        merged_vals = cutlass.Array(
            Float32,
            count,
            space=cutlass.AddressSpace.rmem,
        )
        for elem in cutlass.range_constexpr(0, count, 2):
            value_idx = first_col + elem
            merged = fadd2(
                (own_vals[value_idx], own_vals[value_idx + 1]),
                (
                    Float32(peer_vals[value_idx]),
                    Float32(peer_vals[value_idx + 1]),
                ),
            )
            merged_vals[elem] = merged[0]
            merged_vals[elem + 1] = merged[1]
        return merged_vals

    @cute.jit
    def multi_cta_counter_q_groups(self, h_r: Int32) -> Int32:
        """Index counters by the launch Q bound, independent of partial-O capacity."""
        cfg = self.cfg
        seq_len_q = self.max_q_len if not cfg.fixed_seqlen else Int32(cfg.max_seq_len_q)
        if cutlass.const_expr(cfg.groups_tokens_heads_q):
            return Int32((seq_len_q + cfg.q_tokens_per_cta - 1) // cfg.q_tokens_per_cta)
        if cutlass.const_expr(
            cfg.is_multi_token_q
            and not cfg.groups_tokens_heads_q
            and cfg.heads_q_per_kv != 0
        ):
            return Int32(
                ((cfg.heads_q_per_kv + cfg.tile_size_q - 1) // cfg.tile_size_q)
                * seq_len_q
            )
        return (h_r + Int32(cfg.tile_size_q - 1)) // Int32(cfg.tile_size_q)

    @cute.jit
    def online_softmax_correction_scale(
        self,
        old_max: Float32,
        new_max: Float32,
    ) -> tuple[Float32, cutlass.Boolean]:
        """Return the exact max-change scale and whether it is identity."""
        scale_is_identity = old_max == new_max
        scale = Float32(1.0)
        if not scale_is_identity:
            scale = cute.math.exp2(
                self.scale_softmax_log2 * (old_max - new_max),
                fastmath=True,
            )
        return scale, scale_is_identity

    def owns_final_epilogue(self) -> bool:
        """Whether this correction instance owns final normalization/output."""
        return (self.cfg.num_insts_kv == 1 and self.inst_id == 0) or (
            self.cfg.num_insts_kv != 1 and self.inst_id == 1
        )

    @cute.jit
    def pack_final_o_regs(
        self,
        output_vals: cutlass.Array,
        norm_scale: Float32 | None,
        count: Constexpr[int],
    ) -> cutlass.Array:
        """Scale ``count`` output columns and pack them as 16-bit pairs."""
        cfg = self.cfg
        final_regs = cutlass.Array(Int32, count // 2, space=cutlass.AddressSpace.rmem)
        for reg_idx in cutlass.range_constexpr(count // 2):
            pair = (output_vals[reg_idx * 2], output_vals[reg_idx * 2 + 1])
            if cutlass.const_expr(norm_scale is not None):
                pair = fmul2((norm_scale, norm_scale), pair)
            if cutlass.const_expr(cfg.use_bf16_output):
                final_regs[reg_idx] = pack_float2_to_bf16(pair[0], pair[1])
            else:
                final_regs[reg_idx] = pack_float2_to_fp16(pair[0], pair[1])
        return final_regs

    @cute.jit
    def pack_fp8_output_quads(
        self,
        output_vals: cutlass.Array,
        norm_scale: Float32 | None,
        first_col: Constexpr[int],
    ) -> cutlass.Array:
        """Scale eight output columns from ``first_col`` into two FP8 registers."""
        final_pairs = cutlass.Array(Float32, 8, space=cutlass.AddressSpace.rmem)
        for pair_idx in cutlass.range_constexpr(4):
            val_base = pair_idx * 2
            pair = (
                output_vals[first_col + val_base],
                output_vals[first_col + val_base + 1],
            )
            if cutlass.const_expr(norm_scale is not None):
                pair = fmul2((norm_scale, norm_scale), pair)
            final_pairs[val_base] = pair[0]
            final_pairs[val_base + 1] = pair[1]
        fp8_regs = cutlass.Array(Int32, 2, space=cutlass.AddressSpace.rmem)
        fp8_regs[0] = pack_float4_to_fp8_e4m3(
            final_pairs[0], final_pairs[1], final_pairs[2], final_pairs[3]
        )
        fp8_regs[1] = pack_float4_to_fp8_e4m3(
            final_pairs[4], final_pairs[5], final_pairs[6], final_pairs[7]
        )
        return fp8_regs

    @cute.jit
    def pack_separate_partial_o_pair(self, val0: Float32, val1: Float32) -> Int32:
        """Pack normalized separate partial O in the selected 16-bit type."""

        if cutlass.const_expr(self.cfg.use_bf16_separate_partial_o):
            return pack_float2_to_bf16(val0, val1)
        return pack_float2_to_fp16(val0, val1)

    @cute.jit
    def publish_and_reduce_cluster_swaps_partials(
        self,
        regs_partial_o: cutlass.Array,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        logical_kv_idx: Int32,
        q_row_offset: Int32,
        logical_q_group_idx: Int32,
        cta_idx_kv: Int32,
        splits_kv: Int32,
        warp_grp_thread_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        final_max: cutlass.Array,
        reduced_sum: cutlass.Array,
        *,
        output_pair_regs: Constexpr[int],
        num_copy_segments: Constexpr[int],
        num_scale_groups: Constexpr[int],
    ) -> None:
        """Select full-prefix or contracted cluster publication and reduction."""
        cfg = self.cfg
        if cutlass.const_expr(self.static_full_split_prefix):
            self.publish_and_reduce_cluster_swaps_partials_impl(
                regs_partial_o,
                logical_h_k_idx,
                logical_b_idx,
                logical_kv_idx,
                q_row_offset,
                logical_q_group_idx,
                cta_idx_kv,
                Int32(cfg.splits_kv),
                warp_grp_thread_idx,
                warp_idx,
                lane_idx,
                final_max,
                reduced_sum,
                output_pair_regs=output_pair_regs,
                num_copy_segments=num_copy_segments,
                num_scale_groups=num_scale_groups,
                full_prefix=True,
            )
            return
        # Runtime pruning produces one prefix for the complete physical
        # cluster. Every correction lane and every active rank takes the same
        # branch before any distributed-SMEM address or mbarrier operation.
        if splits_kv == Int32(cfg.splits_kv):
            self.publish_and_reduce_cluster_swaps_partials_impl(
                regs_partial_o,
                logical_h_k_idx,
                logical_b_idx,
                logical_kv_idx,
                q_row_offset,
                logical_q_group_idx,
                cta_idx_kv,
                Int32(cfg.splits_kv),
                warp_grp_thread_idx,
                warp_idx,
                lane_idx,
                final_max,
                reduced_sum,
                output_pair_regs=output_pair_regs,
                num_copy_segments=num_copy_segments,
                num_scale_groups=num_scale_groups,
                full_prefix=True,
            )
        else:
            self.publish_and_reduce_cluster_swaps_partials_impl(
                regs_partial_o,
                logical_h_k_idx,
                logical_b_idx,
                logical_kv_idx,
                q_row_offset,
                logical_q_group_idx,
                cta_idx_kv,
                splits_kv,
                warp_grp_thread_idx,
                warp_idx,
                lane_idx,
                final_max,
                reduced_sum,
                output_pair_regs=output_pair_regs,
                num_copy_segments=num_copy_segments,
                num_scale_groups=num_scale_groups,
                full_prefix=False,
            )

    @cute.jit
    def publish_and_reduce_cluster_swaps_partials_impl(
        self,
        regs_partial_o: cutlass.Array,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        logical_kv_idx: Int32,
        q_row_offset: Int32,
        logical_q_group_idx: Int32,
        cta_idx_kv: Int32,
        splits_kv: Int32,
        warp_grp_thread_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        final_max: cutlass.Array,
        reduced_sum: cutlass.Array,
        *,
        output_pair_regs: Constexpr[int],
        num_copy_segments: Constexpr[int],
        num_scale_groups: Constexpr[int],
        full_prefix: Constexpr[bool],
    ) -> None:
        """Publish and reduce one static or contracted cluster split prefix."""
        cfg = self.cfg
        publication_splits_kv = splits_kv
        if cutlass.const_expr(full_prefix):
            publication_splits_kv = Int32(cfg.splits_kv)
        self.stage_and_copy_swaps_partial_o(
            cfg,
            regs_partial_o,
            logical_kv_idx,
            cta_idx_kv,
            publication_splits_kv,
            q_row_offset,
            logical_q_group_idx,
            warp_grp_thread_idx,
            warp_idx,
            lane_idx,
            output_pair_regs=output_pair_regs,
            num_copy_segments=num_copy_segments,
            enable_cluster=True,
            full_prefix=full_prefix,
        )
        self.store_split_stats_from_scale_arrays(
            cfg,
            logical_kv_idx,
            cta_idx_kv,
            publication_splits_kv,
            q_row_offset,
            logical_q_group_idx,
            warp_idx,
            lane_idx,
            final_max,
            reduced_sum,
            num_scale_groups=num_scale_groups,
            enable_cluster=True,
            full_prefix=full_prefix,
        )
        self.reduce_cluster_partials_impl(
            logical_h_k_idx,
            logical_b_idx,
            q_row_offset,
            logical_q_group_idx,
            cta_idx_kv,
            publication_splits_kv,
            warp_grp_thread_idx,
            full_prefix=full_prefix,
        )

    @cute.jit
    def reduce_and_store_gmem_split_o_vec8(
        self,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        logical_kv_idx: Int32,
        splits_kv: Int32,
        reduce_row_idx: Int32,
        reduce_col_idx: Int32,
        valid_reduce_row,
        *,
        full_prefix: Constexpr[bool],
    ) -> None:
        """Reduce one GMEM split-KV O fragment and write the final output."""
        cfg = self.cfg
        reduction_splits_kv = splits_kv
        if cutlass.const_expr(full_prefix):
            reduction_splits_kv = Int32(cfg.splits_kv)
        output_vals = self.zero_o_vec8()
        sum_val = Float32(0.0)
        old_max_val = neg_max_f32()
        max_val = neg_max_f32()
        partial_max = cutlass.Array(Float32, 4, space=cutlass.AddressSpace.rmem)
        partial_sum = cutlass.Array(Float32, 4, space=cutlass.AddressSpace.rmem)
        partial_regs = cutlass.Array(Int32, 16, space=cutlass.AddressSpace.rmem)
        for split_base_i in cutlass.range(
            0, reduction_splits_kv, 4, unroll_full=full_prefix
        ):
            split_base = Int32(split_base_i)
            # Load up to four split partials first. Keeping the stats and O
            # loads grouped lets the fold loop below operate on registers only.
            for jj in cutlass.range_constexpr(4):
                if cutlass.const_expr(full_prefix):
                    split_idx = Int32(split_base_i + jj)
                    valid_split_idx = split_idx < Int32(cfg.splits_kv)
                else:
                    split_idx = split_base + Int32(jj)
                    valid_split_idx = split_idx < reduction_splits_kv
                    if cutlass.const_expr(cfg.max_splits_kv % 4 != 0):
                        split_idx = cute.math.min(
                            split_idx, reduction_splits_kv - Int32(1)
                        )
                if valid_split_idx and valid_reduce_row:
                    workspace_row = self.gmem_partial_row_offset(
                        logical_kv_idx,
                        split_idx,
                        reduce_row_idx,
                    )
                    stats_offset = workspace_row * Int64(2 * 4)
                    stats_src = cutlass.inttoptr(
                        self.partial_stats_ptr.toint() + stats_offset,
                        mem_space=1,
                        dtype=Float32,
                    )
                    stats_pair = stats_src.load(count=2, alignment=8)
                    partial_max[jj] = stats_pair[0]
                    partial_sum[jj] = stats_pair[1]
                    partial_o_offset = workspace_row * Int64(cfg.headdim * 2) + Int64(
                        reduce_col_idx
                    ) * Int64(2)
                    partial_o_src = cutlass.inttoptr(
                        self.partial_o_ptr.toint() + partial_o_offset,
                        mem_space=1,
                        dtype=Int32,
                    )
                    loaded_partial_regs = partial_o_src.load(count=4, alignment=16)
                    for reg_idx in cutlass.range_constexpr(4):
                        partial_regs[jj * 4 + reg_idx] = loaded_partial_regs[reg_idx]

            # Fold the loaded partials with the online log-sum-exp recurrence:
            # update max/sum and rescale the accumulated O vector each time a
            # split contributes a larger max.
            for jj in cutlass.range_constexpr(4):
                valid_split_for_apply = split_base + Int32(jj) < reduction_splits_kv
                if cutlass.const_expr(full_prefix):
                    valid_split_for_apply = split_base + Int32(jj) < Int32(
                        cfg.splits_kv
                    )
                if valid_split_for_apply and valid_reduce_row:
                    regs_base = jj * 4
                    loaded_partial_regs = cutlass.Vector.from_elements(
                        (
                            partial_regs[regs_base],
                            partial_regs[regs_base + 1],
                            partial_regs[regs_base + 2],
                            partial_regs[regs_base + 3],
                        ),
                        Int32,
                    )
                    output_vals, sum_val, old_max_val, max_val = self.fold_split_o_vec8(
                        output_vals,
                        sum_val,
                        old_max_val,
                        max_val,
                        partial_max[jj],
                        partial_sum[jj],
                        loaded_partial_regs,
                    )

        # A quantized output's scale block spans adjacent lanes: every lane
        # takes its block maximum before the row predicate (``group_amax``).
        quant_raw_amax = None
        if cutlass.const_expr(cfg.quant_output is not None):
            quant_raw_amax = fragment_block_amax(output_vals, 8, cfg.quant_output)
        if valid_reduce_row:
            self.store_softmax_normalized_o_vec8(
                logical_h_k_idx,
                logical_b_idx,
                reduce_row_idx,
                reduce_col_idx,
                output_vals,
                sum_val,
                max_val,
                quant_raw_amax=quant_raw_amax,
            )

    @cute.jit
    def reduce_cluster_partial_segment(
        self,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        q_row_offset: Int32,
        logical_q_group_idx: Int32,
        cta_idx_kv: Int32,
        splits_kv: Int32,
        warp_grp_thread_idx: Int32,
        rows_per_cta: Int32,
        segment_idx: Int32,
        *,
        full_prefix: Constexpr[bool],
    ) -> None:
        """Reduce one correction-warpgroup slice from cluster partial SMEM."""
        cfg = self.cfg
        reduction_splits_kv = splits_kv
        if cutlass.const_expr(full_prefix):
            reduction_splits_kv = Int32(cfg.splits_kv)
        row_bytes = Int32(cfg.headdim * 2)
        reduce_base_offset = (
            warp_grp_thread_idx * Int32(16)
            + cta_idx_kv * rows_per_cta * row_bytes
            + Int32(segment_idx * cfg.split_reduction_slice_bytes)
        )
        reduce_row_idx = reduce_base_offset // row_bytes
        reduce_col_idx = (reduce_base_offset % row_bytes) >> Int32(1)
        valid_reduce_row = self.cluster_reduction_row_is_owned(
            cta_idx_kv, reduce_row_idx, reduction_splits_kv
        ) and q_row_is_valid_for_seq(
            cfg,
            self.h_r,
            logical_q_group_idx,
            reduce_row_idx,
            self.seq_len_q,
        )
        local_row_idx = self.cluster_reduction_local_row(
            reduce_row_idx, reduction_splits_kv
        )
        output_vals = self.zero_o_vec8()
        sum_val = Float32(0.0)
        old_max_val = neg_max_f32()
        max_val = neg_max_f32()
        partial_max = cutlass.Array(Float32, 4, space=cutlass.AddressSpace.rmem)
        partial_sum = cutlass.Array(Float32, 4, space=cutlass.AddressSpace.rmem)
        partial_regs = cutlass.Array(Int32, 16, space=cutlass.AddressSpace.rmem)
        for split_base_i in cutlass.range_constexpr(0, cfg.max_splits_kv, 4):
            split_base = Int32(split_base_i)
            # Load up to four split partials first. The full-prefix
            # specialization resolves every slot predicate at compile time;
            # contracted prefixes retain the runtime bound and safe clamp.
            for jj in cutlass.range_constexpr(4):
                if cutlass.const_expr(full_prefix):
                    split_idx = Int32(split_base_i + jj)
                    valid_split_idx = cutlass.const_expr(
                        split_base_i + jj < cfg.splits_kv
                    )
                else:
                    split_idx = split_base + Int32(jj)
                    valid_split_idx = split_idx < splits_kv
                    if cutlass.const_expr(cfg.max_splits_kv % 4 != 0):
                        split_idx = cute.math.min(split_idx, splits_kv - Int32(1))
                if valid_split_idx and valid_reduce_row:
                    partial_row_idx = self.cluster_partial_row_idx(
                        split_idx, local_row_idx, reduction_splits_kv
                    )
                    stats_pair = (
                        self.cluster_partial_stats.subview(
                            self.cluster_partial_stats_offset(partial_row_idx)
                        )
                        .data_ptr()
                        .load(count=2, alignment=8)
                    )
                    partial_max[jj] = stats_pair[0]
                    partial_sum[jj] = stats_pair[1]
                    loaded_partial_regs = (
                        self.cluster_partial_o_i32.subview(
                            self.cluster_partial_o_i32_offset(
                                partial_row_idx,
                                reduce_col_idx << Int32(1),
                            )
                        )
                        .data_ptr()
                        .load(count=4, alignment=16)
                    )
                    for reg_idx in cutlass.range_constexpr(4):
                        partial_regs[jj * 4 + reg_idx] = loaded_partial_regs[reg_idx]

            # Preserve online-softmax arithmetic order after grouped loads.
            for jj in cutlass.range_constexpr(4):
                valid_split_for_apply = split_base + Int32(jj) < splits_kv
                if cutlass.const_expr(full_prefix):
                    valid_split_for_apply = cutlass.const_expr(
                        split_base_i + jj < cfg.splits_kv
                    )
                if valid_split_for_apply and valid_reduce_row:
                    regs_base = jj * 4
                    loaded_partial_regs = cutlass.Vector.from_elements(
                        (
                            partial_regs[regs_base],
                            partial_regs[regs_base + 1],
                            partial_regs[regs_base + 2],
                            partial_regs[regs_base + 3],
                        ),
                        Int32,
                    )
                    output_vals, sum_val, old_max_val, max_val = self.fold_split_o_vec8(
                        output_vals,
                        sum_val,
                        old_max_val,
                        max_val,
                        partial_max[jj],
                        partial_sum[jj],
                        loaded_partial_regs,
                    )
        # A quantized output's scale block spans adjacent lanes: every lane
        # takes its block maximum before the row predicate (``group_amax``).
        quant_raw_amax = None
        if cutlass.const_expr(cfg.quant_output is not None):
            quant_raw_amax = fragment_block_amax(output_vals, 8, cfg.quant_output)
        if valid_reduce_row:
            self.store_softmax_normalized_o_vec8(
                logical_h_k_idx,
                logical_b_idx,
                q_row_offset + reduce_row_idx,
                reduce_col_idx,
                output_vals,
                sum_val,
                max_val,
                quant_raw_amax=quant_raw_amax,
            )

    @cute.jit
    def reduce_cluster_partials_impl(
        self,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        q_row_offset: Int32,
        logical_q_group_idx: Int32,
        cta_idx_kv: Int32,
        splits_kv: Int32,
        warp_grp_thread_idx: Int32,
        *,
        full_prefix: Constexpr[bool],
    ) -> None:
        """Wait for cluster publication and run static or contracted geometry."""
        cfg = self.cfg
        reduction_splits_kv = splits_kv
        if cutlass.const_expr(full_prefix):
            reduction_splits_kv = Int32(cfg.splits_kv)
        # Split CTAs always publish their partials, but only CTAs with a
        # physical output-row band participate in the owner-side wait and
        # reduction. Ownership is allocated in correction-warpgroup slices,
        # so structurally empty ranks never wait on an unused local barrier.
        if cta_idx_kv < Int32(cfg.cluster_reduction_num_owner_ctas):
            self.cluster_complete_inactive_row_bytes(
                self.cluster_mbarrier.data_ptr(),
                cta_idx_kv,
                reduction_splits_kv,
                logical_q_group_idx,
                warp_grp_thread_idx,
            )
            self.cluster_wait_transaction_barrier(
                self.cluster_mbarrier.data_ptr(),
                warp_grp_thread_idx,
                self.store_barrier_id,
                cfg.correction_barrier_threads,
            )
            if cutlass.const_expr(full_prefix):
                rows_per_cta = Int32(cfg.cluster_reduction_rows_per_cta)
                for segment_idx in cutlass.range_constexpr(
                    cfg.split_reduction_slices_per_cta
                ):
                    self.reduce_cluster_partial_segment(
                        logical_h_k_idx,
                        logical_b_idx,
                        q_row_offset,
                        logical_q_group_idx,
                        cta_idx_kv,
                        reduction_splits_kv,
                        warp_grp_thread_idx,
                        rows_per_cta,
                        Int32(segment_idx),
                        full_prefix=True,
                    )
            else:
                rows_per_cta = self.cluster_reduction_rows_per_cta(reduction_splits_kv)
                runtime_segments = rows_per_cta // Int32(
                    cfg.split_reduction_rows_per_slice
                )
                for segment_idx in cutlass.range(runtime_segments, unroll=1):
                    self.reduce_cluster_partial_segment(
                        logical_h_k_idx,
                        logical_b_idx,
                        q_row_offset,
                        logical_q_group_idx,
                        cta_idx_kv,
                        reduction_splits_kv,
                        warp_grp_thread_idx,
                        rows_per_cta,
                        segment_idx,
                        full_prefix=False,
                    )

    @cute.jit
    def reduce_fused_gmem_partial_segment(
        self,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        logical_kv_idx: Int32,
        q_row_offset: Int32,
        logical_q_group_idx: Int32,
        reducer_cta_idx: Int32,
        splits_kv: Int32,
        warp_grp_thread_idx: Int32,
        rows_per_reducer: Int32,
        segment_idx: Int32,
        *,
        full_prefix: Constexpr[bool],
    ) -> None:
        """Reduce one correction-warpgroup slice from fused GMEM partials."""
        cfg = self.cfg
        partial_row_bytes = Int32(cfg.headdim * 2)
        reduce_base_offset = warp_grp_thread_idx * Int32(16) + Int32(
            segment_idx * cfg.split_reduction_slice_bytes
        )
        reduce_tile_row_idx = reduce_base_offset // partial_row_bytes
        reduce_local_row_idx = reducer_cta_idx * rows_per_reducer + reduce_tile_row_idx
        reduce_output_row_idx = q_row_offset + reduce_local_row_idx
        reduce_col_idx = (reduce_base_offset % partial_row_bytes) >> Int32(1)
        valid_reduce_row = (
            reduce_tile_row_idx < rows_per_reducer
            and q_row_is_valid_for_seq(
                cfg,
                self.h_r,
                logical_q_group_idx,
                reduce_local_row_idx,
                self.seq_len_q,
            )
        )
        self.reduce_and_store_gmem_split_o_vec8(
            logical_h_k_idx,
            logical_b_idx,
            logical_kv_idx,
            splits_kv,
            reduce_output_row_idx,
            reduce_col_idx,
            valid_reduce_row,
            full_prefix=full_prefix,
        )

    @cute.jit
    def reduce_fused_gmem_partials(
        self,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        logical_kv_idx: Int32,
        q_row_offset: Int32,
        logical_q_group_idx: Int32,
        counter_group_idx: Int32,
        splits_kv: Int32,
        warp_grp_thread_idx: Int32,
    ) -> None:
        """Select the full-prefix or contracted fused-GMEM reducer."""
        cfg = self.cfg
        if cutlass.const_expr(self.static_full_split_prefix):
            self.reduce_fused_gmem_partials_impl(
                logical_h_k_idx,
                logical_b_idx,
                logical_kv_idx,
                q_row_offset,
                logical_q_group_idx,
                counter_group_idx,
                Int32(cfg.splits_kv),
                warp_grp_thread_idx,
                full_prefix=True,
            )
            return
        # The producer prefix is CTA-uniform. The full path therefore keeps
        # every correction-barrier participant on the same static schedule.
        if splits_kv == Int32(cfg.splits_kv):
            self.reduce_fused_gmem_partials_impl(
                logical_h_k_idx,
                logical_b_idx,
                logical_kv_idx,
                q_row_offset,
                logical_q_group_idx,
                counter_group_idx,
                Int32(cfg.splits_kv),
                warp_grp_thread_idx,
                full_prefix=True,
            )
        else:
            self.reduce_fused_gmem_partials_impl(
                logical_h_k_idx,
                logical_b_idx,
                logical_kv_idx,
                q_row_offset,
                logical_q_group_idx,
                counter_group_idx,
                splits_kv,
                warp_grp_thread_idx,
                full_prefix=False,
            )

    @cute.jit
    def reduce_fused_gmem_partials_impl(
        self,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        logical_kv_idx: Int32,
        q_row_offset: Int32,
        logical_q_group_idx: Int32,
        counter_group_idx: Int32,
        splits_kv: Int32,
        warp_grp_thread_idx: Int32,
        *,
        full_prefix: Constexpr[bool],
    ) -> None:
        """Elect fused-GMEM owners and run static or contracted geometry."""
        cfg = self.cfg
        reduction_splits_kv = splits_kv
        if cutlass.const_expr(full_prefix):
            reduction_splits_kv = Int32(cfg.splits_kv)
        reducer_cta_idx = self.sync_gmem_split_reducers(
            counter_group_idx,
            reduction_splits_kv,
            warp_grp_thread_idx,
        )

        if reducer_cta_idx < Int32(cfg.cluster_reduction_num_owner_ctas):
            if cutlass.const_expr(full_prefix):
                rows_per_reducer = Int32(cfg.cluster_reduction_rows_per_cta)
                for segment_idx in cutlass.range_constexpr(
                    cfg.split_reduction_slices_per_cta
                ):
                    self.reduce_fused_gmem_partial_segment(
                        logical_h_k_idx,
                        logical_b_idx,
                        logical_kv_idx,
                        q_row_offset,
                        logical_q_group_idx,
                        reducer_cta_idx,
                        reduction_splits_kv,
                        warp_grp_thread_idx,
                        rows_per_reducer,
                        Int32(segment_idx),
                        full_prefix=True,
                    )
            else:
                rows_per_reducer = self.split_reduction_rows_per_cta(
                    Int32(cfg.tile_size_q), reduction_splits_kv
                )
                runtime_segments = rows_per_reducer // Int32(
                    cfg.split_reduction_rows_per_slice
                )
                for segment_idx in cutlass.range(runtime_segments, unroll=1):
                    self.reduce_fused_gmem_partial_segment(
                        logical_h_k_idx,
                        logical_b_idx,
                        logical_kv_idx,
                        q_row_offset,
                        logical_q_group_idx,
                        reducer_cta_idx,
                        reduction_splits_kv,
                        warp_grp_thread_idx,
                        rows_per_reducer,
                        segment_idx,
                        full_prefix=False,
                    )

    @cute.jit
    def rescale_swaps_o_stage(
        self,
        tmem_row_base: Int32,
        o_base_col: Constexpr[int],
        o_stage_idx: Int32,
        old_max_arr: cutlass.Array,
        new_max_arr: cutlass.Array,
        *,
        skip_identity: Constexpr[bool],
    ) -> None:
        """Prepare scales only after the optional exact identity vote, then rescale O."""
        cfg = self.cfg
        skip_correction = cutlass.Boolean(False)
        if cutlass.const_expr(skip_identity):
            lane_identity = cutlass.Boolean(True)
            for i in cutlass.range_constexpr(cfg.num_softmax_scale_groups):
                lane_identity = lane_identity & (old_max_arr[i] == new_max_arr[i])
            skip_correction = self.warp_can_skip_o_correction(lane_identity)
        if not skip_correction:
            scales = cutlass.Array(
                Float32, cfg.num_softmax_scale_groups, space=cutlass.AddressSpace.rmem
            )
            # Wide profiles prepare scales straight-line after the warp vote;
            # narrow profiles retain their per-row neutral-scale guards.
            for i in cutlass.range_constexpr(0, cfg.num_softmax_scale_groups, 2):
                diff = fadd2(
                    (old_max_arr[i], old_max_arr[i + 1]),
                    (-new_max_arr[i], -new_max_arr[i + 1]),
                )
                scaled = fmul2((self.scale_softmax_log2, self.scale_softmax_log2), diff)
                scale0 = Float32(1.0)
                scale1 = Float32(1.0)
                if (
                    cutlass.const_expr(
                        not skip_identity or cfg.skips_unchanged_max_work
                    )
                    or old_max_arr[i] != new_max_arr[i]
                ):
                    scale0 = cute.math.exp2(scaled[0], fastmath=True)
                if (
                    cutlass.const_expr(
                        not skip_identity or cfg.skips_unchanged_max_work
                    )
                    or old_max_arr[i + 1] != new_max_arr[i + 1]
                ):
                    scale1 = cute.math.exp2(scaled[1], fastmath=True)
                scales[i] = scale0
                scales[i + 1] = scale1
            self.swaps_rescale_o_stage_in_tmem(
                self.swaps_o_stage_base_addr(tmem_row_base, o_base_col, o_stage_idx),
                scales,
                q_repeats=max(cfg.tile_size_q // 8, 1),
                num_o_chunks=cfg.swaps_output_head_dim // 64,
                output_f32_regs=cfg.num_fp16_output_regs * 2,
            )
        else:
            # The O-stage handoff retains its TMEM ordering even without stores.
            prims.tcgen05_wait(kind=prims.Tcgen05Wait.STORE)

    def resolve_o_smem_offset(self) -> int | None:
        """Return the aliased SmemP offset used for final O staging, if valid."""
        # Non-persistent kernels can reuse the two contiguous SmemP allocations
        # as final O staging. Persistent kernels allocate separate O staging to
        # avoid overlap with the next work tile's P producer.
        if not self.can_alias_o_smem():
            return None
        if self.smem_p0_ref is None or self.smem_p1_ref is None:
            return None
        p0_alloc = getattr(self.smem_p0_ref, "alloc", None)
        p1_alloc = getattr(self.smem_p1_ref, "alloc", None)
        if p0_alloc is None or p1_alloc is None:
            return None
        lo_alloc, hi_alloc = (p0_alloc, p1_alloc)
        if hi_alloc.offset < lo_alloc.offset:
            lo_alloc, hi_alloc = hi_alloc, lo_alloc
        if hi_alloc.offset != lo_alloc.offset + lo_alloc.size_bytes:
            raise ValueError(
                "TmemCorrResource expected contiguous SmemP allocations for O aliasing"
            )
        return lo_alloc.offset

    @cute.jit
    def restore_permuted_v_rows(
        self, o_vals: cutlass.Array, num_regs: Constexpr[int]
    ) -> None:
        """Undo the in-place NVFP4 V^T row order (interleaved or packed payload).

        The V transform writes head-dim row 2l to lane l and 2l+1 to lane l+8
        of every 16-lane block (one LDSM byte holds both rows), and PV keeps
        that order in O. Thread t's first register pair is lane t/4 and its
        second pair lane t/4+8, so natural rows t/4 and t/4+8 come from the
        threads holding lanes (t/4)/2 and 4+(t/4)/2, at pair (t/4)&1. Runs
        once per output tile, not per K/V tile.
        """
        _ = self
        lane = cute.arch.lane_idx()
        row = lane >> Int32(2)
        src0 = ((row >> Int32(1)) << Int32(2)) + (lane & Int32(3))
        src1 = src0 + Int32(16)
        odd = (row & Int32(1)) == Int32(1)
        for group in cutlass.range_constexpr(num_regs // 4):
            for col in cutlass.range_constexpr(2):
                first = o_vals[group * 4 + col]
                second = o_vals[group * 4 + 2 + col]
                a_first = cute.arch.shuffle_sync(first, src0)
                a_second = cute.arch.shuffle_sync(second, src0)
                b_first = cute.arch.shuffle_sync(first, src1)
                b_second = cute.arch.shuffle_sync(second, src1)
                o_vals[group * 4 + col] = cutlass.select_(odd, a_second, a_first)
                o_vals[group * 4 + 2 + col] = cutlass.select_(odd, b_second, b_first)

    @cute.jit
    def runtime_splits_kv(self, stage_info: StageInfo) -> Int32:
        """Return the useful producer/reducer fanout for this logical tile."""
        cfg = self.cfg
        if cutlass.const_expr(self.static_full_split_prefix):
            return Int32(cfg.splits_kv)
        # Nonpersistent split-KV launches already derived this cluster-uniform
        # prefix at kernel entry to prune the physical CTA suffix. Reuse that
        # value in correction instead of loading seq_lens and repeating the
        # integer partition in every correction lane.
        if cutlass.const_expr(self.active_splits_kv is not None):
            return self.active_splits_kv
        seq_len_kv = load_runtime_seq_len_kv(
            self.seqlens_kv,
            self.max_seq_len_kv,
            stage_info,
            self.h_k_idx,
            self.b_idx,
        )
        logical_q_group_idx = resolve_logical_q_group_idx(
            cfg, stage_info, self.q_group_idx
        )
        return runtime_execution_splits_kv(
            cfg,
            seq_len_kv,
            self.seq_len_q,
            q_group_token_base(cfg, logical_q_group_idx),
            requested_splits=get_task_cache(stage_info)[10]
            if cfg.runtime_split_kv
            else None,
        )

    @cute.jit
    def safe_norm_rcp(self, sum_val: Float32) -> Float32:
        """Clamp the softmax denominator before approximate reciprocal."""
        _ = self
        return cute.math.rcp(
            cute.math.max(sum_val, Float32(1.0e-12), ftz=True), approx=True
        )

    @cute.jit
    def separate_partial_lse(self, max_val: Float32, sum_val: Float32) -> Float32:
        """Convert one local max/sum pair to the shared log2-LSE contract."""

        lse_val = Float32(-Float32.inf)
        if sum_val > Float32(0.0):
            lse_val = self.scale_softmax_log2 * max_val + cute.math.log2(
                sum_val, fastmath=True
            )
        return lse_val

    @cute.jit
    def separate_partial_norm_scale(self, sum_val: Float32) -> Float32:
        """Return the public output-domain scale for normalized partial O."""

        # FlashInfer exposes bmm2_scale for every output dtype. Fold it into
        # every normalized partial so the shared reducer only merges states.
        return self.output_scale * self.safe_norm_rcp(sum_val)

    @cute.jit
    def softmax_output_row_state(
        self,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        reduce_row_idx: Int32,
        sum_val: Float32,
        max_val: Float32,
        lse_writer: cutlass.Boolean = False,
    ) -> tuple[Int64, Float32]:
        """Resolve one logical row's output address and normalization once.

        With E4M3 P the O accumulator and the row sum both carry the P scale
        (``fp8_p_quant_scale``), which cancels in a direct tail.
        """
        cfg = self.cfg
        final_weight = self.final_row_weight(
            logical_h_k_idx, logical_b_idx, reduce_row_idx, sum_val, max_val, lse_writer
        )
        # ``output_scale`` is the public bmm2_scale. Fold it into the final
        # normalization for every output dtype; split partials reach this
        # helper only after the cross-CTA reduction has completed.
        norm_scale = self.output_scale * self.safe_norm_rcp(sum_val) * final_weight
        if cutlass.const_expr(cfg.use_fp8_pv and cfg.use_split_kv):
            # Fused split partials carry O divided by the FP8 P scale (see
            # ``split_partial_scale``); restore it after the FP32 reduction.
            norm_scale *= Float32(cfg.fp8_p_quant_scale)
        physical_dst_row_idx = q_physical_output_row_from_logical(
            cfg,
            self.h_r,
            self.num_heads_kv,
            logical_b_idx,
            logical_h_k_idx,
            reduce_row_idx,
            self.q_token_offset,
        )
        dst_row_base = Int64(physical_dst_row_idx) * Int64(
            cfg.headdim * cfg.final_o_dtype_bytes
        )
        return dst_row_base, norm_scale

    @cute.jit
    def staged_output_scale(self) -> Float32:
        """Return the ``output_scale`` folded into O staged in SMEM.

        A quantized output stages O without ``output_scale`` and the
        quantizing drains apply it in FP32, so the block scale follows the
        FP32 value. A plain output folds it here as before, with unchanged
        rounding.
        """
        if cutlass.const_expr(self.cfg.quant_output is not None):
            return Float32(1.0)
        return self.output_scale

    @cute.jit
    def split_partial_scale(self, denominator: Float32) -> Float32:
        """Return the scale applied to a split-KV partial O before it is stored.

        The separate reduction kernel receives normalized partials. Fused GMEM
        and cluster reductions receive unnormalized partials, with the E4M3 P
        scale (``fp8_p_quant_scale``) divided out before the narrowing to 16
        bits; the reducer restores it. The scale follows ``pv_dtype``, not the
        Q/K dtype.
        """
        cfg = self.cfg
        partial_scale = Float32(1.0)
        if cutlass.const_expr(cfg.use_separate_reduction_kernel):
            partial_scale = self.separate_partial_norm_scale(denominator)
        elif cutlass.const_expr(cfg.use_fp8_pv):
            partial_scale = Float32(1.0 / cfg.fp8_p_quant_scale)
        return partial_scale

    @cute.jit
    def split_reduction_row_is_owned(
        self, cta_idx_kv: Int32, row_idx: Int32, total_rows: Int32, splits_kv: Int32
    ) -> bool:
        """Test whether this split CTA owns one reducer row."""
        rows_per_cta = self.split_reduction_rows_per_cta(total_rows, splits_kv)
        row_start = cta_idx_kv * rows_per_cta
        row_end = cute.math.min(row_start + rows_per_cta, total_rows)
        return row_idx >= row_start and row_idx < row_end

    @cute.jit
    def split_reduction_rows_per_cta(
        self, total_rows: Int32, splits_kv: Int32
    ) -> Int32:
        """Return the slice-aligned row capacity owned by each split reducer."""
        rows_per_slice = Int32(self.cfg.split_reduction_rows_per_slice)
        num_slices = (total_rows + rows_per_slice - Int32(1)) // rows_per_slice
        slices_per_cta = (num_slices + splits_kv - Int32(1)) // splits_kv
        return slices_per_cta * rows_per_slice

    @cute.jit
    def stage_and_copy_swaps_partial_o(
        self,
        cfg: Constexpr[FmhaDecodeConfig],
        regs_partial_o: cutlass.Array,
        logical_kv_idx: Int32,
        cta_idx_kv: Int32,
        splits_kv: Int32,
        row_offset: Int32,
        logical_q_group_idx: Int32,
        warp_grp_thread_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        *,
        output_pair_regs: Constexpr[int],
        num_copy_segments: Constexpr[int],
        enable_cluster: Constexpr[bool],
        full_prefix: Constexpr[bool],
    ) -> None:
        """Stage Swaps partial O through SMEM and publish it for split-KV."""
        # Operation 1: reformat per-lane O registers into contiguous row
        # fragments via SMEM. Operation 2: publish those fragments to the
        # selected split-KV staging backend.
        self.stage_fp16_o_regs_to_smem(
            cfg,
            regs_partial_o,
            warp_grp_thread_idx,
            warp_idx,
            lane_idx,
            output_pair_regs=output_pair_regs,
        )
        self.copy_staged_fp16_o_to_partial(
            cfg,
            logical_kv_idx,
            cta_idx_kv,
            splits_kv,
            row_offset,
            logical_q_group_idx,
            warp_grp_thread_idx,
            warp_idx,
            lane_idx,
            num_copy_segments=num_copy_segments,
            enable_cluster=enable_cluster,
            full_prefix=full_prefix,
        )

    @cute.jit
    def stage_fp16_o_regs_to_smem(
        self,
        cfg: Constexpr[FmhaDecodeConfig],
        regs_o: cutlass.Array,
        warp_grp_thread_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        *,
        output_pair_regs: Constexpr[int],
    ) -> None:
        """Stage packed FP16/BF16 O fragments through the STSM layout.

        Correction lanes hold O as packed register pairs, but final GMEM stores
        need contiguous row segments. This first operation writes the register
        fragments into the swizzled SMEM layout before a second operation
        reloads contiguous vectors.
        """
        if cutlass.const_expr(output_pair_regs < 4):
            smem_offset_bytes, _, _, _ = fp16_o_reorg_offsets(
                cfg, warp_grp_thread_idx, warp_idx, lane_idx, 0, 0
            )
            smem_dst = self.smem_base_o_i32.subview(
                smem_offset_bytes >> Int32(2)
            ).data_ptr()
            prims.stmatrix(
                smem_dst,
                regs_o.data_ptr().load(count=output_pair_regs, alignment=4),
                prims.MMALayout.COL,
                shape=prims.StoreShape.M8N8,
            )
        else:
            for stsm_group_idx in cutlass.range_constexpr(output_pair_regs // 4):
                smem_offset_bytes, _, _, _ = fp16_o_reorg_offsets(
                    cfg,
                    warp_grp_thread_idx,
                    warp_idx,
                    lane_idx,
                    stsm_group_idx,
                    0,
                )
                smem_dst = self.smem_base_o_i32.subview(
                    smem_offset_bytes >> Int32(2)
                ).data_ptr()
                prims.stmatrix(
                    smem_dst,
                    (regs_o.data_ptr() + stsm_group_idx * 4).load(
                        count=4,
                        alignment=4,
                    ),
                    prims.MMALayout.COL,
                    shape=prims.StoreShape.M8N8,
                )
        cute.arch.fence_view_async_shared()
        # The copy-out phase below reloads SMEM written by all correction
        # warps, so synchronize the correction warpgroup after the STSM stores.
        prims.barrier_cta_sync(
            self.store_barrier_id,
            thread_count=cfg.correction_barrier_threads,
        )

    @cute.jit
    def store_16bit_output_chunks(
        self,
        final_o_dst,
        final_regs: cutlass.Array,
        count: Constexpr[int],
    ) -> None:
        """Store packed 16-bit output columns as 16-byte chunks of eight columns."""
        for chunk_idx in cutlass.range_constexpr(count // 8):
            (final_o_dst + Int32(chunk_idx * 4)).store(
                (final_regs.data_ptr() + Int32(chunk_idx * 4)).load(
                    count=4, alignment=4
                ),
                alignment=16,
            )

    @cute.jit
    def num_qo_heads_per_token(self) -> Int32:
        """Q heads per output token, the row divisor of every final store."""
        cfg = self.cfg
        if cutlass.const_expr(cfg.use_variable_seqlens_q or cfg.is_multi_token_q):
            return self.num_heads_kv * Int32(cfg.heads_q_per_kv)
        return self.num_heads_kv * self.h_r

    @cute.jit
    def store_quant_columns(
        self,
        output_vals,
        norm_scale: Float32 | None,
        o_offset: Int64,
        *,
        count: Constexpr[int],
        store_ok=True,
        raw_amax: Float32 | None = None,
    ) -> None:
        """Quantize ``count`` final columns at element ``o_offset`` of O.

        Eight columns are the 16-byte fragment of the split-KV reducers and
        the Swaps staged copy, combined with the adjacent lanes of its scale
        block; wider counts are whole blocks of this lane. A fragment store
        runs on every lane of the warp with ``store_ok``, or behind a row
        branch with ``raw_amax`` (``quant_store_row_fragment``).
        """
        quant_store_row_fragment(
            output_vals,
            norm_scale,
            self.o_ptr.toint(),
            o_offset,
            self.o_sf_ptr.toint(),
            self.num_qo_heads_per_token(),
            cutlass.Boolean(store_ok),
            self.cfg.headdim,
            count,
            self.cfg.quant_output,
            raw_amax=raw_amax,
        )

    @cute.jit
    def store_final_o_columns(
        self,
        final_o_dst,
        output_vals: cutlass.Array,
        norm_scale: Float32 | None,
        *,
        count: Constexpr[int],
        sector_aligned: cutlass.Boolean,
        quant_raw_amax: Float32 | None = None,
    ) -> None:
        """Scale, pack, and store ``count`` contiguous final output columns.

        FP8 output packs four values per register and writes eight columns per
        8-byte store. 16-bit output packs pairs; sixteen columns fill one
        32-byte sector and go out as a single 256-bit store when the
        destination is sector aligned, otherwise every eight columns use one
        16-byte store. Callers choose ``count`` per path: the KV256 tail lanes
        own whole rows (16-bit K/V) or 64-column half rows (byte-wide K/V) and
        pay for half-written sectors, while the split-KV reducers write
        eight-column fragments. A ``None`` scale packs the values as they are.
        A quantized output's fragment takes ``quant_raw_amax``, the block
        maximum every lane computed before its row branch.
        """
        cfg = self.cfg
        assert count % 8 == 0
        if cutlass.const_expr(cfg.quant_output is not None):
            # The destination offset in O is the element offset (one-byte data).
            self.store_quant_columns(
                output_vals,
                norm_scale,
                final_o_dst.toint() - self.o_ptr.toint(),
                count=count,
                raw_amax=quant_raw_amax,
            )
        elif cutlass.const_expr(cfg.use_fp8_output):
            for chunk_idx in cutlass.range_constexpr(count // 8):
                fp8_regs = self.pack_fp8_output_quads(
                    output_vals, norm_scale, chunk_idx * 8
                )
                (final_o_dst + Int32(chunk_idx * 2)).store(
                    fp8_regs.data_ptr().load(count=2, alignment=4),
                    alignment=8,
                )
        else:
            final_regs = self.pack_final_o_regs(output_vals, norm_scale, count)
            if cutlass.const_expr(count == 16):
                if sector_aligned:
                    final_o_dst.store(
                        final_regs.data_ptr().load(count=8, alignment=4),
                        alignment=32,
                    )
                else:
                    self.store_16bit_output_chunks(final_o_dst, final_regs, count)
            else:
                self.store_16bit_output_chunks(final_o_dst, final_regs, count)

    @cute.jit
    def store_kv_tile_256_direct_fragment(
        self,
        own_vals: cutlass.Array,
        peer_vals,
        *,
        fragment_col: Int32,
        dst_row_base: Int64,
        norm_scale: Float32,
        row_has_mass: cutlass.Boolean,
        valid_output_row: cutlass.Boolean,
        o_is_32b_aligned: cutlass.Boolean,
    ) -> None:
        """Merge one D32 fragment with its peer half and write the final output.

        Sixteen columns go out per store so each lane writes one full 32-byte
        sector. Adjacent lanes own adjacent rows, so 16-byte stores would leave
        every sector half-written twice.
        """
        cfg = self.cfg
        if cutlass.const_expr(cfg.quant_output is not None):
            # One D32 fragment holds whole scale blocks of this lane's row.
            assert 32 % cfg.quant_output.sf_vec_size == 0
            merged_vals = self.merge_kv_tile_256_peer_fragment(
                own_vals, peer_vals, 0, 32
            )
            if valid_output_row:
                self.store_quant_columns(
                    merged_vals,
                    norm_scale,
                    dst_row_base + Int64(fragment_col),
                    count=32,
                )
            return
        for vector_pair in cutlass.range_constexpr(2):
            pair_col = vector_pair * 16
            merged_vals = self.merge_kv_tile_256_peer_fragment(
                own_vals,
                peer_vals,
                pair_col,
                16,
            )
            if valid_output_row:
                output_col = fragment_col + pair_col
                dst_offset = dst_row_base + Int32(output_col * cfg.o_dtype_bytes)
                final_o_dst = cutlass.inttoptr(
                    self.o_ptr.toint() + cutlass.Int64(dst_offset),
                    mem_space=1,
                    dtype=Int32,
                )
                column_norm_scale = self.apply_sage_channel_scales(
                    merged_vals,
                    norm_scale,
                    first_col=Int32(output_col),
                    count=16,
                    row_has_mass=row_has_mass,
                )
                self.store_final_o_columns(
                    final_o_dst,
                    merged_vals,
                    column_norm_scale,
                    count=16,
                    sector_aligned=o_is_32b_aligned,
                )

    @cute.jit
    def store_kv_tile_256_partial_fragment(
        self,
        own_vals: cutlass.Array,
        peer_vals,
        *,
        fragment_col: Int32,
        partial_row_base: Int64,
        partial_scale: Float32,
        valid_output_row: cutlass.Boolean,
    ) -> None:
        """Merge one D32 fragment with its peer half and write the split-KV partial."""
        cfg = self.cfg
        partial_o_uses_bf16 = (
            cfg.use_bf16_separate_partial_o
            if cfg.use_separate_reduction_kernel
            else cfg.use_bf16_output
        )
        for vector_idx in cutlass.range_constexpr(4):
            vector_col = vector_idx * 8
            output_vals = self.merge_kv_tile_256_peer_fragment(
                own_vals,
                peer_vals,
                vector_col,
                8,
            )
            if valid_output_row:
                output_col = fragment_col + vector_col
                scaled_values: tuple = ()
                for elem in cutlass.range_constexpr(0, 8, 2):
                    scaled_values += fmul2(
                        (partial_scale, partial_scale),
                        (output_vals[elem], output_vals[elem + 1]),
                    )
                scaled_vector = cutlass.Vector.from_elements(scaled_values, Float32)
                if cutlass.const_expr(partial_o_uses_bf16):
                    packed = scaled_vector.to(cutlass.BFloat16).bitcast(Int32)
                else:
                    packed = scaled_vector.to(cutlass.Float16).bitcast(Int32)
                # Split-KV partials are 16-bit, so the column offset follows
                # the partial element width
                partial_o_dst = cutlass.inttoptr(
                    self.partial_o_ptr.toint()
                    + partial_row_base
                    + Int64(output_col * 2),
                    mem_space=1,
                    dtype=Int32,
                )
                partial_o_dst.store(packed, alignment=16)

    @cute.jit
    def store_kv_tile_256_partial_stats(
        self,
        logical_kv_idx: Int32,
        cta_idx_kv: Int32,
        logical_output_row_idx: Int32,
        global_max: Float32,
        denominator: Float32,
    ) -> None:
        """Write one logical row's split-KV stats record."""
        stats_row = self.gmem_partial_row_offset(
            logical_kv_idx,
            cta_idx_kv,
            logical_output_row_idx,
        )
        if cutlass.const_expr(self.cfg.use_separate_reduction_kernel):
            stats_ptr = cutlass.inttoptr(
                self.partial_stats_ptr.toint() + stats_row * Int64(4),
                mem_space=1,
                dtype=Float32,
            )
            stats_ptr.store(
                self.separate_partial_lse(global_max, denominator),
                alignment=4,
            )
        else:
            stats_ptr = cutlass.inttoptr(
                self.partial_stats_ptr.toint() + stats_row * Int64(2 * 4),
                mem_space=1,
                dtype=Float32,
            )
            stats_ptr.store(
                cutlass.Vector.from_elements(
                    (global_max, denominator),
                    Float32,
                ),
                alignment=8,
            )

    @cute.jit
    def store_softmax_normalized_o_vec8(
        self,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        reduce_row_idx: Int32,
        reduce_col_idx: Int32,
        output_vals: cutlass.Array,
        sum_val: Float32,
        max_val: Float32,
        quant_raw_amax: Float32 | None = None,
    ) -> None:
        """Normalize one O fragment, apply attention sink, and store to GMEM.

        Callers store valid rows only; a quantized output passes the
        fragment's ``quant_raw_amax`` (``fragment_block_amax``).
        """
        dst_row_base, norm_scale = self.softmax_output_row_state(
            logical_h_k_idx,
            logical_b_idx,
            reduce_row_idx,
            sum_val,
            max_val,
            lse_writer=reduce_col_idx == Int32(0),
        )
        dst_offset = dst_row_base + reduce_col_idx * Int32(self.cfg.final_o_dtype_bytes)
        final_o_dst = cutlass.inttoptr(
            self.o_ptr.toint() + cutlass.Int64(dst_offset),
            mem_space=1,
            dtype=Int32,
        )
        self.store_final_o_columns(
            final_o_dst,
            output_vals,
            norm_scale,
            count=8,
            sector_aligned=cutlass.Boolean(False),
            quant_raw_amax=quant_raw_amax,
        )

    @cute.jit
    def store_split_stats_from_scale_arrays(
        self,
        cfg: Constexpr[FmhaDecodeConfig],
        logical_kv_idx: Int32,
        cta_idx_kv: Int32,
        splits_kv: Int32,
        row_offset: Int32,
        logical_q_group_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        final_max: cutlass.Array,
        reduced_sum: cutlass.Array,
        *,
        num_scale_groups: Constexpr[int],
        enable_cluster: Constexpr[bool],
        full_prefix: Constexpr[bool],
    ) -> None:
        """Publish split-KV state for Swaps tail epilogues.

        Separate-GMEM writes one FP32 log2-LSE value per row. Fused GMEM/cluster
        writes a float2(max, sum) record.
        """
        publication_splits_kv = splits_kv
        if cutlass.const_expr(enable_cluster and full_prefix):
            publication_splits_kv = Int32(cfg.splits_kv)
        if cutlass.const_expr(cfg.tile_size_q >= 48):
            # Four lanes publish one stat from each scale group. Enumerating
            # groups avoids truncating Q64/Q128 to the first warp's 32 rows,
            # and keeps register-array indices compile-time constants.
            if warp_idx == Int32(0) and lane_idx < Int32(4):
                for scale_idx in cutlass.range_constexpr(num_scale_groups):
                    row = lane_idx * Int32(2) + Int32(
                        (scale_idx // 2) * 8 + scale_idx % 2
                    )
                    if q_row_is_valid_for_seq(
                        cfg, self.h_r, logical_q_group_idx, row, self.seq_len_q
                    ):
                        stats_row = self.gmem_partial_row_offset(
                            logical_kv_idx, cta_idx_kv, row_offset + row
                        )
                        if cutlass.const_expr(cfg.use_separate_reduction_kernel):
                            ptr = cutlass.inttoptr(
                                self.partial_stats_ptr.toint() + stats_row * Int64(4),
                                mem_space=1,
                                dtype=Float32,
                            )
                            ptr.store(
                                self.separate_partial_lse(
                                    final_max[scale_idx], reduced_sum[scale_idx]
                                ),
                                alignment=4,
                            )
                        else:
                            ptr = cutlass.inttoptr(
                                self.partial_stats_ptr.toint() + stats_row * Int64(8),
                                mem_space=1,
                                dtype=Float32,
                            )
                            ptr.store(
                                cutlass.Vector.from_elements(
                                    (final_max[scale_idx], reduced_sum[scale_idx]),
                                    Float32,
                                ),
                                alignment=8,
                            )
            return
        # Only one warp publishes per-row state. The lane mapping keeps each
        # record next to the matching partial-O row.
        if warp_idx == Int32(0) and lane_idx < Int32(4 * num_scale_groups):
            stats_idx = lane_idx >> Int32(2)
            quad_thread_idx = lane_idx & Int32(3)
            stats_row_base = (
                quad_thread_idx * Int32(2)
                + ((stats_idx >> Int32(1)) * Int32(8))
                + (stats_idx & Int32(1))
            )
            stats_row_idx = row_offset + stats_row_base
            if q_row_is_valid_for_seq(
                cfg,
                self.h_r,
                logical_q_group_idx,
                stats_row_base,
                self.seq_len_q,
            ):
                if cutlass.const_expr(cfg.use_separate_reduction_kernel):
                    lse_row = self.gmem_partial_row_offset(
                        logical_kv_idx,
                        cta_idx_kv,
                        stats_row_idx,
                    )
                    lse_ptr = cutlass.inttoptr(
                        self.partial_stats_ptr.toint() + lse_row * Int64(4),
                        mem_space=1,
                        dtype=Float32,
                    )
                    lse_ptr.store(
                        self.separate_partial_lse(
                            final_max[stats_idx], reduced_sum[stats_idx]
                        ),
                        alignment=4,
                    )
                elif cutlass.const_expr(enable_cluster):
                    cluster_owner = self.cluster_reduction_cta_for_row(
                        stats_row_base, publication_splits_kv
                    )
                    cluster_local = self.cluster_reduction_local_row(
                        stats_row_base, publication_splits_kv
                    )
                    stats_ptr = prims.mapa(
                        self.cluster_partial_stats.subview(
                            self.cluster_partial_stats_offset(
                                self.cluster_partial_row_idx(
                                    cta_idx_kv,
                                    cluster_local,
                                    publication_splits_kv,
                                )
                            )
                        ).data_ptr(),
                        cluster_owner,
                    )
                    self.cluster_store_async_vec2_f32(
                        stats_ptr,
                        final_max[stats_idx],
                        reduced_sum[stats_idx],
                        prims.mapa(
                            self.cluster_mbarrier.data_ptr(),
                            cluster_owner,
                        ),
                    )
                else:
                    stats_row = self.gmem_partial_row_offset(
                        logical_kv_idx,
                        cta_idx_kv,
                        stats_row_idx,
                    )
                    stats_ptr = cutlass.inttoptr(
                        self.partial_stats_ptr.toint() + stats_row * Int64(2 * 4),
                        mem_space=1,
                        dtype=Float32,
                    )
                    stats_ptr.store(
                        cutlass.Vector.from_elements(
                            (final_max[stats_idx], reduced_sum[stats_idx]),
                            Float32,
                        ),
                        alignment=8,
                    )

    @cute.jit
    def stream_swaps_tail_o(
        self,
        stage_info: StageInfo,
        base_addr: Int32,
        final_max: cutlass.Array,
        reduced_sum: cutlass.Array,
        exp_scale: cutlass.Array,
    ) -> None:
        """Normalize Q48+ one-instance O in sixteen-row, D64 fragments.

        Q48+ accumulators exceed the correction task's register grant when
        loaded together. Convert and stage each bounded fragment before the
        next load, using the same STSM offsets as the compact epilogue.
        """
        cfg = self.cfg
        task_cache = get_task_cache(stage_info)
        thread_idx = task_cache[TASK_CACHE_WARP_GRP_THREAD_IDX]
        warp_idx = task_cache[TASK_CACHE_WARP_IDX]
        lane_idx = task_cache[TASK_CACHE_LANE_IDX]
        q_slices = cfg.tile_size_q // 16
        for head_band in cutlass.range_constexpr(
            (cfg.swaps_output_head_dim + 127) // 128
        ):
            for chunk_in_band in cutlass.range_constexpr(2):
                chunk_idx = head_band * 2 + chunk_in_band
                for q_slice in cutlass.range_constexpr(q_slices):
                    loaded = prims.tcgen05_ld(
                        "16x256b",
                        prims.make_tmem_ptr(
                            base_addr
                            + Int32(
                                cfg.swaps_o_chunk_tmem_offset(chunk_idx) + q_slice * 16
                            ),
                            Float32,
                        ),
                        num=2,
                    )
                    cute.arch.fence_view_async_tmem_load()
                    packed = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.rmem)
                    for pair_idx in cutlass.range_constexpr(4):
                        scale_base = q_slice * 4 + (pair_idx // 2) * 2
                        scale0 = exp_scale[scale_base]
                        scale1 = exp_scale[scale_base + 1]
                        if cutlass.const_expr(not cfg.use_split_kv):
                            scale0 *= self.staged_output_scale() * self.safe_norm_rcp(
                                reduced_sum[scale_base]
                            )
                            scale1 *= self.staged_output_scale() * self.safe_norm_rcp(
                                reduced_sum[scale_base + 1]
                            )
                        elif cutlass.const_expr(
                            cfg.use_separate_reduction_kernel or cfg.use_fp8_pv
                        ):
                            scale0 *= self.split_partial_scale(reduced_sum[scale_base])
                            scale1 *= self.split_partial_scale(
                                reduced_sum[scale_base + 1]
                            )
                        value0 = loaded[pair_idx * 2] * scale0
                        value1 = loaded[pair_idx * 2 + 1] * scale1
                        if cutlass.const_expr(cfg.use_separate_reduction_kernel):
                            packed[pair_idx] = self.pack_separate_partial_o_pair(
                                value0, value1
                            )
                        elif cutlass.const_expr(cfg.use_bf16_stage_output):
                            packed[pair_idx] = pack_float2_to_bf16(value0, value1)
                        else:
                            packed[pair_idx] = pack_float2_to_fp16(value0, value1)
                    smem_offset, _, _, _ = fp16_o_reorg_offsets(
                        cfg,
                        thread_idx,
                        warp_idx,
                        lane_idx,
                        chunk_in_band * q_slices + q_slice,
                        0,
                    )
                    prims.stmatrix(
                        self.smem_base_o_i32.subview(
                            smem_offset >> Int32(2)
                        ).data_ptr(),
                        packed.data_ptr().load(count=4, alignment=4),
                        prims.MMALayout.COL,
                        shape=prims.StoreShape.M8N8,
                    )
            cute.arch.fence_view_async_shared()
            self.copy_swaps_o_band(stage_info, head_band)
        cute.arch.fence_view_async_shared()
        logical_h_k_idx, logical_b_idx = logical_head_batch(
            stage_info, self.h_k_idx, self.b_idx
        )
        logical_q_group_idx = resolve_logical_q_group_idx(
            cfg, stage_info, self.q_group_idx
        )
        if cutlass.const_expr(not cfg.use_split_kv):
            if cutlass.const_expr(cfg.lse_mode != "none"):
                # Four lanes in warp zero own the logical rows represented by
                # each scale pair; exclude padded queries before publishing LSE.
                col_group_idx = thread_idx & Int32(3)
                row_offset = q_tile_output_row_base(cfg, logical_q_group_idx)
                for scale_idx in cutlass.range_constexpr(cfg.num_softmax_scale_groups):
                    row_in_tile = (
                        Int32((scale_idx // 2) * 8)
                        + col_group_idx * Int32(2)
                        + Int32(scale_idx % 2)
                    )
                    self.final_row_weight(
                        logical_h_k_idx,
                        logical_b_idx,
                        row_offset + row_in_tile,
                        reduced_sum[scale_idx],
                        final_max[scale_idx],
                        warp_idx == Int32(0)
                        and lane_idx < Int32(4)
                        and q_row_is_valid_for_seq(
                            cfg,
                            self.h_r,
                            logical_q_group_idx,
                            row_in_tile,
                            self.seq_len_q,
                        ),
                    )
            return
        logical_kv_idx = logical_b_idx * self.num_heads_kv + logical_h_k_idx
        cta_idx_kv = logical_cta_kv_idx(cfg, stage_info)
        splits_kv = self.runtime_splits_kv(stage_info)
        row_offset = q_tile_output_row_base(cfg, logical_q_group_idx)
        self.store_split_stats_from_scale_arrays(
            cfg,
            logical_kv_idx,
            cta_idx_kv,
            splits_kv,
            row_offset,
            logical_q_group_idx,
            warp_idx,
            lane_idx,
            final_max,
            reduced_sum,
            num_scale_groups=cfg.num_softmax_scale_groups,
            enable_cluster=False,
            full_prefix=False,
        )
        if cutlass.const_expr(not cfg.use_separate_reduction_kernel):
            counter_group_idx = (
                logical_kv_idx * self.multi_cta_counter_q_groups(self.h_r)
                + logical_q_group_idx
            )
            self.reduce_fused_gmem_partials(
                logical_h_k_idx,
                logical_b_idx,
                logical_kv_idx,
                row_offset,
                logical_q_group_idx,
                counter_group_idx,
                splits_kv,
                thread_idx,
            )

    @cute.jit
    def swaps_load_o_stage_chunks(
        self,
        base_addr: Int32,
        *,
        q_repeats: Constexpr[int],
        num_o_chunks: Constexpr[int],
        output_f32_regs: Constexpr[int],
    ) -> cutlass.Array:
        """Load all 64-column chunks from one Swaps O stage into registers."""
        cfg = self.cfg
        o_vals = cutlass.Array(
            Float32, output_f32_regs, space=cutlass.AddressSpace.rmem
        )
        for chunk_idx in cutlass.range_constexpr(num_o_chunks):
            loaded = prims.tcgen05_ld(
                "16x256b",
                prims.make_tmem_ptr(
                    base_addr + Int32(cfg.swaps_o_chunk_tmem_offset(chunk_idx)),
                    Float32,
                ),
                num=q_repeats,
            )
            for reg_idx in cutlass.range_constexpr(4 * q_repeats):
                o_vals[chunk_idx * 4 * q_repeats + reg_idx] = loaded[reg_idx]
        cute.arch.fence_view_async_tmem_load()
        return o_vals

    @cute.jit
    def swaps_load_two_o_stage_chunks(
        self,
        base_addr0: Int32,
        base_addr1: Int32,
        *,
        q_repeats: Constexpr[int],
        num_o_chunks: Constexpr[int],
        output_f32_regs: Constexpr[int],
    ) -> tuple[cutlass.Array, cutlass.Array]:
        """Load matching chunks from the active final Swaps O stages."""
        cfg = self.cfg
        o0_vals = cutlass.Array(
            Float32, output_f32_regs, space=cutlass.AddressSpace.rmem
        )
        if cutlass.const_expr(cfg.num_insts_kv != 1):
            o1_vals = cutlass.Array(
                Float32, output_f32_regs, space=cutlass.AddressSpace.rmem
            )
        for chunk_idx in cutlass.range_constexpr(num_o_chunks):
            o0_loaded = prims.tcgen05_ld(
                "16x256b",
                prims.make_tmem_ptr(
                    base_addr0 + Int32(cfg.swaps_o_chunk_tmem_offset(chunk_idx)),
                    Float32,
                ),
                num=q_repeats,
            )
            if cutlass.const_expr(cfg.num_insts_kv != 1):
                o1_loaded = prims.tcgen05_ld(
                    "16x256b",
                    prims.make_tmem_ptr(
                        base_addr1 + Int32(cfg.swaps_o_chunk_tmem_offset(chunk_idx)),
                        Float32,
                    ),
                    num=q_repeats,
                )
            for reg_idx in cutlass.range_constexpr(4 * q_repeats):
                o0_vals[chunk_idx * 4 * q_repeats + reg_idx] = o0_loaded[reg_idx]
                if cutlass.const_expr(cfg.num_insts_kv != 1):
                    o1_vals[chunk_idx * 4 * q_repeats + reg_idx] = o1_loaded[reg_idx]
        cute.arch.fence_view_async_tmem_load()
        if cutlass.const_expr(cfg.num_insts_kv == 1):
            # Preserve the return shape; one-instance epilogues only consume o0.
            return o0_vals, o0_vals
        return o0_vals, o1_vals

    @cute.jit
    def swaps_o_stage_base_addr(
        self,
        tmem_row_base: Int32,
        o_base_col: Constexpr[int],
        o_stage_idx: Int32,
    ) -> Int32:
        """Return the TMEM base for one logical Swaps O stage."""
        return (
            tmem_row_base
            + Int32(o_base_col)
            + o_stage_idx * Int32(self.cfg.tmem_o_stage_cols)
        )

    @cute.jit
    def swaps_q8_tail_epilogue(
        self,
        stage_info: StageInfo,
        *,
        tail_o_stage_idx_0: Int32,
        tail_o_stage_idx_1: Int32,
        inst0_new_max_arr: cutlass.Array,
        inst0_sum_arr: cutlass.Array,
        inst1_new_max_arr: cutlass.Array,
        inst1_sum_arr: cutlass.Array,
        tmem_row_base: Int32,
        o_base_col: Constexpr[int],
    ) -> None:
        """Finish the SwapsMmaAb TileSizeQ 8 tail stage."""
        cfg = self.cfg
        task_cache = get_task_cache(stage_info)
        warp_grp_thread_idx = task_cache[TASK_CACHE_WARP_GRP_THREAD_IDX]
        # Tile-Q=8 tail ProdWork: combine the two final O stages,
        # normalize, and either emit final O or reduce split-KV
        # partials.
        num_scale_groups = 2
        final_max = cutlass.Array(Float32, 2, space=cutlass.AddressSpace.rmem)
        final_sum = cutlass.Array(Float32, 2, space=cutlass.AddressSpace.rmem)
        exp_scale0 = cutlass.Array(Float32, 2, space=cutlass.AddressSpace.rmem)
        exp_scale1 = cutlass.Array(Float32, 2, space=cutlass.AddressSpace.rmem)
        reduced_sum = cutlass.Array(Float32, 2, space=cutlass.AddressSpace.rmem)
        final_scale0 = cutlass.Array(Float32, 2, space=cutlass.AddressSpace.rmem)
        final_scale1 = cutlass.Array(Float32, 2, space=cutlass.AddressSpace.rmem)

        # Compute per-instance exp corrections relative to the final
        # max for the two scale groups.
        for scale_idx in cutlass.range_constexpr(num_scale_groups):
            inst0_max = inst0_new_max_arr[scale_idx]
            inst1_max = inst1_new_max_arr[scale_idx]
            uses_inst0 = inst0_max != neg_max_f32()
            uses_inst1 = False
            if cutlass.const_expr(cfg.num_insts_kv != 1):
                uses_inst1 = inst1_max != neg_max_f32()
            final_max[scale_idx] = neg_max_f32()
            if uses_inst0:
                final_max[scale_idx] = inst0_max
            if uses_inst1:
                final_max[scale_idx] = cute.math.max(
                    final_max[scale_idx], inst1_max, ftz=True
                )
            exp_scale0[scale_idx] = Float32(0.0)
            exp_scale1[scale_idx] = Float32(0.0)
            if uses_inst0:
                exp_scale0[scale_idx] = cute.math.exp2(
                    self.scale_softmax_log2 * (inst0_max - final_max[scale_idx]),
                    fastmath=True,
                )
            if uses_inst1:
                exp_scale1[scale_idx] = cute.math.exp2(
                    self.scale_softmax_log2 * (inst1_max - final_max[scale_idx]),
                    fastmath=True,
                )
            reduced_sum[scale_idx] = Float32(0.0)
            final_scale0[scale_idx] = Float32(0.0)
            final_scale1[scale_idx] = Float32(0.0)

        if cutlass.const_expr(cfg.num_insts_kv == 1):
            final_sums = fmul2(
                (exp_scale0[0], exp_scale0[1]),
                (inst0_sum_arr[0], inst0_sum_arr[1]),
            )
        else:
            final_sums = ffma2(
                (exp_scale0[0], exp_scale0[1]),
                (inst0_sum_arr[0], inst0_sum_arr[1]),
                fmul2(
                    (exp_scale1[0], exp_scale1[1]),
                    (inst1_sum_arr[0], inst1_sum_arr[1]),
                ),
            )
        for scale_idx in cutlass.range_constexpr(num_scale_groups):
            final_sum[scale_idx] = final_sums[scale_idx]

        task_cache = get_task_cache(stage_info)
        warp_grp_thread_idx = task_cache[TASK_CACHE_WARP_GRP_THREAD_IDX]
        warp_idx = task_cache[TASK_CACHE_WARP_IDX]
        lane_idx = task_cache[TASK_CACHE_LANE_IDX]
        col_group_idx = warp_grp_thread_idx & Int32(0x3)

        # Reduce within each warp across lanes that share the same
        # column group, then combine the 4 warp partials through
        # shared memory.
        final_sum_pair = self.warp_reduce_col_group_sum_pair(
            (final_sum[0], final_sum[1])
        )
        for scale_idx in cutlass.range_constexpr(num_scale_groups):
            final_sum[scale_idx] = final_sum_pair[scale_idx]

        warp_store_base = warp_idx * Int32(8) + col_group_idx * Int32(2)
        if lane_idx < Int32(4):
            self.sum_scratch.store(
                (final_sum[0], final_sum[1]),
                warp_store_base,
                alignment=8,
            )
        prims.barrier_cta_sync(
            self.sum_barrier_id,
            thread_count=cfg.correction_barrier_threads,
        )

        reduce_base = col_group_idx * Int32(2)
        reduced_pair = self.sum_scratch.load(
            reduce_base,
            vector_size=2,
            alignment=8,
        )
        for scale_idx in cutlass.range_constexpr(num_scale_groups):
            reduced_sum[scale_idx] = reduced_pair[scale_idx]
        for warp_offset in cutlass.range_constexpr(1, 4):
            other_pair = self.sum_scratch.load(
                reduce_base + warp_offset * Int32(8),
                vector_size=2,
                alignment=8,
            )
            reduced_pair = fadd2(
                (reduced_sum[0], reduced_sum[1]),
                (other_pair[0], other_pair[1]),
            )
            for scale_idx in cutlass.range_constexpr(num_scale_groups):
                reduced_sum[scale_idx] = reduced_pair[scale_idx]

        base_addr0 = self.swaps_o_stage_base_addr(
            tmem_row_base, o_base_col, tail_o_stage_idx_0
        )
        base_addr1 = base_addr0
        if cutlass.const_expr(cfg.num_insts_kv != 1):
            base_addr1 = self.swaps_o_stage_base_addr(
                tmem_row_base, o_base_col, tail_o_stage_idx_1
            )
        output_pair_regs = cfg.num_fp16_output_regs
        output_f32_regs = output_pair_regs * 2
        num_o_chunks = cfg.swaps_output_head_dim // 64
        if cutlass.const_expr(cfg.num_insts_kv == 1):
            o0_vals = self.swaps_load_o_stage_chunks(
                base_addr0,
                q_repeats=1,
                num_o_chunks=num_o_chunks,
                output_f32_regs=output_f32_regs,
            )
            o1_vals = o0_vals
        else:
            o0_vals, o1_vals = self.swaps_load_two_o_stage_chunks(
                base_addr0,
                base_addr1,
                q_repeats=1,
                num_o_chunks=num_o_chunks,
                output_f32_regs=output_f32_regs,
            )
        if cutlass.const_expr(cfg.permutes_nvfp4_v_rows):
            self.restore_permuted_v_rows(o0_vals, output_f32_regs)
            if cutlass.const_expr(cfg.num_insts_kv != 1):
                self.restore_permuted_v_rows(o1_vals, output_f32_regs)

        if cutlass.const_expr(cfg.use_split_kv):
            # Publish this CTA's partial output and statistics. Standalone
            # reduction returns after publication; cluster peers reduce through
            # DSMEM, while fused GMEM elects the final producer CTA.
            logical_h_k_idx, logical_b_idx = logical_head_batch(
                stage_info, self.h_k_idx, self.b_idx
            )
            logical_q_group_idx = resolve_logical_q_group_idx(
                cfg, stage_info, self.q_group_idx
            )
            q_row_offset = q_tile_output_row_base(cfg, logical_q_group_idx)
            logical_kv_idx = logical_b_idx * self.num_heads_kv + logical_h_k_idx
            splits_kv = self.runtime_splits_kv(stage_info)
            cta_idx_kv = logical_cta_kv_idx(cfg, stage_info)

            if cutlass.const_expr(cfg.use_separate_reduction_kernel or cfg.use_fp8_pv):
                for scale_idx in cutlass.range_constexpr(num_scale_groups):
                    norm_scale = self.split_partial_scale(reduced_sum[scale_idx])
                    final_scale0[scale_idx] = norm_scale * exp_scale0[scale_idx]
                    final_scale1[scale_idx] = norm_scale * exp_scale1[scale_idx]

            # Store normalized 16-bit O for the standalone reducer, or preserve
            # unnormalized 16-bit O for fused GMEM/cluster reduction.
            # FP8-P fused reduction removes the P quantization scale before
            # storing the unnormalized O numerator in the 16-bit scratch.
            regs_partial_o = cutlass.Array(
                Int32,
                cfg.num_fp16_output_regs,
                space=cutlass.AddressSpace.rmem,
            )
            partial_scale0_pair = (
                (final_scale0[0], final_scale0[1])
                if cutlass.const_expr(
                    cfg.use_separate_reduction_kernel or cfg.use_fp8_pv
                )
                else (exp_scale0[0], exp_scale0[1])
            )
            partial_scale1_pair = (
                (final_scale1[0], final_scale1[1])
                if cutlass.const_expr(
                    cfg.use_separate_reduction_kernel or cfg.use_fp8_pv
                )
                else (exp_scale1[0], exp_scale1[1])
            )
            for reg_idx in cutlass.range_constexpr(cfg.num_fp16_output_regs):
                reg_base = reg_idx * 2
                if cutlass.const_expr(cfg.num_insts_kv == 1):
                    partial_pair = fmul2(
                        partial_scale0_pair,
                        (o0_vals[reg_base], o0_vals[reg_base + 1]),
                    )
                else:
                    partial_pair = ffma2(
                        partial_scale0_pair,
                        (o0_vals[reg_base], o0_vals[reg_base + 1]),
                        fmul2(
                            partial_scale1_pair,
                            (o1_vals[reg_base], o1_vals[reg_base + 1]),
                        ),
                    )
                if cutlass.const_expr(cfg.use_separate_reduction_kernel):
                    regs_partial_o[reg_idx] = self.pack_separate_partial_o_pair(
                        partial_pair[0], partial_pair[1]
                    )
                elif cutlass.const_expr(cfg.use_bf16_output and not cfg.use_fp8_output):
                    regs_partial_o[reg_idx] = pack_float2_to_bf16(
                        partial_pair[0], partial_pair[1]
                    )
                else:
                    regs_partial_o[reg_idx] = pack_float2_to_fp16(
                        partial_pair[0], partial_pair[1]
                    )

            num_partial_o_segments = max(
                (cfg.tile_size_q * cfg.headdim * 2 + 2047) // 2048,
                1,
            )
            if cutlass.const_expr(cfg.supports_cluster_smem_reduction):
                self.publish_and_reduce_cluster_swaps_partials(
                    regs_partial_o,
                    logical_h_k_idx,
                    logical_b_idx,
                    logical_kv_idx,
                    q_row_offset,
                    logical_q_group_idx,
                    cta_idx_kv,
                    splits_kv,
                    warp_grp_thread_idx,
                    warp_idx,
                    lane_idx,
                    final_max,
                    reduced_sum,
                    output_pair_regs=output_pair_regs,
                    num_copy_segments=num_partial_o_segments,
                    num_scale_groups=2,
                )
                return

            self.stage_and_copy_swaps_partial_o(
                cfg,
                regs_partial_o,
                logical_kv_idx,
                cta_idx_kv,
                splits_kv,
                q_row_offset,
                logical_q_group_idx,
                warp_grp_thread_idx,
                warp_idx,
                lane_idx,
                output_pair_regs=output_pair_regs,
                num_copy_segments=num_partial_o_segments,
                enable_cluster=False,
                full_prefix=False,
            )

            self.store_split_stats_from_scale_arrays(
                cfg,
                logical_kv_idx,
                cta_idx_kv,
                splits_kv,
                q_row_offset,
                logical_q_group_idx,
                warp_idx,
                lane_idx,
                final_max,
                reduced_sum,
                num_scale_groups=2,
                enable_cluster=False,
                full_prefix=False,
            )

            if cutlass.const_expr(cfg.use_separate_reduction_kernel):
                # The standalone reducer consumes the partial O/stats. Do not
                # also execute the fused in-kernel counter/cluster reduction.
                return

            counter_q_groups = self.multi_cta_counter_q_groups(self.h_r)
            counter_group_idx = logical_kv_idx * counter_q_groups + logical_q_group_idx
            self.reduce_fused_gmem_partials(
                logical_h_k_idx,
                logical_b_idx,
                logical_kv_idx,
                q_row_offset,
                logical_q_group_idx,
                counter_group_idx,
                splits_kv,
                warp_grp_thread_idx,
            )
            return

        logical_h_k_idx, logical_b_idx = logical_head_batch(
            stage_info, self.h_k_idx, self.b_idx
        )
        logical_q_group_idx = resolve_logical_q_group_idx(
            cfg, stage_info, self.q_group_idx
        )
        for scale_idx in cutlass.range_constexpr(num_scale_groups):
            # Direct final-output scales include both the reciprocal softmax
            # denominator and public bmm2_scale. Split partials returned above
            # use only the unnormalized ``exp_scale*`` arrays.
            row_in_tile = (
                Int32((scale_idx // 2) * 8)
                + col_group_idx * Int32(2)
                + Int32(scale_idx % 2)
            )
            output_row = q_tile_output_row_base(cfg, logical_q_group_idx) + row_in_tile
            final_weight = self.final_row_weight(
                logical_h_k_idx,
                logical_b_idx,
                output_row,
                reduced_sum[scale_idx],
                final_max[scale_idx],
                (
                    warp_idx == Int32(0)
                    and lane_idx < Int32(4)
                    and q_row_is_valid_for_seq(
                        cfg,
                        self.h_r,
                        logical_q_group_idx,
                        row_in_tile,
                        self.seq_len_q,
                    )
                ),
            )
            norm_scale = (
                self.staged_output_scale()
                * self.safe_norm_rcp(reduced_sum[scale_idx])
                * final_weight
            )
            final_scale0[scale_idx] = norm_scale * exp_scale0[scale_idx]
            final_scale1[scale_idx] = norm_scale * exp_scale1[scale_idx]

        regs_o = cutlass.Array(
            Int32,
            cfg.num_fp8_output_regs if cfg.use_fp8_output else cfg.num_fp16_output_regs,
            space=cutlass.AddressSpace.rmem,
        )
        # Form the final O registers from the two tail stages using the
        # normalized instance scales.
        if cutlass.const_expr(cfg.use_fp8_output):
            for packed_idx in cutlass.range_constexpr(cfg.num_fp8_output_regs):
                pair_idx0 = packed_idx * 2
                pair_idx1 = pair_idx0 + 1
                src_idx0 = pair_idx0 * 2
                src_idx1 = pair_idx1 * 2
                if cutlass.const_expr(cfg.num_insts_kv == 1):
                    final_pair0 = fmul2(
                        (final_scale0[0], final_scale0[1]),
                        (o0_vals[src_idx0], o0_vals[src_idx0 + 1]),
                    )
                else:
                    final_pair0 = ffma2(
                        (final_scale0[0], final_scale0[1]),
                        (o0_vals[src_idx0], o0_vals[src_idx0 + 1]),
                        fmul2(
                            (final_scale1[0], final_scale1[1]),
                            (o1_vals[src_idx0], o1_vals[src_idx0 + 1]),
                        ),
                    )
                if cutlass.const_expr(cfg.num_insts_kv == 1):
                    final_pair1 = fmul2(
                        (final_scale0[0], final_scale0[1]),
                        (o0_vals[src_idx1], o0_vals[src_idx1 + 1]),
                    )
                else:
                    final_pair1 = ffma2(
                        (final_scale0[0], final_scale0[1]),
                        (o0_vals[src_idx1], o0_vals[src_idx1 + 1]),
                        fmul2(
                            (final_scale1[0], final_scale1[1]),
                            (o1_vals[src_idx1], o1_vals[src_idx1 + 1]),
                        ),
                    )
                regs_o[packed_idx] = pack_float4_to_fp8_e4m3(
                    final_pair0[0],
                    final_pair0[1],
                    final_pair1[0],
                    final_pair1[1],
                )
        else:
            for reg_idx in cutlass.range_constexpr(cfg.num_fp16_output_regs):
                reg_base = reg_idx * 2
                if cutlass.const_expr(cfg.num_insts_kv == 1):
                    final_pair = fmul2(
                        (final_scale0[0], final_scale0[1]),
                        (o0_vals[reg_base], o0_vals[reg_base + 1]),
                    )
                else:
                    final_pair = ffma2(
                        (final_scale0[0], final_scale0[1]),
                        (o0_vals[reg_base], o0_vals[reg_base + 1]),
                        fmul2(
                            (final_scale1[0], final_scale1[1]),
                            (o1_vals[reg_base], o1_vals[reg_base + 1]),
                        ),
                    )
                if cutlass.const_expr(cfg.use_bf16_stage_output):
                    regs_o[reg_idx] = pack_float2_to_bf16(final_pair[0], final_pair[1])
                else:
                    regs_o[reg_idx] = pack_float2_to_fp16(final_pair[0], final_pair[1])

        task_cache = get_task_cache(stage_info)
        warp_grp_thread_idx = task_cache[TASK_CACHE_WARP_GRP_THREAD_IDX]
        if cutlass.const_expr(cfg.use_fp8_output):
            # FP8 output uses transposed 8-bit staging before the final
            # vectorized GMEM copy.
            store_transposed_smem8b(
                self.smem_base_o_i32,
                regs_o.data_ptr().load(
                    count=cfg.num_fp8_output_regs,
                    alignment=4,
                ),
                warp_grp_thread_idx,
                cfg.tile_size_q,
                cfg.swaps_output_head_dim,
                cfg.num_fp8_output_regs,
            )
            cute.arch.fence_view_async_shared()
            prims.barrier_cta_sync(
                self.store_barrier_id,
                thread_count=cfg.correction_barrier_threads,
            )
            logical_h_k_idx, logical_b_idx = logical_head_batch(
                stage_info, self.h_k_idx, self.b_idx
            )
            logical_q_group_idx = resolve_logical_q_group_idx(
                cfg, stage_info, self.q_group_idx
            )
            copy_transposed_smem8b_to_gmem(
                self.smem_base_o_i32,
                self.o_ptr,
                cfg,
                logical_h_k_idx,
                logical_b_idx,
                logical_q_group_idx,
                self.h_r,
                self.num_heads_kv,
                self.seq_len_q,
                self.q_token_offset,
                warp_grp_thread_idx,
                cfg.fp8_copy_can_use_full_tile_fast_path,
            )
            if cutlass.const_expr(cfg.use_persistent_scheduler):
                prims.barrier_cta_sync(
                    self.store_barrier_id,
                    thread_count=cfg.correction_barrier_threads,
                )
        else:
            warp_idx = task_cache[TASK_CACHE_WARP_IDX]
            lane_idx = task_cache[TASK_CACHE_LANE_IDX]
            logical_h_k_idx, logical_b_idx = logical_head_batch(
                stage_info, self.h_k_idx, self.b_idx
            )
            logical_q_group_idx = resolve_logical_q_group_idx(
                cfg, stage_info, self.q_group_idx
            )
            self.stage_fp16_o_regs_to_smem(
                cfg,
                regs_o,
                warp_grp_thread_idx,
                warp_idx,
                lane_idx,
                output_pair_regs=cfg.num_fp16_output_regs,
            )
            num_copy_segments = max(
                (cfg.tile_size_q * cfg.headdim * cfg.o_dtype_bytes + 2047) // 2048,
                1,
            )
            self.copy_staged_fp16_o_to_output(
                cfg,
                logical_h_k_idx,
                logical_b_idx,
                logical_q_group_idx,
                warp_grp_thread_idx,
                warp_idx,
                lane_idx,
                num_copy_segments=num_copy_segments,
            )
            if cutlass.const_expr(cfg.use_persistent_scheduler):
                prims.barrier_cta_sync(
                    self.store_barrier_id,
                    thread_count=cfg.correction_barrier_threads,
                )

    @cute.jit
    def swaps_rescale_o_stage_in_tmem(
        self,
        base_addr: Int32,
        scale_vals: cutlass.Array,
        *,
        q_repeats: Constexpr[int],
        num_o_chunks: Constexpr[int],
        output_f32_regs: Constexpr[int],
    ) -> None:
        """Apply online-softmax correction scales to one Swaps O stage."""
        if cutlass.const_expr(self.cfg.tile_size_q >= 48):
            # Stream one D64 fragment and a query band that divides the tile.
            # Q48 needs 16-row bands; other wide tiles use 32-row bands.
            # This keeps fragment coverage independent of CTA occupancy.
            fragment_repeats = 4 if q_repeats % 4 == 0 else 2
            fragment_regs = fragment_repeats * 4
            for chunk_idx in cutlass.range_constexpr(num_o_chunks):
                for q_slice in cutlass.range_constexpr(q_repeats // fragment_repeats):
                    addr = base_addr + Int32(
                        self.cfg.swaps_o_chunk_tmem_offset(chunk_idx)
                        + q_slice * fragment_repeats * 8
                    )
                    loaded = prims.tcgen05_ld(
                        "16x256b",
                        prims.make_tmem_ptr(addr, Float32),
                        num=fragment_repeats,
                    )
                    cute.arch.fence_view_async_tmem_load()
                    scaled = cutlass.Array(
                        Float32, fragment_regs, space=cutlass.AddressSpace.rmem
                    )
                    for pair_idx in cutlass.range_constexpr(fragment_regs // 2):
                        scale_base = (
                            q_slice * fragment_repeats * 2 + (pair_idx // 2) * 2
                        )
                        pair = fmul2(
                            (scale_vals[scale_base], scale_vals[scale_base + 1]),
                            (loaded[pair_idx * 2], loaded[pair_idx * 2 + 1]),
                        )
                        scaled[pair_idx * 2] = pair[0]
                        scaled[pair_idx * 2 + 1] = pair[1]
                    prims.tcgen05_st(
                        "16x256b",
                        prims.make_tmem_ptr(addr, Float32),
                        cutlass.Vector.from_elements(
                            tuple(scaled[idx] for idx in range(fragment_regs)),
                            Float32,
                        ),
                    )
            prims.tcgen05_wait(kind=prims.Tcgen05Wait.STORE)
            cute.arch.fence_view_async_tmem_store()
            return
        if cutlass.const_expr(
            num_o_chunks * 4 * q_repeats > SWAPS_RESCALE_MAX_LIVE_F32_REGS
        ):
            # H512 TileQ32 holds 8 chunks x 16 = 128 FP32 O values per lane,
            # above correction's 88-register grant, so the load-all form
            # spills on every K/V tile. Stream groups of chunks instead:
            # load, scale and store each group before loading the next. The
            # arithmetic per element is unchanged (bitwise-identical O).
            group_chunks = max(
                SWAPS_RESCALE_MAX_LIVE_F32_REGS // 2 // (4 * q_repeats), 1
            )
            for group_base in cutlass.range_constexpr(0, num_o_chunks, group_chunks):
                group_end = min(group_base + group_chunks, num_o_chunks)
                group_vals = cutlass.Array(
                    Float32,
                    (group_end - group_base) * 4 * q_repeats,
                    space=cutlass.AddressSpace.rmem,
                )
                for chunk_idx in cutlass.range_constexpr(group_base, group_end):
                    loaded = prims.tcgen05_ld(
                        "16x256b",
                        prims.make_tmem_ptr(
                            base_addr
                            + Int32(self.cfg.swaps_o_chunk_tmem_offset(chunk_idx)),
                            Float32,
                        ),
                        num=q_repeats,
                    )
                    for reg_idx in cutlass.range_constexpr(4 * q_repeats):
                        group_vals[
                            (chunk_idx - group_base) * 4 * q_repeats + reg_idx
                        ] = loaded[reg_idx]
                cute.arch.fence_view_async_tmem_load()
                for chunk_idx in cutlass.range_constexpr(group_base, group_end):
                    chunk_scaled = cutlass.Array(
                        Float32, 4 * q_repeats, space=cutlass.AddressSpace.rmem
                    )
                    for reg_pair_idx in cutlass.range_constexpr(2 * q_repeats):
                        scale_base = (reg_pair_idx // 2) * 2
                        reg_base = (chunk_idx - group_base) * 4 * q_repeats + (
                            reg_pair_idx * 2
                        )
                        scaled_pair = fmul2(
                            (
                                scale_vals[scale_base],
                                scale_vals[scale_base + 1],
                            ),
                            (group_vals[reg_base], group_vals[reg_base + 1]),
                        )
                        chunk_scaled[reg_pair_idx * 2] = scaled_pair[0]
                        chunk_scaled[reg_pair_idx * 2 + 1] = scaled_pair[1]
                    self.swaps_store_scaled_o_chunk(
                        base_addr,
                        chunk_idx,
                        chunk_scaled,
                        q_repeats=q_repeats,
                    )
            prims.tcgen05_wait(kind=prims.Tcgen05Wait.STORE)
            cute.arch.fence_view_async_tmem_store()
            return
        o_vals = self.swaps_load_o_stage_chunks(
            base_addr,
            q_repeats=q_repeats,
            num_o_chunks=num_o_chunks,
            output_f32_regs=output_f32_regs,
        )
        for chunk_idx in cutlass.range_constexpr(num_o_chunks):
            chunk_scaled = cutlass.Array(
                Float32, 4 * q_repeats, space=cutlass.AddressSpace.rmem
            )
            for reg_pair_idx in cutlass.range_constexpr(2 * q_repeats):
                global_pair_idx = chunk_idx * (2 * q_repeats) + reg_pair_idx
                scale_base = (reg_pair_idx // 2) * 2
                reg_base = global_pair_idx * 2
                scaled_pair = fmul2(
                    (
                        scale_vals[scale_base],
                        scale_vals[scale_base + 1],
                    ),
                    (o_vals[reg_base], o_vals[reg_base + 1]),
                )
                chunk_scaled[reg_pair_idx * 2] = scaled_pair[0]
                chunk_scaled[reg_pair_idx * 2 + 1] = scaled_pair[1]
            self.swaps_store_scaled_o_chunk(
                base_addr,
                chunk_idx,
                chunk_scaled,
                q_repeats=q_repeats,
            )
        # Complete correction stores before publishing the O stage.
        prims.tcgen05_wait(kind=prims.Tcgen05Wait.STORE)
        cute.arch.fence_view_async_tmem_store()

    @cute.jit
    def swaps_store_scaled_o_chunk(
        self,
        base_addr: Int32,
        chunk_idx: Constexpr[int],
        chunk_scaled: cutlass.Array,
        *,
        q_repeats: Constexpr[int],
    ) -> None:
        """Store one scaled Swaps O chunk back to TMEM."""
        cfg = self.cfg
        scaled_vec = cutlass.Vector.from_elements(
            tuple(chunk_scaled[idx] for idx in range(4 * q_repeats)), Float32
        )
        prims.tcgen05_st(
            "16x256b",
            prims.make_tmem_ptr(
                base_addr + Int32(cfg.swaps_o_chunk_tmem_offset(chunk_idx)),
                Float32,
            ),
            scaled_vec,
        )

    @cute.jit
    def swaps_wide_tail_epilogue(
        self,
        stage_info: StageInfo,
        *,
        tail_o_stage_idx_0: Int32,
        tail_o_stage_idx_1: Int32,
        inst0_new_max_arr: cutlass.Array,
        inst0_sum_arr: cutlass.Array,
        inst1_new_max_arr: cutlass.Array,
        inst1_sum_arr: cutlass.Array,
        tmem_row_base: Int32,
        o_base_col: Constexpr[int],
        q_repeats: Constexpr[int],
        num_scale_groups: Constexpr[int],
        output_pair_regs: Constexpr[int],
        output_f32_regs: Constexpr[int],
        num_o_chunks: Constexpr[int],
    ) -> None:
        """Finish the SwapsMmaAb TileSizeQ 16/32 tail stage."""
        cfg = self.cfg
        task_cache = get_task_cache(stage_info)
        warp_grp_thread_idx = task_cache[TASK_CACHE_WARP_GRP_THREAD_IDX]
        # Tail ProdWork: combine inst0 and inst1 stats, reduce the
        # final denominator across correction warps, then normalize
        # and output the final O tile.
        final_max = cutlass.Array(
            Float32, num_scale_groups, space=cutlass.AddressSpace.rmem
        )
        final_sum = cutlass.Array(
            Float32, num_scale_groups, space=cutlass.AddressSpace.rmem
        )
        exp_scale0 = cutlass.Array(
            Float32, num_scale_groups, space=cutlass.AddressSpace.rmem
        )
        exp_scale1 = cutlass.Array(
            Float32, num_scale_groups, space=cutlass.AddressSpace.rmem
        )
        reduced_sum = cutlass.Array(
            Float32, num_scale_groups, space=cutlass.AddressSpace.rmem
        )
        final_scale0 = cutlass.Array(
            Float32, num_scale_groups, space=cutlass.AddressSpace.rmem
        )
        final_scale1 = cutlass.Array(
            Float32, num_scale_groups, space=cutlass.AddressSpace.rmem
        )

        warp_idx = task_cache[TASK_CACHE_WARP_IDX]
        lane_idx = task_cache[TASK_CACHE_LANE_IDX]
        col_group_idx = warp_grp_thread_idx & Int32(0x3)
        for scale_base in cutlass.range_constexpr(0, num_scale_groups, 2):
            final_sum_pair_arr = cutlass.Array(
                Float32, 2, space=cutlass.AddressSpace.rmem
            )
            # Merge the two softmax instances with the standard
            # log-sum-exp correction. Some tail stages can be inactive,
            # so skip entries whose max is still the sentinel value.
            for pair_idx in cutlass.range_constexpr(2):
                scale_idx = scale_base + pair_idx
                inst0_max = inst0_new_max_arr[scale_idx]
                inst1_max = inst1_new_max_arr[scale_idx]
                uses_inst0 = inst0_max != neg_max_f32()
                uses_inst1 = False
                if cutlass.const_expr(cfg.num_insts_kv != 1):
                    uses_inst1 = inst1_max != neg_max_f32()

                final_max_val = neg_max_f32()
                if uses_inst0:
                    final_max_val = inst0_max
                if uses_inst1:
                    final_max_val = cute.math.max(final_max_val, inst1_max, ftz=True)

                exp_scale0_val = Float32(0.0)
                exp_scale1_val = Float32(0.0)
                final_sum_val = Float32(0.0)
                if uses_inst0:
                    exp_scale0_val = cute.math.exp2(
                        self.scale_softmax_log2 * (inst0_max - final_max_val),
                        fastmath=True,
                    )
                    final_sum_val += inst0_sum_arr[scale_idx] * exp_scale0_val
                if uses_inst1:
                    exp_scale1_val = cute.math.exp2(
                        self.scale_softmax_log2 * (inst1_max - final_max_val),
                        fastmath=True,
                    )
                    final_sum_val += inst1_sum_arr[scale_idx] * exp_scale1_val

                final_max[scale_idx] = final_max_val
                exp_scale0[scale_idx] = exp_scale0_val
                exp_scale1[scale_idx] = exp_scale1_val
                final_sum_pair_arr[pair_idx] = final_sum_val

            final_sum_pair = self.warp_reduce_col_group_sum_pair(
                (final_sum_pair_arr[0], final_sum_pair_arr[1])
            )
            final_sum[scale_base] = final_sum_pair[0]
            final_sum[scale_base + 1] = final_sum_pair[1]

        warp_store_base = warp_idx * Int32(
            4 * num_scale_groups
        ) + col_group_idx * Int32(num_scale_groups)
        if lane_idx < Int32(4):
            # Store one warp partial per column group. The following CTA
            # barrier and reload combine the four correction warps for the
            # final denominator.
            self.sum_scratch.store(
                cutlass.Vector.from_elements(
                    tuple(final_sum[idx] for idx in range(num_scale_groups)), Float32
                ),
                warp_store_base,
                alignment=16,
            )
        prims.barrier_cta_sync(
            self.sum_barrier_id,
            thread_count=cfg.correction_barrier_threads,
        )

        reduce_base = col_group_idx * Int32(num_scale_groups)
        reduced_vec = self.sum_scratch.load(
            reduce_base,
            vector_size=num_scale_groups,
            alignment=16,
        )
        for scale_idx in cutlass.range_constexpr(num_scale_groups):
            reduced_sum[scale_idx] = reduced_vec[scale_idx]
        for warp_offset in cutlass.range_constexpr(1, 4):
            # Combine the four warp partials for this column group.
            other_vec = self.sum_scratch.load(
                reduce_base + warp_offset * Int32(4 * num_scale_groups),
                vector_size=num_scale_groups,
                alignment=16,
            )
            for scale_base in cutlass.range_constexpr(0, num_scale_groups, 2):
                reduced_pair = fadd2(
                    (
                        reduced_sum[scale_base],
                        reduced_sum[scale_base + 1],
                    ),
                    (other_vec[scale_base], other_vec[scale_base + 1]),
                )
                reduced_sum[scale_base] = reduced_pair[0]
                reduced_sum[scale_base + 1] = reduced_pair[1]

        base_addr0 = self.swaps_o_stage_base_addr(
            tmem_row_base, o_base_col, tail_o_stage_idx_0
        )
        base_addr1 = self.swaps_o_stage_base_addr(
            tmem_row_base, o_base_col, tail_o_stage_idx_1
        )
        if cutlass.const_expr(cfg.tile_size_q >= 48):
            self.stream_swaps_tail_o(
                stage_info, base_addr0, final_max, reduced_sum, exp_scale0
            )
            return
        if cutlass.const_expr(cfg.num_insts_kv == 1):
            o0_vals = self.swaps_load_o_stage_chunks(
                base_addr0,
                q_repeats=q_repeats,
                num_o_chunks=num_o_chunks,
                output_f32_regs=output_f32_regs,
            )
            o1_vals = o0_vals
        else:
            o0_vals, o1_vals = self.swaps_load_two_o_stage_chunks(
                base_addr0,
                base_addr1,
                q_repeats=q_repeats,
                num_o_chunks=num_o_chunks,
                output_f32_regs=output_f32_regs,
            )
        if cutlass.const_expr(cfg.permutes_nvfp4_v_rows):
            self.restore_permuted_v_rows(o0_vals, output_f32_regs)
            if cutlass.const_expr(cfg.num_insts_kv != 1):
                self.restore_permuted_v_rows(o1_vals, output_f32_regs)

        if cutlass.const_expr(cfg.use_split_kv):
            # Split-KV tail: separate reduction stores normalized 16-bit O
            # plus log2-LSE; fused GMEM/cluster retains unnormalized O plus
            # max/sum state.
            # Fused GMEM/CGA divides FP8-Q partials by the E4M3 P quantization
            # scale before narrowing; other fused partials remain unnormalized.
            logical_h_k_idx, logical_b_idx = logical_head_batch(
                stage_info, self.h_k_idx, self.b_idx
            )
            logical_q_group_idx = resolve_logical_q_group_idx(
                cfg, stage_info, self.q_group_idx
            )
            q_row_offset = q_tile_output_row_base(cfg, logical_q_group_idx)
            logical_kv_idx = logical_b_idx * self.num_heads_kv + logical_h_k_idx
            splits_kv = self.runtime_splits_kv(stage_info)
            cta_idx_kv = logical_cta_kv_idx(cfg, stage_info)

            if cutlass.const_expr(cfg.use_separate_reduction_kernel or cfg.use_fp8_pv):
                for scale_idx in cutlass.range_constexpr(num_scale_groups):
                    norm_scale = self.split_partial_scale(reduced_sum[scale_idx])
                    final_scale0[scale_idx] = norm_scale * exp_scale0[scale_idx]
                    final_scale1[scale_idx] = norm_scale * exp_scale1[scale_idx]

            regs_partial_o = cutlass.Array(
                Int32, output_pair_regs, space=cutlass.AddressSpace.rmem
            )
            for pair_idx in cutlass.range_constexpr(output_pair_regs):
                # Separate reduction includes this split's reciprocal sum;
                # fused reduction delays normalization until the final merge.
                # FP8-P fused reduction removes the P quantization scale so
                # the unnormalized numerator fits the 16-bit scratch.
                scale_base = ((pair_idx % (2 * q_repeats)) // 2) * 2
                reg_base = pair_idx * 2
                partial_scale0 = (
                    (final_scale0[scale_base], final_scale0[scale_base + 1])
                    if cutlass.const_expr(
                        cfg.use_separate_reduction_kernel or cfg.use_fp8_pv
                    )
                    else (exp_scale0[scale_base], exp_scale0[scale_base + 1])
                )
                partial_scale1 = (
                    (final_scale1[scale_base], final_scale1[scale_base + 1])
                    if cutlass.const_expr(
                        cfg.use_separate_reduction_kernel or cfg.use_fp8_pv
                    )
                    else (exp_scale1[scale_base], exp_scale1[scale_base + 1])
                )
                if cutlass.const_expr(cfg.num_insts_kv == 1):
                    partial_pair = fmul2(
                        partial_scale0,
                        (o0_vals[reg_base], o0_vals[reg_base + 1]),
                    )
                else:
                    partial_pair = ffma2(
                        partial_scale0,
                        (o0_vals[reg_base], o0_vals[reg_base + 1]),
                        fmul2(
                            partial_scale1,
                            (o1_vals[reg_base], o1_vals[reg_base + 1]),
                        ),
                    )
                if cutlass.const_expr(cfg.use_separate_reduction_kernel):
                    regs_partial_o[pair_idx] = self.pack_separate_partial_o_pair(
                        partial_pair[0], partial_pair[1]
                    )
                elif cutlass.const_expr(cfg.use_bf16_output and not cfg.use_fp8_output):
                    regs_partial_o[pair_idx] = pack_float2_to_bf16(
                        partial_pair[0], partial_pair[1]
                    )
                else:
                    regs_partial_o[pair_idx] = pack_float2_to_fp16(
                        partial_pair[0], partial_pair[1]
                    )

            num_copy_segments = max(
                (cfg.tile_size_q * cfg.headdim * 2 + 2047) // 2048,
                1,
            )
            if cutlass.const_expr(cfg.supports_cluster_smem_reduction):
                self.publish_and_reduce_cluster_swaps_partials(
                    regs_partial_o,
                    logical_h_k_idx,
                    logical_b_idx,
                    logical_kv_idx,
                    q_row_offset,
                    logical_q_group_idx,
                    cta_idx_kv,
                    splits_kv,
                    warp_grp_thread_idx,
                    warp_idx,
                    lane_idx,
                    final_max,
                    reduced_sum,
                    output_pair_regs=output_pair_regs,
                    num_copy_segments=num_copy_segments,
                    num_scale_groups=num_scale_groups,
                )
                return

            self.stage_and_copy_swaps_partial_o(
                cfg,
                regs_partial_o,
                logical_kv_idx,
                cta_idx_kv,
                splits_kv,
                q_row_offset,
                logical_q_group_idx,
                warp_grp_thread_idx,
                warp_idx,
                lane_idx,
                output_pair_regs=output_pair_regs,
                num_copy_segments=num_copy_segments,
                enable_cluster=False,
                full_prefix=False,
            )

            self.store_split_stats_from_scale_arrays(
                cfg,
                logical_kv_idx,
                cta_idx_kv,
                splits_kv,
                q_row_offset,
                logical_q_group_idx,
                warp_idx,
                lane_idx,
                final_max,
                reduced_sum,
                num_scale_groups=num_scale_groups,
                enable_cluster=False,
                full_prefix=False,
            )

            if cutlass.const_expr(cfg.use_separate_reduction_kernel):
                # The standalone reducer consumes the partial O/stats above;
                # do not enter the in-kernel completion/election protocol.
                return

            counter_q_groups = self.multi_cta_counter_q_groups(self.h_r)
            counter_group_idx = logical_kv_idx * counter_q_groups + logical_q_group_idx
            self.reduce_fused_gmem_partials(
                logical_h_k_idx,
                logical_b_idx,
                logical_kv_idx,
                q_row_offset,
                logical_q_group_idx,
                counter_group_idx,
                splits_kv,
                warp_grp_thread_idx,
            )
            return

        logical_h_k_idx, logical_b_idx = logical_head_batch(
            stage_info, self.h_k_idx, self.b_idx
        )
        logical_q_group_idx = resolve_logical_q_group_idx(
            cfg, stage_info, self.q_group_idx
        )
        for scale_idx in cutlass.range_constexpr(num_scale_groups):
            # Direct final-output scales include both the reciprocal softmax
            # denominator and public bmm2_scale. Split partials returned above
            # use only the unnormalized ``exp_scale*`` arrays.
            row_in_tile = (
                Int32((scale_idx // 2) * 8)
                + col_group_idx * Int32(2)
                + Int32(scale_idx % 2)
            )
            output_row = q_tile_output_row_base(cfg, logical_q_group_idx) + row_in_tile
            final_weight = self.final_row_weight(
                logical_h_k_idx,
                logical_b_idx,
                output_row,
                reduced_sum[scale_idx],
                final_max[scale_idx],
                (
                    warp_idx == Int32(0)
                    and lane_idx < Int32(4)
                    and q_row_is_valid_for_seq(
                        cfg,
                        self.h_r,
                        logical_q_group_idx,
                        row_in_tile,
                        self.seq_len_q,
                    )
                ),
            )
            norm_scale = (
                self.staged_output_scale()
                * self.safe_norm_rcp(reduced_sum[scale_idx])
                * final_weight
            )
            final_scale0[scale_idx] = norm_scale * exp_scale0[scale_idx]
            final_scale1[scale_idx] = norm_scale * exp_scale1[scale_idx]

        regs_o = cutlass.Array(
            Int32,
            cfg.num_fp8_output_regs if cfg.use_fp8_output else output_pair_regs,
            space=cutlass.AddressSpace.rmem,
        )
        if cutlass.const_expr(cfg.use_fp8_output):
            # Fold and pack two adjacent pairs immediately. Keeping a second
            # full FP32 output array live increases peak register pressure and
            # spilling before the transposed STSM.
            for packed_idx in cutlass.range_constexpr(cfg.num_fp8_output_regs):
                pair_idx0 = packed_idx * 2
                pair_idx1 = pair_idx0 + 1
                scale_base0 = ((pair_idx0 % (2 * q_repeats)) // 2) * 2
                scale_base1 = ((pair_idx1 % (2 * q_repeats)) // 2) * 2
                reg_base0 = pair_idx0 * 2
                reg_base1 = pair_idx1 * 2
                if cutlass.const_expr(cfg.num_insts_kv == 1):
                    final_pair0 = fmul2(
                        (final_scale0[scale_base0], final_scale0[scale_base0 + 1]),
                        (o0_vals[reg_base0], o0_vals[reg_base0 + 1]),
                    )
                else:
                    final_pair0 = ffma2(
                        (final_scale0[scale_base0], final_scale0[scale_base0 + 1]),
                        (o0_vals[reg_base0], o0_vals[reg_base0 + 1]),
                        fmul2(
                            (
                                final_scale1[scale_base0],
                                final_scale1[scale_base0 + 1],
                            ),
                            (o1_vals[reg_base0], o1_vals[reg_base0 + 1]),
                        ),
                    )
                if cutlass.const_expr(cfg.num_insts_kv == 1):
                    final_pair1 = fmul2(
                        (final_scale0[scale_base1], final_scale0[scale_base1 + 1]),
                        (o0_vals[reg_base1], o0_vals[reg_base1 + 1]),
                    )
                else:
                    final_pair1 = ffma2(
                        (final_scale0[scale_base1], final_scale0[scale_base1 + 1]),
                        (o0_vals[reg_base1], o0_vals[reg_base1 + 1]),
                        fmul2(
                            (
                                final_scale1[scale_base1],
                                final_scale1[scale_base1 + 1],
                            ),
                            (o1_vals[reg_base1], o1_vals[reg_base1 + 1]),
                        ),
                    )
                # bmm2_scale is already folded into ``final_scale*`` above.
                regs_o[packed_idx] = pack_float4_to_fp8_e4m3(
                    final_pair0[0],
                    final_pair0[1],
                    final_pair1[0],
                    final_pair1[1],
                )
        else:
            for pair_idx in cutlass.range_constexpr(output_pair_regs):
                # non-split-KV path: combine inst0/inst1 O and pack directly
                # to the final output dtype.
                scale_base = ((pair_idx % (2 * q_repeats)) // 2) * 2
                reg_base = pair_idx * 2
                if cutlass.const_expr(cfg.num_insts_kv == 1):
                    final_pair = fmul2(
                        (final_scale0[scale_base], final_scale0[scale_base + 1]),
                        (o0_vals[reg_base], o0_vals[reg_base + 1]),
                    )
                else:
                    final_pair = ffma2(
                        (final_scale0[scale_base], final_scale0[scale_base + 1]),
                        (o0_vals[reg_base], o0_vals[reg_base + 1]),
                        fmul2(
                            (
                                final_scale1[scale_base],
                                final_scale1[scale_base + 1],
                            ),
                            (o1_vals[reg_base], o1_vals[reg_base + 1]),
                        ),
                    )
                if cutlass.const_expr(cfg.use_bf16_stage_output):
                    regs_o[pair_idx] = pack_float2_to_bf16(final_pair[0], final_pair[1])
                else:
                    regs_o[pair_idx] = pack_float2_to_fp16(final_pair[0], final_pair[1])

        warp_idx = task_cache[TASK_CACHE_WARP_IDX]
        lane_idx = task_cache[TASK_CACHE_LANE_IDX]
        if cutlass.const_expr(cfg.use_fp8_output):
            # FP8 final output is staged with transposed 8-bit
            # STSM and then copied to GMEM as contiguous vectors. This two-step
            # layout is required because correction registers are in MMA
            # fragment order, not output row-major order.
            store_transposed_smem8b(
                self.smem_base_o_i32,
                regs_o.data_ptr().load(
                    count=cfg.num_fp8_output_regs,
                    alignment=4,
                ),
                warp_grp_thread_idx,
                cfg.tile_size_q,
                cfg.swaps_output_head_dim,
                cfg.num_fp8_output_regs,
            )
            cute.arch.fence_view_async_shared()
            prims.barrier_cta_sync(
                self.store_barrier_id,
                thread_count=cfg.correction_barrier_threads,
            )

            logical_h_k_idx, logical_b_idx = logical_head_batch(
                stage_info, self.h_k_idx, self.b_idx
            )
            logical_q_group_idx = resolve_logical_q_group_idx(
                cfg, stage_info, self.q_group_idx
            )
            copy_transposed_smem8b_to_gmem(
                self.smem_base_o_i32,
                self.o_ptr,
                cfg,
                logical_h_k_idx,
                logical_b_idx,
                logical_q_group_idx,
                self.h_r,
                self.num_heads_kv,
                self.seq_len_q,
                self.q_token_offset,
                warp_grp_thread_idx,
                cfg.fp8_copy_can_use_full_tile_fast_path,
            )
            if cutlass.const_expr(cfg.use_persistent_scheduler):
                prims.barrier_cta_sync(
                    self.store_barrier_id,
                    thread_count=cfg.correction_barrier_threads,
                )
            return

        logical_h_k_idx, logical_b_idx = logical_head_batch(
            stage_info, self.h_k_idx, self.b_idx
        )
        logical_q_group_idx = resolve_logical_q_group_idx(
            cfg, stage_info, self.q_group_idx
        )
        self.stage_fp16_o_regs_to_smem(
            cfg,
            regs_o,
            warp_grp_thread_idx,
            warp_idx,
            lane_idx,
            output_pair_regs=output_pair_regs,
        )
        num_copy_segments = max(
            (cfg.tile_size_q * cfg.headdim * cfg.o_dtype_bytes + 2047) // 2048,
            1,
        )
        self.copy_staged_fp16_o_to_output(
            cfg,
            logical_h_k_idx,
            logical_b_idx,
            logical_q_group_idx,
            warp_grp_thread_idx,
            warp_idx,
            lane_idx,
            num_copy_segments=num_copy_segments,
        )
        if cutlass.const_expr(cfg.use_persistent_scheduler):
            prims.barrier_cta_sync(
                self.store_barrier_id,
                thread_count=cfg.correction_barrier_threads,
            )
        return

    @cute.jit
    def sync_gmem_split_reducers(
        self,
        counter_group_idx: Int32,
        splits_kv: Int32,
        warp_grp_thread_idx: Int32,
    ) -> Int32:
        """Return the arrival-ranked owner index for GMEM split-KV reduction."""
        cfg = self.cfg
        # All correction lanes must finish publishing this CTA's partial O/stats
        # before lane 0 participates in the global completion counter.
        prims.barrier_cta_sync(
            self.store_barrier_id,
            thread_count=cfg.correction_barrier_threads,
        )
        counter_ptr = cutlass.inttoptr(
            self.split_kv_counter_ptr.toint()
            + cutlass.Int64(counter_group_idx * Int32(4)),
            mem_space=1,
            dtype=Uint32,
        )
        # Warp 0 of the correction group takes the ticket as a whole warp:
        # lane 0 issues the atomic, the result is shuffled to every lane and
        # marked uniform, and the wait spins warp-wide on a uniform value.
        # A single-lane atomic + spin loop + SMEM broadcast here leaves ptxas
        # unable to prove warp convergence for the rest of the kernel. It then
        # wraps every tcgen05 MMA of the (unrelated) MMA warp in
        # BRA.DIV/ELECT/VOTEU/R2UR.BROADCAST, costing ~30% of an MMA-issue-bound
        # mainloop (FlashInfer #9602).
        ticket_warp = cute.arch.make_warp_uniform(warp_grp_thread_idx // Int32(32))
        ticket_lane = warp_grp_thread_idx % Int32(32)
        if ticket_warp == Int32(0):
            old_complete = Int32(0)
            if ticket_lane == Int32(0):
                inc_limit = prims.mov_b32(splits_kv - Int32(1), target_type=Uint32)
                old_complete = prims.mov_b32(
                    prims.atomicrmw(
                        prims.AtomicOp.INC,
                        counter_ptr,
                        inc_limit,
                        mem_order=prims.MemOrder.ACQ_REL,
                        syncscope=prims.MemScope.GPU,
                    ),
                    target_type=Int32,
                )
            old_complete = warp_broadcast_i32(old_complete, 0)
            # Global wrapping INC counts split-CTA completion. Map arrivals in
            # reverse order so the last publisher becomes owner 0 instead of
            # handing reduction back to a fixed logical CTA. Non-owners can
            # leave immediately. If multiple row-slice owners are needed, only
            # the earlier owner arrivals wait for the last arrival to publish
            # every split and wrap the counter to zero.
            reducer_cta_idx = splits_kv - Int32(1) - old_complete
            if reducer_cta_idx < Int32(
                cfg.cluster_reduction_num_owner_ctas
            ) and old_complete < splits_kv - Int32(1):
                pending = Int32(1)
                while pending != Int32(0):
                    # Lanes may sample the counter on either side of the last
                    # arrival's wrap, so branch on lane 0's sample only.
                    pending = warp_broadcast_i32(
                        prims.mov_b32(
                            prims.load_ext(
                                counter_ptr,
                                order=prims.MemOrder.ACQUIRE,
                                scope=prims.MemScope.GPU,
                            ),
                            target_type=Int32,
                        ),
                        0,
                    )
            if ticket_lane == Int32(0):
                self.gmem_reducer_rank.store(reducer_cta_idx, 0, alignment=4)
            cute.arch.sync_warp()
        # Broadcast the arrival-ranked owner and, for owner CTAs, make the
        # all-arrived state visible before reading split partials.
        prims.barrier_cta_sync(
            self.store_barrier_id,
            thread_count=cfg.correction_barrier_threads,
        )
        return cute.arch.make_warp_uniform(self.gmem_reducer_rank.load(0, alignment=4))

    @cute.jit
    def warp_can_skip_o_correction(
        self,
        lane_scales_are_identity: cutlass.Boolean,
    ) -> cutlass.Boolean:
        """Return true only when every lane can leave its O fragment unchanged."""
        _ = self
        return prims.vote_sync(
            cute.arch.FULL_MASK,
            lane_scales_are_identity,
            prims.VoteSync.ALL,
        )

    @cute.jit
    def warp_reduce_col_group_sum_pair(
        self, sum_pair: tuple[Float32, Float32]
    ) -> tuple[Float32, Float32]:
        """Reduce two scale sums across lanes in one correction column group."""
        _ = self
        for shfl_idx in cutlass.range_constexpr(3):
            shfl_mask = 16 >> shfl_idx
            other_pair = (
                Float32(
                    prims.shfl_sync(
                        thread_mask=0xFFFFFFFF,
                        val=sum_pair[0],
                        offset=shfl_mask,
                        mask_and_clamp=0x1F,
                        kind=prims.Shfl.BFLY,
                    )
                ),
                Float32(
                    prims.shfl_sync(
                        thread_mask=0xFFFFFFFF,
                        val=sum_pair[1],
                        offset=shfl_mask,
                        mask_and_clamp=0x1F,
                        kind=prims.Shfl.BFLY,
                    )
                ),
            )
            sum_pair = fadd2(sum_pair, other_pair)
        return sum_pair

    @cute.jit
    def zero_o_vec8(self) -> cutlass.Array:
        """Return a zero-initialized 8-element O accumulator fragment."""
        _ = self
        output_vals = cutlass.Array(Float32, 8, space=cutlass.AddressSpace.rmem)
        for elem_idx in cutlass.range_constexpr(8):
            output_vals[elem_idx] = Float32(0.0)
        return output_vals
