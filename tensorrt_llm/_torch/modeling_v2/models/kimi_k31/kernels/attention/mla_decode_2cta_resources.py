# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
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
"""Resource definitions for the throughput 2CTA MLA decode TS kernel.

Based on
``tensorrt_llm/_torch/attention/backends/prims_ts/kernels/mla_decode/throughput_2cta/resources.py``; unused code removed
(the never-read softmax row-max / row-sum state).

Resource classes matching the throughput 2CTA pipeline structure:

GMEM/register resources (not pipelined)
----------------------------------------
- PageOffsetWindowResource: sparse KV row IDs staged in a shared ring

SMEM resources (pipelined)
--------------------------
- SmemQResource     : TmaUmmaAsync(1 stage),   LoadTma -> Mma
- SmemKVResource    : TmaUmmaAsync(7 stages), LoadTma -> Mma

SMEM/TMEM resources (pipelined)
-------------------------------
- SmemPResource     : UmmaConsumerAsync(2 stages), SoftmaxTask -> MmaTask
- TmemSResource     : UmmaProducerAsync(2 stages), MmaTask -> SoftmaxTask
- TmemCorrResource  : Async(2 stages),              SoftmaxTask -> CorrectionTask
- TmemOResource     : UmmaProducerAsync(1 stage),   MmaTask -> CorrectionTask

Output
------
- GmemOResource     : Direct stores, or Async(2 stages) Correction -> TMA -> GMEM
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar

import cutlass
from cutlass import Boolean, Float32, Int16, Int32, Int64, cute
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.enums import WorkAttr
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    StageInfo,
    TaskLocalVariable,
    WorkQueue,
    consumer_work,
    producer_work,
)

from tensorrt_llm._torch.attention.backends.prims_ts.device.task import TS_TREE_WALKING_TASK

from .mla_decode_2cta_config import V_SMEM_K_BLOCK_TOKENS, V_TMA_LATENT_ELEMENTS, MlaDecodeConfig
from .mla_decode_2cta_scheduler import (
    MLAStaticTileScheduler,
    MLAStaticTileSchedulerParams,
    divmod_constexpr_power_of_two_or_fdd,
)
from .mla_decode_helpers_gather import (
    CachedSparseMask,
    SparseKVIndices,
    cache_sparse_source_lengths,
    gather4_uniform_quad_slices,
    load_sparse_quad,
)
from .mla_decode_helpers_math import (
    EPILOGUE_COLUMN_GROUP_SHIFT,
    EPILOGUE_ROW_MASK,
    EPILOGUE_THREAD_TILE_MASK,
    EPILOGUE_THREAD_TILE_THREADS,
    FP8_OUTPUT_VECTOR_ELEMENTS,
    LN_2,
    LOG2_E,
    TCGEN05_32B_REGS_PER_LOAD,
    TCGEN05_32B_SHAPE,
    TMA_GATHER_ROWS,
    WARP_LANE_SHIFT,
    MaskType,
    add_packed_f32x2,
    ceil_div,
    final_lse,
    fma_packed_f32x2,
    fmax_f32,
    fp8_log2_p_scale,
    fp8_p_scale_rcp,
    kv_tile_needs_right_mask,
    mma_k_step_for_qkv,
    mma_kind_for_qkv,
    mul_packed_f32x2,
    output_dtype,
    p_desc_layout,
    p_desc_leading_byte_offset,
    p_desc_stride_byte_offset,
    qk_desc_layout,
    qk_desc_layout_for_head_dim,
    qk_desc_leading_byte_offset,
    qk_desc_leading_byte_offset_for_head_dim,
    qk_desc_stride_byte_offset,
    qk_desc_stride_byte_offset_for_head_dim,
    qkv_dtype,
    qkv_major_k_stride_bytes_for,
)
from .mla_decode_helpers_schedule import (
    flat_query_row_state,
    query_batch_bounds,
    runtime_flat_query_tile_has_rows,
)


def _install_task_local_specs(resource: object, specs: tuple[tuple, ...]) -> None:
    """Install TaskLocalVariable fields declared by resource classes."""
    for spec in specs:
        field_name, dtype, default, docs = spec[:4]
        runtime_slot_name = spec[4] if len(spec) > 4 else None
        object.__setattr__(
            resource,
            field_name,
            TaskLocalVariable(
                dtype=dtype,
                default=default,
                docs=docs,
                runtime_slot_name=runtime_slot_name,
            ),
        )


@dataclass(kw_only=True)
class HighThroughputMlaResource(MemoryResource):
    """Base class that binds captured-schedule task-local variables."""

    _task_local_specs: ClassVar[tuple[tuple, ...]] = ()

    def __post_init__(self) -> None:
        _install_task_local_specs(self, self._task_local_specs)


# =====================================================================
# WorkThrottleBarrierResource — Cluster-safe CLC scheduler pacing
# =====================================================================


# =====================================================================
# MlaWorkQueue — Persistent tile scheduler for MLA decode
# =====================================================================


class MlaTsWorkTileInfo:
    """MLA work tile with scalar fields for TS persistent loop carry.

    Besides the scheduler coordinate, cache the per-tile K-domain values that
    hot resource paths need. Each persistent warp loop computes the K domain
    once and passes the derived indices to the page-offset, TMA, MMA, and
    softmax bodies.
    """

    @cute.jit
    def __init__(
        self,
        tile_idx,
        is_valid,
        k_len=0,
        k_tile_count=0,
        k_index_base=0,
    ):
        """Initialize the staged tile coordinate and cached K-domain metadata."""
        cluster_idx, seq_q_idx, batch_idx, split_kv_idx = tile_idx
        self._cluster_idx = Int32(cluster_idx)
        self._seq_q_idx = Int32(seq_q_idx)
        self._batch_idx = Int32(batch_idx)
        self._split_kv_idx = Int32(split_kv_idx)
        self._is_valid = Boolean(is_valid)
        self._k_len = Int32(k_len)
        self._k_tile_count = Int32(k_tile_count)
        self._k_index_base = Int32(k_index_base)

    @property
    @cute.jit
    def tile_idx(self):
        """Return the scheduler tile coordinate tuple."""
        return (
            self._cluster_idx,
            self._seq_q_idx,
            self._batch_idx,
            self._split_kv_idx,
        )

    @property
    @cute.jit
    def is_valid_tile(self):
        """Return whether this tile participates in the current launch."""
        return self._is_valid

    @property
    @cute.jit
    def k_len(self):
        """Return the request's graph-live K length for this tile."""
        return self._k_len

    @property
    @cute.jit
    def k_tile_count(self):
        """Return the number of K tiles assigned to this work tile."""
        return self._k_tile_count

    @property
    @cute.jit
    def k_index_base(self):
        """Return the first K tile index owned by this work tile."""
        return self._k_index_base

    @cute.jit
    def update_from(self, other) -> None:
        """Replace this tile info with another tile info object."""
        cluster_idx, seq_q_idx, batch_idx, split_kv_idx = other.tile_idx
        self._cluster_idx = cluster_idx
        self._seq_q_idx = seq_q_idx
        self._batch_idx = batch_idx
        self._split_kv_idx = split_kv_idx
        self._is_valid = Boolean(other.is_valid_tile)
        self._k_len = Int32(other.k_len)
        self._k_tile_count = Int32(other.k_tile_count)
        self._k_index_base = Int32(other.k_index_base)

    def __extract_mlir_values__(self):
        """Extract scalar MLIR values for value-type lowering."""
        values = cutlass.extract_mlir_values(self._cluster_idx)
        values += cutlass.extract_mlir_values(self._seq_q_idx)
        values += cutlass.extract_mlir_values(self._batch_idx)
        values += cutlass.extract_mlir_values(self._split_kv_idx)
        values += cutlass.extract_mlir_values(self._is_valid)
        values += cutlass.extract_mlir_values(self._k_len)
        values += cutlass.extract_mlir_values(self._k_tile_count)
        values += cutlass.extract_mlir_values(self._k_index_base)
        return values


@dataclass(kw_only=True)
class MlaWorkQueue(WorkQueue):
    """WorkQueue that preserves MLA coordinates for static or CLC scheduling.

    Static scheduling uses ``MLAStaticTileScheduler`` directly.  BF16 CLC
    scheduling uses the public CUTLASS ``WorkQueue`` implementation, then maps
    its cluster response ``(cluster_rank, 0, linear_cluster)`` back to MLA's
    ``(cluster_rank, s_idx, b_idx, split_kv_idx)`` coordinate.  Both modes feed
    the same K-domain cache and task-local value type.

    ``tile_sched_params`` is the ``MLAStaticTileSchedulerParams`` object created
    by the kernel.
    """

    tile_sched_params: Any = None
    cache_seqs: Any = None  # cache_seqs tensor for k_tile_count
    split_kv: Any = None  # maximum split slots in the launch
    block_split_kvs: Any = None  # optional per-batch split caps
    is_var_split_kv: cutlass.Constexpr[bool] = False
    cfg: Any = None  # MlaDecodeConfig for tile sizes
    static_split_kv: cutlass.Constexpr = None
    static_seq_len_k: cutlass.Constexpr = None
    cu_seqlens_q: Any = None
    logical_num_heads_q: cutlass.Constexpr[int] = 128
    logical_seq_len_q: Int32 = 1
    static_problem_shape_b: cutlass.Constexpr[int] = None
    static_problem_shape_s: cutlass.Constexpr[int] = None
    use_clc_dynamic: cutlass.Constexpr[bool] = False
    work_tile: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    skip_work_tile: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()

    def __init__(
        self,
        tile_sched_params,
        cache_seqs=None,
        split_kv=None,
        block_split_kvs=None,
        is_var_split_kv=False,
        cfg=None,
        static_split_kv=None,
        static_seq_len_k=None,
        cu_seqlens_q=None,
        logical_num_heads_q=128,
        logical_seq_len_q=1,
        static_problem_shape_b=None,
        static_problem_shape_s=None,
        use_clc_dynamic=False,
        tile_scheduler_config=None,
        **kwargs,
    ):
        self.use_clc_dynamic = use_clc_dynamic
        # The custom static scheduler does not use TileSchedulerConfig.
        MemoryResource.__init__(self, **kwargs)
        self.tile_scheduler_config = None
        self.tile_sched_params = tile_sched_params
        self.cache_seqs = cache_seqs
        self.split_kv = split_kv
        self.block_split_kvs = block_split_kvs
        self.is_var_split_kv = is_var_split_kv
        self.cfg = cfg
        self.static_split_kv = static_split_kv
        self.static_seq_len_k = static_seq_len_k
        self.cu_seqlens_q = cu_seqlens_q
        self.logical_num_heads_q = logical_num_heads_q
        self.logical_seq_len_q = logical_seq_len_q
        self.static_problem_shape_b = static_problem_shape_b
        self.static_problem_shape_s = static_problem_shape_s
        self.work_tile = TaskLocalVariable(
            dtype=MlaTsWorkTileInfo,
            default=MlaTsWorkTileInfo(
                (Int32(0), Int32(0), Int32(0), Int32(0)),
                Boolean(False),
                Int32(0),
                Int32(0),
                Int32(0),
            ),
            docs="Current MLA persistent-scheduler work tile.",
        )
        self.skip_work_tile = TaskLocalVariable(
            dtype=Boolean,
            default=Boolean(False),
            docs="Whether the current work tile should skip skippable work.",
        )

    def _create_placeholder_tile_scheduler(self):
        """Create a dead structural scheduler for the shared prologue.

        Real persistent scheduling is created per task in MlaTask.  Keeping
        this placeholder independent of grid_dim avoids shared-prologue nctaid
        values being CSE'd into every warp-dispatch branch.
        """
        blk = cute.arch.block_idx()
        dummy_params = MLAStaticTileSchedulerParams(
            self.tile_sched_params.is_persistent,
            blk[0],
            blk[0],
            self.tile_sched_params.cluster_shape_mnk,
            blk[0],
        )
        return MLAStaticTileScheduler(dummy_params, blk[0], blk, blk)

    def create(self) -> None:
        """Create pipeline (if any) and the scheduler used by all TS tasks."""
        # Call MemoryResource.create() (not WorkQueue.create) to avoid
        # the tile_scheduler_config check in the parent.
        MemoryResource.create(self)
        self.tile_scheduler = self._create_placeholder_tile_scheduler()

    # Bind a scheduler tile to its live causal KV range and split; inactive Q gets zero
    # tiles.
    @cute.jit
    def _make_work_tile_info(
        self,
        tile_idx,
        is_valid,
    ):
        cfg = self.cfg
        params = self.tile_sched_params
        _, s_idx, b_idx, split_kv_idx = tile_idx
        safe_b_idx = cute.math.min(b_idx, params.problem_shape_b - Int32(1))
        K = Int32(self.cache_seqs[safe_b_idx])
        sequence_k_len = K

        # The launch uses the largest flat-Q tile count in the batch. Shorter
        # variable-Q requests can therefore receive a whole tile containing
        # no real query rows. Give that tile an empty K domain so every task
        # skips it before any Q/K/V or partial-output access.
        _, _q_len = query_batch_bounds(
            self.cu_seqlens_q,
            safe_b_idx,
            self.logical_seq_len_q,
        )
        query_tile_has_rows = runtime_flat_query_tile_has_rows(
            s_idx,
            cfg.mma_qk_tiler[0],
            self.logical_num_heads_q,
            self.logical_seq_len_q,
            self.cu_seqlens_q,
            safe_b_idx,
        )
        K = K if query_tile_has_rows else Int32(0)
        k_tile_total = (K + Int32(cfg.mma_qk_tiler[1] - 1)) // Int32(cfg.mma_qk_tiler[1])
        if cutlass.const_expr(self.static_split_kv == 1):
            # One split (the only count this package carries) processes the whole K domain in
            # one CTA.
            k_index_base = Int32(0)
            k_tile_count = k_tile_total
        return MlaTsWorkTileInfo(
            tile_idx,
            is_valid,
            sequence_k_len,
            k_tile_count,
            k_index_base,
        )

    @cute.jit
    def _work_tile_from_linear_idx(self, current_work_linear_idx):
        params = self.tile_sched_params
        current_work_cluster_batch, cluster_idx = (
            current_work_linear_idx // params.cluster_shape_mnk[0],
            current_work_linear_idx % params.cluster_shape_mnk[0],
        )
        current_work_s_batch, s_idx = divmod_constexpr_power_of_two_or_fdd(
            current_work_cluster_batch,
            self.static_problem_shape_s,
            params.problem_shape_s_fdd,
        )
        _current_work_b_batch, b_idx = divmod_constexpr_power_of_two_or_fdd(
            current_work_s_batch,
            self.static_problem_shape_b,
            params.problem_shape_b_fdd,
        )
        if cutlass.const_expr(self.static_split_kv == 1):
            split_kv_idx = Int32(0)
            num_blocks = (
                params.cluster_shape_mnk[0] * params.problem_shape_s * params.problem_shape_b
            )
        return self._make_work_tile_info(
            (cluster_idx, s_idx, b_idx, split_kv_idx),
            current_work_linear_idx < num_blocks,
        )

    @cute.jit
    def _work_tile_from_block_idx(self, block_idx):
        params = self.tile_sched_params
        s_idx, b_idx = divmod_constexpr_power_of_two_or_fdd(
            block_idx[1],
            self.static_problem_shape_b,
            params.problem_shape_b_fdd,
        )
        return self._make_work_tile_info(
            (block_idx[0], s_idx, b_idx, block_idx[2]),
            Boolean(True),
        )

    @cute.jit
    def _get_and_advance_work_tile_impl(self, stage_info: StageInfo):
        """Return the next tile by static grid-stride.

        The tree-walking work-tile loop carries this ``MlaTsWorkTileInfo`` as
        the loop's next tile.
        """
        return self.next_static_work_tile(stage_info.work_tile)

    @consumer_work(returns=work_tile)
    @cute.jit
    def advance_tile(self, stage_info: StageInfo):
        """Advance to the next tile; older tasks advance it themselves."""
        if cutlass.const_expr(TS_TREE_WALKING_TASK):
            return self._get_and_advance_work_tile_impl(stage_info)
        return stage_info.work_tile

    if TS_TREE_WALKING_TASK:

        @cute.jit
        def initial_work_tile_info(self):
            """The tree-walking work-tile loop starts from the real first tile.

            Older tasks computed the first tile themselves.
            """
            return self.initial_static_work_tile()

    @cute.jit
    def initial_static_work_tile(self):
        """First tile of a static launch: this CTA's block, or grid-stride lane."""
        if cutlass.const_expr(self.tile_sched_params.is_persistent):
            return self._work_tile_from_linear_idx(cute.arch.block_idx()[0])
        return self._work_tile_from_block_idx(cute.arch.block_idx())

    @cute.jit
    def next_static_work_tile(self, work_tile):
        """Grid-stride to the next tile; a non-persistent launch has only one."""
        if cutlass.const_expr(self.tile_sched_params.is_persistent):
            return self._work_tile_from_linear_idx(
                self.linear_idx_from_tile(work_tile.tile_idx) + cute.size(cute.arch.grid_dim())
            )
        return MlaTsWorkTileInfo(work_tile.tile_idx, Boolean(False))

    @cute.jit
    def k_tile_count_for_tile(self, tile_idx):
        """Return the dynamic K-loop bound of the tree-walking ``Task``."""
        return self._make_work_tile_info(tile_idx, Boolean(True)).k_tile_count

    @cute.jit
    def linear_idx_from_tile(self, tile_idx):
        params = self.tile_sched_params
        cluster_idx, s_idx, b_idx, split_kv_idx = tile_idx
        return (
            (split_kv_idx * params.problem_shape_b + b_idx) * params.problem_shape_s + s_idx
        ) * params.cluster_shape_mnk[0] + cluster_idx

    @cute.jit
    def skip_work_tile_if(self, work_tile):
        """Skip zero-K tiles while retaining WorkQueue bookkeeping."""
        return work_tile.k_tile_count <= Int32(0)


# =====================================================================
# PageOffsetWindowResource — sparse KV row-ID ring for the K/V loaders
# =====================================================================


@dataclass(kw_only=True)
class PageOffsetWindowResource(HighThroughputMlaResource):
    """Row-coordinate staging for the sparse KV loads.

    FP8 sparse loaders read uniform quads from the prefetched shared ring.
    """

    request_lengths: Any = field(init=False, default=None)
    primary_cache: Any = None
    extra_cache: Any = None
    page_offsets: Any = None  # GMEM page-offset tensor
    smem_sparse_offsets: Any = None
    cfg: cutlass.Constexpr = field(default_factory=MlaDecodeConfig)
    cached_page_stage: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    cached_k_pages: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    cached_v_pages: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    cached_next_v_pages: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    cached_window_page: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    cached_next_window_page: cutlass.Constexpr[TaskLocalVariable] = (
        TaskLocalVariable.uninitialized()
    )
    cached_mask_low: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    cached_mask_high: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    _task_local_specs: ClassVar[tuple[tuple, ...]] = (
        ("cached_page_stage", Int32, Int32(0), "Held shared-offset stage."),
        ("cached_mask_low", Int32, Int32(0), "Low half of the prefetched sparse mask."),
        (
            "cached_mask_high",
            Int32,
            Int32(0),
            "High half of the prefetched sparse mask.",
        ),
        (
            "cached_k_pages",
            cutlass.Array,
            None,
            "Cached page ids for the current K tile.",
        ),
        (
            "cached_v_pages",
            cutlass.Array,
            None,
            "Cached page ids for the delayed V tile.",
        ),
        (
            "cached_next_v_pages",
            cutlass.Array,
            None,
            "Cached page ids for the next delayed V tile.",
        ),
        (
            "cached_window_page",
            Int32,
            Int32(0),
            "Per-lane page id retained across one 32-entry page-table window.",
        ),
        (
            "cached_next_window_page",
            Int32,
            Int32(0),
            (
                "This lane's page id in the next 32-entry window (dense FP8 "
                "loaders), loaded one window ahead so that a window boundary "
                "does not wait on the page table."
            ),
        ),
    )

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_sparse_state(self, stage_info: StageInfo):
        del stage_info
        # Allocate outside skipped-work guards; refresh values for every tile.
        self.request_lengths = cutlass.Array(Int32, 2, space=cutlass.AddressSpace.rmem)

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def bind_sparse_request(self, stage_info: StageInfo):
        if cutlass.const_expr(
            isinstance(self.page_offsets, SparseKVIndices) and not self.page_offsets.is_bound
        ):
            row = stage_info.work_tile.tile_idx[2]
            self.request_lengths[0] = Int32(self.page_offsets.primary_lengths[row])
            self.request_lengths[1] = (
                Int32(self.page_offsets.extra_lengths[row])
                if cutlass.const_expr(self.page_offsets.has_extra)
                else Int32(0)
            )

    @producer_work
    @cute.jit
    def load_sparse_offsets(self, stage_info: StageInfo):
        """Stage source-tagged physical row IDs for the next K/V tile.

        With assume_valid_prefix, entries before each live length contain no
        -1 holes, so each CTA can retain only its own 64 rows. Otherwise keep
        the full 128-row metadata tile for score masking. Valid-prefix does
        not imply contiguous physical rows, sorted indices, or no tail padding."""
        lane = cute.arch.thread_idx()[0] % 32
        k_index = stage_info.work_tile.k_index_base + Int32(stage_info.loop_offset)
        token = k_index * Int32(128) + lane * Int32(4)
        row = stage_info.work_tile.tile_idx[2]
        if cutlass.const_expr(
            isinstance(self.page_offsets, SparseKVIndices) and not self.page_offsets.is_bound
        ):
            routes = self.page_offsets.bind_query_row(
                row, self.request_lengths[0], self.request_lengths[1]
            )
        else:
            routes = self.page_offsets
        active = cutlass.Boolean(True)
        if active:
            quad = load_sparse_quad(routes, row, token)
            self.smem_sparse_offsets.data_ptr(stage_info.stage_idx * 128 + lane * 4).store(
                quad.load(0, 4), alignment=16
            )
            cute.arch.fence_view_async_shared()

    @consumer_work(returns=(cached_mask_low, cached_mask_high))
    @cute.jit
    def read_sparse_mask(self, stage_info: StageInfo):
        lane = cute.arch.thread_idx()[0] % 32
        half = (cute.arch.thread_idx()[0] % 128) // 64
        base = stage_info.stage_idx * 128 + half * 64
        tile = stage_info.work_tile.k_index_base + Int32(stage_info.loop_offset)
        token = tile * Int32(128) + half * Int32(64) + lane
        length = Int32(stage_info.work_tile.k_len)
        low = self.smem_sparse_offsets[base + lane]
        high = self.smem_sparse_offsets[base + lane + 32]
        low_bits = Int32(
            cute.arch.vote_ballot_sync(
                ((low & Int32(0x7FFFFFFF)) == Int32(0x7FFFFFFF)) | (token >= length)
            )
        )
        high_bits = Int32(
            cute.arch.vote_ballot_sync(
                ((high & Int32(0x7FFFFFFF)) == Int32(0x7FFFFFFF)) | (token + Int32(32) >= length)
            )
        )
        return low_bits, high_bits

    @consumer_work(returns=cached_page_stage)
    @cute.jit
    def sparse_stage(self, stage_info: StageInfo):
        """Return the shared-ring slot protected by the current consumer token."""
        return stage_info.stage_idx


# =====================================================================
# SmemQResource — Q SMEM buffer with TmaUmmaAsync pipeline
# =====================================================================


@dataclass(kw_only=True)
class SmemQResource(HighThroughputMlaResource):
    """SMEM Q buffer (latent + rope).  Producer: LoadTma (TMA).  Consumer: Mma.

    Pipeline: TmaUmmaAsync, 1 stage.
    Q is loaded once (LoopFirstIter) and released once (LoopLastIter).
    """

    smem_q_latent: Any = None  # SMEM Q latent array
    tmem_base_addr: Any = None
    smem_q_rope: Any = None  # SMEM Q rope array
    tma_desc_q_latent: Any = None
    tma_desc_q_rope: Any = None
    cu_seqlens_q: Any = None
    logical_num_heads_q: cutlass.Constexpr[int] = 128
    logical_seq_len_q: Int32 = 1
    cfg: cutlass.Constexpr = field(default_factory=MlaDecodeConfig)
    cta_rank: Any = field(init=False, default=None)
    is_leader: Any = field(init=False, default=None)

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_load_state(self, stage_info: StageInfo) -> None:
        """Initialize CTA-local Q-load state for the high-throughput path."""
        del stage_info
        self.cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        self.is_leader = self.cta_rank == 0

    @cute.jit
    def _query_tma_coords(
        self,
        dim_coord,
        local_flat_query_row,
        batch_idx,
        storage_flat_query_row,
        query_row_extent,
    ):
        """Return dense or ragged TMA coordinates for one Q dimension slice."""
        return dim_coord, local_flat_query_row, batch_idx

    @producer_work
    @cute.jit
    def tma_load(self, stage_info: StageInfo) -> None:
        """Let one warp issue Q while the full loader group signals readiness."""
        if cutlass.const_expr(self.cfg.load_num_warps > 1):
            if cute.arch.thread_idx()[0] // 32 == self.cfg.load_k_warp_id:
                self._tma_load(stage_info)
        else:
            self._tma_load(stage_info)

    @cute.jit
    def _tma_load(self, stage_info: StageInfo) -> None:
        """TMA load Q latent + Q rope into SMEM (all sub-tiles in one commit)."""
        cfg = self.cfg
        work_tile = stage_info.work_tile
        blk_coord = work_tile.tile_idx

        cta_v = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        coord_m = cta_v * Int32(cfg.mma_qk_tiler[0] // cfg.num_mma_ctas)
        physical_tile_rows = Int32(cfg.mma_qk_tiler[0])
        flat_query_row = Int32(blk_coord[1]) * physical_tile_rows + coord_m
        batch_idx = Int32(blk_coord[2])
        storage_flat_query_row = flat_query_row
        query_row_extent = Int32(cfg.mma_qk_tiler[0] // cfg.num_mma_ctas)
        mask_q = Int16(Int32(1) << cta_v)
        q_mbar_arr = cutlass.Array(stage_info.barrier.data_ptr(), dtype=Int64)

        if prims.elect_sync():
            # Load Q latent sub-tiles
            q_latent_stage_elems = cutlass.const_expr(
                cfg.mma_qk_tiler[0] // cfg.num_mma_ctas * cfg.mma_qk_tiler_k
            )
            for i in cutlass.range(cfg.iterations_qk_latent):
                coord_kl = cutlass.Int32(i * cfg.mma_qk_tiler_k)
                q_latent_coords = self._query_tma_coords(
                    coord_kl,
                    flat_query_row,
                    batch_idx,
                    storage_flat_query_row,
                    query_row_extent,
                )
                q_smem_arr = cutlass.Array(
                    self.smem_q_latent.data_ptr(i * q_latent_stage_elems),
                    dtype=qkv_dtype(cfg),
                )
                prims.cp_async_bulk_tensor_shared_cluster_global(
                    q_smem_arr,
                    self.tma_desc_q_latent,
                    q_latent_coords,
                    q_mbar_arr,
                    [],
                    multicast_mask=mask_q,
                    group=prims.CTAGroup.CTA_2,
                )
            # Load Q rope sub-tiles
            for i in cutlass.range(cfg.iterations_qk_rope):
                coord_kr = cutlass.Int32(i * cfg.mma_qk_tiler_k)
                q_rope_coords = self._query_tma_coords(
                    coord_kr,
                    flat_query_row,
                    batch_idx,
                    storage_flat_query_row,
                    query_row_extent,
                )
                qr_smem_arr = cutlass.Array(self.smem_q_rope.data_ptr(), dtype=qkv_dtype(cfg))
                prims.cp_async_bulk_tensor_shared_cluster_global(
                    qr_smem_arr,
                    self.tma_desc_q_rope,
                    q_rope_coords,
                    q_mbar_arr,
                    [],
                    multicast_mask=mask_q,
                    group=prims.CTAGroup.CTA_2,
                )

    @consumer_work
    @cute.jit
    def q_desc(self, stage_info: StageInfo) -> None:
        """Q hook of the QK MMA task: the MMA reads Q from SMEM, so there is nothing to stage."""
        del stage_info


# =====================================================================
# SmemKVResource — K/V SMEM buffer with TmaUmmaAsync pipeline
# =====================================================================


# =====================================================================
# SmemKResource — FP8 K SMEM buffer with one pipeline stage per K tile
# =====================================================================


@dataclass(kw_only=True)
class SmemKResource(HighThroughputMlaResource):
    """SMEM K buffer for the FP8 split-MMA path.

    Producer: LoadKTask. Consumer: MmaQkTask. A single producer stage contains
    all latent K sub-tiles and optional RoPE channels for one logical K tile.
    """

    smem_k: Any = None
    smem_sparse_offsets: Any = None
    tma_desc_c_latent: Any = None
    tma_desc_c_rope: Any = None
    tma_desc_sparse_rope: Any = None
    tma_desc_sparse_extra_rope: Any = None
    logical_seq_len_q: Int32 = 1
    cfg: cutlass.Constexpr = field(default_factory=MlaDecodeConfig)
    desc_k_base: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    _task_local_specs: ClassVar[tuple[tuple, ...]] = (
        ("desc_k_base", Int64, Int64(0), "SMEM descriptor for staged K."),
    )

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_load_state(self, stage_info: StageInfo) -> None:
        """Per-warp K-load state hook: the K loads keep no per-warp state."""
        del stage_info

    @producer_work
    @cute.jit
    def tma_load_shared(self, stage_info: StageInfo, *, page_offset_stage):
        """Read one warp-uniform SMEM quad and reuse it across FP8 feature slices."""
        cfg = self.cfg
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) - cfg.load_k_warp_id
        base = cute.arch.make_warp_uniform(stage_info.stage_idx) * cfg.smem_k_stage_elems
        for owner in cutlass.range_constexpr(
            cfg.tokens_per_k_cta // TMA_GATHER_ROWS // cfg.load_num_warps
        ):
            # All lanes read the same quad: shared-memory broadcast replaces
            # four register shuffles. Retain the quad across feature slices.
            quad = warp + Int32(owner * cfg.load_num_warps)
            offset = (
                page_offset_stage * Int32(128)
                + quad * Int32(4)
                + cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) * Int32(64)
            )
            raw = self.smem_sparse_offsets.data_ptr(offset).load(count=4, alignment=16)
            gather4_uniform_quad_slices(
                self.smem_k.data_ptr(base + quad * 4 * cfg.mma_qk_tiler_k),
                self.tma_desc_c_latent,
                self.tma_desc_c_rope,
                Int32(0),
                raw,
                stage_info.barrier,
                num_slices=cfg.iterations_qk_latent,
                dst_stride=64 * cfg.mma_qk_tiler_k,
                col_stride=cfg.mma_qk_tiler_k,
            )
            if cutlass.const_expr(cfg.rope_dim):
                gather4_uniform_quad_slices(
                    self.smem_k.data_ptr(base + 64 * cfg.latent_dim + quad * 4 * cfg.rope_dim),
                    self.tma_desc_sparse_rope,
                    self.tma_desc_sparse_extra_rope,
                    Int32(0),
                    raw,
                    stage_info.barrier,
                    num_slices=1,
                    dst_stride=64 * cfg.rope_dim,
                    col_stride=0,
                )

    @consumer_work(returns=desc_k_base)
    @cute.jit
    def k_desc(self, stage_info: StageInfo, *, k_subtile_idx: cutlass.Constexpr[int]):
        """Build the K SMEM descriptor for the current QK sub-MMA."""
        cfg = self.cfg
        stage_idx = stage_info.stage_idx

        k_latent_subtile_elems = cutlass.const_expr(
            cfg.mma_qk_tiler[1] // cfg.num_mma_ctas * cfg.mma_qk_tiler_k
        )
        k_rope_subtile_elems = cutlass.const_expr(
            cfg.mma_qk_rope_tiler[1] // cfg.num_mma_ctas * cfg.mma_qk_rope_tiler[2]
        )
        subtile_offset = stage_idx * cfg.smem_k_stage_elems
        tile_rows = cutlass.const_expr(cfg.mma_qk_tiler[1] // cfg.num_mma_ctas)
        leading_byte_offset = cutlass.const_expr(qk_desc_leading_byte_offset(cfg))
        stride_byte_offset = cutlass.const_expr(qk_desc_stride_byte_offset(cfg))
        layout = cutlass.const_expr(qk_desc_layout(cfg))

        if cutlass.const_expr(k_subtile_idx < cfg.iterations_qk_latent):
            subtile_offset += k_subtile_idx * k_latent_subtile_elems
        else:
            rope_idx = k_subtile_idx - cfg.iterations_qk_latent
            subtile_offset += (
                k_latent_subtile_elems * cfg.iterations_qk_latent + rope_idx * k_rope_subtile_elems
            )
            leading_byte_offset = cutlass.const_expr(
                qk_desc_leading_byte_offset_for_head_dim(cfg, tile_rows, cfg.mma_qk_rope_tiler[2])
            )
            stride_byte_offset = cutlass.const_expr(
                qk_desc_stride_byte_offset_for_head_dim(cfg, cfg.mma_qk_rope_tiler[2])
            )
            layout = cutlass.const_expr(qk_desc_layout_for_head_dim(cfg, cfg.mma_qk_rope_tiler[2]))

        sk_ptr = self.smem_k.data_ptr(subtile_offset)
        desc = Int64(
            prims.Tcgen05SmemDesc.build(
                start_address=sk_ptr.toint(Int32),
                leading_byte_offset=leading_byte_offset,
                stride_byte_offset=stride_byte_offset,
                layout=layout,
            )
        )
        return desc


# =====================================================================
# SmemVResource — FP8 V SMEM buffer with one pipeline stage per V tile
# =====================================================================


@dataclass(kw_only=True)
class SmemVResource(HighThroughputMlaResource):
    """SMEM V buffer for the FP8 split-MMA path.

    Producer: LoadVTask. Consumer: MmaPvTask. A single stage contains every V
    sub-tile needed by the PV MMA for one logical K tile.
    """

    smem_v: Any = None
    smem_sparse_offsets: Any = None
    tma_desc_c_transpose: Any = None
    tma_desc_extra_v: Any = None
    tma_desc_sparse_rope: Any = None
    tma_desc_sparse_extra_rope: Any = None
    logical_seq_len_q: Int32 = 1
    cfg: cutlass.Constexpr = field(default_factory=MlaDecodeConfig)
    desc_v_base: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    _task_local_specs: ClassVar[tuple[tuple, ...]] = (
        ("desc_v_base", Int64, Int64(0), "SMEM descriptor for staged V."),
    )

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_load_state(self, stage_info: StageInfo) -> None:
        """Per-warp V-load state hook: the V loads keep no per-warp state."""
        del stage_info

    @producer_work
    @cute.jit
    def tma_load_shared(self, stage_info: StageInfo, *, page_offset_stage):
        """Read one warp-uniform SMEM quad and reuse it across FP8 V panels."""
        cfg = self.cfg
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) - cfg.load_v_warp_id
        cta = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        base = cute.arch.make_warp_uniform(stage_info.stage_idx) * cfg.smem_v_stage_elems
        for owner in cutlass.range_constexpr(
            cfg.tokens_per_v_tile // TMA_GATHER_ROWS // cfg.load_num_warps
        ):
            # All lanes read the same quad: shared-memory broadcast replaces
            # four register shuffles. Retain the quad across feature slices.
            quad = warp + Int32(owner * cfg.load_num_warps)
            offset = page_offset_stage * Int32(128) + quad * Int32(4)
            raw = self.smem_sparse_offsets.data_ptr(offset).load(count=4, alignment=16)
            call = (quad // Int32(16)) * cfg.iterations_pv_n
            gather4_uniform_quad_slices(
                self.smem_v.data_ptr(
                    base + call * 128 * cfg.mma_pv_tiler[2] + (quad % Int32(16)) * 4 * 128
                ),
                self.tma_desc_c_transpose,
                self.tma_desc_extra_v,
                cta * 128,
                raw,
                stage_info.barrier,
                num_slices=cfg.iterations_pv_n,
                dst_stride=128 * cfg.mma_pv_tiler[2],
                col_stride=256,
            )

    @consumer_work(returns=desc_v_base)
    @cute.jit
    def v_desc(self, stage_info: StageInfo, *, v_subtile_idx: cutlass.Constexpr[int]):
        """Build the V SMEM descriptor for the current PV sub-MMA."""
        cfg = self.cfg
        svc_copy_elems = cutlass.const_expr(
            cfg.mma_pv_tiler[1] // cfg.num_mma_ctas * cfg.mma_pv_tiler[2]
        )
        subtile_offset = (
            stage_info.stage_idx * cfg.smem_v_stage_elems + v_subtile_idx * svc_copy_elems
        )
        leading_byte_offset = cutlass.const_expr(
            V_SMEM_K_BLOCK_TOKENS * V_TMA_LATENT_ELEMENTS * cfg.qkv_dtype_bytes
        )
        stride_byte_offset = cutlass.const_expr(
            qkv_major_k_stride_bytes_for(cfg, cfg.mma_pv_tiler[2])
        )
        layout = cutlass.const_expr(qk_desc_layout_for_head_dim(cfg, cfg.mma_pv_tiler[2]))
        svc_ptr = self.smem_v.data_ptr(subtile_offset)
        desc = Int64(
            prims.Tcgen05SmemDesc.build(
                start_address=svc_ptr.toint(Int32),
                leading_byte_offset=leading_byte_offset,
                stride_byte_offset=stride_byte_offset,
                layout=layout,
            )
        )
        return desc

    @consumer_work(returns=desc_v_base)
    @cute.jit
    def v_desc_n_major(
        self,
        stage_info: StageInfo,
        *,
        pv_n_idx: cutlass.Constexpr[int],
        pv_k_idx: cutlass.Constexpr[int],
    ):
        """Build the V descriptor when PV commits one output-N slice at a time."""
        cfg = self.cfg
        pv_j = cutlass.const_expr(pv_n_idx)
        pv_i = cutlass.const_expr(pv_k_idx)
        v_call = pv_i * cfg.iterations_pv_n + pv_j
        svc_copy_elems = cutlass.const_expr(
            cfg.mma_pv_tiler[1] // cfg.num_mma_ctas * cfg.mma_pv_tiler[2]
        )
        subtile_offset = stage_info.stage_idx * cfg.smem_v_stage_elems + (v_call * svc_copy_elems)
        leading_byte_offset = cutlass.const_expr(
            V_SMEM_K_BLOCK_TOKENS * V_TMA_LATENT_ELEMENTS * cfg.qkv_dtype_bytes
        )
        stride_byte_offset = cutlass.const_expr(
            qkv_major_k_stride_bytes_for(cfg, cfg.mma_pv_tiler[2])
        )
        layout = cutlass.const_expr(qk_desc_layout_for_head_dim(cfg, cfg.mma_pv_tiler[2]))
        if cutlass.const_expr(cfg.page_size == 1):
            leading_byte_offset = 0
            stride_byte_offset = 1024
            layout = 2
        svc_ptr = self.smem_v.data_ptr(subtile_offset)
        desc = Int64(
            prims.Tcgen05SmemDesc.build(
                start_address=svc_ptr.toint(Int32),
                leading_byte_offset=leading_byte_offset,
                stride_byte_offset=stride_byte_offset,
                layout=layout,
            )
        )
        return desc


# =====================================================================
# TmemSResource — S scores in TMEM, UmmaProducerAsync pipeline
# =====================================================================


@dataclass(kw_only=True)
class TmemSResource(HighThroughputMlaResource):
    """TMEM S scores.  Producer: MmaTask (QK MMA).  Consumer: SoftmaxTask.

    Pipeline: UmmaProducerAsync, 2 stages.
    Producer call_idx 0..iterations_qk-1: issue QK MMA for each K sub-tile.
    Consumer: load S, apply mask, compute softmax, and stage P for PV MMA.
    """

    tmem_base_addr: Any = None  # TMEM base address (from alloc)
    smem_q_latent: Any = None  # SMEM Q pointers for descriptor building
    smem_q_rope: Any = None
    smem_p: Any = None  # SMEM P array
    smem_exchange: Any = None  # SMEM array for cross-warp max exchange
    scale_softmax_log2: Any = None  # softmax_scale * log2(e)
    page_offsets: Any = None
    cache_seqs: Any = None  # per-batch valid K length
    cu_seqlens_q: Any = None  # cumulative compact-Q offsets, or None for fixed Q
    split_kv: Any = None  # per-work-tile split count
    logical_num_heads_q: cutlass.Constexpr[int] = 128
    logical_seq_len_q: Int32 = 1
    cfg: cutlass.Constexpr = field(default_factory=MlaDecodeConfig)
    tiled_mma_qk: Any = None
    cta_rank: Any = field(init=False, default=None)
    is_leader: Any = field(init=False, default=None)
    request_lengths: Any = field(init=False, default=None)
    qk_acc_regs: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    row_max: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    row_sum: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    row_sum_out: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    row_max_new: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    correction_factor_out: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    no_correction_out: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    qk_acc_regs_odd: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    row_max_odd: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    row_sum_odd: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    row_sum_out_odd: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    row_max_new_odd: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    correction_factor_out_odd: cutlass.Constexpr[TaskLocalVariable] = (
        TaskLocalVariable.uninitialized()
    )
    no_correction_out_odd: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    _task_local_specs: ClassVar[tuple[tuple, ...]] = (
        ("qk_acc_regs", cutlass.Array, None, "Registers holding softmax P values."),
        ("row_max", Float32, Float32(-Float32.inf), "Running row maximum."),
        ("row_sum", Float32, Float32(0), "Running row sum."),
        ("row_sum_out", Float32, Float32(0), "Row sum published to correction."),
        ("row_max_new", Float32, Float32(0), "Updated row maximum."),
        (
            "correction_factor_out",
            Float32,
            Float32(0),
            "Correction factor for the previous O tile.",
        ),
        (
            "no_correction_out",
            Int32,
            Int32(0),
            "Whether O correction may be skipped.",
        ),
        (
            "qk_acc_regs_odd",
            cutlass.Array,
            None,
            "Odd-lane registers holding softmax P values.",
        ),
        ("row_max_odd", Float32, Float32(-Float32.inf), "Odd-lane row maximum."),
        ("row_sum_odd", Float32, Float32(0), "Odd-lane row sum."),
        (
            "row_sum_out_odd",
            Float32,
            Float32(0),
            "Odd-lane row sum published to correction.",
        ),
        ("row_max_new_odd", Float32, Float32(0), "Odd-lane updated row maximum."),
        (
            "correction_factor_out_odd",
            Float32,
            Float32(0),
            "Odd-lane correction factor for the previous O tile.",
        ),
        (
            "no_correction_out_odd",
            Int32,
            Int32(0),
            "Whether odd-lane O correction may be skipped.",
        ),
    )

    @consumer_work(
        work_attrs=WorkAttr.AUXILIARY,
        returns=(
            qk_acc_regs,
            row_max,
            row_sum,
            row_sum_out,
            row_max_new,
            correction_factor_out,
            no_correction_out,
        ),
    )
    @cute.jit
    def init_softmax_state(self, stage_info: StageInfo):
        """Create softmax accumulator registers and row-stat state."""
        del stage_info
        self.cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        self.is_leader = self.cta_rank == 0
        # Allocate outside skipped-work guards; refresh values for every tile.
        self.request_lengths = cutlass.Array(Int32, 2, space=cutlass.AddressSpace.rmem)
        return (
            cutlass.Array(
                Float32,
                64,
                space=cutlass.AddressSpace.rmem,
            ),
            Float32(-Float32.inf),
            Float32(0),
            Float32(0),
            Float32(0),
            Float32(0),
            Int32(0),
        )

    @consumer_work(
        work_attrs=WorkAttr.AUXILIARY,
        returns=(
            qk_acc_regs_odd,
            row_max_odd,
            row_sum_odd,
            row_sum_out_odd,
            row_max_new_odd,
            correction_factor_out_odd,
            no_correction_out_odd,
        ),
    )
    @cute.jit
    def init_softmax_state_odd(self, stage_info: StageInfo):
        """Create odd-lane softmax accumulator registers and row-stat state."""
        del stage_info
        self.cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        self.is_leader = self.cta_rank == 0
        return (
            cutlass.Array(
                Float32,
                64,
                space=cutlass.AddressSpace.rmem,
            ),
            Float32(-Float32.inf),
            Float32(0),
            Float32(0),
            Float32(0),
            Float32(0),
            Int32(0),
        )

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def bind_sparse_request(self, stage_info: StageInfo):
        """Cache live source lengths for this query before its KV/softmax loop."""
        if cutlass.const_expr(isinstance(self.page_offsets, SparseKVIndices)):
            cache_sparse_source_lengths(
                self.page_offsets,
                stage_info.work_tile.tile_idx[2],
                self.request_lengths,
                include_primary_tiles=False,
            )

    @producer_work
    @cute.jit
    def qk_mma(
        self,
        stage_info: StageInfo,
        *,
        desc_k_base,
        k_subtile_idx: cutlass.Constexpr[int],
    ) -> None:
        """Issue one QK MMA sub-tile (K latent or K rope).
        Only leader CTA issues MMA (2CTA UMMA principle).

        Descriptor computation is hoisted OUTSIDE the leader-CTA gate so
        ptxas keeps values in uniform registers.
        Only the actual tcgen05_mma is gated by elect_sync + leader check.
        """
        cfg = self.cfg
        call_idx = k_subtile_idx

        # Hoist descriptor computation outside leader-CTA gate to preserve
        # uniform register allocation (avoids R2UR demote/promote).
        tmem_s_addr = self.tmem_base_addr + 64 * stage_info.stage_idx
        tmem_s_ptr = prims.make_tmem_ptr(tmem_s_addr, Float32)

        idesc_qk = prims.Tcgen05InstrDesc.build(
            c_dtype=Float32,
            a_dtype=qkv_dtype(cfg),
            b_dtype=qkv_dtype(cfg),
            n_dim=cfg.mma_qk_tiler[1],
            m_dim=cfg.mma_qk_tiler[0],
        )
        mma_kind = mma_kind_for_qkv(cfg)
        cta_group = prims.CTAGroup.CTA_2
        k_block_count = cutlass.const_expr(ceil_div(cfg.mma_qk_tiler_k, mma_k_step_for_qkv(cfg)))
        is_leader_cta = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) == 0

        desc_k = desc_k_base

        if cutlass.const_expr(call_idx < cfg.iterations_qk_latent_stages):
            qc_copy_elems = cutlass.const_expr(
                cfg.mma_qk_tiler[0] // cfg.num_mma_ctas * cfg.mma_qk_tiler_k
            )
            kc_copy_elems = cutlass.const_expr(
                cfg.mma_qk_tiler[1] // cfg.num_mma_ctas * cfg.mma_qk_tiler_k
            )
            desc_k_delta = cutlass.const_expr(kc_copy_elems * cfg.qkv_dtype_bytes // 16)
            for stage_subtile_idx in cutlass.range_constexpr(cfg.kv_subtiles_per_stage):
                logical_call_idx = call_idx * cfg.kv_subtiles_per_stage + stage_subtile_idx
                q_smem_ptr = self.smem_q_latent.data_ptr(logical_call_idx * qc_copy_elems)
                desc_q = Int64(
                    prims.Tcgen05SmemDesc.build(
                        start_address=q_smem_ptr.toint(Int32),
                        leading_byte_offset=qk_desc_leading_byte_offset(cfg),
                        stride_byte_offset=qk_desc_stride_byte_offset(cfg),
                        layout=qk_desc_layout(cfg),
                    )
                )
                desc_k_subtile = desc_k + stage_subtile_idx * desc_k_delta
                if is_leader_cta:
                    for k_block in cutlass.range_constexpr(k_block_count):
                        scale_d = cutlass.const_expr(logical_call_idx > 0 or k_block > 0)
                        if prims.elect_sync():
                            prims.tcgen05_mma(
                                mma_kind,
                                cta_group,
                                tmem_s_ptr,
                                desc_q + k_block * 2,
                                desc_k_subtile + k_block * 2,
                                idesc_qk,
                                Boolean(scale_d),
                            )

        elif cutlass.const_expr(call_idx < cfg.iterations_qk_stages):
            # K rope: build Q rope descriptor unconditionally
            rope_idx = call_idx - cfg.iterations_qk_latent_stages
            qc_copy_elems = cutlass.const_expr(
                cfg.mma_qk_tiler[0] // cfg.num_mma_ctas * cfg.mma_qk_rope_tiler[2]
            )
            q_rope_smem_ptr = self.smem_q_rope.data_ptr(rope_idx * qc_copy_elems)
            q_rope_rows = cutlass.const_expr(cfg.mma_qk_tiler[0] // cfg.num_mma_ctas)
            q_rope_dim = cutlass.const_expr(cfg.mma_qk_rope_tiler[2])
            desc_qr = Int64(
                prims.Tcgen05SmemDesc.build(
                    start_address=q_rope_smem_ptr.toint(Int32),
                    leading_byte_offset=qk_desc_leading_byte_offset_for_head_dim(
                        cfg, q_rope_rows, q_rope_dim
                    ),
                    stride_byte_offset=qk_desc_stride_byte_offset_for_head_dim(cfg, q_rope_dim),
                    layout=qk_desc_layout_for_head_dim(cfg, q_rope_dim),
                )
            )
            if is_leader_cta:
                for k_block in cutlass.range_constexpr(cfg.rope_dim // mma_k_step_for_qkv(cfg)):
                    if prims.elect_sync():
                        prims.tcgen05_mma(
                            mma_kind,
                            cta_group,
                            tmem_s_ptr,
                            desc_qr + k_block * 2,
                            desc_k + k_block * 2,
                            idesc_qk,
                            Boolean(True),
                        )

    @consumer_work(work_attrs=WorkAttr.AUXILIARY, returns=(row_sum, row_sum_out))
    @cute.jit
    def finish_row_sum(
        self,
        stage_info: StageInfo,
        *,
        qk_acc_regs,
        row_sum,
        correction_factor_out,
    ):
        """Finish row-sum reduction after P is published to SMEM."""
        del stage_info
        if cutlass.const_expr(self.cfg.generation_verify_len):
            # The generation FMHA adds each pair to one of four FP32 stripes, then merges
            # them pairwise and folds the preceding tiles into this sum with one FMA.
            a = b = c = d = (Float32(0), Float32(0))
            for i in cutlass.range_constexpr(0, 64, 8):
                a = add_packed_f32x2(a, (qk_acc_regs[i], qk_acc_regs[i + 1]))
                b = add_packed_f32x2(b, (qk_acc_regs[i + 2], qk_acc_regs[i + 3]))
                c = add_packed_f32x2(c, (qk_acc_regs[i + 4], qk_acc_regs[i + 5]))
                d = add_packed_f32x2(d, (qk_acc_regs[i + 6], qk_acc_regs[i + 7]))
            pairs = add_packed_f32x2(add_packed_f32x2(a, b), add_packed_f32x2(c, d))
            tile_sum = pairs[0] + pairs[1]
            updated = fma_packed_f32x2(
                (row_sum, row_sum),
                (correction_factor_out, correction_factor_out),
                (tile_sum, tile_sum),
            )[0]
            return updated, updated
        row_sum = row_sum * correction_factor_out
        row_sum_vec = (Float32(0), Float32(0))
        for i in cutlass.range_constexpr(0, 64, 2):
            row_sum_vec = add_packed_f32x2(
                row_sum_vec,
                (qk_acc_regs[i], qk_acc_regs[i + 1]),
            )
        row_sum = row_sum_vec[0] + row_sum_vec[1] + row_sum
        return row_sum, row_sum

    @consumer_work(work_attrs=WorkAttr.AUXILIARY, returns=(row_sum_odd, row_sum_out_odd))
    @cute.jit
    def finish_row_sum_odd(
        self,
        stage_info: StageInfo,
        *,
        qk_acc_regs_odd,
        row_sum_odd,
        correction_factor_out_odd,
    ):
        """Finish odd-lane row-sum reduction after P is published to SMEM."""
        del stage_info
        row_sum = row_sum_odd * correction_factor_out_odd
        row_sum_vec = (Float32(0), Float32(0))
        for i in cutlass.range_constexpr(0, 64, 2):
            row_sum_vec = add_packed_f32x2(
                row_sum_vec,
                (qk_acc_regs_odd[i], qk_acc_regs_odd[i + 1]),
            )
        row_sum = row_sum_vec[0] + row_sum_vec[1] + row_sum
        return row_sum, row_sum

    @cute.jit
    def _load_s_impl(
        self,
        stage_info: StageInfo,
        *,
        qk_acc_regs,
        row_max,
        row_sum,
        row_sum_out,
        row_max_new,
        correction_factor_out,
        no_correction_out,
        cached_mask_low=None,
        cached_mask_high=None,
    ):
        """Load S from TMEM and compute the local row max."""
        del row_sum_out, row_max_new, correction_factor_out, no_correction_out
        cfg = self.cfg
        tidx = cute.arch.thread_idx()[0]
        num_compute_threads = cfg.num_compute_warps * cfg.threads_per_warp
        local_tidx = tidx % num_compute_threads
        stage_idx = stage_info.stage_idx

        work_tile = stage_info.work_tile
        K = Int32(work_tile.k_len)
        k_index = work_tile.k_index_base + Int32(stage_info.loop_offset)
        tile_offset_k = k_index * Int32(cfg.mma_qk_tiler[1])
        needs_row_causal_mask = cutlass.const_expr(cfg.mask_type == MaskType.CAUSAL.value)
        group_needs_mask = kv_tile_needs_right_mask(
            tile_offset_k,
            Int32(cfg.mma_qk_tiler[1]),
            K,
        )

        neg_inf = Float32(-Float32.inf)
        row_max_tile = row_max
        warp_id = local_tidx >> 5
        tmem_warp_row_id = self.tmem_base_addr + warp_id * TCGEN05_32B_REGS_PER_LOAD
        stage_offset = stage_idx * 64
        tmem_raw_addr = (tmem_warp_row_id << 16) | stage_offset
        t2r_shape = TCGEN05_32B_SHAPE
        for load_idx in cutlass.range_constexpr(2):
            curr_addr = tmem_raw_addr + load_idx * TCGEN05_32B_REGS_PER_LOAD
            tmem_ptr = prims.make_tmem_ptr(curr_addr, Float32)
            loaded = prims.tcgen05_ld(t2r_shape, tmem_ptr, num=TCGEN05_32B_REGS_PER_LOAD)
            qk_acc_regs.store(loaded, load_idx * TCGEN05_32B_REGS_PER_LOAD)

        if cutlass.const_expr(cfg.page_size == 1 and not cfg.generation_verify_len):
            group_needs_mask = True
        if cutlass.const_expr(
            isinstance(self.page_offsets, SparseKVIndices) and not self.page_offsets.is_bound
        ):
            self.page_offsets.bind_query_row(
                work_tile.tile_idx[2], self.request_lengths[0], self.request_lengths[1]
            )
        else:
            pass

        if cutlass.const_expr(cached_mask_low is not None):
            mask_routes = CachedSparseMask((cached_mask_low, cached_mask_high), False)
            # The cached invalid bits already include the live K boundary.
            # Whole valid halves need no per-score masking instructions.
            if cutlass.const_expr(not needs_row_causal_mask):
                group_needs_mask = (cached_mask_low | cached_mask_high) != Int32(0)
        if group_needs_mask:
            tidx_col = (local_tidx >> EPILOGUE_COLUMN_GROUP_SHIFT) << EPILOGUE_COLUMN_GROUP_SHIFT
            for i in cutlass.range_constexpr(64):
                token_idx = tile_offset_k + tidx_col + Int32(i)
                if cutlass.const_expr(cfg.generation_verify_len):
                    # The native generation pool zero-fills a missing physical row inside the
                    # causal prefix. Only keys beyond the semantic length are softmax-masked.
                    token_is_visible = token_idx < K
                else:
                    token_is_visible = not mask_routes.is_invalid(token_idx, work_tile.tile_idx[2])
                qk_acc_regs[i] = qk_acc_regs[i] if token_is_visible else neg_inf

        max0 = neg_inf
        max1 = neg_inf
        max2 = neg_inf
        max3 = neg_inf
        for i in cutlass.range_constexpr(16):
            max0 = fmax_f32(max0, qk_acc_regs[i])
            max1 = fmax_f32(max1, qk_acc_regs[i + 16])
            max2 = fmax_f32(max2, qk_acc_regs[i + 32])
            max3 = fmax_f32(max3, qk_acc_regs[i + 48])
        row_max_tile = fmax_f32(
            row_max_tile,
            fmax_f32(fmax_f32(max0, max1), fmax_f32(max2, max3)),
        )
        cute.arch.fence_view_async_tmem_load()
        return (
            qk_acc_regs,
            row_max,
            row_sum,
            row_sum,
            row_max_tile,
            Float32(1),
            Int32(1),
        )

    @consumer_work(
        returns=(
            qk_acc_regs,
            row_max,
            row_sum,
            row_sum_out,
            row_max_new,
            correction_factor_out,
            no_correction_out,
        ),
    )
    @cute.jit
    def load_s(
        self,
        stage_info: StageInfo,
        *,
        qk_acc_regs,
        row_max,
        row_sum,
        row_sum_out,
        row_max_new,
        correction_factor_out,
        no_correction_out,
    ):
        """Load S for the even softmax group."""
        return self._load_s_impl(
            stage_info,
            qk_acc_regs=qk_acc_regs,
            row_max=row_max,
            row_sum=row_sum,
            row_sum_out=row_sum_out,
            row_max_new=row_max_new,
            correction_factor_out=correction_factor_out,
            no_correction_out=no_correction_out,
        )

    @consumer_work(
        returns=(
            qk_acc_regs,
            row_max,
            row_sum,
            row_sum_out,
            row_max_new,
            correction_factor_out,
            no_correction_out,
        ),
    )
    @cute.jit
    def load_s_cached(
        self,
        stage_info: StageInfo,
        *,
        qk_acc_regs,
        row_max,
        row_sum,
        row_sum_out,
        row_max_new,
        correction_factor_out,
        no_correction_out,
        cached_mask_low,
        cached_mask_high,
    ):
        """Load S for the even softmax group."""
        return self._load_s_impl(
            stage_info,
            qk_acc_regs=qk_acc_regs,
            row_max=row_max,
            row_sum=row_sum,
            row_sum_out=row_sum_out,
            row_max_new=row_max_new,
            correction_factor_out=correction_factor_out,
            no_correction_out=no_correction_out,
            cached_mask_low=cached_mask_low,
            cached_mask_high=cached_mask_high,
        )

    @consumer_work(
        returns=(
            qk_acc_regs_odd,
            row_max_odd,
            row_sum_odd,
            row_sum_out_odd,
            row_max_new_odd,
            correction_factor_out_odd,
            no_correction_out_odd,
        ),
    )
    @cute.jit
    def load_s_odd(
        self,
        stage_info: StageInfo,
        *,
        qk_acc_regs_odd,
        row_max_odd,
        row_sum_odd,
        row_sum_out_odd,
        row_max_new_odd,
        correction_factor_out_odd,
        no_correction_out_odd,
    ):
        """Load S for the odd softmax group."""
        return self._load_s_impl(
            stage_info,
            qk_acc_regs=qk_acc_regs_odd,
            row_max=row_max_odd,
            row_sum=row_sum_odd,
            row_sum_out=row_sum_out_odd,
            row_max_new=row_max_new_odd,
            correction_factor_out=correction_factor_out_odd,
            no_correction_out=no_correction_out_odd,
        )

    @cute.jit
    def _finish_softmax_impl(
        self,
        stage_info: StageInfo,
        *,
        qk_acc_regs,
        row_max,
        row_sum,
        row_sum_out,
        row_max_new,
        correction_factor_out,
        no_correction_out,
        softmax_group_id: cutlass.Constexpr[int] = 0,
    ):
        """Finish row-max exchange, online correction, and P exponentiation."""
        del row_sum_out, correction_factor_out, no_correction_out
        cfg = self.cfg
        tidx = cute.arch.thread_idx()[0]
        num_compute_threads = cfg.num_compute_warps * cfg.threads_per_warp
        local_tidx = tidx % num_compute_threads
        neg_inf = Float32(-Float32.inf)
        row_max_prev = row_max
        row_sum_prev = row_sum
        row_max_tile = row_max_new

        group_exchange_base = Int32(softmax_group_id * num_compute_threads)
        self.smem_exchange[group_exchange_base + local_tidx] = row_max_tile
        prims.barrier_cta_sync(
            cfg.softmax_sync_bar_id + softmax_group_id,
            thread_count=cfg.softmax_sync_threads,
        )
        peer_idx = (local_tidx + 64) % num_compute_threads
        row_max_tile = fmax_f32(row_max_tile, self.smem_exchange[group_exchange_base + peer_idx])
        # The exchange buffer is reused on the next KV iteration.  Keep every
        # peer read ahead of any warp's next write to the same slot.
        prims.barrier_cta_sync(
            cfg.softmax_sync_bar_id + softmax_group_id,
            thread_count=cfg.softmax_sync_threads,
        )

        row_max_new = fmax_f32(row_max_prev, row_max_tile)
        row_has_values = row_max_new != neg_inf
        safe_row_max_prev = row_max_prev if row_has_values else Float32(0)
        safe_row_max_new = row_max_new if row_has_values else Float32(0)
        # Exact max equality makes the correction scale exactly one. Keep that
        # lane on the identity value and avoid issuing exp2 altogether.
        max_changed = safe_row_max_prev != safe_row_max_new
        correction_factor = Float32(1)
        if max_changed:
            correction_factor = cute.math.exp2(
                (safe_row_max_prev - safe_row_max_new) * self.scale_softmax_log2,
                fastmath=True,
            )
        no_correction = Int32(not max_changed)

        fma_b = self.scale_softmax_log2
        fma_c = Float32(0) - safe_row_max_new * self.scale_softmax_log2
        if cutlass.const_expr(cfg.is_fp8_qkv()):
            # Use the same selected FP8 probability scale as output and LSE:
            # 448 with exact maxima, 448 * 2**-T with a rescale threshold T.
            fma_c = fma_c + fp8_log2_p_scale(cfg)
        for i in cutlass.range_constexpr(0, 64, 2):
            fma_result = fma_packed_f32x2(
                (qk_acc_regs[i], qk_acc_regs[i + 1]),
                (fma_b, fma_b),
                (fma_c, fma_c),
            )
            qk_acc_regs[i] = cute.math.exp2(fma_result[0], fastmath=True)
            qk_acc_regs[i + 1] = cute.math.exp2(fma_result[1], fastmath=True)

        return (
            qk_acc_regs,
            row_max_new,
            row_sum_prev,
            row_sum_prev,
            row_max_new,
            correction_factor,
            no_correction,
        )

    @consumer_work(
        work_attrs=WorkAttr.AUXILIARY,
        returns=(
            qk_acc_regs,
            row_max,
            row_sum,
            row_sum_out,
            row_max_new,
            correction_factor_out,
            no_correction_out,
        ),
    )
    @cute.jit
    def finish_softmax(
        self,
        stage_info: StageInfo,
        *,
        qk_acc_regs,
        row_max,
        row_sum,
        row_sum_out,
        row_max_new,
        correction_factor_out,
        no_correction_out,
    ):
        """Finish softmax for the even group after S release."""
        return self._finish_softmax_impl(
            stage_info,
            qk_acc_regs=qk_acc_regs,
            row_max=row_max,
            row_sum=row_sum,
            row_sum_out=row_sum_out,
            row_max_new=row_max_new,
            correction_factor_out=correction_factor_out,
            no_correction_out=no_correction_out,
            softmax_group_id=0,
        )

    @consumer_work(
        work_attrs=WorkAttr.AUXILIARY,
        returns=(
            qk_acc_regs_odd,
            row_max_odd,
            row_sum_odd,
            row_sum_out_odd,
            row_max_new_odd,
            correction_factor_out_odd,
            no_correction_out_odd,
        ),
    )
    @cute.jit
    def finish_softmax_odd(
        self,
        stage_info: StageInfo,
        *,
        qk_acc_regs_odd,
        row_max_odd,
        row_sum_odd,
        row_sum_out_odd,
        row_max_new_odd,
        correction_factor_out_odd,
        no_correction_out_odd,
    ):
        """Finish softmax for the odd group after S release."""
        return self._finish_softmax_impl(
            stage_info,
            qk_acc_regs=qk_acc_regs_odd,
            row_max=row_max_odd,
            row_sum=row_sum_odd,
            row_sum_out=row_sum_out_odd,
            row_max_new=row_max_new_odd,
            correction_factor_out=correction_factor_out_odd,
            no_correction_out=no_correction_out_odd,
            softmax_group_id=1,
        )


# =====================================================================
# SmemPResource — P in SMEM, UmmaConsumerAsync pipeline
# =====================================================================


@dataclass(kw_only=True)
class SmemPResource(HighThroughputMlaResource):
    """SMEM P buffer.  Producer: SoftmaxTask.  Consumer: MmaTask (PV MMA).

    Pipeline: UmmaConsumerAsync, 2 stages.
    """

    smem_p: Any = None
    cfg: cutlass.Constexpr = field(default_factory=MlaDecodeConfig)
    cta_rank: Any = field(init=False, default=None)
    desc_p_base: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    _task_local_specs: ClassVar[tuple[tuple, ...]] = (
        ("desc_p_base", Int64, Int64(0), "SMEM descriptor for staged P."),
    )

    @cute.jit
    def _store_p_impl(self, stage_info: StageInfo, *, qk_acc_regs) -> None:
        """Store softmax P tile to SMEM for PV MMA.

        Converts P values to FP16 and stores to SMEM with correct swizzle layout.
        """
        cfg = self.cfg
        stage_idx = stage_info.stage_idx
        num_mma_ctas = cfg.num_mma_ctas

        tidx = cute.arch.thread_idx()[0]
        num_compute_threads = cfg.num_compute_warps * cfg.threads_per_warp
        local_tidx = tidx % num_compute_threads
        lane_idx = local_tidx & 31
        warp_idx = local_tidx >> 5

        # Convert F32 -> QKV dtype into a vectorized local buffer.
        qkv_element_dtype = qkv_dtype(cfg)
        s_regs = cutlass.Array(qkv_element_dtype, 64, space=cutlass.AddressSpace.rmem)
        s_regs.store(qk_acc_regs.load(0, 64).to(qkv_element_dtype), 0)

        # Compute SMEM P stage offset
        sp_stage_stride_elems = cutlass.const_expr(
            cfg.mma_pv_tiler[0] // num_mma_ctas * cfg.mma_pv_tiler[2] * cfg.iterations_pv_k
        )
        smem_p_base_bytes = (
            self.smem_p.data_ptr().toint(cutlass.Int32)
            + stage_idx * sp_stage_stride_elems * cfg.qkv_dtype_bytes
        )

        if cutlass.const_expr(cfg.is_fp8_qkv()):
            # FP8 P layout:
            # S<2,4,3> o ((64,32),1,2,(2,2)):((64,1),0,32,(4096,8192)).
            # Each universal SMEM copy is 128 bits, i.e. 16 E4M3 elements.
            # Lane pairs write opposite halves of the 128B swizzled row.  The
            # signed strides below walk the four 16B blocks inside that row.
            m = ((lane_idx >> 1) & 3) * 128
            base = cutlass.Int32(0)
            base = base + (lane_idx & 1) * 64
            base = base + (lane_idx >> 3) * 512
            base = base + (warp_idx & 1) * 2048
            base = base + (warp_idx >> 1) * 4096
            swizzle_xor = m ^ ((m & 384) >> 3)
            off_base = base + swizzle_xor

            stride_a = cutlass.Int32(16)
            if (m & 128) != 0:
                stride_a = cutlass.Int32(-16)
            stride_b = cutlass.Int32(32)
            if (m & 256) != 0:
                stride_b = cutlass.Int32(-32)

            dst_blk_offs = (
                cutlass.Int32(0),
                stride_a,
                stride_b,
                stride_a + stride_b,
            )
            for blk in cutlass.range_constexpr(4):
                src_blk_base = blk * 16
                dst_blk_addr = smem_p_base_bytes + off_base + dst_blk_offs[blk]
                vec = s_regs.load(src_blk_base, 16)
                smem_ptr = cutlass.inttoptr(dst_blk_addr, 3, qkv_element_dtype)
                smem_ptr.store(vec, alignment=16)

        # Fence between SMEM store and MMA read
        prims.fence_proxy(
            kind=prims.Proxy.ASYNC_SHARED,
            space=prims.SharedSpace.shared_cta,
        )

    @producer_work
    @cute.jit
    def store_p(self, stage_info: StageInfo, *, qk_acc_regs) -> None:
        """Store P from the even softmax group."""
        self._store_p_impl(stage_info, qk_acc_regs=qk_acc_regs)

    @producer_work
    @cute.jit
    def store_p_odd(self, stage_info: StageInfo, *, qk_acc_regs_odd) -> None:
        """Store P from the odd softmax group."""
        self._store_p_impl(stage_info, qk_acc_regs=qk_acc_regs_odd)

    @consumer_work(returns=desc_p_base)
    @cute.jit
    def p_desc(self, stage_info: StageInfo):
        """MMA warp builds P SMEM descriptor for PV MMA."""
        cfg = self.cfg
        sp_stage_stride_elems = cutlass.const_expr(
            cfg.mma_pv_tiler[0] // cfg.num_mma_ctas * cfg.mma_pv_tiler[2] * cfg.iterations_pv_k
        )
        sp_ptr = self.smem_p.data_ptr(stage_info.stage_idx * sp_stage_stride_elems)
        desc_p = Int64(
            prims.Tcgen05SmemDesc.build(
                start_address=sp_ptr.toint(Int32),
                leading_byte_offset=p_desc_leading_byte_offset(cfg),
                stride_byte_offset=p_desc_stride_byte_offset(cfg),
                layout=p_desc_layout(cfg),
            )
        )
        return desc_p


# =====================================================================
# TmemCorrResource — Correction factors via TMEM, Async pipeline
# =====================================================================


@dataclass(kw_only=True)
class TmemCorrResource(HighThroughputMlaResource):
    """Correction factors in TMEM.  Producer: SoftmaxTask.  Consumer: CorrectionTask.

    Pipeline: Async, 2 stages.
    Carries (row_sum, row_max, correction_factor, no_correction) per thread.
    """

    tmem_base_addr: Any = None
    smem_exchange: Any = None
    cfg: cutlass.Constexpr = field(default_factory=MlaDecodeConfig)
    cta_rank: Any = field(init=False, default=None)
    final_row_stats: Any = field(init=False, default=None)
    score_resource: Any = None
    page_offsets: Any = None
    row_sum: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    row_max: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    epilogue_row_sum: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    epilogue_row_max: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    correction_factor: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    no_correction: cutlass.Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    _task_local_specs: ClassVar[tuple[tuple, ...]] = (
        ("row_sum", Float32, Float32(0), "Final running row sum."),
        ("row_max", Float32, Float32(0), "Final running row max."),
        ("epilogue_row_sum", Float32, Float32(0), "Final exchanged row sum."),
        ("epilogue_row_max", Float32, Float32(0), "Final row max for LSE."),
        (
            "correction_factor",
            Float32,
            Float32(0),
            "Correction factor for the previous O tile.",
        ),
        ("no_correction", Int32, Int32(0), "Whether O correction may be skipped."),
    )

    @consumer_work(
        work_attrs=WorkAttr.AUXILIARY,
        returns=(row_sum, row_max, correction_factor, no_correction),
    )
    @cute.jit
    def init_load_state(self, stage_info: StageInfo):
        """Create row-stat variables consumed by correction and epilogue code."""
        del stage_info
        self.cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        self.final_row_stats = cutlass.Array(
            Float32,
            2,
            space=cutlass.AddressSpace.rmem,
        )
        return Float32(0), Float32(0), Float32(0), Int32(0)

    @cute.jit
    def _store_corr_impl(
        self,
        stage_info: StageInfo,
        *,
        row_sum_out,
        row_max_new,
        correction_factor_out,
        no_correction_out,
    ) -> None:
        """Store correction factors [row_sum, row_max, correction, no_correction] to TMEM."""
        cfg = self.cfg
        stage_idx = stage_info.stage_idx

        tidx = cute.arch.thread_idx()[0]
        num_compute_threads = cfg.num_compute_warps * cfg.threads_per_warp
        local_tidx = tidx % num_compute_threads
        warp_id = local_tidx >> 5

        col_offset = cfg.correction_factor_offset + stage_idx * 4
        tmem_warp_row_id = self.tmem_base_addr + warp_id * TCGEN05_32B_REGS_PER_LOAD
        # tcgen05 addresses pack the TMEM row into the high 16 bits.  Each warp
        # owns one correction row and four adjacent columns for sum/max/scale.
        tmem_raw_addr = (tmem_warp_row_id << 16) | col_offset
        tmem_ptr_arr = prims.make_tmem_ptr(tmem_raw_addr, Float32)

        correction_regs = cutlass.Array(Float32, 4, space=cutlass.AddressSpace.rmem)
        correction_regs[0] = row_sum_out
        correction_regs[1] = row_max_new
        correction_regs[2] = correction_factor_out
        correction_regs[3] = prims.mov_b32(no_correction_out, target_type=Float32)

        prims.tcgen05_st(
            TCGEN05_32B_SHAPE,
            tmem_ptr_arr,
            correction_regs[0:4],
        )
        cute.arch.fence_view_async_tmem_store()

    @producer_work
    @cute.jit
    def store_corr(
        self,
        stage_info: StageInfo,
        *,
        row_sum_out,
        row_max_new,
        correction_factor_out,
        no_correction_out,
    ) -> None:
        """Store correction metadata for the even softmax group."""
        self._store_corr_impl(
            stage_info,
            row_sum_out=row_sum_out,
            row_max_new=row_max_new,
            correction_factor_out=correction_factor_out,
            no_correction_out=no_correction_out,
        )

    @producer_work
    @cute.jit
    def store_corr_odd(
        self,
        stage_info: StageInfo,
        *,
        row_sum_out_odd,
        row_max_new_odd,
        correction_factor_out_odd,
        no_correction_out_odd,
    ) -> None:
        """Store correction metadata for the odd softmax group."""
        self._store_corr_impl(
            stage_info,
            row_sum_out=row_sum_out_odd,
            row_max_new=row_max_new_odd,
            correction_factor_out=correction_factor_out_odd,
            no_correction_out=no_correction_out_odd,
        )

    @consumer_work(returns=(row_sum, row_max, correction_factor, no_correction))
    @cute.jit
    def load_corr(self, stage_info: StageInfo):
        """Load correction factors from TMEM."""
        cfg = self.cfg
        stage_idx = stage_info.stage_idx

        tidx = cute.arch.thread_idx()[0]
        # Use local tidx within 4-warp correction group (matching bare-metal)
        local_tidx = tidx % (cfg.num_compute_warps * cfg.threads_per_warp)
        warp_id = local_tidx >> 5

        col_offset = cfg.correction_factor_offset + stage_idx * 4
        tmem_warp_row_id = self.tmem_base_addr + warp_id * TCGEN05_32B_REGS_PER_LOAD
        # Load from the same packed row/column address used by store_corr so the
        # correction consumer sees the row statistics for its current stage.
        tmem_raw_addr = (tmem_warp_row_id << 16) | col_offset
        tmem_ptr_arr = prims.make_tmem_ptr(tmem_raw_addr, Float32)

        prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
        loaded = prims.tcgen05_ld(
            TCGEN05_32B_SHAPE,
            tmem_ptr_arr,
            num=4,
        )

        self.final_row_stats[0] = loaded[0]
        self.final_row_stats[1] = loaded[1]
        return loaded[0], loaded[1], loaded[2], loaded[3].bitcast(Int32)

    @consumer_work(work_attrs=WorkAttr.AUXILIARY, returns=(epilogue_row_sum, epilogue_row_max))
    @cute.jit
    def prepare_epilogue_slice_store(self, stage_info: StageInfo):
        """Exchange final row statistics once before per-slice O stores."""
        del stage_info
        cfg = self.cfg
        tidx = cute.arch.thread_idx()[0]
        row_sum = self.final_row_stats[0]
        row_max = self.final_row_stats[1]

        num_compute_threads = cfg.num_compute_warps * cfg.threads_per_warp
        local_tidx = tidx % num_compute_threads
        smem_ex_ptr = cutlass.inttoptr(
            self.smem_exchange + local_tidx * 4,
            3,
            Float32,
        )
        smem_ex_ptr.store(row_sum)
        prims.barrier_cta_sync(cfg.epilogue_sync_bar_id, thread_count=cfg.epilogue_sync_threads)
        # The two CTAs in the cluster own complementary halves of the 2CTA row.
        # Exchanging row sums through SMEM gives both epilogue slices the same
        # denominator while preserving each CTA's local row max for LSE.
        peer_idx = (local_tidx + 64) % num_compute_threads
        peer_ptr = cutlass.inttoptr(
            self.smem_exchange + peer_idx * 4,
            3,
            Float32,
        )
        row_sum = row_sum + peer_ptr.load()
        prims.barrier_cta_sync(cfg.epilogue_sync_bar_id, thread_count=cfg.epilogue_sync_threads)
        return row_sum, row_max


# =====================================================================
# TmemOResource — O accumulator in TMEM, UmmaProducerAsync pipeline
# =====================================================================


@dataclass(kw_only=True)
class TmemOResource(HighThroughputMlaResource):
    """TMEM O accumulator.  Producer: Mma (PV MMA).  Consumer: Correction.

    Pipeline: UmmaProducerAsync, 1 stage.
    """

    tmem_base_addr: Any = None
    tmem_corr_ref: Any = None  # Reference to TmemCorrResource for correction data
    smem_p: Any = None  # SMEM P for PV MMA
    cfg: cutlass.Constexpr = field(default_factory=MlaDecodeConfig)
    cta_rank: Any = field(init=False, default=None)
    is_leader: Any = field(init=False, default=None)

    @producer_work
    @cute.jit
    def pv_mma_n_major(
        self,
        stage_info: StageInfo,
        *,
        desc_p_base,
        desc_v_base,
        pv_n_idx: cutlass.Constexpr[int],
        pv_k_idx: cutlass.Constexpr[int],
        is_tail: cutlass.Constexpr[bool] = False,
    ) -> None:
        """Issue PV MMA in output-N-major order for per-slice O tokens."""
        cfg = self.cfg

        pv_j = pv_n_idx
        pv_i = pv_k_idx
        tmem_o_base_addr = self.tmem_base_addr + cfg.tmem_o_offset
        tmem_o_addr = tmem_o_base_addr + pv_j * 128

        idesc_pv = prims.Tcgen05InstrDesc.build(
            c_dtype=Float32,
            a_dtype=qkv_dtype(cfg),
            b_dtype=qkv_dtype(cfg),
            n_dim=cfg.mma_pv_tiler[1],
            m_dim=cfg.mma_pv_tiler[0],
            b_major=1,
        )
        mma_kind = mma_kind_for_qkv(cfg)
        cta_group = prims.CTAGroup.CTA_2
        is_leader_cta = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) == 0

        sp_copy_elems = cutlass.const_expr(
            cfg.mma_pv_tiler[0] // cfg.num_mma_ctas * cfg.mma_pv_tiler[2]
        )
        desc_p_delta = cutlass.const_expr(sp_copy_elems // 8)
        if cutlass.const_expr(cfg.is_fp8_qkv()):
            desc_p_delta = cutlass.const_expr(256)
        desc_p = desc_p_base + pv_i * desc_p_delta

        pv_k_block_count = cutlass.const_expr(cfg.mma_pv_tiler[2] // mma_k_step_for_qkv(cfg))
        scale_d_pv = Boolean(True)
        if cutlass.const_expr(pv_i == 0):
            scale_d_pv = Boolean(stage_info.loop_offset != Int32(stage_info.loop_start))

        if is_leader_cta:
            for k_block in cutlass.range_constexpr(pv_k_block_count):
                if prims.elect_sync():
                    prims.tcgen05_mma(
                        mma_kind,
                        cta_group,
                        prims.make_tmem_ptr(tmem_o_addr, Float32),
                        desc_p + k_block * 2,
                        desc_v_base + k_block * (256 if cfg.is_fp8_qkv() else 128),
                        idesc_pv,
                        Boolean(scale_d_pv),
                    )
                scale_d_pv = Boolean(True)

    @consumer_work
    @cute.jit
    def rescale_o_slice(
        self,
        stage_info: StageInfo,
        *,
        correction_factor,
        no_correction,
        iter_n: cutlass.Constexpr[int],
    ) -> None:
        """Rescale one PV output-N slice after its O token is ready."""
        cfg = self.cfg
        tidx = cute.arch.thread_idx()[0]
        local_tidx = tidx % (cfg.num_compute_warps * cfg.threads_per_warp)
        tmem_warp_row_id = (
            self.tmem_base_addr + (local_tidx >> WARP_LANE_SHIFT) * TCGEN05_32B_REGS_PER_LOAD
        )
        tmem_raw_addr = (tmem_warp_row_id << 16) | (
            cfg.tmem_o_offset + iter_n * (cfg.mma_pv_tiler[1] // cfg.warps_in_n)
        )

        t2r_shape = TCGEN05_32B_SHAPE
        num_tmem_ops = 4
        skip_correction = prims.vote_sync(
            cute.arch.FULL_MASK,
            no_correction == 1,
            prims.VoteSync.ALL,
        )
        if not skip_correction:
            for idx in cutlass.range_constexpr(num_tmem_ops):
                curr_addr = tmem_raw_addr + idx * TCGEN05_32B_REGS_PER_LOAD
                tmem_ptr = prims.make_tmem_ptr(curr_addr, Float32)
                chunk = prims.tcgen05_ld(t2r_shape, tmem_ptr, num=TCGEN05_32B_REGS_PER_LOAD)
                scaled = chunk * cutlass.full_like(chunk, correction_factor)
                prims.tcgen05_st(t2r_shape, tmem_ptr, scaled)

        prims.tcgen05_wait(kind=prims.Tcgen05Wait.STORE)
        cute.arch.fence_view_async_tmem_store()


# =====================================================================
# GmemOResource — Output to GMEM (no pipeline)
# =====================================================================


@dataclass(kw_only=True)
class GmemOResource(HighThroughputMlaResource):
    """Final output: direct stores or staged quantization with a TMA consumer."""

    smem_o: Any = None
    tma_o_desc: Any = None
    output: Any = None
    lse: Any = None
    tmem_o_ref: Any = None  # Reference to TmemOResource for tmem_base_addr
    tmem_corr_ref: Any = None  # Reference to TmemCorrResource for correction data
    output_scale: Any = None
    page_offsets: Any = None
    attention_sinks: Any = None
    output_quant: cutlass.Constexpr = None
    output_quant_args: Any = None
    lse_in_natural_log: cutlass.Constexpr[bool] = False
    scale_softmax_log2: Any = None
    smem_exchange: Any = None  # SMEM for row_sum exchange (as Int32 base addr)
    cu_seqlens_q: Any = None
    logical_num_heads_q: cutlass.Constexpr[int] = 128
    logical_seq_len_q: Int32 = 1
    cfg: cutlass.Constexpr = field(default_factory=MlaDecodeConfig)

    # Normalize one output row, including its head's sink mass and any FP8 probability
    # scale.
    @cute.jit
    def _normalization_scale(self, row_sum, row_max, local_tidx, blk_coord, stage_info):
        """Compute output normalization including sink mass and the final source's V units.

        Row sums retain the FP8 probability scale. Apply tensor-FP8 V descale
        only to O, after denominator/sink normalization; it must not change LSE."""
        safe_sum = row_sum if row_sum > Float32(0) else Float32(1)
        scale = self.output_scale * cute.math.rcp(safe_sum, approx=True)
        if cutlass.const_expr(self.attention_sinks is not None):
            head = (
                Int32(blk_coord[1]) * self.cfg.mma_qk_tiler[0]
                + Int32(blk_coord[0]) * (self.cfg.mma_qk_tiler[0] // self.cfg.num_mma_ctas)
                + (local_tidx & Int32(63))
            )
            if cutlass.const_expr(
                isinstance(self.logical_seq_len_q, int) and self.logical_seq_len_q == 1
            ):
                # Preserve the cheap single-query mapping, including padded heads.
                head = cute.math.min(head, Int32(self.logical_num_heads_q - 1))
            sink = Float32(self.attention_sinks[head])
            scale = Float32(0)
            if row_sum > Float32(0) and sink != Float32(Float32.inf):
                max_log2 = row_max * self.scale_softmax_log2
                sink_log2 = sink * Float32(LOG2_E)
                norm_max = cute.math.max(max_log2, sink_log2)
                rescale = cute.math.exp2(max_log2 - norm_max, fastmath=True)
                inv_quant = Float32(fp8_p_scale_rcp(self.cfg) if self.cfg.is_fp8_qkv() else 1.0)
                denominator = row_sum * inv_quant * rescale + cute.math.exp2(
                    sink_log2 - norm_max, fastmath=True
                )
                scale = (
                    self.output_scale
                    * inv_quant
                    * rescale
                    * cute.math.rcp(denominator, approx=True)
                )
        return scale

    @cute.jit
    def _query_row_state(self, row_in_tile, query_tile_idx, batch_idx):
        """Map one physical flat-tile row to public storage."""
        return flat_query_row_state(
            row_in_tile,
            query_tile_idx,
            self.cfg.mma_qk_tiler[0],
            self.logical_num_heads_q,
            self.logical_seq_len_q,
            self.cu_seqlens_q,
            batch_idx,
        )

    @producer_work
    @cute.jit
    def epilogue_store_slice(
        self,
        stage_info: StageInfo,
        *,
        row_sum,
        row_max,
        iter_n: cutlass.Constexpr[int],
    ) -> None:
        """Store one output-N slice after its O pipeline token is ready."""
        cfg = self.cfg
        tidx = cute.arch.thread_idx()[0]
        blk_coord = stage_info.work_tile.tile_idx

        num_compute_threads = cfg.num_compute_warps * cfg.threads_per_warp
        local_tidx = tidx % num_compute_threads

        tmem_base_addr = self.tmem_o_ref.tmem_base_addr
        tmem_warp_row_id = (
            tmem_base_addr + (local_tidx >> WARP_LANE_SHIFT) * TCGEN05_32B_REGS_PER_LOAD
        )
        tmem_raw_addr = (tmem_warp_row_id << 16) | (
            cfg.tmem_o_offset + iter_n * (cfg.mma_pv_tiler[1] // cfg.warps_in_n)
        )

        t2r_shape = TCGEN05_32B_SHAPE
        num_tmem_loads = 4
        qk_acc_regs = cutlass.Array(Float32, 128, space=cutlass.AddressSpace.rmem)
        row_has_values = row_sum > Float32(0)
        norm_scale = self._normalization_scale(row_sum, row_max, local_tidx, blk_coord, stage_info)

        tile_h = cfg.mma_pv_tiler[0] // cfg.num_mma_ctas
        tile_d = cfg.mma_pv_tiler[1]
        tidx_g = local_tidx & EPILOGUE_THREAD_TILE_MASK
        g_i = tidx_g & EPILOGUE_ROW_MASK
        g_j = (tidx_g >> EPILOGUE_COLUMN_GROUP_SHIFT) * EPILOGUE_THREAD_TILE_THREADS

        logical_num_heads_q = Int32(self.logical_num_heads_q)
        physical_tile_rows = Int32(cfg.mma_qk_tiler[0])
        D = cfg.latent_dim
        head_tile_idx = blk_coord[0]
        seq_q_idx = blk_coord[1]
        batch_idx = blk_coord[2]
        row_in_tile = head_tile_idx * tile_h + g_i
        (
            _storage_flat_query_row,
            logical_head_idx,
            logical_q_idx,
            _,
            query_is_valid,
        ) = self._query_row_state(row_in_tile, seq_q_idx, batch_idx)

        for load_idx in cutlass.range_constexpr(num_tmem_loads):
            curr_addr = tmem_raw_addr + load_idx * TCGEN05_32B_REGS_PER_LOAD
            tmem_ptr = prims.make_tmem_ptr(curr_addr, Float32)
            loaded = prims.tcgen05_ld(t2r_shape, tmem_ptr, num=TCGEN05_32B_REGS_PER_LOAD)
            qk_acc_regs.store(loaded, load_idx * TCGEN05_32B_REGS_PER_LOAD)
        for i in cutlass.range_constexpr(0, 128, 2):
            scaled = mul_packed_f32x2(
                (qk_acc_regs[i], qk_acc_regs[i + 1]),
                (norm_scale, norm_scale),
            )
            qk_acc_regs[i] = scaled[0]
            qk_acc_regs[i + 1] = scaled[1]

        if row_in_tile < physical_tile_rows and query_is_valid:
            S_q = cutlass.Int32(self.output.shape[2]) if self.output is not None else Int32(1)
            o_base_ptr = (
                self.output.iterator.raw_ptr()
                + Int64(logical_head_idx) * Int64(D)
                + Int64(logical_q_idx) * Int64(logical_num_heads_q) * Int64(D)
                + Int64(batch_idx) * Int64(logical_num_heads_q) * Int64(D) * Int64(S_q)
            )
            output_base = o_base_ptr + iter_n * tile_d + g_j
            for load_idx in cutlass.range_constexpr(num_tmem_loads):
                for j in cutlass.range_constexpr(2):
                    offset = load_idx * TCGEN05_32B_REGS_PER_LOAD + j * FP8_OUTPUT_VECTOR_ELEMENTS
                    vec_f32 = qk_acc_regs.load(offset, FP8_OUTPUT_VECTOR_ELEMENTS)
                    vec_o = vec_f32.to(output_dtype(self.cfg))
                    (
                        output_base
                        + load_idx * TCGEN05_32B_REGS_PER_LOAD
                        + j * FP8_OUTPUT_VECTOR_ELEMENTS
                    ).nvvm_store_ext(
                        vec_o,
                        evict="noallocate",
                    )

        if cutlass.const_expr(iter_n == 0):
            lse_row_sum = row_sum
            if cutlass.const_expr(cfg.is_fp8_qkv()):
                lse_row_sum = lse_row_sum * fp8_p_scale_rcp(cfg)
            lse = (
                cute.math.log2(lse_row_sum, fastmath=True) + self.scale_softmax_log2 * row_max
                if row_has_values
                else Float32(-Float32.inf)
            )
            if cutlass.const_expr(self.lse_in_natural_log):
                lse *= Float32(LN_2)
            lse_tidx = local_tidx
            if lse_tidx < tile_h:
                lse_row_in_tile = head_tile_idx * tile_h + lse_tidx
                (
                    _storage_flat_lse_row,
                    logical_lse_head_idx,
                    logical_lse_q_idx,
                    _,
                    lse_query_is_valid,
                ) = self._query_row_state(lse_row_in_tile, seq_q_idx, batch_idx)
                if lse_row_in_tile < physical_tile_rows and lse_query_is_valid:
                    if cutlass.const_expr(self.lse is not None):
                        S_q = cutlass.Int32(self.lse.shape[1]) if self.lse is not None else Int32(1)
                        lse_base_ptr = (
                            self.lse.iterator.raw_ptr()
                            + Int64(logical_lse_head_idx)
                            + Int64(logical_lse_q_idx) * Int64(logical_num_heads_q)
                            + Int64(batch_idx) * Int64(logical_num_heads_q) * Int64(S_q)
                        )
                        lse_base_ptr.store(final_lse(lse, cfg.lse_base_on_e))

        prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
        cute.arch.fence_view_async_tmem_load()
