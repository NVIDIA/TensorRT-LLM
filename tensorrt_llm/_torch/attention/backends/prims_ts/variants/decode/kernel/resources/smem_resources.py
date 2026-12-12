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

"""SMEM-side resources for FMHA decode TS kernel.

Holds ``SmemQResource``, ``SmemPageOffsetsKvResource``, and ``SmemKvResource``
— the Q tile, paged-KV page-table cache, and shared K/V SMEM ring,
respectively. All three are TMA producers and tcgen05-descriptor consumers.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32, Uint8
from cutlass.experimental import primitives as prims

from cutlass.experimental.task_scheduling.enums import WorkAttr
from cutlass.experimental.task_scheduling.memory import (
    ResourceContext,
    SmemAllocation,
    TmemAllocation,
)
from cutlass.experimental.task_scheduling.resources import (
    StageInfo,
    TaskLocalVariable,
    consumer_work,
    producer_work,
)

from ....block_sparse.common import (
    block_sparse_kv_atom_size,
    prepared_kv_routes_are_block_aligned,
)
from ..config import FmhaDecodeConfig
from ..device.direct_sparse_metadata import DirectSparseMetadataView
from ..device.constants import (
    NVFP4_ROW_PACKED_WORDS,
    NVFP4_ROW_PACKET_WORDS,
    KV_INST0,
    KV_INST1,
    KV_KIND_K,
    KV_KIND_V,
    KV_TILE_256_K_SLOT_FOR_SEMANTIC_ATOM,
    Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIP_BITS,
    Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIP_MASK,
    Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD,
    SWIZZLE_128B_ROW_BYTES,
)
from .....device.stage import WorkStage
from .....device.placeholders import placeholder_local_array, placeholder_smem_array
from .....device.task import consumer_work_stage
from ..device.common import (
    TASK_CACHE_WARP_GRP_THREAD_IDX,
    TASK_CACHE_KV_PAGE_IDX_UB,
    TASK_CACHE_KV_RAW_TILE_BASE,
    TASK_CACHE_KV_WINDOW_START,
    TASK_CACHE_SEQ_LEN_KV,
    Constexpr,
    ResourceVars,
    clamp_valid_tile_idx,
    get_task_cache,
    load_nvfp4_row_scale_words,
)
from .common import DecodeGenResourceBase
from ..device.mma_kinds import kv_smem_swizzle, major_k_stride_bytes, qkv_smem_swizzle
from ..device.q_rows import (
    logical_head_batch,
    resolve_logical_q_group_idx,
    q_group_token_base,
)
from ..device.kv_tile_idx import (
    load_runtime_seq_len_kv,
    local_kv_tile_idx_for_section,
    num_skipped_kv_tiles,
    runtime_clamp_valid_tile_idx,
    runtime_last_valid_page_idx,
    runtime_local_kv_tiles,
    runtime_split_kv_global_tile_idx,
    static_split_kv_global_tile_idx,
)

if TYPE_CHECKING:
    from .smem_block_sparse_metadata import SmemBlockSparseKvMetadataResource


@dataclass(kw_only=True)
class SmemKvTileResource(DecodeGenResourceBase):
    """Single raw K or V tile in SMEM for the split K/V decode schedule.

    When Q's dtype is different from KV's dtype, `SmemTransformedKvResource`
    will be added to transform raw KV and stored in SMEM. Otherwise,
    `SmemKvTileResource` will be used directly for MMA.
    """

    # Static configuration
    cfg: Constexpr[FmhaDecodeConfig] = None
    desc_base: prims.Tcgen05SmemDesc = None
    inst_id: Constexpr[int] = 0
    kv_desc_slot: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    kv_kind: Constexpr[int] = KV_KIND_K
    prefetched_nvfp4: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    task_local_specs: ClassVar[tuple[tuple, ...]] = (
        (
            "kv_desc_slot",
            prims.Tcgen05SmemDesc,
            prims.Tcgen05SmemDesc(0),
            "SMEM descriptor for K loads consumed by QK MMA.",
        ),
        (
            "v_desc_slot",
            prims.Tcgen05SmemDesc,
            prims.Tcgen05SmemDesc(0),
            "SMEM descriptor for V loads consumed by VP MMA.",
        ),
    )
    v_desc_slot: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()

    # Linked resources
    page_offsets_kv: "SmemPageOffsetsKvResource | None" = None
    sparse_kv_metadata: "SmemBlockSparseKvMetadataResource | None" = None

    # Runtime scalars
    b_idx: Int32 = None
    h_k_idx: Int32 = None
    max_seq_len_kv: Int32 = None
    q_group_idx: Int32 = None
    seq_len_q: Int32 = None

    # GMEM pointers and tensors
    seqlens_kv: cute.Pointer | None = None
    tma_desc_k: cutlass.Pointer | None = None
    tma_desc_k_atom: cutlass.Pointer | None = None
    tma_desc_k_sf: cutlass.Pointer | None = None
    tma_desc_k_summary: cutlass.Pointer | None = None
    tma_desc_k_summary_atom: cutlass.Pointer | None = None
    tma_desc_v: cutlass.Pointer | None = None
    tma_desc_v_atom: cutlass.Pointer | None = None
    tma_desc_v_sf: cutlass.Pointer | None = None
    tma_desc_v_summary: cutlass.Pointer | None = None
    tma_desc_v_summary_atom: cutlass.Pointer | None = None

    # Allocations
    alloc: Constexpr[SmemAllocation | None] = None
    sf_alloc: Constexpr[SmemAllocation | None] = None

    # Per-task state
    smem_base_kv: cutlass.Array = None
    smem_base_kv_sf: cutlass.Array = None

    def __post_init__(self) -> None:
        """Prepare the shape-stable raw-row payload before task dispatch."""
        super().__post_init__()
        self.prefetched_nvfp4 = TaskLocalVariable(
            dtype=cutlass.Array,
            default_factory=lambda: cutlass.Array(
                Int32, NVFP4_ROW_PACKET_WORDS, space=cutlass.AddressSpace.rmem
            ),
            docs="Packed row retained after releasing raw SMEM.",
        )

    @cute.jit
    def build_desc(self, stage_info: StageInfo) -> prims.Tcgen05SmemDesc:
        """Advance the split K/V base descriptor to the committed stage."""
        tile_bytes = (
            self.cfg.smem_v_storage_tile_bytes
            if self.kv_kind == KV_KIND_V
            else self.cfg.smem_k_storage_tile_bytes
        )
        stage_offset_bytes = stage_info.stage_idx * Int32(tile_bytes)
        return self.desc_base.advance_start_address(stage_offset_bytes)

    @cute.jit
    def create_initial_task_locals(
        self, context: ResourceContext | None = None
    ) -> ResourceVars:
        """Bind the split K/V SMEM ring and build its base descriptor."""
        if cutlass.const_expr(context is not None and context.smem_base is not None):
            num_stages = (
                self.pipeline_config.num_stages
                if self.pipeline_config is not None
                else 1
            )
            inst_dtype_bytes = kv_dtype_bytes_for_kind(self.cfg, self.kv_kind)
            self.smem_base_kv = cutlass.Array(
                context.smem_base.data_ptr() + self.alloc.offset,
                dtype=Uint8
                if self.cfg.use_nvfp4_kv
                else (
                    self.cfg.v_dtype if self.kv_kind == KV_KIND_V else self.cfg.k_dtype
                ),
                shape=(
                    (
                        self.cfg.smem_v_tile_elements
                        if self.kv_kind == KV_KIND_V
                        else self.cfg.smem_k_tile_elements
                    )
                    * num_stages,
                ),
                addrspace=3,
            )
            if cutlass.const_expr(self.cfg.use_nvfp4_kv):
                self.smem_base_kv_sf = cutlass.Array(
                    context.smem_base.data_ptr() + self.sf_alloc.offset,
                    dtype=Uint8,
                    shape=(
                        self.cfg.sf_stage_tile_bytes(self.kv_kind == KV_KIND_V)
                        * num_stages,
                    ),
                    addrspace=3,
                )
                # NVFP4 KV is never consumed by MMA. The supported MMA operand types are
                # FP16, BF16, and FP8.
                self.desc_base = prims.Tcgen05SmemDesc(0)
                return {"kv_desc": cutlass.Int64(0), "v_desc": cutlass.Int64(0)}
            leading_byte_offset = Int32(
                self.cfg.tile_size_kv
                * min(self.cfg.head_dim_kv_stage, 64)
                * inst_dtype_bytes
            )
            stride_byte_offset = Int32(1024)
            if cutlass.const_expr(inst_dtype_bytes == 1):
                leading_byte_offset = Int32(
                    self.cfg.tile_size_kv * min(self.cfg.head_dim_kv_stage, 128)
                )
                stride_byte_offset = Int32(
                    major_k_stride_bytes(inst_dtype_bytes, self.cfg.head_dim_kv_stage)
                )
            if cutlass.const_expr(
                self.kv_kind == KV_KIND_V
                and (
                    (inst_dtype_bytes == 1 and self.cfg.head_dim_kv_stage <= 128)
                    or self.cfg.headdim == 64
                )
            ):
                leading_byte_offset = Int32(0)
            inst_swizzle = prims.Tcgen05SmemSwizzle.SWIZZLE_128B
            if cutlass.const_expr(inst_dtype_bytes == 1 and self.cfg.headdim == 64):
                inst_swizzle = prims.Tcgen05SmemSwizzle.SWIZZLE_64B
            self.desc_base = prims.Tcgen05SmemDesc.build(
                self.smem_base_kv,
                leading_byte_offset=leading_byte_offset,
                stride_byte_offset=stride_byte_offset,
                layout=inst_swizzle,
            )
        return {"kv_desc": cutlass.Int64(0), "v_desc": cutlass.Int64(0)}

    @cute.jit
    def create_work_tile_task_locals(
        self, context: ResourceContext | None = None
    ) -> ResourceVars:
        """Provide descriptor slots for this split K/V work tile."""
        _ = context
        return {"kv_desc": cutlass.Int64(0), "v_desc": cutlass.Int64(0)}

    def get_smem_requirements(self) -> list[SmemAllocation]:
        """Allocate this split K or V resource's staged tile ring."""
        num_stages = (
            self.pipeline_config.num_stages if self.pipeline_config is not None else 1
        )
        if self.alloc is None:
            tile_bytes = (
                self.cfg.smem_v_storage_tile_bytes
                if self.kv_kind == KV_KIND_V
                else self.cfg.smem_k_storage_tile_bytes
            )
            self.alloc = SmemAllocation(
                name=f"{self.name}",
                size_bytes=tile_bytes * num_stages,
                alignment=self.cfg.stensor_align,
            )
        allocs = [self.alloc]
        if self.cfg.use_nvfp4_kv:
            if self.sf_alloc is None:
                self.sf_alloc = SmemAllocation(
                    name=f"{self.name}Sf",
                    size_bytes=self.cfg.sf_stage_tile_bytes(self.kv_kind == KV_KIND_V)
                    * num_stages,
                    alignment=self.cfg.stensor_align,
                )
            allocs.append(self.sf_alloc)
        return allocs

    def get_tmem_requirements(self) -> list[TmemAllocation]:
        """Split K/V staging uses SMEM only."""
        return []

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_descriptor_state(self, stage_info: StageInfo) -> None:
        """Initialize split K/V consumer-side descriptor state."""
        # ConsAuxWork: initialize descriptor slots for the downstream QK/PV MMA
        # task that consumes this split K or V resource.
        self.create_initial_task_locals(stage_info.context)

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_load_state(self, stage_info: StageInfo) -> None:
        """Initialize split K/V producer-side SMEM state."""
        # ProdAuxWork: bind this split K or V SMEM ring and descriptor base
        # before the load task issues any staged K/V TMA copies.
        self.create_initial_task_locals(stage_info.context)

    def init_placeholder_state(self) -> None:
        """Create placeholder split K/V SMEM and descriptor state."""
        num_stages = (
            self.pipeline_config.num_stages if self.pipeline_config is not None else 1
        )
        smem_dtype = (
            Uint8
            if self.cfg.use_nvfp4_kv
            else (self.cfg.v_dtype if self.kv_kind == KV_KIND_V else self.cfg.k_dtype)
        )
        self.smem_base_kv = placeholder_smem_array(
            smem_dtype,
            (
                self.cfg.smem_v_tile_elements
                if self.kv_kind == KV_KIND_V
                else self.cfg.smem_k_tile_elements
            )
            * num_stages,
        )
        if self.cfg.use_nvfp4_kv:
            self.smem_base_kv_sf = placeholder_smem_array(
                Uint8,
                self.cfg.sf_stage_tile_bytes(self.kv_kind == KV_KIND_V) * num_stages,
            )
        self.desc_base = prims.Tcgen05SmemDesc(0)

    @consumer_work(returns=kv_desc_slot)
    @cute.jit
    def kv_desc(self, stage_info: StageInfo) -> prims.Tcgen05SmemDesc:
        """Publish the K descriptor consumed by QK MMA."""
        # ConsWork: advance the K descriptor to the stage committed by the
        # producer and route it through the kv_desc task-local slot.
        return self.build_desc(stage_info)

    @producer_work
    @cute.jit
    def load_k0(
        self,
        stage_info: StageInfo,
        *,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Produce the first split K tile for this schedule phase."""
        # ProdWork: K0 uses inst slot 0; the section selects HEAD/LOOP/TAIL
        # tile numbering and head_dim_stage_idx selects the H256 slice.
        self.producer_load(stage_info, KV_INST0, section, head_dim_stage_idx)

    @producer_work
    @cute.jit
    def load_k1(
        self,
        stage_info: StageInfo,
        *,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Produce the second split K tile for this schedule phase."""
        # ProdWork: K1 uses inst slot 1 but otherwise shares the same staged
        # K/V TMA path as K0.
        self.producer_load(stage_info, KV_INST1, section, head_dim_stage_idx)

    @cute.jit
    def load_nvfp4_row(
        self, stage_info: StageInfo, *, head_dim_stage_idx: Int32 | int
    ) -> cutlass.Array:
        """Read a complete packed row and its scale factors before releasing SMEM."""
        cfg = self.cfg
        is_v = self.kv_kind == KV_KIND_V
        row = get_task_cache(stage_info)[TASK_CACHE_WARP_GRP_THREAD_IDX]
        src_base = self.stage_base(stage_info)
        src_sf_base = self.sf_stage_base(stage_info.stage_idx)
        src_words = cutlass.Array(
            src_base.data_ptr(),
            dtype=Int32,
            shape=(cfg.smem_kv_storage_tile_bytes // 4,),
            addrspace=3,
        )
        scale_words = load_nvfp4_row_scale_words(
            cfg, src_sf_base, row, head_dim_stage_idx, is_v=is_v
        )
        src_swizzle = (row >> Int32(1)) & Int32(3)
        # Sixteen packed words and two four-scale words survive raw-slot release.
        packet = cutlass.Array(
            Int32, NVFP4_ROW_PACKET_WORDS, space=cutlass.AddressSpace.rmem
        )
        packet[NVFP4_ROW_PACKED_WORDS] = scale_words[0]
        packet[NVFP4_ROW_PACKED_WORDS + 1] = scale_words[1]
        for chunk in cutlass.range_constexpr(4):
            words = (
                src_words.data_ptr()
                + row * Int32(16)
                + ((Int32(chunk) ^ src_swizzle) << Int32(2))
            ).load(count=4, alignment=16)
            for word in cutlass.range_constexpr(4):
                packet[chunk * 4 + word] = words[word]
        return packet

    @producer_work
    @cute.jit
    def load_v0(
        self,
        stage_info: StageInfo,
        *,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Produce the first split V tile for this schedule phase."""
        # ProdWork: V0 publishes the first V descriptor stream consumed by the
        # corresponding PV MMA call.
        self.producer_load(stage_info, KV_INST0, section, head_dim_stage_idx)

    @producer_work
    @cute.jit
    def load_v1(
        self,
        stage_info: StageInfo,
        *,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Produce the second split V tile for this schedule phase."""
        # ProdWork: V1 publishes the second V descriptor stream consumed by the
        # corresponding PV MMA call.
        self.producer_load(stage_info, KV_INST1, section, head_dim_stage_idx)

    @cute.jit
    def local_tile_idx(
        self,
        stage_info: StageInfo,
        inst_id: Constexpr[int],
        section: Constexpr[WorkStage],
    ) -> Int32:
        """Map the schedule phase to the local K or V tile index."""
        return local_kv_tile_idx_for_section(
            self.cfg, stage_info, inst_id, self.kv_kind, section
        )

    @cute.jit
    def maybe_runtime_tile_idx(self, stage_info: StageInfo, tile_idx: Int32) -> Int32:
        """Apply runtime sequence and split-KV transforms to a local tile index."""
        if cutlass.const_expr(self.cfg.use_paged_kv):
            return (
                Int32(get_task_cache(stage_info)[TASK_CACHE_KV_RAW_TILE_BASE])
                + tile_idx
            )
        if cutlass.const_expr(
            self.seqlens_kv is None
            and self.cfg.fixed_seqlen
            and not self.cfg.uses_runtime_q_kv_union
        ):
            if cutlass.const_expr(self.cfg.use_split_kv):
                tile_idx = static_split_kv_global_tile_idx(
                    self.cfg, stage_info, tile_idx
                )
            tile_idx = clamp_valid_tile_idx(self.cfg, tile_idx)
            return tile_idx + Int32(self.cfg.static_num_skipped_kv_tiles)
        seq_len_kv = load_runtime_seq_len_kv(
            self.seqlens_kv,
            self.max_seq_len_kv,
            stage_info,
            self.h_k_idx,
            self.b_idx,
        )
        logical_q_group_idx = resolve_logical_q_group_idx(
            self.cfg, stage_info, self.q_group_idx
        )
        q_token_base = q_group_token_base(self.cfg, logical_q_group_idx)
        tile_idx = runtime_split_kv_global_tile_idx(
            self.cfg,
            stage_info,
            tile_idx,
            seq_len_kv,
            self.seq_len_q,
            q_token_base,
        )
        tile_idx = runtime_clamp_valid_tile_idx(
            self.cfg,
            tile_idx,
            seq_len_kv,
            self.seq_len_q,
            q_token_base,
        )
        return tile_idx + num_skipped_kv_tiles(
            self.cfg,
            seq_len_kv,
            self.seq_len_q,
            q_token_base,
        )

    @consumer_work(returns=prefetched_nvfp4)
    @cute.jit
    def prefetch_nvfp4_loop_row(self, stage_info: StageInfo) -> cutlass.Array:
        """Read one of the two D128 slices of a steady-state D256 tile."""
        # ConsWork: one loop step consumes one raw FIFO stage; low bit selects its slice.
        stage = (Int32(stage_info.loop_offset) - Int32(stage_info.loop_start)) & Int32(
            1
        )
        return self.load_nvfp4_row(stage_info, head_dim_stage_idx=stage)

    @consumer_work(returns=prefetched_nvfp4)
    @cute.jit
    def prefetch_nvfp4_row(
        self, stage_info: StageInfo, *, head_dim_stage_idx: Constexpr[int]
    ) -> cutlass.Array:
        """Read a HEAD/TAIL raw stage into registers for the converter."""
        # ConsWork: finish every raw read before the schedule releases this slot.
        return self.load_nvfp4_row(stage_info, head_dim_stage_idx=head_dim_stage_idx)

    @cute.jit
    def producer_load(
        self,
        stage_info: StageInfo,
        inst_id: Constexpr[int],
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Issue the staged TMA load for this split K or V tile."""
        cfg = self.cfg
        # Resolve the schedule-local K/V tile, logical head/batch coordinates,
        # and descriptor kind before selecting paged or dense addressing.
        local_tile_idx = self.local_tile_idx(stage_info, inst_id, section)
        logical_h_k_idx, logical_b_idx = logical_head_batch(
            stage_info, self.h_k_idx, self.b_idx
        )
        tma_desc = (
            self.tma_desc_v
            if cutlass.const_expr(self.kv_kind == KV_KIND_V)
            else self.tma_desc_k
        )

        if cutlass.const_expr(cfg.use_block_sparse):
            assert self.sparse_kv_metadata is not None
            assert self.tma_desc_k_atom is not None
            assert self.tma_desc_v_atom is not None
            # K/V and summary sources expose the same primary/atom descriptor
            # pair. Route kind selects the source; the geometry below alone
            # selects the physical copy policy.
            tma_desc_atom = (
                self.tma_desc_v_atom
                if cutlass.const_expr(self.kv_kind == KV_KIND_V)
                else self.tma_desc_k_atom
            )
            tma_desc_summary = (
                self.tma_desc_v_summary
                if cutlass.const_expr(self.kv_kind == KV_KIND_V)
                else self.tma_desc_k_summary
            )
            tma_desc_summary_atom = (
                self.tma_desc_v_summary_atom
                if cutlass.const_expr(self.kv_kind == KV_KIND_V)
                else self.tma_desc_k_summary_atom
            )
            kv_atom_size = block_sparse_kv_atom_size(cfg.kv_block_size)
            head_dim_stage = cfg.head_dim_kv_stage
            head_dim_stage_offset = head_dim_stage_idx * head_dim_stage
            # One chunk is one swizzled 128-byte row, the TensorMap inner box.
            chunk_hd = min(head_dim_stage, cfg.kv_swizzle_row_elems)
            num_chunks = head_dim_stage // chunk_hd
            tile_chunk_elems = chunk_hd * cfg.tile_size_kv
            if cutlass.const_expr(cfg.use_paged_kv):
                # Paged sparse routes retain an independent physical page ID
                # for every logical atom.  Never infer adjacency: issue the
                # same atom-sized TMA sequence for valid and invalid atoms,
                # with invalid coordinates mapped just beyond page zero so
                # the fixed mbarrier transaction count is preserved.
                atoms_per_route = cfg.tile_size_kv // kv_atom_size
                (
                    transactions_per_load,
                    transaction_bytes,
                    total_transaction_bytes,
                ) = paged_sparse_kv_tma_transaction_geometry(
                    tile_size_kv=cfg.tile_size_kv,
                    kv_atom_size=kv_atom_size,
                    head_dim_stage=head_dim_stage,
                    kv_dtype_bytes=kv_dtype_bytes_for_kind(cfg, self.kv_kind),
                )
                assert total_transaction_bytes == (
                    cfg.smem_v_tile_bytes
                    if self.kv_kind == KV_KIND_V
                    else cfg.smem_k_tile_bytes
                )
                num_chunks = transactions_per_load // atoms_per_route
                chunk_hd = transaction_bytes // (
                    kv_atom_size * kv_dtype_bytes_for_kind(cfg, self.kv_kind)
                )
                atom_chunk_elems = transaction_bytes // kv_dtype_bytes_for_kind(
                    cfg, self.kv_kind
                )
                tile_chunk_elems = chunk_hd * cfg.tile_size_kv
                if prims.elect_sync():
                    stage_base = self.stage_base(stage_info)
                    for atom_idx in cutlass.range_constexpr(atoms_per_route):
                        token_coord, storage_coord = (
                            self.sparse_kv_metadata.route_tma_coordinate(
                                Int32(atom_idx),
                                logical_b_idx,
                            )
                        )
                        for chunk_idx in cutlass.range_constexpr(num_chunks):
                            local_head_dim_offset = chunk_idx * chunk_hd
                            global_head_dim_offset = (
                                head_dim_stage_offset + local_head_dim_offset
                            )
                            local_tile_offset = chunk_idx * tile_chunk_elems
                            prims.cp_async_bulk_tensor_shared_cta_global(
                                stage_base.subview(
                                    local_tile_offset + atom_idx * atom_chunk_elems
                                ),
                                tma_desc_atom,
                                (
                                    Int32(global_head_dim_offset),
                                    token_coord,
                                    logical_h_k_idx,
                                    storage_coord,
                                ),
                                stage_info.barrier,
                            )
            elif cutlass.const_expr(kv_atom_size == 64):
                # A B128-aligned semantic block keeps every route inside one
                # BSR entry, so one KV128 TMA is always legal; TMA OOB fill
                # handles a partial physical tail. Other coarse blocks may
                # join unrelated entries and must prove physical adjacency.
                fragment_chunk_elems = chunk_hd * 64
                if prims.elect_sync():
                    route_tma_desc = tma_desc
                    route_tma_desc_atom = tma_desc_atom
                    if cutlass.const_expr(cfg.use_block_sparse_proxy_routes):
                        if self.sparse_kv_metadata.route_is_proxy():
                            route_tma_desc = tma_desc_summary
                            route_tma_desc_atom = tma_desc_summary_atom
                    origin0, _ = self.sparse_kv_metadata.route_tma_coordinate(
                        Int32(0),
                        logical_b_idx,
                    )
                    origin0 = Int32(origin0)
                    atom_valid_mask = Int32(
                        self.sparse_kv_metadata.route_atom_valid_mask()
                    )
                    valid0 = cutlass.Boolean((atom_valid_mask & Int32(1)) != Int32(0))
                    if not valid0:
                        origin0 = Int32(self.max_seq_len_kv)
                    stage_base = self.stage_base(stage_info)
                    if cutlass.const_expr(
                        prepared_kv_routes_are_block_aligned(
                            cfg.kv_block_size, cfg.tile_size_kv
                        )
                    ):
                        for chunk_idx in cutlass.range_constexpr(num_chunks):
                            local_head_dim_offset = chunk_idx * chunk_hd
                            global_head_dim_offset = (
                                head_dim_stage_offset + local_head_dim_offset
                            )
                            local_tile_offset = chunk_idx * tile_chunk_elems
                            prims.cp_async_bulk_tensor_shared_cta_global(
                                stage_base.subview(local_tile_offset),
                                route_tma_desc,
                                (
                                    Int32(global_head_dim_offset),
                                    origin0,
                                    logical_h_k_idx,
                                    logical_b_idx,
                                ),
                                stage_info.barrier,
                            )
                    else:
                        origin1, _ = self.sparse_kv_metadata.route_tma_coordinate(
                            Int32(1),
                            logical_b_idx,
                        )
                        origin1 = Int32(origin1)
                        valid1 = cutlass.Boolean(
                            (atom_valid_mask & Int32(2)) != Int32(0)
                        )
                        adjacent = (valid0 & valid1) & cutlass.Boolean(
                            origin1 == origin0 + Int32(64)
                        )
                        if not valid1:
                            origin1 = Int32(self.max_seq_len_kv)
                        for chunk_idx in cutlass.range_constexpr(num_chunks):
                            local_head_dim_offset = chunk_idx * chunk_hd
                            global_head_dim_offset = (
                                head_dim_stage_offset + local_head_dim_offset
                            )
                            local_tile_offset = chunk_idx * tile_chunk_elems
                            if adjacent:
                                prims.cp_async_bulk_tensor_shared_cta_global(
                                    stage_base.subview(local_tile_offset),
                                    route_tma_desc,
                                    (
                                        Int32(global_head_dim_offset),
                                        origin0,
                                        logical_h_k_idx,
                                        logical_b_idx,
                                    ),
                                    stage_info.barrier,
                                )
                            else:
                                prims.cp_async_bulk_tensor_shared_cta_global(
                                    stage_base.subview(local_tile_offset),
                                    route_tma_desc_atom,
                                    (
                                        Int32(global_head_dim_offset),
                                        origin0,
                                        logical_h_k_idx,
                                        logical_b_idx,
                                    ),
                                    stage_info.barrier,
                                )
                                prims.cp_async_bulk_tensor_shared_cta_global(
                                    stage_base.subview(
                                        local_tile_offset + fragment_chunk_elems
                                    ),
                                    route_tma_desc_atom,
                                    (
                                        Int32(global_head_dim_offset),
                                        origin1,
                                        logical_h_k_idx,
                                        logical_b_idx,
                                    ),
                                    stage_info.barrier,
                                )
            else:
                # Fine routes stay fully general: issue one TMA per route
                # atom. Retained metadata has already mapped empty slots to
                # an OOB origin, avoiding a repeated predicate here. Keeping
                # the load policy independent of adjacency is faster for
                # irregular top-k rows.
                atom_chunk_elems = chunk_hd * kv_atom_size
                atoms_per_route = cfg.tile_size_kv // kv_atom_size
                if prims.elect_sync():
                    route_tma_desc_atom = tma_desc_atom
                    if cutlass.const_expr(cfg.use_block_sparse_proxy_routes):
                        if self.sparse_kv_metadata.route_is_proxy():
                            route_tma_desc_atom = tma_desc_summary_atom
                    stage_base = self.stage_base(stage_info)
                    # Reuse each retained origin across all head-dimension
                    # chunks. The copies still target disjoint SMEM regions
                    # and share one completion barrier, so only issue order
                    # changes.
                    origin, _ = self.sparse_kv_metadata.route_tma_coordinate(
                        Int32(0),
                        logical_b_idx,
                    )
                    next_origin, _ = self.sparse_kv_metadata.route_tma_coordinate(
                        Int32(1),
                        logical_b_idx,
                    )
                    origin = Int32(origin)
                    next_origin = Int32(next_origin)
                    for atom_idx in cutlass.range_constexpr(atoms_per_route):
                        # Keep two origins ahead of TMA issue so the scalar
                        # LDS -> uniform-register handoff can overlap a full
                        # atom's asynchronous copies.
                        future_origin = next_origin
                        if cutlass.const_expr(atom_idx + 2 < atoms_per_route):
                            future_origin, _ = (
                                self.sparse_kv_metadata.route_tma_coordinate(
                                    Int32(atom_idx + 2),
                                    logical_b_idx,
                                )
                            )
                            future_origin = Int32(future_origin)
                        for chunk_idx in cutlass.range_constexpr(num_chunks):
                            local_head_dim_offset = chunk_idx * chunk_hd
                            global_head_dim_offset = (
                                head_dim_stage_offset + local_head_dim_offset
                            )
                            local_tile_offset = chunk_idx * tile_chunk_elems
                            prims.cp_async_bulk_tensor_shared_cta_global(
                                stage_base.subview(
                                    local_tile_offset + atom_idx * atom_chunk_elems
                                ),
                                route_tma_desc_atom,
                                (
                                    Int32(global_head_dim_offset),
                                    origin,
                                    logical_h_k_idx,
                                    logical_b_idx,
                                ),
                                stage_info.barrier,
                            )
                        origin = next_origin
                        next_origin = future_origin

        elif cutlass.const_expr(cfg.use_paged_kv):
            # Paged-KV path: the page-offset resource has already staged the
            # page IDs for this tile window into SMEM. This producer slices the
            # page IDs for one tile and emits one TMA per page fragment.
            head_dim_stage = cfg.head_dim_kv_stage
            head_dim_stage_offset = head_dim_stage_idx * head_dim_stage
            page_fragments = cfg.tile_size_kv // cfg.num_tokens_per_page
            tile_idx = self.maybe_runtime_tile_idx(stage_info, local_tile_idx)
            inst_dtype_bytes = kv_dtype_bytes_for_kind(self.cfg, self.kv_kind)
            # Per-operand scale staging constants. Evaluated here: config
            # method calls inside the runtime elect branch below would make
            # the DSL carry ``cfg`` through that branch.
            sf_is_v = self.kv_kind == KV_KIND_V
            sf_fragment_bytes = cfg.sf_stage_fragment_bytes(sf_is_v)
            sf_tma_column = cfg.sf_stage_tma_column(sf_is_v, head_dim_stage_idx)
            sf_token_fold = cfg.sf_stage_token_fold(sf_is_v)
            if cutlass.const_expr(inst_dtype_bytes == 1):
                if cutlass.const_expr(
                    cfg.use_fp8_qkv and cfg.uses_scattered_page_route
                ):
                    issue_sparse_page_copies(
                        cfg,
                        self.page_offsets_kv,
                        self.stage_base(stage_info),
                        tma_desc,
                        stage_info.barrier,
                        tile_idx,
                        local_tile_idx,
                        logical_h_k_idx,
                        head_dim_stage,
                        head_dim_stage_offset,
                    )
                    return
                if prims.elect_sync() and load_task_warp_rank(cfg) < Int32(
                    min(page_fragments, cfg.load_num_warps)
                ):
                    # NVFP4/FP8 pages are copied as one contiguous head-dim stage per
                    # page fragment. Partition the fragments across loader
                    # warps: elect_sync selects one issuer per warp, not one
                    # issuer for the complete cooperative group. Letting every
                    # elected lane replay the full loop over-completes the TMA
                    # transaction barrier when load_num_warps > 1.
                    stage_base = self.stage_base(stage_info)
                    sf_desc = (
                        self.tma_desc_v_sf
                        if cutlass.const_expr(self.kv_kind == KV_KIND_V)
                        else self.tma_desc_k_sf
                    )
                    if cutlass.const_expr(cfg.use_nvfp4_kv):
                        sf_stage_base = self.sf_stage_base(stage_info.stage_idx)
                        sf_page_elems = Int32(sf_fragment_bytes)
                    active_load_warps = min(page_fragments, cfg.load_num_warps)
                    transactions_per_warp = page_fragments // active_load_warps
                    first_page_frag = load_task_warp_rank(cfg) * Int32(
                        transactions_per_warp
                    )
                    for warp_transaction in cutlass.range_constexpr(
                        transactions_per_warp
                    ):
                        page_frag = first_page_frag + Int32(warp_transaction)
                        # A runtime warp rank cannot index a register vector
                        # without materializing it in local memory. Read only
                        # this issuer's locator from the retained SMEM window.
                        locator = self.page_offsets_kv.page_id(
                            tile_idx, local_tile_idx, page_frag
                        )
                        token_offset, physical_page = decode_native_page_locator(
                            cfg, locator
                        )
                        smem_page_offset = Int32(
                            page_frag
                            * cfg.num_tokens_per_page
                            * (
                                head_dim_stage // 2
                                if cfg.uses_packed_nvfp4_raw_payload
                                else head_dim_stage
                            )
                        )
                        prims.cp_async_bulk_tensor_shared_cta_global(
                            stage_base.subview(smem_page_offset),
                            tma_desc,
                            (
                                Int32(
                                    head_dim_stage_offset // 2
                                    if cfg.uses_packed_nvfp4_raw_payload
                                    else head_dim_stage_offset
                                ),
                                token_offset,
                                logical_h_k_idx,
                                physical_page,
                            ),
                            stage_info.barrier,
                        )
                        if cutlass.const_expr(cfg.use_nvfp4_kv):
                            # One box per fragment (see sf_tma_reshape_factor).
                            prims.cp_async_bulk_tensor_shared_cta_global(
                                sf_stage_base.subview(page_frag * sf_page_elems),
                                sf_desc,
                                (
                                    Int32(sf_tma_column),
                                    token_offset // Int32(sf_token_fold),
                                    logical_h_k_idx,
                                    physical_page,
                                ),
                                stage_info.barrier,
                            )
            else:
                # 128B TMA swizzling permits 64 columns per copy for 16-bit K/V.
                # Store each chunk as a separate slab matching the tcgen05 layout.
                chunk_hd = min(head_dim_stage, 128 // inst_dtype_bytes)
                num_head_dim_tma_chunks = head_dim_stage // chunk_hd
                tile_chunk_elems = chunk_hd * cfg.tile_size_kv
                page_chunk_elems = chunk_hd * cfg.num_tokens_per_page
                if cutlass.const_expr(cfg.uses_scattered_page_route):
                    issue_sparse_page_copies(
                        cfg,
                        self.page_offsets_kv,
                        self.stage_base(stage_info),
                        tma_desc,
                        stage_info.barrier,
                        tile_idx,
                        local_tile_idx,
                        logical_h_k_idx,
                        head_dim_stage,
                        head_dim_stage_offset,
                    )
                    return
                # Bind the Array on every lane before entering staged control flow.
                stage_base = self.stage_base(stage_info)
                if prims.elect_sync():
                    page_ids = self.page_offsets_kv.page_ids(tile_idx, local_tile_idx)
                    for chunk_idx in cutlass.range_constexpr(num_head_dim_tma_chunks):
                        local_head_dim_offset = chunk_idx * chunk_hd
                        global_head_dim_offset = (
                            head_dim_stage_offset + local_head_dim_offset
                        )
                        local_tile_offset = chunk_idx * tile_chunk_elems
                        for page_frag in cutlass.range_constexpr(page_fragments):
                            token_offset, physical_page = decode_native_page_locator(
                                cfg, Int32(page_ids[page_frag])
                            )
                            smem_page_offset = Int32(
                                local_tile_offset + page_frag * page_chunk_elems
                            )
                            prims.cp_async_bulk_tensor_shared_cta_global(
                                stage_base.subview(smem_page_offset),
                                tma_desc,
                                (
                                    Int32(global_head_dim_offset),
                                    token_offset,
                                    logical_h_k_idx,
                                    physical_page,
                                ),
                                stage_info.barrier,
                            )
        else:
            # Dense-KV path: map the runtime-resolved tile directly to the
            # tensor's sequence dimension and copy one contiguous tile.
            tile_idx = self.maybe_runtime_tile_idx(stage_info, local_tile_idx)
            tile_offset = tile_idx * Int32(cfg.tile_size_kv)
            head_dim_stage = cfg.head_dim_kv_stage
            head_dim_stage_offset = head_dim_stage_idx * head_dim_stage
            inst_dtype_bytes = kv_dtype_bytes_for_kind(self.cfg, self.kv_kind)
            if cutlass.const_expr(inst_dtype_bytes == 1):
                if prims.elect_sync():
                    # FP8 dense K/V needs one tensor copy for the active
                    # head-dim stage.
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        self.stage_base(stage_info),
                        tma_desc,
                        (
                            Int32(head_dim_stage_offset),
                            tile_offset,
                            logical_h_k_idx,
                            logical_b_idx,
                        ),
                        stage_info.barrier,
                    )
            else:
                # 16-bit dense K/V uses 64-column chunks for the staged
                # head-dim slice.
                chunk_hd = min(head_dim_stage, 64)
                num_chunks = head_dim_stage // chunk_hd
                tile_chunk_elems = chunk_hd * cfg.tile_size_kv
                # Keep the Array type stable across the elected-lane control-flow join.
                stage_base = self.stage_base(stage_info)
                if prims.elect_sync():
                    for chunk_idx in cutlass.range_constexpr(num_chunks):
                        local_head_dim_offset = chunk_idx * chunk_hd
                        global_head_dim_offset = (
                            head_dim_stage_offset + local_head_dim_offset
                        )
                        smem_offset = chunk_idx * tile_chunk_elems
                        prims.cp_async_bulk_tensor_shared_cta_global(
                            stage_base.subview(smem_offset),
                            tma_desc,
                            (
                                Int32(global_head_dim_offset),
                                tile_offset,
                                logical_h_k_idx,
                                logical_b_idx,
                            ),
                            stage_info.barrier,
                        )

    @cute.jit
    def sf_stage_base(self, stage_idx: Int32) -> cutlass.Array:
        """Return the NVFP4 scale-factor SMEM slice for one pipeline stage."""
        sf_stage_elems = Int32(self.cfg.sf_stage_tile_bytes(self.kv_kind == KV_KIND_V))
        return self.smem_base_kv_sf.subview(stage_idx * sf_stage_elems)

    @cute.jit
    def stage_base(self, stage_info: StageInfo) -> cutlass.Array:
        """Return the SMEM base for the current split K/V pipeline stage."""
        stage_elems = (
            self.cfg.smem_v_tile_elements
            if self.kv_kind == KV_KIND_V
            else self.cfg.smem_k_tile_elements
        )
        return self.smem_base_kv.subview(stage_info.stage_idx * stage_elems)

    @consumer_work(returns=v_desc_slot)
    @cute.jit
    def v_desc(self, stage_info: StageInfo) -> prims.Tcgen05SmemDesc:
        """Publish the V descriptor consumed by PV MMA."""
        # ConsWork: advance the V descriptor to the stage committed by the
        # producer and route it through the v_desc task-local slot.
        return self.build_desc(stage_info)


@dataclass(kw_only=True)
class SmemPageOffsetsKvResource(DecodeGenResourceBase):
    """SMEM page locators shared by page-table producers and K/V TMA issuers.

    Held native sparse routes publish the complete CTA-local locator span in
    one offset stage. Producer warps stripe logical KV tiles; their count is
    independent of the number of KV instances. Consumers address each tile's
    slice and reuse it for K, V and all head-dimension stages through the V
    tail. K/V data buffers advance independently of this held offset stage.
    Native sparse routes use int32 cp.async copies, with in-place mapping for
    direct raw IDs before the producer publishes the stage.

    Other paged-KV schedules stage one tile or an aligned 32-ID window. Native
    page rows have a fixed dense stride and a sequence-length-bounded prefix.
    Membership rows are cached only when the complete SMEM layout fits; larger
    rows are read one packed word at a time from immutable GMEM by Softmax.
    """

    # Static configuration
    cache_memberships_in_smem: Constexpr[bool] = True
    cached_page_ids: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    cfg: Constexpr[FmhaDecodeConfig] = None
    stage_page_ids_per_tile: Constexpr[bool] = False
    use_native_paged_kv: Constexpr[bool] = False

    # Runtime scalars
    b_idx: Int32 = None
    h_k_idx: Int32 = None
    max_seq_len_kv: Int32 = None
    num_heads_kv: Int32 = None
    page_table_stride: cutlass.Int64 = None
    q_group_idx: Int32 = None
    # G9-G32: words between consecutive membership planes of one route row.
    q_token_kv_block_sparse_page_membership_plane_stride: Int32 | None = None
    q_token_kv_block_sparse_page_membership_stride: Int32 = None
    seq_len_q: Int32 = None

    # GMEM pointers and tensors
    page_idx_kv: cute.Pointer | DirectSparseMetadataView | None = None
    q_token_kv_block_sparse_page_memberships: cute.Pointer | None = None
    seqlens_kv: cute.Pointer | None = None

    # Allocations
    alloc: Constexpr[SmemAllocation | None] = None
    membership_alloc: Constexpr[SmemAllocation | None] = None

    # Per-task state
    smem_page_offsets: cutlass.Array = None
    smem_q_token_kv_block_sparse_memberships: cutlass.Array = None

    def __post_init__(self) -> None:
        """Create a shape-stable register slot before task dispatch branches."""
        object.__setattr__(
            self,
            "cached_page_ids",
            TaskLocalVariable(
                dtype=cutlass.Array,
                default_factory=lambda: cutlass.Array(
                    Int32,
                    self.cfg.tile_size_kv // self.cfg.num_tokens_per_page,
                    space=cutlass.AddressSpace.rmem,
                ),
                docs="Page IDs reused by every head-dimension stage of one K/V tile.",
            ),
        )
        self.init_placeholder_state()

    @property
    def encoded_locator_window_tiles(self) -> int:
        """Return the instruction-aligned KV-tile capacity of a held window."""
        # The two-instance schedule executes an even final group. Include its
        # inert partner in odd-tail direct launches so lane-partitioned locator
        # reads remain in bounds; the producer fills that partner with -1.
        local_tiles = self.cfg.static_local_kv_tiles
        return (
            (local_tiles + self.cfg.num_insts_kv - 1)
            // self.cfg.num_insts_kv
            * self.cfg.num_insts_kv
        )

    @property
    def holds_encoded_locator_window(self) -> bool:
        """Whether one offset stage retains this CTA's complete sparse route."""

        return self.use_native_paged_kv and self.cfg.uses_held_encoded_locator_window

    @property
    def page_ids_per_stage(self) -> int:
        """Return the locator capacity published by one pipeline stage.

        Held sparse routes keep all locators owned by the CTA work tile, not
        one tile per producer warp. K and V reuse the same dense-table row
        across the complete instruction cadence.
        """
        pages_per_tile = self.cfg.tile_size_kv // self.cfg.num_tokens_per_page
        if self.holds_encoded_locator_window:
            return self.encoded_locator_window_tiles * pages_per_tile
        if self.stages_encoded_locators_per_tile:
            return pages_per_tile
        if self.cfg.runtime_page_window:
            return self.cfg.runtime_page_window_pages
        return pages_per_tile if self.stage_page_ids_per_tile else 32

    @property
    def q_token_kv_block_sparse_membership_entries(self) -> int:
        """Return packed membership words retained by grouped-Q routes."""

        if (
            not self.cfg.uses_q_token_kv_block_sparse_page_membership
            or not self.cache_memberships_in_smem
        ):
            return 0
        if self.runtime_membership_cache_tiles:
            return self.runtime_membership_cache_tiles * 8
        pages_per_tile = self.cfg.tile_size_kv // self.cfg.num_tokens_per_page
        page_entries = self.encoded_locator_window_tiles * pages_per_tile
        return (
            page_entries + Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD - 1
        ) // Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD

    @property
    def runtime_membership_cache_tiles(self) -> int:
        """Bound the query-plane cache independently of runtime sequence lengths."""
        if (
            not self.cfg.fixed_seqlen
            and self.cfg.query_major_memberships
            and self.cache_memberships_in_smem
        ):
            # Split CTAs stage a smaller 1 KiB prefix to limit duplicated
            # prologue work; nonsplit routes retain 4 KiB. Longer routes use
            # immutable GMEM beyond either prefix, preserving length reuse.
            return 32 if self.cfg.use_split_kv else 128
        return 0

    @property
    def stages_encoded_locators_per_tile(self) -> bool:
        """Whether a long graph-stable QToken-KvBlock-Sparse-Attention route stages one locator tile."""

        return (
            self.use_native_paged_kv
            and self.cfg.uses_scattered_page_route
            and not self.cfg.use_sliding_window_causal
            and not self.cfg.uses_held_encoded_locator_window
        )

    @property
    def stages_flat_token_offsets(self) -> bool:
        """Whether staged entries are decoded flat token rows, not locators.

        The uniform FP8 issuer reads them directly. A Keeps transform-KV
        profile stages them as its FP8 operand profile would, and its raw
        NVFP4 ring reads the same entries without decoding again.
        """
        operand_cfg = (
            self.cfg.keeps_transformed_kv_ring_cfg
            if self.cfg.uses_keeps_transformed_kv
            else self.cfg
        )
        return (
            self.use_native_paged_kv
            and self.cfg.uses_q_token_kv_block_sparse_page_route
            and operand_cfg.use_fp8_qkv
            and operand_cfg.uses_2d_flat_kv_tma
        )

    @consumer_work(returns=cached_page_ids)
    @cute.jit
    def cache_page_ids(
        self,
        stage_info: StageInfo,
        *,
        cached_page_ids: cutlass.Array,
        inst_id: Constexpr[int],
        kv_kind: Constexpr[int],
        section: Constexpr[WorkStage],
    ) -> cutlass.Array:
        """Load one tile's page IDs once for all of its head-dim stages."""
        cfg = self.cfg
        local_tile_idx = local_kv_tile_idx_for_section(
            cfg, stage_info, inst_id, kv_kind, section
        )
        tile_idx = (
            Int32(get_task_cache(stage_info)[TASK_CACHE_KV_RAW_TILE_BASE])
            + local_tile_idx
        )
        pages_per_tile = cfg.tile_size_kv // cfg.num_tokens_per_page

        inst_dtype_bytes = kv_dtype_bytes_for_kind(cfg, kv_kind)
        # BF16 TMA is issued only by the elected lane, so only that lane needs
        # the register cache. FP8's predicated helper builds coordinates in
        # every lane and therefore keeps the existing all-lane semantics.
        if cutlass.const_expr(inst_dtype_bytes == 1):
            fp8_page_ids = self.page_ids(tile_idx, local_tile_idx)
            for page_frag in cutlass.range_constexpr(pages_per_tile):
                cached_page_ids[page_frag] = Int32(fp8_page_ids[page_frag])
        elif prims.elect_sync():
            bf16_page_ids = self.page_ids(tile_idx, local_tile_idx)
            for page_frag in cutlass.range_constexpr(pages_per_tile):
                cached_page_ids[page_frag] = Int32(bf16_page_ids[page_frag])
        return cached_page_ids

    @cute.jit
    def create_initial_task_locals(
        self, context: ResourceContext | None = None
    ) -> ResourceVars:
        """Bind the page-offset SMEM cache for producer and consumer tasks."""
        if cutlass.const_expr(context is not None and context.smem_base is not None):
            num_stages = (
                self.pipeline_config.num_stages
                if self.pipeline_config is not None
                else 1
            )
            self.smem_page_offsets = cutlass.Array(
                context.smem_base.data_ptr() + self.alloc.offset,
                dtype=cutlass.Int32,
                shape=(num_stages * self.page_ids_per_stage,),
                addrspace=3,
            )
            if cutlass.const_expr(self.q_token_kv_block_sparse_membership_entries):
                self.smem_q_token_kv_block_sparse_memberships = cutlass.Array(
                    context.smem_base.data_ptr() + self.membership_alloc.offset,
                    dtype=Uint32,
                    shape=(self.q_token_kv_block_sparse_membership_entries,),
                    addrspace=3,
                )
        return {}

    def get_smem_requirements(self) -> list[SmemAllocation]:
        """Allocate one tile or one held window per page-offset stage."""
        num_stages = (
            self.pipeline_config.num_stages if self.pipeline_config is not None else 1
        )
        if self.alloc is None:
            self.alloc = SmemAllocation(
                name=f"{self.name}",
                size_bytes=num_stages * self.page_ids_per_stage * 4,
                alignment=16,
            )
        allocations = [self.alloc]
        if self.q_token_kv_block_sparse_membership_entries:
            if self.membership_alloc is None:
                self.membership_alloc = SmemAllocation(
                    name=f"{self.name}_q_token_kv_block_sparse_membership",
                    size_bytes=self.q_token_kv_block_sparse_membership_entries * 4,
                    alignment=16,
                )
            allocations.append(self.membership_alloc)
        return allocations

    def get_tmem_requirements(self) -> list[TmemAllocation]:
        """Page-offset staging uses SMEM only."""
        return []

    @consumer_work(work_attrs=WorkAttr.AUXILIARY, returns=cached_page_ids)
    @cute.jit
    def init_cached_read_state(self, stage_info: StageInfo) -> cutlass.Array:
        """Initialize the per-tile page-ID register cache."""
        self.create_initial_task_locals(stage_info.context)
        return cutlass.Array(
            Int32,
            self.cfg.tile_size_kv // self.cfg.num_tokens_per_page,
            space=cutlass.AddressSpace.rmem,
        )

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_load_state(self, stage_info: StageInfo) -> None:
        """Initialize producer-side page-offset cache state."""
        # ProdAuxWork: bind the page-offset SMEM cache before the prefetch warp
        # starts publishing page-table windows.
        self.create_initial_task_locals(stage_info.context)

    def init_placeholder_state(self) -> None:
        """Create placeholder storage for per-stage page-offset windows."""
        num_stages = (
            self.pipeline_config.num_stages if self.pipeline_config is not None else 1
        )
        self.smem_page_offsets = placeholder_smem_array(
            Int32, num_stages * self.page_ids_per_stage
        )
        self.smem_q_token_kv_block_sparse_memberships = placeholder_smem_array(
            Uint32, self.q_token_kv_block_sparse_membership_entries
        )

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_read_state(self, stage_info: StageInfo) -> None:
        """Initialize consumer-side page-offset cache state."""
        # ConsAuxWork: bind the same cache on the load-warp side so K/V TMA
        # work can slice out the page IDs for each tile.
        self.create_initial_task_locals(stage_info.context)

    @cute.jit
    def load_gmem_membership_word(
        self, stage_info: StageInfo, membership_idx: Int32, query_idx=None
    ) -> tuple[Uint32, Int32]:
        """Load the GMEM word holding one page's grouped-Q membership byte.

        ``membership_idx`` counts page fragments from the work tile's first
        local tile; the result pairs the raw word (four membership bytes,
        zero when it starts past the live prefix) with the absolute fragment
        index. Nothing consumes the word here, so callers can issue the load a
        tile early and apply ``mask_gmem_membership_word_tail`` at use.
        """
        assert self.q_token_kv_block_sparse_page_memberships is not None
        cfg = self.cfg
        task_cache = get_task_cache(stage_info)
        membership_idx += Int32(task_cache[TASK_CACHE_KV_RAW_TILE_BASE]) * Int32(
            cfg.tile_size_kv // cfg.num_tokens_per_page
        )
        word_idx = membership_idx // Int32(
            Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD
        )
        first_page = word_idx * Int32(Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD)
        last_page = Int32(task_cache[TASK_CACHE_KV_PAGE_IDX_UB])
        word = Uint32(0)
        if first_page <= last_page:
            head, batch = logical_head_batch(stage_info, self.h_k_idx, self.b_idx)
            row = cutlass.Int64(batch)
            if cutlass.const_expr(
                cfg.use_persistent_scheduler and not cfg.shares_sparse_pattern
            ):
                row = row * cutlass.Int64(self.num_heads_kv) + cutlass.Int64(head)
            plane_offset = cutlass.Int64(0)
            if cutlass.const_expr(cfg.page_membership_planes > 1):
                # Queries 8p..8p+7 read byte plane p, p plane strides into the
                # row. Callers pass ``wrap_membership_plane_query`` indices.
                assert query_idx is not None
                plane_offset = cutlass.Int64(query_idx >> Int32(3)) * cutlass.Int64(
                    self.q_token_kv_block_sparse_page_membership_plane_stride
                )
            word = Uint32(
                self.q_token_kv_block_sparse_page_memberships[
                    row
                    * cutlass.Int64(self.q_token_kv_block_sparse_page_membership_stride)
                    + plane_offset
                    + cutlass.Int64(word_idx)
                ]
            )
        return word, membership_idx

    @producer_work
    @cute.jit
    def load_k0(self, stage_info: StageInfo, *, section: Constexpr[WorkStage]) -> None:
        """Produce the first K page-offset stage."""
        # ProdWork: prefetch the page IDs that cover K0's tile.
        self.producer_load_page_offsets(stage_info, KV_INST0, KV_KIND_K, section)

    @producer_work
    @cute.jit
    def load_k1(self, stage_info: StageInfo, *, section: Constexpr[WorkStage]) -> None:
        """Produce the second K page-offset stage."""
        # ProdWork: prefetch the page IDs that cover K1's tile.
        self.producer_load_page_offsets(stage_info, KV_INST1, KV_KIND_K, section)

    @cute.jit
    def load_q_token_kv_block_sparse_page_membership_raw(
        self,
        stage_info: StageInfo,
        local_tile_idx: Int32,
        page_frag: Int32,
        query_idx=None,
    ) -> Uint32:
        """Issue one GMEM membership load for a later
        ``q_token_kv_block_sparse_page_membership_from_raw`` (no dependent use)."""
        assert not self.cache_memberships_in_smem
        pages_per_tile = Int32(self.cfg.tile_size_kv // self.cfg.num_tokens_per_page)
        word, _ = self.load_gmem_membership_word(
            stage_info, local_tile_idx * pages_per_tile + page_frag, query_idx
        )
        return word

    @producer_work
    @cute.jit
    def load_v0(self, stage_info: StageInfo, *, section: Constexpr[WorkStage]) -> None:
        """Produce the first V page-offset stage."""
        # ProdWork: prefetch the page IDs that cover V0's tile.
        self.producer_load_page_offsets(stage_info, KV_INST0, KV_KIND_V, section)

    @producer_work
    @cute.jit
    def load_v1(self, stage_info: StageInfo, *, section: Constexpr[WorkStage]) -> None:
        """Produce the second V page-offset stage."""
        # ProdWork: prefetch the page IDs that cover V1's tile.
        self.producer_load_page_offsets(stage_info, KV_INST1, KV_KIND_V, section)

    @cute.jit
    def mask_gmem_membership_word_tail(
        self, stage_info: StageInfo, membership_idx: Int32, word: Uint32
    ) -> Uint32:
        """Clear the poisoned bytes of a raw word that straddles the live end."""
        task_cache = get_task_cache(stage_info)
        first_page = (
            membership_idx // Int32(Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD)
        ) * Int32(Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD)
        live_bytes = (
            Int32(task_cache[TASK_CACHE_KV_PAGE_IDX_UB]) - first_page + Int32(1)
        )
        if live_bytes < Int32(Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD):
            word &= (
                Uint32(1)
                << (live_bytes * Int32(Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIP_BITS))
            ) - Uint32(1)
        return word

    @cute.jit
    def page_id(
        self, tile_idx: Int32, local_tile_idx: Int32, page_frag: Int32
    ) -> Int32:
        """Load one locator from the active page-offset stage."""
        return Int32(self.page_id_pointer(tile_idx, local_tile_idx, page_frag)[0])

    @cute.jit
    def page_id_pointer(
        self, tile_idx: Int32, local_tile_idx: Int32, page_frag: Int32
    ) -> cutlass.Pointer:
        """Locate a staged ID independently of the K/V data-buffer stage."""
        cfg = self.cfg
        pages_per_tile = cfg.tile_size_kv // cfg.num_tokens_per_page
        if cutlass.const_expr(
            self.holds_encoded_locator_window or cfg.runtime_page_window
        ):
            offset = consumer_work_stage(self) * Int32(
                self.page_ids_per_stage
            ) + local_tile_idx * Int32(pages_per_tile)
        elif cutlass.const_expr(
            self.stage_page_ids_per_tile or self.stages_encoded_locators_per_tile
        ):
            offset = consumer_work_stage(self) * Int32(pages_per_tile)
        else:
            group_page_idx = (tile_idx * Int32(pages_per_tile)) & Int32(31)
            offset = consumer_work_stage(self) * Int32(32) + group_page_idx
        return self.smem_page_offsets.data_ptr(offset + page_frag)

    @cute.jit
    def page_ids(self, tile_idx: Int32, local_tile_idx: Int32) -> cutlass.Array:
        """Load the tile's page IDs from its staged cache entry.

        Held encoded windows use the CTA-local tile index. Single-tile stages
        begin at offset zero, while shared multi-tile stages use the runtime
        tile index to select from their aligned 32-ID window.
        """
        cfg = self.cfg
        pages_per_tile = cfg.tile_size_kv // cfg.num_tokens_per_page
        if cutlass.const_expr(
            self.holds_encoded_locator_window or cfg.runtime_page_window
        ):
            offset = consumer_work_stage(self) * Int32(
                self.page_ids_per_stage
            ) + local_tile_idx * Int32(pages_per_tile)
        elif cutlass.const_expr(
            self.stage_page_ids_per_tile or self.stages_encoded_locators_per_tile
        ):
            offset = consumer_work_stage(self) * Int32(pages_per_tile)
        else:
            group_page_idx = (tile_idx * Int32(pages_per_tile)) & Int32(31)
            offset = consumer_work_stage(self) * Int32(32) + group_page_idx
        if cutlass.const_expr(pages_per_tile in (8, 16, 32)):
            # Native shared-memory vector loads top out at four Int32 values.
            # Wide tiles therefore consume their IDs as independently aligned
            # 16-byte loads from the same 32-ID cache window.
            page_ids = cutlass.Array(
                Int32, pages_per_tile, space=cutlass.AddressSpace.rmem
            )
            for vector_idx in cutlass.range_constexpr(pages_per_tile // 4):
                vector = self.smem_page_offsets.load(
                    offset + Int32(vector_idx * 4),
                    vector_size=4,
                    alignment=16,
                )
                for elem_idx in cutlass.range_constexpr(4):
                    page_ids[vector_idx * 4 + elem_idx] = vector[elem_idx]
            return page_ids
        if cutlass.const_expr(pages_per_tile == 4):
            return self.smem_page_offsets.load(offset, vector_size=4, alignment=16)
        if cutlass.const_expr(pages_per_tile == 2):
            return self.smem_page_offsets.load(offset, vector_size=2, alignment=8)
        return self.smem_page_offsets.load(offset, vector_size=1, alignment=4)

    @cute.jit
    def prefetch_page_offsets_async(
        self,
        stage_info,
        source,
        table_offset,
        first,
        last,
        lane,
        warp_rank,
        route_state,
        kv_head,
    ):
        """Stage int32 IDs with cp.async and resolve direct inputs in place.

        Copy and mapping use the same lane ownership, so the per-thread
        wait suffices before in-place mapping. The existing TS full barrier
        then publishes all lanes' final locators to the TMA load task.
        Direct inputs contain only selected block IDs; their causal tail
        locators are synthesized here.
        The uniform FP8 issuer consumes flat token coordinates, decoded here
        per staged entry rather than in the issuer. Held windows share these
        across K/V; the streamed K/V staging cadence is unchanged. Other
        issuers consume IDs.
        """
        entries = self.page_ids_per_stage
        stage_base = stage_info.stage_idx * Int32(entries)
        source_last = last
        if cutlass.const_expr(isinstance(source, DirectSparseMetadataView)):
            blocks = source.values[0]
            row, _, visible = route_state
            safe_row = cute.math.min(
                cute.math.max(row, Int32(0)), Int32(blocks.shape[0]) - Int32(1)
            )
            src = blocks.iterator + cutlass.Int64(safe_row) * cutlass.Int64(
                blocks.stride[0]
            )
            if cutlass.const_expr(len(blocks.shape) == 3):
                src = src + cutlass.Int64(source.values[5]) * cutlass.Int64(
                    blocks.stride[1]
                )
            complete = cute.math.min(
                visible // Int32(source.sparse_block_size), Int32(blocks.shape[-1])
            )
            # The tail is synthesized after copying; never read its raw slot.
            source_last = cute.math.min(
                last, complete * Int32(source.fragments_per_block) - Int32(1)
            )
        else:
            src = source + table_offset
        stride = self.cfg.page_offsets_num_warps * 32
        owner = warp_rank * Int32(32) + lane
        for group in cutlass.range_constexpr((entries + stride - 1) // stride):
            offset = owner + Int32(group * stride)
            if offset < Int32(entries):
                slot = first + offset
                source_slot = Int32(0)
                copy_bytes = Int32(0)
                if slot <= source_last:
                    source_slot = slot
                    if cutlass.const_expr(isinstance(source, DirectSparseMetadataView)):
                        source_slot = slot // Int32(source.fragments_per_block)
                    copy_bytes = Int32(4)
                prims.cp_async_shared_global(
                    self.smem_page_offsets.data_ptr(stage_base + offset),
                    src + cutlass.Int64(source_slot),
                    4,
                    prims.LoadCacheModifier.CA,
                    cp_size=copy_bytes,
                )
        prims.cp_async_commit_group()
        prims.cp_async_wait_group(0)
        for group in cutlass.range_constexpr((entries + stride - 1) // stride):
            offset = owner + Int32(group * stride)
            if offset < Int32(entries):
                slot = first + offset
                if cutlass.const_expr(isinstance(source, DirectSparseMetadataView)):
                    locator = Int32(-1)
                    if slot <= last:
                        logical = Int32(self.smem_page_offsets[stage_base + offset])
                        locator = source.map_page(route_state, slot, logical)
                    self.smem_page_offsets[stage_base + offset] = locator
                elif slot > last:
                    # cp.async zero-fill is not the invalid-locator sentinel.
                    self.smem_page_offsets[stage_base + offset] = Int32(-1)
                if cutlass.const_expr(self.stages_flat_token_offsets):
                    locator = Int32(self.smem_page_offsets[stage_base + offset])
                    token_offset, _ = decode_native_page_locator(
                        self.cfg, locator, kv_head
                    )
                    self.smem_page_offsets[stage_base + offset] = token_offset

    @cute.jit
    def prefetch_query_memberships_async(
        self, raw_tile_base, metadata_row, page_idx_ub, lane_idx, page_warp_rank
    ):
        """Stage the bounded query-plane prefix before publishing page offsets."""
        membership_words = self.q_token_kv_block_sparse_membership_entries
        threads = self.cfg.page_offsets_num_warps * 32
        assert membership_words % (threads * 4) == 0
        table_offset = metadata_row * cutlass.Int64(
            self.q_token_kv_block_sparse_page_membership_stride
        )
        # Private query planes have eight initialized words per live tile and
        # a 32-byte-aligned row stride. Copy four words per lane, avoiding the
        # scalar load/store dependency chain in the page producer's prologue.
        for vector in cutlass.range_constexpr(membership_words // (threads * 4)):
            word_idx = (
                page_warp_rank * Int32(32) + lane_idx + Int32(vector * threads)
            ) * Int32(4)
            tile = raw_tile_base + word_idx // Int32(8)
            live = tile * Int32(32) <= page_idx_ub
            source_word = cutlass.select_(
                live, raw_tile_base * Int32(8) + word_idx, Int32(0)
            )
            prims.cp_async_shared_global(
                self.smem_q_token_kv_block_sparse_memberships.data_ptr(word_idx),
                self.q_token_kv_block_sparse_page_memberships
                + table_offset
                + cutlass.Int64(source_word),
                16,
                prims.LoadCacheModifier.CA,
                cp_size=cutlass.select_(live, Int32(16), Int32(0)),
            )
        # Each producer waits for its own copies; the existing TS publication
        # barrier and membership lifetime cover all consumers and task reuse.
        prims.cp_async_commit_group()
        prims.cp_async_wait_group(0)

    @cute.jit
    def producer_load_page_offsets(
        self,
        stage_info: StageInfo,
        inst_id: int,
        kv_kind: int,
        section: Constexpr[WorkStage],
    ) -> None:
        """Prefetch one K/V tile or aligned multi-tile window."""
        cfg = self.cfg
        local_tile_idx = local_kv_tile_idx_for_section(
            cfg, stage_info, inst_id, kv_kind, section
        )

        # Resolve the logical tile after split-KV and sliding-window
        # transforms so the staged page IDs match the K/V TMA descriptor.
        tile_idx = (
            Int32(get_task_cache(stage_info)[TASK_CACHE_KV_RAW_TILE_BASE])
            + local_tile_idx
        )
        logical_h_idx, logical_b_idx = logical_head_batch(
            stage_info, self.h_k_idx, self.b_idx
        )
        metadata_row = cutlass.Int64(logical_b_idx)
        if cutlass.const_expr(
            cfg.uses_q_token_kv_block_sparse_page_route
            and cfg.use_persistent_scheduler
            and not cfg.shares_sparse_pattern
        ):
            metadata_row = metadata_row * cutlass.Int64(
                self.num_heads_kv
            ) + cutlass.Int64(logical_h_idx)
        pages_per_tile = Int32(cfg.tile_size_kv // cfg.num_tokens_per_page)
        page_idx_lb = Int32(0)
        if cutlass.const_expr(cfg.use_sliding_window_causal):
            page_idx_lb = Int32(
                get_task_cache(stage_info)[TASK_CACHE_KV_WINDOW_START]
            ) // Int32(cfg.num_tokens_per_page)
        if cutlass.const_expr(self.use_native_paged_kv):
            task_cache = get_task_cache(stage_info)
            page_idx_ub = Int32(task_cache[TASK_CACHE_KV_PAGE_IDX_UB])
            page_table_offset = metadata_row * self.page_table_stride
            page_idx_kv = self.page_idx_kv
        else:
            if cutlass.const_expr(self.seqlens_kv is None):
                page_idx_ub = Int32(cfg.max_num_pages_per_seq_kv - 1)
            else:
                # Clamp page prefetches to the last valid page; softmax masking
                # removes invalid tokens in the final partial tile.
                seq_len_kv = load_runtime_seq_len_kv(
                    self.seqlens_kv,
                    self.max_seq_len_kv,
                    stage_info,
                    self.h_k_idx,
                    self.b_idx,
                )
                page_idx_ub = runtime_last_valid_page_idx(cfg, seq_len_kv)

            page_table_offset = logical_b_idx * Int32(2 * cfg.max_num_pages_per_seq_kv)
            if cutlass.const_expr(kv_kind == KV_KIND_V):
                # K and V page tables are stored as two consecutive per-batch ranges.
                page_table_offset += Int32(cfg.max_num_pages_per_seq_kv)
            page_idx_kv = self.page_idx_kv
        smem_page_offsets = self.smem_page_offsets
        direct_route = None
        if cutlass.const_expr(isinstance(page_idx_kv, DirectSparseMetadataView)):
            if cutlass.const_expr(
                cfg.use_persistent_scheduler and not cfg.shares_sparse_pattern
            ):
                page_idx_kv = page_idx_kv.with_head(logical_h_idx)
            direct_route = page_idx_kv.resolve_route(logical_b_idx)
            if cutlass.const_expr(self.holds_encoded_locator_window):
                # The allocation covers the planned maximum, but a shorter
                # runtime split may consume fewer tiles. Do not map a
                # neighboring CTA's candidates just to fill unused SMEM.
                runtime_q_group = resolve_logical_q_group_idx(
                    cfg, stage_info, self.q_group_idx
                )
                local_tiles = runtime_local_kv_tiles(
                    cfg,
                    Int32(task_cache[TASK_CACHE_SEQ_LEN_KV]),
                    self.seq_len_q,
                    q_group_token_base(cfg, runtime_q_group),
                    requested_splits=get_task_cache(stage_info)[10]
                    if cfg.runtime_split_kv
                    else None,
                )
                local_page_end = (
                    Int32(task_cache[TASK_CACHE_KV_RAW_TILE_BASE]) + local_tiles
                ) * pages_per_tile - Int32(1)
                page_idx_ub = cute.math.min(page_idx_ub, local_page_end)
        lane_idx = cute.arch.thread_idx()[0] & Int32(0x1F)
        page_warp_rank = Int32(0)
        if cutlass.const_expr(cfg.page_offsets_num_warps > 1):
            page_warp_rank = (cute.arch.thread_idx()[0] >> Int32(5)) - Int32(
                cfg.page_offsets_warp_idx
            )
        if cutlass.const_expr(
            self.runtime_membership_cache_tiles
            and section == WorkStage.Head
            and inst_id == KV_INST0
        ):
            self.prefetch_query_memberships_async(
                Int32(task_cache[TASK_CACHE_KV_RAW_TILE_BASE]),
                metadata_row,
                page_idx_ub,
                lane_idx,
                page_warp_rank,
            )
        if cutlass.const_expr(
            self.q_token_kv_block_sparse_membership_entries
            and not self.runtime_membership_cache_tiles
            and section == WorkStage.Head
            and inst_id == KV_INST0
        ):
            # Page-offset producer warps cooperatively stage the separate
            # packed membership row. Each Uint32 supplies four page bytes to
            # Softmax, independent of the plain Int32 locator table below.
            assert self.q_token_kv_block_sparse_page_memberships is not None
            membership_words = self.q_token_kv_block_sparse_membership_entries
            raw_tile_base = Int32(
                get_task_cache(stage_info)[TASK_CACHE_KV_RAW_TILE_BASE]
            )
            membership_word_base = (raw_tile_base * pages_per_tile) // Int32(
                Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD
            )
            membership_table_offset = metadata_row * cutlass.Int64(
                self.q_token_kv_block_sparse_page_membership_stride
            )
            membership_threads = cfg.page_offsets_num_warps * 32
            for membership_vector_idx in cutlass.range_constexpr(
                (membership_words + membership_threads - 1) // membership_threads
            ):
                membership_word_idx = (
                    page_warp_rank * Int32(32)
                    + lane_idx
                    + Int32(membership_vector_idx * membership_threads)
                )
                if membership_word_idx < Int32(membership_words):
                    membership_word = Uint32(0)
                    first_logical_page_idx = (
                        raw_tile_base * pages_per_tile
                        + membership_word_idx
                        * Int32(Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD)
                    )
                    if cutlass.const_expr(cfg.query_major_memberships):
                        # Every word in a query tile refers to the same 32 pages.
                        # The private producer initializes all eight tail words.
                        first_logical_page_idx = (
                            raw_tile_base + membership_word_idx // Int32(8)
                        ) * Int32(32)
                    if first_logical_page_idx <= page_idx_ub:
                        membership_word = Uint32(
                            self.q_token_kv_block_sparse_page_memberships[
                                membership_table_offset
                                + membership_word_base
                                + membership_word_idx
                            ]
                        )
                        if cutlass.const_expr(
                            (cfg.tile_size_kv // cfg.num_tokens_per_page)
                            % Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD
                            != 0
                        ):
                            # A tile boundary need not align with a packed
                            # membership word. Rebase to this CTA's first page
                            # without reading beyond the live byte prefix.
                            byte_offset = (raw_tile_base * pages_per_tile) & Int32(
                                Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD - 1
                            )
                            if byte_offset != Int32(0):
                                membership_word >>= byte_offset * Int32(
                                    Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIP_BITS
                                )
                                if (
                                    first_logical_page_idx
                                    + Int32(
                                        Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD
                                    )
                                    - byte_offset
                                    <= page_idx_ub
                                ):
                                    following = Uint32(
                                        self.q_token_kv_block_sparse_page_memberships[
                                            membership_table_offset
                                            + membership_word_base
                                            + membership_word_idx
                                            + Int32(1)
                                        ]
                                    )
                                    membership_word |= following << (
                                        (
                                            Int32(
                                                Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD
                                            )
                                            - byte_offset
                                        )
                                        * Int32(
                                            Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIP_BITS
                                        )
                                    )
                        # The producer owns only the live byte prefix. Mask the
                        # final word here so padding bytes remain unobservable
                        # even when the caller reuses an uninitialized workspace.
                        if cutlass.const_expr(not cfg.query_major_memberships):
                            live_memberships = (
                                page_idx_ub - first_logical_page_idx + Int32(1)
                            )
                            if live_memberships < Int32(
                                Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD
                            ):
                                live_bits = live_memberships * Int32(
                                    Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIP_BITS
                                )
                                membership_word &= (Uint32(1) << live_bits) - Uint32(1)
                    self.smem_q_token_kv_block_sparse_memberships[
                        membership_word_idx
                    ] = membership_word
        if cutlass.const_expr(
            self.use_native_paged_kv and cfg.uses_q_token_kv_block_sparse_page_route
        ):
            first_tile = tile_idx
            if cutlass.const_expr(self.holds_encoded_locator_window):
                first_tile = Int32(
                    get_task_cache(stage_info)[TASK_CACHE_KV_RAW_TILE_BASE]
                )
            self.prefetch_page_offsets_async(
                stage_info,
                page_idx_kv,
                page_table_offset,
                first_tile * pages_per_tile,
                page_idx_ub,
                lane_idx,
                page_warp_rank,
                direct_route,
                logical_h_idx,
            )
        elif cutlass.const_expr(self.holds_encoded_locator_window):
            # Stripe whole KV tiles: with two producers, warps own even/odd
            # local tiles. Each tile has one writer; runtime-short tails fill
            # allocated padding with -1. All producer threads publish the one
            # held stage, which K and V retain through the final V use.
            raw_tile_base = Int32(
                get_task_cache(stage_info)[TASK_CACHE_KV_RAW_TILE_BASE]
            )
            held_pages_per_stage = Int32(self.page_ids_per_stage)
            for held_tile_group in cutlass.range_constexpr(
                (self.encoded_locator_window_tiles + cfg.page_offsets_num_warps - 1)
                // cfg.page_offsets_num_warps
            ):
                held_tile_idx = (
                    Int32(held_tile_group * cfg.page_offsets_num_warps) + page_warp_rank
                )
                for locator_vector_idx in cutlass.range_constexpr(
                    (cfg.tile_size_kv // cfg.num_tokens_per_page + 31) // 32
                ):
                    page_frag = lane_idx + Int32(locator_vector_idx * 32)
                    grouped_logical_page_idx = (
                        raw_tile_base + held_tile_idx
                    ) * pages_per_tile + page_frag
                    # Keep the decoded physical page at -1 for TensorMap OOB
                    # zero-fill. Grouped-Q membership is carried separately.
                    page_locator = Int32(-1)
                    if (
                        (held_tile_idx < Int32(self.encoded_locator_window_tiles))
                        & (page_frag < pages_per_tile)
                        & (grouped_logical_page_idx <= page_idx_ub)
                    ):
                        if cutlass.const_expr(
                            isinstance(page_idx_kv, DirectSparseMetadataView)
                        ):
                            page_locator = page_idx_kv.load_page(
                                direct_route, grouped_logical_page_idx
                            )
                        else:
                            page_locator = Int32(
                                page_idx_kv[
                                    page_table_offset + grouped_logical_page_idx
                                ]
                            )
                    held_smem_offset = (
                        stage_info.stage_idx * held_pages_per_stage
                        + held_tile_idx * pages_per_tile
                        + page_frag
                    )
                    if (held_tile_idx < Int32(self.encoded_locator_window_tiles)) & (
                        page_frag < pages_per_tile
                    ):
                        smem_page_offsets[held_smem_offset] = page_locator
        elif cutlass.const_expr(self.stages_encoded_locators_per_tile):
            locator_vectors = (cfg.tile_size_kv // cfg.num_tokens_per_page + 31) // 32
            for locator_vector_idx in cutlass.range_constexpr(locator_vectors):
                page_frag = lane_idx + Int32(locator_vector_idx * 32)
                logical_page_idx = tile_idx * pages_per_tile + page_frag
                page_locator = Int32(-1)
                if (page_warp_rank == Int32(0)) & (logical_page_idx <= page_idx_ub):
                    if cutlass.const_expr(
                        isinstance(page_idx_kv, DirectSparseMetadataView)
                    ):
                        page_locator = page_idx_kv.load_page(
                            direct_route, logical_page_idx
                        )
                    else:
                        page_locator = Int32(
                            page_idx_kv[page_table_offset + logical_page_idx]
                        )
                if (page_warp_rank == Int32(0)) & (page_frag < pages_per_tile):
                    smem_offset = stage_info.stage_idx * pages_per_tile + page_frag
                    smem_page_offsets[smem_offset] = page_locator
        elif cutlass.const_expr(self.stage_page_ids_per_tile):
            if (page_warp_rank == Int32(0)) & (lane_idx < pages_per_tile):
                logical_page_idx = cute.math.min(
                    tile_idx * pages_per_tile + lane_idx, page_idx_ub
                )
                smem_offset = stage_info.stage_idx * pages_per_tile + lane_idx
                page_is_live = cutlass.Boolean(True)
                if cutlass.const_expr(cfg.use_sliding_window_causal):
                    page_is_live = logical_page_idx >= page_idx_lb
                page_id = Int32(-1)
                if page_is_live:
                    page_id = Int32(page_idx_kv[page_table_offset + logical_page_idx])
                smem_page_offsets[smem_offset] = page_id
        else:
            # Shared-offset schedules use one coalesced warp load for an
            # aligned 32-ID window; consumers select their tile within it.
            grouped_base_page_idx = ((tile_idx * pages_per_tile) >> Int32(5)) << Int32(
                5
            )
            if cutlass.const_expr(cfg.runtime_page_window):
                grouped_base_page_idx = (
                    Int32(task_cache[TASK_CACHE_KV_RAW_TILE_BASE]) * pages_per_tile
                )
            if page_warp_rank == Int32(0):
                for window_part in cutlass.range_constexpr(
                    self.page_ids_per_stage // 32
                ):
                    grouped_logical_page_idx = cute.math.min(
                        grouped_base_page_idx + lane_idx + Int32(window_part * 32),
                        page_idx_ub,
                    )
                    grouped_smem_offset = (
                        stage_info.stage_idx * Int32(self.page_ids_per_stage)
                        + lane_idx
                        + Int32(window_part * 32)
                    )
                    # Evicted pages can be reused under a different storage dtype.
                    # TensorMap zero-fill keeps masked NaNs out of the PV MMA.
                    page_is_live = cutlass.Boolean(True)
                    if cutlass.const_expr(cfg.use_sliding_window_causal):
                        page_is_live = grouped_logical_page_idx >= page_idx_lb
                    page_id = Int32(-1)
                    if page_is_live:
                        page_id = Int32(
                            page_idx_kv[page_table_offset + grouped_logical_page_idx]
                        )
                    smem_page_offsets[grouped_smem_offset] = page_id

    @cute.jit
    def q_token_kv_block_sparse_membership_word(
        self, stage_info: StageInfo, membership_idx: Int32, query_idx=None
    ) -> tuple[Uint32, Int32]:
        """Read a cached word, or fetch only the current tile's word from GMEM.

        Large routes retain metadata in its existing immutable GMEM buffer.
        Both paths return the index in their word coordinate system, including
        an unaligned split's byte offset. Never expose poisoned padding bytes.
        """
        if cutlass.const_expr(self.cache_memberships_in_smem):
            assert self.cfg.page_membership_planes == 1
            self.create_initial_task_locals(stage_info.context)
            word = Uint32(
                self.smem_q_token_kv_block_sparse_memberships[
                    membership_idx
                    // Int32(Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD)
                ]
            )
        else:
            word, membership_idx = self.load_gmem_membership_word(
                stage_info, membership_idx, query_idx
            )
            word = self.mask_gmem_membership_word_tail(stage_info, membership_idx, word)
        return word, membership_idx

    @cute.jit
    def q_token_kv_block_sparse_page_keep_word16(
        self,
        stage_info: StageInfo,
        local_tile_idx: Int32,
        page_frag: Int32,
        query_idx: Int32,
    ) -> Uint32:
        """Extract sixteen memberships, widening only padded SMEM reads."""
        assert self.cfg.uses_q_token_kv_block_sparse_page_membership
        assert not self.cfg.query_major_memberships
        if cutlass.const_expr(self.cache_memberships_in_smem):
            # The SMEM cache holds one plane; plan() rejects G9-G32 on the
            # fixed-Q routes that cache memberships in SMEM.
            assert self.cfg.page_membership_planes == 1
            self.create_initial_task_locals(stage_info.context)
            pages_per_tile = Int32(
                self.cfg.tile_size_kv // self.cfg.num_tokens_per_page
            )
            word_idx = (local_tile_idx * pages_per_tile + page_frag) // Int32(4)
            # Callers select aligned sixteen-page windows; the producer owns
            # and initializes the full padded SMEM tile, including its tail.
            words = (
                self.smem_q_token_kv_block_sparse_memberships.subview(word_idx)
                .data_ptr()
                .load(count=4, alignment=16)
            )
            word0, word1, word2, word3 = words[0], words[1], words[2], words[3]
        else:
            # Public GMEM rows need not have sixteen readable tail bytes.
            # Preserve the existing live-prefix checks for each packed word.
            plane_query = query_idx
            if cutlass.const_expr(self.cfg.page_membership_planes > 1):
                plane_query = self.wrap_membership_plane_query(query_idx)
            word0 = self.q_token_kv_block_sparse_page_membership_word4(
                stage_info, local_tile_idx, page_frag, plane_query
            )
            word1 = self.q_token_kv_block_sparse_page_membership_word4(
                stage_info, local_tile_idx, page_frag + Int32(4), plane_query
            )
            word2 = self.q_token_kv_block_sparse_page_membership_word4(
                stage_info, local_tile_idx, page_frag + Int32(8), plane_query
            )
            word3 = self.q_token_kv_block_sparse_page_membership_word4(
                stage_info, local_tile_idx, page_frag + Int32(12), plane_query
            )
        return q_token_membership_keep_word16(
            word0, word1, word2, word3, query_idx, 8 * self.cfg.page_membership_planes
        )

    @cute.jit
    def q_token_kv_block_sparse_page_keep_word16_from_raw(
        self,
        stage_info: StageInfo,
        local_tile_idx: Int32,
        page_frag: Int32,
        query_idx: Int32,
        raw_words: tuple,
    ) -> Uint32:
        """``q_token_kv_block_sparse_page_keep_word16`` from GMEM words loaded
        ahead by ``load_q_token_kv_block_sparse_page_membership_raw``."""
        assert not self.cache_memberships_in_smem
        assert not self.cfg.query_major_memberships
        task_cache = get_task_cache(stage_info)
        pages_per_tile = Int32(self.cfg.tile_size_kv // self.cfg.num_tokens_per_page)
        first_idx = (
            local_tile_idx + Int32(task_cache[TASK_CACHE_KV_RAW_TILE_BASE])
        ) * pages_per_tile + page_frag
        words = [
            self.mask_gmem_membership_word_tail(
                stage_info, first_idx + Int32(4 * i), raw_words[i]
            )
            for i in range(4)
        ]
        return q_token_membership_keep_word16(
            words[0],
            words[1],
            words[2],
            words[3],
            query_idx,
            8 * self.cfg.page_membership_planes,
        )

    @cute.jit
    def q_token_kv_block_sparse_page_membership(
        self,
        stage_info: StageInfo,
        local_tile_idx: Int32,
        page_frag: Int32,
    ) -> Uint32:
        """Load one grouped-Q membership byte for a score fragment."""
        assert self.cfg.uses_q_token_kv_block_sparse_page_membership
        pages_per_tile = Int32(self.cfg.tile_size_kv // self.cfg.num_tokens_per_page)
        membership_idx = local_tile_idx * pages_per_tile + page_frag
        membership_word, membership_idx = self.q_token_kv_block_sparse_membership_word(
            stage_info, membership_idx
        )
        membership_shift = (
            membership_idx % Int32(Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD)
        ) * Int32(Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIP_BITS)
        return (membership_word >> membership_shift) & Uint32(
            Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIP_MASK
        )

    @cute.jit
    def q_token_kv_block_sparse_page_membership_from_raw(
        self,
        stage_info: StageInfo,
        local_tile_idx: Int32,
        page_frag: Int32,
        raw_word: Uint32,
    ) -> Uint32:
        """Extract one membership byte from a word loaded ahead of time."""
        cfg = self.cfg
        task_cache = get_task_cache(stage_info)
        pages_per_tile = Int32(cfg.tile_size_kv // cfg.num_tokens_per_page)
        membership_idx = (
            local_tile_idx + Int32(task_cache[TASK_CACHE_KV_RAW_TILE_BASE])
        ) * pages_per_tile + page_frag
        word = self.mask_gmem_membership_word_tail(stage_info, membership_idx, raw_word)
        membership_shift = (
            membership_idx % Int32(Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIPS_PER_WORD)
        ) * Int32(Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIP_BITS)
        return (word >> membership_shift) & Uint32(
            Q_TOKEN_KV_BLOCK_SPARSE_PAGE_MEMBERSHIP_MASK
        )

    @cute.jit
    def q_token_kv_block_sparse_page_membership_word4(
        self,
        stage_info: StageInfo,
        local_tile_idx: Int32,
        page_frag: Int32,
        query_idx=None,
    ) -> Uint32:
        """Load the packed word for four aligned grouped-Q page memberships."""

        assert self.cfg.uses_q_token_kv_block_sparse_page_membership
        pages_per_tile = Int32(self.cfg.tile_size_kv // self.cfg.num_tokens_per_page)
        membership_idx = local_tile_idx * pages_per_tile + page_frag
        membership_word, _ = self.q_token_kv_block_sparse_membership_word(
            stage_info, membership_idx, query_idx
        )
        return membership_word

    @cute.jit
    def query_membership_global_word(self, stage_info, local_tile_idx, query) -> Uint32:
        """Read one live, tail-padded query plane from the prepared table."""
        cfg = self.cfg
        word = Uint32(0)
        task_cache = get_task_cache(stage_info)
        tile = local_tile_idx + Int32(task_cache[TASK_CACHE_KV_RAW_TILE_BASE])
        if tile * Int32(32) <= Int32(task_cache[TASK_CACHE_KV_PAGE_IDX_UB]):
            head, batch = logical_head_batch(stage_info, self.h_k_idx, self.b_idx)
            row = cutlass.Int64(batch)
            if cutlass.const_expr(
                cfg.use_persistent_scheduler and not cfg.shares_sparse_pattern
            ):
                row = row * cutlass.Int64(self.num_heads_kv) + cutlass.Int64(head)
            word = Uint32(
                self.q_token_kv_block_sparse_page_memberships[
                    row
                    * cutlass.Int64(self.q_token_kv_block_sparse_page_membership_stride)
                    + cutlass.Int64(tile * Int32(8) + query)
                ]
            )
        return word

    @cute.jit
    def query_membership_keep_word(
        self, stage_info: StageInfo, local_tile_idx: Int32, q_token_idx: Int32
    ) -> Uint32:
        """Read a private, tail-padded query bit-plane without transposing it."""
        cfg = self.cfg
        assert cfg.query_major_memberships and cfg.num_tokens_per_page == 4
        assert cfg.tile_size_kv == 128
        query = q_token_idx & Int32(7)
        word = Uint32(0)
        if cutlass.const_expr(self.runtime_membership_cache_tiles):
            self.create_initial_task_locals(stage_info.context)
            if local_tile_idx < Int32(self.runtime_membership_cache_tiles):
                word = Uint32(
                    self.smem_q_token_kv_block_sparse_memberships[
                        local_tile_idx * Int32(8) + query
                    ]
                )
            else:
                word = self.query_membership_global_word(
                    stage_info, local_tile_idx, query
                )
        elif cutlass.const_expr(self.cache_memberships_in_smem):
            self.create_initial_task_locals(stage_info.context)
            word = Uint32(
                self.smem_q_token_kv_block_sparse_memberships[
                    local_tile_idx * Int32(8) + query
                ]
            )
        else:
            word = self.query_membership_global_word(stage_info, local_tile_idx, query)
        return cutlass.select_(Uint32(q_token_idx) < Uint32(8), word, Uint32(0))

    @consumer_work
    @cute.jit
    def read_offsets(self, stage_info: StageInfo) -> None:
        """Consume a generic page-offset window for shared-offset paths."""
        # ConsWork: the page IDs are read directly from SMEM by the K/V load
        # resource; this method records the schedule edge only.
        _ = stage_info
        return

    @consumer_work
    @cute.jit
    def read_offsets_k0(self, stage_info: StageInfo) -> None:
        """Consume the first K page-offset window."""
        # ConsWork: route the K0 offset token to the matching K0 TMA load.
        _ = stage_info
        return

    @consumer_work
    @cute.jit
    def read_offsets_k1(self, stage_info: StageInfo) -> None:
        """Consume the second K page-offset window."""
        # ConsWork: route the K1 offset token to the matching K1 TMA load.
        _ = stage_info
        return

    @consumer_work
    @cute.jit
    def read_offsets_v0(self, stage_info: StageInfo) -> None:
        """Consume the first V page-offset window."""
        # ConsWork: route the V0 offset token to the matching V0 TMA load.
        _ = stage_info
        return

    @consumer_work
    @cute.jit
    def read_offsets_v1(self, stage_info: StageInfo) -> None:
        """Consume the second V page-offset window."""
        # ConsWork: route the V1 offset token to the matching V1 TMA load.
        _ = stage_info
        return

    @cute.jit
    def wrap_membership_plane_query(self, query_idx: Int32) -> Int32:
        """Map a row's query index into ``[0, 8 * planes)`` for plane selection.

        Padded Keeps rows can carry query indices past the last plane. Wrapping
        keeps their GMEM read inside the route row; the keep-word extraction
        still zeroes those queries from the unwrapped index. Valid queries are
        unchanged. Apply once per row, not per membership word. Grouped tiles
        whose rows hold at most ``8 * planes`` queries have no such rows, so
        their index passes through unchanged.
        """
        cfg = self.cfg
        if cutlass.const_expr(
            cfg.uses_nontrivial_grouped_q_layout
            and cfg.q_tokens_per_cta <= 8 * cfg.page_membership_planes
        ):
            return query_idx
        return query_idx & Int32(8 * cfg.page_membership_planes - 1)


@dataclass(kw_only=True)
class SmemKvResource(DecodeGenResourceBase):
    """Shared KV staging resource for the decode kernel.

    K and V loads share one SMEM allocation and one async pipeline/state.
    Loads alternate K and V into one ring buffer; the consumer descriptors
    target the same allocation.
    """

    # Static configuration
    cfg: Constexpr[FmhaDecodeConfig] = None
    k_desc_base: prims.Tcgen05SmemDesc = None
    kv_desc_slot: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    task_local_specs: ClassVar[tuple[tuple, ...]] = (
        (
            "kv_desc_slot",
            prims.Tcgen05SmemDesc,
            prims.Tcgen05SmemDesc(0),
            "SMEM descriptor for K loads consumed by QK MMA.",
        ),
        (
            "v_desc_0_slot",
            prims.Tcgen05SmemDesc,
            prims.Tcgen05SmemDesc(0),
            "First V descriptor consumed by VP MMA.",
        ),
        (
            "v_desc_1_slot",
            prims.Tcgen05SmemDesc,
            prims.Tcgen05SmemDesc(0),
            "Second V descriptor consumed by VP MMA.",
        ),
    )
    v_desc_0_slot: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    v_desc_1_slot: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    v_desc_base: prims.Tcgen05SmemDesc = None

    # Linked resources
    page_offsets_kv: SmemPageOffsetsKvResource | None = None
    sparse_kv_metadata0: "SmemBlockSparseKvMetadataResource | None" = None
    sparse_kv_metadata1: "SmemBlockSparseKvMetadataResource | None" = None

    # Runtime scalars
    b_idx: Int32 = None
    h_k_idx: Int32 = None
    max_seq_len_kv: Int32 = None
    q_group_idx: Int32 = None
    seq_len_q: Int32 = None

    # GMEM pointers and tensors
    seqlens_kv: cute.Pointer | None = None
    tma_desc_k: cutlass.Pointer | None = None
    tma_desc_k_atom: cutlass.Pointer | None = None
    tma_desc_k_sf: cutlass.Pointer | None = None
    tma_desc_k_summary: cutlass.Pointer | None = None
    tma_desc_k_summary_atom: cutlass.Pointer | None = None
    tma_desc_v: cutlass.Pointer | None = None
    tma_desc_v_atom: cutlass.Pointer | None = None
    tma_desc_v_sf: cutlass.Pointer | None = None
    tma_desc_v_summary: cutlass.Pointer | None = None
    tma_desc_v_summary_atom: cutlass.Pointer | None = None

    # Allocations
    alloc: Constexpr[SmemAllocation | None] = None
    sf_alloc: Constexpr[SmemAllocation | None] = None

    # Per-task state
    smem_base_kv: cutlass.Array = None
    smem_base_kv_sf: cutlass.Array = None

    @cute.jit
    def build_kv_desc(
        self, stage_info: StageInfo, kv_kind: int
    ) -> prims.Tcgen05SmemDesc:
        """Advance the shared K or V descriptor to the committed stage."""
        # Consumers see the same descriptor layout for every stage; only the
        # base address advances by the committed SMEM stage index.
        stage_offset_bytes = cute.arch.make_warp_uniform(
            stage_info.stage_idx * Int32(self.cfg.smem_kv_storage_tile_bytes)
        )
        return (
            self.v_desc_base.advance_start_address(stage_offset_bytes)
            if cutlass.const_expr(kv_kind == KV_KIND_V)
            else self.k_desc_base.advance_start_address(stage_offset_bytes)
        )

    @cute.jit
    def create_initial_task_locals(
        self, context: ResourceContext | None = None
    ) -> ResourceVars:
        """Bind the shared K/V ring and build K/V base descriptors."""
        if cutlass.const_expr(context is not None and context.smem_base is not None):
            # Bind the shared K/V SMEM ring. K and V descriptors use the same
            # allocation but may differ in leading-byte offset. The ring holds
            # one byte width for both operands.
            assert self.cfg.k_dtype_bytes == self.cfg.v_dtype_bytes
            num_stages = (
                self.pipeline_config.num_stages
                if self.pipeline_config is not None
                else self.cfg.kv_stages
            )
            self.smem_base_kv = cutlass.Array(
                context.smem_base.data_ptr() + self.alloc.offset,
                dtype=Uint8 if self.cfg.use_nvfp4_kv else self.cfg.k_dtype,
                shape=(self.cfg.smem_kv_tile_elements * num_stages,),
                addrspace=3,
            )
            if cutlass.const_expr(self.cfg.use_nvfp4_kv):
                # NVFP4 KV is never consumed by MMA. The supported MMA operand types are
                # FP16, BF16, and FP8.
                if cutlass.const_expr(self.cfg.uses_nvfp4_scale_tensors):
                    self.smem_base_kv_sf = cutlass.Array(
                        context.smem_base.data_ptr() + self.sf_alloc.offset,
                        dtype=Uint8,
                        shape=(self.cfg.smem_kv_sf_tile_bytes * num_stages,),
                        addrspace=3,
                    )
                self.k_desc_base = prims.Tcgen05SmemDesc(0)
                self.v_desc_base = prims.Tcgen05SmemDesc(0)
                return {
                    "kv_desc": cutlass.Int64(0),
                    "v_desc_0": cutlass.Int64(0),
                    "v_desc_1": cutlass.Int64(0),
                }
            kv_tile_bytes = Int32(
                self.cfg.tile_size_kv
                * self.cfg.head_dim_kv_stage
                * self.cfg.kv_dtype_bytes
            )
            # 16-bit K/V stages are made of 64-column chunks. FP8 uses a
            # stride derived from the staged head dimension.
            k_leading_byte_offset = Int32(
                self.cfg.tile_size_kv
                * min(self.cfg.head_dim_kv_stage, 64)
                * self.cfg.kv_dtype_bytes
            )
            stride_byte_offset = Int32(1024)
            if cutlass.const_expr(
                self.cfg.k_dtype.width == 8 and self.cfg.v_dtype.width == 8
            ):
                k_leading_byte_offset = kv_tile_bytes
                stride_byte_offset = Int32(
                    major_k_stride_bytes(
                        self.cfg.kv_dtype_bytes, self.cfg.head_dim_kv_stage
                    )
                )
            v_leading_byte_offset = k_leading_byte_offset
            if cutlass.const_expr(self.cfg.tile_size_kv == 256):
                # K spans the complete KV256 row between head-dim chunks. V
                # is staged as four semantic KV64 blocks, each holding its
                # 128-byte head-dim chunks side by side, so the MMA-N leading
                # step is one KV64 block of 64 swizzled 128-byte rows for
                # every element width.
                v_leading_byte_offset = Int32(64 * SWIZZLE_128B_ROW_BYTES)
            elif cutlass.const_expr(
                (self.cfg.k_dtype.width == 8 and self.cfg.v_dtype.width == 8)
                or self.cfg.headdim == 64
            ):
                v_leading_byte_offset = Int32(0)
            # Descriptor bases are advanced per stage at consumption time; the
            # swizzle parameters are invariant for the resource.
            self.k_desc_base = prims.Tcgen05SmemDesc.build(
                self.smem_base_kv,
                leading_byte_offset=k_leading_byte_offset,
                stride_byte_offset=stride_byte_offset,
                layout=kv_smem_swizzle(self.cfg),
            )
            self.v_desc_base = prims.Tcgen05SmemDesc.build(
                self.smem_base_kv,
                leading_byte_offset=v_leading_byte_offset,
                stride_byte_offset=stride_byte_offset,
                layout=kv_smem_swizzle(self.cfg),
            )
        return {
            "kv_desc": cutlass.Int64(0),
            "v_desc_0": cutlass.Int64(0),
            "v_desc_1": cutlass.Int64(0),
        }

    @cute.jit
    def create_work_tile_task_locals(
        self, context: ResourceContext | None = None
    ) -> ResourceVars:
        """Provide shared K/V descriptor slots for one work tile."""
        _ = context
        return {
            "kv_desc": cutlass.Int64(0),
            "v_desc_0": cutlass.Int64(0),
            "v_desc_1": cutlass.Int64(0),
        }

    def get_smem_requirements(self) -> list[SmemAllocation]:
        """Allocate the shared K/V staged SMEM ring."""
        num_stages = self.pipeline_config.num_stages
        if self.alloc is None:
            self.alloc = SmemAllocation(
                name=f"{self.name}",
                size_bytes=self.cfg.smem_kv_storage_tile_bytes * num_stages,
                alignment=self.cfg.stensor_align,
            )
        allocs = [self.alloc]
        # NVFP4 scale factors ride the same TMA pipeline; give them a separate
        # SMEM ring of the same stage depth, read by TransformKvTask.
        if self.cfg.uses_nvfp4_scale_tensors:
            if self.sf_alloc is None:
                self.sf_alloc = SmemAllocation(
                    name=f"{self.name}Sf",
                    size_bytes=self.cfg.smem_kv_sf_tile_bytes * num_stages,
                    alignment=self.cfg.stensor_align,
                )
            allocs.append(self.sf_alloc)
        return allocs

    def get_tmem_requirements(self) -> list[TmemAllocation]:
        """Shared K/V staging uses SMEM only."""
        return []

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_descriptor_state(self, stage_info: StageInfo) -> None:
        """Initialize consumer-side shared K/V descriptor state."""
        # ConsAuxWork: initialize descriptor slots for both K and V consumers
        # of the shared K/V ring.
        self.create_initial_task_locals(stage_info.context)

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_load_state(self, stage_info: StageInfo) -> None:
        """Initialize producer-side shared K/V SMEM state."""
        # ProdAuxWork: bind the shared K/V ring and descriptor bases before
        # the load task alternates K and V stages through it.
        self.create_initial_task_locals(stage_info.context)

    def init_placeholder_state(self) -> None:
        """Create placeholder state for the shared K/V SMEM ring."""
        num_stages = (
            self.pipeline_config.num_stages
            if self.pipeline_config is not None
            else self.cfg.kv_stages
        )
        # The shared ring has one allocation for both operands, so K and V
        # must have one byte width; their element types may differ (Int8 K
        # with E4M3 V), each operand's descriptor carries its own type.
        assert self.cfg.k_dtype_bytes == self.cfg.v_dtype_bytes
        self.smem_base_kv = placeholder_smem_array(
            Uint8 if self.cfg.use_nvfp4_kv else self.cfg.k_dtype,
            self.cfg.smem_kv_tile_elements * num_stages,
        )
        if self.cfg.uses_nvfp4_scale_tensors:
            self.smem_base_kv_sf = placeholder_smem_array(
                Uint8,
                self.cfg.smem_kv_sf_tile_bytes * num_stages,
            )
        self.k_desc_base = prims.Tcgen05SmemDesc(0)
        self.v_desc_base = prims.Tcgen05SmemDesc(0)

    @consumer_work(returns=kv_desc_slot)
    @cute.jit
    def k_desc_0(self, stage_info: StageInfo) -> prims.Tcgen05SmemDesc:
        """Publish the first K descriptor consumed by QK MMA."""
        # ConsWork: expose the committed shared-ring K stage for QK instance 0.
        return self.build_kv_desc(stage_info, KV_KIND_K)

    @consumer_work(returns=kv_desc_slot)
    @cute.jit
    def k_desc_1(self, stage_info: StageInfo) -> prims.Tcgen05SmemDesc:
        """Publish the second K descriptor consumed by QK MMA."""
        # ConsWork: expose the committed shared-ring K stage for QK instance 1.
        return self.build_kv_desc(stage_info, KV_KIND_K)

    @producer_work
    @cute.jit
    def load_k0(
        self,
        stage_info: StageInfo,
        *,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Produce the first shared-ring K tile for this schedule phase."""
        # ProdWork: K0 occupies the first K instruction slot in the shared ring.
        self.producer_load_kv(
            stage_info, KV_INST0, KV_KIND_K, section, head_dim_stage_idx
        )

    @producer_work
    @cute.jit
    def load_k0_cached(
        self,
        stage_info: StageInfo,
        *,
        cached_page_ids: cutlass.Array,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Produce K0 while reusing page IDs across head-dim stages."""
        self.producer_load_kv(
            stage_info,
            KV_INST0,
            KV_KIND_K,
            section,
            head_dim_stage_idx,
            cached_page_ids,
        )

    @producer_work
    @cute.jit
    def load_k1(
        self,
        stage_info: StageInfo,
        *,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Produce the second shared-ring K tile for this schedule phase."""
        # ProdWork: K1 occupies the second K instruction slot in the shared ring.
        self.producer_load_kv(
            stage_info, KV_INST1, KV_KIND_K, section, head_dim_stage_idx
        )

    @producer_work
    @cute.jit
    def load_k1_cached(
        self,
        stage_info: StageInfo,
        *,
        cached_page_ids: cutlass.Array,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Produce K1 while reusing page IDs across head-dim stages."""
        self.producer_load_kv(
            stage_info,
            KV_INST1,
            KV_KIND_K,
            section,
            head_dim_stage_idx,
            cached_page_ids,
        )

    @producer_work
    @cute.jit
    def load_v0(
        self,
        stage_info: StageInfo,
        *,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Produce the first shared-ring V tile for this schedule phase."""
        # ProdWork: V0 occupies the first V instruction slot in the shared ring.
        self.producer_load_kv(
            stage_info, KV_INST0, KV_KIND_V, section, head_dim_stage_idx
        )

    @producer_work
    @cute.jit
    def load_v0_cached(
        self,
        stage_info: StageInfo,
        *,
        cached_page_ids: cutlass.Array,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Produce V0 while reusing page IDs across head-dim stages."""
        self.producer_load_kv(
            stage_info,
            KV_INST0,
            KV_KIND_V,
            section,
            head_dim_stage_idx,
            cached_page_ids,
        )

    @producer_work
    @cute.jit
    def load_v1(
        self,
        stage_info: StageInfo,
        *,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Produce the second shared-ring V tile for this schedule phase."""
        # ProdWork: V1 occupies the second V instruction slot in the shared ring.
        self.producer_load_kv(
            stage_info, KV_INST1, KV_KIND_V, section, head_dim_stage_idx
        )

    @producer_work
    @cute.jit
    def load_v1_cached(
        self,
        stage_info: StageInfo,
        *,
        cached_page_ids: cutlass.Array,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
    ) -> None:
        """Produce V1 while reusing page IDs across head-dim stages."""
        self.producer_load_kv(
            stage_info,
            KV_INST1,
            KV_KIND_V,
            section,
            head_dim_stage_idx,
            cached_page_ids,
        )

    @cute.jit
    def local_tile_idx(
        self,
        stage_info: StageInfo,
        inst_id: int,
        kv_kind: int,
        section: Constexpr[WorkStage],
    ) -> Int32:
        """Return the local K/V tile index for one shared-ring producer call."""
        return local_kv_tile_idx_for_section(
            self.cfg, stage_info, inst_id, kv_kind, section
        )

    @cute.jit
    def logical_coords(
        self, stage_info: StageInfo, tile_idx: Int32
    ) -> tuple[Int32, Int32, Int32]:
        """Return logical head, batch, and token offset for a KV tile."""
        # Translate logical head/batch and tile index into tensor coordinates.
        logical_h_k_idx, logical_b_idx = logical_head_batch(
            stage_info, self.h_k_idx, self.b_idx
        )
        tile_offset = tile_idx * Int32(self.cfg.tile_size_kv)
        return logical_h_k_idx, logical_b_idx, tile_offset

    @cute.jit
    def maybe_runtime_tile_idx(self, stage_info: StageInfo, tile_idx: Int32) -> Int32:
        """Apply runtime sequence and split-KV transforms to a shared K/V tile."""
        if cutlass.const_expr(self.cfg.use_paged_kv):
            return (
                Int32(get_task_cache(stage_info)[TASK_CACHE_KV_RAW_TILE_BASE])
                + tile_idx
            )
        # Apply runtime sequence-length, split-KV, and sliding-window
        # transforms to a local prefetch tile.
        if cutlass.const_expr(
            self.seqlens_kv is None
            and self.cfg.fixed_seqlen
            and not self.cfg.uses_runtime_q_kv_union
        ):
            if cutlass.const_expr(self.cfg.use_split_kv):
                tile_idx = static_split_kv_global_tile_idx(
                    self.cfg, stage_info, tile_idx
                )
            # Clamp out-of-range tile indices so the head/tail cadence stays
            # safe for short KV sequences. The softmax mask suppresses the
            # duplicated rows downstream.
            tile_idx = clamp_valid_tile_idx(self.cfg, tile_idx)
            return tile_idx + Int32(self.cfg.static_num_skipped_kv_tiles)
        seq_len_kv = load_runtime_seq_len_kv(
            self.seqlens_kv,
            self.max_seq_len_kv,
            stage_info,
            self.h_k_idx,
            self.b_idx,
        )
        logical_q_group_idx = resolve_logical_q_group_idx(
            self.cfg, stage_info, self.q_group_idx
        )
        q_token_base = q_group_token_base(self.cfg, logical_q_group_idx)
        tile_idx = runtime_split_kv_global_tile_idx(
            self.cfg,
            stage_info,
            tile_idx,
            seq_len_kv,
            self.seq_len_q,
            q_token_base,
        )
        tile_idx = runtime_clamp_valid_tile_idx(
            self.cfg,
            tile_idx,
            seq_len_kv,
            self.seq_len_q,
            q_token_base,
        )
        return tile_idx + num_skipped_kv_tiles(
            self.cfg,
            seq_len_kv,
            self.seq_len_q,
            q_token_base,
        )

    @cute.jit
    def producer_load_kv(
        self,
        stage_info: StageInfo,
        inst_id: int,
        kv_kind: int,
        section: Constexpr[WorkStage],
        head_dim_stage_idx: Constexpr[int],
        cached_page_ids: cutlass.Array | None = None,
    ) -> None:
        """Issue one shared-ring K or V TMA load for the schedule phase."""
        cfg = self.cfg
        tma_desc = (
            self.tma_desc_v
            if cutlass.const_expr(kv_kind == KV_KIND_V)
            else self.tma_desc_k
        )
        local_tile_idx = self.local_tile_idx(stage_info, inst_id, kv_kind, section)
        logical_h_k_idx, logical_b_idx = logical_head_batch(
            stage_info, self.h_k_idx, self.b_idx
        )
        head_dim_stage = cfg.raw_kv_head_dim_stage
        head_dim_stage_offset = head_dim_stage_idx * head_dim_stage

        if cutlass.const_expr(cfg.tile_size_kv == 256):
            sparse_kv_metadata = (
                self.sparse_kv_metadata0
                if cutlass.const_expr(inst_id == KV_INST0)
                else self.sparse_kv_metadata1
            )
            self.producer_load_kv_tile_256(
                stage_info,
                tma_desc,
                local_tile_idx,
                logical_h_k_idx,
                logical_b_idx,
                kv_kind,
                cached_page_ids,
                sparse_kv_metadata,
            )
        elif cutlass.const_expr(cfg.use_paged_kv):
            # Paged-KV path: LoadTask consumes pre-staged page IDs and issues
            # one TMA per page fragment into the current SMEM stage. Grouped
            # cache stages hold 32 page IDs per side; recover the
            # runtime-resolved tile_idx so the right per-tile slice is
            # selected from the shared window.
            page_fragments = cfg.tile_size_kv // cfg.num_tokens_per_page
            grouped_tile_idx = self.maybe_runtime_tile_idx(stage_info, local_tile_idx)
            if cutlass.const_expr(cfg.use_fp8_kv or cfg.use_nvfp4_kv):
                # NVFP4/FP8 pages are contiguous across the staged head dimension.
                stage_base = self.stage_base(stage_info)
                # A runtime warp rank cannot index a register vector without
                # materializing it in local memory. Multi-warp loaders read only
                # their own locators from the retained SMEM window.
                read_locators_from_smem = (
                    cfg.load_num_warps > 1 and cached_page_ids is None
                )
                page_ids = None
                if cutlass.const_expr(not read_locators_from_smem):
                    page_ids = (
                        self.page_offsets_kv.page_ids(grouped_tile_idx, local_tile_idx)
                        if cutlass.const_expr(cached_page_ids is None)
                        else cached_page_ids
                    )
                sf_desc = (
                    self.tma_desc_v_sf
                    if cutlass.const_expr(kv_kind == KV_KIND_V)
                    else self.tma_desc_k_sf
                )
                if cutlass.const_expr(cfg.uses_nvfp4_scale_tensors):
                    sf_stage_base = self.sf_stage_base(stage_info.stage_idx)
                    sf_page_elems = Int32(cfg.smem_kv_sf_fragment_bytes)
                # Each active warp owns disjoint page fragments. Keep NVFP4
                # payload and scale copies together on the same barrier.
                active_load_warps = min(page_fragments, cfg.load_num_warps)
                assert page_fragments % active_load_warps == 0
                pages_per_warp = page_fragments // active_load_warps
                load_warp_rank = Int32(0)
                if cutlass.const_expr(cfg.load_num_warps > 1):
                    load_warp_rank = load_task_warp_rank(cfg)
                if cutlass.const_expr(cfg.uses_nvfp4_gather4_kv):
                    # Four flat fragment rows per copy into consecutive slots.
                    assert pages_per_warp % 4 == 0
                    frag_shift = cfg.num_tokens_per_page.bit_length() - 1
                    assert cfg.num_tokens_per_page == 1 << frag_shift
                    if cutlass.const_expr(
                        cfg.load_num_warps == 1
                    ) or load_warp_rank < Int32(active_load_warps):
                        for group in cutlass.range_constexpr(pages_per_warp // 4):
                            first_frag = Int32(group * 4)
                            if cutlass.const_expr(cfg.load_num_warps > 1):
                                first_frag = load_warp_rank * Int32(
                                    pages_per_warp
                                ) + Int32(group * 4)
                            rows = []
                            for j in cutlass.range_constexpr(4):
                                if cutlass.const_expr(read_locators_from_smem):
                                    locator = self.page_offsets_kv.page_id(
                                        grouped_tile_idx,
                                        local_tile_idx,
                                        first_frag + Int32(j),
                                    )
                                else:
                                    locator = Int32(page_ids[group * 4 + j])
                                row_token = locator
                                if cutlass.const_expr(
                                    not self.page_offsets_kv.stages_flat_token_offsets
                                ):
                                    row_token, _ = decode_native_page_locator(
                                        cfg, locator, logical_h_k_idx
                                    )
                                rows.append(row_token >> Int32(frag_shift))
                            cp_async_bulk_tensor_2d_gather4(
                                stage_base.subview(
                                    first_frag
                                    * Int32(cfg.nvfp4_interleaved_fragment_bytes)
                                ),
                                tma_desc,
                                Int32(0),
                                tuple(rows),
                                stage_info.barrier,
                            )
                elif cutlass.const_expr(
                    cfg.uses_keeps_transformed_kv
                    and read_locators_from_smem
                    and pages_per_warp <= 32
                ):
                    # The Keeps raw ring (NVFP4 payload rows plus scales, or
                    # one E4M3 band) issues its fragments lane-parallel: lane l
                    # of each active load warp copies fragment l of the warp's
                    # share, so one pass issues every copy instead of a serial
                    # locator-read-and-issue loop on one elected lane.
                    lane = cute.arch.lane_idx()
                    issue = lane < Int32(pages_per_warp)
                    share_rank = load_warp_rank
                    if cutlass.const_expr(active_load_warps < cfg.load_num_warps):
                        issue = issue & (load_warp_rank < Int32(active_load_warps))
                        # Idle warps take the last active warp's share, so their
                        # discarded locator reads stay inside this tile.
                        share_rank = cutlass.min(
                            load_warp_rank, Int32(active_load_warps - 1)
                        )
                    page_frag = share_rank * Int32(pages_per_warp) + (
                        lane % Int32(pages_per_warp)
                    )
                    locator = self.page_offsets_kv.page_id(
                        grouped_tile_idx, local_tile_idx, page_frag
                    )
                    token_offset, physical_page = decode_native_page_locator(
                        cfg, locator
                    )
                    if cutlass.const_expr(cfg.use_nvfp4_interleaved_kv):
                        smem_page_offset = page_frag * Int32(
                            cfg.nvfp4_interleaved_fragment_bytes
                        )
                        head_dim_coord = Int32(0)
                    elif cutlass.const_expr(cfg.use_nvfp4_kv):
                        # Packed E2M1: two channels per byte.
                        smem_page_offset = page_frag * Int32(
                            cfg.num_tokens_per_page * (head_dim_stage // 2)
                        )
                        head_dim_coord = Int32(head_dim_stage_offset // 2)
                    else:
                        # E4M3 bands: one byte per channel, one 128-channel
                        # SW128 band per raw stage.
                        smem_page_offset = page_frag * Int32(
                            cfg.num_tokens_per_page * head_dim_stage
                        )
                        head_dim_coord = Int32(head_dim_stage_offset)
                    cp_async_bulk_tensor_4d_shared_cta_global_lane(
                        stage_base.subview(smem_page_offset),
                        tma_desc,
                        (head_dim_coord, token_offset, logical_h_k_idx, physical_page),
                        stage_info.barrier,
                        issue,
                    )
                    if cutlass.const_expr(cfg.uses_nvfp4_scale_gather4):
                        # Lanes 4k..4k+3 hold four consecutive fragments of
                        # the warp's share; lane 4k gathers their flat scale
                        # rows (FmhaDecodeConfig.uses_nvfp4_scale_gather4).
                        # A -1 locator decodes to page -1, so its row is
                        # negative and the copy zero-fills it.
                        subpages = (
                            cfg.effective_storage_tokens_per_page
                            // cfg.num_tokens_per_page
                        )
                        frag_shift = cfg.num_tokens_per_page.bit_length() - 1
                        assert cfg.num_tokens_per_page == 1 << frag_shift
                        sf_row = (
                            physical_page * Int32(cfg.flat_nvfp4_scale_num_heads)
                            + logical_h_k_idx
                        ) * Int32(subpages) + (token_offset >> Int32(frag_shift))
                        sf_rows = [sf_row]
                        for j in cutlass.range_constexpr(1, 4):
                            sf_rows.append(
                                cute.arch.shuffle_sync(
                                    sf_row, (lane + Int32(j)) & Int32(31)
                                )
                            )
                        cp_async_bulk_tensor_2d_gather4_lane(
                            sf_stage_base.subview(page_frag * sf_page_elems),
                            sf_desc,
                            Int32(0),
                            tuple(sf_rows),
                            stage_info.barrier,
                            issue & ((lane & Int32(3)) == Int32(0)),
                        )
                    elif cutlass.const_expr(cfg.uses_nvfp4_scale_tensors):
                        cp_async_bulk_tensor_4d_shared_cta_global_lane(
                            sf_stage_base.subview(page_frag * sf_page_elems),
                            sf_desc,
                            (
                                Int32(0),
                                token_offset // Int32(cfg.sf_tma_reshape_factor),
                                logical_h_k_idx,
                                physical_page,
                            ),
                            stage_info.barrier,
                            issue,
                        )
                elif cutlass.const_expr(
                    cfg.load_num_warps == 1
                ) or load_warp_rank < Int32(active_load_warps):
                    for local_page_idx in cutlass.range_constexpr(pages_per_warp):
                        page_frag = local_page_idx
                        if cutlass.const_expr(cfg.load_num_warps > 1):
                            page_frag = load_warp_rank * Int32(pages_per_warp) + Int32(
                                local_page_idx
                            )
                        if cutlass.const_expr(read_locators_from_smem):
                            locator = self.page_offsets_kv.page_id(
                                grouped_tile_idx, local_tile_idx, page_frag
                            )
                        else:
                            locator = Int32(page_ids[page_frag])
                        token_offset, physical_page = decode_native_page_locator(
                            cfg, locator
                        )
                        # Packed E2M1 stores two head-dimension values per byte.
                        smem_page_offset = Int32(
                            page_frag
                            * cfg.num_tokens_per_page
                            * (
                                head_dim_stage // 2
                                if cfg.uses_packed_nvfp4_raw_payload
                                else head_dim_stage
                            )
                        )
                        head_dim_coord = Int32(
                            head_dim_stage_offset // 2
                            if cfg.uses_packed_nvfp4_raw_payload
                            else head_dim_stage_offset
                        )
                        if cutlass.const_expr(cfg.use_nvfp4_interleaved_kv):
                            # One copy stages the fragment's complete rows,
                            # payload and scales, into a 128-byte-aligned slot.
                            smem_page_offset = page_frag * Int32(
                                cfg.nvfp4_interleaved_fragment_bytes
                            )
                            head_dim_coord = Int32(0)
                        if cutlass.const_expr(cfg.use_whole_tile_nvfp4_raw_stage):
                            # Whole-tile stage: one D128 slice box per slice
                            # into tile-contiguous slice blocks, so every block
                            # keeps the per-slice row layout (packed or P64).
                            # Packed boxes index bytes, P64 boxes FP4 lanes;
                            # both equal one slice row in SMEM elements.
                            slice_row = cfg.raw_nvfp4_slice_row_elems
                            for slice_idx in cutlass.range_constexpr(
                                cfg.num_head_dim_stages_kv
                            ):
                                cp_async_bulk_tensor_4d_shared_cta_global_predicated(
                                    stage_base.subview(
                                        Int32(slice_idx * cfg.raw_nvfp4_slice_bytes)
                                        + page_frag
                                        * Int32(cfg.num_tokens_per_page * slice_row)
                                    ),
                                    tma_desc,
                                    (
                                        Int32(slice_idx * slice_row),
                                        token_offset,
                                        logical_h_k_idx,
                                        physical_page,
                                    ),
                                    stage_info.barrier,
                                )
                        else:
                            cp_async_bulk_tensor_4d_shared_cta_global_predicated(
                                stage_base.subview(smem_page_offset),
                                tma_desc,
                                (
                                    head_dim_coord,
                                    token_offset,
                                    logical_h_k_idx,
                                    physical_page,
                                ),
                                stage_info.barrier,
                            )
                        # Scale factors for the same page use the same transaction
                        # barrier as the packed K/V payload, one box per fragment
                        # (see FmhaDecodeConfig.sf_tma_reshape_factor).
                        assert not cfg.uses_nvfp4_scale_gather4
                        if cutlass.const_expr(cfg.uses_nvfp4_scale_tensors):
                            cp_async_bulk_tensor_4d_shared_cta_global_predicated(
                                sf_stage_base.subview(page_frag * sf_page_elems),
                                sf_desc,
                                (
                                    Int32(0),
                                    token_offset // Int32(cfg.sf_tma_reshape_factor),
                                    logical_h_k_idx,
                                    physical_page,
                                ),
                                stage_info.barrier,
                            )
            else:
                # 128B TMA swizzling permits 64 columns per copy for 16-bit K/V.
                # Store each chunk as a separate slab matching the tcgen05 layout.
                chunk_hd = min(head_dim_stage, 128 // cfg.kv_dtype_bytes)
                num_head_dim_tma_chunks = head_dim_stage // chunk_hd
                tile_chunk_elems = chunk_hd * cfg.tile_size_kv
                page_chunk_elems = chunk_hd * cfg.num_tokens_per_page
                stage_base = self.stage_base(stage_info)
                if cutlass.const_expr(cfg.uses_scattered_page_route):
                    assert cached_page_ids is None
                    grouped_tile_idx = self.maybe_runtime_tile_idx(
                        stage_info, local_tile_idx
                    )
                    issue_sparse_page_copies(
                        cfg,
                        self.page_offsets_kv,
                        stage_base,
                        tma_desc,
                        stage_info.barrier,
                        grouped_tile_idx,
                        local_tile_idx,
                        logical_h_k_idx,
                        head_dim_stage,
                        head_dim_stage_offset,
                    )
                    return
                if cutlass.const_expr(cached_page_ids is None):
                    # Resolve the tile on every lane before the elected-lane
                    # branch. The release compiler rejects a local that is
                    # materialized only on the elected dynamic path.
                    grouped_tile_idx = self.maybe_runtime_tile_idx(
                        stage_info, local_tile_idx
                    )
                if prims.elect_sync():
                    if cutlass.const_expr(cached_page_ids is None):
                        page_ids = self.page_offsets_kv.page_ids(
                            grouped_tile_idx, local_tile_idx
                        )
                    else:
                        page_ids = cached_page_ids
                    # Consume each cached page ID across every head-dimension
                    # chunk before advancing. The copies are independent, and
                    # this order bounds coordinate live ranges in the unrolled
                    # TMA sequence for every supported page size.
                    for page_frag in cutlass.range_constexpr(page_fragments):
                        token_offset, physical_page = decode_native_page_locator(
                            cfg, Int32(page_ids[page_frag])
                        )
                        for chunk_idx in cutlass.range_constexpr(
                            num_head_dim_tma_chunks
                        ):
                            local_head_dim_offset = chunk_idx * chunk_hd
                            global_head_dim_offset = (
                                head_dim_stage_offset + local_head_dim_offset
                            )
                            local_tile_offset = chunk_idx * tile_chunk_elems
                            smem_page_offset = Int32(
                                local_tile_offset + page_frag * page_chunk_elems
                            )
                            prims.cp_async_bulk_tensor_shared_cta_global(
                                stage_base.subview(smem_page_offset),
                                tma_desc,
                                (
                                    Int32(global_head_dim_offset),
                                    token_offset,
                                    logical_h_k_idx,
                                    physical_page,
                                ),
                                stage_info.barrier,
                            )
        elif cutlass.const_expr(cfg.k_dtype.width == 8 and cfg.v_dtype.width == 8):
            # Dense byte-wide path: one tensor TMA loads the whole K or V tile.
            tile_idx = self.maybe_runtime_tile_idx(stage_info, local_tile_idx)
            tile_offset = tile_idx * Int32(cfg.tile_size_kv)
            if prims.elect_sync():
                stage_base = self.stage_base(stage_info)
                prims.cp_async_bulk_tensor_shared_cta_global(
                    stage_base,
                    tma_desc,
                    (
                        Int32(head_dim_stage_offset),
                        tile_offset,
                        logical_h_k_idx,
                        logical_b_idx,
                    ),
                    stage_info.barrier,
                )
        else:
            # Dense 16-bit path: issue 64-column TMA chunks for this staged
            # head-dim slice.
            chunk_hd = min(head_dim_stage, 64)
            num_chunks = head_dim_stage // chunk_hd
            tile_chunk_elems = chunk_hd * cfg.tile_size_kv
            tile_idx = self.maybe_runtime_tile_idx(stage_info, local_tile_idx)
            tile_offset = tile_idx * Int32(cfg.tile_size_kv)
            # Keep the Array type stable across the elected-lane control-flow join.
            stage_base = self.stage_base(stage_info)
            if prims.elect_sync():
                for chunk_idx in cutlass.range_constexpr(num_chunks):
                    local_head_dim_offset = chunk_idx * chunk_hd
                    global_head_dim_offset = (
                        head_dim_stage_offset + local_head_dim_offset
                    )
                    smem_offset = chunk_idx * tile_chunk_elems
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        stage_base.subview(smem_offset),
                        tma_desc,
                        (
                            Int32(global_head_dim_offset),
                            tile_offset,
                            logical_h_k_idx,
                            logical_b_idx,
                        ),
                        stage_info.barrier,
                    )

    @cute.jit
    def producer_load_kv_tile_256(
        self,
        stage_info: StageInfo,
        tma_desc: cutlass.Pointer,
        local_tile_idx: Int32,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        kv_kind: Constexpr[int],
        cached_page_ids: cutlass.Array | None,
        sparse_kv_metadata: "SmemBlockSparseKvMetadataResource | None",
    ) -> None:
        """Stage one KV256 tile in the physical 2x2-datapath layout.

        The public decode TensorMaps expose KV64 (or one smaller page)
        fragments. K places semantic KV64 blocks in physical order
        ``(0, 2, 1, 3)`` while V keeps semantic block order with adjacent
        head-dim chunks. A chunk is one swizzled 128-byte row: 64 two-byte or
        128 one-byte elements. Dense and paged profiles derive those fragments
        from one contiguous tile; block-sparse profiles consume four prepared
        KV64 origins retained by the instruction-local metadata resource.
        """
        cfg = self.cfg
        chunk_hd = min(cfg.headdim, cfg.kv_swizzle_row_elems)
        num_chunks = cfg.headdim // chunk_hd
        grouped_tile_idx = Int32(0)
        if cutlass.const_expr(not cfg.use_block_sparse):
            grouped_tile_idx = self.maybe_runtime_tile_idx(stage_info, local_tile_idx)
        stage_base = self.stage_base(stage_info)

        if prims.elect_sync():
            # Only the elected TMA issuer needs page IDs. In particular,
            # page16/KV256 otherwise makes all 32 load-warp lanes repeat four
            # vector loads for the same 16-entry page fragment.
            dense_page_ids = cached_page_ids
            if cutlass.const_expr(
                cfg.use_paged_kv
                and not cfg.use_block_sparse
                and cached_page_ids is None
            ):
                assert self.page_offsets_kv is not None
                dense_page_ids = self.page_offsets_kv.page_ids(
                    grouped_tile_idx, local_tile_idx
                )
            # Select the logical source before the constexpr 4 x 2 loop so K/V
            # and summary routes retain one physical KV256 staging body.
            route_tma_desc = tma_desc
            if cutlass.const_expr(cfg.use_block_sparse):
                sparse_tma_desc = (
                    self.tma_desc_v_atom
                    if cutlass.const_expr(kv_kind == KV_KIND_V)
                    else self.tma_desc_k_atom
                )
                assert sparse_tma_desc is not None
                route_tma_desc = sparse_tma_desc
                if cutlass.const_expr(cfg.use_block_sparse_proxy_routes):
                    assert sparse_kv_metadata is not None
                    summary_tma_desc = (
                        self.tma_desc_v_summary_atom
                        if cutlass.const_expr(kv_kind == KV_KIND_V)
                        else self.tma_desc_k_summary_atom
                    )
                    assert summary_tma_desc is not None
                    route_is_proxy = sparse_kv_metadata.route_is_proxy()
                    route_tma_desc = (
                        summary_tma_desc if route_is_proxy else sparse_tma_desc
                    )
            # Keep two retained route origins ahead of the copies. A copy may
            # write SMEM, so the compiler keeps a later origin load behind it;
            # loading each origin right before its copies would serialize every
            # block's copies behind its own SMEM load.
            route_coord = None
            next_route_coord = None
            if cutlass.const_expr(cfg.use_block_sparse):
                assert sparse_kv_metadata is not None
                route_coord = sparse_kv_metadata.route_tma_coordinate(
                    Int32(0), logical_b_idx
                )
                next_route_coord = sparse_kv_metadata.route_tma_coordinate(
                    Int32(1), logical_b_idx
                )
            for semantic_block in cutlass.range_constexpr(4):
                token_coord = Int32(0)
                storage_coord = logical_b_idx
                if cutlass.const_expr(cfg.use_block_sparse):
                    token_coord, storage_coord = route_coord
                    route_coord = next_route_coord
                    if cutlass.const_expr(semantic_block + 2 < 4):
                        next_route_coord = sparse_kv_metadata.route_tma_coordinate(
                            Int32(semantic_block + 2), logical_b_idx
                        )
                physical_block = semantic_block
                if cutlass.const_expr(kv_kind == KV_KIND_K):
                    physical_block = KV_TILE_256_K_SLOT_FOR_SEMANTIC_ATOM[
                        semantic_block
                    ]
                for dim_chunk in cutlass.range_constexpr(num_chunks):
                    if cutlass.const_expr(kv_kind == KV_KIND_K):
                        block_base = (
                            dim_chunk * cfg.tile_size_kv * chunk_hd
                            + physical_block * 64 * chunk_hd
                        )
                    else:
                        block_base = (
                            semantic_block * cfg.headdim * 64
                            + dim_chunk * 64 * chunk_hd
                        )

                    if cutlass.const_expr(cfg.use_block_sparse):
                        prims.cp_async_bulk_tensor_shared_cta_global(
                            stage_base.subview(block_base),
                            route_tma_desc,
                            (
                                Int32(dim_chunk * chunk_hd),
                                token_coord,
                                logical_h_k_idx,
                                storage_coord,
                            ),
                            stage_info.barrier,
                        )
                    elif cutlass.const_expr(cfg.use_paged_kv):
                        fragment_tokens = min(cfg.num_tokens_per_page, 64)
                        fragments_per_block = 64 // fragment_tokens
                        for fragment in cutlass.range_constexpr(fragments_per_block):
                            token_in_tile = (
                                semantic_block * 64 + fragment * fragment_tokens
                            )
                            logical_page = token_in_tile // cfg.num_tokens_per_page
                            token_in_page = token_in_tile % cfg.num_tokens_per_page
                            assert dense_page_ids is not None
                            page_locator = Int32(dense_page_ids[logical_page])
                            token_offset, physical_page = decode_native_page_locator(
                                cfg, page_locator
                            )
                            smem_offset = (
                                block_base + fragment * fragment_tokens * chunk_hd
                            )
                            prims.cp_async_bulk_tensor_shared_cta_global(
                                stage_base.subview(smem_offset),
                                tma_desc,
                                (
                                    Int32(dim_chunk * chunk_hd),
                                    token_offset + Int32(token_in_page),
                                    logical_h_k_idx,
                                    physical_page,
                                ),
                                stage_info.barrier,
                            )
                    else:
                        tile_offset = grouped_tile_idx * Int32(cfg.tile_size_kv)
                        prims.cp_async_bulk_tensor_shared_cta_global(
                            stage_base.subview(block_base),
                            tma_desc,
                            (
                                Int32(dim_chunk * chunk_hd),
                                tile_offset + Int32(semantic_block * 64),
                                logical_h_k_idx,
                                logical_b_idx,
                            ),
                            stage_info.barrier,
                        )

    @cute.jit
    def sf_stage_base(self, stage_idx: Int32) -> cutlass.Array:
        # Uint8 base pointer for the NVFP4 scale-factor slice of one stage.
        sf_stage_elems = Int32(self.cfg.smem_kv_sf_tile_bytes)
        return self.smem_base_kv_sf.subview(stage_idx * sf_stage_elems)

    @cute.jit
    def stage_base(self, stage_info: StageInfo) -> cutlass.Array:
        """Return the SMEM base for the current shared K/V pipeline stage."""
        # Return the base pointer for the producer stage selected by TS.
        # return self.smem_base_kv.subview(
        #     stage_info.stage_idx * self.cfg.smem_kv_tile_elements
        # )
        stage_elems = self.cfg.smem_kv_storage_tile_bytes // self.cfg.kv_dtype_bytes
        return self.smem_base_kv.subview(stage_info.stage_idx * stage_elems)

    @consumer_work(returns=v_desc_0_slot)
    @cute.jit
    def v_desc_0(self, stage_info: StageInfo) -> prims.Tcgen05SmemDesc:
        """Publish the first V descriptor consumed by PV MMA."""
        # ConsWork: expose the committed shared-ring V stage for PV instance 0.
        return self.build_kv_desc(stage_info, KV_KIND_V)

    @consumer_work(returns=v_desc_1_slot)
    @cute.jit
    def v_desc_1(self, stage_info: StageInfo) -> prims.Tcgen05SmemDesc:
        """Publish the second V descriptor consumed by PV MMA."""
        # ConsWork: expose the committed shared-ring V stage for PV instance 1.
        return self.build_kv_desc(stage_info, KV_KIND_V)


@dataclass(kw_only=True)
class SmemQResource(DecodeGenResourceBase):
    """Q tile in SMEM. Loaded once in HEAD."""

    # Static configuration
    cfg: Constexpr[FmhaDecodeConfig] = None
    q_desc_slot: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    task_local_specs: ClassVar[tuple[tuple, ...]] = (
        (
            "q_desc_slot",
            prims.Tcgen05SmemDesc,
            prims.Tcgen05SmemDesc(0),
            "SMEM descriptor for the staged Q tile.",
        ),
    )

    # Runtime scalars
    b_idx: Int32 = None
    h_k_idx: Int32 = None
    q_group_idx: Int32 = None
    q_token_offset: Int32 = None
    seq_len_q: Int32 = None

    # GMEM pointers and tensors
    tma_desc_q: cutlass.Pointer | None = None

    # Allocations
    alloc: Constexpr[SmemAllocation | None] = None

    # Per-task state
    q_descs: cutlass.Array = None
    smem_base_q: cutlass.Array = None

    @cute.jit
    def complete_grouped_q_padding(self, stage_info: StageInfo) -> None:
        """Credit the Q tile rows not covered by the configured TMA box."""
        cfg = self.cfg
        if cutlass.const_expr(
            cfg.groups_tokens_heads_q and cfg.q_manual_padding_rows > 0
        ):
            padding_bytes = (
                cfg.q_manual_padding_rows * cfg.smem_q_head_dim * cfg.q_dtype_bytes
            )
            prims.mbarrier_complete_tx(stage_info.barrier, Int32(padding_bytes))

    @cute.jit
    def create_initial_task_locals(
        self, context: ResourceContext | None = None
    ) -> ResourceVars:
        """Bind Q SMEM and build per-stage descriptors for producer/consumer use."""
        if cutlass.const_expr(context is not None and context.smem_base is not None):
            # Bind the Q SMEM allocation and create one tcgen05 descriptor per
            # pipeline stage. Q is loaded in HEAD and reused by all BMM1 calls.
            self.smem_base_q = cutlass.Array(
                context.smem_base.data_ptr() + self.alloc.offset,
                dtype=self.cfg.q_dtype,
                shape=(self.cfg.smem_q_tile_elements * self.cfg.q_stages,),
                addrspace=3,
            )
            self.q_descs = cutlass.Array(
                cutlass.Int64,
                self.cfg.q_stages,
                space=cutlass.AddressSpace.rmem,
                alignment=8,
            )
            stage_elems = self.cfg.smem_q_tile_elements
            q_head_dim_partition = min(self.cfg.headdim, 64)
            # 16-bit Q uses two 64-column TMA loads for headDim=128. FP8 Q
            # uses a descriptor stride based on the actual MMA K-major swizzle.
            q_leading_bytes = Int32(
                self.cfg.tile_size_q * q_head_dim_partition * self.cfg.q_dtype_bytes
            )
            leading_byte_offset = q_leading_bytes
            stride_byte_offset = Int32(1024)
            if cutlass.const_expr(self.cfg.q_dtype_bytes == 1):
                q_head_dim_stage = min(self.cfg.head_dim_kv_stage, 128)
                q_tile_bytes = Int32(
                    self.cfg.tile_size_q * q_head_dim_stage * self.cfg.q_dtype_bytes
                )
                leading_byte_offset = q_tile_bytes
                stride_byte_offset = Int32(
                    major_k_stride_bytes(
                        self.cfg.q_dtype_bytes, self.cfg.smem_q_head_dim
                    )
                )
            for stage_idx in cutlass.range_constexpr(self.cfg.q_stages):
                # Advance the base address for each stage while preserving the
                # same swizzled layout parameters.
                smem_ptr = self.smem_base_q.subview(stage_idx * stage_elems)
                self.q_descs[stage_idx] = prims.Tcgen05SmemDesc.build(
                    smem_ptr,
                    leading_byte_offset=leading_byte_offset,
                    stride_byte_offset=stride_byte_offset,
                    layout=qkv_smem_swizzle(self.cfg),
                )
        return {"q_desc": cutlass.Int64(0)}

    @cute.jit
    def create_work_tile_task_locals(
        self, context: ResourceContext | None = None
    ) -> ResourceVars:
        """Provide the per-work-tile Q descriptor slot."""
        _ = context
        return {"q_desc": cutlass.Int64(0)}

    @cute.jit
    def current_consumer_q_desc(self) -> prims.Tcgen05SmemDesc:
        """Return Q's just-waited stage without creating a routed task local.

        Packed persistent skipping guards the complete data path. Routing a Q
        descriptor from guarded HEAD into LOOP would make that descriptor a
        cross-region task local. Q's advance-on-wait pipeline already records
        the selected stage in ``consumer_work_stage``, so QK work can derive
        the same descriptor directly from the shared resource state.
        """
        stage_idx = Int32(consumer_work_stage(self))
        return prims.Tcgen05SmemDesc(self.q_descs[stage_idx])

    def get_smem_requirements(self) -> list[SmemAllocation]:
        """Allocate one staged Q tile buffer per Q pipeline stage."""
        if self.alloc is None:
            self.alloc = SmemAllocation(
                name=f"{self.name}",
                size_bytes=self.cfg.smem_q_tile_bytes * self.cfg.q_stages,
                alignment=self.cfg.stensor_align,
            )
        return [self.alloc]

    def get_tmem_requirements(self) -> list[TmemAllocation]:
        """Q staging uses SMEM only."""
        return []

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_descriptor_state(self, stage_info: StageInfo) -> None:
        """Initialize Q consumer-side descriptor state."""
        # ConsAuxWork: create the same descriptor slots on the MMA side so
        # q_desc() can return the stage committed by LoadTask.
        self.create_initial_task_locals(stage_info.context)

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_load_state(self, stage_info: StageInfo) -> None:
        """Initialize Q producer-side SMEM pointers and descriptors."""
        # ProdAuxWork: bind the Q SMEM allocation and precompute descriptor
        # bases before the load task starts issuing TMA copies.
        self.create_initial_task_locals(stage_info.context)

    def init_placeholder_state(self) -> None:
        """Create placeholder Q SMEM and descriptor state for static analysis."""
        self.smem_base_q = placeholder_smem_array(
            self.cfg.q_dtype,
            self.cfg.smem_q_tile_elements * self.cfg.q_stages,
        )
        self.q_descs = placeholder_local_array(
            cutlass.Int64, self.cfg.q_stages, alignment=8
        )

    @cute.jit
    def permute_q_head_dim_pairs(self, stage_idx: Int32) -> None:
        """Reorder every 8-byte head-dim group of the Q stage to even-then-odd.

        Matches the packed K converter's TMEM order (see
        ``use_permuted_packed_k_order``). Groups are 8-byte aligned and the
        128B swizzle moves whole 16-byte chunks, so the in-place permute is
        layout independent. Runs once per Q load on the MMA warp, then
        publishes the generic stores to the async (tcgen05) proxy.
        """
        cfg = self.cfg
        stage_bytes = cfg.smem_q_tile_elements * cfg.q_dtype_bytes
        assert stage_bytes % (8 * 32) == 0
        words = cutlass.Array(
            self.smem_base_q.data_ptr(),
            dtype=Int32,
            shape=(stage_bytes * cfg.q_stages // 4,),
            addrspace=3,
        )
        lane = cute.arch.lane_idx()
        stage_word_base = stage_idx * Int32(stage_bytes // 4)
        for i in cutlass.range_constexpr(stage_bytes // (8 * 32)):
            w = stage_word_base + (Int32(i * 32) + lane) * Int32(2)
            lo = words[w]
            hi = words[w + Int32(1)]
            words[w] = cute.arch.inline_ptx(
                "prmt.b32 {$w0}, {$r0}, {$r1}, 0x6420;",
                write_only_types=[Int32],
                read_only_args=[lo, hi],
            )
            words[w + Int32(1)] = cute.arch.inline_ptx(
                "prmt.b32 {$w0}, {$r0}, {$r1}, 0x7531;",
                write_only_types=[Int32],
                read_only_args=[lo, hi],
            )
        cute.arch.sync_warp()
        prims.fence_proxy(
            kind=prims.Proxy.ASYNC_SHARED,
            space=prims.SharedSpace.shared_cta,
        )

    @consumer_work(returns=q_desc_slot)
    @cute.jit
    def q_desc(self, stage_info: StageInfo) -> prims.Tcgen05SmemDesc:
        """Build Q SMEM descriptor for tcgen05 MMA B operand."""
        # ConsWork: return the descriptor for the stage LoadTask committed.
        if cutlass.const_expr(self.cfg.uses_permuted_packed_k_order):
            self.permute_q_head_dim_pairs(Int32(stage_info.stage_idx))
        q_desc = prims.Tcgen05SmemDesc(self.q_descs[Int32(stage_info.stage_idx)])
        return q_desc

    @cute.jit
    def tma_coords(
        self,
        logical_q_group_idx: Int32,
        logical_h_k_idx: Int32,
        logical_b_idx: Int32,
        head_dim_offset: Int32,
    ) -> tuple[Int32, ...]:
        """Map a logical Q CTA to token-major tensor-map coordinates."""
        cfg = self.cfg
        if cutlass.const_expr(cfg.use_variable_seqlens_q):
            if cutlass.const_expr(cfg.groups_tokens_heads_q):
                token_idx = logical_q_group_idx * Int32(cfg.q_tokens_per_cta)
                global_head_idx = logical_h_k_idx * Int32(cfg.heads_q_per_kv)
            else:
                head_ctas_per_token = Int32(
                    (cfg.heads_q_per_kv + cfg.tile_size_q - 1) // cfg.tile_size_q
                )
                token_idx = logical_q_group_idx // head_ctas_per_token
                head_cta_idx = logical_q_group_idx - token_idx * head_ctas_per_token
                global_head_idx = logical_h_k_idx * Int32(
                    cfg.heads_q_per_kv
                ) + head_cta_idx * Int32(cfg.tile_size_q)
            return (
                head_dim_offset,
                global_head_idx,
                self.q_token_offset + token_idx,
            )

        if cutlass.const_expr(cfg.uses_nontrivial_grouped_q_layout):
            token_idx = logical_q_group_idx * Int32(cfg.q_tokens_per_cta)
            return (
                head_dim_offset,
                Int32(0),
                logical_h_k_idx,
                token_idx,
                logical_b_idx,
            )

        if cutlass.const_expr(cfg.fixed_seqlen and cfg.max_seq_len_q == 1):
            return (
                head_dim_offset,
                logical_q_group_idx * Int32(cfg.tile_size_q),
                logical_h_k_idx,
                Int32(0),
                logical_b_idx,
            )

        head_ctas_per_token = Int32(
            (cfg.heads_q_per_kv + cfg.tile_size_q - 1) // cfg.tile_size_q
        )
        token_idx = logical_q_group_idx // head_ctas_per_token
        head_cta_idx = logical_q_group_idx - token_idx * head_ctas_per_token
        return (
            head_dim_offset,
            head_cta_idx * Int32(cfg.tile_size_q),
            logical_h_k_idx,
            token_idx,
            logical_b_idx,
        )

    @producer_work
    @cute.jit
    def tma_load(self, stage_info: StageInfo) -> None:
        """TMA load the current staged Q tile from GMEM to SMEM."""
        cfg = self.cfg
        # ProdWork: issue the Q TMA copies for the current pipeline stage. The
        # pipeline barrier in stage_info is the handoff to the MMA consumer.
        # Resolve logical coordinates from the work tile when persistent
        # scheduling is active; otherwise use the static launch values.
        logical_h_k_idx, logical_b_idx = logical_head_batch(
            stage_info, self.h_k_idx, self.b_idx
        )
        logical_q_group_idx = resolve_logical_q_group_idx(
            cfg, stage_info, self.q_group_idx
        )
        # Select the SMEM stage owned by this producer fire. The TS pipeline
        # barrier attached to stage_info protects this stage until QK consumes it.
        stage_elems = cfg.smem_q_tile_elements
        stage_base = self.smem_base_q.subview(stage_info.stage_idx * stage_elems)
        if cutlass.const_expr(cfg.q_dtype_bytes == 1):
            if is_load_task_warp_leader(cfg):
                if cutlass.const_expr(cfg.headdim <= 128):
                    # FP8 with one head-dim stage is one tensor copy into the
                    # complete staged Q tile.
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        stage_base,
                        self.tma_desc_q,
                        self.tma_coords(
                            logical_q_group_idx,
                            logical_h_k_idx,
                            logical_b_idx,
                            Int32(0),
                        ),
                        stage_info.barrier,
                    )
                else:
                    # FP8 stages Q by head slices; TMA zero-fills a partial
                    # final slice while completing the full transaction.
                    q_chunk_dim = 128
                    for q_chunk_idx in cutlass.range_constexpr(
                        cfg.smem_q_head_dim // q_chunk_dim
                    ):
                        head_dim_offset = q_chunk_idx * q_chunk_dim
                        smem_offset = head_dim_offset * cfg.tile_size_q
                        prims.cp_async_bulk_tensor_shared_cta_global(
                            stage_base.subview(smem_offset),
                            self.tma_desc_q,
                            self.tma_coords(
                                logical_q_group_idx,
                                logical_h_k_idx,
                                logical_b_idx,
                                Int32(head_dim_offset),
                            ),
                            stage_info.barrier,
                        )
                self.complete_grouped_q_padding(stage_info)
        else:
            # 16-bit Q is staged in 64-column chunks so the SMEM layout
            # matches the tcgen05 descriptor swizzle for H64/H128/H256.
            chunk_hd = min(cfg.headdim, 64)
            num_chunks = cfg.headdim // chunk_hd
            chunk_elems = chunk_hd * cfg.tile_size_q
            if prims.elect_sync():
                # Distribute D64 chunks across as many load-task warps as Q can
                # use. Any additional K/V loader warps remain idle because
                # each Q chunk must be issued exactly once.
                q_chunk_begin = 0
                q_chunk_count = num_chunks
                issues_q_chunk = cutlass.Boolean(True)
                if cutlass.const_expr(cfg.load_num_warps > 1):
                    assert cfg.headdim in (64, 128, 192, 256)
                    q_issuer_warps = min(num_chunks, cfg.load_num_warps)
                    assert num_chunks % q_issuer_warps == 0
                    load_warp_rank = load_task_warp_rank(cfg)
                    q_chunk_count = num_chunks // q_issuer_warps
                    q_chunk_begin = load_warp_rank * Int32(q_chunk_count)
                    issues_q_chunk = load_warp_rank < Int32(q_issuer_warps)
                for local_chunk_idx in cutlass.range_constexpr(q_chunk_count):
                    if issues_q_chunk:
                        chunk_idx = Int32(q_chunk_begin + local_chunk_idx)
                        head_dim_offset = chunk_idx * chunk_hd
                        smem_offset = chunk_idx * chunk_elems
                        prims.cp_async_bulk_tensor_shared_cta_global(
                            stage_base.subview(smem_offset),
                            self.tma_desc_q,
                            self.tma_coords(
                                logical_q_group_idx,
                                logical_h_k_idx,
                                logical_b_idx,
                                Int32(head_dim_offset),
                            ),
                            stage_info.barrier,
                        )
                if cutlass.const_expr(cfg.load_num_warps == 1) or load_task_warp_rank(
                    cfg
                ) == Int32(0):
                    self.complete_grouped_q_padding(stage_info)


@cute.jit
def cp_async_bulk_tensor_2d_gather4(
    dst_mem: cutlass.Array,
    tma_desc: cutlass.Pointer,
    column: Int32,
    rows: tuple[Int32, Int32, Int32, Int32],
    mbar: cutlass.Array,
) -> None:
    """Issue one 2-D TMA gather4 copy from the warp's elected lane.

    Copies the ``tma_desc`` box at ``column`` from each of four arbitrary row
    coordinates ``rows`` into consecutive box-sized slots at ``dst_mem``, and
    completes the copied bytes on ``mbar``. Interleaved NVFP4 uses one row per
    page fragment, so one copy stages four scattered fragments. This is inline
    PTX because the TMA copy helpers used here issue only ``tile`` mode, not
    ``tile::gather4``; like ``cp_async_bulk_tensor_4d_shared_cta_global_predicated``
    it predicates on ``elect_sync`` so each warp issues once.
    """
    r0, r1, r2, r3 = rows
    cute.arch.inline_ptx(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
        ".mbarrier::complete_tx::bytes "
        "[{$r0}], [{$r1}, {{$r3}, {$r4}, {$r5}, {$r6}, {$r7}}], [{$r2}];",
        read_only_args=[
            dst_mem.data_ptr().toint(cutlass.Int32),
            tma_desc.toint(cutlass.Int64),
            mbar.data_ptr().toint(cutlass.Int32),
            column,
            r0,
            r1,
            r2,
            r3,
        ],
        predicate=prims.elect_sync(),
    )


@cute.jit
def cp_async_bulk_tensor_2d_gather4_lane(
    dst_mem: cutlass.Array,
    tma_desc: cutlass.Pointer,
    column: Int32,
    rows: tuple[Int32, Int32, Int32, Int32],
    mbar: cutlass.Array,
    issue: cutlass.Boolean,
) -> None:
    """Issue one 2-D TMA gather4 copy from every lane whose ``issue`` is true.

    The lane-parallel form of ``cp_async_bulk_tensor_2d_gather4``: each
    issuing lane passes its own destination and four row coordinates.
    """
    r0, r1, r2, r3 = rows
    cute.arch.inline_ptx(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
        ".mbarrier::complete_tx::bytes "
        "[{$r0}], [{$r1}, {{$r3}, {$r4}, {$r5}, {$r6}, {$r7}}], [{$r2}];",
        read_only_args=[
            dst_mem.data_ptr().toint(cutlass.Int32),
            tma_desc.toint(cutlass.Int64),
            mbar.data_ptr().toint(cutlass.Int32),
            column,
            r0,
            r1,
            r2,
            r3,
        ],
        predicate=issue,
    )


@cute.jit
def cp_async_bulk_tensor_4d_shared_cta_global_lane(
    dst_mem: cutlass.Array,
    tma_desc: cutlass.Pointer,
    coordinates: tuple[Int32, Int32, Int32, Int32],
    mbar: cutlass.Array,
    issue: cutlass.Boolean,
) -> None:
    """Issue one 4-D TMA load from every lane whose ``issue`` is true.

    Unlike ``cp_async_bulk_tensor_4d_shared_cta_global_predicated``, each
    issuing lane passes its own destination and coordinates, so one warp
    instruction issues up to 32 independent copies.
    """
    c0, c1, c2, c3 = coordinates
    cute.arch.inline_ptx(
        "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[{$r0}], [{$r1}, {{$r3}, {$r4}, {$r5}, {$r6}}], [{$r2}];",
        read_only_args=[
            dst_mem.data_ptr().toint(cutlass.Int32),
            tma_desc.toint(cutlass.Int64),
            mbar.data_ptr().toint(cutlass.Int32),
            c0,
            c1,
            c2,
            c3,
        ],
        predicate=issue,
    )


@cute.jit
def cp_async_bulk_tensor_4d_shared_cta_global_predicated(
    dst_mem: cutlass.Array,
    tma_desc: cutlass.Pointer,
    coordinates: tuple[Int32, Int32, Int32, Int32],
    mbar: cutlass.Array,
) -> None:
    """Issue one 4-D TMA load without branching the producer warp."""
    c0, c1, c2, c3 = coordinates
    cute.arch.inline_ptx(
        "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[{$r0}], [{$r1}, {{$r3}, {$r4}, {$r5}, {$r6}}], [{$r2}];",
        read_only_args=[
            dst_mem.data_ptr().toint(cutlass.Int32),
            tma_desc.toint(cutlass.Int64),
            mbar.data_ptr().toint(cutlass.Int32),
            c0,
            c1,
            c2,
            c3,
        ],
        predicate=prims.elect_sync(),
    )


@cute.jit
def decode_native_page_locator(
    cfg: Constexpr[FmhaDecodeConfig],
    page_locator: Int32,
    kv_head: Int32 = 0,
) -> tuple[Int32, Int32]:
    """Return token/page TMA coordinates for one prepared locator."""
    if cutlass.const_expr(cfg.use_flat_native_kv_tma):
        # The prepared locator is the head-zero origin in the compact cache.
        # Keep the entire fragment OOB when adding a head offset to a sentinel.
        if cutlass.const_expr(cfg.flat_native_kv_num_heads > 1):
            head_fragments = (
                cfg.effective_storage_tokens_per_page // cfg.num_tokens_per_page
            )
            page_locator = (page_locator + kv_head * Int32(head_fragments)) | (
                page_locator >> Int32(31)
            )
        return page_locator * Int32(cfg.num_tokens_per_page), Int32(0)
    token_offset = Int32(0)
    physical_page = page_locator
    if cutlass.const_expr(cfg.has_storage_subpages):
        subpages_per_storage_page = (
            cfg.effective_storage_tokens_per_page // cfg.num_tokens_per_page
        )
        if cutlass.const_expr(
            subpages_per_storage_page > 0
            and subpages_per_storage_page & (subpages_per_storage_page - 1) == 0
        ):
            # Supported physical storage pages are powers of two. Decode their
            # locator with one arithmetic shift and mask. This
            # is also branch-free for the inert/padded -1 locator: arithmetic
            # right shift preserves physical_page=-1 while the masked token
            # offset remains in bounds, so TensorMap OOB zero-fill still
            # supplies the invalid fragment.
            locator_shift = subpages_per_storage_page.bit_length() - 1
            physical_page = page_locator >> Int32(locator_shift)
            subpage = page_locator & Int32(subpages_per_storage_page - 1)
            token_offset = subpage * Int32(cfg.num_tokens_per_page)
        else:
            physical_page = Int32(-1)
            if page_locator >= Int32(0):
                subpages_per_storage_page_i32 = Int32(subpages_per_storage_page)
                physical_page = page_locator // subpages_per_storage_page_i32
                subpage = page_locator - physical_page * subpages_per_storage_page_i32
                token_offset = subpage * Int32(cfg.num_tokens_per_page)
    return token_offset, physical_page


@cute.jit
def is_load_task_warp_leader(cfg: Constexpr[FmhaDecodeConfig]):
    """Elect one lane from the first warp of a possibly multi-warp task."""
    elected = prims.elect_sync()
    if cutlass.const_expr(cfg.load_num_warps == 1):
        return elected
    return elected and load_task_warp_rank(cfg) == Int32(0)


@cute.jit
def issue_sparse_page_copies(
    cfg: Constexpr[FmhaDecodeConfig],
    page_offsets: Constexpr,
    stage_base,
    tma_desc,
    barrier,
    tile_idx,
    local_tile_idx,
    kv_head,
    head_dim_stage: Constexpr[int],
    head_dim_stage_offset: Constexpr[int],
):
    """Issue physical page fragments through the selected loader schedule.

    The cache writer zero-fills page padding: full-fragment tail loads rely
    on this because score masking alone does not sanitize NaN/Inf in V.
    """
    chunk_hd = min(head_dim_stage, 128 if cfg.use_fp8_qkv else 64)
    chunks = head_dim_stage // chunk_hd
    fragments = cfg.tile_size_kv // cfg.num_tokens_per_page
    if cutlass.const_expr(
        cfg.uses_2d_flat_kv_tma and cfg.k_dtype == cfg.v_dtype == cutlass.BFloat16
    ):
        # Prefetch warp-owned locators before TMA issue and reuse each across
        # BF16's head chunks. Static indexing keeps the small array in registers.
        fragments_per_warp = fragments // cfg.load_num_warps
        warp = load_task_warp_rank(cfg)
        if prims.elect_sync():
            locators = cutlass.Array(
                Int32, (fragments_per_warp,), space=cutlass.AddressSpace.rmem
            )
            for i in cutlass.range_constexpr(fragments_per_warp):
                fragment = warp * Int32(fragments_per_warp) + Int32(i)
                locators[i] = page_offsets.page_id(tile_idx, local_tile_idx, fragment)
            for i in cutlass.range_constexpr(fragments_per_warp):
                fragment = warp * Int32(fragments_per_warp) + Int32(i)
                token_offset, _ = decode_native_page_locator(cfg, locators[i], kv_head)
                for chunk in cutlass.range_constexpr(chunks):
                    smem_offset = Int32(
                        chunk * chunk_hd * cfg.tile_size_kv
                    ) + fragment * Int32(chunk_hd * cfg.num_tokens_per_page)
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        stage_base.subview(smem_offset),
                        tma_desc,
                        (
                            Int32(head_dim_stage_offset + chunk * chunk_hd),
                            token_offset,
                        ),
                        barrier,
                    )
        return
    if cutlass.const_expr(cfg.uses_2d_flat_kv_tma):
        # A warp owns complete fragments across head planes. Its staged token
        # coordinate is uniform: expose that before election so both TMA copies
        # reuse uniform coordinates instead of serializing lane operands.
        # General addressing retains its lane-parallel decode. One-shot
        # kernels keep parallel shared loads to minimize startup latency.
        uniform_fragments_per_warp = fragments // cfg.load_num_warps
        uniform_warp = load_task_warp_rank(cfg)
        uniform_first_fragment = uniform_warp * Int32(uniform_fragments_per_warp)
        uniform_page_ptr = page_offsets.page_id_pointer(
            tile_idx, local_tile_idx, uniform_first_fragment
        )
        uniform_destination_ptr = stage_base.data_ptr(
            uniform_first_fragment * Int32(chunk_hd * cfg.num_tokens_per_page)
        )
        # Reuse a compact set of uniform address operands across fragments;
        # advance staged locators and SMEM destinations independently of the
        # scattered global coordinates. Head-plane copies stay unrolled.
        for _fragment_idx in cutlass.range(uniform_fragments_per_warp, unroll=1):
            uniform_token_offset = cute.arch.make_warp_uniform(
                Int32(uniform_page_ptr[0])
            )
            if prims.elect_sync():
                for head_chunk in cutlass.range_constexpr(chunks):
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        uniform_destination_ptr
                        + Int32(head_chunk * chunk_hd * cfg.tile_size_kv),
                        tma_desc,
                        (
                            Int32(head_dim_stage_offset + head_chunk * chunk_hd),
                            uniform_token_offset,
                        ),
                        barrier,
                    )
            uniform_page_ptr = uniform_page_ptr + Int32(1)
            uniform_destination_ptr = uniform_destination_ptr + Int32(
                chunk_hd * cfg.num_tokens_per_page
            )
        return
    copies = fragments * chunks
    copies_per_warp = (copies + cfg.load_num_warps - 1) // cfg.load_num_warps
    lane = cute.arch.thread_idx()[0] & Int32(31)
    warp = load_task_warp_rank(cfg)
    for iteration in cutlass.range_constexpr((copies_per_warp + 31) // 32):
        local_copy = lane + Int32(iteration * 32)
        copy = warp * Int32(copies_per_warp) + local_copy
        if local_copy < Int32(copies_per_warp) and copy < Int32(copies):
            chunk = copy // Int32(fragments)
            fragment = copy % Int32(fragments)
            locator = page_offsets.page_id(tile_idx, local_tile_idx, fragment)
            token_offset, physical_page = decode_native_page_locator(
                cfg, locator, kv_head
            )
            smem_offset = chunk * Int32(chunk_hd * cfg.tile_size_kv) + fragment * Int32(
                chunk_hd * cfg.num_tokens_per_page
            )
            prims.cp_async_bulk_tensor_shared_cta_global(
                stage_base.subview(smem_offset),
                tma_desc,
                (
                    Int32(head_dim_stage_offset) + chunk * Int32(chunk_hd),
                    token_offset,
                    Int32(0)
                    if cutlass.const_expr(cfg.use_flat_native_kv_tma)
                    else kv_head,
                    physical_page,
                ),
                barrier,
            )


def kv_dtype_bytes_for_kind(
    cfg: Constexpr[FmhaDecodeConfig], kv_kind: Constexpr[int]
) -> int:
    """Return K's or V's byte width, selected by kv_kind."""
    return cfg.v_dtype_bytes if kv_kind == KV_KIND_V else cfg.k_dtype_bytes


@cute.jit
def load_task_warp_rank(cfg: Constexpr[FmhaDecodeConfig]) -> Int32:
    """Return this warp's zero-based rank inside the contiguous load task."""
    load_warp_base = (
        cfg.clc_load_warp_idx
        if cutlass.const_expr(cfg.use_persistent_scheduler)
        else cfg.load_warp_idx
    )
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    return Int32(warp_idx - Int32(load_warp_base))


def paged_sparse_kv_tma_transaction_geometry(
    *,
    tile_size_kv: int,
    kv_atom_size: int,
    head_dim_stage: int,
    kv_dtype_bytes: int,
) -> tuple[int, int, int]:
    """Return fixed copy count, bytes per copy, and bytes per paged K/V load.

    Every logical atom participates, including atoms mapped to an OOB
    coordinate. This keeps the TMA pipeline's expected transaction bytes
    independent of route validity.
    """

    chunk_head_dim = min(head_dim_stage, 64)
    assert tile_size_kv % kv_atom_size == 0
    assert head_dim_stage % chunk_head_dim == 0
    transactions_per_load = (tile_size_kv // kv_atom_size) * (
        head_dim_stage // chunk_head_dim
    )
    transaction_bytes = kv_atom_size * chunk_head_dim * kv_dtype_bytes
    return (
        transactions_per_load,
        transaction_bytes,
        transactions_per_load * transaction_bytes,
    )


@cute.jit
def q_token_membership_keep_word16(
    word0: Uint32,
    word1: Uint32,
    word2: Uint32,
    word3: Uint32,
    query_idx: Int32,
    max_queries: int = 8,
) -> Uint32:
    """Extract one query's membership bit from sixteen packed page bytes.

    With two membership planes the caller already loaded the query's plane;
    ``max_queries`` (8 per plane) bounds the valid query indices.
    """
    keep_word = Uint32(0)
    shift = query_idx & Int32(7)
    words = (word0, word1, word2, word3)
    for word_idx in cutlass.range_constexpr(4):
        bits = (words[word_idx] >> shift) & Uint32(0x01010101)
        # The disjoint partial products gather four byte bits without carries.
        nibble = (bits * Uint32(0x01020408)) >> Uint32(24)
        keep_word |= nibble << Uint32(word_idx * 4)
    return cutlass.select_(
        Uint32(query_idx) < Uint32(max_queries), keep_word, Uint32(0)
    )
