# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-round push dispatch for small buckets of the pull-dispatch MegaMoE (SM100 / SM103).

``_MetadataPushRouter`` pays three cross-rank round trips before FC1 can read a token: a size broadcast, a
metadata push, and the activation pull that ``token_in`` issues once the metadata has landed. At a few tokens per
rank every one of them is latency, not bytes. This component replaces all three with one:

  push       every source CTA walks a slice of this rank's tokens. For each (token, top-k slot) whose expert is
             valid it writes one record into the owning rank's inbox, and for each distinct owning rank it writes
             the token's NVFP4 row and scale row once into that rank's per-source plane. Then one system fence and
             one counter per (source CTA, destination), whose value is the record count + 1.
  sort       CTA 0 of the destination waits until every (source, CTA) counter is non-zero, counting-sorts the
             records it received by local expert, and publishes the same outputs the metadata-push router
             publishes: local expert sizes, padded pool bases, ``TokenSrcMetadata`` and FC1 top-k scores per pool
             row, then the sizes-ready and metadata-ready flags.

``token_in`` keeps its loop and its pool / scale-factor layout and only reads each row from the local plane instead
of the peer's staged activation, so FC1 sees the same bytes and every result is unchanged. The scheduler, FC1 / FC2,
token-back and the tail are untouched.

The inbox counts need no reset between calls: one producer per word, tagged with the per-workspace call epoch every
rank advances once per call, in two banks by epoch parity, so a word belongs to call N exactly when its epoch field
is N's. A source pushes call N + 1 only after its call-N kernel passed the drain barrier, which the destination
reaches after it finished reading call N's inbox and plane.

Tagged words (up to EP32, for MoEs that apply the top-k weights at FC2, so a record's high word is free, and whose
activation and scale rows are whole 12-byte triples): nothing waits on a system fence. With a fence after the
pushes, the flag needed a second NVLink flight after the fence, and the sort ran only after it. (Keeping a fence for
large pushes and polling the routes beside it gave much slower decode steps at 72 rows per rank, so every push here
is fence-free.)

  routes     every record carries the call tag in its high word and is stored with st.relaxed.sys (one naturally
             aligned 64-bit word: single-copy atomic); the (source CTA, destination) count word follows one CTA
             barrier later, also relaxed. Bit 30 of the high word marks the record that carries its token's row
             (the lowest top-k slot routed to that destination).
  payload    each pusher loads its token's row with the top-k (the load depends only on the token) and sends it to
             every owner as LL words: 6 data bytes under a 16-bit call tag per 64-bit word, one 12-byte triple
             of the row per 16-byte st.relaxed.sys, into the owner's LL plane (4608 bytes per GLM-5.3 row).
  unpack     after its pushes, pusher CTA c receives the rows source CTA c of every rank sent: one warp per source
             polls the chunk's count and records, and for each carrier record polls the row's LL words until all
             show the tag, writes the bytes into the plane ``token_in`` reads (the same layout as before) and zeroes
             the LL words; then a CTA barrier and one release.gpu on a local counter.
  sorter     its own CTA (the grid's last), which pushes nothing: it polls the count words and records, sorts as
             before and publishes sizes_ready as soon as the routing is sorted; metadata_ready (which ``token_in``
             acquires before it reads the plane) follows once every pusher CTA's unpack is acquired and the
             consumed records are zeroed. Each sorter thread owns ``sort_chunk_rounds`` (source rank, source CTA)
             chunks, so the pusher count is not capped at 512 // world: EP32 pushes from 32 CTAs, as EP16 does
             (from 16 CTAs the LL rows' strong stores made EP32 +1..+5 us per MoE call slower than the fenced
             counts).

Every route and LL word is zeroed by its last reader before metadata_ready, and both regions are zeroed on first
allocation (and at every workspace fence, with the epoch), so a word that shows this call's tag is this call's: the
source writes the next call's words only after the drain barrier, which this rank reaches after metadata_ready.
Records, pool rows, sizes and plane bytes are the same values as with the fenced counts, so FC1 reads the same bytes.
"""

from typing import ClassVar, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Int32, Int64, T, dsl_user_op

from ...api import ImplDesc, KernelComponent, OptionalRequirement, ProblemDesc
from ...helpers.device_workspace import DeviceWorkspace
from ...helpers.dsl_helpers import smem_exclusive_prefix
from ...helpers.ptx_helpers import nanosleep, stg_b64, stg_f32
from ...helpers.smem_workspace import SmemWorkspace
from ...helpers.utils import ceil_div, round_up
from ...quant_def import QuantKind
from ..token_protocol import TokenSrcMetadata
from .symmetric_buffer import SymmetricBufferDevice


@dsl_user_op
def _ldg_v4_b32(address: Int64, *, loc=None, ip=None):
    """Coherent 16-byte global load (never ``.nc``: the source rows are written by the preceding launch)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [address.ir_value()],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), result, [index])) for index in range(4))


@dsl_user_op
def _stg_v4_b32(address: Int64, v0: Int32, v1: Int32, v2: Int32, v3: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [address.ir_value(), v0.ir_value(), v1.ir_value(), v2.ir_value(), v3.ir_value()],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_b32(address: Int64, *, loc=None, ip=None) -> Int32:
    """Coherent 4-byte global load (never ``.nc``: the source rows are written by the preceding launch)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [address.ir_value()],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_b32(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [address.ir_value(), value.ir_value()],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_b64(address: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [address.ir_value()],
            "ld.global.b64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_acquire_sys_s32(address: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [address.ir_value()],
            "ld.acquire.sys.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_as_s32(value: cutlass.Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(), [value.ir_value()], "mov.b32 $0, $1;", "=r,f", asm_dialect=0, loc=loc, ip=ip
        )
    )


@dsl_user_op
def _s32_as_f32(value: Int32, *, loc=None, ip=None) -> cutlass.Float32:
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(), [value.ir_value()], "mov.b32 $0, $1;", "=f,r", asm_dialect=0, loc=loc, ip=ip
        )
    )


@dsl_user_op
def _ld_relaxed_sys_s32(address: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [address.ir_value()],
            "ld.relaxed.sys.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_relaxed_sys_b64(address: Int64, *, loc=None, ip=None) -> Int64:
    """Single-copy-atomic 8-byte load of one tagged route word."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [address.ir_value()],
            "ld.relaxed.sys.global.b64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_sys_s32(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [address.ir_value(), value.ir_value()],
        "st.relaxed.sys.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_relaxed_sys_b64(address: Int64, value: Int64, *, loc=None, ip=None) -> None:
    """Single-copy-atomic 8-byte store of one tagged route word."""
    llvm.inline_asm(
        None,
        [address.ir_value(), value.ir_value()],
        "st.relaxed.sys.global.b64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_relaxed_sys_v2_b64(address: Int64, *, loc=None, ip=None):
    """One 16-byte load of two LL words; each 8-byte half is single-copy atomic."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i64(), T.i64()]),
        [address.ir_value()],
        "ld.relaxed.sys.global.v2.b64 {$0, $1}, [$2];",
        "=l,=l,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        Int64(llvm.extractvalue(T.i64(), result, [0])),
        Int64(llvm.extractvalue(T.i64(), result, [1])),
    )


@dsl_user_op
def _st_relaxed_sys_v2_b64(address: Int64, low: Int64, high: Int64, *, loc=None, ip=None) -> None:
    """Two LL words in one 16-byte store; each 8-byte half is single-copy atomic and carries its own tag."""
    llvm.inline_asm(
        None,
        [address.ir_value(), low.ir_value(), high.ir_value()],
        "st.relaxed.sys.global.v2.b64 [$0], {$1, $2};",
        "l,l,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_release_sys_s32(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [address.ir_value(), value.ir_value()],
        "st.release.sys.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


class _OneRoundRouter(KernelComponent):
    """One-round push dispatch with the ``_MetadataPushRouter`` output contract (see the module docstring)."""

    threads_per_cta: ClassVar[int] = 512
    warps_per_cta: ClassVar[int] = 16
    # Record layout, low word: token (16 bits) | top-k slot (6 bits) | local expert (10 bits); high word: score bits.
    record_token_bits: ClassVar[int] = 16
    record_slot_bits: ClassVar[int] = 6
    record_expert_bits: ClassVar[int] = 10
    max_world_size: ClassVar[int] = 64
    wait_sleep_cycles: ClassVar[int] = 64
    # Records per chunk the sorter keeps in registers between its two passes (the rest re-read with a scratch slot).
    sort_keep: ClassVar[int] = 8

    # Symmetric regions: sources write them through the peer pointer mapper.
    inbox_records_region: ClassVar[str] = "nvlink.one_round.inbox_records"
    inbox_count_region: ClassVar[str] = "nvlink.one_round.inbox_count"
    # Per-workspace call epoch; every rank advances it once per call, so it agrees across ranks.
    epoch_region: ClassVar[str] = "nvlink.one_round.epoch"
    # inbox_count word: epoch (low 12 bits) << 20 | records + 1. One producer per word and no reset: a word belongs to
    # call n exactly when its epoch field is n's. Two banks by epoch parity: without a kernel-wide barrier between
    # calls (data-driven drains), a peer with no rows on this rank can publish call n+1 before this rank's sorter read
    # its call-n word; it can never get two calls ahead (its call n+1 sort waits for this rank's call n+1 count).
    count_bits: ClassVar[int] = 20
    # Tagged words: the LL plane (one 64-bit word per 4 payload bytes) and the local count of pusher CTAs that
    # finished unpacking. The tag is the epoch's low 30 bits with the sign bit always set (as an Int32), so a
    # zeroed word never carries a tag; bit 30 marks a route that carries its token's row.
    plane_ll_region: ClassVar[str] = "nvlink.one_round.plane_ll"
    unpack_done_region: ClassVar[str] = "nvlink.one_round.unpack_done"
    tag_epoch_mask: ClassVar[int] = (1 << 30) - 1
    tag_mark: ClassVar[int] = -(1 << 31)
    carrier_bit: ClassVar[int] = 1 << 30
    tagged_max_world_size: ClassVar[int] = 32
    # Chunks (source rank, source CTA) per sorter thread: world x pushers <= sort_max_chunk_rounds x 512.
    sort_max_chunk_rounds: ClassVar[int] = 4
    # LL words: the epoch's low 15 bits with bit 15 set (zeroed words never carry it), in the top 16 bits.
    ll_tag_epoch_mask: ClassVar[int] = (1 << 15) - 1
    ll_tag_mark: ClassVar[int] = 1 << 15
    plane_activation_region: ClassVar[str] = "nvlink.one_round.plane_activation"
    plane_activation_sf_region: ClassVar[str] = "nvlink.one_round.plane_activation_sf"
    # Local regions: the router-to-main contract.
    sizes_region: ClassVar[str] = "nvlink.one_round.sizes"
    pool_expert_base_region: ClassVar[str] = "nvlink.one_round.pool_expert_base"
    token_src_metadata_region: ClassVar[str] = "nvlink.one_round.token_src_metadata"  # nosec B105
    fc1_topk_scores_region: ClassVar[str] = "nvlink.one_round.fc1_topk_scores"
    sort_slot_scratch_region: ClassVar[str] = "nvlink.one_round.sort_slot_scratch"
    sizes_ready_region: ClassVar[str] = "nvlink.one_round.sizes_ready"
    metadata_ready_region: ClassVar[str] = "nvlink.one_round.metadata_ready"
    # SMEM regions of the communication launch.
    smem_destination_count_region: ClassVar[str] = "nvlink.one_round.smem.destination_count"
    smem_histogram_region: ClassVar[str] = "nvlink.one_round.smem.histogram"
    smem_padded_region: ClassVar[str] = "nvlink.one_round.smem.padded"
    smem_prefix_region: ClassVar[str] = "nvlink.one_round.smem.prefix"
    smem_warp_totals_region: ClassVar[str] = "nvlink.one_round.smem.warp_totals"

    @classmethod
    def problem_desc_require(cls) -> dict[str, type]:
        return {
            "world_size": int,
            "expert_count": int,
            "topk": int,
            "max_tokens_per_rank": int,
            "hidden_size": int,
            "quant_kind": str,
            "apply_topk_at_fc1": bool,
        }

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            "token_padding_block": int,
            "one_round_cta_count": OptionalRequirement(int),
        }

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        self._validate_desc_inputs(problem_desc, impl_desc)
        self.world_size = problem_desc["world_size"]
        self.expert_count = problem_desc["expert_count"]
        self.topk = problem_desc["topk"]
        self.max_tokens_per_rank = problem_desc["max_tokens_per_rank"]
        self.hidden_size = problem_desc["hidden_size"]
        self.quant_kind = QuantKind(problem_desc["quant_kind"])
        self.apply_topk_at_fc1 = problem_desc["apply_topk_at_fc1"]
        self.token_padding_block = impl_desc["token_padding_block"]
        self.one_round_cta_count = int(impl_desc.get("one_round_cta_count", 2))
        self.tagged_routes = self.tagged_routes_apply(
            world_size=self.world_size,
            apply_topk_at_fc1=self.apply_topk_at_fc1,
            hidden_size=self.hidden_size,
            quant_kind=self.quant_kind,
        )
        self._validate_configuration()

        self.experts_per_rank = self.expert_count // self.world_size
        self.local_expert_count_padded = round_up(self.experts_per_rank, 4)
        self.world_size_padded = round_up(self.world_size, 4)
        self.chunk_count = self.world_size * self.one_round_cta_count
        self.global_warp_count = self.warps_per_cta * self.one_round_cta_count
        self.token_rounds = ceil_div(self.max_tokens_per_rank, self.global_warp_count)
        self.records_per_chunk = (
            self.token_rounds * self.warps_per_cta * min(self.topk, self.experts_per_rank)
        )
        self.bytes_per_token = self.hidden_size * int(self.quant_kind.activation_dtype.width) // 8
        valid_sf = self.hidden_size // self.quant_kind.sf_vec_size
        sf_elements_per_16_bytes = 128 // int(self.quant_kind.sf_dtype.width)
        self.sf_row_bytes = (
            round_up(valid_sf, sf_elements_per_16_bytes) * int(self.quant_kind.sf_dtype.width) // 8
        )
        self.activation_vectors = self.bytes_per_token // 16
        self.sf_vectors = self.sf_row_bytes // 16
        self.worst_case_token_count = self.worst_case_padded_tokens(self.token_padding_block)
        # Tagged routes: the sorter threads each own sort_chunk_rounds chunks (1 up to 512 chunks).
        self.sort_chunk_rounds = ceil_div(self.chunk_count, self.threads_per_cta)
        # LL rows: the activation row followed by the scale row in 12-byte triples, two LL words (48 data bits
        # under a 16-bit tag) per triple.
        self.ll_activation_triples = self.bytes_per_token // 12
        self.ll_triples = self.ll_activation_triples + self.sf_row_bytes // 12
        self.ll_triple_rounds = ceil_div(self.ll_triples, 32)
        self.ll_row_words = 2 * self.ll_triples
        self._smem_workspace = self._build_smem_workspace()

    @classmethod
    def _sf_row_bytes(cls, hidden_size: int, quant_kind: QuantKind) -> int:
        valid_sf = hidden_size // quant_kind.sf_vec_size
        sf_elements_per_16_bytes = 128 // int(quant_kind.sf_dtype.width)
        return round_up(valid_sf, sf_elements_per_16_bytes) * int(quant_kind.sf_dtype.width) // 8

    @classmethod
    def tagged_routes_apply(
        cls, *, world_size: int, apply_topk_at_fc1: bool, hidden_size: int, quant_kind
    ) -> bool:
        """Whether the fence-free tagged-word protocol applies: the route words carry the call tag in the high word,
        which FC1-weighted MoEs fill with the score, and the LL rows need both rows in whole 12-byte triples; up to
        ``tagged_max_world_size`` ranks."""
        quant_kind = QuantKind(quant_kind)
        bytes_per_token = hidden_size * int(quant_kind.activation_dtype.width) // 8
        return (
            not apply_topk_at_fc1
            and world_size <= cls.tagged_max_world_size
            and bytes_per_token % 12 == 0
            and cls._sf_row_bytes(hidden_size, quant_kind) % 12 == 0
        )

    def _validate_configuration(self) -> None:
        if self.world_size > self.max_world_size:
            raise NotImplementedError(
                f"One-round dispatch supports at most {self.max_world_size} ranks."
            )
        # The fenced sort waits on one counter per (source rank, source CTA) chunk, one thread each; the tagged sort
        # loops over up to sort_max_chunk_rounds chunks per thread.
        chunk_capacity = self.threads_per_cta * (self.sort_max_chunk_rounds if self.tagged_routes else 1)
        if self.world_size * self.one_round_cta_count > chunk_capacity:
            raise NotImplementedError(
                f"world_size * one_round_cta_count must be at most {chunk_capacity} "
                f"({'tagged' if self.tagged_routes else 'fenced'} routes)."
            )
        if self.max_tokens_per_rank > (1 << self.record_token_bits):
            raise NotImplementedError("One-round dispatch packs the token index into 16 bits.")
        if self.topk > 32:
            raise NotImplementedError("One-round dispatch reads one top-k slot per lane of a warp.")
        if self.expert_count // self.world_size > (1 << self.record_expert_bits):
            raise NotImplementedError("One-round dispatch packs the local expert into 10 bits.")
        if (self.hidden_size * int(self.quant_kind.activation_dtype.width) // 8) % 16 != 0:
            raise ValueError("One-round dispatch moves activation rows in 16-byte vectors.")

    def worst_case_padded_tokens(self, block: int) -> int:
        """Same pool bound as ``_MetadataPushRouter.worst_case_padded_tokens``."""
        source_token_capacity = self.world_size * self.max_tokens_per_rank
        experts_per_rank = self.expert_count // self.world_size
        routes_per_source_token = min(self.topk, experts_per_rank)
        route_capacity = source_token_capacity * routes_per_source_token
        active_expert_capacity = min(experts_per_rank, route_capacity)
        route_budget_blocks = (
            active_expert_capacity + (route_capacity - active_expert_capacity) // block
        )
        expert_bound_blocks = active_expert_capacity * int(ceil_div(source_token_capacity, block))
        return min(route_budget_blocks, expert_bound_blocks) * block

    @property
    def metadata_ready_target(self) -> int:
        return 1

    @property
    def router_smem_workspace(self) -> SmemWorkspace:
        return self._smem_workspace

    @property
    def router_grid_cta_count(self) -> int:
        # Tagged routes: the pushers plus one sorter CTA that pushes nothing.
        return self.one_round_cta_count + (1 if self.tagged_routes else 0)

    def _build_smem_workspace(self) -> SmemWorkspace:
        workspace = SmemWorkspace()
        workspace.register_tensor(
            self.smem_destination_count_region,
            cutlass.Int32,
            (self.world_size_padded,),
            byte_alignment=16,
        )
        for region in (
            self.smem_histogram_region,
            self.smem_padded_region,
            self.smem_prefix_region,
        ):
            workspace.register_tensor(
                region, cutlass.Int32, (self.local_expert_count_padded,), byte_alignment=16
            )
        workspace.register_tensor(
            self.smem_warp_totals_region, cutlass.Int32, (self.warps_per_cta,), byte_alignment=16
        )
        workspace.finalize(max_bytes=48 * 1024)
        return workspace

    def register_device_workspace(self, workspace: DeviceWorkspace) -> None:
        workspace.register(
            self.inbox_records_region,
            cutlass.Int64,
            (self.chunk_count * self.records_per_chunk,),
            buffer_space="shared",
            byte_alignment=16,
            # Tagged routes: a word is either zero or a route of the call its tag names.
            reset="zero_on_first_allocate" if self.tagged_routes else "data",
        )
        if self.tagged_routes:
            workspace.register(
                self.plane_ll_region,
                cutlass.Int64,
                (self.world_size * self.max_tokens_per_rank * self.ll_row_words,),
                buffer_space="shared",
                byte_alignment=128,
                reset="zero_on_first_allocate",
            )
            workspace.register(
                self.unpack_done_region,
                cutlass.Int32,
                (1,),
                buffer_space="local",
                reset="tail_reset",
            )
        workspace.register(
            self.inbox_count_region,
            cutlass.Int32,
            (2 * self.chunk_count,),
            buffer_space="shared",
            reset="zero_on_first_allocate",
        )
        # In the symmetric buffer (written by this rank only) so it lives and dies with the inbox it tags.
        workspace.register(
            self.epoch_region,
            cutlass.Int32,
            (1,),
            buffer_space="shared",
            reset="zero_on_first_allocate",
        )
        workspace.register(
            self.plane_activation_region,
            cutlass.Int32,
            (self.world_size * self.max_tokens_per_rank * self.bytes_per_token // 4,),
            buffer_space="shared",
            byte_alignment=128,
        )
        workspace.register(
            self.plane_activation_sf_region,
            cutlass.Int32,
            (self.world_size * self.max_tokens_per_rank * self.sf_row_bytes // 4,),
            buffer_space="shared",
            byte_alignment=128,
        )
        workspace.register(
            self.sizes_region,
            cutlass.Int32,
            (self.local_expert_count_padded,),
            buffer_space="local",
        )
        workspace.register(
            self.sort_slot_scratch_region,
            cutlass.Int32,
            (self.chunk_count * self.records_per_chunk,),
            buffer_space="local",
        )
        workspace.register(
            self.pool_expert_base_region,
            cutlass.Int32,
            (self.local_expert_count_padded,),
            buffer_space="local",
        )
        workspace.register(
            self.token_src_metadata_region,
            cutlass.Int64,
            (self.worst_case_token_count,),
            buffer_space="local",
            byte_alignment=16,
        )
        if self.apply_topk_at_fc1:
            workspace.register(
                self.fc1_topk_scores_region,
                cutlass.Float32,
                (self.worst_case_token_count,),
                buffer_space="local",
            )
        workspace.register(
            self.sizes_ready_region, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset"
        )
        workspace.register(
            self.metadata_ready_region,
            cutlass.Int32,
            (1,),
            buffer_space="local",
            reset="tail_reset",
        )

    def __extract_mlir_values__(self) -> list:
        return []

    def __new_from_mlir_values__(self, values: list) -> "_OneRoundRouter":
        if values:
            raise ValueError("_OneRoundRouter carries no MLIR values.")
        return self

    # ------------------------------------------------------------------
    # Main-kernel contract (same names as ``_MetadataPushRouter``)
    # ------------------------------------------------------------------

    @cute.jit
    def local_expert_sizes(
        self, device_workspace: DeviceWorkspace, local_rank: Int32
    ) -> cute.Tensor:
        sizes = device_workspace.tensor(self.sizes_region)
        return cute.make_tensor(sizes.iterator, cute.make_layout((self.experts_per_rank,)))

    @cute.jit
    def pool_expert_base_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.pool_expert_base_region)

    @cute.jit
    def token_src_metadata_pointer(self, device_workspace: DeviceWorkspace) -> cute.Pointer:
        return device_workspace.ptr(self.token_src_metadata_region)

    @cute.jit
    def token_src_metadata_tensor(self, device_workspace: DeviceWorkspace) -> cute.Tensor:
        return device_workspace.tensor(self.token_src_metadata_region)

    @cute.jit
    def fc1_topk_scores_tensor(self, device_workspace: DeviceWorkspace) -> Optional[cute.Tensor]:
        if cutlass.const_expr(not self.apply_topk_at_fc1):
            return None
        return device_workspace.tensor(self.fc1_topk_scores_region)

    @cute.jit
    def plane_activation_pointer(self, device_workspace: DeviceWorkspace) -> cute.Pointer:
        return device_workspace.ptr(self.plane_activation_region)

    @cute.jit
    def plane_activation_sf_pointer(self, device_workspace: DeviceWorkspace) -> cute.Pointer:
        return device_workspace.ptr(self.plane_activation_sf_region)

    @cute.jit
    def _wait_flag(self, pointer: cute.Pointer, sleep_cycles: int) -> None:
        thread_idx, _, _ = cute.arch.thread_idx()
        if thread_idx % Int32(32) == Int32(0):
            while cute.arch.load(pointer, Int32, sem="acquire", scope="gpu") == Int32(0):
                nanosleep(sleep_cycles)
        cute.arch.sync_warp()

    @cute.jit
    def wait_for_sizes_ready(
        self, device_workspace: DeviceWorkspace, sleep_cycles: int = 1000
    ) -> None:
        del (
            sleep_cycles
        )  # The local flag lands within a few microseconds; poll tighter than the router does.
        self._wait_flag(device_workspace.ptr(self.sizes_ready_region), self.wait_sleep_cycles)

    @cute.jit
    def wait_for_metadata_ready(self, device_workspace: DeviceWorkspace) -> None:
        self._wait_flag(device_workspace.ptr(self.metadata_ready_region), self.wait_sleep_cycles)

    # ------------------------------------------------------------------
    # Communication launch
    # ------------------------------------------------------------------

    @cute.jit
    def launch_router(
        self,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        device_workspace: DeviceWorkspace,
        stream: cuda.CUstream,
        tmp_buffer: Optional[cute.Pointer] = None,  # caller-owned tmp buffer; every kernel with this router passes one
    ) -> None:
        """Launch the push + sort grid. Not PDL: it starts after its predecessor completed, so it may read the
        staged top-k and activation at entry; it releases the MoE kernel at entry like the metadata-push router."""
        kernel = self._kernel(
            topk_indices,
            topk_scores,
            activation,
            activation_sf,
            local_rank,
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper_host.make_device_object(),
            device_workspace,
            tmp_buffer,
        )
        kernel.launch(
            grid=[self.router_grid_cta_count, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def _kernel(
        self,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        device_workspace: DeviceWorkspace,
        tmp_buffer: Optional[cute.Pointer],
    ) -> None:
        cute.arch.griddepcontrol_launch_dependents()
        thread_idx, _, _ = cute.arch.thread_idx()
        cta_idx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        lane_idx = thread_idx % Int32(32)

        storage = cutlass.utils.SmemAllocator().allocate(self._smem_workspace.storage_class())
        smem_base = storage.buffer.data_ptr()
        device_workspace.assign_device_members(local_workspace, shared_workspace, tmp_buffer)

        if cutlass.const_expr(self.tagged_routes):
            if cta_idx == Int32(self.one_round_cta_count):
                self._sort_tagged(device_workspace, smem_base, thread_idx, warp_idx, lane_idx)
            else:
                self._push_tagged(
                    topk_indices,
                    activation,
                    activation_sf,
                    local_rank,
                    peer_rank_ptr_mapper,
                    device_workspace,
                    smem_base,
                    cta_idx,
                    thread_idx,
                    warp_idx,
                    lane_idx,
                )
        else:
            self._push(
                topk_indices,
                topk_scores,
                activation,
                activation_sf,
                local_rank,
                peer_rank_ptr_mapper,
                device_workspace,
                smem_base,
                cta_idx,
                thread_idx,
                warp_idx,
                lane_idx,
            )
            if cta_idx == Int32(0):
                self._sort(device_workspace, smem_base, thread_idx, warp_idx, lane_idx)
        device_workspace.remove_device_members()

    @cute.jit
    def _push(
        self,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        local_rank: Int32,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        cta_idx: Int32,
        thread_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
    ) -> None:
        destination_count = self._smem_workspace.tensor(
            self.smem_destination_count_region, smem_base
        )
        for zero_round in cutlass.range_constexpr(
            ceil_div(self.world_size_padded, self.threads_per_cta)
        ):
            index = Int32(zero_round * self.threads_per_cta) + thread_idx
            if index < Int32(self.world_size_padded):
                destination_count[index] = Int32(0)
        cute.arch.sync_threads()

        chunk = local_rank * Int32(self.one_round_cta_count) + cta_idx
        records_address = device_workspace.ptr(self.inbox_records_region).toint() + Int64(
            chunk
        ) * Int64(self.records_per_chunk * 8)
        plane_activation_address = device_workspace.ptr(self.plane_activation_region).toint()
        plane_sf_address = device_workspace.ptr(self.plane_activation_sf_region).toint()
        activation_address = activation.iterator.toint()
        # Tokens interleave over the CTAs first, so a few live tokens still spread their pushes over every SM of
        # the grid (one SM's remote-store rate, ~50-60 GB/s, is what bounds a push).
        global_warp_idx = warp_idx * Int32(self.one_round_cta_count) + cta_idx

        for token_round in cutlass.range_constexpr(self.token_rounds):
            token = global_warp_idx + Int32(token_round * self.global_warp_count)
            if token < Int32(self.max_tokens_per_rank):
                lane_valid = cutlass.Boolean(False)
                expert = Int32(0)
                score_bits = Int32(0)
                if lane_idx < Int32(self.topk):
                    raw_index = topk_indices[token, lane_idx]
                    # Int64 ids; a negative one compares as a large unsigned value.
                    lane_valid = cutlass.Uint64(raw_index) < cutlass.Uint64(self.expert_count)
                    expert = Int32(raw_index)
                    if cutlass.const_expr(self.apply_topk_at_fc1):
                        score_bits = _f32_as_s32(cutlass.Float32(topk_scores[token, lane_idx]))
                destination = expert // Int32(self.experts_per_rank)
                local_expert = expert - destination * Int32(self.experts_per_rank)
                low_bit = Int32(0)
                high_bit = Int32(0)
                if lane_valid:
                    if destination < Int32(32):
                        low_bit = Int32(1) << destination
                    else:
                        high_bit = Int32(1) << (destination - Int32(32))
                low_mask = Int32(cute.arch.warp_redux_sync(low_bit, "or"))
                high_mask = Int32(0)
                if cutlass.const_expr(self.world_size > 32):
                    high_mask = Int32(cute.arch.warp_redux_sync(high_bit, "or"))

                if lane_valid:
                    position = Int32(
                        cute.arch.atomic_add(
                            destination_count.iterator + destination,
                            Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                    )
                    low_word = (
                        token
                        | (lane_idx << Int32(self.record_token_bits))
                        | (local_expert << Int32(self.record_token_bits + self.record_slot_bits))
                    )
                    record = (Int64(score_bits) << Int64(32)) | (
                        Int64(low_word) & Int64(0xFFFFFFFF)
                    )
                    stg_b64(
                        peer_rank_ptr_mapper.map(
                            records_address + Int64(position) * Int64(8), destination, Int64(0)
                        ),
                        record,
                    )

                if (low_mask | high_mask) != Int32(0):
                    self._push_row(
                        activation_address + Int64(token) * Int64(self.bytes_per_token),
                        activation_sf[Int64(token), None].iterator.toint(),
                        plane_activation_address
                        + (Int64(local_rank) * Int64(self.max_tokens_per_rank) + Int64(token))
                        * Int64(self.bytes_per_token),
                        plane_sf_address
                        + (Int64(local_rank) * Int64(self.max_tokens_per_rank) + Int64(token))
                        * Int64(self.sf_row_bytes),
                        low_mask,
                        high_mask,
                        peer_rank_ptr_mapper,
                        lane_idx,
                    )

        # Every payload and record of this CTA is issued. The CTA barrier carries the other threads' stores into the
        # publishing warp, whose release store (one MEMBAR.SYS per warp) orders them before each count word; a
        # separate fence in thread 0 would add a second system fence on the same warp.
        cute.arch.sync_warp()
        cute.arch.sync_threads()
        epoch = cute.arch.load(device_workspace.ptr(self.epoch_region), Int32)
        epoch_tag = (epoch & Int32(0xFFF)) << Int32(self.count_bits)
        count_address = device_workspace.ptr(self.inbox_count_region).toint() + (
            Int64(epoch & Int32(1)) * Int64(self.chunk_count) + Int64(chunk)
        ) * Int64(4)
        for publish_round in cutlass.range_constexpr(
            ceil_div(self.world_size, self.threads_per_cta)
        ):
            destination = Int32(publish_round * self.threads_per_cta) + thread_idx
            if destination < Int32(self.world_size):
                _st_release_sys_s32(
                    peer_rank_ptr_mapper.map(count_address, destination, Int64(0)),
                    epoch_tag | (destination_count[destination] + Int32(1)),
                )

    @cute.jit
    def _push_row(
        self,
        source_activation: Int64,
        source_sf: Int64,
        plane_activation_row: Int64,
        plane_sf_row: Int64,
        low_mask: Int32,
        high_mask: Int32,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        lane_idx: Int32,
    ) -> None:
        """Load one token's activation and scale rows into registers, then store them once into every
        destination rank of the warp-uniform masks."""
        activation_rounds = ceil_div(self.activation_vectors, 32)
        sf_rounds = ceil_div(self.sf_vectors, 32)
        values = cute.make_rmem_tensor(((activation_rounds + sf_rounds) * 4,), cutlass.Int32)
        for vector_round in cutlass.range_constexpr(activation_rounds):
            vector = Int32(vector_round * 32) + lane_idx
            if vector < Int32(self.activation_vectors):
                v = _ldg_v4_b32(source_activation + Int64(vector) * Int64(16))
                for element in cutlass.range_constexpr(4):
                    values[vector_round * 4 + element] = v[element]
        for vector_round in cutlass.range_constexpr(sf_rounds):
            vector = Int32(vector_round * 32) + lane_idx
            if vector < Int32(self.sf_vectors):
                v = _ldg_v4_b32(source_sf + Int64(vector) * Int64(16))
                for element in cutlass.range_constexpr(4):
                    values[(activation_rounds + vector_round) * 4 + element] = v[element]

        for mask_word in cutlass.range_constexpr(2 if self.world_size > 32 else 1):
            remaining = low_mask if mask_word == 0 else high_mask
            while remaining != Int32(0):
                lowest = remaining & (Int32(0) - remaining)
                destination = Int32(cute.arch.popc(lowest - Int32(1))) + Int32(mask_word * 32)
                remaining = remaining ^ lowest
                peer_offset = peer_rank_ptr_mapper.map(Int64(0), destination, Int64(0))
                for vector_round in cutlass.range_constexpr(activation_rounds):
                    vector = Int32(vector_round * 32) + lane_idx
                    if vector < Int32(self.activation_vectors):
                        _stg_v4_b32(
                            plane_activation_row + peer_offset + Int64(vector) * Int64(16),
                            values[vector_round * 4 + 0],
                            values[vector_round * 4 + 1],
                            values[vector_round * 4 + 2],
                            values[vector_round * 4 + 3],
                        )
                for vector_round in cutlass.range_constexpr(sf_rounds):
                    vector = Int32(vector_round * 32) + lane_idx
                    if vector < Int32(self.sf_vectors):
                        base = (activation_rounds + vector_round) * 4
                        _stg_v4_b32(
                            plane_sf_row + peer_offset + Int64(vector) * Int64(16),
                            values[base + 0],
                            values[base + 1],
                            values[base + 2],
                            values[base + 3],
                        )

    @cute.jit
    def _sort(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        thread_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
    ) -> None:
        """One thread per (source rank, source CTA) chunk: it waits for that chunk's count word, loads the chunk's
        records as soon as they are there and takes each record's slot inside its expert from the histogram atomic
        (no second counting pass); after the expert prefix it writes the pool rows from the records it kept in
        registers (sort_keep of them; the rest re-read with their slot from a scratch row)."""
        histogram = self._smem_workspace.tensor(self.smem_histogram_region, smem_base)
        padded = self._smem_workspace.tensor(self.smem_padded_region, smem_base)
        prefix = self._smem_workspace.tensor(self.smem_prefix_region, smem_base)
        warp_totals = self._smem_workspace.tensor(self.smem_warp_totals_region, smem_base)

        for zero_round in cutlass.range_constexpr(
            ceil_div(self.local_expert_count_padded, self.threads_per_cta)
        ):
            expert = Int32(zero_round * self.threads_per_cta) + thread_idx
            if expert < Int32(self.local_expert_count_padded):
                histogram[expert] = Int32(0)
        cute.arch.sync_threads()

        epoch = cute.arch.load(device_workspace.ptr(self.epoch_region), Int32)
        count_address = device_workspace.ptr(self.inbox_count_region).toint() + Int64(
            epoch & Int32(1)
        ) * Int64(self.chunk_count * 4)
        epoch_tag = (epoch & Int32(0xFFF)) << Int32(self.count_bits)
        count_mask = Int32((1 << self.count_bits) - 1)
        epoch_mask = Int32(-(1 << self.count_bits))
        records_address = device_workspace.ptr(self.inbox_records_region).toint()
        scratch_address = device_workspace.ptr(self.sort_slot_scratch_region).toint()
        expert_shift = Int32(self.record_token_bits + self.record_slot_bits)
        expert_mask = Int32((1 << self.record_expert_bits) - 1)
        keep = self.sort_keep
        kept_records = cute.make_rmem_tensor((keep,), cutlass.Int64)
        kept_slots = cute.make_rmem_tensor((keep,), cutlass.Int32)
        record_count = Int32(0)
        chunk_address = records_address + Int64(thread_idx) * Int64(self.records_per_chunk * 8)
        chunk_scratch = scratch_address + Int64(thread_idx) * Int64(self.records_per_chunk * 4)

        # Pass 1: counts, record loads and in-expert slots, chunk by chunk as they arrive.
        if thread_idx < Int32(self.chunk_count):
            published = _ld_acquire_sys_s32(count_address + Int64(thread_idx) * Int64(4))
            while ((published & epoch_mask) != epoch_tag) | ((published & count_mask) == Int32(0)):
                nanosleep(self.wait_sleep_cycles)
                published = _ld_acquire_sys_s32(count_address + Int64(thread_idx) * Int64(4))
            record_count = (published & count_mask) - Int32(1)
            for slot in cutlass.range_constexpr(keep):
                if Int32(slot) < record_count:
                    kept_records[slot] = _ld_b64(chunk_address + Int64(slot * 8))
            for slot in cutlass.range_constexpr(keep):
                if Int32(slot) < record_count:
                    low = Int32(kept_records[slot] & Int64(0xFFFFFFFF))
                    kept_slots[slot] = Int32(
                        cute.arch.atomic_add(
                            histogram.iterator + ((low >> expert_shift) & expert_mask),
                            Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                    )
            for extra in cutlass.range(record_count - Int32(keep), unroll=1):
                record = _ld_b64(chunk_address + Int64(Int32(keep) + extra) * Int64(8))
                low = Int32(record & Int64(0xFFFFFFFF))
                in_expert = Int32(
                    cute.arch.atomic_add(
                        histogram.iterator + ((low >> expert_shift) & expert_mask),
                        Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
                )
                cute.arch.store(
                    cute.make_ptr(
                        Int32,
                        chunk_scratch + Int64(Int32(keep) + extra) * Int64(4),
                        AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    in_expert,
                )
        cute.arch.sync_warp()
        cute.arch.sync_threads()

        for expert_round in cutlass.range_constexpr(
            ceil_div(self.local_expert_count_padded, self.threads_per_cta)
        ):
            expert = Int32(expert_round * self.threads_per_cta) + thread_idx
            if expert < Int32(self.local_expert_count_padded):
                padded[expert] = (
                    (histogram[expert] + Int32(self.token_padding_block - 1))
                    // Int32(self.token_padding_block)
                ) * Int32(self.token_padding_block)
        cute.arch.sync_threads()
        smem_exclusive_prefix(
            padded, prefix, warp_totals, self.threads_per_cta, thread_idx, lane_idx, warp_idx
        )

        sizes = device_workspace.tensor(self.sizes_region)
        pool_expert_base = device_workspace.tensor(self.pool_expert_base_region)
        for expert_round in cutlass.range_constexpr(
            ceil_div(self.local_expert_count_padded, self.threads_per_cta)
        ):
            expert = Int32(expert_round * self.threads_per_cta) + thread_idx
            if expert < Int32(self.local_expert_count_padded):
                sizes[expert] = histogram[expert]
                pool_expert_base[expert] = prefix[expert]
        cute.arch.sync_threads()
        if thread_idx == Int32(0):
            cute.arch.atomic_add(
                device_workspace.ptr(self.sizes_ready_region), Int32(1), sem="release", scope="gpu"
            )

        # Pass 2: pool rows of this thread's chunk.
        metadata_address = device_workspace.ptr(self.token_src_metadata_region).toint()
        if cutlass.const_expr(self.apply_topk_at_fc1):
            score_address = device_workspace.ptr(self.fc1_topk_scores_region).toint()
        if thread_idx < Int32(self.chunk_count):
            source_rank = thread_idx // Int32(self.one_round_cta_count)
            for slot in cutlass.range_constexpr(keep):
                if Int32(slot) < record_count:
                    self._write_pool_row(
                        kept_records[slot],
                        kept_slots[slot],
                        source_rank,
                        prefix,
                        metadata_address,
                        score_address if cutlass.const_expr(self.apply_topk_at_fc1) else None,
                    )
            for extra in cutlass.range(record_count - Int32(keep), unroll=1):
                self._write_pool_row(
                    _ld_b64(chunk_address + Int64(Int32(keep) + extra) * Int64(8)),
                    cute.arch.load(
                        cute.make_ptr(
                            Int32,
                            chunk_scratch + Int64(Int32(keep) + extra) * Int64(4),
                            AddressSpace.gmem,
                            assumed_align=4,
                        ),
                        Int32,
                    ),
                    source_rank,
                    prefix,
                    metadata_address,
                    score_address if cutlass.const_expr(self.apply_topk_at_fc1) else None,
                )
        cute.arch.sync_warp()
        cute.arch.sync_threads()
        if thread_idx == Int32(0):
            cute.arch.atomic_add(
                device_workspace.ptr(self.metadata_ready_region),
                Int32(1),
                sem="release",
                scope="gpu",
            )
            # Every CTA of this grid read the epoch before it published (the sorter counted all of them).
            cute.arch.store(device_workspace.ptr(self.epoch_region), epoch + Int32(1))

    # ------------------------------------------------------------------
    # Tagged routes
    # ------------------------------------------------------------------

    @cute.jit
    def _push_tagged(
        self,
        topk_indices: cute.Tensor,
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        local_rank: Int32,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        cta_idx: Int32,
        thread_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
    ) -> None:
        """Routes as tagged words, then the count words, then the rows as LL words; then unpack the rows source
        CTA ``cta_idx`` of every rank sent here (see the module docstring)."""
        destination_count = self._smem_workspace.tensor(
            self.smem_destination_count_region, smem_base
        )
        for zero_round in cutlass.range_constexpr(
            ceil_div(self.world_size_padded, self.threads_per_cta)
        ):
            index = Int32(zero_round * self.threads_per_cta) + thread_idx
            if index < Int32(self.world_size_padded):
                destination_count[index] = Int32(0)
        # Read before anything this CTA publishes: the sorter advances the epoch only after every pusher CTA's
        # unpack, which follows this CTA's own pushes.
        epoch = cute.arch.load(device_workspace.ptr(self.epoch_region), Int32)
        tag = (epoch & Int32(self.tag_epoch_mask)) | Int32(self.tag_mark)
        tag_high = Int64(tag) << Int64(32)
        cute.arch.sync_threads()

        chunk = local_rank * Int32(self.one_round_cta_count) + cta_idx
        records_address = device_workspace.ptr(self.inbox_records_region).toint() + Int64(
            chunk
        ) * Int64(self.records_per_chunk * 8)
        plane_ll_address = device_workspace.ptr(self.plane_ll_region).toint()
        activation_address = activation.iterator.toint()
        # Tokens interleave over the CTAs first (as in ``_push``), so the same chunk carries the same routes.
        global_warp_idx = warp_idx * Int32(self.one_round_cta_count) + cta_idx
        row_words = self.ll_triple_rounds * 3
        rows = cute.make_rmem_tensor((self.token_rounds * row_words,), cutlass.Int32)
        low_masks = cute.make_rmem_tensor((self.token_rounds,), cutlass.Int32)
        high_masks = cute.make_rmem_tensor((self.token_rounds,), cutlass.Int32)
        ll_tag = Int64((epoch & Int32(self.ll_tag_epoch_mask)) | Int32(self.ll_tag_mark)) << Int64(48)

        for token_round in cutlass.range_constexpr(self.token_rounds):
            token = global_warp_idx + Int32(token_round * self.global_warp_count)
            low_masks[token_round] = Int32(0)
            high_masks[token_round] = Int32(0)
            if token < Int32(self.max_tokens_per_rank):
                # The row depends only on the token: its load goes out with the top-k load, not after it.
                self._load_row(
                    activation_address + Int64(token) * Int64(self.bytes_per_token),
                    activation_sf[Int64(token), None].iterator.toint(),
                    rows,
                    token_round * row_words,
                    lane_idx,
                )
                lane_valid = cutlass.Boolean(False)
                expert = Int32(0)
                if lane_idx < Int32(self.topk):
                    raw_index = topk_indices[token, lane_idx]
                    # Int64 ids; a negative one compares as a large unsigned value.
                    lane_valid = cutlass.Uint64(raw_index) < cutlass.Uint64(self.expert_count)
                    expert = Int32(raw_index)
                destination = expert // Int32(self.experts_per_rank)
                local_expert = expert - destination * Int32(self.experts_per_rank)
                low_bit = Int32(0)
                high_bit = Int32(0)
                if lane_valid:
                    if destination < Int32(32):
                        low_bit = Int32(1) << destination
                    else:
                        high_bit = Int32(1) << (destination - Int32(32))
                low_masks[token_round] = Int32(cute.arch.warp_redux_sync(low_bit, "or"))
                if cutlass.const_expr(self.world_size > 32):
                    high_masks[token_round] = Int32(cute.arch.warp_redux_sync(high_bit, "or"))
                # The row carrier: the lowest valid slot routed to its destination.
                carrier = Int32(0)
                if lane_valid:
                    carrier = Int32(1)
                for slot in cutlass.range_constexpr(self.topk):
                    slot_valid = Int32(cute.arch.shuffle_sync(Int32(lane_valid), Int32(slot)))
                    slot_destination = Int32(cute.arch.shuffle_sync(destination, Int32(slot)))
                    if (Int32(slot) < lane_idx) & (slot_valid != Int32(0)) & (slot_destination == destination):
                        carrier = Int32(0)

                if lane_valid:
                    position = Int32(
                        cute.arch.atomic_add(
                            destination_count.iterator + destination,
                            Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                    )
                    low_word = (
                        token
                        | (lane_idx << Int32(self.record_token_bits))
                        | (local_expert << Int32(self.record_token_bits + self.record_slot_bits))
                    )
                    _st_relaxed_sys_b64(
                        peer_rank_ptr_mapper.map(
                            records_address + Int64(position) * Int64(8), destination, Int64(0)
                        ),
                        tag_high
                        | (Int64(carrier * Int32(self.carrier_bit)) << Int64(32))
                        | (Int64(low_word) & Int64(0xFFFFFFFF)),
                    )

        # Every route of this CTA is issued, so the per-destination counts are final.
        cute.arch.sync_warp()
        cute.arch.sync_threads()
        epoch_tag = (epoch & Int32(0xFFF)) << Int32(self.count_bits)
        count_address = device_workspace.ptr(self.inbox_count_region).toint() + (
            Int64(epoch & Int32(1)) * Int64(self.chunk_count) + Int64(chunk)
        ) * Int64(4)
        for publish_round in cutlass.range_constexpr(
            ceil_div(self.world_size, self.threads_per_cta)
        ):
            destination = Int32(publish_round * self.threads_per_cta) + thread_idx
            if destination < Int32(self.world_size):
                _st_relaxed_sys_s32(
                    peer_rank_ptr_mapper.map(count_address, destination, Int64(0)),
                    epoch_tag | (destination_count[destination] + Int32(1)),
                )

        for token_round in cutlass.range_constexpr(self.token_rounds):
            token = global_warp_idx + Int32(token_round * self.global_warp_count)
            if token < Int32(self.max_tokens_per_rank):
                if (low_masks[token_round] | high_masks[token_round]) != Int32(0):
                    self._store_row_ll(
                        rows,
                        token_round * row_words,
                        plane_ll_address
                        + (Int64(local_rank) * Int64(self.max_tokens_per_rank) + Int64(token))
                        * Int64(self.ll_row_words * 8),
                        ll_tag,
                        low_masks[token_round],
                        high_masks[token_round],
                        peer_rank_ptr_mapper,
                        lane_idx,
                    )

        self._unpack_chunks(device_workspace, epoch, tag, cta_idx, warp_idx, lane_idx)
        # Every plane row this CTA unpacked is stored: one local release for the sorter.
        cute.arch.sync_warp()
        cute.arch.sync_threads()
        if thread_idx == Int32(0):
            cute.arch.atomic_add(
                device_workspace.ptr(self.unpack_done_region), Int32(1), sem="release", scope="gpu"
            )

    @cute.jit
    def _load_row(
        self,
        source_activation: Int64,
        source_sf: Int64,
        rows: cute.Tensor,
        base: int,
        lane_idx: Int32,
    ) -> None:
        """One token's row into this lane's registers (``rows[base:]``): triple ``t = round * 32 + lane`` is data
        words 3t..3t+2 of the activation row followed by the scale row (12 bytes; both rows hold whole triples)."""
        for triple_round in cutlass.range_constexpr(self.ll_triple_rounds):
            triple = Int32(triple_round * 32) + lane_idx
            for element in cutlass.range_constexpr(3):
                rows[base + triple_round * 3 + element] = Int32(0)
            if triple < Int32(self.ll_triples):
                address = source_sf + Int64(triple - Int32(self.ll_activation_triples)) * Int64(12)
                if triple < Int32(self.ll_activation_triples):
                    address = source_activation + Int64(triple) * Int64(12)
                for element in cutlass.range_constexpr(3):
                    rows[base + triple_round * 3 + element] = _ldg_b32(address + Int64(element * 4))

    @cute.jit
    def _store_row_ll(
        self,
        rows: cute.Tensor,
        base: int,
        plane_ll_row: Int64,
        ll_tag: Int64,
        low_mask: Int32,
        high_mask: Int32,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        lane_idx: Int32,
    ) -> None:
        """Send one token's row from registers as LL words to every destination rank of the warp-uniform masks:
        a triple's 12 bytes as two 64-bit words of 48 data bits under the 16-bit tag, in one 16-byte store."""
        for mask_word in cutlass.range_constexpr(2 if self.world_size > 32 else 1):
            remaining = low_mask if mask_word == 0 else high_mask
            while remaining != Int32(0):
                lowest = remaining & (Int32(0) - remaining)
                destination = Int32(cute.arch.popc(lowest - Int32(1))) + Int32(mask_word * 32)
                remaining = remaining ^ lowest
                peer_row = peer_rank_ptr_mapper.map(plane_ll_row, destination, Int64(0))
                for triple_round in cutlass.range_constexpr(self.ll_triple_rounds):
                    triple = Int32(triple_round * 32) + lane_idx
                    if triple < Int32(self.ll_triples):
                        a = Int64(rows[base + triple_round * 3 + 0]) & Int64(0xFFFFFFFF)
                        b = Int64(rows[base + triple_round * 3 + 1]) & Int64(0xFFFFFFFF)
                        c = Int64(rows[base + triple_round * 3 + 2]) & Int64(0xFFFFFFFF)
                        _st_relaxed_sys_v2_b64(
                            peer_row + Int64(triple) * Int64(16),
                            ll_tag | a | ((b & Int64(0xFFFF)) << Int64(32)),
                            ll_tag | (b >> Int64(16)) | (c << Int64(16)),
                        )

    @cute.jit
    def _unpack_chunks(
        self,
        device_workspace: DeviceWorkspace,
        epoch: Int32,
        tag: Int32,
        cta_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
    ) -> None:
        """One warp per source rank: poll the chunk (source, ``cta_idx``)'s count and routes, and unpack every
        row a carrier route announces."""
        count_address = device_workspace.ptr(self.inbox_count_region).toint() + Int64(
            epoch & Int32(1)
        ) * Int64(self.chunk_count * 4)
        epoch_tag = (epoch & Int32(0xFFF)) << Int32(self.count_bits)
        count_mask = Int32((1 << self.count_bits) - 1)
        epoch_mask = Int32(-(1 << self.count_bits))
        tag_mask = Int32(~self.carrier_bit)
        records_address = device_workspace.ptr(self.inbox_records_region).toint()
        for source_round in cutlass.range_constexpr(ceil_div(self.world_size, self.warps_per_cta)):
            source = Int32(source_round * self.warps_per_cta) + warp_idx
            if source < Int32(self.world_size):
                chunk = source * Int32(self.one_round_cta_count) + cta_idx
                published = Int32(0)
                if lane_idx == Int32(0):
                    published = _ld_relaxed_sys_s32(count_address + Int64(chunk) * Int64(4))
                    while ((published & epoch_mask) != epoch_tag) | ((published & count_mask) == Int32(0)):
                        nanosleep(self.wait_sleep_cycles)
                        published = _ld_relaxed_sys_s32(count_address + Int64(chunk) * Int64(4))
                cute.arch.sync_warp()
                record_count = (Int32(cute.arch.shuffle_sync(published, Int32(0))) & count_mask) - Int32(1)
                chunk_address = records_address + Int64(chunk) * Int64(self.records_per_chunk * 8)
                for record_round in cutlass.range_constexpr(ceil_div(self.records_per_chunk, 32)):
                    index = Int32(record_round * 32) + lane_idx
                    carrier_token = Int32(-1)
                    if index < record_count:
                        record = _ld_relaxed_sys_b64(chunk_address + Int64(index) * Int64(8))
                        while (Int32(record >> Int64(32)) & tag_mask) != tag:
                            nanosleep(self.wait_sleep_cycles)
                            record = _ld_relaxed_sys_b64(chunk_address + Int64(index) * Int64(8))
                        if (Int32(record >> Int64(32)) & Int32(self.carrier_bit)) != Int32(0):
                            carrier_token = Int32(record & Int64(0xFFFFFFFF)) & Int32(
                                (1 << self.record_token_bits) - 1
                            )
                    cute.arch.sync_warp()
                    carriers = Int32(cute.arch.vote_ballot_sync(carrier_token >= Int32(0)))
                    while carriers != Int32(0):
                        lowest = carriers & (Int32(0) - carriers)
                        carrier_lane = Int32(cute.arch.popc(lowest - Int32(1)))
                        carriers = carriers ^ lowest
                        token = Int32(cute.arch.shuffle_sync(carrier_token, carrier_lane))
                        self._unpack_row(device_workspace, source, token, tag, lane_idx)

    @cute.jit
    def _unpack_row(
        self,
        device_workspace: DeviceWorkspace,
        source: Int32,
        token: Int32,
        tag: Int32,
        lane_idx: Int32,
    ) -> None:
        """Poll one row's LL words until each shows this call's tag, store the bytes into the plane row
        ``token_in`` reads, and zero the LL words."""
        ll_tag = (tag & Int32(self.ll_tag_epoch_mask)) | Int32(self.ll_tag_mark)
        row = Int64(source) * Int64(self.max_tokens_per_rank) + Int64(token)
        ll_row = device_workspace.ptr(self.plane_ll_region).toint() + row * Int64(self.ll_row_words * 8)
        activation_row = device_workspace.ptr(self.plane_activation_region).toint() + row * Int64(
            self.bytes_per_token
        )
        sf_row = device_workspace.ptr(self.plane_activation_sf_region).toint() + row * Int64(self.sf_row_bytes)
        words = cute.make_rmem_tensor((self.ll_triple_rounds * 2,), cutlass.Int64)
        # Every load goes out at once; a retry re-reads only the triples without this call's tag in both words.
        pending = Int32(0)
        for triple_round in cutlass.range_constexpr(self.ll_triple_rounds):
            triple = Int32(triple_round * 32) + lane_idx
            words[triple_round * 2] = Int64(0)
            words[triple_round * 2 + 1] = Int64(0)
            if triple < Int32(self.ll_triples):
                w0, w1 = _ld_relaxed_sys_v2_b64(ll_row + Int64(triple) * Int64(16))
                words[triple_round * 2] = w0
                words[triple_round * 2 + 1] = w1
                if (Int32(w0 >> Int64(48)) & Int32(0xFFFF)) != ll_tag:
                    pending = Int32(1)
                if (Int32(w1 >> Int64(48)) & Int32(0xFFFF)) != ll_tag:
                    pending = Int32(1)
        while pending != Int32(0):
            nanosleep(self.wait_sleep_cycles)
            pending = Int32(0)
            for triple_round in cutlass.range_constexpr(self.ll_triple_rounds):
                triple = Int32(triple_round * 32) + lane_idx
                if triple < Int32(self.ll_triples):
                    if ((Int32(words[triple_round * 2] >> Int64(48)) & Int32(0xFFFF)) != ll_tag) | (
                        (Int32(words[triple_round * 2 + 1] >> Int64(48)) & Int32(0xFFFF)) != ll_tag
                    ):
                        w0, w1 = _ld_relaxed_sys_v2_b64(ll_row + Int64(triple) * Int64(16))
                        words[triple_round * 2] = w0
                        words[triple_round * 2 + 1] = w1
                        if ((Int32(w0 >> Int64(48)) & Int32(0xFFFF)) != ll_tag) | (
                            (Int32(w1 >> Int64(48)) & Int32(0xFFFF)) != ll_tag
                        ):
                            pending = Int32(1)
        for triple_round in cutlass.range_constexpr(self.ll_triple_rounds):
            triple = Int32(triple_round * 32) + lane_idx
            if triple < Int32(self.ll_triples):
                w0 = words[triple_round * 2]
                w1 = words[triple_round * 2 + 1]
                address = sf_row + Int64(triple - Int32(self.ll_activation_triples)) * Int64(12)
                if triple < Int32(self.ll_activation_triples):
                    address = activation_row + Int64(triple) * Int64(12)
                _stg_b32(address, Int32(w0 & Int64(0xFFFFFFFF)))
                _stg_b32(
                    address + Int64(4),
                    Int32(((w0 >> Int64(32)) & Int64(0xFFFF)) | ((w1 & Int64(0xFFFF)) << Int64(16))),
                )
                _stg_b32(address + Int64(8), Int32((w1 >> Int64(16)) & Int64(0xFFFFFFFF)))
                _stg_v4_b32(ll_row + Int64(triple) * Int64(16), Int32(0), Int32(0), Int32(0), Int32(0))

    @cute.jit
    def _sort_tagged(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        thread_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
    ) -> None:
        """``_sort`` on tagged routes, in the sorter CTA: thread t owns the (source rank, source CTA) chunks
        t + r * 512 for r < ``sort_chunk_rounds``; it polls each chunk's count word, then its records until each
        shows this call's tag; sizes_ready after the prefix as before; metadata_ready only once every pusher CTA's
        unpack is acquired and the routes are zeroed."""
        histogram = self._smem_workspace.tensor(self.smem_histogram_region, smem_base)
        padded = self._smem_workspace.tensor(self.smem_padded_region, smem_base)
        prefix = self._smem_workspace.tensor(self.smem_prefix_region, smem_base)
        warp_totals = self._smem_workspace.tensor(self.smem_warp_totals_region, smem_base)

        for zero_round in cutlass.range_constexpr(
            ceil_div(self.local_expert_count_padded, self.threads_per_cta)
        ):
            expert = Int32(zero_round * self.threads_per_cta) + thread_idx
            if expert < Int32(self.local_expert_count_padded):
                histogram[expert] = Int32(0)
        cute.arch.sync_threads()

        epoch = cute.arch.load(device_workspace.ptr(self.epoch_region), Int32)
        count_address = device_workspace.ptr(self.inbox_count_region).toint() + Int64(
            epoch & Int32(1)
        ) * Int64(self.chunk_count * 4)
        epoch_tag = (epoch & Int32(0xFFF)) << Int32(self.count_bits)
        count_mask = Int32((1 << self.count_bits) - 1)
        epoch_mask = Int32(-(1 << self.count_bits))
        tag = (epoch & Int32(self.tag_epoch_mask)) | Int32(self.tag_mark)
        tag_mask = Int32(~self.carrier_bit)
        records_address = device_workspace.ptr(self.inbox_records_region).toint()
        scratch_address = device_workspace.ptr(self.sort_slot_scratch_region).toint()
        expert_shift = Int32(self.record_token_bits + self.record_slot_bits)
        expert_mask = Int32((1 << self.record_expert_bits) - 1)
        keep = self.sort_keep
        rounds = self.sort_chunk_rounds
        kept_records = cute.make_rmem_tensor((rounds * keep,), cutlass.Int64)
        kept_slots = cute.make_rmem_tensor((rounds * keep,), cutlass.Int32)
        record_counts = cute.make_rmem_tensor((rounds,), cutlass.Int32)
        published = cute.make_rmem_tensor((rounds,), cutlass.Int32)
        for slot in cutlass.range_constexpr(rounds * keep):
            kept_records[slot] = Int64(0)
        for chunk_round in cutlass.range_constexpr(rounds):
            record_counts[chunk_round] = Int32(0)
            published[chunk_round] = Int32(0)

        # Pass 1: counts, record loads and in-expert slots, chunk by chunk as the routes land. Every chunk's count
        # load goes out before the first wait.
        for chunk_round in cutlass.range_constexpr(rounds):
            chunk = Int32(chunk_round * self.threads_per_cta) + thread_idx
            if chunk < Int32(self.chunk_count):
                published[chunk_round] = _ld_relaxed_sys_s32(count_address + Int64(chunk) * Int64(4))
        for chunk_round in cutlass.range_constexpr(rounds):
            chunk = Int32(chunk_round * self.threads_per_cta) + thread_idx
            if chunk < Int32(self.chunk_count):
                while ((published[chunk_round] & epoch_mask) != epoch_tag) | (
                    (published[chunk_round] & count_mask) == Int32(0)
                ):
                    nanosleep(self.wait_sleep_cycles)
                    published[chunk_round] = _ld_relaxed_sys_s32(count_address + Int64(chunk) * Int64(4))
                record_counts[chunk_round] = (published[chunk_round] & count_mask) - Int32(1)
        # Every kept load of every chunk goes out at once; a retry re-reads only the words still without this
        # call's tag.
        pending = Int32(0)
        for chunk_round in cutlass.range_constexpr(rounds):
            chunk = Int32(chunk_round * self.threads_per_cta) + thread_idx
            chunk_address = records_address + Int64(chunk) * Int64(self.records_per_chunk * 8)
            for slot in cutlass.range_constexpr(keep):
                if Int32(slot) < record_counts[chunk_round]:
                    kept_records[chunk_round * keep + slot] = _ld_relaxed_sys_b64(
                        chunk_address + Int64(slot * 8)
                    )
                    if (Int32(kept_records[chunk_round * keep + slot] >> Int64(32)) & tag_mask) != tag:
                        pending = Int32(1)
        while pending != Int32(0):
            nanosleep(self.wait_sleep_cycles)
            pending = Int32(0)
            for chunk_round in cutlass.range_constexpr(rounds):
                chunk = Int32(chunk_round * self.threads_per_cta) + thread_idx
                chunk_address = records_address + Int64(chunk) * Int64(self.records_per_chunk * 8)
                for slot in cutlass.range_constexpr(keep):
                    if Int32(slot) < record_counts[chunk_round]:
                        if (Int32(kept_records[chunk_round * keep + slot] >> Int64(32)) & tag_mask) != tag:
                            kept_records[chunk_round * keep + slot] = _ld_relaxed_sys_b64(
                                chunk_address + Int64(slot * 8)
                            )
                            if (Int32(kept_records[chunk_round * keep + slot] >> Int64(32)) & tag_mask) != tag:
                                pending = Int32(1)
        for chunk_round in cutlass.range_constexpr(rounds):
            chunk = Int32(chunk_round * self.threads_per_cta) + thread_idx
            chunk_address = records_address + Int64(chunk) * Int64(self.records_per_chunk * 8)
            chunk_scratch = scratch_address + Int64(chunk) * Int64(self.records_per_chunk * 4)
            for slot in cutlass.range_constexpr(keep):
                if Int32(slot) < record_counts[chunk_round]:
                    low = Int32(kept_records[chunk_round * keep + slot] & Int64(0xFFFFFFFF))
                    kept_slots[chunk_round * keep + slot] = Int32(
                        cute.arch.atomic_add(
                            histogram.iterator + ((low >> expert_shift) & expert_mask),
                            Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                    )
            for extra in cutlass.range(record_counts[chunk_round] - Int32(keep), unroll=1):
                extra_address = chunk_address + Int64(Int32(keep) + extra) * Int64(8)
                record = _ld_relaxed_sys_b64(extra_address)
                while (Int32(record >> Int64(32)) & tag_mask) != tag:
                    nanosleep(self.wait_sleep_cycles)
                    record = _ld_relaxed_sys_b64(extra_address)
                low = Int32(record & Int64(0xFFFFFFFF))
                in_expert = Int32(
                    cute.arch.atomic_add(
                        histogram.iterator + ((low >> expert_shift) & expert_mask),
                        Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
                )
                cute.arch.store(
                    cute.make_ptr(
                        Int32,
                        chunk_scratch + Int64(Int32(keep) + extra) * Int64(4),
                        AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    in_expert,
                )
        cute.arch.sync_warp()
        cute.arch.sync_threads()

        for expert_round in cutlass.range_constexpr(
            ceil_div(self.local_expert_count_padded, self.threads_per_cta)
        ):
            expert = Int32(expert_round * self.threads_per_cta) + thread_idx
            if expert < Int32(self.local_expert_count_padded):
                padded[expert] = (
                    (histogram[expert] + Int32(self.token_padding_block - 1))
                    // Int32(self.token_padding_block)
                ) * Int32(self.token_padding_block)
        cute.arch.sync_threads()
        smem_exclusive_prefix(
            padded, prefix, warp_totals, self.threads_per_cta, thread_idx, lane_idx, warp_idx
        )

        sizes = device_workspace.tensor(self.sizes_region)
        pool_expert_base = device_workspace.tensor(self.pool_expert_base_region)
        for expert_round in cutlass.range_constexpr(
            ceil_div(self.local_expert_count_padded, self.threads_per_cta)
        ):
            expert = Int32(expert_round * self.threads_per_cta) + thread_idx
            if expert < Int32(self.local_expert_count_padded):
                sizes[expert] = histogram[expert]
                pool_expert_base[expert] = prefix[expert]
        cute.arch.sync_threads()
        if thread_idx == Int32(0):
            cute.arch.atomic_add(
                device_workspace.ptr(self.sizes_ready_region), Int32(1), sem="release", scope="gpu"
            )

        # Pass 2: pool rows of this thread's chunks, then their consumed route words back to zero.
        metadata_address = device_workspace.ptr(self.token_src_metadata_region).toint()
        for chunk_round in cutlass.range_constexpr(rounds):
            chunk = Int32(chunk_round * self.threads_per_cta) + thread_idx
            if chunk < Int32(self.chunk_count):
                chunk_address = records_address + Int64(chunk) * Int64(self.records_per_chunk * 8)
                chunk_scratch = scratch_address + Int64(chunk) * Int64(self.records_per_chunk * 4)
                source_rank = chunk // Int32(self.one_round_cta_count)
                for slot in cutlass.range_constexpr(keep):
                    if Int32(slot) < record_counts[chunk_round]:
                        self._write_pool_row(
                            kept_records[chunk_round * keep + slot],
                            kept_slots[chunk_round * keep + slot],
                            source_rank,
                            prefix,
                            metadata_address,
                            None,
                        )
                for extra in cutlass.range(record_counts[chunk_round] - Int32(keep), unroll=1):
                    # Relaxed, as in pass 1: a weak load could hit an L1 line from before this call's route.
                    self._write_pool_row(
                        _ld_relaxed_sys_b64(chunk_address + Int64(Int32(keep) + extra) * Int64(8)),
                        cute.arch.load(
                            cute.make_ptr(
                                Int32,
                                chunk_scratch + Int64(Int32(keep) + extra) * Int64(4),
                                AddressSpace.gmem,
                                assumed_align=4,
                            ),
                            Int32,
                        ),
                        source_rank,
                        prefix,
                        metadata_address,
                        None,
                    )
        # The payload: every pusher CTA's unpack (its plane rows), acquired before the CTA barrier that precedes
        # metadata_ready. The unpackers also read the routes, so they are zeroed only after it.
        if thread_idx == Int32(0):
            unpack_done = device_workspace.ptr(self.unpack_done_region)
            while cute.arch.load(unpack_done, Int32, sem="acquire", scope="gpu") != Int32(self.one_round_cta_count):
                nanosleep(self.wait_sleep_cycles)
        cute.arch.sync_warp()
        cute.arch.sync_threads()
        for chunk_round in cutlass.range_constexpr(rounds):
            chunk = Int32(chunk_round * self.threads_per_cta) + thread_idx
            if chunk < Int32(self.chunk_count):
                chunk_address = records_address + Int64(chunk) * Int64(self.records_per_chunk * 8)
                for slot in cutlass.range(record_counts[chunk_round], unroll=1):
                    stg_b64(chunk_address + Int64(slot) * Int64(8), Int64(0))
        cute.arch.sync_warp()
        cute.arch.sync_threads()
        if thread_idx == Int32(0):
            cute.arch.atomic_add(
                device_workspace.ptr(self.metadata_ready_region),
                Int32(1),
                sem="release",
                scope="gpu",
            )
            # Every pusher CTA read the epoch before it released its unpack, all of which were acquired.
            cute.arch.store(device_workspace.ptr(self.epoch_region), epoch + Int32(1))

    @cute.jit
    def _write_pool_row(
        self,
        record: Int64,
        in_expert: Int32,
        source_rank: Int32,
        prefix: cute.Tensor,
        metadata_address: Int64,
        score_address: Optional[Int64],
    ) -> None:
        low = Int32(record & Int64(0xFFFFFFFF))
        local_expert = (low >> Int32(self.record_token_bits + self.record_slot_bits)) & Int32(
            (1 << self.record_expert_bits) - 1
        )
        pool_row = prefix[local_expert] + in_expert
        metadata = TokenSrcMetadata(
            src_rank=source_rank,
            src_token=low & Int32((1 << self.record_token_bits) - 1),
            src_topk=(low >> Int32(self.record_token_bits))
            & Int32((1 << self.record_slot_bits) - 1),
        )
        stg_b64(
            metadata_address + Int64(pool_row) * Int64(TokenSrcMetadata.nbytes), metadata.pack()
        )
        if cutlass.const_expr(score_address is not None):
            stg_f32(
                score_address + Int64(pool_row) * Int64(4), _s32_as_f32(Int32(record >> Int64(32)))
            )


__all__ = ["_OneRoundRouter"]
