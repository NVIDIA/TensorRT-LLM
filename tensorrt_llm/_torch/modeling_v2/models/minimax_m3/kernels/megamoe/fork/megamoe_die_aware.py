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
# FORKED_FROM: tensorrt_llm/_torch/cute_dsl_kernels/megamoe_die_aware.py@0d95ec46cc
"""Die-aware (``n_split``) scheduling for the generation-phase MegaMoE kernel, ported from upstream.

A Rubin GPU has two dies, each with its own HBM. With ``die_aware`` the host stores every local expert's FC1 and FC2
weight rows (and their scale factors) die-major: rows ``[h * N / 2, (h + 1) * N / 2)`` of expert ``e`` are entry
``h * E + e`` of a ``(2E, ...)`` tensor whose half ``h`` lives in die ``h``'s memory (``megamoe_die_placement``). Each
cluster claims the weight-row half of its own die from per-die FC1 / FC2 work counters (four streams, index
``die * 2 + phase``), so its weight stream stays on its die's HBM, and steals the other die's work once its own is
claimed. The global ``tile_m_idx`` of every tile is unchanged, so the FC1 / FC2 outputs land where they do without
the split and the results are bitwise those of the die-blind kernel.

FC2 needs both dies' FC1 halves of its token block, so an FC2 tile can become claimable on one die while the other
die still holds its FC1 work. The cluster leader therefore decides each claim (:func:`_n_split_decide_claim`): an FC1
tile is never queued behind an FC2 tile whose FC1 slots may still be incomplete, and the scheduler never waits while
holding a tile.

The claim loop, the FC2 gate helpers, the owner mapping and the leader-decided claim are upstream's verbatim. Two
deliberate differences, both kept off the claim protocol:

* The die comes from ``%smid`` (``(smid >> 1) & 1``, verified against the driver's locality-domain split; an SM -> die
  table replaces the formula where the init census disagrees), because ``%locality_domain_id`` does not assemble with
  the CUDA 13.4 toolchain. The leader's die is broadcast to the cluster, so every CTA of a cluster maps work the same
  way by construction. A wrong die costs locality only: any cluster may claim any work in the steal pass.
* The tail stays ours (``tail_single_sync``); upstream couples a last-arriver tail to this mode.

Prefill (opt-in, :class:`DieSplitGroupedFc12Scheduler`): the grouped, grid-stride prefill kernel reads the same
die-major weights. Each cluster registers once on its die and grid-strides over its die's half of every expert's
weight-row blocks only, in the stock group order; the tiles, their K order and their output coordinates are those of
the die-blind kernel, so the results are bitwise the same.
"""

import functools
import math
from typing import ClassVar, Optional, Tuple

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import (
    Boolean,
    Int32,
    T,
    dsl_user_op,
    extract_mlir_values,
    new_from_mlir_values,
)

from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.api import ImplDesc, ProblemDesc
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.dsl_helpers import spin_peek

from .cutedsl_megamoe.helpers.ptx_helpers import nanosleep
from .cutedsl_megamoe.kernel_src.schedulers.base import SchedulerWorkTileBase
from .cutedsl_megamoe.kernel_src.schedulers.fc12_mapping import (
    BlockPhase,
    create_fc12_task_mapping_state,
    create_phase_interleaved_fc12_mapping_state,
    make_fc12_done_tile,
    map_phase_interleaved_fc12_work_id,
    probe_phase_interleaved_fc2_slot,
    reset_phase_interleaved_cursors_for_owner,
    resolve_phase_interleaved_fc1_claim_target,
)
from .cutedsl_megamoe.kernel_src.schedulers.fc12_scheduler import (
    BlackwellFusedFc12Scheduler,
    PhaseInterleavedFc12Scheduler,
    _PhaseInterleaveControlState,
    _to_fc12_mapping_cta_coord,
    minimum_phase_interleave_fc1_claims,
)
from .cutedsl_megamoe.kernel_src.schedulers.non_clc_mixed_cga import NonClcMixedCgaSchedulerWorker
from .cutedsl_megamoe.kernel_src.schedulers.work_id_claim import GridStrideWorkIdState

__all__ = [
    "DIE_COUNT",
    "DieAwarePhaseInterleavedFc12Scheduler",
    "DieSplitGroupedFc12Scheduler",
    "die_aware_scheduler_type",
    "die_split_scheduler_type",
    "die_of_smid_formula",
    "die_table_words",
]

#: Dies (locality domains) per Rubin GPU.
DIE_COUNT = 2
#: SM ids the die table covers.
DIE_TABLE_SMS = 256


def die_of_smid_formula(smid: int) -> int:
    """The die of SM ``smid`` by the formula verified on VR200 (P-DIE probe, 200 / 200 green-split SMs)."""
    return (int(smid) >> 1) & 1


def die_table_words(die_of_sm) -> Optional[Tuple[int, ...]]:
    """Pack an SM -> die map (a sequence indexed by smid, values 0 / 1) into eight 32-bit words, or None when it
    equals the formula on every SM it covers (the kernel then evaluates the formula)."""
    dies = [die_of_smid_formula(smid) for smid in range(DIE_TABLE_SMS)]
    for smid, die in enumerate(die_of_sm):
        if smid >= DIE_TABLE_SMS:
            raise ValueError(f"SM id {smid} is outside the {DIE_TABLE_SMS}-entry die table.")
        if die not in (0, 1):
            raise ValueError(f"SM {smid} has die {die!r}; expected 0 or 1.")
        dies[smid] = int(die)
    if all(die == die_of_smid_formula(smid) for smid, die in enumerate(dies)):
        return None
    return tuple(
        sum(dies[32 * word + bit] << bit for bit in range(32))
        for word in range(DIE_TABLE_SMS // 32)
    )


@dsl_user_op
def _read_smid(*, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %smid;",
            "=r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _die_of_smid(smid: Int32, table_words) -> Int32:
    """This SM's die: ``(smid >> 1) & 1``, or the packed table's bit when the census disagreed with the formula."""
    die = (smid >> Int32(1)) & Int32(1)
    if cutlass.const_expr(table_words is not None):
        word = Int32(0)
        word_idx = smid >> Int32(5)
        for idx in cutlass.range_constexpr(len(table_words)):
            if word_idx == Int32(idx):
                word = Int32(table_words[idx])
        die = (word >> (smid & Int32(31))) & Int32(1)
    return die


class _DieAwareControlState(_PhaseInterleaveControlState):
    """Per-cluster cadence state plus the FC2 gate's pending set (leader lane 0 only, -1 = none: slots of the last
    three FC2 tiles committed unready, and one unready FC2 id parked in favour of FC1 work) and the steal flag."""

    def __init__(
        self,
        prologue_remaining: Int32,
        cycle_position: Int32,
        fc1_exhausted: Boolean,
        fc2_exhausted: Boolean,
        prologue_claims_synchronized: Boolean,
        fc2_pending_slot_0: Int32,
        fc2_pending_slot_1: Int32,
        fc2_pending_slot_2: Int32,
        fc2_parked_id: Int32,
        stealing: Boolean,
        fc1_preclaimed_id: Int32,
    ) -> None:
        super().__init__(
            prologue_remaining,
            cycle_position,
            fc1_exhausted,
            fc2_exhausted,
            prologue_claims_synchronized,
        )
        self.fc2_pending_slot_0 = fc2_pending_slot_0
        self.fc2_pending_slot_1 = fc2_pending_slot_1
        self.fc2_pending_slot_2 = fc2_pending_slot_2
        self.fc2_parked_id = fc2_parked_id
        self.stealing = stealing  # the steal pass over the other die's streams has begun
        # An own-die FC1 id the leader claimed before the routing counts landed (-1 = none); the first FC1 claim
        # decision uses it instead of a counter atomic.
        self.fc1_preclaimed_id = fc1_preclaimed_id

    def _fields(self) -> Tuple:
        return (
            self.prologue_remaining,
            self.cycle_position,
            self.fc1_exhausted,
            self.fc2_exhausted,
            self.prologue_claims_synchronized,
            self.fc2_pending_slot_0,
            self.fc2_pending_slot_1,
            self.fc2_pending_slot_2,
            self.fc2_parked_id,
            self.stealing,
            self.fc1_preclaimed_id,
        )


@cute.jit
def _n_split_slot_complete(
    slot: Int32, fc1_done_pointer: cute.Pointer, threshold: Int32, slot_cta_count: Int32
) -> Boolean:
    """True iff the ``slot_cta_count`` consecutive fc1_done slots from ``slot`` have reached ``threshold``. Relaxed
    loads, one each, never a spin: the FC2 TMA warp acquire-waits on the slot itself."""
    complete = Boolean(True)
    for cta_m in cutlass.range(slot_cta_count, unroll=1):
        value = cute.arch.load(
            fc1_done_pointer + slot + cta_m, fc1_done_pointer.dtype, sem="relaxed", scope="gpu"
        )
        complete = complete and (value >= threshold)
    return complete


@cute.jit
def _n_split_refresh_pending_slots(
    pending_0: Int32,
    pending_1: Int32,
    pending_2: Int32,
    fc1_done_pointer: cute.Pointer,
    threshold: Int32,
    mapping_state,
) -> Tuple[Int32, Int32, Int32]:
    """Refresh the three pending slots with relaxed loads. For each CTA offset, issue the three loads before
    combining readiness; empty entries probe slot 0 and remain -1."""
    base_0 = cutlass.max(pending_0, Int32(0))
    base_1 = cutlass.max(pending_1, Int32(0))
    base_2 = cutlass.max(pending_2, Int32(0))
    complete_0 = Boolean(True)
    complete_1 = Boolean(True)
    complete_2 = Boolean(True)
    for cta_m in cutlass.range_constexpr(mapping_state.mapping_cluster_shape_mn[0]):
        value_0 = cute.arch.load(
            fc1_done_pointer + base_0 + Int32(cta_m),
            fc1_done_pointer.dtype,
            sem="relaxed",
            scope="gpu",
        )
        value_1 = cute.arch.load(
            fc1_done_pointer + base_1 + Int32(cta_m),
            fc1_done_pointer.dtype,
            sem="relaxed",
            scope="gpu",
        )
        value_2 = cute.arch.load(
            fc1_done_pointer + base_2 + Int32(cta_m),
            fc1_done_pointer.dtype,
            sem="relaxed",
            scope="gpu",
        )
        complete_0 = complete_0 and (value_0 >= threshold)
        complete_1 = complete_1 and (value_1 >= threshold)
        complete_2 = complete_2 and (value_2 >= threshold)
    refreshed_0 = pending_0
    if complete_0:
        refreshed_0 = Int32(-1)
    else:
        refreshed_0 = refreshed_0
    refreshed_1 = pending_1
    if complete_1:
        refreshed_1 = Int32(-1)
    else:
        refreshed_1 = refreshed_1
    refreshed_2 = pending_2
    if complete_2:
        refreshed_2 = Int32(-1)
    else:
        refreshed_2 = refreshed_2
    return refreshed_0, refreshed_1, refreshed_2


@cute.jit
def _n_split_decide_claim(
    context, pending_0: Int32, pending_1: Int32, pending_2: Int32, parked_id: Int32
) -> Tuple[Int32, Int32, Int32, Int32, Int32, Int32]:
    """Leader-side claim decision of the FC2 gate (lane 0 of the leader CTA, called by ``claim_leader_decided``).

    ``pending_0..2`` are the slots of committed FC2 tiles not yet seen complete, ``parked_id`` an FC2 id claimed but
    not used. ``claim_code``: 1 = FC1 claim, 0 = FC2 tile with complete slots (or past the stream end), 2 = FC2 tile
    committed unready (the caller adds its slot to the pending set after mapping). A cadence FC1 claim needs the
    pending set empty; an unready FC2 id is parked while FC1 is allowed. With FC2 exhausted and FC1 blocked the leader
    waits (nanosleep + refresh): it holds no tile and its queued FC1 tiles sit ahead of the waiting FC2 tiles, whereas
    burning FC2 ids live-locks. ``context`` is a tuple (closures are not supported in the claim's runtime regions),
    unpacked below."""
    (
        cadence_fc1,
        fc1_exhausted,
        fc2_exhausted,
        fc1_counter_pointer,
        fc2_counter_pointer,
        fc1_done_pointer,
        fc1_tiles_per_block,
        slot_cta_count,
        mapping_state,
        fc1_preclaimed_id,
    ) = context

    fc1_blocked = Boolean(False)
    if not fc1_exhausted:
        # Nothing pending: the refresh would only probe slot 0 and keep every entry at -1, so its loads are skipped.
        if (pending_0 >= Int32(0)) or (pending_1 >= Int32(0)) or (pending_2 >= Int32(0)):
            pending_0, pending_1, pending_2 = _n_split_refresh_pending_slots(
                pending_0,
                pending_1,
                pending_2,
                fc1_done_pointer,
                fc1_tiles_per_block,
                mapping_state,
            )
        else:
            pending_0 = pending_0
            pending_1 = pending_1
            pending_2 = pending_2
        fc1_blocked = (pending_0 >= Int32(0)) or (pending_1 >= Int32(0)) or (pending_2 >= Int32(0))
        if fc2_exhausted:
            while fc1_blocked:
                nanosleep(1000)
                pending_0, pending_1, pending_2 = _n_split_refresh_pending_slots(
                    pending_0,
                    pending_1,
                    pending_2,
                    fc1_done_pointer,
                    fc1_tiles_per_block,
                    mapping_state,
                )
                fc1_blocked = (
                    (pending_0 >= Int32(0)) or (pending_1 >= Int32(0)) or (pending_2 >= Int32(0))
                )
        else:
            fc1_blocked = fc1_blocked
    else:
        pending_0 = pending_0
        pending_1 = pending_1
        pending_2 = pending_2
        fc1_blocked = fc1_blocked
    fc1_allowed = (not fc1_exhausted) and (not fc1_blocked)
    work_id = Int32(0)
    claim_code = Int32(0)
    if cadence_fc1 and fc1_allowed:
        if fc1_preclaimed_id >= Int32(0):
            work_id = fc1_preclaimed_id
        else:
            work_id = cute.arch.atomic_add(fc1_counter_pointer, Int32(1))
        claim_code = Int32(1)
        parked_id = parked_id
    else:
        candidate = parked_id
        if candidate < Int32(0):
            candidate = cute.arch.atomic_add(fc2_counter_pointer, Int32(1))
        else:
            candidate = candidate
        if fc1_exhausted:
            # No FC1 can follow in this pass: commit without a seek or load (claim_code 2).
            work_id = candidate
            claim_code = Int32(2)
            parked_id = Int32(-1)
        else:
            has_id, slot = probe_phase_interleaved_fc2_slot(candidate, mapping_state)
            ready = Boolean(True)
            if has_id:
                ready = _n_split_slot_complete(
                    slot, fc1_done_pointer, fc1_tiles_per_block, slot_cta_count
                )
            else:
                ready = ready
            if ready:
                work_id = candidate
                claim_code = Int32(0)
                parked_id = Int32(-1)
            else:
                if fc1_allowed:
                    parked_id = candidate
                    work_id = cute.arch.atomic_add(fc1_counter_pointer, Int32(1))
                    claim_code = Int32(1)
                else:
                    # unready and FC1 blocked: commit (claim_code 2)
                    work_id = candidate
                    claim_code = Int32(2)
                    parked_id = Int32(-1)
    return work_id, claim_code, pending_0, pending_1, pending_2, parked_id


class DieAwarePhaseInterleavedFc12Scheduler(PhaseInterleavedFc12Scheduler):
    """Phase-interleaved FC12 scheduling over per-die FC1 / FC2 work streams (upstream ``die_aware``)."""

    #: Packed SM -> die table (eight 32-bit words), or None for the ``(smid >> 1) & 1`` formula. Set per subclass by
    #: :func:`die_aware_scheduler_type`; part of the kernel's compile key through the kernel name.
    die_table_words: ClassVar[Optional[Tuple[int, ...]]] = None
    #: Start each cluster's steady-state cadence at ``block_idx % cycle`` (upstream's stagger). Off: our cadence.
    stagger_cycle: ClassVar[bool] = False

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        super().__init__(problem_desc, impl_desc)
        if self.non_clc_mixed_cga_config.is_mixed:
            raise ValueError(
                "die_aware needs a non-mixed launch (the die is uniform within a physical cluster only)."
            )
        self.die_count = DIE_COUNT
        self.n_split = True
        # One work counter per (die, phase): index = die * 2 + phase (FC1 = +0, FC2 = +1).
        self._work_id_worker = NonClcMixedCgaSchedulerWorker(
            config=self.non_clc_mixed_cga_config,
            work_id_mode=self.work_id_mode,
            stream_count=2 * self.die_count,
        )
        mapping_cluster_tile_n = (
            self.mapping_cta_tile_shape_mnk[1] * self.mapping_cluster_shape_mn[1]
        )
        blocks_fc1 = (
            self.intermediate_gateup_size + mapping_cluster_tile_n - 1
        ) // mapping_cluster_tile_n
        blocks_fc2 = (self.hidden_size + mapping_cluster_tile_n - 1) // mapping_cluster_tile_n
        if blocks_fc1 % self.die_count or blocks_fc2 % self.die_count:
            raise ValueError(
                f"die_aware splits {blocks_fc1} FC1 / {blocks_fc2} FC2 weight-row blocks per token block over "
                f"{self.die_count} dies; both must divide evenly."
            )
        # FC1 CTA tiles per token block = completion count of one fc1_done slot (the kernel's fc2_spin_threshold).
        self.fc1_cta_tiles_per_block = (
            self.intermediate_gateup_size + self.mapping_cta_tile_shape_mnk[1] - 1
        ) // self.mapping_cta_tile_shape_mnk[1]
        # Each die's streams hold its half of every expert's blocks.
        self.blocks_fc1 = blocks_fc1 // self.die_count
        self.blocks_fc2 = blocks_fc2 // self.die_count
        interleave_gcd = math.gcd(self.blocks_fc1, self.blocks_fc2)
        self.interleave_fc2_slots = self.blocks_fc2 // interleave_gcd
        self.interleave_cycle_length = (self.blocks_fc1 + self.blocks_fc2) // interleave_gcd
        # The per-die watermark: _peek_fc1_prologue_watermark reaches it at runtime, so the hint is only the
        # per-cluster prologue floor (the stock check in the base constructor, on the whole-row blocks, is stricter).
        self.minimum_global_fc1_claims = minimum_phase_interleave_fc1_claims(
            blocks_fc1=self.blocks_fc1,
            blocks_fc2=self.blocks_fc2,
            launch_cluster_cnt_merge_as_preferred=self.launch_cluster_cnt_merge_as_preferred,
        )
        self._fc1_done_pointer = None

    @cute.jit
    def assign_device_members(
        self,
        *,
        expert_token_sizes,
        expert_token_prefix_sum,
        actual_expert_shape,
        block_idx,
        smem_workspace,
        smem_base,
        device_workspace,
        is_fallback_cluster=None,
    ) -> None:
        """Initialize per-owner mapping, cadence, gate and counter state; the die is installed later."""
        if cutlass.const_expr((expert_token_sizes is None) == (expert_token_prefix_sum is None)):
            raise ValueError(
                "Exactly one of expert_token_sizes and expert_token_prefix_sum must be provided."
            )
        self.create_scheduler_pipelines(smem_workspace, smem_base)
        self._work_id_worker.assign_device_members(
            is_fallback_cluster=is_fallback_cluster,
            block_idx=block_idx,
            smem_workspace=smem_workspace,
            smem_base=smem_base,
            device_workspace=device_workspace,
        )
        # Runtime Int32 placeholder (not a Python int): keeps the MLIR value count the same before and after
        # select_cluster_die installs the die.
        self._task_mapping_state = create_phase_interleaved_fc12_mapping_state(
            expert_count=self.expert_count,
            intermediate_gateup_size=self.intermediate_gateup_size,
            hidden_size=self.hidden_size,
            mapping_cta_tile_shape_mnk=self.mapping_cta_tile_shape_mnk,
            mapping_cluster_shape_mn=self.mapping_cluster_shape_mn,
            token_padding_block=self.token_padding_block,
            sf_padding_block=self.sf_padding_block,
            is_swap_ab=self.is_swap_ab,
            expert_token_sizes=expert_token_sizes,
            expert_token_prefix_sum=expert_token_prefix_sum,
            owner_index=Int32(0),
            owner_count=self.die_count,
        )
        cycle_position = Int32(0)
        if cutlass.const_expr(self.stagger_cycle):
            cycle_position = Int32(block_idx[2]) % Int32(self.interleave_cycle_length)
        self._control_state = _DieAwareControlState(
            prologue_remaining=Int32(self.fc1_prologue_tiles),
            cycle_position=cycle_position,
            fc1_exhausted=Boolean(False),
            fc2_exhausted=Boolean(False),
            prologue_claims_synchronized=Boolean(False),
            fc2_pending_slot_0=Int32(-1),
            fc2_pending_slot_1=Int32(-1),
            fc2_pending_slot_2=Int32(-1),
            fc2_parked_id=Int32(-1),
            stealing=Boolean(False),
            fc1_preclaimed_id=Int32(-1),
        )
        self._fc1_done_pointer = None

    @cute.jit
    def preclaim_first_fc1(self) -> None:
        """Scheduler warp, after ``select_cluster_die`` and before the routing counts land: the leader CTA's lane 0
        takes this cluster's first own-die FC1 id now, so the first claim needs no counter round trip.

        The first claim is always an FC1 cadence claim with nothing pending (``fc1_prologue_tiles`` is positive), so
        the id is consumed by it. An id past the end of the stream maps to no tile, as a claimed one would.
        """
        work_id_worker = self._work_id_worker
        counter_pointer = work_id_worker.get_atomic_counter_pointer(
            Int32(self._task_mapping_state.owner_index) * Int32(2)
        )
        thread_idx, _, _ = cute.arch.thread_idx()
        claimed = Int32(-1)
        if work_id_worker._work_id_state.is_leader_cta:
            if thread_idx % Int32(32) == Int32(0):
                claimed = cute.arch.atomic_add(counter_pointer, Int32(1))
        self._control_state.fc1_preclaimed_id = claimed
        self._work_id_worker = work_id_worker

    @cute.jit
    def initialize_die_aware(self, die: Int32, fc1_done_pointer) -> None:
        """Once per CTA before ``gen_next_work``: ``die`` is the mapping owner and selects the work counters
        ``2 * die`` (FC1) and ``2 * die + 1`` (FC2); ``fc1_done_pointer`` is the FC2 gate (one Int32 per (expert,
        token block) slot)."""
        self._task_mapping_state.owner_index = Int32(die)
        self._fc1_done_pointer = fc1_done_pointer

    @cute.jit
    def select_cluster_die(self) -> Int32:
        """Scheduler warp, once before the first claim: install the cluster leader's die as this CTA's owner.

        Every CTA's scheduler warp calls it at the same point of the claim sequence (it is one claim-channel
        broadcast), so the whole cluster maps work for the same half whatever the die read returns per SM.
        """
        die = _die_of_smid(cute.arch.make_warp_uniform(_read_smid()), self.die_table_words)
        work_id_worker = self._work_id_worker
        cluster_die = cute.arch.make_warp_uniform(work_id_worker.broadcast_from_leader(die))
        self._work_id_worker = work_id_worker
        self._task_mapping_state.owner_index = cluster_die
        return cluster_die

    @cute.jit
    def _peek_fc1_prologue_watermark(
        self,
        fc1_exhausted: Boolean,
        counter_base: Int32,
        work_id_worker: NonClcMixedCgaSchedulerWorker,
        task_mapping_state,
    ) -> Tuple[Boolean, Boolean, NonClcMixedCgaSchedulerWorker]:
        """Die-aware prologue watermark: peek (never spin) this pass's FC1 counter against the static watermark or the
        end of this owner's FC1 stream. ``reached`` False makes the caller claim one more FC1 tile itself;
        ``fc1_exhausted`` turns True when the stream end clamps the target and the counter has reached it. An already
        exhausted stream returns ``reached`` True without a broadcast. Only the leader's observation is used, broadcast
        through the claim channel, so all CTAs pick the same stream.
        """
        reached = Boolean(True)
        if not fc1_exhausted:
            # Local watermark_code: 0 = below the watermark, 1 = reached, 3 = reached because this owner's FC1 stream
            # ends before the watermark.
            watermark_code = Int32(0)
            fc1_counter_pointer = work_id_worker.get_atomic_counter_pointer(counter_base)
            minimum_claim_count = Int32(self.minimum_global_fc1_claims)
            if spin_peek(fc1_counter_pointer, lambda value: value >= minimum_claim_count):
                watermark_code = Int32(1)
            else:
                claim_target, stream_ends_before_target = (
                    resolve_phase_interleaved_fc1_claim_target(
                        minimum_claim_count, task_mapping_state
                    )
                )
                if spin_peek(fc1_counter_pointer, lambda value: value >= claim_target):
                    watermark_code = Int32(1)
                    if stream_ends_before_target:
                        watermark_code = Int32(3)
            received = cute.arch.make_warp_uniform(
                work_id_worker.broadcast_from_leader(watermark_code)
            )
            reached = received != Int32(0)
            if received == Int32(3):
                fc1_exhausted = Boolean(True)
        return reached, fc1_exhausted, work_id_worker

    @cute.jit
    def gen_next_work(self) -> SchedulerWorkTileBase:
        """Die-aware claim loop over per-die FC1/FC2 counters (index owner * 2 + phase). Pass 1 owner = die, the
        steal pass owner = 1 - die with fresh cursors and cadence; exactly one Done leaves this function.

        The FC1 prologue claims FC1 itself while this pass's counter is below the watermark, so FC1 stays ahead of FC2
        on each die for any cluster count. Every die needs at least one cluster, or the other die's FC2 commits wait on
        FC1 tiles nobody claims. Extension claims never advance the cadence.
        """
        work_tile = make_fc12_done_tile(self.is_swap_ab)
        work_id_worker = self._work_id_worker
        task_mapping_state = self._task_mapping_state
        control_state = self._control_state
        stealing = control_state.stealing
        prologue_remaining = control_state.prologue_remaining
        cycle_position = control_state.cycle_position
        fc1_exhausted = control_state.fc1_exhausted
        fc2_exhausted = control_state.fc2_exhausted
        prologue_claims_synchronized = control_state.prologue_claims_synchronized
        fc2_pending_slot_0 = control_state.fc2_pending_slot_0
        fc2_pending_slot_1 = control_state.fc2_pending_slot_1
        fc2_pending_slot_2 = control_state.fc2_pending_slot_2
        fc2_parked_id = control_state.fc2_parked_id
        fc1_preclaimed_id = control_state.fc1_preclaimed_id
        resolved = Boolean(False)

        while not resolved:
            if fc1_exhausted and fc2_exhausted:
                if stealing:
                    # Both dies exhausted: the only Done that leaves this function.
                    work_tile = make_fc12_done_tile(self.is_swap_ab)
                    resolved = Boolean(True)
                    stealing = stealing
                    task_mapping_state = task_mapping_state
                    prologue_remaining = prologue_remaining
                    cycle_position = cycle_position
                    fc1_exhausted = fc1_exhausted
                    fc2_exhausted = fc2_exhausted
                    prologue_claims_synchronized = prologue_claims_synchronized
                    fc2_pending_slot_0 = fc2_pending_slot_0
                    fc2_pending_slot_1 = fc2_pending_slot_1
                    fc2_pending_slot_2 = fc2_pending_slot_2
                    fc2_parked_id = fc2_parked_id
                    fc1_preclaimed_id = fc1_preclaimed_id
                else:
                    # Own die fully claimed: start the steal pass on the other die's streams.
                    work_tile = work_tile
                    resolved = resolved
                    stealing = Boolean(True)
                    task_mapping_state = reset_phase_interleaved_cursors_for_owner(
                        task_mapping_state, Int32(1) - Int32(task_mapping_state.owner_index)
                    )
                    prologue_remaining = Int32(self.fc1_prologue_tiles)
                    cycle_position = Int32(0)
                    fc1_exhausted = Boolean(False)
                    fc2_exhausted = Boolean(False)
                    prologue_claims_synchronized = Boolean(False)
                    # Pending slots carry over: pass-1 FC2 tiles committed after FC1 exhaustion may still be unready
                    # and block FC1 steals. Nothing is parked (FC2 exhaustion needs a fresh claim).
                    fc2_pending_slot_0 = fc2_pending_slot_0
                    fc2_pending_slot_1 = fc2_pending_slot_1
                    fc2_pending_slot_2 = fc2_pending_slot_2
                    fc2_parked_id = fc2_parked_id
                    fc1_preclaimed_id = fc1_preclaimed_id
            else:
                counter_base = Int32(task_mapping_state.owner_index) * Int32(
                    2
                )  # FC1 = +0, FC2 = +1

                want_fc1 = Boolean(True)
                if prologue_remaining <= Int32(0):
                    is_fc2_slot = (cycle_position * Int32(self.interleave_fc2_slots)) % Int32(
                        self.interleave_cycle_length
                    ) < Int32(self.interleave_fc2_slots)
                    want_fc1 = not is_fc2_slot
                if want_fc1 and fc1_exhausted:
                    want_fc1 = Boolean(False)
                if (not want_fc1) and fc2_exhausted:
                    want_fc1 = Boolean(True)
                # Before this pass's first FC2, peek its FC1 counter; below the watermark claim one more FC1 instead of
                # spinning (counts as prologue, cadence untouched).
                extend_prologue = Boolean(False)
                if (not want_fc1) and (not prologue_claims_synchronized):
                    watermark_reached, fc1_exhausted, work_id_worker = (
                        self._peek_fc1_prologue_watermark(
                            fc1_exhausted, counter_base, work_id_worker, task_mapping_state
                        )
                    )
                    if watermark_reached:
                        prologue_claims_synchronized = Boolean(True)
                    else:
                        extend_prologue = Boolean(True)
                        want_fc1 = Boolean(True)

                linear_work_id = Int32(0)
                claim_code = Int32(0)
                # Liveness: never queue an FC1 tile behind an FC2 tile whose fc1_done slot may be incomplete, and
                # never wait while holding a tile (the running FC1 epilogue signals fc1_done only once the next tile
                # is known). The leader decides in _n_split_decide_claim; the pending set has 3 entries because tile n
                # is claimed before its 2-stage queue slot is acquired.
                cadence_fc1 = want_fc1
                fc1_counter_pointer = work_id_worker.get_atomic_counter_pointer(counter_base)
                fc2_counter_pointer = work_id_worker.get_atomic_counter_pointer(
                    counter_base + Int32(1)
                )
                fc1_done_pointer = self._fc1_done_pointer
                fc1_tiles_per_block = Int32(self.fc1_cta_tiles_per_block)
                slot_cta_count = Int32(self.mapping_cluster_shape_mn[0])
                # read-only operands of the leader's decision, in the order _n_split_decide_claim unpacks them
                decide_context = (
                    cadence_fc1,
                    fc1_exhausted,
                    fc2_exhausted,
                    fc1_counter_pointer,
                    fc2_counter_pointer,
                    fc1_done_pointer,
                    fc1_tiles_per_block,
                    slot_cta_count,
                    task_mapping_state,
                    fc1_preclaimed_id,
                )
                (
                    linear_work_id,
                    claim_code,
                    fc2_pending_slot_0,
                    fc2_pending_slot_1,
                    fc2_pending_slot_2,
                    fc2_parked_id,
                ) = work_id_worker.claim_next_work_leader_decided(
                    _n_split_decide_claim,
                    decide_context,
                    fc2_pending_slot_0,
                    fc2_pending_slot_1,
                    fc2_pending_slot_2,
                    fc2_parked_id,
                )
                if claim_code == Int32(1):
                    # Whatever this claim took, the preclaimed id (the first FC1 claim's) is spent.
                    fc1_preclaimed_id = Int32(-1)
                else:
                    fc1_preclaimed_id = fc1_preclaimed_id
                if (claim_code == Int32(1)) and (not cadence_fc1):
                    extend_prologue = Boolean(True)
                want_fc1 = claim_code == Int32(1)
                phase = Int32(BlockPhase.Linear2)
                if want_fc1:
                    phase = Int32(BlockPhase.Linear1)
                cta_id_in_mapping_cluster = _to_fc12_mapping_cta_coord(
                    work_id_worker.cta_coord_in_preferred_cluster, self.is_swap_ab
                )
                work_tile, stream_has_work, task_mapping_state = map_phase_interleaved_fc12_work_id(
                    linear_work_id, phase, cta_id_in_mapping_cluster, task_mapping_state
                )
                # claim code 2: record the slot of CTA 0 of the mapping cluster (_n_split_slot_complete re-adds the
                # per-CTA offsets); past-the-end ids are never recorded.
                if (claim_code == Int32(2)) and stream_has_work:
                    fc2_pending_slot_2 = fc2_pending_slot_1
                    fc2_pending_slot_1 = fc2_pending_slot_0
                    fc2_pending_slot_0 = (
                        work_tile.cumulative_token_block_count
                        + work_tile.tile_n_idx
                        - cta_id_in_mapping_cluster[0]
                    )
                else:
                    fc2_pending_slot_0 = fc2_pending_slot_0
                    fc2_pending_slot_1 = fc2_pending_slot_1
                    fc2_pending_slot_2 = fc2_pending_slot_2
                if stream_has_work:
                    if prologue_remaining > Int32(0):
                        prologue_remaining = prologue_remaining - Int32(1)
                    else:
                        if not extend_prologue:
                            cycle_position = (cycle_position + Int32(1)) % Int32(
                                self.interleave_cycle_length
                            )
                    resolved = Boolean(True)
                else:
                    # One past-the-end id burned per cluster per stream per pass; never a tile.
                    if want_fc1:
                        fc1_exhausted = Boolean(True)
                    else:
                        fc2_exhausted = Boolean(True)
                stealing = stealing

        control_state.prologue_remaining = prologue_remaining
        control_state.cycle_position = cycle_position
        control_state.fc1_exhausted = fc1_exhausted
        control_state.fc2_exhausted = fc2_exhausted
        control_state.prologue_claims_synchronized = prologue_claims_synchronized
        control_state.fc2_pending_slot_0 = fc2_pending_slot_0
        control_state.fc2_pending_slot_1 = fc2_pending_slot_1
        control_state.fc2_pending_slot_2 = fc2_pending_slot_2
        control_state.fc2_parked_id = fc2_parked_id
        control_state.fc1_preclaimed_id = fc1_preclaimed_id
        control_state.stealing = stealing
        self._work_id_worker = work_id_worker
        self._task_mapping_state = task_mapping_state
        self._control_state = control_state
        return work_tile

    def __extract_mlir_values__(self) -> list:
        values = super().__extract_mlir_values__()
        if self._fc1_done_pointer is not None:
            values.extend(extract_mlir_values(self._fc1_done_pointer))
        return values

    def __new_from_mlir_values__(self, values: list) -> "DieAwarePhaseInterleavedFc12Scheduler":
        pointer_value_count = (
            0
            if self._fc1_done_pointer is None
            else len(extract_mlir_values(self._fc1_done_pointer))
        )
        split = len(values) - pointer_value_count
        result = super().__new_from_mlir_values__(values[:split])
        result._fc1_done_pointer = (
            None
            if self._fc1_done_pointer is None
            else new_from_mlir_values(self._fc1_done_pointer, values[split:])
        )
        for field_name in ("die_count", "n_split", "fc1_cta_tiles_per_block"):
            setattr(result, field_name, getattr(self, field_name))
        return result


@functools.lru_cache(maxsize=None)
def die_aware_scheduler_type(
    table_words: Optional[Tuple[int, ...]] = None, stagger_cycle: bool = False
) -> type:
    """The :class:`DieAwarePhaseInterleavedFc12Scheduler` subclass that reads the die from ``table_words`` (None: the
    formula) and staggers the cadence or not."""
    if table_words is None and not stagger_cycle:
        return DieAwarePhaseInterleavedFc12Scheduler
    if table_words is not None and len(table_words) != DIE_TABLE_SMS // 32:
        raise ValueError(
            f"table_words must hold {DIE_TABLE_SMS // 32} words, got {len(table_words)}."
        )
    name = (
        "DieAwarePhaseInterleavedFc12Scheduler"
        + ("Table" if table_words is not None else "")
        + ("Stagger" if stagger_cycle else "")
    )
    return type(
        name,
        (DieAwarePhaseInterleavedFc12Scheduler,),
        {
            "__module__": __name__,
            "die_table_words": None if table_words is None else tuple(int(w) for w in table_words),
            "stagger_cycle": bool(stagger_cycle),
        },
    )


def die_table_tag(table_words: Optional[Tuple[int, ...]]) -> str:
    """A short compile-key tag for the die source: ``smid_bit1`` or ``table<crc>``."""
    if table_words is None:
        return "smid_bit1"
    import zlib

    crc = zlib.crc32(b"".join(int(w).to_bytes(4, "little") for w in table_words))
    return f"table{crc:08x}"


# ---------------------------------------------------------------------------------------------------------------------
# Prefill: grouped grid-stride scheduling over per-die weight-row halves
# ---------------------------------------------------------------------------------------------------------------------

#: Bits per die in the packed registration counter (die 0 counts in the low half, die 1 in the high half).
_REGISTRATION_DIE_BITS = 16


class DieSplitGroupedFc12Scheduler(BlackwellFusedFc12Scheduler):
    """Grouped FC12 scheduling with every cluster confined to its die's half of the die-major weight rows.

    Before its first claim, each cluster's leader adds itself to one packed per-die registration counter (die 0
    counts in bits 0..15, die 1 in bits 16..31), waits until every launched cluster has registered (all clusters of
    the persistent launch are co-resident, as the kernel's grid-wide tail already requires), and broadcasts
    ``(die, rank on the die, clusters on the die)`` to its cluster once over the claim channel. The cluster then
    grid-strides (start ``rank``, stride ``clusters on the die``) over a mapping that enumerates its die's half of
    every expert's weight-row blocks in the stock group order (the group hint is halved with the per-expert tile
    counts, so the expert groups are the stock ones). Work ids never cross dies, so every tile of each half is
    claimed by exactly one cluster of that die; the published tile carries the global ``tile_m_idx``, so the
    epilogue, the FC2 gate and the token-back see the die-blind tiles. A wrong die read costs locality only (the
    leader's die is used cluster-wide); a die with no cluster would leave its half unclaimed, so the kernel requires
    more resident CTAs than the larger die has SMs.
    """

    #: Packed SM -> die table (eight 32-bit words), or None for the ``(smid >> 1) & 1`` formula. Set per subclass by
    #: :func:`die_split_scheduler_type`; part of the kernel's compile key through the kernel name.
    die_table_words: ClassVar[Optional[Tuple[int, ...]]] = None

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        super().__init__(problem_desc, impl_desc)
        if self.work_id_mode != "grid_stride":
            raise ValueError(
                f"the die split needs grid_stride work ids, got {self.work_id_mode!r}."
            )
        if self.non_clc_mixed_cga_config.is_mixed:
            raise ValueError(
                "the die split needs a non-mixed launch (one cluster shape on both dies)."
            )
        if not self.is_swap_ab:
            raise ValueError(
                "the die split needs the swap-AB mapping (weight rows on the tile M index)."
            )
        if not all(
            isinstance(value, int)
            for value in (self.expert_count, self.intermediate_gateup_size, self.hidden_size)
        ):
            raise ValueError("the die split needs static expert dimensions.")
        cluster_tile_n = self.mapping_cta_tile_shape_mnk[1] * self.mapping_cluster_shape_mn[1]
        for name, rows in (("FC1", self.intermediate_gateup_size), ("FC2", self.hidden_size)):
            if rows % (DIE_COUNT * cluster_tile_n):
                raise ValueError(
                    f"the die split needs whole {cluster_tile_n}-row cluster tiles per die half; "
                    f"{name} has {rows} rows."
                )
        if self.group_hint % DIE_COUNT:
            raise ValueError(f"the die split halves the group hint, got {self.group_hint}.")
        if self.launch_cluster_cnt_merge_as_preferred >= (1 << (_REGISTRATION_DIE_BITS - 1)):
            raise ValueError("too many clusters for the packed registration counter.")
        # The claim channel and one registration counter (reset by the kernel tail like every work-id counter).
        self._registration_worker = NonClcMixedCgaSchedulerWorker(
            config=self.non_clc_mixed_cga_config, work_id_mode="atomic_counter", stream_count=1
        )

    def register_smem_regions(self, smem_workspace) -> None:
        super().register_smem_regions(smem_workspace)
        self._registration_worker.register_smem_regions(smem_workspace)

    def register_device_workspace(self, device_workspace) -> None:
        super().register_device_workspace(device_workspace)
        self._registration_worker.register_device_workspace(device_workspace)

    @cute.jit
    def assign_device_members(
        self,
        *,
        expert_token_sizes,
        expert_token_prefix_sum,
        actual_expert_shape,
        block_idx,
        smem_workspace,
        smem_base,
        device_workspace,
        is_fallback_cluster=None,
    ) -> None:
        """The stock FC12 state over one die half (owner 0 until :meth:`initialize_die_split`) plus the claim
        channel."""
        if cutlass.const_expr((expert_token_sizes is None) == (expert_token_prefix_sum is None)):
            raise ValueError(
                "Exactly one of expert_token_sizes and expert_token_prefix_sum must be provided."
            )
        self.create_scheduler_pipelines(smem_workspace, smem_base)
        self._work_id_worker.assign_device_members(
            is_fallback_cluster=is_fallback_cluster,
            block_idx=block_idx,
            smem_workspace=smem_workspace,
            smem_base=smem_base,
            device_workspace=device_workspace,
        )
        self._registration_worker.assign_device_members(
            is_fallback_cluster=is_fallback_cluster,
            block_idx=block_idx,
            smem_workspace=smem_workspace,
            smem_base=smem_base,
            device_workspace=device_workspace,
        )
        self._task_mapping_state = create_fc12_task_mapping_state(
            expert_count=self.expert_count,
            intermediate_gateup_size=self.intermediate_gateup_size,
            hidden_size=self.hidden_size,
            mapping_cta_tile_shape_mnk=self.mapping_cta_tile_shape_mnk,
            mapping_cluster_shape_mn=self.mapping_cluster_shape_mn,
            group_hint=self.group_hint,
            token_padding_block=self.token_padding_block,
            sf_padding_block=self.sf_padding_block,
            is_swap_ab=self.is_swap_ab,
            expert_token_sizes=expert_token_sizes,
            expert_token_prefix_sum=expert_token_prefix_sum,
            owner_count=DIE_COUNT,
        )

    @cute.jit
    def initialize_die_split(self) -> None:
        """Scheduler warp of every CTA, once before the first claim (one claim-channel broadcast): install the
        cluster's die as the mapping owner and its per-die grid stride."""
        die = _die_of_smid(cute.arch.make_warp_uniform(_read_smid()), self.die_table_words)
        registration_worker = self._registration_worker
        counter = registration_worker.get_atomic_counter_pointer(Int32(0))
        total = Int32(self.launch_cluster_cnt_merge_as_preferred)
        field_mask = Int32((1 << _REGISTRATION_DIE_BITS) - 1)
        shift = die * Int32(_REGISTRATION_DIE_BITS)
        payload = Int32(0)
        if registration_worker._work_id_state.is_leader_cta:
            if cute.arch.lane_idx() == Int32(0):
                previous = cute.arch.atomic_add(counter, Int32(1) << shift)
                leader_rank = (previous >> shift) & field_mask
                seen = cute.arch.load(counter, Int32, sem="acquire", scope="gpu")
                while (seen & field_mask) + (
                    (seen >> Int32(_REGISTRATION_DIE_BITS)) & field_mask
                ) < total:
                    nanosleep(64)
                    seen = cute.arch.load(counter, Int32, sem="acquire", scope="gpu")
                leader_on_die = (seen >> shift) & field_mask
                payload = (
                    die
                    | (leader_rank << Int32(1))
                    | (leader_on_die << Int32(_REGISTRATION_DIE_BITS))
                )
        received = cute.arch.make_warp_uniform(registration_worker.broadcast_from_leader(payload))
        self._registration_worker = registration_worker
        cluster_die = received & Int32(1)
        rank = (received >> Int32(1)) & Int32((1 << (_REGISTRATION_DIE_BITS - 1)) - 1)
        on_die = (received >> Int32(_REGISTRATION_DIE_BITS)) & field_mask
        self._task_mapping_state.owner_index = cluster_die
        self._work_id_worker._work_id_state = GridStrideWorkIdState(
            next_work_id=rank, work_id_stride=on_die
        )

    def __extract_mlir_values__(self) -> list:
        values = super().__extract_mlir_values__()
        values.extend(extract_mlir_values(self._registration_worker))
        return values

    def __new_from_mlir_values__(self, values: list) -> "DieSplitGroupedFc12Scheduler":
        split = len(values) - len(extract_mlir_values(self._registration_worker))
        result = super().__new_from_mlir_values__(values[:split])
        result._registration_worker = new_from_mlir_values(
            self._registration_worker, values[split:]
        )
        return result


@functools.lru_cache(maxsize=None)
def die_split_scheduler_type(table_words: Optional[Tuple[int, ...]] = None) -> type:
    """The :class:`DieSplitGroupedFc12Scheduler` subclass that reads the die from ``table_words`` (None: the
    formula)."""
    if table_words is None:
        return DieSplitGroupedFc12Scheduler
    if len(table_words) != DIE_TABLE_SMS // 32:
        raise ValueError(
            f"table_words must hold {DIE_TABLE_SMS // 32} words, got {len(table_words)}."
        )
    return type(
        "DieSplitGroupedFc12SchedulerTable",
        (DieSplitGroupedFc12Scheduler,),
        {"__module__": __name__, "die_table_words": tuple(int(w) for w in table_words)},
    )
