# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This ModelCore's FC1/FC2 handoff inside the MegaMoE kernel: FC2 k-slices.

The stock kernel counts, per token block, the FC1 tiles that have stored their output, and an FC2 tile waits for the
whole count before it loads its first k-tile. Here each token block has one FC1-done counter per FC2 k-tile
(`plan.fc2_kslices`): an FC1 tile adds to the counter of the k-tile that reads its columns, and the FC2 tile's TMA-B
warp loads k-tile `s` as soon as counter `s` is complete, so FC2 starts while the token block's later FC1 tiles are
still running. The loads, the MMA order and the outputs are unchanged.

* `DepFc12Extension`: the stock work-tile adapter with the k-slice counter index, the per-warp counter poll (one
  lane per k-tile), and the scheduler's FC2 readiness peek over every k-tile.
* `DepFc1Epilogue` / `DepGatedActEpilogue`: the FC1 epilogue signals its k-tile's counter. The stock epilogue
  builds its FC1 epilogue inside `run` with no override point, so `DepGatedActEpilogue` carries a copy of
  `SwapABGatedActEpilogue.run` whose only change is the routed FC1 epilogue's class.
* `DepFc12Mainloop`: the stock mainloop, recording the fc1 weight base pointers for the kernel's L2 prefetch, whose
  TMA-B warp polls the k-slice counters before each FC2 k-tile. The FC2 wait sits inside the stock `run_tma_b` with
  no override point, so this class carries a copy of it whose only change is that wait.

A change to the stock `SwapABGatedActEpilogue.run` or `BlockScaledSwapAbFc12Mainloop.run_tma_b` must be made to
the copies too. The shared expert's tiles keep the stock whole-block counters.
"""

from __future__ import annotations

import dataclasses
from typing import List, Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass._mlir import ir
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import Boolean, Int32, Int64

from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain.symmetric_buffer import (
    SymmetricBufferDevice,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.dsl_helpers import (
    spin_peek,
    spin_wait,
    tma_multicast_mask,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.flag_batch import (
    SysReleaseFlagBatchTracker,
    make_flag_batch_tracker,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.iket_compat import iket
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.ptx_helpers import nanosleep
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.smem_workspace import SmemWorkspace
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.custom_mix_cga_helpers import (
    TmaAtomOrPair,
    bind_executable_tma_load_fields,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega import (
    dynamic_mainloop,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_fc12_epilogue import (  # noqa: E501
    GatedActEpilogueArgs,
    SwapABFc1Epilogue,
    SwapABFc2Epilogue,
    SwapABGatedActEpilogue,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_fc12_extension import (  # noqa: E501
    BlockScaledSwapAbFc12Extension,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_fc12_mainloop import (  # noqa: E501
    BlockScaledSwapAbFc12Mainloop,
    _make_executable_tma_atom_for_cluster,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.schedulers.base import (
    SchedulerConsumer,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.schedulers.fc12_mapping import (
    BlockPhase,
    SwapAbFc12WorkTileInfo,
    peek_ready_bit,
)

#: Sleep between polls of an FC2 tile's k-slice counters, as the stock whole-block wait.
FC2_KSLICE_POLL_SLEEP = 500


@dataclasses.dataclass(frozen=True)
class DepFc12Extension(BlockScaledSwapAbFc12Extension):
    """The stock adapter over per-k-tile FC1-done counters: `fc2_kslice_count` counters per token block,
    slot-major, counter `s` complete at `fc1_tiles_per_fc2_kslice` FC1 tiles (the last at
    `fc1_tiles_last_fc2_kslice`). No ring workspace."""

    fc2_kslice_count: int = 0
    fc1_tiles_per_fc2_kslice: int = 0
    fc1_tiles_last_fc2_kslice: int = 0

    def __new_from_mlir_values__(self, values: List[ir.Value]) -> "DepFc12Extension":
        rebuilt = BlockScaledSwapAbFc12Extension.__new_from_mlir_values__(self, values)
        for name in ("fc2_kslice_count", "fc1_tiles_per_fc2_kslice", "fc1_tiles_last_fc2_kslice"):
            object.__setattr__(rebuilt, name, getattr(self, name))
        return rebuilt

    @cute.jit
    def fc1_done_counter_index(self, work_tile: SwapAbFc12WorkTileInfo) -> Int32:
        """The counter an FC1 tile signals: its token block's counter for the FC2 k-tile that reads its columns."""
        token_block = work_tile.cumulative_token_block_count + work_tile.tile_n_idx
        return token_block * Int32(self.fc2_kslice_count) + work_tile.tile_m_idx // Int32(
            self.fc1_tiles_per_fc2_kslice
        )

    @cute.jit
    def fc2_kslice_ready_mask(self, work_tile: SwapAbFc12WorkTileInfo) -> Int32:
        """One acquire poll of an FC2 tile's k-slice counters, one lane per k-tile (the whole warp calls it).

        Bit `s` is set once k-tile `s`'s FC1 tiles have all signalled; lanes past the last k-tile vote ready, so -1
        means the whole token block is ready. The warp barrier after the vote orders every lane's acquire before the
        work any lane of the warp issues next (the TMA loads, or the tile's publication)."""
        lane_idx = cute.arch.lane_idx()
        counter_base = (work_tile.cumulative_token_block_count + work_tile.tile_n_idx) * Int32(
            self.fc2_kslice_count
        )
        ready = Boolean(True)
        if lane_idx < Int32(self.fc2_kslice_count):
            need = Int32(self.fc1_tiles_per_fc2_kslice)
            if cutlass.const_expr(self.fc1_tiles_last_fc2_kslice != self.fc1_tiles_per_fc2_kslice):
                if lane_idx == Int32(self.fc2_kslice_count - 1):
                    need = Int32(self.fc1_tiles_last_fc2_kslice)
            value = cute.arch.load(
                self.fc1_done_counter_pointer + (counter_base + lane_idx),
                Int32,
                sem="acquire",
                scope="gpu",
            )
            ready = value >= need
        ready_mask = Int32(cute.arch.vote_ballot_sync(ready))
        cute.arch.sync_warp()
        return ready_mask

    @cute.jit
    def wait_fc2_kslice(
        self, work_tile: SwapAbFc12WorkTileInfo, ready_mask: Int32, k_tile_idx: Int32
    ) -> Int32:
        """Poll until k-tile `k_tile_idx` is ready; returns the latest mask (the whole warp calls it)."""
        while ((ready_mask >> k_tile_idx) & Int32(1)) == Int32(0):
            nanosleep(FC2_KSLICE_POLL_SLEEP)
            ready_mask = self.fc2_kslice_ready_mask(work_tile)
        return ready_mask

    @cute.jit
    def prepare_work_tile(self, work_tile: SwapAbFc12WorkTileInfo) -> SwapAbFc12WorkTileInfo:
        """Pack kernel readiness observations into the published tile flags: the stock FC1 input peek, and an FC2
        tile is ready once every k-slice counter of its token block is."""
        phase_and_flags = work_tile.phase_and_flags
        if work_tile.is_valid_tile:
            is_fc1 = work_tile.phase == Int32(BlockPhase.Linear1)
            is_fc2 = work_tile.phase == Int32(BlockPhase.Linear2)

            if cutlass.const_expr(self.fc1_ready_counter_pointer is not None):
                if is_fc1:
                    counter_slot = work_tile.cumulative_token_block_count + work_tile.tile_n_idx
                    counter_pointer = self.fc1_ready_counter_pointer + counter_slot
                    peek_flag = Int32(0)
                    if spin_peek(
                        counter_pointer, lambda value: value >= work_tile.valid_tokens_in_cta_tile
                    ):
                        peek_flag = Int32(peek_ready_bit)
                    phase_and_flags = work_tile.phase_and_flags | peek_flag

            if is_fc2:
                peek_flag = Int32(0)
                if self.fc2_kslice_ready_mask(work_tile) == Int32(-1):
                    peek_flag = Int32(peek_ready_bit)
                phase_and_flags = work_tile.phase_and_flags | peek_flag

        return SwapAbFc12WorkTileInfo(
            expert_idx=work_tile.expert_idx,
            tile_m_idx=work_tile.tile_m_idx,
            tile_n_idx=work_tile.tile_n_idx,
            cumulative_data_physical_row=work_tile.cumulative_data_physical_row,
            cumulative_sf_physical_row=work_tile.cumulative_sf_physical_row,
            cumulative_token_block_count=work_tile.cumulative_token_block_count,
            valid_tokens_in_cta_tile=work_tile.valid_tokens_in_cta_tile,
            phase_and_flags=phase_and_flags,
        )


class DepFc1Epilogue(SwapABFc1Epilogue):
    """The stock FC1 epilogue, signalling the counter of the FC2 k-tile that reads its tile's columns
    (`DepFc12Extension.fc1_done_counter_index`). Every FC1 tile is in bound under the k-slices
    (`plan.fc2_kslices`), so every tile signals."""

    @cute.jit
    def _done_flag_address(self, work_tile_info) -> Int64:
        slot = self.kernel_extension.fc1_done_counter_index(work_tile_info)
        return (self.fc1_done_counter.iterator + slot).toint()


class DepGatedActEpilogue(SwapABGatedActEpilogue):
    """The stock gated-activation epilogue whose routed FC1 tiles run as `DepFc1Epilogue` (module docstring)."""

    # --- The stock run (copied; see the module docstring). ---
    @cute.jit
    def run(
        self,
        smem_workspace: SmemWorkspace,
        smem_base: cute.Pointer,
        tmem_ptr: cute.Pointer,
        acc_pipeline,
        # ── Sched ────────────────────────────────────────────────────────
        sched_consumer: SchedulerConsumer,
        kernel_extension: BlockScaledSwapAbFc12Extension,
        # ── tensors ──────────────────────────────────
        tma_atom_fc1_output: cute.CopyAtom,
        fc1_output: cute.Tensor,  # Domain of fake (m, n, l)
        fc1_output_sf: cute.Tensor,  # Domain of fake (m, n, l)
        tma_atom_fc2_output: Optional[cute.CopyAtom],
        fc2_tma_output: Optional[cute.Tensor],  # Domain (physical_token, hidden, l=1)
        fc2_output: cute.Tensor,  # MoE domain (token, topk, hidden)
        fc1_done_counter: cute.Tensor,  # 1D tensor
        tidx: cutlass.Int32,
        token_src_metadata: Optional[cute.Tensor],
        fc2_done_counter: Optional[cute.Tensor],
        fc2_output_sf: Optional[cute.Tensor],
        peer_rank_ptr_mapper: Optional[SymmetricBufferDevice],
        optional_epi_args: Optional[GatedActEpilogueArgs] = None,
        relay_landing: Optional[
            cute.Tensor
        ] = None,  # (slot, message, k, hidden) BF16 landing on the rail peer (internode)
        fc2_done_fanout=None,  # internode: fans the fc2_done increments out to the node peers' mirrors (make_tracker)
        shared_args: Optional[dict] = None,
    ):
        if cutlass.const_expr(not smem_workspace.finalized):
            raise RuntimeError("SwapABGatedActEpilogue.run requires a finalized SmemWorkspace.")
        if cutlass.const_expr(optional_epi_args is None):
            optional_epi_args = GatedActEpilogueArgs(
                fc1_alpha=None, fc2_alpha=None, fc1_norm_const=None, topk_scores=None
            )
        fc1_staging_pointer = smem_workspace.ptr(self.fc1_staging_region, smem_base)
        if cutlass.const_expr(self.act_scale_scratch_enabled):
            fc1_act_scale_scratch_pointer = smem_workspace.ptr(
                self.fc1_act_scale_scratch_region, smem_base
            )
        else:
            if cutlass.const_expr(optional_epi_args.fc1_activation_per_token_scale is not None):
                raise ValueError(
                    "fc1_activation_per_token_scale was passed, but the descriptor does not enable it "
                    "(problem_desc['fc1_activation_per_token_scale'] must be True), so no SMEM scratch was reserved."
                )
            fc1_act_scale_scratch_pointer = None
        if cutlass.const_expr(self.fc2_tma_stages > 0):
            fc2_smem_tensor = smem_workspace.tensor(self.fc2_staging_region, smem_base)
        else:
            fc2_smem_tensor = None
        if cutlass.const_expr(
            self.fc2_use_tma and (tma_atom_fc2_output is None or fc2_tma_output is None)
        ):
            raise ValueError("FC2 TMA store requires a TMA atom and token-major output tensor.")
        if cutlass.const_expr(
            self.communication_enabled
            and (token_src_metadata is None or peer_rank_ptr_mapper is None)
        ):
            raise ValueError(
                "Communication-enabled Epilogue requires token metadata and a peer pointer mapper."
            )
        if cutlass.const_expr(self.publish_fc2_done and fc2_done_counter is None):
            raise ValueError("fc2_done publication requires an FC2 done counter.")
        if cutlass.const_expr(self.token_back_push_sf and fc2_output_sf is None):
            raise ValueError("Quantized token-back requires an FC2 output scale tensor.")
        tmem_acc = cute.make_tensor(
            cute.recast_ptr(tmem_ptr, dtype=cutlass.Float32),
            cute.make_layout(self.accumulator_shape, stride=self.accumulator_stride),
        )

        fc1_epi = DepFc1Epilogue(
            self,
            tidx,
            fc1_staging_pointer,
            fc1_act_scale_scratch_pointer,
            kernel_extension,
            tma_atom_fc1_output,
            fc1_output,
            fc1_output_sf,
            fc1_done_counter,
            optional_epi_args,
        )
        fc2_epi = self._make_fc2_epilogue(
            tidx,
            fc2_smem_tensor,
            tma_atom_fc2_output,
            fc2_tma_output,
            fc2_output,
            token_src_metadata,
            fc2_done_counter,
            fc2_output_sf,
            peer_rank_ptr_mapper,
            optional_epi_args,
            relay_landing,
        )

        if cutlass.const_expr(self.fuse_shared):
            no_scale_args = GatedActEpilogueArgs(
                fc1_alpha=None, fc2_alpha=None, fc1_norm_const=None, topk_scores=None
            )
            shared_fc1_epi = SwapABFc1Epilogue(
                self,
                tidx,
                smem_workspace.ptr(self.shared_fc1_staging_region, smem_base),
                None,
                shared_args["kernel_extension"],
                shared_args["fc1_output_tma_atom"],
                shared_args["fc1_output_tma_tensor"],
                shared_args["fc1_output_sf"],
                shared_args["fc1_done_counter"],
                no_scale_args,
                overrides=self.shared_fc1_overrides,
            )
            shared_fc2_epi = SwapABFc2Epilogue(
                self,
                tidx,
                None if self.fc2_use_tma else fc2_smem_tensor,
                None,
                None,
                shared_args["output"],
                None,
                None,
                None,
                None,
                no_scale_args,
                local_stg=self.fc2_use_tma,
            )

        acc_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_accumulator_pipeline_stages
        )
        wait_only_named_barrier = self.epilogue_sync_barrier()
        is_odd_turn = cutlass.Int32(1)
        work_tile_info = sched_consumer.consume_work()
        # With per-token scales the epilogue runs one work tile ahead on the scheduler ring: the
        # next tile's scale loads are issued before the current tile is processed, so their
        # latency hides behind a whole tile instead of sitting in front of the activation. A
        # prefetch may only be issued once at least one acc wait lies behind it: in the EP kernel
        # that wait is what orders the pool reads after every rank's router pushes. So the CTA's
        # first FC1 tile loads its own scales after its acc wait (the one exposed load per CTA) and
        # prefetches the next tile from there; every other tile is prefetched at the loop top.
        prefetch_act_scales = cutlass.const_expr(
            optional_epi_args.fc1_activation_per_token_scale is not None
        )
        # Whether the CURRENT tile's first-half scales sit in the prefetch registers.
        act_scales_prefetched = cutlass.Int32(0)
        loop_iteration = cutlass.Int32(0)

        if cutlass.const_expr(fc2_done_fanout is not None):
            # Internode: the tracker also increments the node peers' fc2_done mirrors (component-defined).
            flag_tracker = fc2_done_fanout.make_tracker(
                peer_rank_ptr_mapper,
                phase=cutlass.Int32(work_tile_info.phase),
                thread_idx=tidx % (self._EpilogueWarpCnt * 32),
            )
        elif cutlass.const_expr(self.fc2_done_release_scope == "sys"):
            # fc2_done is acquired by other ranks at system scope (internode without fanout): lane-batched
            # red.release.sys; the warp-batched async publisher only exists at gpu scope.
            flag_tracker = SysReleaseFlagBatchTracker(
                flag_address=Int64(0),
                accumulated_flags=cutlass.Int32(0),
                phase=cutlass.Int32(work_tile_info.phase),
                thread_idx=tidx % (self._EpilogueWarpCnt * 32),
            )
        else:
            flag_tracker = make_flag_batch_tracker(
                self.epi_async_release,
                flag_address=Int64(0),
                accumulated_flags=cutlass.Int32(0),
                phase=cutlass.Int32(work_tile_info.phase),
                thread_idx=tidx % (self._EpilogueWarpCnt * 32),
            )

        while work_tile_info.is_valid_tile:
            if cutlass.const_expr(prefetch_act_scales):
                # The current tile is valid, so the scheduler publishes at least a terminal tile
                # after it: consuming here cannot block forever. Stage the current tile's scales
                # (from the registers prefetched last iteration) before those registers are
                # reloaded for the next tile.
                next_work_tile_info = sched_consumer.consume_work()
                next_act_scales_prefetched = cutlass.Int32(0)
                if work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1):
                    if act_scales_prefetched == cutlass.Int32(1):
                        fc1_epi.stage_act_scales(work_tile_info)
                        fc1_epi.prefetch_act_scales(next_work_tile_info)
                    # else: fc1_epi loads + stages this tile after its acc wait, then prefetches
                    # the next one itself (the registers are busy until then).
                    next_act_scales_prefetched = cutlass.Int32(1)
                elif loop_iteration > cutlass.Int32(0):
                    fc1_epi.prefetch_act_scales(next_work_tile_info)
                    next_act_scales_prefetched = cutlass.Int32(1)
            if cutlass.const_expr(self.overlapping_accum):
                tmem_stage_idx = acc_consumer_state.phase
            else:
                tmem_stage_idx = acc_consumer_state.index
            tmem_acc_current = tmem_acc[None, None, tmem_stage_idx]
            is_shared = cutlass.Boolean(False)
            if cutlass.const_expr(self.fuse_shared):
                is_shared = work_tile_info.phase >= cutlass.Int32(BlockPhase.SharedLinear1)
            if work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1):
                # The __call__ args should only take the while loop args, leave all loop irrevalent args to the init.
                fc1_epi(
                    work_tile_info=work_tile_info,
                    tmem_acc_tensor=tmem_acc_current,
                    acc_pipeline=acc_pipeline,
                    acc_consumer_state=acc_consumer_state,
                    is_odd_turn=is_odd_turn,
                    act_scales_staged=act_scales_prefetched,
                    next_work_tile_info=next_work_tile_info
                    if cutlass.const_expr(prefetch_act_scales)
                    else None,
                )
            elif is_shared:
                if cutlass.const_expr(self.fuse_shared):
                    if work_tile_info.phase == cutlass.Int32(BlockPhase.SharedLinear1):
                        shared_fc1_epi(
                            work_tile_info=work_tile_info,
                            tmem_acc_tensor=tmem_acc_current,
                            acc_pipeline=acc_pipeline,
                            acc_consumer_state=acc_consumer_state,
                            is_odd_turn=is_odd_turn,
                            act_scales_staged=cutlass.Int32(0),
                        )
                    else:
                        shared_fc2_epi(
                            work_tile_info=work_tile_info,
                            tmem_acc_tensor=tmem_acc_current,
                            acc_pipeline=acc_pipeline,
                            acc_consumer_state=acc_consumer_state,
                            is_odd_turn=is_odd_turn,
                        )
            else:
                # The __call__ args should only take the while loop args, leave all loop irrevalent args to the init.
                fc2_epi(
                    work_tile_info=work_tile_info,
                    tmem_acc_tensor=tmem_acc_current,
                    acc_pipeline=acc_pipeline,
                    acc_consumer_state=acc_consumer_state,
                    is_odd_turn=is_odd_turn,
                )
            if cutlass.const_expr(prefetch_act_scales):
                act_scales_prefetched = next_act_scales_prefetched
                loop_iteration = loop_iteration + cutlass.Int32(1)
            prev_work_tile_info = work_tile_info
            cur_was_linear1 = prev_work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)
            cur_was_shared = is_shared

            acc_consumer_state.advance()
            if cutlass.const_expr(self.overlapping_accum):
                is_odd_turn = cutlass.Int32(1) - is_odd_turn

            if cutlass.const_expr(self.fuse_shared and self.shared_fc1_signal_early):
                # Shared down-projection tiles wait on this in the dispatch window, before this CTA's next tile
                # exists: publish now rather than after the next tile is consumed.
                if prev_work_tile_info.phase == cutlass.Int32(BlockPhase.SharedLinear1):
                    cute.arch.cp_async_bulk_wait_group(0)
                    wait_only_named_barrier.arrive_and_wait()
                    flag_tracker = shared_fc1_epi.signal_fc1_done_now(
                        prev_work_tile_info, flag_tracker
                    )

            if cutlass.const_expr(prefetch_act_scales):
                work_tile_info = next_work_tile_info
            else:
                work_tile_info = sched_consumer.consume_work()

            # Every asynchronous store commits at issue; drain before completion or scratch reuse.
            if cutlass.const_expr(self.fc2_wait_read):
                needs_global_wait = cur_was_linear1 or (
                    cur_was_shared
                    and prev_work_tile_info.phase == cutlass.Int32(BlockPhase.SharedLinear1)
                )
                if needs_global_wait:
                    cute.arch.cp_async_bulk_wait_group(0)
                else:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
            else:
                cute.arch.cp_async_bulk_wait_group(0)
            # _fence_rel_gpu()
            wait_only_named_barrier.arrive_and_wait()

            # Publish completion for the work tile snapshotted above.
            if cur_was_linear1:
                flag_tracker = fc1_epi.signal_fc1_done(
                    prev_work_tile_info, work_tile_info, flag_tracker
                )
            elif cur_was_shared:
                if cutlass.const_expr(self.fuse_shared):
                    if cutlass.const_expr(self.shared_fc1_signal_early):
                        # Gate/up completion is already published; nothing waits on the down projection.
                        flag_tracker = flag_tracker.accumulate(
                            work_tile_info.phase, 1, Int64(0), no_fire=True
                        )
                    elif prev_work_tile_info.phase == cutlass.Int32(BlockPhase.SharedLinear1):
                        flag_tracker = shared_fc1_epi.signal_fc1_done(
                            prev_work_tile_info, work_tile_info, flag_tracker
                        )
                    else:
                        # Nothing in the kernel waits on the shared down projection.
                        flag_tracker = flag_tracker.accumulate(
                            work_tile_info.phase, 1, Int64(0), no_fire=True
                        )
            else:
                flag_tracker = fc2_epi.signal_fc2_done(
                    prev_work_tile_info, work_tile_info, flag_tracker
                )
        # Tail flush
        flag_tracker.fire()
        if cutlass.const_expr(self.fc2_wait_read):
            cute.arch.cp_async_bulk_wait_group(0)
            wait_only_named_barrier.arrive_and_wait()


class DepFc12Mainloop(BlockScaledSwapAbFc12Mainloop):
    """The stock mainloop, recording the fc1 weight and scale-factor base pointers it builds TMA descriptors from, whose
    TMA-B warp loads each FC2 k-tile once its k-slice is ready (module docstring)."""

    def prepare_tma_load_params(
        self, *, fc1_a: cute.Tensor, fc1_sfa: cute.Tensor, **operands
    ) -> Tuple:
        self.fc1_prefetch_sources = (fc1_a.iterator, fc1_sfa.iterator)
        return BlockScaledSwapAbFc12Mainloop.prepare_tma_load_params(
            self, fc1_a=fc1_a, fc1_sfa=fc1_sfa, **operands
        )

    # --- The stock run_tma_b (copied; see the module docstring). ---
    @cute.jit
    def run_tma_b(
        self,
        *,
        fc1_tma_b_tensor: cute.Tensor,
        fc1_tma_b_atom_or_pair: TmaAtomOrPair,
        fc1_tma_sfb_tensor: cute.Tensor,
        fc1_tma_sfb_atom_or_pair: TmaAtomOrPair,
        fc2_tma_b_tensor: cute.Tensor,
        fc2_tma_b_atom_or_pair: TmaAtomOrPair,
        fc2_tma_sfb_tensor: cute.Tensor,
        fc2_tma_sfb_atom_or_pair: TmaAtomOrPair,
        ab_pipeline: pipeline.PipelineAsync,
        ab_pipeline_state: pipeline.PipelineState,
        sched_consumer: SchedulerConsumer,
        kernel_extension: BlockScaledSwapAbFc12Extension,
        fc1_done_counter_pointer: cute.Pointer,
        fc2_spin_threshold: Int32,
        shared_params: Optional[dict] = None,
        shared_fc1_done_counter_pointer: Optional[cute.Pointer] = None,
        shared_fc2_spin_threshold: Optional[int] = None,
    ) -> None:
        """Run the TMA-B warp that loads token data and scale factors. `kernel_extension` is a
        `DepFc12Extension`; the FC2 tiles wait on its k-slice counters, not on `fc1_done_counter_pointer` and
        `fc2_spin_threshold`, which the signature keeps for the stock call."""
        # Partition with preferred tiling; select the active descriptor when issuing the copy.
        fc1_tma_b_partition_atom = fc1_tma_b_atom_or_pair
        fc1_tma_sfb_partition_atom = fc1_tma_sfb_atom_or_pair
        fc2_tma_b_partition_atom = fc2_tma_b_atom_or_pair
        fc2_tma_sfb_partition_atom = fc2_tma_sfb_atom_or_pair
        if cutlass.const_expr(isinstance(fc1_tma_b_atom_or_pair, tuple)):
            fc1_tma_b_partition_atom = fc1_tma_b_atom_or_pair[0]
            fc1_tma_sfb_partition_atom = fc1_tma_sfb_atom_or_pair[0]
            fc2_tma_b_partition_atom = fc2_tma_b_atom_or_pair[0]
            fc2_tma_sfb_partition_atom = fc2_tma_sfb_atom_or_pair[0]

        fc1_tma_b_exec_atom = _make_executable_tma_atom_for_cluster(
            fc1_tma_b_atom_or_pair, self.is_fallback_cluster
        )
        fc1_tma_sfb_exec_atom = _make_executable_tma_atom_for_cluster(
            fc1_tma_sfb_atom_or_pair, self.is_fallback_cluster
        )
        fc2_tma_b_exec_atom = _make_executable_tma_atom_for_cluster(
            fc2_tma_b_atom_or_pair, self.is_fallback_cluster
        )
        fc2_tma_sfb_exec_atom = _make_executable_tma_atom_for_cluster(
            fc2_tma_sfb_atom_or_pair, self.is_fallback_cluster
        )

        b_multicast_mask = None
        sfb_multicast_mask = None
        if cutlass.const_expr(self.is_b_mcast or self.use_2cta_instrs):
            b_multicast_mask = tma_multicast_mask(
                self.cluster_shape_mn,
                self.resolved_fallback_cluster_shape_mn if self.is_mixed_cga else None,
                self.cta_coord_in_cluster,
                self.is_preferred_cluster if self.is_mixed_cga else None,
                self.use_2cta_instrs,
                "b",
            )
            sfb_multicast_mask = tma_multicast_mask(
                self.cluster_shape_mn,
                self.resolved_fallback_cluster_shape_mn if self.is_mixed_cga else None,
                self.cta_coord_in_cluster,
                self.is_preferred_cluster if self.is_mixed_cga else None,
                self.use_2cta_instrs,
                "sfb",
            )

        b_cta_layout = cute.make_layout(
            cute.slice_(self.cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        sfb_cta_layout = cute.make_layout(
            cute.slice_(self.cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )
        # Rescale fallback CTA coordinates into the preferred tile partition.
        b_partition_coord = self.main_vmnk_coord[1]
        sfb_partition_coord = self.sfb_vmnk_coord[1]
        if cutlass.const_expr(self.is_mixed_cga):
            if self.is_fallback_cluster:
                split_factor = (
                    self.cluster_shape_mn[0] // self.resolved_fallback_cluster_shape_mn[0]
                )
                b_partition_coord = b_partition_coord * Int32(split_factor)
                sfb_partition_coord = sfb_partition_coord * Int32(split_factor)
        thread_mma = self.tiled_mma.get_slice(self.mma_cta_index)
        thread_mma_sfb = self.tiled_mma_sfb.get_slice(self.mma_cta_index)
        if cutlass.const_expr(self.fuse_shared):
            shared_exec_atoms = {
                name: _make_executable_tma_atom_for_cluster(
                    shared_params[f"{name}_atom_or_pair"], self.is_fallback_cluster
                )
                for name in ("fc1_b", "fc1_sfb", "fc2_b", "fc2_sfb")
            }
            shared_partition_atoms = {
                name: (
                    shared_params[f"{name}_atom_or_pair"][0]
                    if isinstance(shared_params[f"{name}_atom_or_pair"], tuple)
                    else shared_params[f"{name}_atom_or_pair"]
                )
                for name in ("fc1_b", "fc1_sfb", "fc2_b", "fc2_sfb")
            }

        work_tile = sched_consumer.consume_work()
        while work_tile.is_valid_tile:
            is_fc1 = work_tile.phase == Int32(BlockPhase.Linear1)
            is_shared = self._is_shared_tile(work_tile)
            if is_fc1:
                iket.range_push("tma_token_fc1")
                iket.range_push("tma_token_fc1_wait")
                kernel_extension.wait_for_input(work_tile, relaxed_poll=self.relaxed_poll)
                iket.range_pop()
                k_tile_count = self.fc1_k_tile_count
                real_b, b_descriptor_ptr = kernel_extension.get_gmem_tensor(
                    "b", fc1_tma_b_tensor, work_tile
                )
                real_sfb, sfb_descriptor_ptr = kernel_extension.get_gmem_tensor(
                    "sfb", fc1_tma_sfb_tensor, work_tile
                )

                if cutlass.const_expr(self.use_2cta_instrs):
                    if not self.is_leader_cta:
                        load_shift = dynamic_mainloop.compute_non_leader_cta_load_shift(
                            valid_tokens_in_tile=work_tile.valid_tokens_in_cta_tile,
                            mma_tiler_n=self.mma_tiler_mnk[1],
                        )
                        real_b = cute.domain_offset((load_shift, 0, 0), real_b)

                global_b = cute.local_tile(
                    real_b, cute.slice_(self.mma_tiler_mnk, (0, None, None)), (None, None, None)
                )
                global_sfb = cute.local_tile(
                    real_sfb, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None)
                )
                partitioned_global_b = thread_mma.partition_B(global_b)
                partitioned_global_sfb = thread_mma_sfb.partition_B(global_sfb)

                partitioned_smem_b, partitioned_global_b = cpasync.tma_partition(
                    fc1_tma_b_partition_atom,
                    b_partition_coord,
                    b_cta_layout,
                    cute.group_modes(self.b_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_b, 0, 3),
                )
                partitioned_smem_sfb, partitioned_global_sfb = cpasync.tma_partition(
                    fc1_tma_sfb_partition_atom,
                    sfb_partition_coord,
                    sfb_cta_layout,
                    cute.group_modes(self.sfb_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_sfb, 0, 3),
                )
                partitioned_smem_sfb = cute.filter_zeros(partitioned_smem_sfb)
                partitioned_global_sfb = cute.filter_zeros(partitioned_global_sfb)

                global_b_slice = partitioned_global_b[(None, work_tile.tile_n_idx, None, 0)]
                sfb_tile_n_index = work_tile.tile_n_idx
                if cutlass.const_expr(self.cta_tile_n == 64):
                    sfb_tile_n_index = work_tile.tile_n_idx // Int32(2)
                global_sfb_slice = partitioned_global_sfb[(None, sfb_tile_n_index, None, 0)]

                empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                    ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                    tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                    stage_index = ab_pipeline_state.index
                    ab_pipeline_state.advance()
                    if k_tile_idx + 1 < k_tile_count:
                        empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                    b_issue_atom = bind_executable_tma_load_fields(
                        fc1_tma_b_exec_atom,
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=b_descriptor_ptr,
                        mcast_mask=b_multicast_mask,
                    )
                    cute.copy(
                        b_issue_atom,
                        global_b_slice[(None, k_tile_idx)],
                        partitioned_smem_b[(None, stage_index)],
                    )
                    sfb_issue_atom = bind_executable_tma_load_fields(
                        fc1_tma_sfb_exec_atom,
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=sfb_descriptor_ptr,
                        mcast_mask=sfb_multicast_mask,
                    )
                    cute.copy(
                        sfb_issue_atom,
                        global_sfb_slice[(None, k_tile_idx)],
                        partitioned_smem_sfb[(None, stage_index)],
                    )
            elif is_shared:
                if cutlass.const_expr(self.fuse_shared):
                    iket.range_push("tma_token_shared")
                    if work_tile.phase == Int32(BlockPhase.SharedLinear1):
                        ab_pipeline_state = self._load_shared_token_tile(
                            work_tile,
                            ab_pipeline,
                            ab_pipeline_state,
                            "fc1",
                            shared_params,
                            shared_partition_atoms,
                            shared_exec_atoms,
                            b_multicast_mask,
                            sfb_multicast_mask,
                            b_cta_layout,
                            sfb_cta_layout,
                            b_partition_coord,
                            sfb_partition_coord,
                            self.shared_fc1_k_tile_count,
                        )
                    else:
                        # The gate/up tiles of this token block must all be stored first.
                        spin_wait(
                            shared_fc1_done_counter_pointer + work_tile.tile_n_idx,
                            lambda value: value >= Int32(shared_fc2_spin_threshold),
                            sleep_cycles=500,
                            relaxed_poll=self.relaxed_poll,
                        )
                        ab_pipeline_state = self._load_shared_token_tile(
                            work_tile,
                            ab_pipeline,
                            ab_pipeline_state,
                            "fc2",
                            shared_params,
                            shared_partition_atoms,
                            shared_exec_atoms,
                            b_multicast_mask,
                            sfb_multicast_mask,
                            b_cta_layout,
                            sfb_cta_layout,
                            b_partition_coord,
                            sfb_partition_coord,
                            self.shared_fc2_k_tile_count,
                        )
            else:
                iket.range_push("tma_token_fc2")
                iket.range_push("tma_token_fc2_wait")
                # One poll of the token block's k-slice counters (none when the scheduler saw them all complete);
                # each k-tile then loads once its own FC1 tiles are done, in k order.
                kslice_ready_mask = Int32(-1)
                if not work_tile.peek_ready:
                    kslice_ready_mask = kernel_extension.fc2_kslice_ready_mask(work_tile)
                iket.range_pop()

                k_tile_count = self.fc2_k_tile_count
                real_b, b_descriptor_ptr = kernel_extension.get_gmem_tensor(
                    "b", fc2_tma_b_tensor, work_tile
                )
                real_sfb, sfb_descriptor_ptr = kernel_extension.get_gmem_tensor(
                    "sfb", fc2_tma_sfb_tensor, work_tile
                )

                if cutlass.const_expr(self.use_2cta_instrs):
                    if not self.is_leader_cta:
                        load_shift = dynamic_mainloop.compute_non_leader_cta_load_shift(
                            valid_tokens_in_tile=work_tile.valid_tokens_in_cta_tile,
                            mma_tiler_n=self.mma_tiler_mnk[1],
                        )
                        real_b = cute.domain_offset((load_shift, 0, 0), real_b)

                global_b = cute.local_tile(
                    real_b, cute.slice_(self.mma_tiler_mnk, (0, None, None)), (None, None, None)
                )
                global_sfb = cute.local_tile(
                    real_sfb, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None)
                )
                partitioned_global_b = thread_mma.partition_B(global_b)
                partitioned_global_sfb = thread_mma_sfb.partition_B(global_sfb)

                partitioned_smem_b, partitioned_global_b = cpasync.tma_partition(
                    fc2_tma_b_partition_atom,
                    b_partition_coord,
                    b_cta_layout,
                    cute.group_modes(self.b_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_b, 0, 3),
                )
                partitioned_smem_sfb, partitioned_global_sfb = cpasync.tma_partition(
                    fc2_tma_sfb_partition_atom,
                    sfb_partition_coord,
                    sfb_cta_layout,
                    cute.group_modes(self.sfb_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_sfb, 0, 3),
                )
                partitioned_smem_sfb = cute.filter_zeros(partitioned_smem_sfb)
                partitioned_global_sfb = cute.filter_zeros(partitioned_global_sfb)

                global_b_slice = partitioned_global_b[(None, work_tile.tile_n_idx, None, 0)]
                sfb_tile_n_index = work_tile.tile_n_idx
                if cutlass.const_expr(self.cta_tile_n == 64):
                    sfb_tile_n_index = work_tile.tile_n_idx // Int32(2)
                global_sfb_slice = partitioned_global_sfb[(None, sfb_tile_n_index, None, 0)]

                empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                    kslice_ready_mask = kernel_extension.wait_fc2_kslice(
                        work_tile, kslice_ready_mask, k_tile_idx
                    )
                    ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                    tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                    stage_index = ab_pipeline_state.index
                    ab_pipeline_state.advance()
                    if k_tile_idx + 1 < k_tile_count:
                        empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                    b_issue_atom = bind_executable_tma_load_fields(
                        fc2_tma_b_exec_atom,
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=b_descriptor_ptr,
                        mcast_mask=b_multicast_mask,
                    )
                    cute.copy(
                        b_issue_atom,
                        global_b_slice[(None, k_tile_idx)],
                        partitioned_smem_b[(None, stage_index)],
                    )
                    sfb_issue_atom = bind_executable_tma_load_fields(
                        fc2_tma_sfb_exec_atom,
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=sfb_descriptor_ptr,
                        mcast_mask=sfb_multicast_mask,
                    )
                    cute.copy(
                        sfb_issue_atom,
                        global_sfb_slice[(None, k_tile_idx)],
                        partitioned_smem_sfb[(None, stage_index)],
                    )

            iket.range_pop()
            work_tile = sched_consumer.consume_work()

        ab_pipeline.producer_tail(ab_pipeline_state)
