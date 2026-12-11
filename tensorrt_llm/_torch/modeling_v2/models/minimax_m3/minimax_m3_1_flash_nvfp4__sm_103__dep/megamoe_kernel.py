# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This target's Blackwell MegaMoE kernel: the stock fused kernel with the one-handshake routing exchange and an fc1
weight L2 prefetch.

`DepBlackwellMegaMoeKernel` subclasses the stock `BlockScaledSwapAbMegaMoeKernel`:

* Exchange: before the kernel registers its workspace, its token communication's NVLink-domain router runs as
  `megamoe_comm.DepMetadataPushRouter`, which takes the one-handshake exchange where its layout allows and the
  stock protocol otherwise. The kernel's tail keeps the stock reset: with tail parity (every kernel this target
  builds) the tail already has the drain barrier only, and the exchange's ready counter is a shared tail-reset
  region like the stock ready counters.
* fc1 L2 prefetch: while the scheduler warp waits for the routing exchange, the otherwise idle TMA-A warp of every
  CTA issues bulk L2 prefetches (cp.async.bulk.prefetch.L2) of the planned fc1 weight and scale-factor bytes
  (`megamoe_comm_plan.l2_prefetch_plan` of `limits.MEGAMOE_L2_PREFETCH_*`). A cache hint only: the outputs are
  unchanged. The kernel needs the weights' global addresses, which the stock kernel takes only as TMA descriptors;
  `__call__` records them where it builds those descriptors (`Fc1PrefetchSourceMainloop`) and hands them to the
  kernel as two extra arguments. The stock kernel body has no override point for that, so this class carries a copy
  of it (`_kernel_with_fc1_prefetch`) whose only changes are those two arguments and the prefetch call at the start
  of the TMA-A warp's role. A change to the stock `_kernel` must be made to the copy too.

The kernel-name suffix (`megamoe_comm_plan.kernel_name_suffix`) keys the compiled kernel on both choices.

`install_kernel_class` makes the MegaMoE op build this class on Blackwell for the process; the target installs it
before its MoE layers create their weights, so every rank sizes the same symmetric workspace.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Boolean, Int32, Int64, dsl_user_op

from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_fc12_mainloop import (  # noqa: E501
    BlockScaledSwapAbFc12Mainloop,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_mega_moe_kernel import (  # noqa: E501
    BlockPhase,
    BlockScaledSwapAbFc12Extension,
    BlockScaledSwapAbMegaMoeKernel,
    GatedActEpilogueArgs,
    GatedActEpilogueArgsDedup,
    QuantKind,
    SharedExpertTileSchedule,
    TmaAtomOrPair,
    TokenCommArgs,
    iket,
    live_rows_at,
    make_helper_weight_ready_generation_gate,
    pipeline_init_arrive_mixed_cga,
    pipeline_init_wait_mixed_cga,
)

from .limits import MEGAMOE_L2_PREFETCH_CHUNK, MEGAMOE_L2_PREFETCH_MIB, MEGAMOE_L2_PREFETCH_MODE
from .megamoe_comm import adopt_router
from .megamoe_comm_plan import (
    L2PrefetchPlan,
    kernel_name_suffix,
    l2_prefetch_bytes,
    l2_prefetch_chunk,
    l2_prefetch_plan,
)


@dsl_user_op
def prefetch_bulk_l2(
    address: Int64,
    num_bytes: Int32,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    """Prefetch [address, address + num_bytes) into L2 (a 16-byte aligned address, a multiple of 16 bytes). A cache
    hint: nothing is loaded into shared memory or registers."""
    llvm.inline_asm(
        res=None,
        operands_=[address.ir_value(loc=loc, ip=ip), num_bytes.ir_value(loc=loc, ip=ip)],
        asm_string="cp.async.bulk.prefetch.L2.global [$0], $1;",
        constraints="l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Fc1PrefetchSourceMainloop(BlockScaledSwapAbFc12Mainloop):
    """The stock mainloop, recording the fc1 weight and scale-factor base pointers it builds TMA descriptors from."""

    def prepare_tma_load_params(
        self, *, fc1_a: cute.Tensor, fc1_sfa: cute.Tensor, **operands
    ) -> Tuple:
        self.fc1_prefetch_sources = (fc1_a.iterator, fc1_sfa.iterator)
        return BlockScaledSwapAbFc12Mainloop.prepare_tma_load_params(
            self, fc1_a=fc1_a, fc1_sfa=fc1_sfa, **operands
        )


class DepBlackwellMegaMoeKernel(BlockScaledSwapAbMegaMoeKernel):
    """The stock Blackwell MegaMoE kernel with the one-handshake exchange and the fc1 L2 prefetch (module
    docstring)."""

    l2_prefetch_budget = l2_prefetch_bytes(MEGAMOE_L2_PREFETCH_MIB)
    l2_prefetch_mode = MEGAMOE_L2_PREFETCH_MODE
    l2_prefetch_chunk = l2_prefetch_chunk(MEGAMOE_L2_PREFETCH_CHUNK)

    def _build_device_workspace(self):
        # The base constructor calls this once its token communication exists and before anything registers the
        # router's regions.
        self.exchange_router = adopt_router(self.token_comm)
        return BlockScaledSwapAbMegaMoeKernel._build_device_workspace(self)

    def _build_mainloop_and_smem(self, problem_desc, resolved_impl_desc):
        mainloop, smem_workspace = BlockScaledSwapAbMegaMoeKernel._build_mainloop_and_smem(
            self, problem_desc, resolved_impl_desc
        )
        if type(mainloop) is BlockScaledSwapAbFc12Mainloop:
            mainloop.__class__ = Fc1PrefetchSourceMainloop
        self.l2_prefetch = self._plan_l2_prefetch(mainloop)
        return mainloop, smem_workspace

    def _plan_l2_prefetch(self, mainloop) -> Optional[L2PrefetchPlan]:
        """The fc1 prefetch of this build, or None where the shapes are runtime values or the weights are not the
        stock mainloop's."""
        if not isinstance(mainloop, Fc1PrefetchSourceMainloop):
            return None
        if not isinstance(self.hidden_size, int) or not isinstance(
            self.intermediate_gateup_size, int
        ):
            return None
        plan = l2_prefetch_plan(
            local_experts=self.local_expert_count,
            intermediate_gateup=self.intermediate_gateup_size,
            hidden=self.hidden_size,
            budget_bytes=self.l2_prefetch_budget,
            mode=self.l2_prefetch_mode,
            chunk=self.l2_prefetch_chunk,
        )
        return plan if plan.items > 0 else None

    @property
    def exchange_v2(self) -> bool:
        router = getattr(self, "exchange_router", None)
        return bool(router is not None and router.exchange_v2)

    def name(self) -> str:
        plan = getattr(self, "l2_prefetch", None)
        return BlockScaledSwapAbMegaMoeKernel.name(self) + kernel_name_suffix(
            self.l2_prefetch_budget if plan is not None else 0,
            self.l2_prefetch_mode,
            self.l2_prefetch_chunk,
            self.exchange_v2,
        )

    def _kernel(self, *arguments):
        """The stock `__call__`'s kernel construction, with the fc1 base pointers `__call__` just handed the
        mainloop appended."""
        sources = self._mainloop.__dict__.pop("fc1_prefetch_sources", None)
        if sources is None:
            raise RuntimeError(
                "the MegaMoE kernel was built before its mainloop prepared the fc1 TMA descriptors"
            )
        return self._kernel_with_fc1_prefetch(*arguments, *sources)

    @cute.jit
    def _l2_prefetch_fc1(
        self,
        weight: cute.Pointer,
        weight_sf: cute.Pointer,
        thread_idx: Int32,
        linear_cta_idx: Int32,
    ) -> None:
        """Spread the planned bulk L2 prefetches over every (CTA, lane) of the TMA-A warps."""
        plan = self.l2_prefetch
        if cutlass.const_expr(plan is not None):
            per_group = plan.weight_chunks + plan.sf_chunks
            lane = thread_idx % Int32(32)
            workers = Int32(self.mixed_cga_config.total_cta_cnt * 32)
            item = linear_cta_idx * Int32(32) + lane
            weight_base = Int64(weight.toint())
            sf_base = Int64(weight_sf.toint())
            while item < Int32(plan.items):
                group = item // Int32(per_group)
                offset = item % Int32(per_group)
                if offset < Int32(plan.weight_chunks):
                    prefetch_bulk_l2(
                        weight_base
                        + Int64(group) * Int64(plan.weight_stride)
                        + Int64(offset) * Int64(plan.chunk),
                        Int32(plan.chunk),
                    )
                else:
                    prefetch_bulk_l2(
                        sf_base
                        + Int64(group) * Int64(plan.sf_stride)
                        + Int64(offset - Int32(plan.weight_chunks)) * Int64(plan.chunk),
                        Int32(plan.chunk),
                    )
                item = item + workers

    # --- The inherited kernel body (copied; see the class docstring). ---
    @cute.kernel
    def _kernel_with_fc1_prefetch(
        self,
        fc1_tma_a_tensor: cute.Tensor,
        fc1_tma_a_atom: cute.CopyAtom,
        fc1_tma_sfa_tensor: cute.Tensor,
        fc1_tma_sfa_atom: cute.CopyAtom,
        fc2_tma_a_tensor: cute.Tensor,
        fc2_tma_a_atom: cute.CopyAtom,
        fc2_tma_sfa_tensor: cute.Tensor,
        fc2_tma_sfa_atom: cute.CopyAtom,
        fc1_tma_b_tensor: cute.Tensor,
        fc1_tma_b_atom_or_pair: TmaAtomOrPair,
        fc1_tma_sfb_tensor: cute.Tensor,
        fc1_tma_sfb_atom_or_pair: TmaAtomOrPair,
        fc2_tma_b_tensor: cute.Tensor,
        fc2_tma_b_atom_or_pair: TmaAtomOrPair,
        fc2_tma_sfb_tensor: cute.Tensor,
        fc2_tma_sfb_atom_or_pair: TmaAtomOrPair,
        fc1_output_tma_atom: cute.CopyAtom,
        fc1_output_tma_tensor: cute.Tensor,
        fc2_output_tma_atom: Optional[cute.CopyAtom],
        fc2_output_tma_tensor: Optional[cute.Tensor],
        fc2_output: cute.Tensor,
        fc2_output_sf: Optional[cute.Tensor],
        actual_expert_shape: Tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        pre_reduced_activation: cute.Tensor,
        pre_reduced_activation_sf: Optional[cute.Tensor],
        peer_rank_ptr_mapper,
        local_rank: cutlass.Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        tmp_buffer: Optional[cute.Pointer],
        fc1_alpha: Optional[cute.Tensor],
        fc2_alpha: Optional[cute.Tensor],
        fc1_norm_const: Optional[cute.Tensor],
        shared_params: Optional[tuple],
        hot_expert_weight_ready_flags: Optional[cute.Pointer],
        hot_expert_weight_ready_generation: Optional[Union[cute.Pointer, cutlass.Uint64]],
        gin_dev_comm,
        gin_window,
        gin_shared_window_offset,  # Optional[Int64]: None without GIN resources
        fc1_prefetch_weight: cute.Pointer,
        fc1_prefetch_weight_sf: cute.Pointer,
    ):
        """The inherited kernel body, with the TMA-A warp first prefetching the planned fc1 bytes into L2 while
        the scheduler waits for the routing exchange."""
        # First statement on purpose: a by-value NCCL DevComm argument must be materialized where it
        # dominates the whole kernel; the component keeps only scalar pointers for nested JIT regions.
        self.token_comm.prepare_device_resources(gin_dev_comm, gin_window, gin_shared_window_offset)
        self._mainloop.materialize_codegen_members()
        storage_type = self._smem_workspace.storage_class()
        smem_allocator = utils.SmemAllocator()
        storage = smem_allocator.allocate(storage_type)
        smem_base = storage.buffer.data_ptr()
        self._device_workspace.assign_device_members(local_workspace, shared_workspace, tmp_buffer)
        fc1_done_counter = self._device_workspace.tensor(self.fc1_done_counter_region)
        fc1_output_sf_storage = self._device_workspace.tensor(self.fc1_output_sf_region)
        if cutlass.const_expr(isinstance(self.hidden_size, int)):
            hidden = self.hidden_size
        else:
            hidden = actual_expert_shape[2]
        if cutlass.const_expr(isinstance(self.intermediate_gateup_size, int)):
            intermediate_gateup = self.intermediate_gateup_size
        else:
            intermediate_gateup = actual_expert_shape[1]
        fc1_output_sf = cute.make_tensor(
            fc1_output_sf_storage.iterator,
            blockscaled_utils.tile_atom_to_shape_SF(
                (fc1_output_sf_storage.shape[0], intermediate_gateup // 2, cutlass.Int32(1)),
                self.epilogue.sf_vec_size,
            ),
        )
        shared = None
        if cutlass.const_expr(self.fuse_shared):
            shared = dict(zip(self._shared_param_keys, shared_params))
            if cutlass.const_expr(self.shared_live_rows):
                # Every use of the shared row count (gate/up and down tiles, the claimed down-projection tiles)
                # reads this one bound, so no tile covers a row past it.
                shared["num_tokens"] = live_rows_at(shared["live_word"], shared["num_tokens"])
            shared_fc1_done_counter = self._device_workspace.tensor(
                SharedExpertTileSchedule.done_counter_region
            )
            shared_output_storage = self._device_workspace.tensor(self.shared_output_region)
            shared_fc1_output_sf_storage = self._device_workspace.tensor(
                self.shared_fc1_output_sf_region
            )
            shared_sf_vec_size = QuantKind.mxfp8_e4m3.sf_vec_size
            shared_args = {
                "kernel_extension": BlockScaledSwapAbFc12Extension(
                    sf_vec_size=shared_sf_vec_size,
                    fc1_done_counter_pointer=shared_fc1_done_counter.iterator,
                    fc2_spin_threshold=self.shared_fc2_spin_threshold,
                ),
                "fc1_output_tma_atom": shared["fc1_output_tma_atom"],
                "fc1_output_tma_tensor": shared["fc1_output_tma_tensor"],
                "fc1_output_sf": cute.make_tensor(
                    shared_fc1_output_sf_storage.iterator,
                    blockscaled_utils.tile_atom_to_shape_SF(
                        (
                            shared_fc1_output_sf_storage.shape[0],
                            self.shared_intermediate_size,
                            cutlass.Int32(1),
                        ),
                        shared_sf_vec_size,
                    ),
                ),
                "fc1_done_counter": shared_fc1_done_counter,
                # (token, 1, hidden), the routed FC2 output domain.
                "output": cute.make_tensor(
                    shared_output_storage.iterator,
                    cute.make_layout(
                        (shared_output_storage.shape[0], 1, shared_output_storage.shape[1]),
                        stride=(
                            shared_output_storage.stride[0],
                            shared_output_storage.stride[0],
                            shared_output_storage.stride[1],
                        ),
                    ),
                ),
            }

        thread_idx, _, _ = cute.arch.thread_idx()
        warp_idx = thread_idx // 32
        block_idx = cute.arch.block_idx()
        active_cluster_m = Int32(self.cluster_shape_mn[0])
        is_fallback_cluster = Boolean(False)
        if cutlass.const_expr(self.mixed_cga_config.is_mixed):
            active_cluster_m, _, _ = cute.arch.block_in_cluster_dim()
            is_fallback_cluster = active_cluster_m == Int32(
                self.resolved_fallback_cluster_shape_mn[0]
            )
        cta_rank_in_cluster = cute.arch.block_idx_in_cluster()
        cta_coord_in_cluster = (cta_rank_in_cluster, Int32(0), Int32(0))
        linear_cta_idx = block_idx[0] + block_idx[2] * Int32(self.cluster_shape_mn[0])
        token_comm_args = TokenCommArgs(
            activation=activation,
            activation_sf=activation_sf,
            pre_reduced_activation=pre_reduced_activation,
            pre_reduced_activation_sf=pre_reduced_activation_sf,
            peer_rank_ptr_mapper=peer_rank_ptr_mapper,
        )
        self.token_comm.assign_device_members(
            device_workspace=self._device_workspace,
            token_comm_args=token_comm_args,
            local_rank=local_rank,
            linear_cta_idx=linear_cta_idx,
        )
        expert_token_sizes = self.token_comm.local_expert_sizes(self._device_workspace, local_rank)
        token_src_metadata = self.token_comm.token_src_metadata_tensor(self._device_workspace)
        fc2_done_counter = self.token_comm.fc2_done_counter_tensor(self._device_workspace)
        pool_topk_scores = self.token_comm.fc1_topk_scores_tensor(self._device_workspace)
        pool_activation_scales = self.token_comm.fc1_activation_per_token_scales_tensor(
            self._device_workspace
        )

        # Bind the active cluster before deriving the AB pipeline arrival count.
        self._mainloop.assign_device_members(
            self._smem_workspace,
            smem_base,
            cta_coord_in_cluster,
            is_fallback_cluster,
            hidden,
            intermediate_gateup,
        )
        ab_pipeline = self._mainloop.create_ab_pipeline(self._smem_workspace, smem_base)
        tma_a_pipeline_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self._mainloop.num_ab_pipeline_stages
        )
        tma_b_pipeline_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self._mainloop.num_ab_pipeline_stages
        )
        mma_pipeline_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self._mainloop.num_ab_pipeline_stages
        )
        acc_pipeline = self._mainloop.create_acc_pipeline(self._smem_workspace, smem_base)
        tmem_allocator = self._mainloop.create_tmem_allocator(
            self._smem_workspace, smem_base, allocator_warp_id=self.epilogue_warp_ids[0]
        )
        self.scheduler.assign_device_members(
            expert_token_sizes=expert_token_sizes,
            expert_token_prefix_sum=None,
            actual_expert_shape=actual_expert_shape,
            block_idx=block_idx,
            smem_workspace=self._smem_workspace,
            smem_base=smem_base,
            device_workspace=self._device_workspace,
            is_fallback_cluster=is_fallback_cluster,
        )
        scheduler = self.scheduler

        fc2_spin_threshold = (
            intermediate_gateup + self._mainloop.cta_tile_m - 1
        ) // self._mainloop.cta_tile_m
        helper_weight_ready_gate = None
        if cutlass.const_expr(self.helper_expert_count > 0):
            helper_weight_ready_gate = make_helper_weight_ready_generation_gate(
                memory_slot_count=self.local_expert_count,
                helper_count=self.helper_expert_count,
                source_count=self.world_size,
                terminal_flags=hot_expert_weight_ready_flags,
                expected_generation=hot_expert_weight_ready_generation,
            )
        kernel_extension = BlockScaledSwapAbFc12Extension(
            sf_vec_size=self.sf_vec_size,
            fc1_done_counter_pointer=fc1_done_counter.iterator,
            fc2_spin_threshold=fc2_spin_threshold,
            fc1_ready_counter_pointer=self.token_comm.fc1_ready_counter_pointer(
                self._device_workspace
            ),
            ring_token_blocks=self.ring_token_blocks,
            ring_data_rows_per_block=self.token_comm.tokens_per_fc1_ready_slot
            if self.ring_token_blocks
            else 0,
            ring_sf_rows_per_block=self.token_comm.ring_sf_rows_per_block
            if self.ring_token_blocks
            else 0,
        )
        if cutlass.const_expr(self.combine_dedup):
            optional_epilogue_args = GatedActEpilogueArgsDedup(
                fc1_alpha=fc1_alpha,
                fc2_alpha=fc2_alpha,
                fc1_norm_const=fc1_norm_const,
                topk_scores=pool_topk_scores,
                fc1_activation_per_token_scale=pool_activation_scales,
                fc2_remote_output=pre_reduced_activation,
                local_rank=local_rank,
            )
        else:
            optional_epilogue_args = GatedActEpilogueArgs(
                fc1_alpha=fc1_alpha,
                fc2_alpha=fc2_alpha,
                fc1_norm_const=fc1_norm_const,
                topk_scores=pool_topk_scores,
                fc1_activation_per_token_scale=pool_activation_scales,
            )

        pipeline_init_arrive_mixed_cga(
            self.cluster_shape_mn,
            self.resolved_fallback_cluster_shape_mn,
            is_fallback_cluster,
            is_relaxed=True,
        )
        pipeline_init_wait_mixed_cga(
            self.cluster_shape_mn, self.resolved_fallback_cluster_shape_mn, is_fallback_cluster
        )
        finalize_barrier_thread_count = (
            12 * 32 if self.token_back_mode in ("standalone_warps", "hybrid_warps") else 8 * 32  # nosec B105
        )
        finalize_barrier = pipeline.NamedBarrier(
            barrier_id=13, num_threads=finalize_barrier_thread_count
        )

        if warp_idx == self.scheduler_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.scheduler_register_count)
            iket.range_push("mega.scheduler")
            iket.range_push("scheduler.register_group")
            scheduler.initialize_fallback_group()
            iket.range_pop()
            if cutlass.const_expr(self.fuse_shared):
                # Local tokens only: these tiles cover the router and dispatch latency.
                scheduler = self._shared_schedule.publish(
                    scheduler,
                    BlockPhase.SharedLinear1,
                    shared["num_tokens"],
                    block_idx[2],
                    block_idx[0],
                )
                if cutlass.const_expr(not self.shared_fc2_claims):
                    # The static share's slots without gate/up tiles run their down-projection tiles here.
                    scheduler = self._shared_schedule.publish(
                        scheduler,
                        BlockPhase.SharedLinear2,
                        shared["num_tokens"],
                        block_idx[2],
                        block_idx[0],
                        slots="without_gate_up",
                    )
            iket.range_push("scheduler.wait_sizes_ready")
            self.token_comm.wait_for_sizes_ready(self._device_workspace)
            iket.range_pop()
            if cutlass.const_expr(self.fuse_shared and self.shared_fc2_claims):
                scheduler.set_shared_fc2_tokens(shared["num_tokens"])
            iket.range_push("scheduler.gen_work")
            work_tile = scheduler.gen_next_work()
            iket.range_pop()
            helper_ready_latched = Int32(0)
            while work_tile.is_valid_tile:
                iket.range_push("scheduler.publish_work")
                prepared_tile = kernel_extension.prepare_work_tile(work_tile)
                if cutlass.const_expr(helper_weight_ready_gate is not None):
                    helper_ready_latched = (
                        helper_weight_ready_gate.wait_before_first_helper_publish(
                            prepared_tile.expert_idx, helper_ready_latched
                        )
                    )
                scheduler.publish_work(prepared_tile)
                iket.range_pop()
                iket.range_push("scheduler.gen_work")
                work_tile = scheduler.gen_next_work()
                iket.range_pop()
            if cutlass.const_expr(self.fuse_shared and not self.shared_fc2_claims):
                scheduler = self._shared_schedule.publish(
                    scheduler,
                    BlockPhase.SharedLinear2,
                    shared["num_tokens"],
                    block_idx[2],
                    block_idx[0],
                    slots="with_gate_up",
                )
            iket.range_push("scheduler.publish_tail")
            scheduler.publish_work(work_tile)
            scheduler.produce_tail()
            iket.range_pop()
            iket.range_pop()

        if warp_idx == self.tma_a_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.other_warp_register_count)
            iket.range_push("mega.tma_a")
            self._l2_prefetch_fc1(
                fc1_prefetch_weight, fc1_prefetch_weight_sf, thread_idx, linear_cta_idx
            )
            sched_consumer = scheduler.make_consumer()
            self._mainloop.run_tma_a(
                fc1_tma_a_tensor=fc1_tma_a_tensor,
                fc1_tma_a_atom=fc1_tma_a_atom,
                fc1_tma_sfa_tensor=fc1_tma_sfa_tensor,
                fc1_tma_sfa_atom=fc1_tma_sfa_atom,
                fc2_tma_a_tensor=fc2_tma_a_tensor,
                fc2_tma_a_atom=fc2_tma_a_atom,
                fc2_tma_sfa_tensor=fc2_tma_sfa_tensor,
                fc2_tma_sfa_atom=fc2_tma_sfa_atom,
                ab_pipeline=ab_pipeline,
                ab_pipeline_state=tma_a_pipeline_state,
                sched_consumer=sched_consumer,
                kernel_extension=kernel_extension,
                shared_params=shared,
            )
            iket.range_pop()

        if warp_idx == self.tma_b_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.other_warp_register_count)
            iket.range_push("mega.tma_b")
            sched_consumer = scheduler.make_consumer()
            self._mainloop.run_tma_b(
                fc1_tma_b_tensor=fc1_tma_b_tensor,
                fc1_tma_b_atom_or_pair=fc1_tma_b_atom_or_pair,
                fc1_tma_sfb_tensor=fc1_tma_sfb_tensor,
                fc1_tma_sfb_atom_or_pair=fc1_tma_sfb_atom_or_pair,
                fc2_tma_b_tensor=fc2_tma_b_tensor,
                fc2_tma_b_atom_or_pair=fc2_tma_b_atom_or_pair,
                fc2_tma_sfb_tensor=fc2_tma_sfb_tensor,
                fc2_tma_sfb_atom_or_pair=fc2_tma_sfb_atom_or_pair,
                ab_pipeline=ab_pipeline,
                ab_pipeline_state=tma_b_pipeline_state,
                sched_consumer=sched_consumer,
                kernel_extension=kernel_extension,
                fc1_done_counter_pointer=fc1_done_counter.iterator,
                fc2_spin_threshold=fc2_spin_threshold,
                shared_params=shared,
                shared_fc1_done_counter_pointer=(
                    shared_args["fc1_done_counter"].iterator
                    if cutlass.const_expr(self.fuse_shared)
                    else None
                ),
                shared_fc2_spin_threshold=(
                    self.shared_fc2_spin_threshold if cutlass.const_expr(self.fuse_shared) else None
                ),
            )
            iket.range_pop()

        if warp_idx == self.mma_warp_id:
            cute.arch.warpgroup_reg_dealloc(self.other_warp_register_count)
            iket.range_push("mega.mma")
            sched_consumer = scheduler.make_consumer()
            self._mainloop.run_mma(
                tmem_allocator=tmem_allocator,
                ab_pipeline=ab_pipeline,
                ab_pipeline_state=mma_pipeline_state,
                acc_pipeline=acc_pipeline,
                sched_consumer=sched_consumer,
                ring_device_workspace=self._device_workspace,
                # The MMA warp retires the blocks unless the combine does.
                ring_retire_region=(
                    self.ring_retire_region
                    if self.ring_token_blocks and not self.ring_covers_fc2_output
                    else None
                ),
            )
            iket.range_pop()

        if warp_idx < len(self.epilogue_warp_ids):
            cute.arch.warpgroup_reg_alloc(self.epilogue_register_count)
            iket.range_push("mega.epilogue")
            sched_consumer = scheduler.make_consumer()
            tmem_allocator.allocate(self._mainloop.num_tmem_alloc_cols)
            tmem_allocator.wait_for_alloc()
            tmem_pointer = tmem_allocator.retrieve_ptr(self.acc_dtype)
            self.epilogue.run(
                self._smem_workspace,
                smem_base,
                tmem_pointer,
                acc_pipeline,
                sched_consumer,
                kernel_extension,
                fc1_output_tma_atom,
                fc1_output_tma_tensor,
                fc1_output_sf,
                fc2_output_tma_atom,
                fc2_output_tma_tensor,
                fc2_output,
                fc1_done_counter,
                thread_idx,
                token_src_metadata,
                fc2_done_counter,
                fc2_output_sf,
                peer_rank_ptr_mapper,
                optional_epilogue_args,
                self.token_comm.relay_landing_tensor(self._device_workspace),
                self.token_comm.fc2_done_fanout(self._device_workspace, peer_rank_ptr_mapper),
                shared_args if cutlass.const_expr(self.fuse_shared) else None,
            )
            tmem_allocator.relinquish_alloc_permit()
            tmem_allocator.free(
                tmem_allocator.retrieve_ptr(self.acc_dtype), self._mainloop.num_tmem_alloc_cols
            )
            iket.range_pop()
            if cutlass.const_expr(
                self.dedup_epilogue_tail_combine and not self._diag_skip_token_back
            ):
                # Combine dedup: the epilogue warps reduce leftover blocks in their finished FC2 staging SMEM.
                tail_ring = self._smem_workspace.ptr(self.epilogue.fc2_staging_region, smem_base)
                iket.range_push("mega.token_back_epilogue_tail")
                self.token_comm.token_back_epilogue_tail(
                    self._smem_workspace, smem_base, warp_idx, tail_ring
                )
                iket.range_pop()
            else:
                # Internode combine: the epilogue warps join the relay warps' gather after their last tile.
                self.token_comm.epilogue_tail_body(self._smem_workspace, smem_base, warp_idx)
            finalize_barrier.arrive_unaligned()

        if warp_idx >= Int32(self.transfer_warp_idx_start):
            cute.arch.warpgroup_reg_dealloc(self.other_warp_register_count)
            if warp_idx < Int32(self.token_in_end_warp_idx):
                iket.range_push("mega.token_in")
                self.token_comm.token_in(self._smem_workspace, smem_base)
                iket.range_pop()
                if cutlass.const_expr(
                    self.token_comm.token_back_enabled
                    and self.token_back_mode not in ("standalone_warps",)  # nosec B105
                    and not self._diag_skip_token_back
                ):
                    # reuse_dispatch_warps, epi_warps (quantized scale push) and hybrid_warps (after token_in).
                    iket.range_push("mega.token_back")
                    self.token_comm.token_back(self._smem_workspace, smem_base)
                    iket.range_pop()
                finalize_barrier.arrive_and_wait()
                iket.range_push("mega.tail_reset")
                self.token_comm.reset_tail()
                iket.range_pop()
            elif cutlass.const_expr(self.token_back_mode in ("standalone_warps", "hybrid_warps")):  # nosec B105
                iket.range_push("mega.token_back_standalone")
                if cutlass.const_expr(not self._diag_skip_token_back):
                    self.token_comm.token_back(self._smem_workspace, smem_base)
                iket.range_pop()
                finalize_barrier.arrive_unaligned()
            elif cutlass.const_expr(self.relay_warp_count > 0):
                # Relay warps 12-15 of the internode component (no finalize-barrier participation).
                self.token_comm.relay_warp_body(self._smem_workspace, smem_base)
        self.token_comm.remove_device_members()
        self._device_workspace.remove_device_members()


def install_kernel_class() -> None:
    """Make the MegaMoE op construct `DepBlackwellMegaMoeKernel` for Blackwell launches in this process. Call
    before any MoE layer of the model creates its weights (the op sizes the symmetric workspace from the kernel it
    builds); idempotent."""
    from tensorrt_llm._torch.moe.kernels import megamoe_kernels

    current = megamoe_kernels.BlackwellInferenceMegaMoE
    if current is DepBlackwellMegaMoeKernel:
        return
    if current is not BlockScaledSwapAbMegaMoeKernel:
        raise RuntimeError(
            f"the MegaMoE Blackwell kernel class is already {current.__qualname__}; this target builds its own"
        )
    megamoe_kernels.BlackwellInferenceMegaMoE = DepBlackwellMegaMoeKernel


def kernel_class_installed() -> bool:
    from tensorrt_llm._torch.moe.kernels import megamoe_kernels

    return megamoe_kernels.BlackwellInferenceMegaMoE is DepBlackwellMegaMoeKernel


__all__ = [
    "DepBlackwellMegaMoeKernel",
    "Fc1PrefetchSourceMainloop",
    "install_kernel_class",
    "kernel_class_installed",
    "prefetch_bulk_l2",
]
