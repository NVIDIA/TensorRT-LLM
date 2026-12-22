# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This ModelCore's Blackwell MegaMoE kernel: the stock fused kernel with the one-handshake low-latency routing
exchange, the epoch tail, FC2 k-slices, an fc1 weight L2 prefetch and reserved SMs.

`DepBlackwellMegaMoeKernel` subclasses the stock `BlockScaledSwapAbMegaMoeKernel`:

* Exchange and epoch tail (`comm`): before the kernel registers its workspace, its token communication and
  NVLink-domain router are swapped to `comm`'s classes (`comm.adopt_components`), and the standalone top-k reduce runs
  as `topk_reduce.DepTopkReduce`. The workspace's tail parity is off: the last CTA zeroes the tail-reset space itself.
  A bucket whose layout the exchange or the epoch tail does not serve is refused at construction.
* FC2 k-slices (`fc12`): the epilogue, mainloop and work-tile adapter run as `fc12`'s classes; the stock whole-block
  counters stay unused. A tactic the k-slices do not fit is refused at construction.
* fc1 L2 prefetch: while the scheduler warp waits for the routing exchange, the otherwise idle TMA-A warp of every CTA
  issues bulk L2 prefetches of the planned fc1 weight and scale-factor bytes (`plan.l2_prefetch_plan`). A cache hint
  only: the outputs are unchanged. The kernel needs the weights' global addresses, which the stock kernel takes only as
  TMA descriptors; `__call__` records them where it builds those descriptors (`fc12.DepFc12Mainloop`) and hands
  them to the kernel as two extra arguments.
* Reserved SMs: a bucket of at most 32 rows per rank gives up clusters of its persistent grid (`plan.reserved_sms`)
  for the shared expert's GEMMs, which run beside it on another stream. The work tiles a CTA runs change, not their
  math.

The stock kernel body has no override point for the prefetch and the tail, so this class carries a copy of it
(`_kernel_dep`) whose only changes are the two prefetch arguments, the k-slice counters and adapter, the prefetch at
the start of the TMA-A warp's role, the tail (no drain barrier and reset; the epoch tail's cluster barrier and count)
and its name. A change to the stock `_kernel` must be made to the copy too.

The copy's symbol keeps CuTe DSL's default ``cutlass`` component (``DepBlackwellMegaMoeKernel_cutlass_<n>``); the naming
options are part of `name()`, the compiled identity.

`install_kernel_class` makes the MegaMoE op build this class on Blackwell for the process. This ModelCore installs it
before its MoE layers create their weights, so every rank sizes the same symmetric workspace for it.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cutlass_dsl import Boolean, Int32, Int64

from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.api import ImplDesc, ProblemDesc
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain.token_comm import (
    TokenCommArgs,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.helper_weight_ready_gate import (
    make_helper_weight_ready_generation_gate,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.iket_compat import iket
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.live_rows import live_rows_at
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.custom_mix_cga_helpers import (
    TmaAtomOrPair,
    _active_cluster_uses_cluster_sync,
    pipeline_init_arrive_mixed_cga,
    pipeline_init_wait_mixed_cga,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_fc12_epilogue import (  # noqa: E501
    GatedActEpilogueArgs,
    SwapABGatedActEpilogue,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_fc12_epilogue_dedup import (  # noqa: E501
    GatedActEpilogueArgsDedup,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_fc12_extension import (  # noqa: E501
    BlockScaledSwapAbFc12Extension,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_fc12_mainloop import (  # noqa: E501
    BlockScaledSwapAbFc12Mainloop,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_mega_moe_kernel import (  # noqa: E501
    BlockScaledSwapAbMegaMoeKernel,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.schedulers.fc12_mapping import (
    BlockPhase,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.schedulers.shared_fc12_scheduler import (
    SharedExpertTileSchedule,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.quant_def import QuantKind

from .comm import adopt_components
from .fc12 import DepFc12Extension, DepFc12Mainloop, DepGatedActEpilogue
from .plan import (
    L2_PREFETCH_CHUNK,
    L2_PREFETCH_MIB,
    L2_PREFETCH_MODE,
    Fc2KSlices,
    L2PrefetchPlan,
    fc2_kslices,
    kernel_name_suffix,
    l2_prefetch_bytes,
    l2_prefetch_chunk,
    l2_prefetch_plan,
    reserved_clusters,
)
from .ptx import prefetch_bulk_l2
from .topk_reduce import DepTopkReduce

# (world size, max tokens per rank, local experts, hidden size, top-k) -> byte offset of the epoch arrival words in the
# shared workspace of a kernel of that bucket (`epoch_arrival_offset`), recorded by every kernel this class builds.
_EPOCH_ARRIVAL_OFFSETS: Dict[Tuple[int, int, int, int, int], int] = {}

# `_kernel_dep`'s symbol: the class name, then CuTe DSL's "cutlass" component (module docstring), then the trace index.
_NAME_OPTIONS = {"remove_cutlass_symbol": False, "keep_mangled_name": False}
# The naming in `name()`, the compiled kernel's identity, so an object built under another symbol is not reused.
_NAME_OPTIONS_KEY = "_name_" + "_".join(
    f"{option}{int(value)}" for option, value in sorted(_NAME_OPTIONS.items())
)


def epoch_arrival_offset_of(
    *, world_size: int, max_tokens_per_rank: int, local_experts: int, hidden_size: int, topk: int
) -> Optional[int]:
    """The byte offset of the epoch arrival words in the shared workspace of this class's kernel for the bucket, or
    None when no kernel of that bucket was built in this process."""
    return _EPOCH_ARRIVAL_OFFSETS.get(
        (int(world_size), int(max_tokens_per_rank), int(local_experts), int(hidden_size), int(topk))
    )


class DepBlackwellMegaMoeKernel(BlockScaledSwapAbMegaMoeKernel):
    """The stock Blackwell MegaMoE kernel with the one-handshake exchange, the epoch tail, FC2 k-slices, the fc1 L2
    prefetch and reserved SMs (module docstring)."""

    l2_prefetch_budget = l2_prefetch_bytes(L2_PREFETCH_MIB)
    l2_prefetch_mode = L2_PREFETCH_MODE
    l2_prefetch_chunk = l2_prefetch_chunk(L2_PREFETCH_CHUNK)

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        # Reserved SMs: a launch without a fallback cluster shape gives up whole clusters of its persistent grid.
        self.reserved_cluster_count = 0
        cluster_shape = tuple(impl_desc["cluster_shape_mn"])
        fallback = impl_desc.get("fallback_cluster_shape_mn")
        if fallback is None or tuple(fallback[:2]) == cluster_shape[:2]:
            launch_cluster_count = int(impl_desc["launch_cluster_count"])
            self.reserved_cluster_count = reserved_clusters(
                cluster_shape[0] * cluster_shape[1],
                launch_cluster_count,
                int(problem_desc["max_tokens_per_rank"]),
            )
            if self.reserved_cluster_count:
                impl_desc = ImplDesc(
                    {
                        **impl_desc,
                        "launch_cluster_count": launch_cluster_count - self.reserved_cluster_count,
                    }
                )
        BlockScaledSwapAbMegaMoeKernel.__init__(self, problem_desc, impl_desc)
        if self._topk_reduce is not None:
            # The standalone reduce waits for the epoch arrivals, which live in the plane's shared workspace.
            if type(self._topk_reduce) is not DepTopkReduce.__mro__[1]:
                raise RuntimeError(
                    f"the MegaMoE top-k reduce is {type(self._topk_reduce).__name__}, not the static TopkReduce "
                    "whose reduce this kernel extends"
                )
            self._topk_reduce.__class__ = DepTopkReduce
            self._topk_reduce.plane_to_arrival_bytes = self.epoch_arrival_offset() - int(
                self._device_workspace.offset(self.token_comm.pre_reduced_activation_region)
            )
        _EPOCH_ARRIVAL_OFFSETS[
            (
                int(self.world_size),
                int(self.max_tokens_per_rank),
                int(self.local_expert_count),
                int(self.hidden_size),
                int(self.topk),
            )
        ] = self.epoch_arrival_offset()

    def _build_device_workspace(self):
        # The base constructor calls this once its token communication exists and before anything registers the
        # router's or the component's regions.
        token_comm = adopt_components(self.token_comm)
        if token_comm is None:
            raise RuntimeError(
                "this MegaMoE kernel runs the NVLink-domain token communication only, got "
                f"{type(self.token_comm).__name__}"
            )
        if not token_comm._router.exchange_v2:
            raise RuntimeError(
                "this MegaMoE kernel's bucket does not take the one-handshake routing exchange: "
                f"{token_comm._router.exchange_v2_decline_reason}"
            )
        if not token_comm.epoch_tail:
            raise RuntimeError(
                f"this MegaMoE kernel's bucket does not take the epoch tail: {token_comm.epoch_tail_decline_reason}"
            )
        self.tail_parity = False
        if self.ring_token_blocks:
            raise RuntimeError(
                "this MegaMoE kernel's FC2 k-slices count whole token blocks, not a ring workspace"
            )
        if type(self.epilogue) is not SwapABGatedActEpilogue:
            raise RuntimeError(
                f"the MegaMoE epilogue is {type(self.epilogue).__name__}, not the one this kernel signals k-slices from"
            )
        try:
            self.fc2_kslices: Fc2KSlices = fc2_kslices(
                mma_tiler_mnk=tuple(self.mma_tiler_mnk),
                use_2cta_instrs=bool(self.use_2cta_instrs),
                cluster_m=int(self.cluster_shape_mn[0]),
                intermediate_gateup=int(self.intermediate_gateup_size),
                fc1_tile_columns=SwapABGatedActEpilogue._EpilogueFc1IntermediateDownTileSize,
            )
        except ValueError as error:
            raise RuntimeError(
                f"this MegaMoE kernel's tactic does not take the FC2 k-slices: {error}"
            ) from error
        self.epilogue.__class__ = DepGatedActEpilogue
        token_comm.fc1_kslice_done_counter_count = (
            token_comm.max_fc1_ready_slot_count * self.fc2_kslices.count
        )
        return BlockScaledSwapAbMegaMoeKernel._build_device_workspace(self)

    def _build_mainloop_and_smem(self, problem_desc, resolved_impl_desc):
        mainloop, smem_workspace = BlockScaledSwapAbMegaMoeKernel._build_mainloop_and_smem(
            self, problem_desc, resolved_impl_desc
        )
        if type(mainloop) is not BlockScaledSwapAbFc12Mainloop:
            raise RuntimeError(
                f"the MegaMoE mainloop is {type(mainloop).__name__}, not the one this kernel prefetches for"
            )
        mainloop.__class__ = DepFc12Mainloop
        self.l2_prefetch = self._plan_l2_prefetch()
        return mainloop, smem_workspace

    def _plan_l2_prefetch(self) -> Optional[L2PrefetchPlan]:
        """The fc1 prefetch of this build, or None when the budget covers no whole chunk."""
        plan = l2_prefetch_plan(
            local_experts=self.local_expert_count,
            intermediate_gateup=self.intermediate_gateup_size,
            hidden=self.hidden_size,
            budget_bytes=self.l2_prefetch_budget,
            mode=self.l2_prefetch_mode,
            chunk=self.l2_prefetch_chunk,
        )
        return plan if plan.items > 0 else None

    def epoch_arrival_offset(self) -> int:
        """Byte offset in the shared workspace of the two Int32 words (arrivals, target) a reader of this kernel's
        pre-reduced plane waits on."""
        return int(self._device_workspace.offset(self.token_comm.epoch_arrival_region))

    def name(self) -> str:
        plan = getattr(self, "l2_prefetch", None)
        suffix = kernel_name_suffix(
            exchange_v2=True,
            epoch_tail=True,
            fc2_kslice_count=self.fc2_kslices.count,
            l2_prefetch_bytes_=self.l2_prefetch_budget if plan is not None else 0,
            l2_prefetch_mode=self.l2_prefetch_mode,
            l2_prefetch_chunk_=self.l2_prefetch_chunk,
            reserved_clusters_=self.reserved_cluster_count,
        )
        return BlockScaledSwapAbMegaMoeKernel.name(self) + suffix + _NAME_OPTIONS_KEY

    def _kernel(self, *arguments):
        """The stock `__call__`'s kernel construction, with the fc1 base pointers `__call__` just handed the
        mainloop appended."""
        sources = self._mainloop.__dict__.pop("fc1_prefetch_sources", None)
        if sources is None:
            raise RuntimeError(
                "the MegaMoE kernel was built before its mainloop prepared the fc1 TMA descriptors"
            )
        return self._kernel_dep(*arguments, *sources)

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

    # --- The inherited kernel body (copied; see the module docstring). ---
    @cute.kernel
    def _kernel_dep(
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
        """Compose TokenComm, Scheduler, Mainloop, and Epilogue: the inherited kernel body, with the TMA-A warp
        first prefetching the planned fc1 bytes into L2 while the scheduler waits for the routing exchange, and the
        epoch tail in place of the drain barrier and reset."""
        # First statement on purpose: a by-value NCCL DevComm argument must be materialized where it
        # dominates the whole kernel; the component keeps only scalar pointers for nested JIT regions.
        self.token_comm.prepare_device_resources(gin_dev_comm, gin_window, gin_shared_window_offset)
        self._mainloop.materialize_codegen_members()
        storage_type = self._smem_workspace.storage_class()
        smem_allocator = utils.SmemAllocator()
        storage = smem_allocator.allocate(storage_type)
        smem_base = storage.buffer.data_ptr()
        self._device_workspace.assign_device_members(local_workspace, shared_workspace, tmp_buffer)
        fc1_done_counter = self._device_workspace.tensor(
            self.token_comm.fc1_kslice_done_counter_region
        )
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
        kernel_extension = DepFc12Extension(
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
            fc2_kslice_count=self.fc2_kslices.count,
            fc1_tiles_per_fc2_kslice=self.fc2_kslices.tiles_per_slice,
            fc1_tiles_last_fc2_kslice=self.fc2_kslices.tiles_last_slice,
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
            elif cutlass.const_expr(self.token_back_mode in ("standalone_warps", "hybrid_warps")):  # nosec B105
                iket.range_push("mega.token_back_standalone")
                if cutlass.const_expr(not self._diag_skip_token_back):
                    self.token_comm.token_back(self._smem_workspace, smem_base)
                iket.range_pop()
                finalize_barrier.arrive_unaligned()
            elif cutlass.const_expr(self.relay_warp_count > 0):
                # Relay warps 12-15 of the internode component (no finalize-barrier participation).
                self.token_comm.relay_warp_body(self._smem_workspace, smem_base)
        # The epoch tail (comm.DepTokenComm): every thread arrives on the cluster barrier once its role is done; the
        # counting warp (past the finalize barrier, so its CTA's stores are drained and its pulls finished) counts the
        # CTA and, in the last CTA, sends the arrivals; only then does every thread wait on the barrier, which keeps
        # the CTA resident until its peer is done with it. The token-in transfer warps never touch a peer CTA's shared
        # memory, so they arrive relaxed. A one-CTA cluster keeps the CTA barrier before the count.
        uses_cluster_sync = _active_cluster_uses_cluster_sync(
            self.cluster_shape_mn, self.resolved_fallback_cluster_shape_mn, is_fallback_cluster
        )
        if uses_cluster_sync:
            if warp_idx >= Int32(self.transfer_warp_idx_start) and warp_idx < Int32(
                self.token_in_end_warp_idx
            ):
                cute.arch.cluster_arrive_relaxed()
            else:
                cute.arch.cluster_arrive()
        else:
            cute.arch.sync_threads()
        if warp_idx == Int32(self.transfer_warp_idx_start):
            self.token_comm.run_epoch_tail(thread_idx % Int32(32))
        if uses_cluster_sync:
            cute.arch.cluster_wait()
        self.token_comm.remove_device_members()
        self._device_workspace.remove_device_members()


def install_kernel_class() -> None:
    """Make the MegaMoE op construct `DepBlackwellMegaMoeKernel` for Blackwell launches in this process. Call before
    any MoE layer creates its weights (the op sizes the symmetric workspace from the kernel it builds); idempotent."""
    from tensorrt_llm._torch.moe.kernels import megamoe_kernels

    current = megamoe_kernels.BlackwellInferenceMegaMoE
    if current is DepBlackwellMegaMoeKernel:
        return
    if current is not BlockScaledSwapAbMegaMoeKernel:
        raise RuntimeError(
            f"the MegaMoE Blackwell kernel class is already {current.__qualname__}; this ModelCore builds its own"
        )
    # MV2-EXCEPTION(modelcore): the MegaMoE op builds its kernel from this module-level class, so the ModelCore sets it
    # for the process at load; one ModelCore runs per process, and another installed class is refused above.
    megamoe_kernels.BlackwellInferenceMegaMoE = DepBlackwellMegaMoeKernel


def kernel_class_installed() -> bool:
    from tensorrt_llm._torch.moe.kernels import megamoe_kernels

    return megamoe_kernels.BlackwellInferenceMegaMoE is DepBlackwellMegaMoeKernel


DepBlackwellMegaMoeKernel._kernel_dep.set_name_prefix(
    DepBlackwellMegaMoeKernel.__name__, **_NAME_OPTIONS
)
