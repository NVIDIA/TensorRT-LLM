# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 K96/K64 MMA consumer for frozen NVFP4 prefill using K256 operand stages."""

from typing import Optional

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Boolean, Int32, dsl_user_op
from cutlass.experimental import primitives as prims

from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.ptx_helpers import (
    red_add_relaxed_gpu_s32,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega import (
    dynamic_mainloop,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.schedulers.base import (
    SchedulerConsumer,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.schedulers.fc12_mapping import (
    BlockPhase,
)


@dsl_user_op
def _in_window_descriptor(base, near, second: bool, *, loc=None, ip=None):
    # A K96 operand occupies 48 bytes. Both K96 intervals lie wholly in this 128B swizzle
    # window. Advance K64 by one 16B atom for the second start, with the absolute next set to K0.
    offset = "xor.b64 addr, addr, 1;" if second else ""
    return llvm.inline_asm(
        ir.IntegerType.get_signless(64),
        [base, near],
        "{ .reg .b64 base,addr,val; and.b64 base,$1,0x3fff; and.b64 addr,$2,0x3fff; "
        + offset
        + " bfi.b64 val,addr,$1,0,14; bfi.b64 val,base,val,16,14; or.b64 $0,val,0x0010000000000000; }",
        "=l,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _issue_wide_tile(
    *,
    quant_kind,
    acc_tensor,
    a_frag_tile,
    b_frag_tile,
    sfa_tensor,
    sfb_tensor,
    k_tile_idx,
    valid_tokens_in_tile,
    mma_tiler_mnk,
    loc=None,
    ip=None,
):
    n_field = dynamic_mainloop._align16(valid_tokens_in_tile) >> Int32(3)
    accumulator = dynamic_mainloop._tmem_ptr_to_i32(
        dynamic_mainloop._as_value(acc_tensor[None, 0, 0].iterator)
    )

    def operand(fragment, plane):
        return dynamic_mainloop._smem_desc_to_i64(
            dynamic_mainloop._as_value(fragment[None, 0, plane].iterator)
        )

    def scale(tensor, plane):
        return Int32(
            dynamic_mainloop._tmem_ptr_to_i32(
                dynamic_mainloop._as_value(tensor[None, 0, plane].iterator)
            )
        )

    for segment, plane in enumerate((0, 1, 3)):
        a = operand(a_frag_tile, plane)
        b = operand(b_frag_tile, plane)
        sfa = scale(sfa_tensor, plane)
        sfb = scale(sfb_tensor, plane)
        if segment < 2:
            a = _in_window_descriptor(operand(a_frag_tile, 0), a, segment == 1)
            b = _in_window_descriptor(operand(b_frag_tile, 0), b, segment == 1)
        if segment == 1:
            # Scale six starts at byte two of the second four-scale word. The address
            # high bits select that byte in both instruction descriptor scale fields.
            sfa |= Int32(-2147483648)
            sfb |= Int32(-2147483648)
        static = dynamic_mainloop.build_static_idesc_base(
            umma_m=mma_tiler_mnk[0],
            a_format=quant_kind.weight_format_code,
            b_format=quant_kind.activation_format_code,
            scale_format=quant_kind.scale_format_code,
            k_size_bit=int(segment < 2),
        )
        idesc = dynamic_mainloop.compute_idesc(
            static_base=static,
            n_dim_value=n_field,
            sfa_tmem_addr_i32=sfa.ir_value(),
            sfb_tmem_addr_i32=sfb.ir_value(),
        )
        accumulate = k_tile_idx != 0 if segment == 0 else True
        with cute.arch.elect_one():
            dynamic_mainloop._tcgen05_mma_block_scaled(
                cta_group=2,
                umma_kind="mxf4nvf4",
                scale_vec_suffix=".block16",
                d_tmem_i32=accumulator,
                a_desc_i64=a,
                b_desc_i64=b,
                idesc_i32=idesc.ir_value(),
                enable_input_d_i32=Int32(Boolean(accumulate)).ir_value(),
                sfa_tmem_i32=sfa.ir_value(),
                sfb_tmem_i32=sfb.ir_value(),
            )


@cute.jit
def _issue(
    *,
    quant_kind: cutlass.Constexpr,
    acc_tensor: cute.Tensor,
    a_frag_tile: cute.Tensor,
    b_frag_tile: cute.Tensor,
    sfa_tensor: cute.Tensor,
    sfb_tensor: cute.Tensor,
    k_tile_idx: Int32,
    valid_tokens_in_tile: Int32,
    mma_tiler_mnk: cutlass.Constexpr,
):
    if valid_tokens_in_tile > 128:
        _issue_wide_tile(
            quant_kind=quant_kind,
            acc_tensor=acc_tensor,
            a_frag_tile=a_frag_tile,
            b_frag_tile=b_frag_tile,
            sfa_tensor=sfa_tensor,
            sfb_tensor=sfb_tensor,
            k_tile_idx=k_tile_idx,
            valid_tokens_in_tile=valid_tokens_in_tile,
            mma_tiler_mnk=mma_tiler_mnk,
        )
    else:
        dynamic_mainloop.issue_dynamic_block_scaled_mma_tile(
            quant_kind=quant_kind,
            acc_tensor=acc_tensor,
            a_frag_tile=a_frag_tile,
            b_frag_tile=b_frag_tile,
            sfa_tensor=sfa_tensor,
            sfb_tensor=sfb_tensor,
            k_tile_idx=k_tile_idx,
            valid_tokens_in_tile=valid_tokens_in_tile,
            mma_tiler_mnk=mma_tiler_mnk,
        )


class UltraRoutedMainloop:
    """Keep the weight and token producers and the FC1/FC2 ring protocol of the original mainloop."""

    def __init__(self, mainloop):
        self.mainloop = mainloop

    def __getattr__(self, name: str):
        return getattr(self.mainloop, name)

    @cute.jit
    def run_mma(
        self,
        *,
        tmem_allocator,
        ab_pipeline: pipeline.PipelineAsync,
        ab_pipeline_state: pipeline.PipelineState,
        acc_pipeline: pipeline.PipelineAsync,
        sched_consumer: SchedulerConsumer,
        ring_device_workspace=None,
        ring_retire_region: Optional[str] = None,
    ) -> None:
        """Issue full and ragged K256 tiles on the existing operand and accumulator pipelines."""
        fragment_a = self.tiled_mma.make_fragment_A(self.a_smem_tensor)
        fragment_b = self.tiled_mma.make_fragment_B(self.b_smem_tensor)

        tmem_allocator.wait_for_alloc()
        accumulator_pointer = tmem_allocator.retrieve_ptr(self.acc_dtype)
        accumulator_layout = cute.make_layout(
            self.accumulator_shape, stride=self.accumulator_stride
        )
        accumulator_base = cute.make_tensor(accumulator_pointer, accumulator_layout)

        sfa_pointer = cute.recast_ptr(
            accumulator_pointer + self.num_accumulator_tmem_cols, dtype=self.sf_dtype
        )
        sfa_layout = blockscaled_utils.make_tmem_layout_sfa(
            self.tiled_mma,
            self.mma_tiler_mnk,
            self.sf_vec_size,
            cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tmem_sfa = cute.make_tensor(sfa_pointer, sfa_layout)

        sfb_pointer = cute.recast_ptr(
            accumulator_pointer + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
            dtype=self.sf_dtype,
        )
        sfb_layout = blockscaled_utils.make_tmem_layout_sfb(
            self.tiled_mma,
            self.mma_tiler_mnk,
            self.sf_vec_size,
            cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0)),
        )
        tmem_sfb = cute.make_tensor(sfb_pointer, sfb_layout)

        tiled_copy_sfa, partitioned_smem_sfa, partitioned_tmem_sfa = self._s2t_copy_and_partition(
            self.sfa_smem_tensor, tmem_sfa
        )
        tiled_copy_sfb, partitioned_smem_sfb, partitioned_tmem_sfb = self._s2t_copy_and_partition(
            self.sfb_smem_tensor, tmem_sfb
        )

        acc_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_accumulator_pipeline_stages
        )
        work_tile = sched_consumer.consume_work()
        while work_tile.is_valid_tile:
            is_fc1 = work_tile.phase == Int32(BlockPhase.Linear1)
            k_tile_count = Int32(0)
            if is_fc1:
                k_tile_count = self.fc1_k_tile_count
            else:
                k_tile_count = self.fc2_k_tile_count
            if cutlass.const_expr(self.overlapping_accum):
                acc_stage_index = acc_producer_state.phase ^ 1
            else:
                acc_stage_index = acc_producer_state.index

            if self.is_leader_cta:
                accumulator = accumulator_base[(None, None, acc_stage_index)]
                accumulator = cute.tiled_divide(accumulator, accumulator.shape)
                next_ab_pipeline_state = ab_pipeline_state.clone()
                next_ab_pipeline_state.advance()
                full_status = ab_pipeline.consumer_try_wait(ab_pipeline_state)
                acc_pipeline.producer_acquire(acc_producer_state)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                if cutlass.const_expr(ring_retire_region is not None):
                    # Only lane zero releases the FC2 token block after its last operand read.
                    ring_retire_block = Int32(-1)
                    if cute.arch.lane_idx() == Int32(0):
                        if work_tile.phase == Int32(BlockPhase.Linear2):
                            if work_tile.tile_m_idx * Int32(self.cta_tile_m) < Int32(
                                self.hidden_size
                            ):
                                ring_retire_block = (
                                    work_tile.cumulative_token_block_count + work_tile.tile_n_idx
                                )

                for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                    ab_pipeline.consumer_wait(ab_pipeline_state, full_status)
                    next_full_status = cutlass.Boolean(1)
                    if k_tile_idx + 1 < k_tile_count:
                        next_full_status = ab_pipeline.consumer_try_wait(next_ab_pipeline_state)

                    s2t_stage_coord = (None, None, None, None, ab_pipeline_state.index)
                    cute.copy(
                        tiled_copy_sfa,
                        partitioned_smem_sfa[s2t_stage_coord],
                        partitioned_tmem_sfa,
                    )
                    cute.copy(
                        tiled_copy_sfb,
                        partitioned_smem_sfb[s2t_stage_coord],
                        partitioned_tmem_sfb,
                    )
                    stage_coord = (None, None, None, ab_pipeline_state.index)
                    _issue(
                        quant_kind=self.quant_kind,
                        acc_tensor=accumulator,
                        a_frag_tile=fragment_a[stage_coord],
                        b_frag_tile=fragment_b[stage_coord],
                        sfa_tensor=tmem_sfa,
                        sfb_tensor=tmem_sfb,
                        k_tile_idx=k_tile_idx,
                        valid_tokens_in_tile=work_tile.valid_tokens_in_cta_tile,
                        mma_tiler_mnk=self.mma_tiler_mnk,
                    )
                    ab_pipeline.consumer_release(ab_pipeline_state)
                    ab_pipeline_state.advance()
                    next_ab_pipeline_state.advance()
                    full_status = next_full_status

                if cutlass.const_expr(ring_retire_region is not None):
                    if ring_retire_block >= Int32(0):
                        red_add_relaxed_gpu_s32(
                            ring_device_workspace.element_ptr(
                                ring_retire_region, ring_retire_block
                            ),
                            Int32(1),
                        )
                acc_pipeline.producer_commit(acc_producer_state)
            acc_producer_state.advance()
            work_tile = sched_consumer.consume_work()

        acc_pipeline.producer_tail(acc_producer_state)
