# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# FORKED_FROM: tensorrt_llm/_torch/cute_dsl_kernels/cutedsl_megamoe/kernel_src/rubin/inference/mega/block_scaled_swap_ab_fc12_mainloop.py@0d95ec46cc  # noqa: E501

"""Mainloop component for the Rubin block-scaled swap-AB FC12 kernel."""

from typing import ClassVar, Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.rubin_helpers as sm107_utils
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cutlass_dsl import Boolean, Int32, Int64

from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.api import (
    ImplDesc,
    KernelComponent,
    OptionalRequirement,
    ProblemDesc,
    StaticOrRuntimeIntegerType,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.dsl_helpers import (
    spin_wait,
    tma_multicast_mask,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.iket_compat import iket
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.utils import (
    ceil_div,
    round_up,
    strides_equal_ignoring_singletons,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.rubin.inference.mega import (
    dynamic_mainloop,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.quant_def import QuantKind

from .....helpers.cute_py_helpers import (
    Tcgen05MmaInstruction,
    make_smem_layouts,
    tcgen05_block_scaled_acc_dtype,
    tcgen05_smem_alloc_type,
)
from .....helpers.kernel_stamps import (
    KernelStamps,
    MegaMoeStampSlot,
    TileTrace,
    TileTraceField,
    read_globaltimer,
)
from .....helpers.ptx_helpers import mbarrier_complete_tx_local, read_clock64
from .....helpers.smem_workspace import SmemWorkspace
from ....blackwell.custom_mix_cga_helpers import (
    PipelineTmaUmmaMixedCga,
    TmaAtomOrPair,
    bind_executable_tma_load_fields,
    make_executable_tma_atom_or_pair,
    select_tma_atom_for_cluster,
)
from ....schedulers.base import SchedulerConsumer
from ....schedulers.fc12_mapping import BlockPhase
from .block_scaled_swap_ab_fc12_extension import BlockScaledSwapAbFc12Extension


class BlockScaledSwapAbFc12Mainloop(KernelComponent):
    """Own all Rubin load, MMA, pipeline, SMEM, and TMEM mainloop state."""

    ab_pipeline_mbarriers_region: ClassVar[str] = (
        "rubin.swap_ab_fc12.mainloop.ab_pipeline_mbarriers"
    )
    a_smem_tensor_region: ClassVar[str] = "rubin.swap_ab_fc12.mainloop.a_smem_tensor"
    b_smem_tensor_region: ClassVar[str] = "rubin.swap_ab_fc12.mainloop.b_smem_tensor"
    sfa_smem_tensor_region: ClassVar[str] = "rubin.swap_ab_fc12.mainloop.sfa_smem_tensor"
    sfb_smem_tensor_region: ClassVar[str] = "rubin.swap_ab_fc12.mainloop.sfb_smem_tensor"
    acc_pipeline_mbarriers_region: ClassVar[str] = (
        "rubin.swap_ab_fc12.mainloop.acc_pipeline_mbarriers"
    )
    tmem_holding_buffer_region: ClassVar[str] = "rubin.swap_ab_fc12.mainloop.tmem_holding_buffer"
    tmem_deallocation_mbarrier_region: ClassVar[str] = (
        "rubin.swap_ab_fc12.mainloop.tmem_deallocation_mbarrier"
    )
    tmem_allocation_barrier_id: ClassVar[int] = 2

    @classmethod
    def problem_desc_require(cls) -> dict[str, type]:
        return {
            "quant_kind": str,
            "a_major_mode": OperandMajorMode,
            "b_major_mode": OperandMajorMode,
            "hidden_size": StaticOrRuntimeIntegerType,
            "intermediate_gateup_size": StaticOrRuntimeIntegerType,
        }

    @classmethod
    def impl_desc_require(cls) -> dict[str, type]:
        return {
            "mma_instruction_mnk": tuple,
            "mma_tiler_mnk": tuple,
            "mma_k_mode": str,
            "cluster_shape_mn": tuple,
            "fallback_cluster_shape_mn": OptionalRequirement(Optional[tuple]),
            "use_2cta_instrs": bool,
            "mainloop_smem_budget_bytes": int,
            "num_accumulator_consumer_warps_per_cta": int,
        }

    # K-blocks ahead of the current TMA load at which the TMA warps also prefetch the same tile's A and B into L2
    # (0 = no prefetch). Set by the owning kernel before codegen; it changes no loaded byte.
    l2_prefetch_distance: int = 0
    # Issue order inside the k-block loops (set by the owning kernel before codegen; loads, MMAs and their order do
    # not change): the TMA warps issue a stage's loads before peeking at the next empty slot, and the MMA warp queues a
    # k-block's MMAs before peeking at the next full stage. Default: peek first (the stock order).
    early_issue_producer: bool = False
    early_issue_mma: bool = False
    # Right-sized token loads (set by the owning kernel before codegen when ``b_slab_supported``): a token tile with
    # fewer valid rows than the CTA's B box loads only the 32-row slabs its dynamic-N MMA reads, through a second TMA
    # atom, and the pair leader completes the skipped bytes on the stage's full barrier. Full tiles keep the single
    # box. The MMA reads the same SMEM bytes either way (rows past align16(valid) are never read), so results keep
    # their bits.
    b_slab_loads: bool = False
    b_slab_rows: ClassVar[int] = 32

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        self._validate_desc_inputs(problem_desc, impl_desc)

        self.quant_kind = QuantKind(problem_desc["quant_kind"])
        self.a_dtype = self.quant_kind.weight_dtype
        self.b_dtype = self.quant_kind.activation_dtype
        self.sf_dtype = self.quant_kind.sf_dtype
        self.sf_vec_size = self.quant_kind.sf_vec_size
        self.acc_dtype = tcgen05_block_scaled_acc_dtype
        self.a_major_mode = problem_desc["a_major_mode"]
        self.b_major_mode = problem_desc["b_major_mode"]
        self.hidden_size = problem_desc["hidden_size"]
        self.intermediate_gateup_size = problem_desc["intermediate_gateup_size"]
        self.mma_instruction_mnk = impl_desc["mma_instruction_mnk"]
        self.mma_tiler_mnk = impl_desc["mma_tiler_mnk"]
        self.mma_k_mode = impl_desc["mma_k_mode"]
        self.cluster_shape_mn = impl_desc["cluster_shape_mn"]
        self.fallback_cluster_shape_mn = impl_desc.get("fallback_cluster_shape_mn")
        self.use_2cta_instrs = impl_desc["use_2cta_instrs"]
        self.mainloop_smem_budget_bytes = impl_desc["mainloop_smem_budget_bytes"]
        self.num_accumulator_consumer_warps_per_cta = impl_desc[
            "num_accumulator_consumer_warps_per_cta"
        ]

        self.architecture = "sm_107"
        self.mma_cta_count = 2 if self.use_2cta_instrs else 1
        self.instruction_k = self.mma_instruction_mnk[2]
        self.num_mma_instructions_per_ab_stage = self.mma_tiler_mnk[2] // self.instruction_k
        self._validate_configuration()

        self.cta_tile_m = self.mma_tiler_mnk[0] // self.mma_cta_count
        self.cta_tile_n = self.mma_tiler_mnk[1]
        self.mma_tile_k = self.mma_tiler_mnk[2]
        tmem_plan = impl_desc["tmem_plan"]
        self.num_sfa_tmem_cols = tmem_plan.sfa_columns
        self.num_sfb_tmem_cols = tmem_plan.sfb_columns
        self.num_sf_tmem_cols = tmem_plan.sfa_columns + tmem_plan.sfb_columns
        self.num_tmem_alloc_cols = tmem_plan.allocation_columns
        self.num_accumulator_stages = tmem_plan.accumulator_stage_count
        self.num_accumulator_pipeline_stages = tmem_plan.accumulator_pipeline_stages
        if tmem_plan.accumulator_stage_stride_columns != tmem_plan.accumulator_stage_columns:
            raise ValueError("Rubin MegaMoE does not support overlapping accumulator stages.")
        if tmem_plan.accumulator_pipeline_stages != tmem_plan.accumulator_stage_count:
            raise ValueError(
                "Rubin MegaMoE requires one pipeline stage per disjoint accumulator stage."
            )
        self.num_accumulator_tmem_cols = tmem_plan.accumulator_columns
        self.accumulator_shape = (
            self.cta_tile_m,
            self.cta_tile_n,
            tmem_plan.accumulator_stage_count,
        )
        self.accumulator_stride = (1 << 16, 1, tmem_plan.accumulator_stage_stride_columns)

        self.mma_instruction = Tcgen05MmaInstruction(
            a_type=self.a_dtype,
            b_type=self.b_dtype,
            acc_type=self.acc_dtype,
            instruction_mnk=self.mma_instruction_mnk,
            participates=self.mma_cta_count,
            sfa_type=self.sf_dtype,
            sfb_type=self.sf_dtype,
            sf_vec_size=self.sf_vec_size,
        )
        self.a_smem_alloc_dtype = tcgen05_smem_alloc_type(
            self.a_dtype, self.b_dtype, self.architecture
        )
        self.b_smem_alloc_dtype = tcgen05_smem_alloc_type(
            self.b_dtype, self.a_dtype, self.architecture
        )
        self.sfb_instruction_shape_mnk = (
            self.mma_instruction_mnk[0] // self.mma_cta_count,
            round_up(self.mma_instruction_mnk[1], 128),
            self.instruction_k,
        )
        self.sfb_mma_instruction = Tcgen05MmaInstruction(
            a_type=self.a_dtype,
            b_type=self.b_dtype,
            acc_type=self.acc_dtype,
            instruction_mnk=self.sfb_instruction_shape_mnk,
            participates=1,
            sfa_type=self.sf_dtype,
            sfb_type=self.sf_dtype,
            sf_vec_size=self.sf_vec_size,
        )
        self.mma_tiler_sfb = (
            self.sfb_instruction_shape_mnk[0],
            self.sfb_instruction_shape_mnk[1],
            self.mma_tile_k,
        )
        self.cluster_layout_shape_vmnk = (
            (self.mma_cta_count,),
            self.cluster_shape_mn[0] // self.mma_cta_count,
            self.cluster_shape_mn[1],
            1,
        )
        self.cluster_layout_sfb_shape_vmnk = ((1,), *self.cluster_shape_mn, 1)
        self.resolved_fallback_cluster_shape_mn = (
            self.cluster_shape_mn
            if self.fallback_cluster_shape_mn is None
            else self.fallback_cluster_shape_mn
        )
        self.fallback_cluster_layout_shape_vmnk = (
            (self.mma_cta_count,),
            self.resolved_fallback_cluster_shape_mn[0] // self.mma_cta_count,
            self.resolved_fallback_cluster_shape_mn[1],
            1,
        )
        self.fallback_cluster_layout_sfb_shape_vmnk = (
            (1,),
            *self.resolved_fallback_cluster_shape_mn,
            1,
        )
        self.is_mixed_cga = self.resolved_fallback_cluster_shape_mn != self.cluster_shape_mn
        self.num_mcast_ctas_a = self.cluster_layout_shape_vmnk[2]
        self.num_mcast_ctas_b = self.cluster_layout_shape_vmnk[1]
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        self._select_ab_stage_plan()
        self.num_tma_load_bytes = self.ab_stage_tma_bytes * self.mma_cta_count

    def _validate_configuration(self) -> None:
        if self.mma_k_mode != "2x":
            raise ValueError(
                f"Rubin MegaMoE only supports mma_k_mode='2x', got {self.mma_k_mode!r}."
            )
        for field_name, dimensions, expected_rank in (
            ("mma_instruction_mnk", self.mma_instruction_mnk, 3),
            ("mma_tiler_mnk", self.mma_tiler_mnk, 3),
            ("cluster_shape_mn", self.cluster_shape_mn, 2),
        ):
            if len(dimensions) != expected_rank:
                raise ValueError(f"{field_name} must contain {expected_rank} dimensions.")
            if not all(
                isinstance(dimension, int) and not isinstance(dimension, bool)
                for dimension in dimensions
            ):
                raise TypeError(f"{field_name} dimensions must be Python integers.")
            if any(dimension <= 0 for dimension in dimensions):
                raise ValueError(f"{field_name} dimensions must be positive.")

        expected_instruction_k = self.quant_kind.instruction_k(self.mma_k_mode)
        if self.instruction_k != expected_instruction_k:
            raise ValueError(
                f"{self.quant_kind} requires Rubin 2x instruction K={expected_instruction_k}, got {self.instruction_k}."
            )
        expected_instruction_m = 256 if self.use_2cta_instrs else 128
        if self.mma_instruction_mnk[0] != expected_instruction_m:
            raise ValueError(
                f"{self.mma_cta_count}-CTA Rubin MMA requires instruction M={expected_instruction_m}, "
                f"got {self.mma_instruction_mnk[0]}."
            )
        if self.mma_instruction_mnk[:2] != self.mma_tiler_mnk[:2]:
            raise NotImplementedError(
                "Rubin MegaMoE does not implement M/N instruction repetition or B-reuse."
            )
        if self.mma_tiler_mnk[1] not in (64, 128, 256):
            raise ValueError("Rubin MegaMoE supports tile N in (64, 128, 256).")
        if self.mma_tiler_mnk[2] % self.instruction_k != 0:
            raise ValueError("mma_tiler K must be divisible by instruction K.")
        if self.cluster_shape_mn[0] % self.mma_cta_count != 0:
            raise ValueError("cluster M must be divisible by the MMA CTA count.")
        if self.fallback_cluster_shape_mn is not None:
            if len(self.fallback_cluster_shape_mn) != 2:
                raise ValueError("fallback_cluster_shape_mn must contain two dimensions.")
            if not all(
                isinstance(dimension, int) and not isinstance(dimension, bool)
                for dimension in self.fallback_cluster_shape_mn
            ):
                raise TypeError("fallback_cluster_shape_mn dimensions must be Python integers.")
            if any(dimension <= 0 for dimension in self.fallback_cluster_shape_mn):
                raise ValueError("fallback_cluster_shape_mn dimensions must be positive.")
            if self.fallback_cluster_shape_mn[0] % self.mma_cta_count != 0:
                raise ValueError("fallback cluster M must be divisible by the MMA CTA count.")
            if any(
                preferred_dimension % fallback_dimension != 0
                for preferred_dimension, fallback_dimension in zip(
                    self.cluster_shape_mn, self.fallback_cluster_shape_mn
                )
            ):
                raise ValueError(
                    "Preferred cluster dimensions must be divisible by fallback dimensions."
                )
        if self.mainloop_smem_budget_bytes <= 0:
            raise ValueError("mainloop_smem_budget_bytes must be positive.")
        if self.num_accumulator_consumer_warps_per_cta <= 0:
            raise ValueError("num_accumulator_consumer_warps_per_cta must be positive.")
        if isinstance(self.hidden_size, int) and self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")
        if isinstance(self.intermediate_gateup_size, int):
            if self.intermediate_gateup_size <= 0:
                raise ValueError("intermediate_gateup_size must be positive.")
            if self.intermediate_gateup_size % 2 != 0:
                raise ValueError("intermediate_gateup_size must be even.")

    def register_smem_regions(self, smem_workspace: SmemWorkspace) -> None:
        """Register the selected Rubin mainloop SMEM plan."""
        smem_workspace.register_mbarrier(
            self.ab_pipeline_mbarriers_region, self.num_ab_pipeline_stages * 2
        )
        for region_name, region in (
            (self.a_smem_tensor_region, self.a_smem_region),
            (self.b_smem_tensor_region, self.b_smem_region),
            (self.sfa_smem_tensor_region, self.sfa_smem_region),
            (self.sfb_smem_tensor_region, self.sfb_smem_region),
        ):
            smem_workspace.register_tensor(
                region_name,
                region.dtype,
                region.shape,
                stride=region.stride,
                swizzle=region.swizzle,
                byte_alignment=region.byte_alignment,
            )
        smem_workspace.register_mbarrier(
            self.acc_pipeline_mbarriers_region, self.num_accumulator_pipeline_stages * 2
        )
        smem_workspace.register_mbarrier(self.tmem_deallocation_mbarrier_region, 1)
        smem_workspace.register_tensor(
            self.tmem_holding_buffer_region, cutlass.Int32, (1,), byte_alignment=8
        )

    def _select_ab_stage_plan(self) -> None:
        stage_one_regions = make_smem_layouts(
            self.mma_instruction,
            self.mma_tiler_mnk,
            1,
            (self.a_major_mode, self.b_major_mode),
            self.architecture,
        )
        independent_sfb_region = make_smem_layouts(
            self.sfb_mma_instruction,
            self.mma_tiler_sfb,
            1,
            (self.a_major_mode, self.b_major_mode),
            self.architecture,
        )[3]
        if (
            independent_sfb_region.shape != stage_one_regions[3].shape
            or independent_sfb_region.stride != stage_one_regions[3].stride
            or independent_sfb_region.nbytes != stage_one_regions[3].nbytes
        ):
            raise ValueError(
                "The Rubin independent SFB plan does not match the primary MMA SFB operand."
            )

        def packed_bytes(region, dtype) -> int:
            return (region.cosize * int(dtype.width) + 7) // 8

        # Native mixed FP4 halves its SMEM region, so the budget can select more AB stages.
        # TMA completion still counts packed source bytes, independent of the SMEM allocation type.
        self.ab_stage_payload_bytes = sum(region.nbytes for region in stage_one_regions)
        self.ab_stage_tma_bytes = (
            packed_bytes(stage_one_regions[0], self.a_dtype)
            + packed_bytes(stage_one_regions[1], self.b_dtype)
            + stage_one_regions[2].nbytes
            + stage_one_regions[3].nbytes
        )
        mbarrier_bytes = int(cutlass.Int64.width) // 8
        ab_stage_cost_bytes = self.ab_stage_payload_bytes + 2 * mbarrier_bytes
        plan_tail_bytes = (2 * self.num_accumulator_pipeline_stages + 2) * mbarrier_bytes
        self.num_ab_pipeline_stages = (
            self.mainloop_smem_budget_bytes - plan_tail_bytes
        ) // ab_stage_cost_bytes
        if self.num_ab_pipeline_stages < 1:
            raise ValueError(
                f"One AB stage needs {ab_stage_cost_bytes + plan_tail_bytes} bytes, exceeding the "
                f"{self.mainloop_smem_budget_bytes}-byte mainloop budget."
            )
        (self.a_smem_region, self.b_smem_region, self.sfa_smem_region, self.sfb_smem_region) = (
            make_smem_layouts(
                self.mma_instruction,
                self.mma_tiler_mnk,
                self.num_ab_pipeline_stages,
                (self.a_major_mode, self.b_major_mode),
                self.architecture,
            )
        )
        self.selected_smem_bytes = sum(
            region.nbytes
            for region in (
                self.a_smem_region,
                self.b_smem_region,
                self.sfa_smem_region,
                self.sfb_smem_region,
            )
        )

    def make_tiled_mma(self) -> cute.TiledMma:
        """Create a context-local SM107 block-scaled MMA object."""
        cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        return sm107_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cta_group,
            self.mma_instruction_mnk,
        )

    def b_slab_supported(self) -> bool:
        """Whether this configuration can use right-sized token loads (``b_slab_loads``)."""
        cta_rows = self.mma_tiler_mnk[1] // self.mma_cta_count
        return (
            self.use_2cta_instrs
            and self.b_major_mode == OperandMajorMode.K
            and self.mma_tile_k * self.b_smem_alloc_dtype.width == 1024
            and self.b_smem_alloc_dtype is self.b_dtype
            and cta_rows % self.b_slab_rows == 0
            and cta_rows // self.b_slab_rows > 1
            and self.cluster_shape_mn[1] == 1
            and self.resolved_fallback_cluster_shape_mn[1] == 1
            and self.num_mcast_ctas_b in (1, 2)
        )

    @property
    def b_slab_count(self) -> int:
        return (self.mma_tiler_mnk[1] // self.mma_cta_count) // self.b_slab_rows

    @property
    def b_slab_bytes(self) -> int:
        return self.b_slab_rows * self.mma_tile_k * self.b_dtype.width // 8

    def materialize_codegen_members(self) -> None:
        """Materialize IR-backed Rubin MMA and layout objects."""
        common_mma_arguments = (
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
        )
        self.tiled_mma = self.make_tiled_mma()
        self.tiled_mma_sfb = sm107_utils.make_blockscaled_trivial_tiled_mma(
            *common_mma_arguments, tcgen05.CtaGroup.ONE, self.sfb_instruction_shape_mnk
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (self.tiled_mma.thr_id.shape,)
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (self.tiled_mma_sfb.thr_id.shape,)
        )
        self.fallback_cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.resolved_fallback_cluster_shape_mn, 1)),
            (self.tiled_mma.thr_id.shape,),
        )
        self.fallback_cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.resolved_fallback_cluster_shape_mn, 1)),
            (self.tiled_mma_sfb.thr_id.shape,),
        )
        if self.cluster_layout_vmnk.shape != self.cluster_layout_shape_vmnk:
            raise ValueError(
                f"Main cluster layout mismatch: Python {self.cluster_layout_shape_vmnk}, "
                f"CuTe {self.cluster_layout_vmnk.shape}."
            )
        if self.cluster_layout_sfb_vmnk.shape != self.cluster_layout_sfb_shape_vmnk:
            raise ValueError(
                f"SFB cluster layout mismatch: Python {self.cluster_layout_sfb_shape_vmnk}, "
                f"CuTe {self.cluster_layout_sfb_vmnk.shape}."
            )
        if self.fallback_cluster_layout_vmnk.shape != self.fallback_cluster_layout_shape_vmnk:
            raise ValueError(
                f"Fallback cluster layout mismatch: Python {self.fallback_cluster_layout_shape_vmnk}, "
                f"CuTe {self.fallback_cluster_layout_vmnk.shape}."
            )
        if (
            self.fallback_cluster_layout_sfb_vmnk.shape
            != self.fallback_cluster_layout_sfb_shape_vmnk
        ):
            raise ValueError(
                f"Fallback SFB cluster layout mismatch: Python {self.fallback_cluster_layout_sfb_shape_vmnk}, "
                f"CuTe {self.fallback_cluster_layout_sfb_vmnk.shape}."
            )

        self.a_smem_composed_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler_mnk, self.a_smem_alloc_dtype, self.num_ab_pipeline_stages
        )
        self.b_smem_composed_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler_mnk, self.b_smem_alloc_dtype, self.num_ab_pipeline_stages
        )
        self.a_smem_layout_staged = self.a_smem_composed_layout_staged.outer
        if self.b_slab_loads:
            # Slab s = stage * b_slab_count + j covers rows [32 j, 32 j + 32) of B stage ``stage``: K-major SW128 rows
            # are 128 contiguous bytes, so the slab view is the same SMEM image as the MMA's B stage layout.
            self.b_slab_smem_composed_layout = sm100_utils.make_smem_layout(
                OperandMajorMode.K,
                (self.b_slab_rows, self.mma_tile_k),
                self.b_smem_alloc_dtype,
                self.b_slab_count * self.num_ab_pipeline_stages,
            )
            self.b_slab_smem_layout = self.b_slab_smem_composed_layout.outer
        self.b_smem_layout_staged = self.b_smem_composed_layout_staged.outer
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, self.mma_tiler_mnk, self.sf_vec_size, self.num_ab_pipeline_stages
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma, self.mma_tiler_mnk, self.sf_vec_size, self.num_ab_pipeline_stages
        )
        for tensor_name, materialized_layout, planned_region in (
            ("A", self.a_smem_layout_staged, self.a_smem_region),
            ("B", self.b_smem_layout_staged, self.b_smem_region),
            ("SFA", self.sfa_smem_layout_staged, self.sfa_smem_region),
            ("SFB", self.sfb_smem_layout_staged, self.sfb_smem_region),
        ):
            if (
                materialized_layout.shape != planned_region.shape
                or not strides_equal_ignoring_singletons(
                    planned_region.shape, materialized_layout.stride, planned_region.stride
                )
            ):
                raise ValueError(
                    f"{tensor_name} SMEM plan mismatch: Python "
                    f"{planned_region.shape}:{planned_region.stride}, CuTe "
                    f"{materialized_layout.shape}:{materialized_layout.stride}."
                )

    def prepare_tma_load_params(
        self,
        *,
        fc1_a: cute.Tensor,
        fc1_b: cute.Tensor,
        fc1_sfa: cute.Tensor,
        fc1_sfb: cute.Tensor,
        fc2_a: cute.Tensor,
        fc2_b: cute.Tensor,
        fc2_sfa: cute.Tensor,
        fc2_sfb: cute.Tensor,
    ) -> Tuple:
        """Return TMA tensor/atom pairs ordered for run_tma_a then run_tma_b."""
        a_stage_layout = cute.slice_(self.a_smem_composed_layout_staged, (None, None, None, 0))
        b_stage_layout = cute.slice_(self.b_smem_composed_layout_staged, (None, None, None, 0))
        sfa_stage_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        sfb_stage_layout = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))

        a_operation = sm100_utils.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, self.tiled_mma.thr_id
        )
        b_operation = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, self.tiled_mma.thr_id
        )
        sfa_operation = sm100_utils.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, self.tiled_mma.thr_id
        )
        sfb_operation = sm100_utils.cluster_shape_to_tma_atom_SFB(
            self.cluster_shape_mn, self.tiled_mma.thr_id
        )
        a_internal_type = (
            self.a_smem_alloc_dtype if self.a_smem_alloc_dtype is not self.a_dtype else None
        )
        b_internal_type = (
            self.b_smem_alloc_dtype if self.b_smem_alloc_dtype is not self.b_dtype else None
        )

        def make_tma_maybe_pair(
            make_atom,
            operation,
            gmem_tensor,
            smem_layout,
            mma_tiler,
            tiled_mma,
            preferred_cluster_layout,
            fallback_cluster_layout,
            internal_type,
        ) -> Tuple[cute.Tensor, TmaAtomOrPair]:
            preferred_atom, preferred_tensor = make_atom(
                operation,
                gmem_tensor,
                smem_layout,
                mma_tiler,
                tiled_mma,
                preferred_cluster_layout.shape,
                internal_type=internal_type,
            )
            if self.is_mixed_cga:
                fallback_atom, _ = make_atom(
                    operation,
                    gmem_tensor,
                    smem_layout,
                    mma_tiler,
                    tiled_mma,
                    fallback_cluster_layout.shape,
                    internal_type=internal_type,
                )
                return preferred_tensor, (preferred_atom, fallback_atom)
            return preferred_tensor, preferred_atom

        fc1_a_atom, fc1_a_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            a_operation,
            fc1_a,
            a_stage_layout,
            self.mma_tiler_mnk,
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=a_internal_type,
        )
        fc1_b_tensor, fc1_b_atom_or_pair = make_tma_maybe_pair(
            cute.nvgpu.make_tiled_tma_atom_B,
            b_operation,
            fc1_b,
            b_stage_layout,
            self.mma_tiler_mnk,
            self.tiled_mma,
            self.cluster_layout_vmnk,
            self.fallback_cluster_layout_vmnk,
            b_internal_type,
        )
        fc1_sfa_atom, fc1_sfa_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            sfa_operation,
            fc1_sfa,
            sfa_stage_layout,
            self.mma_tiler_mnk,
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Uint16,
        )
        fc1_sfb_tensor, fc1_sfb_atom_or_pair = make_tma_maybe_pair(
            cute.nvgpu.make_tiled_tma_atom_B,
            sfb_operation,
            fc1_sfb,
            sfb_stage_layout,
            self.mma_tiler_sfb,
            self.tiled_mma_sfb,
            self.cluster_layout_sfb_vmnk,
            self.fallback_cluster_layout_sfb_vmnk,
            cutlass.Uint16,
        )
        fc2_a_atom, fc2_a_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            a_operation,
            fc2_a,
            a_stage_layout,
            self.mma_tiler_mnk,
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=a_internal_type,
        )
        fc2_b_tensor, fc2_b_atom_or_pair = make_tma_maybe_pair(
            cute.nvgpu.make_tiled_tma_atom_B,
            b_operation,
            fc2_b,
            b_stage_layout,
            self.mma_tiler_mnk,
            self.tiled_mma,
            self.cluster_layout_vmnk,
            self.fallback_cluster_layout_vmnk,
            b_internal_type,
        )
        fc2_sfa_atom, fc2_sfa_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            sfa_operation,
            fc2_sfa,
            sfa_stage_layout,
            self.mma_tiler_mnk,
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Uint16,
        )
        fc2_sfb_tensor, fc2_sfb_atom_or_pair = make_tma_maybe_pair(
            cute.nvgpu.make_tiled_tma_atom_B,
            sfb_operation,
            fc2_sfb,
            sfb_stage_layout,
            self.mma_tiler_sfb,
            self.tiled_mma_sfb,
            self.cluster_layout_sfb_vmnk,
            self.fallback_cluster_layout_sfb_vmnk,
            cutlass.Uint16,
        )
        return (
            fc1_a_tensor,
            fc1_a_atom,
            fc1_sfa_tensor,
            fc1_sfa_atom,
            fc2_a_tensor,
            fc2_a_atom,
            fc2_sfa_tensor,
            fc2_sfa_atom,
            fc1_b_tensor,
            fc1_b_atom_or_pair,
            fc1_sfb_tensor,
            fc1_sfb_atom_or_pair,
            fc2_b_tensor,
            fc2_b_atom_or_pair,
            fc2_sfb_tensor,
            fc2_sfb_atom_or_pair,
        )

    def prepare_b_slab_tma_params(self, *, fc1_b: cute.Tensor, fc2_b: cute.Tensor) -> Tuple:
        """Return (fc1 tensor, fc1 atom, fc2 tensor, fc2 atom) of the 32-row token slab loads, or four Nones."""
        if not self.b_slab_loads:
            return (None, None, None, None)
        b_operation = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, self.tiled_mma.thr_id
        )
        b_internal_type = (
            self.b_smem_alloc_dtype if self.b_smem_alloc_dtype is not self.b_dtype else None
        )
        slab_tiler = (self.b_slab_rows, self.mma_tile_k)
        fc1_atom, fc1_tensor = cpasync.make_tiled_tma_atom(
            b_operation,
            fc1_b,
            self.b_slab_smem_composed_layout,
            slab_tiler,
            internal_type=b_internal_type,
        )
        fc2_atom, fc2_tensor = cpasync.make_tiled_tma_atom(
            b_operation,
            fc2_b,
            self.b_slab_smem_composed_layout,
            slab_tiler,
            internal_type=b_internal_type,
        )
        return (fc1_tensor, fc1_atom, fc2_tensor, fc2_atom)

    def _b_slab_prepare(self, slab_atom, slab_tensor, work_tile, kernel_extension):
        """Per-tile slab views: (gmem slices per slab, smem slabs, live slab count, skipped bytes)."""
        real_slab, _ = kernel_extension.get_gmem_tensor("b", slab_tensor, work_tile)
        rows_per_cta = ((work_tile.valid_tokens_in_cta_tile + Int32(15)) & Int32(-16)) >> Int32(
            self.mma_cta_count - 1
        )
        # Leader rows [0, rows_per_cta), nonleader rows [rows_per_cta, 2 rows_per_cta) of the token tile, the rows
        # the stock nonleader shift (compute_non_leader_cta_load_shift) puts at its SMEM row 0.
        row_base = work_tile.tile_n_idx * Int32(self.mma_tiler_mnk[1]) + (
            Int32(self.mma_cta_index) * rows_per_cta
        )
        gmem_slices = []
        smem_slabs = None
        for j in range(self.b_slab_count):
            view = cute.domain_offset((row_base + Int32(j * self.b_slab_rows), 0, 0), real_slab)
            global_slab = cute.local_tile(
                view, (self.b_slab_rows, self.mma_tile_k), (None, None, None)
            )
            smem_part, gmem_part = cpasync.tma_partition(
                slab_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(self.b_slab_smem_tensor, 0, 2),
                cute.group_modes(global_slab, 0, 2),
            )
            smem_slabs = smem_part
            gmem_slices.append(gmem_part[(None, 0, None, 0)])
        live_slabs = (rows_per_cta + Int32(self.b_slab_rows - 1)) // Int32(self.b_slab_rows)
        skipped_bytes = (Int32(self.b_slab_count) - live_slabs) * Int32(
            self.b_slab_bytes * self.mma_cta_count
        )
        return gmem_slices, smem_slabs, live_slabs, skipped_bytes

    @cute.jit
    def _b_slab_issue(
        self,
        slab_exec_atom,
        gmem_slices,
        smem_slabs,
        live_slabs,
        skipped_bytes,
        k_tile_idx,
        stage_index,
        tma_barrier,
        b_multicast_mask,
    ):
        """Issue this CTA's live slabs of one k-block and complete the skipped bytes on the pair leader."""
        issue_all = Boolean(self.num_mcast_ctas_b == 1)
        if cutlass.const_expr(self.is_mixed_cga):
            issue_all = self.is_fallback_cluster
        owner = self.main_vmnk_coord[1] % Int32(self.num_mcast_ctas_b)
        slab_issue_atom = bind_executable_tma_load_fields(
            slab_exec_atom,
            tma_bar_ptr=tma_barrier,
            tma_desc_ptr=None,
            mcast_mask=b_multicast_mask,
        )
        for j in cutlass.range_constexpr(self.b_slab_count):
            if Int32(j) < live_slabs:
                mine = issue_all
                if Int32(j % self.num_mcast_ctas_b) == owner:
                    mine = Boolean(True)
                if mine:
                    cute.copy(
                        slab_issue_atom,
                        gmem_slices[j][(None, k_tile_idx)],
                        smem_slabs[(None, stage_index * Int32(self.b_slab_count) + Int32(j))],
                    )
        if self.is_leader_cta:
            with cute.arch.elect_one():
                mbarrier_complete_tx_local(Int32(tma_barrier.toint()), skipped_bytes)

    @cute.jit
    def assign_device_members(
        self,
        smem_workspace: SmemWorkspace,
        smem_base: cute.Pointer,
        cta_coord_in_cluster: cute.Coord,
        is_fallback_cluster: Boolean,
        hidden_size,
        intermediate_gateup_size,
    ) -> None:
        """Root device-side Rubin SMEM tensors and CTA coordinates."""
        self.a_smem_tensor = smem_workspace.tensor(self.a_smem_tensor_region, smem_base)
        self.b_smem_tensor = smem_workspace.tensor(self.b_smem_tensor_region, smem_base)
        self.sfa_smem_tensor = smem_workspace.tensor(self.sfa_smem_tensor_region, smem_base)
        self.sfb_smem_tensor = smem_workspace.tensor(self.sfb_smem_tensor_region, smem_base)
        if cutlass.const_expr(self.b_slab_loads):
            self.b_slab_smem_tensor = cute.make_tensor(
                smem_workspace.ptr(self.b_smem_tensor_region, smem_base), self.b_slab_smem_layout
            )
        self.cta_coord_in_cluster = cta_coord_in_cluster
        self.is_fallback_cluster = is_fallback_cluster
        self.is_preferred_cluster = is_fallback_cluster == Boolean(False)
        self.mma_cta_index = cta_coord_in_cluster[0] % self.mma_cta_count
        self.is_leader_cta = self.mma_cta_index == 0
        self.main_vmnk_coord = (
            self.mma_cta_index,
            cta_coord_in_cluster[0] // self.mma_cta_count,
            cta_coord_in_cluster[1],
            cta_coord_in_cluster[2],
        )
        bound_hidden_size = self.hidden_size if isinstance(self.hidden_size, int) else hidden_size
        bound_intermediate_gateup_size = (
            self.intermediate_gateup_size
            if isinstance(self.intermediate_gateup_size, int)
            else intermediate_gateup_size
        )
        self.fc1_k_tile_count = ceil_div(bound_hidden_size, self.mma_tile_k)
        self.fc2_k_tile_count = ceil_div(bound_intermediate_gateup_size // 2, self.mma_tile_k)
        self.sfb_vmnk_coord = (
            0,
            cta_coord_in_cluster[0],
            cta_coord_in_cluster[1],
            cta_coord_in_cluster[2],
        )

    @cute.jit
    def create_ab_pipeline(
        self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer
    ) -> pipeline.PipelineAsync:
        """Create the shared two-producer TMA-to-UMMA pipeline."""
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 2)
        return PipelineTmaUmmaMixedCga.create(
            barrier_storage=smem_workspace.ptr(self.ab_pipeline_mbarriers_region, smem_base),
            num_stages=self.num_ab_pipeline_stages,
            producer_group=producer_group,
            num_mma_consumer_warps=1,
            tx_count=self.num_tma_load_bytes // 2,
            preferred_cta_layout_vmnk=self.cluster_layout_vmnk,
            fallback_cta_layout_vmnk=self.fallback_cluster_layout_vmnk,
            cta_coord_vmnk=self.main_vmnk_coord,
            is_fallback_cluster=self.is_fallback_cluster,
            mcast_mode_mn=(1, 1),
            defer_sync=True,
        )

    @cute.jit
    def create_acc_pipeline(self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer):
        """Create the UMMA-to-epilogue accumulator pipeline."""
        producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        consumer_thread_count = (
            self.num_accumulator_consumer_warps_per_cta * 32 * self.mma_cta_count
        )
        consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_thread_count)
        return pipeline.PipelineUmmaAsync.create(
            barrier_storage=smem_workspace.ptr(self.acc_pipeline_mbarriers_region, smem_base),
            num_stages=self.num_accumulator_pipeline_stages,
            producer_group=producer_group,
            consumer_group=consumer_group,
            cta_layout_vmnk=self.cluster_layout_vmnk,
            defer_sync=True,
        )

    @cute.jit
    def create_tmem_allocator(
        self, smem_workspace: SmemWorkspace, smem_base: cute.Pointer, *, allocator_warp_id: int
    ):
        """Bind the SM107 TMEM allocator to finalized SMEM regions."""
        allocation_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_allocation_barrier_id,
            num_threads=32 * (1 + self.num_accumulator_consumer_warps_per_cta),
        )
        return utils.TmemAllocator(
            smem_workspace.ptr(self.tmem_holding_buffer_region, smem_base),
            barrier_for_retrieve=allocation_barrier,
            allocator_warp_id=allocator_warp_id,
            is_two_cta=self.use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=smem_workspace.ptr(
                self.tmem_deallocation_mbarrier_region, smem_base
            ),
            arch=self.architecture,
        )

    def _s2t_copy_and_partition(self, smem_tensor: cute.Tensor, tmem_tensor: cute.Tensor):
        compact_smem_tensor = cute.filter_zeros(smem_tensor)
        compact_tmem_tensor = cute.filter_zeros(tmem_tensor)
        cta_group = tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        copy_atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(cta_group), self.sf_dtype)
        tiled_copy = tcgen05.make_s2t_copy(copy_atom, compact_tmem_tensor)
        thread_copy = tiled_copy.get_slice(0)

        mn_mode = cute.get(compact_smem_tensor.layout, mode=[0, 0])
        mn_mode = cute.append(mn_mode, cute.make_layout((4,), stride=(0,)))
        broadcast_layout = cute.append(
            cute.group_modes(mn_mode, 0), cute.get(compact_smem_tensor.layout, mode=[0, 1])
        )
        broadcast_layout = cute.append(
            cute.group_modes(broadcast_layout, 0), cute.get(compact_smem_tensor.layout, mode=[1])
        )
        broadcast_layout = cute.append(
            broadcast_layout, cute.get(compact_smem_tensor.layout, mode=[2])
        )
        broadcast_layout = cute.append(
            broadcast_layout, cute.get(compact_smem_tensor.layout, mode=[3])
        )
        broadcast_smem_tensor = cute.make_tensor(compact_smem_tensor.iterator, broadcast_layout)

        partitioned_smem = thread_copy.partition_S(broadcast_smem_tensor)
        partitioned_smem = tcgen05.get_s2t_smem_desc_tensor(tiled_copy, partitioned_smem)
        partitioned_tmem = thread_copy.partition_D(compact_tmem_tensor)
        return tiled_copy, partitioned_smem, partitioned_tmem

    @cute.jit
    def run_tma_a(
        self,
        *,
        fc1_tma_a_tensor: cute.Tensor,
        fc1_tma_a_atom: cute.CopyAtom,
        fc1_tma_sfa_tensor: cute.Tensor,
        fc1_tma_sfa_atom: cute.CopyAtom,
        fc2_tma_a_tensor: cute.Tensor,
        fc2_tma_a_atom: cute.CopyAtom,
        fc2_tma_sfa_tensor: cute.Tensor,
        fc2_tma_sfa_atom: cute.CopyAtom,
        ab_pipeline: pipeline.PipelineAsync,
        ab_pipeline_state: pipeline.PipelineState,
        sched_consumer: SchedulerConsumer,
        kernel_extension: BlockScaledSwapAbFc12Extension,
        stamps: Optional[KernelStamps] = None,
    ) -> None:
        """Run the TMA-A warp that loads weights and their scale factors."""
        multicast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.use_2cta_instrs):
            multicast_mask = tma_multicast_mask(
                self.cluster_shape_mn,
                None,
                self.cta_coord_in_cluster,
                None,
                self.use_2cta_instrs,
                "a",
            )

        a_cta_layout = cute.make_layout(
            cute.slice_(self.cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        sfa_cta_layout = a_cta_layout
        thread_mma = self.tiled_mma.get_slice(self.mma_cta_index)

        stamp_empty_wait = Int64(0)
        stamp_sched_wait = Int64(0)
        work_tile = sched_consumer.consume_work()
        while work_tile.is_valid_tile:
            is_fc1 = work_tile.phase == Int32(BlockPhase.Linear1)
            if is_fc1:
                iket.range_push("tma_weight_fc1")
                k_tile_count = self.fc1_k_tile_count
                real_a, a_descriptor_ptr = kernel_extension.get_gmem_tensor(
                    "a", fc1_tma_a_tensor, work_tile
                )
                real_sfa, sfa_descriptor_ptr = kernel_extension.get_gmem_tensor(
                    "sfa", fc1_tma_sfa_tensor, work_tile
                )

                global_a = cute.local_tile(
                    real_a, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
                )
                global_sfa = cute.local_tile(
                    real_sfa, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
                )
                partitioned_global_a = thread_mma.partition_A(global_a)
                partitioned_global_sfa = thread_mma.partition_A(global_sfa)

                partitioned_smem_a, partitioned_global_a = cpasync.tma_partition(
                    fc1_tma_a_atom,
                    self.main_vmnk_coord[2],
                    a_cta_layout,
                    cute.group_modes(self.a_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_a, 0, 3),
                )
                partitioned_smem_sfa, partitioned_global_sfa = cpasync.tma_partition(
                    fc1_tma_sfa_atom,
                    self.main_vmnk_coord[2],
                    sfa_cta_layout,
                    cute.group_modes(self.sfa_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_sfa, 0, 3),
                )
                partitioned_smem_sfa = cute.filter_zeros(partitioned_smem_sfa)
                partitioned_global_sfa = cute.filter_zeros(partitioned_global_sfa)

                # The weight-row tile inside its die-major half (== tile_m_idx unless the weights are split).
                mma_tile_m = kernel_extension.local_tile_m(work_tile) // self.mma_cta_count
                global_a_slice = partitioned_global_a[(None, mma_tile_m, None, 0)]
                global_sfa_slice = partitioned_global_sfa[(None, mma_tile_m, None, 0)]

                empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                    if cutlass.const_expr(stamps is not None):
                        stamp_t0 = read_clock64()
                        ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                        stamp_empty_wait = stamp_empty_wait + (read_clock64() - stamp_t0)
                    else:
                        ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                    tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                    stage_index = ab_pipeline_state.index
                    ab_pipeline_state.advance()
                    if cutlass.const_expr(not self.early_issue_producer):
                        if k_tile_idx + 1 < k_tile_count:
                            empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                    cute.copy(
                        fc1_tma_a_atom,
                        global_a_slice[(None, k_tile_idx)],
                        partitioned_smem_a[(None, stage_index)],
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=a_descriptor_ptr,
                        mcast_mask=multicast_mask,
                    )
                    if cutlass.const_expr(self.l2_prefetch_distance > 0):
                        if k_tile_idx + Int32(self.l2_prefetch_distance) < k_tile_count:
                            cute.prefetch(
                                fc1_tma_a_atom,
                                global_a_slice[(None, k_tile_idx + self.l2_prefetch_distance)],
                            )
                    cute.copy(
                        fc1_tma_sfa_atom,
                        global_sfa_slice[(None, k_tile_idx)],
                        partitioned_smem_sfa[(None, stage_index)],
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=sfa_descriptor_ptr,
                        mcast_mask=multicast_mask,
                    )
                    if cutlass.const_expr(self.early_issue_producer):
                        # Issue this stage's loads before peeking at the next empty slot: the peek can suspend
                        # until the next slot frees (one k-block later), which would hold back the current load.
                        if k_tile_idx + 1 < k_tile_count:
                            empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
            else:
                iket.range_push("tma_weight_fc2")
                k_tile_count = self.fc2_k_tile_count
                real_a, a_descriptor_ptr = kernel_extension.get_gmem_tensor(
                    "a", fc2_tma_a_tensor, work_tile
                )
                real_sfa, sfa_descriptor_ptr = kernel_extension.get_gmem_tensor(
                    "sfa", fc2_tma_sfa_tensor, work_tile
                )

                global_a = cute.local_tile(
                    real_a, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
                )
                global_sfa = cute.local_tile(
                    real_sfa, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
                )
                partitioned_global_a = thread_mma.partition_A(global_a)
                partitioned_global_sfa = thread_mma.partition_A(global_sfa)

                partitioned_smem_a, partitioned_global_a = cpasync.tma_partition(
                    fc2_tma_a_atom,
                    self.main_vmnk_coord[2],
                    a_cta_layout,
                    cute.group_modes(self.a_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_a, 0, 3),
                )
                partitioned_smem_sfa, partitioned_global_sfa = cpasync.tma_partition(
                    fc2_tma_sfa_atom,
                    self.main_vmnk_coord[2],
                    sfa_cta_layout,
                    cute.group_modes(self.sfa_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_sfa, 0, 3),
                )
                partitioned_smem_sfa = cute.filter_zeros(partitioned_smem_sfa)
                partitioned_global_sfa = cute.filter_zeros(partitioned_global_sfa)

                # The weight-row tile inside its die-major half (== tile_m_idx unless the weights are split).
                mma_tile_m = kernel_extension.local_tile_m(work_tile) // self.mma_cta_count
                global_a_slice = partitioned_global_a[(None, mma_tile_m, None, 0)]
                global_sfa_slice = partitioned_global_sfa[(None, mma_tile_m, None, 0)]

                empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                    if cutlass.const_expr(stamps is not None):
                        stamp_t0 = read_clock64()
                        ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                        stamp_empty_wait = stamp_empty_wait + (read_clock64() - stamp_t0)
                    else:
                        ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                    tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                    stage_index = ab_pipeline_state.index
                    ab_pipeline_state.advance()
                    if cutlass.const_expr(not self.early_issue_producer):
                        if k_tile_idx + 1 < k_tile_count:
                            empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                    cute.copy(
                        fc2_tma_a_atom,
                        global_a_slice[(None, k_tile_idx)],
                        partitioned_smem_a[(None, stage_index)],
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=a_descriptor_ptr,
                        mcast_mask=multicast_mask,
                    )
                    if cutlass.const_expr(self.l2_prefetch_distance > 0):
                        if k_tile_idx + Int32(self.l2_prefetch_distance) < k_tile_count:
                            cute.prefetch(
                                fc2_tma_a_atom,
                                global_a_slice[(None, k_tile_idx + self.l2_prefetch_distance)],
                            )
                    cute.copy(
                        fc2_tma_sfa_atom,
                        global_sfa_slice[(None, k_tile_idx)],
                        partitioned_smem_sfa[(None, stage_index)],
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=sfa_descriptor_ptr,
                        mcast_mask=multicast_mask,
                    )
                    if cutlass.const_expr(self.early_issue_producer):
                        # Issue this stage's loads before peeking at the next empty slot: the peek can suspend
                        # until the next slot frees (one k-block later), which would hold back the current load.
                        if k_tile_idx + 1 < k_tile_count:
                            empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)

            iket.range_pop()
            if cutlass.const_expr(stamps is not None):
                stamp_t6 = read_clock64()
                work_tile = sched_consumer.consume_work()
                stamp_sched_wait = stamp_sched_wait + (read_clock64() - stamp_t6)
            else:
                work_tile = sched_consumer.consume_work()

        ab_pipeline.producer_tail(ab_pipeline_state)
        if cutlass.const_expr(stamps is not None):
            stamps.mark(MegaMoeStampSlot.tma_a_end_gt)
            stamps.store(MegaMoeStampSlot.tma_a_empty_wait_cyc, stamp_empty_wait)
            stamps.store(MegaMoeStampSlot.tma_a_sched_cyc, stamp_sched_wait)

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
        stamps: Optional[KernelStamps] = None,
        trace: Optional[TileTrace] = None,
        fc1_tma_b_slab_tensor: Optional[cute.Tensor] = None,
        fc1_tma_b_slab_atom: Optional[cute.CopyAtom] = None,
        fc2_tma_b_slab_tensor: Optional[cute.Tensor] = None,
        fc2_tma_b_slab_atom: Optional[cute.CopyAtom] = None,
    ) -> None:
        """Run the TMA-B warp that loads token data and scale factors."""
        use_b_slabs = self.b_slab_loads and fc1_tma_b_slab_atom is not None
        if cutlass.const_expr(use_b_slabs):
            fc1_b_slab_exec_atom = make_executable_tma_atom_or_pair(fc1_tma_b_slab_atom)
            fc2_b_slab_exec_atom = make_executable_tma_atom_or_pair(fc2_tma_b_slab_atom)
        fc1_tma_b_partition_atom = fc1_tma_b_atom_or_pair
        fc1_tma_sfb_partition_atom = fc1_tma_sfb_atom_or_pair
        fc2_tma_b_partition_atom = fc2_tma_b_atom_or_pair
        fc2_tma_sfb_partition_atom = fc2_tma_sfb_atom_or_pair
        if cutlass.const_expr(isinstance(fc1_tma_b_atom_or_pair, tuple)):
            fc1_tma_b_partition_atom = fc1_tma_b_atom_or_pair[0]
            fc1_tma_sfb_partition_atom = fc1_tma_sfb_atom_or_pair[0]
            fc2_tma_b_partition_atom = fc2_tma_b_atom_or_pair[0]
            fc2_tma_sfb_partition_atom = fc2_tma_sfb_atom_or_pair[0]

        fc1_tma_b_exec_atom = select_tma_atom_for_cluster(
            make_executable_tma_atom_or_pair(fc1_tma_b_atom_or_pair), self.is_fallback_cluster
        )
        fc1_tma_sfb_exec_atom = select_tma_atom_for_cluster(
            make_executable_tma_atom_or_pair(fc1_tma_sfb_atom_or_pair), self.is_fallback_cluster
        )
        fc2_tma_b_exec_atom = select_tma_atom_for_cluster(
            make_executable_tma_atom_or_pair(fc2_tma_b_atom_or_pair), self.is_fallback_cluster
        )
        fc2_tma_sfb_exec_atom = select_tma_atom_for_cluster(
            make_executable_tma_atom_or_pair(fc2_tma_sfb_atom_or_pair), self.is_fallback_cluster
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

        stamp_empty_wait = Int64(0)
        stamp_input_wait = Int64(0)
        stamp_dep_wait = Int64(0)
        stamp_first_input = Boolean(True)
        stamp_fc2_first = Boolean(True)
        stamp_fc2_max = Int64(0)
        stamp_fc2_late = Int64(0)
        stamp_fc2_late_wait = Int64(0)
        stamp_fc2_peek = Int64(0)
        stamp_lw_start = Int64(0)
        stamp_lw_value = Int64(0)
        stamp_lw_slot = Int64(0)
        stamp_lw_expert = Int64(0)
        stamp_lw_tile_m = Int64(0)
        stamp_lw2_start = Int64(0)
        stamp_lw2 = Int64(0)
        trace_row = Int32(1)
        work_tile = sched_consumer.consume_work()
        while work_tile.is_valid_tile:
            is_fc1 = work_tile.phase == Int32(BlockPhase.Linear1)
            if is_fc1:
                iket.range_push("tma_token_fc1")
                iket.range_push("tma_token_fc1_wait")
                if cutlass.const_expr(stamps is not None):
                    stamp_t1 = read_clock64()
                    kernel_extension.wait_for_input(work_tile)
                    stamp_d1 = read_clock64() - stamp_t1
                    stamp_input_wait = stamp_input_wait + stamp_d1
                    if stamp_first_input:
                        stamps.mark(MegaMoeStampSlot.tma_b_first_input_gt)
                        stamps.store(MegaMoeStampSlot.tma_b_fc1_first_wait_cyc, stamp_d1)
                        stamp_first_input = Boolean(False)
                else:
                    kernel_extension.wait_for_input(work_tile)
                if cutlass.const_expr(trace is not None):
                    trace.store(trace_row, TileTraceField.tma_b_ready_clk, read_clock64())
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
                if cutlass.const_expr(use_b_slabs):
                    slab_gmem, slab_smem, live_slabs, skipped_bytes = self._b_slab_prepare(
                        fc1_tma_b_slab_atom, fc1_tma_b_slab_tensor, work_tile, kernel_extension
                    )

                empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                    if cutlass.const_expr(stamps is not None):
                        stamp_t0 = read_clock64()
                        ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                        stamp_empty_wait = stamp_empty_wait + (read_clock64() - stamp_t0)
                    else:
                        ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                    tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                    stage_index = ab_pipeline_state.index
                    ab_pipeline_state.advance()
                    if cutlass.const_expr(not self.early_issue_producer):
                        if k_tile_idx + 1 < k_tile_count:
                            empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                    if cutlass.const_expr(use_b_slabs):
                        if live_slabs < Int32(self.b_slab_count):
                            self._b_slab_issue(
                                fc1_b_slab_exec_atom,
                                slab_gmem,
                                slab_smem,
                                live_slabs,
                                skipped_bytes,
                                k_tile_idx,
                                stage_index,
                                tma_barrier,
                                b_multicast_mask,
                            )
                        else:
                            fc1_full_b_atom = bind_executable_tma_load_fields(
                                fc1_tma_b_exec_atom,
                                tma_bar_ptr=tma_barrier,
                                tma_desc_ptr=b_descriptor_ptr,
                                mcast_mask=b_multicast_mask,
                            )
                            cute.copy(
                                fc1_full_b_atom,
                                global_b_slice[(None, k_tile_idx)],
                                partitioned_smem_b[(None, stage_index)],
                            )
                    else:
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
                    if cutlass.const_expr(self.l2_prefetch_distance > 0):
                        if k_tile_idx + Int32(self.l2_prefetch_distance) < k_tile_count:
                            cute.prefetch(
                                fc1_tma_b_partition_atom,
                                global_b_slice[(None, k_tile_idx + self.l2_prefetch_distance)],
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
                    if cutlass.const_expr(self.early_issue_producer):
                        # Issue this stage's loads before peeking at the next empty slot: the peek can suspend
                        # until the next slot frees (one k-block later), which would hold back the current load.
                        if k_tile_idx + 1 < k_tile_count:
                            empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
            else:
                iket.range_push("tma_token_fc2")
                counter_slot = work_tile.cumulative_token_block_count + work_tile.tile_n_idx
                counter_pointer = fc1_done_counter_pointer + counter_slot
                iket.range_push("tma_token_fc2_wait")
                stamp_t2 = Int64(0)
                stamp_g2 = Int64(0)
                stamp_v2 = Int64(0)
                if cutlass.const_expr(stamps is not None):
                    stamp_v2 = Int64(
                        cute.arch.load(counter_pointer, Int32, sem="relaxed", scope="gpu")
                    )
                    stamp_g2 = read_globaltimer()
                    stamp_t2 = read_clock64()
                spin_wait(
                    counter_pointer,
                    lambda value: value >= fc2_spin_threshold,
                    sleep_cycles=500,
                    peek_status=work_tile.peek_ready,
                )
                if cutlass.const_expr(stamps is not None):
                    stamp_d2 = read_clock64() - stamp_t2
                    stamp_dep_wait = stamp_dep_wait + stamp_d2
                    if work_tile.peek_ready:
                        stamp_fc2_peek = stamp_fc2_peek + Int64(1)
                    if stamp_d2 > stamp_fc2_max:
                        stamp_lw2 = stamp_fc2_max
                        stamp_lw2_start = stamp_lw_start
                        stamp_fc2_max = stamp_d2
                        stamp_lw_start = stamp_g2
                        stamp_lw_value = stamp_v2
                        stamp_lw_slot = Int64(counter_slot)
                        stamp_lw_expert = Int64(work_tile.expert_idx)
                        stamp_lw_tile_m = Int64(work_tile.tile_m_idx)
                    elif stamp_d2 > stamp_lw2:
                        stamp_lw2 = stamp_d2
                        stamp_lw2_start = stamp_g2
                    if stamp_d2 > Int64(2000):
                        stamp_fc2_late = stamp_fc2_late + Int64(1)
                        stamp_fc2_late_wait = stamp_fc2_late_wait + stamp_d2
                    if stamp_fc2_first:
                        stamps.store(MegaMoeStampSlot.tma_b_fc2_first_wait_cyc, stamp_d2)
                        stamp_fc2_first = Boolean(False)
                if cutlass.const_expr(trace is not None):
                    trace.store(trace_row, TileTraceField.tma_b_ready_clk, read_clock64())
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
                if cutlass.const_expr(use_b_slabs):
                    slab_gmem, slab_smem, live_slabs, skipped_bytes = self._b_slab_prepare(
                        fc2_tma_b_slab_atom, fc2_tma_b_slab_tensor, work_tile, kernel_extension
                    )

                empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                    if cutlass.const_expr(stamps is not None):
                        stamp_t0 = read_clock64()
                        ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                        stamp_empty_wait = stamp_empty_wait + (read_clock64() - stamp_t0)
                    else:
                        ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                    tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                    stage_index = ab_pipeline_state.index
                    ab_pipeline_state.advance()
                    if cutlass.const_expr(not self.early_issue_producer):
                        if k_tile_idx + 1 < k_tile_count:
                            empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                    if cutlass.const_expr(use_b_slabs):
                        if live_slabs < Int32(self.b_slab_count):
                            self._b_slab_issue(
                                fc2_b_slab_exec_atom,
                                slab_gmem,
                                slab_smem,
                                live_slabs,
                                skipped_bytes,
                                k_tile_idx,
                                stage_index,
                                tma_barrier,
                                b_multicast_mask,
                            )
                        else:
                            fc2_full_b_atom = bind_executable_tma_load_fields(
                                fc2_tma_b_exec_atom,
                                tma_bar_ptr=tma_barrier,
                                tma_desc_ptr=b_descriptor_ptr,
                                mcast_mask=b_multicast_mask,
                            )
                            cute.copy(
                                fc2_full_b_atom,
                                global_b_slice[(None, k_tile_idx)],
                                partitioned_smem_b[(None, stage_index)],
                            )
                    else:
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
                    if cutlass.const_expr(self.l2_prefetch_distance > 0):
                        if k_tile_idx + Int32(self.l2_prefetch_distance) < k_tile_count:
                            cute.prefetch(
                                fc2_tma_b_partition_atom,
                                global_b_slice[(None, k_tile_idx + self.l2_prefetch_distance)],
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
                    if cutlass.const_expr(self.early_issue_producer):
                        # Issue this stage's loads before peeking at the next empty slot: the peek can suspend
                        # until the next slot frees (one k-block later), which would hold back the current load.
                        if k_tile_idx + 1 < k_tile_count:
                            empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)

            iket.range_pop()
            trace_row = trace_row + Int32(1)
            work_tile = sched_consumer.consume_work()

        ab_pipeline.producer_tail(ab_pipeline_state)
        if cutlass.const_expr(stamps is not None):
            stamps.mark(MegaMoeStampSlot.tma_b_end_gt)
            stamps.store(MegaMoeStampSlot.tma_b_empty_wait_cyc, stamp_empty_wait)
            stamps.store(MegaMoeStampSlot.tma_b_fc1_input_wait_cyc, stamp_input_wait)
            stamps.store(MegaMoeStampSlot.tma_b_fc2_dep_wait_cyc, stamp_dep_wait)
            stamps.store(MegaMoeStampSlot.tma_b_fc2_max_wait_cyc, stamp_fc2_max)
            stamps.store(MegaMoeStampSlot.tma_b_fc2_late_tiles, stamp_fc2_late)
            stamps.store(MegaMoeStampSlot.tma_b_fc2_late_wait_cyc, stamp_fc2_late_wait)
            stamps.store(MegaMoeStampSlot.tma_b_fc2_peek_ready_tiles, stamp_fc2_peek)
            stamps.store(MegaMoeStampSlot.lw_start_gt, stamp_lw_start)
            stamps.store(MegaMoeStampSlot.lw_cyc, stamp_fc2_max)
            stamps.store(MegaMoeStampSlot.lw_initial_value, stamp_lw_value)
            stamps.store(MegaMoeStampSlot.lw_counter_slot, stamp_lw_slot)
            stamps.store(MegaMoeStampSlot.lw_expert, stamp_lw_expert)
            stamps.store(MegaMoeStampSlot.lw_tile_m, stamp_lw_tile_m)
            stamps.store(MegaMoeStampSlot.lw2_start_gt, stamp_lw2_start)
            stamps.store(MegaMoeStampSlot.lw2_cyc, stamp_lw2)

    @cute.jit
    def run_mma(
        self,
        *,
        tmem_allocator,
        ab_pipeline: pipeline.PipelineAsync,
        ab_pipeline_state: pipeline.PipelineState,
        acc_pipeline: pipeline.PipelineAsync,
        sched_consumer: SchedulerConsumer,
        stamps: Optional[KernelStamps] = None,
        trace: Optional[TileTrace] = None,
    ) -> None:
        """Execute SM107 dynamic-N MMA across K tiles."""
        tiled_mma = self.make_tiled_mma()
        fragment_a = tiled_mma.make_fragment_A(self.a_smem_tensor)
        fragment_b = tiled_mma.make_fragment_B(self.b_smem_tensor)

        tmem_allocator.wait_for_alloc()
        accumulator_pointer = tmem_allocator.retrieve_ptr(self.acc_dtype)
        accumulator_layout = cute.make_layout(
            self.accumulator_shape, stride=self.accumulator_stride
        )
        accumulator_base = cute.make_tensor(accumulator_pointer, accumulator_layout)

        sfa_stage_smem_layout = cute.slice_(
            blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.mma_tiler_mnk, self.sf_vec_size, 1
            ),
            (None, None, None, 0),
        )
        sfb_stage_smem_layout = cute.slice_(
            blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.mma_tiler_mnk, self.sf_vec_size, 1
            ),
            (None, None, None, 0),
        )
        sfa_pointer = cute.recast_ptr(
            accumulator_pointer + self.num_accumulator_tmem_cols, dtype=self.sf_dtype
        )
        sfa_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma, self.mma_tiler_mnk, self.sf_vec_size, sfa_stage_smem_layout
        )
        tmem_sfa = cute.make_tensor(sfa_pointer, sfa_layout)
        sfb_pointer = cute.recast_ptr(
            accumulator_pointer + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
            dtype=self.sf_dtype,
        )
        sfb_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma, self.mma_tiler_mnk, self.sf_vec_size, sfb_stage_smem_layout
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
        stamp_full_wait = Int64(0)
        stamp_acc_wait = Int64(0)
        stamp_fc1_tiles = Int64(0)
        stamp_fc2_tiles = Int64(0)
        stamp_k_blocks = Int64(0)
        stamp_valid_tokens = Int64(0)
        stamp_first_mma = Boolean(True)
        stamp_first_fc2 = Boolean(True)
        stamp_start_wait = Int64(0)
        stamp_first_wait = Int64(-1)
        stamp_fc1_full = Int64(0)
        stamp_fc2_full = Int64(0)
        stamp_fc1_acc = Int64(0)
        stamp_fc2_acc = Int64(0)
        stamp_fc1_span = Int64(0)
        stamp_fc2_span = Int64(0)
        stamp_sched_wait = Int64(0)
        stamp_try = Int64(0)
        stamp_notready = Int64(0)
        stamp_fc1_try = Int64(0)
        stamp_fc2_try = Int64(0)
        stamp_fc1_notready = Int64(0)
        stamp_fc2_notready = Int64(0)
        trace_row = Int32(1)
        work_tile = sched_consumer.consume_work()
        while work_tile.is_valid_tile:
            is_fc1 = work_tile.phase == Int32(BlockPhase.Linear1)
            if cutlass.const_expr(trace is not None):
                trace.store(trace_row, TileTraceField.mma_start_clk, read_clock64())
            stamp_tile_t0 = Int64(0)
            stamp_tile_full0 = Int64(0)
            stamp_tile_acc0 = Int64(0)
            stamp_tile_try0 = Int64(0)
            stamp_tile_notready0 = Int64(0)
            if cutlass.const_expr(stamps is not None):
                stamp_tile_t0 = read_clock64()
                stamp_tile_full0 = stamp_full_wait
                stamp_tile_acc0 = stamp_acc_wait
                stamp_tile_try0 = stamp_try
                stamp_tile_notready0 = stamp_notready
            k_tile_count = Int32(0)
            if is_fc1:
                k_tile_count = self.fc1_k_tile_count
            else:
                k_tile_count = self.fc2_k_tile_count
            if cutlass.const_expr(stamps is not None):
                if is_fc1:
                    stamp_fc1_tiles = stamp_fc1_tiles + Int64(1)
                else:
                    stamp_fc2_tiles = stamp_fc2_tiles + Int64(1)
                    if stamp_first_fc2:
                        stamps.mark(MegaMoeStampSlot.mma_first_fc2_gt)
                        stamp_first_fc2 = Boolean(False)
                stamp_k_blocks = stamp_k_blocks + Int64(k_tile_count)
                stamp_valid_tokens = stamp_valid_tokens + Int64(work_tile.valid_tokens_in_cta_tile)
            accumulator_stage_index = acc_producer_state.index

            if self.is_leader_cta:
                accumulator = accumulator_base[(None, None, accumulator_stage_index)]
                accumulator = cute.tiled_divide(accumulator, accumulator.shape)
                mma_tmem_sfb = tmem_sfb
                if cutlass.const_expr(self.cta_tile_n == 64):
                    sfb_shift = (work_tile.tile_n_idx % Int32(2)) * Int32(2)
                    shifted_sfb_pointer = cute.recast_ptr(
                        accumulator_pointer
                        + self.num_accumulator_tmem_cols
                        + self.num_sfa_tmem_cols
                        + sfb_shift,
                        dtype=self.sf_dtype,
                    )
                    mma_tmem_sfb = cute.make_tensor(shifted_sfb_pointer, sfb_layout)
                use_n128_sfb_mapping = False
                if cutlass.const_expr(
                    self.quant_kind == QuantKind.nvfp4 and self.cta_tile_n == 256
                ):
                    aligned_instruction_n = (
                        work_tile.valid_tokens_in_cta_tile + Int32(15)
                    ) & Int32(-16)
                    use_n128_sfb_mapping = aligned_instruction_n <= Int32(128)

                if cutlass.const_expr(stamps is not None):
                    stamp_t3 = read_clock64()
                    acc_pipeline.producer_acquire(acc_producer_state)
                    stamp_acc_wait = stamp_acc_wait + (read_clock64() - stamp_t3)
                    if stamp_first_mma:
                        stamps.mark(MegaMoeStampSlot.mma_first_gt)
                        stamp_first_mma = Boolean(False)
                else:
                    acc_pipeline.producer_acquire(acc_producer_state)
                if cutlass.const_expr(trace is not None):
                    trace.store(trace_row, TileTraceField.mma_acc_clk, read_clock64())
                if use_n128_sfb_mapping:
                    next_ab_pipeline_state = ab_pipeline_state.clone()
                    next_ab_pipeline_state.advance()
                    if cutlass.const_expr(stamps is not None):
                        stamp_t7 = read_clock64()
                        full_status = ab_pipeline.consumer_try_wait(ab_pipeline_state)
                        stamp_try = stamp_try + (read_clock64() - stamp_t7)
                    else:
                        full_status = ab_pipeline.consumer_try_wait(ab_pipeline_state)
                    for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                        if cutlass.const_expr(stamps is not None):
                            if not full_status:
                                stamp_notready = stamp_notready + Int64(1)
                            stamp_t4 = read_clock64()
                            ab_pipeline.consumer_wait(ab_pipeline_state, full_status)
                            stamp_d4 = read_clock64() - stamp_t4
                            stamp_full_wait = stamp_full_wait + stamp_d4
                            if k_tile_idx == Int32(0):
                                stamp_start_wait = stamp_start_wait + stamp_d4
                                if stamp_first_wait < Int64(0):
                                    stamp_first_wait = stamp_d4
                        else:
                            ab_pipeline.consumer_wait(ab_pipeline_state, full_status)
                        if cutlass.const_expr(trace is not None):
                            if k_tile_idx == Int32(0):
                                trace.store(
                                    trace_row, TileTraceField.mma_first_full_clk, read_clock64()
                                )
                        next_full_status = cutlass.Boolean(1)
                        if cutlass.const_expr(not self.early_issue_mma):
                            if k_tile_idx + 1 < k_tile_count:
                                if cutlass.const_expr(stamps is not None):
                                    stamp_t8 = read_clock64()
                                    next_full_status = ab_pipeline.consumer_try_wait(
                                        next_ab_pipeline_state
                                    )
                                    stamp_try = stamp_try + (read_clock64() - stamp_t8)
                                else:
                                    next_full_status = ab_pipeline.consumer_try_wait(
                                        next_ab_pipeline_state
                                    )

                        s2t_stage_coord = (None, None, None, None, ab_pipeline_state.index)
                        cute.copy(
                            tiled_copy_sfa,
                            partitioned_smem_sfa[s2t_stage_coord],
                            partitioned_tmem_sfa,
                        )
                        for instruction_index in cutlass.range_constexpr(
                            self.num_mma_instructions_per_ab_stage
                        ):
                            # Rest_Tiler order: N0K0, N128K0, N0K64, N128K64.
                            lower_n_lower_k_source_coord = (
                                None,
                                0,
                                None,
                                instruction_index,
                                ab_pipeline_state.index,
                            )
                            lower_n_lower_k_destination_coord = (None, 0, None, instruction_index)
                            cute.copy(
                                tiled_copy_sfb,
                                partitioned_smem_sfb[lower_n_lower_k_source_coord],
                                partitioned_tmem_sfb[lower_n_lower_k_destination_coord],
                            )
                            lower_n_upper_k_source_coord = (
                                None,
                                2,
                                None,
                                instruction_index,
                                ab_pipeline_state.index,
                            )
                            compact_upper_k_destination_coord = (None, 1, None, instruction_index)
                            cute.copy(
                                tiled_copy_sfb,
                                partitioned_smem_sfb[lower_n_upper_k_source_coord],
                                partitioned_tmem_sfb[compact_upper_k_destination_coord],
                            )

                        a_stage_frag = fragment_a[(None, None, None, ab_pipeline_state.index)]
                        b_stage_frag = fragment_b[(None, None, None, ab_pipeline_state.index)]
                        dynamic_mainloop.issue_dynamic_block_scaled_mma_window(
                            quant_kind=self.quant_kind,
                            acc_tensor=accumulator,
                            a_window_frag=a_stage_frag,
                            b_window_frag=b_stage_frag,
                            sfa_window_tensor=tmem_sfa,
                            sfb_window_tensor=mma_tmem_sfb,
                            valid_tokens_in_tile=work_tile.valid_tokens_in_cta_tile,
                            mma_instruction_mnk=self.mma_instruction_mnk,
                            window_instruction_offset=0,
                            window_instruction_count=self.num_mma_instructions_per_ab_stage,
                            first_instruction_accumulate=k_tile_idx != 0,
                        )

                        ab_pipeline.consumer_release(ab_pipeline_state)
                        if cutlass.const_expr(self.early_issue_mma):
                            # Peek at the next stage only after this k-block's MMAs are queued: the peek can
                            # suspend until the stage fills, which would hold back the current issue.
                            if k_tile_idx + 1 < k_tile_count:
                                if cutlass.const_expr(stamps is not None):
                                    stamp_t8 = read_clock64()
                                    next_full_status = ab_pipeline.consumer_try_wait(
                                        next_ab_pipeline_state
                                    )
                                    stamp_try = stamp_try + (read_clock64() - stamp_t8)
                                else:
                                    next_full_status = ab_pipeline.consumer_try_wait(
                                        next_ab_pipeline_state
                                    )
                        ab_pipeline_state.advance()
                        next_ab_pipeline_state.advance()
                        full_status = next_full_status
                else:
                    next_ab_pipeline_state = ab_pipeline_state.clone()
                    next_ab_pipeline_state.advance()
                    if cutlass.const_expr(stamps is not None):
                        stamp_t7 = read_clock64()
                        full_status = ab_pipeline.consumer_try_wait(ab_pipeline_state)
                        stamp_try = stamp_try + (read_clock64() - stamp_t7)
                    else:
                        full_status = ab_pipeline.consumer_try_wait(ab_pipeline_state)
                    for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                        if cutlass.const_expr(stamps is not None):
                            if not full_status:
                                stamp_notready = stamp_notready + Int64(1)
                            stamp_t4 = read_clock64()
                            ab_pipeline.consumer_wait(ab_pipeline_state, full_status)
                            stamp_d4 = read_clock64() - stamp_t4
                            stamp_full_wait = stamp_full_wait + stamp_d4
                            if k_tile_idx == Int32(0):
                                stamp_start_wait = stamp_start_wait + stamp_d4
                                if stamp_first_wait < Int64(0):
                                    stamp_first_wait = stamp_d4
                        else:
                            ab_pipeline.consumer_wait(ab_pipeline_state, full_status)
                        if cutlass.const_expr(trace is not None):
                            if k_tile_idx == Int32(0):
                                trace.store(
                                    trace_row, TileTraceField.mma_first_full_clk, read_clock64()
                                )
                        next_full_status = cutlass.Boolean(1)
                        if cutlass.const_expr(not self.early_issue_mma):
                            if k_tile_idx + 1 < k_tile_count:
                                if cutlass.const_expr(stamps is not None):
                                    stamp_t8 = read_clock64()
                                    next_full_status = ab_pipeline.consumer_try_wait(
                                        next_ab_pipeline_state
                                    )
                                    stamp_try = stamp_try + (read_clock64() - stamp_t8)
                                else:
                                    next_full_status = ab_pipeline.consumer_try_wait(
                                        next_ab_pipeline_state
                                    )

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

                        a_stage_frag = fragment_a[(None, None, None, ab_pipeline_state.index)]
                        b_stage_frag = fragment_b[(None, None, None, ab_pipeline_state.index)]
                        dynamic_mainloop.issue_dynamic_block_scaled_mma_window(
                            quant_kind=self.quant_kind,
                            acc_tensor=accumulator,
                            a_window_frag=a_stage_frag,
                            b_window_frag=b_stage_frag,
                            sfa_window_tensor=tmem_sfa,
                            sfb_window_tensor=mma_tmem_sfb,
                            valid_tokens_in_tile=work_tile.valid_tokens_in_cta_tile,
                            mma_instruction_mnk=self.mma_instruction_mnk,
                            window_instruction_offset=0,
                            window_instruction_count=self.num_mma_instructions_per_ab_stage,
                            first_instruction_accumulate=k_tile_idx != 0,
                        )

                        ab_pipeline.consumer_release(ab_pipeline_state)
                        if cutlass.const_expr(self.early_issue_mma):
                            # Peek at the next stage only after this k-block's MMAs are queued: the peek can
                            # suspend until the stage fills, which would hold back the current issue.
                            if k_tile_idx + 1 < k_tile_count:
                                if cutlass.const_expr(stamps is not None):
                                    stamp_t8 = read_clock64()
                                    next_full_status = ab_pipeline.consumer_try_wait(
                                        next_ab_pipeline_state
                                    )
                                    stamp_try = stamp_try + (read_clock64() - stamp_t8)
                                else:
                                    next_full_status = ab_pipeline.consumer_try_wait(
                                        next_ab_pipeline_state
                                    )
                        ab_pipeline_state.advance()
                        next_ab_pipeline_state.advance()
                        full_status = next_full_status
                if cutlass.const_expr(trace is not None):
                    trace.store(trace_row, TileTraceField.mma_end_clk, read_clock64())
                acc_pipeline.producer_commit(acc_producer_state)

            acc_producer_state.advance()
            trace_row = trace_row + Int32(1)
            if cutlass.const_expr(stamps is not None):
                stamp_tile_span = read_clock64() - stamp_tile_t0
                stamp_tile_full = stamp_full_wait - stamp_tile_full0
                stamp_tile_acc = stamp_acc_wait - stamp_tile_acc0
                stamp_tile_try = stamp_try - stamp_tile_try0
                stamp_tile_notready = stamp_notready - stamp_tile_notready0
                if is_fc1:
                    stamp_fc1_full = stamp_fc1_full + stamp_tile_full
                    stamp_fc1_acc = stamp_fc1_acc + stamp_tile_acc
                    stamp_fc1_span = stamp_fc1_span + stamp_tile_span
                    stamp_fc1_try = stamp_fc1_try + stamp_tile_try
                    stamp_fc1_notready = stamp_fc1_notready + stamp_tile_notready
                else:
                    stamp_fc2_full = stamp_fc2_full + stamp_tile_full
                    stamp_fc2_acc = stamp_fc2_acc + stamp_tile_acc
                    stamp_fc2_span = stamp_fc2_span + stamp_tile_span
                    stamp_fc2_try = stamp_fc2_try + stamp_tile_try
                    stamp_fc2_notready = stamp_fc2_notready + stamp_tile_notready
                stamp_t5 = read_clock64()
                work_tile = sched_consumer.consume_work()
                stamp_sched_wait = stamp_sched_wait + (read_clock64() - stamp_t5)
            else:
                work_tile = sched_consumer.consume_work()
        acc_pipeline.producer_tail(acc_producer_state)
        if cutlass.const_expr(trace is not None):
            trace.store(Int32(0), TileTraceField.hdr_exit_gt, read_globaltimer())
            trace.store(Int32(0), TileTraceField.hdr_exit_clk, read_clock64())
            trace.store(Int32(0), TileTraceField.hdr_mma_tiles, Int64(trace_row - Int32(1)))
        if cutlass.const_expr(stamps is not None):
            stamps.mark(MegaMoeStampSlot.mma_end_gt)
            stamps.store(MegaMoeStampSlot.mma_full_wait_cyc, stamp_full_wait)
            stamps.store(MegaMoeStampSlot.mma_acc_wait_cyc, stamp_acc_wait)
            stamps.store(MegaMoeStampSlot.mma_fc1_tiles, stamp_fc1_tiles)
            stamps.store(MegaMoeStampSlot.mma_fc2_tiles, stamp_fc2_tiles)
            stamps.store(MegaMoeStampSlot.mma_k_blocks, stamp_k_blocks)
            stamps.store(MegaMoeStampSlot.mma_valid_tokens, stamp_valid_tokens)
            stamps.store(MegaMoeStampSlot.mma_full_wait_tile_start_cyc, stamp_start_wait)
            stamps.store(MegaMoeStampSlot.mma_full_wait_first_cyc, stamp_first_wait)
            stamps.store(MegaMoeStampSlot.mma_fc1_full_cyc, stamp_fc1_full)
            stamps.store(MegaMoeStampSlot.mma_fc2_full_cyc, stamp_fc2_full)
            stamps.store(MegaMoeStampSlot.mma_fc1_acc_cyc, stamp_fc1_acc)
            stamps.store(MegaMoeStampSlot.mma_fc2_acc_cyc, stamp_fc2_acc)
            stamps.store(MegaMoeStampSlot.mma_fc1_span_cyc, stamp_fc1_span)
            stamps.store(MegaMoeStampSlot.mma_fc2_span_cyc, stamp_fc2_span)
            stamps.store(MegaMoeStampSlot.mma_sched_cyc, stamp_sched_wait)
            stamps.store(MegaMoeStampSlot.mma_fc1_try_cyc, stamp_fc1_try)
            stamps.store(MegaMoeStampSlot.mma_fc2_try_cyc, stamp_fc2_try)
            stamps.store(MegaMoeStampSlot.mma_fc1_notready_kb, stamp_fc1_notready)
            stamps.store(MegaMoeStampSlot.mma_fc2_notready_kb, stamp_fc2_notready)


__all__ = ["BlockScaledSwapAbFc12Mainloop"]
