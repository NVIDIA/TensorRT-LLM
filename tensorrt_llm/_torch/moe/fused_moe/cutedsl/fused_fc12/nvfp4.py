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
"""TrtllmCutedslFusedFc12Nvfp4Impl: ``trtllm.cutedsl.fused_fc12.nvfp4``.

FC1+FC2-fused CuteDSL NVFP4 MoE backend for Rubin (SM107). One persistent kernel
(``trtllm::cute_dsl_nvfp4_fc12_fused_rubin``) does gather + FC1 GEMM + gated
epilogue (SwiGLU, or SiTU for Kimi K3) + requant + FC2 GEMM + finalize
(scatter-add into ``moe_output``), so the FC1->FC2 intermediate never
round-trips through global memory.

Uses the grouped-GEMM NVFP4 weight layout (``NVFP4CuteDslFusedMoEMethod``),
``NvFp4WeightView``, ``quantize_input_nvfp4`` and ``CuteDslFusedMoENvfp4Runner``
(narrowed to the fused kernel's tiles) without inheriting from that leaf. No
locality-domain (uGPU) support.
"""

from functools import partial

import torch

from tensorrt_llm.models.modeling_utils import QuantAlgo

from .....autotuner import AutoTuner
from .....model_config import ModelConfig
from .....utils import ActivationType, AuxStreamType, EventType
from ....core.cutedsl.autotune.runners.nvfp4 import CuteDslFc12FusedMoENvfp4Runner
from ....core.cutedsl.experts.fused_fc12.nvfp4 import FC12_MMA_TILE_K, fused_fc12_nvfp4_experts
from ....core.cutedsl.routing import moe_sort
from ...activation import (
    DEFAULT_MOE_ACTIVATION,
    ActivationParamShape,
    MoEActivation,
    MoEActivationSupport,
)
from ...impl_base import MoEImplBase, apply_moe_impl_construction_state
from ...impl_contract import (
    MoEDeployment,
    MoEEligibility,
    MoEInputRequirement,
    MoEProblem,
    MoERejectReason,
    MoERunContext,
    MoESortTables,
    MoEStaticCapability,
    check_intermediate_shard_alignment,
    require_comm_plan,
)
from ...impl_environment import MoEDep
from ...impl_identity import MoEImplDescriptor, MoEImplId, register_moe_impl
from ...interface import MoESchedulerKind, _reject
from ...quantization import MoEWeightLoadingMode, NVFP4CuteDslFusedMoEMethod
from ...routing import BaseMoeRoutingMethod, DeepSeekV4MoeRoutingMethod
from ..identity import KERNEL_FUSED_FC12, PROVIDER_TRTLLM, TECHNIQUE_CUTEDSL
from ..kernel_inputs import (
    NvFp4WeightView,
    build_local_nvfp4_weight_view,
    finalize_routing_scales,
    prequantized_nvfp4_input_scale,
    quantize_input_nvfp4,
)

# The most SMs the fused FC12 grid keeps free beside it (the measured R200
# split); the model's per-forward ``reserve_sms_for_concurrent_kernels``
# request, bounded by this ceiling, is applied at every launch.
_SM_RESERVE_CEILING = 16


@register_moe_impl
class TrtllmCutedslFusedFc12Nvfp4Impl(MoEImplBase):
    """``trtllm.cutedsl.fused_fc12.nvfp4``: FC1+FC2-fused CuteDSL NVFP4 MoE (Rubin/SM107).

    Takes the constructor arguments of ``CuteDslFusedMoEBase``.
    """

    # ConfigurableMoE reads this off the backend type: the fused kernel takes
    # per-tile expert ranges, so EP need not divide the expert count.
    _supports_non_divisible_ep: bool = True

    descriptor = MoEImplDescriptor(
        identity=MoEImplId(PROVIDER_TRTLLM, TECHNIQUE_CUTEDSL, KERNEL_FUSED_FC12, "nvfp4"),
        scheduler_kind=MoESchedulerKind.EXTERNAL_COMM,
        capabilities=MoEStaticCapability(
            supports_graph_padding_trim=True,
            supports_dwdp=True,
            supports_eplb=True,
            supports_apply_router_weight_on_input=True,
        ),
        input_requirement=MoEInputRequirement(routing_scales_dtype=torch.float32),
        doc="Rubin (SM107) NVFP4 fused FC1 + SwiGLU/SiTU + FC2 + finalize persistent "
        "CuTe DSL grouped GEMM.",
    )

    # FC1 weights are the gate/up pair and the epilogue is a trace-time
    # specialization of SwiGLU (+ clamp) or SiTU, whose two soft-caps arrive as
    # the uniform-scalar alpha/beta pair (``SiTuActivation.constants()``). Relu2
    # is not gated and is not supported, so the resolver turns such layers down
    # here.
    activation_support = MoEActivationSupport(
        kinds=frozenset({ActivationType.Swiglu, ActivationType.SiTu}),
        alpha_beta=ActivationParamShape.UNIFORM_SCALAR,
        limit=ActivationParamShape.UNIFORM_SCALAR,
        limit_when_absent=float("inf"),
    )

    # ------------------------------------------------------------------
    # Eligibility
    # ------------------------------------------------------------------
    @classmethod
    def can_implement(cls, p: MoEProblem, d: MoEDeployment) -> MoEEligibility:
        """FC12 fused CuteDSL: NVFP4 on Rubin (SM107) only.

        Pure gate -- reads only ``p`` and ``d`` (no ``get_sm_version()``, no
        import probes, no ``os.environ``); the frozen environment lives in
        ``d.env``, including whether the installed CuTe DSL carries the Rubin
        helpers (``MoEDep.CUTEDSL_RUBIN``).
        """
        sm_version = d.env.sm

        # Output is hardcoded to bfloat16, so activation must match.
        if p.dtype_act != torch.bfloat16:
            return _reject(
                MoERejectReason.DTYPE_UNSUPPORTED,
                f"CuteDslFc12FusedMoE only supports bfloat16 activation, got {p.dtype_act}",
            )

        if p.swiglu_gptoss_style:
            return _reject(
                MoERejectReason.ACTIVATION_UNSUPPORTED,
                "CuteDslFc12FusedMoE does not support swiglu_gptoss_style",
            )

        if p.quant_algo != QuantAlgo.NVFP4:
            return _reject(
                MoERejectReason.QUANT_UNSUPPORTED,
                f"CuteDslFc12FusedMoE only supports NVFP4, got quant_algo={p.quant_algo}",
            )

        if sm_version != 107:
            return _reject(
                MoERejectReason.SM_UNSUPPORTED,
                f"CuteDslFc12FusedMoE targets Rubin (SM107), got SM{sm_version}",
            )

        # The fused FC12 kernel scatter-adds FC2 straight into moe_output;
        # there is no unfused FC2 variant, so a deployment that disabled
        # finalize fusion (moe_disable_finalize_fusion, or any LoRA) cannot
        # be served. Same guard the CuteDSL grouped-GEMM leaves apply on SM107.
        if not d.fused_finalize_enabled:
            return _reject(
                MoERejectReason.FINALIZE_FUSION_REQUIRED,
                "CuteDslFc12FusedMoE only has a fused-finalize FC2",
            )

        # Read off the collected environment so an offline tuner on a GPU-less
        # host reaches the verdict a serving process would.
        if not d.env.has_dep(MoEDep.CUTEDSL_RUBIN):
            return _reject(
                MoERejectReason.DEP_MISSING,
                "CuteDslFc12FusedMoE (SM107 NVFP4) requires CuTe DSL Rubin support",
            )

        # Both GEMMs need whole K tiles. The V1 loader cannot pad each gate/up half separately.
        if p.hidden_size is not None and (p.hidden_size <= 0 or p.hidden_size % FC12_MMA_TILE_K):
            return _reject(
                MoERejectReason.SHAPE_UNALIGNED,
                f"CuteDslFc12FusedMoE requires hidden_size ({p.hidden_size}) "
                f"to be a positive multiple of {FC12_MMA_TILE_K}",
            )
        rejection = check_intermediate_shard_alignment(cls, p, d, weight_alignment=FC12_MMA_TILE_K)
        return rejection if rejection is not None else MoEEligibility.ok()

    # ------------------------------------------------------------------
    # Construction and weights.
    # ------------------------------------------------------------------
    def __init__(
        self,
        *,
        routing_method: BaseMoeRoutingMethod,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        dtype: torch.dtype | None = None,
        reduce_results: bool = False,
        model_config: ModelConfig = ModelConfig(),
        aux_stream_dict: dict[AuxStreamType, torch.cuda.Stream] | None = None,
        weight_loading_mode: MoEWeightLoadingMode = MoEWeightLoadingMode.VANILLA,
        apply_router_weight_on_input: bool = False,
        layer_idx: int | None = None,
        activation: MoEActivation = DEFAULT_MOE_ACTIVATION,
        init_load_balancer: bool = False,
    ) -> None:
        super().__init__(eplb=None)
        apply_moe_impl_construction_state(
            self,
            routing_method=routing_method,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            reduce_results=reduce_results,
            model_config=model_config,
            aux_stream_dict=aux_stream_dict,
            weight_loading_mode=weight_loading_mode,
            layer_idx=layer_idx,
            activation=activation,
            init_load_balancer=init_load_balancer,
        )
        self.apply_router_weight_on_input = apply_router_weight_on_input
        # can_implement already turned down deployments without fused finalize;
        # kept as the runner's enable_finalize_fusion flag for cache-key parity
        # with TrtllmCutedslGroupedGemmNvfp4Impl.
        self.use_fused_finalize = (
            not model_config.moe_disable_finalize_fusion and model_config.lora_config is None
        )
        # The scheduler records/waits ``event_dict[EventType.Main]`` around the
        # aux stream in multi-stream mode (moe_scheduler.py), so the event has to
        # exist even though the fused op issues its own moe_output memset.
        if self.aux_stream_dict is None:
            self.aux_stream_dict = {}
        self.event_dict = {EventType.Main: torch.cuda.Event()}
        self.scaling_vector_size = 16
        # SMs the fused kernel leaves free (``reserve_sms_for_concurrent_kernels``).
        self._concurrent_sm_reserve = 0
        if not model_config.skip_create_weights_in_init:
            self.create_weights()

    def _get_quant_method(self) -> object:
        if (
            self.quant_config is not None
            and self.quant_config.layer_quant_mode.has_any_quant(exclude_kv_cache=True)
            and self.quant_config.layer_quant_mode.has_nvfp4()
        ):
            # The fused kernel consumes w3_w1 / w2 and their block scales unchanged.
            return NVFP4CuteDslFusedMoEMethod()
        raise ValueError(f"CuteDslFc12FusedMoE only supports NVFP4, got {self.quant_config}")

    def _check_configs(self) -> None:
        assert self._weights_created
        if self.apply_router_weight_on_input:
            assert self.routing_method.top_k == 1, "Current walkaround only supports top-1 routing"

    def _supports_load_balancer(self) -> bool:
        return True

    def supports_moe_output_in_alltoall_workspace(self) -> bool:
        # The fused op finalizes straight into moe_output, which may be the
        # all-to-all combine workspace.
        return True

    def sm_reserve_ceiling(self) -> int:
        """Whole clusters fewer, at least one launched (one CTA holds an SM's
        register file): the 16-SM split measured on a VR200. Per-launch the model
        hands the reserve of ``reserve_sms_for_concurrent_kernels`` over, bounded
        by this ceiling."""
        return _SM_RESERVE_CEILING

    def reserve_sms_for_concurrent_kernels(self, num_sms: int) -> int:
        """The fused kernel's persistent grid launches enough whole clusters fewer to leave
        ``num_sms`` SMs without an FC12 CTA (``reserved_sms`` of the op)."""
        if num_sms < 0:
            raise ValueError(f"num_sms must be non-negative, got {num_sms}")
        self._concurrent_sm_reserve = num_sms
        return num_sms

    def consumes_sort_tables(self) -> bool:
        """``run_moe_nvfp4`` runs on the routing kernel's tables when they match
        the tuned tile; not with a slot remap."""
        return self.num_slots == self.num_experts

    _build_local_weight_view = build_local_nvfp4_weight_view

    # ------------------------------------------------------------------
    # Input quantization and dispatch (NVFP4 only)
    # ------------------------------------------------------------------
    # Shared NVFP4 input handling: the passthrough rule and its prequant
    # exception live once in kernel_inputs.py, bound like quantize_input.
    quantize_input = quantize_input_nvfp4
    prequantized_nvfp4_input_scale = prequantized_nvfp4_input_scale

    def run_moe(self, ctx: MoERunContext, *, workspace: dict | None = None) -> torch.Tensor:
        del workspace  # the fused kernel allocates its own intermediates
        plan = require_comm_plan(self, ctx)
        return self.run_moe_nvfp4(
            x=ctx.x,
            token_selected_experts=ctx.token_selected_experts,
            token_final_scales=finalize_routing_scales(self, ctx),
            x_sf=ctx.x_sf,
            moe_output=plan.moe_output,
            enable_alltoall=plan.enable_alltoall,
            weight_view=self._build_local_weight_view(),
            sort_tables=ctx.sort_tables,
        )

    # Fused-kernel dispatch, with its own autotuner key and outer runner so
    # FC12 tactics never mix with the grouped-GEMM leaf's.
    def run_moe_nvfp4(
        self,
        x: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor | None,
        x_sf: torch.Tensor | None = None,
        moe_output: torch.Tensor | None = None,
        enable_alltoall: bool = False,
        weight_view: NvFp4WeightView | None = None,
        sort_tables: MoESortTables | None = None,
    ) -> torch.Tensor:
        assert self.has_nvfp4
        assert weight_view is not None
        output_dtype = torch.bfloat16

        if moe_output is None:
            moe_output = torch.empty(
                (token_final_scales.size(0), self.hidden_size), dtype=output_dtype, device=x.device
            )
        else:
            assert moe_output.size() == (token_final_scales.size(0), self.hidden_size)
            assert moe_output.dtype == output_dtype

        # Empty micro-batches: skip autotuning (synthetic grouped-GEMM inputs
        # require at least one output row).
        if token_selected_experts.size(0) == 0:
            return moe_output

        effective_top_k = token_selected_experts.size(-1)
        tuner = AutoTuner.get()
        runner = CuteDslFc12FusedMoENvfp4Runner(
            forward_impl=self.run_moe_nvfp4_impl,
            num_experts=self.num_slots,
            top_k=effective_top_k,
            num_local_experts=weight_view.expert_size_per_partition,
            local_expert_offset=weight_view.slot_start,
            enable_finalize_fusion=self.use_fused_finalize,
            enable_alltoall=enable_alltoall,
            # The inner kernel cache keys on the epilogue; the outer AutoTuner
            # unique_id must too, or SwiGLU and SiTU layers share a tactic.
            workload_identity=self._epilogue_identity(),
            # The spread tuning profile is measured on DeepSeek-V4 only.
            spread_tuning_tokens=isinstance(self.routing_method, DeepSeekV4MoeRoutingMethod),
        )
        inputs = [x, token_selected_experts, token_final_scales, x_sf, moe_output, weight_view]
        _, best_tactic = tuner.choose_one(
            "CuteDslFc12FusedMoE::run_moe_nvfp4",
            [runner],
            runner.get_tuning_config(),
            inputs,
        )
        # Tables the routing produced (``try_route_with_sort``) replace
        # ``moe_sort`` when they are at the tuned tile.
        if sort_tables is not None and runner.tile_size_of(best_tactic) == sort_tables.tile_size:
            return self.run_moe_nvfp4_impl(
                *inputs,
                enable_alltoall=enable_alltoall,
                tile_size=sort_tables.tile_size,
                sort_tables=sort_tables,
            )
        return runner(inputs, tactic=best_tactic)

    def _situ_betas(self) -> tuple[float, float]:
        """``(situ_beta, situ_linear_beta)`` for the fused op; -1 disables them.

        ``SiTuActivation.constants()`` lands gate_softcap in ``act_alpha`` and
        linear_softcap in ``act_beta``, the same mapping
        ``TrtllmCutedslGroupedGemmNvfp4Impl`` uses.
        """
        if self.activation_type != ActivationType.SiTu:
            return -1.0, -1.0
        return float(self.act_alpha), float(self.act_beta)

    def _epilogue_identity(self) -> tuple[int, float, float]:
        return (int(self.activation_type), *self._situ_betas())

    def run_moe_nvfp4_impl(
        self,
        x: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor | None,
        x_sf: torch.Tensor,
        moe_output: torch.Tensor,
        weight_view: NvFp4WeightView,
        enable_alltoall: bool = False,
        tile_size: int = 128,
        recv_expert_count: torch.Tensor | None = None,
        deep_ep_expert_capacity: int | None = None,
        use_count_native_expert_metadata: bool = False,
        sort_tables: MoESortTables | None = None,
    ) -> torch.Tensor:
        """Single fused FC1+FC2 op.

        ``sort_tables`` (at ``tile_size``) replace this rank's ``moe_sort``.
        """
        # The shared CuteDslFusedMoENvfp4Runner.forward always forwards the
        # DeepEP direct-metadata knobs. This backend never enables that path
        # (can_use_deep_ep_direct_metadata() stays False), so they must arrive
        # unset; anything else means the runner and the backend disagree.
        assert recv_expert_count is None and deep_ep_expert_capacity is None, (
            "CuteDslFc12FusedMoE does not consume DeepEP expert-major metadata"
        )
        assert not use_count_native_expert_metadata, (
            "CuteDslFc12FusedMoE does not support count-native DeepEP metadata"
        )
        effective_top_k = token_selected_experts.size(1)
        esp = weight_view.expert_size_per_partition
        situ_beta, situ_linear_beta = self._situ_betas()
        slot_start = weight_view.slot_start

        if sort_tables is not None:
            assert sort_tables.tile_size == tile_size
            sort_outputs = sort_tables.outputs
        else:
            sort_outputs = moe_sort(
                token_selected_experts=token_selected_experts,
                token_final_scales=token_final_scales,
                num_experts=self.num_slots,
                top_k=effective_top_k,
                local_expert_offset=slot_start,
                local_num_experts=esp,
                tile_tokens_dim=tile_size,
            )
        return fused_fc12_nvfp4_experts(
            x,
            x_sf,
            weight_view,
            self.fc2_input_scale,
            sort_outputs,
            token_final_scales,
            moe_output,
            num_experts=self.num_slots,
            top_k=effective_top_k,
            tile_size=tile_size,
            ep_size=self.mapping.moe_ep_size,
            launch=partial(
                torch.ops.trtllm.cute_dsl_nvfp4_fc12_fused_rubin,
                swiglu_limit=self.act_clamp,
                enable_alltoall=enable_alltoall,
                scaling_vector_size=16,
                activation_type=int(self.activation_type),
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                reserved_sms=self._concurrent_sm_reserve,
            ),
        )
