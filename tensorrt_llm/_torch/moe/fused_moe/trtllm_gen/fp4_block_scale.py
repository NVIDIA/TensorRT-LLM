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
"""``run_fp4_block_scale_moe`` and the formats that reach it.

:class:`.TRTLLMGenFp4BlockScaleBase` owns the kernel call; NVFP4, W4A16_MXFP4
and W4A8_MXFP4_MXFP8 differ in how weights and inputs are prepared and not at
all in how the kernel is called, so each subclass supplies only the
preparation. One leaf lands here per format.

A format's class also answers whatever the family base would otherwise switch
on ``quant_config`` for: the SiTu weight alignment and scale group size are
per-format, so they are settled here rather than branched on above.
"""

import torch
from torch import nn

from tensorrt_llm._torch.utils import (
    ActivationType,
    ActType_TrtllmGen,
    Fp4QuantizedTensor,
    MxFp8QuantizedTensor,
    is_torch_compiling,
)

from ..activation import materialize_activation_params, resolve_activation_support
from ..impl_contract import MoERunContext
from ..quantization import (
    NVFP4TRTLLMGenFusedMoEBaseMethod,
    NVFP4TRTLLMGenFusedMoEMethod,
    W4A8MXFP4MXFP8TRTLLMGenFusedMoEMethod,
    W4A16MXFP4TRTLLMGenFusedMoEMethod,
)
from .base import TrtllmGenFusedMoEBase
from .kernel_inputs import (
    extract_routing_params,
    get_data_or_none,
    prepare_kernel_inputs,
    to_trtllm_gen_act_type,
)


class TRTLLMGenFp4BlockScaleBase(TrtllmGenFusedMoEBase):
    """``run_fp4_block_scale_moe`` for the formats that share it.

    NVFP4, W4A16_MXFP4 and W4A8_MXFP4_MXFP8 differ in how weights and inputs
    are prepared and not at all in how the kernel is called, so the call lives
    here once and each subclass supplies the preparation. Every leaf of those
    formats reaches the kernel through this body.
    """

    #: Group size the SiTu cubins were built for. A property of the format,
    #: unlike ``supports_situ``; ``None`` where there are no such cubins.
    situ_scaling_vector_size: int | None = None

    #: ``run_moe`` takes ``MoERunContext.prerouted`` (the native op's
    #: pre-routed entry point).
    supports_prerouted_routing: bool = False

    #: Enabled only on the DSpark V4.1 MXFP4 draft leaf.
    sm103_draft_moe: bool = False

    #: The decode MoE engine's call state where the model declares its decode kernels (``decode_tuning``),
    #: created with the weights (``cache_derived_state``).
    decode_engine_state: torch.Tensor | None = None

    #: SMs the decode MoE engine's persistent grid leaves free on the next ``run_moe`` calls
    #: (``reserve_sms_for_concurrent_kernels``).
    _concurrent_sm_reserve: int = 0

    def _intermediate_size_padded(self) -> int:
        act_type = to_trtllm_gen_act_type(self.activation_type)
        factor = 1 if act_type in [ActType_TrtllmGen.Relu2, ActType_TrtllmGen.Silu] else 2
        return self.w3_w1_weight.shape[-2] // factor

    def decode_tactic(self, num_tokens: int, do_finalize: bool) -> list[int] | None:
        """The [tile, config] ``run_moe`` runs for ``num_tokens`` tokens with router logits and
        ``do_finalize`` (the tuned choice of the FP4 MoE op, whose decode-tuning key carries
        ``do_finalize``), or None when the shape is not tuned. A caller that routes the tokens itself
        builds the tables for this tactic's tile."""
        from ....autotuner import AutoTuner
        from ....custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner

        rp = extract_routing_params(self.routing_method)
        runner = FP4BlockScaleMoERunner(
            self.num_slots,
            rp.top_k,
            rp.n_group,
            rp.topk_group,
            self._intermediate_size_padded(),
            self.slot_start,
            self.expert_size_per_partition,
            rp.routed_scaling_factor,
            self.routing_method.routing_method_type,
            do_finalize,
            to_trtllm_gen_act_type(self.activation_type),
            tune_max_num_tokens=self.max_num_tokens,
            use_dp=self.use_dp,
            decode_tuning=self.decode_tuning,
            cute_fc2_rows=self.cute_fc2_rows,
            sm103_lowm_moe_rows=self.sm103_lowm_moe_rows,
        )
        packed_hidden = self.w3_w1_weight.shape[-1]

        def meta(*shape):
            return torch.empty(shape, device="meta")

        inputs = [
            meta(num_tokens, self.num_slots),
            rp.routing_bias,
            meta(num_tokens, packed_hidden),
            meta(num_tokens * packed_hidden // 8),
            self.w3_w1_weight,
            self.w3_w1_weight_scale,
            self.w3_w1_bias if self.bias else None,
            self.act_alpha,
            self.act_beta,
            self.act_clamp,
            self.w2_weight,
            self.w2_weight_scale,
            self.w2_bias if self.bias else None,
            get_data_or_none(self, "fc31_scale_c"),
            get_data_or_none(self, "fc31_alpha"),
            get_data_or_none(self, "fc2_alpha"),
            None,
            None,
        ]
        tactic = runner.lookup_tactic(inputs)
        # An entry loaded from a tactic bundle is checked against its name on the op's first tuner lookup;
        # until then its index is unchecked, so report it as not tuned yet.
        cache = AutoTuner.get().profiling_cache
        bundled_names = getattr(cache, "bundled_names", None)
        if tactic is not None and bundled_names:
            shapes = tuple(
                t.size() if isinstance(t, torch.Tensor) else torch.Size((0,)) for t in inputs
            )
            key = cache.get_cache_key(
                "trtllm::fp4_block_scale_moe_runner", runner, shapes, runner.tuning_config
            )
            if key in bundled_names:
                return None
        return tactic

    def _create_quant_method_weights(self) -> None:
        """Also promote SiTu's soft-caps to parameter slots the cubin indexes.

        SiTu's two soft-caps ride in the same ``gemm1_alpha`` / ``gemm1_beta``
        op slots SwiGLU's alpha/beta use; the kinds are mutually exclusive.
        They are backend configuration rather than checkpoint weights, which is
        why ``cache_derived_state`` below has to refill them. Runs before
        ``_check_configs``, which reads the slots back.
        """
        for name in ("fc31_scale_c", "fc31_alpha", "fc2_alpha"):
            self.register_parameter(name, None)
        super()._create_quant_method_weights()
        if self.is_situ_activation:
            self.act_alpha = nn.Parameter(self.act_alpha, requires_grad=False)
            self.act_beta = nn.Parameter(self.act_beta, requires_grad=False)

    def _check_configs(self) -> None:
        """SiTu invariants that only hold once the weights exist.

        Everything about SiTu that is a function of the problem is a gate in
        :mod:`.eligibility`; what is left needs the allocated tensors, so it
        cannot be answered before ``create_weights``.
        """
        if not self.is_situ_activation:
            return
        if self.scaling_vector_size != self.situ_scaling_vector_size:
            raise ValueError(
                "TRTLLM-Gen SiTu requires scaling vector size "
                f"{self.situ_scaling_vector_size} for this quantization mode, "
                f"got {self.scaling_vector_size}."
            )
        # For SiTu these hold the backend-local activation parameters
        # (populated by create_weights, which runs before this check).
        for name in ("act_alpha", "act_beta"):
            value = getattr(self, name)
            if (
                value.dtype != torch.float32
                or value.shape != (self.expert_size_per_partition,)
                or not value.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be a contiguous float32 tensor with "
                    "one value per local expert/slot."
                )

    def cache_derived_state(self) -> None:
        """Create the decode engine's call state; refill the SiTu soft-caps after meta-device materialization.

        The model loader calls this on every module once storage is bound,
        because materialization wipes anything that is not a checkpoint tensor,
        and the soft-caps live in ``nn.Parameter`` slots despite being backend
        configuration. Rebuilt from ``self.activation`` and not from a snapshot
        taken in ``create_weights``: under meta init those slots are themselves
        meta at that point, so a snapshot would carry no values.
        """
        super().cache_derived_state()
        if self.decode_tuning and self.decode_engine_state is None:
            from tensorrt_llm._torch.kernels.blackwell.moe_persistent_engine import new_state

            self.decode_engine_state = new_state(self.w3_w1_weight.device)
        if not self.is_situ_activation:
            return
        params = materialize_activation_params(
            self.activation,
            resolve_activation_support(self),
            num_local_experts=self.expert_size_per_partition,
            device=self.act_alpha.device,
            owner=type(self).__name__,
        )
        self.act_alpha.data.copy_(params.alpha)
        self.act_beta.data.copy_(params.beta)

    def sm_reserve_ceiling(self) -> int:
        """Where the model declares the decode kernels (``decode_tuning``) of a pre-routed native call, the decode MoE
        engine (``decode_moe.ENGINE``) sizes a persistent grid it can shrink by up to
        ``decode_moe.ENGINE_SPARE_SMS`` SMs; 0 otherwise (the cubins' grids are fixed)."""
        if not (self.decode_tuning and self.supports_prerouted_routing):
            return 0
        from .decode_moe import ENGINE_SPARE_SMS

        return ENGINE_SPARE_SMS

    def reserve_sms_for_concurrent_kernels(self, num_sms: int) -> int:
        """The decode MoE engine launches its persistent grid ``num_sms`` SMs short (at most
        ``sm_reserve_ceiling()``) until the next call; other kernels of the op keep their grids."""
        if num_sms < 0:
            raise ValueError(f"num_sms must be non-negative, got {num_sms}")
        self._concurrent_sm_reserve = min(num_sms, self.sm_reserve_ceiling())
        return self._concurrent_sm_reserve

    def ran_on_routing_tables(self, rows: int, tile: int | None) -> None:
        """A run of ``rows`` tokens given routing tables used the table of ``tile`` (None: the
        runner routed itself)."""

    def run_moe(
        self,
        ctx: MoERunContext,
        *,
        workspace: dict | None = None,
    ) -> torch.Tensor | tuple:
        del workspace  # TRTLLMGen kernels allocate their own intermediates.
        if not ctx.do_finalize and (is_torch_compiling() or torch.compiler.is_compiling()):
            self.validate_compiled_unfinalized_output()
        k = prepare_kernel_inputs(self, ctx)
        prerouted = ctx.prerouted
        if prerouted is not None and not self.supports_prerouted_routing:
            raise ValueError(f"{type(self).__name__} does not take prerouted routing")
        if ctx.lamport_fc2_out is not None and not self.takes_lamport_fc2_out:
            raise ValueError(f"{type(self).__name__} does not take a Lamport FC2 output")

        act_type = to_trtllm_gen_act_type(self.activation_type)
        intermediate_size_per_partition_padded = self._intermediate_size_padded()
        # Holds SwiGLU's per-expert alpha/beta, or SiTu's backend-local
        # activation parameters (which reuse this storage; see create_weights).
        gemm1_alpha, gemm1_beta = self.act_alpha, self.act_beta

        gemm1_weights, gemm1_weights_scale = self.w3_w1_weight, self.w3_w1_weight_scale
        gemm2_weights, gemm2_weights_scale = self.w2_weight, self.w2_weight_scale
        gemm1_bias = self.w3_w1_bias if self.bias else None
        gemm2_bias = self.w2_bias if self.bias else None
        output1_scale_scalar = self.fc31_scale_c
        output1_scale_gate_scalar = self.fc31_alpha
        output2_scale_scalar = self.fc2_alpha
        # Dynamic EP: the weights hold every expert; calls without tables run the static range.
        local_offset, local_count = self.slot_start, self.expert_size_per_partition
        dynamic_ep = getattr(self, "dynamic_ep", None)
        dynamic_experts = 0
        if dynamic_ep is not None:
            local_offset, local_count = dynamic_ep[0], dynamic_ep[1]
            dynamic_experts = self.expert_size_per_partition

        outputs = self.op_backend.run_fp4_block_scale_moe(
            k.router_logits,
            k.routing_bias,
            k.x,
            k.x_sf,
            gemm1_weights,
            gemm1_weights_scale,
            gemm1_bias,
            gemm1_alpha,
            gemm1_beta,
            self.act_clamp,
            gemm2_weights,
            gemm2_weights_scale,
            gemm2_bias,
            output1_scale_scalar,
            output1_scale_gate_scalar,
            output2_scale_scalar,
            self.num_slots,
            k.top_k,
            k.n_group,
            k.topk_group,
            intermediate_size_per_partition_padded,
            local_offset,
            local_count,
            k.routed_scaling_factor,
            self.routing_method.routing_method_type,
            do_finalize=k.do_finalize,
            topk_weights=k.token_final_scales,
            topk_ids=k.token_selected_experts,
            valid_hidden_size=self.hidden_size,
            valid_intermediate_size=getattr(
                self.quant_method, "intermediate_size_per_partition_lean", None
            ),
            gated_act_type=act_type,
            output=k.moe_output,
            # Pass that to the autotuner so the top bucket profiles per-expert load at runtime scale.
            tune_max_num_tokens=self.max_num_tokens,
            use_dp=self.use_dp,
            prerouted=prerouted,
            decode_tuning=self.decode_tuning,
            decode_engine_state=self.decode_engine_state,
            lamport_fc2_out=ctx.lamport_fc2_out,
            decode_early_release_rows=self.decode_early_release_rows,
            decode_spare_sms=self._concurrent_sm_reserve,
            routing_tables=ctx.routing_tables,
            cute_fc2_rows=self.cute_fc2_rows,
            sm103_lowm_moe_rows=self.sm103_lowm_moe_rows,
            dynamic_experts=dynamic_experts,
            sm103_draft_moe=self.sm103_draft_moe,
        )

        if not k.do_finalize:
            if k.token_final_scales is not None and prerouted is None:
                # With routing weights passed in, the runner combines with those and leaves its
                # own expert_weights output unwritten: hand the caller the ones it used.
                outputs = [outputs[0], k.token_final_scales, outputs[2]]
            if ctx.routing_tables is not None:
                # The runner ran on the tables when its permutation is an empty [0, tile]
                # placeholder naming the tile whose table holds it; else it routed itself.
                used = outputs[2].shape[1] if outputs[2].numel() == 0 else None
                self.ran_on_routing_tables(k.x.shape[0], used)
                if used is not None:
                    tables = ctx.routing_tables
                    permutation = tables.tables[tables.tiles.index(used), 0]
                    weights = outputs[1]
                    outputs = [
                        outputs[0],
                        weights,
                        permutation[: weights.numel()].view(weights.shape),
                    ]
            return self._unfinalized(outputs)

        # When output is provided, use it directly as the result
        final_hidden_states = k.moe_output if k.moe_output is not None else outputs
        assert isinstance(final_hidden_states, torch.Tensor)
        # Slice output if it was padded (only needed when moe_output is not provided)
        if k.moe_output is None and final_hidden_states.shape[1] > self.hidden_size:
            final_hidden_states = final_hidden_states[:, : self.hidden_size].contiguous()
        return final_hidden_states


class TRTLLMGenNvfp4Base(TRTLLMGenFp4BlockScaleBase):
    """NVFP4 weights and activations, group-16 block scales."""

    supports_gptoss_style = True

    def supports_unfinalized_output(self) -> bool:
        """Only eager calls can consume the runtime layout of the NVFP4 FC2 rows."""
        return not (is_torch_compiling() or torch.compiler.is_compiling())

    def validate_compiled_unfinalized_output(self) -> None:
        raise NotImplementedError(
            "Unfinalized packed NVFP4 MoE is eager-only. The runtime tactic and routing "
            "determine the FC2 layout. Use do_finalize=True or disable torch.compile."
        )

    # Group size of the ``Bmm_E2m1_E2m1E2m1_..._siTuGlu_*`` cubins. Whether a
    # leaf may reach them is ``supports_situ``, declared on the leaf because it
    # also depends on the op backend calling them.
    situ_scaling_vector_size = 16

    def _situ_tp_weight_alignment(self) -> int:
        """Whole group-16 scale groups per rank, not the storage alignment.

        The resolved 32/128/256 is where the loader pads each logical shard to,
        which it does per shard after slicing. What TP has to preserve is the
        scaling vector.
        """
        return NVFP4TRTLLMGenFusedMoEMethod.scaling_vector_size

    def _get_quant_method(self) -> NVFP4TRTLLMGenFusedMoEBaseMethod:
        # SiTu fills the act_alpha/act_beta slots from create_weights, which
        # runs after this, so keying off the tensor would make the method
        # depend on *when* it is asked for.
        # The gate and up shards fill each 128-row scale-shuffle tile half and half, and the down
        # projection's K takes whole 4-column scale atoms: 64 rows per shard serve both.
        needs_padded_method = (
            self.intermediate_size_per_partition % 64 != 0
            or self.act_alpha is not None
            or self.activation_type
            in (
                ActivationType.SiTu,
                ActivationType.Relu2,
                ActivationType.Silu,
            )
        )
        return (
            NVFP4TRTLLMGenFusedMoEMethod()
            if needs_padded_method
            else NVFP4TRTLLMGenFusedMoEBaseMethod()
        )

    def quantize_input(
        self,
        x: torch.Tensor | Fp4QuantizedTensor | MxFp8QuantizedTensor,
        post_quant_comm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(x, Fp4QuantizedTensor):
            assert not x.is_sf_swizzled, (
                "Fp4QuantizedTensor should not be swizzled before communication"
            )
            x_row = x.shape[0]
            x, x_sf = x.fp4_tensor, x.scaling_factor
        elif isinstance(x, MxFp8QuantizedTensor):
            assert not x.is_sf_swizzled, (
                "MxFp8QuantizedTensor should not be swizzled before communication"
            )
            x_row = x.shape[0]
            x, x_sf = x.fp8_tensor, x.scaling_factor
        else:
            # Apply pre_quant_scale if it exists (for NVFP4_AWQ)
            # fc31_act_scale shape: (1, hidden_size)
            # x shape: (num_tokens, hidden_size)
            if hasattr(self, "fc31_act_scale") and self.fc31_act_scale is not None:
                x = x * self.fc31_act_scale

            pad_size = self.w3_w1_weight.shape[-1] * 2 - x.shape[-1]
            if pad_size > 0:
                x = torch.nn.functional.pad(x, (0, pad_size))

            x_row = x.shape[0]
            x, x_sf = self.op_backend.fp4_quantize(
                x, self.fc31_input_scale, self.scaling_vector_size, False, False
            )
        # All three branches produce scales today, but the W4A16 sibling
        # returns ``None`` here, so the absence is passed through.
        return x, None if x_sf is None else x_sf.view(x_row, -1)


class TRTLLMGenW4a16Mxfp4Base(TRTLLMGenFp4BlockScaleBase):
    """MXFP4 weights, bfloat16 activations."""

    supports_gptoss_style = True
    needs_zero_expert_bias = True

    def _get_quant_method(self) -> object:
        return W4A16MXFP4TRTLLMGenFusedMoEMethod()

    def quantize_input(
        self, x: torch.Tensor, post_quant_comm: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Weight-only: the activation is padded to the packed weight width and
        # stays bfloat16, so there is no scaling factor to hand back.
        pad_size = self.w3_w1_weight.shape[-1] * 2 - x.shape[-1]
        return torch.nn.functional.pad(x, (0, pad_size)), None


class TRTLLMGenW4a8Mxfp4Mxfp8Base(TRTLLMGenFp4BlockScaleBase):
    """MXFP4 weights, MXFP8 activations, group-32 block scales."""

    supports_gptoss_style = True
    # Group size of the ``Bmm_MxE4m3_MxE2m1MxE4m3_..._siTuGlu_*`` cubins; see
    # ``TRTLLMGenNvfp4Base`` on why ``supports_situ`` is not set alongside it.
    situ_scaling_vector_size = 32
    needs_zero_expert_bias = True

    def _situ_tp_weight_alignment(self) -> int:
        """Whole group-32 scale groups per rank; the loader pads to 128 itself."""
        return W4A8MXFP4MXFP8TRTLLMGenFusedMoEMethod.scaling_vector_size

    def _get_quant_method(self) -> object:
        return W4A8MXFP4MXFP8TRTLLMGenFusedMoEMethod()

    def quantize_input(
        self, x: torch.Tensor, post_quant_comm: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x, x_sf = self.op_backend.mxfp8_quantize(
            x, False, alignment=self.quant_method.input_hidden_alignment
        )
        return x, x_sf.view(x.shape[0], -1)
