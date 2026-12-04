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

"""Kernel entry points for the TRTLLM-Gen MoE leaves.

The unquantized, NVFP4, FP8 block-scale, W4A16_MXFP4 and W4A8_MXFP4_MXFP8
leaves run on :class:`TRTLLMOpBackend`, the in-tree ``trtllm`` ops, which
validates SiTu inputs and picks between the NVFP4 and MXFP4 runners. The
W4A8_NVFP4_FP8 and W4A8_MXFP4_FP8 leaves bypass this module and call their
``torch.ops.trtllm`` runners directly, so a check added here does not reach
them. A method the backend does not implement raises ``NotImplementedError``
from :class:`MoEOpBackend`.

Follow-up (TRTLLM-16387): this is a vtable, not a factory. Every leaf has the
same provider, so ``get_op_backend(self.provider)`` is a constant of the leaf
class, settled by the leaf's identity before this object is built. Collapsing
the two means giving the provider one class that holds these methods and
having a leaf inherit it, which touches every kernel call site.
"""

from typing import Dict, List, Optional, Tuple, Type, Union

import torch

from tensorrt_llm._torch.moe.core.trtllm_gen import launcher
from tensorrt_llm._torch.utils import ActType_TrtllmGen

from .impl_contract import EngineRouting, MoERoutingTables, PreroutedRouting

# Global registry for MoE backends
_MOE_OP_BACKEND_REGISTRY: Dict[str, Type["MoEOpBackend"]] = {}


def register_op_backend(name: str):
    """Decorator to register a MoE op backend class."""

    def decorator(cls: Type["MoEOpBackend"]) -> Type["MoEOpBackend"]:
        _MOE_OP_BACKEND_REGISTRY[name] = cls
        return cls

    return decorator


def get_op_backend(name: str) -> "MoEOpBackend":
    """Get a registered backend instance by name."""
    if name not in _MOE_OP_BACKEND_REGISTRY:
        raise ValueError(
            f"Unknown op backend '{name}'. Available: {list(_MOE_OP_BACKEND_REGISTRY.keys())}"
        )
    return _MOE_OP_BACKEND_REGISTRY[name]()


class MoEOpBackend:
    """
    Base class for MoE Op backend operations.

    All backend-specific operations are accessed through this unified interface.
    Subclasses register themselves using the @register_op_backend decorator.
    """

    # ==================== Quantization Operations ====================

    def fp4_quantize(
        self,
        input: torch.Tensor,
        global_scale: Optional[torch.Tensor] = None,
        sf_vec_size: int = 16,
        sf_use_ue8m0: bool = False,
        is_sf_swizzled_layout: bool = True,
        is_sf_8x4_layout: bool = False,
        enable_pdl: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize tensor to FP4 format."""
        raise NotImplementedError

    def mxfp8_quantize(
        self,
        input: torch.Tensor,
        is_sf_swizzled_layout: bool = True,
        alignment: int = 32,
        enable_pdl: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize tensor to MXFP8 format."""
        raise NotImplementedError

    # ==================== MoE Runner Operations ====================

    def run_fp8_block_scale_moe(
        self,
        router_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        num_experts: int,
        top_k: int,
        num_fused_shared_experts: Optional[int],
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        gated_act_type: int = 0,
        gemm1_clamp_limit: Optional[float] = None,
        output: Optional[torch.Tensor] = None,
        use_shuffled_weight: bool = False,
        weight_layout: int = 0,
        enable_pdl: Optional[bool] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> torch.Tensor:
        """Run FP8 block scale MoE computation."""
        raise NotImplementedError

    def run_fp4_block_scale_moe(
        self,
        router_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_bias: Optional[torch.Tensor],
        gemm1_alpha: Optional[torch.Tensor],
        gemm1_beta: Optional[torch.Tensor],
        gemm1_clamp_limit: Optional[torch.Tensor],
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        gemm2_bias: Optional[torch.Tensor],
        output1_scale_scalar: Optional[torch.Tensor],
        output1_scale_gate_scalar: Optional[torch.Tensor],
        output2_scale_scalar: Optional[torch.Tensor],
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        do_finalize: bool,
        topk_weights: Optional[torch.Tensor],
        topk_ids: Optional[torch.Tensor],
        valid_hidden_size: Optional[int] = None,
        valid_intermediate_size: Optional[int] = None,
        enable_pdl: Optional[bool] = None,
        gated_act_type: int = 0,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
        prerouted: Optional[PreroutedRouting] = None,
        decode_tuning: bool = False,
        decode_engine_state: Optional[torch.Tensor] = None,
        lamport_fc2_out: Optional[torch.Tensor] = None,
        decode_early_release_rows: int = 0,
        decode_spare_sms: int = 0,
        routing_tables: Optional[MoERoutingTables] = None,
        cute_fc2_rows: int = 0,
        dynamic_experts: int = 0,
        use_shared_nvfp4_launcher: bool = False,
    ) -> List[torch.Tensor]:
        """Run FP4 block scale MoE computation. ``prerouted``: routing the caller
        computed (native op backend only). ``decode_tuning``: the native NVFP4 op
        tunes for the model's decode steps and runs its decode kernels
        (``FP4BlockScaleMoERunner``); ``decode_engine_state`` /
        ``lamport_fc2_out`` / ``decode_early_release_rows`` /
        ``decode_spare_sms``: see ``fp4_block_scale_moe_decode_runner``.
        ``routing_tables`` replace the kernel's routing pass for tactics of their tiles
        (calls without the decode kernels only). ``cute_fc2_rows``: the model's
        ``MoEDecodeOptions.cute_fc2_rows`` for the native NVFP4 op.
        ``dynamic_experts`` > 0: the per-expert inputs hold that many experts, of which
        ``[local_expert_offset, local_expert_offset + local_num_experts)`` is this rank's static
        slot range, and ``routing_tables`` assign this call's share of all of them.
        """
        raise NotImplementedError

    def run_bf16_moe(
        self,
        router_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm2_weights: torch.Tensor,
        num_experts: int,
        top_k: int,
        n_group: Optional[int],
        topk_group: Optional[int],
        intermediate_size: int,
        local_expert_offset: int,
        local_num_experts: int,
        routed_scaling_factor: Optional[float],
        routing_method_type: int,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        gated_act_type: int = 0,
        output: Optional[torch.Tensor] = None,
        do_finalize: bool = True,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Run unquantized BF16 MoE on BlockMajorK-shuffled weights.

        Returns the output tensor (``output`` itself when given) with
        ``do_finalize``, else the unfinalized
        ``[gemm2_output, expert_weights, expanded_idx_to_permuted_idx]``.
        """
        raise NotImplementedError


# ==================== TRTLLM Backend ====================
@register_op_backend("trtllm")
class TRTLLMOpBackend(MoEOpBackend):
    """TRTLLM native op backend implementation."""

    def __init__(self):
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

        from .communication.nvlink_two_sided import MnnvlMoe

        self._MnnvlMemory = MnnvlMemory
        self._MnnvlMoe = MnnvlMoe

    # Quantization
    def fp4_quantize(
        self,
        input: torch.Tensor,
        global_scale: Optional[torch.Tensor] = None,
        sf_vec_size: int = 16,
        sf_use_ue8m0: bool = False,
        is_sf_swizzled_layout: bool = True,
        is_sf_8x4_layout: bool = False,
        enable_pdl: Optional[bool] = None,
    ):
        return torch.ops.trtllm.fp4_quantize(
            input, global_scale, sf_vec_size, sf_use_ue8m0, is_sf_swizzled_layout
        )

    def mxfp8_quantize(
        self,
        input: torch.Tensor,
        is_sf_swizzled_layout: bool = True,
        alignment: int = 32,
        enable_pdl: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.mxfp8_quantize(input, is_sf_swizzled_layout, alignment=alignment)

    # MoE Runners
    def run_fp8_block_scale_moe(
        self,
        router_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        num_experts,
        top_k,
        num_fused_shared_experts,
        n_group,
        topk_group,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        topk_weights=None,
        topk_ids=None,
        gated_act_type=0,
        gemm1_clamp_limit=None,
        output=None,
        use_shuffled_weight=False,
        weight_layout=0,
        enable_pdl=None,
        tune_max_num_tokens=8192,
        use_dp=False,
    ):
        return torch.ops.trtllm.fp8_block_scale_moe_runner(
            router_logits,
            routing_bias,
            hidden_states,
            hidden_states_scale,
            gemm1_weights,
            gemm1_weights_scale,
            gemm2_weights,
            gemm2_weights_scale,
            num_experts,
            top_k,
            num_fused_shared_experts,
            n_group,
            topk_group,
            intermediate_size,
            local_expert_offset,
            local_num_experts,
            routed_scaling_factor,
            routing_method_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            act_type=gated_act_type,
            gemm1_clamp_limit=gemm1_clamp_limit,
            output=output,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp,
        )

    def run_fp4_block_scale_moe(
        self,
        router_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm1_bias,
        gemm1_alpha,
        gemm1_beta,
        gemm1_clamp_limit,
        gemm2_weights,
        gemm2_weights_scale,
        gemm2_bias,
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        do_finalize=True,
        topk_weights=None,
        topk_ids=None,
        valid_hidden_size=None,
        valid_intermediate_size=None,
        enable_pdl=None,
        gated_act_type=0,
        output=None,
        tune_max_num_tokens=8192,
        use_dp=False,
        prerouted=None,
        decode_tuning=False,
        decode_engine_state=None,
        lamport_fc2_out=None,
        decode_early_release_rows=0,
        decode_spare_sms=0,
        routing_tables=None,
        cute_fc2_rows=0,
        dynamic_experts=0,
        use_shared_nvfp4_launcher=False,
    ):
        # The native runners take the block scales as one flat linear-layout
        # tensor (``fp4BlockScaleMoe.cpp`` checks ``dim() == 1``); the
        # framework hands them over token-major 2-D as ``quantize_input``
        # produced them. Flattening is this provider's ABI detail.
        if hidden_states_scale is not None:
            hidden_states_scale = hidden_states_scale.flatten()
        hidden_size = gemm1_weights.shape[-1] * 2
        if gated_act_type == int(ActType_TrtllmGen.SiTu):
            # Fused SiTu FC1 cubins exist for two input formats: NVFP4
            # (group-16 scales, packed-FP4 activations) and MXFP4 (group-32
            # scales, MXFP8 activations). Key off the gemm1 scale group size
            # exactly as the op dispatch below does, so the diagnostics
            # describe the path the request will actually take.
            is_nvfp4 = (
                gemm1_weights_scale is not None
                and gemm1_weights_scale.shape[-1] == hidden_size // 16
            )
            is_mxfp4 = (
                gemm1_weights_scale is not None
                and gemm1_weights_scale.shape[-1] == hidden_size // 32
            )
            if is_nvfp4:
                if hidden_states.dtype != torch.uint8 or hidden_states_scale is None:
                    raise ValueError(
                        "TRTLLM-Gen SiTu on NVFP4 expects packed-FP4 (uint8) "
                        "activations with block scales, got "
                        f"dtype={hidden_states.dtype}, "
                        f"has_scale={hidden_states_scale is not None}."
                    )
                # The NVFP4 op takes no valid_hidden_size/valid_intermediate_size;
                # padding is absorbed by the padded weight buffers and the
                # caller slices the output back down.
            elif is_mxfp4:
                if hidden_states.dtype != torch.float8_e4m3fn or hidden_states_scale is None:
                    raise ValueError(
                        "TRTLLM-Gen SiTu on MXFP4 expects dynamically quantized "
                        "MXFP8 activations with block scales, got "
                        f"dtype={hidden_states.dtype}, "
                        f"has_scale={hidden_states_scale is not None}."
                    )
                if valid_hidden_size is None or valid_intermediate_size is None:
                    raise ValueError(
                        "TRTLLM-Gen SiTu requires valid hidden and intermediate "
                        "sizes for padded MXFP4 weights."
                    )
            else:
                got = None if gemm1_weights_scale is None else tuple(gemm1_weights_scale.shape)
                raise ValueError(
                    "TRTLLM-Gen SiTu requires NVFP4 (group-16) or MXFP4 "
                    f"(group-32) gemm1 weight scales for hidden_size={hidden_size}, "
                    f"got gemm1_weights_scale shape {got}."
                )
            if gemm1_alpha is None or gemm1_beta is None:
                raise ValueError(
                    "TRTLLM-Gen SiTu requires per-local-expert alpha and beta tensors."
                )
            for name, value in (("gemm1_alpha", gemm1_alpha), ("gemm1_beta", gemm1_beta)):
                if (
                    value.dtype != torch.float32
                    or not value.is_contiguous()
                    or value.numel() != local_num_experts
                ):
                    raise ValueError(
                        f"{name} must be contiguous float32 with {local_num_experts} elements."
                    )
            if gemm1_clamp_limit is not None:
                raise ValueError("TRTLLM-Gen SiTu does not use gemm1_clamp_limit.")

        if hidden_states.dtype == torch.uint8 or hidden_states.dtype == torch.float8_e4m3fn:
            if (
                gemm1_weights_scale is not None
                and gemm1_weights_scale.shape[-1] == hidden_size // 16
            ):
                # nvfp4; calls that take the decode kernels' buffers go to the op that declares their writes
                decode_call = (
                    decode_tuning
                    or decode_engine_state is not None
                    or lamport_fc2_out is not None
                    or isinstance(prerouted, EngineRouting)
                )
                hs_scale = (
                    None
                    if hidden_states_scale is None
                    else (
                        hidden_states_scale
                        if hidden_states_scale.dtype is torch.float8_e4m3fn
                        else hidden_states_scale.view(torch.float8_e4m3fn)
                    )
                )
                w1_scale = (
                    gemm1_weights_scale
                    if gemm1_weights_scale.dtype is torch.float8_e4m3fn
                    else gemm1_weights_scale.view(torch.float8_e4m3fn)
                )
                w2_scale = (
                    gemm2_weights_scale
                    if gemm2_weights_scale.dtype is torch.float8_e4m3fn
                    else gemm2_weights_scale.view(torch.float8_e4m3fn)
                )
                if decode_call:
                    if routing_tables is not None or dynamic_experts:
                        raise ValueError(
                            "routing tables and dynamic experts do not combine with the decode kernels"
                        )
                    outputs = torch.ops.trtllm.fp4_block_scale_moe_decode_runner(
                        router_logits,
                        routing_bias,
                        hidden_states,
                        hs_scale,
                        gemm1_weights,
                        w1_scale,
                        gemm1_bias,
                        gemm1_alpha,
                        gemm1_beta,
                        gemm1_clamp_limit,
                        gemm2_weights,
                        w2_scale,
                        gemm2_bias,
                        output1_scale_scalar,
                        output1_scale_gate_scalar,
                        output2_scale_scalar,
                        num_experts,
                        top_k,
                        n_group,
                        topk_group,
                        intermediate_size,
                        local_expert_offset,
                        local_num_experts,
                        routed_scaling_factor,
                        routing_method_type,
                        do_finalize,
                        gated_act_type,
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        output=output,
                        tune_max_num_tokens=tune_max_num_tokens,
                        use_dp=use_dp,
                        prerouted_tables=None if prerouted is None else prerouted.tables,
                        prerouted_ids=None if prerouted is None else prerouted.topk_ids,
                        prerouted_weights=None if prerouted is None else prerouted.topk_weights,
                        prerouted_tactic=None if prerouted is None else prerouted.tactic,
                        prerouted_candidates=(
                            prerouted.candidates if isinstance(prerouted, EngineRouting) else None
                        ),
                        decode_tuning=decode_tuning,
                        decode_engine_state=decode_engine_state,
                        lamport_fc2_out=lamport_fc2_out,
                        decode_early_release_rows=decode_early_release_rows,
                        decode_spare_sms=decode_spare_sms,
                    )
                elif (
                    use_shared_nvfp4_launcher
                    and prerouted is None
                    and routing_tables is None
                    and not cute_fc2_rows
                    and not dynamic_experts
                ):
                    outputs = launcher.run_fp4_block_scale_moe(
                        router_logits,
                        routing_bias,
                        hidden_states,
                        hs_scale,
                        gemm1_weights,
                        w1_scale,
                        gemm1_bias,
                        gemm1_alpha,
                        gemm1_beta,
                        gemm1_clamp_limit,
                        gemm2_weights,
                        w2_scale,
                        gemm2_bias,
                        output1_scale_scalar,
                        output1_scale_gate_scalar,
                        output2_scale_scalar,
                        num_experts,
                        top_k,
                        n_group,
                        topk_group,
                        intermediate_size,
                        local_expert_offset,
                        local_num_experts,
                        routed_scaling_factor,
                        routing_method_type,
                        do_finalize,
                        gated_act_type,
                        topk_weights,
                        topk_ids,
                        output,
                        tune_max_num_tokens,
                        use_dp,
                    )
                else:
                    fp4_op = (
                        launcher.run_fp4_block_scale_moe
                        if use_shared_nvfp4_launcher
                        else torch.ops.trtllm.fp4_block_scale_moe_runner
                    )
                    op_kwargs = dict(
                        routing_tables=None if routing_tables is None else routing_tables.tables,
                        routing_tiles=None
                        if routing_tables is None
                        else list(routing_tables.tiles),
                        routing_max_ctas=0 if routing_tables is None else routing_tables.max_ctas,
                        cute_fc2_rows=cute_fc2_rows,
                        dynamic_experts=dynamic_experts,
                    )
                    if not use_shared_nvfp4_launcher:
                        op_kwargs["decode_tuning"] = decode_tuning
                    outputs = fp4_op(
                        router_logits,
                        routing_bias,
                        hidden_states,
                        hs_scale,
                        gemm1_weights,
                        w1_scale,
                        gemm1_bias,
                        gemm1_alpha,
                        gemm1_beta,
                        gemm1_clamp_limit,
                        gemm2_weights,
                        w2_scale,
                        gemm2_bias,
                        output1_scale_scalar,
                        output1_scale_gate_scalar,
                        output2_scale_scalar,
                        num_experts,
                        top_k,
                        n_group,
                        topk_group,
                        intermediate_size,
                        local_expert_offset,
                        local_num_experts,
                        routed_scaling_factor,
                        routing_method_type,
                        do_finalize=do_finalize,
                        act_type=gated_act_type,
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        output=output,
                        tune_max_num_tokens=tune_max_num_tokens,
                        use_dp=use_dp,
                        prerouted_tables=None if prerouted is None else prerouted.tables,
                        prerouted_ids=None if prerouted is None else prerouted.topk_ids,
                        prerouted_weights=None if prerouted is None else prerouted.topk_weights,
                        prerouted_tactic=None if prerouted is None else prerouted.tactic,
                        **op_kwargs,
                    )
                if not do_finalize:
                    if lamport_fc2_out is not None and outputs[0].numel() == 0:
                        # The op's ABI for rows it wrote into the Lamport buffer
                        # (decode_moe.rows_in_lamport): an empty first output.
                        outputs = [lamport_fc2_out, *outputs[1:]]
                    if prerouted is not None:
                        # The op returns the FC2 rows; the top-k weights and the
                        # expanded -> permuted index (head of the tables) are ours.
                        num_tokens = prerouted.topk_ids.shape[0]
                        outputs = [
                            outputs[0],
                            prerouted.topk_weights,
                            prerouted.tables[: num_tokens * top_k].view(num_tokens, top_k),
                        ]
                    return outputs
                else:
                    final_hidden_states = outputs[0]
                    return final_hidden_states
            elif (
                gemm1_weights_scale is not None
                and gemm1_weights_scale.shape[-1] == hidden_size // 32
            ):
                # mxfp4
                return torch.ops.trtllm.mxe4m3_mxe2m1_block_scale_moe_runner(
                    router_logits,
                    routing_bias,
                    hidden_states,
                    hidden_states_scale,
                    gemm1_weights,
                    gemm1_weights_scale,
                    gemm1_bias,
                    gemm1_alpha,
                    gemm1_beta,
                    gemm1_clamp_limit,
                    gemm2_weights,
                    gemm2_weights_scale,
                    gemm2_bias,
                    num_experts,
                    top_k,
                    n_group,
                    topk_group,
                    intermediate_size,
                    valid_hidden_size,
                    valid_intermediate_size,
                    local_expert_offset,
                    local_num_experts,
                    routed_scaling_factor,
                    routing_method_type,
                    gated_act_type,
                    topk_weights,
                    topk_ids,
                    output=output,
                    tune_max_num_tokens=tune_max_num_tokens,
                    use_dp=use_dp,
                )

        elif hidden_states.dtype == torch.bfloat16:
            return torch.ops.trtllm.bf16_mxe2m1_block_scale_moe_runner(
                router_logits,
                routing_bias,
                hidden_states,
                gemm1_weights,
                gemm1_weights_scale,
                gemm1_bias,
                gemm1_alpha,
                gemm1_beta,
                gemm1_clamp_limit,
                gemm2_weights,
                gemm2_weights_scale,
                gemm2_bias,
                num_experts,
                top_k,
                n_group,
                topk_group,
                intermediate_size,
                valid_hidden_size,
                valid_intermediate_size,
                local_expert_offset,
                local_num_experts,
                routed_scaling_factor,
                routing_method_type,
                act_type=gated_act_type,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=output,
                tune_max_num_tokens=tune_max_num_tokens,
                use_dp=use_dp,
            )

    def run_bf16_moe(
        self,
        router_logits,
        routing_bias,
        hidden_states,
        gemm1_weights,
        gemm2_weights,
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        topk_weights=None,
        topk_ids=None,
        gated_act_type=0,
        output=None,
        do_finalize=True,
        tune_max_num_tokens=8192,
        use_dp=False,
    ):
        outputs = torch.ops.trtllm.bf16_moe_runner(
            router_logits,
            routing_bias,
            hidden_states,
            gemm1_weights,
            gemm2_weights,
            num_experts,
            top_k,
            n_group,
            topk_group,
            intermediate_size,
            local_expert_offset,
            local_num_experts,
            routed_scaling_factor,
            routing_method_type,
            do_finalize,
            act_type=gated_act_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp,
        )
        if not do_finalize:
            return outputs
        # With ``output`` the op writes in place and returns a placeholder.
        return output if output is not None else outputs[0]
