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

"""Common entry point for the regular TRTLLM-Gen NVFP4 MoE custom op."""

from collections.abc import Callable

import torch

from tensorrt_llm._torch.utils import ActType_TrtllmGen

_TRTLLM_OPS = torch.ops.trtllm
_CACHED_PACKET: object | None = None
_CACHED_OVERLOAD: Callable[..., list[torch.Tensor]] | None = None


def _resolve_fp4_moe_op() -> Callable[..., list[torch.Tensor]]:
    global _CACHED_PACKET, _CACHED_OVERLOAD
    packet = _TRTLLM_OPS.fp4_block_scale_moe_runner
    if packet is _CACHED_PACKET and _CACHED_OVERLOAD is not None:
        return _CACHED_OVERLOAD
    overload = getattr(packet, "default", None)
    if isinstance(packet, torch._ops.OpOverloadPacket) and callable(overload):
        _CACHED_PACKET = packet
        _CACHED_OVERLOAD = overload
        return overload
    return packet


def run_fp4_block_scale_moe(
    routing_logits: torch.Tensor | None,
    routing_bias: torch.Tensor | None,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor | None,
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm1_bias: torch.Tensor | None,
    gemm1_alpha: torch.Tensor | None,
    gemm1_beta: torch.Tensor | None,
    gemm1_clamp_limit: torch.Tensor | None,
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    gemm2_bias: torch.Tensor | None,
    output1_scale_scalar: torch.Tensor,
    output1_scale_gate_scalar: torch.Tensor,
    output2_scale_scalar: torch.Tensor,
    num_experts: int,
    top_k: int,
    n_group: int | None,
    topk_group: int | None,
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    routed_scaling_factor: float | None,
    routing_method_type: int,
    do_finalize: bool,
    act_type: int = ActType_TrtllmGen.SwiGlu.value,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    tune_max_num_tokens: int = 8192,
    use_dp: bool = False,
    *,
    prerouted_tables: torch.Tensor | None = None,
    prerouted_ids: torch.Tensor | None = None,
    prerouted_weights: torch.Tensor | None = None,
    prerouted_tactic: list[int] | None = None,
    routing_tables: torch.Tensor | None = None,
    routing_tiles: list[int] | None = None,
    routing_max_ctas: int = 0,
    cute_fc2_rows: int = 0,
    dynamic_experts: int = 0,
) -> list[torch.Tensor]:
    """Launch the regular op over packed weights and final per-slot scales.

    Activations are [T, H/2] packed FP4 bytes with a flat e4m3fn scale tensor.
    FC1 and FC2 weights store packed FP4 bytes in local expert slot order.
    Each weight block scale covers 16 logical values and uses the kernel's
    packed e4m3fn layout. Precomputed top-k routing takes [T, top_k] int32
    global slot IDs and BF16 combine weights.

    A finalized call returns a one-tensor list. Its element is the [T, H] BF16
    result, or an empty tensor when the caller supplied an output buffer.
    Unfinalized calls return local expert rows with any routing metadata
    produced by the selected mode.
    """
    op = (
        _CACHED_OVERLOAD
        if _CACHED_OVERLOAD is not None and _TRTLLM_OPS.fp4_block_scale_moe_runner is _CACHED_PACKET
        else _resolve_fp4_moe_op()
    )
    if (
        prerouted_tables is None
        and routing_tables is None
        and not cute_fc2_rows
        and not dynamic_experts
        and prerouted_ids is None
        and prerouted_weights is None
        and prerouted_tactic is None
        and routing_tiles is None
        and not routing_max_ctas
    ):
        return op(
            routing_logits,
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
            do_finalize,
            act_type,
            topk_weights,
            topk_ids,
            output,
            tune_max_num_tokens,
            use_dp,
        )
    return op(
        routing_logits,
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
        do_finalize,
        act_type,
        topk_weights,
        topk_ids,
        output,
        tune_max_num_tokens,
        use_dp,
        prerouted_tables,
        prerouted_ids,
        prerouted_weights,
        prerouted_tactic,
        False,
        routing_tables,
        routing_tiles,
        routing_max_ctas=routing_max_ctas,
        cute_fc2_rows=cute_fc2_rows,
        dynamic_experts=dynamic_experts,
    )
