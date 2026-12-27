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
"""NVFP4 grouped experts on sorted routes or count-native DeepEP input."""

from collections.abc import Callable
from contextlib import nullcontext

import torch

from tensorrt_llm._torch.utils import ActivationType

from ...output import clear_output_during_fc1
from ...routing import MoeSortOutputs
from ...weights import NvFp4WeightView


def grouped_gemm_nvfp4_experts(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    weights: NvFp4WeightView,
    fc2_input_scale: torch.Tensor,
    sort_outputs: MoeSortOutputs,
    token_final_scales: torch.Tensor | None,
    moe_output: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    tile_size: int,
    ep_size: int,
    activation_type: ActivationType,
    use_rubin: bool,
    situ_beta: float | None = None,
    situ_linear_beta: float | None = None,
    swiglu_limit: float = float("inf"),
    memset_stream: torch.cuda.Stream | None = None,
    main_event: torch.cuda.Event | None = None,
    memset_event: torch.cuda.Event | None = None,
    wait_for_input: Callable[[], None] | None = None,
    enable_alltoall: bool = False,
    fused_finalize: bool = True,
    fc1_zero: bool = False,
    expert_counts: torch.Tensor | None = None,
    expert_capacity: int = 0,
    weights_evict_first_max_tokens: int | None = None,
) -> torch.Tensor:
    """Gather and run FC1, then scatter the weighted FC2 result into `moe_output`.

    A side stream can clear the output concurrently with FC1. When FC1 uses
    compact DeepEP counts, its metadata slots all refer to the counts tensor.
    """
    # Input quantization can overlap routing and the output clear until FC1 reads the input.
    clear = (
        clear_output_during_fc1(
            moe_output,
            sort_outputs,
            tile_size,
            top_k,
            ep_size,
            enable_alltoall,
            memset_stream,
            main_event,
            memset_event,
            expert_counts=expert_counts,
            expert_capacity=expert_capacity,
        )
        if fused_finalize and not fc1_zero
        else nullcontext()
    )
    with clear:
        geometry = dict(
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=weights.expert_size_per_partition,
            local_expert_offset=weights.slot_start,
            tile_size=tile_size,
        )
        tile_bounds = dict(
            tile_idx_to_group_idx=sort_outputs.tile_idx_to_expert_idx,
            tile_idx_to_mn_limit=sort_outputs.tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=sort_outputs.permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=sort_outputs.num_non_exiting_tiles,
        )
        # Fused gather + GEMM + activation + quantize for FC1.
        # For gated (SwiGLU): weights are interleaved [up, gate], output is N/2.
        # For non-gated (Relu2): weights are plain, output is N.
        gather_act_op = (
            torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin
            if use_rubin
            else torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_blackwell
        )

        gather_act_kwargs = dict(
            input=x.view(torch.float4_e2m1fn_x2),
            weight=weights.w3_w1_weight.view(torch.float4_e2m1fn_x2),
            input_scale=x_sf.view(torch.uint8),
            weight_scale=weights.fc1_weight_scale.view(torch.uint8),
            alpha=weights.fc1_global_scale,
            **tile_bounds,
            global_sf=fc2_input_scale,
            **geometry,
        )
        if expert_counts is not None:
            gather_act_kwargs["expert_counts"] = expert_counts
            gather_act_kwargs["expert_capacity"] = expert_capacity
        if use_rubin:
            gather_act_kwargs["output_tensor"] = None
            gather_act_kwargs["output_sf_tensor"] = None
        gather_act_kwargs["activation_type"] = activation_type
        if activation_type == ActivationType.SiTu:
            gather_act_kwargs["situ_beta"] = situ_beta
            gather_act_kwargs["situ_linear_beta"] = situ_linear_beta
        # The clamp is a SwiGLU-only constant: Relu2 layers materialize
        # act_clamp as +inf, and the kernels reject a finite limit on any
        # other activation, so only SwiGLU layers forward it.
        if activation_type == ActivationType.Swiglu:
            gather_act_kwargs["swiglu_limit_scalar"] = swiglu_limit

        if wait_for_input is not None:
            wait_for_input()
        if fc1_zero:
            gather_act_op = (
                torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_zero_blackwell
            )
            gather_act_kwargs["zero_out"] = moe_output
            gather_act_kwargs["activation_type"] = int(activation_type)
        x, x_sf = gather_act_op(**gather_act_kwargs)

    if fused_finalize:
        # FC2: Grouped GEMM + Finalize (scatter-add) fusion
        finalize_inplace_op = (
            torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_inplace_rubin
            if use_rubin
            else torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_inplace_blackwell
        )

        finalize_inplace_kwargs = dict(
            input=x.view(torch.float4_e2m1fn_x2),
            weight=weights.w2_weight.view(torch.float4_e2m1fn_x2),
            input_scale=x_sf.view(torch.uint8),
            weight_scale=weights.fc2_weight_scale.view(torch.uint8),
            alpha=weights.fc2_global_scale,
            output=moe_output,
            **tile_bounds,
            token_final_scales=token_final_scales,
            **geometry,
            output_dtype=torch.bfloat16,
        )
        if use_rubin:
            # The Rubin op has no count-native variant.
            if expert_counts is not None:
                raise NotImplementedError(
                    "Count-native DeepEP expert metadata is not supported "
                    "by the Rubin (SM107) fused-finalize grouped GEMM."
                )
        else:
            finalize_inplace_kwargs["expert_counts"] = expert_counts
            finalize_inplace_kwargs["expert_capacity"] = expert_capacity
            if weights_evict_first_max_tokens is not None:
                finalize_inplace_kwargs["weights_evict_first"] = (
                    moe_output.size(0) <= weights_evict_first_max_tokens
                )
                finalize_inplace_kwargs["weights_evict_first_max_tokens"] = (
                    weights_evict_first_max_tokens
                )

        finalize_inplace_op(**finalize_inplace_kwargs)
    else:
        if use_rubin:
            # Rubin does not have a basic grouped GEMM kernel (without
            # fused finalize) yet. Force use_fused_finalize=True for Rubin.
            raise NotImplementedError(
                "Rubin (SM107) MOE requires use_fused_finalize=True. "
                "Basic grouped GEMM without finalize fusion is not yet "
                "supported on Rubin."
            )
        x = torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_blackwell(
            input=x.view(torch.float4_e2m1fn_x2),
            weight=weights.w2_weight.view(torch.float4_e2m1fn_x2),
            input_scale=x_sf.view(torch.uint8),
            weight_scale=weights.fc2_weight_scale.view(torch.uint8),
            alpha=weights.fc2_global_scale,
            tile_idx_to_group_idx=sort_outputs.tile_idx_to_expert_idx,
            num_non_exiting_tiles=sort_outputs.num_non_exiting_tiles,
            **geometry,
            output_dtype=torch.bfloat16,
        )
        torch.ops.trtllm.moe_unpermute_inplace(
            permuted_input=x,
            output=moe_output,
            expanded_idx_to_permuted_idx=sort_outputs.expanded_idx_to_permuted_idx,
            topk_scales=token_final_scales,
        )
    return moe_output
