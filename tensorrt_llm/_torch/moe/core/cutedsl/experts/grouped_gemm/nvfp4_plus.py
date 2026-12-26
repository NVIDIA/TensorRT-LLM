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
"""Rubin NVFP4_PLUS grouped experts with SwiGLU and weighted FC2 finalize."""

import torch

from tensorrt_llm._torch.utils import ActivationType

from ...output import clear_output_during_fc1
from ...routing import MoeSortOutputs
from ...weights import NvFp4WeightView


def grouped_gemm_nvfp4_plus_experts(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    weights: NvFp4WeightView,
    fc2_input_scale: torch.Tensor,
    tables: MoeSortOutputs,
    token_final_scales: torch.Tensor,
    moe_output: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    tile_size: int,
    ep_size: int,
    swiglu_limit: float,
    enable_alltoall: bool = False,
    memset_stream: torch.cuda.Stream | None = None,
    main_event: torch.cuda.Event | None = None,
    memset_event: torch.cuda.Event | None = None,
) -> torch.Tensor:
    with clear_output_during_fc1(
        moe_output,
        tables,
        tile_size,
        top_k,
        ep_size,
        enable_alltoall,
        memset_stream,
        main_event,
        memset_event,
    ):
        x, x_sf = torch.ops.trtllm.cute_dsl_nvfp4_plus_gather_grouped_gemm_act_fusion_rubin(
            input=x.view(torch.float4_e2m1fn_x2),
            weight=weights.w3_w1_weight.view(torch.float4_e2m1fn_x2),
            input_scale=x_sf.view(torch.uint8),
            weight_scale=weights.fc1_weight_scale.view(torch.uint8),
            alpha=weights.fc1_global_scale,
            tile_idx_to_group_idx=tables.tile_idx_to_expert_idx,
            tile_idx_to_mn_limit=tables.tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=tables.permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=tables.num_non_exiting_tiles,
            global_sf=fc2_input_scale,
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=weights.expert_size_per_partition,
            local_expert_offset=weights.slot_start,
            tile_size=tile_size,
            activation_type=int(ActivationType.Swiglu),
            swiglu_limit_scalar=swiglu_limit,
        )

    torch.ops.trtllm.cute_dsl_nvfp4_plus_grouped_gemm_finalize_inplace_rubin(
        input=x.view(torch.float4_e2m1fn_x2),
        weight=weights.w2_weight.view(torch.float4_e2m1fn_x2),
        input_scale=x_sf.view(torch.uint8),
        weight_scale=weights.fc2_weight_scale.view(torch.uint8),
        alpha=weights.fc2_global_scale,
        output=moe_output,
        tile_idx_to_group_idx=tables.tile_idx_to_expert_idx,
        tile_idx_to_mn_limit=tables.tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx=tables.permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=tables.num_non_exiting_tiles,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=weights.expert_size_per_partition,
        local_expert_offset=weights.slot_start,
        tile_size=tile_size,
        output_dtype=moe_output.dtype,
    )
    return moe_output
