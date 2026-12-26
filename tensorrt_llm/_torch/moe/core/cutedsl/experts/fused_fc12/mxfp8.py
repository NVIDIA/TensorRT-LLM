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
"""Fused FC1, SwiGLU and weighted FC2 for routed MXFP8 experts."""

import torch

from ...output import clear_expert_output
from ...routing import MoeSortOutputs


def prepare_mxfp8_output(
    output: torch.Tensor,
    tables: MoeSortOutputs,
    tile_size: int,
    top_k: int,
    ep_size: int,
    enable_alltoall: bool,
    max_reset_elements: int,
) -> bool:
    """Clear sparse rows, or let the kernel reset a dense output within its int32 limit."""
    if (not enable_alltoall or ep_size <= top_k) and output.numel() <= max_reset_elements:
        return True
    clear_expert_output(output, tables, tile_size, top_k, ep_size, enable_alltoall)
    return False


def fused_fc12_mxfp8_experts(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    fc1_weight: torch.Tensor,
    fc1_scale: torch.Tensor,
    fc2_weight: torch.Tensor,
    fc2_scale: torch.Tensor,
    fc_alpha: torch.Tensor,
    fc1_norm_const: torch.Tensor,
    tables: MoeSortOutputs,
    token_final_scales: torch.Tensor,
    output: torch.Tensor,
    *,
    op_name: str,
    num_experts: int,
    num_local_experts: int,
    local_expert_offset: int,
    top_k: int,
    tile_size: int,
    ep_size: int,
    enable_alltoall: bool,
    max_reset_elements: int,
    swiglu_limit: float,
) -> torch.Tensor:
    zero_output_in_kernel = prepare_mxfp8_output(
        output, tables, tile_size, top_k, ep_size, enable_alltoall, max_reset_elements
    )
    fused_fc12_op = getattr(torch.ops.trtllm, op_name)
    # The block scales are stored int32-packed (4 UE8M0 per int32 along
    # K); the kernel reads them as a [E, N, K/32] byte matrix.
    fused_fc12_op(
        input=x,
        fc1_weight=fc1_weight,
        input_scale=x_sf,
        fc1_weight_scale=fc1_scale.view(torch.uint8),
        fc1_alpha=fc_alpha,
        tile_idx_to_group_idx=tables.tile_idx_to_expert_idx,
        tile_idx_to_mn_limit=tables.tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx=tables.permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=tables.num_non_exiting_tiles,
        fc1_norm_const=fc1_norm_const,
        fc2_weight=fc2_weight,
        fc2_weight_scale=fc2_scale.view(torch.uint8),
        fc2_alpha=fc_alpha,
        output=output,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=local_expert_offset,
        tile_size=tile_size,
        swiglu_limit=swiglu_limit,
        zero_output=zero_output_in_kernel,
    )
    return output
