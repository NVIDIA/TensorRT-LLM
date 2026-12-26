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
"""Pack the operands of the SM107 NVFP4 fused-FC12 launch."""

from collections.abc import Callable, Sequence

import torch

from ...weights import NvFp4WeightView

FC12_TILE_SIZES = (128, 256)
FC12_MMA_TILE_K = 256


def fused_fc12_nvfp4_experts(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    weights: NvFp4WeightView,
    fc2_input_scale: torch.Tensor,
    sort_outputs: Sequence[torch.Tensor],
    token_final_scales: torch.Tensor,
    moe_output: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    tile_size: int,
    ep_size: int,
    launch: Callable[..., None],
) -> torch.Tensor:
    """Bind the common FC12 operands to the caller's kernel.

    V1 launches the torch op. Kimi launches its own kernel with optional prezeroed
    counters and die-local scheduling. Both read the same weight and routing layouts.
    """
    expert, mn_limit, expanded_to_permuted, permuted_to_expanded, _, num_tiles = sort_outputs
    launch(
        input=x.view(torch.float4_e2m1fn_x2),
        fc1_weight=weights.w3_w1_weight.view(torch.float4_e2m1fn_x2),
        input_scale=x_sf.view(torch.uint8),
        fc1_weight_scale=weights.fc1_weight_scale.view(torch.uint8),
        fc1_alpha=weights.fc1_global_scale,
        tile_idx_to_group_idx=expert,
        tile_idx_to_mn_limit=mn_limit,
        permuted_idx_to_expanded_idx=permuted_to_expanded,
        num_non_exiting_tiles=num_tiles,
        global_sf=fc2_input_scale,
        fc2_weight=weights.w2_weight.view(torch.float4_e2m1fn_x2),
        fc2_weight_scale=weights.fc2_weight_scale.view(torch.uint8),
        fc2_alpha=weights.fc2_global_scale,
        output=moe_output,
        token_final_scales=token_final_scales,
        expanded_idx_to_permuted_idx=expanded_to_permuted,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=weights.expert_size_per_partition,
        local_expert_offset=weights.slot_start,
        tile_size=tile_size,
        ep_size=ep_size,
    )
    return moe_output
