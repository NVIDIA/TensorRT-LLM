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

"""Routing tables shared by CuTe DSL expert kernels."""

from dataclasses import dataclass
from typing import NamedTuple

import torch


class MoeSortOutputs(NamedTuple):
    tile_idx_to_expert_idx: torch.Tensor
    tile_idx_to_mn_limit: torch.Tensor
    expanded_idx_to_permuted_idx: torch.Tensor
    permuted_idx_to_expanded_idx: torch.Tensor
    total_num_padded_tokens: torch.Tensor
    num_non_exiting_tiles: torch.Tensor


@dataclass(frozen=True, init=False)
class MoESortTables:
    """Tables produced by a fused router for one tile size and local expert range."""

    tile_size: int
    outputs: MoeSortOutputs

    def __init__(self, tile_size: int, outputs: tuple[torch.Tensor, ...]) -> None:
        object.__setattr__(self, "tile_size", tile_size)
        object.__setattr__(self, "outputs", MoeSortOutputs(*outputs))


def moe_sort(
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    num_experts: int,
    top_k: int,
    local_expert_offset: int,
    local_num_experts: int,
    tile_tokens_dim: int,
) -> MoeSortOutputs:
    return MoeSortOutputs(
        *torch.ops.trtllm.moe_sort(
            token_selected_experts=token_selected_experts,
            token_final_scales=token_final_scales,
            num_experts=num_experts,
            top_k=top_k,
            local_expert_offset=local_expert_offset,
            local_num_experts=local_num_experts,
            tile_tokens_dim=tile_tokens_dim,
        )
    )
