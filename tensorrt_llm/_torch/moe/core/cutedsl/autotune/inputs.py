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
"""Build expert IDs for routing tile profiles without changing the other inputs."""

import torch

from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import GroupedGemmInputsHelper


def _profile_expert_ids(
    token_selected_experts: torch.Tensor,
    num_tokens_per_expert: list[int],
    local_expert_offset: int,
    top_k: int,
) -> torch.Tensor:
    num_tokens = token_selected_experts.size(0)
    ids: list[int] = []
    for expert, count in enumerate(num_tokens_per_expert, start=local_expert_offset):
        ids.extend([expert] * count)
    ids.extend([-1] * (num_tokens * top_k - len(ids)))
    # Fill one top-k slot at a time so a token selects each local expert at most once.
    routes = torch.tensor(
        ids, dtype=token_selected_experts.dtype, device=token_selected_experts.device
    )
    return routes.view(top_k, num_tokens).transpose(0, 1).contiguous()


class CuteDslFusedMoENvfp4InputsHelper(GroupedGemmInputsHelper):
    """Profile balanced or spread expert loads for NVFP4 and MXFP8."""

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        num_local_experts: int,
        local_expert_offset: int,
        spread_num_tokens: bool = False,
    ) -> None:
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset
        self.spread_num_tokens = spread_num_tokens

    def infer_shape_num_tokens(self, input_shapes: list[torch.Size]) -> int:
        return input_shapes[0][0]

    def spread_num_tokens_per_expert(self, num_tokens: int) -> list[int]:
        """Per-expert rows with the balanced total, spread linearly from 0 to twice the mean.

        Equal counts give every expert the same padding remainder, which near a tile
        boundary misjudges the routing tile; real routing pads half a tile on average.
        """
        total = sum(self.generate_num_tokens_per_expert(num_tokens, approx_max_load=True))
        num_experts = self.num_local_experts
        counts = [
            min(num_tokens, total * (2 * e + 1) // num_experts**2) for e in range(num_experts)
        ]
        for e in range(num_experts - 1, -1, -1):
            extra = min(total - sum(counts), num_tokens - counts[e])
            if extra <= 0:
                break
            counts[e] += extra
        return counts

    def inputs_pre_hook(self, inputs: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        x, token_selected_experts, *others = inputs
        num_tokens = token_selected_experts.size(0)
        if self.spread_num_tokens:
            counts = self.spread_num_tokens_per_expert(num_tokens)
        else:
            counts = self.generate_num_tokens_per_expert(num_tokens, approx_max_load=True)
        ids = _profile_expert_ids(
            token_selected_experts, counts, self.local_expert_offset, self.top_k
        )
        return x, ids, *others


class CuteDslFusedMoEBF16InputsHelper(GroupedGemmInputsHelper):
    """Profile balanced expert loads for BF16."""

    def __init__(
        self, num_experts: int, top_k: int, num_local_experts: int, local_expert_offset: int
    ) -> None:
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset

    def infer_shape_num_tokens(self, input_shapes: list[torch.Size]) -> int:
        return input_shapes[0][0]

    def inputs_pre_hook(self, inputs: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        x, token_selected_experts, *others = inputs
        counts = self.generate_num_tokens_per_expert(
            token_selected_experts.size(0), approx_max_load=True
        )
        ids = _profile_expert_ids(
            token_selected_experts, counts, self.local_expert_offset, self.top_k
        )
        return x, ids, *others
