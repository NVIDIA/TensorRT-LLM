# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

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
"""Dense and mixture-of-experts feed-forward layers of MAGI-2."""

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.distributed import all_to_all_4d
from tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op import noaux_tc_op

from ....catalog.moe.cutlass_bf16_moe import cutlass_bf16_moe
from .functional import biased_swiglu, rms_norm

# Larger token counts keep the kernel configuration tuned at this size.
_TUNE_MAX_NUM_TOKENS = 65536


class Experts(nn.Module):
    """Multi-head expert layer: head ``h`` routes its own channels among its own experts.

    With Ulysses, each rank owns the experts of some heads and sees all rows for them.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        num_experts: int,
        num_experts_per_token: int,
        intermediate_size: int,
        expert_scale: float,
        ulysses_size: int,
        ulysses_group: torch.distributed.ProcessGroup | None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_experts_per_token = num_experts_per_token
        self.expert_scale = expert_scale
        self.ulysses_group = ulysses_group
        heads = num_heads // ulysses_size
        self.router = nn.Parameter(torch.empty(heads, num_experts, head_dim))
        self.router_bias = nn.Parameter(torch.empty(heads, num_experts))
        self.up_gate = nn.Parameter(
            torch.empty(heads, num_experts, 2 * intermediate_size, head_dim, dtype=torch.bfloat16)
        )
        self.down = nn.Parameter(
            torch.empty(heads, num_experts, head_dim, intermediate_size, dtype=torch.bfloat16)
        )
        # Activation constants of the experts, as the kernel takes them: alpha, beta, limit.
        self.activation = nn.Parameter(torch.empty(3, num_experts))

    @torch.compiler.disable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(1, -1, self.num_heads, self.head_dim)
        if self.ulysses_group is not None:
            x = all_to_all_4d(x, scatter_dim=2, gather_dim=1, process_group=self.ulysses_group)
        alpha, beta, limit = self.activation
        out = torch.empty_like(x)
        for head, rows in enumerate(x[0].unbind(1)):
            rows = rows.contiguous()
            # The load-balancing bias picks the experts but does not weigh their outputs.
            scores, ids = noaux_tc_op(
                F.linear(rows.float(), self.router[head]),
                self.router_bias[head],
                n_group=1,
                topk_group=1,
                topk=self.num_experts_per_token,
                routed_scaling_factor=self.expert_scale,
            )
            out[0, :, head] = cutlass_bf16_moe(
                rows,
                ids,
                scores,
                self.up_gate[head],
                self.down[head],
                alpha=alpha,
                beta=beta,
                limit=limit,
                tune_max_num_tokens=_TUNE_MAX_NUM_TOKENS,
            )
        if self.ulysses_group is not None:
            out = all_to_all_4d(out, scatter_dim=1, gather_dim=2, process_group=self.ulysses_group)
        return out.flatten(2)[0]


class FeedForward(nn.Module):
    """SwiGLU layer with one weight set per modality, and optional experts beside it.

    In the expert layers, the checkpoint's shared expert and per-modality expert read the same input
    and their outputs are added. They are one SwiGLU per modality with concatenated weights.
    """

    def __init__(
        self, hidden_size: int, intermediate_size: int, groups: int, experts: Experts | None
    ):
        super().__init__()

        def weight(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.empty(shape, dtype=torch.bfloat16))

        self.norm = nn.Parameter(torch.empty(groups, hidden_size))
        self.gate_up = weight(groups, 2 * intermediate_size, hidden_size)
        self.down = weight(groups, hidden_size, intermediate_size)
        self.experts = experts
        if experts is not None:
            self.to_experts = weight(hidden_size, hidden_size)
            self.from_experts = weight(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, group_rows: list[int]) -> torch.Tensor:
        out, routed = [], []
        for g, rows in enumerate(x.split(group_rows)):
            rows = rms_norm(rows, self.norm[g]).to(x.dtype)
            out.append(F.linear(biased_swiglu(F.linear(rows, self.gate_up[g])), self.down[g]))
            if self.experts is not None:
                routed.append(F.linear(rows, self.to_experts))
        out = torch.cat(out)
        if self.experts is not None:
            out = out + F.linear(self.experts(torch.cat(routed)), self.from_experts)
        return out
