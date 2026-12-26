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

"""Map logical expert IDs to physical slots for one Standard EPLB call."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.moe.core.eplb.standard import SingleLayerMoeLoadBalancer


class EplbRoute(OpWrapper):
    """Map each token's expert ids to the global slots that hold those experts.

    `token_selected_experts` is `[T, top_k]` int32 global expert ids, and
    `balancer_layer` the layer's handle in the engine's load balancer. The
    result is `[T, top_k]` int32 global slot ids under the layer's current
    placement.

    An expert held by one slot always maps to it. An expert with replicas maps
    to one of them: the kernel spreads an expert's occurrences over its
    replicas, and which replica it picks depends only on the input and, with
    `offset_by_ep_rank`, on the rank. Ranks that route the same gathered tokens
    with `offset_by_ep_rank=False` therefore agree on every slot, which a target
    that gathers its tokens before routing needs. An id outside
    `[0, num_experts)` maps to `num_slots`, a slot no rank holds.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="no replica: every expert held once, the kernel's direct lookup",
            spec=dict(experts=256, slots=256, ep_size=4, top_k=8, tokens=64),
        ),
        Cell(
            why="replicas: 288 slots over 256 experts at EP 4, 72 slots a rank",
            spec=dict(experts=256, slots=288, ep_size=4, top_k=8, tokens=256),
        ),
        Cell(
            why="more ids than one kernel block arbitrates (1024), so replicas are "
            "spread per block",
            spec=dict(experts=256, slots=288, ep_size=8, top_k=8, tokens=2048),
        ),
        Cell(
            why="an expert held twice on the same rank, and a hot expert held four times",
            spec=dict(experts=16, slots=32, ep_size=4, top_k=4, tokens=96, hot_replicas=4),
        ),
    )

    def __call__(
        self,
        token_selected_experts: torch.Tensor,
        balancer_layer: SingleLayerMoeLoadBalancer,
        offset_by_ep_rank: bool = False,
    ) -> torch.Tensor:
        """Route `token_selected_experts` `[T, top_k]` to global slot ids `[T, top_k]`."""
        return torch.ops.trtllm.moe_load_balance_routing(
            token_selected_experts,
            offset_by_ep_rank,
            balancer_layer.single_layer_load_balancer_ptr,
        )

    def reference(
        self,
        token_selected_experts: torch.Tensor,
        balancer_layer: SingleLayerMoeLoadBalancer,
        offset_by_ep_rank: bool = False,
    ) -> torch.Tensor:
        """The first slot that holds each expert, under the layer's current placement.

        Which replica the kernel picks is its own business (see the class
        docstring), so the test holds the op to the reference's *expert*, and
        holds the slot itself exactly only where an expert has one slot.
        `offset_by_ep_rank` changes only the replica, so it is ignored here.
        """
        placement = balancer_layer.single_layer_load_balancer_impl.get_old_rank_expert_ids()
        slot_expert = torch.tensor(
            [expert for rank in placement for expert in rank], dtype=torch.int64
        )
        num_slots = slot_expert.numel()
        num_experts = balancer_layer.expert_count
        first_slot = torch.full((num_experts,), num_slots, dtype=torch.int64)
        for slot in range(num_slots - 1, -1, -1):
            first_slot[slot_expert[slot]] = slot
        ids = token_selected_experts.cpu().to(torch.int64)
        out = torch.full_like(ids, num_slots)
        valid = (ids >= 0) & (ids < num_experts)
        out[valid] = first_slot[ids[valid]]
        return out.to(torch.int32).to(token_selected_experts.device)


eplb_route = EplbRoute()
