# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static expert slots shared by deployment checks and weight loading."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from typing import Any

from ..._router_index import moe_eplb_mode
from ...catalog.moe.eplb import EplbLayer, EplbSlots


def placement_slots(
    model_config: Any,
    kinds: Sequence[str],
    moe_kinds: Collection[str],
    num_experts: int,
    layer_ids: Iterable[int] | None = None,
) -> dict[str, EplbSlots]:
    """Validate static slots without registering runtime layers or allocating tensors."""
    if moe_eplb_mode(model_config) is None:
        return {}
    config = model_config.moe_load_balancer
    if (
        config.mode != "standard"
        or config.warmup_placement is not None
        or config.layer_updates_per_iter > 0
    ):
        raise ValueError("Shortcut supports standard static expert placement")
    slots = config.num_slots if config.num_slots is not None else num_experts
    if slots < num_experts:
        raise ValueError("The number of physical expert slots must cover every logical expert")
    if config.num_slots is None:
        config = config.model_copy(update={"num_slots": slots})
    mapping = model_config.mapping
    indices = range(len(kinds)) if layer_ids is None else layer_ids
    return {
        f"l{i}_": EplbSlots.from_config(
            config, i, num_experts, mapping.moe_ep_size, mapping.moe_ep_rank
        )
        for i in indices
        if kinds[i] in moe_kinds
    }


def create_placements(
    model_config: Any,
    kinds: Sequence[str],
    moe_kinds: Collection[str],
    num_experts: int,
    topk: int,
    layer_ids: Iterable[int] | None = None,
) -> dict[str, EplbLayer]:
    """Register local trunk MoE layers through the shared catalog interface."""
    return {
        prefix: EplbLayer.register(slots, topk)
        for prefix, slots in placement_slots(
            model_config, kinds, moe_kinds, num_experts, layer_ids=layer_ids
        ).items()
    }
