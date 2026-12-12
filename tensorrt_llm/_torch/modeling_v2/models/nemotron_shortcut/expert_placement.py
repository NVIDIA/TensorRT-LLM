# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expert placement slots, layer registration, and reload guards for Shortcut."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

from ..._router_index import moe_eplb_mode
from ...catalog.moe.eplb import EplbLayer, EplbLayers, EplbSlots


def placement_slots(
    model_config: Any,
    kinds: Sequence[str],
    moe_kinds: Collection[str],
    num_experts: int,
    *,
    mtp_enabled: bool = False,
) -> dict[str, EplbSlots]:
    """Validate static or online slots without registering runtime layers or allocating tensors."""
    if moe_eplb_mode(model_config) is None:
        return {}
    config = model_config.moe_load_balancer
    if (
        config.mode != "standard"
        or config.warmup_placement is not None
        or config.layer_updates_per_iter < 0
    ):
        raise ValueError("Shortcut supports standard static and online expert placement")
    slots = config.num_slots if config.num_slots is not None else num_experts
    if slots < num_experts:
        raise ValueError("The number of physical expert slots must cover every logical expert")
    if config.num_slots is None:
        config = config.model_copy(update={"num_slots": slots})
    mapping = model_config.mapping
    out = {
        f"l{i}_": EplbSlots.from_config(
            config, i, num_experts, mapping.moe_ep_size, mapping.moe_ep_rank
        )
        for i, kind in enumerate(kinds)
        if kind in moe_kinds
    }
    if mtp_enabled:
        out["mtp_"] = EplbSlots.from_config(
            config, len(kinds), num_experts, mapping.moe_ep_size, mapping.moe_ep_rank
        )
    return out


def create_placements(
    model_config: Any,
    kinds: Sequence[str],
    moe_kinds: Collection[str],
    num_experts: int,
    topk: int,
    *,
    mtp_enabled: bool = False,
    mtp_repeat_count: int = 1,
) -> tuple[EplbLayers, dict[str, EplbLayer]]:
    """Register routed MoE layers in execution order through the shared catalog interface."""
    layers = EplbLayers()
    placements: dict[str, EplbLayer] = {}
    for prefix, slots in placement_slots(
        model_config, kinds, moe_kinds, num_experts, mtp_enabled=mtp_enabled
    ).items():
        repeat_count = mtp_repeat_count if prefix == "mtp_" else 1
        placements[prefix] = layers.register(slots, topk, repeat_count=repeat_count)
    return layers, placements


def reject_online_reload(core: Any) -> None:
    """Refuse in-place reloads once online EPLB has bound slot buffers."""
    moved = [
        prefix for prefix, eplb in core.expert_placements.items() if eplb.online and eplb.bound
    ]
    if moved:
        raise NotImplementedError(
            "Reloading weights under online EPLB is not supported once slots are bound: "
            f"the load balancer may have migrated experts in layers {moved}."
        )
