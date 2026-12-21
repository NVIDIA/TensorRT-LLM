# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expert placement slots, layer registration, and reload guards for Shortcut."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from typing import Any

from ..._router_index import moe_eplb_mode
from ...catalog.moe.eplb import EplbLayer, EplbLayers, EplbSlots


def _mtp_enabled(model_config: Any) -> bool:
    spec = model_config.spec_config
    return spec is not None and spec.spec_dec_mode.is_mtp_eagle_one_model()


def placement_slots(
    model_config: Any,
    kinds: Sequence[str],
    moe_kinds: Collection[str],
    num_experts: int,
    layer_ids: Iterable[int] | None = None,
) -> dict[str, EplbSlots]:
    """Validate static or online slots without registering runtime layers or allocating tensors.

    Args:
        model_config: Model configuration carrying mapping, spec, and load balancer settings.
        kinds: Trunk block kinds in layer order.
        moe_kinds: Block kinds that carry routed MoE experts.
        num_experts: Total logical routed experts per layer.

    Returns:
        Mapping from parameter prefix (``l{i}_`` and ``mtp_`` when one-model MTP is enabled)
        to its validated ``EplbSlots``.
    """
    if moe_eplb_mode(model_config) is None:
        return {}
    config = model_config.moe_load_balancer
    if config.mode != "standard":
        raise ValueError(f"Shortcut supports standard EPLB mode only, got mode={config.mode!r}")
    if config.warmup_placement is not None:
        raise ValueError("Shortcut does not support warmup_placement")
    if config.num_slots is None:
        raise ValueError("Expert placement requires an explicit moe_config.load_balancer.num_slots")
    if config.num_slots < num_experts:
        raise ValueError("The number of physical expert slots must cover every logical expert")
    mapping = model_config.mapping
    indices = range(len(kinds)) if layer_ids is None else layer_ids
    out = {
        f"l{i}_": EplbSlots.from_config(
            config, i, num_experts, mapping.moe_ep_size, mapping.moe_ep_rank
        )
        for i in indices
        if kinds[i] in moe_kinds
    }
    if _mtp_enabled(model_config) and (layer_ids is None or mapping.is_last_pp_rank()):
        mtp_layer = len(kinds)
        if (
            config.initial_global_assignments is not None
            and mtp_layer not in config.initial_global_assignments
        ):
            raise ValueError(
                f"initial_global_assignments must include the MTP layer at index {mtp_layer}"
            )
        out["mtp_"] = EplbSlots.from_config(
            config, mtp_layer, num_experts, mapping.moe_ep_size, mapping.moe_ep_rank
        )
    return out


def create_placements(
    model_config: Any,
    kinds: Sequence[str],
    moe_kinds: Collection[str],
    num_experts: int,
    topk: int,
    layer_ids: Iterable[int] | None = None,
) -> tuple[EplbLayers, dict[str, EplbLayer]]:
    """Register local routed MoE layers in execution order through the shared catalog interface.

    Args:
        model_config: Model configuration carrying mapping, spec, and load balancer settings.
        kinds: Trunk block kinds in layer order.
        moe_kinds: Block kinds that carry routed MoE experts.
        num_experts: Total logical routed experts per layer.
        topk: Number of experts routed per token.
        layer_ids: Optional subset of trunk layer indices owned by this pipeline stage.

    Returns:
        Tuple of the ordered ``EplbLayers`` scope and prefix-keyed ``EplbLayer`` mapping.
    """
    layers = EplbLayers()
    placements: dict[str, EplbLayer] = {}
    mtp_repeat = (
        max(1, int(model_config.spec_config.max_draft_len)) if _mtp_enabled(model_config) else 1
    )
    for prefix, slots in placement_slots(
        model_config, kinds, moe_kinds, num_experts, layer_ids=layer_ids
    ).items():
        repeat_count = mtp_repeat if prefix == "mtp_" else 1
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
