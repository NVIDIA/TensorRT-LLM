# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The weights a DEP rank expects: the Muse Spark Open NVFP4 checkpoint as the built-in loads it under attention DP.

The module tree is the built-in model's built under attention DP: every rank holds the whole
attention (all 128 query / 16 KV heads), the whole token embedding and LM head, and one window
of expert slots of every MoE layer -- the NVFP4 layers and the BF16 layers (0 and 61) alike.
Which experts a window holds is the expert placement (``placement.py``):

* without a load balancer, the built-in contiguous block (``256 / ep_size`` experts at slot
  ``ep_rank * 256 / ep_size``);
* with a static load balancer (``moe_config.load_balancer``: ``num_slots`` and
  ``initial_global_assignments`` for all 62 layers, ``layer_updates_per_iter: 0``), the
  balancer's table: ``num_slots / ep_size`` slots per rank, any experts, copies included.

The built-in loader (``MuseSparkOpenOmniForConditionalGeneration.load_weights``) reads exactly
the experts of the rank's window (``musespark_open_weight_mapper._local_expert_ids`` under a
balancer, the contiguous range otherwise) and the MoE method places each into its slots.

``check_placement`` then reads every layer's window off its MoE module (``slot_window``: the
module's ``slot_start``, ``expert_size_per_partition`` and ``initial_local_expert_ids``, the
same fields the built-in MoE method loaded into), rebuilds the whole table from the modules'
``initial_global_assignments`` (``placement_of``), checks that every layer's window is the
table's for this rank and that every layer has the same slot count, and agrees the table's
digest over the attention-DP ranks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from . import dispatch as _dispatch
from . import placement as _placement

if TYPE_CHECKING:
    from .modeling import ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep


def load(
    model: "ModelingV2MuseSparkOpen816bA42bNvfp4Sm107Dep",
    weights: Any,
    weight_mapper: Optional[Any] = None,
) -> Dict[str, int]:
    """Load the checkpoint ``weights`` into ``model`` with the built-in loader.

    Returns the built-in loader's key-accounting summary.
    """
    from tensorrt_llm._torch.models.modeling_musespark_open_omni import (
        MuseSparkOpenOmniForConditionalGeneration,
    )

    return MuseSparkOpenOmniForConditionalGeneration.load_weights(model, weights, weight_mapper)


def slot_window(experts: Any, ep_rank: int) -> _placement.SlotWindow:
    """The slot window an expert module holds on rank ``ep_rank``, read off the module.

    Raises:
        ValueError: when the module's fields disagree with each other.
    """
    layer = int(experts.layer_idx)
    start = int(experts.slot_start)
    size = int(experts.expert_size_per_partition)
    ids = tuple(int(e) for e in experts.initial_local_expert_ids)
    if len(ids) != size or int(getattr(experts, "slot_end", start + size)) != start + size:
        raise ValueError(
            f"{_dispatch.TAG} layer {layer}: slot window [{start}, "
            f"{getattr(experts, 'slot_end', None)}) of {size} slots holds {len(ids)} experts"
        )
    return _placement.SlotWindow(layer, int(ep_rank), start, ids)


def placement_of(
    expert_modules: List[Any], num_experts: int, ep_size: int
) -> _placement.ExpertPlacement:
    """The expert placement the modules were built with (their ``initial_global_assignments``
    and ``num_slots``).

    Raises:
        ValueError: as ``ExpertPlacement``, or for modules of different slot counts.
    """
    slots = {int(experts.num_slots) for experts in expert_modules}
    if len(slots) != 1:
        raise ValueError(f"{_dispatch.TAG} the MoE layers have {sorted(slots)} slots")
    return _placement.ExpertPlacement(
        num_experts=int(num_experts),
        ep_size=int(ep_size),
        num_slots=slots.pop(),
        assignments={
            int(experts.layer_idx): tuple(experts.initial_global_assignments)
            for experts in expert_modules
        },
    )


def window_problems(
    placement: _placement.ExpertPlacement, windows: List[_placement.SlotWindow]
) -> List[str]:
    """Every layer whose window is not the placement's for its rank. Pure."""
    problems = []
    for window in windows:
        expected = placement.window(window.layer, window.rank)
        if window != expected:
            problems.append(
                f"layer {window.layer} rank {window.rank} holds slots [{window.slot_start}, "
                f"{window.slot_end}) = {list(window.expert_ids)}, the placement says "
                f"[{expected.slot_start}, {expected.slot_end}) = {list(expected.expert_ids)}"
            )
    return problems


def _expert_modules(text_model) -> List[Any]:
    return [layer.feed_forward.experts for layer in text_model.layers]


def check_placement(text_model: Any, mapping: Any) -> Tuple[_placement.ExpertPlacement, bool]:
    """Check every layer's slot window against the placement and agree it over the ranks.

    Returns the placement and whether a load balancer placed it (False: the built-in
    contiguous blocks). Collective over the TP group (``dispatch.agreed_install``).

    Raises:
        ValueError: on every rank alike, when some rank's windows disagree with the table, the
            layers differ in slot count, or the ranks hold different tables.
    """
    modules = _expert_modules(text_model)
    num_experts = int(text_model.model_config.pretrained_config.num_experts)
    ep_size = int(mapping.moe_ep_size)
    ep_rank = int(mapping.moe_ep_rank)

    def check() -> Tuple[_placement.ExpertPlacement, bool]:
        placement = placement_of(modules, num_experts, ep_size)
        problems = window_problems(placement, [slot_window(m, ep_rank) for m in modules])
        if problems:
            raise ValueError(f"{_dispatch.TAG} expert placement: " + "; ".join(problems))
        balanced = [getattr(m, "layer_load_balancer", None) is not None for m in modules]
        if len(set(balanced)) != 1:
            raise ValueError(
                f"{_dispatch.TAG} expert placement: a load balancer places "
                f"{sum(balanced)} of {len(balanced)} MoE layers"
            )
        return placement, balanced[0]

    placement, balanced = _dispatch.agreed_install(mapping, check, (ValueError,))
    digests = _dispatch.agreed_union(mapping, [f"placement {placement.digest()}"])
    if len(digests) != 1:
        raise ValueError(
            f"{_dispatch.TAG} expert placement: the ranks hold different tables ({digests})"
        )
    return placement, balanced
