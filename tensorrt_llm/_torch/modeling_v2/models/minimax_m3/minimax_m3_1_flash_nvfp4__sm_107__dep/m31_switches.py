# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Switches of the MiniMax-M3.1 DEP generation target (each target keeps its own copy: targets share only the
catalog). The MegaMoE local arm, whose MoE identity the target then requires, is read with the MegaMoE backend's own
rule (``engagement.megamoe_local_requested``), not with these switches.

Every item is on by default; ``TRTLLM_M31_DISABLE_<ID>=1`` turns item ``<ID>`` off and restores the path it replaced
(``SWITCHES`` lists each id and what it restores). The environment is read once, at import, so every rank and every
step of a process sees the same setting (a step must not change its graph mid-run).

Values (case-insensitive, surrounding blanks ignored): ``1`` / ``true`` / ``on`` / ``yes`` set a switch; empty / ``0`` /
``false`` / ``off`` / ``no`` leave it unset; anything else raises at import, naming the variable, so a typo fails loudly
instead of silently turning an item on or off. ``m31_disabled`` raises on an id that is not in ``SWITCHES``; a set
variable whose id is not in ``SWITCHES`` is reported once at import and ignored.
"""

import os
from typing import Dict, FrozenSet

from tensorrt_llm.logger import logger

_TARGET = "DEP"
_PREFIX = "TRTLLM_M31_DISABLE_"
_SET = frozenset(("1", "true", "on", "yes"))
_UNSET = frozenset(("", "0", "false", "off", "no"))

#: The target's items: id -> what ``TRTLLM_M31_DISABLE_<id>=1`` restores.
SWITCHES: Dict[str, str] = {
    # Step-loop hooks (modeling.dep_runtime_hooks).
    "DEP_HOOKS": "the built-in model's step-loop hooks (no target hooks at all)",
    "DEP_STEP_HOOKS": "the engine's step loop: no step-loop group (ordering, timing and input path)",
    "DEP_DEFER_REUSE_COMMIT": "the KV-reuse commit of a finished receive before the step's forward",
    "DEP_STEP_NATIVE": "the engine's own step-glue lines (no native step launches)",
    "DEP_STEP_PROLOGUE": "the decode graph's step-input prologue as separate launches",
    "DEP_SPEC_OFFSETS": "the speculative step correction as separate launches",
    "DEP_MSA_KV_UPDATE": "the MSA KV-length correction as separate launches",
    "DEP_FIX_HOOKS": "the MSA cache and drafter pool without the target's fixes",
    "DEP_TACTIC_BUNDLE": "a tuning run without the FlashInfer MXFP8 tactics in the autotuner cache",
    "DEP_DISAGG_DRAFT_KV": "an empty drafter window at the start of a disaggregated request",
    # Model items (modeling and the item modules).
    "DEP_GEMM_PROVIDER": "the small-M decode MXFP8 GEMMs on FlashInfer's pinned tactic",
    "DEP_LC2_PAD_SKIP": "LC2 reading KV for CUDA-graph padding rows",
    "DEP_OWNT": "LC2 on every call it takes (no single-pass OWN-T launch)",
    "MEGAMOE_PAD_MASK": "CUDA-graph padding rows routed to experts like real tokens",
    "MEGAMOE_LOCAL": "the MegaMoE backend without its local arm (read with the backend's rule, engagement.py)",
    # Read by the family DSpark drafter glue (ops/dspark/dspark_glue_install).
    "DRAFTER_LEAN_GLUE": "the drafter's stock strided-view glue",
    "DRAFTER_FUSED_GLUE": "every fused drafter glue op (the DRAFTER_*_FUSED / _GRID items)",
    "DRAFTER_CTX_KV_STORE_FUSED": "the stock drafter context-KV store",
    "DRAFTER_BLOCK_TABLE_REFRESH_FUSED": "the stock drafter block-table refresh",
    "DRAFTER_BLOCK_TABLE_REFRESH_GRID": "the drafter block-table refresh on one CTA",
    "DRAFTER_INPUTS_FUSED": "the stock drafter inputs",
    "DRAFTER_CTX_ADVANCE_FUSED": "the stock drafter context advance",
    "DRAFTER_FORWARD_INDICES_FUSED": "the stock drafter forward indices",
    "ADV_PAR": "the drafter context advance on one CTA",
    "EX11": "the drafter's stock q / k norm + RoPE",
    "DRAFT_APPEND_FUSE": "the drafter's q / k norm + RoPE without the fused KV append",
    "STRICT_ACCEPT_FUSED": "the stock strict accept (no fused KV rewind)",
    "DRAFT_KV_REWIND_FUSED": "the stock drafter KV rewind",
}


def _is_set(name: str, value: str) -> bool:
    """Whether the switch variable ``name`` is set to ``value``; raises on a value of neither kind."""
    word = value.strip().lower()
    if word in _SET:
        return True
    if word in _UNSET:
        return False
    raise ValueError(
        f"{name}={value!r}: expected 1 / true / on / yes (set) or 0 / false / off / no / empty (unset)"
    )


# The item ids switched off in this process, read once at import.
_DISABLED: FrozenSet[str] = frozenset(
    name[len(_PREFIX) :]
    for name, value in os.environ.items()
    if name.startswith(_PREFIX) and _is_set(name, value)
)

# Set switches this registry does not list: one environment may serve several targets, the family modules and the
# engine, which read their own, so they are reported once, not refused.
_FOREIGN = sorted(_DISABLED - SWITCHES.keys())
if _FOREIGN:
    logger.warning(
        f"[M3.1 {_TARGET}] set switches this target does not read (the family, the engine or another target may): "
        + ", ".join(_PREFIX + item for item in _FOREIGN)
    )


def m31_disabled(item_id: str) -> bool:
    """Whether ``TRTLLM_M31_DISABLE_<item_id>`` turned the item off for this process. Raises ``KeyError`` for an id
    that is not in ``SWITCHES``."""
    if item_id not in SWITCHES:
        raise KeyError(
            f"{item_id!r} is not a switch of the {_TARGET} target (see m31_switches.SWITCHES)"
        )
    return item_id in _DISABLED
