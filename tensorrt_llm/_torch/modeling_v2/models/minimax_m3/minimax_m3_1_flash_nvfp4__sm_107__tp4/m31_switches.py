# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kill switches of this MiniMax-M3.1 target's default-on items (each target keeps its own copy: targets share
only the catalog).

Every item is on by default; ``TRTLLM_M31_DISABLE_<ID>=1`` turns item ``<ID>`` off and restores the path it replaced.
The environment is read once, at import, so every rank and every step of a process sees the same setting (a step must
not change its graph mid-run). ``ITEMS`` registers every id this target reads, with what its switch restores;
``m31_disabled`` raises on an id that is not registered. A few items are off by default (``OPT_INS``):
``TRTLLM_M31_ENABLE_<ID>=1`` turns one on and its ``TRTLLM_M31_DISABLE_<ID>=1`` still wins; ``m31_enabled`` raises on
an id that is not registered there.

Values (case-insensitive, surrounding blanks ignored): ``1`` / ``true`` / ``on`` / ``yes`` set a switch; empty / ``0`` /
``false`` / ``off`` / ``no`` leave it unset; anything else raises at import, naming the variable, so a typo fails loudly
instead of silently turning an item on or off. A ``TRTLLM_M31_DISABLE_*`` variable naming an id this target does not
register (another target's switch in a shared environment, or a renamed id) is logged once and otherwise ignored.
"""

import os
from typing import Dict, FrozenSet

from tensorrt_llm.logger import logger

_PREFIX = "TRTLLM_M31_DISABLE_"
_ENABLE_PREFIX = "TRTLLM_M31_ENABLE_"
_SET = frozenset(("1", "true", "on", "yes"))
_UNSET = frozenset(("", "0", "false", "off", "no"))

# Item id -> what TRTLLM_M31_DISABLE_<id>=1 restores.
ITEMS: Dict[str, str] = {
    "DHEAD_MX4": "the BF16 draft head GEMM (no MXFP8 copy of this rank's head shard)",
    "DRAFTER_CTX_ADVANCE_FUSED": "the drafter's unfused context advance",
    "DRAFTER_CTX_KV_STORE_FUSED": "the drafter's unfused context KV store",
    "GQAMIX": "the in-tree block-sparse decode for the generation rows of mixed steps",
    "MSA_PROXY_PREBUILD": "compiling each MSA proxy fmha_sm100 variant on its first call (instead of before warmup)",
    "S2": "the drafter's replicated fc (no row-parallel split)",
    "SILU_VEC": "the stock Triton silu_and_mul everywhere",
    "TP4WC_HOIST": "the TP4 MoE engine / m3_moe path (no hoisted MoE-boundary block)",
    "TP4_GUMBEL_DRAFT": "the per-position ancestral draft loop (no Gumbel block sampler)",
    "TP4_WHOLECHAIN": "the m3_moe path: turns off TP4_MOE_ENGINE and TP4WC_HOIST together",
}

# Default-off item id -> what TRTLLM_M31_ENABLE_<id>=1 turns on. The item's TRTLLM_M31_DISABLE_<id>=1 still wins.
OPT_INS: Dict[str, str] = {
    "DHEAD_MX4": "the drafter head's MXFP8 shard copy (not bitwise; default off: the head stays BF16)",
    "S2": "the drafter's fc split row-parallel with one fp32 all-reduce (not bitwise)",
    "TP4_GUMBEL_DRAFT": "the family Gumbel-max block sampler for the ancestral draft",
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


def _read(prefix: str, registry: Dict[str, str]) -> FrozenSet[str]:
    """The ids of ``registry`` set with ``prefix`` in this process; logs each unregistered variable once."""
    out = set()
    for name, value in os.environ.items():
        if not name.startswith(prefix):
            continue
        item_id = name[len(prefix) :]
        if item_id not in registry:
            logger.warning(f"{name} is not a switch of this MiniMax-M3.1 target; ignored")
            continue
        if _is_set(name, value):
            out.add(item_id)
    return frozenset(out)


# The item ids switched off in this process, read once at import.
_DISABLED: FrozenSet[str] = _read(_PREFIX, ITEMS)
# The opt-in ids switched on in this process, read once at import.
_ENABLED: FrozenSet[str] = _read(_ENABLE_PREFIX, OPT_INS)


def m31_disabled(item_id: str) -> bool:
    """Whether ``TRTLLM_M31_DISABLE_<item_id>`` turned the item off for this process."""
    if item_id not in ITEMS:
        raise KeyError(
            f"{item_id!r} is not a registered switch of this target (m31_switches.ITEMS)"
        )
    return item_id in _DISABLED


def m31_enabled(item_id: str) -> bool:
    """Whether ``TRTLLM_M31_ENABLE_<item_id>`` opted the default-off item in for this process."""
    if item_id not in OPT_INS:
        raise KeyError(
            f"{item_id!r} is not a registered opt-in of this target (m31_switches.OPT_INS)"
        )
    return item_id in _ENABLED
