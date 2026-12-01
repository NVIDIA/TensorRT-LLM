# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kill switches of the MiniMax-M3.1 dep2ctx target's default-on items (each target keeps its own copy: targets
share only the catalog). The target itself is on by default for its role (routing.py).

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

_TARGET = "dep2ctx"
_PREFIX = "TRTLLM_M31_DISABLE_"
_SET = frozenset(("1", "true", "on", "yes"))
_UNSET = frozenset(("", "0", "false", "off", "no"))

#: The target's items: id -> what ``TRTLLM_M31_DISABLE_<id>=1`` restores.
SWITCHES: Dict[str, str] = {
    "DEP2CTX_BCG_PAD_MASK": "graph padding rows routed to experts like live rows",
    "DEP2CTX_BCG_RAW_BREAK": "the attention break through the torch custom-op dispatcher",
    "DEP2CTX_PROXY_Q128": "the engine's prefill proxy plan (no 128-row query tiles)",
    "DEP2CTX_ROUTER_BF16S": "the TF32 router on the boundary's FP32 copy",
    "DEP2CTX_TSEL_ROWS": "the row-major tile select off (the exact prefill scorer then stays off too)",
    # Read by the family DSpark prefill store (ops/dspark/dspark_prefill_store) through the callable the target passes.
    "DEP2CTX_DSPARK_STORE": "the stock drafter prefill store (every store item off)",
    "DEP2CTX_DSPARK_STORE_FOLD": "the drafter's k_norm weight unfolded",
    "DRAFTER_LEAN_GLUE": "the drafter's stock strided-view glue",
    "CBNQ_P2": "the CTX boundary ring kernel's one-chunk launch (no two-chunk P2 kernel)",
    "CBNQ_2CTA": "the CTX boundary ring at three stages without a shared-memory carveout",
    "SWIGLU_MXFP8_ROWS": "the SwiGLU + MXFP8 op's one-row launch at every row count",
    "NOAUX_TC_FP32": "the routing weights' FP64 expression for every weight",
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


# Default-off items (opt-ins): ``TRTLLM_M31_ENABLE_<ID>=1`` turns item ``<ID>`` on. Each changes the target's numerics
# against the default path (not bitwise) or is not faster on every shape, so it stays off unless asked for. Same strict
# values as the kill switches, read once at import; an opt-in variable naming an id this target does not register is
# logged once and otherwise ignored.
_ENABLE_PREFIX = "TRTLLM_M31_ENABLE_"

# Opt-in id -> what TRTLLM_M31_ENABLE_<id>=1 turns on.
OPT_INS: Dict[str, str] = {
    "DEP2CTX_IDX_SCORER_K64": "the prefill scorer built at MMA K = 64 (TRTLLM_M31_IDX_SCORER_MMA_K=64; not bitwise)",
}


def _read_enabled() -> FrozenSet[str]:
    """The registered opt-in ids switched on in this process; logs each unregistered opt-in variable once."""
    out = set()
    for name, value in os.environ.items():
        if not name.startswith(_ENABLE_PREFIX):
            continue
        item_id = name[len(_ENABLE_PREFIX) :]
        if item_id not in OPT_INS:
            logger.warning(f"{name} is not an opt-in of this MiniMax-M3.1 target; ignored")
            continue
        if _is_set(name, value):
            out.add(item_id)
    return frozenset(out)


# The opt-in ids switched on in this process, read once at import.
_ENABLED: FrozenSet[str] = _read_enabled()


def m31_enabled(item_id: str) -> bool:
    """Whether ``TRTLLM_M31_ENABLE_<item_id>`` turned the default-off item on for this process."""
    if item_id not in OPT_INS:
        raise KeyError(
            f"{item_id!r} is not a registered opt-in of this target (m31_switches.OPT_INS)"
        )
    return item_id in _ENABLED
