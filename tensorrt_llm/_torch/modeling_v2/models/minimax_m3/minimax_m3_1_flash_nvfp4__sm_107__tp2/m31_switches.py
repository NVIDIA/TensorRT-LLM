# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The environment switches the MiniMax-M3.1-Flash sm_107 tp2 ModelCore keeps (the model owner's decision), read once
at import.

Each kept item is on by default; ``TRTLLM_M31_DISABLE_<ID>=1`` turns item ``<ID>`` off and binds the path it replaced
at load. The environment is read once, at import, so every rank and every step of a process sees the same setting;
per-step code never reads it. Every entry of ``SWITCHES`` states why the switch exists, its default and when to turn
it off.

Values (case-insensitive, surrounding blanks ignored): ``1`` / ``true`` / ``on`` / ``yes`` set a switch; empty / ``0`` /
``false`` / ``off`` / ``no`` leave it unset; anything else raises at import, naming the variable. A
``TRTLLM_M31_DISABLE_*`` variable naming an id this ModelCore does not register (another ModelCore's switch in a shared
environment, or a removed one) is logged once and otherwise ignored.
"""

import os
from dataclasses import dataclass
from typing import Dict, FrozenSet

from tensorrt_llm.logger import logger

_PREFIX = "TRTLLM_M31_DISABLE_"
_SET = frozenset(("1", "true", "on", "yes"))
_UNSET = frozenset(("", "0", "false", "off", "no"))


@dataclass(frozen=True)
class Switch:
    """A kept default-on switch: why it exists, what turning it off restores, and when to turn it off."""

    why: str
    off_restores: str
    turn_off_when: str
    default_on: bool = True


SWITCHES: Dict[str, Switch] = {
    "ROUTER_TF32_48_ROWS": Switch(
        why=(
            "kept by the model owner. The TF32 tensor-core router (minimax_m3_router_tc, 16-CTA clusters) "
            "routes the 17..48-row generation steps too (9..16 without it), writing the routed experts' NVFP4 input "
            "in the same launch: -116 / -103 us per step at 24 / 32 rows (TP8 microbench, ported from the sm_107 TP8 "
            "target). Its products are TF32, so the logits are not bitwise the fp32 router's"
        ),
        off_restores=(
            "the TF32 router at 9..16 rows only; a 17..48-row generation step routes with the S1B fold at its pinned "
            "row counts (bitwise the stock router + routing) or the fp32 router, the experts quantizing their own "
            "input"
        ),
        turn_off_when=(
            "a numerics question about 17..48-row decode steps (DSpark verify steps of 3..6 requests, 17..48 one-row "
            "requests): turning it off gives the fp32 router's logits there, to tell a routing difference from "
            "another cause in an accuracy or acceptance-length comparison"
        ),
    ),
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


def _read_disabled() -> FrozenSet[str]:
    """The registered ids switched off in this process; logs each unregistered switch variable once."""
    out = set()
    for name, value in os.environ.items():
        if not name.startswith(_PREFIX):
            continue
        item_id = name[len(_PREFIX) :]
        if item_id not in SWITCHES:
            logger.warning(f"{name} is not a switch of this MiniMax-M3.1 ModelCore; ignored")
            continue
        if _is_set(name, value):
            out.add(item_id)
    return frozenset(out)


# The item ids switched off in this process, read once at import.
_DISABLED: FrozenSet[str] = _read_disabled()


def switch_on(item_id: str) -> bool:
    """Whether item ``item_id`` is on in this process (its default unless ``TRTLLM_M31_DISABLE_<item_id>`` is set)."""
    if item_id not in SWITCHES:
        raise KeyError(
            f"{item_id!r} is not a registered switch of this ModelCore (m31_switches.SWITCHES)"
        )
    return item_id not in _DISABLED
