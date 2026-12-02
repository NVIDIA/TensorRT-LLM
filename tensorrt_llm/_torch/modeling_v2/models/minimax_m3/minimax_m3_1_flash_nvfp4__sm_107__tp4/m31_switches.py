# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The environment switches this ModelCore keeps (the model owner's decision), read once at import.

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


# Both are the model owner's: kept as off-switches. The TP4 whole-chain port runs at the served 8-row decode
# shape (c1, K7) only.
SWITCHES: Dict[str, Switch] = {
    "TP4_WHOLECHAIN": Switch(
        why=(
            "the TP4 whole-chain port: at the 8-row decode shape the MoE engine is the reference fused engine on this "
            "ModelCore's m3_moe state (TP4_MOE_ENGINE: m3_moe's routing and sums bit for bit, the reference "
            "scheduling keys), and, with TP4WC_HOIST, the hoisted MoE-boundary block, whose numerics are not bitwise"
        ),
        off_restores=(
            "m3_moe at 8 rows (no reference engine) and no hoisted block: TP4_WHOLECHAIN off turns TP4WC_HOIST off too"
        ),
        turn_off_when=(
            "to compare a run against the plain m3_moe decode chain (an accuracy or acceptance-length question about "
            "the port), or when the reference engine fails or misbehaves on a new build, driver or device; costs "
            "8-row decode latency"
        ),
    ),
    "TP4WC_HOIST": Switch(
        why=(
            "at the 8-row decode shape a MoE layer entered through the deferred QKV front runs the reference "
            "MoE-boundary block (the o_proj GEMV with 16 router CTAs, the all-reduce + norm post, the fused engine on "
            "die-local expert shards): -8.19 us per layer in chain; its numerics are accuracy-gated, not bitwise (the "
            "per-token NVFP4 FC1 activation scale, routing from folded router weights)"
        ),
        off_restores=(
            "the TP4_MOE_ENGINE / m3_moe chain on those layers: this ModelCore's o_proj, attention boundary, router "
            "and engine (static 1.0 FC1 activation scale, unfolded router weights)"
        ),
        turn_off_when=(
            "to rule the hoist's not-bitwise numerics out of an accuracy or acceptance-length regression, or when its "
            "post hangs or traps at its rx deadline on a new build, driver or topology; costs 8-row decode latency"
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
