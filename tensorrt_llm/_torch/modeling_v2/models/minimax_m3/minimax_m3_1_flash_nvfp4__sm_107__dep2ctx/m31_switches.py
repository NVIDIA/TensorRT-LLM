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


SWITCHES: Dict[str, Switch] = {
    "DEP2CTX_ROUTER_BF16S": Switch(
        why=(
            "The router reads the BF16 norm and a 2-term N-stacked BF16 split of its FP32 weight (one cuBLAS BF16 GEMM "
            "with FP32 accumulation + one reduce) instead of TF32 F.linear on the boundary's FP32 copy, and the "
            "pre-MoE boundary writes no FP32 copy (2 B instead of 4 B per element). Not bitwise the TF32 "
            "router: the logits are closer to the FP64 product (16 significant weight bits against TF32's 11) and the "
            "top-4 agrees with FP64 at least as often (test_modeling_v2_m31_dep2ctx_router_bf16s_gpu.py); +3.1 MB of "
            "weight per MoE layer and a 32 MiB cuBLAS workspace per stream. Kept by the model owner."
        ),
        off_restores=(
            "the TF32 router on the boundary's FP32 copy (MiniMaxM3Gate), bit for bit the path before this item; with "
            "it a staged MegaMoE boundary may also leave the BF16 norm out (DEP2CTX_NORMQ_STAGE_DROP_NORM)"
        ),
        turn_off_when=(
            "routing must match the TF32 router bit for bit (a comparison against a deployment or a reference that "
            "routes with TF32 F.linear), or the extra weight / cuBLAS workspace does not fit"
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
