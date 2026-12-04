# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: what one executor of this process leaves for the KV cache managers it builds."""

from typing import Optional

#: What the executor knows about its deployment (``levels.table.CacheLevelsFacts``); None without an executor.
_deployment_facts: Optional[object] = None
#: Keys of the start-up messages already logged for this executor (``first_time``).
_announced: set = set()


def new_executor() -> None:
    """A new executor starts: the deployment facts the last one left for its managers, and the start-up messages it
    logged, are forgotten."""
    global _deployment_facts
    _deployment_facts = None
    _announced.clear()


def set_deployment_facts(facts: Optional[object]) -> None:
    """Remember what the executor knows about its deployment for the managers it builds."""
    global _deployment_facts
    _deployment_facts = facts


def deployment_facts() -> Optional[object]:
    """What the executor of this process left for its managers; None for a manager built without one."""
    return _deployment_facts


def first_time(key: str) -> bool:
    """Whether a start-up message with this key was not logged yet for the current executor."""
    if key in _announced:
        return False
    _announced.add(key)
    return True
