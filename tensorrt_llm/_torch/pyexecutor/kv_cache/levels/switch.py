# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: what one executor of this process leaves for the KV cache managers it builds.

Nothing here turns the cache levels on. A KV cache manager derives its levels from its own arguments only:
``kv_cache_config.cache_levels`` and the level method it is handed (``levels/methods/declared.py``,
``levels/manager.py: read_cache_levels_switch``); every other place asks the object it has (the manager, the
transceiver's levels). What is kept per process is not a switch:

- the deployment facts the executor's builder knows before any manager exists (``set_deployment_facts``), which
  the managers it builds read;
- the keys of the start-up messages already logged for the current executor (``first_time``).

``new_executor`` forgets both when a new executor starts.

This module imports nothing of the package at load time.
"""

from typing import Optional

#: What the executor knows about its deployment (``levels.table.CacheLevelsFacts``); None without an executor.
_deployment_facts: Optional[object] = None
#: Keys of the start-up messages already logged for this executor (``first_time``).
_announced: set = set()


def new_executor() -> None:
    """A new executor starts: the deployment facts the last one left for its managers, and the start-up messages
    it logged, are forgotten."""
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
