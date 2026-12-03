# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the level layout of a level method, derived where the KV cache managers are built.

The user names a level method in ``kv_cache_compression_config`` and may write the shares of the cache levels
in ``kv_cache_config.level_mix``. Which levels are built, and which cells of the transition matrix exist, is
the method's own: its CLASS declares them (``requires_levels``, ``requires_transfers``,
``transition_overrides``). So the layout is known only once the method object exists, and it is derived here,
from what the user wrote and what the class declares, every time a builder asks:

- the executor's builder (``KvCacheCreator``), which builds one method object through main's factory to read
  the declarations before any manager exists;
- every ``KVCacheManagerV2``, for the method object it was handed as its codec provider.

Nothing is ever written into a configuration object: a ``KvCacheConfig`` that named a level method for one
LLM is the same object afterwards, and another LLM built from it with nothing else configured is main.

This module imports nothing at load time and is imported only when a level method or a ``level_mix`` without a
mode is configured.
"""

from typing import Optional, Tuple

#: The cache levels that hold low precision, by name.
LOW_LEVELS = ("gpu.lo", "host.lo", "disk.lo")


def is_level_method(method: Optional[object]) -> bool:
    """Whether ``method`` is a level method object (the mark is on its CLASS: main's tests hand Mock
    providers to the manager, and a Mock answers every attribute)."""
    return bool(getattr(type(method), "is_level_method", False))


def method_low_levels(method: Optional[object]) -> Tuple[str, ...]:
    """The low-precision levels a level method declares: its ``requires_levels`` and the levels the cells it
    defines name (``requires_transfers``, ``transition_overrides``), in the order gpu, host, disk."""
    names = [str(level) for level in getattr(method, "requires_levels", ()) or ()]
    for src, dst in getattr(method, "requires_transfers", ()) or ():
        names += [str(src), str(dst)]
    for src, dst in dict(getattr(method, "transition_overrides", {}) or {}):
        names += [str(src), str(dst)]
    return tuple(level for level in LOW_LEVELS if level in names)


def requested_level_mix(kv_cache_config: Optional[object], method: Optional[object] = None) -> Optional[object]:
    """``kv_cache_config.level_mix`` as the level-mix code reads it (a ``KvLevelMixConfig`` with ``mode``),
    for a manager that is built with ``method``; None when no level layout is asked for (main's cache tiers).

    Without a level method it is what the user wrote (the engineering spelling). With one whose config class
    is a ``KvLevelMethodConfig`` it is that class's answer for what the user wrote and what the method's class
    declares (``KvLevelMethodConfig.level_layout``): a derived object, never stored anywhere.

    Raises:
        ValueError: ``level_mix`` gives shares and no method is named; or it disagrees with the method.
    """
    written = getattr(kv_cache_config, "level_mix", None)
    config = getattr(method, "config", None) if is_level_method(method) else None
    if not getattr(type(config), "is_level_method", False):
        if is_level_method(method) and getattr(method, "old_configuration", "") == "cold_page":
            # Main's cold-page compression, configured alone, runs as the cold-page method: its layout is
            # the method's own (gpu.hi, host.lo, disk.lo; main's page), with the shares the user wrote.
            from .level_mix_old_configs import cold_page_layout

            return cold_page_layout(kv_cache_config, getattr(method, "config", None))
        # No level method, or a method object the level-mix runtime builds from another configuration (the
        # cold-page method with main's window): the layout is what level_mix says.
        if written is not None and getattr(written, "mode", "written by hand") is None:
            raise ValueError(
                "kv_cache_config.level_mix gives the shares of the cache levels, but no level method is named. "
                "Name one in kv_cache_compression_config (for example {algorithm: first_last_n}), or remove "
                "level_mix."
            )
        return written
    return config.level_layout(written, low_levels=method_low_levels(method))


def method_label(method: Optional[object]) -> str:
    """How a level method was named, for messages; empty without one named in the configuration."""
    if is_level_method(method) and getattr(method, "old_configuration_text", ""):
        # The method object was built from an old configuration of main: the user's own words.
        return str(method.old_configuration_text)
    config = getattr(method, "config", None) if is_level_method(method) else None
    if not getattr(type(config), "is_level_method", False):
        return ""
    return str(getattr(config, "algorithm", "") or "")
