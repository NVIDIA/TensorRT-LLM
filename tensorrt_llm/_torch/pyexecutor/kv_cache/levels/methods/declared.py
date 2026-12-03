# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The level layout of a level method, derived where the KV cache managers are built (never written into a
configuration object). Imports nothing of the package at load time."""

from typing import Optional


def is_level_method(method: Optional[object]) -> bool:
    """Whether ``method`` is a level method object (the mark is on its class: a Mock answers every attribute)."""
    return bool(getattr(type(method), "is_level_method", False))


def requested_cache_levels(
    kv_cache_config: Optional[object], method: Optional[object] = None
) -> Optional[object]:
    """``kv_cache_config.cache_levels`` as the cache-levels code reads it for a manager built with ``method``; None for
    main's cache tiers.

    Raises:
        ValueError: ``cache_levels`` gives shares and no method is named; or it disagrees with the method.
    """
    written = getattr(kv_cache_config, "cache_levels", None)
    config = getattr(method, "config", None) if is_level_method(method) else None
    if not getattr(type(config), "is_level_method", False):
        if is_level_method(method) and getattr(method, "old_configuration", "") == "cold_page":
            # Main's cold-page compression configured alone: the cold-page method's own layout.
            from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.entries import (
                cold_page_layout,
            )

            return cold_page_layout(kv_cache_config, config)
        if written is not None and getattr(written, "mode", "written by hand") is None:
            raise ValueError(
                "kv_cache_config.cache_levels gives the shares of the cache levels, but no level method is named. "
                "Configure the mixed-precision KV dtype or cold-page compression, or remove cache_levels."
            )
        return written
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.level_method import (
        method_low_levels,
    )

    return config.level_layout(written, low_levels=method_low_levels(method))


def method_label(method: Optional[object]) -> str:
    """How a level method was named, for messages; empty without one."""
    if is_level_method(method) and getattr(method, "old_configuration_text", ""):
        return str(method.old_configuration_text)
    config = getattr(method, "config", None) if is_level_method(method) else None
    if not getattr(type(config), "is_level_method", False):
        return ""
    return str(getattr(config, "algorithm", "") or "")
