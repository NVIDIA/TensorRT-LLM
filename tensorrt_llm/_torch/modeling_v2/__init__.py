# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained per-target model implementations (generation-server targets).

Nothing here is imported by the rest of the package: a target is imported only where a deployment
selects it explicitly. This module provides the two names the targets import: ``NoTarget``, the
error a target raises when the runtime the engine arguments set is not the one it is written for,
and ``disable_v2_by_default``, a marker for targets that are never chosen implicitly.
"""


class NoTarget(ValueError):
    """Raised by a target at construction when the runtime the engine arguments set is not the one
    it is written for. The message says, in words, which fact ruled the target out."""


def disable_v2_by_default(target: type) -> type:
    """Mark ``target`` as used only where a deployment selects it explicitly.

    A marker only: nothing in this package chooses a target implicitly.
    """
    return target


__all__ = ["NoTarget", "disable_v2_by_default"]
