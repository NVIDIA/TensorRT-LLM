# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The only os.environ reader in tp4c1 (checks/env_lint.py). M31_TP4C1_DEBUG_* is visible only to debug
variants, and only when the config enables debug; production bytes never read env."""

from __future__ import annotations

import os

#: M31_TP4C1_DEBUG_<name> (and the pre-rename M3_LLK_DEBUG_<name>; PREFIX wins when both name one knob): values a
#: debug variant of the hoist blocks reads through ``BuildContext.debug``.
#: Why it exists: a debug variant can take a value without a code edit while production variants read no environment.
#: Default: off: read only by ``Debug(enabled=True)`` (once, when the runtime is built) and handed only to a variant
#: with ``debug=True``. The served TP4 ModelCore builds ``Debug()`` (disabled) and no debug variant ships, so nothing
#: in the repository reads or sets these knobs.
#: Turn it on: only for a local debug variant with a debug-enabled runtime, never for serving.
PREFIX = "M31_TP4C1_DEBUG_"
OLD_PREFIX = "M3_LLK_DEBUG_"


def _knobs(src) -> dict[str, str]:
    out = {k[len(OLD_PREFIX) :]: v for k, v in src.items() if k.startswith(OLD_PREFIX)}
    out.update({k[len(PREFIX) :]: v for k, v in src.items() if k.startswith(PREFIX)})
    return out


class DebugDisabled(PermissionError):
    pass


class Debug:
    def __init__(self, enabled: bool = False, environ=None):
        self.enabled = enabled
        src = os.environ if environ is None else environ
        self._vals = _knobs(src) if enabled else {}

    def get(
        self, name: str, default: str | None = None, *, variant_is_debug: bool = False
    ) -> str | None:
        if not (self.enabled and variant_is_debug):
            raise DebugDisabled(
                f"debug knob {PREFIX}{name} read outside a debug variant/debug config"
            )
        return self._vals.get(name, default)

    def snapshot(self) -> dict[str, str]:
        return dict(self._vals)


#: H1_DBG, H1_DIE, H1_NOSPEC: host debug knobs that ``.cu`` copies of these kernels read with getenv where they were
#: developed; ``host_env_set`` reports which are set. Why it exists: a record of the debug knobs a process ran with.
#: Default: off (unset); production requires all unset. Turn it on: never for serving. No source file in this
#: repository reads these names, and nothing calls ``host_env_set``.
HOST_DEBUG_ENV = ("H1_DBG", "H1_DIE", "H1_NOSPEC")


def host_env_set(names=HOST_DEBUG_ENV) -> dict[str, str]:
    """Host debug knobs read by byte-identical .cu copies via getenv; production requires all unset."""
    return {k: os.environ[k] for k in names if k in os.environ}


def stray_debug_env() -> list[str]:
    """M31_TP4C1_DEBUG_* (or the old prefix) set while debug is off: reported in the receipt, never honoured."""
    # The knob names only (PREFIX's comment); nothing in the repository calls this.
    return sorted(k for k in os.environ if k.startswith((PREFIX, OLD_PREFIX)))
