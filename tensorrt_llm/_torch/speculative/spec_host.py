# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Opt-in native C++ host loops for speculative sampling and spec-stats bookkeeping."""

from __future__ import annotations

import os
from types import ModuleType

from tensorrt_llm.logger import logger

__all__ = [
    "ABI_TAG",
    "ABI_VERSION",
    "SPEC_HOST_ACCEL_ENV_VAR",
    "SPEC_HOST_ACCUMULATE_STATS_ENV_VAR",
    "SPEC_HOST_FUSED_UPDATE_ENV_VAR",
    "SPEC_HOST_SCAN_SAMPLE_ENV_VAR",
    "available",
    "counters",
    "enabled",
    "get",
    "log_declined",
    "log_engaged",
    "type_check",
]

ABI_VERSION = 1
ABI_TAG = "trtllm-spec-host-v1"
SPEC_HOST_ACCEL_ENV_VAR = "TLLM_SPEC_HOST_ACCEL"
SPEC_HOST_FUSED_UPDATE_ENV_VAR = "TLLM_SPEC_HOST_FUSED_UPDATE"
SPEC_HOST_SCAN_SAMPLE_ENV_VAR = "TLLM_SPEC_HOST_SCAN_SAMPLE"
SPEC_HOST_ACCUMULATE_STATS_ENV_VAR = "TLLM_SPEC_HOST_ACCUMULATE_STATS"

_TRUTHY = frozenset(("1", "true", "yes", "on"))
_FALSY = frozenset(("0", "false", "no", "off"))
_module: ModuleType | None = None
_available: bool | None = None


def _parse_bool_env(env_var: str) -> bool | None:
    """Parse an optional boolean environment variable.

    Returns ``True``/``False`` for recognized values, ``None`` when unset or
    empty, and warns once before returning ``None`` for unrecognized values.
    """
    raw = os.environ.get(env_var)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if not norm:
        return None
    if norm in _TRUTHY:
        return True
    if norm in _FALSY:
        return False
    logger.warning_once(
        f"[spec_host] Ignoring unrecognized {env_var}={raw!r}; expected one of 1/true/yes/on or 0/false/no/off",
        key=("spec_host", "bad_env", env_var, raw),
    )
    return None


def enabled(site_env: str) -> bool:
    """Return whether native acceleration for ``site_env`` is opted in (default OFF).

    Args:
        site_env: Per-loop environment variable name overriding ``TLLM_SPEC_HOST_ACCEL``.
    """
    site_val = _parse_bool_env(site_env)
    if site_val is not None:
        return site_val
    return bool(_parse_bool_env(SPEC_HOST_ACCEL_ENV_VAR))


def available() -> bool:
    """Return whether ``bindings.internal.spec_host`` is loaded with the expected ABI."""
    global _module, _available
    if _available is None:
        reason: str | None = None
        module: ModuleType | None = None
        try:
            from tensorrt_llm.bindings.internal import spec_host as loaded
        except ImportError as error:
            reason = f"import failed ({error})"
        else:
            ver, tag = getattr(loaded, "ABI_VERSION", None), getattr(loaded, "ABI_TAG", None)
            module = loaded if (ver, tag) == (ABI_VERSION, ABI_TAG) else None
            reason = None if module is not None else f"ABI {tag!r}/{ver}"
        _module, _available = module, module is not None
        if not _available:
            logger.warning_once(
                f"Native speculative host bindings unavailable ({reason}); using Python.",
                key=("spec_host", "unavailable", reason),
            )
    return _available


def get(site_env: str) -> ModuleType | None:
    """Return the native ``spec_host`` submodule when ``site_env`` is enabled and ABI-compatible.

    Args:
        site_env: Per-loop environment variable controlling the calling site.
    """
    return _module if enabled(site_env) and available() else None


def log_engaged(item: str, site: str) -> None:
    """Log once at INFO when a native loop first engages.

    Args:
        item: Native helper name (e.g. ``fused_update``).
        site: Python call site label.
    """
    logger.info_once(
        f"[spec_host] {item} engaged: {site} ({ABI_TAG})",
        key=("spec_host", "engaged", item),
    )


def log_declined(item: str, reason: str) -> None:
    """Log once at WARNING when a native loop declines and falls back to Python.

    Args:
        item: Native helper name (e.g. ``fused_update``).
        reason: Specific gate failure or fallback reason.
    """
    logger.warning_once(
        f"[spec_host] {item} declined: {reason}; falling back to Python",
        key=("spec_host", "declined", item, reason),
    )


def counters() -> dict[str, int]:
    """Return native invocation, decline, generic-type, and cache-hit counters."""
    return _module.counters() if available() else {}


def type_check(tp: type) -> tuple[bool, str]:
    """Check whether ``tp`` satisfies the plain-``__dict__`` invariant for ``fused_update``.

    Args:
        tp: Python request class to inspect.
    """
    return _module.type_check(tp) if available() else (False, "native spec_host unavailable")
