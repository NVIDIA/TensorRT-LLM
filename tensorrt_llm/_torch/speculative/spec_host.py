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
"""Opt-in native C++17 host loops for speculative sampling and PyExecutor bookkeeping."""

from __future__ import annotations

import os
from typing import Any

from tensorrt_llm.logger import logger

ABI_VERSION = 1
ABI_TAG = "trtllm-spec-host-v1"
SPEC_HOST_ACCEL_ENV_VAR = "TLLM_SPEC_HOST_ACCEL"
SPEC_HOST_FUSED_UPDATE_ENV_VAR = "TLLM_SPEC_HOST_FUSED_UPDATE"
SPEC_HOST_SCAN_SAMPLE_ENV_VAR = "TLLM_SPEC_HOST_SCAN_SAMPLE"
SPEC_HOST_ACCUMULATE_STATS_ENV_VAR = "TLLM_SPEC_HOST_ACCUMULATE_STATS"
SPEC_HOST_FILTER_RESPONSES_ENV_VAR = "TLLM_SPEC_HOST_FILTER_RESPONSES"

_module: Any = None
_available: bool | None = None
_logged: set[tuple[str, ...]] = set()


def enabled(site_env: str) -> bool:
    """Return whether native acceleration for ``site_env`` is opted in (default OFF)."""
    raw = os.environ.get(site_env)
    if raw is None:
        raw = os.environ.get(SPEC_HOST_ACCEL_ENV_VAR)
    return raw is not None and raw.strip().lower() in ("1", "true", "yes", "on")


def available() -> bool:
    """Return whether ``bindings.internal.spec_host`` is loaded with the expected ABI."""
    global _module, _available
    if _available is None:
        reason: str | None = None
        module: Any = None
        try:
            from tensorrt_llm.bindings.internal import spec_host as loaded
        except ImportError as error:
            reason = f"import failed ({error})"
        else:
            version, tag = getattr(loaded, "ABI_VERSION", None), getattr(loaded, "ABI_TAG", None)
            if version != ABI_VERSION or tag != ABI_TAG:
                reason = f"ABI {tag!r} / {version}, expected {ABI_TAG!r} / {ABI_VERSION}"
            else:
                module = loaded
        _module, _available = module, module is not None
        if not _available:
            logger.warning(
                f"Native speculative host bindings unavailable ({reason}); using Python."
            )
    return _available


def get(site_env: str) -> Any:
    """Return the native module when ``site_env`` is opted in and available, else ``None``."""
    return _module if enabled(site_env) and available() else None


def log_engaged(item: str, site: str) -> None:
    if ("engaged", item) not in _logged:
        _logged.add(("engaged", item))
        logger.info(f"[spec_host] {item} engaged: {site} ({ABI_TAG})")


def log_declined(item: str, reason: str) -> None:
    if ("declined", item, reason) not in _logged:
        _logged.add(("declined", item, reason))
        logger.warning(f"[spec_host] {item} declined: {reason}; falling back to Python")


def counters() -> dict[str, int]:
    return _module.counters() if _module is not None else {}


def type_check(tp: type) -> tuple[bool, str]:
    return _module.type_check(tp)
