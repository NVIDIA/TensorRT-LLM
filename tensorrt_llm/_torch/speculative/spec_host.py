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
"""Native host loops for the one-model speculative sampler.

Wraps ``tensorrt_llm.bindings.internal.spec_host`` (compiled into the main
nanobind ``bindings`` module). When the submodule is unavailable or its ABI
differs, ``available()`` returns ``False`` and the caller falls back to the
Python implementation.
"""

from __future__ import annotations

from typing import Any

from tensorrt_llm.logger import logger

ABI_VERSION = 4
ABI_TAG = "trtllm-spec-host-abi4"
SUPPORTS_SLOT_ROWS = True
SUPPORTS_STAGED_SLOTS = True

_module: Any = None
_available: bool | None = None
_logged: set[tuple[str, ...]] = set()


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
            version = getattr(loaded, "ABI_VERSION", None)
            tag = getattr(loaded, "ABI_TAG", None)
            if version != ABI_VERSION or tag != ABI_TAG:
                reason = f"ABI {tag!r} / {version}, expected {ABI_TAG!r} / {ABI_VERSION}"
            else:
                module = loaded
        _module = module
        _available = module is not None
        if not _available:
            logger.warning(
                "Native speculative-sampler host bindings are unavailable "
                f"({reason}); falling back to the Python path."
            )
    return _available


def log_engaged(item: str, site: str) -> None:
    """Log one INFO message per process on first native engagement for ``item``."""
    key = ("engaged", item)
    if key not in _logged:
        _logged.add(key)
        logger.info(f"[spec_host] {item} engaged: {site} ({ABI_TAG})")


def log_declined(item: str, reason: str) -> None:
    """Log one WARNING per process and distinct reason on fallback to Python."""
    key = ("declined", item, reason)
    if key not in _logged:
        _logged.add(key)
        logger.warning(f"[spec_host] {item} declined: {reason}; falling back to Python")


def fused_update(*args: Any) -> tuple[bool, str]:
    """Run ``bindings.internal.spec_host.fused_update``."""
    return _module.fused_update(*args)


def scan_sample(requests: list[Any]) -> tuple[list[int], tuple[Any, ...], bool, bool, bool]:
    """Run ``bindings.internal.spec_host.scan_sample``."""
    return _module.scan_sample(requests)


def scan_sample2(
    requests: list[Any],
    rows: list[Any] | None = None,
    count: int = 0,
    check_verify_len: bool = True,
    check_outputs: bool = True,
) -> tuple[list[int], tuple[Any, ...] | None, bool, bool, bool]:
    """Run ``bindings.internal.spec_host.scan_sample2``."""
    return _module.scan_sample2(requests, rows, count, check_verify_len, check_outputs)


def pack_slots(requests: list[Any], count: int, dest_addr: int) -> int:
    """Write ``py_seq_slot`` of ``requests[:count]`` as int64 to ``dest_addr``."""
    return _module.pack_slots(requests, count, dest_addr)


def pack_int32(lists: tuple[list[int], ...], dest_addr: int, total: int) -> int:
    """Validate (``dest_addr == 0``) or write the int32 concatenation of ``lists``."""
    return _module.pack_int32(lists, dest_addr, total)


def type_check(tp: type) -> tuple[bool, str]:
    """Return ``(plain, reason)`` for the ``fused_update`` plain-type check."""
    return _module.type_check(tp)


def counters() -> dict[str, int]:
    """Return native call and decline counters accumulated in this process."""
    return _module.counters() if _module is not None else {}
