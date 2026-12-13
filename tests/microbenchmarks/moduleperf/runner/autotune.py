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

"""Untimed autotune/pre-pass lifecycle.

The core does not know which tuner a module uses.  It provides one explicit,
untimed callable invocation before measurement so lazy tactic selection, JIT
compilation, and shape discovery happen outside timed iterations.  Adapter-
specific tuner cache management remains in ``adapter.reset``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..adapters.base import ModuleAdapterSkip


@dataclass(frozen=True)
class AutotuneResult:
    status: str  # "success" | "failed" | "skipped"
    calls: int
    elapsed_ms: float
    error_type: Optional[str] = None
    error: Optional[str] = None


def _inference_scope() -> Any:
    """Use torch.inference_mode when torch is already available, else a no-op."""
    from contextlib import nullcontext

    try:
        import torch
    except ImportError:
        return nullcontext()
    return torch.inference_mode()


def run_untimed_prepass(
    fn: Callable[[], Any], *, enabled: bool = True, calls: int = 1
) -> AutotuneResult:
    """Run ``fn`` untimed and report the lifecycle status.

    Report adapter skips separately from failures so all ranks agree on the candidate outcome.
    """
    if not enabled:
        return AutotuneResult(status="skipped", calls=0, elapsed_ms=0.0)
    if calls <= 0:
        raise ValueError("autotune prepass calls must be > 0")
    start = time.perf_counter()
    try:
        with _inference_scope():
            for _ in range(calls):
                fn()
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return AutotuneResult(
            status="skipped" if isinstance(exc, ModuleAdapterSkip) else "failed",
            calls=0,
            elapsed_ms=elapsed_ms,
            error_type=type(exc).__name__,
            error=str(exc),
        )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return AutotuneResult(status="success", calls=int(calls), elapsed_ms=elapsed_ms)


__all__ = ["AutotuneResult", "run_untimed_prepass"]
