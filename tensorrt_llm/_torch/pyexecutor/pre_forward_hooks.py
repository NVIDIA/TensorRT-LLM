# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-step hooks a model registers to see the scheduled batch before each forward (host side, outside CUDA graphs).

``PyExecutor._forward_step`` calls ``run(scheduled_requests, tokens_per_generation_request)`` first; nothing is
registered by default, so the call costs one list check. A model uses it to write per-step device state that a captured
graph reads at replay (for example the shared expert-parallel MoE's count of real rows, so graph padding and dummy rows
are routed as padding).
"""

from typing import Any, Callable, List

HOOKS: List[Callable[[Any, int], None]] = []


def register(fn: Callable[[Any, int], None]) -> None:
    """Call ``fn(scheduled_requests, tokens_per_generation_request)`` before every forward of this process."""
    if fn not in HOOKS:
        HOOKS.append(fn)


def run(scheduled_requests: Any, tokens_per_generation_request: int) -> None:
    for fn in HOOKS:
        fn(scheduled_requests, tokens_per_generation_request)
