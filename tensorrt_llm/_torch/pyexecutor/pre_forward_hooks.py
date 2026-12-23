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


#: The smallest CUDA graph batch the next forward may pad to (0: none). A hook sets it for the step it runs before
#: (``CUDAGraphRunner._get_padded_batch`` reads it); e.g. a lockstep model whose larger graphs hold a different
#: collective path than its smaller ones keeps every group of a step on the same side.
_GRAPH_MIN_BATCH = 0
#: Model warmup / CUDA graph capture in progress (the runner's ``warmup``): no executor step, hooks that agree on
#: per-step state across processes skip.
_WARMING = 0


#: ``set_graph_min_batch(EAGER)``: the next forward runs eager (no graph replay, no padding), e.g. a lockstep model's
#: step whose groups all take a group-local path that no captured graph holds.
EAGER = -1


def set_graph_min_batch(batch_size: int) -> None:
    global _GRAPH_MIN_BATCH
    _GRAPH_MIN_BATCH = int(batch_size)


def graph_min_batch() -> int:
    return 0 if _WARMING else max(_GRAPH_MIN_BATCH, 0)


def graph_eager() -> bool:
    """The next forward must not replay a CUDA graph (``set_graph_min_batch(EAGER)``; never during warmup)."""
    return not _WARMING and _GRAPH_MIN_BATCH == EAGER


def warming() -> bool:
    return _WARMING > 0


class warmup_scope:
    """``with warmup_scope():`` around model warmup and graph capture."""

    def __enter__(self):
        global _WARMING
        _WARMING += 1
        return self

    def __exit__(self, *exc):
        global _WARMING
        _WARMING -= 1
        return False
