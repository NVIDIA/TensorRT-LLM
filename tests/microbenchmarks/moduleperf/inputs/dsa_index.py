# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed, request-local index plans for single-token sparse decode."""

from typing import Literal


def index_rows(
    batch: int, kv_len: int, index_topk: int, pattern: Literal["balanced", "hotspot"]
) -> list[list[int]]:
    """Return sorted, unique logical positions per request; ``kv_len`` includes the current token.

    Balanced rows sample at intervals of ``kv_len / index_topk`` and stagger the starting
    phase over one interval. Hotspot rows reuse the same contiguous prefix. The rows
    are not physical cache addresses; the production remapper applies the request's block table.
    """
    if batch <= 0 or not 0 < index_topk < kv_len:
        raise ValueError("index plan requires a nonempty batch and 0 < index_topk < kv_len")
    if pattern == "hotspot":
        return [list(range(index_topk)) for _ in range(batch)]
    if pattern == "balanced":
        return [
            [(slot * kv_len + phase) // index_topk for slot in range(index_topk)]
            # A nonzero first phase reaches beyond the hotspot even at kv_len = index_topk + 1.
            for phase in (1 + row * (kv_len - 1) // batch for row in range(batch))
        ]
    raise ValueError(f"unknown index_pattern: {pattern!r}")
