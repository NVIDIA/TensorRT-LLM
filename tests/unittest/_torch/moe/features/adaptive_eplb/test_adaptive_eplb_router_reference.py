# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host reference of the adaptive balancer's dispatch-router route (:mod:`adaptive_route_host`).

This module contains no tests. The ``test_`` prefix lets CBTS find direct importers.
"""

from __future__ import annotations

from typing import Sequence

from tensorrt_llm._torch.moe.kernels.adaptive_route_host import (
    K_EXPERT,
    K_RANK,
    K_TOKEN,
    adaptive_route_bound,
    adaptive_route_copy_of,
    adaptive_route_point,
    adaptive_route_slot,
    slots_of,
    unpack_adaptive_route_table,
)

unpack = unpack_adaptive_route_table
bound = adaptive_route_bound
point = adaptive_route_point
copy_of = adaptive_route_copy_of
slot = adaptive_route_slot


def copy_shares(copies: int, cumulative: Sequence[int]) -> list[int]:
    """Each copy's share of the ``2^32`` points under :func:`copy_of`, in points."""
    out, below = [], 0
    for k in range(copies):
        top = (1 << 32) if k == copies - 1 else max(bound(cumulative[k]), below)
        out.append(top - below)
        below = top
    return out


__all__ = [
    "K_EXPERT",
    "K_RANK",
    "K_TOKEN",
    "bound",
    "copy_of",
    "copy_shares",
    "point",
    "slot",
    "slots_of",
    "unpack",
]
