# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Integer-only reference for the one-request four-token host staging contrast."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    slot: int
    positions: tuple
    cached: int
    runtime_length: int
    paged_capacity: int


def singleton(slot, length, compressed, extra=0):
    """Call only on the single unpadded, non-host-fed branch; return None to use ordinary staging."""
    if (
        any(type(v) is not int for v in (slot, length, compressed, extra))
        or slot < 0
        or not 0 <= compressed < length
        or extra < 0
    ):
        return None
    first = length - 1
    cached = first + 4 - compressed
    actual = cached + 4
    if actual + extra > 2**31 - 1:
        return None
    return Step(slot, tuple(range(first, first + 4)), cached, actual, actual + extra)
