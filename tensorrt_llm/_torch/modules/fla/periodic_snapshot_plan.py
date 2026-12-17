# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-only geometry of periodic GDN checkpoints inside a model forward."""

from collections.abc import Sequence
from typing import NamedTuple


class PeriodicSnapshotEntry(NamedTuple):
    """Absolute token positions of a context chunk and its interior checkpoints."""

    start: int
    end: int
    points: tuple[int, ...]

    @property
    def final_row(self) -> int:
        """Scratch row that preserves the terminal state during publication."""
        return len(self.points)


def make_periodic_snapshot_entry(
    start: int,
    end: int,
    points: Sequence[int],
    interval: int,
    capacity: int,
    conv_width: int,
) -> PeriodicSnapshotEntry | None:
    """Plan the entire suffix only if every interior checkpoint can be staged.

    The endpoint uses ordinary context publication. The convolution windows at
    interior points must lie entirely inside the current chunk. No checkpoint
    interval or prompt length is inferred from the model name.
    """
    if interval <= 0 or conv_width <= 0 or interval < conv_width:
        return None
    if start < 0 or start % interval or end <= start or capacity < 2:
        return None
    count = (end - start - 1) // interval
    if count == 0 or count + 1 > capacity:
        return None
    interior = tuple(point for point in points if start < point < end)
    expected = tuple(range(start + interval, end, interval))
    if interior != expected:
        return None
    return PeriodicSnapshotEntry(start, end, interior)
