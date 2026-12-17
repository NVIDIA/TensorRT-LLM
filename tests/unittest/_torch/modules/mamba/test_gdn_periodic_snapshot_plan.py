# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of checkpoint eligibility and staging capacity."""

import pytest

from tensorrt_llm._torch.modules.fla.periodic_snapshot_plan import make_periodic_snapshot_entry

pytestmark = pytest.mark.cpu_only


def test_long_suffix_keeps_every_interior_checkpoint() -> None:
    start, end = 60_736, 68_489
    points = tuple(range(832, end, 832))
    entry = make_periodic_snapshot_entry(start, end, points, 832, 10, 3)

    assert entry is not None
    assert (entry.start, entry.end) == (start, end)
    assert entry.points == (
        61_568,
        62_400,
        63_232,
        64_064,
        64_896,
        65_728,
        66_560,
        67_392,
        68_224,
    )
    assert entry.final_row == 9


def test_terminal_boundary_is_not_an_extra_interior_checkpoint() -> None:
    entry = make_periodic_snapshot_entry(128, 320, (64, 128, 192, 256, 320), 64, 3, 3)

    assert entry is not None
    assert entry.points == (192, 256)
    assert entry.final_row == 2


@pytest.mark.parametrize(
    "start,end,points,interval,capacity,conv_width",
    [
        (0, 200, (64, 128, 192), 64, 3, 3),  # No row for the terminal state.
        (1, 200, (64, 128, 192), 64, 4, 3),  # Unaligned restored prefix.
        (0, 200, (64, 192), 64, 4, 3),  # A required checkpoint is absent.
        (0, 200, (64, 96, 128, 192), 64, 5, 3),  # Additional branch boundary.
        (0, 200, (64, 128, 192), 0, 4, 3),  # Periodic snapshots are disabled.
        (0, 2, (1,), 1, 2, 3),  # Convolution history crosses the chunk start.
        (128, 128, (), 64, 4, 3),  # Empty suffix.
        (128, 127, (), 64, 4, 3),  # Reversed suffix.
        (128, 192, (192,), 64, 4, 3),  # Nothing to merge before the endpoint.
    ],
    ids=[
        "terminal-staging-shortage",
        "unaligned-start",
        "missing-checkpoint",
        "extra-checkpoint",
        "disabled",
        "conv-window-too-long",
        "empty-suffix",
        "reversed-suffix",
        "no-interior-checkpoint",
    ],
)
def test_unsupported_plan_keeps_ordinary_chunking(
    start: int,
    end: int,
    points: tuple[int, ...],
    interval: int,
    capacity: int,
    conv_width: int,
) -> None:
    assert make_periodic_snapshot_entry(start, end, points, interval, capacity, conv_width) is None
