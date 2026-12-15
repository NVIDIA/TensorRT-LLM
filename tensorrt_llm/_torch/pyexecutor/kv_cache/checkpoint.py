# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional placement policies for request-region checkpoints."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class CheckpointContext:
    """Inputs for one request before the scheduler chooses a context chunk."""

    request_id: int
    prompt_len: int
    default_points: tuple[int, ...]


class CheckpointPolicy(Protocol):
    """Propose prompt positions. The manager aligns the positions and commits the state."""

    def plan(self, context: CheckpointContext) -> Iterable[int]: ...


@runtime_checkable
class _EstimatesSnapshots(Protocol):
    def estimate_snapshots(self, capacity: int, num_requests: int) -> int: ...


def estimate_snapshots(
    policy: CheckpointPolicy, capacity: int, num_requests: int, fallback: int
) -> int:
    """Estimate retained copies only. The manager reserves the live slots separately."""
    if isinstance(policy, CompositeCheckpoint) and policy.policies:
        # Before scheduling we cannot know which proposals coincide. Count each as an upper bound.
        return min(
            capacity,
            sum(
                estimate_snapshots(item, capacity, num_requests, fallback)
                for item in policy.policies
            ),
        )
    if not isinstance(policy, _EstimatesSnapshots):
        return fallback
    count = policy.estimate_snapshots(capacity, num_requests)
    if type(count) is not int or count < 0:
        raise ValueError("A checkpoint estimate must be a nonnegative integer")
    return count


@dataclass(frozen=True)
class PeriodicCheckpoint:
    """Propose one snapshot per full interval of prompt tokens."""

    interval: int

    def __post_init__(self) -> None:
        if type(self.interval) is not int or self.interval <= 0:
            raise ValueError("The checkpoint interval must be a positive integer")

    def plan(self, context: CheckpointContext) -> range:
        return range(self.interval, context.prompt_len + 1, self.interval)

    def estimate_snapshots(self, capacity: int, num_requests: int) -> int:
        return capacity // self.interval


@dataclass(frozen=True)
class CompositeCheckpoint:
    """Combine proposals. The manager deduplicates positions after alignment."""

    policies: tuple[CheckpointPolicy, ...]

    def plan(self, context: CheckpointContext) -> Iterable[int]:
        for policy in self.policies:
            yield from policy.plan(context)


def plan_checkpoints(
    context: CheckpointContext,
    policies: Mapping[int, CheckpointPolicy | None],
    align: Callable[[list[int]], Sequence[int]],
) -> dict[int, list[int]]:
    """Map each scheduler boundary to the groups that must publish there."""
    selected: dict[int, list[int]] = {}
    for group, policy in policies.items():
        points = context.default_points if policy is None else policy.plan(context)
        unique = set()
        for point in points:
            if type(point) is not int or not 0 < point <= context.prompt_len:
                raise ValueError(f"Invalid snapshot point {point!r} for group {group}")
            unique.add(point)
        for point in sorted(set(align(sorted(unique)))):
            selected.setdefault(point, []).append(group)
    return selected
