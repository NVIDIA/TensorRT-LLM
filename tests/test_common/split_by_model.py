# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shard a CI stage so that the tests of one model run in one shard, one after another.

pytest-split's ``least_duration`` algorithm balances every test on its own, so the tests of one
model in a stage spread over its shards. Tests of one model that run back to back in one pytest
session find its weights in the page cache, and those of one size hand each other the MPI worker
pool of that size (``test_common/session_reuse.py``) with the kernels it built and tuned; spread
over shards, each of them builds those again.

With ``--split-by-model``, ``least_duration`` balances units instead of tests. The tests that load
one model (``session_prefetcher.model_ref_of``) form one unit, cut in list order into pieces no
longer than a shard's even share of the stage; every other test is a unit of its own. Units go to
the shard with the least recorded time, longest first, as tests do in ``least_duration``, and a
shard runs its units in the order of their first test in the list. The partition depends only on
the collected tests, their recorded durations and the number of shards, so every shard of a stage
computes the same one.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import pytest

from test_common.session_prefetcher import model_ref_of

if TYPE_CHECKING:
    from pytest_split.algorithms import TestGroup

OPTION = "--split-by-model"
FACTOR_OPTION = "--split-by-model-follower-factor"
# Share of its recorded duration that a test takes when it follows a test of its model in a shard,
# for durations recorded without that order (``.test_durations`` averages each test over every
# stage that runs it). CI runs of this split measured the tests after the first of their model at
# 0.78-0.88 of their 7-day medians.
FOLLOWER_DURATION_FACTOR = 0.85


def add_option(parser: pytest.Parser) -> None:
    """Register ``--split-by-model`` with pytest."""
    parser.addoption(
        OPTION,
        action="store_true",
        default=False,
        help="With pytest-split's least_duration, keep the tests of one model in one shard.",
    )
    parser.addoption(
        FACTOR_OPTION,
        type=float,
        default=FOLLOWER_DURATION_FACTOR,
        help="With --split-by-model, the share of its recorded duration that a test following a "
        "test of its model in a shard counts when shards are filled.",
    )


def _model_key(item: pytest.Item) -> str | None:
    """The model ``item`` loads, or None when it declares none."""
    model = model_ref_of(item)
    return model if isinstance(model, str) and model else None


def build_units(
    keys: Sequence[str | None],
    durations: Sequence[float],
    splits: int,
    follower_factor: float = FOLLOWER_DURATION_FACTOR,
) -> list[list[int]]:
    """Group test indices into the units that shards receive whole.

    Args:
        keys: Per test, the model it loads, or None.
        durations: Per test, its recorded or estimated duration.
        splits: The number of shards.
        follower_factor: The share of its duration that a test after the first of its piece counts.

    Returns:
        Units as lists of test indices in list order: the tests of one model, cut into pieces whose
        expected duration (see :func:`expected_durations`) is no longer than
        ``sum(durations) / splits`` (a single longer test stays one piece), and one unit per test
        without a model. When that gives fewer units than shards but there are at least
        as many tests as shards, one unit per test instead, so that no shard is left empty.
    """
    share = sum(durations) / splits
    units: list[list[int]] = []
    by_model: dict[str, list[int]] = {}
    for index, key in enumerate(keys):
        if key is None:
            units.append([index])
        else:
            by_model.setdefault(key, []).append(index)
    for indices in by_model.values():
        piece: list[int] = []
        piece_duration = 0.0
        for index in indices:
            if piece and piece_duration + durations[index] * follower_factor > share:
                units.append(piece)
                piece, piece_duration = [], 0.0
            piece_duration += durations[index] * (follower_factor if piece else 1.0)
            piece.append(index)
        units.append(piece)
    if len(units) < splits <= len(keys):
        return [[index] for index in range(len(keys))]
    return units


def assign_units(
    units: list[list[int]], durations: Sequence[float], names: Sequence[str], splits: int
) -> list[list[int]]:
    """Place units on shards the way ``least_duration`` places tests.

    Units are taken longest first, ties broken by the name of their first test and then by their
    order in ``units``, and each goes to the shard with the least time so far, ties broken by shard
    index. Where every unit is a single test, this is ``least_duration``'s placement.

    Returns:
        Per shard, its test indices: its units in the order of their first test, each unit's tests
        in list order.
    """
    unit_durations = [sum(durations[i] for i in unit) for unit in units]
    order = sorted(range(len(units)), key=lambda u: (-unit_durations[u], names[units[u][0]]))
    heap = [(0.0, shard) for shard in range(splits)]
    heapq.heapify(heap)
    per_shard: list[list[int]] = [[] for _ in range(splits)]
    for unit in order:
        load, shard = heapq.heappop(heap)
        per_shard[shard].append(unit)
        heapq.heappush(heap, (load + unit_durations[unit], shard))
    return [
        [index for unit in sorted(shard_units, key=lambda u: units[u][0]) for index in units[unit]]
        for shard_units in per_shard
    ]


def split_by_model(
    splits: int,
    items: list[pytest.Item],
    durations: dict[str, float],
    model_key: Callable[[pytest.Item], str | None] = _model_key,
    follower_factor: float = FOLLOWER_DURATION_FACTOR,
) -> list[TestGroup]:
    """``least_duration`` over units of one model's tests; returns pytest-split's ``TestGroup`` list.

    Tests without a recorded duration count the mean of the recorded ones, and ties go by
    ``str(item)``, as in pytest-split. A test after the first of its unit counts
    ``follower_factor`` of its duration.
    """
    from pytest_split.algorithms import TestGroup

    recorded = {item.nodeid: durations[item.nodeid] for item in items if item.nodeid in durations}
    mean = sum(recorded.values()) / len(recorded) if recorded else 1.0
    item_durations = [recorded.get(item.nodeid, mean) for item in items]
    names = [str(item) for item in items]
    units = build_units(
        [model_key(item) for item in items], item_durations, splits, follower_factor
    )
    expected = expected_durations(units, item_durations, follower_factor)
    groups = []
    for indices in assign_units(units, expected, names, splits):
        chosen = set(indices)
        groups.append(
            TestGroup(
                selected=[items[i] for i in indices],
                deselected=[item for i, item in enumerate(items) if i not in chosen],
                duration=sum(expected[i] for i in indices),
            )
        )
    return groups


def expected_durations(
    units: list[list[int]],
    durations: Sequence[float],
    follower_factor: float = FOLLOWER_DURATION_FACTOR,
) -> list[float]:
    """Per test, the duration expected when it runs in its unit.

    A test that runs right after another test of its model reuses that test's worker pool and
    kernels, so every test of a unit after the first counts ``follower_factor`` of its recorded
    duration: ``FOLLOWER_DURATION_FACTOR`` for durations recorded without that order, 1 for
    durations a stage family recorded with it. Placing units by these durations gives the shard
    that holds a unit the extra work its warm tests leave room for, instead of leaving it idle at
    the end.
    """
    expected = list(durations)
    for unit in units:
        for index in unit[1:]:
            expected[index] = durations[index] * follower_factor
    return expected


def install_if_enabled(config: pytest.Config) -> bool:
    """Route pytest-split's ``least_duration`` through :func:`split_by_model` under the option.

    pytest-split 0.11.0 splits with ``Algorithms["least_duration"].value(splits, items,
    durations)``, an instance of ``LeastDurationAlgorithm``, so replacing that class's ``__call__``
    reroutes it. The original ``__call__`` comes back when the session ends.

    Returns:
        Whether the split now keeps the tests of one model together.
    """
    if not config.getoption(OPTION, default=False):
        return False
    from pytest_split import algorithms

    original = algorithms.LeastDurationAlgorithm.__call__
    follower_factor = config.getoption(FACTOR_OPTION, default=FOLLOWER_DURATION_FACTOR)

    def _call(
        self: algorithms.LeastDurationAlgorithm,
        splits: int,
        items: list[pytest.Item],
        durations: dict[str, float],
    ) -> list[TestGroup]:
        return split_by_model(splits, items, durations, follower_factor=follower_factor)

    algorithms.LeastDurationAlgorithm.__call__ = _call
    config.add_cleanup(lambda: setattr(algorithms.LeastDurationAlgorithm, "__call__", original))
    return True
