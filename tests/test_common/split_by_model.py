# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shard a CI stage so that the tests of one model run in one shard, one after another.

pytest-split's ``least_duration`` algorithm balances every test on its own, so the tests of one
model in a stage spread over its shards. Tests of one model that run back to back in one pytest
session hand each other the MPI worker pool (``test_common/session_reuse.py``) with the kernels it
built and tuned, and find the weights in the page cache; spread over shards, each of them builds
those again.

With ``--split-by-model``, ``least_duration`` balances units instead of tests. The tests that load
one model (as ``session_prefetcher`` finds it) form one unit, cut in list order into pieces no
longer than a shard's even share of the stage; every other test is a unit of its own. Units go to
the shard with the least recorded time, longest first, as tests do in ``least_duration``, and a
shard runs its units in the order of their first test in the list. The partition depends only on
the collected tests, their recorded durations and the number of shards, so every shard of a stage
computes the same one.
"""

import heapq
from typing import Callable, Dict, List, Optional, Sequence

from test_common.session_prefetcher import _model_dir_of

OPTION = "--split-by-model"
# Share of its recorded duration that a test takes when it follows a test of its model in a shard.
# CI runs of this split measured the tests after the first of their model at 0.78-0.88 of their
# 7-day medians.
FOLLOWER_DURATION_FACTOR = 0.85


def add_option(parser) -> None:
    """Register ``--split-by-model`` with pytest."""
    parser.addoption(
        OPTION,
        action="store_true",
        default=False,
        help="With pytest-split's least_duration, keep the tests of one model in one shard.",
    )


def _model_key(item) -> Optional[str]:
    """The model directory ``item`` loads, or None when it declares none."""
    model_dir = _model_dir_of(item)
    return model_dir if isinstance(model_dir, str) and model_dir else None


def build_units(
    keys: Sequence[Optional[str]], durations: Sequence[float], splits: int
) -> List[List[int]]:
    """Group test indices into the units that shards receive whole.

    Args:
        keys: Per test, the model it loads, or None.
        durations: Per test, its recorded or estimated duration.
        splits: The number of shards.

    Returns:
        Units as lists of test indices in list order: the tests of one model, cut into pieces no
        longer than ``sum(durations) / splits`` (a single longer test stays one piece), and one unit
        per test without a model.
    """
    share = sum(durations) / splits
    units: List[List[int]] = []
    by_model: Dict[str, List[int]] = {}
    for index, key in enumerate(keys):
        if key is None:
            units.append([index])
        else:
            by_model.setdefault(key, []).append(index)
    for indices in by_model.values():
        piece: List[int] = []
        piece_duration = 0.0
        for index in indices:
            if piece and piece_duration + durations[index] > share:
                units.append(piece)
                piece, piece_duration = [], 0.0
            piece.append(index)
            piece_duration += durations[index]
        units.append(piece)
    return units


def assign_units(
    units: List[List[int]], durations: Sequence[float], names: Sequence[str], splits: int
) -> List[List[int]]:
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
    per_shard: List[List[int]] = [[] for _ in range(splits)]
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
    items: list,
    durations: Dict[str, float],
    model_key: Callable[[object], Optional[str]] = _model_key,
):
    """``least_duration`` over units of one model's tests; returns pytest-split's ``TestGroup`` list.

    Tests without a recorded duration count the mean of the recorded ones, and ties go by
    ``str(item)``, as in pytest-split.
    """
    from pytest_split.algorithms import TestGroup

    recorded = {item.nodeid: durations[item.nodeid] for item in items if item.nodeid in durations}
    mean = sum(recorded.values()) / len(recorded) if recorded else 1.0
    item_durations = [recorded.get(item.nodeid, mean) for item in items]
    names = [str(item) for item in items]
    units = build_units([model_key(item) for item in items], item_durations, splits)
    expected = expected_durations(units, item_durations)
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


def expected_durations(units: List[List[int]], durations: Sequence[float]) -> List[float]:
    """Per test, the duration expected when it runs in its unit.

    Recorded durations come from runs where a test usually started cold. A test that runs right
    after another test of its model reuses that test's worker pool and kernels, so every test of a
    unit after the first counts ``FOLLOWER_DURATION_FACTOR`` of its recorded duration. Placing
    units by these durations gives the shard that holds a unit the extra work its warm tests leave
    room for, instead of leaving it idle at the end.
    """
    expected = list(durations)
    for unit in units:
        for index in unit[1:]:
            expected[index] = durations[index] * FOLLOWER_DURATION_FACTOR
    return expected


def install_if_enabled(config) -> bool:
    """Route pytest-split's ``least_duration`` through :func:`split_by_model` under the option.

    Returns:
        Whether the split now keeps the tests of one model together.
    """
    if not config.getoption(OPTION, default=False):
        return False
    from pytest_split import algorithms

    def _call(self, splits, items, durations):
        return split_by_model(splits, items, durations)

    algorithms.LeastDurationAlgorithm.__call__ = _call
    return True
