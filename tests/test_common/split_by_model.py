# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Shard a CI stage so that the tests of one model run in one shard, one after another.

pytest-split's ``least_duration`` algorithm balances every test on its own, so the tests of one
model in a stage spread over its shards. Tests of one model that run back to back in one pytest
session find its weights in the page cache, and those of one size hand each other the MPI worker
pool of that size (``test_common/session_reuse.py``) with the kernels it built and tuned; spread
over shards, each of them builds those again.

With ``--split-by-model-splits`` and ``--split-by-model-group``, a ``trylast``
``pytest_collection_modifyitems`` hook balances units instead of tests. The tests that load one
model (``session_prefetcher.model_ref_of``) form one unit, cut in list order into pieces no longer
than a shard's even share of the stage; every other test is a unit of its own. Units go to the
shard with the least recorded time, longest first, as tests do in ``least_duration``, and a shard
runs its units in the order of their first test in the list. The partition depends only on the
collected tests, their recorded durations and the number of shards, so every shard of a stage
computes the same one.
"""

from __future__ import annotations

import heapq
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from test_common.session_prefetcher import model_ref_of

SPLITS_OPTION = "--split-by-model-splits"
GROUP_OPTION = "--split-by-model-group"
DURATIONS_OPTION = "--split-by-model-durations"
FACTOR_OPTION = "--split-by-model-follower-factor"
# Share of its recorded duration that a test takes when it follows a test of its model in a shard,
# for durations recorded without that order (``.test_durations`` averages each test over every
# stage that runs it). CI runs of this split measured the tests after the first of their model at
# 0.78-0.88 of their 7-day medians.
FOLLOWER_DURATION_FACTOR = 0.85


@dataclass(frozen=True)
class ShardGroup:
    """One shard's selected and deselected items and its expected duration."""

    selected: list[pytest.Item]
    deselected: list[pytest.Item]
    duration: float


def add_option(parser: pytest.Parser) -> None:
    """Register the model-grouped sharding options with pytest."""
    parser.addoption(
        SPLITS_OPTION,
        type=int,
        default=None,
        help="Number of shards to split tests into while keeping tests of one model together.",
    )
    parser.addoption(
        GROUP_OPTION,
        type=int,
        default=None,
        help="1-based shard index to select when --split-by-model-splits is set.",
    )
    parser.addoption(
        DURATIONS_OPTION,
        action="store",
        default=None,
        help="Path to the JSON test durations file for model-grouped sharding "
        "(defaults to .test_durations in the current working directory).",
    )
    parser.addoption(
        FACTOR_OPTION,
        type=float,
        default=FOLLOWER_DURATION_FACTOR,
        help="Share of its recorded duration that a test following a test of its model in a shard "
        "counts when shards are filled.",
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
) -> list[ShardGroup]:
    """``least_duration`` over units of one model's tests; returns one :class:`ShardGroup` per shard.

    Tests without a recorded duration count the mean of the recorded ones, and ties go by
    ``str(item)``, matching pytest-split's ``least_duration``. A test after the first of its unit
    counts ``follower_factor`` of its duration.
    """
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
            ShardGroup(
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


def _load_durations(path: Path) -> dict[str, float]:
    """Load recorded test durations from JSON; return ``{}`` when the file is absent."""
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    if isinstance(raw, list):
        return dict(raw)
    return raw


class _SplitByModelPlugin:
    """Pytest plugin that selects one model-grouped shard during collection."""

    def __init__(
        self,
        splits: int,
        group: int,
        durations_path: Path,
        follower_factor: float,
    ) -> None:
        self.splits = splits
        self.group = group
        self.durations_path = durations_path
        self.follower_factor = follower_factor
        self.empty_shard = False

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        """Select this shard's items and deselect the rest."""
        durations = _load_durations(self.durations_path)
        groups = split_by_model(self.splits, items, durations, follower_factor=self.follower_factor)
        chosen = groups[self.group - 1]
        self.empty_shard = bool(chosen.deselected) and not chosen.selected
        items[:] = chosen.selected
        if chosen.deselected:
            config.hook.pytest_deselected(items=chosen.deselected)
        line = (
            f"\n[split-by-model] Running {len(chosen.selected)} items in this shard "
            f"(group {self.group}/{self.splits}, estimated duration: {chosen.duration:.2f}s)\n"
        )
        reporter = config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(line)
        else:
            print(line, flush=True)

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        """Accept an empty residual shard only if other shards have tests."""
        if (
            self.empty_shard
            and session.config.option.collectonly
            and os.environ.get("TRTLLM_RESIDUAL_COLLECTION") == "1"
            and exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED
            and session.exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED
            and not session.testsfailed
        ):
            session.exitstatus = pytest.ExitCode.OK


def register_if_enabled(config: pytest.Config) -> bool:
    """Register the model-grouped sharding plugin when its CLI options are set.

    Returns:
        Whether the plugin was registered for this pytest session.
    """
    splits = config.getoption(SPLITS_OPTION, default=None)
    group = config.getoption(GROUP_OPTION, default=None)
    if splits is None and group is None:
        return False
    if splits is not None and group is None:
        raise pytest.UsageError(f"argument `{GROUP_OPTION}` is required with `{SPLITS_OPTION}`")
    if group is not None and splits is None:
        raise pytest.UsageError(f"argument `{SPLITS_OPTION}` is required with `{GROUP_OPTION}`")
    if splits < 1:
        raise pytest.UsageError(f"argument `{SPLITS_OPTION}` must be >= 1")
    if group < 1 or group > splits:
        raise pytest.UsageError(f"argument `{GROUP_OPTION}` must be >= 1 and <= {splits}")
    if (
        config.getoption("--splits", default=None) is not None
        or config.getoption("--group", default=None) is not None
    ):
        raise pytest.UsageError(
            f"cannot combine `{SPLITS_OPTION}`/`{GROUP_OPTION}` with `--splits`/`--group`"
        )
    durations_opt = config.getoption(DURATIONS_OPTION, default=None)
    durations_path = Path(durations_opt) if durations_opt else Path.cwd() / ".test_durations"
    follower_factor = config.getoption(FACTOR_OPTION, default=FOLLOWER_DURATION_FACTOR)
    plugin = _SplitByModelPlugin(splits, group, durations_path, follower_factor)
    config.pluginmanager.register(plugin, name="split_by_model")
    return True
