# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-grouped sharding keeps one model's tests in one shard and otherwise matches least_duration."""

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
from pytest_split import algorithms
from test_common import split_by_model

pytestmark = pytest.mark.cpu_only


class _Item:
    """The parts of a pytest item that pytest-split and the model lookup read."""

    def __init__(
        self, nodeid: str, model: str | None = None, params: dict[str, str] | None = None
    ) -> None:
        self.nodeid = nodeid
        self.cls = types.SimpleNamespace(MODEL_PATH=model) if model else None
        self.callspec = types.SimpleNamespace(params=params) if params else None

    def get_closest_marker(self, name: str) -> None:
        return None

    def __str__(self) -> str:
        return f"<Function {self.nodeid.rsplit('::', 1)[-1]}>"


def _shards(
    groups: list[split_by_model.ShardGroup] | list[algorithms.TestGroup],
) -> list[list[str]]:
    return [[item.nodeid for item in group.selected] for group in groups]


def _stage(models: list[tuple[str, str | None, float]]) -> tuple[list[_Item], dict[str, float]]:
    """One item per (name, model, seconds); returns the items and their recorded durations."""
    items = [_Item(name, model) for name, model, _ in models]
    return items, {name: seconds for name, _, seconds in models}


def _least_duration(
    splits: int, items: list[_Item], durations: dict[str, float]
) -> list[algorithms.TestGroup]:
    """Split the way pytest-split 0.11.0's plugin does, through the ``Algorithms`` entry."""
    return algorithms.Algorithms["least_duration"].value(splits, items, durations)


def test_tests_of_one_model_share_a_shard_back_to_back() -> None:
    items, durations = _stage(
        [
            ("a.py::TestGlm::test_tp", "/models/glm", 200),
            ("b.py::test_x", None, 200),
            ("a.py::TestDs::test_dep", "/models/ds", 300),
            ("b.py::test_y", None, 250),
            ("a.py::TestGlm::test_dep", "/models/glm", 150),
            ("b.py::test_z", None, 150),
            ("a.py::TestDs::test_tp", "/models/ds", 100),
            ("a.py::TestGlm::test_mtp", "/models/glm", 100),
        ]
    )
    # The share is 1450 / 3 s, so each model's tests (450 s and 400 s) fit one shard.
    groups = split_by_model.split_by_model(3, items, durations)
    shards = _shards(groups)
    assert sorted(sum(shards, [])) == sorted(durations)
    for model in ("TestGlm", "TestDs"):
        (shard,) = [s for s in shards if any(model in name for name in s)]
        positions = [i for i, name in enumerate(shard) if model in name]
        assert positions == list(range(positions[0], positions[0] + len(positions)))
        assert len(positions) == sum(model in name for name in durations)
    factor = split_by_model.FOLLOWER_DURATION_FACTOR
    for group in groups:
        selected = [item.nodeid for item in group.selected]
        assert {item.nodeid for item in group.deselected} == set(durations) - set(selected)
        # Each model's first test counts in full, the tests after it at the follower factor.
        expected = sum(
            durations[name]
            * (
                factor
                if i > 0 and _model(name) is not None and _model(name) == _model(selected[i - 1])
                else 1.0
            )
            for i, name in enumerate(selected)
        )
        assert group.duration == pytest.approx(expected)


def _model(name: str) -> str | None:
    return name.split("::")[1] if name.startswith("a.py::") else None


def test_followers_count_less_so_their_shard_takes_more_work() -> None:
    # Recorded: one model at 4 x 100 s, five single tests at 90 s; two shards with a 425 s share.
    tests = [(f"a.py::TestM::test_{i}", "/models/m", 100) for i in range(4)]
    tests += [(f"b.py::test_{i}", None, 90) for i in range(5)]
    items, durations = _stage(tests)
    groups = split_by_model.split_by_model(2, items, durations)
    (model_shard,) = [g for g in groups if any("TestM" in i.nodeid for i in g.selected)]
    singles = [i for i in model_shard.selected if i.nodeid.startswith("b.py")]
    # The unit counts 100 + 3 * 85 = 355 s instead of 400 s, so its shard also takes one single
    # test; at the recorded 400 s all five singles would go to the other shard.
    assert len(singles) == 1
    assert model_shard.duration == pytest.approx(355 + 90)


def test_a_model_longer_than_a_share_is_cut_in_list_order() -> None:
    items, durations = _stage(
        [(f"a.py::TestBig::test_{i}", "/models/big", 100) for i in range(6)]
        + [("b.py::test_small", None, 60)]
    )
    shards = _shards(split_by_model.split_by_model(3, items, durations))
    # The share is 660 / 3 = 220 s, so the six 100 s tests form three pieces of two.
    pieces = sorted(
        [name for name in shard if "TestBig" in name] for shard in shards if "TestBig" in shard[0]
    )
    assert pieces == [
        ["a.py::TestBig::test_0", "a.py::TestBig::test_1"],
        ["a.py::TestBig::test_2", "a.py::TestBig::test_3"],
        ["a.py::TestBig::test_4", "a.py::TestBig::test_5"],
    ]


def test_unrecorded_tests_count_the_mean() -> None:
    items, durations = _stage([("a.py::test_known", None, 30), ("a.py::test_also_known", None, 10)])
    items.append(_Item("a.py::test_new"))
    groups = split_by_model.split_by_model(1, items, durations)
    assert groups[0].duration == pytest.approx(30 + 10 + 20)


def test_without_recorded_durations_every_test_counts_one_second() -> None:
    # A list whose tests have no recorded duration yet: each counts 1 s. The share is 7 / 3 s, so
    # the model's three tests form the pieces [m_0, m_1] and [m_2], six units for three shards.
    items = [_Item(f"a.py::TestM::test_{i}", "/models/m") for i in range(3)]
    items += [_Item(f"b.py::test_{i}") for i in range(4)]
    groups = split_by_model.split_by_model(3, items, {})
    shards = _shards(groups)
    assert sorted(sum(shards, [])) == sorted(item.nodeid for item in items)
    assert all(shards)
    (model_shard,) = [s for s in shards if "a.py::TestM::test_0" in s]
    assert model_shard.index("a.py::TestM::test_1") == model_shard.index("a.py::TestM::test_0") + 1
    # Only m_1 follows a test of its model in its unit.
    factor = split_by_model.FOLLOWER_DURATION_FACTOR
    assert sum(g.duration for g in groups) == pytest.approx(6 + factor)


def test_the_partition_does_not_depend_on_where_the_models_live() -> None:
    spec = [
        ("a.py::TestGlm::test_tp", "glm", 300),
        ("b.py::test_x", None, 200),
        ("a.py::TestDs::test_dep", "ds", 400),
        ("a.py::TestGlm::test_dep", "glm", 200),
        ("b.py::test_z", None, 150),
    ]
    first = [(name, model and f"/scratch/models/{model}", s) for name, model, s in spec]
    second = [(name, model and f"/lustre/llm-models/{model}", s) for name, model, s in spec]
    assert _shards(split_by_model.split_by_model(2, *_stage(first))) == _shards(
        split_by_model.split_by_model(2, *_stage(second))
    )


@pytest.mark.parametrize("splits", [1, 2, 3, 5])
def test_without_models_it_is_least_duration(splits: int) -> None:
    seconds = [120, 30, 30, 75, 300, 30, 45, 5, 75, 60, 30, 210]
    items, durations = _stage([(f"t{i % 4}.py::test_{i}", None, s) for i, s in enumerate(seconds)])
    items.append(_Item("t9.py::test_unrecorded"))
    expected = _least_duration(splits, items, durations)
    actual = split_by_model.split_by_model(splits, items, durations)
    assert _shards(actual) == _shards(expected)
    assert [g.duration for g in actual] == pytest.approx([g.duration for g in expected])


def _fake_config(options: dict[str, object]) -> tuple[types.SimpleNamespace, dict[str, object]]:
    registered: dict[str, object] = {}
    deselected: list[list[object]] = []
    lines: list[str] = []
    reporter = types.SimpleNamespace(write_line=lines.append)

    def register(plugin: object, name: str | None = None) -> str:
        key = name or type(plugin).__name__
        registered[key] = plugin
        return key

    pm = types.SimpleNamespace(
        register=register,
        get_plugin=lambda name: reporter if name == "terminalreporter" else registered.get(name),
    )
    hook = types.SimpleNamespace(pytest_deselected=lambda items: deselected.append(list(items)))
    config = types.SimpleNamespace(
        getoption=lambda name, default=None: options.get(name, default),
        pluginmanager=pm,
        hook=hook,
    )
    return config, {"registered": registered, "deselected": deselected, "lines": lines}


def test_plugin_registers_only_when_options_are_set(tmp_path: Path) -> None:
    off, state = _fake_config({})
    assert not split_by_model.register_if_enabled(off)
    assert state["registered"] == {}

    durations_file = tmp_path / "durations.json"
    durations_file.write_text(
        json.dumps(
            {"a.py::TestGlm::test_tp": 50, "b.py::test_x": 100, "a.py::TestGlm::test_dep": 50}
        )
    )
    on, state = _fake_config(
        {
            split_by_model.SPLITS_OPTION: 2,
            split_by_model.GROUP_OPTION: 1,
            split_by_model.DURATIONS_OPTION: str(durations_file),
        }
    )
    assert split_by_model.register_if_enabled(on)
    plugin = state["registered"]["split_by_model"]
    items = [
        _Item("a.py::TestGlm::test_tp", "/models/glm"),
        _Item("b.py::test_x"),
        _Item("a.py::TestGlm::test_dep", "/models/glm"),
    ]
    plugin.pytest_collection_modifyitems(on, items)
    selected_ids = [item.nodeid for item in items]
    deselected_ids = [item.nodeid for item in state["deselected"][0]]
    assert selected_ids in (["b.py::test_x"], ["a.py::TestGlm::test_tp", "a.py::TestGlm::test_dep"])
    assert sorted(selected_ids + deselected_ids) == [
        "a.py::TestGlm::test_dep",
        "a.py::TestGlm::test_tp",
        "b.py::test_x",
    ]
    assert any(
        f"Running {len(selected_ids)} items in this shard" in line for line in state["lines"]
    )


@pytest.mark.parametrize(
    "options",
    [
        {split_by_model.SPLITS_OPTION: 2},
        {split_by_model.GROUP_OPTION: 1},
        {split_by_model.SPLITS_OPTION: 0, split_by_model.GROUP_OPTION: 1},
        {split_by_model.SPLITS_OPTION: 2, split_by_model.GROUP_OPTION: 0},
        {split_by_model.SPLITS_OPTION: 2, split_by_model.GROUP_OPTION: 3},
        {split_by_model.SPLITS_OPTION: 2, split_by_model.GROUP_OPTION: 1, "--splits": 2},
        {split_by_model.SPLITS_OPTION: 2, split_by_model.GROUP_OPTION: 1, "--group": 1},
    ],
)
def test_invalid_option_combinations_raise_usage_error(options: dict[str, object]) -> None:
    config, _ = _fake_config(options)
    with pytest.raises(pytest.UsageError):
        split_by_model.register_if_enabled(config)


def test_fewer_units_than_shards_falls_back_to_one_unit_per_test() -> None:
    # The share is 600 / 4 = 150 s: the 400 s test is one piece and the four 50 s tests form two,
    # three units for four shards. Each test is then its own unit, so every shard gets a test.
    items, durations = _stage(
        [("a.py::TestM::test_long", "/models/m", 400)]
        + [(f"a.py::TestM::test_{i}", "/models/m", 50) for i in range(4)]
    )
    actual = split_by_model.split_by_model(4, items, durations)
    assert all(shard for shard in _shards(actual))
    assert _shards(actual) == _shards(_least_duration(4, items, durations))


def test_relative_model_parameters_group_the_same_on_every_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def stage() -> list[list[str]]:
        items = [
            _Item("m.py::test_a[llama]", params={"model_folder": "llama"}),
            _Item("m.py::test_x"),
            _Item("m.py::test_b[llama]", params={"model_folder": "llama"}),
            _Item("m.py::test_y"),
        ]
        durations = {"m.py::test_a[llama]": 100, "m.py::test_x": 150, "m.py::test_b[llama]": 100}
        durations["m.py::test_y"] = 150
        return _shards(split_by_model.split_by_model(2, items, durations))

    # A host without a models root, and one with it, compute the same partition.
    monkeypatch.delenv("LLM_MODELS_ROOT", raising=False)
    without_root = stage()
    monkeypatch.setenv("LLM_MODELS_ROOT", "/scratch/models")
    assert stage() == without_root
    assert ["m.py::test_a[llama]", "m.py::test_b[llama]"] in without_root


def test_a_model_is_cut_by_its_expected_duration() -> None:
    # Share 200 / 2 = 100 s. Recorded, the model's tests add up to 108 s and would be cut; at the
    # follower factor they take 36 + 2 * 30.6 = 97.2 s, so they stay one unit.
    keys = ["/models/m"] * 3 + [None, None]
    units = split_by_model.build_units(keys, [36, 36, 36, 50, 42], splits=2)
    assert [0, 1, 2] in units
    # One more 36 s test of the model does not fit (127.8 s) and starts the next piece.
    units = split_by_model.build_units(["/models/m"] * 4 + [None], [36, 36, 36, 36, 100], splits=2)
    assert [0, 1, 2] in units and [3] in units
    # Counted at their recorded durations, the three tests take 108 s and are cut.
    units = split_by_model.build_units(keys, [36, 36, 36, 50, 42], splits=2, follower_factor=1.0)
    assert [0, 1] in units and [2] in units


def test_the_follower_factor_option_sets_what_followers_count(tmp_path: Path) -> None:
    durations_file = tmp_path / "durations.json"
    durations_file.write_text(
        json.dumps(
            {
                "a.py::TestM::test_0": 60,
                "a.py::TestM::test_1": 40,
                "b.py::test_x": 100,
            }
        )
    )
    for factor, expected_duration in (
        (None, 60 + 40 * split_by_model.FOLLOWER_DURATION_FACTOR),
        (1.0, 100.0),
    ):
        options: dict[str, object] = {
            split_by_model.SPLITS_OPTION: 2,
            split_by_model.GROUP_OPTION: 1,
            split_by_model.DURATIONS_OPTION: str(durations_file),
        }
        if factor is not None:
            options[split_by_model.FACTOR_OPTION] = factor
        durations_seen: list[float] = []
        for grp in (1, 2):
            opts = {**options, split_by_model.GROUP_OPTION: grp}
            cfg, st = _fake_config(opts)
            assert split_by_model.register_if_enabled(cfg)
            items = [
                _Item("a.py::TestM::test_0", "/models/m"),
                _Item("a.py::TestM::test_1", "/models/m"),
                _Item("b.py::test_x"),
            ]
            st["registered"]["split_by_model"].pytest_collection_modifyitems(cfg, items)
            header = " ".join(st["lines"])
            est = float(header.split("estimated duration: ")[1].split("s)")[0])
            durations_seen.append(est)
        assert sorted(durations_seen) == pytest.approx(sorted([expected_duration, 100.0]))


def test_real_pytest_collect_only_splits_by_model_and_emits_header(tmp_path: Path) -> None:
    """End-to-end check: pytest --collect-only --quiet runs the trylast hook without pytest-split."""
    conftest = tmp_path / "conftest.py"
    conftest.write_text(
        "from test_common import split_by_model\n"
        "def pytest_addoption(parser):\n"
        "    split_by_model.add_option(parser)\n"
        "def pytest_configure(config):\n"
        "    split_by_model.register_if_enabled(config)\n"
    )
    test_file = tmp_path / "test_sample.py"
    test_file.write_text(
        "class TestGlm:\n"
        "    MODEL_PATH = '/models/glm'\n"
        "    def test_a(self): pass\n"
        "    def test_b(self): pass\n"
        "def test_x(): pass\n"
        "def test_y(): pass\n"
    )
    durations_file = tmp_path / "durations.json"
    durations_file.write_text(
        json.dumps(
            {
                "test_sample.py::TestGlm::test_a": 50,
                "test_sample.py::TestGlm::test_b": 50,
                "test_sample.py::test_x": 60,
                "test_sample.py::test_y": 40,
            }
        )
    )
    repo_tests = str(Path(__file__).resolve().parents[2])
    shards: list[list[str]] = []
    for group in (1, 2):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "--quiet",
                "--split-by-model-splits=2",
                f"--split-by-model-group={group}",
                f"--split-by-model-durations={durations_file}",
                str(test_file),
            ],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": repo_tests},
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        assert f"(group {group}/2," in proc.stdout
        in_shard = False
        collected: list[str] = []
        for line in proc.stdout.splitlines():
            if "Running " in line and "items in this shard" in line:
                in_shard = True
                continue
            if in_shard and "======================" in line:
                in_shard = False
                continue
            if in_shard and "::" in line:
                collected.append(line.strip())
        shards.append(collected)
    assert sorted(sum(shards, [])) == [
        "test_sample.py::TestGlm::test_a",
        "test_sample.py::TestGlm::test_b",
        "test_sample.py::test_x",
        "test_sample.py::test_y",
    ]
    assert ["test_sample.py::TestGlm::test_a", "test_sample.py::TestGlm::test_b"] in shards
