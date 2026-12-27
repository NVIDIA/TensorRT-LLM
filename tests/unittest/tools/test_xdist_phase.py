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
"""CPU-only tests for splitting a unit-test bundle into xdist and serial phases."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_common import xdist_phase

pytest_plugins = ["pytester"]
pytestmark = pytest.mark.cpu_only

_TESTS_ROOT = Path(__file__).resolve().parents[2]


class _Item:
    def __init__(self, nodeid: str, no_xdist: bool = False) -> None:
        self.nodeid = nodeid
        self._no_xdist = no_xdist

    def get_closest_marker(self, name: str):
        return object() if name == "no_xdist" and self._no_xdist else None


def _config(phase, serial_tests=None):
    deselected = []
    options = {"--xdist-phase": phase, "--xdist-serial-tests": serial_tests}
    config = SimpleNamespace(
        getoption=lambda name, default=None: options.get(name, default),
        hook=SimpleNamespace(pytest_deselected=lambda items: deselected.extend(items)),
    )
    return config, deselected


def _items():
    return [_Item("a.py::test_one"), _Item("a.py::test_alone", True), _Item("b.py::test_two")]


def test_without_phase_keeps_every_item(tmp_path: Path) -> None:
    items = _items()
    config, deselected = _config(None, str(tmp_path / "serial.txt"))

    xdist_phase.split_items(config, items)

    assert [item.nodeid for item in items] == [
        "a.py::test_one",
        "a.py::test_alone",
        "b.py::test_two",
    ]
    assert deselected == []
    assert not (tmp_path / "serial.txt").exists()


def test_parallel_phase_deselects_and_lists_no_xdist_items(tmp_path: Path) -> None:
    items = _items()
    serial_tests = tmp_path / "nested" / "serial.txt"
    config, deselected = _config("parallel", str(serial_tests))

    xdist_phase.split_items(config, items)

    assert [item.nodeid for item in items] == ["a.py::test_one", "b.py::test_two"]
    assert [item.nodeid for item in deselected] == ["a.py::test_alone"]
    assert serial_tests.read_text() == "a.py::test_alone\n"
    assert sorted(path.name for path in serial_tests.parent.iterdir()) == ["serial.txt"]


def test_parallel_phase_writes_an_empty_list_without_no_xdist_items(tmp_path: Path) -> None:
    items = [_Item("a.py::test_one")]
    serial_tests = tmp_path / "serial.txt"
    config, deselected = _config("parallel", str(serial_tests))

    xdist_phase.split_items(config, items)

    assert [item.nodeid for item in items] == ["a.py::test_one"]
    assert deselected == []
    assert serial_tests.read_text() == ""


def test_serial_phase_keeps_only_no_xdist_items(tmp_path: Path) -> None:
    items = _items()
    serial_tests = tmp_path / "serial.txt"
    config, deselected = _config("serial", str(serial_tests))

    xdist_phase.split_items(config, items)

    assert [item.nodeid for item in items] == ["a.py::test_alone"]
    assert [item.nodeid for item in deselected] == ["a.py::test_one", "b.py::test_two"]
    assert not serial_tests.exists()


_CONFTEST = """
from test_common import xdist_phase

def pytest_addoption(parser):
    xdist_phase.add_options(parser)

def pytest_collection_modifyitems(config, items):
    xdist_phase.split_items(config, items)
"""

_TESTS = """
import pytest

def test_one():
    pass

@pytest.mark.no_xdist
def test_alone():
    pass

def test_two():
    pass
"""


@pytest.fixture
def bundle(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    # The nested session only needs core pytest; CI plugins can start persistent workers.
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    pythonpath = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(_TESTS_ROOT), pythonpath])))
    pytester.makeini("[pytest]\nmarkers =\n    no_xdist: needs the GPU to itself\n")
    pytester.makeconftest(_CONFTEST)
    pytester.makepyfile(test_bundle=_TESTS)
    return pytester


def test_phases_run_disjoint_sets_that_cover_the_bundle(bundle: pytest.Pytester) -> None:
    serial_tests = bundle.path / "serial.txt"

    parallel = bundle.runpytest_subprocess(
        "-p", "no:cacheprovider", "--xdist-phase=parallel", f"--xdist-serial-tests={serial_tests}"
    )
    parallel.assert_outcomes(passed=2, deselected=1)
    assert serial_tests.read_text() == "test_bundle.py::test_alone\n"

    serial = bundle.runpytest_subprocess("-p", "no:cacheprovider", "-v", "--xdist-phase=serial")
    serial.assert_outcomes(passed=1, deselected=2)
    serial.stdout.fnmatch_lines(["*test_bundle.py::test_alone PASSED*"], consecutive=False)


def test_parallel_phase_under_xdist_workers(bundle: pytest.Pytester) -> None:
    pytest.importorskip("xdist")
    serial_tests = bundle.path / "serial.txt"

    result = bundle.runpytest_subprocess(
        "-p",
        "xdist",
        "-p",
        "no:cacheprovider",
        "-n",
        "2",
        "--xdist-phase=parallel",
        f"--xdist-serial-tests={serial_tests}",
    )

    result.assert_outcomes(passed=2)
    assert serial_tests.read_text() == "test_bundle.py::test_alone\n"
    assert not list(bundle.path.glob("serial.txt.*.tmp"))
