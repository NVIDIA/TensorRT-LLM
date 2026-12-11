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
"""Tests for running short unittest entries several to an inner pytest process."""

import importlib.util
import json
import sys
import types
import warnings
from pathlib import Path
from subprocess import CalledProcessError
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MODULE_PATH = _REPO_ROOT / "tests/integration/defs/test_unittests.py"


def _load_test_unittests_module() -> types.ModuleType:
    """Load the wrapper without importing its heavyweight integration conftest."""
    defs_module = types.ModuleType("defs")
    defs_module.__path__ = []
    conftest_module = types.ModuleType("defs.conftest")
    conftest_module.tests_path = lambda: str(_REPO_ROOT / "tests")
    previous = {name: sys.modules.get(name) for name in ("defs", "defs.conftest")}
    sys.modules["defs"] = defs_module
    sys.modules["defs.conftest"] = conftest_module
    try:
        spec = importlib.util.spec_from_file_location("_test_unittests_batching", _MODULE_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, value in previous.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    return module


_TEST_UNITTESTS = _load_test_unittests_module()
_STAGE = "STAGE"
_A = "unittest/fake/test_a.py"
_B = "unittest/fake/test_b.py"
_C = "unittest/fake/test_c.py"


def _classname(case: str, test_class: str = "") -> str:
    """The JUnit classname of a test in ``case`` under the stage's test prefix."""
    module = f"{_STAGE}/{case}"[: -len(".py")].replace("/", ".")
    return f"{module}.{test_class}" if test_class else module


def _nodeid(case: str, name: str) -> str:
    return f"{_STAGE}/{case}::{name}"


_OUTCOME_XML = {
    "passed": "",
    "failed": '<failure message="failed"/>',
    "error": '<error message="error"/>',
    "skipped": '<skipped message="skipped"/>',
    "xfailed": '<skipped type="pytest.xfail" message="xfail"/>',
}


def _write_report(path: str, tests: list[tuple[str, str, str]], complete: bool) -> None:
    """Write a periodic JUnit report of ``(classname, name, outcome)`` tests."""
    cases = "".join(
        f'<testcase classname="{classname}" name="{name}" time="2.0">{_OUTCOME_XML[outcome]}'
        "</testcase>"
        for classname, name, outcome in tests
    )
    Path(path).write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="STAGE" errors="0" '
        f'failures="0" skipped="0" tests="{len(tests)}" time="1.0" timestamp="T" hostname="H">'
        '<properties><property name="unittest_entry" value="x"/>'
        f'<property name="pytest_session_complete" value="{str(complete).lower()}"/>'
        f"</properties>{cases}</testsuite></testsuites>"
    )


class _FakeInnerPytest:
    """Stands in for the inner pytest runs, one scripted run per call.

    A run lists the tests its report holds as ``(case, name, outcome)``, with
    an optional test class (``tests``; ``None`` writes no report), whether its
    session completed (``complete``), a node ID it leaves in its unfinished-test
    file (``in_flight``), the no_xdist node IDs a parallel phase leaves behind
    (``serial_list``) and its exit code (``returncode``; by default 1 when a
    test failed and 0 otherwise).
    """

    def __init__(self, runs: list[dict]) -> None:
        self.runs = list(runs)
        self.commands: list[list[str]] = []

    def run_cmd(self, cmd, cwd=None, env=None) -> None:
        self.commands.append(list(cmd))
        run = self.runs.pop(0)
        options = dict(arg.split("=", 1) for arg in cmd if arg.startswith("--") and "=" in arg)
        if "serial_list" in run:
            Path(options["--xdist-serial-tests"]).write_text(
                "".join(f"{nodeid}\n" for nodeid in run["serial_list"])
            )
        tests = run.get("tests")
        if tests is not None:
            _write_report(
                options["--periodic-junit-xmlpath"],
                [
                    (_classname(case, *test_class), name, outcome)
                    for case, name, outcome, *test_class in tests
                ],
                run.get("complete", True),
            )
        if "in_flight" in run:
            Path(options["--periodic-unfinished-test-path"]).write_text(f"{run['in_flight']}\n")
        returncode = run.get("returncode")
        if returncode is None:
            returncode = int(any(test[2] in ("failed", "error") for test in tests or []))
        if returncode:
            raise CalledProcessError(returncode, cmd)

    def cases_run(self) -> list[list[str]]:
        """The entries each run named, in order."""
        return [[arg for arg in cmd if arg.startswith("unittest/")] for cmd in self.commands]


class _Item:
    """An outer test_unittests_v2 item."""

    def __init__(self, case: str, markers: tuple[str, ...] = ()) -> None:
        self.originalname = "test_unittests_v2"
        self.callspec = SimpleNamespace(params={"case": case})
        self.user_properties: list[tuple[str, str]] = []
        self.markers = set(markers)

    def get_closest_marker(self, name: str):
        return SimpleNamespace(name=name) if name in self.markers else None

    def properties(self) -> dict[str, str]:
        return dict(self.user_properties)


def _no_nvml() -> types.ModuleType:
    module = types.ModuleType("pynvml")

    class NVMLError(Exception):
        pass

    def nvml_init() -> None:
        raise NVMLError("no NVML in this test")

    module.NVMLError = NVMLError
    module.nvmlInit = nvml_init
    return module


def _durations_file(tmp_path: Path, recorded: dict[str, float]) -> str:
    path = tmp_path / "durations.json"
    path.write_text(
        json.dumps(
            {f"test_unittests.py::test_unittests_v2[{case}]": s for case, s in recorded.items()}
        )
    )
    return str(path)


def _run_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    venv: _FakeInnerPytest,
    items: list[_Item],
    recorded: dict[str, float],
    budget: float = 900,
    markexpr: str = None,
) -> dict[str, str]:
    """Run test_unittests_v2 on ``items`` in order, as one outer session.

    Returns the outcome of each entry: "passed", "skipped" or "failed".
    """
    monkeypatch.delenv("LLM_TEST_PARALLEL_OVERRIDE", raising=False)
    monkeypatch.setitem(sys.modules, "pynvml", _no_nvml())
    options = {
        "--run-ray": False,
        "--test-prefix": _STAGE,
        "--unittest-batch-max-seconds": budget,
        "--unittest-markexpr": markexpr,
        "durations_path": _durations_file(tmp_path, recorded),
    }
    config = SimpleNamespace(getoption=lambda name, default=None: options.get(name, default))
    session = SimpleNamespace(items=items)
    output_dir = tmp_path / "output"
    output_dir.mkdir(exist_ok=True)
    outcomes = {}
    for item in items:
        request = SimpleNamespace(config=config, session=session, node=item)
        case = item.callspec.params["case"]
        with warnings.catch_warnings():
            # The fake entries have no parallel config entries: they run serially.
            warnings.filterwarnings(
                "ignore", message="Cannot find parallel config entry", category=UserWarning
            )
            try:
                _TEST_UNITTESTS.test_unittests_v2(
                    str(tmp_path), venv, case, str(output_dir), request
                )
                outcomes[case] = "passed"
            except pytest.skip.Exception:
                outcomes[case] = "skipped"
            except AssertionError:
                outcomes[case] = "failed"
    return outcomes


def _report_of(tmp_path: Path, item: _Item) -> ElementTree.Element:
    """The testsuite of the inner report the outer item links to."""
    path = tmp_path / "output" / item.properties()["unittest_report"]
    return ElementTree.parse(path).getroot().find("testsuite")


def _suite_properties(suite: ElementTree.Element) -> dict[str, str]:
    return {p.get("name"): p.get("value") for p in suite.findall("properties/property")}


_SHORT = {_A: 10.0, _B: 10.0, _C: 10.0}


def test_short_entries_share_one_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    venv = _FakeInnerPytest(
        [
            {
                "tests": [
                    (_A, "test_a1", "passed"),
                    (_A, "test_a2", "passed", "TestA"),
                    (_B, "test_b1", "passed"),
                    (_C, "test_c1", "xfailed"),
                ]
            }
        ]
    )
    items = [_Item(_A), _Item(_B), _Item(_C)]

    outcomes = _run_session(tmp_path, monkeypatch, venv, items, _SHORT, markexpr="cpu_only")

    assert outcomes == {_A: "passed", _B: "passed", _C: "passed"}
    assert venv.cases_run() == [[_A, _B, _C]]
    command = venv.commands[0]
    assert command[-2:] == ["-m", "(cpu_only) and not post_merge"]
    for option in (
        "--timeout=900",
        "--session-timeout=1800",
        "--continue-on-collection-errors",
        "--test-prefix=STAGE/unittest",
    ):
        assert option in command
    assert command[command.index("-p") + 1] == "no:xdist"
    batch_xml = next(arg for arg in command if arg.startswith("--periodic-junit-xmlpath="))
    assert not Path(batch_xml.split("=", 1)[1]).name.startswith("results")

    batches = {item.properties()["unittest_batch"] for item in items}
    assert len(batches) == 1
    for item, names in zip(items, (["test_a1", "test_a2"], ["test_b1"], ["test_c1"])):
        properties = item.properties()
        assert properties["unittest_exit_code"] == "0"
        suite = _report_of(tmp_path, item)
        case = item.callspec.params["case"]
        assert properties["unittest_report"] == (
            f"results-sub-unittests-{_TEST_UNITTESTS._unittest_case_filename(case)}.xml"
        )
        assert _suite_properties(suite) == {
            "unittest_entry": case,
            "unittest_report_id": properties["unittest_report_id"],
            "pytest_session_complete": "true",
            "unittest_batch": properties["unittest_batch"],
        }
        assert [tc.get("name") for tc in suite.iter("testcase")] == names
        assert suite.get("tests") == str(len(names))
    assert len({item.properties()["unittest_report_id"] for item in items}) == 3


def test_entry_that_fails_in_a_batch_runs_again_on_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = _FakeInnerPytest(
        [
            {
                "tests": [
                    (_A, "test_a1", "passed"),
                    (_B, "test_b1", "failed"),
                    (_C, "test_c1", "passed"),
                ]
            },
            {"tests": [(_B, "test_b1", "passed")]},
        ]
    )
    items = [_Item(_A), _Item(_B), _Item(_C)]

    outcomes = _run_session(tmp_path, monkeypatch, venv, items, _SHORT)

    assert outcomes == {_A: "passed", _B: "passed", _C: "passed"}
    assert venv.cases_run() == [[_A, _B, _C], [_B]]
    own = items[1].properties()
    assert "unittest_batch" not in own
    assert own["unittest_exit_code"] == "0"
    assert "unittest_batch" not in _suite_properties(_report_of(tmp_path, items[1]))


def test_entry_that_fails_on_its_own_too_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = _FakeInnerPytest(
        [
            {"tests": [(_A, "test_a1", "failed"), (_B, "test_b1", "passed")]},
            {"tests": [(_A, "test_a1", "failed")]},
        ]
    )
    items = [_Item(_A), _Item(_B)]

    outcomes = _run_session(tmp_path, monkeypatch, venv, items, _SHORT)

    assert outcomes == {_A: "failed", _B: "passed"}
    assert venv.cases_run() == [[_A, _B], [_A]]
    assert items[0].properties()["unittest_exit_code"] == "1"


@pytest.mark.parametrize(
    "batch_run, rerun",
    [
        # A test of _B hung: _A finished before it started.
        (
            {
                "tests": [(_A, "test_a1", "passed")],
                "complete": False,
                "returncode": 1,
                "in_flight": _nodeid(_B, "test_b1"),
            },
            [_B, _C],
        ),
        # The session stopped starting tests after one of _B: _B may have more.
        (
            {
                "tests": [(_A, "test_a1", "passed"), (_B, "test_b1", "passed")],
                "complete": False,
                "returncode": 1,
            },
            [_B, _C],
        ),
        # Nothing tells whether _A finished.
        ({"tests": [(_A, "test_a1", "passed")], "complete": False, "returncode": 1}, [_A, _B, _C]),
        # The report shows the entries out of order: nothing tells which finished.
        (
            {
                "tests": [(_B, "test_b1", "passed"), (_A, "test_a1", "passed")],
                "complete": False,
                "returncode": 1,
                "in_flight": _nodeid(_C, "test_c1"),
            },
            [_A, _B, _C],
        ),
        # A crash after every test passed.
        (
            {
                "tests": [
                    (_A, "test_a1", "passed"),
                    (_B, "test_b1", "passed"),
                    (_C, "test_c1", "passed"),
                ],
                "returncode": -11,
            },
            [_A, _B, _C],
        ),
        # No report at all.
        ({"tests": None, "returncode": 2}, [_A, _B, _C]),
        # A test the entries do not account for.
        (
            {
                "tests": [
                    (_A, "test_a1", "passed"),
                    ("unittest/other/test_x.py", "test_x", "passed"),
                    (_B, "test_b1", "passed"),
                    (_C, "test_c1", "passed"),
                ]
            },
            [_A, _B, _C],
        ),
        # A file that did not import has no tests in the report.
        ({"tests": [(_A, "test_a1", "passed"), (_C, "test_c1", "passed")], "returncode": 1}, [_B]),
    ],
)
def test_entries_not_known_to_pass_run_again_on_their_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_run: dict, rerun: list[str]
) -> None:
    own_runs = [{"tests": [(case, "own", "passed")]} for case in rerun]
    venv = _FakeInnerPytest([batch_run] + own_runs)
    items = [_Item(_A), _Item(_B), _Item(_C)]

    outcomes = _run_session(tmp_path, monkeypatch, venv, items, _SHORT)

    assert outcomes == {_A: "passed", _B: "passed", _C: "passed"}
    assert venv.cases_run() == [[_A, _B, _C]] + [[case] for case in rerun]
    for item in items:
        case = item.callspec.params["case"]
        assert ("unittest_batch" in item.properties()) == (case not in rerun)


def test_entry_with_every_test_skipped_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = _FakeInnerPytest(
        [
            {
                "tests": [
                    (_A, "test_a1", "passed"),
                    (_B, "test_b1", "skipped"),
                    (_B, "test_b2", "skipped"),
                ]
            }
        ]
    )
    items = [_Item(_A), _Item(_B)]

    outcomes = _run_session(tmp_path, monkeypatch, venv, items, _SHORT)

    assert outcomes == {_A: "passed", _B: "skipped"}
    assert _report_of(tmp_path, items[1]).get("skipped") == "2"


def test_entries_not_eligible_run_on_their_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    long_case = "unittest/fake/test_long.py"
    selector_case = "unittest/fake/test_k.py -k fast"
    timeout_item = _Item("unittest/fake/test_timeout.py", markers=("timeout",))
    items = [
        _Item(long_case),
        _Item(selector_case),
        timeout_item,
        _Item("unittest/fake/test_unrecorded.py"),
        _Item(_A),
    ]
    recorded = {
        long_case: 121.0,
        selector_case: 10.0,
        "unittest/fake/test_timeout.py": 10.0,
        _A: 10.0,
    }
    venv = _FakeInnerPytest(
        [{"tests": [(item.callspec.params["case"].split()[0], "t", "passed")]} for item in items]
    )

    outcomes = _run_session(tmp_path, monkeypatch, venv, items, recorded)

    assert set(outcomes.values()) == {"passed"}
    assert venv.cases_run() == [[item.callspec.params["case"].split()[0]] for item in items]


def test_batching_is_off_without_a_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    venv = _FakeInnerPytest(
        [{"tests": [(_A, "test_a1", "passed")]}, {"tests": [(_B, "test_b1", "passed")]}]
    )
    items = [_Item(_A), _Item(_B)]

    outcomes = _run_session(tmp_path, monkeypatch, venv, items, _SHORT, budget=0)

    assert outcomes == {_A: "passed", _B: "passed"}
    assert venv.cases_run() == [[_A], [_B]]
    assert all("unittest_batch" not in item.properties() for item in items)


@pytest.mark.filterwarnings("ignore:Cannot find parallel config entry:UserWarning")
def test_entries_with_workers_are_not_batched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = _FakeInnerPytest(
        [
            {"tests": [(_A, "test_a1", "passed")], "serial_list": []},
        ]
    )
    monkeypatch.setenv("LLM_TEST_PARALLEL_OVERRIDE", "2")
    monkeypatch.setitem(sys.modules, "pynvml", _no_nvml())
    options = {"--run-ray": False, "--test-prefix": _STAGE, "--unittest-batch-max-seconds": 900}
    item = _Item(_A)
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=lambda name, default=None: options.get(name, default)),
        session=SimpleNamespace(items=[item, _Item(_B)]),
        node=item,
    )
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    _TEST_UNITTESTS.test_unittests_v2(str(tmp_path), venv, _A, str(output_dir), request)

    assert venv.cases_run() == [[_A]]
    assert "-n" in venv.commands[0]


def _plan_request(items: list[_Item], recorded: dict[str, float], tmp_path: Path):
    options = {"durations_path": _durations_file(tmp_path, recorded)}
    return SimpleNamespace(
        config=SimpleNamespace(getoption=lambda name, default=None: options.get(name, default)),
        session=SimpleNamespace(items=items),
        node=items[0],
    )


def test_plan_takes_following_entries_within_the_budget(tmp_path: Path) -> None:
    test_root = tmp_path / "tests"
    for directory in ("unittest", "unittest/a", "unittest/b"):
        (test_root / directory).mkdir(parents=True)
        (test_root / directory / "conftest.py").write_text("")
    (test_root / "unittest/a/sub").mkdir()
    cases = {
        "unittest/a/test_1.py": 50.0,
        "unittest/a/test_2.py": 50.0,
        "unittest/b/test_3.py": 10.0,  # other conftest.py files
        "unittest/a/test_4.py": 200.0,  # too long
        "unittest/a/test_5.py": 10.0,  # timeout marker
        "unittest/a/test_6.py -k x": 10.0,  # a selector
        "unittest/_torch/moe/test_7.py": 10.0,  # MoE
        "unittest/a/test_8.py": 10.0,  # workers
        "unittest/a/test_9.py": 110.0,  # over the budget
        "unittest/a/sub/test_10.py": 60.0,  # same conftest.py files
        "unittest/a/test_11.py": 10.0,  # taken by an earlier batch
    }
    items = [
        _Item(case, markers=("timeout",) if case.endswith("test_5.py") else ()) for case in cases
    ]
    request = _plan_request(items, cases, tmp_path)
    parallel_dict = {("GPU", "unittest/a/test_8.py"): 2}

    members = _TEST_UNITTESTS._plan_batch(
        request,
        "unittest/a/test_1.py",
        200.0,
        "GPU",
        parallel_dict,
        str(test_root),
        {"unittest/a/test_11.py": object()},
    )

    assert members == ["unittest/a/test_1.py", "unittest/a/test_2.py", "unittest/a/sub/test_10.py"]


def test_plan_stops_at_the_entry_limit(tmp_path: Path) -> None:
    cases = {f"unittest/fake/test_{i}.py": 1.0 for i in range(50)}
    items = [_Item(case) for case in cases]
    request = _plan_request(items, cases, tmp_path)

    members = _TEST_UNITTESTS._plan_batch(
        request, "unittest/fake/test_0.py", 900.0, "GPU", {}, str(_REPO_ROOT / "tests"), {}
    )

    assert members == list(cases)[: _TEST_UNITTESTS._BATCH_MAX_ENTRIES]


@pytest.mark.parametrize(
    "case, batchable",
    [
        ("unittest/_torch/test_x.py", True),
        ("unittest/_torch/attention", False),
        ("unittest/_torch/test_x.py::test_y", False),
        ("unittest/_torch/test_x.py -k y", False),
        ("unittest/_torch/moe/test_x.py", False),
        ('unittest/_torch/test_x.py -m "not slow"', False),
        ("unittest/_torch/test 'x.py", False),
    ],
)
def test_batchable_case(case: str, batchable: bool) -> None:
    assert _TEST_UNITTESTS._batchable_case(case) is batchable


def test_split_shares_the_time_outside_tests(tmp_path: Path) -> None:
    batch_xml = tmp_path / "batch.xml"
    _write_report(
        str(batch_xml),
        [
            (_classname(_A), "test_a1", "passed"),
            (_classname(_B, "TestB"), "test_b1", "passed"),
            (_classname(_B, "TestB"), "test_b2", "passed"),
        ],
        complete=True,
    )

    results = _TEST_UNITTESTS._split_batch_report(
        str(batch_xml),
        str(tmp_path / "unfinished.txt"),
        [_A, _B],
        f"{_STAGE}/unittest",
        {_A: "id-a", _B: "id-b"},
        str(tmp_path),
        "batch-x",
        16.0,
        0,
    )

    # 6 s of tests; the other 10 s of the batch are shared equally.
    assert results[_A].seconds == pytest.approx(2.0 + 5.0)
    assert results[_B].seconds == pytest.approx(4.0 + 5.0)
    assert {case: result.verdict for case, result in results.items()} == {
        _A: "passed",
        _B: "passed",
    }


def test_split_maps_tests_to_the_longest_matching_entry(tmp_path: Path) -> None:
    outer = "unittest/fake/test_x.py"
    inner = "unittest/fake/test_x/test_y.py"
    batch_xml = tmp_path / "batch.xml"
    _write_report(
        str(batch_xml),
        [(_classname(outer, "TestX"), "test_1", "passed"), (_classname(inner), "test_2", "failed")],
        complete=True,
    )

    results = _TEST_UNITTESTS._split_batch_report(
        str(batch_xml),
        str(tmp_path / "unfinished.txt"),
        [outer, inner],
        f"{_STAGE}/unittest",
        {outer: "id-1", inner: "id-2"},
        str(tmp_path),
        "batch-x",
        5.0,
        1,
    )

    assert results[outer].verdict == "passed"
    assert results[inner].verdict == "rerun"
    assert "test_2" in results[inner].reason
