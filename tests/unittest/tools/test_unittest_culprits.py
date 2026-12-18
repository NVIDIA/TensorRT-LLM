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
"""Tests for unittest artifacts, culprit attribution, parallel config, phases, and stage selection."""

import importlib.util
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

    def tests_path() -> str:
        return str(_REPO_ROOT / "tests")

    conftest_module.tests_path = tests_path

    previous_defs = sys.modules.get("defs")
    previous_conftest = sys.modules.get("defs.conftest")
    sys.modules["defs"] = defs_module
    sys.modules["defs.conftest"] = conftest_module
    try:
        spec = importlib.util.spec_from_file_location("_test_unittests_under_test", _MODULE_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous_defs is None:
            sys.modules.pop("defs", None)
        else:
            sys.modules["defs"] = previous_defs
        if previous_conftest is None:
            sys.modules.pop("defs.conftest", None)
        else:
            sys.modules["defs.conftest"] = previous_conftest
    return module


_TEST_UNITTESTS = _load_test_unittests_module()
_junit_all_tests_skipped = _TEST_UNITTESTS._junit_all_tests_skipped
_junit_culprits = _TEST_UNITTESTS._junit_culprits
_fail_unittests = _TEST_UNITTESTS._fail_unittests
_parallel_config_key = _TEST_UNITTESTS._parallel_config_key
_read_no_xdist_tests = _TEST_UNITTESTS._read_no_xdist_tests
_stage_unittest_markexpr = _TEST_UNITTESTS._stage_unittest_markexpr
_unittest_case_filename = _TEST_UNITTESTS._unittest_case_filename


def test_junit_all_tests_skipped(tmp_path: Path) -> None:
    report = tmp_path / "results.xml"
    report.write_text(
        """<testsuites>
  <testsuite name="pytest" errors="0" failures="0" skipped="2" tests="2">
    <testcase classname="pkg.test_awq" name="test_a"><skipped message="SM100" /></testcase>
    <testcase classname="pkg.test_awq" name="test_b"><skipped message="SM100" /></testcase>
  </testsuite>
</testsuites>
""",
        encoding="utf-8",
    )
    assert _junit_all_tests_skipped(str(report)) is True

    report.write_text(
        """<testsuites>
  <testsuite name="pytest" errors="0" failures="0" skipped="1" tests="2">
    <testcase classname="pkg.test_awq" name="test_a"><skipped message="SM100" /></testcase>
    <testcase classname="pkg.test_awq" name="test_b" />
  </testsuite>
</testsuites>
""",
        encoding="utf-8",
    )
    assert _junit_all_tests_skipped(str(report)) is False

    report.write_text(
        """<testsuites>
  <testsuite name="pytest" errors="0" failures="0" skipped="0" tests="0" />
</testsuites>
""",
        encoding="utf-8",
    )
    assert _junit_all_tests_skipped(str(report)) is False
    assert _junit_all_tests_skipped(str(tmp_path / "missing.xml")) is False

    report.write_text("<testsuites>", encoding="utf-8")
    assert _junit_all_tests_skipped(str(report)) is False

    # PeriodicJUnitXML always writes suite counts. A report without them still
    # classifies from testcase nodes, which is the only path this helper uses.
    report.write_text(
        """<testsuites>
  <testsuite name="pytest">
    <testcase classname="pkg.test_awq" name="test_a"><skipped message="SM100" /></testcase>
  </testsuite>
</testsuites>
""",
        encoding="utf-8",
    )
    assert _junit_all_tests_skipped(str(report)) is True

    # Non-strict xfail is <skipped type="pytest.xfail"> and is included in the
    # suite skipped count, but the test body ran.
    report.write_text(
        """<testsuites>
  <testsuite name="pytest" errors="0" failures="0" skipped="2" tests="2">
    <testcase classname="pkg.test_awq" name="test_a">
      <skipped type="pytest.xfail" message="known" />
    </testcase>
    <testcase classname="pkg.test_awq" name="test_b">
      <skipped type="pytest.xfail" message="known" />
    </testcase>
  </testsuite>
</testsuites>
""",
        encoding="utf-8",
    )
    assert _junit_all_tests_skipped(str(report)) is False

    # A retry merge can leave suite skipped="0" while the kept testcase skipped.
    report.write_text(
        """<testsuites>
  <testsuite name="pytest" errors="0" failures="0" skipped="0" tests="1">
    <testcase classname="pkg.test_awq" name="test_a">
      <skipped type="pytest.skip" message="SM100" />
    </testcase>
  </testsuite>
</testsuites>
""",
        encoding="utf-8",
    )
    assert _junit_all_tests_skipped(str(report)) is True


def test_junit_culprits_reports_failures_and_errors(tmp_path: Path) -> None:
    prefix = "unittest/_torch/modeling_v2/models/kimi_k3_vl/ops/norm/test_modeling_v2_attn_res"
    case = f"{prefix}_fwd.py"
    other_case = f"{prefix}_rmsnorm_fwd.py"
    report = tmp_path / f"results-sub-unittests-{_unittest_case_filename(case)}.xml"
    other_report = tmp_path / f"results-sub-unittests-{_unittest_case_filename(other_case)}.xml"
    report.write_text(
        """<testsuites>
  <testsuite>
    <testcase classname="pkg.test_alpha" name="test_failure"><failure /></testcase>
    <testcase classname="pkg.test_beta" name="test_error"><error /></testcase>
    <testcase classname="pkg.test_gamma" name="test_pass" />
    <testcase classname="pkg.test_delta"><failure /></testcase>
  </testsuite>
</testsuites>
""",
        encoding="utf-8",
    )

    # Writing a second long-prefix case must not overwrite the first case's failures.
    other_report.write_text(
        '<testsuites><testsuite><testcase name="pass" /></testsuite></testsuites>'
    )
    assert len(_unittest_case_filename(case)) <= 80
    assert _junit_culprits(str(other_report)) == []
    assert _junit_culprits(str(report)) == [
        "FAILED pkg.test_alpha::test_failure",
        "ERROR pkg.test_beta::test_error",
    ]


@pytest.mark.parametrize("contents", [None, "<testsuites>"])
def test_junit_culprits_ignores_unreadable_or_malformed_xml(
    tmp_path: Path, contents: str | None
) -> None:
    report = tmp_path / "results.xml"
    if contents is not None:
        report.write_text(contents, encoding="utf-8")

    assert _junit_culprits(str(report)) == []


def _unfinished_failure(
    tmp_path: Path, case: str, nodeids: list[str], junit_contents: str | None = None
) -> str:
    (tmp_path / "unfinished_test.txt").write_text("\n".join(nodeids) + "\n", encoding="utf-8")
    report = tmp_path / "results.xml"
    if junit_contents is not None:
        report.write_text(junit_contents, encoding="utf-8")
    with pytest.raises(AssertionError) as error:
        _fail_unittests(
            "failure reported in unittests",
            str(report),
            str(tmp_path),
            case,
        )
    return str(error.value)


def test_fail_unittests_filters_unfinished_tests_by_path_boundary(tmp_path: Path) -> None:
    message = _unfinished_failure(
        tmp_path,
        "unittest/foo",
        [
            "unittest/foo::test_package",
            "unittest/foo/test_target.py::test_target",
            "unittest/foo_bar/test_stale.py::test_stale",
            "unittest/other/test_stale.py::test_stale",
        ],
    )

    assert "IN-FLIGHT unittest/foo::test_package" in message
    assert "IN-FLIGHT unittest/foo/test_target.py::test_target" in message
    assert "foo_bar" not in message
    assert "unittest/other" not in message


def test_fail_unittests_matches_stage_prefixed_unfinished_tests(tmp_path: Path) -> None:
    message = _unfinished_failure(
        tmp_path,
        "unittest/_torch/thop/parallel",
        [
            "DGX_H100-PyTorch-1/unittest/_torch/thop/parallel/test_target.py::test_target",
            "DGX_H100-PyTorch-1/unittest/_torch/thop/parallel_extra/test_stale.py::test_stale",
            "DGX_H100-PyTorch-1/unittest/_torch/other/test_stale.py::test_stale",
        ],
    )

    assert (
        "IN-FLIGHT DGX_H100-PyTorch-1/unittest/_torch/thop/parallel/test_target.py::test_target"
    ) in message
    assert "parallel_extra" not in message
    assert "unittest/_torch/other" not in message


def test_fail_unittests_normalizes_test_selector_to_its_case_path(tmp_path: Path) -> None:
    message = _unfinished_failure(
        tmp_path,
        "-m gpu unittest/foo/test_target.py::test_selected",
        [
            "DGX_H100-PyTorch-1/unittest/foo/test_target.py::test_selected",
            "DGX_H100-PyTorch-1/unittest/foo/test_target.py::test_selected[param]",
            "DGX_H100-PyTorch-1/unittest/foo/test_target.py::test_other",
            "DGX_H100-PyTorch-1/unittest/foo/test_target.pyx::test_stale",
            "DGX_H100-PyTorch-1/unittest/other/test_stale.py::test_stale",
        ],
    )

    assert "unittest/foo/test_target.py::test_selected" in message
    assert "unittest/foo/test_target.py::test_selected[param]" in message
    assert "test_target.py::test_other" not in message
    assert "test_target.pyx" not in message
    assert "unittest/other" not in message


def test_fail_unittests_preserves_parameter_selector(tmp_path: Path) -> None:
    message = _unfinished_failure(
        tmp_path,
        "unittest/foo/test_target.py::test_selected[param-a]",
        [
            "DGX_H100-PyTorch-1/unittest/foo/test_target.py::test_selected[param-a]",
            "DGX_H100-PyTorch-1/unittest/foo/test_target.py::test_selected[param-b]",
            "DGX_H100-PyTorch-1/unittest/foo/test_target.py::test_other[param-a]",
        ],
    )

    assert "test_selected[param-a]" in message
    assert "test_selected[param-b]" not in message
    assert "test_other[param-a]" not in message


def test_fail_unittests_caps_culprit_list(tmp_path: Path) -> None:
    nodeids = [f"unittest/foo/test_{index}.py::test_case" for index in range(22)]

    message = _unfinished_failure(tmp_path, "unittest/foo", nodeids)

    assert "IN-FLIGHT unittest/foo/test_19.py::test_case" in message
    assert "IN-FLIGHT unittest/foo/test_20.py::test_case" not in message
    assert message.endswith("(+2 more)")


def test_fail_unittests_prioritizes_and_deduplicates_in_flight_culprits(
    tmp_path: Path,
) -> None:
    testcases = "".join(
        f'<testcase classname="pkg" name="test_{index}"><failure /></testcase>'
        for index in range(22)
    )
    in_flight = "unittest/foo/test_fatal.py::test_fatal"

    message = _unfinished_failure(
        tmp_path,
        "unittest/foo",
        [in_flight, in_flight],
        f"<testsuites><testsuite>{testcases}</testsuite></testsuites>",
    )

    assert message.count(f"IN-FLIGHT {in_flight}") == 1
    assert message.index("IN-FLIGHT") < message.index("FAILED")
    assert "FAILED pkg::test_18" in message
    assert "FAILED pkg::test_19" not in message
    assert message.endswith("(+3 more)")


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("unittest/_torch/attention", "unittest/_torch/attention"),
        (
            "unittest/_torch/attention --ignore=unittest/_torch/attention/sparse/test_a.py"
            " --ignore=unittest/_torch/attention/sparse/msa/test_b.py",
            "unittest/_torch/attention",
        ),
        (
            "unittest/_torch/modeling_v2 --ignore=unittest/_torch/modeling_v2/comm -k gpu",
            "unittest/_torch/modeling_v2 -k gpu",
        ),
        (
            'unittest/trt/attention/test_gpt_attention.py -k "partition0"',
            'unittest/trt/attention/test_gpt_attention.py -k "partition0"',
        ),
    ],
)
def test_parallel_config_key_strips_only_ignore_arguments(case: str, expected: str) -> None:
    assert _parallel_config_key(case) == expected


@pytest.mark.parametrize(
    ("markexpr", "stage_name", "expected"),
    [
        ("not cpu_only", "DGX_B200-PyTorch-1", "(not cpu_only) and not post_merge"),
        ("not cpu_only", "DGX_B200-PyTorch-1-cbts", "(not cpu_only) and not post_merge"),
        ("cpu_only", "CPU-PyTorch-1", "(cpu_only) and not post_merge"),
        ("", "DGX_H100-PyTorch-Sanity-Test-1", "not post_merge"),
        ("not cpu_only", "DGX_B200-PyTorch-Post-Merge-1", "not cpu_only"),
        ("not cpu_only", "GB300-4_GPUs-PyTorch-Post-Merge-2", "not cpu_only"),
        ("not cpu_only", None, "not cpu_only"),
        (None, "", None),
    ],
)
def test_stage_unittest_markexpr_keeps_post_merge_tests_out_of_pre_merge_stages(
    markexpr: str | None, stage_name: str | None, expected: str | None
) -> None:
    assert _stage_unittest_markexpr(markexpr, stage_name) == expected


def test_read_no_xdist_tests_consumes_the_list(tmp_path: Path) -> None:
    listed = tmp_path / "no-xdist-tests.txt"
    listed.write_text("CPU/unittest/a.py::test_alone\n\nCPU/unittest/b.py::TestB::test_x\n")

    assert _read_no_xdist_tests(str(listed)) == [
        "CPU/unittest/a.py::test_alone",
        "CPU/unittest/b.py::TestB::test_x",
    ]
    assert not listed.exists()
    # No file: the workers stopped before collection finished, so it is unknown.
    assert _read_no_xdist_tests(str(listed)) is None


def test_read_no_xdist_tests_empty_list_means_no_serial_phase(tmp_path: Path) -> None:
    listed = tmp_path / "no-xdist-tests.txt"
    listed.write_text("")

    assert _read_no_xdist_tests(str(listed)) == []
    assert not listed.exists()


def test_unittests_exposes_only_generic_runner() -> None:
    exported_tests = sorted(
        name
        for name, value in vars(_TEST_UNITTESTS).items()
        if (name.startswith("test_") and callable(value))
        or (name.startswith("Test") and isinstance(value, type))
    )
    assert exported_tests == ["test_unittests_v2"]


def _write_junit(path: str, tests: dict[str, str]) -> None:
    cases = "".join(
        f'<testcase classname="test_fake" name="{name}" time="0.1">'
        + ('<failure message="failed"/>' if outcome == "failed" else "")
        + "</testcase>"
        for name, outcome in tests.items()
    )
    failures = sum(outcome == "failed" for outcome in tests.values())
    Path(path).write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest" errors="0" '
        f'failures="{failures}" skipped="0" tests="{len(tests)}" time="1.0">{cases}'
        "</testsuite></testsuites>"
    )


def _report_outcomes(report: Path) -> dict[str, str]:
    return {
        case.get("name"): "failed" if case.find("failure") is not None else "passed"
        for case in ElementTree.parse(report).getroot().iter("testcase")
    }


class _ScriptedVenv:
    """Stands in for the inner pytest runs of the wrapper, one scripted run per call.

    Each run may list the no_xdist node IDs a parallel phase leaves behind
    (``serial_list``), the tests its JUnit report holds (``tests``; ``None`` writes
    no report) and its exit code (``returncode``).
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
        if run.get("tests") is not None:
            _write_junit(options["--periodic-junit-xmlpath"], run["tests"])
        if run.get("returncode", 0):
            raise CalledProcessError(run["returncode"], cmd)

    def phases(self) -> list[str]:
        """Each run's --xdist-phase, with " --lf" added for the rerun of failed tests."""
        names = []
        for cmd in self.commands:
            phase = next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--xdist-phase="))
            names.append(f"{phase} --lf" if "--lf" in cmd else phase)
        return names


def _no_nvml() -> types.ModuleType:
    module = types.ModuleType("pynvml")

    class NVMLError(Exception):
        pass

    def nvml_init() -> None:
        raise NVMLError("no NVML in this test")

    module.NVMLError = NVMLError
    module.nvmlInit = nvml_init
    return module


_FAKE_CASE = "unittest/fake"
_FAKE_CASE_FN = _unittest_case_filename(_FAKE_CASE)


def _run_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, venv: _ScriptedVenv, workers: int = 2
) -> Path:
    """Run the wrapper on a fake case with ``workers`` workers and return its final report."""
    monkeypatch.setenv("LLM_TEST_PARALLEL_OVERRIDE", str(workers))
    monkeypatch.setitem(sys.modules, "pynvml", _no_nvml())
    options = {"--run-ray": False}
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=lambda name, default=None: options.get(name, default)),
        node=SimpleNamespace(user_properties=[]),
    )
    output_dir = tmp_path / "output"
    output_dir.mkdir(exist_ok=True)
    with warnings.catch_warnings():
        # The fake case has no parallel config entry; the override sets the workers.
        warnings.filterwarnings(
            "ignore", message="Cannot find parallel config entry", category=UserWarning
        )
        _TEST_UNITTESTS.test_unittests_v2(str(tmp_path), venv, _FAKE_CASE, str(output_dir), request)
    return output_dir / f"results-sub-unittests-{_FAKE_CASE_FN}.xml"


def test_worker_run_without_no_xdist_tests_is_one_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = _ScriptedVenv([{"serial_list": [], "tests": {"t1": "passed", "t2": "passed"}}])

    report = _run_wrapper(tmp_path, monkeypatch, venv)

    assert venv.phases() == ["parallel"]
    assert venv.commands[0][venv.commands[0].index("-n") + 1] == "2"
    assert _report_outcomes(report) == {"t1": "passed", "t2": "passed"}
    assert not list(report.parent.glob("no-xdist-tests-*"))


def test_no_xdist_tests_run_serially_after_the_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = _ScriptedVenv(
        [
            {"serial_list": ["unittest/fake/test_a.py::test_alone"], "tests": {"t1": "passed"}},
            {"tests": {"test_alone": "passed"}},
        ]
    )

    report = _run_wrapper(tmp_path, monkeypatch, venv)

    assert venv.phases() == ["parallel", "serial"]
    serial = venv.commands[1]
    assert "-n" not in serial and serial[serial.index("-p") + 1] == "no:xdist"
    assert _report_outcomes(report) == {"t1": "passed", "test_alone": "passed"}
    assert not list(report.parent.glob("no-xdist-tests-*"))


def test_bundle_of_only_no_xdist_tests_reports_the_serial_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Deselecting every test leaves the parallel phase with exit code 5 and no report.
    venv = _ScriptedVenv(
        [
            {"serial_list": ["unittest/fake/test_a.py::test_alone"], "returncode": 5},
            {"tests": {"test_alone": "passed"}},
        ]
    )

    report = _run_wrapper(tmp_path, monkeypatch, venv)

    assert venv.phases() == ["parallel", "serial"]
    assert _report_outcomes(report) == {"test_alone": "passed"}


def test_failed_parallel_phase_retries_before_the_serial_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = _ScriptedVenv(
        [
            {
                "serial_list": ["unittest/fake/test_a.py::test_alone"],
                "tests": {"t1": "passed", "t2": "failed"},
                "returncode": 1,
            },
            {"tests": {"t2": "passed"}},
            {"tests": {"test_alone": "passed"}},
        ]
    )

    report = _run_wrapper(tmp_path, monkeypatch, venv)

    # The retry keeps deselecting no_xdist tests, so they run once, in the serial phase.
    assert venv.phases() == ["parallel", "parallel --lf", "serial"]
    assert _report_outcomes(report) == {"t1": "passed", "t2": "passed", "test_alone": "passed"}


def test_failed_serial_phase_fails_the_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = _ScriptedVenv(
        [
            {"serial_list": ["unittest/fake/test_a.py::test_alone"], "tests": {"t1": "passed"}},
            {"tests": {"test_alone": "failed"}, "returncode": 1},
        ]
    )

    with pytest.raises(AssertionError, match="failure reported in unittests") as error:
        _run_wrapper(tmp_path, monkeypatch, venv)

    assert "FAILED test_fake::test_alone" in str(error.value)
    assert venv.phases() == ["parallel", "serial"]


def test_serial_phase_without_report_is_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = _ScriptedVenv(
        [
            {"serial_list": ["unittest/fake/test_a.py::test_alone"], "tests": {"t1": "passed"}},
            {"returncode": 1},
        ]
    )

    with pytest.raises(AssertionError, match=r"\(no_xdist phase\)"):
        _run_wrapper(tmp_path, monkeypatch, venv)

    assert venv.phases() == ["parallel", "serial"]


def test_parallel_phase_without_report_or_no_xdist_tests_is_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = _ScriptedVenv([{"serial_list": [], "returncode": 5}])

    with pytest.raises(AssertionError, match=r"\(parallel phase\)"):
        _run_wrapper(tmp_path, monkeypatch, venv)

    assert venv.phases() == ["parallel"]


def test_unlisted_no_xdist_tests_still_run_after_a_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The workers failed before writing the list, so the serial phase looks for the tests.
    venv = _ScriptedVenv(
        [
            {"tests": {"t1": "passed", "t2": "failed"}, "returncode": 1},
            {"tests": {"t2": "passed"}},
            {"tests": {"test_alone": "passed"}},
        ]
    )

    report = _run_wrapper(tmp_path, monkeypatch, venv)

    assert venv.phases() == ["parallel", "parallel --lf", "serial"]
    assert _report_outcomes(report) == {"t1": "passed", "t2": "passed", "test_alone": "passed"}


def test_unlisted_bundle_without_no_xdist_tests_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    venv = _ScriptedVenv(
        [
            {"tests": {"t1": "passed", "t2": "failed"}, "returncode": 1},
            {"tests": {"t2": "passed"}},
            {"returncode": 5},
        ]
    )

    report = _run_wrapper(tmp_path, monkeypatch, venv)

    assert venv.phases() == ["parallel", "parallel --lf", "serial"]
    assert _report_outcomes(report) == {"t1": "passed", "t2": "passed"}


def test_files_from_an_earlier_run_do_not_leak_into_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _write_junit(str(output_dir / f"results-sub-unittests-{_FAKE_CASE_FN}.xml"), {"old": "failed"})
    for phase in ("parallel", "retry", "serial"):
        _write_junit(
            str(output_dir / f"{phase}-sub-results-unittests-{_FAKE_CASE_FN}.xml.intermediate"),
            {f"stale_{phase}": "failed"},
        )
    (output_dir / f"no-xdist-tests-{_FAKE_CASE_FN}.txt").write_text(
        "unittest/fake/test_old.py::x\n"
    )
    venv = _ScriptedVenv(
        [
            {"serial_list": ["unittest/fake/test_a.py::test_alone"], "returncode": 5},
            {"tests": {"test_alone": "passed"}},
        ]
    )

    report = _run_wrapper(tmp_path, monkeypatch, venv)

    assert venv.phases() == ["parallel", "serial"]
    assert _report_outcomes(report) == {"test_alone": "passed"}
    assert sorted(path.name for path in output_dir.iterdir()) == [report.name]


@pytest.mark.parametrize("workers", [1, 2])
def test_report_from_an_earlier_run_is_not_blamed_for_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    stale = output_dir / f"results-sub-unittests-{_FAKE_CASE_FN}.xml"
    _write_junit(str(stale), {"old": "failed"})
    # With two workers, every test is no_xdist and the serial phase then crashes.
    runs = [{"returncode": 1}]
    if workers == 2:
        runs = [{"serial_list": ["unittest/fake/test_a.py::test_alone"], "returncode": 5}] + runs
    venv = _ScriptedVenv(runs)

    with pytest.raises(AssertionError) as error:
        _run_wrapper(tmp_path, monkeypatch, venv, workers=workers)

    assert "old" not in str(error.value)
    assert not stale.exists()


@pytest.mark.parametrize("fault", ["interrupted", "missing", "entry", "attempt", "incomplete"])
def test_visual_gen_serial_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_TEST_PARALLEL_OVERRIDE", "1")
    monkeypatch.setitem(sys.modules, "pynvml", _no_nvml())
    output = tmp_path / "reports"
    output.mkdir()
    first = 'unittest/_torch/visual_gen/multi_gpu/test_token_sharded_tp_collectives.py -k "nccl and [8]"'
    second = 'unittest/_torch/visual_gen/multi_gpu/test_wan_token_sharded_tp.py -m "gpu8"'
    options = {"--test-prefix": "DGX_B200-8_GPUs-PyTorch-2", "--unittest-markexpr": "not cpu_only"}
    config = SimpleNamespace(getoption=lambda name, default=None: options.get(name, default))
    attempts = []

    def launch(cmd: list[str], cwd: str, env: dict[str, str]) -> None:
        assert Path(cwd) != tmp_path
        assert cmd[:2] == ["-m", "pytest"]
        path = Path(
            next(s.split("=", 1)[1] for s in cmd if s.startswith("--periodic-junit-xmlpath="))
        )
        assert path.parent == output and not path.exists()
        entry, report_id = env["TRTLLM_UNITTEST_ENTRY"], env["TRTLLM_UNITTEST_REPORT_ID"]
        attempts.append((entry, report_id))
        if entry == first:
            assert cmd[cmd.index("-k") + 1] == "nccl and [8]"
        else:
            combined = cmd[cmd.index("-m", 2) + 1]
            assert combined.startswith("(gpu8) and (") and "not cpu_only" in combined
        error = fault if len(attempts) == 2 else None
        if error == "interrupted":
            _write_junit(str(path), {"interrupted": "failed"})
            raise CalledProcessError(-15, cmd)
        if error == "missing":
            return
        _write_junit(str(path), {"inner": "passed"})
        tree = ElementTree.parse(path)
        suite = tree.find("testsuite")
        assert suite is not None
        props = ElementTree.SubElement(suite, "properties")
        for name, value in {
            "unittest_entry": first if error == "entry" else entry,
            "unittest_report_id": attempts[0][1] if error == "attempt" else report_id,
            "pytest_session_complete": "false" if error == "incomplete" else "true",
        }.items():
            ElementTree.SubElement(props, "property", name=name, value=value)
        tree.write(path)

    def run(case: str) -> None:
        request = SimpleNamespace(config=config, node=SimpleNamespace(user_properties=[]))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Cannot find parallel config entry")
            _TEST_UNITTESTS.test_unittests_v2(
                str(tmp_path), SimpleNamespace(run_cmd=launch), case, "reports", request
            )
        assert dict(request.node.user_properties)["unittest_report_id"] == attempts[-1][1]

    run(first)
    completed = output / f"results-sub-unittests-{_unittest_case_filename(first)}.xml"
    saved = completed.read_bytes()
    reason = {"interrupted": "interrupted", "missing": "Cannot read", "incomplete": "Incomplete"}
    with pytest.raises(AssertionError, match=reason.get(fault, "Wrong unittest")):
        run(second)
    run(second)
    assert [case for case, _ in attempts] == [first, second, second]
    assert len({key for _, key in attempts}) == 3
    assert completed.read_bytes() == saved


@pytest.mark.parametrize("stage", ["DGX_B200-PyTorch-1", "DGX_B200-8_GPUs-PyTorch-1"])
def test_visual_gen_single_entry(stage: str) -> None:
    from unittest.mock import Mock

    from test_common.visual_gen.unittest_batch import run

    node = SimpleNamespace(callspec=SimpleNamespace(params={"case": "test_single.py"}))
    session = SimpleNamespace(items=[node], stash=pytest.Stash(), addfinalizer=Mock())
    req = SimpleNamespace(node=node, session=session, config=SimpleNamespace(pluginmanager=Mock()))
    runner = Mock(return_value=None)
    venv = SimpleNamespace(run_cmd=runner)
    cmd = ["-m", "pytest", "test_single.py"]
    assert run(req, stage, lambda _: 1, venv, cmd, ".", {}) == 0
    runner.assert_called_once_with(cmd, cwd=".", env={})


@pytest.mark.skipif(sys.platform != "linux", reason="uses Unix descriptor passing and prctl")
@pytest.mark.parametrize("outcome", ["passed", "failed", "killed"])
def test_visual_gen_worker_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    import os
    from unittest.mock import Mock

    from test_common.visual_gen.unittest_batch import Worker

    def item(name: str) -> Mock:
        case = f"unittest/_torch/visual_gen/multi_gpu/test_{name}.py"
        return Mock(
            spec=pytest.Function,
            originalname="test_unittests_v2",
            callspec=SimpleNamespace(params={"case": case}),
            get_closest_marker=lambda _: None,
        )

    def launch(cmd, *, caller, env, **kwargs):
        return caller([sys.executable, *cmd], env={**os.environ, **env}, **kwargs)

    defs = types.ModuleType("defs")
    defs.__path__ = [str(_MODULE_PATH.parent)]
    monkeypatch.setitem(sys.modules, "defs", defs)
    monkeypatch.delenv("JENKINS_HOME", raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    items = [item(name) for name in ("parallel_attention", "parallel_conv", "parallel_group_norm")]
    venv = SimpleNamespace(run_cmd=launch)
    worker = Worker()

    def run(index: int, action: str) -> int:
        path = str(tmp_path / f"path-{index}")
        other_path = str(tmp_path / f"path-{1 - index}")
        test = tmp_path / f"test_{index}.py"
        test.write_text(
            "import os, pathlib, sys\n"
            "def test_run():\n"
            f"    assert os.environ['ENTRY'] == '{index}'\n"
            "    assert 'LEFTOVER' not in os.environ\n"
            "    assert os.getsid(0) == os.getpid()\n"
            f"    assert sys.path.count({path!r}) == 1\n"
            f"    assert {other_path!r} not in sys.path\n"
            "    os.environ['LEFTOVER'] = 'yes'\n"
            f"    pathlib.Path('{index}').write_text(str(os.getpid()))\n"
            f"    {action}\n"
        )
        env = {
            "ENTRY": str(index),
            "PYTHONPATH": os.pathsep.join(
                [
                    path,
                    str(_REPO_ROOT / "tests"),
                    os.environ.get("PYTHONPATH", ""),
                ]
            ),
        }
        req = SimpleNamespace(node=items[index], session=SimpleNamespace(items=items))
        cmd = ["-m", "pytest", "-p", "no:cacheprovider", "-q", test.name]
        return worker.call(req, 2, lambda _: 1, venv, cmd, tmp_path, env)

    try:
        assert run(0, "pass") == 0
        assert not (tmp_path / "1").exists()
        action, result = {
            "passed": ("pass", 0),
            "failed": ("assert False", 1),
            "killed": ("os.kill(os.getpid(), 9)", -9),
        }[outcome]
        assert run(1, action) == result
        assert (tmp_path / "0").read_text() == (tmp_path / "1").read_text()
        assert (worker.proc is None) == (result != 0)
        assert not (tmp_path / "2").exists()
    finally:
        worker.close()
