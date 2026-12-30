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
"""Behavioral unit tests for per-step timeout snapshots and reconciliation."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

__extra_import_path__ = ["~/jenkins/scripts"]

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS_DIR = str(_REPO_ROOT / "jenkins" / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import generate_timeout_xml  # noqa: E402
import timeout_snapshot  # noqa: E402

STAGE = "DGX_H100-PyTorch-Ray-1"


def _load_test_unittests_module() -> types.ModuleType:
    """Load test_unittests.py without importing the heavyweight integration conftest."""
    defs_module = types.ModuleType("defs")
    defs_module.__path__ = []
    conftest_module = types.ModuleType("defs.conftest")
    conftest_module.tests_path = lambda: str(_REPO_ROOT / "tests")

    prev_defs = sys.modules.get("defs")
    prev_conftest = sys.modules.get("defs.conftest")
    sys.modules["defs"] = defs_module
    sys.modules["defs.conftest"] = conftest_module
    try:
        module_path = _REPO_ROOT / "tests" / "integration" / "defs" / "test_unittests.py"
        spec = importlib.util.spec_from_file_location("_test_unittests_timeout_test", module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if prev_defs is None:
            sys.modules.pop("defs", None)
        else:
            sys.modules["defs"] = prev_defs
        if prev_conftest is None:
            sys.modules.pop("defs.conftest", None)
        else:
            sys.modules["defs.conftest"] = prev_conftest
    return module


def _write_junit_xml(path: Path, cases: list[tuple[str, str, str]]) -> None:
    """Write a minimal JUnit XML where each item is ``(classname, name, status)``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suite = ET.Element("testsuite", {"name": STAGE, "tests": str(len(cases))})
    for classname, name, status in cases:
        tc = ET.SubElement(suite, "testcase", {"classname": classname, "name": name, "time": "1.0"})
        if status == "fail":
            ET.SubElement(tc, "failure", {"message": "boom"})
        elif status == "error":
            ET.SubElement(tc, "error", {"message": "err"})
    root = ET.Element("testsuites")
    root.append(suite)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _timeout_record(nodeid: str, timeout: float, attempt: int = 1) -> str:
    payload = json.dumps({"nodeid": nodeid, "attempt": attempt, "timeout": timeout})
    return f"TRTLLM_PYTEST_TIMEOUT {payload}\n"


def _parsed_timeout_cases(stage_dir: Path) -> list[ET.Element]:
    xml_path = stage_dir / "results-timeout.xml"
    assert xml_path.exists()
    return list(ET.parse(xml_path).getroot().iter("testcase"))


def _result_cases(stage_dir: Path) -> list[ET.Element]:
    """Read the ordinary and timeout reports selected for publication."""
    cases = []
    for path in sorted(stage_dir.glob("results*.xml")):
        root = ET.parse(path).getroot()
        for suite in root.iter("testsuite"):
            assert int(suite.get("tests", "0")) == len(suite.findall("testcase"))
        cases.extend(root.iter("testcase"))
    return cases


def _published_cases(workspace: Path, evidence_file: Path) -> list[ET.Element]:
    """Run the final snapshot script and read the XMLs selected for publication."""
    archive = "published.tar.gz"
    published = subprocess.run(
        ["bash", str(_REPO_ROOT / "jenkins" / "scripts" / "progress_snapshot.sh")],
        env={
            **os.environ,
            "WORKSPACE": str(workspace),
            "STAGE_NAME": STAGE,
            "PROGRESS_TAR": archive,
            "LABEL": "regression final snapshot",
            "FINAL_SNAPSHOT": "1",
            "PROGRESS_HASH_FILE": "",
            "POST_TAG": "",
            "TIMEOUT_XML_SCRIPT": str(
                _REPO_ROOT / "jenkins" / "scripts" / "generate_timeout_xml.py"
            ),
            "TIMEOUT_EVIDENCE_FILE": str(evidence_file),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert published.returncode == 0, published.stdout + published.stderr
    published_cases = []
    with tarfile.open(workspace / archive) as tar:
        for member in tar.getmembers():
            path = Path(member.name)
            if path.parent == Path(STAGE) and path.match("results*.xml"):
                stream = tar.extractfile(member)
                assert stream is not None
                root = ET.parse(stream).getroot()
                for suite_node in root.iter("testsuite"):
                    assert int(suite_node.get("tests", "0")) == len(suite_node.findall("testcase"))
                published_cases.extend(root.iter("testcase"))
    return published_cases


def test_timeout_resolved_by_rerun_for_outer_and_subtest(tmp_path: Path) -> None:
    stage_dir = tmp_path / STAGE
    stage_dir.mkdir()
    outer_recovered = f"{STAGE}/examples/test_a.py::test_recovered"
    outer_unresolved = f"{STAGE}/examples/test_b.py::test_iso"
    sub_recovered = f"{STAGE}/unittest/executor/test_ray_sleep_state.py::test_sub[1]"
    case_fn = "unittest-executor-test_ray_sleep_state.py-0e18cd29d3395143"

    # Regular run: both outer_recovered and sub_recovered time out.
    timeout_snapshot.begin_step(str(stage_dir), "regular-run")
    (stage_dir / "unfinished_test.txt").write_text(outer_recovered + "\n", encoding="utf-8")
    (stage_dir / f"unfinished-sub-unittests-{case_fn}.txt").write_text(
        sub_recovered + "\n", encoding="utf-8"
    )
    assert timeout_snapshot.end_step(str(stage_dir), "regular-run") is True
    assert (stage_dir / "unfinished_test.txt").read_text(encoding="utf-8") == ""
    assert not (stage_dir / f"unfinished-sub-unittests-{case_fn}.txt").exists()
    assert not (stage_dir / timeout_snapshot.CURRENT_PHASE_FILE).exists()

    # Rerun resolves both the outer test and the inner sub-test.
    _write_junit_xml(
        stage_dir / "rerun" / "regular" / "rerun_results_1.xml",
        [(f"{STAGE}.examples.test_a", "test_recovered", "pass")],
    )
    _write_junit_xml(
        stage_dir / f"results-sub-unittests-{case_fn}.xml",
        [(f"{STAGE}.unittest.executor.test_ray_sleep_state", "test_sub[1]", "pass")],
    )

    # Isolated run times out and is not rerun.
    timeout_snapshot.begin_step(str(stage_dir), "isolated-run")
    (stage_dir / "unfinished_test.txt").write_text(outer_unresolved + "\n", encoding="utf-8")
    assert timeout_snapshot.end_step(str(stage_dir), "isolated-run") is True

    evidence = tmp_path / "timeout-evidence.txt"
    evidence.write_text(
        _timeout_record(outer_recovered, 60.0)
        + _timeout_record(sub_recovered, 10.0)
        + _timeout_record(outer_unresolved, 180.0),
        encoding="utf-8",
    )

    remaining = timeout_snapshot.finalize(str(stage_dir), STAGE, str(evidence))
    assert remaining == [outer_unresolved]
    cases = _parsed_timeout_cases(stage_dir)
    assert len(cases) == 1
    assert cases[0].get("classname") == f"{STAGE}.examples.test_b"
    assert cases[0].get("name") == "test_iso"
    assert cases[0].get("timeout") == "1"
    assert cases[0].get("terminated_unexpectedly") == "0"
    assert cases[0].get("time") == "180.00"


def test_repeat_timeout_dedup_and_full_evidence_upgrade(tmp_path: Path) -> None:
    stage_dir = tmp_path / STAGE
    stage_dir.mkdir()
    nodeid = f"{STAGE}/examples/test_hang.py::test_slow"

    # Same test times out in both regular-run and regular-rerun.
    for phase in ("regular-run", "regular-rerun"):
        timeout_snapshot.begin_step(str(stage_dir), phase)
        (stage_dir / "unfinished_test.txt").write_text(nodeid + "\n", encoding="utf-8")
        assert timeout_snapshot.end_step(str(stage_dir), phase) is True

    # Step log is truncated (no marker), so initial finalize without evidence marks unexpected.
    step_log = stage_dir / "rerun" / "regular" / "first_run_output.log"
    step_log.parent.mkdir(parents=True, exist_ok=True)
    step_log.write_text("truncated tail without marker\n", encoding="utf-8")

    remaining = timeout_snapshot.finalize(str(stage_dir), STAGE)
    assert remaining == [nodeid]
    cases = _parsed_timeout_cases(stage_dir)
    assert len(cases) == 1
    assert cases[0].get("timeout") == "0"
    assert cases[0].get("terminated_unexpectedly") == "1"

    # Later finalize with complete TIMEOUT_EVIDENCE_FILE upgrades classification cleanly.
    evidence = tmp_path / "full-evidence.txt"
    evidence.write_text(_timeout_record(nodeid, 240.0), encoding="utf-8")
    remaining = timeout_snapshot.finalize(str(stage_dir), STAGE, str(evidence))
    assert remaining == [nodeid]
    cases = _parsed_timeout_cases(stage_dir)
    assert len(cases) == 1
    assert cases[0].get("timeout") == "1"
    assert cases[0].get("time") == "240.00"


def test_mid_run_kill_with_and_without_current_phase(tmp_path: Path) -> None:
    # With current_phase.txt='regular-run', a later rerun result resolves the killed test.
    stage_a = tmp_path / "with_phase"
    stage_a.mkdir()
    nodeid = f"{STAGE}/examples/test_x.py::test_killed"
    timeout_snapshot.begin_step(str(stage_a), "regular-run")
    (stage_a / "unfinished_test.txt").write_text(nodeid + "\n", encoding="utf-8")
    _write_junit_xml(
        stage_a / "rerun" / "regular" / "rerun_results_1.xml",
        [(f"{STAGE}.examples.test_x", "test_killed", "pass")],
    )
    assert timeout_snapshot.finalize(str(stage_a), STAGE) == []
    assert not (stage_a / "results-timeout.xml").exists()
    assert (stage_a / "timeout_snapshots" / "regular-run.txt").exists()

    # Without current_phase.txt, leftovers fall back to 'final' and are not resolved.
    stage_b = tmp_path / "without_phase"
    stage_b.mkdir()
    (stage_b / "unfinished_test.txt").write_text(nodeid + "\n", encoding="utf-8")
    _write_junit_xml(
        stage_b / "results.xml",
        [(f"{STAGE}.examples.test_x", "test_killed", "pass")],
    )
    remaining = timeout_snapshot.finalize(str(stage_b), STAGE)
    assert remaining == [nodeid]
    assert (stage_b / "timeout_snapshots" / "final.txt").exists()
    assert len(_parsed_timeout_cases(stage_b)) == 1


def test_unreadable_unfinished_and_corrupted_snapshot_preserved(tmp_path: Path) -> None:
    stage_dir = tmp_path / STAGE
    stage_dir.mkdir()
    unfinished = stage_dir / "unfinished_test.txt"
    bad_bytes = b"\xff\xfe\xfd"
    unfinished.write_bytes(bad_bytes)
    timeout_snapshot.begin_step(str(stage_dir), "regular-run")

    # end_step must not clear unreadable unfinished files and must drop current_phase.txt.
    assert timeout_snapshot.end_step(str(stage_dir), "regular-run") is False
    assert unfinished.read_bytes() == bad_bytes
    assert not (stage_dir / timeout_snapshot.CURRENT_PHASE_FILE).exists()

    # Corrupted snapshot file must not be overwritten by end_step or wipe results-timeout.xml.
    snap_dir = stage_dir / timeout_snapshot.SNAPSHOTS_DIR
    snap_dir.mkdir()
    corrupt_snap = snap_dir / "isolated-run.txt"
    corrupt_snap.write_bytes(bad_bytes)
    existing_xml = stage_dir / "results-timeout.xml"
    existing_xml.write_text(
        f'<testsuites><testsuite name="{STAGE}"><testcase classname="c" name="n"/></testsuite></testsuites>',
        encoding="utf-8",
    )

    # finalize must not raise on unreadable live or snapshot files and must keep existing XML.
    assert timeout_snapshot.finalize(str(stage_dir), STAGE) == []
    assert unfinished.read_bytes() == bad_bytes
    assert corrupt_snap.read_bytes() == bad_bytes
    assert existing_xml.exists()


def test_killed_sequential_retry_not_resolved_by_restored_parallel_failure(
    tmp_path: Path,
) -> None:
    mod = _load_test_unittests_module()
    stage_dir = tmp_path / STAGE
    stage_dir.mkdir()
    case_fn = "unittest-foo-test_bar.py-0123456789abcdef"
    output_xml = stage_dir / f"results-sub-unittests-{case_fn}.xml"
    unfinished = stage_dir / f"unfinished-sub-unittests-{case_fn}.txt"
    nodeid = f"{STAGE}/unittest/foo/test_bar.py::TestSuite::test_x[1]"

    # Restored parallel report contains a passing sibling and the earlier failure of test_x[1].
    _write_junit_xml(
        output_xml,
        [
            (f"{STAGE}.unittest.foo.test_bar.TestSuite", "test_ok", "pass"),
            (f"{STAGE}.unittest.foo.test_bar.TestSuite", "test_x[1]", "fail"),
        ],
    )
    unfinished.write_text(nodeid + "\n", encoding="utf-8")

    # Dropping the in-flight retry test keeps test_ok and prevents stale failure resolution.
    mod._drop_unfinished_testcases(str(output_xml), str(unfinished), f"{STAGE}/unittest")
    suite = ET.parse(output_xml).getroot().find("testsuite")
    assert suite is not None
    assert [tc.get("name") for tc in suite.findall("testcase")] == ["test_ok"]
    assert suite.get("tests") == "1"
    assert suite.get("failures") == "0"

    assert timeout_snapshot.end_step(str(stage_dir), "regular-run") is True
    remaining = timeout_snapshot.finalize(str(stage_dir), STAGE)
    assert remaining == [nodeid]
    cases = _parsed_timeout_cases(stage_dir)
    assert len(cases) == 1
    assert cases[0].get("classname") == f"{STAGE}.unittest.foo.test_bar.TestSuite"
    assert cases[0].get("name") == "test_x[1]"


def test_nested_class_nodeid_parsing_and_resolution(tmp_path: Path) -> None:
    nodeid = f"{STAGE}/unittest/a/test_x.py::TestOuter::TestInner::test_case[p1]"
    classname, name, filename = generate_timeout_xml.parse_xml_classname_name_file_from_testname(
        nodeid, STAGE
    )
    assert classname == f"{STAGE}.unittest.a.test_x.TestOuter.TestInner"
    assert name == "test_case[p1]"
    assert filename == "unittest/a/test_x.py"

    # A passing rerun matching pytest LogXML's classname resolves the nested-class timeout.
    stage_dir = tmp_path / STAGE
    stage_dir.mkdir()
    case_fn = "unittest-a-test_x.py-abcdef0123456789"
    (stage_dir / f"unfinished-sub-unittests-{case_fn}.txt").write_text(
        nodeid + "\n", encoding="utf-8"
    )
    assert timeout_snapshot.end_step(str(stage_dir), "regular-run") is True
    _write_junit_xml(
        stage_dir / f"results-sub-unittests-{case_fn}.xml",
        [(classname, name, "pass")],
    )
    assert timeout_snapshot.finalize(str(stage_dir), STAGE) == []
    assert not (stage_dir / "results-timeout.xml").exists()


def test_finalize_without_snapshots_preserves_existing_results_timeout_xml(tmp_path: Path) -> None:
    stage_dir = tmp_path / STAGE
    stage_dir.mkdir()
    existing = stage_dir / "results-timeout.xml"
    content = (
        f'<testsuites><testsuite name="{STAGE}">'
        '<testcase classname="c" name="kept_case" unfinished_test="1"/>'
        "</testsuite></testsuites>"
    )
    existing.write_text(content, encoding="utf-8")

    assert timeout_snapshot.finalize(str(stage_dir), STAGE) == []
    assert existing.read_text(encoding="utf-8") == content


@pytest.mark.parametrize("source", ["not_provided", "missing", "empty", "complete", "unreadable"])
def test_authoritative_evidence_does_not_restore_an_earlier_timeout(
    tmp_path: Path, source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage_dir = tmp_path / STAGE
    stage_dir.mkdir()
    nodeid = f"{STAGE}/examples/test_a.py::test_a"
    (stage_dir / "unfinished_test.txt").write_text(nodeid + "\n")
    log = stage_dir / "rerun" / "regular" / "first_run_output.log"
    log.parent.mkdir(parents=True)
    log.write_text(_timeout_record(nodeid, 60.0))
    # A marker for another exact nodeid cannot classify this test as a timeout.
    unrelated = _timeout_record(nodeid + "[other]", 120.0)
    assert timeout_snapshot.timeout_evidence_from_lines(unrelated.splitlines(), [nodeid]) == {}
    evidence = tmp_path / "evidence.txt"
    if source == "empty":
        evidence.write_text("")
    elif source == "complete":
        attempt = json.dumps({"nodeid": nodeid, "attempt": 2})
        # Replayed evidence from attempt 1 must not override the later attempt.
        evidence.write_text(f"TRTLLM_PYTEST_ATTEMPT {attempt}\n" + _timeout_record(nodeid, 60.0))
    elif source == "unreadable":

        def guarded_open(path, *args, **kwargs):
            if path == str(evidence):
                raise PermissionError("evidence is unreadable")
            return open(path, *args, **kwargs)

        monkeypatch.setattr(timeout_snapshot, "open", guarded_open, raising=False)

    evidence_file = None if source == "not_provided" else str(evidence)
    assert timeout_snapshot.finalize(str(stage_dir), STAGE, evidence_file) == [nodeid]
    case = _parsed_timeout_cases(stage_dir)[0]
    authoritative = source in {"complete", "unreadable"}
    assert case.get("timeout") == ("0" if authoritative else "1")
    assert case.get("terminated_unexpectedly") == ("1" if authoritative else "0")


def test_partial_snapshot_corruption_preserves_previous_report(tmp_path: Path) -> None:
    stage_dir = tmp_path / STAGE
    snap_dir = stage_dir / "timeout_snapshots"
    snap_dir.mkdir(parents=True)
    lost = f"{STAGE}/examples/test_a.py::test_lost"
    readable = f"{STAGE}/examples/test_b.py::test_readable"
    corrupt = snap_dir / "regular-run.txt"
    corrupt.write_text(lost + "\n")
    (snap_dir / "isolated-run.txt").write_text(readable + "\n")
    assert set(timeout_snapshot.finalize(str(stage_dir), STAGE)) == {lost, readable}
    output = stage_dir / "results-timeout.xml"
    previous = {tc.get("name"): dict(tc.attrib) for tc in _parsed_timeout_cases(stage_dir)}

    corrupt.write_bytes(b"\xff")
    _write_junit_xml(
        stage_dir / "results.xml",
        [(f"{STAGE}.examples.test_b", "test_readable", "pass")],
    )
    assert timeout_snapshot.finalize(str(stage_dir), STAGE) == []
    assert {tc.get("name"): dict(tc.attrib) for tc in _parsed_timeout_cases(stage_dir)} == previous
    # A preserved timeout must not remove the completed ordinary result.
    completed = list(ET.parse(stage_dir / "results.xml").iter("testcase"))
    assert [(tc.get("classname"), tc.get("name")) for tc in completed] == [
        (f"{STAGE}.examples.test_b", "test_readable")
    ]
    assert completed[0].find("failure") is None
    assert completed[0].find("error") is None

    # Once every snapshot is readable, real results can remove the old report.
    corrupt.write_text(lost + "\n")
    _write_junit_xml(
        stage_dir / "results.xml",
        [
            (f"{STAGE}.examples.test_a", "test_lost", "pass"),
            (f"{STAGE}.examples.test_b", "test_readable", "pass"),
        ],
    )
    assert timeout_snapshot.finalize(str(stage_dir), STAGE) == []
    assert not output.exists()


def test_readable_timeouts_are_reported_despite_another_corrupted_snapshot(tmp_path: Path) -> None:
    stage_dir = tmp_path / STAGE
    snap_dir = stage_dir / "timeout_snapshots"
    snap_dir.mkdir(parents=True)
    nodeid = f"{STAGE}/examples/test_a.py::test_a"
    (snap_dir / "regular-run.txt").write_bytes(b"\xff")
    (snap_dir / "isolated-run.txt").write_text(nodeid + "\n")

    assert timeout_snapshot.finalize(str(stage_dir), STAGE) == [nodeid]
    assert _parsed_timeout_cases(stage_dir)[0].get("name") == "test_a"


def test_new_timeout_joins_preserved_records_from_a_corrupted_snapshot(tmp_path: Path) -> None:
    stage_dir = tmp_path / STAGE
    snap_dir = stage_dir / "timeout_snapshots"
    snap_dir.mkdir(parents=True)
    old = f"{STAGE}/examples/test_a.py::test_old"
    new = f"{STAGE}/examples/test_b.py::test_new"
    corrupt = snap_dir / "regular-run.txt"
    corrupt.write_text(old + "\n")
    evidence = tmp_path / "evidence.txt"
    evidence.write_text(_timeout_record(old, 60.0) + _timeout_record(new, 180.0))
    assert timeout_snapshot.finalize(str(stage_dir), STAGE, str(evidence)) == [old]
    old_record = dict(_parsed_timeout_cases(stage_dir)[0].attrib)

    corrupt.write_bytes(b"\xff")
    (snap_dir / "isolated-run.txt").write_text(new + "\n")
    for _ in range(2):
        assert timeout_snapshot.finalize(str(stage_dir), STAGE, str(evidence)) == [new]
        cases = _parsed_timeout_cases(stage_dir)
        assert len(cases) == 2
        by_name = {tc.get("name"): tc for tc in cases}
        assert dict(by_name["test_old"].attrib) == old_record
        assert by_name["test_new"].get("time") == "180.00"
        suite = ET.parse(stage_dir / "results-timeout.xml").find("testsuite")
        assert suite is not None
        assert {key: suite.get(key) for key in ("tests", "errors", "timeout", "time")} == {
            "tests": "2",
            "errors": "2",
            "timeout": "2",
            "time": "240.00",
        }

    corrupt.write_text(old + "\n")
    _write_junit_xml(stage_dir / "results.xml", [(f"{STAGE}.examples.test_b", "test_new", "pass")])
    assert timeout_snapshot.finalize(str(stage_dir), STAGE, str(evidence)) == [old]
    assert [_case.get("name") for _case in _parsed_timeout_cases(stage_dir)] == ["test_old"]


@pytest.mark.parametrize("report_error", [None, "OSError"])
def test_in_process_retry_crash_keeps_timeout_despite_earlier_failure(
    tmp_path: Path, report_error: str | None
) -> None:
    stage_dir = tmp_path / STAGE
    stage_dir.mkdir()
    xml = stage_dir / "rerun" / "regular" / "rerun_results_2.xml"
    nodeid = f"{STAGE}/unittest/foo/test_retry.py::test_retry"
    timeout_snapshot.begin_step(str(stage_dir), "regular-rerun")
    suite = tmp_path / "suite"
    suite.mkdir()
    test_file = suite / "unittest" / "foo" / "test_retry.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text(
        "import os\nfrom pathlib import Path\n"
        "def test_completed():\n"
        "    pass\n"
        "def test_retry():\n"
        "    state = Path(__file__).with_suffix('.started')\n"
        "    if state.exists():\n"
        "        os._exit(17)\n"
        "    state.touch()\n"
        "    raise AssertionError('first attempt')\n"
    )
    (suite / "conftest.py").write_text(
        "import pytest\n"
        "from periodic_junit import PeriodicJUnitXML\n"
        "class RetryReporter(PeriodicJUnitXML):\n"
        "    def pytest_runtest_logstart(self, nodeid, location):\n"
        "        self.starting_retry = nodeid in self._active_nodeids or nodeid in self.finished_nodeids\n"
        "        try:\n"
        "            super().pytest_runtest_logstart(nodeid, location)\n"
        "        finally:\n"
        "            self.starting_retry = False\n"
        "    def _generate_report(self, *args, **kwargs):\n"
        f"        error = {report_error!r}\n"
        "        if getattr(self, 'starting_retry', False) and error:\n"
        "            raise {'OSError': OSError, 'RuntimeError': RuntimeError}[error]('retry report failed')\n"
        "        return super()._generate_report(*args, **kwargs)\n"
        "def pytest_configure(config):\n"
        "    global reporter\n"
        "    reporter = RetryReporter(\n"
        f"        xmlpath={str(xml)!r}, batch_size=1, save_unfinished_test=True,\n"
        f"        unfinished_test_path={str(stage_dir / 'unfinished_test.txt')!r})\n"
        "    config.pluginmanager.register(reporter, 'periodic_junit')\n"
        "def pytest_collection_modifyitems(items):\n"
        "    for item in items:\n"
        f"        item._nodeid = {STAGE!r} + '/' + item.nodeid\n"
        "@pytest.hookimpl(hookwrapper=True)\n"
        "def pytest_runtest_logreport(report):\n"
        "    yield\n"
        "    if report.outcome == 'rerun':\n"
        "        reporter._active_nodeids.discard(report.nodeid)\n"
        "        reporter.finished_nodeids.add(report.nodeid)\n"
        "        reporter._completed_unfinished_tests.add(report.nodeid)\n"
        "        reporter._generate_report()\n"
    )
    env = {
        **os.environ,
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": os.pathsep.join(
            [
                str(_REPO_ROOT / "tests" / "integration" / "defs" / "utils"),
                str(_REPO_ROOT / "tests"),
                os.environ.get("PYTHONPATH", ""),
            ]
        ),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            "/dev/null",
            f"--rootdir={suite}",
            f"--confcutdir={suite}",
            "-p",
            "pytest_rerunfailures",
            "-p",
            "no:xdist",
            "--reruns=1",
            str(test_file),
        ],
        cwd=suite,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 17, result.stdout + result.stderr
    old_cases = list(ET.parse(xml).getroot().iter("testcase"))
    retry_cases = [tc for tc in old_cases if tc.get("name") == "test_retry"]
    assert any(tc.find("failure") is not None for tc in retry_cases)
    completed = [tc for tc in old_cases if tc.get("name") == "test_completed"]
    assert len(completed) == 1 and completed[0].get("unfinished_test") is None
    assert completed[0].find("failure") is None
    if report_error:
        assert "Error generating retry report: retry report failed" in result.stdout
    assert not list(xml.parent.glob("*.tmp"))
    assert nodeid in (stage_dir / "unfinished_test.txt").read_text().splitlines()
    assert timeout_snapshot.end_step(str(stage_dir), "regular-rerun")
    assert timeout_snapshot.finalize(str(stage_dir), STAGE) == [nodeid]
    assert retry_cases and all(tc.get("unfinished_test") == "1" for tc in retry_cases)

    from ci_test_runner.execution import RunOutcome
    from ci_test_runner.results import merge_results

    _write_junit_xml(stage_dir / "results.xml", [(f"{STAGE}.examples.test_ok", "test_ok", "pass")])
    iso_xml = stage_dir / "results_isolated_0.xml"
    _write_junit_xml(iso_xml, [(f"{STAGE}.examples.test_iso", "test_iso", "pass")])
    merge_results(
        str(stage_dir),
        STAGE,
        [RunOutcome(str(stage_dir / "results.xml"), [str(xml)]), RunOutcome(str(iso_xml))],
    )
    assert not iso_xml.exists()
    assert any(tc.find("failure") is not None for tc in ET.parse(xml).iter("testcase"))
    assert ET.parse(stage_dir / "rerun_results.xml").find(".//testcase/failure") is not None
    for _ in range(2):
        assert timeout_snapshot.finalize(str(stage_dir), STAGE) == [nodeid]

    cases = _result_cases(stage_dir)
    assert sorted(tc.get("name") for tc in cases) == [
        "test_completed",
        "test_iso",
        "test_ok",
        "test_retry",
    ]
    final = next(tc for tc in cases if tc.get("name") == "test_retry")
    assert final.find("failure") is None and final.find("error") is not None

    # The same reporter output must not resolve a snapshot of an inner unittest.
    case_fn = "unittest-foo-test_retry.py-test"
    sub_stage = tmp_path / "sub_stage"
    sub_stage.mkdir()
    (sub_stage / f"results-sub-unittests-{case_fn}.xml").write_bytes(xml.read_bytes())
    (sub_stage / f"unfinished-sub-unittests-{case_fn}.txt").write_text(nodeid + "\n")
    assert timeout_snapshot.end_step(str(sub_stage), "regular-rerun")
    assert timeout_snapshot.finalize(str(sub_stage), STAGE) == [nodeid]
    assert [
        tc.get("name")
        for tc in ET.parse(sub_stage / f"results-sub-unittests-{case_fn}.xml").iter("testcase")
    ] == ["test_completed"]


@pytest.mark.parametrize("rerun_tag", ["regular", "isolated"])
def test_rerun_without_xml_publishes_only_the_final_timeout(tmp_path: Path, rerun_tag: str) -> None:
    from ci_test_runner.execution import RunOutcome
    from ci_test_runner.results import merge_results

    stage_dir = tmp_path / STAGE
    stage_dir.mkdir()
    nodeid = f"{STAGE}/examples/test_retry.py::test_retry"
    original = (f"{STAGE}.examples.test_retry", "test_retry", "fail")
    sibling = (f"{STAGE}.examples.test_ok", "test_ok", "pass")
    regular_xml = stage_dir / "results.xml"
    if rerun_tag == "regular":
        _write_junit_xml(regular_xml, [original, sibling])
        outcomes = [RunOutcome(str(regular_xml), failed_after_rerun=True)]
    else:
        _write_junit_xml(regular_xml, [sibling])
        isolated_xml = stage_dir / "results_isolated_0.xml"
        _write_junit_xml(isolated_xml, [original])
        outcomes = [
            RunOutcome(str(regular_xml)),
            RunOutcome(str(isolated_xml), failed_after_rerun=True),
        ]

    # The new invocation stopped before publishing its first testcase.
    phase = timeout_snapshot.step_phase(rerun_tag, rerun=True)
    timeout_snapshot.begin_step(str(stage_dir), phase)
    (stage_dir / "unfinished_test.txt").write_text(nodeid + "\n")
    assert timeout_snapshot.end_step(str(stage_dir), phase)
    evidence = tmp_path / "evidence.txt"
    evidence.write_text(_timeout_record(nodeid, 180.0))
    assert not list((stage_dir / "rerun").glob("*/rerun_results_*.xml"))
    assert timeout_snapshot.finalize(str(stage_dir), STAGE, str(evidence), prune_results=False) == [
        nodeid
    ]

    merge_results(str(stage_dir), STAGE, outcomes)
    for _ in range(2):
        assert timeout_snapshot.finalize(str(stage_dir), STAGE, str(evidence)) == [nodeid]
    assert not list((stage_dir / "rerun").glob("*/rerun_results_*.xml"))
    # Exercise tar publication once; the isolated case checks the same final XML contract.
    cases = (
        _published_cases(tmp_path, evidence) if rerun_tag == "regular" else _result_cases(stage_dir)
    )
    assert sorted(tc.get("name") for tc in cases) == ["test_ok", "test_retry"]
    final = next(tc for tc in cases if tc.get("name") == "test_retry")
    assert final.find("failure") is None
    assert final.find("error[@message='pytest_timeout']") is not None
    assert final.get("timeout") == "1"
    assert final.get("time") == "180.00"
    ordinary_suite = ET.parse(regular_xml).find("testsuite")
    assert ordinary_suite is not None
    assert ordinary_suite.get("tests") == "1"
    assert ordinary_suite.get("failures") == "0"


def test_unfinished_result_is_kept_when_no_replacement_is_available(tmp_path: Path) -> None:
    xml = tmp_path / "results.xml"
    _write_junit_xml(xml, [(f"{STAGE}.examples.test_a", "test_a", "fail")])
    tree = ET.parse(xml)
    tc = tree.find(".//testcase")
    assert tc is not None
    tc.set("unfinished_test", "1")
    tree.write(xml)

    assert timeout_snapshot.finalize(str(tmp_path), STAGE) == []
    assert ET.parse(xml).find(".//testcase/failure") is not None


def test_corrupted_timeout_report_does_not_block_result_merging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import run_tests
    from ci_test_runner.execution import RunOutcome

    stage_dir = tmp_path / STAGE
    snap_dir = stage_dir / "timeout_snapshots"
    snap_dir.mkdir(parents=True)
    nodeid = f"{STAGE}/examples/test_hang.py::test_hang"
    damaged = snap_dir / "regular-run.txt"
    damaged.write_bytes(b"\xff")
    (snap_dir / "isolated-run.txt").write_text(nodeid + "\n")
    output = stage_dir / "results-timeout.xml"
    output.write_text("<testsuites>")
    regular = stage_dir / "results.xml"
    isolated = stage_dir / "results_isolated_0.xml"
    _write_junit_xml(regular, [(f"{STAGE}.examples.test_ok", "test_ok", "pass")])
    _write_junit_xml(isolated, [(f"{STAGE}.examples.test_iso", "test_iso", "pass")])
    monkeypatch.setattr(run_tests, "render_test_list", lambda *a, **kw: ("r", "i", 1, 1, False))
    monkeypatch.setattr(
        run_tests, "run_regular_tests", lambda *a, **kw: RunOutcome(str(regular), not_rerun=True)
    )
    monkeypatch.setattr(
        run_tests, "run_isolated_tests", lambda *a, **kw: [RunOutcome(str(isolated))]
    )
    rc = run_tests.main(
        [
            "--test-db-list",
            str(tmp_path / "tests.txt"),
            "--pytest-base-cmd",
            "pytest",
            "--stage-name",
            STAGE,
            "--output-dir",
            str(stage_dir),
        ]
    )

    assert rc == run_tests.EXIT_TESTS_NOT_RERUN
    assert not isolated.exists()
    assert {tc.get("name") for tc in ET.parse(regular).iter("testcase")} == {"test_ok", "test_iso"}
    assert output.read_text() == "<testsuites>"
    assert damaged.read_bytes() == b"\xff"
    assert (snap_dir / "isolated-run.txt").read_text() == nodeid + "\n"
    assert not list(stage_dir.glob("tmp*"))
    assert "WARNING: cannot update" in capsys.readouterr().out
    # A later retry can recover the report once every snapshot can be read.
    damaged.write_text("")
    assert timeout_snapshot.finalize(str(stage_dir), STAGE) == [nodeid]
    assert _parsed_timeout_cases(stage_dir)[0].get("name") == "test_hang"


def test_temporary_reports_are_not_rewritten_by_progress_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nodeid = f"{STAGE}/examples/test_hang.py::test_hang"
    snap_dir = tmp_path / "timeout_snapshots"
    snap_dir.mkdir()
    (snap_dir / "regular-rerun.txt").write_text(nodeid + "\n")
    ordinary = tmp_path / "results.xml"
    _write_junit_xml(ordinary, [(f"{STAGE}.examples.test_hang", "test_hang", "fail")])
    replace = os.replace
    observed = []

    def snapshot_before_replace(src, dst):
        source = Path(src)
        inode = source.stat().st_ino
        subprocess.run(
            [
                "find",
                str(tmp_path),
                "-name",
                "*.xml",
                "-exec",
                "sed",
                "-i",
                's|testsuite name="pytest"|testsuite name="stage"|g',
                "{}",
                "+",
            ],
            check=True,
            timeout=10,
        )
        assert source.stat().st_ino == inode
        observed.append(Path(dst).name)
        replace(src, dst)

    monkeypatch.setattr(timeout_snapshot.os, "replace", snapshot_before_replace)
    output = tmp_path / "results-timeout.xml"
    timeout_snapshot.write_timeout_results(STAGE, [nodeid], str(output))
    timeout_snapshot.prune_unfinished_results(str(tmp_path), STAGE)

    assert observed == ["results-timeout.xml", "results.xml"]
    assert _parsed_timeout_cases(tmp_path)[0].get("name") == "test_hang"
    assert not list(ET.parse(ordinary).iter("testcase"))
    assert not list(tmp_path.glob("tmp*"))


@pytest.mark.parametrize("failure", ["read", "write"])
def test_failed_live_snapshot_preserves_old_report_with_resolved_saved_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    stage_dir = tmp_path / STAGE
    snapshots = stage_dir / "timeout_snapshots"
    snapshots.mkdir(parents=True)
    old = f"{STAGE}/examples/test_a.py::test_old"
    resolved = f"{STAGE}/examples/test_a.py::test_resolved"
    fresh = f"{STAGE}/examples/test_a.py::test_fresh"
    saved = snapshots / "regular-run.txt"
    saved.write_text(old + "\n")
    assert timeout_snapshot.finalize(str(stage_dir), STAGE) == [old]
    old_record = dict(_parsed_timeout_cases(stage_dir)[0].attrib)

    saved.write_text(resolved + "\n")
    _write_junit_xml(
        stage_dir / "results.xml",
        [(f"{STAGE}.examples.test_a", "test_resolved", "pass")],
    )
    timeout_snapshot.begin_step(str(stage_dir), "regular-rerun")
    live = stage_dir / "unfinished_test.txt"
    live.write_bytes(b"\xff" if failure == "read" else (old + "\n").encode())
    merge = timeout_snapshot._merge_nodeids

    def fail_live_write(path, nodeids):
        if Path(path).name == "regular-rerun.txt":
            raise OSError("snapshot write failed")
        return merge(path, nodeids)

    with monkeypatch.context() as patch:
        if failure == "write":
            patch.setattr(timeout_snapshot, "_merge_nodeids", fail_live_write)
        # No unresolved saved nodeids must not delete an unconfirmed old report.
        assert timeout_snapshot.finalize(str(stage_dir), STAGE) == []
        assert [dict(case.attrib) for case in _parsed_timeout_cases(stage_dir)] == [old_record]
        (snapshots / "isolated-run.txt").write_text(fresh + "\n")
        assert timeout_snapshot.finalize(str(stage_dir), STAGE) == [fresh]
        cases = _parsed_timeout_cases(stage_dir)
        assert len(cases) == 2
        assert {case.get("name") for case in cases} == {"test_old", "test_fresh"}
        assert (
            dict(next(case for case in cases if case.get("name") == "test_old").attrib)
            == old_record
        )

    live.write_text("")
    assert timeout_snapshot.finalize(str(stage_dir), STAGE) == [fresh]
    assert [case.get("name") for case in _parsed_timeout_cases(stage_dir)] == ["test_fresh"]


@pytest.mark.parametrize("phase_changes", [1, 3])
def test_slurm_phase_transition_does_not_hide_rerun_timeout(
    tmp_path: Path, phase_changes: int
) -> None:
    stage_dir = tmp_path / STAGE
    stage_dir.mkdir()
    remote = tmp_path / "remote"
    remote.mkdir()
    nodeid = f"{STAGE}/examples/test_a.py::test_retry"
    (remote / "current_phase.txt").write_text("regular-run\n")
    (remote / "unfinished_test.txt").write_text(nodeid + "\n")
    _write_junit_xml(
        stage_dir / "results.xml",
        [(f"{STAGE}.examples.test_a", "test_retry", "fail")],
    )
    # Execute the pipeline's shell block with local copies instead of SSH.
    pipeline = (_REPO_ROOT / "jenkins" / "L0_Test.groovy").read_text()
    helper = pipeline.split("                            _scp_retry_if_present() {", 1)[1]
    helper = "_scp_retry_if_present() {" + helper.split("${scpCollectionCmd}", 1)[0]
    state = pipeline.split(
        "                            # Fetch timeout state before results XMLs", 1
    )[1]
    state = (
        "# Fetch timeout state before results XMLs" + state.split("rm -f '${finalXmlMarker}'", 1)[0]
    )
    script = helper + state
    substitutions = {
        "WORKSPACE": str(tmp_path),
        "stageName": STAGE,
        "scpCurrentPhaseCmd": "copy_phase",
        "scpUnfinishedCmd": "copy_unfinished",
        "scpSubUnfinishedCmd": ":",
        "scpTimeoutSnapshotsCmd": ":",
    }
    for key, value in substitutions.items():
        script = script.replace("${" + key + "}", value)
    script = script.replace(r"\$", "$")
    assert "${scp" not in script
    # Change phase after each unfinished copy for the requested number of attempts.
    preamble = f"""
        copies=0
        copy_phase() {{
            echo phase >> phase_copies.txt
            cp remote/current_phase.txt '{STAGE}/current_phase.txt'
        }}
        copy_unfinished() {{
            cp remote/unfinished_test.txt '{STAGE}/unfinished_test.txt'
            copies=$((copies + 1))
            if [ "$copies" -le {phase_changes} ]; then
                case "$copies" in
                    1) echo regular-rerun ;;
                    2) echo isolated-run ;;
                    3) echo isolated-rerun ;;
                esac > remote/current_phase.txt
            fi
        }}
    """
    result = subprocess.run(
        ["bash", "-c", preamble + script], cwd=tmp_path, text=True, capture_output=True, timeout=10
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert len((tmp_path / "phase_copies.txt").read_text().splitlines()) == (
        4 if phase_changes == 1 else 6
    )
    marker = stage_dir / "current_phase.txt"
    if phase_changes == 1:
        # Use the real rerun phase so the earlier failure cannot resolve this nodeid.
        assert marker.read_text().strip() == "regular-rerun"
    else:
        assert not marker.exists()
        assert "using final phase" in result.stdout
    assert timeout_snapshot.finalize(str(stage_dir), STAGE) == [nodeid]
    cases = _result_cases(stage_dir)
    assert len(cases) == 1
    assert cases[0].get("name") == "test_retry"
    assert cases[0].get("terminated_unexpectedly") == "1"
    assert cases[0].find("failure") is None
