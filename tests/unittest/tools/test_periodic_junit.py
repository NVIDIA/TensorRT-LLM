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
"""CPU-only tests for PeriodicJUnitXML reporting and hang tracebacks.

These exercise the pure-Python wiring only, including timeout resolution and the watchdog
that writes output-dir/hang_traceback.txt with stderr as a fallback.

The module under test lives in the integration-test helper package, which is not
importable as a package here (its ``__init__`` pulls in torch), so it is imported
by directory the same way ``test_test_to_stage_mapping.py`` imports from
``scripts/``.
"""

import copy
import faulthandler
import os
import sys
import time
import xml.etree.ElementTree as ET
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest
from _pytest.junitxml import LogXML
from _pytest.reports import TestReport as PytestReport

__extra_import_path__ = ["~/tests/integration/defs/utils"]
from periodic_junit import PeriodicJUnitXML

pytestmark = pytest.mark.cpu_only


# Bounds a stalled CI worker, not the expected latency: every wait below polls
# for a condition that normally becomes true in milliseconds.
_POLL_TIMEOUT = 20.0
_POLL_INTERVAL = 0.02


def _wait_until(predicate: Callable[[], bool], timeout: float = _POLL_TIMEOUT) -> bool:
    """Poll ``predicate`` until it is truthy or ``timeout`` elapses."""
    deadline = time.monotonic() + timeout
    while True:
        result = predicate()
        if result or time.monotonic() >= deadline:
            return bool(result)
        time.sleep(_POLL_INTERVAL)


def _read(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8") as handle:
        return handle.read()


class _Marker:
    def __init__(
        self, args: tuple[object, ...] = (), kwargs: dict[str, object] | None = None
    ) -> None:
        self.args = args
        self.kwargs = kwargs or {}


class _Config:
    def __init__(self, timeout: float | None = None) -> None:
        self._timeout = timeout

    def getoption(self, name: str, default: object | None = None) -> object | None:
        return self._timeout if name == "timeout" else default


class _Item:
    def __init__(
        self,
        nodeid: str = "pkg/test_x.py::test_y",
        timeout_opt: float | None = None,
        marker: _Marker | None = None,
    ) -> None:
        self.nodeid = nodeid
        self.config = _Config(timeout_opt)
        self._marker = marker

    def get_closest_marker(self, name: str) -> _Marker | None:
        return self._marker if name == "timeout" else None


class _Report:
    """Minimal stand-in for a pytest TestReport."""

    def __init__(self, when: str, nodeid: str = "pkg/test_x.py::test_y") -> None:
        self.when = when
        self.nodeid = nodeid


def _close(reporter: PeriodicJUnitXML) -> None:
    """Stop the watchdog and close the sidecar file."""
    # Timer.cancel() only stops a callback that has not started yet, so capture the
    # timer before _cancel_hang_timer() drops the reference and join it -- otherwise
    # an in-flight dump_hang() would write into the file closed below.
    timer = reporter._hang_timer
    reporter._cancel_hang_timer()
    if timer is not None:
        timer.join(_POLL_TIMEOUT)
    if reporter._hang_file is not None:
        reporter._hang_file.close()
        reporter._hang_file = None


ReporterFactory = Callable[..., PeriodicJUnitXML]


@pytest.fixture(autouse=True)
def _no_signal_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep _setup_hang_dump() from installing process-wide signal handlers.

    These tests only need the sidecar file. Real SIGINT/SIGTERM handlers would
    outlive the test that installed them and point at a file closed on teardown.
    """
    monkeypatch.setattr(faulthandler, "register", lambda *args, **kwargs: None)


@pytest.fixture
def make_reporter(tmp_path: Path, request: pytest.FixtureRequest) -> ReporterFactory:
    """Build a reporter whose watchdog and sidecar file are cleaned up."""

    def _make(dump_hang_traceback: bool = True, **kwargs: float) -> PeriodicJUnitXML:
        reporter = PeriodicJUnitXML(
            xmlpath=os.path.join(str(tmp_path), "results.xml"),
            dump_hang_traceback=dump_hang_traceback,
            **kwargs,
        )
        if dump_hang_traceback:
            reporter._setup_hang_dump()
            request.addfinalizer(lambda: _close(reporter))
        return reporter

    return _make


def test_effective_timeout_resolution(make_reporter: ReporterFactory) -> None:
    reporter = make_reporter()
    # positional marker, keyword marker, and the global --timeout all resolve.
    assert reporter._effective_timeout(_Item(marker=_Marker(args=(90,)))) == 90.0
    assert reporter._effective_timeout(_Item(marker=_Marker(kwargs={"timeout": 45}))) == 45.0
    assert reporter._effective_timeout(_Item(timeout_opt=120)) == 120.0
    # no marker and no --timeout -> no watchdog.
    assert reporter._effective_timeout(_Item()) is None


def test_hang_dumps_traceback(
    make_reporter: ReporterFactory, capfd: pytest.CaptureFixture[str]
) -> None:
    reporter = make_reporter(hang_dump_fraction=0.1)
    # timeout 2s * 0.1 -> dump after ~0.2s.
    reporter.pytest_runtest_setup(_Item(timeout_opt=2.0))
    timer = reporter._hang_timer
    assert timer is not None
    timer.join(_POLL_TIMEOUT)
    assert not timer.is_alive()

    content = _read(reporter._hang_traceback_path())
    assert "hang watchdog fired for pkg/test_x.py::test_y" in content
    assert "dump_hang" in content
    assert "test_hang_dumps_traceback" in content
    assert "hang watchdog fired" not in capfd.readouterr().err


def test_hang_watchdog_arms_when_sidecar_cannot_open(
    tmp_path: Path, request: pytest.FixtureRequest, capfd: pytest.CaptureFixture[str]
) -> None:
    # A regular file where the output directory should be makes opening the
    # sidecar fail; the watchdog must still arm and dump to stderr.
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    reporter = PeriodicJUnitXML(
        xmlpath=str(blocker / "results.xml"),
        dump_hang_traceback=True,
        hang_dump_fraction=0.1,
    )
    reporter._setup_hang_dump()
    request.addfinalizer(lambda: _close(reporter))
    assert reporter._hang_file is None

    reporter.pytest_runtest_setup(_Item(timeout_opt=2.0))
    timer = reporter._hang_timer
    assert timer is not None
    timer.join(_POLL_TIMEOUT)
    assert not timer.is_alive()
    stderr = capfd.readouterr().err
    assert "hang watchdog fired for pkg/test_x.py::test_y" in stderr
    assert "test_hang_watchdog_arms_when_sidecar_cannot_open" in stderr


def test_hang_dump_to_stderr_without_fileno(
    make_reporter: ReporterFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    reporter = make_reporter(hang_dump_fraction=0.1)
    assert reporter._hang_file is not None
    reporter._hang_file.close()

    # Use a stream without fileno support alongside the suite's autouse capfd fixture.
    stderr_stream = StringIO()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", stderr_stream)
        reporter.pytest_runtest_setup(_Item(timeout_opt=2.0))
        timer = reporter._hang_timer
        assert timer is not None
        timer.join(_POLL_TIMEOUT)
        assert not timer.is_alive()

    stderr = stderr_stream.getvalue()
    assert "hang watchdog fired for pkg/test_x.py::test_y" in stderr
    # The test thread is distinct from the watchdog running the no-fileno fallback.
    assert "test_hang_dump_to_stderr_without_fileno" in stderr
    assert 'File "' in stderr


def test_hang_dump_reaches_stderr_when_sidecar_fails(
    make_reporter: ReporterFactory, capfd: pytest.CaptureFixture[str]
) -> None:
    reporter = make_reporter()
    assert reporter._hang_file is not None
    reporter._hang_file.close()
    reporter.dump_hang("pkg/test_x.py::test_y")
    stderr = capfd.readouterr().err
    assert "hang watchdog fired for pkg/test_x.py::test_y" in stderr
    assert "dump_hang" in stderr
    assert 'File "' in stderr


def test_subsecond_timeout_arms_before_the_kill(make_reporter: ReporterFactory) -> None:
    # pytest-timeout accepts fractional seconds, so the delay must not be floored
    # at 1s -- that would arm the watchdog only after such a test was killed.
    # Asserting on the armed interval keeps this independent of worker load.
    reporter = make_reporter(hang_dump_fraction=0.5)
    reporter.pytest_runtest_setup(_Item(timeout_opt=0.5))
    assert reporter._hang_timer.interval == pytest.approx(0.25)
    assert reporter._hang_timer.interval < 0.5
    assert _wait_until(lambda: "hang watchdog fired" in _read(reporter._hang_traceback_path()))


def test_completed_test_is_not_dumped(make_reporter: ReporterFactory) -> None:
    # The teardown report arrives after every fixture finalizer, so it must disarm
    # the watchdog; nothing may be dumped for an item that already finished. The
    # timeout is far longer than this test body, so the timer cannot fire while the
    # reports are fed in even on a heavily loaded worker.
    reporter = make_reporter(hang_dump_fraction=0.5)
    reporter.pytest_runtest_setup(_Item(timeout_opt=600.0))
    timer = reporter._hang_timer
    assert timer is not None

    for when in ("setup", "call"):
        reporter.pytest_runtest_logreport(_Report(when))
        assert reporter._hang_timer is timer  # armed through setup, call, teardown

    reporter.pytest_runtest_logreport(_Report("teardown"))
    assert reporter._hang_timer is None
    # cancel() is what actually prevents the dump, so assert the timer thread died
    # rather than waiting out the (deliberately long) interval.
    assert _wait_until(lambda: not timer.is_alive())
    assert os.path.getsize(reporter._hang_traceback_path()) == 0


def test_no_watchdog_without_timeout(make_reporter: ReporterFactory) -> None:
    reporter = make_reporter()
    reporter.pytest_runtest_setup(_Item())  # no timeout -> nothing armed
    assert reporter._hang_timer is None


def test_hang_traceback_off_by_default(make_reporter: ReporterFactory) -> None:
    # --periodic-hang-traceback defaults to False; the reporter must then arm no
    # watchdog and leave no sidecar file behind.
    reporter = make_reporter(dump_hang_traceback=False)
    assert reporter.dump_hang_traceback is False
    reporter.pytest_runtest_setup(_Item(timeout_opt=1.0))
    assert reporter._hang_timer is None
    assert reporter._hang_file is None
    assert not os.path.exists(reporter._hang_traceback_path())


@pytest.mark.parametrize("scenario", ["interleaved", "double_failure", "rerun", "skipped"])
def test_periodic_snapshots_match_pytest_junit(tmp_path: Path, scenario: str) -> None:
    reporter = PeriodicJUnitXML(str(tmp_path / "results.xml"), batch_size=1)
    reporter.config = SimpleNamespace()
    reference = LogXML(str(tmp_path / "reference.xml"), None, "pytest", "out-err")

    def report(case: str, phase: str, outcome: str = "passed") -> PytestReport:
        longrepr = None
        if outcome in {"failed", "rerun"}:
            longrepr = "failure <details> & context"
        elif outcome == "skipped":
            longrepr = ("test_sample.py", 1, "Skipped: unavailable <device> & runtime")
        result = PytestReport(
            nodeid=f"test_sample.py::test_{case}[<value>&]",
            location=("test_sample.py", 1, f"test_{case}"),
            keywords={},
            outcome=outcome,
            longrepr=longrepr,
            when=phase,
            duration=0.125,
            sections=[("Captured stdout call", f"{case}: {phase} <output> & text")],
            user_properties=[("property <name>", "property & value")],
        )
        result.node = case
        return result

    if scenario == "interleaved":
        reports = [
            report("slow", "setup"),
            report("fast", "setup"),
            report("slow", "call"),
            report("fast", "call"),
            report("fast", "teardown"),
            report("slow", "teardown"),
        ]
    elif scenario == "double_failure":
        reports = [
            report("broken", "setup"),
            report("broken", "call", "failed"),
            report("broken", "teardown", "failed"),
        ]
    elif scenario == "rerun":
        reports = [
            report("retry", "setup"),
            report("retry", "call", "rerun"),
            report("retry", "teardown"),
            report("retry", "setup"),
            report("retry", "call"),
            report("retry", "teardown"),
        ]
    else:
        reports = [report("skip", "setup", "skipped"), report("skip", "teardown")]

    def assert_snapshot() -> None:
        suite = ET.parse(reporter.xmlpath).find("testsuite")
        assert suite is not None
        assert [ET.tostring(case) for case in suite] == [
            ET.tostring(case.to_xml()) for case in reference.node_reporters_ordered
        ]
        assert {key: suite.get(key) for key in ("errors", "failures", "skipped", "tests")} == {
            "errors": str(reference.stats["error"]),
            "failures": str(reference.stats["failure"]),
            "skipped": str(reference.stats["skipped"]),
            "tests": str(sum(reference.stats.values()) - reference.cnt_double_fail_tests),
        }

    for current in reports:
        reference_report = copy.copy(current)
        if reference_report.outcome == "rerun":
            reference_report.outcome = "failed"
        reference.pytest_runtest_logreport(reference_report)
        reporter.pytest_runtest_logreport(current)
        reporter._generate_report()
        assert_snapshot()

    reporter.pytest_sessionfinish()
    assert_snapshot()


@pytest.fixture
def unfinished_reporter(
    make_reporter: ReporterFactory, request: pytest.FixtureRequest
) -> PeriodicJUnitXML:
    reporter = make_reporter(dump_hang_traceback=False, save_unfinished_test=True)
    # Use pytest's real XML reporter without installing process signal handlers.
    reporter.config = request.config
    return reporter


def _complete_test(reporter: PeriodicJUnitXML, nodeid: str) -> None:
    for when in ("setup", "call", "teardown"):
        reporter.pytest_runtest_logreport(
            PytestReport(
                nodeid=nodeid,
                location=("test_example.py", 0, "test_example"),
                keywords={},
                outcome="passed",
                longrepr=None,
                when=when,
                sections=[],
                duration=0.01,
            )
        )


def test_logstart_records_test_before_reports(
    unfinished_reporter: PeriodicJUnitXML, tmp_path: Path
) -> None:
    reporter = unfinished_reporter
    reporter.pytest_runtest_logstart("test_example.py::test_setup", None)

    assert (tmp_path / "unfinished_test.txt").read_text() == "test_example.py::test_setup\n"
    assert reporter.pending_reports == []
    assert not Path(reporter.xmlpath).exists()


def test_logstart_keeps_records_from_other_processes(
    unfinished_reporter: PeriodicJUnitXML, tmp_path: Path
) -> None:
    reporter = unfinished_reporter
    unfinished = tmp_path / "unfinished_test.txt"
    # The outer pytest records the wrapper test before starting the inner run.
    unfinished.write_text("test_unittests.py::test_unittests_v2[unittest/x]\n")

    reporter.pytest_runtest_logstart("test_example.py::test_inner", None)

    assert unfinished.read_text().splitlines() == [
        "test_unittests.py::test_unittests_v2[unittest/x]",
        "test_example.py::test_inner",
    ]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["unfinished_test.txt"]


def test_logstart_creates_missing_unfinished_file_and_directory(
    make_reporter: ReporterFactory, tmp_path: Path
) -> None:
    unfinished = tmp_path / "nested" / "unfinished_test.txt"
    reporter = make_reporter(
        dump_hang_traceback=False,
        save_unfinished_test=True,
        unfinished_test_path=str(unfinished),
    )

    reporter.pytest_runtest_logstart("test_example.py::test_first", None)

    assert unfinished.read_text() == "test_example.py::test_first\n"


def test_logstart_records_after_invalid_utf8(
    unfinished_reporter: PeriodicJUnitXML, tmp_path: Path
) -> None:
    reporter = unfinished_reporter
    unfinished = tmp_path / "unfinished_test.txt"
    damaged = b"test_example.py::test_other\n\xe4\xb8"
    unfinished.write_bytes(damaged)

    reporter.pytest_runtest_logstart("test_example.py::test_next", None)

    assert unfinished.read_bytes() == damaged + b"test_example.py::test_next\n"


def test_logstart_write_failure_warns_and_keeps_file(
    unfinished_reporter: PeriodicJUnitXML,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture,
) -> None:
    reporter = unfinished_reporter
    unfinished = tmp_path / "unfinished_test.txt"
    unfinished.write_text("test_example.py::test_other\n")

    def fail_replace(src: str, dst: str) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail_replace)
    reporter.pytest_runtest_logstart("test_example.py::test_next", None)

    assert unfinished.read_text() == "test_example.py::test_other\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["unfinished_test.txt"]
    assert "Error writing unfinished test test_example.py::test_next" in capfd.readouterr().out


def test_publication_clears_completed_but_preserves_active(
    unfinished_reporter: PeriodicJUnitXML, tmp_path: Path
) -> None:
    reporter = unfinished_reporter
    completed = "test_example.py::test_completed"
    active = "test_example.py::test_active"
    reporter.pytest_runtest_logstart(completed, None)
    _complete_test(reporter, completed)
    reporter.pytest_runtest_logstart(active, None)
    unfinished = tmp_path / "unfinished_test.txt"
    assert unfinished.read_text().splitlines() == [completed, active]

    reporter._generate_report()

    assert unfinished.read_text().splitlines() == [active]
    assert ET.parse(reporter.xmlpath).find(".//testcase") is not None
    assert not reporter._completed_unfinished_tests


def test_failed_xml_publication_retains_unfinished_test(
    unfinished_reporter: PeriodicJUnitXML, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reporter = unfinished_reporter
    nodeid = "test_example.py::test_completed"
    reporter.pytest_runtest_logstart(nodeid, None)
    _complete_test(reporter, nodeid)

    def fail_replace(src: str, dst: str) -> None:
        raise OSError("publication failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="publication failed"):
            reporter._generate_report()

    assert (tmp_path / "unfinished_test.txt").read_text().splitlines() == [nodeid]
    assert reporter._completed_unfinished_tests == {nodeid}
    assert not Path(reporter.xmlpath).exists()
    reporter._generate_report()
    assert (tmp_path / "unfinished_test.txt").read_text() == ""


def test_failed_cleanup_retries_after_successful_publication(
    unfinished_reporter: PeriodicJUnitXML, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reporter = unfinished_reporter
    nodeid = "test_example.py::test_completed"
    reporter.pytest_runtest_logstart(nodeid, None)
    _complete_test(reporter, nodeid)
    unfinished = tmp_path / "unfinished_test.txt"
    replace = os.replace

    def fail_cleanup(src: str, dst: str) -> None:
        if Path(dst) == unfinished:
            raise OSError("cleanup failed")
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_cleanup)
        reporter._generate_report()

    assert ET.parse(reporter.xmlpath).find(".//testcase") is not None
    assert unfinished.read_text().splitlines() == [nodeid]
    assert reporter._completed_unfinished_tests == {nodeid}
    assert not Path(str(unfinished) + ".tmp").exists()
    reporter._generate_report()
    assert unfinished.read_text() == ""
    assert not reporter._completed_unfinished_tests


def test_invalid_utf8_cleanup_keeps_published_xml(
    unfinished_reporter: PeriodicJUnitXML, tmp_path: Path, capfd: pytest.CaptureFixture
) -> None:
    reporter = unfinished_reporter
    nodeid = "test_example.py::test_completed"
    reporter.pytest_runtest_logstart(nodeid, None)
    _complete_test(reporter, nodeid)
    unfinished = tmp_path / "unfinished_test.txt"
    damaged = unfinished.read_bytes() + b"\xe4\xb8"
    unfinished.write_bytes(damaged)

    reporter._generate_report()

    assert ET.parse(reporter.xmlpath).find(".//testcase") is not None
    assert unfinished.read_bytes() == damaged
    assert reporter._completed_unfinished_tests == {nodeid}
    output = capfd.readouterr().out
    assert "Error clearing saved tests" in output
    assert "Error in report generation" not in output


def test_restarted_nodeid_stays_tracked_until_second_publication(
    unfinished_reporter: PeriodicJUnitXML, tmp_path: Path
) -> None:
    reporter = unfinished_reporter
    nodeid = "test_example.py::test_retry"
    reporter.pytest_runtest_logstart(nodeid, None)
    _complete_test(reporter, nodeid)
    reporter.pytest_runtest_logstart(nodeid, None)

    reporter._generate_report()

    unfinished = tmp_path / "unfinished_test.txt"
    assert nodeid in unfinished.read_text().splitlines()
    _complete_test(reporter, nodeid)
    reporter._generate_report()
    assert unfinished.read_text() == ""
