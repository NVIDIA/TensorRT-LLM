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

These exercise periodic XML reporting, timeout resolution, fork isolation, and the
watchdog that writes ``<xml-stem>.hang_traceback[.<workerid>].txt`` with stderr as
a fallback.

The module under test lives in the integration-test helper package, which is not
importable as a package here (its ``__init__`` pulls in torch), so it is imported
by directory the same way ``test_test_to_stage_mapping.py`` imports from
``scripts/``.
"""

import ctypes
import faulthandler
import json
import os
import runpy
import signal
import subprocess
import sys
import tarfile
import threading
import time
import xml.etree.ElementTree as ET
from io import StringIO
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from typing import Callable

import pytest
from _pytest.reports import TestReport

__extra_import_path__ = ["~/tests/integration/defs/utils"]
import periodic_junit
from periodic_junit import PeriodicJUnitXML, _PytestTimeoutEvidencePlugin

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
            TestReport(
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


@pytest.mark.parametrize(
    "scenario,batch_size,expected_attempts,expected_publications",
    [
        ("ordinary", 1, 1, 1),
        ("unit-entry", 1, 2, 2),
        ("unit-entry-failure", 1, 2, 2),
        ("builtin-finish-error", 1, 1, 1),
        ("outer-finish-error", 1, 1, 1),
        pytest.param(
            "finish-signal",
            1,
            1,
            1,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="requires SIGTERM"),
        ),
        pytest.param(
            "completion-signal",
            1,
            3,
            3,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="requires SIGTERM"),
        ),
        ("ordinary", 10, 1, 1),
        ("retry", 10, 2, 1),
        ("late", 10, 2, 2),
        pytest.param(
            "interrupt",
            1,
            1,
            1,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="requires SIGTERM"),
        ),
        pytest.param(
            "checkpoint",
            1,
            2,
            2,
            marks=pytest.mark.skipif(
                sys.platform != "linux", reason="requires Linux snapshot tools"
            ),
        ),
        pytest.param(
            "staging",
            1,
            1,
            1,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="requires SIGTERM"),
        ),
    ],
    ids=[
        "batch-flushed",
        "completed-unit-entry-metadata",
        "failed-unit-entry-metadata",
        "builtin-junit-finish-error",
        "outer-finish-wrapper-error",
        "signal-during-finish-metadata",
        "signal-during-completion-publication",
        "pending-at-finish",
        "failed-publication",
        "finish-hook-report",
        "interrupted-periodic-write",
        "checkpoint-during-write",
        "signal-during-staging-file-creation",
    ],
)
def test_sessionfinish_only_publishes_changed_reports(
    tmp_path: Path,
    scenario: str,
    batch_size: int,
    expected_attempts: int,
    expected_publications: int,
) -> None:
    report_relative = "stage/results.xml" if scenario == "checkpoint" else "results.xml"
    failed_test = scenario in {
        "unit-entry-failure",
        "builtin-finish-error",
        "outer-finish-error",
        "finish-signal",
        "completion-signal",
    }
    unit_entry = scenario == "unit-entry" or failed_test
    (tmp_path / "conftest.py").write_text(
        "import json, os, signal, subprocess, time\n"
        "import xml.etree.ElementTree as ET\n"
        "from collections.abc import Iterator\n"
        "from contextlib import contextmanager\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "import pytest\n"
        "from _pytest.reports import TestReport\n"
        "import periodic_junit\n"
        "from periodic_junit import PeriodicJUnitXML\n"
        "replace = os.replace\n"
        "counts = {'attempts': 0, 'publications': 0}\n"
        "interrupted = False\n"
        "def interrupt_once():\n"
        "    global interrupted\n"
        "    if not interrupted:\n"
        "        interrupted = True\n"
        "        Path('interrupted-writer').touch()\n"
        "        os.kill(os.getpid(), signal.SIGTERM)\n"
        "@contextmanager\n"
        "def observed_open(*args, **kwargs):\n"
        "    with open(*args, **kwargs) as handle:\n"
        f"        if {scenario!r} == 'staging' and Path(args[0]).name == 'results.xml.tmp':\n"
        "            interrupt_once()\n"
        "        write = handle.write\n"
        "        def observed_write(text):\n"
        "            global interrupted\n"
        "            result = write(text)\n"
        "            if text.startswith('<testsuites>') and not interrupted:\n"
        f"                if {scenario!r} == 'interrupt':\n"
        "                    interrupt_once()\n"
        f"                elif {scenario!r} == 'checkpoint' and counts['publications'] == 1:\n"
        "                    interrupted = True\n"
        "                    environment = dict(os.environ, WORKSPACE=str(Path.cwd()),\n"
        "                        STAGE_NAME='stage', PROGRESS_TAR='checkpoint.tar.gz', LABEL='checkpoint',\n"
        "                        PROGRESS_HASH_FILE='', FINAL_SNAPSHOT='', TIMEOUT_XML_SCRIPT='',\n"
        "                        TIMEOUT_INPUT_FINAL='', POST_TAG='')\n"
        "                    subprocess.run(['bash', os.environ['PROGRESS_SNAPSHOT_SCRIPT']],\n"
        f"                        env=environment, check=True, capture_output=True, timeout={_POLL_TIMEOUT / 2})\n"
        "                    Path('snapshot-ran').touch()\n"
        "            return result\n"
        "        if Path(args[0]).name.startswith('results.xml'):\n"
        "            handle.write = observed_write\n"
        "        yield handle\n"
        "def observed_replace(source, destination):\n"
        "    is_xml = Path(destination).name == 'results.xml'\n"
        "    if is_xml:\n"
        "        counts['attempts'] += 1\n"
        f"        if {scenario!r} == 'retry' and counts['attempts'] == 1:\n"
        "            raise OSError('publication failed')\n"
        f"        if {scenario!r} == 'completion-signal':\n"
        "            completion = ET.parse(source).find(\n"
        "                \".//property[@name='pytest_session_complete']\")\n"
        "            if completion.get('value') == 'true':\n"
        "                interrupt_once()\n"
        "    replace(source, destination)\n"
        "    if is_xml:\n"
        "        counts['publications'] += 1\n"
        "class FinishFailure:\n"
        "    @pytest.hookimpl(wrapper=True, tryfirst=True)\n"
        "    def pytest_sessionfinish(self) -> Iterator[None]:\n"
        "        yield\n"
        "        completion = ET.parse('results.xml').find(\n"
        "            \".//property[@name='pytest_session_complete']\").get('value')\n"
        "        Path('outer-completion').write_text(completion)\n"
        "        raise RuntimeError('independent outer finish failure')\n"
        "def pytest_configure(config):\n"
        "    global reporter\n"
        "    os.replace = observed_replace\n"
        f"    reporter = PeriodicJUnitXML({report_relative!r}, batch_size={batch_size}, "
        "save_unfinished_test=True)\n"
        f"    if {scenario!r} in {{'interrupt', 'staging', 'checkpoint'}}:\n"
        "        periodic_junit.open = observed_open\n"
        f"    if {scenario!r} == 'interrupt':\n"
        "        periodic_junit.time = SimpleNamespace(\n"
        "            time=lambda: 10.001 if interrupted else 9.999, perf_counter=time.perf_counter)\n"
        "        reporter.suite_start_time = 0\n"
        "    config.pluginmanager.register(reporter, 'periodic-junit')\n"
        f"    if {scenario!r} == 'outer-finish-error':\n"
        "        config.pluginmanager.register(FinishFailure(), 'finish-failure')\n"
        "def pytest_sessionfinish(session):\n"
        f"    if {scenario!r} == 'finish-signal':\n"
        "        os.kill(os.getpid(), signal.SIGTERM)\n"
        f"    if {scenario!r} == 'late':\n"
        "        for phase in ('setup', 'call', 'teardown'):\n"
        "            report = TestReport(nodeid='late.py::test_late', "
        "location=('late.py', 0, 'test_late'), keywords={}, outcome='passed', "
        "longrepr=None, when=phase, sections=[], duration=0.01)\n"
        "            session.config.hook.pytest_runtest_logreport(report=report)\n"
        "def pytest_unconfigure(config):\n"
        "    Path('writes.json').write_text(json.dumps(counts))\n"
        "    os.replace = replace\n"
    )
    (tmp_path / "test_child.py").write_text(
        "def test_one():\n"
        + ("    assert False, 'ordinary item failure'\n" if failed_test else "    pass\n")
        + ("def test_two():\n    pass\n" if scenario == "checkpoint" else "")
    )
    environment = dict(
        _reporter_child_environment(),
        TRTLLM_UNITTEST_ENTRY=("unittest/tools/test_child.py" if unit_entry else ""),
        TRTLLM_UNITTEST_REPORT_ID="periodic-child",
        PROGRESS_SNAPSHOT_SCRIPT=str(
            Path(__file__).resolve().parents[3] / "jenkins/scripts/progress_snapshot.sh"
        ),
    )
    command = [sys.executable, "-m", "pytest", "-q", "test_child.py"]
    if scenario == "builtin-finish-error":
        (tmp_path / "builtin-junit").touch()
        command.append("--junitxml=builtin-junit/results.xml")
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=_POLL_TIMEOUT,
    )
    expected_status = (
        143
        if scenario in {"interrupt", "staging", "finish-signal", "completion-signal"}
        else int(failed_test)
    )
    assert result.returncode == expected_status, result.stdout + result.stderr
    report_path = tmp_path / report_relative
    report_tree = ET.parse(report_path)
    names = {case.get("name") for case in report_tree.iter("testcase")}
    expected_names = {"test_one"}
    if scenario == "late":
        expected_names.add("test_late")
    elif scenario == "checkpoint":
        expected_names.add("test_two")
    assert names == expected_names
    if unit_entry:
        properties = {
            entry.get("name"): entry.get("value")
            for entry in report_tree.findall(".//testsuite/properties/property")
        }
        assert properties == {
            "unittest_entry": "unittest/tools/test_child.py",
            "unittest_report_id": "periodic-child",
            "pytest_session_complete": (
                "true" if scenario in {"unit-entry", "unit-entry-failure"} else "false"
            ),
        }
        assert (report_tree.find(".//failure") is not None) == failed_test
    if scenario == "builtin-finish-error":
        assert "FileExistsError:" in result.stdout + result.stderr
        assert not (tmp_path / "builtin-junit/results.xml").exists()
    elif scenario == "outer-finish-error":
        assert "independent outer finish failure" in result.stdout + result.stderr
        assert (tmp_path / "outer-completion").read_text() == "false"
    assert json.loads((tmp_path / "writes.json").read_text()) == {
        "attempts": expected_attempts,
        "publications": expected_publications,
    }
    if scenario in {"interrupt", "staging", "completion-signal"}:
        assert (tmp_path / "interrupted-writer").exists()
    if scenario == "interrupt":
        assert report_tree.find("testsuite[@time='9.999']") is not None
    elif scenario == "checkpoint":
        assert (tmp_path / "snapshot-ran").exists()
        with tarfile.open(tmp_path / "checkpoint.tar.gz") as archive:
            snapshot_xml = archive.extractfile("stage/results.xml")
            assert snapshot_xml is not None
            assert {case.get("name") for case in ET.parse(snapshot_xml).iter("testcase")} == {
                "test_one"
            }
    assert not Path(str(report_path) + ".tmp").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX signal delivery")
@pytest.mark.parametrize(
    "signal_number,interruption_point,repeat_signal",
    [
        (signal.SIGINT, "test", None),
        (signal.SIGTERM, "test", None),
        (signal.SIGTERM, "caught", None),
        (signal.SIGTERM, "sessionstart", None),
        (signal.SIGTERM, "sessionfinish", None),
        (signal.SIGTERM, "teardown", None),
        (signal.SIGTERM, "teardown-failure", None),
        (signal.SIGTERM, "sessionfinish-exit", None),
        (None, "sessionfinish-exit", None),
        (signal.SIGTERM, "sessionfinish", "finish-wait-entered"),
        (signal.SIGTERM, "sessionfinish", "nested-sigint"),
        (signal.SIGTERM, "postsession", None),
        (signal.SIGINT, "postsession-python", None),
        (signal.SIGINT, "postsession-native", None),
        (signal.SIGTERM, "postcancel-native", None),
        (signal.SIGTERM, "test", "cleanup-ready"),
        (signal.SIGTERM, "test", "handler-ready"),
        (signal.SIGTERM, "test", "handler-ready-sigint"),
    ],
    ids=[
        "sigint",
        "sigterm",
        "caught-keyboard-interrupt",
        "sessionstart",
        "sessionfinish",
        "fixture-teardown",
        "fixture-teardown-failure",
        "sessionfinish-explicit-exit",
        "sessionfinish-explicit-exit-without-signal",
        "second-sigterm-during-sessionfinish",
        "nested-different-signal-during-claim",
        "postsession",
        "later-python-owner",
        "later-native-owner",
        "other-signal-native-owner-after-cancel",
        "second-sigterm",
        "second-sigterm-during-report",
        "second-different-signal-during-report",
    ],
)
def test_signal_unwinds_test_resources(
    tmp_path: Path, signal_number: int | None, interruption_point: str, repeat_signal: str | None
) -> None:
    later_owner = interruption_point in {
        "postsession-python",
        "postsession-native",
        "postcancel-native",
    }

    def later_delivery_observed() -> bool:
        if interruption_point == "postsession-python":
            return (tmp_path / "later-handler-ran").exists()
        trace = tmp_path / "later-traceback.txt"
        return trace.exists() and "Current thread" in trace.read_text()

    (tmp_path / "conftest.py").write_text(
        "from pathlib import Path\n"
        "import os\n"
        "import signal\n"
        "import subprocess\n"
        "import sys\n"
        "import time\n"
        "import pytest\n"
        "from periodic_junit import PeriodicJUnitXML\n"
        "active_session: pytest.Session | None = None\n"
        "def warning(message):\n"
        "    print(message, flush=True)\n"
        "def pytest_configure(config):\n"
        "    if os.environ['INTERRUPTION_POINT'] == 'teardown-failure':\n"
        "        from scripts.beam_component_qa import QaReport\n"
        "        config.pluginmanager.register(QaReport(Path.cwd()), 'qa-report')\n"
        "    batch_size = 10 if os.environ['INTERRUPTION_POINT'].startswith('sessionfinish') else 1\n"
        "    reporter = PeriodicJUnitXML('results.xml', batch_size=batch_size, "
        "save_unfinished_test=True, dump_hang_traceback=True, logger={'warning': warning})\n"
        "    config.pluginmanager.register(reporter, 'periodic-junit')\n"
        "    if os.environ['REPEAT_SIGNAL'].startswith('handler-ready'):\n"
        "        replace = os.replace\n"
        "        def observed_replace(source: str, destination: str) -> None:\n"
        "            if (Path(destination).name == 'results.xml' and active_session is not None\n"
        "                    and active_session.exitstatus == 143):\n"
        "                Path(os.environ['REPEAT_SIGNAL']).touch()\n"
        "                signal.pause()\n"
        "            replace(source, destination)\n"
        "        os.replace = observed_replace\n"
        "@pytest.hookimpl(trylast=True)\n"
        "def pytest_runtest_logreport(report):\n"
        "    if (os.environ['INTERRUPTION_POINT'] == 'teardown-failure'\n"
        "            and report.when == 'teardown' and report.failed):\n"
        "        Path('failed-teardown-dispatched').touch()\n"
        "@pytest.hookimpl(trylast=True)\n"
        "def pytest_runtest_logfinish(nodeid, location):\n"
        "    if os.environ['INTERRUPTION_POINT'] == 'teardown-failure' and nodeid.endswith('::test_interrupted'):\n"
        "        Path('interrupted-logfinish').touch()\n"
        "def pytest_sessionstart(session):\n"
        "    global active_session\n"
        "    active_session = session\n"
        "    if os.environ['INTERRUPTION_POINT'] == 'sessionstart':\n"
        "        Path('ready').touch()\n"
        "        signal.pause()\n"
        "@pytest.hookimpl(tryfirst=True)\n"
        "def pytest_sessionfinish(session):\n"
        "    point = os.environ['INTERRUPTION_POINT']\n"
        "    if point.startswith('sessionfinish'):\n"
        "        if os.environ['REPEAT_SIGNAL'] == 'nested-sigint':\n"
        "            signals = signal.Signals\n"
        "            def nested_signal(signum):\n"
        "                if signum == signal.SIGTERM:\n"
        "                    os.kill(os.getpid(), signal.SIGINT)\n"
        "                return signals(signum)\n"
        "            signal.Signals = nested_signal\n"
        "        Path('ready').touch()\n"
        f"        deadline = time.monotonic() + {_POLL_TIMEOUT}\n"
        "        if os.environ['SEND_SIGNAL']:\n"
        "            while session.exitstatus != 143:\n"
        "                assert time.monotonic() < deadline\n"
        "                time.sleep(0.01)\n"
        "            Path('finish-signal-observed').touch()\n"
        "        while not Path('begin-finish-wait').exists():\n"
        "            assert time.monotonic() < deadline\n"
        "            time.sleep(0.01)\n"
        "        Path('finish-wait-entered').touch()\n"
        "        if os.environ['REPEAT_SIGNAL'] == 'finish-wait-entered':\n"
        "            signal.pause()\n"
        "        if point == 'sessionfinish-exit':\n"
        "            pytest.exit('finishing hook exit', returncode=1)\n"
        "@pytest.fixture(scope='session', autouse=True)\n"
        "def session_resource():\n"
        "    yield\n"
        "    Path('session-cleaned').touch()\n"
        "@pytest.fixture\n"
        "def worker_resource(request):\n"
        "    if os.environ['INTERRUPTION_POINT'].startswith('teardown'):\n"
        "        worker = subprocess.Popen([sys.executable, '-c', "
        "'import sys; sys.stdin.buffer.read()'], stdin=subprocess.PIPE)\n"
        "        def cleanup_worker():\n"
        "            worker.stdin.close()\n"
        f"            status = worker.wait(timeout={_POLL_TIMEOUT})\n"
        "            Path('fixture-worker-cleaned').write_text(str(status))\n"
        "        request.addfinalizer(cleanup_worker)\n"
        "@pytest.fixture\n"
        "def resource(worker_resource, request):\n"
        "    yield\n"
        "    if os.environ['INTERRUPTION_POINT'].startswith('teardown'):\n"
        "        Path('ready').touch()\n"
        f"        deadline = time.monotonic() + {_POLL_TIMEOUT}\n"
        "        while request.session.exitstatus != 143:\n"
        "            assert time.monotonic() < deadline\n"
        "            time.sleep(0.01)\n"
        "        Path('teardown-signal-observed').touch()\n"
        "        while not Path('begin-teardown-wait').exists():\n"
        "            assert time.monotonic() < deadline\n"
        "            time.sleep(0.01)\n"
        "        Path('teardown-wait-entered').touch()\n"
        "    Path('fixture-cleaned').touch()\n"
        "    if os.environ['INTERRUPTION_POINT'] == 'teardown-failure':\n"
        "        raise RuntimeError('finalizer failed after SIGTERM')\n"
    )
    (tmp_path / "test_child.py").write_text(
        "from pathlib import Path\n"
        "import faulthandler\n"
        "import os\n"
        "import signal\n"
        "import pytest\n"
        "def test_completed():\n"
        "    point = os.environ['INTERRUPTION_POINT']\n"
        "    if point == 'postsession-python':\n"
        "        def later_handler(signum, frame):\n"
        "            Path('later-handler-ran').touch()\n"
        "        signal.signal(signal.SIGINT, later_handler)\n"
        "    elif point in {'postsession-native', 'postcancel-native'}:\n"
        "        global native_trace\n"
        "        native_trace = open('later-traceback.txt', 'w')\n"
        "        faulthandler.register(signal.SIGINT, file=native_trace, all_threads=True)\n"
        "def test_interrupted(resource):\n"
        "    try:\n"
        "        point = os.environ['INTERRUPTION_POINT']\n"
        "        if point in {'test', 'postcancel-native'}:\n"
        "            Path('ready').touch()\n"
        "            signal.pause()\n"
        "        elif point == 'caught':\n"
        "            with pytest.raises(KeyboardInterrupt):\n"
        "                Path('ready').touch()\n"
        "                signal.pause()\n"
        "    except Exception:\n"
        "        Path('caught-error').touch()\n"
        "        return\n"
        "    finally:\n"
        "        Path('cleanup-ready').touch()\n"
        "        if os.environ['REPEAT_SIGNAL'] == 'cleanup-ready':\n"
        "            signal.pause()\n"
        "        Path('body-cleaned').touch()\n"
        "def test_not_after_cancel():\n"
        "    Path('next-test-ran').touch()\n"
    )
    helper_root = Path(__file__).resolve().parents[2] / "integration" / "defs" / "utils"
    tests_root = Path(__file__).resolve().parents[2]
    environment = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(helper_root), str(tests_root))),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
        PYTEST_PLUGINS="",
        REPEAT_SIGNAL=repeat_signal or "",
        INTERRUPTION_POINT=interruption_point,
        SEND_SIGNAL="1" if signal_number is not None else "",
    )
    command = [sys.executable, "-m", "pytest", "-q", "test_child.py"]
    repeat_number = (
        signal.SIGINT
        if repeat_signal in {"handler-ready-sigint", "nested-sigint"}
        else signal_number
    )
    if interruption_point.startswith("postsession") or interruption_point == "postcancel-native":
        expected_status = 143 if interruption_point == "postcancel-native" else 0
        ready_file = "postcancel-ready" if interruption_point == "postcancel-native" else "ready"
        completion = (
            "Path('later-handler-ran').exists()"
            if interruption_point == "postsession-python"
            else "Path('later-traceback.txt').exists() and "
            "'Current thread' in Path('later-traceback.txt').read_text()"
        )
        command = [
            sys.executable,
            "-c",
            "from pathlib import Path\n"
            "import pytest, signal, time\n"
            f"assert pytest.main(['-q', 'test_child.py']) == {expected_status}\n"
            f"Path({ready_file!r}).touch()\n"
            f"if {later_owner!r}:\n"
            f"    deadline = time.monotonic() + {_POLL_TIMEOUT}\n"
            "    while not Path('begin-completion-wait').exists():\n"
            "        assert time.monotonic() < deadline\n"
            "        time.sleep(0.01)\n"
            "    Path('completion-wait-entered').touch()\n"
            f"    while not ({completion}):\n"
            "        assert time.monotonic() < deadline\n"
            "        time.sleep(0.01)\n"
            "else:\n"
            "    signal.pause()\n",
        ]
    with subprocess.Popen(
        command,
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        try:
            assert _wait_until(lambda: (tmp_path / "ready").exists() or process.poll() is not None)
            assert (tmp_path / "ready").exists()
            if signal_number is not None:
                process.send_signal(signal_number)
            if interruption_point.startswith("teardown"):
                assert _wait_until(lambda: (tmp_path / "teardown-signal-observed").exists())
                (tmp_path / "begin-teardown-wait").touch()
                assert _wait_until(lambda: (tmp_path / "teardown-wait-entered").exists())
            if interruption_point == "postcancel-native":
                assert _wait_until(
                    lambda: (tmp_path / "postcancel-ready").exists() or process.poll() is not None
                )
                assert (tmp_path / "postcancel-ready").exists()
                process.send_signal(signal.SIGINT)
            if later_owner:
                assert _wait_until(later_delivery_observed)
                (tmp_path / "begin-completion-wait").touch()
                assert _wait_until(lambda: (tmp_path / "completion-wait-entered").exists())
            if interruption_point.startswith("sessionfinish"):
                if signal_number is not None and repeat_signal != "nested-sigint":
                    assert _wait_until(lambda: (tmp_path / "finish-signal-observed").exists())
                    if interruption_point != "sessionfinish-exit":
                        report = ET.parse(tmp_path / "results.xml")
                        assert any(
                            case.get("name") == "test_completed" for case in report.iter("testcase")
                        )
                (tmp_path / "begin-finish-wait").touch()
                if repeat_signal != "nested-sigint":
                    assert _wait_until(lambda: (tmp_path / "finish-wait-entered").exists())
            if repeat_signal and repeat_signal != "nested-sigint":
                assert _wait_until(
                    lambda: (tmp_path / repeat_signal).exists() or process.poll() is not None
                )
                assert (tmp_path / repeat_signal).exists()
                process.send_signal(repeat_number)
            output, _ = process.communicate(timeout=_POLL_TIMEOUT)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=_POLL_TIMEOUT)
    assert not (tmp_path / "caught-error").exists(), output
    if repeat_signal:
        assert process.returncode == -repeat_number, output
    else:
        if interruption_point != "sessionstart":
            assert (tmp_path / "body-cleaned").exists(), output
            assert (tmp_path / "fixture-cleaned").exists(), output
            assert (tmp_path / "session-cleaned").exists(), output
        if interruption_point == "postsession":
            assert process.returncode == -signal_number, output
        elif interruption_point == "postsession-python":
            assert process.returncode == 0, output
            assert (tmp_path / "later-handler-ran").exists(), output
        elif interruption_point in {"postsession-native", "postcancel-native"}:
            assert process.returncode == 0, output
            assert "Current thread" in (tmp_path / "later-traceback.txt").read_text(), output
        else:
            expected_status = 128 + signal_number if signal_number is not None else 1
            assert process.returncode == expected_status, output
    if not interruption_point.startswith(("sessionfinish", "postsession")):
        assert not (tmp_path / "next-test-ran").exists(), output
    if interruption_point.startswith("teardown"):
        assert (tmp_path / "fixture-worker-cleaned").read_text() == "0", output
    if interruption_point == "teardown-failure":
        qa_report = json.loads((tmp_path / "report.json").read_text())
        phases = [
            entry
            for entry in qa_report["reports"]
            if entry["nodeid"].endswith("::test_interrupted")
        ]
        assert [(entry["phase"], entry["outcome"]) for entry in phases] == [
            ("setup", "passed"),
            ("call", "passed"),
            ("teardown", "failed"),
        ]
        assert "finalizer failed after SIGTERM" in phases[-1]["details"]
        assert (tmp_path / "failed-teardown-dispatched").exists(), output
        assert (tmp_path / "interrupted-logfinish").exists(), output
    if interruption_point != "sessionstart":
        report = ET.parse(tmp_path / "results.xml")
        assert any(case.get("name") == "test_completed" for case in report.iter("testcase"))
        if interruption_point == "teardown-failure":
            teardown_error = report.find(".//testcase[@name='test_interrupted']/error")
            assert teardown_error is not None
            assert "finalizer failed after SIGTERM" in "".join(teardown_error.itertext())
    if interruption_point in {"test", "postcancel-native"}:
        assert "test_interrupted" in (tmp_path / "unfinished_test.txt").read_text()


def _reporter_child_environment() -> dict[str, str]:
    tests_root = Path(__file__).resolve().parents[2]
    return dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(tests_root / "integration/defs/utils"), str(tests_root))),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
        PYTEST_PLUGINS="",
    )


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX signal delivery")
def test_cancellation_prevents_rerun_fixture_setup(tmp_path: Path) -> None:
    pytest.importorskip("pytest_rerunfailures")
    (tmp_path / "conftest.py").write_text(
        dedent("""
        import os
        import signal
        from pathlib import Path
        import pytest
        from periodic_junit import PeriodicJUnitXML

        def pytest_configure(config):
            config.pluginmanager.register(PeriodicJUnitXML('results.xml', batch_size=10),
                                          'periodic-junit')

        @pytest.fixture(scope='session', autouse=True)
        def session_resource():
            yield
            Path('session-cleaned').touch()

        @pytest.fixture
        def resource():
            with Path('setups').open('a') as output:
                output.write('setup\\n')
            yield
            if not Path('cancelled').exists():
                Path('cancelled').touch()
                os.kill(os.getpid(), signal.SIGTERM)
        """)
    )
    (tmp_path / "test_child.py").write_text(
        dedent("""
        from pathlib import Path
        def test_failure(resource):
            with Path('calls').open('a') as output:
                output.write('call\\n')
            assert False, 'failed attempt before cancellation'
        def test_next():
            Path('next-test-ran').touch()
        """)
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "pytest_rerunfailures", "--reruns", "1"],
        cwd=tmp_path,
        env=_reporter_child_environment(),
        capture_output=True,
        text=True,
        timeout=_POLL_TIMEOUT,
    )
    assert result.returncode == 143, result.stdout + result.stderr
    assert (tmp_path / "setups").read_text().splitlines() == ["setup"]
    assert (tmp_path / "calls").read_text().splitlines() == ["call"]
    assert (tmp_path / "session-cleaned").exists()
    assert not (tmp_path / "next-test-ran").exists()
    assert ET.parse(tmp_path / "results.xml").find(".//testcase/failure") is not None
    merger = runpy.run_path(
        str(Path(__file__).resolve().parents[3] / "jenkins/scripts/test_rerun.py")
    )
    merger["merge_junit_xmls"](
        str(tmp_path / "merged.xml"), [str(tmp_path / "results.xml")], deduplicate=True
    )
    retained = ET.parse(tmp_path / "merged.xml").find(".//testcase[@name='test_failure']")
    assert retained is not None
    failure = retained.find("failure")
    assert failure is not None
    assert "failed attempt before cancellation" in "".join(failure.itertext())
    assert retained.find("error") is None


@pytest.mark.skipif(sys.platform != "linux", reason="requires fork signal inheritance")
def test_fork_child_keeps_default_termination(tmp_path: Path) -> None:
    (tmp_path / "conftest.py").write_text(
        dedent("""
        from periodic_junit import PeriodicJUnitXML
        def pytest_configure(config):
            config.pluginmanager.register(PeriodicJUnitXML('results.xml', batch_size=10),
                                          'periodic-junit')
        """)
    )
    (tmp_path / "test_child.py").write_text(
        dedent("""
        import multiprocessing
        import os
        import signal
        import time
        from pathlib import Path

        def worker() -> None:
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.alarm(int(os.environ['WORKER_TIMEOUT']))
            Path('worker-pid').write_text(str(os.getpid()))
            def unavailable_getpid() -> int:
                raise RuntimeError('getpid was replaced after reporter registration')
            os.getpid = unavailable_getpid
            Path('worker-ready').touch()
            while True:
                try:
                    signal.pause()
                except KeyboardInterrupt:
                    Path('caught-interrupt').touch()

        def test_fork() -> None:
            process = multiprocessing.get_context('fork').Process(target=worker)
            process.start()
            deadline = time.monotonic() + float(os.environ['WAIT_TIMEOUT'])
            try:
                while not Path('worker-ready').exists():
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
                process.terminate()
                while process.is_alive() and not Path('caught-interrupt').exists():
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
                assert not Path('caught-interrupt').exists()
                process.join(timeout=float(os.environ['WAIT_TIMEOUT']))
                assert process.exitcode == -signal.SIGTERM
                assert not Path('results.xml').exists()
            finally:
                if process.is_alive():
                    process.kill()
                process.join(timeout=float(os.environ['WAIT_TIMEOUT']))
        """)
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=tmp_path,
        env=dict(
            _reporter_child_environment(),
            WAIT_TIMEOUT=str(_POLL_TIMEOUT / 4),
            WORKER_TIMEOUT=str(int(_POLL_TIMEOUT / 2)),
        ),
        capture_output=True,
        text=True,
        timeout=_POLL_TIMEOUT,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX signal delivery")
def test_nested_signal_before_receipt_terminates(tmp_path: Path) -> None:
    (tmp_path / "conftest.py").write_text(
        dedent("""
        import os
        from pathlib import Path
        from periodic_junit import PeriodicJUnitXML

        replace = os.replace

        def replace_after_predecessor(source, destination):
            if Path(destination).name == 'results.xml' and Path(destination).exists():
                Path('unexpected-publication').touch()
                os.read(int(os.environ['CLEANUP_GATE']), 1)
            return replace(source, destination)

        def pytest_configure(config):
            os.replace = replace_after_predecessor
            config.pluginmanager.register(PeriodicJUnitXML('results.xml', batch_size=1,
                logger={'info': lambda message: None, 'warning': lambda message: None}),
                'periodic-junit')
        """)
    )
    (tmp_path / "test_child.py").write_text(
        dedent("""
        import os
        import signal
        import sys

        def test_predecessor():
            pass

        def test_interrupted():
            cleanup_gate = int(os.environ['CLEANUP_GATE'])
            handler = signal.getsignal(signal.SIGTERM)
            handler_code = handler.__code__
            try:
                def profile(frame, event, argument):
                    if event == 'call' and frame.f_code is handler_code:
                        sys.setprofile(None)
                        os.kill(os.getpid(), signal.SIGINT)
                sys.setprofile(profile)
                os.kill(os.getpid(), signal.SIGTERM)
            finally:
                os.read(cleanup_gate, 1)
        """)
    )
    release_reader, release_writer = os.pipe()
    try:
        with subprocess.Popen(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=tmp_path,
            env=dict(_reporter_child_environment(), CLEANUP_GATE=str(release_reader)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            pass_fds=(release_reader,),
        ) as process:
            try:
                try:
                    output, _ = process.communicate(timeout=_POLL_TIMEOUT)
                except subprocess.TimeoutExpired:
                    predecessor = ET.parse(tmp_path / "results.xml").find(
                        ".//testcase[@name='test_predecessor']"
                    )
                    assert predecessor is not None
                    pytest.fail("nested termination waited for publication or cleanup")
                assert process.returncode == -signal.SIGINT, output
                assert not (tmp_path / "unexpected-publication").exists()
                assert (
                    ET.parse(tmp_path / "results.xml").find(".//testcase[@name='test_predecessor']")
                    is not None
                )
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=_POLL_TIMEOUT)
    finally:
        os.close(release_reader)
        os.close(release_writer)


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX signal delivery")
@pytest.mark.parametrize(
    "scenario",
    [
        "replace",
        "interrupted-replace",
        "late-report",
        "unfinished",
        "active",
        "warning-error",
        "full-stdout",
        "locked-diagnostic",
    ],
)
def test_cancellation_publishes_before_blocked_cleanup(tmp_path: Path, scenario: str) -> None:
    (tmp_path / "conftest.py").write_text(
        dedent("""
        import os
        import signal
        import sys
        import threading
        from collections.abc import Iterator
        from pathlib import Path
        from types import FrameType
        import pytest
        from _pytest.reports import TestReport
        from periodic_junit import PeriodicJUnitXML

        scenario = os.environ['CANCELLATION_SCENARIO']
        replace = os.replace
        failed = False
        diagnostic_failed = False
        diagnostic_lock = threading.Lock()

        def observed_replace(source: str, destination: str) -> None:
            global failed
            name = Path(destination).name
            fail_xml = scenario in {'replace', 'interrupted-replace'} and name == 'results.xml'
            fail_unfinished = (scenario == 'unfinished' and name == 'unfinished_test.txt'
                               and Path('results.xml').exists())
            if not failed and (fail_xml or fail_unfinished):
                failed = True
                if scenario == 'interrupted-replace':
                    os.kill(os.getpid(), signal.SIGTERM)
                raise OSError('transient publication failure')
            replace(source, destination)

        def warning(message: str) -> None:
            global diagnostic_failed
            if scenario == 'warning-error' and 'Received ' in message:
                Path('warning-after-cleanup').write_text(str(Path('cleanup-complete').exists()))
                diagnostic_failed = True
                raise RuntimeError('reentrant diagnostic output')

        def info(message: str) -> None:
            if diagnostic_failed:
                raise RuntimeError('reentrant diagnostic output')
            if scenario == 'locked-diagnostic':
                with diagnostic_lock:
                    pass

        def pytest_configure(config: pytest.Config) -> None:
            logger = {} if scenario == 'full-stdout' else {'info': info, 'warning': warning}
            config.pluginmanager.register(PeriodicJUnitXML('results.xml', batch_size=100,
                save_unfinished_test=True, logger=logger), 'periodic-junit')
            original = signal.getsignal(signal.SIGTERM)
            def observed_handler(signum: int, frame: FrameType | None) -> None:
                try:
                    original(signum, frame)
                finally:
                    Path('handler-returned').touch()
            signal.signal(signal.SIGTERM, observed_handler)
            os.replace = observed_replace

        @pytest.fixture(autouse=True)
        def cleanup() -> Iterator[None]:
            yield
            if scenario in {'active', 'warning-error'} and Path('active-save.json').exists():
                Path('cleanup-ready').touch()
                os.read(int(os.environ['CLEANUP_GATE']), 1)
                Path('cleanup-complete').touch()

        def pytest_sessionfinish(session: pytest.Session) -> None:
            if scenario in {'active', 'warning-error'}:
                return
            if scenario in {'late-report', 'full-stdout', 'locked-diagnostic'}:
                for phase in ('setup', 'call', 'teardown'):
                    report = TestReport(nodeid='late.py::test_late',
                        location=('late.py', 0, 'test_late'), keywords={}, outcome='passed',
                        longrepr=None, when=phase, sections=[], duration=0.01)
                    session.config.hook.pytest_runtest_logreport(report=report)
            if scenario == 'full-stdout':
                sys.stdout.reconfigure(line_buffering=True)
                sys.stdout.flush()
                descriptor = sys.stdout.fileno()
                os.set_blocking(descriptor, False)
                try:
                    while True:
                        os.write(descriptor, b'x' * 4096)
                except BlockingIOError:
                    pass
                finally:
                    os.set_blocking(descriptor, True)
            if scenario == 'locked-diagnostic':
                diagnostic_lock.acquire()
            try:
                Path('ready').touch()
                os.read(int(os.environ['CLEANUP_GATE']), 1)
            finally:
                if scenario == 'locked-diagnostic':
                    diagnostic_lock.release()
        """)
    )
    (tmp_path / "test_child.py").write_text(
        dedent("""
        import json
        import os
        import signal
        import sys
        import xml.etree.ElementTree as ET
        from pathlib import Path

        def test_one() -> None:
            pass

        def test_two() -> None:
            if os.environ['CANCELLATION_SCENARIO'] in {'active', 'warning-error'}:
                try:
                    Path('ready').touch()
                    signal.pause()
                finally:
                    path = Path('results.xml')
                    names = [case.get('name') for case in ET.parse(path).iter('testcase')] if path.exists() else []
                    exception = sys.exc_info()[0]
                    Path('active-save.json').write_text(json.dumps({
                        'names': names, 'exception': exception.__name__ if exception else None}))

        def test_three() -> None:
            pass
        """)
    )
    active = scenario in {"active", "warning-error"}
    ready = False
    observed = False
    names: set[str | None] = set()
    unfinished: list[str] = []
    active_state = {}
    release_reader, release_writer = os.pipe()
    try:
        with subprocess.Popen(
            [sys.executable, "-m", "pytest", "-q", "-s"],
            cwd=tmp_path,
            env=dict(
                _reporter_child_environment(),
                CANCELLATION_SCENARIO=scenario,
                CLEANUP_GATE=str(release_reader),
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            pass_fds=(release_reader,),
        ) as process:
            try:
                ready_path = tmp_path / "ready"
                _wait_until(lambda: ready_path.exists() or process.poll() is not None)
                ready = ready_path.exists()
                if ready and scenario != "interrupted-replace":
                    process.send_signal(signal.SIGTERM)
                observed_path = tmp_path / ("cleanup-ready" if active else "handler-returned")
                _wait_until(lambda: observed_path.exists() or process.poll() is not None)
                observed = observed_path.exists()
                report_path = tmp_path / "results.xml"
                if report_path.exists():
                    names = {case.get("name") for case in ET.parse(report_path).iter("testcase")}
                unfinished_path = tmp_path / "unfinished_test.txt"
                if unfinished_path.exists():
                    unfinished = unfinished_path.read_text().splitlines()
                active_path = tmp_path / "active-save.json"
                if active_path.exists():
                    active_state = json.loads(active_path.read_text())
            finally:
                os.write(release_writer, b"\n")
                try:
                    output, _ = process.communicate(timeout=_POLL_TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.kill()
                    output, _ = process.communicate(timeout=_POLL_TIMEOUT)
    finally:
        os.close(release_reader)
        os.close(release_writer)
    assert ready and observed, output
    assert process.returncode == 143, output
    if active:
        assert active_state.get("exception") == "KeyboardInterrupt", output
        assert "test_one" in active_state.get("names", []), output
        assert not any(node.endswith("::test_one") for node in unfinished), output
        if scenario == "warning-error":
            assert (tmp_path / "warning-after-cleanup").read_text() == "True", output
    else:
        expected_names = {"test_one", "test_two", "test_three"}
        if scenario in {"late-report", "full-stdout", "locked-diagnostic"}:
            expected_names.add("test_late")
        assert names == expected_names, output
        assert not unfinished, output


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX signal delivery")
def test_registration_signal_preserves_pytest_exit(tmp_path: Path) -> None:
    (tmp_path / "conftest.py").write_text(
        dedent("""
        import os
        from pathlib import Path
        import pytest
        from periodic_junit import PeriodicJUnitXML

        def info(message: str) -> None:
            if 'Registered signal handlers' in message:
                Path('ready').touch()
                os.read(int(os.environ['CONFIGURE_GATE']), 1)

        def pytest_configure(config: pytest.Config) -> None:
            config.pluginmanager.register(PeriodicJUnitXML('results.xml',
                logger={'info': info}), 'periodic-junit')
            Path('configure-continued').touch()
            os.read(int(os.environ['CONFIGURE_GATE']), 1)

        def pytest_sessionstart(session: pytest.Session) -> None:
            Path('session-started').touch()
        """)
    )
    (tmp_path / "test_child.py").write_text("def test_one() -> None:\n    pass\n")
    release_reader, release_writer = os.pipe()
    try:
        with subprocess.Popen(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=tmp_path,
            env=dict(_reporter_child_environment(), CONFIGURE_GATE=str(release_reader)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            pass_fds=(release_reader,),
        ) as process:
            try:
                ready_path = tmp_path / "ready"
                assert _wait_until(lambda: ready_path.exists() or process.poll() is not None)
                assert ready_path.exists()
                process.send_signal(signal.SIGTERM)
                continued_path = tmp_path / "configure-continued"
                assert _wait_until(lambda: process.poll() is not None or continued_path.exists())
                status_before_release = process.poll()
                continued_before_release = continued_path.exists()
                session_started_before_release = (tmp_path / "session-started").exists()
            finally:
                os.write(release_writer, b"\n")
                try:
                    output, _ = process.communicate(timeout=_POLL_TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.kill()
                    output, _ = process.communicate(timeout=_POLL_TIMEOUT)
    finally:
        os.close(release_reader)
        os.close(release_writer)
    assert status_before_release == 143, output
    assert not continued_before_release, output
    assert not session_started_before_release, output
    assert process.returncode == 143, output


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX signal delivery")
@pytest.mark.parametrize("phase", ["publication", "unwind", "post-teardown", "post-teardown-retry"])
def test_diagnostics_do_not_block_first_signal(tmp_path: Path, phase: str) -> None:
    (tmp_path / "conftest.py").write_text(
        dedent("""
        import os
        import signal
        import sys
        import xml.etree.ElementTree as ET
        from collections.abc import Iterator
        from pathlib import Path
        from types import FrameType
        import pytest
        from periodic_junit import PeriodicJUnitXML

        class BlockedOutput:
            def write(self, text: str) -> int:
                Path('diagnostic-entered').touch()
                return os.write(int(os.environ['DIAGNOSTIC_PIPE']), text.encode())

            def flush(self) -> None:
                pass

        class FinishOutput:
            @pytest.hookimpl(hookwrapper=True, tryfirst=True)
            def pytest_sessionfinish(self, session: pytest.Session) -> Iterator[None]:
                previous = sys.stdout
                sys.stdout = BlockedOutput()
                try:
                    yield
                finally:
                    sys.stdout = previous

        def pytest_configure(config: pytest.Config) -> None:
            phase = os.environ['DIAGNOSTIC_PHASE']
            batch_size = 1 if phase.startswith('post-teardown') else 100
            config.pluginmanager.register(PeriodicJUnitXML('results.xml', batch_size=batch_size,
                save_unfinished_test=True), 'periodic-junit')
            if phase == 'post-teardown-retry':
                original_replace = os.replace
                def replace(source: str, destination: str) -> None:
                    if (Path(destination).name == 'results.xml'
                            and Path('ready').exists()
                            and not Path('failed-replacement').exists()
                            and ET.parse(source).find(".//testcase[@name='test_active']/error")
                            is not None):
                        Path('failed-replacement').touch()
                        raise OSError('transient teardown report replacement failure')
                    original_replace(source, destination)
                os.replace = replace
            original = signal.getsignal(signal.SIGTERM)
            def observed_handler(signum: int, frame: FrameType | None) -> None:
                try:
                    original(signum, frame)
                finally:
                    Path('handler-returned').touch()
            signal.signal(signal.SIGTERM, observed_handler)
            if phase in {'publication', 'post-teardown-retry'}:
                config.pluginmanager.register(FinishOutput(), 'finish-output')

        @pytest.hookimpl(hookwrapper=True, tryfirst=True)
        def pytest_runtest_protocol(item: pytest.Item) -> Iterator[None]:
            if (os.environ['DIAGNOSTIC_PHASE'].startswith('post-teardown')
                    and item.name == 'test_active'):
                previous = sys.stdout
                sys.stdout = BlockedOutput()
                try:
                    yield
                finally:
                    sys.stdout = previous
                    Path('protocol-complete').touch()
            else:
                yield

        @pytest.hookimpl(hookwrapper=True, tryfirst=True)
        def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
            if os.environ['DIAGNOSTIC_PHASE'] == 'unwind' and item.name == 'test_active':
                previous = sys.stdout
                sys.stdout = BlockedOutput()
                try:
                    yield
                finally:
                    sys.stdout = previous
            else:
                yield

        @pytest.fixture
        def resource() -> Iterator[None]:
            yield
            Path('fixture-cleaned').touch()
            if os.environ['DIAGNOSTIC_PHASE'].startswith('post-teardown'):
                os.kill(os.getpid(), signal.SIGTERM)
                Path('ready').touch()
                raise RuntimeError('teardown failed after cancellation')

        @pytest.fixture(scope='session', autouse=True)
        def session_resource() -> Iterator[None]:
            yield
            Path('session-cleaned').touch()
        """)
    )
    (tmp_path / "test_child.py").write_text(
        dedent("""
        import os
        import signal
        import sys
        from pathlib import Path

        def test_completed() -> None:
            pass

        def test_active(resource) -> None:
            try:
                if os.environ['DIAGNOSTIC_PHASE'] == 'unwind':
                    Path('ready').touch()
                    signal.pause()
            finally:
                exception = sys.exc_info()[0]
                Path('body-cleaned').write_text(exception.__name__ if exception else 'None')

        def test_not_after_cancel() -> None:
            Path('next-test-ran').touch()
        """)
    )
    reader, writer = os.pipe()
    filled = 0
    ready = False
    delivered = False
    body_cleaned = None
    fixture_cleaned = False
    session_cleaned = False
    replacement_failed = False
    teardown_error = False
    names: set[str | None] = set()
    unfinished: list[str] = []
    try:
        os.set_blocking(writer, False)
        try:
            while True:
                filled += os.write(writer, b"padding " * 512)
        except BlockingIOError:
            pass
        os.set_blocking(writer, True)
        selected = (
            ["test_child.py::test_completed"] if phase == "publication" else ["test_child.py"]
        )
        with subprocess.Popen(
            [sys.executable, "-m", "pytest", "-q", "-s", *selected],
            cwd=tmp_path,
            env=dict(
                _reporter_child_environment(),
                DIAGNOSTIC_PHASE=phase,
                DIAGNOSTIC_PIPE=str(writer),
            ),
            pass_fds=(writer,),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as process:
            try:
                ready_path = tmp_path / (
                    "diagnostic-entered" if phase == "publication" else "ready"
                )
                _wait_until(lambda: ready_path.exists() or process.poll() is not None)
                ready = ready_path.exists()
                if ready and not phase.startswith("post-teardown"):
                    process.send_signal(signal.SIGTERM)
                if phase == "publication":
                    _wait_until(
                        lambda: (tmp_path / "handler-returned").exists()
                        or process.poll() is not None
                    )
                elif phase == "post-teardown-retry":
                    _wait_until(
                        lambda: (tmp_path / "diagnostic-entered").exists()
                        or process.poll() is not None
                    )
                elif phase == "post-teardown":
                    _wait_until(
                        lambda: (tmp_path / "protocol-complete").exists()
                        or process.poll() is not None
                    )
                else:
                    _wait_until(
                        lambda: (tmp_path / "fixture-cleaned").exists()
                        or process.poll() is not None
                    )
                delivered = (tmp_path / "handler-returned").exists()
                body_path = tmp_path / "body-cleaned"
                body_cleaned = body_path.read_text() if body_path.exists() else None
                fixture_cleaned = (tmp_path / "fixture-cleaned").exists()
                session_cleaned = (tmp_path / "session-cleaned").exists()
                replacement_failed = (tmp_path / "failed-replacement").exists()
                report_path = tmp_path / "results.xml"
                if report_path.exists():
                    report = ET.parse(report_path)
                    names = {case.get("name") for case in report.iter("testcase")}
                    error = report.find(".//testcase[@name='test_active']/error")
                    teardown_error = (
                        error is not None
                        and "teardown failed after cancellation" in "".join(error.itertext())
                    )
                unfinished_path = tmp_path / "unfinished_test.txt"
                if unfinished_path.exists():
                    unfinished = unfinished_path.read_text().splitlines()
            finally:
                remaining = filled
                while remaining:
                    remaining -= len(os.read(reader, remaining))
                try:
                    output, _ = process.communicate(timeout=_POLL_TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.kill()
                    output, _ = process.communicate(timeout=_POLL_TIMEOUT)
    finally:
        os.close(reader)
        os.close(writer)
    assert ready and delivered, output
    assert "test_completed" in names, output
    assert not any(node.endswith("::test_completed") for node in unfinished), output
    assert process.returncode == 143, output
    if phase == "publication":
        assert not unfinished, output
        assert session_cleaned, output
    elif phase.startswith("post-teardown"):
        assert fixture_cleaned, output
        assert teardown_error, output
        assert not unfinished, output
        assert not (tmp_path / "next-test-ran").exists(), output
        if phase == "post-teardown-retry":
            assert replacement_failed, output
            assert session_cleaned, output
    else:
        assert body_cleaned == "KeyboardInterrupt", output
        assert fixture_cleaned, output
        assert "Received SIGTERM" in output
        assert not (tmp_path / "next-test-ran").exists(), output


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX signal delivery")
@pytest.mark.parametrize(
    "exit_point", ["notice", "summary", "no-signal", "outer-finish", "outer-finish-no-signal"]
)
def test_deferred_diagnostic_exit_preserves_cancellation(tmp_path: Path, exit_point: str) -> None:
    (tmp_path / "conftest.py").write_text(
        dedent("""
        import json
        import os
        import signal
        from collections.abc import Iterator
        from pathlib import Path
        import pytest
        from periodic_junit import PeriodicJUnitXML

        def diagnostic(message: str) -> None:
            exit_point = os.environ['DIAGNOSTIC_EXIT_POINT']
            if exit_point.startswith('outer-finish'):
                return
            prefix = 'Received ' if exit_point == 'notice' else 'Report file I/O'
            if message.startswith(prefix):
                Path('diagnostic-cleanup.json').write_text(json.dumps({
                    'fixture': Path('fixture-cleaned').exists(),
                    'session': Path('session-cleaned').exists(),
                }))
                pytest.exit('explicit diagnostic exit',
                            returncode=3 if exit_point == 'no-signal' else 0)

        class OuterFinish:
            @pytest.hookimpl(wrapper=True, tryfirst=True)
            def pytest_sessionfinish(self, session: pytest.Session) -> Iterator[None]:
                yield
                exit_point = os.environ['DIAGNOSTIC_EXIT_POINT']
                if exit_point.startswith('outer-finish'):
                    Path('diagnostic-cleanup.json').write_text(json.dumps({
                        'fixture': Path('fixture-cleaned').exists(),
                        'session': Path('session-cleaned').exists(),
                    }))
                    if exit_point == 'outer-finish':
                        os.kill(os.getpid(), signal.SIGTERM)
                    pytest.exit('explicit enclosing finish exit', returncode=3)

        def pytest_configure(config: pytest.Config) -> None:
            config.pluginmanager.register(PeriodicJUnitXML('results.xml', batch_size=10,
                logger={'info': diagnostic, 'warning': diagnostic}), 'periodic-junit')
            config.pluginmanager.register(OuterFinish(), 'outer-finish')

        @pytest.fixture
        def resource() -> Iterator[None]:
            yield
            Path('fixture-cleaned').touch()

        @pytest.fixture(scope='session', autouse=True)
        def session_resource() -> Iterator[None]:
            yield
            Path('session-cleaned').touch()
        """)
    )
    (tmp_path / "test_child.py").write_text(
        dedent("""
        import os
        import signal
        from pathlib import Path

        def test_completed() -> None:
            pass

        def test_active(resource) -> None:
            if os.environ['DIAGNOSTIC_EXIT_POINT'] in {'notice', 'summary'}:
                os.kill(os.getpid(), signal.SIGTERM)

        def test_not_after_cancel() -> None:
            Path('next-test-ran').touch()
        """)
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "test_child.py"],
        cwd=tmp_path,
        env=dict(_reporter_child_environment(), DIAGNOSTIC_EXIT_POINT=exit_point),
        capture_output=True,
        text=True,
        timeout=_POLL_TIMEOUT,
    )
    output = result.stdout + result.stderr
    no_signal = exit_point in {"no-signal", "outer-finish-no-signal"}
    assert result.returncode == (3 if no_signal else 143), output
    assert json.loads((tmp_path / "diagnostic-cleanup.json").read_text()) == {
        "fixture": True,
        "session": True,
    }, output
    report = ET.parse(tmp_path / "results.xml")
    assert any(case.get("name") == "test_completed" for case in report.iter("testcase")), output
    assert (tmp_path / "next-test-ran").exists() == (
        exit_point == "no-signal" or exit_point.startswith("outer-finish")
    ), output


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX signal delivery")
@pytest.mark.parametrize(
    "phase",
    [
        "start-hook",
        "outer-start-wrapper",
        "outer-start-entry",
        "no-signal",
        "post-start-gap",
        "start-hook-exit",
        "start-hook-error",
    ],
)
def test_startup_cancellation_runs_session_cleanup(tmp_path: Path, phase: str) -> None:
    (tmp_path / "conftest.py").write_text(
        dedent("""
        import os
        import signal
        from collections.abc import Iterator
        from pathlib import Path
        import pytest
        from periodic_junit import PeriodicJUnitXML

        class Resource:
            @pytest.hookimpl(tryfirst=True)
            def pytest_sessionstart(self, session: pytest.Session) -> None:
                Path('startup-resource').mkdir()

            def pytest_sessionfinish(self, session: pytest.Session) -> None:
                with Path('session-finishes').open('a') as stream:
                    stream.write('finish\\n')
                Path('startup-resource').rmdir()
                Path('resource-cleaned').touch()

            def pytest_collection(self, session: pytest.Session) -> None:
                Path('collection-started').touch()

        class LaterStart:
            @pytest.hookimpl(trylast=True)
            def pytest_sessionstart(self, session: pytest.Session) -> None:
                Path('later-start-ran').touch()
                if os.environ['STARTUP_PHASE'].startswith('start-hook'):
                    os.kill(os.getpid(), signal.SIGTERM)
                    Path('signal-returned').touch()

        class OuterStart:
            @pytest.hookimpl(hookwrapper=True, tryfirst=True)
            def pytest_sessionstart(self, session: pytest.Session) -> Iterator[None]:
                if os.environ['STARTUP_PHASE'] == 'outer-start-entry':
                    Path('outer-start-resource').mkdir()
                    os.kill(os.getpid(), signal.SIGTERM)
                    Path('signal-returned').touch()
                yield
                if os.environ['STARTUP_PHASE'] == 'outer-start-wrapper':
                    os.kill(os.getpid(), signal.SIGTERM)
                    Path('signal-returned').touch()

            def pytest_sessionfinish(self, session: pytest.Session) -> None:
                if os.environ['STARTUP_PHASE'] == 'outer-start-entry':
                    Path('outer-start-resource').rmdir()
                    Path('outer-resource-cleaned').touch()

        class FinishOutcome:
            @pytest.hookimpl(trylast=True)
            def pytest_sessionfinish(self, session: pytest.Session) -> None:
                phase = os.environ['STARTUP_PHASE']
                if phase == 'start-hook-exit':
                    pytest.exit('explicit startup cleanup exit', returncode=3)
                if phase == 'start-hook-error':
                    raise RuntimeError('real startup finish failure')

        def after_hook(outcome, hook_name, hook_impls, kwargs) -> None:
            if (hook_name == 'pytest_sessionstart'
                    and os.environ['STARTUP_PHASE'] == 'post-start-gap'):
                Path('post-start-gap-entered').touch()
                os.kill(os.getpid(), signal.SIGTERM)
                Path('signal-returned').touch()

        def pytest_configure(config: pytest.Config) -> None:
            config.pluginmanager.register(PeriodicJUnitXML('results.xml',
                logger={'info': lambda message: None, 'warning': lambda message: None}),
                'periodic-junit')
            config.pluginmanager.register(Resource(), 'startup-resource')
            config.pluginmanager.register(LaterStart(), 'later-start')
            config.pluginmanager.register(OuterStart(), 'outer-start')
            config.pluginmanager.register(FinishOutcome(), 'finish-outcome')
            config.add_cleanup(config.pluginmanager.add_hookcall_monitoring(
                lambda *arguments: None, after_hook))

        def pytest_unconfigure(config: pytest.Config) -> None:
            Path('plugins-unconfigured').touch()
        """)
    )
    (tmp_path / "test_child.py").write_text(
        "from pathlib import Path\ndef test_body() -> None:\n    Path('test-ran').touch()\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "test_child.py"],
        cwd=tmp_path,
        env=dict(_reporter_child_environment(), STARTUP_PHASE=phase),
        capture_output=True,
        text=True,
        timeout=_POLL_TIMEOUT,
    )
    output = result.stdout + result.stderr
    cancelled = phase != "no-signal"
    if phase == "start-hook-error":
        assert result.returncode == 1, output
        assert "real startup finish failure" in output, output
    else:
        assert result.returncode == (143 if cancelled else 0), output
    assert (tmp_path / "later-start-ran").exists(), output
    assert (tmp_path / "resource-cleaned").exists(), output
    assert not (tmp_path / "startup-resource").exists(), output
    assert (tmp_path / "collection-started").exists() == (not cancelled), output
    assert (tmp_path / "test-ran").exists() == (not cancelled), output
    if phase != "post-start-gap":
        assert (tmp_path / "signal-returned").exists() == cancelled, output
    assert not (tmp_path / "outer-start-resource").exists(), output
    assert (tmp_path / "outer-resource-cleaned").exists() == (phase == "outer-start-entry"), output
    assert (tmp_path / "session-finishes").read_text().splitlines() == ["finish"], output
    assert (tmp_path / "plugins-unconfigured").exists(), output
    assert (tmp_path / "post-start-gap-entered").exists() == (phase == "post-start-gap"), output


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX signal delivery")
@pytest.mark.parametrize("phase", ["hook", "outer-entry", "outer-return", "no-signal"])
def test_unconfigure_cancellation_runs_plugin_cleanup(tmp_path: Path, phase: str) -> None:
    (tmp_path / "conftest.py").write_text(
        dedent("""
        import os
        import signal
        from collections.abc import Iterator
        from pathlib import Path
        import pytest
        from periodic_junit import PeriodicJUnitXML

        def cancel() -> None:
            os.kill(os.getpid(), signal.SIGTERM)
            Path('signal-returned').touch()

        def cleanup_config() -> None:
            Path('config-resource').rmdir()
            Path('config-cleaned').touch()

        class Cleanup:
            def pytest_unconfigure(self, config: pytest.Config) -> None:
                if os.environ['UNCONFIGURE_PHASE'] == 'hook':
                    cancel()
                Path('plugin-resource').rmdir()
                Path('plugin-cleaned').touch()

        class OuterCleanup:
            @pytest.hookimpl(wrapper=True, tryfirst=True)
            def pytest_unconfigure(self, config: pytest.Config) -> Iterator[None]:
                if os.environ['UNCONFIGURE_PHASE'] == 'outer-entry':
                    cancel()
                yield
                if os.environ['UNCONFIGURE_PHASE'] == 'outer-return':
                    cancel()
                Path('outer-resource').rmdir()
                Path('outer-cleaned').touch()

        def pytest_configure(config: pytest.Config) -> None:
            for resource in ('plugin-resource', 'outer-resource', 'config-resource'):
                Path(resource).mkdir()
            config.pluginmanager.register(PeriodicJUnitXML('results.xml'), 'periodic-junit')
            config.pluginmanager.register(Cleanup(), 'plugin-cleanup')
            config.pluginmanager.register(OuterCleanup(), 'outer-cleanup')
            config.add_cleanup(cleanup_config)

        def pytest_sessionfinish(session: pytest.Session) -> None:
            Path('session-finished').touch()
        """)
    )
    (tmp_path / "test_child.py").write_text("def test_body() -> None:\n    pass\n")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "test_child.py"],
        cwd=tmp_path,
        env=dict(_reporter_child_environment(), UNCONFIGURE_PHASE=phase),
        capture_output=True,
        text=True,
        timeout=_POLL_TIMEOUT,
    )
    output = result.stdout + result.stderr
    assert result.returncode == (0 if phase == "no-signal" else 143), output
    assert (tmp_path / "signal-returned").exists() == (phase != "no-signal"), output
    assert (tmp_path / "session-finished").exists(), output
    for owner in ("plugin", "outer", "config"):
        assert (tmp_path / f"{owner}-cleaned").exists(), output
        assert not (tmp_path / f"{owner}-resource").exists(), output
    cases = ET.parse(tmp_path / "results.xml").findall(".//testcase")
    assert len(cases) == 1, output
    assert cases[0].get("name") == "test_body", output
    assert all(cases[0].find(outcome) is None for outcome in ("failure", "error", "skipped")), (
        output
    )


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX signal delivery")
@pytest.mark.parametrize("invocation,expected_status", [("help", 0), ("bad-config", 4)])
@pytest.mark.parametrize("phase", ["hook", "outer-entry", "outer-return", "no-signal"])
def test_unconfigure_without_session_finishes_cleanup(
    tmp_path: Path, invocation: str, expected_status: int, phase: str
) -> None:
    (tmp_path / "conftest.py").write_text(
        dedent("""
        import os
        import signal
        from collections.abc import Iterator
        from pathlib import Path
        import pytest
        from periodic_junit import PeriodicJUnitXML

        def cancel() -> None:
            os.kill(os.getpid(), signal.SIGTERM)
            Path('signal-returned').touch()

        def cleanup_config() -> None:
            Path('config-resource').rmdir()
            Path('config-cleaned').touch()

        class Cleanup:
            def pytest_unconfigure(self, config: pytest.Config) -> None:
                if os.environ['UNCONFIGURE_PHASE'] == 'hook':
                    cancel()
                Path('plugin-resource').rmdir()
                Path('plugin-cleaned').touch()

        class OuterCleanup:
            @pytest.hookimpl(wrapper=True, tryfirst=True)
            def pytest_unconfigure(self, config: pytest.Config) -> Iterator[None]:
                Path('unconfigure-entered').touch()
                if os.environ['UNCONFIGURE_PHASE'] == 'outer-entry':
                    cancel()
                yield
                if os.environ['UNCONFIGURE_PHASE'] == 'outer-return':
                    cancel()
                Path('outer-resource').rmdir()
                Path('outer-cleaned').touch()

        @pytest.hookimpl(tryfirst=True)
        def pytest_configure(config: pytest.Config) -> None:
            for resource in ('plugin-resource', 'outer-resource', 'config-resource'):
                Path(resource).mkdir()
            config.add_cleanup(cleanup_config)
            config.pluginmanager.register(PeriodicJUnitXML('results.xml'), 'periodic-junit')
            config.pluginmanager.register(Cleanup(), 'plugin-cleanup')
            config.pluginmanager.register(OuterCleanup(), 'outer-cleanup')

        def pytest_sessionstart(session: pytest.Session) -> None:
            Path('session-started').touch()

        def pytest_sessionfinish(session: pytest.Session) -> None:
            Path('session-finished').touch()
        """)
    )
    (tmp_path / "test_child.py").write_text(
        "from pathlib import Path\ndef test_body() -> None:\n    Path('test-ran').touch()\n"
    )
    arguments = ["--help"] if invocation == "help" else ["--log-level", "NO_SUCH_LEVEL"]
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", *arguments, "test_child.py"],
        cwd=tmp_path,
        env=dict(_reporter_child_environment(), UNCONFIGURE_PHASE=phase),
        capture_output=True,
        text=True,
        timeout=_POLL_TIMEOUT,
    )
    output = result.stdout + result.stderr
    assert (tmp_path / "unconfigure-entered").exists(), output
    assert (tmp_path / "config-cleaned").exists(), output
    for owner in ("plugin", "outer", "config"):
        assert (tmp_path / f"{owner}-cleaned").exists(), output
        assert not (tmp_path / f"{owner}-resource").exists(), output
    assert (tmp_path / "signal-returned").exists() == (phase != "no-signal"), output
    assert not (tmp_path / "session-started").exists(), output
    assert not (tmp_path / "session-finished").exists(), output
    assert not (tmp_path / "test-ran").exists(), output
    assert result.returncode == expected_status, output
    if invocation == "help":
        assert "usage:" in output, output
    else:
        assert "'NO_SUCH_LEVEL' is not recognized as a logging level" in output, output


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX signal delivery")
@pytest.mark.parametrize(
    "mode",
    [
        "normal-retry",
        "cleanup-error",
        "late-report",
        "setup-error",
        "replacement-report",
        "mutated-report",
        "string-guard-report",
        "interleaved-teardown",
        "interleaved-teardown-flush",
        "strict-xpass",
        "xfail-raises",
        "replacement-skip",
        "mutated-skip",
    ],
)
def test_rerun_results_keep_real_outcomes(tmp_path: Path, mode: str) -> None:
    pytest.importorskip("pytest_rerunfailures")
    (tmp_path / "conftest.py").write_text(
        dedent("""
        import os
        import signal
        from collections.abc import Generator, Iterator
        from pathlib import Path
        import pytest
        from _pytest.reports import TestReport
        from periodic_junit import PeriodicJUnitXML

        prior_teardown: pytest.TestReport | None = None
        replayed = False
        active_config: pytest.Config
        original_replace = os.replace

        def observed_replace(source, destination) -> None:
            original_replace(source, destination)
            if Path(destination).name == 'results.xml':
                with Path('publications').open('a') as stream:
                    stream.write('xml\\n')

        def pytest_configure(config: pytest.Config) -> None:
            global active_config
            active_config = config
            batch_size = 1 if os.environ['RERUN_MODE'] == 'interleaved-teardown-flush' else 10
            if batch_size == 1:
                os.replace = observed_replace
            config.pluginmanager.register(PeriodicJUnitXML('results.xml', batch_size=batch_size,
                save_unfinished_test=True), 'periodic-junit')

        def pytest_unconfigure(config: pytest.Config) -> None:
            os.replace = original_replace

        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_runtest_makereport(
                item: pytest.Item, call: pytest.CallInfo
        ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
            global prior_teardown
            report = yield
            if item.name == 'test_retry':
                if call.when == 'teardown' and prior_teardown is None:
                    prior_teardown = report
                if call.when == 'setup' and Path('cancelled').exists():
                    mode = os.environ['RERUN_MODE']
                    if mode == 'replacement-report':
                        def diagnostic() -> None:
                            raise RuntimeError('real makereport replacement failure')
                        report = pytest.TestReport.from_item_and_call(item,
                            pytest.CallInfo.from_call(diagnostic, when='setup'))
                        Path('maker-replacement-created').touch()
                    elif mode == 'mutated-report':
                        report.longrepr = 'real makereport mutation failure'
                        Path('maker-replacement-created').touch()
                    elif mode == 'string-guard-report':
                        report.longrepr = report.longreprtext
                        Path('guard-string-created').touch()
                    elif mode in {'replacement-skip', 'mutated-skip'}:
                        def independent_skip() -> None:
                            pytest.skip('genuine independent setup skip')
                        skipped = pytest.TestReport.from_item_and_call(item,
                            pytest.CallInfo.from_call(independent_skip, when='setup'))
                        if mode == 'replacement-skip':
                            report = skipped
                        else:
                            report.outcome = skipped.outcome
                            report.longrepr = skipped.longrepr
                        Path('maker-skip-created').touch()
            return report

        @pytest.hookimpl(wrapper=True, tryfirst=True)
        def pytest_runtest_setup(item: pytest.Item) -> Iterator[None]:
            try:
                yield
            finally:
                if os.environ['RERUN_MODE'] == 'setup-error' and Path('cancelled').exists():
                    raise RuntimeError('real replacement setup failure') from None

        @pytest.hookimpl(tryfirst=True)
        def pytest_runtest_logreport(report: pytest.TestReport) -> None:
            global replayed
            if (report.when == 'setup' and report.failed
                    and 'real replacement setup failure' in report.longreprtext):
                Path('real-setup-reported').touch()
            if report.when == 'setup' and report.failed and Path('cancelled').exists():
                if 'real makereport' in report.longreprtext:
                    Path('maker-replacement-observed').touch()
                if (os.environ['RERUN_MODE'].startswith('interleaved-teardown')
                        and prior_teardown is not None and not replayed):
                    replayed = True
                    Path('prior-teardown-replayed').touch()
                    active_config.hook.pytest_runtest_logreport(report=prior_teardown)

        @pytest.fixture(scope='session', autouse=True)
        def session_resource() -> Iterator[None]:
            yield
            Path('session-cleaned').touch()
            if os.environ['RERUN_MODE'] == 'cleanup-error':
                raise RuntimeError('real session cleanup failure')

        @pytest.fixture
        def resource() -> Iterator[None]:
            with Path('setups').open('a') as stream:
                stream.write('setup\\n')
            yield
            if os.environ['RERUN_MODE'] != 'normal-retry' and not Path('cancelled').exists():
                Path('cancelled').touch()
                os.kill(os.getpid(), signal.SIGTERM)

        def pytest_sessionfinish(session: pytest.Session) -> None:
            if os.environ['RERUN_MODE'] == 'late-report':
                for phase, outcome, details in (
                        ('setup', 'failed', 'real late cleanup report'),
                        ('teardown', 'passed', None)):
                    report = TestReport(nodeid='test_child.py::test_retry',
                        location=('test_child.py', 0, 'test_retry'), keywords={},
                        outcome=outcome, longrepr=details, when=phase, sections=[], duration=0.01)
                    session.config.hook.pytest_runtest_logreport(report=report)
        """)
    )
    (tmp_path / "test_child.py").write_text(
        dedent("""
        import os
        from pathlib import Path

        import pytest

        @pytest.mark.xfail(os.environ['RERUN_MODE'] == 'strict-xpass',
                           strict=True, reason='strict retry outcome')
        @pytest.mark.xfail(os.environ['RERUN_MODE'] == 'xfail-raises',
                           raises=pytest.fail.Exception, reason='explicit failures only')
        def test_retry(resource) -> None:
            with Path('calls').open('a') as stream:
                stream.write('call\\n')
            if os.environ['RERUN_MODE'] == 'strict-xpass':
                return
            if os.environ['RERUN_MODE'] == 'xfail-raises':
                raise ValueError('unrelated first attempt failure')
            assert len(Path('calls').read_text().splitlines()) == 2, 'first attempt failed'

        def test_next(request: pytest.FixtureRequest) -> None:
            Path('next-test-ran').touch()
            if pytest.version_tuple >= (9,):
                with request.getfixturevalue('subtests').test(msg='native subtest report'):
                    assert Path('next-test-ran').exists()
                    Path('native-subtest-ran').touch()
        """)
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "pytest_rerunfailures", "--reruns", "1"],
        cwd=tmp_path,
        env=dict(_reporter_child_environment(), RERUN_MODE=mode),
        capture_output=True,
        text=True,
        timeout=_POLL_TIMEOUT,
    )
    output = result.stdout + result.stderr
    cancelled = mode != "normal-retry"
    assert result.returncode == (143 if cancelled else 0), output
    expected_count = 1 if cancelled else 2
    assert (tmp_path / "setups").read_text().splitlines() == ["setup"] * expected_count, output
    assert (tmp_path / "calls").read_text().splitlines() == ["call"] * expected_count, output
    assert (tmp_path / "session-cleaned").exists(), output
    assert (tmp_path / "next-test-ran").exists() == (not cancelled), output
    assert (tmp_path / "native-subtest-ran").exists() == (
        not cancelled and pytest.version_tuple >= (9,)
    ), output
    assert (tmp_path / "unfinished_test.txt").read_text() == "", output
    assert (tmp_path / "real-setup-reported").exists() == (mode == "setup-error"), output
    assert (tmp_path / "maker-replacement-created").exists() == (
        mode in {"replacement-report", "mutated-report"}
    ), output
    assert (tmp_path / "maker-replacement-observed").exists() == (
        mode in {"replacement-report", "mutated-report"}
    ), output
    assert (tmp_path / "guard-string-created").exists() == (mode == "string-guard-report"), output
    assert (tmp_path / "maker-skip-created").exists() == (
        mode in {"replacement-skip", "mutated-skip"}
    ), output
    assert (tmp_path / "prior-teardown-replayed").exists() == mode.startswith(
        "interleaved-teardown"
    ), output
    merger = runpy.run_path(
        str(Path(__file__).resolve().parents[3] / "jenkins/scripts/test_rerun.py")
    )
    merger["merge_junit_xmls"](
        str(tmp_path / "merged.xml"), [str(tmp_path / "results.xml")], deduplicate=True
    )
    report = ET.parse(tmp_path / "merged.xml")
    retained = report.find(".//testcase[@name='test_retry']")
    assert retained is not None
    if cancelled:
        if mode in {"strict-xpass", "xfail-raises"}:
            message = {
                "strict-xpass": "[XPASS(strict)] strict retry outcome",
                "xfail-raises": "ValueError: unrelated first attempt failure",
            }[mode]
            assert retained.find("failure") is not None, output
            assert message in "".join(retained.itertext()), output
            assert retained.find("skipped") is None and retained.find("error") is None, output
            raw = ET.parse(tmp_path / "results.xml")
            assert len(raw.findall(".//testcase")) == 1, output
            assert "Session cancelled" not in "".join(raw.getroot().itertext()), output
        elif mode in {"replacement-skip", "mutated-skip"}:
            assert retained.find("skipped") is not None, output
            assert "genuine independent setup skip" in "".join(retained.itertext()), output
            raw = ET.parse(tmp_path / "results.xml")
            assert raw.find(".//testcase/failure") is not None, output
            assert "Session cancelled" not in "".join(raw.getroot().itertext()), output
        elif mode == "string-guard-report" or mode.startswith("interleaved-teardown"):
            assert retained.find("failure") is not None, output
            assert "first attempt failed" in "".join(retained.itertext()), output
            assert retained.find("error") is None, output
            raw = ET.parse(tmp_path / "results.xml")
            assert len(raw.findall(".//testcase")) == 1, output
            assert "Session cancelled" not in "".join(raw.getroot().itertext()), output
            if mode == "interleaved-teardown-flush":
                assert (tmp_path / "publications").read_text().splitlines() == ["xml"], output
        else:
            message = {
                "cleanup-error": "real session cleanup failure",
                "late-report": "real late cleanup report",
                "setup-error": "real replacement setup failure",
                "replacement-report": "real makereport replacement failure",
                "mutated-report": "real makereport mutation failure",
            }[mode]
            assert message in "".join(retained.itertext()), output
            assert retained.find("error") is not None, output
            raw = ET.parse(tmp_path / "results.xml")
            assert any(message in "".join(error.itertext()) for error in raw.iter("error")), output
    else:
        assert retained.find("failure") is None and retained.find("error") is None, output
        assert report.find(".//testcase[@name='test_next']") is not None, output


@pytest.mark.skipif(sys.platform != "linux", reason="requires POSIX signal delivery")
@pytest.mark.parametrize(
    "collector,cancelled",
    [
        ("firstresult", True),
        ("fixtures", True),
        ("firstresult", False),
        ("fixtures", False),
        ("pyargs", True),
        ("pyargs-startup", True),
        ("pyargs", False),
    ],
)
def test_cancellation_after_alternative_collection(
    tmp_path: Path, collector: str, cancelled: bool
) -> None:
    (tmp_path / "conftest.py").write_text(
        dedent("""
        import os
        import signal
        from collections.abc import Iterator
        from pathlib import Path
        import pytest
        from periodic_junit import PeriodicJUnitXML

        class FirstCollector:
            @pytest.hookimpl(tryfirst=True)
            def pytest_collection(self, session: pytest.Session) -> bool:
                Path('replacement-collected').touch()
                session.perform_collect()
                return True

        def pytest_configure(config: pytest.Config) -> None:
            config.pluginmanager.register(PeriodicJUnitXML('results.xml',
                logger={'info': lambda message: None, 'warning': lambda message: None}),
                'periodic-junit')
            if os.environ['COLLECTOR'] == 'firstresult':
                config.pluginmanager.register(FirstCollector(), 'first-collector')

        def pytest_sessionstart(session: pytest.Session) -> None:
            global active_session
            active_session = session
            Path('session-resource').mkdir()
            if os.environ['COLLECTOR'] == 'pyargs-startup':
                os.kill(os.getpid(), signal.SIGTERM)
                Path('startup-signal-returned').touch()

        def pytest_sessionfinish(session: pytest.Session) -> None:
            Path('session-resource').rmdir()
            Path('session-cleaned').touch()

        def pytest_unconfigure(config: pytest.Config) -> None:
            Path('session-status').write_text(str(active_session.exitstatus))

        @pytest.fixture
        def resource() -> Iterator[None]:
            Path('fixture-started').touch()
            yield
            Path('fixture-cleaned').touch()
        """)
    )
    (tmp_path / "test_child.py").write_text(
        dedent("""
        import os
        import signal
        from pathlib import Path

        if os.environ['COLLECTOR'] == 'fixtures':
            Path('collection-active').touch()
            if os.environ['CANCELLED'] == '1':
                os.kill(os.getpid(), signal.SIGTERM)
                Path('signal-returned').touch()
                os.read(0, 1)

        def test_active(resource) -> None:
            try:
                Path('test-active').touch()
                if os.environ['CANCELLED'] == '1':
                    os.kill(os.getpid(), signal.SIGTERM)
                    Path('signal-returned').touch()
                    os.read(0, 1)
            finally:
                Path('test-unwound').touch()
        """)
    )
    command = [sys.executable, "-m", "pytest", "-q", "-s"]
    if collector.startswith("pyargs"):
        package = tmp_path / "sample_package"
        package.mkdir()
        (package / "__init__.py").write_text(
            dedent("""
            import os
            import signal
            from pathlib import Path

            Path('package-imported').touch()
            if os.environ['CANCELLED'] == '1':
                if os.environ['COLLECTOR'] != 'pyargs-startup':
                    os.kill(os.getpid(), signal.SIGTERM)
                Path('signal-returned').touch()
                os.read(0, 1)
            """)
        )
        (package / "test_child.py").write_text(
            "from pathlib import Path\ndef test_body(resource):\n    Path('test-active').touch()\n"
        )
        command.extend(["--fixtures", "--pyargs", "sample_package.test_child"])
    elif collector == "fixtures":
        command.append("--fixtures")
        command.append("test_child.py")
    else:
        command.append("test_child.py")
    with (tmp_path / "child.log").open("w") as child_output:
        with subprocess.Popen(
            command,
            cwd=tmp_path,
            env=dict(
                _reporter_child_environment(), COLLECTOR=collector, CANCELLED=str(int(cancelled))
            ),
            stdin=subprocess.PIPE,
            stdout=child_output,
            stderr=subprocess.STDOUT,
        ) as process:
            try:
                completed = _wait_until(
                    lambda: process.poll() is not None or (tmp_path / "signal-returned").exists()
                )
                returned_before_release = (tmp_path / "signal-returned").exists()
                cleaned_before_release = (tmp_path / "session-cleaned").exists()
                fixture_cleaned_before_release = (tmp_path / "fixture-cleaned").exists()
            finally:
                try:
                    process.communicate(input=b"x", timeout=_POLL_TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate(timeout=_POLL_TIMEOUT)
    output = (tmp_path / "child.log").read_text()
    assert completed, output
    assert process.returncode == (143 if cancelled and collector == "firstresult" else 0), output
    assert (tmp_path / "session-status").read_text() == ("143" if cancelled else "0"), output
    assert not returned_before_release, output
    assert cleaned_before_release, output
    assert not (tmp_path / "session-resource").exists(), output
    if collector == "firstresult":
        assert (tmp_path / "replacement-collected").exists(), output
        assert (tmp_path / "test-active").exists(), output
        assert (tmp_path / "test-unwound").exists(), output
        assert (tmp_path / "fixture-started").exists(), output
        assert fixture_cleaned_before_release, output
    elif collector == "fixtures":
        assert (tmp_path / "collection-active").exists(), output
        assert not (tmp_path / "test-active").exists(), output
        assert not (tmp_path / "fixture-started").exists(), output
    else:
        assert (tmp_path / "package-imported").exists() == (collector != "pyargs-startup"), output
        assert (tmp_path / "startup-signal-returned").exists() == (collector == "pyargs-startup"), (
            output
        )
        assert not (tmp_path / "test-active").exists(), output
        assert not (tmp_path / "fixture-started").exists(), output


def _make_dummy_config(
    *,
    xml_path: Path | None = None,
    worker_id: str | None = None,
    hang_traceback: bool = False,
) -> SimpleNamespace:
    class _PM:
        def getplugin(self, name: str):
            return None

        def hasplugin(self, name: str) -> bool:
            return False

    opts: dict[str, object] = {}
    if hang_traceback:
        opts["--periodic-hang-traceback"] = True
    if xml_path is not None:
        opts["--periodic-junit-xmlpath"] = str(xml_path)
    attrs: dict[str, object] = {
        "pluginmanager": _PM(),
        "getoption": lambda name, default=None: opts.get(name, default),
    }
    if worker_id is not None:
        attrs["workerinput"] = {"workerid": worker_id}
    return SimpleNamespace(**attrs)


def _watchdog_subprocess_preamble(xml_path: Path, worker_id: str = "gw0") -> str:
    repo_root = Path(__file__).resolve().parents[3]
    return f"""
import ctypes, faulthandler, os, signal, sys, time, types
signal.signal(signal.SIGUSR2, signal.SIG_DFL)
sys.path.insert(0, {str(repo_root / "tests/integration/defs/utils")!r})
sys.path.insert(0, {str(repo_root / "tests")!r})

stub_timeout = types.ModuleType("pytest_timeout")
stub_timeout.Settings = object
stub_timeout.is_debugging = lambda: False
stub_timeout.timeout_timer = lambda item, settings: os._exit(99)
sys.modules["pytest_timeout"] = stub_timeout

import periodic_junit
from periodic_junit import _PytestTimeoutEvidencePlugin

class _PM:
    def getplugin(self, name):
        return None
    def hasplugin(self, name):
        return False

class _Cfg:
    workerinput = {{"workerid": {worker_id!r}}}
    pluginmanager = _PM()
    def getoption(self, name, default=None):
        opts = {{
            "--periodic-hang-traceback": True,
            "--periodic-junit-xmlpath": {str(xml_path)!r},
        }}
        return opts.get(name, default)

cfg = _Cfg()
plugin = _PytestTimeoutEvidencePlugin()
plugin.pytest_configure(cfg)
"""


def _run_gil_watchdog_subprocess(
    tmp_path: Path,
    *,
    hang_fn_name: str,
    before_hang_code: str = "",
) -> tuple[subprocess.CompletedProcess[str], Path]:
    xml_path = tmp_path / "results.xml"
    hang_path = tmp_path / "results.hang_traceback.gw0.txt"
    script = (
        _watchdog_subprocess_preamble(xml_path)
        + f"""
_c_sleep = ctypes.PyDLL(None).sleep
item = types.SimpleNamespace(
    nodeid="pkg/test_gil.py::test_hold_gil",
    config=cfg,
    get_closest_marker=lambda name: None,
)
settings = types.SimpleNamespace(
    timeout=0.4, method="thread", disable_debugger_detection=True, func_only=False
)
plugin.pytest_timeout_set_timer(item, settings)
if periodic_junit._POSIX_TIMER_API is not None:
    assert plugin._c_watchdog._mode == "posix_timer"
else:
    assert plugin._c_watchdog._mode == "faulthandler"
{before_hang_code}
def {hang_fn_name}():
    # PyDLL keeps the GIL held across the native C sleep() call.
    _c_sleep(10)
{hang_fn_name}()
"""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    return proc, hang_path


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX sleep and signals")
@pytest.mark.parametrize(
    "mode",
    [
        "plain",
        pytest.param(
            "clobber_and_cancel",
            marks=pytest.mark.skipif(
                periodic_junit._POSIX_TIMER_API is None,
                reason="POSIX timer isolation requires 64-bit Linux",
            ),
        ),
    ],
)
def test_thread_timeout_c_watchdog_fires_while_gil_is_held(tmp_path: Path, mode: str) -> None:
    """The native watchdog dumps stacks and exits even when native code holds the GIL."""
    before_hang = (
        "faulthandler.dump_traceback_later(0.05, exit=False)\n"
        "faulthandler.cancel_dump_traceback_later()\n"
        if mode == "clobber_and_cancel"
        else ""
    )
    fn_name = (
        "hold_gil_after_inner_faulthandler"
        if mode == "clobber_and_cancel"
        else "hold_gil_in_native_call"
    )
    proc, hang_path = _run_gil_watchdog_subprocess(
        tmp_path,
        hang_fn_name=fn_name,
        before_hang_code=before_hang,
    )
    if periodic_junit._POSIX_TIMER_API is not None:
        assert proc.returncode == -signal.SIGUSR2, proc.stderr
    else:
        assert proc.returncode != 0
        assert "faulthandler fallback" in proc.stderr
    assert hang_path.is_file()
    hang_text = hang_path.read_text(encoding="utf-8")
    if periodic_junit._POSIX_TIMER_API is not None:
        assert "Current thread " in hang_text
    else:
        assert "Timeout (" in hang_text
        assert "Thread 0x" in hang_text
    assert fn_name in hang_text


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX sleep and signals")
def test_thread_timeout_c_watchdog_dumps_under_pytest_fd_capture(tmp_path: Path) -> None:
    """Fallback watchdog dumps reach stderr under pytest --capture=fd when hang files are off."""
    repo_root = Path(__file__).resolve().parents[3]
    conftest = tmp_path / "conftest.py"
    conftest.write_text(
        f"""
import signal, sys
signal.signal(signal.SIGUSR2, signal.SIG_DFL)
sys.path.insert(0, {str(repo_root / "tests/integration/defs/utils")!r})
sys.path.insert(0, {str(repo_root / "tests")!r})
from periodic_junit import register_pytest_timeout_evidence

def pytest_configure(config):
    register_pytest_timeout_evidence(config)
""",
        encoding="utf-8",
    )
    test_file = tmp_path / "test_fd_capture_hang.py"
    test_file.write_text(
        """
import ctypes

_c_sleep = ctypes.PyDLL(None).sleep

def test_gil_hang_under_fd_capture():
    _c_sleep(10)
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--capture=fd",
            "--timeout=0.8",
            "--timeout-method=thread",
            "-o",
            "addopts=",
            str(test_file),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    if periodic_junit._POSIX_TIMER_API is not None:
        assert proc.returncode == -signal.SIGUSR2, (proc.stdout, proc.stderr)
    else:
        assert proc.returncode != 0, (proc.stdout, proc.stderr)
    assert "test_gil_hang_under_fd_capture" in proc.stderr


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="trt_test_alternative.call requires Linux"
)
def test_thread_timeout_does_not_record_hung_subprocess_test_as_passed(tmp_path: Path) -> None:
    """Thread-mode timeout exits via pytest-timeout without recording a hung subprocess test as PASSED."""
    pytest.importorskip("psutil")
    repo_root = Path(__file__).resolve().parents[3]
    xml_path = tmp_path / "results.xml"
    unfinished_path = tmp_path / "unfinished_test.txt"
    child_pid_file = tmp_path / "child.pid"
    conftest = tmp_path / "conftest.py"
    conftest.write_text(
        f"""
import sys, time
sys.path.insert(0, {str(repo_root / "tests/integration/defs/utils")!r})
sys.path.insert(0, {str(repo_root / "tests/integration/defs")!r})
sys.path.insert(0, {str(repo_root / "tests")!r})
import pytest_timeout
import periodic_junit
import trt_test_alternative
from periodic_junit import PeriodicJUnitXML, register_pytest_timeout_evidence

sys.modules.setdefault("defs.trt_test_alternative", trt_test_alternative)
sys.modules.setdefault("integration.defs.trt_test_alternative", trt_test_alternative)

periodic_junit._gil_watchdog_grace = lambda _timeout: 5.0
_orig_timeout_timer = pytest_timeout.timeout_timer

def _delayed_timeout_timer(item, settings):
    time.sleep(0.2)
    return _orig_timeout_timer(item, settings)

pytest_timeout.timeout_timer = _delayed_timeout_timer

def pytest_configure(config):
    register_pytest_timeout_evidence(config)
    reporter = PeriodicJUnitXML(
        {str(xml_path)!r},
        batch_size=1,
        save_unfinished_test=True,
        unfinished_test_path={str(unfinished_path)!r},
        dump_hang_traceback=True,
    )
    config.pluginmanager.register(reporter, "periodic_junit")
""",
        encoding="utf-8",
    )
    test_file = tmp_path / "test_hung_subproc.py"
    test_file.write_text(
        f"""
import trt_test_alternative

def test_hangs_in_subprocess():
    trt_test_alternative.call(
        ["sh", "-c", 'echo "$$" > "$1"; exec sleep 60', "sh", {str(child_pid_file)!r}]
    )
""",
        encoding="utf-8",
    )
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--timeout=1.0",
                "--timeout-method=thread",
                "-o",
                "addopts=",
                str(test_file),
            ],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert proc.returncode != 0, (proc.stdout, proc.stderr)
        assert "TRTLLM_PYTEST_TIMEOUT " in proc.stderr
        assert unfinished_path.is_file()
        assert "test_hangs_in_subprocess" in unfinished_path.read_text(encoding="utf-8")
        if xml_path.is_file():
            root = ET.parse(xml_path).getroot()
            for tc in root.findall(".//testcase"):
                if tc.attrib.get("name") == "test_hangs_in_subprocess":
                    assert tc.find("failure") is not None or tc.find("error") is not None
    finally:
        if child_pid_file.is_file():
            try:
                os.kill(int(child_pid_file.read_text(encoding="utf-8").strip()), signal.SIGKILL)
            except (OSError, ValueError):
                pass


def test_thread_timeout_cancel_disarms_c_watchdog_and_closes_worker_hang_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xml_path = tmp_path / "results.xml"
    hang_path = tmp_path / "results.hang_traceback.gw0.txt"
    armed: list[tuple[float, object]] = []
    cancelled: list[bool] = []
    closed: list[bool] = []

    monkeypatch.setattr(faulthandler, "register", lambda *a, **kw: None)
    monkeypatch.setattr(faulthandler, "unregister", lambda *a, **kw: None)

    stub_timeout = SimpleNamespace(
        __name__="pytest_timeout",
        is_debugging=lambda: False,
        timeout_timer=lambda item, settings: None,
    )
    monkeypatch.setitem(sys.modules, "pytest_timeout", stub_timeout)

    cfg = _make_dummy_config(xml_path=xml_path, worker_id="gw0", hang_traceback=True)
    plugin = _PytestTimeoutEvidencePlugin()
    monkeypatch.setattr(
        plugin._c_watchdog,
        "arm",
        lambda delay, target: (armed.append((delay, target)) or True),
    )
    monkeypatch.setattr(plugin._c_watchdog, "cancel", lambda: cancelled.append(True))
    monkeypatch.setattr(plugin._c_watchdog, "close", lambda: closed.append(True))

    item = SimpleNamespace(
        nodeid="pkg/test_ok.py::test_fast",
        config=cfg,
        get_closest_marker=lambda name: None,
    )
    cancelled_item = False
    try:
        plugin.pytest_configure(cfg)
        assert plugin._worker_hang_file is not None
        assert hang_path.is_file()

        settings = SimpleNamespace(
            timeout=5.0, method="thread", disable_debugger_detection=True, func_only=False
        )
        plugin.pytest_timeout_set_timer(item, settings)
        assert len(armed) == 1
        assert armed[0][0] == pytest.approx(5.5)
        assert armed[0][1] is plugin._worker_hang_file

        item.cancel_timeout()
        cancelled_item = True
        assert cancelled == [True]

        worker_file = plugin._worker_hang_file
    finally:
        if not cancelled_item and hasattr(item, "cancel_timeout"):
            item.cancel_timeout()
        plugin.pytest_unconfigure(cfg)
    assert closed == [True]
    assert plugin._worker_hang_file is None
    assert worker_file.closed


def test_thread_timeout_expire_extends_watchdog_and_respects_debugger_suppression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """expire() extends the watchdog by max(15s, grace) and cancels when a debugger attaches."""
    captured_timers: list[tuple[float, Callable[[], None]]] = []

    class _FakeTimer:
        def __init__(self, interval: float, fn: Callable[[], None]) -> None:
            self.name = ""
            captured_timers.append((interval, fn))

        def start(self) -> None:
            pass

        def cancel(self) -> None:
            pass

        def join(self) -> None:
            pass

    monkeypatch.setattr(threading, "Timer", _FakeTimer)

    events: list[tuple[str, object]] = []
    monkeypatch.setattr(
        periodic_junit,
        "_emit_timeout_event",
        lambda marker, item, attempt, timeout=None: events.append(("emit", timeout)),
    )

    debugging = {"active": False}
    stub_timeout = SimpleNamespace(
        __name__="pytest_timeout",
        is_debugging=lambda: debugging["active"],
        timeout_timer=lambda item, settings: events.append(("timeout_timer", item.nodeid)),
    )
    monkeypatch.setitem(sys.modules, "pytest_timeout", stub_timeout)

    cfg = _make_dummy_config()
    plugin = _PytestTimeoutEvidencePlugin()
    monkeypatch.setattr(
        plugin._c_watchdog,
        "arm",
        lambda delay, target: (events.append(("arm", delay)) or True),
    )
    monkeypatch.setattr(
        plugin._c_watchdog,
        "extend",
        lambda delay: (events.append(("extend", delay)) or True),
    )
    monkeypatch.setattr(plugin._c_watchdog, "cancel", lambda: events.append(("cancel", None)))

    try:
        item = SimpleNamespace(
            nodeid="pkg/test_expire.py::test_cleanup",
            config=cfg,
            get_closest_marker=lambda name: None,
        )
        short_settings = SimpleNamespace(
            timeout=2.0, method="thread", disable_debugger_detection=False, func_only=False
        )
        plugin.pytest_timeout_set_timer(item, short_settings)
        _, expire_fn = captured_timers.pop()
        expire_fn()
        assert events == [
            ("arm", 2.2),
            ("extend", periodic_junit._TIMEOUT_CLEANUP_WATCHDOG_S),
            ("emit", 2.0),
            ("timeout_timer", "pkg/test_expire.py::test_cleanup"),
        ]

        events.clear()
        long_settings = SimpleNamespace(
            timeout=600.0, method="thread", disable_debugger_detection=False, func_only=False
        )
        plugin.pytest_timeout_set_timer(item, long_settings)
        _, expire_fn = captured_timers.pop()
        expire_fn()
        assert events == [
            ("arm", 660.0),
            ("extend", 60.0),
            ("emit", 600.0),
            ("timeout_timer", "pkg/test_expire.py::test_cleanup"),
        ]

        events.clear()
        plugin.pytest_timeout_set_timer(item, short_settings)
        _, expire_fn = captured_timers.pop()
        debugging["active"] = True
        expire_fn()
        assert events == [
            ("arm", 2.2),
            ("cancel", None),
        ]
    finally:
        plugin.pytest_unconfigure(cfg)


@pytest.mark.skipif(not hasattr(signal, "SIGUSR2"), reason="requires POSIX SIGUSR2")
def test_native_watchdog_falls_back_when_sigusr2_has_custom_handler(
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Preserve custom SIGUSR2 handlers by falling back to faulthandler's timer."""
    armed: list[tuple[float, object, bool]] = []
    cancelled: list[bool] = []
    monkeypatch.setattr(
        faulthandler,
        "dump_traceback_later",
        lambda timeout, repeat=False, file=sys.stderr, exit=False: armed.append(
            (timeout, file, exit)
        ),
    )
    monkeypatch.setattr(
        faulthandler,
        "cancel_dump_traceback_later",
        lambda: cancelled.append(True),
    )

    prev = signal.getsignal(signal.SIGUSR2)
    custom = lambda signum, frame: None  # noqa: E731
    signal.signal(signal.SIGUSR2, custom)
    wd = periodic_junit._NativeWatchdog()
    try:
        assert wd.arm(3.0, 2)
        assert wd._timer_ref[0] is None
        assert armed == [(3.0, 2, True)]
        assert wd.extend(15.0)
        assert armed == [(3.0, 2, True), (15.0, 2, True)]
        wd.cancel()
        assert cancelled == [True]
        assert signal.getsignal(signal.SIGUSR2) is custom
    finally:
        wd.close()
        signal.signal(signal.SIGUSR2, prev)
    assert "faulthandler fallback" in capfd.readouterr().err


@pytest.mark.skipif(not hasattr(signal, "SIGUSR2"), reason="requires POSIX SIGUSR2")
def test_native_watchdog_logs_posix_error_and_falls_back_to_faulthandler(
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """POSIX timer creation failure unregisters SIGUSR2, logs errno, and falls back."""
    armed: list[tuple[float, object, bool]] = []
    sig_events: list[tuple[str, int]] = []
    monkeypatch.setattr(
        faulthandler,
        "dump_traceback_later",
        lambda timeout, repeat=False, file=sys.stderr, exit=False: armed.append(
            (timeout, file, exit)
        ),
    )
    monkeypatch.setattr(faulthandler, "cancel_dump_traceback_later", lambda: None)
    monkeypatch.setattr(
        faulthandler,
        "register",
        lambda signum, *a, **kw: sig_events.append(("register", signum)),
    )
    monkeypatch.setattr(
        faulthandler,
        "unregister",
        lambda signum: sig_events.append(("unregister", signum)),
    )

    def _fail_create(clockid, sevp, timer_id_ptr):
        ctypes.set_errno(12)
        return -1

    monkeypatch.setattr(
        periodic_junit,
        "_POSIX_TIMER_API",
        (_fail_create, lambda *a: 0, lambda *a: 0),
    )
    prev = signal.getsignal(signal.SIGUSR2)
    signal.signal(signal.SIGUSR2, signal.SIG_DFL)
    wd = periodic_junit._NativeWatchdog()
    try:
        assert wd.arm(2.0, 2)
        assert wd._mode == "faulthandler"
        assert armed == [(2.0, 2, True)]
        assert sig_events == [
            ("register", signal.SIGUSR2),
            ("unregister", signal.SIGUSR2),
        ]
    finally:
        wd.close()
        signal.signal(signal.SIGUSR2, prev)
    err = capfd.readouterr().err
    assert "timer_create failed" in err
    assert "errno=12" in err


@pytest.mark.skipif(not hasattr(signal, "SIGUSR2"), reason="requires POSIX SIGUSR2")
def test_thread_timeout_c_watchdog_cancel_prevents_signal_past_deadline(tmp_path: Path) -> None:
    """Real watchdog cancellation keeps the process alive past the cancelled deadline."""
    xml_path = tmp_path / "results.xml"
    script = (
        _watchdog_subprocess_preamble(xml_path)
        + """
try:
    item = types.SimpleNamespace(
        nodeid="pkg/test_ok.py::test_cancelled",
        config=cfg,
        get_closest_marker=lambda name: None,
    )
    settings = types.SimpleNamespace(
        timeout=0.5, method="thread", disable_debugger_detection=True, func_only=False
    )
    plugin.pytest_timeout_set_timer(item, settings)
    if periodic_junit._POSIX_TIMER_API is not None:
        assert plugin._c_watchdog._mode == "posix_timer"
    item.cancel_timeout()
    time.sleep(0.85)
    assert not faulthandler.unregister(signal.SIGUSR2)
finally:
    plugin.pytest_unconfigure(cfg)
"""
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)


@pytest.mark.skipif(not hasattr(signal, "SIGUSR2"), reason="requires POSIX SIGUSR2")
def test_native_watchdog_posix_timer_handles_zero_id_and_disarms_before_unregister(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POSIX timer backend supports timer_t == 0 and disarms/deletes before unregistering."""
    events: list[tuple[str, object]] = []
    assert ctypes.sizeof(periodic_junit._SigEvent) == 64

    def _fake_create(clockid, sevp, timer_id_ptr):
        sev = sevp._obj
        events.append(("create", (clockid, sev.sigev_signo, sev.sigev_notify)))
        timer_id_ptr._obj.value = 0
        return 0

    def _fake_settime(timer_id, flags, spec_ptr, old_ptr):
        spec = spec_ptr._obj
        events.append(("settime", (timer_id.value, spec.it_value.tv_sec, spec.it_value.tv_nsec)))
        return 0

    def _fake_delete(timer_id):
        events.append(("delete", timer_id.value))
        return 0

    monkeypatch.setattr(
        periodic_junit, "_POSIX_TIMER_API", (_fake_create, _fake_settime, _fake_delete)
    )
    monkeypatch.setattr(
        faulthandler, "register", lambda *a, **kw: events.append(("register", a[0]))
    )
    monkeypatch.setattr(
        faulthandler, "unregister", lambda signum: events.append(("unregister", signum))
    )

    prev = signal.getsignal(signal.SIGUSR2)
    signal.signal(signal.SIGUSR2, signal.SIG_DFL)
    wd = periodic_junit._NativeWatchdog()
    try:
        assert wd.arm(1.5, 2)
        assert wd._mode == "posix_timer"
        assert wd.extend(15.0)
        events.clear()
        wd.cancel()
        assert [ev[0] for ev in events] == ["settime", "unregister"]
        assert events[0] == ("settime", (None, 0, 0))

        events.clear()
        assert wd.arm(2.0, 2)
        assert any(ev == ("settime", (None, 2, 0)) for ev in events)
        assert all(ev[0] != "create" for ev in events)

        events.clear()
        wd.close()
        assert events == [("delete", None), ("unregister", signal.SIGUSR2)]

        events.clear()
        assert wd.arm(3.0, 2)
        wd._reset_after_fork()
        assert wd._timer_ref[0] is None
        assert all(ev[0] != "delete" for ev in events)
    finally:
        wd.close()
        signal.signal(signal.SIGUSR2, prev)


def test_hang_traceback_paths_isolate_controller_and_xdist_workers(tmp_path: Path) -> None:
    """Controller, xdist workers, and distinct XML stems write to separate hang files."""
    main_xml = tmp_path / "results.xml"
    parallel_xml = tmp_path / "parallel-sub-results.xml.intermediate"
    assert periodic_junit._config_hang_traceback_path(
        _make_dummy_config(xml_path=main_xml, hang_traceback=True)
    ) == str(tmp_path / "results.hang_traceback.txt")
    assert periodic_junit._config_hang_traceback_path(
        _make_dummy_config(xml_path=parallel_xml, worker_id="gw0", hang_traceback=True)
    ) == str(tmp_path / "parallel-sub-results.xml.hang_traceback.gw0.txt")
    assert periodic_junit._config_hang_traceback_path(
        _make_dummy_config(xml_path=parallel_xml, worker_id="gw1", hang_traceback=True)
    ) == str(tmp_path / "parallel-sub-results.xml.hang_traceback.gw1.txt")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX os.fork")
def test_forked_child_unregisters_hang_dump_and_skips_parent_sigterm_handler(
    tmp_path: Path,
) -> None:
    """Forked children do not write to the parent's hang file or run its SIGTERM reporter."""
    repo_root = Path(__file__).resolve().parents[3]
    xml_path = tmp_path / "results.xml"
    hang_path = tmp_path / "results.hang_traceback.txt"
    script = f"""
import os, signal, sys
import pytest
sys.path.insert(0, {str(repo_root / "tests/integration/defs/utils")!r})
sys.path.insert(0, {str(repo_root / "tests")!r})
from periodic_junit import PeriodicJUnitXML

reporter = PeriodicJUnitXML({str(xml_path)!r}, dump_hang_traceback=True)
config = pytest.Config.fromdictargs({{}}, ["-c", os.devnull, "--noconftest"])
reporter.pytest_configure(config)
reporter.pending_reports.append(
    pytest.TestReport(
        nodeid="pkg/test_ok.py::test_pending",
        location=("pkg/test_ok.py", 1, "test_pending"),
        keywords={{}},
        outcome="passed",
        longrepr=None,
        when="call",
    )
)

pid = os.fork()
if pid == 0:
    signal.raise_signal(signal.SIGTERM)
    os._exit(0)

_, status = os.waitpid(pid, 0)
assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGTERM, status
config._ensure_unconfigure()
if reporter._hang_file is not None:
    reporter._hang_file.close()
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert hang_path.is_file()
    assert hang_path.read_text(encoding="utf-8") == ""
    assert not xml_path.exists()
    assert "Saving test results" not in proc.stdout
