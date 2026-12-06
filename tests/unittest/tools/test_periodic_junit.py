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

import faulthandler
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
from io import StringIO
from pathlib import Path
from typing import Callable

import pytest
from _pytest.reports import TestReport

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
    (tmp_path / "conftest.py").write_text(
        "import json, os, signal, subprocess, time\n"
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
        "    replace(source, destination)\n"
        "    if is_xml:\n"
        "        counts['publications'] += 1\n"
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
        "def pytest_sessionfinish(session):\n"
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
        "def test_one():\n    pass\n"
        + ("def test_two():\n    pass\n" if scenario == "checkpoint" else "")
    )
    helper_root = Path(__file__).resolve().parents[2] / "integration" / "defs" / "utils"
    tests_root = Path(__file__).resolve().parents[2]
    environment = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(helper_root), str(tests_root))),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
        PYTEST_PLUGINS="",
        PROGRESS_SNAPSHOT_SCRIPT=str(
            Path(__file__).resolve().parents[3] / "jenkins/scripts/progress_snapshot.sh"
        ),
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "test_child.py"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=_POLL_TIMEOUT,
    )
    assert result.returncode == (143 if scenario in {"interrupt", "staging"} else 0), (
        result.stdout + result.stderr
    )
    assert json.loads((tmp_path / "writes.json").read_text()) == {
        "attempts": expected_attempts,
        "publications": expected_publications,
    }
    report_path = tmp_path / report_relative
    names = {case.get("name") for case in ET.parse(report_path).iter("testcase")}
    expected_names = {"test_one"}
    if scenario == "late":
        expected_names.add("test_late")
    elif scenario == "checkpoint":
        expected_names.add("test_two")
    assert names == expected_names
    if scenario in {"interrupt", "staging"}:
        assert (tmp_path / "interrupted-writer").exists()
    if scenario == "interrupt":
        assert ET.parse(report_path).find("testsuite[@time='9.999']") is not None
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
        "def warning(message):\n"
        "    print(message, flush=True)\n"
        "    if os.environ['INTERRUPTION_POINT'].startswith('teardown') and 'Received ' in message:\n"
        "        Path('teardown-signal-observed').touch()\n"
        "    if os.environ['REPEAT_SIGNAL'].startswith('handler-ready') and 'Received ' in message:\n"
        "        Path(os.environ['REPEAT_SIGNAL']).touch()\n"
        "        signal.pause()\n"
        "def pytest_configure(config):\n"
        "    if os.environ['INTERRUPTION_POINT'] == 'teardown-failure':\n"
        "        from scripts.beam_component_qa import QaReport\n"
        "        config.pluginmanager.register(QaReport(Path.cwd()), 'qa-report')\n"
        "    batch_size = 10 if os.environ['INTERRUPTION_POINT'].startswith('sessionfinish') else 1\n"
        "    reporter = PeriodicJUnitXML('results.xml', batch_size=batch_size, "
        "save_unfinished_test=True, dump_hang_traceback=True, logger={'warning': warning})\n"
        "    config.pluginmanager.register(reporter, 'periodic-junit')\n"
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
        "        while not Path('begin-teardown-wait').exists():\n"
        "            assert time.monotonic() < deadline\n"
        "            time.sleep(0.01)\n"
        "        Path('teardown-wait-entered').touch()\n"
        "        while request.session.exitstatus != 143:\n"
        "            assert time.monotonic() < deadline\n"
        "            time.sleep(0.01)\n"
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
