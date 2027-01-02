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
import os
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from io import StringIO
from pathlib import Path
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
    reporter._generate_report()
    reporter.pytest_runtest_logstart(nodeid, None)

    # A retry must invalidate the published result before setup can crash.
    cases = list(ET.parse(reporter.xmlpath).getroot().iter("testcase"))
    assert cases and all(case.get("unfinished_test") == "1" for case in cases)
    reporter._generate_report()

    unfinished = tmp_path / "unfinished_test.txt"
    assert nodeid in unfinished.read_text().splitlines()
    _complete_test(reporter, nodeid)
    reporter._generate_report()
    assert unfinished.read_text() == ""
    cases = list(ET.parse(reporter.xmlpath).getroot().iter("testcase"))
    assert [(case.get("classname"), case.get("name")) for case in cases] == [
        ("test_example", "test_retry"),
        ("test_example", "test_retry"),
    ]
    assert all(case.get("unfinished_test") is None for case in cases)


@pytest.mark.parametrize("error", [None, OSError("XML write failed"), RuntimeError("XML failed")])
def test_retry_report_failure_keeps_tracking_and_separate_timing(
    unfinished_reporter: PeriodicJUnitXML,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception | None,
) -> None:
    reporter = unfinished_reporter
    nodeid = "test_example.py::test_retry"
    reporter.pytest_runtest_logstart(nodeid, None)
    _complete_test(reporter, nodeid)
    reporter._generate_report()
    previous = reporter._file_io_seconds["unfinished_start"]
    warnings = []
    reporter.logger["warning"] = warnings.append
    clock = [0.0]
    generate = reporter._generate_report

    def report():
        clock[0] += 7.0
        if error is not None:
            raise error
        generate()

    monkeypatch.setattr(periodic_junit.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(reporter, "_generate_report", report)
    reporter.pytest_runtest_logstart(nodeid, None)

    assert reporter._file_io_seconds["unfinished_start"] == previous
    assert nodeid in (tmp_path / "unfinished_test.txt").read_text().splitlines()
    assert nodeid in reporter._active_nodeids
    cases = list(ET.parse(reporter.xmlpath).iter("testcase"))
    assert cases and all(tc.get("unfinished_test") == "1" for tc in cases)
    assert not list(tmp_path.glob("*.tmp"))
    if error is None:
        assert warnings == []
    else:
        assert warnings == [f"Error generating retry report: {error}"]


@pytest.mark.parametrize("mangler", [None, lambda nodeid: []], ids=["unavailable", "empty"])
def test_retry_report_fallback_handles_unavailable_test_address(
    unfinished_reporter: PeriodicJUnitXML,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mangler: Callable[[str], list[str]] | None,
) -> None:
    reporter = unfinished_reporter
    nodeid = "test_example.py::test_retry"
    reporter.pytest_runtest_logstart(nodeid, None)
    _complete_test(reporter, nodeid)
    reporter._generate_report()
    previous = Path(reporter.xmlpath).read_bytes()
    warnings = []
    reporter.logger["warning"] = warnings.append
    monkeypatch.setattr(periodic_junit, "mangle_test_address", mangler)

    reporter.pytest_runtest_logstart(nodeid, None)

    assert Path(reporter.xmlpath).read_bytes() == previous
    assert nodeid in (tmp_path / "unfinished_test.txt").read_text().splitlines()
    assert nodeid in reporter._active_nodeids
    assert not list(tmp_path.glob("*.tmp"))
    assert any("Error generating retry report:" in message for message in warnings)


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
import os, signal, sys, types
import pytest
sys.path.insert(0, {str(repo_root / "tests/integration/defs/utils")!r})
sys.path.insert(0, {str(repo_root / "tests")!r})
from periodic_junit import PeriodicJUnitXML

reporter = PeriodicJUnitXML({str(xml_path)!r}, dump_hang_traceback=True)
reporter.pytest_configure(types.SimpleNamespace(option=types.SimpleNamespace()))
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
