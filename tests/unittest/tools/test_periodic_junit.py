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

import ctypes
import faulthandler
import importlib.util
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
from periodic_junit import PeriodicJUnitXML, _PytestTimeoutEvidencePlugin, report_test_timeout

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


def _pid_is_live(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            state = stat_path.read_text().rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError):
            return False
        return state != "Z"
    return True


def _run_gil_watchdog_subprocess(
    tmp_path: Path,
    *,
    hang_fn_name: str,
    before_hang_code: str = "",
) -> tuple[subprocess.CompletedProcess[str], Path]:
    repo_root = Path(__file__).resolve().parents[3]
    xml_path = tmp_path / "results.xml"
    hang_path = tmp_path / "hang_traceback.txt"
    script = f"""
import ctypes, faulthandler, os, signal, sys, types
signal.signal(signal.SIGUSR2, signal.SIG_DFL)
sys.path.insert(0, {str(repo_root / "tests/integration/defs/utils")!r})
sys.path.insert(0, {str(repo_root / "tests")!r})

stub_timeout = types.ModuleType("pytest_timeout")
stub_timeout.Settings = object
stub_timeout.is_debugging = lambda: False
stub_timeout.timeout_timer = lambda item, settings: os._exit(99)
sys.modules["pytest_timeout"] = stub_timeout

from periodic_junit import _PytestTimeoutEvidencePlugin

class _PM:
    def getplugin(self, name):
        return None
    def hasplugin(self, name):
        return False

class _Cfg:
    workerinput = {{"workerid": "gw0"}}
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
item = types.SimpleNamespace(
    nodeid="pkg/test_gil.py::test_hold_gil",
    config=cfg,
    get_closest_marker=lambda name: None,
)
settings = types.SimpleNamespace(
    timeout=0.25, method="thread", disable_debugger_detection=True, func_only=False
)
plugin.pytest_timeout_set_timer(item, settings)
if sys.platform.startswith("linux") and ctypes.sizeof(ctypes.c_void_p) == 8:
    assert plugin._c_watchdog._mode == "posix_timer"
    assert plugin._c_watchdog._proc_ref[0] is None
{before_hang_code}
def {hang_fn_name}():
    # PyDLL keeps the GIL held across the native C sleep() call.
    ctypes.PyDLL(None).sleep(10)
{hang_fn_name}()
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    return proc, hang_path


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX sleep and signals")
def test_thread_timeout_c_watchdog_fires_while_gil_is_held(tmp_path: Path) -> None:
    """The C faulthandler watchdog dumps stacks and exits even when native code holds the GIL."""
    proc, hang_path = _run_gil_watchdog_subprocess(tmp_path, hang_fn_name="hold_gil_in_native_call")
    assert proc.returncode == -signal.SIGUSR2
    assert hang_path.is_file()
    hang_text = hang_path.read_text(encoding="utf-8")
    assert "Current thread " in hang_text
    assert "hold_gil_in_native_call" in hang_text


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX sleep and signals")
@pytest.mark.parametrize("cancel_inner", [True, False])
def test_thread_timeout_c_watchdog_survives_faulthandler_clobber_and_cancel(
    tmp_path: Path, cancel_inner: bool
) -> None:
    """Tests that arm or cancel faulthandler.dump_traceback_later do not disarm the fatal watchdog."""
    cancel_stmt = "faulthandler.cancel_dump_traceback_later()\n" if cancel_inner else ""
    before_hang = (
        "# Simulate assert_no_cuda_sync replacing and optionally cancelling faulthandler.\n"
        "faulthandler.dump_traceback_later(0.05, exit=False)\n"
        f"{cancel_stmt}"
    )
    proc, hang_path = _run_gil_watchdog_subprocess(
        tmp_path,
        hang_fn_name="hold_gil_after_inner_faulthandler",
        before_hang_code=before_hang,
    )
    assert proc.returncode == -signal.SIGUSR2
    assert hang_path.is_file()
    hang_text = hang_path.read_text(encoding="utf-8")
    assert "Current thread " in hang_text
    assert "hold_gil_after_inner_faulthandler" in hang_text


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

def test_gil_hang_under_fd_capture():
    ctypes.PyDLL(None).sleep(10)
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--capture=fd",
            "--timeout=0.3",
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
    assert proc.returncode == -signal.SIGUSR2, (proc.stdout, proc.stderr)
    assert "test_gil_hang_under_fd_capture" in proc.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX process groups")
def test_thread_timeout_cleans_up_active_subprocess_tree_before_os_exit(tmp_path: Path) -> None:
    """Thread-mode timeout terminates tracked subprocess sessions before os._exit()."""
    repo_root = Path(__file__).resolve().parents[3]
    child_pid_file = tmp_path / "child.pid"
    grandchild_pid_file = tmp_path / "grandchild.pid"
    ready_file = tmp_path / "ready"
    script = f"""
import os, pathlib, subprocess, sys, time, types
sys.path.insert(0, {str(repo_root / "tests/integration/defs/utils")!r})
sys.path.insert(0, {str(repo_root / "tests/integration/defs")!r})
sys.path.insert(0, {str(repo_root / "tests")!r})

import trt_test_alternative
if not hasattr(trt_test_alternative, "Popen"):
    trt_test_alternative.Popen = subprocess.Popen

stub_timeout = types.ModuleType("pytest_timeout")
stub_timeout.Settings = object
stub_timeout.is_debugging = lambda: False
stub_timeout.timeout_timer = lambda item, settings: os._exit(1)
sys.modules["pytest_timeout"] = stub_timeout

from periodic_junit import _PytestTimeoutEvidencePlugin

class _PM:
    def getplugin(self, name):
        return None
    def hasplugin(self, name):
        return False

class _Cfg:
    pluginmanager = _PM()
    def getoption(self, name, default=None):
        return default

cfg = _Cfg()
plugin = _PytestTimeoutEvidencePlugin()
item = types.SimpleNamespace(
    nodeid="pkg/test_outer.py::test_timeout",
    config=cfg,
    get_closest_marker=lambda name: None,
)
settings = types.SimpleNamespace(
    timeout=0.35, method="thread", disable_debugger_detection=True, func_only=False
)

child_code = (
    "import os, pathlib, subprocess, sys, time\\n"
    f"pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid()))\\n"
    "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\\n"
    f"pathlib.Path({str(grandchild_pid_file)!r}).write_text(str(gc.pid))\\n"
    f"pathlib.Path({str(ready_file)!r}).write_text('ready')\\n"
    "time.sleep(60)\\n"
)

with trt_test_alternative.popen([sys.executable, "-c", child_code], start_new_session=True) as p:
    deadline = time.monotonic() + 5.0
    while not pathlib.Path({str(ready_file)!r}).exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert pathlib.Path({str(ready_file)!r}).exists(), "child did not become ready"
    plugin.pytest_timeout_set_timer(item, settings)
    p.wait()
    time.sleep(5)
"""
    pids: list[int] = []
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert proc.returncode == 1, proc.stderr
        assert "TRTLLM_PYTEST_TIMEOUT " in proc.stderr
        assert child_pid_file.is_file()
        child_pid = int(child_pid_file.read_text().strip())
        pids.append(child_pid)
        assert _wait_until(lambda: not _pid_is_live(child_pid), timeout=5.0)
        if grandchild_pid_file.is_file():
            grandchild_pid = int(grandchild_pid_file.read_text().strip())
            pids.append(grandchild_pid)
            assert _wait_until(lambda: not _pid_is_live(grandchild_pid), timeout=5.0)
    finally:
        for pid_file in (child_pid_file, grandchild_pid_file):
            if pid_file.is_file():
                try:
                    pids.append(int(pid_file.read_text().strip()))
                except ValueError:
                    pass
        for pid in set(pids):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def test_thread_timeout_cancel_disarms_c_watchdog_and_closes_worker_hang_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xml_path = tmp_path / "results.xml"
    hang_path = tmp_path / "hang_traceback.txt"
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

    class _PM:
        def getplugin(self, name: str):
            return None

        def hasplugin(self, name: str) -> bool:
            return False

    class _Cfg:
        workerinput = {"workerid": "gw0"}
        pluginmanager = _PM()

        def getoption(self, name: str, default: object | None = None) -> object | None:
            opts = {
                "--periodic-hang-traceback": True,
                "--periodic-junit-xmlpath": str(xml_path),
            }
            return opts.get(name, default)

    cfg = _Cfg()
    plugin = _PytestTimeoutEvidencePlugin()
    monkeypatch.setattr(
        plugin._c_watchdog,
        "arm",
        lambda delay, target: (armed.append((delay, target)) or True),
    )
    monkeypatch.setattr(plugin._c_watchdog, "cancel", lambda: cancelled.append(True))
    monkeypatch.setattr(plugin._c_watchdog, "close", lambda: closed.append(True))

    plugin.pytest_configure(cfg)
    assert plugin._worker_hang_file is not None
    assert hang_path.is_file()

    item = SimpleNamespace(
        nodeid="pkg/test_ok.py::test_fast",
        config=cfg,
        get_closest_marker=lambda name: None,
    )
    settings = SimpleNamespace(
        timeout=5.0, method="thread", disable_debugger_detection=True, func_only=False
    )
    plugin.pytest_timeout_set_timer(item, settings)
    assert len(armed) == 1
    assert armed[0][0] > 5.0
    assert armed[0][1] is plugin._worker_hang_file

    item.cancel_timeout()
    assert cancelled == [True]

    worker_file = plugin._worker_hang_file
    plugin.pytest_unconfigure(cfg)
    assert closed == [True]
    assert plugin._worker_hang_file is None
    assert worker_file.closed


def test_thread_timeout_expire_extends_watchdog_and_respects_debugger_suppression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """expire() extends the watchdog during cleanup and cancels it when a debugger attaches."""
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
    monkeypatch.setattr(
        periodic_junit,
        "_cleanup_active_subprocesses",
        lambda *, block_new=True: events.append(("cleanup", block_new)),
    )

    debugging = {"active": False}
    stub_timeout = SimpleNamespace(
        __name__="pytest_timeout",
        is_debugging=lambda: debugging["active"],
        timeout_timer=lambda item, settings: events.append(("timeout_timer", item.nodeid)),
    )
    monkeypatch.setitem(sys.modules, "pytest_timeout", stub_timeout)

    class _PM:
        def getplugin(self, name: str):
            return None

        def hasplugin(self, name: str) -> bool:
            return False

    cfg = SimpleNamespace(pluginmanager=_PM(), getoption=lambda name, default=None: default)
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
        settings = SimpleNamespace(
            timeout=2.0, method="thread", disable_debugger_detection=False, func_only=False
        )
        plugin.pytest_timeout_set_timer(item, settings)
        _, expire_fn = captured_timers.pop()
        expire_fn()
        assert events == [
            ("arm", 2.2),
            ("extend", periodic_junit._TIMEOUT_CLEANUP_WATCHDOG_S),
            ("emit", 2.0),
            ("cleanup", True),
            ("timeout_timer", "pkg/test_expire.py::test_cleanup"),
        ]

        events.clear()
        plugin.pytest_timeout_set_timer(item, settings)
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
def test_process_watchdog_falls_back_when_sigusr2_has_custom_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom SIGUSR2 handlers are preserved by falling back to faulthandler's timer."""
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
    wd = periodic_junit._ProcessWatchdog()
    try:
        assert wd.arm(3.0, 2)
        assert wd._timer_ref[0] is None
        assert wd._proc_ref[0] is None
        assert armed == [(3.0, 2, True)]
        assert wd.extend(15.0)
        assert armed == [(3.0, 2, True), (15.0, 2, True)]
        wd.cancel()
        assert cancelled == [True]
        assert signal.getsignal(signal.SIGUSR2) is custom
    finally:
        wd.close()
        signal.signal(signal.SIGUSR2, prev)


@pytest.mark.skipif(not hasattr(signal, "SIGUSR2"), reason="requires POSIX SIGUSR2")
def test_thread_timeout_c_watchdog_cancel_prevents_signal_past_deadline(tmp_path: Path) -> None:
    """Real watchdog cancellation keeps the process alive past the cancelled deadline."""
    repo_root = Path(__file__).resolve().parents[3]
    xml_path = tmp_path / "results.xml"
    script = f"""
import ctypes, os, signal, sys, time, types
signal.signal(signal.SIGUSR2, signal.SIG_DFL)
sys.path.insert(0, {str(repo_root / "tests/integration/defs/utils")!r})
sys.path.insert(0, {str(repo_root / "tests")!r})

stub_timeout = types.ModuleType("pytest_timeout")
stub_timeout.Settings = object
stub_timeout.is_debugging = lambda: False
stub_timeout.timeout_timer = lambda item, settings: os._exit(99)
sys.modules["pytest_timeout"] = stub_timeout

from periodic_junit import _PytestTimeoutEvidencePlugin

class _PM:
    def getplugin(self, name):
        return None
    def hasplugin(self, name):
        return False

class _Cfg:
    workerinput = {{"workerid": "gw0"}}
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
item = types.SimpleNamespace(
    nodeid="pkg/test_ok.py::test_cancelled",
    config=cfg,
    get_closest_marker=lambda name: None,
)
settings = types.SimpleNamespace(
    timeout=0.2, method="thread", disable_debugger_detection=True, func_only=False
)
plugin.pytest_timeout_set_timer(item, settings)
if sys.platform.startswith("linux") and ctypes.sizeof(ctypes.c_void_p) == 8:
    assert plugin._c_watchdog._mode == "posix_timer"
    assert plugin._c_watchdog._proc_ref[0] is None
item.cancel_timeout()
time.sleep(0.55)
assert signal.getsignal(signal.SIGUSR2) == signal.SIG_DFL
plugin.pytest_unconfigure(cfg)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)


@pytest.mark.skipif(not hasattr(signal, "SIGUSR2"), reason="requires POSIX SIGUSR2")
def test_process_watchdog_helper_cancel_ack_and_unresponsive_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Process-mode cancel waits for helper ACK and kills unresponsive helpers before return."""
    repo_root = Path(__file__).resolve().parents[3]
    helper_pid_file = tmp_path / "helper.pid"
    script = f"""
import pathlib, signal, sys, time
signal.signal(signal.SIGUSR2, signal.SIG_DFL)
sys.path.insert(0, {str(repo_root / "tests/integration/defs/utils")!r})
sys.path.insert(0, {str(repo_root / "tests")!r})
import periodic_junit

wd = periodic_junit._ProcessWatchdog(use_posix_timer=False)
try:
    assert wd.arm(0.25, 2)
    assert wd._mode == "process"
    proc = wd._proc_ref[0]
    assert proc is not None
    pathlib.Path({str(helper_pid_file)!r}).write_text(str(proc.pid), encoding="utf-8")
    wd.cancel()
    assert proc.poll() is None
    time.sleep(0.45)
finally:
    wd.close()
assert signal.getsignal(signal.SIGUSR2) == signal.SIG_DFL
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    helper_pid = int(helper_pid_file.read_text(encoding="utf-8").strip())
    assert _wait_until(lambda: not _pid_is_live(helper_pid), timeout=5.0)

    events: list[str] = []
    orig_unregister = faulthandler.unregister

    prev = signal.getsignal(signal.SIGUSR2)
    signal.signal(signal.SIGUSR2, signal.SIG_DFL)
    wd = periodic_junit._ProcessWatchdog(use_posix_timer=False)
    try:
        assert wd.arm(5.0, 2)
        helper = wd._proc_ref[0]
        assert helper is not None

        def _track_unregister(signum: int) -> bool:
            assert helper.poll() is not None
            events.append("unregister")
            return orig_unregister(signum)

        monkeypatch.setattr(faulthandler, "unregister", _track_unregister)

        def _fail_ack(*args, **kwargs) -> bool:
            events.append("ack_timeout")
            return False

        monkeypatch.setattr(wd, "_wait_for_cancel_ack_locked", _fail_ack)
        wd.cancel()
        assert helper.poll() is not None
        assert wd._proc_ref[0] is None
        assert events == ["ack_timeout", "unregister"]
    finally:
        wd.close()
        signal.signal(signal.SIGUSR2, prev)


@pytest.mark.skipif(not hasattr(signal, "SIGUSR2"), reason="requires POSIX SIGUSR2")
def test_process_watchdog_posix_timer_handles_zero_id_and_disarms_before_unregister(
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
    wd = periodic_junit._ProcessWatchdog(use_posix_timer=True)
    try:
        assert wd.arm(1.5, 2)
        assert wd._mode == "posix_timer"
        assert wd._proc_ref[0] is None
        assert wd.extend(15.0)
        wd.cancel()
        assert wd.arm(2.0, 2)
        wd.close()
        assert events == [
            ("register", signal.SIGUSR2),
            ("create", (time.CLOCK_MONOTONIC, int(signal.SIGUSR2), 0)),
            ("settime", (None, 1, 500_000_000)),
            ("settime", (None, 15, 0)),
            ("settime", (None, 0, 0)),
            ("unregister", signal.SIGUSR2),
            ("register", signal.SIGUSR2),
            ("settime", (None, 2, 0)),
            ("delete", None),
            ("unregister", signal.SIGUSR2),
        ]

        events.clear()
        assert wd.arm(3.0, 2)
        wd._reset_after_fork()
        assert wd._timer_ref[0] is None
        assert all(ev[0] != "delete" for ev in events)
    finally:
        wd.close()
        signal.signal(signal.SIGUSR2, prev)


def test_trt_test_alternative_check_output_registration_and_spawn_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """check_output stays registered through cleanup and respects timeout spawn blocking."""
    repo_root = Path(__file__).resolve().parents[3]
    mod_path = repo_root / "tests/integration/defs/trt_test_alternative.py"
    spec = importlib.util.spec_from_file_location("trt_test_alternative_unit", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _FakeProc:
        def __init__(self, *args, **kwargs) -> None:
            self.pid = 987654
            self.args = args[0] if args else kwargs.get("args", [])

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def communicate(self, input=None, timeout=None):
            return (b"ok", b"")

        def poll(self):
            return 0

    observed: list[tuple[bool, bool]] = []

    def _fake_cleanup(proc, start_new_session=False, only_descendants=False):
        observed.append((proc.pid in mod._ACTIVE_PROCESSES, only_descendants))

    monkeypatch.setattr(mod, "Popen", _FakeProc, raising=False)
    monkeypatch.setattr(mod, "cleanup_process_tree", _fake_cleanup, raising=False)

    out = mod.check_output(["echo", "ok"], start_new_session=True)
    assert out == "ok"
    assert observed == [(True, True)]
    assert 987654 not in mod._ACTIVE_PROCESSES

    def _raising_cleanup(proc, start_new_session=False, only_descendants=False):
        observed.append((proc.pid in mod._ACTIVE_PROCESSES, only_descendants))
        raise RuntimeError("cleanup boom")

    observed.clear()
    monkeypatch.setattr(mod, "cleanup_process_tree", _raising_cleanup, raising=False)
    with pytest.raises(RuntimeError, match="cleanup boom"):
        mod.check_output(["echo", "ok"], start_new_session=True)
    assert observed == [(True, True)]
    assert 987654 not in mod._ACTIVE_PROCESSES

    monkeypatch.setattr(mod, "_BLOCK_NEW_PROCESSES", True)
    with pytest.raises(RuntimeError, match="terminating after timeout"):
        with mod.popen(["echo", "blocked"]):
            pass
    with pytest.raises(RuntimeError, match="terminating after timeout"):
        mod.check_output(["echo", "blocked"])


def test_report_test_timeout_cleans_up_active_subprocesses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, object]] = []

    class _FakeEvidence(_PytestTimeoutEvidencePlugin):
        def emit_timeout(self, item, timeout: float) -> None:
            events.append(("emit_timeout", (item.nodeid, timeout)))

    class _FakeReporter(PeriodicJUnitXML):
        def __init__(self) -> None:
            pass

        def dump_hang(self, nodeid: str) -> None:
            events.append(("dump_hang", nodeid))

    fake_mod = SimpleNamespace(
        cleanup_active_process_trees=lambda *, block_new=False: events.append(
            ("cleanup", block_new)
        )
    )
    monkeypatch.setitem(sys.modules, "defs.trt_test_alternative", fake_mod)

    plugins = {
        "trtllm_pytest_timeout_evidence": _FakeEvidence(),
        "periodic_junit": _FakeReporter(),
    }
    pm = SimpleNamespace(getplugin=lambda name: plugins.get(name))
    item = SimpleNamespace(
        nodeid="pkg/test_x.py::test_timeout", config=SimpleNamespace(pluginmanager=pm)
    )

    report_test_timeout(item, 42.0)

    assert events == [
        ("emit_timeout", ("pkg/test_x.py::test_timeout", 42.0)),
        ("dump_hang", "pkg/test_x.py::test_timeout"),
        ("cleanup", True),
    ]
