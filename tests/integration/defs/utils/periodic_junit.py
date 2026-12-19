# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""
Periodic JUnit XML Reporter for pytest.

This module provides a lightweight periodic JUnit XML reporter that leverages
pytest's built-in junitxml plugin for simplified test result handling.
"""

import copy
import faulthandler
import json
import os
import platform
import signal
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from argparse import Namespace
from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from datetime import datetime
from types import FrameType
from typing import TYPE_CHECKING, Any, Optional, TextIO

import pytest
from _pytest._code.code import ExceptionRepr
from pluggy import Result
from pytest import Item
from test_common.disagg_timeout import can_supervise, is_supervised

if TYPE_CHECKING:
    from _pytest.reports import TestReport

try:
    from _pytest.config import Config
    from _pytest.junitxml import LogXML
except ImportError:
    # Fallback for different pytest versions
    Config = None  # type: ignore
    LogXML = None  # type: ignore

_TIMEOUT_EVIDENCE_MARKER = "TRTLLM_PYTEST_TIMEOUT "
_TIMEOUT_ATTEMPT_MARKER = "TRTLLM_PYTEST_ATTEMPT "
_TIMEOUT_EVIDENCE_PLUGIN_NAME = "trtllm_pytest_timeout_evidence"


def _emit_timeout_record(marker, payload, config) -> None:
    """Emit a record with both global and fixture output capture disabled.

    The record is also appended to TIMEOUT_EVIDENCE_FILE when CI provides one.
    """
    try:
        record = json.dumps(payload, separators=(",", ":"))
        line = f"{marker}{record}\n".encode("utf-8")
    except (TypeError, UnicodeError, ValueError):
        return
    try:
        capman = config.pluginmanager.getplugin("capturemanager")
        capture_disabled = (capman.global_and_fixture_disabled()
                            if capman else nullcontext())
        with capture_disabled:
            os.write(2, b"\n" + line)
    except (OSError, TypeError, UnicodeError, ValueError):
        # Timeout handling must proceed even if diagnostic output is unavailable.
        pass
    try:
        # No O_CREAT: CI creates the file; appending keeps its owner and mode.
        path = os.environ["TIMEOUT_EVIDENCE_FILE"]
        fd = os.open(path, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except (KeyError, OSError):
        pass


def _emit_timeout_event(marker, item, attempt, timeout=None) -> None:
    """Emit one timeout or attempt event for an exact pytest nodeid."""
    payload = {"nodeid": item.nodeid, "attempt": attempt}
    if timeout is not None:
        payload["timeout"] = float(timeout)
    _emit_timeout_record(marker, payload, item.config)


class _PytestTimeoutEvidencePlugin:
    """Preserve pytest-timeout behavior while adding exact nodeid evidence."""

    def __init__(self):
        self._attempts = {}

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: "Item") -> None:
        """Count each setup phase, including every in-process rerun."""
        attempt = self._attempts.get(item.nodeid, 0) + 1
        self._attempts[item.nodeid] = attempt
        if attempt > 1:
            _emit_timeout_event(_TIMEOUT_ATTEMPT_MARKER, item, attempt)

    def emit_timeout(self, item: "Item", timeout: float) -> None:
        """Preserve exact attempt evidence for a custom timeout supervisor.

        Args:
            item: The pytest test item whose timeout expired.
            timeout: The expired timeout budget in seconds.
        """
        _emit_timeout_event(_TIMEOUT_EVIDENCE_MARKER, item,
                            self._attempts.get(item.nodeid, 1), timeout)

    @pytest.hookimpl(optionalhook=True, tryfirst=True)
    def pytest_timeout_set_timer(self, item, settings):
        if can_supervise(item, settings):
            return None
        import pytest_timeout

        timeout_method = settings.method
        if (timeout_method == "signal"
                and threading.current_thread() is not threading.main_thread()):
            timeout_method = "thread"

        def timeout_is_suppressed():
            return (not settings.disable_debugger_detection
                    and pytest_timeout.is_debugging())

        if timeout_method == "signal":

            def handler(signum, frame):
                __tracebackhide__ = True
                if timeout_is_suppressed():
                    return
                _emit_timeout_event(_TIMEOUT_EVIDENCE_MARKER, item,
                                    self._attempts.get(item.nodeid, 1),
                                    settings.timeout)
                pytest_timeout.timeout_sigalrm(item, settings)

            def cancel():
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, signal.SIG_DFL)

            item.cancel_timeout = cancel
            signal.signal(signal.SIGALRM, handler)
            signal.setitimer(signal.ITIMER_REAL, settings.timeout)
        elif timeout_method == "thread":

            def expire():
                if timeout_is_suppressed():
                    return
                _emit_timeout_event(_TIMEOUT_EVIDENCE_MARKER, item,
                                    self._attempts.get(item.nodeid, 1),
                                    settings.timeout)
                pytest_timeout.timeout_timer(item, settings)

            timer = threading.Timer(settings.timeout, expire)
            timer.name = f"{pytest_timeout.__name__} {item.nodeid}"

            def cancel():
                timer.cancel()
                timer.join()

            item.cancel_timeout = cancel
            timer.start()
        return True


def report_test_timeout(item: "Item", timeout: float) -> None:
    """Record timeout evidence and dump stacks for the active test.

    Args:
        item: The pytest test item whose timeout expired.
        timeout: The expired timeout budget in seconds.
    """
    manager = item.config.pluginmanager
    evidence = manager.getplugin(_TIMEOUT_EVIDENCE_PLUGIN_NAME)
    if isinstance(evidence, _PytestTimeoutEvidencePlugin):
        evidence.emit_timeout(item, timeout)
    reporter = manager.getplugin("periodic_junit")
    if isinstance(reporter, PeriodicJUnitXML):
        reporter.dump_hang(item.nodeid)


def register_pytest_timeout_evidence(config) -> None:
    """Register timeout evidence in controllers and xdist workers once."""
    if not config.pluginmanager.hasplugin(_TIMEOUT_EVIDENCE_PLUGIN_NAME):
        config.pluginmanager.register(
            _PytestTimeoutEvidencePlugin(),
            _TIMEOUT_EVIDENCE_PLUGIN_NAME,
        )


def _dump_all_thread_stacks(output: TextIO) -> None:
    """Write every thread's stack to ``output``, with or without a file descriptor."""
    try:
        output.fileno()
    except (OSError, ValueError):
        # faulthandler needs a real descriptor; pytest's sys-level capture replaces
        # sys.stderr with an in-memory stream, so format the stacks in Python.
        names = {thread.ident: thread.name for thread in threading.enumerate()}
        for ident, frame in sys._current_frames().items():
            output.write(f"\nThread {names.get(ident, '<unknown>')} "
                         f"({ident:#x}):\n")
            output.write("".join(traceback.format_stack(frame)))
        return
    faulthandler.dump_traceback(file=output, all_threads=True)


class PeriodicJUnitXML:
    """
    Periodic JUnit XML reporter using lightweight collection and batch processing.

    This reporter uses a two-phase approach for maximum performance:
    1. Collection phase (during test execution): Quickly collect TestReport objects
    2. Processing phase (when generating reports): Batch process through pytest's LogXML

    This approach provides:
    - Fast test execution (minimal overhead during test runs)
    - Standard JUnit XML output (using pytest's LogXML for compatibility)
    - Periodic saves to prevent data loss
    - Cooperative shutdown on interruption (SIGINT/SIGTERM)

    The first handled signal requests stop and attempts to save progress without
    cutting cleanup short. Cleanup can wait for a later signal, SIGKILL or the
    test's timeout. An already-caught different signal may wait for Python
    dispatch. xdist workers keep pytest's default signal handling.

    Usage:
        Add to conftest.py:

        def pytest_configure(config):
            from utils.periodic_junit import PeriodicJUnitXML

            reporter = PeriodicJUnitXML(
                xmlpath='results/junit_report.xml',
                interval=18000,    # Save every 5 hours
                batch_size=10,     # Or save every 10 tests
            )
            # Registration replays the historic pytest_configure hook.
            config.pluginmanager.register(reporter, 'periodic_junit')
    """

    def __init__(
            self,
            xmlpath: str,
            interval: int = 18000,  # Default 5 hours
            batch_size: int = 10,
            logger=None,  # Optional logger (info, warning functions)
            save_unfinished_test:
        bool = False,  # Save unfinished test name in output-dir/unfinished_test.txt if True
            unfinished_test_path:
        Optional[
            str] = None,  # Override the unfinished_test.txt location; defaults to xmlpath's directory
            dump_hang_traceback:
        bool = False,  # Dump a thread traceback to output-dir/hang_traceback.txt on a hang if True
            hang_dump_fraction:
        float = 0.9,  # Fraction of a test's timeout after which to dump the hang traceback
    ):
        """
        Initialize periodic reporter.

        Uses lightweight collection mode: test reports are collected quickly during execution
        and processed in batch only when generating reports (much faster).

        Args:
            xmlpath: Path to the output XML file
            interval: Time interval in seconds between saves (default: 18000 = 5 hours)
            batch_size: Number of tests before triggering a save (default: 10)
            logger: Optional dictionary with 'info' and 'warning' functions for logging
            save_unfinished_test: If True, save unfinished test name in output-dir/unfinished_test.txt
            unfinished_test_path: If set, save/clear unfinished test names in this file
                instead of output-dir/unfinished_test.txt. Lets callers that redirect
                xmlpath elsewhere (e.g. a rerun attempt writing to its own results file)
                still record a crash into the same unfinished_test.txt the caller checks,
                instead of a copy under the redirected xmlpath's directory that nothing
                reads.
            dump_hang_traceback: If True, dump every thread's stack to
                output-dir/hang_traceback.txt when a test overruns its timeout or the
                process is signalled. Watchdog dumps fall back to stderr if the
                sidecar is unavailable or writing to it fails.
            hang_dump_fraction: Dump the traceback after this fraction of a test's
                timeout elapses (default: 0.9), i.e. just before the test is killed.
        """
        self.xmlpath = os.path.abspath(xmlpath)
        self.time_interval = interval
        self.batch_size = batch_size
        self.logger = logger or {}
        self.save_unfinished_test = save_unfinished_test
        self.unfinished_test_path = os.path.abspath(
            unfinished_test_path) if unfinished_test_path else None
        self.dump_hang_traceback = dump_hang_traceback
        self.hang_dump_fraction = hang_dump_fraction
        # Kept open for the process lifetime so faulthandler can write to it from the
        # watchdog thread or a signal handler (both need a valid, live file object).
        self._hang_file: Optional[TextIO] = None
        # Per-test watchdog timer. A private threading.Timer is used instead of
        # faulthandler.dump_traceback_later() on purpose: the latter is a single
        # process-global timer shared with pytest-timeout / pytest's own faulthandler
        # plugin, so arming/cancelling it here could clobber (or be clobbered by)
        # theirs. Our own timer owns no shared state.
        self._hang_timer: Optional[threading.Timer] = None
        # Re-entrant: the SIGINT/SIGTERM handler runs on the main thread at an
        # arbitrary bytecode boundary and calls _cancel_hang_timer(). If it lands
        # while that thread already holds this lock, a plain Lock would deadlock
        # the handler against itself and results would never be saved.
        self._hang_lock = threading.RLock()

        self.completed_tests = 0
        self._completed_unfinished_tests: set[str] = set()
        self.last_save_time = time.time()
        self.suite_start_time = time.time()

        # Store raw reports for batch processing
        self.pending_reports = [
        ]  # Collected reports, processed only when generating XML

        # LogXML will be created only when generating reports
        self.logxml: Optional[LogXML] = None
        self._report_dirty = False
        self._report_generation_active = False
        self.config = None
        self._termination_signals: list[int] = []
        self._session: Optional[pytest.Session] = None
        self._session_started = False
        self._session_finishing = False
        self._tearing_down = False
        self._cancelled_setup_error: Optional[BaseException] = None
        self._cancelled_setup_reports: dict[int, tuple["TestReport", str]] = {}
        self.finished_nodeids: set[str] = set()
        self.session_complete = False

        # Seconds spent on per-test report files, summarized at session end.
        self._file_io_seconds = {
            "unfinished_start": 0.0,
            "report_serialize": 0.0,
            "report_write": 0.0,
            "unfinished_clear": 0.0,
        }

    def _log_info(self, message: str) -> None:
        """Log diagnostics without changing reporting or cancellation outcomes."""
        try:
            if 'info' in self.logger:
                self.logger['info'](message)
            else:
                print(f"INFO: {message}")
        except pytest.exit.Exception as error:
            if self._termination_signals:
                error.returncode = 128 + self._termination_signals[0]
            raise
        except Exception:
            pass

    def _log_warning(self, message: str) -> None:
        """Keep diagnostic failures from preventing publication or cleanup."""
        try:
            if 'warning' in self.logger:
                self.logger['warning'](message)
            else:
                print(f"WARNING: {message}")
        except pytest.exit.Exception as error:
            if self._termination_signals:
                error.returncode = 128 + self._termination_signals[0]
            raise
        except Exception:
            pass

    def pytest_configure(self, config: Config):
        """Configure and initialize the reporter."""
        # Store config for later use
        self.config = config

        # Ensure required attributes exist on config
        if not hasattr(config, 'option'):
            config.option = Namespace()
        for name, default in (('xmlpath', self.xmlpath), ('junit_logging',
                                                          'out-err')):
            if not hasattr(config.option, name):
                setattr(config.option, name, default)

        config.add_cleanup(
            config.pluginmanager.add_hookcall_monitoring(
                self._before_pytest_hook, self._after_pytest_hook))

        # Register signal handlers for graceful shutdown
        self._register_signal_handlers()

        # Set up hang-traceback dumping (after signal handlers, so the handler can
        # reuse the open file object).
        if self.dump_hang_traceback:
            self._setup_hang_dump()

        self._log_info(f"PeriodicJUnitXML: Initialized at {self.xmlpath} "
                       "(lightweight mode - fast collection, batch processing)")

    def _before_pytest_hook(self, hook_name: str, hook_impls: Sequence[object],
                            kwargs: Mapping[str, Any]) -> None:
        """Track active startup and closing cleanup before enclosing wrappers."""
        if hook_name == "pytest_sessionstart":
            self._session_started = False
            self._session = kwargs["session"]
            self._session_finishing = False
        elif hook_name in {"pytest_sessionfinish", "pytest_unconfigure"}:
            self._session_finishing = True
            if hook_name == "pytest_sessionfinish":
                self._session_started = False

    def _after_pytest_hook(self, outcome: Result[Any], hook_name: str,
                           hook_impls: Sequence[object],
                           kwargs: Mapping[str, Any]) -> None:
        """Observe final startup, cleanup and setup-report outcomes."""
        if hook_name == "pytest_sessionstart":
            self._session_started = outcome.excinfo is None
            if self._termination_signals:
                outcome.force_exception(
                    pytest.exit.Exception("Test session interrupted",
                                          returncode=128 +
                                          self._termination_signals[0]))
        elif hook_name == "pytest_sessionfinish":
            session = kwargs["session"]
            if self._termination_signals:
                session.exitstatus = 128 + self._termination_signals[0]
                if outcome.excinfo is not None:
                    exception = outcome.excinfo[1]
                    if isinstance(exception, pytest.exit.Exception):
                        exception.returncode = session.exitstatus
            session_complete = (outcome.excinfo is None
                                and not self._termination_signals
                                and session.exitstatus in (0, 1)
                                and session.testscollected > 0
                                and len(self.finished_nodeids)
                                == session.testscollected)
            if self.session_complete != session_complete:
                self.session_complete = session_complete
                if os.environ.get("TRTLLM_UNITTEST_ENTRY"):
                    self._report_dirty = True
                    try:
                        self._generate_report(is_final=True)
                    except Exception as error:
                        self._log_warning(
                            f"Error generating final report: {error}")
        elif (hook_name == "pytest_runtest_makereport"
              and self._cancelled_setup_error is not None):
            call = kwargs["call"]
            if call.when == "setup":
                cancelled_error = self._cancelled_setup_error
                self._cancelled_setup_error = None
                if (outcome.excinfo is None and call.excinfo is not None
                        and call.excinfo.value is cancelled_error):
                    report = outcome.get_result()
                    self._cancelled_setup_reports[id(report)] = (
                        report, str(cancelled_error))
        elif hook_name == "pytest_unconfigure":
            self.config = None
            self._session = None
            self._session_started = False
            self._cancelled_setup_error = None
            self._cancelled_setup_reports.clear()

    def _init_logxml(self):
        """Initialize or re-initialize the LogXML plugin."""
        if self.config is None:
            return

        # Initialize the LogXML plugin (pytest's built-in junitxml reporter)
        self.logxml = LogXML(
            self.xmlpath,
            None,  # prefix
            'pytest',  # suite_name
            'out-err',  # logging - capture stdout and stderr only
        )
        self.logxml.stats = dict.fromkeys(
            ['error', 'passed', 'failure', 'skipped'], 0)
        self.logxml.node_reporters = {}  # type: ignore
        self.logxml.node_reporters_ordered = []  # type: ignore
        self.logxml.global_properties = []

    def pytest_runtest_logstart(self, nodeid: str, location) -> None:
        """Record the test before fixtures run, including setup-time hangs."""
        if not self.save_unfinished_test:
            return
        # A new attempt of the same nodeid must remain tracked until it finishes.
        self._completed_unfinished_tests.discard(nodeid)
        unfinished_test_path = self.unfinished_test_path or os.path.join(
            os.path.dirname(self.xmlpath), "unfinished_test.txt")
        start = time.perf_counter()
        try:
            # Bytes keep lines written by other processes as they are, even if
            # they are not valid UTF-8.
            try:
                with open(unfinished_test_path, "rb") as f:
                    recorded = f.read()
            except FileNotFoundError:
                os.makedirs(os.path.dirname(unfinished_test_path),
                            exist_ok=True)
                recorded = b""
            # Replace the file before setup: thread-mode timeouts use os._exit(),
            # which cannot flush Python buffers or run reporting hooks.
            started = f"{nodeid}\n".encode("utf-8")
            self._replace_unfinished_tests(unfinished_test_path,
                                           recorded + started,
                                           temp_suffix=".start.tmp")
        except OSError as e:
            self._log_warning(
                f"Error writing unfinished test {nodeid} to {unfinished_test_path}: {e}"
            )
        finally:
            self._file_io_seconds["unfinished_start"] += (time.perf_counter() -
                                                          start)

    def pytest_runtest_logreport(self, report: "TestReport") -> None:
        """Collect reports; keep outcome filtering in the JUnit consumer."""
        # The teardown report lands after every fixture finalizer, so the item is
        # genuinely done. Disarm first: otherwise the timer stays armed until the
        # next test starts and a slow gap dumps a bogus hang for a passing test.
        if self.dump_hang_traceback and report.when == "teardown":
            self._cancel_hang_timer()

        # Collect the report for later batch processing (fast)
        self.pending_reports.append(report)

        # Only increment counter and check for save on teardown phase
        if report.when == "teardown":
            self.finished_nodeids.add(report.nodeid)
            self.completed_tests += 1
            current_time = time.time()

            if self.save_unfinished_test:
                self._completed_unfinished_tests.add(report.nodeid)

            # Flush if batch threshold reached OR time interval elapsed
            should_flush_by_time = (current_time -
                                    self.last_save_time) >= self.time_interval
            should_flush_by_batch = self.completed_tests >= self.batch_size

            if should_flush_by_batch or should_flush_by_time:
                # Reset counters before generating
                self.completed_tests = 0
                self.last_save_time = current_time
                try:
                    self._generate_report()
                except Exception as error:
                    if not self._termination_signals:
                        self._log_warning(
                            f"Error generating periodic report: {error}")

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_teardown(self) -> Iterator[None]:
        self._tearing_down = True
        try:
            yield
        finally:
            self._tearing_down = False

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_unconfigure(self) -> Iterator[None]:
        """Finish cancelled startup before plugins unconfigure, even on errors."""
        try:
            session = self._session
            if (session is not None and self._session_started
                    and self._termination_signals):
                try:
                    session.config.hook.pytest_sessionfinish(
                        session=session,
                        exitstatus=128 + self._termination_signals[0])
                except pytest.exit.Exception:
                    pass
        finally:
            yield

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_sessionfinish(self, session: pytest.Session,
                             exitstatus: int) -> Iterator[None]:
        """Generate final report at session end."""
        self._session_finishing = True
        self._cancelled_setup_error = None
        initial_error = None
        try:
            self._generate_report(is_final=True)
        except Exception as error:
            initial_error = error
        yield
        self._cancel_hang_timer()
        try:
            self._generate_report(is_final=True)
        except Exception as e:
            self._log_warning(f"Error generating final report: {e}")
        if initial_error is not None:
            self._log_warning(
                f"Error generating report before session cleanup: {initial_error}"
            )
        if self._completed_unfinished_tests:
            self._log_warning(
                "Error clearing saved tests: "
                f"{len(self._completed_unfinished_tests)} completed records remain"
            )
        num_tests = len(
            self.logxml.node_reporters_ordered) if self.logxml else 0
        io_seconds = self._file_io_seconds
        self._log_info(
            f"Report file I/O over {num_tests} tests: "
            f"unfinished-list starts {io_seconds['unfinished_start']:.1f}s, "
            f"report writes {io_seconds['report_write']:.1f}s "
            f"(XML serialization {io_seconds['report_serialize']:.1f}s), "
            f"unfinished-list clears {io_seconds['unfinished_clear']:.1f}s")
        if self._termination_signals:
            signal_name = signal.Signals(self._termination_signals[0]).name
            self._log_warning(
                f"Received {signal_name} signal. Progress publication was attempted "
                "and pytest cleanup returned.")

    def _process_pending_reports(self):
        """Process all pending reports through LogXML (lightweight mode only)."""
        if not self.pending_reports:
            return

        # Initialize LogXML if not already done
        if self.logxml is None:
            self._init_logxml()

        # Process all collected reports
        for report in self.pending_reports:
            if self.logxml:
                cancelled_report = self._cancelled_setup_reports.get(id(report))
                message = cancelled_report[
                    1] if cancelled_report is not None else None
                if (message is not None and report.when == "setup"
                        and report.outcome in {"failed", "rerun", "skipped"}):
                    longrepr = report.longrepr
                    if ((isinstance(longrepr, str) and longrepr == message) or
                        (isinstance(longrepr, ExceptionRepr)
                         and longrepr.reprcrash is not None and
                         longrepr.reprcrash.message == f"Failed: {message}")):
                        continue
                if (self._cancelled_setup_reports and report.when == "teardown"
                        and report.passed
                        and (report.nodeid, getattr(report, "node", None))
                        not in self.logxml.node_reporters):
                    continue
                self._report_dirty = True
                xml_report = report
                if report.outcome == "rerun":
                    # A rerun is a failed attempt. Keep the shared report intact
                    # so other plugins still see the retry status.
                    xml_report = copy.copy(report)
                    xml_report.outcome = "failed"
                self.logxml.pytest_runtest_logreport(xml_report)

        # Clear processed reports
        self.pending_reports.clear()

    def _raise_if_cancelled(self):
        """Unwind recorded cancellation outside reporter-owned operations."""
        if (not self._termination_signals or self._session_finishing
                or self._tearing_down):
            return
        if self._session is None:
            signum = self._termination_signals[0]
            pytest.exit(f"Received {signal.Signals(signum).name}",
                        returncode=128 + signum)
        if self._session_started:
            raise KeyboardInterrupt

    def _generate_report(self, is_final: bool = False) -> None:
        """
        Generate XML report with executed tests.

        Always writes to the same output file (self.xmlpath) for simplicity.

        Args:
            is_final: Kept for compatibility but not used (always writes to same file)
        """
        if self._report_generation_active:
            return
        if self.session_complete and self._termination_signals:
            self.session_complete = False
            if os.environ.get("TRTLLM_UNITTEST_ENTRY"):
                self._report_dirty = True
        termination_count = len(self._termination_signals)
        cleanup_warning = None
        try:
            self._report_generation_active = True
            # Process pending reports (batch processing for performance)
            if self.pending_reports:
                self._process_pending_reports()

            if self.logxml is None or not self.logxml.node_reporters_ordered:
                return

            if self._report_dirty:
                self._write_report(self.logxml)

            clear_start = time.perf_counter()
            cleanup_warning = self._clear_saved_unfinished_tests()
            self._file_io_seconds["unfinished_clear"] += (time.perf_counter() -
                                                          clear_start)
        finally:
            self._report_generation_active = False
            if len(self._termination_signals) != termination_count:
                try:
                    self._generate_report(is_final=True)
                except Exception:
                    pass
                self._raise_if_cancelled()
        if (cleanup_warning is not None and not self._session_finishing
                and not self._termination_signals):
            self._log_warning(cleanup_warning)

    def _write_report(self, logxml: LogXML) -> None:
        """Serialize and atomically publish changed report data."""
        temp_file = None
        write_start = time.perf_counter()
        try:
            # Always use the same output file
            output_file = self.xmlpath

            # Create directory if needed
            os.makedirs(os.path.dirname(output_file), exist_ok=True)

            # Write to temporary file first for atomic operation
            temp_file = output_file + '.tmp'
            with open(temp_file, "w", encoding="utf-8") as logfile:
                suite_stop_time = time.time()
                suite_time_delta = suite_stop_time - self.suite_start_time

                stats = logxml.stats
                numtests = sum(stats.values()) - getattr(
                    logxml, 'cnt_double_fail_tests', 0)

                # Build XML structure
                logfile.write('<?xml version="1.0" encoding="utf-8"?>')
                serialize_start = time.perf_counter()
                suite_node = ET.Element(
                    "testsuite",
                    name="pytest",
                    errors=str(stats["error"]),
                    failures=str(stats["failure"]),
                    skipped=str(stats["skipped"]),
                    tests=str(numtests),
                    time=f"{suite_time_delta:.3f}",
                    timestamp=datetime.fromtimestamp(
                        self.suite_start_time).strftime("%Y-%m-%dT%H:%M:%S.%f"),
                    hostname=platform.node(),
                )

                # Add all test cases using pytest's node reporters
                if entry := os.environ.get("TRTLLM_UNITTEST_ENTRY"):
                    properties = ET.SubElement(suite_node, "properties")
                    for name, value in {
                            "unittest_entry":
                            entry,
                            "unittest_report_id":
                            os.environ.get("TRTLLM_UNITTEST_REPORT_ID", ""),
                            "pytest_session_complete":
                            str(self.session_complete).lower(),
                    }.items():
                        ET.SubElement(properties,
                                      "property",
                                      name=name,
                                      value=value)
                for node_reporter in logxml.node_reporters_ordered:
                    suite_node.append(node_reporter.to_xml())

                testsuites = ET.Element("testsuites")
                testsuites.append(suite_node)
                xml_text = ET.tostring(testsuites, encoding="unicode")
                self._file_io_seconds["report_serialize"] += (
                    time.perf_counter() - serialize_start)
                logfile.write(xml_text)

            # Atomic rename to final location
            os.replace(temp_file, output_file)
            self._report_dirty = False
            self._file_io_seconds["report_write"] += (time.perf_counter() -
                                                      write_start)

        except Exception:
            # Clean up temporary file if it exists
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass
            raise

    def _clear_saved_unfinished_tests(self) -> str | None:
        """Clear published records, returning any diagnostic without logging."""
        if not self.save_unfinished_test or not self._completed_unfinished_tests:
            return
        unfinished_test_path = self.unfinished_test_path or os.path.join(
            os.path.dirname(self.xmlpath), "unfinished_test.txt")
        try:
            with open(unfinished_test_path, encoding="utf-8") as f:
                lines = f.readlines()
            # Preserve active tests if interrupted during setup/call/teardown.
            # Atomic replacement avoids losing them if cleanup is interrupted.
            remaining = "".join(
                line for line in lines
                if line.strip() not in self._completed_unfinished_tests)
            self._replace_unfinished_tests(unfinished_test_path,
                                           remaining.encode("utf-8"),
                                           temp_suffix=".tmp")
            self._completed_unfinished_tests.clear()
        except (OSError, UnicodeDecodeError) as e:
            # Keep completed nodeids so the next successful save retries cleanup.
            return f"Error clearing saved tests from {unfinished_test_path}: {e}"

    @staticmethod
    def _replace_unfinished_tests(path: str, content: bytes,
                                  temp_suffix: str) -> None:
        """Write ``content`` to a new file and rename it over ``path``.

        Readers never see a partial file. On some shared filesystems, writing a
        new file and renaming it also costs far less than appending to the
        existing one. Separate temporary suffixes keep a test-start update and a
        cleanup from overwriting each other's temporary file.
        """
        temp_path = path + temp_suffix
        try:
            with open(temp_path, "wb") as f:
                f.write(content)
            os.replace(temp_path, path)
        except OSError:
            try:
                os.remove(temp_path)
            except OSError:
                pass
            raise

    def _hang_traceback_path(self) -> str:
        """Path of the sidecar file that captures thread stacks on a hang."""
        return os.path.join(os.path.dirname(self.xmlpath), "hang_traceback.txt")

    def _setup_hang_dump(self) -> None:
        """Open the sidecar file and register a C-level dump on SIGINT/SIGTERM.

        The file is kept open for the whole process lifetime because the watchdog
        thread writes to it via ``faulthandler.dump_traceback(file=...)`` and needs
        a live file object. ``faulthandler.register(..., chain=True)`` installs a
        C-level handler that dumps every thread's stack on a wall-clock kill even
        when the main thread is stuck in native C/CUDA code (a pure-Python signal
        handler would be deferred until the interpreter regains control); chaining
        keeps the existing Python handler that persists results. ``enable()`` is
        deliberately NOT called -- it is a process-wide redirect of fatal-signal
        dumps that would override pytest's own crash handling.
        """
        try:
            os.makedirs(os.path.dirname(self.xmlpath), exist_ok=True)
            self._hang_file = open(self._hang_traceback_path(),
                                   "a",
                                   encoding="utf-8")
            for signum in (signal.SIGINT, signal.SIGTERM):
                try:
                    faulthandler.register(signum,
                                          file=self._hang_file,
                                          all_threads=True,
                                          chain=True)
                except (OSError, RuntimeError, ValueError):
                    pass
            self._log_info(
                f"Hang-traceback dumping enabled -> {self._hang_traceback_path()}"
            )
        except OSError as e:
            self._log_warning(f"Could not enable hang-traceback dumping: {e}")
            self._hang_file = None

    def _effective_timeout(self, item: "Item") -> Optional[float]:
        """Resolve the timeout (seconds) in force for this test, or None.

        Prefers a per-test ``@pytest.mark.timeout`` / test-list override (positional
        or ``timeout=`` keyword form), then falls back to the global ``--timeout``.
        """
        marker = item.get_closest_marker("timeout")
        if marker is not None:
            candidate = marker.kwargs.get("timeout") if marker.kwargs else None
            if candidate is None and marker.args:
                candidate = marker.args[0]
            try:
                if candidate is not None:
                    return float(candidate)
            except (TypeError, ValueError):
                pass
        try:
            value = item.config.getoption("timeout", default=None)
        except (ValueError, KeyError):
            value = None
        try:
            return float(value) if value else None
        except (TypeError, ValueError):
            return None

    def dump_hang(self, nodeid: str) -> None:
        """Write every thread's stack to the sidecar, falling back to stderr.

        Args:
            nodeid: The pytest node ID of the hung test.
        """
        for output in (self._hang_file, sys.stderr):
            if output is None:
                continue
            try:
                output.write(
                    f"\n===== hang watchdog fired for {nodeid} =====\n")
                output.flush()
                _dump_all_thread_stacks(output)
                output.flush()
            except (OSError, RuntimeError, ValueError):
                continue
            return

    def _cancel_hang_timer(self) -> None:
        """Cancel the pending watchdog timer, if any."""
        with self._hang_lock:
            timer = self._hang_timer
            self._hang_timer = None
        if timer is not None:
            timer.cancel()

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: "Item") -> None:
        """Reject cancelled reruns and arm a pre-timeout watchdog for active tests.

        The timer is armed once for the whole item at setup and cancelled when the
        teardown report arrives (see ``pytest_runtest_logreport``), so a hang
        anywhere in setup, call, or a fixture finalizer/teardown is captured while a
        completed test can never produce a dump. This also makes ``func_only``
        irrelevant: any phase overrunning the timeout dumps.
        """
        if self._termination_signals:
            self._cancelled_setup_error = pytest.fail.Exception(
                "Session cancelled by "
                f"{signal.Signals(self._termination_signals[0]).name}",
                pytrace=False)
            raise self._cancelled_setup_error
        # Armed even when the sidecar could not be opened: the dump still goes to
        # stderr.
        if not self.dump_hang_traceback:
            return
        self._cancel_hang_timer()  # never leave a stale timer armed
        if is_supervised(item):
            # The phase supervisor dumps at the actual active-phase deadline.
            return
        timeout = self._effective_timeout(item)
        if not timeout or timeout <= 0:
            return
        # Dump slightly before the test is killed. The timer thread can still run
        # while the main thread is blocked in a CUDA/NCCL call, since torch releases
        # the GIL around those blocking calls -- which is exactly when the per-test
        # timeout cannot unwind the hang. No lower bound is applied: pytest-timeout
        # accepts fractional seconds, and a floor would arm the timer *after* a
        # subsecond timeout had already killed the test.
        dump_after = timeout * self.hang_dump_fraction
        timer = threading.Timer(dump_after,
                                self.dump_hang,
                                args=(item.nodeid, ))
        timer.daemon = True
        with self._hang_lock:
            self._hang_timer = timer
        timer.start()

    def _register_signal_handlers(self) -> None:
        """Register process-owned, cooperative interruption handlers.

        Cleanup can wait for another callback, SIGKILL or a test timeout. A
        different signal already caught by Python can remain pending during
        cleanup. Resetting the delivered signal does not force dispatch of that
        different signal. Already-nested callbacks use default delivery without
        another publication attempt. Inherited children and callbacks after
        unconfigure use the delivered default.

        The handler does not log. A Received notice follows the finish hooks,
        after report publication and pytest cleanup have returned.
        """
        getpid = os.getpid
        owner_pid = getpid()

        def signal_handler(signum: int, frame: FrameType | None) -> None:
            """Record cancellation here; use default delivery in fork children."""
            if getpid() != owner_pid:
                signal.signal(signum, signal.SIG_DFL)
                os.kill(getpid(), signum)
                return
            self._termination_signals.append(signum)
            signal.signal(signum, signal.SIG_DFL)
            if self.config is None or len(self._termination_signals) > 1:
                os.kill(getpid(), signum)
                return
            caller = frame
            while caller is not None:
                if caller.f_code is signal_handler.__code__:
                    os.kill(getpid(), signum)
                    return
                caller = caller.f_back
            signal_name = signal.Signals(signum).name
            if self._session is not None:
                self._session.shouldstop = f"Received {signal_name}"
                self._session.exitstatus = 128 + signum
            if self._report_generation_active:
                return

            # The stack dump for this signal is handled at C level by the
            # faulthandler.register(..., chain=True) installed in _setup_hang_dump
            # (which runs even if the main thread is stuck in native code); just
            # cancel the watchdog so it cannot also fire and interleave output.
            if self.dump_hang_traceback:
                self._cancel_hang_timer()

            try:
                self._generate_report(is_final=True)
            except Exception:
                pass

            self._raise_if_cancelled()

        # Register handlers for common interrupt signals
        try:
            signal.signal(signal.SIGINT, signal_handler)
            signal.signal(signal.SIGTERM, signal_handler)
            self._log_info(
                "Registered signal handlers for graceful shutdown (SIGINT, SIGTERM)"
            )
        except (AttributeError, ValueError) as e:
            # Signal handling might not be available on all platforms
            self._log_warning(
                f"Could not register signal handlers (not supported on this platform): {e}"
            )
