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
import ctypes
import faulthandler
import json
import math
import os
import platform
import signal
import sys
import threading
import time
import traceback
import weakref
import xml.etree.ElementTree as ET
from argparse import Namespace
from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from datetime import datetime
from types import FrameType
from typing import TYPE_CHECKING, Any, BinaryIO, Callable, Optional, TextIO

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
_GIL_WATCHDOG_MAX_GRACE_S = 60.0
_TIMEOUT_CLEANUP_WATCHDOG_S = 15.0

_SIGEV_SIGNAL = 0


class _SigVal(ctypes.Union):
    _fields_ = [
        ("sival_int", ctypes.c_int),
        ("sival_ptr", ctypes.c_void_p),
    ]


_SIGEV_PAD_SIZE = max(
    0, 64 - ctypes.sizeof(_SigVal) - 2 * ctypes.sizeof(ctypes.c_int))


class _SigEvent(ctypes.Structure):
    _fields_ = [
        ("sigev_value", _SigVal),
        ("sigev_signo", ctypes.c_int),
        ("sigev_notify", ctypes.c_int),
        ("_pad", ctypes.c_byte * _SIGEV_PAD_SIZE),
    ]


class _TimeSpec(ctypes.Structure):
    _fields_ = [
        ("tv_sec", ctypes.c_long),
        ("tv_nsec", ctypes.c_long),
    ]


class _ITimerSpec(ctypes.Structure):
    _fields_ = [
        ("it_interval", _TimeSpec),
        ("it_value", _TimeSpec),
    ]


def _make_itimerspec(delay: float) -> _ITimerSpec:
    if delay <= 0:
        return _ITimerSpec()
    sec = int(delay)
    nsec = int((delay - sec) * 1_000_000_000)
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    elif sec == 0 and nsec == 0:
        nsec = 1
    return _ITimerSpec(it_value=_TimeSpec(tv_sec=sec, tv_nsec=nsec))


def _load_posix_timer_api() -> Optional[tuple[Callable[..., int], Callable[
    ..., int], Callable[..., int]]]:
    """Return (timer_create, timer_settime, timer_delete) on 64-bit Linux, else None."""
    if (not sys.platform.startswith("linux")
            or ctypes.sizeof(ctypes.c_void_p) != 8
            or ctypes.sizeof(ctypes.c_long) != 8
            or not hasattr(time, "CLOCK_MONOTONIC")):
        return None
    for lib_name in (None, "librt.so.1"):
        try:
            lib = ctypes.CDLL(lib_name, use_errno=True)
            create = lib.timer_create
            settime = lib.timer_settime
            delete = lib.timer_delete
        except (AttributeError, OSError):
            continue
        create.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(_SigEvent),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        create.restype = ctypes.c_int
        settime.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(_ITimerSpec),
            ctypes.c_void_p,
        ]
        settime.restype = ctypes.c_int
        delete.argtypes = [ctypes.c_void_p]
        delete.restype = ctypes.c_int
        return (create, settime, delete)
    return None


_POSIX_TIMER_API = _load_posix_timer_api()


def _sigusr2_is_usable() -> bool:
    if (not hasattr(signal, "SIGUSR2")
            or threading.current_thread() is not threading.main_thread()):
        return False
    if hasattr(signal, "pthread_sigmask"):
        try:
            if signal.SIGUSR2 in signal.pthread_sigmask(signal.SIG_BLOCK, ()):
                return False
        except OSError:
            return False
    return signal.getsignal(signal.SIGUSR2) == signal.SIG_DFL


def _delete_posix_timer(
    timer_ref: list[Optional[tuple[Callable[..., int], ctypes.c_void_p]]],
) -> None:
    entry = timer_ref[0]
    timer_ref[0] = None
    if entry is None:
        return
    delete_fn, timer_id = entry
    try:
        delete_fn(timer_id)
    except (ctypes.ArgumentError, OSError, TypeError, ValueError):
        pass


class _NativeWatchdog:
    """Run a native fatal watchdog for GIL-held hangs.

    Select backends in order:
    1. A 64-bit Linux kernel POSIX timer (``CLOCK_MONOTONIC`` -> ``SIGUSR2``)
       with C-level ``faulthandler.register`` when ``SIGUSR2`` is free.
    2. ``faulthandler.dump_traceback_later(..., exit=True)`` as fallback.

    In the ``faulthandler`` fallback, CPython holds its global timer lock across
    ``os.fork()``. Forked children must exit with ``os._exit()`` or ``exec`` and
    must not arm or cancel ``faulthandler``'s timer. Other callers of
    ``dump_traceback_later`` replace or cancel this fallback watchdog.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._timer_ref: list[Optional[tuple[Callable[..., int],
                                             ctypes.c_void_p]]] = [None]
        self._mode: Optional[str] = None
        self._sig_registered = False
        self._logged_fallback = False
        self._last_posix_error = ""
        self._fallback_target: object = 2
        self._finalizer = weakref.finalize(self, _delete_posix_timer,
                                           self._timer_ref)
        _active_watchdogs.add(self)

    def _log_fallback_once(self, reason: str) -> None:
        if self._logged_fallback:
            return
        self._logged_fallback = True
        try:
            sys.stderr.write(
                f"[periodic-junit] Native watchdog using faulthandler fallback ({reason}).\n"
            )
            sys.stderr.flush()
        except (OSError, ValueError):
            pass

    def _reset_after_fork(self) -> None:
        self._timer_ref[0] = None
        self._mode = None
        self._lock = threading.Lock()
        self._unregister_signal()

    def _arm_posix_timer_locked(self, delay: float) -> bool:
        api = _POSIX_TIMER_API
        if api is None:
            self._last_posix_error = "POSIX timer API unavailable"
            return False
        create_fn, settime_fn, delete_fn = api
        entry = self._timer_ref[0]
        if entry is None:
            sev = _SigEvent(
                sigev_signo=int(signal.SIGUSR2),
                sigev_notify=_SIGEV_SIGNAL,
            )
            timer_id = ctypes.c_void_p()
            try:
                ctypes.set_errno(0)
                rc = create_fn(time.CLOCK_MONOTONIC, ctypes.byref(sev),
                               ctypes.byref(timer_id))
            except (ctypes.ArgumentError, OSError, TypeError,
                    ValueError) as exc:
                self._last_posix_error = f"timer_create error: {exc}"
                return False
            if rc != 0:
                err = ctypes.get_errno()
                self._last_posix_error = f"timer_create failed (rc={rc}, errno={err})"
                return False
            entry = (delete_fn, timer_id)
            self._timer_ref[0] = entry
        _, timer_id = entry
        try:
            spec = _make_itimerspec(delay)
            ctypes.set_errno(0)
            rc = settime_fn(timer_id, 0, ctypes.byref(spec), None)
        except (ctypes.ArgumentError, OSError, OverflowError, TypeError,
                ValueError) as exc:
            _delete_posix_timer(self._timer_ref)
            self._last_posix_error = f"timer_settime error: {exc}"
            return False
        if rc != 0:
            err = ctypes.get_errno()
            _delete_posix_timer(self._timer_ref)
            self._last_posix_error = f"timer_settime failed (rc={rc}, errno={err})"
            return False
        self._last_posix_error = ""
        return True

    def _disarm_posix_timer_locked(self) -> None:
        entry = self._timer_ref[0]
        if entry is None:
            return
        api = _POSIX_TIMER_API
        if api is None:
            _delete_posix_timer(self._timer_ref)
            return
        _, settime_fn, _ = api
        _, timer_id = entry
        zero = _ITimerSpec()
        try:
            if settime_fn(timer_id, 0, ctypes.byref(zero), None) != 0:
                _delete_posix_timer(self._timer_ref)
        except (ctypes.ArgumentError, OSError, TypeError, ValueError):
            _delete_posix_timer(self._timer_ref)

    def _disarm_active_locked(self) -> None:
        mode = self._mode
        self._mode = None
        if mode == "posix_timer":
            self._disarm_posix_timer_locked()
        elif mode == "faulthandler":
            try:
                faulthandler.cancel_dump_traceback_later()
            except (OSError, RuntimeError, ValueError):
                pass

    def _unregister_signal(self) -> None:
        if not self._sig_registered:
            return
        if threading.current_thread() is not threading.main_thread():
            return
        if signal.getsignal(signal.SIGUSR2) == signal.SIG_DFL:
            try:
                faulthandler.unregister(signal.SIGUSR2)
            except (AttributeError, OSError, RuntimeError, ValueError):
                pass
        self._sig_registered = False

    def _arm_faulthandler_fallback_locked(self, delay: float,
                                          dump_target: object) -> bool:
        try:
            faulthandler.dump_traceback_later(
                delay,
                repeat=False,
                file=dump_target,
                exit=True,
            )
            self._mode = "faulthandler"
            return True
        except (OSError, OverflowError, RuntimeError, ValueError):
            return False

    def arm(self, delay: float, dump_target: object) -> bool:
        if not math.isfinite(delay) or delay <= 0:
            return False
        with self._lock:
            self._fallback_target = dump_target
            prev_mode = self._mode
            fallback_reason = ""
            if _sigusr2_is_usable():
                can_register = True
                try:
                    faulthandler.register(signal.SIGUSR2,
                                          file=dump_target,
                                          all_threads=True,
                                          chain=True)
                    self._sig_registered = True
                except (OSError, RuntimeError, ValueError) as exc:
                    can_register = False
                    fallback_reason = f"faulthandler.register(SIGUSR2) failed: {exc}"
                if can_register:
                    if prev_mode == "faulthandler":
                        self._disarm_active_locked()
                    if self._arm_posix_timer_locked(delay):
                        self._mode = "posix_timer"
                        return True
                    fallback_reason = (self._last_posix_error
                                       or "POSIX timer unavailable")
            else:
                fallback_reason = "SIGUSR2 unavailable or customized"
            self._disarm_active_locked()
            self._unregister_signal()
            self._log_fallback_once(fallback_reason)
            return self._arm_faulthandler_fallback_locked(delay, dump_target)

    def extend(self, delay: float) -> bool:
        if not math.isfinite(delay) or delay <= 0:
            return False
        with self._lock:
            if self._mode == "posix_timer":
                if self._arm_posix_timer_locked(delay):
                    return True
                self._disarm_posix_timer_locked()
                self._mode = None
                self._log_fallback_once(self._last_posix_error
                                        or "POSIX timer extend failed")
            return self._arm_faulthandler_fallback_locked(
                delay, self._fallback_target)

    def cancel(self) -> None:
        with self._lock:
            self._disarm_active_locked()
            self._unregister_signal()

    def close(self) -> None:
        with self._lock:
            mode = self._mode
            self._mode = None
            if mode == "faulthandler":
                try:
                    faulthandler.cancel_dump_traceback_later()
                except (OSError, RuntimeError, ValueError):
                    pass
            _delete_posix_timer(self._timer_ref)
            self._unregister_signal()


_active_watchdogs: "weakref.WeakSet[_NativeWatchdog]" = weakref.WeakSet()
_hang_dump_registrations: dict[int, object] = {}


def _reset_after_fork() -> None:
    for watchdog in list(_active_watchdogs):
        watchdog._reset_after_fork()
    registrations = list(_hang_dump_registrations.items())
    _hang_dump_registrations.clear()
    if threading.current_thread() is not threading.main_thread():
        return
    for signum, expected_handler in registrations:
        try:
            if signal.getsignal(signum) == expected_handler:
                faulthandler.unregister(signum)
        except (AttributeError, OSError, RuntimeError, ValueError):
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def _gil_watchdog_grace(timeout: float) -> float:
    """Delay the native watchdog past the Python timer for normal timeout handling."""
    return min(_GIL_WATCHDOG_MAX_GRACE_S, max(0.2, timeout * 0.1))


def _hang_traceback_path(
    xmlpath: Optional[str] = None,
    *,
    output_dir: Optional[str] = None,
    worker_id: Optional[str] = None,
) -> Optional[str]:
    """Build a per-process hang-traceback path from JUnit XML path and worker id."""
    if xmlpath:
        abs_xml = os.path.abspath(xmlpath)
        base_dir = os.path.dirname(abs_xml)
        stem = os.path.splitext(os.path.basename(abs_xml))[0]
        prefix = f"{stem}.hang_traceback" if stem else "hang_traceback"
    elif output_dir:
        base_dir = os.path.abspath(output_dir)
        prefix = "hang_traceback"
    else:
        return None
    if worker_id:
        safe_id = str(worker_id).replace(os.sep, "_")
        filename = f"{prefix}.{safe_id}.txt"
    else:
        filename = f"{prefix}.txt"
    return os.path.join(base_dir, filename)


def _config_hang_traceback_path(config: object) -> Optional[str]:
    """Return this process's hang-traceback path when --periodic-hang-traceback is set."""
    try:
        if not config.getoption("--periodic-hang-traceback", default=False):
            return None
    except (AttributeError, KeyError, ValueError):
        return None
    workerinput = getattr(config, "workerinput", None)
    worker_id = (workerinput.get("workerid")
                 if isinstance(workerinput, dict) else None)
    xmlpath = None
    output_dir = None
    try:
        xmlpath = config.getoption("--periodic-junit-xmlpath", default=None)
    except (AttributeError, KeyError, ValueError):
        pass
    if not xmlpath:
        try:
            output_dir = config.getoption("--output-dir", default=None)
        except (AttributeError, KeyError, ValueError):
            pass
    return _hang_traceback_path(xmlpath,
                                output_dir=output_dir,
                                worker_id=worker_id)


def _open_and_register_hang_dump(path: str) -> tuple[TextIO, list[int]]:
    """Open ``path`` and register C-level SIGINT/SIGTERM faulthandler dumps into it."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    handle = open(path, "a", encoding="utf-8")
    registered: list[int] = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            py_handler = signal.getsignal(signum)
            faulthandler.register(signum,
                                  file=handle,
                                  all_threads=True,
                                  chain=True)
            _hang_dump_registrations[signum] = py_handler
            registered.append(signum)
        except (OSError, RuntimeError, ValueError):
            pass
    return handle, registered


def _unregister_hang_dump_signals(signals: list[int]) -> None:
    """Unregister recorded hang-dump signals."""
    for signum in signals:
        _hang_dump_registrations.pop(signum, None)
        try:
            faulthandler.unregister(signum)
        except (AttributeError, OSError, RuntimeError, ValueError):
            pass


def _stream_has_fileno(stream) -> bool:
    if stream is None:
        return False
    try:
        stream.fileno()
        return True
    except (AttributeError, OSError, ValueError):
        return False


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
    """Preserve pytest-timeout behavior and emit exact nodeid evidence.

    Under ``--timeout-method=thread``, arm a native watchdog at
    ``timeout + grace`` where ``grace`` caps at 60 s. If native code holds the
    GIL past ``timeout + grace``, the watchdog exits the process without
    writing ``TRTLLM_PYTEST_TIMEOUT``. CI then reports that run as
    ``terminated_unexpectedly``, which stops ``refresh_test_waives.py`` from
    reclassifying the stage. When the Python timer runs, it extends the native
    watchdog by ``max(15 s, grace)`` while ``pytest-timeout`` dumps stacks and
    exits.
    """

    def __init__(self) -> None:
        self._attempts: dict[str, int] = {}
        self._worker_hang_file: Optional[TextIO] = None
        self._worker_hang_signals: list[int] = []
        self._fallback_stderr_file: Optional[BinaryIO] = None
        self._c_watchdog = _NativeWatchdog()

    def _ensure_fallback_stderr_file(self, config) -> Optional[BinaryIO]:
        """Duplicate the uncaptured stderr descriptor for native watchdog dumps."""
        if (self._fallback_stderr_file is not None
                and not self._fallback_stderr_file.closed):
            return self._fallback_stderr_file
        capman = config.pluginmanager.getplugin("capturemanager")
        capture_disabled = (capman.global_and_fixture_disabled()
                            if capman else nullcontext())
        try:
            with capture_disabled:
                source_fd = None
                for stream in (sys.__stderr__, sys.stderr):
                    if _stream_has_fileno(stream):
                        source_fd = stream.fileno()
                        break
                if source_fd is None:
                    source_fd = 2
                dup_fd = os.dup(source_fd)
                try:
                    self._fallback_stderr_file = os.fdopen(dup_fd,
                                                           "wb",
                                                           buffering=0)
                except OSError:
                    os.close(dup_fd)
                    raise
        except (OSError, TypeError, ValueError):
            self._fallback_stderr_file = None
        return self._fallback_stderr_file

    def _ensure_worker_hang_file(self, config) -> Optional[TextIO]:
        if self._worker_hang_file is not None and not self._worker_hang_file.closed:
            return self._worker_hang_file
        if not hasattr(config, "workerinput"):
            return None
        path = _config_hang_traceback_path(config)
        if not path:
            return None
        try:
            handle, registered = _open_and_register_hang_dump(path)
        except OSError:
            self._worker_hang_file = None
            return None
        self._worker_hang_file = handle
        self._worker_hang_signals = registered
        return self._worker_hang_file

    def _c_watchdog_dump_target(self, config) -> object:
        reporter = config.pluginmanager.getplugin("periodic_junit")
        if (isinstance(reporter, PeriodicJUnitXML)
                and _stream_has_fileno(reporter._hang_file)):
            return reporter._hang_file
        worker_file = self._ensure_worker_hang_file(config)
        if _stream_has_fileno(worker_file):
            return worker_file
        fallback_stderr = self._ensure_fallback_stderr_file(config)
        if _stream_has_fileno(fallback_stderr):
            return fallback_stderr
        for stream in (sys.__stderr__, sys.stderr):
            if _stream_has_fileno(stream):
                return stream
        return 2

    def pytest_configure(self, config) -> None:
        self._ensure_worker_hang_file(config)

    def pytest_unconfigure(self, config) -> None:
        self._c_watchdog.close()
        _unregister_hang_dump_signals(self._worker_hang_signals)
        self._worker_hang_signals.clear()
        if self._worker_hang_file is not None:
            try:
                self._worker_hang_file.close()
            except OSError:
                pass
            self._worker_hang_file = None
        if self._fallback_stderr_file is not None:
            try:
                self._fallback_stderr_file.close()
            except OSError:
                pass
            self._fallback_stderr_file = None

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
            dump_target = self._c_watchdog_dump_target(item.config)
            c_watchdog_armed = False
            expiring = threading.Event()

            def expire():
                if timeout_is_suppressed():
                    if c_watchdog_armed:
                        self._c_watchdog.cancel()
                    return
                expiring.set()
                if c_watchdog_armed:
                    # Extend the native deadline while pytest-timeout dumps
                    # stacks and exits so it cannot fire before os._exit().
                    extend_delay = max(
                        _TIMEOUT_CLEANUP_WATCHDOG_S,
                        _gil_watchdog_grace(settings.timeout),
                    )
                    self._c_watchdog.extend(extend_delay)
                _emit_timeout_event(_TIMEOUT_EVIDENCE_MARKER, item,
                                    self._attempts.get(item.nodeid, 1),
                                    settings.timeout)
                pytest_timeout.timeout_timer(item, settings)

            timer = threading.Timer(settings.timeout, expire)
            timer.name = f"{pytest_timeout.__name__} {item.nodeid}"

            def cancel():
                timer.cancel()
                timer.join()
                if c_watchdog_armed and not expiring.is_set():
                    self._c_watchdog.cancel()

            item.cancel_timeout = cancel
            if (settings.timeout and settings.timeout > 0
                    and not timeout_is_suppressed()):
                c_watchdog_armed = self._c_watchdog.arm(
                    settings.timeout + _gil_watchdog_grace(settings.timeout),
                    dump_target,
                )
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
        bool = False,  # Dump a thread traceback to <xml-stem>.hang_traceback.txt on a hang if True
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
                ``<xml-stem>.hang_traceback.txt`` when a test overruns its
                timeout or the process receives a signal. Watchdog dumps fall
                back to stderr if the sidecar is unavailable or writing fails.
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
        self._hang_signals: list[int] = []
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
        if self.config is config:
            return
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
        """Return the sidecar path that captures thread stacks on a hang."""
        workerinput = getattr(self.config, "workerinput", None)
        worker_id = (workerinput.get("workerid") if isinstance(
            workerinput, dict) else None)
        path = _hang_traceback_path(self.xmlpath, worker_id=worker_id)
        assert path is not None
        return path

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
        path = self._hang_traceback_path()
        try:
            self._hang_file, self._hang_signals = _open_and_register_hang_dump(
                path)
            self._log_info(f"Hang-traceback dumping enabled -> {path}")
        except OSError as e:
            self._log_warning(f"Could not enable hang-traceback dumping: {e}")
            self._hang_file = None
            self._hang_signals = []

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
