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
import select
import signal
import subprocess
import sys
import threading
import time
import traceback
import weakref
import xml.etree.ElementTree as ET
from argparse import Namespace
from contextlib import nullcontext
from datetime import datetime
from typing import TYPE_CHECKING, BinaryIO, Optional, TextIO

import pytest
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
_GIL_WATCHDOG_MAX_GRACE_S = 5.0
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


def _load_posix_timer_api():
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

_WATCHDOG_CHILD_SCRIPT = (
    "import os, select, signal, sys, time\n"
    "ppid = int(sys.argv[1])\n"
    "sig = int(sys.argv[2])\n"
    "deadline = None\n"
    "buf = b''\n"
    "def handle_cmds():\n"
    "    global buf, deadline\n"
    "    data = os.read(0, 4096)\n"
    "    if not data:\n"
    "        return False\n"
    "    buf += data\n"
    "    while b'\\n' in buf:\n"
    "        line, buf = buf.split(b'\\n', 1)\n"
    "        parts = line.split()\n"
    "        if not parts:\n"
    "            continue\n"
    "        if parts[0] == b'A' and len(parts) == 2:\n"
    "            deadline = time.monotonic() + float(parts[1])\n"
    "        elif parts[0] == b'C':\n"
    "            deadline = None\n"
    "            ack = b'K ' + parts[1] + b'\\n' if len(parts) == 2 else b'K\\n'\n"
    "            try:\n"
    "                os.write(1, ack)\n"
    "            except OSError:\n"
    "                return False\n"
    "    return True\n"
    "while True:\n"
    "    if os.getppid() != ppid:\n"
    "        break\n"
    "    wait_s = 1.0 if deadline is None else min(1.0, max(0.0, deadline - time.monotonic()))\n"
    "    r, _, _ = select.select([0], [], [], wait_s)\n"
    "    if r:\n"
    "        if not handle_cmds():\n"
    "            break\n"
    "        continue\n"
    "    if deadline is not None and time.monotonic() >= deadline:\n"
    "        if select.select([0], [], [], 0)[0]:\n"
    "            if not handle_cmds():\n"
    "                break\n"
    "            continue\n"
    "        if os.getppid() != ppid:\n"
    "            break\n"
    "        try:\n"
    "            os.kill(ppid, sig)\n"
    "        except OSError:\n"
    "            break\n"
    "        end = time.monotonic() + 1.0\n"
    "        while time.monotonic() < end:\n"
    "            if os.getppid() != ppid:\n"
    "                break\n"
    "            time.sleep(0.02)\n"
    "        else:\n"
    "            if os.getppid() == ppid:\n"
    "                try:\n"
    "                    os.kill(ppid, signal.SIGKILL)\n"
    "                except OSError:\n"
    "                    pass\n"
    "        break\n")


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
        timer_ref: list[Optional[tuple[object, ctypes.c_void_p]]]) -> None:
    entry = timer_ref[0]
    timer_ref[0] = None
    if entry is None:
        return
    delete_fn, timer_id = entry
    try:
        delete_fn(timer_id)
    except (OSError, TypeError, ValueError):
        pass


def _shutdown_watchdog_proc(proc_ref: list[Optional[subprocess.Popen]],
                            *,
                            force_kill: bool = False) -> None:
    proc = proc_ref[0]
    proc_ref[0] = None
    if proc is None:
        return
    if force_kill:
        try:
            proc.kill()
        except OSError:
            pass
    for stream in (proc.stdin, proc.stdout):
        if stream is not None:
            try:
                stream.close()
            except (OSError, ValueError):
                pass
    try:
        proc.wait(timeout=1.0 if force_kill else 2.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
    except OSError:
        pass


def _cleanup_watchdog_resources(
    timer_ref: list[Optional[tuple[object, ctypes.c_void_p]]],
    proc_ref: list[Optional[subprocess.Popen]],
) -> None:
    _delete_posix_timer(timer_ref)
    _shutdown_watchdog_proc(proc_ref)


class _ProcessWatchdog:
    """Fatal GIL-independent watchdog isolated from faulthandler's global timer."""

    def __init__(self, *, use_posix_timer: bool = True) -> None:
        self._lock = threading.Lock()
        self._use_posix_timer = use_posix_timer
        self._timer_ref: list[Optional[tuple[object, ctypes.c_void_p]]] = [None]
        self._proc_ref: list[Optional[subprocess.Popen]] = [None]
        self._mode: Optional[str] = None
        self._sig_registered = False
        self._cancel_seq = 0
        self._fallback_target: object = 2
        self._finalizer = weakref.finalize(self, _cleanup_watchdog_resources,
                                           self._timer_ref, self._proc_ref)
        _ACTIVE_WATCHDOGS.add(self)

    def _reset_after_fork(self) -> None:
        self._timer_ref[0] = None
        proc = self._proc_ref[0]
        self._proc_ref[0] = None
        self._mode = None
        self._cancel_seq = 0
        self._lock = threading.Lock()
        self._unregister_signal()
        if proc is not None:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass

    def _arm_posix_timer_locked(self, delay: float) -> bool:
        api = _POSIX_TIMER_API if self._use_posix_timer else None
        if api is None:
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
                if create_fn(time.CLOCK_MONOTONIC, ctypes.byref(sev),
                             ctypes.byref(timer_id)) != 0:
                    return False
            except (OSError, TypeError, ValueError):
                return False
            entry = (delete_fn, timer_id)
            self._timer_ref[0] = entry
        _, timer_id = entry
        try:
            spec = _make_itimerspec(delay)
            if settime_fn(timer_id, 0, ctypes.byref(spec), None) != 0:
                _delete_posix_timer(self._timer_ref)
                return False
            return True
        except (OSError, OverflowError, TypeError, ValueError):
            _delete_posix_timer(self._timer_ref)
            return False

    def _disarm_posix_timer_locked(self) -> None:
        entry = self._timer_ref[0]
        if entry is None:
            return
        api = _POSIX_TIMER_API if self._use_posix_timer else None
        if api is None:
            _delete_posix_timer(self._timer_ref)
            return
        _, settime_fn, _ = api
        _, timer_id = entry
        zero = _ITimerSpec()
        try:
            if settime_fn(timer_id, 0, ctypes.byref(zero), None) != 0:
                _delete_posix_timer(self._timer_ref)
        except (OSError, TypeError, ValueError):
            _delete_posix_timer(self._timer_ref)

    def _ensure_process_locked(self) -> Optional[subprocess.Popen]:
        proc = self._proc_ref[0]
        if (proc is not None and proc.poll() is None and proc.stdin is not None
                and proc.stdout is not None):
            return proc
        if proc is not None:
            _shutdown_watchdog_proc(self._proc_ref)
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-S",
                    "-c",
                    _WATCHDOG_CHILD_SCRIPT,
                    str(os.getpid()),
                    str(int(signal.SIGUSR2)),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                close_fds=True,
            )
        except OSError:
            return None
        self._proc_ref[0] = proc
        return proc

    def _write_command_locked(self, command: bytes) -> bool:
        proc = self._ensure_process_locked()
        if proc is None or proc.stdin is None:
            return False
        try:
            os.write(proc.stdin.fileno(), command)
            return True
        except (OSError, ValueError):
            _shutdown_watchdog_proc(self._proc_ref, force_kill=True)
            return False

    def _wait_for_cancel_ack_locked(self,
                                    proc: subprocess.Popen,
                                    expected: bytes,
                                    timeout: float = 2.0) -> bool:
        if proc.stdout is None:
            return False
        fd = proc.stdout.fileno()
        deadline = time.monotonic() + timeout
        buf = b""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                ready, _, _ = select.select([fd], [], [], remaining)
            except (OSError, ValueError):
                return False
            if not ready:
                return False
            try:
                chunk = os.read(fd, 64)
            except OSError:
                return False
            if not chunk:
                return False
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line + b"\n" == expected:
                    return True

    def _cancel_process_locked(self) -> None:
        proc = self._proc_ref[0]
        if proc is None or proc.poll() is not None or proc.stdin is None:
            _shutdown_watchdog_proc(self._proc_ref)
            return
        self._cancel_seq += 1
        seq = self._cancel_seq
        expected = f"K {seq}\n".encode("ascii")
        try:
            os.write(proc.stdin.fileno(), f"C {seq}\n".encode("ascii"))
            acked = self._wait_for_cancel_ack_locked(proc, expected)
        except (OSError, ValueError):
            acked = False
        if not acked:
            _shutdown_watchdog_proc(self._proc_ref, force_kill=True)

    def _disarm_active_locked(self) -> None:
        mode = self._mode
        self._mode = None
        if mode == "posix_timer":
            self._disarm_posix_timer_locked()
        elif mode == "process":
            self._cancel_process_locked()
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
            if _sigusr2_is_usable():
                can_register = True
                try:
                    faulthandler.register(signal.SIGUSR2,
                                          file=dump_target,
                                          all_threads=True,
                                          chain=True)
                    self._sig_registered = True
                except (OSError, RuntimeError, ValueError):
                    can_register = False
                if can_register:
                    if prev_mode == "faulthandler":
                        self._disarm_active_locked()
                    if self._arm_posix_timer_locked(delay):
                        if prev_mode == "process":
                            self._cancel_process_locked()
                        self._mode = "posix_timer"
                        return True
                    if self._write_command_locked(
                            f"A {delay:.6f}\n".encode("ascii")):
                        if prev_mode == "posix_timer":
                            self._disarm_posix_timer_locked()
                        self._mode = "process"
                        return True
            self._disarm_active_locked()
            self._unregister_signal()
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
            elif self._mode == "process":
                if self._write_command_locked(
                        f"A {delay:.6f}\n".encode("ascii")):
                    return True
                self._mode = None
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
            _shutdown_watchdog_proc(self._proc_ref,
                                    force_kill=(mode == "process"))
            self._unregister_signal()


_ACTIVE_WATCHDOGS: "weakref.WeakSet[_ProcessWatchdog]" = weakref.WeakSet()


def _reset_watchdogs_after_fork() -> None:
    for watchdog in list(_ACTIVE_WATCHDOGS):
        watchdog._reset_after_fork()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_watchdogs_after_fork)


def _gil_watchdog_grace(timeout: float) -> float:
    """Delay the C watchdog past the Python timeout timer for normal teardown."""
    return min(_GIL_WATCHDOG_MAX_GRACE_S, max(0.2, timeout * 0.1))


def _cleanup_active_subprocesses(*, block_new: bool = True) -> None:
    """Terminate active subprocess trees before os._exit() bypasses Python teardown."""
    seen: set[int] = set()
    for name in (
            "defs.trt_test_alternative",
            "integration.defs.trt_test_alternative",
            "trt_test_alternative",
    ):
        mod = sys.modules.get(name)
        if mod is None or id(mod) in seen:
            continue
        seen.add(id(mod))
        cleanup = getattr(mod, "cleanup_active_process_trees", None)
        if callable(cleanup):
            try:
                cleanup(block_new=block_new)
            except Exception:
                pass


def _resolve_hang_traceback_path(config) -> Optional[str]:
    """Return the hang_traceback.txt path when --periodic-hang-traceback is enabled."""
    try:
        if not config.getoption("--periodic-hang-traceback", default=False):
            return None
    except (AttributeError, KeyError, ValueError):
        return None
    for opt in ("--periodic-junit-xmlpath", "--output-dir"):
        try:
            value = config.getoption(opt, default=None)
        except (AttributeError, KeyError, ValueError):
            value = None
        if not value:
            continue
        base_dir = (os.path.dirname(os.path.abspath(value)) if opt
                    == "--periodic-junit-xmlpath" else os.path.abspath(value))
        return os.path.join(base_dir, "hang_traceback.txt")
    return None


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
    """Preserve pytest-timeout behavior while adding exact nodeid evidence."""

    def __init__(self):
        self._attempts = {}
        self._worker_hang_file: Optional[TextIO] = None
        self._worker_hang_signals: list[int] = []
        self._fallback_stderr_file: Optional[BinaryIO] = None
        self._c_watchdog = _ProcessWatchdog()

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
        path = _resolve_hang_traceback_path(config)
        if not path:
            return None
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self._worker_hang_file = open(path, "a", encoding="utf-8")
        except OSError:
            self._worker_hang_file = None
            return None
        for signum in (signal.SIGINT, signal.SIGTERM):
            try:
                faulthandler.register(signum,
                                      file=self._worker_hang_file,
                                      all_threads=True,
                                      chain=True)
                self._worker_hang_signals.append(signum)
            except (OSError, RuntimeError, ValueError):
                pass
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
        for signum in self._worker_hang_signals:
            try:
                faulthandler.unregister(signum)
            except (OSError, RuntimeError, ValueError):
                pass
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
                    # The timer thread holds the GIL, so extend the native
                    # watchdog while bounded subprocess cleanup completes.
                    self._c_watchdog.extend(_TIMEOUT_CLEANUP_WATCHDOG_S)
                _emit_timeout_event(_TIMEOUT_EVIDENCE_MARKER, item,
                                    self._attempts.get(item.nodeid, 1),
                                    settings.timeout)
                _cleanup_active_subprocesses(block_new=True)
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
    _cleanup_active_subprocesses(block_new=True)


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
    - Graceful shutdown on interruption (SIGINT/SIGTERM)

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
        self.config = None
        self.finished_nodeids: set[str] = set()
        self.session_complete = False

        # Seconds spent on per-test report files, summarized at session end.
        self._file_io_seconds = {
            "unfinished_start": 0.0,
            "report_serialize": 0.0,
            "report_write": 0.0,
            "unfinished_clear": 0.0,
        }

    def _log_info(self, message):
        """Log info message."""
        if 'info' in self.logger:
            self.logger['info'](message)
        else:
            print(f"INFO: {message}")

    def _log_warning(self, message):
        """Log warning message."""
        if 'warning' in self.logger:
            self.logger['warning'](message)
        else:
            print(f"WARNING: {message}")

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

        # Register signal handlers for graceful shutdown
        self._register_signal_handlers()

        # Set up hang-traceback dumping (after signal handlers, so the handler can
        # reuse the open file object).
        if self.dump_hang_traceback:
            self._setup_hang_dump()

        self._log_info(f"PeriodicJUnitXML: Initialized at {self.xmlpath} "
                       "(lightweight mode - fast collection, batch processing)")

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
        """Handle test reports and trigger periodic saving."""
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
                if should_flush_by_batch:
                    print()  # Add blank line before info message
                    self._log_info(
                        f"Completed {self.completed_tests} cases in the last "
                        f"{current_time - self.last_save_time:.0f} seconds")
                # Reset counters before generating
                self.completed_tests = 0
                self.last_save_time = current_time
                try:
                    self._generate_report()
                except Exception as e:
                    self._log_warning(f"Error generating periodic report: {e}")

    def pytest_sessionfinish(self, session, exitstatus):
        """Generate final report at session end."""
        self.session_complete = (exitstatus in (0, 1)
                                 and session.testscollected > 0
                                 and len(self.finished_nodeids)
                                 == session.testscollected)
        self._cancel_hang_timer()
        try:
            self._generate_report(is_final=True)
        except Exception as e:
            self._log_warning(f"Error generating final report: {e}")
        num_tests = len(
            self.logxml.node_reporters_ordered) if self.logxml else 0
        io_seconds = self._file_io_seconds
        self._log_info(
            f"Report file I/O over {num_tests} tests: "
            f"unfinished-list starts {io_seconds['unfinished_start']:.1f}s, "
            f"report writes {io_seconds['report_write']:.1f}s "
            f"(XML serialization {io_seconds['report_serialize']:.1f}s), "
            f"unfinished-list clears {io_seconds['unfinished_clear']:.1f}s")

    def _process_pending_reports(self):
        """Process all pending reports through LogXML (lightweight mode only)."""
        if not self.pending_reports:
            return

        report_count = len(self.pending_reports)
        self._log_info(
            f"Processing {report_count} pending reports through LogXML...")

        # Initialize LogXML if not already done
        if self.logxml is None:
            self._init_logxml()

        # Process all collected reports
        start_time = time.time()
        for report in self.pending_reports:
            if self.logxml:
                xml_report = report
                if report.outcome == "rerun":
                    # A rerun is a failed attempt. Keep the shared report intact
                    # so other plugins still see the retry status.
                    xml_report = copy.copy(report)
                    xml_report.outcome = "failed"
                self.logxml.pytest_runtest_logreport(xml_report)

        # Clear processed reports
        self.pending_reports.clear()

        elapsed = (time.time() - start_time) * 1000
        self._log_info(
            f"Processed {report_count} reports in {elapsed:.1f}ms ({elapsed/report_count:.2f}ms per report)"
        )

    def _generate_report(self, is_final=False):
        """
        Generate XML report with executed tests.

        Always writes to the same output file (self.xmlpath) for simplicity.

        Args:
            is_final: Kept for compatibility but not used (always writes to same file)
        """
        # Process pending reports (batch processing for performance)
        if self.pending_reports:
            self._process_pending_reports()

        if self.logxml is None or not self.logxml.node_reporters_ordered:
            return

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

                stats = self.logxml.stats
                numtests = sum(stats.values()) - getattr(
                    self.logxml, 'cnt_double_fail_tests', 0)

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
                for node_reporter in self.logxml.node_reporters_ordered:
                    suite_node.append(node_reporter.to_xml())

                testsuites = ET.Element("testsuites")
                testsuites.append(suite_node)
                xml_text = ET.tostring(testsuites, encoding="unicode")
                self._file_io_seconds["report_serialize"] += (
                    time.perf_counter() - serialize_start)
                logfile.write(xml_text)

            # Atomic rename to final location
            os.replace(temp_file, output_file)
            self._file_io_seconds["report_write"] += (time.perf_counter() -
                                                      write_start)

            self._log_info(
                f"{'Final report' if is_final else 'Periodic report'} generated with {numtests} tests: {output_file}"
            )

        except Exception as e:
            self._log_warning(f"Error in report generation: {e}")
            # Clean up temporary file if it exists
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass
            raise

        clear_start = time.perf_counter()
        self._clear_saved_unfinished_tests()
        self._file_io_seconds["unfinished_clear"] += (time.perf_counter() -
                                                      clear_start)

    def _clear_saved_unfinished_tests(self) -> None:
        """Clear completed records only after their XML has been published."""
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
            self._log_warning(
                f"Error clearing saved tests from {unfinished_test_path}: {e}")
            # Keep completed nodeids so the next successful save retries cleanup.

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

    def pytest_runtest_setup(self, item: "Item") -> None:
        """Arm a watchdog that dumps all thread stacks just before a hang is killed.

        The timer is armed once for the whole item at setup and cancelled when the
        teardown report arrives (see ``pytest_runtest_logreport``), so a hang
        anywhere in setup, call, or a fixture finalizer/teardown is captured while a
        completed test can never produce a dump. This also makes ``func_only``
        irrelevant: any phase overrunning the timeout dumps.
        """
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

    def _register_signal_handlers(self):
        """Register signal handlers for graceful shutdown on interruption."""

        def signal_handler(signum, frame):
            """Handle interrupt signals by saving current progress before exit."""
            signal_name = signal.Signals(signum).name
            self._log_warning(
                f"\n\nReceived {signal_name} signal. Saving test results before exit..."
            )

            # The stack dump for this signal is handled at C level by the
            # faulthandler.register(..., chain=True) installed in _setup_hang_dump
            # (which runs even if the main thread is stuck in native code); just
            # cancel the watchdog so it cannot also fire and interleave output.
            if self.dump_hang_traceback:
                self._cancel_hang_timer()

            try:
                # Process any pending reports first
                if self.pending_reports:
                    self._log_info(
                        f"Processing {len(self.pending_reports)} pending test reports before exit..."
                    )
                    self._process_pending_reports()

                # Save current progress with all completed tests
                if self.logxml and self.logxml.node_reporters_ordered:
                    self._log_info(
                        f"Saving {len(self.logxml.node_reporters_ordered)} test results..."
                    )
                    self._generate_report(is_final=True)
                    self._log_info(
                        f"✅ Successfully saved test results to {self.xmlpath}")
                else:
                    self._log_warning("No test results to save")

            except Exception as e:
                self._log_warning(
                    f"Failed to save results on interruption: {e}")

            # Re-raise the signal to continue normal termination
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

        # Register handlers for common interrupt signals
        try:
            signal.signal(signal.SIGINT, signal_handler)  # Ctrl+C
            signal.signal(signal.SIGTERM, signal_handler)  # Termination signal
            self._log_info(
                "Registered signal handlers for graceful shutdown (SIGINT, SIGTERM)"
            )
        except (AttributeError, ValueError) as e:
            # Signal handling might not be available on all platforms
            self._log_warning(
                f"Could not register signal handlers (not supported on this platform): {e}"
            )
