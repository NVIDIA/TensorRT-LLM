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
"""The one command that runs every serve CPU test, as the CPU CI stage runs them.

    LLM_MODELS_ROOT=... PYTHONPATH=tests python3 -m test_common.serve.cpu_tests [--list] [pytest args...]

Reads the CPU test-db list, keeps the entries whose files are serve CPU tests,
and runs one pytest process per kept entry from ``tests/`` with
``tests/unittest`` on ``PYTHONPATH`` — one process per entry, as the CPU stage
does — so process-global state does not leak between entries. Extra arguments go
to every process. Each entry has a 3600-second subprocess bound. A timed-out
entry returns 124; later entries still run. Exits with the first non-zero exit
code, or 0. CLI cancellation stops the current entry and its workers without
starting another entry. Signals are recorded from launch through cleanup, with
one-second cancellation checks against the original entry deadline. A private
Linux child owner retains detached orphans and reports the pytest result only
after its children are stopped and reaped. Imported callers keep their signal
and child-subreaper policies.
"""

import argparse
import ctypes
import os
import selectors
import shlex
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import psutil
import yaml

__all__ = ["Entry", "select_entries"]

REPO_ROOT = Path(__file__).resolve().parents[3]
CPU_LIST = REPO_ROOT / "tests" / "integration" / "test_lists" / "test-db" / "l0_cpu.yml"
_ENTRY_TIMEOUT_SECONDS = 3600
_PR_SET_CHILD_SUBREAPER = 36

_MODULE_MARKERS = (
    "tensorrt_llm.serve",
    "tensorrt_llm.commands.serve",
    "from tensorrt_llm.commands import serve",
    "test_common.serve",
)


@dataclass(frozen=True)
class Entry:
    """One kept test-db entry with the targets it runs."""

    entry: str  # the test-db line, e.g. "unittest/serve"
    targets: Tuple[str, ...]  # pytest targets relative to tests/


def _iter_test_entries(data) -> List[str]:
    """Every string test entry of a test-db document, in file order."""
    entries: List[str] = []

    def _walk(node) -> None:
        if isinstance(node, str):
            entries.append(node)
        elif isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            for value in node.values():
                _walk(value)

    _walk(data)
    return entries


def _is_serve_cpu_test(path: Path) -> bool:
    """Whether one test file is a serve CPU test.

    The file must contain the literal ``pytest.mark.cpu_only`` (the CPU stage
    collects nothing from it otherwise) and either live under
    ``tests/unittest/serve/`` or mention a serve module or ``test_common.serve``
    in its text. The path condition catches files that name no module, such as
    checks over the test tree itself.
    """
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return False
    if "pytest.mark.cpu_only" not in text:
        return False
    serve_dir = REPO_ROOT / "tests" / "unittest" / "serve"
    if serve_dir in path.parents:
        return True
    return any(marker in text for marker in _MODULE_MARKERS)


def select_entries(cpu_list: Path = CPU_LIST) -> Tuple[List[Entry], List[str]]:
    """(kept entries with targets, notes about skipped entries)."""
    data = yaml.safe_load(cpu_list.read_text())
    tests_root = REPO_ROOT / "tests"
    kept: List[Entry] = []
    notes: List[str] = []
    for raw_entry in _iter_test_entries(data):
        entry = raw_entry.strip()
        if not entry.startswith("unittest/"):
            continue
        args = shlex.split(entry)
        ignored = []
        index = 1
        while index < len(args):
            option = args[index]
            if option.startswith("--ignore=") and option != "--ignore=":
                ignored.append((tests_root / option.partition("=")[2]).resolve())
            elif (
                option == "--ignore"
                and index + 1 < len(args)
                and not args[index + 1].startswith("-")
            ):
                index += 1
                ignored.append((tests_root / args[index]).resolve())
            else:
                break
            index += 1
        if index < len(args):
            # Other options and test-list markers are not reproduced by this runner.
            notes.append(f"skipped (has options): {entry}")
            continue
        entry = args[0]
        target = entry.split("::")[0].rstrip("/")
        path = tests_root / target
        if "::" in entry:
            # A node-id entry runs only that node, never the whole file.
            if path.is_file() and _is_serve_cpu_test(path):
                kept.append(Entry(entry=raw_entry, targets=(entry,)))
            continue
        if path.is_file():
            if _is_serve_cpu_test(path):
                kept.append(Entry(entry=raw_entry, targets=(target,)))
            continue
        if path.is_dir():
            selected = tuple(
                str(candidate.relative_to(tests_root))
                for candidate in sorted(path.rglob("test_*.py"))
                if not any(candidate.resolve().is_relative_to(skip) for skip in ignored)
                if _is_serve_cpu_test(candidate)
            )
            if selected:
                kept.append(Entry(entry=raw_entry, targets=selected))
    return kept, notes


@contextmanager
def _entry_cancellation(enabled: bool) -> Iterator[List[int]]:
    """Record CLI cancellation until the owned entry has been cleaned up."""
    received: List[int] = []

    def record_signal(signum: int, _frame: object) -> None:
        received.append(signum)

    try:
        if enabled:
            for signum in (signal.SIGINT, signal.SIGTERM):
                signal.signal(signum, record_signal)
        yield received
    finally:
        if enabled:
            for signum in (signal.SIGINT, signal.SIGTERM):
                signal.signal(signum, _interrupt)


def _stop_owned_children(process: Optional[subprocess.Popen]) -> None:
    owner = psutil.Process()
    deadline = time.monotonic() + 5
    while children := owner.children():
        if time.monotonic() >= deadline:
            raise RuntimeError("Test children survived cleanup")
        for child in children:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        for child in children:
            child_pid, status = os.waitpid(child.pid, os.WNOHANG)
            if process is not None and child_pid == process.pid:
                process.returncode = os.waitstatus_to_exitcode(status)
        time.sleep(min(0.01, max(0, deadline - time.monotonic())))


def _entry_owner(control_fd: int, command: Sequence[str]) -> int:
    with (
        socket.socket(fileno=control_fd) as control,
        _entry_cancellation(True) as interrupted,
        selectors.DefaultSelector() as selector,
    ):
        selector.register(control, selectors.EVENT_READ)
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [
            ctypes.c_int,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
        ]
        libc.prctl.restype = ctypes.c_int
        if libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        process = None
        try:
            if not interrupted and not selector.select(0):
                process = subprocess.Popen(command, start_new_session=True)
                while not interrupted:
                    if (
                        os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                        is not None
                    ):
                        break
                    if selector.select(0.05):
                        break
        finally:
            _stop_owned_children(process)
        returncode = (
            128 + interrupted[0]
            if interrupted
            else process.returncode
            if process is not None
            else 0
        )
        try:
            control.sendall(f"{returncode}\n".encode())
        except BrokenPipeError:
            return 0
    return 0


def main(argv: Optional[Sequence[str]] = None, *, _handle_signals: bool = False) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m test_common.serve.cpu_tests",
        description="Run every serve CPU test, one pytest process per test-db entry.",
    )
    parser.add_argument(
        "--list", action="store_true", help="print the kept entries and their targets"
    )
    args, pytest_args = parser.parse_known_args(argv)

    kept, notes = select_entries()
    if args.list:
        for note in notes:
            print(note)
        for entry in kept:
            print(entry.entry)
            for target in entry.targets:
                print(f"  {target}")
        return 0

    if not os.environ.get("LLM_MODELS_ROOT"):
        print(
            "LLM_MODELS_ROOT is not set. Some selected tests read model files through "
            "autouse fixtures and would error in setup; set LLM_MODELS_ROOT and rerun.",
            file=sys.stderr,
        )
        return 2

    env = dict(os.environ)
    unittest_dir = str(REPO_ROOT / "tests" / "unittest")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (unittest_dir, env.get("PYTHONPATH", "")) if part
    )
    first_failure = 0
    for note in notes:
        print(note)
    for entry in kept:
        command = [sys.executable, "-m", "pytest", "-m", "cpu_only", *entry.targets, *pytest_args]
        print(f"[{entry.entry}] {' '.join(command)}")
        with _entry_cancellation(_handle_signals) as interrupted:
            control, child_control = socket.socketpair(type=socket.SOCK_SEQPACKET)
            with control, child_control, selectors.DefaultSelector() as selector:
                process = None
                result = None
                try:
                    if interrupted:
                        raise SystemExit(128 + interrupted[0])
                    selector.register(control, selectors.EVENT_READ)
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--entry-owner",
                            str(child_control.fileno()),
                            *command,
                        ],
                        cwd=REPO_ROOT / "tests",
                        env=env,
                        start_new_session=True,
                        pass_fds=(child_control.fileno(),),
                    )
                    child_control.close()
                    deadline = time.monotonic() + _ENTRY_TIMEOUT_SECONDS
                    while True:
                        if interrupted:
                            raise SystemExit(128 + interrupted[0])
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            print(
                                f"[{entry.entry}] timed out after {_ENTRY_TIMEOUT_SECONDS} seconds",
                                file=sys.stderr,
                            )
                            returncode = 124
                            break
                        if not selector.select(min(1, remaining)):
                            continue
                        result = control.recv(32)
                        if not result:
                            raise RuntimeError("Test child owner exited without a result")
                        returncode = int(result)
                        break
                finally:
                    child_control.close()
                    control.shutdown(socket.SHUT_WR)
                    cleanup_deadline = time.monotonic() + 10
                    try:
                        if result is None:
                            control.settimeout(10)
                            result = control.recv(32)
                            if result:
                                int(result)
                            elif process is not None:
                                raise RuntimeError("Test child owner exited without a result")
                    finally:
                        if process is not None:
                            process.wait(timeout=max(0, cleanup_deadline - time.monotonic()))
        if interrupted:
            raise SystemExit(128 + interrupted[0])
        if returncode != 0 and first_failure == 0:
            first_failure = returncode
    return first_failure


def _interrupt(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, _interrupt)
    if sys.argv[1:2] == ["--entry-owner"]:
        sys.exit(_entry_owner(int(sys.argv[2]), sys.argv[3:]))
    sys.exit(main(_handle_signals=True))
