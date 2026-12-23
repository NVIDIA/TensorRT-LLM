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
"""Run pytest for regular and isolated tests, and rerun the eligible failures."""

import codecs
import collections
import io
import os
import re
import selectors
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import test_rerun
import timeout_snapshot

from . import SetupError
from .commands import append_target_files, build_isolated_command, build_rerun_command
from .console import format_duration, print_banner, print_phase_summary
from .render import COLLECT_TIMEOUT_SECONDS
from .results import count_xml_results, print_xml_failure_summary

# Matches pytest output lines that prove collection finished and the session
# moved on to running tests (or reported an empty/errored collection summary).
_COLLECTION_DONE_RE = re.compile(
    r"(?:^|collecting \.\.\. )collected \d+ items?\b"
    r"|::.*\b(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)\b"
    r"|no tests ran in |ERRORS\s*=+"
)

# Isolation tests that finish in under this many seconds almost certainly
# failed before the test body ran (server not ready, import error, etc.).
_FAST_FAILURE_THRESHOLD_SECS = 120

# Output kept from the end of a failed pytest session, and the size cap of
# failure_evidence.log, which Jenkins matches against the infra-failure signatures.
_OUTPUT_TAIL_BYTES = 2 * 1024 * 1024
FAILURE_EVIDENCE_LOG = "failure_evidence.log"
_RUN_TAG_ENV = "TRTLLM_CI_RUN_TAG"
_ORPHAN_PIPE_EOF_GRACE_SECS = 2.0
_POST_SIGKILL_WAIT_SECS = 2.0
_TAGGED_SCAN_TIMEOUT_SECS = 2.0
_TAGGED_SCAN_MAX_WORKERS = 16
_TAGGED_ENV_SCAN_SCRIPT = (
    "import queue, sys, threading\n"
    "proc_root = sys.argv[1]\n"
    "needle = sys.argv[2].encode('utf-8')\n"
    "pids = sys.argv[3:]\n"
    "work = queue.SimpleQueue()\n"
    "for raw_pid in pids:\n"
    "    work.put(raw_pid)\n"
    "lock = threading.Lock()\n"
    "def worker():\n"
    "    while True:\n"
    "        try:\n"
    "            raw_pid = work.get_nowait()\n"
    "        except queue.Empty:\n"
    "            return\n"
    "        try:\n"
    "            with open(f'{proc_root}/{raw_pid}/environ', 'rb') as fh:\n"
    "                raw = fh.read()\n"
    "        except OSError:\n"
    "            continue\n"
    "        if needle in raw.split(b'\\x00'):\n"
    "            with lock:\n"
    "                sys.stdout.write(raw_pid + '\\n')\n"
    "                sys.stdout.flush()\n"
    "workers = [\n"
    "    threading.Thread(target=worker, daemon=True)\n"
    f"    for _ in range(min(len(pids), {_TAGGED_SCAN_MAX_WORKERS}))\n"
    "]\n"
    "for t in workers:\n"
    "    t.start()\n"
    "for t in workers:\n"
    "    t.join()\n"
)


class _TaggedScanResult(NamedTuple):
    pids: list[int]
    complete: bool


@dataclass
class RunOutcome:
    """The XMLs and verdict of one pytest run and its reruns."""

    # XML of the first run; it may be missing if pytest died before writing it.
    result_xml: str
    # XMLs written by the reruns, in rerun order.
    rerun_xmls: list = field(default_factory=list)
    # Some test still failed (or crashed) when rerun.
    failed_after_rerun: bool = False
    # Some test failed but the stage's rerun policy did not rerun it (rerun_0.txt),
    # e.g. it did not finish, or ran too long with no matching failure signature.
    not_rerun: bool = False
    # Output tails of the sessions behind the verdict: the reruns that failed
    # (failed_after_rerun) and the first run (not_rerun).
    failed_rerun_logs: list = field(default_factory=list)
    first_run_log: str = None


def _count_lines(path):
    return len([line for line in Path(path).read_text().splitlines() if line.strip()])


def _wait_until(
    predicate: Callable[[], bool],
    timeout: float,
    poll_interval: float = 0.02,
) -> bool:
    """Poll ``predicate`` until it returns True or ``timeout`` seconds elapse."""
    deadline = time.monotonic() + timeout
    while True:
        if predicate():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(poll_interval, remaining))


def _read_proc_stat(pid: int) -> tuple[str, int, int] | None:
    """Return ``(state, pgrp, starttime)`` from ``/proc/<pid>/stat``, or None."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = stat.rsplit(")", 1)[1].split()
        return fields[0], int(fields[2]), int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def _iter_live_proc_entries() -> Iterator[tuple[int, Path, int, int]]:
    """Yield ``(pid, entry, pgrp, starttime)`` for non-zombie ``/proc`` processes."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        proc_stat = _read_proc_stat(pid)
        if proc_stat is None:
            continue
        state, pgrp, starttime = proc_stat
        if state == "Z":
            continue
        yield pid, entry, pgrp, starttime


def _process_group_has_live_members(pgid: int) -> bool:
    """Return True if any non-zombie process still belongs to ``pgid``."""
    try:
        os.killpg(pgid, 0)
    except OSError:
        return False
    if Path("/proc").is_dir():
        return any(pgrp == pgid for _, _, pgrp, _ in _iter_live_proc_entries())
    return True


def _collect_proc_candidates(min_starttime: int | None) -> list[int]:
    """Return same-UID non-zombie PIDs started at or after ``min_starttime``."""
    self_pid = os.getpid()
    uid = os.getuid()
    candidates: list[int] = []
    for pid, entry, _, starttime in _iter_live_proc_entries():
        if pid == self_pid:
            continue
        if min_starttime is not None and starttime < min_starttime:
            continue
        try:
            if entry.stat().st_uid != uid:
                continue
        except OSError:
            continue
        candidates.append(pid)
    return sorted(candidates)


def _terminate_helper(helper: subprocess.Popen[bytes]) -> None:
    try:
        helper.kill()
    except OSError:
        pass
    try:
        helper.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        pass


def _scan_proc_candidates_with_helper(
    candidate_pids: list[int],
    needle: bytes,
    *,
    proc_root: str = "/proc",
) -> _TaggedScanResult:
    """Read ``<proc_root>/<pid>/environ`` in a timed helper subprocess to bound lock stalls."""
    helper_env = {k: v for k, v in os.environ.items() if k != _RUN_TAG_ENV}
    try:
        helper = subprocess.Popen(
            [
                sys.executable,
                "-S",
                "-c",
                _TAGGED_ENV_SCAN_SCRIPT,
                proc_root,
                needle.decode("utf-8"),
                *(str(pid) for pid in candidate_pids),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=helper_env,
        )
    except OSError as exc:
        print(
            f"[ORPHAN-CLEANUP] Tagged process scan helper failed to start ({exc}); "
            "skipping in-process /proc scan.",
            flush=True,
        )
        return _TaggedScanResult([], False)

    assert helper.stdout is not None
    fd = helper.stdout.fileno()
    matched: list[int] = []
    pending = b""
    timed_out = False
    deadline = time.monotonic() + _TAGGED_SCAN_TIMEOUT_SECS
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                events = selector.select(timeout=min(0.05, remaining))
                if not events:
                    continue
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                pending += chunk
                while b"\n" in pending:
                    raw_line, pending = pending.split(b"\n", 1)
                    try:
                        matched.append(int(raw_line))
                    except ValueError:
                        continue
    finally:
        helper.stdout.close()

    if timed_out:
        _terminate_helper(helper)
        result = sorted(set(matched))
        print(
            f"[ORPHAN-CLEANUP] Tagged process scan timed out after "
            f"{_TAGGED_SCAN_TIMEOUT_SECS:.1f}s; continuing with {len(result)} matched pid(s).",
            flush=True,
        )
        return _TaggedScanResult(result, False)

    try:
        rc = helper.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        _terminate_helper(helper)
        result = sorted(set(matched))
        print(
            f"[ORPHAN-CLEANUP] Tagged process scan helper failed to exit after EOF; "
            f"continuing with {len(result)} matched pid(s).",
            flush=True,
        )
        return _TaggedScanResult(result, False)
    result = sorted(set(matched))
    if rc != 0:
        print(
            f"[ORPHAN-CLEANUP] Tagged process scan helper exited with status {rc}; "
            f"continuing with {len(result)} matched pid(s).",
            flush=True,
        )
        return _TaggedScanResult(result, False)
    return _TaggedScanResult(result, True)


def _scan_tagged_pids(
    run_tag: str | None,
    min_starttime: int | None = None,
) -> _TaggedScanResult:
    """Return live non-zombie PIDs carrying ``TRTLLM_CI_RUN_TAG=<run_tag>`` and completeness."""
    if not run_tag:
        return _TaggedScanResult([], True)
    if Path("/proc").is_dir():
        candidates = _collect_proc_candidates(min_starttime)
        if not candidates:
            return _TaggedScanResult([], True)
        needle = f"{_RUN_TAG_ENV}={run_tag}".encode()
        return _scan_proc_candidates_with_helper(candidates, needle)

    self_pid = os.getpid()
    uid = os.getuid() if hasattr(os, "getuid") else None
    try:
        import psutil
    except ImportError:
        return _TaggedScanResult([], True)
    pids: list[int] = []
    for proc in psutil.process_iter(["pid", "status", "uids"]):
        pid = proc.info["pid"]
        if pid == self_pid or proc.info.get("status") == psutil.STATUS_ZOMBIE:
            continue
        uids = proc.info.get("uids")
        if uid is not None and uids is not None and uids.real != uid:
            continue
        try:
            if proc.environ().get(_RUN_TAG_ENV) == run_tag:
                pids.append(pid)
        except psutil.Error:
            continue
    return _TaggedScanResult(sorted(pids), True)


def _record_proc_starttimes(pids: list[int]) -> dict[int, int]:
    """Capture ``/proc/<pid>/stat`` starttimes for previously matched PIDs."""
    if not Path("/proc").is_dir():
        return {}
    starttimes: dict[int, int] = {}
    for pid in pids:
        proc_stat = _read_proc_stat(pid)
        if proc_stat is not None and proc_stat[0] != "Z":
            starttimes[pid] = proc_stat[2]
    return starttimes


def _live_known_pids(known_starttimes: dict[int, int]) -> list[int]:
    """Return recorded PIDs that are still alive at their original starttime."""
    live: list[int] = []
    for pid, saved_start in known_starttimes.items():
        proc_stat = _read_proc_stat(pid)
        if proc_stat is not None and proc_stat[0] != "Z" and proc_stat[2] == saved_start:
            live.append(pid)
    return live


def _filter_outside_pgid(pids: list[int], pgid: int) -> list[int]:
    """Return only PIDs whose process group differs from ``pgid``."""
    outside: list[int] = []
    for pid in pids:
        try:
            if os.getpgid(pid) != pgid:
                outside.append(pid)
        except OSError:
            continue
    return outside


def _describe_pid(pid: int) -> str:
    """Return a redacted ``pid (name)`` label without command-line arguments."""
    try:
        comm = Path(f"/proc/{pid}/comm").read_text(errors="replace").strip()
        if comm:
            return f"{pid} ({comm})"
    except OSError:
        pass
    try:
        import psutil
    except ImportError:
        return str(pid)
    try:
        name = psutil.Process(pid).name()
        if name:
            return f"{pid} ({name})"
    except psutil.Error:
        pass
    return str(pid)


def _signal_pids(pids: list[int] | set[int], sig: int) -> None:
    for pid in sorted(pids):
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def _wait_for_tagged_exit(
    run_tag: str | None,
    min_starttime: int | None,
    tracked: dict[int, int],
    *,
    timeout: float,
    poll_interval: float = 0.02,
    check_pgid: int | None = None,
    on_new_signal: int | None = None,
) -> tuple[bool, _TaggedScanResult | None]:
    """Wait until tracked PIDs (and optional process group) exit and a scan finds none."""
    signaled = dict(tracked)
    last_scan: _TaggedScanResult | None = None
    next_scan_at: float | None = None

    def _run_scan() -> _TaggedScanResult:
        nonlocal last_scan, next_scan_at
        last_scan = _scan_tagged_pids(run_tag, min_starttime=min_starttime)
        next_scan_at = time.monotonic() + 0.1
        if on_new_signal is not None and last_scan.pids:
            new_starttimes = _record_proc_starttimes(last_scan.pids)
            new_pids = [
                pid
                for pid in last_scan.pids
                if pid not in signaled
                or (pid in new_starttimes and signaled[pid] != new_starttimes[pid])
            ]
            if new_pids:
                for pid in new_pids:
                    if pid in new_starttimes:
                        signaled[pid] = new_starttimes[pid]
                _signal_pids(new_pids, on_new_signal)
        return last_scan

    def _done() -> bool:
        if on_new_signal is not None:
            if next_scan_at is None or time.monotonic() >= next_scan_at:
                _run_scan()
            if check_pgid is not None and _process_group_has_live_members(check_pgid):
                return False
            if _live_known_pids(signaled):
                return False
            assert last_scan is not None
            return not last_scan.complete or not last_scan.pids

        if check_pgid is not None and _process_group_has_live_members(check_pgid):
            return False
        if _live_known_pids(signaled):
            return False
        if next_scan_at is not None and time.monotonic() < next_scan_at:
            return False
        scan = _run_scan()
        return not scan.complete or not scan.pids

    finished = _wait_until(_done, timeout=timeout, poll_interval=poll_interval)
    verified = finished and (last_scan is not None and last_scan.complete and not last_scan.pids)
    return verified, last_scan


def _cleanup_leftover_tagged_processes(
    run_tag: str | None,
    min_starttime: int | None = None,
) -> None:
    """Terminate surviving detached descendants tagged with ``run_tag``."""
    initial_scan = _scan_tagged_pids(run_tag, min_starttime=min_starttime)
    leftover = initial_scan.pids
    if not leftover:
        if not initial_scan.complete:
            print(
                "[ORPHAN-CLEANUP] WARNING: Tagged process scan was incomplete; "
                "surviving descendants could not be verified.",
                flush=True,
            )
        return
    known_starttimes = _record_proc_starttimes(leftover)
    details = ", ".join(_describe_pid(pid) for pid in leftover)
    print(
        f"[ORPHAN-CLEANUP] Found {len(leftover)} surviving descendant process(es) "
        f"after pytest exited ({details}); sending SIGTERM.",
        flush=True,
    )
    _signal_pids(leftover, signal.SIGTERM)
    verified, last_scan = _wait_for_tagged_exit(
        run_tag, min_starttime, known_starttimes, timeout=2.0
    )
    if not verified:
        rescan = (
            last_scan
            if last_scan is not None
            else _scan_tagged_pids(run_tag, min_starttime=min_starttime)
        )
        survivors = sorted(set(rescan.pids).union(_live_known_pids(known_starttimes)))
        if survivors:
            survivor_starttimes = {
                **known_starttimes,
                **_record_proc_starttimes(survivors),
            }
            survivor_details = ", ".join(_describe_pid(pid) for pid in survivors)
            print(
                f"[ORPHAN-CLEANUP] Escalating to SIGKILL for {len(survivors)} surviving "
                f"process(es) ({survivor_details}).",
                flush=True,
            )
            _signal_pids(survivors, signal.SIGKILL)
            cleaned, _ = _wait_for_tagged_exit(
                run_tag,
                min_starttime,
                survivor_starttimes,
                timeout=_POST_SIGKILL_WAIT_SECS,
                poll_interval=0.01,
                on_new_signal=signal.SIGKILL,
            )
            if not cleaned:
                print(
                    "[ORPHAN-CLEANUP] WARNING: Descendant cleanup did not confirm full exit "
                    "after SIGKILL.",
                    flush=True,
                )
        elif not rescan.complete:
            print(
                "[ORPHAN-CLEANUP] WARNING: Tagged process rescan was incomplete; "
                "surviving descendants could not be verified.",
                flush=True,
            )


def _kill_process_tree(
    proc: subprocess.Popen[bytes],
    run_tag: str | None = None,
    min_starttime: int | None = None,
) -> None:
    """Send SIGTERM to the group and detached tagged descendants, then SIGKILL survivors."""
    children = []
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            children = psutil.Process(proc.pid).children(recursive=True)
        except psutil.Error:
            pass
    # Signal the process group before scanning /proc/<pid>/environ so a wedged
    # descendant cannot delay SIGTERM to pytest itself.
    pg_signaled = False
    try:
        # Phase-2 pytest does not install a SIGUSR1 handler, whereas CI's
        # periodic_junit plugin registers C-level faulthandler on SIGTERM.
        os.killpg(proc.pid, signal.SIGTERM)
        pg_signaled = True
    except (ProcessLookupError, OSError):
        pass
    tagged_scan = _scan_tagged_pids(run_tag, min_starttime=min_starttime)
    tagged_pids = tagged_scan.pids
    known_starttimes = _record_proc_starttimes(tagged_pids)
    extra_sigterm = _filter_outside_pgid(tagged_pids, proc.pid) if pg_signaled else tagged_pids
    if extra_sigterm:
        _signal_pids(extra_sigterm, signal.SIGTERM)
    grace_deadline = time.monotonic() + 2.0
    if psutil is not None and children:
        # Under shell=True, /bin/sh can exit immediately on SIGTERM while the
        # child pytest process is still dumping stacks; wait on descendants too.
        psutil.wait_procs(children, timeout=max(0.0, grace_deadline - time.monotonic()))
    try:
        proc.wait(timeout=max(0.0, grace_deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        pass
    remaining_grace = grace_deadline - time.monotonic()
    if tagged_pids and remaining_grace > 0:
        _wait_for_tagged_exit(run_tag, min_starttime, known_starttimes, timeout=remaining_grace)
    if psutil is not None:
        for child in children:
            try:
                child.kill()
            except psutil.Error:
                pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        proc.kill()
    remaining_tagged = sorted(
        set(_scan_tagged_pids(run_tag, min_starttime=min_starttime).pids).union(
            _live_known_pids(known_starttimes)
        )
    )
    if remaining_tagged:
        known_starttimes = {
            **known_starttimes,
            **_record_proc_starttimes(remaining_tagged),
        }
        _signal_pids(remaining_tagged, signal.SIGKILL)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    if psutil is not None and children:
        psutil.wait_procs(children, timeout=5)
    # Wait briefly for any reparented non-zombie descendants in the process
    # group to exit after SIGKILL (e.g. a worker still holding stdout after its
    # leader exited), without waiting on unreaped zombies under non-reaping PID 1.
    cleaned, _ = _wait_for_tagged_exit(
        run_tag,
        min_starttime,
        known_starttimes,
        timeout=_POST_SIGKILL_WAIT_SECS,
        poll_interval=0.01,
        check_pgid=proc.pid,
        on_new_signal=signal.SIGKILL,
    )
    if not cleaned:
        print(
            "[ORPHAN-CLEANUP] WARNING: Descendant cleanup did not confirm full exit after SIGKILL.",
            flush=True,
        )


class _StdoutLineReader:
    """Stream decoded lines from ``proc.stdout`` with a bounded post-exit drain."""

    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdout is not None
        self._proc = proc
        self._fd = proc.stdout.fileno()
        self._decoder = io.IncrementalNewlineDecoder(
            codecs.getincrementaldecoder("utf-8")(errors="replace"),
            translate=True,
        )
        self._pending = ""
        self.eof = False

    def _decode_chunk(self, chunk: bytes) -> Iterator[str]:
        self._pending += self._decoder.decode(chunk)
        while "\n" in self._pending:
            line, self._pending = self._pending.split("\n", 1)
            yield line + "\n"

    def _flush(self) -> Iterator[str]:
        self._pending += self._decoder.decode(b"", final=True)
        if self._pending:
            line = self._pending
            self._pending = ""
            yield line

    def iter_lines(self) -> Iterator[str]:
        """Yield lines until EOF or ``_ORPHAN_PIPE_EOF_GRACE_SECS`` after exit."""
        exited_at: float | None = None
        with selectors.DefaultSelector() as selector:
            selector.register(self._fd, selectors.EVENT_READ)
            while True:
                if exited_at is None and self._proc.poll() is not None:
                    exited_at = time.monotonic()
                if exited_at is not None:
                    remaining = exited_at + _ORPHAN_PIPE_EOF_GRACE_SECS - time.monotonic()
                    if remaining <= 0:
                        break
                    wait_timeout = min(0.05, remaining)
                else:
                    wait_timeout = 0.2
                events = selector.select(timeout=wait_timeout)
                if not events:
                    continue
                chunk = os.read(self._fd, 65536)
                if not chunk:
                    self.eof = True
                    break
                yield from self._decode_chunk(chunk)
        if self.eof:
            yield from self._flush()

    def drain_remaining(self, timeout: float = 0.5) -> Iterator[str]:
        """Drain output flushed while post-exit cleanup terminates surviving descendants."""
        if self.eof:
            return
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self._fd, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                events = selector.select(timeout=min(0.05, remaining))
                if not events:
                    break
                chunk = os.read(self._fd, 65536)
                if not chunk:
                    self.eof = True
                    break
                yield from self._decode_chunk(chunk)
        yield from self._flush()


def run_pytest(
    pytest_cmd,
    working_dir,
    tail_lines=0,
    log_path=None,
    collection_timeout=COLLECT_TIMEOUT_SECONDS,
):
    """Execute a pytest command and return the exit code and duration.

    The output is streamed through to stdout, and its last ``_OUTPUT_TAIL_BYTES``
    are kept in memory. Each invocation exports a unique ``TRTLLM_CI_RUN_TAG``,
    bounds post-exit stdout draining to ``_ORPHAN_PIPE_EOF_GRACE_SECS`` (2 s),
    sweeps surviving tagged descendants after pytest exits, and drains any final
    output emitted during that sweep. If ``collection_timeout`` is set and
    expires before pytest finishes collecting, the process group is terminated
    and ``SetupError`` is raised so callers can treat it as a retryable
    setup/infra failure.

    Args:
        pytest_cmd: The full pytest command string.
        working_dir: Working directory for pytest execution.
        tail_lines: When > 0, return the last N output lines as the third tuple
            element.  Use for isolation tests so collection errors that
            disappear between the session header and the summary line are
            captured and can be re-printed in the [FAST FAILURE] banner.
        log_path: When set and pytest fails, the kept output is written there.
        collection_timeout: Max seconds allowed before pytest finishes collection.
            Pass None to disable.

    Returns:
        Tuple of (exit_code, duration_seconds, captured_tail: list[str]).
        captured_tail is an empty list when tail_lines == 0.
    """
    print(f"Running pytest: {pytest_cmd}")
    sys.stdout.flush()
    t0 = time.monotonic()

    buf: collections.deque[str] = collections.deque()
    buf_bytes = 0
    run_tag = f"ci-run-{os.getpid()}-{uuid.uuid4().hex}"
    # PYTHONUNBUFFERED=1 prevents pytest from block-buffering stdout when
    # it detects a pipe (non-tty), which would otherwise delay or lose
    # collection-error output before the process exits.
    # SPT_NOENV=1 stops setproctitle (used by pytest-xdist and Ray workers)
    # from clearing /proc/<pid>/environ and hiding TRTLLM_CI_RUN_TAG.
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "SPT_NOENV": "1",
        _RUN_TAG_ENV: run_tag,
    }
    collection_lock = threading.Lock()
    collection_timed_out = threading.Event()
    collection_done = False
    deferred_sigterm: list[int] = []
    proc = None
    min_starttime: int | None = None
    reader: _StdoutLineReader | None = None
    timer = None
    timer_started = False

    def _consume_line(line: str) -> None:
        nonlocal buf_bytes
        sys.stdout.write(line)
        sys.stdout.flush()
        buf.append(line)
        buf_bytes += len(line)
        while buf_bytes > _OUTPUT_TAIL_BYTES and len(buf) > 1:
            buf_bytes -= len(buf.popleft())

    def _on_collection_timeout() -> None:
        with collection_lock:
            if collection_done or proc is None:
                return
            collection_timed_out.set()
        print(
            f"\n[COLLECTION-TIMEOUT] pytest did not finish collection within "
            f"{int(collection_timeout)}s; terminating process group {proc.pid}.",
            flush=True,
        )
        _kill_process_tree(proc, run_tag=run_tag, min_starttime=min_starttime)

    def _record_sigterm(signum: int, _frame: object) -> None:
        deferred_sigterm.append(signum)

    def _raise_sigterm(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    prev_sigterm = None
    if threading.current_thread() is threading.main_thread():
        if signal.getsignal(signal.SIGTERM) is not signal.SIG_IGN:
            # Record SIGTERM without raising during startup so Popen and
            # watchdog initialization cannot be interrupted mid-transition.
            prev_sigterm = signal.signal(signal.SIGTERM, _record_sigterm)

    completed = False
    try:
        if deferred_sigterm:
            raise SystemExit(128 + deferred_sigterm[0])
        proc = subprocess.Popen(
            pytest_cmd,
            shell=True,
            cwd=working_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        proc_stat = _read_proc_stat(proc.pid)
        if proc_stat is not None:
            min_starttime = proc_stat[2]
        if deferred_sigterm:
            raise SystemExit(128 + deferred_sigterm[0])
        if collection_timeout is not None and collection_timeout > 0:
            timer = threading.Timer(collection_timeout, _on_collection_timeout)
            timer.daemon = True
            if deferred_sigterm:
                raise SystemExit(128 + deferred_sigterm[0])
            timer.start()
            timer_started = True
        if deferred_sigterm:
            raise SystemExit(128 + deferred_sigterm[0])
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, _raise_sigterm)
        # Re-check after switching handlers in case SIGTERM arrived just before.
        if deferred_sigterm:
            raise SystemExit(128 + deferred_sigterm[0])
        reader = _StdoutLineReader(proc)
        for line in reader.iter_lines():
            if not collection_done and _COLLECTION_DONE_RE.search(line):
                with collection_lock:
                    collection_done = True
                if timer is not None:
                    timer.cancel()
            _consume_line(line)
        proc.wait()
        completed = True
    finally:
        try:
            if prev_sigterm is not None:
                # Record SIGTERM during teardown without aborting cleanup;
                # propagate it afterward instead of masking cancellation as SetupError.
                signal.signal(signal.SIGTERM, _record_sigterm)
            with collection_lock:
                collection_done = True
            try:
                if timer is not None:
                    timer.cancel()
                    can_join = (
                        timer.ident is not None
                        if isinstance(timer, threading.Thread)
                        else timer_started
                    )
                    if can_join:
                        # Always join started timers so they never outlive run_pytest()
                        # and timed-out timers finish _kill_process_tree() before raising.
                        timer.join(timeout=20)
            finally:
                try:
                    if proc is not None and not collection_timed_out.is_set():
                        if completed:
                            _cleanup_leftover_tagged_processes(run_tag, min_starttime=min_starttime)
                        else:
                            _kill_process_tree(proc, run_tag=run_tag, min_starttime=min_starttime)
                    if reader is not None and not reader.eof:
                        try:
                            for line in reader.drain_remaining():
                                _consume_line(line)
                        except OSError:
                            pass
                finally:
                    if proc is not None and proc.stdout is not None:
                        proc.stdout.close()
        finally:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)

    if deferred_sigterm:
        raise SystemExit(128 + deferred_sigterm[0])

    rc = proc.returncode
    elapsed = time.monotonic() - t0
    print(f"Pytest finished with exit code {rc} ({format_duration(elapsed)})")

    if log_path and (rc != 0 or collection_timed_out.is_set()):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        Path(log_path).write_text("".join(buf))
    if collection_timed_out.is_set():
        raise SetupError(
            f"pytest collection timed out after {int(collection_timeout)}s before any test started"
        )
    tail = [line.rstrip("\n") for line in list(buf)[-tail_lines:]] if tail_lines > 0 else []
    return rc, elapsed, tail


def write_failure_evidence(output_dir, log_paths):
    """Write the tail of the given session logs to failure_evidence.log.

    Jenkins matches the infra-failure signatures against this file instead of the
    run_tests.py step log, which also carries the sessions that passed and the
    signature list itself.
    """
    text = "".join(Path(p).read_text() for p in log_paths if p and os.path.exists(p))
    Path(output_dir, FAILURE_EVIDENCE_LOG).write_text(text[-_OUTPUT_TAIL_BYTES:])


def check_and_rerun(
    result_xml,
    base_cmd,
    working_dir,
    output_dir,
    rerun_tag,
    fail_signatures,
    test_list_file,
    first_run_log=None,
    rerun_policy=None,
    stage_name=None,
):
    """Classify the failures of a run and rerun the eligible ones.

    Args:
        result_xml: Path to the results XML to analyze.
        base_cmd: The pytest command of the run being checked.
        working_dir: Working directory for pytest execution.
        output_dir: Base output directory for the stage.
        rerun_tag: Tag for this rerun (e.g., "regular", "isolated_0").
        fail_signatures: List of failure signature strings.
        test_list_file: Path to the test list file that drove this pytest run
            (used to detect tests that never ran).
        first_run_log: Output tail of the run being checked.
        rerun_policy: The stage's rerun policy from jenkins/config/rerun_policy.yml;
            None applies the policy's default.
        stage_name: Name of the test stage, used in the timeout snapshots.

    Returns:
        RunOutcome for the run that wrote ``result_xml``.
    """
    outcome = RunOutcome(result_xml, first_run_log=first_run_log)
    if not os.path.exists(result_xml):
        # No results were ever flushed (e.g. killed before any test finished);
        # test_rerun falls back to unfinished_test.txt / the test list.
        print(f"No {result_xml} file found; falling back to unfinished/not-run classification")

    rerun_dir = os.path.join(output_dir, "rerun", rerun_tag)
    os.makedirs(rerun_dir, exist_ok=True)

    # test_rerun splits the failures into rerun_0.txt (not eligible), rerun_1.txt
    # (rerun once) and rerun_2.txt (rerun twice), writing only non-empty lists.
    print(f"Generating rerun test lists for {rerun_tag}...")
    test_rerun.generate_rerun_tests_list(
        rerun_dir,
        result_xml,
        fail_signatures,
        test_list_file,
        os.path.join(output_dir, "unfinished_test.txt"),
        policy=rerun_policy,
    )
    for times in [1, 2]:
        rerun_file = os.path.join(rerun_dir, f"rerun_{times}.txt")
        if os.path.exists(rerun_file):
            print(f"Found {_count_lines(rerun_file)} {rerun_tag} tests to rerun {times} time(s)")
    # The lists are written, so this run's unfinished tests can be snapshotted and cleared
    # before a rerun starts: a passing rerun would delete them, and leftovers (such as a
    # crashed test in rerun_0.txt) would otherwise show up as unfinished in the rerun.
    end_step(
        output_dir,
        stage_name,
        timeout_snapshot.step_phase(rerun_tag, rerun=False),
        first_run_log,
        [os.path.join(rerun_dir, f"rerun_{times}.txt") for times in [1, 2]],
    )
    if os.path.exists(os.path.join(rerun_dir, "rerun_0.txt")):
        outcome.not_rerun = True
        print(
            f"Some {rerun_tag} tests failed and were not eligible for rerun under this "
            "stage's rerun policy (the rerun list log above says why)."
        )

    rerun_attempted = False
    for times in [1, 2]:
        rerun_list = os.path.join(rerun_dir, f"rerun_{times}.txt")
        if not os.path.exists(rerun_list):
            print(f"No failed {rerun_tag} tests need to be rerun {times} time(s)")
            continue

        rerun_attempted = True
        print(f"Rerun test list ({times}):")
        print(Path(rerun_list).read_text())

        xml_file = os.path.join(rerun_dir, f"rerun_results_{times}.xml")
        csv_file = os.path.join(rerun_dir, f"rerun_report_{times}.csv")
        rerun_cmd = build_rerun_command(base_cmd, rerun_list, xml_file, csv_file, times - 1)
        rerun_log = os.path.join(rerun_dir, f"rerun_output_{times}.log")
        rerun_phase = timeout_snapshot.step_phase(rerun_tag, rerun=True)
        timeout_snapshot.begin_step(output_dir, rerun_phase)
        rc, _, _ = run_pytest(rerun_cmd, working_dir, log_path=rerun_log)
        end_step(output_dir, stage_name, rerun_phase, rerun_log)

        if os.path.exists(xml_file):
            outcome.rerun_xmls.append(xml_file)
        if rc != 0:
            outcome.failed_after_rerun = True
            outcome.failed_rerun_logs.append(rerun_log)
            if not os.path.exists(xml_file):
                # Stop rerunning, but keep the XMLs of the earlier attempts so
                # they are merged into the stage results.
                print(f"The {rerun_tag} tests crashed during rerun attempt (no XML produced).")
                break
            print(f"The {rerun_tag} tests still failed after rerun attempt.")

    # This function handles a failed session; no candidates do not mean it recovered.
    if not rerun_attempted:
        outcome.not_rerun = True

    return outcome


def end_step(output_dir, stage_name, phase, log_path=None, rerun_lists=()):
    """Snapshot a finished step's unfinished tests into timeout_<phase>*.xml, then clear them.

    The sub-test results of the cases in rerun_lists are copied first, because the rerun
    overwrites them. The step's own pytest log is the timeout evidence.
    """
    evidence = log_path if log_path and os.path.exists(log_path) else None
    timeout_snapshot.end_step(output_dir, stage_name or "", phase, evidence, rerun_lists)


def run_regular_tests(
    pytest_cmd,
    regular_list,
    working_dir,
    output_dir,
    stage_name,
    fail_signatures,
    rerun_policy=None,
):
    """Run the regular tests in one pytest session and rerun eligible failures.

    Args:
        pytest_cmd: The full pytest command string (already includes --test-list).
        regular_list: Path to the regular test list file.
        working_dir: Working directory for pytest execution.
        output_dir: Output directory for the stage.
        stage_name: Name of the test stage.
        fail_signatures: List of failure signature strings.
        rerun_policy: The stage's rerun policy; None applies the policy's default.

    Returns:
        RunOutcome of the regular run.
    """
    print_banner(f"REGULAR TESTS — {_count_lines(regular_list)} test(s) for stage [{stage_name}]")

    result_xml = os.path.join(output_dir, "results.xml")
    first_run_log = os.path.join(output_dir, "rerun", "regular", "first_run_output.log")
    regular_phase = timeout_snapshot.step_phase("regular", rerun=False)
    timeout_snapshot.begin_step(output_dir, regular_phase)
    rc, elapsed, _ = run_pytest(pytest_cmd, working_dir, log_path=first_run_log)
    passed, failed = count_xml_results(result_xml)
    print_phase_summary("REGULAR TESTS", passed, failed, elapsed, phase_failed=rc != 0)
    if rc == 0:
        end_step(output_dir, stage_name, regular_phase, first_run_log)
        return RunOutcome(result_xml)

    print_banner(f"RERUN — checking failed regular tests for stage [{stage_name}]", char="-")
    return check_and_rerun(
        result_xml,
        pytest_cmd,
        working_dir,
        output_dir,
        "regular",
        fail_signatures,
        regular_list,
        first_run_log,
        rerun_policy=rerun_policy,
        stage_name=stage_name,
    )


def run_isolated_tests(
    pytest_cmd,
    isolate_list,
    working_dir,
    output_dir,
    stage_name,
    fail_signatures,
    rerun_policy=None,
):
    """Run each isolated test in its own pytest session and rerun it on failure.

    Args:
        pytest_cmd: The base pytest command string.
        isolate_list: Path to the isolate test list file.
        working_dir: Working directory for pytest execution.
        output_dir: Output directory for the stage.
        stage_name: Name of the test stage.
        fail_signatures: List of failure signature strings.
        rerun_policy: The stage's rerun policy; None applies the policy's default.
            Each isolated test is checked against it on its own.

    Returns:
        List of RunOutcome, one per isolated test.
    """
    isolate_tests = [
        line.strip() for line in Path(isolate_list).read_text().splitlines() if line.strip()
    ]
    print_banner(f"ISOLATION TESTS — {len(isolate_tests)} test(s) for stage [{stage_name}]")

    outcomes = []
    iso_passed = 0
    iso_failed = 0
    t0 = time.monotonic()

    for i, test_name in enumerate(isolate_tests):
        print(f"\n--- [ISOLATION {i + 1}/{len(isolate_tests)}] {test_name} ---")

        single_test_file = os.path.join(output_dir, f"isolated_{i}.txt")
        Path(single_test_file).write_text(test_name + "\n")
        xml_path = os.path.join(output_dir, f"results_isolated_{i}.xml")
        csv_path = os.path.join(output_dir, f"report_isolated_{i}.csv")

        isolated_cmd = append_target_files(
            build_isolated_command(pytest_cmd, single_test_file, xml_path, csv_path, stage_name),
            single_test_file,
            working_dir,
        )
        first_run_log = os.path.join(output_dir, "rerun", f"isolated_{i}", "first_run_output.log")
        iso_phase = timeout_snapshot.step_phase("isolated", rerun=False)
        timeout_snapshot.begin_step(output_dir, iso_phase)
        rc, elapsed, pytest_tail = run_pytest(
            isolated_cmd, working_dir, tail_lines=200, log_path=first_run_log
        )

        if rc == 0:
            end_step(output_dir, stage_name, iso_phase, first_run_log)
            outcome = RunOutcome(xml_path)
        else:
            if elapsed < _FAST_FAILURE_THRESHOLD_SECS:
                print(
                    f"\n  [FAST FAILURE] Isolation test {i + 1} exited in "
                    f"{format_duration(elapsed)} (< {_FAST_FAILURE_THRESHOLD_SECS}s). "
                    f"Likely failed before the test body ran (server not ready, "
                    f"collection error, etc.)."
                )
                print_xml_failure_summary(xml_path, tail_lines=pytest_tail)
            print_banner(
                f"RERUN — isolated test {i + 1}/{len(isolate_tests)}: {test_name}",
                char="-",
            )
            outcome = check_and_rerun(
                xml_path,
                isolated_cmd,
                working_dir,
                output_dir,
                f"isolated_{i}",
                fail_signatures,
                single_test_file,
                first_run_log,
                rerun_policy=rerun_policy,
                stage_name=stage_name,
            )
            if outcome.failed_after_rerun:
                print(f"Isolated test {i + 1} ({test_name}) failed after rerun attempt")
            elif outcome.not_rerun:
                print(
                    f"Isolated test {i + 1} ({test_name}) failed and was not eligible "
                    "for rerun under this stage's rerun policy"
                )

        outcomes.append(outcome)
        if outcome.failed_after_rerun or outcome.not_rerun:
            iso_failed += 1
        else:
            iso_passed += 1

        try:
            os.remove(single_test_file)
        except OSError:
            pass

    print_phase_summary("ISOLATION TESTS", iso_passed, iso_failed, time.monotonic() - t0)
    return outcomes
