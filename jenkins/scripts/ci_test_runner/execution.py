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

import collections
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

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


def _process_group_has_live_members(pgid: int) -> bool:
    """Return True if any non-zombie process still belongs to ``pgid``."""
    try:
        os.killpg(pgid, 0)
    except OSError:
        return False
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text()
                fields = stat.rsplit(")", 1)[1].split()
                state = fields[0]
                pgrp = int(fields[2])
            except (OSError, IndexError, ValueError):
                continue
            if pgrp == pgid and state != "Z":
                return True
        return False
    return True


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Request stack dumps via SIGTERM, then SIGKILL the process group and descendants."""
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
    try:
        # Phase-2 pytest does not install a SIGUSR1 handler, whereas CI's
        # periodic_junit plugin registers C-level faulthandler on SIGTERM.
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, OSError):
        pass
    grace_deadline = time.monotonic() + 2.0
    if psutil is not None and children:
        # Under shell=True, /bin/sh can exit immediately on SIGTERM while the
        # child pytest process is still dumping stacks; wait on descendants too.
        psutil.wait_procs(children, timeout=max(0.0, grace_deadline - time.monotonic()))
    try:
        proc.wait(timeout=max(0.0, grace_deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        pass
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
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    if psutil is not None and children:
        psutil.wait_procs(children, timeout=5)
    # Wait briefly for any reparented non-zombie descendants in the process
    # group to exit after SIGKILL (e.g. a worker still holding stdout after its
    # leader exited), without waiting on unreaped zombies under non-reaping PID 1.
    pg_deadline = time.monotonic() + 2.0
    while time.monotonic() < pg_deadline and _process_group_has_live_members(proc.pid):
        time.sleep(0.01)


def run_pytest(
    pytest_cmd,
    working_dir,
    tail_lines=0,
    log_path=None,
    collection_timeout=COLLECT_TIMEOUT_SECONDS,
):
    """Execute a pytest command and return the exit code and duration.

    The output is streamed through to stdout, and its last ``_OUTPUT_TAIL_BYTES``
    are kept in memory. If ``collection_timeout`` is set and expires before
    pytest finishes collecting, the process group is terminated and
    ``SetupError`` is raised so callers can treat it as a retryable setup/infra
    failure.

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

    buf = collections.deque()
    buf_bytes = 0
    # PYTHONUNBUFFERED=1 prevents pytest from block-buffering stdout when
    # it detects a pipe (non-tty), which would otherwise delay or lose
    # collection-error output before the process exits.
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    collection_lock = threading.Lock()
    collection_timed_out = threading.Event()
    collection_done = False
    deferred_sigterm: list[int] = []
    proc = None
    timer = None
    timer_started = False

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
        _kill_process_tree(proc)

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
            text=True,
            errors="replace",
            bufsize=1,
            env=env,
            start_new_session=True,
        )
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
        for line in proc.stdout:
            if not collection_done and _COLLECTION_DONE_RE.search(line):
                with collection_lock:
                    collection_done = True
                if timer is not None:
                    timer.cancel()
            sys.stdout.write(line)
            sys.stdout.flush()
            buf.append(line)
            buf_bytes += len(line)
            while buf_bytes > _OUTPUT_TAIL_BYTES and len(buf) > 1:
                buf_bytes -= len(buf.popleft())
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
                if proc is not None and not completed and not collection_timed_out.is_set():
                    _kill_process_tree(proc)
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
