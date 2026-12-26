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

import contextlib
import importlib
import io
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]
# Scope jenkins/scripts on sys.path to the runner imports and restore the
# original sys.path afterward (run_tests.py also inserts jenkins/scripts) so
# subsequent tests in the same pytest process do not resolve `cbts` to the
# outer jenkins/scripts/cbts directory.
_SCRIPTS_DIR = str(REPO_ROOT / "jenkins" / "scripts")


def _import_runner_modules():
    orig_sys_path = list(sys.path)
    sys.path.insert(0, _SCRIPTS_DIR)
    try:
        return (
            importlib.import_module("run_tests"),
            importlib.import_module("ci_test_runner.commands"),
            importlib.import_module("ci_test_runner.execution"),
            importlib.import_module("ci_test_runner.render"),
            importlib.import_module("ci_test_runner.results"),
            importlib.import_module("ci_test_runner.durations"),
            importlib.import_module("generate_duration"),
        )
    finally:
        sys.path[:] = orig_sys_path


_orig_sys_path = list(sys.path)
(
    run_tests,
    commands,
    execution,
    render,
    results,
    durations,
    generate_duration,
) = _import_runner_modules()
_sys_path_after_import = list(sys.path)
RunOutcome = execution.RunOutcome

ATTENTION_DIR = (
    "unittest/_torch/attention"
    " --ignore=unittest/_torch/attention/sparse/test_cute_dsl_gvr_topk_decode.py"
)
GVR_FILE = "unittest/_torch/attention/sparse/test_cute_dsl_gvr_topk_decode.py"


def _collect_output(test_ids):
    lines = ["[pytest-split] Running group 1/1 (estimated duration: 1.00s)", ""]
    lines += test_ids
    lines += [
        "",
        "=============================== warnings summary ===============================",
    ]
    return "\n".join(lines)


def _tmp_dir(test_case):
    tmp = tempfile.TemporaryDirectory()
    test_case.addCleanup(tmp.cleanup)
    return Path(tmp.name)


class FindTestListLineTest(unittest.TestCase):
    def test_exact_match_wins_over_ignore_substring(self) -> None:
        lines = [ATTENTION_DIR, GVR_FILE]

        self.assertEqual(render._find_test_list_line(GVR_FILE, lines), GVR_FILE)
        self.assertEqual(render._find_test_list_line(ATTENTION_DIR, lines), ATTENTION_DIR)

    def test_marker_suffix_is_ignored_when_matching(self) -> None:
        unittest_line = "unittest/_torch/modules/test_mhc.py TIMEOUT (90)"
        nodeid_line = "accuracy/test_llm_api_pytorch.py::TestA::test_b[c] TIMEOUT (60)"
        lines = [unittest_line, nodeid_line]

        # test_unittests_v2 keeps the TIMEOUT marker in its parameter id.
        self.assertEqual(render._find_test_list_line(unittest_line, lines), unittest_line)
        self.assertEqual(
            render._find_test_list_line(
                "accuracy/test_llm_api_pytorch.py::TestA::test_b[c]", lines
            ),
            nodeid_line,
        )

    def test_partial_selector_does_not_match(self) -> None:
        line = 'unittest/_torch/moe/test_moe_module.py::test_single_gpu -k "CUTLASS"'

        self.assertIsNone(
            render._find_test_list_line("test_moe_module.py::test_single_gpu", [line])
        )
        self.assertIsNone(render._find_test_list_line("unittest/other.py", [line]))


class RenderTestListTest(unittest.TestCase):
    def _render(
        self,
        test_db_lines,
        collected_ids,
        returncode=0,
        cbts_lines=None,
        cbts_result=None,
        stale_cbts_result=None,
        splits=1,
        group=1,
        split_by_model=True,
        follower_factor=None,
    ):
        tmp_dir = _tmp_dir(self)
        test_db = tmp_dir / "l0_test.txt"
        test_db.write_text("\n".join(test_db_lines) + "\n")
        if cbts_lines is not None:
            Path(f"{test_db}.cbts").write_text("\n".join(cbts_lines))
        result_path = tmp_dir / "collection" / "cbts-result.json"
        if stale_cbts_result is not None:
            result_path.parent.mkdir()
            result_path.write_text(json.dumps(stale_cbts_result))
        collect = subprocess.CompletedProcess(
            args="pytest", returncode=returncode, stdout=_collect_output(collected_ids), stderr=""
        )

        def fake_collect(command, **kwargs):
            self.collect_command = command
            cleaned_file = next(
                arg.split("=", 1)[1] for arg in command if arg.startswith("--test-list=")
            )
            self.collection_lines = Path(cleaned_file).read_text().splitlines()
            if cbts_lines is not None:
                self.assertFalse(result_path.exists(), "stale CBTS counts must be removed")
            log_dir = Path(
                next(arg.split("=", 1)[1] for arg in command if arg.startswith("--log-dir="))
            )
            log_dir.mkdir(parents=True, exist_ok=True)
            if returncode == 0:
                (log_dir / "output.txt").write_text(_collect_output(collected_ids))
                if cbts_result is not None:
                    result_path.write_text(json.dumps(cbts_result))
            return collect

        with mock.patch.object(render.subprocess, "run", side_effect=fake_collect):
            regular_file, isolate_file, _, _, self.cbts_empty = render.render_test_list(
                str(test_db),
                str(tmp_dir),
                splits=splits,
                group=group,
                split_by_model=split_by_model,
                follower_factor=follower_factor,
            )
        return (
            Path(regular_file).read_text().splitlines(),
            Path(isolate_file).read_text().splitlines(),
        )

    def test_ignored_file_does_not_duplicate_its_parent_directory(self) -> None:
        regular, isolate = self._render(
            [ATTENTION_DIR, GVR_FILE],
            [
                f"test_unittests.py::test_unittests_v2[{ATTENTION_DIR}]",
                f"test_unittests.py::test_unittests_v2[{GVR_FILE}]",
            ],
        )

        self.assertEqual(regular, [ATTENTION_DIR, GVR_FILE])
        self.assertEqual(isolate, [])

    def test_isolation_marker_routes_only_the_marked_line(self) -> None:
        regular, isolate = self._render(
            [f"{ATTENTION_DIR} ISOLATION", GVR_FILE],
            [
                f"test_unittests.py::test_unittests_v2[{ATTENTION_DIR}]",
                f"test_unittests.py::test_unittests_v2[{GVR_FILE}]",
            ],
        )

        self.assertEqual(regular, [GVR_FILE])
        self.assertEqual(isolate, [ATTENTION_DIR])

    def test_failed_collection_is_a_setup_error(self) -> None:
        with self.assertRaises(render.SetupError):
            self._render([GVR_FILE], [], returncode=4)

    def test_cbts_filters_after_original_shard_assignment(self) -> None:
        regular, isolated = self._render(
            [ATTENTION_DIR, f"{GVR_FILE} ISOLATION"],
            [f"test_unittests.py::test_unittests_v2[{GVR_FILE}]"],
            cbts_lines=[GVR_FILE],
            splits=3,
            group=2,
        )
        self.assertEqual(self.collection_lines, [ATTENTION_DIR, GVR_FILE])
        self.assertEqual((regular, isolated), ([], [GVR_FILE]))
        self.assertIn("--split-by-model-splits=3", self.collect_command)
        self.assertIn("--split-by-model-group=2", self.collect_command)
        self.assertNotIn("--splits=3", self.collect_command)
        self.assertNotIn("--group=2", self.collect_command)
        for option in ("--cbts-test-list=", "--cbts-shard-result="):
            self.assertTrue(any(arg.startswith(option) for arg in self.collect_command))

    def test_model_grouping_can_be_turned_off_for_a_list(self) -> None:
        collected = [f"test_unittests.py::test_unittests_v2[{GVR_FILE}]"]
        self._render([GVR_FILE], collected, splits=2, group=1)
        self.assertIn("--split-by-model-splits=2", self.collect_command)
        self.assertIn("--split-by-model-group=1", self.collect_command)
        self.assertNotIn("--splits=2", self.collect_command)
        self._render([GVR_FILE], collected, splits=2, group=1, split_by_model=False)
        self.assertNotIn("--split-by-model-splits=2", self.collect_command)
        self.assertNotIn("--split-by-model-group=1", self.collect_command)
        self.assertIn("--splits=2", self.collect_command)
        self.assertIn("--group=1", self.collect_command)
        self.assertIn("--splitting-algorithm=least_duration", self.collect_command)

    def test_follower_factor_reaches_the_grouped_collection_only(self) -> None:
        collected = [f"test_unittests.py::test_unittests_v2[{GVR_FILE}]"]
        factor_args = lambda: [  # noqa: E731
            arg
            for arg in self.collect_command
            if arg.startswith("--split-by-model-follower-factor")
        ]
        self._render([GVR_FILE], collected, splits=2)
        self.assertEqual(factor_args(), [])
        self._render([GVR_FILE], collected, splits=2, follower_factor=1.0)
        self.assertEqual(factor_args(), ["--split-by-model-follower-factor=1"])
        self._render([GVR_FILE], collected, splits=2, split_by_model=False, follower_factor=1.0)
        self.assertEqual(factor_args(), [])

    def test_only_verified_empty_cbts_intersection_is_a_noop(self) -> None:
        counts = dict(original_count=2, selected_count=0, removed_count=2, intentional_empty=True)
        for result, expected in (
            (counts, True),
            (None, False),
            ({**counts, "original_count": 0}, False),
            ({**counts, "original_count": True, "removed_count": True}, False),
            ({**counts, "selected_count": 1}, False),
            ({**counts, "removed_count": 1}, False),
            ({**counts, "intentional_empty": False}, False),
        ):
            with self.subTest(counts=result):
                self._render(
                    [ATTENTION_DIR, GVR_FILE], [], cbts_lines=[GVR_FILE], cbts_result=result
                )
                self.assertEqual(self.cbts_empty, expected)

    def test_stale_cbts_counts_cannot_hide_empty_or_failed_collection(self) -> None:
        counts = dict(original_count=2, selected_count=0, removed_count=2, intentional_empty=True)
        self._render([GVR_FILE], [], cbts_lines=[GVR_FILE], stale_cbts_result=counts)
        self.assertFalse(self.cbts_empty)
        with self.assertRaises(render.SetupError):
            self._render(
                [GVR_FILE], [], returncode=2, cbts_lines=[GVR_FILE], stale_cbts_result=counts
            )

    def test_unmatched_collected_id_is_an_error_instead_of_a_partial_list(self) -> None:
        with self.assertRaisesRegex(render.SetupError, "no matching list entry"):
            self._render(
                [GVR_FILE],
                [
                    f"test_unittests.py::test_unittests_v2[{GVR_FILE}]",
                    "test_unittests.py::test_unittests_v2[unittest/missing.py]",
                ],
            )


class CollectionProcessTest(unittest.TestCase):
    def test_wrapper_retries_only_timeouts_and_keeps_logs_in_stage_results(self) -> None:
        for mode, attempts, succeeded in (
            ("success", 1, True),
            ("failure", 1, False),
            ("timeout_once", 2, True),
            ("timeout", 3, False),
        ):
            with self.subTest(mode=mode):
                root = _tmp_dir(self)
                fake = root / "fake"
                fake.mkdir()
                (fake / "pytest.py").write_text(
                    "import json, os, pathlib, sys, time\n"
                    "root = pathlib.Path(os.environ['COLLECTION_CASE'])\n"
                    "counter = root / 'attempts'\n"
                    "n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
                    "counter.write_text(str(n))\n"
                    "(root / 'child.json').write_text(json.dumps({\n"
                    "    'args': sys.argv[1:],\n"
                    "    'env': {k: os.environ.get(k) for k in \n"
                    "        ['MPI4PY_RC_INITIALIZE', 'TRT_LLM_NO_LIB_INIT', 'TLLM_DISABLE_MPI']},\n"
                    "    'pid': os.getpid(),\n"
                    "}))\n"
                    "mode = os.environ['COLLECTION_MODE']\n"
                    "print('collection diagnostic', flush=True)\n"
                    "if mode == 'timeout' or (mode == 'timeout_once' and n == 1): time.sleep(30)\n"
                    "if mode == 'failure': sys.exit(2)\n"
                    "print('[pytest-split] Running group 1/1', flush=True)\n"
                    "print('test_example.py::test_case', flush=True)\n"
                )
                stage = root / "stage"
                parent_env = {
                    "PYTHONPATH": str(fake) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                    "COLLECTION_CASE": str(root),
                    "COLLECTION_MODE": mode,
                    "MPI4PY_RC_INITIALIZE": "parent-value",
                    "TRT_LLM_NO_LIB_INIT": "parent-value",
                    "TLLM_DISABLE_MPI": "parent-value",
                }
                with (
                    mock.patch.dict(os.environ, parent_env),
                    mock.patch.object(render, "COLLECT_TIMEOUT_SECONDS", 2),
                ):

                    def collect():
                        return render._collect_shard_tests(
                            str(root / "list.txt"),
                            str(root),
                            1,
                            1,
                            str(root / "durations.json"),
                            ["test_example.py::test_case"],
                            str(stage),
                        )

                    if succeeded:
                        self.assertEqual(collect(), ["test_example.py::test_case"])
                    else:
                        with self.assertRaises(render.SetupError):
                            collect()
                    for key in ("MPI4PY_RC_INITIALIZE", "TRT_LLM_NO_LIB_INIT", "TLLM_DISABLE_MPI"):
                        self.assertEqual(os.environ[key], "parent-value")
                self.assertEqual(int((root / "attempts").read_text()), attempts)
                child = json.loads((root / "child.json").read_text())
                self.assertEqual(
                    child["env"],
                    {
                        "MPI4PY_RC_INITIALIZE": "0",
                        "TRT_LLM_NO_LIB_INIT": "1",
                        "TLLM_DISABLE_MPI": "1",
                    },
                )
                self.assertIn(
                    "--split-by-model-durations=" + str(root / "durations.json"), child["args"]
                )
                self.assertEqual(child["args"][-1], "test_example.py::test_case")
                self.assertFalse(Path("/proc", str(child["pid"])).exists())
                logs = stage / "collection"
                self.assertEqual((logs / "output.txt").exists(), succeeded)
                for attempt in range(1, attempts + 1):
                    self.assertIn(
                        "collection diagnostic",
                        (logs / f"attempt-{attempt}.stdout.log").read_text(),
                    )
                    self.assertTrue((logs / f"attempt-{attempt}.stderr.log").exists())


class RunIsolatedTestsSummaryTest(unittest.TestCase):
    def _run(self, not_rerun):
        output_dir = _tmp_dir(self)
        isolate_list = output_dir / "isolate.txt"
        isolate_list.write_text("unittest/a.py\nunittest/b.py\n")

        def fake_check_and_rerun(result_xml, *args, **kwargs):
            return RunOutcome(result_xml, not_rerun=not_rerun)

        # The first isolated test passes, the second fails after a long run.
        pytest_results = iter([(0, 30.0, []), (1, 700.0, [])])
        with (
            mock.patch.object(
                execution, "run_pytest", side_effect=lambda *a, **k: next(pytest_results)
            ),
            mock.patch.object(execution, "check_and_rerun", side_effect=fake_check_and_rerun),
            mock.patch.object(execution, "print_phase_summary") as summary,
        ):
            outcomes = execution.run_isolated_tests(
                "pytest", str(isolate_list), str(output_dir), str(output_dir), "stage", []
            )
        _, passed, failed, _ = summary.call_args.args
        return passed, failed, outcomes

    def test_failure_not_eligible_for_rerun_is_counted_as_failed(self) -> None:
        passed, failed, outcomes = self._run(not_rerun=True)
        self.assertEqual((passed, failed), (1, 1))
        self.assertEqual([o.not_rerun for o in outcomes], [False, True])

    def test_failure_fixed_by_rerun_is_counted_as_passed(self) -> None:
        passed, failed, _ = self._run(not_rerun=False)
        self.assertEqual((passed, failed), (2, 0))


class RunPytestTest(unittest.TestCase):
    def _run(self, script, **kwargs):
        output_dir = _tmp_dir(self)
        log = output_dir / "first_run_output.log"
        cmd = f"{sys.executable} -c {shlex.quote(script)}"
        with mock.patch.object(execution.sys, "stdout", io.StringIO()):
            result = execution.run_pytest(cmd, str(output_dir), log_path=str(log), **kwargs)
        return result, log

    def test_failed_session_writes_its_output_tail(self) -> None:
        (rc, _, tail), log = self._run(
            "import sys; print('first'); print('last'); sys.exit(1)", tail_lines=1
        )

        self.assertEqual(rc, 1)
        self.assertEqual(tail, ["last"])
        self.assertEqual(log.read_text(), "first\nlast\n")

    def test_passing_session_writes_no_log(self) -> None:
        (rc, _, _), log = self._run("print(1)")

        self.assertEqual(rc, 0)
        self.assertFalse(log.exists())

    def test_output_tail_is_bounded(self) -> None:
        with mock.patch.object(execution, "_OUTPUT_TAIL_BYTES", 20):
            _, log = self._run("import sys; [print(i) for i in range(1000)]; sys.exit(1)")

        self.assertEqual(log.read_text(), "995\n996\n997\n998\n999\n")

    def test_collection_timeout_raises_setup_error_before_first_test(self) -> None:
        with self.assertRaisesRegex(run_tests.SetupError, "collection timed out"):
            self._run(
                "import time; print('timeout func_only: False', flush=True); time.sleep(30)",
                collection_timeout=0.3,
            )

    def test_collection_timeout_sends_sigterm_before_sigkill(self) -> None:
        import threading

        output_dir = _tmp_dir(self)
        log = output_dir / "first_run_output.log"
        timer_fn: list = []
        fired = False

        class _SignalTriggerTimer:
            def __init__(self, interval, fn):
                del interval
                timer_fn.append(fn)
                self.daemon = False
                self._thread = None

            def start(self):
                pass

            def trigger(self):
                self._thread = threading.Thread(target=timer_fn[0], daemon=True)
                self._thread.start()

            def cancel(self):
                pass

            def join(self, timeout=None):
                if self._thread is not None:
                    self._thread.join(timeout=timeout)

        timers: list[_SignalTriggerTimer] = []

        def _make_timer(interval, fn):
            t = _SignalTriggerTimer(interval, fn)
            timers.append(t)
            return t

        class _TriggerOnReady(io.StringIO):
            def write(self, s):
                nonlocal fired
                n = super().write(s)
                if not fired and "ready_for_signal" in self.getvalue() and timers:
                    fired = True
                    timers[0].trigger()
                return n

        script = (
            "import signal, time\n"
            "def _on_term(_signum, _frame):\n"
            "    print('GOT_SIGTERM_STACK_DUMP', flush=True)\n"
            "signal.signal(signal.SIGTERM, _on_term)\n"
            "print('ready_for_signal', flush=True)\n"
            "time.sleep(30)\n"
        )
        # Use a compound shell command so /bin/sh stays as the session leader
        # above python3, verifying descendants still get the SIGTERM grace window.
        cmd = f"true && {sys.executable} -c {shlex.quote(script)}"
        with (
            mock.patch.object(execution.sys, "stdout", _TriggerOnReady()),
            mock.patch.object(execution.threading, "Timer", side_effect=_make_timer),
        ):
            with self.assertRaisesRegex(run_tests.SetupError, "collection timed out"):
                execution.run_pytest(
                    cmd, str(output_dir), log_path=str(log), collection_timeout=10.0
                )
        self.assertIn("GOT_SIGTERM_STACK_DUMP", log.read_text())

    def test_collection_timeout_cancelled_after_collection_completes(self) -> None:
        release = _tmp_dir(self) / "cancelled"
        cancelled = []

        class _ControlledTimer:
            def __init__(self, interval, fn):
                self.interval = interval
                self.fn = fn
                self.daemon = False

            def start(self):
                pass

            def cancel(self):
                cancelled.append(True)
                release.write_text("ok")

            def join(self, timeout=None):
                pass

        # Child emits the collection-complete line and waits (with a protective 5s
        # bound) for timer.cancel() to create `release`, proving cancellation runs
        # on collection completion rather than only in finally:.
        script = (
            "import pathlib, sys, time\n"
            f"flag = pathlib.Path({str(release)!r})\n"
            "print('collected 1 item', flush=True)\n"
            "deadline = time.monotonic() + 5.0\n"
            "while not flag.exists() and time.monotonic() < deadline:\n"
            "    time.sleep(0.01)\n"
            "sys.exit(0 if flag.exists() else 1)\n"
        )
        with mock.patch.object(execution.threading, "Timer", _ControlledTimer):
            (rc, _, _), _ = self._run(script, collection_timeout=10.0)
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(len(cancelled), 1)

    def test_collection_timeout_cancelled_on_real_pytest_piped_output(self) -> None:
        work = _tmp_dir(self)
        release = work / "cancelled"
        cancelled = []

        class _ControlledTimer:
            def __init__(self, interval, fn):
                self.interval = interval
                self.fn = fn
                self.daemon = False

            def start(self):
                pass

            def cancel(self):
                cancelled.append(True)
                release.write_text("ok")

            def join(self, timeout=None):
                pass

        (work / "pytest.ini").write_text("[pytest]\n")
        sample = work / "test_piped_collection.py"
        sample.write_text(
            "import pathlib, time\n"
            "def test_body_sees_watchdog_disarmed():\n"
            f"    flag = pathlib.Path({str(release)!r})\n"
            "    deadline = time.monotonic() + 5.0\n"
            "    while not flag.exists() and time.monotonic() < deadline:\n"
            "        time.sleep(0.01)\n"
            "    assert flag.exists(), 'watchdog was not cancelled before test body ran'\n"
        )
        cmd = shlex.join(
            [
                sys.executable,
                "-m",
                "pytest",
                "-vv",
                "-c",
                str(work / "pytest.ini"),
                f"--rootdir={work}",
                str(sample),
            ]
        )
        captured = io.StringIO()
        with (
            mock.patch.object(execution.sys, "stdout", captured),
            mock.patch.object(execution.threading, "Timer", _ControlledTimer),
        ):
            rc, _, _ = execution.run_pytest(cmd, str(work), collection_timeout=10.0)
        self.assertEqual(rc, 0, captured.getvalue())
        self.assertRegex(captured.getvalue(), r"collecting \.\.\. collected 1 item\b")
        self.assertGreaterEqual(len(cancelled), 1)

    def _assert_pid_not_live(self, pid: int) -> None:
        """Assert ``pid`` has exited (absent or zombie under a non-reaping PID 1)."""
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        stat_path = Path(f"/proc/{pid}/stat")
        if stat_path.is_file():
            try:
                state = stat_path.read_text().rsplit(")", 1)[1].split()[0]
            except (OSError, IndexError):
                return
            if state == "Z":
                return
            self.fail(f"process {pid} is still alive (state={state})")
        try:
            import psutil
        except ImportError:
            psutil = None
        if psutil is not None:
            try:
                status = psutil.Process(pid).status()
            except psutil.NoSuchProcess:
                return
            if status == psutil.STATUS_ZOMBIE:
                return
            self.fail(f"process {pid} is still alive (status={status})")
        self.fail(f"process {pid} is still alive")

    def test_interrupt_during_stream_cleans_up_detached_process_group(self) -> None:
        # Cover both a live leader and a leader that already exited while a
        # descendant in its process group still holds stdout open.
        for mode in ("leader_alive", "leader_exited_worker_holds_stdout"):
            with self.subTest(mode=mode):
                output_dir = _tmp_dir(self)
                pid_file = output_dir / "child.pid"
                interrupted = False

                class _InterruptOnReady(io.StringIO):
                    def write(self, s):
                        nonlocal interrupted
                        n = super().write(s)
                        if not interrupted and s.strip() == "CHILD_STARTED":
                            interrupted = True
                            raise KeyboardInterrupt()
                        return n

                if mode == "leader_alive":
                    script = (
                        "import os, pathlib, time\n"
                        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
                        "print('CHILD_' + 'STARTED', flush=True)\n"
                        "time.sleep(30)\n"
                    )
                    cmd = f"true && {sys.executable} -c {shlex.quote(script)}"
                else:
                    worker_script = (
                        "import os, pathlib, sys, time\n"
                        "parent_pid = int(sys.argv[1])\n"
                        "deadline = time.monotonic() + 5.0\n"
                        "while os.getppid() == parent_pid and time.monotonic() < deadline:\n"
                        "    time.sleep(0.01)\n"
                        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
                        "print('CHILD_' + 'STARTED', flush=True)\n"
                        "time.sleep(30)\n"
                    )
                    leader_script = (
                        "import os, subprocess, sys\n"
                        f"subprocess.Popen([sys.executable, '-c', {worker_script!r}, str(os.getpid())])\n"
                    )
                    cmd = f"{sys.executable} -c {shlex.quote(leader_script)}"

                with mock.patch.object(execution.sys, "stdout", _InterruptOnReady()):
                    with self.assertRaises(KeyboardInterrupt):
                        execution.run_pytest(cmd, str(output_dir), collection_timeout=10.0)
                self._assert_pid_not_live(int(pid_file.read_text()))

    def test_sigterm_to_runner_process_group_terminates_detached_pytest(self) -> None:
        work = _tmp_dir(self)
        pid_file = work / "inner.pid"
        heartbeat = work / "heartbeat.log"
        inner_script = (
            "import os, pathlib, time\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
            f"hb = pathlib.Path({str(heartbeat)!r})\n"
            "for i in range(500):\n"
            "    with hb.open('a') as f:\n"
            "        f.write(f'tick-{i}\\n')\n"
            "        f.flush()\n"
            "    time.sleep(0.02)\n"
        )
        inner_cmd = f"true && {sys.executable} -c {shlex.quote(inner_script)}"
        runner_script = (
            "import sys\n"
            f"sys.path.insert(0, {_SCRIPTS_DIR!r})\n"
            "from ci_test_runner import execution\n"
            f"execution.run_pytest({inner_cmd!r}, {str(work)!r}, collection_timeout=30.0)\n"
        )
        runner = subprocess.Popen(
            [sys.executable, "-c", runner_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if pid_file.is_file() and heartbeat.is_file() and heartbeat.stat().st_size > 0:
                    break
                if runner.poll() is not None:
                    self.fail(f"runner exited prematurely ({runner.returncode})")
                time.sleep(0.02)
            self.assertTrue(pid_file.is_file(), "inner process did not start in time")
            inner_pid = int(pid_file.read_text())

            os.killpg(runner.pid, signal.SIGTERM)
            rc = runner.wait(timeout=15)
            self.assertEqual(rc, 128 + signal.SIGTERM)
            self._assert_pid_not_live(inner_pid)

            size_after_exit = heartbeat.stat().st_size
            time.sleep(0.25)
            self.assertEqual(heartbeat.stat().st_size, size_after_exit)
        finally:
            if runner.poll() is None:
                try:
                    os.killpg(runner.pid, signal.SIGKILL)
                except OSError:
                    pass
                runner.wait(timeout=5)
            if runner.stdout is not None:
                runner.stdout.close()

    def test_sigterm_during_watchdog_cleanup_exits_143_not_setup_error(self) -> None:
        import threading

        for send_sigterm in (True, False):
            with self.subTest(send_sigterm=send_sigterm):
                output_dir = _tmp_dir(self)
                prev_handler = signal.getsignal(signal.SIGTERM)
                timers: list = []

                class _JoinSignalTimer:
                    def __init__(self, interval, fn):
                        del interval
                        self.fn = fn
                        self.daemon = False
                        self._thread = None

                    def start(self):
                        pass

                    def trigger(self):
                        self._thread = threading.Thread(target=self.fn, daemon=True)
                        self._thread.start()

                    def cancel(self):
                        pass

                    def join(self, timeout=None):
                        if send_sigterm:
                            os.kill(os.getpid(), signal.SIGTERM)
                        if self._thread is not None:
                            self._thread.join(timeout=timeout)

                def _make_timer(interval, fn):
                    t = _JoinSignalTimer(interval, fn)
                    timers.append(t)
                    return t

                fired = False

                class _TriggerOnReady(io.StringIO):
                    def write(self, s):
                        nonlocal fired
                        n = super().write(s)
                        if not fired and s.strip() == "READY_FOR_TIMEOUT" and timers:
                            fired = True
                            timers[0].trigger()
                        return n

                script = "import time; print('READY_' + 'FOR_TIMEOUT', flush=True); time.sleep(30)"
                cmd = f"{sys.executable} -c {shlex.quote(script)}"
                with (
                    mock.patch.object(execution.sys, "stdout", _TriggerOnReady()),
                    mock.patch.object(execution.threading, "Timer", side_effect=_make_timer),
                ):
                    if send_sigterm:
                        with self.assertRaises(SystemExit) as ctx:
                            execution.run_pytest(cmd, str(output_dir), collection_timeout=10.0)
                        self.assertEqual(ctx.exception.code, 128 + signal.SIGTERM)
                    else:
                        with self.assertRaisesRegex(run_tests.SetupError, "collection timed out"):
                            execution.run_pytest(cmd, str(output_dir), collection_timeout=10.0)
                self.assertEqual(signal.getsignal(signal.SIGTERM), prev_handler)

    def test_sigterm_during_startup_terminates_spawned_process_and_restores_handler(self) -> None:
        import threading

        cmd = f"{sys.executable} -c 'import time; time.sleep(30)'"
        for mode in ("in_timer_init", "in_timer_start_unstarted", "timer_start_raises"):
            with self.subTest(mode=mode):
                output_dir = _tmp_dir(self)
                prev_handler = signal.getsignal(signal.SIGTERM)
                real_popen = execution.subprocess.Popen
                spawned: list[subprocess.Popen] = []

                def _track_popen(*args, **kwargs):
                    proc = real_popen(*args, **kwargs)
                    if kwargs.get("shell"):
                        spawned.append(proc)
                    return proc

                class _TimerStartSigterm(threading.Timer):
                    def start(self) -> None:
                        # Deliver SIGTERM before super().start() launches the OS thread,
                        # so `timer` is assigned but unstarted when finally: runs.
                        os.kill(os.getpid(), signal.SIGTERM)

                class _TimerStartError(threading.Timer):
                    def start(self) -> None:
                        raise RuntimeError("cannot start timer thread")

                real_timer = threading.Timer

                if mode == "in_timer_init":
                    timer_patch = mock.patch.object(
                        execution.threading,
                        "Timer",
                        side_effect=lambda *a, **kw: (
                            os.kill(os.getpid(), signal.SIGTERM),
                            real_timer(*a, **kw),
                        )[1],
                    )
                elif mode == "in_timer_start_unstarted":
                    timer_patch = mock.patch.object(
                        execution.threading, "Timer", _TimerStartSigterm
                    )
                else:
                    timer_patch = mock.patch.object(execution.threading, "Timer", _TimerStartError)

                with (
                    mock.patch.object(execution.sys, "stdout", io.StringIO()),
                    mock.patch.object(execution.subprocess, "Popen", side_effect=_track_popen),
                    timer_patch,
                ):
                    if mode == "timer_start_raises":
                        with self.assertRaisesRegex(RuntimeError, "cannot start timer thread"):
                            execution.run_pytest(cmd, str(output_dir), collection_timeout=10.0)
                    else:
                        with self.assertRaises(SystemExit) as ctx:
                            execution.run_pytest(cmd, str(output_dir), collection_timeout=10.0)
                        self.assertEqual(ctx.exception.code, 128 + signal.SIGTERM)
                self.assertEqual(len(spawned), 1)
                self._assert_pid_not_live(spawned[0].pid)
                self.assertEqual(signal.getsignal(signal.SIGTERM), prev_handler)

    def _require_tagged_process_scan(self) -> None:
        if Path("/proc").is_dir():
            return
        try:
            import psutil  # noqa: F401
        except ImportError:
            self.skipTest("requires /proc or psutil to locate tagged descendants")

    def test_post_exit_sweep_kills_detached_session_orphan(self) -> None:
        self._require_tagged_process_scan()
        for hold_stdout, set_title in ((False, False), (True, False), (False, True)):
            with self.subTest(hold_stdout=hold_stdout, set_title=set_title):
                if set_title:
                    try:
                        import setproctitle  # noqa: F401
                    except ImportError:
                        self.skipTest("requires setproctitle")
                output_dir = _tmp_dir(self)
                orphan_pid_file = output_dir / "orphan.pid"
                orphan_ready_file = output_dir / "orphan.ready"
                stdio_args = (
                    ""
                    if hold_stdout
                    else "    stdout=subprocess.DEVNULL,\n    stderr=subprocess.DEVNULL,\n"
                )
                set_title_stmt = (
                    "import setproctitle\n"
                    "setproctitle.setproctitle('[pytest-xdist running] test_orphan')\n"
                    if set_title
                    else ""
                )
                child_script = (
                    "import pathlib, signal, sys, time\n"
                    "def _on_term(_sig, _frame):\n"
                    "    sys.stdout.write('ORPHAN_CLEANUP_BYE\\n')\n"
                    "    sys.stdout.flush()\n"
                    "    sys.exit(0)\n"
                    "signal.signal(signal.SIGTERM, _on_term)\n"
                    f"{set_title_stmt}"
                    f"pathlib.Path({str(orphan_ready_file)!r}).write_text('ready')\n"
                    "time.sleep(60)\n"
                )
                script = (
                    "import os, pathlib, subprocess, sys, time\n"
                    "child = subprocess.Popen(\n"
                    f"    [sys.executable, '-c', {child_script!r}],\n"
                    "    start_new_session=True,\n"
                    "    stdin=subprocess.DEVNULL,\n"
                    f"{stdio_args}"
                    ")\n"
                    f"pathlib.Path({str(orphan_pid_file)!r}).write_text(str(child.pid))\n"
                    "deadline = time.monotonic() + 15.0\n"
                    f"while not pathlib.Path({str(orphan_ready_file)!r}).exists() and time.monotonic() < deadline:\n"
                    "    time.sleep(0.01)\n"
                    f"assert pathlib.Path({str(orphan_ready_file)!r}).exists(), 'orphan did not signal ready'\n"
                    "print('ORPHAN_READY', flush=True)\n"
                    "os._exit(1)\n"
                )
                cmd = f"{sys.executable} -c {shlex.quote(script)}"
                captured = io.StringIO()
                orphan_pid = None
                env_ctx = (
                    mock.patch.dict(os.environ, {"SPT_NOENV": ""})
                    if set_title
                    else contextlib.nullcontext()
                )
                try:
                    with (
                        env_ctx,
                        mock.patch.object(execution, "_ORPHAN_PIPE_EOF_GRACE_SECS", 0.3),
                        mock.patch.object(execution.sys, "stdout", captured),
                    ):
                        rc, _, _ = execution.run_pytest(
                            cmd, str(output_dir), collection_timeout=30.0
                        )
                    self.assertEqual(rc, 1)
                    self.assertTrue(orphan_pid_file.is_file())
                    orphan_pid = int(orphan_pid_file.read_text().strip())
                    self._assert_pid_not_live(orphan_pid)
                    out = captured.getvalue()
                    self.assertIn("ORPHAN_READY", out)
                    self.assertIn("[ORPHAN-CLEANUP]", out)
                    self.assertIn(str(orphan_pid), out)
                    self.assertIn("sending SIGTERM", out)
                    if hold_stdout:
                        self.assertIn("ORPHAN_CLEANUP_BYE", out)
                finally:
                    if orphan_pid is None and orphan_pid_file.is_file():
                        try:
                            orphan_pid = int(orphan_pid_file.read_text().strip())
                        except ValueError:
                            orphan_pid = None
                    if orphan_pid is not None:
                        try:
                            os.kill(orphan_pid, signal.SIGKILL)
                        except OSError:
                            pass

    def test_interrupt_cleans_up_detached_session_descendant(self) -> None:
        self._require_tagged_process_scan()
        output_dir = _tmp_dir(self)
        orphan_pid_file = output_dir / "orphan.pid"
        orphan_ready_file = output_dir / "orphan.ready"
        orphan_sigterm_file = output_dir / "orphan.sigterm"
        leader_sigterm_file = output_dir / "leader.sigterm"
        interrupted = False

        class _InterruptOnReady(io.StringIO):
            def write(self, s):
                nonlocal interrupted
                n = super().write(s)
                if not interrupted and s.strip() == "ORPHAN_READY":
                    interrupted = True
                    raise KeyboardInterrupt()
                return n

        child_script = (
            "import pathlib, signal, sys, time\n"
            "def _on_term(_sig, _frame):\n"
            f"    pathlib.Path({str(orphan_sigterm_file)!r}).write_text('SIGTERM')\n"
            "    sys.exit(0)\n"
            "signal.signal(signal.SIGTERM, _on_term)\n"
            f"pathlib.Path({str(orphan_ready_file)!r}).write_text('ready')\n"
            "time.sleep(60)\n"
        )
        script = (
            "import os, pathlib, signal, subprocess, sys, time\n"
            "def _on_leader_term(_sig, _frame):\n"
            f"    with open({str(leader_sigterm_file)!r}, 'a', encoding='utf-8') as fh:\n"
            "        fh.write('SIGTERM\\n')\n"
            "        fh.flush()\n"
            "signal.signal(signal.SIGTERM, _on_leader_term)\n"
            "child = subprocess.Popen(\n"
            f"    [sys.executable, '-c', {child_script!r}],\n"
            "    start_new_session=True,\n"
            "    stdin=subprocess.DEVNULL,\n"
            "    stdout=subprocess.DEVNULL,\n"
            "    stderr=subprocess.DEVNULL,\n"
            ")\n"
            f"pathlib.Path({str(orphan_pid_file)!r}).write_text(str(child.pid))\n"
            "deadline = time.monotonic() + 15.0\n"
            f"while not pathlib.Path({str(orphan_ready_file)!r}).exists() and time.monotonic() < deadline:\n"
            "    time.sleep(0.01)\n"
            f"assert pathlib.Path({str(orphan_ready_file)!r}).exists(), 'orphan did not signal ready'\n"
            "print('ORPHAN_READY', flush=True)\n"
            "end = time.monotonic() + 60.0\n"
            "while time.monotonic() < end:\n"
            f"    if pathlib.Path({str(leader_sigterm_file)!r}).exists():\n"
            "        time.sleep(0.3)\n"
            "        os._exit(0)\n"
            "    time.sleep(0.02)\n"
        )
        cmd = f"{sys.executable} -c {shlex.quote(script)}"
        orphan_pid = None
        try:
            with mock.patch.object(execution.sys, "stdout", _InterruptOnReady()):
                with self.assertRaises(KeyboardInterrupt):
                    execution.run_pytest(cmd, str(output_dir), collection_timeout=30.0)
            self.assertTrue(interrupted)
            self.assertTrue(orphan_pid_file.is_file())
            orphan_pid = int(orphan_pid_file.read_text().strip())
            self._assert_pid_not_live(orphan_pid)
            self.assertTrue(orphan_sigterm_file.is_file())
            self.assertEqual(orphan_sigterm_file.read_text(), "SIGTERM")
            self.assertTrue(leader_sigterm_file.is_file())
            self.assertEqual(leader_sigterm_file.read_text().splitlines(), ["SIGTERM"])
        finally:
            if orphan_pid is None and orphan_pid_file.is_file():
                try:
                    orphan_pid = int(orphan_pid_file.read_text().strip())
                except ValueError:
                    orphan_pid = None
            if orphan_pid is not None:
                try:
                    os.kill(orphan_pid, signal.SIGKILL)
                except OSError:
                    pass

    def test_collect_proc_candidates_filters_by_min_starttime_and_uid(self) -> None:
        uid = os.getuid()
        self_pid = os.getpid()
        base_pid = max(self_pid + 1000, 1000)

        class _FakeEntry:
            def __init__(self, st_uid: int) -> None:
                self._st_uid = st_uid

            def stat(self):
                return SimpleNamespace(st_uid=self._st_uid)

        entries = [
            (self_pid, _FakeEntry(uid), self_pid, 500),
            (base_pid + 1, _FakeEntry(uid), base_pid + 1, 499),
            (base_pid + 2, _FakeEntry(uid + 1), base_pid + 2, 500),
            (base_pid + 3, _FakeEntry(uid), base_pid + 3, 500),
            (base_pid + 4, _FakeEntry(uid), base_pid + 4, 650),
        ]
        with mock.patch.object(execution, "_iter_live_proc_entries", return_value=iter(entries)):
            self.assertEqual(
                execution._collect_proc_candidates(min_starttime=500),
                [base_pid + 3, base_pid + 4],
            )

    def test_scan_proc_candidates_with_helper_isolates_stalled_candidate_and_reports_errors(
        self,
    ) -> None:
        import selectors

        proc_root = _tmp_dir(self) / "proc"
        (proc_root / "101").mkdir(parents=True)
        (proc_root / "102").mkdir(parents=True)
        os.mkfifo(proc_root / "101" / "environ")
        (proc_root / "102" / "environ").write_bytes(b"OTHER=1\x00K=V\x00")

        real_popen = subprocess.Popen
        spawned: list[subprocess.Popen] = []
        scan_started: list[float] = []

        def _popen_after_match_ready(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            spawned.append(proc)
            assert proc.stdout is not None
            with selectors.DefaultSelector() as sel:
                sel.register(proc.stdout.fileno(), selectors.EVENT_READ)
                ready = sel.select(timeout=10.0)
            self.assertTrue(ready, "helper did not emit match past blocked candidate in time")
            scan_started.append(time.monotonic())
            return proc

        captured = io.StringIO()
        try:
            with (
                mock.patch.object(execution, "_TAGGED_SCAN_TIMEOUT_SECS", 0.25),
                mock.patch.object(
                    execution.subprocess, "Popen", side_effect=_popen_after_match_ready
                ),
                mock.patch.object(execution.sys, "stdout", captured),
            ):
                result = execution._scan_proc_candidates_with_helper(
                    [101, 102], b"K=V", proc_root=str(proc_root)
                )
            self.assertEqual(len(scan_started), 1)
            elapsed = time.monotonic() - scan_started[0]
            self.assertEqual(result, execution._TaggedScanResult([102], False))
            self.assertLess(elapsed, 3.0)
            self.assertIn("Tagged process scan timed out", captured.getvalue())
            self.assertEqual(len(spawned), 1)
            self.assertIsNotNone(spawned[0].poll())

            # Helper spawn failures and non-zero exits must report an incomplete scan
            # immediately without falling back to an unbounded in-process /proc read.
            def _failing_helper_popen(*args, **kwargs):
                proc = real_popen(
                    [
                        sys.executable,
                        "-S",
                        "-c",
                        "import sys; sys.stdout.write('102\\n'); sys.stdout.flush(); sys.exit(1)",
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                spawned.append(proc)
                return proc

            for label, popen_side_effect, expected_pids, expected_log in (
                (
                    "oserror",
                    OSError("spawn failed"),
                    [],
                    "Tagged process scan helper failed to start",
                ),
                (
                    "nonzero_exit",
                    _failing_helper_popen,
                    [102],
                    "Tagged process scan helper exited with status 1",
                ),
            ):
                with self.subTest(error=label):
                    err_captured = io.StringIO()
                    with (
                        mock.patch.object(execution, "_TAGGED_SCAN_TIMEOUT_SECS", 10.0),
                        mock.patch.object(
                            execution.subprocess, "Popen", side_effect=popen_side_effect
                        ),
                        mock.patch.object(execution.sys, "stdout", err_captured),
                    ):
                        err_result = execution._scan_proc_candidates_with_helper(
                            [101, 102], b"K=V", proc_root=str(proc_root)
                        )
                    self.assertEqual(err_result, execution._TaggedScanResult(expected_pids, False))
                    self.assertIn(expected_log, err_captured.getvalue())
        finally:
            for proc in spawned:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2.0)

    def test_cleanup_leftover_tagged_processes_warns_on_incomplete_scan(self) -> None:
        captured = io.StringIO()
        with (
            mock.patch.object(
                execution,
                "_scan_tagged_pids",
                return_value=execution._TaggedScanResult([], False),
            ),
            mock.patch.object(execution.sys, "stdout", captured),
        ):
            execution._cleanup_leftover_tagged_processes("tag-1", min_starttime=12345)
        self.assertIn("Tagged process scan was incomplete", captured.getvalue())

    def test_kill_process_tree_signals_group_first_and_skips_in_group_duplicate_sigterm(
        self,
    ) -> None:
        events: list[tuple[str, object]] = []
        fake_proc = mock.Mock()
        fake_proc.pid = 5000
        fake_proc.wait.return_value = 0
        fake_psutil = SimpleNamespace(
            Process=mock.Mock(return_value=SimpleNamespace(children=lambda recursive=True: [])),
            Error=Exception,
            wait_procs=mock.Mock(return_value=([], [])),
        )

        def _fake_killpg(pgid: int, sig: int) -> None:
            events.append(("killpg", (pgid, sig)))

        def _fake_scan_tagged(run_tag, min_starttime=None):
            events.append(("scan_tagged", (run_tag, min_starttime)))
            return execution._TaggedScanResult([5000, 5001, 6000] if len(events) == 2 else [], True)

        def _fake_getpgid(pid: int) -> int:
            return 5000 if pid in (5000, 5001) else 6000

        def _fake_signal_pids(pids, sig: int) -> None:
            events.append(("signal_pids", (list(pids), sig)))

        with (
            mock.patch.dict(sys.modules, {"psutil": fake_psutil}),
            mock.patch.object(execution.os, "killpg", side_effect=_fake_killpg),
            mock.patch.object(execution.os, "getpgid", side_effect=_fake_getpgid),
            mock.patch.object(execution, "_scan_tagged_pids", side_effect=_fake_scan_tagged),
            mock.patch.object(execution, "_record_proc_starttimes", return_value={}),
            mock.patch.object(execution, "_signal_pids", side_effect=_fake_signal_pids),
            mock.patch.object(execution, "_process_group_has_live_members", return_value=False),
        ):
            execution._kill_process_tree(fake_proc, run_tag="tag-1", min_starttime=12345)

        fake_psutil.Process.assert_called_once_with(5000)
        self.assertEqual(events[0], ("killpg", (5000, signal.SIGTERM)))
        self.assertEqual(events[1], ("scan_tagged", ("tag-1", 12345)))
        self.assertEqual(events[2], ("signal_pids", ([6000], signal.SIGTERM)))
        sigterm_targets = [
            pids for name, (pids, sig) in events if name == "signal_pids" and sig == signal.SIGTERM
        ]
        self.assertEqual(sigterm_targets, [[6000]])

    def test_kill_process_tree_sigkills_worker_discovered_during_verification(self) -> None:
        for slow_tracked_pid in (False, True):
            with self.subTest(slow_tracked_pid=slow_tracked_pid):
                signaled: list[tuple[list[int], int]] = []
                fake_proc = mock.Mock()
                fake_proc.pid = 5000
                fake_proc.wait.return_value = 0
                fake_psutil = SimpleNamespace(
                    Process=mock.Mock(
                        return_value=SimpleNamespace(children=lambda recursive=True: [])
                    ),
                    Error=Exception,
                    wait_procs=mock.Mock(return_value=([], [])),
                )
                scan_calls = 0

                def _fake_scan(_run_tag, min_starttime=None):
                    nonlocal scan_calls
                    scan_calls += 1
                    if not slow_tracked_pid:
                        if scan_calls == 3:
                            return execution._TaggedScanResult([7000], True)
                        return execution._TaggedScanResult([], True)
                    if scan_calls == 1:
                        return execution._TaggedScanResult([], True)
                    if scan_calls == 2:
                        return execution._TaggedScanResult([6000], True)
                    if scan_calls == 3:
                        return execution._TaggedScanResult([6000, 7000], True)
                    return execution._TaggedScanResult([6000], True)

                killed_pids: set[int] = set()

                def _fake_signal_pids(pids, sig: int) -> None:
                    pid_list = list(pids)
                    signaled.append((pid_list, sig))
                    if sig == signal.SIGKILL:
                        killed_pids.update(pid_list)

                def _fake_record_starttimes(pids):
                    return {pid: 999 for pid in pids if pid not in killed_pids or pid == 6000}

                def _fake_live_known(known):
                    return [
                        pid
                        for pid in known
                        if (slow_tracked_pid and pid == 6000) or pid not in killed_pids
                    ]

                captured = io.StringIO()
                wait_ctx = (
                    mock.patch.object(execution, "_POST_SIGKILL_WAIT_SECS", 0.25)
                    if slow_tracked_pid
                    else contextlib.nullcontext()
                )
                with (
                    mock.patch.dict(sys.modules, {"psutil": fake_psutil}),
                    wait_ctx,
                    mock.patch.object(execution.os, "killpg"),
                    mock.patch.object(execution, "_scan_tagged_pids", side_effect=_fake_scan),
                    mock.patch.object(
                        execution, "_record_proc_starttimes", side_effect=_fake_record_starttimes
                    ),
                    mock.patch.object(execution, "_live_known_pids", side_effect=_fake_live_known),
                    mock.patch.object(execution, "_signal_pids", side_effect=_fake_signal_pids),
                    mock.patch.object(
                        execution, "_process_group_has_live_members", return_value=False
                    ),
                    mock.patch.object(execution.sys, "stdout", captured),
                ):
                    execution._kill_process_tree(fake_proc, run_tag="tag-1", min_starttime=12345)

                if not slow_tracked_pid:
                    self.assertEqual(signaled, [([7000], signal.SIGKILL)])
                    self.assertNotIn("did not confirm full exit", captured.getvalue())
                else:
                    self.assertEqual(signaled, [([6000], signal.SIGKILL), ([7000], signal.SIGKILL)])
                    self.assertGreaterEqual(scan_calls, 3)
                    self.assertLessEqual(scan_calls, 8)
                    self.assertIn("did not confirm full exit", captured.getvalue())


class AppendTargetFilesTest(unittest.TestCase):
    def test_module_import_restores_sys_path_whether_initially_present_or_absent(self) -> None:
        # Compare immediately around module import so later pytest collection
        # changes to sys.path cannot cause false failures.
        self.assertEqual(_sys_path_after_import, _orig_sys_path)
        for initially_present in (False, True):
            with self.subTest(initially_present=initially_present):
                baseline = [p for p in sys.path if p != _SCRIPTS_DIR]
                if initially_present:
                    baseline.append(_SCRIPTS_DIR)
                with mock.patch.object(sys, "path", list(baseline)):
                    _import_runner_modules()
                    self.assertEqual(sys.path, baseline)

    def test_extract_target_files_deduplicates_maps_unittests_and_falls_back(self) -> None:
        work = _tmp_dir(self)
        (work / "test_unittests.py").write_text("")
        (work / "disaggregated").mkdir()
        (work / "disaggregated" / "test_server_start_timeout.py").write_text("")

        mixed_list = work / "regular.txt"
        mixed_list.write_text(
            "unittest/_torch/sampler/test_beam_search.py\n"
            "test_unittests.py::test_unittests_v2[b]\n"
            "disaggregated/test_server_start_timeout.py::test_resolve_server_start_timeout\n"
        )
        self.assertEqual(
            commands.extract_target_files(str(mixed_list), str(work)),
            ["test_unittests.py", "disaggregated/test_server_start_timeout.py"],
        )

        missing_list = work / "missing.txt"
        missing_list.write_text("test_unittests.py::test_a\ndoes_not_exist.py::test_b\n")
        self.assertEqual(commands.extract_target_files(str(missing_list), str(work)), [])

    def test_append_target_files_handles_prefixes_options_and_existing_targets(self) -> None:
        work = _tmp_dir(self)
        outside = _tmp_dir(self)
        present_outside = outside / "present.xml"
        present_outside.write_text("<testsuites/>")
        absent_outside = outside / "absent.xml"

        (work / "test_unittests.py").write_text("")
        (work / "disaggregated").mkdir()
        (work / "disaggregated" / "test_a.py").write_text("")
        (work / "cpp").mkdir()
        (work / "cpp" / "test_cpp.py").write_text("")

        mixed_list = work / "mixed.txt"
        mixed_list.write_text("unittest/_torch/test_x.py\ndisaggregated/test_a.py::test_one\n")
        cpp_list = work / "cpp.txt"
        cpp_list.write_text("cpp/test_cpp.py::test_one\n")

        cases = [
            (
                "env_and_shell_prefix_and_space_options",
                (
                    f"unset FOO && PYTHONPATH=/x:${{PYTHONPATH:-}} pytest -vv "
                    f"-o junit_logging=all -p no:xdist --rootdir {work} -k disaggregated "
                    f"--periodic-junit-xmlpath={present_outside} "
                    f"--durations-path={absent_outside} --test-list={mixed_list}"
                ),
                mixed_list,
                ["test_unittests.py", "disaggregated/test_a.py"],
            ),
            (
                "covered_by_relative_file",
                f"pytest -vv test_unittests.py --test-list={mixed_list}",
                mixed_list,
                ["disaggregated/test_a.py"],
            ),
            (
                "covered_by_nodeid",
                f"pytest -vv disaggregated/test_a.py::test_one --test-list={mixed_list}",
                mixed_list,
                ["test_unittests.py"],
            ),
            (
                "covered_by_relative_dir",
                f"pytest -vv cpp --test-list={cpp_list}",
                cpp_list,
                [],
            ),
            (
                "covered_by_absolute_dir",
                f"pytest -vv {work / 'cpp'} --test-list={cpp_list}",
                cpp_list,
                [],
            ),
            (
                "outside_rootdir_does_not_suppress_targets",
                f"pytest -vv --rootdir {outside} --test-list={mixed_list}",
                mixed_list,
                ["test_unittests.py", "disaggregated/test_a.py"],
            ),
            (
                "double_dash_positional_file",
                f"pytest -vv --test-list={mixed_list} -- test_unittests.py",
                mixed_list,
                ["disaggregated/test_a.py"],
            ),
        ]
        for label, cmd, list_file, expected_appended in cases:
            with self.subTest(case=label):
                got = commands.append_target_files(cmd, list_file, work)
                expected = f"{cmd} {shlex.join(expected_appended)}" if expected_appended else cmd
                self.assertEqual(got, expected)

    def test_run_and_isolated_wiring_narrow_targets_and_respect_pytest_target(self) -> None:
        work = _tmp_dir(self)
        out = _tmp_dir(self)
        (work / "test_unittests.py").write_text("")
        (work / "disaggregated").mkdir()
        (work / "disaggregated" / "test_iso.py").write_text("")

        regular_list = out / "regular.txt"
        regular_list.write_text("unittest/_torch/test_a.py\n")
        isolate_list = out / "isolate.txt"
        isolate_list.write_text("disaggregated/test_iso.py::test_case\n")

        base_argv = [
            "--test-db-list",
            str(out / "db.txt"),
            "--pytest-base-cmd",
            "pytest -vv",
            "--stage-name",
            "CPU-Generic-x86-1",
            "--output-dir",
            str(out),
            "--working-dir",
            str(work),
        ]
        rendered = (str(regular_list), str(isolate_list), 1, 1, False)

        # Without --pytest-target: both regular and isolated runs narrow targets.
        with (
            mock.patch.object(run_tests, "render_test_list", return_value=rendered),
            mock.patch.object(
                run_tests, "run_regular_tests", return_value=RunOutcome("results.xml")
            ) as regular_mock,
            mock.patch.object(
                execution, "run_pytest", return_value=(0, 1.0, [])
            ) as isolated_pytest_mock,
            mock.patch.object(run_tests, "merge_results"),
        ):
            self.assertEqual(run_tests.main(base_argv), 0)
        self.assertTrue(regular_mock.call_args.args[0].endswith(" test_unittests.py"))
        self.assertTrue(
            isolated_pytest_mock.call_args.args[0].endswith(" disaggregated/test_iso.py")
        )

        # With --pytest-target: regular keeps explicit target without appending extra files.
        with (
            mock.patch.object(run_tests, "render_test_list", return_value=rendered),
            mock.patch.object(
                run_tests, "run_regular_tests", return_value=RunOutcome("results.xml")
            ) as regular_mock,
            mock.patch.object(
                execution, "run_pytest", return_value=(0, 1.0, [])
            ) as isolated_pytest_mock,
            mock.patch.object(run_tests, "merge_results"),
        ):
            self.assertEqual(
                run_tests.main(
                    [*base_argv, "--pytest-target", "disaggregated/test_iso.py::test_case"]
                ),
                0,
            )
        self.assertNotIn("test_unittests.py", regular_mock.call_args.args[0])
        self.assertEqual(
            isolated_pytest_mock.call_args.args[0].count("disaggregated/test_iso.py"), 1
        )


class CheckAndRerunTest(unittest.TestCase):
    def _check_and_rerun(self, output_dir, fake_generate, fake_run_pytest):
        with (
            mock.patch.object(
                execution.test_rerun, "generate_rerun_tests_list", side_effect=fake_generate
            ),
            mock.patch.object(execution, "run_pytest", side_effect=fake_run_pytest) as run,
        ):
            outcome = execution.check_and_rerun(
                str(output_dir / "results.xml"),
                "pytest",
                str(output_dir),
                str(output_dir),
                "regular",
                [],
                str(output_dir / "regular.txt"),
            )
        return outcome, run

    def test_reruns_every_eligible_test_without_a_cap(self) -> None:
        output_dir = _tmp_dir(self)
        not_run = [f"unittest/t{i}.py" for i in range(24)]

        def fake_generate(rerun_dir, *args, **kwargs):
            Path(rerun_dir, "rerun_1.txt").write_text("\n".join(not_run) + "\n")

        def fake_run_pytest(cmd, working_dir, tail_lines=0, log_path=None):
            Path(output_dir, "rerun", "regular", "rerun_results_1.xml").write_text("<testsuites/>")
            return 0, 1.0, []

        outcome, run = self._check_and_rerun(output_dir, fake_generate, fake_run_pytest)

        run.assert_called_once()
        self.assertFalse(outcome.failed_after_rerun)
        self.assertFalse(outcome.not_rerun)
        self.assertEqual(len(outcome.rerun_xmls), 1)

    def test_crashed_rerun_keeps_the_earlier_attempt_xml(self) -> None:
        output_dir = _tmp_dir(self)
        rerun_dir = output_dir / "rerun" / "regular"

        def fake_generate(rerun_dir, *args, **kwargs):
            Path(rerun_dir, "rerun_1.txt").write_text("unittest/slow.py\n")
            Path(rerun_dir, "rerun_2.txt").write_text("unittest/fast.py\n")

        def fake_run_pytest(cmd, working_dir, tail_lines=0, log_path=None):
            # The first attempt fails with an XML; the second crashes without one.
            if "rerun_1.txt" in cmd:
                Path(rerun_dir, "rerun_results_1.xml").write_text("<testsuites/>")
            return 1, 1.0, []

        outcome, _ = self._check_and_rerun(output_dir, fake_generate, fake_run_pytest)

        self.assertTrue(outcome.failed_after_rerun)
        self.assertEqual(outcome.rerun_xmls, [str(rerun_dir / "rerun_results_1.xml")])
        self.assertEqual(
            outcome.failed_rerun_logs,
            [str(rerun_dir / "rerun_output_1.log"), str(rerun_dir / "rerun_output_2.log")],
        )

    def test_failure_not_eligible_for_rerun_is_reported(self) -> None:
        output_dir = _tmp_dir(self)

        def fake_generate(rerun_dir, *args, **kwargs):
            Path(rerun_dir, "rerun_0.txt").write_text("unittest/long.py\n")

        outcome, run = self._check_and_rerun(output_dir, fake_generate, None)

        run.assert_not_called()
        self.assertTrue(outcome.not_rerun)
        self.assertFalse(outcome.failed_after_rerun)

    def test_stage_policy_decides_what_is_rerun(self) -> None:
        output_dir = _tmp_dir(self)
        (output_dir / "results.xml").write_text(
            '<testsuites><testsuite name="stage" tests="1" failures="1">'
            '<testcase classname="unittest.fast" name="test_a" time="1.0">'
            '<failure message="boom">boom</failure></testcase>'
            "</testsuite></testsuites>"
        )
        test_name = execution.test_rerun.parse_name("unittest.fast", "test_a", "")
        (output_dir / "regular.txt").write_text(f"{test_name}\n")
        policy = {
            "rerun_enabled": False,
            "rerun_twice_max_duration_s": 300,
            "rerun_once_max_duration_s": 600,
            "max_failed_tests": None,
        }

        with mock.patch.object(execution, "run_pytest") as run:
            outcome = execution.check_and_rerun(
                str(output_dir / "results.xml"),
                "pytest",
                str(output_dir),
                str(output_dir),
                "regular",
                [],
                str(output_dir / "regular.txt"),
                rerun_policy=policy,
            )

        # Under the default policy this 1-second failure would be rerun twice.
        run.assert_not_called()
        self.assertTrue(outcome.not_rerun)
        self.assertTrue((output_dir / "rerun" / "regular" / "rerun_0.txt").exists())


class MergeResultsTest(unittest.TestCase):
    def test_rerun_report_covers_only_runs_that_were_rerun(self) -> None:
        output_dir = _tmp_dir(self)

        def xml(name):
            path = output_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('<testsuites><testsuite name="pytest"/></testsuites>')
            return str(path)

        regular = RunOutcome(xml("results.xml"), [xml("rerun/regular/rerun_results_1.xml")])
        iso_0 = RunOutcome(xml("results_isolated_0.xml"))
        iso_1 = RunOutcome(
            xml("results_isolated_1.xml"), [xml("rerun/isolated_1/rerun_results_2.xml")]
        )
        # pytest died before writing this one.
        iso_2 = RunOutcome(str(output_dir / "results_isolated_2.xml"))

        with (
            mock.patch.object(results.test_rerun, "generate_rerun_report") as report,
            mock.patch.object(results.test_rerun, "merge_junit_xmls") as merge,
        ):
            results.merge_results(str(output_dir), "stage", [regular, iso_0, iso_1, iso_2])

        self.assertEqual(
            report.call_args.args[1],
            [
                regular.result_xml,
                iso_1.result_xml,
                *regular.rerun_xmls,
                *iso_1.rerun_xmls,
            ],
        )
        self.assertEqual(
            merge.call_args.args[1],
            [
                regular.result_xml,
                *regular.rerun_xmls,
                iso_0.result_xml,
                iso_1.result_xml,
                *iso_1.rerun_xmls,
            ],
        )
        self.assertIn('name="stage"', Path(regular.result_xml).read_text())
        self.assertFalse(Path(iso_0.result_xml).exists())
        self.assertFalse(Path(iso_1.result_xml).exists())

    def test_no_rerun_report_without_reruns(self) -> None:
        output_dir = _tmp_dir(self)
        results.create_empty_results_xml(str(output_dir), "stage")

        with (
            mock.patch.object(results.test_rerun, "generate_rerun_report") as report,
            mock.patch.object(results.test_rerun, "merge_junit_xmls"),
        ):
            results.merge_results(
                str(output_dir), "stage", [RunOutcome(str(output_dir / "results.xml"))]
            )

        report.assert_not_called()


class RunExitCodeTest(unittest.TestCase):
    def _run(self, regular_outcome, counts=(1, 0), output_dir=None, cbts_empty=False):
        output_dir = output_dir or _tmp_dir(self)
        argv = [
            "--test-db-list",
            str(output_dir / "l0.txt"),
            "--pytest-base-cmd",
            "pytest",
            "--stage-name",
            "stage",
            "--output-dir",
            str(output_dir),
        ]
        rendered = ("regular.txt", "isolate.txt", *counts, cbts_empty)
        with (
            mock.patch.object(run_tests, "render_test_list", return_value=rendered),
            mock.patch.object(run_tests, "run_regular_tests", return_value=regular_outcome),
            mock.patch.object(run_tests, "merge_results"),
        ):
            return run_tests.main(argv)

    def test_passing_run_exits_zero(self) -> None:
        self.assertEqual(self._run(RunOutcome("results.xml")), 0)

    def test_failing_final_stage_xml_exits_tests_failed(self) -> None:
        failing_xml = (
            "<testsuites><testsuite>"
            '<testcase classname="c" name="t"><failure message="boom"/></testcase>'
            "</testsuite></testsuites>"
        )
        for name in (
            "results.xml",
            "results-sub-unittests-a.xml",
            "moe-results-sub-unittests-b.xml",
        ):
            with self.subTest(xml=name):
                output_dir = _tmp_dir(self)
                (output_dir / name).write_text(failing_xml)
                self.assertEqual(
                    self._run(RunOutcome("results.xml"), output_dir=output_dir),
                    run_tests.EXIT_TESTS_FAILED,
                )

    def test_failing_rerun_results_xml_does_not_fail_passing_stage(self) -> None:
        output_dir = _tmp_dir(self)
        (output_dir / "results.xml").write_text(
            '<testsuites><testsuite><testcase classname="c" name="t"/></testsuite></testsuites>'
        )
        (output_dir / "rerun_results.xml").write_text(
            "<testsuites><testsuite>"
            '<testcase classname="c" name="t"><failure message="first try"/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(self._run(RunOutcome("results.xml"), output_dir=output_dir), 0)

    def test_stage_rerun_policy_reaches_the_runs(self) -> None:
        output_dir = _tmp_dir(self)
        argv = [
            "--test-db-list",
            str(output_dir / "l0.txt"),
            "--pytest-base-cmd",
            "pytest",
            "--stage-name",
            "DGX_B200-PyTorch-1",
            "--output-dir",
            str(output_dir),
        ]
        policy = {"rerun_enabled": False}
        rendered = ("regular.txt", "isolate.txt", 1, 1, False)
        with (
            mock.patch.object(run_tests, "render_test_list", return_value=rendered),
            mock.patch.object(
                run_tests, "load_rerun_policy", return_value=(policy, "DGX_B200-*")
            ) as load,
            mock.patch.object(
                run_tests, "run_regular_tests", return_value=RunOutcome("results.xml")
            ) as regular,
            mock.patch.object(run_tests, "run_isolated_tests", return_value=[]) as isolated,
            mock.patch.object(run_tests, "merge_results"),
        ):
            self.assertEqual(run_tests.main(argv), 0)

        load.assert_called_once_with("DGX_B200-PyTorch-1")
        self.assertIs(regular.call_args.kwargs["rerun_policy"], policy)
        self.assertIs(isolated.call_args.kwargs["rerun_policy"], policy)

    def test_pre_and_post_merge_stages_group_tests_by_model(self) -> None:
        output_dir = _tmp_dir(self)
        rendered = ("regular.txt", "isolate.txt", 1, 0, False)
        for stage, grouped in (
            ("DGX_B200-PyTorch-1", True),
            ("DGX_B200-4_GPUs-PyTorch-1-cbts", True),
            ("DGX_B200-PyTorch-Post-Merge-1", True),
            ("GB300-4_GPUs-PyTorch-Post-Merge-2", True),
        ):
            with self.subTest(stage=stage):
                argv = [
                    "--test-db-list",
                    str(output_dir / "l0.txt"),
                    "--pytest-base-cmd",
                    "pytest",
                    "--stage-name",
                    stage,
                    "--output-dir",
                    str(output_dir),
                ]
                with (
                    mock.patch.object(
                        run_tests, "render_test_list", return_value=rendered
                    ) as collect,
                    mock.patch.object(
                        run_tests, "run_regular_tests", return_value=RunOutcome("results.xml")
                    ),
                    mock.patch.object(run_tests, "merge_results"),
                ):
                    self.assertEqual(run_tests.main(argv), 0)
                self.assertIs(collect.call_args.kwargs["split_by_model"], grouped)

    def test_stage_family_durations_reach_the_collection(self) -> None:
        output_dir = _tmp_dir(self)
        working_dir = _tmp_dir(self)
        (working_dir / ".test_durations").write_text(json.dumps({"b.py::test_b": 5.0}))
        (working_dir / ".test_durations_by_stage").write_text(
            json.dumps({"DGX_B200-PyTorch": {"a.py::test_a": 3.0}})
        )
        (output_dir / "l0.txt").write_text("a.py::test_a\nb.py::test_b TIMEOUT (60)\n")
        rendered = ("regular.txt", "isolate.txt", 1, 0, False)
        for stage, family_recorded in (
            ("DGX_B200-PyTorch-2", True),
            ("DGX_B200-PyTorch-2-cbts", True),
            ("DGX_H100-PyTorch-2", False),
        ):
            with self.subTest(stage=stage):
                argv = [
                    "--test-db-list",
                    str(output_dir / "l0.txt"),
                    "--pytest-base-cmd",
                    "pytest",
                    "--stage-name",
                    stage,
                    "--output-dir",
                    str(output_dir),
                    "--working-dir",
                    str(working_dir),
                ]
                with (
                    mock.patch.object(
                        run_tests, "render_test_list", return_value=rendered
                    ) as collect,
                    mock.patch.object(
                        run_tests, "run_regular_tests", return_value=RunOutcome("results.xml")
                    ),
                    mock.patch.object(run_tests, "merge_results"),
                ):
                    self.assertEqual(run_tests.main(argv), 0)
                durations_path = collect.call_args.args[4]
                if family_recorded:
                    self.assertEqual(
                        json.loads(Path(durations_path).read_text()),
                        {"a.py::test_a": 3.0, "b.py::test_b": 5.0},
                    )
                    self.assertEqual(collect.call_args.kwargs["follower_factor"], 1.0)
                else:
                    self.assertIsNone(durations_path)
                    self.assertIsNone(collect.call_args.kwargs["follower_factor"])

    def test_cpp_collection_is_narrowed_without_duplicating_execution_targets(self) -> None:
        output_dir = _tmp_dir(self)
        args = run_tests.parse_args(
            [
                "--test-db-list",
                str(output_dir / "list.txt"),
                "--pytest-base-cmd",
                "pytest /repo/tests/integration/defs/cpp",
                "--stage-name",
                "DGX_B200-CPP-1",
                "--output-dir",
                str(output_dir),
                "--working-dir",
                "/repo/tests/integration/defs",
            ]
        )
        with (
            mock.patch.object(
                run_tests, "render_test_list", return_value=("regular", "isolated", 1, 0, False)
            ) as collect,
            mock.patch.object(
                run_tests, "run_regular_tests", return_value=RunOutcome("results.xml")
            ) as regular,
            mock.patch.object(run_tests, "merge_results"),
        ):
            self.assertEqual(run_tests.run(args), 0)
        self.assertEqual(collect.call_args.args[5], ["/repo/tests/integration/defs/cpp"])
        self.assertEqual(collect.call_args.kwargs["output_dir"], str(output_dir))
        self.assertEqual(regular.call_args.args[0].count("/repo/tests/integration/defs/cpp"), 1)

    def test_failure_after_rerun_wins_over_not_rerun(self) -> None:
        outcome = RunOutcome("results.xml", failed_after_rerun=True, not_rerun=True)
        self.assertEqual(self._run(outcome), run_tests.EXIT_TESTS_FAILED)

    def test_failure_not_eligible_for_rerun(self) -> None:
        outcome = RunOutcome("results.xml", not_rerun=True)
        self.assertEqual(self._run(outcome), run_tests.EXIT_TESTS_NOT_RERUN)

    def test_failure_evidence_is_the_failed_reruns(self) -> None:
        output_dir = _tmp_dir(self)
        (output_dir / "first.log").write_text("Connection refused\n")
        (output_dir / "rerun.log").write_text("AssertionError\n")
        outcome = RunOutcome(
            "results.xml",
            failed_after_rerun=True,
            not_rerun=True,
            failed_rerun_logs=[str(output_dir / "rerun.log")],
            first_run_log=str(output_dir / "first.log"),
        )

        self._run(outcome, output_dir=output_dir)

        evidence = output_dir / execution.FAILURE_EVIDENCE_LOG
        self.assertEqual(evidence.read_text(), "AssertionError\n")

    def test_failure_evidence_is_the_run_not_rerun(self) -> None:
        output_dir = _tmp_dir(self)
        (output_dir / "first.log").write_text("GPU has fallen off the bus\n")
        outcome = RunOutcome(
            "results.xml", not_rerun=True, first_run_log=str(output_dir / "first.log")
        )

        self._run(outcome, output_dir=output_dir)

        evidence = output_dir / execution.FAILURE_EVIDENCE_LOG
        self.assertEqual(evidence.read_text(), "GPU has fallen off the bus\n")

    def test_passing_run_writes_no_failure_evidence(self) -> None:
        output_dir = _tmp_dir(self)
        self._run(RunOutcome("results.xml"), output_dir=output_dir)
        self.assertFalse((output_dir / execution.FAILURE_EVIDENCE_LOG).exists())

    def test_no_tests_is_a_setup_failure(self) -> None:
        self.assertEqual(self._run(None, counts=(0, 0)), run_tests.EXIT_SETUP_FAILED)

    def test_verified_empty_cbts_shard_exits_zero_with_a_skipped_record(self) -> None:
        import xml.etree.ElementTree as ET

        output_dir = _tmp_dir(self)
        self.assertEqual(self._run(None, counts=(0, 0), output_dir=output_dir, cbts_empty=True), 0)
        suite = ET.parse(output_dir / "results-cbts-empty.xml").getroot().find("testsuite")
        self.assertEqual(suite.get("skipped"), "1")
        self.assertEqual(suite.get("failures"), "0")
        self.assertEqual(suite.find("testcase").get("name"), "original-shard-empty-intersection")
        self.assertIsNotNone(suite.find("testcase/skipped"))


class StageDurationsTest(unittest.TestCase):
    MAMBA = "unittest/_torch/modules/mamba"
    MAMBA_NODE = f"test_unittests.py::test_unittests_v2[{MAMBA}]"

    def _write(self, shared, by_stage, listed):
        working_dir = _tmp_dir(self)
        if shared is not None:
            (working_dir / ".test_durations").write_text(json.dumps(shared))
        if by_stage is not None:
            (working_dir / ".test_durations_by_stage").write_text(json.dumps(by_stage))
        test_list = working_dir / "l0.txt"
        test_list.write_text("\n".join(listed) + "\n")
        return working_dir, str(test_list)

    def test_every_shard_of_a_stage_maps_to_one_family(self) -> None:
        for stage, family in (
            ("DGX_B200-PyTorch-3", "DGX_B200-PyTorch"),
            ("DGX_B200-PyTorch-12", "DGX_B200-PyTorch"),
            ("DGX_B200-4_GPUs-PyTorch-Post-Merge-2-cbts", "DGX_B200-4_GPUs-PyTorch-Post-Merge"),
            ("GB300-4_GPUs-PyTorch-1", "GB300-4_GPUs-PyTorch"),
        ):
            with self.subTest(stage=stage):
                self.assertEqual(durations.stage_family(stage), family)

    def test_family_durations_take_precedence_over_the_shared_file(self) -> None:
        working_dir, test_list = self._write(
            {"a.py::test_a": 10.0, self.MAMBA_NODE: 20.0, "b.py::test_b": 5.0, "c.py::test_c": 9.0},
            {
                "DGX_B200-PyTorch": {"a.py::test_a": 3.0, self.MAMBA: 7.0},
                "DGX_H100-PyTorch": {"b.py::test_b": 1.0},
            },
            [
                "a.py::test_a TIMEOUT (90)",
                f"{self.MAMBA} ISOLATION",
                "b.py::test_b",
                "d.py::test_d",
            ],
        )
        path, recorded, listed = durations.write_stage_durations(
            str(working_dir), "DGX_B200-PyTorch-2", None, str(_tmp_dir(self)), test_list
        )
        self.assertEqual((recorded, listed), (2, 4))
        # The stage's tests only: the family's durations, else the shared ones; d has neither.
        self.assertEqual(
            json.loads(Path(path).read_text()),
            {"a.py::test_a": 3.0, self.MAMBA: 7.0, self.MAMBA_NODE: 7.0, "b.py::test_b": 5.0},
        )

    def test_an_explicit_durations_file_replaces_the_shared_one(self) -> None:
        working_dir, test_list = self._write(
            {"c.py::test_c": 5.0},
            {"GB200-4_GPUs-PyTorch": {"a.py::test_a": 3.0}},
            ["a.py::test_a", "c.py::test_c"],
        )
        cluster = working_dir / ".test_durations_cluster"
        cluster.write_text(json.dumps({"c.py::test_c": 2.0}))
        for base, expected in (
            (cluster, {"a.py::test_a": 3.0, "c.py::test_c": 2.0}),
            # A cluster file that was never recorded leaves the family's durations alone.
            (working_dir / ".test_durations_absent", {"a.py::test_a": 3.0}),
        ):
            with self.subTest(base=base.name):
                path, _, _ = durations.write_stage_durations(
                    str(working_dir),
                    "GB200-4_GPUs-PyTorch-1",
                    str(base),
                    str(_tmp_dir(self)),
                    test_list,
                )
                self.assertEqual(json.loads(Path(path).read_text()), expected)

    def test_a_stage_without_family_durations_keeps_its_file(self) -> None:
        for by_stage in (
            None,
            {"DGX_H100-PyTorch": {"b.py::test_b": 1.0}},
            {"DGX_B200-PyTorch": {"z.py::test_not_listed": 1.0}},
        ):
            with self.subTest(by_stage=by_stage):
                working_dir, test_list = self._write(
                    {"b.py::test_b": 5.0}, by_stage, ["b.py::test_b"]
                )
                path, recorded, _ = durations.write_stage_durations(
                    str(working_dir), "DGX_B200-PyTorch-1", None, str(_tmp_dir(self)), test_list
                )
                self.assertEqual((path, recorded), (None, 0))


class ClusterDurationFilenamesTest(unittest.TestCase):
    _NEUTRAL_FILENAME_RE = re.compile(r"^\.[0-9a-f]{16}$")
    _GROOVY_CMD_RE = re.compile(
        r'def clusterFileName = sh\(\s*script:\s*"([^"]+)",\s*returnStdout:\s*true\s*\)\.trim\(\)'
    )

    def test_cluster_duration_filename_is_neutral_deterministic_and_idempotent(self) -> None:
        raw_name = "alpha-region-1"
        sanitized_name = "alpha_region_1"
        other_name = "beta-region-2"

        fn_raw = durations.cluster_duration_filename(raw_name)
        fn_sanitized = durations.cluster_duration_filename(sanitized_name)
        fn_other = durations.cluster_duration_filename(other_name)

        self.assertRegex(fn_raw, self._NEUTRAL_FILENAME_RE)
        self.assertEqual(fn_raw, ".69d971541ccd7b30")
        self.assertEqual(fn_raw, fn_sanitized)
        self.assertNotEqual(fn_raw, fn_other)
        self.assertNotIn("alpha", fn_raw)
        self.assertNotIn("region", fn_raw)

    def test_generate_duration_main_writes_neutral_cluster_filename(self) -> None:
        repo_root = _tmp_dir(self)
        durations_dir = repo_root / generate_duration.TEST_DURATIONS_DIR
        durations_dir.mkdir(parents=True)
        sample_durations = {
            f"accuracy/test_sample.py::test_case_{i}": float(i + 1)
            for i in range(generate_duration.MIN_CLUSTER_TESTS)
        }
        with (
            mock.patch.object(generate_duration, "_REPO_ROOT", str(repo_root)),
            mock.patch.object(
                generate_duration,
                "query_opensearch_durations",
                return_value=sample_durations,
            ),
            mock.patch.object(
                sys,
                "argv",
                ["generate_duration.py", "--cluster", "alpha-west", "--no-filter"],
            ),
        ):
            generate_duration.main()

        written = sorted(p for p in durations_dir.iterdir() if p.is_file())
        self.assertEqual(len(written), 1)
        self.assertRegex(written[0].name, self._NEUTRAL_FILENAME_RE)
        self.assertEqual(written[0].name, ".f361c7aa12a1f28c")
        self.assertNotIn("alpha", written[0].name)
        self.assertNotIn("west", written[0].name)
        self.assertEqual(json.loads(written[0].read_text(encoding="utf-8")), sample_durations)

    def test_update_test_durations_groovy_uses_shared_durations_cli(self) -> None:
        groovy_path = REPO_ROOT / "jenkins" / "UpdateTestDurations.groovy"
        groovy_src = groovy_path.read_text(encoding="utf-8")
        match = self._GROOVY_CMD_RE.search(groovy_src)
        self.assertIsNotNone(
            match, "UpdateTestDurations.groovy must compute clusterFileName via sh"
        )
        self.assertIn(
            'def clusterDurationPath = "${TEST_DURATIONS_DIR}/${clusterFileName}"',
            groovy_src,
        )
        cmd_tokens = shlex.split(match.group(1))
        for sample, expected in (
            ("alpha-west", ".f361c7aa12a1f28c"),
            ("alpha_west", ".f361c7aa12a1f28c"),
            ("cluster01", ".055c9a05fb996225"),
        ):
            with self.subTest(sample=sample):
                cluster_key = re.sub(r"[^a-zA-Z0-9]", "_", sample)
                cmd = [
                    tok.replace("${SCM_ROOT}", str(REPO_ROOT)).replace("${clusterKey}", cluster_key)
                    for tok in cmd_tokens
                ]
                out = subprocess.check_output(
                    cmd,
                    text=True,
                    timeout=30,
                ).strip()
                self.assertRegex(out, self._NEUTRAL_FILENAME_RE)
                self.assertEqual(out, expected)

    def test_checked_in_test_durations_dir_uses_neutral_filenames(self) -> None:
        durations_dir = REPO_ROOT / generate_duration.TEST_DURATIONS_DIR
        files = sorted(p for p in durations_dir.iterdir() if p.is_file())
        self.assertGreater(len(files), 1)
        for path in files:
            if path.name != ".general":
                self.assertRegex(path.name, self._NEUTRAL_FILENAME_RE)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)
            self.assertGreater(len(data), 0)


class CountXmlResultsTest(unittest.TestCase):
    def test_counts_passed_and_failed_excluding_skipped(self) -> None:
        xml = _tmp_dir(self) / "results.xml"
        xml.write_text(
            "<testsuites><testsuite>"
            '<testcase name="a"/>'
            '<testcase name="b"/>'
            '<testcase name="c"><failure message="x"/></testcase>'
            '<testcase name="d"><error message="y"/></testcase>'
            '<testcase name="e"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(results.count_xml_results(str(xml)), (2, 2))

    def test_missing_xml_counts_nothing(self) -> None:
        self.assertEqual(results.count_xml_results("/nonexistent/results.xml"), (0, 0))


if __name__ == "__main__":
    unittest.main()
