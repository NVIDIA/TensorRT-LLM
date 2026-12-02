# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise rank synchronization, cross-host reduction and incomplete collection."""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[4]
_OUTER = _ROOT / "jenkins/scripts/cbts"
_UTILS = _OUTER / "cbts/coverage/collection"
_INJECTORS = _OUTER / "cbts_injectors"
sys.path.insert(0, str(_OUTER))

from cbts.coverage.collection.compact_db import merge_databases, write_leaf_database  # noqa: E402
from cbts.coverage.collection.multi_node import (  # noqa: E402
    RankSynchronization,
    functional_topology,
    junit_multi_node_cases,
    process_role,
    rank_completeness,
)
from cbts.coverage.collection.pystart import PyStartTracker  # noqa: E402

_STAGE = "GB200-8_GPUs-2_Nodes-PyTorch-1"
_TEST = "accuracy/test_model.py::test_multi_node"


def _write_leaf(
    path: Path,
    *,
    stage: str,
    process_uid: str,
    touches: dict[str, set[tuple[str, str]]],
    outcomes: dict[str, str],
    rank_flushes: dict[str, str] | None = None,
) -> None:
    diagnostics = {}
    for value in (rank_flushes or {}).values():
        record = json.loads(value)
        record["touched"] = True
        diagnostics.setdefault(record["process"], {})[f"multi_node_flush:{record['token']}"] = (
            json.dumps(record)
        )
    write_leaf_database(
        path,
        stage=stage,
        process_uid=process_uid,
        touches=touches,
        outcomes=outcomes,
        diagnostics=diagnostics,
    )


class MultiNodeCoverageTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pytest"), "requires pytest in the subprocess")
    def test_pytest_passes_but_missing_ranks_invalidate_coverage(self) -> None:
        self._check_pytest_collection(multi_node=True)

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "requires pytest in the subprocess")
    def test_single_gpu_collection_keeps_original_outcome_and_process_count(self) -> None:
        self._check_pytest_collection(multi_node=False)

    def _check_pytest_collection(self, *, multi_node: bool) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            package = root / "tensorrt_llm"
            package.mkdir()
            (package / "__init__.py").write_text("def run():\n    return 42\n")
            (root / "test_example.py").write_text(
                "from tensorrt_llm import run\ndef test_passes():\n    assert run() == 42\n"
            )
            config = root / "coverage.ini"
            config.write_text(f"[run]\nsource = {package}\ndata_file = {root}/.coverage.{_STAGE}\n")
            environment = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join(
                    (str(_INJECTORS), str(_OUTER), str(root), os.environ.get("PYTHONPATH", ""))
                ),
                PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                CBTS_PROCESS_ROLE="outer_pytest",
                CBTS_STAGE=_STAGE,
                CBTS_COVERAGE_CONFIG=str(config),
                CBTS_MARKER_FILE=str(root / "marker"),
                CBTS_MPI_WORLD_SIZE="8",
                CBTS_MPI_NODE_COUNT="2",
                CBTS_RANK_TIMEOUT_SECONDS="0",
            )
            for key in ("CBTS_TEST_ID", "CBTS_STOP_FILE"):
                environment.pop(key, None)
            if not multi_node:
                environment.pop("CBTS_MPI_WORLD_SIZE")
                environment.pop("CBTS_MPI_NODE_COUNT")
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-p",
                    "cbts_plugin",
                    "--noconftest",
                    "-c",
                    os.devnull,
                    str(root / "test_example.py"),
                ],
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            leaves = list(root.glob(".cbtscov.*.sqlite"))
            self.assertEqual(len(leaves), 1)
            with sqlite3.connect(leaves[0]) as connection:
                self.assertEqual(
                    connection.execute(
                        "SELECT outcome, tainted FROM test_case_meta WHERE test != ''"
                    ).fetchall(),
                    [("passed", 1)] if multi_node else [("passed", 0)],
                    str(connection.execute("SELECT * FROM taint_rows").fetchall())
                    + result.stdout
                    + result.stderr,
                )
                if multi_node:
                    self.assertFalse(rank_completeness(connection)[0]["complete"])
                else:
                    self.assertEqual(rank_completeness(connection), [])

    def test_waiting_periodic_save_cannot_overwrite_newer_test_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            tracker = PyStartTracker([], temporary, _STAGE)
            tracker._data[_TEST] = {("/wheel/tensorrt_llm/old.py", "old")}
            entered = threading.Event()
            lock = threading.Lock()

            class Gate:
                def __enter__(self) -> None:
                    entered.set()
                    lock.acquire()

                def __exit__(self, *_args: object) -> None:
                    lock.release()

            tracker._save_lock = Gate()
            lock.acquire()
            periodic = threading.Thread(target=tracker.save)
            periodic.start()
            try:
                self.assertTrue(entered.wait(timeout=5))
                tracker._data[_TEST + "_new"] = {("/wheel/tensorrt_llm/new.py", "new")}
            finally:
                lock.release()
                periodic.join(timeout=5)
            self.assertFalse(periodic.is_alive())
            with sqlite3.connect(next(Path(temporary).glob(".cbtscov.*.sqlite"))) as connection:
                self.assertEqual(
                    connection.execute(
                        "SELECT qualname FROM touch_rows ORDER BY qualname"
                    ).fetchall(),
                    [("new",), ("old",)],
                )

    def test_role_excludes_launcher_helpers_and_inherited_subprocesses(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"CBTS_MPI_WORLD_SIZE": "8", "CBTS_MPI_NODE_COUNT": "2", "SLURM_PROCID": "7"},
            clear=True,
        ):
            self.assertEqual(
                process_role(["python", "-m", "tensorrt_llm.llmapi.mgmn_worker_node"]),
                "mpi-rank=7,world=8,nodes=2",
            )
            self.assertEqual(
                process_role(
                    ["python", "-m", "tensorrt_llm.llmapi.mgmn_leader_node", "--action", "stop"]
                ),
                "",
            )
            self.assertEqual(process_role(["python", "-c", "print('helper')"]), "")
            self.assertEqual(
                process_role(["pytest"], outer_pytest=True), "mpi-coordinator,world=8,nodes=2"
            )
            self.assertEqual(process_role(["pytest"]), "")

    def test_cross_host_merge_preserves_exact_ranks_and_detects_lost_rank(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            leaves = []
            for rank in range(8):
                leaf = root / f"rank{rank}.sqlite"
                host = f"node{rank // 4}"
                _write_leaf(
                    leaf,
                    stage=_STAGE,
                    process_uid=f"{_STAGE}/mpi-rank={rank},world=8,nodes=2/{host}.Xunique.pid42",
                    touches={_TEST: {(f"/wheel/tensorrt_llm/rank{rank}.py", "run")}},
                    outcomes={},
                    rank_flushes={
                        str(rank): json.dumps(
                            {
                                "stage": _STAGE,
                                "test": _TEST,
                                "process": f"{_STAGE}/mpi-rank={rank},world=8,nodes=2/{host}.Xunique.pid42",
                                "token": "final",
                            }
                        )
                    },
                )
                leaves.append(leaf)
            coordinator = root / "coordinator.sqlite"
            _write_leaf(
                coordinator,
                stage=_STAGE,
                process_uid=f"{_STAGE}/mpi-coordinator,world=8,nodes=2/node0.Xparent.pid42",
                touches={_TEST: {("/wheel/tensorrt_llm/coordinator.py", "run")}},
                outcomes={_TEST: "passed"},
                rank_flushes={
                    "coordinator": json.dumps(
                        {
                            "stage": _STAGE,
                            "test": _TEST,
                            "process": f"{_STAGE}/mpi-coordinator,world=8,nodes=2/node0.Xparent.pid42",
                            "token": "final",
                        }
                    )
                },
            )
            auxiliary = root / "auxiliary.sqlite"
            _write_leaf(
                auxiliary,
                stage=_STAGE,
                process_uid=f"{_STAGE}/node0.Xhelper.pid42",
                touches={_TEST: {("/wheel/tensorrt_llm/helper.py", "run")}},
                outcomes={},
            )
            node0, node1 = root / "node0.sqlite", root / "node1.sqlite"
            merge_databases([coordinator, *leaves[:4]], node0).close()
            merge_databases(leaves[4:], node1).close()
            with merge_databases([node0, node1, node0], root / "merged.sqlite") as connection:
                audit = rank_completeness(connection)
                self.assertTrue(audit[0]["complete"])
                self.assertEqual(audit[0]["ranks"], list(range(8)))
                self.assertEqual(audit[0]["hosts"], ["node0", "node1"])
                self.assertEqual(
                    connection.execute("SELECT COUNT(*) FROM process").fetchone(), (9,)
                )
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM touch").fetchone(), (9,))
            report = root / "report"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cbts.command.coverage.collection.pystart_report",
                    "--glob",
                    str(root / "merged.sqlite"),
                    "--out-sqlite",
                    str(root / "report.sqlite"),
                    "--out-dir",
                    str(report),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("CBTS multi-node ranks: 1/1 complete", result.stdout)
            self.assertTrue(
                json.loads((report / "multi_node_ranks.json").read_text())[0]["complete"]
            )
            self.assertIn("multi_node_ranks.json", (report / "index.html").read_text())
            # Transport can return an older periodic snapshot with all the same
            # rank identities and touches, but without the final flush proof.
            with sqlite3.connect(leaves[7]) as connection:
                connection.execute(
                    "DELETE FROM process_diagnostic WHERE key GLOB 'multi_node_flush:*'"
                )
            with merge_databases([coordinator, *leaves], root / "stale.sqlite") as connection:
                audit = rank_completeness(connection)
                self.assertEqual(audit[0]["missing_flush_ranks"], [7])
                self.assertFalse(audit[0]["complete"])
            # Nine processes still saved, but rank 7's data was lost in transport.
            with merge_databases(
                [coordinator, *leaves[:7], auxiliary], root / "lost.sqlite"
            ) as connection:
                audit = rank_completeness(connection)
                self.assertFalse(audit[0]["complete"])
                self.assertEqual(audit[0]["missing_ranks"], [7])

    @unittest.skipUnless(
        os.name == "posix" and hasattr(sys, "monitoring"), "requires POSIX and Python 3.12+"
    )
    def test_efa_sigterm_replay_saves_graceful_cleanup_and_leaves_channel(self) -> None:
        self._check_efa_sigterm(save_failure=False)

    @unittest.skipUnless(
        os.name == "posix" and hasattr(sys, "monitoring"), "requires POSIX and Python 3.12+"
    )
    def test_efa_sigterm_save_failure_still_marks_collection_incomplete(self) -> None:
        self._check_efa_sigterm(save_failure=True)

    def _check_efa_sigterm(self, *, save_failure: bool) -> None:
        from cbts.coverage.collection.channel import ContextServer

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            package = root / "tensorrt_llm"
            package.mkdir()
            (package / "__init__.py").write_text(
                "def work():\n    return 1\ndef cleanup():\n    return 2\n"
            )
            script = root / "trtllm-serve"
            script.write_text("""import signal, time, os
from pathlib import Path
from tensorrt_llm import work, cleanup
original = signal.getsignal(signal.SIGTERM)
received = False
def graceful_shutdown(signum, frame):
    global received
    received = True
signal.signal(signal.SIGTERM, graceful_shutdown)
work()
Path(os.environ["READY_FILE"]).touch()
while not received:
    time.sleep(0.01)
cleanup()
if os.environ["FAIL_SAVE"] == "1":
    import sitecustomize
    def fail_save():
        raise OSError("injected final snapshot failure")
    sitecustomize._tracker.save = fail_save
signal.signal(signal.SIGTERM, original)
signal.raise_signal(signal.SIGTERM)
""")
            config = root / "coverage.ini"
            config.write_text(f"[run]\nsource = {package}\ndata_file = {root}/.coverage.{_STAGE}\n")
            server = ContextServer.start(strict_stop=True)
            self.assertTrue(server.announce(_TEST))
            environment = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join((str(_INJECTORS), str(_OUTER), str(root))),
                CBTS_COVERAGE_CONFIG=str(config),
                CBTS_STAGE=_STAGE,
                CBTS_CONTEXT_SOCKET=server.address,
                CBTS_DISAGG_FUNCTIONAL="1",
                CBTS_PERIODIC_SAVE_SECONDS="3600",
                READY_FILE=str(root / "ready"),
                FAIL_SAVE="1" if save_failure else "0",
            )
            environment.pop("CBTS_PROCESS_ROLE", None)
            process = subprocess.Popen(
                [sys.executable, str(script)],
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                import time

                deadline = time.monotonic() + 10
                while not (root / "ready").exists() and process.poll() is None:
                    if time.monotonic() >= deadline:
                        self.fail("instrumented service did not become ready")
                    time.sleep(0.01)
                process.terminate()
                _stdout, stderr = process.communicate(timeout=15)
                self.assertEqual(process.returncode, -15, stderr)
                self.assertTrue(server.close())
                leaves = list(root.glob(".cbtscov.*.sqlite"))
                if save_failure:
                    self.assertEqual(leaves, [], stderr)
                    self.assertTrue(
                        any(row[2] == "incomplete" for row in server.taints),
                        server.taints,
                    )
                    return
                self.assertEqual(server.taints, [], stderr)
                self.assertEqual(len(leaves), 1, stderr)
                with sqlite3.connect(leaves[0]) as connection:
                    functions = {
                        r[0]
                        for r in connection.execute(
                            "SELECT qualname FROM touch_rows WHERE test != ''"
                        )
                    }
                    self.assertTrue({"work", "cleanup"}.issubset(functions), functions)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=5)
                server.close()

    def test_four_node_topology_and_completely_missing_stage_are_incomplete(self) -> None:
        stage = "GB300-16_GPUs-4_Nodes-PyTorch-SingleNvlinkDomain-Post-Merge-3"
        self.assertEqual(functional_topology(stage), (16, 4))
        self.assertIsNone(functional_topology(stage + "-unexpected"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            leaf = root / "empty.sqlite"
            _write_leaf(leaf, stage="unrelated", process_uid="helper", touches={}, outcomes={})
            xml = root / "results.xml"
            xml.write_text(
                f'<testsuite><testcase classname="{stage}.accuracy.test_model.TestModel" '
                'name="test_gsm8k[dep16]"/></testsuite>'
            )
            expected = junit_multi_node_cases([str(xml)])
            self.assertEqual(
                expected, {(stage, "accuracy/test_model.py::TestModel::test_gsm8k[dep16]")}
            )
            with sqlite3.connect(leaf) as connection:
                item = rank_completeness(connection, expected)[0]
            self.assertFalse(item["complete"])
            self.assertEqual(item["missing_ranks"], list(range(16)))
            self.assertFalse(item["flush_requested"])

    def test_disagg_roles_keep_independent_flush_tokens_and_global_rank_ids(self) -> None:
        stage = "DGX_B300-2_GPUs-2_Nodes-PyTorch-Disagg-PerfSanity-FUNCTIONAL-ONLY-1"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            leaves = []
            for role, ranks in [
                ("CTX_0", [0]),
                ("GEN_0", [1]),
                ("DISAGG_SERVER", []),
                ("BENCHMARK", []),
            ]:
                environment = dict(
                    CBTS_MPI_WORLD_SIZE="2",
                    CBTS_MPI_NODE_COUNT="2",
                    CBTS_DISAGG_FUNCTIONAL="1",
                    DISAGG_SERVING_TYPE=role,
                    SLURM_PROCID="0",
                )
                host = "node1" if role == "GEN_0" else "node0"
                coordinator = f"{stage}/mpi-coordinator,world=2,nodes=2/{host}.X{role}.pid42"
                processes = [(coordinator, True)]
                if ranks:
                    with mock.patch.dict(os.environ, environment, clear=True):
                        rank_role = process_role(["-m", "tensorrt_llm.llmapi.mgmn_leader_node"])
                        self.assertTrue(rank_role.startswith(f"mpi-rank={ranks[0]},"))
                        sync = RankSynchronization(
                            PyStartTracker([], temporary, stage), str(root / "marker"), rank_role
                        )
                        self.assertEqual(sync.expected_ranks, ranks)
                        self.assertEqual(sync.directory.name, role)
                    processes.append((f"{stage}/{rank_role}/{host}.Xworker.pid42", False))
                for index, (uid, outer) in enumerate(processes):
                    path = root / f"{role}-{index}.sqlite"
                    record = dict(stage=stage, test=_TEST, token=role, process=uid, scope=role)
                    if outer:
                        record["expected_ranks"] = ranks
                    _write_leaf(
                        path,
                        stage=stage,
                        process_uid=uid,
                        touches={_TEST: {("/wheel/tensorrt_llm/model.py", "run")}},
                        outcomes={_TEST: "passed"} if outer else {},
                        rank_flushes={role: json.dumps(record)},
                    )
                    leaves.append(path)
            with merge_databases(leaves, root / "all.sqlite") as connection:
                item = rank_completeness(connection)[0]
                self.assertTrue(item["complete"])
                self.assertEqual(item["ranks"], [0, 1])
            with merge_databases(leaves[:-1], root / "missing-role.sqlite") as connection:
                item = rank_completeness(connection)[0]
                self.assertFalse(item["complete"])
                self.assertEqual(item["missing_roles"], ["BENCHMARK"])

    def test_missing_rank_times_out_without_failing_functional_test(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch.dict(
                os.environ, {"CBTS_MPI_WORLD_SIZE": "8", "CBTS_RANK_TIMEOUT_SECONDS": "0"}
            ),
        ):
            tracker = PyStartTracker([], temporary, _STAGE)
            sync = RankSynchronization(
                tracker, str(Path(temporary) / "marker"), "mpi-coordinator,world=8,nodes=2"
            )
            self.assertFalse(sync.synchronize(_TEST, "start"))

    @unittest.skipUnless(
        hasattr(sys, "monitoring") and importlib.util.find_spec("pytest"),
        "requires Python 3.12+ and pytest",
    )
    def test_live_rank_bootstrap_switches_context_and_flushes_before_exit(self) -> None:
        """Live services exercise 8/16-rank aggregation and role-scoped EFA coordination."""
        for workers, world, nodes, scope in [(8, 8, 2, ""), (16, 16, 4, ""), (1, 2, 2, "CTX_0")]:
            with self.subTest(workers=workers, scope=scope):
                self._exercise_live_bootstrap(workers, world, nodes, scope)

    def _exercise_live_bootstrap(self, workers: int, world: int, nodes: int, scope: str) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            package = root / "tensorrt_llm"
            modules = package / "llmapi"
            modules.mkdir(parents=True)
            (package / "__init__.py").touch()
            (modules / "__init__.py").touch()
            worker = """import os, time
from pathlib import Path
root = Path(os.environ["SIM_WORKSPACE"])
rank = os.environ["SLURM_PROCID"]
def work():
    return int(rank) + 1
last = ""
while not (root / "exit").exists():
    try:
        token = (root / "work").read_text()
    except FileNotFoundError:
        token = ""
    if token and token != last:
        work()
        (root / ("done" + rank)).write_text(token)
        last = token
    time.sleep(0.01)
"""
            (modules / "mgmn_worker_node.py").write_text(worker)
            (modules / "mgmn_leader_node.py").write_text(worker)
            (package / "driver.py").write_text("""import os, time
from pathlib import Path
def drive():
    root = Path(os.environ["SIM_WORKSPACE"])
    token = os.environ["CBTS_TEST_ID"]
    (root / "work").write_text(token)
    deadline = time.monotonic() + 15
    while not all((root / f"done{rank}").exists() and
                  (root / f"done{rank}").read_text() == token for rank in range(int(os.environ["SIM_WORLD"]))):
        if time.monotonic() >= deadline:
            raise TimeoutError("simulated rank work timed out")
        time.sleep(0.01)
""")
            (root / "test_driver.py").write_text(
                "from tensorrt_llm.driver import drive\ndef test_first():\n    drive()\n"
                "def test_second():\n    drive()\n"
            )
            config, marker = root / "coverage.ini", root / "marker"
            config.write_text(f"[run]\nsource = {package}\ndata_file = {root}/.coverage.{_STAGE}\n")
            environment = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join((str(_INJECTORS), str(_OUTER), str(root))),
                CBTS_COVERAGE_CONFIG=str(config),
                CBTS_MARKER_FILE=str(marker),
                CBTS_MPI_WORLD_SIZE=str(world),
                CBTS_MPI_NODE_COUNT=str(nodes),
                CBTS_STAGE=_STAGE,
                CBTS_PERIODIC_SAVE_SECONDS="60",
                SIM_WORKSPACE=str(root),
                SIM_WORLD=str(workers),
                CBTS_DISAGG_FUNCTIONAL="1" if scope else "",
                DISAGG_SERVING_TYPE=scope,
            )
            for key in ("CBTS_TEST_ID", "CBTS_STOP_FILE"):
                environment.pop(key, None)
            processes = []
            logs = []
            try:
                for rank in range(workers):
                    log = (root / f"rank{rank}.log").open("w+")
                    logs.append(log)
                    processes.append(
                        subprocess.Popen(
                            [
                                sys.executable,
                                "-m",
                                "tensorrt_llm.llmapi.mgmn_leader_node"
                                if rank == 0
                                else "tensorrt_llm.llmapi.mgmn_worker_node",
                            ],
                            cwd=root,
                            env=dict(environment, SLURM_PROCID=str(rank)),
                            stdout=log,
                            stderr=log,
                        )
                    )
                coordinator = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pytest",
                        "-p",
                        "cbts_plugin",
                        "--noconftest",
                        "-c",
                        os.devnull,
                        str(root / "test_driver.py"),
                    ],
                    cwd=root,
                    env=dict(
                        environment,
                        CBTS_PROCESS_ROLE="outer_pytest",
                        CBTS_RANK_TIMEOUT_SECONDS="15",
                        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                    ),
                    capture_output=True,
                    text=True,
                    timeout=45,
                )
                self.assertEqual(coordinator.returncode, 0, coordinator.stdout + coordinator.stderr)
                self.assertTrue(all(process.poll() is None for process in processes))
                leaves = list(root.glob(".cbtscov.*.sqlite"))
                self.assertEqual(len(leaves), workers + 1)
                with merge_databases(leaves, root / "merged.sqlite") as connection:
                    audit = rank_completeness(connection)
                    self.assertEqual(len(audit), 2)
                    for item in audit:
                        self.assertEqual(item["missing_ranks"], [1] if scope else [])
                        self.assertEqual(item["missing_flush_ranks"], [])
                        self.assertTrue(item["coordinator"])
                        self.assertEqual(item["outcome"], "passed")
                        self.assertEqual(item["tainted"], 0)
                        # Local processes must not claim real two-node placement.
                        self.assertFalse(item["complete"])
                    touched_tests = {
                        row[0]
                        for row in connection.execute(
                            "SELECT DISTINCT test FROM touch_rows WHERE qualname = 'work'"
                        )
                    }
                    self.assertEqual(
                        touched_tests,
                        {
                            f"{_STAGE}/test_driver.py::test_first",
                            f"{_STAGE}/test_driver.py::test_second",
                        },
                    )
            finally:
                (root / "exit").touch()
                for process in processes:
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                for log in logs:
                    log.seek(0)
                    output = log.read()
                    log.close()
                    if output:
                        print(output, file=sys.stderr)


if __name__ == "__main__":
    unittest.main()
