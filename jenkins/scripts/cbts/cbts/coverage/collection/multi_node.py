# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared-workspace synchronization and diagnostics for MGMN coverage collection.

No MPI calls are made here: startup runs before MPI initialization. Rank identity
is carried in process UIDs so the existing compact reducer preserves it without
changing the database schema or the coverage selector.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cbts.coverage.collection.pystart import PyStartTracker


def is_disagg_functional_stage(stage: str) -> bool:
    """Identify stages that use the EFA role-local rank protocol."""
    return "-Disagg-PerfSanity-FUNCTIONAL-ONLY-" in stage


def _slurm_topology(stage: str) -> tuple[int, int]:
    # Each EFA role has its own Slurm step. The launcher exports the full
    # topology separately, including to coordinators that clear the Slurm env.
    if is_disagg_functional_stage(stage):
        world, nodes = os.environ.get("totalGpus", "0"), os.environ.get("totalNodes", "0")
    else:
        world = os.environ.get("SLURM_NTASKS")
        nodes = os.environ.get("SLURM_JOB_NUM_NODES")
        if world is None or nodes is None:
            # The launcher removes SLURM_* from the outer pytest process.
            world, _, nodes = os.environ.get("CBTS_SLURM_TOPOLOGY", "").partition(":")
    try:
        return int(world), int(nodes)
    except ValueError:
        return 0, 0


def process_role(argv: list[str], *, outer_pytest: bool = False) -> str:
    """Identify only MGMN service ranks and the outer pytest coordinator."""
    stage = os.environ.get("CBTS_STAGE", "")
    world, nodes = _slurm_topology(stage)
    if world <= 1 or nodes <= 1:
        return ""
    topology = f"world={world},nodes={nodes}"
    modules = {"tensorrt_llm.llmapi.mgmn_leader_node", "tensorrt_llm.llmapi.mgmn_worker_node"}
    if modules.intersection(argv) and "--action" not in argv:
        rank = os.environ.get("SLURM_PROCID", os.environ.get("OMPI_COMM_WORLD_RANK", ""))
        if is_disagg_functional_stage(stage):
            rank = {"CTX_0": "0", "GEN_0": "1"}.get(os.environ.get("DISAGG_SERVING_TYPE"), "")
        if rank.isdecimal() and 0 <= int(rank) < world:
            return f"mpi-rank={int(rank)},{topology}"
    if outer_pytest:
        return f"mpi-coordinator,{topology}"
    return ""


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    temporary.replace(path)


class RankSynchronization:
    """Exchange per-test start/flush acknowledgments over the shared Slurm workspace."""

    def __init__(self, tracker: PyStartTracker, role: str) -> None:
        self.tracker = tracker
        self.role = role
        data_dir = Path(tracker.data_dir)
        self.directory = data_dir / f".cbtscov.{tracker.stage}.ranks"
        self.marker = data_dir / "cbts_current_test.txt"
        self.scope = ""
        world, _ = _slurm_topology(tracker.stage)
        self.expected_ranks = list(range(world))
        if is_disagg_functional_stage(tracker.stage):
            self.scope = os.environ["DISAGG_SERVING_TYPE"]
            self.directory /= self.scope
            self.marker = self.marker.with_name(f"{self.marker.name}.{self.scope}")
            self.expected_ranks = {"CTX_0": [0], "GEN_0": [1]}.get(self.scope, [])
        self.request = self.directory / "request.json"
        self.rank = (
            int(role.split(",", 1)[0].split("=", 1)[1]) if role.startswith("mpi-rank=") else None
        )
        self.last_token = ""

    def synchronize(self, nodeid: str, phase: str) -> bool:
        """Wait for every service rank; failures invalidate coverage, never the test."""
        started = time.monotonic()
        token = uuid.uuid4().hex
        try:
            if phase == "start":
                self.marker.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.marker.with_name(f"{self.marker.name}.{token}.tmp")
                temporary.write_text(nodeid, encoding="utf-8")
                temporary.replace(self.marker)
            if phase == "flush":
                self.tracker.note_rank_flush(
                    nodeid, token, expected_ranks=self.expected_ranks, scope=self.scope
                )
            _write_json(self.request, {"token": token, "test": nodeid, "phase": phase})
            deadline = time.monotonic() + float(os.environ.get("CBTS_RANK_TIMEOUT_SECONDS", "120"))
            pending = set(self.expected_ranks)
            while pending:
                for rank in tuple(pending):
                    receipt = self.directory / f"{token}.rank{rank}.json"
                    try:
                        data = json.loads(receipt.read_text(encoding="utf-8"))
                    except FileNotFoundError:
                        continue
                    if data.get("test") == nodeid and data.get("ok") is True:
                        pending.remove(rank)
                    elif data.get("test") == nodeid:
                        print(f"[cbts] rank {rank} could not {phase}: {data}", file=sys.stderr)
                        return False
                if pending and time.monotonic() >= deadline:
                    print(
                        f"[cbts] {phase} missing ranks {sorted(pending)} for {nodeid}",
                        file=sys.stderr,
                    )
                    return False
                if pending:
                    time.sleep(0.1)
            return True
        except (OSError, ValueError, sqlite3.Error) as exc:
            print(f"[cbts] rank synchronization failed: {exc}", file=sys.stderr)
            return False
        finally:
            print(
                f"[cbts] rank-sync stage={self.tracker.stage} scope={self.scope or 'aggregated'} "
                f"phase={phase} seconds={time.monotonic() - started:.3f} test={nodeid}",
                file=sys.stderr,
            )

    def poll(self) -> None:
        """Run in each rank's context-poller thread; acknowledge only published saves."""
        if self.rank is None or not self.tracker.active:
            return
        try:
            request = json.loads(self.request.read_text(encoding="utf-8"))
            token, nodeid, phase = request["token"], request["test"], request["phase"]
            if token == self.last_token:
                return
            # The normal marker must agree, otherwise this is an old request
            # from the preceding test or an interrupted coordinator.
            if self.marker.read_text(encoding="utf-8").strip() != nodeid:
                return
            if phase == "start":
                os.environ["CBTS_TEST_ID"] = nodeid
                self.tracker.switch_test_context(nodeid)
                path, ok = None, True
            elif phase == "flush":
                self.tracker.switch_test_context("")
                os.environ.pop("CBTS_TEST_ID", None)
                self.tracker.note_rank_flush(nodeid, token, scope=self.scope)
                path = self.tracker.save(final=False)
                ok = path is not None and self.tracker.has_touches(nodeid)
            else:
                return
            _write_json(
                self.directory / f"{token}.rank{self.rank}.json",
                {"test": nodeid, "ok": ok, "database": path, "process": self.tracker.process_uid},
            )
            self.last_token = token
        except FileNotFoundError:
            # Ranks can reach the poller before pytest publishes its first test.
            return
        except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
            print(f"[cbts] rank {self.rank} coverage acknowledgment failed: {exc}", file=sys.stderr)


_ROLE_RE = re.compile(r"/(mpi-rank=(\d+)|mpi-coordinator),world=(\d+),nodes=(\d+)/(.+)\.X")


def functional_topology(stage: str) -> tuple[int, int] | None:
    """Return the expected topology for the twelve functional multi-node shards."""
    if re.fullmatch(r"GB200-8_GPUs-2_Nodes-PyTorch-(?:[1-2]|Post-Merge-[1-3])", stage):
        return 8, 2
    match = re.fullmatch(
        r"GB300-(8_GPUs-2_Nodes|16_GPUs-4_Nodes)-PyTorch-SingleNvlinkDomain-Post-Merge-[1-3]",
        stage,
    )
    if match:
        return (16, 4) if match[1].startswith("16_") else (8, 2)
    if stage == "DGX_B300-2_GPUs-2_Nodes-PyTorch-Disagg-PerfSanity-FUNCTIONAL-ONLY-1":
        return 2, 2
    return None


def junit_multi_node_cases(paths: Iterable[str]) -> set[tuple[str, str]]:
    """Recover expected cases independently of coverage, including wholly lost archives."""
    cases = set()
    for path in paths:
        for case in ET.parse(path).iter("testcase"):
            stage, separator, classname = case.get("classname", "").partition(".")
            if not separator or functional_topology(stage) is None:
                continue
            parts = classname.split(".")
            split = next((i for i, part in enumerate(parts) if part.startswith("Test")), len(parts))
            module = "/".join(parts[:split]) + ".py"
            test = "::".join([module, *parts[split:], case.attrib["name"]])
            cases.add((stage, test))
    return cases


def rank_completeness(
    connection: sqlite3.Connection, expected_cases: Iterable[tuple[str, str]] = ()
) -> list[dict]:
    """Require each expected rank's final flush proof in the merged database."""
    cases: dict[tuple[str, str], dict] = {}
    proofs: dict[tuple[str, str, str], set[int]] = {}
    requested: dict[tuple[str, str], dict[str, set[int]]] = {}
    scopes: dict[tuple[str, str], set[str]] = {}
    for process, value in connection.execute(
        "SELECT process, value FROM process_diagnostic_rows WHERE key GLOB 'multi_node_flush:*'"
    ):
        record = json.loads(value)
        match = _ROLE_RE.search(process)
        if match is None:
            continue
        role, rank, world, nodes, host = match.groups()
        case = (record["stage"], record["test"])
        item = cases.setdefault(
            case,
            {
                "stage": case[0],
                "test": case[1],
                "world": int(world),
                "nodes": int(nodes),
                "ranks": set(),
                "hosts": set(),
                "coordinator": False,
            },
        )
        if role == "mpi-coordinator":
            requested.setdefault(case, {})[record["token"]] = set(
                record.get("expected_ranks", range(int(world)))
            )
            if record.get("scope") and record["touched"]:
                scopes.setdefault(case, set()).add(record["scope"])
            item["coordinator"] |= record["touched"]
        elif record["touched"]:
            item["ranks"].add(int(rank))
            item["hosts"].add(host)
            proofs.setdefault((*case, record["token"]), set()).add(int(rank))
    outcomes = {
        (stage, test.removeprefix(f"{stage}/")): (outcome, tainted)
        for test, stage, outcome, tainted in connection.execute(
            "SELECT test, stage, outcome, tainted FROM test_case_meta"
        )
    }
    seen_stages = {stage for stage, _test in cases}
    observed = {(stage, test) for stage, test in outcomes if stage in seen_stages and test}
    for stage, test in set(expected_cases) | observed:
        topology = functional_topology(stage)
        if topology is not None:
            cases.setdefault(
                (stage, test),
                dict(
                    stage=stage,
                    test=test,
                    world=topology[0],
                    nodes=topology[1],
                    ranks=set(),
                    hosts=set(),
                    coordinator=False,
                ),
            )
    result = []
    for case, item in sorted(cases.items()):
        tokens = requested.get(case, {})
        missing = set()
        for token, expected in tokens.items():
            missing.update(expected - proofs.get((*case, token), set()))
        missing_scopes = []
        if is_disagg_functional_stage(item["stage"]):
            missing_scopes = sorted(
                {"CTX_0", "GEN_0", "DISAGG_SERVER", "BENCHMARK"} - scopes.get(case, set())
            )
            item["missing_roles"] = missing_scopes
        item["flush_requested"] = bool(tokens)
        item["missing_flush_ranks"] = sorted(missing)
        item["missing_ranks"] = sorted(set(range(item["world"])) - item["ranks"])
        item["ranks"], item["hosts"] = sorted(item["ranks"]), sorted(item["hosts"])
        item["outcome"], item["tainted"] = outcomes.get(case, (None, True))
        item["complete"] = (
            item["outcome"] == "passed"
            and not item["tainted"]
            and item["coordinator"]
            and item["flush_requested"]
            and not item["missing_flush_ranks"]
            and not item["missing_ranks"]
            and not missing_scopes
            and len(item["hosts"]) == item["nodes"]
        )
        result.append(item)
    return result
