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
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cbts.coverage.collection.pystart import PyStartTracker


def process_role(argv: list[str], *, outer_pytest: bool = False) -> str:
    """Identify only MGMN service ranks and the outer pytest coordinator."""
    world = int(os.environ.get("CBTS_MPI_WORLD_SIZE", "0"))
    nodes = int(os.environ.get("CBTS_MPI_NODE_COUNT", "0"))
    if world <= 1 or nodes <= 1:
        return ""
    topology = f"world={world},nodes={nodes}"
    modules = {"tensorrt_llm.llmapi.mgmn_leader_node", "tensorrt_llm.llmapi.mgmn_worker_node"}
    if modules.intersection(argv) and "--action" not in argv:
        rank = os.environ.get("SLURM_PROCID", os.environ.get("OMPI_COMM_WORLD_RANK", ""))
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

    def __init__(self, tracker: PyStartTracker, marker: str, role: str) -> None:
        self.tracker = tracker
        self.role = role
        self.directory = Path(tracker.data_dir) / f".cbtscov.{tracker.stage}.ranks"
        self.request = self.directory / "request.json"
        self.world = int(os.environ["CBTS_MPI_WORLD_SIZE"])
        self.rank = (
            int(role.split(",", 1)[0].split("=", 1)[1]) if role.startswith("mpi-rank=") else None
        )
        self.last_token = ""
        self.marker = Path(marker)

    def synchronize(self, nodeid: str, phase: str) -> bool:
        """Wait for every service rank; failures invalidate coverage, never the test."""
        token = uuid.uuid4().hex
        try:
            if phase == "start":
                self.marker.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.marker.with_name(f"{self.marker.name}.{token}.tmp")
                temporary.write_text(nodeid, encoding="utf-8")
                temporary.replace(self.marker)
            if phase == "flush":
                self.tracker.note_rank_flush(nodeid, token)
            _write_json(self.request, {"token": token, "test": nodeid, "phase": phase})
            deadline = time.monotonic() + float(os.environ.get("CBTS_RANK_TIMEOUT_SECONDS", "120"))
            pending = set(range(self.world))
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
                self.tracker.note_rank_flush(nodeid, token)
                path = self.tracker.save()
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


def rank_completeness(connection: sqlite3.Connection) -> list[dict]:
    """Require each expected rank's final flush proof in the merged database."""
    cases: dict[tuple[str, str], dict] = {}
    proofs: dict[tuple[str, str, str], set[int]] = {}
    requested: dict[tuple[str, str], set[str]] = {}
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
            requested.setdefault(case, set()).add(record["token"])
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
    result = []
    for case, item in sorted(cases.items()):
        tokens = requested.get(case, set())
        missing = set()
        for token in tokens:
            missing.update(set(range(item["world"])) - proofs.get((*case, token), set()))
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
            and len(item["hosts"]) == item["nodes"]
        )
        result.append(item)
    return result
