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
"""Lightweight fail-open pytest plugin that appends L3 phase/test timestamps to JSONL."""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any


def _report_ms(report: Any, attr: str, fallback_ms: int) -> int:
    raw = getattr(report, attr, None)
    if (
        isinstance(raw, (int, float))
        and not isinstance(raw, bool)
        and math.isfinite(raw)
        and raw > 0
    ):
        return int(raw * 1000)
    return fallback_ms


class PhaseTimelinePlugin:
    """Append pytest collection and per-test setup/call/teardown UTC ms timestamps."""

    def __init__(self, timeline_path: str) -> None:
        self.timeline_path = os.path.abspath(timeline_path)
        self._collect_start_ms: int | None = None
        self._active: dict[str, dict[str, Any]] = {}
        self._attempts: dict[str, int] = {}
        self._rerun_flushed: set[str] = set()

    def _enabled(self) -> bool:
        return os.environ.get("SLURM_PROCID", "0") == "0"

    def _append(self, record: dict[str, Any]) -> None:
        if not self._enabled():
            return
        try:
            os.makedirs(os.path.dirname(self.timeline_path), exist_ok=True)
            with open(self.timeline_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        except (OSError, TypeError, ValueError):
            pass

    def _start(self, nodeid: str, now_ms: int) -> dict[str, Any]:
        attempt = self._attempts.get(nodeid, 0) + 1
        self._attempts[nodeid] = attempt
        entry = {
            "attempt": attempt,
            "setup_start_ms": now_ms,
            "call_start_ms": None,
            "teardown_start_ms": None,
            "outcome": "unknown",
        }
        self._active[nodeid] = entry
        return entry

    def _emit_test(self, nodeid: str, entry: dict[str, Any], end_ms: int, outcome: str) -> None:
        self._append(
            {
                "v": 1,
                "layer": "L3",
                "kind": "test",
                "nodeid": nodeid,
                "attempt": entry["attempt"],
                "outcome": outcome,
                "setup_start_ms": entry["setup_start_ms"],
                "call_start_ms": entry["call_start_ms"],
                "teardown_start_ms": entry["teardown_start_ms"],
                "end_ms": end_ms,
            }
        )

    def pytest_configure(self, config: Any) -> None:
        self._collect_start_ms = int(time.time() * 1000)

    def pytest_collection_finish(self, session: Any) -> None:
        if self._collect_start_ms is None:
            return
        items = getattr(session, "items", None) or []
        self._append(
            {
                "v": 1,
                "layer": "L3",
                "kind": "phase",
                "phase_id": "pytest_collect",
                "start_ms": self._collect_start_ms,
                "end_ms": int(time.time() * 1000),
                "meta": {"selected": len(items)},
            }
        )

    def pytest_runtest_logstart(self, nodeid: str, location: Any) -> None:
        if self._enabled():
            self._rerun_flushed.discard(nodeid)
            self._start(nodeid, int(time.time() * 1000))

    def pytest_runtest_logreport(self, report: Any) -> None:
        if not self._enabled():
            return
        if (
            report.when == "teardown"
            and report.nodeid not in self._active
            and report.nodeid in self._rerun_flushed
        ):
            self._rerun_flushed.discard(report.nodeid)
            return
        now_ms = int(time.time() * 1000)
        start_ms = _report_ms(report, "start", now_ms)
        stop_ms = _report_ms(report, "stop", now_ms)
        entry = self._active.get(report.nodeid) or self._start(report.nodeid, start_ms)
        outcome = getattr(report, "outcome", "unknown")
        if report.when == "setup":
            entry["setup_start_ms"] = start_ms
            if outcome == "passed":
                entry["call_start_ms"] = stop_ms
            elif outcome == "rerun":
                entry["teardown_start_ms"] = stop_ms
                self._emit_test(report.nodeid, entry, stop_ms, "rerun")
                self._active.pop(report.nodeid, None)
                self._rerun_flushed.add(report.nodeid)
            else:
                entry["outcome"] = "error" if outcome == "failed" else outcome
                entry["teardown_start_ms"] = stop_ms
        elif report.when == "call":
            entry["call_start_ms"] = start_ms
            entry["teardown_start_ms"] = stop_ms
            if outcome == "rerun":
                self._emit_test(report.nodeid, entry, stop_ms, "rerun")
                self._active.pop(report.nodeid, None)
                self._rerun_flushed.add(report.nodeid)
            else:
                entry["outcome"] = outcome
        elif report.when == "teardown":
            final_outcome = entry["outcome"]
            if outcome == "rerun":
                final_outcome = "rerun"
            elif outcome == "failed" and final_outcome in ("passed", "skipped", "unknown"):
                final_outcome = "error"
            elif final_outcome == "unknown":
                final_outcome = outcome
            self._emit_test(report.nodeid, entry, stop_ms, final_outcome)
            self._active.pop(report.nodeid, None)

    def pytest_sessionfinish(self, session: Any) -> None:
        if not self._active:
            return
        now_ms = int(time.time() * 1000)
        for nodeid, entry in list(self._active.items()):
            self._emit_test(nodeid, entry, now_ms, "interrupted")
        self._active.clear()
