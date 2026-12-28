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
"""Opt-in JSON reporting for performance function guards."""

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

_REPORT_ENV = "PERF_GUARD_REPORT_JSON"
_COMMIT_ENV = "PERF_GUARD_GIT_COMMIT"
_REPO_ROOT = Path(__file__).resolve().parents[5]


def _resolve_git_commit() -> str | None:
    explicit = os.environ.get(_COMMIT_ENV)
    if explicit:
        return explicit.strip() or None
    try:
        proc = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None


class _DailyGuardReporter:
    """Collect per-card outcomes when PERF_GUARD_REPORT_JSON is configured."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self._nodes: dict[str, dict[str, object]] = {}

    @pytest.hookimpl(tryfirst=True)
    def pytest_report_teststatus(self, report: pytest.TestReport) -> tuple[str, str, str] | None:
        if report.when == "perf_guard_start":
            return "", "", ""
        return None

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        identity = getattr(report, "perf_guard_identity", None)
        if identity is None:
            known = self._nodes.get(report.nodeid)
            if known is None:
                return
            identity = (known["card"], known["revision"], known["test"])
        card, revision, rel_path = identity
        entry = self._nodes.setdefault(
            report.nodeid,
            {
                "card": card,
                "revision": revision,
                "test": rel_path,
                "status": "incomplete",
                "duration": 0.0,
                "error": "Test execution did not complete.",
            },
        )
        entry["duration"] = float(entry["duration"]) + float(getattr(report, "duration", 0.0))
        if report.when == "call":
            if report.failed:
                entry["status"] = "failed"
                entry["error"] = str(report.longrepr)[-400:]
            elif report.skipped and entry["status"] in ("incomplete", "pending_teardown", "passed"):
                entry["status"] = "skipped"
            elif report.passed and entry["status"] == "incomplete":
                entry["status"] = "pending_teardown"
                entry["error"] = "Test teardown did not complete."
        else:
            if report.failed:
                entry["status"] = "error"
                entry["error"] = str(report.longrepr)[-400:]
            elif report.skipped and entry["status"] in ("incomplete", "pending_teardown", "passed"):
                entry["status"] = "skipped"
            elif (
                report.when == "teardown"
                and report.passed
                and entry["status"] == "pending_teardown"
            ):
                entry["status"] = "passed"
                entry["error"] = None

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        grouped: dict[tuple[str, int, str], dict[str, object]] = {}
        for nodeid, node in self._nodes.items():
            key = (str(node["card"]), int(node["revision"]), str(node["test"]))
            bucket = grouped.setdefault(
                key,
                {
                    "card": key[0],
                    "revision": key[1],
                    "test": key[2],
                    "passed": 0,
                    "failed": 0,
                    "skipped": 0,
                    "errors": 0,
                    "duration_seconds": 0.0,
                    "failures": [],
                },
            )
            status = str(node["status"])
            if status == "passed":
                bucket["passed"] = int(bucket["passed"]) + 1
            elif status == "failed":
                bucket["failed"] = int(bucket["failed"]) + 1
                bucket["failures"].append({"nodeid": nodeid, "message": node["error"]})
            elif status == "skipped":
                bucket["skipped"] = int(bucket["skipped"]) + 1
            else:
                bucket["errors"] = int(bucket["errors"]) + 1
                bucket["failures"].append({"nodeid": nodeid, "message": node["error"]})
            bucket["duration_seconds"] = round(
                float(bucket["duration_seconds"]) + float(node["duration"]), 4
            )

        cards = []
        for bucket in grouped.values():
            if int(bucket["errors"]) > 0:
                card_status = "execution_error"
            elif int(bucket["failed"]) > 0:
                card_status = "failed"
            elif int(bucket["passed"]) > 0:
                card_status = "passed"
            else:
                card_status = "skipped"
            cards.append({**bucket, "status": card_status})

        payload = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": _resolve_git_commit(),
            "exitstatus": int(exitstatus),
            "python": sys.executable,
            "cards": sorted(cards, key=lambda c: (c["card"], c["revision"], c["test"])),
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=self.output_path.parent, prefix=f".{self.output_path.name}."
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            os.replace(tmp_name, self.output_path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)


def register_reporter(config: pytest.Config) -> None:
    """Register one writer on the controller, including list-driven xdist runs."""
    report_path = os.environ.get(_REPORT_ENV)
    if (
        report_path
        and not hasattr(config, "workerinput")
        and not config.pluginmanager.hasplugin("perf_function_guard_reporter")
    ):
        config.pluginmanager.register(
            _DailyGuardReporter(Path(report_path)), name="perf_function_guard_reporter"
        )
