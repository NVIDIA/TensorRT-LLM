#!/usr/bin/env python3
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

"""Poll a git ref for FMHA backend updates and automatically dispatch the updater agent.

Designed for self-hosted GPU workstations, cron jobs, or Slurm login nodes where
GitHub Actions webhooks are unavailable. Stores the last processed commit SHA in a
JSON state file so each new commit range is checked exactly once.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if __package__:
    from .extract_fmha_catalog import find_repo_root
    from .trigger_perf_table_update import VALID_RUNNERS
    from .trigger_perf_table_update import main as trigger_main
else:
    from extract_fmha_catalog import find_repo_root
    from trigger_perf_table_update import VALID_RUNNERS
    from trigger_perf_table_update import main as trigger_main


def _git_rev_parse(repo_root: Path, ref: str) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", ref],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def poll_once(
    repo_root: Path,
    *,
    ref: str,
    remote: str | None,
    state_file: Path,
    runner: str,
    agent_cmd: str | None = None,
    work_dir: Path | None = None,
    sm_versions: str | None = None,
    repo_url: str | None = None,
) -> dict[str, Any]:
    """Fetch (optional), diff ``last_seen..ref``, and trigger agent dispatch if FMHA changed."""
    if remote:
        subprocess.run(
            ["git", "fetch", "--quiet", remote],
            cwd=repo_root,
            check=True,
        )

    head_sha = _git_rev_parse(repo_root, ref)
    state: dict[str, Any] = {}
    if state_file.is_file():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    last_sha = state.get("last_checked_sha")
    if not last_sha:
        state["last_checked_sha"] = head_sha
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        return {"status": "initialized", "head_sha": head_sha}

    if last_sha == head_sha:
        return {"status": "unchanged", "head_sha": head_sha}

    argv = [
        "--repo-root",
        str(repo_root),
        "--base",
        last_sha,
        "--head",
        head_sha,
        "--runner",
        runner,
        "--state-file",
        str(state_file),
    ]
    if agent_cmd:
        argv.extend(["--agent-cmd", agent_cmd])
    if work_dir:
        argv.extend(["--work-dir", str(work_dir)])
    if sm_versions:
        argv.extend(["--sm-versions", sm_versions])
    if repo_url:
        argv.extend(["--repo-url", repo_url])

    rc = trigger_main(argv)
    # Persist updated cursor after checking the range.
    updated_state = (
        json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    )
    updated_state["last_checked_sha"] = head_sha
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(updated_state, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "triggered" if rc in (0, 2) else "error",
        "base_sha": last_sha,
        "head_sha": head_sha,
        "returncode": rc,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Watch a git branch for FMHA backend updates and trigger agent perf-table sync."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--ref", type=str, default="origin/main", help="Git ref to watch.")
    parser.add_argument(
        "--remote",
        type=str,
        default="origin",
        help="Git remote to fetch before each poll (pass empty string to skip fetch).",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=Path(".fmha_sync_artifacts/watcher_state.json"),
    )
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--runner", choices=VALID_RUNNERS, default="dry-run")
    parser.add_argument("--agent-cmd", type=str, default=None)
    parser.add_argument("--sm-versions", type=str, default=None)
    parser.add_argument("--repo-url", type=str, default=None)
    parser.add_argument("--once", action="store_true", help="Run a single poll and exit.")
    parser.add_argument("--interval-sec", type=float, default=300.0)
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    state_file = args.state_file if args.state_file.is_absolute() else (repo_root / args.state_file)
    remote = args.remote.strip() or None

    while True:
        res = poll_once(
            repo_root,
            ref=args.ref,
            remote=remote,
            state_file=state_file,
            runner=args.runner,
            agent_cmd=args.agent_cmd,
            work_dir=args.work_dir,
            sm_versions=args.sm_versions,
            repo_url=args.repo_url,
        )
        sys.stdout.write(json.dumps(res) + "\n")
        sys.stdout.flush()
        if args.once:
            return 0 if res.get("returncode", 0) in (0, 2) else 1
        time.sleep(max(1.0, args.interval_sec))


if __name__ == "__main__":
    raise SystemExit(main())
