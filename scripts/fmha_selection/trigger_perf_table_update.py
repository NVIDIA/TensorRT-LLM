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

"""Dispatch a coding agent to synchronize FMHA Schema v2 perf tables after backend changes.

Supports one-shot git-range triggers (``--base .. --head``) and local branch watch mode
(``--watch``) that polls ``git fetch <remote> <branch>`` with zero GitHub repo Secrets.
Runners: ``dry-run``, ``devin-cli``, ``claude-cli``, ``codex-cli``, ``devin-api``,
``github-issue``, and ``command``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

if __package__:
    from .detect_fmha_changes import build_benchmark_plan, detect_changes, format_manifest_markdown
    from .extract_fmha_catalog import PERF_TABLES_REL_DIR, extract_fmha_catalog, find_repo_root
else:
    from detect_fmha_changes import build_benchmark_plan, detect_changes, format_manifest_markdown
    from extract_fmha_catalog import PERF_TABLES_REL_DIR, extract_fmha_catalog, find_repo_root

DEVIN_API_DEFAULT_URL = "https://api.devin.ai/v1/sessions"
VALID_RUNNERS: tuple[str, ...] = (
    "dry-run",
    "devin-cli",
    "claude-cli",
    "codex-cli",
    "devin-api",
    "github-issue",
    "command",
)


def compute_dedup_key(manifest: dict[str, Any]) -> str:
    canonical = {
        "head_ref": manifest.get("head_ref"),
        "affected_backends": [
            (b["table_backend"], b["classifications"], b["action"])
            for b in manifest.get("affected_backends", [])
        ],
        "source_files": sorted({s["file"] for s in manifest.get("changed_sources", [])}),
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_agent_prompt(
    manifest: dict[str, Any],
    *,
    manifest_path: Path,
    benchmark_plan_path: Path,
    repo_url: str | None = None,
    source_ref: str | None = None,
) -> str:
    changed = sorted({b["table_backend"] for b in manifest["affected_backends"]})
    removed = sorted(
        {
            b["table_backend"]
            for b in manifest["affected_backends"]
            if b["action"] == "remove_perf_table"
        }
    )
    only_arg = ",".join(changed)
    remove_arg = f" --remove-backends {','.join(removed)}" if removed else ""
    results_ref = benchmark_plan_path.parent / "benchmark_results.json"

    lines = [
        "Invoke `.devin/skills/fmha-perf-table-updater/SKILL.md` to incrementally sync",
        f"`{PERF_TABLES_REL_DIR.as_posix()}/sm<N>/<backend>.json` for the FMHA updates below.",
        "",
    ]
    if repo_url:
        lines.append(f"- Repository: {repo_url}")
    if source_ref:
        lines.append(f"- Triggering ref: {source_ref}")
    lines.extend(
        [
            f"- Change manifest: `{manifest_path}`",
            f"- Benchmark plan: `{benchmark_plan_path}`",
            f"- Affected backends (STRICT ALLOWLIST): `{only_arg}`",
            "",
            format_manifest_markdown(manifest).strip(),
            "",
            "### Steps",
            "",
            "1. Review the changed FMHA backend diffs. Do NOT modify unrelated perf tables.",
        ]
    )
    if manifest["needs_benchmark"]:
        lines.extend(
            [
                "2. Run targeted GPU microbenchmarks (local GPU or via Slurm skills):",
                "   ```bash",
                "   python3 scripts/fmha_selection/benchmark_fmha_candidates.py \\",
                f"     --plan {benchmark_plan_path} --output {results_ref}",
                "   ```",
                "3. Incrementally merge ONLY affected backends with hysteresis gating:",
                "   ```bash",
                "   python3 scripts/fmha_selection/perf_tables.py update \\",
                f"     --results {results_ref} --only-backends {only_arg}{remove_arg} \\",
                "     --min-rel-delta 0.03 --min-sigma 2.0",
                "   ```",
            ]
        )
    else:
        lines.append(
            "2. No GPU re-benchmark needed (capability/compile_cost/removal change). "
            + (
                f"Remove stale tables for `{', '.join(removed)}`."
                if removed
                else "Verify selection tests."
            )
        )

    lines.extend(
        [
            "4. Validate Schema v2 perf tables and run CPU-only tests:",
            "   ```bash",
            "   python3 scripts/fmha_selection/perf_tables.py validate --check-catalog",
            "   CUDA_VISIBLE_DEVICES='' pytest -m cpu_only \\",
            "     tests/unittest/_torch/attention/test_fmha_selection.py \\",
            "     tests/unittest/_torch/attention/test_fmha_selection_tooling.py",
            "   ```",
            f"5. Open a DCO-signed PR (`git commit -s`) titled "
            f"`[None][perf] Sync FMHA selection perf tables for {only_arg}` including the winner-flip summary.",
        ]
    )
    return "\n".join(lines) + "\n"


def dispatch_devin_api(
    prompt: str,
    *,
    api_key: str,
    api_url: str = DEVIN_API_DEFAULT_URL,
    title: str = "FMHA Kernel Selection Perf-Table Sync",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    body = {
        "prompt": prompt,
        "title": title,
        "idempotent": True,
        "tags": tags or ["fmha-selection-sync"],
    }
    req = urllib.request.Request(
        api_url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {"status": resp.status}
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Devin API HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}"
        ) from exc


def dispatch_github_issue(
    repo_root: Path,
    *,
    title: str,
    prompt: str,
    dedup_key: str,
    mention: str | None = None,
) -> dict[str, Any]:
    marker = f"<!-- fmha-selection-sync:{dedup_key} -->"
    search = subprocess.run(
        [
            "gh",
            "issue",
            "list",
            "--state",
            "open",
            "--search",
            f"fmha-selection-sync:{dedup_key} in:body",
            "--json",
            "number,url",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if search.returncode == 0 and search.stdout.strip():
        existing = json.loads(search.stdout)
        if existing:
            return {"status": "deduplicated_existing_issue", "issue": existing[0]}

    prefix = (
        f"{marker}\n{mention} please run the automated FMHA selection sync below.\n\n"
        if mention
        else f"{marker}\n"
    )
    base_cmd = ["gh", "issue", "create", "--title", title, "--body", prefix + prompt]
    proc = subprocess.run(
        [*base_cmd, "--label", "fmha-selection-sync"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 and "label" in proc.stderr.lower():
        proc = subprocess.run(base_cmd, cwd=repo_root, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gh issue create failed: {proc.stderr.strip()}")
    return {"status": "created_issue", "url": proc.stdout.strip()}


def build_runner_command(
    runner: str,
    *,
    prompt: str,
    prompt_path: Path,
    agent_cmd: str | None = None,
) -> list[str]:
    if runner == "command":
        if not agent_cmd:
            raise RuntimeError("--agent-cmd is required when --runner=command.")
        return shlex.split(agent_cmd)
    if runner == "devin-cli":
        return ["devin", "--permission-mode", "autonomous", "--prompt-file", str(prompt_path), "-p"]
    if runner == "claude-cli":
        return ["claude", "-p", prompt]
    if runner == "codex-cli":
        return ["codex", "exec", prompt]
    raise ValueError(f"Runner {runner!r} does not execute a local CLI command.")


def dispatch_agent(
    runner: str,
    *,
    repo_root: Path,
    prompt: str,
    manifest: dict[str, Any],
    manifest_path: Path,
    benchmark_plan_path: Path,
    prompt_path: Path,
    dedup_key: str,
    agent_cmd: str | None = None,
    devin_api_url: str = DEVIN_API_DEFAULT_URL,
    github_mention: str | None = None,
) -> dict[str, Any]:
    changed = ",".join(sorted({b["table_backend"] for b in manifest["affected_backends"]}))
    title = f"[FMHA Sync] Update selection perf tables for {changed}"

    if runner == "dry-run":
        return {
            "runner": runner,
            "status": "dry_run",
            "dedup_key": dedup_key,
            "prompt_path": str(prompt_path),
        }

    if runner == "devin-api":
        api_key = os.environ.get("DEVIN_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("DEVIN_API_KEY is required for --runner devin-api.")
        resp = dispatch_devin_api(
            prompt,
            api_key=api_key,
            api_url=devin_api_url,
            title=title,
            tags=["fmha-selection-sync", f"dedup:{dedup_key}"],
        )
        return {"runner": runner, "status": "dispatched", "dedup_key": dedup_key, "response": resp}

    if runner == "github-issue":
        return {
            "runner": runner,
            "dedup_key": dedup_key,
            **dispatch_github_issue(
                repo_root, title=title, prompt=prompt, dedup_key=dedup_key, mention=github_mention
            ),
        }

    env = {
        **os.environ,
        "FMHA_MANIFEST_PATH": str(manifest_path),
        "FMHA_PLAN_PATH": str(benchmark_plan_path),
        "FMHA_PROMPT_PATH": str(prompt_path),
        "FMHA_DEDUP_KEY": dedup_key,
        "FMHA_AFFECTED_BACKENDS": changed,
    }
    cmd = build_runner_command(runner, prompt=prompt, prompt_path=prompt_path, agent_cmd=agent_cmd)
    proc = subprocess.run(cmd, cwd=repo_root, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Agent runner '{runner}' exited with status {proc.returncode}.")
    return {"runner": runner, "status": "completed", "dedup_key": dedup_key}


def _load_state(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {"last_seen_sha": None, "dispatched_keys": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {
            "last_seen_sha": data.get("last_seen_sha"),
            "dispatched_keys": list(data.get("dispatched_keys", [])),
        }
    except Exception:
        return {"last_seen_sha": None, "dispatched_keys": []}


def _save_state(path: Path | None, state: dict[str, Any]) -> None:
    if path is None:
        return
    payload = {
        "last_seen_sha": state.get("last_seen_sha"),
        "dispatched_keys": list(state.get("dispatched_keys", []))[-200:],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _run_git(repo_root: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=repo_root, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def run_once(
    repo_root: Path,
    *,
    base_ref: str,
    head_ref: str,
    runner: str,
    work_dir: Path,
    state_file: Path | None = None,
    perf_tables_dir: Path | None = None,
    sm_versions: list[int] | None = None,
    agent_cmd: str | None = None,
    devin_api_url: str = DEVIN_API_DEFAULT_URL,
    github_mention: str | None = None,
    repo_url: str | None = None,
    source_ref: str | None = None,
    force: bool = False,
) -> tuple[int, dict[str, Any] | None]:
    manifest = detect_changes(
        repo_root,
        base_ref=base_ref,
        head_ref=head_ref,
        perf_tables_dir=perf_tables_dir,
        sm_versions=sm_versions,
    )
    if not manifest["needs_update"]:
        sys.stdout.write("[OK] No FMHA backend updates requiring perf-table sync detected.\n")
        return 0, None

    dedup_key = compute_dedup_key(manifest)
    state = _load_state(state_file)
    if not force and dedup_key in state["dispatched_keys"]:
        sys.stdout.write(f"[SKIP] FMHA update {dedup_key} already dispatched.\n")
        return 0, None

    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "change_manifest.json"
    plan_path = work_dir / "benchmark_plan.json"
    prompt_path = work_dir / "agent_prompt.md"

    tables_dir = perf_tables_dir or (repo_root / PERF_TABLES_REL_DIR)
    plan = build_benchmark_plan(
        manifest, tables_dir, extract_fmha_catalog(repo_root), sm_versions=sm_versions
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    prompt = build_agent_prompt(
        manifest,
        manifest_path=manifest_path,
        benchmark_plan_path=plan_path,
        repo_url=repo_url,
        source_ref=source_ref,
    )
    prompt_path.write_text(prompt, encoding="utf-8")

    result = dispatch_agent(
        runner,
        repo_root=repo_root,
        prompt=prompt,
        manifest=manifest,
        manifest_path=manifest_path,
        benchmark_plan_path=plan_path,
        prompt_path=prompt_path,
        dedup_key=dedup_key,
        agent_cmd=agent_cmd,
        devin_api_url=devin_api_url,
        github_mention=github_mention,
    )
    if runner != "dry-run":
        if dedup_key not in state["dispatched_keys"]:
            state["dispatched_keys"].append(dedup_key)
        _save_state(state_file, state)

    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return (2 if runner == "dry-run" else 0), result


def watch_poll_once(
    repo_root: Path,
    *,
    remote: str,
    branch: str,
    runner: str,
    work_dir: Path,
    state_file: Path,
    perf_tables_dir: Path | None = None,
    sm_versions: list[int] | None = None,
    agent_cmd: str | None = None,
    devin_api_url: str = DEVIN_API_DEFAULT_URL,
    github_mention: str | None = None,
    repo_url: str | None = None,
    sync_checkout: bool = False,
    initial_base: str | None = None,
    force: bool = False,
) -> str:
    """Fetch ``<remote>/<branch>``, detect new FMHA updates, and dispatch locally."""
    _run_git(repo_root, ["fetch", "--quiet", remote, branch])
    tip_sha = _run_git(repo_root, ["rev-parse", f"{remote}/{branch}"])
    state = _load_state(state_file)
    last_sha = state.get("last_seen_sha") or initial_base

    if last_sha is None:
        state["last_seen_sha"] = tip_sha
        _save_state(state_file, state)
        sys.stdout.write(f"[WATCH] Initialized baseline at {remote}/{branch} ({tip_sha[:12]}).\n")
        return "initialized"

    if last_sha == tip_sha:
        return "up_to_date"

    if sync_checkout:
        _run_git(repo_root, ["checkout", "--detach", tip_sha])

    rc, result = run_once(
        repo_root,
        base_ref=last_sha,
        head_ref=tip_sha,
        runner=runner,
        work_dir=work_dir,
        state_file=state_file,
        perf_tables_dir=perf_tables_dir,
        sm_versions=sm_versions,
        agent_cmd=agent_cmd,
        devin_api_url=devin_api_url,
        github_mention=github_mention,
        repo_url=repo_url,
        source_ref=f"{remote}/{branch}@{tip_sha[:12]}",
        force=force,
    )
    state = _load_state(state_file)
    state["last_seen_sha"] = tip_sha
    _save_state(state_file, state)
    return "dispatched" if result is not None and rc in (0, 2) else "advanced_no_change"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Detect FMHA backend changes and trigger an updater agent (one-shot or --watch)."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--base", type=str, default=None, help="Git base ref/SHA (required unless --watch)."
    )
    parser.add_argument("--head", type=str, default="HEAD", help="Git head ref/SHA.")
    parser.add_argument(
        "--watch", action="store_true", help="Continuously poll git remote for new commits."
    )
    parser.add_argument(
        "--once", action="store_true", help="With --watch, execute a single poll pass and exit."
    )
    parser.add_argument(
        "--remote", type=str, default="origin", help="Git remote to fetch in --watch mode."
    )
    parser.add_argument(
        "--branch", type=str, default="main", help="Git branch to watch in --watch mode."
    )
    parser.add_argument(
        "--interval", type=int, default=300, help="Polling interval in seconds for --watch."
    )
    parser.add_argument(
        "--sync-checkout",
        action="store_true",
        help="In --watch mode, detach-checkout the fetched tip in --repo-root before launching the agent.",
    )
    parser.add_argument("--perf-tables-dir", type=Path, default=None)
    parser.add_argument("--sm-versions", type=str, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--runner", choices=VALID_RUNNERS, default="dry-run")
    parser.add_argument("--agent-cmd", type=str, default=None)
    parser.add_argument("--devin-api-url", type=str, default=DEVIN_API_DEFAULT_URL)
    parser.add_argument("--github-mention", type=str, default="@devin")
    parser.add_argument("--repo-url", type=str, default=None)
    parser.add_argument("--source-ref", type=str, default=None)
    parser.add_argument("--state-file", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    work_dir = args.work_dir or (repo_root / ".fmha_sync_artifacts")
    sm_list = (
        [
            int(t.strip().lower().removeprefix("sm"))
            for t in args.sm_versions.split(",")
            if t.strip()
        ]
        if args.sm_versions
        else None
    )

    if args.watch:
        state_file = args.state_file or (work_dir / "watch_state.json")
        try:
            while True:
                try:
                    watch_poll_once(
                        repo_root,
                        remote=args.remote,
                        branch=args.branch,
                        runner=args.runner,
                        work_dir=work_dir,
                        state_file=state_file,
                        perf_tables_dir=args.perf_tables_dir,
                        sm_versions=sm_list,
                        agent_cmd=args.agent_cmd,
                        devin_api_url=args.devin_api_url,
                        github_mention=args.github_mention,
                        repo_url=args.repo_url,
                        sync_checkout=args.sync_checkout,
                        initial_base=args.base,
                        force=args.force,
                    )
                except Exception as exc:
                    sys.stderr.write(f"[WATCH][ERROR] {exc}\n")
                    if args.once:
                        return 1
                if args.once:
                    return 0
                time.sleep(max(1, args.interval))
        except KeyboardInterrupt:
            return 0

    if not args.base:
        parser.error("--base is required unless --watch is specified.")

    rc, _ = run_once(
        repo_root,
        base_ref=args.base,
        head_ref=args.head,
        runner=args.runner,
        work_dir=work_dir,
        state_file=args.state_file,
        perf_tables_dir=args.perf_tables_dir,
        sm_versions=sm_list,
        agent_cmd=args.agent_cmd,
        devin_api_url=args.devin_api_url,
        github_mention=args.github_mention,
        repo_url=args.repo_url,
        source_ref=args.source_ref,
        force=args.force,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
