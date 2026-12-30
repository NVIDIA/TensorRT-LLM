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

"""Automatically dispatch a coding agent to update FMHA kernel selection perf tables.

Supports multiple non-interactive execution backends:
- ``dry-run``: render the agent prompt & artifacts without launching an external runner.
- ``devin-api``: start a Devin Cloud session via ``POST /v1/sessions`` (``DEVIN_API_KEY``).
- ``devin-cli``: invoke local ``devin`` CLI in headless mode.
- ``claude-cli``: invoke local ``claude -p`` CLI.
- ``codex-cli``: invoke local ``codex exec`` CLI.
- ``github-issue``: open or update a deduplicated GitHub Issue (``gh issue create``)
  labeled ``fmha-selection-sync`` (optionally tagging ``@devin``).
- ``command``: run a custom shell command with ``FMHA_MANIFEST_PATH``, ``FMHA_PLAN_PATH``,
  and ``FMHA_PROMPT_PATH`` exported in the environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

if __package__:
    from .detect_fmha_changes import build_benchmark_plan, detect_changes, format_manifest_markdown
    from .extract_fmha_catalog import (
        DEFAULT_FINGERPRINTS_REL_PATH,
        PERF_TABLES_REL_DIR,
        extract_fmha_catalog,
        find_repo_root,
    )
else:
    from detect_fmha_changes import build_benchmark_plan, detect_changes, format_manifest_markdown
    from extract_fmha_catalog import (
        DEFAULT_FINGERPRINTS_REL_PATH,
        PERF_TABLES_REL_DIR,
        extract_fmha_catalog,
        find_repo_root,
    )

DEVIN_API_DEFAULT_URL = "https://api.devin.ai/v1/sessions"
VALID_RUNNERS: tuple[str, ...] = (
    "dry-run",
    "devin-api",
    "devin-cli",
    "claude-cli",
    "codex-cli",
    "github-issue",
    "command",
)


def compute_dedup_key(manifest: dict[str, Any]) -> str:
    """Stable hash of ``(head_ref, affected_backends, changed_sources)`` for idempotency."""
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
    benchmark_results_path: Path | None = None,
    repo_url: str | None = None,
    base_branch: str = "main",
    source_pr: str | None = None,
) -> str:
    """Render a self-contained, deterministic prompt for the FMHA perf-table updater agent."""
    changed_tables = sorted({b["table_backend"] for b in manifest["affected_backends"]})
    removed_tables = sorted(
        {
            b["table_backend"]
            for b in manifest["affected_backends"]
            if b["action"] == "remove_perf_table"
        }
    )
    only_backends_arg = ",".join(changed_tables)
    remove_arg = f" --remove-backends {','.join(removed_tables)}" if removed_tables else ""

    lines = [
        "Invoke the `.devin/skills/fmha-perf-table-updater/SKILL.md` skill and incrementally",
        "synchronize TensorRT-LLM's FMHA kernel selection Schema v2 performance tables",
        f"(`{PERF_TABLES_REL_DIR.as_posix()}/sm<N>/<backend>.json`) for the backend updates below.",
        "",
    ]
    if repo_url:
        lines.append(f"- Repository: {repo_url} (base branch: `{base_branch}`)")
    if source_pr:
        lines.append(f"- Triggering PR/ref: {source_pr}")
    lines.extend(
        [
            f"- Change manifest: `{manifest_path}`",
            f"- Targeted GPU benchmark plan: `{benchmark_plan_path}`",
            f"- Affected perf-table backends (STRICT ALLOWLIST): `{only_backends_arg}`",
            f"- Requires GPU re-benchmark: `{manifest['needs_benchmark']}`",
            "",
            format_manifest_markdown(manifest).strip(),
            "",
            "### Required Execution Steps",
            "",
            "1. **Review the changed FMHA backend diffs** listed in the manifest above.",
            "   Do NOT touch perf tables for unaffected backends.",
        ]
    )

    if benchmark_results_path is not None:
        lines.append(
            f"2. **GPU benchmark results are already collected** at `{benchmark_results_path}`. "
            "Inspect latency measurements and merge them."
        )
        results_ref = str(benchmark_results_path)
    elif manifest["needs_benchmark"]:
        results_ref = str(benchmark_plan_path.parent / "benchmark_results.json")
        lines.extend(
            [
                "2. **Run targeted GPU microbenchmarks** for the affected backend(s) only:",
                "   - On a local GPU node:",
                "     ```bash",
                "     python3 scripts/fmha_selection/benchmark_fmha_candidates.py \\",
                f"       --plan {benchmark_plan_path} \\",
                f"       --output {results_ref}",
                "     ```",
                "   - Or on a Slurm GPU cluster:",
                "     ```bash",
                "     python3 scripts/fmha_selection/slurm_benchmark.py \\",
                f"       --plan {benchmark_plan_path} \\",
                f"       --output {results_ref} \\",
                "       --container-image <TRTLLM_IMAGE> \\",
                "       --sm-partition 100=<SM100_PART> --sm-partition 103=<SM103_PART>",
                "     ```",
            ]
        )
    else:
        results_ref = None
        lines.append(
            "2. **No GPU re-benchmark required** (capability/compile_cost/removal change only). "
            "Verify `compile_cost`, `can_support()`, and remove stale perf tables if a backend was deleted."
        )

    step_idx = 3
    if results_ref is not None:
        lines.extend(
            [
                f"{step_idx}. **Incrementally update ONLY the affected perf tables** with hysteresis gating:",
                "   ```bash",
                "   python3 scripts/fmha_selection/update_perf_tables.py \\",
                f"     --results {results_ref} \\",
                f"     --only-backends {only_backends_arg}{remove_arg} \\",
                "     --min-rel-delta 0.03 --min-sigma 2.0",
                "   ```",
            ]
        )
        step_idx += 1
    elif removed_tables:
        lines.append(
            f"{step_idx}. **Remove stale perf tables** for deleted backend(s): "
            f"`{', '.join(removed_tables)}`."
        )
        step_idx += 1

    lines.extend(
        [
            f"{step_idx}. **Refresh source fingerprints** (if tracked):",
            "   ```bash",
            "   python3 scripts/fmha_selection/extract_fmha_catalog.py \\",
            f"     --fingerprints-only --output {DEFAULT_FINGERPRINTS_REL_PATH.as_posix()}",
            "   ```",
            f"{step_idx + 1}. **Validate Schema v2 perf tables & inspect winner flips**:",
            "   ```bash",
            "   python3 scripts/fmha_selection/validate_perf_tables.py --check-catalog",
            "   ```",
            f"{step_idx + 2}. **Run CPU-only FMHA selection & tooling unit tests**:",
            "   ```bash",
            "   CUDA_VISIBLE_DEVICES='' pytest -m cpu_only \\",
            "     tests/unittest/_torch/attention/test_fmha_selection.py \\",
            "     tests/unittest/_torch/attention/test_fmha_selection_tooling.py",
            "   ```",
            f"{step_idx + 3}. **Open a focused PR** titled "
            f"`[None][perf] Sync FMHA selection perf tables for {only_backends_arg}`",
            "   containing the before-vs-after winner-flip table from `update_perf_tables.py`,",
            "   with DCO sign-off (`git commit -s`). Never force-push or modify unrelated files.",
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
    idempotent: bool = True,
) -> dict[str, Any]:
    """Start an automated Devin Cloud session via the Devin v1 Sessions API."""
    body = {
        "prompt": prompt,
        "title": title,
        "idempotent": idempotent,
        "tags": tags or ["fmha-selection-sync", "automated"],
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
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Devin API returned HTTP {exc.code}: {detail}") from exc


def dispatch_github_issue(
    repo_root: Path,
    *,
    title: str,
    prompt: str,
    dedup_key: str,
    mention: str | None = None,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Create or comment on a deduplicated GitHub issue to trigger a GitHub-integrated agent."""
    marker = f"<!-- fmha-selection-sync:{dedup_key} -->"
    body_lines = [marker]
    if mention:
        body_lines.append(f"{mention} please run the automated FMHA selection sync below.")
        body_lines.append("")
    body_lines.append(prompt)
    body = "\n".join(body_lines)

    search_proc = subprocess.run(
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
    if search_proc.returncode == 0 and search_proc.stdout.strip():
        existing = json.loads(search_proc.stdout)
        if existing:
            return {"status": "deduplicated_existing_issue", "issue": existing[0]}

    cmd = ["gh", "issue", "create", "--title", title, "--body", body]
    for lbl in labels or ["fmha-selection-sync"]:
        cmd.extend(["--label", lbl])
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gh issue create failed: {proc.stderr.strip()}")
    return {"status": "created_issue", "url": proc.stdout.strip()}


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
    """Dispatch the selected coding agent runner with the rendered FMHA sync prompt."""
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
            raise RuntimeError(
                "DEVIN_API_KEY environment variable is required for --runner devin-api."
            )
        resp = dispatch_devin_api(
            prompt,
            api_key=api_key,
            api_url=devin_api_url,
            title=title,
            tags=["fmha-selection-sync", f"dedup:{dedup_key}"],
        )
        return {"runner": runner, "status": "dispatched", "dedup_key": dedup_key, "response": resp}

    if runner == "github-issue":
        resp = dispatch_github_issue(
            repo_root,
            title=title,
            prompt=prompt,
            dedup_key=dedup_key,
            mention=github_mention,
        )
        return {"runner": runner, "dedup_key": dedup_key, **resp}

    env = os.environ.copy()
    env["FMHA_MANIFEST_PATH"] = str(manifest_path)
    env["FMHA_PLAN_PATH"] = str(benchmark_plan_path)
    env["FMHA_PROMPT_PATH"] = str(prompt_path)
    env["FMHA_DEDUP_KEY"] = dedup_key
    env["FMHA_AFFECTED_BACKENDS"] = changed

    if runner == "devin-cli":
        cmd = ["devin", "--permission-mode", "dangerous", "-p", prompt]
    elif runner == "claude-cli":
        cmd = ["claude", "-p", prompt]
    elif runner == "codex-cli":
        cmd = ["codex", "exec", prompt]
    elif runner == "command":
        if not agent_cmd:
            raise RuntimeError("--agent-cmd is required when --runner=command.")
        cmd = shlex.split(agent_cmd)
    else:
        raise ValueError(f"Unsupported runner: {runner!r}")

    proc = subprocess.run(cmd, cwd=repo_root, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Agent runner '{runner}' exited with status {proc.returncode}.")
    return {"runner": runner, "status": "completed", "dedup_key": dedup_key, "returncode": 0}


def _load_state(state_file: Path | None) -> dict[str, Any]:
    if state_file is None or not state_file.is_file():
        return {"dispatched_keys": []}
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"dispatched_keys": []}
    except Exception:
        return {"dispatched_keys": []}


def _record_state(state_file: Path | None, dedup_key: str, head_ref: str) -> None:
    if state_file is None:
        return
    state = _load_state(state_file)
    keys = list(state.get("dispatched_keys", []))
    if dedup_key not in keys:
        keys.append(dedup_key)
    state["dispatched_keys"] = keys[-200:]
    state["last_head_ref"] = head_ref
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Detect FMHA backend changes and automatically trigger an agent to update perf tables."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--base", type=str, default=None, help="Git base ref/SHA for diff triage.")
    parser.add_argument(
        "--head", type=str, default="HEAD", help="Git head ref/SHA (default: HEAD)."
    )
    parser.add_argument("--perf-tables-dir", type=Path, default=None)
    parser.add_argument("--fingerprints", type=Path, default=None)
    parser.add_argument("--sm-versions", type=str, default=None)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Directory to store manifest, benchmark_plan, and agent_prompt artifacts.",
    )
    parser.add_argument(
        "--benchmark-results",
        type=Path,
        default=None,
        help="Optional pre-collected benchmark_results.json path to pass to the agent.",
    )
    parser.add_argument("--runner", choices=VALID_RUNNERS, default="dry-run")
    parser.add_argument("--agent-cmd", type=str, default=None)
    parser.add_argument("--devin-api-url", type=str, default=DEVIN_API_DEFAULT_URL)
    parser.add_argument("--github-mention", type=str, default="@devin")
    parser.add_argument("--repo-url", type=str, default=None)
    parser.add_argument("--base-branch", type=str, default="main")
    parser.add_argument("--source-pr", type=str, default=None)
    parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="Optional JSON state file for idempotent deduplication across repeated runs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Dispatch even if this change set was already recorded in --state-file.",
    )
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    sm_list = (
        [
            int(tok.strip().lower().removeprefix("sm"))
            for tok in args.sm_versions.split(",")
            if tok.strip()
        ]
        if args.sm_versions
        else None
    )
    manifest = detect_changes(
        repo_root,
        base_ref=args.base,
        head_ref=args.head,
        perf_tables_dir=args.perf_tables_dir,
        fingerprints_path=args.fingerprints,
        sm_versions=sm_list,
    )
    if not manifest["needs_update"]:
        sys.stdout.write("[OK] No FMHA backend updates requiring perf-table sync detected.\n")
        return 0

    dedup_key = compute_dedup_key(manifest)
    if not args.force and dedup_key in _load_state(args.state_file).get("dispatched_keys", []):
        sys.stdout.write(
            f"[SKIP] FMHA update {dedup_key} was already dispatched (pass --force to override).\n"
        )
        return 0

    work_dir = args.work_dir or (repo_root / ".fmha_sync_artifacts")
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "change_manifest.json"
    plan_path = work_dir / "benchmark_plan.json"
    prompt_path = work_dir / "agent_prompt.md"

    catalog = extract_fmha_catalog(repo_root)
    tables_dir = (
        args.perf_tables_dir
        if args.perf_tables_dir is not None
        else (repo_root / PERF_TABLES_REL_DIR)
    )
    plan = build_benchmark_plan(manifest, tables_dir, catalog, sm_versions=sm_list)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    prompt = build_agent_prompt(
        manifest,
        manifest_path=manifest_path,
        benchmark_plan_path=plan_path,
        benchmark_results_path=args.benchmark_results,
        repo_url=args.repo_url,
        base_branch=args.base_branch,
        source_pr=args.source_pr,
    )
    prompt_path.write_text(prompt, encoding="utf-8")

    result = dispatch_agent(
        args.runner,
        repo_root=repo_root,
        prompt=prompt,
        manifest=manifest,
        manifest_path=manifest_path,
        benchmark_plan_path=plan_path,
        prompt_path=prompt_path,
        dedup_key=dedup_key,
        agent_cmd=args.agent_cmd,
        devin_api_url=args.devin_api_url,
        github_mention=args.github_mention,
    )
    if args.runner != "dry-run":
        _record_state(args.state_file, dedup_key, args.head)

    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 2 if args.runner == "dry-run" else 0


if __name__ == "__main__":
    raise SystemExit(main())
