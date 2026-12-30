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

Supported runners: ``dry-run``, ``devin-api``, ``devin-cli``, ``claude-cli``,
``codex-cli``, ``github-issue``, and ``command``.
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
    from .extract_fmha_catalog import PERF_TABLES_REL_DIR, extract_fmha_catalog, find_repo_root
else:
    from detect_fmha_changes import build_benchmark_plan, detect_changes, format_manifest_markdown
    from extract_fmha_catalog import PERF_TABLES_REL_DIR, extract_fmha_catalog, find_repo_root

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
    proc = subprocess.run(
        [
            "gh",
            "issue",
            "create",
            "--title",
            title,
            "--body",
            prefix + prompt,
            "--label",
            "fmha-selection-sync",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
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
    cmd_map = {
        "devin-cli": ["devin", "--permission-mode", "dangerous", "-p", prompt],
        "claude-cli": ["claude", "-p", prompt],
        "codex-cli": ["codex", "exec", prompt],
    }
    if runner == "command":
        if not agent_cmd:
            raise RuntimeError("--agent-cmd is required when --runner=command.")
        cmd = shlex.split(agent_cmd)
    else:
        cmd = cmd_map[runner]

    proc = subprocess.run(cmd, cwd=repo_root, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Agent runner '{runner}' exited with status {proc.returncode}.")
    return {"runner": runner, "status": "completed", "dedup_key": dedup_key}


def _load_state(path: Path | None) -> list[str]:
    if path is None or not path.is_file():
        return []
    try:
        return list(json.loads(path.read_text(encoding="utf-8")).get("dispatched_keys", []))
    except Exception:
        return []


def _record_state(path: Path | None, dedup_key: str) -> None:
    if path is None:
        return
    keys = _load_state(path)
    if dedup_key not in keys:
        keys.append(dedup_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"dispatched_keys": keys[-200:]}, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Detect FMHA backend changes and trigger an updater agent."
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--base", type=str, required=True, help="Git base ref/SHA.")
    parser.add_argument("--head", type=str, default="HEAD", help="Git head ref/SHA.")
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
    sm_list = (
        [
            int(t.strip().lower().removeprefix("sm"))
            for t in args.sm_versions.split(",")
            if t.strip()
        ]
        if args.sm_versions
        else None
    )
    manifest = detect_changes(
        repo_root,
        base_ref=args.base,
        head_ref=args.head,
        perf_tables_dir=args.perf_tables_dir,
        sm_versions=sm_list,
    )
    if not manifest["needs_update"]:
        sys.stdout.write("[OK] No FMHA backend updates requiring perf-table sync detected.\n")
        return 0

    dedup_key = compute_dedup_key(manifest)
    if not args.force and dedup_key in _load_state(args.state_file):
        sys.stdout.write(f"[SKIP] FMHA update {dedup_key} already dispatched.\n")
        return 0

    work_dir = args.work_dir or (repo_root / ".fmha_sync_artifacts")
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "change_manifest.json"
    plan_path = work_dir / "benchmark_plan.json"
    prompt_path = work_dir / "agent_prompt.md"

    tables_dir = args.perf_tables_dir or (repo_root / PERF_TABLES_REL_DIR)
    plan = build_benchmark_plan(
        manifest, tables_dir, extract_fmha_catalog(repo_root), sm_versions=sm_list
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    prompt = build_agent_prompt(
        manifest,
        manifest_path=manifest_path,
        benchmark_plan_path=plan_path,
        repo_url=args.repo_url,
        source_ref=args.source_ref,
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
        _record_state(args.state_file, dedup_key)

    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 2 if args.runner == "dry-run" else 0


if __name__ == "__main__":
    raise SystemExit(main())
