#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
r"""CBTS dry-run debug tool.

Replays CBTS over historical commits and writes per-PR artifacts (summary
+ filtered test-db YAMLs) plus a top-level INDEX.md, so the rule set can
be inspected without firing real CI.

Each commit is replayed with its own snapshot of
`tests/integration/test_lists/test-db/` and `jenkins/scripts/test_stage_configs.json`
(extracted via `git show`), so the result reflects what CBTS would have
decided at the time the PR landed.

Snapshots that predate the JSON stage config still run through the current `cbts`
package: their `jenkins/L0_Test.groovy` file is passed directly via `--stage-config-file`
(parsed as text, never executed), so today's rules are tested against
the historical diff. Such results carry `_legacy_stage_config: true`.

Shard counts follow CI: for snapshots with the JSON stage config, the replay runs
`scripts/test_to_stage_mapping.py --emit-splits` against the snapshot's stage config, test-db
and `.test_durations` and hands the result to CBTS as `dynamic_split_counts`, so family sizing
(duration target, per-family GPU cap) matches what Jenkins applies. `--static-splits` skips this
and uses the registry's static `splits`; so do snapshots that only have the Groovy stage tables.

Examples:
--------
Reproduce `cbts_dryrun/` (tests-only PRs in the last 500 commits)::

    PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.command dryrun \\
        --window 500 --filter tests-only --out cbts_dryrun

Reproduce `cbts_dryrun_recent10/` (last 10 commits, any kind)::

    PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.command dryrun \\
        --window 10 --filter all --out cbts_dryrun_recent10

Single commit by SHA (debug a specific PR)::

    PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.command dryrun \\
        --sha 219559c --out /tmp/cbts_one

Cumulative diff of a commit range as one CBTS run (mirrors a whole-PR
diff rather than replaying each commit separately)::

    PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.command dryrun \\
        --range origin/main...HEAD --out /tmp/cbts_range

Coverage tier (Tier 2) is OFF by default. To include coverage-based selection
(merged with the rules by `cbts.command main`), download the post-merge touch
DB and pass `--coverage-db`::

    PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.command dryrun \\
        --window 40 --filter all --coverage-db /path/to/cbts_touchmap.sqlite

Native C/C++/CUDA replay (`--native-mode enabled`) passes each replay's base and
tip to `cbts.command main` through `--coverage-db-meta`; it narrows only when the
DB was produced at that base, or, with `--check-db-drift`, when the DB-to-base
drift is known harmless::

    PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.command dryrun \\
        --sha 219559c --coverage-db /path/to/cbts_touchmap.sqlite --native-mode enabled
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import click

from cbts.command.main import _git_diff_name_only_no_renames
from cbts.coverage.collection.compact_db import database_sha1
from cbts.coverage.selection.native_file_selector import CMD_NATIVE_MODE, NATIVE_MODES
from cbts.coverage.selection.touch_db import TouchDB

THIS_FILE = Path(__file__).resolve()
# jenkins/scripts/cbts/cbts/command/dryrun.py -> jenkins/scripts/cbts (outer vendor dir);
# put on PYTHONPATH for the `cbts.command main` subprocess below.
CBTS_OUTER_DIR = THIS_FILE.parents[2]
DEFAULT_REPO_ROOT = THIS_FILE.parents[5]  # repo root

TEST_DB_REL = "tests/integration/test_lists/test-db"
STAGE_CONFIG_REL = "jenkins/scripts/test_stage_configs.json"
# Snapshots older than the JSON stage-config migration define stages in this Groovy file.
LEGACY_GROOVY_REL = "jenkins/L0_Test.groovy"

# Current checkout's sizing script (what Jenkins' computeDynamicSplitCounts runs).
EMIT_SPLITS_SCRIPT = DEFAULT_REPO_ROOT / "scripts" / "test_to_stage_mapping.py"
PR_RE = re.compile(r"\(#(\d+)\)\s*$")
_HUNK_MARKER_RE = re.compile(r"(?m)^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")


# --- git helpers ------------------------------------------------------------


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=check,
    )


def _git_bytes(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(repo), capture_output=True, check=check)


def _diff_names(
    repo: Path, base_sha: str, tip_sha: str, *, check: bool = True
) -> Optional[list[str]]:
    """Byte-exact `git diff --no-renames --name-only -z`; None if git fails with `check=False`."""
    names = _git_diff_name_only_no_renames(repo, base_sha.strip(), tip_sha.strip())
    if names is None:
        if check:
            raise subprocess.CalledProcessError(128, ["git", "diff"], b"", b"invalid revision")
        return None
    return sorted(names)


def _normalize_jenkins_patch(raw_patch: str) -> str:
    """Keep a patch only if it has a hunk; a mode-only edit becomes "" as in Jenkins."""
    return raw_patch if raw_patch and _HUNK_MARKER_RE.search(raw_patch) is not None else ""


def _rev_commit(repo: Path, rev: str) -> str:
    return (
        _git(repo, "rev-parse", "--verify", "--end-of-options", f"{rev or 'HEAD'}^{{commit}}")
        .stdout.strip()
        .lower()
    )


def _resolve_commit_pair(repo: Path, expr: str) -> tuple[str, str]:
    """Resolve a replay expression to the one (base, tip) pair filenames and patches use.

    'A...B' diffs from the merge base, 'A..B' from A, and a bare 'A' from its first
    parent (also for merges). An empty side defaults to HEAD, matching git's own range
    parsing. A missing parent (root or shallow boundary) raises CalledProcessError.
    """
    if "..." in expr:
        left, right = expr.split("...", 1)
        left_sha, tip_sha = _rev_commit(repo, left), _rev_commit(repo, right)
        return _git(repo, "merge-base", left_sha, tip_sha).stdout.strip(), tip_sha
    if ".." in expr:
        left, right = expr.split("..", 1)
        return _rev_commit(repo, left), _rev_commit(repo, right)
    tip_sha = _rev_commit(repo, expr)
    return _git(repo, "rev-parse", "--verify", f"{tip_sha}^1").stdout.strip(), tip_sha


def _collect_pair_files_and_diffs(
    repo: Path, base_sha: str, tip_sha: str
) -> tuple[list[str], dict[str, str]]:
    """Collect changed files and Jenkins-normalized unified diffs for `(base_sha, tip_sha)`."""
    tokens = _git_bytes(repo, "diff", "-M", "--name-status", "-z", base_sha, tip_sha).stdout.split(
        b"\0"
    )
    if tokens and tokens[-1] == b"":
        tokens.pop()
    files: list[str] = []
    seen: set[str] = set()
    diffs: dict[str, str] = {}

    def _add(p: str) -> None:
        if p and p not in seen:
            seen.add(p)
            files.append(p)

    def _decode_git_patch(args: tuple[str, ...]) -> str:
        proc = _git_bytes(repo, *args, check=False)
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode, ["git", *args], proc.stdout, proc.stderr
            )
        return _normalize_jenkins_patch(proc.stdout.decode("utf-8", "strict"))

    def _diff_no_renames(p: str) -> str:
        return _decode_git_patch(
            ("--literal-pathspecs", "diff", "--no-renames", base_sha, tip_sha, "--", p)
        )

    idx = 0
    while idx < len(tokens):
        status = tokens[idx].decode("ascii", "replace")
        idx += 1
        if not status:
            continue
        code = status[0]
        if code in ("R", "C") and idx + 1 < len(tokens):
            old_p = tokens[idx].decode("utf-8", "surrogateescape")
            new_p = tokens[idx + 1].decode("utf-8", "surrogateescape")
            idx += 2
            norm_patch = _decode_git_patch(
                ("--literal-pathspecs", "diff", "-M", base_sha, tip_sha, "--", old_p, new_p)
            )
            if code == "R":
                _add(old_p)
                diffs[old_p] = norm_patch
            _add(new_p)
            diffs[new_p] = norm_patch
        elif idx < len(tokens):
            p = tokens[idx].decode("utf-8", "surrogateescape")
            idx += 1
            _add(p)
            diffs[p] = _diff_no_renames(p)

    for p in _diff_names(repo, base_sha, tip_sha) or ():
        if p not in seen:
            _add(p)
            diffs[p] = _diff_no_renames(p)
    return files, diffs


def _list_changed_files(repo: Path, sha: str) -> list[str]:
    base_sha, tip_sha = _resolve_commit_pair(repo, sha)
    return _diff_names(repo, base_sha, tip_sha) or []


def _resolve_pr(subject: str, sha: str) -> tuple[str, str]:
    m = PR_RE.search(subject)
    if m:
        pr = m.group(1)
        return f"pr-{pr}", f"https://github.com/NVIDIA/TensorRT-LLM/pull/{pr}"
    return f"sha-{sha[:8]}", f"(no PR number; sha={sha})"


# --- run `cbts.command main` -------------------------------------------------


def _run_cbts(
    payload: dict,
    test_db: Path,
    stage_config: Path,
    repo: Path,
    coverage_db: Optional[str] = None,
    *,
    native_mode: str = CMD_NATIVE_MODE,
    coverage_db_meta: Optional[dict] = None,
) -> dict:
    """Invoke `cbts.command main` as a subprocess against one payload and parse its decision JSON.

    Always targets the current checkout's `cbts` package (not the replayed worktree's), so a
    replay evaluates today's rules against a historical diff, not historical rules.
    `coverage_db_meta` is passed as the `--coverage-db-meta` sidecar.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(payload, f)
        path = f.name
    argv = [
        sys.executable,
        "-m",
        "cbts.command",
        "main",
        path,
        "--repo-root",
        str(repo),
        "--test-db",
        str(test_db),
        "--stage-config-file",
        str(stage_config),
    ]
    env = dict(os.environ, PYTHONPATH=str(CBTS_OUTER_DIR))
    meta_path: Optional[str] = None
    if coverage_db:
        argv += ["--coverage-db", coverage_db]
        if coverage_db_meta is not None:
            with tempfile.NamedTemporaryFile("w", suffix=".meta.json", delete=False) as mf:
                json.dump(coverage_db_meta, mf)
                meta_path = mf.name
            argv += ["--coverage-db-meta", meta_path]
    if native_mode != "off":
        argv += ["--native-mode", native_mode]
    try:
        res = subprocess.run(argv, capture_output=True, text=True, check=False, env=env)
    finally:
        os.unlink(path)
        if meta_path is not None:
            os.unlink(meta_path)
    if res.returncode != 0:
        return {"_error": res.stderr.strip(), "_returncode": res.returncode}
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError:
        return {"_error": "non-json stdout", "_stdout": res.stdout[:1000]}


def _emit_dynamic_splits(wt: Path) -> Optional[dict[str, int]]:
    """Family -> shard count as Jenkins' `computeDynamicSplitCounts` would size it for `wt`.

    Runs the current checkout's `test_to_stage_mapping.py --emit-splits` against the replayed
    worktree's stage config, test-db and `.test_durations`. Returns None when sizing fails, so
    the caller keeps the registry's static splits, as CI does.
    """
    argv = [sys.executable, "-B", str(EMIT_SPLITS_SCRIPT), "--emit-splits", "--repo-root", str(wt)]
    env = dict(os.environ, PYTHONPATH=str(CBTS_OUTER_DIR))
    res = subprocess.run(argv, capture_output=True, text=True, check=False, env=env)
    if res.returncode != 0:
        print(
            f"  dynamic split sizing failed for {wt.name}; using static splits: "
            f"{res.stderr.strip()[-300:]}",
            file=sys.stderr,
        )
        return None
    try:
        counts = json.loads(res.stdout or "{}")
    except json.JSONDecodeError:
        print("  dynamic split sizing: non-json stdout; using static splits", file=sys.stderr)
        return None
    return {str(k): int(v) for k, v in counts.items()}


# --- formatting -------------------------------------------------------------


def _fmt_summary(
    pr_url: str,
    sha: str,
    subject: str,
    files: list[str],
    result: dict,
    tests_only: bool,
    base_sha: str = "",
) -> str:
    lines = [
        f"PR:                {pr_url}",
        f"Subject:           {subject}",
        f"SHA:               {sha}",
        *([f"Base SHA:          {base_sha}"] if base_sha else []),
        "Stage scope:       all candidates (Jenkins applies command scope downstream)",
        f"Tests-only:        {tests_only}",
        f"Files changed ({len(files)}):",
    ]
    lines.extend(f"  - {f}" for f in files)
    lines.append("")
    if "_error" in result:
        lines.append(f"ERROR: {result['_error']}")
        return "\n".join(lines) + "\n"
    scope = result.get("scope")
    lines.append(f"scope:                {scope!r}")
    lines.append(f"scopes:               {result.get('scopes', [])}")
    lines.append(f"sanity_required:      {result.get('sanity_required')}")
    lines.append(f"perfsanity_required:  {result.get('perfsanity_required')}")
    lines.append(f"coverage_db_commit:   {result.get('coverage_db_commit')!r}")
    lines.append(f"coverage_db_base_commit: {result.get('coverage_db_base_commit')!r}")
    lines.append(f"coverage_compatibility: {result.get('coverage_compatibility')}")
    lines.append(f"coverage_decline_category: {result.get('coverage_decline_category')!r}")
    lines.append(f"coverage_decline_reason: {result.get('coverage_decline_reason')!r}")
    residual = result.get("coverage_residual_files", [])
    lines.append(f"coverage_residual_files ({len(residual)}):")
    lines.extend(f"  - {path}" for path in residual)
    override = result.get("test_db_dir_override")
    lines.append(f"test_db_dir_override: {override!r}")
    stages = result.get("affected_stages", [])
    lines.append(f"affected_stages ({len(stages)}):")
    lines.extend(f"  - {s}" for s in stages)
    counts = result.get("affected_stage_test_counts", {})
    splits = result.get("affected_stage_split_counts", {})
    if splits:
        lines.append(f"split sizing ({len(splits)} stages, kept_entries -> shards):")
        for s in sorted(splits):
            lines.append(f"  - {s}: {counts.get(s, '?')} -> {splits[s]}")
    if result.get("coverage_dedup"):
        lines.append("coverage_dedup: " + json.dumps(result["coverage_dedup"], indent=2))
    dropped = result.get("coverage_dropped_stages", [])
    if dropped:
        lines.append(f"coverage dropped stages ({len(dropped)}, emptied -> not run):")
        lines.extend(f"  - {s}" for s in dropped)
    if result.get("_dynamic_split_counts") is not None:
        lines.append(
            f"split counts: dynamic ({result['_dynamic_split_counts']} families sized, "
            "as Jenkins applies)"
        )
    elif "_error" not in result:
        lines.append("split counts: static (registry `splits`, not resized as Jenkins does)")
    if result.get("_legacy_stage_config"):
        lines.append(
            "note: snapshot predates the JSON stage config; stages read from its Groovy, "
            "rules are current"
        )
    lines.append("reasons:")
    for r in result.get("reasons", []):
        if isinstance(r, dict):
            src = r.get("source", "?")
            rest = ", ".join(f"{k}={v}" for k, v in r.items() if k != "source")
            lines.append(f"  - [{src}] {rest}" if rest else f"  - [{src}]")
        else:
            lines.append(f"  - {r}")
    return "\n".join(lines) + "\n"


def _index_row(label: str, pr_url: str, files: list[str], subject: str, result: dict) -> str:
    if "_error" in result:
        return (
            f"| [{label}](./{label}/) | `ERROR` | - | - | - | - | {len(files)} | "
            f"[link]({pr_url}) | {subject[:70]} |"
        )
    scope = result.get("scope")
    scope_disp = f"`{scope}`" if scope else "`None`"
    n_stages = len(result.get("affected_stages", []))
    n_yamls = len(result.get("affected_stage_test_counts", {})) or n_stages
    sanity = "Y" if result.get("sanity_required") else "n"
    perf = "Y" if result.get("perfsanity_required") else "n"
    short = subject[:70] + ("…" if len(subject) > 70 else "")
    return (
        f"| [{label}](./{label}/) | {scope_disp} | {n_stages} | {n_yamls} | "
        f"{sanity} | {perf} | {len(files)} | [link]({pr_url}) | {short} |"
    )


# --- commit discovery -------------------------------------------------------


def _walk_commits(repo: Path, ref: str, window: int) -> list[str]:
    out = _git(repo, "log", ref, f"-{window}", "--pretty=format:%H").stdout
    return [ln for ln in out.splitlines() if ln.strip()]


def _is_tests_only(files: list[str]) -> bool:
    return bool(files) and all(f.startswith("tests/") for f in files)


# --- main loop --------------------------------------------------------------


def _prep_pr_dir(out_dir: Path, label: str) -> Path:
    """Create out_dir/label and wipe stale artifacts (keeping summary.txt)."""
    pr_dir = out_dir / label
    pr_dir.mkdir(parents=True, exist_ok=True)
    for old in pr_dir.iterdir():
        if old.name == "summary.txt":
            continue
        if old.is_dir():
            shutil.rmtree(old)
        else:
            old.unlink()
    return pr_dir


def _build_replay_meta(
    repo: Path,
    coverage_db: str,
    base_sha: str,
    tip_sha: str,
    db_commit: Optional[str],
    check_db_drift: bool,
) -> dict:
    """The `--coverage-db-meta` sidecar binding one replay to the DB and its commit pair.

    Drift is proven empty only when the DB records `base_sha` as its producing commit;
    with `check_db_drift` a different producing commit contributes its drift list, and
    otherwise native replay declines.
    """
    db_commit = db_commit.strip().lower() if db_commit else None
    base_sha = base_sha.strip().lower()
    tip_sha = tip_sha.strip().lower()
    meta: dict = {
        "replay": True,
        "check_db_drift": bool(check_db_drift),
        "commit": db_commit,
        "base_commit": base_sha,
        "pr_head": tip_sha,
        "patch_apply_status": "clean",
        "allow_git_drift_fallback": False,
        "drift": None,
        "drift_changed_files": None,
    }
    try:
        meta["coverage_db_sha1"] = database_sha1(coverage_db)
    except OSError:
        pass
    if db_commit and db_commit == base_sha:
        meta.update(
            {
                "drift": 0,
                "drift_status": "identical",
                "drift_changed_files": [],
                "drift_no_renames": True,
            }
        )
    elif check_db_drift and db_commit:
        drift_files = _diff_names(repo, db_commit, base_sha, check=False)
        if drift_files is not None:
            meta["drift"] = max(1, len(drift_files))
            meta["drift_changed_files"] = drift_files
            meta["drift_no_renames"] = True
    return meta


def _cbts_for_snapshot(
    repo: Path,
    tip_sha: str,
    files: list[str],
    diffs: dict[str, str],
    pr_dir: Path,
    coverage_db: Optional[str] = None,
    dynamic_splits: bool = True,
    *,
    base_sha: str = "",
    native_mode: str = CMD_NATIVE_MODE,
    db_commit: Optional[str] = None,
    check_db_drift: bool = False,
) -> dict:
    """Run CBTS against the tree at `tip_sha` over `files`/`diffs` (the `base_sha..tip_sha` diff).

    Materializes `tip_sha` as a detached worktree so every path CBTS reads
    (post-change YAML, .py source, accuracy refs) is the end-state of the
    commit/range, not whatever HEAD is now. Copies any filtered test-db
    YAMLs into `pr_dir` before the worktree is torn down.
    """
    if not files:
        return {"_error": "no files changed"}
    payload: dict = {
        "changed_files": files,
        "diffs": diffs,
    }
    if base_sha:
        payload["base_commit"] = base_sha
        payload["head_commit"] = tip_sha
    wt_parent = pr_dir.parent if pr_dir.parent.is_dir() else None
    with tempfile.TemporaryDirectory(prefix="cbts_dryrun_wt_", dir=wt_parent) as td:
        wt = Path(td) / "wt"
        _git(repo, "worktree", "add", "--detach", str(wt), tip_sha)
        try:
            test_db = wt / TEST_DB_REL
            stage_config = wt / STAGE_CONFIG_REL
            legacy = not stage_config.is_file()
            if legacy:
                groovy = wt / LEGACY_GROOVY_REL
                if not groovy.is_file():
                    return {
                        "_error": f"snapshot {tip_sha[:8]} has neither {STAGE_CONFIG_REL} "
                        f"nor {LEGACY_GROOVY_REL}; cannot replay"
                    }
                stage_config = groovy
            sized: Optional[dict[str, int]] = None
            if dynamic_splits and not legacy:
                sized = _emit_dynamic_splits(wt)
                if sized is not None:
                    payload["dynamic_split_counts"] = sized
            shared_out = wt / "cbts_test_db"
            # Pass 1: shared DB-free preflight computes Tier-1 handling and residual eligibility.
            result = (
                _run_cbts(payload, test_db, stage_config, wt, None)
                if native_mode == "off"
                else _run_cbts(payload, test_db, stage_config, wt, None, native_mode=native_mode)
            )
            if (
                coverage_db
                and "_error" not in result
                and result.get("scope") is None
                and result.get("coverage_residual_files")
                and not result.get("coverage_decline_reason")
            ):
                eff_db_commit = db_commit
                if eff_db_commit is None:
                    with contextlib.suppress(Exception):
                        with TouchDB.open(coverage_db) as tdb:
                            eff_db_commit = tdb.collection_commit()
                meta = _build_replay_meta(
                    repo, coverage_db, base_sha, tip_sha, eff_db_commit, check_db_drift
                )
                result = _run_cbts(
                    payload,
                    test_db,
                    stage_config,
                    wt,
                    coverage_db,
                    native_mode=native_mode,
                    coverage_db_meta=meta,
                )
            if sized is not None and "_error" not in result:
                result["_dynamic_split_counts"] = len(sized)
            if legacy and "_error" not in result:
                result["_legacy_stage_config"] = True
            if shared_out.exists():
                for yml in shared_out.glob("*.yml"):
                    shutil.copy2(yml, pr_dir / yml.name)
        finally:
            _git(repo, "worktree", "remove", "--force", str(wt), check=False)
    return result


def _replay_resolved_pair(
    repo: Path,
    base_sha: str,
    tip_sha: str,
    subject: str,
    label: str,
    pr_url: str,
    out_dir: Path,
    coverage_db: Optional[str],
    dynamic_splits: bool,
    native_mode: str,
    db_commit: Optional[str],
    check_db_drift: bool,
) -> tuple[str, str, list[str], str, dict, bool]:
    pr_dir = _prep_pr_dir(out_dir, label)
    try:
        files, diffs = _collect_pair_files_and_diffs(repo, base_sha, tip_sha)
    except (UnicodeDecodeError, subprocess.CalledProcessError) as exc:
        result = {
            "scope": None,
            "reasons": [{"source": "fallback", "reason": f"unreadable_git_diff: {exc}"}],
        }
        (pr_dir / "summary.txt").write_text(
            _fmt_summary(pr_url, tip_sha, subject, [], result, False, base_sha=base_sha)
        )
        return label, pr_url, [], subject, result, False
    tests_only = _is_tests_only(files)
    result = _cbts_for_snapshot(
        repo,
        tip_sha,
        files,
        diffs,
        pr_dir,
        coverage_db,
        dynamic_splits,
        base_sha=base_sha,
        native_mode=native_mode,
        db_commit=db_commit,
        check_db_drift=check_db_drift,
    )
    (pr_dir / "summary.txt").write_text(
        _fmt_summary(pr_url, tip_sha, subject, files, result, tests_only, base_sha=base_sha)
    )
    return label, pr_url, files, subject, result, tests_only


def _replay_one(
    repo: Path,
    sha: str,
    out_dir: Path,
    coverage_db: Optional[str] = None,
    dynamic_splits: bool = True,
    native_mode: str = CMD_NATIVE_MODE,
    db_commit: Optional[str] = None,
    check_db_drift: bool = False,
) -> tuple[str, str, list[str], str, dict, bool]:
    base_sha, tip_sha = _resolve_commit_pair(repo, sha)
    subject = _git(repo, "log", "-1", "--pretty=%s", tip_sha).stdout.strip()
    label, pr_url = _resolve_pr(subject, tip_sha)
    return _replay_resolved_pair(
        repo,
        base_sha,
        tip_sha,
        subject,
        label,
        pr_url,
        out_dir,
        coverage_db,
        dynamic_splits,
        native_mode,
        db_commit,
        check_db_drift,
    )


def _replay_range(
    repo: Path,
    range_expr: str,
    out_dir: Path,
    coverage_db: Optional[str] = None,
    dynamic_splits: bool = True,
    native_mode: str = CMD_NATIVE_MODE,
    db_commit: Optional[str] = None,
    check_db_drift: bool = False,
) -> tuple[str, str, list[str], str, dict, bool]:
    """Replay the cumulative diff of a git range as a single CBTS run.

    The range's tip commit supplies the tree CBTS reads; the cumulative
    `git diff` over the range supplies changed_files + diffs. This mirrors
    how a real PR is evaluated (whole-PR diff, not commit-by-commit).
    """
    base_sha, tip_sha = _resolve_commit_pair(repo, range_expr)
    subject = _git(repo, "log", "-1", "--pretty=%s", tip_sha).stdout.strip()
    label = f"range-{base_sha[:8]}-{tip_sha[:8]}"
    pr_url = f"range {range_expr} (base={base_sha[:8]}, tip={tip_sha[:8]})"
    return _replay_resolved_pair(
        repo,
        base_sha,
        tip_sha,
        subject,
        label,
        pr_url,
        out_dir,
        coverage_db,
        dynamic_splits,
        native_mode,
        db_commit,
        check_db_drift,
    )


def _record_missing_parent_error(
    repo: Path, out_dir: Path, sha: str, err_detail: str
) -> tuple[str, str, list[str], str, dict, bool]:
    """An ERROR row for a commit whose first parent is missing (root or shallow boundary)."""
    subj_proc = _git(repo, "log", "-1", "--pretty=%s", sha, check=False)
    subject = subj_proc.stdout.strip() if subj_proc.returncode == 0 else sha
    label, pr_url = _resolve_pr(subject, sha)
    pr_dir = _prep_pr_dir(out_dir, label)
    result = {"_error": f"missing first parent for {sha[:12]}: {err_detail}"}
    (pr_dir / "summary.txt").write_text(_fmt_summary(pr_url, sha, subject, [], result, False))
    return label, pr_url, [], subject, result, False


def _write_index(
    out_dir: Path,
    rows: list[tuple[str, str, list[str], str, dict, bool]],
    ref: str,
    window: int,
    filter_mode: str,
    range_expr: Optional[str] = None,
) -> None:
    counts: dict[Optional[str], int] = {}
    compatibility_counts: dict[str, int] = {}
    decline_counts: dict[str, int] = {}
    for _, _, _, _, result, _ in rows:
        scope = result.get("scope") if "_error" not in result else "ERROR"
        counts[scope] = counts.get(scope, 0) + 1
        compatibility = result.get("coverage_compatibility") or "not_attempted"
        compatibility_counts[compatibility] = compatibility_counts.get(compatibility, 0) + 1
        category = result.get("coverage_decline_category") or "none"
        decline_counts[category] = decline_counts.get(category, 0) + 1

    if range_expr:
        source_line = f"Range: `{range_expr}` (cumulative diff), all stage candidates."
        detail_line = "Replayed as a single cumulative CBTS run."
    else:
        source_line = f"Source ref: `{ref}` (last {window} commits), all stage candidates."
        detail_line = f"Filter: `{filter_mode}` — replayed commits: **{len(rows)}**"
    lines = [
        "# CBTS dry-run results",
        "",
        source_line,
        detail_line,
        "",
        "| Label | Scope | Stages | YAMLs | Sanity | Perf | Files | PR | Subject |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def _sort_key(row):
        label = row[0]
        if label.startswith("pr-") and label[3:].isdigit():
            return (0, int(label[3:]))
        return (1, label)

    for label, pr_url, files, subject, result, _ in sorted(rows, key=_sort_key):
        lines.append(_index_row(label, pr_url, files, subject, result))
    lines += ["", "## Scope distribution", ""]
    for scope, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {scope or 'None (fallback)'}: {n}")
    lines += ["", "## Coverage compatibility distribution", ""]
    for compatibility, n in sorted(compatibility_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {compatibility}: {n}")
    lines += ["", "## Coverage decline distribution", ""]
    for category, n in sorted(decline_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {category}: {n}")
    (out_dir / "INDEX.md").write_text("\n".join(lines) + "\n")


def _positive_int(ctx, param, value):
    if value is None:
        return None
    if value <= 0:
        raise click.BadParameter(f"expected positive integer (>= 1), got {value}")
    return value


@click.command("dryrun", context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--ref", default="upstream/main", help="git ref to walk (default: upstream/main)")
@click.option(
    "--window",
    type=int,
    default=500,
    callback=_positive_int,
    help="commits back from --ref, must be >= 1 (default: 500)",
)
@click.option(
    "--filter",
    "filter_mode",
    type=click.Choice(["tests-only", "all"]),
    default="tests-only",
    help="commit filter (default: tests-only)",
)
@click.option(
    "--limit",
    type=int,
    default=None,
    callback=_positive_int,
    help="cap commits after filter, must be >= 1 (default: no cap)",
)
@click.option(
    "--sha",
    "shas_opt",
    multiple=True,
    help="replay specific SHA (repeatable; ignores --ref/--window/--filter)",
)
@click.option(
    "--range",
    "range_expr",
    default=None,
    help="replay the CUMULATIVE diff of a git range as a single CBTS run "
    "(e.g. 'main..HEAD', 'origin/main...HEAD', or a bare SHA); "
    "ignores --ref/--window/--filter/--sha/--limit",
)
@click.option(
    "--coverage-db",
    default=None,
    help="path to cbts_touchmap.sqlite; enables the coverage tier (Tier 2) in `cbts.command main`",
)
@click.option(
    "--native-mode",
    type=click.Choice(NATIVE_MODES),
    default=CMD_NATIVE_MODE,
    help=f"forwarded to `cbts.command main --native-mode` (default: {CMD_NATIVE_MODE})",
)
@click.option(
    "--check-db-drift",
    is_flag=True,
    help="let native replay accept a DB produced at another commit when its "
    "DB-to-base drift is harmless (default: require the DB to be produced at the base)",
)
@click.option("--out", default="cbts_dryrun", help="output directory (default: cbts_dryrun)")
@click.option(
    "--repo-root",
    default=str(DEFAULT_REPO_ROOT),
    help=f"TRT-LLM repo root (default: {DEFAULT_REPO_ROOT})",
)
@click.option("--keep-stale", is_flag=True, help="don't wipe existing pr-*/sha-* dirs in --out")
@click.option(
    "--static-splits",
    is_flag=True,
    help="use the stage registry's static `splits` instead of sizing shards the way Jenkins does",
)
def main(
    ref,
    window,
    filter_mode,
    limit,
    shas_opt,
    range_expr,
    coverage_db,
    native_mode,
    check_db_drift,
    out,
    repo_root,
    keep_stale,
    static_splits,
):
    """CBTS dry-run debug tool.

    Replays CBTS over historical commits and writes per-PR artifacts (summary
    + filtered test-db YAMLs) plus a top-level INDEX.md, so the rule set can
    be inspected without firing real CI.
    """
    sys.exit(
        _run(
            ref,
            window,
            filter_mode,
            limit,
            list(shas_opt),
            range_expr,
            coverage_db,
            out,
            repo_root,
            keep_stale,
            not static_splits,
            native_mode=native_mode,
            check_db_drift=check_db_drift,
        )
    )


def _run(
    ref,
    window,
    filter_mode,
    limit,
    shas_arg,
    range_expr,
    coverage_db,
    out,
    repo_root,
    keep_stale,
    dynamic_splits: bool = True,
    native_mode: str = CMD_NATIVE_MODE,
    check_db_drift: bool = False,
) -> int:
    repo = Path(repo_root).resolve()
    if not (repo / STAGE_CONFIG_REL).exists() and not (repo / LEGACY_GROOVY_REL).exists():
        print(f"error: --repo-root does not look like a TRT-LLM checkout: {repo}", file=sys.stderr)
        return 2

    # Coverage tier is opt-in: it needs a separately downloaded touch DB.
    db_commit: Optional[str] = None
    if coverage_db:
        print(f"coverage tier ON (merged with rules) via {coverage_db}", file=sys.stderr)
        try:
            with TouchDB.open(coverage_db) as tdb:
                db_commit = tdb.collection_commit()
        except Exception:  # noqa: BLE001
            db_commit = None
    else:
        print(
            "coverage tier OFF (rules only). To include coverage-based selection, download the "
            "post-merge cbts_pystart_report.tar.gz (.../L0_PostMerge/cbts-coverage/), extract "
            "cbts_touchmap.sqlite, and pass --coverage-db <path>.",
            file=sys.stderr,
        )

    # Drop stale worktree metadata from interrupted prior runs so
    # `git worktree add` doesn't trip on dangling entries.
    _git(repo, "worktree", "prune", check=False)

    out_dir = Path(out)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not keep_stale:
        for old in out_dir.iterdir():
            if old.is_dir() and old.name.startswith(("pr-", "sha-", "range-")):
                shutil.rmtree(old)

    rows: list[tuple[str, str, list[str], str, dict, bool]] = []
    if range_expr:
        print(f"Replaying cumulative range: {range_expr}", file=sys.stderr)
        try:
            row = _replay_range(
                repo,
                range_expr,
                out_dir,
                coverage_db,
                dynamic_splits,
                native_mode,
                db_commit,
                check_db_drift,
            )
        except subprocess.CalledProcessError as e:
            print(f"git error: {e.stderr.strip()}", file=sys.stderr)
            return 1
        rows.append(row)
        label, _, _, _, result, _ = row
        scope = result.get("scope", "ERROR") if "_error" not in result else "ERROR"
        print(f"  {label}: {scope}", file=sys.stderr)
    else:
        if shas_arg:
            shas = shas_arg
            print(f"Replaying {len(shas)} explicit SHA(s)", file=sys.stderr)
        else:
            all_shas = _walk_commits(repo, ref, window)
            if filter_mode == "tests-only":
                shas = []
                for s in all_shas:
                    try:
                        if _is_tests_only(_list_changed_files(repo, s)):
                            shas.append(s)
                    except subprocess.CalledProcessError as e:
                        err = e.stderr.strip() or "missing parent at root or shallow boundary"
                        print(
                            f"  {s[:8]}: missing parent ({err}); continuing window",
                            file=sys.stderr,
                        )
                        rows.append(_record_missing_parent_error(repo, out_dir, s, err))
            else:
                shas = all_shas
            if limit is not None:
                shas = shas[:limit]
            suffix = f", limit={limit}" if limit else ""
            print(
                f"Window: last {window} commits on {ref} → "
                f"{len(shas)} commits after filter={filter_mode}{suffix}",
                file=sys.stderr,
            )
        for sha in shas:
            try:
                row = _replay_one(
                    repo,
                    sha,
                    out_dir,
                    coverage_db,
                    dynamic_splits,
                    native_mode,
                    db_commit,
                    check_db_drift,
                )
            except subprocess.CalledProcessError as e:
                err = e.stderr.strip() or "missing parent at root or shallow boundary"
                print(
                    f"  {sha[:8]}: missing parent or git error ({err}); continuing",
                    file=sys.stderr,
                )
                rows.append(_record_missing_parent_error(repo, out_dir, sha, err))
                continue
            rows.append(row)
            label, _, _, _, result, _ = row
            scope = result.get("scope", "ERROR") if "_error" not in result else "ERROR"
            print(f"  {label}: {scope}", file=sys.stderr)

    _write_index(
        out_dir,
        rows,
        ref,
        window,
        filter_mode,
        range_expr=range_expr,
    )

    counts: dict[Optional[str], int] = {}
    for _, _, _, _, result, _ in rows:
        scope = result.get("scope") if "_error" not in result else "ERROR"
        counts[scope] = counts.get(scope, 0) + 1
    print(f"\nDone. Output: {out_dir}", file=sys.stderr)
    print(f"Scopes: {dict(sorted(counts.items(), key=lambda kv: -kv[1]))}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    main()
