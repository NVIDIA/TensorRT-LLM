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
"""CBTS dry-run historical commit replay tool."""

from __future__ import annotations

import hashlib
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

THIS_FILE = Path(__file__).resolve()
CBTS_OUTER_DIR = THIS_FILE.parents[2]
DEFAULT_REPO_ROOT = THIS_FILE.parents[5]

TEST_DB_REL = "tests/integration/test_lists/test-db"
GROOVY_REL = "jenkins/L0_Test.groovy"
PR_RE = re.compile(r"\(#(\d+)\)\s*$")
_HUNK_MARKER_RE = re.compile(r"(?m)^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=str(repo), capture_output=True, text=True, check=check
    )


def _git_bytes(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], cwd=str(repo), capture_output=True, check=check)


def _diff_names(
    repo: Path, base_sha: str, tip_sha: str, *, check: bool = True
) -> Optional[list[str]]:
    proc = _git_bytes(
        repo, "diff", "--no-renames", "--name-only", "-z", base_sha, tip_sha, check=check
    )
    return (
        [p.decode("utf-8", "surrogateescape") for p in proc.stdout.split(b"\0") if p]
        if proc.returncode == 0
        else None
    )


def _normalize_jenkins_patch(raw_patch: str) -> str:
    return raw_patch if raw_patch and _HUNK_MARKER_RE.search(raw_patch) is not None else ""


def _rev_commit(repo: Path, rev: str) -> str:
    return _git(repo, "rev-parse", "--verify", f"{rev or 'HEAD'}^{{commit}}").stdout.strip()


def _resolve_commit_pair(repo: Path, expr: str) -> tuple[str, str]:
    if "..." in expr:
        left, right = expr.split("...", 1)
        left_sha, tip_sha = _rev_commit(repo, left), _rev_commit(repo, right)
        return _git(repo, "merge-base", left_sha, tip_sha).stdout.strip(), tip_sha
    if ".." in expr:
        left, right = expr.split("..", 1)
        return _rev_commit(repo, left), _rev_commit(repo, right)
    tip_sha = _rev_commit(repo, expr)
    return _git(repo, "rev-parse", "--verify", f"{tip_sha}^1").stdout.strip(), tip_sha


def _split_range(expr: str) -> tuple[str, str, str]:
    for sep in ("...", ".."):
        if sep in expr:
            left, right = expr.split(sep, 1)
            return (left or "HEAD"), (right or "HEAD"), expr
    return f"{expr}^1", expr, f"{expr}^1..{expr}"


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

    def _diff_no_renames(p: str) -> str:
        return _normalize_jenkins_patch(
            _git(repo, "diff", "--no-renames", base_sha, tip_sha, "--", p, check=False).stdout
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
            norm_patch = _normalize_jenkins_patch(
                _git(repo, "diff", "-M", base_sha, tip_sha, "--", old_p, new_p, check=False).stdout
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


def _file_diff(repo: Path, sha: str, path: str) -> str:
    base_sha, tip_sha = _resolve_commit_pair(repo, sha)
    return _normalize_jenkins_patch(
        _git(repo, "diff", "--no-renames", base_sha, tip_sha, "--", path, check=False).stdout
    )


def _resolve_pr(subject: str, sha: str) -> tuple[str, str]:
    if m := PR_RE.search(subject):
        return f"pr-{m.group(1)}", f"https://github.com/NVIDIA/TensorRT-LLM/pull/{m.group(1)}"
    return f"sha-{sha[:8]}", f"(no PR number; sha={sha})"


def _run_cbts(
    payload: dict,
    test_db: Path,
    groovy: Path,
    repo: Path,
    coverage_db: Optional[str] = None,
    native_mode: str = "off",
    coverage_db_meta_obj: Optional[dict] = None,
) -> dict:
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
        "--groovy-file",
        str(groovy),
    ]
    existing_py = os.environ.get("PYTHONPATH", "")
    env = dict(
        os.environ,
        PYTHONPATH=f"{CBTS_OUTER_DIR}:{existing_py}" if existing_py else str(CBTS_OUTER_DIR),
    )
    meta_tmp: Optional[str] = None
    if coverage_db:
        argv += ["--coverage-db", str(Path(coverage_db).resolve())]
        if coverage_db_meta_obj is not None:
            with tempfile.NamedTemporaryFile("w", suffix=".meta.json", delete=False) as mf:
                json.dump(coverage_db_meta_obj, mf)
                meta_tmp = mf.name
            argv += ["--coverage-db-meta", meta_tmp]
    if native_mode != "off":
        argv += ["--native-mode", native_mode]
    try:
        res = subprocess.run(argv, capture_output=True, text=True, check=False, env=env)
    finally:
        os.unlink(path)
        if meta_tmp is not None:
            try:
                os.unlink(meta_tmp)
            except OSError:
                pass
    if res.returncode != 0:
        return {"_error": res.stderr.strip(), "_returncode": res.returncode}
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError:
        return {"_error": "non-json stdout", "_stdout": res.stdout[:1000]}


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
        *(f"  - {f}" for f in files),
        "",
    ]
    if "_error" in result:
        return "\n".join([*lines, f"ERROR: {result['_error']}"]) + "\n"

    residual, stages = result.get("coverage_residual_files", []), result.get("affected_stages", [])
    counts = result.get("affected_stage_test_counts", {})
    splits = result.get("affected_stage_split_counts", {})
    dropped = result.get("coverage_dropped_stages", [])
    for k, use_r in (
        ("scope", True),
        ("scopes", False),
        ("sanity_required", False),
        ("perfsanity_required", False),
        ("coverage_db_commit", True),
        ("coverage_db_base_commit", True),
        ("coverage_compatibility", False),
        ("coverage_decline_category", True),
        ("coverage_decline_reason", True),
    ):
        val = result.get(k, [] if k == "scopes" else None)
        lines.append(f"{k + ':':<22}{val!r}" if use_r else f"{k + ':':<22}{val}")
    lines.extend(
        [
            f"coverage_residual_files ({len(residual)}):",
            *(f"  - {p}" for p in residual),
            f"test_db_dir_override: {result.get('test_db_dir_override')!r}",
            f"affected_stages ({len(stages)}):",
            *(f"  - {s}" for s in stages),
        ]
    )
    if splits:
        lines.append(f"split sizing ({len(splits)} stages, kept_entries -> shards):")
        lines.extend(f"  - {s}: {counts.get(s, '?')} -> {splits[s]}" for s in sorted(splits))
    if dropped:
        lines.append(f"coverage dropped stages ({len(dropped)}, emptied -> not run):")
        lines.extend(f"  - {s}" for s in dropped)
    lines.append("reasons:")
    for r in result.get("reasons", []):
        if isinstance(r, dict):
            src, rest = (
                r.get("source", "?"),
                ", ".join(f"{k}={v}" for k, v in r.items() if k != "source"),
            )
            lines.append(f"  - [{src}] {rest}" if rest else f"  - [{src}]")
        else:
            lines.append(f"  - {r}")
    return "\n".join(lines) + "\n"


def _index_row(label: str, pr_url: str, files: list[str], subject: str, result: dict) -> str:
    if "_error" in result:
        return f"| [{label}](./{label}/) | `ERROR` | - | - | - | - | {len(files)} | [link]({pr_url}) | {subject[:70]} |"
    scope = result.get("scope")
    n_stages = len(result.get("affected_stages", []))
    n_yamls = len(result.get("affected_stage_test_counts", {})) or n_stages
    short = subject[:70] + ("…" if len(subject) > 70 else "")
    return (
        f"| [{label}](./{label}/) | {f'`{scope}`' if scope else '`None`'} | {n_stages} | {n_yamls} | "
        f"{'Y' if result.get('sanity_required') else 'n'} | {'Y' if result.get('perfsanity_required') else 'n'} | "
        f"{len(files)} | [link]({pr_url}) | {short} |"
    )


def _walk_commits(repo: Path, ref: str, window: int) -> list[str]:
    return [
        ln
        for ln in _git(repo, "log", ref, f"-{window}", "--pretty=format:%H").stdout.splitlines()
        if ln.strip()
    ]


def _is_tests_only(files: list[str]) -> bool:
    return bool(files) and all(f.startswith("tests/") for f in files)


def _prep_pr_dir(out_dir: Path, label: str) -> Path:
    pr_dir = out_dir / label
    pr_dir.mkdir(parents=True, exist_ok=True)
    for old in pr_dir.iterdir():
        if old.name != "summary.txt":
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    return pr_dir


def _build_replay_meta(
    repo: Path,
    coverage_db: str,
    base_sha: str,
    tip_sha: str,
    db_commit: Optional[str],
    check_db_drift: bool,
) -> dict:
    meta_obj: dict = {
        "replay": True,
        "check_db_drift": bool(check_db_drift),
        "commit": db_commit,
        "base_commit": base_sha or None,
        "pr_head": tip_sha or None,
        "patch_apply_status": "clean",
        "allow_git_drift_fallback": False,
        "drift": None,
        "drift_changed_files": None,
    }
    try:
        meta_obj["coverage_db_sha1"] = hashlib.sha1(
            Path(coverage_db).resolve().read_bytes()
        ).hexdigest()
    except OSError:
        pass
    if db_commit and base_sha and db_commit == base_sha:
        meta_obj.update({"drift": 0, "drift_status": "identical", "drift_changed_files": []})
    elif check_db_drift and db_commit and base_sha and db_commit != base_sha:
        if (drift_list := _diff_names(repo, db_commit, base_sha, check=False)) is not None:
            meta_obj["drift"] = max(1, len(drift_list))
            meta_obj["drift_changed_files"] = drift_list
    return meta_obj


def _replay_one(
    repo: Path,
    sha: str,
    out_dir: Path,
    coverage_db: Optional[str] = None,
    native_mode: str = "off",
    db_commit: Optional[str] = None,
    check_db_drift: bool = False,
    *,
    is_range: bool = False,
) -> tuple[str, str, list[str], str, dict, bool]:
    base_sha, tip_sha = _resolve_commit_pair(repo, sha)
    subject = _git(repo, "log", "-1", "--pretty=%s", tip_sha).stdout.strip()
    label, pr_url = (
        (
            f"range-{base_sha[:8]}-{tip_sha[:8]}",
            f"range {sha} (base={base_sha[:8]}, tip={tip_sha[:8]})",
        )
        if is_range
        else _resolve_pr(subject, tip_sha)
    )
    files, diffs = _collect_pair_files_and_diffs(repo, base_sha, tip_sha)
    tests_only = _is_tests_only(files)
    pr_dir = _prep_pr_dir(out_dir, label)
    if not files:
        result: dict = {"_error": "no files changed"}
    else:
        payload: dict = {"changed_files": files, "diffs": diffs}
        if base_sha:
            payload["base_commit"] = base_sha
        if tip_sha:
            payload["head_commit"] = tip_sha
        meta_obj = (
            _build_replay_meta(repo, coverage_db, base_sha, tip_sha, db_commit, check_db_drift)
            if coverage_db
            else None
        )
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td) / "wt"
            _git(repo, "worktree", "add", "--detach", str(wt), tip_sha)
            try:
                shared_out = wt / "cbts_test_db"
                result = _run_cbts(
                    payload,
                    wt / TEST_DB_REL,
                    wt / GROOVY_REL,
                    wt,
                    coverage_db=coverage_db,
                    native_mode=native_mode,
                    coverage_db_meta_obj=meta_obj,
                )
                if shared_out.exists():
                    for yml in shared_out.glob("*.yml"):
                        shutil.copy2(yml, pr_dir / yml.name)
            finally:
                _git(repo, "worktree", "remove", "--force", str(wt), check=False)
    (pr_dir / "summary.txt").write_text(
        _fmt_summary(pr_url, tip_sha, subject, files, result, tests_only, base_sha=base_sha)
    )
    return label, pr_url, files, subject, result, tests_only


def _replay_range(
    repo: Path,
    range_expr: str,
    out_dir: Path,
    coverage_db: Optional[str] = None,
    native_mode: str = "off",
    db_commit: Optional[str] = None,
    check_db_drift: bool = False,
) -> tuple[str, str, list[str], str, dict, bool]:
    return _replay_one(
        repo,
        range_expr,
        out_dir,
        coverage_db=coverage_db,
        native_mode=native_mode,
        db_commit=db_commit,
        check_db_drift=check_db_drift,
        is_range=True,
    )


def _write_index(
    out_dir: Path,
    rows: list[tuple[str, str, list[str], str, dict, bool]],
    ref: str,
    window: int,
    filter_mode: str,
    range_expr: Optional[str] = None,
) -> dict[Optional[str], int]:
    counts: dict[Optional[str], int] = {}
    compat_counts: dict[str, int] = {}
    decline_counts: dict[str, int] = {}
    for *_, result, _ in rows:
        scope = result.get("scope") if "_error" not in result else "ERROR"
        counts[scope] = counts.get(scope, 0) + 1
        comp = result.get("coverage_compatibility") or "not_attempted"
        compat_counts[comp] = compat_counts.get(comp, 0) + 1
        cat = result.get("coverage_decline_category") or "none"
        decline_counts[cat] = decline_counts.get(cat, 0) + 1

    header = (
        [
            f"Range: `{range_expr}` (cumulative diff), all stage candidates.",
            "Replayed as a single cumulative CBTS run.",
        ]
        if range_expr
        else [
            f"Source ref: `{ref}` (last {window} commits), all stage candidates.",
            f"Filter: `{filter_mode}` — replayed commits: **{len(rows)}**",
        ]
    )

    def _sort_key(row):
        return (
            (0, int(row[0][3:]))
            if row[0].startswith("pr-") and row[0][3:].isdigit()
            else (1, row[0])
        )

    lines = [
        "# CBTS dry-run results",
        "",
        *header,
        "",
        "| Label | Scope | Stages | YAMLs | Sanity | Perf | Files | PR | Subject |",
        "|---|---|---|---|---|---|---|---|---|",
        *(
            _index_row(lbl, url, fls, subj, res)
            for lbl, url, fls, subj, res, _ in sorted(rows, key=_sort_key)
        ),
    ]
    for title, dist in (
        ("Scope distribution", counts),
        ("Coverage compatibility distribution", compat_counts),
        ("Coverage decline distribution", decline_counts),
    ):
        lines.extend(["", f"## {title}", ""])
        for k, n in sorted(dist.items(), key=lambda kv: -kv[1]):
            lines.append(f"- {k or 'None (fallback)'}: {n}")
    (out_dir / "INDEX.md").write_text("\n".join(lines) + "\n")
    return counts


def _positive_int(_ctx, _param, value):
    if value is not None and value <= 0:
        raise click.BadParameter(f"expected positive integer (>= 1), got {value}")
    return value


@click.command("dryrun", context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--ref", default="upstream/main", help="git ref to walk (default: upstream/main)")
@click.option(
    "--window", type=int, default=500, callback=_positive_int, help="commits back from --ref (>= 1)"
)
@click.option(
    "--filter",
    "filter_mode",
    type=click.Choice(["tests-only", "all"]),
    default="tests-only",
    help="commit filter",
)
@click.option(
    "--limit",
    type=int,
    default=None,
    callback=_positive_int,
    help="cap commits after filter (>= 1)",
)
@click.option("--sha", "shas_arg", multiple=True, help="replay specific SHA (repeatable)")
@click.option("--range", "range_expr", default=None, help="replay cumulative diff of a git range")
@click.option("--coverage-db", default=None, help="path to cbts_touchmap.sqlite")
@click.option(
    "--native-mode",
    type=click.Choice(["off", "enabled"]),
    default="off",
    help="forward --native-mode",
)
@click.option("--check-db-drift", is_flag=True, help="enforce db_commit..base_commit drift check")
@click.option("--out", default="cbts_dryrun", help="output directory")
@click.option("--repo-root", default=str(DEFAULT_REPO_ROOT), help="TRT-LLM repo root")
@click.option("--keep-stale", is_flag=True, help="keep existing pr-*/sha-* dirs in --out")
def main(**kw):
    """CBTS dry-run debug tool."""
    kw["shas_arg"] = list(kw["shas_arg"])
    sys.exit(_run(**kw))


def _record_missing_parent_error(
    repo: Path, out_dir: Path, sha: str, err_detail: str
) -> tuple[str, str, list[str], str, dict, bool]:
    subj_proc = _git(repo, "log", "-1", "--pretty=%s", sha, check=False)
    subject = subj_proc.stdout.strip() if subj_proc.returncode == 0 else sha
    label, pr_url = _resolve_pr(subject, sha)
    pr_dir = _prep_pr_dir(out_dir, label)
    result = {"_error": f"missing first parent for {sha[:12]}: {err_detail}"}
    (pr_dir / "summary.txt").write_text(_fmt_summary(pr_url, sha, subject, [], result, False))
    return label, pr_url, [], subject, result, False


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
    native_mode: str = "off",
    check_db_drift: bool = False,
) -> int:
    repo = Path(repo_root).resolve()
    if not (repo / GROOVY_REL).exists():
        print(f"error: --repo-root does not look like a TRT-LLM checkout: {repo}", file=sys.stderr)
        return 2

    db_commit: Optional[str] = None
    if coverage_db:
        print(f"coverage tier ON (merged with rules) via {coverage_db}", file=sys.stderr)
        try:
            from cbts.coverage.selection.touch_db import TouchDB

            with TouchDB.open(coverage_db) as tdb:
                db_commit = tdb.collection_commit()
        except Exception:  # noqa: BLE001
            db_commit = None
    else:
        print(
            "coverage tier OFF (rules only); pass --coverage-db <path> to enable Tier 2.",
            file=sys.stderr,
        )

    _git(repo, "worktree", "prune", check=False)
    out_dir = Path(out) if Path(out).is_absolute() else (Path.cwd() / out).resolve()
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
                native_mode=native_mode,
                db_commit=db_commit,
                check_db_drift=check_db_drift,
            )
        except subprocess.CalledProcessError as e:
            print(f"git error: {e.stderr.strip()}", file=sys.stderr)
            return 1
        rows.append(row)
        print(
            f"  {row[0]}: {row[4].get('scope', 'ERROR') if '_error' not in row[4] else 'ERROR'}",
            file=sys.stderr,
        )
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
                        err_msg = e.stderr.strip() or "missing parent at root or shallow boundary"
                        print(
                            f"  {s[:8]}: missing parent ({err_msg}); continuing window",
                            file=sys.stderr,
                        )
                        rows.append(_record_missing_parent_error(repo, out_dir, s, err_msg))
            else:
                shas = all_shas
            shas = shas[:limit] if limit is not None else shas
            lim_note = f", limit={limit}" if limit else ""
            print(
                f"Window: last {window} commits on {ref} → {len(shas)} commits after filter={filter_mode}{lim_note}",
                file=sys.stderr,
            )
        for sha in shas:
            try:
                row = _replay_one(
                    repo,
                    sha,
                    out_dir,
                    coverage_db,
                    native_mode=native_mode,
                    db_commit=db_commit,
                    check_db_drift=check_db_drift,
                )
            except subprocess.CalledProcessError as e:
                err_msg = e.stderr.strip() or "missing parent at root or shallow boundary"
                print(
                    f"  {sha[:8]}: missing parent or git error ({err_msg}); continuing",
                    file=sys.stderr,
                )
                rows.append(_record_missing_parent_error(repo, out_dir, sha, err_msg))
                continue
            rows.append(row)
            print(
                f"  {row[0]}: {row[4].get('scope', 'ERROR') if '_error' not in row[4] else 'ERROR'}",
                file=sys.stderr,
            )

    counts = _write_index(out_dir, rows, ref, window, filter_mode, range_expr=range_expr)
    print(
        f"\nDone. Output: {out_dir}\nScopes: {dict(sorted(counts.items(), key=lambda kv: -kv[1]))}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    main()
