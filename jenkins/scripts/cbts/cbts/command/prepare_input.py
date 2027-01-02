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
"""Prepare `cbts_input.json` from pinned git commits or shallow-clone API fallback."""

from __future__ import annotations

import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import click

from cbts.command.main import needed_diff_patterns
from cbts.coverage.selection.native_file_selector import CMD_NATIVE_MODE, NATIVE_MODES

EXIT_OK = 0
EXIT_DEFER_HEAD_MISMATCH = 2
EXIT_NEED_API_FALLBACK = 3
_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_HUNK_MARKER_RE = re.compile(r"(?m)^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")


def matches_any_needed_pattern(file_path: str, patterns: Iterable[str]) -> bool:
    for pat in patterns:
        if fnmatch.fnmatchcase(file_path, pat) or (
            pat.startswith("**/") and fnmatch.fnmatchcase(file_path, pat[3:])
        ):
            return True
    return False


def _git_out(repo_root: Path, *args: str) -> tuple[int, bytes]:
    proc = subprocess.run(["git", *args], cwd=str(repo_root), capture_output=True, check=False)
    return proc.returncode, proc.stdout


def prepare_cbts_input(
    repo_root: Path,
    *,
    out_path: Path,
    native_mode: str = CMD_NATIVE_MODE,
    pinned_head: str = "",
    pinned_base: str = "",
    target_branch: str = "main",
    fallback_changed_files: Sequence[str] | None = None,
    fallback_diffs: Mapping[str, str] | None = None,
    fallback_plan_out: Path | None = None,
) -> int:
    """Build `cbts_input.json` from local git or finalize/plan shallow-clone API fallback."""
    pats = needed_diff_patterns(native_mode)
    head = pinned_head.strip()
    base = pinned_base.strip()
    tgt_branch = target_branch.strip() or "main"
    is_pinned = bool(_SHA40_RE.match(head))
    has_explicit_base_sha = bool(_SHA40_RE.match(base))
    resolved_base = ""

    if is_pinned:
        rc_h, raw_h = _git_out(repo_root, "rev-parse", "HEAD")
        checked_head = raw_h.decode("utf-8", "replace").strip() if rc_h == 0 else ""
        if checked_head and checked_head.lower() != head.lower():
            click.echo(
                f"CBTS: deferring — checked-out HEAD {checked_head[:10]} "
                f"differs from pinned PR head {head.lower()[:10]}"
            )
            return EXIT_DEFER_HEAD_MISMATCH
        base_ref = base if has_explicit_base_sha else f"origin/{tgt_branch}"
        rc_mb, raw_mb = _git_out(repo_root, "merge-base", "--end-of-options", base_ref, head)
        mb_str = raw_mb.decode("utf-8", "replace").strip() if rc_mb == 0 else ""
        if _SHA40_RE.match(mb_str):
            resolved_base = mb_str.lower()

    if (
        fallback_diffs is None
        and is_pinned
        and resolved_base
        and (has_explicit_base_sha or fallback_changed_files is None)
    ):
        rc_cat, _ = _git_out(repo_root, "cat-file", "-e", f"{resolved_base}^{{commit}}")
        if rc_cat == 0:
            rc_nm, raw_f = _git_out(
                repo_root,
                "--literal-pathspecs",
                "diff",
                "--no-renames",
                "--name-only",
                "-z",
                resolved_base,
                head.lower(),
            )
            if rc_nm == 0:
                files = [p.decode("utf-8", "surrogateescape") for p in raw_f.split(b"\x00") if p]
                diffs: dict[str, str] = {}
                local_diff_ok = True
                for fp in files:
                    if matches_any_needed_pattern(fp, pats):
                        rc_d, raw_d = _git_out(
                            repo_root,
                            "--literal-pathspecs",
                            "diff",
                            "--no-renames",
                            resolved_base,
                            head.lower(),
                            "--",
                            fp,
                        )
                        if rc_d != 0:
                            local_diff_ok = False
                            break
                        try:
                            txt = raw_d.decode("utf-8", "strict")
                        except UnicodeDecodeError:
                            return EXIT_DEFER_HEAD_MISMATCH
                        diffs[fp] = txt if _HUNK_MARKER_RE.search(txt) is not None else ""
                if local_diff_ok:
                    payload: dict[str, object] = {
                        "changed_files": files,
                        "diffs": diffs,
                        "base_commit": resolved_base,
                        "head_commit": head.lower(),
                    }
                    out_path.write_text(json.dumps(payload), encoding="utf-8")
                    return EXIT_OK
                if fallback_changed_files is None and fallback_plan_out is None:
                    return 1

    if fallback_changed_files is None:
        if fallback_plan_out is not None:
            fallback_plan_out.write_text(
                json.dumps(
                    {
                        "files_needing_diff": [],
                        "need_changed_files": True,
                        "resolved_base": resolved_base if has_explicit_base_sha else "",
                    }
                ),
                encoding="utf-8",
            )
            return EXIT_NEED_API_FALLBACK
        return 1

    if fallback_changed_files is not None and (
        isinstance(fallback_changed_files, (str, bytes, Mapping))
        or not isinstance(fallback_changed_files, Sequence)
        or not all(isinstance(fp, str) for fp in fallback_changed_files)
    ):
        click.echo("CBTS: fallback changed_files must be a list of file path strings", err=True)
        return 1
    changed_list = list(fallback_changed_files or ())
    files_needing_diff = [fp for fp in changed_list if matches_any_needed_pattern(fp, pats)]
    if fallback_diffs is None and files_needing_diff and fallback_plan_out is not None:
        fallback_plan_out.write_text(
            json.dumps(
                {
                    "files_needing_diff": files_needing_diff,
                    "resolved_base": resolved_base if has_explicit_base_sha else "",
                }
            ),
            encoding="utf-8",
        )
        return EXIT_NEED_API_FALLBACK

    if fallback_diffs is not None and (
        not isinstance(fallback_diffs, Mapping)
        or not all(
            isinstance(k, str) and (v is None or isinstance(v, str))
            for k, v in fallback_diffs.items()
        )
    ):
        click.echo("CBTS: fallback diffs must map file path strings to patch strings", err=True)
        return 1
    raw_map = dict(fallback_diffs or {})
    if any(fp not in raw_map for fp in files_needing_diff):
        click.echo("CBTS: fallback diffs missing required changed file entry", err=True)
        return 1
    fb_diffs = {fp: str(raw_map.get(fp) or "") for fp in files_needing_diff}
    fb_payload: dict[str, object] = {
        "changed_files": changed_list,
        "diffs": fb_diffs,
    }
    if is_pinned:
        fb_payload["head_commit"] = head.lower()
        if resolved_base and (has_explicit_base_sha or fallback_changed_files is None):
            fb_payload["base_commit"] = resolved_base
    out_path.write_text(json.dumps(fb_payload), encoding="utf-8")
    return EXIT_OK


@click.command("prepare-input", context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--repo-root",
    default=Path("."),
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Repository root directory.",
)
@click.option(
    "--out",
    "out_path",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output path for `cbts_input.json`.",
)
@click.option(
    "--native-mode",
    type=click.Choice(NATIVE_MODES),
    default=CMD_NATIVE_MODE,
    show_default=True,
)
@click.option("--pinned-head", default="", help="Pinned PR head commit SHA (`gitlabCommit`).")
@click.option(
    "--pinned-base",
    default="",
    help="Pinned target branch commit SHA (`BASE_COMMIT` / `gitlabTargetBranchCommit`).",
)
@click.option(
    "--target-branch",
    default="main",
    show_default=True,
    help="Target branch name when `--pinned-base` is not a 40-hex commit SHA.",
)
@click.option(
    "--changed-files-json",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="JSON list of API-discovered changed files for shallow-clone fallback.",
)
@click.option(
    "--fallback-diffs-json",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="JSON map of `{file: diff}` fetched from GitHub API when local git lacks base commit.",
)
@click.option(
    "--fallback-plan-out",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write `{files_needing_diff, resolved_base}` and exit 3 when API diffs must be fetched.",
)
def main(
    repo_root: Path,
    out_path: Path,
    native_mode: str,
    pinned_head: str,
    pinned_base: str,
    target_branch: str,
    changed_files_json: Path | None,
    fallback_diffs_json: Path | None,
    fallback_plan_out: Path | None,
) -> None:
    """Prepare `cbts_input.json` from local git or shallow-clone API fallback."""
    fb_files = (
        json.loads(changed_files_json.read_text(encoding="utf-8"))
        if changed_files_json is not None
        else None
    )
    if changed_files_json is not None and (
        not isinstance(fb_files, list) or not all(isinstance(x, str) for x in fb_files)
    ):
        click.echo("CBTS: --changed-files-json must contain a JSON list of strings", err=True)
        raise SystemExit(1)
    fb_diffs = (
        json.loads(fallback_diffs_json.read_text(encoding="utf-8"))
        if fallback_diffs_json is not None
        else None
    )
    if fallback_diffs_json is not None and (
        not isinstance(fb_diffs, dict)
        or not all(
            isinstance(k, str) and (v is None or isinstance(v, str)) for k, v in fb_diffs.items()
        )
    ):
        click.echo(
            "CBTS: --fallback-diffs-json must contain a JSON object mapping paths to strings",
            err=True,
        )
        raise SystemExit(1)
    rc = prepare_cbts_input(
        repo_root,
        out_path=out_path,
        native_mode=native_mode,
        pinned_head=pinned_head,
        pinned_base=pinned_base,
        target_branch=target_branch,
        fallback_changed_files=fb_files,
        fallback_diffs=fb_diffs,
        fallback_plan_out=fallback_plan_out,
    )
    if rc != 0:
        sys.exit(rc)
