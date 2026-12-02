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
"""`cbts.command coverage selection native-explain` CLI command."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from cbts.command.native_common import native_impact_lines, use_native_inputs
from cbts.coverage.selection.native_change_analysis import (
    ANALYSED,
    JIT_SOURCE,
    MODELING_V2,
    NATIVE_SOURCE_SUFFIXES,
    classify_native_path,
    is_lfs_pointer_text,
    is_native_path,
    parse_cpp,
)
from cbts.coverage.selection.native_checkout import NativeCheckout
from cbts.coverage.selection.native_prebuilt import git_paths, run_git
from cbts.coverage.selection.native_selection import NATIVE_ENABLED, NATIVE_MODES
from cbts.coverage.selection.selector import CoverageSelector
from cbts.coverage.selection.touch_db import TouchDB


@click.command("native-explain")
@click.option("--repo-root", default=".", help="Repository root.")
@click.option("--commit", default="HEAD", help="Git commit to explain.")
@click.option("--coverage-db", default=None, help="Optional TouchDB path.")
@click.option(
    "--native-mode",
    type=click.Choice([m for m in NATIVE_MODES if m != "off"]),
    default=NATIVE_ENABLED,
)
@click.option("--audit", is_flag=True, help="Parse all tracked C/C++ files and exit 1 on failure.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON output.")
def main(
    repo_root: str,
    commit: str,
    coverage_db: str | None,
    native_mode: str,
    audit: bool,
    as_json: bool,
) -> None:
    """Explain CBTS Native selection for a commit or audit C/C++ parsing across the repo."""
    root = Path(repo_root).resolve()
    if audit:
        checkout = NativeCheckout(root)
        failures: list[str] = []
        for path in sorted(checkout.tracked_files):
            if (
                is_native_path(path)
                and path.endswith(NATIVE_SOURCE_SUFFIXES)
                and classify_native_path(path).kind in (ANALYSED, MODELING_V2, JIT_SOURCE)
            ):
                src = checkout.read(path)
                if src and not is_lfs_pointer_text(src):
                    cf = parse_cpp(src, path=path)
                    if cf.limitation:
                        failures.append(f"{path}: {cf.limitation}")
        for f in failures:
            print(f, file=sys.stderr)
        sys.exit(1 if failures else 0)

    all_files = git_paths(["show", "--name-only", "--format=", commit], root)
    files = [f for f in all_files if is_native_path(f)]
    diffs = {f: run_git(["diff", f"{commit}^", commit, "--", f], root) for f in files}
    with use_native_inputs(coverage_db):
        db = TouchDB.open(coverage_db) if coverage_db else None
        selector = CoverageSelector(db, root, native_mode=native_mode)  # type: ignore[arg-type]
        if commit != "HEAD":
            co = selector._ensure_native_tools()[0].checkout
            for f in files:
                co._source_cache[f] = run_git(["show", f"{commit}:{f}"], root)
        impacts = selector.native_impact(files, diffs, set(all_files))
    if as_json:
        print(json.dumps([impacts[f].to_json() for f in sorted(impacts)], indent=2))
    else:
        for f in sorted(impacts):
            for line in native_impact_lines(impacts[f]):
                print(line)
