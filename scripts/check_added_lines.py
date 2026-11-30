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
"""Prototype diff-based pre-commit check: only *added* lines are inspected.

Pre-existing violations are never reported, so a rule can be introduced
without cleaning up the repository first.

Diff range, in priority order:
  1. ``PRE_COMMIT_FROM_REF`` / ``PRE_COMMIT_TO_REF`` (exported by
     ``pre-commit run --from-ref A --to-ref B``). Uses ``git diff A...B``,
     i.e. the diff against the merge-base, like pre-commit's own file list.
  2. ``DIFF_BASE_REF`` and ``DIFF_HEAD_REF``: ``git diff BASE HEAD`` between
     those two commits. CI sets BASE to the PR fork point (the parent of the
     PR's first commit) and HEAD to the PR head, so the checked-out merge
     commit is not part of the diff.
  3. ``--base-ref REF`` or env ``DIFF_BASE_REF`` alone: ``git diff <merge-base
     REF HEAD>`` (working tree vs merge-base, so staged changes count too).
     Locally use ``--base-ref origin/main`` to check a whole branch before
     pushing.
  4. Default (local commit): ``git diff HEAD``. pre-commit stashes unstaged
     changes, so this is exactly the staged change.

Usage:
  python scripts/check_added_lines.py [--base-ref REF] FILE [FILE ...]

Suppress one line with a trailing ``# diffcheck: ignore``.
"""

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
IGNORE_MARKER = "diffcheck: ignore"


@dataclass(frozen=True)
class Rule:
    name: str
    path_re: re.Pattern
    line_re: re.Pattern
    message: str


RULES = [
    Rule(
        "no-print",
        re.compile(r"^tensorrt_llm/.*\.py$"),
        re.compile(r"(?<![\w.])print\("),
        "use the project logger instead of print() in library code",
    ),
    Rule(
        "no-breakpoint",
        re.compile(r"\.py$"),
        re.compile(r"\bbreakpoint\(\)|\bimport pdb\b|\bpdb\.set_trace\(\)"),
        "remove debugger statements",
    ),
]


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False)


def diff_spec() -> list[str]:
    """Return the git-diff revision arguments for the selected range."""
    from_ref = os.environ.get("PRE_COMMIT_FROM_REF")
    to_ref = os.environ.get("PRE_COMMIT_TO_REF")
    if from_ref and to_ref:
        return [f"{from_ref}...{to_ref}"]
    base_ref = os.environ.get("DIFF_BASE_REF") or ARGS.base_ref
    head_ref = os.environ.get("DIFF_HEAD_REF")
    if base_ref and head_ref:
        # Two commits, so the result does not depend on the checked-out tree.
        return [base_ref, head_ref]
    if base_ref:
        # Working tree vs merge-base: identical to REF...HEAD on a clean CI
        # checkout, but locally it also covers staged/uncommitted changes.
        merge_base = git("merge-base", base_ref, "HEAD")
        if merge_base.returncode != 0:
            raise RuntimeError(
                f"no merge-base between '{base_ref}' and HEAD; fetch the base "
                f"(and enough history) first, e.g. git fetch origin {base_ref}"
            )
        return [merge_base.stdout.strip()]
    return ["HEAD"]


def base_commit(spec: list[str]) -> str:
    """Return the full SHA of the commit the diff is taken against."""
    if "..." in spec[0]:
        # A...B diffs against merge-base(A, B).
        a, b = spec[0].split("...", 1)
        return git("merge-base", a, b).stdout.strip()
    # Single rev (merge-base SHA or HEAD): resolve it to a full SHA.
    return git("rev-parse", spec[0]).stdout.strip()


def added_lines(path: str, spec: list[str]) -> dict[int, str]:
    """Map new-side line number -> text for every line added in *path*."""
    tracked = git("ls-files", "--error-unmatch", "--", path).returncode == 0
    if not tracked:
        # Brand new, never-added file: every line counts as added.
        with open(path, encoding="utf-8", errors="replace") as f:
            return {i: line.rstrip("\n") for i, line in enumerate(f, 1)}

    diff = git("diff", "--no-ext-diff", "--no-renames", "--unified=0", *spec, "--", path)
    if diff.returncode != 0:
        # Fail closed: an unreadable diff must never look like a clean pass.
        raise RuntimeError(f"git diff failed for {path}: {diff.stderr.strip()}")

    result: dict[int, str] = {}
    new_lineno = 0
    for line in diff.stdout.splitlines():
        hunk = HUNK_RE.match(line)
        if hunk:
            new_lineno = int(hunk[1])
        elif line.startswith("+") and not line.startswith("+++"):
            result[new_lineno] = line[1:]
            new_lineno += 1
        # '-' lines and "\ No newline" markers do not advance the new side.
    return result


def main() -> int:
    global ARGS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-ref", help="diff REF...HEAD (ignored if PRE_COMMIT_FROM_REF set)")
    parser.add_argument("files", nargs="*")
    ARGS = parser.parse_args()

    try:
        spec = diff_spec()
    except RuntimeError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    print(f"[check_added_lines] diff range: git diff {' '.join(spec)}", file=sys.stderr)

    # Validate refs up front. A missing base (e.g. origin/main not fetched in a
    # shallow CI clone) must be an error, not a silent pass.
    for token in spec:
        for rev in token.replace("...", " ").split():
            if git("rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}").returncode != 0:
                print(
                    f"error: ref '{rev}' not found; fetch it first (e.g. git fetch origin {rev})",
                    file=sys.stderr,
                )
                return 2

    print(f"[check_added_lines] base commit: {base_commit(spec)}", file=sys.stderr)

    failures = 0
    for path in ARGS.files:
        rules = [r for r in RULES if r.path_re.search(path)]
        if not rules or not os.path.isfile(path):
            continue
        try:
            found = added_lines(path, spec)
        except RuntimeError as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        for lineno, text in found.items():
            if IGNORE_MARKER in text:
                continue
            for rule in rules:
                if rule.line_re.search(text):
                    print(f"{path}:{lineno}: [{rule.name}] {rule.message}\n    {text.strip()}")
                    failures += 1
    if failures:
        print(f"\n{failures} violation(s) on added lines.")
        return 1
    return 0


ARGS: argparse.Namespace

if __name__ == "__main__":
    sys.exit(main())
