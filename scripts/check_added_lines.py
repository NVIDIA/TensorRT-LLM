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
"""Prototype diff-based pre-commit check: print the diff, nothing else.

pre-commit exports the range given to ``pre-commit run --from-ref A --to-ref B``
as PRE_COMMIT_FROM_REF / PRE_COMMIT_TO_REF:
  * Set (PR CI): ``git diff A B``. The workflow uses the target-side parent as A
    and the PR merge commit as B.
  * Not set (local commit): ``git diff HEAD``. pre-commit stashes unstaged
    changes, so this is exactly the staged change.
  * ``--from-ref`` / ``--to-ref`` are the same range for a direct run, used
    when the environment variables are absent.

Usage:
  pre-commit run check-added-lines --from-ref A --to-ref B
  python scripts/check_added_lines.py [--from-ref A --to-ref B] FILE [FILE ...]
"""

import argparse
import os
import subprocess
import sys


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from-ref", help="range start; used when PRE_COMMIT_FROM_REF is unset")
    parser.add_argument("--to-ref", help="range end; used when PRE_COMMIT_TO_REF is unset")
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()

    from_ref = os.environ.get("PRE_COMMIT_FROM_REF") or args.from_ref
    to_ref = os.environ.get("PRE_COMMIT_TO_REF") or args.to_ref
    if bool(from_ref) != bool(to_ref):
        print("error: from-ref and to-ref must be given together", file=sys.stderr)
        return 2
    revs = [from_ref, to_ref] if from_ref and to_ref else ["HEAD"]
    print(f"[check_added_lines] diff range: git diff {' '.join(revs)}", file=sys.stderr)

    # A missing base (e.g. not fetched in a shallow CI clone) must be an
    # error, not a silent pass.
    resolved = {}
    for rev in revs:
        result = git("rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}")
        if result.returncode != 0:
            print(
                f"error: ref '{rev}' not found; fetch it first (e.g. git fetch origin {rev})",
                file=sys.stderr,
            )
            return 2
        resolved[rev] = result.stdout.strip()
    print(f"[check_added_lines] base commit: {resolved[revs[0]]}", file=sys.stderr)

    diff = git("diff", "--no-ext-diff", "--no-renames", *revs, "--", *args.files)
    if diff.returncode != 0:
        # Fail closed: an unreadable diff must never look like a clean pass.
        print(f"error: git diff failed: {diff.stderr.strip()}", file=sys.stderr)
        return 2
    sys.stdout.write(diff.stdout)
    # Always fail so the printed diff shows up in the CI log.
    return 1


if __name__ == "__main__":
    sys.exit(main())
