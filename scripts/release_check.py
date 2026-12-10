#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import argparse
import os
import re
import shlex
import subprocess as sp
import sys
import time

# These hooks read a commit range instead of changed files or all files,
# so each one would be skipped on the file-selecting command and
# run afterward on its own command. Add a hook id here when it needs the same treatment.
# Only be in effect when args.diff_base and args.diff_head are set
REF_RANGE_HOOKS = ("validate-l0-test-db", )


def run_cmd(cmd):
    """Run a command and return output, raising error by default if command fails."""
    print(f"Running command: {cmd}")
    result = sp.run(cmd,
                    shell=True,
                    stdout=sp.PIPE,
                    text=True,
                    stderr=sp.STDOUT)
    if result.returncode != 0:
        print(f"Failing command output:\n{result.stdout}")
        sys.exit(1)
    return result


def run_precommit_with_timing(cmd):
    """Run pre-commit with timing information for each hook.

    Args:
        cmd: Command as a list of arguments (passed directly to Popen
             without shell=True, avoiding ARG_MAX limits).
    """

    print("Running pre-commit checks with performance monitoring...")
    print("=" * 80)
    print(f"Command: {' '.join(cmd[:10])}{'...' if len(cmd) > 10 else ''}")

    # Track hook execution times
    # Since hooks run sequentially, we can estimate each hook's duration
    # by tracking when each hook result appears
    hook_timings = []  # List of (hook_name, start_time, end_time, status)
    last_hook_end_time = None
    total_start_time = time.time()

    # Pattern to match hook result lines like "isort....................................................................Passed"
    # or "isort....................................................................Failed"
    hook_result_pattern = re.compile(r'^([^\.]+)\.+(\w+)$')

    # Use Popen with shell=False to pass args directly (no ARG_MAX issue)
    process = sp.Popen(cmd,
                       stdout=sp.PIPE,
                       stderr=sp.STDOUT,
                       text=True,
                       bufsize=1,
                       universal_newlines=True)

    output_lines = []
    for line in process.stdout:
        output_lines.append(line)
        line_stripped = line.strip()

        # Check if this is a hook result line (e.g., "isort........Passed")
        match = hook_result_pattern.match(line_stripped)
        if match:
            hook_name = match.group(1).strip()
            status = match.group(2)
            hook_end_time = time.time()

            # Estimate start time: use last hook's end time, or total start time for first hook
            if last_hook_end_time is None:
                hook_start_time = total_start_time
            else:
                hook_start_time = last_hook_end_time

            hook_timings.append(
                (hook_name, hook_start_time, hook_end_time, status))
            last_hook_end_time = hook_end_time

            print(line, end='')  # Print the original line
        else:
            # Print other lines normally
            print(line, end='')

    # Wait for process to complete
    returncode = process.wait()
    total_time = time.time() - total_start_time

    # Calculate and print timing summary
    print("\n" + "=" * 80)
    print("PRE-COMMIT PERFORMANCE SUMMARY")
    print("=" * 80)
    print(
        f"Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)"
    )

    # Calculate durations and sort by duration (descending) to identify slowest hooks
    hook_durations = []
    for hook_name, start_time, end_time, status in hook_timings:
        duration = end_time - start_time
        hook_durations.append((hook_name, duration, status))

    # Sort by duration (longest first)
    hook_durations.sort(key=lambda x: x[1], reverse=True)

    print(
        f"\nHook execution timing (sorted by duration, {len(hook_durations)} hooks total):"
    )
    print(f"{'Hook Name':<50} {'Duration (seconds)':<25} {'Status':<15}")
    print("-" * 90)
    for hook_name, duration, status in hook_durations:
        duration_str = f"{duration:.2f} ({duration/60:.2f} min)"
        print(f"{hook_name:<50} {duration_str:<25} {status:<15}")

    # Show top 5 slowest hooks
    if len(hook_durations) > 0:
        print(f"\nTop 5 slowest hooks:")
        for i, (hook_name, duration,
                status) in enumerate(hook_durations[:5], 1):
            print(
                f"  {i}. {hook_name}: {duration:.2f}s ({duration/60:.2f} min)")

    print("=" * 80)

    if returncode != 0:
        print(f"\nPre-commit checks failed with return code {returncode}")
        # Print full output for debugging
        print("\nFull output:")
        print(''.join(output_lines))
        sys.exit(1)

    # Create a result-like object for compatibility
    class Result:

        def __init__(self, returncode, stdout):
            self.returncode = returncode
            self.stdout = stdout

    return Result(returncode, ''.join(output_lines))


def skip_adding(existing, hook_ids):
    """``SKIP`` with ``hook_ids`` added, leaving any ids already there."""
    skipped = [
        part.strip() for part in (existing or "").split(",") if part.strip()
    ]
    for hook_id in hook_ids:
        if hook_id not in skipped:
            skipped.append(hook_id)
    return ",".join(skipped)


def handle_check_failure(error_msg):
    """Handle check failures with consistent messaging."""
    print(f"\nError: {error_msg}")
    print(
        "Please refer to our coding style guidelines at: https://github.com/NVIDIA/TensorRT-LLM/blob/main/CONTRIBUTING.md#coding-style to fix this issue"
    )
    sys.exit(1)


def main():
    # Parse command line arguments
    # Usage:
    #   All files:         python release_check.py -a
    #   Changed files:     python release_check.py --files-from changed_files.txt
    #   Diff range based:  python release_check.py --diff-base BASE --diff-head HEAD
    parser = argparse.ArgumentParser(description="Release Check")
    parser.add_argument(
        "-a",
        "--all-files",
        action="store_true",
        help="Run pre-commit on all files",
    )
    parser.add_argument(
        "--files-from",
        default=None,
        help=
        "Path to a file containing the list of changed files (one per line)",
    )
    parser.add_argument(
        "--diff-base",
        default=None,
        help=("Base commit. With --diff-head, each range hook runs on this "
              "range in its own pre-commit command. Other hooks keep --files "
              "or --all-files."),
    )
    parser.add_argument(
        "--diff-head",
        default=None,
        help="End commit for range hooks. Requires --diff-base.",
    )

    args = parser.parse_args()
    if bool(args.diff_base) != bool(args.diff_head):
        parser.error("--diff-base and --diff-head must be given together")

    # Build pre-commit command as a list to avoid ARG_MAX limits with many files.
    base_cmd = ["pre-commit", "run", "--show-diff-on-failure", "--verbose"]
    precommit_commands = []
    if args.files_from:
        with open(args.files_from) as f:
            changed_files = [line.strip() for line in f if line.strip()]
        if changed_files:
            precommit_commands.append(
                (base_cmd + ["--files"] + changed_files, bool(args.diff_base)))
            print(
                f"=== Running pre-commit on {len(changed_files)} changed file(s) ==="
            )
            for cf in changed_files[:20]:
                print(f"  {cf}")
            if len(changed_files) > 20:
                print(f"  ... and {len(changed_files) - 20} more")
        else:
            print("=== No changed files found for general pre-commit hooks ===")
            if not args.diff_base:
                return
    elif args.all_files:
        precommit_commands.append(
            (base_cmd + ["--all-files"], bool(args.diff_base)))
        print("=== Running pre-commit on ALL files ===")
    else:
        # Default: all files (backward compatible)
        precommit_commands.append(
            (base_cmd + ["--all-files"], bool(args.diff_base)))
        print("=== No arguments specified, running pre-commit on ALL files ===")

    # pre-commit selects files from --from-ref/--to-ref ahead of --files and
    # --all-files, so each range hook stays on its own command.
    if args.diff_base:
        for hook_id in REF_RANGE_HOOKS:
            precommit_commands.append(([
                *base_cmd,
                hook_id,
                "--from-ref",
                args.diff_base,
                "--to-ref",
                args.diff_head,
            ], False))
            print(f"=== Running {hook_id} on the diff "
                  f"{args.diff_base}..{args.diff_head} ===")

    # Install relevant packages from requirements-dev.txt
    deps = ["pre-commit", "bandit", "pyrefly", "pytest", "tomli"]
    with open("requirements-dev.txt") as f:
        reqs = f.readlines()
    reqs_to_install = [
        selected_line for dep in deps for selected_line in [
            line.strip() for line in reqs
            if re.match(rf"^{re.escape(dep)}(?:\[|[<>=!~;\s]|$)", line)
        ]
    ]
    run_cmd(shlex.join(["python3", "-m", "pip", "install", *reqs_to_install]))

    # Install pre-commit hooks
    run_cmd("pre-commit install")

    # The file command also selects a range hook when one of its files changed.
    # Skip those hooks there. Without the range they diff HEAD, which on CI is the
    # merge commit and contains no pull-request changes. Each later command runs one.
    previous_skip = os.environ.get("SKIP")
    precommit_failed = False
    try:
        for command, skip_range_hooks in precommit_commands:
            if skip_range_hooks:
                os.environ["SKIP"] = skip_adding(previous_skip, REF_RANGE_HOOKS)
            elif previous_skip is None:
                os.environ.pop("SKIP", None)
            else:
                os.environ["SKIP"] = previous_skip
            try:
                run_precommit_with_timing(command)
            except SystemExit:
                precommit_failed = True
    finally:
        if previous_skip is None:
            os.environ.pop("SKIP", None)
        else:
            os.environ["SKIP"] = previous_skip

    # Run bandit security checks
    bandit_output = run_cmd(
        "bandit --configfile scripts/bandit.yaml -r tensorrt_llm").stdout
    print(f"Bandit output:\n{bandit_output}")

    # Check bandit results
    if "Total lines skipped (#nosec): 0" not in bandit_output:
        handle_check_failure("Found #nosec annotations in code")

    if "Issue:" in bandit_output:
        handle_check_failure("Bandit found security issues")

    if precommit_failed:
        handle_check_failure("pre-commit checks failed")

    print("pre-commit and bandit checks passed")


if __name__ == "__main__":
    main()
