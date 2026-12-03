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
"""Build pytest commands for isolated runs, reruns, and narrowed Phase-2 targets."""

import os
import re
import shlex
from pathlib import Path

# Wrapper module that executes unittest/* entries; keep in sync with
# tests/integration/defs/test_list_parser.py and ci_test_runner/render.py.
_UNITTEST_WRAPPER_FILE = "test_unittests.py"

# Pytest options that consume the following token when written without '='.
# Skipping their values avoids mistaking an option argument for a positional target.
_VALUE_TAKING_OPTIONS = frozenset(
    {
        "-c",
        "-k",
        "-m",
        "-n",
        "-o",
        "-p",
        "-W",
        "--rootdir",
        "--confcutdir",
        "--basetemp",
        "--junitxml",
        "--junit-prefix",
        "--reruns",
        "--reruns-delay",
        "--timeout",
        "--timeout-method",
        "--durations",
        "--maxfail",
        "--log-level",
        "--log-format",
        "--ignore",
        "--ignore-glob",
        "--deselect",
        "--test-list",
        "--test-prefix",
        "--csv",
        "--output-dir",
        "--waives-file",
        "--splits",
        "--group",
        "--splitting-algorithm",
        "--durations-path",
        "--periodic-junit-xmlpath",
        "--s3-upload-path",
    }
)

# Leading NAME=value shell assignments, kept verbatim when rebuilding a command
# so values such as ${PYTHONPATH:-} still expand and stay assignments.
_ENV_ASSIGNMENT_RE = re.compile(
    r"""\s*[A-Za-z_][A-Za-z0-9_]*=(?:"[^"]*"|'[^']*'|[^\s"'])*(?=\s|$)"""
)


def rebuild_pytest_command(base_cmd, drop_patterns, append_args):
    """Drop args matching any prefix in drop_patterns, then append append_args.

    For tokens of the form ``--flag=value`` the single token is dropped; for
    ``--flag value`` the following value token is also dropped (when it does
    not look like another flag).

    Shell pipeline prefixes (e.g. ``unset VAR && ``) are preserved verbatim
    so that shlex.join does not quote ``&&`` into a literal argument.

    Args:
        base_cmd: The original pytest command string.
        drop_patterns: Argument prefixes to strip from base_cmd.
        append_args: Tokens to append after stripping (already individually
            shell-safe; quoting is handled by ``shlex.join``).

    Returns:
        Rebuilt pytest command string.
    """
    # Preserve shell prefix (everything before the last " && ") verbatim so
    # shlex.join never quotes && into '&&' and breaks the pipeline.
    shell_prefix = ""
    cmd_part = base_cmd
    if " && " in base_cmd:
        and_parts = base_cmd.split(" && ")
        shell_prefix = " && ".join(and_parts[:-1]) + " && "
        cmd_part = and_parts[-1]

    # Keep leading env assignments verbatim: shlex.join would quote a value like
    # PYTHONPATH=/x:${PYTHONPATH:-}, and bash then runs it as a command name.
    env_end = 0
    while match := _ENV_ASSIGNMENT_RE.match(cmd_part, env_end):
        env_end = match.end()
    shell_prefix += cmd_part[:env_end].strip() + " " if env_end else ""
    cmd_part = cmd_part[env_end:]

    parts = []
    tokens = shlex.split(cmd_part)
    skip_next = False
    for i, token in enumerate(tokens):
        if skip_next:
            skip_next = False
            continue
        if any(token.startswith(p) for p in drop_patterns):
            if "=" not in token and i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                skip_next = True
            continue
        parts.append(token)
    parts.extend(append_args)
    return shell_prefix + shlex.join(parts)


def build_rerun_command(base_cmd, test_list, xml_path, csv_path, reruns):
    """Build a rerun pytest command by stripping split/cov args and replacing test-list/output args.

    Args:
        base_cmd: The original pytest command string.
        test_list: Path to the rerun test list file.
        xml_path: Path for the rerun results XML.
        csv_path: Path for the rerun results CSV.
        reruns: Number of reruns (passed to --reruns flag).

    Returns:
        Modified pytest command string.
    """
    drop_patterns = [
        "--splitting-algorithm",
        "--splits",
        "--group",
        "--cov",
        "--test-list",
        "--csv",
        "--periodic-junit-xmlpath",
    ]
    append_args = [
        f"--test-list={test_list}",
        f"--csv={csv_path}",
        f"--periodic-junit-xmlpath={xml_path}",
    ]
    if reruns > 0:
        append_args.extend(["--reruns", str(reruns)])
    return rebuild_pytest_command(base_cmd, drop_patterns, append_args)


def extract_target_files(
    test_list_path: str | os.PathLike[str],
    working_dir: str | os.PathLike[str],
) -> list[str]:
    """Return unique existing test file paths referenced by a rendered test list.

    ``--test-list`` filters only after pytest collects every module under
    ``working_dir``. Passing the shard's unique test files positionally avoids
    importing unrelated suites (such as GPU/MPI modules during CPU stages).
    Returns an empty list if any entry cannot be mapped to an existing file so
    callers fall back to full discovery safely.
    """
    list_path = Path(test_list_path)
    if not list_path.is_file():
        return []
    files: list[str] = []
    seen: set[str] = set()
    base = Path(working_dir)
    for raw in list_path.read_text().splitlines():
        entry = raw.strip()
        if not entry:
            continue
        rel_path = (
            _UNITTEST_WRAPPER_FILE
            if entry.startswith("unittest/")
            else entry.split("::", 1)[0].strip().split()[0]
        )
        if not rel_path or not (base / rel_path).is_file():
            return []
        if rel_path not in seen:
            seen.add(rel_path)
            files.append(rel_path)
    return files


def _extract_positional_targets(tokens: list[str]) -> list[str]:
    """Return positional pytest target tokens, skipping options and their values."""
    positionals: list[str] = []
    skip_next = False
    after_double_dash = False
    for tok in tokens:
        if after_double_dash:
            positionals.append(tok)
            continue
        if skip_next:
            skip_next = False
            continue
        if tok == "--":
            after_double_dash = True
            continue
        if tok.startswith("-"):
            if "=" not in tok and tok in _VALUE_TAKING_OPTIONS:
                skip_next = True
            continue
        positionals.append(tok)
    return positionals


def append_target_files(
    cmd: str,
    test_list_path: str | os.PathLike[str],
    working_dir: str | os.PathLike[str],
) -> str:
    """Append unique target files from ``test_list_path`` unless already covered in ``cmd``."""
    targets = extract_target_files(test_list_path, working_dir)
    if not targets:
        return cmd
    cmd_part = cmd.split(" && ")[-1]
    env_end = 0
    while match := _ENV_ASSIGNMENT_RE.match(cmd_part, env_end):
        env_end = match.end()
    tokens = shlex.split(cmd_part[env_end:])
    base = Path(working_dir).resolve()
    covered: list[tuple[Path, bool]] = []
    for tok in _extract_positional_targets(tokens[1:]):
        tok_path, sep, _ = tok.partition("::")
        if tok_path:
            covered.append(((base / tok_path).resolve(), bool(sep)))
    missing = [
        t
        for t in targets
        if not any(
            (target_path := (base / t).resolve()) == cov_path
            or (not has_nodeid and target_path.is_relative_to(cov_path))
            for cov_path, has_nodeid in covered
        )
    ]
    return f"{cmd} {shlex.join(missing)}" if missing else cmd


def build_isolated_command(base_cmd, test_list, xml_path, csv_path, stage_name):
    """Build an isolated test command by replacing test-list/output/prefix args.

    Args:
        base_cmd: The original pytest command string.
        test_list: Path to the single-test list file.
        xml_path: Path for the isolated results XML.
        csv_path: Path for the isolated results CSV.
        stage_name: Stage name passed as --test-prefix, so isolated results and
            unfinished_test.txt entries carry the same "<stage>/" prefix as regular runs.

    Returns:
        Modified pytest command string.
    """
    drop_patterns = ["--test-list", "--test-prefix", "--csv", "--periodic-junit-xmlpath"]
    append_args = [
        f"--test-list={test_list}",
        f"--test-prefix={stage_name}",
        f"--csv={csv_path}",
        f"--periodic-junit-xmlpath={xml_path}",
    ]
    return rebuild_pytest_command(base_cmd, drop_patterns, append_args)
