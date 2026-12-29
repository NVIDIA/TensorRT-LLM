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
"""Split the test-db list into this shard's regular and isolated tests."""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from . import SetupError

COLLECT_TIMEOUT_SECONDS = 1800
COLLECT_RETRIES = 2

# Same markers, in the same order, as kVALID_TEST_LIST_MARKERS in
# tests/integration/defs/test_list_parser.py.
_TEST_LIST_MARKERS = ("XFAIL", "SKIP", "UNSTABLE", "TIMEOUT")

# Env prefixes cleared for collection so it does not call MPI_Init (same
# prefixes as slurm_run.sh and trtllm-llmapi-launch).
_MPI_ENV_PREFIXES = ("PMI", "PMIX", "MPI", "OMPI", "SLURM", "UCX")


def _test_list_name(line):
    """Return the test name of a test list line, without its trailing marker."""
    for marker in _TEST_LIST_MARKERS:
        name, sep, _ = line.partition(f" {marker}")
        if sep:
            return name.strip()
    return line.strip()


def _find_test_list_line(test_name, lines):
    """Match the complete selector, including options, without trailing markers."""
    name = _test_list_name(test_name)
    return next((line for line in lines if _test_list_name(line) == name), None)


def _strip_isolation_marker(line):
    if "ISOLATION," in line:
        return line.replace("ISOLATION,", "").strip()
    if ",ISOLATION" in line:
        return line.replace(",ISOLATION", "").strip()
    return line.replace(" ISOLATION", "").strip()


def _collect_shard_tests(
    cleaned_file,
    working_dir,
    splits,
    group,
    durations_path,
    pytest_targets,
    output_dir,
    cbts_test_list=None,
    cbts_shard_result=None,
    split_by_model=True,
    follower_factor=None,
    residual=False,
):
    """Return the test ids that pytest-split assigns to this shard."""
    env = {
        k: v for k, v in os.environ.items() if not any(k.startswith(p) for p in _MPI_ENV_PREFIXES)
    }
    if residual:
        env["TRTLLM_RESIDUAL_COLLECTION"] = "1"
    collection_dir = Path(output_dir).resolve() / "collection"
    collect_cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "collect_pytest.py"),
        f"--log-dir={collection_dir}",
        f"--timeout-seconds={COLLECT_TIMEOUT_SECONDS}",
        f"--retries={COLLECT_RETRIES}",
        "--",
        "--collect-only",
        f"--test-list={cleaned_file}",
        "--quiet",
        f"--output-dir={collection_dir}",
    ]
    if split_by_model:
        # Keeps the tests of one model in one shard, back to back (tests/test_common/split_by_model.py).
        collect_cmd.extend(
            [
                f"--split-by-model-splits={splits}",
                f"--split-by-model-group={group}",
            ]
        )
        if follower_factor is not None:
            collect_cmd.append(f"--split-by-model-follower-factor={follower_factor:g}")
        if durations_path:
            collect_cmd.append(f"--split-by-model-durations={durations_path}")
    else:
        collect_cmd.extend(
            [
                "--splitting-algorithm=least_duration",
                f"--splits={splits}",
                f"--group={group}",
            ]
        )
        if durations_path:
            collect_cmd.append(f"--durations-path={durations_path}")
    if cbts_test_list:
        Path(cbts_shard_result).unlink(missing_ok=True)
        collect_cmd.extend(
            [
                f"--cbts-test-list={cbts_test_list}",
                f"--cbts-shard-result={cbts_shard_result}",
            ]
        )
    collect_cmd.extend(pytest_targets or [])
    print(f"Running: {shlex.join(collect_cmd)}")
    # The wrapper owns attempt deadlines, timeout-only retries, and process cleanup.
    result = subprocess.run(collect_cmd, cwd=working_dir, env=env)
    if result.returncode != 0:
        raise SetupError(f"pytest --collect-only failed with exit code {result.returncode}")

    output = (collection_dir / "output.txt").read_text().strip()
    print("<<<START_PYTEST_OUTPUT>>>")
    print(output)
    print("<<<END_PYTEST_OUTPUT>>>")

    # The shard's test ids follow the pytest-split "Running ..." line.
    shard_tests = []
    in_shard = False
    for line in output.split("\n"):
        if re.search(r"Running \d+ items in this shard", line) or re.search(
            r"\[pytest-split\] Running group", line
        ):
            in_shard = True
            continue
        if in_shard and "======================" in line:
            in_shard = False
            continue
        if in_shard and "::" in line:
            shard_tests.append(line.strip())
    if (
        residual
        and not shard_tests
        and "[split-by-model] Running 0 items in this shard" not in output
    ):
        raise SetupError("Collection did not confirm an empty residual shard")
    print(f"Filtering complete. shard_tests size: {len(shard_tests)}")
    return shard_tests


def render_test_list(
    test_db_list,
    working_dir,
    splits,
    group,
    durations_path=None,
    pytest_targets=None,
    output_dir=None,
    split_by_model=True,
    follower_factor=None,
):
    """Split the test-db list into this shard's regular and isolated test lists.

    Args:
        test_db_list: Path to the test-db rendered test list file.
        working_dir: Working directory for pytest (tests/integration/defs).
        splits: Total number of shards.
        group: This shard's group number (1-based).
        durations_path: Optional path to per-cluster .test_durations file for
            least_duration splitting. Falls back to the default .test_durations
            when None.
        output_dir: Stage result directory for collection logs; defaults to the list directory.
        pytest_targets: Optional positional pytest node IDs. --test-list filters
            after collection, so these keep collection from importing unrelated
            test modules.
        split_by_model: Keep the tests of one model in one shard, back to back. Every shard of a
            test list must pass the same value, since each shard computes the whole split.
        follower_factor: With split_by_model, the share of its recorded duration that a test
            following a test of its model counts; None keeps the split's default. Every shard of
            a test list must pass the same value.

    Returns:
        Tuple of (regular_list_path, isolate_list_path, regular_count, isolate_count,
        intentional_cbts_empty).

    Raises:
        SetupError: pytest collection failed or timed out.
    """
    cleaned_lines = []
    isolation_tests = []
    for line in Path(test_db_list).read_text().splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if "ISOLATION" in stripped:
            stripped = _strip_isolation_marker(stripped)
            isolation_tests.append(stripped)
        cleaned_lines.append(stripped)

    # Collection reads the list without ISOLATION markers.
    test_db_path = Path(test_db_list)
    cleaned_file = str(test_db_path.with_stem(test_db_path.stem + "_cleaned"))
    Path(cleaned_file).write_text("\n".join(cleaned_lines) + "\n" if cleaned_lines else "")
    print(f"Created cleaned testDBList: {cleaned_file} with {len(cleaned_lines)} lines")
    print(f"Original testDBList contains {len(isolation_tests)} tests with ISOLATION markers")

    regular_tests = []
    isolate_tests = []
    residual = Path(f"{test_db_list}.reuse").is_file()
    if residual and not cleaned_lines:
        return cleaned_file, cleaned_file, 0, 0, False
    cbts_test_list = Path(f"{test_db_list}.cbts")
    collection_output_dir = output_dir or os.path.dirname(test_db_list)
    cbts_shard_result = Path(collection_output_dir).resolve() / "collection" / "cbts-result.json"
    shard_tests = _collect_shard_tests(
        cleaned_file,
        working_dir,
        splits,
        group,
        durations_path,
        pytest_targets,
        collection_output_dir,
        cbts_test_list if cbts_test_list.is_file() else None,
        cbts_shard_result,
        split_by_model,
        follower_factor,
        residual=residual,
    )
    intentional_cbts_empty = False
    if cbts_test_list.is_file() and cbts_shard_result.is_file():
        try:
            counts = json.loads(cbts_shard_result.read_text())
        except (OSError, ValueError) as exc:
            raise SetupError(f"Cannot read CBTS shard result: {exc}") from exc
        if not isinstance(counts, dict):
            raise SetupError("CBTS shard result must contain collection counts")
        original_count = counts.get("original_count")
        intentional_cbts_empty = (
            counts.get("intentional_empty") is True
            and type(original_count) is int
            and original_count > 0
            and counts.get("selected_count") == 0
            and counts.get("removed_count") == original_count
            and not shard_tests
        )
    for test in shard_tests:
        trimmed = test.strip()
        if not trimmed:
            continue
        # test_unittests_v2[<test list line>] carries the line as its parameter.
        if trimmed.startswith("test_unittests.py::test_unittests_v2[") and trimmed.endswith("]"):
            trimmed = trimmed[trimmed.index("[") + 1 : trimmed.rindex("]")]

        # Every isolation test is also in cleaned_lines, so resolve the line
        # first and then check whether it needs isolation.
        line = _find_test_list_line(trimmed, cleaned_lines)
        if line is None:
            raise SetupError(f"Collected test has no matching list entry: {trimmed}")
        if line in isolation_tests:
            isolate_tests.append(line)
        else:
            regular_tests.append(line)

    regular_file = str(test_db_path.with_stem(test_db_path.stem + "_regular"))
    isolate_file = str(test_db_path.with_stem(test_db_path.stem + "_isolate"))
    Path(regular_file).write_text("\n".join(regular_tests) + "\n" if regular_tests else "")
    Path(isolate_file).write_text("\n".join(isolate_tests) + "\n" if isolate_tests else "")
    print(f"Created {regular_file} with {len(regular_tests)} regular tests")
    print(f"Created {isolate_file} with {len(isolate_tests)} isolate tests")

    return (
        regular_file,
        isolate_file,
        len(regular_tests),
        len(isolate_tests),
        intentional_cbts_empty,
    )
