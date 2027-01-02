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
"""Run a CI stage's tests.

Renders the shard, runs the regular and isolated tests, reruns eligible
failures, and merges the results. Invoked from L0_Test.groovy (K8s pods and
SLURM agents) and slurm_run.sh (single-node sbatch); the work is done by the
ci_test_runner package.
"""

import argparse
import os
import shlex
import sys
import time
import traceback
from pathlib import Path

# ci_test_runner and test_rerun live next to this script; import them from here
# even when Python does not put the script's directory on sys.path (-P).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ci_test_runner import SetupError  # noqa: E402
from ci_test_runner.commands import append_target_files  # noqa: E402
from ci_test_runner.console import format_duration, print_banner  # noqa: E402
from ci_test_runner.durations import stage_family, write_stage_durations  # noqa: E402
from ci_test_runner.execution import (  # noqa: E402
    RunOutcome,
    run_isolated_tests,
    run_regular_tests,
    write_failure_evidence,
)
from ci_test_runner.render import render_test_list  # noqa: E402
from ci_test_runner.results import (  # noqa: E402
    count_xml_results,
    create_cbts_empty_results_xml,
    create_empty_results_xml,
    merge_results,
    print_xml_failure_summary,
)
from test_rerun import load_rerun_policy  # noqa: E402
from timeout_snapshot import finalize as finalize_timeouts  # noqa: E402

# Exit codes. Callers treat EXIT_TESTS_FAILED as a deterministic test failure
# (no infra retry); EXIT_SETUP_FAILED and EXIT_INTERNAL_ERROR mean the run did
# not complete. Keep in sync with RUN_TESTS_EXIT_* in jenkins/L0_Test.groovy.
EXIT_TESTS_FAILED = 1
EXIT_SETUP_FAILED = 2
EXIT_INTERNAL_ERROR = 3
# Failures that were never rerun: unfinished (crashed/timed out) tests, or tests
# the stage's rerun policy (jenkins/config/rerun_policy.yml) does not rerun.
EXIT_TESTS_NOT_RERUN = 4


def _find_xml_failures(output_dir: str) -> list[tuple[str, int]]:
    """Return sorted ``(xml_path, failed_count)`` pairs for failing stage JUnit XMLs."""
    result_dir = Path(output_dir)
    if not result_dir.is_dir():
        return []
    paths = sorted(
        set(result_dir.glob("results*.xml"))
        | set(result_dir.glob("moe-results-sub-unittests-*.xml"))
    )
    failing = []
    for path in paths:
        if path.is_file():
            _, failed = count_xml_results(str(path))
            if failed > 0:
                failing.append((str(path), failed))
    return failing


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Unified TensorRT-LLM test runner")
    parser.add_argument(
        "--test-db-list", required=True, help="Path to the test-db rendered test list file"
    )
    parser.add_argument("--splits", type=int, default=1, help="Total number of shards")
    parser.add_argument("--group", type=int, default=1, help="This shard group number (1-based)")
    parser.add_argument("--pytest-base-cmd", required=True, help="Base pytest command string")
    parser.add_argument(
        "--pytest-target",
        action="append",
        default=[],
        help="Positional pytest node ID added to collection and every pytest run (repeatable)",
    )
    parser.add_argument("--stage-name", required=True, help="Name of the test stage")
    parser.add_argument("--output-dir", required=True, help="Output directory for the stage")
    parser.add_argument("--working-dir", help="Working directory for pytest (defaults to cwd)")
    parser.add_argument(
        "--fail-signatures",
        default="",
        help="Comma-separated list of failure signatures for rerun eligibility",
    )
    parser.add_argument(
        "--durations-path",
        default=None,
        help="Path to per-cluster .test_durations file for least_duration splitting. "
        "Overrides the default .test_durations when set; the durations .test_durations_by_stage "
        "records for the stage's family take precedence over both.",
    )
    return parser.parse_args(argv)


def run(args):
    """Run the stage's tests and return the process exit code."""
    working_dir = args.working_dir or os.getcwd()
    output_dir = args.output_dir
    stage_name = args.stage_name
    fail_signatures = [s for s in args.fail_signatures.split(",") if s]
    os.makedirs(output_dir, exist_ok=True)
    # Load it before any test runs, so an invalid policy file fails the stage early.
    rerun_policy, rerun_rule = load_rerun_policy(stage_name)
    rule_source = f"stage rule '{rerun_rule}'" if rerun_rule else "default"
    print(f"Rerun policy for {stage_name} ({rule_source}): {rerun_policy}")

    collection_targets = args.pytest_target
    if not collection_targets and "-CPP-" in stage_name:
        collection_targets = [os.path.join(working_dir, "cpp")]

    durations_path = args.durations_path
    follower_factor = None
    stage_durations, recorded, listed = write_stage_durations(
        working_dir, stage_name, args.durations_path, output_dir, args.test_db_list
    )
    if stage_durations:
        print(
            f"Balancing shards by the durations stage family {stage_family(stage_name)} "
            f"recorded for {recorded} of its {listed} tests"
        )
        durations_path = stage_durations
        # These durations come from the family's own runs, in which a test that follows a test of
        # its model in its shard already ran after it, so the split counts it at its recorded time.
        follower_factor = 1.0

    regular_list, isolate_list, regular_count, isolate_count, cbts_empty = render_test_list(
        args.test_db_list,
        working_dir,
        args.splits,
        args.group,
        durations_path,
        collection_targets,
        output_dir=output_dir,
        # Every single-node stage keeps the tests of one model in one shard, back to back.
        split_by_model=True,
        follower_factor=follower_factor,
    )
    if regular_count == 0 and isolate_count == 0:
        if cbts_empty:
            create_cbts_empty_results_xml(output_dir, stage_name)
            print(
                f"CBTS: {stage_name} has an empty intersection with its original shard; successful no-op"
            )
            return 0
        create_empty_results_xml(output_dir, stage_name)
        raise SetupError(f"No tests were executed for stage {stage_name}")

    pytest_base_cmd = args.pytest_base_cmd
    if args.pytest_target:
        pytest_base_cmd = f"{pytest_base_cmd} {shlex.join(args.pytest_target)}"
    total_t0 = time.monotonic()
    print_banner(
        f"TEST EXECUTION START — stage [{stage_name}]  "
        f"({regular_count} regular, {isolate_count} isolation)"
    )

    outcomes = []
    if regular_count > 0:
        regular_cmd = f"{pytest_base_cmd} --test-list={regular_list}"
        if not args.pytest_target:
            regular_cmd = append_target_files(regular_cmd, regular_list, working_dir)
        outcomes.append(
            run_regular_tests(
                regular_cmd,
                regular_list,
                working_dir,
                output_dir,
                stage_name,
                fail_signatures,
                rerun_policy=rerun_policy,
            )
        )
    else:
        print(f"No regular tests to run for stage {stage_name}")
        create_empty_results_xml(output_dir, stage_name)
        outcomes.append(RunOutcome(os.path.join(output_dir, "results.xml")))

    if isolate_count > 0:
        outcomes.extend(
            run_isolated_tests(
                pytest_base_cmd,
                isolate_list,
                working_dir,
                output_dir,
                stage_name,
                fail_signatures,
                rerun_policy=rerun_policy,
            )
        )
    else:
        print(f"No isolated tests to run for stage {stage_name}")

    print_banner("RESULT MERGING", char="-")
    # Compare the per-step timeout snapshots with the real results before merge_results
    # rewrites results.xml and deletes the isolated results: results-timeout.xml keeps only
    # the tests that never got a real result.
    finalize_timeouts(
        output_dir, stage_name, os.environ.get("TIMEOUT_EVIDENCE_FILE"), prune_results=False
    )
    merge_results(output_dir, stage_name, outcomes)

    print_banner(f"TEST EXECUTION COMPLETE — stage [{stage_name}]")
    print(f"  Regular tests : {regular_count}")
    print(f"  Isolation tests : {isolate_count}")
    print(f"  Total time      : {format_duration(time.monotonic() - total_t0)}")

    if any(o.failed_after_rerun for o in outcomes):
        write_failure_evidence(output_dir, [log for o in outcomes for log in o.failed_rerun_logs])
        print("  Result          : FAILED")
        print("\nSome tests still failed after rerun attempts, please check the test report.")
        return EXIT_TESTS_FAILED
    if any(o.not_rerun for o in outcomes):
        write_failure_evidence(output_dir, [o.first_run_log for o in outcomes if o.not_rerun])
        print("  Result          : FAILED")
        print(
            "\nSome tests failed and were not eligible for rerun under this stage's rerun "
            "policy (the rerun list log says why), please check the test report."
        )
        return EXIT_TESTS_NOT_RERUN
    failing_xmls = _find_xml_failures(output_dir)
    if failing_xmls:
        print("  Result          : FAILED")
        print("\nFinal JUnit XML report(s) contain failing tests despite zero pytest exit status:")
        for xml_path, failed_count in failing_xmls:
            print(f"  - {os.path.basename(xml_path)} ({failed_count} failed)")
            print_xml_failure_summary(xml_path)
        return EXIT_TESTS_FAILED
    print("  Result          : PASSED")
    print("\nAll tests passed.")
    return 0


def main(argv=None):
    args = parse_args(argv)
    try:
        return run(args)
    except SetupError as e:
        print(f"Error: {e}")
        return EXIT_SETUP_FAILED
    except Exception:
        # An uncaught exception would exit with 1, which callers read as EXIT_TESTS_FAILED.
        traceback.print_exc()
        return EXIT_INTERNAL_ERROR


if __name__ == "__main__":
    # Line-buffer stdout so banners interleave correctly with pytest's output.
    sys.stdout.reconfigure(line_buffering=True)
    sys.exit(main())
