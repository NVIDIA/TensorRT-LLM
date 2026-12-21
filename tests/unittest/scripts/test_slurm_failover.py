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

"""Exercise the submit and tracking scripts that L0 sends to Slurm frontends."""

import os
import re
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_PIPELINE = Path(__file__).resolve().parents[3] / "jenkins" / "L0_Test.groovy"


def _script(name: str) -> str:
    source = _PIPELINE.read_text(encoding="utf-8")
    body = source.split(f'def {name} = """', 1)[1].split('"""', 1)[0]
    states = source.split("SLURM_NON_TERMINAL_STATES = [", 1)[1].split("]", 1)[0]
    live = "|".join(re.findall(r'"([A-Z_]+)"', states))
    assert "RUNNING" in live
    return (
        re.sub(r"\${SlurmConfig\.withGpuBudget\(.*?\)\}", "sbatch launch.sh", body)
        .replace("${SLURM_NON_TERMINAL_STATES.join('|')}", live)
        .replace("${invalidJobIdMarker}", "Invalid recorded Slurm job ID")
        .replace("\\$", "$")
        .replace("\\\\", "\\")
        .replace("${jobWorkspace}", ".")
        .replace("${findKeepWhenRetryArgs}", "")
        .replace("${slurmJobLogPath}", "job-output.log")
        .replace("${slurmJobId}", "42")
        .replace("${fullOutputLink}", "test-output")
    )


_STUBS = r"""
sbatch() { echo submit >> ../calls; echo "Submitted batch job 42"; }
scancel() { echo cancel >> ../calls; }
squeue() { return 1; }
tail() { :; }
sleep() { echo "$1" >> sleeps; }
timeout() { shift 3; "$@"; }
sacct() {
    [[ "$2" == 42 ]] || exit 2
    case "$3" in
        --format=State)
            if [[ ! -e queried ]]; then
                touch queried
                [[ "$FIRST_STATE" != unavailable ]] || return 1
                echo "$FIRST_STATE"
            else
                echo COMPLETED
            fi ;;
        --format=ExitCode) echo "$JOB_EXIT:0" ;;
        --format=NodeList) echo node1 ;;
        *) exit 2 ;;
    esac
}
"""


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ("COMPLETED", "COMPLETED|0"),
        ("UNKNOWN", "COMPLETED|0"),
        ("", "COMPLETED|0"),
        ("unavailable", "COMPLETED|0"),
        ("FAILED", "FAILED|1"),
    ],
)
def test_frontend_retry_preserves_job_and_results(
    tmp_path: Path, state: str, expected: str
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    def run(name: str) -> None:
        subprocess.run(
            ["bash", "-c", _STUBS + _script(name)],
            cwd=workspace,
            env={**os.environ, "FIRST_STATE": state, "JOB_EXIT": expected[-1]},
            check=True,
            capture_output=True,
            timeout=10,
        )

    run("scriptSubmit")
    results = workspace / "results.xml"
    results.write_text("<testsuite/>", encoding="utf-8")
    run("scriptSubmit")
    assert (tmp_path / "calls").read_text().splitlines() == ["submit"]
    assert (workspace / "slurm_job_id.txt").read_text().strip() == "42"
    assert results.read_text() == "<testsuite/>"

    run("scriptTrack")
    assert (workspace / "slurm_job_result.txt").read_text().strip() == expected


@pytest.mark.parametrize(
    ("record", "job_id"),
    [("slurm_job_id.txt", ""), ("slurm_job_id.txt", "12x"), ("slurm_job_id.txt.tmp", "42")],
)
def test_invalid_record_blocks_resubmission(tmp_path: Path, record: str, job_id: str) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / record).write_text(job_id, encoding="utf-8")
    result = subprocess.run(
        ["bash", "-c", _STUBS + _script("scriptSubmit")],
        cwd=workspace,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert b"Invalid recorded Slurm job ID" in result.stderr
    assert not (tmp_path / "calls").exists()


def test_tracker_resets_the_miss_count(tmp_path: Path) -> None:
    states = ["UNKNOWN", "UNKNOWN", "RUNNING", "UNKNOWN", "UNKNOWN", "COMPLETED"]
    (tmp_path / "states").write_text("\n".join(states) + "\n", encoding="utf-8")
    commands = r"""
sacct() {
    case "$3" in
        --format=State)
            head -1 states
            sed '1d' states > rest && mv rest states ;;
        --format=ExitCode) echo 0:0 ;;
        --format=NodeList) echo node1 ;;
    esac
}
"""
    subprocess.run(
        ["bash", "-c", _STUBS + commands + _script("scriptTrack")],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        timeout=10,
    )
    assert (tmp_path / "slurm_job_result.txt").read_text().strip() == "COMPLETED|0"
    assert (tmp_path / "sleeps").read_text().splitlines().count("60") == 4


@pytest.mark.parametrize("state", ["UNKNOWN", "", "unavailable"])
def test_three_consecutive_misses_hand_off_the_tracker(tmp_path: Path, state: str) -> None:
    commands = r"""
sacct() {
    echo query >> queries
    [[ "$STATE" != unavailable ]] || return 1
    echo "$STATE"
}
squeue() { echo COMPLETED; }
"""
    result = subprocess.run(
        ["bash", "-c", _STUBS + commands + _script("scriptTrack")],
        cwd=tmp_path,
        env={**os.environ, "STATE": state},
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 75
    assert (tmp_path / "queries").read_text().splitlines() == ["query"] * 3
    assert (tmp_path / "sleeps").read_text().splitlines() == ["60", "60"]
    assert not (tmp_path / "slurm_job_result.txt").exists()


@pytest.mark.parametrize("live_state", ["RUNNING", "PENDING", "CONFIGURING"])
def test_controller_can_confirm_a_live_job_during_accounting_outage(
    tmp_path: Path, live_state: str
) -> None:
    commands = r"""
sacct() {
    case "$3" in
        --format=State)
            echo query >> queries
            [[ $(wc -l < queries) -gt 3 ]] || return 1
            echo COMPLETED ;;
        --format=ExitCode) echo 0:0 ;;
        --format=NodeList) echo node1 ;;
    esac
}
squeue() {
    [[ "$*" == "-h --jobs=42 --states=all -o %T" ]] || return 1
    echo "$LIVE_STATE"
}
"""
    subprocess.run(
        ["bash", "-c", _STUBS + commands + _script("scriptTrack")],
        cwd=tmp_path,
        env={**os.environ, "LIVE_STATE": live_state},
        check=True,
        capture_output=True,
        timeout=10,
    )
    assert (tmp_path / "sleeps").read_text().splitlines() == ["300"] * 3 + ["10"]
    assert (tmp_path / "slurm_job_result.txt").read_text().strip() == "COMPLETED|0"
