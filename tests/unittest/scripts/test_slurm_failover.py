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
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_PIPELINE = Path(__file__).resolve().parents[3] / "jenkins" / "L0_Test.groovy"


def _script(name: str) -> str:
    source = _PIPELINE.read_text(encoding="utf-8")
    body = source.split(f'def {name} = """', 1)[1].split('"""', 1)[0]
    budget = (
        "${SlurmConfig.withGpuBudget(pipeline, partition.clusterName, "
        '"sbatch ${scriptLaunchPathNode}", gpuCount)}'
    )
    return (
        body.replace(budget, "sbatch launch.sh")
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
scontrol() { return 1; }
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


@pytest.mark.parametrize("job_id", ["", "12x"])
def test_invalid_record_blocks_resubmission(tmp_path: Path, job_id: str) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "slurm_job_id.txt").write_text(job_id, encoding="utf-8")
    result = subprocess.run(
        ["bash", "-c", _STUBS + _script("scriptSubmit")],
        cwd=workspace,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode != 0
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


def _dispatch() -> str:
    source = _PIPELINE.read_text(encoding="utf-8")
    loop = source[source.index("unresolved=0") : source.index("# Once the job has ended")]
    finish = source[source.index(r'if [ "\$rc" -ne 0 ] && [ "\$unresolved" = 1 ]; then') :].split(
        '"""', 1
    )[0]
    return (
        (loop + finish)
        .replace("\\$", "$")
        .replace("${trackHosts.join(' ')}", "first second")
        .replace("${slurmJobId}", "42")
        .replace("${trackCmd}", 'bash tracker "$trackHost"')
        .replace("${unresolvedMarker}", "unresolved")
    )


@pytest.mark.parametrize("recover", [True, False])
def test_tracking_moves_once_per_unavailable_frontend(tmp_path: Path, recover: bool) -> None:
    tracker = r"""
echo "$1" >> visits
host=$1
sacct() {
    case "$3" in
        --format=State)
            echo "$host" >> queries
            if [[ $host == second && $RECOVER == yes ]]; then
                echo COMPLETED
            else
                echo UNKNOWN
            fi ;;
        --format=ExitCode) echo 0:0 ;;
        --format=NodeList) echo node1 ;;
    esac
}
"""
    (tmp_path / "tracker").write_text(_STUBS + tracker + _script("scriptTrack"), encoding="utf-8")
    result = subprocess.run(
        ["bash", "-c", _STUBS + _dispatch()],
        cwd=tmp_path,
        env={**os.environ, "RECOVER": "yes" if recover else "no"},
        capture_output=True,
        timeout=10,
    )
    assert (tmp_path / "visits").read_text().splitlines() == ["first", "second"]
    assert (tmp_path / "queries").read_text().splitlines() == ["first"] * 3 + ["second"] * (
        1 if recover else 3
    )
    assert (tmp_path / "sleeps").read_text().splitlines() == (
        ["60", "60", "10"] if recover else ["60"] * 4
    )
    assert result.returncode == (0 if recover else 75)
    assert (tmp_path / "unresolved").exists() == (not recover)
    assert (tmp_path / "slurm_job_result.txt").exists() == recover
