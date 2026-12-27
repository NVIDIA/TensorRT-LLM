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
"""Runs jenkins/scripts/prepare_container.sh against a stand-in Slurm queue."""

import json
import os
import shlex
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
PREPARE_CONTAINER = REPO_ROOT / "jenkins" / "scripts" / "prepare_container.sh"
FAT_NAME = "fat-commit-0a1b2c3d-image-4e5f6a7b-TensorRT-LLM-script-8c9d0e1f"
JOB_NAME = f"fat_build_{FAT_NAME}"
REGISTRY_LINE = "machine registry.example login ci password registry-test-only\n"
NETRC_PASSWORD = "netrc-password-7f3a2b1c"

# Stands in for squeue, scontrol, sbatch, sacct and scancel, as prepare_container.sh calls them.
# The queue lives in a JSON file, so that sbatch adds to what squeue lists. sacct plays back the
# planned states of a job, one per call, repeating the last; a final state takes the job off the
# queue and, when the plan says so, publishes the fat sqsh as a finished builder does.
_SLURM_STUB = r"""
import json
import os
import sys

state_path = os.environ["SLURM_STUB_STATE"]
with open(state_path, encoding="utf-8") as state_file:
    state = json.load(state_file)
command = sys.argv[1]
args = sys.argv[2:]
with open(os.environ["SLURM_STUB_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps([command, *args]) + "\n")


def save():
    with open(state_path, "w", encoding="utf-8") as state_file:
        json.dump(state, state_file)


def options(names):
    values = {}
    index = 0
    while index < len(args):
        if args[index] in names:
            values[args[index]] = args[index + 1]
            index += 2
        else:
            index += 1
    return values


jobs = state["jobs"]
if command == "squeue":
    if state.get("lookup_error"):
        sys.exit(1)
    selected = options({"-n", "-t", "-o", "-j", "-u"})
    fields = {"%o": "command", "%i": "id", "%r": "reason", "%T": "state", "%j": "name"}
    for job in jobs:
        if "-n" in selected and job["name"] != selected["-n"]:
            continue
        if "-t" in selected and job["state"] not in selected["-t"].split(","):
            continue
        if "-j" in selected and job["id"] != selected["-j"]:
            continue
        print(" ".join(job[fields[field]] for field in selected["-o"].split()))
elif command == "scontrol":
    job = next((job for job in jobs if job["id"] == args[2]), None)
    if job is None:
        print(f"slurm_load_jobs error: Invalid job id specified", file=sys.stderr)
        sys.exit(1)
    print(f"JobId={job['id']} JobName={job['name']}")
    print(f"   JobState={job['state']} Reason={job['reason']}")
    print(f"   Command={job['command']}")
    print(f"   StdOut={job['stdout']}")
elif command == "sbatch":
    plan = state["sbatch"]
    if plan["rc"] != 0:
        print("sbatch: error: Batch job submission failed", file=sys.stderr)
        sys.exit(plan["rc"])
    name = next(arg.split("=", 1)[1] for arg in args if arg.startswith("--job-name="))
    jobs.append(
        {
            "id": plan["id"],
            "name": name,
            "state": plan.get("state", "PENDING"),
            "reason": "Priority",
            "command": args[-1],
            "stdout": os.environ["FAT_BUILD_LOG_TEMPLATE"].replace("%j", plan["id"]),
        }
    )
    save()
    if plan.get("lose_reply"):
        sys.exit("sbatch: lost reply after submission")
    print(plan["id"])
elif command == "sacct":
    job_id = options({"-j"})["-j"]
    planned = state["sacct"].get(job_id, [""])
    current = planned[0]
    if len(planned) > 1:
        state["sacct"][job_id] = planned[1:]
    for job in jobs:
        if job["id"] == job_id and current not in ("", "PENDING", "RUNNING"):
            jobs.remove(job)
            if current == "COMPLETED" and state.get("publish"):
                open(os.environ["FAT_SQSH_PATH"], "w").close()
            break
        if job["id"] == job_id:
            job["state"] = current
    save()
    if current:
        print(current)
elif command == "scancel":
    outcome = state.get("cancel")
    if outcome == "cancel_error":
        sys.exit(1)
    if outcome in ("RUNNING", "CONFIGURING"):
        job = next(job for job in jobs if job["id"] == args[-1])
        job["state"] = outcome
        if outcome == "CONFIGURING":
            job["command"] = "(null)"  # Only the job ID identifies the reader.
    else:
        state["jobs"] = [job for job in jobs if job["id"] != args[-1]]
    state["lookup_error"] = outcome == "lookup_error"
    save()
"""


@dataclass
class _Run:
    """Outcome of one run of prepare_container.sh."""

    returncode: int
    stdout: str
    stderr: str
    calls: list[list[str]]

    def called(self, command: str) -> list[list[str]]:
        return [call[1:] for call in self.calls if call[0] == command]

    @property
    def results(self) -> list[str]:
        return [
            line for line in self.stdout.splitlines() if line.startswith("FAT_EARLY_SUBMIT_RESULT=")
        ]


class _Stage:
    """A stage's job workspace, its fat sqsh path and the Slurm queue its runs see."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        jobs=(),
        sbatch_rc=0,
        lose_reply=False,
        sacct=None,
        publish=False,
        flow="sbatch",
        cancel=None,
    ):
        self.tmp_path = tmp_path
        kind = "test" if flow == "agent" else "multi_node_test"
        stage_id = f"cluster-{kind}-{tmp_path.name}"
        self.workspace = tmp_path / stage_id
        self.workspace.mkdir(parents=True)
        self.sbatch_wrapper = self.workspace / f"{stage_id}-fat_build_sbatch.sh"
        self.sbatch_wrapper.write_text("#!/bin/bash\n", encoding="utf-8")
        self.config = tmp_path / f"fat-enroot-{stage_id}"
        self.netrc = self.workspace / "fat-artifactory-netrc"
        self.netrc.write_text(
            f"machine artifactory.nvidia.com login ci-reader password {NETRC_PASSWORD}\n",
            encoding="utf-8",
        )
        self.netrc.chmod(0o600)
        self.fat_sqsh = tmp_path / "fat_sqsh" / f"{FAT_NAME}.sqsh"
        self.log_template = str(tmp_path / "slurm-logs" / "fat_build-%j.log")
        self.state = tmp_path / "slurm_state.json"
        self.state.write_text(
            json.dumps(
                {
                    "jobs": [self._job(*job) for job in jobs],
                    "sbatch": {"rc": sbatch_rc, "id": "555", "lose_reply": lose_reply},
                    "sacct": sacct or {},
                    "publish": publish,
                    "cancel": cancel,
                }
            ),
            encoding="utf-8",
        )
        self.bin_dir = tmp_path / "stub_bin"
        self.bin_dir.mkdir()
        stub = tmp_path / "slurm_stub.py"
        stub.write_text(_SLURM_STUB, encoding="utf-8")
        for command in ("squeue", "scontrol", "sbatch", "sacct", "scancel"):
            self._executable(
                command,
                f"exec {shlex.quote(sys.executable)} -I -S {shlex.quote(str(stub))} "
                f'{command} "$@"\n',
            )
        # The poll interval and the live tail of the builder's log are not under test; any other
        # tail is the real one.
        self._executable("sleep", 'echo \'["sleep"]\' >> "$SLURM_STUB_LOG"\n')
        self._executable(
            "tail",
            'if [ "${1-}" = "-F" ]; then\n'
            '    echo \'["tail"]\' >> "$SLURM_STUB_LOG"\n'
            "    exit 0\n"
            "fi\n"
            'PATH="${PATH#*:}" exec tail "$@"\n',
        )
        self.log = tmp_path / "slurm_calls.jsonl"

    def _executable(self, name: str, body: str) -> None:
        path = self.bin_dir / name
        path.write_text("#!/bin/bash\n" + body, encoding="utf-8")
        path.chmod(0o755)

    def _job(self, job_id: str, state: str, owner: str, reason: str = "None") -> dict:
        """A queued builder of this fat sqsh, submitted by this stage or by another one."""
        command = (
            str(self.sbatch_wrapper)
            if owner == "own"
            else str(self.tmp_path / "other-workspace" / "other-fat_build_sbatch.sh")
        )
        if owner == "unknown":
            command = "(null)"
        return {
            "id": job_id,
            "name": JOB_NAME,
            "state": state,
            "reason": reason,
            "command": command,
            "stdout": self.log_template.replace("%j", job_id),
        }

    def run(
        self,
        *,
        submit_only: bool,
        fat_sqsh_path: Path | None = None,
        gate: socket.socket | None = None,
    ) -> _Run:
        """Run prepare_container.sh as the stage's wrapper does, in one of its two modes."""
        if self.log.exists():
            self.log.unlink()
        env = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith(("FAT_", "SLURM_")) and name != "BASH_ENV"
        }
        env.update(
            {
                "PATH": os.pathsep.join((str(self.bin_dir), env.get("PATH", os.defpath))),
                "FAT_SQSH_PATH": str(fat_sqsh_path or self.fat_sqsh),
                "FAT_BUILD_SBATCH_PATH": str(self.sbatch_wrapper),
                "FAT_BUILD_LOG_TEMPLATE": self.log_template,
                "FAT_ENROOT_CONFIG_PATH": str(self.config),
                "FAT_ARTIFACTORY_NETRC": str(self.netrc),
                "SLURM_STUB_STATE": str(self.state),
                "SLURM_STUB_LOG": str(self.log),
            }
        )
        if submit_only:
            env["FAT_BUILD_SUBMIT_ONLY"] = "1"
        result = subprocess.run(
            ["bash", str(PREPARE_CONTAINER)],
            env=env,
            stdin=gate,
            input=REGISTRY_LINE if gate is None else None,
            capture_output=True,
            text=True,
            timeout=90,
        )
        calls = (
            [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
            if self.log.exists()
            else []
        )
        run = _Run(result.returncode, result.stdout, result.stderr, calls)
        # The netrc reaches the builder only by path.
        assert NETRC_PASSWORD not in run.stdout + run.stderr
        assert "registry-test-only" not in run.stdout + run.stderr + str(calls)
        assert run.returncode == 0, run.stdout + run.stderr
        return run


def _assert_submit_only(run: _Run, result: str, builder: str = "none") -> None:
    """A submit-only run reports one result and returns at once, without waiting on a builder."""
    assert run.results == [f"FAT_EARLY_SUBMIT_RESULT={result} cpu_builder_job_id={builder}"]
    assert "=== [Fat sqsh early submit] STAGE START" in run.stdout
    assert f"=== [Fat sqsh early submit] STAGE END ({result})" in run.stdout
    assert "[Prepare Container]" not in run.stdout
    assert run.called("sacct") == []
    assert run.called("sleep") == []
    assert run.called("tail") == []
    assert run.called("scancel") == []


def test_submit_only_submits_a_builder_when_none_exists(tmp_path: Path) -> None:
    stage = _Stage(tmp_path)

    run = stage.run(submit_only=True)

    _assert_submit_only(run, "submitted", "555")
    assert run.called("sbatch") == [
        [
            "--parsable",
            f"--job-name={JOB_NAME}",
            "--dependency=singleton",
            str(stage.sbatch_wrapper),
        ]
    ]
    # The builder reads the netrc, and deletes it itself.
    assert stage.netrc.exists()


@pytest.mark.parametrize("submit_only", [True, False])
def test_cache_hit_skips_slurm_and_the_submit_lock(tmp_path: Path, submit_only: bool) -> None:
    # A previous invocation may still have a job in the queue. A cache hit
    # uses the published image without checking that job's state.
    stage = _Stage(tmp_path, jobs=[("201", "RUNNING", "own")])
    stage.fat_sqsh.parent.mkdir()
    stage.fat_sqsh.touch()
    os.utime(stage.fat_sqsh, (1, 1))

    run = stage.run(submit_only=submit_only)

    assert not run.calls
    assert not stage.config.exists()
    assert not stage.fat_sqsh.with_suffix(".sqsh.lock").exists()
    assert stage.fat_sqsh.stat().st_mtime > 1
    assert not stage.netrc.exists()
    if submit_only:
        _assert_submit_only(run, "cached")
    else:
        assert "STAGE END (cache hit)" in run.stdout


@pytest.mark.parametrize("submit_only", [True, False])
def test_mkdir_failure_skips_slurm(tmp_path: Path, submit_only: bool) -> None:
    stage = _Stage(tmp_path)
    blocker = tmp_path / "not-a-directory"
    blocker.touch()

    run = stage.run(
        submit_only=submit_only, fat_sqsh_path=blocker / "fat_sqsh" / f"{FAT_NAME}.sqsh"
    )

    assert not run.calls
    assert not stage.netrc.exists()
    if submit_only:
        _assert_submit_only(run, "skipped")
    else:
        assert "STAGE END (mkdir failed)" in run.stdout


@pytest.mark.parametrize(
    "state,others_running", [("PENDING", False), ("PENDING", True), ("CONFIGURING", True)]
)
def test_submit_only_reports_the_stages_own_builder(
    tmp_path: Path, state: str, others_running: bool
) -> None:
    # A rerun after a frontend failover finds the builder that the first run submitted, also
    # when it is held behind another stage's builder of the same fat sqsh.
    jobs = [("201", state, "own", "Dependency" if others_running else "Priority")]
    if others_running:
        jobs.insert(0, ("200", "RUNNING", "other"))
    stage = _Stage(tmp_path, jobs=jobs)

    run = stage.run(submit_only=True)

    _assert_submit_only(run, "own", "201")
    assert run.called("sbatch") == []
    assert stage.netrc.exists()


@pytest.mark.parametrize(
    "state,owner", [("RUNNING", "other"), ("CONFIGURING", "other"), ("CONFIGURING", "unknown")]
)
def test_submit_only_follows_a_visible_builder(tmp_path: Path, state: str, owner: str) -> None:
    stage = _Stage(tmp_path, jobs=[("200", state, owner)])

    run = stage.run(submit_only=True)

    _assert_submit_only(run, "waiting", "200")
    assert run.called("sbatch") == []
    assert stage.netrc.exists() == (owner == "unknown")


def test_submit_only_reports_a_failed_submission(tmp_path: Path) -> None:
    stage = _Stage(tmp_path, sbatch_rc=1)

    run = stage.run(submit_only=True)

    _assert_submit_only(run, "failed")
    assert len(run.called("sbatch")) == 1
    assert not stage.config.exists()
    assert not stage.netrc.exists()


@pytest.mark.parametrize("submit_only", (True, False))
def test_no_builder_is_submitted_without_its_netrc(tmp_path: Path, submit_only: bool) -> None:
    stage = _Stage(tmp_path)
    stage.netrc.unlink()

    run = stage.run(submit_only=submit_only)

    # A builder without the netrc could only fail its download.
    assert run.called("sbatch") == []
    assert "No netrc for a new fat sqsh builder" in run.stdout
    if submit_only:
        _assert_submit_only(run, "failed")
    else:
        assert run.results == []
        assert "=== [Prepare Container] STAGE END (no builder netrc)" in run.stdout


@pytest.mark.parametrize("lose_reply", [False, True], ids=["acknowledged", "lost_reply"])
def test_prepare_container_waits_for_the_builder_that_the_early_submit_started(
    tmp_path: Path, lose_reply: bool
) -> None:
    stage = _Stage(
        tmp_path,
        lose_reply=lose_reply,
        sacct={"555": ["PENDING", "RUNNING", "COMPLETED"]},
        publish=True,
    )

    early = stage.run(submit_only=True)
    _assert_submit_only(early, "submitted", "555")
    assert len(early.called("sbatch")) == 1
    assert stage.netrc.exists()

    run = stage.run(submit_only=False)

    # Prepare Container follows that builder instead of submitting another one.
    assert run.results == []
    assert run.called("sbatch") == []
    assert "This stage's own builder: 555" in run.stdout
    assert [call[1] for call in run.called("sacct")] == ["555", "555", "555"]
    assert f"Fat sqsh ready: {stage.fat_sqsh}" in run.stdout
    assert "=== [Prepare Container] STAGE END:" in run.stdout
    assert run.called("scancel") == []


@pytest.mark.parametrize("flow", ["agent", "sbatch"])
def test_normal_submit_recovers_its_builder_after_lost_reply(tmp_path: Path, flow: str) -> None:
    stage = _Stage(
        tmp_path, flow=flow, lose_reply=True, sacct={"555": ["RUNNING", "COMPLETED"]}, publish=True
    )

    run = stage.run(submit_only=False)

    assert len(run.called("sbatch")) == 1
    assert [call[1] for call in run.called("sacct")] == ["555", "555"]
    assert not run.called("scancel")
    assert f"Fat sqsh ready: {stage.fat_sqsh}" in run.stdout


@pytest.mark.parametrize("command", ["/peer/fat_build_sbatch.sh", "(null)"])
def test_rejected_submit_does_not_claim_an_unconfirmed_builder(
    tmp_path: Path, command: str
) -> None:
    stage = _Stage(tmp_path, sbatch_rc=1, sacct={"201": ["COMPLETED"]})
    # The queue is empty until the sbatch stub records the rejected attempt.
    stage._executable(
        "squeue", f'if [ -s "$SLURM_STUB_LOG" ]; then echo "201 RUNNING {command}"; fi\n'
    )

    run = stage.run(submit_only=False)

    assert len(run.called("sbatch")) == 1
    assert not run.called("sacct") and not run.called("scancel")
    assert "GPU job will fall back" in run.stdout
    assert stage.netrc.exists() == (command == "(null)")


@pytest.mark.parametrize(
    "cancel", ["success", "RUNNING", "CONFIGURING", "cancel_error", "lookup_error"]
)
def test_prepare_container_cancels_its_queued_builder_after_another_one_publishes(
    tmp_path: Path,
    cancel: str,
) -> None:
    stage = _Stage(
        tmp_path,
        jobs=[("200", "RUNNING", "other"), ("201", "PENDING", "own", "Dependency")],
        sacct={"200": ["RUNNING", "COMPLETED"]},
        publish=True,
        cancel=cancel,
    )
    stage.config.mkdir()
    creds = stage.config / ".credentials"
    creds.write_text(REGISTRY_LINE)

    run = stage.run(submit_only=False)

    assert run.called("sbatch") == []
    assert "This stage's own builder: 201" in run.stdout
    assert f"Fat sqsh ready: {stage.fat_sqsh}" in run.stdout
    assert run.called("scancel") == [["--ctld", "--state=PENDING", "201"]]
    assert stage.netrc.exists() == (cancel != "success")
    assert creds.exists() == (cancel != "success")


def test_prepare_container_leaves_its_running_builder_alone(tmp_path: Path) -> None:
    stage = _Stage(tmp_path, jobs=[("300", "RUNNING", "own")], sacct={"300": ["COMPLETED"]})

    run = stage.run(submit_only=False)

    assert run.called("sbatch") == []
    assert run.called("scancel") == []
    # The builder that read the netrc deletes it.
    assert stage.netrc.exists()
    assert "Fat sqsh not found after builder completed (status=COMPLETED)" in run.stdout


@pytest.mark.parametrize(
    "submit_only,failure",
    [(True, "timeout"), (False, "open"), (True, "lookup"), (False, "timeout_and_lookup")],
)
def test_uncertain_submission_is_nonfatal(tmp_path: Path, submit_only: bool, failure: str) -> None:
    stage = _Stage(tmp_path)
    if failure == "open":
        stage.fat_sqsh.with_suffix(".sqsh.lock").mkdir(parents=True)
    if "timeout" in failure:
        stage._executable("flock", "exit 1\n")
    if "lookup" in failure:
        stage._executable("squeue", "exit 1\n")

    run = stage.run(submit_only=submit_only)

    assert "Warning:" in run.stdout
    assert stage.netrc.exists()
    assert not run.called("sbatch") and not run.called("sacct")
    if submit_only:
        _assert_submit_only(run, "failed")
    else:
        assert "GPU job will fall back" in run.stdout


@pytest.mark.parametrize("submit_only", [True, False])
def test_lock_timeout_adopts_a_peer(tmp_path: Path, submit_only: bool) -> None:
    stage = _Stage(tmp_path, jobs=[("200", "RUNNING", "other")], sacct={"200": ["COMPLETED"]})
    stage._executable("flock", "exit 1\n")
    run = stage.run(submit_only=submit_only)
    assert not run.called("sbatch") and not run.called("scancel")
    assert not stage.netrc.exists()
    if submit_only:
        _assert_submit_only(run, "waiting", "200")
    else:
        assert run.called("sacct")[0][1] == "200"


@pytest.mark.parametrize("lock_rc", [0, 1])
def test_image_published_while_waiting_for_lock(tmp_path: Path, lock_rc: int) -> None:
    stage = _Stage(tmp_path)
    stage._executable(
        "flock",
        "[[ $# == 3 && $1 == -w && $2 == 60 && $3 =~ ^[0-9]+$ ]] || exit 2\n"
        f'touch "$FAT_SQSH_PATH"\nexit {lock_rc}\n',
    )
    run = stage.run(submit_only=True)
    _assert_submit_only(run, "cached")
    assert not run.calls
    assert not stage.netrc.exists()


@pytest.mark.parametrize("lookup_rc", [0, 1])
def test_image_published_during_queue_lookup(tmp_path: Path, lookup_rc: int) -> None:
    stage = _Stage(tmp_path)
    stage._executable("squeue", f'touch "$FAT_SQSH_PATH"\nexit {lookup_rc}\n')

    run = stage.run(submit_only=False)

    assert "STAGE END (cache hit)" in run.stdout
    assert not run.called("sbatch") and not run.called("sacct")
    assert stage.netrc.exists() == (lookup_rc != 0)


def test_publication_during_lookup_cancels_only_own_pending_builder(tmp_path: Path) -> None:
    stage = _Stage(tmp_path, jobs=[("200", "PENDING", "other"), ("201", "PENDING", "own")])
    lookup = (stage.bin_dir / "squeue").read_text()
    stage._executable("squeue", 'touch "$FAT_SQSH_PATH"\n' + lookup)

    run = stage.run(submit_only=False)

    assert not run.called("sbatch") and not run.called("sacct")
    assert run.called("scancel") == [["--ctld", "--state=PENDING", "201"]]
    assert not stage.netrc.exists()
    assert f"Fat sqsh ready: {stage.fat_sqsh}" in run.stdout


def test_prepare_container_retries_after_uncertain_submission(tmp_path: Path) -> None:
    stage = _Stage(tmp_path, sbatch_rc=1, sacct={"555": ["COMPLETED"]}, publish=True)
    # The first queue check succeeds. The check after a lost reply fails.
    lookup = stage.bin_dir / "squeue"
    original = lookup.read_text()
    stage._executable("squeue", 'test ! -s "$SLURM_STUB_LOG"\n')
    _assert_submit_only(stage.run(submit_only=True), "failed")
    assert (stage.config / ".credentials").exists()

    lookup.write_text(original)
    state = json.loads(stage.state.read_text())
    state["sbatch"]["rc"] = 0
    stage.state.write_text(json.dumps(state))
    run = stage.run(submit_only=False)
    assert len(run.called("sbatch")) == 1
    assert "final_status=COMPLETED" in run.stdout
    assert (stage.config / ".credentials").read_text() == REGISTRY_LINE


def test_failed_lookup_after_early_submission_keeps_the_netrc(tmp_path: Path) -> None:
    stage = _Stage(tmp_path)
    _assert_submit_only(stage.run(submit_only=True), "submitted", "555")
    stage._executable("squeue", "exit 1\n")

    run = stage.run(submit_only=False)
    assert "GPU job will fall back" in run.stdout
    assert not run.called("sbatch") and not run.called("scancel")
    assert stage.netrc.exists()
    assert (stage.config / ".credentials").read_text() == REGISTRY_LINE


@contextmanager
def _hold_submission(owner: _Stage, *, submit_only: bool):
    """Pause the owner's sbatch until the peer signals readiness on stdin."""
    submit = (owner.bin_dir / "sbatch").read_text()
    owner._executable("sbatch", "printf S >&0\nread -rt 30 ready || exit 1\n" + submit)
    left, right = socket.socketpair()
    # Close the peer socket before joining the worker, including on assertion failure.
    with left, ThreadPoolExecutor(max_workers=1) as pool, right:
        right.settimeout(30)
        pending = pool.submit(owner.run, submit_only=submit_only, gate=left)
        right.sendall(REGISTRY_LINE.encode())
        assert right.recv(1) == b"S"
        yield right, pending


def test_same_stage_retry_keeps_netrc_during_submission(tmp_path: Path) -> None:
    stage = _Stage(tmp_path, sacct={"555": ["COMPLETED"]})
    retry = copy(stage)  # Same wrapper, queue and netrc, separate call log.
    retry.log = tmp_path / "retry.jsonl"

    with _hold_submission(stage, submit_only=False) as (gate, pending):
        # The first sbatch holds the lock but has not appeared in squeue yet.
        retry._executable("flock", 'PATH="${PATH#*:}" exec flock -w 0 "$3"\n')
        run = retry.run(submit_only=False)
        assert not pending.done()
        assert run.called("squeue") and not run.called("sbatch")
        assert stage.netrc.exists()
        assert (stage.config / ".credentials").read_text() == REGISTRY_LINE
        gate.sendall(b"ready\n")

    assert len(pending.result().called("sbatch")) == 1


@pytest.mark.parametrize(
    "first,second", [("agent", "agent"), ("sbatch", "sbatch"), ("sbatch", "agent")]
)
def test_concurrent_stages_share_one_builder(tmp_path: Path, first: str, second: str) -> None:
    owner = _Stage(tmp_path / "owner", flow=first)
    peer = _Stage(tmp_path / "peer", flow=second)
    peer.state = owner.state
    # Keep the admitted job visible while both callers inspect the same queue.
    data = json.loads(owner.state.read_text())
    data["sbatch"]["state"] = "RUNNING"
    owner.state.write_text(json.dumps(data))
    for stage in (owner, peer):
        stage._executable("sacct", "echo COMPLETED\n")

    # The peer must reach the same held lock before its first queue lookup.
    peer._executable(
        "flock",
        r"""
        PATH="${PATH#*:}"
        [[ ! -s "$SLURM_STUB_LOG" ]] || exit 1
        flock -w 0 "$3"
        [[ $? == 1 ]] || exit 1
        echo ready >&0
        exec flock "$@"
    """,
    )
    with _hold_submission(owner, submit_only=first == "sbatch") as (gate, pending):
        peer_run = peer.run(submit_only=second == "sbatch", fat_sqsh_path=owner.fat_sqsh, gate=gate)
    owner_run = pending.result()

    assert len(owner_run.called("sbatch")) == 1 and not peer_run.called("sbatch")
    assert owner.netrc.exists() and not peer.netrc.exists()
    assert not peer.config.exists()
    creds = owner.config / ".credentials"
    assert creds.read_text() == REGISTRY_LINE
    assert creds.stat().st_mode & 0o777 == 0o600
    assert owner.config.stat().st_mode & 0o777 == 0o700
    for flow, run, result in ((first, owner_run, "submitted"), (second, peer_run, "waiting")):
        assert not run.called("scancel")
        if flow == "sbatch":
            _assert_submit_only(run, result, "555")
        else:
            assert "Waiting for fat sqsh builder job 555" in run.stdout


def test_different_images_can_submit_in_the_same_cache(tmp_path: Path) -> None:
    owner = _Stage(tmp_path / "owner")
    peer = _Stage(tmp_path / "peer")
    other = owner.fat_sqsh.with_name("fat-other.sqsh")
    # Fail immediately if both image paths use one directory-wide lock.
    peer._executable("flock", 'PATH="${PATH#*:}" exec flock -w 0 "$3"\n')
    with _hold_submission(owner, submit_only=True) as (gate, pending):
        run = peer.run(submit_only=True, fat_sqsh_path=other)
        _assert_submit_only(run, "submitted", "555")
        assert f"--job-name=fat_build_{other.stem}" in run.called("sbatch")[0]
        assert not pending.done()
        gate.sendall(b"ready\n")
    _assert_submit_only(pending.result(), "submitted", "555")


def test_builder_lock_released_before_polling(tmp_path: Path) -> None:
    stage = _Stage(tmp_path)
    stage._executable(
        "sacct",
        'if flock -w 0 "$FAT_SQSH_PATH.lock" true; then echo COMPLETED; else echo FAILED; fi\n',
    )
    run = stage.run(submit_only=False)
    assert "final_status=COMPLETED" in run.stdout


@pytest.mark.parametrize("outcome", ["import", "cached", "failure"])
def test_builder_releases_registry_credentials_before_package_download(
    tmp_path: Path, outcome: str
):
    stage = _Stage(tmp_path)
    stage.config.mkdir()
    (stage.config / ".credentials").write_text(REGISTRY_LINE)
    base = tmp_path / "container-abc.sqsh"
    if outcome == "cached":
        base.touch()
    stage._executable(
        "enroot",
        r"""
        if [ "$1" = info ]; then
            echo "ENROOT_DATA_PATH=$FAT_CONTAINER_DIR"
            exit 0
        fi
        echo import >> "$FAT_CONTAINER_DIR/calls"
        test "$ENROOT_CONFIG_PATH" = "$FAT_ENROOT_CONFIG_PATH" || exit 2
        grep -q registry-test-only "$ENROOT_CONFIG_PATH/.credentials" || exit 3
        test "$OUTCOME" != failure || exit 4
        touch "$3"
        """,
    )
    stage._executable("sleep", "exit 0\n")
    build = tmp_path / "inline.sh"
    build.write_text(
        'test ! -e "$FAT_ENROOT_CONFIG_PATH" && test -s "$ARTIFACTORY_NETRC" && touch "$1"\n'
    )
    env = dict(
        os.environ,
        PATH=f"{stage.bin_dir}:{os.environ['PATH']}",
        OUTCOME=outcome,
        FAT_CONTAINER_DIR=str(tmp_path),
        FAT_CONTAINER="registry.example#image@sha256:abc",
        FAT_ENROOT_CONFIG_PATH=str(stage.config),
        ARTIFACTORY_NETRC=str(stage.netrc),
        FAT_SQSH_PATH=str(stage.fat_sqsh),
        FAT_BUILD_SCRIPT_PATH=str(build),
        FAT_LLM_TAR_ARTIFACT_PATH="test",
        FAT_TAR_NAME="test.tar.gz",
    )
    result = subprocess.run(
        ["bash", str(PREPARE_CONTAINER.with_name("fat_build_sbatch_body.sh"))],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (result.returncode == 0) == (outcome != "failure"), result.stderr
    assert (tmp_path / "calls").exists() == (outcome != "cached")
    assert stage.fat_sqsh.exists() == (outcome != "failure")
    assert not stage.config.exists()
    assert not stage.netrc.exists()
