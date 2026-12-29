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

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
BASH_UTILS = REPO_ROOT / "jenkins" / "scripts" / "bash_utils.sh"
SLURM_INSTALL = REPO_ROOT / "jenkins" / "scripts" / "slurm_install.sh"
L0_TEST = REPO_ROOT / "jenkins" / "L0_Test.groovy"
BUILD_GROOVY = REPO_ROOT / "jenkins" / "Build.groovy"
# The pipelines that run the read helper against the aws location with a netrc they write.
BUILD_ARTIFACT_READERS = (
    L0_TEST,
    REPO_ROOT / "jenkins" / "BuildDockerImage.groovy",
    REPO_ROOT / "jenkins" / "BoltProfileGen.groovy",
    REPO_ROOT / "jenkins" / "L0_MergeRequest.groovy",
)
AWS_HOST = "artifactory.nvidia.com"

# The launcher copies the scripts into the job workspace under this per-job prefix.
JOB_PREFIX = "cluster-multi_node_test-0a1b2c-"
ARTIFACT_PATH = (
    "sw-tensorrt-generic/llm-artifacts/LLM/main/L0_MergeRequest_PR/1234/TensorRT-LLM.tar.gz"
)
CREDENTIAL_ID = "test-reader-credential"
NETRC_PASSWORD = "netrc-password-5d1e9c0a"
PAYLOAD = "packaged build contents\n"
# What the job script exports for the read helper.
HELPER_ENVIRONMENT = ("ARTIFACTORY_NETRC", "ARTIFACTORY_CREDENTIAL_ID")

# Stands in for fetch_build_artifact.sh. It records its arguments, the environment it sees, and
# whether the netrc exists, and plays back the planned exit statuses, one per call; the last one
# repeats. A successful call writes the packaged build to <dest-file>; a failed one leaves a partial
# file there, which must never be moved into place.
_FETCH_STUB = r"""
import json
import os
import sys

with open(os.environ["FETCH_STUB_LOG"], "a", encoding="utf-8") as log:
    log.write(
        json.dumps(
            {
                "args": sys.argv[1:],
                "env": {name: os.environ.get(name) for name in json.loads(os.environ["FETCH_STUB_ENV"])},
                "netrc_present": os.path.isfile(os.environ.get("ARTIFACTORY_NETRC", "")),
            }
        )
        + "\n"
    )
with open(os.environ["FETCH_STUB_LOG"], encoding="utf-8") as log:
    call_index = len(log.readlines()) - 1
statuses = json.loads(os.environ["FETCH_STUB_STATUSES"])
status = statuses[min(call_index, len(statuses) - 1)]
with open(sys.argv[2], "w", encoding="utf-8") as dest:
    dest.write(os.environ["FETCH_STUB_PAYLOAD"] if status == 0 else "partial")
sys.exit(status)
"""


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.parametrize("with_timeout", (False, True))
def test_retry_command_returns_terminal_status(with_timeout: bool) -> None:
    env = os.environ.copy()
    env["BASH_UTILS"] = str(BASH_UTILS)
    env["WITH_TIMEOUT"] = "1" if with_timeout else "0"

    command = r"""
set -e
source "$BASH_UTILS"
attempt=0

sleep() {
    :
}

timeout() {
    [[ "${1-}" == "1800" ]] || exit 90
    shift
    "$@"
}

fail() {
    attempt=$((attempt + 1))
    return 23
}

retry_args=(3 0)
if [[ "$WITH_TIMEOUT" == "1" ]]; then
    retry_args+=(--timeout 1800)
fi

if retry_command "${retry_args[@]}" fail; then
    exit 99
else
    rc=$?
fi
[[ "$rc" -eq 23 ]]
[[ "$attempt" -eq 3 ]]
"""
    result = subprocess.run(
        ["bash", "-c", command], env=env, capture_output=True, text=True, timeout=60
    )

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


@pytest.mark.parametrize(
    ("retry_on", "attempts"), (("23", 3), ("7,124", 1)), ids=("listed", "not-listed")
)
def test_retry_command_retries_only_the_listed_statuses(retry_on: str, attempts: int) -> None:
    env = os.environ.copy()
    env["BASH_UTILS"] = str(BASH_UTILS)
    env["RETRY_ON"] = retry_on
    env["ATTEMPTS"] = str(attempts)

    command = r"""
set -e
source "$BASH_UTILS"
attempt=0

sleep() {
    :
}

fail() {
    attempt=$((attempt + 1))
    return 23
}

if retry_command 3 0 --retry-on "$RETRY_ON" fail; then
    exit 99
else
    rc=$?
fi
[[ "$rc" -eq 23 ]]
[[ "$attempt" -eq "$ATTEMPTS" ]]
"""
    result = subprocess.run(
        ["bash", "-c", command], env=env, capture_output=True, text=True, timeout=60
    )

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


@pytest.mark.parametrize(
    "missing", ("tarName", "llmTarArtifactPath", "resourcePathNode", "stageName", "pytestCommand")
)
def test_slurm_install_requires_artifact_inputs(missing: str) -> None:
    env = os.environ.copy()
    env.update(
        {
            "tarName": "/tmp/TensorRT-LLM.tar.gz",
            "llmTarArtifactPath": ARTIFACT_PATH,
            "resourcePathNode": "/tmp",
            "stageName": "test-stage",
            "pytestCommand": "pytest",
        }
    )
    env.pop(missing)

    result = subprocess.run(
        ["bash", str(SLURM_INSTALL)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert f"{missing} is required" in result.stderr


@dataclass
class _Run:
    """Outcome of running slurm_install.sh from a job workspace."""

    returncode: int
    stdout: str
    stderr: str
    fetch_calls: list[dict[str, object]]
    archive: Path
    netrc: Path
    netrc_at_extraction: bool

    @property
    def output(self) -> str:
        return self.stdout + self.stderr


def _run_slurm_install(
    tmp_path: Path,
    statuses: list[int],
    step_num_nodes: int = 1,
    *,
    cpp_bundle: bool = False,
    fat: bool = False,
    populate_fat_dir: bool = True,
) -> _Run:
    """Run slurm_install.sh as a node of a Slurm job does, up to extracting the downloaded package.

    The script, bash_utils.sh, and a stub read helper sit in a job workspace under one per-job
    prefix, as the launcher copies them. A stub ``tar`` records its arguments and whether the
    test's netrc still exists, and exits 42, which ends the setup right after the download; a stub
    ``sleep`` makes the retry interval instant, and a stub ``timeout`` records each attempt's limit
    before running the attempt. The node is one of the ``step_num_nodes`` nodes of the step;
    SLURM_NODEID only names its temporary file.
    """
    workspace = tmp_path / "job-workspace"
    workspace.mkdir()
    install = workspace / f"{JOB_PREFIX}slurm_install.sh"
    install.write_text(
        SLURM_INSTALL.read_text().replace(
            "resourcePathNode=/tmp", 'resourcePathNode="$TEST_RESOURCE_DIR"'
        )
    )
    shutil.copy(BASH_UTILS, workspace / f"{JOB_PREFIX}bash_utils.sh")
    stub_script = tmp_path / "fetch_stub.py"
    stub_script.write_text(_FETCH_STUB, encoding="utf-8")
    _write_executable(
        workspace / f"{JOB_PREFIX}fetch_build_artifact.sh",
        f'exec {shlex.quote(sys.executable)} -I -S {shlex.quote(str(stub_script))} "$@"\n',
    )

    bin_dir = tmp_path / "stub_bin"
    bin_dir.mkdir()
    _write_executable(
        bin_dir / "tar",
        '#!/bin/bash\nprintf "%s\\n" "$@" > "$TAR_STUB_LOG"\n'
        'if [ -e "$TAR_STUB_NETRC" ]; then touch "$TAR_STUB_NETRC_SEEN"; fi\n'
        'if [[ "$TEST_CPP_BUNDLE" == 1 && "$2" == */TensorRT-LLM.tar.gz ]]; then\n'
        '  mkdir -p "$TEST_RESOURCE_DIR/TensorRT-LLM/src"\n  exit 0\nfi\nexit 42\n',
    )
    for command in ("apt-get", "pip3"):
        _write_executable(
            bin_dir / command,
            '#!/bin/bash\nprintf "%s\\n" "$*" >> "$INSTALL_STUB_LOG"\nexit 0\n',
        )
    _write_executable(bin_dir / "sleep", '#!/bin/bash\necho "$@" >> "$SLEEP_STUB_LOG"\n')
    _write_executable(
        bin_dir / "timeout", '#!/bin/bash\necho "$1" >> "$TIMEOUT_STUB_LOG"\nshift\nexec "$@"\n'
    )

    netrc = workspace / "artifactory-netrc"
    netrc.write_text(
        f"machine artifactory.nvidia.com login ci-reader password {NETRC_PASSWORD}\n",
        encoding="utf-8",
    )
    netrc.chmod(0o600)

    resource_dir = tmp_path / "resource"
    resource_dir.mkdir()
    fat_dir = tmp_path / "opt-trtllm-fat"
    if fat and populate_fat_dir:
        (fat_dir / "TensorRT-LLM" / "src").mkdir(parents=True)
        (fat_dir / "trtllm_installed.txt").write_text(f"{ARTIFACT_PATH}\n", encoding="utf-8")
    cpp_artifact_path = ARTIFACT_PATH.rsplit("/", 1)[0] + "/cpp-tests-TensorRT-LLM.tar.gz"
    fetch_log = tmp_path / "fetch_calls.jsonl"
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in (*HELPER_ENVIRONMENT, "llmTarfile", "GITHUB_CLONE_TOKEN", "BASH_ENV")
        and not name.startswith("SLURM_")
    }
    env.update(
        {
            "PATH": os.pathsep.join((str(bin_dir), env.get("PATH", os.defpath))),
            "HOME": str(tmp_path),
            "tarName": "TensorRT-LLM.tar.gz",
            "llmTarArtifactPath": ARTIFACT_PATH,
            "resourcePathNode": str(resource_dir),
            "stageName": "RTX5090-CPP-1" if cpp_bundle else "test-stage",
            "pytestCommand": "pytest",
            "cppTestTarArtifactPath": cpp_artifact_path if cpp_bundle else "",
            "SKIP_INSTALL": "1" if fat else "0",
            "FAT_SQSH_DIR": str(fat_dir),
            "TEST_CPP_BUNDLE": "1" if cpp_bundle else "0",
            "TEST_RESOURCE_DIR": str(resource_dir),
            "INSTALL_STUB_LOG": str(tmp_path / "install_args.txt"),
            "SLURM_LOCALID": "0",
            "SLURM_JOB_ID": "4321",
            "SLURM_STEP_ID": "0",
            "SLURM_STEP_NUM_NODES": str(step_num_nodes),
            "SLURM_NODEID": "2",
            "ARTIFACTORY_NETRC": str(netrc),
            "ARTIFACTORY_CREDENTIAL_ID": CREDENTIAL_ID,
            "FETCH_STUB_LOG": str(fetch_log),
            "FETCH_STUB_ENV": json.dumps(HELPER_ENVIRONMENT),
            "FETCH_STUB_STATUSES": json.dumps(statuses),
            "FETCH_STUB_PAYLOAD": PAYLOAD,
            "TAR_STUB_LOG": str(tmp_path / "tar_args.txt"),
            "TAR_STUB_NETRC": str(netrc),
            "TAR_STUB_NETRC_SEEN": str(tmp_path / "tar_saw_netrc"),
            "SLEEP_STUB_LOG": str(tmp_path / "sleep_args.txt"),
            "TIMEOUT_STUB_LOG": str(tmp_path / "timeout_args.txt"),
        }
    )
    result = subprocess.run(
        ["bash", str(install)], env=env, capture_output=True, text=True, timeout=60
    )
    fetch_calls = (
        [json.loads(line) for line in fetch_log.read_text(encoding="utf-8").splitlines()]
        if fetch_log.exists()
        else []
    )
    run = _Run(
        result.returncode,
        result.stdout,
        result.stderr,
        fetch_calls,
        resource_dir / "TensorRT-LLM.tar.gz",
        netrc,
        (tmp_path / "tar_saw_netrc").exists(),
    )

    # The job script traces its commands, and the netrc reaches the helper only by path.
    assert any(line.startswith("+") for line in run.stderr.splitlines())
    assert NETRC_PASSWORD not in run.output
    for call in run.fetch_calls:
        expected_destinations = {
            ARTIFACT_PATH: f"{run.archive}.tmp.4321.2",
            cpp_artifact_path: str(resource_dir / "cpp-tests-TensorRT-LLM.tar.gz"),
        }
        assert call["args"][1] == expected_destinations[call["args"][0]]
        assert call["env"] == {
            "ARTIFACTORY_NETRC": str(netrc),
            "ARTIFACTORY_CREDENTIAL_ID": CREDENTIAL_ID,
        }
        # Every attempt, retries included, still finds the netrc.
        assert call["netrc_present"]
    assert list(resource_dir.glob("*.tmp.*")) == []
    return run


@pytest.mark.parametrize("fat", (False, True))
def test_slurm_install_cpp_bundle_uses_existing_credentials(tmp_path: Path, fat: bool) -> None:
    run = _run_slurm_install(tmp_path, [0], cpp_bundle=True, fat=fat)
    assert run.returncode == 42, run.output
    assert len(run.fetch_calls) == (1 if fat else 2)
    cpp_archive = run.archive.parent / "cpp-tests-TensorRT-LLM.tar.gz"
    assert cpp_archive.read_text() == PAYLOAD
    assert (tmp_path / "tar_args.txt").read_text().splitlines() == [
        "-zxf",
        str(cpp_archive),
        "-C",
        str(run.archive.parent / "TensorRT-LLM/src"),
    ]
    assert not run.netrc_at_extraction
    assert not run.netrc.exists()
    if fat:
        linked = run.archive.parent / "TensorRT-LLM"
        assert linked.is_symlink()
        assert linked.resolve() == (tmp_path / "opt-trtllm-fat" / "TensorRT-LLM").resolve()
    else:
        assert "requirements-grpc-smg.txt" in (tmp_path / "install_args.txt").read_text()


def test_slurm_install_fat_sqsh_falls_back_when_prebaked_tree_missing(tmp_path: Path) -> None:
    run = _run_slurm_install(tmp_path, [0], fat=True, populate_fat_dir=False)
    assert run.returncode == 42, run.output
    assert "falling back to full install" in run.stdout
    assert len(run.fetch_calls) == 1
    assert run.fetch_calls[0]["args"][0] == ARTIFACT_PATH
    assert not run.netrc_at_extraction
    assert not run.netrc.exists()


def test_slurm_install_missing_cpp_bundle_fails(tmp_path: Path) -> None:
    run = _run_slurm_install(tmp_path, [0, 2], cpp_bundle=True)
    assert run.returncode == 1, run.output
    assert len(run.fetch_calls) == 2
    assert "C++ test artifact download failed:" in run.stdout
    assert not (tmp_path / "tar_args.txt").exists()
    assert not run.netrc.exists()


def test_slurm_install_setup_downloads_package_through_retries(tmp_path: Path) -> None:
    run = _run_slurm_install(tmp_path, [4, 0])

    assert run.returncode == 42, run.output
    assert (tmp_path / "tar_args.txt").read_text(encoding="utf-8").split() == [
        "-zxf",
        str(run.archive),
    ]
    assert run.archive.read_text(encoding="utf-8") == PAYLOAD
    assert len(run.fetch_calls) == 2
    assert (tmp_path / "timeout_args.txt").read_text(encoding="utf-8").split() == ["1800", "1800"]
    assert len((tmp_path / "sleep_args.txt").read_text(encoding="utf-8").splitlines()) == 1


def test_slurm_install_setup_deletes_the_netrc_before_extracting_the_package(
    tmp_path: Path,
) -> None:
    run = _run_slurm_install(tmp_path, [4, 0])

    assert run.returncode == 42, run.output
    # On one node, the netrc is gone before the package is extracted.
    assert not run.netrc_at_extraction
    assert not run.netrc.exists()


def test_slurm_install_setup_fails_after_retrying_a_failed_transfer(tmp_path: Path) -> None:
    run = _run_slurm_install(tmp_path, [4])

    assert run.returncode == 1, run.output
    assert len(run.fetch_calls) == 3
    assert f"Artifact download failed: {ARTIFACT_PATH}" in run.stdout
    assert not run.archive.exists()
    assert not (tmp_path / "tar_args.txt").exists()
    assert not run.netrc.exists()


@pytest.mark.parametrize("status", (2, 3, 64), ids=("absent", "rejected", "usage-error"))
def test_slurm_install_setup_does_not_retry_a_final_failure(tmp_path: Path, status: int) -> None:
    run = _run_slurm_install(tmp_path, [status])

    assert run.returncode == 1, run.output
    # The helper's other failures are final: one attempt, and no wait.
    assert len(run.fetch_calls) == 1
    assert not (tmp_path / "sleep_args.txt").exists()
    assert f"Artifact download failed: {ARTIFACT_PATH}" in run.stdout
    assert not run.archive.exists()
    assert not (tmp_path / "tar_args.txt").exists()
    assert not run.netrc.exists()


def test_slurm_install_setup_retries_an_attempt_that_timed_out(tmp_path: Path) -> None:
    run = _run_slurm_install(tmp_path, [124, 0])

    assert run.returncode == 42, run.output
    assert len(run.fetch_calls) == 2
    assert "Command timed out after 1800s. Attempt 1/3." in run.stdout
    assert run.archive.read_text(encoding="utf-8") == PAYLOAD


def test_slurm_install_setup_leaves_a_shared_netrc_to_the_step_after_a_failure(
    tmp_path: Path,
) -> None:
    run = _run_slurm_install(tmp_path, [2], step_num_nodes=2)

    assert run.returncode == 1, run.output
    # The step's other node may still be downloading with it.
    assert run.netrc.exists()


def _write_netrc(path: Path) -> Path:
    path.write_text(
        f"machine {AWS_HOST} login ci-reader password {NETRC_PASSWORD}\n", encoding="utf-8"
    )
    path.chmod(0o600)
    return path


def _remove_netrc_on_node(netrc: Path, **slurm: str) -> subprocess.CompletedProcess[str]:
    """Run slurm_install.sh's netrc removal as a node of a Slurm step does after its download.

    ``slurm`` sets Slurm variables over node 0 of step 0 of job 4321, the job's first run.
    """
    env = {
        name: value
        for name, value in os.environ.items()
        if name != "BASH_ENV" and not name.startswith("SLURM_")
    }
    env.update(
        {
            "SLURM_INSTALL": str(SLURM_INSTALL),
            "ARTIFACTORY_NETRC": str(netrc),
            "SLURM_JOB_ID": "4321",
            "SLURM_STEP_ID": "0",
            "SLURM_NODEID": "0",
            **slurm,
        }
    )
    return subprocess.run(
        ["bash", "-c", 'source "$SLURM_INSTALL" && remove_artifactory_netrc'],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_slurm_install_deletes_a_shared_netrc_once_every_node_has_downloaded(
    tmp_path: Path,
) -> None:
    netrc = _write_netrc(tmp_path / "artifactory-netrc")

    # The step runs on 2 of the job's 4 nodes.
    first = _remove_netrc_on_node(
        netrc, SLURM_NODEID="1", SLURM_STEP_NUM_NODES="2", SLURM_JOB_NUM_NODES="4"
    )
    assert first.returncode == 0, first.stderr
    # The step's other node may still be downloading with it.
    assert netrc.exists()

    last = _remove_netrc_on_node(
        netrc, SLURM_NODEID="0", SLURM_STEP_NUM_NODES="2", SLURM_JOB_NUM_NODES="4"
    )
    assert last.returncode == 0, last.stderr
    assert not netrc.exists()


@pytest.mark.parametrize(
    ("earlier", "this"),
    (
        ({"SLURM_JOB_ID": "1234"}, {}),
        ({"SLURM_STEP_ID": "1"}, {}),
        ({}, {"SLURM_RESTART_COUNT": "1"}),
    ),
    ids=("other-job", "other-step", "requeued-run"),
)
def test_slurm_install_counts_only_the_nodes_of_its_own_run_of_the_step(
    tmp_path: Path, earlier: dict[str, str], this: dict[str, str]
) -> None:
    netrc = _write_netrc(tmp_path / "artifactory-netrc")

    other = _remove_netrc_on_node(netrc, SLURM_NODEID="1", SLURM_STEP_NUM_NODES="2", **earlier)
    assert other.returncode == 0, other.stderr

    this_node = _remove_netrc_on_node(netrc, SLURM_NODEID="0", SLURM_STEP_NUM_NODES="2", **this)
    assert this_node.returncode == 0, this_node.stderr
    # Node 1 of this run of the step has not finished its download yet.
    assert netrc.exists()


@pytest.mark.parametrize("step_num_nodes", ("two", "0"))
def test_slurm_install_leaves_the_netrc_on_an_unexpected_node_count(
    tmp_path: Path, step_num_nodes: str
) -> None:
    netrc = _write_netrc(tmp_path / "artifactory-netrc")

    run = _remove_netrc_on_node(netrc, SLURM_STEP_NUM_NODES=step_num_nodes)

    assert run.returncode == 0, run.stderr
    assert netrc.exists()


def _l0_test_code_lines() -> list[str]:
    """Return the code lines of jenkins/L0_Test.groovy, as _groovy_code_lines does."""
    return _groovy_code_lines(L0_TEST)


def _groovy_code(path: Path) -> str:
    """Return the code lines of a Groovy file, as _groovy_code_lines does, joined by newlines."""
    return "\n".join(_groovy_code_lines(path))


def _groovy_code_lines(path: Path) -> list[str]:
    """Return the code lines of a Groovy file.

    Whole-line and block comments are dropped, and backslash-continued lines are joined; a
    statement that spans lines without a backslash stays split across them.
    """
    code = []
    in_block_comment = False
    continued = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if in_block_comment:
            in_block_comment = "*/" not in stripped
            continue
        if stripped.startswith("/*"):
            in_block_comment = "*/" not in stripped
            continue
        if stripped.startswith("//"):
            continue
        if line.rstrip().endswith("\\"):
            continued += line.rstrip().rstrip("\\") + " "
            continue
        code.append(continued + line)
        continued = ""
    return code


def _groovy_function_body(lines: list[str], name: str) -> str:
    """Return the top-level Groovy function ``name``, up to the next top-level definition."""
    starts = [index for index, line in enumerate(lines) if re.match(rf"(def|void) {name}\(", line)]
    assert len(starts) == 1, f"expected one top-level definition of {name}"
    start = starts[0]
    end = next(
        (
            index
            for index in range(start + 1, len(lines))
            if lines[index].startswith(("def ", "void "))
        ),
        len(lines),
    )
    return "\n".join(lines[start:end])


def _enclosing_blocks(lines: list[str], index: int) -> list[str]:
    """Return the openers of the blocks around ``lines[index]``, innermost first, by indentation."""
    openers = []
    indent = len(lines[index]) - len(lines[index].lstrip())
    for line in reversed(lines[:index]):
        stripped = line.strip()
        line_indent = len(line) - len(stripped) if stripped else indent
        if line_indent < indent and stripped.endswith("{"):
            openers.append(stripped)
            indent = line_indent
    return openers


def test_l0_reads_packaged_builds_through_fetch_helper() -> None:
    lines = _l0_test_code_lines()
    definitions = [line for line in lines if re.match(r"\s*def fetchBuildArtifact\(", line)]
    assert len(definitions) == 1
    body = _groovy_function_body(lines, "fetchBuildArtifact")
    assert "llmExecStepWithRetry" in body
    assert "withBuildArtifactReader(pipeline)" in body
    assert "bash '${reader.helper}'" in body
    reader = _groovy_function_body(lines, "withBuildArtifactReader")
    assert "def helper = readHelperPath(pipeline, tmpDir)" in reader
    assert "body([helper: helper, netrc: netrcPath," in reader
    helper_body = _groovy_function_body(lines, "readHelperPath")
    assert "fetch_build_artifact.sh" in helper_body
    assert "unstash(FETCH_BUILD_ARTIFACT_STASH)" in helper_body


def _fetch_script(command: str) -> str:
    r"""Build the script that fetchBuildArtifact runs around the read helper, from the Groovy source.

    The string is put together as Groovy does: its literals are joined, ``${name}`` takes the value
    of the local variable or top-level constant, and ``\$`` and ``\"`` become ``$`` and ``"``.
    """
    body = _groovy_function_body(_l0_test_code_lines(), "fetchBuildArtifact")
    start = body.index("def script = ")
    literals = []
    for line in body[start:].splitlines():
        literals += re.findall(r'"((?:[^"\\]|\\.)*)"', line)
        if not line.rstrip().endswith("+"):
            break
    values = {
        "command": command,
        **dict(
            re.findall(
                r"^(FETCH_[A-Z_]+) = (\d+)$", L0_TEST.read_text(encoding="utf-8"), re.MULTILINE
            )
        ),
    }
    script = re.sub(r"(?<!\\)\$\{(\w+)\}", lambda match: values[match[1]], "".join(literals))
    return re.sub(r'\\(["$\\])', r"\1", script)


@pytest.mark.parametrize("status", (0, 2, 3, 4, 64))
def test_l0_fetch_repeats_only_a_failed_transfer(status: int) -> None:
    script = _fetch_script(f"sh -c 'echo result; exit {status}'")

    # Jenkins runs the script of an sh step with -xe.
    result = subprocess.run(["sh", "-xe", "-c", script], capture_output=True, text=True, timeout=60)

    if status == 4:
        # The script fails, so llmExecStepWithRetry repeats the step.
        assert result.returncode == 4, result.stderr
        assert result.stdout == "result\n"
    else:
        # Only the last line is status. Do not lose the payload's own trailing newline.
        assert result.returncode == 0, result.stderr
        assert result.stdout.rsplit("\n", 1) == ["result\n", str(status)]


@pytest.mark.parametrize(
    "reader",
    [
        "runLLMTestlistWithAgent",
        "runLLMTestlistWithSbatch",
        "runLLMDocBuild",
        "runLLMTestlistOnPlatformImpl",
    ],
)
def test_l0_packaged_build_reader_downloads_through_fetch_helper(reader: str) -> None:
    body = _groovy_function_body(_l0_test_code_lines(), reader)

    if reader in ("runLLMTestlistWithAgent", "runLLMTestlistWithSbatch"):
        assert body.count("prepareDispatcher(") == 1
        prepare = _groovy_function_body(_l0_test_code_lines(), "prepareDispatcher")
        assert (
            'fetchBuildArtifact(pipeline, llmTarArtifactPath, tarName, "download", reader)'
            in prepare
        )
    else:
        assert re.search(r"\bfetchBuildArtifact\(pipeline, [^,]+, [^,)]*tarName[^,)]*\)", body)


def test_l0_has_no_direct_download_of_packaged_builds() -> None:
    package_names = ("llmTarfile", "llmTarArtifactPath", "TARNAME", "tarName")
    package_downloads = [
        line.strip()
        for line in _l0_test_code_lines()
        if re.search(r"\b(wget|curl)\b", line) and any(name in line for name in package_names)
    ]

    assert package_downloads == []


def test_fat_sqsh_builder_reads_the_package_through_fetch_helper() -> None:
    scripts_dir = REPO_ROOT / "jenkins" / "scripts"
    inline = (scripts_dir / "fat_build_inline.sh").read_text(encoding="utf-8")
    body = (scripts_dir / "fat_build_sbatch_body.sh").read_text(encoding="utf-8")
    prepare = (scripts_dir / "prepare_container.sh").read_text(encoding="utf-8")

    code_lines = [
        line for line in inline.splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]
    assert not [line for line in code_lines if re.search(r"\b(wget|curl)\b", line)]
    assert re.search(
        r'bash "\$FAT_FETCH_HELPER_PATH" "\$LLM_TAR_ARTIFACT_PATH" "\$WORK_DIR/\$TAR_NAME"',
        inline,
    )
    # The builder and Prepare Container delete the builder's netrc.
    assert "trap removeNetrc EXIT" in body
    assert "trap removeUnusedNetrc EXIT" in prepare

    # The fat sqsh is named once on the controller; the builder and Prepare Container use that
    # path as given, so the reader and the writer can never disagree on it.
    for script in (body, prepare):
        assert script.count("fatSqshPath=") == 1
        assert 'fatSqshPath="${FAT_SQSH_PATH}"' in script
        assert "sha256sum" not in script.split('fatSqshPath="${FAT_SQSH_PATH}"', 1)[1]
    l0_lines = _l0_test_code_lines()
    compute = _groovy_function_body(l0_lines, "extractDispatcher")
    # Keyed by commit rather than by the per-pipeline artifact path, so pipelines that test the
    # same commit share one fat sqsh.
    assert "def commit = env.artifactCommit ?: env.gitlabCommit" in compute
    # Without a commit, the artifact path, unique per pipeline, keeps the name from being shared.
    assert "escapeShellDoubleQuoted(llmTarArtifactPath)" in compute
    assert "def commitTag = commit ? commit.take(8) : hashes[2].take(8)" in compute
    # Each flow names the fat sqsh once and hands that one path to every consumer.
    dispatcher = _groovy_function_body(l0_lines, "prepareDispatcher")
    assert dispatcher.count("extractDispatcher(") == 1
    assert "files += fatBuilderFiles(cluster, jobWorkspace, jobUID, result," in dispatcher
    builder = _groovy_function_body(l0_lines, "fatBuilderFiles")
    assert builder.count("fatSqshPath: dispatcher.path,") == 2
    assert (
        'def name = "fat-commit-${commitTag}-image-${imageTag}-${packageTag}-script-${scriptHash}"'
        in compute
    )


def test_l0_slurm_job_gets_the_read_helper_and_its_netrc() -> None:
    lines = _l0_test_code_lines()
    body = _groovy_function_body(lines, "runLLMTestlistWithSbatch")
    body_lines = body.splitlines()
    dispatcher = _groovy_function_body(lines, "prepareDispatcher")

    # The helper from the run's commit goes beside slurm_install.sh, which finds it by its own
    # file name.
    assert (
        'def scriptFetchHelperPathNode = "${jobWorkspace}/${jobUID}-fetch_build_artifact.sh"'
        in dispatcher
    )
    assert "withBuildArtifactReader(pipeline, sbatch?.tmpDir)" in dispatcher
    assert (
        'def files = [[local: reader.helper, remote: scriptFetchHelperPathNode, mode: "755"]]'
        in dispatcher
    )
    # It goes up with the fat sqsh builder's files when the cluster has a builder, which reads
    # the package with it too, and with the job's files otherwise.
    builder, other = dispatcher.split("if (useFatBuilder) {", 1)[1].rsplit("} else {", 1)
    assert "files += fatBuilderFiles(" in builder
    assert "uploadToSlurmWorkspace(pipeline, remote, jobWorkspace, files," in builder
    assert "result.pendingFiles = []" in builder
    assert "result.pendingFiles = files" in other
    assert "def jobFiles = dispatcher.pendingFiles + [" in body

    # Every job gets the helper's netrc, since the helper on the node reads the package from
    # artifactory.nvidia.com.
    netrc_writes = [
        index
        for index, line in enumerate(body_lines)
        if "trtllm_utils.writeArtifactoryNetrc(artifactoryNetrcPathLocal)" in line
    ]
    assert len(netrc_writes) == 1
    openers = _enclosing_blocks(body_lines, netrc_writes[0])
    assert 'stage("Initialize Test") {' in openers
    within_stage = openers[: openers.index('stage("Initialize Test") {')]
    assert [opener for opener in within_stage if opener.startswith("if")] == [
        "if (!withholdNetrcOnFailover || shouldCopySanityNetrc(pipeline, remote, jobWorkspace)) {"
    ]
    assert (
        "jobFiles += [[local: artifactoryNetrcPathLocal, remote: artifactoryNetrcPathNode,"
        ' mode: "600", resendOnFailover: true]]' in body
    )

    # Before the netrc reaches the job workspace, the attempt's job is registered for the off-pod
    # cleanup under an entry of its own, whatever an earlier attempt left registered.
    registrations = [
        index
        for index, line in enumerate(body_lines)
        if "registerSlurmResource(stageName, [clusterName: partition.clusterName, jobUID: jobUID,"
        " usedSbatch: true])" in line
    ]
    assert len(registrations) == 1
    assert registrations[0] < netrc_writes[0]
    openers = _enclosing_blocks(body_lines, registrations[0])
    within_stage = openers[: openers.index('stage("Initialize Test") {')]
    assert [opener for opener in within_stage if opener.startswith("if")] == []
    register = _groovy_function_body(lines, "registerSlurmResource")
    assert 'id: "${stageName}/slurm/${fields.jobUID ?: fields.nodeName}"' in register

    # The job script exports what the helper and slurm_install.sh read, with no condition.
    # llmTarfile is the URL that --exists resolved on the agent, for the older slurm_install.sh
    # inside a package built before the helper existed.
    exports = [line.strip() for line in body_lines if re.search(r"\bexport \w+=", line)]
    for name, value in (
        ("llmTarArtifactPath", "$llmTarArtifactPath"),
        ("ARTIFACTORY_NETRC", "$artifactoryNetrcPathNode"),
        ("ARTIFACTORY_CREDENTIAL_ID", "$LLM_ARTIFACTS_CREDENTIALS_ID"),
        ("llmTarfile", "$llmTarfile"),
    ):
        assert [line for line in exports if re.search(rf"\bexport {name}=", line)] == [
            f"export {name}={value}"
        ]
    # The helper takes no location from its environment, and the job script exports none.
    assert "LLM_ARTIFACTS_PRIMARY" not in body
    assert "llmTarfileSha1" not in body
    assert "llmTarfileOnAws" not in body

    # A retry that reuses the job workspace keeps both files.
    keep_list = re.search(r"def filesToKeepWhenRetry = dispatcher\.keep \+ \[([^\]]*)\]", body)
    assert keep_list
    assert {"artifactoryNetrcPathNode", "jobEnvPathNode"} <= {
        item.strip() for item in keep_list[1].split(",")
    }
    assert "result.keep = files.collect { it.remote }" in builder
    assert "result.keep = [scriptFetchHelperPathNode]" in other

    # The shared library writes the netrc, with one entry that names its host; a "default" entry
    # would send the token to every host, including the CDN. The pipeline writes no netrc of its
    # own for the helper.
    assert _netrc_writers(lines) == []


def _sbatch_initialize_test_lines() -> list[str]:
    """Return the code lines of the Initialize Test stage of the sbatch flow."""
    body_lines = _groovy_function_body(
        _l0_test_code_lines(), "runLLMTestlistWithSbatch"
    ).splitlines()
    start = next(i for i, line in enumerate(body_lines) if 'stage("Initialize Test") {' in line)
    end = next(
        i
        for i in range(start + 1, len(body_lines))
        if 'stage("[${stageName}] Prepare Container") {' in body_lines[i]
    )
    return body_lines[start:end]


def _upload_entries(code: str) -> dict[str, list[str]]:
    """Return the uploadToSlurmWorkspace entries in ``code``, by the expression of their remote path."""
    entries: dict[str, list[str]] = {}
    for entry in re.findall(r"\[(?:local|text): [^\[\]]*\]", code):
        remote = re.search(r"remote: ([^,\]]+)", entry)
        assert remote, entry
        entries.setdefault(remote.group(1).strip(), []).append(entry)
    return entries


def test_l0_slurm_initialize_test_uploads_in_two_batches() -> None:
    lines = _l0_test_code_lines()
    body = _groovy_function_body(lines, "runLLMTestlistWithSbatch")
    before_failover, replay = body.split("CloudManager.withSlurmFrontendFailover(", 1)
    assert "def uploadedBatches = [fatBuilder: false, job: false]" in before_failover
    assert "String testListPathLocal = null" in before_failover
    assert "boolean hasCbtsTestList = false" in before_failover
    stage_lines = _sbatch_initialize_test_lines()
    stage = "\n".join(stage_lines)
    dispatcher = _groovy_function_body(lines, "prepareDispatcher")
    builder = _groovy_function_body(lines, "fatBuilderFiles")
    upload = _groovy_function_body(lines, "uploadToSlurmWorkspace")

    # Every file reaches the frontend through one of two uploads, each a single ssh round trip.
    assert "copyFileToRemoteHost(" not in stage + dispatcher
    assert "sshUserCmd(" not in stage + dispatcher
    assert upload.count("sshUserCmd(") == 1
    assert "batchUploaded ? filterFailoverUploadFiles(files) : files" in upload
    assert "slurmUploadScripts(stageDir, workspace, entries)" in upload
    # An interrupted upload must leave its own batch eligible for a full retry.
    for code, flag in ((dispatcher, "fatBuilder"), (stage, "job")):
        assert code.count("uploadToSlurmWorkspace(") == 1
        call = code.index("uploadToSlurmWorkspace(")
        assert f"uploadedBatches.{flag}" in code[call:].splitlines()[0].replace("?.", ".")
        assert code.count(f"uploadedBatches.{flag} = true") == 1
        assert call < code.index(f"uploadedBatches.{flag} = true")

    def first(text: str) -> int:
        return next(i for i, line in enumerate(stage_lines) if text in line)

    # The job is registered before anything reaches its workspace. The fat sqsh builder's files
    # go up as soon as the package names the fat sqsh, and the builder is submitted right after
    # them, so that it builds while the rest of the stage runs. Everything else goes up last.
    assert (
        first("registerSlurmResource(")
        < first("prepareDispatcher(")
        < first("renderTestDB(")
        < first("uploadToSlurmWorkspace(")
    )
    assert (
        dispatcher.index("extractDispatcher(")
        < dispatcher.index("fatBuilderFiles(")
        < dispatcher.index("uploadToSlurmWorkspace(")
        < dispatcher.index("submitFatBuilderEarly(")
    )
    assert "jobFiles +=" not in stage[stage.index("uploadToSlurmWorkspace(") :]
    dispatch_lines = dispatcher.splitlines()
    transfer = next(i for i, line in enumerate(dispatch_lines) if "uploadToSlurmWorkspace(" in line)
    assert _enclosing_blocks(dispatch_lines, transfer)[:2] == ["try {", "if (useFatBuilder) {"]

    # The upload can finish before sbatch runs. Recheck the BOLT pin even on replay.
    assert "uploadedBatches: uploadedBatches," in before_failover
    guard = "if (!sbatch?.uploadedBatches?.job) {"
    assert dispatcher.index("boltedTarArtifactPath(") < dispatcher.index(guard)
    for operation in ("fetchBuildArtifact(", "extractDispatcher("):
        positions = [i for i, line in enumerate(dispatch_lines) if operation in line]
        assert positions and all(guard in _enclosing_blocks(dispatch_lines, i) for i in positions)

    # A failover must not change the local inputs to the launch script or the TOT waive check.
    for operation in (
        "renderTestDB(",
        'fileExists("${testListPathLocal}.cbts")',
        "mergeWaivesTxt(",
        "reusePassedTestResults(",
    ):
        assert stage.count(operation) == 1
        assert "if (!uploadedBatches.job) {" in _enclosing_blocks(stage_lines, first(operation))
    assert "def expectedTestLists = [testListPathLocal]" in replay

    entries = _upload_entries(stage + dispatcher + builder)
    # Both batches can supply the builder's netrc. Check every occurrence, not just one.
    resent = {
        "artifactoryNetrcPathNode",
        "result.fatNetrc",
        "dispatcher.fatNetrc",
        '"${mxEnrootConfigDirNode}/.credentials"',
    }
    assert resent <= entries.keys()
    for remote, found in entries.items():
        assert all(("resendOnFailover: true" in e) == (remote in resent) for e in found), remote

    # Publish test lists only after the full batch has unpacked.
    atomic = {
        remote for remote, found in entries.items() if any("atomic: true" in e for e in found)
    }
    assert atomic == {
        "testListPathNode",
        '"${testListPathNode}.cbts"',
        "jobEnvPathNode",
        '"${enrootConfigDir}/.credentials"',
        '"${enrootConfigDirNode}/.credentials"',
    }
    # The main registry file has an early upload and a no-builder upload.
    assert all("atomic: true" in entry for remote in atomic for entry in entries[remote])
    # The final name becomes visible only after tar has unpacked the complete file.
    helper = _groovy_function_body(lines, "slurmUploadScripts")
    assert 'String staged = file.atomic ? "${relative}.tmp" : relative' in helper
    assert (
        "renames << \"mv -f '${workspace}/${relative}.tmp' '${workspace}/${relative}'\"" in helper
    )
    assert (
        "def unpack = ([\"mkdir -p '${workspace}'\", \"tar -xpmf - -C '${workspace}'\"] + renames)"
        '.join(" && ")'
    ) in helper
    # The scripts that the frontend and the nodes run stay executable.
    for remote in (
        "scriptRunPathNode",
        "scriptInstallPathNode",
        "scriptBashUtilsPathNode",
        "scriptProfilerEnvPathNode",
        "scriptFetchHelperPathNode",
        "scriptFatBuildPathNode",
        "scriptFatBuildBodyPathNode",
        "scriptPrepareBodyPathNode",
        "scriptFatBuildSbatchPathNode",
        "dispatcher.preparePath",
        "scriptSubmitPathNode",
    ):
        assert entries[remote] and all('mode: "755"' in e for e in entries[remote]), remote


def test_l0_slurm_secrets_reach_the_job_workspace_only_with_mode_600() -> None:
    lines = _l0_test_code_lines()
    dispatcher = _groovy_function_body(lines, "prepareDispatcher")
    stage_lines = _sbatch_initialize_test_lines()
    stage = "\n".join(stage_lines)
    entries = _upload_entries(stage + dispatcher)

    secrets = {
        "artifactoryNetrcPathNode",
        "result.fatNetrc",
        "dispatcher.fatNetrc",
        "jobEnvPathNode",
        "scriptLaunchPathNode",
        '"${enrootConfigDir}/.credentials"',
        '"${enrootConfigDirNode}/.credentials"',
        '"${mxEnrootConfigDirNode}/.credentials"',
    }
    assert {
        remote for remote, found in entries.items() if any('mode: "600"' in e for e in found)
    } == (secrets)
    for remote in secrets:
        # Never printed, and never with a wider mode.
        assert all('mode: "600"' in e and "label:" not in e for e in entries[remote]), remote

    # The early submit keeps the builder's netrc only for a builder of this stage, which reads and
    # then deletes it. A rerun of the closure after a frontend failover sends no second copy to
    # that builder; the last upload sends one again only when Prepare Container may still have to
    # submit this stage's builder.
    for code, remote, guard in (
        (dispatcher, "result.fatNetrc", 'if (!(sbatch?.earlySubmit in ["submitted", "own"])) {'),
        (stage, "dispatcher.fatNetrc", 'if (sbatch.earlySubmit in ["waiting", "failed"]) {'),
    ):
        writes = [i for i, line in enumerate(code.splitlines()) if f"remote: {remote}," in line]
        assert len(writes) == 1
        assert _enclosing_blocks(code.splitlines(), writes[0])[0] == guard

    # The launch script reads the private job environment instead of embedding its values.
    credentials = _groovy_function_body(lines, "writeSlurmCredentials")
    assert "umask 077" in credentials
    assert 'done < "${jobEnvPathNode}"' in stage
    for key in (
        "HF_TOKEN",
        "GITHUB_CLONE_TOKEN",
        "S3_SECRET_KEY",
        "OPEN_SEARCH_DB_CREDENTIALS_PSW",
    ):
        assert f'"{key}=${key}"' in credentials
        assert f"export {key}=" not in stage

    # The local copies exist only for the upload.
    last_upload = max(i for i, line in enumerate(stage_lines) if "uploadToSlurmWorkspace(" in line)
    cleanup = next(
        i for i in range(last_upload, len(stage_lines)) if "} finally {" in stage_lines[i]
    )
    removal = "\n".join(stage_lines[cleanup : cleanup + 5])
    for local in (
        "artifactoryNetrcPathLocal",
        "jobEnvPathLocal",
        "credsLocal",
    ):
        assert f"'${{{local}}}'" in removal, local
    assert "rm -f '${credsLocal}'" in dispatcher.split("} finally {")[1]
    reader = _groovy_function_body(lines, "withBuildArtifactReader")
    assert "rm -f '${netrcPath}'" in reader.split("} finally {")[1]
    assert '"${enrootConfigDir}/.credentials"' in _upload_entries(dispatcher)

    # Files are staged under umask 077 with their final modes, and unpacked with those modes.
    helper = _groovy_function_body(_l0_test_code_lines(), "slurmUploadScripts")
    assert '"umask 077"' in helper
    # Create the private parent under umask 077 before install -D can create it as 0755.
    private = helper.index('if (mode == "600" && relative.contains("/"))')
    install = helper.index("install -D -m ${mode}")
    assert "mkdir -p" in helper[private:install]
    assert "tar -xpmf - -C" in helper
    assert 'if (mode != "755" ||' in helper
    assert "cat '${local}'" not in helper


def test_l0_early_fat_builder_submit_falls_back_to_prepare_container() -> None:
    lines = _l0_test_code_lines()
    early = _groovy_function_body(lines, "submitFatBuilderEarly")
    prepare = (REPO_ROOT / "jenkins" / "scripts" / "prepare_container.sh").read_text(
        encoding="utf-8"
    )

    # The package's prepare_container.sh runs on the frontend. One that predates the submit-only
    # mode, as in an older package that a rerun reuses, would wait on the builder instead.
    assert 'SUBMIT_ONLY="${FAT_BUILD_SUBMIT_ONLY:-0}"' in prepare
    extract = _groovy_function_body(lines, "extractDispatcher")
    assert (
        "grep -q FAT_BUILD_SUBMIT_ONLY TensorRT-LLM/src/jenkins/scripts/prepare_container.sh"
        in extract
    )
    assert 'canSubmitEarly: hashes.contains("submit-only")' in extract
    dispatcher = _groovy_function_body(lines, "prepareDispatcher")
    assert re.search(
        r"if \(sbatch != null && result.canSubmitEarly\) \{\s*sbatch.earlySubmit = submitFatBuilderEarly\(",
        dispatcher,
    )
    assert "env FAT_BUILD_SUBMIT_ONLY=1 ${preparePathNode}" in early
    # A dead frontend reaches the failover; any other failure leaves the builder to Prepare
    # Container.
    assert re.search(r"catch \(InterruptedException e\) \{\s*throw e\s*\}", early)
    assert re.search(
        r"if \(CloudManager\.isSlurmFrontendConnectionFailure\(pipeline, e\)\) \{\s*throw e\s*\}",
        early,
    )

    # The flow acts only on results that the script prints.
    printed = set(re.findall(r"finishSubmitOnly (\w+)", prepare))
    assert printed == {"skipped", "cached", "own", "waiting", "submitted", "failed"}
    sbatch = _groovy_function_body(lines, "runLLMTestlistWithSbatch")
    tested = set()
    for group in re.findall(r"sbatch\??\.earlySubmit in \[([^\]]*)\]", sbatch + dispatcher):
        tested |= set(re.findall(r'"(\w+)"', group))
    assert tested == {"submitted", "own", "waiting", "failed"}
    assert 'echo "FAT_EARLY_SUBMIT_RESULT=$1 cpu_builder_job_id=${2:-none}"' in prepare
    assert "/FAT_EARLY_SUBMIT_RESULT=(\\w+)/" in _groovy_function_body(
        lines, "fatEarlySubmitResult"
    )


def _enroot_cleanup_script(workspace: Path, config: Path, *, agent_finished: bool = False) -> str:
    """Render the single-line cleanup command with all deletion targets under tmp_path."""
    source = L0_TEST.read_text(encoding="utf-8")
    match = re.search(
        r'def cleanUpEnrootConfig\(.*?return """\\\n(.*?)"""\.stripIndent\(\)', source, re.DOTALL
    )
    assert match
    stage = workspace.name
    values = {
        "dir": config,
        "stageId": stage,
        "gpu": "987",
        "agentFinished": str(agent_finished).lower(),
        "wrapper": workspace / f"{stage}-fat_build_sbatch.sh",
        "jobWorkspace": workspace,
    }
    text = re.sub(r"(?<!\\)\$\{(\w+)\}", lambda m: str(values[m[1]]), match[1])
    script = textwrap.dedent(re.sub(r"\\(.)", r"\1", text)).replace("\n", " ")
    assert "/home/svc_tensorrt/bloom/scripts/" not in script
    return script


@pytest.mark.parametrize(
    "stage,after_cancel",
    [("cluster-test-abc", ""), ("cluster-multi_node_test-def", "RUNNING")],
)
def test_l0_slurm_cleanup_cancels_only_the_stages_queued_builder(
    tmp_path: Path, stage: str, after_cancel: str
) -> None:
    workspace = tmp_path / stage
    workspace.mkdir()
    netrc = workspace / "fat-artifactory-netrc"
    netrc.touch()
    config = workspace / "enroot-config" if after_cancel else tmp_path / f"enroot-config-{stage}"
    config.mkdir()
    creds = config / ".credentials"
    creds.touch()
    wrapper = workspace / f"{stage}-fat_build_sbatch.sh"
    # The controller can start our job between the listing and the conditional cancellation.
    listing = (
        f"101 PENDING fat_build_a {wrapper}\n"
        "102 PENDING fat_build_a /peer/other.sh\n"
        f"103 RUNNING fat_build_b {wrapper}\n"
        f"104 PENDING slurm_launch {wrapper}\n"
        f"105 PENDING fat_build_c {wrapper}.x\n"
    )
    (tmp_path / "queue").write_text(listing)
    (tmp_path / "next").write_text(
        f"101 {after_cancel} fat_build_a {wrapper}\n" if after_cancel else ""
    )
    stub = r"""
        squeue() { [[ "${!#}" == "%i %T %j %o" ]] && cat queue; }
        scancel() {
            test -f "$NETRC" || exit 1
            echo "$@" >> cancelled
            cp next queue
        }
    """
    result = subprocess.run(
        ["bash", "-c", stub + _enroot_cleanup_script(workspace, config)],
        cwd=tmp_path,
        env={"PATH": os.defpath, "NETRC": str(netrc)},
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert (tmp_path / "cancelled").read_text().splitlines() == ["--ctld --state=PENDING 101"]
    assert ("ENROOT_CLEANUP_DEFERRED" in result.stdout) == bool(after_cancel)
    assert creds.exists() == netrc.exists() == bool(after_cancel)


@pytest.mark.parametrize(
    "row,agent_finished,deferred",
    [
        ("987 RUNNING gpu /launch", True, True),
        ("987 COMPLETING gpu /launch", False, True),
        ("987 COMPLETING gpu /launch", True, False),
        ("988 COMPLETING {stage} /launch", True, True),
        ("987 COMPLETING gpu /launch\n201 SUSPENDED fat_build_a {wrapper}", True, True),
        ("202 PENDING fat_build_b (null)", False, True),
        (None, False, True),
    ],
)
def test_enroot_cleanup_checks_readers(
    tmp_path: Path, row: str | None, agent_finished: bool, deferred: bool
) -> None:
    config = tmp_path / "enroot-config"
    config.mkdir()
    creds = config / ".credentials"
    creds.touch()
    wrapper = tmp_path / f"{tmp_path.name}-fat_build_sbatch.sh"
    listing = (
        "exit 1"
        if row is None
        else "echo " + shlex.quote(row.format(wrapper=wrapper, stage=tmp_path.name))
    )
    stub = "squeue() { " + listing + "; }; scancel() { exit 9; }; "
    result = subprocess.run(
        [
            "bash",
            "-c",
            stub + _enroot_cleanup_script(tmp_path, config, agent_finished=agent_finished),
        ],
        env={"PATH": os.defpath},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert creds.exists() == deferred
    if row is None:
        assert result.returncode == 1
    else:
        assert result.returncode == 0
        assert ("ENROOT_CLEANUP_DEFERRED" in result.stdout.splitlines()) == deferred
        assert ("reason=" in result.stderr) == deferred
        assert "/launch" not in result.stderr and str(wrapper) not in result.stderr


def test_both_slurm_finalizers_keep_deferred_cleanup_registered() -> None:
    lines = _l0_test_code_lines()
    for flow, cleanup, stage in (
        ("runLLMTestlistWithAgent", "cleanUpNodeResources", "nodeName"),
        ("runLLMTestlistWithSbatch", "cleanUpSlurmResources", "jobUID"),
    ):
        caller = _groovy_function_body(lines, flow)
        assert f"cleaned = {cleanup}(" in caller
        assert re.search(
            rf"if \(cleaned\) \{{\s*deregisterSlurmResource\(stageName, {stage}\)", caller
        )
        body = _groovy_function_body(lines, cleanup)
        assert "cleanUpEnrootConfig(" in body and "fat-artifactory-netrc" not in body
        if cleanup == "cleanUpNodeResources":
            # Only a successful Agent run can ignore its own finishing GPU job.
            run = caller.index("executeLLMTestOnSlurm(")
            assert "agentFinished = false" in caller[:run]
            assert "agentFinished = true" in caller[run : caller.index("catch", run)]
            assert re.search(r"cleanUpNodeResources\([^)]*,\s*agentFinished\s*\)", caller)
            assert re.search(r"cleanUpEnrootConfig\([^)]*,\s*agentFinished\s*\)", body)
            assert "agentFinished = false" in body
    assert "ENROOT_CLEANUP_DEFERRED" in _groovy_function_body(lines, "cleanUpSlurmWorkspace")
    recovery = _groovy_function_body(lines, "reconcileSlurmResource")
    assert re.search(r"cleanUpNodeResources\([^)]*entry\.slurmJobId\s*\)", recovery)
    assert "return cleaned" in recovery


def test_l0_reads_build_artifacts_and_pulls_images_with_separate_credential_settings() -> None:
    lines = _l0_test_code_lines()

    # The helper's netrc and the credential name that the helper prints come from one setting:
    # the aws location of the shared library, whose netrc writer binds that location's credential.
    code = "\n".join(lines)
    assert _netrc_writers(lines) == []
    assert _assignments(code, "LLM_ARTIFACTS_CREDENTIALS_ID") == [
        "LLM_ARTIFACTS_LOCATIONS.aws.credential"
    ]
    fetch = _groovy_function_body(lines, "withBuildArtifactReader")
    assert '"ARTIFACTORY_CREDENTIAL_ID=${LLM_ARTIFACTS_CREDENTIALS_ID}",' in fetch
    # The reader gives the helper the netrc that the library writes for the aws location,
    # as the Slurm launcher does.
    assert "trtllm_utils.writeArtifactoryNetrc(netrcPath)" in fetch
    assert '"ARTIFACTORY_NETRC=${netrcPath}",' in fetch

    # The enroot credentials of Slurm jobs and the docker login before an image pull keep the
    # image-pull setting.
    logins = [
        index
        for index, line in enumerate(lines)
        if ("machine %s login %s password %s" in line and '"$ARTIFACTORY_DOCKER_HOST"' in line)
        or "docker login ${ARTIFACTORY_DOCKER_HOST}" in line
    ]
    assert logins
    for index in logins:
        credential = next(line for line in reversed(lines[:index]) if "credentialsId:" in line)
        assert credential.strip() == "credentialsId: ARTIFACTORY_CREDENTIALS_ID,", lines[index]

    # That setting holds the image-pull identity, not the credential that publishes build artifacts.
    publishing = _artifact_location_field(_groovy_code(BUILD_GROOVY), "aws", "credential")
    assert _groovy_string("\n".join(lines), "ARTIFACTORY_CREDENTIALS_ID") != publishing


def test_l0_deletes_checkpoints_with_the_publishing_credential() -> None:
    """A checkpoint delete sends the publishing credential through a netrc."""
    lines = _l0_test_code_lines()
    code = "\n".join(lines)

    # The shared library writes the delete's netrc: it names the location's host and holds the
    # identity that publishes to that location. This pipeline and Build.groovy take the
    # locations from the library, so the location has the one credential in both.
    assert _netrc_writers(lines) == []
    build = _groovy_code(BUILD_GROOVY)
    assert _artifact_location_field(code, "aws", "credential") == _artifact_location_field(
        build, "aws", "credential"
    )

    # The delete goes to the location that the watcher uploads checkpoints to, and to no other.
    delete = _groovy_function_body(lines, "deleteProgressArtifact")
    prepare = _groovy_function_body(lines, "prepareCheckpointWatcher")
    for function in (delete, prepare):
        assert _assignments(function, "location") == ['"aws"']
    assert delete.count('artifactoryRequestStatus(pipeline, "DELETE",') == 1
    # Both addresses are the location's root and the checkpoint's path in its repository.
    assert (
        "def deletePath = trtllm_utils.llmArtifactsLocalRepoPath(location, checkpointPath)"
        in delete
    )
    assert '"${LLM_ARTIFACTS_LOCATIONS[location].root}/${deletePath}", netrcPath)' in delete
    assert 'String path = testResultsDirTarget("test-results") + progressTar' in prepare
    assert (
        'watcherEnv << "CHECKPOINT_TARGETS=${location}=${LLM_ARTIFACTS_LOCATIONS[location].root}/${path}"'
        in prepare
    )

    # It sends the credentials only through that netrc, never on a command line.
    assert "trtllm_utils.writeArtifactoryNetrc(netrcPath, location)" in delete
    request = _groovy_function_body(lines, "artifactoryRequestStatus")
    assert '--netrc-file "$ARTIFACTORY_REQUEST_NETRC"' in request
    assert not re.search(r"(?:^|\s)(?:-u|--user)\s", request)


# The command that runs a stage's tests in the step beside the checkpoint watcher, by the function
# that holds that step.
_TESTS_BESIDE_THE_WATCHER = {
    "runLLMTestlistOnPlatformImpl": "python3 ${llmSrc}/jenkins/scripts/run_tests.py",
    "runLLMTestlistWithSbatch": "${trackCmd}",
}


def test_l0_takes_checkpoints_from_a_watcher_beside_the_tests() -> None:
    """Test steps run the checkpoint watcher in their background; no test stage nests parallel."""
    lines = _l0_test_code_lines()
    code = "\n".join(lines)

    # Blue Ocean cannot draw a parallel step nested in a test stage while the build runs, so the
    # watcher runs in the background of the step that runs the tests.
    assert not re.search(r"\b(runWithCheckpoints|uploadCheckpoint)\(", code)
    assert "CHECKPOINT_UPLOADS" not in L0_TEST.read_text(encoding="utf-8")
    for function, tests in _TESTS_BESIDE_THE_WATCHER.items():
        body = _groovy_function_body(lines, function)
        assert not re.search(r"\bparallel\s*\(", body), function
        assert "def watcher = prepareCheckpointWatcher(pipeline, stageName, postTag)" in body
        assert "removeCheckpointNetrc(pipeline, watcher.netrcDir)" in body, function
        # The tests start only once the watcher has removed its netrc.
        start = body.index("/jenkins/scripts/progress_upload_watcher.sh' &")
        wait = body.index("${checkpointNetrcWait(watcher.netrcDir)}", start)
        body.index(tests, wait)
    netrc_wait = _groovy_function_body(lines, "checkpointNetrcWait")
    assert "rm -rf '${netrcDir}'" in netrc_wait

    # The watcher's netrc is written by the library as the delete's is, for the one location
    # that the watcher uploads to, and no credential is bound in the step that runs the tests.
    prepare = _groovy_function_body(lines, "prepareCheckpointWatcher")
    assert "trtllm_utils.writeArtifactoryNetrc(netrcPath, location)" in prepare
    assert "withCredentials" not in prepare

    # A batch stage copies the job's last results back only once the watcher has stopped taking
    # checkpoints, and asks for the final snapshot after that copy.
    batch = _groovy_function_body(lines, "runLLMTestlistWithSbatch")
    stop = batch.index('touch "\\$PROGRESS_STOP_FILE"')
    busy = batch.index('while [ -e "\\$PROGRESS_STOP_FILE.busy" ]', stop)
    final_copy = batch.index("${scpXmlCmd} && { touch '${finalXmlMarker}'; break; }", busy)
    assert busy < batch.index("${scpCollectionCmd}", busy) < final_copy
    assert busy < batch.index("/results_isolated_*.xml", busy) < final_copy
    batch.index('touch "\\$PROGRESS_DONE_FILE"', final_copy)
    # Its checkpoints, like its final snapshot, wait for the job's results.xml, without which the
    # copy brings nothing back.
    for name in ("SNAPSHOT_REQUIRES", "FINAL_REQUIRES"):
        assert f'"{name}=${{WORKSPACE}}/${{stageName}}/results.xml",' in batch


def test_l0_require_final_slurm_results_accepts_empty_cbts_xml() -> None:
    """Empty CBTS Slurm shards emit results-cbts-empty.xml instead of results.xml."""
    body = _groovy_function_body(_l0_test_code_lines(), "requireFinalSlurmResults")
    assert "!fileExists(finalXmlMarker)" in body
    assert 'fileExists("${stageName}/results.xml")' in body
    assert 'fileExists("${stageName}/results-cbts-empty.xml")' in body


def test_l0_checkpoint_watcher_gets_its_target_only_with_its_netrc() -> None:
    """A netrc that cannot be written leaves the watcher without a target, and the stage goes on."""
    prepare = _groovy_function_body(_l0_test_code_lines(), "prepareCheckpointWatcher")

    # The watcher has one target, which it gets together with the netrc and only after the netrc
    # is written. Nothing between the target and the netrc can fail.
    entry = prepare.index("trtllm_utils.writeArtifactoryNetrc(netrcPath, location)")
    target = prepare.index('watcherEnv << "CHECKPOINT_TARGETS=${location}=', entry)
    netrc = prepare.index('watcherEnv << "CHECKPOINT_NETRC_FILE=${netrcPath}"', target)
    assert prepare.count("CHECKPOINT_TARGETS") == 1
    assert prepare.count("CHECKPOINT_NETRC_FILE") == 1
    assert len(prepare[target:netrc].splitlines()) == 2

    # Each handler of the try block that writes the netrc removes the netrc's directory. Only the
    # one for an interruption throws; the one for an ordinary failure returns no directory, so
    # the watcher prepares its checkpoints without uploading them.
    interrupted = prepare.index("catch (InterruptedException e) {", netrc)
    ordinary = prepare.index("catch (Exception e) {", interrupted)
    on_interruption = prepare[interrupted:ordinary]
    assert on_interruption.count("removeCheckpointNetrc(pipeline, netrcDir)") == 1
    assert on_interruption.count("throw e") == 1
    on_failure = prepare[ordinary:]
    removed = on_failure.index("removeCheckpointNetrc(pipeline, netrcDir)")
    on_failure.index('netrcDir = ""', removed)
    assert "throw" not in on_failure


# A call of a shared-library helper that signs in to the index of TensorRT's internal packages,
# such as trt-test-db: the install, the download, and any other whose name ends as theirs do.
_INDEX_SIGN_IN = re.compile(r"\btrtllm_utils\.\w*FromTensorrtPypi\(")
# What else puts an Artifactory credential on the node: the library's netrc writer, a credential
# binding, and the read helper's callers.
_OTHER_SIGN_INS = ("writeArtifactoryNetrc(", "withCredentials(", "fetchBuildArtifact(")


def test_l0_wheel_sanity_tests_get_no_checkpoint_netrc() -> None:
    """The "Run LLMAPI Test" step's sanity tests run code from the wheel without a credential."""
    lines = _l0_test_code_lines()
    code = "\n".join(lines)

    # The step names its attempt before it starts the sanity tests, and no other step does.
    withheld = "CHECKPOINT_NETRC_WITHHELD << (toStageName(values[0], key) + sanityPostTag)"
    sanity_tests = 'runLLMTestlistOnPlatform(pipeline, gpu_type, "l0_sanity_check"'
    assert code.count("CHECKPOINT_NETRC_WITHHELD <<") == 1
    run_call_start = code.index(sanity_tests, code.index(withheld))
    run_call = code[run_call_start : code.index("\n", run_call_start)]
    assert "toStageName(values[0], key)" in run_call
    assert "sanityPostTag" in run_call

    # For such an attempt, the watcher gets no netrc and no target, so it uploads no checkpoint.
    prepare = _groovy_function_body(lines, "prepareCheckpointWatcher")
    check = prepare.index("if ((stageName + postTag) in CHECKPOINT_NETRC_WITHHELD) {")
    returned = prepare.index('return [netrcDir: "", env: watcherEnv]', check)
    for later in (
        "mktemp",
        "writeArtifactoryNetrc(",
        "CHECKPOINT_TARGETS",
        "CHECKPOINT_NETRC_FILE",
    ):
        assert prepare.index(later) > returned, later

    # The pipelines sign in to the index that serves trt-test-db. The step downloads the package
    # signed in with its other reads, and records the copy among them, before the block that runs
    # code from the wheel and may run it again. From that block to the sanity tests, nothing
    # signs in.
    download = "trtllm_utils.downloadFromTensorrtPypi("
    assert code.count(download) == 1
    downloaded = code.index(download, code.index("def sanityReads = prefetchTestlistReads("))
    wheel_runs = code.index('trtllm_utils.llmRetry(1, "checkPipInstall", {', downloaded)
    assert "sanityReads[testDbRequirement] = " in code[downloaded:wheel_runs]
    tests_start = code.index(sanity_tests, wheel_runs)
    after_wheel = code[wheel_runs:tests_start]
    assert "checkPipInstall(pipeline, wheelFile)" in after_wheel
    assert not _INDEX_SIGN_IN.search(after_wheel)
    for other in _OTHER_SIGN_INS:
        assert other not in after_wheel, other

    # The sanity tests hand those reads on, and they reach renderTestDB.
    assert code[tests_start:].split("\n", 1)[0].rstrip().endswith(", packageFile, sanityReads)")
    wrapper = _groovy_function_body(lines, "runLLMTestlistOnPlatform")
    assert "retryContext, prefetchedPackage, prefetchedReads)" in wrapper
    tests = _groovy_function_body(lines, "runLLMTestlistOnPlatformImpl")
    assert re.search(r"\brenderTestDB\([^\n]*, prefetchedReads\)", tests)

    # renderTestDB signs in to the index once, for a caller that hands over no reads, and binds
    # no Artifactory credential itself: its read of the CBTS archive goes through
    # fetchOrUsePrefetched, which binds none when it is given reads. Given reads, it installs
    # the wheel that the step downloaded, by its path, and names no index and no requirement.
    render = _groovy_function_body(lines, "renderTestDB").splitlines()
    sign_ins = [index for index, line in enumerate(render) if _INDEX_SIGN_IN.search(line)]
    assert len(sign_ins) == 1, "renderTestDB signs in to the index in one place"
    sign_in = sign_ins[0]
    assert "trtllm_utils.installFromTensorrtPypi(" in render[sign_in]
    assert _enclosing_blocks(render, sign_in)[0] == "if (prefetched == null) {"
    for other in _OTHER_SIGN_INS:
        assert other not in "\n".join(render), other
    offline_installs = [index for index, line in enumerate(render) if "testDb.file" in line]
    assert len(offline_installs) == 1, "renderTestDB installs the downloaded copy in one place"
    offline = offline_installs[0]
    # Between the two installs, the else of that check alone is outside the check's first branch.
    depth = len(render[sign_in]) - len(render[sign_in].lstrip())
    outside = [
        line.strip()
        for line in render[sign_in + 1 : offline]
        if line.strip() and len(line) - len(line.lstrip()) < depth
    ]
    assert outside == ["} else {"]
    assert "pip3 install" in render[offline]
    assert "--ignore-installed" in render[offline]
    assert "'${testDb.file}/'*.whl" in render[offline]
    assert not re.search(r"index-url|api/pypi|find-links|testDbRequirement", render[offline])


def test_l0_pip_signs_in_to_the_internal_index_with_one_credential_setting() -> None:
    """Every sign-in to the index of internal packages takes its credential from one setting."""
    code = _groovy_code(L0_TEST)

    # Every sign-in to the index names one setting as its credential, the second argument.
    sign_ins = list(_INDEX_SIGN_IN.finditer(code))
    assert sign_ins
    for call in sign_ins:
        arguments = code[call.end() :]
        assert re.match(r"\s*[^,]+?,\s*TENSORRT_PYPI_CREDENTIALS_ID\s*[,)]", arguments), (
            "a sign-in to the internal index names TENSORRT_PYPI_CREDENTIALS_ID as its "
            f"credential, the second argument: {call[0]}{arguments.splitlines()[0]}"
        )


# A netrc entry that a pipeline writes with printf, which keeps the secret off the command line.
# The two arguments after the format are the login and password variables.
_NETRC_ENTRY = re.compile(r"printf 'machine (?P<host>\S+) login %s password %s")
_USERNAME_PASSWORD_BINDING = re.compile(
    r"usernamePassword\(\s*credentialsId:\s*(?P<credential>[^,]+?),\s*"
    r"usernameVariable:\s*'\w+',\s*passwordVariable:\s*'(?P<password>\w+)'\s*\)"
)


def _assignments(code: str, name: str) -> list[str]:
    """Return the values that a pipeline assigns to a variable, with or without def."""
    return re.findall(rf"^[ \t]*(?:def[ \t]+)?{name}[ \t]*=[ \t]*(.+?)[ \t]*$", code, re.M)


# The aws location's settings, as trtllm_utils.llmArtifactsLocations() of the shared library
# returns them. The library's own tests hold them to the server that its uploads use.
_LIBRARY_LOCATIONS = {
    "aws": {
        "root": "https://artifactory.nvidia.com/artifactory",
        "repo": "sw-tensorrt-llm-generic-local",
        "browseRoot": "https://artifactory.nvidia.com/ui/native",
        "localRepo": "sw-tensorrt-llm-generic-local",
        "credential": "aws-artifactory-credentials",
    },
}


def _netrc_writers(lines: list[str]) -> list[str]:
    """Return a pipeline's own definitions of the netrc writer that the shared library provides."""
    return [line for line in lines if re.match(r"(def|void) writeArtifactoryNetrc\(", line)]


# The helpers that the pipeline files take from the shared library. No pipeline file defines one,
# and Groovy resolves a call only when it runs, so a use without the library's name would fail
# only in the stage that reaches it.
_LIBRARY_HELPERS = (
    "llmArtifactsLocations",
    "llmArtifactsLocation",
    "llmArtifactsLayoutPath",
    "llmArtifactsRepoPath",
    "llmArtifactsLocalRepoPath",
    "llmArtifactsUrl",
    "llmArtifactsHost",
    "llmArtifactsBrowseUrl",
    "writeArtifactoryNetrc",
    "installFromTensorrtPypi",
    "downloadFromTensorrtPypi",
)


@pytest.mark.parametrize(
    "pipeline", sorted((REPO_ROOT / "jenkins").glob("*.groovy")), ids=lambda path: path.name
)
def test_pipelines_take_the_artifact_helpers_from_the_shared_library(pipeline: Path) -> None:
    code = _groovy_code(pipeline)
    for name in _LIBRARY_HELPERS:
        assert set(re.findall(rf"([\w.]*)\b{name}\b", code)) <= {"trtllm_utils."}, name
    # The library has no addArtifactoryNetrcEntry, and no pipeline defines one:
    # writeArtifactoryNetrc adds an entry to a file when its last argument is true.
    assert not re.search(r"\baddArtifactoryNetrcEntry\b", code), "addArtifactoryNetrcEntry"
    # A pipeline that reads the locations' settings takes them from the library, once, and
    # changes none.
    if re.search(r"\bLLM_ARTIFACTS_LOCATIONS\b", code):
        _check_library_locations(code)


# A read of one setting of one location in a pipeline's LLM_ARTIFACTS_LOCATIONS map, which names
# the location with an identifier or a string literal. An assignment to the setting is not a read.
_LOCATION_SETTING_READ = re.compile(
    r"""\bLLM_ARTIFACTS_LOCATIONS(?:\.\w+|\[(?:\w+|"\w+"|'\w+')\])"""
    rf"""\.(?:{"|".join(_LIBRARY_LOCATIONS["aws"])})\b(?![ \t]*(?:[-+*/]|<<)?=(?![=~]))"""
)


def _check_library_locations(code: str) -> None:
    """Check that a pipeline's LLM_ARTIFACTS_LOCATIONS map is the shared library's, unchanged.

    The pipeline assigns the map once, from the library, in a statement that ends on its line.
    Every other use reads one setting of one location, so none can change the map, and none hands
    it to code that could.
    """
    message = "LLM_ARTIFACTS_LOCATIONS is not the shared library's map, unchanged"
    assert _assignments(code, "LLM_ARTIFACTS_LOCATIONS") == [
        "trtllm_utils.llmArtifactsLocations()"
    ], message
    # A next line that starts with a dot would continue the assignment with a call on the
    # library's map.
    assert not re.search(
        r"^[ \t]*(?:def[ \t]+)?LLM_ARTIFACTS_LOCATIONS[ \t]*=[^\n]*\n\s*[?*]?\.", code, re.M
    ), message
    others = [
        line.strip()
        for line in code.splitlines()
        for use in re.finditer(r"\bLLM_ARTIFACTS_LOCATIONS\b", line)
        if not _LOCATION_SETTING_READ.match(line, use.start())
    ]
    assert len(others) == 1, (
        f"{message}: apart from its assignment, every use must read one setting of one location, "
        f"as LLM_ARTIFACTS_LOCATIONS[location].root does. Not such a read: {others}"
    )


def _artifact_location_field(code: str, location: str, field: str) -> str:
    """Return a field of one location in a pipeline's LLM_ARTIFACTS_LOCATIONS map.

    The pipeline takes the map from the shared library and never changes it.
    """
    _check_library_locations(code)
    return _LIBRARY_LOCATIONS[location][field]


@pytest.mark.parametrize(
    "change",
    [
        'LLM_ARTIFACTS_LOCATIONS.aws.credential = "another-credential"',
        'LLM_ARTIFACTS_LOCATIONS["aws"].credential = "another-credential"',
        "LLM_ARTIFACTS_LOCATIONS[location].credential += suffix",
        'LLM_ARTIFACTS_LOCATIONS.aws = [credential: "another-credential"]',
        'LLM_ARTIFACTS_LOCATIONS.aws.put("credential", "another-credential")',
        'LLM_ARTIFACTS_LOCATIONS = [aws: [credential: "another-credential"]]',
        "def locations = LLM_ARTIFACTS_LOCATIONS",
    ],
)
def test_a_changed_locations_map_is_not_taken_for_the_shared_librarys(change: str) -> None:
    code = (
        "LLM_ARTIFACTS_LOCATIONS = trtllm_utils.llmArtifactsLocations()\n"
        "def credential = LLM_ARTIFACTS_LOCATIONS.aws.credential\n"
        'if (LLM_ARTIFACTS_LOCATIONS[location].repo == "sw-tensorrt-llm-generic-local") {\n'
    )
    assert _artifact_location_field(code, "aws", "credential") == "aws-artifactory-credentials"
    with pytest.raises(AssertionError, match="not the shared library's map, unchanged"):
        _artifact_location_field(code + change, "aws", "credential")


@pytest.mark.parametrize(
    "continuation",
    [
        '    .collectEntries { name, settings -> [name, settings + [credential: "another"]] }\n',
        '\n    .each { name, settings -> settings.credential = "another-credential" }\n',
        "    ?.findAll { name, settings -> name != location }\n",
    ],
)
def test_a_locations_map_changed_where_it_is_assigned_is_not_the_shared_librarys(
    continuation: str,
) -> None:
    assignment = "LLM_ARTIFACTS_LOCATIONS = trtllm_utils.llmArtifactsLocations()\n"
    read = "def credential = LLM_ARTIFACTS_LOCATIONS.aws.credential\n"
    assert _artifact_location_field(assignment + read, "aws", "credential")
    with pytest.raises(AssertionError, match="not the shared library's map, unchanged"):
        _artifact_location_field(assignment + continuation + read, "aws", "credential")


def _groovy_string(code: str, expression: str) -> str:
    """Return the string that a Groovy expression in a pipeline holds.

    The expression is a string literal, a field of LLM_ARTIFACTS_LOCATIONS or of a location that
    the shared library returns, or a variable that the pipeline assigns once.
    """
    expression = expression.strip()
    literal = re.fullmatch(r"""(["'])(?P<value>[^"'$]*)\1""", expression)
    if literal:
        return literal["value"]
    library = re.fullmatch(
        r"""trtllm_utils\.llmArtifactsLocation\((["'])(?P<location>\w+)\1\)\.(?P<field>\w+)""",
        expression,
    )
    if library:
        return _LIBRARY_LOCATIONS[library["location"]][library["field"]]
    field = re.fullmatch(r"LLM_ARTIFACTS_LOCATIONS\.(?P<location>\w+)\.(?P<field>\w+)", expression)
    if field:
        return _artifact_location_field(code, field["location"], field["field"])
    assert re.fullmatch(r"\w+", expression), f"cannot evaluate {expression!r}"
    values = _assignments(code, expression)
    assert len(values) == 1, f"expected one assignment of {expression}, found {values}"
    return _groovy_string(code, values[0])


def _names_aws_host(code: str, host: str) -> bool:
    """Tell whether a netrc entry's host is the aws location's.

    That is the literal artifactory.nvidia.com, or a variable whose every assignment derives from
    LLM_ARTIFACTS_LOCATIONS.aws.root. ARTIFACTORY_DOCKER_HOST names the container registry instead.
    """
    variable = re.fullmatch(r"\$\{?(?P<name>\w+)\}?", host)
    if variable is None:
        return host == AWS_HOST
    values = _assignments(code, variable["name"])
    return bool(values) and all(
        value.startswith("LLM_ARTIFACTS_LOCATIONS.aws.root") for value in values
    )


# The arguments of a call of the shared library's netrc writer, from its opening parenthesis: the
# path alone, or the path and a location, or those and the flag that tells whether to keep the
# entries that are there. The location is a variable or a string literal, never the flag.
_WRITER_ARGUMENTS = re.compile(
    r"""\s*\w+(?:\s*,\s*((?!(?:true|false)\b)\w+|"\w+"|'\w+')(?:\s*,\s*(?:true|false))?)?\s*\)"""
)


def _aws_netrc_credential(code: str) -> str:
    """Return the credentialsId expression behind the one netrc entry for the aws host.

    The entry prints its password from a variable, which the nearest usernamePassword binding of
    that variable before the entry fills. A pipeline that leaves the netrc to the shared library
    gets the credential of the library's aws location.
    """
    entries = [
        entry for entry in _NETRC_ENTRY.finditer(code) if _names_aws_host(code, entry["host"])
    ]
    if not entries:
        # The pipeline writes no entry itself: the shared library's writer does, for the aws
        # location when a call names no other, with that location's credential. A call gives the
        # path alone, or the path and a location, or those and the flag that keeps the entries
        # that are there.
        calls = list(re.finditer(r"\btrtllm_utils\.writeArtifactoryNetrc\(", code))
        assert calls, f"no netrc entry for {AWS_HOST}"
        named = []
        for call in calls:
            arguments = _WRITER_ARGUMENTS.match(code, call.end())
            rest = code[call.end() :].split("\n", 1)[0]
            assert arguments, f"cannot tell the location of writeArtifactoryNetrc({rest}"
            named.append(arguments[1])
        # No call names a location outright other than aws, and one writes the aws entry: a call
        # that names no location, or one that names aws.
        literals = {name.strip("\"'") for name in named if name and name[0] in "\"'"}
        assert literals <= {"aws"}, literals
        assert None in named or literals, f"no netrc entry for {AWS_HOST}"
        return 'trtllm_utils.llmArtifactsLocation("aws").credential'
    assert len(entries) == 1, f"expected one netrc entry for {AWS_HOST}, found {len(entries)}"
    (entry,) = entries
    arguments = code[entry.end() :].splitlines()[0]
    _, password = re.findall(r"\$\{?(\w+)", arguments)[:2]
    bindings = [
        binding
        for binding in _USERNAME_PASSWORD_BINDING.finditer(code, 0, entry.start())
        if binding["password"] == password
    ]
    assert bindings, f"no usernamePassword binding of {password} before the netrc entry"
    return bindings[-1]["credential"]


def _helper_credential_ids(code: str) -> list[str]:
    """Return the ARTIFACTORY_CREDENTIAL_ID values that a pipeline gives the read helper."""
    names = []
    for value in re.findall(r"ARTIFACTORY_CREDENTIAL_ID=([^\s\"]+)", code):
        value = value.strip("'")
        interpolation = re.fullmatch(r"\$\{?(?P<expression>[\w.]+)\}?", value)
        names.append(_groovy_string(code, interpolation["expression"]) if interpolation else value)
    return names


def test_build_uploads_to_aws_with_the_credential_of_its_location_map() -> None:
    code = _groovy_code(BUILD_GROOVY)

    # Build.groovy uploads packaged builds through its ArtifactoryAws server, so the location map's
    # aws credential, which the readers are compared with, is the one those uploads use.
    servers = re.findall(
        r"rtServer\s*\(\s*id:\s*'ArtifactoryAws',[^)]*?credentialsId:\s*'(?P<credential>[^']*)'",
        code,
    )
    assert servers
    assert set(servers) == {_artifact_location_field(code, "aws", "credential")}


@pytest.mark.parametrize("pipeline", BUILD_ARTIFACT_READERS, ids=lambda path: path.name)
def test_build_artifacts_are_read_with_the_publishing_credential(pipeline: Path) -> None:
    publishing = _artifact_location_field(_groovy_code(BUILD_GROOVY), "aws", "credential")
    code = _groovy_code(pipeline)

    # The netrc that the read helper gets holds the credential that Build.groovy publishes with.
    assert _groovy_string(code, _aws_netrc_credential(code)) == publishing

    # When aws rejects it, the read helper names that credential.
    named = _helper_credential_ids(code)
    assert named
    assert set(named) == {publishing}


@pytest.mark.parametrize("pip_index_url", ["https://mirror.example/simple", ""])
def test_fat_build_inline_forwards_pip_index_url_to_enroot_start(
    tmp_path: Path, pip_index_url: str
) -> None:
    fat_build_inline = REPO_ROOT / "jenkins" / "scripts" / "fat_build_inline.sh"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "enroot_start.log"

    _write_executable(
        bin_dir / "enroot",
        textwrap.dedent(
            f"""\
            #!/bin/bash
            set -euo pipefail
            subcmd="$1"
            shift
            case "$subcmd" in
                create|remove)
                    exit 0
                    ;;
                start)
                    printf '%s\\n' "$@" > "{log_path}"
                    exit 0
                    ;;
                export)
                    while [ "$#" -gt 0 ]; do
                        if [ "$1" = "--output" ]; then
                            touch "$2"
                            exit 0
                        fi
                        shift
                    done
                    exit 1
                    ;;
                *)
                    exit 1
                    ;;
            esac
            """
        ),
    )

    fake_fetch = tmp_path / "fetch_build_artifact.sh"
    _write_executable(fake_fetch, '#!/bin/bash\ntouch "$2"\n')

    fat_sqsh = tmp_path / "fat.sqsh"
    base_sqsh = tmp_path / "base.sqsh"
    base_sqsh.write_text("", encoding="utf-8")

    env = {
        name: value
        for name, value in os.environ.items()
        if name not in ("ARTIFACTORY_NETRC", "BASH_ENV") and not name.startswith("SLURM_")
    }
    env["PATH"] = f"{bin_dir}:{env.get('PATH', os.defpath)}"
    env["FAT_FETCH_HELPER_PATH"] = str(fake_fetch)
    if pip_index_url:
        env["PIP_INDEX_URL"] = pip_index_url
    else:
        env.pop("PIP_INDEX_URL", None)

    subprocess.run(
        [
            "bash",
            str(fat_build_inline),
            str(fat_sqsh),
            str(base_sqsh),
            "example/builds/1/TensorRT-LLM.tar.gz",
            "TensorRT-LLM.tar.gz",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert fat_sqsh.exists()
    start_args = log_path.read_text(encoding="utf-8").splitlines()
    if pip_index_url:
        assert "--env" in start_args
        assert start_args[start_args.index("--env") + 1] == "PIP_INDEX_URL"
    else:
        assert "--env" not in start_args


def test_slurm_run_canonicalizes_fat_sqsh_symlink_rootdir(tmp_path: Path) -> None:
    """When fat_sqsh links resourcePathNode/TensorRT-LLM, slurm_run.sh canonicalizes --rootdir."""
    slurm_run = REPO_ROOT / "jenkins" / "scripts" / "slurm_run.sh"
    real_src = tmp_path / "opt-trtllm-fat" / "TensorRT-LLM" / "src"
    (real_src / "tensorrt_llm" / "llmapi").mkdir(parents=True)
    (real_src / "tensorrt_llm" / "llmapi" / "trtllm-llmapi-launch").write_text("#!/bin/bash\n")
    (real_src / "tests" / "integration" / "defs").mkdir(parents=True)
    (real_src / "jenkins" / "scripts").mkdir(parents=True)
    (real_src / "jenkins" / "scripts" / "slurm_env_setup.sh").write_text(
        "slurm_setup_runtime_env() { export LD_LIBRARY_PATH=/tmp/lib; }\n"
    )
    (real_src / "jenkins" / "scripts" / "run_tests.py").write_text("import sys; sys.exit(0)\n")
    (real_src / "tests" / "test_common").mkdir(parents=True)
    (real_src / "tests" / "test_common" / "s3_output.py").write_text("import sys; sys.exit(0)\n")

    resource_dir = tmp_path / "resource"
    resource_dir.mkdir()
    (resource_dir / "TensorRT-LLM").symlink_to(real_src.parent)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    run_copy = workspace / f"{JOB_PREFIX}slurm_run.sh"
    shutil.copy(slurm_run, run_copy)
    (workspace / f"{JOB_PREFIX}slurm_install.sh").write_text("slurm_install_setup() { :; }\n")
    (workspace / ".coveragerc").write_text("")
    test_list = workspace / "l0_a100.txt"
    test_list.write_text("")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture_log = tmp_path / "run_tests_argv.json"
    _write_executable(bin_dir / "pip3", f'#!/bin/bash\necho "Location: {tmp_path}/site"\n')
    _write_executable(
        bin_dir / "python3",
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        'if sys.argv[1].endswith("run_tests.py"):\n'
        '    with open(os.environ["TEST_CAPTURE_LOG"], "w", encoding="utf-8") as fp:\n'
        '        json.dump({"argv": sys.argv[1:], "cwd": os.getcwd()}, fp)\n'
        "sys.exit(0)\n",
    )

    symlink_src = str(resource_dir / "TensorRT-LLM" / "src")
    env = {k: v for k, v in os.environ.items() if k != "BASH_ENV" and not k.startswith("SLURM_")}
    env.update(
        {
            "PATH": os.pathsep.join((str(bin_dir), env.get("PATH", os.defpath))),
            "HOME": str(tmp_path),
            "SLURM_PROCID": "0",
            "SLURM_JOB_NUM_NODES": "1",
            "SLURM_NTASKS": "1",
            "resourcePathNode": str(resource_dir),
            "jobWorkspace": str(workspace),
            "stageName": "DGX_A100-PyTorch-1",
            "useRunTests": "true",
            "testListPathNode": str(test_list),
            "testSplits": "1",
            "testGroup": "1",
            "coverageConfigFile": str(workspace / ".coveragerc"),
            "pytestCommand": (
                f"LLM_ROOT={symlink_src} pytest --rootdir {symlink_src}/tests/integration/defs"
            ),
            "TEST_CAPTURE_LOG": str(capture_log),
        }
    )
    proc = subprocess.run(
        ["bash", str(run_copy)], env=env, capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    captured = json.loads(capture_log.read_text(encoding="utf-8"))
    real_src_str = str(real_src.resolve())
    assert captured["cwd"] == f"{real_src_str}/tests/integration/defs"
    argv = captured["argv"]
    assert argv[argv.index("--working-dir") + 1] == f"{real_src_str}/tests/integration/defs"
    base_cmd = argv[argv.index("--pytest-base-cmd") + 1]
    assert f"--rootdir {real_src_str}/tests/integration/defs" in base_cmd
    assert f"LLM_ROOT={real_src_str}" in base_cmd
    assert symlink_src not in base_cmd


@pytest.mark.parametrize(
    ("num_nodes", "net_devices", "expect_override"),
    (
        ("1", "mlx5_1:1,mlx5_2:1", True),
        ("2", "mlx5_1:1,mlx5_2:1", False),
        ("1", "ens300np0", False),
    ),
    ids=("single-node-ib", "multi-node-ib", "single-node-eth"),
)
def test_slurm_env_setup_overrides_single_node_ib_ucx(
    tmp_path: Path, num_nodes: str, net_devices: str, expect_override: bool
) -> None:
    site_dir = tmp_path / "site"
    (site_dir / "tensorrt_llm" / "libs").mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "pip3", f'#!/bin/bash\necho "Location: {site_dir}"\n')
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("UCX_", "SLURM_")) and k != "LD_LIBRARY_PATH"
    }
    env.update(
        {
            "PATH": os.pathsep.join((str(bin_dir), env.get("PATH", os.defpath))),
            "SLURM_JOB_NUM_NODES": num_nodes,
            "UCX_TLS": "all",
            "UCX_NET_DEVICES": net_devices,
            "UCX_IB_TRAFFIC_CLASS": "41",
        }
    )
    env_setup = REPO_ROOT / "jenkins" / "scripts" / "slurm_env_setup.sh"
    proc = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            f'source "{env_setup}" && slurm_setup_runtime_env >/dev/null '
            '&& printf "UCX_TLS=%s\\nUCX_NET_DEVICES=%s\\nUCX_IB_TRAFFIC_CLASS=%s\\n" '
            '"${UCX_TLS:-}" "${UCX_NET_DEVICES:-}" "${UCX_IB_TRAFFIC_CLASS:-}"',
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    vals = dict(line.split("=", 1) for line in proc.stdout.strip().splitlines())
    if expect_override:
        assert vals["UCX_TLS"] == "sm,self,cuda_copy,cuda_ipc,tcp"
        assert vals["UCX_NET_DEVICES"] == "lo"
        assert vals["UCX_IB_TRAFFIC_CLASS"] == ""
    else:
        assert vals["UCX_TLS"] == "all"
        assert vals["UCX_NET_DEVICES"] == net_devices
        assert vals["UCX_IB_TRAFFIC_CLASS"] == "41"


@pytest.mark.parametrize(
    "initial_ld_mode",
    ["unset", "prefix-collision", "trailing-colon"],
)
def test_slurm_env_setup_handles_unset_ld_library_path_and_bundled_ucx(
    tmp_path: Path, initial_ld_mode: str
) -> None:
    site_dir = tmp_path / "site"
    libs_dir = site_dir / "tensorrt_llm" / "libs"
    ucx_dir = libs_dir / "ucx"
    ucx_dir.mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "pip3", f'#!/bin/bash\necho "Location: {site_dir}"\n')
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    expected_extra: str | None = None
    if initial_ld_mode == "prefix-collision":
        expected_extra = str(libs_dir / "ucx-extra")
        env["LD_LIBRARY_PATH"] = expected_extra
    elif initial_ld_mode == "trailing-colon":
        expected_extra = str(tmp_path / "existing")
        env["LD_LIBRARY_PATH"] = f"{expected_extra}:"
    env["PATH"] = os.pathsep.join((str(bin_dir), env.get("PATH", os.defpath)))
    env["UCX_TLS"] = "tcp"
    env_setup = REPO_ROOT / "jenkins" / "scripts" / "slurm_env_setup.sh"
    proc = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            f'source "{env_setup}" && slurm_setup_runtime_env >/dev/null '
            "&& slurm_setup_runtime_env >/dev/null "
            '&& printf "LD_LIBRARY_PATH=%s\\nUCX_TLS=%s\\n" "$LD_LIBRARY_PATH" "${UCX_TLS:-}"',
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    values = dict(line.split("=", 1) for line in proc.stdout.strip().splitlines())
    parts = values["LD_LIBRARY_PATH"].split(":")
    assert "" not in parts
    assert parts.count(str(ucx_dir)) == 1
    assert parts.count(str(libs_dir)) == 1
    assert parts[0] == str(ucx_dir)
    if expected_extra is not None:
        assert expected_extra in parts
    assert values["UCX_TLS"] == ""
