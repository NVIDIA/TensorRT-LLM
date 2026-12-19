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

import base64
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
    assert "readHelperPath(pipeline)" in body
    helper_body = _groovy_function_body(lines, "readHelperPath")
    assert "fetch_build_artifact.sh" in helper_body
    assert "unstash(FETCH_BUILD_ARTIFACT_STASH)" in helper_body


def _fetch_script(command: str, status_path: Path) -> str:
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
        "statusPath": str(status_path),
        **dict(
            re.findall(
                r"^(FETCH_[A-Z_]+) = (\d+)$", L0_TEST.read_text(encoding="utf-8"), re.MULTILINE
            )
        ),
    }
    script = re.sub(r"(?<!\\)\$\{(\w+)\}", lambda match: values[match[1]], "".join(literals))
    return script.replace('\\"', '"').replace("\\$", "$")


@pytest.mark.parametrize("status", (0, 2, 3, 4, 64))
def test_l0_fetch_repeats_only_a_failed_transfer(tmp_path: Path, status: int) -> None:
    status_path = tmp_path / "fetch-status"
    script = _fetch_script(f"sh -c 'exit {status}'", status_path)

    # Jenkins runs the script of an sh step with -xe.
    result = subprocess.run(["sh", "-xe", "-c", script], capture_output=True, text=True, timeout=60)

    if status == 4:
        # The script fails, so llmExecStepWithRetry repeats the step.
        assert result.returncode == 4, result.stderr
        assert not status_path.exists()
    else:
        # The script succeeds, and fetchBuildArtifact fails the step on the recorded status.
        assert result.returncode == 0, result.stderr
        assert status_path.read_text(encoding="utf-8").strip() == str(status)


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

    # A download whose destination names the packaged build; an --exists probe has none.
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
    compute = _groovy_function_body(l0_lines, "computeFatSqshPath")
    # Keyed by commit rather than by the per-pipeline artifact path, so pipelines that test the
    # same commit share one fat sqsh.
    assert "def commit = env.artifactCommit ?: env.gitlabCommit" in compute
    # Without a commit, the artifact path, unique per pipeline, keeps the name from being shared.
    assert "def commitTag = commit ? commit.take(8) : shortHash(llmTarArtifactPath)" in compute
    # Each flow names the fat sqsh once and hands that one path to every consumer.
    l0_text = "\n".join(l0_lines)
    for flow in ("runLLMTestlistWithAgent", "runLLMTestlistWithSbatch"):
        assert _groovy_function_body(l0_lines, flow).count("computeFatSqshPath(") == 1
    assert l0_text.count("fatSqshPath: fatSqshPath,") == 4
    assert (
        'def name = "fat-commit-${commitTag}-image-${imageTag}-${packageTag}-script-${scriptHash}"'
        in compute
    )


def test_l0_slurm_job_gets_the_read_helper_and_its_netrc() -> None:
    lines = _l0_test_code_lines()
    body = _groovy_function_body(lines, "runLLMTestlistWithSbatch")
    body_lines = body.splitlines()

    # The helper from the run's commit goes beside slurm_install.sh, which finds it by its own
    # file name.
    assert (
        'def scriptFetchHelperPathNode = "${jobWorkspace}/${jobUID}-fetch_build_artifact.sh"'
        in body
    )
    assert "def scriptFetchHelperLocalPath = readHelperPath(pipeline)" in body
    assert (
        "def fetchHelperFile = [local: scriptFetchHelperLocalPath, remote: scriptFetchHelperPathNode,"
        ' mode: "755"]' in body
    )
    # It goes up with the fat sqsh builder's files when the cluster has a builder, which reads
    # the package with it too, and with the job's files otherwise.
    fat_builder_files = re.search(r"def fatBuilderFiles = \[\s*(\w+),", body)
    assert fat_builder_files and fat_builder_files.group(1) == "fetchHelperFile"
    other_uploads = [
        index for index, line in enumerate(body_lines) if "jobFiles += [fetchHelperFile]" in line
    ]
    assert len(other_uploads) == 1
    assert _enclosing_blocks(body_lines, other_uploads[0])[:2] == [
        "} else {",
        'stage("Initialize Test") {',
    ]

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
        'jobFiles += [[local: artifactoryNetrcPathLocal, remote: artifactoryNetrcPathNode, mode: "600"]]'
        in body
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
    keep_list = re.search(r"def filesToKeepWhenRetry = \[(?P<items>[^\]]*)\]", body)
    assert keep_list
    kept = {item.strip() for item in keep_list.group("items").split(",")}
    assert {"scriptFetchHelperPathNode", "artifactoryNetrcPathNode"} <= kept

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
    for entry in re.findall(r"\[local: [^\[\]]*\]", code):
        remote = re.search(r"remote: ([^,\]]+)", entry)
        assert remote, entry
        entries.setdefault(remote.group(1).strip(), []).append(entry)
    return entries


def test_l0_slurm_initialize_test_uploads_in_two_batches() -> None:
    stage_lines = _sbatch_initialize_test_lines()
    stage = "\n".join(stage_lines)

    # Every file reaches the frontend through one of two uploads, each a single ssh round trip.
    assert "copyFileToRemoteHost(" not in stage
    assert "sshUserCmd(" not in stage
    uploads = [i for i, line in enumerate(stage_lines) if "uploadToSlurmWorkspace(" in line]
    assert len(uploads) == 2
    assert (
        "uploadToSlurmWorkspace(pipeline, remote, jobWorkspace, fatBuilderFiles)"
        in (stage_lines[uploads[0]])
    )
    assert (
        "uploadToSlurmWorkspace(pipeline, remote, jobWorkspace, jobFiles)"
        in (stage_lines[uploads[1]])
    )

    def first(text: str) -> int:
        return next(i for i, line in enumerate(stage_lines) if text in line)

    # The job is registered before anything reaches its workspace. The fat sqsh builder's files
    # go up as soon as the package names the fat sqsh, and the builder is submitted right after
    # them, so that it builds while the rest of the stage runs. Everything else goes up last.
    assert (
        first("registerSlurmResource(")
        < first("computeFatSqshPath(")
        < uploads[0]
        < first("submitFatBuilderEarly(")
        < first("renderTestDB(")
        < uploads[1]
    )
    assert not [line for line in stage_lines[uploads[1] :] if "jobFiles +=" in line]
    assert _enclosing_blocks(stage_lines, uploads[0])[:2] == [
        "try {",
        "if (useFatBuilder) {",
    ]

    entries = _upload_entries(stage)
    # A test list that a still-active job may be reading is replaced by a rename.
    atomic = {
        remote for remote, found in entries.items() if any("atomic: true" in e for e in found)
    }
    assert atomic == {"testListPathNode", '"${testListPathNode}.cbts"'}
    # An atomic entry goes up as <name>.tmp and is renamed over <name> only after tar has unpacked
    # every file, so a reader sees the whole old or the whole new list.
    helper = _groovy_function_body(_l0_test_code_lines(), "slurmUploadScripts")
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
        "scriptPreparePathNode",
        "scriptLaunchPathNode",
        "scriptSubmitPathNode",
    ):
        assert entries[remote] and all('mode: "755"' in e for e in entries[remote]), remote


def test_l0_slurm_secrets_reach_the_job_workspace_only_with_mode_600() -> None:
    stage_lines = _sbatch_initialize_test_lines()
    stage = "\n".join(stage_lines)
    entries = _upload_entries(stage)

    secrets = {
        "artifactoryNetrcPathNode",
        "fatArtifactoryNetrcPathNode",
        "s3SecretKeyPathNode",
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
    fat_netrc_writes = [
        i
        for i, line in enumerate(stage_lines)
        if re.search(r"trtllm_utils\.writeArtifactoryNetrc\(fatNetrc\w*PathLocal\)", line)
    ]
    assert len(fat_netrc_writes) == 2
    assert _enclosing_blocks(stage_lines, fat_netrc_writes[0])[0] == (
        'if (!(fatEarlySubmit.result in ["submitted", "own"])) {'
    )
    assert _enclosing_blocks(stage_lines, fat_netrc_writes[1])[0] == (
        'if (useFatBuilder && fatEarlySubmit.result in ["waiting", "failed"]) {'
    )

    # The local copies exist only for the upload.
    last_upload = max(i for i, line in enumerate(stage_lines) if "uploadToSlurmWorkspace(" in line)
    cleanup = next(
        i for i in range(last_upload, len(stage_lines)) if "} finally {" in stage_lines[i]
    )
    removal = "\n".join(stage_lines[cleanup : cleanup + 5])
    for local in (
        "artifactoryNetrcPathLocal",
        "fatNetrcResendPathLocal",
        "s3SecretKeyPathLocal",
        "credsLocal",
    ):
        assert f"'${{{local}}}'" in removal, local
    first_upload = min(i for i, line in enumerate(stage_lines) if "uploadToSlurmWorkspace(" in line)
    cleanup = next(
        i for i in range(first_upload, len(stage_lines)) if "} finally {" in stage_lines[i]
    )
    assert "rm -f '${fatNetrcPathLocal}'" in stage_lines[cleanup + 1]

    # Files are staged under umask 077 with their final modes, and unpacked with those modes.
    helper = _groovy_function_body(_l0_test_code_lines(), "slurmUploadScripts")
    assert '"umask 077"' in helper
    assert "install -D -m ${mode}" in helper
    assert "tar -xpmf - -C" in helper
    assert 'if (mode == "600" || label.contains("\'")) {' in helper


def test_l0_early_fat_builder_submit_falls_back_to_prepare_container() -> None:
    lines = _l0_test_code_lines()
    early = _groovy_function_body(lines, "submitFatBuilderEarly")
    prepare = (REPO_ROOT / "jenkins" / "scripts" / "prepare_container.sh").read_text(
        encoding="utf-8"
    )

    # The package's prepare_container.sh runs on the frontend. One that predates the submit-only
    # mode, as in an older package that a rerun reuses, would wait on the builder instead.
    assert 'SUBMIT_ONLY="${FAT_BUILD_SUBMIT_ONLY:-0}"' in prepare
    assert 'pipeline.readFile(prepareBodyLocalPath).contains("FAT_BUILD_SUBMIT_ONLY")' in early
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
    for group in re.findall(r"fatEarlySubmit\.result in \[([^\]]*)\]", sbatch):
        tested |= set(re.findall(r'"(\w+)"', group))
    assert tested == {"submitted", "own", "waiting", "failed"}
    assert 'echo "FAT_EARLY_SUBMIT_RESULT=$1 cpu_builder_job_id=${2:-none}"' in prepare
    assert "/FAT_EARLY_SUBMIT_RESULT=(\\w+)/" in _groovy_function_body(
        lines, "fatEarlySubmitResult"
    )


# Stands in for squeue, scontrol and scancel, as the cleanup's cancel script calls them. A job can
# start between squeue and scancel: its "state_at_cancel" is the state scancel sees.
_QUEUE_STUB = r"""
import json
import os
import sys

command, args = sys.argv[1], sys.argv[2:]
jobs = json.loads(os.environ["QUEUE_STUB_JOBS"])
if command == "squeue":
    state = args[args.index("-t") + 1]
    assert args[args.index("-o") + 1] == "%i %j"
    for job in jobs:
        if job["state"] == state:
            print(job["id"], job["name"])
elif command == "scontrol":
    job = next(job for job in jobs if job["id"] == args[2])
    print(f"JobId={job['id']} JobName={job['name']}")
    print(f"   JobState={job['state']}")
    print(f"   Command={job['command']}")
elif command == "scancel":
    job = next(job for job in jobs if job["id"] == args[-1])
    states = [arg.split("=", 1)[1] for arg in args if arg.startswith("--state=")]
    # Without --ctld, scancel filters on the state it listed and then signals the job by id; with
    # --ctld the controller applies the filter as it handles the request.
    state = job.get("state_at_cancel", job["state"]) if "--ctld" in args else job["state"]
    if not states or state in states:
        with open(os.environ["QUEUE_STUB_LOG"], "a", encoding="utf-8") as log:
            log.write(args[-1] + "\n")
"""


def _cancel_queued_fat_builder_script(job_workspace: str, job_uid: str) -> str:
    r"""Build the script with which cleanUpSlurmResources cancels the stage's queued builder.

    The Groovy string is put together as Groovy does: ``${name}`` takes the value of the local
    variable, an escaped character stands for itself, and stripIndent removes the indentation.
    """
    source = L0_TEST.read_text(encoding="utf-8")
    match = re.search(
        r'def cancelQueuedFatBuilder = """\\\n(?P<text>.*?)"""\.stripIndent\(\)', source, re.DOTALL
    )
    assert match
    values = {"jobWorkspace": job_workspace, "jobUID": job_uid}
    text = re.sub(r"(?<!\\)\$\{(\w+)\}", lambda name: values[name[1]], match["text"])
    return textwrap.dedent(re.sub(r"\\(.)", r"\1", text))


def test_l0_slurm_cleanup_cancels_only_the_stages_queued_builder(tmp_path: Path) -> None:
    job_uid = "cluster-multi_node_test-0a1b2c"
    job_workspace = f"/home/svc_tensorrt/bloom/scripts/{job_uid}"
    own_wrapper = f"{job_workspace}/{job_uid}-fat_build_sbatch.sh"
    other_wrapper = "/home/svc_tensorrt/bloom/scripts/other-3d4e5f/other-3d4e5f-fat_build_sbatch.sh"
    jobs = [
        {"id": "101", "name": "fat_build_fat-a", "state": "PENDING", "command": own_wrapper},
        {"id": "102", "name": "fat_build_fat-a", "state": "PENDING", "command": other_wrapper},
        {"id": "103", "name": "fat_build_fat-b", "state": "RUNNING", "command": own_wrapper},
        {"id": "104", "name": "slurm_launch", "state": "PENDING", "command": own_wrapper},
        {"id": "105", "name": "fat_build_fat-c", "state": "PENDING", "command": own_wrapper + ".x"},
        # Queued when squeue lists it, running by the time scancel reaches the controller.
        {
            "id": "106",
            "name": "fat_build_fat-d",
            "state": "PENDING",
            "state_at_cancel": "RUNNING",
            "command": own_wrapper,
        },
    ]
    bin_dir = tmp_path / "stub_bin"
    bin_dir.mkdir()
    stub = tmp_path / "queue_stub.py"
    stub.write_text(_QUEUE_STUB, encoding="utf-8")
    for command in ("squeue", "scontrol", "scancel"):
        _write_executable(
            bin_dir / command,
            f"#!/bin/bash\nexec {shlex.quote(sys.executable)} -I -S {shlex.quote(str(stub))} "
            f'{command} "$@"\n',
        )
    cancelled = tmp_path / "scancel.log"
    env = {name: value for name, value in os.environ.items() if name != "BASH_ENV"}
    env.update(
        {
            "PATH": os.pathsep.join((str(bin_dir), env.get("PATH", os.defpath))),
            "QUEUE_STUB_JOBS": json.dumps(jobs),
            "QUEUE_STUB_LOG": str(cancelled),
        }
    )

    result = subprocess.run(
        ["bash", "-c", _cancel_queued_fat_builder_script(job_workspace, job_uid)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    # Only the builder that this stage submitted and that has not started, even when it starts
    # after squeue lists it; a running builder may be the one that other stages wait for.
    assert cancelled.read_text(encoding="utf-8").split() == ["101"]
    assert f"Cancelling fat sqsh builder 101 of {job_uid} unless it has started" in result.stdout

    # The wrapper is the one the stage submits, and the cancel comes before the netrc goes.
    lines = _l0_test_code_lines()
    sbatch = _groovy_function_body(lines, "runLLMTestlistWithSbatch")
    cleanup = _groovy_function_body(lines, "cleanUpSlurmResources")
    workspace = 'def jobWorkspace = "/home/svc_tensorrt/bloom/scripts/${jobUID}"'
    assert workspace in sbatch and workspace in cleanup
    assert (
        'def scriptFatBuildSbatchPathNode = "${jobWorkspace}/${jobUID}-fat_build_sbatch.sh"'
        in sbatch
    )
    cancel = cleanup.index("echo ${cancelQueuedFatBuilder.bytes.encodeBase64().toString()}")
    assert cancel < cleanup.index("${jobWorkspace}/fat-artifactory-netrc")


def test_l0_reads_build_artifacts_and_pulls_images_with_separate_credential_settings() -> None:
    lines = _l0_test_code_lines()

    # The helper's netrc and the credential name that the helper prints come from one setting:
    # the aws location of the shared library, whose netrc writer binds that location's credential.
    code = "\n".join(lines)
    assert _netrc_writers(lines) == []
    assert _assignments(code, "LLM_ARTIFACTS_CREDENTIALS_ID") == [
        "LLM_ARTIFACTS_LOCATIONS.aws.credential"
    ]
    fetch = _groovy_function_body(lines, "fetchBuildArtifact")
    assert '"ARTIFACTORY_CREDENTIAL_ID=${LLM_ARTIFACTS_CREDENTIALS_ID}",' in fetch
    # fetchBuildArtifact gives the helper the netrc that the library writes for the aws location,
    # as the Slurm launcher does.
    assert "trtllm_utils.writeArtifactoryNetrc(netrcPath)" in fetch
    assert '"ARTIFACTORY_NETRC=${netrcPath}",' in fetch

    # The enroot credentials of Slurm jobs and the docker login before an image pull keep the
    # image-pull setting.
    logins = [
        index
        for index, line in enumerate(lines)
        if "machine ${ARTIFACTORY_DOCKER_HOST} login" in line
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


def test_l0_wheel_sanity_tests_get_no_checkpoint_netrc() -> None:
    """The "Run LLMAPI Test" step's sanity tests run code from the wheel without a credential."""
    lines = _l0_test_code_lines()
    code = "\n".join(lines)

    # The step names its attempt before it starts the sanity tests, and no other step does.
    withheld = "CHECKPOINT_NETRC_WITHHELD << (toStageName(values[0], key) + sanityPostTag)"
    assert code.count("CHECKPOINT_NETRC_WITHHELD <<") == 1
    run_call_start = code.index(
        'runLLMTestlistOnPlatform(pipeline, gpu_type, "l0_sanity_check"', code.index(withheld)
    )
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


def _run_slurm_sanity_install(
    tmp_path: Path,
    *,
    sanity_mode: str,
    is_dlfw: bool = False,
    extra_torch: bool = False,
    hide_curl: bool = False,
) -> dict[str, object]:
    """Run slurm_install.sh in sanity mode with stubbed system commands."""
    workspace = tmp_path / "job-workspace"
    workspace.mkdir()
    install = workspace / f"{JOB_PREFIX}slurm_install.sh"
    shutil.copy(SLURM_INSTALL, install)
    shutil.copy(BASH_UTILS, workspace / f"{JOB_PREFIX}bash_utils.sh")
    stub_script = tmp_path / "fetch_stub.py"
    stub_script.write_text(_FETCH_STUB, encoding="utf-8")
    curl_guard = (
        'command -v curl >/dev/null 2>&1 || { echo "curl missing" >&2; exit 1; }\n'
        if hide_curl
        else ""
    )
    _write_executable(
        workspace / f"{JOB_PREFIX}fetch_build_artifact.sh",
        f'#!/bin/bash\n{curl_guard}printf "fetch %s\\n" "$1" >> "$TEST_CMD_LOG"\n'
        f'exec {shlex.quote(sys.executable)} -I -S {shlex.quote(str(stub_script))} "$@"\n',
    )

    bin_dir = tmp_path / "stub_bin"
    bin_dir.mkdir()
    cmd_log = tmp_path / "cmds.log"
    check_pip_log = tmp_path / "check_pip.json"
    site_packages = tmp_path / "site-packages"
    site_packages.mkdir()
    (site_packages / "nvidia_cutlass_dsl").mkdir()
    resource_dir = tmp_path / "resource"
    resource_dir.mkdir()
    etc_dir = tmp_path / "etc"
    (etc_dir / "apt" / "sources.list.d").mkdir(parents=True)
    (etc_dir / "pip").mkdir(parents=True)
    pip_constraint = etc_dir / "pip" / "constraint.txt"
    pip_constraint.write_text("torch==0.0.0\n", encoding="utf-8")
    os_release = etc_dir / "os-release"
    os_release.write_text("ID=ubuntu\nVERSION_CODENAME=noble\n", encoding="utf-8")
    ca_certs = etc_dir / "ca-certificates.crt"
    ca_certs.write_text("dummy\n", encoding="utf-8")
    sources_list = etc_dir / "apt" / "sources.list"

    netrc = _write_netrc(workspace / "artifactory-netrc")
    _write_executable(
        bin_dir / "tar",
        "#!/bin/bash\n"
        'if [ -e "$TEST_NETRC" ]; then touch "$TEST_NETRC_SEEN"; fi\n'
        'printf "tar %s\\n" "$*" >> "$TEST_CMD_LOG"\n'
        'mkdir -p "$TEST_RESOURCE_DIR/TensorRT-LLM/src/tests/unittest"\n',
    )
    for tool in ("apt-get", "pip3", "wget", "dpkg", "git", "rsync"):
        check_netrc = (
            ""
            if (hide_curl and tool == "apt-get")
            else 'if [ -e "$TEST_NETRC" ]; then touch "$TEST_NETRC_SEEN"; fi\n'
        )
        bootstrap_curl = (
            'if [[ "$*" == *"install"* && "$*" == *"curl"* ]]; then '
            f'printf "#!/bin/bash\\nexit 0\\n" > {shlex.quote(str(bin_dir / "curl"))} && '
            f"chmod +x {shlex.quote(str(bin_dir / 'curl'))}; fi\n"
            if (hide_curl and tool == "apt-get")
            else ""
        )
        _write_executable(
            bin_dir / tool,
            f'#!/bin/bash\n{check_netrc}{bootstrap_curl}printf "{tool} %s\\n" "$*" >> "$TEST_CMD_LOG"\n',
        )
    if hide_curl:
        for cmd in (
            "awk",
            "basename",
            "bash",
            "cat",
            "chmod",
            "cut",
            "date",
            "dirname",
            "grep",
            "hostname",
            "mkdir",
            "mv",
            "rm",
            "sed",
            "touch",
            "tr",
            "uname",
        ):
            src = shutil.which(cmd)
            if src and not (bin_dir / cmd).exists():
                (bin_dir / cmd).symlink_to(src)
    _write_executable(
        bin_dir / "nvidia-smi", '#!/bin/bash\nprintf "nvidia-smi %s\\n" "$*" >> "$TEST_CMD_LOG"\n'
    )
    _write_executable(bin_dir / "sleep", "#!/bin/bash\nexit 0\n")
    _write_executable(bin_dir / "timeout", '#!/bin/bash\nshift\nexec "$@"\n')
    _write_executable(
        bin_dir / "python3",
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        'if len(sys.argv) >= 3 and sys.argv[1] == "-c" and "getsitepackages" in sys.argv[2]:\n'
        '    print(os.environ["TEST_SITE_PACKAGES"])\n'
        "    sys.exit(0)\n"
        'if len(sys.argv) >= 2 and sys.argv[1] == "check_pip_install.py":\n'
        '    with open(os.environ["TEST_CHECK_PIP_LOG"], "w", encoding="utf-8") as fp:\n'
        "        json.dump({\n"
        '            "argv": sys.argv[1:],\n'
        '            "cwd": os.getcwd(),\n'
        '            "netrc_present": os.path.exists(os.environ["TEST_NETRC"]),\n'
        '            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),\n'
        '            "OMPI_ALLOW_RUN_AS_ROOT": os.environ.get("OMPI_ALLOW_RUN_AS_ROOT"),\n'
        '            "PRTE_ALLOW_RUN_AS_ROOT": os.environ.get("PRTE_ALLOW_RUN_AS_ROOT"),\n'
        '            "PMIX_HOSTNAME": os.environ.get("PMIX_HOSTNAME"),\n'
        '            "LLM_MODELS_ROOT": os.environ.get("LLM_MODELS_ROOT"),\n'
        '            "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID"),\n'
        '            "PMIX_RANK": os.environ.get("PMIX_RANK"),\n'
        '            "UCX_TLS": os.environ.get("UCX_TLS"),\n'
        "        }, fp)\n"
        "    sys.exit(0)\n"
        "sys.exit(0)\n",
    )

    wheel_artifact = (
        "sw-tensorrt-generic/llm-artifacts/LLM/main/L0_MergeRequest_PR/1234/"
        "tensorrt_llm-1.0.0-cp312-cp312-manylinux_2_39_aarch64.whl"
    )
    fetch_log = tmp_path / "fetch_calls.jsonl"
    env = {
        name: value
        for name, value in os.environ.items()
        if name
        not in (
            *HELPER_ENVIRONMENT,
            "llmTarfile",
            "GITHUB_CLONE_TOKEN",
            "BASH_ENV",
            "CUDA_VISIBLE_DEVICES",
        )
        and not name.startswith("SLURM_")
    }
    env.update(
        {
            "PATH": str(bin_dir)
            if hide_curl
            else os.pathsep.join((str(bin_dir), env.get("PATH", os.defpath))),
            "HOME": str(tmp_path),
            "tarName": "TensorRT-LLM-GH200.tar.gz",
            "llmTarArtifactPath": ARTIFACT_PATH,
            "resourcePathNode": str(resource_dir),
            "stageName": "GB200-PackageSanityCheck-PY312-UB2404",
            "pytestCommand": "pytest",
            "SANITY_MODE": sanity_mode,
            "SANITY_WHEEL_ARTIFACT_PATH": wheel_artifact if sanity_mode == "package" else "",
            "SANITY_IS_DLFW": "true" if is_dlfw else "false",
            "SANITY_CUDA_REPO": "" if is_dlfw else "ubuntu2404",
            "SANITY_CUDA_PLATFORM": "sbsa",
            "SANITY_CUDA_TOOLKIT_PKG": "cuda-toolkit-13-5",
            "SANITY_EXTRA_TORCH_ARGS": "torch==2.15.0+cu132 torchvision==0.29.2+cu132"
            if extra_torch
            else "",
            "SANITY_OS_RELEASE_PATH": str(os_release),
            "SANITY_CA_CERTS_PATH": str(ca_certs),
            "SANITY_APT_SOURCES_LIST": str(sources_list),
            "SANITY_APT_SOURCES_D": str(etc_dir / "apt" / "sources.list.d"),
            "SANITY_PIP_CONSTRAINT_PATH": str(pip_constraint),
            "TEST_RESOURCE_DIR": str(resource_dir),
            "TEST_CMD_LOG": str(cmd_log),
            "TEST_CHECK_PIP_LOG": str(check_pip_log),
            "TEST_SITE_PACKAGES": str(site_packages),
            "TEST_NETRC": str(netrc),
            "TEST_NETRC_SEEN": str(tmp_path / "netrc_seen"),
            "SLURM_LOCALID": "0",
            "SLURM_JOB_ID": "5432",
            "SLURM_STEP_ID": "0",
            "SLURM_STEP_NUM_NODES": "1",
            "SLURM_NODEID": "0",
            "PMIX_RANK": "0",
            "UCX_TLS": "tcp",
            "ARTIFACTORY_NETRC": str(netrc),
            "ARTIFACTORY_CREDENTIAL_ID": CREDENTIAL_ID,
            "FETCH_STUB_LOG": str(fetch_log),
            "FETCH_STUB_ENV": json.dumps(HELPER_ENVIRONMENT),
            "FETCH_STUB_STATUSES": json.dumps([0]),
            "FETCH_STUB_PAYLOAD": PAYLOAD,
        }
    )
    proc = subprocess.run(
        ["bash", str(install)], env=env, capture_output=True, text=True, timeout=60
    )
    output = proc.stdout + proc.stderr
    assert any(line.startswith("+") for line in proc.stderr.splitlines())
    assert NETRC_PASSWORD not in output
    assert list(resource_dir.rglob("*.tmp.*")) == []
    return {
        "returncode": proc.returncode,
        "output": output,
        "fetch_calls": [json.loads(line) for line in fetch_log.read_text().splitlines()]
        if fetch_log.exists()
        else [],
        "cmds": cmd_log.read_text().splitlines() if cmd_log.exists() else [],
        "check_pip": json.loads(check_pip_log.read_text()) if check_pip_log.exists() else None,
        "netrc_exists": netrc.exists(),
        "netrc_seen_after_download": (tmp_path / "netrc_seen").exists(),
        "sources_list": sources_list.read_text() if sources_list.exists() else "",
        "pip_constraint": pip_constraint.read_text() if pip_constraint.exists() else "",
        "cutlass_dir_exists": (site_packages / "nvidia_cutlass_dsl").exists(),
        "wheel_artifact": wheel_artifact,
        "expected_wheel_path": str(resource_dir / "sanity-wheel" / Path(wheel_artifact).name),
    }


@pytest.mark.parametrize(
    ("is_dlfw", "extra_torch"),
    ((False, True), (True, False)),
    ids=("ub2404", "dlfw"),
)
def test_slurm_install_sanity_package_mode(
    tmp_path: Path, is_dlfw: bool, extra_torch: bool
) -> None:
    res = _run_slurm_sanity_install(
        tmp_path,
        sanity_mode="package",
        is_dlfw=is_dlfw,
        extra_torch=extra_torch,
    )
    assert res["returncode"] == 0, res["output"]
    assert [call["args"][0] for call in res["fetch_calls"]] == [
        ARTIFACT_PATH,
        res["wheel_artifact"],
    ]
    assert [call["netrc_present"] for call in res["fetch_calls"]] == [True, True]
    assert not res["netrc_exists"]
    assert not res["netrc_seen_after_download"]
    assert "artifactory.nvidia.com/artifactory/ubuntu" in res["sources_list"]
    cmds = "\n".join(res["cmds"])
    assert "apt-get install -y python3-pip python3-dev git rsync curl wget" in cmds
    assert "pip3 install --retries 10 -r requirements-dev.txt" in cmds
    assert "pip3 install --retries 10 -r requirements-grpc-smg.txt" in cmds
    assert "TensorRT-LLM/tensorrt_llm-*.whl" not in cmds
    if is_dlfw:
        assert "apt-get remove -y python3-pygments" in cmds
        assert res["pip_constraint"] == ""
        assert not res["cutlass_dir_exists"]
        assert "cuda-toolkit-13-5" not in cmds
    else:
        assert res["pip_constraint"] == "torch==0.0.0\n"
        assert "apt-get install -y cuda-toolkit-13-5" in cmds
        assert "pip3 install --retries 10 torch==2.15.0+cu132" in cmds
    check_pip = res["check_pip"]
    assert check_pip is not None
    assert not check_pip["netrc_present"]
    assert check_pip["CUDA_VISIBLE_DEVICES"] is None
    assert check_pip["OMPI_ALLOW_RUN_AS_ROOT"] == "1"
    assert check_pip["PRTE_ALLOW_RUN_AS_ROOT"] == "1"
    assert check_pip["PMIX_HOSTNAME"] == "mpi-node0"
    assert check_pip["LLM_MODELS_ROOT"] == "/scratch.trt_llm_data/llm-models"
    assert check_pip["SLURM_JOB_ID"] is None
    assert check_pip["PMIX_RANK"] is None
    assert check_pip["UCX_TLS"] is None
    assert check_pip["argv"] == [
        "check_pip_install.py",
        "--wheel_path",
        res["expected_wheel_path"],
    ]


def test_slurm_install_sanity_image_mode_skips_wheel_install(tmp_path: Path) -> None:
    res = _run_slurm_sanity_install(tmp_path, sanity_mode="image")
    assert res["returncode"] == 0, res["output"]
    assert len(res["fetch_calls"]) == 1
    assert [call["netrc_present"] for call in res["fetch_calls"]] == [True]
    assert not res["netrc_exists"]
    assert not res["netrc_seen_after_download"]
    assert res["check_pip"] is None
    cmds = "\n".join(res["cmds"])
    assert "apt-get install -y git rsync curl" in cmds
    assert "pip3 install --retries 10 -r requirements-dev.txt" in cmds
    assert "pip3 install --retries 10 -r requirements-grpc-smg.txt" in cmds
    assert "TensorRT-LLM/tensorrt_llm-*.whl" not in cmds


def test_slurm_install_sanity_bootstraps_curl_when_missing(tmp_path: Path) -> None:
    """Minimal base images (e.g. stock ubuntu:24.04) omit curl; install it before fetching."""
    res = _run_slurm_sanity_install(tmp_path, sanity_mode="image", hide_curl=True)
    assert res["returncode"] == 0, res["output"]
    assert len(res["fetch_calls"]) == 1
    assert not res["netrc_exists"]
    curl_idx = res["cmds"].index("apt-get install -y curl ca-certificates")
    fetch_idx = next(i for i, cmd in enumerate(res["cmds"]) if cmd.startswith("fetch "))
    assert curl_idx < fetch_idx
    assert res["cmds"].count("apt-get update") == 1


def test_slurm_env_setup_handles_unset_ld_library_path_and_bundled_ucx(tmp_path: Path) -> None:
    site_dir = tmp_path / "site"
    ucx_dir = site_dir / "tensorrt_llm" / "libs" / "ucx"
    ucx_dir.mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "pip3", f'#!/bin/bash\necho "Location: {site_dir}"\n')
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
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
    assert parts.count(str(ucx_dir)) == 1
    assert parts.count(str(site_dir / "tensorrt_llm" / "libs")) == 1
    assert values["UCX_TLS"] == ""


def test_l0_gh200_stages_migrated_to_aihub_gb200() -> None:
    lines = _l0_test_code_lines()
    code = "\n".join(lines)
    assert '"GH200-PyTorch-Post-Merge-1"' not in code
    assert '"NGC-Release-Image-arm64-Sanity-Test-GH200"' not in code
    assert '"GB200-4_GPUs"' in code
    assert '"NGC-Release-Image-arm64-Sanity-Test-GB200-4_GPUs"' in code
    sbatch_body = _groovy_function_body(lines, "runLLMTestlistWithSbatch")
    assert "toEnrootImageUri(targetDockerImage)" in sbatch_body
    assert "'PIP_INDEX_URL'" in sbatch_body
    assert "def extraExportMap = sbatchOverrides?.extraEnv ?: [:]" in sbatch_body
    assert (
        "boolean allowFatSqsh = (sbatchOverrides?.useFatSqsh != false) && !useCustomImage"
        in sbatch_body
    )
    assert (
        "boolean withholdNetrcOnFailover = (sbatchOverrides?.withholdNetrcOnFailover == true)"
        in sbatch_body
    )
    assert "sbatchOverrides?.enrootExtraMounts" in sbatch_body
    assert (
        "if (!withholdNetrcOnFailover || shouldCopySanityNetrc(pipeline, remote, jobWorkspace)) {"
        in sbatch_body
    )
    assert (
        "STOPPED|COMPLETED|FAILED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE"
        in sbatch_body
    )
    assert "unknownStateGuard" in sbatch_body
    assert "missingNetrcGuard" in sbatch_body
    netrc_helper = _groovy_function_body(lines, "shouldCopySanityNetrc")
    assert "Utils.bashWrappedRemoteCmd(netrcCheckCommand)" in netrc_helper
    sanity_helper = _groovy_function_body(lines, "runSanityTestOnSlurm")
    assert '"system_gpu_count=${slurmGpuCount}"' in sanity_helper
    assert (
        "runKubernetesPodWithInfraRetry([singleAttempt: true, slurmDispatcher: true]"
        in sanity_helper
    )
    assert "useFatSqsh: false," in sanity_helper
    assert "withholdNetrcOnFailover: true," in sanity_helper
    assert "publishedWheelName(" in sanity_helper
    assert "checkPublishedWheelBolt(" in sanity_helper
    pkg_sanity_body = _groovy_function_body(lines, "runPackageSanityTest")
    assert 'enrootExtraMounts: isDlfwImage ? [] : ["umount:/etc/localtime"]' in pkg_sanity_body
    assert "wheelSpec:" in pkg_sanity_body
    launch_body = _groovy_function_body(lines, "launchTestJobs")
    block = re.search(r"aarch64SanityCheckConfigs = \[(.*?)\n    \]", launch_body, re.S)
    assert block
    entries = re.findall(r'"(PY312-[^"]+)": \[(.*?)\n        \]', block[1], re.S)
    assert {name for name, _ in entries} == {"PY312-UB2404", "PY312-DLFW"}
    for _, entry in entries:
        assert re.search(r'"auto:gb200-x4",\s*$', entry)
    assert launch_body.index("parallelJobs += sanityCheckJobs") < launch_body.index(
        "multiGpuJobs = parallelJobs.findAll"
    )
    assert (
        "stageInfraScope[key] = (stageOpts.slurmDispatcher || key in slurmSanityStages)"
        " ? InfraFailure.SLURM : InfraFailure.K8S" in launch_body
    )
    assert re.search(
        r"def slurmSanityStages = sanityCheckConfigs\.findAll \{ _, values ->\s*"
        r"values\.size\(\) > 6 && values\[6\]\s*"
        r"\}\.collectEntries \{ key, values -> \[toStageName\(values\[0\], key\), null\] \}\.keySet\(\)",
        launch_body,
    )
    image_sanity_body = _groovy_function_body(lines, "launchTestJobsForImagesSanityCheck")
    assert 'slurmPlatform: "auto:gb200-x4"' in image_sanity_body
    assert re.search(
        r"stageInfraScope = testConfigs\.collectEntries \{ _, values ->\s*"
        r"\[values\.name, \(values\.wheelInstalled && values\.slurmPlatform\) \? "
        r"InfraFailure\.SLURM : InfraFailure\.K8S\]\s*"
        r"\}",
        image_sanity_body,
    )


@pytest.mark.parametrize(
    ("sacct_state", "scontrol_state", "expected"),
    [
        (None, None, "copy"),
        ("CANCELLED by 123", "", "copy"),
        ("RUNNING", "", "skip"),
        ("COMPLETED", "", "skip"),
        ("FAILED", "", "skip"),
        ("TIMEOUT", "", "skip"),
        ("OUT_OF_MEMORY", "", "skip"),
        ("NODE_FAIL", "", "skip"),
        ("PREEMPTED", "", "skip"),
        ("BOOT_FAIL", "", "skip"),
        ("DEADLINE", "", "skip"),
        ("", "", "skip"),
        ("", "CANCELLED", "copy"),
        ("", "FAILED", "skip"),
    ],
)
def test_sanity_netrc_check(
    tmp_path: Path, sacct_state: str | None, scontrol_state: str | None, expected: str
) -> None:
    helper = _groovy_function_body(_l0_test_code_lines(), "shouldCopySanityNetrc")
    script_match = re.search(r'netrcCheckScript = """(.*?)"""\.stripIndent\(\)', helper, re.S)
    assert script_match
    script = script_match[1].replace("${jobWorkspace}", str(tmp_path)).replace("\\$", "$")
    script = script.replace("\\\\n", "\\n")
    encoded = base64.b64encode(script.encode()).decode()
    command_match = re.search(r'def netrcCheckCommand = "(.*?)"', helper)
    assert command_match
    command = command_match[1].replace(
        "${netrcCheckScript.bytes.encodeBase64().toString()}", encoded
    )
    # tcsh rejects literal newlines and history-expansion bangs in single-quoted remote commands.
    assert not (set("\n\r!") & set(command))
    if sacct_state is not None:
        (tmp_path / "slurm_job_id.txt").write_text("123\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "sacct", f"#!/bin/bash\nprintf '%s\\n' '{sacct_state or ''}'\n")
    scontrol_out = f"JobId=123 JobState={scontrol_state}" if scontrol_state else ""
    _write_executable(bin_dir / "scontrol", f"#!/bin/bash\nprintf '%s\\n' '{scontrol_out}'\n")
    env = dict(os.environ, PATH=f"{bin_dir}:{os.defpath}")
    proc = subprocess.run(
        ["bash", "-c", command],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == expected


@pytest.mark.parametrize(
    ("state", "has_netrc", "expected_rc", "expected_action"),
    [
        ("RUNNING", False, 0, "reuse"),
        ("COMPLETED", False, 0, "reuse"),
        ("FAILED", False, 0, "reuse"),
        ("TIMEOUT", False, 0, "reuse"),
        ("OUT_OF_MEMORY", False, 0, "reuse"),
        ("CANCELLED by 123", True, 0, "resubmit"),
        ("CANCELLED", False, 1, "refuse_netrc"),
        ("", False, 1, "refuse_unknown"),
    ],
)
def test_sanity_submit_previous_job_routing(
    tmp_path: Path, state: str, has_netrc: bool, expected_rc: int, expected_action: str
) -> None:
    sbatch_body = _groovy_function_body(_l0_test_code_lines(), "runLLMTestlistWithSbatch")
    reuse_match = re.search(
        r'def reusePreviousStates = withholdNetrcOnFailover\s*\?\s*"([^"]+)"', sbatch_body
    )
    unknown_match = re.search(
        r'def unknownStateGuard = withholdNetrcOnFailover \? """(.*?)""" : ""', sbatch_body, re.S
    )
    missing_match = re.search(
        r'def missingNetrcGuard = withholdNetrcOnFailover \? """(.*?)""" : ""', sbatch_body, re.S
    )
    block_match = re.search(
        r'if \[ -f "\$\{jobWorkspace\}/slurm_job_id\.txt" \]; then(.*?esac\n\s*fi)',
        sbatch_body,
        re.S,
    )
    assert reuse_match and unknown_match and missing_match and block_match
    netrc = tmp_path / "artifactory-netrc"
    if has_netrc:
        netrc.write_text("dummy\n")
    (tmp_path / "slurm_job_id.txt").write_text("456\n")
    snippet = (
        f'if [ -f "{tmp_path}/slurm_job_id.txt" ]; then'
        + block_match[1]
        .replace("${jobWorkspace}", str(tmp_path))
        .replace("${reusePreviousStates}", reuse_match[1])
        .replace("${unknownStateGuard}", unknown_match[1])
        .replace("${missingNetrcGuard}", missing_match[1])
        .replace("${artifactoryNetrcPathNode}", str(netrc))
        .replace("\\$", "$")
        .replace("\\\\n", "\\n")
        + "\necho PROCEED_RESUBMIT\n"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    scancel_log = tmp_path / "scancel.log"
    _write_executable(bin_dir / "sacct", f"#!/bin/bash\nprintf '%s\\n' '{state}'\n")
    _write_executable(bin_dir / "scontrol", "#!/bin/bash\nexit 0\n")
    _write_executable(bin_dir / "scancel", f'#!/bin/bash\necho "$*" >> "{scancel_log}"\n')
    _write_executable(bin_dir / "sleep", "#!/bin/bash\nexit 0\n")
    env = dict(os.environ, PATH=f"{bin_dir}:{os.defpath}")
    env.pop("BASH_ENV", None)
    proc = subprocess.run(
        ["bash", "--norc", "-euo", "pipefail", "-c", snippet],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == expected_rc, output
    if expected_action == "reuse":
        assert "Reusing Slurm job 456" in output
        assert "PROCEED_RESUBMIT" not in output
        assert not scancel_log.exists()
    elif expected_action == "resubmit":
        assert "PROCEED_RESUBMIT" in output
        assert scancel_log.read_text().strip() == "456"
    elif expected_action == "refuse_netrc":
        assert "Refusing to resubmit sanity Slurm job 456" in output
        assert "PROCEED_RESUBMIT" not in output
        assert not scancel_log.exists()
    else:
        assert "Unable to determine state of previous sanity Slurm job 456" in output
        assert "PROCEED_RESUBMIT" not in output
        assert not scancel_log.exists()
