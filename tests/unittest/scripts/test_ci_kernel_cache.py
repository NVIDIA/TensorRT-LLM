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
"""The JIT kernels that CI stages share between their runs through a store.

Covers the slurm_kernel_cache.sh steps of slurm_install.sh and slurm_run.sh and their wiring in
L0_Test.groovy. tests/unittest/test_kernel_cache.py covers the store itself.
"""

import importlib.util
import json
import os
import re
import shlex
import subprocess
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SHELL_STEPS = REPO_ROOT / "jenkins" / "scripts" / "slurm_kernel_cache.sh"
MODULE = REPO_ROOT / "tensorrt_llm" / "kernel_cache.py"
L0_TEST = REPO_ROOT / "jenkins" / "L0_Test.groovy"
STAGE = "GB300-8_GPUs-2_Nodes-PyTorch-PerfSanity-Node2-GPU8-Post-Merge-1_of_4"
MARKER = ".trtllm_kernel_cache.json"

# Stands in for python3. `-I -c` prints the module's path; `-I <module> <command> ...` records the
# command and plays it back: load makes the directory that --dir names and prints $STUB_LOAD.
# STUB_FAIL_ALL fails every call and STUB_FAIL_LOAD the load.
_STUB = """#!/bin/bash
if [ "$1" = "-I" ] && [ "$2" = "-c" ]; then
    echo module >> "$STUB_LOG"
    [ -n "${STUB_FAIL_ALL:-}" ] && exit 1
    echo /pkg/tensorrt_llm/kernel_cache.py
    exit 0
fi
shift 2
echo "$*" >> "$STUB_LOG"
[ -n "${STUB_FAIL_ALL:-}" ] && exit 1
case "$1" in
    load)
        [ -n "${STUB_FAIL_LOAD:-}" ] && exit 1
        while [ "$#" -gt 1 ] && [ "$1" != "--dir" ]; do shift; done
        mkdir -p "$2" && touch "$2/.trtllm_kernel_cache.json"
        echo "${STUB_LOAD:-cold}"
        exit 0 ;;
    store) exit 0 ;;
esac
exit 1
"""


def _run_steps(
    tmp_path: Path, env: dict[str, str], exit_code: int = 0
) -> tuple[str, list[list[str]]]:
    """Run the steps of slurm_install.sh and slurm_run.sh on one task.

    The steps run under the error handling of these scripts, around tests that exit with
    ``exit_code``. Returns the output and the commands that the steps ran the module with.
    """
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir(exist_ok=True)
    (stub_dir / "python3").write_text(_STUB)
    (stub_dir / "python3").chmod(0o755)
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    script = textwrap.dedent(f"""\
        set -xEeuo pipefail
        trap 'rc=$?; echo "ERR trap at line $LINENO (exit $rc)"; exit $rc' ERR
        jobWorkspace={workspace}
        source {SHELL_STEPS}
        KERNEL_CACHE_DIR={tmp_path / "kernel_cache"}
        # slurm_install.sh
        kernel_cache_load
        # slurm_run.sh
        kernel_cache_init
        if [ "${{SLURM_JOB_NUM_NODES:-1}}" -eq 1 ]; then
            for v in ${{!SLURM@}}; do
                if [ "$v" != "SLURM_PROCID" ]; then
                    unset "$v"
                fi
            done
        fi
        kernel_cache_export
        echo "KERNEL_CACHE_DIR=${{TRTLLM_KERNEL_CACHE_DIR:-}}"
        echo "KERNEL_CACHE_NODES=${{TRTLLM_CI_KERNEL_CACHE_NODES:-}}"
        set +e
        pytest_exit_code={exit_code}
        kernel_cache_finish "$pytest_exit_code"
        echo "DONE exit=$pytest_exit_code"
        """)
    full_env = {
        "PATH": f"{stub_dir}:{os.environ['PATH']}",
        "STUB_LOG": str(log),
        "SLURM_PROCID": "0",
        "SLURM_LOCALID": "0",
        "SLURM_NODEID": "0",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_JOB_ID": "77",
        **env,
    }
    result = subprocess.run(
        ["bash", "-c", script], env=full_env, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
    calls = log.read_text().splitlines() if log.exists() else []
    return result.stdout, [shlex.split(call) for call in calls if call != "module"]


def _option(call: list[str], name: str) -> str:
    return call[call.index(name) + 1]


_ENABLED = {"TRTLLM_CI_KERNEL_CACHE_STORE": "/store", "TRTLLM_CI_KERNEL_CACHE_SCOPE": STAGE}
_NAMED = {**_ENABLED, "TRTLLM_CI_KERNEL_CACHE_NAME": "3118-job"}
_WARM = {"STUB_LOAD": "warm:3114-job"}


def test_steps_do_nothing_without_a_store(tmp_path: Path):
    output, calls = _run_steps(tmp_path, {})
    assert calls == []
    assert "KERNEL_CACHE_DIR=\n" in output and "DONE exit=0" in output
    assert not list((tmp_path / "ws").iterdir())


def test_steps_survive_a_failing_python(tmp_path: Path):
    output, calls = _run_steps(tmp_path, {**_NAMED, "STUB_FAIL_ALL": "1"})
    assert calls == []
    assert "KERNEL_CACHE_DIR=\n" in output and "DONE exit=0" in output
    assert (tmp_path / "ws" / "kernel_cache_job_77" / "load_node0").read_text() == "cold\n"


def test_steps_store_a_passing_named_run(tmp_path: Path):
    output, calls = _run_steps(tmp_path, {**_NAMED, **_WARM})
    assert f"KERNEL_CACHE_DIR={tmp_path / 'kernel_cache'}\n" in output and "DONE exit=0" in output
    assert [call[0] for call in calls] == ["load", "store"]
    load, store = calls
    state_dir = tmp_path / "ws" / "kernel_cache_job_77"
    kernel_cache = str(tmp_path / "kernel_cache")
    # Every job loads the same pool, whatever its stage and node.
    assert load[1:] == [
        "--store",
        "/store",
        "--dir",
        kernel_cache,
        "--summary",
        str(state_dir / "load_node0.json"),
    ]
    assert (_option(store, "--store"), _option(store, "--dir")) == ("/store", kernel_cache)
    assert (
        _option(store, "--name"),
        _option(store, "--scope"),
        _option(store, "--node-index"),
    ) == ("3118-job", STAGE, "0")
    assert (state_dir / "load_node0").read_text() == "warm:3114-job\n"
    phases = (tmp_path / "ws" / "phase_timeline.jsonl").read_text().splitlines()
    assert [json.loads(line)["phase_id"] for line in phases] == [
        "kernel_cache_load",
        "kernel_cache_store",
    ]


@pytest.mark.parametrize("loaded", ["warm:3114-job", "cold"])
def test_steps_add_nothing_and_quarantine_nothing_after_a_failed_run(tmp_path: Path, loaded: str):
    output, calls = _run_steps(tmp_path, {**_NAMED, "STUB_LOAD": loaded}, exit_code=1)
    assert "DONE exit=1" in output
    assert [call[0] for call in calls] == ["load"]


def test_steps_run_without_the_caches_after_a_failed_load(tmp_path: Path):
    output, calls = _run_steps(tmp_path, {**_NAMED, "STUB_FAIL_LOAD": "1"})
    assert [call[0] for call in calls] == ["load"]
    assert "KERNEL_CACHE_DIR=\n" in output and "DONE exit=0" in output
    assert (tmp_path / "ws" / "kernel_cache_job_77" / "load_node0").read_text() == "cold\n"


def test_steps_only_read_without_a_run_name(tmp_path: Path):
    output, calls = _run_steps(tmp_path, {**_ENABLED, **_WARM})
    assert [call[0] for call in calls] == ["load"]
    assert f"KERNEL_CACHE_DIR={tmp_path / 'kernel_cache'}\n" in output


def test_steps_load_and_store_on_the_first_task_of_a_node_only(tmp_path: Path):
    # The first task of the node loaded the caches before the install lock let this one start.
    (tmp_path / "kernel_cache").mkdir()
    (tmp_path / "kernel_cache" / MARKER).touch()
    env = {**_NAMED, **_WARM, "SLURM_LOCALID": "1", "SLURM_PROCID": "1"}
    output, calls = _run_steps(tmp_path, env)
    assert calls == []
    assert f"KERNEL_CACHE_DIR={tmp_path / 'kernel_cache'}\n" in output


def test_steps_use_the_node_index_of_their_node(tmp_path: Path):
    # Rank 0 runs on node 0 and records the job's result there.
    state_dir = tmp_path / "ws" / "kernel_cache_job_77"
    state_dir.mkdir(parents=True)
    (state_dir / "verdict").write_text("0\n")
    env = {**_NAMED, **_WARM, "SLURM_JOB_NUM_NODES": "2", "SLURM_NODEID": "1"}
    _, calls = _run_steps(tmp_path, {**env, "SLURM_PROCID": "4"})
    assert [call[0] for call in calls] == ["load", "store"]
    assert _option(calls[0], "--summary") == str(state_dir / "load_node1.json")
    assert _option(calls[1], "--node-index") == "1"


def test_steps_count_the_nodes_of_their_own_step(tmp_path: Path):
    # The tests of the step look for the load of each of its nodes, not of the job's others.
    env = {**_NAMED, **_WARM, "SLURM_JOB_NUM_NODES": "4", "SLURM_STEP_NUM_NODES": "1"}
    output, _ = _run_steps(tmp_path, env)
    assert "KERNEL_CACHE_NODES=1\n" in output


def test_steps_store_nothing_from_a_disaggregated_server(tmp_path: Path):
    env = {**_NAMED, **_WARM, "DISAGG_SERVING_TYPE": "GEN_0"}
    output, calls = _run_steps(tmp_path, env)
    assert [call[0] for call in calls] == ["load"]
    assert f"KERNEL_CACHE_DIR={tmp_path / 'kernel_cache'}\n" in output
    assert not (tmp_path / "ws" / "kernel_cache_job_77" / "verdict").exists()


def test_steps_name_the_marker_of_the_module():
    spec = importlib.util.spec_from_file_location("kernel_cache_for_steps", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.MARKER == MARKER
    assert re.search(rf"^KERNEL_CACHE_MARKER={re.escape(MARKER)}$", SHELL_STEPS.read_text(), re.M)


def test_steps_find_the_installed_module():
    installed = subprocess.run(
        [
            "python3",
            "-I",
            "-c",
            "import importlib.util; print(importlib.util.find_spec('tensorrt_llm'))",
        ],
        capture_output=True,
        text=True,
    )
    if installed.returncode != 0 or installed.stdout.strip() == "None":
        pytest.skip("tensorrt_llm is not installed")
    found = subprocess.run(
        ["bash", "-c", f"source {SHELL_STEPS} && _kernel_cache_module"],
        check=True,
        capture_output=True,
        text=True,
    )
    path = Path(found.stdout.strip())
    assert path.name == "kernel_cache.py" and path.is_file()
    assert (path.parent / "__init__.py").is_file()


def _groovy_function(name: str) -> str:
    text = L0_TEST.read_text()
    start = text.index(f"def {name}(")
    return text[start : text.index("\n}\n", start)]


def test_l0_test_adds_to_the_store_from_post_merge_pipelines_only():
    body = _groovy_function("getKernelCacheLaunch")
    # Other pipelines get the store read-only and no run name, so their stages only load.
    assert 'mount: "${hostDir}:${KERNEL_CACHE_STORE_MOUNT}:ro"' in body
    assert body.count("export TRTLLM_CI_KERNEL_CACHE_NAME=") == 1
    assert "export TRTLLM_CI_KERNEL_CACHE_NAME=${postMergeBuildNumber}-${jobName}" in body
    assert body.index(":ro") < body.index("export TRTLLM_CI_KERNEL_CACHE_NAME=")
    assert "globalVars[POST_MERGE_BUILD_NUMBER]" in body and "build-" not in body
    # Only post-merge jobs have a post-merge build number, whatever stages a pull request runs.
    merge_request = (REPO_ROOT / "jenkins" / "L0_MergeRequest.groovy").read_text()
    assert (
        "(POST_MERGE_BUILD_NUMBER): (env.JOB_NAME ==~ /.*PostMerge.*/) ? env.BUILD_NUMBER : null"
        in merge_request
    )
    # runLLMTestlistWithSbatch has no globalVars parameter: only a script field reaches it there.
    assert re.search(r"^@Field\ndef globalVars = \[", L0_TEST.read_text(), re.M)
    assert "isInfraDryRun()" in body


def test_l0_test_mounts_the_store_of_the_cluster_of_the_stage():
    text = L0_TEST.read_text()
    # Every stage that runs through sbatch shares kernels; no list of stages limits it.
    assert "KERNEL_CACHE_STAGES" not in text
    sbatch = _groovy_function("runLLMTestlistWithSbatch")
    assert "getKernelCacheLaunch(stageName, partition.clusterName)" in sbatch
    lookup = _groovy_function("getKernelCacheHostDir")
    assert "env.TRTLLM_CI_KERNEL_CACHE_HOST_DIRS" in lookup
    assert "parts[0].trim() != clusterName" in lookup


def test_l0_test_adds_the_store_to_the_one_mount_option():
    text = L0_TEST.read_text()
    assert text.count('"--container-env=') == 1
    sbatch = _groovy_function("runLLMTestlistWithSbatch")
    assert 'mounts += ",${kernelCache.mount}"' in sbatch
    assert 'envExportStatements += "\\n${kernelCache.exports}"' in sbatch
