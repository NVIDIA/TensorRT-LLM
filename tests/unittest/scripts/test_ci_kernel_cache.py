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
"""The JIT kernel caches of a CI stage, kept between its runs.

Covers the slurm_kernel_cache.sh steps of slurm_install.sh and slurm_run.sh and their wiring in
L0_Test.groovy. tests/unittest/test_kernel_cache.py covers the snapshots themselves.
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
    store|quarantine) exit 0 ;;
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
_POST_MERGE = {**_ENABLED, "TRTLLM_CI_KERNEL_CACHE_NAME": "3118-job"}
_WARM = {"STUB_LOAD": "warm:3114-job"}


def test_steps_do_nothing_without_a_store(tmp_path: Path):
    output, calls = _run_steps(tmp_path, {})
    assert calls == []
    assert "KERNEL_CACHE_DIR=\n" in output and "DONE exit=0" in output
    assert not list((tmp_path / "ws").iterdir())


def test_steps_survive_a_failing_python(tmp_path: Path):
    output, calls = _run_steps(tmp_path, {**_POST_MERGE, "STUB_FAIL_ALL": "1"})
    assert calls == []
    assert "KERNEL_CACHE_DIR=\n" in output and "DONE exit=0" in output
    assert (tmp_path / "ws" / "kernel_cache_job_77" / "load_node0").read_text() == "cold\n"


def test_steps_store_a_passing_post_merge_run(tmp_path: Path):
    output, calls = _run_steps(tmp_path, {**_POST_MERGE, **_WARM})
    assert f"KERNEL_CACHE_DIR={tmp_path / 'kernel_cache'}\n" in output and "DONE exit=0" in output
    assert [call[0] for call in calls] == ["load", "store"]
    load, store = calls
    state_dir = tmp_path / "ws" / "kernel_cache_job_77"
    for call in (load, store):
        assert (_option(call, "--store"), _option(call, "--scope")) == ("/store", STAGE)
        assert (_option(call, "--node-index"), _option(call, "--dir")) == (
            "0",
            str(tmp_path / "kernel_cache"),
        )
    assert _option(load, "--summary") == str(state_dir / "load_node0.json")
    assert (_option(store, "--name"), _option(store, "--restored")) == ("3118-job", "warm:3114-job")
    assert (state_dir / "load_node0").read_text() == "warm:3114-job\n"
    phases = (tmp_path / "ws" / "phase_timeline.jsonl").read_text().splitlines()
    assert [json.loads(line)["phase_id"] for line in phases] == [
        "kernel_cache_load",
        "kernel_cache_store",
    ]


def test_steps_quarantine_after_a_failed_warm_run(tmp_path: Path):
    output, calls = _run_steps(tmp_path, {**_POST_MERGE, **_WARM}, exit_code=1)
    assert "DONE exit=1" in output
    assert [call[0] for call in calls] == ["load", "quarantine"]
    assert "--all" in calls[-1]


def test_steps_keep_snapshots_after_a_failed_cold_run(tmp_path: Path):
    _, calls = _run_steps(tmp_path, {**_POST_MERGE, "STUB_LOAD": "cold"}, exit_code=1)
    assert [call[0] for call in calls] == ["load"]


def test_steps_run_without_the_caches_after_a_failed_load(tmp_path: Path):
    output, calls = _run_steps(tmp_path, {**_POST_MERGE, "STUB_FAIL_LOAD": "1"})
    assert [call[0] for call in calls] == ["load"]
    assert "KERNEL_CACHE_DIR=\n" in output and "DONE exit=0" in output
    assert (tmp_path / "ws" / "kernel_cache_job_77" / "load_node0").read_text() == "cold\n"


def test_steps_only_read_outside_post_merge(tmp_path: Path):
    output, calls = _run_steps(tmp_path, {**_ENABLED, **_WARM})
    assert [call[0] for call in calls] == ["load"]
    assert f"KERNEL_CACHE_DIR={tmp_path / 'kernel_cache'}\n" in output


def test_steps_load_and_store_on_the_first_task_of_a_node_only(tmp_path: Path):
    # The first task of the node loaded the caches before the install lock let this one start.
    (tmp_path / "kernel_cache").mkdir()
    (tmp_path / "kernel_cache" / MARKER).touch()
    env = {**_POST_MERGE, **_WARM, "SLURM_LOCALID": "1", "SLURM_PROCID": "1"}
    output, calls = _run_steps(tmp_path, env)
    assert calls == []
    assert f"KERNEL_CACHE_DIR={tmp_path / 'kernel_cache'}\n" in output


def test_steps_use_the_node_index_of_their_node(tmp_path: Path):
    # Rank 0 runs on node 0 and records the job's result there.
    state_dir = tmp_path / "ws" / "kernel_cache_job_77"
    state_dir.mkdir(parents=True)
    (state_dir / "verdict").write_text("0\n")
    env = {**_POST_MERGE, **_WARM, "SLURM_JOB_NUM_NODES": "2", "SLURM_NODEID": "1"}
    _, calls = _run_steps(tmp_path, {**env, "SLURM_PROCID": "4"})
    assert [(call[0], _option(call, "--node-index")) for call in calls] == [
        ("load", "1"),
        ("store", "1"),
    ]
    assert _option(calls[0], "--summary") == str(state_dir / "load_node1.json")
    assert (state_dir / "done_node1").exists()


def test_steps_wait_for_the_nodes_of_their_own_step(tmp_path: Path):
    # Rank 0 of a failed run waits for every node of its step to finish, not for the job's others.
    env = {**_POST_MERGE, **_WARM, "SLURM_JOB_NUM_NODES": "4", "SLURM_STEP_NUM_NODES": "1"}
    output, calls = _run_steps(tmp_path, env, exit_code=1)
    assert "DONE exit=1" in output
    assert [call[0] for call in calls] == ["load", "quarantine"]


def test_steps_store_nothing_from_a_disaggregated_server(tmp_path: Path):
    env = {**_POST_MERGE, **_WARM, "DISAGG_SERVING_TYPE": "GEN_0"}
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


def test_l0_test_stores_snapshots_only_from_post_merge_pipelines():
    body = _groovy_function("getKernelCacheLaunch")
    # A pull request can set IS_POST_MERGE or select post-merge stages, but cannot set this.
    assert "globalVars[POST_MERGE_BUILD_NUMBER]" in body
    # runLLMTestlistWithSbatch has no globalVars parameter: only a script field reaches it there.
    assert re.search(r"^@Field\ndef globalVars = \[", L0_TEST.read_text(), re.M)
    assert "IS_POST_MERGE" not in body and "Post-Merge" not in body
    assert re.search(r"\$\{store \? '' : ':ro'\}", body)
    assert "TRTLLM_CI_KERNEL_CACHE_NAME" in body.split("if (store)")[1]
    assert "isInfraDryRun()" in body


def test_l0_test_adds_the_store_to_the_one_mount_option():
    text = L0_TEST.read_text()
    assert text.count('"--container-env=') == 1
    sbatch = _groovy_function("runLLMTestlistWithSbatch")
    assert 'mounts += ",${kernelCache.mount}"' in sbatch
    assert 'envExportStatements += "\\n${kernelCache.exports}"' in sbatch


def _l0_test_stage_names(text: str) -> set:
    names = set(re.findall(r'^\s*"([^"]+)": \[', text, re.M))
    for template, splits in re.findall(
        r'buildStageConfigs\(\s*"([^"]+)",\s*"[^"]*",\s*"[^"]*",\s*(\d+)\s*,', text
    ):
        for split in range(1, int(splits) + 1):
            if "{split}" in template:
                names.add(template.replace("{split}", str(split)))
            else:
                names.add(f"{template}-{split}")
    return names


def test_l0_test_keeps_caches_of_aggregated_perf_sanity_stages_only():
    text = L0_TEST.read_text()
    stages = re.search(r"KERNEL_CACHE_STAGES = \[(.*?)\] as Set", text, re.S)
    names = re.findall(r'"([^"]+)"', stages.group(1))
    assert names and all("PerfSanity" in n and "Disagg" not in n for n in names)
    # A renamed stage would otherwise lose its caches without any error.
    assert set(names) <= _l0_test_stage_names(text)
