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
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
REGISTRY_FILE = REPO_ROOT / "jenkins" / "config" / "shared_cache_registry.yml"
REGISTRY_SCRIPT = REPO_ROOT / "jenkins" / "scripts" / "shared_cache_registry.py"
SLURM_SHARED_CACHE_SH = REPO_ROOT / "jenkins" / "scripts" / "slurm_shared_cache.sh"

sys.path.insert(0, str(REPO_ROOT / "jenkins" / "scripts"))
import shared_cache_registry as scr  # noqa: E402


def _write_registry(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "registry.yml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _valid_app(**overrides) -> dict:
    app = {
        "name": "kernel_cache",
        "owner": "@owner",
        "version": "v1",
        "mount_path": "/ci-cache/kernel_cache",
        "local_dir": "/tmp/trtllm_kernel_cache",
        "host_mode": "0700",
        "pre_merge_mode": "ro",
        "post_merge_mode": "rw",
        "enabled_clusters": ["nsc-lhr", "nsc-svg"],
        "quota_gb": 30,
        "max_files": 300000,
        "max_ttl_days": 10,
        "gc": {"mode": "custom", "command": "python3 prune.py --store {dir}"},
    }
    app.update(overrides)
    return app


def test_production_registry_is_valid() -> None:
    reg = scr.load_and_validate_registry(str(REGISTRY_FILE))
    assert reg["root_subdir"] == "users/svc_tensorrt/ci_cache"
    assert len(reg["apps"]) >= 1
    assert any(app["name"] == "kernel_cache" for app in reg["apps"])


@pytest.mark.parametrize(
    "bad_override,err_match",
    [
        ({"host_mode": "0775"}, "host_mode"),
        ({"host_mode": "0777"}, "host_mode"),
        ({"pre_merge_mode": "rw"}, "pre_merge_mode"),
        ({"max_ttl_days": 31}, "max_ttl_days"),
        ({"max_ttl_days": 0}, "max_ttl_days"),
        ({"mount_path": "/tmp/escape"}, "mount_path"),
        ({"mount_path": "/ci-cache/../etc"}, "mount_path"),
        ({"version": "../v1"}, "version"),
        ({"owner": "   "}, "owner"),
        ({"gc": {"mode": "custom"}}, "gc.command"),
        ({"quota_gb": 0}, "quota_gb"),
    ],
)
def test_registry_rejects_unsafe_app_fields(
    tmp_path: Path, bad_override: dict, err_match: str
) -> None:
    reg_path = _write_registry(
        tmp_path,
        {"root_subdir": "users/svc_tensorrt/ci_cache", "apps": [_valid_app(**bad_override)]},
    )
    with pytest.raises(ValueError, match=err_match):
        scr.load_and_validate_registry(str(reg_path))


def test_registry_rejects_traversal_in_root_subdir(tmp_path: Path) -> None:
    reg_path = _write_registry(
        tmp_path,
        {"root_subdir": "../outside", "apps": [_valid_app()]},
    )
    with pytest.raises(ValueError, match="root_subdir"):
        scr.load_and_validate_registry(str(reg_path))


def test_resolve_pre_merge_mounts_read_only_and_omits_run_name(tmp_path: Path) -> None:
    reg_path = _write_registry(
        tmp_path,
        {"root_subdir": "users/svc_tensorrt/ci_cache", "apps": [_valid_app()]},
    )
    res = scr.resolve_stage_caches(
        registry_file=str(reg_path),
        cluster_name="nsc-lhr",
        scratch_path="/lustre/fsw/project",
        container_runtime="ENROOT",
        stage_name="GB300-4_GPUs-PyTorch-1",
        post_merge_build_number="",
        job_name="LLM/main/L0_MergeRequest_PR",
    )
    assert res["mounts"] == [
        "/lustre/fsw/project/users/svc_tensorrt/ci_cache/kernel_cache/v1:/ci-cache/kernel_cache:ro"
    ]
    assert "export TRTLLM_SHARED_CACHE_ROLE=pre_merge" in res["exports"]
    assert "export TRTLLM_CI_KERNEL_CACHE_STORE=/ci-cache/kernel_cache" in res["exports"]
    assert not any("RUN_NAME" in e or "KERNEL_CACHE_NAME" in e for e in res["exports"])


def test_resolve_post_merge_mounts_rw_and_sets_run_name(tmp_path: Path) -> None:
    reg_path = _write_registry(
        tmp_path,
        {"root_subdir": "users/svc_tensorrt/ci_cache", "apps": [_valid_app()]},
    )
    res = scr.resolve_stage_caches(
        registry_file=str(reg_path),
        cluster_name="nsc-svg",
        scratch_path="/lustre/fsw/project/",
        container_runtime="ENROOT",
        stage_name="DGX_B200-PyTorch-Post-Merge-1",
        post_merge_build_number="4567",
        job_name="LLM/main/L0_PostMerge",
    )
    assert res["mounts"] == [
        "/lustre/fsw/project/users/svc_tensorrt/ci_cache/kernel_cache/v1:/ci-cache/kernel_cache"
    ]
    assert "export TRTLLM_SHARED_CACHE_ROLE=post_merge" in res["exports"]
    assert "export TRTLLM_SHARED_CACHE_RUN_NAME=4567-LLM_main_L0_PostMerge" in res["exports"]
    assert "export TRTLLM_CI_KERNEL_CACHE_NAME=4567-LLM_main_L0_PostMerge" in res["exports"]


def test_resolve_honors_kill_switches_and_runtime_filters(tmp_path: Path) -> None:
    reg_path = _write_registry(
        tmp_path,
        {"root_subdir": "users/svc_tensorrt/ci_cache", "apps": [_valid_app()]},
    )
    common = dict(
        registry_file=str(reg_path),
        cluster_name="nsc-lhr",
        scratch_path="/lustre/fsw/project",
        container_runtime="ENROOT",
        stage_name="GB300-PyTorch-1",
    )
    assert scr.resolve_stage_caches(**common, disable_shared_cache="1")["mounts"] == []
    assert scr.resolve_stage_caches(**common, disabled_apps="kernel_cache")["mounts"] == []
    assert scr.resolve_stage_caches(**common, infra_dry_run=True)["mounts"] == []
    assert scr.resolve_stage_caches(**{**common, "container_runtime": "DOCKER"})["mounts"] == []
    assert scr.resolve_stage_caches(**{**common, "cluster_name": "other-cluster"})["mounts"] == []


def test_cli_validate_and_resolve_roundtrip() -> None:
    proc = subprocess.run(
        [sys.executable, str(REGISTRY_SCRIPT), "validate", "--registry", str(REGISTRY_FILE)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(proc.stdout)["valid"] is True

    proc_res = subprocess.run(
        [
            sys.executable,
            str(REGISTRY_SCRIPT),
            "resolve",
            "--registry",
            str(REGISTRY_FILE),
            "--cluster",
            "nsc-lhr",
            "--scratch-path",
            "/lustre/fsw/project",
            "--container-runtime",
            "ENROOT",
            "--stage-name",
            "GB300-4_GPUs-PyTorch-1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc_res.stdout)
    assert len(payload["mounts"]) == 1
    assert payload["mounts"][0].endswith(":/ci-cache/kernel_cache:ro")


def _make_mock_kernel_cache_module(tmp_path: Path) -> Path:
    mod = tmp_path / "mock_kernel_cache.py"
    mod.write_text(
        textwrap.dedent("""\
            import json, os, sys
            cmd = sys.argv[1]
            args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
            log_path = os.environ["MOCK_KC_LOG"]
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"cmd": cmd, "args": args}) + "\\n")
            if cmd == "load":
                os.makedirs(args["--dir"], exist_ok=True)
                with open(os.path.join(args["--dir"], ".trtllm_kernel_cache.json"), "w") as m:
                    m.write("{}")
                print("warm:10")
        """),
        encoding="utf-8",
    )
    return mod


def _run_hook_lifecycle(
    tmp_path: Path,
    role: str,
    mode: str,
    exit_code: int,
    store_mode: int = 0o700,
    disable: str = "",
) -> tuple[list[dict], list[dict], str]:
    store_dir = tmp_path / "store"
    store_dir.mkdir(parents=True)
    os.chmod(store_dir, store_mode)
    local_dir = tmp_path / "local_kc"
    workspace = tmp_path / "ws"
    workspace.mkdir(parents=True)
    log_path = tmp_path / "mock_kc.jsonl"
    mock_mod = _make_mock_kernel_cache_module(tmp_path)

    env = os.environ.copy()
    env.update(
        {
            "jobWorkspace": str(workspace),
            "SLURM_JOB_ID": "999",
            "SLURM_NODEID": "0",
            "SLURM_LOCALID": "0",
            "SLURM_PROCID": "0",
            "SLURM_JOB_NUM_NODES": "1",
            "TRTLLM_SHARED_CACHE_ROLE": role,
            "TRTLLM_SHARED_CACHE_SCOPE": "GB300-PyTorch-1",
            "TRTLLM_SHARED_CACHE_APPS": f"kernel_cache:{store_dir}:{local_dir}:{mode}:60:60",
            "TRTLLM_SHARED_CACHE_KERNEL_MODULE": str(mock_mod),
            "TRTLLM_SHARED_CACHE_VERDICT_WAIT_S": "5",
            "MOCK_KC_LOG": str(log_path),
        }
    )
    if role == "post_merge":
        env["TRTLLM_SHARED_CACHE_RUN_NAME"] = "1234-L0_PostMerge"
    if disable:
        env["DISABLE_SHARED_CACHE"] = disable

    script = textwrap.dedent(f"""\
        set -euo pipefail
        source "{SLURM_SHARED_CACHE_SH}"
        shared_cache_load
        shared_cache_init
        shared_cache_export
        shared_cache_finish {exit_code}
    """)
    proc = subprocess.run(
        ["bash", "-c", script], env=env, check=True, capture_output=True, text=True
    )

    calls = (
        [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        if log_path.exists()
        else []
    )
    timeline_path = workspace / "phase_timeline.jsonl"
    phases = (
        [json.loads(line) for line in timeline_path.read_text(encoding="utf-8").splitlines()]
        if timeline_path.exists()
        else []
    )
    return calls, phases, proc.stdout


def test_hook_pre_merge_loads_but_never_stores(tmp_path: Path) -> None:
    calls, phases, stdout = _run_hook_lifecycle(tmp_path, role="pre_merge", mode="ro", exit_code=0)
    assert [c["cmd"] for c in calls] == ["load"]
    assert "TRTLLM_KERNEL_CACHE_DIR=" in stdout
    assert [p["phase_id"] for p in phases] == ["shared_cache_load"]


def test_hook_post_merge_stores_only_when_verdict_is_zero(tmp_path: Path) -> None:
    pass_calls, pass_phases, _ = _run_hook_lifecycle(
        tmp_path / "pass", role="post_merge", mode="rw", exit_code=0
    )
    assert [c["cmd"] for c in pass_calls] == ["load", "store"]
    assert [p["phase_id"] for p in pass_phases] == ["shared_cache_load", "shared_cache_store"]

    fail_calls, _, _ = _run_hook_lifecycle(
        tmp_path / "fail", role="post_merge", mode="rw", exit_code=1
    )
    assert [c["cmd"] for c in fail_calls] == ["load"]


def test_hook_rejects_group_writable_store_and_falls_back(tmp_path: Path) -> None:
    calls, phases, stdout = _run_hook_lifecycle(
        tmp_path, role="pre_merge", mode="ro", exit_code=0, store_mode=0o770
    )
    assert calls == []
    assert "falling back to cold" in stdout
    assert phases[0]["meta"]["state"] == "cold"


def test_hook_honors_disable_shared_cache_kill_switch(tmp_path: Path) -> None:
    calls, phases, stdout = _run_hook_lifecycle(
        tmp_path, role="post_merge", mode="rw", exit_code=0, disable="1"
    )
    assert calls == []
    assert phases == []
    assert "DISABLE_SHARED_CACHE" in stdout
