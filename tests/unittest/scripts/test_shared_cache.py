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
import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

__extra_import_path__ = ["~/jenkins/scripts"]
import shared_cache_adapter as adapter
import shared_cache_registry as registry

pytestmark = pytest.mark.cpu_only
SCRIPTS = Path(registry.__file__).parent


def resolve(**overrides) -> dict:
    args = dict(
        registry_file=registry.DEFAULT_REGISTRY_FILE,
        cluster_name="nsc-lhr",
        scratch_path="/project",
        container_runtime="ENROOT",
        stage_name="GB300",
    )
    return registry.resolve_stage_caches(**{**args, **overrides})


@pytest.mark.parametrize("build", ["", "123"])
def test_read_only_mount_and_switches(build: str) -> None:
    result = resolve(post_merge_build_number=build, disabled_apps="kernel_cache.triton")
    assert result["mounts"] == [
        "/project/users/svc_tensorrt/ci_cache/kernel_cache/test:/ci-cache/kernel_cache:ro"
    ]
    app = json.loads(base64.b64decode(result["policy"]))["app"]
    assert not app["sub_caches"]["triton"]["enabled"]
    assert app["sub_caches"]["flashinfer"]["owner"] == app["owner"]
    for args in (
        {"disable_shared_cache": "1"},
        {"disabled_apps": "kernel_cache"},
        {"cluster_name": "other"},
        {"container_runtime": "DOCKER"},
        {"infra_dry_run": True},
    ):
        assert not resolve(**args)


@pytest.mark.parametrize(
    "bad",
    [
        {"version": "../escape"},
        {"host_mode": "0777"},
        {"post_merge_mode": "rw"},
        {"quota_gb": 0},
        {"sub_caches": [{"name": "unknown"}]},
        {"sub_caches": [{"name": "triton"}] * 2},
        {"max_ttl_days": 10, "sub_caches": [{"name": "triton", "max_ttl_days": 11}]},
        {"sub_caches": [{"name": "triton", "enabled": "false"}]},
    ],
)
def test_invalid_policy(tmp_path: Path, bad: dict) -> None:
    reg = yaml.safe_load(Path(registry.DEFAULT_REGISTRY_FILE).read_text())
    reg["apps"][0].update(bad)
    path = tmp_path / "registry.yml"
    path.write_text(yaml.safe_dump(reg))
    with pytest.raises(ValueError):
        resolve(registry_file=str(path))


def test_rank_gate_and_writer_mounts(tmp_path: Path) -> None:
    subprocess.run(
        [
            "bash",
            "-c",
            r"""
set -euo pipefail
source "$1/slurm_cache_sbatch.sh"
source "$1/slurm_shared_cache.sh"
jobWorkspace=$2
SLURM_JOB_ID=123
SLURM_JOB_NUM_NODES=2
enrootImagePath=image
srun() { echo "$*" >> "$jobWorkspace/calls"; }
cacheLocal=/tmp/stale
TRTLLM_CACHE_WRITEBACK=stale
cache_prepare "$jobWorkspace" test pre_merge
test "$sharedCacheMounts" = ",$jobWorkspace:/ci-cache/kernel_cache:ro"
test -z "${TRTLLM_CACHE_WRITEBACK:-}"
cache_publish 2 code
test ! -e "$jobWorkspace/calls"
cache_prepare "$jobWorkspace" test post_merge
trap - EXIT
test "$sharedCacheMounts" = ",$jobWorkspace:/ci-cache/kernel_cache:ro,/tmp/trtllm-ci-123-0:/tmp/trtllm_shared:rw"
rm "$jobWorkspace/calls"
shared_cache_init
SLURM_PROCID=0 shared_cache_finish 0
cache_publish 2 code
test ! -e "$jobWorkspace/calls"
SLURM_PROCID=1 shared_cache_finish 1
cache_publish 2 code
test ! -e "$jobWorkspace/calls"
SLURM_PROCID=1 shared_cache_finish 0
cache_publish 2 code
TRTLLM_CACHE_WRITEBACK=123_1
cache_publish 2 code
test "$(wc -l < "$jobWorkspace/calls")" -eq 1
grep -q -- '--ntasks-per-node=1' "$jobWorkspace/calls"
grep -q -- '--export=TRTLLM_CACHE_POLICY ' "$jobWorkspace/calls"
if grep -q -- '--container-name' "$jobWorkspace/calls"; then exit 1; fi
grep -Fq -- "--container-mounts=$cacheLocal:/tmp/trtllm_shared:ro,$cacheRoot:/ci-cache/kernel_cache:rw " "$jobWorkspace/calls"
""",
            "bash",
            str(SCRIPTS),
            str(tmp_path),
        ],
        check=True,
    )


def test_writer_rejects_writable_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter, "LOCAL", tmp_path / "kernel_cache")
    monkeypatch.setenv("TRTLLM_CACHE_POLICY", resolve()["policy"])
    monkeypatch.setattr("sys.argv", ["adapter", "store"])
    with pytest.raises(ValueError, match="read-only local inputs"):
        adapter.main()


def test_bundle_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = registry.load_and_validate_registry()["apps"][0]
    root = tmp_path.resolve() / "store"
    root.mkdir()
    rel = Path("sm100-abi/triton/key")
    monkeypatch.setattr(
        adapter, "pools", lambda module, root, local: {"triton": (rel, local / "triton", None)}
    )
    first = root.parent / "first"
    assert adapter.load(root, first, app, None)["state"] == "cold"
    unit = first / "triton" / "hash"
    unit.mkdir(parents=True)
    (unit / "__grp__kernel.json").write_text(
        json.dumps({"child_paths": {"kernel.so": str(unit / "kernel.so")}})
    )
    (unit / "kernel.so").write_bytes(b"jit")
    (unit / "kernel.lock").touch()
    result = adapter.inspect_local(root, first, app, None, "101_A_1_0")
    assert result["triton"]["published"] == 2
    second = root.parent / "second"
    assert adapter.load(root, second, app, None)["state"] == "warm"
    assert (second / "triton/hash/kernel.so").read_bytes() == b"jit"
    assert not (second / "triton/hash/kernel.lock").exists()
    assert "published" not in adapter.inspect_local(root, second, app, None, "102_B_2_0")["triton"]
    quarantine = root / rel / "quarantine"
    quarantine.mkdir()
    (quarantine / hashlib.sha256(b"jit").hexdigest()).touch()
    assert adapter.load(root, root.parent / "third", app, None)["state"] == "cold"
    next((root / rel).glob("*.tar.zst")).write_bytes(b"invalid")
    assert adapter.load(root, root.parent / "fourth", app, None)["state"] == "cold"
