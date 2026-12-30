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
from types import SimpleNamespace

import pytest
import yaml

__extra_import_path__ = ["~/jenkins/scripts"]
import shared_cache_registry as registry
from shared_cache_adapters import kernel_cache as adapter

pytestmark = pytest.mark.cpu_only
SCRIPTS = Path(registry.__file__).parent


def resolve(**overrides) -> dict:
    args = dict(
        registry_file=registry.DEFAULT_REGISTRY_FILE,
        cluster_name="nsc-lhr",
        scratch_path="/project",
        container_runtime="ENROOT",
        stage_name="GB300",
        resource="gpu",
    )
    return registry.resolve_stage_caches(**{**args, **overrides})


@pytest.mark.parametrize("build", ["", "123"])
def test_read_only_mount_and_switches(build: str) -> None:
    result = resolve(post_merge_build_number=build)
    [entry] = result["apps"]
    assert entry["name"] == "kernel_cache" and "writer" not in entry
    app = json.loads(base64.b64decode(entry["policy"]))["app"]
    assert [k for k, v in app["sub_caches"].items() if v["enabled"]] == ["triton"]
    assert app["sub_caches"]["flashinfer"]["owner"] == app["owner"]
    for args in (
        {"disable_shared_cache": "1"},
        {"disabled_apps": "kernel_cache"},
        {"disabled_apps": "kernel_cache.triton"},
        {"cluster_name": "other"},
        {"resource": "cpu"},
        {"stage_name": "GB300-PerfSanity"},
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
        {"stages": {"resource": "other"}},
        {"stages": {"include": "GPU*"}},
        {"sub_caches": [{"name": "triton", "stages": {"exclude": [None]}}]},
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


def test_stage_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(registry.ADAPTERS, "assets", ())
    app = yaml.safe_load(Path(registry.DEFAULT_REGISTRY_FILE).read_text())["apps"][0]
    app["sub_caches"][0]["stages"] = {"include": ["*PyTorch*"], "exclude": ["*Ray*"]}
    other = dict(app, name="assets", stages={}, sub_caches=[])
    path = tmp_path / "registry.yml"
    path.write_text(yaml.safe_dump({"apps": [app, other]}))

    def selected(stage, **kwargs):
        result = resolve(registry_file=path, stage_name=stage, **kwargs)
        return [entry["name"] for entry in result["apps"]]

    assert selected("PyTorch") == ["kernel_cache", "assets"]
    assert selected("PyTorch-Ray") == selected("CPP") == ["assets"]
    assert selected("PyTorch", resource="cpu") == ["assets"]
    assert selected("PyTorch", disabled_apps="kernel_cache.triton") == ["assets"]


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
TRTLLM_CACHE_APPS=stale
llmSrcNode=$1/../..
TRTLLM_CACHE_WRITEBACK=stale
cache_init
cache_prepare assets "$jobWorkspace" other pre_merge
test "$TRTLLM_CACHE_APPS" = " assets:other"
test "$sharedCacheMounts" = ",$jobWorkspace:/ci-cache/assets:ro"
test -z "${TRTLLM_CACHE_WRITEBACK:-}"
cache_publish 2 kernel_cache code
test ! -e "$jobWorkspace/calls"
cache_prepare kernel_cache "$jobWorkspace" test post_merge
trap - EXIT
handoff=/tmp/trtllm-ci-123-0-kernel_cache
localMount="$handoff:/tmp/trtllm_shared/kernel_cache"
kernelMount="$jobWorkspace:/ci-cache/kernel_cache"
test "$sharedCacheMounts" = ",$jobWorkspace:/ci-cache/assets:ro,$kernelMount:ro,$localMount:rw"
rm "$jobWorkspace/calls"
# A failed adapter should not suppress the next app's load.
timeout() { echo "$TRTLLM_CACHE_POLICY" >> "$jobWorkspace/policies"; [[ $TRTLLM_CACHE_POLICY != other ]]; }
SLURM_LOCALID=1 shared_cache_load
test ! -e "$jobWorkspace/policies"
SLURM_LOCALID=0 shared_cache_load
test "$(cat "$jobWorkspace/policies")" = $'other\ntest'
shared_cache_init
SLURM_PROCID=0 shared_cache_finish 0
cache_publish 2 kernel_cache code
test ! -e "$jobWorkspace/calls"
SLURM_PROCID=1 shared_cache_finish 1
cache_publish 2 kernel_cache code
test ! -e "$jobWorkspace/calls"
SLURM_PROCID=1 shared_cache_finish 0
cache_publish 2 assets other
cache_publish 2 kernel_cache code
TRTLLM_CACHE_WRITEBACK=123_1
cache_publish 2 kernel_cache code
test "$(wc -l < "$jobWorkspace/calls")" -eq 1
grep -q -- '--ntasks-per-node=1' "$jobWorkspace/calls"
grep -q -- '--export=TRTLLM_CACHE_POLICY ' "$jobWorkspace/calls"
if grep -q -- '--container-name' "$jobWorkspace/calls"; then exit 1; fi
grep -Fq -- "--container-mounts=$localMount:ro,$kernelMount:rw " "$jobWorkspace/calls"
""",
            "bash",
            str(SCRIPTS),
            str(tmp_path),
        ],
        check=True,
    )


def test_writer_rejects_writable_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter, "LOCAL", tmp_path / "kernel_cache")
    monkeypatch.setenv("TRTLLM_CACHE_POLICY", resolve()["apps"][0]["policy"])
    monkeypatch.setattr("sys.argv", ["adapter", "store"])
    with pytest.raises(ValueError, match="read-only local inputs"):
        adapter.main()


def test_triton_group_validation(tmp_path: Path) -> None:
    unit = tmp_path.resolve() / "hash"
    unit.mkdir()
    group = unit / "__grp__kernel.json"
    (unit / "kernel.cubin").touch()
    for children in (["missing"], ["../outside"], {"kernel.cubin": "/stale/kernel.cubin"}):
        group.write_text(json.dumps({"child_paths": children}))
        assert not adapter.triton_units(unit.parent)
    group.write_text(json.dumps({"child_paths": ["kernel.cubin"]}))
    assert len(adapter.triton_units(unit.parent)["hash"]) == 2


def test_bundle_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = registry.load_and_validate_registry()["apps"][0]
    root = tmp_path.resolve() / "store"
    root.mkdir()
    monkeypatch.delenv("TRTLLM_LOCAL_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    env = "TRITON_CACHE_DIR"
    cache = SimpleNamespace(env=env)
    rel = Path("sm100-abi/triton/key")
    kind = SimpleNamespace(cache=cache, key={"triton": "3.9"}, path=root / "layout-2" / rel)
    runtime = SimpleNamespace(
        unit_key=lambda cache, relative: relative.parts[0] + "/",
        LAYOUT="layout-2",
        node_versions=lambda: {"nvcc": "none"},
        source_digests=dict,
        nvcc_digest=lambda environ: "none",
        cache_dirs=lambda root, sources, nvcc: {env: root / "triton"},
        unit_types=lambda root, versions, sources: {env: kind},
    )
    first = root.parent / "first"
    assert adapter.load(root, first, app, runtime)["state"] == "cold"
    unit = first / "triton" / "hash"
    unit.mkdir(parents=True)
    (unit / "__grp__kernel.json").write_text(
        json.dumps({"child_paths": {"kernel.so": str(unit / "kernel.so")}})
    )
    (unit / "kernel.so").write_bytes(b"jit")
    (unit / "kernel.lock").touch()
    result = adapter.inspect_local(root, first, app, runtime, "101_A_1_0")
    assert result["triton"]["published"] == 2
    second = root.parent / "second"
    assert adapter.load(root, second, app, runtime)["state"] == "warm"
    assert (second / "triton/hash/kernel.so").read_bytes() == b"jit"
    assert not (second / "triton/hash/kernel.lock").exists()
    assert (
        "published" not in adapter.inspect_local(root, second, app, runtime, "102_B_2_0")["triton"]
    )
    quarantine = root / rel / "quarantine"
    quarantine.mkdir()
    (quarantine / hashlib.sha256(b"jit").hexdigest()).touch()
    assert adapter.load(root, root.parent / "third", app, runtime)["state"] == "cold"
    next((root / rel).glob("*.tar.zst")).write_bytes(b"invalid")
    assert adapter.load(root, root.parent / "fourth", app, runtime)["state"] == "cold"
    monkeypatch.setenv(env, "/custom/triton")
    assert not adapter.pools(runtime, root, first)
