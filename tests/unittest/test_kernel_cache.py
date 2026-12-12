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
"""The reusable kernel cache directory and its snapshots (tensorrt_llm/kernel_cache.py).

The module is loaded from its file, as ``python3 -I`` runs it, without importing TensorRT-LLM.
"""

import ast
import base64
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE = REPO_ROOT / "tensorrt_llm" / "kernel_cache.py"
BOOTSTRAP = REPO_ROOT / "tensorrt_llm" / "_bootstrap.py"
SCOPE = "GB300-8_GPUs-2_Nodes-PyTorch-PerfSanity-Node2-GPU8-Post-Merge-1_of_4"
KEY = "sm103-cuda13.1-test"
DIGESTS = {
    "include/trtllm_gen_kernels": "1111111111111111",
    "deep_gemm/include": "2222222222222222",
}
MTIME_NS = 1_600_000_000_000_000_000
# A FlashInfer JIT build in a rank's workspace.
OP = ".cache/flashinfer/0.7.3/103a/cached_ops/op"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("kernel_cache_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def installed() -> dict[str, list[tuple[Path, str]]]:
    """The files of stand-in installed distributions with their RECORD hashes, by name."""
    return {}


@pytest.fixture
def kc(monkeypatch: pytest.MonkeyPatch, installed: dict):
    """The module on a node with a fixed version key, header digests and installed files."""
    module = _module()
    monkeypatch.setattr(module, "version_key", lambda: KEY)
    monkeypatch.setattr(module, "source_digests", lambda package_dir=None: dict(DIGESTS))
    monkeypatch.setattr(module, "_installed_files", lambda name: installed.get(name, []))
    # main() sets this umask; the tests call the functions directly.
    umask = os.umask(0o022)
    yield module
    os.umask(umask)


@pytest.fixture
def store(tmp_path: Path) -> Path:
    path = tmp_path / "store"
    path.mkdir(mode=0o755)
    return path


def _load(kc: ModuleType, store: Path, dest: Path, node: int = 0, timeout: float = 60.0) -> str:
    state, _ = kc.load_snapshot(store, SCOPE, node, dest, timeout, reserve_bytes=0)
    return state


def _dirs(kc: ModuleType, root: Path) -> dict[str, Path]:
    """Where the processes of a run keep each cache, by variable."""
    environ = {kc.KERNEL_CACHE_DIR_ENV: str(root)}
    return {name: Path(path) for name, path in kc.configure(environ).items()}


def _fill(kc: ModuleType, root: Path) -> dict[str, Path]:
    """Write the files that the processes of a run leave in the kernel cache directory ``root``."""
    dirs = _dirs(kc, root)
    workspaces = dirs["FLASHINFER_WORKSPACE_BASE"]
    files = {
        dirs["TRITON_CACHE_DIR"] / "abc" / "kernel.cubin": b"cubin",
        workspaces / "rank-0" / OP / "op.so": b"so",
        workspaces / "rank-0" / OP / ".ninja_log": b"log",
        workspaces / "rank-1" / OP / "op.so": b"so",
        dirs["TRTLLM_CUTE_DSL_CACHE_DIR"] / "ab" / "key.mlir": b"mlir",
        dirs["TORCHINDUCTOR_CACHE_DIR"] / "fxgraph" / "ab" / "graph": b"graph",
        dirs["CUDA_CACHE_PATH"] / "ComputeCache" / "0" / "entry": b"ptx",
        dirs["TRTLLM_GEN_JIT_CACHE_DIR"] / "fmha.cubin": b"fmha",
        dirs["DG_JIT_CACHE_DIR"] / "cache" / "kernel.cubin": b"gemm",
        # Left out: a module's kernels, locks and temporary files.
        dirs["TRTLLM_CUTE_DSL_CACHE_DIR"] / "kernels" / "mod" / "k.bin": b"kernels",
        workspaces / "rank-0" / ".lock": b"",
        dirs["TRITON_CACHE_DIR"] / "abc" / "kernel.cubin.lock": b"",
        dirs["TRITON_CACHE_DIR"] / "tmp.pid_1_2" / "partial.cubin": b"partial",
        dirs["TRTLLM_CUTE_DSL_CACHE_DIR"] / "ab" / ".tmp.123.456": b"partial",
        # Left out: the cache of headers that the installed package no longer has.
        dirs["TRTLLM_GEN_JIT_CACHE_DIR"].parent / "0123456789abcdef" / "old.cubin": b"old",
    }
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.utime(path, ns=(MTIME_NS, MTIME_NS))
    return dirs


def _store(kc: ModuleType, store: Path, root: Path, name: str, node: int = 0, **kwargs) -> bool:
    args = dict(restored=None, commit="abc", keep=20, max_bytes=1 << 30, timeout=60.0)
    args.update(kwargs)
    return kc.store_snapshot(store, SCOPE, node, name, root, **args)


def _snapshot_dir(store: Path, name: str, node: int = 0, key: str = KEY) -> Path:
    return store / "v1" / SCOPE / f"node-{node}" / key / name


def _files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def test_store_then_load_round_trip(
    kc: ModuleType, store: Path, tmp_path: Path, capfd: pytest.CaptureFixture
):
    run_dir = tmp_path / "run1"
    assert _load(kc, store, run_dir) == "cold"
    assert _files(run_dir) == {kc.MARKER}
    _fill(kc, run_dir)
    series = ["--store", str(store), "--scope", SCOPE]
    assert kc.main(["store", *series, "--dir", str(run_dir), "--name", "3118-job"]) == 0

    dest = tmp_path / "run2"
    summary_path = tmp_path / "load.json"
    capfd.readouterr()
    assert kc.main(["load", *series, "--dir", str(dest), "--summary", str(summary_path)]) == 0
    assert capfd.readouterr().out == "warm:3118-job\n"
    assert _files(dest) == {
        kc.MARKER,
        "triton/abc/kernel.cubin",
        f"flashinfer/rank-0/{OP}/op.so",
        f"flashinfer/rank-0/{OP}/.ninja_log",
        f"flashinfer/rank-1/{OP}/op.so",
        "trtllm_cute_dsl/ab/key.mlir",
        "inductor/fxgraph/ab/graph",
        "cuda/ComputeCache/0/entry",
        "trtllm_gen/1111111111111111/fmha.cubin",
        "deep_gemm/2222222222222222/cache/kernel.cubin",
    }
    summary = json.loads(summary_path.read_text())
    assert (summary["state"], summary["node"], summary["files"]) == ("warm:3118-job", 0, 9)
    loaded = dest / "triton" / "abc" / "kernel.cubin"
    assert loaded.read_bytes() == b"cubin"
    # Ninja compares modification times, and the libraries rewrite their entries.
    assert loaded.stat().st_mtime_ns == MTIME_NS
    assert os.access(loaded, os.W_OK)
    manifest = json.loads((_snapshot_dir(store, "3118-job") / "COMPLETE.json").read_text())
    assert (manifest["scope"], manifest["node"], manifest["generation"]) == (SCOPE, 0, 0)


def test_load_uses_the_newest_complete_snapshot_not_quarantined(
    kc: ModuleType, store: Path, tmp_path: Path
):
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    _fill(kc, run_dir)
    for name in ("1-job", "2-job", "3-job"):
        assert _store(kc, store, run_dir, name)
    kc.quarantine([kc.read_snapshot(_snapshot_dir(store, "3-job"), KEY)], "test")
    # Neither an unfinished store nor a snapshot without COMPLETE.json is used.
    (_snapshot_dir(store, ".incoming-4-job-host-1") / "tree").mkdir(parents=True)
    (_snapshot_dir(store, "5-job") / "tree").mkdir(parents=True)
    assert _load(kc, store, tmp_path / "dest") == "warm:2-job"


def test_each_node_index_has_a_series_and_falls_back_to_node_index_0(
    kc: ModuleType, store: Path, tmp_path: Path
):
    for node in (0, 1):
        run_dir = tmp_path / f"run-node{node}"
        _load(kc, store, run_dir, node=node)
        dirs = _fill(kc, run_dir)
        (dirs["TRITON_CACHE_DIR"] / "abc" / "kernel.cubin").write_bytes(f"node {node}".encode())
        assert _store(kc, store, run_dir, "1-job", node=node)
    for node, source in ((0, 0), (1, 1), (3, 0)):
        dest = tmp_path / f"dest-node{node}"
        state, summary = kc.load_snapshot(store, SCOPE, node, dest, 60.0, reserve_bytes=0)
        assert (state, summary["node"]) == ("warm:1-job", source)
        assert (dest / "triton" / "abc" / "kernel.cubin").read_bytes() == f"node {source}".encode()


def test_quarantine_covers_every_node_index(kc: ModuleType, store: Path, tmp_path: Path):
    for node in (0, 1):
        run_dir = tmp_path / f"run-node{node}"
        _load(kc, store, run_dir, node=node)
        _fill(kc, run_dir)
        for name in ("1-job", "2-job"):
            assert _store(kc, store, run_dir, name, node=node)
    args = ["quarantine", "--store", str(store), "--scope", SCOPE]
    assert kc.main([*args, "--name", "2-job", "--reason", "test"]) == 0
    assert [_load(kc, store, tmp_path / f"a{node}", node=node) for node in (0, 1)] == [
        "warm:1-job",
        "warm:1-job",
    ]
    assert kc.main([*args, "--all"]) == 0
    assert [_load(kc, store, tmp_path / f"b{node}", node=node) for node in (0, 1, 2)] == [
        "cold"
    ] * 3


def _tamper_symlink(snapshot: Path) -> None:
    target = snapshot / "tree" / "triton" / "abc" / "kernel.cubin"
    target.unlink()
    target.symlink_to("/etc/hostname")


def _tamper_content(snapshot: Path) -> None:
    target = snapshot / "tree" / "triton" / "abc" / "kernel.cubin"
    target.chmod(0o644)
    target.write_bytes(b"CUBIN")
    target.chmod(0o444)


def _tamper_manifest_path(snapshot: Path) -> None:
    complete = snapshot / "COMPLETE.json"
    manifest = json.loads(complete.read_text())
    manifest["files"]["../escape"] = manifest["files"].pop("triton/abc/kernel.cubin")
    complete.chmod(0o644)
    complete.write_text(json.dumps(manifest))
    complete.chmod(0o444)


def _tamper_writable(snapshot: Path) -> None:
    (snapshot / "tree" / "triton" / "abc" / "kernel.cubin").chmod(0o666)


def _tamper_series(snapshot: Path) -> None:
    snapshot.parents[1].chmod(0o777)


def _tamper_store(snapshot: Path) -> None:
    snapshot.parents[4].chmod(0o777)


@pytest.mark.parametrize(
    "tamper",
    [
        _tamper_symlink,
        _tamper_content,
        _tamper_manifest_path,
        _tamper_writable,
        _tamper_series,
        _tamper_store,
    ],
)
def test_load_refuses_a_snapshot_it_cannot_trust(
    kc: ModuleType, store: Path, tmp_path: Path, tamper
):
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    _fill(kc, run_dir)
    assert _store(kc, store, run_dir, "1-job")
    tamper(_snapshot_dir(store, "1-job"))
    dest = tmp_path / "dest"
    assert _load(kc, store, dest) == "cold"
    assert _files(dest) == {kc.MARKER}
    assert not list(tmp_path.glob("dest.partial-*"))


@pytest.mark.parametrize("timeout, reserve_bytes", [(0.0, 0), (60.0, 1 << 62)])
def test_load_that_cannot_finish_starts_cold(
    kc: ModuleType, store: Path, tmp_path: Path, timeout: float, reserve_bytes: int
):
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    _fill(kc, run_dir)
    assert _store(kc, store, run_dir, "1-job")
    dest = tmp_path / "dest"
    state, _ = kc.load_snapshot(store, SCOPE, 0, dest, timeout, reserve_bytes)
    assert state == "cold"
    assert _files(dest) == {kc.MARKER}
    assert not list(tmp_path.glob("dest.partial-*"))


def test_load_leaves_a_foreign_directory_alone(kc: ModuleType, store: Path, tmp_path: Path):
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "data").write_text("not a cache")
    assert _load(kc, store, dest) == "cold"
    assert _files(dest) == {"data"}


_INSTALLED_AT = 1_700_000_000


def _record_hash(data: bytes) -> str:
    """The hash that the RECORD of a wheel lists for a file holding ``data``."""
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def _installed_sources(tmp_path: Path, installed: dict) -> tuple[Path, Path, Path]:
    """Files that a stand-in flashinfer-python installed at ``_INSTALLED_AT``.

    Returns a header, a Python module and a header that was changed after the install.
    """
    package = tmp_path / "site" / "flashinfer"
    header = package / "data" / "include" / "vec_dtypes.cuh"
    module = package / "sampling.py"
    changed = package / "data" / "include" / "patched.cuh"
    for path in (header, module, changed):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// v1\n")
    installed["flashinfer-python"] = [
        (path, _record_hash(b"// v1\n")) for path in (header, module, changed)
    ]
    changed.write_text("// v2\n")
    for path in (header, module, changed):
        os.utime(path, (_INSTALLED_AT, _INSTALLED_AT))
    return header, module, changed


def test_warm_load_settles_the_sources_of_ninja_builds(
    kc: ModuleType, store: Path, tmp_path: Path, installed: dict
):
    # As the RECORD of a wheel lists an empty file.
    assert _record_hash(b"") == "sha256=47DEQpj8HBSa-_TImW-5JCeuQeRkm5NMpJWZG3hSuFU"
    header, module, changed = _installed_sources(tmp_path, installed)
    run_dir = tmp_path / "run"
    assert _load(kc, store, run_dir) == "cold"
    assert header.stat().st_mtime == _INSTALLED_AT
    _fill(kc, run_dir)
    assert _store(kc, store, run_dir, "1-job")
    state, summary = kc.load_snapshot(store, SCOPE, 0, tmp_path / "dest", 60.0, reserve_bytes=0)
    assert (state, summary["settled_sources"], summary["changed_sources"]) == ("warm:1-job", 1, 1)
    assert header.stat().st_mtime == kc.SOURCE_MTIME
    # Python files keep the mtime that their bytecode caches record, and a changed file the one
    # that makes ninja rebuild from it.
    assert module.stat().st_mtime == changed.stat().st_mtime == _INSTALLED_AT


def test_the_version_key_pins_the_sources_of_ninja_builds(kc: ModuleType):
    sources = {name for cache in kc.CACHES for name in cache.ninja_sources}
    assert sources and sources <= set(kc.VERSIONED_DISTRIBUTIONS)


@pytest.mark.parametrize("settle", [True, False])
def test_ninja_keeps_a_loaded_build_of_reinstalled_sources(
    kc: ModuleType, store: Path, tmp_path: Path, installed: dict, settle: bool
):
    ninja = shutil.which("ninja")
    if ninja is None:
        pytest.skip("ninja is not installed")
    header, _, _ = _installed_sources(tmp_path, installed)
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    build = _dirs(kc, run_dir)["FLASHINFER_WORKSPACE_BASE"] / "rank-0" / OP
    build.mkdir(parents=True)
    (build / "build.ninja").write_text(
        f"rule cp\n  command = cp $in $out\nbuild {build}/op.so: cp {header}\n"
    )
    subprocess.run([ninja, "-C", str(build)], check=True, capture_output=True)
    assert _store(kc, store, run_dir, "1-job")
    # The next run's container installs the same file again, later than the build.
    reinstalled_at = (build / "op.so").stat().st_mtime + 100
    os.utime(header, (reinstalled_at, reinstalled_at))
    if not settle:
        installed.clear()
    assert _load(kc, store, run_dir) == "warm:1-job"
    dry_run = subprocess.run(
        [ninja, "-C", str(build), "-n"], check=True, capture_output=True, text=True
    )
    assert ("no work to do" in dry_run.stdout) == settle


def test_store_links_unchanged_files_and_keeps_the_first_of_a_name(
    kc: ModuleType, store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    dirs = _fill(kc, run_dir)
    assert _store(kc, store, run_dir, "1-job")
    first_complete = (_snapshot_dir(store, "1-job") / "COMPLETE.json").read_bytes()
    assert not _store(kc, store, run_dir, "1-job")
    # Another job listed the snapshots before the first one renamed its own into place.
    messages = []
    with monkeypatch.context() as patch:
        patch.setattr(kc, "list_snapshots", lambda key_dir, key: [])
        patch.setattr(kc, "log", messages.append)
        assert not _store(kc, store, run_dir, "1-job")
    assert any("another job stored" in message for message in messages), messages
    assert [p.name for p in _snapshot_dir(store, "1-job").parent.iterdir()] == ["1-job"]
    assert (_snapshot_dir(store, "1-job") / "COMPLETE.json").read_bytes() == first_complete
    # The ranks' identical builds are stored once.
    tree = _snapshot_dir(store, "1-job") / "tree" / "flashinfer"
    ranks = [(tree / rank / OP / "op.so").stat().st_ino for rank in ("rank-0", "rank-1")]
    assert ranks[0] == ranks[1]
    first = json.loads(first_complete)
    assert first["new_bytes"] == first["total_bytes"] - len(b"so")
    (dirs["TRITON_CACHE_DIR"] / "new").mkdir()
    (dirs["TRITON_CACHE_DIR"] / "new" / "kernel.cubin").write_bytes(b"new")
    assert _store(kc, store, run_dir, "2-job", restored="1-job")
    first_tree, second_tree = (
        _snapshot_dir(store, name) / "tree" / "triton" for name in ("1-job", "2-job")
    )
    assert (first_tree / "abc" / "kernel.cubin").stat().st_ino == (
        second_tree / "abc" / "kernel.cubin"
    ).stat().st_ino
    manifest = json.loads((_snapshot_dir(store, "2-job") / "COMPLETE.json").read_text())
    assert (manifest["restored_from"], manifest["generation"], manifest["new_bytes"]) == (
        "1-job",
        1,
        len(b"new"),
    )


def test_store_over_the_size_limit_quarantines_the_series_of_its_node(
    kc: ModuleType, store: Path, tmp_path: Path
):
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    _fill(kc, run_dir)
    for node in (0, 1):
        assert _store(kc, store, run_dir, "1-job", node=node)
    assert not _store(kc, store, run_dir, "2-job", max_bytes=4)
    assert not _snapshot_dir(store, "2-job").exists()
    assert _load(kc, store, tmp_path / "dest-node0") == "cold"
    assert _load(kc, store, tmp_path / "dest-node1", node=1) == "warm:1-job"


def test_store_keeps_the_newest_snapshots_of_its_node_index(
    kc: ModuleType, store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    _fill(kc, run_dir)
    assert _store(kc, store, run_dir, "1-job", node=1)
    for build in range(1, 5):
        assert _store(kc, store, run_dir, f"{build}-job", keep=2)
    key_dir = _snapshot_dir(store, "any").parent
    assert sorted(p.name for p in key_dir.iterdir()) == ["3-job", "4-job"]
    # After a dependency upgrade, the snapshots of the old versions count too.
    monkeypatch.setattr(kc, "version_key", lambda: "sm103-cuda13.1-upgraded")
    assert _store(kc, store, run_dir, "5-job", keep=2)
    assert sorted(p.name for p in key_dir.iterdir()) == ["4-job"]
    assert _store(kc, store, run_dir, "6-job", keep=2)
    assert not any(key_dir.iterdir())
    upgraded = _snapshot_dir(store, "any", key="sm103-cuda13.1-upgraded").parent
    assert sorted(p.name for p in upgraded.iterdir()) == ["5-job", "6-job"]
    # Another node index keeps its own.
    assert [p.name for p in _snapshot_dir(store, "any", node=1).parent.iterdir()] == ["1-job"]


def test_store_refuses_a_store_others_can_write(kc: ModuleType, store: Path, tmp_path: Path):
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    store.chmod(0o777)
    with pytest.raises(kc.SnapshotError):
        _store(kc, store, run_dir, "1-job")
    args = ["--store", str(store), "--scope", SCOPE, "--dir", str(run_dir), "--name", "1-job"]
    assert kc.main(["store", *args]) == 1


def test_version_key_names_the_libraries(monkeypatch: pytest.MonkeyPatch):
    module = _module()
    monkeypatch.setattr(module, "_gpu_architecture", lambda: "sm103")
    monkeypatch.setattr(module, "_cuda_version", lambda: "13.1.0")
    monkeypatch.setattr(module, "_distribution_versions", lambda: {"torch": "2.10"})
    key = module.version_key()
    assert key.startswith("sm103-cuda13.1.0-")
    monkeypatch.setattr(module, "_distribution_versions", lambda: {"torch": "2.11"})
    assert module.version_key() not in (None, key)
    monkeypatch.setattr(module, "_gpu_architecture", lambda: None)
    assert module.version_key() is None


def test_configure_points_the_caches_that_are_not_set_into_the_directory(
    kc: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("HOME", str(tmp_path))
    environ = {kc.KERNEL_CACHE_DIR_ENV: "~/kernels", "TRITON_CACHE_DIR": "/mine"}
    changed = kc.configure(environ)
    root = tmp_path / "kernels"
    assert changed == {
        "TRTLLM_CUTE_DSL_CACHE_DIR": str(root / "trtllm_cute_dsl"),
        "TORCHINDUCTOR_CACHE_DIR": str(root / "inductor"),
        "FLASHINFER_WORKSPACE_BASE": str(root / "flashinfer"),
        "CUDA_CACHE_PATH": str(root / "cuda"),
        "TRTLLM_GEN_JIT_CACHE_DIR": str(root / "trtllm_gen" / "1111111111111111"),
        "DG_JIT_CACHE_DIR": str(root / "deep_gemm" / "2222222222222222"),
    }
    assert environ == {kc.KERNEL_CACHE_DIR_ENV: "~/kernels", "TRITON_CACHE_DIR": "/mine", **changed}
    assert kc.flashinfer_workspace_root(environ) == changed["FLASHINFER_WORKSPACE_BASE"]
    # Without the header digests of an installed wheel, those caches are not kept.
    monkeypatch.setattr(kc, "source_digests", lambda package_dir=None: {})
    assert set(kc.configure({kc.KERNEL_CACHE_DIR_ENV: str(root)})) == {
        cache.env for cache in kc.CACHES if not cache.source_tree
    }
    assert kc.configure({}) == {}
    assert kc.flashinfer_workspace_root({}) is None


def _install_wheel(site: Path, files: dict[str, bytes]) -> Path:
    """Install the files of a stand-in tensorrt_llm wheel with its RECORD in ``site``."""
    rows = []
    for name, data in files.items():
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        rows.append(f"{name},{_record_hash(data)},{len(data)}")
    info = site / "tensorrt_llm-1.0.dist-info"
    info.mkdir()
    rows.append(f"{info.name}/RECORD,,")
    (info / "RECORD").write_text("\n".join(rows) + "\n")
    return site


def _digests(
    module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    site: Path,
    package_dir: Path | None = None,
) -> dict[str, str]:
    """The source digests of ``module`` with the wheel in ``site`` as the installed one."""

    def distribution(name: str) -> importlib.metadata.Distribution:
        if name != "tensorrt_llm":
            raise importlib.metadata.PackageNotFoundError(name)
        return importlib.metadata.PathDistribution(site / "tensorrt_llm-1.0.dist-info")

    monkeypatch.setattr(importlib.metadata, "distribution", distribution)
    return module.source_digests(package_dir or site / "tensorrt_llm")


def test_source_digests_name_the_recorded_headers_of_the_wheel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    module = _module()
    header = "tensorrt_llm/include/trtllm_gen_kernels/fmha.h"
    files = {
        header: b"// v1\n",
        "tensorrt_llm/deep_gemm/include/deep_gemm/gemm.cuh": b"// v1\n",
        "tensorrt_llm/kernel_cache.py": b"",
    }
    site = _install_wheel(tmp_path / "a", files)
    base = _digests(module, monkeypatch, site)
    assert set(base) == {"include/trtllm_gen_kernels", "deep_gemm/include"}
    assert (site / header, _record_hash(b"// v1\n")) in module._installed_files("tensorrt_llm")
    # pip writes the bytecode caches at install time.
    pyc = "tensorrt_llm/include/trtllm_gen_kernels/__pycache__/gen.cpython-312.pyc"
    with_bytecode = _install_wheel(tmp_path / "b", {**files, pyc: b"pyc"})
    assert _digests(module, monkeypatch, with_bytecode) == base
    edited = _install_wheel(tmp_path / "c", {**files, header: b"// v2\n"})
    changed = _digests(module, monkeypatch, edited)
    assert changed["include/trtllm_gen_kernels"] != base["include/trtllm_gen_kernels"]
    assert changed["deep_gemm/include"] == base["deep_gemm/include"]
    # Neither another tensorrt_llm than the installed one, such as a source tree, nor a wheel
    # without a RECORD has digests.
    assert _digests(module, monkeypatch, site, package_dir=tmp_path / "src" / "tensorrt_llm") == {}
    (site / "tensorrt_llm-1.0.dist-info" / "RECORD").unlink()
    assert _digests(module, monkeypatch, site) == {}


def _assigned_names(path: Path, name: str) -> tuple[str, ...]:
    """The strings of the tuple that the module at ``path`` assigns to ``name``.

    The items are string literals or names of module-level string constants. Reads the module
    without importing it.
    """
    constants = {}
    values = None
    for node in ast.parse(path.read_text()).body:
        if not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)):
            continue
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            constants[node.targets[0].id] = node.value.value
        elif node.targets[0].id == name:
            values = node.value.elts
    assert values is not None, f"{path} assigns no {name}"
    return tuple(v.value if isinstance(v, ast.Constant) else constants[v.id] for v in values)


def test_every_cache_of_trtllm_cache_dir_is_kept_or_left_out_on_purpose(kc: ModuleType):
    kept = {cache.env for cache in kc.CACHES}
    assert not kept & set(kc.NOT_KEPT)
    assert set(_assigned_names(BOOTSTRAP, "_UNIFIED_CACHE_ENV_VARS")) <= kept | set(kc.NOT_KEPT)
