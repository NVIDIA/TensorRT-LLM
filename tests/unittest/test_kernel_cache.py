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
"""The reusable kernel cache directory and the store that shares it (tensorrt_llm/kernel_cache.py).

The module is loaded from its file, as ``python3 -I`` runs it, without importing TensorRT-LLM.
"""

import ast
import base64
import errno
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sysconfig
import time
from pathlib import Path, PurePosixPath
from types import ModuleType

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE = REPO_ROOT / "tensorrt_llm" / "kernel_cache.py"
BOOTSTRAP = REPO_ROOT / "tensorrt_llm" / "_bootstrap.py"
SCOPE = "GB300-8_GPUs-2_Nodes-PyTorch-PerfSanity-Node2-GPU8-Post-Merge-1_of_4"
DIGESTS = {
    "include/trtllm_gen_kernels": "1111111111111111",
    "deep_gemm/include": "2222222222222222",
}
VERSIONS = {
    "architecture": "sm100",
    "gpu": "NVIDIA GB300",
    "driver": "580.1",
    "cuda": "13.1",
    "abi": "cpython-312-x86_64-linux-gnu",
    "torch": "2.10",
    "triton": "3.5",
    "flashinfer-python": "0.7.3",
    "apache-tvm-ffi": "0.1",
    "nvidia-cutlass-dsl": "4.3",
    "nvidia-cutlass-dsl-libs-base": "4.3",
}
MTIME_NS = 1_600_000_000_000_000_000
# A FlashInfer JIT build in a rank's workspace.
OP = ".cache/flashinfer/0.7.3/103a/cached_ops/op"
# The units of the files that _fill writes.
FILLED_UNITS = 9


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
def versions() -> dict[str, str]:
    """The versions of the node of a test, which the test may change."""
    return dict(VERSIONS)


@pytest.fixture
def kc(monkeypatch: pytest.MonkeyPatch, installed: dict, versions: dict):
    """The module on a node with fixed versions, header digests and installed files."""
    module = _module()
    monkeypatch.setattr(module, "node_versions", lambda: dict(versions))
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


def _load(
    kc: ModuleType, store: Path, dest: Path, timeout: float = 60.0, reserve_bytes: int = 0
) -> tuple[str, dict]:
    return kc.load_pool(store, dest, timeout, reserve_bytes)


def _publish(kc: ModuleType, store: Path, root: Path, name: str, **kwargs) -> bool:
    args = dict(scope=SCOPE, node=0, commit="abc", keep_days=10.0, max_bytes=1 << 30, timeout=60.0)
    args.update(kwargs)
    return kc.publish_units(store, name=name, source=root, **args)


def _publish_days_ago(
    kc: ModuleType, monkeypatch: pytest.MonkeyPatch, days: float, *args, **kwargs
) -> bool:
    """Publish as a job that stores ``days`` days before now does."""
    then = time.time() - days * 24 * 3600
    with monkeypatch.context() as patch:
        patch.setattr(kc.time, "time", lambda: then)
        return _publish(kc, *args, **kwargs)


def _prune_later(
    kc: ModuleType, monkeypatch: pytest.MonkeyPatch, store: Path, hours: float
) -> None:
    """Prune the store as ``prune`` does ``hours`` hours from now."""
    later = time.time() + hours * 3600
    with monkeypatch.context() as patch:
        patch.setattr(kc.time, "time", lambda: later)
        assert kc.main(["prune", "--store", str(store)]) == 0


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
        dirs["TRTLLM_AUTOTUNER_TIMING_CACHE_DIR"] / "ab" / "ab12.json": b'{"v":1,"tactics":{}}',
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


def _first_run(kc: ModuleType, store: Path, tmp_path: Path, name: str = "1-job") -> None:
    """A job that starts cold, writes the files of _fill and adds them to the pool."""
    run_dir = tmp_path / f"run-{name}"
    assert _load(kc, store, run_dir)[0] == "cold"
    _fill(kc, run_dir)
    assert _publish(kc, store, run_dir, name)


def _files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def _records(store: Path, name: str) -> list[Path]:
    """The records of the jobs of run ``name``, of every type."""
    return sorted((store / "layout-2").rglob(f"units/{name}-*.json"))


def _triton_record(store: Path, name: str) -> Path:
    return next(r for r in _records(store, name) if "/triton/" in str(r))


def _object(store: Path, data: bytes) -> Path:
    sha256 = hashlib.sha256(data).hexdigest()
    return next((store / "layout-2").rglob(f"objects/{sha256[:2]}/{sha256}"))


def _read_later(path: Path) -> None:
    """What the first read after a load does to a file's atime."""
    os.utime(path, ns=(path.stat().st_mtime_ns + 1, path.stat().st_mtime_ns))


def test_units_are_what_one_build_makes(kc: ModuleType):
    caches = {cache.subdir: cache for cache in kc.CACHES}

    def key(subdir: str, path: str) -> str:
        return kc.unit_key(caches[subdir], PurePosixPath(path))

    assert key("triton", "abc/kernel.cubin") == key("triton", "abc/__grp__kernel.json") == "abc/"
    assert key("deep_gemm", "cache/kernel.123/kernel.cubin") == "cache/kernel.123/"
    assert key("inductor", "triton/0/abc/kernel.cubin") == "triton/0/abc/"
    assert key("inductor", "fxgraph/ab/graph") == "fxgraph/ab/graph"
    # A FlashInfer module's build and generated sources, in the workspace whose paths they record.
    workspace = "rank-1/.cache/flashinfer/0.7.3/103a"
    assert key("flashinfer", f"{workspace}/cached_ops/op/op.so") == f"{workspace}/op/"
    assert key("flashinfer", f"{workspace}/generated/op/op.cu") == f"{workspace}/op/"
    assert key("flashinfer", f"{OP}/op.so") == ".cache/flashinfer/0.7.3/103a/op/"
    assert key("trtllm_cute_dsl", "ab/key.mlir") == "ab/key.mlir"
    assert key("cuda", "ab/123.bin") == "ab/123.bin"


def test_store_then_load_round_trip(
    kc: ModuleType, store: Path, tmp_path: Path, capfd: pytest.CaptureFixture
):
    run_dir = tmp_path / "run1"
    assert _load(kc, store, run_dir)[0] == "cold"
    assert _files(run_dir) == {kc.MARKER}
    dirs = _fill(kc, run_dir)
    # The CUDA driver's size count and eviction lock, and FlashInfer's log of its builds, describe
    # the node's cache only.
    for name in (".metadata", ".gclock"):
        (dirs["CUDA_CACHE_PATH"] / name).write_bytes(b"node")
    workspace = dirs["FLASHINFER_WORKSPACE_BASE"] / "rank-0" / ".cache/flashinfer/0.7.3/103a"
    (workspace / "flashinfer_jit.log").write_bytes(b"node")
    pool = ["--store", str(store)]
    store_args = ["store", *pool, "--dir", str(run_dir), "--scope", SCOPE, "--node-index", "1"]
    assert kc.main([*store_args, "--name", "3118-job"]) == 0

    dest = tmp_path / "run2"
    summary_path = tmp_path / "load.json"
    capfd.readouterr()
    assert kc.main(["load", *pool, "--dir", str(dest), "--summary", str(summary_path)]) == 0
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
        "autotuner_timings/ab/ab12.json",
    }
    summary = json.loads(summary_path.read_text())
    assert (summary["state"], summary["units"], summary["files"], summary["failed_units"]) == (
        "warm:3118-job",
        FILLED_UNITS,
        10,
        0,
    )
    loaded = dest / "triton" / "abc" / "kernel.cubin"
    assert loaded.read_bytes() == b"cubin"
    # Ninja compares modification times, and the libraries rewrite their entries.
    assert loaded.stat().st_mtime_ns == MTIME_NS
    assert os.access(loaded, os.W_OK)
    # One record per type of the node, named after the job.
    records = _records(store, "3118-job")
    assert [r.name for r in records] == [f"3118-job-{SCOPE}-node1.json"] * len(kc.CACHES)
    triton = json.loads(_triton_record(store, "3118-job").read_text())
    assert (triton["name"], triton["scope"], triton["node"]) == ("3118-job", SCOPE, 1)
    assert set(triton["units"]) == {"abc/"}
    key = json.loads((records[0].parent.parent / "KEY.json").read_text())
    assert key["cache"] in {cache.subdir for cache in kc.CACHES}
    # The ranks' identical builds are stored once.
    flashinfer = next(r for r in records if "/flashinfer/" in str(r))
    assert len(json.loads(flashinfer.read_text())["units"]) == 2
    objects = flashinfer.parent.parent / "objects"
    assert sorted(p.read_bytes() for p in objects.rglob("*") if p.is_file()) == [b"log", b"so"]


def test_store_adds_the_units_the_pool_lacks_and_load_takes_the_first_record_of_each(
    kc: ModuleType, store: Path, tmp_path: Path
):
    _first_run(kc, store, tmp_path)
    second = tmp_path / "second"
    assert _load(kc, store, second)[0] == "warm:1-job"
    triton = _dirs(kc, second)["TRITON_CACHE_DIR"]
    # The second job rebuilds a loaded kernel with other bytes and builds a new one.
    (triton / "abc" / "kernel.cubin").write_bytes(b"rebuilt")
    (triton / "def").mkdir()
    (triton / "def" / "kernel.cubin").write_bytes(b"new")
    assert _publish(kc, store, second, "2-job", scope="another stage")
    records = _records(store, "2-job")
    assert len(records) == 1
    assert set(json.loads(records[0].read_text())["units"]) == {"def/"}

    dest = tmp_path / "dest"
    state, summary = _load(kc, store, dest)
    assert (state, summary["units"]) == ("warm:2-job", FILLED_UNITS + 1)
    assert (dest / "triton" / "abc" / "kernel.cubin").read_bytes() == b"cubin"
    assert (dest / "triton" / "def" / "kernel.cubin").read_bytes() == b"new"
    # A job of the same name, scope and node adds nothing.
    (triton / "ghi").mkdir()
    (triton / "ghi" / "kernel.cubin").write_bytes(b"again")
    assert not _publish(kc, store, second, "2-job", scope="another stage")
    assert len(_records(store, "2-job")) == 1
    with pytest.raises(StopIteration):
        _object(store, b"again")


def test_store_keeps_the_record_of_the_job_that_stored_first(
    kc: ModuleType, store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    dirs = _fill(kc, run_dir)
    assert _publish(kc, store, run_dir, "1-job")
    first = {record: record.read_bytes() for record in _records(store, "1-job")}
    (dirs["TRITON_CACHE_DIR"] / "def").mkdir()
    (dirs["TRITON_CACHE_DIR"] / "def" / "kernel.cubin").write_bytes(b"new")
    # Another job of the same name, scope and node looked for its record before the first wrote it.
    record_name = f"1-job-{SCOPE}-node0.json"
    lexists = os.path.lexists
    messages = []
    with monkeypatch.context() as patch:
        patch.setattr(os.path, "lexists", lambda p: not str(p).endswith(record_name) and lexists(p))
        patch.setattr(kc, "log", messages.append)
        assert not _publish(kc, store, run_dir, "1-job")
    assert any("another job stored" in message for message in messages), messages
    assert {record: record.read_bytes() for record in _records(store, "1-job")} == first


def test_store_keeps_an_object_that_another_job_replaces_while_it_is_touched(
    kc: ModuleType, store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _first_run(kc, store, tmp_path)
    cubin = _object(store, b"cubin")
    inode = cubin.stat().st_ino
    # The job of another node built a new unit with the bytes of a stored file.
    second = tmp_path / "second"
    _load(kc, store, second)
    triton = _dirs(kc, second)["TRITON_CACHE_DIR"]
    (triton / "def").mkdir()
    (triton / "def" / "kernel.cubin").write_bytes(b"cubin")
    # On a shared file system, touching a file while another client replaces it fails as if the
    # file were gone.
    utime = os.utime

    def touch(path, *args, **kwargs):
        if Path(path) == cubin and not args and not kwargs:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT))
        return utime(path, *args, **kwargs)

    monkeypatch.setattr(os, "utime", touch)
    assert _publish(kc, store, second, "2-job", node=1)
    assert set(json.loads(_triton_record(store, "2-job").read_text())["units"]) == {"def/"}
    # The object is still the first job's file, and the second job's copy is gone.
    assert cubin.stat().st_ino == inode
    assert not list(cubin.parent.glob(".incoming-*"))


def test_store_puts_back_an_object_that_a_prune_removed_as_the_job_found_it(
    kc: ModuleType, store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _first_run(kc, store, tmp_path)
    cubin = _object(store, b"cubin")
    second = tmp_path / "second"
    _load(kc, store, second)
    triton = _dirs(kc, second)["TRITON_CACHE_DIR"]
    (triton / "def").mkdir()
    (triton / "def" / "kernel.cubin").write_bytes(b"cubin")
    utime = os.utime

    def touch(path, *args, **kwargs):
        utime(path, *args, **kwargs)
        if Path(path) == cubin and not args and not kwargs:
            # A prune that found the object old removes it right after this job touched it.
            cubin.unlink()

    monkeypatch.setattr(os, "utime", touch)
    assert _publish(kc, store, second, "2-job", node=1)
    assert set(json.loads(_triton_record(store, "2-job").read_text())["units"]) == {"def/"}
    assert cubin.read_bytes() == b"cubin"


def test_store_adds_nothing_over_the_size_limit(kc: ModuleType, store: Path, tmp_path: Path):
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    _fill(kc, run_dir)
    assert not _publish(kc, store, run_dir, "1-job", max_bytes=1)
    assert not (store / "layout-2").exists()


def test_store_keeps_the_units_that_jobs_added_or_read_in_the_last_days(
    kc: ModuleType, store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def run(
        name: str, kernels: dict[str, bytes], read: tuple[str, ...] = (), days_ago: float = 0.0
    ) -> None:
        run_dir = tmp_path / name
        _load(kc, store, run_dir)
        triton = _dirs(kc, run_dir)["TRITON_CACHE_DIR"]
        for kernel in read:
            _read_later(triton / kernel / "kernel.cubin")
        for kernel, data in kernels.items():
            (triton / kernel).mkdir(parents=True)
            (triton / kernel / "kernel.cubin").write_bytes(data)
        assert _publish_days_ago(kc, monkeypatch, days_ago, store, run_dir, name, keep_days=10)

    run("1-job", {"abc": b"abc", "old": b"old"}, days_ago=12)
    run("2-job", {"def": b"def"}, days_ago=5)
    # Objects that no record names go when they are a day old.
    day_ago = time.time() - 2 * 24 * 3600
    for data in (b"abc", b"old"):
        os.utime(_object(store, data), (day_ago, day_ago))
    # A job that only reads units adds no record, which loads read, but a list of the units, which
    # its prune takes into the index of when a job last added or read each unit.
    run("3-job", {}, read=("abc",))
    assert _records(store, "3-job") == []
    triton = _triton_record(store, "1-job").parents[1]
    assert not list((triton / "used").iterdir())
    last_used = json.loads((triton / "INDEX.json").read_text())["last_used"]
    now = time.time()
    assert last_used == {
        "abc/": pytest.approx(now, abs=60),
        "def/": pytest.approx(now - 5 * 24 * 3600, abs=60),
    }
    dest = tmp_path / "dest"
    assert _load(kc, store, dest)[0] == "warm:2-job"
    assert {p for p in _files(dest) if p.startswith("triton/")} == {
        "triton/abc/kernel.cubin",
        "triton/def/kernel.cubin",
    }
    assert set(json.loads(_records(store, "1-job")[0].read_text())["units"]) == {"abc/"}
    assert _object(store, b"abc").is_file()
    with pytest.raises(StopIteration):
        _object(store, b"old")


def test_one_store_at_most_every_hour_prunes_every_type_of_the_store(
    kc: ModuleType, versions: dict, store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pruned = []
    prune_pool = kc.prune_pool

    def counted(unit_type, keep_days: float) -> None:
        pruned.append(unit_type.path)
        prune_pool(unit_type, keep_days)

    monkeypatch.setattr(kc, "prune_pool", counted)
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    _fill(kc, run_dir)
    assert _publish(kc, store, run_dir, "1-job")
    assert len(pruned) == len(kc.CACHES)
    # The other jobs of the hour leave the pool alone.
    assert _publish(kc, store, run_dir, "2-job", node=1)
    assert len(pruned) == len(kc.CACHES)
    # A later job prunes the types of the versions that no node has any more too.
    versions["triton"] = "3.6"
    assert _publish_days_ago(kc, monkeypatch, -2 / 24, store, run_dir, "3-job")
    assert len(kc.store_unit_types(store)) > len(kc.CACHES)
    assert len(pruned) == len(kc.CACHES) + len(kc.store_unit_types(store))

    # Of the jobs that store at the same time, the first to take the hour's turn prunes; in the
    # next hour, none does, so that a prune ends before the next one starts.
    unit_type = kc.store_unit_types(store)[0]
    turns = []
    now = time.time()
    for hours in (4, 4, 5, 6):
        later = now + hours * 3600
        with monkeypatch.context() as patch:
            patch.setattr(kc.time, "time", lambda: later)
            turns.append(kc._prune_turn(unit_type, kc.PRUNE_INTERVAL))
    assert turns == [True, False, False, True]


@pytest.mark.parametrize("damage", ["missing", "invalid"])
def test_a_prune_without_an_index_keeps_every_unit_for_another_window(
    kc: ModuleType, store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
):
    then = time.time() - 12 * 24 * 3600
    with monkeypatch.context() as patch:
        patch.setattr(kc.time, "time", lambda: then)
        _first_run(kc, store, tmp_path)
    for index in list((store / "layout-2").rglob("INDEX.json")):
        index.unlink()
        if damage == "invalid":
            index.write_text('{"format": 1, "last_used": []}')
    assert kc.main(["prune", "--store", str(store)]) == 0
    assert len(_records(store, "1-job")) == len(kc.CACHES)
    # Unless a job reads them, the units go a window later.
    _prune_later(kc, monkeypatch, store, hours=11 * 24)
    assert _records(store, "1-job") == []


def test_store_refuses_a_store_others_can_write(kc: ModuleType, store: Path, tmp_path: Path):
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    _fill(kc, run_dir)
    store.chmod(0o777)
    with pytest.raises(kc.StoreError):
        _publish(kc, store, run_dir, "1-job")
    args = ["--store", str(store), "--dir", str(run_dir), "--name", "1-job"]
    assert kc.main(["store", *args]) == 1


def test_quarantine_keeps_loads_from_the_units_of_a_run(
    kc: ModuleType, store: Path, tmp_path: Path
):
    _first_run(kc, store, tmp_path)
    args = ["quarantine", "--store", str(store), "--name", "1-job", "--reason", "test"]
    assert kc.main(args) == 0
    assert _load(kc, store, tmp_path / "dest")[0] == "cold"
    # A later job adds the units again.
    _first_run(kc, store, tmp_path, "2-job")
    state, summary = _load(kc, store, tmp_path / "dest2")
    assert (state, summary["units"]) == ("warm:2-job", FILLED_UNITS)


def test_types_follow_the_versions_of_each_cache(
    kc: ModuleType, versions: dict, store: Path, tmp_path: Path
):
    _first_run(kc, store, tmp_path)
    # Triton's version keys the units of Triton, Inductor, and autotuner timings.
    versions["triton"] = "3.6"
    state, summary = _load(kc, store, tmp_path / "dest")
    assert (state, summary["units"]) == ("warm:1-job", FILLED_UNITS - 3)
    assert not {
        "triton/abc/kernel.cubin",
        "inductor/fxgraph/ab/graph",
        "autotuner_timings/ab/ab12.json",
    } & _files(tmp_path / "dest")
    versions["architecture"] = "sm103"
    assert _load(kc, store, tmp_path / "other")[0] == "cold"


def _damage_missing(obj: Path) -> None:
    obj.unlink()


def _damage_changed(obj: Path) -> None:
    obj.chmod(0o644)
    obj.write_bytes(b"JSON")


def _damage_symlink(obj: Path) -> None:
    obj.unlink()
    obj.symlink_to("/etc/hostname")


def _damage_writable(obj: Path) -> None:
    obj.chmod(0o666)


@pytest.mark.parametrize(
    "damage", [_damage_missing, _damage_changed, _damage_symlink, _damage_writable]
)
def test_load_leaves_out_a_unit_it_cannot_copy_whole(
    kc: ModuleType, store: Path, tmp_path: Path, damage
):
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    dirs = _fill(kc, run_dir)
    (dirs["TRITON_CACHE_DIR"] / "abc" / "kernel.json").write_bytes(b"json")
    assert _publish(kc, store, run_dir, "1-job")
    damage(_object(store, b"json"))
    dest = tmp_path / "dest"
    state, summary = _load(kc, store, dest)
    assert (state, summary["units"], summary["failed_units"]) == ("warm:1-job", FILLED_UNITS - 1, 1)
    # The files of the unit that were copied are removed with it, and so is its directory.
    assert not [p for p in _files(dest) if p.startswith("triton/")]
    assert not (dest / "triton" / "abc").exists()
    assert (dest / "triton").is_dir()
    assert "trtllm_cute_dsl/ab/key.mlir" in _files(dest)


def _rewrite(record: Path, data: dict) -> None:
    record.chmod(0o644)
    record.write_text(json.dumps(data))
    record.chmod(0o444)


def _tamper_other_unit(record: Path) -> None:
    data = json.loads(record.read_text())
    data["units"]["abc/"] = {"def/kernel.cubin": data["units"]["abc/"]["abc/kernel.cubin"]}
    _rewrite(record, data)


def _tamper_escape(record: Path) -> None:
    data = json.loads(record.read_text())
    data["units"]["abc/"] = {"../escape": data["units"]["abc/"]["abc/kernel.cubin"]}
    _rewrite(record, data)


def _tamper_name(record: Path) -> None:
    data = json.loads(record.read_text())
    data["name"] = "../1-job"
    _rewrite(record, data)


def _tamper_writable(record: Path) -> None:
    record.chmod(0o666)


@pytest.mark.parametrize(
    "tamper", [_tamper_other_unit, _tamper_escape, _tamper_name, _tamper_writable]
)
def test_load_skips_a_record_it_cannot_trust(kc: ModuleType, store: Path, tmp_path: Path, tamper):
    _first_run(kc, store, tmp_path)
    tamper(_triton_record(store, "1-job"))
    dest = tmp_path / "dest"
    state, summary = _load(kc, store, dest)
    assert (state, summary["units"]) == ("warm:1-job", FILLED_UNITS - 1)
    assert not [p for p in _files(dest) if p.startswith("triton/")]


@pytest.mark.parametrize("part", ["store", "type"])
def test_load_refuses_a_store_that_others_can_write(
    kc: ModuleType, store: Path, tmp_path: Path, part: str
):
    _first_run(kc, store, tmp_path)
    (store if part == "store" else _triton_record(store, "1-job").parents[1]).chmod(0o777)
    dest = tmp_path / "dest"
    assert _load(kc, store, dest)[0] == "cold"
    assert _files(dest) == {kc.MARKER}
    assert not list(tmp_path.glob("dest.partial-*"))


@pytest.mark.parametrize("timeout, reserve_bytes", [(0.0, 0), (60.0, 1 << 62)])
def test_load_that_cannot_finish_starts_cold(
    kc: ModuleType, store: Path, tmp_path: Path, timeout: float, reserve_bytes: int
):
    _first_run(kc, store, tmp_path)
    dest = tmp_path / "dest"
    assert _load(kc, store, dest, timeout, reserve_bytes)[0] == "cold"
    assert _files(dest) == {kc.MARKER}
    assert not list(tmp_path.glob("dest.partial-*"))


def test_load_leaves_a_foreign_directory_alone(kc: ModuleType, store: Path, tmp_path: Path):
    _first_run(kc, store, tmp_path)
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "data").write_text("not a cache")
    assert _load(kc, store, dest)[0] == "cold"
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
    assert _load(kc, store, run_dir)[0] == "cold"
    assert header.stat().st_mtime == _INSTALLED_AT
    _fill(kc, run_dir)
    assert _publish(kc, store, run_dir, "1-job")
    state, summary = _load(kc, store, tmp_path / "dest")
    assert (state, summary["settled_sources"], summary["changed_sources"]) == ("warm:1-job", 1, 1)
    assert header.stat().st_mtime == kc.SOURCE_MTIME
    # Python files keep the mtime that their bytecode caches record, and a changed file the one
    # that makes ninja rebuild from it.
    assert module.stat().st_mtime == changed.stat().st_mtime == _INSTALLED_AT


def test_the_type_keys_pin_the_sources_of_ninja_builds(kc: ModuleType):
    caches = [cache for cache in kc.CACHES if cache.ninja_sources]
    assert caches
    for cache in caches:
        assert set(cache.ninja_sources) <= set(cache.pool_key) & set(kc.VERSIONED_DISTRIBUTIONS)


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
    assert _publish(kc, store, run_dir, "1-job")
    # The next run's container installs the same file again, later than the build.
    reinstalled_at = (build / "op.so").stat().st_mtime + 100
    os.utime(header, (reinstalled_at, reinstalled_at))
    if not settle:
        installed.clear()
    assert _load(kc, store, run_dir)[0] == "warm:1-job"
    dry_run = subprocess.run(
        [ninja, "-C", str(build), "-n"], check=True, capture_output=True, text=True
    )
    assert ("no work to do" in dry_run.stdout) == settle


def test_node_versions_name_the_gpu_and_the_libraries(monkeypatch: pytest.MonkeyPatch):
    module = _module()
    monkeypatch.setattr(module, "_query_gpu", lambda *fields: ["10.3", "580.1", "NVIDIA GB300"])
    monkeypatch.setattr(module, "_cuda_version", lambda: "13.1.0")
    monkeypatch.setattr(module, "_distribution_versions", lambda: {"torch": "2.10"})
    assert module.node_versions() == {
        "architecture": "sm103",
        "gpu": "NVIDIA GB300",
        "driver": "580.1",
        "cuda": "13.1.0",
        "abi": sysconfig.get_config_var("SOABI"),
        "torch": "2.10",
    }
    for gpu in (
        None,
        ["10.3", "[N/A]", "NVIDIA GB300"],
        ["unknown", "580.1", "NVIDIA GB300"],
        ["10.3", "580.1", "[N/A]"],
        ["10.3", "580.1", ""],
    ):
        monkeypatch.setattr(module, "_query_gpu", lambda *fields, gpu=gpu: gpu)
        assert module.node_versions() is None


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
        "TRTLLM_AUTOTUNER_TIMING_CACHE_DIR": str(root / "autotuner_timings"),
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


def test_usage_tells_the_loaded_files_that_processes_read_from_new_ones(
    kc: ModuleType, store: Path, tmp_path: Path
):
    _first_run(kc, store, tmp_path)
    run_dir = tmp_path / "run"
    _load(kc, store, run_dir)
    triton = _dirs(kc, run_dir)["TRITON_CACHE_DIR"]
    _read_later(triton / "abc" / "kernel.cubin")
    (triton / "def").mkdir()
    (triton / "def" / "kernel.cubin").write_bytes(b"new")
    summary_path = tmp_path / "usage.json"
    assert kc.main(["usage", "--dir", str(run_dir), "--summary", str(summary_path)]) == 0
    report = json.loads(summary_path.read_text())
    assert report["atime"] in (True, False)
    rows = report["caches"]
    assert {k: rows["triton"][k] for k in ("loaded_units", "used_units", "new_units")} == {
        "loaded_units": 1,
        "used_units": 1,
        "new_units": 1,
    }
    assert (rows["triton"]["used_bytes"], rows["triton"]["new_bytes"]) == (5, 3)
    cute = rows["trtllm_cute_dsl"]
    assert (cute["loaded_files"], cute["used_files"], cute["new_files"]) == (1, 0, 0)


def test_newest_wins_cache_overwrites_updated_timings_and_tracks_unchanged_as_used(
    kc: ModuleType, store: Path, tmp_path: Path
):
    run1 = tmp_path / "run1"
    assert _load(kc, store, run1)[0] == "cold"
    timings1 = _dirs(kc, run1)["TRTLLM_AUTOTUNER_TIMING_CACHE_DIR"]
    for sub, payload in (("aa/u1.json", b'{"ms":1.0}'), ("bb/u2.json", b'{"ms":2.0}')):
        p = timings1 / sub
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(payload)
        os.utime(p, ns=(MTIME_NS, MTIME_NS))
    assert _publish(kc, store, run1, "1-job")

    # Run 2 loads warm, reads bb/u2.json without modifying it, and overwrites aa/u1.json with a
    # newer timing written after load_pool.
    run2 = tmp_path / "run2"
    assert _load(kc, store, run2)[0] == "warm:1-job"
    timings2 = _dirs(kc, run2)["TRTLLM_AUTOTUNER_TIMING_CACHE_DIR"]
    _read_later(timings2 / "bb" / "u2.json")
    (timings2 / "aa" / "u1.json").write_bytes(b'{"ms":0.5}')
    assert _publish(kc, store, run2, "2-job", node=1)

    rec2 = next(r for r in _records(store, "2-job") if "/autotuner_timings/" in str(r))
    data2 = json.loads(rec2.read_text())
    assert set(data2["units"]) == {"aa/u1.json"}
    assert json.loads((rec2.parents[1] / "used" / rec2.name).read_text())["used"] == ["bb/u2.json"]

    # Run 3 loads the overwritten timing for aa/u1.json and the preserved timing for bb/u2.json.
    run3 = tmp_path / "run3"
    assert _load(kc, store, run3)[0] == "warm:2-job"
    assert (run3 / "autotuner_timings" / "aa" / "u1.json").read_bytes() == b'{"ms":0.5}'
    assert (run3 / "autotuner_timings" / "bb" / "u2.json").read_bytes() == b'{"ms":2.0}'


def test_newest_wins_prune_drops_superseded_timing_records_and_objects(
    kc: ModuleType, store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def run(name: str, data: bytes, days_ago: float = 0.0) -> None:
        run_dir = tmp_path / name
        _load(kc, store, run_dir)
        timings = _dirs(kc, run_dir)["TRTLLM_AUTOTUNER_TIMING_CACHE_DIR"]
        p = timings / "aa" / "u1.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        assert _publish_days_ago(kc, monkeypatch, days_ago, store, run_dir, name, keep_days=10)

    run("1-job", b'{"ms":3.0}', days_ago=12)
    run("2-job", b'{"ms":2.0}', days_ago=5)
    day_ago = time.time() - 2 * 24 * 3600
    os.utime(_object(store, b'{"ms":3.0}'), (day_ago, day_ago))
    run("3-job", b'{"ms":1.0}')

    # 1-job stored more than 10 days ago and 3-job superseded its timings, so both its record and
    # old object go.
    assert _records(store, "1-job") == []
    with pytest.raises(StopIteration):
        _object(store, b'{"ms":3.0}')
    dest = tmp_path / "dest"
    assert _load(kc, store, dest)[0] == "warm:3-job"
    assert (dest / "autotuner_timings" / "aa" / "u1.json").read_bytes() == b'{"ms":1.0}'


def test_autotuner_timing_type_key_separates_gpu_models(
    kc: ModuleType, versions: dict, store: Path, tmp_path: Path
):
    _first_run(kc, store, tmp_path)
    # Different GPU SKU with the same architecture keeps JIT caches but isolates timings.
    versions["gpu"] = "NVIDIA B200"
    dest = tmp_path / "dest"
    state, summary = _load(kc, store, dest)
    assert (state, summary["units"]) == ("warm:1-job", FILLED_UNITS - 1)
    assert "autotuner_timings/ab/ab12.json" not in _files(dest)
    assert "triton/abc/kernel.cubin" in _files(dest)
