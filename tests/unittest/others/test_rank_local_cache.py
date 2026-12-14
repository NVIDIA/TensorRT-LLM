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
"""CPU-only tests for tensorrt_llm/_rank_local_cache.py (TLLM_RANK_LOCAL_CACHE)."""

import builtins
import errno
import importlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_SRC = Path(__file__).resolve().parents[3] / "tensorrt_llm"

_ENV_VARS = (
    "TLLM_RANK_LOCAL_CACHE",
    "TLLM_RANK_LOCAL_CACHE_BASE",
    "TLLM_RANK_LOCAL_CACHE_SEED",
    "TLLM_RANK_LOCAL_CACHE_DIR",
    "TLLM_RANK_LOCAL_CACHE_IDENTITY",
    "TLLM_RANK_LOCAL_CACHE_SHARED_TRITON",
    "TLLM_RANK_LOCAL_CACHE_ORIG_TRITON",
    "TLLM_RANK_LOCAL_CACHE_ORIG_INDUCTOR",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "TRTLLM_CACHE_DIR",
    "PMIX_NAMESPACE",
    "PMIX_RANK",
    "OMPI_COMM_WORLD_RANK",
    "OMPI_COMM_WORLD_LOCAL_RANK",
    "PMI_RANK",
    "MPI_LOCALRANKID",
    "SLURM_PROCID",
    "SLURM_JOB_ID",
    "SLURM_JOBID",
    "SLURM_STEP_ID",
    "SLURM_STEPID",
    "SLURM_LOCALID",
)

LATER = 600.0
_DEFAULT_META = json.dumps(
    {"name": "k", "target": {"backend": "cuda", "arch": 100, "warp_size": 32}}
).encode()


def _load_pkg(tmp_path):
    """Load _bootstrap and _rank_local_cache in an isolated package without importing tensorrt_llm."""
    name = f"rlc_pkg_{os.getpid()}_{time.monotonic_ns()}"
    pkg = tmp_path / "pkgs" / name
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    shutil.copy(_SRC / "_rank_local_cache.py", pkg / "_rank_local_cache.py")
    shutil.copy(_SRC / "_bootstrap.py", pkg / "_bootstrap.py")
    sys.path.insert(0, str(pkg.parent))
    try:
        return (
            importlib.import_module(f"{name}._rank_local_cache"),
            importlib.import_module(f"{name}._bootstrap"),
        )
    finally:
        sys.path.remove(str(pkg.parent))


@pytest.fixture
def mods(tmp_path):
    saved = dict(os.environ)
    for var in _ENV_VARS:
        os.environ.pop(var, None)
    rlc, boot = _load_pkg(tmp_path)
    yield rlc, boot
    for fd in rlc._held_locks:
        try:
            os.close(fd)
        except OSError:
            pass
    rlc._held_locks.clear()
    os.environ.clear()
    os.environ.update(saved)


def _elf64(payload=b"\x90" * 64):
    """Minimal little-endian ELF64 object with one PROGBITS section."""
    data_off = 64
    shoff = data_off + len(payload)
    header = bytearray(64)
    header[:4] = b"\x7fELF"
    header[4], header[5], header[6] = 2, 1, 1
    struct.pack_into("<HHIQQQIHHHHHH", header, 16, 1, 190, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 2, 0)
    null_sh = bytes(64)
    sh = struct.pack("<IIQQQQIIQQ", 0, 1, 0, 0, data_off, len(payload), 0, 0, 1, 0)
    return bytes(header) + payload + null_sh + sh


def _elf64_phdr_only(payload=b"\x90" * 64):
    """Minimal sectionless ELF64 shared object with one PT_LOAD program header."""
    phoff = 64
    phentsize = 56
    data_off = phoff + phentsize
    header = bytearray(64)
    header[:4] = b"\x7fELF"
    header[4], header[5], header[6] = 2, 1, 1
    struct.pack_into(
        "<HHIQQQIHHHHHH", header, 16, 3, 62, 1, 0, phoff, 0, 0, 64, phentsize, 1, 0, 0, 0
    )
    ph = struct.pack("<IIQQQQQQ", 1, 5, data_off, 0, 0, len(payload), len(payload), 0x1000)
    return bytes(header) + ph + payload


def _make_kernel_entry(
    root,
    key,
    name="k",
    cubin=None,
    meta=None,
    extra=None,
    omit_from_group=(),
    unreferenced=None,
):
    d = Path(root) / key
    d.mkdir(parents=True)
    files = {
        f"{name}.ttir": b"ttir",
        f"{name}.ptx": b"ptx",
        f"{name}.json": _DEFAULT_META if meta is None else meta,
        f"{name}.cubin": _elf64() if cubin is None else cubin,
    }
    files.update(extra or {})
    for fname, data in files.items():
        (d / fname).write_bytes(data)
    for fname, data in (unreferenced or {}).items():
        (d / fname).write_bytes(data)
    group = {
        "child_paths": {
            fname: str(d / fname) for fname in files if fname not in set(omit_from_group)
        }
    }
    (d / f"__grp__{name}.json").write_text(json.dumps(group))
    return d


def _make_future(path, seconds=3600.0):
    t = time.time() + seconds
    for p in Path(path).iterdir():
        os.utime(p, (t, t))


def test_switch_off_changes_nothing(mods, monkeypatch, tmp_path):
    rlc, boot = mods
    monkeypatch.setenv("TRTLLM_CACHE_DIR", str(tmp_path / "jit"))
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(tmp_path / "base"))
    for value in (None, "", "0", "false", "off", "true", "2"):
        if value is None:
            monkeypatch.delenv("TLLM_RANK_LOCAL_CACHE", raising=False)
        else:
            monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", value)
        assert not rlc.enabled()
        boot._setup_rank_local_compile_cache()
        rlc.setup()
        assert "TRITON_CACHE_DIR" not in os.environ
        assert "TORCHINDUCTOR_CACHE_DIR" not in os.environ
        assert "TLLM_RANK_LOCAL_CACHE_DIR" not in os.environ
    assert not (tmp_path / "base").exists()
    assert rlc.enabled({"TLLM_RANK_LOCAL_CACHE": "1"})
    assert rlc.enabled({"TLLM_RANK_LOCAL_CACHE": " 1 "})


def test_bootstrap_runs_rank_local_before_unified_cache(mods, monkeypatch):
    _, boot = mods
    order = []
    monkeypatch.setattr(boot, "_setup_rank_local_compile_cache", lambda: order.append("rank_local"))
    monkeypatch.setattr(boot, "_setup_unified_cache", lambda: order.append("unified"))
    for noop in (
        "_set_numexpr_thread_default",
        "_keep_inductor_compile_pool_alive",
        "_setup_jit_share",
        "_add_trt_llm_dll_directory",
        "_preload_python_lib",
        "_setup_vendored_triton_kernels",
    ):
        monkeypatch.setattr(boot, noop, lambda: None)
    boot._prepare_environment()
    assert order == ["rank_local", "unified"]


def test_rank_identity(mods):
    rlc, _ = mods
    slurm_env = {
        "SLURM_PROCID": "13",
        "SLURM_JOB_ID": "1234",
        "SLURM_STEP_ID": "4",
        "SLURM_LOCALID": "1",
    }
    assert rlc.rank_identity(slurm_env) == ("1234.4", "r13", "1", "1234.4/r13")
    # MPI rank overrides SLURM_PROCID so multiple spawned workers inside one Slurm task separate.
    mpi_in_slurm = {
        **slurm_env,
        "PMIX_NAMESPACE": "pmix-spawn-42",
        "PMIX_RANK": "2",
        "OMPI_COMM_WORLD_LOCAL_RANK": "0",
    }
    assert rlc.rank_identity(mpi_in_slurm) == (
        "pmix-spawn-42",
        "r2",
        "0",
        "pmix-spawn-42/r2",
    )
    # Path-traversal PMIx namespaces are hashed into a safe token.
    ns, name, _, _ = rlc.rank_identity({"PMIX_NAMESPACE": "../escape", "PMIX_RANK": "0"})
    assert ns.startswith("ns_") and "/" not in ns and ".." not in ns and name == "r0"
    # OMPI and PMI fallback branches.
    assert rlc.rank_identity({"OMPI_COMM_WORLD_RANK": "3", "OMPI_COMM_WORLD_LOCAL_RANK": "1"}) == (
        "ompi",
        "r3",
        "1",
        "ompi/r3",
    )
    assert rlc.rank_identity({"PMI_RANK": "4", "MPI_LOCALRANKID": "0"}) == (
        "pmi",
        "r4",
        "0",
        "pmi/r4",
    )
    assert rlc.rank_identity({}) == ("nojob", f"p{os.getpid()}", "", "nojob")


def test_elf_complete(mods):
    rlc, _ = mods
    good = _elf64()
    assert rlc.elf_complete(good)
    for cut in (0, 10, 63, 64, 100, len(good) - 1):
        assert not rlc.elf_complete(good[:cut])
    assert not rlc.elf_complete(b"\x00" * len(good))
    bad = bytearray(good)
    struct.pack_into("<Q", bad, len(good) - 64 + 32, 10**6)
    assert not rlc.elf_complete(bytes(bad))

    # Sectionless ELF64 shared object with PT_LOAD segment bounds check.
    ph_good = _elf64_phdr_only()
    assert rlc.elf_complete(ph_good)
    assert not rlc.elf_complete(ph_good[:-1])
    ph_bad_entsize = bytearray(ph_good)
    struct.pack_into("<H", ph_bad_entsize, 54, 16)
    assert not rlc.elf_complete(bytes(ph_bad_entsize))


def test_seed_copies_only_good_entries(mods, tmp_path):
    rlc, _ = mods
    shared, local = tmp_path / "shared", tmp_path / "local"
    local.mkdir()
    good = _make_kernel_entry(shared, "GOOD", unreferenced={"stray.txt": b"ignore"})
    _make_kernel_entry(shared, "EMPTYJSON", meta=b"")
    _make_kernel_entry(shared, "BADJSON", meta=b'{"name": ')
    _make_kernel_entry(shared, "NESTEDJSON", meta=b"[" * 2000)
    _make_kernel_entry(shared, "SHORTCUBIN", cubin=_elf64()[:150])
    missing = _make_kernel_entry(shared, "MISSINGCHILD")
    (missing / "k.ptx").unlink()
    _make_kernel_entry(shared, "NOCUBIN_MANIFEST", omit_from_group=("k.cubin",))
    _make_kernel_entry(shared, "NOMETA_MANIFEST", omit_from_group=("k.json",))
    nogroup = _make_kernel_entry(shared, "NOGROUP")
    (nogroup / "__grp__k.json").unlink()
    sym_entry = _make_kernel_entry(shared, "SYMLINK_FILE")
    outside = tmp_path / "secret.txt"
    outside.write_text("do-not-copy")
    os.symlink(outside, sym_entry / "leak.txt")
    os.symlink(good, shared / "SYMLINK_DIR")
    (shared / "SOONLY").mkdir()
    (shared / "SOONLY" / "cuda_utils.cpython-312-aarch64-linux-gnu.so").write_bytes(_elf64())
    (shared / "tmp.pid_1_x").mkdir()
    (shared / ".trtllm.host.1.abc").mkdir()
    _make_future(_make_kernel_entry(shared, "YOUNG"))

    now = time.time() + LATER
    copied_keys = set()
    stats = rlc.seed(str(shared), str(local), min_age_s=60, now=now, copied_keys=copied_keys)
    assert stats == {"copied": 2, "present": 0, "young": 1, "incomplete": 4, "invalid": 6}
    assert copied_keys == {"GOOD", "SOONLY"}
    assert sorted(p.name for p in local.iterdir()) == ["GOOD", "SOONLY"]
    assert not (local / "GOOD" / "stray.txt").exists()
    group = json.loads((local / "GOOD" / "__grp__k.json").read_text())
    for fname, path in group["child_paths"].items():
        assert path == str(local / "GOOD" / fname)
        assert Path(path).read_bytes() == (good / fname).read_bytes()
    assert rlc.seed(str(shared), str(tmp_path / "other"), min_age_s=60)["copied"] == 0
    stats = rlc.seed(str(shared), str(local), min_age_s=60, now=now)
    assert stats["copied"] == 0 and stats["present"] == 2
    assert rlc.seed(str(tmp_path / "nope"), str(tmp_path))["missing"] == 1


def test_publish_is_write_once_and_repairs_stale_empty_dst(mods, tmp_path):
    rlc, _ = mods
    local, target = tmp_path / "local", tmp_path / "shared"
    _make_kernel_entry(local, "A", unreferenced={"extra.bin": b"unreferenced"})
    _make_kernel_entry(local, "B")
    _make_kernel_entry(local, "EMPTY_OLD")
    _make_kernel_entry(local, "EMPTY_YOUNG")
    inflight = _make_kernel_entry(local, "INFLIGHT")
    (inflight / "__grp__k.json").unlink()
    _make_future(_make_kernel_entry(local, "JUSTNOW"))
    target.mkdir()
    (target / "B").mkdir()
    (target / "B" / "marker").write_text("theirs")
    (target / "EMPTY_OLD").mkdir()
    (target / "EMPTY_YOUNG").mkdir()
    young_ts = time.time() + LATER - 5.0
    os.utime(target / "EMPTY_YOUNG", (young_ts, young_ts))

    done = set()
    now = time.time() + LATER
    assert rlc.publish_pass(str(local), str(target), done, now=now) == 2
    assert (target / "B" / "marker").read_text() == "theirs"
    assert (target / "EMPTY_OLD" / "__grp__k.json").is_file()
    assert list((target / "EMPTY_YOUNG").iterdir()) == []
    assert "EMPTY_YOUNG" not in done
    assert not (target / "A" / "extra.bin").exists()
    assert not (target / "INFLIGHT").exists() and not (target / "JUSTNOW").exists()
    assert {"A", "B", "EMPTY_OLD"} <= done and not {"INFLIGHT", "JUSTNOW", "EMPTY_YOUNG"} & done
    group = json.loads((target / "A" / "__grp__k.json").read_text())
    assert all(p.startswith(str(target / "A") + os.sep) for p in group["child_paths"].values())
    assert not [p for p in target.iterdir() if p.name.startswith(".")]
    assert rlc.publish_pass(str(local), str(target), done, now=now) == 0


def test_transient_and_fatal_publish_errors_and_stale_temp_cleanup(mods, monkeypatch, tmp_path):
    rlc, _ = mods
    local, target, seeded = tmp_path / "local", tmp_path / "shared", tmp_path / "seeded"
    seeded.mkdir()
    _make_kernel_entry(local, "A")
    real_rename = os.rename
    err = [OSError(errno.EIO, "transient I/O error")]

    def flaky_rename(src, dst):
        if err[0] is not None:
            raise err[0]
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", flaky_rename)
    now = time.time() + LATER

    # seed() counts I/O failure as invalid, not present.
    stats = rlc.seed(str(local), str(seeded), min_age_s=0, now=now)
    assert stats["invalid"] == 1 and stats["present"] == 0

    # Target-wide fatal errno (EROFS) propagates so publisher loop logs and backs off.
    err[0] = OSError(errno.EROFS, "read-only fs")
    with pytest.raises(OSError) as exc_info:
        rlc.publish_pass(str(local), str(target), set(), settle_s=0, now=now)
    assert exc_info.value.errno == errno.EROFS

    # Non-fatal per-key failure retries up to _MAX_PUBLISH_FAILURES, then gives up.
    err[0] = OSError(errno.EIO, "transient I/O error")
    done, failures = set(), {}
    for _ in range(2):
        assert (
            rlc.publish_pass(str(local), str(target), done, settle_s=0, now=now, failures=failures)
            == 0
        )
        assert "A" not in done
    # Succeeding before cap installs the entry.
    err[0] = None
    assert (
        rlc.publish_pass(str(local), str(target), done, settle_s=0, now=now, failures=failures) == 1
    )
    assert "A" in done and (target / "A" / "__grp__k.json").is_file()

    # Stale .trtllm.* temp dir older than STALE_TMP_AGE_S is cleaned up; fresh one stays.
    stale_tmp = target / ".trtllm.host.1.old"
    fresh_tmp = target / ".trtllm.host.1.new"
    stale_tmp.mkdir()
    fresh_tmp.mkdir()
    old_ts = now - rlc.STALE_TMP_AGE_S - 10.0
    os.utime(stale_tmp, (old_ts, old_ts))
    os.utime(fresh_tmp, (now, now))
    rlc._cleanup_stale_shared_temps(str(target), now)
    assert not stale_tmp.exists() and fresh_tmp.exists()


def test_default_base_is_uid_scoped_0700_and_rejects_untrusted_or_inherited_tree(
    mods, monkeypatch, tmp_path
):
    rlc, _ = mods
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert rlc.default_base_dir() == os.path.join("/tmp", f"trtllm_rank_cache_{os.getuid()}")
    stub_pubs = []
    monkeypatch.setattr(rlc, "_start_publisher", lambda *a, **k: stub_pubs.append((a, k)))

    # Symlinked base is refused.
    real_dir = tmp_path / "real"
    real_dir.mkdir(mode=0o700)
    link_base = tmp_path / "link_base"
    os.symlink(real_dir, link_base)
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", "1")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(link_base))
    rlc.setup()
    assert "TLLM_RANK_LOCAL_CACHE_DIR" not in os.environ

    # Compromised 0777 base with inherited markers (Ray remote node scenario) drops markers and
    # restores original shared TRITON_CACHE_DIR and TORCHINDUCTOR_CACHE_DIR.
    wide_base = tmp_path / "wide"
    wide_base.mkdir()
    inherited_root = wide_base / "nojob" / "p999"
    for sub in (inherited_root, inherited_root / "triton", inherited_root / "inductor"):
        sub.mkdir(parents=True, mode=0o700)
    (inherited_root / rlc._MARKER_FILE).write_text("")
    os.chmod(wide_base, 0o777)
    shared_triton = str(tmp_path / "shared_triton")
    orig_inductor = str(tmp_path / "orig_inductor")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(wide_base))
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_DIR", str(inherited_root))
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_IDENTITY", "nojob")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_SHARED_TRITON", shared_triton)
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_ORIG_TRITON", shared_triton)
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_ORIG_INDUCTOR", orig_inductor)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(inherited_root / "triton"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(inherited_root / "inductor"))
    rlc.setup()
    assert os.environ["TRITON_CACHE_DIR"] == shared_triton
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == orig_inductor
    for m in (
        "TLLM_RANK_LOCAL_CACHE_DIR",
        "TLLM_RANK_LOCAL_CACHE_IDENTITY",
        "TLLM_RANK_LOCAL_CACHE_SHARED_TRITON",
        "TLLM_RANK_LOCAL_CACHE_ORIG_TRITON",
        "TLLM_RANK_LOCAL_CACHE_ORIG_INDUCTOR",
    ):
        assert m not in os.environ

    # UID mismatch in _is_private_dir is refused.
    priv_base = tmp_path / "priv"
    priv_base.mkdir(mode=0o700)
    monkeypatch.setattr(os, "getuid", lambda: os.lstat(priv_base).st_uid + 1)
    assert not rlc._is_private_dir(str(priv_base))
    monkeypatch.undo()

    # Fresh private base is created with 0700 (masking setgid bits) and unranked owner publishes.
    fresh_base = tmp_path / "fresh"
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", "1")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(fresh_base))
    monkeypatch.setenv("TRTLLM_CACHE_DIR", str(tmp_path / "jit"))
    monkeypatch.setattr(rlc, "_start_publisher", lambda *a, **k: stub_pubs.append((a, k)))
    rlc.setup()
    assert (os.lstat(fresh_base).st_mode & 0o777) == 0o700
    assert "TLLM_RANK_LOCAL_CACHE_DIR" in os.environ
    assert len(stub_pubs) == 1


def test_noexec_base_is_refused(mods, monkeypatch, tmp_path):
    rlc, _ = mods
    base = tmp_path / "noexec_base"
    shared_triton = str(tmp_path / "shared_triton")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", "1")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(base))
    monkeypatch.setenv("TRITON_CACHE_DIR", shared_triton)
    real_statvfs = os.statvfs
    st_noexec = getattr(os, "ST_NOEXEC", 8)
    monkeypatch.setattr(rlc.os, "ST_NOEXEC", st_noexec, raising=False)
    monkeypatch.setattr(
        rlc.os,
        "statvfs",
        lambda path: type("_Vfs", (), {"f_flag": real_statvfs(path).f_flag | st_noexec})(),
    )
    rlc.setup()
    assert "TLLM_RANK_LOCAL_CACHE_DIR" not in os.environ
    assert os.environ["TRITON_CACHE_DIR"] == shared_triton


def test_spawned_mpi_workers_and_launcher_stripped_helpers(mods, monkeypatch, tmp_path):
    rlc, boot = mods
    jit = tmp_path / "jit"
    _make_kernel_entry(jit / "triton", "WARM")
    stub_pubs = []
    monkeypatch.setattr(rlc, "_start_publisher", lambda *a, **k: stub_pubs.append((a, k)))
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", "1")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(tmp_path / "base"))
    monkeypatch.setattr(rlc, "SEED_MIN_AGE_S", 0.0)
    monkeypatch.setenv("TRTLLM_CACHE_DIR", str(jit))
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    monkeypatch.setenv("SLURM_STEP_ID", "3")
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("SLURM_LOCALID", "1")

    # Parent setup (local_id=1 does not publish).
    boot._setup_rank_local_compile_cache()
    parent_root = tmp_path / "base" / "77.3" / "r0"
    assert os.environ["TRITON_CACHE_DIR"] == str(parent_root / "triton")
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(parent_root / "inductor")
    assert stub_pubs == []
    boot._setup_unified_cache()
    assert os.environ["TRITON_CACHE_DIR"] == str(parent_root / "triton")

    # Same-rank helper with SLURM_* stripped (BuildPool / serve frontend / disagg proxy) adopts
    # parent's private tree without re-copying or creating <base>/nojob.
    parent_env = dict(os.environ)
    for k in list(os.environ):
        if k.startswith("SLURM_"):
            os.environ.pop(k)
    procs_before = len(list((parent_root / rlc._PROCS_DIR).iterdir()))
    rlc.setup()
    assert os.environ["TRITON_CACHE_DIR"] == str(parent_root / "triton")
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(parent_root / "inductor")
    assert not (tmp_path / "base" / "nojob").exists()
    assert len(list((parent_root / rlc._PROCS_DIR).iterdir())) == procs_before + 1
    assert stub_pubs == []

    # Two spawned MPI workers inheriting parent env get distinct dirs and seed from shared source.
    worker_dirs = []
    for rank in ("0", "1"):
        os.environ.clear()
        os.environ.update(parent_env)
        os.environ["PMIX_NAMESPACE"] = "mpi-spawn-9"
        os.environ["PMIX_RANK"] = rank
        os.environ["OMPI_COMM_WORLD_LOCAL_RANK"] = rank
        rlc.setup()
        worker_dirs.append(os.environ["TRITON_CACHE_DIR"])
        assert (Path(os.environ["TRITON_CACHE_DIR"]) / "WARM" / "__grp__k.json").is_file()
        assert os.environ["TLLM_RANK_LOCAL_CACHE_SHARED_TRITON"] == str(jit / "triton")
    assert len(set(worker_dirs)) == 2
    assert str(parent_root / "triton") not in worker_dirs
    # Only local rank 0 started a publisher; local rank 1 did not.
    assert len(stub_pubs) == 1

    # Remote Ray worker: inherited root does not exist on this node -> drops markers and creates
    # its own checked local tree instead of skipping setup().
    os.environ.clear()
    os.environ.update(parent_env)
    fake_remote_root = tmp_path / "base" / "remote_missing" / "r0"
    os.environ["TLLM_RANK_LOCAL_CACHE_DIR"] = str(fake_remote_root)
    os.environ["TRITON_CACHE_DIR"] = str(fake_remote_root / "triton")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(fake_remote_root / "inductor")
    for k in list(os.environ):
        if k.startswith("SLURM_"):
            os.environ.pop(k)
    rlc.setup()
    assert Path(os.environ["TRITON_CACHE_DIR"]).is_dir()
    assert os.environ["TLLM_RANK_LOCAL_CACHE_DIR"] != str(fake_remote_root)


def test_prune_dead_trees_removes_exited_and_keeps_live_and_unmarked(mods, tmp_path):
    rlc, _ = mods
    base = tmp_path / "base"
    base.mkdir(mode=0o700)
    unmarked = base / "user_dir" / "keep"
    unmarked.mkdir(parents=True)
    (unmarked / "note.txt").write_text("keep")
    user_empty = base / "user_empty"
    user_empty.mkdir()

    ready = tmp_path / "ready"
    holder_code = (
        "import importlib, os, sys, time; "
        "sys.path.insert(0, sys.argv[1]); "
        "rlc = importlib.import_module(sys.argv[2]); "
        "rlc.setup(); "
        "tmp = sys.argv[3] + '.tmp'; "
        "open(tmp, 'w').write(os.environ['TLLM_RANK_LOCAL_CACHE_DIR']); "
        "os.rename(tmp, sys.argv[3]); "
        "time.sleep(60)"
    )
    pkg_parent = str(Path(rlc.__file__).resolve().parents[1])
    env = dict(os.environ)
    for var in _ENV_VARS:
        env.pop(var, None)
    env["TLLM_RANK_LOCAL_CACHE"] = "1"
    env["TLLM_RANK_LOCAL_CACHE_BASE"] = str(base)
    env["SLURM_JOB_ID"] = "55"
    env["SLURM_STEP_ID"] = "1"
    env["SLURM_PROCID"] = "0"
    env["SLURM_LOCALID"] = "1"

    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code, pkg_parent, rlc.__name__, str(ready)], env=env
    )
    try:
        deadline = time.monotonic() + 15.0
        while not ready.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.is_file()
        child_tree = Path(ready.read_text().strip())
        assert child_tree.is_dir()
        # While child holds its flock, pruning must keep child_tree and unmarked dir.
        assert rlc.prune_dead_trees(str(base)) == 0
        assert child_tree.is_dir() and (unmarked / "note.txt").is_file()
    finally:
        proc.kill()
        proc.wait(timeout=10)

    # Once child exits (even SIGKILL), kernel releases flock and prune removes its tree.
    assert rlc.prune_dead_trees(str(base)) == 1
    assert not child_tree.exists()
    assert not (base / "55.1").exists()
    assert (unmarked / "note.txt").is_file()
    assert user_empty.is_dir()


def test_setup_seed_options_invalid_seed_and_unwritable_base(mods, monkeypatch, tmp_path):
    rlc, _ = mods
    jit = tmp_path / "jit"
    _make_kernel_entry(jit / "triton", "WARM")
    stub_pubs = []
    monkeypatch.setattr(rlc, "_start_publisher", lambda *a, **k: stub_pubs.append((a, k)))
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", "1")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(tmp_path / "base"))
    monkeypatch.setattr(rlc, "SEED_MIN_AGE_S", 0.0)
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_SEED", "0")
    monkeypatch.setenv("TRTLLM_CACHE_DIR", str(jit))
    rlc.setup()
    triton = Path(os.environ["TRITON_CACHE_DIR"])
    assert triton.parent.name == f"p{os.getpid()}" and triton.parent.parent.name == "nojob"
    assert list(triton.iterdir()) == []
    # Unranked owner publishes when shared Triton dir is set.
    assert len(stub_pubs) == 1 and stub_pubs[-1][1]["initial_done"] == set()

    # Relative/keyword SEED value (e.g. "off") is rejected instead of treated as <cwd>/off.
    rlc.strip_inherited_env(os.environ)
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_SEED", "off")
    rlc.setup()
    assert list(Path(os.environ["TRITON_CACHE_DIR"]).iterdir()) == []

    # Explicit absolute seed dir copies ALT and marks it in initial_done so it is not republished.
    rlc.strip_inherited_env(os.environ)
    warm = tmp_path / "warm"
    _make_kernel_entry(warm, "ALT")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_SEED", str(warm))
    rlc.setup()
    assert (Path(os.environ["TRITON_CACHE_DIR"]) / "ALT" / "__grp__k.json").is_file()
    assert stub_pubs[-1][1]["initial_done"] == {"ALT"}

    # Unwritable base falls back without setting private env vars.
    rlc.strip_inherited_env(os.environ)
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(blocker / "sub"))
    rlc.setup()
    assert "TRITON_CACHE_DIR" not in os.environ
    assert "TLLM_RANK_LOCAL_CACHE_DIR" not in os.environ


def test_publisher_thread(mods, monkeypatch, tmp_path):
    rlc, _ = mods
    jit = tmp_path / "jit"
    base = tmp_path / "base"
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", "1")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(base))
    monkeypatch.setattr(rlc, "PUBLISH_EVERY_S", 0.1)
    monkeypatch.setattr(rlc, "PUBLISH_FOR_S", 0.4)
    monkeypatch.setattr(rlc, "PUBLISH_SETTLE_S", 0.0)
    monkeypatch.setenv("TRTLLM_CACHE_DIR", str(jit))
    monkeypatch.setenv("SLURM_JOB_ID", "88")
    monkeypatch.setenv("SLURM_STEP_ID", "1")
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("SLURM_LOCALID", "0")
    # Pre-populate NEW before setup() starts the publisher so timing is never racy.
    triton_dir = base / "88.1" / "r0" / "triton"
    _make_kernel_entry(triton_dir, "NEW")
    for p in (base, base / "88.1", base / "88.1" / "r0", triton_dir):
        os.chmod(p, 0o700)
    rlc.setup()
    rlc._publisher_thread.join(timeout=10)
    assert not rlc._publisher_thread.is_alive()
    assert (jit / "triton" / "NEW" / "__grp__k.json").is_file()


def test_install_entry_is_atomic_against_concurrent_seed(mods, monkeypatch, tmp_path):
    """A peer seed() interleaved before every write and rename never sees a torn or partial key."""
    rlc, _ = mods
    local, shared, peer = tmp_path / "local", tmp_path / "shared", tmp_path / "peer"
    shared.mkdir()
    peer.mkdir()
    _make_kernel_entry(local, "K0")

    shared_prefix = str(shared) + os.sep
    hook_calls = [0]
    in_hook = [False]
    observed = []
    real_open = builtins.open
    real_rename = os.rename
    real_replace = os.replace
    real_link = os.link

    def probe_peer():
        if in_hook[0]:
            return
        in_hook[0] = True
        try:
            hook_calls[0] += 1
            observed.append(rlc.seed(str(shared), str(peer), min_age_s=0))
        finally:
            in_hook[0] = False

    def hooked_open(path, mode="r", *args, **kwargs):
        if any(m in mode for m in ("w", "a", "x", "+")) and str(path).startswith(shared_prefix):
            probe_peer()
        return real_open(path, mode, *args, **kwargs)

    def _wrap_fs(fn):
        def wrapped(src, dst, *args, **kwargs):
            if str(dst).startswith(shared_prefix):
                probe_peer()
            return fn(src, dst, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(rlc, "open", hooked_open, raising=False)
    monkeypatch.setattr(rlc.os, "rename", _wrap_fs(real_rename))
    monkeypatch.setattr(rlc.os, "replace", _wrap_fs(real_replace))
    monkeypatch.setattr(rlc.os, "link", _wrap_fs(real_link))

    assert rlc.publish_pass(str(local), str(shared), set(), settle_s=0) == 1
    assert hook_calls[0] >= 5  # at least 4 child files + group manifest + rename
    assert all(s["copied"] == 0 and s["incomplete"] == 0 and s["invalid"] == 0 for s in observed), (
        observed
    )
    assert list(peer.iterdir()) == []

    # After publish_pass returns, a peer seed copies the complete entry cleanly.
    final = rlc.seed(str(shared), str(peer), min_age_s=0)
    assert final["copied"] == 1 and final["invalid"] == 0 and final["incomplete"] == 0


_RACE = r"""
import importlib, os, sys, time
sys.path.insert(0, sys.argv[1])
rlc = importlib.import_module("rlc_race_mod")
shared, local, go_file, done_dir, wid = sys.argv[2:7]
while not os.path.exists(go_file):
    time.sleep(0.005)
bad = 0
copied = 0
seeded_dir = local + ".seeded"
os.makedirs(seeded_dir, exist_ok=True)
for _ in range(3):
    rlc.publish_pass(local, shared, set(), settle_s=0)
    stats = rlc.seed(shared, seeded_dir, min_age_s=0)
    bad += stats["invalid"] + stats["incomplete"]
    copied += stats["copied"]
open(os.path.join(done_dir, wid), "w").close()
while len(os.listdir(done_dir)) < 4:
    time.sleep(0.005)
stats = rlc.seed(shared, seeded_dir, min_age_s=0)
bad += stats["invalid"] + stats["incomplete"]
copied += stats["copied"]
print(f"{bad} {copied}")
"""


def test_concurrent_publish_and_seed(tmp_path):
    """Four synchronized processes publish and seed the same 25 keys with zero errors and complete worker seeds."""
    mod_dir = tmp_path / "mod"
    mod_dir.mkdir()
    shutil.copy(_SRC / "_rank_local_cache.py", mod_dir / "rlc_race_mod.py")
    shared = tmp_path / "shared"
    shared.mkdir()
    done_dir = tmp_path / "done"
    done_dir.mkdir()
    go_file = tmp_path / "go"
    locals_dirs = []
    for w in range(4):
        local = tmp_path / f"local{w}"
        for k in range(25):
            _make_kernel_entry(local, f"K{k:02d}", extra={"pad.bin": os.urandom(4096)})
        locals_dirs.append(local)
    procs = []
    try:
        for w, local in enumerate(locals_dirs):
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        _RACE,
                        str(mod_dir),
                        str(shared),
                        str(local),
                        str(go_file),
                        str(done_dir),
                        str(w),
                    ],
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
        go_file.write_text("go")
        outs = [p.communicate(timeout=120)[0].strip() for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=10)
    assert [p.returncode for p in procs] == [0] * 4 and outs == ["0 25"] * 4
    expected_keys = [f"K{k:02d}" for k in range(25)]
    assert sorted(p.name for p in shared.iterdir()) == expected_keys
    for d in shared.iterdir():
        group = json.loads((d / "__grp__k.json").read_text())
        assert all(
            Path(p).parent == d and Path(p).stat().st_size > 0
            for p in group["child_paths"].values()
        )
    # Inspect each worker's .seeded directory as the worker itself left it.
    for local in locals_dirs:
        seeded = Path(str(local) + ".seeded")
        assert sorted(p.name for p in seeded.iterdir()) == expected_keys
        for d in seeded.iterdir():
            group = json.loads((d / "__grp__k.json").read_text())
            assert all(
                Path(p).parent == d and Path(p).stat().st_size > 0
                for p in group["child_paths"].values()
            )


def test_mpi_session_strips_parent_rank_local_cache_env(monkeypatch, tmp_path):
    """MpiPoolSession restores original TRITON/TORCHINDUCTOR env and strips parent markers."""
    from unittest.mock import MagicMock

    from tensorrt_llm.executor import mpi_session

    parent_root = str(tmp_path / "base" / "77.3" / "r0")
    shared_triton = str(tmp_path / "shared" / "triton")
    orig_inductor = str(tmp_path / "shared" / "inductor")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", "1")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_DIR", parent_root)
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_IDENTITY", "77.3/r0")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_SHARED_TRITON", shared_triton)
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_ORIG_TRITON", shared_triton)
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_ORIG_INDUCTOR", orig_inductor)
    monkeypatch.setenv("TRITON_CACHE_DIR", os.path.join(parent_root, "triton"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", os.path.join(parent_root, "inductor"))

    captured = {}

    def fake_executor(**kwargs):
        captured["env"] = kwargs["env"]
        return MagicMock()

    monkeypatch.setattr(mpi_session, "MPIPoolExecutor", fake_executor)
    session = mpi_session.MpiPoolSession(n_workers=2)
    session.mpi_pool = None
    worker_env = captured["env"]
    assert worker_env["TLLM_RANK_LOCAL_CACHE"] == "1"
    for marker in (
        "TLLM_RANK_LOCAL_CACHE_DIR",
        "TLLM_RANK_LOCAL_CACHE_IDENTITY",
        "TLLM_RANK_LOCAL_CACHE_SHARED_TRITON",
        "TLLM_RANK_LOCAL_CACHE_ORIG_TRITON",
        "TLLM_RANK_LOCAL_CACHE_ORIG_INDUCTOR",
    ):
        assert marker not in worker_env
    assert worker_env["TRITON_CACHE_DIR"] == shared_triton
    assert worker_env["TORCHINDUCTOR_CACHE_DIR"] == orig_inductor

    # Empty recorded original paths pop both cache env vars cleanly.
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_ORIG_TRITON", "")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_ORIG_INDUCTOR", "")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_SHARED_TRITON", "")
    session2 = mpi_session.MpiPoolSession(n_workers=2)
    session2.mpi_pool = None
    assert "TRITON_CACHE_DIR" not in captured["env"]
    assert "TORCHINDUCTOR_CACHE_DIR" not in captured["env"]
