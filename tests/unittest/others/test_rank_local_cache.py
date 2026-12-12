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

import errno
import importlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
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
    yield _load_pkg(tmp_path)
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
    for value in (None, "", "0", "false", "off"):
        if value is None:
            monkeypatch.delenv("TLLM_RANK_LOCAL_CACHE", raising=False)
        else:
            monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", value)
        boot._setup_rank_local_compile_cache()
        rlc.setup()
        assert "TRITON_CACHE_DIR" not in os.environ
        assert "TORCHINDUCTOR_CACHE_DIR" not in os.environ
        assert "TLLM_RANK_LOCAL_CACHE_DIR" not in os.environ
    assert not (tmp_path / "base").exists()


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
    assert not rlc.elf_complete(ph_good[:-1])  # truncated load segment payload
    ph_bad_entsize = bytearray(ph_good)
    struct.pack_into("<H", ph_bad_entsize, 54, 16)  # phentsize too small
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
    stats = rlc.seed(str(shared), str(local), min_age_s=60, now=now)
    assert stats == {"copied": 2, "present": 0, "young": 1, "incomplete": 4, "invalid": 6}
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


def test_publish_is_write_once(mods, tmp_path):
    rlc, _ = mods
    local, target = tmp_path / "local", tmp_path / "shared"
    _make_kernel_entry(local, "A", unreferenced={"extra.bin": b"unreferenced"})
    _make_kernel_entry(local, "B")
    inflight = _make_kernel_entry(local, "INFLIGHT")
    (inflight / "__grp__k.json").unlink()
    _make_future(_make_kernel_entry(local, "JUSTNOW"))
    target.mkdir()
    (target / "B").mkdir()
    (target / "B" / "marker").write_text("theirs")

    done = set()
    now = time.time() + LATER
    assert rlc.publish_pass(str(local), str(target), done, now=now) == 1
    assert (target / "B" / "marker").read_text() == "theirs"
    assert not (target / "A" / "extra.bin").exists()
    assert not (target / "INFLIGHT").exists() and not (target / "JUSTNOW").exists()
    assert {"A", "B"} <= done and not {"INFLIGHT", "JUSTNOW"} & done
    group = json.loads((target / "A" / "__grp__k.json").read_text())
    assert all(p.startswith(str(target / "A") + os.sep) for p in group["child_paths"].values())
    assert not [p for p in target.iterdir() if p.name.startswith(".")]
    assert rlc.publish_pass(str(local), str(target), done, now=now) == 0


def test_transient_rename_error_is_not_treated_as_installed(mods, monkeypatch, tmp_path):
    rlc, _ = mods
    local, target, seeded = tmp_path / "local", tmp_path / "shared", tmp_path / "seeded"
    seeded.mkdir()
    _make_kernel_entry(local, "A")
    real_rename = os.rename
    fail = [True]

    def flaky_rename(src, dst):
        if fail[0]:
            raise OSError(errno.EIO, "transient I/O error")
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", flaky_rename)
    now = time.time() + LATER

    # seed() must count I/O failure as invalid, not present.
    stats = rlc.seed(str(local), str(seeded), min_age_s=0, now=now)
    assert stats["invalid"] == 1 and stats["present"] == 0

    # publish_pass() must NOT mark A done on I/O failure, so the next pass succeeds.
    done = set()
    assert rlc.publish_pass(str(local), str(target), done, settle_s=0, now=now) == 0
    assert "A" not in done
    fail[0] = False
    assert rlc.publish_pass(str(local), str(target), done, settle_s=0, now=now) == 1
    assert "A" in done and (target / "A" / "__grp__k.json").is_file()


def test_default_base_is_uid_scoped_0700_and_rejects_symlink_or_world_writable(
    mods, monkeypatch, tmp_path
):
    rlc, _ = mods
    assert rlc.default_base_dir() == os.path.join("/tmp", f"trtllm_rank_cache_{os.getuid()}")

    # Symlinked base is refused.
    real_dir = tmp_path / "real"
    real_dir.mkdir(mode=0o700)
    link_base = tmp_path / "link_base"
    os.symlink(real_dir, link_base)
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", "1")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(link_base))
    rlc.setup()
    assert "TLLM_RANK_LOCAL_CACHE_DIR" not in os.environ

    # Group/world-writable base is refused.
    wide_base = tmp_path / "wide"
    wide_base.mkdir()
    os.chmod(wide_base, 0o777)
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(wide_base))
    rlc.setup()
    assert "TLLM_RANK_LOCAL_CACHE_DIR" not in os.environ

    # Fresh private base is created with 0700.
    priv_base = tmp_path / "priv"
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(priv_base))
    rlc.setup()
    assert stat.S_IMODE(os.lstat(priv_base).st_mode) == 0o700
    assert "TLLM_RANK_LOCAL_CACHE_DIR" in os.environ


def test_spawned_mpi_workers_get_distinct_dirs_and_preserve_shared_source(
    mods, monkeypatch, tmp_path
):
    rlc, boot = mods
    jit = tmp_path / "jit"
    _make_kernel_entry(jit / "triton", "WARM")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", "1")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(tmp_path / "base"))
    monkeypatch.setattr(rlc, "SEED_MIN_AGE_S", 0.0)
    monkeypatch.setenv("TRTLLM_CACHE_DIR", str(jit))
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    monkeypatch.setenv("SLURM_STEP_ID", "3")
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("SLURM_LOCALID", "1")

    # Parent setup
    boot._setup_rank_local_compile_cache()
    parent_root = tmp_path / "base" / "77.3" / "r0"
    assert os.environ["TRITON_CACHE_DIR"] == str(parent_root / "triton")
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(parent_root / "inductor")
    boot._setup_unified_cache()
    assert os.environ["TRITON_CACHE_DIR"] == str(parent_root / "triton")

    # Same-rank compiler subprocess keeps inherited private directories.
    rlc.setup()
    assert os.environ["TRITON_CACHE_DIR"] == str(parent_root / "triton")

    # Two spawned MPI workers inheriting parent env (and same SLURM_PROCID=0) get distinct dirs
    # and seed from the original shared Triton dir, not parent_root.
    forwarded = dict(os.environ)
    worker_dirs = []
    for rank in ("0", "1"):
        os.environ.clear()
        os.environ.update(forwarded)
        os.environ["PMIX_NAMESPACE"] = "mpi-spawn-9"
        os.environ["PMIX_RANK"] = rank
        os.environ["OMPI_COMM_WORLD_LOCAL_RANK"] = "1"  # avoid starting publisher thread
        rlc.setup()
        worker_dirs.append(os.environ["TRITON_CACHE_DIR"])
        assert (Path(os.environ["TRITON_CACHE_DIR"]) / "WARM" / "__grp__k.json").is_file()
        assert os.environ["TLLM_RANK_LOCAL_CACHE_SHARED_TRITON"] == str(jit / "triton")
    assert len(set(worker_dirs)) == 2
    assert str(parent_root / "triton") not in worker_dirs


def test_setup_seed_options_and_unwritable_base(mods, monkeypatch, tmp_path):
    rlc, _ = mods
    jit = tmp_path / "jit"
    _make_kernel_entry(jit / "triton", "WARM")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", "1")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(tmp_path / "base"))
    monkeypatch.setattr(rlc, "SEED_MIN_AGE_S", 0.0)
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_SEED", "0")
    monkeypatch.setenv("TRTLLM_CACHE_DIR", str(jit))
    rlc.setup()
    triton = Path(os.environ["TRITON_CACHE_DIR"])
    assert triton.parent.name == f"p{os.getpid()}" and triton.parent.parent.name == "nojob"
    assert list(triton.iterdir()) == []
    assert rlc._publisher_thread is None

    # Explicit seed dir
    for var in (
        "TLLM_RANK_LOCAL_CACHE_DIR",
        "TLLM_RANK_LOCAL_CACHE_IDENTITY",
        "TLLM_RANK_LOCAL_CACHE_SHARED_TRITON",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
    ):
        monkeypatch.delenv(var, raising=False)
    warm = tmp_path / "warm"
    _make_kernel_entry(warm, "ALT")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_SEED", str(warm))
    rlc.setup()
    assert (Path(os.environ["TRITON_CACHE_DIR"]) / "ALT" / "__grp__k.json").is_file()

    # Unwritable base falls back without setting private env vars
    for var in (
        "TLLM_RANK_LOCAL_CACHE_DIR",
        "TLLM_RANK_LOCAL_CACHE_IDENTITY",
        "TLLM_RANK_LOCAL_CACHE_SHARED_TRITON",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
    ):
        monkeypatch.delenv(var, raising=False)
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(blocker / "sub"))
    rlc.setup()
    assert "TRITON_CACHE_DIR" not in os.environ
    assert "TLLM_RANK_LOCAL_CACHE_DIR" not in os.environ


def test_publisher_thread(mods, monkeypatch, tmp_path):
    rlc, _ = mods
    jit = tmp_path / "jit"
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", "1")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_BASE", str(tmp_path / "base"))
    monkeypatch.setattr(rlc, "PUBLISH_EVERY_S", 0.2)
    monkeypatch.setattr(rlc, "PUBLISH_FOR_S", 0.6)
    monkeypatch.setenv("TRTLLM_CACHE_DIR", str(jit))
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("SLURM_LOCALID", "0")
    monkeypatch.setattr(rlc, "PUBLISH_SETTLE_S", 0.0)
    rlc.setup()
    _make_kernel_entry(os.environ["TRITON_CACHE_DIR"], "NEW")
    rlc._publisher_thread.join(timeout=10)
    assert not rlc._publisher_thread.is_alive()
    assert (jit / "triton" / "NEW" / "__grp__k.json").is_file()


@pytest.mark.parametrize(
    "value, on",
    [
        (None, False),
        ("", False),
        ("0", False),
        ("false", False),
        ("off", False),
        ("true", False),
        ("2", False),
        ("1", True),
        (" 1 ", True),
    ],
)
def test_switch_values(mods, value, on):
    rlc, _ = mods
    env = {} if value is None else {"TLLM_RANK_LOCAL_CACHE": value}
    assert rlc.enabled(env) is on


_RACE = r"""
import importlib, os, sys, time
sys.path.insert(0, sys.argv[1])
rlc = importlib.import_module("rlc_race_mod")
shared, local, go_file = sys.argv[2], sys.argv[3], sys.argv[4]
while not os.path.exists(go_file):
    time.sleep(0.005)
bad = 0
seeded_dir = local + ".seeded"
os.makedirs(seeded_dir, exist_ok=True)
for _ in range(3):
    rlc.publish_pass(local, shared, set(), settle_s=0)
    stats = rlc.seed(shared, seeded_dir, min_age_s=0)
    bad += stats["invalid"] + stats["incomplete"]
print(bad)
"""


def test_concurrent_publish_and_seed(tmp_path):
    """Four synchronized processes publish and seed the same keys: no torn entries and complete seeds."""
    mod_dir = tmp_path / "mod"
    mod_dir.mkdir()
    shutil.copy(_SRC / "_rank_local_cache.py", mod_dir / "rlc_race_mod.py")
    shared = tmp_path / "shared"
    shared.mkdir()
    go_file = tmp_path / "go"
    locals_dirs = []
    for w in range(4):
        local = tmp_path / f"local{w}"
        for k in range(25):
            _make_kernel_entry(local, f"K{k:02d}", extra={"pad.bin": os.urandom(4096)})
        locals_dirs.append(local)
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _RACE, str(mod_dir), str(shared), str(local), str(go_file)],
            stdout=subprocess.PIPE,
            text=True,
        )
        for local in locals_dirs
    ]
    go_file.write_text("go")
    outs = [p.communicate(timeout=120)[0].strip() for p in procs]
    assert [p.returncode for p in procs] == [0] * 4 and outs == ["0"] * 4
    expected_keys = [f"K{k:02d}" for k in range(25)]
    assert sorted(p.name for p in shared.iterdir()) == expected_keys
    for d in shared.iterdir():
        group = json.loads((d / "__grp__k.json").read_text())
        assert all(
            Path(p).parent == d and Path(p).stat().st_size > 0
            for p in group["child_paths"].values()
        )
    # Verify every worker's seeded directory received valid entries with rewritten local paths.
    rlc_mod = importlib.import_module("tensorrt_llm._rank_local_cache")
    for local in locals_dirs:
        seeded = Path(str(local) + ".seeded")
        stats = rlc_mod.seed(str(shared), str(seeded), min_age_s=0)
        assert stats["invalid"] == 0 and stats["incomplete"] == 0
        assert sorted(p.name for p in seeded.iterdir()) == expected_keys
        for d in seeded.iterdir():
            group = json.loads((d / "__grp__k.json").read_text())
            assert all(
                Path(p).parent == d and Path(p).stat().st_size > 0
                for p in group["child_paths"].values()
            )


def test_mpi_session_strips_parent_rank_local_cache_env(monkeypatch, tmp_path):
    """MpiPoolSession restores shared TRITON_CACHE_DIR and strips parent's private markers."""
    from unittest.mock import MagicMock

    from tensorrt_llm.executor import mpi_session

    parent_root = str(tmp_path / "base" / "77.3" / "r0")
    shared_triton = str(tmp_path / "shared" / "triton")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE", "1")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_DIR", parent_root)
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_IDENTITY", "77.3/r0")
    monkeypatch.setenv("TLLM_RANK_LOCAL_CACHE_SHARED_TRITON", shared_triton)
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
    assert "TLLM_RANK_LOCAL_CACHE_DIR" not in worker_env
    assert "TLLM_RANK_LOCAL_CACHE_IDENTITY" not in worker_env
    assert "TLLM_RANK_LOCAL_CACHE_SHARED_TRITON" not in worker_env
    assert worker_env["TRITON_CACHE_DIR"] == shared_triton
    assert "TORCHINDUCTOR_CACHE_DIR" not in worker_env
