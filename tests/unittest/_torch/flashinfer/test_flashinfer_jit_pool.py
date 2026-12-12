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
"""Tests for sharing compiled FlashInfer NVCC JIT modules across isolated MPI ranks."""

import json
import os
import subprocess
import sys
import threading
import types
from contextlib import contextmanager
from pathlib import Path

import pytest

from tensorrt_llm._torch import flashinfer_jit_pool as pool

pytestmark = pytest.mark.cpu_only

_FI_VER = "0.7.3"
_ARCH = "90a"


@contextmanager
def _noop_lock(lock_path: Path, thread_local: bool = False):
    del lock_path, thread_local
    yield


class _FakeJitCore:
    """Minimal stand-in for flashinfer.jit.core for one isolated rank."""

    def __init__(self, workspace: Path, builds: list[tuple[int, str]], rank: int):
        self.workspace = workspace
        self.jit_dir = workspace / ".cache" / "flashinfer" / _FI_VER / _ARCH / "cached_ops"
        self.builds = builds
        self.rank = rank
        self.FileLock = _noop_lock
        self.load_error_paths: set[Path] = set()

        fake_core = self

        class FakeJitSpecNvcc:
            def __init__(
                self,
                name: str,
                sources: list[Path],
                extra_headers: list[Path] | None = None,
                embedded_cubin_factory=None,
                extra_rule: str = "",
                so_payload: bytes | None = None,
            ):
                self.name = name
                self.sources = sources
                self.extra_headers = extra_headers or []
                self.embedded_cubin_factory = embedded_cubin_factory
                self.extra_rule = extra_rule
                self.so_payload = so_payload or f"so:{name}".encode()
                self.build_dir = fake_core.jit_dir / name
                self.ninja_path = self.build_dir / "build.ninja"
                self.jit_library_path = self.build_dir / f"{name}.so"
                self.lock_path = fake_core.jit_dir / "tmp" / f"{name}.lock"
                self.aot_path = fake_core.workspace / "nonexistent_aot" / f"{name}.so"

            def try_load(self):
                return None

            def write_ninja(self) -> None:
                self.build_dir.mkdir(parents=True, exist_ok=True)
                obj = self.build_dir / f"src_{self.name}.cuda.o"
                lines = [
                    "ninja_required_version = 1.3",
                    f"name = {self.name}",
                    "cuda_home = /usr/local/cuda",
                    "cxx = /usr/bin/g++",
                    "nvcc = $cuda_home/bin/nvcc",
                    "ldflags = -shared",
                    "rule cuda_compile",
                    "  command = $nvcc -c $in -o $out",
                    "rule link",
                    "  command = $cxx $in $ldflags -o $out",
                ]
                if self.extra_rule:
                    lines.append(f"rule {self.extra_rule}")
                    lines.append("  command = true")
                lines.append(f"build {obj}: cuda_compile {self.sources[0]}")
                lines.append(f"build {self.jit_library_path}: link {obj}")
                self.ninja_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            def build(self, verbose: bool | None = None, need_lock: bool = False) -> None:
                del verbose, need_lock
                if os.environ.get("FLASHINFER_DISABLE_JIT"):
                    raise RuntimeError("JIT disabled")
                self.write_ninja()
                fake_core.builds.append((fake_core.rank, self.name))
                self.jit_library_path.write_bytes(self.so_payload)

            def load(self, so_path: Path | None = None) -> tuple[Path, bytes]:
                target = Path(so_path) if so_path is not None else self.jit_library_path
                if target in fake_core.load_error_paths:
                    raise OSError(f"simulated load failure for {target}")
                return target, target.read_bytes()

            def build_and_load(self) -> tuple[Path, bytes]:
                if os.environ.get("FLASHINFER_DISABLE_JIT"):
                    raise RuntimeError("JIT disabled")
                self.build()
                return self.load()

        self.JitSpecNvcc = FakeJitSpecNvcc

        def build_jit_specs(specs: list, verbose: bool = False, skip_prebuilt: bool = True) -> None:
            del verbose, skip_prebuilt
            for spec in specs:
                spec.build()

        self.build_jit_specs = build_jit_specs


def _install_rank(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    rank: int,
    builds: list[tuple[int, str]],
) -> _FakeJitCore:
    workspace = root / f"rank-{rank}"
    workspace.mkdir(parents=True, exist_ok=True)
    fake_core = _FakeJitCore(workspace, builds, rank)
    workspace_dir = workspace / ".cache" / "flashinfer" / _FI_VER / _ARCH
    fake_env = types.SimpleNamespace(
        FLASHINFER_BASE_DIR=workspace,
        FLASHINFER_WORKSPACE_DIR=workspace_dir,
        FLASHINFER_JIT_DIR=workspace_dir / "cached_ops",
        flashinfer_version=_FI_VER,
    )
    jit_pkg = types.ModuleType("flashinfer.jit")
    jit_pkg.core = fake_core
    jit_pkg.env = fake_env
    flashinfer_pkg = types.ModuleType("flashinfer")
    flashinfer_pkg.jit = jit_pkg
    monkeypatch.setenv("TRTLLM_FLASHINFER_WORKSPACE_MANAGED", "1")
    monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(workspace))
    monkeypatch.delenv("TRTLLM_FLASHINFER_SHARED_JIT_MODULES", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer_pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.jit", jit_pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.jit.core", fake_core)
    monkeypatch.setitem(sys.modules, "flashinfer.jit.env", fake_env)
    assert pool.install_shared_jit_pool()
    return fake_core


@pytest.fixture
def fake_toolchain(monkeypatch: pytest.MonkeyPatch):
    """Stub compiler --version and `ninja -t deps` for deterministic CPU tests."""
    pool._tool_version_output.cache_clear()
    deps_by_target: dict[str, list[Path]] = {}

    def fake_run(argv, **kwargs):
        del kwargs
        if argv and argv[-1] == "--version":
            return subprocess.CompletedProcess(argv, 0, stdout=f"{argv[0]} 12.8.0\n", stderr="")
        if argv and argv[0] == "ninja" and "-t" in argv:
            idx = argv.index("deps")
            targets = argv[idx + 1 :]
            lines: list[str] = []
            for target in targets:
                deps = deps_by_target.get(str(Path(target).resolve()), [])
                lines.append(f"{target}: #deps {len(deps)}, deps mtime 1 (VALID)")
                for dep in deps:
                    lines.append(f"    {dep}")
            return subprocess.CompletedProcess(argv, 0, stdout="\n".join(lines) + "\n", stderr="")
        raise AssertionError(f"Unexpected subprocess command: {argv}")

    monkeypatch.setattr(pool.subprocess, "run", fake_run)
    yield deps_by_target
    pool._tool_version_output.cache_clear()


def _register_deps(deps_by_target: dict[str, list[Path]], spec) -> None:
    obj = (spec.build_dir / f"src_{spec.name}.cuda.o").resolve()
    deps_by_target[str(obj)] = [*spec.sources, *spec.extra_headers]


def test_resolve_shared_jit_dir_gating_and_trust(tmp_path: Path) -> None:
    managed = tmp_path / "flashinfer"
    managed.mkdir(mode=0o700)
    base_env = {
        "TRTLLM_FLASHINFER_WORKSPACE_MANAGED": "1",
        "FLASHINFER_WORKSPACE_BASE": str(managed / "rank-2"),
    }
    assert pool.resolve_shared_jit_dir(base_env) == managed / "jit_modules"
    # Explicit FLASHINFER_CUBIN_DIR keeps compiled module sharing enabled.
    assert (
        pool.resolve_shared_jit_dir({**base_env, "FLASHINFER_CUBIN_DIR": "/shared/cubins"})
        == managed / "jit_modules"
    )

    for disabled_env in (
        {"FLASHINFER_WORKSPACE_BASE": str(managed / "rank-0")},
        {"TRTLLM_FLASHINFER_WORKSPACE_MANAGED": "1"},
        {
            "TRTLLM_FLASHINFER_WORKSPACE_MANAGED": "1",
            "FLASHINFER_WORKSPACE_BASE": str(tmp_path / "trtllm-flashinfer-rank-0.abcd"),
        },
        {**base_env, "TRTLLM_FLASHINFER_SHARED_JIT_MODULES": "0"},
    ):
        assert pool.resolve_shared_jit_dir(disabled_env) is None

    world_writable = tmp_path / "public"
    world_writable.mkdir()
    world_writable.chmod(0o777)
    assert (
        pool.resolve_shared_jit_dir(
            {
                "TRTLLM_FLASHINFER_WORKSPACE_MANAGED": "1",
                "FLASHINFER_WORKSPACE_BASE": str(world_writable / "rank-0"),
            }
        )
        is None
    )


def test_module_built_once_is_reused_by_peer_ranks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_toolchain
) -> None:
    root = tmp_path / "flashinfer"
    root.mkdir(mode=0o700)
    builds: list[tuple[int, str]] = []

    ext_src = tmp_path / "rope.cu"
    ext_hdr = tmp_path / "rope.cuh"
    ext_src.write_text("// rope.cu", encoding="utf-8")
    ext_hdr.write_text("// rope.cuh", encoding="utf-8")

    r0 = _install_rank(monkeypatch, root, 0, builds)
    r0_gen_hdr = r0.workspace / ".cache" / "flashinfer" / "cubins" / "meta.h"
    r0_gen_hdr.parent.mkdir(parents=True, exist_ok=True)
    r0_gen_hdr.write_text("#define META 1\n", encoding="utf-8")

    spec0 = r0.JitSpecNvcc("rope", [ext_src], extra_headers=[ext_hdr, r0_gen_hdr])
    _register_deps(fake_toolchain, spec0)
    path0, data0 = spec0.build_and_load()
    assert path0 == spec0.jit_library_path
    assert data0 == b"so:rope"
    assert builds == [(0, "rope")]

    # Rank 1 with matching external + workspace-local deps hits shared pool directly.
    r1 = _install_rank(monkeypatch, root, 1, builds)
    r1_gen_hdr = r1.workspace / ".cache" / "flashinfer" / "cubins" / "meta.h"
    r1_gen_hdr.parent.mkdir(parents=True, exist_ok=True)
    r1_gen_hdr.write_text("#define META 1\n", encoding="utf-8")

    spec1 = r1.JitSpecNvcc("rope", [ext_src], extra_headers=[ext_hdr, r1_gen_hdr])
    _register_deps(fake_toolchain, spec1)
    path1, data1 = spec1.build_and_load()
    assert data1 == b"so:rope"
    assert (root / "jit_modules") in path1.parents
    assert not spec1.jit_library_path.exists()
    assert builds == [(0, "rope")]

    # Direct build() and build_jit_specs() materialize jit_library_path on hit and publish misses.
    spec1.build(need_lock=True)
    assert spec1.jit_library_path.read_bytes() == b"so:rope"
    assert builds == [(0, "rope")]

    samp_src = tmp_path / "sampling.cu"
    samp_src.write_text("// sampling.cu", encoding="utf-8")
    spec1_samp = r1.JitSpecNvcc("sampling", [samp_src])
    _register_deps(fake_toolchain, spec1_samp)
    r1.build_jit_specs([spec1, spec1_samp])
    assert builds == [(0, "rope"), (1, "sampling")]

    r2 = _install_rank(monkeypatch, root, 2, builds)
    spec2_samp = r2.JitSpecNvcc("sampling", [samp_src])
    _register_deps(fake_toolchain, spec2_samp)
    _, data2 = spec2_samp.build_and_load()
    assert data2 == b"so:sampling"
    assert builds == [(0, "rope"), (1, "sampling")]


@pytest.mark.parametrize(
    "case",
    [
        "external-header-changed",
        "workspace-header-changed",
        "corrupt-shared-so",
        "shared-load-error",
        "embedded-cubin-excluded",
        "unknown-ninja-rule-excluded",
    ],
)
def test_invalidation_and_safety_fallbacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_toolchain, case: str
) -> None:
    root = tmp_path / "flashinfer"
    root.mkdir(mode=0o700)
    builds: list[tuple[int, str]] = []

    src = tmp_path / "op.cu"
    hdr = tmp_path / "op.cuh"
    src.write_text("// v1", encoding="utf-8")
    hdr.write_text("// hdr v1", encoding="utf-8")

    r0 = _install_rank(monkeypatch, root, 0, builds)
    r0_ws_hdr = r0.workspace / ".cache" / "flashinfer" / "generated" / "gen.h"
    r0_ws_hdr.parent.mkdir(parents=True, exist_ok=True)
    r0_ws_hdr.write_text("// ws v1", encoding="utf-8")

    if case in ("embedded-cubin-excluded", "unknown-ninja-rule-excluded"):
        kwargs = (
            {"embedded_cubin_factory": lambda _d: {}}
            if case == "embedded-cubin-excluded"
            else {"extra_rule": "custom_tool"}
        )
        spec0 = r0.JitSpecNvcc("op", [src], **kwargs)
        _register_deps(fake_toolchain, spec0)
        spec0.build_and_load()
        assert not (root / "jit_modules").exists()
        return

    spec0 = r0.JitSpecNvcc("op", [src], extra_headers=[hdr, r0_ws_hdr], so_payload=b"so:v1")
    _register_deps(fake_toolchain, spec0)
    spec0.build_and_load()
    assert builds == [(0, "op")]

    r1 = _install_rank(monkeypatch, root, 1, builds)
    r1_ws_hdr = r1.workspace / ".cache" / "flashinfer" / "generated" / "gen.h"
    r1_ws_hdr.parent.mkdir(parents=True, exist_ok=True)
    r1_ws_hdr.write_text("// ws v1", encoding="utf-8")

    manifests = list((root / "jit_modules").rglob("manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    shared_so = manifests[0].parent / manifest["so_relpath"]

    if case == "external-header-changed":
        hdr.write_text("// hdr v2 modified", encoding="utf-8")
    elif case == "workspace-header-changed":
        r1_ws_hdr.write_text("// ws v2 modified", encoding="utf-8")
    elif case == "corrupt-shared-so":
        shared_so.write_bytes(b"corrupted")
    elif case == "shared-load-error":
        r1.load_error_paths.add(shared_so.resolve())

    spec1 = r1.JitSpecNvcc("op", [src], extra_headers=[hdr, r1_ws_hdr], so_payload=b"so:v2")
    _register_deps(fake_toolchain, spec1)
    _, data1 = spec1.build_and_load()
    assert data1 == b"so:v2"
    assert builds == [(0, "op"), (1, "op")]


def test_disable_jit_raises_without_using_shared_pool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_toolchain
) -> None:
    root = tmp_path / "flashinfer"
    root.mkdir(mode=0o700)
    builds: list[tuple[int, str]] = []
    src = tmp_path / "op.cu"
    src.write_text("// op", encoding="utf-8")

    r0 = _install_rank(monkeypatch, root, 0, builds)
    spec0 = r0.JitSpecNvcc("op", [src])
    _register_deps(fake_toolchain, spec0)
    spec0.build_and_load()

    r1 = _install_rank(monkeypatch, root, 1, builds)
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    spec1 = r1.JitSpecNvcc("op", [src])
    with pytest.raises(RuntimeError, match="JIT disabled"):
        spec1.build_and_load()


def test_concurrent_ranks_never_read_partial_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_toolchain
) -> None:
    root = tmp_path / "flashinfer"
    root.mkdir(mode=0o700)
    builds: list[tuple[int, str]] = []
    src = tmp_path / "op.cu"
    src.write_text("// op", encoding="utf-8")

    # Install one fake rank module per thread with its own workspace base.
    cores = [_install_rank(monkeypatch, root, rank, builds) for rank in range(8)]
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            for _ in range(10):
                spec = cores[idx].JitSpecNvcc("op", [src])
                _register_deps(fake_toolchain, spec)
                _, data = spec.build_and_load()
                assert data == b"so:op"
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(cores))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert not list((root / "jit_modules").rglob("*.tmp"))


def test_install_wraps_flashinfer_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = tmp_path / "flashinfer"
    root.mkdir(mode=0o700)
    r0 = _install_rank(monkeypatch, root, 0, [])
    wrapped_bal = r0.JitSpecNvcc.build_and_load
    wrapped_build = r0.JitSpecNvcc.build
    wrapped_batch = r0.build_jit_specs

    assert pool.install_shared_jit_pool()
    assert r0.JitSpecNvcc.build_and_load is wrapped_bal
    assert r0.JitSpecNvcc.build is wrapped_build
    assert r0.build_jit_specs is wrapped_batch
