# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import builtins
import errno
import json
import os
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm import _bootstrap, _flashinfer_ccache, _local_cache
from tensorrt_llm.executor import mpi_session

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _clear_cache_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, raising=False)
    monkeypatch.delenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, raising=False)
    monkeypatch.delenv(_bootstrap._TRTLLM_DG_DUMP_CUBIN_ENV, raising=False)
    monkeypatch.delenv("TRTLLM_DEEP_GEMM_CACHE_PER_PROCESS", raising=False)
    monkeypatch.delenv("TRTLLM_FLASHINFER_WORKSPACE_MANAGED", raising=False)
    monkeypatch.delenv("TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS", raising=False)
    for name in _bootstrap._UNIFIED_CACHE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    locks_before = len(_local_cache._held_locks)
    _local_cache.release_publisher()
    _local_cache._managed_paths.clear()
    yield
    _local_cache.release_publisher()
    while len(_local_cache._held_locks) > locks_before:
        os.close(_local_cache._held_locks.pop())
    _local_cache._managed_paths.clear()


def test_unified_cache_is_disabled_without_root() -> None:
    _bootstrap._setup_unified_cache()

    assert all(name not in os.environ for name in _bootstrap._UNIFIED_CACHE_ENV_VARS)
    assert _bootstrap._TRTLLM_DG_DUMP_CUBIN_ENV not in os.environ


def test_unified_cache_configures_trtllm_kernel_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache_root = tmp_path / "unified"
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(cache_root))

    _bootstrap._setup_unified_cache()

    assert os.environ[_bootstrap._TRTLLM_DG_CACHE_ENV] == str(cache_root / "trtllm_deep_gemm")
    assert os.environ[_bootstrap._TRTLLM_DG_DUMP_CUBIN_ENV] == "1"
    assert os.environ["TRTLLM_GEN_JIT_CACHE_DIR"] == str(cache_root / "trtllm_gen")


@pytest.fixture
def flashinfer_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, str]]:
    # A caller can put pytest's --basetemp under a path that Ninja cannot use.
    with tempfile.TemporaryDirectory(dir="/tmp") as root:
        env = {
            "HOME": root,
            "TRTLLM_FLASHINFER_CCACHE": "1",
            "TRTLLM_CACHE_DIR": root,
            "FLASHINFER_EXTRA_CUDAFLAGS": "-lineinfo",
            "CCACHE_DIR": "/other/builds",
        }
        monkeypatch.setattr(os, "environ", env)
        monkeypatch.setattr(shutil, "which", lambda name: "/tools/ccache")
        monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: b"ccache version 4.8.0\n")
        yield env


def test_flashinfer_ccache_configures_nvcc_for_private_slot(flashinfer_env: dict[str, str]) -> None:
    env = flashinfer_env
    root = Path(env["TRTLLM_CACHE_DIR"])
    (root / "flashinfer").symlink_to(root / "slots", target_is_directory=True)
    slot = root / "flashinfer" / "rank-1"
    env["FLASHINFER_WORKSPACE_BASE"] = str(slot)
    _bootstrap._setup_flashinfer_ccache()

    assert Path(shlex.split(env["FLASHINFER_NVCC_LAUNCHER"])[-1]).is_file()
    assert env["CCACHE_DIR"] == "/other/builds"
    assert env["FLASHINFER_WORKSPACE_BASE"] == str(slot)
    assert env["FLASHINFER_EXTRA_CUDAFLAGS"] == "-lineinfo"
    nvcc = "/cuda/bin/nvcc"
    args = ["--generate-dependencies-with-compile", "-c", "/op.cu"]
    with patch.object(subprocess, "call", return_value=0) as run:
        _flashinfer_ccache.main(nvcc, args)
        command = run.call_args.args[0]
    assert command[0] == "/tools/ccache"
    assert f"cache_dir={root.resolve()}/flashinfer_ccache" in command
    assert f"base_dir={slot.resolve()}/.cache/flashinfer" in command
    assert command[-4:] == [nvcc, "-MD", "-c", "/op.cu"]
    assert "namespace=trtllm-flashinfer-release-v3" in command
    assert "path=" in command
    assert {"depend_mode=true", "hash_dir=false"}.issubset(command)
    assert "disable=true" not in command


def test_flashinfer_ccache_disappears_after_setup(flashinfer_env: dict[str, str]) -> None:
    _bootstrap._setup_flashinfer_ccache()
    nvcc = "/cuda/bin/nvcc"
    args = ["--generate-dependencies-with-compile", "-c", "/op.cu"]
    with patch.object(subprocess, "call", side_effect=[FileNotFoundError(), 17]) as run:
        assert _flashinfer_ccache.main(nvcc, args) == 17
    assert run.call_args_list[0].args[0][0] == "/tools/ccache"
    assert run.call_args.args[0] == [nvcc, *args]


@pytest.mark.parametrize(
    "settings,extra",
    [
        pytest.param({"TRTLLM_FLASHINFER_CCACHE": "0"}, [], id="late-opt-out"),
        pytest.param({"CCACHE_DISABLE": "1"}, [], id="late-disable"),
        pytest.param({"NVCC_PREPEND_FLAGS": "-DVALUE=23"}, [], id="prepend"),
        pytest.param({"NVCC_APPEND_FLAGS": "-DVALUE=23"}, [], id="append"),
        pytest.param({"NVCC_CCBIN": "/usr/bin/g++"}, [], id="host-compiler"),
        pytest.param({}, ["-lineinfo"], id="line-info"),
        pytest.param({}, ["--device-debug"], id="debug"),
        pytest.param({}, ["--options-file", "/flags"], id="options-file"),
    ],
)
def test_flashinfer_ccache_bypasses_unsafe_commands(
    flashinfer_env: dict[str, str], settings: dict[str, str], extra: list[str]
) -> None:
    _bootstrap._setup_flashinfer_ccache()
    assert "TRTLLM_FLASHINFER_CCACHE_COMMAND" in flashinfer_env
    flashinfer_env.update(settings)
    args = ["--generate-dependencies-with-compile", *extra, "-c", "/op.cu"]
    with patch.object(subprocess, "call", return_value=0) as run:
        _flashinfer_ccache.main("/cuda/bin/nvcc", args)
        run.assert_called_once_with(["/cuda/bin/nvcc", *args])


@pytest.mark.parametrize(
    "executable,script",
    [
        ("", _bootstrap.__file__),
        ("./python", _bootstrap.__file__),
        ("/usr/bin/python", "_bootstrap.py"),
    ],
)
def test_flashinfer_ccache_unusable_launcher_path(
    monkeypatch: pytest.MonkeyPatch, flashinfer_env: dict[str, str], executable: str, script: str
) -> None:
    monkeypatch.setattr(sys, "executable", executable)
    monkeypatch.setattr(_bootstrap, "__file__", script)
    before = flashinfer_env.copy()
    _bootstrap._setup_flashinfer_ccache()
    assert flashinfer_env == before


@pytest.mark.parametrize("denied", ["create", "write", "unsafe-path"])
def test_flashinfer_ccache_unavailable_directory(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_env: dict[str, str],
    denied: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    if denied == "create":
        (Path(flashinfer_env["TRTLLM_CACHE_DIR"]) / "flashinfer_ccache").touch()
    elif denied == "write":
        monkeypatch.setattr(os, "access", lambda path, mode: False)
    else:
        flashinfer_env["TRTLLM_CACHE_DIR"] += "/$bad"
    before = flashinfer_env.copy()
    _bootstrap._setup_flashinfer_ccache()
    assert "FlashInfer ccache" in caplog.text
    assert flashinfer_env == before


def test_flashinfer_ccache_missing_cwd(
    flashinfer_env: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    flashinfer_env["TRTLLM_CACHE_DIR"] = "relative"
    before = flashinfer_env.copy()
    with patch("os.path.realpath", side_effect=FileNotFoundError):
        _bootstrap._setup_flashinfer_ccache()
    assert not caplog.records
    assert flashinfer_env == before


@pytest.mark.parametrize(
    "output",
    [
        None,
        b"ccache version 4.7.5",
        b"unknown version",
        OSError(),
        subprocess.CalledProcessError(1, "ccache"),
        subprocess.TimeoutExpired("ccache", 5),
    ],
    ids=["missing", "old", "unknown", "exec-error", "nonzero", "timeout"],
)
def test_flashinfer_ccache_unavailable_version(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_env: dict[str, str],
    output: bytes | Exception | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    if output is None:
        monkeypatch.setattr(shutil, "which", lambda name: None)
    elif isinstance(output, Exception):
        monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=output))
    else:
        monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: output)
    before = flashinfer_env.copy()
    _bootstrap._setup_flashinfer_ccache()
    assert "ccache 4.8" in caplog.text
    assert flashinfer_env == before


def test_flashinfer_ccache_worker_opt_out(flashinfer_env: dict[str, str]) -> None:
    _bootstrap._setup_flashinfer_ccache()
    assert "FLASHINFER_NVCC_LAUNCHER" in flashinfer_env

    flashinfer_env["TRTLLM_FLASHINFER_CCACHE"] = "0"
    _bootstrap._setup_flashinfer_ccache()
    assert "FLASHINFER_NVCC_LAUNCHER" not in flashinfer_env
    assert "TRTLLM_FLASHINFER_CCACHE_COMMAND" not in flashinfer_env
    assert flashinfer_env["FLASHINFER_EXTRA_CUDAFLAGS"] == "-lineinfo"


@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({}, id="default-off"),
        pytest.param({"TRTLLM_FLASHINFER_CCACHE": "1", "CCACHE_DISABLE": "1"}, id="disabled"),
        pytest.param(
            {"TRTLLM_FLASHINFER_CCACHE": "1", "FLASHINFER_NVCC_LAUNCHER": "sccache"},
            id="explicit-launcher",
        ),
    ],
)
def test_flashinfer_ccache_preserves_native_build(
    flashinfer_env: dict[str, str], settings: dict[str, str]
) -> None:
    del flashinfer_env["TRTLLM_FLASHINFER_CCACHE"]
    flashinfer_env.update(settings)
    before = flashinfer_env.copy()
    _bootstrap._setup_flashinfer_ccache()
    assert flashinfer_env == before


def test_explicit_trtllm_deep_gemm_cache_enables_cubin_dump(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(_bootstrap._TRTLLM_DG_CACHE_ENV, str(tmp_path / "deep_gemm"))

    _bootstrap._setup_unified_cache()

    assert os.environ[_bootstrap._TRTLLM_DG_DUMP_CUBIN_ENV] == "1"


def test_explicit_trtllm_deep_gemm_dump_setting_takes_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(_bootstrap._TRTLLM_DG_CACHE_ENV, str(tmp_path / "deep_gemm"))
    monkeypatch.setenv(_bootstrap._TRTLLM_DG_DUMP_CUBIN_ENV, "0")

    _bootstrap._setup_unified_cache()

    assert os.environ[_bootstrap._TRTLLM_DG_DUMP_CUBIN_ENV] == "0"


def test_unified_cache_respects_individual_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(tmp_path / "unified"))
    for name in _bootstrap._UNIFIED_CACHE_ENV_VARS:
        monkeypatch.setenv(name, f"/explicit/{name.lower()}")

    _bootstrap._setup_unified_cache()

    for name in _bootstrap._UNIFIED_CACHE_ENV_VARS:
        assert os.environ[name] == f"/explicit/{name.lower()}"


@pytest.mark.parametrize(
    "cache_override,isolate,expected",
    [
        (None, True, "isolated"),
        ("unified", True, "isolated"),
        (None, False, "unified"),
        ("explicit", True, "explicit"),
    ],
)
def test_ray_deep_gemm_cache_configuration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cache_override: str | None,
    isolate: bool,
    expected: str,
) -> None:
    from tensorrt_llm.executor.ray.utils import _configure_deep_gemm_cache

    cache_root = tmp_path / "unified"
    cache_dir = cache_root / "deep_gemm"
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(cache_root))
    if cache_override:
        override = cache_dir if cache_override == "unified" else tmp_path / "explicit"
        monkeypatch.setenv("DG_JIT_CACHE_DIR", str(override))
    if not isolate:
        monkeypatch.setenv("TRTLLM_DEEP_GEMM_CACHE_PER_PROCESS", "0")

    _bootstrap._setup_unified_cache()
    _configure_deep_gemm_cache(rank=2, gpu=3)

    expected_cache = {
        "isolated": cache_dir / "deep_gemm_rank2_gpu3",
        "unified": cache_dir,
        "explicit": tmp_path / "explicit",
    }[expected]
    assert os.environ["DG_JIT_CACHE_DIR"] == str(expected_cache)


def test_prepare_environment_configures_cache_first(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(_bootstrap, "_setup_unified_cache", lambda: calls.append("cache"))
    monkeypatch.setattr(_bootstrap, "_setup_flashinfer_ccache", lambda: calls.append("ccache"))
    monkeypatch.setattr(_bootstrap, "_add_trt_llm_dll_directory", lambda: calls.append("dll"))
    monkeypatch.setattr(_bootstrap, "_preload_python_lib", lambda: calls.append("python"))
    monkeypatch.setattr(
        _bootstrap, "_setup_vendored_triton_kernels", lambda: calls.append("triton")
    )

    _bootstrap._prepare_environment()

    assert calls == ["cache", "ccache", "dll", "python", "triton"]


def test_prepare_environment_keeps_inductor_compile_pool_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(_bootstrap._INDUCTOR_QUIESCE_POOL_ENV, raising=False)
    for name in (
        "_setup_unified_cache",
        "_setup_flashinfer_ccache",
        "_add_trt_llm_dll_directory",
        "_preload_python_lib",
        "_setup_vendored_triton_kernels",
    ):
        monkeypatch.setattr(_bootstrap, name, lambda: None)

    _bootstrap._prepare_environment()

    assert os.environ[_bootstrap._INDUCTOR_QUIESCE_POOL_ENV] == "0"


def test_explicit_inductor_compile_pool_quiesce_setting_takes_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(_bootstrap._INDUCTOR_QUIESCE_POOL_ENV, "1")

    _bootstrap._keep_inductor_compile_pool_alive()

    assert os.environ[_bootstrap._INDUCTOR_QUIESCE_POOL_ENV] == "1"


@pytest.mark.parametrize(
    "hint, hint_launcher, explicit_launcher",
    [
        pytest.param("env", None, False, id="clear-parent-launcher"),
        pytest.param("env", "sccache", False, id="spawn-hint"),
        pytest.param("PMIX_ENVAR", "sccache", True, id="worker-override"),
    ],
)
def test_mpi_pool_environment_forwards_unified_cache_variables(
    monkeypatch: pytest.MonkeyPatch,
    flashinfer_env: dict[str, str],
    hint: str,
    hint_launcher: str | None,
    explicit_launcher: bool,
) -> None:
    _bootstrap._setup_flashinfer_ccache()
    for name in _bootstrap._UNIFIED_CACHE_ENV_VARS:
        monkeypatch.setenv(name, f"/cache/{name.lower()}")
    monkeypatch.setenv(_bootstrap._TRTLLM_DG_DUMP_CUBIN_ENV, "1")
    monkeypatch.setenv("UNRELATED_CACHE_DIR", "/not-forwarded")
    monkeypatch.setenv("CCACHE_DISABLE", "1")
    monkeypatch.setenv("NVCC_CCBIN", "/parent/g++")
    parent = flashinfer_env.copy()
    info = {
        hint: "CCACHE_READONLY=1\nNVCC_CCBIN=/worker/g++\nNVCC_PREPEND_FLAGS=-DX=1\n"
        "NVCC_APPEND_FLAGS=-DY=1\nUNRELATED_CACHE_DIR=/local"
    }
    flags = "-I/worker/include -DMODE=1"
    if hint_launcher:
        info[hint] += (
            f"\nFLASHINFER_NVCC_LAUNCHER={hint_launcher}\nFLASHINFER_EXTRA_CUDAFLAGS={flags}"
        )
    overrides = {"TRTLLM_CACHE_DIR": "/worker", "NVCC_APPEND_FLAGS": "-DY=2"}
    if explicit_launcher:
        overrides["FLASHINFER_NVCC_LAUNCHER"] = parent["FLASHINFER_NVCC_LAUNCHER"]
    pool = Mock()
    monkeypatch.setattr(mpi_session, "MPIPoolExecutor", pool, raising=False)
    session = SimpleNamespace(mpi_pool=None, n_workers=1, _env_overrides=overrides, _mpi_info=info)

    mpi_session.MpiPoolSession._start_mpi_pool(session)

    worker_env = pool.call_args.kwargs["env"]
    assert worker_env[_bootstrap._UNIFIED_CACHE_ROOT_ENV] == "/worker"
    assert worker_env[_bootstrap._TRTLLM_DG_DUMP_CUBIN_ENV] == "1"
    assert worker_env.get("FLASHINFER_NVCC_LAUNCHER") == overrides.get(
        "FLASHINFER_NVCC_LAUNCHER", hint_launcher
    )
    assert "TRTLLM_FLASHINFER_CCACHE_MANAGED_LAUNCHER" not in worker_env
    assert "TRTLLM_FLASHINFER_CCACHE_COMMAND" not in worker_env
    assert worker_env["FLASHINFER_EXTRA_CUDAFLAGS"] == (flags if hint_launcher else "-lineinfo")
    assert worker_env["CCACHE_DISABLE"] == "1"
    assert worker_env["CCACHE_READONLY"] == "1"
    assert worker_env["NVCC_CCBIN"] == "/worker/g++"
    assert worker_env["NVCC_PREPEND_FLAGS"] == "-DX=1"
    assert worker_env["NVCC_APPEND_FLAGS"] == "-DY=2"
    assert all(worker_env[name] == os.environ[name] for name in _bootstrap._UNIFIED_CACHE_ENV_VARS)
    assert "UNRELATED_CACHE_DIR" not in worker_env
    assert flashinfer_env == parent


@pytest.mark.parametrize(
    "use_unified_cache,isolate,explicit_workspace",
    [
        (False, True, False),
        (True, True, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_mpi_pool_flashinfer_isolation_respects_unified_cache_configuration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    use_unified_cache: bool,
    isolate: bool,
    explicit_workspace: bool,
) -> None:
    captured: dict[str, object] = {}

    class FakeMpiPoolExecutor:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    cache_root = tmp_path / "unified"
    if use_unified_cache:
        monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(cache_root))
    if not isolate:
        monkeypatch.setenv("TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS", "0")
    if explicit_workspace:
        monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(tmp_path / "explicit-flashinfer"))
    monkeypatch.setattr(mpi_session, "MPIPoolExecutor", FakeMpiPoolExecutor, raising=False)
    _bootstrap._setup_unified_cache()
    session = SimpleNamespace(mpi_pool=None, n_workers=2, _env_overrides={}, _mpi_info=None)

    mpi_session.MpiPoolSession._start_mpi_pool(session)

    worker_env = captured["env"]
    assert isinstance(worker_env, dict)
    if use_unified_cache:
        workspace_root = str(cache_root / "flashinfer")
    else:
        workspace_root = mpi_session._FLASHINFER_WORKSPACE_ROOT
    if isolate and not explicit_workspace:
        assert captured["python_args"] == [
            "-c",
            mpi_session._WORKER_ENV_BOOTSTRAP + mpi_session._FLASHINFER_WORKER_BOOTSTRAP,
            workspace_root,
        ]
        assert "FLASHINFER_WORKSPACE_BASE" not in worker_env
    else:
        expected_workspace = (
            str(tmp_path / "explicit-flashinfer") if explicit_workspace else workspace_root
        )
        assert captured["python_args"] == [
            "-c",
            mpi_session._WORKER_ENV_BOOTSTRAP + mpi_session._WORKER_SERVER_MAIN,
        ]
        assert worker_env["FLASHINFER_WORKSPACE_BASE"] == expected_workspace


def test_local_cache_disabled_when_unset_or_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _local_cache.setup() is None
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, "   ")
    _bootstrap._setup_unified_cache()
    assert "TRITON_CACHE_DIR" not in os.environ
    assert "TORCHINDUCTOR_CACHE_DIR" not in os.environ


def test_local_cache_isolates_triton_and_inductor_alongside_unified_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    local_root = tmp_path / "local"
    shared_root = tmp_path / "shared"
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(local_root))
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(shared_root))

    _bootstrap._setup_unified_cache()
    assert _local_cache._publisher is not None
    _local_cache.release_publisher()

    worker0 = local_root / "worker-0"
    assert os.environ["TRITON_CACHE_DIR"] == str(worker0 / "triton")
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(worker0 / "inductor")
    assert os.environ["DG_JIT_CACHE_DIR"] == str(shared_root / "deep_gemm")
    assert os.environ["CUDA_CACHE_PATH"] == str(shared_root / "cuda")
    assert stat.S_IMODE(local_root.stat().st_mode) == 0o700
    assert stat.S_IMODE(worker0.stat().st_mode) == 0o700
    assert (worker0 / _local_cache._MARKER_FILE).is_file()

    # Re-running setup in the same process is idempotent and does not claim a new slot.
    locks_count = len(_local_cache._held_locks)
    _bootstrap._setup_unified_cache()
    assert len(_local_cache._held_locks) == locks_count
    assert os.environ["TRITON_CACHE_DIR"] == str(worker0 / "triton")


def test_local_cache_preserves_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    local_root = tmp_path / "local"
    explicit_triton = str(tmp_path / "explicit-triton")
    explicit_inductor = str(tmp_path / "explicit-inductor")
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(local_root))
    monkeypatch.setenv("TRITON_CACHE_DIR", explicit_triton)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", explicit_inductor)

    _bootstrap._setup_unified_cache()

    assert os.environ["TRITON_CACHE_DIR"] == explicit_triton
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == explicit_inductor
    assert not local_root.exists()

    # Partial override: preserve explicit TRITON_CACHE_DIR, isolate TORCHINDUCTOR_CACHE_DIR.
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR")
    _bootstrap._setup_unified_cache()

    assert os.environ["TRITON_CACHE_DIR"] == explicit_triton
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(local_root / "worker-0" / "inductor")
    assert not (local_root / "worker-0" / "triton").exists()


def test_local_cache_scopes_under_uid_for_sticky_base(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sticky_dir = tmp_path / "sticky"
    sticky_dir.mkdir(mode=0o755)
    os.chmod(sticky_dir, 0o1777)
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(sticky_dir))

    _bootstrap._setup_unified_cache()

    scoped = sticky_dir / f"trtllm_local_cache_{os.getuid()}"
    assert stat.S_IMODE(scoped.stat().st_mode) == 0o700
    assert os.environ["TRITON_CACHE_DIR"] == str(scoped / "worker-0" / "triton")
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(scoped / "worker-0" / "inductor")


def test_local_cache_refuses_untrusted_or_noexec_base_and_falls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    shared_root = tmp_path / "shared"
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(shared_root))

    def _check_refused(local_path: Path) -> None:
        monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
        monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
        monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(local_path))
        _bootstrap._setup_unified_cache()
        assert os.environ["TRITON_CACHE_DIR"] == str(shared_root / "triton")
        assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(shared_root / "inductor")
        assert "[local-cache] WARNING:" in capfd.readouterr().err

    # Group-writable non-sticky base.
    group_writable = tmp_path / "group_writable"
    group_writable.mkdir()
    os.chmod(group_writable, 0o775)
    _check_refused(group_writable)

    # Symlink base.
    real_dir = tmp_path / "real"
    real_dir.mkdir(mode=0o700)
    symlink_base = tmp_path / "link"
    symlink_base.symlink_to(real_dir)
    _check_refused(symlink_base)

    # World-writable non-sticky ancestor.
    world_parent = tmp_path / "world_parent"
    world_parent.mkdir()
    os.chmod(world_parent, 0o777)
    _check_refused(world_parent / "sub")

    # Wrong owner uid.
    other_uid_dir = tmp_path / "other_uid"
    other_uid_dir.mkdir(mode=0o700)
    monkeypatch.setattr(os, "getuid", lambda: os.stat(other_uid_dir).st_uid + 1)
    _check_refused(other_uid_dir)
    monkeypatch.undo()
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(shared_root))

    # noexec mount.
    st_noexec = getattr(os, "ST_NOEXEC", 0)
    if st_noexec:
        noexec_dir = tmp_path / "noexec_dir"
        noexec_dir.mkdir(mode=0o700)
        real_statvfs = os.statvfs

        def _fake_statvfs(path: str | bytes | os.PathLike[str]) -> SimpleNamespace:
            res = real_statvfs(path)
            return SimpleNamespace(f_flag=res.f_flag | st_noexec)

        monkeypatch.setattr(os, "statvfs", _fake_statvfs)
        _check_refused(noexec_dir)


def test_local_cache_concurrent_workers_claim_disjoint_slots_and_reuse_after_exit(
    tmp_path: Path,
) -> None:
    local_root = tmp_path / "concurrent"
    release_file = tmp_path / "release"
    worker_code = "\n".join(
        [
            "import importlib.util, os, subprocess, sys, time",
            "spec = importlib.util.spec_from_file_location('_lc', sys.argv[1])",
            "mod = importlib.util.module_from_spec(spec)",
            "spec.loader.exec_module(mod)",
            "ws = mod.setup()",
            "child_cmd = \"import os; print(os.environ['TRITON_CACHE_DIR'], os.environ['TORCHINDUCTOR_CACHE_DIR'])\"",
            "child = subprocess.check_output([sys.executable, '-c', child_cmd], text=True).strip()",
            "print(ws, child, flush=True)",
            "deadline = time.monotonic() + 15",
            "while not os.path.exists(sys.argv[2]) and time.monotonic() < deadline:",
            "    time.sleep(0.02)",
        ]
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", _bootstrap._UNIFIED_CACHE_ROOT_ENV)
    }
    env[_bootstrap._LOCAL_CACHE_ROOT_ENV] = str(local_root)

    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                worker_code,
                str(Path(_local_cache.__file__)),
                str(release_file),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(4)
    ]
    try:
        claimed = []
        for proc in procs:
            assert proc.stdout is not None
            line = proc.stdout.readline().strip()
            assert line, f"worker failed: {proc.stderr.read() if proc.stderr else ''}"
            ws, child_triton, child_inductor = line.split()
            assert child_triton == os.path.join(ws, "triton")
            assert child_inductor == os.path.join(ws, "inductor")
            claimed.append(Path(ws).name)
        assert sorted(claimed) == ["worker-0", "worker-1", "worker-2", "worker-3"]
    finally:
        release_file.touch()
        for proc in procs:
            proc.wait(timeout=15)
            assert proc.returncode == 0

    # After all workers exit, slot worker-0 is reclaimed rather than growing unboundedly.
    env_after = {_bootstrap._LOCAL_CACHE_ROOT_ENV: str(local_root)}
    ws_after = _local_cache.setup(env_after)
    assert ws_after == str(local_root / "worker-0")


def test_mpi_pool_strips_managed_local_cache_but_keeps_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    local_root = tmp_path / "local"
    explicit_triton = str(tmp_path / "explicit-triton")
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(local_root))
    monkeypatch.setenv("TRITON_CACHE_DIR", explicit_triton)
    _bootstrap._setup_unified_cache()

    captured: dict[str, object] = {}

    class FakeMpiPoolExecutor:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(mpi_session, "MPIPoolExecutor", FakeMpiPoolExecutor, raising=False)
    session = SimpleNamespace(mpi_pool=None, n_workers=2, _env_overrides={}, _mpi_info=None)
    mpi_session.MpiPoolSession._start_mpi_pool(session)

    worker_env = captured["env"]
    assert isinstance(worker_env, dict)
    assert worker_env[_bootstrap._LOCAL_CACHE_ROOT_ENV] == str(local_root)
    assert worker_env["TRITON_CACHE_DIR"] == explicit_triton
    assert "TORCHINDUCTOR_CACHE_DIR" not in worker_env

    # Nested-process strip: even when _managed_paths is empty, marker-verified slots are stripped.
    _local_cache._managed_paths.clear()
    nested_env = {
        _bootstrap._LOCAL_CACHE_ROOT_ENV: str(local_root),
        "TRITON_CACHE_DIR": explicit_triton,
        "TORCHINDUCTOR_CACHE_DIR": str(local_root / "worker-0" / "inductor"),
    }
    _local_cache.strip_managed_env(nested_env)
    assert nested_env["TRITON_CACHE_DIR"] == explicit_triton
    assert "TORCHINDUCTOR_CACHE_DIR" not in nested_env
    assert nested_env[_bootstrap._LOCAL_CACHE_ROOT_ENV] == str(local_root)


def test_ray_executor_strips_managed_local_cache_but_keeps_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import types

    stubbed_ray = False
    try:
        import ray  # noqa: F401
    except ModuleNotFoundError:
        stubbed_ray = True
        fake_ray = types.ModuleType("ray")
        fake_ray.runtime_env = SimpleNamespace(RuntimeEnv=dict)
        fake_ray_util = types.ModuleType("ray.util")
        fake_pg = types.ModuleType("ray.util.placement_group")
        fake_pg.get_current_placement_group = lambda: None
        fake_pg.placement_group = lambda *a, **kw: None
        fake_ss = types.ModuleType("ray.util.scheduling_strategies")
        fake_ss.PlacementGroupSchedulingStrategy = lambda **kw: kw
        fake_gpu_worker = types.ModuleType("tensorrt_llm.executor.ray.gpu_worker")
        fake_gpu_worker.RayGPUWorker = object
        fake_gpu_worker.RayWorkerWrapper = object
        fake_ray_utils = types.ModuleType("tensorrt_llm.executor.ray.utils")
        fake_ray_utils.unwrap_ray_errors = lambda *a, **kw: (lambda fn: fn)
        for mod_name, mod_obj in (
            ("ray", fake_ray),
            ("ray.util", fake_ray_util),
            ("ray.util.placement_group", fake_pg),
            ("ray.util.scheduling_strategies", fake_ss),
            ("tensorrt_llm.executor.ray.gpu_worker", fake_gpu_worker),
            ("tensorrt_llm.executor.ray.utils", fake_ray_utils),
        ):
            monkeypatch.setitem(sys.modules, mod_name, mod_obj)
        monkeypatch.delitem(
            sys.modules, "tensorrt_llm.llmapi.engine_client.ray_executor", raising=False
        )

    from tensorrt_llm.llmapi.engine_client import ray_executor

    try:
        local_root = tmp_path / "local"
        explicit_triton = str(tmp_path / "explicit-triton")
        monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
        monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(local_root))
        monkeypatch.setenv("TRITON_CACHE_DIR", explicit_triton)
        _bootstrap._setup_unified_cache()
        assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(local_root / "worker-0" / "inductor")

        captured_runtime_env: dict[str, object] = {}

        class FakeActorHandle:
            def remote(self, *args: object, **kwargs: object) -> str:
                return "worker"

        class FakeWrapper:
            @staticmethod
            def options(**kwargs: object) -> FakeActorHandle:
                captured_runtime_env.update(kwargs["runtime_env"])
                return FakeActorHandle()

        monkeypatch.setattr(ray_executor, "RayWorkerWrapper", FakeWrapper)
        monkeypatch.setattr(
            ray_executor, "PlacementGroupSchedulingStrategy", lambda **kwargs: kwargs
        )
        executor = SimpleNamespace(
            master_address="127.0.0.1",
            tp_size=1,
            world_size=1,
            _get_placement_group=lambda **kwargs: ("pg", [0]),
        )
        ray_executor.RayExecutor.create_workers(executor, object, {})

        worker_env = captured_runtime_env["env_vars"]
        assert isinstance(worker_env, dict)
        assert worker_env[_bootstrap._LOCAL_CACHE_ROOT_ENV] == str(local_root)
        assert worker_env["TRITON_CACHE_DIR"] == explicit_triton
        assert "TORCHINDUCTOR_CACHE_DIR" not in worker_env
    finally:
        if stubbed_ray:
            sys.modules.pop("tensorrt_llm.llmapi.engine_client.ray_executor", None)


_LATER_S = 600.0
_DEFAULT_TRITON_META_DICT: dict[str, Any] = {
    "name": "k",
    "target": {"backend": "cuda", "arch": 100, "warp_size": 32},
    "warp_size": 32,
    "num_warps": 4,
    "num_ctas": 1,
    "shared": 0,
    "global_scratch_size": 0,
    "global_scratch_align": 1,
    "profile_scratch_size": 0,
    "profile_scratch_align": 1,
    "launch_cooperative_grid": False,
    "launch_pdl": False,
}
_DEFAULT_TRITON_META = json.dumps(_DEFAULT_TRITON_META_DICT).encode()
_LOAD_LOCAL_CACHE = (
    "import importlib.util, os, sys, time\n"
    "spec = importlib.util.spec_from_file_location('_lc', sys.argv[1])\n"
    "mod = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(mod)\n"
)


def _elf64(payload: bytes = b"\x90" * 64) -> bytes:
    """Build a minimal little-endian ELF64 object with one PROGBITS section."""
    data_off = 64
    shoff = data_off + len(payload)
    header = bytearray(64)
    header[:4] = b"\x7fELF"
    header[4], header[5], header[6] = 2, 1, 1
    struct.pack_into("<HHIQQQIHHHHHH", header, 16, 1, 190, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 2, 0)
    null_sh = bytes(64)
    sh = struct.pack("<IIQQQQIIQQ", 0, 1, 0, 0, data_off, len(payload), 0, 0, 1, 0)
    return bytes(header) + payload + null_sh + sh


def _elf64_phdr_only(payload: bytes = b"\x90" * 64) -> bytes:
    """Build a minimal sectionless ELF64 shared object with one PT_LOAD header."""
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


def _make_triton_entry(
    root: Path,
    key: str,
    name: str = "k",
    cubin: bytes | None = None,
    meta: bytes | None = None,
    extra: dict[str, bytes] | None = None,
    omit_from_group: tuple[str, ...] = (),
    unreferenced: dict[str, bytes] | None = None,
) -> Path:
    entry_dir = root / key
    entry_dir.mkdir(parents=True)
    files = {
        f"{name}.ttir": b"ttir",
        f"{name}.ptx": b"ptx",
        f"{name}.json": _DEFAULT_TRITON_META if meta is None else meta,
        f"{name}.cubin": _elf64() if cubin is None else cubin,
    }
    files.update(extra or {})
    for fname, data in files.items():
        (entry_dir / fname).write_bytes(data)
    for fname, data in (unreferenced or {}).items():
        (entry_dir / fname).write_bytes(data)
    group = {
        "child_paths": {
            fname: str(entry_dir / fname) for fname in files if fname not in set(omit_from_group)
        }
    }
    (entry_dir / f"__grp__{name}.json").write_text(json.dumps(group))
    return entry_dir


def _set_mtime_future(path: Path, seconds: float = 3600.0) -> None:
    future_ts = time.time() + seconds
    for child in path.iterdir():
        os.utime(child, (future_ts, future_ts))


def test_local_cache_elf_complete() -> None:
    good = _elf64()
    assert _local_cache._elf_complete(good)
    for cut in (0, 10, 63, 64, 100, len(good) - 1):
        assert not _local_cache._elf_complete(good[:cut])
    assert not _local_cache._elf_complete(b"\x00" * len(good))
    bad = bytearray(good)
    struct.pack_into("<Q", bad, len(good) - 64 + 32, 10**6)
    assert not _local_cache._elf_complete(bytes(bad))

    # Reject undersized ELF64 section-header records (< 64 bytes).
    bad_shentsize = bytearray(good)
    struct.pack_into("<H", bad_shentsize, 58, 40)
    assert not _local_cache._elf_complete(bytes(bad_shentsize))

    ph_good = _elf64_phdr_only()
    assert _local_cache._elf_complete(ph_good)
    assert not _local_cache._elf_complete(ph_good[:-1])
    ph_bad_entsize = bytearray(ph_good)
    struct.pack_into("<H", ph_bad_entsize, 54, 16)
    assert not _local_cache._elf_complete(bytes(ph_bad_entsize))


def test_local_cache_seed_copies_only_good_entries_and_respects_bounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shared, local = tmp_path / "shared", tmp_path / "local"
    local.mkdir()
    good = _make_triton_entry(shared, "GOOD", unreferenced={"stray.txt": b"ignore"})
    _make_triton_entry(shared, "EMPTYJSON", meta=b"")
    _make_triton_entry(shared, "BADJSON", meta=b'{"name": ')
    _make_triton_entry(shared, "EMPTYMETA", meta=b"{}")
    _make_triton_entry(shared, "EMPTYTARGET", meta=b'{"name": "k", "target": {}}')
    _make_triton_entry(shared, "MISSINGTARGET", meta=b'{"name": "k"}')
    _make_triton_entry(
        shared,
        "MISSINGPACK",
        meta=json.dumps(
            {"name": "k", "target": {"backend": "cuda", "arch": 100, "warp_size": 32}}
        ).encode(),
    )
    _make_triton_entry(
        shared,
        "UNICODEARCH",
        meta=json.dumps(
            {
                **_DEFAULT_TRITON_META_DICT,
                "target": {"backend": "cuda", "arch": "²", "warp_size": 32},
            }
        ).encode(),
    )
    _make_triton_entry(
        shared,
        "HUGEARCH",
        meta=json.dumps(
            {
                **_DEFAULT_TRITON_META_DICT,
                "target": {"backend": "cuda", "arch": "9" * 10000, "warp_size": 32},
            }
        ).encode(),
    )
    _make_triton_entry(
        shared,
        "WRONGBACKEND",
        meta=json.dumps(
            {
                **_DEFAULT_TRITON_META_DICT,
                "warp_size": 64,
                "target": {"backend": "hip", "arch": "gfx942", "warp_size": 64},
            }
        ).encode(),
    )
    _make_triton_entry(
        shared,
        "BADMETAKEY",
        meta=json.dumps({**_DEFAULT_TRITON_META_DICT, "1bad": 1}).encode(),
    )
    _make_triton_entry(shared, "NONUTF8_IR", extra={"k.ptx": b"\xff\xfe"})
    _make_triton_entry(shared, "BOMMETA", meta=b"\xef\xbb\xbf" + _DEFAULT_TRITON_META)
    _make_triton_entry(shared, "UTF16META", meta=_DEFAULT_TRITON_META.decode().encode("utf-16"))
    _make_triton_entry(
        shared,
        "UNKNOWNBACKEND",
        meta=_DEFAULT_TRITON_META.replace(b'"cuda"', b'"cdua"'),
    )
    _make_triton_entry(shared, "MIXEDSO", extra={"k.so": _elf64()})
    _make_triton_entry(
        shared,
        "NULL_INSTR",
        meta=json.dumps({**_DEFAULT_TRITON_META_DICT, "instrumentation_mode": None}).encode(),
    )
    _make_triton_entry(
        shared,
        "BAD_TENSORDESC",
        meta=json.dumps({**_DEFAULT_TRITON_META_DICT, "tensordesc_meta": True}).encode(),
    )
    _make_triton_entry(
        shared,
        "BAD_TENSORDESC_NULL",
        meta=json.dumps({**_DEFAULT_TRITON_META_DICT, "tensordesc_meta": None}).encode(),
    )
    _make_triton_entry(
        shared,
        "BAD_TENSORDESC_NONDICT",
        meta=json.dumps({**_DEFAULT_TRITON_META_DICT, "tensordesc_meta": [1]}).encode(),
    )
    _make_triton_entry(
        shared,
        "BAD_TENSORDESC_EMPTYDICT",
        meta=json.dumps({**_DEFAULT_TRITON_META_DICT, "tensordesc_meta": [{}]}).encode(),
    )
    _make_triton_entry(
        shared,
        "BAD_TENSORDESC_NONE_ELEM",
        meta=json.dumps({**_DEFAULT_TRITON_META_DICT, "tensordesc_meta": [None]}).encode(),
    )
    mm_dir = _make_triton_entry(shared, "MISMATCH_STEM")
    (mm_dir / "k.cubin").rename(mm_dir / "other.cubin")
    mm_grp = json.loads((mm_dir / "__grp__k.json").read_text())
    mm_grp["child_paths"]["other.cubin"] = str(mm_dir / "other.cubin")
    del mm_grp["child_paths"]["k.cubin"]
    (mm_dir / "__grp__k.json").write_text(json.dumps(mm_grp))
    extra_json_dir = _make_triton_entry(
        shared, "EXTRA_JSON", extra={"a.json": _DEFAULT_TRITON_META}
    )
    ej_grp = json.loads((extra_json_dir / "__grp__k.json").read_text())
    ej_grp["child_paths"] = {"a.json": str(extra_json_dir / "a.json"), **ej_grp["child_paths"]}
    (extra_json_dir / "__grp__k.json").write_text(json.dumps(ej_grp))
    _make_triton_entry(shared, "NESTEDJSON", meta=b"[" * 100_000)
    nested_grp = _make_triton_entry(shared, "NESTED_GROUP")
    (nested_grp / "__grp__k.json").write_bytes(b"[" * 100_000)
    _make_triton_entry(shared, "SHORTCUBIN", cubin=_elf64()[:150])
    missing = _make_triton_entry(shared, "MISSINGCHILD")
    (missing / "k.ptx").unlink()
    _make_triton_entry(shared, "NOCUBIN_MANIFEST", omit_from_group=("k.cubin",))
    _make_triton_entry(shared, "NOMETA_MANIFEST", omit_from_group=("k.json",))
    nogroup = _make_triton_entry(shared, "NOGROUP")
    (nogroup / "__grp__k.json").unlink()
    sym_entry = _make_triton_entry(shared, "SYMLINK_FILE")
    outside = tmp_path / "secret.txt"
    outside.write_text("do-not-copy")
    os.symlink(outside, sym_entry / "leak.txt")
    os.symlink(good, shared / "SYMLINK_DIR")
    (shared / "SOONLY").mkdir()
    (shared / "SOONLY" / "cuda_utils.so").write_bytes(_elf64())
    (shared / "tmp.pid_1_x").mkdir()
    (shared / ".trtllm.host.1.abc").mkdir()
    _set_mtime_future(_make_triton_entry(shared, "YOUNG"))

    now = time.time() + _LATER_S
    # Check each bad entry's classification individually.
    expected_bad = {
        "EMPTYJSON": _local_cache.INVALID,
        "BADJSON": _local_cache.INVALID,
        "EMPTYMETA": _local_cache.INVALID,
        "EMPTYTARGET": _local_cache.INVALID,
        "MISSINGTARGET": _local_cache.INVALID,
        "MISSINGPACK": _local_cache.INVALID,
        "UNICODEARCH": _local_cache.INVALID,
        "HUGEARCH": _local_cache.INVALID,
        "WRONGBACKEND": _local_cache.INVALID,
        "BADMETAKEY": _local_cache.INVALID,
        "NONUTF8_IR": _local_cache.INVALID,
        "BOMMETA": _local_cache.INVALID,
        "UTF16META": _local_cache.INVALID,
        "UNKNOWNBACKEND": _local_cache.INVALID,
        "MIXEDSO": _local_cache.INVALID,
        "NULL_INSTR": _local_cache.INVALID,
        "BAD_TENSORDESC": _local_cache.INVALID,
        "BAD_TENSORDESC_NULL": _local_cache.INVALID,
        "BAD_TENSORDESC_NONDICT": _local_cache.INVALID,
        "BAD_TENSORDESC_EMPTYDICT": _local_cache.INVALID,
        "BAD_TENSORDESC_NONE_ELEM": _local_cache.INVALID,
        "MISMATCH_STEM": _local_cache.INVALID,
        "EXTRA_JSON": _local_cache.INVALID,
        "NESTEDJSON": _local_cache.INVALID,
        "NESTED_GROUP": _local_cache.INVALID,
        "SHORTCUBIN": _local_cache.INVALID,
        "SYMLINK_FILE": _local_cache.INVALID,
        "MISSINGCHILD": _local_cache.INCOMPLETE,
        "NOCUBIN_MANIFEST": _local_cache.INCOMPLETE,
        "NOMETA_MANIFEST": _local_cache.INCOMPLETE,
        "NOGROUP": _local_cache.INCOMPLETE,
        "YOUNG": _local_cache.YOUNG,
    }
    for key, verdict in expected_bad.items():
        assert (
            _local_cache._read_entry(str(shared / key), str(local / key), min_age_s=60, now=now)
            == verdict
        ), key

    # An empty destination directory from a killed compile is seeded, not skipped as present.
    (local / "GOOD").mkdir()
    stats = _local_cache._seed(
        str(shared), str(local), min_age_s=60, now=now, free_space_reserve_bytes=0
    )
    assert stats == {"copied": 2, "present": 0, "young": 1, "incomplete": 4, "invalid": 28}
    # Valid empty and well-formed CUDA tensordesc_meta pass both cold read and pool link plan.
    valid_td_root = tmp_path / "valid_td"
    for td_name, td_val in (
        ("TD_EMPTY", []),
        (
            "TD_VALID",
            [
                {
                    "swizzle": 3,
                    "elem_size": 2,
                    "elem_type": 9,
                    "block_size": [64, 64],
                    "fp4_padded": False,
                }
            ],
        ),
    ):
        td_dir = _make_triton_entry(
            valid_td_root,
            td_name,
            meta=json.dumps({**_DEFAULT_TRITON_META_DICT, "tensordesc_meta": td_val}).encode(),
        )
        assert isinstance(_local_cache._read_entry(str(td_dir), str(local / td_name)), dict)
        assert _local_cache._prepare_link_plan(str(td_dir), str(local / td_name)) is not None
    # Malformed tensordesc_meta is also rejected on the pool-link validation path.
    assert (
        _local_cache._prepare_link_plan(str(shared / "BAD_TENSORDESC_EMPTYDICT"), str(local / "X"))
        is None
    )
    # Direct CUDA field limits and HIP branch coverage for _is_valid_tensordesc_meta.
    cuda_td = {
        "swizzle": 6,
        "elem_size": 2,
        "elem_type": 15,
        "block_size": [64, 64],
        "fp4_padded": False,
        "is_im2col": True,
    }
    hip_td = {
        "elem_bits": 16,
        "block_size": [64, 64],
        "interval_padding_pairs": [[32, 4]],
    }
    assert _local_cache._is_valid_tensordesc_meta("cuda", [cuda_td])
    assert not _local_cache._is_valid_tensordesc_meta("cuda", [{**cuda_td, "swizzle": 7}])
    assert not _local_cache._is_valid_tensordesc_meta("cuda", [{**cuda_td, "elem_type": 16}])
    assert not _local_cache._is_valid_tensordesc_meta("cuda", [{**cuda_td, "block_size": [64]}])
    assert not _local_cache._is_valid_tensordesc_meta(
        "cuda", [{**cuda_td, "is_im2col": False, "block_size": [2] * 6}]
    )
    assert _local_cache._is_valid_tensordesc_meta("hip", [hip_td])
    assert not _local_cache._is_valid_tensordesc_meta(
        "hip", [{**hip_td, "interval_padding_pairs": [[32]]}]
    )
    assert not _local_cache._is_valid_tensordesc_meta("hip", [{**hip_td, "block_size": [2] * 6}])
    assert sorted(p.name for p in local.iterdir()) == ["GOOD", "SOONLY"]
    for bad_key in (
        "EMPTYMETA",
        "EMPTYTARGET",
        "MISSINGPACK",
        "UNICODEARCH",
        "NONUTF8_IR",
        "NULL_INSTR",
        "MISMATCH_STEM",
        "EXTRA_JSON",
    ):
        assert not (local / bad_key).exists()
    assert not (local / "GOOD" / "stray.txt").exists()
    group = json.loads((local / "GOOD" / "__grp__k.json").read_text())
    for fname, path in group["child_paths"].items():
        assert path == str(local / "GOOD" / fname)
        assert Path(path).read_bytes() == (good / fname).read_bytes()

    # Verify seeded entry satisfies Triton's real CompiledKernel hit constructor when installed.
    try:
        from triton.compiler.compiler import CompiledKernel
    except ImportError:
        CompiledKernel = None
    if CompiledKernel is not None:
        ck = CompiledKernel(SimpleNamespace(), group["child_paths"], "0" * 64)
        assert ck.name == "k" and ck.packed_metadata == (4, 1, 0)

    again = _local_cache._seed(
        str(shared), str(local), min_age_s=60, now=now, free_space_reserve_bytes=0
    )
    assert again["copied"] == 0 and again["present"] == 2
    assert _local_cache._seed(str(tmp_path / "nope"), str(local))["missing"] == 1

    # Oversized JSON (>1 MiB) and oversized valid payload are per-key outcomes; later small keys seed.
    perkey_src, perkey_dst = tmp_path / "perkey_src", tmp_path / "perkey_dst"
    perkey_dst.mkdir()
    _make_triton_entry(
        perkey_src,
        "A_BIG_JSON",
        meta=json.dumps(
            {**_DEFAULT_TRITON_META_DICT, "pad": "x" * (_local_cache._MAX_MANIFEST_BYTES + 64)}
        ).encode(),
    )
    _make_triton_entry(perkey_src, "B_TOO_BIG_PAYLOAD", extra={"k.llir": b"a" * 32768})
    _make_triton_entry(
        perkey_src,
        "C_SMALL_WITH_HUGE_STRAY",
        unreferenced={"huge_stray.bin": b"0" * (2 * 1024 * 1024)},
    )
    read_paths: list[str] = []
    real_open = builtins.open

    def _spy_open(path: str | os.PathLike[str], *args: Any, **kwargs: Any) -> Any:
        read_paths.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(_local_cache, "open", _spy_open, raising=False)
    pk_stats = _local_cache._seed(
        str(perkey_src),
        str(perkey_dst),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        max_bytes=8192,
    )
    monkeypatch.delattr(_local_cache, "open", raising=False)
    assert (
        pk_stats["copied"] == 1 and pk_stats["invalid"] == 1 and pk_stats.get("budget_capped") == 1
    )
    assert (perkey_dst / "C_SMALL_WITH_HUGE_STRAY" / "__grp__k.json").is_file()
    assert not any("huge_stray.bin" in p for p in read_paths)
    assert not any("B_TOO_BIG_PAYLOAD/k.llir" in p for p in read_paths)

    # Filesystem ETIMEDOUT on one key does not end the seed pass as time_capped.
    to_src, to_dst = tmp_path / "to_src", tmp_path / "to_dst"
    to_dst.mkdir()
    _make_triton_entry(to_src, "T1_TIMEOUT")
    _make_triton_entry(to_src, "T2_OK")
    real_lstat_seed = os.lstat

    def _timeout_first_lstat(path: str | os.PathLike[str], *a: Any, **kw: Any) -> os.stat_result:
        if str(path) == str(to_src / "T1_TIMEOUT"):
            raise OSError(errno.ETIMEDOUT, "nfs read timeout")
        return real_lstat_seed(path, *a, **kw)

    monkeypatch.setattr(os, "lstat", _timeout_first_lstat)
    to_stats = _local_cache._seed(
        str(to_src), str(to_dst), min_age_s=0, now=now, free_space_reserve_bytes=0
    )
    monkeypatch.setattr(os, "lstat", real_lstat_seed)
    assert to_stats["copied"] == 1 and to_stats["invalid"] == 1 and not to_stats.get("time_capped")
    assert (to_dst / "T2_OK" / "__grp__k.json").is_file()

    # Provenance-keyed hard-link pool deduplicates payloads, charges manifests, and enforces cap.
    pool_src = tmp_path / "pool_src"
    pool_budget_root = tmp_path / "pool_root"
    pool_dir = pool_budget_root / ".seed"
    slot0 = pool_budget_root / "worker-0" / "triton"
    slot1 = pool_budget_root / "worker-1" / "triton"
    slot0.mkdir(parents=True)
    slot1.mkdir(parents=True)
    for pkey in ("P1", "P2", "P3"):
        _make_triton_entry(pool_src, pkey, extra={"k.llir": b"a" * 4096})
    # Compute exact destination serialized size for P1 so budget checks are path-length exact.
    p1_slot_entry = _local_cache._read_entry(str(pool_src / "P1"), str(slot0 / "P1"), min_age_s=0)
    assert isinstance(p1_slot_entry, dict)
    p1_dst_size = sum(len(b) for b in p1_slot_entry.values())
    p1_man_size = len(p1_slot_entry["__grp__k.json"])
    budget = p1_dst_size * 2 + p1_man_size * 5
    s0 = _local_cache._seed(
        str(pool_src),
        str(slot0),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(pool_dir),
        budget_root=str(pool_budget_root),
        max_bytes=budget,
    )
    assert s0["copied"] == 2 and s0["linked"] == 2 and s0.get("budget_capped") == 1
    assert sorted(p.name for p in slot0.iterdir()) == ["P1", "P2"]
    s1 = _local_cache._seed(
        str(pool_src),
        str(slot1),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(pool_dir),
        budget_root=str(pool_budget_root),
        max_bytes=budget,
    )
    assert s1["copied"] == 2 and s1["linked"] == 2 and s1.get("budget_capped") == 1
    assert sorted(p.name for p in slot1.iterdir()) == ["P1", "P2"]
    total_unique = _local_cache._node_cache_bytes(str(pool_dir), str(slot0), str(pool_budget_root))
    assert total_unique is not None and total_unique <= budget
    p1_pool = next(pool_dir.glob("P1.*"))
    assert (
        os.stat(slot0 / "P1" / "k.cubin").st_ino
        == os.stat(slot1 / "P1" / "k.cubin").st_ino
        == os.stat(p1_pool / "k.cubin").st_ino
    )
    g0 = json.loads((slot0 / "P1" / "__grp__k.json").read_text())
    g1 = json.loads((slot1 / "P1" / "__grp__k.json").read_text())
    assert g0["child_paths"]["k.cubin"] == str(slot0 / "P1" / "k.cubin")
    assert g1["child_paths"]["k.cubin"] == str(slot1 / "P1" / "k.cubin")

    # Tight cap: when pool + slot0 fill max_bytes, slot1's manifest cannot push usage above cap.
    tight_root = tmp_path / "tight_root"
    tight_pool = tight_root / ".seed"
    tight_s0 = tight_root / "worker-0" / "triton"
    tight_s1 = tight_root / "worker-1" / "triton"
    tight_s0.mkdir(parents=True)
    tight_s1.mkdir(parents=True)
    tight_src = tmp_path / "tight_src"
    _make_triton_entry(tight_src, "T0", extra={"k.llir": b"a" * 2048})
    t0_entry = _local_cache._read_entry(str(tight_src / "T0"), str(tight_s0 / "T0"), min_age_s=0)
    assert isinstance(t0_entry, dict)
    t0_exact = sum(len(b) for b in t0_entry.values())
    t0_man = len(t0_entry["__grp__k.json"])
    tight_cap = t0_exact + t0_man + 64  # Fits slot0 + pool manifest, not slot1 manifest.
    ts0 = _local_cache._seed(
        str(tight_src),
        str(tight_s0),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(tight_pool),
        budget_root=str(tight_root),
        max_bytes=tight_cap,
    )
    ts1 = _local_cache._seed(
        str(tight_src),
        str(tight_s1),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(tight_pool),
        budget_root=str(tight_root),
        max_bytes=tight_cap,
    )
    tight_used = _local_cache._node_cache_bytes(str(tight_pool), str(tight_s0), str(tight_root))
    assert ts0["copied"] == 1 and ts1["copied"] == 0 and ts1.get("budget_capped") == 1
    assert tight_used is not None and tight_used <= tight_cap

    # Different shared root with same key name never reuses first root's pooled bytes.
    prov_root = tmp_path / "prov_root"
    prov_pool = prov_root / ".seed"
    prov_s0 = prov_root / "worker-0" / "triton"
    prov_s1 = prov_root / "worker-1" / "triton"
    prov_s0.mkdir(parents=True)
    prov_s1.mkdir(parents=True)
    src_a, src_b = tmp_path / "src_a", tmp_path / "src_b"
    _make_triton_entry(src_a, "SAMEKEY", extra={"k.ptx": b"ptx-from-A"})
    _make_triton_entry(src_b, "SAMEKEY", extra={"k.ptx": b"ptx-from-B"})
    _local_cache._seed(
        str(src_a),
        str(prov_s0),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(prov_pool),
        budget_root=str(prov_root),
    )
    _local_cache._seed(
        str(src_b),
        str(prov_s1),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(prov_pool),
        budget_root=str(prov_root),
    )
    assert (prov_s0 / "SAMEKEY" / "k.ptx").read_bytes() == b"ptx-from-A"
    assert (prov_s1 / "SAMEKEY" / "k.ptx").read_bytes() == b"ptx-from-B"

    # Unlinked old pool generation at cap can be retired cleanly for an equal-size replacement.
    shutil.rmtree(prov_s0 / "SAMEKEY")
    shutil.rmtree(prov_s1 / "SAMEKEY")
    shutil.rmtree(src_a)
    _make_triton_entry(src_a, "SAMEKEY", extra={"k.ptx": b"ptx-from-A2"})
    a2_entry = _local_cache._read_entry(
        str(src_a / "SAMEKEY"), str(prov_s0 / "SAMEKEY"), min_age_s=0
    )
    assert isinstance(a2_entry, dict)
    a2_size = sum(len(b) for b in a2_entry.values())
    prov_s2 = prov_root / "worker-2" / "triton"
    prov_s2.mkdir(parents=True)
    # Remove src_b's pool entry so only src_a's old generation fills the cap.
    for old_b in list(prov_pool.glob("SAMEKEY.*")):
        if (old_b / "k.ptx").read_bytes() == b"ptx-from-B":
            shutil.rmtree(old_b)
    rep = _local_cache._seed(
        str(src_a),
        str(prov_s2),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(prov_pool),
        budget_root=str(prov_root),
        max_bytes=a2_size + 128,
    )
    assert rep["copied"] == 1 and (prov_s2 / "SAMEKEY" / "k.ptx").read_bytes() == b"ptx-from-A2"

    # Corrupted pooled binary is rejected and slot2 still installs a valid copy from src.
    (p1_pool / "k.cubin").write_bytes(b"\x00")
    slot2 = pool_budget_root / "worker-2" / "triton"
    slot2.mkdir(parents=True)
    s2 = _local_cache._seed(
        str(pool_src),
        str(slot2),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(pool_dir),
        budget_root=str(pool_budget_root),
        max_bytes=budget * 3,
    )
    assert s2["copied"] == 3 and _local_cache._elf_complete((slot2 / "P1" / "k.cubin").read_bytes())

    # Unsupported hard links still seed slot0 without wasting pool space under shared cap.
    nl_root = tmp_path / "nl_root"
    nl_pool = nl_root / ".seed"
    nl_slot0 = nl_root / "worker-0" / "triton"
    nl_slot1 = nl_root / "worker-1" / "triton"
    nl_slot0.mkdir(parents=True)
    nl_slot1.mkdir(parents=True)
    nl_entry = _local_cache._read_entry(str(pool_src / "P1"), str(nl_slot0 / "P1"), min_age_s=0)
    assert isinstance(nl_entry, dict)
    nl_exact = sum(len(b) for b in nl_entry.values())
    nl_cap = nl_exact + len(nl_entry["__grp__k.json"]) + 128
    real_link = os.link
    link_calls = [0]

    def _unsupported_link(*_a: Any, **_kw: Any) -> None:
        link_calls[0] += 1
        raise OSError(errno.EOPNOTSUPP, "no hard links")

    monkeypatch.setattr(os, "link", _unsupported_link)
    s_nl0 = _local_cache._seed(
        str(pool_src),
        str(nl_slot0),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(nl_pool),
        budget_root=str(nl_root),
        max_bytes=nl_cap,
    )
    s_nl1 = _local_cache._seed(
        str(pool_src),
        str(nl_slot1),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(nl_pool),
        budget_root=str(nl_root),
        max_bytes=nl_cap,
    )
    monkeypatch.setattr(os, "link", real_link)
    assert link_calls[0] >= 1
    assert s_nl0["copied"] == 1 and s_nl0.get("budget_capped") == 1
    assert s_nl1["copied"] == 0 and s_nl1.get("budget_capped") == 1
    assert list(nl_pool.iterdir()) == []
    g_nl = json.loads((nl_slot0 / "P1" / "__grp__k.json").read_text())
    assert g_nl["child_paths"]["k.cubin"] == str(nl_slot0 / "P1" / "k.cubin")

    # Hidden staging debris is counted; unreadable peer slot or unusable .seed fails closed.
    hidden_stage = nl_slot0 / ".trtllm.crashed.1"
    hidden_stage.mkdir()
    (hidden_stage / "orphan.bin").write_bytes(b"z" * 1024)
    with_hidden = _local_cache._node_cache_bytes(str(nl_pool), str(nl_slot0), str(nl_root))
    assert with_hidden == nl_exact + 1024

    bad_pool_root = tmp_path / "bad_pool_root"
    bad_pool_root.mkdir()
    (bad_pool_root / ".seed").write_text("not-a-dir")
    bad_slot = bad_pool_root / "worker-0" / "triton"
    bad_slot.mkdir(parents=True)
    bad_pool_stats = _local_cache._seed(
        str(pool_src),
        str(bad_slot),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(bad_pool_root / ".seed"),
        budget_root=str(bad_pool_root),
    )
    assert bad_pool_stats.get("seed_unavailable") == 1 and bad_pool_stats["copied"] == 0

    # Unopenable .seed.lock (directory) fails closed without counting source keys invalid.
    bad_lock_root = tmp_path / "bad_lock_root"
    (bad_lock_root / _local_cache._SEED_LOCK_FILE).mkdir(parents=True)
    bad_lock_slot = bad_lock_root / "worker-0" / "triton"
    bad_lock_slot.mkdir(parents=True)
    bad_lock_stats = _local_cache._seed(
        str(pool_src),
        str(bad_lock_slot),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(bad_lock_root / ".seed"),
        budget_root=str(bad_lock_root),
    )
    assert (
        bad_lock_stats.get("seed_unavailable") == 1
        and bad_lock_stats["copied"] == 0
        and bad_lock_stats["invalid"] == 0
    )

    real_listdir_seed = os.listdir

    def _deny_peer_slot(path: str | os.PathLike[str]) -> list[str]:
        if str(path) == str(nl_slot1):
            raise PermissionError(errno.EACCES, "unreadable peer slot")
        return real_listdir_seed(path)

    monkeypatch.setattr(os, "listdir", _deny_peer_slot)
    assert (
        _local_cache._node_cache_bytes(str(nl_pool), str(nl_slot0), str(nl_root))
        == _local_cache._INVENTORY_ERROR
    )
    monkeypatch.setattr(os, "listdir", real_listdir_seed)

    # A vanished peer child during inventory defers only that candidate key, not the whole pass.
    van_src = tmp_path / "van_src"
    van_root = tmp_path / "van_root"
    van_pool = van_root / ".seed"
    van_s0 = van_root / "worker-0" / "triton"
    van_s1 = van_root / "worker-1" / "triton"
    van_s0.mkdir(parents=True)
    van_s1.mkdir(parents=True)
    (van_s1 / "tmp.pid_9").mkdir()
    _make_triton_entry(van_src, "V1")
    _make_triton_entry(van_src, "V2")
    real_lstat_van = os.lstat
    vanish_once = [True]

    def _vanish_peer_tmp(path: str | os.PathLike[str], *a: Any, **kw: Any) -> os.stat_result:
        if vanish_once[0] and str(path) == str(van_s1 / "tmp.pid_9"):
            vanish_once[0] = False
            raise FileNotFoundError(errno.ENOENT, "peer renamed tmp away")
        return real_lstat_van(path, *a, **kw)

    monkeypatch.setattr(os, "lstat", _vanish_peer_tmp)
    van_stats = _local_cache._seed(
        str(van_src),
        str(van_s0),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(van_pool),
        budget_root=str(van_root),
    )
    monkeypatch.setattr(os, "lstat", real_lstat_van)
    assert van_stats["copied"] == 1 and (van_s0 / "V2" / "__grp__k.json").is_file()
    assert not van_stats.get("seed_unavailable")

    # Empty source and warm slot never enter _pool_lock even while .seed.lock is held.
    lock_file = str(pool_budget_root / _local_cache._SEED_LOCK_FILE)
    empty_src = tmp_path / "empty_src"
    empty_src.mkdir()
    warm_only_src = tmp_path / "warm_only_src"
    _make_triton_entry(warm_only_src, "P1")
    real_pool_lock = _local_cache._pool_lock
    with real_pool_lock(lock_file):
        monkeypatch.setattr(
            _local_cache,
            "_pool_lock",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected _pool_lock")),
        )
        em_stats = _local_cache._seed(
            str(empty_src),
            str(slot0),
            min_age_s=0,
            time_cap_s=60.0,
            now=now,
            free_space_reserve_bytes=0,
            pool_root=str(pool_dir),
            budget_root=str(pool_budget_root),
        )
        wm_stats = _local_cache._seed(
            str(warm_only_src),
            str(slot0),
            min_age_s=0,
            time_cap_s=60.0,
            now=now,
            free_space_reserve_bytes=0,
            pool_root=str(pool_dir),
            budget_root=str(pool_budget_root),
        )
        monkeypatch.setattr(_local_cache, "_pool_lock", real_pool_lock)
    assert em_stats["copied"] == 0 and not em_stats.get("time_capped")
    assert wm_stats["present"] == 1 and not wm_stats.get("time_capped")

    # Interrupted real pool retirement leaves bytes counted until the locked sweep reclaims it,
    # and an interrupted sweep preserves stale mtime so the next sweep finishes removing children.
    staged_old = pool_dir / ".trtllm.paused.1"
    staged_old.mkdir()
    for idx in range(4):
        (staged_old / f"f{idx}.bin").write_bytes(b"q" * 256)
    old_ts = now - _local_cache.STALE_TMP_AGE_S - 10.0
    os.utime(staged_old, (old_ts, old_ts))

    ret_src = pool_dir / "RETIRE_ME.deadbeef1234"
    ret_src.mkdir()
    (ret_src / "k.cubin").write_bytes(b"r" * 2048)
    before_names = {p.name for p in pool_dir.iterdir()}
    real_rmtree = _local_cache.shutil.rmtree
    monkeypatch.setattr(_local_cache.shutil, "rmtree", lambda *_a, **_kw: None)
    with _local_cache._pool_lock(lock_file):
        _local_cache._retire_pool_dirs(str(pool_dir), [(str(ret_src), 2048)])
    monkeypatch.setattr(_local_cache.shutil, "rmtree", real_rmtree)
    leftover_names = {p.name for p in pool_dir.iterdir()} - before_names
    assert len(leftover_names) == 1
    retired_leftover = pool_dir / next(iter(leftover_names))
    os.utime(retired_leftover, (old_ts, old_ts))
    bytes_before_sweep = _local_cache._node_cache_bytes(
        str(pool_dir), str(slot0), str(pool_budget_root)
    )
    assert isinstance(bytes_before_sweep, int)

    with _local_cache._pool_lock(lock_file):
        _local_cache._sweep_pool_temps_if_uncontended(str(pool_dir), lock_file, now)
    assert staged_old.exists() and retired_leftover.exists()

    # Expire deadline right after the first unlink; remaining files stay and stale mtime is kept.
    fake_now = [0.0]
    unlinks = [0]
    real_unlink = os.unlink

    def _expire_after_first_unlink(path: str | os.PathLike[str]) -> None:
        real_unlink(path)
        unlinks[0] += 1
        fake_now[0] = 2.0

    monkeypatch.setattr(_local_cache.time, "monotonic", lambda: fake_now[0])
    monkeypatch.setattr(os, "unlink", _expire_after_first_unlink)
    _local_cache._sweep_pool_temps_if_uncontended(str(pool_dir), lock_file, now, deadline=1.0)
    monkeypatch.setattr(os, "unlink", real_unlink)
    monkeypatch.setattr(_local_cache.time, "monotonic", time.monotonic)
    assert unlinks[0] == 1
    assert staged_old.exists() or retired_leftover.exists()

    _local_cache._sweep_pool_temps_if_uncontended(str(pool_dir), lock_file, now)
    assert not staged_old.exists() and not retired_leftover.exists()
    bytes_after_sweep = _local_cache._node_cache_bytes(
        str(pool_dir), str(slot0), str(pool_budget_root)
    )
    assert isinstance(bytes_after_sweep, int) and bytes_after_sweep <= bytes_before_sweep - 2048

    # Alias switch or same-path key replacement between provenance check and read never promotes B as A.
    sw_a, sw_b = tmp_path / "sw_a", tmp_path / "sw_b"
    _make_triton_entry(sw_a, "SWKEY", extra={"k.ptx": b"ptx-A"})
    _make_triton_entry(sw_b, "SWKEY", extra={"k.ptx": b"ptx-B"})
    sw_alias = tmp_path / "sw_alias"
    os.symlink(sw_a, sw_alias)
    sw_root = tmp_path / "sw_root"
    sw_pool = sw_root / ".seed"
    sw_s0 = sw_root / "worker-0" / "triton"
    sw_s1 = sw_root / "worker-1" / "triton"
    sw_s0.mkdir(parents=True)
    sw_s1.mkdir(parents=True)
    real_read_sw = _local_cache._read_entry
    switched = [False]

    def _switch_alias_before_read(*a: Any, **kw: Any) -> Any:
        if not switched[0]:
            switched[0] = True
            sw_alias.unlink()
            os.symlink(sw_b, sw_alias)
        return real_read_sw(*a, **kw)

    monkeypatch.setattr(_local_cache, "_read_entry", _switch_alias_before_read)
    _local_cache._seed(
        str(sw_alias),
        str(sw_s0),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(sw_pool),
        budget_root=str(sw_root),
    )
    monkeypatch.setattr(_local_cache, "_read_entry", real_read_sw)
    assert (sw_s0 / "SWKEY" / "k.ptx").read_bytes() == b"ptx-A"

    # Same-path replacement between provenance snapshot and read leaves a clean miss.
    rep_dir = tmp_path / "rep_same_path"
    _make_triton_entry(rep_dir, "RKEY", extra={"k.ptx": b"v1"})
    replaced = [False]

    def _replace_same_path_before_read(*a: Any, **kw: Any) -> Any:
        if not replaced[0]:
            replaced[0] = True
            shutil.rmtree(rep_dir / "RKEY")
            _make_triton_entry(rep_dir, "RKEY", extra={"k.ptx": b"v2-replaced"})
        return real_read_sw(*a, **kw)

    monkeypatch.setattr(_local_cache, "_read_entry", _replace_same_path_before_read)
    rep_st = _local_cache._seed(
        str(rep_dir),
        str(sw_s1),
        min_age_s=0,
        now=now,
        free_space_reserve_bytes=0,
        pool_root=str(sw_pool),
        budget_root=str(sw_root),
    )
    monkeypatch.setattr(_local_cache, "_read_entry", real_read_sw)
    assert rep_st["copied"] == 0 and not (sw_s1 / "RKEY").exists()
    assert not list(sw_pool.glob("RKEY.*"))

    # _pool_lock unlocks via LOCK_UN so a forked child cannot keep the lock held.
    fork_lock_code = (
        _LOAD_LOCAL_CACHE
        + "import fcntl\n"
        + "lock_path = sys.argv[2]\n"
        + "r_fd, w_fd = os.pipe()\n"
        + "with mod._pool_lock(lock_path):\n"
        + "    pid = os.fork()\n"
        + "    if pid == 0:\n"
        + "        os.close(w_fd)\n"
        + "        os.read(r_fd, 1)\n"
        + "        os._exit(0)\n"
        + "    os.close(r_fd)\n"
        + "try:\n"
        + "    # Parent exited _pool_lock; a fresh fd must acquire LOCK_NB while child is alive.\n"
        + "    fd2 = os.open(lock_path, os.O_CREAT | os.O_WRONLY, 0o600)\n"
        + "    try:\n"
        + "        fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        + "        fcntl.flock(fd2, fcntl.LOCK_UN)\n"
        + "    finally:\n"
        + "        os.close(fd2)\n"
        + "finally:\n"
        + "    os.write(w_fd, b'x')\n"
        + "    os.close(w_fd)\n"
        + "    _, st = os.waitpid(pid, 0)\n"
        + "    assert os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0\n"
    )
    fl_proc = subprocess.run(
        [sys.executable, "-c", fork_lock_code, str(Path(_local_cache.__file__)), lock_file],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert fl_proc.returncode == 0, fl_proc.stderr

    # Time cap covers initial os.listdir() and stops before reading present keys.
    ticks = iter([0.0, 2.0])
    monkeypatch.setattr(_local_cache.time, "monotonic", lambda: next(ticks, 2.0))
    capped_list = _local_cache._seed(
        str(shared), str(local), min_age_s=60, time_cap_s=1.0, now=now, free_space_reserve_bytes=0
    )
    assert capped_list.get("time_capped") == 1 and capped_list["copied"] == 0

    # Free-space reserve stops seeding when low or when statvfs fails.
    low_dst = tmp_path / "low_dst"
    low_dst.mkdir()
    monkeypatch.setattr(_local_cache.time, "monotonic", time.monotonic)
    monkeypatch.setattr(os, "statvfs", lambda _p: SimpleNamespace(f_bavail=1, f_frsize=4096))
    low = _local_cache._seed(
        str(shared), str(low_dst), min_age_s=60, now=now, free_space_reserve_bytes=1024 * 1024
    )
    assert low.get("disk_low") == 1 and low["copied"] == 0
    monkeypatch.setattr(
        os, "statvfs", lambda _p: (_ for _ in ()).throw(OSError(errno.EIO, "statvfs failed"))
    )
    assert not _local_cache._has_free_space(str(low_dst), 1, 1024)

    # ENOSPC during install stops immediately with disk_full rather than counting invalid.
    good_only = tmp_path / "good_only"
    _make_triton_entry(good_only, "G1")
    _make_triton_entry(good_only, "G2")
    full_dst = tmp_path / "full_dst"
    full_dst.mkdir()
    install_calls = [0]

    def _enospc_install(*_a: object, **_kw: object) -> bool:
        install_calls[0] += 1
        raise OSError(errno.ENOSPC, "no space")

    monkeypatch.setattr(_local_cache, "_install_entry", _enospc_install)
    full = _local_cache._seed(
        str(good_only), str(full_dst), min_age_s=60, now=now, free_space_reserve_bytes=0
    )
    assert full.get("disk_full") == 1 and full["invalid"] == 0 and install_calls[0] == 1


def test_local_cache_publish_write_once_and_repairs_stale_empty_dst(tmp_path: Path) -> None:
    local, target = tmp_path / "local", tmp_path / "shared"
    _make_triton_entry(local, "A", unreferenced={"extra.bin": b"unreferenced"})
    _make_triton_entry(local, "B")
    _make_triton_entry(local, "EMPTY_OLD")
    _make_triton_entry(local, "EMPTY_YOUNG")
    inflight = _make_triton_entry(local, "INFLIGHT")
    (inflight / "__grp__k.json").unlink()
    _set_mtime_future(_make_triton_entry(local, "JUSTNOW"))
    target.mkdir()
    (target / "B").mkdir()
    (target / "B" / "marker").write_text("theirs")
    (target / "EMPTY_OLD").mkdir()
    (target / "EMPTY_YOUNG").mkdir()
    young_ts = time.time() + _LATER_S - 5.0
    os.utime(target / "EMPTY_YOUNG", (young_ts, young_ts))

    done: set[str] = set()
    now = time.time() + _LATER_S
    assert _local_cache._publish_pass(str(local), str(target), done, now=now) == 2
    assert (target / "B" / "marker").read_text() == "theirs"
    assert (target / "EMPTY_OLD" / "__grp__k.json").is_file()
    assert list((target / "EMPTY_YOUNG").iterdir()) == []
    assert "EMPTY_YOUNG" not in done
    assert not (target / "A" / "extra.bin").exists()
    assert not (target / "INFLIGHT").exists() and not (target / "JUSTNOW").exists()
    assert {"A", "B", "EMPTY_OLD"} <= done
    assert not ({"INFLIGHT", "JUSTNOW", "EMPTY_YOUNG"} & done)
    group = json.loads((target / "A" / "__grp__k.json").read_text())
    assert all(p.startswith(str(target / "A") + os.sep) for p in group["child_paths"].values())
    assert not [p for p in target.iterdir() if p.name.startswith(".")]
    assert _local_cache._publish_pass(str(local), str(target), done, now=now) == 0


def test_local_cache_publish_errors_unreadable_key_and_stale_temp_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    local, target, seeded = tmp_path / "local", tmp_path / "shared", tmp_path / "seeded"
    seeded.mkdir()
    target.mkdir()
    _make_triton_entry(local, "A")
    _make_triton_entry(local, "B")
    _make_triton_entry(local, "UNREADABLE")
    (target / "UNREADABLE").mkdir()

    # One unreadable shared key directory is treated as occupied and never blocks other keys.
    real_listdir = os.listdir

    def _guarded_listdir(path: str | os.PathLike[str]) -> list[str]:
        if str(path) == str(target / "UNREADABLE"):
            raise PermissionError(errno.EACCES, "denied")
        return real_listdir(path)

    monkeypatch.setattr(os, "listdir", _guarded_listdir)

    real_rename = os.rename
    err: list[OSError | None] = [OSError(errno.EIO, "transient I/O error")]

    def _flaky_rename(src: str, dst: str) -> None:
        if err[0] is not None:
            raise err[0]
        real_rename(src, dst)

    monkeypatch.setattr(os, "rename", _flaky_rename)
    now = time.time() + _LATER_S

    # _seed() counts non-ENOSPC I/O failure as invalid, not present.
    stats = _local_cache._seed(
        str(local), str(seeded), min_age_s=0, now=now, free_space_reserve_bytes=0
    )
    assert stats["invalid"] == 3 and stats["present"] == 0

    # Target-wide errno propagates so the publisher loop stops cleanly.
    err[0] = OSError(errno.EROFS, "read-only fs")
    with pytest.raises(OSError) as exc_info:
        _local_cache._publish_pass(str(local), str(target), set(), settle_s=0, now=now)
    assert exc_info.value.errno == errno.EROFS

    # Per-key transient EIO retries twice without logging and succeeds on recovery.
    capfd.readouterr()
    err[0] = OSError(errno.EIO, "transient I/O error")
    done: set[str] = set()
    failures: dict[str, int] = {}
    for _ in range(2):
        assert (
            _local_cache._publish_pass(
                str(local), str(target), done, settle_s=0, now=now, failures=failures
            )
            == 0
        )
        assert "A" not in done and "UNREADABLE" in done
    assert "giving up" not in capfd.readouterr().err
    err[0] = None
    assert (
        _local_cache._publish_pass(
            str(local), str(target), done, settle_s=0, now=now, failures=failures
        )
        == 2
    )
    assert {"A", "B", "UNREADABLE"} <= done

    # Exhausting _MAX_PUBLISH_FAILURES logs once and marks the key done.
    _make_triton_entry(local, "C")
    err[0] = OSError(errno.EIO, "persistent key error")
    capfd.readouterr()
    for _ in range(_local_cache._MAX_PUBLISH_FAILURES):
        assert (
            _local_cache._publish_pass(
                str(local), str(target), done, settle_s=0, now=now, failures=failures
            )
            == 0
        )
    assert "C" in done
    assert "giving up on publishing C" in capfd.readouterr().err
    err[0] = None
    assert (
        _local_cache._publish_pass(
            str(local), str(target), done, settle_s=0, now=now, failures=failures
        )
        == 0
    )
    assert not (target / "C").exists()

    # Transient EIO from os.makedirs on a not-yet-created target retries on the next pass.
    fresh_local, fresh_target = tmp_path / "fresh_local", tmp_path / "fresh_target"
    _make_triton_entry(fresh_local, "MK_KEY")
    real_makedirs = os.makedirs
    fail_mkdir = [True]

    def _flaky_makedirs(name: str | os.PathLike[str], *args: Any, **kwargs: Any) -> None:
        if fail_mkdir[0] and str(name).startswith(str(fresh_target)):
            fail_mkdir[0] = False
            raise OSError(errno.EIO, "transient mkdir EIO")
        real_makedirs(name, *args, **kwargs)

    monkeypatch.setattr(os, "makedirs", _flaky_makedirs)
    fresh_done: set[str] = set()
    fresh_failures: dict[str, int] = {}
    assert (
        _local_cache._publish_pass(
            str(fresh_local),
            str(fresh_target),
            fresh_done,
            settle_s=0,
            now=now,
            failures=fresh_failures,
        )
        == 0
    )
    assert "MK_KEY" not in fresh_done
    assert (
        _local_cache._publish_pass(
            str(fresh_local),
            str(fresh_target),
            fresh_done,
            settle_s=0,
            now=now,
            failures=fresh_failures,
        )
        == 1
    )
    assert (fresh_target / "MK_KEY" / "__grp__k.json").is_file()
    monkeypatch.setattr(os, "makedirs", real_makedirs)

    # Transient ETIMEDOUT/ESTALE on dst defers without marking occupied or clobbering young dirs.
    _make_triton_entry(local, "TIMEOUT_KEY")
    _make_triton_entry(local, "STALE_EMPTY")
    _make_triton_entry(local, "YOUNG_ESTALE")
    (target / "STALE_EMPTY").mkdir()
    (target / "YOUNG_ESTALE").mkdir()
    young_ts = now - 1.0
    os.utime(target / "YOUNG_ESTALE", (young_ts, young_ts))

    real_lstat = os.lstat
    fail_timeout = [True]
    fail_young = [True]
    fail_stale_list = [True]

    def _flaky_lstat(path: str | os.PathLike[str], *args: Any, **kwargs: Any) -> os.stat_result:
        if fail_timeout[0] and str(path) == str(target / "TIMEOUT_KEY"):
            fail_timeout[0] = False
            raise OSError(errno.ETIMEDOUT, "transient lstat timeout")
        if fail_young[0] and str(path) == str(target / "YOUNG_ESTALE"):
            fail_young[0] = False
            raise OSError(errno.ESTALE, "transient estale")
        return real_lstat(path, *args, **kwargs)

    def _flaky_listdir2(path: str | os.PathLike[str]) -> list[str]:
        if fail_stale_list[0] and str(path) == str(target / "STALE_EMPTY"):
            fail_stale_list[0] = False
            raise OSError(errno.ESTALE, "transient listdir estale")
        return _guarded_listdir(path)

    monkeypatch.setattr(os, "lstat", _flaky_lstat)
    monkeypatch.setattr(os, "listdir", _flaky_listdir2)
    assert (
        _local_cache._publish_pass(
            str(local), str(target), done, settle_s=0, now=now, failures=failures
        )
        == 0
    )
    assert not ({"TIMEOUT_KEY", "STALE_EMPTY", "YOUNG_ESTALE"} & done)
    assert list((target / "YOUNG_ESTALE").iterdir()) == []
    assert (
        _local_cache._publish_pass(
            str(local), str(target), done, settle_s=0, now=now, failures=failures
        )
        == 2
    )
    assert (target / "TIMEOUT_KEY" / "__grp__k.json").is_file()
    assert (target / "STALE_EMPTY" / "__grp__k.json").is_file()
    assert list((target / "YOUNG_ESTALE").iterdir()) == []
    monkeypatch.setattr(os, "lstat", real_lstat)
    monkeypatch.setattr(os, "listdir", _guarded_listdir)

    # A key that starts INVALID is re-evaluated and published once Triton repairs it.
    bad_then_good = _make_triton_entry(local, "REPAIRED_INVALID", meta=b"{}")
    invalid_markers: dict[str, _local_cache._KeyMarker] = {}
    assert (
        _local_cache._publish_pass(
            str(local),
            str(target),
            done,
            settle_s=0,
            now=now,
            failures=failures,
            invalid_markers=invalid_markers,
        )
        == 0
    )
    assert "REPAIRED_INVALID" not in done and "REPAIRED_INVALID" in invalid_markers
    (bad_then_good / "k.json").write_bytes(_DEFAULT_TRITON_META)
    assert (
        _local_cache._publish_pass(
            str(local),
            str(target),
            done,
            settle_s=0,
            now=now,
            failures=failures,
            invalid_markers=invalid_markers,
        )
        == 1
    )
    assert (target / "REPAIRED_INVALID" / "__grp__k.json").is_file()

    # Transient staging ENOSPC on one key retries per-key and still publishes other keys.
    _make_triton_entry(local, "BIG_ENOSPC")
    _make_triton_entry(local, "SMALL_OK")
    real_install_p = _local_cache._install_entry

    def _enospc_on_big(files: Mapping[str, bytes], dst_root: str, key: str) -> bool:
        if key == "BIG_ENOSPC":
            raise OSError(errno.ENOSPC, "staging quota overlap")
        return real_install_p(files, dst_root, key)

    monkeypatch.setattr(_local_cache, "_install_entry", _enospc_on_big)
    assert (
        _local_cache._publish_pass(
            str(local), str(target), done, settle_s=0, now=now, failures=failures
        )
        == 1
    )
    assert (target / "SMALL_OK" / "__grp__k.json").is_file()
    assert "BIG_ENOSPC" not in done
    done.add("BIG_ENOSPC")
    monkeypatch.setattr(_local_cache, "_install_entry", real_install_p)

    # Replacing k.cubin during a publish read (with real invalid_markers dict) quarantines the group.
    race_dir = _make_triton_entry(local, "MIDREAD_RACE")
    race_invalid: dict[str, _local_cache._KeyMarker] = {}
    real_open_race = builtins.open
    swapped = [False]

    def _swap_during_manifest_open(path: str | os.PathLike[str], *a: Any, **kw: Any) -> Any:
        if not swapped[0] and str(path) == str(race_dir / "__grp__k.json"):
            swapped[0] = True
            new_tmp = race_dir / "tmp.swap"
            new_tmp.write_bytes(_elf64(b"\x91" * 64))
            os.replace(new_tmp, race_dir / "k.cubin")
            future_ts = now - 1.0
            os.utime(race_dir / "k.cubin", (future_ts, future_ts))
        return real_open_race(path, *a, **kw)

    monkeypatch.setattr(_local_cache, "open", _swap_during_manifest_open, raising=False)
    assert (
        _local_cache._publish_pass(
            str(local),
            str(target),
            done,
            settle_s=5.0,
            now=now,
            failures=failures,
            invalid_markers=race_invalid,
        )
        == 0
    )
    monkeypatch.delattr(_local_cache, "open", raising=False)
    assert swapped[0] and "MIDREAD_RACE" in done
    assert not (target / "MIDREAD_RACE").exists()
    # Neither a later settled pass nor a settle_s=0 exit flush publishes the raced group.
    assert (
        _local_cache._publish_pass(
            str(local),
            str(target),
            done,
            settle_s=5.0,
            now=now + 10.0,
            failures=failures,
            invalid_markers=race_invalid,
        )
        == 0
    )
    assert (
        _local_cache._publish_pass(
            str(local),
            str(target),
            done,
            settle_s=0.0,
            now=now + 10.0,
            failures=failures,
            invalid_markers=race_invalid,
        )
        == 0
    )
    assert not (target / "MIDREAD_RACE").exists()

    # Replacing a standalone .so mid-read retries instead of quarantining it for the whole launch.
    so_race = local / "SO_RACE"
    so_race.mkdir()
    (so_race / "cuda_utils.so").write_bytes(_elf64(b"\x90" * 64))
    so_swapped = [False]

    def _swap_standalone_so(path: str | os.PathLike[str], *a: Any, **kw: Any) -> Any:
        if not so_swapped[0] and str(path) == str(so_race / "cuda_utils.so"):
            so_swapped[0] = True
            new_tmp = so_race / "tmp.so"
            new_tmp.write_bytes(_elf64(b"\x92" * 64))
            os.replace(new_tmp, so_race / "cuda_utils.so")
        return real_open_race(path, *a, **kw)

    monkeypatch.setattr(_local_cache, "open", _swap_standalone_so, raising=False)
    assert (
        _local_cache._publish_pass(
            str(local),
            str(target),
            done,
            settle_s=5.0,
            now=now,
            failures=failures,
            invalid_markers=race_invalid,
        )
        == 0
    )
    monkeypatch.delattr(_local_cache, "open", raising=False)
    assert so_swapped[0] and "SO_RACE" not in done
    assert (
        _local_cache._publish_pass(
            str(local),
            str(target),
            done,
            settle_s=5.0,
            now=now + 10.0,
            failures=failures,
            invalid_markers=race_invalid,
        )
        == 1
    )
    assert (target / "SO_RACE" / "cuda_utils.so").is_file()

    # A grouped file growing past its read limit mid-read also returns _CHANGED (quarantined).
    grow_dir = _make_triton_entry(local, "GROW_RACE")
    orig_st = os.lstat(grow_dir / "k.cubin")
    real_open_grow = builtins.open
    grew = [False]

    class _GrowingStream:
        def __init__(self, f: Any) -> None:
            self._f = f
            self._sent = False

        def fileno(self) -> int:
            return self._f.fileno()

        def read(self, n: int = -1) -> bytes:
            if not self._sent:
                self._sent = True
                return b"\x00" * (orig_st.st_size + 16)
            return b""

        def __enter__(self) -> "_GrowingStream":
            return self

        def __exit__(self, *args: object) -> None:
            self._f.close()

    def _open_growing(path: str | os.PathLike[str], *a: Any, **kw: Any) -> Any:
        f = real_open_grow(path, *a, **kw)
        if not grew[0] and str(path) == str(grow_dir / "k.cubin"):
            grew[0] = True
            return _GrowingStream(f)
        return f

    monkeypatch.setattr(_local_cache, "open", _open_growing, raising=False)
    data, status = _local_cache._read_stable_bounded(
        str(grow_dir / "k.cubin"), orig_st.st_size, orig_st, 0.0, now
    )
    monkeypatch.delattr(_local_cache, "open", raising=False)
    assert data is None and status == _local_cache._CHANGED


def test_local_cache_publish_pass_bounds_memory(tmp_path: Path) -> None:
    local, target = tmp_path / "local", tmp_path / "shared"
    payload = b"x" * (512 * 1024)
    for idx in range(16):
        _make_triton_entry(local, f"BIG{idx:02d}", extra={"k.llir": payload})

    # Measure tracemalloc peak in a clean subprocess so caller tracing stays untouched.
    mem_code = (
        _LOAD_LOCAL_CACHE
        + "import tracemalloc\n"
        + "local_dir, target_dir = sys.argv[2:4]\n"
        + "tracemalloc.start()\n"
        + "published = mod._publish_pass(local_dir, target_dir, set(), settle_s=0)\n"
        + "_, peak = tracemalloc.get_traced_memory()\n"
        + "tracemalloc.stop()\n"
        + "print(f'{published} {peak}')\n"
    )
    out = subprocess.check_output(
        [sys.executable, "-c", mem_code, str(Path(_local_cache.__file__)), str(local), str(target)],
        text=True,
        timeout=30,
    ).strip()
    published_s, peak_s = out.split()
    assert int(published_s) == 16
    # 16 * 512 KiB = 8 MiB total; streaming one key at a time stays well under 4 MiB peak.
    assert int(peak_s) < 4 * 1024 * 1024, f"peak memory {peak_s} bytes exceeded streaming bound"


def test_local_cache_setup_seeds_publishes_new_only_and_handles_edge_envs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    local_root = tmp_path / "local"
    shared_root = tmp_path / "shared"
    shared_triton = shared_root / "triton"
    _make_triton_entry(shared_triton, "WARM")

    # Pre-populate unchanged, stale-path, child-repair, and manifest-replace leftovers in worker-0.
    prior_triton = local_root / "worker-0" / "triton"
    _make_triton_entry(prior_triton, "LEFTOVER")
    child_only_dir = _make_triton_entry(prior_triton, "CHILD_REPAIR_ONLY")
    (child_only_dir / "k.cubin").unlink()
    _make_triton_entry(prior_triton, "MANIFEST_REPLACED")
    inc_elf_dir = prior_triton / "INCOMPLETE_ELF"
    inc_elf_dir.mkdir()
    (inc_elf_dir / "k.cubin").write_bytes(_elf64())
    (inc_elf_dir / "k.ptx").write_bytes(b"ptx")
    stale_path_dir = _make_triton_entry(prior_triton, "STALE_PATH_LEFTOVER")
    stale_grp = json.loads((stale_path_dir / "__grp__k.json").read_text())
    stale_grp["child_paths"] = {
        fname: f"/nonexistent/old/{fname}" for fname in stale_grp["child_paths"]
    }
    (stale_path_dir / "__grp__k.json").write_text(json.dumps(stale_grp))
    for p in (local_root, local_root / "worker-0", prior_triton):
        os.chmod(p, 0o700)

    monkeypatch.setattr(_local_cache, "SEED_MIN_AGE_S", 0.0)
    monkeypatch.setattr(_local_cache, "SEED_FREE_SPACE_RESERVE_BYTES", 0)
    monkeypatch.setattr(_local_cache, "PUBLISH_EVERY_S", 600.0)
    monkeypatch.setattr(_local_cache, "PUBLISH_SETTLE_S", 0.0)
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(local_root))
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(shared_root))

    # Explicit TRITON_CACHE_DIR skips seeding and starts no publisher.
    base_locks = len(_local_cache._held_locks)
    explicit_triton = str(tmp_path / "explicit-triton")
    monkeypatch.setenv("TRITON_CACHE_DIR", explicit_triton)
    _bootstrap._setup_unified_cache()
    assert os.environ["TRITON_CACHE_DIR"] == explicit_triton
    assert _local_cache._publisher is None
    monkeypatch.delenv("TRITON_CACHE_DIR")
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR")
    while len(_local_cache._held_locks) > base_locks:
        os.close(_local_cache._held_locks.pop())
    _local_cache._managed_paths.clear()

    # Normal setup seeds WARM via .seed/ hard links; only new and manifest-replaced keys publish.
    # Backdate a peer staging directory before starting the publisher to verify live runs keep it.
    paused_tmp = shared_triton / ".trtllm.paused.1.old"
    paused_tmp.mkdir()
    old_ts = time.time() - _local_cache.STALE_TMP_AGE_S - 10.0
    os.utime(paused_tmp, (old_ts, old_ts))
    try:
        _bootstrap._setup_unified_cache()
        worker0_triton = Path(os.environ["TRITON_CACHE_DIR"])
        assert (worker0_triton / "WARM" / "__grp__k.json").is_file()
        warm_pool = next((local_root / ".seed").glob("WARM.*"))
        assert (
            os.stat(worker0_triton / "WARM" / "k.cubin").st_ino
            == os.stat(warm_pool / "k.cubin").st_ino
        )
        assert _local_cache._publisher is not None

        # Compile new entry, replace manifest on MANIFEST_REPLACED, do child-only edit on CHILD_REPAIR_ONLY.
        _make_triton_entry(worker0_triton, "NEW_THIS_LAUNCH")
        (worker0_triton / "CHILD_REPAIR_ONLY" / "k.cubin").write_bytes(_elf64())
        (worker0_triton / "INCOMPLETE_ELF" / "k.ptx").unlink()
        rep_tmp = worker0_triton / "MANIFEST_REPLACED" / "tmp.grp"
        rep_tmp.write_text((worker0_triton / "MANIFEST_REPLACED" / "__grp__k.json").read_text())
        os.replace(rep_tmp, worker0_triton / "MANIFEST_REPLACED" / "__grp__k.json")
        _local_cache.release_publisher(flush=True)
    finally:
        _local_cache.release_publisher()

    assert (shared_triton / "NEW_THIS_LAUNCH" / "__grp__k.json").is_file()
    assert (shared_triton / "MANIFEST_REPLACED" / "__grp__k.json").is_file()
    assert paused_tmp.exists()
    assert not (shared_triton / "LEFTOVER").exists()
    assert not (shared_triton / "STALE_PATH_LEFTOVER").exists()
    assert not (shared_triton / "CHILD_REPAIR_ONLY").exists()
    assert not (shared_triton / "INCOMPLETE_ELF").exists()

    # Expired startup marker scan suppresses unclassified old keys instead of publishing them.
    expired_markers = _local_cache._startup_key_markers(str(worker0_triton), deadline=0.0)
    assert expired_markers is not None and expired_markers.get("LEFTOVER") is None
    exp_target = tmp_path / "exp_target"
    exp_target.mkdir()
    assert (
        _local_cache._publish_pass(
            str(worker0_triton),
            str(exp_target),
            set(),
            settle_s=0.0,
            skip_markers=expired_markers,
        )
        == 0
    )
    assert not (exp_target / "LEFTOVER").exists()

    # Real atexit flush: 4 processes exiting together all publish their unique entries.
    go_exit = tmp_path / "go_exit"
    ready_dir = tmp_path / "ready_exit"
    ready_dir.mkdir()
    exit_worker_code = (
        _LOAD_LOCAL_CACHE
        + "import json\n"
        + "key, ready_dir, go_file, cubin_hex, meta_json = sys.argv[2:7]\n"
        + "mod.SEED_MIN_AGE_S = 0.0\n"
        + "mod.SEED_FREE_SPACE_RESERVE_BYTES = 0\n"
        + "mod.PUBLISH_EVERY_S = 600.0\n"
        + "mod.PUBLISH_SETTLE_S = 0.0\n"
        + "mod.setup()\n"
        + "d = os.path.join(os.environ['TRITON_CACHE_DIR'], key)\n"
        + "os.makedirs(d)\n"
        + "for name, data in (('k.ttir', b'ttir'), ('k.ptx', b'ptx'), "
        + "('k.json', meta_json.encode()), ('k.cubin', bytes.fromhex(cubin_hex))):\n"
        + "    with open(os.path.join(d, name), 'wb') as f: f.write(data)\n"
        + "grp = {'child_paths': {n: os.path.join(d, n) for n in ('k.ttir','k.ptx','k.json','k.cubin')}}\n"
        + "with open(os.path.join(d, '__grp__k.json'), 'w') as f: json.dump(grp, f)\n"
        + "open(os.path.join(ready_dir, key), 'w').close()\n"
        + "deadline = time.monotonic() + 15\n"
        + "while not os.path.exists(go_file):\n"
        + "    assert time.monotonic() < deadline\n"
        + "    time.sleep(0.005)\n"
    )
    worker_env = dict(os.environ)
    _local_cache.strip_managed_env(worker_env)
    cubin_hex = _elf64().hex()
    meta_str = _DEFAULT_TRITON_META.decode()
    exit_procs: list[subprocess.Popen[str]] = []
    try:
        for idx in range(4):
            exit_procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        exit_worker_code,
                        str(Path(_local_cache.__file__)),
                        f"ATEXIT_{idx}",
                        str(ready_dir),
                        str(go_exit),
                        cubin_hex,
                        meta_str,
                    ],
                    env=worker_env,
                    text=True,
                )
            )
        wait_until = time.monotonic() + 15
        while len(list(ready_dir.iterdir())) < 4 and time.monotonic() < wait_until:
            time.sleep(0.01)
        assert len(list(ready_dir.iterdir())) == 4
        go_exit.write_text("go")
        for proc in exit_procs:
            assert proc.wait(timeout=15) == 0
    finally:
        for proc in exit_procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
    for idx in range(4):
        assert (shared_triton / f"ATEXIT_{idx}" / "__grp__k.json").is_file()

    # Stalled exit flush returns within PUBLISH_FLUSH_TIMEOUT_S even when stderr pipe is full.
    blocked_code = (
        _LOAD_LOCAL_CACHE
        + "import fcntl, threading\n"
        + "local_dir, shared_dir = sys.argv[2:4]\n"
        + "r_fd, w_fd = os.pipe()\n"
        + "fcntl.fcntl(w_fd, fcntl.F_SETFL, os.O_NONBLOCK)\n"
        + "try:\n"
        + "    while True: os.write(w_fd, b'x' * 4096)\n"
        + "except BlockingIOError:\n"
        + "    pass\n"
        + "fcntl.fcntl(w_fd, fcntl.F_SETFL, 0)\n"
        + "os.dup2(w_fd, 2)\n"
        + "os.close(w_fd)\n"
        + "entered, release = threading.Event(), threading.Event()\n"
        + "def _stall(*_a, **_kw):\n"
        + "    entered.set()\n"
        + "    release.wait(timeout=5.0)\n"
        + "    return 0\n"
        + "mod._publish_pass = _stall\n"
        + "mod.PUBLISH_FLUSH_TIMEOUT_S = 0.05\n"
        + "assert mod._start_publisher(local_dir, shared_dir, every_s=600.0)\n"
        + "t0 = time.monotonic()\n"
        + "mod.release_publisher(flush=True)\n"
        + "elapsed = time.monotonic() - t0\n"
        + "release.set()\n"
        + "os.close(r_fd)\n"
        + "assert entered.wait(timeout=2.0) and elapsed < 1.5, elapsed\n"
    )
    stall_local = tmp_path / "stall_local"
    stall_local.mkdir(mode=0o700)
    bp = subprocess.run(
        [
            sys.executable,
            "-c",
            blocked_code,
            str(Path(_local_cache.__file__)),
            str(stall_local),
            str(shared_triton),
        ],
        timeout=10,
    )
    assert bp.returncode == 0

    # Target-wide EROFS stops the publisher loop immediately and retains _publisher until release.
    erofs_local = tmp_path / "erofs_local"
    erofs_local.mkdir(mode=0o700)
    _make_triton_entry(erofs_local, "RO_KEY")
    monkeypatch.setattr(
        _local_cache,
        "_install_entry",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EROFS, "read-only")),
    )
    try:
        started = _local_cache._start_publisher(str(erofs_local), str(shared_triton), every_s=0.02)
        pub = _local_cache._publisher
        assert started and pub is not None
        pub.thread.join(timeout=5.0)
        assert not pub.thread.is_alive() and pub.target_failed
        assert _local_cache._publisher is pub
    finally:
        _local_cache.release_publisher()


def test_local_cache_setup_tolerates_non_utf8_missing_cwd_and_closed_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # 1. Non-UTF-8 TRTLLM_CACHE_DIR bytes work end-to-end in setup() and _log().
    base_locks = len(_local_cache._held_locks)
    non_utf8_local = tmp_path / "local_non_utf8"
    non_utf8_shared = os.fsdecode(os.fsencode(str(tmp_path)) + b"/bad_\xff_cache")
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(non_utf8_local))
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, non_utf8_shared)
    monkeypatch.setattr(_local_cache, "PUBLISH_EVERY_S", 600.0)
    try:
        ws = _local_cache.setup()
        assert ws == str(non_utf8_local / "worker-0")
    finally:
        _local_cache.release_publisher()
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    while len(_local_cache._held_locks) > base_locks:
        os.close(_local_cache._held_locks.pop())
    _local_cache._managed_paths.clear()

    # 2. End-to-end setup()+flush alias binding, cold ".." creation, bind-mount equivalence,
    #    live retarget protection, and unresolvable "missing/.." rejection.
    real_parent = tmp_path / "real_parent"
    target_sub = real_parent / "sub"
    target_sub.mkdir(parents=True)
    sym_link = tmp_path / "sym_sub"
    os.symlink(target_sub, sym_link)
    raw_shared = f"{sym_link}/../fresh_cache"
    assert (
        _local_cache._resolve_shared_triton_dir(raw_shared)
        == _bootstrap._unified_cache_defaults(raw_shared)["TRITON_CACHE_DIR"]
    )

    def _reset_slot_env() -> None:
        monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
        monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
        while len(_local_cache._held_locks) > base_locks:
            os.close(_local_cache._held_locks.pop())
        _local_cache._managed_paths.clear()

    # 2a. Cold shared root containing ".." or "." whose parent is absent publishes on pass 1.
    cold_dot_backing, _ = _local_cache._resolve_backing_triton_dir(
        str(real_parent / "cold_dot" / "." / "triton")
    )
    assert cold_dot_backing == str(real_parent / "cold_dot" / "triton")
    cold_dotdot_local = tmp_path / "local_dotdot"
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(cold_dotdot_local))
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, raw_shared)
    try:
        assert _local_cache.setup() == str(cold_dotdot_local / "worker-0")
        pub_dd = _local_cache._publisher
        assert pub_dd is not None
        _make_triton_entry(Path(os.environ["TRITON_CACHE_DIR"]), "COLD_DD_KEY")
        _local_cache.release_publisher(flush=True)
        assert not pub_dd.target_failed
    finally:
        _local_cache.release_publisher()
    _reset_slot_env()
    dd_grp = json.loads(
        (real_parent / "fresh_cache" / "triton" / "COLD_DD_KEY" / "__grp__k.json").read_text()
    )
    assert all(
        p.startswith(f"{raw_shared}/triton/COLD_DD_KEY" + os.sep) and Path(p).is_file()
        for p in dd_grp["child_paths"].values()
    )

    # 2b. Unresolvable "<base>/missing/../cache" disables shared sync without creating missing/.
    unres_local = tmp_path / "local_unres"
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(unres_local))
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(tmp_path / "missing" / ".." / "c"))
    try:
        assert _local_cache.setup() == str(unres_local / "worker-0")
        assert _local_cache._publisher is None
    finally:
        _local_cache.release_publisher()
    _reset_slot_env()
    assert not (tmp_path / "missing").exists()

    # 2c. Isolated setup()+flush: stable alias publishes to A with readable alias-prefixed paths;
    #     retargeting to a different backing store B publishes to neither A nor B; moving between
    #     two equivalent paths to the same directory inode keeps publishing.
    mount_a, mount_b = tmp_path / "mount_a", tmp_path / "mount_b"
    mount_a.mkdir()
    mount_b.mkdir()
    common_alias = tmp_path / "common_alias"
    os.symlink(mount_a, common_alias)

    stable_local = tmp_path / "local_alias_stable"
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(stable_local))
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(common_alias))
    try:
        assert _local_cache.setup() == str(stable_local / "worker-0")
        pub_s = _local_cache._publisher
        assert pub_s is not None
        _make_triton_entry(Path(os.environ["TRITON_CACHE_DIR"]), "ALIAS_KEY")
        _local_cache.release_publisher(flush=True)
        assert not pub_s.target_failed
    finally:
        _local_cache.release_publisher()
    _reset_slot_env()
    alias_grp = json.loads((mount_a / "triton" / "ALIAS_KEY" / "__grp__k.json").read_text())
    assert all(
        p.startswith(str(common_alias / "triton" / "ALIAS_KEY") + os.sep) and Path(p).is_file()
        for p in alias_grp["child_paths"].values()
    )

    # Simulate bind-mount equivalent alias (different realpath string, same st_dev/st_ino).
    real_realpath = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda p: f"/alt_bind{p}")
    assert _local_cache._alias_matches_target(
        str(common_alias / "triton"), str(mount_a / "triton"), require_leaf=True
    )
    monkeypatch.setattr(os.path, "realpath", real_realpath)

    # Live retarget from mount_a to mount_b after setup() publishes to neither store.
    retarget_local = tmp_path / "local_alias_retarget"
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(retarget_local))
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(common_alias))
    try:
        assert _local_cache.setup() == str(retarget_local / "worker-0")
        pub_r = _local_cache._publisher
        assert pub_r is not None
        common_alias.unlink()
        os.symlink(mount_b, common_alias)
        _make_triton_entry(Path(os.environ["TRITON_CACHE_DIR"]), "LIVE_AFTER_RETARGET")
        _local_cache.release_publisher(flush=True)
        assert not pub_r.target_failed
    finally:
        _local_cache.release_publisher()
    _reset_slot_env()
    assert not (mount_b / "triton" / "LIVE_AFTER_RETARGET").exists()
    assert not (mount_a / "triton" / "LIVE_AFTER_RETARGET").exists()

    # 2d. Cold triton/ absent at setup: once pass 1 creates triton/, anchor promotes to triton/'s
    #     own (dev, ino) so renaming and recreating triton/ blocks subsequent flushes.
    cold_parent = tmp_path / "cold_promote_parent"
    cold_parent.mkdir()
    promote_local = tmp_path / "local_promote"
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(promote_local))
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(cold_parent))
    monkeypatch.setattr(_local_cache, "PUBLISH_EVERY_S", 0.02)
    monkeypatch.setattr(_local_cache, "PUBLISH_SETTLE_S", 0.0)
    monkeypatch.setattr(_local_cache, "SEED_FREE_SPACE_RESERVE_BYTES", 0)
    try:
        assert _local_cache.setup() == str(promote_local / "worker-0")
        pub_p = _local_cache._publisher
        assert pub_p is not None
        slot_p = Path(os.environ["TRITON_CACHE_DIR"])
        _make_triton_entry(slot_p, "FIRST")
        wait_dl = time.monotonic() + 5.0
        while "FIRST" not in pub_p.done and time.monotonic() < wait_dl:
            time.sleep(0.01)
        assert "FIRST" in pub_p.done
        assert (cold_parent / "triton" / "FIRST" / "__grp__k.json").is_file()
        (cold_parent / "triton").rename(cold_parent / "triton.old")
        (cold_parent / "triton").mkdir()
        _make_triton_entry(slot_p, "SECOND")
        _local_cache.release_publisher(flush=True)
        assert not pub_p.target_failed
    finally:
        _local_cache.release_publisher()
        monkeypatch.setattr(_local_cache, "PUBLISH_EVERY_S", 600.0)
    _reset_slot_env()
    assert (cold_parent / "triton.old" / "FIRST" / "__grp__k.json").is_file()
    assert not (cold_parent / "triton" / "SECOND").exists()

    # 3. Relative TRTLLM_CACHE_DIR with removed cwd + sys.stderr=None keeps slot and writes nothing.
    local_root = tmp_path / "local_rel"
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(local_root))
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, "relative_shared")
    monkeypatch.setattr(
        os, "getcwd", lambda: (_ for _ in ()).throw(FileNotFoundError(errno.ENOENT, "cwd removed"))
    )
    capfd.readouterr()
    monkeypatch.setattr(sys, "stderr", None)
    try:
        ws = _local_cache.setup()
        assert ws == str(local_root / "worker-0")
        assert _local_cache._publisher is None
    finally:
        _local_cache.release_publisher()
    assert "[local-cache]" not in capfd.readouterr().err


def test_local_cache_publisher_log_does_not_deadlock_fork(tmp_path: Path) -> None:
    local, shared = tmp_path / "local", tmp_path / "shared"
    shared.mkdir()
    _make_triton_entry(local, "FORK_KEY")

    fork_code = (
        _LOAD_LOCAL_CACHE
        + "import io, signal, threading\n"
        + "local_dir, shared_dir = sys.argv[2:4]\n"
        + "in_log = threading.Event()\n"
        + "resume_log = threading.Event()\n"
        + "real_write = os.write\n"
        + "class BlockingRaw(io.RawIOBase):\n"
        + "    def writable(self): return True\n"
        + "    def write(self, b):\n"
        + "        if threading.current_thread().name == 'trtllm-local-cache-publish':\n"
        + "            in_log.set()\n"
        + "            resume_log.wait(timeout=5.0)\n"
        + "        return real_write(2, bytes(b))\n"
        + "sys.stderr = io.TextIOWrapper(io.BufferedWriter(BlockingRaw()), line_buffering=True)\n"
        + "def hooked_write(fd, data):\n"
        + "    if fd == 2 and threading.current_thread().name == 'trtllm-local-cache-publish':\n"
        + "        in_log.set()\n"
        + "        resume_log.wait(timeout=5.0)\n"
        + "    return real_write(fd, data)\n"
        + "mod.os.write = hooked_write\n"
        + "mod.PUBLISH_SETTLE_S = 0.0\n"
        + "assert mod._start_publisher(local_dir, shared_dir, every_s=0.02)\n"
        + "def wait_child(pid):\n"
        + "    deadline = time.monotonic() + 5.0\n"
        + "    while time.monotonic() < deadline:\n"
        + "        wpid, st = os.waitpid(pid, os.WNOHANG)\n"
        + "        if wpid == pid:\n"
        + "            assert os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0\n"
        + "            return\n"
        + "        time.sleep(0.01)\n"
        + "    os.kill(pid, signal.SIGKILL)\n"
        + "    os.waitpid(pid, 0)\n"
        + "    raise AssertionError('forked child deadlocked')\n"
        + "try:\n"
        + "    assert in_log.wait(timeout=5.0), 'publisher did not log'\n"
        + "    pid = os.fork()\n"
        + "    if pid == 0:\n"
        + "        sys.stderr.write('fork-child-ok\\n')\n"
        + "        sys.stderr.flush()\n"
        + "        os._exit(0)\n"
        + "    wait_child(pid)\n"
        + "    resume_log.set()\n"
        + "    # Normal Python exit in a forked child must clear _publisher via at_fork, not deadlock.\n"
        + "    pid2 = os.fork()\n"
        + "    if pid2 == 0:\n"
        + "        assert mod._publisher is None\n"
        + "        sys.exit(0)\n"
        + "    wait_child(pid2)\n"
        + "finally:\n"
        + "    resume_log.set()\n"
        + "    mod.release_publisher()\n"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            fork_code,
            str(Path(_local_cache.__file__)),
            str(local),
            str(shared),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "fork-child-ok" in proc.stderr


def test_local_cache_install_entry_atomic_against_concurrent_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    local, shared, peer = tmp_path / "local", tmp_path / "shared", tmp_path / "peer"
    shared.mkdir()
    peer.mkdir()
    _make_triton_entry(local, "K0")

    shared_prefix = str(shared) + os.sep
    hook_calls = [0]
    in_hook = [False]
    observed: list[dict[str, int]] = []
    real_open = builtins.open
    real_rename = os.rename
    real_replace = os.replace
    real_link = os.link

    def _probe_peer() -> None:
        if in_hook[0]:
            return
        in_hook[0] = True
        try:
            hook_calls[0] += 1
            observed.append(
                _local_cache._seed(str(shared), str(peer), min_age_s=0, free_space_reserve_bytes=0)
            )
        finally:
            in_hook[0] = False

    def _hooked_open(
        path: str | os.PathLike[str], mode: str = "r", *args: Any, **kwargs: Any
    ) -> Any:
        if any(m in mode for m in ("w", "a", "x", "+")) and str(path).startswith(shared_prefix):
            _probe_peer()
        return real_open(path, mode, *args, **kwargs)

    def _wrap_fs(fn: Callable[..., Any]) -> Callable[..., Any]:
        def _wrapped(src: str, dst: str, *args: Any, **kwargs: Any) -> Any:
            if str(dst).startswith(shared_prefix):
                _probe_peer()
            return fn(src, dst, *args, **kwargs)

        return _wrapped

    monkeypatch.setattr(_local_cache, "open", _hooked_open, raising=False)
    monkeypatch.setattr(_local_cache.os, "rename", _wrap_fs(real_rename))
    monkeypatch.setattr(_local_cache.os, "replace", _wrap_fs(real_replace))
    monkeypatch.setattr(_local_cache.os, "link", _wrap_fs(real_link))

    assert _local_cache._publish_pass(str(local), str(shared), set(), settle_s=0) == 1
    assert hook_calls[0] == 6  # 5 child/manifest writes + 1 atomic rename
    assert all(s["copied"] == 0 and s["incomplete"] == 0 and s["invalid"] == 0 for s in observed), (
        observed
    )
    assert list(peer.iterdir()) == []

    final = _local_cache._seed(str(shared), str(peer), min_age_s=0, free_space_reserve_bytes=0)
    assert final["copied"] == 1 and final["invalid"] == 0 and final["incomplete"] == 0


def test_local_cache_concurrent_publish_and_seed(tmp_path: Path) -> None:
    race_code = (
        _LOAD_LOCAL_CACHE
        + "shared, local, go_file, done_dir, wid = sys.argv[2:7]\n"
        + "deadline = time.monotonic() + 30\n"
        + "while not os.path.exists(go_file):\n"
        + "    assert time.monotonic() < deadline, 'timed out waiting for go_file'\n"
        + "    time.sleep(0.005)\n"
        + "bad, copied = 0, 0\n"
        + "seeded_dir = local + '.seeded'\n"
        + "os.makedirs(seeded_dir, exist_ok=True)\n"
        + "for _ in range(3):\n"
        + "    mod._publish_pass(local, shared, set(), settle_s=0)\n"
        + "    stats = mod._seed(shared, seeded_dir, min_age_s=0, free_space_reserve_bytes=0)\n"
        + "    bad += stats['invalid'] + stats['incomplete']\n"
        + "    copied += stats['copied']\n"
        + "open(os.path.join(done_dir, wid), 'w').close()\n"
        + "deadline = time.monotonic() + 30\n"
        + "while len(os.listdir(done_dir)) < 4:\n"
        + "    assert time.monotonic() < deadline, 'timed out waiting for peers'\n"
        + "    time.sleep(0.005)\n"
        + "stats = mod._seed(shared, seeded_dir, min_age_s=0, free_space_reserve_bytes=0)\n"
        + "bad += stats['invalid'] + stats['incomplete']\n"
        + "copied += stats['copied']\n"
        + "print(f'{bad} {copied}')\n"
    )
    shared = tmp_path / "shared"
    done_dir = tmp_path / "done"
    go_file = tmp_path / "go"
    shared.mkdir()
    done_dir.mkdir()
    local_dirs = []
    for wid in range(4):
        local = tmp_path / f"local{wid}"
        for idx in range(25):
            _make_triton_entry(local, f"K{idx:02d}", extra={"pad.llir": b"p" * 4096})
        local_dirs.append(local)

    procs = []
    try:
        for wid, local in enumerate(local_dirs):
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        race_code,
                        str(Path(_local_cache.__file__)),
                        str(shared),
                        str(local),
                        str(go_file),
                        str(done_dir),
                        str(wid),
                    ],
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
        go_file.write_text("go")
        outs = [proc.communicate(timeout=120)[0].strip() for proc in procs]
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)

    assert [proc.returncode for proc in procs] == [0] * 4
    assert outs == ["0 25"] * 4
    expected_keys = [f"K{idx:02d}" for idx in range(25)]
    assert sorted(p.name for p in shared.iterdir()) == expected_keys
    for local in local_dirs:
        seeded = Path(f"{local}.seeded")
        assert sorted(p.name for p in seeded.iterdir()) == expected_keys
        for entry_dir in seeded.iterdir():
            group = json.loads((entry_dir / "__grp__k.json").read_text())
            assert all(
                Path(p).parent == entry_dir and Path(p).stat().st_size > 0
                for p in group["child_paths"].values()
            )


def test_local_cache_concurrent_pool_seed_respects_budget(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    budget_root = tmp_path / "local"
    pool_root = budget_root / ".seed"
    slot0 = budget_root / "worker-0" / "triton"
    slot1 = budget_root / "worker-1" / "triton"
    slot0.mkdir(parents=True)
    slot1.mkdir(parents=True)
    for key in ("K0", "K1"):
        _make_triton_entry(shared, key, extra={"k.llir": b"a" * 8192})

    sample = _local_cache._read_entry(str(shared / "K0"), str(slot0 / "K0"), min_age_s=0)
    assert isinstance(sample, dict)
    one_entry_bytes = sum(len(b) for b in sample.values())
    man_bytes = len(sample["__grp__k.json"])
    # Budget fits exactly one entry (slot0 + pool manifest + slot1 manifest), never two entries.
    max_bytes = one_entry_bytes + man_bytes * 3 + 256

    # Pause seeder 0 inside admission after inventory and before rename until seeder 1 observes
    # actual EAGAIN contention on .seed.lock, so removing _pool_lock fails deterministically.
    in_admit = tmp_path / "in_admit"
    contended = tmp_path / "contended"
    seeder0_code = (
        _LOAD_LOCAL_CACHE
        + "src, dst, pool, broot, cap_s, in_admit, contended = sys.argv[2:9]\n"
        + "real_install = mod._install_entry\n"
        + "paused = [False]\n"
        + "def _hook_install(files, dst_root, key):\n"
        + "    if not paused[0] and dst_root == dst:\n"
        + "        paused[0] = True\n"
        + "        open(in_admit, 'w').close()\n"
        + "        dl = time.monotonic() + 15\n"
        + "        while not os.path.exists(contended):\n"
        + "            assert time.monotonic() < dl, 'seeder 1 did not observe lock contention'\n"
        + "            time.sleep(0.005)\n"
        + "    return real_install(files, dst_root, key)\n"
        + "mod._install_entry = _hook_install\n"
        + "stats = mod._seed(\n"
        + "    src, dst, min_age_s=0, free_space_reserve_bytes=0,\n"
        + "    pool_root=pool, budget_root=broot, max_bytes=int(cap_s),\n"
        + ")\n"
        + "print(stats['copied'])\n"
    )
    seeder1_code = (
        _LOAD_LOCAL_CACHE
        + "import errno, fcntl\n"
        + "src, dst, pool, broot, cap_s, in_admit, contended = sys.argv[2:9]\n"
        + "dl = time.monotonic() + 15\n"
        + "while not os.path.exists(in_admit):\n"
        + "    assert time.monotonic() < dl\n"
        + "    time.sleep(0.005)\n"
        + "real_flock = fcntl.flock\n"
        + "def _spy_flock(fd, op):\n"
        + "    try:\n"
        + "        return real_flock(fd, op)\n"
        + "    except OSError as exc:\n"
        + "        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK) and not os.path.exists(contended):\n"
        + "            open(contended, 'w').close()\n"
        + "        raise\n"
        + "mod.fcntl.flock = _spy_flock\n"
        + "mod._sweep_pool_temps_if_uncontended = lambda *_a, **_kw: None\n"
        + "stats = mod._seed(\n"
        + "    src, dst, min_age_s=0, free_space_reserve_bytes=0,\n"
        + "    pool_root=pool, budget_root=broot, max_bytes=int(cap_s),\n"
        + ")\n"
        + "print(stats['copied'])\n"
    )
    procs: list[subprocess.Popen[str]] = []
    try:
        for code, slot in ((seeder0_code, slot0), (seeder1_code, slot1)):
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        code,
                        str(Path(_local_cache.__file__)),
                        str(shared),
                        str(slot),
                        str(pool_root),
                        str(budget_root),
                        str(max_bytes),
                        str(in_admit),
                        str(contended),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        results = [proc.communicate(timeout=30) for proc in procs]
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)

    assert [proc.returncode for proc in procs] == [0, 0], [r[1] for r in results]
    assert contended.is_file()
    assert [r[0].strip() for r in results] == ["1", "1"]
    used = _local_cache._node_cache_bytes(str(pool_root), str(slot0), str(budget_root))
    assert isinstance(used, int) and used <= max_bytes
    assert os.stat(slot0 / "K0" / "k.cubin").st_ino == os.stat(slot1 / "K0" / "k.cubin").st_ino
