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
from collections.abc import Callable, Iterator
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
_DEFAULT_TRITON_META = json.dumps(
    {"name": "k", "target": {"backend": "cuda", "arch": 100, "warp_size": 32}}
).encode()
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
    assert stats == {"copied": 2, "present": 0, "young": 1, "incomplete": 4, "invalid": 7}
    assert sorted(p.name for p in local.iterdir()) == ["GOOD", "SOONLY"]
    assert not (local / "GOOD" / "stray.txt").exists()
    group = json.loads((local / "GOOD" / "__grp__k.json").read_text())
    for fname, path in group["child_paths"].items():
        assert path == str(local / "GOOD" / fname)
        assert Path(path).read_bytes() == (good / fname).read_bytes()

    again = _local_cache._seed(
        str(shared), str(local), min_age_s=60, now=now, free_space_reserve_bytes=0
    )
    assert again["copied"] == 0 and again["present"] == 2
    assert _local_cache._seed(str(tmp_path / "nope"), str(local))["missing"] == 1

    # Time cap stops inspection even when destination keys are already present.
    ticks = iter([0.0, 0.5, 2.0])
    monkeypatch.setattr(_local_cache.time, "monotonic", lambda: next(ticks, 2.0))
    capped = _local_cache._seed(
        str(shared), str(local), min_age_s=60, time_cap_s=1.0, now=now, free_space_reserve_bytes=0
    )
    assert capped.get("time_capped") == 1 and capped["present"] < 2

    # Free-space reserve stops seeding before filling the local filesystem.
    low_dst = tmp_path / "low_dst"
    low_dst.mkdir()
    monkeypatch.setattr(_local_cache.time, "monotonic", time.monotonic)
    monkeypatch.setattr(os, "statvfs", lambda _p: SimpleNamespace(f_bavail=1, f_frsize=4096))
    low = _local_cache._seed(
        str(shared), str(low_dst), min_age_s=60, now=now, free_space_reserve_bytes=1024 * 1024
    )
    assert low.get("disk_low") == 1 and low["copied"] == 0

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
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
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

    # Per-key transient EIO retries twice and succeeds on recovery before the cap.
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
    err[0] = None
    assert (
        _local_cache._publish_pass(
            str(local), str(target), done, settle_s=0, now=now, failures=failures
        )
        == 2
    )
    assert {"A", "B", "UNREADABLE"} <= done

    # Exhausting _MAX_PUBLISH_FAILURES marks the key done so later passes skip it.
    _make_triton_entry(local, "C")
    err[0] = OSError(errno.EIO, "persistent key error")
    for _ in range(_local_cache._MAX_PUBLISH_FAILURES):
        assert (
            _local_cache._publish_pass(
                str(local), str(target), done, settle_s=0, now=now, failures=failures
            )
            == 0
        )
    assert "C" in done
    err[0] = None
    assert (
        _local_cache._publish_pass(
            str(local), str(target), done, settle_s=0, now=now, failures=failures
        )
        == 0
    )
    assert not (target / "C").exists()

    # Stale .trtllm.* temp dirs older than STALE_TMP_AGE_S are removed; fresh ones stay.
    stale_tmp = target / ".trtllm.host.1.old"
    fresh_tmp = target / ".trtllm.host.1.new"
    stale_tmp.mkdir()
    fresh_tmp.mkdir()
    old_ts = now - _local_cache.STALE_TMP_AGE_S - 10.0
    os.utime(stale_tmp, (old_ts, old_ts))
    os.utime(fresh_tmp, (now, now))
    _local_cache._cleanup_stale_shared_temps(str(target), now)
    assert not stale_tmp.exists() and fresh_tmp.exists()


def test_local_cache_setup_seeds_publishes_new_only_and_handles_edge_envs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    local_root = tmp_path / "local"
    shared_root = tmp_path / "shared"
    shared_triton = shared_root / "triton"
    _make_triton_entry(shared_triton, "WARM")

    # Pre-populate a complete leftover in worker-0/triton from a prior launch.
    prior_triton = local_root / "worker-0" / "triton"
    _make_triton_entry(prior_triton, "LEFTOVER")
    for p in (local_root, local_root / "worker-0", prior_triton):
        os.chmod(p, 0o700)

    monkeypatch.setattr(_local_cache, "SEED_MIN_AGE_S", 0.0)
    monkeypatch.setattr(_local_cache, "SEED_FREE_SPACE_RESERVE_BYTES", 0)
    monkeypatch.setattr(_local_cache, "PUBLISH_EVERY_S", 600.0)
    monkeypatch.setattr(_local_cache, "PUBLISH_FOR_S", 600.0)
    monkeypatch.setattr(_local_cache, "PUBLISH_SETTLE_S", 0.0)
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(local_root))
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, str(shared_root))

    # Explicit TRITON_CACHE_DIR skips seeding and starts no publisher.
    explicit_triton = str(tmp_path / "explicit-triton")
    monkeypatch.setenv("TRITON_CACHE_DIR", explicit_triton)
    _bootstrap._setup_unified_cache()
    assert os.environ["TRITON_CACHE_DIR"] == explicit_triton
    assert _local_cache._publisher is None
    monkeypatch.delenv("TRITON_CACHE_DIR")
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR")
    while _local_cache._held_locks:
        os.close(_local_cache._held_locks.pop())
    _local_cache._managed_paths.clear()

    # Normal setup seeds WARM, ignores LEFTOVER on publish, and flushes new keys at exit.
    try:
        _bootstrap._setup_unified_cache()
        worker0_triton = Path(os.environ["TRITON_CACHE_DIR"])
        assert (worker0_triton / "WARM" / "__grp__k.json").is_file()
        assert _local_cache._publisher is not None

        # Compile a new entry after setup; flush at exit publishes NEW but not LEFTOVER.
        _make_triton_entry(worker0_triton, "NEW_THIS_LAUNCH")
        _local_cache.release_publisher(flush=True)
    finally:
        _local_cache.release_publisher()

    assert (shared_triton / "NEW_THIS_LAUNCH" / "__grp__k.json").is_file()
    assert not (shared_triton / "LEFTOVER").exists()

    # A second process sees lockf contention while a holder publishes, then publishes after release.
    lock_path = _local_cache._publisher_lock_path(str(local_root), str(shared_triton))
    ready_file = tmp_path / "lock_ready"
    release_file = tmp_path / "lock_release"
    holder_code = (
        _LOAD_LOCAL_CACHE
        + "fd = mod._try_acquire_pass_lock(sys.argv[2])\n"
        + "assert fd is not None\n"
        + "open(sys.argv[3], 'w').close()\n"
        + "deadline = time.monotonic() + 15\n"
        + "while not os.path.exists(sys.argv[4]) and time.monotonic() < deadline:\n"
        + "    time.sleep(0.01)\n"
        + "os.close(fd)\n"
    )
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            holder_code,
            str(Path(_local_cache.__file__)),
            lock_path,
            str(ready_file),
            str(release_file),
        ]
    )
    try:
        wait_until = time.monotonic() + 15
        while not ready_file.exists() and time.monotonic() < wait_until:
            time.sleep(0.01)
        assert ready_file.exists()
        _make_triton_entry(worker0_triton, "CONTENDED")
        done_set = _local_cache._complete_local_keys(str(worker0_triton)) - {"CONTENDED"}
        assert (
            _local_cache._publish_pass(
                str(worker0_triton),
                str(shared_triton),
                done_set,
                settle_s=0.0,
                lock_path=lock_path,
            )
            == 0
        )
        assert "CONTENDED" not in done_set
    finally:
        release_file.touch()
        holder.wait(timeout=15)
        assert holder.returncode == 0
    assert (
        _local_cache._publish_pass(
            str(worker0_triton),
            str(shared_triton),
            done_set,
            settle_s=0.0,
            lock_path=lock_path,
        )
        == 1
    )
    assert (shared_triton / "CONTENDED" / "__grp__k.json").is_file()

    # Publisher thread stops automatically on deadline and on target-wide EROFS.
    worker_code = (
        _LOAD_LOCAL_CACHE
        + "mod.SEED_MIN_AGE_S = 0.0\n"
        + "mod.SEED_FREE_SPACE_RESERVE_BYTES = 0\n"
        + "mod.PUBLISH_EVERY_S = 0.05\n"
        + "mod.PUBLISH_FOR_S = 0.2\n"
        + "mod.PUBLISH_SETTLE_S = 0.0\n"
        + "ws = mod.setup()\n"
        + "pub = mod._publisher\n"
        + "if pub is not None:\n"
        + "    pub.thread.join(timeout=10)\n"
        + "    assert not pub.thread.is_alive()\n"
        + "print(ws)\n"
    )
    worker_env = dict(os.environ)
    _local_cache.strip_managed_env(worker_env)
    out = subprocess.check_output(
        [sys.executable, "-c", worker_code, str(Path(_local_cache.__file__))],
        env=worker_env,
        text=True,
        timeout=15,
    ).strip()
    assert out == str(local_root / "worker-1")

    # Target-wide EROFS stops the publisher loop immediately after one pass.
    erofs_local = tmp_path / "erofs_local"
    erofs_local.mkdir(mode=0o700)
    _make_triton_entry(erofs_local, "RO_KEY")
    monkeypatch.setattr(
        _local_cache,
        "_install_entry",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EROFS, "read-only")),
    )
    try:
        err = _local_cache._start_publisher(
            str(local_root), str(erofs_local), str(shared_triton), every_s=0.02, for_s=60.0
        )
        assert err is None and _local_cache._publisher is not None
        pub = _local_cache._publisher
        pub.thread.join(timeout=5.0)
        assert not pub.thread.is_alive() and pub.target_failed
    finally:
        _local_cache.release_publisher()


def test_local_cache_setup_tolerates_non_utf8_missing_cwd_and_closed_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Non-UTF-8 TRTLLM_CACHE_DIR bytes do not raise UnicodeEncodeError in lock hashing.
    non_utf8 = os.fsdecode(os.fsencode(str(tmp_path)) + b"/bad_\xff_cache")
    lock_path = _local_cache._publisher_lock_path(str(tmp_path), non_utf8)
    assert ".publisher." in os.path.basename(lock_path)

    # 2. Relative TRTLLM_CACHE_DIR with a removed cwd keeps the local slot without crashing.
    local_root = tmp_path / "local_rel"
    monkeypatch.setenv(_bootstrap._LOCAL_CACHE_ROOT_ENV, str(local_root))
    monkeypatch.setenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, "relative_shared")
    real_abspath = os.path.abspath

    def _failing_abspath(path: str) -> str:
        if path == "relative_shared":
            raise FileNotFoundError(errno.ENOENT, "cwd removed")
        return real_abspath(path)

    monkeypatch.setattr(os.path, "abspath", _failing_abspath)
    # 3. Closed stderr (sys.stderr is None) does not raise AttributeError in _log().
    monkeypatch.setattr(sys, "stderr", None)
    try:
        ws = _local_cache.setup()
        assert ws == str(local_root / "worker-0")
        assert _local_cache._publisher is None
    finally:
        _local_cache.release_publisher()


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
            _make_triton_entry(local, f"K{idx:02d}", extra={"pad.bin": os.urandom(4096)})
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
