# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm import _bootstrap, _flashinfer_ccache
from tensorrt_llm.executor import mpi_session

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _clear_cache_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_bootstrap._UNIFIED_CACHE_ROOT_ENV, raising=False)
    monkeypatch.delenv(_bootstrap._TRTLLM_DG_DUMP_CUBIN_ENV, raising=False)
    monkeypatch.delenv("TRTLLM_DEEP_GEMM_CACHE_PER_PROCESS", raising=False)
    monkeypatch.delenv("TRTLLM_FLASHINFER_WORKSPACE_MANAGED", raising=False)
    monkeypatch.delenv("TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS", raising=False)
    for name in _bootstrap._UNIFIED_CACHE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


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
