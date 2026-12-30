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

import fcntl
import os
import sys
import tempfile
from collections.abc import Callable, Iterator
from concurrent.futures import wait as futures_wait
from pathlib import Path
from types import SimpleNamespace

import pytest
from mpi4py.futures import MPIPoolExecutor

from tensorrt_llm.bindings.BuildInfo import ENABLE_MULTI_DEVICE
from tensorrt_llm.executor import mpi_session

_FLASHINFER_WORKSPACE_ENV = "FLASHINFER_WORKSPACE_BASE"
_FLASHINFER_CUBIN_ENV = "FLASHINFER_CUBIN_DIR"
_FLASHINFER_ISOLATION_ENV = "TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS"
_FLASHINFER_MANAGED_ENV = "TRTLLM_FLASHINFER_WORKSPACE_MANAGED"
_DEFAULT_FLASHINFER_WORKSPACE_ROOT = mpi_session._FLASHINFER_WORKSPACE_ROOT
_AMBIENT_FLASHINFER_ENV_VARS = (
    _FLASHINFER_WORKSPACE_ENV,
    _FLASHINFER_CUBIN_ENV,
    _FLASHINFER_ISOLATION_ENV,
    _FLASHINFER_MANAGED_ENV,
    "TRTLLM_CACHE_DIR",
)
pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(not ENABLE_MULTI_DEVICE, reason="multi-device required"),
]


@pytest.fixture(autouse=True)
def _isolate_flashinfer_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _AMBIENT_FLASHINFER_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        mpi_session, "_FLASHINFER_WORKSPACE_ROOT", _DEFAULT_FLASHINFER_WORKSPACE_ROOT
    )


def _worker_flashinfer_env() -> tuple[str | None, str | None]:
    return os.environ.get(_FLASHINFER_WORKSPACE_ENV), os.environ.get(_FLASHINFER_CUBIN_ENV)


def _probe_each_worker(
    executor: MPIPoolExecutor,
    num_workers: int,
    fn: Callable[..., object],
    *args: object,
) -> list[object]:
    futures = [
        executor.submit(mpi_session._run_on_each_worker, fn, *args) for _ in range(num_workers)
    ]
    done, not_done = futures_wait(futures, timeout=mpi_session._identity_barrier_timeout())
    assert not not_done, "timed out waiting for MPI pool workers"
    return [future.result() for future in done]


@pytest.fixture(scope="module", autouse=True)
def flashinfer_workspace_root(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    workspace_root = tmp_path_factory.mktemp("flashinfer_workspaces")
    with pytest.MonkeyPatch.context() as mp:
        for name in _AMBIENT_FLASHINFER_ENV_VARS:
            mp.delenv(name, raising=False)
        mp.setattr(mpi_session, "_FLASHINFER_WORKSPACE_ROOT", str(workspace_root))
        yield workspace_root


@pytest.fixture
def captured_mpi_pool_kwargs(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    captured: dict[str, object] = {}

    class FakeMpiPoolExecutor:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(mpi_session, "MPIPoolExecutor", FakeMpiPoolExecutor)
    return captured


def _run_worker_bootstrap(monkeypatch: pytest.MonkeyPatch, workspace_root: Path) -> None:
    from mpi4py.futures import server

    monkeypatch.setattr(sys, "argv", ["-c", str(workspace_root)])
    monkeypatch.setattr(server, "main", lambda: None)
    exec(mpi_session._FLASHINFER_WORKER_BOOTSTRAP, {})


def test_worker_bootstrap_reuses_rank_workspace_and_releases_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(_FLASHINFER_WORKSPACE_ENV, raising=False)
    monkeypatch.delenv(_FLASHINFER_CUBIN_ENV, raising=False)
    monkeypatch.delenv(_FLASHINFER_MANAGED_ENV, raising=False)

    _run_worker_bootstrap(monkeypatch, tmp_path)

    rank = mpi_session.mpi4py.MPI.COMM_WORLD.Get_rank()
    workspace = tmp_path / f"rank-{rank}"
    assert os.environ[_FLASHINFER_WORKSPACE_ENV] == str(workspace)
    assert os.environ[_FLASHINFER_MANAGED_ENV] == "1"
    assert workspace.is_dir()
    # The artifact cache must stay unpinned so FlashInfer derives it from the
    # isolated workspace; a shared directory lets a peer's download replace a
    # trtllm-gen export header mid-compilation.
    assert _FLASHINFER_CUBIN_ENV not in os.environ

    with (workspace / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_UN)

    monkeypatch.delenv(_FLASHINFER_WORKSPACE_ENV)
    _run_worker_bootstrap(monkeypatch, tmp_path)

    assert os.environ[_FLASHINFER_WORKSPACE_ENV] == str(workspace)


def test_worker_bootstrap_uses_unlocked_slot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(_FLASHINFER_WORKSPACE_ENV, raising=False)
    rank = mpi_session.mpi4py.MPI.COMM_WORLD.Get_rank()
    world_size = mpi_session.mpi4py.MPI.COMM_WORLD.Get_size()
    occupied_workspace = tmp_path / f"rank-{rank}"
    occupied_workspace.mkdir()

    with (occupied_workspace / ".lock").open("a") as occupied_lock:
        fcntl.flock(occupied_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run_worker_bootstrap(monkeypatch, tmp_path)
        fcntl.flock(occupied_lock, fcntl.LOCK_UN)

    assert os.environ[_FLASHINFER_WORKSPACE_ENV] == str(tmp_path / f"rank-{rank + world_size}")


def test_worker_bootstrap_replaces_inherited_managed_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    inherited_workspace = tmp_path / "parent"
    monkeypatch.setenv(_FLASHINFER_WORKSPACE_ENV, str(inherited_workspace))
    monkeypatch.setenv(_FLASHINFER_MANAGED_ENV, "1")

    _run_worker_bootstrap(monkeypatch, tmp_path)

    rank = mpi_session.mpi4py.MPI.COMM_WORLD.Get_rank()
    assert os.environ[_FLASHINFER_WORKSPACE_ENV] == str(tmp_path / f"rank-{rank}")
    assert os.environ[_FLASHINFER_MANAGED_ENV] == "1"
    assert _FLASHINFER_CUBIN_ENV not in os.environ


def test_worker_bootstrap_falls_back_when_isolation_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(_FLASHINFER_WORKSPACE_ENV, raising=False)
    monkeypatch.delenv(_FLASHINFER_MANAGED_ENV, raising=False)

    def raise_read_only_error(*_args: object, **_kwargs: object) -> None:
        raise OSError("read-only filesystem")

    monkeypatch.setattr(Path, "mkdir", raise_read_only_error)
    _run_worker_bootstrap(monkeypatch, tmp_path)

    temporary_workspace = Path(os.environ[_FLASHINFER_WORKSPACE_ENV])
    assert temporary_workspace.name.startswith("trtllm-flashinfer-rank-")
    assert os.environ[_FLASHINFER_MANAGED_ENV] == "1"
    assert not temporary_workspace.exists()
    assert "using temporary workspace" in capfd.readouterr().err


def test_worker_bootstrap_falls_back_on_non_os_setup_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(_FLASHINFER_WORKSPACE_ENV, raising=False)

    def raise_home_error(_path: Path) -> Path:
        raise RuntimeError("home directory unavailable")

    monkeypatch.setattr(Path, "expanduser", raise_home_error)
    _run_worker_bootstrap(monkeypatch, tmp_path)

    temporary_workspace = Path(os.environ[_FLASHINFER_WORKSPACE_ENV])
    rank = mpi_session.mpi4py.MPI.COMM_WORLD.Get_rank()
    assert temporary_workspace.name.startswith(f"trtllm-flashinfer-rank-{rank}-")
    assert not temporary_workspace.exists()
    error = capfd.readouterr().err
    assert f"rank {rank}" in error
    assert "home directory unavailable" in error
    assert "using temporary workspace" in error


def test_worker_bootstrap_fails_when_no_isolated_workspace_is_available(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(_FLASHINFER_WORKSPACE_ENV, raising=False)

    def raise_home_error(_path: Path) -> Path:
        raise RuntimeError("home directory unavailable")

    def raise_temporary_error(*_args: object, **_kwargs: object) -> None:
        raise OSError("temporary directory unavailable")

    monkeypatch.setattr(Path, "expanduser", raise_home_error)
    monkeypatch.setattr(tempfile, "TemporaryDirectory", raise_temporary_error)

    with pytest.raises(
        RuntimeError, match="could not create an isolated FlashInfer workspace"
    ) as error:
        _run_worker_bootstrap(monkeypatch, tmp_path)

    assert "FLASHINFER_WORKSPACE_BASE" in str(error.value)
    assert "TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS=0" in str(error.value)


def test_worker_bootstrap_warns_when_unlock_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(_FLASHINFER_WORKSPACE_ENV, raising=False)
    flock = fcntl.flock

    def fail_unlock(file: object, operation: int) -> None:
        if operation == fcntl.LOCK_UN:
            raise OSError("unlock failed")
        flock(file, operation)

    monkeypatch.setattr(fcntl, "flock", fail_unlock)
    _run_worker_bootstrap(monkeypatch, tmp_path)

    assert os.environ[_FLASHINFER_WORKSPACE_ENV].startswith(str(tmp_path))
    assert "could not unlock the FlashInfer workspace" in capfd.readouterr().err


_PLAIN_WORKER_ARGS = [
    "-c",
    mpi_session._WORKER_ENV_BOOTSTRAP + mpi_session._WORKER_SERVER_MAIN,
]
_ISOLATED_WORKER_ARGS = [
    "-c",
    mpi_session._WORKER_ENV_BOOTSTRAP + mpi_session._FLASHINFER_WORKER_BOOTSTRAP,
    mpi_session._FLASHINFER_WORKSPACE_ROOT,
]


@pytest.mark.parametrize(
    "n_workers, env_overrides, expected",
    [
        (1, {}, _ISOLATED_WORKER_ARGS),
        (1, {_FLASHINFER_ISOLATION_ENV: "0"}, _PLAIN_WORKER_ARGS),
        (4, {}, _ISOLATED_WORKER_ARGS),
        (4, {_FLASHINFER_ISOLATION_ENV: "0"}, _PLAIN_WORKER_ARGS),
        (
            4,
            {
                _FLASHINFER_WORKSPACE_ENV: "/explicit",
            },
            _PLAIN_WORKER_ARGS,
        ),
    ],
)
def test_mpi_pool_configures_worker_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
    captured_mpi_pool_kwargs: dict[str, object],
    n_workers: int,
    env_overrides: dict[str, str],
    expected: list[str],
) -> None:
    for name in (
        _FLASHINFER_WORKSPACE_ENV,
        _FLASHINFER_CUBIN_ENV,
        _FLASHINFER_ISOLATION_ENV,
        _FLASHINFER_MANAGED_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    session = SimpleNamespace(
        n_workers=n_workers,
        _env_overrides=env_overrides,
        _mpi_info=None,
        mpi_pool=None,
    )

    mpi_session.MpiPoolSession._start_mpi_pool(session)

    assert captured_mpi_pool_kwargs["python_args"] == expected
    env = captured_mpi_pool_kwargs["env"]
    assert isinstance(env, dict)
    assert all(env[key] == value for key, value in env_overrides.items())


@pytest.mark.parametrize(
    "env_overrides, expected_workspace, expected_marker, expect_bootstrap",
    [
        ({}, None, "1", True),
        ({_FLASHINFER_WORKSPACE_ENV: "/explicit"}, "/explicit", None, False),
    ],
)
@pytest.mark.parametrize("n_workers", [1, 2])
def test_mpi_pool_distinguishes_managed_and_explicit_workspaces(
    monkeypatch: pytest.MonkeyPatch,
    captured_mpi_pool_kwargs: dict[str, object],
    n_workers: int,
    env_overrides: dict[str, str],
    expected_workspace: str | None,
    expected_marker: str | None,
    expect_bootstrap: bool,
) -> None:
    monkeypatch.setenv(_FLASHINFER_WORKSPACE_ENV, "/trtllm-managed")
    monkeypatch.setenv(_FLASHINFER_MANAGED_ENV, "1")
    monkeypatch.delenv(_FLASHINFER_ISOLATION_ENV, raising=False)
    session = SimpleNamespace(
        n_workers=n_workers,
        _env_overrides=env_overrides,
        _mpi_info=None,
        mpi_pool=None,
    )

    mpi_session.MpiPoolSession._start_mpi_pool(session)

    expected_python_args = _ISOLATED_WORKER_ARGS if expect_bootstrap else _PLAIN_WORKER_ARGS
    assert captured_mpi_pool_kwargs["python_args"] == expected_python_args
    env = captured_mpi_pool_kwargs["env"]
    assert isinstance(env, dict)
    assert env.get(_FLASHINFER_WORKSPACE_ENV) == expected_workspace
    assert env.get(_FLASHINFER_MANAGED_ENV) == expected_marker


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("explicit_cubin_dir", [False, True])
def test_mpi_pool_isolates_workspaces_and_keeps_explicit_cubin_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, explicit_cubin_dir: bool, nested: bool
) -> None:
    monkeypatch.delenv(_FLASHINFER_WORKSPACE_ENV, raising=False)
    monkeypatch.delenv(_FLASHINFER_ISOLATION_ENV, raising=False)
    monkeypatch.delenv(_FLASHINFER_CUBIN_ENV, raising=False)
    monkeypatch.delenv(_FLASHINFER_MANAGED_ENV, raising=False)
    if nested:
        # A pool created inside a TRT-LLM-managed worker replaces the inherited slot.
        monkeypatch.setenv(_FLASHINFER_WORKSPACE_ENV, str(tmp_path / "parent-slot"))
        monkeypatch.setenv(_FLASHINFER_MANAGED_ENV, "1")
    if explicit_cubin_dir:
        monkeypatch.setenv(_FLASHINFER_CUBIN_ENV, str(tmp_path / "cubins"))
    workspace_root = tmp_path / "workspaces"
    monkeypatch.setattr(mpi_session, "_FLASHINFER_WORKSPACE_ROOT", str(workspace_root))
    session = mpi_session.MpiPoolSession(n_workers=2)
    try:
        worker_envs = session.submit_sync(_worker_flashinfer_env)
    finally:
        session.shutdown()

    workspaces = {workspace for workspace, _ in worker_envs}
    assert len(workspaces) == 2
    assert all(Path(workspace).is_dir() for workspace in workspaces)
    assert all(Path(workspace).parent == workspace_root for workspace in workspaces)
    # Unset means FlashInfer derives the artifact cache from each isolated
    # workspace, so downloaded compiler inputs stay per-rank.
    expected_cubin = str(tmp_path / "cubins") if explicit_cubin_dir else None
    assert all(cubin == expected_cubin for _, cubin in worker_envs)


def test_mpi_pool_propagates_explicit_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    explicit = str(tmp_path / "explicit")
    monkeypatch.delenv(_FLASHINFER_ISOLATION_ENV, raising=False)
    monkeypatch.setenv(_FLASHINFER_WORKSPACE_ENV, explicit)
    session = mpi_session.MpiPoolSession(n_workers=2)
    try:
        worker_envs = session.submit_sync(_worker_flashinfer_env)
    finally:
        session.shutdown()

    assert all(workspace == explicit for workspace, _ in worker_envs)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "parent_env, env_overrides, mpi_info, expected_python_args, expected_env, absent_keys",
    [
        pytest.param(
            {"TRTLLM_CACHE_DIR": "/unified-cache"},
            None,
            {"env": "CCACHE_DIR=/spawn-ccache"},
            [
                "-c",
                mpi_session._WORKER_ENV_BOOTSTRAP + mpi_session._FLASHINFER_WORKER_BOOTSTRAP,
                "/unified-cache/flashinfer",
            ],
            {
                "TRTLLM_CACHE_DIR": "/unified-cache",
                "CCACHE_DIR": "/spawn-ccache",
            },
            {_FLASHINFER_WORKSPACE_ENV},
            id="unified_cache_and_mpi_info",
        ),
        pytest.param(
            {
                "TRTLLM_CACHE_DIR": "/unified-cache",
                _FLASHINFER_WORKSPACE_ENV: "/unified-cache/flashinfer",
                _FLASHINFER_MANAGED_ENV: "1",
            },
            {_FLASHINFER_WORKSPACE_ENV: "/explicit"},
            None,
            _PLAIN_WORKER_ARGS,
            {_FLASHINFER_WORKSPACE_ENV: "/explicit"},
            {_FLASHINFER_MANAGED_ENV},
            id="explicit_override_beats_unified_cache",
        ),
    ],
)
def test_create_mpi_pool_executor_configures_worker_options(
    monkeypatch: pytest.MonkeyPatch,
    captured_mpi_pool_kwargs: dict[str, object],
    parent_env: dict[str, str],
    env_overrides: dict[str, str] | None,
    mpi_info: dict[str, str] | None,
    expected_python_args: list[str],
    expected_env: dict[str, str],
    absent_keys: set[str],
) -> None:
    for name in (
        "CCACHE_DIR",
        "FLASHINFER_NVCC_LAUNCHER",
        "TRTLLM_FLASHINFER_CCACHE_MANAGED_LAUNCHER",
        "TRTLLM_FLASHINFER_CCACHE_COMMAND",
    ):
        monkeypatch.delenv(name, raising=False)
    for key, value in parent_env.items():
        monkeypatch.setenv(key, value)

    def marker_init(*_args: object) -> None:
        pass

    mpi_session.create_mpi_pool_executor(
        2,
        marker_init,
        (1,),
        env=env_overrides,
        mpi_info=mpi_info,
        path=sys.path,
    )

    assert captured_mpi_pool_kwargs["max_workers"] == 2
    assert captured_mpi_pool_kwargs["python_args"] == expected_python_args
    assert captured_mpi_pool_kwargs["mpi_info"] == mpi_info
    assert captured_mpi_pool_kwargs["path"] == sys.path
    assert captured_mpi_pool_kwargs["initializer"] is marker_init
    assert captured_mpi_pool_kwargs["initargs"] == (1,)
    env = captured_mpi_pool_kwargs["env"]
    assert isinstance(env, dict)
    for key, value in expected_env.items():
        assert env.get(key) == value
    for key in absent_keys:
        assert key not in env


@pytest.mark.parametrize("mpi_pool_executor", [2], indirect=True)
def test_mpi_pool_executor_fixture_isolates_flashinfer_workspaces(
    flashinfer_workspace_root: Path,
    mpi_pool_executor: MPIPoolExecutor,
) -> None:
    pids = _probe_each_worker(mpi_pool_executor, 2, os.getpid)
    workspaces = _probe_each_worker(mpi_pool_executor, 2, os.getenv, _FLASHINFER_WORKSPACE_ENV)
    cubin_dirs = _probe_each_worker(mpi_pool_executor, 2, os.getenv, _FLASHINFER_CUBIN_ENV)
    managed = _probe_each_worker(mpi_pool_executor, 2, os.getenv, _FLASHINFER_MANAGED_ENV)

    assert len(set(pids)) == 2
    expected_workspaces = {
        str(flashinfer_workspace_root / "rank-0"),
        str(flashinfer_workspace_root / "rank-1"),
    }
    assert set(workspaces) == expected_workspaces
    assert all(Path(ws).is_dir() for ws in expected_workspaces)
    assert cubin_dirs == [None, None]
    assert managed == ["1", "1"]
