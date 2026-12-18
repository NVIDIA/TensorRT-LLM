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

import os
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TypeVar

import _torch.attention.multi_gpu.helix_test_utils as helix_test_utils
import pytest
from _torch.attention.multi_gpu.helix_test_utils import (
    _initialize_mpi_worker,
    _isolated_worker_process_state,
    _MPIPoolGroup,
    _PoolProcessState,
)

_ResultT = TypeVar("_ResultT")
_PROCESS_STATE = _PoolProcessState(
    python_path=("test-path",),
    environment=(("TLLM_TEST", "1"),),
    working_directory="/test-working-directory",
    temporary_directory=None,
)


class _FakeExecutor:
    def __init__(
        self,
        world_size: int,
        process_state: _PoolProcessState,
        failure_mode: str | None,
    ) -> None:
        self.world_size = world_size
        self.process_state = process_state
        self.failure_mode = failure_mode
        self.map_calls = 0
        self.shutdown_calls: list[tuple[bool, bool]] = []

    def map(
        self,
        fn: Callable[..., _ResultT],
        *iterables: Iterable[object],
    ) -> Iterator[_ResultT]:
        self.map_calls += 1
        if self.failure_mode == "map":
            raise RuntimeError("injected worker failure")
        if self.failure_mode == "iteration":

            def fail_during_iteration() -> Iterator[_ResultT]:
                raise RuntimeError("injected delayed worker failure")
                yield

            return fail_during_iteration()
        return map(fn, *iterables)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        self.shutdown_calls.append((wait, cancel_futures))


class _FakeExecutorFactory:
    def __init__(self, failure_modes: tuple[str | None, ...] = ()) -> None:
        self._failure_modes = iter(failure_modes)
        self.executors: list[_FakeExecutor] = []

    def __call__(
        self,
        world_size: int,
        process_state: _PoolProcessState,
    ) -> _FakeExecutor:
        executor = _FakeExecutor(
            world_size,
            process_state,
            next(self._failure_modes, None),
        )
        self.executors.append(executor)
        return executor


def test_mpi_pool_group_keeps_only_latest_world_size() -> None:
    factory = _FakeExecutorFactory()
    group = _MPIPoolGroup(factory, lambda: _PROCESS_STATE)

    with group.executor(2) as first:
        assert list(first.map(lambda value: value + 1, [1])) == [2]
    with group.executor(2) as second:
        assert second is first
    with group.executor(4) as third:
        assert third is not first
        assert first.shutdown_calls == [(True, True)]
    with group.executor(2) as fourth:
        assert fourth is not first
        assert fourth is not third
        assert third.shutdown_calls == [(True, True)]

    assert [executor.world_size for executor in factory.executors] == [2, 4, 2]
    group.shutdown()
    assert [executor.shutdown_calls for executor in factory.executors] == [
        [(True, True)],
        [(True, True)],
        [(True, True)],
    ]


def test_mpi_pool_group_rebuilds_after_worker_failure() -> None:
    factory = _FakeExecutorFactory(("map", None))
    group = _MPIPoolGroup(factory, lambda: _PROCESS_STATE)

    with pytest.raises(RuntimeError, match="injected worker failure"):
        with group.executor(2) as executor:
            list(executor.map(lambda value: value, [1]))

    assert factory.executors[0].shutdown_calls == [(True, True)]
    with group.executor(2) as executor:
        assert executor is factory.executors[1]
        assert list(executor.map(lambda value: value, [2])) == [2]
    group.shutdown()
    assert factory.executors[1].shutdown_calls == [(True, True)]


def test_mpi_pool_group_rebuilds_after_delayed_worker_failure() -> None:
    factory = _FakeExecutorFactory(("iteration", None))
    group = _MPIPoolGroup(factory, lambda: _PROCESS_STATE)

    with pytest.raises(RuntimeError, match="injected delayed worker failure"):
        with group.executor(2) as executor:
            list(executor.map(lambda value: value, [1]))

    assert factory.executors[0].shutdown_calls == [(True, True)]
    with group.executor(2) as executor:
        assert executor is factory.executors[1]
    group.shutdown()
    assert factory.executors[1].shutdown_calls == [(True, True)]


def test_mpi_pool_group_rebuilds_after_parent_state_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    environment_key = "TLLM_HELIX_POOL_SIGNATURE_TEST"
    case_directory = tmp_path / "case"
    case_directory.mkdir()
    factory = _FakeExecutorFactory()
    group = _MPIPoolGroup(factory)

    with _isolated_worker_process_state(cuda_device=None):
        monkeypatch.delenv(environment_key, raising=False)
        with group.executor(2):
            pass

        monkeypatch.setenv(environment_key, "set")
        with group.executor(2):
            pass

        monkeypatch.delenv(environment_key)
        with group.executor(2):
            pass

        os.chdir(case_directory)
        with group.executor(2):
            pass

        tempfile.tempdir = str(tmp_path / "temporary")
        with group.executor(2):
            pass

        sys.path.append(str(tmp_path / "python"))
        with group.executor(2):
            pass

        group.shutdown()

    assert len(factory.executors) == 6
    assert all(executor.shutdown_calls == [(True, True)] for executor in factory.executors)
    assert environment_key not in dict(factory.executors[0].process_state.environment)
    assert dict(factory.executors[1].process_state.environment)[environment_key] == "set"
    assert environment_key not in dict(factory.executors[2].process_state.environment)
    assert factory.executors[3].process_state.working_directory == str(case_directory)
    assert factory.executors[4].process_state.temporary_directory == str(tmp_path / "temporary")
    assert factory.executors[5].process_state.python_path[-1] == str(tmp_path / "python")


def test_case_scoped_environment_does_not_rebuild_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _FakeExecutorFactory()
    group = _MPIPoolGroup(factory)

    monkeypatch.setenv("PYTEST_CURRENT_TEST", "first case")
    with group.executor(2) as first:
        pass
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "second case")
    with group.executor(2) as second:
        assert second is first

    assert len(factory.executors) == 1
    group.shutdown()


def test_mpi_worker_initializer_replaces_process_state(tmp_path: Path) -> None:
    worker_directory = tmp_path / "worker"
    worker_directory.mkdir()
    worker_temp = str(tmp_path / "temporary")
    worker_path = ("worker-path",)

    with _isolated_worker_process_state(cuda_device=None):
        os.environ.pop("TLLM_JIT_SHARE_PROCESS", None)
        os.environ.pop("TRTLLM_FLASHINFER_WORKSPACE_MANAGED", None)
        os.environ["STALE_PARENT_VALUE"] = "stale"
        _initialize_mpi_worker(
            worker_path,
            (("EXPECTED_PARENT_VALUE", "current"),),
            str(worker_directory),
            worker_temp,
        )

        assert tuple(sys.path) == worker_path
        assert dict(os.environ) == {"EXPECTED_PARENT_VALUE": "current"}
        assert os.getcwd() == str(worker_directory)
        assert tempfile.tempdir == worker_temp


def test_mpi_worker_initializer_preserves_process_local_runtime_state(tmp_path: Path) -> None:
    worker_directory = tmp_path / "worker"
    worker_directory.mkdir()

    with _isolated_worker_process_state(cuda_device=None):
        os.environ.update(
            {
                "FLASHINFER_WORKSPACE_BASE": "/worker/flashinfer",
                "STALE_PARENT_VALUE": "stale",
                "TLLM_JIT_SHARE_DIR": "/worker/jit",
                "TLLM_JIT_SHARE_PROCESS": "worker-process",
                "TLLM_JIT_SHARE_WAIT_S": "stale-control",
                "TRTLLM_FLASHINFER_WORKSPACE_MANAGED": "1",
            }
        )
        _initialize_mpi_worker(
            ("worker-path",),
            (
                ("EXPECTED_PARENT_VALUE", "current"),
                ("FLASHINFER_WORKSPACE_BASE", "/parent/flashinfer"),
                ("TLLM_JIT_SHARE_DIR", "/parent/jit"),
                ("TLLM_JIT_SHARE_PROCESS", "parent-process"),
                ("TLLM_JIT_SHARE_WAIT_S", "parent-control"),
            ),
            str(worker_directory),
            None,
        )

        assert os.environ["EXPECTED_PARENT_VALUE"] == "current"
        assert os.environ["FLASHINFER_WORKSPACE_BASE"] == "/worker/flashinfer"
        assert os.environ["TRTLLM_FLASHINFER_WORKSPACE_MANAGED"] == "1"
        assert os.environ["TLLM_JIT_SHARE_DIR"] == "/worker/jit"
        assert os.environ["TLLM_JIT_SHARE_PROCESS"] == "worker-process"
        assert os.environ["TLLM_JIT_SHARE_WAIT_S"] == "parent-control"
        assert "STALE_PARENT_VALUE" not in os.environ


def test_create_mpi_pool_waits_for_worker_process_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions = []

    class _FakeMpiPoolSession:
        def __init__(
            self,
            n_workers: int,
            wait_shutdown: bool,
        ) -> None:
            self.n_workers = n_workers
            self.wait_shutdown = wait_shutdown
            self.mpi_pool = _FakeExecutor(n_workers, _PROCESS_STATE, None)
            self.initializer_calls: list[tuple[Callable[..., object], tuple[object, ...]]] = []
            self.shutdown_calls: list[bool] = []
            sessions.append(self)

        def submit_sync(
            self,
            fn: Callable[..., object],
            *args: object,
        ) -> list[None]:
            self.initializer_calls.append((fn, args))
            return [None] * self.n_workers

        def shutdown(self, wait: bool = True) -> None:
            self.shutdown_calls.append(wait)
            self.mpi_pool = None

    monkeypatch.setattr(helix_test_utils, "MpiPoolSession", _FakeMpiPoolSession)
    executor = helix_test_utils._create_mpi_pool(2, _PROCESS_STATE)
    session = sessions[0]

    assert session.wait_shutdown is True
    assert session.initializer_calls == [
        (
            _initialize_mpi_worker,
            (
                _PROCESS_STATE.python_path,
                _PROCESS_STATE.environment,
                _PROCESS_STATE.working_directory,
                _PROCESS_STATE.temporary_directory,
            ),
        )
    ]
    assert list(executor.map(lambda value: value + 1, [1])) == [2]

    executor.shutdown(wait=True, cancel_futures=True)
    assert session.shutdown_calls == [True]


def test_isolated_executor_closes_cached_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _FakeExecutorFactory()
    group = _MPIPoolGroup(factory)
    with group.executor(2):
        pass

    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setattr(helix_test_utils, "_active_mpi_pool_group", group)
    monkeypatch.setattr(helix_test_utils, "_create_mpi_pool", factory)
    with helix_test_utils.mpi_pool_executor(1) as isolated:
        assert factory.executors[0].shutdown_calls == [(True, True)]
        assert isolated.world_size == 1

    assert factory.executors[1].shutdown_calls == [(True, True)]


def test_mpi_pool_rejects_xdist_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = _FakeExecutorFactory()
    monkeypatch.setattr(helix_test_utils, "_create_mpi_pool", factory)
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")

    with pytest.raises(RuntimeError, match="no_xdist serial phase"):
        with helix_test_utils.mpi_pool_executor(2):
            pass

    assert factory.executors == []


def test_worker_process_state_is_restored_without_cuda(tmp_path: Path) -> None:
    environment_key = "TLLM_HELIX_POOL_STATE_TEST"
    original_environment = os.environ.get(environment_key)
    original_path = list(sys.path)
    original_working_directory = os.getcwd()
    original_temporary_directory = tempfile.tempdir
    case_directory = tmp_path / "case"
    case_directory.mkdir()

    with _isolated_worker_process_state(cuda_device=None):
        os.environ[environment_key] = "changed"
        sys.path.append(str(tmp_path / "python"))
        os.chdir(case_directory)
        tempfile.tempdir = str(tmp_path / "temporary")

    if original_environment is None:
        assert environment_key not in os.environ
    else:
        assert os.environ[environment_key] == original_environment
    assert sys.path == original_path
    assert os.getcwd() == original_working_directory
    assert tempfile.tempdir == original_temporary_directory
