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
from unittest.mock import MagicMock, patch

import _torch.attention.multi_gpu.helix_test_utils as helix_test_utils
import pytest
from _torch.attention.multi_gpu.helix_test_utils import (
    _initialize_mpi_worker,
    _isolated_worker_process_state,
    _MPIPoolGroup,
    _PoolProcessState,
)

from tensorrt_llm import _local_cache

pytestmark = pytest.mark.cpu_only

_ResultT = TypeVar("_ResultT")
_PROCESS_STATE = _PoolProcessState(
    python_path=("test-path",),
    environment=(("TLLM_TEST", "1"),),
    working_directory="/test-working-directory",
    temporary_directory=None,
)


@pytest.fixture
def _preserve_process_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Restore process state independently of the worker helper under test."""
    monkeypatch.chdir(os.getcwd())
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    with patch.dict(os.environ):
        yield


class _FakeExecutor:
    def __init__(
        self,
        world_size: int,
        process_state: _PoolProcessState,
        failure_mode: str | None,
        events: list[tuple[str, int]],
    ) -> None:
        self.world_size = world_size
        self.process_state = process_state
        self.failure_mode = failure_mode
        self.events = events
        self.map_calls = 0
        self.shutdown_calls: list[tuple[bool, bool]] = []

    def initialize(self) -> None:
        pass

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
        self.events.append(("shutdown", self.world_size))


class _FakeExecutorFactory:
    def __init__(self, failure_modes: tuple[str | None, ...] = ()) -> None:
        self._failure_modes = iter(failure_modes)
        self.events: list[tuple[str, int]] = []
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
            self.events,
        )
        self.events.append(("create", world_size))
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
    with group.executor(2) as fourth:
        assert fourth is not first
        assert fourth is not third

    group.shutdown()
    assert factory.events == [
        ("create", 2),
        ("shutdown", 2),
        ("create", 4),
        ("shutdown", 4),
        ("create", 2),
        ("shutdown", 2),
    ]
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


@pytest.mark.usefixtures("_preserve_process_state")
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


@pytest.mark.usefixtures("_preserve_process_state")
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


@pytest.mark.usefixtures("_preserve_process_state")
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


@pytest.mark.usefixtures("_preserve_process_state")
@pytest.mark.parametrize("explicit_override", (None, "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"))
def test_mpi_worker_initializer_preserves_local_cache_slots(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    explicit_override: str | None,
) -> None:
    locks: list[int] = []
    monkeypatch.setattr(_local_cache, "_held_locks", locks)
    monkeypatch.setattr(_local_cache, "_managed_paths", {})
    base_environment = {"TRTLLM_LOCAL_CACHE_DIR": str(tmp_path / "cache")}
    if explicit_override is not None:
        base_environment[explicit_override] = str(tmp_path / "user-cache")
    parent_environment = base_environment.copy()
    cache_keys = ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR")
    worker_caches: list[dict[str, str]] = []
    try:
        assert _local_cache.setup(parent_environment) is not None
        for _ in range(2):
            worker_environment = base_environment.copy()
            assert _local_cache.setup(worker_environment) is not None
            expected = {key: worker_environment[key] for key in cache_keys}
            with _isolated_worker_process_state(cuda_device=None):
                os.environ.clear()
                os.environ.update(worker_environment)
                _initialize_mpi_worker(
                    tuple(sys.path),
                    tuple(parent_environment.items()),
                    str(tmp_path),
                    None,
                )
                for _ in range(2):
                    with _isolated_worker_process_state(cuda_device=None):
                        assert {key: os.environ[key] for key in cache_keys} == expected
                        os.environ.update({key: "case-mutation" for key in cache_keys})
                worker_caches.append(expected)

        for key in cache_keys:
            if key == explicit_override:
                assert worker_caches[0][key] == worker_caches[1][key] == base_environment[key]
            else:
                assert len({parent_environment[key], *(cache[key] for cache in worker_caches)}) == 3
    finally:
        for fd in locks:
            os.close(fd)


@pytest.mark.parametrize("failure_phase", ("replacement", "case", "initialization"))
def test_mpi_pool_group_waits_for_worker_process_exit(
    monkeypatch: pytest.MonkeyPatch,
    failure_phase: str,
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
            self._worker_identities = ((101, b"first"), (102, b"second"))
            self.mpi_pool = _FakeExecutor(n_workers, _PROCESS_STATE, None, [])
            self.initializer_calls: list[tuple[Callable[..., object], tuple[object, ...]]] = []
            self.shutdown_calls: list[bool] = []
            sessions.append(self)

        def submit_sync(
            self,
            fn: Callable[..., object],
            *args: object,
        ) -> list[None]:
            self.initializer_calls.append((fn, args))
            if failure_phase == "initialization" and len(sessions) == 1:
                raise RuntimeError("injected initialization failure")
            return [None] * self.n_workers

        def shutdown(self, wait: bool = True) -> None:
            self.shutdown_calls.append(wait)
            self.mpi_pool = None

    monkeypatch.setattr(helix_test_utils, "MpiPoolSession", _FakeMpiPoolSession)
    starts = {102: b"second"}
    monkeypatch.setattr(helix_test_utils, "_process_start_time", starts.get)
    group = _MPIPoolGroup(process_state_factory=lambda: _PROCESS_STATE)
    if failure_phase == "replacement":
        with group.executor(2) as executor:
            assert list(executor.map(lambda value: value + 1, [1])) == [2]
    else:
        with pytest.warns(RuntimeWarning, match="worker 102"):
            with pytest.raises(RuntimeError, match=f"injected {failure_phase} failure"):
                with group.executor(2):
                    raise RuntimeError("injected case failure")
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

    if failure_phase == "replacement":
        with pytest.raises(TimeoutError, match="worker 102"):
            group.shutdown()

    # A retry at the original size must not reuse the disconnected pool.
    for size in (2, 4):
        with pytest.raises(TimeoutError, match="worker 102"):
            with group.executor(size):
                pytest.fail("A worker still owns its GPU.")
        assert len(sessions) == 1

    starts[102] = b"recycled"
    with group.executor(4):
        assert sessions[1] is not session
    assert len(sessions) == 2
    assert session.shutdown_calls and all(session.shutdown_calls)
    group.shutdown()
    assert sessions[1].shutdown_calls == [True]


def test_isolated_executor_closes_cached_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _FakeExecutorFactory()
    group = _MPIPoolGroup(factory)
    with group.executor(2):
        pass

    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    monkeypatch.setattr(helix_test_utils, "_active_mpi_pool_group", group)
    isolated_pool = MagicMock()

    def create_isolated_pool(*, max_workers: int, path: list[str]) -> MagicMock:
        factory.events.append(("isolated-create", max_workers))
        return isolated_pool

    with patch.object(
        helix_test_utils, "create_mpi_pool_executor", side_effect=create_isolated_pool
    ) as pool:
        with helix_test_utils.mpi_pool_executor(1) as isolated:
            assert factory.executors[0].shutdown_calls == [(True, True)]
            assert isolated is isolated_pool.__enter__.return_value
        pool.assert_called_once_with(max_workers=1, path=sys.path)
        isolated_pool.__exit__.assert_called_once()
        assert factory.events == [("create", 2), ("shutdown", 2), ("isolated-create", 1)]


def test_mpi_pool_rejects_xdist_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = _FakeExecutorFactory()
    monkeypatch.setattr(helix_test_utils, "_active_mpi_pool_group", _MPIPoolGroup(factory))
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")

    with pytest.raises(RuntimeError, match="no_xdist serial phase"):
        with helix_test_utils.mpi_pool_executor(2):
            pass

    assert factory.executors == []


@pytest.mark.usefixtures("_preserve_process_state")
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
