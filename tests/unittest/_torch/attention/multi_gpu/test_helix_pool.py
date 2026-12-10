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

import pytest
from _torch.attention.multi_gpu.helix_test_utils import (
    _isolated_worker_process_state,
    _MPIPoolGroup,
)

_ResultT = TypeVar("_ResultT")
_SIGNATURE = (("test-path",), (("TLLM_TEST", "1"),))
_OTHER_SIGNATURE = (("other-path",), (("TLLM_TEST", "2"),))


class _FakeExecutor:
    def __init__(self, world_size: int, fail: bool) -> None:
        self.world_size = world_size
        self.fail = fail
        self.map_calls = 0
        self.shutdown_calls: list[tuple[bool, bool]] = []

    def map(
        self,
        fn: Callable[..., _ResultT],
        *iterables: Iterable[object],
    ) -> Iterator[_ResultT]:
        self.map_calls += 1
        if self.fail:
            raise RuntimeError("injected worker failure")
        return map(fn, *iterables)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        self.shutdown_calls.append((wait, cancel_futures))


class _FakeExecutorFactory:
    def __init__(self, failures: tuple[bool, ...] = ()) -> None:
        self._failures = iter(failures)
        self.executors: list[_FakeExecutor] = []

    def __call__(self, world_size: int) -> _FakeExecutor:
        executor = _FakeExecutor(world_size, next(self._failures, False))
        self.executors.append(executor)
        return executor


def test_mpi_pool_group_reuses_by_world_size_and_closes() -> None:
    factory = _FakeExecutorFactory()
    group = _MPIPoolGroup(factory, lambda: _SIGNATURE)

    with group.executor(2) as first:
        assert list(first.map(lambda value: value + 1, [1])) == [2]
    with group.executor(2) as second:
        assert second is first
    with group.executor(4) as third:
        assert third is not first

    assert [executor.world_size for executor in factory.executors] == [2, 4]
    group.shutdown()
    assert [executor.shutdown_calls for executor in factory.executors] == [
        [(True, True)],
        [(True, True)],
    ]


def test_mpi_pool_group_rebuilds_after_worker_failure() -> None:
    factory = _FakeExecutorFactory((True, False))
    group = _MPIPoolGroup(factory, lambda: _SIGNATURE)

    with pytest.raises(RuntimeError, match="injected worker failure"):
        with group.executor(2) as executor:
            list(executor.map(lambda value: value, [1]))

    assert factory.executors[0].shutdown_calls == [(True, True)]
    with group.executor(2) as executor:
        assert executor is factory.executors[1]
        assert list(executor.map(lambda value: value, [2])) == [2]
    group.shutdown()
    assert factory.executors[1].shutdown_calls == [(True, True)]


def test_mpi_pool_group_rebuilds_after_parent_state_change() -> None:
    factory = _FakeExecutorFactory()
    signature = [_SIGNATURE]
    group = _MPIPoolGroup(factory, lambda: signature[0])

    with group.executor(2) as first:
        pass
    signature[0] = _OTHER_SIGNATURE
    with group.executor(2) as second:
        assert second is not first

    assert factory.executors[0].shutdown_calls == [(True, True)]
    group.shutdown()
    assert factory.executors[1].shutdown_calls == [(True, True)]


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
