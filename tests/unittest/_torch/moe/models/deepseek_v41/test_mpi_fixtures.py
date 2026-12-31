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
"""Shared MPI setup for DeepSeek V4.1 MoE and attention-DP tests.

The test_ prefix lets CBTS track the test modules that import these fixtures.
"""

import os
import sys
from collections.abc import Iterator

import cloudpickle
import pytest
import torch
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor

from tensorrt_llm._utils import get_sm_version, mpi_comm, mpi_rank, mpi_world_size
from tensorrt_llm.executor.mpi_session import create_mpi_pool_executor

cloudpickle.register_pickle_by_value(sys.modules[__name__])


def _init_worker(paths: list[str]) -> None:
    sys.path[:] = paths
    # Resolve __extra_import_path__ imports, such as test_modeling_deepseekv41's, as pytest does.
    import test_common.magic_import  # noqa: F401

    os.environ["TRTLLM_FORCE_COMM_METHOD"] = "ALLGATHER"
    os.environ["ENABLE_PERFECT_ROUTER"] = "0"
    # Keep torch backend proxies out of the initializer's pickle.
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False


def _local_mpi_topology() -> tuple[int, int]:
    local_comm = mpi_comm().Split_type(MPI.COMM_TYPE_SHARED)
    try:
        local_rank, local_size = local_comm.Get_rank(), local_comm.Get_size()
    finally:
        local_comm.Free()
    assert len(set(mpi_comm().allgather(local_size))) == 1, "Requires equal ranks per node"
    assert mpi_rank() % local_size == local_rank, "Requires node-major MPI rank placement"
    return local_rank, local_size


@pytest.fixture(scope="module")
def parallel_moe_executor(
    request: pytest.FixtureRequest,
) -> Iterator[tuple[MPIPoolExecutor, int] | None]:
    world_size = request.param
    if mpi_world_size() > 1:
        if mpi_world_size() != world_size:
            pytest.skip(f"Requires MPI world size {world_size}, got {mpi_world_size()}")
        local_rank, local_size = _local_mpi_topology()
        reason = None
        if not torch.cuda.is_available() or torch.cuda.device_count() < local_size:
            reason = f"Requires {local_size} visible CUDA GPUs per node"
        else:
            torch.cuda.set_device(local_rank)
            if get_sm_version() not in (100, 103):
                reason = "DS-V4.1 MXFP4/MXFP8 regression requires Blackwell SM100/SM103"
        reasons = mpi_comm().allgather(reason)
        if any(reasons):
            pytest.skip(f"MPI GPU requirements not met: {reasons}")
        with pytest.MonkeyPatch.context() as settings:
            settings.setenv("TRTLLM_FORCE_COMM_METHOD", "ALLGATHER")
            settings.setenv("ENABLE_PERFECT_ROUTER", "0")
            settings.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
            yield None
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"Requires {world_size} visible CUDA GPUs")
    if get_sm_version() not in (100, 103):
        pytest.skip("DS-V4.1 MXFP4/MXFP8 regression requires Blackwell SM100/SM103")
    if world_size == 1:
        with pytest.MonkeyPatch.context() as settings:
            settings.setenv("TRTLLM_FORCE_COMM_METHOD", "ALLGATHER")
            settings.setenv("ENABLE_PERFECT_ROUTER", "0")
            settings.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
            yield None
        return
    with create_mpi_pool_executor(
        max_workers=world_size, initializer=_init_worker, initargs=(sys.path,)
    ) as executor:
        yield executor, getattr(executor, "num_workers", world_size)
