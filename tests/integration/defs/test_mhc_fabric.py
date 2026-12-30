# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the exact MPI rank bodies on the GB300 single-domain worker pool."""

import pytest
from mpi4py import MPI

from defs.conftest import unittest_path
from tensorrt_llm.executor.mpi_session import get_mpi_world_size
from tensorrt_llm.executor.utils import create_mpi_comm_session
from tensorrt_llm.llmapi.mpi_session import RemoteMpiCommSessionClient


def _worker(path: str, size: int) -> int:
    import runpy

    return runpy.run_path(path, run_name="mhc_fabric_worker")["_run_fabric"](size)


def _check_workers(size: int) -> None:
    assert get_mpi_world_size() == size and MPI.COMM_WORLD.size == 1
    session = create_mpi_comm_session(size)
    assert isinstance(session, RemoteMpiCommSessionClient)
    path = unittest_path() / (
        "_torch/modeling_v2/models/deepseek_v41/ops/residual/"
        "test_modeling_v2_hc_allreduce_post_collapse_norm.py"
    )
    results = session.submit_sync(_worker, str(path), size)
    if isinstance(results, BaseException):
        raise results
    assert sorted(results) == list(range(size))


@pytest.mark.skip_device_not_contain(["GB300"])
@pytest.mark.skip_less_mpi_world_size(8)
@pytest.mark.timeout(840)
def test_dkg_tp8():
    _check_workers(8)


@pytest.mark.skip_device_not_contain(["GB300"])
@pytest.mark.skip_less_mpi_world_size(24)
@pytest.mark.timeout(840)
def test_replica_tp8():
    _check_workers(24)
