# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise both CUDA vote transports in the two-GPU Ray pre-merge job."""

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

_CASES = (
    "test_staging_allocated_in_inference_mode_is_written_outside_it",
    "test_the_sm_free_transport_activates_through_torchdist",
)


def pytest_runtest_logreport(report):
    if report.when == "call" and report.passed:
        _passed.append(report.nodeid.split("::")[-1])


_passed = []


@pytest.mark.gpu2
def test_two_rank_votes():
    env = dict(
        os.environ, TLLM_DISABLE_MPI="1", TLLM_CUDA_OBJECT_COLLECTIVES="1", PYTEST_ADDOPTS=""
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        str(Path(__file__).resolve()),
    ]
    with subprocess.Popen(command, env=env, start_new_session=True) as launcher:
        try:
            assert launcher.wait(timeout=420) == 0
        except subprocess.TimeoutExpired:
            os.killpg(launcher.pid, signal.SIGTERM)
            try:
                launcher.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(launcher.pid, signal.SIGKILL)
                launcher.wait()
            raise


if __name__ == "__main__":
    module = (
        Path(__file__).resolve().parents[2] / "distributed/test_torchdist_object_collectives.py"
    )
    status = pytest.main(
        ["--noconftest", "-o", "addopts=", "-v", *(f"{module}::{case}" for case in _CASES)],
        plugins=[sys.modules[__name__]],
    )
    assert status == 0 and sorted(_passed) == sorted(_CASES), _passed
