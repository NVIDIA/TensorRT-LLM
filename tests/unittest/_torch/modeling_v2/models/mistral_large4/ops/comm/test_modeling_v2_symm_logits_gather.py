# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the shared `symm_logits_gather_softcap` entry."""

from __future__ import annotations

import importlib.util
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from test_common.multicast import check_multicast

__extra_import_path__ = ["../../../../comm"]
import _rank_job  # noqa: E402 -- needs the path declared above

_HERE = Path(__file__).resolve().parent
_MATRIX = _HERE / "_symm_logits_gather_op_matrix.py"
_LAUNCH_ENV = "MODELING_V2_MPI_LAUNCH"
_LAUNCHER_GRACE_S = 300
_WORLD_SIZE = 4
_DROPPED = ("TLLM_DISABLE_MPI",)
_DROPPED_PREFIXES = ("PMIX_", "PMI_", "OMPI_", "SLURM_", "PRTE_")


def _supported_devices() -> int:
    """How many of the devices the job would claim are sm_103 or sm_107."""
    if not torch.cuda.is_available():
        return 0
    claimed = range(min(torch.cuda.device_count(), _WORLD_SIZE))
    return sum(torch.cuda.get_device_capability(i) in ((10, 3), (10, 7)) for i in claimed)


def _env() -> dict:
    repo_root = _HERE.parents[7]
    env = dict(os.environ)
    installed = importlib.util.find_spec("tensorrt_llm")
    if installed is None or Path(installed.origin).resolve().parents[1] == repo_root:
        assert (repo_root / "tensorrt_llm").is_dir(), f"expected repo root at {repo_root}"
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(repo_root), env.get("PYTHONPATH", "")) if p
        )
    return env


def _constants():
    spec = importlib.util.spec_from_file_location(_MATRIX.stem, _MATRIX)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.no_xdist
def test_symm_logits_gather_world4() -> None:
    if _supported_devices() < _WORLD_SIZE:
        pytest.skip(f"the world-4 cells need {_WORLD_SIZE} sm_103/sm_107 GPUs")
    check_multicast(_WORLD_SIZE)
    _rank_job.run("symm_logits_gather", world_size=_WORLD_SIZE, directory=_HERE)


@pytest.mark.no_xdist
def test_symm_logits_gather_multinode_mpi_ranks() -> None:
    if _supported_devices() < _WORLD_SIZE:
        pytest.skip(f"the multi-node cells need {_WORLD_SIZE} sm_103/sm_107 GPUs per node")
    launch = os.environ.get(_LAUNCH_ENV, "").strip()
    if not launch:
        pytest.skip(f"the world-8/16 cells need multiple nodes; set {_LAUNCH_ENV} to a launcher")
    deadline = _constants().MPI_DEADLINE_S + _LAUNCHER_GRACE_S
    env = {
        k: v for k, v in _env().items() if k not in _DROPPED and not k.startswith(_DROPPED_PREFIXES)
    }
    command = [*shlex.split(launch), sys.executable, str(_MATRIX), "--mpi-rank-worker"]
    job = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        code = job.wait(timeout=deadline)
    except subprocess.TimeoutExpired:
        os.killpg(job.pid, signal.SIGTERM)
        try:
            job.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(job.pid, signal.SIGKILL)
            job.wait()
        raise AssertionError(f"the multi-node job did not finish in {deadline}s (wedged)") from None
    assert code == 0, f"the multi-node job exited {code}: {shlex.join(command)}"
