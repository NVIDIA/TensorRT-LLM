# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the sm_107 tp target's `symm_logits_gather_softcap`."""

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

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires VR200/SM107",
)

_HERE = Path(__file__).resolve().parent
_MATRIX = _HERE / "_symm_logits_gather_op_matrix.py"
_LAUNCH_ENV = "MODELING_V2_MPI_LAUNCH"
_LAUNCHER_GRACE_S = 300
_WORLD_SIZE = 4
_DROPPED = ("TLLM_DISABLE_MPI",)
_DROPPED_PREFIXES = ("PMIX_", "PMI_", "OMPI_", "SLURM_", "PRTE_")


def _env() -> dict:
    repo_root = _HERE.parents[8]
    assert (repo_root / "tensorrt_llm").is_dir(), f"expected repo root at {repo_root}"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(repo_root), env.get("PYTHONPATH", "")) if p)
    return env


def _constants():
    spec = importlib.util.spec_from_file_location(_MATRIX.stem, _MATRIX)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.no_xdist
def test_symm_logits_gather_world4() -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        [d for d in visible.split(",") if d.strip()]
        if visible
        else [str(i) for i in range(torch.cuda.device_count())]
    )
    if len(devices) < _WORLD_SIZE:
        pytest.skip(f"the world-4 cells need {_WORLD_SIZE} devices, {len(devices)} visible")
    env = dict(_env(), CUDA_VISIBLE_DEVICES=",".join(devices[:_WORLD_SIZE]))
    completed = subprocess.run(
        [sys.executable, str(_MATRIX)],
        env=env,
        capture_output=True,
        text=True,
        timeout=_constants().DEADLINE_S + _LAUNCHER_GRACE_S,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"{_MATRIX.name} exited {completed.returncode}\n"
            f"--- stdout ---\n{completed.stdout}\n--- stderr ---\n{completed.stderr}"
        )


@pytest.mark.no_xdist
def test_symm_logits_gather_multinode_mpi_ranks() -> None:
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
