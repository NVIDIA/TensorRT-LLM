# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for ML4 SM103 TP4/TP8 ISS `cute_hist_topk` distributed collective matrix."""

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

from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../../comm"]
import _rank_job  # noqa: E402 -- needs the path declared above

_HERE = Path(__file__).resolve().parent
_MATRIX = _HERE / "_cute_hist_topk_op_matrix.py"
_LAUNCH_ENV = "MODELING_V2_MPI_LAUNCH"
_LAUNCHER_GRACE_S = 300
_WORLD_SIZE = 8
_PER_NODE_MIN = 4
_DROPPED = ("TLLM_DISABLE_MPI",)
_DROPPED_PREFIXES = ("PMIX_", "PMI_", "OMPI_", "SLURM_", "PRTE_")


def _sm103_devices() -> int:
    if not torch.cuda.is_available() or get_sm_version() != 103:
        return 0
    return sum(
        torch.cuda.get_device_capability(i) == (10, 3) for i in range(torch.cuda.device_count())
    )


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


def _terminate_job(job: subprocess.Popen) -> None:
    try:
        os.killpg(job.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        job.wait(timeout=60)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(job.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        job.wait()


@pytest.mark.no_xdist
def test_cute_hist_topk_tp4_op_matrix() -> None:
    """Run distributed TP4 ISS ``CuteHistTopk`` checks over 4 SM103 GPUs."""
    n_sm103 = _sm103_devices()
    if n_sm103 < _PER_NODE_MIN:
        pytest.skip(f"requires {_PER_NODE_MIN} SM103 GPUs; found {n_sm103}")
    check_multicast(_PER_NODE_MIN)
    _rank_job.run("cute_hist_topk", world_size=_PER_NODE_MIN, directory=_HERE)


@pytest.mark.no_xdist
def test_cute_hist_topk_tp8_op_matrix() -> None:
    """Run all distributed TP8 ``CuteHistTopk.CELLS`` entries against the global reference."""
    n_sm103 = _sm103_devices()
    launch = os.environ.get(_LAUNCH_ENV, "").strip()
    if launch:
        if n_sm103 < _PER_NODE_MIN:
            pytest.skip(f"multi-node TP8 ISS needs {_PER_NODE_MIN} SM103 GPUs per node")
        deadline = _constants().MPI_DEADLINE_S + _LAUNCHER_GRACE_S
        env = {
            k: v
            for k, v in _env().items()
            if k not in _DROPPED and not k.startswith(_DROPPED_PREFIXES)
        }
        command = [*shlex.split(launch), sys.executable, str(_MATRIX), "--mpi-rank-worker"]
        job = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            code = job.wait(timeout=deadline)
        except subprocess.TimeoutExpired:
            _terminate_job(job)
            raise AssertionError(
                f"the TP8 ISS job did not finish in {deadline}s (wedged)"
            ) from None
        except BaseException:
            _terminate_job(job)
            raise
        assert code == 0, f"the TP8 ISS job exited {code}: {shlex.join(command)}"
        return

    if n_sm103 < _WORLD_SIZE:
        pytest.skip(
            f"requires {_WORLD_SIZE} SM103 GPUs (or set {_LAUNCH_ENV} across 2x4 GB300 trays); "
            f"found {n_sm103}"
        )
    check_multicast(_WORLD_SIZE)
    _rank_job.run("cute_hist_topk", world_size=_WORLD_SIZE, directory=_HERE)
