# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the sm_107 dep target's MoE collectives."""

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

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.kernels.comm._moe_lamport_kernel import (  # noqa: E501
    COMBINE_POLL_WAVE_SIZE,
    resolve_combine_wave_size,
)

_IS_SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
_requires_sm107 = pytest.mark.skipif(not _IS_SM107, reason="requires VR200/SM107")

_HERE = Path(__file__).resolve().parent
_MATRIX = _HERE / "_moe_comm_op_matrix.py"
_LAUNCH_ENV = "MODELING_V2_MPI_LAUNCH"
_LAUNCHER_GRACE_S = 300
_DROPPED = ("TLLM_DISABLE_MPI",)
_DROPPED_PREFIXES = ("PMIX_", "PMI_", "OMPI_", "SLURM_", "PRTE_")


def _env() -> dict:
    repo_root = _HERE.parents[8]
    assert (repo_root / "tensorrt_llm").is_dir(), f"expected repo root at {repo_root}"
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in _DROPPED and not k.startswith(_DROPPED_PREFIXES)
    }
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(repo_root), env.get("PYTHONPATH", "")) if p)
    return env


def _deadline() -> int:
    spec = importlib.util.spec_from_file_location(_MATRIX.stem, _MATRIX)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MPI_DEADLINE_S + _LAUNCHER_GRACE_S


def test_combine_poll_wave_size() -> None:
    """Pure-behavior wave-size resolution for `combine_kernel` across valid and invalid worlds."""
    for world in range(1, 9):
        assert resolve_combine_wave_size(world) == min(world, COMBINE_POLL_WAVE_SIZE)
    for bad in (0, -1, 9):
        with pytest.raises(ValueError, match="world in 1..8"):
            resolve_combine_wave_size(bad)


def test_sparse_lamport_dispatch_layout_and_gating() -> None:
    """CPU-safe contract check for SM107 sparse Lamport dispatch layout and tiling."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.kernels.comm import (  # noqa: E501
        _moe_lamport_sparse_dispatch_cute as cute_k,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm import (  # noqa: E501
        _moe_workspace as ws_mod,
    )
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.comm import (  # noqa: E501
        lamport_moe_dispatch as disp_mod,
    )

    assert ws_mod._ACK_WORDS == 32
    assert cute_k.payload_v4_for(6144) == (192, 24, 217)
    for max_rows in (1, 16, 512, 1024):
        pbase = cute_k.payload_base_bytes_for(max_rows)
        assert pbase % 128 == 0 and pbase >= max_rows * 16
        assert pbase + max_rows * 217 * 16 <= max_rows * 6144 * 2

    assert not disp_mod._use_sparse_cute((64,) * 4, SimpleNamespace(world=4), 32)
    assert not disp_mod._use_sparse_cute((32,) * 8, SimpleNamespace(world=8), 16)
    assert disp_mod._use_sparse_cute((33,) * 8, SimpleNamespace(world=8), 16)
    assert disp_mod._use_sparse_cute((600, 512, 32, 0, 1, 1, 1, 1), SimpleNamespace(world=8), 16)
    # 212-SM SM107 adaptive recv_batch sizing.
    assert disp_mod._select_recv_batch(7, 16, 212) == 1
    assert disp_mod._select_recv_batch(7, 32, 212) == 2
    assert disp_mod._select_recv_batch(7, 64, 212) == 4


@_requires_sm107
@pytest.mark.no_xdist
def test_moe_comm_world4() -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        [d for d in visible.split(",") if d.strip()]
        if visible
        else [str(i) for i in range(torch.cuda.device_count())]
    )
    if len(devices) < 4:
        pytest.skip(f"the world-4 cells need 4 devices, {len(devices)} visible")
    env = dict(_env(), CUDA_VISIBLE_DEVICES=",".join(devices[:4]))
    completed = subprocess.run(
        [sys.executable, str(_MATRIX)], env=env, capture_output=True, text=True, timeout=_deadline()
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"{_MATRIX.name} exited {completed.returncode}\n"
            f"--- stdout ---\n{completed.stdout}\n--- stderr ---\n{completed.stderr}"
        )


@_requires_sm107
@pytest.mark.no_xdist
def test_moe_comm_world8_mpi_ranks() -> None:
    launch = os.environ.get(_LAUNCH_ENV, "").strip()
    if not launch:
        pytest.skip(f"the world-8 cells need 8 ranks over two nodes; set {_LAUNCH_ENV} to run them")
    command = [*shlex.split(launch), sys.executable, str(_MATRIX), "--mpi-rank-worker"]
    job = subprocess.Popen(command, env=_env(), start_new_session=True)
    try:
        code = job.wait(timeout=_deadline())
    except subprocess.TimeoutExpired:
        os.killpg(job.pid, signal.SIGTERM)
        try:
            job.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(job.pid, signal.SIGKILL)
            job.wait()
        raise AssertionError("the world-8 job did not finish (wedged)") from None
    assert code == 0, f"the world-8 job exited {code}: {shlex.join(command)}"
