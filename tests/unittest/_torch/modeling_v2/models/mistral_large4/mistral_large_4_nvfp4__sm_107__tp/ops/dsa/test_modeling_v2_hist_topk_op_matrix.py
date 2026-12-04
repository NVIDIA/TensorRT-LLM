# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for ML4 SM107 ISS `hist_topk` collective matrix."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

_WORLD_SIZE = 4
_LAUNCHER_GRACE_S = 300
_HERE = Path(__file__).resolve().parent
_MATRIX = _HERE / "_hist_topk_op_matrix.py"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_sm_version() != 107
    or torch.cuda.device_count() < _WORLD_SIZE,
    reason="requires SM107 and at least four visible GPUs",
)


@pytest.mark.no_xdist
def test_hist_topk_op_matrix() -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        [d for d in visible.split(",") if d.strip()]
        if visible
        else [str(i) for i in range(torch.cuda.device_count())]
    )
    if len(devices) < _WORLD_SIZE:
        pytest.skip(f"requires {_WORLD_SIZE} visible devices; found {len(devices)}")
    repo_root = _HERE.parents[8]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices[:_WORLD_SIZE]))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(repo_root), env.get("PYTHONPATH", "")) if p)
    spec = importlib.util.spec_from_file_location(_MATRIX.stem, _MATRIX)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    completed = subprocess.run(
        [sys.executable, str(_MATRIX)],
        env=env,
        capture_output=True,
        text=True,
        timeout=module.DEADLINE_S + _LAUNCHER_GRACE_S,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"{_MATRIX.name} exited {completed.returncode}\n"
            f"--- stdout ---\n{completed.stdout}\n--- stderr ---\n{completed.stderr}"
        )
