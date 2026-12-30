# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the SM107 generation-phase MegaMoE bit-equality matrix (4 GPUs, EP4)."""

import os
from pathlib import Path

import pytest
import torch

__extra_import_path__ = [".."]  # the family test directory (_v41_launch)
from _v41_launch import run_launcher  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 4
    or torch.cuda.get_device_capability() != (10, 7),
    reason="the generation-phase MegaMoE matrix runs on 4 SM107 GPUs (EP4 over NVLink)",
)

_LAUNCHER = Path(__file__).resolve().parents[1] / "_megamoe_genphase_bitexact_matrix.py"


def _devices() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        [d for d in visible.split(",") if d.strip()]
        if visible
        else [str(i) for i in range(torch.cuda.device_count())]
    )
    assert len(devices) >= 4, f"the matrix needs 4 devices; {len(devices)} visible"
    return ",".join(devices[:4])


# Starts its own 4-rank mpirun over four devices: it must run alone, not under xdist.
@pytest.mark.no_xdist
def test_megamoe_genphase_bitexact_matrix() -> None:
    run_launcher(_LAUNCHER, _devices())
