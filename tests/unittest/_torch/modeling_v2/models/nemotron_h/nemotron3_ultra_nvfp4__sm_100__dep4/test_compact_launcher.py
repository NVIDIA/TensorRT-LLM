# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate the device mask before creating any MPI workers."""

import os
import subprocess

import pytest
import torch

__extra_import_path__ = ["."]
from _moe_lockstep import launch_four, lockstep  # noqa: E402

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "mask,count,expected",
    [
        (None, 8, "0,1,2,3"),
        ("5,7,1,0,6", 5, "5,7,1,0"),
        ("GPU-d,GPU-c,GPU-b,GPU-a", 4, "GPU-d,GPU-c,GPU-b,GPU-a"),
        ("", 0, None),
        ("4,0,1", 3, None),
        ("0,1,2,3", 3, None),
        ("0,1,,3,4", 4, None),
        ("0,1,2,2", 4, None),
        (None, 2, None),
    ],
)
def test_private_mask(monkeypatch, mask, count, expected):
    monkeypatch.delenv("SLURM_PROCID", raising=False)
    key = "CUDA_VISIBLE_DEVICES"
    if mask is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, mask)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (10, 0))
    launches = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, env, check: launches.append((cmd, env[key])))
    if expected is None:
        with pytest.raises(RuntimeError, match="four visible"):
            launch_four(__file__, lockstep.parse_args([]))
        assert not launches
    else:
        launch_four(__file__, lockstep.parse_args([]))
        [(command, selected)] = launches
        assert selected == expected
        assert command[command.index("--world-size") + 1] == "4"
    assert os.environ.get(key) == mask


@pytest.mark.parametrize(
    "argv", [["--world-size", "0"], ["--world-size", "2"], ["--launcher", "srun"]]
)
def test_reject_nested_or_incompatible_launch(argv):
    with pytest.raises(ValueError):
        launch_four(__file__, lockstep.parse_args(argv))


def test_srun_multitask_environment(monkeypatch):
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "4")
    with pytest.raises(ValueError, match="srun"):
        launch_four(__file__, lockstep.parse_args([]))
