# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry points of the DSpark drafter's collective ops (``_m31_dspark_comm_op_matrix.py`` beside this file
drives each entry's ``CELLS`` at one world size against its ``reference`` over every rank's inputs):

- ``m31_draft_allreduce``: `ops/dspark/m31_draft_allreduce` (the drafter's row-parallel all-reduce, one-shot by rows);
- ``m31_verify_logits_gather``: `ops/dspark/m31_verify_logits_gather` (the verify rows' target logits).

World 2 is the tp2 ModelCore's group, world 4 the tp4 ModelCore's.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="these ops are certified on sm_107",
)

_LAUNCHER = Path(__file__).resolve().with_name("_m31_dspark_comm_op_matrix.py")


def _devices(world: int) -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        devices = [d for d in visible.split(",") if d.strip()]
    else:
        devices = [str(i) for i in range(torch.cuda.device_count())]
    if len(devices) < world:
        pytest.skip(f"certified at world size {world}; only {len(devices)} device(s) are visible")
    return ",".join(devices[:world])


def _env(world: int) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=_devices(world))
    # Rank subprocesses import the package pytest resolved: an unbuilt checkout must not shadow an installed wheel.
    repo_root = next(p for p in Path(__file__).resolve().parents if (p / "tensorrt_llm").is_dir())
    installed = importlib.util.find_spec("tensorrt_llm")
    if installed is None or Path(installed.origin).resolve().parents[1] == repo_root:
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(repo_root), env.get("PYTHONPATH", "")) if p
        )
    return env


# Spawns `world` rank processes over the visible devices; under xdist workers would fight for them.
# MV2-EXCEPTION(unit-test): multi-rank behavior that is not a single-rank op; each collective against its reference
# over every rank's inputs
@pytest.mark.no_xdist
@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("entry", ["m31_draft_allreduce", "m31_verify_logits_gather"])
def test_op_matrix(entry: str, world: int) -> None:
    deadline = (
        900 + 300
    )  # the launcher's DEADLINE_S plus headroom, so its own message wins the race
    done = subprocess.run(
        [sys.executable, str(_LAUNCHER), entry],
        env=_env(world),
        capture_output=True,
        text=True,
        timeout=deadline,
    )
    out = done.stdout + done.stderr
    assert done.returncode == 0, (
        f"{entry} at world {world} failed (exit {done.returncode}):\n{out[-6000:]}"
    )
    assert f"[{entry}] OK" in done.stdout, f"the launcher reported no result:\n{out[-6000:]}"
