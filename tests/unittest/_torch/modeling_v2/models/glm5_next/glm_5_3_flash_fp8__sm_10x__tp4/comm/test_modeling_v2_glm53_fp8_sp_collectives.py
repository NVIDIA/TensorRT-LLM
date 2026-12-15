# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the sequence-parallel all-gather / reduce-scatter's 4-rank matrix.

The matrix is ``_sp_collectives_op_matrix.py`` beside this file, its own 4-rank launcher;
``_rank_job`` (in the shared comm test directory) starts it in a fresh interpreter and turns
its exit code into an assertion.
"""

from pathlib import Path

import pytest
import torch

__extra_import_path__ = ["../../../../comm"]
import _rank_job  # noqa: E402 — needs the path declared above


# Spawns 4 rank processes over the visible devices. Under xdist several workers would fight for
# the same GPUs, so this must run alone, like the shared collective entries.
@pytest.mark.no_xdist
def test_sp_collectives_op_matrix() -> None:
    devices = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if devices < _rank_job.WORLD_SIZE:
        pytest.skip(
            f"the ops run on {_rank_job.WORLD_SIZE} ranks in one node; {devices} device(s) visible"
        )
    claimed = [torch.cuda.get_device_capability(i) for i in range(_rank_job.WORLD_SIZE)]
    if any(capability not in ((10, 0), (10, 3)) for capability in claimed):
        pytest.skip(
            f"the ops are certified on sm_100 and sm_103; the claimed devices are {claimed}"
        )
    _rank_job.run("sp_collectives", directory=Path(__file__).resolve().parent)
