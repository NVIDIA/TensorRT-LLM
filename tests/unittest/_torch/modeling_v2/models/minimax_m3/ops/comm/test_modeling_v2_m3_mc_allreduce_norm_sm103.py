# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the certification matrix of ``ops/comm/m3_mc_allreduce_norm_sm103`` and
``ops/comm/m3_mc_finalize_allreduce_norm_sm103`` (one kernel, one exchange protocol), the multicast all-reduce +
RMSNorm entries the MiniMax-M3 sm_103 tp4 and tp8 targets run. The matrix is
``_m3_mc_allreduce_norm_sm103_op_matrix.py`` beside this file, its own rank launcher.

The tp8 target runs these entries at 8 ranks over two GB300 trays, which a single-node job cannot form. The world size
is a runtime argument of the kernel and no cell's spec names one, so the matrix certifies every cell at each world size
of ``WORLD_SIZES`` the node's devices can form (2 and 4 on a GB300 tray, 8 on an 8-device node) and skips the others;
it does not emulate the two-tray group.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

WORLD_SIZES = (2, 4, 8)


def _rank_job():
    # By path: other test directories ship a module of the same name.
    path = Path(__file__).resolve().with_name("_rank_job.py")
    spec = importlib.util.spec_from_file_location("_minimax_m3_comm_rank_job", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Spawns one rank process per device of the world size; under xdist workers would fight for them.
# Besides both entries' CELLS against their reference at each world size (the op's reference test):
# MV2-EXCEPTION(unit-test): behavior across ranks that no op's reference test covers: the exchange's per-CTA parities
# across CUDA-graph replays on fresh inputs on every rank, the targets' bucket wrappers (``ops/m3_mc_allreduce``) and
# the guards
@pytest.mark.no_xdist
@pytest.mark.parametrize("world_size", WORLD_SIZES, ids=lambda w: f"world{w}")
def test_m3_mc_allreduce_norm_sm103_op_matrix(world_size) -> None:
    if not torch.cuda.is_available() or get_sm_version() != 103:
        pytest.skip("these entries are certified on sm_103")
    visible = torch.cuda.device_count()
    if visible < world_size:
        pytest.skip(f"{world_size} ranks need {world_size} devices; {visible} visible on this node")
    _rank_job().run("m3_mc_allreduce_norm_sm103", world_size)
