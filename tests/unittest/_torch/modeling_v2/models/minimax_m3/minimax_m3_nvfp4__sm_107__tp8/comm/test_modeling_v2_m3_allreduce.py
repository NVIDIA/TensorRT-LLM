# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the ``m3_allreduce`` certification matrix.

The matrix is ``_m3_allreduce_op_matrix.py`` beside this file, its own launcher; see ``_rank_job``. It drives every
cell of the entry against its reference, then requires the fused draft loop's boundaries built on it (plain
all-reduce, then the fused add + RMSNorm) to stay within the derived bound of an fp64 reference under every
single-node strategy, and reports the measured ulps as a warning, one line per strategy and case.

The tp8 drafter runs at 8 ranks over two trays; a single-node job cannot form that group, so the matrix runs at each
world size of ``_rank_job.WORLD_SIZES`` the node's devices can form (the bound does not depend on the rank count) and
skips the others. MNNVL, the strategy the two-tray group may take, is multi-node only and not driven here.
"""

import warnings

import _rank_job
import pytest
import torch

# Per world size, _rank_job.require_world skips the sizes this node's devices cannot form.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

_RESULT_TAG = "[ulp]"


# Besides m3_allreduce's CELLS against its reference across ranks (the op's reference test):
# MV2-EXCEPTION(unit-test): behavior of two ops across ranks, which no op's reference test covers: the fused draft
# loop's boundaries (m3_allreduce, then the fused add + RMSNorm) against an fp64 reference under every single-node
# strategy
# Spawns one rank process per device of the world size; under xdist workers would fight for them.
@pytest.mark.no_xdist
@pytest.mark.parametrize("world_size", _rank_job.WORLD_SIZES, ids=lambda w: f"world{w}")
def test_m3_allreduce_op_matrix(world_size) -> None:
    out = _rank_job.run("m3_allreduce", world_size)
    lines = [line for line in out.splitlines() if line.startswith(_RESULT_TAG)]
    assert lines, f"the launcher reported no measurements:\n{out}"
    warnings.warn(
        f"draft boundary vs fp64 at {world_size} ranks, max BF16 ulps\n" + "\n".join(lines),
        stacklevel=1,
    )
