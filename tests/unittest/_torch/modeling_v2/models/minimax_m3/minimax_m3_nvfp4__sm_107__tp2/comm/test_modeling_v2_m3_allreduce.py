# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the ``m3_allreduce`` certification matrix.

The matrix is ``_m3_allreduce_op_matrix.py`` beside this file, its own 2-rank launcher; see ``_rank_job``. It drives
every tp2 cell of the entry against its reference at 2 ranks, within the band derived there, one line per cell.
"""

import _rank_job
import pytest
import torch

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="requires a CUDA device",
    ),
    pytest.mark.skipif(
        torch.cuda.device_count() < _rank_job.WORLD_SIZE,
        reason=f"certified at world size {_rank_job.WORLD_SIZE}",
    ),
]

_RESULT_TAG = "[ulp]"


# Spawns 2 rank processes over the visible devices; under xdist workers would fight for them.
# MV2-EXCEPTION(unit-test): multi-rank behavior that is not a single rank's op call; m3_allreduce's tp2 cells at 2
# ranks against the entry's reference (the group's sum); a single rank has nothing to reduce
@pytest.mark.no_xdist
def test_m3_allreduce_op_matrix() -> None:
    out = _rank_job.run("m3_allreduce")
    lines = [line for line in out.splitlines() if line.startswith(_RESULT_TAG)]
    assert lines, f"the launcher reported no cells:\n{out}"
