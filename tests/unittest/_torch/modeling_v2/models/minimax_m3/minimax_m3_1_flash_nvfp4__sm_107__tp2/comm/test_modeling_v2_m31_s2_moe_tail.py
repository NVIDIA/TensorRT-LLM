# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the tp2 target's fused MoE tail (``_m31_s2_moe_tail_op_matrix.py`` beside this file,
its own 2-rank launcher): the matrix against a plain torch reference within derived tolerances, and the shared Lamport
workspace phase; see ``_rank_job`` for why."""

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


# Spawns 2 rank processes over the visible devices; under xdist workers would fight for them.
# MV2-EXCEPTION(unit-test): multi-rank behaviour that is no single op's: the fused MoE tail over two ranks, and its
# calls alternating with the built-in one-shot all-reduce on one shared Lamport workspace
@pytest.mark.no_xdist
def test_s2_moe_tail_op_matrix() -> None:
    out = _rank_job.run("m31_s2_moe_tail")
    assert "alternating calls exact" in out, (
        f"the launcher reported no Lamport phase result:\n{out}"
    )
