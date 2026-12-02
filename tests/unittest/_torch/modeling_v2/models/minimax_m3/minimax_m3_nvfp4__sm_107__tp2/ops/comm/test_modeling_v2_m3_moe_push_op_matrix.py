# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the MoE engine's all-reduce push certification (``_m3_moe_push_op_matrix.py`` beside
this file, its own 2-rank launcher; see ``_rank_job``)."""

from pathlib import Path

import pytest
import torch

__extra_import_path__ = ["../../comm"]
import _rank_job  # noqa: E402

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
# MV2-EXCEPTION(unit-test): multi-rank behavior that is not a single op: the MoE engine's push into the 2-rank
# boundary exchange; bit identity with the unpushed boundary is the push's contract: it does no floating point
# arithmetic (pure stores of values computed elsewhere: the engine's finalize writes the same BF16 output words with
# or without the push and also stores each into the exchange slot the unpushed boundary would store it in itself)
@pytest.mark.no_xdist
def test_m3_moe_push_op_matrix() -> None:
    _rank_job.run("m3_moe_push", directory=Path(__file__).resolve().parent)
