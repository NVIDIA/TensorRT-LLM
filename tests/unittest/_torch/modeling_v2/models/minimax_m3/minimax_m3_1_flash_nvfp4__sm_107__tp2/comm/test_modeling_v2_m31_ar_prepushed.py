# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the OPROJ_PUSH_GEMM boundary certification (``minimax_m31_ar_prepushed``).

The matrix is ``_ar_prepushed_op_matrix.py`` beside this file, its own 2-rank launcher; see ``_rank_job``. It holds the
prepushed one-shot all-reduce + RMSNorm + MXFP8 to a plain torch reference over both ranks' inputs within derived
tolerances, fed both by a producer doing the stock push and by the o_proj GEMM with the Lamport-push epilogue.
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


# Spawns 2 rank processes over the visible devices; under xdist workers would fight for them.
# MV2-EXCEPTION(unit-test): multi-rank behaviour that is no single op's: two ranks' Lamport pushes (the stock push
# loop and the o_proj GEMM epilogue) feeding the prepushed all-reduce + RMSNorm + MXFP8 on one shared workspace
@pytest.mark.no_xdist
def test_ar_prepushed_op_matrix() -> None:
    out = _rank_job.run("ar_prepushed")
    assert "[ar_prepushed]" in out, f"the launcher reported no result:\n{out}"
