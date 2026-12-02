# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the fused draft loop's layer boundaries of this target (tp4, world 4) against an fp64
reference of stock Eagle3's boundary and the family op's reference.

The matrix is the family launcher ``ops/comm/_m3_draft_boundary_allreduce_norm_op_matrix.py``, run over this
target's 4 devices by ``_rank_job``. It holds the target's drafter boundary (the family op
``m3_draft_boundary_allreduce_norm`` on the target's plan: the multicast all-reduce + residual + RMSNorm in its
drafter form at the rows ``DRAFT_MC_AR`` covers, else, and with a plan without the multicast form, the strategy's
all-reduce and FlashInfer's fused add + RMSNorm) within derived bounds of an fp64 reference of stock Eagle3's
boundary (plain all-reduce, then the ``RMSNorm`` module with the residual) under every strategy, holds the op to its
``reference`` over its world-4 ``CELLS``, and reports both against the fp64 reference as a warning, one line per
strategy, path and case.
"""

import warnings
from pathlib import Path

import _rank_job
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("the fused all-reduce + RMSNorm requires CUDA devices", allow_module_level=True)

_RESULT_TAG = "[ulp]"
_FAMILY_COMM = Path(__file__).resolve().parents[2] / "ops" / "comm"


# Besides the op's world-4 CELLS against its reference (the op's reference test):
# MV2-EXCEPTION(unit-test): behavior across ranks of the target's drafter plan, which no op's reference test covers: the
# 4-rank drafter boundary as the target builds it (multicast or built-in, per row count and strategy), against an fp64
# reference of stock Eagle3's
# Spawns 4 rank processes over the visible devices; under xdist workers would fight for them.
@pytest.mark.no_xdist
def test_m3_draft_ar_norm_is_stock_eagle3() -> None:
    out = _rank_job.run("m3_draft_boundary_allreduce_norm", _FAMILY_COMM)
    lines = [line for line in out.splitlines() if line.startswith(_RESULT_TAG)]
    assert lines, f"the launcher reported no measurements:\n{out}"
    warnings.warn("draft boundary vs fp64, max BF16 ulps\n" + "\n".join(lines), stacklevel=1)
