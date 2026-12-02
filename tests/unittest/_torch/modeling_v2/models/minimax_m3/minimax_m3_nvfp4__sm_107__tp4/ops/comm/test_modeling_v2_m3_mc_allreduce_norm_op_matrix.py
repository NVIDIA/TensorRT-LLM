# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the multicast all-reduce + RMSNorm entries' certification matrix.

Covers both ``m3_mc_allreduce_norm`` and ``m3_mc_finalize_allreduce_norm`` (one
kernel, one exchange protocol). The matrix is ``_m3_mc_allreduce_norm_op_matrix.py``
beside this file, its own 4-rank launcher; see ``_rank_job`` for why.
"""

from pathlib import Path

import pytest
import torch

__extra_import_path__ = ["../../comm"]
import _rank_job  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("m3_mc_allreduce_norm requires CUDA devices", allow_module_level=True)


# MV2-EXCEPTION(unit-test): multi-rank behavior that is not a single op; the target's bucket / option wrappers, the
# exchange parities across CUDA-graph replays, and the is_valid guards
# Spawns 4 rank processes over the visible devices; under xdist workers would fight for them.
@pytest.mark.no_xdist
def test_m3_mc_allreduce_norm_op_matrix() -> None:
    _rank_job.run("m3_mc_allreduce_norm", directory=Path(__file__).resolve().parent)
