# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the capture norm written in the boundary on the tp4 multicast all-reduce + RMSNorm op.

The matrix is ``_m3_capture_in_boundary_op_matrix.py`` beside this file, its own 4-rank launcher; see ``_rank_job``.
It holds the boundary's capture output within two BF16 steps of a float64 RMSNorm of its updated residual, on both
kernels the tp4 op runs (the oneshot cluster kernel, the row kernel), and the op's other outputs, with and without the
capture, to the op's reference.
"""

import _rank_job
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("the multicast all-reduce requires CUDA devices", allow_module_level=True)


# MV2-EXCEPTION(unit-test): multi-rank behavior that is not a single op; the 4-rank boundary's capture epilogue vs
# an fp64 RMSNorm and its other outputs vs the op's reference, with and without the capture
# Spawns 4 rank processes over the visible devices; under xdist workers would fight for them.
@pytest.mark.no_xdist
def test_m3_capture_norm_in_boundary_is_capture_norm() -> None:
    out = _rank_job.run("m3_capture_in_boundary")
    assert "[case]" in out, f"the launcher ran no case:\n{out}"
