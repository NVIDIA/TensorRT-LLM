# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-rank ML4 attention-DP collectives."""

import _rank_job
import pytest
import torch

assert torch.cuda.is_available(), "ML4 dep4 requires CUDA devices"


@pytest.mark.no_xdist
def test_dep4_op_matrix() -> None:
    """Both backends use all four GPUs. Share each worker group across the two ops."""
    _rank_job.run("dep4")
