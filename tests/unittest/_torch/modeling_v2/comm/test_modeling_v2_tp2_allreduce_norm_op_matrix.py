# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for ``comm/tp2_allreduce_norm``."""

import _rank_job
import pytest
import torch

assert torch.cuda.is_available(), "tp2_allreduce_norm requires CUDA devices"
if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
    pytest.skip("tp2_allreduce_norm requires Blackwell+", allow_module_level=True)


@pytest.mark.no_xdist
def test_tp2_allreduce_norm_op_matrix() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("tp2_allreduce_norm requires 2 GPUs")
    _rank_job.run("tp2_allreduce_norm", world_size=2)
