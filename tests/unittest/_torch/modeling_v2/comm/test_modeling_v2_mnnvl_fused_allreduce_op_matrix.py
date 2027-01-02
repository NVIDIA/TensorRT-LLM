# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for ``comm/mnnvl_fused_allreduce``."""

import _rank_job
import pytest
import torch

assert torch.cuda.is_available(), "mnnvl_fused_allreduce requires CUDA devices"
if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
    pytest.skip("mnnvl_fused_allreduce is certified on sm_100 and sm_103", allow_module_level=True)


@pytest.mark.no_xdist
def test_mnnvl_fused_allreduce_op_matrix() -> None:
    if torch.cuda.device_count() < 4:
        pytest.skip("mnnvl_fused_allreduce matrix requires 4 GPUs")
    _rank_job.run("mnnvl_fused_allreduce", world_size=4)
