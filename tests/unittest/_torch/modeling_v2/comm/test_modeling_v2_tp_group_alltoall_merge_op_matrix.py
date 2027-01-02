# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for ``comm/tp_group_alltoall_merge``."""

import _rank_job
import pytest
import torch

assert torch.cuda.is_available(), "tp_group_alltoall_merge requires CUDA devices"
if torch.cuda.get_device_capability()[0] < 9:
    pytest.skip("tp_group_alltoall_merge requires SM90+", allow_module_level=True)


@pytest.mark.no_xdist
@pytest.mark.parametrize("world_size", [2, 4])
def test_tp_group_alltoall_merge_op_matrix(world_size: int) -> None:
    if world_size > torch.cuda.device_count():
        pytest.skip(f"requires {world_size} visible GPUs")
    _rank_job.run("tp_group_alltoall_merge", world_size=world_size)
