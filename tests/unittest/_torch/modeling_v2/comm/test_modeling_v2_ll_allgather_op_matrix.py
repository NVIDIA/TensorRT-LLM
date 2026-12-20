# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for ``comm/ll_allgather``."""

import _rank_job
import pytest
import torch

assert torch.cuda.is_available(), "ll_allgather requires CUDA devices"
if torch.cuda.get_device_capability()[0] < 9:
    pytest.skip("ll_allgather requires SM90+", allow_module_level=True)


@pytest.mark.no_xdist
@pytest.mark.parametrize("world_size", [2, 4])
def test_ll_allgather_op_matrix(world_size: int) -> None:
    if world_size > torch.cuda.device_count():
        pytest.skip(f"requires {world_size} visible GPUs")
    _rank_job.run("ll_allgather", world_size=world_size)
