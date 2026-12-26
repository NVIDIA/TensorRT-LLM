# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for ``comm/mnnvl_vocab_allgather_cast``."""

import _rank_job
import pytest
import torch

assert torch.cuda.is_available(), "mnnvl_vocab_allgather_cast requires CUDA devices"
if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
    pytest.skip("mnnvl_vocab_allgather_cast requires sm_100 or sm_103", allow_module_level=True)


@pytest.mark.no_xdist
def test_mnnvl_vocab_allgather_cast_op_matrix() -> None:
    if torch.cuda.device_count() < 4:
        pytest.skip("mnnvl_vocab_allgather_cast requires 4 GPUs")
    _rank_job.run("mnnvl_vocab_allgather_cast", world_size=4)
