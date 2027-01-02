# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected 4-GPU SM103 test entry point for `sharp_dual_allreduce_add_rmsnorm`."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from test_common.multicast import check_multicast

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.sharp_dual_allreduce_add_rmsnorm import (  # noqa: E501
    sharp_dual_allreduce_add_rmsnorm,
)

__extra_import_path__ = ["../../../../comm"]
import _rank_job  # noqa: E402 — needs the path declared above

_HERE = Path(__file__).resolve().parent


def _sm103_devices() -> int:
    if not torch.cuda.is_available():
        return 0
    claimed = range(min(torch.cuda.device_count(), _rank_job.WORLD_SIZE))
    return sum(torch.cuda.get_device_capability(i) == (10, 3) for i in claimed)


@pytest.mark.no_xdist
def test_sharp_dual_allreduce_add_rmsnorm_op_matrix() -> None:
    """Drive all `sharp_dual_allreduce_add_rmsnorm.CELLS`, wraparound, and CUDA-graph replay."""
    assert len(sharp_dual_allreduce_add_rmsnorm.CELLS) > 0
    if _sm103_devices() < _rank_job.WORLD_SIZE:
        pytest.skip("sharp_dual_allreduce_add_rmsnorm requires 4 sm_103 GPUs")
    check_multicast(_rank_job.WORLD_SIZE)
    _rank_job.run("sharp_dual_allreduce_add_rmsnorm", directory=_HERE)
