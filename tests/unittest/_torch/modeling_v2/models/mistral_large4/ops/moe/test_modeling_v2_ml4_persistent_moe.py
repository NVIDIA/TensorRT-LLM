# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected 4-GPU SM103 test entry point for `persistent_tp4_moe_op`."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from test_common.multicast import check_multicast

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.ml4_persistent_moe import (
    persistent_tp4_moe_op,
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
def test_ml4_persistent_moe_op_matrix() -> None:
    """Drive all `persistent_tp4_moe_op.CELLS`, Lamport ring cycling, and CUDA-graph replay."""
    assert len(persistent_tp4_moe_op.CELLS) > 0
    if _sm103_devices() < _rank_job.WORLD_SIZE:
        pytest.skip("persistent_tp4_moe_op requires 4 sm_103 GPUs")
    check_multicast(_rank_job.WORLD_SIZE)
    _rank_job.run("ml4_persistent_moe", directory=_HERE)
