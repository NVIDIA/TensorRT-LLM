# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for ML4 SM107 ISS `hist_topk` collective matrix."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../../../comm"]
import _rank_job  # noqa: E402 -- needs the path declared above

_WORLD_SIZE = 4
_HERE = Path(__file__).resolve().parent

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_sm_version() != 107
    or torch.cuda.device_count() < _WORLD_SIZE,
    reason="requires SM107 and at least four visible GPUs",
)


@pytest.mark.no_xdist
def test_hist_topk_op_matrix() -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        [d for d in visible.split(",") if d.strip()]
        if visible
        else [str(i) for i in range(torch.cuda.device_count())]
    )
    if len(devices) < _WORLD_SIZE:
        pytest.skip(f"requires {_WORLD_SIZE} visible devices; found {len(devices)}")
    _rank_job.run("hist_topk", world_size=_WORLD_SIZE, directory=_HERE)
