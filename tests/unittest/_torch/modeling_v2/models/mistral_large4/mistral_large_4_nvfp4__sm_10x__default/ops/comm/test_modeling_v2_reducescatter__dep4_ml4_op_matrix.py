# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the Mistral Large 4 dep4 reducescatter op matrix.

The matrix is `_reducescatter__dep4_ml4_op_matrix.py` beside this file, which
runs as a 4-rank job via `_rank_job.run(...)` over 4 visible CUDA devices
(both the c10d `_pg` path via `reducescatter_pg` and the MPI-session path via
`reducescatter` when MPI is active).
"""

from pathlib import Path

import pytest
import torch

__extra_import_path__ = ["../../../../../comm"]
import _rank_job  # noqa: E402 — needs the path declared above

assert torch.cuda.is_available(), "reducescatter__dep4_ml4 requires CUDA devices"


# Each run spawns its own 4 rank processes over every visible device. Under
# xdist several workers would fight for the same GPUs, so this must run alone.
@pytest.mark.no_xdist
def test_reducescatter__dep4_ml4_op_matrix() -> None:
    _rank_job.run(
        "reducescatter__dep4_ml4",
        world_size=4,
        directory=Path(__file__).resolve().parent,
    )
