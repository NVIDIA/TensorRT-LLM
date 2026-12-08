# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collected entry point for the Mistral Large 4 dep4 allgather variant's certification matrix.

The matrix is ``_allgather__dep4_ml4_op_matrix.py`` beside this file, which is
its own 4-rank launcher; see ``_rank_job`` for why that is left intact.
"""

from pathlib import Path

import pytest
import torch

__extra_import_path__ = ["../../../../../comm"]
import _rank_job  # noqa: E402 — needs the path declared above

assert torch.cuda.is_available(), "allgather__dep4_ml4 requires CUDA devices"


# Each case spawns its own 4 rank processes over every visible device. Under
# xdist several workers would fight for the same GPUs, so this must run
# alone -- the same reason the other collective entry in this repo
# (_torch/moe/kernels/serial/test_moe_alltoall.py) carries the marker.
@pytest.mark.no_xdist
def test_allgather__dep4_ml4_op_matrix() -> None:
    _rank_job.run("allgather__dep4_ml4", directory=Path(__file__).resolve().parent)
