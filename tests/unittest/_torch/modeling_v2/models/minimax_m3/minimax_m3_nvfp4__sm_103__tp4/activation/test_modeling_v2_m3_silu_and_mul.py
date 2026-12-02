# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_silu_and_mul entry of the MiniMax-M3 sm_103 tp4 target (SwiGLU-OAI and plain SwiGLU), over its
cells. The test body is the family's ops/activation/_m3_silu_and_mul_cases.py, shared with the family m3_silu_and_mul
of the sm_107 targets."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.activation.m3_silu_and_mul_sm103 import (  # noqa: E501
    m3_silu_and_mul as op,
)

__extra_import_path__ = ["../../ops/activation"]
from _m3_silu_and_mul_cases import check_certified_cell  # noqa: E402

assert torch.cuda.is_available(), "m3_silu_and_mul requires a CUDA device"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    check_certified_cell(op, cell)
