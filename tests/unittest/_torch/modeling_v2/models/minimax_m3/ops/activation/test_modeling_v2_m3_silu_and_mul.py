# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the activation/m3_silu_and_mul entry of the MiniMax-M3 sm_107 targets (tp2, tp4, tp8): SwiGLU-OAI
and plain SwiGLU, every target's cells (``CELLS_BY_TP``)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.activation.m3_silu_and_mul import (  # noqa: E501
    m3_silu_and_mul as op,
)

__extra_import_path__ = ["."]
from _m3_silu_and_mul_cases import check_certified_cell  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("m3_silu_and_mul requires a CUDA device", allow_module_level=True)

# Every target's cells; a shape two targets share runs once.
CELLS = []
for _tp, _cells in op.CELLS_BY_TP.items():
    CELLS += [(_tp, c) for c in _cells if all(c.spec != s.spec for _, s in CELLS)]


@pytest.mark.parametrize("tp,cell", CELLS, ids=[f"tp{tp}-{c.why[:44]}" for tp, c in CELLS])
def test_certified_cells(tp, cell) -> None:
    """The body (inputs and tolerance) is ``_m3_silu_and_mul_cases``, shared with the sm_103 copies of the op."""
    check_certified_cell(op, cell)
