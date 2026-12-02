# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_bf16_linear entry of the MiniMax-M3 sm_107 targets (tp2, tp4, tp8; the drafter's
projections), every target's cells (``CELLS_BY_TP``)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_bf16_linear import (  # noqa: E501
    m3_bf16_linear as op,
)

__extra_import_path__ = ["."]
from _m3_bf16_linear_cases import check_certified_cell  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("m3_bf16_linear requires a CUDA device", allow_module_level=True)

# Every target's cells; a shape two targets share runs once.
CELLS = []
for _tp, _cells in op.CELLS_BY_TP.items():
    CELLS += [(_tp, c) for c in _cells if all(c.spec != s.spec for _, s in CELLS)]


@pytest.mark.parametrize("tp,cell", CELLS, ids=[f"tp{tp}-{c.why[:44]}" for tp, c in CELLS])
def test_certified_cells(tp, cell) -> None:
    """The body (inputs and tolerance) is ``_m3_bf16_linear_cases``, shared with the sm_103 copies of the op."""
    check_certified_cell(op, cell)
