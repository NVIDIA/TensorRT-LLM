# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_mx_gemv_bf16 entry: the decode MXFP8 GEMV quantizing a bf16 activation in its prologue.

Each certified cell is held to the reference within the band derived in the family-level ``_m3_mx_gemv_bf16_cases``
(which holds the checks); a strided activation is declined.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.gemm.m3_mx_gemv import (  # noqa: E501
    O_PROJ,
    m3_mx_gemv,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8.ops.gemm.m3_mx_gemv_bf16 import (  # noqa: E501
    m3_mx_gemv_bf16 as op,
)

__extra_import_path__ = ["../../ops/gemm"]
from _m3_mx_gemv_bf16_cases import (  # noqa: E402 — needs the path declared above
    check_certified_cell,
    check_strided_activation_declined,
)

assert torch.cuda.is_available(), "m3_mx_gemv_bf16 requires a CUDA device"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    check_certified_cell(op, m3_mx_gemv, cell)


def test_a_strided_activation_is_declined() -> None:
    """The prologue reads x densely; the op declines a strided x (None) rather than computing on it (a served shape:
    the same x, contiguous, is computed)."""
    n, k = O_PROJ
    check_strided_activation_declined(op, n, k, contiguous_served=True)
