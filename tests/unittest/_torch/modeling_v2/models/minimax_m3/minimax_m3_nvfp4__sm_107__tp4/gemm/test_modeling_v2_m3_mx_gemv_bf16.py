# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_mx_gemv_bf16 entry: the decode MXFP8 GEMV quantizing a bf16 activation in its prologue.

Each certified cell is held to the reference band and, bit for bit, to this ModelCore's prequantized GEMV on
mxfp8_quantize(x); a strided activation is declined. The checks are the family-level ``_m3_mx_gemv_bf16_cases``.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.gemm.m3_mx_gemv import (  # noqa: E501
    m3_mx_gemv,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.gemm.m3_mx_gemv_bf16 import (  # noqa: E501
    m3_mx_gemv_bf16 as op,
)

__extra_import_path__ = ["../../ops/gemm"]
from _m3_mx_gemv_bf16_cases import (  # noqa: E402 — needs the path declared above
    check_certified_cell,
    check_strided_activation_declined,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

if not torch.cuda.is_available():
    pytest.skip("m3_mx_gemv_bf16 requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    check_certified_cell(op, m3_mx_gemv, cell)


def test_a_strided_activation_is_declined() -> None:
    """The prologue reads x densely; the op declines a strided x (None) rather than computing on it."""
    check_strided_activation_declined(op, 6144, 2048)
