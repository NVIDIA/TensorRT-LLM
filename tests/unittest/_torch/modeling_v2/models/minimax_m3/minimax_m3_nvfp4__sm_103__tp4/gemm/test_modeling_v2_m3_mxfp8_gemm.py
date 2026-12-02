# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_mxfp8_gemm entry of the MiniMax-M3 sm_103 tp4 target (the decode-graph GEMM on a prequantized
activation), over its cells. The test body is the family's ops/gemm/_m3_mxfp8_gemm_cases.py, shared with the family
m3_mxfp8_gemm of the sm_107 targets."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_mxfp8_gemm_sm103 import (  # noqa: E501
    m3_mxfp8_gemm as op,
)

__extra_import_path__ = ["../../ops/gemm"]
from _m3_mxfp8_gemm_cases import check_certified_cell  # noqa: E402

assert torch.cuda.is_available(), "m3_mxfp8_gemm requires a CUDA device"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    check_certified_cell(op, cell)
