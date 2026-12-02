# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for ops/attention/m3_qk_norm_rope_fp8: the out-of-place FP8 form of the fused per-head Gemma RMSNorm +
partial NeoX RoPE against the in-place kernel followed by the E4M3 cast, over the cells of the MiniMax-M3 sm_107 tp2,
tp4 and tp8 targets (``CELLS_BY_TP``, each TP's per-rank heads).

Tolerance: V is a cast, so it matches bit for bit; Q and K round once from fp32 where the composition rounds through
bf16 first, so each element is within one E4M3 step of it.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_qk_norm_rope_fp8 import (  # noqa: E501
    m3_qk_norm_rope_fp8 as op,
)

__extra_import_path__ = ["."]
from _m3_qk_norm_rope_fp8_cases import check_certified_cell  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("m3_qk_norm_rope_fp8 requires a CUDA device", allow_module_level=True)

CELLS = [(tp, cell) for tp, cells in op.CELLS_BY_TP.items() for cell in cells]


@pytest.mark.parametrize("tp,cell", CELLS, ids=[f"tp{tp}-{c.why[:44]}" for tp, c in CELLS])
def test_certified_cells(tp, cell) -> None:
    """The body (inputs and tolerance) is ``_m3_qk_norm_rope_fp8_cases``, shared with the sm_103 copies of the op."""
    check_certified_cell(op, cell)
