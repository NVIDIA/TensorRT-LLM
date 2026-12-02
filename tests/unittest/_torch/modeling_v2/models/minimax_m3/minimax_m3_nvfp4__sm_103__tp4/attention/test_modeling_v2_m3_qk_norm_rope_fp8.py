# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_qk_norm_rope_fp8 entry of the MiniMax-M3 sm_103 tp4 target (the out-of-place FP8 form of the
fused per-head Gemma RMSNorm + partial NeoX RoPE), over its cells. The test body is the family's
ops/attention/_m3_qk_norm_rope_fp8_cases.py, shared with the family m3_qk_norm_rope_fp8 of the sm_107 targets."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_qk_norm_rope_fp8_sm103 import (  # noqa: E501
    m3_qk_norm_rope_fp8 as op,
)

__extra_import_path__ = ["../../ops/attention"]
from _m3_qk_norm_rope_fp8_cases import check_certified_cell  # noqa: E402

assert torch.cuda.is_available(), "m3_qk_norm_rope_fp8 requires a CUDA device"


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    check_certified_cell(op, cell)
