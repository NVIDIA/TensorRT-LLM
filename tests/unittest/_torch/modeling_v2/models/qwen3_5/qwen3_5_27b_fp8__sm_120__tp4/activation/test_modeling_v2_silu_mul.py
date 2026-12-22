# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for silu_mul (SwiGLU over the fused gate_up projection, TP4 intermediate 4352)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.activation.silu_mul import (
    silu_mul as op,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_cells(cell):
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(4)
    x = (torch.randn(s["tokens"], 2 * s["inter"], generator=g, device="cuda") * 2).to(
        torch.bfloat16
    )
    op.is_valid(x)
    x0 = x.clone()
    out = op(x)
    assert out.shape == (s["tokens"], s["inter"]) and out.is_contiguous()
    torch.testing.assert_close(out, op.reference(x))
    assert torch.equal(x, x0)


def test_zero_tokens():
    assert op(torch.empty(0, 8704, device="cuda", dtype=torch.bfloat16)).shape == (0, 4352)
