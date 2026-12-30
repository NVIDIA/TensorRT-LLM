# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for add_rmsnorm (the DFlash drafter's residual add + RMS norm)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.norm.add_rmsnorm import (
    add_rmsnorm as op,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_cells(cell):
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(5)
    x = torch.randn(s["rows"], s["hidden"], generator=g, device="cuda").to(torch.bfloat16)
    r = (torch.randn(s["rows"], s["hidden"], generator=g, device="cuda") * 3).to(torch.bfloat16)
    w = (torch.randn(s["hidden"], generator=g, device="cuda") * 0.5 + 1).to(torch.bfloat16)
    op.is_valid(x, r, w, 1e-6)
    x0, r0 = x.clone(), r.clone()
    out, res = op(x, r, w, 1e-6)
    ref_out, ref_res = op.reference(x, r, w, 1e-6)
    torch.testing.assert_close(out, ref_out)
    assert torch.equal(res, ref_res), "the new residual is the fp32 sum rounded once, exactly"
    assert torch.equal(x, x0) and torch.equal(r, r0), "inputs are read-only"
