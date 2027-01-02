# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for qk_rms_rope (the DFlash drafter's per-head q / k RMS norm + NeoX rotary)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.attention.qk_rms_rope import (
    qk_rms_rope as op,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_cells(cell):
    s = cell.spec
    rows, hq, hkv, hd = s["rows"], s["heads"], s["kv_heads"], s["head_dim"]
    g = torch.Generator(device="cuda").manual_seed(9)
    qkv = torch.randn(rows, (hq + hkv) * hd + s["extra"], generator=g, device="cuda").to(
        torch.bfloat16
    )
    qw = (torch.randn(hd, generator=g, device="cuda") * 0.5 + 1).to(torch.bfloat16)
    kw = (torch.randn(hd, generator=g, device="cuda") * 0.5 + 1).to(torch.bfloat16)
    pos = torch.randint(0, 20000, (rows,), generator=g, device="cuda").float()
    inv = 1.0 / (1e7 ** (torch.arange(0, hd, 2, device="cuda").float() / hd))
    ang = pos.unsqueeze(-1) * inv
    cos, sin = torch.cos(ang), torch.sin(ang)
    args = (qkv, qw, kw, cos, sin, 1e-6, hq, hkv)
    op.is_valid(*args)
    q0 = qkv.clone()
    q, k = op(*args)
    rq, rk = op.reference(*args)
    assert q.shape == (rows, hq, hd) and k.shape == (rows, hkv, hd)
    torch.testing.assert_close(q, rq)
    torch.testing.assert_close(k, rk)
    assert torch.equal(qkv, q0), "inputs are read-only"
