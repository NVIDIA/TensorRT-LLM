# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for rms_norm_gated (GDN output norm + silu gate; z a column view of the TP4 in_proj output)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.norm.rms_norm_gated import (
    rms_norm_gated as op,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_cells(cell):
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(3)
    T, HV, N = s["tokens"], s["hv"], s["n"]
    x = torch.randn(T * HV, N, generator=g, device="cuda").to(torch.bfloat16)
    proj = torch.randn(T, s["z_stride"], generator=g, device="cuda").to(torch.bfloat16)
    z = proj[:, 2560 : 2560 + HV * N].view(T, HV, N)  # z columns of in_proj_qkvz
    w = (torch.randn(N, generator=g, device="cuda") * 0.5 + 1).to(torch.float32)
    op.is_valid(x, z, w, 1e-6)
    x0, p0 = x.clone(), proj.clone()
    out = op(x, z, w, 1e-6)
    torch.testing.assert_close(out, op.reference(x, z, w, 1e-6))
    assert torch.equal(x, x0) and torch.equal(proj, p0), "inputs are read-only"


def test_guard_refuses_wrong_head_layout():
    x = torch.randn(24, 128, device="cuda").to(torch.bfloat16)
    z = torch.randn(2, 256, device="cuda").to(torch.bfloat16)[:, :].view(2, 2, 128)[:, :, :]
    z = torch.randn(2, 12, 256, device="cuda").to(torch.bfloat16)[:, :, :128]
    with pytest.raises(AssertionError):
        op.is_valid(x, z, torch.ones(128, device="cuda"), 1e-6)
