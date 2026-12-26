# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for causal_conv1d_verify (MTP verify rows with per-step windows saved)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.causal_conv1d_verify import (
    causal_conv1d_verify,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")

DEV, DIM, W = "cuda", 2560, 4


def _rnd(*shape, seed=0, scale=1.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(*shape, generator=g, device=DEV) * scale).to(torch.bfloat16)


@pytest.mark.parametrize("cell", causal_conv1d_verify.CELLS, ids=lambda c: c.why)
def test_verify_matches_reference(cell):
    n, t = cell.spec["n"], cell.spec["t"]
    slots = 160
    x_tok = _rnd(n * t, DIM, seed=1)
    x = x_tok.reshape(n, t, DIM).transpose(1, 2)
    pool = _rnd(slots, DIM, W - 1, seed=2)
    weight = _rnd(DIM, W, seed=3, scale=0.5)
    idx = torch.randperm(slots, device=DEV)[:n].to(torch.int32)
    inter = torch.zeros(slots, t, DIM, W - 1, dtype=torch.bfloat16, device=DEV)
    ii = torch.arange(n, dtype=torch.int32, device=DEV)
    causal_conv1d_verify.is_valid(x, pool, weight, idx, inter, ii)
    want_y, want_w = causal_conv1d_verify.reference(x, pool, weight, idx, inter, ii)
    pool_before = pool.clone()
    live = idx.long()
    got_y = causal_conv1d_verify(x, pool, weight, idx, inter, ii)
    torch.testing.assert_close(
        got_y, want_y, rtol=2e-2, atol=1.5e-2
    )  # fp32 vs fp64 taps: one bf16 ulp
    assert torch.equal(inter[:n], want_w), "saved per-step windows"
    assert torch.equal(pool[live], want_w[:, -1]), "conv_state advanced past every row"
    others = torch.ones(pool.shape[0], dtype=torch.bool, device=DEV)
    others[live] = False
    assert torch.equal(pool[others], pool_before[others]), "other slots untouched"
