# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the causal_conv1d_update / causal_conv1d_fwd entries (TP4 GDN conv: 2560 channels, width 4)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.causal_conv1d_fwd import (
    causal_conv1d_fwd,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.causal_conv1d_update import (
    QKVZ_DIM,
    causal_conv1d_update,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")

DEV, DIM, W = "cuda", 2560, 4


def _rnd(*shape, seed=0, scale=1.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(*shape, generator=g, device=DEV) * scale).to(torch.bfloat16)


@pytest.mark.parametrize("cell", causal_conv1d_update.CELLS, ids=lambda c: c.why)
def test_update_matches_reference(cell):
    s = cell.spec
    rows = s["rows"]
    slots_n = 160
    proj = _rnd(rows, QKVZ_DIM, seed=1)
    x = proj[:, :DIM]
    pool = _rnd(slots_n, DIM, W - 1, seed=2)
    weight = _rnd(DIM, W, seed=3, scale=0.5)
    if s.get("slots") == "scattered":
        idx = torch.randperm(slots_n, device=DEV)[:rows].to(torch.int32)
    else:
        idx = torch.arange(rows, dtype=torch.int32, device=DEV)
    if s.get("pad") and rows > 1:
        idx[1] = -1
    causal_conv1d_update.is_valid(x, pool, weight, None, True, None, idx, -1)
    want_x, want_pool = causal_conv1d_update.reference(
        x.clone(), pool, weight, None, True, None, idx, -1
    )
    # The kernel reads and writes the projection in place, with the projection's row stride.
    got_proj = proj.clone()
    got_x = got_proj[:, :DIM]
    assert got_x.stride(0) == QKVZ_DIM
    got_pool = pool.clone()
    causal_conv1d_update(got_x, got_pool, weight, None, True, None, idx, -1)
    torch.testing.assert_close(got_x, want_x)
    assert torch.equal(got_pool, want_pool)
    assert torch.equal(got_proj[:, DIM:], proj[:, DIM:]), "the unused projection suffix was written"


@pytest.mark.parametrize("strided", [False, True], ids=["dense", "projection-slice"])
@pytest.mark.parametrize("cell", causal_conv1d_fwd.CELLS, ids=lambda c: c.why)
def test_fwd_matches_reference(cell, strided):
    seqlens, init = cell.spec["seqlens"], cell.spec["init"]
    T, n = sum(seqlens), len(seqlens)
    # The production input is `proj[:, :DIM].t()` of a wider projection: token stride QKVZ_DIM, not DIM.
    proj = _rnd(T, QKVZ_DIM if strided else DIM, seed=4)
    proj_before = proj.clone()
    x_t = proj[:, :DIM].t()  # channel-last [dim, T]
    assert (x_t.stride(1) == QKVZ_DIM) == strided
    weight = _rnd(DIM, W, seed=5, scale=0.5)
    states = _rnd(16, DIM, W - 1, seed=6)
    qsl = torch.tensor(
        [0, *torch.tensor(seqlens).cumsum(0).tolist()], dtype=torch.int32, device=DEV
    )
    cache = torch.arange(n, dtype=torch.int32, device=DEV) + 3
    has_init = torch.tensor(init, dtype=torch.bool, device=DEV)
    out_t = torch.empty(T, DIM, dtype=torch.bfloat16, device=DEV).t()
    causal_conv1d_fwd.is_valid(x_t, weight, None, states, qsl, cache, has_init, True, -1, out_t)
    want_out, want_states = causal_conv1d_fwd.reference(
        x_t, weight, None, states, qsl, cache, has_init, True, -1, out_t
    )
    got_states = states.clone()
    causal_conv1d_fwd(x_t, weight, None, got_states, qsl, cache, has_init, True, -1, out_t)
    torch.testing.assert_close(out_t, want_out)
    assert torch.equal(got_states, want_states)
    assert torch.equal(proj, proj_before), "the input projection was written"
