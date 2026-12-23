# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cover replay across an unmapped compressor page and a partially reused page."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_replay_compression import (
    csa2_replay_compress,
)


# MV2-EXCEPTION(unit-test): a replay prefix wrote compressor state through an unmapped page.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA compressor")
@pytest.mark.parametrize("claim", [240, 241])
def test_replay_preserves_state_before_first_live_pair(claim):
    # The odd claim needs its preceding row to complete the first pair.
    start, end, first = 100, 320, 240
    rows, dim = end - start, 512
    ctx = SimpleNamespace(
        pos=torch.arange(start, end, device="cuda"),
        segs=[(0, rows, 0, end)],
        paged=False,
        hist_rows=(claim,),
        cache={},
    )
    i32 = dict(dtype=torch.int32, device="cuda")
    table = torch.tensor([[-1, 0, 1]], **i32)
    # A guard page before each pool catches writes through page index -1.
    state = torch.full((2, 3, 128, dim), 7.0, device="cuda", dtype=torch.float32)
    src = torch.zeros(rows, 2 * dim, device="cuda", dtype=torch.bfloat16)
    src[:, :dim] = 1
    latent, keys = csa2_replay_compress(
        ctx,
        src,
        (state[0, 1:], state[1, 1:], table, table),
        torch.tensor([end], **i32),
        torch.tensor([start], **i32),
        torch.tensor([0, rows], **i32),
        torch.tensor([0, rows // 2], **i32),
        rows // 2,
        src.new_ones(dim),
        1e-6,
        torch.eye(128, dim, device="cuda", dtype=src.dtype),
        2,
    )
    expected = torch.full_like(state, 7.0)
    expected.view(2, -1, dim)[:, first:end] = src[first - start :].view(-1, 2, dim).transpose(0, 1)
    assert torch.equal(state, expected)
    # Uniform values and an identity projection give unit outputs for the live pairs.
    for output in (latent, keys):
        live = torch.zeros_like(output)
        live[(first - start) // 2 : rows // 2] = 1
        assert torch.equal(output, live)
