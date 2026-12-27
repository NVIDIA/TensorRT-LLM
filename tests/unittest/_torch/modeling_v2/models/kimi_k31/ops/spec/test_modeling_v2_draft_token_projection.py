# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate lookup of the first draft-layer projection during post-verification bookkeeping."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec.k31_dspark_post_verify import (
    k31_dspark_post_verify_prepare,
)


@pytest.mark.parametrize("anchor", [2, -1, 32])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_prepare_token_projection(anchor, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    def token(values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    embed = torch.zeros((32, 64), device=device, dtype=torch.bfloat16)
    table = torch.arange(32 * 512, device=device, dtype=torch.float32).reshape(32, 512).bfloat16()
    mask = -torch.arange(512, device=device, dtype=torch.float32).bfloat16()
    out = torch.full((7, 512), float("nan"), device=device, dtype=torch.bfloat16)
    k31_dspark_post_verify_prepare(
        token([2]),
        token([[1, anchor, 0, 0, 0, 0, 0, 0]]),
        token([0]),
        token([2, 0]).long(),
        token([[0, 1, 2, 3], [0, 0, 0, 0]]),
        token([2]),
        page_size=64,
        block_size=7,
        width=8,
        max_ctx=256,
        dummy_slot=1,
        embed_weight=embed,
        mask_row=embed[0],
        token_projection=(table, mask, out),
    )
    expected = table[anchor] if 0 <= anchor < 32 else torch.zeros_like(mask)
    assert torch.equal(out[0], expected)
    assert torch.equal(out[1:], mask.expand(6, -1))
