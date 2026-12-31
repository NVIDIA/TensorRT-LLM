# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unfold DSpark attention rows and check folded queries against the standard layout."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.k31_dspark_gqa_ops import (
    HEAD_DIM,
    k31_gqa_qk_norm_rope_append,
    k31_gqa_unfold_attn_out,
    reference_unfold_attn_out,
)

pytestmark = pytest.mark.cpu_only


def _make_cos_sin_cache(
    max_pos: int, head_dim: int = HEAD_DIM, theta: float = 1_000_000.0
) -> torch.Tensor:
    """Build a FlashInfer-format FP32 ``[max_pos, head_dim]`` NeoX cos/sin cache."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_pos, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).contiguous()


@pytest.mark.parametrize(
    "batch_size,block_size,num_heads,num_kv_heads,expect_zero_copy",
    [
        (1, 8, 4, 1, True),  # C1 TEP16 (nkv_local=1 -> zero-copy view)
        (4, 7, 8, 1, True),  # TP8 nkv=8 (nkv_local=1 -> zero-copy view)
        (4, 7, 8, 2, False),  # C44-style TP8 (nkv_local=2 -> unfold transpose)
        (3, 5, 16, 4, False),  # TP4 (nkv_local=4 -> unfold transpose)
    ],
)
def test_gqa_unfold_attn_out_zero_copy_and_multi_kv(
    batch_size: int,
    block_size: int,
    num_heads: int,
    num_kv_heads: int,
    expect_zero_copy: bool,
) -> None:
    """Verify zero-copy ``.view`` when ``nkv_local == 1`` and exact unfold when ``nkv_local > 1``."""
    gen = torch.Generator().manual_seed(909 + num_heads + num_kv_heads)
    group = num_heads // num_kv_heads
    q_size = num_heads * HEAD_DIM

    out_folded_5d = torch.randn(
        (batch_size, num_kv_heads, block_size, group, HEAD_DIM),
        generator=gen,
        dtype=torch.bfloat16,
    )
    out_folded_3d = out_folded_5d.view(batch_size, num_kv_heads * block_size * group, HEAD_DIM)

    expected = reference_unfold_attn_out(
        out_folded_5d, batch_size, block_size, num_kv_heads, num_heads, HEAD_DIM
    )
    out_from_3d = k31_gqa_unfold_attn_out(
        out_folded_3d, batch_size, block_size, num_kv_heads, num_heads, HEAD_DIM
    )
    out_from_5d = k31_gqa_unfold_attn_out(
        out_folded_5d, batch_size, block_size, num_kv_heads, num_heads, HEAD_DIM
    )

    assert tuple(out_from_3d.shape) == (batch_size * block_size, q_size)
    assert torch.equal(out_from_3d, expected)
    assert torch.equal(out_from_5d, expected)
    if expect_zero_copy:
        assert out_from_3d.data_ptr() == out_folded_3d.data_ptr()
        assert out_from_5d.data_ptr() == out_folded_5d.data_ptr()
    else:
        assert out_from_3d.data_ptr() != out_folded_3d.data_ptr()

    # Round-trip: folded Q from k31_gqa_qk_norm_rope_append unfolded matches standard Q bit-for-bit.
    num_tokens = batch_size * block_size
    kv_size = num_kv_heads * HEAD_DIM
    qkv = torch.randn((num_tokens, q_size + 2 * kv_size), generator=gen, dtype=torch.bfloat16)
    q_w = torch.randn((HEAD_DIM,), generator=gen, dtype=torch.bfloat16)
    k_w = torch.randn((HEAD_DIM,), generator=gen, dtype=torch.bfloat16)
    cs = _make_cos_sin_cache(128)
    positions = torch.arange(num_tokens, dtype=torch.int32)
    pages = torch.zeros((num_tokens,), dtype=torch.int32)
    offs = torch.arange(num_tokens, dtype=torch.int32) % 32
    cache_std = torch.zeros((2, 2, num_kv_heads, 32, HEAD_DIM), dtype=torch.bfloat16)
    cache_fld = torch.zeros_like(cache_std)

    q_std = k31_gqa_qk_norm_rope_append(
        qkv, q_w, k_w, cs, positions, pages, offs, cache_std, folded_layout=False
    )
    q_fld = k31_gqa_qk_norm_rope_append(
        qkv,
        q_w,
        k_w,
        cs,
        positions,
        pages,
        offs,
        cache_fld,
        folded_layout=True,
        block_size=block_size,
    )
    q_roundtrip = k31_gqa_unfold_attn_out(
        q_fld, batch_size, block_size, num_kv_heads, num_heads, HEAD_DIM
    )
    assert torch.equal(q_roundtrip, q_std.reshape(num_tokens, q_size))
    assert torch.equal(cache_fld, cache_std)
