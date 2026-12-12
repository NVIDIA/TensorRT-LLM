# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for fused 5-layer Qwen3 GQA DSpark draft ops (k31_dspark_gqa_ops)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.k31_dspark_gqa_ops import (
    HEAD_DIM,
    k31_gqa_ctx_kv_norm_rope_scatter,
    k31_gqa_qk_norm_rope_append,
    k31_gqa_unfold_attn_out,
    reference_ctx_kv_norm_rope_scatter,
    reference_qk_norm_rope_append,
    reference_unfold_attn_out,
)

pytestmark = pytest.mark.cpu_only


def _atol_for(dtype: torch.dtype) -> float:
    return 1e-2 if dtype == torch.bfloat16 else 1e-5


def _make_cos_sin_cache(
    max_pos: int, head_dim: int = HEAD_DIM, theta: float = 1_000_000.0
) -> torch.Tensor:
    """Build a FlashInfer-format FP32 ``[max_pos, head_dim]`` NeoX cos/sin cache."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_pos, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).contiguous()


def _stock_rmsnorm_neox_rope(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Independent stock PyTorch RMSNorm + NeoX RoPE matching modeling_dflash.py."""
    head_dim = x.shape[-1]
    half_dim = head_dim // 2
    normed = F.rms_norm(x.float(), (head_dim,), eps=eps) * norm_weight.float()
    normed = normed.to(x.dtype).float()
    cs = cos_sin_cache[positions.long()]
    cos, sin = cs[..., :half_dim], cs[..., half_dim:]
    x1, x2 = normed[..., :half_dim], normed[..., half_dim:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)


def _make_sentinel_caches(
    num_layers: int,
    num_pages: int,
    nkv_local: int,
    page_size: int,
    head_dim: int,
    dtype: torch.dtype,
    seed: int,
) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return [
        torch.randn((num_pages, 2, nkv_local, page_size, head_dim), generator=gen, dtype=dtype)
        + float(layer_idx + 3)
        for layer_idx in range(num_layers)
    ]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("nkv_local", [1, 2])
@pytest.mark.parametrize("strided", [False, True])
def test_ctx_kv_norm_rope_scatter_parity(dtype: torch.dtype, nkv_local: int, strided: bool) -> None:
    """Verify 5-layer context KV RMSNorm + NeoX RoPE + HND scatter against independent stock math."""
    gen = torch.Generator().manual_seed(101 + nkv_local * 7 + int(strided))
    num_tokens, num_layers, page_size, num_pages = 11, 5, 16, 6
    eps = 1e-6

    if strided:
        backing = torch.randn(
            (num_tokens, num_layers, 2, nkv_local + 1, HEAD_DIM), generator=gen, dtype=dtype
        )
        kv_raw = backing[:, :, :, :nkv_local, :]
        assert not kv_raw.is_contiguous()
    else:
        kv_raw = torch.randn(
            (num_tokens, num_layers, 2, nkv_local, HEAD_DIM), generator=gen, dtype=dtype
        )

    k_norm_weights = torch.randn((num_layers, HEAD_DIM), generator=gen, dtype=dtype)
    cos_sin_cache = _make_cos_sin_cache(max_pos=256)
    ctx_positions = torch.randint(0, 256, (num_tokens,), generator=gen, dtype=torch.int32)

    # Distinct destination (page, offset) pairs across the pool.
    flat_slots = torch.randperm(num_pages * page_size, generator=gen)[:num_tokens]
    store_pages = (flat_slots // page_size).to(torch.int32)
    store_offsets = (flat_slots % page_size).to(torch.int32)
    store_mask = torch.tensor([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1], dtype=torch.uint8)

    base_caches = _make_sentinel_caches(
        num_layers, num_pages, nkv_local, page_size, HEAD_DIM, dtype, seed=202
    )
    stock_caches = [c.clone() for c in base_caches]
    ref_caches = [c.clone() for c in base_caches]
    op_caches = [c.clone() for c in base_caches]

    # Independent stock per-layer RMSNorm + NeoX RoPE + HND store.
    for t in range(num_tokens):
        if int(store_mask[t]) == 0:
            continue
        p = int(store_pages[t])
        o = int(store_offsets[t])
        pos = ctx_positions[t]
        for layer_idx in range(num_layers):
            k_rot = _stock_rmsnorm_neox_rope(
                kv_raw[t, layer_idx, 0],
                k_norm_weights[layer_idx],
                cos_sin_cache,
                pos,
                eps,
            )
            stock_caches[layer_idx][p, 0, :, o, :] = k_rot
            stock_caches[layer_idx][p, 1, :, o, :] = kv_raw[t, layer_idx, 1]

    reference_ctx_kv_norm_rope_scatter(
        kv_raw,
        k_norm_weights,
        cos_sin_cache,
        ctx_positions,
        store_pages,
        store_offsets,
        store_mask,
        ref_caches,
        eps=eps,
    )
    k31_gqa_ctx_kv_norm_rope_scatter(
        kv_raw,
        k_norm_weights,
        cos_sin_cache,
        ctx_positions,
        store_pages,
        store_offsets,
        store_mask,
        op_caches,
        eps=eps,
    )

    atol = _atol_for(dtype)
    for layer_idx in range(num_layers):
        torch.testing.assert_close(
            ref_caches[layer_idx], stock_caches[layer_idx], atol=atol, rtol=0.0
        )
        torch.testing.assert_close(
            op_caches[layer_idx], stock_caches[layer_idx], atol=atol, rtol=0.0
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "num_heads,num_kv_heads",
    [
        (4, 1),  # TP16 (64Q / 16KV)
        (8, 1),  # TP16 (128Q / 16KV) or TP8 (64Q / 8KV)
        (8, 2),  # TP8 (64Q / 16KV)
        (16, 2),  # TP8 (128Q / 16KV)
    ],
)
@pytest.mark.parametrize("folded_layout", [False, True])
def test_qk_norm_rope_append_standard_and_folded_parity(
    dtype: torch.dtype,
    num_heads: int,
    num_kv_heads: int,
    folded_layout: bool,
) -> None:
    """Verify Q/K RMSNorm + NeoX RoPE + direct HND KV append for standard and folded layouts."""
    gen = torch.Generator().manual_seed(
        505 + num_heads * 13 + num_kv_heads * 3 + int(folded_layout)
    )
    batch_size, block_size = 3, 7
    num_tokens = batch_size * block_size
    page_size, num_pages = 16, 5
    eps = 1e-6

    q_size = num_heads * HEAD_DIM
    kv_size = num_kv_heads * HEAD_DIM
    # Non-contiguous row-strided qkv view to verify zero copy assumptions.
    qkv_backing = torch.randn((num_tokens, q_size + 2 * kv_size + 64), generator=gen, dtype=dtype)
    qkv = qkv_backing[:, : q_size + 2 * kv_size]
    assert not qkv.is_contiguous()

    q_norm_weight = torch.randn((HEAD_DIM,), generator=gen, dtype=dtype)
    k_norm_weight = torch.randn((HEAD_DIM,), generator=gen, dtype=dtype)
    cos_sin_cache = _make_cos_sin_cache(max_pos=512)
    positions = torch.randint(0, 512, (num_tokens,), generator=gen, dtype=torch.int32)

    flat_slots = torch.randperm(num_pages * page_size, generator=gen)[:num_tokens]
    block_pages = (flat_slots // page_size).to(torch.int32)
    block_offsets = (flat_slots % page_size).to(torch.int32)

    base_cache = _make_sentinel_caches(
        1, num_pages, num_kv_heads, page_size, HEAD_DIM, dtype, seed=606
    )[0]
    stock_cache = base_cache.clone()
    ref_cache = base_cache.clone()
    op_cache = base_cache.clone()

    # Independent stock computation (modeling_dflash.py + dflash_trtllm_folded_block_attention).
    q_raw = qkv[:, :q_size].reshape(num_tokens, num_heads, HEAD_DIM)
    k_raw = qkv[:, q_size : q_size + kv_size].reshape(num_tokens, num_kv_heads, HEAD_DIM)
    v_raw = qkv[:, q_size + kv_size :].reshape(num_tokens, num_kv_heads, HEAD_DIM)
    stock_q_std = _stock_rmsnorm_neox_rope(
        q_raw, q_norm_weight, cos_sin_cache, positions[:, None], eps
    )
    stock_k = _stock_rmsnorm_neox_rope(k_raw, k_norm_weight, cos_sin_cache, positions[:, None], eps)
    if folded_layout:
        group = num_heads // num_kv_heads
        stock_q = (
            stock_q_std.reshape(batch_size, block_size, num_kv_heads, group, HEAD_DIM)
            .permute(0, 2, 1, 3, 4)
            .contiguous()
        )
        expected_shape = (batch_size, num_kv_heads, block_size, group, HEAD_DIM)
    else:
        stock_q = stock_q_std
        expected_shape = (num_tokens, num_heads, HEAD_DIM)

    for t in range(num_tokens):
        p = int(block_pages[t])
        o = int(block_offsets[t])
        stock_cache[p, 0, :, o, :] = stock_k[t]
        stock_cache[p, 1, :, o, :] = v_raw[t]

    ref_q = reference_qk_norm_rope_append(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        block_pages,
        block_offsets,
        ref_cache,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=HEAD_DIM,
        eps=eps,
        folded_layout=folded_layout,
        block_size=block_size if folded_layout else None,
    )
    op_q = k31_gqa_qk_norm_rope_append(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        block_pages,
        block_offsets,
        op_cache,
        eps=eps,
        folded_layout=folded_layout,
        block_size=block_size if folded_layout else None,
    )

    atol = _atol_for(dtype)
    assert tuple(ref_q.shape) == expected_shape and ref_q.is_contiguous()
    assert tuple(op_q.shape) == expected_shape and op_q.is_contiguous()
    torch.testing.assert_close(ref_q, stock_q, atol=atol, rtol=0.0)
    torch.testing.assert_close(op_q, stock_q, atol=atol, rtol=0.0)
    torch.testing.assert_close(ref_cache, stock_cache, atol=atol, rtol=0.0)
    torch.testing.assert_close(op_cache, stock_cache, atol=atol, rtol=0.0)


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
