# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFlash block attention over a pooled contiguous K/V cache (flash-attn ``flash_attn_with_kvcache``).

Call signature::

    block_attention(q, k_cache, v_cache, cache_seqlens, cache_batch_idx, causal, window) -> out

    q              [B, block, Hq, D] bf16   the block's queries (post q_norm and RoPE)
    k_cache        [pool, S, Hkv, D] bf16   one layer of the pooled cache; row ``cache_batch_idx[b]`` is request b's
    v_cache        [pool, S, Hkv, D]
    cache_seqlens  [B] int32                keys per request, context AND the block's own rows (already appended)
    cache_batch_idx [B] int32
    causal, window                          the layer's mask: ``window = (left, right)``, ``(-1, -1)`` none; causal
                                            lines query i up with key ``seqlen - block + i`` (the block is the tail)
    out            [B, block, Hq, D]

A non-causal, unwindowed layer lets every row of the block see the same keys, so the ``Hq / Hkv`` query heads that
share a KV head are folded into the row dimension (``[B, group * block, Hkv, D]``): each CTA then streams a KV
head's context once for the whole group. The fold is exact; masked layers stay unfolded.
"""

from __future__ import annotations

from typing import Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

_HEADS = dict(heads=8, kv_heads=2, head_dim=128)  # TP4 shard of the 32 / 8 / 128 drafter


class BlockAttention(OpWrapper):
    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="sliding layer, causal window 2048, long context",
            spec=dict(batch=2, block=8, ctx=6000, causal=True, window=(2047, 2047), **_HEADS),
        ),
        Cell(
            why="sliding layer, context shorter than the window",
            spec=dict(batch=2, block=8, ctx=300, causal=True, window=(2047, 2047), **_HEADS),
        ),
        Cell(
            why="full layer, non-causal, folded query heads",
            spec=dict(batch=3, block=8, ctx=5000, causal=False, window=(-1, -1), **_HEADS),
        ),
        Cell(
            why="full layer, empty context (first block)",
            spec=dict(batch=1, block=8, ctx=0, causal=False, window=(-1, -1), **_HEADS),
        ),
        Cell(
            why="decode batch 8, 16-wide block, full",
            spec=dict(batch=8, block=16, ctx=2500, causal=False, window=(-1, -1), **_HEADS),
        ),
    )

    note = """
    Metadata consumed: none. Numerics: flash-attn bf16 with fp32 accumulation; within the default bf16 band of the
    fp32 reference. Window bounds are inclusive (flash-attn convention). Only VANILLA (contiguous per-slot cache).
    """

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cache_batch_idx: torch.Tensor,
        causal: bool,
        window: Tuple[int, int],
    ) -> torch.Tensor:
        from flash_attn import flash_attn_with_kvcache

        B, block, hq, d = q.shape
        hkv = k_cache.shape[2]
        group = hq // hkv
        fold = group > 1 and not causal and tuple(window) == (-1, -1)
        if fold:
            q_in = (
                q.reshape(B, block, hkv, group, d)
                .permute(0, 3, 1, 2, 4)
                .reshape(B, group * block, hkv, d)
            )
        else:
            q_in = q
        out = flash_attn_with_kvcache(
            q=q_in,
            k_cache=k_cache,
            v_cache=v_cache,
            cache_seqlens=cache_seqlens,
            cache_batch_idx=cache_batch_idx,
            causal=causal,
            window_size=tuple(window),
        )
        if fold:
            out = out.view(B, group, block, hkv, d).permute(0, 2, 3, 1, 4).reshape(B, block, hq, d)
        return out

    def reference(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cache_batch_idx: torch.Tensor,
        causal: bool,
        window: Tuple[int, int],
    ) -> torch.Tensor:
        B, block, hq, d = q.shape
        hkv = k_cache.shape[2]
        group = hq // hkv
        left, right = window
        out = torch.empty_like(q)
        for b in range(B):
            n = int(cache_seqlens[b])
            slot = int(cache_batch_idx[b])
            k = k_cache[slot, :n].float().repeat_interleave(group, dim=1)  # [n, Hq, D]
            v = v_cache[slot, :n].float().repeat_interleave(group, dim=1)
            scores = torch.einsum("qhd,khd->hqk", q[b].float(), k) * d**-0.5
            qpos = torch.arange(block, device=q.device).view(-1, 1) + (n - block)
            kpos = torch.arange(n, device=q.device).view(1, -1)
            allowed = torch.ones(block, n, dtype=torch.bool, device=q.device)
            if causal:
                allowed &= kpos <= qpos
            if left >= 0:
                allowed &= kpos >= qpos - left
            if right >= 0:
                allowed &= kpos <= qpos + right
            probs = torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
            out[b] = torch.einsum("hqk,khd->qhd", probs, v).to(q.dtype)
        return out

    def is_valid(self, q, k_cache, v_cache, cache_seqlens, cache_batch_idx, causal, window) -> None:
        B, block = q.shape[:2]
        assert q.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
        assert q.shape[2] % k_cache.shape[2] == 0 and q.shape[3] == k_cache.shape[3]
        assert cache_seqlens.dtype == torch.int32 and cache_batch_idx.dtype == torch.int32
        assert bool((cache_seqlens >= block).all()), "cache_seqlens counts the block's own rows"
        assert int(cache_seqlens.max()) <= k_cache.shape[1], "a request's keys exceed the cache"
        assert int(cache_batch_idx.max()) < k_cache.shape[0]
        assert k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1


block_attention = BlockAttention()
