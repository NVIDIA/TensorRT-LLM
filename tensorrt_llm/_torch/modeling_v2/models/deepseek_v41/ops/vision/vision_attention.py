# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bidirectional self-attention within each image at the default `1 / sqrt(head_dim)` scale."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate
from typing import cast

import torch
import torch.nn.functional as F
from torch.nn.attention.varlen import varlen_attn

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._utils import async_tensor_h2d


class VisionSegments:
    """Attention boundaries shared by all blocks of one packed call."""

    def __init__(self, lengths: Sequence[int], patches: torch.Tensor) -> None:
        offsets = list(accumulate(lengths, initial=0))
        self.cu_seqlens = async_tensor_h2d(offsets, torch.int32, patches.device)
        self.longest = max(lengths)
        self.mask: torch.Tensor | None = None
        if not patches.is_cuda or patches.dtype not in (torch.bfloat16, torch.float16):
            # CPU and fp32 SDPA use a block diagonal mask. The CUDA bf16 path needs only offsets.
            ids = torch.bucketize(
                torch.arange(sum(lengths), device=patches.device), self.cu_seqlens[1:], right=True
            )
            self.mask = ids[:, None] == ids[None, :]


class VisionAttention(OpWrapper):
    """Map `q, k, v [N, heads, d]` to `[N, heads * d]` in their dtype.

    One image uses stock's SDPA views. For packed patches, `segments` gives the cumulative
    patch counts (int32, starting at zero) and the largest patch count of any image."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="a 36 x 36 grid (1296 patches), 16 heads of 64",
            spec=dict(n=1296, heads=16, head_dim=64),
        ),
        Cell(
            why="the largest image the processor plans: 1024 tokens of 3 x 3 patches",
            spec=dict(n=9216, heads=16, head_dim=64),
        ),
        Cell(why="a tiny grid (fewer patches than a tile)", spec=dict(n=9, heads=16, head_dim=64)),
        Cell(
            why="packed grids of different sizes, with a short middle segment",
            spec=dict(n=2385, lengths=(1296, 9, 1080), heads=16, head_dim=64),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        segments: VisionSegments | None = None,
    ) -> torch.Tensor:
        if segments is not None and segments.mask is None:
            cu, longest = segments.cu_seqlens, segments.longest
            # V is a view into fused QKV. Give it the same packed strides as rotated Q and K.
            out = varlen_attn(q, k, v.contiguous(), cu, cu, longest, longest)
            return cast(torch.Tensor, out).flatten(1)
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=None if segments is None else segments.mask,
        )
        return out.squeeze(0).transpose(0, 1).reshape(q.shape[0], -1)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        segments: VisionSegments | None = None,
    ) -> torch.Tensor:
        """Softmax attention per head in float32, rounded once."""
        if segments is not None:
            offsets = segments.cu_seqlens.tolist()
            return torch.cat(
                [self.reference(q[a:b], k[a:b], v[a:b]) for a, b in zip(offsets, offsets[1:])]
            )
        scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * q.shape[-1] ** -0.5
        out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.float())
        return out.reshape(q.shape[0], -1).to(q.dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        segments: VisionSegments | None = None,
    ) -> None:
        assert q.shape == k.shape == v.shape and q.dim() == 3
        assert q.dtype == k.dtype == v.dtype
        if segments is not None:
            cu = segments.cu_seqlens
            assert cu.device == q.device and cu.ndim == 1 and cu.dtype == torch.int32
            assert cu[0] == 0 and cu[-1] == q.shape[0]
            lengths = cu.diff()
            assert lengths.min() > 0 and lengths.max() == segments.longest


vision_attention = VisionAttention()
