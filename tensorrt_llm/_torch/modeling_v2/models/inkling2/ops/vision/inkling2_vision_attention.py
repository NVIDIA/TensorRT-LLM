# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inkling 2's vision attention: full softmax attention within each image, none across images.

Row `t` of image `n`'s segment attends to every row of that segment (its class token and its
patches), with the scale `1 / sqrt(D)`:

    out_t = sum_s softmax_s(q_t . k_s / sqrt(D)) v_s

per head. The segments are contiguous runs of the sequence, in order.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul


class Inkling2VisionAttention(OpWrapper):
    """`q`, `k`, `v` `[S, H, D]` bf16 and the host `segment_lengths` (summing to S) ->
    `[S, H * D]` bf16; see the module docstring.

    Each segment runs through `torch.nn.functional.scaled_dot_product_attention` (fused, fp32
    softmax), one call per image."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one tile: a class token and 4 patches", spec=dict(segments=(5,))),
        Cell(why="a 1080p image: 5185 rows in one segment", spec=dict(segments=(5185,))),
        Cell(
            why="three images in one call: no attention across segments",
            spec=dict(segments=(61, 9, 145)),
        ),
    )

    note = """
    16 heads of 64 at the release; the op takes any head count and width SDPA takes. No mask
    inside a segment, no dropout.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        segment_lengths: Sequence[int],
    ) -> torch.Tensor:
        rows, heads, head_dim = q.shape
        out = torch.empty(rows, heads, head_dim, dtype=q.dtype, device=q.device)
        start = 0
        for n in segment_lengths:
            q_s, k_s, v_s = (x[start : start + n].transpose(0, 1)[None] for x in (q, k, v))
            out[start : start + n] = F.scaled_dot_product_attention(q_s, k_s, v_s)[0].transpose(
                0, 1
            )
            start += n
        return out.reshape(rows, heads * head_dim)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        segment_lengths: Sequence[int],
    ) -> torch.Tensor:
        """fp32 scores, softmax and weighted sum per segment and head; one bf16 rounding."""
        rows, heads, head_dim = q.shape
        out = []
        start = 0
        with true_fp32_matmul():
            for n in segment_lengths:
                q_s, k_s, v_s = (x[start : start + n].float().transpose(0, 1) for x in (q, k, v))
                probs = torch.softmax(q_s @ k_s.transpose(1, 2) / head_dim**0.5, dim=-1)
                out.append((probs @ v_s).transpose(0, 1))
                start += n
        return torch.cat(out).reshape(rows, heads * head_dim).to(torch.bfloat16)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        segment_lengths: Sequence[int],
    ) -> None:
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16, "q, k and v are bf16"
        assert q.dim() == 3 and q.shape == k.shape == v.shape, "q, k and v share [S, H, D]"
        assert all(n > 0 for n in segment_lengths), "every segment holds rows"
        assert sum(segment_lengths) == q.shape[0], "the segments cover the sequence"


inkling2_vision_attention = Inkling2VisionAttention()
