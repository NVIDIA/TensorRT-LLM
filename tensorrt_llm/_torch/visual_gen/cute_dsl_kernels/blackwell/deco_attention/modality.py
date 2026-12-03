# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Per-modality Q and K Gram matrices for tagged DeCo self-attention."""

import torch
import triton
import triton.language as tl

from .constants import HEAD_DIM
from .inputs import _MIN_PRIORITIES, _NOT_DRAWN, _priorities

NON_VISUAL_WEIGHT = 0.3


def _ordered_rows(
    tags: torch.Tensor, tokens: torch.Tensor | None, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack all valid text/audio in sequence order, then valid visuals in the tagged sampler's order."""
    seq_len = tags.numel()
    capacity = max(_MIN_PRIORITIES, 1 << (seq_len - 1).bit_length())
    priority, ready = _priorities(device, capacity)
    if ready is not None and not torch.cuda.is_current_stream_capturing():
        torch.cuda.current_stream(device).wait_event(ready)
    tags = tags.to(device).reshape(1, seq_len)
    keys = torch.where(tags == 0, priority[:seq_len], _NOT_DRAWN).masked_fill(tags > 0, -1)
    if tokens is not None:
        keys = torch.where(tokens.to(device), keys, _NOT_DRAWN)
    # A stable sort keeps all keys of -1 (text/audio) in sequence order. The unused suffix
    # has key _NOT_DRAWN. Counts and the row order are recomputed when a CUDA graph replays.
    rows = torch.argsort(keys, dim=-1, stable=True)
    non_visual = (keys < 0).sum(-1, dtype=torch.int32)
    valid = (keys < _NOT_DRAWN).sum(-1, dtype=torch.int32)
    return rows, non_visual, valid


@triton.jit
def _sum_outer_products(
    x,
    rows,
    count,
    left_channels,
    right_channels,
    stride_s: tl.constexpr,
    stride_d: tl.constexpr,
    tile: tl.constexpr,
    block_rows: tl.constexpr,
):
    gram = tl.full((tile, tile), 0, tl.float32)
    for block in range(tl.cdiv(count, block_rows)):
        slot = block * block_rows + tl.arange(0, block_rows)
        token = tl.load(rows + slot, mask=slot < count, other=0).to(tl.int64)
        row = x + token[:, None] * stride_s
        left = tl.load(row + left_channels[None, :] * stride_d, mask=slot[:, None] < count, other=0)
        right = tl.load(
            row + right_channels[None, :] * stride_d, mask=slot[:, None] < count, other=0
        )
        gram = tl.dot(tl.trans(left), right, gram)
    return gram


@triton.jit
def _modality_gram_kernel(
    x,
    row_indices,
    non_visual_counts,
    valid_counts,
    out,
    budget,
    seq_len: tl.constexpr,
    heads: tl.constexpr,
    head_dim: tl.constexpr,
    stride_b: tl.constexpr,
    stride_s: tl.constexpr,
    stride_h: tl.constexpr,
    stride_d: tl.constexpr,
    per_sample: tl.constexpr,
    non_visual_weight: tl.constexpr,
    tile: tl.constexpr,
    block_rows: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    batch, head = bh // heads, bh % heads
    sample = batch if per_sample else 0
    non_visual_count = tl.load(non_visual_counts + sample)
    visual_count = tl.minimum(tl.load(valid_counts + sample) - non_visual_count, budget)
    rows = row_indices + sample * seq_len
    x += batch * stride_b + head * stride_h
    block = tl.program_id(1)
    left = (block // (head_dim // tile)) * tile + tl.arange(0, tile)
    right = (block % (head_dim // tile)) * tile + tl.arange(0, tile)
    visual = _sum_outer_products(
        x, rows + non_visual_count, visual_count, left, right, stride_s, stride_d, tile, block_rows
    )
    other = _sum_outer_products(
        x, rows, non_visual_count, left, right, stride_s, stride_d, tile, block_rows
    )
    # Each present group contributes its mean. A single group receives the entire weight.
    visual_scale = tl.where(non_visual_count > 0, 1.0 - non_visual_weight, 1.0)
    other_scale = tl.where(visual_count > 0, non_visual_weight, 1.0)
    gram = visual * (visual_scale / tl.maximum(visual_count, 1))
    gram += other * (other_scale / tl.maximum(non_visual_count, 1))
    tl.store(out + bh * head_dim * head_dim + left[:, None] * head_dim + right[None, :], gram)


def modality_grams(
    q: torch.Tensor,
    k: torch.Tensor,
    token_tags: torch.Tensor,
    tokens: torch.Tensor | None,
    *,
    q_rows: int,
    k_rows: int,
) -> torch.Tensor:
    """Return raw FP32 Q and K Grams in input coordinates, contiguous [2,B,H,128,128].

    For each operand and sample, take up to its row budget of valid visual tokens (tag 0)
    and every valid text/audio token (positive tags). Their mean outer products have weights
    0.7 and 0.3. A sole group has weight 1 and an empty sample yields zero. Negative tags
    and false padding-mask entries are excluded. Q and K share the visual sampling order.
    """
    if q.ndim != 4 or q.shape[-1] != HEAD_DIM or q.shape != k.shape:
        raise ValueError(f"q and k must both have shape [B,S,H,{HEAD_DIM}]")
    if not q.is_cuda or k.device != q.device or q.dtype != torch.bfloat16 or k.dtype != q.dtype:
        raise ValueError("q and k must be bfloat16 tensors on the same CUDA device")
    batch, seq_len, heads, dim = q.shape
    if token_tags.numel() != seq_len:
        raise ValueError(f"token_tags must hold {seq_len} tags, got {tuple(token_tags.shape)}")
    if tokens is not None and (tokens.dtype != torch.bool or tokens.shape != (batch, seq_len)):
        raise ValueError(f"tokens must be a bool tensor of shape {(batch, seq_len)}")
    if any(type(budget) is not int or budget < 0 for budget in (q_rows, k_rows)):
        raise ValueError("q_rows and k_rows must be nonnegative integer visual row budgets")
    shape = (2, batch, heads, dim, dim)
    if not q.numel():
        return torch.zeros(shape, dtype=torch.float32, device=q.device)

    with torch.cuda.device(q.device):
        rows, non_visual, valid = _ordered_rows(token_tags, tokens, q.device)
        out = torch.empty(shape, dtype=torch.float32, device=q.device)
        tile = 64
        grid = (batch * heads, (dim // tile) ** 2)
        for x, budget, gram in ((q, q_rows, out[0]), (k, k_rows, out[1])):
            _modality_gram_kernel[grid](
                x,
                rows,
                non_visual,
                valid,
                gram,
                min(budget, seq_len),
                seq_len,
                heads,
                dim,
                *x.stride(),
                tokens is not None,
                NON_VISUAL_WEIGHT,
                tile,
                32,
            )
        return out
