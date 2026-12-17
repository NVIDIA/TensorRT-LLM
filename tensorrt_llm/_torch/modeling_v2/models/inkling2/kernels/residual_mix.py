# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel of Inkling 2's block attention residual: one program per token computes every
query's mix of the normalized blocks and partial block, and its RMSNorm.

Per token, with `b_s` the `S` completed blocks (normalized by the caller), `p` the partial block
and `q_j` the `Q` queries, all fp32:

    n_p      = p / rms(p)                                   (eps 1e-6)
    z_j,s    = q_j . b_s / sqrt(H),   z_j,p = q_j . n_p / sqrt(H)
    P_j      = softmax over the S + 1 sources of z_j
    m_j      = sum_s P_j,s b_s + P_j,p n_p
    out_j    = w_j * m_j / rms(m_j)                         (eps), rounded once to bf16

The sources are one tile, `[SOURCES, BLOCK_H]` per chunk of the width, with the raw partial block
in row `S`. Three passes over the width: the sources' dot products with the queries and `p`'s
square sum; each mix's square sum; each mix, normalized and written. Every product is an fp32
FMA of the elements a dot or a mix uses: no tile is padded into a matrix product. A token's
sources are read from memory once; the later passes find them in L2.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

#: The unweighted normalization of the partial block (the reference's `BLOCK_EPS`).
BLOCK_EPS = 1e-6
#: Queries a mix takes: one per input of a layer (3 for a global layer's q, k and v).
MAX_QUERIES = 4
#: Width of a chunk.
BLOCK_H = 256


@triton.jit
def _sources(BLOCK_ROWS, PARTIAL_ROW, h, hmask, is_block, is_partial):
    """The chunk `h` of every source, `[SOURCES, BLOCK_H]` fp32, and of the raw partial block."""
    tile = tl.load(BLOCK_ROWS + h[None, :], mask=is_block[:, None] & hmask[None, :], other=0.0)
    p = tl.load(PARTIAL_ROW + h, mask=hmask, other=0.0).to(tl.float32)
    return tl.where(is_partial[:, None], p[None, :], tile), p


@triton.jit
def _residual_mix_kernel(
    BLOCKS,
    PARTIAL,
    QUERIES,
    WEIGHTS,
    OUT,
    num_tokens,
    hidden,
    stride_block,
    eps,
    inv_sqrt_hidden,
    NUM_BLOCKS: tl.constexpr,
    NUM_QUERIES: tl.constexpr,
    SOURCES: tl.constexpr,
    QUERY_LANES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    src = tl.arange(0, SOURCES)
    lane = tl.arange(0, QUERY_LANES)
    is_block = src < NUM_BLOCKS
    is_partial = src == NUM_BLOCKS
    is_source = src <= NUM_BLOCKS
    offs = tl.arange(0, BLOCK)
    block_rows = BLOCKS + src.to(tl.int64)[:, None] * stride_block + t * hidden
    partial_row = PARTIAL + t * hidden

    # Pass 1: the sources' dot products with the queries, and the partial block's square sum.
    qdot = tl.zeros([SOURCES, QUERY_LANES], dtype=tl.float32)
    psq = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        h = start + offs
        hmask = h < hidden
        tile, p = _sources(block_rows, partial_row, h, hmask, is_block, is_partial)
        psq += p * p
        for j in tl.static_range(NUM_QUERIES):
            q = tl.load(QUERIES + j * hidden + h, mask=hmask, other=0.0)
            dots = tl.sum(tile * q[None, :], axis=1)
            qdot += tl.where(lane[None, :] == j, dots[:, None], 0.0)

    # The partial block's normalization, and each query's softmax over the sources.
    inv_p = 1.0 / tl.sqrt(tl.sum(psq) / hidden + 1e-6)
    scale = tl.where(is_partial, inv_p, 1.0)
    z = qdot * (scale * inv_sqrt_hidden)[:, None]
    z = tl.where(is_source[:, None], z, float("-inf"))
    e = tl.exp(z - tl.max(z, axis=0)[None, :])
    e = tl.where(is_source[:, None], e, 0.0)
    # The mix's weights on the raw tile rows.
    coef = e / tl.sum(e, axis=0)[None, :] * scale[:, None]

    # Pass 2: each mix's square sum.
    square = tl.zeros([QUERY_LANES], dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        h = start + offs
        hmask = h < hidden
        tile, _ = _sources(block_rows, partial_row, h, hmask, is_block, is_partial)
        for j in tl.static_range(NUM_QUERIES):
            c = tl.sum(tl.where(lane[None, :] == j, coef, 0.0), axis=1)
            mix = tl.sum(tile * c[:, None], axis=0)
            square += tl.where(lane == j, tl.sum(mix * mix), 0.0)
    rnorm = 1.0 / tl.sqrt(square / hidden + eps)

    # Pass 3: each mix, normalized and weighted, rounded once.
    for start in range(0, hidden, BLOCK):
        h = start + offs
        hmask = h < hidden
        tile, _ = _sources(block_rows, partial_row, h, hmask, is_block, is_partial)
        for j in tl.static_range(NUM_QUERIES):
            c = tl.sum(tl.where(lane[None, :] == j, coef, 0.0), axis=1)
            mix = tl.sum(tile * c[:, None], axis=0)
            r = tl.sum(tl.where(lane == j, rnorm, 0.0))
            w = tl.load(WEIGHTS + j * hidden + h, mask=hmask, other=0.0).to(tl.float32)
            tl.store(
                OUT + (j * num_tokens + t) * hidden + h,
                (w * (mix * r)).to(tl.bfloat16),
                mask=hmask,
            )


def residual_mix(
    blocks: torch.Tensor,
    partial: torch.Tensor,
    queries: torch.Tensor,
    weights: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """`blocks` `[S, T, H]` fp32 (normalized), `partial` `[T, H]` bf16 or fp32, `queries` `[Q, H]`
    fp32, `weights` `[Q, H]` (each query's norm weight), all with contiguous rows of `H` ->
    `[Q, T, H]` bf16."""
    num_blocks, num_tokens, hidden = blocks.shape
    num_queries = queries.shape[0]
    assert num_queries <= MAX_QUERIES, num_queries
    out = torch.empty(num_queries, num_tokens, hidden, dtype=torch.bfloat16, device=partial.device)
    if num_tokens == 0:
        return out
    _residual_mix_kernel[(num_tokens,)](
        blocks,
        partial,
        queries,
        weights,
        out,
        num_tokens,
        hidden,
        blocks.stride(0) if num_blocks else 0,
        eps,
        1.0 / math.sqrt(hidden),
        NUM_BLOCKS=num_blocks,
        NUM_QUERIES=num_queries,
        SOURCES=triton.next_power_of_2(num_blocks + 1),
        QUERY_LANES=MAX_QUERIES,
        BLOCK=BLOCK_H,
        num_warps=4,
    )
    return out
