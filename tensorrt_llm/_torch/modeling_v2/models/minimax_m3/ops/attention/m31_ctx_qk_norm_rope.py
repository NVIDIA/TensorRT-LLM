# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The per-head Gemma RMSNorm + partial NeoX RoPE in place on bf16 rows, at the heads of the M3.1 context ModelCores
(dep2ctx: attention DP, 64 query / 4 KV / 4 index heads per rank; tp2ctx: TP2, 32 / 2 / 2) for the unfused
projection's main and index branches. The two ModelCores' copies differed only in their cells; each cell names its
ModelCore."""

from __future__ import annotations

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm._torch.modeling_v2.catalog.attention.fused_qk_norm_rope import FusedQkNormRope

__all__ = ["M3_ROPE", "m31_ctx_qk_norm_rope"]

#: MiniMax-M3.1-Flash's norm + RoPE arguments: head dim 128, the first 64 dims rotated (NeoX pairing), theta 1e7, no
#: YaRN, the Gemma ``(1 + w)`` norm.
M3_ROPE = dict(
    head_dim=128,
    rotary_dim=64,
    base=1e7,
    is_neox=True,
    is_qk_norm=True,
    use_gemma=True,
    factor=1.0,
    low=0.0,
    high=0.0,
    attention_factor=1.0,
)


class M31CtxQkNormRope(FusedQkNormRope):
    """The catalog's ``fused_qk_norm_rope`` (in place on ``qkv``, returned) at each M3.1 context ModelCore's heads
    (dep2ctx's shown): the main branch's
    [Q | K | V] of 64 query and 4 KV heads, and the index branch's [index-Q | index-K] of 4 index heads and one
    index-K head (no V). Same arguments, contract and reference as the catalog entry.

    Reached on the sparse layers when the five-way projection is off (``fuse_qkv_index_projection=False``): the main
    branch on an NVFP4 main cache, the index branch when the indexer is not the MSA FP8 one; and on dense layers (none
    in the MiniMax-M3.1-Flash checkpoint).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep2ctx (attention DP): main branch, one decode token",
            spec=dict(tokens=1, num_heads_q=64, num_heads_k=4, num_heads_v=4, **M3_ROPE),
        ),
        Cell(
            why="dep2ctx (attention DP): main branch, 64 DSpark verifies of 8 rows",
            spec=dict(tokens=512, num_heads_q=64, num_heads_k=4, num_heads_v=4, **M3_ROPE),
        ),
        Cell(
            why="dep2ctx (attention DP): main branch, a prefill chunk",
            spec=dict(tokens=4096, num_heads_q=64, num_heads_k=4, num_heads_v=4, **M3_ROPE),
        ),
        Cell(
            why="dep2ctx (attention DP): index branch (4 index-Q heads, one index-K head), a prefill chunk",
            spec=dict(tokens=4096, num_heads_q=4, num_heads_k=1, num_heads_v=0, **M3_ROPE),
        ),
        Cell(
            why="tp2ctx (TP2): main branch, one decode token",
            spec=dict(tokens=1, num_heads_q=32, num_heads_k=2, num_heads_v=2, **M3_ROPE),
        ),
        Cell(
            why="tp2ctx (TP2): main branch, 64 DSpark verifies of 8 rows",
            spec=dict(tokens=512, num_heads_q=32, num_heads_k=2, num_heads_v=2, **M3_ROPE),
        ),
        Cell(
            why="tp2ctx (TP2): main branch, a prefill chunk",
            spec=dict(tokens=8192, num_heads_q=32, num_heads_k=2, num_heads_v=2, **M3_ROPE),
        ),
        Cell(
            why="tp2ctx (TP2): index branch (2 index-Q heads, one index-K head), a prefill chunk",
            spec=dict(tokens=8192, num_heads_q=2, num_heads_k=1, num_heads_v=0, **M3_ROPE),
        ),
    )


m31_ctx_qk_norm_rope = M31CtxQkNormRope()
