# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The per-head Gemma RMSNorm + partial NeoX RoPE into a fresh FP8 copy, at the heads of the M3.1 context ModelCores
(dep2ctx: attention DP, 64 query / 4 KV / 4 index heads per rank; tp2ctx: TP2, 32 / 2 / 2). The two ModelCores'
copies differed only in their cells; each cell names its ModelCore."""

from __future__ import annotations

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_qk_norm_rope_fp8 import (
    M3QkNormRopeFp8,
)

__all__ = ["m31_ctx_qk_norm_rope_fp8"]


class M31CtxQkNormRopeFp8(M3QkNormRopeFp8):
    """The family's ``fused_qk_norm_rope_to_fp8`` entry (out of place, FP8 E4M3) at each M3.1 context ModelCore's
    heads (dep2ctx's shown): the main
    branch's [Q | K | V] of 64 query and 4 KV heads on an FP8 MSA main cache, and the index branch's [index-Q |
    index-K] (4 index heads, one index-K head, no V) inside a compiled trace on the MSA FP8 indexer. Same arguments,
    contract and reference as the family entry."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS_BY_TP: dict = {}
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep2ctx (attention DP): main branch on an FP8 cache, one decode token",
            spec=dict(m=1, q=64, k=4, v=4),
        ),
        Cell(
            why="dep2ctx (attention DP): main branch on an FP8 cache, 64 DSpark verifies of 8 rows",
            spec=dict(m=512, q=64, k=4, v=4),
        ),
        Cell(
            why="dep2ctx (attention DP): main branch on an FP8 cache, a prefill chunk",
            spec=dict(m=4096, q=64, k=4, v=4),
        ),
        Cell(
            why="dep2ctx (attention DP): index branch in a compiled trace, a prefill chunk",
            spec=dict(m=4096, q=4, k=1, v=0),
        ),
        Cell(
            why="tp2ctx (TP2): main branch on an FP8 cache, one decode token",
            spec=dict(m=1, q=32, k=2, v=2),
        ),
        Cell(
            why="tp2ctx (TP2): main branch on an FP8 cache, 64 DSpark verifies of 8 rows",
            spec=dict(m=512, q=32, k=2, v=2),
        ),
        Cell(
            why="tp2ctx (TP2): main branch on an FP8 cache, a prefill chunk",
            spec=dict(m=8192, q=32, k=2, v=2),
        ),
        Cell(
            why="tp2ctx (TP2): index branch in a compiled trace, a prefill chunk",
            spec=dict(m=8192, q=2, k=1, v=0),
        ),
    )


m31_ctx_qk_norm_rope_fp8 = M31CtxQkNormRopeFp8()
