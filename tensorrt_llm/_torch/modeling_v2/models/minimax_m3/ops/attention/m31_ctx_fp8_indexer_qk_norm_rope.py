# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MSA FP8 indexer's index-Q / index-K norm + RoPE with the index-K cache insert, at the heads of the M3.1 context
ModelCores (dep2ctx: attention DP, 4 index heads per rank; tp2ctx: TP2, 2 index heads per rank). The two ModelCores'
copies differed only in their cells; each cell names its ModelCore."""

from __future__ import annotations

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_fp8_indexer_qk_norm_rope import (
    M3Fp8IndexerQkNormRope,
)

__all__ = ["m31_ctx_fp8_indexer_qk_norm_rope"]


class M31CtxFp8IndexerQkNormRope(M3Fp8IndexerQkNormRope):
    """The family's ``minimax_m3_fp8_indexer_qk_norm_rope`` entry at the M3.1 context ModelCores' index heads per
    rank: the
    unfused projection's index branch on the MSA FP8 indexer (index-Q returned in FP8, index-K written into the FP8
    index cache at ``out_cache_loc``). Same arguments, contract and reference as the family entry."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS_BY_TP: dict = {}
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep2ctx (attention DP): one decode token, four index heads",
            spec=dict(m=1, heads=4),
        ),
        Cell(why="dep2ctx (attention DP): 64 DSpark verifies of 8 rows", spec=dict(m=512, heads=4)),
        Cell(why="dep2ctx (attention DP): a prefill chunk", spec=dict(m=4096, heads=4)),
        Cell(why="tp2ctx (TP2): one decode token, two index heads", spec=dict(m=1, heads=2)),
        Cell(why="tp2ctx (TP2): 64 DSpark verifies of 8 rows", spec=dict(m=512, heads=2)),
        Cell(why="tp2ctx (TP2): a prefill chunk of 8192 tokens", spec=dict(m=8192, heads=2)),
    )


m31_ctx_fp8_indexer_qk_norm_rope = M31CtxFp8IndexerQkNormRope()
