# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sparse layers' FP8 horizontal producer of the M3.1 context ModelCores (an FP8 main KV cache; dep2ctx: attention
DP, 64 query / 4 KV / 4 index heads per rank; tp2ctx: TP2, 32 / 2 / 2). The heads are arguments; the two
ModelCores' copies differed only in their cells; each cell names its ModelCore and its heads."""

from __future__ import annotations

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_qkv_insert import (
    M3QkvInsert,
)

__all__ = ["m31_ctx_fp8_qkv_insert"]


class M31CtxFp8QkvInsert(M3QkvInsert):
    """The family's horizontal producer (``minimax_m3_fp8_qkv_indexer_norm_rope_kv_insert``) on an FP8 main cache
    [pages, 2, kv, 128, 128] at the calling ModelCore's heads (dep2ctx: 64 query, 4 KV, 4 index heads per rank); the
    same
    arguments (``kv_scale`` and ``kv_quant_scale`` None), contract and reference as the family entry."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS_BY_TP: dict = {}
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep2ctx (attention DP): FP8 main cache, one decode token",
            spec=dict(heads=(64, 4, 4), m=1, cache="fp8"),
        ),
        Cell(
            why="dep2ctx (attention DP): FP8 main cache, 64 DSpark verifies of 8 rows",
            spec=dict(heads=(64, 4, 4), m=512, cache="fp8"),
        ),
        Cell(
            why="dep2ctx (attention DP): FP8 main cache, a prefill chunk",
            spec=dict(heads=(64, 4, 4), m=4096, cache="fp8"),
        ),
        Cell(
            why="tp2ctx (TP2): FP8 main cache, one decode token",
            spec=dict(heads=(32, 2, 2), m=1, cache="fp8"),
        ),
        Cell(
            why="tp2ctx (TP2): FP8 main cache, 64 DSpark verifies of 8 rows",
            spec=dict(heads=(32, 2, 2), m=512, cache="fp8"),
        ),
        Cell(
            why="tp2ctx (TP2): FP8 main cache, a prefill chunk of 8192 tokens",
            spec=dict(heads=(32, 2, 2), m=8192, cache="fp8"),
        ),
    )


m31_ctx_fp8_qkv_insert = M31CtxFp8QkvInsert()
