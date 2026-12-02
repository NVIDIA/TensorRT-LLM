# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode-step embedding gather and the first layer's input RMSNorm in one CuTe DSL launch, into caller buffers."""

from __future__ import annotations

from typing import Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.embedding.decode_embedding import (
    embedding_firstnorm_reference as _embedding_reference,
)

from ....ops.embedding_firstnorm.op_sm107 import DecodeEmbedding, m3_embed_norm

__all__ = ["DecodeEmbedding", "MAX_ROWS", "m3_embedding_firstnorm"]

VOCAB = 200064  # MiniMax-M3's vocabulary; the decode table is the full (replicated) embedding
# The row cap this target passes to the family host op (ops/embedding_firstnorm/op_sm107, default 8): the decode
# layer's 1..8 rows and the batch-4 / batch-8 plans' 9..32 (one CTA per row).
MAX_ROWS = 32  # capacity: fixed: the kernel's built rows (decode steps)


class M3EmbeddingFirstnorm(OpWrapper):
    """Write ``table[ids]`` into ``raw`` (bf16 [M, 6144], a zero row for an id outside ``[0, V)``) and
    ``raw * rsqrt(mean(raw^2) + eps) * weight`` into ``out``; returns ``(out, raw)`` -- the first layer's normed input
    and its residual. ``ids`` int32 or int64 [M], M = 1..16; ``table`` bf16 [V, 6144] contiguous; ``weight`` bf16
    [6144]. The first call per (M, id dtype, table shape, PDL) compiles (``DecodeEmbedding`` does it at build)."""

    ARCHS = frozenset({Arch.SM_107})

    # The target builds every (rows 1..16, id dtype) owner; the kernel is one CTA per row, so the rows differ only in
    # grid size: the ends of the range and both id dtypes.
    CELLS: tuple[Cell, ...] = (
        Cell(why="one request, int32 ids", spec=dict(rows=1, id_dtype=torch.int32)),
        Cell(why="eight requests, int32 ids", spec=dict(rows=8, id_dtype=torch.int32)),
        Cell(why="one request, int64 ids", spec=dict(rows=1, id_dtype=torch.int64)),
        Cell(
            why="six rows (one request verifying a draft), int64 ids",
            spec=dict(rows=6, id_dtype=torch.int64),
        ),
        # Every other row count the decode dispatch takes (modeling's EMBED_FIRSTNORM), both id dtypes.
        *(
            Cell(
                why=f"{rows} rows: a decode row count between the ones above",
                spec=dict(rows=rows, id_dtype=torch.int32 if rows % 2 else torch.int64),
            )
            for rows in (2, 3, 4, 5, 7)
        ),
        # B5, the batch-4 decode steps (modeling's EMBED_FIRSTNORM past 8 rows): every row count 9..16, both id dtypes.
        *(
            Cell(
                why=f"{rows} rows (batch-4 decode step)",
                spec=dict(rows=rows, id_dtype=torch.int32 if rows % 2 else torch.int64),
            )
            for rows in range(9, 17)
        ),
    )

    note = """
    The gathered rows are exact. The norm is flashinfer's RMSNorm arithmetic in its reduction order with a fast
    rsqrt, where `reference` sums in fp64 and takes torch's rsqrt: within the band the test derives, not bit for bit.
    SM107 against the stock embedding + RMSNorm module (flashinfer's kernel, 768 threads): the gathered rows are
    bitwise equal; the normed rows differ in one bf16 ulp on ~5e-6 of the elements (~1.6% of rows, 1-2 elements each:
    the fp32 sum-of-squares tree differs, so the rsqrt input can differ in its last bits).
    An id outside [0, V) gives a zero row and a zero norm (torch's embedding would raise). No accepted input is known
    to compute wrongly: the host side rejects any other dtype, shape or a strided buffer.
    """

    def __call__(
        self,
        ids: torch.Tensor,
        table: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        raw: torch.Tensor,
        out: torch.Tensor,
        use_pdl: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return m3_embed_norm(ids, table, weight, eps, raw, out, use_pdl, MAX_ROWS)

    def is_valid(
        self,
        ids: torch.Tensor,
        table: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        raw: torch.Tensor,
        out: torch.Tensor,
        use_pdl: bool = True,
    ) -> None:
        """The kernel is compiled with ``assumed_align=16`` and moves 128-bit vectors, and the compile carries no
        alignment check: a table, weight or output that does not start on a 16-byte boundary is read or written
        misaligned (a fault or wrong rows)."""
        for name, t in (("table", table), ("weight", weight), ("raw", raw), ("out", out)):
            assert t.data_ptr() % 16 == 0, (
                f"{name} must start on a 16-byte boundary (the kernel assumes it)"
            )

    def reference(
        self,
        ids: torch.Tensor,
        table: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        raw: torch.Tensor,
        out: torch.Tensor,
        use_pdl: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """New tensors (``raw`` / ``out`` are not written); `use_pdl` is ignored."""
        return _embedding_reference(ids, table, weight, eps)


m3_embedding_firstnorm = M3EmbeddingFirstnorm()
