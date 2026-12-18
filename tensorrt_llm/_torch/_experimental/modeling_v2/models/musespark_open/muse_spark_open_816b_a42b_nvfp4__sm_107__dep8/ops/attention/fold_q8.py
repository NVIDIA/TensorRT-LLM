# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The query fold of the owned context FMHA: e4m3 queries that carry the log2-form softmax scale.

The engine's context preprocess writes the e4m3 queries ``e4m3(Q)`` and the scale words
``bmm1 = {s, c}`` with ``c = s * log2 e`` (s the softmax scale times the K dequantization scale).
``context_fuse_fmha`` reads queries already multiplied by ``c`` -- its scores are then base-2
exponents, and its softmax step is one f16x2 add -- so this op writes, from the same fused BF16
operand the preprocess read,

    q8[t, h, d] = e4m3(f32(qkv[t, h * 64 + d]) * c)     (f32 product, round to nearest even,
                                                          saturating to +-448)
    bmm1_fold   = {bmm1[0] / bmm1[1], 1}

for the call's ``tokens`` rows, reading ``c`` from the preprocess's device word (no host sync). The
multiply is done in f32: the preprocess's own query scale is a BF16 value, in which ``c`` would
round to 0.180664 (+0.18 % on every logit) and the product would be rounded twice.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Query columns of the fused operand (128 heads x 64).
QUERY_COLUMNS = 128 * 64
E4M3_MAX = 448.0


class FoldQ8(OpWrapper):
    """``q8[t] = e4m3_satfinite(f32(qkv[t, :8192]) * bmm1[1])`` for ``t < tokens`` and
    ``bmm1_fold = {bmm1[0] / bmm1[1], 1}``.

    ``qkv`` is the fused BF16 operand ``[>= tokens, >= 8192]`` (the query columns first, rows of
    16-byte-aligned stride); ``bmm1`` the preprocess's ``[2]`` fp32 word; ``q8`` e4m3 ``[>= tokens,
    128, 64]`` contiguous and ``bmm1_fold`` ``[2]`` fp32 are written in place; ``mma_k`` names the
    library build the kernel is taken from (both builds carry the same fold kernel). Returns
    ``q8``.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=why, spec=dict(tokens=tokens, width=width, scale=scale))
        for tokens, width, scale, why in (
            (1, 10240, 2.0, "one row of the fused operand"),
            (16, 10240, 2.0, "a 16-token chunk"),
            (1600, 10240, 2.0, "a 1,600-token chunk"),
            (8000, 10240, 2.0, "the workload's 8,000-token step"),
            (8192, 10240, 2.0, "the largest step"),
            (777, 10304, 2.0, "a row stride that is not the fused width"),
            (64, 10240, 3000.0, "values past the e4m3 range after the fold: saturated to 448"),
        )
    )

    note = """
    Bitwise to the reference (an f32 product, then round to nearest even with saturation) on
    every finite input; a NaN input stays NaN. The fold moves the query's rounding point from
    e4m3(Q) to e4m3(Q * c): the folded value is not the production e4m3 query times c.
    """

    def __call__(
        self,
        qkv: torch.Tensor,
        tokens: int,
        bmm1: torch.Tensor,
        q8: torch.Tensor,
        bmm1_fold: torch.Tensor,
        mma_k: int,
    ) -> torch.Tensor:
        from ._fuse_fmha.library import library

        loaded = library(mma_k)
        rc = loaded.lib.dep8_fuse_fold_q(
            qkv.data_ptr(),
            int(qkv.stride(0)),
            q8.data_ptr(),
            int(tokens),
            bmm1.data_ptr(),
            bmm1_fold.data_ptr(),
            torch.cuda.current_stream(qkv.device).cuda_stream,
        )
        if rc:
            raise RuntimeError(f"fold_q8: launch failed ({rc}): {loaded.error()}")
        return q8

    def reference(
        self,
        qkv: torch.Tensor,
        tokens: int,
        bmm1: torch.Tensor,
        q8: torch.Tensor,
        bmm1_fold: torch.Tensor,
        mma_k: int,
    ) -> tuple:
        """``(q8 [tokens, 128, 64] e4m3, bmm1_fold [2] fp32)`` computed with torch: the f32 product,
        clamped to +-448, cast to e4m3 (round to nearest even). ``q8``, ``bmm1_fold`` and ``mma_k``
        are ignored."""
        words = bmm1.reshape(-1)[:2].float()
        folded = qkv[:tokens, :QUERY_COLUMNS].float() * words[1]
        folded = folded.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        fold_words = torch.stack([words[0] / words[1], torch.ones_like(words[1])])
        return folded.reshape(tokens, 128, 64), fold_words

    def is_valid(
        self,
        qkv: torch.Tensor,
        tokens: int,
        bmm1: torch.Tensor,
        q8: torch.Tensor,
        bmm1_fold: torch.Tensor,
        mma_k: int,
    ) -> None:
        """Inputs the kernel takes and answers wrongly: a BF16 operand with fewer rows or query
        columns than asked, a row stride that is not a multiple of 8 elements (the kernel reads 16
        bytes at a time) or an unaligned base; a ``q8`` that is not contiguous e4m3 with room for
        the rows; scale words that are not fp32 ``[2]``; an MMA K other than 32 or 64."""
        if mma_k not in (32, 64):
            raise ValueError(f"fold_q8: MMA K {mma_k}, not 32 or 64")
        if qkv.dtype != torch.bfloat16 or qkv.dim() != 2 or qkv.stride(1) != 1:
            raise ValueError("fold_q8: qkv must be BF16 [rows, columns] with contiguous columns")
        if qkv.shape[0] < tokens or qkv.shape[1] < QUERY_COLUMNS or tokens < 0:
            raise ValueError(
                f"fold_q8: qkv {tuple(qkv.shape)} holds fewer than {tokens} rows of 8,192 query columns"
            )
        if qkv.stride(0) % 8 or qkv.data_ptr() % 16:
            raise ValueError("fold_q8: qkv rows must start on 16-byte boundaries")
        if (
            q8.dtype != torch.float8_e4m3fn
            or not q8.is_contiguous()
            or q8.numel() < tokens * QUERY_COLUMNS
        ):
            raise ValueError("fold_q8: q8 must be contiguous e4m3 with room for the rows")
        for name, word in (("bmm1", bmm1), ("bmm1_fold", bmm1_fold)):
            if word.dtype != torch.float32 or word.numel() < 2:
                raise ValueError(f"fold_q8: {name} must be fp32 [2]")


fold_q8 = FoldQ8()
