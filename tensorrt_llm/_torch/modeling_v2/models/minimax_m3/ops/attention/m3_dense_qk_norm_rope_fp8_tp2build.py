# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dense layers' per-head RMSNorm + partial NeoX RoPE of the packed [Q | K | V] into FP8, optionally also storing
the live tokens' K / V into the paged FP8 cache, on the TP2 build of the kernel
(``mv2_minimax_m3::minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8[_kv]``, ``minimaxM3Sm107Tp2DenseQkNormRopeFp8Op.cpp``),
which
takes the head counts as arguments. Called by the M3 sm_107 TP2 (32 Q / 2 KV heads per rank) and TP8 (8 / 1) and the
M3.1 TP8 (8 / 1) ModelCores; their copies differed only in their cells, each cell names its ModelCore."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_dense_qk_norm_rope_fp8 import (
    M3DenseQkNormRopeFp8,
)


class M3DenseQkNormRopeFp8Tp2Build(M3DenseQkNormRopeFp8):
    """The family entry's contract (``M3DenseQkNormRopeFp8``: Q and K normed and roped in fp32, rounded to BF16 and
    then to E4M3, V cast; with ``kv_buffers`` the live tokens' K / V also stored into the pool and every row's Q into
    ``q_compact``) on the TP2 build of the kernel, which each calling ModelCore runs at its per-rank heads."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M3 sm_107 TP2: one decode token on an FP8 cache, TP2 heads (32 q, 2 kv)",
            spec=dict(m=1, q=32, kv=2),
        ),
        Cell(
            why=(
                "M3 sm_107 TP2: one request verifying 1 + 3 rows on a full-context decode step: K / V stored, Q "
                "compacted"
            ),
            spec=dict(m=4, q=32, kv=2, kv_write=True),
        ),
        Cell(
            why="M3 sm_107 TP2: eight requests verifying 1 + 3 rows (the decode layer's widest step), K / V stored",
            spec=dict(m=32, q=32, kv=2, kv_write=True),
        ),
        Cell(why="M3 sm_107 TP2: a prefill chunk on an FP8 cache", spec=dict(m=2048, q=32, kv=2)),
        Cell(
            why="M3 sm_107 TP8: one decode token on an FP8 cache, TP8 heads (8 q, 1 kv)",
            spec=dict(m=1, q=8, kv=1),
        ),
        Cell(
            why=(
                "M3 sm_107 TP8: one request verifying 1 + 3 rows on a full-context decode step: K / V stored, Q "
                "compacted"
            ),
            spec=dict(m=4, q=8, kv=1, kv_write=True),
        ),
        Cell(
            why="M3 sm_107 TP8: two requests verifying 1 + 3 rows (the decode layer's widest step), K / V stored",
            spec=dict(m=8, q=8, kv=1, kv_write=True),
        ),
        Cell(why="M3 sm_107 TP8: a prefill chunk on an FP8 cache", spec=dict(m=2048, q=8, kv=1)),
        Cell(
            why="M3.1 TP8: one decode token on the dense layers' FP8 pool, TP8 heads (8 q, 1 kv)",
            spec=dict(m=1, q=8, kv=1),
        ),
        Cell(
            why="M3.1 TP8: one request decoding one row on a full-context decode step: K / V stored, Q compacted",
            spec=dict(m=1, q=8, kv=1, kv_write=True),
        ),
        Cell(
            why="M3.1 TP8: two requests verifying 1 + 3 rows on a full-context decode step: K / V stored, Q compacted",
            spec=dict(m=8, q=8, kv=1, kv_write=True),
        ),
        Cell(
            why="M3.1 TP8: eight DSpark verifies (64 rows, the decode step bound) on the MSA path",
            spec=dict(m=64, q=8, kv=1),
        ),
        Cell(why="M3.1 TP8: a prefill chunk on an FP8 cache", spec=dict(m=2048, q=8, kv=1)),
    )

    def __call__(
        self,
        qkv: torch.Tensor,
        num_heads_q: int,
        num_heads_k: int,
        num_heads_v: int,
        rotary_dim: int,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        base: float,
        is_neox: bool,
        position_ids: torch.Tensor,
        use_gemma: bool,
        kv_buffers: Optional[torch.Tensor] = None,
        out_cache_loc: Optional[torch.Tensor] = None,
        num_live_tokens: int = 0,
        q_compact: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        args = (
            qkv,
            num_heads_q,
            num_heads_k,
            num_heads_v,
            rotary_dim,
            eps,
            q_weight,
            k_weight,
            base,
            is_neox,
            position_ids,
            use_gemma,
        )
        if kv_buffers is not None:
            return family_ops().minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8_kv(
                *args, kv_buffers, out_cache_loc, num_live_tokens, q_compact
            )
        return family_ops().minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8(*args)


m3_dense_qk_norm_rope_fp8_tp2build = M3DenseQkNormRopeFp8Tp2Build()
