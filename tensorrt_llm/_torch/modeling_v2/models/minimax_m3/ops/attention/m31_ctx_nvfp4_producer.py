# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sparse layers' NVFP4 horizontal producer of the M3.1 context ModelCores (dep2ctx: attention DP, 64 query /
4 KV / 4 index heads per rank; tp2ctx: TP2, 32 / 2 / 2), with its kernel choice by rows. The heads are arguments;
the two ModelCores' copies differed only in their names; each cell names its ModelCore and its heads."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m31_qkv_insert import (
    M3QkvInsert,
)

__all__ = ["ROWS_MIN_TOKENS", "m31_ctx_nvfp4_producer"]

#: DEP2CTX_QKV_ROWS (#20629 L2): from this many tokens the rows kernel runs (one warp per head slot and 4 consecutive
#: tokens, the norm weight loaded once per warp), bitwise the per-token producer's outputs.
ROWS_MIN_TOKENS = 1024


def _producers():
    """(the per-token producer, the producer from ``ROWS_MIN_TOKENS`` tokens): the rows kernel when the family build
    has it, else the per-token one for every row count. Decided once, at import."""
    per_token = torch.ops.trtllm.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert
    rows = getattr(family_ops(), "minimax_m31_nvfp4_qkv_indexer_producer_rows", None)
    return per_token, per_token if rows is None else rows


_PER_TOKEN, _ROWS = _producers()


class M31CtxNvfp4Producer(M3QkvInsert):
    """The NVFP4 QKV + indexer producer of a sparse layer at the calling ModelCore's heads (dep2ctx: 64 query, 4 KV, 4
    index
    heads; packed rows of 77 x 128): the packed ``[Q | K | V | index-Q | index-K]`` bf16 rows get the per-head Gemma
    RMSNorm and the partial NeoX RoPE, K / V go to the NVFP4 main cache (packed E2M1 data [pages, 2, kv, 128, 64]
    uint8, E4M3 scales [pages, 2, kv, 128, 8] against ``kv_quant_scale``) at ``out_cache_loc``, index-K to the FP8
    index cache; returns (Q, index-Q) in FP8 E4M3 [M, heads, 128].

    Kernel by rows: from ``ROWS_MIN_TOKENS`` tokens the family's rows kernel
    (``minimax_m31_nvfp4_qkv_indexer_producer_rows``), below it (and on a build without the rows kernel) the per-token
    ``minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert``; both write the same bytes. The arguments are the family
    entry's with ``kv_scale`` required (the FP8 main cache is ``m31_ctx_fp8_qkv_insert``).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS_BY_TP: dict = {}
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep2ctx (attention DP): one decode token (the per-token kernel)",
            spec=dict(heads=(64, 4, 4), m=1, cache="nvfp4"),
        ),
        Cell(
            why="dep2ctx (attention DP): 64 DSpark verifies of 8 rows: the widest decode step (per-token kernel)",
            spec=dict(heads=(64, 4, 4), m=512, cache="nvfp4"),
        ),
        Cell(
            why="dep2ctx (attention DP): the per-token kernel's last row count",
            spec=dict(heads=(64, 4, 4), m=1023, cache="nvfp4"),
        ),
        Cell(
            why="dep2ctx (attention DP): the rows kernel's first row count",
            spec=dict(heads=(64, 4, 4), m=1024, cache="nvfp4"),
        ),
        Cell(
            why="dep2ctx (attention DP): a prefill chunk of 8192 tokens (rows kernel)",
            spec=dict(heads=(64, 4, 4), m=8192, cache="nvfp4"),
        ),
        Cell(
            why="tp2ctx (TP2): one decode token (the per-token kernel)",
            spec=dict(heads=(32, 2, 2), m=1, cache="nvfp4"),
        ),
        Cell(
            why="tp2ctx (TP2): 64 DSpark verifies of 8 rows: the widest decode step (per-token kernel)",
            spec=dict(heads=(32, 2, 2), m=512, cache="nvfp4"),
        ),
        Cell(
            why="tp2ctx (TP2): the per-token kernel's last row count",
            spec=dict(heads=(32, 2, 2), m=1023, cache="nvfp4"),
        ),
        Cell(
            why="tp2ctx (TP2): the rows kernel's first row count",
            spec=dict(heads=(32, 2, 2), m=1024, cache="nvfp4"),
        ),
        Cell(
            why="tp2ctx (TP2): a prefill chunk of 8192 tokens (rows kernel)",
            spec=dict(heads=(32, 2, 2), m=8192, cache="nvfp4"),
        ),
    )

    note = """
    The rows kernel is held to the per-token kernel bit for bit (the family's native rows test); the test holds both
    to the fp32 reference: the FP8 Q / index-Q / index-K within one E4M3 step, the decoded NVFP4 K / V within one E2M1
    step of their block scale.
    """

    def __call__(
        self,
        packed: torch.Tensor,
        kv_cache: torch.Tensor,
        kv_scale: Optional[torch.Tensor],
        index_k_cache: torch.Tensor,
        out_cache_loc: torch.Tensor,
        kv_quant_scale: Optional[torch.Tensor],
        num_heads: int,
        num_kv_heads: int,
        num_index_heads: int,
        head_dim: int,
        rotary_dim: int,
        eps: float,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
        index_q_norm: torch.Tensor,
        index_k_norm: torch.Tensor,
        rotary_cos_sin: torch.Tensor,
        position_ids: torch.Tensor,
    ):
        producer = _ROWS if packed.shape[0] >= ROWS_MIN_TOKENS else _PER_TOKEN
        return producer(
            packed,
            kv_cache,
            kv_scale,
            index_k_cache,
            out_cache_loc,
            kv_quant_scale,
            num_heads,
            num_kv_heads,
            num_index_heads,
            head_dim,
            rotary_dim,
            eps,
            q_norm,
            k_norm,
            index_q_norm,
            index_k_norm,
            rotary_cos_sin,
            position_ids,
        )


m31_ctx_nvfp4_producer = M31CtxNvfp4Producer()
