# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Arm this step's latent cache rows with the FGS sentinel (``kernels/mla/mla_decode_fgs``)."""

import math

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.mla.mla_decode_fgs import LATENT_DIM, ROPE_DIM, fill_current_rows_sentinel
from .mla_decode_fgs import pool_views


class MlaFillRowsSentinel(OpWrapper):
    """Write bf16 -0.0 into all 576 elements of the cache rows ``kv_lens[b] - seq_len_q .. kv_lens[b] - 1`` of each
    request ``b``; in place, returns None. ``kv_pool`` is the layer's dense pool, ``page_table`` its
    ``[max_blocks, B]`` int32 table (any column stride)."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"decode chain, B={b}: this step's row of every request, 8K KV",
                spec=dict(kv_lens=(8193,) * b, page_size=64),
            )
            for b in (1, 8, 64)
        ),
        Cell(
            why="rows at page starts and ends, 32-token pages",
            spec=dict(kv_lens=(1, 32, 33, 64, 65, 4097), page_size=32),
        ),
        Cell(
            why="128-token pages, a request of one row",
            spec=dict(kv_lens=(1, 128, 129, 8193), page_size=128),
        ),
    )
    note = """
    One CTA of 96 threads per row, one 16-byte store per thread (72 chunks of the 1152-byte row). Launched on the
    reset stream before the latent append of the step; rows before ``kv_lens[b] - seq_len_q`` are not touched.
    """

    def __call__(
        self,
        kv_pool: torch.Tensor,
        page_table: torch.Tensor,
        kv_lens: torch.Tensor,
        seq_len_q: int,
    ) -> None:
        fill_current_rows_sentinel(pool_views(kv_pool)[0], page_table, kv_lens, seq_len_q)

    def reference(
        self,
        kv_pool: torch.Tensor,
        page_table: torch.Tensor,
        kv_lens: torch.Tensor,
        seq_len_q: int,
    ) -> None:
        page_size = kv_pool.shape[2]
        width = LATENT_DIM + ROPE_DIM
        for b, n in enumerate(kv_lens.tolist()):
            for pos in range(max(n - seq_len_q, 0), n):
                page = int(page_table[pos // page_size, b])
                kv_pool[page, 0, pos % page_size, 0, :width] = -0.0

    def is_valid(
        self,
        kv_pool: torch.Tensor,
        page_table: torch.Tensor,
        kv_lens: torch.Tensor,
        seq_len_q: int,
    ) -> None:
        assert kv_pool.stride(0) == kv_pool[0].numel(), "a dense per-layer pool"
        assert page_table.shape[0] >= math.ceil(int(kv_lens.max()) / kv_pool.shape[2]), (
            "the page table must cover every request's last row"
        )


mla_fill_rows_sentinel = MlaFillRowsSentinel()
