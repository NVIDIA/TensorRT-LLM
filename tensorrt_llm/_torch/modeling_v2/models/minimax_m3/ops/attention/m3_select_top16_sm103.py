# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Top-16 MSA block selection of a decode step whose selection is not the identity, as the MiniMax-M3 sm_103 tp4 and
tp8 targets run it (one KV head per rank at both widths, so both certify the same ``CELLS``), the kernel picked by the
number of KV blocks: the built-in selector up to 128 blocks, the long-row selector beyond."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .m3_select_blocks import m3_select_blocks
from .m3_select_long_sm103 import MAX_BLOCKS, TOPK, m3_select_long

#: The most blocks the built-in selector (``m3_select_blocks``) takes here; the long-row selector starts above.
BUILTIN_MAX_BLOCKS = 128  # capacity: fixed: the built-in selector's rows

# M3's checkpoint at tp4 and tp8: one KV head per rank, no forced initial blocks, the block holding the query forced in.
_M3 = dict(num_kv_heads=1, init_blocks=0, local_blocks=1)


class M3SelectTop16(OpWrapper):
    """The [total_q, num_kv_heads, 16] int32 table (head-major storage) of each query's top-16 blocks.

    ``scores`` are the per-KV-head block maxima [num_kv_heads, num_blocks, total_q] the index scorer wrote. Per
    (query, KV head) row: the ``n_valid_blocks[query]`` leading blocks, the last ``local_blocks`` and the first
    ``init_blocks`` of them forced in, the 16 largest, ties to the smaller block, ascending with a -1 tail (the
    contract of ``m3_select_long``). From ``BUILTIN_MAX_BLOCKS + 1`` to ``MAX_BLOCKS`` blocks ``m3_select_long`` runs
    (2, 4 or 9 keys per thread by the row's valid count), at every other count the built-in ``m3_select_blocks``;
    the two are bit-identical on every row of at most 1024 tied blocks.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the built-in selector at the accuracy runs' 4096-token sequences (32 blocks), one verify",
            spec=dict(num_blocks=32, total_q=4, valid="near_full", scores="random", **_M3),
        ),
        Cell(
            why="the built-in selector's last block count, eight verifies of mixed lengths",
            spec=dict(num_blocks=128, total_q=32, valid="mixed", scores="random", **_M3),
        ),
        Cell(
            why="the long-row selector's first block count (two keys per thread)",
            spec=dict(num_blocks=129, total_q=8, valid="near_full", scores="random", **_M3),
        ),
        Cell(
            why="the long-row selector at nine keys per thread, rows of mixed lengths",
            spec=dict(num_blocks=8193, total_q=16, valid="mixed", scores="random", **_M3),
        ),
    )

    def __call__(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool,
        early_trigger: bool,
    ) -> torch.Tensor:
        num_kv_heads, num_blocks, total_q = scores.shape
        if not BUILTIN_MAX_BLOCKS < num_blocks <= MAX_BLOCKS:
            return m3_select_blocks(scores, TOPK, n_valid_blocks, init_blocks, local_blocks, True)
        out = torch.empty(
            (num_kv_heads, total_q, TOPK), dtype=torch.int32, device=scores.device
        ).permute(1, 0, 2)
        return m3_select_long(
            scores,
            n_valid_blocks.contiguous(),
            out,
            init_blocks,
            local_blocks,
            use_pdl,
            early_trigger,
        )

    def reference(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool,
        early_trigger: bool,
    ) -> torch.Tensor:
        """``m3_select_long.reference`` (exact integer ranking) for every block count; ``use_pdl`` and
        ``early_trigger`` only say how the kernel launches."""
        return m3_select_long.reference(
            scores, n_valid_blocks, None, init_blocks, local_blocks, use_pdl, early_trigger
        )

    def is_valid(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool,
        early_trigger: bool,
    ) -> None:
        assert scores.dtype == torch.float32 and scores.dim() == 3, (
            "scores must be fp32 [num_kv_heads, num_blocks, total_q]"
        )
        assert n_valid_blocks.dtype == torch.int32 and n_valid_blocks.shape[0] >= scores.shape[2], (
            "n_valid_blocks must be int32 with one count per query row"
        )
        assert init_blocks >= 0 and local_blocks >= 0, (
            "negative forcing counts: the long-row selector accepts them and selects as if the forced ranges "
            "were elsewhere"
        )


m3_select_top16 = M3SelectTop16()
