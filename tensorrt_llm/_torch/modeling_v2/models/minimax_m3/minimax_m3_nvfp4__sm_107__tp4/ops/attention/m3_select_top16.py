# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Top-16 MSA block selection of a decode step whose selection is not the identity, the kernel picked by the number
of KV blocks: the built-in selector up to 128 blocks and beyond 9216, the 384-thread long-row selector between, which
releases the sparse decode after it at a point picked by the step's query rows."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....ops.attention.m3_select_blocks import m3_select_blocks
from .m3_select_long import _M3, MAX_BLOCKS, TOPK, m3_select_long
from .m3_select_long_dsl import m3_select_long_dsl

#: The most blocks the built-in selector (``m3_select_blocks``) takes below the long-row selector.
BUILTIN_MAX_BLOCKS = 128  # capacity: fixed: the built-in selector's rows
#: Up to ``TRIGGER_MAX_ROWS`` query rows the long-row selector releases the sparse decode once every score of its row
#: is loaded (phase ``TRIGGER_PHASE``, before the exact rank of the candidates) instead of at its exit (phase 0); wider
#: steps keep the exit. The release still follows the selector's own grid wait, which the sparse decode's pre-wait q /
#: length / block-table reads rely on. The early release right after the grid wait is off at every row count on this
#: target (Rubin TP4: the early-launched attention CTAs crowd the select and the o_proj GEMV already at 8 rows).
TRIGGER_PHASE = 1  # capacity: fixed: a trigger phase, not a size
TRIGGER_MAX_ROWS = 8  # capacity: fixed: measured trigger crossover


def trigger_phase(total_q: int) -> int:
    """Where the long-row selector releases the sparse decode at ``total_q`` query rows."""
    return TRIGGER_PHASE if total_q <= TRIGGER_MAX_ROWS else 0


class M3SelectTop16(OpWrapper):
    """The [total_q, num_kv_heads, 16] int32 table (head-major storage) of each query's top-16 blocks.

    ``scores`` are the per-KV-head block maxima [num_kv_heads, num_blocks, total_q] the index scorer wrote. Per
    (query, KV head) row: the ``n_valid_blocks[query]`` leading blocks, the last ``local_blocks`` and the first
    ``init_blocks`` of them forced in, the 16 largest, ties to the smaller block, ascending with a -1 tail (the
    contract of ``m3_select_long``). From ``BUILTIN_MAX_BLOCKS + 1`` to ``MAX_BLOCKS`` blocks the 384-thread
    ``m3_select_long_dsl`` runs (released for the sparse decode at ``trigger_phase(total_q)``; compiled before warmup
    by the target, else on first use), at every other count the built-in ``m3_select_blocks``; the two are
    bit-identical.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the built-in selector at the accuracy runs' 4096-token sequences (32 blocks), one verify",
            spec=dict(num_blocks=32, total_q=4, valid="near_full", **_M3),
        ),
        Cell(
            why="the built-in selector's last block count, eight verifies of mixed lengths",
            spec=dict(num_blocks=128, total_q=32, valid="mixed", **_M3),
        ),
        Cell(
            why="the long-row selector's first block count, released once its scores are loaded (8 rows)",
            spec=dict(num_blocks=129, total_q=8, valid="near_full", **_M3),
        ),
        Cell(
            why="the long-row selector over 165521 tokens (1294 blocks) at 16 mixed rows, released at its exit",
            spec=dict(num_blocks=1294, total_q=16, valid="mixed", **_M3),
        ),
    )

    note = """
    Exact: block ids are integers, held to `m3_select_long.reference`'s ranking. `use_pdl` and the trigger phase only
    say how the long-row kernel launches.
    """

    def __call__(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool,
    ) -> torch.Tensor:
        num_kv_heads, num_blocks, total_q = scores.shape
        if not BUILTIN_MAX_BLOCKS < num_blocks <= MAX_BLOCKS:
            return m3_select_blocks(scores, TOPK, n_valid_blocks, init_blocks, local_blocks, True)
        out = torch.empty(
            (num_kv_heads, total_q, TOPK), dtype=torch.int32, device=scores.device
        ).permute(1, 0, 2)
        return m3_select_long_dsl(
            scores,
            n_valid_blocks.contiguous(),
            out,
            init_blocks,
            local_blocks,
            use_pdl,
            False,
            trigger_phase(total_q),
            False,
        )

    def reference(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool,
    ) -> torch.Tensor:
        """``m3_select_long.reference`` (exact integer ranking) for every block count; ``use_pdl`` and the trigger
        phase only say how the kernel launches."""
        return m3_select_long.reference(
            scores, n_valid_blocks, None, init_blocks, local_blocks, use_pdl, False, 0
        )

    def is_valid(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool,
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
