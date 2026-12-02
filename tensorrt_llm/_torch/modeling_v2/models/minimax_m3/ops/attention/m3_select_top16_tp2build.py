# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Top-16 MSA block selection of a decode step whose selection is not the identity, the kernel picked by the number
of KV blocks: the built-in selector up to 128 blocks and beyond 9216, the 384-thread long-row selector between. Shared
by the M3 sm_107 TP2 and TP8 ModelCores (their copies were the same code); each binds the long-row select's
``n_valid_prewait`` at load (off at TP2, on at TP8), and each cell names its TP width."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .m3_select_blocks import m3_select_blocks
from .m3_select_long_dsl_tp2build import N_VALID_PREWAIT_BY_TP
from .m3_select_long_dsl_tp2build import m3_select_long_dsl_tp2build as m3_select_long_dsl
from .m3_select_long_tp2build import _M3_BY_TP, MAX_BLOCKS, TOPK
from .m3_select_long_tp2build import m3_select_long_tp2build as m3_select_long

#: The most blocks the built-in selector (``m3_select_blocks``) takes below the long-row selector.
BUILTIN_MAX_BLOCKS = 128  # capacity: fixed: the built-in selector's rows


def _cells(tp: int) -> tuple[Cell, ...]:
    """The cells at a TP width's KV heads per rank and its ``n_valid_prewait``."""
    return (
        Cell(
            why=f"TP{tp}: the built-in selector at the accuracy runs' 4096-token sequences (32 blocks), one verify",
            spec=dict(
                num_blocks=32,
                total_q=4,
                valid="near_full",
                n_valid_prewait=N_VALID_PREWAIT_BY_TP[tp],
                **_M3_BY_TP[tp],
            ),
        ),
        Cell(
            why=f"TP{tp}: the built-in selector's last block count, eight verifies of mixed lengths",
            spec=dict(
                num_blocks=128,
                total_q=32,
                valid="mixed",
                n_valid_prewait=N_VALID_PREWAIT_BY_TP[tp],
                **_M3_BY_TP[tp],
            ),
        ),
        Cell(
            why=f"TP{tp}: the long-row selector's first block count (four keys per thread)",
            spec=dict(
                num_blocks=129,
                total_q=8,
                valid="near_full",
                n_valid_prewait=N_VALID_PREWAIT_BY_TP[tp],
                **_M3_BY_TP[tp],
            ),
        ),
        Cell(
            why=f"TP{tp}: the long-row selector over 165521 tokens (1294 blocks) at 16 verify rows of mixed lengths",
            spec=dict(
                num_blocks=1294,
                total_q=16,
                valid="mixed",
                n_valid_prewait=N_VALID_PREWAIT_BY_TP[tp],
                **_M3_BY_TP[tp],
            ),
        ),
    )


class M3SelectTop16Tp2Build(OpWrapper):
    """The [total_q, num_kv_heads, 16] int32 table (head-major storage) of each query's top-16 blocks.

    ``scores`` are the per-KV-head block maxima [num_kv_heads, num_blocks, total_q] the index scorer wrote. Per
    (query, KV head) row: the ``n_valid_blocks[query]`` leading blocks, the last ``local_blocks`` and the first
    ``init_blocks`` of them forced in, the 16 largest, ties to the smaller block, ascending with a -1 tail (the
    contract of ``m3_select_long``). From ``BUILTIN_MAX_BLOCKS + 1`` to ``MAX_BLOCKS`` blocks the 384-thread
    ``m3_select_long_dsl`` runs (released for the sparse decode at ``trigger_phase``; compiled before warmup by the
    target, else on first use), at every other count the built-in ``m3_select_blocks``; the two are bit-identical.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS_BY_TP = {tp: _cells(tp) for tp in _M3_BY_TP}
    CELLS: tuple[Cell, ...] = _cells(2) + _cells(8)

    note = """
    Exact: block ids are integers, held to `m3_select_long.reference`'s ranking. `use_pdl` and `trigger_phase` only
    say how the long-row kernel launches (the early trigger is not used by this target).
    """

    def __call__(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool,
        trigger_phase: int,
        n_valid_prewait: bool,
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
            trigger_phase,
            n_valid_prewait,
        )

    def reference(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool,
        trigger_phase: int,
        n_valid_prewait: bool,
    ) -> torch.Tensor:
        """``m3_select_long.reference`` (exact integer ranking) for every block count; ``use_pdl``,
        ``trigger_phase`` and ``n_valid_prewait`` only say how the kernel is compiled and launches."""
        return m3_select_long.reference(
            scores, n_valid_blocks, None, init_blocks, local_blocks, use_pdl, False, trigger_phase
        )

    def is_valid(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool,
        trigger_phase: int,
        n_valid_prewait: bool,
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


m3_select_top16_tp2build = M3SelectTop16Tp2Build()
