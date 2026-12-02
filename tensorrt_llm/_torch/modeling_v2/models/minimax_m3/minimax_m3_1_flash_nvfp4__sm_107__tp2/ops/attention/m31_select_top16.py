# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Top-16 MSA block selection of a decode step whose selection is not the identity, the kernel picked by the query
rows and the number of KV blocks: the family's FSEL kernel up to 32 rows, the 384-thread long-row selector beyond, and
the built-in selector up to 128 blocks and beyond 9216. All three write the same table bit for bit."""

from __future__ import annotations

from typing import Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....ops import m3_fsel_topk as _fsel
from ....ops.attention.m3_select_blocks import m3_select_blocks
from ....ops.attention.m3_select_long import MAX_BLOCKS, TOPK, m3_select_long
from .m3_select_long_dsl import m3_select_long_dsl

#: The most blocks the built-in selector (``m3_select_blocks``) takes below the long-row selectors.
BUILTIN_MAX_BLOCKS = 128  # capacity: fixed: the built-in selector's rows
# FSEL (GEN_NATIVE_GLUE): the shared two-head FSEL top-16 block select (m31_decode_fsel) at the decode rows.
FSEL_NARROW_MAX_ROWS = 8  # capacity: fixed: the 8-row decode step bound of the native FSEL
# W6 FSEL_WIDE (TP2-wide): the FSEL kernel (one CTA per (query, KV head) row, total_q generic) also takes the K7 c2..c4
# steps (9..32 query rows) in place of the 384-thread DSL select; the top-16 table is the same select contract bit for
# bit (catalog cells at 16 / 32 rows x 2 KV heads). Above SELECT_LONG_TRIGGER_MAX_ROWS rows the DSL select releases
# the sparse decode at its exit (its phase 0); FSEL's exit release is its phase 2 (FSEL_WIDE_TRIGGER_PHASE), so the
# release point does not move, only the select kernel does. Price (desk, PLAN W6): ~60 us/step at b2..b4 of the
# select row.
FSEL_MAX_ROWS = 32  # capacity: fixed: the K7 c4 verify rows (4 x (7 + 1))
FSEL_TRIGGER_PHASE = 1  # current TP2 SELECT_EARLY stays separately OFF
FSEL_WIDE_TRIGGER_PHASE = 2  # capacity: fixed: a trigger phase (the grid's exit), not a size
# Up to SELECT_LONG_TRIGGER_MAX_ROWS query rows and without the early release, the long-row select releases the sparse
# decode once every score of its row is loaded (SELECT_LONG_TRIGGER_PHASE 1, before the exact rank of the candidates)
# instead of at its exit (phase 0); wider steps keep the exit. The release still follows the select's own
# grid wait, which the sparse decode's pre-wait q / length / block-table reads rely on.
SELECT_LONG_TRIGGER_PHASE = 1  # capacity: fixed: a trigger phase, not a size
SELECT_LONG_TRIGGER_MAX_ROWS = 8  # capacity: fixed: measured trigger crossover
# The long-row select releases the sparse decode after it right after its own grid wait (the decode stages q and the
# request length before its wait) up to this many query rows. On SM107 TP4 the early-launched attention CTAs crowd the
# select and the o_proj GEMV already at 2 requests (8 rows), so the early release is off at every row count: in-model,
# locked memory clock, pinned tactics, long-context draws, 2 instances vs the stored baseline, the replay period with
# the trigger phase below is -209 us per step at 2 requests (mean of draws), -39 at 4 and -12 at 8.
SELECT_EARLY_MAX_ROWS = 0  # capacity: fixed: measured early-release crossover (0: off)


def select_triggers(num_tokens: int) -> Tuple[bool, int]:
    """(early trigger, trigger phase) of the long-row select at ``num_tokens`` query rows."""
    early = num_tokens <= SELECT_EARLY_MAX_ROWS
    phase = SELECT_LONG_TRIGGER_PHASE if num_tokens <= SELECT_LONG_TRIGGER_MAX_ROWS else 0
    return early, phase


def select_path(
    num_kv_heads: int,
    num_blocks: int,
    total_q: int,
    init_blocks: int,
    local_blocks: int,
    fsel: bool,
):
    """The selector a step takes (``"fsel"``, ``"long_dsl"``, ``"builtin"``). ``fsel``: the FSEL kernel is built and
    its identity table prepared (decided at load)."""
    if not BUILTIN_MAX_BLOCKS < num_blocks <= MAX_BLOCKS:
        return "builtin"
    if (
        fsel
        and 1 <= total_q <= FSEL_MAX_ROWS
        and num_kv_heads in (1, 2)
        and (init_blocks, local_blocks) == (0, 1)
        and num_blocks <= _fsel.MAX_BLOCKS
    ):
        return "fsel"
    return "long_dsl"


class M31SelectTop16(OpWrapper):
    """The [total_q, num_kv_heads, 16] int32 table (head-major storage) of each query's top-16 blocks.

    ``scores`` are the per-KV-head block maxima [num_kv_heads, num_blocks, total_q] the index scorer wrote. Per
    (query, KV head) row: the ``n_valid_blocks[query]`` leading blocks, the last ``local_blocks`` and the first
    ``init_blocks`` of them forced in, the 16 largest, ties to the smaller block, ascending with a -1 tail (the
    contract of ``m3_select_long``). ``select_path`` picks the kernel: from ``BUILTIN_MAX_BLOCKS + 1`` to
    ``MAX_BLOCKS`` blocks the family's FSEL kernel (``m3_fsel_topk``, with ``fsel``: built and prepared, decided at
    load) up to ``FSEL_MAX_ROWS`` query rows (released for the sparse decode at phase 1 up to 8 rows, at its exit
    above), else the 384-thread ``m3_select_long_dsl`` (phase 1 up to 8 rows, its exit above; compiled before
    warmup by the target, else on first use); at every other block count the built-in ``m3_select_blocks``.
    """

    ARCHS = frozenset({Arch.SM_107})

    _TP2 = dict(num_kv_heads=2, init_blocks=0, local_blocks=1)

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the built-in selector at 32 blocks (4096-token sequences): one DSpark verify, 8 rows",
            spec=dict(num_blocks=32, total_q=8, valid="near_full", fsel=True, **_TP2),
        ),
        Cell(
            why="the built-in selector's last block count: four DSpark verifies of mixed lengths (32 rows)",
            spec=dict(num_blocks=128, total_q=32, valid="mixed", fsel=True, **_TP2),
        ),
        Cell(
            why="FSEL's first block count: one DSpark verify (8 rows, release phase 1)",
            spec=dict(num_blocks=129, total_q=8, valid="near_full", fsel=True, **_TP2),
        ),
        Cell(
            why="FSEL at its last rows over 165521 tokens (1294 blocks): four verifies of mixed lengths, exit release",
            spec=dict(num_blocks=1294, total_q=32, valid="mixed", fsel=True, **_TP2),
        ),
        Cell(
            why="the 384-thread selector past FSEL's rows: five DSpark verifies (40 rows) over 1294 blocks",
            spec=dict(num_blocks=1294, total_q=40, valid="mixed", fsel=True, **_TP2),
        ),
        Cell(
            why="the 384-thread selector on a wide step: sixteen verifies (128 rows) over 8193 blocks",
            spec=dict(num_blocks=8193, total_q=128, valid="mixed", fsel=True, **_TP2),
        ),
    )

    note = """
    Exact: block ids are integers, held to `m3_select_long.reference`'s ranking. `use_pdl` and the trigger phases only
    say how the kernels launch (the early trigger is not used by this target).
    """

    def __call__(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool,
        fsel: bool,
    ) -> torch.Tensor:
        num_kv_heads, num_blocks, total_q = scores.shape
        path = select_path(num_kv_heads, num_blocks, total_q, init_blocks, local_blocks, fsel)
        if path == "builtin":
            return m3_select_blocks(scores, TOPK, n_valid_blocks, init_blocks, local_blocks, True)
        out = torch.empty(
            (num_kv_heads, total_q, TOPK), dtype=torch.int32, device=scores.device
        ).permute(1, 0, 2)
        if path == "fsel":
            return _fsel.m3_fsel_topk(
                scores,
                n_valid_blocks.contiguous(),
                out,
                init_blocks,
                local_blocks,
                use_pdl,
                FSEL_TRIGGER_PHASE
                if total_q <= SELECT_LONG_TRIGGER_MAX_ROWS
                else FSEL_WIDE_TRIGGER_PHASE,
            )
        early_trigger, trigger_phase = select_triggers(total_q)
        return m3_select_long_dsl(
            scores,
            n_valid_blocks.contiguous(),
            out,
            init_blocks,
            local_blocks,
            use_pdl,
            early_trigger,
            trigger_phase,
            False,
        )

    def reference(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool,
        fsel: bool,
    ) -> torch.Tensor:
        """``m3_select_long.reference`` (exact integer ranking) for every block count; ``use_pdl`` and ``fsel`` only
        say which kernel runs and how it launches."""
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
        fsel: bool,
    ) -> None:
        assert scores.dtype == torch.float32 and scores.dim() == 3, (
            "scores must be fp32 [num_kv_heads, num_blocks, total_q]"
        )
        assert n_valid_blocks.dtype == torch.int32 and n_valid_blocks.shape[0] >= scores.shape[2], (
            "n_valid_blocks must be int32 with one count per query row"
        )
        assert init_blocks >= 0 and local_blocks >= 0, (
            "negative forcing counts: the long-row selectors accept them and select as if the forced ranges "
            "were elsewhere"
        )


m31_select_top16 = M31SelectTop16()
