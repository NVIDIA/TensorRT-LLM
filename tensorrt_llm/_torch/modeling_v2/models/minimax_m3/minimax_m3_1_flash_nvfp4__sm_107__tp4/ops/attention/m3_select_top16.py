# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Top-16 MSA block selection of a decode step whose selection is not the identity, the kernel picked by the step's
query rows and KV blocks: the FSEL top-16 (``m3_fsel_topk``) up to ``FSEL_MAX_ROWS`` rows, the 384-thread DSL
long-row select (``m3_select_long_dsl``) above, the built-in selector (``m3_select_blocks``) at most 128 blocks and
outside the long-row kernels' shapes. The four tables are the same bit for bit (the select contract of
``m3_select_long``)."""

from __future__ import annotations

from typing import Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....kernels import m3_report
from ....ops import m3_fsel_topk as _fsel
from ....ops.attention.m3_select_blocks import m3_select_blocks
from ....ops.attention.m3_select_long import _M3, MAX_BLOCKS, TOPK, m3_select_long
from ...kernels.long_select import long_select_blocks

__all__ = [
    "BUILTIN_MAX_BLOCKS",
    "FSEL_MAX_ROWS",
    "FSEL_PATH",
    "FSEL_TRIGGER_PHASE",
    "FSEL_VARIANT",
    "LONG_SELECT_DSL_PATH",
    "SELECT_EARLY_MAX_ROWS",
    "SELECT_LONG_TRIGGER_MAX_ROWS",
    "SELECT_LONG_TRIGGER_PHASE",
    "dsl_keys",
    "m3_select_top16",
]

#: The most blocks the built-in selector takes below the long-row kernels (``LONG_SELECT_MIN_BLOCKS`` - 1).
BUILTIN_MAX_BLOCKS = 128  # capacity: fixed: the built-in selector's rows
#: The target's SELECT_EARLY_MAX_ROWS: up to this many query rows the long-row select releases the sparse decode right
#: after its own grid wait (the served c1 K7 verify: 1 request x 8 query rows).
SELECT_EARLY_MAX_ROWS = 8  # capacity: fixed: the served c1 K7 verify rows
#: The target's SELECT_LONG_TRIGGER_PHASE / _MAX_ROWS: without the early release and up to that many rows the DSL select
#: releases the sparse decode once every score of its row is loaded (phase 1); wider steps at its exit (phase 0).
SELECT_LONG_TRIGGER_PHASE = 1  # capacity: fixed: a trigger phase, not a size
SELECT_LONG_TRIGGER_MAX_ROWS = 8  # capacity: fixed: measured trigger crossover
#: The target's FSEL_MAX_ROWS: the FSEL top-16 takes steps up to this many query rows.
FSEL_MAX_ROWS = 8  # capacity: fixed: the served c1 K7 verify rows (1 request x 8 query rows)
#: The target's FSEL_TRIGGER_PHASE: phase 0 (SELECT_EARLY's release point) when SELECT_EARLY covers FSEL's rows.
FSEL_TRIGGER_PHASE = 0 if SELECT_EARLY_MAX_ROWS >= FSEL_MAX_ROWS else 1  # capacity: fixed: a phase
#: The target's FSEL_VARIANT: the traced 512-thread launch.
FSEL_VARIANT = 6  # capacity: fixed: a launch variant, not a size
#: The engagement-line paths the target reported (FSEL_SELECT.path, LONG_SELECT_DSL.path, LONG_SELECT.path).
FSEL_PATH = "tp4_fsel"
LONG_SELECT_DSL_PATH = "long_select_dsl"
LONG_SELECT_PATH = "long_select"


def _dsl_trigger(rows: int) -> Tuple[bool, int]:
    """The DSL select's (early trigger, trigger phase) at ``rows`` query rows."""
    early = rows <= SELECT_EARLY_MAX_ROWS
    return early, (SELECT_LONG_TRIGGER_PHASE if rows <= SELECT_LONG_TRIGGER_MAX_ROWS else 0)


def dsl_keys(use_pdl: bool) -> Tuple[tuple, ...]:
    """The compile keys (``kernels/m3_select_long_dsl.kernel_key``) of every DSL launch this op can make: the target
    compiles them before warmup and checks them once at load (``__call__`` never looks a kernel up)."""
    from ...kernels.m3_select_long_dsl import kernel_key

    keys = [
        kernel_key(use_pdl, *_dsl_trigger(rows)) for rows in (1, SELECT_LONG_TRIGGER_MAX_ROWS + 1)
    ]
    return tuple(dict.fromkeys(keys))


class M3SelectTop16(OpWrapper):
    """The [num_kv_heads, total_q, 16] int32 top-16 table of a decode step (the head-major ``[total_q, num_kv_heads,
    16]`` table every select writes, permuted: what the sparse decode reads).

    ``scores`` are the per-KV-head block maxima [num_kv_heads, num_blocks, total_q] the index scorer wrote (any
    strides: the target's store may be backed token-major). Per (query, KV head) row: the ``n_valid_blocks[query]``
    leading blocks, the last ``local_blocks`` and the first ``init_blocks`` forced in, the 16 largest, ties to the
    smaller block, ascending with a -1 tail. Past ``BUILTIN_MAX_BLOCKS`` blocks: with ``fsel`` (the FSEL op is in this
    build and its identity table was prepared, decided at load) and at most ``FSEL_MAX_ROWS`` rows the FSEL top-16 at
    ``FSEL_TRIGGER_PHASE``; otherwise (or when FSEL declines the operands) the 384-thread DSL select with the early
    release up to ``SELECT_EARLY_MAX_ROWS`` rows, else ``SELECT_LONG_TRIGGER_PHASE`` up to
    ``SELECT_LONG_TRIGGER_MAX_ROWS`` rows, else at its exit. At most ``BUILTIN_MAX_BLOCKS`` blocks (and outside the
    long-row kernels' operands) the built-in selector.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="built-in: one request verifying 1 + 7 rows (DSpark K7) at the accuracy runs' 4096-token prompts "
            "(32 blocks)",
            spec=dict(
                num_blocks=32, total_q=8, valid="near_full", layout="block", fsel=True, **_M3
            ),
        ),
        Cell(
            why="built-in at its last block count: eight K7 verifies (64 rows) of mixed lengths",
            spec=dict(num_blocks=128, total_q=64, valid="mixed", layout="block", fsel=True, **_M3),
        ),
        Cell(
            why="FSEL: one request decoding one row at the 16384-token engine's 129-block selector width",
            spec=dict(
                num_blocks=129, total_q=1, valid="near_full", layout="token", fsel=True, **_M3
            ),
        ),
        Cell(
            why="FSEL: one K7 verify (8 rows, its last) at the 129-block width, token-major store",
            spec=dict(
                num_blocks=129, total_q=8, valid="near_full", layout="token", fsel=True, **_M3
            ),
        ),
        Cell(
            why="FSEL: four requests decoding one row each over up to 165521 tokens (1294 blocks), mixed lengths",
            spec=dict(num_blocks=1294, total_q=4, valid="mixed", layout="token", fsel=True, **_M3),
        ),
        Cell(
            why="DSL, early release: one K7 verify (8 rows) at 1294 blocks without the FSEL op",
            spec=dict(
                num_blocks=1294, total_q=8, valid="near_full", layout="token", fsel=False, **_M3
            ),
        ),
        Cell(
            why="DSL at its exit: two K7 verifies (16 rows) at the 129-block width, token-major store",
            spec=dict(
                num_blocks=129, total_q=16, valid="near_full", layout="token", fsel=True, **_M3
            ),
        ),
        Cell(
            why="DSL at its exit: eight K7 verifies (64 rows) of mixed lengths over 1294 blocks",
            spec=dict(num_blocks=1294, total_q=64, valid="mixed", layout="block", fsel=True, **_M3),
        ),
        Cell(
            why="DSL at its exit: 64 K7 verifies (512 rows, the widest decode step) at the 129-block width",
            spec=dict(num_blocks=129, total_q=512, valid="mixed", layout="block", fsel=True, **_M3),
        ),
    )

    note = """
    Exact: block ids are integers, held to `m3_select_long.reference`'s ranking (the FSEL op, the DSL select and the
    built-in selector each hold that contract on finite scores). `use_pdl` and the trigger phases only say when the
    sparse decode after the select may launch. `fsel` is decided at load by the target (the op exists in this build and
    its identity table was prepared before warmup); the DSL keys this op launches (`dsl_keys`) are compiled before
    warmup and checked once at load, so `__call__` looks no kernel up.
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
        rows, blocks = int(scores.shape[2]), int(scores.shape[1])
        table = None
        if fsel and rows <= FSEL_MAX_ROWS and BUILTIN_MAX_BLOCKS < blocks:
            table = _fsel.fsel_select_blocks(
                scores,
                n_valid_blocks=n_valid_blocks,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                use_pdl=use_pdl,
                trigger_phase=FSEL_TRIGGER_PHASE,
                variant=FSEL_VARIANT,
            )
            if table is not None:
                m3_report.taken(FSEL_PATH, rows, f"FSEL top-16, trigger phase {FSEL_TRIGGER_PHASE}")
                if rows <= SELECT_EARLY_MAX_ROWS and FSEL_TRIGGER_PHASE == 0:
                    m3_report.taken(
                        "SELECT_EARLY",
                        rows,
                        "the long-row select releases the sparse decode right after its grid wait",
                    )
                return table.permute(1, 0, 2)
            m3_report.missed(
                FSEL_PATH,
                rows,
                "its identity table was not prepared before capture, or the scores are outside its shapes",
            )
        early, phase = _dsl_trigger(rows)
        table = long_select_blocks(
            scores,
            n_valid_blocks=n_valid_blocks,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            use_pdl=use_pdl,
            early_trigger=early,
            trigger_phase=phase,
            dsl=True,
        )
        if table is not None:
            m3_report.taken(LONG_SELECT_DSL_PATH, rows)
            if early:
                m3_report.taken(
                    "SELECT_EARLY",
                    rows,
                    "the long-row select releases the sparse decode right after its grid wait",
                )
            return table.permute(1, 0, 2)
        m3_report.uncovered(
            LONG_SELECT_PATH,
            f"{blocks} KV blocks, outside {BUILTIN_MAX_BLOCKS + 1}..{MAX_BLOCKS}: the built-in selector",
        )
        table = m3_select_blocks(scores, TOPK, n_valid_blocks, init_blocks, local_blocks, True)
        return table.permute(1, 0, 2)

    def reference(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool,
        fsel: bool,
    ) -> torch.Tensor:
        """``m3_select_long.reference`` (exact integer ranking) at every block count, permuted as the op returns it;
        ``use_pdl`` and ``fsel`` only say how and by which kernel the table is written."""
        return m3_select_long.reference(
            scores, n_valid_blocks, None, init_blocks, local_blocks, use_pdl, False, 0
        ).permute(1, 0, 2)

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
            "negative forcing counts: the long-row kernels accept them and select as if the forced ranges were "
            "elsewhere"
        )
        if fsel and scores.shape[2] <= FSEL_MAX_ROWS and BUILTIN_MAX_BLOCKS < scores.shape[1]:
            # The two input classes where FSEL answers differently from the select contract (m3_fsel_topk.note).
            total_q = scores.shape[2]
            valid = n_valid_blocks[:total_q].to(torch.int64).clamp(0, scores.shape[1])
            in_row = torch.arange(scores.shape[1], device=scores.device)[None, :] < valid[:, None]
            rows = scores.float().permute(0, 2, 1)
            assert not bool((torch.isneginf(rows) & in_row[None]).any()), (
                "a valid block scores -inf: FSEL emits its id where the select contract emits -1"
            )
            at_forcing = (rows >= _fsel.LOCAL_SCORE) | (torch.isnan(rows) & ~torch.signbit(rows))
            assert int((at_forcing & in_row[None]).sum(dim=2).max()) < TOPK, (
                "16 or more valid blocks score at or above the forcing score: FSEL keeps the forced blocks"
            )


m3_select_top16 = M3SelectTop16()
