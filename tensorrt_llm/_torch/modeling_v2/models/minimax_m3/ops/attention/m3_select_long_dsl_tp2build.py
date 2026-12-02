# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Top-16 MSA block selection for decode rows of up to 9216 blocks, one row per 384-thread CTA (CuTe DSL). Shared by
the M3 sm_107 TP2 and TP8 ModelCores (their copies differed only in the ``n_valid_prewait`` flag the select is
compiled with, now an argument each binds at load, and in the KV heads of their cells)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .m3_select_long_tp2build import _M3_BY_TP, MAX_BLOCKS, M3SelectLongTp2Build

#: ``n_valid_prewait`` (the kernel reads its row's valid-block count before its grid wait) each TP width compiles the
#: select with: off at TP2, on at TP8 (the family kernel module's default). Each target binds its own at load.
N_VALID_PREWAIT_BY_TP = {2: False, 8: True}


def _cells(tp: int) -> tuple[Cell, ...]:
    """The cells at a TP width's KV heads per rank and its ``n_valid_prewait``."""
    return (
        Cell(
            why=(
                f"TP{tp}: one request verifying 4 rows over 165521 tokens (1294 blocks, the AgentX ISL): the "
                "2-key path"
            ),
            spec=dict(
                num_blocks=1294,
                total_q=4,
                valid="near_full",
                scores="random",
                n_valid_prewait=N_VALID_PREWAIT_BY_TP[tp],
                **_M3_BY_TP[tp],
            ),
        ),
        Cell(
            why=f"TP{tp}: the TP2 engine's 5888-block rows at two requests x 4 rows: the 9-key path",
            spec=dict(
                num_blocks=5888,
                total_q=8,
                valid="near_full",
                scores="random",
                n_valid_prewait=N_VALID_PREWAIT_BY_TP[tp],
                **_M3_BY_TP[tp],
            ),
        ),
        Cell(
            why=(
                f"TP{tp}: the longest covered rows (9216 blocks, 1.18M tokens), 2 requests x 4 rows: the 9-key "
                "path at its end"
            ),
            spec=dict(
                num_blocks=9216,
                total_q=8,
                valid="near_full",
                scores="random",
                n_valid_prewait=N_VALID_PREWAIT_BY_TP[tp],
                **_M3_BY_TP[tp],
            ),
        ),
        Cell(
            why=(
                f"TP{tp}: ~1500 blocks tied at the 16th score: the in-tree op also takes the smaller blocks (bit "
                "for bit)"
            ),
            spec=dict(
                num_blocks=2000,
                total_q=8,
                valid="near_full",
                scores="ties1500",
                n_valid_prewait=N_VALID_PREWAIT_BY_TP[tp],
                **_M3_BY_TP[tp],
            ),
        ),
        Cell(
            why=(
                f"TP{tp}: two requests x 4 rows of mixed lengths, 4500-block engine: every key width, short and "
                "padding rows"
            ),
            spec=dict(
                num_blocks=4500,
                total_q=8,
                valid="mixed",
                scores="random",
                n_valid_prewait=N_VALID_PREWAIT_BY_TP[tp],
                **_M3_BY_TP[tp],
            ),
        ),
        Cell(
            why=(
                f"TP{tp}: duplicated scores: ties broken to the smaller block, and > 2048 keys at the bound "
                "(re-read path)"
            ),
            spec=dict(
                num_blocks=4500,
                total_q=4,
                valid="near_full",
                scores="ties",
                n_valid_prewait=N_VALID_PREWAIT_BY_TP[tp],
                **_M3_BY_TP[tp],
            ),
        ),
        Cell(
            why=(
                f"TP{tp}: non-finite scores: +inf, NaN ranked above +inf, and rows whose picks run into -inf "
                "(emitted -1)"
            ),
            spec=dict(
                num_blocks=600,
                total_q=8,
                valid="mixed",
                scores="nonfinite",
                n_valid_prewait=N_VALID_PREWAIT_BY_TP[tp],
                **_M3_BY_TP[tp],
            ),
        ),
    )


class M3SelectLongDslTp2Build(OpWrapper):
    """``m3_select_long``'s contract, cells and reference, run by the family ``ops/m3_select_long_dsl_sm107`` with
    the call's ``n_valid_prewait`` (bound at load by each target: off at TP2, on at TP8): the same selection bit for
    bit as the 1024-thread ``minimax_m3_sm107_tp2_select_long`` (also on rows where more than 2048 blocks tie at the
    16th-largest score), from one 384-thread CTA per row. Returns ``out``."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS_BY_TP = {tp: _cells(tp) for tp in _M3_BY_TP}
    CELLS: tuple[Cell, ...] = _cells(2) + _cells(8)

    def reference(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        out: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool = False,
        early_trigger: bool = False,
        trigger_phase: int = 0,
        n_valid_prewait: bool = True,
    ) -> torch.Tensor:
        """``m3_select_long``'s reference: the selection is the same bit for bit."""
        return M3SelectLongTp2Build.reference(
            self,
            scores,
            n_valid_blocks,
            out,
            init_blocks,
            local_blocks,
            use_pdl,
            early_trigger,
            trigger_phase,
        )

    def is_valid(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        out: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool = False,
        early_trigger: bool = False,
        trigger_phase: int = 0,
        n_valid_prewait: bool = True,
    ) -> None:
        """``m3_select_long``'s domain."""
        M3SelectLongTp2Build.is_valid(
            self,
            scores,
            n_valid_blocks,
            out,
            init_blocks,
            local_blocks,
            use_pdl,
            early_trigger,
            trigger_phase,
        )

    note = """
    Certified at two (TP2) and one (TP8) KV heads per rank on Rubin with M3's forcing
    (`init_blocks=0`, `local_blocks=1`), and bit for bit against the
    1024-thread `m3_select_long` on every cell. The kernel takes any head count
    and forcing; other forcing is not driven here.

    The kernel is compiled per (PDL launch, early trigger, trigger phase) with
    symbolic shapes and strides; the target compiles its keys before warmup
    (the family `ops/m3_select_long_dsl_sm107.prebuild`), and a call outside them compiles
    on first use.
    """

    def __call__(
        self,
        scores: torch.Tensor,
        n_valid_blocks: torch.Tensor,
        out: torch.Tensor,
        init_blocks: int,
        local_blocks: int,
        use_pdl: bool = False,
        early_trigger: bool = False,
        trigger_phase: int = 0,
        n_valid_prewait: bool = True,
    ) -> torch.Tensor:
        from ..m3_select_long_dsl_sm107 import select_long_dsl

        if scores.shape[1] > MAX_BLOCKS:
            raise RuntimeError(
                f"m3_select_long_dsl supports at most {MAX_BLOCKS} blocks, got {scores.shape[1]}"
            )
        select_long_dsl(
            scores,
            n_valid_blocks,
            out,
            init_blocks,
            local_blocks,
            use_pdl,
            early_trigger,
            trigger_phase,
            n_valid_prewait,
        )
        return out


m3_select_long_dsl_tp2build = M3SelectLongDslTp2Build()
