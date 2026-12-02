# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Top-16 MSA block selection for decode rows of up to 9216 blocks on the TP2 build of the 1024-thread kernel
(``minimax_m3_sm107_tp2_select_long``, which takes the head count from ``scores``). Shared by the M3 sm_107 TP2 and
TP8 ModelCores (their copies differed only in the KV heads per rank of their cells); each cell names its TP width."""

from __future__ import annotations

import sys
from typing import cast

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.select_reference import (
    SelectReferenceTarget,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.select_reference import (
    select_reference as _shared_select_reference,
)

#: Blocks per decode row the op covers (9 keys per thread of one 1024-thread CTA).
MAX_BLOCKS = 9216
#: Blocks the selection keeps per (query, KV head).
TOPK = 16
#: Scores the forcing substitutes: initial blocks rank above local ones, and both above any finite score.
INIT_SCORE = 1.0e30
LOCAL_SCORE = 1.0e29

# M3's checkpoint at TP2 (two KV heads per rank): no forced initial blocks, the one block holding the query forced in.
#: M3's KV heads per rank and forcing at each TP width that runs this build of the kernel.
_M3_BY_TP = {
    2: dict(num_kv_heads=2, init_blocks=0, local_blocks=1),
    8: dict(num_kv_heads=1, init_blocks=0, local_blocks=1),
}


def _cells(tp: int) -> tuple[Cell, ...]:
    """The cells at a TP width's KV heads per rank (M3's forcing): the same rows at 2 (TP2) and 1 (TP8) heads."""
    return (
        Cell(
            why=(
                f"TP{tp}: one request verifying 4 rows over 165521 tokens (1294 blocks, the AgentX ISL): the "
                "2-key path"
            ),
            spec=dict(
                num_blocks=1294, total_q=4, valid="near_full", scores="random", **_M3_BY_TP[tp]
            ),
        ),
        Cell(
            why=f"TP{tp}: the TP2 engine's 5888-block rows at two requests x 4 rows: the 9-key path",
            spec=dict(
                num_blocks=5888, total_q=8, valid="near_full", scores="random", **_M3_BY_TP[tp]
            ),
        ),
        Cell(
            why=(
                f"TP{tp}: the longest covered rows (9216 blocks, 1.18M tokens), 2 requests x 4 rows: the 9-key "
                "path at its end"
            ),
            spec=dict(
                num_blocks=9216, total_q=8, valid="near_full", scores="random", **_M3_BY_TP[tp]
            ),
        ),
        Cell(
            why=(
                f"TP{tp}: ~1500 blocks tied at the 16th score: the in-tree op also takes the smaller blocks (bit "
                "for bit)"
            ),
            spec=dict(
                num_blocks=2000, total_q=8, valid="near_full", scores="ties1500", **_M3_BY_TP[tp]
            ),
        ),
        Cell(
            why=(
                f"TP{tp}: two requests x 4 rows of mixed lengths, 4500-block engine: every key width, short and "
                "padding rows"
            ),
            spec=dict(num_blocks=4500, total_q=8, valid="mixed", scores="random", **_M3_BY_TP[tp]),
        ),
        Cell(
            why=(
                f"TP{tp}: duplicated scores: ties broken to the smaller block, and > 2048 keys at the bound "
                "(re-read path)"
            ),
            spec=dict(
                num_blocks=4500, total_q=4, valid="near_full", scores="ties", **_M3_BY_TP[tp]
            ),
        ),
        Cell(
            why=(
                f"TP{tp}: non-finite scores: +inf, NaN ranked above +inf, and rows whose picks run into -inf "
                "(emitted -1)"
            ),
            spec=dict(
                num_blocks=600, total_q=8, valid="mixed", scores="nonfinite", **_M3_BY_TP[tp]
            ),
        ),
    )


class M3SelectLongTp2Build(OpWrapper):
    """Fill ``out`` [total_q, num_kv_heads, 16] with each query's top-16 blocks.

    ``scores`` is the per-KV-head block maxima [num_kv_heads, num_blocks,
    total_q] the CuTe DSL index scorer wrote (amax over the KV head's index
    heads). Per (query, KV head) row the op keeps the ``n_valid_blocks[query]``
    leading blocks (clamped to ``[0, num_blocks]``), forces the last
    ``local_blocks`` of them (counted from the *unclamped* valid count) to
    ``LOCAL_SCORE`` and the first ``init_blocks`` to ``INIT_SCORE`` -- local wins
    where both apply -- and selects the 16 largest, ties to the smaller block.
    A pick whose forced score is -inf is emitted as -1. The ids are written
    ascending with a -1 tail.

    Same contract as ``torch.ops.trtllm.minimax_m3_select_blocks`` (the in-tree
    ``select_blocks_from_maxscore``) and bit-identical to it, except on a row
    where more than 2048 valid blocks tie at the 16th-largest score: there the
    in-tree op fills the tied slots in atomic order (its staging holds 2048
    candidates), while this op breaks the tie to the smallest blocks as the
    contract says. Up to 2048 tied blocks both take the smallest. The test checks
    both against ``reference``. Returns ``out``.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS_BY_TP = {tp: _cells(tp) for tp in _M3_BY_TP}
    CELLS: tuple[Cell, ...] = _cells(2) + _cells(8)

    note = """
    Certified at two (TP2) and one (TP8) KV heads per rank on Rubin with M3's forcing
    (`init_blocks=0`, `local_blocks=1`). The kernel takes any head count and
    forcing; other forcing is not driven here.

    `scores` may be strided (the op reads it by stride); the target hands over
    the scorer's contiguous view, which is what the cells drive. Rows of at
    most 128 blocks are within the kernel's range, but the target keeps those on
    the in-tree op, so they are not certified here.

    Ordering is by the descending-score key `orderedKey`: a positive NaN ranks
    above +inf, +0 above -0, and a negative NaN below -inf -- which, unlike
    -inf, is emitted as a block id rather than -1. The cells drive positive
    NaN only.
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
    ) -> torch.Tensor:
        family_ops().minimax_m3_sm107_tp2_select_long(
            scores,
            n_valid_blocks,
            out,
            init_blocks,
            local_blocks,
            use_pdl,
            early_trigger,
            trigger_phase,
        )
        return out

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
    ) -> torch.Tensor:
        """The [total_q, num_kv_heads, 16] int32 table the op is supposed to write.

        Exact integer ranking, no floating point beyond the forcing: each
        score's bit pattern maps to an unsigned key that is smaller for a larger
        score (NaN above +inf), packed with the block id so one sort ranks by
        (score descending, block ascending). ``out``, ``use_pdl``, ``early_trigger`` and
        ``trigger_phase`` only say where and how the op writes; they do not enter the result.
        """
        return _shared_select_reference(
            self,
            _SELECT_REFERENCE_TARGET,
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
    ) -> None:
        """The inputs this op takes and answers wrongly.

        Negative forcing counts are accepted and push the forced ranges past the
        row instead of failing; the in-tree op this one stands in for refuses
        them, so a caller relying on this one would silently diverge from it.
        An ``out`` overlapping ``scores`` is overwritten while it is still read.
        """
        assert init_blocks >= 0 and local_blocks >= 0, (
            f"init_blocks ({init_blocks}) and local_blocks ({local_blocks}) must be non-negative; the "
            "op accepts negative counts and selects as if the forced ranges were elsewhere"
        )
        storage = scores.untyped_storage()
        assert not (storage.data_ptr() <= out.data_ptr() < storage.data_ptr() + storage.nbytes()), (
            "out must not alias scores: the op writes it while scores are still read"
        )


m3_select_long_tp2build = M3SelectLongTp2Build()

_SELECT_REFERENCE_TARGET = cast(SelectReferenceTarget, sys.modules[__name__])
