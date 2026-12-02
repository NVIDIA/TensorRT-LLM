# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kept separate: m3_target_logits (sm_103 tp4 / tp8) computes the same logits shard with the same fallback (the head's
# own GEMM), but its fast path is the coded-head kernel over a 12-bit coded copy; this one's is the sm_107 tp2
# die-placed split GEMM. Each needs its own load-time copy of the head and runs on its own architecture.
"""This rank's vocabulary shard of the target logits for the MiniMax-M3 fused Eagle3 verify.

    logits = bf16(x @ W_r^T)       x [rows, H] BF16 (the verify rows), W_r this rank's [V / tp, H] BF16 lm_head shard

Two kernels compute it; the op picks one by the call's rows against a plan the ModelCore fixes at load
(``VerifyHeadPlan``): at the rows the plan certifies, the ModelCore's die-placed split GEMM (two half-vocabulary GEMMs,
each on the die whose memory holds that half of the shard: ``placed_op`` over ``placed``, bit for bit the head's own
GEMM); every other call the lm_head's own local GEMM (``LMHead.apply_linear``, the in-tree head without its
all-gather). A ModelCore without a placed copy (``placed`` None) always takes the head's GEMM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, FrozenSet, Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


@dataclass(frozen=True)
class VerifyHeadPlan:
    """What a ModelCore fixes at load for its verify head: ``placed``, the die-placed copy of the head shard (built
    from the head's current weight, ``placed_op``'s ``prepare_head``), or None; ``placed_op``, the ModelCore's
    placed-head entry; ``rows``, the verify rows the placed copy is certified for. The plan holds references to the
    ModelCore's state; the op keeps none."""

    placed: Optional[Any]
    placed_op: Optional[Any]
    rows: FrozenSet[int]


class M3VerifyHead(OpWrapper):
    """The fused verify's target logits shard (module docstring). Returns [rows, V / tp] BF16."""

    ARCHS = frozenset({Arch.SM_107})

    # The TP2 target head shard (vocabulary 200064 / 2 = 100032 rows of hidden 6144): the placed copy's certified verify
    # rows (one to four requests of 1 + 3 rows, UGPU_HEAD_ROWS of the tp2 ModelCore) and the head's GEMM past them.
    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=why, spec=dict(m=m, n=100032, k=6144, placed=placed))
        for why, m, placed in (
            ("one request verifying 1 + 3 rows: the placed split GEMM", 4, True),
            ("two requests (8 rows): the placed split GEMM", 8, True),
            ("four requests (16 rows): the placed copy's last rows", 16, True),
            ("five requests (20 rows): past the placed rows, the head's GEMM", 20, True),
            ("a ModelCore without a placed copy (4 rows): the head's GEMM", 4, False),
        )
    )

    note = """
    The placed split GEMM is the head's own GEMM over the two halves of the shard, bit for bit (its entry's test holds
    that); `reference` multiplies in fp32 and rounds once, within the head GEMM's band (cuBLAS's split order).
    """

    def __call__(self, x: torch.Tensor, lm_head: Any, plan: VerifyHeadPlan) -> torch.Tensor:
        if plan.placed is not None and x.shape[0] in plan.rows:
            return plan.placed_op(x, plan.placed)
        return lm_head.apply_linear(x, None)

    def reference(self, x: torch.Tensor, lm_head: Any, plan: VerifyHeadPlan) -> torch.Tensor:
        """bf16(x @ W^T) accumulated in fp32; ``plan`` only chooses the kernel."""
        return (x.float() @ lm_head.weight.float().t()).to(torch.bfloat16)

    def is_valid(self, x: torch.Tensor, lm_head: Any, plan: VerifyHeadPlan) -> None:
        """The placed copy holds the head's weight at the time it was built: a head whose weight changed since (an
        in-place refit before the ModelCore rebuilt its plan) would be answered from the old values."""
        if plan.placed is not None:
            assert getattr(plan.placed, "source", lm_head.weight) is lm_head.weight, (
                "the placed copy is not of this head's weight"
            )
            version = getattr(plan.placed, "version", None)
            assert version is None or version == lm_head.weight._version, (
                "the head's weight changed since its placed copy was built"
            )


m3_verify_head = M3VerifyHead()
