# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused strict acceptance + optional forced-acceptance override in one persistent Triton launch."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.speculative.fused_accept import MAX_DRAFT_LEN
from tensorrt_llm._torch.speculative.fused_accept import fused_strict_accept as _fused_strict_accept

from .._op import Arch, Cell, OpWrapper
from .strict_accept import strict_accept as _strict_accept_op


class FusedStrictAccept(OpWrapper):
    """Single-launch persistent Triton strict acceptance (``fused_accept.fused_strict_accept``)
    with optional forced acceptance-length override ``force``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="natural generation verify K=6, 64 requests",
            spec=dict(num_contexts=0, num_gens=64, draft_len=6, force=None),
        ),
        Cell(
            why="mixed step with deterministic forced acceptance base=3",
            spec=dict(num_contexts=2, num_gens=8, draft_len=6, force=3),
        ),
        Cell(
            why="context-only step (num_gens=0, K=4)",
            spec=dict(num_contexts=4, num_gens=0, draft_len=4, force=None),
        ),
    )

    note = f"""
    Wraps ``tensorrt_llm._torch.speculative.fused_accept.fused_strict_accept``. Supports
    ``draft_len <= {MAX_DRAFT_LEN}`` and optional forced acceptance tuple ``force``.
    """

    def __call__(
        self,
        target_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        force: Optional[tuple] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _fused_strict_accept(target_tokens, draft_tokens, num_contexts, batch_size, force)

    def reference(
        self,
        target_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        force: Optional[tuple] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        accepted, num_accepted = _strict_accept_op.reference(
            target_tokens, draft_tokens, num_contexts, batch_size
        )
        if force is not None and batch_size > num_contexts:
            base_total, max_total, frac = int(force[0]), int(force[1]), float(force[2])
            if frac == 0.0 or base_total == max_total:
                k = draft_tokens.shape[-1]
                num_accepted[num_contexts:] = max(1, min(base_total, k + 1))
        return accepted, num_accepted

    def is_valid(
        self,
        target_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        force: Optional[tuple] = None,
    ) -> None:
        if force is not None:
            base_total, max_total, frac = int(force[0]), int(force[1]), float(force[2])
            assert frac == 0.0 or base_total == max_total, (
                "stochastic forced acceptance (frac > 0 with base_total < max_total) is excluded "
                "from deterministic catalog validation"
            )
        _strict_accept_op.is_valid(target_tokens, draft_tokens, num_contexts, batch_size)
        k = draft_tokens.shape[-1]
        assert k <= MAX_DRAFT_LEN, f"draft_len {k} exceeds MAX_DRAFT_LEN={MAX_DRAFT_LEN}"


fused_strict_accept = FusedStrictAccept()
