# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict acceptance of uniform-width speculative drafts (Triton)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.speculative.spec_tail_kernels import strict_accept as _strict_accept

from .._op import Arch, Cell, OpWrapper


class StrictAccept(OpWrapper):
    """Return ``(accepted_tokens [B, K + 1], num_accepted_tokens [B])`` int32 from sampled
    ``target_tokens [num_contexts + num_gens * (K + 1)]`` and ``draft_tokens [num_gens, K]``.

    Context rows accept 1 token (column 0 defined); generation rows copy ``K + 1`` target tokens
    and count ``1 +`` leading matching draft tokens.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="pure generation decode verify, K=4 (DFlash2 w5), 64 requests",
            spec=dict(num_contexts=0, num_gens=64, draft_len=4),
        ),
        Cell(
            why="mixed context + generation verify with strided draft buffer, K=7",
            spec=dict(num_contexts=3, num_gens=9, draft_len=7, draft_width=10),
        ),
        Cell(
            why="wide batch across 128-row Triton block boundary, 2 contexts + 130 generations, K=7",
            spec=dict(num_contexts=2, num_gens=130, draft_len=7),
        ),
    )

    note = """
    Wraps ``tensorrt_llm._torch.speculative.spec_tail_kernels.strict_accept``. Requires contiguous
    1-D integer ``target_tokens`` of length >= ``num_contexts + num_gens * (K + 1)`` and 2-D
    integer ``draft_tokens`` with ``shape[0] >= num_gens``.
    """

    def __call__(
        self,
        target_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _strict_accept(target_tokens, draft_tokens, num_contexts, batch_size)

    def reference(
        self,
        target_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_gens = batch_size - num_contexts
        draft_len = draft_tokens.shape[-1]
        device = target_tokens.device
        accepted = torch.zeros((batch_size, draft_len + 1), dtype=torch.int32, device=device)
        num_accepted = torch.ones((batch_size,), dtype=torch.int32, device=device)
        if num_contexts:
            accepted[:num_contexts, 0] = target_tokens[:num_contexts].to(torch.int32)
        if num_gens:
            gen = (
                target_tokens[num_contexts : num_contexts + num_gens * (draft_len + 1)]
                .reshape(num_gens, draft_len + 1)
                .to(torch.int32)
            )
            accepted[num_contexts:] = gen
            matches = (draft_tokens[:num_gens].to(torch.int32) == gen[:, :draft_len]).to(
                torch.int32
            )
            num_accepted[num_contexts:] += torch.cumprod(matches, dim=1).sum(dim=1).to(torch.int32)
        return accepted, num_accepted

    def is_valid(
        self,
        target_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
    ) -> None:
        assert 0 <= num_contexts <= batch_size, (
            f"requires 0 <= num_contexts ({num_contexts}) <= batch_size ({batch_size})"
        )
        num_gens = batch_size - num_contexts
        assert draft_tokens.dim() == 2 and draft_tokens.shape[1] >= 1
        width = draft_tokens.shape[-1] + 1
        assert target_tokens.dim() == 1 and target_tokens.is_contiguous(), (
            "target_tokens must be contiguous 1-D"
        )
        need = num_contexts + num_gens * width
        assert target_tokens.numel() >= need, (
            f"target_tokens has {target_tokens.numel()} elements, needs {need}"
        )
        assert draft_tokens.shape[0] >= num_gens, (
            f"draft_tokens has {draft_tokens.shape[0]} rows, needs >= {num_gens}"
        )


strict_accept = StrictAccept()
