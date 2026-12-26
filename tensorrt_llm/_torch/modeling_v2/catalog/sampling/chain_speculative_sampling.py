# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lossless chain speculative rejection sampling via `trtllm::chain_speculative_sampling`."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class ChainSpeculativeSampling(OpWrapper):
    """Verify draft tokens against target distributions and sample a corrected/bonus token.

    Given `draft_probs` (`[batch, num_draft, vocab]` fp32), `draft_token_ids`
    (`[batch, num_draft]` int32), `target_probs` (`[batch, num_draft + 1, vocab]` fp32),
    and per-request Philox `(seed, offset)` (`[batch]` int64), returns
    `(output_token_ids [batch, num_draft + 1] int32, output_num_tokens [batch] int32)` where
    `1 <= output_num_tokens[b] <= num_draft + 1`, `output_token_ids[b, :n - 1] == draft_token_ids[b, :n - 1]`,
    `output_token_ids[b, n - 1]` is the corrected or bonus token, and `output_token_ids[b, n:] == -1`.

    Fusion boundary: chain rejection sampling and Philox RNG progression only.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="small batch decode verification, num_draft=4, vocab=4096 (vectorized)",
            spec=dict(batch=8, num_draft=4, vocab=4096, mode="random"),
        ),
        Cell(
            why="unaligned scalar vocab=1001, num_draft=7",
            spec=dict(batch=16, num_draft=7, vocab=1001, mode="random"),
        ),
        Cell(
            why="exact draft-target match: every draft token accepted and bonus token emitted",
            spec=dict(batch=32, num_draft=3, vocab=128, mode="exact_match"),
        ),
        Cell(
            why="long draft sequence (>32 draws per row): num_draft=40",
            spec=dict(batch=8, num_draft=40, vocab=128, mode="exact_match"),
        ),
    )

    note = """
    Preconditions enforced by `chainSpeculativeSamplingOp.cpp`: CUDA contiguous fp32
    `draft_probs` `[B, D, V]` and `target_probs` `[B, D+1, V]`, contiguous int32
    `draft_token_ids` `[B, D]`, contiguous int64 `seed` and `offset` `[B]`.

    `reference` returns `(step_accept_probs [B, D], expected_num_tokens [B], first_token_probs [B, V])`
    in fp32, giving exact lossless analytical invariants because stochastic Philox kernel
    draws have no closed-form token match.

    Silent hazards guarded in `is_valid`:
    - `draft_token_ids` outside `[0, vocab)` indexes `draft_probs` / `target_probs` out of bounds
    """

    def __call__(
        self,
        draft_probs: torch.Tensor,
        draft_token_ids: torch.Tensor,
        target_probs: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.chain_speculative_sampling(
            draft_probs, draft_token_ids, target_probs, seed, offset
        )

    def reference(
        self,
        draft_probs: torch.Tensor,
        draft_token_ids: torch.Tensor,
        target_probs: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact analytical `(step_accept_probs, expected_num_tokens, first_token_probs)`."""
        batch, num_draft, _ = draft_probs.shape
        ids = draft_token_ids.long().unsqueeze(-1)
        q = draft_probs.gather(-1, ids).squeeze(-1)
        p = target_probs[:, :num_draft].gather(-1, ids).squeeze(-1)
        alpha = torch.where(q > 0, (p / q).clamp(max=1.0), torch.zeros_like(q))
        prefix_accept = torch.cumprod(alpha, dim=-1)
        expected_num_tokens = torch.ones(batch, dtype=torch.float32, device=draft_probs.device)
        if num_draft > 0:
            expected_num_tokens = expected_num_tokens + prefix_accept.sum(dim=-1)
        return alpha, expected_num_tokens, target_probs[:, 0]

    def is_valid(
        self,
        draft_probs: torch.Tensor,
        draft_token_ids: torch.Tensor,
        target_probs: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
    ) -> None:
        vocab = draft_probs.shape[-1]
        if draft_token_ids.numel() > 0:
            tmin, tmax = int(draft_token_ids.min()), int(draft_token_ids.max())
            assert 0 <= tmin and tmax < vocab, (
                f"draft_token_ids [{tmin}, {tmax}] outside [0, {vocab})"
            )


chain_speculative_sampling = ChainSpeculativeSampling()
