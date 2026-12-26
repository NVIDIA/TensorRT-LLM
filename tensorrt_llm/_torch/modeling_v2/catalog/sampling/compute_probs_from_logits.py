# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Filtered target probabilities via FlashInfer (`compute_probs_from_logits`)."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as flashinfer_sampling

from .._op import Arch, Cell, OpWrapper


def _renorm(probs: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    kept = torch.where(keep, probs, torch.zeros_like(probs))
    return kept / kept.sum(dim=-1, keepdim=True)


def filtered_probs(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: Optional[torch.Tensor],
    top_p: Optional[torch.Tensor],
) -> torch.Tensor:
    """`[rows, vocab]` fp32: `softmax(logits / T)` restricted to `top_k` and renormalized over `top_p`."""
    rows, vocab = logits.shape
    t = temperatures[:rows].float().view(rows, 1)
    probs = torch.softmax(logits.float() / t, dim=-1)
    if top_k is not None or top_p is not None:
        sorted_probs, order = torch.sort(probs, dim=-1, descending=True, stable=True)
        rank = torch.arange(vocab, device=logits.device).view(1, vocab)
        keep_sorted = torch.ones_like(sorted_probs, dtype=torch.bool)
        if top_k is not None:
            k = top_k[:rows].to(torch.int64).view(rows, 1)
            enabled = (k > 0) & (k < vocab)
            keep_sorted = keep_sorted & (~enabled | (rank < k))
            sorted_probs = _renorm(sorted_probs, keep_sorted)
        if top_p is not None:
            p = top_p[:rows].float().view(rows, 1)
            exclusive = sorted_probs.cumsum(dim=-1) - sorted_probs
            keep_sorted = keep_sorted & ((p >= 1) | (exclusive < p))
            sorted_probs = _renorm(sorted_probs, keep_sorted)
        probs = torch.zeros_like(probs).scatter_(1, order, sorted_probs)
    return probs


class ComputeProbsFromLogits(OpWrapper):
    """`[rows, vocab]` float32 target probabilities via FlashInfer top-k mask, softmax, and top-p renorm.

    Each row computes `softmax(logits / temperatures)`, optionally keeping only `top_k` largest
    logits (values `<= 0` or `>= vocab` are sanitized to `vocab`, disabling top-k for that row)
    and optionally renormalizing to the `top_p` nucleus (`top_p >= 1.0` leaves the row unfiltered).
    Passing `None` for `top_k` or `top_p` skips that filter kernel across all rows.

    Fusion boundary: logits filtering, temperature scaling, softmax, and nucleus renormalization.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="NO_TOPK: verify batch 40 rows at T=1.0, top_p=0.95",
            spec=dict(rows=40, vocab=32768, temperature=1.0, top_k=None, top_p=0.95, mixed=False),
        ),
        Cell(
            why="NO_TOPP: top_k=20 at T=0.6 with large vocab 163840",
            spec=dict(rows=40, vocab=163840, temperature=0.6, top_k=20, top_p=None, mixed=False),
        ),
        Cell(
            why="NO_TOPK_NO_TOPP: plain temperature softmax at T=0.8",
            spec=dict(rows=64, vocab=32768, temperature=0.8, top_k=None, top_p=None, mixed=False),
        ),
        Cell(
            why="mixed batch: per-row top_k sentinels (0 / INT32_MAX) and top_p=1.0 alongside active filters",
            spec=dict(rows=72, vocab=32768, temperature=0.7, top_k=50, top_p=0.9, mixed=True),
        ),
    )

    note = """
    Requires FlashInfer (`IS_FLASHINFER_AVAILABLE`). Wrapped with `torch.compile(options={"max-autotune": True})`
    around FlashInfer's `top_k_mask_logits`, `softmax`, and `top_p_renorm_probs`. Ties or boundary
    cutoffs in `top_p` can differ slightly from the reference; compare per-row L1 distance.

    Silent hazards guarded in `is_valid`:
    - non-positive `temperatures` divide by zero or invert logit ordering
    - non-positive `top_p` collapses nucleus renormalization
    - per-row `temperatures` / `top_k` / `top_p` shorter than `logits.shape[0]`
    """

    def __call__(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: Optional[torch.Tensor],
        top_p: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return flashinfer_sampling.compute_probs_from_logits(logits, temperatures, top_k, top_p)

    def reference(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: Optional[torch.Tensor],
        top_p: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """fp32 filtered probability distribution (`filtered_probs`)."""
        return filtered_probs(logits, temperatures, top_k, top_p)

    def is_valid(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: Optional[torch.Tensor],
        top_p: Optional[torch.Tensor],
    ) -> None:
        rows = logits.shape[0]
        assert temperatures.shape[0] >= rows, "temperatures length must be >= logits.shape[0]"
        if rows > 0:
            assert bool((temperatures[:rows] > 0).all()), "temperatures must be strictly positive"
        if top_k is not None:
            assert top_k.shape[0] >= rows, "top_k length must be >= logits.shape[0]"
        if top_p is not None:
            assert top_p.shape[0] >= rows, "top_p length must be >= logits.shape[0]"
            if rows > 0:
                assert bool((top_p[:rows] > 0).all()), "top_p must be strictly positive"


compute_probs_from_logits = ComputeProbsFromLogits()
