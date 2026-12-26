# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Token sampling from logits via FlashInfer (`sample_from_logits_op`)."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as flashinfer_sampling

from .._op import Arch, Cell, OpWrapper
from .compute_probs_from_logits import filtered_probs


class SampleFromLogitsOp(OpWrapper):
    """`[rows]` int32 token IDs sampled per row via FlashInfer top-k mask, softmax, and sampling.

    With `seed` and `offset` (CUDA int64 `[rows]` Philox RNG state), sampling is deterministic
    and CUDA-graph capturable; when both are `None`, draws from PyTorch's default generator.

    Fusion boundary: optional top-k masking, temperature softmax, and optional top-p sampling.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="NO_TOPK: top_p=0.95 at T=1.0 with Philox seed/offset, 40 rows",
            spec=dict(rows=40, vocab=32768, temperature=1.0, top_k=None, top_p=0.95, greedy_rows=0),
        ),
        Cell(
            why="NO_TOPP: top_k=20 at T=0.6 with Philox seed/offset, 40 rows",
            spec=dict(rows=40, vocab=32768, temperature=0.6, top_k=20, top_p=None, greedy_rows=0),
        ),
        Cell(
            why="NO_TOPK_NO_TOPP: plain temperature softmax sampling with greedy-sentinel rows (T=1e-5)",
            spec=dict(rows=32, vocab=4096, temperature=1.0, top_k=None, top_p=None, greedy_rows=4),
        ),
        Cell(
            why="combined top_k=32 and top_p=0.9 at T=0.8",
            spec=dict(rows=64, vocab=8192, temperature=0.8, top_k=32, top_p=0.9, greedy_rows=4),
        ),
    )

    note = """
    Requires FlashInfer (`IS_FLASHINFER_AVAILABLE`). `reference` returns the `[rows, vocab]`
    filtered probability distribution (`filtered_probs`) that each row's token is drawn from,
    since stochastic Philox draws have no deterministic closed form; tests verify support,
    greedy argmax, reproducibility under fixed `(seed, offset)`, and empirical draw TV distance.

    Silent hazards guarded in `is_valid`:
    - non-positive `temperatures`
    - non-positive `top_p`
    - short `temperatures` / `top_k` / `top_p`
    """

    def __call__(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: Optional[torch.Tensor] = None,
        top_p: Optional[torch.Tensor] = None,
        seed: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return flashinfer_sampling.sample_from_logits_op(
            logits, temperatures, top_k, top_p, seed=seed, offset=offset
        )

    def reference(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: Optional[torch.Tensor] = None,
        top_p: Optional[torch.Tensor] = None,
        seed: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """`[rows, vocab]` fp32 distribution each row's token is drawn from (`seed`/`offset` ignored)."""
        return filtered_probs(logits, temperatures, top_k, top_p)

    def is_valid(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: Optional[torch.Tensor] = None,
        top_p: Optional[torch.Tensor] = None,
        seed: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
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


sample_from_logits_op = SampleFromLogitsOp()
