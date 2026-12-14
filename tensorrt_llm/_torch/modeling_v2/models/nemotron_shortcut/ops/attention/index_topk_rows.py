# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic causal top-k selection from caller-owned FP32 index scores."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.archs import SERVED_ARCHS


class IndexTopkRows(OpWrapper):
    """Keep the best causal positions, sorted by position; cutoff ties prefer earlier keys."""

    ARCHS = SERVED_ARCHS
    CELLS = (
        Cell(
            why="long and short rows sharing a padded score buffer",
            spec=dict(width=520, topk=512, lengths=(519, 7)),
        ),
        Cell(
            why="checkpoint top-k with cutoff ties and a nonaligned history width",
            spec=dict(width=2813, topk=2048, lengths=(2813, 5)),
        ),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_run_prefill

        selfsampling_topk_run_prefill(
            logits,
            torch.zeros_like(lengths),
            lengths,
            indices,
            deterministic=True,
            sorting="ascending",
        )
        return indices

    def reference(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        result = torch.full_like(indices, -1)
        topk = indices.shape[1]
        for row, length in enumerate(lengths.tolist()):
            positions = torch.arange(length, device=logits.device)
            selected = (
                positions
                if length <= topk
                else logits[row, :length].argsort(descending=True, stable=True)[:topk].sort().values
            )
            result[row, : selected.numel()] = selected.int()
        return result

    def is_valid(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
    ) -> None:
        assert logits.dtype == torch.float32 and logits.stride(1) == 1
        assert logits.stride(0) % 4 == 0, "Top-k scores require 16-byte-aligned rows"
        assert lengths.dtype == torch.int32 and lengths.is_contiguous()
        assert indices.dtype == torch.int32 and indices.is_contiguous()
        assert indices.shape[0] == logits.shape[0] == lengths.numel()
        assert indices.shape[1] % 4 == 0 and indices.shape[1] <= logits.shape[1]


index_topk_rows = IndexTopkRows()
