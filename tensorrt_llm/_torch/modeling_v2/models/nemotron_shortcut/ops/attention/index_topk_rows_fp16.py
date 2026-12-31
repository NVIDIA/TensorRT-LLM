# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast causal top-k selection from caller-owned FP16 index scores."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .index_topk_rows import zero_row_starts


class IndexTopkRowsFp16(OpWrapper):
    """Select the top-k causal positions from FP16 index logits."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="long and short rows sharing a padded FP16 score buffer",
            spec=dict(width=520, topk=512, lengths=(519, 7), sorting=None),
        ),
        Cell(
            why="ascending sorted FP16 selection for direct sparse attention",
            spec=dict(width=2813, topk=2048, lengths=(2813, 5), sorting="ascending"),
        ),
        Cell(
            why="nonzero row_starts short and long windows unsorted",
            spec=dict(width=544, topk=512, lengths=(10, 540), row_starts=(8, 16), sorting=None),
        ),
        Cell(
            why="nonzero row_starts short and long windows ascending",
            spec=dict(
                width=544, topk=512, lengths=(10, 540), row_starts=(8, 16), sorting="ascending"
            ),
        ),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
        *,
        row_starts: torch.Tensor | None = None,
        sorting: str | None = None,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_run_prefill

        starts = (
            zero_row_starts(lengths.numel(), lengths.device) if row_starts is None else row_starts
        )
        # FP16 prefill top-k supports only deterministic=False, sorting=None; sort ascending
        # in-place when requested while keeping -1 tail pads at the end of each row.
        selfsampling_topk_run_prefill(
            logits,
            starts,
            lengths,
            indices,
            deterministic=False,
            sorting=None,
        )
        if sorting == "ascending":
            sentinel = torch.iinfo(torch.int32).max
            sorted_idx = indices.masked_fill(indices < 0, sentinel).sort(dim=1).values
            indices.copy_(sorted_idx.masked_fill_(sorted_idx == sentinel, -1))
        return indices

    def reference(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
        *,
        row_starts: torch.Tensor | None = None,
        sorting: str | None = None,
    ) -> torch.Tensor:
        result = torch.full_like(indices, -1)
        topk = indices.shape[1]
        for row, length in enumerate(lengths.tolist()):
            start = 0 if row_starts is None else int(row_starts[row].item())
            count = max(0, length - start)
            if count <= topk:
                selected = torch.arange(count, device=logits.device)
            else:
                selected = (
                    logits[row, start:length].float().argsort(descending=True, stable=True)[:topk]
                )
                if sorting == "ascending":
                    selected = selected.sort().values
            result[row, : selected.numel()] = selected.int()
        return result

    def is_valid(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
        *,
        row_starts: torch.Tensor | None = None,
        sorting: str | None = None,
    ) -> None:
        assert logits.dtype == torch.float16 and logits.stride(1) == 1
        assert logits.stride(0) % 8 == 0, "FP16 top-k scores require 16-byte-aligned rows"
        assert lengths.dtype == torch.int32 and lengths.is_contiguous()
        assert indices.dtype == torch.int32 and indices.is_contiguous()
        assert indices.shape[0] == logits.shape[0] == lengths.numel()
        assert (
            indices.shape[1] >= 8
            and indices.shape[1] % 4 == 0
            and indices.shape[1] <= logits.shape[1]
        )
        if row_starts is not None:
            assert (
                row_starts.dtype == torch.int32
                and row_starts.is_contiguous()
                and row_starts.numel() == lengths.numel()
            )
        assert sorting in (None, "ascending")


index_topk_rows_fp16 = IndexTopkRowsFp16()
