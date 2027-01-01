# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A MegaMoE launch whose polled top-k reduce is left to its consumer (SM107 generation-phase kernel,
`cute_dsl_megamoe_nvfp4(..., topk_reduce=False)`), and that reduce as an op for the consumers that do not fold it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


@dataclass
class MegaMoePolledRows:
    """``cells`` [M, top_k, H]: the bucket's self-validating combine plane (inverted BF16 bits, 0 = not arrived; slots
    routed outside ``[0, num_experts)`` stay unwritten), read and cleared by one consumer before the next launch."""

    cells: torch.Tensor
    topk_ids: torch.Tensor
    num_experts: int
    output: torch.Tensor
    shared: Optional[torch.Tensor] = None

    @property
    def shape(self) -> torch.Size:
        return self.output.shape

    def finalize(self) -> torch.Tensor:
        """The launch's own reduce into ``output``, plus ``shared`` (one FP32 add and one rounding)."""
        megamoe_polled_reduce(self.cells, self.topk_ids, self.num_experts, self.output)
        if self.shared is None:
            return self.output
        return torch.add(self.output, self.shared).to(self.output.dtype)


class MegaMoePolledReduce(OpWrapper):
    """The polled top-k reduce of an SM107 generation-phase MegaMoE launch (``topk_reduce=False``): each token's routed
    cells awaited, decoded and summed in top-k order in FP32 into ``output``, every cell read zeroed."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="DeepSeek-V4.1-Flash decode rows (H 5120, top-6) with dropped (padding) slots",
            spec=dict(rows=255, top_k=6, hidden=5120, num_experts=384, dropped=0.05),
        ),
        Cell(
            why="a single row",
            spec=dict(rows=1, top_k=6, hidden=5120, num_experts=384, dropped=0.0),
        ),
    )

    def __call__(
        self, cells: torch.Tensor, topk_ids: torch.Tensor, num_experts: int, output: torch.Tensor
    ) -> torch.Tensor:
        from tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op import (
            run_megamoe_polled_reduce,
        )

        run_megamoe_polled_reduce(cells, topk_ids, int(num_experts), output)
        return output

    def reference(
        self, cells: torch.Tensor, topk_ids: torch.Tensor, num_experts: int, output=None
    ) -> torch.Tensor:
        """The sum of the routed slots' decoded cells in top-k order, in FP32, rounded once to BF16."""
        values = (cells.view(torch.int16) ^ -1).view(torch.bfloat16).float()
        routed = (topk_ids >= 0) & (topk_ids < num_experts)
        acc = torch.zeros(cells.shape[0], cells.shape[2], dtype=torch.float32, device=cells.device)
        for k in range(cells.shape[1]):
            acc = acc + torch.where(
                routed[:, k, None], values[:, k], torch.zeros_like(values[:, k])
            )
        return acc.to(torch.bfloat16)

    def is_valid(
        self, cells: torch.Tensor, topk_ids: torch.Tensor, num_experts: int, output: torch.Tensor
    ) -> None:
        rows, top_k, hidden = cells.shape
        assert cells.dtype == torch.bfloat16 and output.dtype == torch.bfloat16
        assert topk_ids.dtype == torch.int32 and topk_ids.shape == (rows, top_k) and top_k <= 31
        assert output.shape == (rows, hidden) and hidden % 8 == 0
        assert num_experts > 0
        assert output.is_contiguous() and topk_ids.is_contiguous()


megamoe_polled_reduce = MegaMoePolledReduce()
