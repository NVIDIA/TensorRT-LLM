# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Global attention on a TP8 rank for single-token and full linear verify steps."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.paged_verify_launch import HEAD_DIM, HEADS, PAGE, QUERY_ROWS, VerifyPlan
from .verify_kv_append import verify_kv_append

if TYPE_CHECKING:
    from ...cache_layout import GlobalAttentionMetadata


class PagedGlobalVerify(OpWrapper):
    """Append BF16 K/V to unit-scale E4M3 pages and attend over them with BF16 queries."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="single-token split read across pages beside an inactive lane",
            spec={"width": 1, "lengths": (521, 0, 1)},
        ),
        Cell(why="two requests cross different physical pages", spec={"lengths": (35, 65)}),
        Cell(why="inactive graph lane beside a full verify block", spec={"lengths": (0, 9)}),
        Cell(why="all TP8 verification lanes are padding", spec={"lengths": (0, 0, 0)}),
    )

    def __call__(
        self,
        plan: VerifyPlan,
        qkv: torch.Tensor,
        out: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        *,
        width: int = QUERY_ROWS,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        rows = lengths.numel() * width
        if (
            width not in (1, QUERY_ROWS)
            or qkv.shape != (rows, (HEADS + 2) * HEAD_DIM)
            or qkv.stride(1) != 1
            or qkv.stride(0) < qkv.size(1)
            or out.shape != (rows, HEADS * HEAD_DIM)
        ):
            raise ValueError("Verify needs a fused BF16 Q/K/V projection and one output per row")
        q = qkv[:, : HEADS * HEAD_DIM].unflatten(1, (HEADS, HEAD_DIM))
        # Validate the operands and bind the read before launching anything that mutates the cache.
        read = plan.bind(
            q,
            pages,
            out.unflatten(1, (HEADS, HEAD_DIM)),
            table,
            lengths,
            HEAD_DIM**-0.5,
            width=width,
        )
        verify_kv_append(qkv, pages, table, lengths, width=width, enable_pdl=enable_pdl)
        read()
        return out

    def reference(
        self,
        plan: VerifyPlan,
        qkv: torch.Tensor,
        out: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        *,
        width: int = QUERY_ROWS,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        """Append to a private pool, then compute bottom-right causal attention in FP64."""
        state = verify_kv_append.reference(qkv, pages, table, lengths, width=width)
        result = torch.zeros_like(out)
        for r, n in enumerate(lengths.tolist()):
            if not n:
                continue
            indices = table[r, :, : math.ceil(n / PAGE)].long()
            k, v = (
                state.view(torch.uint8)
                .index_select(0, ids)
                .view(state.dtype)
                .reshape(-1, HEAD_DIM)[:n]
                .double()
                for ids in indices
            )
            for row in range(width):
                visible = n - width + row + 1
                i = r * width + row
                q = qkv[i, : HEADS * HEAD_DIM].view(HEADS, HEAD_DIM).double()
                score = (q @ k[:visible].T) * HEAD_DIM**-0.5
                result[i] = (score.softmax(dim=-1) @ v[:visible]).flatten()
        return result

    def is_valid(
        self,
        plan: VerifyPlan,
        qkv: torch.Tensor,
        out: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        *,
        width: int = QUERY_ROWS,
        enable_pdl: bool = False,
    ) -> None:
        verify_kv_append.is_valid(qkv, pages, table, lengths, width=width)
        assert plan.partials.dtype == torch.float32 and plan.counters.dtype == torch.int32
        assert plan.partials.device == plan.counters.device == qkv.device
        assert out.untyped_storage().data_ptr() != qkv.untyped_storage().data_ptr()


paged_global_verify = PagedGlobalVerify()


@dataclass(frozen=True)
class GlobalVerifyStep:
    """Select only prepared FP32-partial tactics for a linear generation step."""

    plan: VerifyPlan
    # The append releases the attention grid early to stage old pages during it.
    enable_pdl: bool

    def __call__(
        self,
        qkv: torch.Tensor,
        out: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
        metadata: GlobalAttentionMetadata,
        rows_per_generation: int,
    ) -> torch.Tensor:
        batch = metadata.num_seqs
        if (
            metadata.num_contexts
            or rows_per_generation not in (1, QUERY_ROWS)
            or not 0 < batch <= self.plan.max_batch
            or metadata.is_spec_dec_tree
            or metadata.effective_beam_width != 1
        ):
            raise ValueError("No TP8 FP32-partial tactic for this generation step")
        lengths = metadata.kv_lens_cuda_runtime[:batch]
        if lengths.numel() != batch or table.size(0) < batch:
            raise ValueError("Missing active request lengths or page table rows")
        return paged_global_verify(
            self.plan,
            qkv,
            out,
            pages,
            table[:batch],
            lengths,
            width=rows_per_generation,
            enable_pdl=self.enable_pdl,
        )
