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
from .ergo_qk_norm import ergo_qk_norm, ergo_qk_norm_append
from .verify_kv_append import check_verify_kv_append, verify_kv_append_reference

if TYPE_CHECKING:
    from ...cache_layout import GlobalAttentionMetadata


class PagedGlobalVerify(OpWrapper):
    """Normalize q and k, append BF16 K/V to unit-scale E4M3 pages and attend over them with BF16
    queries. `qk_norm` holds the layer's `[2, head_dim]` FP32 q/k norm weights and eps."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="single-token split read across pages beside an inactive lane",
            spec={"width": 1, "lengths": (521, 0, 1)},
        ),
        Cell(why="two requests cross different physical pages", spec={"lengths": (35, 65)}),
        Cell(why="inactive graph lane beside a full verify block", spec={"lengths": (0, 9)}),
        Cell(why="all TP8 verification lanes are padding", spec={"lengths": (0, 0, 0)}),
        Cell(
            why="the first and fourth requests' last contributors continue into the next request",
            spec={"lengths": (100000, 0, 9, 80000, 120000)},
        ),
        Cell(
            why="continuing contributors with the longest request first",
            spec={"lengths": (120000, 0, 9, 90000, 60000)},
        ),
        Cell(
            why="sixteen requests at a TEP8 generation capacity of 16: eight of them continue",
            spec={"lengths": (40000,) * 16},
        ),
        Cell(
            why="every CTA ends within the next request's setup charge",
            spec={"lengths": (6000, 0, 9, 3100, 5000)},
        ),
        Cell(
            why="one long request has a merging CTA for every half row",
            spec={"lengths": (173000,)},
        ),
        Cell(
            why="one long single-token request has a merging CTA for every half row",
            spec={"width": 1, "lengths": (173000,)},
        ),
        Cell(
            why="short requests of two to five contributors borrow mergers from the longest",
            spec={"lengths": (60000, 2000, 3000, 4000, 30000, 1500)},
        ),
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
        qk_norm: tuple[torch.Tensor, float],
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
        weight, eps = qk_norm
        ergo_qk_norm_append(
            qkv, weight, eps, HEADS, pages, table, lengths, width=width, enable_pdl=enable_pdl
        )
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
        qk_norm: tuple[torch.Tensor, float],
        width: int = QUERY_ROWS,
        enable_pdl: bool = False,
    ) -> torch.Tensor:
        """Normalize q and k, append to a private pool, then compute bottom-right causal
        attention in FP64."""
        qkv = ergo_qk_norm.reference(qkv, qk_norm[0], qk_norm[1], HEADS, 1, HEAD_DIM)
        state = verify_kv_append_reference(qkv, pages, table, lengths, width=width)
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
        qk_norm: tuple[torch.Tensor, float],
        width: int = QUERY_ROWS,
        enable_pdl: bool = False,
    ) -> None:
        check_verify_kv_append(qkv, pages, table, lengths, width=width)
        ergo_qk_norm.is_valid(qkv, qk_norm[0], qk_norm[1], HEADS, 1, HEAD_DIM)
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
        qk_norm: tuple[torch.Tensor, float] | None = None,
    ) -> torch.Tensor:
        """`qk_norm`: the layer's q/k norm, which the append's launch applies first."""
        batch = metadata.num_seqs
        if (
            metadata.num_contexts
            or rows_per_generation not in (1, QUERY_ROWS)
            or not 0 < batch <= self.plan.max_batch
            or metadata.is_spec_dec_tree
            or metadata.effective_beam_width != 1
        ):
            raise ValueError("No TP8 FP32-partial tactic for this generation step")
        if qk_norm is None:
            raise ValueError("TP8 verification normalizes q and k in its KV append launch")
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
            qk_norm=qk_norm,
            width=rows_per_generation,
            enable_pdl=self.enable_pdl,
        )
