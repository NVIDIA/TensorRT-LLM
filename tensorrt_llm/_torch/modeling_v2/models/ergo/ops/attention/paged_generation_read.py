# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the generation suffix of a TP4 or TP8 mixed step after its KV append."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels import paged_tp4
from ...kernels.paged_tp4 import GROUP, KV_HEADS
from ...kernels.paged_verify_launch import (
    HEAD_DIM,
    MAX_UNITS,
    PAGE,
    PARTIAL_WORDS,
    QUERY_ROWS,
    VerifyPlan,
)
from .paged_context_read import ContextReadPlan


@dataclass(frozen=True)
class GenerationReadPlan:
    """The two linear DSpark tactics share the context worker's stream-ordered workspace."""

    single: Callable
    verify: Callable
    partials: torch.Tensor
    counters: torch.Tensor

    @classmethod
    def prepare(cls, context: ContextReadPlan, *, enable_pdl: bool) -> GenerationReadPlan:
        from cuda.bindings import driver

        partials, counters = context.partials, context.counters
        device = partials.device
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(
                device
            ) != (10, 3):
                raise RuntimeError("Prepare generation attention on SM103 before capture")
            ctas = torch.cuda.get_device_properties(device).multi_processor_count
            if (
                partials.dtype != torch.float32
                or not partials.is_contiguous()
                or partials.data_ptr() % 16
                or partials.numel() < (ctas + MAX_UNITS - 1) * QUERY_ROWS * GROUP * PARTIAL_WORDS
                or counters.device != device
                or not counters.is_contiguous()
                or counters.dtype != torch.int32
                or counters.numel() < 2 * MAX_UNITS
            ):
                raise ValueError(
                    "Insufficient FP32 partials or arrival counters for a TP4 generation batch"
                )
            stream = driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
            single = paged_tp4.compile_read(1, ctas, stream, pdl=enable_pdl)
            verify = paged_tp4.compile_read(
                QUERY_ROWS, ctas, stream, pdl=enable_pdl, compensate_pv=True
            )
            return cls(single, verify, partials, counters)

    def bind(self, width: int, lengths: torch.Tensor) -> Callable:
        if (
            width not in (1, QUERY_ROWS)
            or lengths.ndim != 1
            or not 0 < lengths.numel() * KV_HEADS <= MAX_UNITS
            or lengths.dtype != torch.int32
            or not lengths.is_contiguous()
            or lengths.device != self.partials.device
        ):
            raise ValueError("No TP4 FP32-partial tactic for these generation requests")

        def read(
            q: torch.Tensor, out: torch.Tensor, pages: torch.Tensor, table: torch.Tensor
        ) -> None:
            paged_generation_read(self, width, q, out, pages, table, lengths)

        return read


class PagedGenerationRead(OpWrapper):
    """Read E4M3 pages for bottom-right causal BF16 queries without updating the cache.

    The TP4 plan reads two KV heads per rank and the TP8 plan reads one.
    Both group eight query heads per KV head. A zero-length lane emits zero.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="one new token with disjoint K/V pages", spec={"width": 1, "lengths": (33, 65)}),
        Cell(
            why="all TP4 single-token lanes are padding",
            spec={"width": 1, "lengths": (0, 0)},
        ),
        Cell(
            why="verify beside an inactive lane and ragged prefix",
            spec={"width": 9, "lengths": (0, 35, 9)},
        ),
        Cell(
            why="verify over full probability tiles, partial tiles and an FP32 split merge",
            spec={"width": 9, "lengths": (521, 137)},
        ),
        Cell(
            why="TP8 one-token suffix with an inactive lane and a page boundary",
            spec={"width": 1, "lengths": (0, 32, 33), "kv_heads": 1},
        ),
        Cell(
            why="TP8 verification suffix with a partial page and an inactive lane",
            spec={"width": 9, "lengths": (35, 0, 521), "kv_heads": 1},
        ),
    )

    def __call__(
        self,
        plan: GenerationReadPlan | VerifyPlan,
        width: int,
        q: torch.Tensor,
        out: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(plan, VerifyPlan):
            return plan.bind(q, pages, out, table, lengths, HEAD_DIM**-0.5, width=width)()

        from cuda.bindings import driver

        batch = lengths.numel()
        if (
            width not in (1, QUERY_ROWS)
            or lengths.ndim != 1
            or not 0 < batch * KV_HEADS <= MAX_UNITS
            or lengths.dtype != torch.int32
            or not lengths.is_contiguous()
        ):
            raise ValueError("Invalid linear generation width or device lengths")
        paged_tp4.check_data_views(batch * width, q, out, pages)
        if (
            table.ndim != 3
            or table.shape[:2] != (batch, 2)
            or table.dtype != torch.int32
            or table.size(2) < 1
            or table.stride(2) != 1
            or table.stride(1) < table.size(2)
            or table.stride(0) < table.stride(1) + table.size(2)
            or max(table.stride()) >= 2**31
            or any(t.device != q.device for t in (table, lengths, plan.partials, plan.counters))
        ):
            raise ValueError("Expected independent K/V page-table rows on the worker's device")
        stream = driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        kernel = plan.single if width == 1 else plan.verify
        paged_tp4.launch_read(
            kernel, q, out, pages, table, lengths, plan.partials, plan.counters, stream
        )
        return out

    def reference(
        self,
        plan: GenerationReadPlan | VerifyPlan,
        width: int,
        q: torch.Tensor,
        out: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        kv_heads = pages.shape[1]
        result = torch.zeros_like(out)
        for r, n in enumerate(lengths.tolist()):
            if not n:
                continue
            k, v = (
                pages.view(torch.uint8)
                .index_select(0, ids.long())
                .view(pages.dtype)
                .transpose(0, 1)
                .reshape(kv_heads, -1, HEAD_DIM)[:, :n]
                .double()
                for ids in table[r, :, : math.ceil(n / PAGE)]
            )
            for j in range(width):
                i = r * width + j
                end = n - width + j + 1
                query = q[i].reshape(kv_heads, GROUP, HEAD_DIM).double()
                scores = (query @ k[:, :end].transpose(1, 2)) * HEAD_DIM**-0.5
                result[i] = (scores.softmax(-1) @ v[:, :end]).flatten(0, 1)
        return result

    def is_valid(
        self,
        plan: GenerationReadPlan | VerifyPlan,
        width: int,
        q: torch.Tensor,
        out: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
    ) -> None:
        assert pages.shape[1] == (1 if isinstance(plan, VerifyPlan) else KV_HEADS)
        assert plan.partials.dtype == torch.float32 and plan.counters.dtype == torch.int32
        assert plan.partials.device == plan.counters.device == q.device
        assert all(
            out.untyped_storage().data_ptr() != t.untyped_storage().data_ptr()
            for t in (q, pages, table, lengths, plan.partials, plan.counters)
        )
        for r, n in enumerate(lengths.tolist()):
            assert n == 0 or width <= n <= table.size(2) * PAGE
            ids = table[r, :, : math.ceil(n / PAGE)]
            assert ((ids >= 0) & (ids < pages.size(0))).all()


paged_generation_read = PagedGenerationRead()
