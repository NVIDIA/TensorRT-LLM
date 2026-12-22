# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read an already-appended TP4 global context chunk from paged unit-scale E4M3 K/V."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels import paged_tp4
from ...kernels.paged_tp4 import GROUP, KV_HEADS, MAX_QUERY
from ...kernels.paged_verify_launch import HEAD_DIM, MAX_UNITS, PAGE, PARTIAL_WORDS


@dataclass(frozen=True)
class _QuerySpan:
    start: int
    stop: int
    width: int
    lengths: torch.Tensor


@dataclass(frozen=True)
class ContextRequest:
    """One step's row schedule, reusable across layers without retaining a cache manager."""

    rows: int
    length: int
    spans: tuple[_QuerySpan, ...]

    @classmethod
    def prepare(cls, rows: int, length: int, device: torch.device) -> ContextRequest:
        if not 0 < rows <= length < 2**31:
            raise ValueError("Invalid context chunk or total KV length")
        prefix = length - rows
        full = rows - rows % MAX_QUERY
        per_call = MAX_UNITS // KV_HEADS * MAX_QUERY
        spans = []
        for start in range(0, full, per_call):
            stop = min(start + per_call, full)
            lengths = torch.arange(
                prefix + start + MAX_QUERY,
                prefix + stop + 1,
                MAX_QUERY,
                device=device,
                dtype=torch.int32,
            )
            spans.append(_QuerySpan(start, stop, MAX_QUERY, lengths))
        if full != rows:
            spans.append(
                _QuerySpan(
                    full,
                    rows,
                    rows - full,
                    torch.full((1,), length, device=device, dtype=torch.int32),
                )
            )
        return cls(rows, length, tuple(spans))


@dataclass(frozen=True)
class ContextReadPlan:
    """Load-fixed SM103 tactics and stream-private FP32 workspace for all context tail widths."""

    kernels: tuple[Callable, ...]
    partials: torch.Tensor
    counters: torch.Tensor

    @classmethod
    def prepare(cls, device: torch.device) -> ContextReadPlan:
        from cuda.bindings import driver

        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability(
                device
            ) != (10, 3):
                raise RuntimeError("Prepare context attention on SM103 before capture")
            ctas = torch.cuda.get_device_properties(device).multi_processor_count
            stream = driver.CUstream(torch.cuda.current_stream(device).cuda_stream)
            # The scheduler reads the newly produced context lengths before its dependency wait.
            kernels = tuple(
                paged_tp4.compile_read(width, ctas, stream, pdl=False)
                for width in range(1, MAX_QUERY + 1)
            )
            slots = ctas + MAX_UNITS - 1
            partials = torch.empty(
                (slots, MAX_QUERY * GROUP, PARTIAL_WORDS), dtype=torch.float32, device=device
            )
            return cls(
                kernels,
                partials,
                torch.zeros(2 * MAX_UNITS, dtype=torch.int32, device=device),
            )


class PagedContextRead(OpWrapper):
    """Bottom-right causal BF16 attention with two local KV heads and eight queries per KV head."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="whole tiles and one tail share a request's page table",
            spec={"rows": 35, "length": 65},
        ),
        Cell(why="full tiles exceed one 128-unit launch", spec={"rows": 1041, "length": 1087}),
    )

    def __call__(
        self,
        plan: ContextReadPlan,
        request: ContextRequest,
        q: torch.Tensor,
        out: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
    ) -> torch.Tensor:
        from cuda.bindings import driver

        paged_tp4.check_data_views(request.rows, q, out, pages)
        if (
            table.ndim != 2
            or table.size(0) != 2
            or table.size(1) < math.ceil(request.length / PAGE)
            or table.dtype != torch.int32
            or table.stride(1) != 1
            or table.stride(0) < table.size(1)
        ):
            raise ValueError("Expected one K/V page table covering the context request")
        if 2 * table.stride(0) >= 2**31 or any(
            t.device != q.device for t in (table, plan.partials, plan.counters)
        ):
            raise ValueError("Context metadata exceeds the launch ABI or is not co-located")
        stream = driver.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        for span in request.spans:
            if span.lengths.device != q.device:
                raise ValueError("Context lengths must be prepared on this worker's device")
            batch = span.lengths.numel()
            row_table = table.unsqueeze(0).expand(batch, -1, -1)
            paged_tp4.launch_read(
                plan.kernels[span.width - 1],
                q[span.start : span.stop],
                out[span.start : span.stop],
                pages,
                row_table,
                span.lengths,
                plan.partials,
                plan.counters,
                stream,
            )
        return out

    def reference(
        self,
        plan: ContextReadPlan,
        request: ContextRequest,
        q: torch.Tensor,
        out: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the logical request in FP64, irrespective of how its launch is tiled."""
        n = request.length
        k, v = (
            pages.view(torch.uint8)
            .index_select(0, ids.long())
            .view(pages.dtype)
            .transpose(0, 1)
            .reshape(KV_HEADS, -1, HEAD_DIM)[:, :n]
            .double()
            for ids in table[:, : math.ceil(n / PAGE)]
        )
        result = torch.empty_like(out)
        positions = torch.arange(n, device=q.device)
        for start in range(0, request.rows, MAX_QUERY):
            stop = min(start + MAX_QUERY, request.rows)
            qs = q[start:stop].reshape(-1, KV_HEADS, GROUP, HEAD_DIM).double()
            scores = torch.einsum("thgd,hkd->thgk", qs, k) * HEAD_DIM**-0.5
            visible = n - request.rows + torch.arange(start + 1, stop + 1, device=q.device)
            scores.masked_fill_(positions[None, :] >= visible[:, None, None, None], -math.inf)
            result[start:stop] = torch.einsum("thgk,hkd->thgd", scores.softmax(dim=-1), v).flatten(
                1, 2
            )
        return result

    def is_valid(
        self,
        plan: ContextReadPlan,
        request: ContextRequest,
        q: torch.Tensor,
        out: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
    ) -> None:
        assert plan.partials.dtype == torch.float32 and plan.counters.dtype == torch.int32
        assert out.untyped_storage().data_ptr() not in (
            q.untyped_storage().data_ptr(),
            pages.untyped_storage().data_ptr(),
        )
        ids = table[:, : math.ceil(request.length / PAGE)]
        assert ((ids >= 0) & (ids < pages.size(0))).all()


paged_context_read = PagedContextRead()
