# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Append a context-carrying step to global HND E4M3 pages without rewriting reused prefix rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.paged_verify_launch import HEAD_DIM, PAGE, QUERY_ROWS


@dataclass(frozen=True)
class ContextRows:
    start: int
    count: int
    kv_length: int
    write_floor: int


@dataclass(frozen=True)
class MixedAppendPlan:
    """Immutable step geometry. Only the generation lengths are read live from the executor."""

    contexts: tuple[ContextRows, ...]
    generations: int
    generation_width: int
    context_tokens: int
    tile_count: int
    max_context_kv: int
    descriptors: torch.Tensor

    @classmethod
    def generation_only(cls, width: int, lengths: torch.Tensor) -> MixedAppendPlan:
        """No context descriptors are read or uploaded on a generation-only launch."""
        if width not in (1, QUERY_ROWS) or lengths.ndim != 1 or lengths.numel() < 1:
            raise ValueError("Expected a nonempty linear generation batch")
        return cls((), lengths.numel(), width, 0, 1, 0, lengths)

    @classmethod
    def prepare(
        cls,
        query_lengths: Sequence[int],
        kv_lengths: Sequence[int],
        *,
        write_floors: Sequence[int],
        generations: int,
        generation_width: int,
        device: torch.device,
    ) -> MixedAppendPlan:
        if (
            not query_lengths
            or len(query_lengths) != len(kv_lengths)
            or len(write_floors) != len(query_lengths)
        ):
            raise ValueError(
                "Need a query length, KV length and explicit write floor per context request"
            )
        if generations < 0 or generation_width < 1:
            raise ValueError("Invalid generation shape")
        rows = []
        start = 0
        for q, kv, floor in zip(query_lengths, kv_lengths, write_floors):
            if not 0 < q <= kv < 2**31 or not 0 <= floor < 2**31:
                raise ValueError("Invalid context length or write floor")
            rows.append(ContextRows(start, q, kv, floor))
            start += q
        if start + generations * generation_width >= 2**31:
            raise ValueError("Mixed step exceeds the row-index range")
        source = torch.tensor(
            [(r.start, r.count, r.kv_length, r.write_floor) for r in rows],
            dtype=torch.int32,
            device="cpu",
            pin_memory=device.type == "cuda",
        )
        if device.type == "cuda":
            from .step_copy import copy_context_descriptors

            descriptors = copy_context_descriptors(source, device)
        else:
            descriptors = source
        max_rows = max(max(query_lengths), generation_width if generations else 0)
        return cls(
            tuple(rows),
            generations,
            generation_width,
            start,
            triton.cdiv(max_rows, 16),
            max(kv_lengths),
            descriptors,
        )

    def active_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        count = len(self.contexts) + self.generations
        if (
            lengths.ndim != 1
            or lengths.numel() < count
            or lengths.dtype != torch.int32
            or not lengths.is_contiguous()
        ):
            raise ValueError("Expected one device int32 KV length per active request")
        return lengths[:count]


@triton.jit
def _append_mixed(
    qkv,
    pool,
    table,
    lengths,
    descriptor,
    qkv_stride,
    request_stride,
    kv_stride,
    ncontext,
    context_tokens,
    generation_width,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    r = tl.program_id(0)
    tile = tl.program_id(1)
    row = tile * TILE + tl.arange(0, TILE)
    is_ctx = r < ncontext
    if is_ctx:
        desc = descriptor + r.to(tl.int64) * 4
        start = tl.load(desc)
        count = tl.load(desc + 1)
        length = tl.load(desc + 2)
        floor = tl.load(desc + 3)
    else:
        start = context_tokens + (r - ncontext) * generation_width
        count = generation_width
        length = tl.load(lengths + r)
        floor = 0
    # An inactive generation lane has no page, irrespective of its position in a captured batch.
    pos = length - count + row
    write = (length >= count) & (row < count) & (pos >= floor)
    row_table = table + r.to(tl.int64) * request_stride
    dim = tl.arange(0, D)
    for plane in tl.static_range(2):
        block = tl.load(row_table + plane * kv_stride + pos // PAGE_SIZE, mask=write, other=0).to(
            tl.int64
        )
        for head in tl.static_range(HKV):
            src = (start + row).to(tl.int64) * qkv_stride + (HQ + plane * HKV + head) * D
            dst = ((block * HKV + head) * PAGE_SIZE + pos % PAGE_SIZE) * D
            values = tl.load(qkv + src[:, None] + dim[None, :], mask=write[:, None], other=0).to(
                tl.float32
            )
            values = tl.minimum(tl.maximum(values, -448.0), 448.0)
            tl.store(
                pool + dst[:, None] + dim[None, :],
                values.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
                mask=write[:, None],
            )
    # Causal context FMHA reads whole V pages. Never clear a suffix in a still-protected page.
    tail = length % PAGE_SIZE
    if is_ctx & (tile == 0) & (tail != 0) & (length >= floor):
        last_v = tl.load(row_table + kv_stride + (length - 1) // PAGE_SIZE).to(tl.int64)
        slot = tl.arange(0, PAGE_SIZE)
        for head in tl.static_range(HKV):
            tail_dst = ((last_v * HKV + head) * PAGE_SIZE + slot) * D
            tl.store(pool + tail_dst[:, None] + dim[None, :], 0.0, mask=slot[:, None] >= tail)


class MixedKvAppend(OpWrapper):
    """Append context and generation rows with separate K/V block tables; only context V tails are cleared."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="cross-page context and generation share a batch",
            spec={"queries": (18, 6), "kv": (43, 32), "floors": (0, 0), "gen": (35,)},
        ),
        Cell(
            why="warm-up below, at and across the protected boundary",
            spec={
                "queries": (18, 4, 19),
                "kv": (43, 36, 41),
                "floors": (50, 36, 34),
                "gen": (9, 0),
            },
        ),
        Cell(
            why="one KV head with context V-tail clear and generation on another page",
            spec={"kv_heads": 1, "queries": (4,), "kv": (33,), "floors": (0,), "gen": (35,)},
        ),
        Cell(
            why="TP4 generation-only batch beside an inactive lane",
            spec={"width": 1, "queries": (), "kv": (), "floors": (), "gen": (33, 0)},
        ),
    )

    def __call__(
        self,
        plan: MixedAppendPlan,
        qkv: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        active = plan.active_lengths(lengths)
        if (
            pages.ndim != 4
            or pages.size(1) not in (1, 2)
            or pages.shape[2:] != (PAGE, HEAD_DIM)
            or pages.size(0) < 2
            or pages.size(0) * pages.size(1) * PAGE >= 2**31
            or not pages.is_contiguous()
            or pages.dtype != torch.float8_e4m3fn
        ):
            raise ValueError("Expected unit-scale HND E4M3 pages with one or two local KV heads")
        hkv = pages.size(1)
        if (
            qkv.shape
            != (plan.context_tokens + plan.generations * plan.generation_width, 10 * hkv * HEAD_DIM)
            or qkv.dtype != torch.bfloat16
            or qkv.stride(1) != 1
            or qkv.stride(0) < qkv.size(1)
            or qkv.stride(0) >= 2**31
        ):
            raise ValueError("Expected dense BF16 Q/K/V rows for the entire mixed step")
        if (
            table.ndim != 3
            or table.size(0) < active.numel()
            or table.size(1) != 2
            or table.size(2) < 1
            or table.stride(2) != 1
            or table.dtype != torch.int32
            or table.stride(1) < table.size(2)
            or table.stride(0) < table.stride(1) + table.size(2)
            or max(table.stride()) >= 2**31
            or plan.max_context_kv > table.size(2) * PAGE
        ):
            raise ValueError("Missing or invalid K/V page table for an active request")
        if any(t.device != pages.device for t in (qkv, table, active, plan.descriptors)):
            raise ValueError("Mixed attention operands must share a device")
        _append_mixed[(active.numel(), plan.tile_count)](
            qkv,
            pages,
            table,
            active,
            plan.descriptors,
            qkv.stride(0),
            table.stride(0),
            table.stride(1),
            len(plan.contexts),
            plan.context_tokens,
            plan.generation_width,
            8 * hkv,
            hkv,
            HEAD_DIM,
            PAGE,
            16,
            num_warps=4,
        )
        return pages

    def reference(
        self,
        plan: MixedAppendPlan,
        qkv: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Update only owned slots in a copy, rounding finite K/V to nearest E4M3."""
        result = pages.clone()
        hkv = pages.size(1)
        for r, item in enumerate(_rows(plan, lengths)):
            first = max(item.write_floor, item.kv_length - item.count)
            for pos in range(first, item.kv_length):
                row = item.start + pos - (item.kv_length - item.count)
                kv = (
                    qkv[row, 8 * hkv * HEAD_DIM :]
                    .view(2, hkv, HEAD_DIM)
                    .float()
                    .clamp(-448, 448)
                    .to(pages.dtype)
                )
                for plane, src in enumerate(kv):
                    block = int(table[r, plane, pos // PAGE])
                    result[block, :, pos % PAGE].copy_(src)
            if (
                r < len(plan.contexts)
                and item.kv_length >= item.write_floor
                and item.kv_length % PAGE
            ):
                last_v = int(table[r, 1, (item.kv_length - 1) // PAGE])
                result[last_v, :, item.kv_length % PAGE :].zero_()
        return result

    def is_valid(
        self,
        plan: MixedAppendPlan,
        qkv: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
    ) -> None:
        assert all(
            t.untyped_storage().data_ptr() != pages.untyped_storage().data_ptr()
            for t in (qkv, table, lengths, plan.descriptors)
        )
        # Readers may share a prefix; a writer (including V-tail clearing) must own its slots.
        touched: dict[int, tuple[int, int]] = {}
        for r, item in enumerate(_rows(plan, lengths)):
            n = item.kv_length
            if n == 0:
                continue
            assert item.count <= n <= table.size(2) * PAGE
            first = max(n - item.count, item.write_floor)
            for plane, lane in enumerate(table[r, :, : triton.cdiv(n, PAGE)].tolist()):
                for page, block in enumerate(lane):
                    assert 0 <= block < pages.size(0)
                    end = min(PAGE, max(n, item.write_floor) - page * PAGE)
                    start = min(PAGE, max(0, first - page * PAGE)) if first < n else PAGE
                    if (
                        plane == 1
                        and r < len(plan.contexts)
                        and n >= item.write_floor
                        and page == (n - 1) // PAGE
                    ):
                        if n % PAGE:
                            start, end = min(start, n % PAGE), PAGE
                    prev_end, prev_start = touched.get(block, (0, PAGE))
                    assert start >= prev_end and prev_start >= end, "shared writable KV slots"
                    touched[block] = max(end, prev_end), min(start, prev_start)


def _rows(plan: MixedAppendPlan, lengths: torch.Tensor):
    yield from plan.contexts
    for i, n in enumerate(plan.active_lengths(lengths)[len(plan.contexts) :].tolist()):
        yield ContextRows(
            plan.context_tokens + i * plan.generation_width, plan.generation_width, n, 0
        )


mixed_kv_append = MixedKvAppend()
