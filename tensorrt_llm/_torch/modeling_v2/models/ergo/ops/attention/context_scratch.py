# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full causal context attention over BF16 scratch, with separate source tables for E4M3 K and V."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import accumulate

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._utils import prefer_pinned

from ...kernels.paged_verify_launch import HEAD_DIM, PAGE
from .mixed_kv_append import ContextRows


@dataclass(frozen=True)
class _Piece:
    row: int
    count: int
    kv: int
    first_page: int


@dataclass(frozen=True)
class ScratchGroup:
    # Each gather descriptor is (request index, page count, first scratch page).
    gather: tuple[tuple[int, int, int], ...]
    calls: tuple[tuple[_Piece, ...], ...]


def plan_groups(
    contexts: tuple[ContextRows, ...],
    selected: frozenset[int],
    capacity: int,
    sms: int,
    *,
    kv_heads: int = 2,
) -> tuple[ScratchGroup, ...]:
    """Pack scratch in request order. Every context launch has equal tile counts and at most one CTA per SM."""
    heads = 8 * kv_heads
    tile = 256
    if (
        kv_heads not in (1, 2)
        or capacity < 1
        or sms < heads
        or not selected.issubset(range(len(contexts)))
    ):
        raise ValueError("Invalid scratch capacity, device size or selected request indices")
    max_rows = (sms // heads) * tile
    groups = []
    gather = []
    used = 0
    for i, c in enumerate(contexts):
        pages = triton.cdiv(c.kv_length, PAGE)
        if pages > capacity:
            raise ValueError("Context request exceeds the prepared BF16 scratch capacity")
        if i in selected:
            continue
        if gather and used + pages > capacity:
            groups.append(gather)
            gather = []
            used = 0
        gather.append((i, pages, used))
        used += pages
    if gather:
        groups.append(gather)
    result = []
    for group in groups:
        calls = []
        call = []
        for i, _, first in group:
            c = contexts[i]
            for start in range(0, c.count, max_rows):
                n = min(max_rows, c.count - start)
                row = c.start + start
                tiles = triton.cdiv(n, tile)
                if call and (
                    tiles != triton.cdiv(call[0].count, tile)
                    or row != call[-1].row + call[-1].count
                    or (len(call) + 1) * tiles * heads > sms
                ):
                    calls.append(tuple(call))
                    call = []
                call.append(_Piece(row, n, c.kv_length - c.count + start + n, first))
        calls.append(tuple(call))
        result.append(ScratchGroup(tuple(group), tuple(calls)))
    return tuple(result)


@triton.jit
def _gather_bf16(
    pages,
    table,
    desc,
    keys,
    values,
    row_stride,
    plane_stride,
    ELEMENTS: tl.constexpr,
    PAGES_PER_PROGRAM: tl.constexpr,
):
    item = tl.program_id(0)
    page0 = tl.program_id(1) * PAGES_PER_PROGRAM
    row = tl.load(desc + item * 3)
    count = tl.load(desc + item * 3 + 1)
    first = tl.load(desc + item * 3 + 2)
    ids = table + row.to(tl.int64) * row_stride
    # [KV heads, tokens, channels], contiguous within each physical page.
    elem = tl.arange(0, ELEMENTS)
    for i in range(PAGES_PER_PROGRAM):
        p = page0 + i
        if p < count:
            k = tl.load(ids + p).to(tl.int64)
            v = tl.load(ids + plane_stride + p).to(tl.int64)
            dst = (first + p).to(tl.int64) * ELEMENTS + elem
            a = tl.load(pages + k * ELEMENTS + elem)
            b = tl.load(pages + v * ELEMENTS + elem)
            tl.store(keys + dst, a.to(tl.float32).to(tl.bfloat16))
            tl.store(values + dst, b.to(tl.float32).to(tl.bfloat16))


class GatherContextPages(OpWrapper):
    """Expand unit-scale E4M3 exactly into two BF16 HND scratch planes."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="nonconsecutive source requests and two independent page lanes",
            spec={"gather": ((2, 2, 0), (0, 1, 2))},
        ),
        Cell(
            why="one KV head with independent K and V block IDs",
            spec={"kv_heads": 1, "gather": ((2, 2, 0), (0, 1, 2))},
        ),
    )

    def __call__(
        self,
        pages: torch.Tensor,
        table: torch.Tensor,
        desc: torch.Tensor,
        max_pages: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            pages.ndim != 4
            or pages.size(1) not in (1, 2)
            or pages.shape[2:] != (PAGE, HEAD_DIM)
            or keys.shape != values.shape
            or keys.shape[1:] != pages.shape[1:]
            or keys.dtype != torch.bfloat16
            or values.dtype != keys.dtype
            or pages.dtype != torch.float8_e4m3fn
            or not all(x.is_contiguous() for x in (pages, keys, values))
        ):
            raise ValueError("Global E4M3 pages and BF16 scratch must have matching HND geometry")
        _gather_bf16[(desc.size(0), triton.cdiv(max_pages, 8))](
            pages,
            table,
            desc,
            keys,
            values,
            table.stride(0),
            table.stride(1),
            pages.size(1) * PAGE * HEAD_DIM,
            8,
            num_warps=4,
        )
        return keys, values

    def reference(
        self,
        pages: torch.Tensor,
        table: torch.Tensor,
        desc: torch.Tensor,
        max_pages: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result = (keys.clone(), values.clone())
        for r, n, first in desc.tolist():
            for lane, scratch in enumerate(result):
                src = (
                    pages.view(torch.uint8)
                    .index_select(0, table[r, lane, :n].long())
                    .view(pages.dtype)
                )
                scratch[first : first + n].copy_(src.bfloat16())
        return result

    def is_valid(
        self,
        pages: torch.Tensor,
        table: torch.Tensor,
        desc: torch.Tensor,
        max_pages: int,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        assert (
            pages.ndim == 4
            and pages.size(1) in (1, 2)
            and pages.shape[2:] == (PAGE, HEAD_DIM)
            and pages.is_contiguous()
            and pages.dtype == torch.float8_e4m3fn
        )
        assert all(
            x.dtype == torch.bfloat16 and x.shape[1:] == pages.shape[1:] and x.is_contiguous()
            for x in (keys, values)
        )
        assert (
            keys.shape == values.shape
            and desc.ndim == 2
            and desc.size(1) == 3
            and desc.is_contiguous()
            and desc.dtype == torch.int32
        )
        assert (
            table.dtype == torch.int32
            and table.ndim == 3
            and table.size(1) == 2
            and table.stride(2) == 1
        )
        assert all(x.device == pages.device for x in (table, desc, keys, values))
        assert (
            len({x.untyped_storage().data_ptr() for x in (keys, values, pages, table, desc)}) == 5
        )
        end = 0
        for r, n, first in desc.tolist():
            assert (
                0 <= r < table.size(0)
                and 0 < n <= min(table.size(2), max_pages)
                and first == end
                and first + n <= keys.size(0)
            )
            ids = table[r, :, :n]
            assert ((ids >= 0) & (ids < pages.size(0))).all()
            end = first + n


gather_context_pages = GatherContextPages()


@dataclass(frozen=True)
class _ContextCall:
    start: int
    stop: int
    max_q: int
    max_kv: int
    seq: torch.Tensor
    cu_q: torch.Tensor
    cu_kv: torch.Tensor
    table: torch.Tensor


@dataclass(frozen=True)
class PreparedScratchGroup:
    gather: torch.Tensor
    max_pages: int
    calls: tuple[_ContextCall, ...]

    @classmethod
    def prepare(cls, group: ScratchGroup, device: torch.device) -> PreparedScratchGroup:
        # All host descriptors of this group use one upload. The gathered pages are layer-local.
        ints = [i for entry in group.gather for i in entry]
        outlines = []
        for call in group.calls:
            qs = [p.count for p in call]
            kv = [p.kv for p in call]
            outlines.append((len(ints), len(call), max(qs), max(kv)))
            ints.extend(kv)
            ints.extend(accumulate(qs, initial=0))
            ints.extend(accumulate(kv, initial=0))
            ints.extend(p.first_page for p in call)
            ints.extend(p.first_page + triton.cdiv(p.kv, PAGE) - 1 for p in call)
        if max(ints) >= 2**31:
            raise ValueError("Context call exceeds the int32 length or scratch index range")
        packed = torch.tensor(
            ints,
            dtype=torch.int32,
            device="cpu",
            pin_memory=device.type == "cuda" and prefer_pinned(),
        )
        if device.type == "cuda":
            from .step_copy import copy_scratch_descriptors

            packed = copy_scratch_descriptors(packed, device)
        calls = []
        for call, (pos, n, mq, mkv) in zip(group.calls, outlines):
            seq, cu_q, cu_kv, first, last = packed[pos : pos + 5 * n + 2].split(
                (n, n + 1, n + 1, n, n)
            )
            # A masked lane of the final 128-token tile can still load a page.
            # Repeat each request's last visible page in every padding column.
            cols = torch.arange(4 * triton.cdiv(mkv, 4 * PAGE), device=device, dtype=torch.int32)
            table = torch.minimum(first[:, None] + cols[None, :], last[:, None])
            calls.append(
                _ContextCall(
                    call[0].row, call[-1].row + call[-1].count, mq, mkv, seq, cu_q, cu_kv, table
                )
            )
        return cls(
            packed[: 3 * len(group.gather)].view(-1, 3),
            max(g[1] for g in group.gather),
            tuple(calls),
        )


@dataclass(frozen=True)
class ScratchContextReader:
    """Use BF16 Q/K/V causal FlashInfer context on one stream; counters are initialized before serving."""

    keys: torch.Tensor
    values: torch.Tensor
    workspace: torch.Tensor
    counter: torch.Tensor
    enable_pdl: bool

    @classmethod
    def prepare(
        cls, device: torch.device, capacity: int, *, enable_pdl: bool, kv_heads: int = 2
    ) -> ScratchContextReader:
        if capacity < 1 or kv_heads not in (1, 2):
            raise ValueError(
                "Expected positive scratch page capacity and one or two local KV heads"
            )
        keys = torch.zeros(
            (capacity, kv_heads, PAGE, HEAD_DIM), device=device, dtype=torch.bfloat16
        )
        return cls(
            keys,
            torch.zeros_like(keys),
            torch.zeros(128 << 20, device=device, dtype=torch.uint8),
            torch.zeros(1 << 20, device=device, dtype=torch.uint8),
            enable_pdl,
        )

    def read(
        self,
        group: PreparedScratchGroup,
        q: torch.Tensor,
        out: torch.Tensor,
        pages: torch.Tensor,
        table: torch.Tensor,
    ) -> None:
        gather_context_pages(pages, table, group.gather, group.max_pages, self.keys, self.values)
        for c in group.calls:
            bf16_context_read(self, c, q[c.start : c.stop], out[c.start : c.stop])


class Bf16ContextRead(OpWrapper):
    """Causal HND attention on the group's exact BF16 copy of global pages."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="the short final request ends at scratch capacity and pads its last KV tile",
            spec={"queries": (5, 9), "kv": (96, 20)},
        ),
        Cell(
            why="one KV head over a multi-page causal suffix",
            spec={"kv_heads": 1, "queries": (5, 9), "kv": (39, 64)},
        ),
    )

    def __call__(
        self, buffers: ScratchContextReader, c: _ContextCall, q: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        from flashinfer.prefill import trtllm_batch_context_with_kv_cache

        trtllm_batch_context_with_kv_cache(
            query=q,
            kv_cache=(buffers.keys, buffers.values),
            workspace_buffer=buffers.workspace,
            block_tables=c.table,
            seq_lens=c.seq,
            max_q_len=c.max_q,
            max_kv_len=c.max_kv,
            bmm1_scale=HEAD_DIM**-0.5,
            bmm2_scale=1.0,
            batch_size=c.seq.numel(),
            cum_seq_lens_q=c.cu_q,
            cum_seq_lens_kv=c.cu_kv,
            window_left=-1,
            out=out,
            kv_layout="HND",
            enable_pdl=buffers.enable_pdl,
            causal=True,
            multi_ctas_kv_counter_buffer=buffers.counter,
        )
        return out

    def reference(
        self, buffers: ScratchContextReader, c: _ContextCall, q: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        result = torch.empty_like(out)
        offsets = c.cu_q.tolist()
        heads = buffers.keys.size(1)
        for r, n in enumerate(c.seq.tolist()):
            start, stop = offsets[r : r + 2]
            ids = c.table[r, : triton.cdiv(n, PAGE)].long()
            keys, values = (
                s.index_select(0, ids).transpose(0, 1).reshape(heads, -1, HEAD_DIM)[:, :n].double()
                for s in (buffers.keys, buffers.values)
            )
            # Row j of a suffix sees its full prefix and suffix rows through j, inclusive.
            for j in range(start, stop):
                visible = n - stop + j + 1
                query = q[j].reshape(heads, 8, HEAD_DIM).double()
                scores = query @ keys[:, :visible].transpose(1, 2) / math.sqrt(HEAD_DIM)
                result[j] = (scores.softmax(-1) @ values[:, :visible]).reshape(8 * heads, HEAD_DIM)
        return result

    def is_valid(
        self, buffers: ScratchContextReader, c: _ContextCall, q: torch.Tensor, out: torch.Tensor
    ) -> None:
        heads = buffers.keys.size(1)
        assert heads in (1, 2) and q.shape == out.shape == (c.stop - c.start, 8 * heads, HEAD_DIM)
        assert q.dtype == out.dtype == buffers.keys.dtype == buffers.values.dtype == torch.bfloat16
        assert q.stride()[1:] == out.stride()[1:] == (HEAD_DIM, 1)
        assert buffers.keys.shape == buffers.values.shape and buffers.keys.shape[1:] == (
            heads,
            PAGE,
            HEAD_DIM,
        )
        assert all(
            t.is_contiguous()
            for t in (
                buffers.keys,
                buffers.values,
                buffers.counter,
                buffers.workspace,
                c.table,
                c.seq,
                c.cu_q,
                c.cu_kv,
            )
        )
        assert buffers.counter.dtype == buffers.workspace.dtype == torch.uint8
        assert all(
            t.device == q.device
            for t in (
                out,
                buffers.keys,
                buffers.values,
                buffers.workspace,
                buffers.counter,
                c.table,
                c.seq,
                c.cu_q,
                c.cu_kv,
            )
        )
        assert all(t.dtype == torch.int32 for t in (c.seq, c.table, c.cu_q, c.cu_kv))
        qs = c.cu_q.diff().tolist()
        kv = c.seq.tolist()
        assert (
            c.cu_q[0] == 0
            and c.cu_q[-1] == q.size(0)
            and c.cu_kv[0] == 0
            and c.cu_kv.diff().tolist() == kv
        )
        assert max(qs) == c.max_q and max(kv) == c.max_kv and len(qs) == len(kv) == c.table.size(0)
        assert c.table.size(1) == 4 * triton.cdiv(c.max_kv, 4 * PAGE)
        assert ((c.table >= 0) & (c.table < buffers.keys.size(0))).all()
        for r, (count, n) in enumerate(zip(qs, kv, strict=True)):
            assert 0 < count <= n
            last = triton.cdiv(n, PAGE) - 1
            assert (c.table[r, last:] == c.table[r, last]).all()


bf16_context_read = Bf16ContextRead()
