# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host plan for bottom-right causal attention over BF16 pages staged from global FP8 KV."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import accumulate, groupby
from typing import Sequence

import torch

PAGE_TOKENS = 32
QUERY_TILE = 256
# Minimum causal query/key pairs per exchanged key token.
HEAD_SHARE_MIN_ROWS = 1024
# A full tile wave amortizes the exchange on busy ranks. A shorter query can
# benefit when each rank has at most one long history to process.
SHARED_QUERY_ROWS = 2048
MIN_SHARED_QUERY_ROWS = 256
# Express the cost of moving one BF16 K/V token across the two trays
# in equivalent query rows on SM103. Charge for the entire last page.
_HEAD_TRANSFER_ROWS = 768
INT32_MAX = 2**31 - 1


def ceildiv(n: int, d: int) -> int:
    return (n + d - 1) // d


@dataclass(frozen=True)
class Limits:
    query_heads: int
    sms: int
    scratch_pages: int
    max_sequence: int
    max_requests: int
    max_query_tokens: int
    paged_only: bool = False

    def __post_init__(self) -> None:
        values = (
            self.query_heads,
            self.sms,
            self.scratch_pages,
            self.max_sequence,
            self.max_requests,
            self.max_query_tokens,
        )
        if any(type(v) is not int or not 1 <= v <= INT32_MAX for v in values):
            raise ValueError("the context geometry and limits must be positive int32 values")
        if self.query_heads > self.sms:
            raise ValueError("one query tile per head must fit on the SMs")
        if ceildiv(self.max_sequence, PAGE_TOKENS) > self.scratch_pages:
            raise ValueError("one maximum-length context must fit in staging")
        # Both prefix-sum operands of the context FMHA are int32.
        if min(self.max_requests, self.sms // self.query_heads) * self.max_sequence > INT32_MAX:
            raise ValueError("the cumulative visible KV length could overflow int32")

    @property
    def split_capacity(self) -> int:
        # This split schedule is qualified for eight query heads on a full SM103 device.
        if self.paged_only or self.query_heads != 8 or self.sms != 152:
            return 0
        return min(16384, self.max_query_tokens * 16)

    @property
    def rows_per_piece(self) -> int:
        return (self.sms // self.query_heads) * QUERY_TILE


def _page_groups(pages: Sequence[int], capacity: int) -> Iterator[slice]:
    """Pack consecutive whole histories into the staging buffer in request order."""
    start = used = 0
    for i, count in enumerate(pages):
        if used + count > capacity:
            yield slice(start, i)
            start, used = i, 0
        used += count
    if used:
        yield slice(start, len(pages))


def shared_head_owners(
    batches: Sequence[tuple[list[int], list[int]]], scratch_pages: int
) -> tuple[tuple[int, slice], ...]:
    """Choose at most one stage per rank to share, in descending order of rank load.

    All ranks see the same request lengths in rank order. The shared stage stays
    in the owner's scratch until its peers finish reading, so all other stages
    on that rank contribute to the local part of the critical path.
    """
    work = [
        [n * (2 * length - n + 1) // 2 for n, length in zip(q, kv, strict=True)]
        for q, kv in batches
    ]
    loads = [sum(w) for w in work]
    order = sorted(range(len(batches)), key=loads.__getitem__, reverse=True)
    peak = best = loads[order[0]]
    shared = residual = count = 0
    owners = []
    for rank, next_rank in zip(order, order[1:], strict=False):
        _, kv = batches[rank]
        pages = [ceildiv(k, PAGE_TOKENS) for k in kv]
        if any(count > scratch_pages for count in pages):
            break
        # Maximize work removed from the owner after charging its own head and transfers.
        gain = 0
        choice = None
        for requests in _page_groups(pages, scratch_pages):
            load = sum(work[rank][requests])
            if load < 64 * 1024**2 or load < HEAD_SHARE_MIN_ROWS * sum(kv[requests]):
                continue
            transfer = sum(pages[requests]) * PAGE_TOKENS * _HEAD_TRANSFER_ROWS
            saved = (len(batches) - 1) * load - transfer
            if saved > gain:
                gain = saved
                choice = requests, load, transfer
        if choice is None:
            break
        requests, load, transfer = choice
        owners.append((rank, requests))
        shared += load + transfer
        residual = max(residual, loads[rank] - load)
        cost = max(residual, loads[next_rank]) + ceildiv(shared, len(batches))
        if cost < best:
            count = len(owners)
            best = cost
    # Leave headroom for the two synchronization points per layer.
    return tuple(owners[:count]) if 4 * best < 3 * peak else ()


def shared_head_chunks(
    batches: Sequence[tuple[list[int], list[int]]], scratch_pages: int
) -> tuple[tuple[int, int], ...]:
    """Move requests off the slowest rank until local and exchanged causal work balance."""
    # Under light load the two barriers can outweigh a per-request split.
    single = all(len(q) <= 1 for q, _ in batches)
    if not single and sum(sum(q) for q, _ in batches) < 2 * SHARED_QUERY_ROWS * len(batches):
        return ()
    loads = []
    candidates = []
    for q, kv in batches:
        costs = [n * (2 * k - n + 1) // 2 for n, k in zip(q, kv, strict=True)]
        loads.append(sum(costs))
        candidates.append(
            {
                # Prefer full query waves before extending a multi-request plan.
                i: (single or n >= SHARED_QUERY_ROWS, costs[i])
                for i, (n, k) in enumerate(zip(q, kv, strict=True))
                if (n >= SHARED_QUERY_ROWS and k >= 32768)
                or (single and n >= MIN_SHARED_QUERY_ROWS and k >= 65536)
                or (n >= HEAD_SHARE_MIN_ROWS and k >= 131072)
            }
        )
    # Require a 1/16 reduction to start sharing. For a shorter multi-request
    # query, require the same incremental saving over the best plan so far.
    best = ceildiv(15 * max(loads), 16)
    extended = False
    used = [0] * len(batches)
    chosen = []
    shared = count = 0
    # Process the same deterministic prefix on every rank, including ranks with no local queries.
    while True:
        rank = max(range(len(loads)), key=loads.__getitem__)
        options = candidates[rank]
        if not options:
            break
        request = max(options, key=options.__getitem__)
        regular, load = options.pop(request)
        q, kv = batches[rank]
        n, k = q[request], kv[request]
        pages = ceildiv(k, PAGE_TOKENS)
        if used[rank] + pages > scratch_pages:
            continue
        if not regular and not extended:
            if not count:
                break
            best = ceildiv(15 * best, 16)
            extended = True
        used[rank] += pages
        chosen.append((rank, request))
        loads[rank] -= load
        # FP8 halves the transfer cost. Both BF16 Q and O have eight heads per KV head.
        shared += load + (pages * PAGE_TOKENS + 16 * n) * (_HEAD_TRANSFER_ROWS // 2)
        cost = max(loads) + ceildiv(shared, len(batches))
        if cost < best:
            best, count = cost, len(chosen)
    return tuple(chosen[:count])


@dataclass(frozen=True)
class Piece:
    request: int
    step_row: int
    rows: int
    visible_keys: int
    first_page: int


@dataclass(frozen=True)
class Call:
    pieces: tuple[Piece, ...]

    @property
    def width(self) -> int:
        # Masked lanes in the last 128-token tile can still fetch a page index.
        return 4 * ceildiv(max(p.visible_keys for p in self.pieces), 4 * PAGE_TOKENS)

    @property
    def query_offsets(self) -> tuple[int, ...]:
        return tuple(accumulate((p.rows for p in self.pieces), initial=0))

    @property
    def kv_offsets(self) -> tuple[int, ...]:
        return tuple(accumulate((p.visible_keys for p in self.pieces), initial=0))


@dataclass(frozen=True)
class SplitCall:
    tiles: tuple[int, ...]
    rows: tuple[int, ...]
    splits: int
    query_tile: int


def _split_geometry(pieces: list[Piece], limits: Limits) -> tuple[int, int, int]:
    q = max(p.rows for p in pieces)
    k = max(p.visible_keys for p in pieces)
    tile = 2 if q <= 2 else 4 if q <= 16 else 8 if q <= 64 else 16
    work = sum(ceildiv(p.rows, tile) * p.visible_keys for p in pieces)
    tiles = ceildiv(work, k)
    max_splits = min(
        16,
        limits.split_capacity // sum(p.rows for p in pieces),
        max(1, k // (1024 if k >= 16384 else 256)),
    )
    # More splits can fill an incomplete wave but add a partial write and a reduction.
    splits = min(
        range(1, max(1, max_splits) + 1),
        key=lambda n: ceildiv(tiles * n, limits.sms) / n + 0.006 * (n - 1),
    )
    return tile, splits, ceildiv(tiles * splits, limits.sms)


def _split_call(pieces: list[Piece], limits: Limits) -> SplitCall:
    tile, splits, _ = _split_geometry(pieces, limits)
    tiles: list[int] = []
    rows: list[int] = []
    for p in pieces:
        for offset in range(0, p.rows, tile):
            tiles.extend(
                (offset, p.rows, p.visible_keys, p.first_page * PAGE_TOKENS, p.step_row, len(rows))
            )
        rows.extend(range(p.step_row, p.step_row + p.rows))
    return SplitCall(tuple(tiles), tuple(rows), splits, tile)


def _ragged_cost(pieces: list[Piece], limits: Limits) -> float:
    longest = max(p.visible_keys for p in pieces)
    grids = [ceildiv(p.rows, QUERY_TILE) * limits.query_heads for p in pieces]
    if sum(grids) <= limits.sms:
        return 8.30 * longest
    work = sum(n * p.visible_keys for n, p in zip(grids, pieces, strict=True))
    waves = ceildiv(ceildiv(work, longest), limits.sms)
    return 8.30 * max(waves * longest * 0.92, work / limits.sms)


def _ragged_calls(pieces: list[Piece], limits: Limits) -> tuple[Call, ...]:
    """Compare the split and fused schedules only within consecutive eligible context rows."""
    if not limits.split_capacity:
        return ()
    calls = []
    for eligible, items in groupby(
        pieces, key=lambda p: p.visible_keys >= 16384 and p.rows <= 3968
    ):
        run = list(items)
        if not eligible:
            calls.extend(Call((p,)) for p in run if p.visible_keys >= 16384 and p.rows > 3968)
            continue
        separate = []
        short = []
        for use_split, part in groupby(run, key=lambda p: p.rows <= 2304):
            if use_split:
                short.extend(part)
            else:
                separate.append(Call(tuple(part)))
        if len(run) > 1 and short:
            _, splits, waves = _split_geometry(short, limits)
            limit = max(p.visible_keys for p in short)
            cost = 6.75 * waves * (limit / splits) * (1 + 0.006 * (splits - 1))
            cost += sum(_ragged_cost(list(c.pieces), limits) for c in separate)
            if _ragged_cost(run, limits) < 0.95 * cost:
                calls.append(Call(tuple(run)))
                continue
        calls.extend(separate)
    return tuple(calls)


@dataclass(frozen=True)
class TokenCall:
    """Requests with adjacent query rows whose histories are adjacent token-major staging rows."""

    first_row: int
    first_key: int
    query_offsets: tuple[int, ...]
    kv_offsets: tuple[int, ...]

    @property
    def max_q(self) -> int:
        return max(b - a for a, b in zip(self.query_offsets, self.query_offsets[1:]))

    @property
    def max_kv(self) -> int:
        return max(b - a for a, b in zip(self.kv_offsets, self.kv_offsets[1:]))


def _token_calls(
    reqs: Sequence[int],
    starts: Sequence[int],
    query_lengths: Sequence[int],
    kv_lengths: Sequence[int],
    keys: Sequence[int],
) -> tuple[TokenCall, ...]:
    """Merge consecutive requests while both their query rows and staged histories stay adjacent."""
    calls = []
    run: list[int] = []

    def close() -> None:
        r0 = run[0]
        calls.append(
            TokenCall(
                starts[reqs[r0]],
                keys[r0],
                tuple(accumulate((query_lengths[reqs[i]] for i in run), initial=0)),
                tuple(accumulate((kv_lengths[reqs[i]] for i in run), initial=0)),
            )
        )

    for i, r in enumerate(reqs):
        if run:
            last = reqs[run[-1]]
            rows_adjacent = starts[last] + query_lengths[last] == starts[r]
            keys_adjacent = keys[run[-1]] + kv_lengths[last] == keys[i]
            if not (rows_adjacent and keys_adjacent):
                close()
                run = []
        run.append(i)
    if run:
        close()
    return tuple(calls)


@dataclass(frozen=True)
class Stage:
    requests: tuple[int, ...]
    pages: tuple[int, ...]
    first_pages: tuple[int, ...]
    calls: tuple[Call, ...]
    split_calls: tuple[SplitCall, ...]
    ragged_calls: tuple[Call, ...]
    token_calls: tuple[TokenCall, ...] = ()
    token_spans: tuple[tuple[int, ...], tuple[int, ...]] | None = None

    def compact_spans(self) -> tuple[list[int], list[int]] | None:
        if self.token_spans is not None:
            return list(self.token_spans[0]), list(self.token_spans[1])
        if not any(len(c.pieces) > 1 for c in self.ragged_calls):
            return None
        starts = [p * PAGE_TOKENS for p in self.first_pages]
        lengths = [p * PAGE_TOKENS for p in self.pages]
        for c in self.ragged_calls:
            cursor = c.pieces[0].first_page * PAGE_TOKENS
            for p in c.pieces:
                i = p.request - self.requests[0]
                starts[i], lengths[i] = cursor, p.visible_keys
                cursor += p.visible_keys
        return starts, lengths


@dataclass(frozen=True)
class ContextPlan:
    stages: tuple[Stage, ...]

    @property
    def table_words(self) -> int:
        return sum(len(c.pieces) * c.width for stage in self.stages for c in stage.calls)

    def pack_tables(self, arena: torch.Tensor, ordinals: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Write disjoint dense tables into caller-owned CPU storage; ordinals is arange(max_pages)."""
        calls = tuple(c for s in self.stages for c in s.calls)
        # Only live pages consume ordinals. Padding repeats the final page.
        pages = max(
            (ceildiv(p.visible_keys, PAGE_TOKENS) for c in calls for p in c.pieces), default=0
        )
        for t, needed in ((arena, self.table_words), (ordinals, pages)):
            if (
                t.device.type != "cpu"
                or t.dtype != torch.int32
                or t.ndim != 1
                or not t.is_contiguous()
                or t.numel() < needed
            ):
                raise ValueError(
                    "the page plan needs two sufficiently large contiguous CPU int32 vectors"
                )
        if (
            arena.numel()
            and ordinals.numel()
            and arena.untyped_storage().data_ptr() == ordinals.untyped_storage().data_ptr()
        ):
            raise ValueError("page tables must not overwrite their ordinal source")
        tables = []
        start = 0
        for c in calls:
            w = c.width
            end = start + w * len(c.pieces)
            t = arena[start:end].view(len(c.pieces), w)
            for row, p in zip(t.unbind(0), c.pieces, strict=True):
                n = ceildiv(p.visible_keys, PAGE_TOKENS)
                torch.add(ordinals[:n], p.first_page, out=row[:n])
                # Masked columns still name a page belonging to this piece.
                row[n:].fill_(p.first_page + n - 1)
            tables.append(t)
            start = end
        return tuple(tables)


def plan_context(
    limits: Limits,
    query_lengths: Sequence[int],
    kv_lengths: Sequence[int],
    *,
    shared: frozenset[int] = frozenset(),
    token_major: bool = False,
) -> ContextPlan:
    """Group complete KV histories by staging capacity, and partition only query rows for FMHA.

    `token_major` stages whole requests token-major, from their first page under `paged_only`."""
    if len(query_lengths) != len(kv_lengths) or len(query_lengths) > limits.max_requests:
        raise ValueError("invalid context count")
    if (
        any(
            type(q) is not int or type(k) is not int or not 0 < q <= k <= limits.max_sequence
            for q, k in zip(query_lengths, kv_lengths)
        )
        or sum(query_lengths) > limits.max_query_tokens
    ):
        raise ValueError("invalid context query or KV length")
    starts = tuple(accumulate(query_lengths, initial=0))
    if shared and limits.query_heads != 64:
        raise ValueError("Only eight-way attention DP can omit shared requests")
    pages = tuple(0 if i in shared else ceildiv(k, PAGE_TOKENS) for i, k in enumerate(kv_lengths))
    stages = []
    for group in _page_groups(pages, limits.scratch_pages):
        reqs = tuple(i for i in range(group.start, group.stop) if pages[i])
        counts = tuple(pages[i] for i in reqs)
        first = tuple(accumulate(counts, initial=0))[:-1]
        if token_major:
            spans = None
            if limits.paged_only:
                keys = tuple(PAGE_TOKENS * f for f in first)
            else:
                keys = tuple(accumulate((kv_lengths[i] for i in reqs), initial=0))[:-1]
                spans = (keys, tuple(kv_lengths[i] for i in reqs))
            token_calls = _token_calls(reqs, starts, query_lengths, kv_lengths, keys)
            stages.append(Stage(reqs, counts, first, (), (), (), token_calls, spans))
            continue
        calls = []
        current = []
        tiles = 0
        split_calls = []
        split_pieces = []
        split_rows = 0
        complete = [
            Piece(r, starts[r], query_lengths[r], kv_lengths[r], page)
            for r, page in zip(reqs, first, strict=True)
        ]
        ragged = _ragged_calls(complete, limits)
        fused = {p.request for c in ragged for p in c.pieces}
        for item in complete:
            r, page, q = item.request, item.first_page, item.rows
            if r in fused:
                if current:
                    calls.append(Call(tuple(current)))
                    current = []
                continue
            if q <= min(2304, limits.split_capacity) and kv_lengths[r] >= 2048:
                if split_rows + q > limits.split_capacity:
                    split_calls.append(_split_call(split_pieces, limits))
                    split_pieces = []
                    split_rows = 0
                split_pieces.append(item)
                split_rows += q
                if current:
                    calls.append(Call(tuple(current)))
                    current = []
                continue
            for offset in range(0, q, limits.rows_per_piece):
                n = min(limits.rows_per_piece, q - offset)
                nt = ceildiv(n, QUERY_TILE)
                if current and (
                    nt != tiles
                    or (len(current) + 1) * nt * limits.query_heads > limits.sms
                    or current[-1].step_row + current[-1].rows != starts[r] + offset
                ):
                    calls.append(Call(tuple(current)))
                    current = []
                tiles = nt
                # Bottom-right alignment gives the same absolute key position for every row.
                current.append(
                    Piece(r, starts[r] + offset, n, kv_lengths[r] - q + offset + n, page)
                )
        if current:
            calls.append(Call(tuple(current)))
        if split_pieces:
            split_calls.append(_split_call(split_pieces, limits))
        stages.append(Stage(reqs, counts, first, tuple(calls), tuple(split_calls), ragged))
    return ContextPlan(tuple(stages))
