# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host plan for bottom-right causal attention over BF16 pages staged from global FP8 KV."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import accumulate, groupby
from typing import NamedTuple, Sequence

import torch

PAGE_TOKENS = 32
QUERY_TILE = 256
# Query rows of one wave of 16-row tiles; the tile kernel takes a query of up to 1.5 waves.
SHARED_QUERY_ROWS = 2048
# A step whose busiest rank has fewer rows keeps every head local.
MIN_SHARED_QUERY_ROWS = 256
INT32_MAX = 2**31 - 1

# Costs of the head exchange in causal pairs of a 64-head local cuDNN call on SM103. A rank's
# shared heads run as one call (eight query heads per KV head) at 17/16 of that rate; a short
# query over at least TILE_HEAD_KEYS keys runs alone on 16-row tiles at 5/4.
_UNIT_RATE = (17, 16)
_UNIT_TILE = (5, 4)
TILE_HEAD_KEYS = 1 << 18
# Fixed costs of one local request and of one shared head (launches and copy latency).
_LOCAL_REQUEST = 1 << 20
_UNIT_FIXED = 4 << 20
# Moving one head's E4M3 K/V token, or its BF16 Q and O row, to another rank; staging one sent
# head's K/V token on the owner.
_UNIT_TOKEN = 48
_UNIT_ROW = 768
_STAGE_TOKEN = 24
# Smallest head worth moving, and the most requests one step shares.
_MIN_UNIT = 8 << 20
_MAX_SHARED_REQUESTS = 16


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
        if self.query_heads != 8 or self.sms != 152:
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


class SharedRequest(NamedTuple):
    rank: int
    request: int
    # Rank that attends each of the request's eight KV heads; the owner may keep some.
    heads: tuple[int, ...]


def staging_capacity(sent: int, send_pages: int, staging_pages: int) -> int:
    """Pages of one local K or V staging group below an owner's `sent` send pages."""
    return min(staging_pages, (send_pages - sent) // 2) if sent else staging_pages


def balanced_head_plan(
    batches: Sequence[tuple[list[int], list[int]]], send_pages: int, staging_pages: int
) -> tuple[SharedRequest, ...]:
    """Move whole KV heads of the slowest ranks' requests so that every rank finishes together.

    All ranks compute the same plan. An owner's send pages and local staging share `send_pages`."""
    ranks = len(batches)
    costs = []
    pages = []
    candidates = []
    for q, kv in batches:
        costs.append(
            [n * (2 * k - n + 1) // 2 + _LOCAL_REQUEST for n, k in zip(q, kv, strict=True)]
        )
        pages.append([ceildiv(k, PAGE_TOKENS) for k in kv])
        eligible = [i for i, c in enumerate(costs[-1]) if c >= 8 * _MIN_UNIT]
        # Largest first; ties keep request order on every rank.
        candidates.append(sorted(eligible, key=lambda i, c=costs[-1]: (-c[i], i)))
    finish = [sum(c) for c in costs]
    peak = best = max(finish)
    local = [set(range(len(p))) for p in pages]
    sent = [0] * ranks

    def fits(rank: int, i: int) -> bool:
        capacity = staging_capacity(sent[rank] + pages[rank][i], send_pages, staging_pages)
        return all(pages[rank][j] <= capacity for j in local[rank] if j != i)

    chosen = []
    count = 0
    while len(chosen) < _MAX_SHARED_REQUESTS:
        pick = None
        for rank in sorted(range(ranks), key=lambda r: (-finish[r], r)):
            i = next((i for i in candidates[rank] if fits(rank, i)), None)
            if i is not None:
                pick = rank, i
                break
        if pick is None:
            break
        rank, i = pick
        candidates[rank].remove(i)
        local[rank].remove(i)
        n = batches[rank][0][i]
        tokens = pages[rank][i] * PAGE_TOKENS
        sent[rank] += pages[rank][i]
        finish[rank] -= costs[rank][i]
        tiled = n <= 3 * SHARED_QUERY_ROWS // 2 and batches[rank][1][i] >= TILE_HEAD_KEYS
        num, den = _UNIT_TILE if tiled else _UNIT_RATE
        unit = (costs[rank][i] - _LOCAL_REQUEST) * num // (8 * den) + _UNIT_FIXED
        move = tokens * (_UNIT_TOKEN + _STAGE_TOKEN) + n * _UNIT_ROW
        heads = []
        for _ in range(8):
            r = min(range(ranks), key=lambda j: (finish[j] + (0 if j == rank else move), j))
            finish[r] += unit + (0 if r == rank else tokens * _UNIT_TOKEN + n * _UNIT_ROW)
            if r != rank:
                finish[rank] += tokens * _STAGE_TOKEN
            heads.append(r)
        # The owner's own heads come first, so it sends one contiguous range of heads.
        heads.sort(key=lambda r: r != rank)
        chosen.append(SharedRequest(rank, i, tuple(heads)))
        if max(finish) < best:
            best, count = max(finish), len(chosen)
    # Sharing adds two synchronization points per layer: require a 1/32 reduction.
    return tuple(chosen[:count]) if 32 * best <= 31 * peak else ()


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
    group_pages: int | None = None,
) -> ContextPlan:
    """Group complete KV histories by staging capacity, and partition only query rows for FMHA.

    `token_major` stages whole requests token-major; `group_pages` caps every staging group."""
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
    capacity = limits.scratch_pages if group_pages is None else group_pages
    if max(pages, default=0) > capacity:
        raise ValueError("every local history must fit in one staging group")
    stages = []
    for group in _page_groups(pages, capacity):
        reqs = tuple(i for i in range(group.start, group.stop) if pages[i])
        counts = tuple(pages[i] for i in reqs)
        first = tuple(accumulate(counts, initial=0))[:-1]
        if token_major:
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
