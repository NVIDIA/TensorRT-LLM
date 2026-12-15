# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How long context chunks are split over the attention-DP ranks of a context worker (pure Python).

Under attention DP a context worker runs its ranks in lockstep: every step costs about a fixed part plus the busiest
rank's tokens, so a rank holding one long prompt's chunk sets the step while the other ranks idle. This module plans
how such a chunk is shared (``ctx_split_prefill.py`` runs the plan): the ranks that are lighter this step each compute
a contiguous slice of the chunk's rows, and every rank that holds a copy of the request ends the step with the whole
chunk's KV.

The plan is computed identically on every rank from all-gathered integers only, so the ranks agree without another
exchange. Rules:

* Water-fill: the slices raise the light ranks to a common level that minimises the step's busiest rank, under each
  rank's token budget.
* Interior slice boundaries sit on absolute page multiples, so no KV page is written by two ranks in one step and the
  KV exchange copies whole pages.
* The owner (the rank that holds the request) computes the tail slice: it samples the request's next token.
* A helper slice below ``min_slice`` tokens is dropped; when no helper slice remains the chunk runs whole on its owner.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Collection, Dict, List, Mapping, Optional, Sequence, Tuple

KIND_NONE = 0
# A request this rank would let the others help with; not registered yet.
KIND_CANDIDATE = 1
# A registered request, announced by its owner every step while its prompt runs.
KIND_REGISTERED = 2

# A rank's all-gather row: load, flags, room, then entries of (kind, request id, position, chunk, prompt length).
ROW_HEAD = 3
ENTRY_INTS = 5
# The rank can take helper slices this step (its batch, sequence slots and logits allow extra rows).
FLAG_HELPER = 1
# The room of a rank that does not report its KV pool.
NO_ROOM_LIMIT = 1 << 62


@dataclass(frozen=True)
class Slice:
    rank: int
    start: int  # absolute token position of the slice's first row
    length: int

    @property
    def end(self) -> int:
        return self.start + self.length


@dataclass(frozen=True)
class Announcement:
    """One entry of a rank's row in the step's all-gather."""

    load: int  # tokens this rank forwards this step (context chunks, generation tokens, padding requests)
    kind: int = KIND_NONE
    request_id: int = -1
    position: int = 0  # the request's context_current_position
    chunk: int = 0  # its context_chunk_size this step (0: not scheduled this step)
    prompt_len: int = 0


@dataclass(frozen=True)
class Registration:
    """A request every rank holds a copy of: positions [0, synced) are identical on every rank.

    ``held``: the copies' capacity in tokens when it is past ``synced`` (a split that some rank refused had already
    grown them to its chunk's end); the copies hold ``max(synced, held)`` tokens of KV."""

    request_id: int
    owner: int
    prompt_len: int
    synced: int
    held: int = 0

    @property
    def held_end(self) -> int:
        return max(self.synced, self.held)


@dataclass(frozen=True)
class Decision:
    """This step's split of ``[chunk_start, chunk_end)`` of ``request_id`` (owned by ``owner``)."""

    request_id: int
    owner: int
    prompt_len: int
    chunk_start: int
    chunk_end: int
    slices: Tuple[Slice, ...]
    # The owner copies its pages of [sync_from, chunk_start) to every other rank first.
    sync_from: int
    # The split registers the request (its first split).
    registers: bool


def _pages(tokens: int, page: int) -> int:
    return (int(tokens) + page - 1) // page


def _water_level(loads: Sequence[int], caps: Sequence[int], total: int) -> int:
    """Smallest h with sum_r min(caps[r], max(0, h - loads[r])) >= total (bisection on integers)."""
    lo, hi = 0, max(lv + c for lv, c in zip(loads, caps))
    if sum(caps) < total:
        return hi
    while lo < hi:
        mid = (lo + hi) // 2
        filled = sum(min(c, max(0, mid - lv)) for lv, c in zip(loads, caps))
        if filled >= total:
            hi = mid
        else:
            lo = mid + 1
    return lo


def plan_chunk_split(
    chunk_start: int,
    chunk_len: int,
    owner: int,
    loads: Sequence[int],
    budget: int,
    helpers: Sequence[int],
    page: int,
    min_slice: int,
) -> List[Slice]:
    """Plan one chunk ``[chunk_start, chunk_start + chunk_len)`` of a request owned by ``owner``.

    ``loads[r]``: tokens rank ``r`` runs this step besides this chunk (the owner's excludes it). ``budget``: the
    per-rank token budget (max_num_tokens). ``helpers``: ranks allowed to take a slice. Returns slices in position
    order with the owner's last; ``[Slice(owner, start, len)]`` when no split lowers the step's busiest rank.
    """
    world = len(loads)
    whole = [Slice(owner, chunk_start, chunk_len)]
    if chunk_len <= 0 or not helpers:
        return whole
    ranks = sorted(set(int(r) for r in helpers if 0 <= int(r) < world and int(r) != owner))
    if not ranks:
        return whole
    part = [owner] + ranks
    loads_p = [int(loads[r]) for r in part]
    caps = [max(0, int(budget) - lv) for lv in loads_p]
    caps[0] = chunk_len  # the owner already holds the chunk within its budget
    h = _water_level(loads_p, caps, chunk_len)
    want = {r: min(c, max(0, h - lv)) for r, lv, c in zip(part, loads_p, caps)}
    # Helpers in rank order from chunk_start; every boundary after the first slice's start is a page multiple.
    slices: List[Slice] = []
    pos = chunk_start
    end = chunk_start + chunk_len
    for r in ranks:
        n = want[r]
        if n <= 0:
            continue
        stop = ((pos + n) // page) * page
        stop = min(
            stop, ((end - 1) // page) * page
        )  # the owner keeps at least the last (partial) page
        if stop - pos < min_slice:
            continue
        slices.append(Slice(r, pos, stop - pos))
        pos = stop
    if not slices:
        return whole
    slices.append(Slice(owner, pos, end - pos))
    others = [int(lv) for i, lv in enumerate(loads) if i != owner]
    before = max(max(others) if others else 0, int(loads[owner]) + chunk_len)
    after_load = [int(lv) for lv in loads]
    for s in slices:
        after_load[s.rank] += s.length
    if max(after_load) >= before:
        return whole
    return slices


def plan_multi_split(
    chunks: Sequence[Tuple[int, int, int]],
    loads: Sequence[int],
    budget: int,
    page: int,
    min_slice: int,
    helpers: Optional[Sequence[int]] = None,
) -> List[List[Slice]]:
    """Plan several chunks ``(owner, chunk_start, chunk_len)`` in one step; ``loads[r]`` counts every chunk rank ``r``
    owns. Water-fill to one level ``h`` over every rank: each owner keeps up to ``h`` of its own chunks (at least the
    last partial page), the other ranks take helper slices from the chunk's start, in rank order, up to ``h`` and the
    budget, each ending on the page boundary nearest its share. Only ranks in ``helpers`` (default: every rank) take
    slices of chunks they do not own. Returns per chunk its slices in position order with the owner's last (one slice:
    not split)."""
    world = len(loads)
    helper_set = None if helpers is None else set(int(x) for x in helpers)
    can_help = [helper_set is None or r in helper_set for r in range(world)]
    own = [0] * world
    for o, _, n in chunks:
        own[o] += n
    base = [int(loads[r]) - own[r] for r in range(world)]
    caps = [max(int(budget) - base[r], own[r]) if can_help[r] else own[r] for r in range(world)]
    h = _water_level(base, caps, sum(n for _, _, n in chunks))
    order = sorted(range(len(chunks)), key=lambda i: (-chunks[i][2], chunks[i][0], chunks[i][1]))
    keep = [0] * len(chunks)
    room = [max(0, h - base[r]) for r in range(world)]
    for i in order:
        o, start, n = chunks[i]
        end = start + n
        min_keep = end - ((end - 1) // page) * page
        keep[i] = max(min(n, room[o]), min_keep)
        room[o] = max(0, room[o] - keep[i])
    cur = list(base)
    for i, (o, _, _) in enumerate(chunks):
        cur[o] += keep[i]
    out: List[List[Slice]] = [[] for _ in chunks]
    for i in order:
        o, start, n = chunks[i]
        end = start + n
        last_page = ((end - 1) // page) * page  # the owner keeps at least the last (partial) page
        target = end - keep[i]  # where the owner's share starts
        pos = start
        for r in range(world):
            if r == o or not can_help[r] or pos >= min(target, last_page):
                continue
            take = min(h - cur[r], int(budget) - cur[r], target - pos)
            if take <= 0:
                continue
            stop = ((pos + take + page // 2) // page) * page
            stop = min(stop, ((pos + int(budget) - cur[r]) // page) * page, last_page)
            if stop - pos < min_slice:
                continue
            out[i].append(Slice(r, pos, stop - pos))
            cur[r] += stop - pos
            pos = stop
        cur[o] += (end - pos) - keep[i]
        out[i].append(Slice(o, pos, end - pos))
    return out


def pack_row(
    load: int,
    entries: Sequence[Announcement],
    width: int,
    flags: int = FLAG_HELPER,
    room: int = NO_ROOM_LIMIT,
) -> List[int]:
    """One rank's all-gather row: ``load``, ``flags``, ``room`` (KV pages copies may still take on this rank; negative:
    its pool is past the copies' ceiling), then ``width`` entries of (kind, request id, position, chunk, prompt
    length); unused entries are KIND_NONE."""
    row = [int(load), int(flags), int(room)]
    for e in list(entries)[:width]:
        row += [e.kind, e.request_id, e.position, e.chunk, e.prompt_len]
    row += [KIND_NONE, -1, 0, 0, 0] * (width - min(len(entries), width))
    return row


def unpack_row(row: Sequence[int]) -> Tuple[int, List[Announcement]]:
    load = int(row[0])
    out = []
    for i in range(ROW_HEAD, len(row) - ENTRY_INTS + 1, ENTRY_INTS):
        kind, rid, pos, chunk, plen = (int(x) for x in row[i : i + ENTRY_INTS])
        if kind != KIND_NONE:
            out.append(Announcement(load, kind, rid, pos, chunk, plen))
    return load, out


def decide_many(
    rows: Sequence[Sequence[int]],
    registrations: Sequence[Registration],
    budget: int,
    max_sync: int,
    min_slice: int,
    max_requests: int,
    page: int,
    max_copy_pages: Optional[int] = None,
) -> Tuple[List[int], List[Decision]]:
    """Every rank runs this on the same all-gathered rows (``pack_row``) and gets the same answer.

    Returns ``(ended, decisions)``: the registered request ids whose registration ends now (the owner no longer
    announces it, or its copies fell more than ``max_sync`` tokens behind), and this step's splits. Registered requests
    with a chunk this step are split; while fewer than ``max_requests`` are registered, the candidates of the busiest
    ranks join (lowest rank on ties; earlier positions at most ``max_sync``). With one chunk the plan is
    ``plan_chunk_split``'s; with several, ``plan_multi_split``'s. Only ranks whose row carries ``FLAG_HELPER`` take
    slices of requests they do not own. No split when it would not lower the step's busiest rank.

    ``max_copy_pages`` bounds the KV pages a rank holds for copies of other ranks' requests: a copy holds its
    request's pages up to ``Registration.held_end``, on every rank but the owner. A registered request whose next
    split would take some rank past the bound ends its registration; a candidate that would is passed over.

    A row also carries its rank's room: the KV pages copies may still take there (``NO_ROOM_LIMIT``: not reported). A
    registration whose next split would grow some rank's copies past its room ends, a candidate that would is passed
    over, and a rank with negative room ends every registration it holds a copy of, which frees those copies."""
    world = len(rows)
    loads, entries = [], []
    for row in rows:
        load, ents = unpack_row(row)
        loads.append(load)
        entries.append(ents)
    helpers = [r for r in range(world) if int(rows[r][1]) & FLAG_HELPER]
    ended, kept = [], []
    for reg in sorted(registrations, key=lambda g: g.request_id):
        e = next(
            (
                x
                for x in entries[reg.owner]
                if x.kind == KIND_REGISTERED and x.request_id == reg.request_id
            ),
            None,
        )
        if e is None or e.position < reg.synced or e.position - reg.synced > max_sync:
            ended.append(reg.request_id)
        else:
            kept.append((reg, e))
    room = [int(row[2]) for row in rows]
    bound = NO_ROOM_LIMIT if max_copy_pages is None else max_copy_pages
    limited = max_copy_pages is not None or any(x < NO_ROOM_LIMIT for x in room)
    copy_pages = [0] * world  # pages each rank holds for copies, after this step's splits
    grown = [0] * world  # pages this step's splits add to each rank's copies

    def fits(others: Sequence[int], n: int) -> bool:
        return all(copy_pages[r] + n <= bound and grown[r] + n <= room[r] for r in others)

    if limited:
        for reg, _ in kept:
            for r in range(world):
                copy_pages[r] += _pages(reg.held_end, page) if r != reg.owner else 0
        within = []
        for reg, e in kept:
            grow = (
                _pages(e.position + e.chunk, page) - _pages(reg.held_end, page)
                if e.chunk > 0
                else 0
            )
            others = [r for r in range(world) if r != reg.owner]
            if any(room[r] < 0 for r in others) or (grow > 0 and not fits(others, grow)):
                ended.append(reg.request_id)
                for r in others:
                    copy_pages[r] -= _pages(reg.held_end, page)
                continue
            for r in others:
                copy_pages[r] += max(0, grow)
                grown[r] += max(0, grow)
            within.append((reg, e))
        kept = within
    # (owner, entry, sync_from, registers)
    work = [(reg.owner, e, reg.synced, False) for reg, e in kept if e.chunk > 0]
    free = max_requests - len(kept)
    if free > 0:
        held = {reg.request_id for reg, _ in kept}
        cands = [
            (loads[r], -r, e)
            for r in range(world)
            for e in entries[r]
            if e.kind == KIND_CANDIDATE
            and e.chunk > 0
            and e.position <= max_sync
            and e.request_id not in held
        ]
        cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
        for _, neg_r, e in cands:
            if free <= 0:
                break
            owner = -neg_r
            if limited:
                need = _pages(e.position + e.chunk, page)
                others = [r for r in range(world) if r != owner]
                if not fits(others, need):
                    continue
                for r in others:
                    copy_pages[r] += need
                    grown[r] += need
            work.append((owner, e, 0, True))
            free -= 1
    if not work:
        return ended, []
    if len(work) == 1:
        owner, e, _, _ = work[0]
        base = list(loads)
        base[owner] -= e.chunk
        plans = [
            plan_chunk_split(
                e.position,
                e.chunk,
                owner,
                base,
                budget,
                [r for r in helpers if r != owner],
                page,
                min_slice,
            )
        ]
    else:
        plans = plan_multi_split(
            [(o, e.position, e.chunk) for o, e, _, _ in work],
            loads,
            budget,
            page,
            min_slice,
            helpers,
        )
        after = list(loads)
        for (o, e, _, _), slices in zip(work, plans):
            for s in slices:
                after[s.rank] += s.length
            after[o] -= e.chunk
        if max(after) >= max(loads):
            return ended, []
    decisions = [
        Decision(
            e.request_id,
            o,
            e.prompt_len,
            e.position,
            e.position + e.chunk,
            tuple(slices),
            sync_from,
            registers,
        )
        for (o, e, sync_from, registers), slices in zip(work, plans)
        if len(slices) > 1
    ]
    return ended, decisions


def settle_step(
    registrations: Mapping[int, Registration],
    decisions: Sequence[Decision],
    failed: Collection[int],
) -> Tuple[Dict[int, Registration], List[int]]:
    """The registrations after a step's ``decisions`` were prepared, and the requests whose copies are freed now (their
    registrations end). Every rank calls this with the same arguments.

    Before the step's vote every rank but a decision's owner grew its copy to the chunk's end. ``failed``: the
    requests some rank could not run (the step then runs unsplit). Their registrations and copies end, as do the
    copies a first split made in that step. A registered request split beside them keeps its registration and its
    grown copies, which ``held`` records. Without ``failed`` every split request is synced to its chunk's end, and one
    whose prompt is done ends."""
    regs = dict(registrations)
    freed: List[int] = []
    for d in decisions:
        rid = d.request_id
        old = regs.get(rid)
        held = max(old.held if old is not None else 0, d.chunk_end)
        if failed and (rid in failed or d.registers or old is None):
            regs.pop(rid, None)
            freed.append(rid)
        elif failed:
            regs[rid] = replace(old, held=held)
        elif d.chunk_end >= d.prompt_len:
            regs.pop(rid, None)
            freed.append(rid)
        else:
            regs[rid] = Registration(rid, d.owner, d.prompt_len, d.chunk_end, held)
    return regs, freed


def move_pages(slices: Sequence[Slice], world: int, page: int) -> List[Tuple[int, int]]:
    """Per rank (rank order), the page ordinals [first, end) its slice writes ((0, 0): none)."""
    out = [(0, 0)] * world
    for s in slices:
        if s.length > 0:
            out[s.rank] = (s.start // page, _pages(s.end, page))
    return out
