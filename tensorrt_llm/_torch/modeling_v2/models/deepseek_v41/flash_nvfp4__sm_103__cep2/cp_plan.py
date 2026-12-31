# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Token placement of attention context parallelism (``enable_attention_cp``).

Every rank of an attention-CP group holds the same scheduled batch and a full
KV-cache replica. A plan gives each rank one contiguous slice ("entry") of
every request: context chunks are split over the group (or run whole on one
rank when short), and generation rows are replicated. Each rank computes the
queries of its entries and publishes the KV rows they produce to the group.

The plan is a pure function of host-side batch fields, so every rank derives
the same placement without communication. This module has no torch
dependency.
"""

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class AttentionCpEntry:
    """One request's slice on one rank: query rows ``[start, start + length)``.

    ``start`` is an absolute token position. A context request whose chunk
    runs on other ranks keeps a zero-length entry at the chunk start, so every
    rank prepares the request's cache tables.
    """

    start: int
    length: int


@dataclass(frozen=True)
class AttentionCpPlan:
    """Placement of one scheduled batch over an attention-CP group.

    Requests are in batch order: ``num_contexts`` context requests, then the
    generation requests.
    """

    cp_size: int
    cp_rank: int
    num_contexts: int
    group_starts: tuple[int, ...]
    """Absolute position of each request's first scheduled row."""
    group_lengths: tuple[int, ...]
    """Number of scheduled rows of each request (the whole chunk)."""
    entries: tuple[tuple[AttentionCpEntry, ...], ...]
    """``entries[rank][request]``: the request's slice on ``rank``."""
    logits_owners: tuple[int, ...]
    """Rank whose rows produce each request's last-token hidden state."""
    _rank_rows: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_rank_rows",
            tuple(sum(entry.length for entry in rank_entries) for rank_entries in self.entries),
        )

    @property
    def num_requests(self) -> int:
        return len(self.group_lengths)

    @property
    def local_entries(self) -> tuple[AttentionCpEntry, ...]:
        """This rank's entries, one per request."""
        return self.entries[self.cp_rank]

    @property
    def rank_num_rows(self) -> tuple[int, ...]:
        """Number of query rows each rank computes."""
        return self._rank_rows

    @property
    def num_local_rows(self) -> int:
        return self._rank_rows[self.cp_rank]

    def group_row_ranges(self, rank: int | None = None) -> list[tuple[int, int]]:
        """``(begin, length)`` of a rank's rows in the packed group batch.

        The group batch packs every request's scheduled rows in request order;
        the rank's packed rows are these ranges concatenated in order.
        """
        rank = self.cp_rank if rank is None else rank
        ranges = []
        offset = 0
        for request, entry in enumerate(self.entries[rank]):
            if entry.length:
                ranges.append((offset + entry.start - self.group_starts[request], entry.length))
            offset += self.group_lengths[request]
        return ranges

    def local_logits_rows(self) -> list[int]:
        """Packed local rows holding the last token of the requests this rank owns."""
        rows = []
        offset = 0
        for request, entry in enumerate(self.local_entries):
            if self.logits_owners[request] == self.cp_rank:
                last = self.group_starts[request] + self.group_lengths[request] - 1
                if not entry.start <= last < entry.start + entry.length:
                    raise ValueError("The logits owner must compute the request's last row")
                rows.append(offset + last - entry.start)
            offset += entry.length
        return rows

    def logits_gather_order(self) -> tuple[list[int], list[int]]:
        """Per-rank counts of owned logits rows, and each request's index into
        their rank-major concatenation."""
        counts = [0] * self.cp_size
        order = []
        for owner in self.logits_owners:
            order.append(counts[owner])
            counts[owner] += 1
        bases = [sum(counts[:rank]) for rank in range(self.cp_size)]
        return counts, [bases[owner] + index for owner, index in zip(self.logits_owners, order)]


def _split_points(start: int, length: int, parts: int, alignment: int) -> list[int]:
    """Monotone boundaries of ``parts`` near-equal slices; interior ones aligned."""
    end = start + length
    points = [start]
    for part in range(1, parts):
        point = start + part * length // parts
        point -= point % alignment
        points.append(min(end, max(points[-1], point)))
    points.append(end)
    return points


def build_attention_cp_plan(
    context_starts: Sequence[int],
    context_lengths: Sequence[int],
    context_keys: Sequence[int],
    generation_starts: Sequence[int],
    generation_lengths: Sequence[int],
    generation_keys: Sequence[int],
    *,
    cp_size: int,
    cp_rank: int,
    min_split_tokens: int,
    alignment: int = 2,
    context_replay_ends: Sequence[int] | None = None,
) -> AttentionCpPlan:
    """Place one scheduled batch over an attention-CP group.

    Args:
        context_starts: Absolute position of each context chunk's first row.
        context_lengths: Rows of each context chunk (positive).
        context_keys: Stable integer per context request (its request id).
            Selects which rank computes the tail of a split chunk, so tails,
            and the final-window work that follows them, spread over ranks.
        generation_starts: Absolute position of each generation request's rows.
        generation_lengths: Rows of each generation request (positive).
        generation_keys: Stable integer per generation request; selects the
            rank whose replicated rows produce its logits.
        cp_size: Ranks in the group.
        cp_rank: This rank.
        min_split_tokens: Shorter context chunks run whole on one rank.
        alignment: Interior split points are multiples of this absolute
            position, so compression groups never straddle ranks.
        context_replay_ends: Absolute end of each context chunk's Encoder
            recovery rows, or its start when it has none. A split chunk keeps
            these rows in its first slice, so one rank rebuilds the Encoder
            state from the reconstruction boundary; the other slices split the
            rest of the chunk.

    Returns:
        The plan. Each context request has one entry per rank; each rank's
        packed rows are its entries' rows in request order.
    """
    if cp_size < 1 or not 0 <= cp_rank < cp_size:
        raise ValueError(f"Invalid attention-CP rank {cp_rank} of {cp_size}")
    if alignment < 1 or min_split_tokens < 1:
        raise ValueError("Attention-CP alignment and min_split_tokens must be positive")
    if not (len(context_starts) == len(context_lengths) == len(context_keys)):
        raise ValueError("Attention-CP context fields must have one value per request")
    if not (len(generation_starts) == len(generation_lengths) == len(generation_keys)):
        raise ValueError("Attention-CP generation fields must have one value per request")
    if any(length <= 0 for length in (*context_lengths, *generation_lengths)):
        raise ValueError("Attention-CP requests must schedule at least one row")
    if any(start < 0 for start in (*context_starts, *generation_starts)):
        raise ValueError("Attention-CP start positions must be nonnegative")
    if context_replay_ends is None:
        context_replay_ends = context_starts
    if len(context_replay_ends) != len(context_starts) or any(
        not start <= replay_end <= start + length
        for start, length, replay_end in zip(context_starts, context_lengths, context_replay_ends)
    ):
        raise ValueError("Attention-CP recovery rows must lie within their context chunks")

    num_contexts = len(context_lengths)
    entries: list[list[AttentionCpEntry | None]] = [[None] * num_contexts for _ in range(cp_size)]
    load = [0] * cp_size
    owners = [0] * num_contexts
    whole = []
    for request, (start, length, key, replay_end) in enumerate(
        zip(context_starts, context_lengths, context_keys, context_replay_ends)
    ):
        if cp_size == 1 or length < max(min_split_tokens, cp_size * alignment):
            whole.append(request)
            continue
        points = _split_points(start, length, cp_size, alignment)
        # Round up to the alignment, like every interior split point.
        first_end = min(start + length, replay_end + (-replay_end) % alignment)
        if points[1] < first_end:
            end = start + length
            points = [start, *_split_points(first_end, end - first_end, cp_size - 1, alignment)]
        for part in range(cp_size):
            rank = (part + key) % cp_size
            entries[rank][request] = AttentionCpEntry(points[part], points[part + 1] - points[part])
            load[rank] += points[part + 1] - points[part]
            if points[part] < points[part + 1]:
                # Slices are visited in position order: the last nonempty one is the tail.
                owners[request] = rank

    # Longest first onto the least-loaded rank; the key rotates ties.
    for request in sorted(whole, key=lambda r: -context_lengths[r]):
        key = context_keys[request]
        rank = min(range(cp_size), key=lambda r: (load[r], (r - key) % cp_size))
        start, length = context_starts[request], context_lengths[request]
        for other in range(cp_size):
            entries[other][request] = AttentionCpEntry(start, length if other == rank else 0)
        load[rank] += length
        owners[request] = rank

    generation = tuple(
        AttentionCpEntry(start, length)
        for start, length in zip(generation_starts, generation_lengths)
    )
    return AttentionCpPlan(
        cp_size=cp_size,
        cp_rank=cp_rank,
        num_contexts=num_contexts,
        group_starts=(*context_starts, *generation_starts),
        group_lengths=(*context_lengths, *generation_lengths),
        entries=tuple((*rank_entries, *generation) for rank_entries in entries),
        logits_owners=(*owners, *(key % cp_size for key in generation_keys)),
    )
