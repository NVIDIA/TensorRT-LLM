# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Which part of a layer group each rank holds, and the transfer rules that read it.

The ranks that serve one request on one pipeline stage form a request group: the grid of
``role_layout.GRID_DIMENSIONS``, which ``grid_place`` flattens. Ulysses CP is part of attention
TP, so it is not a separate dimension. A layer group's placement names the dimensions that split
its heads and the dimensions that deal its pages round-robin. Ranks that differ only along the
other dimensions, the replica dimensions, hold identical bytes.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple, Optional, Sequence

import numpy as np

from tensorrt_llm._torch.disaggregation.base import CacheKind
from tensorrt_llm._torch.disaggregation.base.role_layout import (
    GRID_DIMENSIONS,
    RankTopology,
    grid_place,
)
from tensorrt_llm.math_utils import ceil_div


@dataclass(frozen=True)
class Shard:
    """Index ``index`` among ``count`` ranks.

    Heads read it as a contiguous range of ``1 / count`` of the heads. Pages read it as the
    residue class of the global pages ``g`` with ``g % count == index``.
    """

    count: int = 1
    index: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.index < self.count:
            raise ValueError(f"Shard index {self.index} is outside {self.count} ranks")


def shard_of(topology: RankTopology, dims: Sequence[str]) -> Shard:
    """The place of a rank among the ranks of its request group along ``dims``."""
    return Shard(*grid_place(topology, dims))


def request_group_size(topology: RankTopology) -> int:
    """The number of ranks that serve one request on the pipeline stage of ``topology``."""
    return grid_place(topology, GRID_DIMENSIONS)[0]


@dataclass(frozen=True)
class Placement:
    """The request-group dimensions that split a layer group's heads and deal its pages.

    Attributes:
        head_dims: Dimensions from ``GRID_DIMENSIONS``, outer to inner, whose ranks hold
            different heads.
        page_dims: Dimensions, outer to inner, whose ranks hold different global pages.

    Raises:
        ValueError: If a dimension is not in ``GRID_DIMENSIONS`` or occurs twice.
    """

    head_dims: tuple[str, ...]
    page_dims: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "head_dims", tuple(self.head_dims))
        object.__setattr__(self, "page_dims", tuple(self.page_dims))
        dims = self.head_dims + self.page_dims
        unknown = [dim for dim in dims if dim not in GRID_DIMENSIONS]
        if unknown or len(set(dims)) != len(dims):
            raise ValueError(
                f"A placement names each of {GRID_DIMENSIONS} at most once; got heads over "
                f"{self.head_dims} and pages over {self.page_dims}"
            )

    def heads(self, topology: RankTopology) -> Shard:
        """The head range of the rank, in units of one rank's share."""
        return shard_of(topology, self.head_dims)

    def pages(self, topology: RankTopology) -> Shard:
        """The global pages of the rank: ``g`` with ``g % count == index``."""
        return shard_of(topology, self.page_dims)

    def replica_dims(self) -> tuple[str, ...]:
        """The dimensions along which ranks hold identical bytes."""
        return tuple(dim for dim in GRID_DIMENSIONS if dim not in self.head_dims + self.page_dims)

    def whole_heads(self) -> Placement:
        """The placement of a view that every rank holds with all heads, such as index keys."""
        return Placement(head_dims=(), page_dims=self.page_dims)

    def matches(self, other: Placement, topology: RankTopology) -> bool:
        """Whether both placements describe the same data on a rank with this topology."""

        def nontrivial(dims: tuple[str, ...]) -> tuple[str, ...]:
            return tuple(dim for dim in dims if shard_of(topology, (dim,)).count > 1)

        return (nontrivial(self.head_dims), nontrivial(self.page_dims)) == (
            nontrivial(other.head_dims),
            nontrivial(other.page_dims),
        )

    def __str__(self) -> str:
        def over(dims: tuple[str, ...]) -> str:
            return f"over {' x '.join(dims)}" if dims else "whole"

        return f"heads {over(self.head_dims)}, pages {over(self.page_dims)}"

    def to_dict(self) -> dict:
        return {"head_dims": list(self.head_dims), "page_dims": list(self.page_dims)}

    @classmethod
    def from_dict(cls, data: dict) -> Placement:
        return cls(head_dims=tuple(data["head_dims"]), page_dims=tuple(data["page_dims"]))


# Target attention: TP ranks split heads, Helix CP ranks deal pages.
ATTENTION_PLACEMENT = Placement(head_dims=("tp",), page_dims=("cp",))
# DKV target pages: each rank stores every head of the pages that it owns.
DKV_PLACEMENT = Placement(head_dims=(), page_dims=("tp",))
# Standalone draft heads and sharded recurrent state: every rank owns a head range of all pages.
HEAD_SHARDED_PLACEMENT = Placement(head_dims=("tp", "cp"))
# Recurrent state that every rank of the request group holds in full.
REPLICATED_PLACEMENT = Placement(head_dims=())


def implied_placement(kind: CacheKind, *, attention_dp: bool, tp_size: int) -> Placement:
    """The placement that a layer group without a stated placement holds.

    ``RankInfo`` leaves a placement off the wire when it matches this rule, and the decoded
    group then holds None. Attention-DP workers with more than one DP group keep a whole copy
    of recurrent state on each rank.
    """
    if kind == CacheKind.STATE:
        return REPLICATED_PLACEMENT if attention_dp and tp_size > 1 else HEAD_SHARDED_PLACEMENT
    return ATTENTION_PLACEMENT


def require_divides(what: str, local: int, peer: int) -> None:
    """Raise ``ValueError`` unless the larger of two counts is a multiple of the smaller."""
    if max(local, peer) % min(local, peer):
        raise ValueError(
            f"PeerRegistrar: {what} must divide one another (local={local}, peer={peer})"
        )


def connected(local: Shard, peer_count: int) -> range:
    """The peer ranks along one dimension that a rank at ``local`` exchanges KV with.

    Each rank of the side with more ranks connects to one rank of the other side. Each rank of
    the other side connects to ``larger // smaller`` consecutive ranks.
    """
    if local.count <= peer_count:
        width = peer_count // local.count
        return range(local.index * width, (local.index + 1) * width)
    peer_index = local.index // (local.count // peer_count)
    return range(peer_index, peer_index + 1)


def connected_senders(receiver: RankTopology, sender: RankTopology) -> list[RankTopology]:
    """The ranks of the request group of ``sender`` that ``receiver`` connects to."""
    tp_count = sender.tp_size_per_dp_group
    first_tp = sender.tp_rank - sender.tp_rank % tp_count
    fields = dataclasses.asdict(sender)
    return [
        RankTopology.unchecked(**{**fields, "tp_rank": first_tp + tp, "cp_rank": cp})
        for tp in connected(shard_of(receiver, ("tp",)), tp_count)
        for cp in connected(shard_of(receiver, ("cp",)), sender.cp_size)
    ]


def pages_overlap(local: Shard, peer: Shard) -> bool:
    """Whether a global page exists that both sides hold (Chinese remainder theorem)."""
    common = math.gcd(local.count, peer.count)
    return local.index % common == peer.index % common


def heads_overlap(local: Shard, peer: Shard) -> bool:
    """Whether the two head ranges ``[index / count, (index + 1) / count)`` intersect."""
    return (
        local.index * peer.count < (peer.index + 1) * local.count
        and peer.index * local.count < (local.index + 1) * peer.count
    )


def owns_replica(
    sender: RankTopology, receiver: RankTopology, dims: Sequence[str], receiver_dp_rank: int
) -> bool:
    """Return whether ``sender`` writes for the connected senders that hold the same bytes.

    Along each dimension, the receiver connects to a window of senders (``connected``). The
    writer's place in the windows of ``dims`` equals ``receiver_dp_rank`` modulo their size,
    so receivers of different DP groups spread over the senders.
    """
    count, index = 1, 0
    for dim in dims:
        sender_part = shard_of(sender, (dim,))
        window = len(connected(shard_of(receiver, (dim,)), sender_part.count))
        count, index = count * window, index * window + sender_part.index % window
    return index == receiver_dp_rank % count


def uncovered_part(
    senders: Sequence[RankTopology],
    sender_placement: Placement,
    receiver: RankTopology,
    receiver_placement: Placement,
) -> Optional[str]:
    """Describe a part of the receiver's share that none of ``senders`` holds, or None."""
    needed_pages = receiver_placement.pages(receiver)
    needed_heads = receiver_placement.heads(receiver)
    holders = [
        (sender_placement.pages(sender), sender_placement.heads(sender)) for sender in senders
    ]
    period = math.lcm(needed_pages.count, *(pages.count for pages, _ in holders))
    for page in range(needed_pages.index, period, needed_pages.count):
        heads = [h for pages, h in holders if page % pages.count == pages.index]
        if not heads:
            return f"pages {page} mod {period}"
        if not _covers(heads, needed_heads):
            return (
                f"head shard {needed_heads.index} of {needed_heads.count} "
                f"in pages {page} mod {period}"
            )
    return None


def _covers(parts: Sequence[Shard], target: Shard) -> bool:
    """Whether the head ranges of ``parts`` cover the head range of ``target``."""
    reached = Fraction(target.index, target.count)
    end = Fraction(target.index + 1, target.count)
    for part in sorted(parts, key=lambda part: Fraction(part.index, part.count)):
        if Fraction(part.index, part.count) > reached:
            break
        reached = max(reached, Fraction(part.index + 1, part.count))
    return reached >= end


def share_offsets(
    local: Shard, peer: Shard, *, local_units: int, peer_units: int
) -> tuple[int, int]:
    """Return where the copied part starts in the local share and in the peer share.

    Each share holds ``local_units`` or ``peer_units`` units, such as heads or bytes. The side
    with fewer shards holds whole shards of the other side, so the copy starts at 0 on the side
    with more shards. When more shards than heads duplicate a head, each duplicate copies that
    head.
    """
    if local.count == peer.count:
        return 0, 0
    if local.count < peer.count:
        return _offset_in(local, peer, local_units), 0
    return 0, _offset_in(peer, local, peer_units)


def _offset_in(coarse: Shard, fine: Shard, units: int) -> int:
    # The coarse side holds units * coarse.count units over all of its shards. The fine shard
    # starts at its share of them; a duplicated unit rounds down to the unit that it copies.
    return fine.index * units * coarse.count // fine.count % units


@dataclass(frozen=True)
class EntryLayout:
    """How the entries of one rank's block table cover global pages.

    Number the held pages of the rank 0, 1, 2, ... in global order. The rank holds global
    page ``g`` when ``g % page_shard.count == page_shard.index``. Entry ``e`` holds the held
    pages ``[e * pages_per_entry, (e + 1) * pages_per_entry)``.
    """

    page_shard: Shard
    pages_per_entry: int = 1

    def held_pages(self, num_pages: int) -> int:
        """Count the held pages among global pages ``[0, num_pages)``."""
        return max(0, ceil_div(num_pages - self.page_shard.index, self.page_shard.count))

    def num_entries(self, num_pages: int) -> int:
        """Count the entries that hold a page in ``[0, num_pages)``."""
        return ceil_div(self.held_pages(num_pages), self.pages_per_entry)

    def complete_entries(self, num_pages: int) -> int:
        """Count the entries whose held pages all lie in ``[0, num_pages)``."""
        return self.held_pages(num_pages) // self.pages_per_entry

    def valid_pages(self, entries: np.ndarray, num_pages: int) -> int:
        """Count the pages in ``[0, num_pages)`` that the given entries hold."""
        per_entry = self.held_pages(num_pages) - np.asarray(entries) * self.pages_per_entry
        return int(np.clip(per_entry, 0, self.pages_per_entry).sum())

    def global_pages(self, entries: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """Return the global page of each (entry, page within the entry) pair."""
        held = entries * self.pages_per_entry + offsets
        return held * self.page_shard.count + self.page_shard.index

    def locate(self, global_pages: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the entry and page within the entry of each global page, and which are held."""
        relative = global_pages - self.page_shard.index
        held = (relative >= 0) & (relative % self.page_shard.count == 0)
        ordinal = relative // self.page_shard.count
        return ordinal // self.pages_per_entry, ordinal % self.pages_per_entry, held

    def prompt_lengths_with(self, num_entries: int) -> range:
        """Return the prompt lengths, in pages, whose table has ``num_entries`` entries."""
        span = self.page_shard.count * self.pages_per_entry
        first = self.page_shard.index
        if num_entries == 0:
            return range(0, first + 1)
        return range(first + (num_entries - 1) * span + 1, first + num_entries * span + 1)

    def entries_completed(self, start_page: int, end_page: int, num_pages: int) -> slice:
        """Entries whose last page within ``[0, num_pages)`` is in ``[start_page, end_page)``."""
        return slice(
            self._first_entry_ending_at_or_after(start_page, num_pages),
            self._first_entry_ending_at_or_after(end_page, num_pages),
        )

    def _first_entry_ending_at_or_after(self, page: int, num_pages: int) -> int:
        # Entry e ends at held page min((e + 1) * pages_per_entry, held) - 1.
        held_before = self.held_pages(page)
        if held_before >= self.held_pages(num_pages):
            return self.num_entries(num_pages)
        return held_before // self.pages_per_entry


class PagePairs(NamedTuple):
    """Global pages that both sides hold, with the slot and page offset of each side."""

    src_slots: np.ndarray
    src_offsets: np.ndarray
    dst_slots: np.ndarray
    dst_offsets: np.ndarray
    global_pages: np.ndarray


def pair_pages(
    src_table: np.ndarray,
    src_layout: EntryLayout,
    dst_table: np.ndarray,
    dst_layout: EntryLayout,
    *,
    end_page: int,
    first_page: int = 0,
) -> PagePairs:
    """Pair the global pages in ``[first_page, end_page)`` that both block tables hold.

    Each table lists one slot per entry, or -1 where its side holds nothing there. Both
    tables must span the same prompt.
    """
    src_table = np.asarray(src_table, dtype=np.int64)
    dst_table = np.asarray(dst_table, dtype=np.int64)
    src_span = src_layout.prompt_lengths_with(src_table.size)
    dst_span = dst_layout.prompt_lengths_with(dst_table.size)
    if max(src_span.start, dst_span.start) >= min(src_span.stop, dst_span.stop):
        raise ValueError(
            f"positional block tables span different prompts: src={src_table.size} entries "
            f"for {src_span} pages, dst={dst_table.size} entries for {dst_span} pages"
        )
    per_entry = dst_layout.pages_per_entry
    dst_entries = np.repeat(np.arange(dst_table.size, dtype=np.int64), per_entry)
    dst_offsets = np.tile(np.arange(per_entry, dtype=np.int64), dst_table.size)
    pages = dst_layout.global_pages(dst_entries, dst_offsets)
    src_entries, src_offsets, src_holds = src_layout.locate(pages)
    keep = (pages >= first_page) & (pages < end_page) & (dst_table[dst_entries] >= 0)
    keep &= src_holds & (src_entries < src_table.size)
    keep[keep] = src_table[src_entries[keep]] >= 0
    return PagePairs(
        src_slots=src_table[src_entries[keep]],
        src_offsets=src_offsets[keep],
        dst_slots=dst_table[dst_entries[keep]],
        dst_offsets=dst_offsets[keep],
        global_pages=pages[keep],
    )


def entry_layout(
    placement: Placement,
    topology: RankTopology,
    *,
    ledger_tokens_per_block: int,
    tokens_per_page: int,
) -> EntryLayout:
    """Derive how a group's entries cover pages from its placement and the two page widths.

    A ledger block spans the pages of every rank along the page dimensions, so an entry of a
    group whose pages a dimension deals holds one page. An entry of a group that no dimension
    deals, such as a standalone draft head, holds the whole ledger block.
    """
    page_shard = placement.pages(topology)
    if page_shard.count > 1:
        return EntryLayout(page_shard=page_shard)
    if ledger_tokens_per_block % tokens_per_page:
        raise ValueError(
            f"Ledger blocks of {ledger_tokens_per_block} tokens do not hold whole pages of "
            f"{tokens_per_page} tokens"
        )
    return EntryLayout(
        page_shard=page_shard, pages_per_entry=ledger_tokens_per_block // tokens_per_page
    )
