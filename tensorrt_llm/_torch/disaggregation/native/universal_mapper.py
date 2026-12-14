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
"""The one mapper of the native transfer path.

``match_unified_pools`` pairs two ranks' ``KVLayout`` pool views the way
``PeerRegistrar.get_pool_mapping`` paired page-table views -- same-kind
layer group, same shared-role set, layer overlap, exactly one peer view per
self view -- and answers each pair with a :class:`UniversalSlotMapper` over
``intersect_pool_pair``'s copy segments. Every layout two ranks can state
meets here: HND or NHD heads, TP or ADP resharings, PP partial overlaps,
Helix CP, Mamba sectioned or head-sharded state, and every custom
``mapping=`` fn, with no mapper kind to name them.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from tensorrt_llm._torch.disaggregation.base.region import (
    MemRegionGroup,
    RegionMapperBase,
    SpecRegion,
    SpecRegionPair,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_layout import (
    CopySeg,
    KVLayout,
    PoolLayout,
    RingCopyPlan,
    expand_buffer,
    intersect_pool_pair,
    validate_pool,
)
from tensorrt_llm._utils import nvtx_range

__all__ = [
    "UniversalSlotMapper",
    "match_unified_pools",
    "validate_unified_peer",
]


class UniversalSlotMapper(RegionMapperBase):
    """Maps slot base pointers through one pool pair's copy segments.

    Wraps ``intersect_pool_pair``'s answer: ``(period_src, period_dst,
    segs)`` for ordinary pools -- the segments repeating over every
    ``period_src``-page group of source slots paired with ``period_dst``
    destination slots -- or a ``RingCopyPlan`` for token rings, driven
    through :meth:`map_positions` like the retired ``RingMapper``.
    """

    def __init__(
        self,
        result: "tuple[int, int, list[CopySeg]] | RingCopyPlan",
    ) -> None:
        self._ring: Optional[RingCopyPlan] = result if isinstance(result, RingCopyPlan) else None
        if self._ring is not None:
            self._period_src = self._period_dst = 1
            self._groups: list = []
            return
        period_src, period_dst, segs = result
        self._period_src = int(period_src)
        self._period_dst = int(period_dst)
        # Segments grouped by nbytes: one SpecRegionPair per group at map
        # time, each group's offsets pre-split for one vectorized add.
        by_bytes: dict[int, tuple[list, list, list, list]] = {}
        for seg in segs:
            src_pages, src_offs, dst_pages, dst_offs = by_bytes.setdefault(
                seg.nbytes, ([], [], [], [])
            )
            src_pages.append(seg.src_rel_page)
            src_offs.append(seg.src_offset)
            dst_pages.append(seg.dst_rel_page)
            dst_offs.append(seg.dst_offset)
        self._groups = [
            (
                nbytes,
                np.asarray(src_pages, dtype=np.int64),
                np.asarray(src_offs, dtype=np.int64),
                np.asarray(dst_pages, dtype=np.int64),
                np.asarray(dst_offs, dtype=np.int64),
            )
            for nbytes, (src_pages, src_offs, dst_pages, dst_offs) in sorted(by_bytes.items())
        ]

    @property
    def is_ring(self) -> bool:
        return self._ring is not None

    @property
    def retained_positions(self) -> int:
        """The positions both rings retain (``RingCopyPlan`` only)."""
        assert self._ring is not None
        return self._ring.retained_positions

    @nvtx_range("UniversalSlotMapper.map_slots")
    def map_slots(
        self, src_slot_ptrs: np.ndarray, dst_slot_ptrs: np.ndarray
    ) -> List[SpecRegionPair]:
        """Pair slot base pointers through the copy segments.

        ``src_slot_ptrs[i * period_src + p]`` pairs with
        ``dst_slot_ptrs[i * period_dst + q]``; segment ``(p, src_off, q,
        dst_off, nbytes)`` reads at ``src + src_off`` and writes at ``dst +
        dst_off``. Returns one :class:`SpecRegionPair` per distinct
        ``nbytes``; an empty list where nothing pairs.
        """
        if self._ring is not None:
            raise NotImplementedError("a ring mapper needs token positions; use map_positions().")
        src_slot_ptrs = np.asarray(src_slot_ptrs, dtype=np.int64)
        dst_slot_ptrs = np.asarray(dst_slot_ptrs, dtype=np.int64)
        if src_slot_ptrs.size % self._period_src or dst_slot_ptrs.size % self._period_dst:
            raise ValueError(
                f"slot counts {src_slot_ptrs.size}/{dst_slot_ptrs.size} are not whole "
                f"periods of {self._period_src}/{self._period_dst} pages"
            )
        n_pairs = src_slot_ptrs.size // self._period_src
        if n_pairs != dst_slot_ptrs.size // self._period_dst:
            raise ValueError(
                f"slot group counts differ: {n_pairs} source vs "
                f"{dst_slot_ptrs.size // self._period_dst} destination"
            )
        src_bases = src_slot_ptrs.reshape(n_pairs, self._period_src)
        dst_bases = dst_slot_ptrs.reshape(n_pairs, self._period_dst)
        out: List[SpecRegionPair] = []
        for nbytes, src_pages, src_offs, dst_pages, dst_offs in self._groups:
            src_ptrs = (src_bases[:, src_pages] + src_offs[None, :]).reshape(-1)
            dst_ptrs = (dst_bases[:, dst_pages] + dst_offs[None, :]).reshape(-1)
            out.append(
                SpecRegionPair(
                    src=SpecRegion(memory=MemRegionGroup(ptrs=src_ptrs, bytes_per_region=nbytes)),
                    dst=SpecRegion(memory=MemRegionGroup(ptrs=dst_ptrs, bytes_per_region=nbytes)),
                )
            )
        return out

    def map(self, src_regions: SpecRegion, dst_regions: SpecRegion):
        if not isinstance(src_regions.memory, MemRegionGroup) or not isinstance(
            dst_regions.memory, MemRegionGroup
        ):
            raise TypeError("UniversalSlotMapper.map requires MemRegionGroup inputs")
        pairs = self.map_slots(src_regions.memory.ptrs, dst_regions.memory.ptrs)
        return pairs[0] if len(pairs) == 1 else pairs

    def _slot_runs(self, start: int, end: int) -> list[tuple[int, int, int]]:
        """Split ``[start, end)`` into ``(src_slot, dst_slot, num_slots)``
        runs wherever either ring wraps."""
        ring = self._ring
        assert ring is not None
        runs = []
        position = start
        while position < end:
            src_slot = position % ring.src_slots
            dst_slot = position % ring.dst_slots
            length = min(
                end - position,
                ring.src_slots - src_slot,
                ring.dst_slots - dst_slot,
            )
            runs.append((src_slot, dst_slot, length))
            position += length
        return runs

    @nvtx_range("UniversalSlotMapper.map_positions")
    def map_positions(
        self,
        src_block_ptrs: np.ndarray,
        dst_block_ptrs: np.ndarray,
        position_ranges: Sequence[tuple[int, int]],
    ) -> List[SpecRegionPair]:
        """Fragments that move ``position_ranges[i]`` of block pair ``i`` --
        the ``RingMapper.map_positions`` contract verbatim: one region pair
        per distinct run length, empty ranges contributing nothing."""
        ring = self._ring
        if ring is None:
            raise NotImplementedError("only a ring mapper moves positions")
        src_block_ptrs = np.asarray(src_block_ptrs, dtype=np.int64)
        dst_block_ptrs = np.asarray(dst_block_ptrs, dtype=np.int64)
        if not src_block_ptrs.size == dst_block_ptrs.size == len(position_ranges):
            raise ValueError(
                "Ring blocks and position ranges must pair one to one: "
                f"src={src_block_ptrs.size}, dst={dst_block_ptrs.size}, "
                f"ranges={len(position_ranges)}"
            )
        src_layer_offsets = np.asarray(ring.src_layer_offsets, dtype=np.int64)
        dst_layer_offsets = np.asarray(ring.dst_layer_offsets, dtype=np.int64)
        by_length: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
        for src_base, dst_base, (start, end) in zip(
            src_block_ptrs, dst_block_ptrs, position_ranges
        ):
            if end - start > ring.retained_positions:
                raise ValueError(
                    f"Ring range [{start}, {end}) exceeds the "
                    f"{ring.retained_positions} positions both rings retain"
                )
            for src_slot, dst_slot, length in self._slot_runs(int(start), int(end)):
                src_parts, dst_parts = by_length.setdefault(length, ([], []))
                src_parts.append(src_base + src_layer_offsets + src_slot * ring.slot_bytes)
                dst_parts.append(dst_base + dst_layer_offsets + dst_slot * ring.slot_bytes)
        return [
            SpecRegionPair(
                src=SpecRegion(
                    memory=MemRegionGroup(
                        ptrs=np.concatenate(src_parts),
                        bytes_per_region=length * ring.slot_bytes,
                    )
                ),
                dst=SpecRegion(
                    memory=MemRegionGroup(
                        ptrs=np.concatenate(dst_parts),
                        bytes_per_region=length * ring.slot_bytes,
                    )
                ),
            )
            for length, (src_parts, dst_parts) in sorted(by_length.items())
        ]


def _pool_global_layer_ids(pool: PoolLayout) -> list[int]:
    """The global layer ids a view's shared buffers carry, ordered by their
    physical offset within the slot (the order ``get_pool_view_global_layer_ids``
    derived from buffer entries: positional layer indexing must reflect the
    physical slot layout, not the layer-group order)."""
    seen: dict[int, int] = {}
    for buf in pool.buffers:
        if not buf.shared:
            continue
        for span in buf.spans:
            seen[buf.layer_id] = min(seen.get(buf.layer_id, span.byte_offset), span.byte_offset)
    return [layer for layer, _ in sorted(seen.items(), key=lambda kv: kv[1])]


def _pool_roles(pool: PoolLayout) -> frozenset:
    """The shared roles of a view's buffers: the ``pool_role`` of old."""
    return frozenset(b.role for b in pool.buffers if b.shared)


def _layer_to_group(layout: KVLayout, is_state: bool) -> dict[int, int]:
    """``{global_layer_id: layer_group_id}`` of one kind's groups; a duplicate
    raises, exactly as ``get_layer_to_layer_group`` did."""
    out: dict[int, int] = {}
    for lg in layout.layer_groups:
        if lg.is_state != is_state:
            continue
        for gid in lg.global_layer_ids:
            if gid in out:
                raise ValueError(
                    f"global_layer_id {gid} appears in layer groups {out[gid]} "
                    f"and {lg.layer_group_id}; layer groups must partition a "
                    "rank's layers within one kind"
                )
            out[gid] = lg.layer_group_id
    return out


def match_unified_pools(
    self_layout: KVLayout, peer_layout: KVLayout
) -> List[Tuple[PoolLayout, PoolLayout, UniversalSlotMapper]]:
    """Pair this rank's pool views with a peer's, one peer view each.

    The ``get_pool_mapping`` two-step over ``KVLayout``s: for every self
    view, the peer layer group of the same kind holding any of its layers
    (at most one -- else the peers group layers differently and we fail
    loudly), then the unique peer view of it with the same shared-role set
    and an overlapping layer set. Each surviving pair meets in
    ``intersect_pool_pair``; pairs with nothing transferable (no layer
    overlap on this rank pair, an unpaired state grid) drop quietly, views
    that pair but disagree raise in the intersection.
    """
    if self_layout is None or peer_layout is None:
        return []
    if not self_layout.layer_groups or not peer_layout.layer_groups:
        return []

    _peer_l2g: dict[bool, dict[int, int]] = {}

    def peer_l2g(is_state: bool) -> dict[int, int]:
        if is_state not in _peer_l2g:
            _peer_l2g[is_state] = _layer_to_group(peer_layout, is_state)
        return _peer_l2g[is_state]

    matches: List[Tuple[PoolLayout, PoolLayout, UniversalSlotMapper]] = []
    for self_pool in self_layout.pools:
        self_gids = _pool_global_layer_ids(self_pool)
        if not self_gids:
            continue
        is_state = self_pool.is_state

        # Step 1: find the peer layer group via overlapping global_layer_ids.
        layer_to_group = peer_l2g(is_state)
        peer_lg_ids = {layer_to_group[g] for g in self_gids if g in layer_to_group}
        if not peer_lg_ids:
            continue
        if len(peer_lg_ids) > 1:
            raise ValueError(
                "match_unified_pools: pool view "
                f"(lg={self_pool.layer_group_id}, pool={self_pool.pool_idx}) "
                f"spans multiple peer layer groups {sorted(peer_lg_ids)}; "
                "mismatched layer grouping between peers is not supported"
            )
        peer_lg_id = next(iter(peer_lg_ids))
        self_layer_set = set(self_gids)

        # Step 2: the unique peer view with the same shared-role set whose
        # layers overlap self's; zero-overlap same-role views cover disjoint
        # layers and are not candidates.
        candidates = []
        for peer_pool in peer_layout.pools:
            if peer_pool.layer_group_id != peer_lg_id:
                continue
            if _pool_roles(peer_pool) != _pool_roles(self_pool):
                continue
            peer_gids = set(_pool_global_layer_ids(peer_pool))
            if not peer_gids & self_layer_set:
                continue
            candidates.append((peer_pool, peer_gids))
        if not candidates:
            unmatched = [
                sorted(_pool_roles(peer_pool))
                for peer_pool in peer_layout.pools
                if peer_pool.layer_group_id == peer_lg_id
                and self_layer_set & set(_pool_global_layer_ids(peer_pool))
            ]
            if unmatched and not is_state:
                raise ValueError(
                    "match_unified_pools: pool view "
                    f"(lg={self_pool.layer_group_id}, pool={self_pool.pool_idx}, "
                    f"role={sorted(_pool_roles(self_pool))}) has no peer view with "
                    f"the same roles; the peer holds those layers as {unmatched}"
                )
            continue
        if len(candidates) > 1:
            raise ValueError(
                "match_unified_pools: pool view "
                f"(lg={self_pool.layer_group_id}, pool={self_pool.pool_idx}, "
                f"role={sorted(_pool_roles(self_pool))}) overlaps several peer "
                f"views {[p.pool_idx for p, _ in candidates]}; the peers split "
                "their layers into views differently"
            )
        peer_pool, peer_layer_set = candidates[0]
        self_other_layers = {
            gid
            for other in self_layout.pools
            if other is not self_pool
            and other.layer_group_id == self_pool.layer_group_id
            and _pool_roles(other) == _pool_roles(self_pool)
            for gid in _pool_global_layer_ids(other)
        }
        misplaced = (peer_layer_set & self_other_layers) - self_layer_set
        if misplaced:
            raise ValueError(
                "match_unified_pools: peer view "
                f"(lg={peer_lg_id}, pool={peer_pool.pool_idx}) also holds "
                f"layers {sorted(misplaced)} that this rank keeps in another "
                f"view of role {sorted(_pool_roles(self_pool))}; the peers "
                "split their layers into views differently"
            )
        result = intersect_pool_pair(self_layout, peer_layout, self_pool, peer_pool)
        if result is None:
            continue
        matches.append((self_pool, peer_pool, UniversalSlotMapper(result)))
    return matches


def _state_global_bytes(layout: KVLayout, tp: int) -> dict[tuple[int, str], int]:
    """TP-aggregated bytes per shared state buffer: a head-sharded state spans
    ``tp`` shards, while ``dup_factor`` identical copies of a replicated one
    count once."""
    out: dict[tuple[int, str], int] = {}
    for pool in layout.pools:
        if not pool.is_state:
            continue
        for buf in pool.buffers:
            if not buf.shared:
                continue
            per_rank = sum(span.count * span.elem_bytes for span in buf.spans)
            dup = max(1, min(int(buf.dup_factor), tp))
            shards = max(1, tp // dup)
            out[(buf.layer_id, buf.role)] = per_rank * shards
    return out


def _state_grid(layout: KVLayout) -> int:
    """The size of the grid a layout's recurrent state shards over."""
    tp, _rank = layout.mamba_tp()
    return tp


def validate_unified_peer(self_layout: Optional[KVLayout], peer_layout: Optional[KVLayout]) -> None:
    """Raise ``ValueError`` where two ranks' layouts cannot meet.

    The pair of gates the retired policies ran at registration: every pool
    validates; a shared replicated-style buffer (``dup_factor`` > 1) that
    only one side declares on a layer both sides host is a mismatch --
    silently dropping it would leave the receiver holding zeroed state
    (``find_replicated_role_mismatch``); and every shared recurrent-state
    buffer must satisfy the TP-invariant global size, ``per-rank bytes *
    mamba_tp`` equal on both sides (``MambaPolicy.validate_peer_compatible``),
    or the resharded elements would not cover the same global state.
    """
    if self_layout is None or peer_layout is None:
        return
    for pool in (*self_layout.pools, *peer_layout.pools):
        validate_pool(pool)

    # Replicated-style shared buffers must pair on every shared layer: a
    # buffer every rank of an attention group holds whole and alike -- one
    # logical unit duplicated across all ``tp_size_per_dp_group`` ranks.
    # Head-duplicated shards (``dup_factor`` below the group size) are not
    # replicated roles; under attention-DP the group is a single rank, so a
    # whole single-unit buffer is what a replicated role looks like there.
    def replicated_layers(layout: KVLayout) -> set[tuple[str, int]]:
        group = max(1, layout.tp_size_per_dp_group)
        out = set()
        for pool in layout.pools:
            for buf in pool.buffers:
                if not buf.shared or buf.ring_slots is not None or buf.dup_factor < group:
                    continue
                units = {unit for unit, _c, _o, _e in expand_buffer(buf) or ()}
                if len(units) == 1:
                    out.add((buf.role, buf.layer_id))
        return out

    hosted = {gid for lg in self_layout.layer_groups for gid in lg.global_layer_ids} & {
        gid for lg in peer_layout.layer_groups for gid in lg.global_layer_ids
    }
    differing = sorted(
        (name, gid)
        for name, gid in replicated_layers(self_layout) ^ replicated_layers(peer_layout)
        if gid in hosted
    )
    if differing:
        raise ValueError(
            f"PeerRegistrar: replicated roles differ on overlapping layers: {differing}"
        )

    # Recurrent-state TP-invariant global sizes per shared (layer, role):
    # replicated state (``dup_factor == mamba_tp``) is TP-invariant itself, a
    # sharded state aggregates one shard per rank.
    self_state = _state_global_bytes(self_layout, _state_grid(self_layout))
    peer_state = _state_global_bytes(peer_layout, _state_grid(peer_layout))
    for key in sorted(set(self_state) & set(peer_state)):
        if self_state[key] != peer_state[key]:
            raise ValueError(
                f"PeerRegistrar: global (TP-aggregated) state of {key} differs: "
                f"local {self_state[key]} bytes vs peer {peer_state[key]} bytes. "
                "Per-rank state sizes are inconsistent with a TP-sharded layout "
                "across the two sides."
            )
