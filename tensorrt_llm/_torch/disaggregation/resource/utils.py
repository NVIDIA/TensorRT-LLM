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

from __future__ import annotations

from typing import Dict, List, Set, TypeGuard

from .page import (
    AttentionLayerGroup,
    CacheKind,
    KVCachePageTable,
    LayerGroup,
    MambaLayerGroup,
    MapperKind,
    PhysicalPool,
    PoolView,
)


def find_rank_overlap(
    size: int, peer_size: int, rank: int, peer_dp_rank: int = 0
) -> tuple[int, int, int]:
    """Return the number and half-open range of peer ranks that overlap a contiguous shard."""
    # Round the shard's lower boundary down and its upper boundary up in peer units.
    start = rank * peer_size // size
    end = ((rank + 1) * peer_size + size - 1) // size
    offset = peer_dp_rank * peer_size
    return end - start, offset + start, offset + end


def is_standalone_draft_group(layer_group: object) -> TypeGuard[AttentionLayerGroup]:
    """Whether the layer group transfers standalone drafter KV on its own rank grid."""
    return isinstance(layer_group, AttentionLayerGroup) and layer_group.cp_as_tp is True


# -------------------------------------------------------------------------
# PhysicalPool helpers
# -------------------------------------------------------------------------


def get_pool_bytes(pool: PhysicalPool) -> int:
    """Total transferable payload bytes across all slots in this pool."""
    return pool.slot_bytes * pool.num_slots


# -------------------------------------------------------------------------
# PoolView helpers
# -------------------------------------------------------------------------


def compute_layer_byte_ranges(
    buffer_entries,
    *,
    declared_bytes_per_layer: "int | None" = None,
    context: str = "PoolView",
) -> tuple[Dict[int, int], int]:
    """Per-layer slot-relative byte offsets from raw buffer entries.

    Returns ``({local_layer_id: start_offset}, bytes_per_layer)``. A layer's
    region is the concatenation of its buffer entries, which must be
    contiguous within the slot; the region size must be uniform across
    layers (the slot may interleave other role classes between layers, so
    only the *size* is uniform — offsets are per layer). ``context`` labels
    error messages; ``declared_bytes_per_layer`` cross-checks a size that
    was recorded elsewhere.
    """
    starts: Dict[int, int] = {}
    totals: Dict[int, int] = {}
    entries_by_layer: Dict[int, list] = {}
    for entry in buffer_entries:
        entries_by_layer.setdefault(int(entry["local_layer_id"]), []).append(
            (int(entry["offset"]), int(entry["size"]))
        )
    if not entries_by_layer:
        raise ValueError(f"{context} has no buffer entries; per-layer byte ranges are undefined")
    for layer_id, spans in entries_by_layer.items():
        spans.sort()
        for (off, size), (next_off, _) in zip(spans, spans[1:]):
            if off + size != next_off:
                raise ValueError(
                    f"{context} layer {layer_id} buffers are "
                    f"not contiguous: [{off}, {off + size}) is followed by offset {next_off}"
                )
        starts[layer_id] = spans[0][0]
        totals[layer_id] = sum(size for _, size in spans)
    distinct_totals = set(totals.values())
    if len(distinct_totals) != 1:
        raise ValueError(
            f"{context} per-layer region sizes are not uniform: {sorted(totals.items())}"
        )
    bytes_per_layer = distinct_totals.pop()
    if declared_bytes_per_layer is not None and declared_bytes_per_layer != bytes_per_layer:
        raise ValueError(
            f"{context} declares bytes_per_layer={declared_bytes_per_layer} but buffer "
            f"entries sum to {bytes_per_layer} per layer"
        )
    return starts, bytes_per_layer


def get_layer_byte_ranges(pool_view: PoolView) -> tuple[Dict[int, int], int]:
    """Per-layer byte ranges of a view; see :func:`compute_layer_byte_ranges`."""
    return compute_layer_byte_ranges(
        pool_view.buffer_entries,
        declared_bytes_per_layer=pool_view.bytes_per_layer,
        context=f"PoolView(pool_idx={pool_view.pool_idx}, role={sorted(pool_view.pool_role)})",
    )


def get_unique_layers(pool_view: PoolView) -> Set[int]:
    """Unique local layer IDs in *pool_view*."""
    return {int(e["local_layer_id"]) for e in pool_view.buffer_entries}


def get_num_buffer_entries(pool_view: PoolView) -> int:
    """Number of buffer entries."""
    return len(pool_view.buffer_entries)


def get_pool_view_num_layers(pool_view: PoolView) -> int:
    """
    Number of unique layers represented in *pool_view*
    """
    return len(get_unique_layers(pool_view))


def get_pool_view_slot_bytes(pool_view: PoolView) -> int:
    """Transferable bytes of *pool_view* within one physical slot.

    Sum of the view's buffer-entry sizes: exactly the byte regions the
    mappers move for this view, per slot. This is smaller than the physical
    pool's ``slot_bytes`` whenever the slot also holds other role classes
    (coalesced pools carry one view per class) or local-only ignored-role
    buffers (which occupy slot offsets but appear in no view).
    """
    return int(pool_view.buffer_entries["size"].sum())


def get_pool_view_global_layer_ids(pool_view: PoolView, layer_group: "LayerGroup") -> List[int]:
    """
    Global layer IDs for the layers that appear in *pool_view*, ordered by their
    physical offset within the coalesced buffer (ascending).

    The order is derived from the buffer entries' physical offsets rather than
    from ``layer_group.local_layers`` order on purpose: the KV transfer maps
    layers positionally (a layer's position in this list times the per-layer
    slot size gives its byte offset), so the position must reflect the physical
    slot layout. Deriving it from offsets keeps the transceiver decoupled from
    the KV-cache manager's layer-grouping order (which is an implementation
    detail, not an API contract). This mirrors ``get_aggregated_pages``, which
    likewise sorts buffers by their offset inside the coalesced buffer.
    """
    local_to_global = {ll.local_layer_id: ll.global_layer_id for ll in layer_group.local_layers}
    # A layer may contribute several buffer entries (e.g. KEY and VALUE); use the
    # smallest offset as that layer's position within the slot.
    min_offset: dict[int, int] = {}
    for entry in pool_view.buffer_entries:
        local_layer_id = int(entry["local_layer_id"])
        offset = int(entry["offset"])
        if local_layer_id not in min_offset or offset < min_offset[local_layer_id]:
            min_offset[local_layer_id] = offset
    ordered_local_ids = sorted(min_offset, key=lambda lid: min_offset[lid])
    return [local_to_global[lid] for lid in ordered_local_ids]


# -------------------------------------------------------------------------
# LayerGroup helpers
# -------------------------------------------------------------------------


def get_global_layer_ids(layer_group: AttentionLayerGroup) -> List[int]:
    """
    Ordered global layer IDs for *layer_group*
    """
    return [ll.global_layer_id for ll in layer_group.local_layers]


def get_hosted_global_layer_ids(page_table: KVCachePageTable, kind: CacheKind) -> Set[int]:
    """Global layer IDs hosted by the layer groups of *kind* in *page_table*."""
    return {
        gid for lg in page_table.layer_groups if lg.kind == kind for gid in get_global_layer_ids(lg)
    }


def get_role_layers(
    page_table: KVCachePageTable,
    kind: CacheKind,
    *,
    mapper_kind: MapperKind | None = None,
) -> set[tuple[frozenset[str], int]]:
    """Return ``(pool_role, global_layer_id)`` pairs of transferable views of *kind*.

    Args:
        page_table: Page table to inspect.
        kind: Cache kind (``CacheKind.PAGED`` or ``CacheKind.STATE``) to filter layer groups by.
        mapper_kind: When provided, include only pool views using this ``MapperKind``; when
            ``None``, include all transferable pool views of *kind*.
    """
    return {
        (pool_view.pool_role, global_layer_id)
        for layer_group in page_table.layer_groups
        if layer_group.kind == kind
        for pool_view in layer_group.pool_views
        if mapper_kind is None or pool_view.mapper_kind == mapper_kind
        for global_layer_id in get_pool_view_global_layer_ids(pool_view, layer_group)
    }


def find_role_mismatch_sides(
    self_page_table: KVCachePageTable | None,
    peer_page_table: KVCachePageTable | None,
    kind: CacheKind,
    *,
    mapper_kind: MapperKind | None = None,
) -> tuple[dict[tuple[str, ...], list[int]], dict[tuple[str, ...], list[int]]]:
    """Return transferable roles declared on only one side for shared global layers.

    Args:
        self_page_table: Local worker page table, or ``None``.
        peer_page_table: Remote peer page table, or ``None``.
        kind: Cache kind to compare.
        mapper_kind: Optional ``MapperKind`` filter; ``None`` compares all transferable views.

    Returns:
        ``(local_only, peer_only)`` mappings from sorted role-name tuple to sorted shared
        global layer IDs. Both are empty when sides agree or either page table is ``None``.
    """
    if self_page_table is None or peer_page_table is None:
        return {}, {}
    shared = get_hosted_global_layer_ids(self_page_table, kind) & get_hosted_global_layer_ids(
        peer_page_table, kind
    )
    self_roles = get_role_layers(self_page_table, kind, mapper_kind=mapper_kind)
    peer_roles = get_role_layers(peer_page_table, kind, mapper_kind=mapper_kind)

    def _group(pairs: set[tuple[frozenset[str], int]]) -> dict[tuple[str, ...], list[int]]:
        grouped: dict[tuple[str, ...], list[int]] = {}
        for role, gid in pairs:
            if gid in shared:
                grouped.setdefault(tuple(sorted(role)), []).append(gid)
        return {role: sorted(gids) for role, gids in sorted(grouped.items())}

    return _group(self_roles - peer_roles), _group(peer_roles - self_roles)


def find_replicated_role_mismatch(
    self_page_table: KVCachePageTable | None,
    peer_page_table: KVCachePageTable | None,
    kind: CacheKind,
) -> list[tuple[list[str], int]]:
    """Replicated roles that only one side declares on a layer both sides host."""
    local_only, peer_only = find_role_mismatch_sides(
        self_page_table, peer_page_table, kind, mapper_kind=MapperKind.REPLICATED
    )
    return sorted(
        (list(role), gid)
        for side in (local_only, peer_only)
        for role, gids in side.items()
        for gid in gids
    )


def get_layer_group_num_layers(layer_group: AttentionLayerGroup) -> int:
    """
    Number of layers in *layer_group*
    """
    return len(layer_group.local_layers)


# -------------------------------------------------------------------------
# Physical pool lookup helpers
# -------------------------------------------------------------------------


def get_physical_pool(page_table: KVCachePageTable, lg_idx: int, pool_idx: int) -> PhysicalPool:
    """
    Return the :class:`PhysicalPool` backing *pool_idx* within layer group *lg_idx*
    """
    lg = page_table.layer_groups[int(lg_idx)]
    return page_table.pool_groups[int(lg.pool_group_idx)].pools[int(pool_idx)]


# -------------------------------------------------------------------------
# NIXL memory registration helpers
# -------------------------------------------------------------------------


def get_unique_pool_memory_descs(
    page_table: KVCachePageTable, device_id: int, memory_type: str | None = None
) -> list[tuple[int, int, int, str]]:
    """Return deduplicated pool descriptors, optionally filtered by memory type.

    Host descriptors use device ID zero; device descriptors use the rank's GPU.
    """
    unique_pools: dict[tuple[int, int, str], int] = {}

    def add_pool(pool: PhysicalPool, size: int) -> None:
        # A pool with holes registers each backed range on its own; a region already inside a
        # registered one is skipped.
        ranges = pool.mapped_ranges if pool.mapped_ranges is not None else ((0, size),)
        for start, end in ranges:
            base = pool.base_address + start
            if end <= start or any(
                kind == pool.memory_type and b <= base and base + end - start <= b + s
                for b, s, kind in unique_pools
            ):
                continue
            unique_pools[(base, end - start, pool.memory_type)] = len(unique_pools)

    for lg_idx, lg in enumerate(page_table.layer_groups):
        if lg.kind == CacheKind.STATE:
            assert isinstance(lg, MambaLayerGroup)
            # MambaHybridCacheManagerV2: roles may share one allocation
            # (interleaved, equal sizes) or be separate (unequal sizes).
            # Process lowest-base first so the covering region registers
            # before higher-offset roles that fall inside it.
            pools = sorted(
                (get_physical_pool(page_table, lg_idx, pv.pool_idx) for pv in lg.pool_views),
                key=lambda p: p.base_address,
            )
            for pool in pools:
                # Interleaved role views start inside the same allocation;
                # their nominal stride extent can run past its end.
                if pool.mapped_ranges is None and any(
                    kind == pool.memory_type and b <= pool.base_address < b + s
                    for b, s, kind in unique_pools
                ):
                    continue
                add_pool(pool, pool.num_slots * pool.slot_stride_bytes)
        else:
            # PAGED (attention): each pool view is an independent allocation
            for pv in lg.pool_views:
                pool = get_physical_pool(page_table, lg_idx, pv.pool_idx)
                add_pool(pool, pool.num_slots * pool.slot_stride_bytes)
    return [
        (pool_ptr, pool_size, 0 if kind == "DRAM" else device_id, f"kv_cache_memory_pool{idx}")
        for (pool_ptr, pool_size, kind), idx in unique_pools.items()
        if memory_type is None or memory_type == kind
    ]


# -------------------------------------------------------------------------
# KVCachePageTable aggregate helpers
# -------------------------------------------------------------------------


def get_layer_to_layer_group(
    page_table: KVCachePageTable,
    kind: CacheKind | None = None,
) -> Dict[int, int]:
    """
    Build ``{global_layer_id: lg_idx}`` mapping.

    When *kind* is ``None`` (legacy default), only PAGED layer groups are
    indexed — this preserves backward compatibility with callers that
    assume attention layers partition without overlap. When a specific kind
    is given, only layer groups of that kind are indexed; within one kind,
    every global_layer_id must belong to exactly one group. Peer matching
    relies on this, so a duplicate raises instead of silently keeping the
    last group.
    """
    if kind is None:
        kind = CacheKind.PAGED
    out: Dict[int, int] = {}
    for lg_idx, lg in enumerate(page_table.layer_groups):
        if lg.kind == kind:
            for ll in lg.local_layers:
                gid = int(ll.global_layer_id)
                if gid in out:
                    raise ValueError(
                        f"global_layer_id {gid} appears in layer groups "
                        f"{out[gid]} and {lg_idx}; layer groups must partition "
                        f"a rank's layers (within kind {kind.name})"
                    )
                out[gid] = int(lg_idx)
    return out


def get_num_layers(page_table: KVCachePageTable) -> int:
    """
    Total number of attention layers across all layer groups
    """
    return sum(len(lg.local_layers) for lg in page_table.layer_groups if lg.kind == CacheKind.PAGED)


def get_num_layer_groups(page_table: KVCachePageTable) -> int:
    """Layer group count."""
    return len(page_table.layer_groups)


def get_pool_views(page_table: KVCachePageTable) -> List[List[PoolView]]:
    """
    Pool views per attention layer group
    """
    return [lg.pool_views for lg in page_table.layer_groups if lg.kind == CacheKind.PAGED]


def get_total_pools(page_table: KVCachePageTable) -> int:
    """Total pool-view count."""
    return sum(len(lg.pool_views) for lg in page_table.layer_groups if lg.kind == CacheKind.PAGED)


def get_total_buffer_entries(page_table: KVCachePageTable) -> int:
    """Total buffer entries across all pools."""
    return sum(
        get_num_buffer_entries(pv)
        for lg in page_table.layer_groups
        if lg.kind == CacheKind.PAGED
        for pv in lg.pool_views
    )


def get_total_pool_bytes(page_table: KVCachePageTable) -> int:
    """
    Total allocated bytes across all physical pools
    """
    return sum(
        get_pool_bytes(get_physical_pool(page_table, lg_idx, pv.pool_idx))
        for lg_idx, lg in enumerate(page_table.layer_groups)
        if lg.kind == CacheKind.PAGED
        for pv in lg.pool_views
    )


def get_total_slots(page_table: KVCachePageTable) -> int:
    """
    Total slot count across all physical pools
    """
    return sum(
        get_physical_pool(page_table, lg_idx, pv.pool_idx).num_slots
        for lg_idx, lg in enumerate(page_table.layer_groups)
        if lg.kind == CacheKind.PAGED
        for pv in lg.pool_views
    )
