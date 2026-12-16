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

from dataclasses import dataclass, field
from enum import IntEnum
from typing import FrozenSet, List, Literal, Optional, Tuple

import numpy as np

from tensorrt_llm._torch.disaggregation.base import CacheKind

BUFFER_ENTRY_DTYPE = np.dtype(
    [
        ("local_layer_id", np.uint32),
        # Byte offsets within coalesced pools use 64 bits.
        ("offset", np.uint64),
        ("size", np.uint32),
    ]
)


class MapperKind(IntEnum):
    """Transfer semantics of one physical pool's bytes.

    Every PoolView carries ``buffer_entries`` listing
    ``(local_layer_id, offset, size)`` per buffer; the view's exact layer
    set always comes from those entries (a view may cover a subset of the
    LG when V2 splits an LG into multiple pools by buffer-size class, or
    when a role class exists only on some layers). The kind selects how
    bytes move between heterogeneous topologies:

    INDEXED/HND: Head-major (HND) K/V — the layout written by the TRTLLM
        attention kernels and the default for standard V2 managers.
        Heterogeneous-head transfer selects one contiguous head-major range
        per K/V buffer.
    REPLICATED: The pool holds bytes that are identical on every TP rank
        (MiniMax M3 index-key, DSA indexer K). Copied without KV-head
        remapping using per-layer strides; fan-in routing elects one owning
        sender per destination so each peer receives exactly one copy.
    NHD: Ordinary K/V whose per-buffer storage is token-major
        ``[token, head, dim]``. Heterogeneous-head transfer must select the
        corresponding head slice inside every token rather than a single
        contiguous head-major range.

    A physical pool may hold roles of different kinds: V2 storage coalesces
    buffers purely by ``(life_cycle, buffer size)``, so e.g. MiniMax M3's
    replicated index-K shares the K/V pool at TP degrees where their
    per-block sizes coincide. The page-table builder therefore emits one
    PoolView per ``(physical pool, mapper kind)`` — a view covers exactly
    the bytes of one role class, and its per-layer byte ranges come from
    ``buffer_entries`` (offsets are per layer because another class may
    interleave between layers; only the per-layer size is uniform, recorded
    in ``bytes_per_layer``). View count per layer group is bounded by the
    number of role classes, never by layer count.

    Mamba state pools use SECTIONED for convolution state, INDEXED for SSM
    state, and REPLICATED for auxiliary recurrent state. The policy is chosen
    by the layer group's :class:`CacheKind` (PAGED -> ``AttentionPolicy``,
    STATE -> ``MambaPolicy``); each policy then picks the mapper for a view
    from its mapper kind, copying REPLICATED views whole per layer.
    """

    INDEXED = 0
    HND = INDEXED
    REPLICATED = 1
    NHD = 2
    SECTIONED = 3  # Sectioned layout: [Sec0|Sec1|...], each section independently TP-sharded


@dataclass(frozen=True)
class RoleLayout:
    """Resharding geometry a cache manager declares for one role.

    Carried onto the role's :class:`PoolView` by the page-table builder.
    ``section_bytes`` describes a SECTIONED role (one entry per section, in
    slot order); ``bytes_per_head`` describes an INDEXED role whose head
    count is not derivable from ``RankInfo.attention`` (recurrent SSM state).
    ``ring_slot_bytes`` describes a REPLICATED role whose per-layer region is
    a ring of token slots addressed by global token position modulo the slot
    count (see :attr:`PoolView.ring_slot_bytes`). Roles with none of these need
    no geometry (plain REPLICATED, attention K/V).
    """

    section_bytes: Optional[Tuple[int, ...]] = None
    bytes_per_head: Optional[int] = None
    ring_slot_bytes: Optional[int] = None


@dataclass
class PhysicalPool:
    """Physical storage for a V2 pool's slots.

    ``slot_bytes`` spans all layers and roles coalesced into one slot.
    The slot address is ``base_address + slot * slot_stride_bytes``;
    per-layer and per-role offsets are carried by each PoolView.
    ``memory_type`` describes the backing allocation, including the host hot
    tier for sparse buffers, independently of the logical layer layout.
    """

    base_address: int  # uint64
    slot_bytes: int
    num_slots: int
    slot_stride_bytes: Optional[int] = None
    memory_type: Literal["VRAM", "DRAM"] = "VRAM"
    # Byte ranges relative to base_address that are backed by memory; None when the whole
    # extent is. A localized KV pool maps each locality domain's chunks at distinct offsets.
    mapped_ranges: Optional[Tuple[Tuple[int, int], ...]] = None

    def __post_init__(self) -> None:
        if self.memory_type not in ("VRAM", "DRAM"):
            raise ValueError(f"Unsupported KV pool memory type: {self.memory_type!r}")
        if self.slot_stride_bytes is None:
            self.slot_stride_bytes = self.slot_bytes
        if self.slot_stride_bytes < self.slot_bytes:
            raise ValueError("slot_stride_bytes must be greater than or equal to slot_bytes")

    def to_dict(self) -> dict:
        result = {
            "base_address": int(self.base_address),
            "slot_bytes": int(self.slot_bytes),
            "num_slots": int(self.num_slots),
            "slot_stride_bytes": int(self.slot_stride_bytes),
            "memory_type": self.memory_type,
        }
        if self.mapped_ranges is not None:
            result["mapped_ranges"] = [list(bounds) for bounds in self.mapped_ranges]
        return result

    @staticmethod
    def from_dict(data: dict) -> "PhysicalPool":
        return PhysicalPool(
            base_address=int(data["base_address"]),
            slot_bytes=int(data["slot_bytes"]),
            num_slots=int(data["num_slots"]),
            slot_stride_bytes=(
                int(data["slot_stride_bytes"])
                if data.get("slot_stride_bytes") is not None
                else None
            ),
            memory_type=data.get("memory_type", "VRAM"),
            mapped_ranges=(
                tuple((int(start), int(end)) for start, end in data["mapped_ranges"])
                if data.get("mapped_ranges") is not None
                else None
            ),
        )


@dataclass
class PhysicalPoolGroup:
    pools: List[PhysicalPool]

    def to_dict(self) -> dict:
        return {"pools": [p.to_dict() for p in self.pools]}

    @classmethod
    def from_dict(cls, data: dict) -> "PhysicalPoolGroup":
        return cls(pools=[PhysicalPool.from_dict(p) for p in data.get("pools", [])])


@dataclass(frozen=True)
class LocalLayer:
    """Mapping between a local/internal layer id and a collision-free global layer id."""

    local_layer_id: int
    global_layer_id: int

    def to_dict(self) -> dict:
        return {
            "local_layer_id": int(self.local_layer_id),
            "global_layer_id": int(self.global_layer_id),
        }

    @staticmethod
    def from_dict(data: dict) -> "LocalLayer":
        return LocalLayer(
            local_layer_id=int(data["local_layer_id"]),
            global_layer_id=int(data["global_layer_id"]),
        )


@dataclass
class PoolView:
    """
    Per-layer-group view of a physical pool (slot layout for this life cycle).

    Fields:
        pool_idx: Index of the physical pool within its pool group.
        buffer_entries: Structured array using ``BUFFER_ENTRY_DTYPE``. Each
            entry records a buffer's ``local_layer_id`` and its byte ``offset``
            and ``size`` within the pool slot.
        pool_role: Set of native role-name strings (whatever the cache manager
            uses, e.g. ``"key"`` / ``"value"`` / ``"deepseek_v4_swa"``) that
            live in this pool. Used as the *equivalence label* for peer-to-peer
            pool matching: two pools match iff their ``pool_role`` frozensets
            are equal. Disagg never enumerates the role-name vocabulary —
            adding a new role on the manager side requires no disagg change.
        mapper_kind: Closed-set discriminator for picking the Mapper family.
        bytes_per_layer: Uniform byte size of one layer's region within the
            slot. The per-layer *offsets* live in ``buffer_entries``; only
            the size is uniform, because a slot may interleave other role
            classes between layers, making the layer stride non-uniform.
            Set for every kind; ``None`` only in tables serialized by older
            builders, where consumers re-derive it from the entries.
        section_bytes: SECTIONED views only. Byte size of each section of one
            layer's region, in slot order (``sum == bytes_per_layer``). Each
            section is TP-sharded independently, so a TP mismatch is resolved
            per section.
        bytes_per_head: INDEXED views whose head count is not derivable from
            ``RankInfo.attention`` (recurrent SSM state). ``bytes_per_layer //
            bytes_per_head`` is the per-rank head count. Attention K/V leaves
            it ``None``; its head count is ``num_kv_heads``.
        num_kv_heads: Attention K/V views only. Per-rank KV-head count shared
            by every layer of the view, so views of one rank (e.g. target and
            draft layers) may shard or replicate heads differently. Required
            for head-sharded attention views; ``None`` for replicated and
            recurrent-state views, which do not use attention head counts.
        ring_slot_bytes: REPLICATED views only. When set, each layer's region
            is a ring of ``bytes_per_layer // ring_slot_bytes`` token slots,
            and the token at global position ``p`` lives in slot
            ``p % num_slots`` of the ring in the page that holds ``p``. The two
            sides may size their rings differently, so the transfer moves the
            positions both rings retain slot by slot instead of copying the
            region verbatim.
    """

    pool_idx: int
    buffer_entries: np.ndarray  # dtype=BUFFER_ENTRY_DTYPE
    pool_role: FrozenSet[str] = field(default_factory=frozenset)
    mapper_kind: MapperKind = MapperKind.INDEXED
    bytes_per_layer: Optional[int] = None
    section_bytes: Optional[List[int]] = None
    bytes_per_head: Optional[int] = None
    ring_slot_bytes: Optional[int] = None
    num_kv_heads: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "pool_idx": int(self.pool_idx),
            "buffer_entries": self.buffer_entries.tolist(),
            "pool_role": sorted(self.pool_role),
            "mapper_kind": int(self.mapper_kind),
            "bytes_per_layer": (
                int(self.bytes_per_layer) if self.bytes_per_layer is not None else None
            ),
            "section_bytes": (
                [int(x) for x in self.section_bytes] if self.section_bytes is not None else None
            ),
            "bytes_per_head": (
                int(self.bytes_per_head) if self.bytes_per_head is not None else None
            ),
            "num_kv_heads": int(self.num_kv_heads) if self.num_kv_heads is not None else None,
            "ring_slot_bytes": (
                int(self.ring_slot_bytes) if self.ring_slot_bytes is not None else None
            ),
        }

    @staticmethod
    def from_dict(data: dict) -> "PoolView":
        raw = data.get("buffer_entries", [])
        # msgpack deserializes tuples as lists; np.array requires tuples for
        # structured dtypes (enforced in numpy >=2.0), so convert explicitly.
        return PoolView(
            pool_idx=int(data["pool_idx"]),
            buffer_entries=np.array(
                [tuple(row) for row in raw],
                dtype=BUFFER_ENTRY_DTYPE,
            ),
            pool_role=frozenset(data["pool_role"]),
            mapper_kind=MapperKind(int(data["mapper_kind"])),
            bytes_per_layer=(
                int(data["bytes_per_layer"]) if data.get("bytes_per_layer") is not None else None
            ),
            section_bytes=(
                [int(x) for x in data["section_bytes"]]
                if data.get("section_bytes") is not None
                else None
            ),
            bytes_per_head=(
                int(data["bytes_per_head"]) if data.get("bytes_per_head") is not None else None
            ),
            num_kv_heads=(
                int(data["num_kv_heads"]) if data.get("num_kv_heads") is not None else None
            ),
            ring_slot_bytes=(
                int(data["ring_slot_bytes"]) if data.get("ring_slot_bytes") is not None else None
            ),
        )


@dataclass
class LayerGroup:
    """Base class for one life cycle / layer-group.

    Shared structure:
      - kind: how this group's region IDs are interpreted. PAGED extracts per-block base pointers
        and aligns on window/beam/SWA; STATE extracts per-layer pointers within one slot and has no
        block alignment.
      - pool_group_idx: index into KVCachePageTable.pool_groups
      - local_layers: local ↔ global layer ID mapping
      - pool_views: logical views into pool_groups[pool_group_idx].pools
    """

    pool_group_idx: int
    kind: CacheKind = CacheKind.PAGED
    local_layers: List[LocalLayer] = field(default_factory=list)
    pool_views: List[PoolView] = field(default_factory=list)

    def to_dict(self) -> dict:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, data: dict) -> "LayerGroup":
        kind = int(data["kind"])
        if kind == CacheKind.PAGED:
            return AttentionLayerGroup.from_dict(data)
        elif kind == CacheKind.STATE:
            return MambaLayerGroup.from_dict(data)
        raise ValueError(f"Unknown layer group kind: {kind}")


@dataclass
class AttentionLayerGroup(LayerGroup):
    """Layer group for attention KV cache."""

    kv_head_num_per_rank: int = 0
    sliding_window_size: Optional[int] = None
    # A standalone draft head owns the whole retained window, including under CP.
    cp_as_tp: bool = False
    total_kv_head_num: Optional[int] = None
    draft_window_size: Optional[int] = None

    def __post_init__(self) -> None:
        if self.cp_as_tp:
            if self.draft_window_size is None or self.draft_window_size <= 0:
                raise ValueError("Standalone draft KV requires a positive history window")
            if self.total_kv_head_num is None or self.total_kv_head_num <= 0:
                raise ValueError("Standalone draft KV requires a positive global head count")

    def to_dict(self) -> dict:
        data = {
            "kind": int(self.kind),
            "pool_group_idx": int(self.pool_group_idx),
            "kv_head_num_per_rank": int(self.kv_head_num_per_rank),
            "sliding_window_size": self.sliding_window_size,
            "local_layers": [ll.to_dict() for ll in self.local_layers],
            "pool_views": [pv.to_dict() for pv in self.pool_views],
        }
        if self.cp_as_tp:
            # Only standalone draft groups carry these keys, so every other
            # group serializes exactly as before.
            data.update(
                cp_as_tp=True,
                total_kv_head_num=self.total_kv_head_num,
                draft_window_size=self.draft_window_size,
            )
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "AttentionLayerGroup":
        if data.get("cp_as_tp_shards", 1) != 1:
            raise ValueError("Page-sharded draft KV cannot be transferred as complete heads")
        return cls(
            pool_group_idx=int(data["pool_group_idx"]),
            local_layers=[LocalLayer.from_dict(x) for x in data.get("local_layers", [])],
            pool_views=[PoolView.from_dict(pv) for pv in data.get("pool_views", [])],
            kv_head_num_per_rank=int(data["kv_head_num_per_rank"]),
            sliding_window_size=data.get("sliding_window_size"),
            cp_as_tp=bool(data.get("cp_as_tp", False)),
            total_kv_head_num=data.get("total_kv_head_num"),
            draft_window_size=data.get("draft_window_size"),
        )


# Native role names of the hybrid Mamba managers (``MambaRole.CONV_STATE`` /
# ``MambaRole.SSM_STATE``), spelled out here because page.py must not import
# the manager.
MAMBA_CONV_ROLE = frozenset({"conv_state"})
MAMBA_SSM_ROLE = frozenset({"ssm_state"})


@dataclass
class MambaLayerGroup(LayerGroup):
    """Layer group for recurrent (STATE life cycle) states.

    One slot per request; every view of the group is addressed by the same
    slot id. Pools are accessed the same way as attention:
        pool_groups[pool_group_idx].pools[pool_view.pool_idx]

    Views are matched to a peer by ``pool_role``; how each view reshards
    under a TP mismatch is described on the view itself (``mapper_kind``
    plus ``section_bytes`` / ``bytes_per_head``), so a group may carry any
    mix of recurrent roles (Mamba2 / GDN conv and SSM state, KDA state, PLE
    side state) without the group knowing which is which.

    Each physical slot packs its coalesced layers and roles together.
    """

    def __post_init__(self) -> None:
        self.kind = CacheKind.STATE

    def to_dict(self) -> dict:
        return {
            "kind": int(self.kind),
            "pool_group_idx": int(self.pool_group_idx),
            "local_layers": [ll.to_dict() for ll in self.local_layers],
            "pool_views": [pv.to_dict() for pv in self.pool_views],
            "slot_major_layout": True,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MambaLayerGroup":
        if data.get("slot_major_layout", True) is not True:
            raise ValueError(
                "Python transceiver does not support the layer-major recurrent-state "
                "layout of KV cache manager V1; use a V2 slot-major peer."
            )
        return cls(
            pool_group_idx=int(data["pool_group_idx"]),
            local_layers=[LocalLayer.from_dict(x) for x in data["local_layers"]],
            pool_views=[PoolView.from_dict(pv) for pv in data["pool_views"]],
        )


@dataclass
class KVCachePageTable:
    tokens_per_block: int
    layer_groups: List[LayerGroup]
    pool_groups: List[PhysicalPoolGroup]  # indexed by LayerGroup.pool_group_idx

    @property
    def has_host_pools(self) -> bool:
        """Whether any transferable allocation is backed by host memory."""
        return any(pool.memory_type == "DRAM" for group in self.pool_groups for pool in group.pools)

    def to_dict(self) -> dict:
        return {
            "tokens_per_block": int(self.tokens_per_block),
            "layer_groups": [lg.to_dict() for lg in self.layer_groups],
            "pool_groups": [pg.to_dict() for pg in self.pool_groups],
        }

    @staticmethod
    def from_dict(data: dict) -> "KVCachePageTable":
        return KVCachePageTable(
            tokens_per_block=int(data["tokens_per_block"]),
            layer_groups=[LayerGroup.from_dict(lg) for lg in data.get("layer_groups", [])],
            pool_groups=[PhysicalPoolGroup.from_dict(pg) for pg in data.get("pool_groups", [])],
        )
