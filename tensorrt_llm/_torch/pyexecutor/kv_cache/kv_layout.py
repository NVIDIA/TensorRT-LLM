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
"""How a KV cache manager describes its own buffers, and how two descriptions meet.

Each buffer declares its transfer mapping where it is registered:
``BufferConfig(role=..., size=..., mapping=by_head(...))``. The mapping is a
``BufferMapping`` -- a ``fn(buf, ctx)`` that lays the buffer's bytes out as
``BufferLayout``s of ``ByteSpan``s, plus flags declaring a derived or local-only
or per-request-rebuilt role, and the buffer's element type, split dimensions and
recurrent-state kind where they differ from the pool's. The mapping factories --
``by_head``, ``sectioned``, ``replicated``, ``ring``, ``local_only`` and
``derived`` -- wrap one builder each, so a declaration reads as one word; any
``fn(buf, ctx)`` works directly too.

The ``BufferConfig``/``AttentionLayerConfig``/``SsmLayerConfig``/``RegionBuffer``
names here are transparent stand-ins for the native ``runtime`` configs: the
``mapping`` a buffer carries is collected under ``collect_buffer_mappings()``
(which ``KVCacheManagerV2.__init__`` holds while it builds its config) into the
manager's ``_buffer_mappings``, keyed ``(internal layer id, role)`` -- zero
changes to the native classes. A buffer that declares none -- a minimal manager
that registers nothing -- takes ``default_map_buffer``'s answer.

``build_manager_kv_layout`` reads the manager once and runs the declared
mappings into a ``KVLayout``: a msgpack-safe self-description of every physical
pool's slots as ``BufferLayout`` cells, the layer groups, this rank's place in
its grids, and the derived roles. Two ``KVLayout``s meet in
``intersect_pool_pair``, the single dict-intersection solver that turns a pair
of pools into copy segments -- any layout any two ranks state, not just the
layouts some mapper kind was hardcoded for.

This module knows nothing of ``disaggregation`` or ``page_table`` and imports
neither; at top level it imports only the standard library. ``runtime`` values
are imported lazily inside the functions that use them, so importing this
module loads nothing of the runtime.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import math
import numbers
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

__all__ = [
    "Arrangement",
    "AttentionLayerConfig",
    "BufferConfig",
    "BufferContext",
    "BufferInfo",
    "BufferMapping",
    "CELLS_MOST",
    "ByteSpan",
    "CopySeg",
    "HND",
    "KVLayout",
    "LayerGroupLayout",
    "BufferLayout",
    "NHD",
    "Order",
    "PoolLayout",
    "Refusal",
    "RegionBuffer",
    "RingCopyPlan",
    "SsmLayerConfig",
    "by_head",
    "canonical_dtype",
    "collect_buffer_mappings",
    "default_map_buffer",
    "derived",
    "expand_buffer",
    "explicit_layer_specs",
    "format_digest",
    "intersect_pool_pair",
    "kv_dtype_name",
    "layer_groups",
    "layer_ids_of",
    "local_only",
    "mamba_effective_tp",
    "renumber_buffer_mappings",
    "replicated",
    "ring",
    "sectioned",
    "state_split",
    "validate_pool",
    "virtual_layers",
    "build_manager_kv_layout",
]


def _refuse(refusals: list, code: str, detail: str) -> None:
    refusals.append(Refusal(code, detail))


# -- element types ------------------------------------------------------------------------------

_DTYPE_BITS = {
    "fp64": 64,
    "fp32": 32,
    "fp16": 16,
    "bf16": 16,
    "fp8_e4m3": 8,
    "fp8_e5m2": 8,
    "nvfp4": 4,
    # Values stored with the scales of their blocks: E4M3 with an FP32 scale per 128, and MXFP4,
    # E2M1 with a UE8M0 scale per 32. Named apart so that bytes scaled otherwise never pair
    # with them.
    "fp8_e4m3_fp32_per_128": 8,
    "mxfp4": 4,
    "int4": 4,
    "int8": 8,
    "uint8": 8,
    "int16": 16,
    "int32": 32,
    "int64": 64,
    "bool": 8,
}

_DTYPE_SPELLINGS = {
    "fp64": ("float64", "double"),
    "fp32": ("float32", "float"),
    "fp16": ("float16", "half"),
    "bf16": ("bfloat16",),
    # TRT-LLM's FP8 is E4M3: the bindings' DataType.FP8 and the "fp8" of a config.
    "fp8_e4m3": ("fp8", "float8_e4m3fn", "e4m3"),
    "fp8_e5m2": ("float8_e5m2", "e5m2"),
    # E2M1 data with FP8 block scales, as a KV cache keeps FP4; torch packs two to a byte.
    "nvfp4": ("fp4", "float4_e2m1fn_x2", "e2m1"),
    "int4": ("int4_weightonly", "int4b"),
}

_DTYPES = {
    spelling: canonical
    for canonical in _DTYPE_BITS
    for spelling in (canonical, *_DTYPE_SPELLINGS.get(canonical, ()))
}


def canonical_dtype(dtype: Any) -> str | None:
    """The one name of an element type, however it is spelled: a torch dtype read through
    ``str``, a bindings ``DataType`` read through its ``name``, an enum member of like
    shape, or a string; None of None. The names are those of ``_DTYPE_BITS``; TRT-LLM's
    FP8 is E4M3, so ``"fp8"`` and ``DataType.FP8`` are ``fp8_e4m3``. A ValueError where
    ``dtype`` spells no element type named here."""
    if dtype is None:
        return None
    text = dtype if isinstance(dtype, str) else str(getattr(dtype, "name", None) or dtype)
    text = text.strip().lower()
    for prefix in ("torch.", "datatype."):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    canonical = _DTYPES.get(text)
    if canonical is None:
        raise ValueError(
            f"{dtype!r} spells no element type named here; one of {sorted(_DTYPE_BITS)}, or a "
            "torch or bindings spelling of one"
        )
    return canonical


# -- why a layout does not map -------------------------------------------------------------------


class Refusal(NamedTuple):
    """One way a manager's layout fails to map, with a code a reader can tell apart and what
    was found."""

    code: str
    detail: str

    # Gates of the manager.
    DRAFT_MANAGER = "draft_manager"
    BEAM_WIDTH = "beam_width"
    KV_COMPRESSION = "kv_compression"
    MIXED_PRECISION = "mixed_precision"
    LOCALITY_DOMAINS = "locality_domains"
    UNSUPPORTED_CP = "unsupported_cp"
    UNMANAGED_STATE = "unmanaged_state"
    DERIVED_NOT_REBUILT = "derived_not_rebuilt"
    UNTRANSFERRED_NOT_SUPPORTED = "untransferred_not_supported"
    SPEC_ERROR = "spec_error"
    # What a buffer or a pool states that no mapped buffer states.
    NOT_TOTAL = "not_total"
    ORDER_CONFLICT = "order_conflict"
    RING_CONFLICT = "ring_conflict"
    SPARSE_BUFFER = "sparse_buffer"
    SUBPAGE_BLOCK = "subpage_block"
    DTYPE_ERROR = "dtype_error"
    LAYOUT_ERROR = "layout_error"
    FORMAT_INVALID = "format_invalid"
    PLACE_OUT_OF_RANGE = "place_out_of_range"
    PART_OUT_OF_RANGE = "part_out_of_range"


class LayoutError(ValueError):
    """``build_manager_kv_layout`` could not state a usable layout: the refusals it found,
    joined."""


# -- the order of a page's cells ------------------------------------------------------------------


class Order(str, Enum):
    """How the cells of a page of one role are arranged: ``HND`` heads outer
    (``[unit][token][elem]``), ``NHD`` tokens outer (``[token][unit][elem]``). Any
    other arrangement states itself as a custom ``mapping`` fn's spans."""

    HND = "hnd"
    NHD = "nhd"


HND = Order.HND
"""Heads (units) outermost: ``[unit][token][elem]``, the dense head-major order."""

NHD = Order.NHD
"""Tokens outermost: ``[token][unit][elem]``, the dense token-major order."""

Arrangement = Order
"""The order an attention backend declares of a page it writes: the same value as ``Order``."""


# -- the one universal buffer representation -----------------------------------------------------


class ByteSpan(NamedTuple):
    """One strided run of logical-to-physical cells inside a pool slot.

    For k in 0 .. count - 1:
      logical cell (channel_start + k * channel_step, pos_start + k * pos_step)
      lies at [byte_offset + k * byte_stride, byte_offset + k * byte_stride + elem_bytes)
      of the slot.
    """

    channel_start: int
    pos_start: int
    byte_offset: int
    elem_bytes: int
    count: int = 1
    channel_step: int = 0
    pos_step: int = 0
    byte_stride: int = 0


class BufferLayout(NamedTuple):
    """One logical buffer's mapping inside a pool slot -- the sole buffer representation.

    ``layer_id`` the global layer id the transfer names the buffer's content by;
    ``role`` the role's name; ``dtype`` the canonical element type (a
    ``_DTYPE_BITS`` name); ``spans`` the cells this rank holds; ``shared``
    whether a peer may receive these bytes (a local-only or derived share is
    never moved); ``tokens_per_pos`` the tokens one position stands for;
    ``ring_slots`` the number of slots the buffer is a token ring of, or None;
    ``opaque`` the bytes move whole or not at all; ``pack_format`` a packed
    or otherwise dtype-overloading layout's own name (pages carrying their own
    scales, fixed records) so that two element-identical but differently packed
    buffers never pair; ``dup_factor`` how many
    ranks of one attention data-parallel group hold identical copies of each
    logical unit (1 for head-sharded buffers, ``tp_size_per_dp_group`` for
    replicated ones, ``tp_size_per_dp_group // total_heads`` for duplicated
    GQA heads) -- the deterministic pairwise sender election needs nothing
    beyond it and the two ranks' places.
    """

    layer_id: int
    role: str
    dtype: str | None
    spans: tuple[ByteSpan, ...]
    shared: bool = True
    tokens_per_pos: int = 1
    ring_slots: int | None = None
    opaque: bool = False
    dup_factor: int = 1
    pack_format: str | None = None


CELLS_MOST = 262_144
"""The most cells one buffer's spans may expand to (a guard against pathological
or malicious payloads, not a layout limit)."""


def _expand_points(buf: BufferLayout) -> tuple[tuple[int, int, int, int], ...] | None:
    """Every cell of ``buf`` as ``(channel, pos, byte_offset, elem_bytes)`` rows,
    shared across callers; ``None`` where the buffer or a span is malformed --
    type-checked before the cache so an unhashable shape answers ``None``, never
    a ``TypeError``."""
    if (
        type(buf) is not BufferLayout
        or type(buf.spans) is not tuple
        or any(
            type(span) is not ByteSpan or not all(type(v) is int for v in span)
            for span in buf.spans
        )
    ):
        return None
    return _expand_cached(buf)


@lru_cache(maxsize=1024)
def _expand_cached(buf: BufferLayout) -> tuple[tuple[int, int, int, int], ...] | None:
    out: list[tuple[int, int, int, int]] = []
    elem_bytes = buf.spans[0].elem_bytes if buf.spans else 0
    total = 0
    for span in buf.spans:
        if (
            span.count < 1
            or span.elem_bytes < 1
            or span.byte_offset < 0
            or span.elem_bytes != elem_bytes
        ):
            return None
        total += span.count
        if total > CELLS_MOST:
            return None
        for k in range(span.count):
            unit = span.channel_start + k * span.channel_step
            cell = span.pos_start + k * span.pos_step
            off = span.byte_offset + k * span.byte_stride
            if unit < 0 or cell < 0 or off < 0:
                return None
            out.append((unit, cell, off, span.elem_bytes))
    return tuple(out)


def expand_buffer(buf: BufferLayout) -> list[tuple[int, int, int, int]] | None:
    """Every cell of ``buf`` as ``(channel, pos, byte_offset, elem_bytes)`` rows; None
    where a span is malformed (non-int fields, negative counts or offsets, mixed
    element widths, or more than ``CELLS_MOST`` cells)."""
    points = _expand_points(buf)
    return None if points is None else list(points)


# -- the wire self-description --------------------------------------------------------------------


class LayerGroupLayout(NamedTuple):
    """One life cycle's layers as the transfer names them.

    ``layer_group_id`` indexes ``Chunk.block_ids_per_layer_groups``;
    ``local_layer_ids`` the manager's internal ids in group order;
    ``global_layer_ids`` the collision-free layer ids buffers name, in the
    same order; ``pool_indices`` the ``pool_idx`` of this group's views
    inside ``KVLayout.pools``.
    """

    layer_group_id: int
    is_state: bool
    sliding_window_size: int | None
    local_layer_ids: tuple[int, ...]
    global_layer_ids: tuple[int, ...]
    pool_indices: tuple[int, ...]

    def to_dict(self) -> dict:
        return {
            "layer_group_id": self.layer_group_id,
            "is_state": self.is_state,
            "sliding_window_size": self.sliding_window_size,
            "local_layer_ids": list(self.local_layer_ids),
            "global_layer_ids": list(self.global_layer_ids),
            "pool_indices": list(self.pool_indices),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LayerGroupLayout":
        return cls(
            layer_group_id=int(data["layer_group_id"]),
            is_state=bool(data["is_state"]),
            sliding_window_size=data.get("sliding_window_size"),
            local_layer_ids=tuple(int(x) for x in data["local_layer_ids"]),
            global_layer_ids=tuple(int(x) for x in data["global_layer_ids"]),
            pool_indices=tuple(int(x) for x in data["pool_indices"]),
        )


class PoolLayout(NamedTuple):
    """One transferable view of one physical pool's slots.

    ``pool_group_idx`` and ``pool_in_group`` address the physical pool
    (``pool_group_descs[g].pools[pool_in_group]``); ``pool_idx`` is this
    view's index among its layer group's views -- the index
    ``Chunk.excluded_pool_views`` and the peer's pool matching name it by.
    ``page_tokens`` the tokens one slot's cells count from (1 for a
    recurrent-state slot); ``slot_bytes`` the bytes of one slot;
    ``buffers`` the mapped buffers; the rest the physical pool's own facts.
    """

    layer_group_id: int
    pool_group_idx: int
    pool_idx: int
    pool_in_group: int
    is_state: bool
    page_tokens: int
    slot_bytes: int
    buffers: tuple[BufferLayout, ...]
    base_address: int = 0
    slot_stride_bytes: int = 0
    num_slots: int = 0
    memory_type: str = "VRAM"
    mapped_ranges: tuple[tuple[int, int], ...] | None = None

    @property
    def shared_bytes(self) -> int:
        """The bytes of one slot a peer may move: the cells of the shared buffers."""
        return sum(
            span.count * span.elem_bytes for buf in self.buffers if buf.shared for span in buf.spans
        )

    def slot_ptr(self, slot_id: int) -> int:
        """The base address of one slot of this pool."""
        return self.base_address + slot_id * self.slot_stride_bytes

    def to_dict(self) -> dict:
        return {
            "layer_group_id": self.layer_group_id,
            "pool_group_idx": self.pool_group_idx,
            "pool_idx": self.pool_idx,
            "pool_in_group": self.pool_in_group,
            "is_state": self.is_state,
            "page_tokens": self.page_tokens,
            "slot_bytes": self.slot_bytes,
            "buffers": [
                [
                    b.layer_id,
                    b.role,
                    b.dtype,
                    [list(s) for s in b.spans],
                    b.shared,
                    b.tokens_per_pos,
                    b.ring_slots,
                    b.opaque,
                    b.dup_factor,
                    b.pack_format,
                ]
                for b in self.buffers
            ],
            "base_address": self.base_address,
            "slot_stride_bytes": self.slot_stride_bytes,
            "num_slots": self.num_slots,
            "memory_type": self.memory_type,
            "mapped_ranges": (
                [list(r) for r in self.mapped_ranges] if self.mapped_ranges is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PoolLayout":
        buffers = tuple(
            BufferLayout(
                layer_id=int(b[0]),
                role=str(b[1]),
                dtype=None if b[2] is None else str(b[2]),
                spans=tuple(ByteSpan(*(int(v) for v in span)) for span in b[3]),
                shared=bool(b[4]),
                tokens_per_pos=int(b[5]),
                ring_slots=None if b[6] is None else int(b[6]),
                opaque=bool(b[7]),
                dup_factor=int(b[8]),
                pack_format=None if len(b) < 10 else b[9],
            )
            for b in data["buffers"]
        )
        ranges = data.get("mapped_ranges")
        return cls(
            layer_group_id=int(data["layer_group_id"]),
            pool_group_idx=int(data["pool_group_idx"]),
            pool_idx=int(data["pool_idx"]),
            pool_in_group=int(data["pool_in_group"]),
            is_state=bool(data["is_state"]),
            page_tokens=int(data["page_tokens"]),
            slot_bytes=int(data["slot_bytes"]),
            buffers=buffers,
            base_address=int(data["base_address"]),
            slot_stride_bytes=int(data["slot_stride_bytes"]),
            num_slots=int(data["num_slots"]),
            memory_type=str(data["memory_type"]),
            mapped_ranges=(None if ranges is None else tuple((int(a), int(b)) for a, b in ranges)),
        )


class KVLayout(NamedTuple):
    """What one rank's manager states of its pools, serialized to every peer.

    A plain record of ints, strings, bools, tuples and Nones only:
    ``asdict``/``deepcopy``/``msgpack``-safe by construction.
    """

    tokens_per_block: int
    tp_size: int
    tp_rank: int
    dp_size: int
    dp_rank: int
    cp_size: int
    cp_rank: int
    attention_dp: bool
    pools: tuple[PoolLayout, ...]
    layer_groups: tuple[LayerGroupLayout, ...]
    derived_roles: tuple[str, ...] = ()

    @property
    def tp_size_per_dp_group(self) -> int:
        """The tensor-parallel ranks of one attention data-parallel group, as
        ``RankInfo.tp_size_per_dp_group`` answers it."""
        return self.tp_size // self.dp_size if self.attention_dp else self.tp_size

    def mamba_tp(self) -> tuple[int, int]:
        """The (size, rank) of the grid recurrent state shards over, as the old
        ``MambaPolicy._mamba_tp`` derived it: tensor times context ranks under
        Helix, context ranks alone under Helix with attention-DP on one tensor
        rank, one rank under attention-DP, else the tensor ranks of one
        attention data-parallel group."""
        if self.cp_size > 1:
            if self.attention_dp:
                return (self.cp_size, self.cp_rank) if self.tp_size == 1 else (1, 0)
            return self.tp_size * self.cp_size, self.tp_rank * self.cp_size + self.cp_rank
        if self.attention_dp:
            return 1, 0
        return self.tp_size, self.tp_rank

    def pools_of(self, layer_group_id: int) -> list[PoolLayout]:
        """This layer group's views of its pools, in ``pool_idx`` order."""
        return [p for p in self.pools if p.layer_group_id == layer_group_id]

    def unique_pool_memory_descs(
        self, device_id: int, memory_type: str | None = None
    ) -> list[tuple[int, int, int, str]]:
        """Deduplicated ``(base, size, device, label)`` pool descriptors for
        memory registration, optionally filtered by ``memory_type``. A pool
        with holes registers each backed range; a view wholly inside an
        already-registered range is skipped."""
        unique: dict[tuple[int, int, str], int] = {}

        def add_pool(pool: PoolLayout, size: int) -> None:
            ranges = pool.mapped_ranges if pool.mapped_ranges is not None else ((0, size),)
            for start, end in ranges:
                base = pool.base_address + start
                if end <= start or any(
                    kind == pool.memory_type and b <= base and base + end - start <= b + s
                    for b, s, kind in unique
                ):
                    continue
                unique[(base, end - start, pool.memory_type)] = len(unique)

        for lg in self.layer_groups:
            views = self.pools_of(lg.layer_group_id)
            if lg.is_state:
                # Recurrent roles may share one allocation (interleaved, equal
                # sizes) or be separate (unequal sizes). Process lowest-base
                # first so the covering region registers before higher-offset
                # roles that fall inside it.
                for pool in sorted(views, key=lambda p: p.base_address):
                    if pool.mapped_ranges is None and any(
                        kind == pool.memory_type and b <= pool.base_address < b + s
                        for b, s, kind in unique
                    ):
                        continue
                    add_pool(pool, pool.num_slots * pool.slot_stride_bytes)
            else:
                for pool in views:
                    add_pool(pool, pool.num_slots * pool.slot_stride_bytes)
        return [
            (base, size, 0 if kind == "DRAM" else device_id, f"kv_cache_memory_pool{idx}")
            for (base, size, kind), idx in unique.items()
            if memory_type is None or memory_type == kind
        ]

    def to_dict(self) -> dict:
        return {
            "tokens_per_block": self.tokens_per_block,
            "tp_size": self.tp_size,
            "tp_rank": self.tp_rank,
            "dp_size": self.dp_size,
            "dp_rank": self.dp_rank,
            "cp_size": self.cp_size,
            "cp_rank": self.cp_rank,
            "attention_dp": self.attention_dp,
            "pools": [p.to_dict() for p in self.pools],
            "layer_groups": [g.to_dict() for g in self.layer_groups],
            "derived_roles": list(self.derived_roles),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "KVLayout":
        return cls(
            tokens_per_block=int(data["tokens_per_block"]),
            tp_size=int(data["tp_size"]),
            tp_rank=int(data["tp_rank"]),
            dp_size=int(data["dp_size"]),
            dp_rank=int(data["dp_rank"]),
            cp_size=int(data["cp_size"]),
            cp_rank=int(data["cp_rank"]),
            attention_dp=bool(data["attention_dp"]),
            pools=tuple(PoolLayout.from_dict(p) for p in data["pools"]),
            layer_groups=tuple(LayerGroupLayout.from_dict(g) for g in data["layer_groups"]),
            derived_roles=tuple(str(r) for r in data.get("derived_roles", ())),
        )


# -- pool validation and digest ---------------------------------------------------------------------


def validate_pool(pool: PoolLayout) -> None:
    """Refuse a malformed ``PoolLayout`` -- every check the transfer leans on:
    exact int fields, cells inside the page's cell bound, bytes inside the
    slot, no duplicate ``(layer, name, channel, pos)``, no overlapping bytes
    across all the slot's buffers."""
    if (
        not isinstance(pool.page_tokens, int)
        or isinstance(pool.page_tokens, bool)
        or pool.page_tokens <= 0
    ):
        raise ValueError(f"pool {pool.pool_idx}: page_tokens {pool.page_tokens!r}")
    if (
        not isinstance(pool.slot_bytes, int)
        or isinstance(pool.slot_bytes, bool)
        or pool.slot_bytes <= 0
    ):
        raise ValueError(f"pool {pool.pool_idx}: slot_bytes {pool.slot_bytes!r}")
    seen_coords: set[tuple[int, str, int, int]] = set()
    intervals: list[tuple[int, int]] = []
    shared_meta: dict[tuple[int, str], tuple] = {}
    for buf in pool.buffers:
        if (
            not isinstance(buf.layer_id, int)
            or isinstance(buf.layer_id, bool)
            or buf.layer_id < 0
            or not isinstance(buf.role, str)
            or not isinstance(buf.shared, bool)
            or not isinstance(buf.opaque, bool)
            or not isinstance(buf.tokens_per_pos, int)
            or isinstance(buf.tokens_per_pos, bool)
            or buf.tokens_per_pos < 1
            or pool.page_tokens % buf.tokens_per_pos != 0
            or (
                buf.ring_slots is not None
                and (
                    not isinstance(buf.ring_slots, int)
                    or isinstance(buf.ring_slots, bool)
                    or buf.ring_slots <= 0
                )
            )
            or not isinstance(buf.dup_factor, int)
            or isinstance(buf.dup_factor, bool)
            or buf.dup_factor < 1
            or (buf.pack_format is not None and not isinstance(buf.pack_format, str))
        ):
            raise ValueError(f"pool {pool.pool_idx}: malformed buffer ({buf.layer_id}, {buf.role})")
        if buf.dtype is not None and not isinstance(buf.dtype, str):
            raise ValueError(
                f"pool {pool.pool_idx}: buffer ({buf.layer_id}, {buf.role}) has a non-string dtype"
            )
        cells = _expand_points(buf)
        if cells is None:
            raise ValueError(
                f"pool {pool.pool_idx}: buffer ({buf.layer_id}, {buf.role}) has malformed spans"
            )
        if not cells:
            raise ValueError(
                f"pool {pool.pool_idx}: buffer ({buf.layer_id}, {buf.role}) declares no cells"
            )
        if buf.opaque:
            # An opaque buffer moves whole by extent: its bytes must form one
            # contiguous block, or nothing says where the gaps went.
            ends = [off + elem for _, _, off, elem in cells]
            if max(ends) - min(off for _, _, off, _ in cells) != len(cells) * cells[0][3]:
                raise ValueError(
                    f"pool {pool.pool_idx}: opaque buffer ({buf.layer_id}, {buf.role}) "
                    "is not one contiguous block"
                )
        if buf.shared:
            meta_key = (buf.layer_id, buf.role)
            meta = (buf.tokens_per_pos, cells[0][3], buf.dtype, buf.pack_format, buf.opaque)
            if shared_meta.setdefault(meta_key, meta) != meta:
                raise ValueError(
                    f"pool {pool.pool_idx}: shared buffers of ({buf.layer_id}, {buf.role}) "
                    "state different metadata"
                )
        page_cells = pool.page_tokens // buf.tokens_per_pos
        for unit, cell, off, elem in cells:
            if cell >= page_cells:
                raise ValueError(
                    f"pool {pool.pool_idx}: buffer ({buf.layer_id}, {buf.role}) cell "
                    f"{cell} exceeds the page's {page_cells} cells"
                )
            if off + elem > pool.slot_bytes:
                raise ValueError(
                    f"pool {pool.pool_idx}: buffer ({buf.layer_id}, {buf.role}) bytes "
                    f"[{off}, {off + elem}) exceed the slot's {pool.slot_bytes}"
                )
            coord = (buf.layer_id, buf.role, unit, cell)
            if coord in seen_coords:
                raise ValueError(
                    f"pool {pool.pool_idx}: duplicate logical cell "
                    f"({buf.layer_id}, {buf.role}, {unit}, {cell})"
                )
            seen_coords.add(coord)
            intervals.append((off, off + elem))
    intervals.sort()
    for (a0, a1), (b0, _b1) in zip(intervals, intervals[1:]):
        if b0 < a1:
            raise ValueError(f"pool {pool.pool_idx}: slot bytes [{b0}, {a1}) are claimed twice")


def format_digest(pool: PoolLayout) -> str:
    """A canonical digest of the pool's shared layout: every expanded cell of
    every buffer, sorted -- naturally unique, so two physically equal span
    groupings (one span of 8 cells or two of 4, reordered buffers) hash
    identically and different layouts hash differently."""
    rows = sorted(
        (
            b.layer_id,
            b.role,
            b.dtype or "",
            b.tokens_per_pos,
            int(b.shared),
            int(b.opaque),
            b.ring_slots or 0,
            b.pack_format or "",
            pool.page_tokens,
            pool.slot_bytes,
            unit,
            cell,
            off,
            elem,
        )
        for b in pool.buffers
        for (unit, cell, off, elem) in (_expand_points(b) or ())
    )
    return hashlib.sha256(repr(rows).encode()).hexdigest()


# -- the single universal intersection solver -------------------------------------------------------


class CopySeg(NamedTuple):
    """One transferable run inside a pair of slot groups: ``nbytes`` at
    ``src_offset`` of source relative page ``src_rel_page`` to ``dst_offset``
    of destination relative page ``dst_rel_page``. Relative pages index the
    period's pages: period ``lcm(src.page_tokens, dst.page_tokens)`` tokens
    spans ``period_src`` source pages and ``period_dst`` destination pages."""

    src_rel_page: int
    src_offset: int
    dst_rel_page: int
    dst_offset: int
    nbytes: int


class RingCopyPlan(NamedTuple):
    """How a pair of token rings meets: per-layer byte offsets of the ring
    buffer within its slot on each side, one ring slot's bytes, the rings'
    lengths, and the positions both rings can hold. Position ``p`` of a page
    lies in ring slot ``p % slots``; the mapper splits each asked position
    range wherever either ring wraps."""

    src_layer_offsets: tuple[int, ...]
    dst_layer_offsets: tuple[int, ...]
    slot_bytes: int
    src_slots: int
    dst_slots: int

    @property
    def retained_positions(self) -> int:
        """The most recent positions both rings can hold."""
        return min(self.src_slots, self.dst_slots)


def _owns_buffer_transfer(
    src_layout: KVLayout, dst_layout: KVLayout, src_buf: BufferLayout, dst_buf: BufferLayout
) -> bool:
    """Whether this source rank is the elected sender of one buffer pair's cells.

    A logical unit held identically on several ranks of one attention
    data-parallel group must be sent once, by one rank, per destination:
    disjoint shards (``dup_factor`` 1) already guarantee unique ownership, so
    every rank sends; duplicated bytes elect one sender per fan-in group of
    ``ratio`` ranks, rotated by the destination's data-parallel rank --
    ``MambaPolicy``'s fan-in election and ``AttentionPolicy``'s
    duplicate-head pairing are the same rule: ``dup = max(1, factor_self //
    factor_peer)`` with ``factor = total_units * dup_factor``.
    """
    src_tp = src_layout.tp_size_per_dp_group
    dst_tp = dst_layout.tp_size_per_dp_group
    if src_tp < 1 or dst_tp < 1:
        return True
    ratio = max(1, min(src_buf.dup_factor, src_tp) // max(1, min(dst_buf.dup_factor, dst_tp)))
    if ratio <= 1:
        return True
    src_place = src_layout.tp_rank % src_tp
    return src_place % ratio == dst_layout.dp_rank % ratio


def _ring_copy_plan(
    src_layout: KVLayout,
    dst_layout: KVLayout,
    src_pool: PoolLayout,
    dst_pool: PoolLayout,
    src_bufs: list[BufferLayout],
    dst_bufs: list[BufferLayout],
) -> "RingCopyPlan | None":
    """The ``RingCopyPlan`` of two ring pools, or ``None`` where this sender
    rank owns no overlapping ring buffer's transfer. Pools that pair up on a
    ring but disagree on the rings' shape raise ``ValueError``."""
    where = (
        f"pools ({src_pool.layer_group_id}, {src_pool.pool_idx}) and "
        f"({dst_pool.layer_group_id}, {dst_pool.pool_idx})"
    )
    if any(b.ring_slots is None for b in (*src_bufs, *dst_bufs)):
        raise ValueError(f"{where} mix ring and non-ring buffers")
    if len({b.ring_slots for b in src_bufs}) != 1 or len({b.ring_slots for b in dst_bufs}) != 1:
        raise ValueError(f"{where} declare rings of different slot counts")
    src_offsets, dst_offsets = [], []
    slot_bytes = 0
    for src_buf in src_bufs:
        for dst_buf in dst_bufs:
            if src_buf.layer_id != dst_buf.layer_id or src_buf.role != dst_buf.role:
                continue
            src_cells = expand_buffer(src_buf)
            dst_cells = expand_buffer(dst_buf)
            if not src_cells or not dst_cells:
                raise ValueError(
                    f"{where}: ring buffer ({src_buf.layer_id}, {src_buf.role}) expands to no cells"
                )
            src_elem = src_cells[0][3]
            dst_elem = dst_cells[0][3]
            name = f"ring buffer ({src_buf.layer_id}, {src_buf.role})"
            if src_buf.dtype != dst_buf.dtype:
                raise ValueError(f"{where}: {name} dtype {src_buf.dtype} != {dst_buf.dtype}")
            if src_buf.pack_format != dst_buf.pack_format:
                raise ValueError(
                    f"{where}: {name} pack format {src_buf.pack_format} != {dst_buf.pack_format}"
                )
            if src_elem != dst_elem:
                raise ValueError(f"{where}: {name} slot_bytes {src_elem} != {dst_elem}")
            if slot_bytes and slot_bytes != src_elem:
                raise ValueError(f"{where}: {name} slot_bytes {src_elem} != {slot_bytes}")
            if not _owns_buffer_transfer(src_layout, dst_layout, src_buf, dst_buf):
                continue
            src_offsets.append(min(off for _, _, off, _ in src_cells))
            dst_offsets.append(min(off for _, _, off, _ in dst_cells))
            slot_bytes = src_elem
    if not src_offsets:
        return None
    return RingCopyPlan(
        src_layer_offsets=tuple(src_offsets),
        dst_layer_offsets=tuple(dst_offsets),
        slot_bytes=slot_bytes,
        src_slots=src_bufs[0].ring_slots,
        dst_slots=dst_bufs[0].ring_slots,
    )


def intersect_pool_pair(
    src_layout: KVLayout, dst_layout: KVLayout, src_pool: PoolLayout, dst_pool: PoolLayout
) -> "tuple[int, int, list[CopySeg]] | RingCopyPlan | None":
    """How one pair of pool views meets, under the sender-ownership election.

    Returns ``(period_src_pages, period_dst_pages, segments)`` for ordinary
    pools, a ``RingCopyPlan`` for a pair of token rings, or None where the
    two views share no transferable cell. Validates both pools; raises
    ``ValueError`` where the views pair up but disagree on dtype, cell width,
    element width, opaque-ness or an unalignment the solver cannot express
    (replicated or ring buffers across different page token counts).
    """
    validate_pool(src_pool)
    validate_pool(dst_pool)
    src_bufs = [b for b in src_pool.buffers if b.shared]
    dst_bufs = [b for b in dst_pool.buffers if b.shared]
    if not src_bufs or not dst_bufs:
        return None

    if any(b.ring_slots is not None for b in (*src_bufs, *dst_bufs)):
        return _ring_copy_plan(src_layout, dst_layout, src_pool, dst_pool, src_bufs, dst_bufs)

    if src_pool.page_tokens != dst_pool.page_tokens:
        if src_pool.page_tokens % dst_pool.page_tokens and dst_pool.page_tokens % (
            src_pool.page_tokens
        ):
            raise ValueError(
                f"pool page token counts {src_pool.page_tokens} and "
                f"{dst_pool.page_tokens} do not divide"
            )
        if any(b.dup_factor > 1 for b in (*src_bufs, *dst_bufs)):
            raise ValueError(
                "replicated buffers cannot realign across pools of "
                f"{src_pool.page_tokens} and {dst_pool.page_tokens} tokens a page"
            )

    dst_by_key: dict[tuple[int, str], list[BufferLayout]] = {}
    for dst_buf in dst_bufs:
        dst_by_key.setdefault((dst_buf.layer_id, dst_buf.role), []).append(dst_buf)
    period_tokens = math.lcm(src_pool.page_tokens, dst_pool.page_tokens)
    period_src = period_tokens // src_pool.page_tokens
    period_dst = period_tokens // dst_pool.page_tokens

    src_map: dict[tuple[int, str, int, int], tuple[int, int, int]] = {}
    dst_map: dict[tuple[int, str, int, int], tuple[int, int, int]] = {}
    segs: list[CopySeg] = []
    for src_buf in src_bufs:
        dst_list = dst_by_key.get((src_buf.layer_id, src_buf.role))
        if not dst_list:
            continue
        for dst_buf in dst_list:
            if src_buf.dtype != dst_buf.dtype:
                raise ValueError(
                    f"buffer ({src_buf.layer_id}, {src_buf.role}) dtype differs: "
                    f"{src_buf.dtype} vs {dst_buf.dtype}"
                )
            if src_buf.pack_format != dst_buf.pack_format:
                raise ValueError(
                    f"buffer ({src_buf.layer_id}, {src_buf.role}) pack format differs: "
                    f"{src_buf.pack_format} vs {dst_buf.pack_format}"
                )
            if src_buf.tokens_per_pos != dst_buf.tokens_per_pos:
                raise ValueError(
                    f"buffer ({src_buf.layer_id}, {src_buf.role}) cell width differs: "
                    f"{src_buf.tokens_per_pos} vs {dst_buf.tokens_per_pos} tokens"
                )
            if bool(src_buf.opaque) != bool(dst_buf.opaque):
                raise ValueError(f"buffer ({src_buf.layer_id}, {src_buf.role}) opaque flag differs")
        src_cells = _expand_points(src_buf)
        if src_cells is None:
            raise ValueError(f"buffer ({src_buf.layer_id}, {src_buf.role}) has malformed spans")
        if src_buf.opaque:
            # An opaque buffer moves whole or not at all: the same logical
            # cells on both sides, one contiguous extent each of equal
            # length -- the bytes may lie at different offsets of the slot.
            if src_pool.page_tokens != dst_pool.page_tokens:
                raise ValueError(
                    f"opaque buffer ({src_buf.layer_id}, {src_buf.role}) cannot "
                    "realign across pools of "
                    f"{src_pool.page_tokens} and {dst_pool.page_tokens} tokens a page"
                )
            for dst_buf in dst_list:
                if not _owns_buffer_transfer(src_layout, dst_layout, src_buf, dst_buf):
                    continue
                dst_cells = _expand_points(dst_buf)
                if dst_cells is None:
                    raise ValueError(
                        f"buffer ({dst_buf.layer_id}, {dst_buf.role}) has malformed spans"
                    )
                if {(u, c) for u, c, _, _ in src_cells} != {(u, c) for u, c, _, _ in dst_cells}:
                    raise ValueError(
                        f"opaque buffer ({src_buf.layer_id}, {src_buf.role}) cell "
                        "layout differs between peers"
                    )
                s_lo = min(off for _, _, off, _ in src_cells)
                s_hi = max(off + elem for _, _, off, elem in src_cells)
                d_lo = min(off for _, _, off, _ in dst_cells)
                d_hi = max(off + elem for _, _, off, elem in dst_cells)
                if s_hi - s_lo != d_hi - d_lo:
                    raise ValueError(
                        f"opaque buffer ({src_buf.layer_id}, {src_buf.role}) byte "
                        "extent differs between peers"
                    )
                segs.append(CopySeg(0, s_lo, 0, d_lo, s_hi - s_lo))
            continue
        owned = False
        for dst_buf in dst_list:
            if not _owns_buffer_transfer(src_layout, dst_layout, src_buf, dst_buf):
                continue
            owned = True
            dst_cells = _expand_points(dst_buf)
            if dst_cells is None:
                raise ValueError(f"buffer ({dst_buf.layer_id}, {dst_buf.role}) has malformed spans")
            pc_d = dst_pool.page_tokens // dst_buf.tokens_per_pos
            for unit, cell, off, elem in dst_cells:
                for p in range(period_dst):
                    key = (dst_buf.layer_id, dst_buf.role, unit, p * pc_d + cell)
                    dst_map[key] = (p, off, elem)
        if not owned:
            continue
        pc_s = src_pool.page_tokens // src_buf.tokens_per_pos
        for unit, cell, off, elem in src_cells:
            for p in range(period_src):
                key = (src_buf.layer_id, src_buf.role, unit, p * pc_s + cell)
                src_map[key] = (p, off, elem)

    if not src_map or not dst_map:
        return (1, 1, segs) if segs else None

    # Intersect the global cell coordinates once per period, then within
    # each page pair merge adjacent runs that are contiguous on both ends:
    # sorted by byte offset, not logical order, so token-outer cells of one
    # token coalesce into one segment.
    by_page: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for key in set(src_map) & set(dst_map):
        s_page, s_off, elem = src_map[key]
        d_page, d_off, d_elem = dst_map[key]
        if elem != d_elem:
            raise ValueError(f"cell {key} element width differs: {elem} vs {d_elem}")
        by_page.setdefault((s_page, d_page), []).append((s_off, d_off, elem))
    merged: dict[tuple[int, int], list[CopySeg]] = {}
    for tag, elems in by_page.items():
        run = merged[tag] = []
        for s_off, d_off, elem in sorted(elems):
            if (
                run
                and run[-1].src_offset + run[-1].nbytes == s_off
                and run[-1].dst_offset + run[-1].nbytes == d_off
            ):
                run[-1] = CopySeg(
                    tag[0],
                    run[-1].src_offset,
                    tag[1],
                    run[-1].dst_offset,
                    run[-1].nbytes + elem,
                )
            else:
                run.append(CopySeg(tag[0], s_off, tag[1], d_off, elem))
    for tag in sorted(merged):
        segs.extend(merged[tag])
    if not segs:
        return None
    segs.sort(key=lambda seg: (seg.src_rel_page, seg.src_offset, seg.dst_rel_page, seg.dst_offset))
    return period_src, period_dst, segs


# -- the grids a buffer splits over -------------------------------------------------------------------

GRID_DIMENSIONS = ("tp", "cp")
"""Parallel dimensions a buffer may split over (``BufferInfo.split_dims``): the
tensor-parallel ranks of one attention data-parallel group, the context-parallel ranks."""


def _grid_of(
    mapping: Any, place: int | None, part: int | None, refusals: list
) -> "tuple[int, int, int, int] | None":
    """The grids the asked ``(place, part)`` names, as ``(tp_ranks, tp_place,
    cp_parts, cp_part)``: the tensor-parallel ranks of one attention
    data-parallel group (under attention DP each tensor rank is its own
    group, so they are one), this rank's -- or the asked -- place in it, and
    the same of the context-parallel parts. None -- with a refusal -- of an
    invalid size, rank, place or part."""

    def get(name: str, default: int) -> Any:
        return getattr(mapping, name, default) if mapping is not None else default

    adp = bool(get("enable_attention_dp", False))
    sizes = tp_size, cp_size = (get("tp_size", 1), get("cp_size", 1))
    ranks = tp_rank, cp_rank = (get("tp_rank", 0), get("cp_rank", 0))
    if (
        any(not isinstance(v, numbers.Integral) or isinstance(v, bool) for v in (*sizes, *ranks))
        or tp_size < 1
        or cp_size < 1
        or not 0 <= tp_rank < tp_size
        or not 0 <= cp_rank < cp_size
    ):
        _refuse(
            refusals,
            Refusal.SPEC_ERROR,
            f"the mapping states tp {tp_rank!r} of {tp_size!r}, cp {cp_rank!r} of {cp_size!r}",
        )
        return None
    tp_ranks = 1 if adp else int(tp_size)
    tp_place = tp_rank % tp_ranks if place is None else place
    cp_part = int(cp_rank) if part is None else part
    if type(tp_place) is not int or not 0 <= tp_place < tp_ranks:
        _refuse(
            refusals,
            Refusal.PLACE_OUT_OF_RANGE,
            f"place {place!r} lies outside the {tp_ranks} tensor-parallel places",
        )
        return None
    if type(cp_part) is not int or not 0 <= cp_part < int(cp_size):
        _refuse(
            refusals,
            Refusal.PART_OUT_OF_RANGE,
            f"part {part!r} lies outside the {cp_size} context-parallel parts",
        )
        return None
    return tp_ranks, tp_place, int(cp_size), cp_part


def _rank_in(
    dims: Sequence[str], tp_ranks: int, tp_place: int, cp_parts: int, cp_part: int
) -> tuple[int, int]:
    """``(size, rank)`` of this rank in the grid of the dimensions ``dims``,
    outer to inner; "tp" the tensor ranks of its attention data-parallel
    group, "cp" the context-parallel parts."""
    size, rank = 1, 0
    seen: set[str] = set()
    for dim in dims:
        if dim in seen:
            raise ValueError(f"duplicate grid dimension {dim!r}")
        seen.add(dim)
        if dim == "tp":
            n, r = tp_ranks, tp_place
        elif dim == "cp":
            n, r = cp_parts, cp_part
        else:
            raise ValueError(f"{dim!r} is no grid dimension; one of {GRID_DIMENSIONS}")
        size, rank = size * n, rank * n + r
    return size, rank


def mamba_effective_tp(mapping: Any) -> tuple[int, int]:
    """The (size, rank) grid a mapping's recurrent state shards over, as
    ``config_utils.mamba_effective_tp_size`` sizes it: tensor times context
    ranks under Helix, the context ranks alone under Helix with attention-DP
    on one tensor rank, one rank under attention-DP, else the tensor ranks
    of one attention data-parallel group."""

    def get(name: str, default: int) -> Any:
        return getattr(mapping, name, default) if mapping is not None else default

    tp_size, tp_rank = int(get("tp_size", 1)), int(get("tp_rank", 0))
    cp_size, cp_rank = int(get("cp_size", 1)), int(get("cp_rank", 0))
    adp = bool(get("enable_attention_dp", False))
    helix = get("has_cp_helix", None)
    has_helix = bool(helix()) if callable(helix) else bool(get("_has_cp_helix", False))
    if cp_size > 1 and has_helix:
        if not adp:
            return tp_size * cp_size, tp_rank * cp_size + cp_rank
        if tp_size == 1:
            return cp_size, cp_rank
    return (1, 0) if adp else (tp_size, tp_rank)


def state_split(manager: Any) -> tuple[str, ...]:
    """The parallel dimensions a manager's recurrent state splits over, as its
    pools are sized: tensor times context ranks under Helix, and under Helix
    with attention data parallelism on one tensor rank its context ranks;
    otherwise the tensor ranks of an attention data-parallel group, which
    TRT-LLM's mappings make one rank alone under attention data parallelism,
    so the state is then whole on every rank."""
    mapping = getattr(manager, "mapping", None)
    adp = bool(getattr(mapping, "enable_attention_dp", False))
    if getattr(manager, "_has_cp_helix", False):
        if not adp:
            return ("tp", "cp")
        if int(getattr(mapping, "tp_size", 1)) == 1:
            return ("cp",)
    return ("tp",)


# -- the facts a manager states of itself -----------------------------------------------------------


@dataclass(frozen=True)
class BufferInfo:
    """One buffer of one pool, as the manager states it of itself for its layout.

    ``internal_layer_id`` the layer's id inside the manager,
    ``global_layer_id`` its number in the whole deployment, ``model_layer``
    its number in the model; ``name`` the role's name (``role`` reads the
    same); ``offset``/``size`` its bytes in one slot; ``dtype`` the canonical
    element type; ``arrangement`` the order the attention backend declares;
    ``kv_heads_local``/``kv_heads_total`` the layer's KV heads on this rank
    and over all; ``split_dims`` the grid dimensions its units split over;
    ``is_state`` recurrent state rather than attention KV; ``is_sparse``
    host memory no view moves; ``window_size`` an attention window;
    ``tokens_per_block_override`` several sub-pages a block, which no view
    maps.
    """

    internal_layer_id: int
    global_layer_id: int
    model_layer: int
    name: str
    offset: int
    size: int
    dtype: str | None = None
    arrangement: Order | None = None
    kv_heads_local: int = 0
    kv_heads_total: int | None = None
    split_dims: tuple[str, ...] = ("tp",)
    is_state: bool = False
    is_sparse: bool = False
    window_size: int | None = None
    tokens_per_block_override: int | None = None

    @property
    def role(self) -> str:
        """The buffer's role's name."""
        return self.name


# -- the context a mapping's fn is handed -------------------------------------------------------------

_UNSET = object()
"""The marker of a ``buffer`` call that stated no dtype: the buffer's own is stated."""


@dataclass
class BufferContext:
    """The facts around one buffer its mapping's answer may rely on, and the
    conveniences for answering: a ``ByteSpan`` builder, a ``BufferLayout``
    builder that defaults the buffer's layer, name and element type, and
    ``refuse`` for a refusal with the buffer's own words.

    ``ranks``/``rank_index`` this rank's place in the buffer's ``split_dims``
    grid; ``cp_parts`` the context-parallel parts the pool lies over;
    ``attn_group`` the tensor-parallel ranks of one attention data-parallel
    group (the fan-in group a ``dup_factor`` counts copies over);
    ``refusals`` the refusals the layout collects; ``name``/``layer``/
    ``offset``/``dtype`` the buffer's own, the defaults an answer builds on.
    A span's ``byte_offset`` is absolute within the page slot: the builders
    here add ``offset`` themselves.
    """

    page_tokens: int
    ranks: int
    rank_index: int
    cp_parts: int
    attn_group: int
    refusals: list
    role: str = ""
    layer_id: int = 0
    offset: int = 0
    dtype: str | None = None
    # Set by a ring mapping: the number of cells of the ring this buffer lies
    # as, or None. The pool builder reads it to mark the pool a ring's.
    ring_slots: int | None = field(default=None, init=False, repr=False)

    def span(
        self,
        channel_start: int,
        pos_start: int,
        byte_offset: int,
        elem_bytes: int,
        count: int = 1,
        channel_step: int = 0,
        pos_step: int = 0,
        byte_stride: int = 0,
    ) -> ByteSpan:
        """One ``ByteSpan`` of a buffer's answer: ``count`` cells, the ``k``-th
        the logical ``(channel_start + k*channel_step, pos_start + k*pos_step)``
        at bytes ``[byte_offset + k*byte_stride, +elem_bytes)`` of the page
        slot."""
        return ByteSpan(
            channel_start,
            pos_start,
            byte_offset,
            elem_bytes,
            count,
            channel_step,
            pos_step,
            byte_stride,
        )

    def buffer(
        self,
        spans: Iterable[ByteSpan],
        *,
        role: str | None = None,
        layer_id: int | None = None,
        dtype: Any = _UNSET,
        shared: bool = True,
        tokens_per_pos: int = 1,
        ring_slots: int | None = None,
        opaque: bool = False,
        dup_factor: int = 1,
        pack_format: str | None = None,
    ) -> BufferLayout:
        """One ``BufferLayout`` of this buffer: its layer, name and element
        type default to the buffer's own (``dtype=None`` states none)."""
        resolved = self.dtype if dtype is _UNSET else dtype
        if resolved is not None:
            resolved = canonical_dtype(resolved)
        return BufferLayout(
            layer_id=self.layer_id if layer_id is None else layer_id,
            role=self.role if role is None else role,
            dtype=resolved,
            spans=tuple(spans),
            shared=shared,
            tokens_per_pos=tokens_per_pos,
            ring_slots=ring_slots,
            opaque=opaque,
            dup_factor=dup_factor,
            pack_format=pack_format,
        )

    def refuse(self, code: str, detail: str) -> None:
        """Refuse this buffer's layout, with its own words."""
        self.refusals.append(Refusal(code, detail))


# -- the span builders a mapping's fn answers with -----------------------------------------------------


def _tokens_per_pos_of(
    buf: BufferInfo, ctx: BufferContext, tokens_per_pos: int | None
) -> int | None:
    """The tokens one cell of the buffer stands for: the caller's where
    stated, else one page a cell of a recurrent state and one token a cell
    of attention KV; None -- with a refusal -- where it does not divide the
    page."""
    resolved = (
        tokens_per_pos if tokens_per_pos is not None else (ctx.page_tokens if buf.is_state else 1)
    )
    if (
        not isinstance(resolved, int)
        or isinstance(resolved, bool)
        or resolved <= 0
        or ctx.page_tokens % resolved
    ):
        ctx.refuse(
            Refusal.LAYOUT_ERROR,
            f"layer {buf.global_layer_id}: tokens_per_pos {resolved} of role {buf.name} does not "
            f"divide the page's {ctx.page_tokens} tokens",
        )
        return None
    return resolved


def _order_of(buf: BufferInfo, explicit: "Order | None", local: int, refusals: list):
    """The order a buffer's elements lie in: the caller's declared one, else
    the attention backend's declared arrangement; the two must agree --
    refused (``ORDER_CONFLICT``) rather than silently remapped. A rank
    holding one head or none has no order to decide."""
    backend = buf.arrangement
    if backend is not None and not isinstance(backend, Order):
        _refuse(
            refusals,
            Refusal.ORDER_CONFLICT,
            f"layer {buf.global_layer_id}: the backend's arrangement of role {buf.name} "
            f"is {type(backend).__name__}, not an Order",
        )
        return None
    if explicit is not None and backend is not None and local > 1 and explicit != backend:
        _refuse(
            refusals,
            Refusal.ORDER_CONFLICT,
            f"layer {buf.global_layer_id}: the backend arranges a page of {buf.name} "
            f"{backend.value}, the declared order is {explicit.value}",
        )
        return None
    return backend or explicit or HND


def _by_head_buffers(
    buf: BufferInfo,
    ctx: BufferContext,
    *,
    order: "Order | None" = None,
    tokens_per_pos: int | None = None,
    total_heads: int | None = None,
    head_bytes: int | None = None,
) -> "list[BufferLayout]":
    """The mapped buffer of one split by head over the ranks of its grid: a
    contiguous even run of the layer's heads, in the declared order, else
    the backend's arrangement, else HND. A buffer whose heads are unknown --
    or, of attention KV, whose total is -- is refused ``NOT_TOTAL``. When
    the ranks outnumber the heads, each head is replicated over a contiguous
    group of them and ``dup_factor`` counts the copies."""
    ct = _tokens_per_pos_of(buf, ctx, tokens_per_pos)
    if ct is None:
        return []
    page_cells = ctx.page_tokens // ct
    for label, value in (("head_bytes", head_bytes), ("total_heads", total_heads)):
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
        ):
            ctx.refuse(
                Refusal.LAYOUT_ERROR,
                f"layer {buf.global_layer_id}: {label} {value!r} is no positive count",
            )
            return []
    resolved_head_bytes, resolved_total = head_bytes, total_heads
    if resolved_head_bytes is None and not buf.is_state:
        kv_local = int(buf.kv_heads_local or 0)
        if kv_local > 0 and buf.size % kv_local == 0:
            resolved_head_bytes = buf.size // kv_local
            resolved_total = buf.kv_heads_total if resolved_total is None else resolved_total
    elif resolved_head_bytes is not None and not buf.is_state and resolved_total is None:
        ctx.refuse(
            Refusal.LAYOUT_ERROR,
            f"layer {buf.global_layer_id}: heads of {resolved_head_bytes} bytes are an "
            "attention buffer's own; state how many lie over all tensor ranks (total)",
        )
        return []
    resolvable = (
        resolved_head_bytes is not None
        and buf.size % resolved_head_bytes == 0
        and (resolved_total is not None or buf.is_state)
    )
    if not resolvable:
        if total_heads is not None:
            ctx.refuse(
                Refusal.LAYOUT_ERROR,
                f"layer {buf.global_layer_id}: a split of {total_heads} heads states heads a "
                f"buffer of {buf.size} bytes does not hold whole",
            )
        else:
            ctx.refuse(
                Refusal.NOT_TOTAL,
                f"layer {buf.model_layer} does not state its KV heads over all ranks"
                if buf.kv_heads_total is None
                else f"layer {buf.model_layer} has KV heads that the ranks do not divide "
                f"({buf.kv_heads_total} over {ctx.ranks})",
            )
        return []
    local = buf.size // resolved_head_bytes
    if local <= 0:
        ctx.refuse(
            Refusal.FORMAT_INVALID,
            f"buffer ({buf.internal_layer_id}, {buf.name}) of {buf.size} bytes is not "
            f"a whole number of heads of {resolved_head_bytes} bytes",
        )
        return []
    if resolved_total is None:
        resolved_total = local * ctx.ranks
    # The number of ranks holding identical copies of each unit: every rank
    # of a rank-larger-than-heads split duplicates heads; every rank holds
    # all of a one-head (latent) cache.
    dup = max(1, ctx.attn_group // resolved_total) if resolved_total else 1
    if resolved_total == 1:
        begin, count = 0, 1
    elif resolved_total % ctx.ranks == 0:
        begin, count = (
            ctx.rank_index * (resolved_total // ctx.ranks),
            resolved_total // ctx.ranks,
        )
    elif ctx.ranks % resolved_total == 0:
        # Fewer heads than ranks: each head replicated over a contiguous
        # group of ``dup`` ranks, one head a rank.
        dup = ctx.ranks // resolved_total
        begin, count = ctx.rank_index // dup, 1
    else:
        ctx.refuse(
            Refusal.NOT_TOTAL,
            f"layer {buf.model_layer} has KV heads that the ranks do not divide "
            f"({resolved_total} over {ctx.ranks})",
        )
        return []
    if local != count:
        ctx.refuse(
            Refusal.FORMAT_INVALID,
            f"layer {buf.global_layer_id}: buffer holds {local} heads, expected {count} "
            f"for {resolved_total} heads over {ctx.ranks} ranks",
        )
        return []
    final_order = _order_of(buf, order, local, ctx.refusals)
    if final_order is None:
        return []
    if final_order is HND:
        fits = local > 0 and buf.size % local == 0 and (buf.size // local) % page_cells == 0
        elem_bytes = buf.size // local // page_cells if fits else -1
        spans = tuple(
            ctx.span(
                begin + i,
                0,
                ctx.offset + i * page_cells * elem_bytes,
                elem_bytes,
                page_cells,
                0,
                1,
                elem_bytes,
            )
            for i in range(count)
        )
    else:
        fits = buf.size % page_cells == 0 and (buf.size // page_cells) % local == 0
        elem_bytes = buf.size // page_cells // local if fits else -1
        spans = tuple(
            ctx.span(
                begin + i,
                0,
                ctx.offset + i * elem_bytes,
                elem_bytes,
                page_cells,
                0,
                1,
                local * elem_bytes,
            )
            for i in range(count)
        )
    if not fits or elem_bytes <= 0:
        ctx.refuse(
            Refusal.FORMAT_INVALID,
            f"buffer ({buf.internal_layer_id}, {buf.name}) of {buf.size} bytes is not a whole "
            f"number of cells of {local} KV heads x {page_cells} cells",
        )
        return []
    return [ctx.buffer(spans, tokens_per_pos=ct, dup_factor=dup)]


def _sectioned_buffers(
    buf: BufferInfo,
    ctx: BufferContext,
    section_bytes: Sequence[int],
) -> "list[BufferLayout]":
    """The mapped buffers of one that is a concatenation of sections, one
    ``BufferLayout`` a section of this place's elements of it, named
    ``<role>:sec<i>``: as Mamba2's conv state ``[x | B | C]`` resharded
    between two tensor-parallel sizes does -- every element a unit, so any
    grid ratio meets byte-exact."""
    if (
        not section_bytes
        or any(
            not isinstance(share, int) or isinstance(share, bool) or share <= 0
            for share in section_bytes
        )
        or sum(section_bytes) != buf.size
    ):
        ctx.refuse(
            Refusal.FORMAT_INVALID,
            f"layer {buf.global_layer_id}: sections of {list(section_bytes)} bytes do not "
            f"cover its {buf.size} bytes",
        )
        return []
    bits = _DTYPE_BITS.get(buf.dtype or "")
    base = buf.offset
    out = []
    for index, share in enumerate(section_bytes):
        elem_bytes = (
            bits // 8 if bits is not None and bits % 8 == 0 and share % (bits // 8) == 0 else 1
        )
        units = share // elem_bytes
        out.append(
            ctx.buffer(
                (ctx.span(ctx.rank_index * units, 0, base, elem_bytes, units, 1, 0, elem_bytes),),
                role=f"{buf.name}:sec{index}",
                tokens_per_pos=ctx.page_tokens,
                dup_factor=max(1, ctx.attn_group // ctx.ranks),
            )
        )
        base += share
    return out


def _replicated_buffers(
    buf: BufferInfo,
    ctx: BufferContext,
    *,
    tokens_per_pos: int | None = None,
) -> "list[BufferLayout]":
    """The mapped buffer of one every rank holds whole and alike: one unit's
    cells in page order where the cells divide it, one whole opaque cell
    where they do not."""
    ct = _tokens_per_pos_of(buf, ctx, tokens_per_pos)
    if ct is None:
        return []
    if buf.size <= 0:
        ctx.refuse(
            Refusal.FORMAT_INVALID,
            f"buffer ({buf.internal_layer_id}, {buf.name}) states {buf.size} bytes",
        )
        return []
    page_cells = ctx.page_tokens // ct
    if buf.size % page_cells == 0:
        elem_bytes = buf.size // page_cells
        return [
            ctx.buffer(
                (ctx.span(0, 0, ctx.offset, elem_bytes, page_cells, 0, 1, elem_bytes),),
                tokens_per_pos=ct,
                dup_factor=max(1, ctx.attn_group),
            )
        ]
    return [
        ctx.buffer(
            (ctx.span(0, 0, ctx.offset, buf.size, 1, 0, 0, 0),),
            tokens_per_pos=ctx.page_tokens,
            opaque=True,
            dup_factor=max(1, ctx.attn_group),
        )
    ]


def _ring_buffers(buf: BufferInfo, ctx: BufferContext, slots: int) -> "list[BufferLayout]":
    """The mapped buffer of one kept as a ring of ``slots`` cells, one unit:
    of the page's tokens, position ``p`` lies in slot ``p % slots``, as FP4
    MLA's high-precision tail keeps the last so many."""
    if not isinstance(slots, int) or isinstance(slots, bool) or slots <= 0:
        ctx.refuse(
            Refusal.FORMAT_INVALID,
            f"layer {buf.global_layer_id}: a ring of {slots!r} cells is no positive count",
        )
        return []
    ctx.ring_slots = int(slots)
    if ctx.cp_parts != 1:
        ctx.refuse(
            Refusal.RING_CONFLICT,
            f"layer {buf.global_layer_id} keeps a ring of cells under context parallelism",
        )
        return []
    if buf.window_size is not None and buf.window_size != int(slots):
        ctx.refuse(Refusal.LAYOUT_ERROR, f"layer {buf.global_layer_id} has an attention window")
        return []
    if buf.size % int(slots):
        ctx.refuse(
            Refusal.FORMAT_INVALID,
            f"buffer ({buf.internal_layer_id}, {buf.name}) of {buf.size} bytes is not a whole "
            f"number of the {slots} cells of its ring",
        )
        return []
    elem = buf.size // int(slots)
    return [
        ctx.buffer(
            (ctx.span(0, 0, ctx.offset, elem, int(slots), 0, 1, elem),),
            tokens_per_pos=1,
            ring_slots=int(slots),
            dup_factor=max(1, ctx.attn_group),
        )
    ]


def _opaque_buffers(
    buf: BufferInfo, ctx: BufferContext, *, tokens_per_pos: int | None = None
) -> "list[BufferLayout]":
    """The one opaque mapped buffer of one that is this rank's own share and
    never moves -- an untransferred or derived role's -- covering the
    slot's bytes."""
    if buf.size <= 0:
        ctx.refuse(
            Refusal.FORMAT_INVALID,
            f"buffer ({buf.internal_layer_id}, {buf.name}) states {buf.size} bytes",
        )
        return []
    ct = tokens_per_pos if tokens_per_pos is not None else ctx.page_tokens
    return [
        ctx.buffer(
            (ctx.span(0, 0, ctx.offset, buf.size, 1, 0, 0, 0),),
            shared=False,
            tokens_per_pos=ct,
            opaque=True,
        )
    ]


# -- the base manager's answer ------------------------------------------------------------------------

_HEAD_SPLIT_ROLES = frozenset({"key", "value", "key_block_scale", "value_block_scale"})
"""The roles the base manager splits by head: K/V and their block scales."""


def default_map_buffer(
    buf: BufferInfo,
    ctx: BufferContext,
    *,
    head_split_roles: frozenset = _HEAD_SPLIT_ROLES,
    latent: bool = False,
) -> list:
    """How the base manager lays one buffer out where none declared a
    mapping: ``index_key`` every rank holds whole and alike, a head-split
    role -- K/V and their block scales -- splits by head (a latent cache's
    one head held whole by every rank); every other role is refused."""
    if buf.name == "index_key":
        return _replicated_buffers(buf, ctx)
    if buf.name in head_split_roles:
        return _by_head_buffers(buf, ctx, total_heads=1 if latent else None)
    ctx.refuse(
        Refusal.LAYOUT_ERROR,
        f"layer {buf.global_layer_id}: role {buf.name} moves and map_buffer does not lay it out",
    )
    return []


# -- the transfer mapping a buffer declares at registration ---------------------------------------------


@dataclass(frozen=True)
class BufferMapping:
    """One buffer's transfer mapping, declared at ``BufferConfig(...,
    mapping=...)``.

    ``fn`` is the ``(buf, ctx)`` answer that lays the buffer's bytes out as
    ``BufferLayout``s -- one factory's builder or any custom function;
    ``derived`` a role a receiver rebuilds rather than receives;
    ``local_only`` local scratch or replay state that never moves;
    ``request_rebuilt`` a role the receiver rebuilds per request, refused
    fail-closed; ``pack_format`` the packed representation a non-state buffer's
    bytes hold (pages with their own scales, fixed records): buffers name
    theirs so element-identical but differently packed pairs never match;
    ``is_state`` recurrent state rather than attention KV (an
    ``SsmLayerConfig`` stamps it on every mapping its buffers declare);
    ``split_dims`` the grid dimensions the buffer's units split over;
    ``dtype`` the buffer's canonical element type where it is not the
    cache's own.
    """

    fn: Callable
    derived: bool = False
    local_only: bool = False
    request_rebuilt: bool = False
    pack_format: str | None = None
    is_state: bool = False
    split_dims: tuple[str, ...] | None = None
    dtype: str | None = None
    # The layout the built-in factories declare for readers that cannot run
    # ``fn`` (the KV-sharing layout builder): ``"indexed"``, ``"nhd"``,
    # ``"replicated"`` or ``"sectioned"``; ``None`` for a custom ``fn`` and the
    # local-only/derived answers, which no peer transfers.
    declared_kind: str | None = None
    declared_section_bytes: tuple[int, ...] | None = None
    declared_bytes_per_head: int | None = None


def _as_buffer_mapping(mapping: Any) -> BufferMapping:
    """``mapping`` as a ``BufferMapping``: itself, a bare ``fn(buf, ctx)``
    wrapped as one, else a ``TypeError``."""
    if isinstance(mapping, BufferMapping):
        return mapping
    if callable(mapping):
        return BufferMapping(fn=mapping)
    raise TypeError(
        f"a BufferConfig mapping is a BufferMapping or a fn(buf, ctx), not {type(mapping).__name__}"
    )


def _mapping_kwargs(*, dtype: Any = None, split_dims: Sequence[str] | None = None, **flags) -> dict:
    """The ``BufferMapping`` fields a factory's ``dtype``/``split_dims``
    kwargs state, normalized; ``flags`` pass through as they are."""
    if split_dims is not None:
        seen: set[str] = set()
        for dim in split_dims:
            if dim not in GRID_DIMENSIONS:
                raise ValueError(f"{dim!r} is no grid dimension; one of {GRID_DIMENSIONS}")
            if dim in seen:
                raise ValueError(f"duplicate grid dimension {dim!r}")
            seen.add(dim)
    return {
        **flags,
        "dtype": canonical_dtype(dtype) if dtype is not None else None,
        "split_dims": tuple(split_dims) if split_dims is not None else None,
    }


def by_head(
    *,
    order: "Order | None" = None,
    tokens_per_pos: int | None = None,
    total_heads: int | None = None,
    head_bytes: int | None = None,
    dtype: Any = None,
    pack_format: str | None = None,
    split_dims: Sequence[str] | None = None,
) -> BufferMapping:
    """The buffer splits by head over the ranks (``_by_head_buffers``);
    ``pack_format`` names a packed layout its bytes hold."""
    return BufferMapping(
        fn=lambda buf, ctx: _by_head_buffers(
            buf,
            ctx,
            order=order,
            tokens_per_pos=tokens_per_pos,
            total_heads=total_heads,
            head_bytes=head_bytes,
        ),
        **_mapping_kwargs(dtype=dtype, pack_format=pack_format, split_dims=split_dims),
        declared_kind="nhd" if order is NHD or order == "nhd" else "indexed",
        declared_bytes_per_head=None if head_bytes is None else int(head_bytes),
    )


def sectioned(
    section_bytes: Sequence[int],
    *,
    dtype: Any = None,
    split_dims: Sequence[str] | None = None,
) -> BufferMapping:
    """The buffer is a concatenation of sections of these bytes
    (``_sectioned_buffers``)."""
    sections = tuple(int(size) for size in section_bytes)
    return BufferMapping(
        fn=lambda buf, ctx: _sectioned_buffers(buf, ctx, sections),
        **_mapping_kwargs(dtype=dtype, split_dims=split_dims),
        declared_kind="sectioned",
        declared_section_bytes=sections,
    )


def replicated(
    *,
    tokens_per_pos: int | None = None,
    request_rebuilt: bool = False,
    dtype: Any = None,
    pack_format: str | None = None,
    split_dims: Sequence[str] | None = None,
) -> BufferMapping:
    """Every rank holds the buffer whole and alike (``_replicated_buffers``);
    ``pack_format`` names a packed layout its bytes hold."""
    return BufferMapping(
        fn=lambda buf, ctx: _replicated_buffers(buf, ctx, tokens_per_pos=tokens_per_pos),
        request_rebuilt=request_rebuilt,
        **_mapping_kwargs(dtype=dtype, pack_format=pack_format, split_dims=split_dims),
        declared_kind="replicated",
    )


def ring(
    slots: int,
    *,
    dtype: Any = None,
    split_dims: Sequence[str] | None = None,
) -> BufferMapping:
    """The buffer is a ring of ``slots`` cells (``_ring_buffers``); ``dtype``
    names the element type its cells state."""
    return BufferMapping(
        fn=lambda buf, ctx: _ring_buffers(buf, ctx, slots),
        **_mapping_kwargs(dtype=dtype, split_dims=split_dims),
        declared_kind="replicated",
    )


def local_only(*, tokens_per_pos: int | None = None) -> BufferMapping:
    """The buffer is local scratch or replay state: each rank's own share,
    never moved."""
    return BufferMapping(
        fn=lambda buf, ctx: _opaque_buffers(buf, ctx, tokens_per_pos=tokens_per_pos),
        local_only=True,
    )


def derived(*, tokens_per_pos: int | None = None) -> BufferMapping:
    """The buffer's role is rebuilt locally by a receiver: each rank's own
    share."""
    return BufferMapping(
        fn=lambda buf, ctx: _opaque_buffers(buf, ctx, tokens_per_pos=tokens_per_pos),
        derived=True,
    )


# -- collecting the declared mappings under one config build --------------------------------------------

_ACTIVE_MAPPINGS: ContextVar["dict[tuple[int, str], BufferMapping] | None"] = ContextVar(
    "_ACTIVE_MAPPINGS", default=None
)
"""The ``(internal layer id, role) -> BufferMapping`` dict of the config build in progress,
or None outside ``collect_buffer_mappings``."""


@contextmanager
def collect_buffer_mappings():
    """Collect every ``mapping=`` a ``BufferConfig``/``RegionBuffer`` built
    inside this context declares, keyed ``(internal layer id, role)``.
    Contexts nest: each collects only what its own build declares."""
    active: dict[tuple[int, str], BufferMapping] = {}
    token = _ACTIVE_MAPPINGS.set(active)
    try:
        yield active
    finally:
        _ACTIVE_MAPPINGS.reset(token)


def renumber_buffer_mappings(retained_layer_ids: Sequence[int]) -> None:
    """Compact the collected mappings onto the retained layers' new ids, as
    ``RegionLayout.renumbered`` does for its owners: ``retained_layer_ids``
    lists the old internal id at each new id, and a mapping of a removed
    layer is dropped."""
    active = _ACTIVE_MAPPINGS.get()
    if active is None:
        return
    renumber = {int(old): new for new, old in enumerate(retained_layer_ids)}
    remapped = {
        (renumber[layer_id], role): mapping
        for (layer_id, role), mapping in active.items()
        if layer_id in renumber
    }
    active.clear()
    active.update(remapped)


class _MappedBufferConfig:
    """A ``BufferConfig`` created with a ``mapping``: the native config it
    wraps, which every attribute reads through to, and the mapping it
    declared."""

    __slots__ = ("_cpp_config", "mapping")

    def __init__(self, cpp_config: Any, mapping: BufferMapping) -> None:
        self._cpp_config = cpp_config
        self.mapping = mapping

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cpp_config, name)

    def __repr__(self) -> str:
        return repr(self._cpp_config)


def _record_buffer_mapping(mapping: BufferMapping, layer_id: Any, role: Any) -> None:
    """Record ``mapping`` under ``(internal layer id, role)`` in the active
    collection, if a config build is collecting."""
    active = _ACTIVE_MAPPINGS.get()
    if active is not None:
        active[(int(layer_id), str(role))] = mapping


def _cpp_config_class(name: str) -> type:
    """The native ``runtime.kv_cache_manager_v2`` config ``name``, imported
    lazily so this module loads nothing of ``tensorrt_llm`` at top level."""
    return getattr(importlib.import_module("tensorrt_llm.runtime.kv_cache_manager_v2"), name)


def _cpp_wrapper(name: str, build: Callable, *, mapped_ok: bool = False) -> type:
    """A stand-in class for the native config ``name``: calling it delegates
    to ``build(native_cls, *args, **kwargs)``, and ``isinstance`` against it
    answers of the native class (of a ``_MappedBufferConfig`` too where
    ``mapped_ok``)."""

    class Meta(type):
        def __instancecheck__(cls, instance: Any) -> bool:
            return isinstance(instance, _cpp_config_class(name)) or (
                mapped_ok and isinstance(instance, _MappedBufferConfig)
            )

        def __call__(cls, *args: Any, **kwargs: Any) -> Any:
            return build(_cpp_config_class(name), *args, **kwargs)

    return Meta(
        name,
        (),
        {
            "__doc__": f"The ``runtime.kv_cache_manager_v2`` ``{name}`` config, "
            "as a transparent stand-in that may carry a mapping."
        },
    )


def _build_buffer_config(cpp_cls: type, *args: Any, **kwargs: Any) -> Any:
    mapping = kwargs.pop("mapping", None)
    cfg = cpp_cls(*args, **kwargs)
    return cfg if mapping is None else _MappedBufferConfig(cfg, _as_buffer_mapping(mapping))


def _layer_config_args(args: tuple, kwargs: dict) -> tuple[Any, list, tuple, dict]:
    """The ``(layer_id, buffers, args, kwargs)`` of a layer config call, its
    ``buffers`` replaced by a list the caller may unwrap ``_MappedBufferConfig``s
    in -- positional or by keyword either way."""
    layer_id = kwargs["layer_id"] if "layer_id" in kwargs else args[0]
    if "buffers" in kwargs:
        kwargs = dict(kwargs)
        buffers = list(kwargs["buffers"])
        kwargs["buffers"] = buffers
    else:
        buffers = list(args[1])
        args = (args[0], buffers, *args[2:])
    return layer_id, buffers, args, kwargs


def _layer_config_builder(*, is_state: bool = False) -> Callable:
    """The build a layer config wrapper runs: unwrap each ``_MappedBufferConfig``
    in ``buffers`` back to its native config and record its mapping in the
    active collection -- stamped ``is_state`` for a recurrent-state layer
    config. A buffer registered without one records nothing, so a layer
    config rebuilt over an already-mapped buffer keeps the mapping it
    declared."""

    def build(cpp_cls: type, *args: Any, **kwargs: Any) -> Any:
        layer_id, buffers, args, kwargs = _layer_config_args(args, kwargs)
        for index, buffer in enumerate(buffers):
            if isinstance(buffer, _MappedBufferConfig):
                mapping = buffer.mapping
                if is_state and not mapping.is_state:
                    mapping = dataclasses.replace(mapping, is_state=True)
                _record_buffer_mapping(mapping, layer_id, buffer.role)
                buffers[index] = buffer._cpp_config
        return cpp_cls(*args, **kwargs)

    return build


def _build_region_buffer(cpp_cls: type, *args: Any, **kwargs: Any) -> Any:
    """Build a native ``RegionBuffer``, unwrapping and recording a
    ``_MappedBufferConfig``'s mapping as a layer config does."""
    layer_id = kwargs["layer_id"] if "layer_id" in kwargs else args[0]
    buffer = kwargs["buffer"] if "buffer" in kwargs else (args[1] if len(args) > 1 else None)
    if isinstance(buffer, _MappedBufferConfig):
        _record_buffer_mapping(buffer.mapping, layer_id, buffer.role)
        if "buffer" in kwargs:
            kwargs = dict(kwargs, buffer=buffer._cpp_config)
        else:
            args = (args[0], buffer._cpp_config, *args[2:])
    return cpp_cls(*args, **kwargs)


BufferConfig = _cpp_wrapper("BufferConfig", _build_buffer_config, mapped_ok=True)
AttentionLayerConfig = _cpp_wrapper("AttentionLayerConfig", _layer_config_builder())
SsmLayerConfig = _cpp_wrapper("SsmLayerConfig", _layer_config_builder(is_state=True))
RegionBuffer = _cpp_wrapper("RegionBuffer", _build_region_buffer)


# -- the manager's own helpers (compact, from the retired page_table.py) ---------------------------------


def kv_dtype_name(manager: Any) -> str | None:
    """The element type of a manager's KV data by name, such as ``"BF16"``;
    None if it has none."""
    dtype = getattr(manager, "dtype", None)
    return None if dtype is None else str(getattr(dtype, "name", dtype))


def virtual_layers(
    attn_to_layer_id: Mapping[tuple[int, Any], int] | None,
) -> tuple[dict[int, tuple[int, int]], int] | None:
    """(internal id -> (model layer, attention type), type count) of a manager
    keeping several caches per model layer, from its (model layer, attention
    type) -> internal id map; None for an empty map. An internal id shared
    by several attention types of one model layer takes the first. A cache
    several model layers share enters the map only under the model layer
    that owns it, so its name does not depend on which layers a stage
    holds. Every member of the attention-type enum counts, so stages
    holding different attention types agree."""
    if not attn_to_layer_id:
        return None
    types_of: dict[int, tuple[int, int]] = {}
    for (model_layer, attn_type), layer in attn_to_layer_id.items():
        types_of.setdefault(int(layer), (int(model_layer), int(attn_type.value)))
    kinds = type(next(iter(attn_to_layer_id))[1])
    return types_of, max(int(member.value) for member in kinds) + 1


def layer_groups(manager: Any) -> list[list[int]]:
    """Internal layer ids per runtime layer group, in layer-group order, each
    once in the order of the group's buffers; a layer whose buffers the
    reuse policies split is in each of its groups."""
    return [
        list(dict.fromkeys(int(buffer.layer_id) for buffer in group))
        for group in manager.impl.buffer_grouping
    ]


def _layer_ids(manager: Any, internal: list[int]) -> dict[int, tuple[int, int]]:
    """Internal layer id -> (global layer id, model layer), the same under
    any pipeline split: the model layer itself, or ``model_layer *
    num_types + type`` for a manager keeping several caches per model layer
    (``virtual_layers``)."""
    pp_layers = list(manager.pp_layers)
    virtual = virtual_layers(getattr(manager, "_layer_attn_to_layer_id", None))
    if virtual is None:
        unnamed = [lid for lid in internal if not 0 <= lid < len(pp_layers)]
        if unnamed:
            raise ValueError(
                f"internal layers {unnamed} are no local layers, and the manager names no model "
                "layer for them (_layer_attn_to_layer_id, kv_layer_names)"
            )
        # Internal layer i is the stage's i-th model layer, as layer_offsets numbers it.
        offsets = getattr(manager, "layer_offsets", None)
        if offsets is not None:
            renumbered = [lid for lid in internal if offsets.get(int(pp_layers[lid])) != lid]
            if renumbered:
                raise ValueError(
                    f"internal layers {renumbered} are not the local index layer_offsets gives "
                    "their model layers; a manager numbering its layers otherwise names them "
                    "(_layer_attn_to_layer_id, kv_layer_names)"
                )
        return {lid: (int(pp_layers[lid]),) * 2 for lid in internal}
    types_of, num_types = virtual
    unnamed = [lid for lid in internal if lid not in types_of]
    if unnamed:
        raise ValueError(
            f"internal layers {unnamed} have no (model layer, type) in _layer_attn_to_layer_id"
        )
    return {
        lid: (types_of[lid][0] * num_types + types_of[lid][1], types_of[lid][0]) for lid in internal
    }


def layer_ids_of(manager: Any) -> dict[int, tuple[int, int]]:
    """Internal layer id -> (global layer id, model layer) of each layer of
    ``manager``'s layer groups, as ``kv_layer_names`` states them or, a
    manager that declares none, its model layers."""
    names = getattr(manager, "kv_layer_names", None)
    if callable(names):
        return {int(k): (int(g), int(m)) for k, (g, m) in names().items()}
    internal = sorted({lid for group in layer_groups(manager) for lid in group})
    return _layer_ids(manager, internal)


def explicit_layer_specs(manager: Any) -> dict[int, Any]:
    """Model layer -> the storage ``manager`` was given for it
    (``KVCacheLayerSpec``: its KV heads on this rank and the roles it
    stores): every layer's of a manager built from ``layer_specs``, else
    those of the drafter's layers a hybrid manager appends after its own
    (``_appended_draft_layer_specs``); none of a manager laying out its
    layers itself."""
    specs = getattr(manager, "layer_specs", None)
    if specs is None:
        specs = (getattr(manager, "_appended_draft_layer_specs", None) or {}).values()
    return {int(spec.global_layer_id): spec for spec in specs}


def _explicit_layer_specs_of(manager: Any) -> dict[int, Any]:
    """The layer specs the manager was handed: its ``_kv_layout_explicit_layer_specs``
    where it still declares one, else ``explicit_layer_specs`` read off it."""
    declared = getattr(manager, "_kv_layout_explicit_layer_specs", None)
    if callable(declared):
        return dict(declared())
    return explicit_layer_specs(manager)


def _read_windows_of(manager: Any) -> dict[int, int]:
    """Global layer id -> how many tokens of the prompt the layer's attention
    reads: the manager's ``_declared_read_windows`` where it still declares
    one, else its ``_attention_module_windows`` as the engine walked them."""
    declared = getattr(manager, "_declared_read_windows", None)
    if callable(declared):
        return dict(declared() or {})
    windows = getattr(manager, "_attention_module_windows", None)
    return dict(windows) if windows else {}


def _can_rebuild_derived(manager: Any) -> bool:
    """Whether the manager rebuilds the cache state a generation worker derives
    from imported KV: its ``_can_rebuild_derived`` or ``can_rebuild_derived``
    where it declares one, else whether ``rebuild_disagg_imported_cache`` is
    more than the no-op a ``KVCacheManagerV2`` base may declare."""
    declared = getattr(manager, "_can_rebuild_derived", None)
    if callable(declared):
        return bool(declared())
    if hasattr(manager, "can_rebuild_derived"):
        return bool(getattr(manager, "can_rebuild_derived"))
    rebuild = getattr(manager, "rebuild_disagg_imported_cache", None)
    if not callable(rebuild):
        return False
    base_cls = next(
        (cls for cls in type(manager).__mro__ if cls.__name__ == "KVCacheManagerV2"),
        None,
    )
    base = getattr(base_cls, "rebuild_disagg_imported_cache", None) if base_cls else None
    return base is None or getattr(rebuild, "__func__", rebuild) is not base


def _kv_heads_of(
    manager: Any, model_layer: int, explicit: dict[int, Any], tp_ranks: int
) -> tuple[int, int | None] | None:
    """(KV heads on this rank, KV heads over all tensor ranks or None if
    unknown) of a model layer: the manager's ``_page_table_kv_heads`` where it
    still declares one, else the same read off ``pp_layers``,
    ``num_kv_heads_per_layer``, ``layer_specs``, ``kv_factor`` and
    ``num_kv_heads``; None of a manager stating neither, where a buffer's own
    head counts answer.

    A layer whose storage the manager was given (``explicit``) has heads of
    its own: their total is the rank's where the ``tp_ranks`` ranks of an
    attention group do not split heads (one, as under attention data
    parallelism), else the model's (``num_kv_heads``) where the layer stores
    what the manager's own layers store (``kv_factor``), one for a K-only
    layer of one head -- a latent every rank holds whole -- and unknown for
    any other, such as a drafter's K and V beside a K-only target's latent.
    """
    declared = getattr(manager, "_page_table_kv_heads", None)
    if callable(declared):
        return declared(model_layer, explicit, tp_ranks)
    if (
        getattr(manager, "pp_layers", None) is None
        or getattr(manager, "num_kv_heads_per_layer", None) is None
    ):
        return None
    pp_layers = [int(layer) for layer in manager.pp_layers]
    per_layer = list(manager.num_kv_heads_per_layer or ())
    index = pp_layers.index(model_layer) if model_layer in pp_layers else len(per_layer)
    per_rank = int(per_layer[index] or 0) if index < len(per_layer) else 0
    own = explicit.get(model_layer)
    if own is not None and per_rank > 0:
        if tp_ranks == 1:
            return per_rank, per_rank
        # Storage the manager was handed states heads on this rank only, so the model's
        # ``num_kv_heads`` is no total for it; nor is it for a layer whose factor is not
        # the manager's -- one, only where a one-head K-only latent is every rank's.
        if getattr(manager, "layer_specs", None) is not None or int(own.kv_factor) != int(
            getattr(manager, "kv_factor", 2)
        ):
            return per_rank, 1 if int(own.kv_factor) == 1 and per_rank == 1 else None
    total = getattr(manager, "num_kv_heads", None)
    if isinstance(total, int):
        return per_rank, int(total)
    if total is None or model_layer >= len(total) or total[model_layer] is None:
        return per_rank, None
    return per_rank, int(total[model_layer])


# -- reading the manager once, into a KVLayout ------------------------------------------------------------


def _check_gates(
    manager: Any,
    cp_size: int,
    request_rebuilt: frozenset,
    derived_roles: frozenset,
    errors: list,
) -> list[Refusal]:
    """The facts that refuse the whole layout, before a buffer is looked at --
    read off the manager itself, an attribute it does not state counted as
    the gate's quiet default."""
    refusals = list(errors)
    if bool(getattr(manager, "is_draft", False)):
        _refuse(refusals, Refusal.DRAFT_MANAGER, "it is a draft model's manager")
    beam = getattr(manager, "max_beam_width", 1)
    if beam != 1:
        _refuse(refusals, Refusal.BEAM_WIDTH, f"beam width {beam}")
    if bool(getattr(manager, "kv_compression_manages_history", False)):
        _refuse(refusals, Refusal.KV_COMPRESSION, "KV compression")
    if getattr(manager, "mixed_precision_low_dtype", None) is not None:
        _refuse(refusals, Refusal.MIXED_PRECISION, "mixed-precision KV")
    locality = getattr(manager, "num_locality_domains", 1)
    domains = int(locality) if isinstance(locality, int) else 1
    if domains != 1:
        _refuse(refusals, Refusal.LOCALITY_DOMAINS, f"{domains} locality domains")
    helix = getattr(getattr(manager, "mapping", None), "has_cp_helix", None)
    has_helix = (
        bool(helix())
        if callable(helix)
        else bool(getattr(manager, "has_cp_helix", getattr(manager, "_has_cp_helix", False)))
    )
    if cp_size != 1 and not has_helix:
        _refuse(refusals, Refusal.UNSUPPORTED_CP, "context parallelism other than Helix")
    if bool(getattr(manager, "has_unmanaged_kv_state", False)):
        _refuse(refusals, Refusal.UNMANAGED_STATE, "KV state the layout does not name")
    can_rebuild = _can_rebuild_derived(manager)
    if derived_roles and not can_rebuild:
        _refuse(
            refusals,
            Refusal.DERIVED_NOT_REBUILT,
            "roles that are derived and that the manager does not rebuild: "
            f"{sorted(derived_roles)}",
        )
    if request_rebuilt:
        _refuse(
            refusals,
            Refusal.UNTRANSFERRED_NOT_SUPPORTED,
            f"roles rebuilt per request: {sorted(request_rebuilt)}",
        )
    return refusals


def _is_device_medium(medium: Any) -> bool:
    """Whether a pool's storage medium is the device memory -- duck-typed by
    the tier enum's name (``CacheTier.GPU_MEM``) or value, the enum itself
    never imported."""
    if getattr(medium, "name", None) == "GPU_MEM":
        return True
    try:
        return int(medium) == 0
    except (TypeError, ValueError):
        return str(medium) == "GPU_MEM"


def _buffer_info_of(
    manager: Any,
    impl: Any,
    names: "dict | None",
    configs: dict,
    explicit: dict,
    tp_ranks: int,
    buffer: Any,
    offset: int,
    size: int,
    mapping: "BufferMapping | None",
    errors: list,
) -> BufferInfo:
    """The info of one pool buffer, every fact read off the manager or the
    ``mapping`` the buffer declared; what cannot be read is a refusal
    appended to ``errors`` rather than a guess. ``names`` None means the
    manager names no layers: each is named by its own internal id."""
    lid, role = int(buffer.layer_id), str(buffer.role)
    named = (
        (getattr(buffer, "global_layer_id", lid), getattr(buffer, "model_layer", lid))
        if names is None
        else names.get(lid)
    )
    if named is None:
        _refuse(
            errors,
            Refusal.SPEC_ERROR,
            f"buffer ({lid}, {role}) of a layer the manager names no layer",
        )
        named = (lid, lid)
    global_layer, model_layer = int(named[0]), int(named[1])
    layer_config = configs.get(lid)
    state = (
        bool(getattr(mapping, "is_state", False))
        or type(layer_config).__name__.lstrip("_") == "SsmLayerConfig"
        or bool(getattr(buffer, "is_state", False))
    )
    try:
        kv_heads = _kv_heads_of(manager, model_layer, explicit, tp_ranks)
    except Exception as error:  # noqa: BLE001 -- reported in the layout's refusals
        _refuse(errors, Refusal.SPEC_ERROR, f"KV heads of layer {lid}: {error}")
        kv_heads = (0, None)
    if kv_heads is None:
        kv_heads = (
            getattr(buffer, "kv_heads_local", 0) or 0,
            getattr(buffer, "kv_heads_total", None),
        )
    arrangement_fn = getattr(manager, "paged_kv_arrangement", None)
    if callable(arrangement_fn):
        try:
            arrangement = arrangement_fn(role)
        except Exception as error:  # noqa: BLE001
            _refuse(errors, Refusal.ORDER_CONFLICT, f"paged_kv_arrangement({role!r}): {error}")
            arrangement = None
    else:
        arrangement = getattr(buffer, "arrangement", None)
    # The element type: the mapping's own, else the explicit layer spec's,
    # else the buffer's or the cache's own; an unreadable one fails the
    # layout, never a guess.
    raw_dtype = None
    if mapping is not None and mapping.dtype is not None:
        raw_dtype = mapping.dtype
    elif model_layer in explicit:
        raw_dtype = getattr(explicit[model_layer], "dtype", None)
    if raw_dtype is None:
        raw_dtype = getattr(buffer, "dtype", None)
        if raw_dtype is None:
            raw_dtype = getattr(manager, "dtype", None)
    try:
        dtype = canonical_dtype(raw_dtype)
    except Exception as error:  # noqa: BLE001 -- an unreadable dtype fails the layout
        _refuse(errors, Refusal.DTYPE_ERROR, f"buffer dtype of ({lid}, {role}): {error}")
        dtype = None
    window = getattr(layer_config, "window_size", None)
    if window is None:
        window = getattr(buffer, "window_size", None)
    sparse_fn = getattr(impl, "is_sparse", None)
    buffer_cfg = next(
        (
            cfg
            for cfg in getattr(layer_config, "buffers", ()) or ()
            if str(getattr(cfg, "role", None)) == role
        ),
        None,
    )
    override = getattr(buffer_cfg, "tokens_per_block_override", None)
    if override is None:
        # A minimal manager's pool buffer may carry the override itself.
        override = getattr(buffer, "tokens_per_block_override", None)
    if mapping is not None and mapping.split_dims is not None:
        split = tuple(mapping.split_dims)
    else:
        split = tuple(getattr(buffer, "split_dims", ("tp",)))
    return BufferInfo(
        internal_layer_id=lid,
        global_layer_id=global_layer,
        model_layer=model_layer,
        name=role,
        offset=int(offset if getattr(buffer, "offset", None) is None else buffer.offset),
        size=int(getattr(buffer, "size", None) or size),
        dtype=dtype,
        arrangement=arrangement,
        kv_heads_local=int(kv_heads[0]),
        kv_heads_total=None if kv_heads[1] is None else int(kv_heads[1]),
        split_dims=split,
        is_state=state,
        is_sparse=(
            bool(sparse_fn(lid, buffer.role))
            if callable(sparse_fn)
            else bool(getattr(buffer, "is_sparse", False))
        ),
        window_size=None if window is None else int(window),
        tokens_per_block_override=override,
    )


def _emit_pool_buffers(
    pool_infos: tuple,
    grid: tuple[int, int, int, int],
    page_tokens: int,
    read_windows: Mapping[int, int],
    retention_margins: bool,
    map_buffer_fn: Callable,
    refusals: list,
) -> tuple[tuple[BufferLayout, ...], set[int]]:
    """Every buffer of one pool's view mapped once: ``(emitted, ring_marks)``."""
    emitted: list[BufferLayout] = []
    ring_marks: set[int] = set()
    for buf in pool_infos:
        if buf.is_sparse:
            _refuse(
                refusals,
                Refusal.SPARSE_BUFFER,
                f"layer {buf.global_layer_id} keeps role {buf.name} in host memory",
            )
            continue
        if buf.tokens_per_block_override is not None:
            _refuse(
                refusals,
                Refusal.SUBPAGE_BLOCK,
                f"layer {buf.global_layer_id} has several sub-pages a block",
            )
            continue
        # A windowed layer reads no more than its window; where the windows may carry
        # margins of their own, a window's pages no longer say how far back they read.
        if buf.window_size is not None:
            if retention_margins:
                _refuse(
                    refusals,
                    Refusal.LAYOUT_ERROR,
                    f"layer {buf.global_layer_id} has an attention window with retention margins",
                )
                continue
            effective = read_windows.get(buf.global_layer_id, buf.window_size)
            if effective > buf.window_size:
                _refuse(
                    refusals,
                    Refusal.LAYOUT_ERROR,
                    f"layer {buf.global_layer_id} reads {effective} tokens beyond its "
                    f"attention window of {buf.window_size}",
                )
                continue
        try:
            ranks, rank_index = _rank_in(buf.split_dims, *grid)
        except ValueError as error:
            _refuse(refusals, Refusal.LAYOUT_ERROR, f"layer {buf.global_layer_id}: {error}")
            continue
        ctx = BufferContext(
            page_tokens=page_tokens,
            ranks=ranks,
            rank_index=rank_index,
            cp_parts=grid[2],
            attn_group=grid[0],
            refusals=refusals,
            role=buf.name,
            layer_id=buf.global_layer_id,
            offset=buf.offset,
            dtype=buf.dtype,
        )
        try:
            answered = map_buffer_fn(buf, ctx)
        except Exception as error:  # noqa: BLE001 -- a mapper that raises fails closed
            _refuse(
                refusals,
                Refusal.LAYOUT_ERROR,
                f"layer {buf.global_layer_id}: map_buffer of role {buf.name} raised: {error}",
            )
            answered = []
        if ctx.ring_slots is not None:
            ring_marks.add(ctx.ring_slots)
        for item in answered if isinstance(answered, (list, tuple)) else (answered,):
            if isinstance(item, Refusal):
                refusals.append(item)
            elif isinstance(item, BufferLayout):
                emitted.append(item)
            elif item is not None:
                _refuse(
                    refusals,
                    Refusal.LAYOUT_ERROR,
                    f"layer {buf.global_layer_id}: map_buffer of role {buf.name} answered "
                    f"a {type(item).__name__}, not a BufferLayout or a Refusal",
                )
    return tuple(emitted), ring_marks


def build_manager_kv_layout(
    manager: Any, *, place: int | None = None, part: int | None = None
) -> KVLayout:
    """The ``KVLayout`` the manager's buffers state at ``(place, part)``:
    every fact read off the manager once -- its pools' buffers as their
    layer groups use them, the physical pools, the rank's grids, the gates,
    the ``kv_layer_names`` and the ``_buffer_mappings`` its buffers declared
    at registration -- every gate and buffer that could not map refused,
    fail-closed (``LayoutError``), and every buffer mapped once through the
    ``BufferMapping`` it declared.

    What cannot be read is recorded, never guessed: a ``kv_layer_names()``
    raise is a ``SPEC_ERROR``, an unreadable dtype a ``DTYPE_ERROR``. A
    buffer that declared no mapping takes ``default_map_buffer``'s answer.

    Args:
        manager: The KV cache manager whose layout maps (``KVCacheManagerV2``
            or a double carrying the same attributes).
        place: The place among the tensor-parallel ranks whose layout is
            asked for; None: the manager's own rank's.
        part: The part among the context-parallel ranks at that place;
            None: the manager's own.
    """
    errors: list = []
    mapping_obj = getattr(manager, "mapping", None)
    asked = _grid_of(mapping_obj, place, part, errors)
    own = (
        asked
        if place is None and part is None
        else (_grid_of(mapping_obj, None, None, []) or (1, 0, 1, 0))
    )
    names = None
    names_fn = getattr(manager, "kv_layer_names", None)
    if callable(names_fn):
        try:
            names = {int(lid): (int(g), int(m)) for lid, (g, m) in names_fn().items()}
        except Exception as error:  # noqa: BLE001
            _refuse(errors, Refusal.SPEC_ERROR, f"layer ids could not be read: {error!r}")
            names = {}
    else:
        try:
            names = layer_ids_of(manager)
        except Exception as error:  # noqa: BLE001
            _refuse(errors, Refusal.SPEC_ERROR, f"layer ids could not be read: {error!r}")
            names = {}
    try:
        explicit = dict(_explicit_layer_specs_of(manager))
    except Exception as error:  # noqa: BLE001
        _refuse(errors, Refusal.SPEC_ERROR, f"explicit layer specs could not be read: {error!r}")
        explicit = {}
    impl = getattr(manager, "impl", None)
    configs = {
        int(layer.layer_id): layer
        for layer in getattr(getattr(impl, "init_config", None), "layers", ()) or ()
    }
    tokens_per_block = int(getattr(manager, "tokens_per_block", 0) or 0)
    read_windows = _read_windows_of(manager)
    margins = getattr(manager, "kv_retention_margins", False)
    retention_margins = bool(margins() if callable(margins) else margins)
    # The mappings the buffers declared at registration, keyed (internal
    # layer id, role); a minimal manager that registers none maps through
    # ``default_map_buffer`` instead.
    mappings: dict[tuple[int, str], BufferMapping] = {}
    for (layer_id, role), mapping in (getattr(manager, "_buffer_mappings", None) or {}).items():
        try:
            mappings[(int(layer_id), str(role))] = _as_buffer_mapping(mapping)
        except TypeError as error:
            _refuse(
                errors,
                Refusal.LAYOUT_ERROR,
                f"layer {layer_id} role {role}: {error}",
            )
    kv_factor = getattr(manager, "kv_factor", 2)
    try:
        factor = int(kv_factor() if callable(kv_factor) else kv_factor)
        latent = factor == 1 and all(
            int(getattr(layer, "kv_factor", 1)) == 1 for layer in explicit.values()
        )
    except (TypeError, ValueError):
        latent = False
    groups = tuple(getattr(impl, "pool_group_descs", ()) or ())
    # physical pools keyed (pool_group_index, index in group)
    phys: dict[tuple[int, int], Any] = {}
    for group in groups:
        pg_index = int(group.pool_group_index)
        num_slots = int(getattr(group, "num_slots", 0) or 0)
        for index, pool in enumerate(getattr(group, "pools", ()) or ()):
            phys[(pg_index, index)] = (pool, num_slots)

    if asked is None:
        raise LayoutError(
            "the layout could not be built: " + "; ".join(f"{r.code}: {r.detail}" for r in errors)
        )
    tp_ranks, tp_place, cp_parts, cp_part = asked

    # Per-buffer partition hook: a manager that keeps one role's layers in
    # independently selectable views (CSA2's remote-tail SWA, owner- or
    # head-count-distinct layers) keys them apart here.
    partition_fn = getattr(manager, "pool_view_partition", None)

    def map_buffer_fn(buf: BufferInfo, ctx: BufferContext) -> list:
        mapping = mappings.get((buf.internal_layer_id, buf.name))
        if mapping is None:
            return default_map_buffer(buf, ctx, latent=latent)
        answered = mapping.fn(buf, ctx)
        if mapping.pack_format and not buf.is_state:
            answered = [
                item._replace(pack_format=mapping.pack_format)
                if isinstance(item, BufferLayout)
                else item
                for item in answered
            ]
        return answered

    refusals_pre = list(errors)
    pool_layouts: list[PoolLayout] = []
    view_count: dict[int, int] = {}
    live_keys: set[tuple[int, str]] = set()
    for group in groups:
        pg_index = int(group.pool_group_index)
        for variant in getattr(group.slot_desc, "variants", ()):
            lg_id = int(variant.layer_group_id)
            for pool_in_group, coalesced in enumerate(
                getattr(variant, "coalesced_buffers", ()) or ()
            ):
                size = int(getattr(coalesced, "single_buffer_size", 0))
                phys_pool = phys.get((pg_index, pool_in_group))
                if phys_pool is None:
                    _refuse(
                        refusals_pre,
                        Refusal.SPEC_ERROR,
                        f"pool {pool_in_group} of pool group {pg_index} is not among "
                        "the group's registered pools",
                    )
                    continue
                infos = []
                for number, buffer in enumerate(getattr(coalesced, "buffer_ids", ())):
                    key = (int(buffer.layer_id), str(buffer.role))
                    declared = getattr(buffer, "mapping", None)
                    if declared is not None:
                        try:
                            mappings.setdefault(key, _as_buffer_mapping(declared))
                        except TypeError as error:
                            _refuse(
                                refusals_pre,
                                Refusal.LAYOUT_ERROR,
                                f"layer {buffer.layer_id} role {buffer.role}: {error}",
                            )
                    infos.append(
                        (
                            _buffer_info_of(
                                manager,
                                impl,
                                names,
                                configs,
                                explicit,
                                own[0],
                                buffer,
                                number * size,
                                size,
                                mappings.get(key),
                                refusals_pre,
                            ),
                            buffer,
                        )
                    )
                # Views of this physical pool: one per partition key the
                # manager names, one for all of them by default.
                buckets: dict[Any, list] = {}
                for info, _raw in infos:
                    live_keys.add((info.internal_layer_id, info.name))
                    part_key = (
                        partition_fn(info.internal_layer_id, info.name)
                        if callable(partition_fn)
                        else None
                    )
                    buckets.setdefault(part_key, []).append(info)
                for part_key in sorted(buckets, key=lambda k: (str(type(k)), str(k))):
                    view_infos = tuple(buckets[part_key])
                    is_state = any(b.is_state for b in view_infos)
                    page_tokens = 1 if is_state else tokens_per_block
                    pool_page_tokens = page_tokens
                    emitted, ring_marks = _emit_pool_buffers(
                        view_infos,
                        asked,
                        page_tokens,
                        read_windows,
                        retention_margins,
                        map_buffer_fn,
                        refusals_pre,
                    )
                    if len(ring_marks) > 1:
                        _refuse(
                            refusals_pre,
                            Refusal.RING_CONFLICT,
                            f"pool {pool_in_group} of pool group {pg_index} keeps rings of "
                            "different cells in one view",
                        )
                    if any(b.ring_slots for b in emitted) and not all(
                        b.ring_slots or not b.shared for b in emitted
                    ):
                        _refuse(
                            refusals_pre,
                            Refusal.RING_CONFLICT,
                            f"pool {pool_in_group} of pool group {pg_index} mixes a ring with "
                            "paged buffers in one view",
                        )
                    if len(ring_marks) == 1 and all(b.ring_slots or not b.shared for b in emitted):
                        # A whole-ring view pages by ring cell, so a ring
                        # longer than a token page still validates.
                        pool_page_tokens = next(iter(ring_marks))
                    phys_obj, num_slots = phys_pool
                    pool_index = view_count.get(lg_id, 0)
                    view_count[lg_id] = pool_index + 1
                    pool_layouts.append(
                        PoolLayout(
                            layer_group_id=lg_id,
                            pool_group_idx=pg_index,
                            pool_idx=pool_index,
                            pool_in_group=pool_in_group,
                            is_state=is_state,
                            page_tokens=pool_page_tokens,
                            slot_bytes=max(
                                int(getattr(phys_obj, "slot_bytes", 0) or 0),
                                max((b.offset + b.size for b in view_infos), default=0),
                            ),
                            buffers=emitted,
                            base_address=int(getattr(phys_obj, "base_address", 0) or 0),
                            slot_stride_bytes=int(
                                getattr(phys_obj, "slot_stride_bytes", 0)
                                or getattr(phys_obj, "slot_bytes", 0)
                                or 0
                            ),
                            num_slots=num_slots,
                            memory_type=(
                                "VRAM"
                                if _is_device_medium(getattr(phys_obj, "storage_medium", 0))
                                else "DRAM"
                            ),
                            mapped_ranges=tuple(getattr(phys_obj, "mapped_ranges", None) or ())
                            or None,
                        )
                    )

    # Layer groups in ``buffer_grouping`` order (== layer_group_id order).
    lg_layouts: list[LayerGroupLayout] = []
    group_layers = layer_groups(manager) if impl is not None else []
    window_vec = list(getattr(manager, "max_attention_window_vec", ()) or ())
    for lg_id, local_ids in enumerate(group_layers):
        global_ids = tuple(
            int(names[lid][0]) if names and lid in names else lid for lid in local_ids
        )
        is_state = any(
            configs.get(lid) is not None
            and type(configs[lid]).__name__.lstrip("_") == "SsmLayerConfig"
            for lid in local_ids
        ) or any(p.is_state for p in pool_layouts if p.layer_group_id == lg_id)
        first_local = local_ids[0] if local_ids else None
        window = (
            int(window_vec[first_local])
            if first_local is not None
            and first_local < len(window_vec)
            and window_vec[first_local] is not None
            else None
        )
        lg_layouts.append(
            LayerGroupLayout(
                layer_group_id=lg_id,
                is_state=is_state,
                sliding_window_size=window,
                local_layer_ids=tuple(int(lid) for lid in local_ids),
                global_layer_ids=global_ids,
                pool_indices=tuple(p.pool_idx for p in pool_layouts if p.layer_group_id == lg_id),
            )
        )

    # Only mappings of buffers actually in the pools count: a stale entry --
    # a buffer dropped by ``_remove_zero_size_buffers`` or an overwritten
    # layer's -- must not refuse the layout.
    derived = frozenset(
        role
        for (layer_id, role), mapping in mappings.items()
        if mapping.derived and (layer_id, role) in live_keys
    )
    request_rebuilt = frozenset(
        role
        for (layer_id, role), mapping in mappings.items()
        if mapping.request_rebuilt and (layer_id, role) in live_keys
    )
    refusals = _check_gates(manager, own[2], request_rebuilt, derived, refusals_pre)
    if refusals:
        raise LayoutError(
            "the manager's layout is refused: "
            + "; ".join(f"{r.code}: {r.detail}" for r in refusals)
        )

    adp = bool(getattr(mapping_obj, "enable_attention_dp", False))
    mapping_tp = int(getattr(mapping_obj, "tp_size", 1) or 1)
    return KVLayout(
        tokens_per_block=tokens_per_block,
        tp_size=mapping_tp,
        tp_rank=int(getattr(mapping_obj, "tp_rank", 0) or 0),
        dp_size=mapping_tp if adp else int(getattr(mapping_obj, "dp_size", 1) or 1),
        dp_rank=int(getattr(mapping_obj, "tp_rank", 0) or 0) if adp else 0,
        cp_size=int(getattr(mapping_obj, "cp_size", 1) or 1),
        cp_rank=int(getattr(mapping_obj, "cp_rank", 0) or 0),
        attention_dp=adp,
        pools=tuple(pool_layouts),
        layer_groups=tuple(lg_layouts),
        derived_roles=tuple(sorted(derived)),
    )
