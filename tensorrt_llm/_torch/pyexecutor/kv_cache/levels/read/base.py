# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: the ONE interface between KV cache manager V2 and the attention code that reads two GPU cache
levels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import (
    E2M1_VALUES,
    RECORD_RESIDUAL_DIM,
    RecordPageLayout,
)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.logger import logger

__all__ = [
    "ANNOUNCED_ATTRIBUTE",
    "KIND_GATHER",
    "KIND_STAGING",
    "MANAGER_ATTRIBUTE",
    "RECORD_RESIDUAL_DIM",
    "LayerGroupPages",
    "CacheLevelsRead",
    "CacheLevelsReadLayout",
    "CacheLevelsReader",
    "announce_cache_levels_read",
    "announced_cache_levels_read",
    "attach_cache_levels_read",
    "build_read_layout",
    "check_step_tables",
    "fill_page_tables",
    "get_cache_levels_reader",
    "span_view",
]

#: Page index of a block that has no page in a level.
NO_PAGE = -1
#: The ONE attribute of a KV cache manager that holds its :class:`CacheLevelsReader`.
MANAGER_ATTRIBUTE = "cache_levels_reader"
#: The attribute of an attention backend object (one per attention layer of a model) that holds what the executor of its
#: model announced (:func:`announce_cache_levels_read`).
ANNOUNCED_ATTRIBUTE = "cache_levels_read_announced"

#: How a reader serves the unchanged kernels: every cached row of the step's requests staged for the unchanged kernel
#: (dense attention), or the rows selected after top-k gathered for it (sparse attention).
KIND_STAGING = "staging"
KIND_GATHER = "gather"


def span_view(base: int, nbytes: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """``[nbytes]`` uint8 over device memory starting at ``base`` (a pool the native manager owns)."""
    del device  # the pointer names the device
    return convert_to_torch_tensor(TensorWrapper(base, torch.uint8, [nbytes]))


def nvfp4_decode_table(device: torch.device) -> torch.Tensor:
    """``[16 * 256]`` uint8: the E4M3 byte of (E2M1 nibble) x (E4M3 scale byte), at ``nibble * 256 + scale`` (a NaN
    scale reads as 0)."""
    e2m1 = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
    scale = (
        torch.arange(256, dtype=torch.uint8, device=device)
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    product = e2m1.view(16, 1) * torch.nan_to_num(scale, nan=0.0).view(1, 256)
    return product.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1)


@dataclass(frozen=True)
class LayerGroupPages:
    """The ``gpu.lo`` pool of one layer group (life cycle): what every reader's layout says per layer group."""

    layer_group_id: int
    pool_base: int  # address of slot 0
    page_bytes: int  # bytes from one slot to the next
    num_slots: int


class _OneLayerGroup:
    """``groups`` of a layout that reads ONE layer group at gpu.lo (the record formats)."""

    @property
    def groups(self) -> Mapping[int, LayerGroupPages]:
        """Layer group id -> its gpu.lo pool (one entry)."""
        group = int(self.layer_group_id)
        return {
            group: LayerGroupPages(
                group, int(self.pool_base), int(self.page_bytes), int(self.num_slots)
            )
        }


@dataclass(frozen=True)
class CacheLevelsReadLayout(_OneLayerGroup):
    """Where a reader finds the records in the read-in-place level. Fixed for the life of a manager."""

    level: int  # cache level that is read in place
    layer_group_id: int  # the layer group (life cycle) of the record layers
    tokens_per_block: int
    pool_base: int  # address of slot 0 of the level's pool
    page_bytes: int  # bytes from one slot to the next (one page of the codec)
    num_slots: int
    record_bytes: int
    #: Records per page: the page stride, in records, of a reader that counts records from the pool base.
    rows_per_page: int
    #: Manager layer id -> record, inside a page, of the layer's first row.
    row_offsets: Mapping[int, int]
    #: Manager layer id -> rows of one block (``tokens_per_block``; DeepSeek-V4: divided by the compression ratio).
    rows_per_block: Mapping[int, int]
    #: (manager layer id, role) -> (byte offset inside a page, bytes) of a buffer the codec copies unchanged.
    buffer_offsets: Mapping[tuple[int, str], tuple[int, int]]

    @property
    def num_pool_rows(self) -> int:
        """Records from the pool base to its end: the ``num_pool_tokens`` bound of the gather ops."""
        return self.num_slots * self.rows_per_page


def build_read_layout(
    native_manager: object, record_layout: RecordPageLayout
) -> CacheLevelsReadLayout:
    """Combine the codec's page layout with where the native manager put the read-in-place pool."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    level = native_manager.read_in_place_level
    if level is None:
        raise ValueError("Cache levels read: the KV cache manager has no read-in-place cache level")
    level = int(level)
    record_bytes = record_layout.format.record_bytes
    groups = {
        int(native_manager.get_layer_group_id(layer_id)) for layer_id in record_layout.layer_ids
    }
    if len(groups) != 1:
        raise ValueError(
            f"Cache levels read: the record layers are in several layer groups {sorted(groups)}"
        )
    layer_group_id = groups.pop()
    page_bytes = int(native_manager.get_in_place_page_bytes(layer_group_id))
    if page_bytes != record_layout.cold_page_bytes:
        raise ValueError(
            f"Cache levels read: the read-in-place level holds pages of {page_bytes} bytes but the record codec "
            f"writes {record_layout.cold_page_bytes} bytes for layer group {layer_group_id}"
        )
    pool_base = int(native_manager.get_in_place_pool_base_address(layer_group_id))
    # A reader loads 16-byte vectors from a record, and a row index must reach every record of the pool.
    if page_bytes % record_bytes or page_bytes % 16 or pool_base % 16:
        raise ValueError(
            f"Cache levels read: page of {page_bytes} bytes at {pool_base:#x} is not a whole number of "
            f"{record_bytes}-byte records on a 16-byte boundary"
        )
    pool_group = native_manager.get_life_cycle_pool_group_indices(CacheLevel(level))[layer_group_id]
    num_slots = int(native_manager.get_storage_statistics(CacheLevel(level))[pool_group].total)
    rows_per_page = page_bytes // record_bytes
    if num_slots * rows_per_page >= 2**31 - 1:
        raise ValueError(
            f"Cache levels read: {num_slots} pages of {rows_per_page} rows do not fit a 32-bit row index"
        )
    row_offsets, rows_per_block = {}, {}
    for layer_id, rows, offset in record_layout.record_layers:
        row_offsets[int(layer_id)] = offset // record_bytes
        rows_per_block[int(layer_id)] = int(rows)
        # The gathers name a layer's first record in whole blocks of its rows.
        assert row_offsets[int(layer_id)] % rows == 0, (layer_id, offset, rows)
    return CacheLevelsReadLayout(
        level=level,
        layer_group_id=layer_group_id,
        tokens_per_block=record_layout.tokens_per_block,
        pool_base=pool_base,
        page_bytes=page_bytes,
        num_slots=num_slots,
        record_bytes=record_bytes,
        rows_per_page=rows_per_page,
        row_offsets=row_offsets,
        rows_per_block=rows_per_block,
        buffer_offsets={
            (int(layer_id), str(role)): (int(offset), int(nbytes))
            for layer_id, role, offset, nbytes in record_layout.other_buffers
        },
    )


def fill_page_tables(
    kv_caches: Sequence[object],
    layer_group_id: int,
    level0: np.ndarray,
    level1: np.ndarray,
) -> None:
    """Write the two page tables of a batch: the slot of each block in its level, :data:`NO_PAGE` elsewhere."""
    level0.fill(NO_PAGE)
    level1.fill(NO_PAGE)
    width = level0.shape[1]
    for row, kv_cache in enumerate(kv_caches):
        if kv_cache is None:
            continue
        count = min(int(kv_cache.num_blocks), width)
        if count == 0:
            continue
        level0[row, :count] = np.frombuffer(
            kv_cache.get_base_page_indices(layer_group_id), dtype=np.int32, count=count
        )
        level1[row, :count] = kv_cache.get_in_place_page_indices(layer_group_id)[:count]


def check_step_tables(
    request_ids: Sequence[int],
    level0: np.ndarray,
    level1: np.ndarray,
    used_blocks: Sequence[int],
    layer_group_id: Optional[int] = None,
) -> None:
    """Debug check (``TLLM_DEBUG_MODE=1``) of a step's page tables: every block the step uses has a page in one of
    the two GPU levels."""
    columns = np.arange(level0.shape[1])[None, :]
    used = columns < np.asarray(used_blocks, dtype=np.int64).reshape(-1, 1)
    missing = used & (level0 < 0) & (level1 < 0)
    if missing.any():
        row, block = (int(index) for index in np.argwhere(missing)[0])
        group = "" if layer_group_id is None else f" (layer group {int(layer_group_id)})"
        raise RuntimeError(
            f"Cache levels read: block {block} of request {request_ids[row]}{group} has no page in gpu.hi and "
            f"none in gpu.lo (batch row {row}): attention would read another page for it"
        )


_logged_reader_lines: set = set()


class CacheLevelsReader:
    """What attention needs of ONE KV cache manager to read its low GPU level (gpu.lo) where the pages are."""

    #: How this reader serves the kernels (:data:`KIND_STAGING` or :data:`KIND_GATHER`).
    kind: str = ""

    def __init__(
        self,
        layout: object,
        kv_cache_of: Optional[Callable[[int], object]] = None,
        manager: Optional[object] = None,
    ) -> None:
        self.layout = layout
        self.manager = manager
        self._kv_cache_of = kv_cache_of
        #: The layer groups whose gpu.lo pages this reader reads.
        self.layer_group_ids: FrozenSet[int] = frozenset(int(group) for group in layout.groups)
        self._pools: Dict[int, torch.Tensor] = {}

    def attach(self, manager: object) -> "CacheLevelsReader":
        """Make this the reader of ``manager`` (its attribute :data:`MANAGER_ATTRIBUTE`) and say once per manager
        class and setting how its low GPU level is read."""
        self.manager = manager
        setattr(manager, MANAGER_ATTRIBUTE, self)
        name = type(manager).__name__
        line = (
            f"Cache levels read: {name}: the {self.kind!r} reader reads gpu.lo (cache level "
            f"{getattr(self.layout, 'level', '?')}, layer groups {sorted(self.layer_group_ids)}): the kernels "
            "are unchanged and read rows prepared for them ("
            + (
                "every cached row of the step's requests staged in the level-0 dtype"
                if self.kind == KIND_STAGING
                else "the rows selected after top-k gathered into a scratch"
            )
            + ")"
        )
        if line not in _logged_reader_lines:
            _logged_reader_lines.add(line)
            logger.info(line)
        return self

    # ---- what a step asks ------------------------------------------------------------------------------------

    def _group(self, layer_group_id: Optional[int]) -> int:
        """``layer_group_id``, or the reader's only layer group when None."""
        if layer_group_id is not None:
            return int(layer_group_id)
        if len(self.layer_group_ids) != 1:
            raise ValueError(
                f"Cache levels read: this reader reads the layer groups {sorted(self.layer_group_ids)}; name one"
            )
        return next(iter(self.layer_group_ids))

    def manager_layer_ids(self, layer_idx: int) -> Tuple[int, ...]:
        """The manager's layer ids of a (model) layer (DeepSeek-V4: one per attention type); empty for a layer the
        manager does not hold."""
        by_attention = getattr(self.manager, "_layer_attn_to_layer_id", None)
        if by_attention:
            return tuple(
                sorted(
                    int(layer_id)
                    for (layer, _attn), layer_id in by_attention.items()
                    if int(layer) == int(layer_idx)
                )
            )
        local_layer = getattr(self.manager, "layer_offsets", {}).get(layer_idx)
        return () if local_layer is None else (int(local_layer),)

    def reads_layer(self, layer_idx: int) -> bool:
        """Whether this reader reads pages of the (model) layer at gpu.lo: one of the layer's manager layer ids
        (:meth:`manager_layer_ids`) is in a layer group of :attr:`layer_group_ids`."""
        own = set(self.manager_layer_ids(layer_idx))
        if not own:
            return False
        # A layer whose buffers are split over several layer groups has a reader when one of them has.
        return any(
            group in self.layer_group_ids
            and not own.isdisjoint(int(layer_id) for layer_id in layer_ids)
            for group, layer_ids in enumerate(self.manager._layer_ids_by_group)
        )

    def pool_bytes(self, layer_group_id: Optional[int] = None) -> torch.Tensor:
        """The gpu.lo pool of a layer group as ``[slots * page_bytes]`` uint8 (None: the only layer group)."""
        group = self._group(layer_group_id)
        pool = self._pools.get(group)
        if pool is None:
            pages = self.layout.groups[group]
            pool = self._pools[group] = span_view(
                pages.pool_base, pages.num_slots * pages.page_bytes
            )
        return pool

    def kv_cache_of(self, request_id: int) -> Optional[object]:
        """The request's native KV cache; None for a request the manager does not know."""
        if self._kv_cache_of is not None:
            return self._kv_cache_of(request_id)
        return self.manager.kv_cache_map.get(request_id)

    def num_blocks(self, request_id: int) -> int:
        """Blocks the request's KV cache holds (in whatever level); 0 for a request the manager does not know."""
        kv_cache = self.kv_cache_of(request_id)
        return 0 if kv_cache is None else int(kv_cache.num_blocks)

    def level1_table(
        self, request_ids: Sequence[int], num_blocks: int, layer_group_id: Optional[int] = None
    ) -> np.ndarray:
        """The gpu.lo page table of a batch, ``(len(request_ids), num_blocks)`` int32, :data:`NO_PAGE` elsewhere."""
        group = self._group(layer_group_id)
        level1 = np.full((len(request_ids), num_blocks), NO_PAGE, dtype=np.int32)
        for row, request_id in enumerate(request_ids):
            kv_cache = self.kv_cache_of(request_id)
            count = 0 if kv_cache is None else min(int(kv_cache.num_blocks), num_blocks)
            if count:
                level1[row, :count] = kv_cache.get_in_place_page_indices(group)[:count]
        return level1

    def page_tables(
        self, request_ids: Sequence[int], num_blocks: int, layer_group_id: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The level-0 and the gpu.lo page table of a batch, each ``(len(request_ids), num_blocks)`` int32."""
        level0 = np.empty((len(request_ids), num_blocks), dtype=np.int32)
        level1 = np.empty_like(level0)
        fill_page_tables(
            [self.kv_cache_of(request_id) for request_id in request_ids],
            self._group(layer_group_id),
            level0,
            level1,
        )
        return level0, level1

    def release(self) -> None:
        """Drop the views of the gpu.lo pools; call before the manager frees them."""
        self._pools.clear()


class CacheLevelsRead(CacheLevelsReader):
    """The reader of the record formats (GLM-5.2's DSA family, DeepSeek-V4): NVFP4 records of FP8 rows at gpu.lo,
    gathered after top-k (``levels/read/sparse.py``)."""

    kind = KIND_GATHER

    def __init__(
        self,
        layout: CacheLevelsReadLayout,
        kv_cache_of: Optional[Callable[[int], object]] = None,
        manager: Optional[object] = None,
    ) -> None:
        super().__init__(layout, kv_cache_of, manager)
        self._pool_pointers: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        #: Views of the pools by key (the gathers keep the level-0 rows of a layer here too).
        self.views: dict[tuple, torch.Tensor] = {}
        self._decode_tables: dict[torch.device, torch.Tensor] = {}

    def key_pool_pointers(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``host_pool_pointers`` ``[1, 2, 2]`` and ``host_pool_mapping`` ``[1, 2]`` for the NVFP4 MLA gather ops."""
        if self._pool_pointers is None:
            pointers = torch.tensor([[[self.layout.pool_base, 0], [0, 0]]], dtype=torch.int64)
            self._pool_pointers = (pointers, torch.zeros((1, 2), dtype=torch.int32))
        return self._pool_pointers

    def buffer_view(self, layer_id: int, role: str, row_bytes: int) -> torch.Tensor:
        """A buffer the codec copies unchanged, seen in place: ``[slots, rows per block, 1, row_bytes]`` uint8."""
        key = (int(layer_id), str(role), int(row_bytes))
        view = self.views.get(key)
        if view is None:
            layout = self.layout
            offset, nbytes = layout.buffer_offsets[key[:2]]
            if nbytes % row_bytes:
                raise ValueError(
                    f"Cache levels read: buffer {role!r} of layer {layer_id} holds {nbytes} bytes per page, not "
                    f"whole rows of {row_bytes} bytes"
                )
            view = self.views[key] = torch.as_strided(
                self.pool_bytes(),
                (layout.num_slots, nbytes // row_bytes, 1, row_bytes),
                (layout.page_bytes, row_bytes, row_bytes, 1),
                offset,
            )
        return view

    def decode_table(self, device: torch.device) -> torch.Tensor:
        """:func:`nvfp4_decode_table` on ``device``, made once."""
        table = self._decode_tables.get(device)
        if table is None:
            table = self._decode_tables[device] = nvfp4_decode_table(device)
        return table

    def release(self) -> None:
        """Drop the views of the pools; call before the manager frees them."""
        super().release()
        self.views.clear()


def attach_cache_levels_read(manager: object, codec_provider: object) -> Optional[CacheLevelsRead]:
    """Give a KV cache manager V2 of a record format its :class:`CacheLevelsRead`, when it has a read-in-place
    level."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import PageIndexMode

    native = manager.impl
    if getattr(native, "read_in_place_level", None) is None:
        return None
    # The provider keeps one state per codec it created; the manager's layout is one whose page has the size of the
    # manager's gpu.lo page, and the newest whose level-0 buffers are the manager's when there is one.
    by_size, by_address = [], []
    for state in getattr(codec_provider, "states", None) or ():
        for layout in state.layouts:
            try:
                layer_id, hot_base, _ = layout.hot_buffers[0]
                group = int(native.get_layer_group_id(layer_id))
                if int(native.get_in_place_page_bytes(group)) != layout.cold_page_bytes:
                    continue
                by_size.append(layout)
                address = native.get_mem_pool_base_address(
                    layer_id, layout.format.role, PageIndexMode.SHARED
                )
                if hot_base == int(address):
                    by_address.append(layout)
            except (RuntimeError, ValueError, IndexError, KeyError):  # another manager's layers
                continue
    matches = by_address or by_size
    if not matches:
        raise ValueError(
            "Cache levels read: the record codec provider holds no page layout for this manager's "
            "read-in-place level"
        )
    reader = CacheLevelsRead(build_read_layout(native, matches[-1]), manager=manager)
    reader.attach(manager)
    return reader


def get_cache_levels_reader(manager: object) -> Optional[CacheLevelsReader]:
    """The :class:`CacheLevelsReader` attached to ``manager``; None when the manager reads one GPU level."""
    reader = getattr(manager, MANAGER_ATTRIBUTE, None)
    if isinstance(reader, CacheLevelsReader):
        return reader
    # A mock manager's attributes are mocks: only a real level number counts.
    level = getattr(getattr(manager, "impl", None), "read_in_place_level", None)
    if type(level) is int:
        raise RuntimeError(
            f"Cache levels read: {type(manager).__name__} has a read-in-place level (cache level {level}) but no "
            "reader is attached (manager.attach_cache_levels_reader(codec_provider), called once by the cache-levels "
            "runtime; for the record formats: attach_cache_levels_read): attention would read the blocks of that "
            "level as level-0 blocks"
        )
    return None


# ---- what an executor announces for the layers of its own model ------------------------------------------------
#
# An attention library chooses a kernel for a request shape once per LAYER (the FMHA manager caches the choice,
# and its key holds no KV cache manager), and the first forwards of a model run on a manager with one GPU level
# (the KV estimation build) before the manager with a low GPU level exists. Whether the manager will have a low GPU
# level must therefore be known per layer before the manager exists. The executor leaves it ON THE ATTENTION
# BACKENDS OF ITS OWN MODEL. No function of a forward asks a process-wide
# variable for it, so a second executor of the process (another model, with or without cache-levels) never
# changes what the first one's layers do, and a model whose executor configured nothing carries no announcement.


def _attention_backends(model: object):
    """Every attention backend object a module of ``model`` holds as an attribute (``Attention.attn``, ``MLA.mqa`` /
    ``MLA.mha``, a model's own modules), each once."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionBackend

    seen = set()
    for module in model.modules() if isinstance(model, torch.nn.Module) else ():
        for value in vars(module).values():
            if isinstance(value, AttentionBackend) and id(value) not in seen:
                seen.add(id(value))
                yield value


def announce_cache_levels_read(model: object, has_low_gpu_level: bool) -> int:
    """The executor of ``model`` says whether the KV cache manager it is about to build has a low GPU level."""
    count = 0
    for backend in _attention_backends(model):
        if not has_low_gpu_level:
            if ANNOUNCED_ATTRIBUTE in vars(backend):
                delattr(backend, ANNOUNCED_ATTRIBUTE)
            continue
        setattr(backend, ANNOUNCED_ATTRIBUTE, True)
        count += 1
    return count


def announced_cache_levels_read(attn: object) -> bool:
    """Whether the executor of this attention layer's model announced a manager with a low GPU level
    (:func:`announce_cache_levels_read`)."""
    return getattr(attn, ANNOUNCED_ATTRIBUTE, False) is True
