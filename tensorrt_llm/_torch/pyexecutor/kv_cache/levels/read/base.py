# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Base reader interface between ``KVCacheManagerV2`` and attention kernels reading two GPU levels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import RecordPageLayout
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.logger import logger

NO_PAGE = -1
MANAGER_ATTRIBUTE = "cache_levels_reader"
ANNOUNCED_ATTRIBUTE = "cache_levels_read_announced"
KIND_STAGING = "staging"
KIND_GATHER = "gather"


def span_view(base: int, nbytes: int) -> torch.Tensor:
    return convert_to_torch_tensor(TensorWrapper(base, torch.uint8, [nbytes]))


@dataclass(frozen=True)
class LayerGroupPages:
    layer_group_id: int
    pool_base: int
    page_bytes: int
    num_slots: int


@dataclass(frozen=True)
class CacheLevelsReadLayout:
    level: int
    layer_group_id: int
    tokens_per_block: int
    pool_base: int
    page_bytes: int
    num_slots: int
    record_bytes: int
    rows_per_page: int
    row_offsets: Mapping[int, int]
    rows_per_block: Mapping[int, int]
    buffer_offsets: Mapping[tuple[int, str], tuple[int, int]]

    @property
    def groups(self) -> Mapping[int, LayerGroupPages]:
        g = int(self.layer_group_id)
        return {
            g: LayerGroupPages(g, int(self.pool_base), int(self.page_bytes), int(self.num_slots))
        }

    @property
    def num_pool_rows(self) -> int:
        return self.num_slots * self.rows_per_page


def build_read_layout(
    native_manager: object, record_layout: RecordPageLayout
) -> CacheLevelsReadLayout:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    from ..plan import first_read_in_place_level

    level = first_read_in_place_level(native_manager)
    if level is None:
        raise ValueError("KV cache manager has no read-in-place cache level")
    level, record_bytes = int(level), record_layout.format.record_bytes
    groups = {int(native_manager.get_layer_group_id(lid)) for lid in record_layout.layer_ids}
    if len(groups) != 1:
        raise ValueError(f"Record layers span multiple layer groups: {sorted(groups)}")
    layer_group_id = groups.pop()
    pool_base, page_bytes = (
        int(x) for x in native_manager.get_level_pool(CacheLevel(level), layer_group_id)
    )
    if page_bytes != record_layout.cold_page_bytes:
        raise ValueError(
            f"Level {level} page_bytes={page_bytes} != codec cold_page_bytes={record_layout.cold_page_bytes}"
        )
    if page_bytes % record_bytes or page_bytes % 16 or pool_base % 16:
        raise ValueError(
            f"Misaligned page ({page_bytes} B at {pool_base:#x}) for {record_bytes}-byte records"
        )
    pool_group = native_manager.get_life_cycle_pool_group_indices(CacheLevel(level))[layer_group_id]
    num_slots = int(native_manager.get_storage_statistics(CacheLevel(level))[pool_group].total)
    rows_per_page = page_bytes // record_bytes
    if num_slots * rows_per_page >= 2**31 - 1:
        raise ValueError(f"Pool row count {num_slots * rows_per_page} overflows int32")
    row_offsets, rows_per_block = {}, {}
    for layer_id, rows, offset in record_layout.record_layers:
        row_offsets[int(layer_id)] = offset // record_bytes
        rows_per_block[int(layer_id)] = int(rows)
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
            (int(lid), str(role)): (int(off), int(nb))
            for lid, role, off, nb in record_layout.other_buffers
        },
    )


def fill_page_tables(
    kv_caches: Sequence[object],
    layer_group_id: int,
    level0: Optional[np.ndarray],
    level1: np.ndarray,
    level: int = 1,
) -> None:
    if level0 is not None:
        level0.fill(NO_PAGE)
    level1.fill(NO_PAGE)
    width = level1.shape[1]
    for row, kv_cache in enumerate(kv_caches):
        if kv_cache is None:
            continue
        count = min(int(kv_cache.num_blocks), width)
        if count == 0:
            continue
        if level0 is not None:
            level0[row, :count] = np.frombuffer(
                kv_cache.get_base_page_indices(layer_group_id), dtype=np.int32, count=count
            )
        level1[row, :count] = kv_cache.get_level_page_indices(level, layer_group_id)[:count]


class CacheLevelsReader:
    """Reader attached to one ``KVCacheManagerV2`` for accessing encoded GPU-level pools and page tables."""

    kind: str = ""

    def __init__(self, layout: object, manager: Optional[object] = None) -> None:
        self.layout = layout
        self.manager = manager
        self.layer_group_ids: FrozenSet[int] = frozenset(int(g) for g in layout.groups)
        self._pools: Dict[int, torch.Tensor] = {}

    def attach(self, manager: object) -> "CacheLevelsReader":
        self.manager = manager
        setattr(manager, MANAGER_ATTRIBUTE, self)
        logger.info(
            f"Cache levels read: {type(manager).__name__}: {self.kind!r} reader attached "
            f"(level {getattr(self.layout, 'level', '?')}, groups {sorted(self.layer_group_ids)})"
        )
        return self

    def _group(self, layer_group_id: Optional[int]) -> int:
        if layer_group_id is not None:
            return int(layer_group_id)
        if len(self.layer_group_ids) != 1:
            raise ValueError(f"Reader covers groups {sorted(self.layer_group_ids)}; specify one")
        return next(iter(self.layer_group_ids))

    def pool_bytes(self, layer_group_id: Optional[int] = None) -> torch.Tensor:
        g = self._group(layer_group_id)
        pool = self._pools.get(g)
        if pool is None:
            pages = self.layout.groups[g]
            pool = self._pools[g] = span_view(pages.pool_base, pages.num_slots * pages.page_bytes)
        return pool

    def _fill_tables(
        self,
        request_ids: Sequence[int],
        num_blocks: int,
        layer_group_id: Optional[int],
        want_level0: bool,
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        level1 = np.empty((len(request_ids), num_blocks), dtype=np.int32)
        level0 = np.empty_like(level1) if want_level0 else None
        kv_map = self.manager.kv_cache_map
        fill_page_tables(
            [kv_map.get(rid) for rid in request_ids],
            self._group(layer_group_id),
            level0,
            level1,
            level=int(getattr(self.layout, "level", 1)),
        )
        return level0, level1

    def level1_table(
        self, request_ids: Sequence[int], num_blocks: int, layer_group_id: Optional[int] = None
    ) -> np.ndarray:
        return self._fill_tables(request_ids, num_blocks, layer_group_id, False)[1]

    def page_tables(
        self, request_ids: Sequence[int], num_blocks: int, layer_group_id: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        lv0, lv1 = self._fill_tables(request_ids, num_blocks, layer_group_id, True)
        assert lv0 is not None
        return lv0, lv1

    def release(self) -> None:
        self._pools.clear()


class CacheLevelsRead(CacheLevelsReader):
    """Sparse-record reader (DSA / DeepSeek-V4) providing pool pointers, copied buffer views, and LUTs."""

    kind = KIND_GATHER

    def __init__(self, layout: CacheLevelsReadLayout, manager: Optional[object] = None) -> None:
        super().__init__(layout, manager=manager)
        self._pool_pointers: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self.views: dict[tuple, torch.Tensor] = {}

    def key_pool_pointers(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._pool_pointers is None:
            self._pool_pointers = (
                torch.tensor([[[self.layout.pool_base, 0], [0, 0]]], dtype=torch.int64),
                torch.zeros((1, 2), dtype=torch.int32),
            )
        return self._pool_pointers

    def buffer_view(self, layer_id: int, role: str, row_bytes: int) -> torch.Tensor:
        key = (int(layer_id), str(role), int(row_bytes))
        view = self.views.get(key)
        if view is None:
            layout = self.layout
            offset, nbytes = layout.buffer_offsets[key[:2]]
            if nbytes % row_bytes:
                raise ValueError(
                    f"Buffer {role!r} of layer {layer_id} ({nbytes} B) not divisible by {row_bytes}"
                )
            view = self.views[key] = torch.as_strided(
                self.pool_bytes(),
                (layout.num_slots, nbytes // row_bytes, 1, row_bytes),
                (layout.page_bytes, row_bytes, row_bytes, 1),
                offset,
            )
        return view

    def release(self) -> None:
        super().release()
        self.views.clear()


def attach_cache_levels_read(manager: object, codec_provider: object) -> Optional[CacheLevelsRead]:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, PageIndexMode

    from ..plan import first_read_in_place_level

    native = manager.impl
    rip_level = first_read_in_place_level(native)
    if rip_level is None:
        return None
    by_size, by_address = [], []
    for state in getattr(codec_provider, "states", None) or ():
        for layout in state.layouts:
            try:
                layer_id, hot_base, _ = layout.hot_buffers[0]
                group = int(native.get_layer_group_id(layer_id))
                _, page_bytes = native.get_level_pool(CacheLevel(rip_level), group)
                if int(page_bytes) != layout.cold_page_bytes:
                    continue
                by_size.append(layout)
                addr = native.get_mem_pool_base_address(
                    layer_id, layout.format.role, PageIndexMode.SHARED
                )
                if hot_base == int(addr):
                    by_address.append(layout)
            except (RuntimeError, ValueError, IndexError, KeyError):
                continue
    matches = by_address or by_size
    if not matches:
        raise ValueError(
            "Record codec provider has no matching page layout for read-in-place level"
        )
    return CacheLevelsRead(build_read_layout(native, matches[-1]), manager=manager).attach(manager)


def get_cache_levels_reader(manager: object) -> Optional[CacheLevelsReader]:
    from ..plan import first_read_in_place_level

    reader = getattr(manager, MANAGER_ATTRIBUTE, None)
    if isinstance(reader, CacheLevelsReader):
        return reader
    level = first_read_in_place_level(getattr(manager, "impl", None))
    if type(level) is int:
        raise RuntimeError(
            f"Encoded GPU level {level} has no attached reader for {type(manager).__name__}"
        )
    return None


def _attention_backends(model: object):
    from tensorrt_llm._torch.attention.backends.interface import AttentionBackend

    seen = set()
    for module in model.modules() if isinstance(model, torch.nn.Module) else ():
        for value in vars(module).values():
            if isinstance(value, AttentionBackend) and id(value) not in seen:
                seen.add(id(value))
                yield value


def announce_cache_levels_read(model: object, has_low_gpu_level: bool) -> int:
    """Tag model attention backends before KV estimation so FMHA library selection knows about level 1."""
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
    return bool(getattr(attn, ANNOUNCED_ATTRIBUTE, False))
