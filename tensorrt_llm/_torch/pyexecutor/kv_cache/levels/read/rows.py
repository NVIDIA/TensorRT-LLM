# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Cache levels: low-precision page formats of dense attention layers (K / V or key-only) that main's staging reads.

A cache level of low precision (``gpu.lo``, ``host.lo``, ``disk.lo``) holds one page per block. Dense attention
reads a block that sits in ``gpu.lo`` through main's mixed-precision staging kernel
(``attention/kernels/blackwell/mixed_precision_kv.py``), which addresses a pool as
``[page, kv, token, head, row bytes]``. Both formats of this module put each layer's rows back to back inside the
page, in the row order of the level-0 page, so that the kernel reaches them with a strided view:

- ``raw`` (:class:`CacheLevelsRawCodecProvider`): the lossless default codec of KV cache manager V2. A page holds the
  level-0 bytes of the block, pool after pool. It saves no memory; it is the format that makes every cache-levels
  mechanism checkable byte for byte and token for token.
- ``nvfp4_rows`` (:class:`CacheLevelsRowCodecProvider`): one NVFP4 row record per (K or V, token, head), main's
  record of ``dtype: mixed_nvfp4_*`` (E2M1 values, then one E4M3 scale per 16 values, padded to 8 bytes), written
  and read by main's own conversion kernel. The codec's decode into level 0 and the staged read of a page that
  stays in ``gpu.lo`` are therefore the same code and give the same bytes.

A page of ``nvfp4_rows``::

    [layer a: K rows][layer a: V rows][layer b: K rows] ...     rows of row_bytes, layers in layer-id order,
                                                                each layer starting on a 16-byte boundary
    [every other buffer of the life cycle, unchanged, in (layer id, role) order]
    [zero padding to a multiple of 16 bytes]

Which life cycles the row codec converts: attention life cycles without a sliding window whose every layer has a
full ``key`` buffer (and optionally a ``value`` buffer of the same size) in FP8, BF16 or FP16 with a head
dimension that is a multiple of 16. Those are the life cycles KV cache manager V2 reads in place at ``gpu.lo``
(``StorageManager::isReadInPlaceLifeCycle``). Every other life cycle (sliding window, recurrent state) keeps the
lossless default codec: it is never read at ``gpu.lo``.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Mapping, Optional, Sequence

import numpy as np
import torch

from tensorrt_llm._utils import TensorWrapper, binding_to_torch_dtype, convert_to_torch_tensor
from tensorrt_llm.logger import logger

__all__ = [
    "KEY_ROLE",
    "NVFP4_ROWS",
    "RAW",
    "VALUE_ROLE",
    "CacheLevelsRawCodecProvider",
    "CacheLevelsRowCodecProvider",
    "RowLayerLayout",
    "RowPageLayout",
    "create_row_codec_provider",
    "nvfp4_row_bytes",
    "raw_page_layouts",
    "row_page_layouts",
]

#: Names of the two low formats (``kv_cache_config.cache_levels.low_format``).
RAW = "raw"
NVFP4_ROWS = "nvfp4_rows"
KEY_ROLE = "key"
VALUE_ROLE = "value"
#: Hot bytes converted per kernel launch group; bounds the transient GPU memory of one codec call.
CHUNK_MB_ENV = "TRTLLM_KV_CACHE_LEVELS_CODEC_CHUNK_MB"
#: The conversion kernel reads a pool through a view whose base it takes as 16-byte aligned.
ROW_ALIGNMENT = 16
#: A kernel launch takes one grid row per page.
_MAX_PAGES_PER_LAUNCH = 4096


def nvfp4_row_bytes(head_dim: int) -> int:
    """Bytes of one NVFP4 row record of ``head_dim`` values (main's ``_NVFP4Codec.row_bytes``)."""
    if head_dim % 16:
        raise ValueError(f"NVFP4 rows need a head dimension divisible by 16, got {head_dim}")
    return (head_dim // 16 * 9 + 7) // 8 * 8


@dataclass(frozen=True)
class RowLayerLayout:
    """Where the rows of one attention layer are inside a low-precision page."""

    layer_id: int  # manager (local) layer id
    offset: int  # byte offset of the layer's first row inside a page (K rows, then V rows)
    kv_factor: int  # 2 = K and V, 1 = key only
    rows: int  # rows of one of K / V in a block: tokens_per_block * heads
    head_dim: int
    element_bytes: int  # bytes of one level-0 value
    row_bytes: int  # bytes of one row in the page


@dataclass(frozen=True)
class RowPageLayout:
    """The low-precision page of one life cycle (layer group)."""

    life_cycle_id: int
    low_format: str  # RAW or NVFP4_ROWS
    tokens_per_block: int
    cold_page_bytes: int
    layers: tuple[RowLayerLayout, ...]
    #: ``(layer id, role, offset, bytes)`` of every buffer the page holds unchanged (none of them is a staged row).
    other_buffers: tuple[tuple[int, str, int, int], ...] = ()

    def layer(self, layer_id: int) -> RowLayerLayout:
        for layer in self.layers:
            if layer.layer_id == int(layer_id):
                return layer
        raise KeyError(f"layer {layer_id} is not in life cycle {self.life_cycle_id}")


# ---- raw: the lossless default codec ----------------------------------------------------------------------------


class CacheLevelsRawCodecProvider:
    """Cold-page provider of the ``raw`` low format: every LOW level holds the level-0 bytes.

    The codec is KV cache manager V2's own lossless default (``create_default_kv_cache_cold_page_codec``); this
    class only hands it over where the manager asks its provider for a codec, and names the format.
    """

    low_format = RAW
    provides_cold_page_codec = True
    uses_iteration_lifecycle = False
    #: No first-N / last-N high-precision layers: the level a page lives in is its precision.
    mixed_precision_high_window = None

    def create_cold_page_codec(self, cache_config: object, **_: object) -> object:
        """The lossless default codec, as a LOW codec. Takes the provider protocol's keywords and ignores them."""
        from tensorrt_llm.runtime.kv_cache_manager_v2 import create_default_kv_cache_cold_page_codec

        return create_default_kv_cache_cold_page_codec()


def raw_page_layouts(
    native_manager: object,
    tokens_per_block: int,
    geometry: Mapping[int, tuple[int, int, int, int]],
) -> dict[int, RowPageLayout]:
    """The page the lossless default codec writes, per life cycle, with where each attention layer's rows are.

    The default codec concatenates the level-0 pools of the life cycle's pool group, in pool order
    (``coldPageCodec.cpp``, ``configureImpl``): the byte offset of a buffer inside a page is the slot bytes of
    the pools before its pool plus its offset inside the pool's slot.

    Args:
        native_manager: ``tensorrt_llm.runtime.kv_cache_manager_v2.KVCacheManager``.
        tokens_per_block: Tokens per block.
        geometry: Manager layer id -> ``(kv_factor, heads, head_dim, element bytes)`` of every attention layer
            whose rows a reader wants; other layers are listed under ``other_buffers``.

    Returns:
        Life cycle id -> its page. A layer whose K (and V) buffer is not ``heads * tokens * head_dim`` values,
        or whose V buffer does not follow its K buffer, is left out of ``layers``.
    """
    layouts: dict[int, RowPageLayout] = {}
    for desc in native_manager.pool_group_descs:
        pool_offsets, page_bytes = [], 0
        for pool in desc.pools:
            pool_offsets.append(page_bytes)
            page_bytes += int(pool.slot_bytes)
        for variant in desc.slot_desc.variants:
            buffers: dict[tuple[int, str], tuple[int, int]] = {}
            for pool_index, coalesced in enumerate(variant.coalesced_buffers):
                size = int(coalesced.single_buffer_size)
                for position, buffer_id in enumerate(coalesced.buffer_ids):
                    buffers[(int(buffer_id.layer_id), str(buffer_id.role))] = (
                        pool_offsets[pool_index] + position * size,
                        size,
                    )
            layers, staged = [], set()
            for layer_id in sorted({layer_id for layer_id, _ in buffers}):
                if layer_id not in geometry or (layer_id, KEY_ROLE) not in buffers:
                    continue
                kv_factor, heads, head_dim, element_bytes = geometry[layer_id]
                rows = tokens_per_block * heads
                offset, size = buffers[(layer_id, KEY_ROLE)]
                if size != rows * head_dim * element_bytes:
                    continue
                if kv_factor == 2 and buffers.get((layer_id, VALUE_ROLE)) != (offset + size, size):
                    continue
                layers.append(
                    RowLayerLayout(
                        layer_id=layer_id,
                        offset=offset,
                        kv_factor=kv_factor,
                        rows=rows,
                        head_dim=head_dim,
                        element_bytes=element_bytes,
                        row_bytes=head_dim * element_bytes,
                    )
                )
                staged.add((layer_id, KEY_ROLE))
                if kv_factor == 2:
                    staged.add((layer_id, VALUE_ROLE))
            life_cycle = int(variant.layer_group_id)
            layouts[life_cycle] = RowPageLayout(
                life_cycle_id=life_cycle,
                low_format=RAW,
                tokens_per_block=tokens_per_block,
                cold_page_bytes=page_bytes,
                layers=tuple(layers),
                other_buffers=tuple(
                    (layer_id, role, offset, size)
                    for (layer_id, role), (offset, size) in sorted(buffers.items())
                    if (layer_id, role) not in staged
                ),
            )
    return layouts


# ---- nvfp4_rows: main's row record, written by main's conversion kernel -----------------------------------------


@dataclass(frozen=True)
class _HotBuffer:
    """One K or V buffer of a layer at level 0."""

    base: int  # address of the buffer in slot 0
    slot_bytes: int  # the level-0 pool's slot stride
    offset: int  # where its rows start in the low-precision page


@dataclass(frozen=True)
class _CopyRun:
    """A run of level-0 buffers that is copied unchanged."""

    base: int
    slot_bytes: int
    nbytes: int
    cold_offset: int


@dataclass
class _RowCodecState:
    """State of one native codec (one KV cache manager)."""

    layer_ids: tuple[int, ...]
    tokens_per_block: int
    dtype: torch.dtype
    #: Manager layer id -> (heads, head_dim).
    geometry: dict[int, tuple[int, int]]
    layouts: tuple[RowPageLayout, ...] = ()
    #: Per layout: (layer layout, its K / V buffers at level 0) of every converted layer, and the copied runs.
    plans: tuple[
        tuple[tuple[tuple[RowLayerLayout, tuple[_HotBuffer, ...]], ...], tuple[_CopyRun, ...]], ...
    ] = ()
    #: Pages converted so far (encode, decode), for tests and logs.
    pages: list[int] = field(default_factory=lambda: [0, 0])


class CacheLevelsRowCodecProvider:
    """Cold-page provider (``native.create_python_cold_page_codec``) of the ``nvfp4_rows`` low format."""

    low_format = NVFP4_ROWS
    provides_cold_page_codec = True
    uses_iteration_lifecycle = False
    #: No first-N / last-N high-precision layers: the level a page lives in is its precision.
    mixed_precision_high_window = None
    #: KVCacheManagerV2 reads ``config.algorithm`` to tell that cold pages are lossy.
    config = SimpleNamespace(
        algorithm="quantization_for_cold_page", changes_physical_kv_length=False
    )

    def __init__(self, chunk_bytes: Optional[int] = None) -> None:
        if chunk_bytes is None:
            chunk_bytes = int(os.environ.get(CHUNK_MB_ENV, "8")) << 20
        self.chunk_bytes = max(int(chunk_bytes), 1)
        #: One entry per codec created, newest last.
        self.states: list[_RowCodecState] = []
        self._views: dict[tuple[int, int], torch.Tensor] = {}
        self._streams: dict[int, torch.cuda.Stream] = {}

    # ---- KV cache manager V2 side -------------------------------------------------------------------------------

    def create_cold_page_codec(
        self,
        cache_config: object,
        *,
        runtime_dtype: object = None,
        pp_layers: Sequence[int] = (),
        num_kv_heads_per_layer: Sequence[int] = (),
        head_dim_per_layer: Sequence[int] = (),
        is_draft: bool = False,
    ) -> Optional[object]:
        """A native codec that owns the window-less attention life cycles of full K / V (or key-only) layers.

        None (KV cache manager V2 then uses its lossless default) for a KV dtype other than FP8, BF16 or FP16,
        or when no life cycle qualifies.
        """
        from tensorrt_llm.bindings import DataType
        from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig

        if runtime_dtype not in (DataType.FP8, DataType.BF16, DataType.HALF):
            logger.info(
                f"Cache levels row codec: not used (KV dtype {runtime_dtype}); low-precision pages keep the "
                "lossless default."
            )
            return None
        dtype = binding_to_torch_dtype(runtime_dtype)
        element_bytes = torch.empty(0, dtype=dtype).element_size()
        tokens_per_block = int(cache_config.tokens_per_block)
        geometry: dict[int, tuple[int, int]] = {}
        # Layers that share a sliding window and sink share a life cycle; a life cycle is owned whole or not at
        # all (nativeColdPageCodec.cpp), so one layer the codec does not understand keeps its whole group out.
        groups: dict[tuple, list[tuple[int, bool]]] = {}
        for layer in cache_config.layers:
            if not isinstance(layer, AttentionLayerConfig):
                continue
            layer_id = int(layer.layer_id)
            heads = (
                int(num_kv_heads_per_layer[layer_id] or 0)
                if layer_id < len(num_kv_heads_per_layer)
                else 0
            )
            head_dim = (
                int(head_dim_per_layer[layer_id] or 0) if layer_id < len(head_dim_per_layer) else 0
            )
            sizes = {str(buffer.role): int(buffer.size) for buffer in layer.buffers}
            rows_bytes = tokens_per_block * heads * head_dim * element_bytes
            understood = (
                layer.sliding_window_size is None
                and heads > 0
                and head_dim > 0
                and head_dim % 16 == 0
                and sizes.get(KEY_ROLE) == rows_bytes
                and sizes.get(VALUE_ROLE, rows_bytes) == rows_bytes
                and len(sizes) == len(layer.buffers)
                and not any(
                    buffer.tokens_per_block_override is not None for buffer in layer.buffers
                )
                and not any(buffer.is_sparse for buffer in layer.buffers)
            )
            if understood:
                geometry[layer_id] = (heads, head_dim)
            group = (layer.sliding_window_size, layer.num_sink_tokens)
            groups.setdefault(group, []).append((layer_id, understood))
        layer_ids = sorted(
            layer_id
            for members in groups.values()
            if all(understood for _, understood in members)
            for layer_id, _ in members
        )
        if not layer_ids:
            logger.info(
                "Cache levels row codec: no window-less attention life cycle of full K / V layers; low-precision "
                "pages keep the lossless default."
            )
            return None
        from tensorrt_llm.bindings.internal import kv_cache_compression as native

        state = _RowCodecState(
            layer_ids=tuple(layer_ids),
            tokens_per_block=tokens_per_block,
            dtype=dtype,
            geometry={layer_id: geometry[layer_id] for layer_id in layer_ids},
        )
        self.states.append(state)
        return native.create_python_cold_page_codec(self, state)

    def configure(self, codec_state: _RowCodecState, lifecycles: Sequence[object]) -> list:
        """Lay out the page of each life cycle and publish its size."""
        from tensorrt_llm.bindings.internal import kv_cache_compression as native

        built = [self.build_layout(lifecycle, codec_state) for lifecycle in lifecycles]
        codec_state.layouts = tuple(layout for layout, _ in built)
        codec_state.plans = tuple(plan for _, plan in built)
        properties = []
        for layout in codec_state.layouts:
            lifecycle_properties = native.ColdPageLifecycleProperties()
            lifecycle_properties.cold_page_bytes = layout.cold_page_bytes
            lifecycle_properties.page_index_location = native.ColdPageIndexLocation.HOST
            properties.append(lifecycle_properties)
            hot_bytes = sum(
                layer.kv_factor * layer.rows * layer.head_dim * layer.element_bytes
                for layer in layout.layers
            ) + sum(nbytes for *_, nbytes in layout.other_buffers)
            logger.info(
                f"Cache levels row codec: life cycle {layout.life_cycle_id}: {len(layout.layers)} layers as NVFP4 "
                f"rows, {len(layout.other_buffers)} buffers copied unchanged, page {layout.cold_page_bytes} B "
                f"for {hot_bytes} B at level 0"
            )
        return properties

    @staticmethod
    def build_layout(lifecycle: object, codec_state: _RowCodecState) -> tuple[RowPageLayout, tuple]:
        """The page of one life cycle and how to convert it (see the module docstring for the page)."""
        tokens_per_block = codec_state.tokens_per_block
        element_bytes = torch.empty(0, dtype=codec_state.dtype).element_size()
        offset = 0
        layers, converted, others = [], [], []
        by_layer = {
            int(layer_id): {str(role): hot for role, hot in roles.items()}
            for layer_id, roles in lifecycle.layers.items()
        }
        for layer_id in sorted(by_layer):
            roles = by_layer[layer_id]
            heads, head_dim = codec_state.geometry[layer_id]
            rows = tokens_per_block * heads
            row_bytes = nvfp4_row_bytes(head_dim)
            data_roles = [KEY_ROLE] + ([VALUE_ROLE] if VALUE_ROLE in roles else [])
            for role in data_roles:
                if int(roles[role].raw_bytes) != rows * head_dim * element_bytes:
                    raise ValueError(
                        f"Cache levels row codec: layer {layer_id} {role} buffer holds {int(roles[role].raw_bytes)} "
                        f"bytes, expected {rows} rows x {head_dim} values x {element_bytes} B"
                    )
            layer = RowLayerLayout(
                layer_id=layer_id,
                offset=offset,
                kv_factor=len(data_roles),
                rows=rows,
                head_dim=head_dim,
                element_bytes=element_bytes,
                row_bytes=row_bytes,
            )
            layers.append(layer)
            converted.append(
                (
                    layer,
                    tuple(
                        _HotBuffer(
                            base=int(roles[role].raw_base),
                            slot_bytes=int(roles[role].raw_slot_bytes),
                            offset=offset + index * rows * row_bytes,
                        )
                        for index, role in enumerate(data_roles)
                    ),
                )
            )
            offset += len(data_roles) * rows * row_bytes
            offset = -(-offset // ROW_ALIGNMENT) * ROW_ALIGNMENT
            for role in sorted(set(roles) - set(data_roles)):
                hot = roles[role]
                others.append(
                    (layer_id, role, int(hot.raw_base), int(hot.raw_slot_bytes), int(hot.raw_bytes))
                )
        other_buffers, runs = [], []
        for layer_id, role, base, slot_bytes, nbytes in others:
            other_buffers.append((layer_id, role, offset, nbytes))
            if (
                runs
                and runs[-1].slot_bytes == slot_bytes
                and runs[-1].base + runs[-1].nbytes == base
            ):
                last = runs[-1]
                runs[-1] = _CopyRun(last.base, slot_bytes, last.nbytes + nbytes, last.cold_offset)
            else:
                runs.append(_CopyRun(base, slot_bytes, nbytes, offset))
            offset += nbytes
        layout = RowPageLayout(
            life_cycle_id=int(getattr(lifecycle, "life_cycle_id", -1)),
            low_format=NVFP4_ROWS,
            tokens_per_block=tokens_per_block,
            cold_page_bytes=-(-offset // ROW_ALIGNMENT) * ROW_ALIGNMENT,
            layers=tuple(layers),
            other_buffers=tuple(other_buffers),
        )
        return layout, (tuple(converted), tuple(runs))

    def encode_cold_pages(
        self,
        codec_state: _RowCodecState,
        lifecycle_index: int,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
    ) -> None:
        """Level-0 pages -> row pages. Each pair is ``{int32 dst cold page, int32 src hot slot}``."""
        self._convert(
            codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream, True
        )

    def decode_cold_pages(
        self,
        codec_state: _RowCodecState,
        lifecycle_index: int,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
    ) -> None:
        """Row pages -> level-0 pages. Each pair is ``{int32 dst hot slot, int32 src cold page}``."""
        self._convert(
            codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream, False
        )

    # ---- internals ----------------------------------------------------------------------------------------------

    def _convert(
        self,
        codec_state: _RowCodecState,
        lifecycle_index: int,
        cold_base: int,
        page_indices: int,
        num_pages: int,
        stream: int,
        encode: bool,
    ) -> None:
        if num_pages == 0:
            return
        from tensorrt_llm._torch.attention.kernels.blackwell.mixed_precision_kv import (
            convert_mixed_precision_kv,
        )
        from tensorrt_llm.bindings import DataType

        layout = codec_state.layouts[lifecycle_index]
        converted, runs = codec_state.plans[lifecycle_index]
        # KV cache manager V2's host array is valid only during the call.
        pairs = np.empty((num_pages, 2), dtype=np.int32)
        ctypes.memmove(pairs.ctypes.data, page_indices, 8 * num_pages)
        dst, src = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
        cold_pages, hot_slots = (dst, src) if encode else (src, dst)
        num_cold, num_hot = int(cold_pages.max()) + 1, int(hot_slots.max()) + 1
        page_bytes = layout.cold_page_bytes
        with torch.cuda.stream(self._stream(stream)):
            # The cold base is a pool for a GPU or host level and a staging buffer for a disk level: not cached.
            cold_bytes = convert_to_torch_tensor(
                TensorWrapper(cold_base, torch.uint8, [num_cold * page_bytes])
            )
            cold = cold_bytes.view(num_cold, page_bytes)
            device = cold.device
            all_cold = torch.from_numpy(cold_pages).to(device)
            all_hot = torch.from_numpy(hot_slots).to(device)
            for layer, buffers in converted:
                hot_bytes = layer.rows * layer.head_dim * layer.element_bytes
                chunk = max(1, min(self.chunk_bytes // hot_bytes, _MAX_PAGES_PER_LAUNCH))
                for buffer in buffers:
                    hot_run = self._view(buffer.base, buffer.slot_bytes, num_hot)[:, :hot_bytes]
                    # The buffer's rows in every cold page: [page, 1, row, 1, row bytes], strided by the page.
                    low = torch.as_strided(
                        cold_bytes,
                        (num_cold, 1, layer.rows, 1, layer.row_bytes),
                        (
                            page_bytes,
                            layer.rows * layer.row_bytes,
                            layer.row_bytes,
                            layer.row_bytes,
                            1,
                        ),
                        buffer.offset,
                    )
                    for start in range(0, num_pages, chunk):
                        cold_index = all_cold[start : start + chunk]
                        hot_index = all_hot[start : start + chunk]
                        count = int(cold_index.shape[0])
                        # One "request" of one page per pair: the kernel's page tables name the cold page, its
                        # staging side is a contiguous copy of the level-0 rows.
                        tables = torch.full((2, count, 1), -1, dtype=torch.int32, device=device)
                        tables[0, :, 0] = cold_index
                        lengths = torch.zeros((2, count), dtype=torch.int32, device=device)
                        rows = torch.empty(
                            (count, 1, layer.rows, 1, layer.head_dim),
                            dtype=codec_state.dtype,
                            device=device,
                        )
                        if encode:
                            rows.view(torch.uint8).view(count, hot_bytes).copy_(hot_run[hot_index])
                            if layer.row_bytes * 16 != layer.head_dim * 9:
                                # The record's padding bytes are not written by the kernel.
                                low[cold_index] = 0
                            lengths[1].fill_(layer.rows)
                        else:
                            lengths.fill_(layer.rows)
                        convert_mixed_precision_kv(
                            encode,
                            layer.rows,
                            rows,
                            low,
                            rows,  # the high pool: no block has a page there (table row 1 is -1)
                            tables,
                            lengths,
                            "NHD",
                            low_dtype=DataType.NVFP4,
                        )
                        if not encode:
                            hot_run[hot_index] = rows.view(torch.uint8).view(count, hot_bytes)
            for run in runs:
                hot_run = self._view(run.base, run.slot_bytes, num_hot)[:, : run.nbytes]
                cold_run = cold[:, run.cold_offset : run.cold_offset + run.nbytes]
                if encode:
                    cold_run[all_cold] = hot_run[all_hot]
                else:
                    hot_run[all_hot] = cold_run[all_cold]
        codec_state.pages[0 if encode else 1] += num_pages

    def _view(self, base: int, slot_bytes: int, num_slots: int) -> torch.Tensor:
        """``[slots, slot_bytes]`` uint8 view of a level-0 pool from ``base`` on, covering at least ``num_slots``."""
        view = self._views.get((base, slot_bytes))
        if view is None or view.shape[0] < num_slots:
            view = convert_to_torch_tensor(
                TensorWrapper(base, torch.uint8, [num_slots, slot_bytes])
            )
            self._views[(base, slot_bytes)] = view
        return view

    def _stream(self, stream: int) -> torch.cuda.Stream:
        if not stream:
            return torch.cuda.default_stream()
        external = self._streams.get(stream)
        if external is None:
            external = self._streams[stream] = torch.cuda.ExternalStream(stream)
        return external


# ---- what a reader needs ----------------------------------------------------------------------------------------


def row_page_layouts(
    native_manager: object,
    codec_provider: object,
    tokens_per_block: int,
    geometry: Mapping[int, tuple[int, int, int, int]],
) -> dict[int, RowPageLayout]:
    """Life cycle id -> the low-precision page of this manager, for the provider it was built with.

    Args:
        native_manager: The native KV cache manager.
        codec_provider: :class:`CacheLevelsRawCodecProvider` or :class:`CacheLevelsRowCodecProvider`.
        tokens_per_block: Tokens per block.
        geometry: Manager layer id -> ``(kv_factor, heads, head_dim, element bytes)`` (used by ``raw``).

    Raises:
        ValueError: The provider is neither of the two, or holds no page layout for this manager.
    """
    low_format = getattr(codec_provider, "low_format", None)
    if low_format == RAW:
        return raw_page_layouts(native_manager, tokens_per_block, geometry)
    if low_format != NVFP4_ROWS:
        raise ValueError(
            f"Cache levels staging: the codec provider {type(codec_provider).__name__} writes neither "
            f"{RAW!r} nor {NVFP4_ROWS!r} pages"
        )
    # The provider keeps one state per codec it created (the estimation build, a rebuilt manager); this
    # manager's is the newest whose layers are in the life cycles it names.
    for state in reversed(codec_provider.states):
        layouts = {}
        for layout in state.layouts:
            try:
                groups = {
                    int(native_manager.get_layer_group_id(layer.layer_id))
                    for layer in layout.layers
                }
            except Exception:  # a layout of another manager
                groups = set()
            if len(groups) == 1:
                layouts[groups.pop()] = layout
        if layouts and len(layouts) == len(state.layouts):
            return layouts
    raise ValueError(
        "Cache levels staging: the row codec provider holds no page layout for this manager"
    )


def create_row_codec_provider(low_format: str) -> object:
    """The provider of a low format by name (``raw`` or ``nvfp4_rows``)."""
    if low_format == RAW:
        return CacheLevelsRawCodecProvider()
    if low_format == NVFP4_ROWS:
        return CacheLevelsRowCodecProvider()
    raise ValueError(
        f"Cache levels: unknown dense low format {low_format!r}; expected {RAW!r} or {NVFP4_ROWS!r}"
    )
