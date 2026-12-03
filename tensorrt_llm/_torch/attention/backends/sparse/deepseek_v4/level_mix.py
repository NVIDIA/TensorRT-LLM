# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the DeepSeek-V4 read path over two GPU cache levels.

A block of a request's compressed history (the life cycle without a sliding window: the ``COMPRESS`` rows of the
ratio-4 and ratio-128 layers and the ``INDEXER_COMPRESS`` keys of the ratio-4 layers) lives in exactly one level:

- level 0: FP8 rows of 512 bytes, every buffer in its own pool; new rows are written here;
- the read-in-place level (level 1): one page per block, written by the DeepSeek-V4 record codec
  (``kv_cache_compression/level_mix_dsv4_record_codec.py``): 288-byte NVFP4 records of the compressed rows, then
  the indexer keys unchanged.

Nothing is moved in order to be read. Two connections (``TRTLLM_KV_LEVEL_MIX_READ``, ``level_mix_read.py``; the
reader of the manager decides once, when it is attached, which one its metadata take):

``convert`` (THE DEFAULT, and the fallback: the kernels are unchanged)
  - attention: every selected compressed row gets one row of an FP8 scratch after top-k. A row whose block is in
    level 0 is copied from its FP8 row, a row whose block is in level 1 is dequantized from its record, by one
    Triton kernel that takes both page tables. Attention reads the scratch, as it does for an NVFP4 compressed
    cache (PrimTS declines the compressed layers' generation; TRTLLM-Gen reads the scratch).
  - indexer: the hooks of the shared DSA indexer score (generation) or gather (prefill) the keys once per level
    and merge the two results by the level each block is in.

``direct`` (on request: what this family's own kernel offers)
  - attention, generation: PrimTS reads every row where it lies, from TWO pools through TWO index lists: its
    primary source is FP8 (the sliding-window rows and the compressed rows of level-0 blocks), its extra source
    NVFP4 (the records of read-in-place blocks); one kernel (``two_source_indices``) splits the selection into
    the two index lists and no row is copied or dequantized outside the attention kernel. That needs the
    sliding-window pool and the compressed pool on one row lattice
    (``PrimsTSSparseMlaFmha.two_level_sources``); where they are not, the step takes ``convert``'s scratch (as
    PrimTS's FP8 extra pool) and says why once. A family-private choice inside ``direct``:
    ``TRTLLM_KV_LEVEL_MIX_PRIMS_TS_RECORDS=0`` (read when the reader is attached; default 1) always takes the
    scratch as PrimTS's extra pool: the kernel of the switch-off run, measured faster than the two-pool read.
  - attention, prefill: as ``convert``.
  - indexer, generation: one pass over a view of both levels when their pools fit one page lattice
    (``sparse/dsa/level_mix.py``); else one pass per level with the merge mask computed once per step.

The sliding-window caches and the compressor state are never read here: KV cache manager V2 keeps a life cycle
with a sliding window in level 0 (``StorageManager::_inPlaceLockLevel``).

Everything hangs off ``DeepseekV4TrtllmAttentionMetadata.level_mix`` (a :class:`Dsv4LevelMixBatch`), which is None
unless the cache manager has a read-in-place level, that is unless it carries a :class:`Dsv4LevelMixRead` (a
``LevelMixReader`` of kind "gather": the manager's ``level_mix_reader``). What the state decides it takes from
that reader; nothing here reads a process-wide variable in a step.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Mapping, Optional

import numpy as np
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
)
from tensorrt_llm._torch.kv_cache_compression.level_mix_dsv4_record_codec import (
    COMPRESS_ROLE,
    INDEXER_ROLE,
    RECORD_BYTES,
    RECORD_SCALE_OFFSET,
    ROW_DIM,
    Dsv4RecordPageLayout,
    decode_dsv4_records,
    dsv4_codec_states,
)
from tensorrt_llm._torch.kv_cache_compression.level_mix_record_codec import LEVEL_MIX_ENV
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import (
    KIND_GATHER,
    LEVEL_MIX_CHECK_ENV,
    READ_CONVERT,
    READ_DIRECT,
    LevelMixReader,
    _OneLayerGroup,
    check_step_tables,
    nvfp4_decode_table,
)
from tensorrt_llm._utils import prefer_pinned

from ..dsa.level_mix import LevelMixBatch, _log_once
from ..offload import NVFP4_SCRATCH_TAIL_ROWS
from .params import DEEPSEEK_V4_SPARSE_RATIO, DeepseekV4AttentionType

if TYPE_CHECKING:
    from ...trtllm import TrtllmAttention
    from ..dsa.indexer import Indexer
    from .cache_manager import DeepseekV4CacheManager
    from .metadata import DeepseekV4TrtllmAttentionMetadata

__all__ = [
    "Dsv4LevelMixBatch",
    "Dsv4LevelMixLayout",
    "Dsv4LevelMixRead",
    "attach_dsv4_level_mix_read",
    "build_dsv4_read_layout",
    "dsv4_level_mix_unsupported_reasons",
    "gather_two_level_rows",
    "two_source_indices",
]

# LEVEL_MIX_CHECK_ENV (``level_mix_read.py``; the name stays importable from here): any value other than "", "0"
# or "off" adds checks that synchronize the device: every selected row must have exactly one source, and a sample
# of the rows handed to attention is compared, byte for byte, with a reference read through the request's own
# page tables (``Dsv4LevelMixBatch._check_rows``). Steps replayed from a CUDA graph run no Python and are NOT
# checked. The host-side checks of the page tables are always on. Read by the reader when it is attached.
#: Rows compared with the reference per gather call (one layer of one step) in check mode.
CHECK_SAMPLE_ROWS = 16
#: A family-private choice inside ``direct``, read when the reader is attached. "0": PrimTS does not read the
#: records of the read-in-place level in its kernel; it takes the gather's scratch as its FP8 extra pool (the
#: kernel of the switch-off run). Default "1": ``direct`` hands PrimTS two pools and two index lists.
PRIMS_TS_RECORDS_ENV = "TRTLLM_KV_LEVEL_MIX_PRIMS_TS_RECORDS"
#: Page index of a block that has no page in a level.
NO_PAGE = -1

_GATHER_BLOCK_ITEMS = 4
#: Rows the prefill scratch keeps behind its last numbered row, beyond the tail of one KV tile. The sparse MLA
#: FMHA takes a query row's selection four rows at a time and reads up to 130 rows behind the last row the
#: selection names (measured with the scratch at the end of a device mapping: 127 rows, plus the rows that
#: fill the selection's last group of four), not the 128 the tail stands for. The prefill scratch numbers the
#: rows of all requests of a step densely, so a selection can end at its last row, and up to two rows are then
#: missing (one with two prompts in one prefill step of DeepSeek-V4-Flash: a CUDA illegal memory access
#: whenever the allocator had put the scratch at the end of a segment).
_FMHA_SELECTION_PAD_ROWS = 4


# ---- where things are in the read-in-place level ----------------------------------------------------------------


@dataclass(frozen=True)
class Dsv4LevelMixLayout(_OneLayerGroup):
    """Where a reader finds things in the read-in-place level. Fixed for the life of a manager."""

    level: int  # cache level that is read in place
    layer_group_id: int  # the layer group (life cycle) of the compressed history
    tokens_per_block: int
    pool_base: int  # address of slot 0 of the level's pool
    page_bytes: int  # bytes from one slot to the next (one page of the codec)
    num_slots: int
    #: Records per page (``page_bytes // 288``), for a reader that takes record rows counted from the pool base.
    rows_per_page: int
    #: Manager layer id -> byte offset, inside a page, of the layer's first 288-byte record.
    record_offsets: Mapping[int, int]
    #: Manager layer id -> compressed rows per block (``tokens_per_block // compression ratio``).
    rows_per_block: Mapping[int, int]
    #: (manager layer id, role) -> (byte offset inside a page, bytes) of a buffer the codec copies unchanged.
    buffer_offsets: Mapping[tuple[int, str], tuple[int, int]]

    def record_address(self, slot: int, layer_id: int, row: int = 0) -> int:
        """Address of the record of compressed row ``row`` (inside its block) of ``layer_id`` in slot ``slot``."""
        return (
            self.pool_base
            + slot * self.page_bytes
            + self.record_offsets[int(layer_id)]
            + row * RECORD_BYTES
        )


def build_dsv4_read_layout(
    native_manager: object, record_layout: Dsv4RecordPageLayout
) -> Dsv4LevelMixLayout:
    """Combine the codec's page layout with where the native manager put the read-in-place pool.

    Args:
        native_manager: ``tensorrt_llm.runtime.kv_cache_manager_v2.KVCacheManager`` built with a GPU tier that has
            ``read_in_place=True`` and with the DeepSeek-V4 record codec.
        record_layout: The page the codec writes for the compressed history's life cycle.

    Raises:
        ValueError: The manager and the codec disagree, or a reader could not address the pool.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    level = native_manager.read_in_place_level
    if level is None:
        raise ValueError("Level-mix read: the KV cache manager has no read-in-place cache level")
    level = int(level)
    layers = [layer_id for layer_id, _, _ in record_layout.compress_layers]
    groups = {int(native_manager.get_layer_group_id(layer_id)) for layer_id in layers}
    if len(groups) != 1:
        raise ValueError(
            f"Level-mix read: the compressed layers are in several layer groups {sorted(groups)}"
        )
    layer_group_id = groups.pop()
    page_bytes = int(native_manager.get_in_place_page_bytes(layer_group_id))
    if page_bytes != record_layout.cold_page_bytes:
        raise ValueError(
            f"Level-mix read: the read-in-place level holds pages of {page_bytes} bytes but the DeepSeek-V4 "
            f"record codec writes {record_layout.cold_page_bytes} bytes for layer group {layer_group_id}"
        )
    pool_base = int(native_manager.get_in_place_pool_base_address(layer_group_id))
    if page_bytes % RECORD_BYTES or page_bytes % 16 or pool_base % 16:
        raise ValueError(
            f"Level-mix read: page of {page_bytes} bytes at {pool_base:#x} is not a whole number of "
            f"{RECORD_BYTES}-byte records on a 16-byte boundary"
        )
    pool_group = native_manager.get_life_cycle_pool_group_indices(CacheLevel(level))[layer_group_id]
    num_slots = int(native_manager.get_storage_statistics(CacheLevel(level))[pool_group].total)
    return Dsv4LevelMixLayout(
        level=level,
        layer_group_id=layer_group_id,
        tokens_per_block=record_layout.tokens_per_block,
        pool_base=pool_base,
        page_bytes=page_bytes,
        num_slots=num_slots,
        rows_per_page=page_bytes // RECORD_BYTES,
        record_offsets={
            int(layer_id): int(offset) for layer_id, _, offset in record_layout.compress_layers
        },
        rows_per_block={
            int(layer_id): int(rows) for layer_id, rows, _ in record_layout.compress_layers
        },
        buffer_offsets={
            (int(layer_id), str(role)): (int(offset), int(nbytes))
            for layer_id, role, offset, nbytes in record_layout.other_buffers
        },
    )


#: The (E2M1 nibble, E4M3 scale byte) -> FP8 byte table of both record formats.
decode_table = nvfp4_decode_table


class Dsv4LevelMixRead(LevelMixReader):
    """The reader of DeepSeek-V4: 288-byte NVFP4 records of the compressed rows at gpu.lo.

    Piece "gather": after top-k the selected compressed rows are copied (level 0) or dequantized (gpu.lo) into
    an FP8 scratch (``convert``); on request (``direct``) PrimTS reads two pools through two index lists. The
    per-metadata state is :class:`Dsv4LevelMixBatch`. ``page_tables``, ``pool_bytes``, ``read_taken`` and
    ``read_counts`` are the base class's.
    """

    kind = KIND_GATHER
    connections = frozenset({READ_CONVERT, READ_DIRECT})

    def __init__(
        self, layout: Dsv4LevelMixLayout, kv_cache_of: Optional[Callable[[int], object]] = None
    ) -> None:
        """
        Args:
            layout: Where things are in the read-in-place level.
            kv_cache_of: Request id -> the request's native KV cache, or None for an unknown request.
        """
        super().__init__(layout, kv_cache_of)
        self._views: dict[tuple[int, str, int], torch.Tensor] = {}
        self._level0_rows: dict[int, torch.Tensor] = {}
        self._decode_tables: dict[torch.device, torch.Tensor] = {}

    def decide_from_environment(self) -> None:
        """The base class's decisions, and the family-private choice inside ``direct``: whether PrimTS reads
        the records in its kernel (two pools, two index lists; the default) or takes the gather's scratch as
        its FP8 extra pool (:data:`PRIMS_TS_RECORDS_ENV` = 0)."""
        super().decide_from_environment()
        #: Whether a ``direct`` read hands PrimTS the read-in-place pool as its second (NVFP4) source.
        self.prims_ts_records: bool = (
            self.read_mode == READ_DIRECT and os.environ.get(PRIMS_TS_RECORDS_ENV, "1").strip() != "0"
        )

    def manager_layer_ids(self, layer_idx: int) -> tuple:
        """The manager's layer ids of a (model) layer. ``DeepseekV4CacheManager`` keeps one manager layer per
        (model layer, attention type): the sliding window, the compressed rows, the indexer keys
        (``_layer_attn_to_layer_id``); ``manager.layer_offsets`` names only one of them. So a layer whose
        compressed rows are records of the gpu.lo page is read there (``reads_layer``), and a layer without
        compression (ratio 1: a sliding window only) is not."""
        by_attention = getattr(self.manager, "_layer_attn_to_layer_id", None)
        if not by_attention:
            return super().manager_layer_ids(layer_idx)
        own = {int(layer_id) for (layer, _attn), layer_id in by_attention.items() if int(layer) == int(layer_idx)}
        return tuple(sorted(own))

    def num_blocks(self, request_id: int) -> int:
        """Blocks the request's KV cache holds; 0 for a request the manager does not know."""
        kv_cache = self.kv_cache_of(request_id)
        return 0 if kv_cache is None else int(kv_cache.num_blocks)

    def block_slots(self, request_id: int) -> tuple[np.ndarray, np.ndarray]:
        """The request's own page tables, read from its native KV cache now: per block its slot in level 0 and
        in the read-in-place level (-1 where the block is not in that level)."""
        kv_cache = self.kv_cache_of(request_id)
        group = self.layout.layer_group_id
        count = int(kv_cache.num_blocks)
        level0 = np.frombuffer(kv_cache.get_base_page_indices(group), dtype=np.int32, count=count)
        return level0, np.asarray(kv_cache.get_in_place_page_indices(group)[:count])

    def buffer_view(self, layer_id: int, role: str, row_bytes: int) -> torch.Tensor:
        """A buffer the codec copies unchanged, seen in place: ``[slots, rows per block, 1, row_bytes]`` uint8.

        The view is strided: slot ``s`` starts ``s * page_bytes`` after slot 0, so only readers that honour the
        stride of dimension 0 may take it. It has the shape of the level-0 view of that buffer.
        """
        key = (int(layer_id), str(role), int(row_bytes))
        view = self._views.get(key)
        if view is None:
            layout = self.layout
            offset, nbytes = layout.buffer_offsets[key[:2]]
            if nbytes % row_bytes:
                raise ValueError(
                    f"Level-mix read: buffer {role!r} of layer {layer_id} holds {nbytes} bytes per page, not "
                    f"whole rows of {row_bytes} bytes"
                )
            view = self._views[key] = torch.as_strided(
                self.pool_bytes(),
                (layout.num_slots, nbytes // row_bytes, 1, row_bytes),
                (layout.page_bytes, row_bytes, row_bytes, 1),
                offset,
            )
        return view

    def level0_rows(self, manager: "DeepseekV4CacheManager", layer_idx: int) -> torch.Tensor:
        """The layer's level-0 compressed rows as ``[rows, 512]`` uint8, rooted at the layer's own buffer.

        Row of compressed position ``p`` of a block whose (scaled) page index is ``page``:
        ``page * rows_per_block + p % rows_per_block``, the arithmetic of ``deepseek_v4_local_to_global_indices``.
        """
        view = self._level0_rows.get(layer_idx)
        if view is None:
            buffer = manager.get_buffers(layer_idx, DeepseekV4AttentionType.COMPRESS)
            if buffer.shape[-1] != ROW_DIM or buffer.element_size() != 1:
                raise NotImplementedError(
                    f"Level-mix read needs FP8 compressed rows of {ROW_DIM} bytes in level 0, got "
                    f"{tuple(buffer.shape)} {buffer.dtype}"
                )
            view = self._level0_rows[layer_idx] = buffer.view(torch.uint8).view(-1, ROW_DIM)
        return view

    def decode_table(self, device: torch.device) -> torch.Tensor:
        table = self._decode_tables.get(device)
        if table is None:
            table = self._decode_tables[device] = decode_table(device)
        return table

    def release(self) -> None:
        """Drop the views of the pools; call before the manager frees them."""
        super().release()
        self._views.clear()
        self._level0_rows.clear()


def _find_record_layout(
    native: object, codec_provider: Optional[object]
) -> Optional[Dsv4RecordPageLayout]:
    """The page layout the DeepSeek-V4 record codec wrote for this native manager, or None."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import PageIndexMode

    # Every codec this process created, then (newest) the ones of the given provider: the executor's provider
    # keeps the DeepSeek-V4 format on itself (level_mix_dsv4_record_codec.py).
    states = dsv4_codec_states()
    if codec_provider is not None:
        states += list(getattr(getattr(codec_provider, "dsv4", codec_provider), "states", None) or [])
    by_size, by_address = [], []
    for state in states:
        for layout in state.layouts:
            if not isinstance(layout, Dsv4RecordPageLayout):
                continue
            try:
                layer_id, hot_base, _ = layout.hot_buffers[0]
                group = int(native.get_layer_group_id(layer_id))
                if int(native.get_in_place_page_bytes(group)) != layout.cold_page_bytes:
                    continue
                by_size.append(layout)
                if hot_base == int(
                    native.get_mem_pool_base_address(layer_id, COMPRESS_ROLE, PageIndexMode.SHARED)
                ):
                    by_address.append(layout)
            except Exception:  # a layout of another manager: its layers are not this manager's
                continue
    # A manager may build its native object more than once; the newest codec whose level-0 buffers are this
    # manager's is the one in use.
    matches = by_address or by_size
    return matches[-1] if matches else None


def attach_dsv4_level_mix_read(
    manager: object, codec_provider: Optional[object] = None
) -> Optional[Dsv4LevelMixRead]:
    """Give a DeepSeek-V4 KV cache manager its :class:`Dsv4LevelMixRead`, when it has a read-in-place level.

    Called once, by the level-mix runtime of the manager (``manager.attach_level_mix_reader``), which decided
    from the manager's OWN switch that it has a low GPU level. It asks the manager and never the process: a
    manager that has a read-in-place level gets its reader whatever ``TRTLLM_KV_LEVEL_MIX`` says at this
    moment. Does nothing and returns None when the manager has no read-in-place level, or when the DeepSeek-V4
    record codec holds no page layout for the manager (its level 1 is then not readable in place by this
    module; the lookup ``level_mix_read.get_level_mix_reader`` then raises for it).

    Args:
        manager: The ``DeepseekV4CacheManager`` (its ``impl`` is the native manager, ``kv_cache_map`` the
            requests' native KV caches).
        codec_provider: The cold-page codec provider the manager was built with; without it the layout is looked
            up among the codecs this process created.
    """
    native = manager.impl
    if getattr(native, "read_in_place_level", None) is None:
        return None
    record_layout = _find_record_layout(native, codec_provider)
    if record_layout is None:
        return None
    reader = Dsv4LevelMixRead(
        build_dsv4_read_layout(native, record_layout),
        lambda request_id: manager.kv_cache_map.get(request_id),
    )
    reader.attach(manager)
    return reader


def dsv4_level_mix_unsupported_reasons(manager: object) -> list[str]:
    """Why a ``DeepseekV4CacheManager`` cannot keep its compressed history in a read-in-place level (empty = it can).

    For the code that decides, while the manager is built, whether it gets the second GPU level.
    """
    from tensorrt_llm.bindings import DataType

    reasons = []
    if getattr(manager, "_use_nvfp4_compress", False):
        reasons.append("the compressed cache of level 0 is already NVFP4 (kv dtype nvfp4); level 0 must be FP8")
    elif manager.dtype != DataType.FP8:
        reasons.append(f"the KV cache dtype is {manager.dtype}; level 0 must be FP8")
    if getattr(manager, "use_fp8_ds_mla", False):
        reasons.append(
            "kv_cache_config.dtype='fp8_ds_mla': the footer-scale page (584 bytes per row, scales in the page "
            "footer) is not the 512-byte FP8 row the record codec converts"
        )
    if getattr(manager, "_enable_kv_cache_offload", False):
        reasons.append("sparse KV cache offload (the ratio-4 compressed rows are a sparse buffer)")
    if getattr(manager, "mixed_precision_high_layers", None):
        reasons.append("today's mixed-precision KV (a high-precision layer per compressed layer)")
    return reasons


# ---- the row gather ---------------------------------------------------------------------------------------------


@triton.jit
def _gather_two_level_rows_kernel(
    request_ptr,
    position_ptr,
    out_row_ptr,
    out_index_ptr,
    source_ptr,
    table0_ptr,
    table0_stride,
    table1_ptr,
    table1_stride,
    num_requests,
    max_blocks,
    level0_ptr,
    level0_rows,
    level1_ptr,
    level1_slots,
    level1_page_bytes,
    level1_record_offset,
    decode_table_ptr,
    scratch_ptr,
    scratch_rows,
    num_items,
    items_per_request_row,
    count_ptr,
    ROWS_PER_BLOCK: tl.constexpr,
    EXPLICIT_OUT_ROW: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    RECORD: tl.constexpr,
    SCALE_OFFSET: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One program per BLOCK_N items: fill the item's scratch row from the level its block is in.

    Item ``i`` is compressed position ``position[i]`` of batch request ``request[i // items_per_request_row]``.
    Level 0: the 512 FP8 bytes of the row. Level 1: the 288-byte record, value by value through the
    (nibble, scale) -> FP8 byte table. ``out_index[i]`` gets the scratch row or -1, ``source[i]`` the level or -1.
    """
    items = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    in_range = items < num_items
    request = tl.load(request_ptr + items // items_per_request_row, mask=in_range, other=-1)
    position = tl.load(position_ptr + items, mask=in_range, other=-1)
    if EXPLICIT_OUT_ROW:
        out_row = tl.load(out_row_ptr + items, mask=in_range, other=-1)
    else:
        out_row = items
    block = position // ROWS_PER_BLOCK
    offset = (position % ROWS_PER_BLOCK).to(tl.int64)
    valid = in_range & (request >= 0) & (request < num_requests) & (position >= 0)
    valid = valid & (block < max_blocks) & (out_row >= 0) & (out_row < scratch_rows)
    page0 = tl.load(table0_ptr + request * table0_stride + block, mask=valid, other=-1)
    page1 = tl.load(table1_ptr + request * table1_stride + block, mask=valid, other=-1)
    row0 = page0.to(tl.int64) * ROWS_PER_BLOCK + offset
    in0 = valid & (page0 >= 0) & (row0 < level0_rows)
    in1 = valid & (page0 < 0) & (page1 >= 0) & (page1 < level1_slots)

    cols = tl.arange(0, ROW_WIDTH)
    dst = out_row.to(tl.int64)[:, None] * ROW_WIDTH + cols[None, :]
    mask0 = in0[:, None] & (cols < ROW_WIDTH)[None, :]
    row_bytes = tl.load(level0_ptr + row0[:, None] * ROW_WIDTH + cols[None, :], mask=mask0)
    tl.store(scratch_ptr + dst, row_bytes, mask=mask0)

    mask1 = in1[:, None] & (cols < ROW_WIDTH)[None, :]
    record = page1.to(tl.int64) * level1_page_bytes + level1_record_offset + offset * RECORD
    packed = tl.load(level1_ptr + record[:, None] + (cols // 2)[None, :], mask=mask1, other=0)
    nibble = (packed.to(tl.int32) >> ((cols % 2) * 4)[None, :]) & 0xF
    scale = tl.load(
        level1_ptr + record[:, None] + SCALE_OFFSET + (cols // 16)[None, :], mask=mask1, other=0
    )
    value = tl.load(decode_table_ptr + nibble * 256 + scale.to(tl.int32), mask=mask1, other=0)
    tl.store(scratch_ptr + dst, value, mask=mask1)

    tl.store(out_index_ptr + items, tl.where(in0 | in1, out_row, -1), mask=in_range)
    tl.store(source_ptr + items, tl.where(in0, 0, tl.where(in1, 1, -1)), mask=in_range)
    # count[0] / count[1] grow by the scratch rows filled from level 0 / the read-in-place level.
    counted = in0 | in1
    tl.atomic_add(count_ptr + tl.where(in0, 0, 1), counted.to(tl.int64), mask=counted)


def gather_two_level_rows(
    requests: torch.Tensor,
    positions: torch.Tensor,
    out_rows: Optional[torch.Tensor],
    table0: torch.Tensor,
    table1: torch.Tensor,
    level0: torch.Tensor,
    level1: torch.Tensor,
    level1_slots: int,
    level1_page_bytes: int,
    level1_record_offset: int,
    table: torch.Tensor,
    scratch: torch.Tensor,
    rows_per_block: int,
    counts: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill scratch rows with compressed rows, each read from the GPU cache level its block is in.

    Args:
        requests: ``[n // k]`` int32: the batch row of the request of each group of ``k`` items.
        positions: ``[n]`` int32: the compressed row position inside the request, -1 to skip the item.
        out_rows: ``[n]`` int32 scratch row of each item (-1 to skip), or None: item ``i`` fills scratch row ``i``.
        table0: ``[requests, blocks]`` int32: the (scaled) level-0 page index of each block, negative if the
            block is not in level 0.
        table1: ``[requests, blocks]`` int32: the block's slot in the read-in-place level, -1 if not there.
        level0: ``[rows, 512]`` uint8: the layer's level-0 rows (:meth:`Dsv4LevelMixRead.level0_rows`).
        level1: ``[slots * page_bytes]`` uint8: the read-in-place pool.
        level1_slots: Slots of the read-in-place pool.
        level1_page_bytes: Bytes from one slot to the next.
        level1_record_offset: Byte offset, inside a page, of the layer's first record.
        table: :func:`decode_table` on the device.
        scratch: At least ``max(out row) + 1`` rows of 512 one-byte elements.
        rows_per_block: Compressed rows of one block of this layer.
        counts: ``[2]`` int64, or None: grows by the scratch rows filled from level 0 and from the
            read-in-place level.

    Returns:
        ``out_index`` ``[n]`` int32: the scratch row an item filled, -1 if it has no row in either level (or was
        skipped); ``source`` ``[n]`` int32: 0 or 1 for the level the row came from, -1 for none.
    """
    num_items = positions.numel()
    out_index = torch.empty(num_items, dtype=torch.int32, device=positions.device)
    source = torch.empty(num_items, dtype=torch.int32, device=positions.device)
    if num_items == 0:
        return out_index, source
    assert requests.dtype == positions.dtype == table0.dtype == table1.dtype == torch.int32
    assert positions.is_contiguous() and requests.is_contiguous() and num_items % requests.numel() == 0
    assert table0.stride(1) == 1 and table1.stride(1) == 1 and table0.shape == table1.shape
    assert level0.dtype == level1.dtype == table.dtype == torch.uint8 and level0.shape[-1] == ROW_DIM
    assert scratch.element_size() == 1 and scratch.is_contiguous()
    scratch_bytes = scratch.view(torch.uint8)
    _gather_two_level_rows_kernel[(triton.cdiv(num_items, _GATHER_BLOCK_ITEMS),)](
        requests,
        positions,
        out_rows if out_rows is not None else positions,
        out_index,
        source,
        table0,
        table0.stride(0),
        table1,
        table1.stride(0),
        table0.shape[0],
        table0.shape[1],
        level0,
        level0.shape[0],
        level1,
        level1_slots,
        level1_page_bytes,
        level1_record_offset,
        table,
        scratch_bytes,
        scratch_bytes.numel() // ROW_DIM,
        num_items,
        num_items // requests.numel(),
        counts if counts is not None else torch.zeros(2, dtype=torch.int64, device=positions.device),
        ROWS_PER_BLOCK=rows_per_block,
        EXPLICIT_OUT_ROW=out_rows is not None,
        ROW_WIDTH=ROW_DIM,
        RECORD=RECORD_BYTES,
        SCALE_OFFSET=RECORD_SCALE_OFFSET,
        BLOCK_N=_GATHER_BLOCK_ITEMS,
    )
    return out_index, source


@triton.jit
def _two_source_indices_kernel(
    request_ptr,
    position_ptr,
    global_ptr,
    global_stride,
    primary_ptr,
    extra_ptr,
    window_len_ptr,
    primary_len_ptr,
    extra_len_ptr,
    count_ptr,
    table0_ptr,
    table0_stride,
    table1_ptr,
    table1_stride,
    num_requests,
    max_blocks,
    width,
    window,
    swa_bias,
    level0_bias,
    level1_page_rows,
    level1_row_offset,
    level1_records,
    ROWS_PER_BLOCK: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One program per query row: split the row's selection into two gap-free index lists.

    The row's ``window + width`` global indices are its sliding-window rows (the first ``window_len`` of the
    ``window`` columns) and, per selected compressed position ``position[k]``, that position's level-0 row.

    - ``primary`` (FP8 rows): the live sliding-window rows plus ``swa_bias``, then, in selection order, the
      compressed rows of level-0 blocks plus ``level0_bias``; ``primary_len`` of them, -1 after.
    - ``extra`` (NVFP4 records): in selection order, the records of the compressed rows of read-in-place blocks
      (``slot * level1_page_rows + level1_row_offset + row in block``, counted from the pool base);
      ``extra_len`` of them, -1 after.

    ``count[0]`` / ``count[1]`` grow by the compressed rows read from level 0 / the read-in-place level.
    Each entry of ``primary`` and ``extra`` is stored by exactly one thread of the program.
    """
    row = tl.program_id(0).to(tl.int64)
    request = tl.load(request_ptr + row)
    window_len = tl.load(window_len_ptr + row)
    primary_row = primary_ptr + row * (window + width)

    # The selected compressed rows, by the level of their block.
    cols = tl.arange(0, BLOCK_K)
    in_row = cols < width
    position = tl.load(position_ptr + row * width + cols, mask=in_row, other=-1)
    index = tl.load(global_ptr + row * global_stride + window + cols, mask=in_row, other=-1)
    block = position // ROWS_PER_BLOCK
    offset = (position % ROWS_PER_BLOCK).to(tl.int64)
    valid = in_row & (position >= 0) & (block < max_blocks)
    valid = valid & (request >= 0) & (request < num_requests)
    request64 = request.to(tl.int64)
    page0 = tl.load(table0_ptr + request64 * table0_stride + block, mask=valid, other=-1)
    page1 = tl.load(table1_ptr + request64 * table1_stride + block, mask=valid, other=-1)
    in0 = valid & (page0 >= 0) & (index >= 0)
    record = page1.to(tl.int64) * level1_page_rows + level1_row_offset + offset
    in1 = valid & (page0 < 0) & (page1 >= 0) & (record < level1_records)
    rank0 = tl.cumsum(in0.to(tl.int32), axis=0) - 1
    rank1 = tl.cumsum(in1.to(tl.int32), axis=0) - 1
    count0 = tl.sum(in0.to(tl.int32), axis=0)
    count1 = tl.sum(in1.to(tl.int32), axis=0)

    # Every entry of the two lists is stored exactly once. A program is one CUDA block of several warps and
    # nothing orders two stores to one address: a -1 stored "first" over a whole list could land after the
    # row another warp stored at its rank, and the row would be missing from a list whose length counts it.
    # So the -1 stores are masked to the entries at and after each list's length.
    primary_len = window_len + count0

    # primary: the live sliding-window rows (entries below window_len) ...
    window_cols = tl.arange(0, BLOCK_W)
    in_window = window_cols < window
    window_index = tl.load(global_ptr + row * global_stride + window_cols, mask=in_window, other=-1)
    window_live = in_window & (window_cols < window_len) & (window_index >= 0)
    tl.store(
        primary_row + window_cols,
        tl.where(window_live, window_index.to(tl.int64) + swa_bias, -1).to(tl.int32),
        mask=in_window & ((window_cols < window_len) | (window_cols >= primary_len)),
    )
    # ... then the level-0 compressed rows in selection order (entries window_len .. primary_len - 1), -1 after.
    tl.store(primary_row + window + cols, -1, mask=in_row & (window + cols >= primary_len))
    tl.store(primary_row + window_len + rank0, (index.to(tl.int64) + level0_bias).to(tl.int32), mask=in0)
    # extra: the records in selection order (entries below count1), -1 after.
    tl.store(extra_ptr + row * width + cols, -1, mask=in_row & (cols >= count1))
    tl.store(extra_ptr + row * width + rank1, record.to(tl.int32), mask=in1)
    tl.store(primary_len_ptr + row, primary_len)
    tl.store(extra_len_ptr + row, count1)
    counted = in0 | in1
    tl.atomic_add(count_ptr + tl.where(in0, 0, 1), counted.to(tl.int64), mask=counted)


def two_source_indices(
    requests: torch.Tensor,
    positions: torch.Tensor,
    global_indices: torch.Tensor,
    window_lengths: torch.Tensor,
    counts: torch.Tensor,
    table0: torch.Tensor,
    table1: torch.Tensor,
    *,
    window: int,
    rows_per_block: int,
    swa_bias: int,
    level0_bias: int,
    level1_page_rows: int,
    level1_row_offset: int,
    level1_records: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a generation step's selection into the FP8 list and the NVFP4 list a two-source kernel reads.

    Both lists come out without gaps (the selection order is kept inside each), so the kernel works on as many
    rows as with one compressed pool and needs no per-index hole check.

    Args:
        requests: ``[query rows]`` int32: the batch row of each query row's request.
        positions: ``[query rows, k]`` int32, contiguous: the compressed row positions each query row selected,
            -1 for none.
        global_indices: ``[query rows, window + k]`` int32 of ``deepseek_v4_local_to_global_indices``: the
            sliding-window rows (from the sliding-window pool base), then the level-0 row of each selected
            position (from the compressed pool base; meaningless for a block that is not in level 0).
        window_lengths: ``[query rows]`` int32: the live sliding-window rows of each query row (a prefix).
        counts: ``[2]`` int64: grows by the compressed rows read from level 0 and from the read-in-place level.
        table0: ``[requests, blocks]`` int32: the (scaled) level-0 page index of each block, negative if the
            block is not in level 0.
        table1: ``[requests, blocks]`` int32: the block's slot in the read-in-place level, -1 if not there.
        window: Sliding-window columns of ``global_indices``.
        rows_per_block: Compressed rows of one block of this layer.
        swa_bias: Row of the sliding-window pool's first row in the primary source.
        level0_bias: Row of the compressed pool's first row in the primary source.
        level1_page_rows: Records per page of the read-in-place level.
        level1_row_offset: Record, inside a page, of the layer's first record.
        level1_records: Records from the read-in-place pool base to its end.

    Returns:
        ``primary`` ``[query rows, window + k]`` int32 (rows of the FP8 source), ``primary_lengths``
        ``[query rows]`` int32, ``extra`` ``[query rows, k]`` int32 (records of the NVFP4 source),
        ``extra_lengths`` ``[query rows]`` int32. Entries at and after a list's length are -1.
    """
    num_rows, width = positions.shape
    device = positions.device
    primary = torch.empty((num_rows, window + width), dtype=torch.int32, device=device)
    primary_lengths = torch.empty(num_rows, dtype=torch.int32, device=device)
    extra = torch.empty((num_rows, width), dtype=torch.int32, device=device)
    extra_lengths = torch.empty(num_rows, dtype=torch.int32, device=device)
    if num_rows == 0:
        return primary, primary_lengths, extra, extra_lengths
    assert requests.dtype == positions.dtype == global_indices.dtype == torch.int32
    assert table0.dtype == table1.dtype == window_lengths.dtype == torch.int32
    assert positions.is_contiguous() and requests.is_contiguous() and window_lengths.is_contiguous()
    assert global_indices.shape == (num_rows, window + width) and global_indices.stride(1) == 1
    assert table0.stride(1) == 1 and table1.stride(1) == 1 and table0.shape == table1.shape
    _two_source_indices_kernel[(num_rows,)](
        requests,
        positions,
        global_indices,
        global_indices.stride(0),
        primary,
        extra,
        window_lengths,
        primary_lengths,
        extra_lengths,
        counts,
        table0,
        table0.stride(0),
        table1,
        table1.stride(0),
        table0.shape[0],
        table0.shape[1],
        width,
        window,
        swa_bias,
        level0_bias,
        level1_page_rows,
        level1_row_offset,
        level1_records,
        ROWS_PER_BLOCK=rows_per_block,
        BLOCK_W=triton.next_power_of_2(window),
        BLOCK_K=triton.next_power_of_2(width),
    )
    return primary, primary_lengths, extra, extra_lengths


def _alloc_scratch(num_rows: int, device: torch.device) -> torch.Tensor:
    """FP8 scratch of ``num_rows`` rows plus the zeroed tail of one FMHA KV tile (see the NVFP4 scratch)."""
    scratch = torch.empty(
        (num_rows + NVFP4_SCRATCH_TAIL_ROWS, ROW_DIM), dtype=torch.float8_e4m3fn, device=device
    )
    scratch[num_rows:].zero_()
    return scratch


# ---- per metadata -----------------------------------------------------------------------------------------------


class Dsv4LevelMixBatch(LevelMixBatch):
    """The two-level read state of one DeepSeek-V4 metadata: the level-1 page table of the batch and the readers.

    It also serves the level-mix hooks of the shared DSA indexer (``sparse/dsa/indexer.py``), which finds it
    with ``level_mix_of(metadata)``: ``split_context_key_mappings``, ``merge_context_keys`` and
    ``decode_logits``. It is a ``LevelMixBatch`` only for that lookup: every method the DeepSeek-V4 path uses is
    defined here, and the DSA state is not set up (``LevelMixBatch.__init__`` is not called).
    """

    def __init__(self, metadata: "DeepseekV4TrtllmAttentionMetadata", reader: Dsv4LevelMixRead) -> None:
        self.reader = reader
        #: The device checks of the read path, as the reader decided when it was attached.
        self.check = bool(reader.check)
        manager = metadata.kv_cache_manager
        #: The KV cache manager whose two levels are read.
        self.manager = manager
        reasons = dsv4_level_mix_unsupported_reasons(manager)
        if reasons:
            raise NotImplementedError(
                f"{LEVEL_MIX_ENV} is on and the DeepSeek-V4 KV cache manager has a read-in-place level, but the "
                "level-mix read path does not handle: " + "; ".join(reasons)
            )
        capture_graph = metadata.is_cuda_graph
        #: ``[max sequences, max blocks]`` int32: the block's slot in the read-in-place level, -1 if not there.
        self.block_table = metadata.get_empty(
            metadata.cuda_graph_buffers,
            (metadata.max_num_sequences, manager.max_blocks_per_seq),
            cache_name="dsv4_level_mix_block_table",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.block_table.fill_(NO_PAGE)
        self.host_block_table = torch.full_like(
            self.block_table, NO_PAGE, device="cpu", pin_memory=prefer_pinned()
        )
        self._init_read_state(metadata)
        self._decode_table = self._decode
        # Direct read, generation: what `defer_rows` left for the kernel that reads both levels in place.
        self._deferred: Optional[tuple] = None
        # Context requests of the step (they come first in the batch): a generation row's request, counted
        # among the generation requests, is its batch row minus this.
        self._step_num_contexts = 0
        # Check mode: rows compared with the reference so far, and gather calls that could not be checked
        # because they were being captured into a CUDA graph (the replays of such a graph are never checked).
        self._check_counts = [0, 0]
        self._check_tables = None
        if self.check:
            _log_once(
                f"Level-mix check ({LEVEL_MIX_CHECK_ENV}), DeepSeek-V4: on prefill steps and on generation "
                f"steps that run eagerly, every selected compressed row must have a source in exactly one GPU "
                f"level and {CHECK_SAMPLE_ROWS} rows per layer are compared byte for byte with a reference read "
                "through the request's own page tables (the level-0 row, or the dequantized record). NOT "
                "covered: generation steps replayed from a CUDA graph (no Python runs in a replay; run with "
                "cuda_graph_config unset to cover them), the rows the PrimTS kernel reads in place "
                "(TRTLLM_KV_LEVEL_MIX_PRIMS_TS_RECORDS=1: only its index lists are checked), the indexer keys, "
                "and a read of a level-0 slot the request does not own (the NaN poison of a reserved level-0 "
                "slot exists for the DSA family only). The trace counts the rows compared (check_rows) and the "
                "gather calls captured into a graph (check_captured_calls)."
            )
        self._init_one_pass_keys(metadata)

    # ---- per batch ----------------------------------------------------------------------------------------------

    def prepare(self, metadata: "DeepseekV4TrtllmAttentionMetadata", kv_lens: torch.Tensor) -> None:
        """Read the batch's read-in-place page table from the manager and copy it to the device.

        Call in ``prepare()`` after the level-0 tables are built and before the indexer is prepared.

        Args:
            metadata: The metadata being prepared.
            kv_lens: ``[>= num_seqs]`` host tensor: the KV tokens (cached and new) of each request in this step.

        Raises:
            RuntimeError: A block the step reads has no page in either level or one in both, or a block the
                step writes is in the read-in-place level (``level_mix_read.check_step_tables``).
        """
        if metadata.beam_width != 1:
            raise NotImplementedError("Level-mix read supports beam width 1 only")
        self._begin_step(metadata.num_contexts == 0)
        num_seqs = metadata.num_seqs
        request_ids = list(metadata.request_ids[:num_seqs])
        width = self.host_block_table.shape[1]
        level0, level1 = self.reader.page_tables(request_ids, width)
        tokens_per_block = self.reader.layout.tokens_per_block
        blocks = (kv_lens[:num_seqs].to(torch.int64) + tokens_per_block - 1) // tokens_per_block
        # Checked: the blocks of the step's KV that the request's cache holds (the KV length may be an upper
        # bound, and a request id the manager does not know has no table).
        held = np.array([self.reader.num_blocks(request_id) for request_id in request_ids], dtype=np.int64)
        # The one host check of a step, the same call in every reader's step hook: a used block in no level
        # ("Level-mix read: ..."), a block this step writes that is in the read-in-place level ("Level-mix
        # write: ...": the step's new rows are written at level 0).
        check_step_tables(
            request_ids,
            level0,
            level1,
            used_blocks=np.minimum(blocks.numpy(), held),
            first_written_block=self._first_written_blocks(metadata, num_seqs, width),
            layer_group_id=self.reader.layout.layer_group_id,
        )
        host = self.host_block_table
        host.fill_(NO_PAGE)
        host[:num_seqs] = torch.from_numpy(level1)
        self.block_table[:num_seqs].copy_(host[:num_seqs], non_blocking=True)
        in_level1 = level1 >= 0
        num_contexts = metadata.num_contexts
        self.ctx_has_level1 = bool(in_level1[:num_contexts].any())
        self.gen_has_level1 = bool(in_level1[num_contexts:].any())
        self.ctx_key_mapping_fp8 = None
        self.ctx_key_mapping_scale = None
        self.ctx_keys_in_level1 = None
        self.ctx_unified_mapping = None
        self._deferred = None
        self._step_level1 = level1
        self._step_num_contexts = num_contexts
        self._prepare_level1_columns(metadata, num_seqs)

    def prepare_keys(self, metadata: "DeepseekV4TrtllmAttentionMetadata") -> None:
        """Fill the indexer's one-pass page tables; call after the metadata prepared its indexer page table."""
        self._prepare_key_tables(metadata, self._step_level1)

    # ---- attention, direct read: generation rows are read where they lie ----------------------------------------

    def defer_rows(
        self,
        attention: "TrtllmAttention",
        local_indices: torch.Tensor,
        requests: torch.Tensor,
    ) -> None:
        """Leave a generation step's selection to the attention kernel that reads both levels in place.

        ``sparse_attn_predict`` calls this instead of :meth:`gather_rows` when
        ``prims_ts_reads_level_mix_in_place`` holds for the layer; ``PrimsTSSparseMlaFmha.forward`` then calls
        :meth:`rows_in_place`. No row is read here.
        """
        self._python_forward()
        self.reader.note_read(READ_DIRECT)
        self._count_generation_selection(attention, local_indices, requests)
        self._deferred = (attention.layer_idx, local_indices, requests)

    def _count_generation_selection(
        self, attention: "TrtllmAttention", local_indices: torch.Tensor, requests: torch.Tensor
    ) -> None:
        """Note the blocks the indexer's selection of a generation step names, for the level policy that asked
        (``LevelMixBatch.count_selection``: one counter per (generation row's request, block)).

        Only the layers whose rows the indexer selects (compression ratio 4) are counted: a ratio-128 layer
        attends to every compressed row of the request, which says nothing about which blocks are hot.
        """
        if self._selection_counts is None or int(attention.compress_ratio) != DEEPSEEK_V4_SPARSE_RATIO:
            return
        layer_id = int(
            self.manager._layer_attn_to_layer_id[attention.layer_idx, DeepseekV4AttentionType.COMPRESS]
        )
        self.count_selection(
            requests - self._step_num_contexts, local_indices, self.reader.layout.rows_per_block[layer_id]
        )

    def rows_in_place(
        self,
        attention: "TrtllmAttention",
        metadata: "DeepseekV4TrtllmAttentionMetadata",
        global_indices: torch.Tensor,
        window_lengths: torch.Tensor,
        swa_bias: int,
        level0_bias: int,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """The two index lists of the layer's deferred generation step (:func:`two_source_indices`).

        Args:
            attention: The attention layer.
            metadata: The metadata of the step.
            global_indices: ``[query rows, window + k]`` int32 of ``sparse_attn_predict``.
            window_lengths: ``[query rows]`` int32: the live sliding-window rows of each query row.
            swa_bias: Row of the sliding-window pool's first row in the kernel's FP8 source.
            level0_bias: Row of the compressed pool's first row in the kernel's FP8 source.

        Returns:
            ``(primary, primary lengths, extra, extra lengths)``, or None when this layer's step was not
            deferred (its rows were gathered into the scratch by :meth:`gather_rows`).
        """
        deferred, self._deferred = self._deferred, None
        if deferred is None or deferred[0] != attention.layer_idx:
            return None
        _, local_indices, requests = deferred
        manager = metadata.kv_cache_manager
        layout = self.reader.layout
        layer_idx = attention.layer_idx
        ratio = attention.compress_ratio
        layer_id = int(manager._layer_attn_to_layer_id[layer_idx, DeepseekV4AttentionType.COMPRESS])
        rows_per_block = layout.rows_per_block[layer_id]
        width = local_indices.shape[1]
        local_indices = local_indices.contiguous()
        primary, primary_lengths, extra, extra_lengths = two_source_indices(
            requests.contiguous(),
            local_indices,
            global_indices,
            window_lengths,
            self._row_counts[0:2],
            metadata.compress_block_tables[ratio],
            self.block_table,
            window=global_indices.shape[1] - width,
            rows_per_block=rows_per_block,
            swa_bias=swa_bias,
            level0_bias=level0_bias,
            level1_page_rows=layout.rows_per_page,
            level1_row_offset=layout.record_offsets[layer_id] // RECORD_BYTES,
            level1_records=layout.num_slots * layout.rows_per_page,
        )
        if self.check and not torch.cuda.is_current_stream_capturing():
            lengths = metadata.compressed_kv_lens_cuda[ratio][: metadata.num_seqs]
            request = requests.long().clamp(0, lengths.shape[0] - 1)
            valid = (local_indices >= 0) & (local_indices < lengths[request].unsqueeze(1))
            # Every selected row is in one of the two lists.
            listed = primary_lengths - window_lengths + extra_lengths
            bad = valid.sum(dim=1) != listed
            if bool(bad.any()):
                row = int(bad.nonzero()[0])
                raise RuntimeError(
                    f"Level-mix read: layer {layer_idx}, query row {row} of batch request "
                    f"{int(requests[row])} selected {int(valid[row].sum())} compressed rows, of which "
                    f"{int(listed[row])} have a page in level 0 or in the read-in-place level"
                )
        return primary, primary_lengths, extra, extra_lengths

    def records(self) -> torch.Tensor:
        """The read-in-place pool as ``[records, 1, 288]`` uint8: the NVFP4 source of a two-source kernel."""
        return self.reader.pool_bytes().view(-1, 1, RECORD_BYTES)

    # ---- attention: the selected compressed rows ----------------------------------------------------------------

    def gather_rows(
        self,
        attention: "TrtllmAttention",
        metadata: "DeepseekV4TrtllmAttentionMetadata",
        local_indices: torch.Tensor,
        requests: torch.Tensor,
        global_indices: torch.Tensor,
        forward_args: AttentionForwardArgs,
    ) -> torch.Tensor:
        """Give every selected compressed row an FP8 scratch row read from the level its block is in.

        Args:
            attention: The attention layer (``layer_idx``, ``compress_ratio`` > 1).
            metadata: The metadata of the step.
            local_indices: ``[query rows, k]`` int32: the compressed row positions each query row selected, -1 for
                none (the indexer's top-k for ratio 4, every compressed row for ratio 128).
            requests: ``[query rows]`` int32: the batch row of each query row's request.
            global_indices: ``[query rows, window + k]`` int32 of ``deepseek_v4_local_to_global_indices``; its
                last ``k`` columns are replaced by the scratch row of each selected position, -1 for none.
            forward_args: Receives the scratch as ``aux_kv_cache_pool_ptr``; its ``attention_input_type`` says
                whether these are generation rows.

        Returns:
            ``global_indices``.
        """
        self._deferred = None
        self._python_forward()
        manager = metadata.kv_cache_manager
        layout = self.reader.layout
        layer_idx = attention.layer_idx
        ratio = attention.compress_ratio
        layer_id = int(manager._layer_attn_to_layer_id[layer_idx, DeepseekV4AttentionType.COMPRESS])
        rows_per_block = layout.rows_per_block[layer_id]
        assert rows_per_block == manager.compressed_block_sizes[layer_idx], (rows_per_block, layer_idx)
        num_rows, width = local_indices.shape
        assert global_indices.shape[0] == num_rows and global_indices.shape[1] >= width
        local_indices = local_indices.contiguous()
        requests = requests.contiguous()
        sources = dict(
            table0=metadata.compress_block_tables[ratio],
            table1=self.block_table,
            level0=self.reader.level0_rows(manager, layer_idx),
            level1=self.reader.pool_bytes(),
            level1_slots=layout.num_slots,
            level1_page_bytes=layout.page_bytes,
            level1_record_offset=layout.record_offsets[layer_id],
            table=self._decode_table,
            rows_per_block=rows_per_block,
        )
        is_generation = forward_args.attention_input_type == AttentionInputType.generation_only
        self.reader.note_read(
            READ_CONVERT,
            ""
            if self.mode != READ_DIRECT
            else "'direct' was asked; a DeepSeek-V4 "
            + (
                "generation step whose two pools were not left to the PrimTS kernel (no common row lattice "
                "of the sliding-window pool and the compressed pool, the library is not in the layer's FMHA "
                "list, or TRTLLM_KV_LEVEL_MIX_PRIMS_TS_RECORDS=0)"
                if is_generation
                else "prefill"
            )
            + " takes the default connection (convert): the selected compressed rows are gathered into the "
            "scratch",
        )
        # Drop the layer before's scratch first, so the allocator can reuse it (see the NVFP4 path).
        metadata.nvfp4_compress_fp8_scratch = None
        if is_generation:
            self._count_generation_selection(attention, local_indices, requests)
            request_count = metadata.num_seqs
            # Scratch row of pair (query row, selected position) is the pair's own number.
            scratch = self._generation_scratch(ratio, num_rows * width, local_indices.device)
            compact, source = gather_two_level_rows(
                requests,
                local_indices.view(-1),
                None,
                scratch=scratch,
                counts=self._row_counts[0:2],
                **sources,
            )
            compact = compact.view(num_rows, width)
            pair_source = source.view(num_rows, width)
        else:
            request_count = (
                metadata.num_contexts
                if forward_args.attention_input_type == AttentionInputType.context_only
                else metadata.num_seqs
            )
            sources["counts"] = self._row_counts[2:4]
            compact, pair_source, source, scratch = self._gather_context_rows(
                metadata, ratio, local_indices, requests, request_count, sources
            )
        if self.check:
            if torch.cuda.is_current_stream_capturing():
                self._check_counts[1] += 1  # the check reads the device back, which a capture cannot do
            else:
                lengths = metadata.compressed_kv_lens_cuda[ratio][:request_count]
                self._check_sources(attention, local_indices, requests, lengths, pair_source, rows_per_block)
                self._check_rows(attention, metadata, local_indices, requests, compact, scratch)
        metadata.nvfp4_compress_fp8_scratch = scratch
        global_indices[:, -width:] = compact
        # Static sparse MLA treats the indices as row offsets from this pointer.
        forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr = scratch.data_ptr()
        return global_indices

    def _generation_scratch(self, ratio: int, rows: int, device: torch.device) -> torch.Tensor:
        """The generation scratch of a compression ratio: kept across steps, so that a step allocates nothing.

        The layers of a ratio fill and read it one after the other. It grows when a step needs more rows; a
        step that is being captured into a CUDA graph and needs more gets a scratch of its own.
        """
        scratches = self.__dict__.setdefault("_generation_scratches", {})
        scratch = scratches.get(ratio)
        if scratch is None or scratch.shape[0] < rows + NVFP4_SCRATCH_TAIL_ROWS:
            scratch = _alloc_scratch(rows, device)
            if torch.cuda.is_current_stream_capturing():
                return scratch
            scratches[ratio] = scratch
        return scratch

    def _gather_context_rows(
        self,
        metadata: "DeepseekV4TrtllmAttentionMetadata",
        ratio: int,
        local_indices: torch.Tensor,
        requests: torch.Tensor,
        request_count: int,
        sources: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One scratch row per selected (request, compressed row): query rows that selected the same row share it.

        Returns:
            The scratch row of each (query row, selected position) pair, -1 for none; the level each pair was
            read from; the level each scratch row was read from; the scratch.
        """
        device = local_indices.device
        num_rows, width = local_indices.shape
        total_raw_kv_tokens = int(metadata.host_total_kv_lens[0].item())
        if request_count != metadata.num_contexts:
            total_raw_kv_tokens += int(metadata.host_total_kv_lens[1].item())
        # Sum(floor(kv_len / ratio)) <= floor(sum(kv_len) / ratio): a host-known bound of the rows to number.
        total = total_raw_kv_tokens // ratio
        capacity = max(width, min(total, local_indices.numel()) + _FMHA_SELECTION_PAD_ROWS)
        scratch = _alloc_scratch(capacity, device)
        if total == 0:
            none = torch.full((num_rows, width), -1, dtype=torch.int32, device=device)
            return none, none, none.view(-1)[:0], scratch
        lengths = metadata.compressed_kv_lens_cuda[ratio][:request_count].to(torch.int64)
        starts = torch.zeros(request_count + 1, dtype=torch.int64, device=device)
        starts[1:] = torch.cumsum(lengths, 0)
        request = requests.long().clamp(0, request_count - 1)
        position = local_indices.long()
        valid = (position >= 0) & (position < lengths[request].unsqueeze(1))
        valid &= ((requests >= 0) & (requests < request_count)).unsqueeze(1)
        # Number the selected rows in (request, position) order; entry `total` collects the rest.
        packed = torch.where(valid, starts[request].unsqueeze(1) + position, total).view(-1)
        flags = torch.zeros(total + 1, dtype=torch.int32, device=device)
        flags.scatter_(0, packed, 1)
        flags[total] = 0
        offsets = torch.cumsum(flags, 0, dtype=torch.int32) - flags
        # One item per row of the batch's compressed history; only the selected ones are read.
        row_ids = torch.arange(total, dtype=torch.int64, device=device)
        row_request = torch.searchsorted(starts[1:], row_ids, right=True).clamp(max=request_count - 1)
        selected = flags[:total] != 0
        row_position = torch.where(selected, row_ids - starts[row_request], -1).to(torch.int32)
        row_index, row_source = gather_two_level_rows(
            row_request.to(torch.int32),
            row_position,
            offsets[:total].contiguous(),
            scratch=scratch,
            **sources,
        )
        # A pair gets its row's scratch row, or -1 when the row was in neither level.
        compact = torch.where(valid, row_index[packed.clamp(max=total - 1)].view_as(valid), -1)
        pair_source = torch.where(valid, row_source[packed.clamp(max=total - 1)].view_as(valid), -1)
        return compact, pair_source, row_source, scratch

    def _check_sources(
        self,
        attention: "TrtllmAttention",
        local_indices: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        pair_source: torch.Tensor,
        rows_per_block: int,
    ) -> None:
        """Fail if a selected compressed row was read from neither level (synchronizes the device)."""
        request = requests.long().clamp(0, lengths.shape[0] - 1)
        valid = (local_indices >= 0) & (local_indices < lengths[request].unsqueeze(1))
        bad = valid & (pair_source < 0)
        if not bool(bad.any()):
            return
        row, column = (int(index) for index in bad.nonzero()[0])
        position = int(local_indices[row, column])
        raise RuntimeError(
            f"Level-mix read: layer {attention.layer_idx}, query row {row} selected compressed row {position} "
            f"of batch request {int(requests[row])} (block {position // rows_per_block}), which has no page in "
            "level 0 and none in the read-in-place level"
        )

    def _check_rows(
        self,
        attention: "TrtllmAttention",
        metadata: "DeepseekV4TrtllmAttentionMetadata",
        local_indices: torch.Tensor,
        requests: torch.Tensor,
        compact: torch.Tensor,
        scratch: torch.Tensor,
    ) -> None:
        """Check mode: compare a sample of the scratch rows this gather handed to attention with a reference.

        The reference does not go through the page tables of the metadata: each sampled row is read again
        through the request's own native page tables as they are now (``Dsv4LevelMixRead.block_slots``): the
        512 FP8 bytes of the row in the layer's level-0 buffer, or the 288-byte record in the read-in-place
        pool, dequantized by the record codec's decode. So a row read from the right level but the wrong slot,
        a page table of the device that is a step stale, or a wrong batch row is an error. Synchronizes the
        device.

        Args:
            attention: The attention layer.
            metadata: The metadata of the step.
            local_indices: ``[query rows, k]`` int32: the compressed row positions that were selected.
            requests: ``[query rows]`` int32: the batch row of each query row's request.
            compact: ``[query rows, k]`` int32: the scratch row of each selected position, -1 for none.
            scratch: The scratch the rows were gathered into.

        Raises:
            RuntimeError: A sampled row differs from its reference.
        """
        manager = metadata.kv_cache_manager
        layout = self.reader.layout
        layer_idx = attention.layer_idx
        layer_id = int(manager._layer_attn_to_layer_id[layer_idx, DeepseekV4AttentionType.COMPRESS])
        rows_per_block = layout.rows_per_block[layer_id]
        pairs = (compact >= 0).nonzero()
        if pairs.shape[0] == 0:
            return
        stride = max(1, pairs.shape[0] // CHECK_SAMPLE_ROWS)
        pairs = pairs[::stride][:CHECK_SAMPLE_ROWS]
        query, entry = pairs[:, 0], pairs[:, 1]
        positions = local_indices[query, entry].tolist()
        batch_rows = requests[query].tolist()
        got = scratch.view(torch.uint8).view(-1, ROW_DIM)[compact[query, entry].long()]
        # The (scaled) page index of a level-0 slot in the layer's own buffer, as the manager's tables scale it.
        scale = int(manager.impl.get_page_index_converter(layer_id, COMPRESS_ROLE).scale)
        level0_rows = self.reader.level0_rows(manager, layer_idx)
        pool = self.reader.pool_bytes()
        if self._check_tables is None:
            from tensorrt_llm._torch.kv_cache_compression.level_mix_record_codec import _Tables

            self._check_tables = _Tables(pool.device)
        slots_of: dict = {}
        for index, (position, batch_row) in enumerate(zip(positions, batch_rows)):
            request_id = metadata.request_ids[batch_row]
            if request_id not in slots_of:
                slots_of[request_id] = self.reader.block_slots(request_id)
            level0, level1 = slots_of[request_id]
            block, offset = divmod(int(position), rows_per_block)
            slot0 = int(level0[block]) if block < len(level0) else NO_PAGE
            slot1 = int(level1[block]) if block < len(level1) else NO_PAGE
            if slot1 >= 0:
                start = slot1 * layout.page_bytes + layout.record_offsets[layer_id] + offset * RECORD_BYTES
                reference = decode_dsv4_records(
                    pool[start : start + RECORD_BYTES].view(1, RECORD_BYTES), self._check_tables
                ).view(-1)
                where = f"the record of read-in-place slot {slot1}"
            elif slot0 >= 0:
                reference = level0_rows[slot0 * scale * rows_per_block + offset]
                where = f"the row of level-0 slot {slot0}"
            else:
                raise RuntimeError(
                    f"Level-mix check: layer {layer_idx}, compressed row {position} of request {request_id} "
                    f"(block {block}) was handed to attention, but the request's own page tables have no "
                    "page for that block in level 0 or in the read-in-place level"
                )
            if not torch.equal(got[index], reference.view(torch.uint8)):
                differing = int((got[index] != reference.view(torch.uint8)).sum())
                raise RuntimeError(
                    f"Level-mix check: layer {layer_idx}, compressed row {position} of request {request_id} "
                    f"(batch row {batch_row}, block {block}): the row handed to attention differs from "
                    f"{where} read through the request's own page tables ({differing} of {ROW_DIM} bytes)"
                )
        self._check_counts[0] += len(positions)

    def read_counts(self) -> dict[str, int]:
        """The base class's row counters; in check mode also the rows compared with the reference
        (``check_rows``) and the gather calls that were captured into a CUDA graph (``check_captured_calls``)."""
        counts = super().read_counts()
        if self.check:
            counts["check_rows"], counts["check_captured_calls"] = self._check_counts
        return counts

    # ---- indexer: the keys (hooks of the shared DSA indexer) ----------------------------------------------------

    def indexer_key_view(self, indexer: "Indexer", metadata: "DeepseekV4TrtllmAttentionMetadata") -> torch.Tensor:
        """The layer's indexer keys in the read-in-place level, ``[slots, rows per block, 1, bytes per row]``."""
        manager = metadata.kv_cache_manager
        layer_id = int(
            manager._layer_attn_to_layer_id[indexer.layer_idx, DeepseekV4AttentionType.INDEXER_COMPRESS]
        )
        return self.reader.buffer_view(
            layer_id, INDEXER_ROLE, manager._indexer_data_size + manager._indexer_scale_size
        )

    def _key_rows_per_block(self, metadata: "DeepseekV4TrtllmAttentionMetadata") -> int:
        # The indexer counts in compressed rows: its block holds tokens_per_block // ratio of them.
        return int(metadata._tokens_per_block)

    def _key_views(
        self, metadata: "DeepseekV4TrtllmAttentionMetadata"
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Model layer of every indexer -> its keys in level 0 and in the read-in-place level (page views)."""
        manager = metadata.kv_cache_manager
        row_bytes = manager._indexer_data_size + manager._indexer_scale_size
        views = {}
        for layer_idx in manager.pp_layers:
            key = (layer_idx, DeepseekV4AttentionType.INDEXER_COMPRESS)
            if key not in manager._layer_attn_to_layer_id:
                continue
            views[layer_idx] = (
                manager.get_indexer_k_cache_buffers(layer_idx),
                self.reader.buffer_view(
                    int(manager._layer_attn_to_layer_id[key]), INDEXER_ROLE, row_bytes
                ),
            )
        return views

    # decode_logits, split_context_key_mappings, gather_context_keys and merge_context_keys are LevelMixBatch's.
