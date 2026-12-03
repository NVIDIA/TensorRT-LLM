# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: the ONE interface between KV cache manager V2 and the attention code that reads two GPU cache levels.

A block of a request lives in exactly one of two GPU cache levels: level 0 (``gpu.hi``: the model's KV dtype,
every (layer, role) buffer in its own pool; new tokens are always written here) or the read-in-place level
(``gpu.lo``, cache level 1: one low-precision page per block). Everything in the GPU level group is read where it
is: nothing is pulled back to level 0 in order to be read, nothing is quantized twice.

**The reader.** A manager that has a low GPU level carries ONE :class:`CacheLevelsReader` in its attribute
``cache_levels_reader`` (:data:`MANAGER_ATTRIBUTE`); attention finds it with :func:`get_cache_levels_reader`. The model
family attaches it once, from ``manager.attach_cache_levels_reader(codec_provider)``. Three readers derive from the
base class and compute what they computed before it existed:

- :class:`CacheLevelsRead` (this file; GLM-5.2 / the DSA family): ``kind = "gather"``;
- ``Dsv4CacheLevelsRead`` (``levels/read/sparse_dsv4.py``; DeepSeek-V4): ``kind = "gather"``;
- ``CacheLevelsStagingReader`` (``levels/read/staging.py``; dense K / V, dense MLA, the attention layers of a hybrid
  manager): ``kind = "staging"``.

**The read** (the ``convert`` connection; there is no user configuration field for it: the user configures the
shares of the levels only): the kernels are unchanged and read rows the framework prepared: the selected rows
gathered after top-k into a scratch (piece "gather", sparse attention), or every cached row of the step's requests
staged in the level-0 dtype (piece "staging", main's mixed-precision staging).

**State is on the reader, not in the process.** What a reader decides is decided ONCE, when the reader is
attached (:meth:`CacheLevelsReader.decide_from_environment`), and kept on the reader. No function of a step asks a
process-wide variable, so two managers of one process (two executors with different settings, a draft manager
beside a target manager) each read their own rows.

**What an executor announces is on its model, not in the process.** An attention library that chooses a kernel
per LAYER before the manager with a low GPU level exists (the KV estimation build runs first) asks the layer
whether that manager will be read through ``convert``: :func:`announce_cache_levels_read` leaves it on the attention
backends of the executor's own model, :func:`announced_cache_levels_read` reads it. A model whose executor
configured nothing carries no announcement and is served exactly as on main, whatever another executor of the
same process configured.

The first reader's page format: 352-byte ``fp8rope`` records of the latent KV (``levels/read/records.py``),
layers back to back, then every other buffer of the page (the DSA indexer keys) unchanged. Nothing here moves or
copies a page.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import (
    RECORD_BYTES,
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
    "READ_CONVERT",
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
    "check_written_blocks",
    "fill_page_tables",
    "get_cache_levels_reader",
    "span_view",
]

#: Page index of a block that has no page in a level.
NO_PAGE = -1
#: The ONE attribute of a KV cache manager that holds its :class:`CacheLevelsReader`.
MANAGER_ATTRIBUTE = "cache_levels_reader"
#: The attribute of an attention backend object (one per attention layer of a model) that holds what the
#: executor of its model announced (:func:`announce_cache_levels_read`). Absent on a model whose executor
#: configured no low GPU level.
ANNOUNCED_ATTRIBUTE = "cache_levels_read_announced"

#: The connection every reader reads gpu.lo through: the kernels are unchanged and read rows the framework
#: prepared: the selected rows gathered after top-k into an FP8 scratch (sparse attention; the indexer reads the
#: keys once per level), or main's staging copy (dense attention).
READ_CONVERT = "convert"
#: The piece a reader's connection is: every cached row of the step's requests staged for the unchanged kernel
#: (dense attention), or the rows selected after top-k gathered for it (sparse attention).
KIND_STAGING = "staging"
KIND_GATHER = "gather"


def span_view(base: int, nbytes: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """``[nbytes]`` uint8 over device memory starting at ``base`` (a pool the native manager owns).

    The view is an addressing device: a reader only ever follows an index that names a row of the pool.
    """
    del device  # the pointer names the device
    return convert_to_torch_tensor(TensorWrapper(base, torch.uint8, [nbytes]))


def nvfp4_decode_table(device: torch.device) -> torch.Tensor:
    """``[16 * 256]`` uint8: the E4M3 byte of (E2M1 nibble) x (E4M3 scale byte), at ``nibble * 256 + scale``.

    The product is exact in float32 and is rounded to nearest, ties to the even code, saturating: the result of
    the NVFP4 gather kernels (``cvt.rn.satfinite``) for the same record bytes. Both record formats (352-byte
    ``fp8rope`` and 288-byte D512) decode a value this way.
    """
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.records import _round_to_e4m3, _Tables

    tables = _Tables(device)
    product = tables.e2m1.view(16, 1) * torch.nan_to_num(tables.e4m3, nan=0.0).view(1, 256)
    code = _round_to_e4m3(product.abs(), tables).to(torch.uint8)
    code = code | (torch.signbit(product).to(torch.uint8) << 7)
    return code.reshape(-1).contiguous()


@dataclass(frozen=True)
class LayerGroupPages:
    """The ``gpu.lo`` pool of one layer group (life cycle): what every reader's layout says per layer group."""

    layer_group_id: int
    pool_base: int  # address of slot 0
    page_bytes: int  # bytes from one slot to the next
    num_slots: int


class _OneLayerGroup:
    """``groups`` of a layout that reads ONE layer group at gpu.lo (the two record formats)."""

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
    """Where a reader finds things in the read-in-place level. Fixed for the life of a manager."""

    level: int  # cache level that is read in place
    layer_group_id: int  # the layer group (life cycle) of the latent layers
    tokens_per_block: int
    pool_base: int  # address of slot 0 of the level's pool
    page_bytes: int  # bytes from one slot to the next (one page of the codec)
    num_slots: int
    #: Records per page: the page stride of the NVFP4 MLA gather ops, in rows of 352 bytes.
    rows_per_page: int
    #: Manager layer id -> row, inside a page, of the layer's token 0 (layer position * tokens_per_block).
    key_row_offsets: Mapping[int, int]
    #: (manager layer id, role) -> (byte offset inside a page, bytes) of a buffer the codec copies unchanged.
    buffer_offsets: Mapping[tuple[int, str], tuple[int, int]]

    @property
    def num_pool_rows(self) -> int:
        """Record rows from the pool base to its end: the ``num_pool_tokens`` bound of the gather ops."""
        return self.num_slots * self.rows_per_page

    def key_row(self, slot: int, layer_id: int, token: int = 0) -> int:
        """Record row, counted from the pool base, of ``token`` of ``layer_id`` in level-1 slot ``slot``."""
        return slot * self.rows_per_page + self.key_row_offsets[int(layer_id)] + token


def build_read_layout(
    native_manager: object, record_layout: RecordPageLayout
) -> CacheLevelsReadLayout:
    """Combine the codec's page layout with where the native manager put the read-in-place pool.

    Args:
        native_manager: ``tensorrt_llm.runtime.kv_cache_manager_v2.KVCacheManager`` built with a low-precision
            GPU level (read in place) and with the record codec.
        record_layout: The page the codec writes for the latent layers' life cycle.

    Raises:
        ValueError: The manager and the codec disagree, or a reader could not address the pool.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    level = native_manager.read_in_place_level
    if level is None:
        raise ValueError("Cache levels read: the KV cache manager has no read-in-place cache level")
    level = int(level)
    key_layers = record_layout.key_layer_ids
    groups = {int(native_manager.get_layer_group_id(layer_id)) for layer_id in key_layers}
    if len(groups) != 1:
        raise ValueError(
            f"Cache levels read: the latent layers are in several layer groups {sorted(groups)}"
        )
    layer_group_id = groups.pop()
    page_bytes = int(native_manager.get_in_place_page_bytes(layer_group_id))
    if page_bytes != record_layout.cold_page_bytes:
        raise ValueError(
            f"Cache levels read: the read-in-place level holds pages of {page_bytes} bytes but the record codec "
            f"writes {record_layout.cold_page_bytes} bytes for layer group {layer_group_id}"
        )
    pool_base = int(native_manager.get_in_place_pool_base_address(layer_group_id))
    # The gather reads 16-byte vectors from a record, and a row index must reach every record of the pool.
    if page_bytes % RECORD_BYTES or page_bytes % 16 or pool_base % 16:
        raise ValueError(
            f"Cache levels read: page of {page_bytes} bytes at {pool_base:#x} is not a whole number of "
            f"{RECORD_BYTES}-byte records on a 16-byte boundary"
        )
    pool_group = native_manager.get_life_cycle_pool_group_indices(CacheLevel(level))[layer_group_id]
    num_slots = int(native_manager.get_storage_statistics(CacheLevel(level))[pool_group].total)
    rows_per_page = page_bytes // RECORD_BYTES
    if num_slots * rows_per_page >= 2**31 - 1:
        raise ValueError(
            f"Cache levels read: {num_slots} pages of {rows_per_page} rows do not fit a 32-bit row index"
        )
    return CacheLevelsReadLayout(
        level=level,
        layer_group_id=layer_group_id,
        tokens_per_block=record_layout.tokens_per_block,
        pool_base=pool_base,
        page_bytes=page_bytes,
        num_slots=num_slots,
        rows_per_page=rows_per_page,
        key_row_offsets={
            int(layer_id): record_layout.layer_row_offset(layer_id) for layer_id in key_layers
        },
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
    request_ids: Optional[Sequence[int]] = None,
) -> None:
    """Write the two page tables of a batch: the slot of each block in its level, :data:`NO_PAGE` elsewhere.

    The two native calls every reader's tables come from: ``get_base_page_indices`` (a block that sits in the
    read-in-place level is already -1 there) and ``get_in_place_page_indices``.

    Args:
        kv_caches: The native KV cache of each request, in batch order; None for a request the manager does
            not know (its row stays :data:`NO_PAGE`).
        layer_group_id: The layer group (life cycle) whose pages are asked for.
        level0: ``(batch, blocks)`` int32, filled with level-0 slots (unscaled: the manager's base page index).
        level1: ``(batch, blocks)`` int32, filled with read-in-place slots.
        request_ids: The request of each row, for the error message.

    Raises:
        RuntimeError: A block has a page in both levels.
    """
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
    both = (level0 >= 0) & (level1 >= 0)
    if both.any():
        row, block = (int(index) for index in np.argwhere(both)[0])
        request = f"batch row {row}" if request_ids is None else f"request {request_ids[row]}"
        raise RuntimeError(
            f"Cache levels read: block {block} of {request} has a page in level 0 (slot "
            f"{int(level0[row, block])}) and in the read-in-place level (slot {int(level1[row, block])}); "
            f"batch row {row}, layer group {int(layer_group_id)}: a block is in exactly one GPU level"
        )


def check_step_tables(
    request_ids: Sequence[int],
    level0: np.ndarray,
    level1: np.ndarray,
    *,
    used_blocks: Sequence[int],
    first_written_block: Optional[Sequence[int]] = None,
    layer_group_id: Optional[int] = None,
) -> np.ndarray:
    """The one host check of a step, before its page tables go to the device. Always on.

    Every reader's step hook calls it with the two tables of :meth:`CacheLevelsReader.page_tables`.

    Args:
        request_ids: The requests of the batch, in batch order.
        level0: ``(batch, blocks)`` int: the level-0 page of each block, negative when it is not there.
        level1: ``(batch, blocks)`` int: the gpu.lo slot of each block, negative when it is not there.
        used_blocks: Per request, the blocks that hold KV of this step (cached and new tokens), capped at the
            blocks the request's cache holds. Every one of them must have a page in one of the two levels.
        first_written_block: Per request, the first block the kernels write in this step
            (``cached tokens // tokens_per_block``); None: the write is not checked. New tokens are always
            written at gpu.hi (``kernel_writes = (gpu.hi,)``), so no block from there on may be in gpu.lo.
        layer_group_id: The layer group of the tables, for the messages.

    Returns:
        ``(batch, blocks)`` bool: the used blocks that are in gpu.lo.

    Raises:
        RuntimeError: A used block is in no level ("Cache levels read: ..."), or a block the step writes is in
            gpu.lo ("Cache levels write: ...").
    """
    columns = np.arange(level0.shape[1])[None, :]
    used = columns < np.asarray(used_blocks, dtype=np.int64).reshape(-1, 1)
    group = "" if layer_group_id is None else f" (layer group {int(layer_group_id)})"
    missing = used & (level0 < 0) & (level1 < 0)
    if missing.any():
        row, block = (int(index) for index in np.argwhere(missing)[0])
        raise RuntimeError(
            f"Cache levels read: block {block} of request {request_ids[row]}{group} has no page in gpu.hi and "
            f"none in gpu.lo (batch row {row}, {int(np.asarray(used_blocks).reshape(-1)[row])} blocks in use): "
            "attention would read another page for it"
        )
    in_low = used & (level1 >= 0)
    if first_written_block is not None:
        check_written_blocks(
            request_ids, np.where(used, level1, NO_PAGE), first_written_block, layer_group_id
        )
    return in_low


def check_written_blocks(
    request_ids: Sequence[int],
    level1: np.ndarray,
    first_written_block: Sequence[int],
    layer_group_id: Optional[int] = None,
) -> None:
    """The write half of :func:`check_step_tables`: no block a step writes may be in gpu.lo.

    For a step hook that has checked its level-0 table itself and holds the gpu.lo table only.

    Args:
        request_ids: The requests of the batch, in batch order.
        level1: ``(batch, blocks)`` int: the gpu.lo slot of each block, negative when it is not there.
        first_written_block: Per request, the first block the kernels write in this step
            (``cached tokens // tokens_per_block``).
        layer_group_id: The layer group of the table, for the message.

    Raises:
        RuntimeError: "Cache levels write: ...".
    """
    columns = np.arange(level1.shape[1])[None, :]
    written = (level1 >= 0) & (
        columns >= np.asarray(first_written_block, dtype=np.int64).reshape(-1, 1)
    )
    if written.any():
        row, block = (int(index) for index in np.argwhere(written)[0])
        group = "" if layer_group_id is None else f" (layer group {int(layer_group_id)})"
        raise RuntimeError(
            f"Cache levels write: block {block} of request {request_ids[row]}{group} is written in this step "
            f"but is in gpu.lo (slot {int(level1[row, block])}; batch row {row}): new tokens are written at "
            "gpu.hi only, and a block that still takes tokens must not have been moved"
        )


_logged_reader_lines: set = set()


class CacheLevelsReader:
    """What attention needs of ONE KV cache manager to read its low GPU level (gpu.lo) where the pages are.

    The base class of the three readers; it holds what they repeat. A subclass sets :attr:`kind` and
    :attr:`connections`, builds its own layout and keeps the row placement inside a gpu.lo page that only its
    kernels read. Level-0 pools and level-0 tables never come from a reader: a family keeps its own accessors.

    Members every reader has:

    - ``kind``: ``"staging"`` or ``"gather"``, the piece its connection is;
    - ``connections``: ``{"convert"}``;
    - ``manager``: the KV cache manager it reads (set by :meth:`attach`);
    - ``layout``: ``.level``, ``.tokens_per_block``, ``.groups[layer group]`` -> :class:`LayerGroupPages`;
    - ``layer_group_ids``: the layer groups it reads at gpu.lo;
    - ``requested_read_mode`` / ``read_mode``: the connection, ``convert`` (the level state reports them);
    - ``check``: the debug check, as asked when the reader was attached;
    - :meth:`reads_layer`, :meth:`pool_bytes`, :meth:`page_tables`, :meth:`read_taken`, :meth:`read_counts`,
      :meth:`release`.
    """

    #: The piece this reader's connection is (:data:`KIND_STAGING` or :data:`KIND_GATHER`).
    kind: str = ""
    #: The connections this reader offers: ``convert``.
    connections: FrozenSet[str] = frozenset({READ_CONVERT})

    def __init__(
        self,
        layout: object,
        kv_cache_of: Optional[Callable[[int], object]] = None,
        manager: Optional[object] = None,
    ) -> None:
        """
        Args:
            layout: Where things are in the read-in-place level (``level``, ``tokens_per_block``, ``groups``).
            kv_cache_of: Request id -> the request's native KV cache (None for a request the manager does not
                know); taken from ``manager.kv_cache_map`` when not given.
            manager: The KV cache manager; :meth:`attach` sets it when the reader is built before it is known.
        """
        self.layout = layout
        self.manager = manager
        self._kv_cache_of = kv_cache_of
        #: The layer groups whose gpu.lo pages this reader reads.
        self.layer_group_ids: FrozenSet[int] = frozenset(int(group) for group in layout.groups)
        #: The per-metadata read states that read through this object (every CUDA graph has a metadata of its
        #: own); each offers ``read_counts()``. Empty for a reader whose counters are its own.
        self.batches: weakref.WeakSet = weakref.WeakSet()
        self._pools: Dict[int, torch.Tensor] = {}
        self._taken: Optional[str] = None
        self.decide_from_environment()

    # ---- decided once, when the reader is attached ------------------------------------------------------------

    def decide_from_environment(self) -> None:
        """Take from the environment, NOW, everything this reader decides from it, and keep it on the reader.

        Called once, by the constructor (a reader is built when it is attached). No function of a step reads
        the environment again: a metadata takes ``read_mode`` from its reader.
        """
        #: The connection through which this reader reads gpu.lo (the level state reports both names).
        self.requested_read_mode: str = READ_CONVERT
        self.read_mode: str = READ_CONVERT
        self._taken = None

    def attach(self, manager: object) -> "CacheLevelsReader":
        """Make this the reader of ``manager`` (its attribute :data:`MANAGER_ATTRIBUTE`) and say once per
        manager class and setting how its low GPU level is read."""
        self.manager = manager
        setattr(manager, MANAGER_ATTRIBUTE, self)
        name = type(manager).__name__
        line = (
            f"Cache levels read: {name}: the {self.kind!r} reader reads gpu.lo (cache level "
            f"{getattr(self.layout, 'level', '?')}, layer groups {sorted(self.layer_group_ids)}) through the "
            f"{self.read_mode!r} connection: the kernels are unchanged and read rows prepared for them ("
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
        """The manager's layer ids of a (model) layer; empty for a layer the manager does not hold.

        One id for a manager that keeps one buffer set per model layer (``manager.layer_offsets``). A family
        whose manager keeps several layers per model layer (DeepSeek-V4: the sliding window, the compressed
        rows, the indexer keys) overrides this and names them all.
        """
        local_layer = getattr(self.manager, "layer_offsets", {}).get(layer_idx)
        return () if local_layer is None else (int(local_layer),)

    def reads_layer(self, layer_idx: int) -> bool:
        """Whether this reader reads pages of the (model) layer at gpu.lo: one of the layer's manager layer
        ids (:meth:`manager_layer_ids`) is in a layer group of :attr:`layer_group_ids`. False for a layer
        the manager does not hold."""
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

    def page_tables(
        self, request_ids: Sequence[int], num_blocks: int, layer_group_id: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The level-0 and the gpu.lo page table of a batch, each ``(len(request_ids), num_blocks)`` int32.

        An entry is the block's slot in that level's pool (UNSCALED: the manager's base page index; a consumer
        scales the tables itself), or -1 when the block is not in that level or the request has no such block.
        Read once per forward step, after the last page move of the step before.

        Args:
            request_ids: The requests of the batch.
            num_blocks: Columns of the tables.
            layer_group_id: The layer group asked for; None: the reader's only layer group.

        Raises:
            RuntimeError: A block has a page in both levels.
        """
        level0 = np.empty((len(request_ids), num_blocks), dtype=np.int32)
        level1 = np.empty_like(level0)
        fill_page_tables(
            [self.kv_cache_of(request_id) for request_id in request_ids],
            self._group(layer_group_id),
            level0,
            level1,
            request_ids,
        )
        return level0, level1

    # ---- which connection ran --------------------------------------------------------------------------------

    def note_read(self, connection: str) -> None:
        """A step read through ``connection``."""
        self._taken = connection

    def read_taken(self) -> str:
        """The connection the last step that ran took (``read_mode`` before any step ran)."""
        return self._taken or self.read_mode

    def read_counts(self) -> Dict[str, int]:
        """Rows the kernels were given so far, by the GPU level they came from: ``level0_rows``,
        ``level1_rows`` (plus what the family adds), summed over every metadata that reads this manager; a
        metadata that was destroyed no longer counts. May synchronize the device."""
        total: Dict[str, int] = {"level0_rows": 0, "level1_rows": 0}
        for batch in list(self.batches):
            for name, rows in batch.read_counts().items():
                total[name] = total.get(name, 0) + rows
        return total

    def release(self) -> None:
        """Drop the views of the gpu.lo pools; call before the manager frees them."""
        self._pools.clear()


class CacheLevelsRead(CacheLevelsReader):
    """The reader of the DSA family (GLM-5.2): 352-byte ``fp8rope`` records of the latent KV at gpu.lo.

    Piece "gather": after top-k the selected rows are copied (level 0) or dequantized (gpu.lo) into an FP8
    scratch (``convert``); the indexer reads the keys once per level. The per-metadata state is
    ``CacheLevelsBatch`` (``levels/read/sparse_dsa.py``).
    """

    kind = KIND_GATHER
    connections = frozenset({READ_CONVERT})

    def __init__(
        self,
        layout: CacheLevelsReadLayout,
        kv_cache_of: Optional[Callable[[int], object]] = None,
        manager: Optional[object] = None,
    ) -> None:
        """
        Args:
            layout: Where things are in the read-in-place level.
            kv_cache_of: Request id -> the request's native KV cache.
            manager: The KV cache manager, when it is known already.
        """
        super().__init__(layout, kv_cache_of, manager)
        self._pool_pointers: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._views: dict[tuple[int, str, int], torch.Tensor] = {}
        self._decode_tables: dict[torch.device, torch.Tensor] = {}

    def decode_table(self, device: torch.device) -> torch.Tensor:
        """:func:`nvfp4_decode_table` on ``device`` (one per device)."""
        table = self._decode_tables.get(device)
        if table is None:
            table = self._decode_tables[device] = nvfp4_decode_table(device)
        return table

    # pool_bytes, page_tables, read_taken and read_counts are the base class's.

    def key_pool_pointers(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``host_pool_pointers`` ``[1, 2, 2]`` and ``host_pool_mapping`` ``[1, 2]`` for the NVFP4 MLA gather ops.

        They name one pool that starts at the read-in-place pool base and has no scale pool (the records carry
        their scales); the ops are called with ``layer_idx=0`` and ``residual_dim=RECORD_RESIDUAL_DIM``, and the
        layer is chosen by the row index (:meth:`CacheLevelsReadLayout.key_row`).
        """
        if self._pool_pointers is None:
            pointers = torch.tensor([[[self.layout.pool_base, 0], [0, 0]]], dtype=torch.int64)
            self._pool_pointers = (pointers, torch.zeros((1, 2), dtype=torch.int32))
        return self._pool_pointers

    def buffer_view(self, layer_id: int, role: str, row_bytes: int) -> torch.Tensor:
        """A buffer the codec copies unchanged, seen in place: ``[slots, tokens_per_block, 1, row_bytes]`` uint8.

        The view is strided: slot ``s`` starts ``s * page_bytes`` after slot 0, so only readers that honour the
        stride of dimension 0 may take it. It is the same shape as the level-0 view of that buffer.
        """
        key = (int(layer_id), str(role), int(row_bytes))
        view = self._views.get(key)
        if view is None:
            layout = self.layout
            offset, nbytes = layout.buffer_offsets[key[:2]]
            if nbytes != layout.tokens_per_block * row_bytes:
                raise ValueError(
                    f"Cache levels read: buffer {role!r} of layer {layer_id} holds {nbytes} bytes per page, "
                    f"not {layout.tokens_per_block} rows of {row_bytes} bytes"
                )
            view = self._views[key] = torch.as_strided(
                self.pool_bytes(),
                (layout.num_slots, layout.tokens_per_block, 1, row_bytes),
                (layout.page_bytes, row_bytes, row_bytes, 1),
                offset,
            )
        return view

    def release(self) -> None:
        """Drop the views of the pool; call before the manager frees it."""
        super().release()
        self._views.clear()


def attach_cache_levels_read(manager: object, codec_provider: object) -> Optional[CacheLevelsRead]:
    """Give a KV cache manager V2 its :class:`CacheLevelsRead`, when it has a read-in-place level.

    Called once by the manager's cache-levels runtime (``manager.attach_cache_levels_reader``), which decided from
    the manager's OWN switch that it has a low GPU level, after the native manager (``manager.impl``) and
    ``manager.kv_cache_map`` exist. It asks the manager and never the process: a manager that has a
    read-in-place level gets its reader. Does nothing and
    returns None when the manager has no read-in-place level, or when ``codec_provider`` is not the cache-levels
    record codec provider.

    Args:
        manager: The ``KVCacheManagerV2`` (its ``impl`` is the native manager).
        codec_provider: The cold-page codec provider the manager was built with.

    Raises:
        ValueError: The provider holds no page layout that matches the manager's read-in-place level.
    """
    native = manager.impl
    if getattr(native, "read_in_place_level", None) is None:
        return None
    states = getattr(codec_provider, "states", None)
    if not states:
        return None
    # The provider keeps one state per codec it created; the manager's is the one whose page has its size.
    matches = []
    for state in states:
        for record_layout in state.layouts:
            group = int(native.get_layer_group_id(record_layout.key_layer_ids[0]))
            if int(native.get_in_place_page_bytes(group)) == record_layout.cold_page_bytes:
                matches.append(record_layout)
    if not matches:
        raise ValueError(
            "Cache levels read: the record codec provider holds no page layout for this manager's "
            "read-in-place level"
        )
    # A manager's latent layers are one life cycle; a later codec of the same provider wins.
    # No lookup of its own: a request the manager does not know has no page in either table.
    reader = CacheLevelsRead(build_read_layout(native, matches[-1]), manager=manager)
    reader.attach(manager)
    return reader


def get_cache_levels_reader(manager: object) -> Optional[CacheLevelsReader]:
    """The :class:`CacheLevelsReader` attached to ``manager``; None when the manager reads one GPU level.

    The ONE lookup of the attention code. It asks the manager and never the process: a manager that was built
    with a low GPU level keeps reading both levels whatever a later executor of the same process exports, and
    a manager built without one (a draft manager, the KV estimation build, another executor) reads level 0 as
    on main. It never attaches.

    Returns:
        None for: no manager, a V1 manager, a mock, a manager without a read-in-place level (cache-levels off, or
        a family that runs with high-precision levels only).

    Raises:
        RuntimeError: The manager has a read-in-place level and no reader was attached: attention would take
            the blocks of that level for level-0 blocks.
    """
    reader = getattr(manager, MANAGER_ATTRIBUTE, None)
    if isinstance(reader, CacheLevelsReader):
        return reader
    # A mock manager's attributes are mocks: only a real level number counts.
    level = getattr(getattr(manager, "impl", None), "read_in_place_level", None)
    if type(level) is int:
        raise RuntimeError(
            f"Cache levels read: {type(manager).__name__} has a read-in-place level (cache level {level}) but no "
            "reader is attached (manager.attach_cache_levels_reader(codec_provider), called once by the cache-levels "
            "runtime; for the DSA family: attach_cache_levels_read): attention would read the blocks of that "
            "level as level-0 blocks"
        )
    return None


# ---- what an executor announces for the layers of its own model ------------------------------------------------
#
# An attention library chooses a kernel for a request shape once per LAYER (the FMHA manager caches the choice,
# and its key holds no KV cache manager), and the first forwards of a model run on a manager with one GPU level
# (the KV estimation build) before the manager with a low GPU level exists. A choice that depends on the
# connection that manager will be read through must therefore be known per layer before the manager exists. The
# executor leaves it ON THE ATTENTION BACKENDS OF ITS OWN MODEL. No function of a forward asks a process-wide
# variable for it, so a second executor of the process (another model, with or without cache-levels) never
# changes what the first one's layers do, and a model whose executor configured nothing carries no announcement.


def _attention_backends(model: object):
    """Every attention backend object a module of ``model`` holds as an attribute (``Attention.attn``,
    ``MLA.mqa`` / ``MLA.mha``, a model's own modules), each once."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionBackend

    seen = set()
    for module in model.modules() if isinstance(model, torch.nn.Module) else ():
        for value in vars(module).values():
            if isinstance(value, AttentionBackend) and id(value) not in seen:
                seen.add(id(value))
                yield value


def announce_cache_levels_read(model: object, connection: Optional[str]) -> int:
    """The executor of ``model`` says through which connection the KV cache manager with a low GPU level that
    it is about to build will be read; ``None``: it builds no low GPU level.

    Called once per executor, before its first KV cache manager exists
    (``levels/manager.py``, ``export_effective_cache_levels``). Kept on every attention backend of the model
    (:data:`ANNOUNCED_ATTRIBUTE`); ``None`` removes an earlier announcement.

    Args:
        model: The model of the executor's engine (a ``torch.nn.Module``); anything else announces nothing.
        connection: :data:`READ_CONVERT` or None.

    Returns:
        The number of attention backends that carry the announcement now.
    """
    if connection not in (None, READ_CONVERT):
        raise ValueError(f"Cache levels read: {connection!r} is not a connection")
    count = 0
    for backend in _attention_backends(model):
        if connection is None:
            if ANNOUNCED_ATTRIBUTE in vars(backend):
                delattr(backend, ANNOUNCED_ATTRIBUTE)
            continue
        setattr(backend, ANNOUNCED_ATTRIBUTE, connection)
        count += 1
    return count


def announced_cache_levels_read(attn: object) -> Optional[str]:
    """What the executor of this attention layer's model announced (:func:`announce_cache_levels_read`): the
    connection its manager with a low GPU level is read through, or None when it builds none. One attribute
    of the layer's backend object; a mock's attribute is not a connection."""
    connection = getattr(attn, ANNOUNCED_ATTRIBUTE, None)
    return connection if connection == READ_CONVERT else None
