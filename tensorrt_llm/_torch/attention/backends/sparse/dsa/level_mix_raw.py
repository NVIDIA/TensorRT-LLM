# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the DSA family's rows in a low GPU level, read by the paths that are not the TRTLLM FP8 kernel.

Two things live here.

**The lossless reader.** :class:`LevelMixRawRead` is the DSA family's reader of a low GPU level (``gpu.lo``)
that holds the ``raw`` low format: a page is the level-0 bytes of the block, pool after pool (the lossless
default codec of KV cache manager V2). It is a ``LevelMixRead`` (kind "gather") whose page layout names every
buffer of a page as a buffer that was copied unchanged, the latent rows included, so the latent rows of a block
that sits in ``gpu.lo`` are read through the same strided view the indexer keys are read through. Any level-0
row layout the family has is read this way (the FP8 latent of 576 bytes, the BF16 latent of 1152 bytes, the
inline-scale ``fp8_ds_mla`` row of 656 bytes): nothing is decoded, so what attention reads is byte for byte
what a manager with one GPU level reads. It offers the default connection (``convert``) only.

**The row read every path shares.** :func:`level1_rows` returns the level-0 bytes of rows that sit in
``gpu.lo``, for either reader of the family: a copy for the ``raw`` pages, the record decode for the
``fp8rope`` records (``level_mix_record_codec.decode_records``). The Python backend (``DSAVanillaAttention``)
reads a request's rows with :func:`request_rows` and its indexer keys with :func:`request_key_pages`; the
two-level read state (``level_mix.LevelMixBatch``) copies the rows of the ``raw`` pages with
:func:`copy_level1_rows`, which is what the FlashMLA path below SM100 and the FlashInfer path of
``fp8_ds_mla`` then hand to their kernels.

Nothing here moves a page, and nothing here is reached unless the KV cache manager carries a level-mix reader.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from tensorrt_llm._torch.kv_cache_compression.level_mix_record_codec import (
    KEY_ROLE,
    LATENT_DIM,
    RECORD_BYTES,
    _Tables,
    decode_records,
)
from tensorrt_llm._torch.kv_cache_compression.level_mix_row_codec import RAW, raw_page_layouts
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import (
    READ_CONVERT,
    LevelMixRead,
    LevelMixReadLayout,
)

__all__ = [
    "RAW",
    "LevelMixRawRead",
    "attach_level_mix_raw_read",
    "build_raw_read_layout",
    "copy_level1_rows",
    "level1_rows",
    "reads_raw_rows",
    "request_key_pages",
    "request_rows",
]


class LevelMixRawRead(LevelMixRead):
    """The DSA family's reader of a low GPU level that holds ``raw`` pages (the level-0 bytes of a block).

    Piece "gather", the default connection only: after top-k every selected row is copied into a scratch row
    from the level its block is in. No kernel of the family reads a row of this level where it lies (its page
    stride is not the level-0 pool's), so ``direct`` is not offered: asked for, the reader takes ``convert``
    and the attach line says so.
    """

    connections = frozenset({READ_CONVERT})
    #: The low format of the pages this reader reads.
    low_format = RAW
    #: What ``LevelMixBatch`` asks: the rows of this level are level-0 bytes, copied, never decoded.
    reads_raw_rows = True

    def rows_view(self, local_layer: int, row_bytes: int) -> torch.Tensor:
        """The latent rows of a layer in ``gpu.lo``: ``[slots, tokens_per_block, 1, row_bytes]`` uint8, strided
        (slot ``s`` starts ``s * page_bytes`` after slot 0)."""
        return self.buffer_view(local_layer, KEY_ROLE, row_bytes)


def reads_raw_rows(reader: object) -> bool:
    """Whether the reader's ``gpu.lo`` pages hold level-0 bytes (the ``raw`` format)."""
    return bool(getattr(reader, "reads_raw_rows", False))


def build_raw_read_layout(manager: object) -> LevelMixReadLayout:
    """Where the buffers of the latent layers' layer group are inside a ``raw`` page of ``gpu.lo``.

    Args:
        manager: The DSA-family ``KVCacheManagerV2`` (its ``impl`` was built with a read-in-place level and the
            lossless default codec as the codec of the low levels).

    Raises:
        ValueError: The manager has no read-in-place level, its latent layers are in several layer groups, or
            the page the native manager holds is not the page the lossless codec writes.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native = manager.impl
    level = getattr(native, "read_in_place_level", None)
    if level is None:
        raise ValueError("Level-mix read: the KV cache manager has no read-in-place cache level")
    level = int(level)
    tokens_per_block = int(manager.tokens_per_block)
    groups = {int(native.get_layer_group_id(local)) for local in range(int(manager.num_local_layers))}
    if len(groups) != 1:
        raise ValueError(f"Level-mix read: the latent layers are in several layer groups {sorted(groups)}")
    group = groups.pop()
    # No geometry: every buffer of the page is listed as a buffer that is held unchanged.
    page = raw_page_layouts(native, tokens_per_block, {}).get(group)
    if page is None:
        raise ValueError(f"Level-mix read: the lossless codec lays out no page for layer group {group}")
    page_bytes = int(native.get_in_place_page_bytes(group))
    if page_bytes != page.cold_page_bytes:
        raise ValueError(
            f"Level-mix read: the read-in-place level holds pages of {page_bytes} bytes but the lossless "
            f"codec writes {page.cold_page_bytes} bytes for layer group {group}"
        )
    pool_group = native.get_life_cycle_pool_group_indices(CacheLevel(level))[group]
    num_slots = int(native.get_storage_statistics(CacheLevel(level))[pool_group].total)
    buffer_offsets = {
        (int(layer_id), str(role)): (int(offset), int(nbytes)) for layer_id, role, offset, nbytes in page.other_buffers
    }
    key_layers = sorted(layer_id for layer_id, role in buffer_offsets if role == KEY_ROLE)
    if not key_layers:
        raise ValueError(f"Level-mix read: layer group {group} holds no latent ({KEY_ROLE!r}) buffer")
    return LevelMixReadLayout(
        level=level,
        layer_group_id=group,
        tokens_per_block=tokens_per_block,
        pool_base=int(native.get_in_place_pool_base_address(group)),
        page_bytes=page_bytes,
        num_slots=num_slots,
        # A row of this level is named by (slot, token): ``slot * tokens_per_block + token``, per layer.
        rows_per_page=tokens_per_block,
        key_row_offsets={layer_id: 0 for layer_id in key_layers},
        buffer_offsets=buffer_offsets,
    )


def attach_level_mix_raw_read(manager: object, codec_provider: object) -> Optional[LevelMixRawRead]:
    """Give a DSA-family manager its :class:`LevelMixRawRead`, when it has a read-in-place level whose pages
    the lossless ``raw`` codec writes.

    Called once by the manager's ``attach_level_mix_reader`` after its native manager exists. Returns None
    when the manager has no read-in-place level or the provider is not the ``raw`` one.
    """
    if getattr(manager.impl, "read_in_place_level", None) is None:
        return None
    if getattr(codec_provider, "low_format", None) != RAW:
        return None
    reader = LevelMixRawRead(build_raw_read_layout(manager))
    reader.attach(manager)
    return reader


# ---- the rows of the low GPU level, in level-0 bytes -------------------------------------------------------------

_tables: dict = {}


def _record_tables(device: torch.device) -> _Tables:
    tables = _tables.get(device)
    if tables is None:
        tables = _tables[device] = _Tables(device)
    return tables


def level1_rows(
    reader: LevelMixRead, local_layer: int, slots: torch.Tensor, tokens: torch.Tensor, row_bytes: int
) -> torch.Tensor:
    """The level-0 bytes of latent rows that sit in ``gpu.lo``.

    Args:
        reader: The manager's reader (``LevelMixRead`` of the ``fp8rope`` records, or :class:`LevelMixRawRead`).
        local_layer: Manager (local) layer id.
        slots: ``[n]`` int64 on the device: the ``gpu.lo`` slot of each row's block (every entry is a slot).
        tokens: ``[n]`` int64: the token of each row inside its block.
        row_bytes: Bytes of one level-0 row.

    Returns:
        ``[n, row_bytes]`` uint8: a copy for ``raw`` pages; for the records what the codec's decode gives
        (the bytes the NVFP4 MLA gather writes for the same record).
    """
    layout = reader.layout
    if reads_raw_rows(reader):
        return reader.rows_view(local_layer, row_bytes)[slots, tokens, 0]
    if row_bytes != LATENT_DIM:
        raise NotImplementedError(
            f"Level-mix read: the fp8rope records hold FP8 latent rows of {LATENT_DIM} bytes, not {row_bytes}"
        )
    records = torch.as_strided(
        reader.pool_bytes(),
        (layout.num_slots, layout.tokens_per_block, RECORD_BYTES),
        (layout.page_bytes, RECORD_BYTES, 1),
        layout.key_row_offsets[int(local_layer)] * RECORD_BYTES,
    )[slots, tokens]
    return decode_records(records, _record_tables(records.device))


def copy_level1_rows(reader: LevelMixRawRead, local_layer: int, rows1: torch.Tensor, scratch: torch.Tensor) -> None:
    """Copy the selected rows of ``raw`` pages into scratch rows: ``scratch[i] = row rows1[i]`` where
    ``rows1[i] >= 0``; a scratch row whose entry is negative is left as it is.

    Fixed-shape tensor operations only (no mask indexing), so a captured CUDA graph replays the copy.

    Args:
        reader: The manager's :class:`LevelMixRawRead`.
        local_layer: Manager (local) layer id.
        rows1: int32, any shape of ``n`` entries: ``slot * tokens_per_block + token`` of each row, -1 for none.
        scratch: At least ``n`` rows of the level-0 row width, of any element type.
    """
    count = rows1.numel()
    if count == 0:
        return
    row_bytes = scratch.shape[-1] * scratch.element_size()
    out = scratch.view(torch.uint8).reshape(-1, row_bytes)[:count]
    flat = rows1.reshape(-1).long()
    valid = flat >= 0
    safe = flat.clamp(min=0)
    tokens_per_block = int(reader.layout.tokens_per_block)
    rows = level1_rows(
        reader, local_layer, torch.div(safe, tokens_per_block, rounding_mode="floor"), safe % tokens_per_block,
        row_bytes,
    )
    out.copy_(torch.where(valid.unsqueeze(1), rows, out))


def request_rows(
    reader: LevelMixRead,
    local_layer: int,
    level0_pages: torch.Tensor,
    level0_page_ids: Sequence[int],
    level1_slots: Sequence[int],
    num_rows: int,
    *,
    request_id: object = None,
) -> torch.Tensor:
    """The first ``num_rows`` latent rows of one request, each block read from the level it is in.

    Args:
        reader: The manager's reader.
        local_layer: Manager (local) layer id.
        level0_pages: The layer's level-0 rows as ``[pages, tokens_per_block, row elements]`` (any element type).
        level0_page_ids: Per block of the request, its page in ``level0_pages``; negative when the block is
            not in level 0.
        level1_slots: Per block, its slot in ``gpu.lo``; negative when it is not there.
        num_rows: Rows to return.
        request_id: For the error message.

    Returns:
        ``[num_rows, row elements]`` in the element type of ``level0_pages``.

    Raises:
        RuntimeError: A block the rows span has no page in either level.
    """
    tokens_per_block = int(level0_pages.shape[1])
    row_bytes = int(level0_pages.shape[2]) * level0_pages.element_size()
    num_blocks = -(-num_rows // tokens_per_block)
    device = level0_pages.device
    blocks = []
    token = torch.arange(tokens_per_block, dtype=torch.int64, device=device)
    for block in range(num_blocks):
        page = int(level0_page_ids[block]) if block < len(level0_page_ids) else -1
        slot = int(level1_slots[block]) if block < len(level1_slots) else -1
        if page >= 0:
            blocks.append(level0_pages[page])
        elif slot >= 0:
            low = level1_rows(reader, local_layer, torch.full_like(token, slot), token, row_bytes)
            blocks.append(low.view(level0_pages.dtype).view(tokens_per_block, -1))
        else:
            raise RuntimeError(
                f"Level-mix read: block {block} of request {request_id} has no page in gpu.hi and none in "
                "gpu.lo: attention would read another page for it"
            )
    if not blocks:
        return level0_pages.new_empty((0, level0_pages.shape[2]))
    return torch.cat(blocks, dim=0)[:num_rows]


def request_key_pages(
    level0_pages: torch.Tensor,
    level1_pages: torch.Tensor,
    level0_page_ids: Sequence[int],
    level1_slots: Sequence[int],
    num_blocks: int,
    *,
    request_id: object = None,
) -> torch.Tensor:
    """The indexer key pages of one request, block after block, each read from the level it is in.

    Args:
        level0_pages: The layer's indexer keys in level 0, ``[pages, ...]`` (one page = the bytes of a block).
        level1_pages: The same buffer in ``gpu.lo`` (``LevelMixRead.buffer_view``), ``[slots, ...]`` with the
            page shape of ``level0_pages``.
        level0_page_ids: Per block, its page in ``level0_pages``; negative when the block is not in level 0.
        level1_slots: Per block, its slot in ``gpu.lo``; negative when it is not there.
        num_blocks: Blocks to return.
        request_id: For the error message.

    Returns:
        ``[num_blocks, page bytes]`` uint8, a private copy: page ``b`` holds the keys of the request's block ``b``.
    """
    pages = []
    for block in range(num_blocks):
        page = int(level0_page_ids[block]) if block < len(level0_page_ids) else -1
        slot = int(level1_slots[block]) if block < len(level1_slots) else -1
        if slot >= 0:
            pages.append(level1_pages[slot].reshape(-1).view(torch.uint8))
        elif page >= 0:
            pages.append(level0_pages[page].reshape(-1).view(torch.uint8))
        else:
            raise RuntimeError(
                f"Level-mix read: block {block} of request {request_id} has no indexer key page in gpu.hi and "
                "none in gpu.lo"
            )
    if not pages:
        return level0_pages.new_empty((0, 0)).view(torch.uint8)
    return torch.stack(pages, dim=0)
