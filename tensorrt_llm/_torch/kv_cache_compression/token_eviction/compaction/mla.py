# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Copy one latent row per token along with any associated sparse index data."""

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import torch
import triton
import triton.language as tl

from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from .common import KVLayout, TokenMoves


class MLABufferLayout(NamedTuple):
    """One row in the kernel's address table. Width and stride count 32-bit words."""

    base_address: int
    pool_id: int
    page_index_scale: int
    slot_stride_words: int
    words_per_token: int


def build_mla_compaction_layout(
    manager: "KVCacheManagerV2", layout: "KVLayout"
) -> list[MLABufferLayout]:
    """Describe all buffers that must follow a single set of retained positions."""
    if (
        layout.swa_layers
        or layout.swa_window is not None
        or layout.dense_layers != tuple(range(len(layout.layer_pools)))
    ):
        raise ValueError("MLA compaction requires one decision across all local layers")
    buffers: list[MLABufferLayout] = []
    block = manager.tokens_per_block
    for layer, latent, pool_id in zip(
        manager.pp_layers, layout.layer_pools, layout.layer_pool_ids, strict=True
    ):
        local = manager.layer_offsets[layer]
        roles = {buf.role for buf in manager.kv_cache_manager_py_config.layers[local].buffers}
        if roles not in ({Role.KEY}, {Role.KEY, Role.INDEX_KEY}):
            # TODO: Include the extra buffers of compressed histories and quantized latents.
            raise ValueError(f"Unsupported MLA cache roles for layer {layer}: {roles}")
        if (
            latent.dtype not in (torch.bfloat16, torch.float16)
            or latent.shape[1:4] != (1, 1, block)
            or not latent.is_cuda
            or not latent.is_contiguous()
            or latent.shape[-1] % 2
        ):
            raise ValueError("MLA compaction requires one contiguous BF16 or FP16 latent per token")
        scale = manager.get_layer_page_index_scale(layer)
        if scale != int(manager.index_scales[pool_id]) or scale < 1:
            raise ValueError("MLA compaction requires one page-index scale per pool")
        # Each KVCM view already starts at its layer's base address.
        words_per_token = latent.shape[-1] // 2
        row = MLABufferLayout(
            base_address=latent.data_ptr(),
            pool_id=pool_id,
            page_index_scale=scale,
            slot_stride_words=scale * block * words_per_token,
            words_per_token=words_per_token,
        )
        buffers.append(row)
        if Role.INDEX_KEY in roles:
            from .sparse_mla import build_indexer_layout

            buffers.extend(build_indexer_layout(manager, layer, row, latent.device))
    return buffers


@triton.jit
def _compact_mla_rows(
    buffer_layouts,
    page_table,
    source_positions,
    request_offsets,
    destination_starts,
    POOL_STRIDE: tl.constexpr,
    REQUEST_STRIDE: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    TILE_ROWS: tl.constexpr = 32,
    TILE_COLUMNS: tl.constexpr = 32,
):
    """One CTA owns a column range across every move in one request and buffer."""
    request = tl.program_id(0)
    layout = buffer_layouts + tl.program_id(1) * 5
    row_width = tl.load(layout + 4)
    column = tl.program_id(2) * TILE_COLUMNS
    if column >= row_width:
        return
    data = tl.load(layout).to(tl.pointer_type(tl.int32))
    pool = tl.load(layout + 1)
    page_index_scale = tl.load(layout + 2)
    slot_stride = tl.load(layout + 3)
    table = page_table + pool * POOL_STRIDE + request * REQUEST_STRIDE
    begin = tl.load(request_offsets + request)
    count = tl.load(request_offsets + request + 1) - begin
    base = tl.load(destination_starts + request)
    cols = column + tl.arange(0, TILE_COLUMNS)
    # Read the whole tile before any in-place write. Sorted source positions never move right.
    for first in range(0, count, TILE_ROWS):
        row = first + tl.arange(0, TILE_ROWS)
        valid = row < count
        src = tl.load(source_positions + begin + row, valid, 0)
        dst = base + row
        src_slot = (
            tl.load(table + src // TOKENS_PER_BLOCK, valid, 0).to(tl.int64) // page_index_scale
        )
        dst_slot = (
            tl.load(table + dst // TOKENS_PER_BLOCK, valid, 0).to(tl.int64) // page_index_scale
        )
        read = src_slot * slot_stride + (src % TOKENS_PER_BLOCK) * row_width
        write = dst_slot * slot_stride + (dst % TOKENS_PER_BLOCK) * row_width
        mask = valid[:, None] & (cols[None, :] < row_width)
        values = tl.load(data + read[:, None] + cols[None, :], mask, 0)
        tl.debug_barrier()
        tl.store(data + write[:, None] + cols[None, :], values, mask)
        tl.debug_barrier()


def build_mla_copy(
    cache: "KVCacheManagerV2",
    layout: "KVLayout",
    block_offsets: torch.Tensor,
    moves: "TokenMoves",
    rows_per_request: int,
) -> Callable[[int], None]:
    """Build the address table once. Dense MLA and DSA share the same copy kernel."""
    if rows_per_request != 1:
        raise ValueError("MLA requires one row of kept positions per request")
    buffers = build_mla_compaction_layout(cache, layout)
    table = torch.tensor(buffers, device=block_offsets.device, dtype=torch.int64)
    num_buffers = len(buffers)
    column_tiles = triton.cdiv(max(buf.words_per_token for buf in buffers), 32)
    args = (
        table,
        block_offsets,
        moves.source_positions,
        moves.request_offsets,
        moves.destination_starts,
        block_offsets.stride(0),
        block_offsets.stride(1),
        cache.tokens_per_block,
    )

    def copy_mla(request_count: int) -> None:
        _compact_mla_rows[(request_count, num_buffers, column_tiles)](*args)

    return copy_mla
