# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact one latent row per token, including the separate DSA index and scale planes."""

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from ...pyexecutor.kv_cache.kv_cache_manager_v2 import Role

if TYPE_CHECKING:
    from ...pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


def mla_planes(manager: "KVCacheManagerV2", pools, pool_ids):
    """Bind slot strides once. KVCM's shared base pointers already include each layer offset."""
    rows = []
    block = manager.tokens_per_block
    for layer, latent, pool_id in zip(manager.pp_layers, pools, pool_ids, strict=True):
        local = manager.layer_offsets[layer]
        roles = {buf.role for buf in manager.kv_cache_manager_py_config.layers[local].buffers}
        if roles not in ({Role.KEY}, {Role.KEY, Role.INDEX_KEY}):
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
        # All address arithmetic below counts 32-bit words. Copy the latent bit for bit.
        width = latent.shape[-1] // 2
        rows.append((latent.data_ptr(), pool_id, scale, scale * block * width, width))
        if Role.INDEX_KEY not in roles:
            continue
        from ...attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

        if not isinstance(manager, DSACacheManagerV2) or manager.num_pools != 1:
            raise ValueError("Sparse MLA requires a DSA index cache sharing the latent slots")
        index = manager.get_indexer_k_cache_buffers(layer)
        data_bytes = manager.index_head_dim // 2 if manager.use_fp4 else manager.index_head_dim
        scale_bytes = manager.index_head_dim // manager.quant_block_size * 4
        if (
            data_bytes % 4
            or not scale_bytes
            or index.dtype != torch.uint8
            or index.device != latent.device
            or not index.is_contiguous()
            or index.shape[1:] != (block, 1, data_bytes + scale_bytes)
        ):
            raise ValueError("Unsupported DSA index data or scale layout")
        # DSA packs all codes first, then all scales. INDEX_KEY has its own page multiplier.
        stride = manager.indexer_k_cache_page_scale * index.stride(0) // 4
        rows.append((index.data_ptr(), pool_id, scale, stride, data_bytes // 4))
        rows.append(
            (index.data_ptr() + block * data_bytes, pool_id, scale, stride, scale_bytes // 4)
        )
    return torch.tensor(rows, device=pools[0].device, dtype=torch.int64), max(
        row[-1] for row in rows
    )


@triton.jit
def _compact_mla_rows(
    planes,
    pages,
    sources,
    offsets,
    bases,
    POOL_STRIDE: tl.constexpr,
    REQUEST_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr = 32,
    COLS: tl.constexpr = 32,
):
    """One CTA owns a column range across every move in one request and plane."""
    request = tl.program_id(0)
    plane = planes + tl.program_id(1) * 5
    width = tl.load(plane + 4)
    column = tl.program_id(2) * COLS
    if column >= width:
        return
    data = tl.load(plane).to(tl.pointer_type(tl.int32))
    pool = tl.load(plane + 1)
    scale = tl.load(plane + 2)
    stride = tl.load(plane + 3)
    table = pages + pool * POOL_STRIDE + request * REQUEST_STRIDE
    begin = tl.load(offsets + request)
    count = tl.load(offsets + request + 1) - begin
    base = tl.load(bases + request)
    cols = column + tl.arange(0, COLS)
    # Sorted, unique sources never move right. Read a complete tile before overwriting it.
    for first in range(0, count, ROWS):
        row = first + tl.arange(0, ROWS)
        valid = row < count
        src = tl.load(sources + begin + row, valid, 0)
        dst = base + row
        src_slot = tl.load(table + src // BLOCK, valid, 0).to(tl.int64) // scale
        dst_slot = tl.load(table + dst // BLOCK, valid, 0).to(tl.int64) // scale
        read = src_slot * stride + (src % BLOCK) * width
        write = dst_slot * stride + (dst % BLOCK) * width
        mask = valid[:, None] & (cols[None, :] < width)
        values = tl.load(data + read[:, None] + cols[None, :], mask, 0)
        tl.debug_barrier()
        tl.store(data + write[:, None] + cols[None, :], values, mask)
        tl.debug_barrier()


def compact_mla(planes, width, block, pages, sources, offsets, bases, request_count):
    """Apply one decision per request to every local latent and indexer plane."""
    grid = (request_count, len(planes), triton.cdiv(width, 32))
    _compact_mla_rows[grid](
        planes, pages, sources, offsets, bases, pages.stride(0), pages.stride(1), block
    )
