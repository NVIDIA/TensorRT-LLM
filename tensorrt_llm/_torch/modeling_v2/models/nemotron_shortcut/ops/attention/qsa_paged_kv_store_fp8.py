# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quantize K/V rows to E4M3 with per-token FP32 scales and scatter them into HND FP8 pages.

The K and V scales of a token go to its packed FP8 index-key page, whose format
`index_key_store_fp8` describes.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..spans import one_device, plain_bits, spans_apart
from .index_key_store_fp8 import (
    FP8_PAGE_SCALE_BYTES,
    INDEX_DIM,
    K_SCALE,
    MAX_PAGE_STRIDE,
    MAX_PAGES,
    MAX_ROW_STRIDE,
    MAX_ROWS,
    PAGE_SIZES,
    V_SCALE,
    fp8_page_scale_ptrs,
    fp8_page_scales,
    quantize_fp8_rows,
    written_rows,
)

#: The attention head widths of the family's checkpoints.
HEAD_DIMS = (64, 128, 256)

_FP8_MAX = tl.constexpr(448.0)
_SCALE_FLOOR = tl.constexpr(1e-12)
_K_SCALE = tl.constexpr(K_SCALE)
_V_SCALE = tl.constexpr(V_SCALE)


@triton.jit
def _qsa_paged_kv_store_fp8_kernel(
    k,
    k_row_stride,
    v,
    v_row_stride,
    k_cache,
    k_page_stride,
    k_token_stride,
    v_cache,
    v_page_stride,
    v_token_stride,
    page,
    slot_stride,
    request_indices,
    logical_positions,
    block_table,
    block_table_stride,
    NUM_REQUESTS: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    TPB: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    INDEX_DIM: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    request = tl.load(request_indices + r).to(tl.int64)
    position = tl.load(logical_positions + r).to(tl.int64)
    if request < 0 or request >= NUM_REQUESTS or position < 0:
        return
    column = position // TPB
    if column >= PAGE_TABLE_WIDTH:
        return
    slot = tl.load(block_table + request * block_table_stride + column).to(tl.int64)
    if slot < 0 or slot >= NUM_PAGES:
        return
    token = position % TPB
    d = tl.arange(0, HEAD_DIM)
    k_row = tl.load(k + r * k_row_stride + d).to(tl.float32)
    v_row = tl.load(v + r * v_row_stride + d).to(tl.float32)
    k_scale = tl.maximum(tl.max(tl.abs(k_row), axis=0) * (1.0 / _FP8_MAX), _SCALE_FLOOR)
    v_scale = tl.maximum(tl.max(tl.abs(v_row), axis=0) * (1.0 / _FP8_MAX), _SCALE_FLOOR)
    k_quantized = tl.clamp(k_row * tl.math.div_rn(1.0, k_scale), -_FP8_MAX, _FP8_MAX)
    v_quantized = tl.clamp(v_row * tl.math.div_rn(1.0, v_scale), -_FP8_MAX, _FP8_MAX)
    tl.store(
        k_cache + slot * k_page_stride + token * k_token_stride + d,
        k_quantized.to(tl.float8e4nv),
    )
    tl.store(
        v_cache + slot * v_page_stride + token * v_token_stride + d,
        v_quantized.to(tl.float8e4nv),
    )
    scales = fp8_page_scale_ptrs(page, slot_stride, slot, token, TPB, INDEX_DIM)
    tl.store(scales + _K_SCALE, k_scale)
    tl.store(scales + _V_SCALE, v_scale)


def _kv_apart(k_cache: torch.Tensor, v_cache: torch.Tensor) -> bool:
    """Whether the K and V caches share no byte: their byte ranges do not meet, or they are the K
    and V planes of one pool. Planes have equal strides, and V lies a fixed number of bytes from
    K that keeps each V plane inside its page and outside the K plane. The caches hold dense
    token rows, so a plane is `tpb * D` bytes."""
    if spans_apart(k_cache, v_cache):
        return True
    if k_cache.stride() != v_cache.stride():
        return False
    _, _, tpb, head_dim = k_cache.shape
    plane, page = tpb * head_dim, k_cache.stride(0)
    offset = abs(v_cache.data_ptr() - k_cache.data_ptr())
    return plane <= offset and (k_cache.shape[0] <= 1 or offset + plane <= page)


class QsaPagedKvStoreFp8(OpWrapper):
    """Write E4M3 K/V rows into HND FP8 pages and their FP32 scales into the FP8 index pages.

    `k`, `v` `[N, 1, D]` BF16 with unit last-dim stride, rows of the fused QKV projection.
    `k_cache`, `v_cache` `[slots, 1, tpb, D]` E4M3 HND views of dense token rows.
    `index_page` `[slots, tpb, 1, index_dim + 16]` uint8 holds the
    K and V scales in words 1 and 2 of each token's scale-plane entry; this op leaves the
    index key and its scale alone. `block_table` `[requests, pages]` int32 maps a request's
    logical page to its lifecycle slot (-1 when unallocated). A row whose request, position or
    page is out of range writes nothing. Returns `(k_cache, v_cache, index_page)`.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode rows of 64-column heads, the narrowest of HEAD_DIMS, across aligned, "
            "mid-page and unallocated (-1) positions",
            spec=dict(
                head_dim=64,
                index_dim=128,
                tokens_per_block=32,
                pages=16,
                slots=4,
                width=8,
                segments=((0, 1), (31, 1), (32, 1), (65, 1)),
                unallocated_row=3,
            ),
        ),
        Cell(
            why="prefill rows crossing 16-token pages of strided multi-layer HND planes",
            spec=dict(
                head_dim=256,
                index_dim=128,
                tokens_per_block=16,
                pages=24,
                slots=4,
                width=8,
                segments=((0, 64), (5, 40)),
                slot_pages=6,
                layer=2,
            ),
        ),
        Cell(
            why="chunk after a prefix in 64-token pages",
            spec=dict(
                head_dim=256,
                index_dim=128,
                tokens_per_block=64,
                pages=12,
                slots=2,
                width=4,
                segments=((60, 70), (0, 3)),
            ),
        ),
    )

    note = """
    Each row is quantized on its own: `max(amax * fp32(1 / 448), 1e-12)`, a multiply by the
    IEEE reciprocal and round-to-nearest-even E4M3, which `quantize_fp8_rows` repeats. The page
    holds one K and one V scale per token, so the op serves one KV head. Rows are written
    independently, so `is_valid` rejects two rows that write one token of one page, caches that
    share bytes, and an input that shares bytes with a cache. K and V may be two planes of each
    page of one pool. Rows are quantized as `quantize_fp8_rows` does for finite values.

    `is_valid` admits the deployment domain: heads of `HEAD_DIMS`, 128-wide index keys, 16-, 32-
    or 64-token pages, at most `MAX_ROWS` rows and `MAX_PAGES` pages a request, row strides of
    at most 2**20 elements and page strides below 2**31 bytes. Rows, requests, slots and tokens
    are 64-bit in the kernel.
    """

    def __call__(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        index_page: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = k.shape[0]
        if rows:
            _qsa_paged_kv_store_fp8_kernel[(rows,)](
                k,
                k.stride(0),
                v,
                v.stride(0),
                k_cache,
                k_cache.stride(0),
                k_cache.stride(2),
                v_cache,
                v_cache.stride(0),
                v_cache.stride(2),
                index_page,
                index_page.stride(0),
                request_indices,
                logical_positions,
                block_table,
                block_table.stride(0),
                NUM_REQUESTS=block_table.shape[0],
                PAGE_TABLE_WIDTH=block_table.shape[1],
                NUM_PAGES=k_cache.shape[0],
                TPB=tokens_per_block,
                HEAD_DIM=k.shape[2],
                INDEX_DIM=index_page.shape[3] - FP8_PAGE_SCALE_BYTES,
                num_warps=4,
            )
        return k_cache, v_cache, index_page

    def reference(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        index_page: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The K, V and index pages after the writes; nothing is mutated."""
        k_out, v_out, page_out = k_cache.clone(), v_cache.clone(), index_page.clone()
        scales = fp8_page_scales(page_out)
        k_values, k_scales = quantize_fp8_rows(k[:, 0])
        v_values, v_scales = quantize_fp8_rows(v[:, 0])
        num_pages = k_cache.shape[0]
        num_requests, width = block_table.shape
        for row, (req, pos) in enumerate(
            zip(request_indices.tolist(), logical_positions.tolist(), strict=True)
        ):
            if req < 0 or req >= num_requests or pos < 0:
                continue
            col, token = divmod(pos, tokens_per_block)
            if col >= width:
                continue
            slot = int(block_table[req, col])
            if slot < 0 or slot >= num_pages:
                continue
            k_out[slot, 0, token] = k_values[row]
            v_out[slot, 0, token] = v_values[row]
            scales[slot, token, K_SCALE] = k_scales[row]
            scales[slot, token, V_SCALE] = v_scales[row]
        return k_out, v_out, page_out

    def is_valid(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        index_page: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
    ) -> None:
        head_dim = k.shape[-1]
        index_dim = index_page.shape[-1] - FP8_PAGE_SCALE_BYTES
        tpb = tokens_per_block
        tensors = (k, v, k_cache, v_cache, index_page, request_indices, logical_positions)
        assert plain_bits(*tensors, block_table), (
            "the kernel reads the stored bits: no negated or conjugated view"
        )
        assert k.ndim == 3 and v.shape == k.shape and k.shape[1] == 1
        assert k.dtype == v.dtype == torch.bfloat16 and k.stride(2) == 1 and v.stride(2) == 1
        assert k_cache.ndim == 4 and v_cache.shape == k_cache.shape
        assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        assert k_cache.shape[1:] == (1, tpb, head_dim)
        assert index_page.ndim == 4 and index_page.dtype == torch.uint8
        assert index_page.shape[:3] == (k_cache.shape[0], tpb, 1)
        assert index_page.stride()[1:] == (index_page.shape[3], index_page.shape[3], 1)
        assert index_page.stride(0) % 16 == 0
        assert index_page.data_ptr() % 16 == 0, "the FP32 scale words are read at aligned addresses"
        assert index_page.storage_offset() % 4 == 0, (
            "the scale plane views as FP32: the pages' storage offset is a multiple of 4"
        )
        assert block_table.ndim == 2 and block_table.dtype == torch.int32
        assert block_table.stride(1) == 1
        assert request_indices.shape == (k.shape[0],) == logical_positions.shape
        assert request_indices.dtype in (torch.int32, torch.int64)
        assert logical_positions.dtype in (torch.int32, torch.int64)
        assert request_indices.is_contiguous() and logical_positions.is_contiguous()
        assert head_dim in HEAD_DIMS and index_dim == INDEX_DIM and tpb in PAGE_SIZES, (
            "the heads are 64, 128 or 256 wide, the index keys 128, the pages 16 to 64 tokens"
        )
        assert k.shape[0] <= MAX_ROWS and block_table.shape[1] <= MAX_PAGES, (
            "a step holds at most 32768 rows, a request at most 65536 pages"
        )
        assert max(k.stride(0), v.stride(0), block_table.stride(0)) <= MAX_ROW_STRIDE, (
            "the rows and the block table have row strides of at most 2**20 elements"
        )
        slots, width = k_cache.shape[0], index_page.shape[3]
        for cache in (k_cache, v_cache):
            assert cache.stride()[2:] == (head_dim, 1), "the caches hold dense token rows"
            assert cache.stride(0) <= MAX_PAGE_STRIDE, "the page stride is below 2**31 bytes"
            assert slots <= 1 or cache.stride(0) >= tpb * head_dim, (
                "the K and V pages do not overlap"
            )
        assert index_page.stride(0) <= MAX_PAGE_STRIDE, "the page stride is below 2**31 bytes"
        assert slots <= 1 or index_page.stride(0) >= tpb * width, "the index pages do not overlap"
        assert one_device(*tensors, block_table), "the kernel reads every tensor on one device"
        assert _kv_apart(k_cache, v_cache), (
            "K and V are two caches: two byte ranges, or the two planes of each page of a pool"
        )
        assert spans_apart(index_page, k_cache) and spans_apart(index_page, v_cache), (
            "the index pages share no byte with K or V"
        )
        inputs = (k, v, request_indices, logical_positions, block_table)
        caches = (k_cache, v_cache, index_page)
        assert all(spans_apart(c, t) for c in caches for t in inputs), (
            "the caches share no byte with an input"
        )
        live, tokens = written_rows(request_indices, logical_positions, block_table, 1, slots, tpb)
        assert tokens.unique().numel() == tokens.numel(), "two rows write one token of one page"
        assert bool(torch.isfinite(k[live]).all() and torch.isfinite(v[live]).all()), (
            "a written K or V row is finite"
        )


qsa_paged_kv_store_fp8 = QsaPagedKvStoreFp8()
