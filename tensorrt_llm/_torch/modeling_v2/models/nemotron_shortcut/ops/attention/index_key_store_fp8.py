# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the FP8 E4M3 index key and its FP32 scale of each token into its packed FP8 page.

An FP8 KV cache keeps one packed INDEX_KEY page per attention layer and lifecycle slot. The
ops take the pages as bytes `[slots, tpb, 1, index_dim + 16]`. That shape only counts the
bytes of a page. Inside each page the bytes are planar:

- bytes `[0, tpb * index_dim)` hold the E4M3 index keys `[tpb, index_dim]`, row-major;
- bytes `[tpb * index_dim, tpb * (index_dim + 16))` hold four FP32 words per token
  `[tpb, 4]`: the scales of the index key, the K row and the V row of the token, then one
  pad word.

Each scale is `max(amax / 448, 1e-12)` over the row of its own token. A write thus never
changes how another token is quantized. The page format is complete only with the K and V
pages that `qsa_paged_kv_store_fp8` writes.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..spans import one_device, plain_bits, spans_apart

#: Bytes per token in the scale plane of a packed FP8 index-key page.
FP8_PAGE_SCALE_BYTES = 16
#: The scale-plane word of the index-key, K and V scales of a token.
INDEX_SCALE, K_SCALE, V_SCALE = 0, 1, 2
_FP8_MAX = tl.constexpr(448.0)
_SCALE_FLOOR = tl.constexpr(1e-12)
_SCALE_WORDS = tl.constexpr(FP8_PAGE_SCALE_BYTES // 4)
_INDEX_SCALE = tl.constexpr(INDEX_SCALE)

#: The deployment domain of the FP8 index pages. The indexer's keys are 128 wide, and the cells
#: take the page sizes of the deployment.
INDEX_DIM = 128
PAGE_SIZES = (16, 32, 64)
#: Rows of one step: four times the 8192-token steps of the deployment's largest batch.
MAX_ROWS = 32768
#: Page-table columns of one request: 2**20 tokens in 16-token pages. 2**20 is 64 times the
#: deployment's largest `max_seq_len`, 16384: a bound with a margin, not a context the model
#: supports.
MAX_PAGES = 65536
#: Largest row stride of a vector or table in elements, and largest page stride in bytes.
MAX_ROW_STRIDE = 2**20
MAX_PAGE_STRIDE = 2**31 - 1


@triton.jit
def fp8_page_key_ptrs(page, slot_stride, slots, tokens, dims, D: tl.constexpr):
    """E4M3 pointers to the index-key elements `dims` of `tokens` in the pages `slots`."""
    return (page + slots * slot_stride + tokens * D + dims).to(tl.pointer_type(tl.float8e4nv))


@triton.jit
def fp8_page_scale_ptrs(page, slot_stride, slots, tokens, TPB: tl.constexpr, D: tl.constexpr):
    """FP32 pointers to the first scale word of `tokens` in the pages `slots`."""
    scales = page + slots * slot_stride + TPB * D
    return scales.to(tl.pointer_type(tl.float32)) + tokens * _SCALE_WORDS


def fp8_page_keys(index_page: torch.Tensor) -> torch.Tensor:
    """The E4M3 index-key plane `[slots, tpb, index_dim]` of packed FP8 index-key pages."""
    slots, tpb, _, width = index_page.shape
    index_dim = width - FP8_PAGE_SCALE_BYTES
    flat = index_page.as_strided((slots, tpb * width), (index_page.stride(0), 1))
    return flat[:, : tpb * index_dim].view(torch.float8_e4m3fn).unflatten(1, (tpb, index_dim))


def fp8_page_scales(index_page: torch.Tensor) -> torch.Tensor:
    """The FP32 scale plane `[slots, tpb, 4]` of packed FP8 index-key pages. A view as FP32
    needs a storage offset of the pages that is a multiple of 4."""
    slots, tpb, _, width = index_page.shape
    index_dim = width - FP8_PAGE_SCALE_BYTES
    flat = index_page.as_strided((slots, tpb * width), (index_page.stride(0), 1))
    return flat[:, tpb * index_dim :].view(torch.float32).unflatten(1, (tpb, 4))


def written_rows(
    requests: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    table_scale: int,
    slots: int,
    tpb: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Which rows an FP8 store writes, and the page token `slot * tpb + position % tpb` of each.

    A store writes a row whose request indexes `table`, whose position is at least 0 and inside
    the table, and whose page `table[request, position // tpb] // table_scale` is allocated and
    below `slots`; it skips every other row. Reads the vectors back to the host, for `is_valid`.
    """
    request, position = requests.long(), positions.long()
    rows, width = table.shape
    column = torch.div(position, tpb, rounding_mode="floor")
    live = (request >= 0) & (request < rows) & (position >= 0) & (column < width)
    offset = torch.full_like(request, -1)
    offset[live] = table[request[live], column[live]].long()
    slot = torch.div(offset, table_scale, rounding_mode="floor")
    live &= (offset >= 0) & (slot < slots)
    return live, (slot * tpb + position % tpb)[live]


def quantize_fp8_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 values and FP32 scales of each row of `rows` `[..., D]`, as the FP8 kernels round."""
    wide = rows.float()
    scales = (wide.abs().amax(dim=-1) * (1.0 / 448.0)).clamp_min(1e-12)
    quantized = (wide * (1.0 / scales)[..., None]).clamp(-448.0, 448.0)
    return quantized.to(torch.float8_e4m3fn), scales


@triton.jit
def _index_key_store_fp8_kernel(
    keys,
    keys_stride,
    page,
    slot_stride,
    offsets,
    offsets_stride,
    row_req,
    row_pos,
    slot_scale,
    NUM_REQUESTS: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    TPB: tl.constexpr,
    D: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    b = tl.load(row_req + r).to(tl.int64)
    pos = tl.load(row_pos + r).to(tl.int64)
    if b < 0 or b >= NUM_REQUESTS or pos < 0:
        return
    column = pos // TPB
    if column >= PAGE_TABLE_WIDTH:
        return
    page_offset = tl.load(offsets + b * offsets_stride + column)
    if page_offset < 0:
        return
    slot = (page_offset // slot_scale).to(tl.int64)
    if slot >= NUM_SLOTS:
        return
    d = tl.arange(0, D)
    key = tl.load(keys + r * keys_stride + d).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(key), axis=0) * (1.0 / _FP8_MAX), _SCALE_FLOOR)
    quantized = tl.clamp(key * tl.math.div_rn(1.0, scale), -_FP8_MAX, _FP8_MAX)
    token = pos % TPB
    tl.store(fp8_page_key_ptrs(page, slot_stride, slot, token, d, D), quantized.to(tl.float8e4nv))
    tl.store(fp8_page_scale_ptrs(page, slot_stride, slot, token, TPB, D) + _INDEX_SCALE, scale)


class IndexKeyStoreFp8(OpWrapper):
    """In place: quantize each row of `keys` to E4M3 with its own FP32 scale and write both into
    the packed FP8 index-key page of the row's token. Returns None.

    `keys` `[N, D]` BF16 with unit last-dim stride (a column slice of a wider projection is
    fine). `index_page` is the layer's packed FP8 index-key view `[slots, tpb, 1, D + 16]`
    uint8; its slot dimension may be strided, and each slot holds one dense page. `k_offsets`
    `[B, max_blocks]` int32 is the K plane of the attention pool's block
    offsets, so the slot of a page is its offset divided by `slot_scale`. `row_req` and `row_pos`
    (int32 `[N]`) name the request and the absolute position of each row. A row whose request,
    position or page is out of range, or whose page is unallocated (-1), writes nothing.
    """

    ARCHS = frozenset({Arch.SM_90})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode rows at page starts, mid-page and page ends, 32-token pages",
            spec=dict(tpb=32, rows=(1, 1, 1, 1), past=(0, 40, 63, 300)),
        ),
        Cell(
            why="prefill chunks crossing 16-token pages, with an unallocated page",
            spec=dict(tpb=16, rows=(37, 5), past=(0, 61), unallocated=(1, 4)),
        ),
        Cell(
            why="short chunks after a prefix, 64-token pages",
            spec=dict(tpb=64, rows=(3, 3, 3), past=(61, 128, 999)),
        ),
    )

    note = """
    The slot arithmetic is that of `index_key_store`. The kernel computes the scale as
    `max(amax * fp32(1 / 448), 1e-12)`, multiplies by its IEEE reciprocal and rounds to E4M3 to
    nearest even, which `quantize_fp8_rows` repeats in plain torch, for finite keys. Rows are
    written independently, so `is_valid` rejects two rows that write one token of one page, and
    an input that shares bytes with the pages.

    `is_valid` admits the deployment domain: 128-wide keys, 16-, 32- or 64-token pages, at most
    `MAX_ROWS` rows and `MAX_PAGES` pages a request, row strides of at most 2**20 elements and
    page strides below 2**31 bytes. Rows, requests, slots and tokens are 64-bit in the kernel,
    and a token's place in its page stays below 64 * 144 bytes.
    """

    def __call__(
        self,
        keys: torch.Tensor,
        index_page: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_pos: torch.Tensor,
    ) -> None:
        n, d = keys.shape
        if n == 0:
            return
        _index_key_store_fp8_kernel[(n,)](
            keys,
            keys.stride(0),
            index_page,
            index_page.stride(0),
            k_offsets,
            k_offsets.stride(0),
            row_req,
            row_pos,
            slot_scale,
            NUM_REQUESTS=k_offsets.shape[0],
            PAGE_TABLE_WIDTH=k_offsets.shape[1],
            NUM_SLOTS=index_page.shape[0],
            TPB=index_page.shape[1],
            D=d,
            num_warps=4,
        )

    def reference(
        self,
        keys: torch.Tensor,
        index_page: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_pos: torch.Tensor,
    ) -> torch.Tensor:
        """The pages after the writes; nothing is mutated."""
        out = index_page.clone()
        key_plane, scale_plane = fp8_page_keys(out), fp8_page_scales(out)
        slots, tpb = index_page.shape[:2]
        num_requests, width = k_offsets.shape
        quantized, scales = quantize_fp8_rows(keys)
        for r, (b, pos) in enumerate(zip(row_req.tolist(), row_pos.tolist())):
            if not 0 <= b < num_requests or pos < 0 or pos // tpb >= width:
                continue
            offset = int(k_offsets[b, pos // tpb])
            if offset < 0 or offset // slot_scale >= slots:
                continue
            slot = offset // slot_scale
            key_plane[slot, pos % tpb] = quantized[r]
            scale_plane[slot, pos % tpb, INDEX_SCALE] = scales[r]
        return out

    def is_valid(
        self,
        keys: torch.Tensor,
        index_page: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_pos: torch.Tensor,
    ) -> None:
        d = keys.shape[-1]
        assert plain_bits(keys, index_page, k_offsets, row_req, row_pos), (
            "the kernel reads the stored bits: no negated or conjugated view"
        )
        assert (
            keys.dim() == 2
            and keys.stride(1) == 1
            and keys.dtype == torch.bfloat16
            and d >= 16
            and d & (d - 1) == 0
            and index_page.dim() == 4
            and index_page.dtype == torch.uint8
            and index_page.shape[2] == 1
            and index_page.shape[3] == d + FP8_PAGE_SCALE_BYTES
            and index_page.stride()[1:] == (index_page.shape[3], index_page.shape[3], 1)
            and index_page.stride(0) % 16 == 0
            and index_page.data_ptr() % 16 == 0
            and k_offsets.dtype == torch.int32
            and k_offsets.stride(1) == 1
            and row_req.dtype == torch.int32
            and row_pos.dtype == torch.int32
            and row_req.numel() == keys.shape[0] == row_pos.numel()
            and slot_scale > 0
        ), "IndexKeyStoreFp8 received unsupported inputs"
        assert index_page.storage_offset() % 4 == 0, (
            "the scale plane views as FP32: the pages' storage offset is a multiple of 4"
        )
        assert (
            k_offsets.dim() == 2
            and row_req.dim() == row_pos.dim() == 1
            and row_req.is_contiguous()
            and row_pos.is_contiguous()
        ), "the kernel reads row_req and row_pos as packed vectors, one entry per key row"
        slots, tpb, _, width = index_page.shape
        assert d == INDEX_DIM and tpb in PAGE_SIZES, "the keys are 128 wide, the pages 16 to 64"
        assert keys.shape[0] <= MAX_ROWS and k_offsets.shape[1] <= MAX_PAGES, (
            "a step holds at most 32768 rows, a request at most 65536 pages"
        )
        assert max(keys.stride(0), k_offsets.stride(0)) <= MAX_ROW_STRIDE, (
            "the key rows and the page table have row strides of at most 2**20 elements"
        )
        assert index_page.stride(0) <= MAX_PAGE_STRIDE, "the page stride is below 2**31 bytes"
        assert slots <= 1 or index_page.stride(0) >= tpb * width, "the pages do not overlap"
        assert one_device(keys, index_page, k_offsets, row_req, row_pos), (
            "the kernel reads every tensor on one device"
        )
        assert all(spans_apart(index_page, t) for t in (keys, k_offsets, row_req, row_pos)), (
            "the pages share no byte with an input"
        )
        live, tokens = written_rows(row_req, row_pos, k_offsets, slot_scale, slots, tpb)
        assert tokens.unique().numel() == tokens.numel(), "two rows write one token of one page"
        assert bool(torch.isfinite(keys[live]).all()), "a written key is finite"


index_key_store_fp8 = IndexKeyStoreFp8()
