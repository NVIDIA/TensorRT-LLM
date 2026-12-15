# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QSA sparse path's paged K/V append: this step's rows into the HND main pool."""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

# Tier-2 sourcing: a vendored Triton callable reached as ordinary Python. QSA's
# kernel plane has no torch.ops surface.
from tensorrt_llm._torch.attention.backends.sparse.qsa import kernels as _qsa_kernels
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS

#: Rows a program of the multi-row store, and the fewest rows it takes: more than a decode
#: step's 1024, so decode steps keep QSA's one-row kernel.
_ROWS = 16
_ROWS_MIN = 2048


@triton.jit(do_not_specialize=["num_rows"])
def _kv_store_rows_kernel(
    k,
    v,
    k_cache,
    v_cache,
    request_indices,
    logical_positions,
    block_table,
    num_rows,
    k_stride_row: tl.constexpr,
    k_stride_head: tl.constexpr,
    v_stride_row: tl.constexpr,
    v_stride_head: tl.constexpr,
    k_cache_stride_page: tl.constexpr,
    k_cache_stride_head: tl.constexpr,
    k_cache_stride_token: tl.constexpr,
    v_cache_stride_page: tl.constexpr,
    v_cache_stride_head: tl.constexpr,
    v_cache_stride_token: tl.constexpr,
    block_table_stride_request: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    NUM_REQUESTS: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
):
    """`_qsa_paged_kv_store_kernel`'s row and skip rules, `ROWS` rows of one KV head a program."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    head = tl.program_id(1)
    dims = tl.arange(0, HEAD_DIM)
    in_range = rows < num_rows
    request = tl.load(request_indices + rows, mask=in_range, other=-1).to(tl.int32)
    logical = tl.load(logical_positions + rows, mask=in_range, other=-1).to(tl.int32)
    page_column = logical // TOKENS_PER_BLOCK
    token_in_page = logical % TOKENS_PER_BLOCK
    valid_page_lookup = (
        in_range
        & (request >= 0)
        & (request < NUM_REQUESTS)
        & (logical >= 0)
        & (page_column < PAGE_TABLE_WIDTH)
    )
    page = tl.load(
        block_table + request * block_table_stride_request + page_column,
        mask=valid_page_lookup,
        other=-1,
    ).to(tl.int64)
    valid = (valid_page_lookup & (page >= 0) & (page < NUM_PAGES))[:, None]
    page = page[:, None]
    rows64 = rows.to(tl.int64)[:, None]
    slot = token_in_page[:, None]
    k_values = tl.load(
        k + rows64 * k_stride_row + head * k_stride_head + dims[None, :], mask=valid, other=0.0
    )
    v_values = tl.load(
        v + rows64 * v_stride_row + head * v_stride_head + dims[None, :], mask=valid, other=0.0
    )
    tl.store(
        k_cache
        + page * k_cache_stride_page
        + head * k_cache_stride_head
        + slot * k_cache_stride_token
        + dims[None, :],
        k_values,
        mask=valid,
    )
    tl.store(
        v_cache
        + page * v_cache_stride_page
        + head * v_cache_stride_head
        + slot * v_cache_stride_token
        + dims[None, :],
        v_values,
        mask=valid,
    )


def _rows_layout(
    k, v, k_cache, v_cache, request_indices, logical_positions, block_table, tokens_per_block
):
    """Whether `_kv_store_rows_kernel` takes the call: from `_ROWS_MIN` rows, inputs QSA's
    launcher accepts, unit inner strides, a power-of-two head dim and contiguous row metadata.
    Every other call goes to QSA's launcher (and its errors)."""
    if k.ndim != 3 or k_cache.ndim != 4 or block_table.ndim != 2:
        return False
    rows, heads, dim = k.shape
    tensors = (k, v, k_cache, v_cache, request_indices, logical_positions, block_table)
    return (
        rows >= _ROWS_MIN
        and v.shape == k.shape
        and v_cache.shape == k_cache.shape
        and k_cache.shape[1:] == (heads, tokens_per_block, dim)
        and min(heads, tokens_per_block, dim) > 0
        and dim & (dim - 1) == 0
        and k_cache.shape[0] > 0
        and min(block_table.shape) > 0
        and k.dtype == v.dtype
        and k.dtype in (torch.bfloat16, torch.float16)
        and k_cache.dtype == v_cache.dtype
        and k_cache.dtype in (torch.bfloat16, torch.float16, torch.float8_e4m3fn)
        and block_table.dtype == torch.int32
        and request_indices.dtype in (torch.int32, torch.int64)
        and logical_positions.dtype in (torch.int32, torch.int64)
        and request_indices.shape == logical_positions.shape == (rows,)
        and request_indices.is_contiguous()
        and logical_positions.is_contiguous()
        and k.stride(2) == v.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
        and block_table.stride(1) == 1
        and all(t.is_cuda and t.device == k.device for t in tensors)
    )


def _store_rows(
    k, v, k_cache, v_cache, request_indices, logical_positions, block_table, tokens_per_block
):
    """`_kv_store_rows_kernel` over every row of a call `_rows_layout` admits."""
    rows, num_kv_heads, head_dim = k.shape
    _kv_store_rows_kernel[(triton.cdiv(rows, _ROWS), num_kv_heads)](
        k, v, k_cache, v_cache, request_indices, logical_positions, block_table, rows,
        k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        block_table.stride(0),
        HEAD_DIM=head_dim, TOKENS_PER_BLOCK=tokens_per_block, NUM_PAGES=k_cache.shape[0],
        NUM_REQUESTS=block_table.shape[0], PAGE_TABLE_WIDTH=block_table.shape[1],
        ROWS=_ROWS, num_warps=4,
    )  # fmt: skip


#: This checkpoint's main K/V geometry and the engine's QSA metadata. `heads_q`
#: places k and v as head slices of the packed `[T, 24 + 2 + 2, 256]` QKV
#: buffer; `slots` x `width` is `qsa_block_table` (max_num_sequences x
#: max_blocks_per_seq). `pages` is the pool, independent of the batch.
_CKPT = dict(
    hkv=2,
    head_dim=256,
    heads_q=24,
    tokens_per_block=32,
    slots=32,
    width=260,
    row_dtype=torch.bfloat16,
    cache_dtype=torch.bfloat16,
    request_dtype=torch.int32,
    position_dtype=torch.int64,
    hole=None,
    # Heads of further columns after v in each row: 27 is the target's fused input
    # projection row [q | k | v | gate | index | pad] (55 heads of 256).
    row_pad_heads=0,
)

_F8 = torch.float8_e4m3fn

_DECODE = ((0, 1), (31, 1), (32, 1), (33, 1), (100, 1), (255, 1), (7, 1), (64, 1))

#: 32 requests of one MTP7 verify block each (8 rows), at starts that put some blocks across a
#: page edge and some inside one.
_MTP7_32 = tuple((29 + 61 * i, 8) for i in range(32))

#: One rank's QSA K/V pool as the stock `Qwen4ExpHybridCacheManager` lays it out at the default target's
#: members: a page holds the K and V role planes of all 12 attention layers (24 role pages of
#: `[hkv, 32, 256]`), so a layer's `get_buffers(i, kv_layout="HND")` view steps 24 role pages a
#: page. `pool="engine"` cells drive layer 47's view (`layer_slot` 11, the page's last planes) at
#: an engine's own page count. `slots` x `width` is the engine's `qsa_block_table`:
#: `max_num_sequences` 128 by `max_blocks_per_seq` 292 at `max_seq_len` 9216 (516 at 16384).
_ENGINE = dict(_CKPT, pool="engine", role_pages=24, layer_slot=11, slots=128, width=292)

#: A tp4 / tep4 rank: one KV head, k and v at heads 6 and 7 of the fused projection row
#: `[q 6 | k 1 | v 1 | gate 6 | index 3]` (17 heads of 256, row stride 4352).
_TP4 = dict(_ENGINE, hkv=1, heads_q=6, row_pad_heads=9, row_stride=4352)
#: The same rank under `kv_cache_config.dtype: fp8`: one KV head into an e4m3 pool.
_TP4_FP8 = dict(_TP4, cache_dtype=torch.float8_e4m3fn)

#: A dep4 rank (attention DP, every head): the tp1 row `[q 24 | k 2 | v 2 | gate 24 | index 3]`
#: (55 heads, row stride 14080) over the kv_fp8 variant's e4m3 pool.
_DEP4_FP8 = dict(_ENGINE, row_pad_heads=27, row_stride=14080, cache_dtype=torch.float8_e4m3fn)

#: Attention pool pages of an engine at KV fraction 0.6, bf16 recurrent state, `max_batch_size`
#: 128 and `max_seq_len` 9216: its `maxNumBlocks` less the recurrent pool's slots, which that
#: total also counts. tep4, bf16 KV: 258983 - 1874. dep4, kv_fp8: 172579 - 1217.
PAGES_TEP4 = 257109
PAGES_DEP4_FP8 = 171362

#: 128 decode rows, one a request: page-aligned, mid-page, page-crossing and the last position
#: `max_seq_len` 9216 admits, then a stride-577 walk over the rest.
_DECODE_128 = ((0, 1), (31, 1), (32, 1), (9215, 1)) + tuple(
    ((i * 577 + 45) % 9216, 1) for i in range(124)
)

#: 32 decode rows, one a request, the last at position 9215.
_DECODE_32 = tuple(((i * 293 + 5) % 9216, 1) for i in range(31)) + ((9215, 1),)

#: 128 requests of one MTP7 verify block each (8 rows, 1024), the last ending at position 16383
#: (`max_seq_len` 16384 under MTP); starts at every offset in a page, so blocks straddle pages.
_MTP7_128 = tuple(((29 + 127 * i) % 16376, 8) for i in range(127)) + ((16376, 8),)

#: An 8192-row (`max_num_tokens`) context step: a chunk continuing from mid-page to position
#: 9215, and a request's first 1023 tokens.
_PREFILL_8192 = ((2047, 7169), (0, 1023))


def _spec(segments, pages, **overrides) -> dict:
    """`segments` is `(first position, rows)` per request, in row order."""
    return {**_CKPT, "segments": segments, "pages": pages, **overrides}


def _engine(base: dict, member: str, segments, pages: int, **overrides) -> dict:
    """An engine-pool cell: `rows` is the step's row count, `member` whose pool `pages` is."""
    rows = sum(n for _, n in segments)
    return {
        **base,
        "member": member,
        "segments": segments,
        "pages": pages,
        "rows": rows,
        **overrides,
    }


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """The same storage as integers: fp8 has no comparison ops, and -0.0 != 0.0."""
    as_int = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[tensor.element_size()]
    return tensor.view(as_int)


class QsaPagedKvStore(OpWrapper):
    """Scatter every row's K and V into its request's page of the HND pool.

    Wraps `tensorrt_llm._torch.attention.backends.sparse.qsa.kernels.
    triton_qsa_paged_kv_store`: one Triton launch over `(rows, Hkv)`, or from
    2048 rows `_kv_store_rows_kernel` over `(cdiv(rows, 16), Hkv)`. For row t::

        page = block_table[request_indices[t], logical_positions[t] // tokens_per_block]
        slot = logical_positions[t] % tokens_per_block
        k_cache[page, :, slot, :] = k[t]          v_cache[page, :, slot, :] = v[t]

    `logical_positions` is absolute, so prefill, decode and MTP rows are the
    same call. The store is a move, converted once to the pool's dtype
    (bitwise `Tensor.to`; an fp8-e4m3 pool saturates at 448 and takes no
    scale, so a reader treats it as kv scale 1.0). A row that resolves to no
    slot -- negative request, request past the table, negative position, page
    column past the table, or a table entry that is negative (`-1`,
    unallocated) or past the pool -- is skipped without error. Returns
    `(k_cache, v_cache)`, both written in place.

    Fusion boundary: the scatter only. The K/V projection, norm and RoPE of
    K, the QSA index plane, selection and attention are the caller's; the
    index plane is never touched.
    """

    ARCHS = SERVED_ARCHS

    CELLS: tuple[Cell, ...] = (
        # The decode and prefill targets read k/v off the fused projection row; the MTP
        # targets split them off a packed QKV row.
        Cell(
            why="decode: 8 rows off the fused projection row (row stride 14080), "
            "at aligned, mid and page-crossing positions, plus one row on an "
            "unallocated (-1) table entry that is skipped",
            spec=_spec(_DECODE, pages=64, row_pad_heads=27, hole="unallocated_page"),
        ),
        Cell(
            why="prefill 1024 rows off the fused projection row (row stride 14080)",
            spec=_spec(((0, 256),) * 4, pages=160, row_pad_heads=27),
        ),
        # MTP7 verify blocks: 8 rows per request, so one block spans up to two pages.
        # The non-default pool the forward reaches: fp8-e4m3.
        Cell(
            why="fp8 decode MTP7: 32 requests x 8 rows (256), blocks straddling pages",
            spec=_spec(_MTP7_32, pages=1200, slots=40, cache_dtype=_F8),
        ),
        Cell(
            why="fp8 MTP7 at a tp4 / tep4 rank's draft layer: 32 requests x 8 rows of the packed "
            "[6 + 1 + 1] row, one KV head",
            spec=_spec(_MTP7_32, pages=1200, slots=40, cache_dtype=_F8, hkv=1, heads_q=6),
        ),
        # The default target's members over the engine's own pool: one rank's page count, the
        # 24-role-page stride, layer 47's view, a 128-row table.
        Cell(
            why="tep4 decode, 1 row: hkv 1 off the 4352-wide row, position 9215, "
            "257109-page bf16 pool",
            spec=_engine(_TP4, "tep4", ((9215, 1),), PAGES_TEP4),
        ),
        Cell(
            why="tep4 decode, 128 rows (max_batch_size), aligned, mid and page-crossing",
            spec=_engine(_TP4, "tep4", _DECODE_128, PAGES_TEP4),
        ),
        Cell(
            why="tep4 MTP7 verify, 128 requests x 8 rows (1024) to position 16383, table width 516",
            spec=_engine(_TP4, "tep4", _MTP7_128, PAGES_TEP4, width=516),
        ),
        Cell(
            why="tp4 context, 8192 rows (max_num_tokens): a mid-page chunk to 9215 and a "
            "request's first 1023",
            spec=_engine(_TP4, "tp4", _PREFILL_8192, PAGES_TEP4),
        ),
        Cell(
            why="tep4 kv_fp8 decode, 128 rows: hkv 1 off the 4352-wide row into an e4m3 pool "
            "of tep4's 257109 pages (a kv_fp8 engine holds more)",
            spec=_engine(_TP4_FP8, "tep4", _DECODE_128, PAGES_TEP4),
        ),
        Cell(
            why="tep4 kv_fp8 MTP7 verify, 128 requests x 8 rows (1024) to position 16383: hkv 1 "
            "into an e4m3 pool, table width 516",
            spec=_engine(_TP4_FP8, "tep4", _MTP7_128, PAGES_TEP4, width=516),
        ),
        Cell(
            why="tp4 kv_fp8 context, 8192 rows (max_num_tokens): hkv 1 into an e4m3 pool",
            spec=_engine(_TP4_FP8, "tp4", _PREFILL_8192, PAGES_TEP4),
        ),
        Cell(
            why="dep4 kv_fp8 decode, 32 rows: hkv 2 off the 14080-wide row into a "
            "171362-page e4m3 pool",
            spec=_engine(_DEP4_FP8, "dep4", _DECODE_32, PAGES_DEP4_FP8),
        ),
        # The multi-row kernel over a contiguous pool and a 292-column table. Each cell adds
        # rows that resolve to no slot: a negative and an out-of-table request, a negative and
        # an out-of-table position, a page past the pool and an unallocated page.
        Cell(
            why="2048 rows, the multi-row kernel's first launch: hkv 2 off the fused "
            "projection row, plus rows that resolve to no slot",
            spec=_spec(((5, 2048),), pages=200, width=292, row_pad_heads=27, hole="no_slot_rows"),
        ),
        Cell(
            why="8197 rows into an e4m3 pool: the multi-row kernel's last program masked, "
            "plus rows that resolve to no slot",
            spec=_spec(
                ((2047, 7169), (0, 1028)),
                pages=1200,
                width=292,
                row_pad_heads=27,
                cache_dtype=_F8,
                hole="no_slot_rows",
            ),
        ),
        Cell(
            why="65536 rows of one KV head on the multi-row kernel: 8 requests x 8192 off the "
            "packed [6 + 1 + 1] row, plus rows that resolve to no slot",
            spec=_spec(
                ((0, 8192),) * 8, pages=2600, width=292, hkv=1, heads_q=6, hole="no_slot_rows"
            ),
        ),
    )

    note = """
    Source: the in-tree Triton kernel `_qsa_paged_kv_store_kernel`, and from
    2048 rows this module's `_kv_store_rows_kernel` (16 rows of one KV head a
    program, the same row and skip rules), JIT-compiled on first call; `ARCHS`
    is the architecture they compiled for and ran on. The multi-row kernel
    takes unit inner strides, a power-of-two head dim and contiguous row
    metadata; every other call, decode steps among them, goes to QSA's
    launcher. A store is a move with one conversion, so both kernels write the
    same bits.

    Metadata consumed: none -- every input is an argument. The target passes
    `qsa_req_idx_per_token` (int32, the row's batch index) and
    `qsa_logical_positions` (int64) sliced to the step's rows,
    `qsa_block_table` unsliced (raw pool page ids, `-1` unallocated), and the
    layer pool's K and V role views of `get_buffers(i, kv_layout="HND")`.

    Preconditions:
      - destination slots are unique across the batch: two rows naming one
        (page, slot) both store, unordered. The engine's mapping cannot
        collide.
      - `request_indices` and `logical_positions` are contiguous: the kernel
        gets no stride for them. A strided view is read through its base
        pointer and rows land at other rows' slots, silently (`is_valid`).
    Every other operand is read through its strides; the cells drive k/v as
    head slices of the packed QKV row and of the fused projection row, the
    pool's K and V role views, and a contiguous table. The callable rejects
    loudly: mismatched or non-3-D/4-D K/V shapes, head geometry,
    `k_cache.shape[2] != tokens_per_block`, row dtypes outside bf16/fp16,
    pool dtypes outside bf16/fp16/fp8-e4m3, a non-int32 or non-2-D table,
    non-integer or wrong-length metadata, CPU operands, an empty pool or
    table (not pinned by a test). `rows == 0` returns before launching.

    Strides and the pool/table extents are Triton constexprs: each distinct
    layout or pool size compiles its own kernel (once per engine, at its
    pool's page count). CUDA-graph capturable (captured at 256 rows, 32 MTP7
    verify blocks, and at 128 tep4 decode rows over the 257109-page pool); a
    replay follows positions rewritten in place.

    The engine's pool, as the stock manager lays it out at tp4 / tep4 / dep4:
    one page holds the K and V planes of all 12 attention layers, so a
    layer's K view steps 24 role pages a page -- 196608 elements at one KV
    head, 393216 at two, bf16 and fp8 alike -- and its page count is the
    engine's (`PAGES_TEP4`, `PAGES_DEP4_FP8`). The `pool="engine"` cells drive
    layer 47's view with the pool's last page among the touched ones, past
    2^32 elements of the view's base (byte 101099339776 at tep4, 67382247424
    at dep4 kv_fp8). Both kernels load the page id as int64 before its stride
    product, and every such row lands bitwise.

    Hard limits: both metadata values are cast to int32 inside the kernels
    (`.to(tl.int32)`); an int64 position of `2^32 + 5` lands on slot 5 of page
    column 0 -- written, not skipped (not pinned by a test). The engine's
    positions stay below 2^14 at `max_seq_len` 16384 with MTP.

    Not certified: duplicate destinations, multiple devices, a scaled fp8
    pool (there is no scale argument), fp8 conversion of values past 448,
    fp16 rows, head geometry other than D 256 with Hkv 1 or 2 and 32-token
    pages, int32 positions or int64 request indices, head-major rows, sliced
    or transposed tables, `rows == 0`, and below 2048 rows the packed-QKV-row
    (MTP draft layer) layout over a bf16 pool and, of the rows that resolve
    to no slot, any but an unallocated (`-1`) table entry (the reference
    skips each).
    Pools at a page count not driven here: tp4's own engine (tep4's count
    stands in: a tp4 rank's pool has the same per-page shape), the MTP
    engine's at tep4 (its draft layer has a separate cache, so its trunk
    count differs; the non-MTP count stands in), and dep4's bf16 pool (119680
    pages). Positions past 16383 and tables wider than 516 columns.
    """

    def __call__(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        operands = (k, v, k_cache, v_cache, request_indices, logical_positions, block_table)
        if _rows_layout(*operands, tokens_per_block):
            _store_rows(*operands, tokens_per_block)
            return k_cache, v_cache
        _qsa_kernels.triton_qsa_paged_kv_store(
            k=k,
            v=v,
            k_cache=k_cache,
            v_cache=v_cache,
            request_indices=request_indices,
            logical_positions=logical_positions,
            block_table=block_table,
            tokens_per_block=tokens_per_block,
        )
        return k_cache, v_cache

    def reference(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Both caches after the scatter, as fresh tensors; the inputs are not touched."""
        expected_k, expected_v = k_cache.clone(), v_cache.clone()
        requests = request_indices.long()
        positions = logical_positions.long()
        columns = positions.div(tokens_per_block, rounding_mode="floor")
        table_rows, table_width = block_table.shape
        addressable = (
            (requests >= 0) & (requests < table_rows) & (positions >= 0) & (columns < table_width)
        )
        pages = block_table[
            requests.clamp(0, table_rows - 1), columns.clamp(0, table_width - 1)
        ].long()
        addressable &= (pages >= 0) & (pages < k_cache.shape[0])
        page, slot = pages[addressable], (positions % tokens_per_block)[addressable]
        expected_k[page, :, slot, :] = k[addressable].to(expected_k.dtype)
        expected_v[page, :, slot, :] = v[addressable].to(expected_v.dtype)
        return expected_k, expected_v

    def is_valid(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        request_indices: torch.Tensor,
        logical_positions: torch.Tensor,
        block_table: torch.Tensor,
        tokens_per_block: int,
    ) -> None:
        # The kernel reads these two as flat unit-stride buffers; a strided view
        # lands rows at other rows' slots, with nothing raised.
        assert request_indices.is_contiguous(), "request_indices must be a contiguous 1-D tensor"
        assert logical_positions.is_contiguous(), (
            "logical_positions must be a contiguous 1-D tensor"
        )


qsa_paged_kv_store = QsaPagedKvStore()
