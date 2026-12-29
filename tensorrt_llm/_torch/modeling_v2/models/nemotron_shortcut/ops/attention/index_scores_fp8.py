# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score every causal key of a query row against its indexer query over packed FP8 index pages.

This is `index_scores` for the packed FP8 index-key page that `index_key_store_fp8` describes.
A key's score is its dequantized E4M3 key dotted with the BF16 indexer query, in FP32.

A program takes a tile of up to `BM` consecutive rows of one request and every `splits`-th
key tile of the causal extent of its last row. A key tile holds 64 or 128 key positions. It
reads the page table once per position or, for 32-token pages, once per page, so a key tile
can span pages. The keys sit in the M dimension of the dot, which keeps Hopper's 64-row MMA
tiles full when `BM` is 16.

The persistent kernel, which a binding selects with `persist`, cuts the causal extent of every
row tile into chunks of up to 1024 keys and deals the chunks round-robin to a fixed number of
programs per SM. Rows of very different lengths then share the SMs evenly. It scores each
128-key tile with the same code as the split kernel of 32-token pages, so it writes the same
bits.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..spans import one_device, plain_bits
from .index_key_store_fp8 import (
    FP8_PAGE_SCALE_BYTES,
    INDEX_DIM,
    INDEX_SCALE,
    MAX_PAGE_STRIDE,
    PAGE_SIZES,
    fp8_page_key_ptrs,
    fp8_page_keys,
    fp8_page_scale_ptrs,
    fp8_page_scales,
    quantize_fp8_rows,
)
from .index_scores_sm90 import (
    MAX_CONTEXT,
    MAX_PAGES,
    MAX_ROW_STRIDE,
    MAX_ROWS,
    check_row_tiles,
    read_keys,
)

_FP8_MAX = tl.constexpr(448.0)
_SCALE_FLOOR = tl.constexpr(1e-12)
_INDEX_SCALE = tl.constexpr(INDEX_SCALE)
#: The most 128-key tiles per unit of work of the persistent kernel.
_PERSIST_CHUNK_TILES = 8
#: The persistent kernel holds the bounds of every row tile in registers.
_PERSIST_MAX_TILES = 256
#: Programs per SM of the persistent kernel.
_PERSIST_PROGRAMS_PER_SM = 4
#: Narrower score buffers keep the split kernel.
_PERSIST_MIN_KEYS = 4096
#: The tile heights of the deployment's decode and prefill passes.
TILE_HEIGHTS = (16, 64)


@triton.jit
def _indexer_query(
    q, q_stride, rows, row_ok, BM: tl.constexpr, D: tl.constexpr, Q_FP8: tl.constexpr
):
    """The transposed query tile `[D, BM]` of the dot, and the FP32 scale of each query row."""
    d = tl.arange(0, D)
    query = tl.load(
        q + rows[:, None].to(tl.int64) * q_stride + d[None, :], mask=row_ok[:, None], other=0.0
    )
    q_scale = tl.full([BM], 1.0, tl.float32)
    if Q_FP8:
        wide = query.to(tl.float32)
        q_scale = tl.maximum(tl.max(tl.abs(wide), axis=1) * (1.0 / _FP8_MAX), _SCALE_FLOOR)
        quantized = tl.clamp(wide * tl.math.div_rn(1.0, q_scale)[:, None], -_FP8_MAX, _FP8_MAX)
        query_t = tl.trans(quantized.to(tl.float8e4nv))
    else:
        query_t = tl.trans(query)
    return query_t, q_scale


@triton.jit
def _score_tile(keys, k_scale, query_t, q_scale, Q_FP8: tl.constexpr):
    """The scores `[BM, keys]` of one key tile. A BF16 query meets keys widened to BF16."""
    if Q_FP8:
        scores = tl.dot(keys, query_t) * (k_scale[:, None] * q_scale[None, :])
    else:
        scores = tl.dot(keys.to(query_t.dtype), query_t) * k_scale[:, None]
    return tl.trans(scores)


@triton.jit
def _index_scores_fp8_w64_kernel(
    q,
    q_stride,
    page,
    slot_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    slot_scale,
    num_splits,
    NUM_REQUESTS: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    TPB: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    Q_FP8: tl.constexpr,
):
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    if b < 0 or b >= NUM_REQUESTS:
        return
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    extent = tl.load(row_len + row0 + nrows - 1)
    query_t, q_scale = _indexer_query(q, q_stride, rows, row_ok, BM, D, Q_FP8)
    d = tl.arange(0, D)
    n64 = tl.arange(0, 64)
    page_offsets = offsets + b * offsets_stride
    out = logits + rows[:, None].to(tl.int64) * logits_stride

    for kt in range(split, tl.cdiv(extent, 64), num_splits):
        cols = kt * 64 + n64
        column = cols // TPB
        token = cols % TPB
        valid = (cols < extent) & (column < PAGE_TABLE_WIDTH)
        page_offset = tl.load(
            page_offsets + tl.minimum(column, PAGE_TABLE_WIDTH - 1), mask=valid, other=-1
        )
        slot = (page_offset // slot_scale).to(tl.int64)
        valid &= (page_offset >= 0) & (slot < NUM_SLOTS)
        slots = tl.where(valid, slot, 0)
        keys = tl.load(
            fp8_page_key_ptrs(page, slot_stride, slots[:, None], token[:, None], d[None, :], D),
            mask=valid[:, None],
            other=0.0,
        )
        k_scale = tl.load(
            fp8_page_scale_ptrs(page, slot_stride, slots, token, TPB, D) + _INDEX_SCALE,
            mask=valid,
            other=0.0,
        )
        tl.store(
            out + cols[None, :],
            _score_tile(keys, k_scale, query_t, q_scale, Q_FP8),
            mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
        )


@triton.jit
def _tpb32_key_tile(
    kt,
    n128,
    token,
    quarter,
    d,
    page,
    slot_stride,
    page_offsets,
    slot_scale,
    extent,
    query_t,
    q_scale,
    out,
    row_ok,
    lens,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    D: tl.constexpr,
    Q_FP8: tl.constexpr,
):
    """Score key tile `kt` of a row tile: 128 keys in four 32-token pages, one lookup per page."""
    cols = kt * 128 + n128
    p0 = kt * 4
    po0 = tl.load(page_offsets + tl.minimum(p0, PAGE_TABLE_WIDTH - 1))
    po1 = tl.load(page_offsets + tl.minimum(p0 + 1, PAGE_TABLE_WIDTH - 1))
    po2 = tl.load(page_offsets + tl.minimum(p0 + 2, PAGE_TABLE_WIDTH - 1))
    po3 = tl.load(page_offsets + tl.minimum(p0 + 3, PAGE_TABLE_WIDTH - 1))
    s0 = (po0 // slot_scale).to(tl.int64)
    s1 = (po1 // slot_scale).to(tl.int64)
    s2 = (po2 // slot_scale).to(tl.int64)
    s3 = (po3 // slot_scale).to(tl.int64)
    v0 = (p0 < PAGE_TABLE_WIDTH) & (po0 >= 0) & (s0 < NUM_SLOTS)
    v1 = (p0 + 1 < PAGE_TABLE_WIDTH) & (po1 >= 0) & (s1 < NUM_SLOTS)
    v2 = (p0 + 2 < PAGE_TABLE_WIDTH) & (po2 >= 0) & (s2 < NUM_SLOTS)
    v3 = (p0 + 3 < PAGE_TABLE_WIDTH) & (po3 >= 0) & (s3 < NUM_SLOTS)
    slots = tl.where(
        quarter == 0,
        tl.where(v0, s0, 0),
        tl.where(
            quarter == 1,
            tl.where(v1, s1, 0),
            tl.where(quarter == 2, tl.where(v2, s2, 0), tl.where(v3, s3, 0)),
        ),
    )
    valid = (cols < extent) & tl.where(
        quarter == 0, v0, tl.where(quarter == 1, v1, tl.where(quarter == 2, v2, v3))
    )
    keys = tl.load(
        fp8_page_key_ptrs(page, slot_stride, slots[:, None], token[:, None], d[None, :], D),
        mask=valid[:, None],
        other=0.0,
    )
    k_scale = tl.load(
        fp8_page_scale_ptrs(page, slot_stride, slots, token, 32, D) + _INDEX_SCALE,
        mask=valid,
        other=0.0,
    )
    tl.store(
        out + cols[None, :],
        _score_tile(keys, k_scale, query_t, q_scale, Q_FP8),
        mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
    )


@triton.jit
def _index_scores_fp8_w128_tpb32_kernel(
    q,
    q_stride,
    page,
    slot_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    slot_scale,
    num_splits,
    NUM_REQUESTS: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    Q_FP8: tl.constexpr,
):
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    if b < 0 or b >= NUM_REQUESTS:
        return
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    extent = tl.load(row_len + row0 + nrows - 1)
    query_t, q_scale = _indexer_query(q, q_stride, rows, row_ok, BM, D, Q_FP8)
    d = tl.arange(0, D)
    n128 = tl.arange(0, 128)
    token = n128 & 31
    quarter = n128 >> 5
    page_offsets = offsets + b * offsets_stride
    out = logits + rows[:, None].to(tl.int64) * logits_stride

    for kt in range(split, tl.cdiv(extent, 128), num_splits):
        _tpb32_key_tile(
            kt,
            n128,
            token,
            quarter,
            d,
            page,
            slot_stride,
            page_offsets,
            slot_scale,
            extent,
            query_t,
            q_scale,
            out,
            row_ok,
            lens,
            PAGE_TABLE_WIDTH,
            NUM_SLOTS,
            D,
            Q_FP8,
        )


@triton.jit(do_not_specialize=["num_tiles", "num_programs"])
def _index_scores_fp8_w128_tpb32_persist_kernel(
    q,
    q_stride,
    page,
    slot_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    slot_scale,
    num_tiles,
    num_programs,
    NUM_REQUESTS: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    MAX_TILES: tl.constexpr,
    CHUNK_TILES: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
    Q_FP8: tl.constexpr,
):
    # Number the chunks of CHUNK_TILES key tiles of every row tile, row tile by row tile. The
    # lengths stay on the device, so a captured graph replays with new ones.
    tiles = tl.arange(0, MAX_TILES)
    listed = tiles < num_tiles
    first_rows = tl.load(tile_row0 + tiles, mask=listed, other=0)
    counts = tl.load(tile_rows + tiles, mask=listed, other=0)
    requests = tl.load(row_req + first_rows, mask=listed, other=-1)
    extents = tl.load(row_len + first_rows + counts - 1, mask=listed & (counts > 0), other=0)
    live = listed & (counts > 0) & (requests >= 0) & (requests < NUM_REQUESTS)
    chunks = tl.where(live, tl.cdiv(extents, CHUNK_TILES * 128), 0)
    ends = tl.cumsum(chunks, axis=0)
    starts = ends - chunks
    d = tl.arange(0, D)
    n128 = tl.arange(0, 128)
    token = n128 & 31
    quarter = n128 >> 5

    for work in range(tl.program_id(0), tl.sum(chunks, axis=0), num_programs):
        mine = (starts <= work) & (work < ends)
        t = tl.sum(tl.where(mine, tiles, 0), axis=0)
        first_kt = (work - tl.sum(tl.where(mine, starts, 0), axis=0)) * CHUNK_TILES
        row0 = tl.load(tile_row0 + t)
        nrows = tl.load(tile_rows + t)
        rows = row0 + tl.arange(0, BM)
        row_ok = tl.arange(0, BM) < nrows
        b = tl.load(row_req + row0).to(tl.int64)
        lens = tl.load(row_len + rows, mask=row_ok, other=0)
        extent = tl.load(row_len + row0 + nrows - 1)
        query_t, q_scale = _indexer_query(q, q_stride, rows, row_ok, BM, D, Q_FP8)
        page_offsets = offsets + b * offsets_stride
        out = logits + rows[:, None].to(tl.int64) * logits_stride
        for kt in range(first_kt, tl.minimum(first_kt + CHUNK_TILES, tl.cdiv(extent, 128))):
            _tpb32_key_tile(
                kt,
                n128,
                token,
                quarter,
                d,
                page,
                slot_stride,
                page_offsets,
                slot_scale,
                extent,
                query_t,
                q_scale,
                out,
                row_ok,
                lens,
                PAGE_TABLE_WIDTH,
                NUM_SLOTS,
                D,
                Q_FP8,
            )


def _persists(tpb: int, block_m: int, num_tiles: int, width: int) -> bool:
    """Whether the persistent kernel scores this pass when the binding asks for it."""
    return (
        tpb == 32
        and block_m <= 16
        and num_tiles <= _PERSIST_MAX_TILES
        and width >= _PERSIST_MIN_KEYS
    )


def _launch_splits(
    tpb: int, block_m: int, num_tiles: int, width: int, splits: int, persist: bool
) -> int:
    """The programs a pass launches per row tile in the second grid dimension: one for the
    persistent kernel, which spreads its work over the first."""
    if persist and _persists(tpb, block_m, num_tiles, width):
        return 1
    if tpb == 32:
        # A 128-key tile halves the tiles of a row; long decode rows take twice the splits.
        wide = block_m <= 16 and width >= 4096
        return max(1, min(2 * splits if wide else splits, triton.cdiv(width, 128)))
    # At least one program, and no more than the 64-key tiles of the score buffer.
    return max(1, min(splits, triton.cdiv(width, 64)))


class IndexScoresFp8(OpWrapper):
    """In place: `logits[r, n] = sum_d qi[r, d] * key(row_req[r], n)[d]` in FP32 for every
    `n < row_len[r]`, where `key(b, n)` is request b's dequantized E4M3 index key at position
    n, its stored values times its FP32 scale, in the packed FP8 page of slot
    `k_offsets[b, n // tpb] // slot_scale` of `index_page`. Returns `logits`; columns at or
    past a row's length are left as they were.

    `qi` is `q` as given, or, with `q_fp8`, `q` quantized per row to E4M3 with its own FP32
    scale and dequantized again. `q_fp8` is a constant of the binding: the target fixes it at
    load. `q` `[N, D]` BF16, unit last-dim stride. `index_page` `[slots, tpb, 1, D + 16]`
    uint8, every position below a row's length written. The other
    arguments are those of `index_scores`: int32 `row_req`, `row_len` `[N]`, row tiles
    `tile_row0`, `tile_rows` of at most `block_m` consecutive rows of one request in increasing
    length order, FP32 `logits` `[N, ld]`, and `splits` programs per row tile.

    `persist`, another constant of the binding, lets 32-token pages with `block_m` <= 16, at
    most 256 row tiles and a score buffer of at least 4096 keys take the persistent kernel; it
    ignores `splits` and changes no bit of the result.
    """

    ARCHS = frozenset({Arch.SM_90})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode rows of 32-token pages, BF16 query",
            spec=dict(tpb=32, rows=(1, 1, 1), past=(5, 600, 2100), splits=4, q_fp8=False),
        ),
        Cell(
            why="decode rows of 32-token pages, E4M3 query",
            spec=dict(tpb=32, rows=(1, 1, 1), past=(5, 600, 2100), splits=4, q_fp8=True),
        ),
        Cell(
            why="histories of 64, 65 and 129 keys in 16-token pages",
            spec=dict(tpb=16, rows=(1, 1, 1), past=(63, 64, 128), splits=2, q_fp8=False),
        ),
        Cell(
            why="2048-key decode history in 16-token pages, E4M3 query",
            spec=dict(tpb=16, rows=(1, 2), past=(2047, 700), splits=8, q_fp8=True),
        ),
        Cell(
            why="prefill chunks after a prefix, 64-token pages",
            spec=dict(tpb=64, rows=(300, 70), past=(0, 900), splits=2, block_m=64, q_fp8=False),
        ),
        Cell(
            why="prefill chunks after a prefix, 32-token pages, E4M3 query",
            spec=dict(tpb=32, rows=(130, 7), past=(3, 1000), splits=2, block_m=64, q_fp8=True),
        ),
        Cell(
            why="persistent decode rows from 1 to 5001 keys, BF16 query",
            spec=dict(tpb=32, rows=(1, 1, 1, 1), past=(5000, 4095, 130, 0), splits=4, persist=True),
        ),
        Cell(
            why="persistent decode rows with an idle row and an 8192-key history, E4M3 query",
            spec=dict(
                tpb=32,
                rows=(1, 1, 1, 1),
                past=(8191, 1200, 4097, 31),
                splits=4,
                idle=(2,),
                q_fp8=True,
                persist=True,
            ),
        ),
        Cell(
            why="persistent tiles of four verify rows each after unaligned prefixes",
            spec=dict(tpb=32, rows=(4, 4, 3), past=(4500, 1023, 1), splits=2, persist=True),
        ),
        Cell(
            why="17 persistent decode rows of 8192 and 8135 keys: on 132 SMs, 544 chunks of two "
            "key tiles for 528 programs, so 16 programs take a second chunk",
            spec=dict(tpb=32, rows=(1,) * 17, past=(8191,) * 16 + (8134,), splits=4, persist=True),
        ),
        Cell(
            why="persist asked for with 64-token pages keeps the 64-key split kernel",
            spec=dict(tpb=64, rows=(1, 1), past=(4200, 77), splits=4, persist=True),
        ),
        Cell(
            why="persist asked for with a buffer under 4096 keys keeps the split kernel",
            spec=dict(tpb=32, rows=(1, 2), past=(3000, 64), splits=4, q_fp8=True, persist=True),
        ),
        Cell(
            why="persist asked for with 16-token pages keeps the 64-key split kernel, E4M3 query",
            spec=dict(tpb=16, rows=(1, 2), past=(4500, 64), splits=4, q_fp8=True, persist=True),
        ),
        Cell(
            why="a decode row of a 32768-key buffer at the 512 splits that the indexer's planner "
            "asks for on 132 SMs: the pass launches one split for each key tile",
            spec=dict(tpb=16, rows=(1,), past=(32767,), splits=512, q_fp8=False),
        ),
    )

    note = """
    With a BF16 query the keys widen exactly to BF16, and a product of a BF16 and an E4M3 value
    is exact in FP32 unless it underflows FP32's normal range; the result differs from an FP32
    reference in summation order, in where the FP32 key scale is applied and in the rounding of
    products that underflow. With `q_fp8` the dot runs on the FP8 tensor cores; Triton keeps
    SM90's reduced-precision FP8 accumulation, so long sums can round differently from FP32.
    32-token pages take the 128-key tile, other pages the 64-key tile.
    The persistent kernel computes every score with the dot of the 128-key tile, on the same
    operands and with the same scales, so it rounds every score as the split kernel does; only
    which program computes a tile differs. A token's place in its page is a 32-bit offset, the
    slot a 64-bit one.

    A split pass launches at least one split and no more than the key tiles of the score
    buffer, whatever `splits` asks for: the indexer's planner asks for up to 32 per SM.

    `is_valid` admits the deployment domain: 128-wide keys, 16-, 32- or 64-token pages, 16- or
    64-row tiles, at most `MAX_ROWS` rows, `MAX_CONTEXT` keys a row and `MAX_PAGES` pages a
    request, row strides of at most `MAX_ROW_STRIDE` (2**21) elements, a page stride below
    2**31 bytes, the finite E4M3 keys and nonnegative finite scales that the store writes, and
    scores that are finite in FP32. A token's place in its page then stays below 64 * 144
    bytes, a split launch holds at most 32768 row tiles and 16384 splits, a persistent one at
    most 256 row tiles.
    """

    def __call__(
        self,
        q: torch.Tensor,
        index_page: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        logits: torch.Tensor,
        splits: int = 1,
        block_m: int = 16,
        *,
        q_fp8: bool = False,
        persist: bool = False,
    ) -> torch.Tensor:
        num_tiles = tile_row0.numel()
        if num_tiles == 0:
            return logits
        tpb = index_page.shape[1]
        args = (
            q,
            q.stride(0),
            index_page,
            index_page.stride(0),
            k_offsets,
            k_offsets.stride(0),
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            logits,
            logits.stride(0),
            slot_scale,
        )
        geometry = dict(
            NUM_REQUESTS=k_offsets.shape[0],
            PAGE_TABLE_WIDTH=k_offsets.shape[1],
            NUM_SLOTS=index_page.shape[0],
            BM=block_m,
            D=q.shape[1],
            Q_FP8=q_fp8,
            num_warps=4,
            num_stages=3,
        )
        if persist and _persists(tpb, block_m, num_tiles, logits.shape[1]):
            sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            programs = _PERSIST_PROGRAMS_PER_SM * sms
            key_tiles = triton.cdiv(logits.shape[1], 128)
            # Few rows cut their keys finer, so that every program finds a chunk.
            chunk_tiles = _PERSIST_CHUNK_TILES
            while chunk_tiles > 1 and num_tiles * triton.cdiv(key_tiles, chunk_tiles) < programs:
                chunk_tiles //= 2
            programs = min(programs, num_tiles * triton.cdiv(key_tiles, chunk_tiles))
            _index_scores_fp8_w128_tpb32_persist_kernel[(programs,)](
                *args,
                num_tiles,
                programs,
                MAX_TILES=max(16, triton.next_power_of_2(num_tiles)),
                CHUNK_TILES=chunk_tiles,
                **geometry,
            )
            return logits
        splits = _launch_splits(tpb, block_m, num_tiles, logits.shape[1], splits, False)
        if tpb == 32:
            _index_scores_fp8_w128_tpb32_kernel[(num_tiles, splits)](*args, splits, **geometry)
        else:
            _index_scores_fp8_w64_kernel[(num_tiles, splits)](*args, splits, TPB=tpb, **geometry)
        return logits

    def reference(
        self,
        q: torch.Tensor,
        index_page: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        logits: torch.Tensor,
        splits: int = 1,
        block_m: int = 16,
        *,
        q_fp8: bool = False,
        persist: bool = False,
    ) -> torch.Tensor:
        """The scores in FP32 in the kernels' order: the dot of the stored E4M3 keys with the
        query, or with its E4M3 values under `q_fp8`, times the key scale and the query scale.
        Ignores the tiles, `splits`, `block_m` and `persist`."""
        out = logits.clone()
        tpb = index_page.shape[1]
        key_plane, scale_plane = fp8_page_keys(index_page), fp8_page_scales(index_page)
        if q_fp8:
            values, q_scales = quantize_fp8_rows(q)
            query = values.float()
        else:
            query, q_scales = q.float(), torch.ones(q.shape[0], device=q.device)
        for r, (b, n) in enumerate(zip(row_req.tolist(), row_len.tolist())):
            # A row of length 0 reads no page, so its request need not index the table.
            if n <= 0:
                continue
            pos = torch.arange(n, device=q.device)
            slots = k_offsets[b, pos // tpb].long() // slot_scale
            keys = key_plane.view(torch.uint8)[slots, pos % tpb].view(torch.float8_e4m3fn).float()
            k_scales = scale_plane[slots, pos % tpb, INDEX_SCALE]
            scale = k_scales * q_scales[r] if q_fp8 else k_scales
            out[r, :n] = (keys @ query[r]) * scale
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        index_page: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        logits: torch.Tensor,
        splits: int = 1,
        block_m: int = 16,
        *,
        q_fp8: bool = False,
        persist: bool = False,
    ) -> None:
        # A pass launches between one split and the key tiles of the buffer, whatever `splits`.
        del splits, persist
        d, tpb = q.shape[-1], index_page.shape[1]
        tensors = (q, index_page, k_offsets, row_req, row_len, tile_row0, tile_rows, logits)
        assert plain_bits(*tensors), (
            "the kernels read the stored bits: no negated or conjugated view"
        )
        assert (
            q.dim() == 2
            and q.stride(1) == 1
            and q.dtype == torch.bfloat16
            and index_page.dim() == 4
            and index_page.dtype == torch.uint8
            and index_page.shape[2] == 1
            and index_page.shape[3] == d + FP8_PAGE_SCALE_BYTES
            and index_page.stride()[1:] == (index_page.shape[3], index_page.shape[3], 1)
            and index_page.stride(0) % 16 == 0
            and index_page.data_ptr() % 16 == 0
            and k_offsets.dim() == 2
            and k_offsets.dtype == torch.int32
            and k_offsets.stride(1) == 1
            and row_req.dtype == row_len.dtype == torch.int32
            and logits.dim() == 2
            and logits.dtype == torch.float32
            and logits.stride(1) == 1
            and slot_scale > 0
        ), "IndexScoresFp8 received unsupported inputs"
        assert index_page.storage_offset() % 4 == 0, (
            "the scale plane views as FP32: the pages' storage offset is a multiple of 4"
        )
        assert d == INDEX_DIM and tpb in PAGE_SIZES and block_m in TILE_HEIGHTS, (
            "the keys are 128 wide, the pages 16 to 64 tokens, the tiles 16 or 64 rows"
        )
        assert q.shape[0] <= MAX_ROWS, "a step holds at most 32768 rows"
        assert logits.shape[1] <= MAX_CONTEXT and k_offsets.shape[1] <= MAX_PAGES, (
            "a row scores at most 2**20 keys of at most 65536 pages"
        )
        assert max(q.stride(0), logits.stride(0), k_offsets.stride(0)) <= MAX_ROW_STRIDE, (
            "the queries, scores and page table have row strides of at most 2**21 elements"
        )
        assert index_page.stride(0) <= MAX_PAGE_STRIDE, "the page stride is below 2**31 bytes"
        assert one_device(*tensors), "the kernels read every tensor on one device"
        # A step of no rows has no tiles, and writes nothing.
        longest = int(row_len.max()) if row_len.numel() else 0
        assert longest <= logits.shape[1], "the scores hold every key of every row"
        check_row_tiles(
            logits,
            q.shape[0],
            k_offsets,
            slot_scale,
            index_page.shape[0],
            tpb,
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            block_m,
            (q, index_page),
        )
        # The keys the rows read are what the store writes: finite E4M3 values, at most 448 in
        # magnitude, and a finite, nonnegative FP32 scale. The kernels and the reference sum
        # the products of the query with the E4M3 values before they apply the scales. So the
        # dot and the score are finite when D * 448 times the largest query magnitude and
        # max(1, key scale) stays below 2**127.
        scale_max = 0.0
        key_plane = fp8_page_keys(index_page).view(torch.uint8)
        scale_plane = fp8_page_scales(index_page)
        num_slots = index_page.shape[0]
        for slots, tokens in read_keys(k_offsets, slot_scale, row_req, row_len, tpb, num_slots):
            stored = key_plane[slots, tokens]
            assert bool(torch.isfinite(stored.view(torch.float8_e4m3fn).float()).all()), (
                "every key a row reads is a finite E4M3 value"
            )
            scales = scale_plane[slots, tokens, INDEX_SCALE]
            assert bool((torch.isfinite(scales) & (scales >= 0)).all()), (
                "every key scale a row reads is finite and nonnegative"
            )
            scale_max = max(scale_max, float(scales.max()))
        q_max = float(q.float().abs().max()) if q.numel() else 0.0
        assert q_max * 448 * d * max(scale_max, 1.0) < 2**127, "every score is finite in FP32"


index_scores_fp8 = IndexScoresFp8()
