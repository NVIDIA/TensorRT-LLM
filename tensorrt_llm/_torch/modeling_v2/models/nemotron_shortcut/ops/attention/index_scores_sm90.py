# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score every causal key of a query row against its indexer query on Hopper, in key tiles that
can span pages.

This is `index_scores` for SM90: the same arguments, and the same scores up to the order in which
each score's D products are summed. `index_scores` puts a tile of up to `block_m` query rows in
the M dimension of its dot and keeps a key tile inside one page. A 16-row tile is below the 64
rows of a Hopper warpgroup MMA, so it runs on `mma.sync`, and with 32-token pages the key tile
is only 32 wide. Here a pass picks one of three kernels by its geometry:

- 16-row tiles, the decode passes and every pass under FORCE_DETERMINISTIC=1: the keys take the
  M dimension, `tl.dot(K[keys, D], Q.T[D, 16])`. 32-token pages take 128 keys per tile, reading
  the page table once per page; other page sizes take 64 keys, reading it once per key.
- 64-row tiles over 32-token pages, the other prefill passes: the rows keep the M dimension and
  a key tile spans two or four pages, 64 keys when the pass has many row tiles, 128 otherwise.
- Any other pass runs `index_scores` itself.

A program takes one row tile of one request and every `splits`-th key tile of its causal extent,
as in `index_scores`.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..spans import one_device, plain_bits, spans_apart
from .index_scores import index_scores

#: The widest index key these kernels take; a wider key runs `index_scores`.
_MAX_DIM = 128
#: Keys that a validity check gathers at a time: 2**18 keys of 256 columns are 256 MiB in FP32.
_READ_CHUNK = 2**18

#: The deployment domain of the index scorers. The cells take these key widths, page sizes and
#: tile heights; 256-wide keys and 32-row tiles run `index_scores`.
KEY_DIMS = (128, 256)
PAGE_SIZES = (16, 32, 64, 128)
TILE_HEIGHTS = (16, 32, 64)
#: Rows of one step: four times the 8192-token steps of the deployment's largest batch.
MAX_ROWS = 32768
#: Keys a row scores and page-table columns of one request. 2**20 keys is 64 times the
#: deployment's largest `max_seq_len`, 16384: a bound with a margin, not a context the model
#: supports.
MAX_CONTEXT = 2**20
MAX_PAGES = 65536
#: Keys of a split's tile: the planner's split counts never exceed the tiles of the buffer.
_SPLIT_KEYS = 64
#: Largest row stride of the queries, scores and page table, and largest cache slot stride, in
#: elements.
MAX_ROW_STRIDE = 2**21
MAX_SLOT_STRIDE = 2**31 - 1
#: The row-tile count from which a 64-row pass over 32-token pages takes 64-key tiles.
_PREFILL_NARROW_TILES = 16

# The kernel `_path` picks for a pass.
_KEYS64 = "keys64"
_KEYS128 = "keys128_tpb32"
_ROWS64_KEYS64 = "rows64_keys64_tpb32"
_ROWS64_KEYS128 = "rows64_keys128_tpb32"
_BASELINE = "index_scores"


def _path(tpb: int, dim: int, block_m: int, num_tiles: int) -> str:
    """The kernel of a pass, from its page size, key width, tile height and row-tile count.

    A 16-row pass does not read `num_tiles`: its kernel is a constant of the deployment, so a
    row's scores do not depend on the rows batched with it.
    """
    if dim > _MAX_DIM:
        return _BASELINE
    if block_m == 16:
        return _KEYS128 if tpb == 32 else _KEYS64
    if block_m == 64 and tpb == 32:
        return _ROWS64_KEYS64 if num_tiles >= _PREFILL_NARROW_TILES else _ROWS64_KEYS128
    return _BASELINE


def _pass_path(
    cache: torch.Tensor, k_offsets: torch.Tensor, dim: int, block_m: int, tiles: int
) -> str:
    """The kernel of a pass; a pass without page-table columns or cache slots runs
    `index_scores`."""
    if k_offsets.shape[1] == 0 or cache.shape[0] == 0:
        return _BASELINE
    return _path(cache.shape[1], dim, block_m, tiles)


def _launch_splits(path: str, splits: int, width: int) -> int:
    """The programs a pass launches per row tile: at least one and no more than the key tiles of
    the score buffer, 128 keys each for the kernels of 128-key tiles and 64 otherwise. A tile's
    scores do not depend on the program that computes them, so the count changes no bit."""
    if path == _KEYS128 or path == _ROWS64_KEYS128:
        return max(1, min(splits, triton.cdiv(width, 128)))
    return max(1, min(splits, triton.cdiv(width, _SPLIT_KEYS)))


@triton.jit
def _page_slot(page_offsets, page, page_table_width, num_slots, SLOT_SCALE: tl.constexpr):
    """The cache slot of one page-table entry, and whether the entry names one.

    The entry is read in bounds whatever `page` is; an entry past the table, unallocated (-1) or
    past the cache gives slot 0 and False.
    """
    offset = tl.load(page_offsets + tl.minimum(page, page_table_width - 1))
    slot = (offset // SLOT_SCALE).to(tl.int64)
    ok = (page < page_table_width) & (offset >= 0) & (slot < num_slots)
    return tl.where(ok, slot, 0), ok


@triton.jit
def _tpb32_slots(
    page_offsets,
    first_page,
    page_of_key,
    page_table_width,
    num_slots,
    SLOT_SCALE: tl.constexpr,
    PAGES: tl.constexpr,
):
    """The slot of each key of a tile of `PAGES` (2 or 4) consecutive 32-token pages, and
    whether its page is allocated. `page_of_key` is each key's page within the tile."""
    s0, v0 = _page_slot(page_offsets, first_page, page_table_width, num_slots, SLOT_SCALE)
    s1, v1 = _page_slot(page_offsets, first_page + 1, page_table_width, num_slots, SLOT_SCALE)
    if PAGES == 2:
        slots = tl.where(page_of_key == 0, s0, s1)
        ok = tl.where(page_of_key == 0, v0, v1)
    else:
        s2, v2 = _page_slot(page_offsets, first_page + 2, page_table_width, num_slots, SLOT_SCALE)
        s3, v3 = _page_slot(page_offsets, first_page + 3, page_table_width, num_slots, SLOT_SCALE)
        slots = tl.where(
            page_of_key == 0,
            s0,
            tl.where(page_of_key == 1, s1, tl.where(page_of_key == 2, s2, s3)),
        )
        ok = tl.where(
            page_of_key == 0,
            v0,
            tl.where(page_of_key == 1, v1, tl.where(page_of_key == 2, v2, v3)),
        )
    return slots, ok


@triton.jit
def _index_scores_keys64_kernel(
    q,
    q_stride,
    cache,
    cache_slot_stride,
    cache_token_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    num_splits,
    num_requests,
    SLOT_SCALE: tl.constexpr,
    TPB: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
):
    """64 keys per tile in the M dimension, each key's page read on its own (any page size)."""
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    if nrows <= 0:
        return
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    if b < 0 or b >= num_requests:
        return
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    extent = tl.load(row_len + row0 + nrows - 1)
    d = tl.arange(0, D)
    query_t = tl.trans(
        tl.load(
            q + rows[:, None].to(tl.int64) * q_stride + d[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
    )
    n64 = tl.arange(0, 64)
    page_offsets = offsets + b * offsets_stride
    out = logits + rows[:, None].to(tl.int64) * logits_stride
    for kt in range(split, tl.cdiv(extent, 64), num_splits):
        cols = kt * 64 + n64
        valid = cols < extent
        page_offset = tl.load(page_offsets + cols // TPB, mask=valid, other=0)
        slots = (page_offset // SLOT_SCALE).to(tl.int64)
        keys = tl.load(
            cache
            + slots[:, None] * cache_slot_stride
            + (cols % TPB).to(tl.int64)[:, None] * cache_token_stride
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        tl.store(
            out + cols[None, :],
            tl.trans(tl.dot(keys, query_t)),
            mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
        )


@triton.jit
def _index_scores_keys128_tpb32_kernel(
    q,
    q_stride,
    cache,
    cache_slot_stride,
    cache_token_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    num_splits,
    num_requests,
    page_table_width,
    num_slots,
    SLOT_SCALE: tl.constexpr,
    BM: tl.constexpr,
    D: tl.constexpr,
):
    """128 keys of four 32-token pages per tile in the M dimension, four page-table reads."""
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    if nrows <= 0:
        return
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    if b < 0 or b >= num_requests:
        return
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    extent = tl.load(row_len + row0 + nrows - 1)
    d = tl.arange(0, D)
    query_t = tl.trans(
        tl.load(
            q + rows[:, None].to(tl.int64) * q_stride + d[None, :],
            mask=row_ok[:, None],
            other=0.0,
        )
    )
    n128 = tl.arange(0, 128)
    token = (n128 & 31).to(tl.int64)
    page_of_key = n128 >> 5
    page_offsets = offsets + b * offsets_stride
    out = logits + rows[:, None].to(tl.int64) * logits_stride
    for kt in range(split, tl.cdiv(extent, 128), num_splits):
        cols = kt * 128 + n128
        slots, ok = _tpb32_slots(
            page_offsets, kt * 4, page_of_key, page_table_width, num_slots, SLOT_SCALE, 4
        )
        valid = (cols < extent) & ok
        keys = tl.load(
            cache
            + slots[:, None] * cache_slot_stride
            + token[:, None] * cache_token_stride
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        tl.store(
            out + cols[None, :],
            tl.trans(tl.dot(keys, query_t)),
            mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
        )


@triton.jit
def _index_scores_rows64_tpb32_kernel(
    q,
    q_stride,
    cache,
    cache_slot_stride,
    cache_token_stride,
    offsets,
    offsets_stride,
    row_req,
    row_len,
    tile_row0,
    tile_rows,
    logits,
    logits_stride,
    num_splits,
    num_requests,
    page_table_width,
    num_slots,
    SLOT_SCALE: tl.constexpr,
    LOGITS_ALIGNED: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
):
    """`BM` (64) rows in the M dimension against `BN` (64 or 128) keys of 32-token pages."""
    t = tl.program_id(0)
    split = tl.program_id(1)
    row0 = tl.load(tile_row0 + t)
    nrows = tl.load(tile_rows + t)
    if nrows <= 0:
        return
    rows = row0 + tl.arange(0, BM)
    row_ok = tl.arange(0, BM) < nrows
    b = tl.load(row_req + row0).to(tl.int64)
    if b < 0 or b >= num_requests:
        return
    lens = tl.load(row_len + rows, mask=row_ok, other=0)
    extent = tl.load(row_len + row0 + nrows - 1)
    # Key tiles below every row's length store without a column mask.
    min_len = tl.min(tl.where(row_ok, lens, extent), axis=0)
    d = tl.arange(0, D)
    query = tl.load(
        q + rows[:, None].to(tl.int64) * q_stride + d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    n = tl.arange(0, BN)
    token = (n & 31).to(tl.int64)
    page_of_key = n >> 5
    page_offsets = offsets + b * offsets_stride
    # A row stride that is a multiple of four, stated so the stores can be vectorized.
    stride = (logits_stride >> 2) << 2 if LOGITS_ALIGNED else logits_stride
    out = logits + rows[:, None].to(tl.int64) * stride
    for kt in range(split, tl.cdiv(extent, BN), num_splits):
        cols = kt * BN + n
        slots, ok = _tpb32_slots(
            page_offsets,
            kt * (BN // 32),
            page_of_key,
            page_table_width,
            num_slots,
            SLOT_SCALE,
            BN // 32,
        )
        valid = (cols < extent) & ok
        keys = tl.load(
            cache
            + slots[:, None] * cache_slot_stride
            + token[:, None] * cache_token_stride
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.dot(query, tl.trans(keys))
        if kt * BN + BN <= min_len:
            tl.store(out + cols[None, :], scores, mask=row_ok[:, None])
        else:
            tl.store(
                out + cols[None, :],
                scores,
                mask=row_ok[:, None] & (cols[None, :] < lens[:, None]),
            )


def check_row_tiles(
    logits: torch.Tensor,
    rows: int,
    k_offsets: torch.Tensor,
    slot_scale: int,
    slots: int,
    tpb: int,
    row_req: torch.Tensor,
    row_len: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
    block_m: int,
    inputs: tuple[torch.Tensor, ...] = (),
) -> None:
    """Raise unless the score kernels read and write the rows and tiles as the arguments
    describe them.

    The kernels read `row_req`, `row_len`, `tile_row0` and `tile_rows` as packed int32 vectors
    by index. A tile program reads the request of its first row and the length of its last
    row, so the tiles partition the rows into runs of 1 to `block_m` rows of one request, each
    run in increasing length order. A length is at least 0; a row of length 0 scores nothing.
    A key below a row's length reads its page through `k_offsets`, so that page is allocated
    and inside the cache's `slots`. Each row of `logits` has storage of its own and shares no
    byte with the vectors, `k_offsets` or the other `inputs`. The checks read the vectors back
    to the host.
    """
    vectors = (row_req, row_len, tile_row0, tile_rows)
    assert (
        all(x.dim() == 1 and x.is_contiguous() and x.dtype == torch.int32 for x in vectors)
        and row_req.numel() == row_len.numel() == rows
        and tile_row0.numel() == tile_rows.numel()
        and k_offsets.dim() == 2
        and k_offsets.dtype == torch.int32
        and k_offsets.stride(1) == 1
    ), "the kernels read packed int32 row and tile vectors, one entry for each row and tile"
    assert (
        logits.dim() == 2
        and logits.shape[0] >= rows
        and logits.stride(1) == 1
        and (logits.shape[0] <= 1 or logits.stride(0) >= logits.shape[1])
    ), "the logits hold a row of their own for each query row"
    assert all(spans_apart(logits, t) for t in (*vectors, k_offsets, *inputs)), (
        "the logits share no byte with an input"
    )
    assert bool((row_len >= 0).all()), "a row's length is at least 0"
    covered = torch.zeros(rows, dtype=torch.int64)
    for first, count in zip(tile_row0.tolist(), tile_rows.tolist()):
        assert 1 <= count <= block_m and first >= 0 and first + count <= rows, (
            "every tile holds 1 to block_m consecutive rows of the step"
        )
        covered[first : first + count] += 1
        run = slice(first, first + count)
        assert bool((row_req[run] == row_req[first]).all()), "a tile holds rows of one request"
        assert bool((row_len[run].diff() >= 0).all()), "a tile is in increasing length order"
    assert bool((covered == 1).all()), "the tiles cover every row once"
    requests, pages = k_offsets.shape
    for request, keys in zip(row_req.tolist(), row_len.tolist()):
        if keys <= 0:
            continue
        needed = -(-keys // tpb)
        assert 0 <= request < requests and needed <= pages, (
            "a row with keys names a request whose page table holds all its keys"
        )
        page_offsets = k_offsets[request, :needed].long()
        allocated = bool((page_offsets >= 0).all())
        inside = bool((page_offsets // slot_scale < slots).all())
        assert allocated and inside, "the pages of a row's keys are allocated and inside the cache"


def read_keys(
    k_offsets: torch.Tensor,
    slot_scale: int,
    row_req: torch.Tensor,
    row_len: torch.Tensor,
    tpb: int,
    num_slots: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """The cache slot and page token of every key that a row reads, each key of the cache once,
    in chunks of at most `_READ_CHUNK` keys.

    The rows of a request read prefixes of its keys, so together they read its longest one.
    That is every token of its pages before the last, and a prefix of the last. Requests that
    share a page read prefixes of its tokens, so the longest of them covers the others. The
    work goes by the live requests and by the `num_slots` slots of the cache, in blocks of at
    most `_READ_CHUNK` entries. Call it after `check_row_tiles`, which bounds the requests and
    pages of the rows with keys.
    """
    device = k_offsets.device
    lengths, requests = row_len.long(), row_req.long()
    live = lengths > 0
    # The longest prefix of each request that a row reads.
    ids, inverse = torch.unique(requests[live], return_inverse=True)
    longest = torch.zeros(ids.numel(), dtype=torch.long, device=device)
    longest = longest.scatter_reduce(0, inverse, lengths[live], reduce="amax")
    pages = -(-int(longest.max()) // tpb) if ids.numel() else 0
    starts = torch.arange(pages, device=device) * tpb
    # The most tokens that a request reads of each slot, in blocks of requests.
    counts = torch.zeros(num_slots, dtype=torch.long, device=device)
    step = max(1, _READ_CHUNK // max(pages, 1))
    for first in range(0, ids.numel(), step):
        read = (longest[first : first + step, None] - starts[None, :]).clamp(0, tpb)
        used = read > 0
        offsets = k_offsets[ids[first : first + step], :pages][used].long()
        slots = torch.div(offsets, slot_scale, rounding_mode="floor")
        counts.scatter_reduce_(0, slots, read[used], reduce="amax")
    # The tokens of each slot, in blocks of slots.
    slots = torch.nonzero(counts).flatten()
    tokens = torch.arange(tpb, device=device)
    step = max(1, _READ_CHUNK // tpb)
    for first in range(0, slots.numel(), step):
        block = slots[first : first + step]
        slot, token = torch.nonzero(tokens[None, :] < counts[block, None], as_tuple=True)
        yield block[slot], token


class IndexScoresSm90(OpWrapper):
    """`index_scores` on Hopper, with key tiles that can span pages. The arguments and the
    result are those of `index_scores`: in place, `logits[r, n] = sum_d q[r, d] *
    key(row_req[r], n)[d]` in FP32 for every `n < row_len[r]`, where `key(b, n)` is request b's
    BF16 index key at position n (page `n // tpb` at slot `k_offsets[b, n // tpb] // slot_scale`
    of `cache`). Returns `logits`; columns at or past a row's length are left as they were.

    `q` `[N, D]` BF16, unit last-dim stride. `cache` `[slots, tpb, 1, D]` BF16, every position
    below a row's length written. `k_offsets` int32 `[requests, pages]`, unit last-dim stride,
    -1 at an unallocated page. `row_req` and `row_len` int32 `[N]`. The row tiles (`tile_row0`,
    `tile_rows`, int32 `[T]`) partition the rows into runs of one to `block_m` consecutive rows
    of one request, each run in increasing length order, so its last row bounds the run's keys.
    `logits` FP32 `[N, ld]` with `ld` at least every row's length. `splits` programs share a row
    tile's keys; it does not change the result. `slot_scale`, the page size and the key width
    are constants of the deployment.
    """

    ARCHS = frozenset({Arch.SM_90})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode rows of 32-token pages with 1, 0, 32, 129 and 2101 keys, splits clamped",
            spec=dict(tpb=32, rows=(1, 1, 1, 1, 1), past=(0, -1, 31, 128, 2100), splits=40),
        ),
        Cell(
            why="deterministic prefill tiles of 16 rows over 32-token pages beside decode rows",
            spec=dict(tpb=32, rows=(40, 1, 1), past=(100, 0, 4095), splits=8),
        ),
        Cell(
            why="histories of 63, 64 and 130 keys, a 64-key tile over four 16-token pages",
            spec=dict(tpb=16, rows=(1, 1, 1), past=(62, 63, 129), splits=2),
        ),
        Cell(
            why="deterministic prefill tiles of 16 rows over 16-token pages beside a decode row",
            spec=dict(tpb=16, rows=(20, 1), past=(40, 700), splits=3),
        ),
        Cell(
            why="short chunks from two requests in 64-token pages",
            spec=dict(tpb=64, rows=(3, 3), past=(700, 1500), splits=8),
        ),
        Cell(
            why="two 64-key tiles per 128-token page, a 17-row chunk and a decode row",
            spec=dict(tpb=128, rows=(17, 1), past=(0, 900), splits=2),
        ),
        Cell(
            why="prefill chunks after a prefix in 64-row tiles, 128-key tiles of 32-token pages",
            spec=dict(tpb=32, rows=(300, 70), past=(0, 900), splits=2, block_m=64),
        ),
        Cell(
            why="sixteen or more 64-row tiles, 64-key tiles of 32-token pages",
            spec=dict(
                tpb=32, rows=(260, 130, 300, 400), past=(0, 33, 1000, 64), splits=3, block_m=64
            ),
        ),
        Cell(
            why="64-row tiles of 64-token pages run index_scores",
            spec=dict(tpb=64, rows=(300, 70), past=(0, 900), splits=2, block_m=64),
        ),
        Cell(
            why="32-row tiles run index_scores",
            spec=dict(tpb=32, rows=(50, 1), past=(10, 300), splits=4, block_m=32),
        ),
        Cell(
            why="256-wide keys run index_scores",
            spec=dict(tpb=32, rows=(1, 1), past=(5, 600), splits=4, dim=256),
        ),
        Cell(
            why="a decode row of a 32768-key buffer at the 512 splits that the indexer's planner "
            "asks for on 132 SMs: the pass launches one split for each key tile",
            spec=dict(tpb=32, rows=(1,), past=(32767,), splits=512),
        ),
    )

    note = """
    Every dot runs on the tensor cores over BF16 operands with FP32 accumulation. A product of
    two BF16 values is exact in FP32 unless it underflows FP32's normal range, so a score
    differs from an FP32 reference, and from `index_scores`, only in how the D products are
    summed and in the rounding of products that underflow. The scores of a 16-row pass
    are a function of the row and its keys alone: the kernel is fixed by the page size and the
    key width, and the MMA instruction and the order of its K steps do not depend on the other
    rows of the tile, the tile count or `splits`. A 64-row pass over 32-token pages picks its
    key tile width by the row-tile count. Under FORCE_DETERMINISTIC=1 the indexer runs only
    16-row passes, for `index_scores` as here, so that choice never reaches a deterministic
    step. A page-table entry past the table, or -1, contributes no key; every position below a
    row's length must still be in an allocated page, as for `index_scores`. The kernels offset
    slots and tokens in 64 bits; `index_scores` offsets a token in 32.

    A pass launches at least one split and no more than the key tiles of the score buffer,
    whatever `splits` asks for: the indexer's planner asks for up to 32 per SM.

    `is_valid` admits the deployment domain: keys of `KEY_DIMS`, pages of `PAGE_SIZES`, tiles of
    `TILE_HEIGHTS`, dense key rows in the cache, at most `MAX_ROWS` rows, `MAX_CONTEXT` keys a
    row and `MAX_PAGES` pages a request, and row strides of at most 2**21 elements, with keys
    that the rows read and scores that are finite in FP32. A launch then holds at most 32768
    row tiles and 16384 splits, and the 32-bit token offset of `index_scores` stays below
    128 * 256.
    """

    def __call__(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        logits: torch.Tensor,
        splits: int = 1,
        block_m: int = 16,
    ) -> torch.Tensor:
        num_tiles = tile_row0.numel()
        if num_tiles == 0:
            return logits
        path = _pass_path(cache, k_offsets, q.shape[1], block_m, num_tiles)
        splits = _launch_splits(path, splits, logits.shape[1])
        if path == _BASELINE:
            return index_scores(
                q,
                cache,
                k_offsets,
                slot_scale,
                row_req,
                row_len,
                tile_row0,
                tile_rows,
                logits,
                splits,
                block_m,
            )
        args = (
            q,
            q.stride(0),
            cache,
            cache.stride(0),
            cache.stride(1),
            k_offsets,
            k_offsets.stride(0),
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            logits,
            logits.stride(0),
        )
        geometry = (k_offsets.shape[0], k_offsets.shape[1], cache.shape[0])
        if path == _KEYS64:
            _index_scores_keys64_kernel[(num_tiles, splits)](
                *args,
                splits,
                k_offsets.shape[0],
                SLOT_SCALE=slot_scale,
                TPB=cache.shape[1],
                BM=block_m,
                D=q.shape[1],
                num_warps=4,
                num_stages=3,
            )
        elif path == _KEYS128:
            _index_scores_keys128_tpb32_kernel[(num_tiles, splits)](
                *args,
                splits,
                *geometry,
                SLOT_SCALE=slot_scale,
                BM=block_m,
                D=q.shape[1],
                num_warps=4,
                num_stages=3,
            )
        else:
            block_n = 64 if path == _ROWS64_KEYS64 else 128
            _index_scores_rows64_tpb32_kernel[(num_tiles, splits)](
                *args,
                splits,
                *geometry,
                SLOT_SCALE=slot_scale,
                LOGITS_ALIGNED=logits.stride(0) % 4 == 0 and logits.data_ptr() % 16 == 0,
                BM=block_m,
                BN=block_n,
                D=q.shape[1],
                num_warps=4 if block_n == 64 else 8,
                num_stages=3,
            )
        return logits

    def reference(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        logits: torch.Tensor,
        splits: int = 1,
        block_m: int = 16,
    ) -> torch.Tensor:
        """The FP32 scores of `index_scores.reference`; ignores the tiles, `splits` and `block_m`.
        A row of length 0 reads no page, so its request need not index the table."""
        out = logits.clone()
        tpb = cache.shape[1]
        for r, (b, n) in enumerate(zip(row_req.tolist(), row_len.tolist())):
            if n <= 0:
                continue
            pos = torch.arange(n, device=q.device)
            slots = k_offsets[b, pos // tpb].long() // slot_scale
            out[r, :n] = cache[slots, pos % tpb, 0].float() @ q[r].float()
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        k_offsets: torch.Tensor,
        slot_scale: int,
        row_req: torch.Tensor,
        row_len: torch.Tensor,
        tile_row0: torch.Tensor,
        tile_rows: torch.Tensor,
        logits: torch.Tensor,
        splits: int = 1,
        block_m: int = 16,
    ) -> None:
        # A pass launches between one split and the key tiles of the buffer, whatever `splits`.
        del splits
        dim, tpb = q.shape[-1], cache.shape[1]
        assert plain_bits(q, cache, k_offsets, row_req, row_len, tile_row0, tile_rows, logits), (
            "the kernels read the stored bits: no negated or conjugated view"
        )
        assert (
            q.dim() == 2
            and q.stride(1) == 1
            and q.dtype == cache.dtype == torch.bfloat16
            and cache.dim() == 4
            and cache.shape[2:] == (1, dim)
            and cache.stride()[1:] == (dim, dim, 1)
            and k_offsets.dim() == 2
            and k_offsets.dtype == torch.int32
            and k_offsets.stride(1) == 1
            and row_req.dtype == row_len.dtype == torch.int32
            and logits.dim() == 2
            and logits.dtype == torch.float32
            and logits.stride(1) == 1
            and slot_scale > 0
        ), "IndexScoresSm90 received unsupported inputs: the cache holds dense key rows"
        assert dim in KEY_DIMS and tpb in PAGE_SIZES and block_m in TILE_HEIGHTS, (
            "the keys are 128 or 256 wide, the pages 16 to 128 tokens, the tiles 16 to 64 rows"
        )
        assert q.shape[0] <= MAX_ROWS, "a step holds at most 32768 rows"
        assert logits.shape[1] <= MAX_CONTEXT and k_offsets.shape[1] <= MAX_PAGES, (
            "a row scores at most 2**20 keys of at most 65536 pages"
        )
        assert max(q.stride(0), logits.stride(0), k_offsets.stride(0)) <= MAX_ROW_STRIDE, (
            "the queries, scores and page table have row strides of at most 2**21 elements"
        )
        assert cache.stride(0) <= MAX_SLOT_STRIDE, "the cache slot stride is below 2**31 elements"
        assert one_device(q, cache, k_offsets, row_req, row_len, tile_row0, tile_rows, logits), (
            "the kernels read every tensor on one device"
        )
        # A step of no rows has no tiles, and writes nothing.
        longest = int(row_len.max()) if row_len.numel() else 0
        assert longest <= logits.shape[1], "the scores hold every key of every row"
        check_row_tiles(
            logits,
            q.shape[0],
            k_offsets,
            slot_scale,
            cache.shape[0],
            tpb,
            row_req,
            row_len,
            tile_row0,
            tile_rows,
            block_m,
            (q, cache),
        )
        # Each of the D products of a score is at most the largest query magnitude times the
        # largest read key magnitude, so the FP32 sum is finite when the keys that the rows read
        # are finite and D times those two magnitudes stays below 2**127.
        key_max, num_slots = 0.0, cache.shape[0]
        for slots, tokens in read_keys(k_offsets, slot_scale, row_req, row_len, tpb, num_slots):
            keys = cache[slots, tokens].float()
            assert bool(torch.isfinite(keys).all()), "every key that a row reads is finite"
            key_max = max(key_max, float(keys.abs().max()))
        q_max = float(q.float().abs().max()) if q.numel() else 0.0
        assert q_max * key_max * dim < 2**127, "every score is finite in FP32"


index_scores_sm90 = IndexScoresSm90()
