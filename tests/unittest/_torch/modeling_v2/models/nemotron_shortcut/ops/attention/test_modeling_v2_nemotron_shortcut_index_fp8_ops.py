# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of the packed FP8 index entries: index_key_store_fp8 and index_scores_fp8.

A cell's `rows[b]` is the number of rows request `b` brings to the step and `past[b]` the
tokens it holds before the step: its rows sit at positions `past[b] + i` and each sees
`position + 1` keys. The paged state is real: int32 block offsets `[requests, 2, pages]`
over shuffled slots, `-1` past each request, and packed FP8 pages that are a view of wider
pages, so a stray write into the gap shows.

The store test compares every byte of the pages with the reference. Every store cell writes
one key row of zeros, whose scale is the 1e-12 floor. The score test writes the pages
itself: keys and queries are small integers and the scales are powers of two, so every
product, sum and scale is exact and the scores are compared bitwise. An E4M3 query row holds
one 448, which makes its per-row scale a power of two too. One cell also scores a live E4M3
query row of zeros, whose scale the floor keeps above 0, so its scores are +0. A request in a cell's
`idle` has rows of length zero, which score nothing. An E4M3 query cell also scores a row with
one BF16 value that E4M3 does not hold: the scores are those of the rounded query, not of the
exact one. It also scores random keys and queries, whose FP8 dots round. Each score is then
within 128 * 2**-13 of the sum of its absolute products times the scales, as SM90's FP8 tensor
cores keep about 14 significant bits of a running sum. The first BF16-query cell scores random
keys and queries too, within 2 * 128 * 2**-23 of that sum, as its dot accumulates in FP32.

The persistent kernel's contract is the split kernel's bits, so on normal data, where sums
round, the cells that ask for it are also compared bitwise with the split kernel and with a
second run of their own. A CPU test checks that both entries reject row and tile vectors that
their kernels would misread.

A pure decode step scores the verify rows of a request as one row tile, or as tiles of 16 rows
and the rest when the request has more (`IndexState.decode_plan`). The request-tile cells score
normal data with one row per tile and with these tiles, and compare every bit of the two scores
and of their top-k selections.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_key_store_fp8 import (
    FP8_PAGE_SCALE_BYTES,
    fp8_page_keys,
    fp8_page_scales,
    index_key_store_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_scores_fp8 import (
    index_scores_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_topk_rows import (
    index_topk_rows,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the FP8 index entries are certified on SM90",
)

DEV = "cuda"
#: The dtype of the indexer's keys and queries.
DTYPE = torch.bfloat16
#: Width of an index key.
DIM = 128
#: A page's K offset is its slot times this; its V offset is one more.
SLOT_SCALE = 2
#: Bytes past each packed page in its wider row, which no write may touch.
GAP = 48
#: Pre-fill byte of the pages, and pre-fill of the scores above every reachable score.
FILL, SENTINEL = 0x5A, 12345.0


def _why(cell: Cell) -> str:
    return cell.why


def _generator(cell: Cell) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(cell.seed_base())


def _bits(t: torch.Tensor) -> torch.Tensor:
    """The bits of FP32 scores, as integers: signed zeros differ."""
    return t.view(torch.int32)


def _block_offsets(tokens: list[int], tpb: int, gen: torch.Generator) -> tuple[torch.Tensor, int]:
    """Block offsets of requests holding `tokens[b]` tokens, and the slots they index."""
    pages = [-(-n // tpb) for n in tokens]
    slots = sum(pages) + 3
    slot_of = torch.randperm(slots, generator=gen, device=DEV).to(torch.int32)
    offsets = torch.full((len(tokens), 2, max(pages)), -1, dtype=torch.int32, device=DEV)
    first = 0
    for b, count in enumerate(pages):
        offsets[b, 0, :count] = slot_of[first : first + count] * SLOT_SCALE
        offsets[b, 1, :count] = offsets[b, 0, :count] + 1
        first += count
    return offsets, slots


def _step(spec: dict, gen: torch.Generator) -> tuple[torch.Tensor, ...]:
    """Each row's request and position, the block offsets, and the wider rows of the pages."""
    requests = torch.cat(
        [torch.full((n,), b, dtype=torch.int32, device=DEV) for b, n in enumerate(spec["rows"])]
    )
    positions = torch.cat(
        [
            torch.arange(past, past + n, dtype=torch.int32, device=DEV)
            for past, n in zip(spec["past"], spec["rows"])
        ]
    )
    tpb = spec["tpb"]
    tokens = [past + n for past, n in zip(spec["past"], spec["rows"])]
    offsets, slots = _block_offsets(tokens, tpb, gen)
    if "unallocated" in spec:
        request, page = spec["unallocated"]
        offsets[request, :, page] = -1
    width = tpb * (DIM + FP8_PAGE_SCALE_BYTES)
    wide = torch.full((slots, width + GAP), FILL, dtype=torch.uint8, device=DEV)
    return requests, positions, offsets, wide


def _pages(wide: torch.Tensor, tpb: int) -> torch.Tensor:
    """The packed FP8 index-key pages `[slots, tpb, 1, DIM + 16]` inside the wider rows."""
    page = wide[:, : tpb * (DIM + FP8_PAGE_SCALE_BYTES)].view(
        -1, tpb, 1, DIM + FP8_PAGE_SCALE_BYTES
    )
    assert page.stride(0) == wide.stride(0)
    return page


def _row_tiles(rows: tuple[int, ...], block_m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """First row and row count of every run of at most `block_m` rows of one request."""
    tiles = []
    first = 0
    for n in rows:
        tiles += [(first + i, min(block_m, n - i)) for i in range(0, n, block_m)]
        first += n
    grid = torch.tensor(tiles, dtype=torch.int32, device=DEV).T.contiguous()
    return grid[0], grid[1]


@requires_sm90
@pytest.mark.parametrize("cell", index_key_store_fp8.CELLS, ids=_why)
def test_index_key_store_fp8_cells(cell: Cell, certifying) -> None:  # noqa: F811
    certifying(index_key_store_fp8)
    gen = _generator(cell)
    requests, positions, offsets, wide = _step(cell.spec, gen)
    page = _pages(wide, cell.spec["tpb"])
    # The keys are a column slice of a wider projection. Every cell writes row 0, whose key is
    # zero: its scale is the 1e-12 floor and its E4M3 values are zero.
    projection = torch.randn(requests.numel(), DIM + 16, generator=gen, device=DEV)
    projection[0, 16:] = 0
    keys = projection.to(DTYPE)[:, 16:]
    args = (keys, page, offsets[:, 0], SLOT_SCALE, requests, positions)
    expected = wide.clone()
    expected[:, : page.shape[1] * page.shape[3]] = index_key_store_fp8.reference(*args).flatten(1)
    assert index_key_store_fp8(*args) is None
    # Every byte of the wider rows: a stray write shows as well as a missing one.
    assert torch.equal(wide, expected)


def _integer_keys(page: torch.Tensor, gen: torch.Generator) -> None:
    """Small-integer E4M3 keys with power-of-two FP32 scales in every packed page."""
    keys = torch.randint(-3, 4, fp8_page_keys(page).shape, generator=gen, device=DEV)
    fp8_page_keys(page).copy_(keys.float().to(torch.float8_e4m3fn))
    exponents = torch.randint(-4, 2, fp8_page_scales(page).shape, generator=gen, device=DEV)
    fp8_page_scales(page).copy_(torch.exp2(exponents.float()))


def _integer_queries(rows: int, q_fp8: bool, gen: torch.Generator) -> torch.Tensor:
    """Small-integer queries; an E4M3 query row carries one 448 at a 2^-4 scale."""
    q = torch.randint(-3, 4, (rows, DIM), generator=gen, device=DEV).float()
    if q_fp8:
        column = torch.randint(0, DIM, (rows,), generator=gen, device=DEV)
        q[torch.arange(rows, device=DEV), column] = 448.0
        q = q / 16
    return q.to(DTYPE)


def _lengths(spec: dict, requests: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Each row's causal length; the rows of an idle request have none."""
    lengths = positions + 1
    for b in spec.get("idle", ()):
        lengths[requests == b] = 0
    return lengths


def _bindings(spec: dict) -> dict:
    """The constants a binding fixes for the cell."""
    return dict(q_fp8=spec.get("q_fp8", False), persist=spec.get("persist", False))


def _score_args(spec: dict, gen: torch.Generator, integers: bool) -> tuple:
    requests, positions, offsets, wide = _step(spec, gen)
    page = _pages(wide, spec["tpb"])
    lengths = _lengths(spec, requests, positions)
    rows = requests.numel()
    if integers:
        _integer_keys(page, gen)
        q = _integer_queries(rows, spec.get("q_fp8", False), gen)
    else:
        keys = torch.randn(fp8_page_keys(page).shape, generator=gen, device=DEV)
        fp8_page_keys(page).copy_(keys.to(torch.float8_e4m3fn))
        scales = torch.rand(fp8_page_scales(page).shape, generator=gen, device=DEV)
        fp8_page_scales(page).copy_(0.01 + scales)
        q = torch.randn(rows, DIM, generator=gen, device=DEV).to(DTYPE)
    width = int(lengths.max())
    logits = torch.full((rows, -(-width // 4) * 4), SENTINEL, device=DEV)[:, :width]
    block_m = spec.get("block_m", 16)
    return (
        q,
        page,
        offsets[:, 0],
        SLOT_SCALE,
        requests,
        lengths,
        *_row_tiles(spec["rows"], block_m),
        logits,
        spec["splits"],
        block_m,
    )


def _absolute(args: tuple) -> tuple:
    """Score arguments with the query and the keys of `args` made nonnegative, and new scores:
    the reference then gives the sum of the absolute products times the scales."""
    page = args[1].clone()
    keys = fp8_page_keys(page).view(torch.uint8)
    keys.copy_(keys & 0x7F)
    return (args[0].abs(), page, *args[2:8], torch.full_like(args[8], SENTINEL), *args[9:])


def _check_noisy_scores(cell: Cell, bindings: dict, dot_units: float) -> None:
    """On random keys and queries each written score lies within `dot_units` of the sum of its
    absolute products times the scales, for the rounding of the op's dot, and (D + 4) * 2**-24
    of that sum more: the FP32 sum of the reference and the products with the two scales. The
    scores past each row's length keep the pre-fill."""
    noisy = _score_args(cell.spec, _generator(cell), integers=False)
    expected = index_scores_fp8.reference(*noisy, **bindings)
    magnitude = index_scores_fp8.reference(*_absolute(noisy), **bindings)
    # The oracles and the mask of written scores come before the call, so a call that writes
    # into its inputs cannot move them.
    columns = torch.arange(noisy[8].shape[1], device=DEV)
    written = columns[None, :] < noisy[5][:, None]
    assert index_scores_fp8(*noisy, **bindings) is noisy[8]
    assert torch.equal(_bits(noisy[8][~written]), _bits(expected[~written]))
    allowed = magnitude * (dot_units + (DIM + 4) * 2.0**-24)
    excess = ((noisy[8] - expected).abs() - allowed)[written]
    assert bool((excess <= 0).all()), f"a score exceeds its tolerance by {float(excess.max()):.3e}"


@requires_sm90
@pytest.mark.parametrize("cell", index_scores_fp8.CELLS, ids=_why)
def test_index_scores_fp8_cells(cell: Cell, certifying) -> None:  # noqa: F811
    certifying(index_scores_fp8)
    args = _score_args(cell.spec, _generator(cell), integers=True)
    if cell is index_scores_fp8.CELLS[1]:
        # A live E4M3 query row of zeros: the scale floor keeps its scale above 0, so its scores
        # are +0. Without the floor, the kernel multiplies the row by 1/0, and SM90 clamps the NaN
        # products to 448. Each score then takes the sign of its dot, and `_bits` tells -0 from
        # +0. The row of 601 keys is not the longest row, which the rounding check changes.
        args[0][1] = 0
    logits = args[8]
    bindings = _bindings(cell.spec)
    # The reference keeps the pre-fill at and past each row's length, as the op must.
    expected = index_scores_fp8.reference(*args, **bindings)
    assert index_scores_fp8(*args, **bindings) is logits
    assert torch.equal(_bits(logits), _bits(expected))
    if not bindings["q_fp8"]:
        if cell is index_scores_fp8.CELLS[0]:
            # A BF16 query: the dot sums products of BF16 values in FP32. The products of these
            # operands are far above FP32's subnormal range, so each is exact. Each product and
            # each of the D / 16 accumulator updates of an MMA then moves the dot by at most
            # 2**-23 of the sum of the absolute products.
            _check_noisy_scores(cell, bindings, 2 * DIM * 2.0**-23)
        return
    # 0.3 in BF16 is 0.30078125, and 16 times it rounds to 5 in E4M3. With the row's scale of
    # 1/16, every product and sum stays exact, so only the rounding of the query separates the
    # quantized reference from the exact one. The longest row takes the value.
    q = args[0].clone()
    r = int(args[5].argmax())
    q[r, (int(q[r].abs().argmax()) + 1) % q.shape[1]] = 0.3
    scores = torch.full_like(logits, SENTINEL)
    rounded = (q, *args[1:8], scores, *args[9:])
    expected = index_scores_fp8.reference(*rounded, **bindings)
    exact = index_scores_fp8.reference(*rounded, **{**bindings, "q_fp8": False})
    assert index_scores_fp8(*rounded, **bindings) is scores
    assert torch.equal(_bits(scores), _bits(expected))
    assert not torch.equal(expected[r], exact[r])
    # Random keys and queries: the FP8 dot rounds its running sum. Each of its D additions moves
    # it by at most 2**-13 of the sum of the absolute products: the tensor cores keep about 14
    # significant bits of a running sum (DeepSeek-V3 technical report, section 3.3.2).
    _check_noisy_scores(cell, bindings, DIM * 2.0**-13)


@requires_sm90
@pytest.mark.parametrize(
    "cell", [c for c in index_scores_fp8.CELLS if c.spec.get("persist")], ids=_why
)
def test_persistent_scores_are_the_split_kernel_bits(cell: Cell) -> None:
    args = _score_args(cell.spec, _generator(cell), integers=False)
    logits = args[8]
    split = logits.clone()
    bindings = _bindings(cell.spec)
    index_scores_fp8(*args[:8], split, *args[9:], **{**bindings, "persist": False})
    index_scores_fp8(*args, **bindings)
    assert torch.equal(_bits(logits), _bits(split))
    again = torch.full_like(logits, SENTINEL)
    index_scores_fp8(*args[:8], again, *args[9:], **bindings)
    assert torch.equal(_bits(again), _bits(logits))


#: Rows of a decode row tile: the `block_m` of a decode pass and the most rows of a request tile.
DECODE_ROWS = 16
#: Keys a row keeps in the request-tile test. A row of at most this many keys keeps its prefix.
TOPK = 64
#: Histories of the request-tile cells. They include short ones and ones at the edges of pages,
#: of 64- and 128-key tiles and of 1024-key chunks.
EDGES = (0, 1, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 4095, 4096)


def _verify_step(rows: int, past: tuple[int, ...], **spec: object) -> dict:
    """A pure decode step in which each request brings `rows` verify rows after `past` tokens."""
    return dict(spec, rows=(rows,) * len(past), past=past)


#: Pure decode steps of MTP verify rows. The test scores each with one row per tile and with the
#: request tiles of `IndexState.decode_plan`, at the splits that the plan gives each layout. The
#: rows of a request in `idle` have length zero.
REQUEST_TILE_CELLS = (
    Cell(
        why="seven verify rows per request at page, tile and chunk edges, split kernel",
        spec=_verify_step(7, (*EDGES, 700), tpb=32, idle=(len(EDGES),)),
    ),
    Cell(
        why="five verify rows per request at page, tile and chunk edges, persistent kernel",
        spec=_verify_step(5, (*EDGES, 700), tpb=32, idle=(len(EDGES),), persist=True),
    ),
    Cell(
        why="five verify rows per request in 16-token pages keep the 64-key split kernel",
        spec=_verify_step(5, EDGES, tpb=16, persist=True),
    ),
    Cell(
        why="seven verify rows per request in 64-token pages keep the 64-key split kernel",
        spec=_verify_step(7, EDGES, tpb=64, persist=True),
    ),
    # With 132 SMs, the persistent kernel runs 4 * 132 = 528 programs. It keeps chunks of 8 key
    # tiles while tiles * ceil(key_tiles / 8) >= 528. The longest row has 20005 keys, so
    # key_tiles = ceil(20005 / 128) = 157. The 150 row tiles give 150 * 20 = 3000, and the 30
    # request tiles give 30 * 20 = 600. The request tiles need at least 137 key tiles, which is
    # 17409 keys, and fewer on a GPU with fewer SMs. The row tiles take MAX_TILES = 256, and the
    # request tiles take MAX_TILES = 32.
    Cell(
        why="30 requests: 150 row tiles take 256 MAX_TILES, both layouts keep 8-tile chunks",
        spec=_verify_step(5, (20000, *EDGES, *EDGES[:12]), tpb=32, persist=True),
    ),
    Cell(
        why="60 requests: 300 row tiles keep the split kernel, 60 request tiles persist",
        spec=_verify_step(5, (*(EDGES * 3), *EDGES[:9]), tpb=32, persist=True),
    ),
    Cell(
        why="sixteen verify rows fill a row tile, E4M3 query",
        spec=_verify_step(
            16, (0, 31, 112, 113, 1008, 1009, 4080, 4081), tpb=32, q_fp8=True, persist=True
        ),
    ),
    # The decode plan cuts a request of more than 16 rows into tiles of 16 rows and the rest:
    # the 8 requests give 160 row tiles and 16 request tiles, and both layouts persist.
    Cell(
        why="twenty verify rows take a 16-row tile and a 4-row tile, persistent kernel",
        spec=_verify_step(20, (0, 31, 112, 113, 1008, 1009, 4080, 4081), tpb=32, persist=True),
    ),
)


def _decode_step(spec: dict, gen: torch.Generator) -> tuple[torch.Tensor, ...]:
    """The query, pages, K offsets, rows and lengths of a cell, with normal keys and queries."""
    requests, positions, offsets, wide = _step(spec, gen)
    page = _pages(wide, spec["tpb"])
    keys = torch.randn(fp8_page_keys(page).shape, generator=gen, device=DEV)
    fp8_page_keys(page).copy_(keys.to(torch.float8_e4m3fn))
    scales = torch.rand(fp8_page_scales(page).shape, generator=gen, device=DEV)
    fp8_page_scales(page).copy_(0.01 + scales)
    q = torch.randn(requests.numel(), DIM, generator=gen, device=DEV).to(DTYPE)
    return q, page, offsets[:, 0], requests, _lengths(spec, requests, positions)


@requires_sm90
@pytest.mark.parametrize("cell", REQUEST_TILE_CELLS, ids=_why)
def test_request_tiles_are_the_row_tile_bits(cell: Cell) -> None:
    spec = cell.spec
    q, page, k_offsets, requests, lengths = _decode_step(spec, _generator(cell))
    rows, width = requests.numel(), int(lengths.max())
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    scores, selections = [], []
    with validating(index_scores_fp8, index_topk_rows):
        # One row per tile, then the request tiles: runs of at most 16 rows of one request.
        for rows_per_tile in (1, DECODE_ROWS):
            tile_row0, tile_rows = _row_tiles(spec["rows"], rows_per_tile)
            splits = min(-(-32 * sms // tile_row0.numel()), -(-width // 64))
            logits = torch.full((rows, -(-width // 4) * 4), SENTINEL, device=DEV)[:, :width]
            index_scores_fp8(
                q,
                page,
                k_offsets,
                SLOT_SCALE,
                requests,
                lengths,
                tile_row0,
                tile_rows,
                logits,
                splits,
                DECODE_ROWS,
                **_bindings(spec),
            )
            indices = torch.full((rows, TOPK), -1, dtype=torch.int32, device=DEV)
            index_topk_rows(logits, lengths, indices)
            scores.append(logits)
            selections.append(indices)
    by_row, by_request = scores
    # Every bit, so that -0.0 differs from +0.0, and the pre-fill at and past each length.
    assert torch.equal(_bits(by_request), _bits(by_row))
    scored = torch.arange(width, device=DEV) < lengths[:, None]
    assert bool((by_row[scored] != SENTINEL).all()) and bool((by_row[~scored] == SENTINEL).all())
    # Rows longer than TOPK select their keys, and shorter rows keep their whole prefix.
    assert bool((lengths > TOPK).any()) and bool(((lengths > 0) & (lengths <= TOPK)).any())
    assert torch.equal(selections[1], selections[0])


@pytest.mark.cpu_only
def test_index_fp8_entries_reject_rows_and_tiles_they_would_misread() -> None:
    """Each rejected call would make a kernel compute wrong scores or pages without an error.
    The kernels read the stored bits of every tensor, so a lazily negated view gives them other
    values. They read the row and tile vectors by index, and a score tile program reads the
    request of its first row and the length of its last row: a strided view lets them read the
    hidden entries, an empty tile reads before the lengths, a tile that mixes requests or
    decreases in length reads the wrong keys or too few, a row whose page is unallocated or past
    the page table reads no keys, and a row longer than the scores writes past them. A page of
    2**24 tokens overflows the 32-bit token offset. Overlapping pages and rows race. A written
    NaN key quantizes otherwise than the reference. Read keys and scales that are not finite,
    negative scales and large queries give scores that are not finite. The kernels read every
    tensor on the device of the launch."""
    tpb, dev = 16, "cpu"
    page = torch.zeros(4, tpb, 1, DIM + FP8_PAGE_SCALE_BYTES, dtype=torch.uint8, device=dev)
    # Two requests of two pages each, in slots 0 to 3.
    offsets = torch.tensor([[0, 2], [4, 6]], dtype=torch.int32, device=dev)
    vector = {"device": dev, "dtype": torch.int32}
    requests = torch.tensor([0, 0, 1], **vector)
    positions = torch.tensor([3, 4, 20], **vector)
    keys = torch.zeros(3, DIM, dtype=DTYPE, device=dev)
    index_key_store_fp8.is_valid(keys, page, offsets, SLOT_SCALE, requests, positions)
    with pytest.raises(AssertionError, match="no negated or conjugated view"):
        index_key_store_fp8.is_valid(
            keys, page, offsets, SLOT_SCALE, torch._neg_view(requests), positions
        )
    strided = torch.tensor([0, 7, 0, 7, 1], **vector)[::2]
    assert torch.equal(strided, requests)
    with pytest.raises(AssertionError, match="packed vectors"):
        index_key_store_fp8.is_valid(keys, page, offsets, SLOT_SCALE, strided, positions)
    # Rows are written independently: two that write one token of one page race, whether they
    # name one position or the block tables of two requests name one slot.
    same = torch.tensor([3, 3, 20], **vector)
    with pytest.raises(AssertionError, match="one token of one page"):
        index_key_store_fp8.is_valid(keys, page, offsets, SLOT_SCALE, requests, same)
    shared = torch.tensor([[0, 2], [4, 0]], **vector)
    with pytest.raises(AssertionError, match="one token of one page"):
        index_key_store_fp8.is_valid(keys, page, shared, SLOT_SCALE, requests, positions)
    # A row the kernel skips, here one without a request, may name the target of another row.
    skipped = torch.tensor([0, -1, 1], **vector)
    index_key_store_fp8.is_valid(keys, page, offsets, SLOT_SCALE, skipped, same)
    with pytest.raises(AssertionError, match="pages do not overlap"):
        index_key_store_fp8.is_valid(
            keys, page[:1].expand(4, -1, -1, -1), offsets, SLOT_SCALE, requests, positions
        )
    # The kernels read every tensor on the device of the launch; a meta table stands for one on
    # another device.
    meta_offsets = offsets.to("meta")
    with pytest.raises(AssertionError, match="on one device"):
        index_key_store_fp8.is_valid(keys, page, meta_offsets, SLOT_SCALE, requests, positions)
    # Keys read from the bytes of the pages the op writes.
    over = page.flatten()[: keys.numel() * 2].view(DTYPE).view(keys.shape)
    with pytest.raises(AssertionError, match="share no byte with an input"):
        index_key_store_fp8.is_valid(over, page, offsets, SLOT_SCALE, requests, positions)
    # Keys imported from the bytes of the pages: two DLPack imports, two storages, one memory.
    pool = torch.zeros(page.numel() + keys.numel() * 2, dtype=torch.uint8, device=dev)
    rebased = torch.from_dlpack(pool[: page.numel()]).view(page.shape)
    inside = torch.from_dlpack(pool[page.numel() - 64 :][: keys.numel() * 2])
    assert rebased.untyped_storage().data_ptr() != inside.untyped_storage().data_ptr()
    with pytest.raises(AssertionError, match="share no byte with an input"):
        index_key_store_fp8.is_valid(
            inside.view(DTYPE).view(keys.shape), rebased, offsets, SLOT_SCALE, requests, positions
        )
    # A written key is finite; a key the kernel skips may hold anything.
    nan = keys.clone()
    nan[1, 0] = float("nan")
    with pytest.raises(AssertionError, match="finite"):
        index_key_store_fp8.is_valid(nan, page, offsets, SLOT_SCALE, requests, positions)
    index_key_store_fp8.is_valid(nan, page, offsets, SLOT_SCALE, skipped, positions)
    # A page of 2**24 tokens puts a token at 2**24 * 144 bytes, past the 32-bit offset. The
    # bound reads the shape only, so a meta page stands for one.
    huge = torch.empty(1, 2**24, 1, DIM + FP8_PAGE_SCALE_BYTES, dtype=torch.uint8, device="meta")
    with pytest.raises(AssertionError, match="the pages 16 to 64"):
        index_key_store_fp8.is_valid(keys, huge, offsets, SLOT_SCALE, requests, positions)

    q = torch.zeros(3, DIM, dtype=DTYPE, device=dev)
    logits = torch.zeros(3, 64, device=dev)

    def check(
        lengths=(4, 5, 21),
        first=(0, 2),
        count=(2, 1),
        k=offsets,
        out=logits,
        rows=requests,
        pages=page,
        query=q,
    ):
        lengths = lengths if torch.is_tensor(lengths) else torch.tensor(lengths, **vector)
        tiles = (torch.tensor(first, **vector), torch.tensor(count, **vector))
        index_scores_fp8.is_valid(query, pages, k, SLOT_SCALE, rows, lengths, *tiles, out)

    check()
    with pytest.raises(AssertionError, match="no negated or conjugated view"):
        check(lengths=torch._neg_view(torch.tensor([-4, -5, -21], **vector)))
    with pytest.raises(AssertionError, match="packed int32"):
        check(lengths=torch.tensor([4, 4096, 5, 4096, 21], **vector)[::2])
    with pytest.raises(AssertionError, match="1 to block_m"):
        check(first=(0, 2, 3), count=(2, 1, 0))
    with pytest.raises(AssertionError, match="1 to block_m"):
        check(first=(0, 2), count=(2, 2))
    with pytest.raises(AssertionError, match="one request"):
        check(first=(0,), count=(3,))
    with pytest.raises(AssertionError, match="increasing length"):
        check(lengths=(5, 4, 21))
    with pytest.raises(AssertionError, match="every row once"):
        check(first=(0,), count=(2,))
    # Rows the tiles do not cover would keep their old scores; a step of no rows writes none.
    with pytest.raises(AssertionError, match="every row once"):
        check(first=(), count=())
    nothing = torch.zeros(0, **vector)
    check(lengths=nothing, first=(), count=(), out=logits[:0], rows=nothing, query=q[:0])
    with pytest.raises(AssertionError, match="allocated"):
        check(k=torch.tensor([[0, 2], [4, -1]], **vector))
    with pytest.raises(AssertionError, match="page table"):
        check(lengths=(4, 5, 40))
    with pytest.raises(AssertionError, match="every key of every row"):
        check(lengths=(4, 5, 65))
    # A padding row of length 0 scores nothing and needs no page; a negative length is wrong.
    check(lengths=(0, 5, 21))
    with pytest.raises(AssertionError, match="at least 0"):
        check(lengths=(-8, 5, 21))
    # Rows expanded from one row of storage would race on it.
    with pytest.raises(AssertionError, match="row of their own"):
        check(out=torch.zeros(1, 64, device=dev).expand(3, 64))
    # Scores written over the query would change the scores still to come.
    with pytest.raises(AssertionError, match="share no byte with an input"):
        check(out=q.view(torch.float32))
    with pytest.raises(AssertionError, match="the pages 16 to 64 tokens"):
        check(pages=huge)
    # The keys a row reads are finite E4M3 values with finite, nonnegative scales; a NaN in a
    # page token no row reads does not count. Request 0 reads tokens 0 to 4 of slot 0.
    unread, nan_key = page.clone(), page.clone()
    fp8_page_keys(unread).view(torch.uint8)[0, 10, 0] = 0x7F
    check(pages=unread)
    fp8_page_keys(nan_key).view(torch.uint8)[0, 3, 0] = 0x7F
    with pytest.raises(AssertionError, match="finite E4M3 value"):
        check(pages=nan_key)
    # The bound below takes the largest scale that a row reads, and a negative scale escapes
    # it: a scale of -2**125 sends the score of a key of 448 to -inf.
    keyed = page.clone()
    fp8_page_keys(keyed)[0, 3, 0] = 448.0
    unit = q.clone()
    unit[0, 0] = 1.0
    check(pages=keyed, query=unit)
    for wrong in (-(2.0**125), float("nan"), float("inf")):
        scaled = keyed.clone()
        fp8_page_scales(scaled)[0, 3, 0] = wrong
        with pytest.raises(AssertionError, match="finite and nonnegative"):
            check(pages=scaled, query=unit)
    # A BF16 query's dot sums its products with the E4M3 keys before the key scale: with keys
    # of 448 at a scale of 1/448, a query of 2**118 overflows the dot, and one of 2**100 does
    # not.
    full = page.clone()
    keys_448 = torch.full(fp8_page_keys(full).shape, 448.0, device=dev)
    fp8_page_keys(full).copy_(keys_448.to(torch.float8_e4m3fn))
    fp8_page_scales(full).fill_(1 / 448)
    big = torch.zeros(3, DIM, dtype=DTYPE, device=dev)
    big[0, 0] = 2.0**100
    check(query=big, pages=full)
    big[0, 0] = 2.0**118
    with pytest.raises(AssertionError, match="finite in FP32"):
        check(query=big, pages=full)
    with pytest.raises(AssertionError, match="on one device"):
        check(k=meta_offsets)
