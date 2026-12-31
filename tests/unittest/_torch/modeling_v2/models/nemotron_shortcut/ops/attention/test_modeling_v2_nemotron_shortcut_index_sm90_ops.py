# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of index_scores_sm90, the Hopper index scorer whose key tiles can span pages.

A cell's `rows[b]` is the number of rows request `b` brings to the step and `past[b]` the
tokens it holds before the step: its rows sit at positions `past[b] + i` and each sees
`position + 1` keys. A `past` of -1 is a request with no tokens whose one row sees no keys, as a
padded decode row does. The paged state is real: int32 block offsets `[requests, 2, pages]`
over shuffled slots, -1 past each request's pages, and an index-key cache that is a view of a
wider page.

Each cell runs on two draws. Small-integer keys and queries make every score an integer that
FP32 holds exactly in any summation order, so the op is compared bitwise with its reference and
with `index_scores`. Normal keys and queries then bound the summation order against a float64
product. The batch test holds the FORCE_DETERMINISTIC=1 contract: a row of a 16-row pass gets
the same bits whatever rows share its step. A CPU test checks that the op rejects row and tile
vectors that its kernels would misread.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_scores import (
    index_scores,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_scores_sm90 import (
    index_scores_sm90,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="index_scores_sm90 is certified on SM90",
)

DEV = "cuda"
#: Width of an index key at the cells that do not name one.
DIM = 128
#: A page's K offset is its slot times this; its V offset is one more.
SLOT_SCALE = 2
#: Pre-fill of the scores, above every reachable integer score.
SENTINEL = 12345.0


def _why(cell: Cell) -> str:
    return cell.why


def _block_offsets(tokens: list[int], tpb: int, gen: torch.Generator) -> tuple[torch.Tensor, int]:
    """Block offsets of requests holding `tokens[b]` tokens, and the slots they index."""
    pages = [-(-n // tpb) for n in tokens]
    slots = sum(pages) + 3
    slot_of = torch.randperm(slots, generator=gen, device=DEV).to(torch.int32)
    offsets = torch.full((len(tokens), 2, max(max(pages), 1)), -1, dtype=torch.int32, device=DEV)
    first = 0
    for b, count in enumerate(pages):
        offsets[b, 0, :count] = slot_of[first : first + count] * SLOT_SCALE
        offsets[b, 1, :count] = offsets[b, 0, :count] + 1
        first += count
    return offsets, slots


def _step(
    rows: tuple[int, ...], past: tuple[int, ...], tpb: int, dim: int, gen: torch.Generator
) -> tuple[torch.Tensor, ...]:
    """Each row's request and length, the block offsets, and the wider pages with their view."""
    requests = torch.cat(
        [torch.full((n,), b, dtype=torch.int32, device=DEV) for b, n in enumerate(rows)]
    )
    lengths = torch.cat(
        [torch.arange(p + 1, p + 1 + n, dtype=torch.int32, device=DEV) for p, n in zip(past, rows)]
    )
    offsets, slots = _block_offsets([p + n for p, n in zip(past, rows)], tpb, gen)
    page = torch.empty(slots, tpb * dim + 24, dtype=torch.bfloat16, device=DEV)
    cache = page[:, : tpb * dim].view(slots, tpb, 1, dim)
    assert cache.stride() == (page.stride(0), dim, dim, 1)
    return requests, lengths, offsets, page, cache


def _row_tiles(rows: tuple[int, ...], block_m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """First row and row count of every run of at most `block_m` rows of one request."""
    tiles = []
    first = 0
    for n in rows:
        tiles += [(first + i, min(block_m, n - i)) for i in range(0, n, block_m)]
        first += n
    grid = torch.tensor(tiles, dtype=torch.int32, device=DEV).T.contiguous()
    return grid[0], grid[1]


def _bits(t: torch.Tensor) -> torch.Tensor:
    """The bits of FP32 scores, as integers: signed zeros differ."""
    return t.view(torch.int32)


def _score_buffer(rows: int, width: int) -> torch.Tensor:
    """Pre-filled FP32 scores `[rows, width]` at a row stride that is a multiple of four."""
    return torch.full((rows, -(-width // 4) * 4), SENTINEL, device=DEV)[:, :width]


def _draw(kind: str, shape: tuple[int, ...], gen: torch.Generator) -> torch.Tensor:
    if kind == "integers":
        return torch.randint(-3, 4, shape, generator=gen, device=DEV).to(torch.bfloat16)
    return torch.randn(shape, generator=gen, device=DEV).to(torch.bfloat16)


def _exact(q, cache, k_offsets, requests, lengths) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Each row's float64 scores, and the sum of the magnitudes of its products."""
    tpb = cache.shape[1]
    out = []
    for r, (b, n) in enumerate(zip(requests.tolist(), lengths.tolist())):
        pos = torch.arange(n, device=DEV)
        keys = cache[k_offsets[b, pos // tpb].long() // SLOT_SCALE, pos % tpb, 0].double()
        query = q[r].double()
        out.append((keys @ query, keys.abs() @ query.abs()))
    return out


@requires_sm90
@pytest.mark.parametrize("cell", index_scores_sm90.CELLS, ids=_why)
def test_index_scores_sm90_cells(cell: Cell, certifying) -> None:  # noqa: F811
    certifying(index_scores_sm90)
    spec = cell.spec
    dim = spec.get("dim", DIM)
    block_m = spec.get("block_m", 16)
    gen = torch.Generator(device=DEV).manual_seed(cell.seed_base())
    requests, lengths, offsets, page, cache = _step(
        spec["rows"], spec["past"], spec["tpb"], dim, gen
    )
    rows = requests.numel()
    width = max(1, int(lengths.max()))
    tiles = _row_tiles(spec["rows"], block_m)
    for kind in ("integers", "normal"):
        page.copy_(_draw(kind, tuple(page.shape), gen))
        q = _draw(kind, (rows, dim), gen)
        logits = _score_buffer(rows, width)
        tail = (spec["splits"], block_m)
        head = (q, cache, offsets[:, 0], SLOT_SCALE, requests, lengths, *tiles)
        # The oracle comes before either implementation, so a call that wrote into its inputs
        # could not move it. The reference keeps the pre-fill at and past each row's length, as
        # the op must.
        if kind == "integers":
            expected = index_scores_sm90.reference(*head, _score_buffer(rows, width), *tail)
        else:
            exacts = _exact(q, cache, offsets[:, 0], requests, lengths)
        baseline = index_scores(*head, _score_buffer(rows, width), *tail)
        assert index_scores_sm90(*head, logits, *tail) is logits
        if kind == "integers":
            assert torch.equal(_bits(logits), _bits(expected))
            assert torch.equal(_bits(logits), _bits(baseline))
            continue
        # A score sums D products in FP32. Each product and each of the D / 16 accumulator
        # updates of an MMA loses at most 2^-23 of the running magnitude, which never exceeds
        # the sum of the magnitudes, so 2 * D * 2^-23 of that sum bounds the error. A product
        # below FP32's normal range rounds to a multiple of the smallest subnormal, 2^-149, so
        # each product adds 2^-149 to the bound.
        for r, (exact, magnitude) in enumerate(exacts):
            n = exact.numel()
            band = 2 * dim * 2.0**-23 * magnitude + dim * 2.0**-149
            assert ((logits[r, :n].double() - exact).abs() <= band).all(), r
            assert ((baseline[r, :n].double() - exact).abs() <= band).all(), r
            assert (logits[r, n:] == SENTINEL).all(), r


@requires_sm90
@pytest.mark.parametrize("tpb", (16, 32, 64, 128))
def test_index_scores_sm90_rows_ignore_their_batch(tpb: int) -> None:
    """A row of a 16-row pass (decode, and every pass under FORCE_DETERMINISTIC=1) gets the same
    bits alone, among other decode rows, as the last or a middle row of a prefill tile, at any
    `splits`, and on a second run."""
    gen = torch.Generator(device=DEV).manual_seed(tpb)
    # Request 1 holds the probed position; the others share its steps.
    tokens = [700, 2131, 1, 4096]
    position = 2120
    requests_all = torch.arange(4, dtype=torch.int32, device=DEV)
    offsets, slots = _block_offsets(tokens, tpb, gen)
    page = torch.randn(slots, tpb * DIM + 24, generator=gen, device=DEV).to(torch.bfloat16)
    cache = page[:, : tpb * DIM].view(slots, tpb, 1, DIM)
    probe = torch.randn(DIM, generator=gen, device=DEV).to(torch.bfloat16)
    width = max(tokens)

    def scores(requests: list[int], lengths: list[int], at: int, tiles: list, splits: int):
        """The probe's scores when it is row `at` of a pass of these rows and row tiles."""
        q = torch.randn(len(requests), DIM, generator=gen, device=DEV).to(torch.bfloat16)
        q[at] = probe
        tile_row0, tile_rows = torch.tensor(tiles, dtype=torch.int32, device=DEV).T.contiguous()
        logits = _score_buffer(len(requests), width)
        index_scores_sm90(
            q,
            cache,
            offsets[:, 0],
            SLOT_SCALE,
            torch.tensor(requests, dtype=torch.int32, device=DEV),
            torch.tensor(lengths, dtype=torch.int32, device=DEV),
            tile_row0,
            tile_rows,
            logits,
            splits,
            16,
        )
        return logits[at, : position + 1].clone()

    decode = [n - 1 for n in tokens]
    alone = scores([1], [position + 1], 0, [(0, 1)], 1)
    runs = {
        "again": scores([1], [position + 1], 0, [(0, 1)], 1),
        "decode batch": scores(
            requests_all.tolist(),
            [n + 1 if b != 1 else position + 1 for b, n in enumerate(decode)],
            1,
            [(b, 1) for b in range(4)],
            7,
        ),
        # A 20-row chunk of request 1 ending at the probe, after a decode row of request 0:
        # the probe is the last row of its 4-row tile.
        "last row of a tile": scores(
            [0] + [1] * 20,
            [tokens[0]] + list(range(position - 18, position + 2)),
            20,
            [(0, 1), (1, 16), (17, 4)],
            3,
        ),
        # A 30-row chunk around the probe: its tile reaches ten keys past it.
        "middle row of a tile": scores(
            [1] * 30,
            list(range(position - 19, position + 11)),
            20,
            [(0, 16), (16, 14)],
            5,
        ),
    }
    for name, run in runs.items():
        assert torch.equal(_bits(run), _bits(alone)), name


@pytest.mark.cpu_only
def test_index_scores_sm90_rejects_rows_and_tiles_it_would_misread() -> None:
    """Each rejected call would make a kernel compute wrong scores or fault.
    The kernels read the stored bits of every tensor, so a lazily negated view gives them other
    values. A tile program reads the request of its first row and the length of its last row,
    by index: a strided view lets it read the hidden entries, a tile that mixes requests or
    decreases in length reads the wrong keys or too few, a row whose page is unallocated or past
    the page table reads no keys, and a row longer than the scores writes past them. Pages of
    another size than the deployment's are outside the domain, token rows 2**27 elements apart
    overflow the 32-bit token offset of `index_scores`, and queries and keys out of range give
    infinite scores. A NaN key that a row reads gives NaN scores. The kernels read every
    tensor on the device of the launch."""
    tpb, dev = 16, "cpu"
    cache = torch.zeros(4, tpb, 1, DIM, dtype=torch.bfloat16, device=dev)
    # Two requests of two pages each, in slots 0 to 3.
    offsets = torch.tensor([[0, 2], [4, 6]], dtype=torch.int32, device=dev)
    q = torch.zeros(3, DIM, dtype=torch.bfloat16, device=dev)
    logits = torch.zeros(3, 64, device=dev)

    def check(
        requests=(0, 0, 1),
        lengths=(4, 5, 21),
        first=(0, 2),
        count=(2, 1),
        k=offsets,
        out=logits,
        keys=cache,
        query=q,
        block_m=16,
    ):
        vector = {"device": dev, "dtype": torch.int32}
        requests = requests if torch.is_tensor(requests) else torch.tensor(requests, **vector)
        lengths = lengths if torch.is_tensor(lengths) else torch.tensor(lengths, **vector)
        tiles = (torch.tensor(first, **vector), torch.tensor(count, **vector))
        index_scores_sm90.is_valid(
            query, keys, k, SLOT_SCALE, requests, lengths, *tiles, out, 1, block_m
        )

    check()
    stored = torch.tensor([0, 0, -1], dtype=torch.int32, device=dev)
    with pytest.raises(AssertionError, match="no negated or conjugated view"):
        check(requests=torch._neg_view(stored))
    strided = torch.tensor([4, 4096, 5, 4096, 21], dtype=torch.int32, device=dev)[::2]
    assert strided.tolist() == [4, 5, 21]
    with pytest.raises(AssertionError, match="packed int32"):
        check(lengths=strided)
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
    nothing = torch.zeros(0, dtype=torch.int32, device=dev)
    check(requests=nothing, lengths=nothing, first=(), count=(), out=logits[:0], query=q[:0])
    with pytest.raises(AssertionError, match="allocated"):
        check(k=torch.tensor([[0, 2], [4, -1]], dtype=torch.int32, device=dev))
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
    # The op takes the deployment's page sizes only.
    with pytest.raises(AssertionError, match="pages 16 to 128 tokens"):
        check(keys=torch.zeros(4, 8, 1, DIM, dtype=torch.bfloat16, device=dev))
    # Token rows 2**27 elements apart would overflow the 32-bit token offsets of index_scores,
    # which 32-row tiles run: the op takes dense key rows only. The check reads strides only.
    meta = dict(dtype=torch.bfloat16, device="meta")
    wide = torch.empty_strided((4, 32, 1, DIM), (32 * 2**27, 2**27, DIM, 1), **meta)
    with pytest.raises(AssertionError, match="dense key rows"):
        check(keys=wide)
    # A score is finite in FP32 when D times the largest query and read key stays below 2**127.
    # Request 0 reads tokens 0 to 4 of slot 0; token 10 of that slot is never read.
    big = torch.zeros(3, DIM, dtype=torch.bfloat16, device=dev)
    big[0, 0] = 2.0**30
    unread = cache.clone()
    unread[0, 10, 0, 0] = 2.0**100
    check(query=big, keys=unread)
    read = cache.clone()
    read[0, 3, 0, 0] = 2.0**100
    with pytest.raises(AssertionError, match="finite in FP32"):
        check(query=big, keys=read)
    # A NaN key that a row reads gives NaN scores; one that no row reads changes nothing.
    unread[0, 10, 0, 0] = float("nan")
    check(keys=unread)
    read[0, 3, 0, 0] = float("nan")
    with pytest.raises(AssertionError, match="every key that a row reads is finite"):
        check(keys=read)
    # The kernels read every tensor on the device of the launch; a meta table stands for one on
    # another device.
    with pytest.raises(AssertionError, match="on one device"):
        check(k=offsets.to("meta"))
