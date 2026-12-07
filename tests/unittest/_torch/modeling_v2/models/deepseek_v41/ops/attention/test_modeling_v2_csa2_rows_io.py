# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the csa2_rows_io entries (row addressing, gather and masked scatter over paged pools) and the
csa2_pack_rows / csa2_unpack_rows entries (the three byte-row formats of the CSA2 pools).

Row I/O is integer index arithmetic and byte / fp32 copies, so every cell gates the op against its
loop-over-elements reference bit for bit. Packing is deterministic byte logic, so each cell gates the op against its
brute-force reference bit for bit (no band): the reference finds the nearest e2m1 code by distance to the code table
and takes the scales from float64 `ceil(log2(.))` corrected by exact comparisons (the bare `log2` of a float64 CUDA
tensor is a hair off at exact powers of two), where the op uses `frexp` and a threshold ladder.
"""

import math

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E501
    _E2M1,
    csa2_pack_rows,
    csa2_unpack_rows,
    row_bytes,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rows_io import (  # noqa: E501
    csa2_gather_rows,
    csa2_gather_rows_footer,
    csa2_row_addr,
    csa2_scatter_rows,
    csa2_scatter_rows_footer,
)


def _ids(c):
    return [x.why[:44] for x in c]


def _pool(spec, gen):
    shape = (spec["pages"], spec["rows"], spec["w"])
    if spec["dtype"] == torch.uint8:
        return torch.randint(0, 256, shape, generator=gen, device=DEV, dtype=torch.uint8)
    return torch.randn(shape, generator=gen, device=DEV, dtype=spec["dtype"])


@pytest.mark.parametrize("cell", csa2_row_addr.CELLS, ids=_ids(csa2_row_addr.CELLS))
def test_row_addr_cells(cell, certifying):  # noqa: F811
    certifying(csa2_row_addr)
    s, gen = cell.spec, gen_for(cell)
    req, blocks, rpp, n = s["requests"], s["blocks"], s["rows_per_page"], s["n"]
    table = torch.randperm(req * blocks + 4, generator=gen, device=DEV)[: req * blocks].view(
        req, blocks
    )
    table = table.int()
    table = torch.where(torch.rand(req, blocks, generator=gen, device=DEV) < 0.2, -1, table).int()
    rid = torch.randint(0, req, (n,), generator=gen, device=DEV)
    row = torch.randint(-3, blocks * rpp + 2 * rpp, (n,), generator=gen, device=DEV)
    # A small cell (the 8-row decode batch) may draw no invalid or no valid row, so both outcomes
    # are pinned rather than left to the draw: row 0 is negative (invalid), row 1 sits in block 0
    # of its request, which is mapped to a page (valid).
    row[0] = -1
    table[rid[1], 0] = req * blocks + 3
    row[1] = rpp // 2
    got = csa2_row_addr(table, rid, row, rpp)
    assert torch.equal(got, csa2_row_addr.reference(table, rid, row, rpp))
    assert (got == -1).any() and (got >= 0).any(), "the cell must exercise both outcomes"


@pytest.mark.parametrize("cell", csa2_gather_rows.CELLS, ids=_ids(csa2_gather_rows.CELLS))
def test_gather_cells(cell, certifying):  # noqa: F811
    certifying(csa2_gather_rows)
    s, gen = cell.spec, gen_for(cell)
    pool = _pool(s, gen)
    n = s["n"] if isinstance(s["n"], tuple) else (s["n"],)
    addr = torch.randint(-1, s["pages"] * s["rows"], n, generator=gen, device=DEV)
    got = csa2_gather_rows(pool, addr)
    assert got.shape == (*n, s["w"])
    assert torch.equal(got, csa2_gather_rows.reference(pool, addr))
    assert not got[addr < 0].any(), "-1 addresses give zero rows"


@pytest.mark.parametrize("cell", csa2_scatter_rows.CELLS, ids=_ids(csa2_scatter_rows.CELLS))
def test_scatter_cells(cell, certifying):  # noqa: F811
    certifying(csa2_scatter_rows)
    s, gen = cell.spec, gen_for(cell)
    pool = _pool(s, gen)
    n = s["n"]
    addr = torch.randperm(s["pages"] * s["rows"], generator=gen, device=DEV)[:n]
    if s["masked"] != "first":
        addr = torch.where(torch.rand(n, generator=gen, device=DEV) < 0.1, -1, addr)
    rows = _pool(dict(s, pages=1, rows=n), gen)[0]
    if s["masked"] == "first":
        keep = torch.ones(n, dtype=torch.bool, device=DEV)
        keep[0] = False
    else:
        keep = torch.rand(n, generator=gen, device=DEV) >= s["masked"]
    ref_pool = pool.clone()
    out = csa2_scatter_rows(pool, addr, rows, keep)
    assert out is pool, "the scatter writes in place and returns the pool"
    csa2_scatter_rows.reference(ref_pool, addr, rows, keep)
    assert torch.equal(pool, ref_pool)


def _footer_addrs(spec, gen):
    a = spec["addrs"]
    if a == "random":
        return torch.randint(-1, spec["pages"] * 64, (spec["n"],), generator=gen, device=DEV)
    if a == "consecutive":
        return torch.arange(spec["n"], device=DEV)
    return torch.tensor(a, device=DEV)


@pytest.mark.parametrize(
    "cell", csa2_gather_rows_footer.CELLS, ids=_ids(csa2_gather_rows_footer.CELLS)
)
def test_gather_footer_cells(cell, certifying):  # noqa: F811
    certifying(csa2_gather_rows_footer)
    s, gen = cell.spec, gen_for(cell)
    pool = torch.randint(0, 256, (s["pages"], 64, 68), generator=gen, device=DEV, dtype=torch.uint8)
    addr = _footer_addrs(s, gen)
    got = csa2_gather_rows_footer(pool, addr)
    assert torch.equal(got, csa2_gather_rows_footer.reference(pool, addr))
    assert not got[addr < 0].any()


@pytest.mark.parametrize(
    "cell", csa2_scatter_rows_footer.CELLS, ids=_ids(csa2_scatter_rows_footer.CELLS)
)
def test_scatter_footer_cells(cell, certifying):  # noqa: F811
    certifying(csa2_scatter_rows_footer)
    s, gen = cell.spec, gen_for(cell)
    pool = torch.randint(0, 256, (s["pages"], 64, 68), generator=gen, device=DEV, dtype=torch.uint8)
    addr = _footer_addrs(s, gen)
    n = addr.shape[0]
    rows = torch.randint(0, 256, (n, 68), generator=gen, device=DEV, dtype=torch.uint8)
    keep = torch.ones(n, dtype=torch.bool, device=DEV)
    if s["keep"] == "middle_skipped":
        keep[1] = False
    elif s["keep"] == "first_skipped":
        keep[0] = False
    orig, ref_pool = pool.clone(), pool.clone()
    csa2_scatter_rows_footer(pool, addr, rows, keep)
    csa2_scatter_rows_footer.reference(ref_pool, addr, rows, keep)
    assert torch.equal(pool, ref_pool)
    if (
        s["keep"] == "middle_skipped"
    ):  # the skipped entry's row (data bytes and footer scales) keeps its old bytes
        assert torch.equal(pool.view(-1)[64:128], orig.view(-1)[64:128])
        assert torch.equal(pool.view(-1)[4096 + 4 : 4096 + 8], orig.view(-1)[4096 + 4 : 4096 + 8])


def test_scatter_rejections():
    pool = torch.zeros(2, 4, 3, device=DEV)
    rows = torch.ones(2, 3, device=DEV)
    ok = torch.tensor([True, True], device=DEV)
    addr = torch.tensor([0, 1], device=DEV)
    csa2_scatter_rows.is_valid(pool, addr, rows, ok)  # the accepted case
    # nothing kept is a no-op, accepted (both scatters write nothing then; see test_fully_masked_scatter_is_a_no_op)
    csa2_scatter_rows.is_valid(pool, torch.tensor([-1, -1], device=DEV), rows, ok)
    csa2_scatter_rows.is_valid(pool, addr, rows, ~ok)
    with pytest.raises(AssertionError, match="silently convert"):
        csa2_scatter_rows.is_valid(pool, addr, rows.to(torch.bfloat16), ok)
    with pytest.raises(AssertionError, match="winner is undefined"):
        csa2_scatter_rows.is_valid(
            pool, torch.tensor([1, 1], device=DEV), torch.stack([rows[0], 2 * rows[1]]), ok
        )


@pytest.mark.parametrize(
    "addr, keep",
    [([3], [False]), ([-1], [True]), ([-1, 70, 70], [True, False, False])],
    ids=["skipped-row", "unmapped-row", "unmapped-and-skipped"],
)
def test_fully_masked_scatter_is_a_no_op(addr, keep):
    """No kept entry with a valid address: neither scatter writes a byte (the footer scatter used to redirect
    every entry to entry 0: a skipped row 3 was overwritten, and an address of -1 wrote into the last native
    page through negative offsets)."""
    gen = torch.Generator(device=DEV).manual_seed(7)
    addr = torch.tensor(addr, device=DEV)
    keep = torch.tensor(keep, device=DEV)
    rows = torch.randint(0, 256, (addr.shape[0], 68), generator=gen, device=DEV, dtype=torch.uint8)
    pool = torch.randint(1, 256, (2, 64, 68), generator=gen, device=DEV, dtype=torch.uint8)
    orig = pool.clone()
    with validating(csa2_scatter_rows_footer):
        csa2_scatter_rows_footer(pool, addr, rows, keep)
    assert torch.equal(pool, orig)
    assert torch.equal(csa2_scatter_rows_footer.reference(orig.clone(), addr, rows, keep), orig)
    if DEV == "cuda":  # the Triton scatter
        flat_pool = torch.randint(1, 256, (2, 64, 68), generator=gen, device=DEV, dtype=torch.uint8)
        flat_orig = flat_pool.clone()
        with validating(csa2_scatter_rows):
            csa2_scatter_rows(flat_pool, addr, rows, keep)
        assert torch.equal(flat_pool, flat_orig)


# ---- csa2_pack_rows / csa2_unpack_rows ----


WIDTH = {"swa": 512, "main": 512, "index": 128}


def _x(spec, cell):
    gen = gen_for(cell)
    n = WIDTH[spec["kind"]]
    x = torch.randn(spec["rows"], n, generator=gen, device=DEV)
    x = x * torch.rand(spec["rows"], 1, generator=gen, device=DEV) * spec["amp"]
    return x.bfloat16()


@pytest.mark.parametrize(
    "cell", csa2_pack_rows.CELLS, ids=[c.why[:44] for c in csa2_pack_rows.CELLS]
)
def test_pack_cells(cell, certifying):  # noqa: F811
    certifying(csa2_pack_rows)
    x = _x(cell.spec, cell)
    got = csa2_pack_rows(x, cell.spec["kind"])
    assert got.dtype == torch.uint8 and got.shape == (x.shape[0], row_bytes(cell.spec["kind"]))
    assert torch.equal(got, csa2_pack_rows.reference(x, cell.spec["kind"]))


@pytest.mark.parametrize(
    "cell", csa2_unpack_rows.CELLS, ids=[c.why[:44] for c in csa2_unpack_rows.CELLS]
)
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_unpack_cells(cell, out_dtype, certifying):  # noqa: F811
    certifying(csa2_unpack_rows)
    kind = cell.spec["kind"]
    packed = csa2_pack_rows.reference(
        _x(cell.spec, cell), kind
    )  # bytes from the reference, not the op
    got = csa2_unpack_rows(packed, kind, out_dtype)
    assert got.dtype == out_dtype
    assert torch.equal(got, csa2_unpack_rows.reference(packed, kind, out_dtype))


def test_exact_ties_round_to_even():
    # the block's amax is 6, so the ue8m0 scale is exactly 1 and the inputs are the e2m1 midpoints
    row = torch.zeros(1, 128, device=DEV)
    row[0, :8] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    got = csa2_unpack_rows(csa2_pack_rows(row, "index"), "index", torch.float32)[0, :8]
    assert got.tolist() == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0]
    assert math.isfinite(got.sum().item())
    assert tuple(_E2M1) == (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
