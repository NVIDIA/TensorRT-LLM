# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CSA2 page-table convert and table-copy loops that load `_glue_unroll` columns before their stores equal the
one-column loops bit for bit, on random cases."""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2 import kernel as K

BAD = -1
SENT = 0x5A5A5A5A

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not K.dsl_available(), reason="needs a GPU and the CuTe DSL"
)


@pytest.fixture
def unroll(monkeypatch):
    def set_unroll(u):
        monkeypatch.setattr(K, "_glue_unroll", lambda rows: u)

    return set_unroll


def _case(g, dev, seqs, tables, width, low, dstr, rcols, scratch):
    pools = 1 + int(torch.randint(0, 3, (1,), generator=g))
    blocks = width + int(torch.randint(0, 50, (1,), generator=g))
    nrows = seqs + 5
    base = torch.randint(0, 1 << 20, (pools, nrows, blocks), generator=g, dtype=torch.int32)
    base[torch.rand(base.shape, generator=g) < 0.05] = BAD
    rows = torch.randperm(nrows, generator=g)[:seqs].to(torch.int32)
    params = torch.zeros(tables, 5, dtype=torch.int32)
    for t in range(tables):
        sc = [1, 2, 4, 8][t % 4]
        params[t] = torch.tensor([t % pools, sc, t % sc, 0, 0])
    out_rows = seqs + (3 if dstr else 0)
    kw = {}
    if dstr:
        kw["dst_rows"] = torch.randperm(out_rows, generator=g)[:seqs].to(torch.int32)
    if rcols:
        bound = torch.randint(0, width + 100, (seqs,), generator=g, dtype=torch.int32)
        bound[0] = 0
        kw["row_columns"] = bound
        for s in range(seqs):
            b = int(min(bound[s], blocks))
            base[:, int(rows[s]), b:] = torch.randint(
                -(1 << 30), 1 << 30, (pools, blocks - b), generator=g, dtype=torch.int32
            )
    if scratch:
        params[:, 3] = torch.arange(tables) % 2
        params[:, 4] = torch.arange(tables) % 3
        rng = torch.zeros(2, seqs, 2, dtype=torch.int32)
        for p in range(2):
            for s in range(seqs):
                a = int(torch.randint(0, width, (1,), generator=g))
                rng[p, s] = torch.tensor([a, min(width, a + 40)])
        kw["scratch_ranges"] = rng
        kw["scratch_slots"] = torch.randint(
            0, 1 << 16, (2, seqs, 256), generator=g, dtype=torch.int32
        )
    out = torch.full((tables, out_rows, width), SENT, dtype=torch.int32)
    lo = (
        torch.full((max(1, tables // 3), out_rows, max(1, width // 2)), SENT, dtype=torch.int32)
        if low
        else None
    )
    kw = {k: v.to(dev) for k, v in kw.items()}
    return (
        base.to(dev),
        rows.to(dev),
        params.to(dev),
        out.to(dev),
        (lo.to(dev) if lo is not None else None),
        kw,
    )


def _convert(case):
    base, rows, params, out, lo, kw = case
    o = out.clone()
    lw = lo.clone() if lo is not None else None
    if "scratch_ranges" in kw:
        K.convert_page_tables(
            base,
            rows,
            params,
            o,
            BAD,
            kw["scratch_ranges"],
            kw["scratch_slots"],
            low_out=lw,
            row_columns=kw.get("row_columns"),
        )
    else:
        K.convert_page_tables(
            base,
            rows,
            params,
            o,
            BAD,
            low_out=lw,
            dst_rows=kw.get("dst_rows"),
            row_columns=kw.get("row_columns"),
        )
    torch.cuda.synchronize()
    return o, lw


@pytest.mark.parametrize("u", [2, 4, 8, 16])
@pytest.mark.parametrize(
    "shape", [(1, 1, 1), (7, 10, 1000), (51, 51, 3001), (5, 3, 127), (130, 13, 2049)]
)
def test_convert_bitwise(u, shape, unroll):
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator().manual_seed(hash((u,) + shape) % (1 << 31))
    for low in (False, True):
        for dstr in (False, True):
            for rcols in (False, True):
                case = _case(g, dev, *shape, low, dstr, rcols, False)
                unroll(1)
                a = _convert(case)
                unroll(u)
                b = _convert(case)
                assert torch.equal(a[0], b[0])
                assert (a[1] is None) or torch.equal(a[1], b[1])
                if rcols:
                    bound = case[5]["row_columns"].cpu()
                    rows_out = case[5]["dst_rows"].cpu() if dstr else torch.arange(shape[0])
                    for s in range(shape[0]):
                        bb = int(min(bound[s], shape[2]))
                        assert bool((b[0][:, int(rows_out[s]), bb:] == SENT).all())
    # the SWA scratch path keeps the stock loop
    case = _case(g, dev, *shape, False, False, True, True)
    unroll(1)
    a = _convert(case)
    unroll(u)
    b = _convert(case)
    assert torch.equal(a[0], b[0])


@pytest.mark.parametrize("u", [2, 4, 8, 16])
def test_copy_bitwise(u, unroll):
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator().manual_seed(77 + u)
    for ntab, max_rows, max_cols in [(1, 1, 1), (10, 53, 3001), (3, 7, 129)]:
        for rcols in (False, True):
            srcs, shapes = [], []
            for _ in range(ntab):
                r = int(torch.randint(1, max_rows + 1, (1,), generator=g))
                c = int(torch.randint(1, max_cols + 200, (1,), generator=g))
                srcs.append(
                    torch.randint(
                        -(1 << 30), 1 << 30, (r, c + 7), generator=g, dtype=torch.int32
                    ).to(dev)[:, :c]
                )
                shapes.append((r, c))
            rc = (
                torch.randint(0, max_cols + 100, (max_rows,), generator=g, dtype=torch.int32).to(
                    dev
                )
                if rcols
                else None
            )
            res = []
            for uu in (1, u):
                unroll(uu)
                dsts = [
                    torch.full((r, c + 11), SENT, dtype=torch.int32, device=dev)[:, :c]
                    for r, c in shapes
                ]
                desc = torch.tensor(
                    [K.table_copy_descriptor(d, s) for d, s in zip(dsts, srcs)],
                    dtype=torch.int64,
                    device=dev,
                )
                K.copy_tables_(desc, max_rows, max_cols, rc)
                torch.cuda.synchronize()
                res.append([d.clone() for d in dsts])
            assert all(torch.equal(x, y) for x, y in zip(*res))


def test_graph_equals_eager(unroll):
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator().manual_seed(5)
    case = _case(g, dev, 51, 51, 3001, True, False, True, False)
    unroll(16)
    eager = _convert(case)
    base, rows, params, out, lo, kw = case
    o, lw = out.clone(), lo.clone()
    K.convert_page_tables(base, rows, params, o, BAD, low_out=lw, row_columns=kw["row_columns"])
    torch.cuda.synchronize()
    o.fill_(SENT)
    lw.fill_(SENT)
    graph = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with torch.cuda.graph(graph, stream=s):
            K.convert_page_tables(
                base, rows, params, o, BAD, low_out=lw, row_columns=kw["row_columns"]
            )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(o, eager[0]) and torch.equal(lw, eager[1])
