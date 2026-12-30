# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107's lean indexer descriptors (`LeanIndexerDescriptorsKernel`, from `_LEAN_DESC_MIN_ROWS` decode rows)."""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2 import kernel as K
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_descriptors import (  # noqa: E501
    csa2_indexer_descriptors,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or not K.dsl_available(),
    reason="SM107 and the CuTe DSL (the lean descriptors' device)",
)
DEV = "cuda"
POISON = -0x2A2A2A2B


@pytest.fixture
def form(monkeypatch):
    def set_form(lean):
        monkeypatch.setattr(K, "_LEAN_DESC_MIN_ROWS", 1 if lean else 1 << 30)

    return set_form


def _inputs(nreq, rows, pages, ratio, unmapped, stray=0, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    table = torch.randperm(nreq * pages + 7, generator=g, device=DEV)[: nreq * pages].view(
        nreq, pages
    )
    table = torch.where(
        torch.rand(nreq, pages, generator=g, device=DEV) < unmapped, -1, table
    ).int()
    pos = torch.randint(0, pages * 128, (nreq * rows,), generator=g, device=DEV)
    rid = torch.arange(nreq, device=DEV).repeat_interleave(rows)
    if stray:
        rid[-stray:] = nreq + 3  # rows whose request is outside the table
    return table.contiguous(), rid.long().contiguous(), ((pos + 1) // ratio).long().contiguous()


def _fill(table, rid, visible, ratio, masked):
    """`fill_indexer_descriptors` into poisoned outputs (every entry it must write)."""
    n, sub = rid.shape[0], 128 // ratio // 64
    cap = table.shape[1] * sub
    blocks = torch.full((n, cap), POISON, dtype=torch.int32, device=DEV)
    context = torch.full((n, 1), POISON, dtype=torch.int32, device=DEV)
    vis = torch.full((n,), POISON, dtype=torch.int32, device=DEV)
    valid = torch.ones(n, cap, dtype=torch.bool, device=DEV)
    valid.view(torch.uint8).fill_(0x5A)
    mb = torch.full((n, cap), POISON, dtype=torch.int32, device=DEV) if masked else None
    K.fill_indexer_descriptors(table, rid, visible, 0, sub, blocks, context, vis, valid, mb)
    return (blocks, context, vis, valid) + ((mb,) if masked else ())


def _equal(got, ref):
    names = ("blocks", "context", "visible", "valid", "masked_blocks")
    for name, a, b in zip(names, got, ref):
        assert a.shape == b.shape and a.dtype == b.dtype, name
        if a.dtype == torch.bool:
            a, b = a.view(torch.uint8), b.view(torch.uint8)
        assert torch.equal(a, b), name


CASES = [
    # (why, nreq, rows, pages, ratio, unmapped, stray, masked)
    ("hi dep16 k3, ratio 1: 1,020 rows, 1M-token table", 255, 4, 7786, 1, 0.1, 0, False),
    ("hi dep16 k3, ratio 2: 1,020 rows, 1M-token table", 255, 4, 7786, 2, 0.1, 0, False),
    ("hi dep16, masked table, stray rows", 255, 4, 2100, 1, 0.2, 3, True),
    ("odd rows: the last CTA holds one row", 205, 5, 900, 1, 0.1, 1, True),
    ("the boundary, 512 rows, pages over two chunks", 128, 4, 4100, 1, 0.05, 0, False),
    ("ratio 2 over three chunks, a short batch", 16, 4, 9000, 2, 0.3, 2, True),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0][:40] for c in CASES])
def test_lean_descriptors_match(case, form):
    _, nreq, rows, pages, ratio, unmapped, stray, masked = case
    table, rid, visible = _inputs(nreq, rows, pages, ratio, unmapped, stray, seed=pages)
    ref = csa2_indexer_descriptors.reference(table, rid, visible, ratio, masked=masked)
    form(True)
    lean = _fill(table, rid, visible, ratio, masked)
    form(False)
    plain = _fill(table, rid, visible, ratio, masked)
    _equal(lean, ref)
    _equal(plain, ref)
    assert not lean[3].all() and lean[3].any(), "the case must exercise unmapped and mapped pages"


def test_lean_descriptors_without_requests(form):
    """A table without requests (no table loads): every row outside it, its entries 0, unbacked, visible 0."""
    n, pages = 600, 300
    table = torch.empty(0, pages, dtype=torch.int32, device=DEV)
    rid = torch.arange(n, device=DEV, dtype=torch.int64) % 7
    visible = torch.randint(0, pages * 128, (n,), device=DEV, dtype=torch.int64)
    form(True)
    lean = _fill(table, rid, visible, 1, True)
    form(False)
    plain = _fill(table, rid, visible, 1, True)
    _equal(lean, plain)
    assert not lean[3].any() and not lean[0].any() and not lean[2].any()
    assert torch.equal(lean[1], torch.ones_like(lean[1]))


def test_lean_descriptors_graph_replay(form):
    form(True)
    table, rid, visible = _inputs(255, 4, 2000, 1, 0.1, 2, seed=5)
    eager = csa2_indexer_descriptors(table, rid, visible, 1, masked=True)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        csa2_indexer_descriptors(table, rid, visible, 1, masked=True)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = csa2_indexer_descriptors(table, rid, visible, 1, masked=True)
    for t in out:
        t.zero_()
    g.replay()
    torch.cuda.synchronize()
    _equal(out, eager)
