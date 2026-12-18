# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``prep_append_fold``'s padding-page guard as one kernel (``MUSESPARK_OPEN_DEP8_PREP_GUARD_FUSED``) against the
torch guard (``PrepAppendFold._guard_pages``): the same two counters (steps checked, overlaps) on random block tables,
lengths and live-row words -- small page ranges and negative entries so that overlaps occur, every live row count from
none to all, 1..8 rows per sequence, 2..128 sequences -- and on hand-made cases (a padding row on a live page, on the
dummy page only, a padding row whose only match is another padding row). One GPU."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels.prep_append_fold import (  # noqa: E501
    layer as fold_layer,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("value,fused", [(None, False), ("0", False), ("1", True)])
def test_the_switch_is_read_at_construction(monkeypatch, value, fused):
    """A real ``PrepAppendFold`` (its TEP pieces imported) reads ``MUSESPARK_OPEN_DEP8_PREP_GUARD_FUSED`` once, off by
    default."""
    if value is None:
        monkeypatch.delenv(fold_layer.GUARD_FUSED_ENV, raising=False)
    else:
        monkeypatch.setenv(fold_layer.GUARD_FUSED_ENV, value)
    fold = fold_layer.PrepAppendFold()
    assert fold.guard_fused is fused
    assert fold.guard is None


def _guard(fused: bool):
    g = object.__new__(fold_layer.PrepAppendFold)
    g.guard = torch.zeros(2, dtype=torch.int64, device="cuda")
    g.guard_fused = fused
    g.model_ref = None
    return g


def _run(fused, tables, lens, real_rows, rows, seqs, page):
    g = _guard(fused)
    writer = SimpleNamespace(rows=torch.tensor([real_rows], dtype=torch.int32, device="cuda"))
    g.model_ref = lambda: SimpleNamespace(_d8_forward_rows=writer)
    md = SimpleNamespace(kv_lens_cuda_runtime=lens, tokens_per_block=page)
    g._guard_pages(tables, md, rows, seqs)
    torch.cuda.synchronize()
    return g.guard.cpu().tolist()


def _case(seed, seqs, q, page, pages_range, live, max_pages=64):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tables = torch.randint(
        -1, pages_range, (seqs + 3, 2, max_pages), generator=gen, dtype=torch.int32
    ).cuda()
    lens = torch.randint(
        0, page * max_pages + 20, (seqs + 5,), generator=gen, dtype=torch.int32
    ).cuda()
    return tables, lens, live * q


@pytest.mark.parametrize(
    "seqs,q,page", list(itertools.product((2, 7, 27, 32, 128), (1, 4, 8), (16, 64)))
)
def test_fused_guard_counts_equal_the_torch_guard(seqs, q, page):
    rows = seqs * q
    overlaps = 0
    for seed, pages_range in itertools.product(range(4), (3, 40, 100000)):
        for live in sorted({0, 1, seqs // 2, seqs - 1, seqs, seqs + 3}):
            tables, lens, real = _case(seed * 1000 + seqs + q, seqs, q, page, pages_range, live)
            want = _run(False, tables, lens, real, rows, seqs, page)
            got = _run(True, tables, lens, real, rows, seqs, page)
            assert got == want, (seqs, q, page, seed, pages_range, live, got, want)
            overlaps += want[1]
    if seqs > 2:
        assert overlaps > 0, "the random cases must include overlaps"


def test_fused_guard_hand_made_cases():
    seqs, q, page, P = 4, 2, 16, 8
    base = torch.arange(seqs * 2 * P, dtype=torch.int32).view(seqs, 2, P) + 100
    lens = torch.tensor([20, 40, 60, 80], dtype=torch.int32).cuda()
    # padding row 3 writes K page tables[3, 0, (80 - 2) // 16 .. (79) // 16] = col 4; put a live row's page there
    t = base.clone()
    t[3, 0, 4] = int(t[0, 0, 1])  # live row 0 (positions 18, 19 -> col 1)
    for fused in (False, True):
        assert _run(fused, t.cuda(), lens, 3 * q, seqs * q, seqs, page) == [1, 1]
    # the padding rows only share a page with each other: no overlap
    t = base.clone()
    t[2, 0, 3] = int(t[3, 0, 4])
    for fused in (False, True):
        assert _run(fused, t.cuda(), lens, 2 * q, seqs * q, seqs, page) == [1, 0]
    # every row live (the real-row word above the rows): no padding, no overlap
    for fused in (False, True):
        assert _run(fused, base.cuda(), lens, 1 << 30, seqs * q, seqs, page) == [1, 0]


def test_fused_guard_in_a_cuda_graph_counts_each_replay():
    seqs, q, page = 27, 8, 64
    tables, lens, real = _case(7, seqs, q, page, 5, seqs - 2)
    want = _run(False, tables, lens, real, seqs * q, seqs, page)
    g = _guard(True)
    writer = SimpleNamespace(rows=torch.tensor([real], dtype=torch.int32, device="cuda"))
    g.model_ref = lambda: SimpleNamespace(_d8_forward_rows=writer)
    md = SimpleNamespace(kv_lens_cuda_runtime=lens, tokens_per_block=page)
    g._guard_pages(tables, md, seqs * q, seqs)  # warm (compile)
    torch.cuda.synchronize()
    g.guard.zero_()
    graph = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.cuda.graph(graph, stream=s):
        g._guard_pages(tables, md, seqs * q, seqs)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g.guard.zero_()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    assert g.guard.cpu().tolist() == [5, 5 * want[1]]
