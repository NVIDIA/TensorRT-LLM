# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""kernels/m31_pre_glue (``csrc/preGlueSm107.cu``) on a GPU against plain torch / Python references, eager and
replayed from a CUDA graph with new inputs:

* ``history_workspace``: sched[0] = 0, sched[b + 1] = the prefix sum of clamp(floor((seq_len - 1) / page), 0, cols)
  (the stock decode_history_workspace lines), and with a grid the CTA page-range table (the reference below);
* ``embed``: table[id] per id and a zero row for an id outside [0, V), bit for bit."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.kernels import (
    m31_pre_glue as pg,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 7)
    or pg.prepare() is not None,
    reason="the pre-trunk glue ops run on sm_107 (Rubin)",
)

PAGE = 128


def _cum(x, first, ew, lw):
    return x * ew if x <= first else first * ew + (x - first) * lw


def _within(y, first, ew, lw):
    return y // ew if y <= first * ew else first + (y - first * ew) // lw


def _reference(seq, cols, grid, skew):
    """The workspace in plain Python: the prefix sums, then (grid > 0) each CTA w's first page."""
    hist = [min(max((int(s) - 1) // PAGE, 0), cols) for s in seq.tolist()]
    ends = []
    run = 0
    for h in hist:
        run += h
        ends.append(run)
    out = [0] + ends
    if grid <= 0:
        return out
    first, ew, lw = skew
    if first < 0 or first > grid:
        first = grid
    total = ends[-1]
    tw = _cum(grid, first, ew, lw)
    cta_end = [_within(e * tw // max(total, 1), first, ew, lw) for e in ends]
    batch = len(ends)
    for w in range(grid + 1):
        b = next((i for i in range(batch) if cta_end[i] > w), batch)
        c0 = cta_end[b - 1] if b > 0 else 0
        start = ends[b - 1] if b > 0 else 0
        cur = min(b, batch - 1)
        w0 = _cum(c0, first, ew, lw)
        weight = max(_cum(cta_end[cur], first, ew, lw) - w0, 1)
        pages = max(ends[cur] - start, 0)
        pg_ = start + (_cum(w, first, ew, lw) - w0) * pages // weight
        if w == c0 and c0 > 0:
            pg_ = ends[min(next((i for i in range(batch) if cta_end[i] >= c0), batch), batch - 1)]
        elif w == c0:
            pg_ = 0
        if w == grid:
            pg_ = total
        out.append(pg_)
    return out


@pytest.mark.parametrize("batch", [1, 3, 64, 300])
@pytest.mark.parametrize("grid,skew", [(0, (0, 1, 1)), (148, (148, 1, 1)), (424, (100, 3, 2))])
def test_history_workspace_is_the_reference(batch, grid, skew):
    g = torch.Generator().manual_seed(batch * 1000 + grid)
    cols = 4096
    seq = torch.randint(0, 2_000_000, (batch,), generator=g).to(torch.int32).cuda()
    sched = torch.full(
        (batch + 1 + (grid + 1 if grid else 0),), -7, dtype=torch.int32, device="cuda"
    )
    assert pg.history_workspace(seq, cols, PAGE, sched, grid, skew)
    assert sched.tolist() == _reference(seq.cpu(), cols, grid, skew)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pg.history_workspace(seq, cols, PAGE, sched, grid, skew)
    seq.copy_(torch.randint(0, 3000, (batch,), generator=g).to(torch.int32))
    sched.fill_(-7)
    graph.replay()
    torch.cuda.synchronize()
    assert sched.tolist() == _reference(seq.cpu(), cols, grid, skew)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("rows", [1, 24, 300])
def test_embed_is_the_masked_gather(dtype, rows):
    vocab, hidden = 4099, 512
    table = torch.randn(vocab, hidden, device="cuda").to(torch.bfloat16)
    g = torch.Generator().manual_seed(rows)
    ids = torch.randint(0, vocab, (rows,), generator=g)
    ids[:: max(1, rows // 3)] = -1
    if rows > 1:
        ids[1] = vocab + 7
    ids = ids.to(dtype).cuda()
    valid = (ids >= 0) & (ids < vocab)
    ref = torch.where(
        valid[:, None], table[ids.clamp(0, vocab - 1).long()], torch.zeros_like(table[:1])
    )
    got = pg.embed(ids, table)
    assert torch.equal(ref.view(torch.int16), got.view(torch.int16))
