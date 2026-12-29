# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for csa2_chunk_window, csa2_shared_plan, csa2_local_window, csa2_shared_stage (stock's shared-bank context
staging) and csa2_sparse_context_o_a_input (the engine's FP8 sparse context kernel over the staged bank).

Chunk window: integer index arithmetic and a row copy, compared with the plain-torch reference bit for bit.

Plan and window copy: index arithmetic and row copies, compared exactly with the references. Stage: every query's
compacted bank rows, dequantized with the stage's scale, against its valid window and selected rows in slot order: the
window rows to E4M3's subnormals (E4M3 rows under power-of-two group scales, rescaled by a power of two: 2e-3 relative
RMS, from the few values the shift moves below 2^-6), the compressed rows within
4% relative RMS (one E4M3 rounding of an E2M1 x E4M3 product: 1/16 per element at most); `lens` exactly; the scales
consistent (unit-scale Q: `q_scale == 1`, BMM1 = kv_dequant * softmax scale, BMM2 = kv_dequant, a power of two).
Sparse context: against fp32 attention over the dequantized bank with the sink, rotated back, with the scales as
`csa2_shared_stage` makes them (a power-of-two staging scale shared by Q and KV). Q, K and P are E4M3 in the kernel and
the output is rounded to E4M3 under a per-row, per-128-channel scale: gate 7% relative RMS of the dequantized output.
"""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_chunk_window import (  # noqa: E501
    csa2_chunk_window,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E501
    csa2_pack_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope import (
    csa2_rope_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_shared_stage import (  # noqa: E501
    csa2_local_window,
    csa2_shared_plan,
    csa2_shared_stage,
    has_full_swa_window,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_sparse_context import (  # noqa: E501
    csa2_sparse_context,
    csa2_sparse_context_o_a_input,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_stock_rope_table,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 kernels",
)
W, BLOCKS = 128, 48
_LOG2E = 1.4426950408889634


def _ids(c):
    return [x.why[:48] for x in c]


def _rel(a, b):
    return (
        (a.float() - b.float()).square().mean().sqrt()
        / b.float().square().mean().sqrt().clamp_min(1e-30)
    ).item()


def _step(reqs, floor=None):
    """(segs, pos, rid, cs, req_cs, floor) of a context step of requests `(history, rows)`."""
    segs, t0 = [], 0
    for r, (h, k) in enumerate(reqs):
        if k:
            segs.append((t0, t0 + k, r, h + k))
        t0 += k
    pos = torch.cat([torch.arange(h, h + k) for h, k in reqs]).int().to(DEV)
    rid = torch.cat([torch.full((k,), r) for r, (_, k) in enumerate(reqs)]).long().to(DEV)
    cs = torch.cat([torch.full((k,), h) for h, k in reqs]).int().to(DEV)
    req_cs = torch.tensor([h for h, _ in reqs], dtype=torch.int64, device=DEV)
    fl = None
    if floor is not None:
        fl = torch.cat([torch.full((k,), f) for f, (_, k) in zip(floor, reqs)]).int().to(DEV)
    return segs, pos, rid, cs, req_cs, fl


def test_swa_window_after_recovery():
    """A retained floor stops clipping the window once the request rebuilds enough history."""
    segment = [(0, 3072, 0, 4096)]
    assert not has_full_swa_window(segment, 128, 1024)
    assert not has_full_swa_window(segment, 128, 1024 - 126)
    assert has_full_swa_window(segment, 128, 1024 - 127)
    assert not has_full_swa_window(segment + [(3072, 4096, 1, 2048)], 128, 0)


@pytest.mark.parametrize("cell", csa2_shared_plan.CELLS, ids=_ids(csa2_shared_plan.CELLS))
def test_plan_cells(cell, certifying):  # noqa: F811
    certifying(csa2_shared_plan)
    s = cell.spec
    segs, pos, rid, _, _, fl = _step(s["reqs"], s.get("floor"))
    args = (segs, len(s["reqs"]), pos, rid, fl, W, s["ratio"])
    with validating(csa2_shared_plan):
        got = csa2_shared_plan(*args)
    ref = csa2_shared_plan.reference(*args)
    for f in (
        "swa_offsets",
        "main_offsets",
        "swa_pages",
        "swa_first",
        "swa_floors",
        "local_slot",
        "hist",
        "keep",
    ):
        g, r = getattr(got, f), getattr(ref, f)
        assert g.shape == r.shape and torch.equal(g.cpu().long(), r.cpu().long()), f
    for f in (
        "swa_rows",
        "main_rows",
        "local_rows",
        "swa_page_size",
        "main_page_size",
        "num_requests",
        "window",
    ):
        assert getattr(got, f) == getattr(ref, f), f
    assert (
        got.local_slot.max() < got.local_rows and len(set(got.local_slot.tolist())) == pos.numel()
    )


@pytest.mark.parametrize("cell", csa2_shared_plan.CELLS, ids=_ids(csa2_shared_plan.CELLS))
def test_plan_writes_every_chunk_row_to_the_pool(cell):
    """The rows written back to the SWA pool (`keep`) are every row of each request's chunk, as stock writes each row's
    SWA slot: prefix reuse publishes whole 128-row pages, so a chunk's rows before the last window (the start of its
    last page included) must be written too. Before, only the last `window` rows were, and a request reusing such a
    page read stale bytes as its SWA history."""
    s = cell.spec
    segs, pos, rid, _, _, fl = _step(s["reqs"], s.get("floor"))
    plan = csa2_shared_plan(segs, len(s["reqs"]), pos, rid, fl, W, s["ratio"])
    want = sorted((r, p) for r, (h, k) in enumerate(s["reqs"]) for p in range(h, h + k))
    assert sorted(zip(plan.keep[0].tolist(), plan.keep[1].tolist())) == want


def _swa_pool(nreq, gen, unmapped=False):
    pages = nreq * BLOCKS + 4
    table = (
        torch.randperm(pages, generator=gen, device=DEV)[: nreq * BLOCKS].view(nreq, BLOCKS).int()
    )
    if unmapped:  # the page holding the history of the last request is gone
        table[-1, :] = torch.where(torch.arange(BLOCKS, device=DEV) % 3 == 1, -1, table[-1, :])
    rows = torch.randn(pages * 128, 512, generator=gen, device=DEV).bfloat16() * 4
    pool = csa2_pack_rows(rows, "swa").view(pages, 128, 528)
    return pool, table


@pytest.mark.parametrize("cell", csa2_local_window.CELLS, ids=_ids(csa2_local_window.CELLS))
def test_local_window_cells(cell, certifying):  # noqa: F811
    certifying(csa2_local_window)
    s, gen = cell.spec, gen_for(cell)
    segs, pos, rid, *_ = _step(s["reqs"])
    plan = csa2_shared_plan(segs, len(s["reqs"]), pos, rid, None, W, 1)
    pool, table = _swa_pool(len(s["reqs"]), gen, s.get("unmapped", False))
    local = torch.randint(
        0, 256, (plan.local_rows, 528), generator=gen, device=DEV, dtype=torch.uint8
    )
    want_local, want_pool = csa2_local_window.reference(local, pool, table, plan.hist, plan.keep)
    with validating(csa2_local_window):
        csa2_local_window(local, pool, table, plan.hist, plan.keep)
    assert torch.equal(local, want_local) and torch.equal(pool, want_pool)
    assert plan.hist.shape[1] or plan.keep.shape[1]


def _stage_inputs(s, gen):
    reqs, ratio, k = s["reqs"], s["ratio"], s["topk"]
    nreq = len(reqs)
    segs, pos, rid, cs, req_cs, fl = _step(reqs, s.get("floor"))
    n = pos.numel()
    plan = csa2_shared_plan(segs, nreq, pos, rid, fl, W, ratio)
    pool, table = _swa_pool(nreq, gen, s.get("unmapped", False))
    local = torch.zeros(plan.local_rows, 528, dtype=torch.uint8, device=DEV)
    step_rows = csa2_pack_rows(torch.randn(n, 512, generator=gen, device=DEV).bfloat16() * 4, "swa")
    local[plan.local_slot] = step_rows  # what csa2_store_rows writes
    csa2_local_window(local, pool, table, plan.hist, plan.keep)
    valid = csa2_chunk_window(pos, rid, cs, req_cs, pool, table, W, fl)[1]
    q = torch.randn(n, 64, 512, generator=gen, device=DEV).bfloat16()
    if not ratio:
        return (plan, local, None, None, None, None, 0, valid, q, 512**-0.5, True, 0)
    rpp = 128 // ratio
    maxp = max(h + r for h, r in reqs) // ratio + 1
    pages_per = -(-maxp // rpp)
    pool_pages = nreq * pages_per + 2
    main = csa2_pack_rows(
        torch.randn(pool_pages * rpp, 512, generator=gen, device=DEV).bfloat16() * 3, "main"
    )
    mtable = (
        torch.randperm(pool_pages, generator=gen, device=DEV)[: nreq * pages_per]
        .view(nreq, pages_per)
        .int()
    )
    visible = ((pos.long() + 1) // ratio).contiguous()
    sel = torch.randint(-1, maxp, (n, k), generator=gen, device=DEV)
    sel = torch.where(
        sel < visible[:, None], sel, -1
    ).int()  # the indexer selects visible rows only
    return (plan, local, main, mtable, sel, visible, 1 << 20, valid, q, 512**-0.5, True, 0)


def _check_stage(args, got):
    bank, idx, lens, q_scale, bmm1, bmm2 = got
    rows, cnt = csa2_shared_stage.reference(*args)
    assert bank.dtype == torch.float8_e4m3fn and idx.dtype == lens.dtype == torch.int32
    assert torch.equal(lens, cnt), "per-query valid counts"
    kv = float(bmm2)
    assert float(q_scale) == 1.0 and kv == 2.0 ** round(torch.log2(bmm2).item()), (
        float(q_scale),
        kv,
    )
    assert abs(float(bmm1[0]) - kv * args[9]) <= 1e-6 * float(
        bmm1[0]
    )  # unit-scale Q: BMM1 = kv_dequant * softmax
    got_rows = bank.float()[idx.long().clamp_min(0)] * kv  # [n, cap, 512]
    keep = torch.arange(idx.shape[1], device=DEV)[None, :] < cnt[:, None]
    nswa = (args[7] >= 0).sum(1)  # window rows a query may read at most
    is_swa = idx.long() < 1 + args[0].swa_rows
    win = keep & is_swa
    sel = keep & ~is_swa
    assert win.any()
    print(
        f"window rows {_rel(got_rows[win], rows[win]):.2e}, selected rows "
        f"{_rel(got_rows[sel], rows[sel]) if sel.any() else 0:.4f}, kv_dequant {kv}"
    )
    assert _rel(got_rows[win], rows[win]) < 2e-3, _rel(got_rows[win], rows[win])
    if sel.any():
        assert _rel(got_rows[sel], rows[sel]) < 0.04, _rel(got_rows[sel], rows[sel])
    assert (nswa >= win.sum(1)).all()


@pytest.mark.parametrize("cell", csa2_shared_stage.CELLS, ids=_ids(csa2_shared_stage.CELLS))
def test_stage_cells(cell, certifying):  # noqa: F811
    certifying(csa2_shared_stage)
    args = _stage_inputs(cell.spec, gen_for(cell))
    with validating(csa2_shared_stage):
        got = csa2_shared_stage(*args)
    if cell.spec.get("second"):
        # the next layer of the staging group: its own window rows, no compaction, same selections
        first = [t.clone() for t in got[:3]]
        args = list(args)
        valid = args[7]
        local = args[1].clone()
        n = args[8].shape[0]
        local[args[0].local_slot] = csa2_pack_rows(
            torch.randn(n, 512, device=DEV).bfloat16(), "swa"
        )
        args[1], args[7], args[10], args[11] = local, None, False, 1
        args[8] = (args[8].float() * 0.5).bfloat16()
        got = csa2_shared_stage(*args)
        assert torch.equal(got[1], first[1]) and torch.equal(got[2], first[2]), (
            "indices / lens are the group's"
        )
        args[7] = valid  # the reference reads the validity
    _check_stage(tuple(args), got)


# ---- csa2_chunk_window ----


def _window_inputs(spec, gen):
    reqs, window = spec["reqs"], spec["window"]
    nreq = len(reqs)
    pages = nreq * BLOCKS + 4
    table = (
        torch.randperm(pages, generator=gen, device=DEV)[: nreq * BLOCKS].view(nreq, BLOCKS).int()
    )
    table = torch.where(
        torch.rand(nreq, BLOCKS, generator=gen, device=DEV) < spec.get("unmapped", 0.0), -1, table
    ).int()
    pool = torch.randint(0, 256, (pages, 128, 528), generator=gen, device=DEV, dtype=torch.uint8)
    pos = torch.cat([torch.arange(h, h + r) for h, r in reqs]).int().to(DEV)
    cs = torch.cat([torch.full((r,), h) for h, r in reqs]).int().to(DEV)
    rid = torch.cat([torch.full((r,), i) for i, (_, r) in enumerate(reqs)]).to(DEV)
    req_cs = torch.tensor([h for h, _ in reqs], dtype=torch.int64, device=DEV)
    floor = None
    if "floor" in spec:
        floor = (
            torch.cat([torch.full((r,), f) for f, (_, r) in zip(spec["floor"], reqs)])
            .long()
            .to(DEV)
        )
    return pos, rid, cs, req_cs, pool, table, window, floor


@pytest.mark.parametrize("cell", csa2_chunk_window.CELLS, ids=_ids(csa2_chunk_window.CELLS))
def test_chunk_window_cells(cell, certifying):  # noqa: F811
    certifying(csa2_chunk_window)
    args = _window_inputs(cell.spec, gen_for(cell))
    with validating(csa2_chunk_window):
        got = csa2_chunk_window(*args)
    ref = csa2_chunk_window.reference(*args)
    for name, g, r in zip(("old_rows", "swa_idx"), got, ref):
        assert g.shape == r.shape and g.dtype == r.dtype, (name, g.shape, r.shape, g.dtype, r.dtype)
        assert torch.equal(g, r), name
    assert (got[1] < 0).any() and (got[1] >= 0).any(), (
        "the cell must exercise masked and live slots"
    )


def test_strided_req_cs_is_rejected():
    """The kernel reads `req_cs` with unit stride: a strided view (request 1 would read 0, not 800) is rejected."""
    pos = torch.tensor([300, 800], dtype=torch.int32, device=DEV)
    rid = torch.tensor([0, 1], device=DEV)
    pool = torch.zeros(2, 128, 528, dtype=torch.uint8, device=DEV)
    table = torch.zeros(2, 8, dtype=torch.int32, device=DEV)
    backing = torch.tensor([300, 0, 800, 0], device=DEV)
    csa2_chunk_window.is_valid(pos, rid, pos.long(), backing[::2].contiguous(), pool, table, 128)
    with pytest.raises(AssertionError, match="contiguous"):
        csa2_chunk_window.is_valid(pos, rid, pos.long(), backing[::2], pool, table, 128)


# ---- csa2_sparse_context_o_a_input ----


def _context_inputs(s, gen):
    n, rows, keys = s["n"], s["rows"], s["keys"]
    q = (torch.randn(n, 64, 512, generator=gen, device=DEV) * 0.5).bfloat16()
    kv_dequant = torch.tensor(
        [2.0**-3], device=DEV
    )  # stock's context scale: Q and KV share one power of two
    bank = ((torch.randn(rows, 512, generator=gen, device=DEV) * 2).clamp(-50, 50) / kv_dequant).to(
        torch.float8_e4m3fn
    )
    bank[0] = 0
    idx = torch.randint(1, rows, (n, keys), generator=gen, device=DEV, dtype=torch.int32)
    lens = torch.randint(1, keys + 1, (n,), generator=gen, device=DEV, dtype=torch.int32)
    idx = torch.where(torch.arange(keys, device=DEV)[None, :] < lens[:, None], idx, -1).int()
    sink = torch.randn(64, generator=gen, device=DEV)
    bmm1 = kv_dequant * kv_dequant * 512**-0.5
    bmm1 = torch.cat([bmm1, bmm1 * _LOG2E])
    return q, bank, idx, lens, 1.0 / kv_dequant, bmm1, kv_dequant.clone(), sink


def o_a_input_dequant(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """fp32 `[n, groups * width]` of a `csa2_sparse_context_o_a_input` result."""
    g, n, w = data.shape
    s = scale[:, :, :n].permute(0, 2, 1).repeat_interleave(128, dim=2)  # [g, n, w]
    return (data.float() * s).permute(1, 0, 2).reshape(n, g * w)


@pytest.mark.parametrize(
    "cell",
    csa2_sparse_context.CELLS,
    ids=[c.why[:44] for c in csa2_sparse_context.CELLS],
)
def test_sparse_context_cells(cell, certifying):  # noqa: F811
    certifying(csa2_sparse_context)
    args = _context_inputs(cell.spec, gen_for(cell))
    with validating(csa2_sparse_context):
        got = csa2_sparse_context(*args)
    ref = csa2_sparse_context.reference(*args)
    assert got.dtype == torch.bfloat16 and got.shape == ref.shape
    assert _rel(got, ref) < 0.06, _rel(got, ref)


def test_sparse_context_accepts_e4m3_q():
    """`csa2_sparse_context` with E4M3 `q` (`q_scale=None`) allocates and returns bf16 output."""
    cell = csa2_sparse_context.CELLS[0]
    q, bank, idx, lens, _, bmm1, bmm2, sink = _context_inputs(cell.spec, gen_for(cell))
    q_fp8 = q.to(torch.float8_e4m3fn).contiguous()
    with validating(csa2_sparse_context):
        got = csa2_sparse_context(q_fp8, bank, idx, lens, None, bmm1, bmm2, sink)
    ref = csa2_sparse_context.reference(q_fp8, bank, idx, lens, None, bmm1, bmm2, sink)
    assert got.dtype == torch.bfloat16 and got.shape == q.shape
    assert _rel(got, ref) < 0.06, _rel(got, ref)


@pytest.mark.parametrize(
    "cell",
    csa2_sparse_context_o_a_input.CELLS,
    ids=[c.why[:44] for c in csa2_sparse_context_o_a_input.CELLS],
)
def test_o_a_input_cells(cell, certifying):  # noqa: F811
    certifying(csa2_sparse_context_o_a_input)
    gen = gen_for(cell)
    args = _context_inputs(cell.spec, gen)
    n = cell.spec["n"]
    pos = torch.randint(0, 4000, (n,), generator=gen, device=DEV, dtype=torch.int32)
    cos_sin = csa2_stock_rope_table(csa2_rope_table(64, 4096, 0, 10000.0, 1.0, 32, 1, DEV))
    full = (*args, pos, cos_sin, cell.spec["groups"])
    with validating(csa2_sparse_context_o_a_input):
        data, scale = csa2_sparse_context_o_a_input(*full)
    g = cell.spec["groups"]
    assert data.shape == (g, n, 64 // g * 512) and data.dtype == torch.float8_e4m3fn
    assert scale.shape == (g, 64 // g * 4, (n + 3) // 4 * 4)
    got = o_a_input_dequant(data, scale)
    ref = csa2_sparse_context_o_a_input.reference(*full)
    print(f"csa2_sparse_context_o_a_input rel RMS {cell.why}: {_rel(got, ref):.4f}")
    assert _rel(got, ref) < 0.07, _rel(got, ref)


def test_o_a_input_e4m3_query():
    """An E4M3 query at unit scale (stock's fused context query, `q_scale` None) gives what the kernel computes from the
    bf16 query it quantizes on load at unit scale: the same E4M3 bytes, so the same output."""
    cell = csa2_sparse_context_o_a_input.CELLS[0]
    gen = gen_for(cell)
    q, bank, idx, lens, _, _, bmm2, sink = _context_inputs(cell.spec, gen)
    n = cell.spec["n"]
    bmm1 = bmm2 * 512**-0.5  # unit query scale: BMM1 carries the KV dequant scale alone
    bmm1 = torch.cat([bmm1, bmm1 * _LOG2E])
    pos = torch.randint(0, 4000, (n,), generator=gen, device=DEV, dtype=torch.int32)
    cos_sin = csa2_stock_rope_table(csa2_rope_table(64, 4096, 0, 10000.0, 1.0, 32, 1, DEV))
    g = cell.spec["groups"]
    unit = torch.ones(1, device=DEV)
    with validating(csa2_sparse_context_o_a_input):
        d8, s8 = csa2_sparse_context_o_a_input(
            q.to(torch.float8_e4m3fn), bank, idx, lens, None, bmm1, bmm2, sink, pos, cos_sin, g
        )
    db, sb = csa2_sparse_context_o_a_input(
        q, bank, idx, lens, unit, bmm1, bmm2, sink, pos, cos_sin, g
    )
    rel = _rel(o_a_input_dequant(d8, s8), o_a_input_dequant(db, sb))
    print(f"e4m3 query vs bf16 query at unit scale: rel RMS {rel:.2e}")
    assert rel < 1e-3, rel
    ref = csa2_sparse_context_o_a_input.reference(
        q.to(torch.float8_e4m3fn), bank, idx, lens, None, bmm1, bmm2, sink, pos, cos_sin, g
    )
    assert _rel(o_a_input_dequant(d8, s8), ref) < 0.07
