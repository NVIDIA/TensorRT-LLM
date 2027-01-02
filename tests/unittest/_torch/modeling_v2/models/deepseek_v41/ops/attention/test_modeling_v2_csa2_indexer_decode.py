# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the csa2_indexer_decode entries: `csa2_indexer_topk_decode` (device-length radix top-k over
paged FP4 index keys, with the candidate-source / consumer pair) and `csa2_indexer_topk_prefill` (its
row-tiled context form) against the dense per-request oracle.

The kernels score with DeepGEMM's FP4 paged MQA logits in their own accumulation order, so the gate is
the one the paged indexer entry uses: the unreachable (-1) picks agree exactly and more than 97% of the
reference's picks are in the op's set. The candidate source is gated on its position set against the
oracle's block mask (same 97%), the consumer on the score band of `check_consumer_picks`. On SM107 the decode
entry's K4B cells (the dep16 decode: five-row requests padded to six, split-row logits and block selection, some
with unmapped pages) are checked against the same oracle with the same gates.

Also here: `csa2_indexer_descriptors` (the step's block tables, lengths and page validity: integer index arithmetic,
bit for bit against its reference) and `csa2_consumer_schedule` (the candidate consumers' sparse-logits schedule, once
per step, with the `publish_stream` / `publish_done` / `cand_sched` options the dep target passes: the picks and
candidates must be bit for bit those of the default call).
"""

import pytest
import torch
from _v41_util import DEV, IS_SM103, check_consumer_picks, gen_for, overlap, request_index_pools

__extra_import_path__ = ["../../../.."]
from _precision import true_fp32_matmul  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_consumer_schedule import (  # noqa: E501
    csa2_consumer_schedule,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_decode import (  # noqa: E501
    csa2_indexer_topk_decode,
    csa2_indexer_topk_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_descriptors import (  # noqa: E501
    csa2_indexer_descriptors,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E501
    csa2_pack_rows,
    csa2_unpack_rows,
)

IS_SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
SM103 = pytest.mark.skipif(
    not IS_SM103, reason="the paged FP4 MQA-logits kernels are certified on sm_103 only"
)
SM107 = pytest.mark.skipif(not IS_SM107, reason="the K4B decode is SM107's")
HEADS, TOPK, K4_TOPK = 32, 64, 512


def _qdq(q):
    """`q` on the index fp4 grid, as the model hands it to the indexer."""
    return csa2_unpack_rows(csa2_pack_rows(q.reshape(-1, 128), "index"), "index", q.dtype).view_as(
        q
    )


def _inputs(ratio, positions_per_req, lens, seed=0, fill=0):
    pool, table = request_index_pools(ratio, lens, seed, fill)
    pos = torch.tensor([p for ps in positions_per_req for p in ps], device=DEV, dtype=torch.int32)
    rid = torch.tensor([r for r, ps in enumerate(positions_per_req) for _ in ps], device=DEV)
    q = _qdq(torch.randn(len(pos), HEADS, 128, device=DEV).bfloat16())
    w = torch.rand(len(pos), HEADS, device=DEV) * 0.1
    return pool, table, pos, rid, q, w


def _decode_cell(spec):
    """(inputs, max_positions) of a decode-shaped cell: `nreq` requests of `rows` trailing positions."""
    ratio, nreq, rows = spec["ratio"], spec["nreq"], spec["rows"]
    if nreq == 3:
        lens = [(100 + 37 * (i % 11)) * ratio for i in range(nreq)]
    elif spec["cand"]:
        lens = [2500 + 101 * i for i in range(nreq)]
    else:
        lens = [(3000 + 17 * i) * ratio for i in range(nreq)]
    pp = [[ln - rows + j for j in range(rows)] for ln in lens]
    return _inputs(ratio, pp, lens, seed=5 if spec["cand"] else 0), max(lens) // ratio + 8


def _check_ll_cell(s):
    """A cell as the tep8 SM103 low-latency decode calls the op: one request of six rows, top-512, the step's
    descriptors and the deterministic attention-TP GVR chain, with the six-row full-logits scorer and the short owner
    scan, over a history past the width the folded selection needs. The picks are the plain chain's (up to their
    order) and agree with the reference."""
    ratio = s["ratio"]
    lens = [((1 << 18) + 2600) * ratio]
    pp = [[lens[0] - 6 + j for j in range(6)]]
    pool, table, pos, rid, q, w = _inputs(ratio, pp, lens, seed=3)
    mp = lens[0] // ratio + 8
    visible = ((pos.long() + 1) // ratio).contiguous()
    desc = csa2_indexer_descriptors(table, rid.long().contiguous(), visible, ratio)
    args = (q, w, pos, rid, pool, table, ratio, K4_TOPK, mp, None, None, desc, True)
    kw = dict(mask_unmapped=True, tp_chain=True, rows_per_request=6, deterministic=True)
    got, _ = csa2_indexer_topk_decode(*args, full_logits_required=True, short_owner_scan=True, **kw)
    plain, _ = csa2_indexer_topk_decode(*args, **kw)
    assert torch.equal(got.sort(dim=-1).values, plain.sort(dim=-1).values)
    ref, _ = csa2_indexer_topk_decode.reference(*args[:9])
    k = min(got.shape[1], ref.shape[1])
    assert got.shape[0] == ref.shape[0]
    assert torch.equal(got[:, :k] < 0, ref[:, :k] < 0), "unreachable picks must agree exactly"
    assert overlap(got[:, :k], ref[:, :k]) > 0.97


def _check_k4_cell(s):
    """A K4B cell as the dep16 target decodes on SM107: the step's descriptors, five rows a request, split rows and
    block selection, top-512. Every pool byte no key fills is 0xFF, which no visible column may read; a `holes`
    cell instead unmaps a page inside the visible range of its first requests, which no pick or candidate may hit."""
    ratio, nreq, rows, holes = s["ratio"], s["nreq"], s["rows"], s.get("holes", 0)
    base = 24000 if s["cand"] else 9000
    lens = [
        (base + 1311 * ((7 * i) % nreq)) * ratio for i in range(nreq)
    ]  # spread lengths, shuffled
    pp = [[ln - rows + j for j in range(rows)] for ln in lens]
    pool, table, pos, rid, q, w = _inputs(
        ratio, pp, lens, seed=ratio + 7 * s["cand"] + nreq, fill=0 if holes else 0xFF
    )
    rpp = 128 // ratio
    for r in range(holes):
        table[r, max(1, (lens[r] // ratio + 1) // rpp // 2)] = -1

    def on_hole(p):
        return (table[rid.long()].gather(1, p.clamp(min=0).long() // rpp) < 0) & (p >= 0)

    mp = max(lens) // ratio + 8
    desc = csa2_indexer_descriptors(
        table, rid.long().contiguous(), ((pos.long() + 1) // ratio).contiguous(), ratio
    )
    want = (8, 2048) if s["cand"] else None
    args = (q, w, pos, rid, pool, table, ratio, K4_TOPK, mp)
    kw = dict(rows_per_request=rows, split_rows=True, mask_unmapped=True, cand_decode_topk=True)
    kw["logits_pdl"] = s.get("pdl", False)
    with validating(csa2_indexer_topk_decode):
        got, cand = csa2_indexer_topk_decode(*args, None, want, desc, True, **kw)
    again, again_cand = csa2_indexer_topk_decode(*args, None, want, desc, True, **kw)
    assert torch.equal(got, again), "the exact selection repeats"
    ref, ref_masks = csa2_indexer_topk_decode.reference(*args, None, want, desc, True, **kw)
    k = min(got.shape[1], ref.shape[1])
    assert got.shape[0] == ref.shape[0]
    assert torch.equal(got[:, :k] < 0, ref[:, :k] < 0), "unreachable picks must agree exactly"
    assert overlap(got[:, :k], ref[:, :k]) > 0.97
    assert not on_hole(got).any(), "a pick on an unmapped page"
    if not s["cand"]:
        return
    assert all(torch.equal(a, b) for a, b in zip(cand, again_cand))
    assert not on_hole(cand[0]).any(), "a candidate on an unmapped page"
    positions, agree, total = cand[0], 0, 0
    for r, mask in enumerate(ref_masks):  # [rows, span] per request
        for j in range(rows):
            a = set(positions[rows * r + j][positions[rows * r + j] >= 0].tolist())
            b = set(torch.nonzero(mask[j]).flatten().tolist())
            agree += len(a & b)
            total += len(b)
    assert agree / total > 0.97


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(c, marks=SM107 if c.spec.get("k4") else SM103, id=c.why[:44])
        for c in csa2_indexer_topk_decode.CELLS
    ],
)
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_indexer_topk_decode)
    s = cell.spec
    if s.get("k4"):
        _check_k4_cell(s)
        return
    if s.get("ll"):
        _check_ll_cell(s)
        return
    (pool, table, pos, rid, q, w), mp = _decode_cell(s)
    ratio = s["ratio"]
    want = (8, 40) if s["cand"] else None
    args = (q, w, pos, rid, pool, table, ratio, TOPK, mp)
    det = dict(deterministic=True) if s.get("deterministic") else {}
    got, cand = csa2_indexer_topk_decode(*args, None, want, **det)
    ref, ref_masks = csa2_indexer_topk_decode.reference(*args, None, want)
    # the owner's per-step descriptors (as the targets pass them) give the same picks and candidates
    desc = csa2_indexer_descriptors(
        table, rid.long().contiguous(), ((pos.long() + 1) // ratio).contiguous(), ratio
    )
    with validating(csa2_indexer_topk_decode):
        got_d, cand_d = csa2_indexer_topk_decode(*args, None, want, desc, **det)
    assert torch.equal(got_d, got)
    if det:  # the TP replicas' build: the same bits on a repeated call, the heuristic (GVR) engine included
        again, _ = csa2_indexer_topk_decode(*args, None, want, desc, True, **det)
        assert torch.equal(again, csa2_indexer_topk_decode(*args, None, want, desc, True, **det)[0])
    if s["cand"]:
        assert all(torch.equal(a, b) for a, b in zip(cand_d, cand))
    k = min(got.shape[1], ref.shape[1])
    assert got.shape[0] == ref.shape[0]
    assert torch.equal(got[:, :k] < 0, ref[:, :k] < 0), "unreachable picks must agree exactly"
    assert overlap(got[:, :k], ref[:, :k]) > 0.97
    if not s["cand"]:
        return
    # source: candidate positions == the oracle's kept-position mask (up to block-max ties)
    positions, rows = cand[0], s["rows"]
    agree = total = 0
    for r, mask in enumerate(ref_masks):  # [rows, span] per request
        for j in range(rows):
            a = set(positions[rows * r + j][positions[rows * r + j] >= 0].tolist())
            b = set(torch.nonzero(mask[j]).flatten().tolist())
            agree += len(a & b)
            total += len(b)
    assert agree / total > 0.97
    # consumer: only the source's candidates are scored; the oracle gets the op's own candidate set
    q2 = _qdq(torch.randn_like(q.float()).bfloat16())
    cargs = (q2, w, pos, rid, pool, table, ratio, TOPK, mp)
    picks, _ = csa2_indexer_topk_decode(*cargs, cand, None)
    cref, _ = csa2_indexer_topk_decode.reference(*cargs, cand, None)
    span = mp
    c_len = (pos.long() + 1) // ratio
    with true_fp32_matmul():
        check_consumer_picks(picks, q2, w, rid, pool, table, ratio, TOPK, positions, c_len, span)
        check_consumer_picks(cref, q2, w, rid, pool, table, ratio, TOPK, positions, c_len, span)


@SM103
@pytest.mark.parametrize(
    "cell",
    csa2_indexer_topk_prefill.CELLS,
    ids=[c.why[:44] for c in csa2_indexer_topk_prefill.CELLS],
)
def test_prefill_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_indexer_topk_prefill)
    s = cell.spec
    ratio, hist, n, tile = s["ratio"], s["hist"], s["n"], s["tile"]
    pool, table = request_index_pools(ratio, [hist + n], seed=9)
    pos = torch.arange(hist, hist + n, device=DEV, dtype=torch.int32)
    rid = torch.zeros(n, dtype=torch.long, device=DEV)
    q = _qdq(torch.randn(n, HEADS, 128, device=DEV).bfloat16())
    w = torch.rand(n, HEADS, device=DEV) * 0.1
    span = -(-(hist + n) // ratio)
    mp = -(-span // 8) * 8
    want = (8, 50)
    desc = None
    if s.get(
        "desc"
    ):  # as the dep2 target calls it: the table cut to the columns the span reaches, the step's descriptors
        table = table[:, : -(-(hist + n) // 128)]
        desc = csa2_indexer_descriptors(table, rid, ((pos.long() + 1) // ratio).contiguous(), ratio)
    args = (q, w, pos, rid, pool, table, ratio, TOPK, mp)
    det = dict(deterministic=True) if s.get("deterministic") else {}
    with validating(csa2_indexer_topk_prefill):
        got, cand = csa2_indexer_topk_prefill(*args, None, want, tile, desc, **det)
    if det:
        assert torch.equal(got, csa2_indexer_topk_prefill(*args, None, want, tile, desc, **det)[0])
    ref, _ = csa2_indexer_topk_prefill.reference(*args, None, want, tile, desc)
    k = min(got.shape[1], ref.shape[1])
    assert overlap(got[:, :k], ref[:, :k]) > 0.97
    # a consumer layer over the source's candidates, tile by tile
    q2 = _qdq(torch.randn_like(q.float()).bfloat16())
    picks, _ = csa2_indexer_topk_prefill(
        q2, w, pos, rid, pool, table, ratio, TOPK, mp, cand, None, tile, desc
    )
    c_len = (pos.long() + 1) // ratio
    with true_fp32_matmul():
        check_consumer_picks(picks, q2, w, rid, pool, table, ratio, TOPK, cand[0], c_len, mp)


@SM103
def test_paged_prefill_respects_logits_budget(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention import (
        csa2_indexer_decode,
    )

    pool, table, pos, rid, q, w = _inputs(1, [range(256, 289)], [289])
    args = (q, w, pos, rid, pool, table, 1, TOPK, 296)
    reference, candidates = csa2_indexer_topk_prefill(*args, want_cand=(8, 16))
    tile_rows = []

    def track_tile(q, w, *args, **kwargs):
        tile_rows.append(w.shape[0])
        return csa2_indexer_topk_decode(q, w, *args, **kwargs)

    monkeypatch.setattr(csa2_indexer_decode, "csa2_indexer_topk_decode", track_tile)
    tiled, _ = csa2_indexer_topk_prefill(*args, logits_budget=32 * 296)
    assert sum(tile_rows) == len(pos) and max(tile_rows) <= 16
    assert torch.equal(tiled, reference)
    tile_rows.clear()
    csa2_indexer_topk_prefill(*args, cand_in=candidates, logits_budget=32 * 296)
    assert tile_rows == [len(pos)]


@SM103
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("gvr", [False, True])
def test_deepgemm_masked_table_replaces_the_mask_launch(ratio, gvr):
    """Attention TP (the built-in `_deepgemm_page_mask` and TP selection chain): with the descriptors' DeepGEMM-masked
    table the paged logits score the unallocated pages -inf themselves; the picks are those of the mask launch
    (`mask_unmapped`), bit for bit, and none lands on an unallocated page. One request of six draft rows (tep8
    decode), pages unmapped inside its visible range."""
    lens = [2600 * ratio]
    pp = [[lens[0] - 6 + j for j in range(6)]]
    pool, table, pos, rid, q, w = _inputs(ratio, pp, lens, seed=3)
    table = table.clone()
    table[0, 2:9:3] = -1  # unallocated pages below the visible length
    if gvr:
        # A zero score from an unmapped page would outrank negative scores from live keys.
        w = -w
    mp = lens[0] // ratio + 8
    visible = ((pos.long() + 1) // ratio).contiguous()
    full = csa2_indexer_descriptors(table, rid.long().contiguous(), visible, ratio, masked=True)
    desc, masked = full[:4], full[4]
    args = (q, w, pos, rid, pool, table, ratio, 512, mp, None, None, desc, gvr)
    kw = dict(mask_unmapped=True, tp_chain=gvr, rows_per_request=6)
    with validating(csa2_indexer_topk_decode):
        got, _ = csa2_indexer_topk_decode(*args, masked_blocks=masked, **kw)
    ref, _ = csa2_indexer_topk_decode(*args, **kw)
    assert torch.equal(got, ref)
    rpp = 128 // ratio
    unmapped = {int(p) for p in torch.nonzero(table[0] < 0).flatten().tolist()}
    picked_pages = {int(c) // rpp for c in got[got >= 0].tolist()}
    assert not (picked_pages & unmapped), "a pick on an unallocated page"
    assert (got >= 0).sum() > 0


def _descriptor_inputs(spec, gen):
    nreq, rows, pages, ratio = spec["nreq"], spec["rows"], spec["pages"], spec["ratio"]
    table = (
        torch.randperm(nreq * pages + 5, generator=gen, device=DEV)[: nreq * pages]
        .view(nreq, pages)
        .int()
    )
    table = torch.where(
        torch.rand(nreq, pages, generator=gen, device=DEV) < spec["unmapped"], -1, table
    ).int()
    pos = torch.randint(
        0, pages * (128 // ratio) * ratio, (nreq * rows,), generator=gen, device=DEV
    )
    rid = torch.arange(nreq, device=DEV).repeat_interleave(rows)
    if spec.get("stray"):
        rid[-3:] = nreq + 3  # rows whose request is outside the table
    return table.contiguous(), rid, ((pos + 1) // ratio).long(), ratio, spec.get("masked", False)


@SM103
@pytest.mark.parametrize(
    "cell", csa2_indexer_descriptors.CELLS, ids=[c.why[:48] for c in csa2_indexer_descriptors.CELLS]
)
def test_indexer_descriptors_cells(cell, certifying):  # noqa: F811
    certifying(csa2_indexer_descriptors)
    args = _descriptor_inputs(cell.spec, gen_for(cell))
    with validating(csa2_indexer_descriptors):
        got = csa2_indexer_descriptors(*args)
    ref = csa2_indexer_descriptors.reference(*args)
    assert len(got) == len(ref) == (5 if cell.spec.get("masked") else 4)
    for name, g, r in zip(("blocks", "context", "visible", "valid", "masked_blocks"), got, ref):
        assert g.shape == r.shape and g.dtype == r.dtype, (name, g.shape, r.shape, g.dtype, r.dtype)
        assert torch.equal(g, r), name
    assert not got[3].all() or cell.spec["unmapped"] == 0, "the cell must exercise unmapped pages"


@SM103
@pytest.mark.parametrize(
    "cell", csa2_consumer_schedule.CELLS, ids=[c.why[:48] for c in csa2_consumer_schedule.CELLS]
)
def test_consumer_schedule_cells(cell, certifying):  # noqa: F811
    certifying(csa2_consumer_schedule)
    s, gen = cell.spec, gen_for(cell)
    n, nb, pages = s["n"], s["blocks"], s["pages"]
    blocks = (
        torch.randperm(4 * pages * n, generator=gen, device=DEV)[: n * pages]
        .view(n, pages)
        .to(torch.int32)
        .contiguous()
    )
    counts = torch.randint(1, nb + 1, (n,), generator=gen, device=DEV, dtype=torch.int32)
    ids = torch.randint(0, pages * 8, (n, nb), generator=gen, device=DEV, dtype=torch.int32)
    got = csa2_consumer_schedule(counts, blocks, ids)
    ref = csa2_consumer_schedule.reference(counts, blocks, ids)
    assert got.shape == ref.shape and got.dtype == ref.dtype and got.device == ref.device


@SM103
@pytest.mark.parametrize(
    "cell",
    [c for c in csa2_indexer_topk_decode.CELLS if c.spec["cand"] and not c.spec.get("k4")],
    ids=lambda c: c.why[:44],
)
def test_side_publication_and_shared_schedule(cell):
    s = cell.spec
    (pool, table, pos, rid, q, w), mp = _decode_cell(s)
    ratio = s["ratio"]
    desc = csa2_indexer_descriptors(
        table, rid.long().contiguous(), ((pos.long() + 1) // ratio).contiguous(), ratio
    )
    args = (q, w, pos, rid, pool, table, ratio, TOPK, mp)
    plain, pcand = csa2_indexer_topk_decode(*args, None, (8, 40), desc)
    side, done = torch.cuda.Stream(), torch.cuda.Event()
    got, cand = csa2_indexer_topk_decode(
        *args, None, (8, 40), desc, publish_stream=side, publish_done=done
    )
    torch.cuda.current_stream().wait_event(done)
    assert torch.equal(got, plain) and all(torch.equal(a, b) for a, b in zip(cand, pcand))
    q2 = q.flip(0).contiguous()
    cargs = (q2, w, pos, rid, pool, table, ratio, TOPK, mp)
    ref, _ = csa2_indexer_topk_decode(*cargs, cand, None, desc)
    sched = csa2_consumer_schedule(cand[2].reshape(-1), desc[0], cand[1])
    for _ in range(2):  # two consumer layers sharing the step's schedule
        picks, _ = csa2_indexer_topk_decode(*cargs, cand, None, desc, cand_sched=sched)
        assert torch.equal(picks, ref)
