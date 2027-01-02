# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the csa2_indexer_candidates entries, driven on the logits the indexer scores.

`publish_candidates` (block maxima -> top blocks -> expanded positions) is gated on its position set
against `csa2_candidate_blocks` over the same logits: at least 97% of the reference's kept positions
are in the op's set (blocks with equal maxima may be chosen differently). `consume_candidates` (sparse
FP4 logits over those positions -> top-k) is gated on the score band of `check_consumer_picks`: the
kernel returns bf16 scores and takes bf16 head weights.
"""

import pytest
import torch
from _v41_util import DEV, IS_SM103, check_consumer_picks, request_index_pools

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

__extra_import_path__ = ["../../../.."]
from _precision import true_fp32_matmul  # noqa: E402
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention import (
    csa2_indexer_candidates as consume_candidates_mod,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_candidates import (  # noqa: E501
    consume_candidates,
    publish_candidates,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_decode import (  # noqa: E501
    _logits,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E501
    csa2_pack_rows,
    csa2_unpack_rows,
)

pytestmark = pytest.mark.skipif(
    not IS_SM103, reason="the sparse FP4 MQA-logits kernel is certified on sm_103 only"
)
HEADS, TOPK = 32, 64


def _qdq(q):
    return csa2_unpack_rows(csa2_pack_rows(q.reshape(-1, 128), "index"), "index", q.dtype).view_as(
        q
    )


def _setup(spec):
    """Pool, rows and the layer's logits of one cell: `nreq` requests of `rows` trailing positions
    (generation) or one request's `n`-row chunk after `hist` tokens (context)."""
    ratio = spec["ratio"]
    if "nreq" in spec:
        lens = [spec.get("hist", 2500) + 101 * i for i in range(spec["nreq"])]
        pp = [[ln - spec["rows"] + j for j in range(spec["rows"])] for ln in lens]
    else:
        lens = [spec["hist"] + spec["n"]]
        pp = [list(range(spec["hist"], spec["hist"] + spec["n"]))]
    pool, table = request_index_pools(ratio, lens, seed=5)
    pos = torch.tensor([p for ps in pp for p in ps], device=DEV, dtype=torch.int32)
    rid = torch.tensor([r for r, ps in enumerate(pp) for _ in ps], device=DEV)
    q = _qdq(torch.randn(len(pos), HEADS, 128, device=DEV).bfloat16())
    w = torch.rand(len(pos), HEADS, device=DEV) * 0.1
    c_len = ((pos.long() + 1) // ratio).clamp(min=0).to(torch.int32)
    span = max(lens) // ratio + 8
    width = min(table.shape[1] * (128 // ratio), -(-span // 8) * 8)
    logits = _logits(q, w, c_len.clamp(min=1), pool, table, rid, ratio, width)
    return dict(
        pool=pool, table=table, pos=pos, rid=rid, q=q, w=w, c_len=c_len, width=width, logits=logits
    )


@pytest.mark.parametrize(
    "cell", publish_candidates.CELLS, ids=[c.why[:44] for c in publish_candidates.CELLS]
)
def test_publish_certified_cells(cell, certifying):  # noqa: F811
    certifying(publish_candidates)
    s = cell.spec
    c = _setup(s)
    args = (c["logits"], c["table"], c["rid"], s["ratio"], c["c_len"], s["block"], s["blocks"])
    kw = dict(decode_topk=s.get("decode_topk", False), deterministic=s.get("deterministic", False))
    positions, ids, counts = publish_candidates(*args, **kw)
    if kw["deterministic"]:  # the TP replicas' build publishes the same bits on every call
        for a, b in zip((positions, ids, counts), publish_candidates(*args, **kw)):
            assert torch.equal(a, b)
    mask = publish_candidates.reference(*args)
    n, width = mask.shape
    assert positions.dtype == ids.dtype == counts.dtype == torch.int32
    assert (
        positions.shape[0] == n
        and ids.shape == (n, positions.shape[1] // 8)
        and counts.shape == (n, 1)
    )
    # ascending, -1 padded
    live = positions >= 0
    assert bool((live[:, :-1] | ~live[:, 1:]).all()), "valid positions come first"
    kept = torch.zeros(n, width + 1, dtype=torch.bool, device=DEV)
    kept.scatter_(1, torch.where(live, positions.long(), width), torch.ones_like(live))
    kept = kept[:, :width]
    assert (mask & kept).sum() / mask.sum() > 0.97
    assert bool((counts >= 0).all() and (counts <= positions.shape[1]).all())


@pytest.mark.parametrize(
    "cell", consume_candidates.CELLS, ids=[c.why[:44] for c in consume_candidates.CELLS]
)
def test_consume_certified_cells(cell, certifying):  # noqa: F811
    s = cell.spec
    if s.get("warp_counts") and not get_env_enable_pdl():
        pytest.skip("the warp-count select is a hoisted PDL launch")
    certifying(consume_candidates)
    c = _setup(s)
    det = dict(deterministic=True) if s.get("deterministic") else {}
    cand = publish_candidates(
        c["logits"], c["table"], c["rid"], s["ratio"], c["c_len"], s["block"], s["blocks"], **det
    )
    q2 = _qdq(torch.randn_like(c["q"].float()).bfloat16())
    topk = s.get("topk", TOPK)
    args = (q2, c["w"], c["rid"], c["pool"], c["table"], s["ratio"], topk, cand, c["c_len"])
    form = dict(warp_counts=True, pdl_hoist=True) if s.get("warp_counts") else {}
    got = consume_candidates(*args, **det, **form)
    if form:  # the warp-vote key counts: the plain hoisted select's picks
        assert torch.equal(got, consume_candidates(*args, pdl_hoist=True, **det))
    if det:  # the TP replicas' build: the same picks on every call, in the one-launch and the two-launch form
        assert torch.equal(got, consume_candidates(*args, **det))
        two = consume_candidates(*args, fused=False, **det)
        assert torch.equal(two, consume_candidates(*args, fused=False, **det))
    ref = consume_candidates.reference(*args)
    assert got.dtype == torch.int32 and got.shape == ref.shape
    with true_fp32_matmul():
        for picks in (got, ref):
            check_consumer_picks(
                picks,
                q2,
                c["w"],
                c["rid"],
                c["pool"],
                c["table"],
                s["ratio"],
                topk,
                cand[0],
                c["c_len"],
                c["width"],
            )


@pytest.mark.parametrize(
    "cell", consume_candidates_mod.prefetch_candidates.CELLS, ids=lambda c: c.why[:44]
)
def test_prefetch_cells(cell, certifying):  # noqa: F811
    """The L2 prefetch of the published candidates' index rows reads only: every operand is unchanged, eager and
    replayed from a CUDA graph."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_descriptors import (  # noqa: E501
        csa2_indexer_descriptors,
    )

    prefetch = consume_candidates_mod.prefetch_candidates
    certifying(prefetch)
    s = cell.spec
    c = _setup(s)
    cand = publish_candidates(
        c["logits"], c["table"], c["rid"], s["ratio"], c["c_len"], s["block"], s["blocks"]
    )
    visible = ((c["pos"].long() + 1) // s["ratio"]).contiguous()
    blocks = csa2_indexer_descriptors(
        c["table"], c["rid"].long().contiguous(), visible, s["ratio"]
    )[0]
    before = [t.clone() for t in (c["pool"], blocks, *cand)]
    assert prefetch(c["pool"], blocks, cand) is None
    assert prefetch.reference(c["pool"], blocks, cand) is None
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        prefetch(c["pool"], blocks, cand)
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize()
    for a, b in zip(before, (c["pool"], blocks, *cand)):
        assert torch.equal(a, b)
