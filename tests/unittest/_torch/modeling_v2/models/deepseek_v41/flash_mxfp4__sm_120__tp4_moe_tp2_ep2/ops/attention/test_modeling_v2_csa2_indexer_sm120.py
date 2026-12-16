# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for `csa2_indexer_sm120` (the SM120 indexer: packed prefixes, dense FP4 MQA logits, CUDA radix Top-K; the
candidate source's block publication and a candidate consumer's selection among it) against the dense fp32 oracle.

The logits kernel accumulates in its own order, so the gate is the family indexer entries' one: the unreachable (-1)
picks agree exactly and more than 97% of the reference's picks are in the op's set. The candidate source's
publication is gated on its counts (exact: the newest block is always in and the rest are full blocks) and on its
position set (97%); a consumer over the op's own publication on its picks, the same way.
"""

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, overlap, request_index_pools  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.attention.csa2_indexer_sm120 import (  # noqa: E501
    csa2_indexer_decode_plan,
    csa2_indexer_sm120,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_packed import (  # noqa: E501
    csa2_indexer_plan,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E501
    csa2_pack_rows,
    csa2_unpack_rows,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the SM120 FP4 MQA-logits path",
)
HEADS, TOPK = 32, 512  # index_n_heads, index_topk
WANT = (8, 2048)  # candidate_block_size, candidate_topk_blocks
CTX_MAX_SEQ = 1 << 17  # a context chunk's pieces are as wide as its spans
DEC_MAX_SEQ = 8192  # a generation step's pieces are the position bound wide
BUDGET = 1 << 30


def _qdq(q):
    flat = csa2_pack_rows(q.reshape(-1, 128), "index")
    return csa2_unpack_rows(flat, "index", q.dtype).view_as(q)


def _step(spec, seed):
    """A step of requests `(history, rows)`: index pool and table, the rows' queries, weights and visible lengths,
    and the step's plan (a generation step's static one with `decode`)."""
    ratio, reqs = spec["ratio"], spec["reqs"]
    pool, table = request_index_pools(ratio, [h + n for h, n in reqs], seed)
    if spec.get("hole"):
        table = table.clone()
        table[0, 3] = -1  # request 0's positions 3 * rpp .. 4 * rpp - 1 have no page
    pos = torch.cat([torch.arange(h, h + n, dtype=torch.int32) for h, n in reqs]).to(DEV)
    q = _qdq(torch.randn(len(pos), HEADS, 128, device=DEV).bfloat16())
    w = torch.rand(len(pos), HEADS, device=DEV) * 0.1
    vis = ((pos.long() + 1) // ratio).contiguous()
    if spec.get("decode"):
        mp = DEC_MAX_SEQ // ratio
        plan = csa2_indexer_decode_plan([n for _, n in reqs], ratio, mp, BUDGET, DEV)
    else:
        mp = CTX_MAX_SEQ // ratio
        segs, t = [], 0
        for r, (h, n) in enumerate(reqs):
            segs.append((t, t + n, r, h + n))
            t += n
        plan = csa2_indexer_plan(segs, ratio, mp, spec.get("budget", BUDGET), DEV)
    return q, w, vis, pool, table, ratio, TOPK, plan, mp


def _gate(got, ref):
    assert got.shape == ref.shape and got.dtype == torch.int32
    assert torch.equal(got < 0, ref < 0), "the unreachable picks agree"
    assert overlap(got, ref) > 0.97


@pytest.mark.parametrize(
    "cell", csa2_indexer_sm120.CELLS, ids=[c.why[:44] for c in csa2_indexer_sm120.CELLS]
)
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_indexer_sm120)
    s = cell.spec
    args = _step(s, cell.seed_base() % 1000)
    want = WANT if s.get("cand") else None
    got, pub = csa2_indexer_sm120(*args, want)
    ref, ref_pub = csa2_indexer_sm120.reference(*args, want)
    _gate(got, ref)
    if s.get("hole"):  # rows of request 0 never pick a position without a page
        rpp = 128 // s["ratio"]
        first = got[: s["reqs"][0][1]]
        assert not bool(((first >= 3 * rpp) & (first < 4 * rpp)).any())
    if want is None:
        assert pub is None
        return
    assert torch.equal(pub[2], ref_pub[2]), "the candidate counts agree"
    assert overlap(pub[0], ref_pub[0]) > 0.97
    # a consumer (layer 24) of this publication: other queries, the source's candidates
    q2 = _qdq(torch.randn_like(args[0].float()).bfloat16())
    args2 = (q2, *args[1:])
    got2, none = csa2_indexer_sm120(*args2, None, pub)
    ref2, _ = csa2_indexer_sm120.reference(*args2, None, pub)
    assert none is None
    _gate(got2, ref2)
    span = int(args[2].max()) + 1
    member = torch.zeros(got2.shape[0], span + 1, dtype=torch.bool, device=DEV)
    cands = pub[0].long()
    member.scatter_(1, torch.where(cands >= 0, cands, span), True)
    hit = member.gather(1, got2.long().clamp(min=0))
    assert bool((hit | (got2 < 0)).all()), "a consumer picks among its source's candidates"
