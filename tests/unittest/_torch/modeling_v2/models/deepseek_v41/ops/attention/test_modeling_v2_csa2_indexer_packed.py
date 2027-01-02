# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for `csa2_indexer_topk_packed` (stock's packed context indexer: prefix gather, non-paged FP4 MQA logits,
prefill top-k per row) and its host plan `csa2_indexer_plan`, against the dense per-request oracle.

The logits kernel accumulates in its own order, so the gate is the indexer entries' one: the unreachable (-1) picks
agree exactly and more than 97% of the reference's picks are in the op's set. The candidate source is gated on its
position set against the tiled `csa2_indexer_topk_prefill` publication (same 97%), and a consumer over the packed
candidates on the score band of `check_consumer_picks`.
"""

from unittest.mock import patch

import pytest
import torch
from _v41_util import (
    DEV,
    IS_SM103,
    check_consumer_picks,
    check_packed_topk_scores,
    overlap,
    request_index_pools,
)

__extra_import_path__ = ["../../../.."]
from _precision import true_fp32_matmul  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_decode import (  # noqa: E501
    csa2_indexer_topk_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_packed import (  # noqa: E501
    csa2_indexer_plan,
    csa2_indexer_topk_packed,
    gvr_v2_max_rows,
    reserve_gvr_v2_prefill,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (  # noqa: E501
    csa2_pack_rows,
    csa2_unpack_rows,
)

pytestmark = pytest.mark.skipif(
    not IS_SM103, reason="the FP4 MQA-logits kernels are certified on sm_103 only"
)
HEADS, TOPK, MAX_SEQ = 32, 512, 1 << 17  # 32 heads: the candidate consumer's sparse logits kernel
BUDGET = 1 << 30


def _qdq(q):
    return csa2_unpack_rows(csa2_pack_rows(q.reshape(-1, 128), "index"), "index", q.dtype).view_as(
        q
    )


def _step(ratio, reqs, seed=0):
    """A context step of requests `(history, rows)`: pool, table, row positions / requests, segments, queries."""
    lens = [h + n for h, n in reqs]
    pool, table = request_index_pools(ratio, lens, seed)
    pos = torch.cat([torch.arange(h, h + n, dtype=torch.int32) for h, n in reqs]).to(DEV)
    rid = torch.cat([torch.full((n,), r, dtype=torch.long) for r, (h, n) in enumerate(reqs)]).to(
        DEV
    )
    segs, t = [], 0
    for r, (h, n) in enumerate(reqs):
        segs.append((t, t + n, r, h + n))
        t += n
    q = _qdq(torch.randn(len(pos), HEADS, 128, device=DEV).bfloat16())
    w = torch.rand(len(pos), HEADS, device=DEV) * 0.1
    vis = ((pos.long() + 1) // ratio).contiguous()
    return pool, table, pos, rid, segs, q, w, vis


@pytest.mark.parametrize(
    "cell", csa2_indexer_topk_packed.CELLS, ids=[c.why[:44] for c in csa2_indexer_topk_packed.CELLS]
)
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_indexer_topk_packed)
    s = cell.spec
    ratio = s["ratio"]
    pool, table, pos, rid, segs, q, w, vis = _step(ratio, s["reqs"], seed=7)
    mp = MAX_SEQ // ratio
    plan = csa2_indexer_plan(segs, ratio, mp, s.get("budget", BUDGET), DEV)
    want = (8, 50) if s.get("cand") else None
    args = (q, w, vis, pool, table, ratio, TOPK, plan, mp, want)
    det = dict(deterministic=True) if s.get("deterministic") else {}
    ref = csa2_indexer_topk_packed.reference(*args)

    def check(workspace):
        with validating(csa2_indexer_topk_packed):
            got, cand = csa2_indexer_topk_packed(*args, fused_prefix=workspace, **det)
        if det:  # the TP replicas' build repeats its picks bit for bit
            assert torch.equal(
                got, csa2_indexer_topk_packed(*args, fused_prefix=workspace, **det)[0]
            )
        assert got.shape == ref.shape
        assert torch.equal(got < 0, ref < 0)
        assert overlap(got, ref) > 0.97
        if workspace is not None:
            assert cand is None
            assert (got >= 0).all() and (got < vis[:, None]).all()
            assert (got[:, 1:] > got[:, :-1]).all()
        return cand

    def check_workspace(rows: int, *, expect_fused: bool) -> None:
        workspace = reserve_gvr_v2_prefill(q.device, rows)
        try_topk = workspace.try_topk

        def checked_topk(*inputs: torch.Tensor) -> torch.Tensor | None:
            ids = try_topk(*inputs)
            assert (ids is not None) == expect_fused
            return ids

        with patch.object(workspace, "try_topk", side_effect=checked_topk) as attempt:
            check(workspace)
        attempt.assert_called_once()

    if s.get("fused_prefix"):
        check_workspace(len(q), expect_fused=True)
        # The dense selector must fill all 17 rows when the workspace refuses the group.
        check_workspace(8, expect_fused=False)
        return

    cand = check(None)
    if want is None:
        return
    # the candidates as the tiled path publishes them, and a consumer over the packed ones
    span = -(-max(sg[3] for sg in segs) // ratio)
    width = -(-span // 8) * 8
    _, tiled = csa2_indexer_topk_prefill(
        q, w, pos, rid, pool, table, ratio, TOPK, width, None, want, 1024
    )
    assert cand[0].shape == tiled[0].shape
    assert overlap(cand[0], tiled[0]) > 0.97
    q2 = _qdq(torch.randn_like(q.float()).bfloat16())
    picks, _ = csa2_indexer_topk_prefill(
        q2, w, pos, rid, pool, table, ratio, TOPK, width, cand, None, 1024
    )
    with true_fp32_matmul():
        check_consumer_picks(picks, q2, w, rid, pool, table, ratio, TOPK, cand[0], vis, width)


@pytest.mark.parametrize(("rows", "last_width"), [(17, 49160), (19, 49161)])
def test_fused_prefix_tiles(rows: int, last_width: int) -> None:
    """Equal and unequal prefix widths share one gather, with a causal limit per row."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import kernel
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rows_io import (
        csa2_row_addr,
        csa2_scatter_rows_footer,
    )

    pool, table, _, _, segs, q, w, vis = _step(2, [(98304, rows)], seed=9)
    q.fill_(1)
    w.fill_(1)
    key = torch.tensor([last_width - 1], device=DEV)
    address = csa2_row_addr(table, torch.zeros_like(key), key, 64)
    packed = csa2_pack_rows(torch.full((1, 128), 16.0, device=DEV), "index")
    csa2_scatter_rows_footer(pool, address, packed, torch.ones_like(key, dtype=torch.bool))
    plan = csa2_indexer_plan(segs, 2, MAX_SEQ // 2, 1 << 20, DEV)
    assert [g[2] for g in plan[0]] == [49160, last_width]
    workspace = reserve_gvr_v2_prefill(q.device, 16)
    args = (q, w, vis, pool, table, 2, TOPK, plan, MAX_SEQ // 2)
    with (
        patch.object(kernel, "gather_prefix_keys_", wraps=kernel.gather_prefix_keys_) as gather,
        patch.object(kernel, "mask_packed_logits_", wraps=kernel.mask_packed_logits_) as dense_mask,
    ):
        got, _ = csa2_indexer_topk_packed(*args, fused_prefix=workspace)
    gather.assert_called_once()
    dense_mask.assert_not_called()
    assert gather.call_args.args[6].data_ptr() == workspace.pool.inputs[3].data_ptr()
    assert gather.call_args.args[7].data_ptr() == workspace.pool.inputs[4].data_ptr()
    assert ((got == key).any(dim=1) == (vis > key)).all()
    assert (got >= 0).all() and (got < vis[:, None]).all()
    assert (got[:, 1:] > got[:, :-1]).all()
    with check_packed_topk_scores(got, vis):
        csa2_indexer_topk_packed(*args)


def test_fused_prefix_validation() -> None:
    """Only groups admitted by the fused selector require fully mapped pages."""
    assert gvr_v2_max_rows(32895, 524288, 1 << 29) == 11200
    assert gvr_v2_max_rows(8319, 131072, 1 << 29) == 8319
    assert gvr_v2_max_rows(32895, 524288, 1 << 30) == 32768
    pool, table, _, _, _, q, w, vis = _step(2, [(98176, 1024)], seed=11)
    workspace = reserve_gvr_v2_prefill(q.device, 32)
    # Use one dense two-piece group and split the rest into eligible groups.
    segs = [(0, 16, 0, 98192), (16, 32, 0, 98208), (32, 1024, 0, 99200)]
    plan = csa2_indexer_plan(segs, 2, MAX_SEQ // 2, 1572864, DEV)
    assert {g[5] - g[4] for g in plan[0]} == {1, 2}
    args = (q, w, vis, pool, table, 2, TOPK, plan, MAX_SEQ // 2)
    table[0, -1] = -1
    csa2_indexer_topk_packed.is_valid(*args, fused_prefix=workspace)
    for page in (-1, len(pool)):
        table[0, 0] = page
        with pytest.raises(AssertionError, match="unmapped fused prefix"):
            csa2_indexer_topk_packed.is_valid(*args, fused_prefix=workspace)


def test_unmapped_pages_are_never_picked():
    ratio = 1
    pool, table, pos, rid, segs, q, w, vis = _step(ratio, [(1000, 400)], seed=6)
    table = table.clone()
    table[0, 3] = -1  # positions 384..511 have no page
    mp = MAX_SEQ // ratio
    plan = csa2_indexer_plan(segs, ratio, mp, BUDGET, DEV)
    got, _ = csa2_indexer_topk_packed(q, w, vis, pool, table, ratio, TOPK, plan, mp)
    assert not bool(((got >= 384) & (got < 512)).any())
    ref = csa2_indexer_topk_packed.reference(q, w, vis, pool, table, ratio, TOPK, plan, mp)
    assert overlap(got, ref) > 0.97


def test_packed_plan_bounds_padded_storage():
    budget, width = 1 << 28, 128040
    groups, _ = csa2_indexer_plan([(0, 2097, 0, width * 4)], 4, width, budget, DEV)
    assert groups[0][0] == 0 and groups[-1][1] == 2097
    assert all(left[1] == right[0] for left, right in zip(groups, groups[1:]))
    assert all(
        -(-(stop - start) // 16) * 16 * (-(-cols // 256) * 256) <= budget
        for start, stop, cols, *_ in groups
    )


def test_rejections():
    pool, table, pos, rid, segs, q, w, vis = _step(1, [(200, 50)])
    plan = csa2_indexer_plan(segs, 1, MAX_SEQ, BUDGET, DEV)
    csa2_indexer_topk_packed.is_valid(q, w, vis, pool, table, 1, TOPK, plan, MAX_SEQ)
    with pytest.raises(AssertionError, match="covers"):
        csa2_indexer_topk_packed.is_valid(
            q[:10], w[:10], vis[:10], pool, table, 1, TOPK, plan, MAX_SEQ
        )
