# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two attention replicas of the TP16 layout (`ModelingV2Core.attn_mapping` of the tep8 target on SM103 and the
tep16 target on SM107, ranks 0-7 and 8-15) must pick the same indexer keys from the same scores."""

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

LIMITS = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.limits"
sys.path.insert(0, str(Path(__file__).resolve().parent))  # _v41_util (GPU cases only)


@pytest.fixture
def _mpi_mapping():
    # TP replicas require MPI (`MappingBase(_tp_replica=True)`); the mapping itself needs no MPI world here
    with patch("tensorrt_llm.mapping.mpi_disabled", return_value=False):
        yield


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "root_moe", [dict(moe_tp_size=8, moe_ep_size=2), dict(moe_tp_size=4, moe_ep_size=4)]
)
def test_tp16_replicas_select_deterministically(_mpi_mapping, root_moe):
    from tensorrt_llm.mapping import Mapping

    replica_deterministic_select = importlib.import_module(LIMITS).replica_deterministic_select
    for rank in range(16):
        root = Mapping(world_size=16, rank=rank, gpus_per_node=4, tp_size=16, **root_moe)
        # what `ModelingV2Core.__init__` builds at tp 16
        attn = root.split_tp_replicas(2, moe_tp_size=4, moe_ep_size=2)
        assert attn.pp_rank == rank // 8 and attn.tp_size == 8
        # rank r and r + 8 hold the same shard (attention heads, LM-head vocab columns, draft): the same TP rank
        assert attn.tp_rank == rank % 8
        assert replica_deterministic_select(attn), (
            f"rank {rank}: a TP replica must select deterministically"
        )
        assert not replica_deterministic_select(root), "the TP16 group itself is one group"


# ---- GPU: the deterministic builds on all-tie rows ----------------------------------------------------------------
# MV2-EXCEPTION(unit-test): the TP16 replicas must pick the same keys from tied scores; the selectors keep the lowest
# columns, an order the ops' references (a dense top-k returning any tied key) leave open, so the cases stay here
_SM100_FAMILY = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10
_gpu = pytest.mark.skipif(
    not _SM100_FAMILY, reason="the GVR / radix selectors run on the SM100 family"
)
TOPK = 512  # the checkpoint's index_topk: the self-sampling engine's 512 / 1024 / 2048 picks


def _all_tie_step(ratio: int, keys: int, rows: int, heads: int = 64):
    """One request of `rows` trailing positions over `keys` compressed keys, zero head weights: every reachable key
    scores exactly 0, so the k-th score is tied with every key."""
    from _v41_util import DEV, request_index_pools

    length = keys * ratio
    pool, table = request_index_pools(ratio, [length], seed=11)
    pos = torch.arange(length - rows, length, device=DEV, dtype=torch.int32)
    rid = torch.zeros(rows, dtype=torch.long, device=DEV)
    q = torch.randn(rows, heads, 128, device=DEV).bfloat16()
    w = torch.zeros(rows, heads, device=DEV)
    return pool, table, pos, rid, q, w


def _lowest(pos: torch.Tensor, ratio: int, k: int) -> torch.Tensor:
    """The deterministic picks of an all-tie row: its lowest `k` reachable columns, ascending, -1 padded."""
    out = torch.full((pos.shape[0], k), -1, dtype=torch.int32, device=pos.device)
    for r, p in enumerate(((pos.long() + 1) // ratio).tolist()):
        n = min(k, p)
        out[r, :n] = torch.arange(n, dtype=torch.int32, device=pos.device)
    return out


@_gpu
@pytest.mark.parametrize("heuristic", [True, False])
@pytest.mark.parametrize("keys", [3000, 60000, 315000])
@pytest.mark.parametrize("heads", [64, 32])
@pytest.mark.parametrize("ratio", [1, 2])
def test_decode_gvr_tp_chain_picks_lowest_columns(ratio, heads, keys, heuristic):
    """The LL decode step of a replica: one request, six rows (token + five drafts), the attention-TP GVR chain, with or
    without `enable_heuristic_topk`."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_decode import (
        csa2_indexer_topk_decode,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_descriptors import (
        csa2_indexer_descriptors,
    )

    pool, table, pos, rid, q, w = _all_tie_step(ratio, keys=keys, rows=6, heads=heads)
    width = keys + 8
    if keys > 3000:
        width = 204800 if keys < 204800 else 409600
        rpp = 128 // ratio  # the table's later pages lie past every row's visible length
        table = torch.cat([table, table[:, -1:].expand(1, width // rpp - table.shape[1])], 1)
    desc = csa2_indexer_descriptors(table, rid, ((pos.long() + 1) // ratio).contiguous(), ratio)
    args = (q, w, pos, rid, pool, table, ratio, TOPK, width, None, None, desc, heuristic)
    kw = dict(rows_per_request=6, mask_unmapped=True, tp_chain=True, deterministic=True)
    first, _ = csa2_indexer_topk_decode(*args, **kw)
    for _ in range(4):
        again, _ = csa2_indexer_topk_decode(*args, **kw)
        assert torch.equal(again, first), "the deterministic build repeats its picks bit for bit"
    assert torch.equal(first, _lowest(pos, ratio, first.shape[1])), (
        "ties are admitted lowest column first"
    )


@_gpu
@pytest.mark.parametrize(
    "keys", [3000, 9500]
)  # the narrow radix selector, then the wide GVR selector
def test_context_rows_pick_lowest_columns(keys):
    """A replica's context rows (`csa2_indexer_topk_prefill`, a candidate consumer's chunk form): every row ties."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_decode import (
        csa2_indexer_topk_prefill,
    )

    ratio, rows = 1, 64
    pool, table, pos, rid, q, w = _all_tie_step(ratio, keys=keys, rows=rows)
    width = -(-keys // 8) * 8
    args = (q, w, pos, rid, pool, table, ratio, TOPK, width)
    first, _ = csa2_indexer_topk_prefill(*args, tile=32, heuristic=True, deterministic=True)
    for _ in range(3):
        again, _ = csa2_indexer_topk_prefill(*args, tile=32, heuristic=True, deterministic=True)
        assert torch.equal(again, first)
    assert torch.equal(first, _lowest(pos, ratio, first.shape[1]))


@_gpu
@pytest.mark.parametrize("heads", [64, 32])
@pytest.mark.parametrize(
    "keys", [3000, 20000]
)  # every block kept (a GSM8K history) / 2048 of 2500 blocks kept
def test_candidate_source_and_consumer_select_alike(keys, heads):
    """On all-tie scores the LL step's candidate source (layer 20) and a consumer reading it give the same bits on every
    call; the source picks the lowest columns."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_decode import (
        csa2_indexer_topk_decode,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_descriptors import (
        csa2_indexer_descriptors,
    )

    ratio, rows = 1, 6
    pool, table, pos, rid, q, w = _all_tie_step(ratio, keys=keys, rows=rows, heads=heads)
    desc = csa2_indexer_descriptors(table, rid, ((pos.long() + 1) // ratio).contiguous(), ratio)
    src = (q, w, pos, rid, pool, table, ratio, TOPK, keys + 8, None, (8, 2048), desc, True)
    kw = dict(
        rows_per_request=rows,
        mask_unmapped=True,
        cand_decode_topk=True,
        tp_chain=True,
        deterministic=True,
    )
    picks, cands = csa2_indexer_topk_decode(*src, **kw)
    for _ in range(3):
        p2, c2 = csa2_indexer_topk_decode(*src, **kw)
        assert torch.equal(p2, picks) and all(torch.equal(a, b) for a, b in zip(c2, cands))
    assert torch.equal(picks, _lowest(pos, ratio, picks.shape[1]))
    cons = (q, w.bfloat16(), pos, rid, pool, table, ratio, TOPK, keys + 8, cands, None, desc, True)
    first, _ = csa2_indexer_topk_decode(
        *cons, rows_per_request=rows, tp_chain=True, deterministic=True
    )
    for _ in range(3):
        again, _ = csa2_indexer_topk_decode(
            *cons, rows_per_request=rows, tp_chain=True, deterministic=True
        )
        assert torch.equal(again, first), "the consumer repeats its picks bit for bit"


# ---- GPU: the packed context selector at the served shapes, on exact pair ties ---------------------------------------
def _paired_tie_context(ratio: int, rows: int, heads: int = 32, seed: int = 5):
    """One request's first context chunk of `rows` uncached tokens whose index keys come in identical pairs, so a pair
    can straddle the k-th score; returns the selector's arguments."""
    from _v41_util import DEV

    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (
        csa2_pack_rows,
        csa2_unpack_rows,
    )
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rows_io import (
        csa2_row_addr,
        csa2_scatter_rows_footer,
    )

    g = torch.Generator(device=DEV).manual_seed(seed)
    rpp = 128 // ratio
    nkeys = rows // ratio + 1
    nb = nkeys // rpp + 2
    pool = torch.zeros(nb + 2, rpp, 68, dtype=torch.uint8, device=DEV)
    table = torch.arange(nb, dtype=torch.int32, device=DEV).view(1, nb).flip(1) + 1
    keys = torch.randn(nkeys, 128, device=DEV, generator=g)
    keys[1::2] = keys[0 : nkeys - 1 : 2][: keys[1::2].shape[0]]
    at = torch.arange(nkeys, device=DEV)
    addr = csa2_row_addr(table, torch.zeros_like(at), at, rpp)
    csa2_scatter_rows_footer(
        pool, addr, csa2_pack_rows(keys, "index"), torch.ones_like(addr, dtype=torch.bool)
    )
    pos = torch.arange(rows, dtype=torch.int32, device=DEV)
    q = torch.randn(rows, heads, 128, device=DEV, generator=g).bfloat16()
    q = csa2_unpack_rows(csa2_pack_rows(q.reshape(-1, 128), "index"), "index", q.dtype).view_as(q)
    w = torch.rand(rows, heads, device=DEV, generator=g) * 0.1
    vis = ((pos.long() + 1) // ratio).contiguous()
    return q, w, vis, pool, table, [(0, rows, 0, rows)]


def paired_tie_violations(picks: torch.Tensor, vis: torch.Tensor):
    """Over the rows' picks (key positions, -1 padded): (pairs straddling the selection, straddles that took the higher
    key). Under the lowest-column tie rule a straddling pair always keeps its lower key, so the second count is 0."""
    sel = torch.zeros(picks.shape[0], int(vis.max()) + 2, dtype=torch.bool, device=picks.device)
    live = picks >= 0
    sel.scatter_(1, torch.where(live, picks.long(), sel.shape[1] - 1), live)
    npair = (sel.shape[1] - 1) // 2
    lo, hi = sel[:, 0 : 2 * npair : 2], sel[:, 1 : 2 * npair : 2]
    both_visible = (torch.arange(npair, device=picks.device) * 2 + 1).view(1, -1) < vis.view(-1, 1)
    straddle = (lo ^ hi) & both_visible
    return int(straddle.sum()), int((straddle & hi).sum())


@_gpu
@pytest.mark.parametrize(
    "ratio, rows, source",
    [
        (2, 1426, False),
        (1, 1215, True),
    ],  # the served splits: layer 2 (ratio 2) and layer 20 (ratio 1, the source)
    ids=["ratio2-1426rows", "ratio1-1215rows-source"],
)
def test_packed_context_selection_keeps_the_lower_tied_key(ratio, rows, source):
    """The replica step's packed context selector keeps the lower key of every straddling tied pair, and repeated calls
    give the same bits."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_indexer_packed import (
        csa2_indexer_plan,
        csa2_indexer_topk_packed,
    )

    q, w, vis, pool, table, segs = _paired_tie_context(ratio, rows)
    mp = (1 << 17) // ratio
    plan = csa2_indexer_plan(segs, ratio, mp, 1 << 30, q.device)
    want = (8, 2048) if source else None
    args = (q, w, vis, pool, table, ratio, TOPK, plan, mp, want)
    picks, cands = csa2_indexer_topk_packed(*args, deterministic=True)
    straddles, higher = paired_tie_violations(picks, vis)
    assert straddles > 0, "the case must put tied pairs on the k-th boundary"
    assert higher == 0, f"{higher} of {straddles} straddling tied pairs kept the higher key"
    for _ in range(3):
        again, cands2 = csa2_indexer_topk_packed(*args, deterministic=True)
        assert torch.equal(again, picks)
        if source:
            assert all(torch.equal(a, b) for a, b in zip(cands2, cands))
