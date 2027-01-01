# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The EP2 pull combine's ops on one GPU over local memory: the handshake, `moe_pull_ensure_zero`, `moe_pull_reduce`,
`moe_token_row_map` and `moe_pull_rows` against their references."""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.moe_pull_combine import (
    moe_pull_ensure_zero,
    moe_pull_handshake,
    moe_pull_reduce,
    moe_pull_rows,
    moe_pull_zero_region,
    moe_token_row_map,
)
from tensorrt_llm._torch.moe.fused_moe.communication.pull_combine import (
    PullCombineRegions,
    PullCombineSync,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10),
    reason="the dep2 targets' SM100-family GPUs",
)
_TIMEOUT_S = 5  # a handshake the test failed to arm traps instead of hanging


def _local_sync(rank: int, epoch: int) -> PullCombineSync:
    """The engine's handshake over local flags, this rank's own flag already raised past its next epoch (the peer's
    handshake, as this rank sees it)."""
    sync = PullCombineSync.__new__(PullCombineSync)
    sync._flags = torch.zeros(2, 256, dtype=torch.uint8, device=DEV)
    sync._ep_rank = rank
    sync._epoch = torch.full((1,), epoch, dtype=torch.int64, device=DEV)
    sync._flag(rank).fill_(epoch + 1)
    return sync


@pytest.mark.parametrize(
    "cell", moe_pull_handshake.CELLS, ids=[c.why[:44] for c in moe_pull_handshake.CELLS]
)
@pytest.mark.parametrize("rank", [0, 1])
def test_handshake_cells(cell, rank, certifying):  # noqa: F811
    certifying(moe_pull_handshake)
    epoch = cell.spec["epoch"]
    sync = _local_sync(rank, epoch)
    round_word = torch.tensor([41], dtype=torch.int32, device=DEV)
    want = round_word.clone()
    moe_pull_handshake.reference(sync, _TIMEOUT_S, want)
    moe_pull_handshake(sync, _TIMEOUT_S, round_word)
    torch.cuda.synchronize()
    assert torch.equal(round_word, want)
    assert int(sync._epoch) == epoch + 1
    assert int(sync._flag(1 - rank)) == epoch + 1, "the peer's flag carries this rank's epoch"
    # without a round word only the epoch and the flag move on
    sync._flag(rank).fill_(epoch + 2)
    sync.signal_wait(_TIMEOUT_S)
    torch.cuda.synchronize()
    assert int(sync._epoch) == epoch + 2 and int(round_word) == int(want)


def _local_regions(nbytes: int) -> PullCombineRegions:
    """The engine's second combine region and tags over local memory, filled with a nonzero byte."""
    regions = PullCombineRegions.__new__(PullCombineRegions)
    regions.nbytes = nbytes
    regions._regions = torch.full((2, nbytes), 7, dtype=torch.uint8, device=DEV)
    regions.zeroed = torch.zeros(2, dtype=torch.int64, device=DEV)
    regions._done = torch.zeros(2, dtype=torch.int32, device=DEV)
    return regions


@pytest.mark.parametrize(
    "cell", moe_pull_ensure_zero.CELLS, ids=[c.why[:44] for c in moe_pull_ensure_zero.CELLS]
)
@pytest.mark.parametrize("index", [0, 1])
def test_ensure_zero_cells(cell, index, certifying):  # noqa: F811
    certifying(moe_pull_ensure_zero)
    nbytes = 2 * cell.spec["rows"] * 5120 * 2
    tag = {"covers": nbytes, "none": 0, "short": nbytes // 2}[cell.spec["tag"]]
    got, want = _local_regions(nbytes + 4096), _local_regions(nbytes + 4096)
    for regions in (got, want):
        regions.zeroed[index] = tag
    moe_pull_ensure_zero(got, index, got.region(0)[:nbytes])
    moe_pull_ensure_zero.reference(want, index, want.region(0)[:nbytes])
    torch.cuda.synchronize()
    assert torch.equal(got._regions, want._regions)
    assert torch.equal(got.zeroed, want.zeroed) and int(got.zeroed[index]) == 0
    assert int(got._done[index]) == 0, "the program count is reset for the next launch"
    assert torch.all(got._regions[0, nbytes:] == 7), "bytes past the region are untouched"
    # a second call reads the cleared tag: the region is zeroed now
    got._regions.fill_(7)
    moe_pull_ensure_zero(got, index, got.region(0)[:nbytes])
    torch.cuda.synchronize()
    assert torch.count_nonzero(got._regions[0, :nbytes]) == 0


def _pull_inputs(s, gen, rank):
    n, rows, k, d = s["n"], s["rows"], s["top_k"], s["d"]
    own = (torch.randn(rows, d, generator=gen, device=DEV) * 0.5).bfloat16()
    peer = (torch.randn(rows, d, generator=gen, device=DEV) * 0.5).bfloat16()
    ranks = torch.randint(0, 2, (n, k), generator=gen, device=DEV, dtype=torch.int32)
    # at most one valid send index per (token, rank), as the dispatch writes them; some tokens go nowhere
    perm = torch.randperm(rows, generator=gen, device=DEV)[:n].int()
    idx = torch.full((n, k), -1, dtype=torch.int32, device=DEV)
    for target in (0, 1):
        first = (ranks == target).int().cumsum(1) == 1
        idx = torch.where(first & (ranks == target), perm[:, None], idx)
    idx[: max(1, n // 50)] = -1
    addend = (
        torch.randn(n, d, generator=gen, device=DEV).bfloat16() if s.get("addend", True) else None
    )
    return own, peer, ranks, idx, addend


@pytest.mark.parametrize(
    "cell", moe_pull_reduce.CELLS, ids=[c.why[:44] for c in moe_pull_reduce.CELLS]
)
@pytest.mark.parametrize("rank", [0, 1])
def test_pull_reduce_cells(cell, rank, certifying):  # noqa: F811
    certifying(moe_pull_reduce)
    s, gen = cell.spec, gen_for(cell, rank)
    own, peer, ranks, idx, addend = _pull_inputs(s, gen, rank)
    n, d = s["n"], s["d"]
    regions = []
    for _ in range(2):
        if "zero" in s:
            nbytes = (
                2 * s["zero"] * d * 2
            )  # the peer-sized combine region of a step of s["zero"] rows
            region = torch.full((nbytes + 64,), 7, dtype=torch.uint8, device=DEV)
            regions.append((region, region[:nbytes], torch.zeros(1, dtype=torch.int64, device=DEV)))
        else:
            regions.append((None, None, None))
    out = torch.empty(n, d, dtype=torch.bfloat16, device=DEV)
    got = moe_pull_reduce(own, peer, ranks, idx, rank, out, addend, regions[0][1], regions[0][2])
    want = moe_pull_reduce.reference(
        own, peer, ranks, idx, rank, torch.empty_like(out), addend, regions[1][1], regions[1][2]
    )
    torch.cuda.synchronize()
    assert got.data_ptr() == out.data_ptr()
    assert torch.equal(got, want)
    if "zero" in s:
        (region, zero, zeroed), (_, _, want_zeroed) = regions
        assert torch.count_nonzero(zero) == 0 and torch.all(region[zero.numel() :] == 7)
        assert int(zeroed) == int(want_zeroed) == zero.numel()


def _routes(tokens, rows, k, gen):
    """One rank's dispatch routes as the dispatch writes them: `[tokens, top_k]` target ranks and send indices, some
    slots sending nothing (-1)."""
    ranks = torch.randint(0, 2, (tokens, k), generator=gen, device=DEV, dtype=torch.int32)
    idx = torch.full((tokens, k), -1, dtype=torch.int32, device=DEV)
    for target in (0, 1):
        first = (ranks == target).int().cumsum(1) == 1
        slot = torch.randperm(rows, generator=gen, device=DEV)[:tokens].int()
        idx = torch.where(first & (ranks == target), slot[:, None], idx)
    idx[: max(1, tokens // 50)] = -1
    return ranks, idx


@pytest.mark.parametrize(
    "cell", moe_token_row_map.CELLS, ids=[c.why[:44] for c in moe_token_row_map.CELLS]
)
@pytest.mark.parametrize("rank", [0, 1])
def test_token_row_map_cells(cell, rank, certifying):  # noqa: F811
    certifying(moe_token_row_map)
    s, gen = cell.spec, gen_for(cell, rank)
    own = _routes(s["own"], s["rows"], s["top_k"], gen)
    peer = _routes(s["peer"], s["rows"], s["top_k"], gen)
    got = moe_token_row_map(own, peer, rank, s["rows"])
    want = moe_token_row_map.reference(own, peer, rank, s["rows"])
    torch.cuda.synchronize()
    reached = want >= 0
    assert reached.any()
    assert torch.equal(got[reached], want[reached]), (
        "every received row maps to its source token's row"
    )


def _token_rows(s, gen, rank):
    """The partials of `_pull_inputs` in both layouts: at their send indices, and moved to their tokens' rows (zero
    rows where a token has no expert on that rank), as `moe_token_row_map` makes the experts write them."""
    own, peer, ranks, idx, addend = _pull_inputs(s, gen, rank)
    n, d = s["n"], s["d"]
    own_t = torch.zeros(n, d, dtype=torch.bfloat16, device=DEV)
    peer_t = torch.zeros_like(own_t)
    for k in range(ranks.shape[1]):
        i = idx[:, k].long()
        mine = (i >= 0) & (ranks[:, k] == rank)
        theirs = (i >= 0) & (ranks[:, k] != rank)
        own_t[mine] = own[i[mine]]
        peer_t[theirs] = peer[i[theirs]]
    return own, peer, ranks, idx, addend, own_t, peer_t


@pytest.mark.parametrize("cell", moe_pull_rows.CELLS, ids=[c.why[:44] for c in moe_pull_rows.CELLS])
@pytest.mark.parametrize("rank", [0, 1])
def test_pull_rows_cells(cell, rank, certifying):  # noqa: F811
    certifying(moe_pull_rows)
    s = dict(cell.spec, rows=max(cell.spec["n"], 512), top_k=6)
    gen = gen_for(cell, rank)
    own, peer, ranks, idx, addend, own_t, peer_t = _token_rows(s, gen, rank)
    n, d = s["n"], s["d"]
    regions = []
    for _ in range(2):
        if "zero" in s:
            nbytes = 2 * s["zero"] * d * 2
            region = torch.full((nbytes + 64,), 7, dtype=torch.uint8, device=DEV)
            regions.append((region, region[:nbytes], torch.zeros(1, dtype=torch.int64, device=DEV)))
        else:
            regions.append((None, None, None))
    out = torch.empty(n, d, dtype=torch.bfloat16, device=DEV)
    got = moe_pull_rows(own_t, peer_t, out, addend, regions[0][1], regions[0][2])
    want = moe_pull_rows.reference(
        own_t, peer_t, torch.empty_like(out), addend, regions[1][1], regions[1][2]
    )
    # the send-index layout of the same partials: the pull it replaces, bit for bit
    sent = moe_pull_reduce(own, peer, ranks, idx, rank, torch.empty_like(out), addend)
    torch.cuda.synchronize()
    assert got.data_ptr() == out.data_ptr()
    assert torch.equal(got, want)
    assert torch.equal(got, sent)
    if "zero" in s:
        (region, zero, zeroed), _ = regions
        assert torch.count_nonzero(zero) == 0 and torch.all(region[zero.numel() :] == 7)
        assert int(zeroed) == zero.numel()


@pytest.mark.parametrize(
    "cell", moe_pull_zero_region.CELLS, ids=[c.why[:44] for c in moe_pull_zero_region.CELLS]
)
def test_zero_region_cells(cell, certifying):  # noqa: F811
    certifying(moe_pull_zero_region)
    nbytes = 2 * cell.spec["rows"] * cell.spec["d"] * 2
    got = torch.full((nbytes + 64,), 7, dtype=torch.uint8, device=DEV)
    want = got.clone()
    tags = torch.zeros(2, dtype=torch.int64, device=DEV)
    moe_pull_zero_region(got[:nbytes], tags[0:1])
    moe_pull_zero_region.reference(want[:nbytes], tags[1:2])
    torch.cuda.synchronize()
    assert torch.equal(got, want) and torch.all(got[nbytes:] == 7)
    assert int(tags[0]) == int(tags[1]) == nbytes
