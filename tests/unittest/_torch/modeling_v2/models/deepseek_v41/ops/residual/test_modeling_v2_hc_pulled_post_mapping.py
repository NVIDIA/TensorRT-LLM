# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`hc_pulled_post_mapping` bit for bit `hc_post_mapping(pull_reduce(...))`, with and without the shared expert's
addend, in both partial layouts; `PulledRows.materialize` is `pull_reduce`. The `zero_bytes` cells also zero the
other combine region (a guard tail past it keeps its bytes), as the reference does."""

import dataclasses

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_mapping import (
    hc_post_mapping,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_pulled_post_mapping import (  # noqa: E501
    PulledRows,
    hc_pulled_post_mapping,
)
from tensorrt_llm._torch.moe.fused_moe.communication.pull_combine import pull_reduce, pull_rows

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10),
    reason="the engine's mhc_post_mapping is an SM100-family kernel",
)


def _rows(s, gen, rank=0):
    n, rows, k, d = s["n"], s["rows"], s["top_k"], s["d"]
    own = (torch.randn(rows, d, generator=gen, device=DEV) * 0.5).bfloat16()
    peer = (torch.randn(rows, d, generator=gen, device=DEV) * 0.5).bfloat16()
    ranks = torch.randint(0, 2, (n, k), generator=gen, device=DEV, dtype=torch.int32)
    # one valid send index per (token, rank) at most, as the dispatch writes them; some tokens go nowhere
    perm = torch.randperm(rows, generator=gen, device=DEV)[:n].int()
    idx = torch.full((n, k), -1, dtype=torch.int32, device=DEV)
    for target in (0, 1):
        first = (ranks == target).int().cumsum(1) == 1
        idx = torch.where(first & (ranks == target), perm[:, None], idx)
    idx[: max(1, n // 50)] = -1
    addend = (
        (torch.randn(n, d, generator=gen, device=DEV)).bfloat16() if s.get("addend", True) else None
    )
    sent = PulledRows(own, peer, ranks, idx, rank, addend, n)
    return _as_token_rows(sent) if s.get("token_rows") else sent


def _as_token_rows(rows):
    """The same partials moved to their tokens' rows (zero rows where a token has no expert on that rank), as the
    experts write them under the pull combine's token-row map."""
    own = torch.zeros(rows.n, rows.own.shape[-1], dtype=torch.bfloat16, device=DEV)
    peer = torch.zeros_like(own)
    for k in range(rows.target_ranks.shape[1]):
        i = rows.send_indices[:, k].long()
        mine = (i >= 0) & (rows.target_ranks[:, k] == rows.ep_rank)
        theirs = (i >= 0) & (rows.target_ranks[:, k] != rows.ep_rank)
        own[mine] = rows.own[i[mine]]
        peer[theirs] = rows.peer[i[theirs]]
    token = PulledRows(own, peer, None, None, rows.ep_rank, rows.addend, rows.n)
    token.sent = rows  # the send-index layout of the same partials, for the bitwise check
    return token


def _summed(rows):
    out = torch.empty(rows.n, rows.own.shape[-1], dtype=torch.bfloat16, device=DEV)
    if rows.token_rows:
        return pull_rows(rows.own, rows.peer, out, rows.addend)
    return pull_reduce(
        rows.own, rows.peer, rows.target_ranks, rows.send_indices, rows.ep_rank, out, rows.addend
    )


def _mix(n, gen):
    post = 2 * torch.rand(n, 4, generator=gen, device=DEV)
    comb = torch.softmax(torch.randn(n, 4, 4, generator=gen, device=DEV), dim=-1)
    return post, comb


@pytest.mark.parametrize(
    "cell", hc_pulled_post_mapping.CELLS, ids=[c.why[:44] for c in hc_pulled_post_mapping.CELLS]
)
@pytest.mark.parametrize("rank", [0, 1])
def test_cells(cell, rank, certifying):  # noqa: F811
    certifying(hc_pulled_post_mapping)
    s, gen = cell.spec, gen_for(cell, rank)
    rows = _rows(s, gen, rank)
    n, d = s["n"], s["d"]
    residual = torch.randn(n, 4, d, generator=gen, device=DEV).bfloat16()
    post, comb = _mix(n, gen)
    zb = s.get("zero_bytes", 0)
    if zb:
        region = torch.full((zb + 4096,), 7, dtype=torch.uint8, device=DEV)
        rows.zero, rows.zeroed = region[:zb], torch.zeros(1, dtype=torch.int64, device=DEV)
    got = hc_pulled_post_mapping(rows, residual, post, comb)
    if zb:
        ref_region = torch.full_like(region, 7)
        ref_rows = dataclasses.replace(
            rows, zero=ref_region[:zb], zeroed=torch.zeros_like(rows.zeroed)
        )
        hc_pulled_post_mapping.reference(ref_rows, residual, post, comb)
        assert torch.equal(region, ref_region) and torch.equal(rows.zeroed, ref_rows.zeroed)
    summed = _summed(rows)
    assert torch.equal(rows.materialize(), summed)
    assert torch.equal(got, hc_post_mapping(summed, residual, post, comb))
    if rows.token_rows:
        # the token-row layout gives the send-index layout's bits
        assert torch.equal(summed, _summed(rows.sent))
        assert torch.equal(got, hc_pulled_post_mapping(rows.sent, residual, post, comb))
    ref = hc_pulled_post_mapping.reference(rows, residual, post, comb)
    # one bf16 rounding of the fp32 result: at most one bf16 step (2^-7 relative) per element
    err = (got.double() - ref.double()).abs() / ref.double().abs().clamp_min(1e-2)
    assert err.max().item() <= 2**-7, err.max().item()
