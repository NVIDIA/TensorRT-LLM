# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`csa2_replay_compression_batch` / `csa2_replay_compress`: an Encoder-replay context step's ratio-2 owners compress
from each request's Global-end group, so rows below the claim touch no compressor state."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_replay_compression import (
    csa2_replay_compress,
    csa2_replay_compression_batch,
)

RATIO = 2
STATE_ROWS = 128  # rows per compressor-state page
_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")


def _ctx(segs, hist, device="cpu"):
    n = segs[-1][1]
    pos = torch.zeros(n, dtype=torch.int64, device=device)
    return SimpleNamespace(segs=segs, paged=False, pos=pos, cache={}, hist_rows=tuple(hist))


# Claims 314,224 (in-block offset 112) and 314,222 (offset 110) both put the replay start in the block before it.
def _case(claim_in_block=112, hist_rows=140, new_rows=262, claim_block=33, guard=2, seed=0):
    """One request with the claim geometry at a small position: the claim `claim_block * 128 + claim_in_block`, the
    replay `hist_rows` before it (its start in the block before the claim's), `new_rows` after it."""
    torch.manual_seed(seed)
    d = 512
    claim = claim_block * STATE_ROWS + claim_in_block
    span, start = claim + new_rows, claim - hist_rows
    rows = span - start
    blocks = (span - 1) // STATE_ROWS + 1
    mapped = blocks - claim_block
    table = torch.full((1, blocks), -1, dtype=torch.int32, device="cuda")
    table[0, claim_block:] = torch.arange(mapped, dtype=torch.int32, device="cuda")
    bigs = [
        torch.full((guard + mapped, STATE_ROWS, d), 7.0, dtype=torch.float32, device="cuda")
        for _ in range(2)
    ]
    i32 = dict(dtype=torch.int32, device="cuda")
    return SimpleNamespace(
        src=torch.randn(rows, 2 * d, device="cuda").to(torch.bfloat16),
        norm_w=(torch.rand(d, device="cuda") + 0.5).to(torch.bfloat16),
        wk=(torch.randn(128, d, device="cuda") / 16).to(torch.bfloat16),
        state=(bigs[0][guard:], bigs[1][guard:], table, table),
        bigs=bigs,
        guard=guard,
        claim=claim,
        ends=torch.tensor([span], **i32),
        starts=torch.tensor([start], **i32),
        cu_seq=torch.tensor([0, rows], **i32),
        cu_comp=torch.tensor([0, span // RATIO - start // RATIO], **i32),
        max_outputs=max(1, -(-rows // RATIO)),
        ctx=_ctx([(0, rows, 0, span)], (claim,), device="cuda"),
    )


def _run(c, ctx):
    b = (c.ends, c.starts, c.cu_seq, c.cu_comp, c.max_outputs)
    return csa2_replay_compress(ctx, c.src, c.state, *b, c.norm_w, 1e-6, c.wk, RATIO)


def _guard_intact(c):
    return all(bool((big[: c.guard] == 7.0).all()) for big in c.bigs)


@_gpu
@pytest.mark.parametrize(
    "claim_in_block",
    [112, 110, 113, 0],
    ids=["offset-112", "offset-110", "odd-claim", "block-aligned"],
)
def test_replay_compress_writes_no_state_below_the_claim_and_keeps_the_published_groups(
    claim_in_block,
):
    plan = _case(claim_in_block=claim_in_block)
    lat_plan, k_plan = _run(plan, _ctx(plan.ctx.segs, (0,), device="cuda"))
    fixed = _case(claim_in_block=claim_in_block)  # the same inputs, fresh pools
    lat, k = _run(fixed, fixed.ctx)
    torch.cuda.synchronize()
    assert _guard_intact(fixed), (
        "compressor state was written through BAD_PAGE_INDEX (below the pool)"
    )
    _, r_starts, _, _, out, _ = csa2_replay_compression_batch(fixed.ctx, RATIO)
    first_pos = int(r_starts[0])
    lo = first_pos - (fixed.claim // STATE_ROWS) * STATE_ROWS
    for (pk, ps), (fk, fs) in ((plan.state[:2], fixed.state[:2]),):
        for p, f in ((pk, fk), (ps, fs)):
            # never written below the batch start (the claim's group): the claim block's lower rows keep the cache
            assert bool((f[0, :lo] == 7.0).all())
            # from the claim's group on, the state rows are bitwise the plan batch's
            assert torch.equal(p[0, lo:], f[0, lo:]) and torch.equal(p[1:], f[1:])
    # every group from the claim's group on (the published ones) is bitwise the plan batch's; the others stay zero
    keep = torch.zeros(lat.shape[0], dtype=torch.bool, device="cuda")
    keep[out] = True
    assert torch.equal(lat[keep], lat_plan[keep]) and torch.equal(k[keep], k_plan[keep])
    assert not lat[~keep].any() and not k[~keep].any()
