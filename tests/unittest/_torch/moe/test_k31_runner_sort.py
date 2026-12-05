# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 runner sort (``k31_runner_sort``) on one GPU.

The kernel's claim is bitwise: the pre-routed layout of one rank's experts (local experts ascending, each expert's
rows in ascending token order, ceil(count / tile) tiles per touched expert, -1 for other ranks' picks and for padding
rows) equals a torch reference, on the one-CTA launch and on a cluster. For the row counts of a decode step it must
also write, into buffers of the TRTLLM-Gen MXFP4 runner's sizes, the routing ``k3_route_tail.run_k3_route_runner``
writes for the same top-16 (the tables the runner takes today).
"""

import pytest
import torch

E, K = 896, 16


def _supported() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] != 10:
        return False
    try:
        import cutlass  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _supported(), reason="the runner sort is a CuTe DSL kernel for SM100 / SM103"
)


def _ids(rows: int, seed: int, experts=None) -> torch.Tensor:
    """Top-16 distinct experts per row, drawn from ``experts`` (all 896 by default)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    pool = torch.arange(E, device="cuda") if experts is None else experts.cuda()
    pick = torch.rand(rows, pool.numel(), generator=g, device="cuda").topk(K, dim=1).indices
    return pool[pick].int().contiguous()


def _ref(ids: torch.Tensor, offset: int, num: int, tile: int):
    """Torch runner sort: ``[e2p, p2t[:total], total, t2e[:nt], t2l[:nt], nt]``."""
    rows = ids.shape[0]
    loc = ids.reshape(-1).long() - offset
    # expanded index = token order within an expert
    x = torch.nonzero((loc >= 0) & (loc < num)).flatten()
    exp = loc[x]
    counts = torch.bincount(exp, minlength=num)[:num]
    tiles = (counts + tile - 1) // tile
    start = (torch.cumsum(tiles, 0) - tiles) * tile
    nt = int(tiles.sum())
    order = torch.argsort(exp * (rows * K) + x)
    xs, es = x[order], exp[order]
    perm = (
        start[es]
        + torch.arange(xs.numel(), device=ids.device)
        - (torch.cumsum(counts, 0) - counts)[es]
    )
    e2p = torch.full((rows * K,), -1, dtype=torch.int32, device=ids.device)
    e2p[xs] = perm.int()
    p2t = torch.full((nt * tile,), -1, dtype=torch.int32, device=ids.device)
    p2t[perm] = (xs // K).int()
    t2e = torch.repeat_interleave(torch.arange(num, device=ids.device), tiles)
    t2l = torch.minimum((torch.arange(nt, device=ids.device) + 1) * tile, start[t2e] + counts[t2e])
    return e2p, p2t, nt * tile, t2e.int(), t2l.int(), nt


def _assert_equal(outs, ref) -> None:
    e2p, p2t, total, t2e, t2l, nt = outs
    r_e2p, r_p2t, r_total, r_t2e, r_t2l, r_nt = ref
    assert int(nt[0]) == r_nt and int(total[0]) == r_total
    assert torch.equal(e2p, r_e2p)
    assert torch.equal(p2t[:r_total], r_p2t)
    assert torch.equal(t2e[:r_nt], r_t2e)
    assert torch.equal(t2l[:r_nt], r_t2l)


@pytest.mark.parametrize(
    "rows,num,offset,tile",
    [
        (24, 224, 0, 8),  # one-CTA decode (224 local experts)
        (36, 448, 448, 16),  # a decode step of 6 requests, MoE TP 4 x EP 2
        (96, 448, 0, 16),  # 16 requests
        (96, 896, 0, 32),  # all experts local
        (2688, 56, 448, 128),  # a cluster (56 local experts)
    ],
)
def test_bitwise(rows, num, offset, tile) -> None:
    from tensorrt_llm._torch.moe.kernels.blackwell import k31_runner_sort as rs

    for seed in range(2):
        ids = _ids(rows, seed)
        outs = rs.runner_sort(ids, offset, num, tile)
        assert outs[1].numel() == rs.max_tiles_for(rows, num, tile) * tile
        _assert_equal(outs, _ref(ids, offset, num, tile))
    # every pick on a few experts: tiles of one expert beyond the first
    ids = _ids(rows, 7, torch.arange(offset, offset + 24))
    _assert_equal(rs.runner_sort(ids, offset, num, tile), _ref(ids, offset, num, tile))


@pytest.mark.parametrize("rows", [33, 36, 48, 54, 60, 64, 72, 96])
@pytest.mark.parametrize("num,offset", [(448, 0), (448, 448), (224, 448), (896, 0)])
@pytest.mark.parametrize("tile", [8, 16, 32])
def test_runner_tables(rows, num, offset, tile) -> None:
    """Into buffers of the runner's sizes: the tables of ``run_k3_route_runner`` for the same top-16."""
    from tensorrt_llm._torch.moe.kernels.blackwell import k3_route_tail
    from tensorrt_llm._torch.moe.kernels.blackwell import k31_runner_sort as rs

    if not k3_route_tail.runner_sort_fits(rows, num):
        pytest.skip("the routing tail does not serve this shape")
    g = torch.Generator(device="cuda").manual_seed(rows * 131 + num + tile)
    logits = torch.randn(rows, E, generator=g, device="cuda", dtype=torch.float32)
    bias = (torch.rand(E, generator=g, device="cuda") - 0.5) * 0.19
    ids, _, ref, _ = k3_route_tail.run_k3_route_runner(
        logits, rows, bias, 1.0, offset, num, E, tile, True
    )
    outs = [torch.full_like(t, -7) for t in ref]
    rs.check_inputs(ids, offset, num, tile)
    rs.run_runner_sort(ids, offset, num, tile, *outs)
    torch.cuda.synchronize()
    e2p, p2t, total, t2e, t2l, nt = outs
    r_e2p, r_p2t, r_total, r_t2e, r_t2l, r_nt = ref
    n = int(r_nt.item())
    assert int(nt.item()) == n and int(total.item()) == int(r_total.item()) == n * tile
    assert torch.equal(e2p, r_e2p)
    assert torch.equal(t2e[:n], r_t2e[:n]) and torch.equal(t2l[:n], r_t2l[:n])
    # rows of a tile up to its limit; the rest of a tile is padding the runner does not read
    valid = torch.arange(n * tile, device="cuda") < torch.repeat_interleave(r_t2l[:n], tile)
    assert torch.equal(p2t[: n * tile][valid], r_p2t[: n * tile][valid])
