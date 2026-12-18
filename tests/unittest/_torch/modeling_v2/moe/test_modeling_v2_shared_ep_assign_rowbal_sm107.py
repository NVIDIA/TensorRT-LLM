# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared-EP fast placement on SM 107: the count rule and the cost-balanced rule (``ROWBAL``) against plain Python.

Every rank of a 16- or 32-rank domain runs ``shared_ep_assign_cuda`` (fast build) on the same call ids; a slot runs on
rank ``r`` when ``r``'s local id for it is inside its stack window. Each real slot must run on exactly one rank, that
rank must be the reference's (``runs_on`` for the count rule, ``runs_on_rowbal`` for ``ROWBAL``), padded slots run
nowhere, and each rank's tables must hold exactly its slots.
"""

import importlib

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

TARGET = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
)
EXPERTS, TOP_K = 256, 8


def _assign():
    return importlib.import_module(f"{TARGET}.ops.moe.shared_ep_assign")


def _skewed_ids(rows: int, alpha: float, pad_rows: int, seed: int) -> torch.Tensor:
    """``[rows, 8]`` distinct expert ids per row from a Dirichlet(alpha) popularity; the last ``pad_rows`` rows -1."""
    gen = torch.Generator().manual_seed(seed)
    conc = torch.full((EXPERTS,), alpha)
    p = torch._sample_dirichlet(conc, generator=gen)
    ids = torch.stack(
        [torch.multinomial(p, TOP_K, replacement=False, generator=gen) for _ in range(rows)]
    )
    ids = ids.to(torch.int32)
    if pad_rows:
        ids[rows - pad_rows :] = -1
    return ids


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="the sm107 TEP target's placement build needs a Rubin GPU",
)
@pytest.mark.parametrize("ranks", [16, 32])
@pytest.mark.parametrize("rows", [512, 1024])
@pytest.mark.parametrize("rowbal", [0, 16, 32])
@pytest.mark.parametrize("alpha", [0.3, 3.0])
def test_fast_placement_matches_reference(ranks, rows, rowbal, alpha):
    a = _assign()
    window = 2 * a.RING_SIZES[ranks]
    ids = _skewed_ids(rows, alpha, pad_rows=rows // 16, seed=rows + ranks + rowbal)
    flat = ids.flatten().tolist()
    if rowbal:
        expect = a.runs_on_rowbal(flat, ranks, rowbal)
    else:
        expect = a.runs_on([e for e in flat if e >= 0], ranks)
    sel = ids.cuda()
    w = torch.rand(ids.shape, device="cuda")
    where = torch.full((rows * TOP_K,), -1, dtype=torch.int32)
    tile = 32
    for r in range(ranks):
        local, _, _, meta = a.shared_ep_assign_cuda(
            sel, w, r, ranks, meta_tile=tile, split=False, fast=True, rowbal=rowbal
        )
        torch.cuda.synchronize()
        loc = local.flatten().cpu()
        here = loc < window
        assert not (here & (where >= 0)).any(), "a slot runs on two ranks"
        where[here] = r
        e2p = meta["e2p"].flatten().cpu()
        assert int((e2p >= 0).sum()) == int(here.sum()), "the tables hold another set of slots"
        assert int(meta["nnc"].item()) * tile == int(meta["tnp"].item())
    for s, e in enumerate(flat):
        if e < 0:
            assert where[s] == -1, "a padded slot runs"
        else:
            assert where[s] == expect[e], (s, e, int(where[s]), expect[e])


def test_rowbal_reference_lowers_costliest_rank():
    """CPU: on skewed calls the cost-balanced rule's costliest rank is no costlier than the count rule's."""
    a = _assign()
    ranks, tile = 32, 32
    _, ct, ce = a.SPLIT_COSTS[tile]
    worse = better = 0
    for seed in range(8):
        flat = _skewed_ids(1024, 0.3, 0, seed).flatten().tolist()
        cnt = {}
        for e in flat:
            cnt[e] = cnt.get(e, 0) + 1

        def top(place):
            cost = [0] * ranks
            for e, n in cnt.items():
                cost[place[e]] += ce + ct * (-(-n // tile))
            return max(cost)

        rb, cr = top(a.runs_on_rowbal(flat, ranks, tile)), top(a.runs_on(flat, ranks))
        worse += rb > cr
        better += rb < cr
    assert worse == 0 and better > 0
