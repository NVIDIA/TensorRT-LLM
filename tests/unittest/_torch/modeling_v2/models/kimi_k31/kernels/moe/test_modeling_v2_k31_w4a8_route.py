# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the routing tables of the publishing routed experts (``k31_w4a8_route.route_tables``).

The tables are checked against a CPU reference of the routing (which rows picked which local expert),
not against one tile order: every local pick has exactly one permuted row, ``e2p`` and ``p2t`` are
inverse maps, each tile holds the rows of one expert and stays in its limit, an expert has one tile per
8 of its rows, and the rows of an expert follow the row order. The tile count is exact.
"""

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

if not IS_CUTLASS_DSL_AVAILABLE:
    pytest.skip("the routing tables are a CuTe DSL kernel", allow_module_level=True)
if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip(
        "the routing tables serve the SM103 helix8 target's routed experts",
        allow_module_level=True,
    )

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import (  # noqa: E402
    k31_w4a8_route as route,
)

NUM_EXPERTS, TOP_K, TILE = 896, route.TOP_K, route.TILE
#: Helix8 routed-expert layouts: MoE EP8 (112 local experts per rank) and MoE TP8 (all 896 on every
#: rank, the wide tables).
EP8_LOCAL, TP8_LOCAL = NUM_EXPERTS // 8, NUM_EXPERTS


def _distinct_rows(rows: int, pool: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """``rows`` rows of 16 distinct experts drawn from ``pool`` (CPU int64)."""
    pick = torch.rand(rows, pool.numel(), generator=gen).argsort(dim=1)[:, :TOP_K]
    return pool[pick]


def _ids(case: str, rows: int, offset: int, local: int, seed: int) -> torch.Tensor:
    """Top-16 ids of a case (CPU int32 ``[rows, 16]``, distinct within a row)."""
    gen = torch.Generator().manual_seed(seed)
    everyone = torch.arange(NUM_EXPERTS)
    if case == "random":
        # Four local picks per row (so no row of the case lacks one) and twelve others.
        mine = everyone[offset : offset + local]
        others = everyone[(everyone < offset) | (everyone >= offset + local)]
        ids = torch.cat(
            [_distinct_rows(rows, mine, gen)[:, :4], _distinct_rows(rows, others, gen)[:, :12]],
            dim=1,
        )
        perm = torch.rand(rows, TOP_K, generator=gen).argsort(dim=1)
        return ids.gather(1, perm).int()
    if case == "shared":
        # Six local experts that every row picks (a full tile at 8 rows, two at 16) and ten others.
        mine = offset + torch.randperm(local, generator=gen)[:6]
        rest = everyone[~torch.isin(everyone, mine)]
        ids = torch.cat([mine.expand(rows, -1), _distinct_rows(rows, rest, gen)[:, :10]], dim=1)
        # Shuffle the slots of each row: the tables must not depend on the slot of a pick.
        perm = torch.rand(rows, TOP_K, generator=gen).argsort(dim=1)
        return ids.gather(1, perm).int()
    if case == "none_local":
        outside = everyone[(everyone < offset) | (everyone >= offset + local)]
        return _distinct_rows(rows, outside, gen).int()
    raise ValueError(case)


def _check_tables(ids: torch.Tensor, offset: int, local: int, tables) -> None:
    """The tables of ``ids`` against the CPU reference (see the module docstring)."""
    e2p, p2t, t2e, t2l, num_tiles = (t.cpu() for t in tables)
    rows = ids.shape[0]
    flat = ids.reshape(-1).long() - offset
    is_local = (flat >= 0) & (flat < local)
    # Reference: the rows (in row order) that picked each local expert.
    picked_by = {}
    for i in torch.nonzero(is_local).flatten().tolist():
        picked_by.setdefault(int(flat[i]), []).append(i)
    expected_tiles = sum(-(-len(r) // TILE) for r in picked_by.values())

    nt = int(num_tiles[0])
    assert nt == expected_tiles
    assert nt <= t2e.numel() == t2l.numel() and nt * TILE <= p2t.numel()
    assert e2p.numel() == rows * TOP_K

    # Tiles: a local expert each, a limit in (8 t, 8 t + 8].
    rows_of_tiles = set()
    for t in range(nt):
        assert 0 <= int(t2e[t]) < local, (t, int(t2e[t]))
        lim = int(t2l[t])
        assert t * TILE < lim <= (t + 1) * TILE, (t, lim)
        rows_of_tiles.update(range(t * TILE, lim))

    # Non-local picks have no row; every local pick has one in a tile of its expert, and p2t maps it back.
    assert torch.all(e2p[~is_local] == -1)
    placed = e2p[is_local].tolist()
    assert len(set(placed)) == len(placed), "two picks share a permuted row"
    assert set(placed) == rows_of_tiles, "the tiles' rows are not exactly the local picks' rows"
    for i in torch.nonzero(is_local).flatten().tolist():
        p = int(e2p[i])
        assert int(t2e[p // TILE]) == int(flat[i]), (i, p)
        assert int(p2t[p]) == i // TOP_K, (i, p)

    # Per expert: one tile per 8 rows (full tiles, then the rest) and the rows in row order.
    # (``picked_by`` lists an expert's picks in row order: a row picks an expert at most once.)
    for expert, picks in picked_by.items():
        perm = [int(e2p[i]) for i in picks]
        assert perm == sorted(perm), (expert, perm)
        tiles = [t for t in range(nt) if int(t2e[t]) == expert]
        sizes = sorted((int(t2l[t]) - t * TILE for t in tiles), reverse=True)
        n = len(picks)
        assert sizes == [TILE] * (n // TILE) + ([n % TILE] if n % TILE else []), (expert, sizes)


# (case, rows, max_rows, local_offset, local_num): one row; eight rows sharing experts (EP8 and the
# wide TP8 tables); a rank with a nonzero slot start; a rank with no local pick; sixteen rows sharing
# experts (two tiles per shared expert, the 16-row variant).
CASES = [
    ("random", 1, 8, 3 * EP8_LOCAL, EP8_LOCAL),
    ("shared", 8, 8, 0, EP8_LOCAL),
    ("shared", 8, 8, 0, TP8_LOCAL),
    ("random", 8, 8, 5 * EP8_LOCAL, EP8_LOCAL),
    ("none_local", 8, 8, 3 * EP8_LOCAL, EP8_LOCAL),
    ("shared", 16, 16, 7 * EP8_LOCAL, EP8_LOCAL),
]


@pytest.mark.parametrize(
    "case,rows,max_rows,offset,local",
    CASES,
    ids=[
        "one_row",
        "eight_shared_ep8",
        "eight_shared_tp8",
        "slot_start",
        "no_local",
        "sixteen_shared",
    ],
)
def test_route_tables_match_reference(case, rows, max_rows, offset, local) -> None:
    ids = _ids(case, rows, offset, local, seed=1000 + 17 * rows + offset)
    tables = route.route_tables(ids.cuda(), offset, local, max_rows)
    torch.cuda.synchronize()
    if case == "none_local":
        assert int(tables[4][0]) == 0
    _check_tables(ids, offset, local, tables)
    # A second launch on the same ids gives the same tables (no state between launches).
    again = route.route_tables(ids.cuda(), offset, local, max_rows)
    assert torch.equal(again[0], tables[0]) and torch.equal(again[4], tables[4])
