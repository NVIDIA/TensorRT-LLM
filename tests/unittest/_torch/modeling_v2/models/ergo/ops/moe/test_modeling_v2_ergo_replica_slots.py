# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check replica placement and fused routing against their references."""

from collections.abc import Callable
from functools import cache

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.replica_router import (
    STATS_WORDS,
    BalancedSlotPlan,
    ReplicaRouterPlan,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_replica_slots import (
    ergo_balanced_slots,
    ergo_replica_router,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)


def _partial_table(ranks: int, replicas: int, seed: int, device: torch.device) -> torch.Tensor:
    """`replicas` randomly chosen experts of every owner window have a slot on its neighbor."""
    local = 256 // ranks
    rng = torch.Generator().manual_seed(seed)
    table = torch.full((256,), -1, dtype=torch.int32)
    for owner in range(ranks):
        chosen = torch.randperm(local, generator=rng)[:replicas].tolist()
        for slot, e in enumerate(chosen):
            table[owner * local + e] = local + slot
    return table.to(device)


@pytest.fixture(scope="module")
def router_plan() -> Callable[[int, bool, bool], ReplicaRouterPlan]:
    device = torch.device("cuda", torch.cuda.current_device())

    @cache
    def build(ranks: int, pdl: bool, dynamic: bool) -> ReplicaRouterPlan:
        return ReplicaRouterPlan.build(device, ranks, pdl, dynamic)

    return build


@pytest.mark.parametrize("cell", ergo_replica_router.CELLS, ids=lambda cell: cell.why)
def test_replica_router(
    cell: Cell,
    certifying: Callable[[OpWrapper], None],  # noqa: F811
    router_plan: Callable[[int, bool, bool], ReplicaRouterPlan],
) -> None:
    certifying(ergo_replica_router)
    spec = cell.spec
    device = torch.device("cuda", torch.cuda.current_device())
    replicas = spec.get("replicas")
    plan = router_plan(spec["ranks"], spec["pdl"], replicas is not None)
    rng = torch.Generator(device=device).manual_seed(cell.seed_base())
    logits = torch.randn(spec["tokens"], 256, generator=rng, device=device)
    bias = torch.zeros(256, device=device)
    if spec["tokens"] == 1:
        logits.fill_(-100.0)  # All eight selected sigmoid scores underflow to zero.
    elif spec["tokens"] == 9:
        # Distinct biases force a known order while the original scores still determine weights.
        bias[-8:] = torch.arange(2, 18, 2, device=device)
    tables, ref_tables = (), ()
    if replicas is not None:
        # Concentrate routes on one owner window so that its replicas take tiles.
        logits[:, 64:96] += 4.0
        table = _partial_table(spec["ranks"], replicas, cell.seed_base(), device)
        stats = torch.zeros(STATS_WORDS, dtype=torch.int32, device=device)
        tables, ref_tables = (table, stats), (table, torch.zeros_like(stats))
    args = (logits, bias, 2.8284271247461903, spec["rank"], plan)
    slots, weights = ergo_replica_router(*args, *tables)
    ref_slots, ref_weights = ergo_replica_router.reference(*args, *ref_tables)
    assert torch.equal(slots, ref_slots)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-6, atol=1e-7)
    if tables:
        assert torch.equal(tables[1], ref_tables[1])


@pytest.mark.parametrize("cell", ergo_balanced_slots.CELLS, ids=lambda cell: cell.why)
def test_balanced_slots(
    cell: Cell,
    certifying: Callable[[OpWrapper], None],  # noqa: F811
) -> None:
    certifying(ergo_balanced_slots)
    tokens = cell.spec["tokens"]
    replicas = cell.spec.get("replicas")
    device = torch.device("cuda", torch.cuda.current_device())
    # Like the TEP8 generation target, the plan for eight-row tiles uses the full carveout.
    short = replicas is not None and tokens <= 36
    plan = BalancedSlotPlan.build(device, replicas is not None, carveout=100 if short else 0)
    rng = torch.Generator(device=device).manual_seed(cell.seed_base())
    ids = torch.randn(tokens, 256, device=device, generator=rng).topk(8).indices.int()
    table, tile = None, 16
    if replicas is not None:
        table = _partial_table(8, replicas, cell.seed_base(), device)
        tile = 8 if tokens <= 36 else 16
        # Half of each token's routes land in one owner window.
        ids[:, :4] = 64 + ids[:, :4] % 32
    elif tokens == 45:
        ids[:] = torch.arange(248, 256, device=device)
    elif tokens == 63:
        # Rank seven can hand off three tiles. Expert 255 needs four, 225 needs two.
        ids[:] = torch.tensor([0, 32, 64, 96, 128, 160, 192, 255], device=device)
        t = torch.arange(tokens, device=device)
        ids[t, t % 7] = (224 + t % 2).int()
    elif tokens == 72:
        # Moving five tiles from rank two leaves two other ranks at the old peak.
        ids[:] = torch.tensor([0, 1, 32, 33, 64, 65, 96, 128], device=device)
    placed = []
    for rank in range(8):
        stats = ref_stats = None
        if table is not None:
            stats = torch.zeros(STATS_WORDS, dtype=torch.int32, device=device)
            ref_stats = torch.zeros_like(stats)
        slots = ergo_balanced_slots(ids, rank, plan, table, stats, tile)
        expected = ergo_balanced_slots.reference(ids, rank, plan, table, ref_stats, tile)
        assert torch.equal(slots, expected)
        if stats is not None:
            assert torch.equal(stats, ref_stats)
        if tokens == 72 and table is None:
            assert torch.equal(slots, torch.where(ids // 32 == rank, ids % 32, 255))
        placed.append(slots)
    if table is not None:
        # Each route runs once: in its owner's slot, as without replicas, or in the neighbor's copy.
        slots = torch.stack(placed)
        holder = torch.arange(8, device=device)[:, None, None]
        owner = ids // 32
        own = (holder == owner) & (slots == ids % 32)
        copy = (holder == (owner + 1) % 8) & (slots == table[ids.long()])
        assert ((slots != 255).sum(0) == 1).all()
        assert ((own | copy).sum(0) == 1).all()
