# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the TEP8 joint-projected shared expert and routing against their reference."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.replica_router import (
    STATS_WORDS,
    BalancedSlotPlan,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.small_projection import (
    SharedProjectionPlan,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_replica_slots import (
    ergo_balanced_slots,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_shared_route import ergo_shared_route

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)

# The model's routed_scaling_factor, 2 * sqrt(2).
SCALE = 2.8284271247461903
# The weights are sigmoids renormalized in FP32 against FP64: a few FP32 ulp.
WEIGHT_RTOL = 4e-6


@pytest.mark.parametrize("cell", ergo_shared_route.CELLS, ids=lambda cell: cell.why)
def test_shared_route(cell, certifying) -> None:  # noqa: F811
    certifying(ergo_shared_route)
    tokens = cell.spec["tokens"]
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    # Exact products in every K partition keep the shared units, the logits and the top-8 ties
    # independent of the reduction order. Token 0's scores underflow.
    x = torch.zeros(tokens, 8192, device="cuda", dtype=torch.bfloat16)
    x[:, 0] = torch.arange(tokens, device="cuda") % 4
    x[0, 1] = 1
    x[:, 511::512] = 1
    router = torch.zeros(256, 8192, device="cuda", dtype=torch.bfloat16)
    router[:, 0] = (torch.arange(256, device="cuda") % 32) / 16
    router[:, 1] = -128
    router[:, 511::512] = 1 / 16
    bias = torch.zeros(256, device="cuda")
    bias[7] = 0.75
    shared_up = torch.randint(-4, 5, (1024, 8192), device="cuda", generator=g).bfloat16().t()
    shared_down = (0.02 * torch.randn(8192, 1024, device="cuda", generator=g)).bfloat16().t()
    plan = SharedProjectionPlan(x.device, range(tokens, tokens + 1))
    args = (x, shared_up, router, shared_down, bias, SCALE, plan)
    shared, ids, weights = ergo_shared_route(*args)
    ref_shared, ref_ids, ref_weights = ergo_shared_route.reference(*args)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights, atol=0, rtol=WEIGHT_RTOL)
    # FP32 reduction order can move an output across the BF16 rounding boundary.
    assert_within_ulp(shared, ref_shared, element_ulp=2.0, rms_ulp=0.5)


@pytest.mark.parametrize(
    "rows,dynamic", [(9, True), (36, True), (45, False), (90, True), (144, True)]
)
def test_balancer_on_ready_count_matches_grid_wait(rows: int, dynamic: bool) -> None:
    """The ready-count balancer gives the grid-waiting balancer's slots and statistics, eagerly
    and on graph replays."""
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(2000 + rows)
    x = torch.randn(rows, 8192, generator=g, device=device).bfloat16()
    shared_up = (0.02 * torch.randn(1024, 8192, generator=g, device=device)).bfloat16().t()
    router = (0.02 * torch.randn(256, 8192, generator=g, device=device)).bfloat16()
    # Scores of a few experts cluster near the top-8 boundary.
    router[64:72] += 0.01 * x.float().mean(0).bfloat16()
    # Overload owner 2 so that its replicated experts move to owner 3.
    router[64:96] += (0.05 * x.float().mean(0)).bfloat16()
    shared_down = (0.02 * torch.randn(8192, 1024, generator=g, device=device)).bfloat16().t()
    bias = 0.01 * torch.randn(256, generator=g, device=device)
    plan = SharedProjectionPlan(device, range(rows, rows + 1))
    balance = BalancedSlotPlan.build(device, dynamic)
    tile = 8 if rows <= 36 else 16
    table = None
    if dynamic:
        # Every owner's even local experts have a slot on its clockwise neighbor.
        table = torch.tensor(
            [32 + e % 32 // 2 if e % 2 == 0 else -1 for e in range(256)],
            dtype=torch.int32,
            device=device,
        )

    def step(rank: int, ready: bool) -> dict[str, torch.Tensor]:
        replica = ()
        if dynamic:
            replica = (table, torch.zeros(STATS_WORDS, dtype=torch.int32, device=device))
        args = (x, shared_up, router, shared_down, bias, SCALE, plan)
        shared, ids, weights = ergo_shared_route(*args, ready=ready)
        count = plan.route_ready(rows) if ready else None
        slots = ergo_balanced_slots(ids, rank, balance, *replica, tile=tile, ready=count)
        out = dict(shared=shared, ids=ids, weights=weights, slots=slots)
        return out | (dict(stats=replica[1]) if dynamic else {})

    for rank in (2, 3):
        ref = step(rank, False)
        if rank == 3:
            # Some of owner 2's routes run on this rank's replica slots.
            assert ((ref["slots"] >= 32) & (ref["slots"] < 64)).any()
        for name, value in step(rank, True).items():
            assert torch.equal(value, ref[name]), f"{name} differs at rank {rank}"
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = step(rank, True)
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            for name, value in captured.items():
                assert torch.equal(value, ref[name]), f"replayed {name} differs at rank {rank}"
        assert plan.ready.item() == 0
