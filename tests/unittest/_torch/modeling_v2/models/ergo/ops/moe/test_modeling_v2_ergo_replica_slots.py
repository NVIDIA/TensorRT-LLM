# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check replica placement and fused routing against their references."""

from collections.abc import Callable
from functools import cache

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.replica_router import ReplicaRouterPlan
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_replica_slots import (
    ergo_replica_router,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)


@pytest.fixture(scope="module")
def router_plan() -> Callable[[int, bool], ReplicaRouterPlan]:
    device = torch.device("cuda", torch.cuda.current_device())

    @cache
    def build(ranks: int, pdl: bool) -> ReplicaRouterPlan:
        return ReplicaRouterPlan.build(device, ranks, pdl)

    return build


@pytest.mark.parametrize("cell", ergo_replica_router.CELLS, ids=lambda cell: cell.why)
def test_replica_router(
    cell: Cell,
    certifying: Callable[[OpWrapper], None],  # noqa: F811
    router_plan: Callable[[int, bool], ReplicaRouterPlan],
) -> None:
    certifying(ergo_replica_router)
    spec = cell.spec
    device = torch.device("cuda", torch.cuda.current_device())
    plan = router_plan(spec["ranks"], spec["pdl"])
    rng = torch.Generator(device=device).manual_seed(cell.seed_base())
    logits = torch.randn(spec["tokens"], 256, generator=rng, device=device)
    bias = torch.zeros(256, device=device)
    if spec["tokens"] == 1:
        logits.fill_(-100.0)  # All eight selected sigmoid scores underflow to zero.
    elif spec["tokens"] == 9:
        # Distinct biases force a known order while the original scores still determine weights.
        bias[-8:] = torch.arange(2, 18, 2, device=device)
    args = (logits, bias, 2.8284271247461903, spec["rank"], plan)
    slots, weights = ergo_replica_router(*args)
    ref_slots, ref_weights = ergo_replica_router.reference(*args)
    assert torch.equal(slots, ref_slots)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-6, atol=1e-7)
