# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check replica placement and fused routing against their references."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_replica_slots import (
    ergo_replica_router,
    ergo_replica_slots,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)


@pytest.mark.parametrize("cell", ergo_replica_slots.CELLS, ids=lambda cell: cell.why)
def test_replica_slots(cell, certifying) -> None:  # noqa: F811
    certifying(ergo_replica_slots)
    ranks = cell.spec.get("ranks", 8)
    width = 256 // ranks
    t = torch.arange(cell.spec["tokens"], device="cuda")[:, None]
    k = torch.arange(8, device="cuda")[None, :]
    if cell.spec["skew"]:
        ids = (256 - width + (width - 1 - 7 * t - k) % width).int()
    else:
        ids = (width * k + (5 * t - k) % width).int()
    for rank in range(ranks):
        slots = ergo_replica_slots(ids, rank, ranks)
        assert torch.equal(slots, ergo_replica_slots.reference(ids, rank, ranks))


@pytest.mark.parametrize("cell", ergo_replica_router.CELLS, ids=lambda cell: cell.why)
def test_replica_router(cell, certifying) -> None:  # noqa: F811
    from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.replica_router import ReplicaRouterPlan

    certifying(ergo_replica_router)
    spec = cell.spec
    device = torch.device("cuda", torch.cuda.current_device())
    plan = ReplicaRouterPlan.build(device, spec["ranks"], spec["pdl"])
    rng = torch.Generator(device=device).manual_seed(cell.seed_base())
    logits = torch.randn(spec["tokens"], 256, generator=rng, device=device)
    if spec["tokens"] == 1:
        logits.fill_(-100.0)  # All eight selected sigmoid scores underflow to zero.
    args = (logits, torch.zeros(256, device=device), 2.8284271247461903, spec["rank"], plan)
    slots, weights = ergo_replica_router(*args)
    ref_slots, ref_weights = ergo_replica_router.reference(*args)
    assert torch.equal(slots, ref_slots)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-6, atol=1e-7)
