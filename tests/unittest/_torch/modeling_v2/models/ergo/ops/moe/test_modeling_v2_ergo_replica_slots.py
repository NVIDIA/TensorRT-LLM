# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Each routed expert is computed exactly once, including when its active replica changes on replay."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_replica_slots import (
    ergo_replica_router,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_replica_slots import (
    ergo_replica_slots as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_replica_slots_on_graph_replay(cell, certifying):  # noqa: F811
    certifying(op)
    n = cell.spec["tokens"]
    ranks = cell.spec.get("ranks", 8)
    width = 256 // ranks
    t = torch.arange(n, device="cuda")[:, None]
    k = torch.arange(8, device="cuda")[None, :]
    ids = (width * k + (3 * t + k) % width).int().contiguous()
    for rank in range(ranks):
        op(ids, rank, ranks)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [op(ids, rank, ranks) for rank in range(ranks)]
    if cell.spec["skew"]:
        ids.copy_(256 - width + (width - 1 - 7 * t - k) % width)
    else:
        ids.copy_(width * k + (5 * t - k) % width)
    graph.replay()
    written = torch.zeros_like(ids)
    for rank, slots in enumerate(outputs):
        assert torch.equal(slots, op.reference(ids, rank, ranks))
        local = slots < 2 * width
        expert = torch.where(
            slots < width, width * rank + slots, width * ((rank - 1) % ranks) + slots - width
        )
        assert torch.equal(expert[local], ids[local])
        written += local
    assert torch.all(written == 1)
    if cell.spec["skew"]:
        assert ((outputs[0] == 2 * width - 1) & (ids == 255)).any()


@pytest.mark.parametrize(
    "cell", ergo_replica_router.CELLS, ids=[c.why for c in ergo_replica_router.CELLS]
)
def test_replica_router(cell, certifying):  # noqa: F811
    from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.replica_router import ReplicaRouterPlan
    from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_router import ergo_router

    certifying(ergo_replica_router)
    s = cell.spec
    device = torch.device("cuda", torch.cuda.current_device())
    plan = ReplicaRouterPlan.build(device, s["ranks"], s["pdl"])
    g = torch.Generator(device=device).manual_seed(cell.seed_base())
    logits = torch.randn((s["tokens"], 256), generator=g, device=device)
    bias = torch.zeros(256, device=device)
    scale = 2.8284271247461903
    args = (logits, bias, scale, s["rank"], plan)
    if s["tokens"] == 1:
        logits.zero_()
    ref, weights = ergo_replica_router.reference(*args)
    result, w = ergo_replica_router(*args)
    assert torch.equal(result, ref)
    torch.testing.assert_close(w, weights, rtol=1e-6, atol=1e-7)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay, actual = ergo_replica_router(*args)
    logits.normal_(generator=g)
    bias[-16:] = 1.5
    graph.replay()
    ids, expected = ergo_router(logits, bias, 8, scale)
    assert torch.equal(replay, op(ids, s["rank"], s["ranks"]))
    assert torch.equal(actual, expected)
