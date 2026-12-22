# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check TP16 projections, fused routing and assignment to adjacent replicas."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_replica_slots import (
    ergo_replica_router,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_replica_slots import (
    ergo_replica_slots as op,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_router import (
    DOT_ROWS,
    ergo_router,
    ergo_verify_logits,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="certified on sm_103",
)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_replica_slots(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    n = cell.spec["tokens"]
    ranks = cell.spec.get("ranks", 8)
    width = 256 // ranks
    t = torch.arange(n, device="cuda")[:, None]
    k = torch.arange(8, device="cuda")[None, :]
    if cell.spec["skew"]:
        ids = (256 - width + (width - 1 - 7 * t - k) % width).int()
    else:
        ids = (width * k + (5 * t - k) % width).int()
    outputs = [op(ids, rank, ranks) for rank in range(ranks)]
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
def test_replica_router(cell, certifying) -> None:  # noqa: F811
    from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.replica_router import ReplicaRouterPlan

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
    logits.normal_(generator=g)
    bias[-16:] = 1.5
    slots, actual = ergo_replica_router(*args)
    ids, expected = ergo_router(logits, bias, 8, scale)
    assert torch.equal(slots, op(ids, s["rank"], s["ranks"]))
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "cell", ergo_verify_logits.CELLS, ids=[c.why for c in ergo_verify_logits.CELLS]
)
def test_verification_projection(cell, certifying) -> None:  # noqa: F811
    from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.router_projection import (
        RouterProjectionPlan,
    )

    certifying(ergo_verify_logits)
    device = torch.device("cuda", torch.cuda.current_device())
    plan = RouterProjectionPlan(device, cell.spec["pdl"])
    g = torch.Generator(device=device).manual_seed(cell.seed_base())
    tokens = cell.spec["tokens"]
    x = torch.randn((tokens, 8192), device=device, dtype=torch.bfloat16, generator=g)
    weight = torch.randn((256, 8192), device=device, dtype=torch.bfloat16, generator=g)
    args = (plan, x, weight, DOT_ROWS)
    x[0].zero_()
    actual = ergo_verify_logits(*args)
    ref = ergo_verify_logits.reference(*args)
    assert actual.shape == (tokens, 256) and actual.dtype == torch.float32
    assert torch.count_nonzero(actual[0]) == 0
    # Match the FP64 comparison bounds of the router dot products and cuBLAS GEMM.
    if tokens <= DOT_ROWS:
        assert_within_ulp(actual, ref, element_ulp=32, rms_ulp=8)
    else:
        assert_within_ulp(actual, ref, element_ulp=512, rms_ulp=256)
