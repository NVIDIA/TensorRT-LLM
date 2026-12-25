# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the TEP8 joint-projected shared expert and routing against their reference."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.small_projection import (
    SharedProjectionPlan,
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
