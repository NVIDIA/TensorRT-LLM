# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the TP16 decode projections and weight prefetch against their references."""

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.small_projection import (
    SharedProjectionPlan,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.gemm.ergo_decode_projection import (
    QUERY_ROWS,
    DecodeProjectionPlan,
    ergo_decode_projection,
    ergo_prefetch_weights,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)


@pytest.fixture(scope="module")
def plan() -> DecodeProjectionPlan:
    return DecodeProjectionPlan(torch.device("cuda"), get_env_enable_pdl())


@pytest.mark.parametrize("cell", ergo_decode_projection.CELLS, ids=lambda cell: cell.why)
def test_projection(cell, plan, certifying) -> None:  # noqa: F811
    certifying(ergo_decode_projection)
    k, n = cell.spec["k"], cell.spec["n"]
    rng = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    tokens = cell.spec.get("tokens", QUERY_ROWS)
    x = torch.randn(tokens, k, device="cuda", generator=rng).bfloat16()
    weight = (0.02 * torch.randn(n, k, device="cuda", generator=rng)).bfloat16()
    pdl = get_env_enable_pdl()
    if cell.spec.get("tep8"):
        rows = range(tokens, tokens + 1)
        projection = cell.spec["projection"]
        plan = SharedProjectionPlan(
            x.device,
            route_rows=rows if projection == "shared_down" else range(0),
            qkv_rows=rows if projection == "qkv" else range(0),
            output_rows=rows if projection == "o" else range(0),
        )
        pdl = True
    args = (x, weight.t(), cell.spec["projection"], plan, True, pdl)
    out = ergo_decode_projection(*args)
    ref = ergo_decode_projection.reference(*args)
    # FP32 reduction order can move an output across the BF16 rounding boundary.
    assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.5)


@pytest.mark.parametrize("cell", ergo_prefetch_weights.CELLS, ids=lambda cell: cell.why)
def test_prefetch_preserves_weights(cell, certifying) -> None:  # noqa: F811
    certifying(ergo_prefetch_weights)
    k, n = cell.spec["k"], cell.spec["n"]
    weight = torch.arange(n * k, device="cuda", dtype=torch.bfloat16).reshape(n, k)
    weights = (weight.t(), weight.clone())
    expected = tuple(w.clone() for w in weights)
    ergo_prefetch_weights.reference(expected)
    ergo_prefetch_weights(weights)
    torch.testing.assert_close(weights, expected, rtol=0, atol=0)
