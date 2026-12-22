# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the TP16 decode projections with an FP32 product on one SM103 GPU."""

import pytest
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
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
def plan():
    return DecodeProjectionPlan(torch.device("cuda"), get_env_enable_pdl())


@pytest.mark.parametrize("cell", ergo_decode_projection.CELLS, ids=lambda cell: cell.why)
def test_projection(cell, plan, certifying):  # noqa: F811
    certifying(ergo_decode_projection)
    spec = cell.spec
    rng = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    x = torch.randn(QUERY_ROWS, spec["k"], device="cuda", generator=rng).bfloat16()
    weight = (0.02 * torch.randn(spec["n"], spec["k"], device="cuda", generator=rng)).bfloat16()
    args = (x, weight.t(), spec["projection"], plan, True, get_env_enable_pdl())
    out = ergo_decode_projection(*args)
    reference = ergo_decode_projection.reference(*args)
    # FP32 reduction order can move an output across the BF16 rounding boundary.
    assert_within_ulp(out, reference, element_ulp=2.0, rms_ulp=0.5)


@pytest.mark.parametrize("cell", ergo_prefetch_weights.CELLS, ids=lambda cell: cell.why)
def test_prefetch_preserves_weights(cell, plan, certifying):  # noqa: F811
    certifying(ergo_prefetch_weights)
    spec = cell.spec
    weight = torch.arange(spec["n"] * spec["k"], device="cuda", dtype=torch.bfloat16)
    weight = weight.reshape(spec["n"], spec["k"])
    weights = (weight.t(), weight.clone())
    expected = tuple(w.clone() for w in weights)
    ergo_prefetch_weights.reference(expected)
    plan.prefetch(QUERY_ROWS, *weights)
    plan.finish()
    torch.testing.assert_close(weights, expected, rtol=0, atol=0)
