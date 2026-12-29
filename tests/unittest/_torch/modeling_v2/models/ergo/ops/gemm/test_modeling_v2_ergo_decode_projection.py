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
        qkv = cell.spec["projection"] == "qkv"
        plan = SharedProjectionPlan(
            x.device,
            route_rows=range(0),
            qkv_rows=rows if qkv else range(0),
            output_rows=range(0) if qkv else rows,
        )
        pdl = True
    args = (x, weight.t(), cell.spec["projection"], plan, True, pdl)
    out = ergo_decode_projection(*args)
    ref = ergo_decode_projection.reference(*args)
    # FP32 reduction order can move an output across the BF16 rounding boundary.
    assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.5)


# MV2-EXCEPTION(unit-test): the short ring promises the full ring's bits
def test_short_ring_matches_full_ring() -> None:
    """The TEP8 joint and QKV grids staged in the smaller ring give the same bits."""
    rows = range(2 * QUERY_ROWS, 4 * QUERY_ROWS + 1, QUERY_ROWS)
    device = torch.device("cuda")
    full = SharedProjectionPlan(device, rows, qkv_rows=rows)
    short = SharedProjectionPlan(device, rows, qkv_rows=rows, fit_rows=rows)
    rng = torch.Generator(device="cuda").manual_seed(31)
    up = (0.02 * torch.randn(1024, 8192, device="cuda", generator=rng)).bfloat16()
    router = (0.02 * torch.randn(256, 8192, device="cuda", generator=rng)).bfloat16()
    qkv = (0.02 * torch.randn(1280, 8192, device="cuda", generator=rng)).bfloat16()
    for n in rows:
        x = torch.randn(n, 8192, device="cuda", generator=rng).bfloat16()
        a = full.up_router(x, up.t(), router)
        b = short.up_router(x, up.t(), router)
        assert all(torch.equal(p, q) for p, q in zip(a, b, strict=True))
        assert torch.equal(full.qkv(x, qkv.t()), short.qkv(x, qkv.t()))


# MV2-EXCEPTION(unit-test): the loose grids promise the gang-scheduled grids' bits
def test_loose_joint_matches_cooperative() -> None:
    """The TEP8 joint grids of five to ten requests give the same bits without gang scheduling."""
    rows = range(5 * QUERY_ROWS, 10 * QUERY_ROWS + 1, QUERY_ROWS)
    device = torch.device("cuda")
    gang = SharedProjectionPlan(device, rows)
    loose = SharedProjectionPlan(device, rows, loose_rows=rows)
    rng = torch.Generator(device="cuda").manual_seed(37)
    up = (0.02 * torch.randn(1024, 8192, device="cuda", generator=rng)).bfloat16()
    router = (0.02 * torch.randn(256, 8192, device="cuda", generator=rng)).bfloat16()
    for n in rows:
        x = torch.randn(n, 8192, device="cuda", generator=rng).bfloat16()
        a = gang.up_router(x, up.t(), router)
        # Repeated launches reuse the counters that the previous grid re-armed.
        for _ in range(3):
            b = loose.up_router(x, up.t(), router)
            assert all(torch.equal(p, q) for p, q in zip(a, b, strict=True))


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
