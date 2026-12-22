# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the sm120_inproj_ba entry: cells against the fp32 reference, the accuracy claim against fp64,
repeatability, and the guard."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.gemm.sm120_inproj_ba import (  # noqa: E501
    BaWorkspace,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.gemm.sm120_inproj_ba import (  # noqa: E501
    sm120_inproj_ba as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    get_sm_version() != 120, reason="the Qwen3.5-27B fp8 sm_120 tp4 entries are certified on sm_120"
)

DEV = "cuda"


def _build(m: int, n: int, k: int, seed: int):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(m, k, generator=g, device=DEV) * (0.5, 1.0, 4.0)[seed % 3]
    x[:, :16] *= 30.0  # outlier channels
    w = torch.randn(n, k, generator=g, device=DEV) * 0.02
    return x.to(torch.bfloat16), w.to(torch.bfloat16)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    x, w = _build(s["m"], s["n"], s["k"], zlib.crc32(cell.why.encode()) % 2**31)
    ws = BaWorkspace(s["n"], DEV)
    out = op(x, w, ws)
    assert out.shape == (s["m"], s["n"]) and out.dtype == torch.bfloat16
    # Accumulation order only: one-ulp flips at bf16 midpoints.
    assert_within_ulp(out, op.reference(x, w, ws), element_ulp=4.0, rms_ulp=2.0)


@pytest.mark.parametrize("m", [1, 4, 16, 64])
def test_error_vs_fp64_no_worse_than_cublas(m: int) -> None:
    x, w = _build(m, 24, 5120, seed=7)
    ws = BaWorkspace(24, DEV)
    exact = x.double() @ w.double().t()
    ours = (op(x, w, ws).double() - exact).pow(2).mean().sqrt()
    cublas = ((x @ w.t()).double() - exact).pow(2).mean().sqrt()
    assert ours <= cublas * 1.05, (ours.item(), cublas.item())


def test_repeatable_and_counters_reset() -> None:
    x, w = _build(4, 24, 5120, seed=3)
    ws = BaWorkspace(24, DEV)
    first = op(x, w, ws)
    for _ in range(200):
        assert torch.equal(op(x, w, ws), first)
    assert all(int(c.sum()) == 0 for _, c in ws._buckets.values())


def test_workspace_reuse_with_other_inputs() -> None:
    """One workspace across calls with different operands: no partial sum of an earlier call survives."""
    x, w = _build(4, 24, 5120, seed=3)
    ws = BaWorkspace(24, DEV)
    first = op(x, w, ws)
    flipped = op(-x, w, ws)
    assert_within_ulp(flipped, op.reference(-x, w, ws), element_ulp=4.0, rms_ulp=2.0)
    assert torch.equal(
        flipped, -first
    )  # the split order is fixed, so negating the input negates the sum
    x2, w2 = _build(17, 24, 5120, seed=11)
    assert_within_ulp(op(x2, w2, ws), op.reference(x2, w2, ws), element_ulp=4.0, rms_ulp=2.0)
    assert torch.equal(op(x, w, ws), first)


def test_guard_refuses_a_workspace_for_another_n() -> None:
    x, w = _build(4, 24, 5120, seed=2)
    with validating(op), pytest.raises(AssertionError, match="another N"):
        op(x, w, BaWorkspace(128, DEV))


def test_more_than_64_rows_run_the_bf16_gemm() -> None:
    x, w = _build(65, 24, 5120, seed=2)
    with validating(op):
        out = op(x, w, BaWorkspace(24, DEV))
    assert torch.equal(out, torch.nn.functional.linear(x, w))
