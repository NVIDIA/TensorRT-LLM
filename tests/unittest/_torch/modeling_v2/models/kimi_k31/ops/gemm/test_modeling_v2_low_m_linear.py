# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate every declared BF16 low-M plan cell and the generation projection selectors."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import (
    k31_low_m_linear as op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import low_m_choice
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import (
    K31_LOW_M_PLANS,
    k31_low_m_plan,
)

__extra_import_path__ = ["../../../..", "../.."]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

assert torch.cuda.is_available(), "low_m_linear requires a CUDA device"
if torch.cuda.get_device_capability() != (10, 3):
    pytest.skip(
        "low_m_linear is certified on SM 10.3, where the MXFP4 targets' low-M plans run",
        allow_module_level=True,
    )

CELLS = op.CELLS


def _build(m, n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).to(torch.bfloat16)
    return x, w


def _kind(choice):
    return "cublas" if choice is None else choice[0]


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, monkeypatch) -> None:
    s = cell.spec
    if (
        s["layout"] == "gb300_dep_output"
        and torch.cuda.get_device_properties(0).multi_processor_count != 152
    ):
        pytest.skip("The output tactic requires the full 152-SM GB300")
    if s["layout"] == "gb300_dep_output":
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
        plan = k31_low_m_plan(24, True)
    else:
        plan = K31_LOW_M_PLANS[s["layout"]]
    x, w = _build(s["m"], s["n"], s["k"], seed=zlib.crc32(cell.why.encode()) % 2**31)
    assert _kind(low_m_choice(plan, x, w)) == s["kind"], "the plan's branch for this cell moved"
    with validating(op):
        out = op(x, w, plan, True)
    ref = op.reference(x, w, plan, True)
    # One BF16 rounding of an FP32 sum taken in another order (see test_modeling_v2_fused_a_gemm).
    assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.5)

    if s["layout"] == "gb300_dep_output":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = op(x, w, plan, True)
        x.neg_()
        graph.replay()
        assert_within_ulp(captured, op.reference(x, w, plan, True), element_ulp=2.0, rms_ulp=0.5)


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (24, 3584, 7168),
        (30, 7168, 3584),
        (72, 14560, 7168),
        (72, 7168, 12288),
        (30, 67584, 7168),
    ],
)
def test_dep16_splitkc_projections(m: int, n: int, k: int) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import (
        K31_LOW_M_PLAN_DEP16,
    )

    x, w = _build(m, n, k, seed=2000 + m + n)
    choice = low_m_choice(K31_LOW_M_PLAN_DEP16, x, w)
    assert choice is not None and choice[0] == "splitkc"
    args = x, w, K31_LOW_M_PLAN_DEP16, True
    assert_within_ulp(op(*args), op.reference(*args), element_ulp=2.0, rms_ulp=0.5)
