# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_draft_linear entry: the TP8 Eagle3 drafter's BF16 linears, on the low-M kernel the
load-time plan lists for the call or on cuBLAS, over its ``CELLS`` against its fp64 reference.

The plan is built as the ModelCore builds it (``M3Eagle3Draft.prebuild_linears``: every (N, K, rows) the drafter's
tactic table certifies, compiled before the call). Each cell asserts the path the plan gives it (``lowm``) and holds the
output to the reference within the low-M band (``_m3_draft_lowm_cases``: two BF16 ulps of the row scale, 0.1 ulp RMS;
derived there for an fp32 sum against the fp64 one, which covers cuBLAS's fp32 accumulation as well).
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.gemm.m3_draft_linear import (  # noqa: E501
    DraftLinearPlan,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.gemm.m3_draft_linear import (  # noqa: E501
    m3_draft_linear as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.gemm.m3_draft_lowm import (  # noqa: E501
    m3_draft_lowm,
    tactic_for,
)

__extra_import_path__ = ["../../../..", "../../ops/gemm"]
from _m3_draft_lowm_cases import (  # noqa: E402 — needs the path declared above
    ELEMENT_ULP,
    RMS_ULP,
    build,
)
from _validating import assert_within_ulp, validating  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("m3_draft_linear requires a CUDA device", allow_module_level=True)


@pytest.fixture(scope="module")
def plan() -> DraftLinearPlan:
    """The ModelCore's plan: every covered (N, K, rows) compiled (each run once on zeros, as at load)."""
    lowm = {}
    for (n, k), m in sorted(modeling.DRAFT_LOWM.keys):
        kind, tactic = tactic_for(n, k, m)
        w = torch.zeros(n, k, dtype=torch.bfloat16, device="cuda")
        m3_draft_lowm(
            torch.zeros(m, k, dtype=torch.bfloat16, device="cuda"),
            w,
            torch.empty(m, n, dtype=torch.bfloat16, device="cuda"),
            kind,
            tactic,
            True,
            True,
        )
        lowm[(n, k, m)] = (kind, tactic)
    return DraftLinearPlan(lowm=lowm, pdl=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, plan) -> None:
    (n, k), m = cell.spec["nk"], cell.spec["m"]
    x, w = build(n, k, m, seed=zlib.crc32(cell.why.encode()) % 2**31)
    if cell.spec.get("strided"):
        wide = torch.zeros(m, 2 * k, dtype=torch.bfloat16, device="cuda")
        wide[:, :k] = x
        x = wide[:, :k]
    # The path the plan gives the cell: the low-M kernel of its kind, or cuBLAS.
    lowm = plan.lowm.get((n, k, m)) if x.is_contiguous() else None
    assert (lowm[0] if lowm else None) == cell.spec["lowm"]
    with validating(op):
        out = op(x, w, plan)
    torch.cuda.synchronize()
    assert out.shape == (m, n) and out.dtype is torch.bfloat16
    assert_within_ulp(out, op.reference(x, w, plan), element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP)
    # A push target given to the call: only a split-K low-M call pushes (the boundary then runs prepushed).
    assert op.pushes(x, w, plan, (0, 0, 0, 8, 8)) is (cell.spec["lowm"] == "s")
    assert op.pushes(x, w, plan, None) is False
