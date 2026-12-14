# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 output-channel grouping driven from K31GroupedBf16Linear.CELLS, including graph replays."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.fused_a_gemm import k31_fused_a_gemm
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.grouped_bf16_linear import (
    k31_grouped_bf16_linear as op,
)

__extra_import_path__ = ["../../../..", "../.."]
from _k31_utils import on_sm  # noqa: E402
from _validating import certifying  # noqa: E402,F401

pytestmark = on_sm(103, reason="k31_grouped_bf16_linear is certified on sm_103")


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    rows, channels, inputs = cell.spec["m"], cell.spec["n"], cell.spec["k"]
    groups = cell.spec.get("groups", 4)
    rng = torch.Generator(device="cuda").manual_seed(1907 + rows + channels + groups)
    x = torch.randn(rows, inputs, device="cuda", dtype=torch.bfloat16, generator=rng)
    weight = torch.randn(channels, inputs, device="cuda", dtype=torch.bfloat16, generator=rng)
    before = x.clone()

    certifying(op)
    expected = op.reference(x, weight, groups=groups)
    output = op(x, weight, groups=groups)
    assert output.is_contiguous()
    torch.testing.assert_close(output.float(), expected.float(), atol=5e-2, rtol=2e-2)
    if channels == 3584 and inputs == 7168:
        # Also verify parity against the displaced k31_fused_a_gemm latent-down call.
        displaced = k31_fused_a_gemm(x, weight.t())
        torch.testing.assert_close(output.float(), displaced.float(), rtol=2e-2, atol=5e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = op(x, weight, groups=groups)
    for changed in (before.roll(1, 0), -before.roll(3, 1)):
        x.copy_(changed)
        if groups == 56:
            weight.neg_()
        graph.replay()
        torch.testing.assert_close(
            output.float(), op.reference(x, weight, groups=groups).float(), atol=5e-2, rtol=2e-2
        )
