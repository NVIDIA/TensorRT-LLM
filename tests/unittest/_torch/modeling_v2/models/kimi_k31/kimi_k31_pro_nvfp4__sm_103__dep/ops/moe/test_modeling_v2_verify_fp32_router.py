# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FP32 router channel groups preserve logits and top-16 across BF16-widened and FP32 weights."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.moe.verify_fp32_router import (
    dep24_verify_fp32_router as op,
)

__extra_import_path__ = ["../../../../..", "../../.."]
from _k31_utils import on_sm  # noqa: E402
from _validating import certifying  # noqa: E402,F401

pytestmark = on_sm(103, reason="SM103 DEP24 FP32 router")


@torch.no_grad()
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
@pytest.mark.parametrize("weight_mode", ["bf16_widened", "native_fp32"])
def test_verify_fp32_router_replay(monkeypatch, cell, weight_mode: str, certifying):  # noqa: F811
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    rows = cell.spec["rows"]
    hidden = cell.spec["hidden"]
    experts = cell.spec["experts"]
    gen = torch.Generator(device="cuda").manual_seed(
        201440 + (0 if weight_mode == "bf16_widened" else 1)
    )

    x = torch.randn((rows, hidden), device="cuda", generator=gen, dtype=torch.bfloat16).float()
    if weight_mode == "bf16_widened":
        weight = torch.randn(
            (experts, hidden), device="cuda", generator=gen, dtype=torch.bfloat16
        ).float()
    else:
        weight = torch.randn((experts, hidden), device="cuda", generator=gen, dtype=torch.float32)
    bias = torch.randn((experts,), device="cuda", generator=gen, dtype=torch.float32) * 0.01

    certifying(op)

    def check(output):
        ref = op.reference(x, weight)
        torch.testing.assert_close(output, ref, atol=5e-2, rtol=2e-2)
        scores_got = torch.sigmoid(output) + bias
        scores_ref = torch.sigmoid(ref) + bias
        assert torch.equal(scores_got.topk(16).indices, scores_ref.topk(16).indices)

    check(op(x, weight))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = op(x, weight)
    for i in (0, 3):
        if i:
            x.zero_()
        else:
            x.copy_(-x.roll(7, 1))
        graph.replay()
        check(output)
