# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certified-cell and bitwise tests for fused MoE router and routing tail OpWrappers."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.moe.router import (
    MAX_GEMV_ROWS,
    router_partials,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.moe.fused_router import (
    fused_router,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.moe.routing_tail import (
    routing_tail,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")

SCALE = 2.5


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.view(torch.int32), b.view(torch.int32))


def _ref_routing_weights(
    logits: torch.Tensor, bias: torch.Tensor, topk: int, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.topk(logits + bias, topk, dim=-1, sorted=False).indices
    return routing_tail.reference(logits, ids, scale)


@pytest.mark.parametrize("cell", fused_router.CELLS, ids=lambda c: c.why[:48])
def test_fused_router_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    certifying(fused_router)
    rows = cell.spec["rows"]
    hidden = cell.spec["hidden"]
    experts = cell.spec["experts"]
    topk = cell.spec["topk"]
    g = torch.Generator(device="cuda").manual_seed(rows * 37 + topk)
    x = torch.randn(rows, hidden, generator=g, device="cuda").to(torch.bfloat16)
    weight = (torch.randn(experts, hidden, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    bias = torch.randn(experts, generator=g, device="cuda") * 0.1
    weights, ids = fused_router(x, weight.t(), bias, topk, SCALE)
    ref_w, ref_ids = fused_router.reference(x, weight.t(), bias, topk, SCALE)
    torch.testing.assert_close(weights, ref_w, rtol=1e-4, atol=1e-4)
    assert torch.equal(ids, ref_ids)
    # Exact bitwise check against pure PyTorch routing on the kernel's own logits.
    if rows <= MAX_GEMV_ROWS:
        part = router_partials(x, weight)
        logits = part[0].clone()
        for split in range(1, part.shape[0]):
            logits += part[split]
        torch.testing.assert_close(
            logits, cublas_mm(x, weight.t(), out_dtype=torch.float32), rtol=1e-5, atol=1e-5
        )
    else:
        logits = cublas_mm(x, weight.t(), out_dtype=torch.float32)
    exact_w, exact_ids = _ref_routing_weights(logits, bias, topk, SCALE)
    assert torch.equal(ids, exact_ids)
    assert _same_bits(weights, exact_w)


@pytest.mark.parametrize("cell", routing_tail.CELLS, ids=lambda c: c.why[:48])
def test_routing_tail_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    certifying(routing_tail)
    rows = cell.spec["rows"]
    experts = cell.spec["experts"]
    topk = cell.spec["topk"]
    g = torch.Generator(device="cuda").manual_seed(rows * 19 + topk)
    logits = torch.randn(rows, experts, generator=g, device="cuda", dtype=torch.float32)
    bias = torch.randn(experts, generator=g, device="cuda", dtype=torch.float32) * 0.1
    ids = torch.topk(logits + bias, topk, dim=-1, sorted=False).indices
    weights, indices = routing_tail(logits, ids, SCALE)
    ref_w, ref_idx = routing_tail.reference(logits, ids, SCALE)
    assert torch.equal(indices, ref_idx)
    assert _same_bits(weights, ref_w)
