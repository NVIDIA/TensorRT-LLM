# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 GPU test for the sm_107 dep target's moe_finalize entry."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.moe.moe_finalize import (  # noqa: E501
    HIDDEN,
    TOPK,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.moe.moe_finalize import (  # noqa: E501
    moe_finalize as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires a VR200/SM107 device",
)

EXPERTS = 128


def _inputs(rows: int, local: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.argsort(torch.rand(rows, EXPERTS, generator=g, device="cuda"), dim=1)[:, :TOPK]
    ids[: max(rows // 8, 1)] = torch.arange(local, local + TOPK, device="cuda")
    inside = ids < local
    idx = torch.full((rows, TOPK), -1, dtype=torch.int32, device="cuda")
    slots = int(inside.sum())
    idx[inside] = torch.randperm(slots, generator=g, device="cuda").to(torch.int32)
    permuted = (torch.randn(slots + 128, HIDDEN, generator=g, device="cuda") * 4).to(torch.bfloat16)
    weights = torch.softmax(torch.randn(rows, TOPK, generator=g, device="cuda"), dim=1).to(
        torch.bfloat16
    )
    return permuted, idx, weights


@pytest.mark.parametrize("cell", op.CELLS, ids=[cell.why[:48] for cell in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec, seed = cell.spec, cell.seed_base()
    for rows in spec["rows"]:
        permuted, idx, weights = _inputs(rows, spec["local_experts"], seed + rows)
        out = torch.full((rows, HIDDEN), float("nan"), dtype=torch.bfloat16, device="cuda")
        op(permuted, idx, weights, out)
        want = op.reference(permuted, idx, weights, torch.empty_like(out))
        assert torch.equal(out.view(torch.int16), want.view(torch.int16)), f"rows {rows}: mismatch"
        empty = (idx < 0).all(dim=1)
        assert bool(empty.any()) and not bool(out[empty].view(torch.int16).any())

    # Capture and replay the largest row count of the cell.
    rows = spec["rows"][-1]
    static = _inputs(rows, spec["local_experts"], seed + 1000)
    fresh = _inputs(rows, spec["local_experts"], seed + 1001)
    slots = min(static[0].shape[0], fresh[0].shape[0])
    out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    op(*static, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(*static, out)
    static[0][:slots].copy_(fresh[0][:slots])
    static[1].copy_(torch.where(fresh[1] < slots, fresh[1], -1))
    static[2].copy_(fresh[2])
    graph.replay()
    want = op(*static, torch.empty_like(out))
    assert torch.equal(out.view(torch.int16), want.view(torch.int16))
