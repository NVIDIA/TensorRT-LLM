# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 GPU test for the sm_103 dep target's moe_finalize entry."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.moe.moe_finalize import (  # noqa: E501
    HIDDEN,
    TOPK,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.moe.moe_finalize import (  # noqa: E501
    moe_finalize as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires a GB300/SM103 device",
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
    skip_empty = bool(spec.get("skip_empty", False))
    for rows in spec["rows"]:
        permuted, idx, weights = _inputs(rows, spec["local_experts"], seed + rows)
        init_val = 123.0 if skip_empty else float("nan")
        out = torch.full((rows, HIDDEN), init_val, dtype=torch.bfloat16, device="cuda")
        out_init = out.clone()
        op(permuted, idx, weights, out, skip_empty=skip_empty)
        want = op.reference(permuted, idx, weights, out_init, skip_empty=skip_empty)
        assert torch.equal(out.view(torch.int16), want.view(torch.int16)), f"rows {rows}: mismatch"
        empty = (idx < 0).all(dim=1)
        assert bool(empty.any())
        if skip_empty:
            assert bool((out[empty] == init_val).all())
        else:
            assert not bool(out[empty].view(torch.int16).any())

    # Capture and replay the largest row count of the cell.
    rows = spec["rows"][-1]
    static = _inputs(rows, spec["local_experts"], seed + 1000)
    fresh = _inputs(rows, spec["local_experts"], seed + 1001)
    slots = min(static[0].shape[0], fresh[0].shape[0])
    out = torch.full(
        (rows, HIDDEN), 123.0 if skip_empty else 0.0, dtype=torch.bfloat16, device="cuda"
    )
    op(*static, out, skip_empty=skip_empty)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(*static, out, skip_empty=skip_empty)
    static[0][:slots].copy_(fresh[0][:slots])
    static[1].copy_(torch.where(fresh[1] < slots, fresh[1], -1))
    static[2].copy_(fresh[2])
    if skip_empty:
        out.fill_(123.0)
    graph.replay()
    ref_out = torch.full_like(out, 123.0) if skip_empty else torch.empty_like(out)
    want = op(*static, ref_out, skip_empty=skip_empty)
    assert torch.equal(out.view(torch.int16), want.view(torch.int16))
