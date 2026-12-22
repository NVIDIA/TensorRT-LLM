# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Global page writes in a TP4 context-carrying step, including protected prefix slots."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.mixed_kv_append import (
    MixedAppendPlan,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.mixed_kv_append import (
    mixed_kv_append as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401


def _inputs(spec, device):
    q, kv, floors, gen = (spec[key] for key in ("queries", "kv", "floors", "gen"))
    heads, width = spec.get("kv_heads", 2), spec.get("width", 9)
    all_kv = kv + gen
    n, w = len(all_kv), (max(all_kv) + 31) // 32
    # Distinct physical K/V pages, padded strides and unused rows with invalid IDs.
    table = torch.full((n + 2, 2, w + 3), -1, dtype=torch.int32)
    rng = torch.Generator().manual_seed(947)
    ids = iter(torch.randperm(2 * n * w, generator=rng).tolist())
    for r, length in enumerate(all_kv):
        for plane in range(2):
            for page in range((length + 31) // 32):
                table[r, plane, page] = next(ids)
    pool = torch.full((2 * n * w, heads, 32, 128), -99, device=device).to(torch.float8_e4m3fn)
    projection = (
        torch.randn(sum(q) + width * len(gen), heads * 1280 + 8, generator=rng).mul_(17).bfloat16()
    )
    projection[:, 1024 * heads : 1024 * heads + 4] = torch.tensor([512.0, -512.0, 1.0625, 1.1875])
    # The raw winner uses the logical host lengths for context, not the reserved device lengths.
    lengths = torch.tensor(
        tuple(a + 8 for a in kv) + gen + (-1, -1), dtype=torch.int32, device=device
    )
    plan = (
        MixedAppendPlan.prepare(
            q,
            kv,
            write_floors=floors,
            generations=len(gen),
            generation_width=width,
            device=torch.device(device),
        )
        if q
        else MixedAppendPlan.generation_only(width, lengths[: len(gen)])
    )
    return plan, projection.to(device)[:, : heads * 1280], pool, table.to(device)[:, :, :w], lengths


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_mixed_kv_append(cell, certifying):  # noqa: F811
    certifying(op)
    plan, qkv, pages, table, lengths = _inputs(cell.spec, "cuda")
    expected = op.reference(plan, qkv, pages, table, lengths)
    before = qkv.clone()
    assert op(plan, qkv, pages, table, lengths) is pages
    assert torch.equal(pages.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(qkv, before)
