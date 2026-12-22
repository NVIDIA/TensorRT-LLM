# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact conversion, request boundaries and launch shapes for BF16 context fallback."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.context_scratch import (
    PreparedScratchGroup,
    bf16_context_read,
    plan_groups,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.context_scratch import (
    gather_context_pages as op,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.mixed_kv_append import ContextRows

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401


def _inputs(gather, device, heads=2):
    # Include signed zero and E4M3 subnormals. Avoid NaN payload canonicalization.
    b = (
        torch.arange(12 * heads * 32 * 128, dtype=torch.int32, device=device)
        .byte()
        .reshape(12, heads, 32, 128)
    )
    b += (torch.arange(12, device=device, dtype=torch.uint8) * 17)[:, None, None, None]
    b[(b & 127) == 127] = 1
    pages = b.view(torch.float8_e4m3fn)
    table = torch.tensor(
        [[[3, 2], [7, 6]], [[0, 1], [10, 11]], [[4, 5], [8, 9]]], device=device, dtype=torch.int32
    )
    desc = torch.tensor(gather, device=device, dtype=torch.int32)
    keys = torch.full((4, heads, 32, 128), -111, device=device, dtype=torch.bfloat16)
    return pages, table, desc, 2, keys, keys.clone()


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why)
def test_gather_context_pages(cell, certifying):  # noqa: F811
    certifying(op)
    args = _inputs(cell.spec["gather"], "cuda", cell.spec.get("kv_heads", 2))
    expected = op.reference(*args)
    got = op(*args)
    for a, b in zip(got, expected):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))


def _read_inputs(spec, device):
    from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.context_scratch import (
        ScratchContextReader,
    )

    rows = []
    start = 0
    for n, kv in zip(spec["queries"], spec["kv"]):
        rows.append(ContextRows(start, n, kv, 0))
        start += n
    dev = torch.device(device)
    heads = spec.get("kv_heads", 2)
    (group,) = plan_groups(tuple(rows), frozenset(), 4, 152, kv_heads=heads)
    (call,) = PreparedScratchGroup.prepare(group, dev).calls
    rng = torch.Generator().manual_seed(789)
    k, v = [
        torch.randn(4, heads, 32, 128, generator=rng).to(torch.float8_e4m3fn).bfloat16().to(dev)
        for _ in range(2)
    ]
    if dev.type == "cuda":
        b = ScratchContextReader.prepare(dev, 4, kv_heads=heads)
        b.keys.copy_(k)
        b.values.copy_(v)
    else:
        b = ScratchContextReader(
            k, v, torch.empty(1, dtype=torch.uint8), torch.zeros(1, dtype=torch.uint8)
        )
    q = torch.randn(start, 8 * heads, 128, generator=rng).bfloat16().to(dev)
    return b, call, q, torch.full_like(q, torch.nan)


@pytest.mark.parametrize("cell", bf16_context_read.CELLS, ids=lambda c: c.why)
def test_bf16_context_read(cell, certifying):  # noqa: F811
    certifying(bf16_context_read)
    args = _read_inputs(cell.spec, "cuda")
    expected = bf16_context_read.reference(*args)
    actual = bf16_context_read(*args)
    assert actual is args[-1]
    torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.012)
