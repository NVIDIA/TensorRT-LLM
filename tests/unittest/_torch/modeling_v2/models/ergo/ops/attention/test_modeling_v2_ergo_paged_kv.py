# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit-scale page writes and staging are bit-exact, including preserved prefix/sentinel pages."""

from itertools import accumulate

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_paged_kv import (
    ergo_append_kv,
    ergo_stage_kv,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)


def _i32(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


@pytest.mark.parametrize("cell", ergo_append_kv.CELLS, ids=[c.why for c in ergo_append_kv.CELLS])
def test_append(cell, certifying):  # noqa: F811
    op = ergo_append_kv
    certifying(op)
    h = cell.spec.get("kv_heads", 1)
    q = cell.spec["ctx"]
    gen_q = 9 if q else 1
    ctx_kv = tuple(n + 25 for n in q)
    lengths = (*ctx_kv, 34, 0)
    g = torch.Generator(device="cuda").manual_seed(27)
    width = (cell.spec.get("group", 8) + 2) * h * 128
    qkv = (400 * torch.randn((sum(q) + 2 * gen_q, width), device="cuda", generator=g)).bfloat16()
    original = qkv.clone()
    table = torch.randperm(len(lengths) * 4, device="cuda", generator=g, dtype=torch.int32).view(
        len(lengths), 2, 2
    )
    pool = torch.ones((table.numel() + 1, h, 32, 128), device="cuda", dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    args = (
        qkv,
        pool,
        table,
        _i32(lengths),
        _i32(tuple(accumulate(q, initial=0))),
        _i32(q),
        _i32(ctx_kv),
    )
    kwargs = dict(context_rows=sum(q), gen_q=gen_q, max_q=max((*q, gen_q)))
    expected = op.reference(*args, **kwargs)
    with validating(op):
        actual = op(*args, **kwargs)
    torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)
    assert torch.equal(qkv, original)


@pytest.mark.parametrize("cell", ergo_stage_kv.CELLS, ids=[c.why for c in ergo_stage_kv.CELLS])
def test_stage(cell, certifying):  # noqa: F811
    op = ergo_stage_kv
    certifying(op)
    h = cell.spec.get("kv_heads", 1)
    pages = cell.spec["pages"]
    width = max(pages)
    g = torch.Generator(device="cuda").manual_seed(81)
    table = torch.randperm(
        (len(pages) + 1) * 2 * width, device="cuda", generator=g, dtype=torch.int32
    ).view(len(pages) + 1, 2, width)
    pool = torch.randn((table.numel(), h, 32, 128), device="cuda", generator=g).to(
        torch.float8_e4m3fn
    )
    original = pool.clone()
    k = torch.full((sum(pages) + 1, h, 32, 128), -701.0, device="cuda", dtype=torch.bfloat16)
    v = torch.full_like(k, 701.0)
    args = (
        pool,
        table,
        _i32(tuple(range(len(pages), 0, -1))),
        _i32(pages),
        _i32(tuple(accumulate(pages, initial=0))[:-1]),
        k,
        v,
    )
    lengths = cell.spec.get("lengths")
    compact = (
        None
        if lengths is None
        else (_i32(tuple(accumulate(lengths, initial=3))[:-1]), _i32(lengths))
    )
    expected = op.reference(*args, max_pages=width, compact=compact)
    with validating(op):
        actual = op(*args, max_pages=width, compact=compact)
    for x, y in zip(actual, expected, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert torch.equal(pool.view(torch.uint8), original.view(torch.uint8))
