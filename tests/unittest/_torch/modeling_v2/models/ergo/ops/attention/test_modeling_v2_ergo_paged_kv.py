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
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_sliding_attention import (
    SlidingAttention,
    ergo_sliding_attention,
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


@pytest.fixture(scope="module")
def sliding_plan() -> SlidingAttention:
    return SlidingAttention(torch.device("cuda", torch.cuda.current_device()), enable_pdl=True)


@pytest.mark.parametrize(
    "cell", ergo_sliding_attention.CELLS, ids=[c.why for c in ergo_sliding_attention.CELLS]
)
def test_sliding_verify(cell, sliding_plan: SlidingAttention, certifying) -> None:  # noqa: F811
    """The pool must match byte for byte, including all slots outside this append."""
    op = ergo_sliding_attention
    certifying(op)
    length = cell.spec["length"]
    start = max(0, length - 512 - 8) // 32
    end = (length + 31) // 32
    live = end - start
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    # Keep the table stride larger than the active width. Evicted pages have invalid IDs.
    table = torch.full((1, 2, end + 3), -1, device="cuda", dtype=torch.int32)
    table[0, :, start:end] = torch.randperm(
        2 * live, device="cuda", dtype=torch.int32, generator=g
    ).view(2, live)
    pool = torch.randn((2 * live + 2, 1, 32, 128), device="cuda", generator=g).bfloat16()
    if length % 32:
        # Unwritten values must never enter the product, even with zero probability.
        pool[table[0, 1, end - 1], 0, length % 32 :].fill_(torch.nan)
    qkv = torch.randn((9, 776), device="cuda", generator=g).bfloat16()[:, :768]
    qkv[:, -1] = -0.0
    original = qkv.clone()
    storage = torch.full((9, 520), torch.nan, dtype=torch.bfloat16, device="cuda")
    args = sliding_plan, qkv, pool, table, _i32([length]), storage[:, :512]
    expected, pages = op.reference(*args)
    with validating(op):
        actual, written = op(*args)
    assert torch.equal(written.view(torch.uint8), pages.view(torch.uint8))
    assert torch.equal(qkv, original) and storage[:, 512:].isnan().all()
    # Match the BF16 probability rounding tolerance of the paged verification op.
    torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.017)
