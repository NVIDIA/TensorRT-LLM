# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.paged_verify import PagedVerifyPlan
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_paged_verify import (
    ergo_paged_verify as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_certified_cells(cell: Cell, certifying) -> None:  # noqa: F811
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    certifying(op)
    b, r, h = (cell.spec[k] for k in ("batch", "rows", "kv_heads"))
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(cell.seed_base())
    group = cell.spec.get("group", 8)
    plan = PagedVerifyPlan.build(device, r, h, group)
    pages = 17
    q = torch.randn(
        (b * r, h * (group + 2), 128), device=device, dtype=torch.bfloat16, generator=g
    )[:, : h * group, :]
    pool = torch.randn((2 * pages, h, 32, 128), device=device, generator=g).to(torch.float8_e4m3fn)
    table = torch.stack(
        [
            torch.stack(
                [
                    torch.randperm(pages, device=device, generator=g),
                    pages + torch.randperm(pages, device=device, generator=g),
                ]
            )
            for _ in range(b)
        ]
    ).int()
    lengths = torch.randint(r, pages * 32 + 1, (b,), device=device, generator=g, dtype=torch.int32)
    if b == 1 and r == 1:
        lengths.fill_(2)
        q.zero_()
        q[..., 0] = 1.03125
        q[..., 1] = 1.0
        key, value = (int(x) for x in table[0, :, 0])
        kv = torch.zeros((2, h, 128), device=device)
        kv[0, :, :2] = torch.tensor([128.0, -128.0], device=device)
        kv[1] = -kv[0]
        pool[key, :, :2].copy_(kv.transpose(0, 1).to(pool.dtype))
        pool[value, :, 0].fill_(1)
        pool[value, :, 1].fill_(-1)
    elif b > 1:
        lengths[1] = 0
    out = torch.full(q.shape, torch.nan, device=device, dtype=q.dtype)
    args = (q, pool, table, lengths, out, plan)
    expected = op.reference(*args)
    with validating(op):
        actual = op(*args)
    torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.017)
    if b == 1 and r == 1:
        rounded = op.reference(q.to(pool.dtype).to(q.dtype), *args[1:])
        assert (actual - rounded).abs().min() > 0.25


def test_tep16_verification_reuses_projected_kv_across_splits() -> None:
    """Change the number of page splits without overwriting KV from the fused projection."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__default.paged_attention import (
        GlobalAttention,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(920)
    plan = PagedVerifyPlan.build(device, 9, 1, 4, single_tep16=True)
    attention = object.__new__(GlobalAttention)
    attention.query_heads = 4
    attention.verify_plans = {9: plan}
    pages = 1025
    pool = torch.randn((2 * pages, 1, 32, 128), generator=g, device=device).to(torch.float8_e4m3fn)
    stored = pool.view(torch.uint8).clone()
    table = torch.randperm(2 * pages, device=device, generator=g, dtype=torch.int32).view(1, 2, -1)
    lengths = torch.empty(1, dtype=torch.int32, device=device)
    step = SimpleNamespace(
        pools={0: (pool, 0)},
        tables=table.unsqueeze(0),
        lengths=lengths,
        context=SimpleNamespace(q=lengths[:0], rows=0, groups=()),
    )
    qkv = torch.randn((9, 768), generator=g, device=device, dtype=torch.bfloat16)
    qkv[:, 512:] = torch.nan
    q = qkv[:, :512].view(9, 4, 128)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    # Eight pages fit one CTA. The ninth page requires a merge. Padding has no live CTA.
    for length in (256, 257, 32777, 0, 9):
        lengths.fill_(length)
        expected = op.reference(q, pool, table, lengths, out, plan)
        out.fill_(torch.nan)
        with validating(op):
            attention.attend(step, qkv, out, 0, 9, skip_append=True)
        torch.testing.assert_close(out, expected, atol=0.012, rtol=0.017)
    assert torch.equal(pool.view(torch.uint8), stored)
