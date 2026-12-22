# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test actual BF16 context attention, including cached prefixes and subdivided queries."""

from itertools import accumulate

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_paged_prefill import (
    ergo_paged_prefill as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_certified_cells(cell: Cell, certifying) -> None:  # noqa: F811
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    certifying(op)
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    h = cell.spec.get("kv_heads", 1)
    qs = cell.spec["q"]
    kvs = cell.spec["kv"]
    npages = tuple((n + 31) // 32 for n in kvs)
    width = max(npages)
    shared = cell.spec.get("shared", False)
    count = width if shared else sum(npages)
    pages = torch.randperm(count, device="cuda", dtype=torch.int32, generator=g)
    table = torch.empty((len(qs), width), device="cuda", dtype=torch.int32)
    offset = 0
    for r, n in enumerate(npages):
        owned = pages[offset : offset + n]
        table[r, :n] = owned
        table[r, n:] = owned[-1]
        if not shared:
            offset += n

    def i32(x):
        return torch.tensor(x, device="cuda", dtype=torch.int32)

    cu_q = i32(tuple(accumulate(qs, initial=0)))
    cu_kv = i32(tuple(accumulate(kvs, initial=0)))
    lengths = i32(kvs)
    heads = cell.spec.get("group", 8) * h
    q = torch.randn(
        (sum(qs), heads + 2 * h, 128), device="cuda", dtype=torch.bfloat16, generator=g
    )[:, :heads]

    def staged():
        return (
            torch.randn((count, h, 32, 128), device="cuda", generator=g)
            .to(torch.float8_e4m3fn)
            .to(torch.bfloat16)
        )

    k, v = staged(), staged()
    out = torch.empty(q.shape, device="cuda", dtype=q.dtype)
    workspace = torch.zeros(128 << 20, device="cuda", dtype=torch.uint8)
    counter = torch.zeros(1 << 20, device="cuda", dtype=torch.uint8)
    if qs == (1,):
        q.zero_()
        q[..., 0] = 1.03125
        q[..., 1] = 1.0
        k.zero_()
        k[pages[0], 0, 0, :2] = torch.tensor([128.0, -128.0], device="cuda", dtype=k.dtype)
        k[pages[0], 0, 1] = -k[pages[0], 0, 0]
        v[pages[0], 0, 0].fill_(1)
        v[pages[0], 0, 1].fill_(-1)
    args = (q, k, v, table, lengths, cu_q, cu_kv, out, workspace, counter)
    kw = dict(max_q=max(qs), max_kv=max(kvs), enable_pdl=False)
    expected = op.reference(*args, **kw)
    with validating(op):
        actual = op(*args, **kw)
    torch.testing.assert_close(actual, expected, rtol=0.017, atol=0.012)
    if qs == (1,):
        rounded = op.reference(q.to(torch.float8_e4m3fn).to(q.dtype), *args[1:], **kw)
        assert (actual.float() - rounded.float()).abs().min() > 0.25
    if shared:
        # The split pieces describe one causal suffix over the exact same paged history.
        whole = op.reference(
            q,
            k,
            v,
            table[-1:],
            lengths[-1:],
            i32((0, sum(qs))),
            i32((0, kvs[-1])),
            out,
            workspace,
            counter,
            max_q=sum(qs),
            max_kv=kvs[-1],
            enable_pdl=False,
        )
        torch.testing.assert_close(actual, whole, rtol=0.017, atol=0.012)
