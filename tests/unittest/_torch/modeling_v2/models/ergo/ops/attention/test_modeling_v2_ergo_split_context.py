# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read native split outputs using an independent dense attention reference."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_split_context import (
    ContextWorkspace,
    SplitContextBatch,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_split_context import (
    ergo_split_context as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_certified_cells(cell: Cell, certifying) -> None:  # noqa: F811
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    certifying(op)
    qs = cell.spec["q"]
    kvs = cell.spec["kv"]
    splits = cell.spec["splits"]
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    kt = sum((n + 31) // 32 for n in kvs)

    def gen(*dims):
        return torch.randn(dims, device="cuda", generator=g, dtype=torch.bfloat16)

    k, v = [gen(kt, 1, 32, 128).to(torch.float8_e4m3fn).to(torch.bfloat16) for _ in (0, 1)]
    q = gen(sum(qs) + len(qs), 1280)[:, :1024].view(-1, 8, 128)
    out = torch.full(q.shape, 29.0, dtype=q.dtype, device=q.device)
    ws = ContextWorkspace.build(k, v, sum(qs) * splits)
    ws.partial.fill_(torch.nan)
    ws.logsumexp.fill_(torch.nan)
    block = 2 if max(qs) <= 2 else 4 if max(qs) <= 16 else 8 if max(qs) <= 64 else 16
    first = keys = compact = 0
    tiles = []
    idx = []
    for rows, visible in zip(qs, kvs, strict=True):
        first += 1
        tiles.extend((off, rows, visible, keys, first, compact) for off in range(0, rows, block))
        idx.extend(range(first, first + rows))
        compact += rows
        first += rows
        # A masked tail may contain NaNs and not an implicit second request's keys.
        for t in (k, v):
            t.view(-1, 128)[keys + visible : keys + ((visible + 31) // 32) * 32].fill_(torch.nan)
        keys += ((visible + 31) // 32) * 32
    b = SplitContextBatch(
        torch.tensor(tiles, dtype=torch.int32, device=q.device),
        torch.tensor(idx, dtype=torch.int32, device=q.device),
        splits,
        block,
    )
    if qs == (1,):
        q.zero_()
        q[..., 0] = 1.03125
        q[..., 1] = 1.0
        k.zero_()
        v.zero_()
        k[0, 0, 0, :2] = torch.tensor([128.0, -128.0], device=q.device)
        k[0, 0, 1] = -k[0, 0, 0]
        v[0, 0, 0].fill_(1)
        v[0, 0, 1].fill_(-1)
    expected = op.reference(q, ws, b, out)
    with validating(op):
        actual = op(q, ws, b, out)
    torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.017)
    assert not ws.partial.isnan().any() and not ws.logsumexp.isnan().any()
    if qs == (1,):
        rounded = op.reference(q.to(torch.float8_e4m3fn).to(torch.bfloat16), ws, b, out)
        assert (actual[1].float() - rounded[1].float()).abs().min() > 0.25
