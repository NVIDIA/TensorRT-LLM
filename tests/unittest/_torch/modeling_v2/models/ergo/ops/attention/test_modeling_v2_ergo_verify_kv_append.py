# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify-only global KV append: physical writes, rounding and inactive rows."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.verify_kv_append import (
    verify_kv_append as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401


def _inputs(lengths: tuple[int, ...], device: str, rows: int = 9) -> tuple[torch.Tensor, ...]:
    batch = len(lengths)
    g = torch.Generator().manual_seed(473)
    # Views of padded buffers keep both projection and page-table strides noncanonical.
    projection = torch.randn(batch * rows, 1288, generator=g).mul_(16).bfloat16()
    projection[:, 1024:1028] = torch.tensor([512.0, -512.0, 1.0625, 1.1875])
    qkv = projection.to(device)[:, :1280]
    width = (max(lengths) + 31) // 32
    table = torch.full((batch, 2, width + 2), -1, dtype=torch.int32)
    ids = iter(torch.randperm(2 * batch * width, generator=g).tolist())
    for r, n in enumerate(lengths):
        for kv in range(2):
            for page in range((n + 31) // 32):
                table[r, kv, page] = next(ids)
    pool = torch.full((2 * batch * width, 1, 32, 128), -7.0, device=device).to(torch.float8_e4m3fn)
    return (
        qkv,
        pool,
        table.to(device)[:, :, :width],
        torch.tensor(lengths, dtype=torch.int32, device=device),
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_verify_kv_append(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    rows = cell.spec.get("width", 9)
    qkv, pool, table, lengths = _inputs(cell.spec["lengths"], "cuda", rows)
    expected = op.reference(qkv, pool, table, lengths, width=rows)
    projection = qkv.clone()
    actual = op(qkv, pool, table, lengths, width=rows)
    assert actual is pool
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(qkv, projection)
