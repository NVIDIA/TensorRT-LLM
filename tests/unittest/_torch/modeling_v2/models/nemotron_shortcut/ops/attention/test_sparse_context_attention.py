# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for CuTe DSL sparse context attention over decoded f16 K/V (sparse_context_attention)."""

from __future__ import annotations

import pytest
import torch

cutlass = pytest.importorskip("cutlass")
cute_attention = pytest.importorskip(
    "tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.sparse_context_attention"
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_union import (  # noqa: E402
    index_union,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="requires Blackwell SM100/SM103/SM107 (2-CTA tcgen05)",
)

DEV = "cuda"
TOPK = 192
D = 128


def _assert_rowwise_close(out: torch.Tensor, ref: torch.Tensor, rel_tol: float = 5e-3) -> None:
    """Compare outputs per (row, head) so empty rows stay exact zero and errors cannot hide."""
    out_f = out.float()
    ref_f = ref.float()
    assert not bool(out_f.isnan().any()), "output contains NaN"
    assert not bool(ref_f.isnan().any()), "reference contains NaN"
    ref_norm = ref_f.norm(dim=-1)
    zero_rows = ref_norm == 0
    if bool(zero_rows.any()):
        assert float(out_f[zero_rows].abs().max()) == 0.0, "empty row produced non-zero output"
    nonzero = ~zero_rows
    if bool(nonzero.any()):
        err = (out_f - ref_f).norm(dim=-1)[nonzero] / ref_norm[nonzero]
        assert float(err.max()) < rel_tol, f"max rowwise relative L2 error {float(err.max()):.2e}"


def _selection(lengths, gen):
    rows = []
    for n in lengths:
        chosen = torch.randperm(n, generator=gen, device=DEV)[:TOPK]
        row = torch.full((TOPK,), -1, dtype=torch.int32, device=DEV)
        row[: chosen.numel()] = chosen.to(torch.int32)
        rows.append(row)
    return torch.stack(rows)


@pytest.mark.parametrize("cell", cute_attention.sparse_context_attention.CELLS, ids=lambda c: c.why)
def test_sparse_context_attention_certified_cells(cell, certifying):  # noqa: F811
    certifying(cute_attention.sparse_context_attention)
    spec = cell.spec
    heads, kv_heads = spec["heads"], spec["kv_heads"]
    starts, new_rows = list(spec["prefix"]), list(spec["rows"])
    gen = torch.Generator(device=DEV).manual_seed(heads + kv_heads)
    rows_per_item = cute_attention.rows_per_item(heads)
    lengths = [s + i + 1 for s, n in zip(starts, new_rows) for i in range(n)]
    kv_lengths = [s + n for s, n in zip(starts, new_rows)]
    bases = [0, kv_lengths[0]]
    row0, size, kv_base = [], [], []
    offset = 0
    for b, n in enumerate(new_rows):
        for r in range(0, n, rows_per_item):
            row0.append(offset + r)
            size.append(min(rows_per_item, n - r))
            kv_base.append(bases[b])
        offset += n

    def t(x):
        return torch.tensor(x, dtype=torch.int32, device=DEV)

    row0, size, kv_base = t(row0), t(size), t(kv_base)
    length = t(lengths)
    indices = _selection(lengths, gen)
    words = (max(lengths) + 31) // 32
    bits = torch.empty(len(lengths), words, dtype=torch.int32, device=DEV)
    scratch = torch.empty(row0.numel(), 2 * words, dtype=torch.int32, device=DEV)
    union = torch.empty(row0.numel(), words * 32, dtype=torch.int32, device=DEV)
    count = torch.empty(row0.numel(), dtype=torch.int32, device=DEV)
    index_union(indices, length, row0, size, bits, scratch, union, count)
    kv = (torch.randn(2, sum(kv_lengths), kv_heads, D, device=DEV, generator=gen) * 0.5).half()
    q = torch.randn(len(lengths), heads * kv_heads, D, device=DEV, generator=gen).to(torch.bfloat16)
    scales = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32, device=DEV)
    out = torch.empty_like(q)
    args = (q, kv, scales, row0, size, kv_base, union, count, bits, D**-0.5)
    cute_attention.sparse_context_attention(*args, out)
    ref = cute_attention.sparse_context_attention.reference(*args, out)
    _assert_rowwise_close(out, ref)
    order = torch.arange(row0.numel() - 1, -1, -1, device=DEV)
    reordered = torch.empty_like(q)
    cute_attention.sparse_context_attention(
        q,
        kv,
        scales,
        row0[order],
        size[order],
        kv_base[order],
        union[order],
        count[order],
        bits,
        D**-0.5,
        reordered,
    )
    assert torch.equal(reordered, out)
