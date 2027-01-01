# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


def _selection(lengths, gen, topk):
    rows = []
    for n in lengths:
        chosen = torch.randperm(n, generator=gen, device=DEV)[:topk]
        row = torch.full((topk,), -1, dtype=torch.int32, device=DEV)
        row[: chosen.numel()] = chosen.to(torch.int32)
        rows.append(row)
    return torch.stack(rows)


@pytest.mark.parametrize(
    "op,cell",
    [
        pytest.param(op, cell, id=cell.why)
        for op in (
            cute_attention.sparse_context_attention,
            cute_attention.fused_sparse_context_attention,
        )
        for cell in op.CELLS
    ],
)
def test_sparse_context_attention_certified_cells(op, cell, certifying):  # noqa: F811
    fused = op is cute_attention.fused_sparse_context_attention
    if fused and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("Fused context packing requires SM107")
    certifying(op)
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
    if kv_heads == 1:
        # Leave one gap before a separate item with no selected keys.
        size[-1] -= 2
        row0.append(offset - 1)
        size.append(1)
        kv_base.append(bases[-1])

    def t(x):
        return torch.tensor(x, dtype=torch.int32, device=DEV)

    row0, size, kv_base = t(row0), t(size), t(kv_base)
    length = t(lengths)
    indices = _selection(lengths, gen, spec.get("topk", TOPK))
    kv = (torch.randn(2, sum(kv_lengths), kv_heads, D, device=DEV, generator=gen) * 0.5).half()
    pad = int(fused and kv_heads > 1)
    q = torch.randn(len(lengths), heads * kv_heads + pad, D, device=DEV, generator=gen)
    q = q.to(torch.bfloat16)[:, : heads * kv_heads]
    scales = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32, device=DEV)
    out = torch.full_like(q, 7)
    if kv_heads == 1:
        indices[-1] = -1

    def check_empty_items(*tail, **kwargs):
        args = (q, kv, scales, row0[:0], size[:0], kv_base[:0], *tail, out)
        ref = op.reference(*args, **kwargs)
        assert (ref == 7).all()
        assert op(*args, **kwargs) is out and (out == 7).all()

    if fused:
        if kv_heads == 1:
            check_empty_items(indices, length, max(lengths), D**-0.5, use_pdl=spec["pdl"])
        args = (q, kv, scales, row0, size, kv_base, indices, length, max(lengths), D**-0.5)
        ref = op.reference(*args, out, use_pdl=spec["pdl"])
        assert (out == 7).all()
        if kv_heads == 1:
            assert (ref[-2] == 7).all() and not ref[-1].count_nonzero()
        op(*args, out, use_pdl=spec["pdl"])
        _assert_rowwise_close(out, ref)
        return

    words = (max(lengths) + 31) // 32
    bits = torch.empty(len(lengths), words, dtype=torch.int32, device=DEV)
    scratch = torch.empty(row0.numel(), 2 * words, dtype=torch.int32, device=DEV)
    union = torch.empty(row0.numel(), words * 32, dtype=torch.int32, device=DEV)
    count = torch.empty(row0.numel(), dtype=torch.int32, device=DEV)
    index_union(indices, length, row0, size, bits, scratch, union, count)
    if kv_heads == 1:
        check_empty_items(union[:0], count[:0], bits, D**-0.5)
    args = (q, kv, scales, row0, size, kv_base, union, count, bits, D**-0.5)
    ref = op.reference(*args, out)
    assert (out == 7).all()
    if kv_heads == 1:
        assert (ref[-2] == 7).all() and not ref[-1].count_nonzero()
    op(*args, out)
    _assert_rowwise_close(out, ref)
    if kv_heads == 1:
        # A zero-width union must clear only the covered row, even with no storage for keys.
        assert count[-1] == 0
        empty = torch.full_like(q, 7)
        op(
            q,
            kv,
            scales,
            row0[-1:],
            size[-1:],
            kv_base[-1:],
            union[-1:, :0],
            count[-1:],
            bits,
            D**-0.5,
            empty,
        )
        assert (empty[:-1] == 7).all() and not empty[-1].count_nonzero()
    order = torch.arange(row0.numel() - 1, -1, -1, device=DEV)
    reordered = torch.full_like(q, 7)
    op(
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
