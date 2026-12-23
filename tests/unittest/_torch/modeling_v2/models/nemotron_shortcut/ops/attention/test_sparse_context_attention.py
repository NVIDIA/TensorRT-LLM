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
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.attention import (  # noqa: E402
    sparse_context_attention as cute_kernel,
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


def test_constructor_rejects_unsupported_pipeline_depth() -> None:
    """Verify SparseCtxFmhaSm100 rejects depth outside (1, 2) even when kv_stages is large."""
    for bad_depth in (0, 3, 4):
        with pytest.raises(ValueError, match=r"depth in \(1, 2\)"):
            cute_attention.SparseCtxFmhaSm100(
                16, D, cutlass.Float16, cutlass.BFloat16, kv_stages=16, depth=bad_depth
            )


def test_compiled_gates_use_pdl_before_cache_key(monkeypatch) -> None:
    """Verify compiled() resolves default and explicit use_pdl via get_env_enable_pdl()."""
    seen: list[dict[str, object]] = []

    def fake_compile(heads: int, head_dim: int, options: tuple):
        seen.append(dict(options))
        return (heads, head_dim, options)

    monkeypatch.setattr(cute_kernel, "_compile", fake_compile)
    monkeypatch.setattr(cute_kernel, "get_env_enable_pdl", lambda: False)
    cute_kernel.compiled(16, D)
    cute_kernel.compiled(16, D, use_pdl=True)
    monkeypatch.setattr(cute_kernel, "get_env_enable_pdl", lambda: True)
    cute_kernel.compiled(16, D)
    cute_kernel.compiled(16, D, use_pdl=False)
    assert [opts["use_pdl"] for opts in seen] == [False, False, True, False]


def test_empty_union_produces_zero_output() -> None:
    """Verify union.shape == (1, 0) and union_count == [0] produce exact zero output."""
    heads, kv_heads = 16, 1
    q = torch.randn(4, heads * kv_heads, D, dtype=torch.bfloat16, device=DEV)
    kv = torch.randn(2, 16, kv_heads, D, dtype=torch.float16, device=DEV)
    scales = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32, device=DEV)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([4], dtype=torch.int32, device=DEV)
    kv_base = torch.tensor([0], dtype=torch.int32, device=DEV)
    union = torch.empty((1, 0), dtype=torch.int32, device=DEV)
    count = torch.tensor([0], dtype=torch.int32, device=DEV)
    bits = torch.zeros((4, 1), dtype=torch.int32, device=DEV)
    out = torch.full_like(q, 7.0)

    args = (q, kv, scales, row0, size, kv_base, union, count, bits, D**-0.5)
    cute_attention.sparse_context_attention.is_valid(*args, out)
    cute_attention.sparse_context_attention(*args, out)
    ref = cute_attention.sparse_context_attention.reference(*args, out)
    assert float(out.abs().max()) == 0.0
    assert float(ref.abs().max()) == 0.0


def test_empty_row_beside_nonempty_rows_and_unset_bits() -> None:
    """Verify an empty row stays zero beside nonempty rows with distinct bitmasks and ragged lengths."""
    heads, kv_heads = 16, 1
    gen = torch.Generator(device=DEV).manual_seed(77)
    q = torch.randn(4, heads * kv_heads, D, device=DEV, generator=gen).to(torch.bfloat16)
    kv = (torch.randn(2, 160, kv_heads, D, device=DEV, generator=gen) * 0.5).half()
    scales = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32, device=DEV)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([4], dtype=torch.int32, device=DEV)
    kv_base = torch.tensor([0], dtype=torch.int32, device=DEV)
    # Row 0 selects nothing; rows 1..3 select ragged disjoint subsets inside the shared union.
    union = torch.tensor([[0, 7, 31, 32, 63, 129, 150]], dtype=torch.int32, device=DEV)
    count = torch.tensor([7], dtype=torch.int32, device=DEV)
    bits = torch.zeros((4, 5), dtype=torch.int32, device=DEV)
    # Bit 31 is the sign bit of int32: -(1 << 31) | 1 sets both bit 0 and bit 31 safely.
    bits[1, 0] = -(1 << 31) | (1 << 0)
    bits[2, 1] = -(1 << 31) | (1 << 0)
    bits[3, 0] = 1 << 7
    bits[3, 4] = (1 << (129 - 128)) | (1 << (150 - 128))
    out = torch.full_like(q, 3.0)

    args = (q, kv, scales, row0, size, kv_base, union, count, bits, D**-0.5)
    cute_attention.sparse_context_attention.is_valid(*args, out)
    cute_attention.sparse_context_attention(*args, out)
    ref = cute_attention.sparse_context_attention.reference(*args, out)
    assert float(out[0].abs().max()) == 0.0
    _assert_rowwise_close(out, ref)


def test_rejects_bad_kv_scales_and_unaligned_or_strided_inputs() -> None:
    """Verify host validation rejects strided scales, unaligned KV, and strided metadata."""
    heads, kv_heads = 16, 1
    q = torch.randn(4, heads * kv_heads, D, dtype=torch.bfloat16, device=DEV)
    kv = torch.randn(2, 16, kv_heads, D, dtype=torch.float16, device=DEV)
    scales = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32, device=DEV)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([4], dtype=torch.int32, device=DEV)
    kv_base = torch.tensor([0], dtype=torch.int32, device=DEV)
    union = torch.tensor([[0, 1]], dtype=torch.int32, device=DEV)
    count = torch.tensor([2], dtype=torch.int32, device=DEV)
    bits = torch.ones((4, 1), dtype=torch.int32, device=DEV)
    out = torch.empty_like(q)

    bad_scales = [
        torch.tensor([1.0, 9.0, 1.0, 9.0, 2.0], dtype=torch.float32, device=DEV)[::2],
        torch.tensor([1.0, 2.0], dtype=torch.float32, device=DEV),
        torch.tensor([1.0, 1.0, 1.0], dtype=torch.bfloat16, device=DEV),
        torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cpu"),
    ]
    for bad in bad_scales:
        with pytest.raises(ValueError, match="kv_scale_quant_orig"):
            cute_attention.sparse_context_attention(
                q, kv, bad, row0, size, kv_base, union, count, bits, D**-0.5, out
            )

    # Shift a flat FP16 buffer by 1 element (2 bytes) to break 16-byte KV alignment.
    raw = torch.empty(kv.numel() + 1, dtype=torch.float16, device=DEV)
    unaligned_kv = raw[1:].view(kv.shape)
    assert unaligned_kv.data_ptr() % 16 != 0
    with pytest.raises(AssertionError):
        cute_attention.sparse_context_attention.is_valid(
            q, unaligned_kv, scales, row0, size, kv_base, union, count, bits, D**-0.5, out
        )

    # Strided union_count must fail is_valid.
    strided_count = torch.tensor([2, 99], dtype=torch.int32, device=DEV)[::2]
    with pytest.raises(AssertionError):
        cute_attention.sparse_context_attention.is_valid(
            q, kv, scales, row0, size, kv_base, union, strided_count, bits, D**-0.5, out
        )

    # Out-of-range addressed rows must fail is_valid.
    bad_size = torch.tensor([5], dtype=torch.int32, device=DEV)
    with pytest.raises(AssertionError):
        cute_attention.sparse_context_attention.is_valid(
            q, kv, scales, row0, bad_size, kv_base, union, count, bits, D**-0.5, out
        )

    # Overlapping items addressing the same query row must fail is_valid.
    ov_row0 = torch.tensor([0, 0], dtype=torch.int32, device=DEV)
    ov_size = torch.tensor([2, 2], dtype=torch.int32, device=DEV)
    ov_kv_base = torch.tensor([0, 0], dtype=torch.int32, device=DEV)
    ov_union = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device=DEV)
    ov_count = torch.tensor([2, 2], dtype=torch.int32, device=DEV)
    with pytest.raises(AssertionError, match="disjoint rows"):
        cute_attention.sparse_context_attention.is_valid(
            q, kv, scales, ov_row0, ov_size, ov_kv_base, ov_union, ov_count, bits, D**-0.5, out
        )


@pytest.mark.parametrize("chunked", [True, False], ids=["chunked", "unchunked"])
def test_prescales_small_softmax_weights(chunked: bool) -> None:
    """Verify exp(-18) softmax weight does not underflow to zero before FP16 P*V."""
    heads, kv_heads = 16, 1
    q = torch.zeros((1, heads * kv_heads, D), dtype=torch.bfloat16, device=DEV)
    q[:, :, 0] = 1.0
    kv = torch.zeros((2, 2, kv_heads, D), dtype=torch.float16, device=DEV)
    # Score gap of 18 with scale=1.0: key 0 dominates with V=0, key 1 supplies all output with V=1.
    kv[0, 0, :, 0] = 18.0
    kv[0, 1, :, 0] = 0.0
    kv[1, 1, :, :] = 1.0
    scales = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device=DEV)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([1], dtype=torch.int32, device=DEV)
    kv_base = torch.tensor([0], dtype=torch.int32, device=DEV)
    union = torch.tensor([[0, 1]], dtype=torch.int32, device=DEV)
    count = torch.tensor([2], dtype=torch.int32, device=DEV)
    bits = torch.tensor([[0b11]], dtype=torch.int32, device=DEV)
    out = torch.empty_like(q)

    args = (q, kv, scales, row0, size, kv_base, union, count, bits, 1.0)
    cute_attention.sparse_context_attention(*args, out, chunked=chunked)
    ref = cute_attention.sparse_context_attention.reference(*args, out)
    assert float(ref.abs().min()) > 0.0
    assert float(out.abs().min()) > 0.0
    _assert_rowwise_close(out, ref, rel_tol=2e-2)
