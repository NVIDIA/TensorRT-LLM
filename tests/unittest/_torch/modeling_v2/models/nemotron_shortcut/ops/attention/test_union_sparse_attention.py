# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for union_sparse_attention_nvfp4 and decode_kv_nvfp4 OpWrappers."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_union import (
    index_union,
    mtp_union_smem,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.union_sparse_attention import (
    decode_kv_nvfp4,
    rows_per_tile,
    union_sparse_attention_nvfp4,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="requires Blackwell SM100/SM103 (e2m1 conversions)",
)

DEV = "cuda"
TPB = 32
HQ, HKV, D = 4, 1, 128


def _selection(lengths, topk, gen):
    rows = []
    for n in lengths:
        chosen = torch.randperm(n, generator=gen, device=DEV)[: min(n, topk)]
        row = torch.full((topk,), -1, dtype=torch.int32, device=DEV)
        row[: chosen.numel()] = chosen.to(torch.int32)
        rows.append(row)
    return torch.stack(rows)


def _tiles(rows_per_request, tile_h):
    row0, size, request = [], [], []
    offset = 0
    for b, n in enumerate(rows_per_request):
        for start in range(0, n, tile_h):
            row0.append(offset + start)
            size.append(min(tile_h, n - start))
            request.append(b)
        offset += n

    def t(x):
        return torch.tensor(x, dtype=torch.int32, device=DEV)

    return t(row0), t(size), t(request)


def _pool(lengths, gen, kv_heads=HKV, head_dim=D):
    pages = [(n + TPB - 1) // TPB + 1 for n in lengths]
    total = sum(pages) + 8
    perm = torch.randperm(total, generator=gen, device=DEV).to(torch.int32)
    table = torch.full((len(lengths), max(pages)), -1, dtype=torch.int32, device=DEV)
    at = 0
    for b, p in enumerate(pages):
        table[b, :p] = perm[at : at + p]
        at += p
    shape = (total, kv_heads, TPB, head_dim // 2)
    k = torch.randint(0, 256, shape, dtype=torch.uint8, device=DEV, generator=gen)
    v = torch.randint(0, 256, shape, dtype=torch.uint8, device=DEV, generator=gen)

    def scales():
        x = torch.empty((total, kv_heads, TPB, head_dim // 16), device=DEV)
        x.uniform_(0.25, 2.0, generator=gen)
        return x.to(torch.float8_e4m3fn).view(torch.uint8)

    global_scales = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32, device=DEV)
    return k, v, scales(), scales(), global_scales, table


@pytest.mark.parametrize("cell", decode_kv_nvfp4.CELLS, ids=lambda c: c.why)
def test_decode_kv_nvfp4_certified_cells(cell, certifying):  # noqa: F811
    certifying(decode_kv_nvfp4)
    gen = torch.Generator(device=DEV).manual_seed(17)
    # Keep page count compact while preserving the two-request relative structure.
    kv_lengths = [min(n, 512) for n in cell.spec["lens"]]
    k, v, ks, vs, _, table = _pool(kv_lengths, gen)
    kv_len = torch.tensor(kv_lengths, dtype=torch.int32, device=DEV)
    bases = torch.cumsum(kv_len, 0, dtype=torch.int32) - kv_len
    requests = torch.arange(len(kv_lengths), dtype=torch.int32, device=DEV)
    decoded = decode_kv_nvfp4(
        k, v, ks, vs, table, requests, kv_len, bases, int(kv_len.sum()), max(kv_lengths)
    )
    expect_k, expect_v = decode_kv_nvfp4.reference(
        k, v, ks, vs, table, requests, kv_len, bases, int(kv_len.sum()), max(kv_lengths)
    )
    assert torch.equal(decoded[0], expect_k) and torch.equal(decoded[1], expect_v)
    natural = (
        k,
        v,
        ks,
        vs,
        table,
        requests,
        kv_len,
        bases,
        int(kv_len.sum()),
        max(kv_lengths),
        True,
    )
    assert torch.equal(decode_kv_nvfp4(*natural), decode_kv_nvfp4.reference(*natural))


@pytest.mark.parametrize("cell", union_sparse_attention_nvfp4.CELLS, ids=lambda c: c.why)
def test_union_sparse_attention_certified_cells(cell, certifying):  # noqa: F811
    certifying(union_sparse_attention_nvfp4)
    spec = cell.spec
    gen = torch.Generator(device=DEV).manual_seed(sum(map(ord, cell.why)))
    tile_h = spec["rows_per_tile"]
    splits = spec.get("splits", 1)
    compact_mask = spec.get("compact_mask", False)
    use_dense = spec.get("dense_kv", False)

    if "width" in spec:
        w = spec["width"]
        kv_lengths = [min(ln, 640) for ln in spec["lens"]]
        rows_per_req = [w] * len(kv_lengths)
        starts = [ln - w for ln in kv_lengths]
    else:
        starts, rows_per_req = [0, 500], [40, 24]
        kv_lengths = [s + n for s, n in zip(starts, rows_per_req)]

    lengths = [s + i + 1 for s, n in zip(starts, rows_per_req) for i in range(n)]
    planes = _pool(kv_lengths, gen)
    length = torch.tensor(lengths, dtype=torch.int32, device=DEV)
    q = (torch.randn(len(lengths), HQ, D, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    row0, size, request = _tiles(rows_per_req, spec.get("width", tile_h))
    topk = 32
    indices = _selection(lengths, topk, gen)

    if compact_mask:
        w = spec["width"]
        cap = 1 << ((w * topk - 1).bit_length())
        scratch = torch.empty((row0.numel(), cap), dtype=torch.int32, device=DEV)
        union = torch.empty((row0.numel(), w * topk), dtype=torch.int32, device=DEV)
        bits = torch.empty((row0.numel(), w * topk), dtype=torch.uint8, device=DEV)
        count = torch.empty((row0.numel(),), dtype=torch.int32, device=DEV)
        mtp_union_smem(indices, scratch, union, bits, count, w)
    else:
        words = (max(lengths) + 31) // 32
        bits = torch.empty(len(lengths), words, dtype=torch.int32, device=DEV)
        scratch = torch.empty(row0.numel(), 2 * words, dtype=torch.int32, device=DEV)
        union = torch.empty(row0.numel(), words * 32, dtype=torch.int32, device=DEV)
        count = torch.empty(row0.numel(), dtype=torch.int32, device=DEV)
        index_union(indices, length, row0, size, bits, scratch, union, count)

    args = (q, *planes, row0, size, request, length, union, count, bits, TPB, D**-0.5)
    out = union_sparse_attention_nvfp4(
        *args, tile_h, causal=False, splits=splits, compact_mask=compact_mask
    )
    ref = union_sparse_attention_nvfp4.reference(
        *args, tile_h, causal=False, splits=splits, compact_mask=compact_mask
    )
    diff = (out.float() - ref.float()).norm() / ref.float().norm()
    assert diff < 5e-3, f"relative L2 error {float(diff):.2e}"

    if spec.get("causal_rows"):
        c_out = union_sparse_attention_nvfp4(*args, tile_h, causal=True)
        c_ref = union_sparse_attention_nvfp4.reference(*args, tile_h, causal=True)
        assert (c_out.float() - c_ref.float()).norm() / c_ref.float().norm() < 5e-3

    if use_dense:
        kv_len = torch.tensor(kv_lengths, dtype=torch.int32, device=DEV)
        bases = torch.cumsum(kv_len, 0, dtype=torch.int32) - kv_len
        requests = torch.arange(len(kv_lengths), dtype=torch.int32, device=DEV)
        k, v, ks, vs, _, table = planes
        decoded = decode_kv_nvfp4(
            k, v, ks, vs, table, requests, kv_len, bases, int(kv_len.sum()), max(kv_lengths)
        )
        dense = union_sparse_attention_nvfp4(
            *args, tile_h, causal=False, dense_kv=(*decoded, bases[request.long()])
        )
        assert torch.equal(dense, out)


@pytest.mark.parametrize("causal", [True, False])
def test_wide_head_groups_take_one_tensor_core_tile(causal):
    """Verify wide attention-DP head groups stay within one 128-row tensor-core tile."""
    kv_heads, heads = 2, 64
    group = heads // kv_heads
    tile = rows_per_tile(group)
    assert tile * group <= 128 and tile & (tile - 1) == 0
    gen = torch.Generator(device=DEV).manual_seed(11 + causal)
    starts, rows_per_request = [0, 300], [21, 13]
    lengths = [s + i + 1 for s, n in zip(starts, rows_per_request) for i in range(n)]
    kv_lengths = [s + n for s, n in zip(starts, rows_per_request)]
    planes = _pool(kv_lengths, gen, kv_heads=kv_heads)
    length = torch.tensor(lengths, dtype=torch.int32, device=DEV)
    q = (torch.randn(len(lengths), heads, D, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    row0, size, request = _tiles(rows_per_request, tile)
    union = count = bits = None
    if not causal:
        indices = _selection(lengths, 16, gen)
        words = (max(lengths) + 31) // 32
        bits = torch.empty(len(lengths), words, dtype=torch.int32, device=DEV)
        scratch = torch.empty(row0.numel(), 2 * words, dtype=torch.int32, device=DEV)
        union = torch.empty(row0.numel(), words * 32, dtype=torch.int32, device=DEV)
        count = torch.empty(row0.numel(), dtype=torch.int32, device=DEV)
        index_union(indices, length, row0, size, bits, scratch, union, count)
    args = (q, *planes, row0, size, request, length, union, count, bits, TPB, D**-0.5, tile)
    out = union_sparse_attention_nvfp4(*args, causal=causal, block_n=128)
    ref = union_sparse_attention_nvfp4.reference(*args, causal=causal)
    diff = (out.float() - ref.float()).norm() / ref.float().norm()
    assert diff < 5e-3, f"relative L2 error {float(diff):.2e}"
