# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract and parity tests for IndexUnion and MtpUnionSmem OpWrappers."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_union import (
    index_union,
    mtp_union_smem,
    mtp_union_smem_op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

DEV = "cuda"


def _selection(lengths, topk, gen, *, extra_pad: bool = False):
    rows = []
    for n in lengths:
        k = min(n, topk // 2 if extra_pad else topk)
        chosen = torch.randperm(n, generator=gen, device=DEV)[:k]
        row = torch.full((topk,), -1, dtype=torch.int32, device=DEV)
        row[: chosen.numel()] = chosen.to(torch.int32)
        rows.append(row)
    return torch.stack(rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", index_union.CELLS, ids=lambda c: c.why)
def test_index_union_certified_cells(cell, certifying):  # noqa: F811
    certifying(index_union)
    gen = torch.Generator(device=DEV).manual_seed(sum(map(ord, cell.why)))
    spec = cell.spec
    rows_per_tile = spec["rows_per_tile"]
    lens = spec["lens"]
    topk = spec.get("topk", 256)
    pad = spec.get("pad", False)
    expand = spec.get("expand", False)
    single_row = spec.get("single_row", False)

    lengths = []
    row0_list = []
    offset = 0
    for count_r, base_len in zip(rows_per_tile, lens):
        row0_list.append(offset)
        for i in range(count_r):
            lengths.append(base_len + i)
        offset += count_r

    if single_row:
        # Permute tile_row0 to prove _sort_rows_smem_kernel honors tile_row0.
        row0_list = list(reversed(row0_list))

    length = torch.tensor(lengths, dtype=torch.int32, device=DEV)
    row0 = torch.tensor(row0_list, dtype=torch.int32, device=DEV)
    tile_rows = torch.tensor(rows_per_tile, dtype=torch.int32, device=DEV)
    indices = _selection(lengths, topk, gen, extra_pad=single_row)
    n_tiles = row0.numel()
    words = (max(lengths) + 31) // 32
    bits = (
        torch.empty((1, 1), dtype=torch.int32, device=DEV)
        if single_row
        else torch.empty((len(lengths), words), dtype=torch.int32, device=DEV)
    )
    scratch = (
        torch.empty((1, 1), dtype=torch.int32, device=DEV)
        if single_row
        else torch.empty((n_tiles, 2 * words), dtype=torch.int32, device=DEV)
    )
    cap = topk if single_row else max(words * 32, topk)
    union = torch.empty((n_tiles, cap), dtype=torch.int32, device=DEV)
    count = torch.empty((n_tiles,), dtype=torch.int32, device=DEV)

    index_union(
        indices,
        length,
        row0,
        tile_rows,
        bits,
        scratch,
        union,
        count,
        pad=pad,
        expand=expand,
        single_row=single_row,
    )
    expect, expect_count = index_union.reference(
        indices,
        length,
        row0,
        tile_rows,
        bits,
        scratch,
        union,
        count,
        pad=pad,
        expand=expand,
        single_row=single_row,
    )
    assert torch.equal(count, expect_count)
    for t in range(n_tiles):
        n = int(count[t])
        assert torch.equal(union[t, :n], expect[t, :n])
        if pad:
            assert bool((union[t, n:topk] == -1).all())
    if not single_row:
        for r in range(len(lengths)):
            chosen = indices[r][indices[r] >= 0].long()
            w = bits[r, chosen // 32]
            assert bool((((w >> (chosen % 32)) & 1) == 1).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_index_union_row_programs_and_single_row_rejection():
    gen = torch.Generator(device=DEV).manual_seed(42)
    lengths = [200 + 5 * i for i in range(16)]
    length = torch.tensor(lengths, dtype=torch.int32, device=DEV)
    indices = _selection(lengths, 128, gen)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    tile_rows = torch.tensor([16], dtype=torch.int32, device=DEV)
    words = (max(lengths) + 31) // 32
    bits = torch.empty((16, words), dtype=torch.int32, device=DEV)
    scratch = torch.empty((1, 2 * words), dtype=torch.int32, device=DEV)
    union = torch.empty((1, max(words * 32, 128)), dtype=torch.int32, device=DEV)
    count = torch.empty((1,), dtype=torch.int32, device=DEV)
    index_union(
        indices, length, row0, tile_rows, bits, scratch, union, count, row_programs=16, expand=True
    )
    expect, expect_count = index_union.reference(
        indices, length, row0, tile_rows, bits, scratch, union, count, row_programs=16, expand=True
    )
    assert torch.equal(count, expect_count)
    assert torch.equal(union[0, : int(count[0])], expect[0, : int(count[0])])

    # single_row=True must reject invalid combinations rather than falling through to 1x1 buffers.
    with pytest.raises(ValueError, match="single_row=True"):
        index_union(
            indices,
            length,
            row0,
            tile_rows,
            torch.empty((1, 1), dtype=torch.int32, device=DEV),
            torch.empty((1, 1), dtype=torch.int32, device=DEV),
            union,
            count,
            pad=False,
            single_row=True,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", mtp_union_smem_op.CELLS, ids=lambda c: c.why)
def test_mtp_union_smem_certified_cells(cell, certifying):  # noqa: F811
    certifying(mtp_union_smem_op)
    gen = torch.Generator(device=DEV).manual_seed(sum(map(ord, cell.why)))
    tiles, w, topk = cell.spec["tiles"], cell.spec["w"], cell.spec["topk"]
    lengths = [2048 + 37 * i for i in range(tiles * w)]
    indices = _selection(lengths, topk, gen, extra_pad=(w == 4))
    cap = 1 << ((w * topk - 1).bit_length())
    scratch = torch.empty((tiles, cap), dtype=torch.int32, device=DEV)
    union = torch.empty((tiles, w * topk), dtype=torch.int32, device=DEV)
    mask = torch.empty((tiles, w * topk), dtype=torch.uint8, device=DEV)
    count = torch.empty((tiles,), dtype=torch.int32, device=DEV)

    mtp_union_smem(indices, scratch, union, mask, count, w)
    ref_u, ref_m, ref_c = mtp_union_smem_op.reference(indices, scratch, union, mask, count, w)
    assert torch.equal(count, ref_c)
    for t in range(tiles):
        n = int(count[t])
        assert torch.equal(union[t, :n], ref_u[t, :n])
        assert torch.equal(mask[t, :n], ref_m[t, :n])


@pytest.mark.cpu_only
def test_mtp_union_smem_rejects_w_above_4():
    indices = torch.zeros((5, 16), dtype=torch.int32)
    scratch = torch.zeros((1, 128), dtype=torch.int32)
    union = torch.zeros((1, 80), dtype=torch.int32)
    mask = torch.zeros((1, 80), dtype=torch.uint8)
    count = torch.zeros((1,), dtype=torch.int32)
    with pytest.raises(AssertionError, match="1 <= w <= 4"):
        mtp_union_smem_op.is_valid(indices, scratch, union, mask, count, 5)
