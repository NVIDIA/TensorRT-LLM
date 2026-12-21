# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract and parity tests for IndexUnion, SortRowsSmem, and MtpUnionSmem OpWrappers."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_union import (
    index_union,
    mtp_union_smem,
    mtp_union_smem_op,
    sort_rows_smem,
    sort_rows_smem_op,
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


def _assert_exact_bits(
    bits: torch.Tensor,
    indices: torch.Tensor,
    row_len: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_rows: torch.Tensor,
) -> None:
    """Verify both set and unset membership bits for every addressed row in every tile."""
    for row0, n in zip(tile_row0.tolist(), tile_rows.tolist()):
        tile_words = (int(row_len[row0 + n - 1]) + 31) // 32
        for r in range(row0, row0 + n):
            words = [0] * tile_words
            for pos in indices[r][indices[r] >= 0].tolist():
                words[pos >> 5] |= 1 << (pos & 31)
            signed = [w - (1 << 32) if w >= (1 << 31) else w for w in words]
            expected = torch.tensor(signed, dtype=torch.int32, device=bits.device)
            assert torch.equal(bits[r, :tile_words], expected)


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

    lengths = []
    row0_list = []
    offset = 0
    for count_r, base_len in zip(rows_per_tile, lens):
        row0_list.append(offset)
        for i in range(count_r):
            lengths.append(base_len + i)
        offset += count_r

    length = torch.tensor(lengths, dtype=torch.int32, device=DEV)
    row0 = torch.tensor(row0_list, dtype=torch.int32, device=DEV)
    tile_rows = torch.tensor(rows_per_tile, dtype=torch.int32, device=DEV)
    indices = _selection(lengths, topk, gen)
    n_tiles = row0.numel()
    words = (max(lengths) + 31) // 32
    # Fill bits with ones before launch to catch any uncleared unset bits.
    bits = torch.full((len(lengths), words), -1, dtype=torch.int32, device=DEV)
    scratch = None if expand else torch.empty((n_tiles, 2 * words), dtype=torch.int32, device=DEV)
    cap = max(words * 32, topk)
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
    )
    assert torch.equal(count, expect_count)
    for t in range(n_tiles):
        n = int(count[t])
        assert torch.equal(union[t, :n], expect[t, :n])
        if pad:
            assert bool((union[t, n:topk] == -1).all())
    _assert_exact_bits(bits, indices, length, row0, tile_rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", sort_rows_smem_op.CELLS, ids=lambda c: c.why)
def test_sort_rows_smem_certified_cells(cell, certifying):  # noqa: F811
    certifying(sort_rows_smem_op)
    gen = torch.Generator(device=DEV).manual_seed(sum(map(ord, cell.why)))
    lens = list(cell.spec["lens"])
    topk = cell.spec["topk"]
    # Add an empty row beside nonempty rows and permute tile_row0 to verify row addressing.
    indices = _selection(lens + [1], topk, gen, extra_pad=True)
    indices[-1].fill_(-1)
    tile_row0 = torch.tensor(list(reversed(range(len(lens) + 1))), dtype=torch.int32, device=DEV)
    union = torch.empty((tile_row0.numel(), topk), dtype=torch.int32, device=DEV)
    count = torch.empty((tile_row0.numel(),), dtype=torch.int32, device=DEV)

    sort_rows_smem(indices, tile_row0, union, count)
    expect, expect_count = sort_rows_smem_op.reference(indices, tile_row0, union, count)
    assert torch.equal(count, expect_count)
    assert torch.equal(union, expect)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_index_union_row_programs_empty_rows_and_scratch_none():
    gen = torch.Generator(device=DEV).manual_seed(42)
    lengths = [200 + 5 * i for i in range(16)]
    length = torch.tensor(lengths, dtype=torch.int32, device=DEV)
    indices = _selection(lengths, 128, gen)
    # Leave row 0 and row 7 completely empty beside nonempty rows.
    indices[0].fill_(-1)
    indices[7].fill_(-1)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    tile_rows = torch.tensor([16], dtype=torch.int32, device=DEV)
    words = (max(lengths) + 31) // 32
    bits = torch.full((16, words), -1, dtype=torch.int32, device=DEV)
    union = torch.empty((1, max(words * 32, 128)), dtype=torch.int32, device=DEV)
    count = torch.empty((1,), dtype=torch.int32, device=DEV)

    # expand=True accepts scratch=None cleanly.
    index_union(
        indices, length, row0, tile_rows, bits, None, union, count, row_programs=16, expand=True
    )
    expect, expect_count = index_union.reference(
        indices, length, row0, tile_rows, bits, None, union, count, row_programs=16, expand=True
    )
    assert torch.equal(count, expect_count)
    assert torch.equal(union[0, : int(count[0])], expect[0, : int(count[0])])
    _assert_exact_bits(bits, indices, length, row0, tile_rows)
    assert bool((bits[0] == 0).all()) and bool((bits[7] == 0).all())

    # expand=False must reject scratch=None loudly.
    with pytest.raises(ValueError, match="requires scratch"):
        index_union(indices, length, row0, tile_rows, bits, None, union, count, expand=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", mtp_union_smem_op.CELLS, ids=lambda c: c.why)
def test_mtp_union_smem_certified_cells(cell, certifying):  # noqa: F811
    certifying(mtp_union_smem_op)
    gen = torch.Generator(device=DEV).manual_seed(sum(map(ord, cell.why)))
    tiles, w, topk = cell.spec["tiles"], cell.spec["w"], cell.spec["topk"]
    lengths = [2048 + 37 * i for i in range(tiles * w)]
    indices = _selection(lengths, topk, gen, extra_pad=(w == 4))
    # Leave one row in tile 0 empty to verify unset membership mask bits beside nonempty rows.
    indices[0].fill_(-1)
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
    # Bit 0 (empty row 0) must be unset on every column of tile 0.
    assert bool(((mask[0, : int(count[0])] & 1) == 0).all())


@pytest.mark.cpu_only
def test_index_union_and_sort_rows_validation_rejections():
    """Verify CPU-side is_valid checks catch undersized union, bad rows, and strided metadata."""
    # MtpUnionSmem rejects w > 4 and strided union_count.
    indices = torch.zeros((5, 16), dtype=torch.int32)
    scratch = torch.zeros((1, 128), dtype=torch.int32)
    union = torch.zeros((1, 80), dtype=torch.int32)
    mask = torch.zeros((1, 80), dtype=torch.uint8)
    count = torch.zeros((1,), dtype=torch.int32)
    with pytest.raises(AssertionError, match="1 <= w <= 4"):
        mtp_union_smem_op.is_valid(indices, scratch, union, mask, count, 5)
    strided_count = torch.zeros((2,), dtype=torch.int32)[::2]
    with pytest.raises(AssertionError):
        mtp_union_smem_op.is_valid(indices[:4], scratch, union, mask, strided_count, 4)

    # IndexUnion must reject a topk-wide output when 3 rows can produce a 3*topk union.
    idx3 = torch.arange(24, dtype=torch.int32).view(3, 8)
    row_len = torch.tensor([128, 128, 128], dtype=torch.int32)
    tile_row0 = torch.tensor([0], dtype=torch.int32)
    tile_rows = torch.tensor([3], dtype=torch.int32)
    bits = torch.zeros((3, 4), dtype=torch.int32)
    scr = torch.zeros((1, 8), dtype=torch.int32)
    too_narrow_union = torch.zeros((1, 8), dtype=torch.int32)
    wide_union = torch.zeros((1, 24), dtype=torch.int32)
    with pytest.raises(AssertionError, match="union width"):
        index_union.is_valid(
            idx3, row_len, tile_row0, tile_rows, bits, scr, too_narrow_union, count
        )
    index_union.is_valid(idx3, row_len, tile_row0, tile_rows, bits, scr, wide_union, count)
    # expand=True allows scratch=None in is_valid.
    index_union.is_valid(
        idx3, row_len, tile_row0, tile_rows, bits, None, wide_union, count, expand=True
    )
    # Out-of-range addressed rows must fail is_valid.
    with pytest.raises(AssertionError):
        index_union.is_valid(
            idx3,
            row_len,
            torch.tensor([2], dtype=torch.int32),
            tile_rows,
            bits,
            scr,
            wide_union,
            count,
        )
    # Strided row_len must fail is_valid.
    strided_len = torch.tensor([128, 0, 128, 0, 128, 0], dtype=torch.int32)[::2]
    with pytest.raises(AssertionError):
        index_union.is_valid(idx3, strided_len, tile_row0, tile_rows, bits, scr, wide_union, count)

    # Overlapping tiles addressing the same row must fail is_valid; unsorted disjoint tiles pass.
    two_union = torch.zeros((2, 24), dtype=torch.int32)
    two_count = torch.zeros((2,), dtype=torch.int32)
    two_scr = torch.zeros((2, 8), dtype=torch.int32)
    index_union.is_valid(
        idx3,
        row_len,
        torch.tensor([1, 0], dtype=torch.int32),
        torch.tensor([2, 1], dtype=torch.int32),
        bits,
        two_scr,
        two_union,
        two_count,
    )
    with pytest.raises(AssertionError, match="disjoint rows"):
        index_union.is_valid(
            idx3,
            row_len,
            torch.tensor([0, 0], dtype=torch.int32),
            torch.tensor([2, 1], dtype=torch.int32),
            bits,
            None,
            two_union,
            two_count,
            expand=True,
        )

    # SortRowsSmem rejects out-of-range tile_row0 and strided union_count.
    with pytest.raises(AssertionError):
        sort_rows_smem_op.is_valid(idx3, torch.tensor([3], dtype=torch.int32), wide_union, count)
    with pytest.raises(AssertionError):
        sort_rows_smem_op.is_valid(idx3, tile_row0, wide_union, strided_count)
