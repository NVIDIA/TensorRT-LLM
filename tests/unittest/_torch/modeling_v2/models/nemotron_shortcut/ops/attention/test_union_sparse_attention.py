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
    SplitHalfKv,
    decode_kv_nvfp4,
    rows_per_tile,
    union_sparse_attention_nvfp4,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="requires Blackwell SM100/SM103/SM107 (e2m1 conversions)",
)

DEV = "cuda"
TPB = 32
HQ, HKV, D = 4, 1, 128


def _assert_rowwise_close(out: torch.Tensor, ref: torch.Tensor, rel_tol: float = 5e-3) -> None:
    """Compare outputs per (row, head) so zero rows stay exact and errors cannot hide."""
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


def _pool(lengths, gen, kv_heads=HKV, head_dim=D, tpb=TPB):
    pages = [(n + tpb - 1) // tpb + 1 for n in lengths]
    total = sum(pages) + 8
    perm = torch.randperm(total, generator=gen, device=DEV).to(torch.int32)
    table = torch.full((len(lengths), max(pages)), -1, dtype=torch.int32, device=DEV)
    at = 0
    for b, p in enumerate(pages):
        table[b, :p] = perm[at : at + p]
        at += p
    shape = (total, kv_heads, tpb, head_dim // 2)
    k = torch.randint(0, 256, shape, dtype=torch.uint8, device=DEV, generator=gen)
    v = torch.randint(0, 256, shape, dtype=torch.uint8, device=DEV, generator=gen)

    def scales():
        x = torch.empty((total, kv_heads, tpb, head_dim // 16), device=DEV)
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
    expect = decode_kv_nvfp4.reference(
        k, v, ks, vs, table, requests, kv_len, bases, int(kv_len.sum()), max(kv_lengths)
    )
    assert isinstance(decoded, SplitHalfKv) and isinstance(expect, SplitHalfKv)
    assert torch.equal(decoded.k, expect.k) and torch.equal(decoded.v, expect.v)
    natural_out = decode_kv_nvfp4(
        k, v, ks, vs, table, requests, kv_len, bases, int(kv_len.sum()), max(kv_lengths), True
    )
    natural_ref = decode_kv_nvfp4.reference(
        k, v, ks, vs, table, requests, kv_len, bases, int(kv_len.sum()), max(kv_lengths), True
    )
    assert isinstance(natural_out, torch.Tensor)
    assert torch.equal(natural_out, natural_ref)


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
    _assert_rowwise_close(out, ref)

    if spec.get("causal_rows"):
        c_out = union_sparse_attention_nvfp4(*args, tile_h, causal=True)
        c_ref = union_sparse_attention_nvfp4.reference(*args, tile_h, causal=True)
        _assert_rowwise_close(c_out, c_ref)

    if use_dense:
        kv_len = torch.tensor(kv_lengths, dtype=torch.int32, device=DEV)
        bases = torch.cumsum(kv_len, 0, dtype=torch.int32) - kv_len
        requests = torch.arange(len(kv_lengths), dtype=torch.int32, device=DEV)
        k, v, ks, vs, _, table = planes
        decoded = decode_kv_nvfp4(
            k, v, ks, vs, table, requests, kv_len, bases, int(kv_len.sum()), max(kv_lengths)
        )
        tile_bases = bases[request.long()]
        dense = union_sparse_attention_nvfp4(
            *args, tile_h, causal=False, dense_kv=(decoded, tile_bases)
        )
        assert torch.equal(dense, out)
        # Passing natural-order decoded KV instead of SplitHalfKv must fail loudly.
        natural_kv = decode_kv_nvfp4(
            k, v, ks, vs, table, requests, kv_len, bases, int(kv_len.sum()), max(kv_lengths), True
        )
        with pytest.raises(AssertionError, match="SplitHalfKv"):
            union_sparse_attention_nvfp4.is_valid(
                *args, tile_h, causal=False, dense_kv=(natural_kv[0], natural_kv[1], tile_bases)
            )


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
    _assert_rowwise_close(out, ref)


@pytest.mark.parametrize("mode", ["bits", "compact_mask", "causal"])
def test_nonresident_pages_are_excluded_without_wrapping(mode: str) -> None:
    """Verify block_table=[0, -1] excludes nonresident pages instead of indexing page -1."""
    gen = torch.Generator(device=DEV).manual_seed(101)
    k, v, ks, vs, scales, _ = _pool([TPB], gen)
    # Keep two pages with distinct contents so wrapping page -1 to the last page changes output.
    k, v, ks, vs = k[:2].contiguous(), v[:2].contiguous(), ks[:2].contiguous(), vs[:2].contiguous()
    table = torch.tensor([[0, -1]], dtype=torch.int32, device=DEV)
    q = (torch.randn(3, HQ, D, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([3], dtype=torch.int32, device=DEV)
    request = torch.tensor([0], dtype=torch.int32, device=DEV)
    row_len = torch.tensor([40, 35, 0], dtype=torch.int32, device=DEV)
    if mode == "causal":
        union = count = bits = None
        compact = False
    elif mode == "compact_mask":
        # Place nonresident token 32 before resident token 0; row 2 selects only nonresident keys.
        union = torch.tensor([[32, 0, 33, 1]], dtype=torch.int32, device=DEV)
        count = torch.tensor([4], dtype=torch.int32, device=DEV)
        bits = torch.tensor([[0b111, 0b001, 0b111, 0b010]], dtype=torch.uint8, device=DEV)
        compact = True
    else:
        union = torch.tensor([[0, 1, 32, 33]], dtype=torch.int32, device=DEV)
        count = torch.tensor([4], dtype=torch.int32, device=DEV)
        bits = torch.tensor(
            [[0b01, 0b11], [0b10, 0b11], [0b00, 0b11]], dtype=torch.int32, device=DEV
        )
        compact = False

    args = (
        q,
        k,
        v,
        ks,
        vs,
        scales,
        table,
        row0,
        size,
        request,
        row_len,
        union,
        count,
        bits,
        TPB,
        D**-0.5,
        4,
    )
    out = union_sparse_attention_nvfp4(
        *args, causal=(mode == "causal"), compact_mask=compact, block_n=32
    )
    ref = union_sparse_attention_nvfp4.reference(
        *args, causal=(mode == "causal"), compact_mask=compact, block_n=32
    )
    assert float(out[2].abs().max()) == 0.0
    assert float(ref[2].abs().max()) == 0.0
    _assert_rowwise_close(out, ref)


def test_global_scales_avoid_bf16_kv_rounding_bias() -> None:
    """Verify K and V global scales apply in FP32 without prematurely rounding K/V to BF16."""
    one_e4m3 = int(torch.tensor(1.0, dtype=torch.float8_e4m3fn, device=DEV).view(torch.uint8))
    k = torch.zeros((1, HKV, TPB, D // 2), dtype=torch.uint8, device=DEV)
    v = torch.zeros_like(k)
    ks = torch.full((1, HKV, TPB, D // 16), one_e4m3, dtype=torch.uint8, device=DEV)
    vs = torch.full_like(ks, one_e4m3)
    # E2M1 codes: 0x2=+1.0, 0x1=+0.5, 0xB=-1.5. Channels [0, 1, 2] sum to 0 exactly.
    # Low nibble is even element; high nibble is odd element.
    k[0, 0, 0, 0] = 0x12  # elem 0 = +1.0, elem 1 = +0.5
    k[0, 0, 0, 1] = 0x0B  # elem 2 = -1.5, elem 3 = 0.0
    # Token 1 has K=0, V=+1.0; token 0 has V=-1.0; equal scores give exact zero output.
    v[0, 0, 0, 0] = 0x0A  # elem 0 = -1.0
    v[0, 0, 1, 0] = 0x02  # elem 0 = +1.0
    # Tokens 2, 3, 4 test V cancellation [1.0, 0.5, -1.5] with identical K=0.
    v[0, 0, 2, 0] = 0x02  # +1.0
    v[0, 0, 3, 0] = 0x01  # +0.5
    v[0, 0, 4, 0] = 0x0B  # -1.5

    # 257/256 forces non-zero rounding error if K or V is cast to BF16 after global scaling.
    s = 257.0 / 256.0
    scales = torch.tensor([1.0, s, s], dtype=torch.float32, device=DEV)
    table = torch.tensor([[0]], dtype=torch.int32, device=DEV)
    q = torch.zeros((2, HQ, D), dtype=torch.bfloat16, device=DEV)
    q[0, :, :3] = 1.0  # K cancellation row over tokens {0, 1}
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([2], dtype=torch.int32, device=DEV)
    request = torch.tensor([0], dtype=torch.int32, device=DEV)
    row_len = torch.tensor([5, 5], dtype=torch.int32, device=DEV)
    union = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.int32, device=DEV)
    count = torch.tensor([5], dtype=torch.int32, device=DEV)
    # Row 0 selects {0, 1}; row 1 selects {2, 3, 4}.
    bits = torch.tensor([[0b00011], [0b11100]], dtype=torch.int32, device=DEV)

    args = (
        q,
        k,
        v,
        ks,
        vs,
        scales,
        table,
        row0,
        size,
        request,
        row_len,
        union,
        count,
        bits,
        TPB,
        1.0,
        4,
    )
    ref = union_sparse_attention_nvfp4.reference(*args, causal=False, block_n=32)
    out = union_sparse_attention_nvfp4(*args, causal=False, block_n=32)
    assert float(ref.abs().max()) == 0.0
    assert float(out.abs().max()) < 1e-4


def test_causal_handles_unordered_and_strided_row_lengths() -> None:
    """Verify causal tiles scan up to max active row_len and honor non-unit row_len stride."""
    gen = torch.Generator(device=DEV).manual_seed(202)
    planes = _pool([TPB], gen)
    q = (torch.randn(2, HQ, D, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([2], dtype=torch.int32, device=DEV)
    request = torch.tensor([0], dtype=torch.int32, device=DEV)
    # Unordered causal lengths [2, 1] carried in a stride-2 view.
    row_len = torch.tensor([2, 99, 1, 99], dtype=torch.int32, device=DEV)[::2]
    args = (q, *planes, row0, size, request, row_len, None, None, None, TPB, D**-0.5, 4)

    out = union_sparse_attention_nvfp4(*args, causal=True, block_n=32)
    ref = union_sparse_attention_nvfp4.reference(*args, causal=True, block_n=32)
    _assert_rowwise_close(out, ref)
    # Row 0 (len 2) must differ from row 0 truncated to len 1.
    short_len = torch.tensor([1, 1], dtype=torch.int32, device=DEV)
    short_ref = union_sparse_attention_nvfp4.reference(
        q, *planes, row0, size, request, short_len, None, None, None, TPB, D**-0.5, 4, causal=True
    )
    assert not torch.equal(out[0], short_ref[0])


@pytest.mark.parametrize("mode", ["bits", "compact_mask", "causal"])
def test_empty_row_beside_nonempty_rows_and_unset_bits(mode: str) -> None:
    """Verify empty rows stay exact zero beside nonempty rows with ragged lengths and unset bits."""
    gen = torch.Generator(device=DEV).manual_seed(303)
    planes = _pool([96], gen)
    q = (torch.randn(3, HQ, D, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([3], dtype=torch.int32, device=DEV)
    request = torch.tensor([0], dtype=torch.int32, device=DEV)
    if mode == "causal":
        row_len = torch.tensor([0, 41, 13], dtype=torch.int32, device=DEV)
        union = count = bits = None
        compact = False
    else:
        row_len = torch.tensor([48, 48, 48], dtype=torch.int32, device=DEV)
        union = torch.tensor([[0, 5, 19, 33, 47]], dtype=torch.int32, device=DEV)
        count = torch.tensor([5], dtype=torch.int32, device=DEV)
        if mode == "compact_mask":
            # Row 0 selects nothing, row 1 selects {0, 19, 47}, row 2 selects {5, 33}.
            bits = torch.tensor(
                [[0b010, 0b100, 0b010, 0b100, 0b010]], dtype=torch.uint8, device=DEV
            )
            compact = True
        else:
            bits = torch.zeros((3, 2), dtype=torch.int32, device=DEV)
            bits[1, 0] = (1 << 0) | (1 << 19)
            bits[1, 1] = 1 << (47 - 32)
            bits[2, 0] = 1 << 5
            bits[2, 1] = 1 << (33 - 32)
            compact = False

    args = (q, *planes, row0, size, request, row_len, union, count, bits, TPB, D**-0.5, 4)
    out = union_sparse_attention_nvfp4(
        *args, causal=(mode == "causal"), compact_mask=compact, block_n=32
    )
    ref = union_sparse_attention_nvfp4.reference(
        *args, causal=(mode == "causal"), compact_mask=compact, block_n=32
    )
    assert float(out[0].abs().max()) == 0.0
    _assert_rowwise_close(out, ref)


def test_rejects_bad_kv_scale_quant_orig() -> None:
    """Verify non-packed, short, wrong-dtype, and wrong-device kv_scale_quant_orig fail before launch."""
    gen = torch.Generator(device=DEV).manual_seed(404)
    k, v, ks, vs, _, table = _pool([TPB], gen)
    q = torch.randn(1, HQ, D, dtype=torch.bfloat16, device=DEV)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([1], dtype=torch.int32, device=DEV)
    request = torch.tensor([0], dtype=torch.int32, device=DEV)
    row_len = torch.tensor([8], dtype=torch.int32, device=DEV)

    bad_scales = [
        torch.tensor([1.0, 9.0, 1.0, 9.0, 2.0], dtype=torch.float32, device=DEV)[::2],
        torch.tensor([1.0, 2.0], dtype=torch.float32, device=DEV),
        torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32, device=DEV),
        torch.tensor([1.0, 1.0, 1.0], dtype=torch.bfloat16, device=DEV),
        torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cpu"),
    ]
    for bad in bad_scales:
        with pytest.raises(ValueError, match="kv_scale_quant_orig"):
            union_sparse_attention_nvfp4(
                q,
                k,
                v,
                ks,
                vs,
                bad,
                table,
                row0,
                size,
                request,
                row_len,
                None,
                None,
                None,
                TPB,
                D**-0.5,
                4,
                causal=True,
            )


def test_is_valid_checks_nvfp4_strides_and_page_width() -> None:
    """Verify block-scale inner strides are enforced and power-of-two pages apply only to DecodeKvNvfp4."""
    gen = torch.Generator(device=DEV).manual_seed(505)
    # Non-power-of-two multiple-of-4 page width: valid for attention, invalid for DecodeKvNvfp4.
    tpb_non_pow2 = 12
    k, v, ks, vs, scales, table = _pool([tpb_non_pow2], gen, tpb=tpb_non_pow2)
    q = torch.randn(1, HQ, D, dtype=torch.bfloat16, device=DEV)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([1], dtype=torch.int32, device=DEV)
    request = torch.tensor([0], dtype=torch.int32, device=DEV)
    row_len = torch.tensor([8], dtype=torch.int32, device=DEV)

    union_sparse_attention_nvfp4.is_valid(
        q,
        k,
        v,
        ks,
        vs,
        scales,
        table,
        row0,
        size,
        request,
        row_len,
        None,
        None,
        None,
        tpb_non_pow2,
        D**-0.5,
        4,
        causal=True,
    )
    with pytest.raises(AssertionError):
        decode_kv_nvfp4.is_valid(
            k,
            v,
            ks,
            vs,
            table,
            request,
            row_len,
            torch.zeros((1,), dtype=torch.int32, device=DEV),
            8,
            8,
        )

    # Non-contiguous stride(2) on k_scale_cache must fail in both ops.
    k2, v2, ks2, vs2, scales2, table2 = _pool([TPB], gen, tpb=TPB)
    padded_ks = torch.empty(
        (ks2.shape[0], ks2.shape[1], TPB, (D // 16) * 2), dtype=torch.uint8, device=DEV
    )
    bad_ks = padded_ks[:, :, :, : D // 16]
    with pytest.raises(AssertionError):
        decode_kv_nvfp4.is_valid(
            k2,
            v2,
            bad_ks,
            vs2,
            table2,
            request,
            row_len,
            torch.zeros((1,), dtype=torch.int32, device=DEV),
            8,
            8,
        )
    with pytest.raises(AssertionError):
        union_sparse_attention_nvfp4.is_valid(
            q,
            k2,
            v2,
            bad_ks,
            vs2,
            scales2,
            table2,
            row0,
            size,
            request,
            row_len,
            None,
            None,
            None,
            TPB,
            D**-0.5,
            4,
            causal=True,
        )

    # Direct __call__ without certifying wrapper must reject raw (k, v, base) dense_kv with TypeError.
    bases = torch.zeros((1,), dtype=torch.int32, device=DEV)
    natural_kv = decode_kv_nvfp4(k2, v2, ks2, vs2, table2, request, row_len, bases, 8, 8, True)
    with pytest.raises(TypeError, match="SplitHalfKv"):
        union_sparse_attention_nvfp4(
            q,
            k2,
            v2,
            ks2,
            vs2,
            scales2,
            table2,
            row0,
            size,
            request,
            row_len,
            None,
            None,
            None,
            TPB,
            D**-0.5,
            4,
            causal=True,
            dense_kv=(natural_kv[0], natural_kv[1], bases),
        )

    # Overlapping decoded ranges must fail decode_kv_nvfp4.is_valid; unsorted disjoint ranges pass.
    decode_kv_nvfp4.is_valid(
        k2,
        v2,
        ks2,
        vs2,
        table2,
        torch.tensor([0, 0], dtype=torch.int32, device=DEV),
        torch.tensor([4, 4], dtype=torch.int32, device=DEV),
        torch.tensor([4, 0], dtype=torch.int32, device=DEV),
        8,
        8,
    )
    with pytest.raises(AssertionError, match="disjoint"):
        decode_kv_nvfp4.is_valid(
            k2,
            v2,
            ks2,
            vs2,
            table2,
            torch.tensor([0, 0], dtype=torch.int32, device=DEV),
            torch.tensor([4, 4], dtype=torch.int32, device=DEV),
            torch.tensor([0, 2], dtype=torch.int32, device=DEV),
            8,
            8,
        )

    # Staged dense_kv out-of-bounds base must fail is_valid in causal, bits, and compact_mask modes.
    small_kv = SplitHalfKv(
        k=torch.zeros((1, HKV, D), dtype=torch.float16, device=DEV),
        v=torch.zeros((1, HKV, D), dtype=torch.float16, device=DEV),
    )
    bad_base = torch.tensor([1], dtype=torch.int32, device=DEV)
    one_len = torch.tensor([1], dtype=torch.int32, device=DEV)
    with pytest.raises(AssertionError, match="staged causal rows"):
        union_sparse_attention_nvfp4.is_valid(
            q[:1],
            k2,
            v2,
            ks2,
            vs2,
            scales2,
            table2,
            row0,
            torch.tensor([1], dtype=torch.int32, device=DEV),
            request,
            one_len,
            None,
            None,
            None,
            TPB,
            D**-0.5,
            4,
            causal=True,
            dense_kv=(small_kv, bad_base),
        )
    u_one = torch.tensor([[0]], dtype=torch.int32, device=DEV)
    c_one = torch.tensor([1], dtype=torch.int32, device=DEV)
    with pytest.raises(AssertionError, match="staged sparse rows"):
        union_sparse_attention_nvfp4.is_valid(
            q[:1],
            k2,
            v2,
            ks2,
            vs2,
            scales2,
            table2,
            row0,
            torch.tensor([1], dtype=torch.int32, device=DEV),
            request,
            one_len,
            u_one,
            c_one,
            torch.tensor([[1]], dtype=torch.int32, device=DEV),
            TPB,
            D**-0.5,
            4,
            causal=False,
            dense_kv=(small_kv, bad_base),
        )
    with pytest.raises(AssertionError, match="staged sparse rows"):
        union_sparse_attention_nvfp4.is_valid(
            q[:1],
            k2,
            v2,
            ks2,
            vs2,
            scales2,
            table2,
            row0,
            torch.tensor([1], dtype=torch.int32, device=DEV),
            request,
            one_len,
            u_one,
            c_one,
            torch.tensor([[1]], dtype=torch.uint8, device=DEV),
            TPB,
            D**-0.5,
            4,
            causal=False,
            compact_mask=True,
            dense_kv=(small_kv, bad_base),
        )


def test_out_of_bounds_block_table_and_page_id_excluded() -> None:
    """Verify logical pages past block_table width and page IDs >= num_pages are masked out."""
    gen = torch.Generator(device=DEV).manual_seed(303)
    k, v, ks, vs, scales, _ = _pool([TPB], gen)
    # Single-page pool: only page 0 is resident.
    k, v, ks, vs = k[:1].contiguous(), v[:1].contiguous(), ks[:1].contiguous(), vs[:1].contiguous()
    q = (torch.randn(2, HQ, D, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([2], dtype=torch.int32, device=DEV)
    request = torch.tensor([0], dtype=torch.int32, device=DEV)
    row_len = torch.tensor([TPB + 4, TPB + 4], dtype=torch.int32, device=DEV)

    # Case 1: 1-column block_table with token TPB (logical page 1 beyond table width).
    narrow_table = torch.tensor([[0]], dtype=torch.int32, device=DEV)
    union = torch.tensor([[0, TPB]], dtype=torch.int32, device=DEV)
    count = torch.tensor([2], dtype=torch.int32, device=DEV)
    bits = torch.tensor([[0b11, 0b11]], dtype=torch.uint8, device=DEV)
    args1 = (
        q,
        k,
        v,
        ks,
        vs,
        scales,
        narrow_table,
        row0,
        size,
        request,
        row_len,
        union,
        count,
        bits,
        TPB,
        D**-0.5,
        4,
    )
    out1 = union_sparse_attention_nvfp4(*args1, causal=False, compact_mask=True)
    ref1 = union_sparse_attention_nvfp4.reference(*args1, causal=False, compact_mask=True)
    _assert_rowwise_close(out1, ref1)

    # Case 2: 2-column block_table whose second column holds out-of-pool page ID 1.
    oob_table = torch.tensor([[0, 1]], dtype=torch.int32, device=DEV)
    args2 = (
        q,
        k,
        v,
        ks,
        vs,
        scales,
        oob_table,
        row0,
        size,
        request,
        row_len,
        union,
        count,
        bits,
        TPB,
        D**-0.5,
        4,
    )
    out2 = union_sparse_attention_nvfp4(*args2, causal=False, compact_mask=True)
    ref2 = union_sparse_attention_nvfp4.reference(*args2, causal=False, compact_mask=True)
    _assert_rowwise_close(out2, ref2)


@pytest.mark.parametrize("splits", [1, 2])
def test_prescales_small_softmax_weights_direct_and_split(splits: int) -> None:
    """Verify two keys in one block with score gap 18 preserve the smaller weight in P*V."""
    k = torch.zeros((1, HKV, TPB, D // 2), dtype=torch.uint8, device=DEV)
    v = torch.zeros((1, HKV, TPB, D // 2), dtype=torch.uint8, device=DEV)
    ks = torch.zeros((1, HKV, TPB, D // 16), dtype=torch.uint8, device=DEV)
    vs = torch.zeros((1, HKV, TPB, D // 16), dtype=torch.uint8, device=DEV)
    one_e4m3 = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device=DEV).view(torch.uint8)
    three_e4m3 = torch.tensor(3.0, dtype=torch.float8_e4m3fn, device=DEV).view(torch.uint8)
    # Key 0: K[0, 0] = 6.0 * 3.0 = 18.0 (code 7 = 6.0), V[0] = 0.
    k[0, 0, 0, 0] = 0x07
    ks[0, 0, 0, 0] = three_e4m3
    # Key 1: K[1] = 0, V[1, :] = 1.0 (code 2 = 1.0 in both nibbles, 4-token-grouped V scales = 1.0).
    v[0, 0, 1, :] = 0x22
    vs[0, 0, :4, :] = one_e4m3
    scales = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device=DEV)
    table = torch.tensor([[0]], dtype=torch.int32, device=DEV)
    q = torch.zeros((1, HQ, D), dtype=torch.bfloat16, device=DEV)
    q[:, :, 0] = 1.0
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([1], dtype=torch.int32, device=DEV)
    request = torch.tensor([0], dtype=torch.int32, device=DEV)
    row_len = torch.tensor([2], dtype=torch.int32, device=DEV)
    union = torch.tensor([[0, 1]], dtype=torch.int32, device=DEV)
    count = torch.tensor([2], dtype=torch.int32, device=DEV)
    bits = torch.tensor([[0b1, 0b1]], dtype=torch.uint8, device=DEV)
    args = (
        q,
        k,
        v,
        ks,
        vs,
        scales,
        table,
        row0,
        size,
        request,
        row_len,
        union,
        count,
        bits,
        TPB,
        1.0,
        4,
    )
    out = union_sparse_attention_nvfp4(*args, causal=False, splits=splits, compact_mask=True)
    ref = union_sparse_attention_nvfp4.reference(
        *args, causal=False, splits=splits, compact_mask=True
    )
    assert float(ref.abs().min()) > 0.0
    assert float(out.abs().min()) > 0.0
    _assert_rowwise_close(out, ref, rel_tol=2e-2)


def test_decode_kv_gap_and_empty_request_zeroed() -> None:
    """Verify uncovered rows in DecodeKvNvfp4 are zeroed in both split-half and natural layouts."""
    gen = torch.Generator(device=DEV).manual_seed(404)
    k, v, ks, vs, _, table = _pool([TPB], gen)
    req = torch.tensor([0], dtype=torch.int32, device=DEV)
    lengths = torch.tensor([1], dtype=torch.int32, device=DEV)
    bases = torch.tensor([1], dtype=torch.int32, device=DEV)
    for natural in (False, True):
        got = decode_kv_nvfp4(k, v, ks, vs, table, req, lengths, bases, 2, 1, natural)
        ref = decode_kv_nvfp4.reference(k, v, ks, vs, table, req, lengths, bases, 2, 1, natural)
        if natural:
            assert isinstance(got, torch.Tensor) and isinstance(ref, torch.Tensor)
            assert torch.equal(got, ref)
            assert float(got[:, 0].abs().max()) == 0.0
        else:
            assert isinstance(got, SplitHalfKv) and isinstance(ref, SplitHalfKv)
            assert torch.equal(got.k, ref.k) and torch.equal(got.v, ref.v)
            assert float(got.k[0].abs().max()) == 0.0 and float(got.v[0].abs().max()) == 0.0

        empty_i32 = torch.empty((0,), dtype=torch.int32, device=DEV)
        empty_got = decode_kv_nvfp4(
            k, v, ks, vs, table, empty_i32, empty_i32, empty_i32, 2, 0, natural
        )
        if natural:
            assert isinstance(empty_got, torch.Tensor) and float(empty_got.abs().max()) == 0.0
        else:
            assert isinstance(empty_got, SplitHalfKv)
            assert float(empty_got.k.abs().max()) == 0.0 and float(empty_got.v.abs().max()) == 0.0


def test_split_k_uncovered_row_returns_zero() -> None:
    """Verify split-K merge writes zero for rows not covered by any tile."""
    gen = torch.Generator(device=DEV).manual_seed(505)
    k, v, ks, vs, scales, table = _pool([TPB], gen)
    q = (torch.randn(2, HQ, D, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    row0 = torch.tensor([0], dtype=torch.int32, device=DEV)
    size = torch.tensor([1], dtype=torch.int32, device=DEV)
    request = torch.tensor([0], dtype=torch.int32, device=DEV)
    row_len = torch.tensor([16, 16], dtype=torch.int32, device=DEV)
    out_buf = torch.full_like(q, 9.0)
    args = (
        q,
        k,
        v,
        ks,
        vs,
        scales,
        table,
        row0,
        size,
        request,
        row_len,
        None,
        None,
        None,
        TPB,
        D**-0.5,
        4,
    )
    out = union_sparse_attention_nvfp4(*args, causal=True, splits=2, output=out_buf)
    ref = union_sparse_attention_nvfp4.reference(*args, causal=True, splits=2)
    assert float(out[1].abs().max()) == 0.0
    _assert_rowwise_close(out, ref)
