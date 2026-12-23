# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Engram table lookups: `engram_lookup` (the engine's FP8 gather kernel) against the float64
dequantizing reference, `engram_lookup_packed` bit for bit against its byte-copy reference, and
`engram_packed_projection` within a relative RMS of 1e-2 of the float64 product of the exact operands.

The gather kernel multiplies an E4M3 value by a power of two (exact in fp32) and rounds once to bf16, as the reference
does, so the two must agree bit for bit. MXFP4 tables (every byte value, so every E2M1 code pair) go through the same
check: the kernel widens E2M1 to E4M3 exactly.
"""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.kernels.blackwell.engram.lookup import packed_row_bytes
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_mxfp8_linear import (  # noqa: E501
    mxfp8_swizzled_scales,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_lookup import (
    e2m1_to_e4m3_bytes,
    engram_lookup,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_packed import (
    engram_lookup_packed,
    engram_packed_projection,
    engram_packed_to_mxfp8,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10),
    reason="the engram lookup is a Blackwell (sm_10x) kernel",
)
_PACKED = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="SM103 or SM107 packed Engram kernels",
)

DIM, BLOCK = 128, 32


def _inputs(spec, cell):
    gen = gen_for(cell)
    rows, heads, local = spec["rows"], spec["heads"], spec["local_heads"]
    if spec.get("mxfp4"):  # E2M1 pairs: any byte is a valid pair of codes
        weight = torch.randint(
            0, 256, (rows, DIM // 2), generator=gen, device=DEV, dtype=torch.uint8
        )
    else:
        values = torch.randn(rows, DIM, generator=gen, device=DEV) * 4
        weight = values.to(torch.float8_e4m3fn).view(torch.uint8)
    scale = torch.randint(
        118, 134, (rows, DIM // BLOCK), generator=gen, device=DEV, dtype=torch.uint8
    )
    bucket = rows // heads
    offsets_all = torch.arange(heads, device=DEV, dtype=torch.int64) * bucket
    ids = torch.randint(
        0, bucket, (spec["tokens"], heads), generator=gen, device=DEV, dtype=torch.int64
    )
    head_start = spec["head_start"]
    offsets = offsets_all[head_start : head_start + local].clone()
    if spec["masked"]:  # this rank holds the lower half of the rows
        vocab_start, vocab_end = 0, rows // 2
    else:  # a head shard holds its heads' buckets, rebased to its first row
        vocab_start, vocab_end = int(offsets[0]), int(offsets[-1]) + bucket
        offsets = offsets - vocab_start
        weight, scale = (
            weight[vocab_start:vocab_end].contiguous(),
            scale[vocab_start:vocab_end].contiguous(),
        )
    out = torch.empty(spec["tokens"], local, DIM, dtype=torch.bfloat16, device=DEV)
    kwargs = dict(head_start=head_start, block_size=BLOCK, masked=spec["masked"], vocab_start=vocab_start,
                  vocab_end=vocab_end, num_ctas=64, mxfp4=spec.get("mxfp4", False))  # fmt: skip
    return (weight, scale, ids, offsets, out), kwargs


@pytest.mark.parametrize("cell", engram_lookup.CELLS, ids=[c.why[:44] for c in engram_lookup.CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(engram_lookup)
    args, kwargs = _inputs(cell.spec, cell)
    got = engram_lookup(*args, **kwargs)
    ref = engram_lookup.reference(*args, **kwargs)
    assert got.dtype == torch.bfloat16 and got.shape == args[4].shape
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_refusals_that_would_misread_the_table():
    """int32 ids, an offsets row short of the local heads, or an MXFP4 table of E4M3 row width would each be read as
    other rows / codes."""
    args, kwargs = _inputs(engram_lookup.CELLS[0].spec, engram_lookup.CELLS[0])
    engram_lookup.is_valid(*args, **kwargs)
    weight, scale, ids, offsets, out = args
    with pytest.raises(AssertionError):
        engram_lookup.is_valid(weight, scale, ids.int(), offsets, out, **kwargs)
    with pytest.raises(AssertionError):
        engram_lookup.is_valid(weight, scale, ids, offsets[:-1], out, **kwargs)
    cell = next(c for c in engram_lookup.CELLS if c.spec.get("mxfp4"))
    args, kwargs = _inputs(cell.spec, cell)
    engram_lookup.is_valid(*args, **kwargs)
    weight, scale, ids, offsets, out = args
    wide = torch.zeros(weight.shape[0], weight.shape[1] * 2, dtype=torch.uint8, device=DEV)
    with pytest.raises(AssertionError):
        engram_lookup.is_valid(wide, scale, ids, offsets, out, **kwargs)


def test_e2m1_widening_is_the_code_table():
    """The reference's E2M1 -> E4M3 widening: every code's value (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives)."""
    codes = torch.arange(16, dtype=torch.uint8, device=DEV)
    packed = codes | (codes.flip(0) << 4)  # element 0 is the low nibble
    wide = e2m1_to_e4m3_bytes(packed).view(torch.float8_e4m3fn).float()
    mags = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=DEV)
    values = torch.cat([mags, -mags])
    assert torch.equal(wide[0::2], values) and torch.equal(wide[1::2], values.flip(0))


def _rel(a, b):
    return (
        (a.float() - b.float()).square().mean().sqrt() / b.float().square().mean().sqrt()
    ).item()


def _table(rows, dim, gen, mxfp4=False):
    if mxfp4:  # E2M1 pairs, dim / 2 bytes a row
        weight = torch.randint(
            0, 256, (rows, dim // 2), generator=gen, device=DEV, dtype=torch.uint8
        )
    else:
        weight = (
            (torch.randn(rows, dim, generator=gen, device=DEV) * 4)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
    scale = torch.randint(
        118, 134, (rows, dim // BLOCK), generator=gen, device=DEV, dtype=torch.uint8
    )
    return weight, scale


@_PACKED
@pytest.mark.parametrize(
    "cell", engram_lookup_packed.CELLS, ids=[c.why[:44] for c in engram_lookup_packed.CELLS]
)
def test_lookup_cells(cell, certifying):  # noqa: F811
    certifying(engram_lookup_packed)
    s = cell.spec
    gen = gen_for(cell)
    weight, scale = _table(s["rows"], s["dim"], gen, s.get("mxfp4", False))
    bucket = s["rows"] // s["heads"]
    offsets = (torch.arange(s["heads"], device=DEV) * bucket)[
        s["head_start"] : s["head_start"] + s["local_heads"]
    ]
    offsets = offsets.contiguous()
    ids = torch.randint(
        0, bucket, (s["tokens"], s["heads"]), generator=gen, device=DEV, dtype=torch.int64
    )
    kw = dict(
        head_start=s["head_start"],
        local_heads=s["local_heads"],
        block_size=BLOCK,
        num_ctas=64,
        mxfp4=s.get("mxfp4", False),
    )
    got = engram_lookup_packed(weight, scale, ids, offsets, **kw)
    ref = engram_lookup_packed.reference(weight, scale, ids, offsets, **kw)
    k = s["local_heads"] * s["dim"]
    assert got.dtype == torch.uint8 and got.shape == ref.shape
    assert torch.equal(
        got[:, : k + k // BLOCK], ref[:, : k + k // BLOCK]
    )  # the row padding is not written


@_PACKED
@pytest.mark.parametrize(
    "cell", engram_packed_projection.CELLS, ids=[c.why[:44] for c in engram_packed_projection.CELLS]
)
def test_projection_cells(cell, certifying):  # noqa: F811
    certifying(engram_packed_projection)
    s = cell.spec
    gen = gen_for(cell)
    k = s["heads"] * s["dim"]
    local_k = k // s["sources"]
    rb = packed_row_bytes(s["heads"] // s["sources"], s["dim"], BLOCK)
    total = 2 * s["m"] if s.get("slice") else s["m"]
    packed = torch.zeros(s["sources"], total, rb, dtype=torch.uint8, device=DEV)
    vals = (torch.randn(s["sources"], total, local_k, generator=gen, device=DEV) * 4).to(
        torch.float8_e4m3fn
    )
    packed[:, :, :local_k] = vals.view(torch.uint8)
    packed[:, :, local_k : local_k + local_k // BLOCK] = torch.randint(
        120,
        130,
        (s["sources"], total, local_k // BLOCK),
        generator=gen,
        device=DEV,
        dtype=torch.uint8,
    )
    rows = packed[:, s["m"] : 2 * s["m"]] if s.get("slice") else packed
    weight = (torch.randn(s["n"], k, generator=gen, device=DEV) * 2).to(torch.float8_e4m3fn)
    scale = torch.randint(
        118, 126, (s["n"], k // BLOCK), generator=gen, device=DEV, dtype=torch.uint8
    )
    alpha = torch.ones(1, dtype=torch.float32, device=DEV)
    got = engram_packed_projection(rows, weight, scale, mxfp8_swizzled_scales(scale), alpha)
    ref = engram_packed_projection.reference(rows, weight, scale, None, alpha)
    assert got.shape == (s["m"], s["n"]) and got.dtype == torch.bfloat16
    assert _rel(got, ref) < 1e-2, _rel(got, ref)

    if s["m"] == 9500 and torch.cuda.get_device_capability() == (10, 7):
        # MV2-EXCEPTION(unit-test): changing alpha rank used to reuse an incompatible GEMM signature.
        from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
            cute_dsl_mxfp8_prefill_gemm_rubin,
        )

        values, codes = engram_packed_to_mxfp8(rows, k)
        swizzled = mxfp8_swizzled_scales(scale)
        for factor in (alpha, alpha.view(())):
            result = cute_dsl_mxfp8_prefill_gemm_rubin(values, weight, codes, swizzled, factor)
            assert result is not None
            torch.testing.assert_close(result, got, atol=0, rtol=0)
