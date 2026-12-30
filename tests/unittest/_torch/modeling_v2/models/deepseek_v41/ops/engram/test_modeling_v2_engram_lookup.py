# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Engram table lookups: `engram_lookup` (the engine's FP8 gather kernel) against the float64
dequantizing reference, `engram_lookup_packed` bit for bit against its byte-copy reference, and
`engram_packed_projection` within a relative RMS of 1e-2 of the float64 product of the exact operands, and on SM107
`engram_wkv_k64` (the K64 MXFP8 GEMM over the unpacked operand) within the same band, its unpacked operand bit for bit
the packed rows' bytes, and the projection entry routing to it from `WKV_K64_MIN_ROWS` tokens.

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
    WKV_K64_MIN_ROWS,
    engram_lookup_packed,
    engram_packed_projection,
    engram_packed_to_mxfp8,
    engram_wkv_k64,
    engram_wkv_k64_applies,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10),
    reason="the engram lookup is a Blackwell (sm_10x) kernel",
)
_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 kernels",
)

_SM107 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="SM107 K64 MXFP8 GEMM",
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


@_SM103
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


@_SM103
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


def _projection_inputs(s, cell):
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
    return rows, weight, scale, torch.ones(1, dtype=torch.float32, device=DEV)


@_SM107
@pytest.mark.parametrize(
    "cell", engram_wkv_k64.CELLS, ids=[c.why[:44] for c in engram_wkv_k64.CELLS]
)
def test_wkv_k64_cells(cell, certifying):  # noqa: F811
    certifying(engram_wkv_k64)
    s = cell.spec
    rows, weight, scale, alpha = _projection_inputs(s, cell)
    k = weight.shape[1]
    # the unpacked operand: the packed rows' E4M3 bytes and their UE8M0 codes in the CUTLASS 128x4 swizzle
    values, codes = engram_packed_to_mxfp8(rows, k)
    want_v = torch.cat([rows[i, :, : k // s["sources"]] for i in range(s["sources"])], 1)
    want_c = torch.cat(
        [
            rows[i, :, k // s["sources"] : k // s["sources"] + k // s["sources"] // BLOCK]
            for i in range(s["sources"])
        ],
        1,
    )
    assert torch.equal(values.view(torch.uint8), want_v)
    swz = mxfp8_swizzled_scales(want_c.contiguous())
    assert torch.equal(codes[: swz.numel()], swz.reshape(-1)[: codes.numel()])
    got = engram_wkv_k64(rows, weight, scale, mxfp8_swizzled_scales(scale), alpha)
    assert got is not None and got.shape == (s["m"], s["n"]) and got.dtype == torch.bfloat16
    ref = engram_wkv_k64.reference(rows, weight, scale, None, alpha)
    assert _rel(got, ref) < 1e-2, _rel(got, ref)
    # against the packed-row kernel it replaces on the same packed rows (the 3d65 dep2 path on SM107): the same E4M3
    # operands and 1x32 UE8M0 scales, only the FP32 summation order of the MMAs differs
    from tensorrt_llm._torch.kernels.blackwell.engram.packed_projection import (
        engram_packed_projection as packed_row_kernel,
    )

    base = packed_row_kernel(
        rows, weight, mxfp8_swizzled_scales(scale), alpha, out=torch.empty_like(got)
    )
    rel, frac = _rel(got, base), float((got != base).float().mean())
    print(
        f"[wkv-k64 vs packed-row kernel] m={s['m']} rel_rms={rel:.3e} frac_diff={frac:.3e} "
        f"rel_to_fp64: k64={_rel(got, ref):.3e} packed={_rel(base, ref):.3e}"
    )
    # another FP32 summation order: close to the packed kernel and at least as close to fp64
    assert rel < 1e-4, (rel, frac)
    assert _rel(got, ref) <= 1.1 * _rel(base, ref) + 1e-6, (_rel(got, ref), _rel(base, ref))
    # the projection entry routes here from WKV_K64_MIN_ROWS tokens (eager)
    assert engram_wkv_k64_applies(s["m"], k, s["sources"], rows.device) == (
        s["m"] >= WKV_K64_MIN_ROWS
    )
    if s["m"] >= WKV_K64_MIN_ROWS:
        assert torch.equal(
            engram_packed_projection(rows, weight, scale, mxfp8_swizzled_scales(scale), alpha), got
        )
