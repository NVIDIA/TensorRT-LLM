# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Hy4-Flash target-local `fp8_quantize_1x128` OpWrapper.

Drives every cell in `Fp8Quantize1x128.CELLS` through `certifying(op)` against
`op.reference`, verifies CUDA-graph capture and multi-step replay bitwise parity,
checks wrong-recipe negative controls, verifies `AMAX_FLOOR` handling on all-zero
blocks, and verifies the C++ op's loud precondition rejections.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.quantization.fp8_quantize_1x128 import (  # noqa: E501
    AMAX_FLOOR,
    BLOCK,
    E4M3_MAX,
    SCALE_ULP_GATE,
    block_scales,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.quantization.fp8_quantize_1x128 import (  # noqa: E501
    fp8_quantize_1x128 as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "fp8_quantize_1x128 requires a CUDA device"

DEV = "cuda"

#: A code can only disagree with the exactly rounded reference when the quant scale
#: differs by up to CUDA's documented 2-ulp fast-math division bound around a rounding midpoint.
TIE_REL_GATE = 2.0 * 2.0**-23


def _ordinal(codes: torch.Tensor) -> torch.Tensor:
    """Sign-magnitude ordinal of an e4m3 byte: adjacent codes differ by 1."""
    b = codes.view(torch.uint8).int()
    return torch.where(b >= 128, -(b & 0x7F), b & 0x7F)


def _compare(
    out: tuple[torch.Tensor, torch.Tensor],
    ref: tuple[torch.Tensor, torch.Tensor],
) -> tuple[int, float]:
    """Scales within `SCALE_ULP_GATE` fp32 ulp; codes <= 1 e4m3 step off, >= 99.5% bit-exact.

    Returns `(worst_scale_ulp, exact_code_fraction)`.
    """
    data, scales = out
    ref_data, ref_scales = ref
    assert data.dtype == ref_data.dtype == torch.float8_e4m3fn, (data.dtype, ref_data.dtype)
    assert scales.dtype == ref_scales.dtype == torch.float32, (scales.dtype, ref_scales.dtype)
    assert data.shape == ref_data.shape, (data.shape, ref_data.shape)
    assert scales.shape == ref_scales.shape, (scales.shape, ref_scales.shape)
    ulp = (
        scales.contiguous().view(torch.int32).long()
        - ref_scales.contiguous().view(torch.int32).long()
    )
    worst_ulp = int(ulp.abs().max().item())
    assert worst_ulp <= SCALE_ULP_GATE, f"scale {worst_ulp} fp32 ulp off > {SCALE_ULP_GATE}"
    step = (_ordinal(data) - _ordinal(ref_data)).abs()
    max_step = int(step.max().item())
    assert max_step <= 1, f"a code is {max_step} e4m3 steps off"
    exact = 1.0 - (step != 0).float().mean().item()
    assert exact >= 0.995, f"only {100 * exact:.4f}% of codes bit-exact"
    return worst_ulp, exact


def _input(rows: int, cols: int, seed: int, magnitude: float = 3.0) -> torch.Tensor:
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(rows, cols, device=DEV, generator=g) * magnitude).to(torch.bfloat16)


def _assert_misses_are_ties(x: torch.Tensor, data: torch.Tensor, ref_data: torch.Tensor) -> float:
    """Every code disagreement is a rounding tie within the 2-ulp scale band."""
    qs, _ = block_scales(x, False)
    prod = x.float() * qs.repeat_interleave(BLOCK, dim=1)[:, : x.shape[1]]
    diff = data.float() != ref_data.float()  # -0 and +0 are the same code here
    if not bool(diff.any()):
        return 0.0
    mid = ((data.float() + ref_data.float()) / 2).double()
    rel = ((prod.double()[diff] - mid[diff]).abs() / mid[diff].abs()).max().item()
    assert rel <= TIE_REL_GATE, f"a miss {rel:.3e} from its midpoint is not a tie"
    return rel


def _capture(x: torch.Tensor, use_ue8m0: bool):
    """Capture one call over a static buffer after side-stream warmup."""
    static = x.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            op(static, use_ue8m0)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(static, use_ue8m0)
    return graph, static, out


def _same(a: tuple[torch.Tensor, torch.Tensor], b: tuple[torch.Tensor, torch.Tensor]) -> bool:
    """Codes and scales bitwise identical."""
    return torch.equal(a[0].view(torch.uint8), b[0].view(torch.uint8)) and torch.equal(
        a[1].view(torch.int32), b[1].view(torch.int32)
    )


def _check_dequant_roundtrip(
    x: torch.Tensor, data: torch.Tensor, scales: torch.Tensor
) -> None:
    """Independent of `reference`: dequantizing `data * scales.t()` returns `x` within e4m3 ULP.

    E4M3 has 3 mantissa bits (step <= 2^-3 of the value's binade, <= 2^-4 relative rounding
    error on the block maximum). Checking against `x` directly ensures both kernel and
    reference cannot share an identical wrong scale convention.
    """
    rows, cols = x.shape
    nb = (cols + BLOCK - 1) // BLOCK
    scale_exp = scales.t().contiguous().repeat_interleave(BLOCK, dim=1)[:, :cols]
    deq = data.float() * scale_exp
    x_f = x.float()
    block_amax = x_f.view(rows, nb, BLOCK).abs().amax(dim=-1, keepdim=True)
    err = (deq - x_f).view(rows, nb, BLOCK).abs().amax(dim=-1, keepdim=True)
    assert torch.all(err <= block_amax * 2.0**-3 + 1e-6), (
        f"dequant error exceeded e4m3 bound: max ratio {(err / block_amax.clamp_min(1e-9)).max()}"
    )


# ── Certified cells ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:56] for c in op.CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811 — fixture name
    certifying(op)
    spec = cell.spec
    rows, cols, use_ue8m0 = spec["rows"], spec["cols"], spec["use_ue8m0"]
    seed = zlib.crc32(cell.why.encode()) % 2**31
    x = _input(rows, cols, seed=seed)

    data, scales = op(x, use_ue8m0)
    nb = (cols + BLOCK - 1) // BLOCK
    assert data.shape == (rows, cols) and data.is_contiguous() and data.device == x.device
    assert scales.shape == (nb, rows) and scales.is_contiguous() and scales.device == x.device

    ref = op.reference(x, use_ue8m0)
    worst_ulp, exact = _compare((data, scales), ref)
    rel = _assert_misses_are_ties(x, data, ref[0]) if not use_ue8m0 else 0.0
    _check_dequant_roundtrip(x, data, scales)
    print(
        f"  [{rows}x{cols}] {cell.why[:44]}: worst_ulp={worst_ulp}, "
        f"{100 * exact:.4f}% bit-exact, worst_tie={rel:.3e}"
    )

    if not spec.get("capture"):
        return

    # CUDA-graph capture + two-step replay with distinct activations must match eager bitwise.
    graph, static, replayed = _capture(x, use_ue8m0)
    graph.replay()
    torch.cuda.synchronize()
    assert _same(replayed, (data, scales)), "captured replay differs from eager call"

    second = _input(rows, cols, seed=seed + 1)
    assert not torch.equal(second, x)
    static.copy_(second)
    graph.replay()
    torch.cuda.synchronize()
    step2 = (replayed[0].clone(), replayed[1].clone())
    eager2 = op(second, use_ue8m0)
    assert _same(step2, eager2), "second captured replay differs from its eager call"
    assert not _same(step2, (data, scales)), "second replay repeated first step output"
    ref2 = op.reference(second, use_ue8m0)
    _compare(step2, ref2)
    _assert_misses_are_ties(second, step2[0], ref2[0])


# ── Side-stream determinism ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("rows", "cols"),
    [(6, 3072), (64, 3072), (256, 1536), (384, 1536)],
    ids=["dflash6_3072", "decode64_3072", "dep4_256_1536", "dflash384_1536"],
)
def test_side_stream_matches_default_stream_bitwise(rows: int, cols: int) -> None:
    """Execution on a non-default CUDA stream produces bitwise identical outputs."""
    x = _input(rows, cols, seed=101 + rows)
    default_out = op(x)
    alt = torch.cuda.Stream()
    alt.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(alt):
        alt_out = op(x)
    alt.synchronize()
    assert _same(alt_out, default_out)


# ── Negative controls for the comparison band ─────────────────────────────────


def test_wrong_quantization_recipes_are_rejected() -> None:
    """Prove `_compare` rejects wrong scale conventions, layouts, and recipes with wide margin."""
    x = _input(256, 1536, seed=42)
    out = op(x, False)
    ref_data, ref_scales = op.reference(x, False)

    # 1. Power-of-two scales (use_ue8m0=True)
    ue8m0_ref = op.reference(x, True)
    with pytest.raises(AssertionError):
        _compare(out, ue8m0_ref)

    # 2. Inverted scales (quant_scale instead of dequant_scale)
    with pytest.raises(AssertionError):
        _compare(out, (ref_data, 1.0 / ref_scales))

    # 3. Wrong E4M3 max (240.0 instead of 448.0)
    wrong_max_scales = ref_scales * (E4M3_MAX / 240.0)
    with pytest.raises(AssertionError):
        _compare(out, (ref_data, wrong_max_scales))

    # 4. Per-row amax instead of 1x128 per-block amax
    row_amax = x.abs().amax(dim=1, keepdim=True).float().clamp(min=AMAX_FLOOR)
    row_scales = (row_amax / E4M3_MAX).expand(256, 1536 // BLOCK).t().contiguous()
    with pytest.raises(AssertionError):
        _compare(out, (ref_data, row_scales))

    # 5. Square scale transpose bug (M == K/128 == 12 at K=1536): shape matches, values wrong!
    x_sq = _input(12, 1536, seed=99)
    sq_out = op(x_sq, False)
    sq_ref_data, sq_ref_scales = op.reference(x_sq, False)
    assert sq_ref_scales.shape == (12, 12)
    with pytest.raises(AssertionError):
        _compare(sq_out, (sq_ref_data, sq_ref_scales.t().contiguous()))


# ── All-zero block floor behavior ─────────────────────────────────────────────


def test_all_zero_blocks_use_amax_floor() -> None:
    """All-zero 1x128 blocks produce zero codes and `1 / (448 / AMAX_FLOOR)` scale."""
    x = _input(8, 1536, seed=77)
    x[2, 128:256] = 0
    x[5, :] = 0
    data, scales = op(x, False)
    ref = op.reference(x, False)
    _compare((data, scales), ref)
    assert torch.all(data[2, 128:256].float() == 0.0)
    assert torch.all(data[5, :].float() == 0.0)


# ── Loud precondition rejections (why `is_valid` is not overridden) ───────────


def test_loud_precondition_rejections() -> None:
    """Invalid layout, dtype, rank, and K%16!=0 are rejected loudly by the C++ op."""
    strided = torch.randn(8, 3072, dtype=torch.bfloat16, device=DEV)[:, :1536]
    with pytest.raises((RuntimeError, NotImplementedError)):
        op(strided)

    fp16 = torch.randn(8, 1536, dtype=torch.float16, device=DEV)
    with pytest.raises((RuntimeError, NotImplementedError)):
        op(fp16)

    rank3 = torch.randn(2, 4, 1536, dtype=torch.bfloat16, device=DEV)
    with pytest.raises((RuntimeError, NotImplementedError)):
        op(rank3)

    bad_k = torch.randn(8, 1544, dtype=torch.bfloat16, device=DEV)
    with pytest.raises((RuntimeError, NotImplementedError)):
        op(bad_k)
