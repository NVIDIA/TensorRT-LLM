# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive the SM90 W8A16 rowwise op over its CELLS and the target's TP4 shapes, and the rowwise
W8A8 op with and without ``small_m_w8a16``: FP32 references, repeated calls and the unchanged
W8A8 bits."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.w8a8 import (
    fp8_rowwise_from_mxfp8,
    fp8_rowwise_mm,
    fp8_rowwise_w8a16_mm,
    prepare_rowwise_w8a16,
    rowwise_rows,
)

__extra_import_path__ = ["../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the W8A16 rowwise kernels target SM90",
)

# The family's contract for an SM90 FP8 GEMM with full FP32 accumulation, as for the W8A8 op
# (test_w8a8_ops.py): the relative RMS against the FP32 reference stays within 1e-3.
_FP32_ACCUMULATION_REL_RMS = 1e-3
# The switch's contract, written out rather than read from w8a8.W8A16_MAX_ROWS: calls of up to 16 rows
# run W8A16 and 17 rows keep the W8A8 bits. A bound read from the module under test would move with
# a change to that bound, and the test would not see it.
_CONTRACT_MAX_ROWS = 16

# Rank-local (N, K) and row-scale kind of the rowwise projections at TP4 (MoE TP4 x EP1):
# "mxfp8" ones convert from the checkpoint's MXFP8 with power-of-two row scales.
_TP4 = {
    "gdp_in": (7720, 5632, "mxfp8"),
    "shared_up": (1792, 5632, "mxfp8"),
    "shared_down": (5632, 1792, "mxfp8"),
}
#: The shapes this target runs, by target, as the catalog asks (catalog/_op.py): one-request
#: decode at TP4, a draft step (1 row) and a verify of six draft tokens (7 rows).
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "mxfp8__sm_90__default": tuple(
        Cell(
            why=f"{scales} row scales, TP4 {name}, {rows} row{'s' if rows > 1 else ''}",
            spec=dict(rows=rows, n=n, k=k, scales=scales, edges=rows > 2),
        )
        for name, (n, k, scales) in _TP4.items()
        for rows in (1, 7)
    )
}


def _rowwise_weight(n: int, k: int, scales: str, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """[N padded to 16, K] E4M3 and [1, N padded] FP32 row scales of one kind, outputs near 1.

    "mxfp8": random MXFP8 converted by ``w8a8.fp8_rowwise_from_mxfp8`` (power-of-two row
    scales, the largest block exponent of each row). "po2": random E4M3 with power-of-two row
    scales, for any K. "amax448": random BF16 with row scales ``s = amax / 448``, not powers of
    two, and ``q = (w / s).clamp(+-448)`` rounded to E4M3.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    padded = rowwise_rows(n)
    unit = round(float(torch.tensor(64.0 * k**0.5).log2()))
    if scales == "mxfp8":
        e4m3 = (torch.randn((n, k), generator=gen, device="cuda") * 64).clamp(-448, 448)
        exponents = torch.randint(
            125 - unit, 129 - unit, (n, k // 32), generator=gen, device="cuda"
        ).to(torch.uint8)
        return fp8_rowwise_from_mxfp8(e4m3.to(torch.float8_e4m3fn), exponents, padded)
    weight = torch.zeros((padded, k), dtype=torch.float8_e4m3fn, device="cuda")
    row_scales = torch.ones((1, padded), dtype=torch.float32, device="cuda")
    if scales == "po2":
        e4m3 = (torch.randn((n, k), generator=gen, device="cuda") * 64).clamp(-448, 448)
        weight[:n] = e4m3.to(torch.float8_e4m3fn)
        exponents = torch.randint(-2 - unit, 2 - unit, (n,), generator=gen, device="cuda")
        row_scales[0, :n] = torch.exp2(exponents.float())
        return weight, row_scales
    assert scales == "amax448", scales
    wide = (torch.randn((n, k), generator=gen, device="cuda") / k**0.5).bfloat16().float()
    amax = wide.abs().amax(dim=1).clamp_min(1e-12)
    row_scales[0, :n] = amax / 448.0
    weight[:n] = (wide / row_scales[0, :n, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return weight, row_scales


def _rel_rms(actual: torch.Tensor, expected: torch.Tensor) -> float:
    error = (actual.float() - expected.float()).pow(2).mean().sqrt()
    return float(error / expected.float().pow(2).mean().sqrt().clamp_min(1e-9))


def _activations(rows: int, k: int, seed: int, edges: bool) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((rows, k), generator=gen, device="cuda").bfloat16()
    if edges:
        # Row 0 is zero; the last row selects column k // 3, a single exact product.
        x[0] = 0
        x[-1] = 0
        x[-1, k // 3] = 1.0
    return x


def _check_cell(
    spec: dict,
    scales: str,
    arm: Callable[..., None],
    record_property: Callable[[str, object], None],
) -> None:
    rows, n, k = spec["rows"], spec["n"], spec["k"]
    edges = bool(spec.get("edges"))
    weight, row_scales = _rowwise_weight(n, k, scales, seed=17 + rows + n)
    assert scales != "amax448" or not bool((torch.log2(row_scales[0, :n]) % 1 == 0).all()), (
        "amax / 448 cells must hold scales that are not powers of two"
    )
    x = _activations(rows, k, seed=11 + rows, edges=edges)
    # The kernels a view of this weight compiles at load.
    kernels = prepare_rowwise_w8a16(weight, n)
    arm(fp8_rowwise_w8a16_mm)
    with true_fp32_matmul():
        actual = fp8_rowwise_w8a16_mm(x, weight, row_scales, n, kernels)
        expected = fp8_rowwise_w8a16_mm.reference(x, weight, row_scales, n, kernels)
        again = fp8_rowwise_w8a16_mm(x, weight, row_scales, n, kernels)
        # The reference, written out here: BF16 activations times the dequantized weights in FP32.
        dense = weight[:n].float() * row_scales[0, :n, None]
        independent = (x.float() @ dense.T).bfloat16()
    assert actual.shape == (rows, n) and actual.dtype == torch.bfloat16 and actual.is_contiguous()
    assert torch.equal(expected, independent)
    # No kernel accumulates with atomics: the warps add in warp order, so the bits repeat.
    assert torch.equal(again, actual)
    if edges:
        assert not actual[0].any()
        # One exact product times the row scale in FP32, rounded once: the reference's bits.
        assert torch.equal(actual[-1], expected[-1])
    drift = _rel_rms(actual, expected)
    record_property("w8a16_rel_rms", drift)
    # The W8A8 op quantizes the same activations per token; recorded, not gated.
    record_property("w8a8_rel_rms", _rel_rms(fp8_rowwise_mm(x, weight, row_scales, n), expected))
    assert drift <= _FP32_ACCUMULATION_REL_RMS, drift
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    # Every row's output is computed: a skipped or misplaced row stands out against its norm.
    row_error = (actual.float() - expected.float()).norm(dim=1)
    assert bool((row_error <= 0.01 * expected.float().norm(dim=1) + 1e-6).all())


# The scale kind comes first in each id: "po2-<why>", "amax448-<why>".
@pytest.mark.parametrize("cell", fp8_rowwise_w8a16_mm.CELLS, ids=lambda c: c.why)
@pytest.mark.parametrize("scales", ["po2", "amax448"])
def test_w8a16_rowwise_cells(
    cell: Cell,
    scales: str,
    certifying: Callable[..., None],  # noqa: F811
    record_property: Callable[[str, object], None],
) -> None:
    _check_cell(dict(cell.spec), scales, certifying, record_property)


@pytest.mark.parametrize("cell", TARGET_CELLS["mxfp8__sm_90__default"], ids=lambda c: c.why)
def test_w8a16_rowwise_target_cells(
    cell: Cell,
    certifying: Callable[..., None],  # noqa: F811
    record_property: Callable[[str, object], None],
) -> None:
    _check_cell(dict(cell.spec), cell.spec["scales"], certifying, record_property)


@pytest.mark.parametrize("name", ["gdp_in", "shared_down"])
def test_switch_sends_small_calls_to_w8a16_and_keeps_the_w8a8_bits(
    name: str,
    certifying: Callable[..., None],  # noqa: F811
) -> None:
    n, k, scales = _TP4[name]
    weight, row_scales = _rowwise_weight(n, k, scales, seed=5)
    kernels = prepare_rowwise_w8a16(weight, n)
    certifying(fp8_rowwise_mm)
    for rows in (1, 2, 7, _CONTRACT_MAX_ROWS, _CONTRACT_MAX_ROWS + 1, 64, 129):
        x = _activations(rows, k, seed=rows, edges=False)
        args = (x, weight, row_scales, n)
        with true_fp32_matmul():
            default = fp8_rowwise_mm(*args)
            off = fp8_rowwise_mm(*args, small_m_w8a16=False)
            on = fp8_rowwise_mm(*args, small_m_w8a16=True, w8a16_kernels=kernels)
            expected = fp8_rowwise_mm.reference(*args, small_m_w8a16=True, w8a16_kernels=kernels)
            # The W8A8 reference in the same FP32 block: outside it torch 2.12 runs the FP32
            # product as TF32 (catalog/_op.py true_fp32_matmul) and the bits differ.
            ref_default = fp8_rowwise_mm.reference(*args)
        # small_m_w8a16=False gives the bits of the call without the argument.
        assert torch.equal(off, default)
        if rows <= _CONTRACT_MAX_ROWS:
            assert torch.equal(on, fp8_rowwise_w8a16_mm(*args, kernels))
            assert not torch.equal(on, default), "the switch must change small calls"
            assert _rel_rms(on, expected) <= _FP32_ACCUMULATION_REL_RMS
        else:
            # From 17 rows the switch leaves the W8A8 kernels and their bits.
            assert torch.equal(on, default)
            assert torch.equal(expected, ref_default)


def test_misaligned_activations_are_copied() -> None:
    n, k, scales = _TP4["shared_up"]
    weight, row_scales = _rowwise_weight(n, k, scales, seed=9)
    kernels = prepare_rowwise_w8a16(weight, n)
    for rows in (1, 7):
        flat = torch.empty(rows * k + 1, dtype=torch.bfloat16, device="cuda")
        x = flat[1:].view(rows, k)
        x.copy_(_activations(rows, k, seed=rows, edges=False))
        assert x.is_contiguous() and x.data_ptr() % 16
        expected = fp8_rowwise_w8a16_mm(x.clone(), weight, row_scales, n, kernels)
        assert torch.equal(fp8_rowwise_w8a16_mm(x, weight, row_scales, n, kernels), expected)
