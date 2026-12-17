# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for Fp8MergedGemm, Nvfp4LowMGemm, and Nvfp4PreqLowMGemm."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.fp8_merged_gemm import (
    fp8_merged_gemm,
    make_merged_fp8_scales,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_low_m_gemm import (
    activation_table,
    nvfp4_low_m_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_preq_low_m_gemm import (
    nvfp4_preq_low_m_gemm,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401


def _is_sm100_or_newer() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


pytestmark = pytest.mark.skipif(not _is_sm100_or_newer(), reason="requires Blackwell (SM100+)")


def _make_nvfp4_weight(n: int, k: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_bf16 = torch.randn((n, k), generator=g, device="cuda", dtype=torch.bfloat16)
    w_inv = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    w_q, w_sf = fp4_quantize(w_bf16, w_inv, 16)
    return w_q.contiguous(), w_sf.contiguous()


@pytest.mark.parametrize(
    "cell", fp8_merged_gemm.CELLS, ids=[c.why[:48] for c in fp8_merged_gemm.CELLS]
)
def test_fp8_merged_gemm_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Matches true-FP32 per-segment scaled FP8 GEMM within 4 BF16 ULPs."""
    certifying(fp8_merged_gemm)
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    n_tot = sum(s["segment_rows"])
    x = torch.randn((s["rows"], s["k"]), generator=g, device="cuda", dtype=torch.bfloat16)
    w_bf16 = torch.randn((n_tot, s["k"]), generator=g, device="cuda", dtype=torch.bfloat16)
    input_scale = torch.tensor([0.25], dtype=torch.float32, device="cuda")
    weight_scales = torch.tensor(
        [0.15 + 0.05 * i for i in range(len(s["segment_rows"]))],
        dtype=torch.float32,
        device="cuda",
    )
    weight = (w_bf16 / weight_scales[0]).to(torch.float8_e4m3fn).contiguous()
    ws0, scales_rel = make_merged_fp8_scales(weight_scales, s["segment_rows"])
    x_fp8 = None
    if s["preq"] and s["rows"] > 0:
        x_fp8, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x, input_scale)

    got0, got1 = fp8_merged_gemm(
        x,
        weight,
        weight_scales,
        input_scale,
        ws0,
        scales_rel,
        s["split_out"],
        s["segment_rows"],
        x_fp8=x_fp8,
    )
    ref0, ref1 = fp8_merged_gemm.reference(
        x,
        weight,
        weight_scales,
        input_scale,
        ws0,
        scales_rel,
        s["split_out"],
        s["segment_rows"],
        x_fp8=x_fp8,
    )
    if s["rows"] == 0:
        assert got0.shape == ref0.shape and got1.shape == ref1.shape
    else:
        assert_within_ulp(got0, ref0, element_ulp=4.0, rms_ulp=2.0)
        assert_within_ulp(got1, ref1, element_ulp=4.0, rms_ulp=2.0)


@pytest.mark.parametrize(
    "cell", nvfp4_low_m_gemm.CELLS, ids=[c.why[:48] for c in nvfp4_low_m_gemm.CELLS]
)
def test_nvfp4_low_m_gemm_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Matches true-FP32 NVFP4 reference across K-split cluster reduction and LUT epilogue."""
    certifying(nvfp4_low_m_gemm)
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    x = torch.randn((s["rows"], s["k"]), generator=g, device="cuda", dtype=torch.bfloat16)
    w_q, w_sf = _make_nvfp4_weight(s["n"], s["k"], cell.seed_base() + 1)
    inv_scale = torch.tensor([1.25], dtype=torch.float32, device="cuda")
    alpha = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    act_table = (
        activation_table(lambda v: v.relu().square(), "relu2_test", x.device)
        if s["with_act"]
        else None
    )
    got = nvfp4_low_m_gemm(x, w_q, w_sf, inv_scale, alpha, act_table=act_table, tactic=s["tactic"])
    ref = nvfp4_low_m_gemm.reference(
        x, w_q, w_sf, inv_scale, alpha, act_table=act_table, tactic=s["tactic"]
    )
    assert got is not None
    assert_within_ulp(got, ref, element_ulp=4.0, rms_ulp=2.0)


@pytest.mark.parametrize(
    "cell", nvfp4_preq_low_m_gemm.CELLS, ids=[c.why[:48] for c in nvfp4_preq_low_m_gemm.CELLS]
)
def test_nvfp4_preq_low_m_gemm_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Matches true-FP32 NVFP4 reference when consuming pre-quantized (x_q, x_sf)."""
    certifying(nvfp4_preq_low_m_gemm)
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    x = torch.randn((s["rows"], s["k"]), generator=g, device="cuda", dtype=torch.bfloat16)
    inv_scale = torch.tensor([1.25], dtype=torch.float32, device="cuda")
    x_q, x_sf = fp4_quantize(x, inv_scale, 16)
    w_q, w_sf = _make_nvfp4_weight(s["n"], s["k"], cell.seed_base() + 1)
    alpha = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    act_table = (
        activation_table(lambda v: v.relu().square(), "relu2_test", x.device)
        if s["with_act"]
        else None
    )
    got = nvfp4_preq_low_m_gemm(
        x_q, x_sf, w_q, w_sf, alpha, act_table=act_table, tactic=s["tactic"]
    )
    ref = nvfp4_preq_low_m_gemm.reference(
        x_q, x_sf, w_q, w_sf, alpha, act_table=act_table, tactic=s["tactic"]
    )
    assert got is not None
    assert_within_ulp(got, ref, element_ulp=4.0, rms_ulp=2.0)


def test_low_m_gemm_guards() -> None:
    x = torch.randn((4, 512), device="cuda", dtype=torch.bfloat16)
    w_q, w_sf = _make_nvfp4_weight(256, 512, seed=7)
    inv_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    alpha = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="BF16"):
        with validating(nvfp4_low_m_gemm):
            nvfp4_low_m_gemm(x.float(), w_q, w_sf, inv_scale, alpha)
    x_q, x_sf = fp4_quantize(x, inv_scale, 16)
    with pytest.raises(AssertionError, match="128 padded"):
        with validating(nvfp4_preq_low_m_gemm):
            nvfp4_preq_low_m_gemm(x_q, x_sf[:16], w_q, w_sf, alpha)
