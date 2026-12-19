# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for Fp8MergedGemm, Nvfp4LowMGemm, and Nvfp4PreqLowMGemm."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.gemm.nvfp4_low_m import (
    _inline_cta_cap,
    _preq_cta_cap,
    default_tactic,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.fp8_merged_gemm import (
    fp8_merged_gemm,
    make_merged_fp8_scales,
    pack_merged_fp8_weights,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_low_m_gemm import (
    build_activation_table,
    nvfp4_low_m_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_preq_low_m_gemm import (
    nvfp4_preq_low_m_gemm,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="requires Blackwell SM100/SM103 GPU",
)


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
    if s["rows"] == 8:
        # Exercise 3-D 1-element scalar input_scale in reference and kernel paths.
        input_scale = input_scale.reshape(1, 1, 1)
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

    res = fp8_merged_gemm(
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
    assert res is not None
    got0, got1 = res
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
    if s["rows"] == 8:
        # Exercise 3-D 1-element scalar alpha in reference and kernel paths.
        alpha = alpha.reshape(1, 1, 1)
    act_table = (
        build_activation_table(lambda v: v.relu().square(), x.device) if s["with_act"] else None
    )
    got = nvfp4_low_m_gemm(x, w_q, w_sf, inv_scale, alpha, act_table=act_table, tactic=s["tactic"])
    ref = nvfp4_low_m_gemm.reference(
        x, w_q, w_sf, inv_scale, alpha, act_table=act_table, tactic=s["tactic"]
    )
    if got is None and s["tactic"] is None:
        # AutoTuner selected the cuBLASLt fallback runner; still verify kernel numerics directly.
        fallback_tactic = default_tactic(
            s["n"], s["k"], s["rows"], max_ctas=_inline_cta_cap(s["rows"])
        )
        got = nvfp4_low_m_gemm(
            x, w_q, w_sf, inv_scale, alpha, act_table=act_table, tactic=fallback_tactic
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
    if s["rows"] == 8:
        # Exercise 3-D 1-element scalar alpha in reference and kernel paths.
        alpha = alpha.reshape(1, 1, 1)
    act_table = (
        build_activation_table(lambda v: v.relu().square(), x.device) if s["with_act"] else None
    )
    allow_high_m = s.get("allow_high_m", False)
    got = nvfp4_preq_low_m_gemm(
        x_q,
        x_sf,
        w_q,
        w_sf,
        alpha,
        act_table=act_table,
        allow_high_m=allow_high_m,
        tactic=s["tactic"],
    )
    ref = nvfp4_preq_low_m_gemm.reference(
        x_q,
        x_sf,
        w_q,
        w_sf,
        alpha,
        act_table=act_table,
        allow_high_m=allow_high_m,
        tactic=s["tactic"],
    )
    if got is None and s["tactic"] is None:
        # AutoTuner selected the cuBLASLt fallback runner; still verify kernel numerics directly.
        fallback_tactic = default_tactic(
            s["n"], s["k"], s["rows"], max_ctas=_preq_cta_cap(s["rows"])
        )
        got = nvfp4_preq_low_m_gemm(
            x_q,
            x_sf,
            w_q,
            w_sf,
            alpha,
            act_table=act_table,
            allow_high_m=allow_high_m,
            tactic=fallback_tactic,
        )
    assert got is not None
    assert_within_ulp(got, ref, element_ulp=4.0, rms_ulp=2.0)


def test_low_m_gemm_guards() -> None:
    x = torch.randn((4, 512), device="cuda", dtype=torch.bfloat16)
    w_q, w_sf = _make_nvfp4_weight(256, 512, seed=7)
    inv_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    alpha = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    lut = build_activation_table(lambda v: v.relu().square(), x.device)
    lut_strided = torch.stack([lut, torch.zeros_like(lut)], dim=-1)[:, 0]

    with pytest.raises(AssertionError, match="BF16"):
        with validating(nvfp4_low_m_gemm):
            nvfp4_low_m_gemm(x.float(), w_q, w_sf, inv_scale, alpha)
    # Non-contiguous stride-2 activation LUT must be rejected by both NVFP4 wrappers and launchers.
    with pytest.raises(AssertionError, match="act_table"):
        with validating(nvfp4_low_m_gemm):
            nvfp4_low_m_gemm(x, w_q, w_sf, inv_scale, alpha, act_table=lut_strided)
    with pytest.raises(AssertionError, match="act_table"):
        nvfp4_low_m_gemm(x, w_q, w_sf, inv_scale, alpha, act_table=lut_strided)
    # Undersized weight_scale (< 8192 bytes for N=256, K=512) must be rejected.
    with pytest.raises(AssertionError, match="weight_scale"):
        with validating(nvfp4_low_m_gemm):
            nvfp4_low_m_gemm(x, w_q, w_sf.reshape(-1)[:4096], inv_scale, alpha)
    # Non-contiguous weight must be rejected.
    with pytest.raises(AssertionError, match="weight"):
        with validating(nvfp4_low_m_gemm):
            nvfp4_low_m_gemm(x, w_q.t().contiguous().t(), w_sf, inv_scale, alpha)

    x_q, x_sf = fp4_quantize(x, inv_scale, 16)
    with pytest.raises(AssertionError, match="128 padded"):
        with validating(nvfp4_preq_low_m_gemm):
            nvfp4_preq_low_m_gemm(x_q, x_sf[:16], w_q, w_sf, alpha)
    with pytest.raises(AssertionError, match="act_table"):
        with validating(nvfp4_preq_low_m_gemm):
            nvfp4_preq_low_m_gemm(x_q, x_sf, w_q, w_sf, alpha, act_table=lut_strided)
    with pytest.raises(AssertionError, match="act_table"):
        nvfp4_preq_low_m_gemm(x_q, x_sf, w_q, w_sf, alpha, act_table=lut_strided)
    with pytest.raises(AssertionError, match="weight_scale"):
        with validating(nvfp4_preq_low_m_gemm):
            nvfp4_preq_low_m_gemm(x_q, x_sf, w_q, w_sf.reshape(-1)[:4096], alpha)

    # FP8 merged guards: non-contiguous scales_rel / weight_scales / x_fp8 must be rejected.
    seg = (256, 128, 128)
    n_tot = sum(seg)
    fp8_w = torch.randn((n_tot, 512), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    in_scale = torch.tensor([0.25], dtype=torch.float32, device="cuda")
    w_scales = torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device="cuda")
    ws0, scales_rel = make_merged_fp8_scales(w_scales, seg)
    scales_rel_strided = torch.stack([scales_rel, torch.zeros_like(scales_rel)], dim=-1)[:, 0]
    w_scales_strided = torch.stack([w_scales, torch.zeros_like(w_scales)], dim=-1)[:, 0]
    with pytest.raises(AssertionError, match="scales_rel"):
        with validating(fp8_merged_gemm):
            fp8_merged_gemm(x, fp8_w, w_scales, in_scale, ws0, scales_rel_strided, 384, seg)
    with pytest.raises(ValueError, match="scales_rel"):
        fp8_merged_gemm(x, fp8_w, w_scales, in_scale, ws0, scales_rel_strided, 384, seg)
    with pytest.raises(AssertionError, match="weight_scales"):
        with validating(fp8_merged_gemm):
            fp8_merged_gemm(x, fp8_w, w_scales_strided, in_scale, ws0, scales_rel, 384, seg)
    x_fp8_nc = torch.empty((4, 1024), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)[
        :, :512
    ]
    with pytest.raises(AssertionError, match="x_fp8"):
        with validating(fp8_merged_gemm):
            fp8_merged_gemm(x, fp8_w, w_scales, in_scale, ws0, scales_rel, 384, seg, x_fp8=x_fp8_nc)

    # Supplying x_fp8 at low M must consume x_fp8 identically to reference (not re-quantize x).
    x_fp8_custom = (torch.ones_like(x) * 2.0).to(torch.float8_e4m3fn).contiguous()
    got_lo = fp8_merged_gemm(
        torch.zeros_like(x),
        fp8_w,
        w_scales,
        in_scale,
        ws0,
        scales_rel,
        384,
        seg,
        x_fp8=x_fp8_custom,
    )
    ref_lo = fp8_merged_gemm.reference(
        torch.zeros_like(x),
        fp8_w,
        w_scales,
        in_scale,
        ws0,
        scales_rel,
        384,
        seg,
        x_fp8=x_fp8_custom,
    )
    assert got_lo is not None
    assert_within_ulp(got_lo[0], ref_lo[0], element_ulp=4.0, rms_ulp=2.0)
    assert_within_ulp(got_lo[1], ref_lo[1], element_ulp=4.0, rms_ulp=2.0)

    # pack_merged_fp8_weights must validate before rebinding any source weight storage.
    w0 = torch.empty((128, 512), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    w1 = torch.empty((128, 512), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    p0 = SimpleNamespace(
        weight=w0,
        weight_scale=torch.tensor([0.2], dtype=torch.float32, device="cuda"),
        input_scale=torch.tensor([0.25], dtype=torch.float32, device="cuda"),
    )
    p1 = SimpleNamespace(
        weight=w1,
        weight_scale=torch.tensor([0.3], dtype=torch.float32, device="cuda"),
        input_scale=torch.tensor([0.50], dtype=torch.float32, device="cuda"),
    )
    ptr0, ptr1 = w0.data_ptr(), w1.data_ptr()
    with pytest.raises(ValueError, match="input_scale"):
        pack_merged_fp8_weights([p0, p1], split_out=128)
    assert w0.data_ptr() == ptr0 and w1.data_ptr() == ptr1
    with pytest.raises(ValueError, match="non-empty"):
        pack_merged_fp8_weights([], split_out=128)
