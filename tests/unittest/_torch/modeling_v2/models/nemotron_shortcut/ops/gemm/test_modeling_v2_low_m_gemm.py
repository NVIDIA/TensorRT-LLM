# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for Fp8MergedGemm, Nvfp4LowMGemm, and Nvfp4PreqLowMGemm."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.gemm.fp8_merged import (
    merged_fp8,
    run_merged_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.gemm.nvfp4_low_m import (
    _tuning as nvfp4_low_m_tuning,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.gemm.nvfp4_low_m import (
    supported as nvfp4_supported,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.gemm.nvfp4_low_m import (
    tuned_nvfp4_preq_low_m,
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
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="requires Blackwell SM100/SM103/SM107 GPU",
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
def test_nvfp4_low_m_gemm_certified_cells(cell, certifying, monkeypatch) -> None:  # noqa: F811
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
    ref = nvfp4_low_m_gemm.reference(
        x, w_q, w_sf, inv_scale, alpha, act_table=act_table, tactic=s["tactic"]
    )
    if s["tactic"] is None:
        # Deterministically verify both automatic-dispatch outcomes without silent fallback retries.
        monkeypatch.setattr(
            AutoTuner, "choose_one", lambda self, op, runners, cfg, inp: (runners[1], 0)
        )
        assert (
            nvfp4_low_m_gemm(x, w_q, w_sf, inv_scale, alpha, act_table=act_table, tactic=None)
            is None
        )
        monkeypatch.setattr(
            AutoTuner, "choose_one", lambda self, op, runners, cfg, inp: (runners[0], -1)
        )
        got = nvfp4_low_m_gemm(x, w_q, w_sf, inv_scale, alpha, act_table=act_table, tactic=None)
    else:
        got = nvfp4_low_m_gemm(
            x, w_q, w_sf, inv_scale, alpha, act_table=act_table, tactic=s["tactic"]
        )
    assert got is not None
    assert_within_ulp(got, ref, element_ulp=4.0, rms_ulp=2.0)


@pytest.mark.parametrize(
    "cell", nvfp4_preq_low_m_gemm.CELLS, ids=[c.why[:48] for c in nvfp4_preq_low_m_gemm.CELLS]
)
def test_nvfp4_preq_low_m_gemm_certified_cells(cell, certifying, monkeypatch) -> None:  # noqa: F811
    """Matches true-FP32 NVFP4 reference when consuming pre-quantized (x_q, x_sf)."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.rubin_tcgen05 import (
        sm107_cute_dsl_fp4_enabled,
    )

    if cell.spec["tactic"] is None and sm107_cute_dsl_fp4_enabled(torch.device("cuda")):
        chooser_calls = 0

        def _forbid_choose(*_a, **_kw):
            nonlocal chooser_calls
            chooser_calls += 1
            raise AssertionError("M=48/K=2048 should decline before AutoTuner on SM107")

        monkeypatch.setattr(AutoTuner, "choose_one", _forbid_choose)
        inv_s = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        x48_q, x48_sf = fp4_quantize(
            torch.randn((48, 2048), device="cuda", dtype=torch.bfloat16), inv_s, 16
        )
        w2k_q, w2k_sf = _make_nvfp4_weight(256, 2048, seed=99)
        assert (
            nvfp4_preq_low_m_gemm(
                x48_q, x48_sf, w2k_q, w2k_sf, inv_s, allow_high_m=True, tactic=None
            )
            is None
        )
        assert chooser_calls == 0
        monkeypatch.undo()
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
    if s["tactic"] is None:
        monkeypatch.setattr(
            AutoTuner, "choose_one", lambda self, op, runners, cfg, inp: (runners[1], 0)
        )
        assert (
            nvfp4_preq_low_m_gemm(
                x_q,
                x_sf,
                w_q,
                w_sf,
                alpha,
                act_table=act_table,
                allow_high_m=allow_high_m,
                tactic=None,
            )
            is None
        )
        monkeypatch.setattr(
            AutoTuner, "choose_one", lambda self, op, runners, cfg, inp: (runners[0], -1)
        )
        got = nvfp4_preq_low_m_gemm(
            x_q,
            x_sf,
            w_q,
            w_sf,
            alpha,
            act_table=act_table,
            allow_high_m=allow_high_m,
            tactic=None,
        )
    else:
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
    assert got is not None
    assert_within_ulp(got, ref, element_ulp=4.0, rms_ulp=2.0)


def test_low_m_gemm_guards(monkeypatch) -> None:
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

    # Successful FP8 packing preserves distinct source values and rebinds each weight to its slice.
    w_a = torch.full((128, 512), 1.0, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    w_b = torch.full((128, 512), -2.0, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    w_a_orig = w_a.clone()
    w_b_orig = w_b.clone()
    shared_in = torch.tensor([0.25], dtype=torch.float32, device="cuda")
    pa = SimpleNamespace(
        weight=w_a,
        weight_scale=torch.tensor([0.2], dtype=torch.float32, device="cuda"),
        input_scale=shared_in,
    )
    pb = SimpleNamespace(
        weight=w_b,
        weight_scale=torch.tensor([0.6], dtype=torch.float32, device="cuda"),
        input_scale=shared_in.clone(),
    )
    packed_fp8 = pack_merged_fp8_weights([pa, pb], split_out=128)
    assert packed_fp8.segment_rows == (128, 128)
    assert torch.equal(w_a.view(torch.uint8), w_a_orig.view(torch.uint8))
    assert torch.equal(w_b.view(torch.uint8), w_b_orig.view(torch.uint8))
    assert torch.equal(packed_fp8.weight[:128].view(torch.uint8), w_a_orig.view(torch.uint8))
    assert torch.equal(packed_fp8.weight[128:].view(torch.uint8), w_b_orig.view(torch.uint8))
    assert w_a.data_ptr() == packed_fp8.weight[:128].data_ptr()
    assert w_b.data_ptr() == packed_fp8.weight[128:].data_ptr()
    torch.testing.assert_close(packed_fp8.ws0, torch.ones(1, device="cuda", dtype=torch.float32))
    torch.testing.assert_close(packed_fp8.scales_rel[:128], pa.weight_scale.expand(128))
    torch.testing.assert_close(packed_fp8.scales_rel[128:], pb.weight_scale.expand(128))

    # Non-positive segment_rows must be rejected by both is_valid and kernel validation.
    neg_seg = (256, -128, 384)
    with pytest.raises(AssertionError, match="positive"):
        with validating(fp8_merged_gemm):
            fp8_merged_gemm(x, fp8_w, w_scales, in_scale, ws0, scales_rel, 384, neg_seg)
    with pytest.raises(ValueError, match="positive"):
        fp8_merged_gemm(x, fp8_w, w_scales, in_scale, ws0, scales_rel, 384, neg_seg)
    fp8_merged_gemm.is_valid(x, fp8_w, w_scales, in_scale, ws0, scales_rel, 384, seg)

    # merged_fp8 must reject explicit tactics that do not divide segment_rows.
    w64 = torch.randn((64, 512), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    ws2 = torch.tensor([0.2, 0.3], dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="does not fit"):
        merged_fp8(x, w64, ws2, in_scale, 16, (16, 48), (1, 4, 1, False, 1))
    ok_pair = merged_fp8(x, w64, ws2, in_scale, 16, (16, 48), (1, 2, 1, False, 1))
    assert ok_pair is not None and ok_pair[0].shape == (4, 16) and ok_pair[1].shape == (4, 48)
    ws0_2, srel_2 = make_merged_fp8_scales(ws2, (16, 48))
    ref_pair = fp8_merged_gemm.reference(x, w64, ws2, in_scale, ws0_2, srel_2, 16, (16, 48))
    assert_within_ulp(ok_pair[0], ref_pair[0], element_ulp=4.0, rms_ulp=2.0)
    assert_within_ulp(ok_pair[1], ref_pair[1], element_ulp=4.0, rms_ulp=2.0)

    # run_merged_fp8 must return None (not raise) for misaligned BF16 data pointers.
    x_mis = torch.randn((4 * 512 + 4,), device="cuda", dtype=torch.bfloat16)[4:].view(4, 512)
    assert x_mis.is_contiguous() and x_mis.data_ptr() % 16 != 0
    assert run_merged_fp8(x_mis, fp8_w, w_scales, in_scale, ws0, scales_rel, 384, seg) is None

    # supported() must reject non-positive N or K and accept valid shapes.
    assert nvfp4_supported(256, 512, 4) is True
    assert nvfp4_supported(256, 0, 4) is False
    assert nvfp4_supported(0, 512, 4) is False

    # SeparateCublasLtRunner.forward must quantize row-strided BF16 views without failing.
    x_strided = torch.randn((4, 520), device="cuda", dtype=torch.bfloat16)[:, :512]
    assert not x_strided.is_contiguous()
    _, sep_runner, _ = nvfp4_low_m_tuning()
    got_sep = sep_runner.forward([x_strided, w_q, w_sf, inv_scale, alpha])
    ref_sep = nvfp4_low_m_gemm.reference(x_strided, w_q, w_sf, inv_scale, alpha)
    assert_within_ulp(got_sep, ref_sep, element_ulp=4.0, rms_ulp=2.0)

    # Direct tuned_nvfp4_preq_low_m call rejects short x_sf before reaching AutoTuner.choose_one.
    xq_4k, xsf_4k = fp4_quantize(
        torch.randn((4, 4096), device="cuda", dtype=torch.bfloat16), inv_scale, 16
    )
    wq_4k, wsf_4k = _make_nvfp4_weight(256, 4096, seed=101)
    short_sf_4k = xsf_4k.reshape(-1)[:-1].contiguous()
    orig_choose_one = AutoTuner.choose_one
    choose_calls = 0

    def _spy_choose_one(self, *args, **kwargs):
        nonlocal choose_calls
        choose_calls += 1
        return orig_choose_one(self, *args, **kwargs)

    monkeypatch.setattr(AutoTuner, "choose_one", _spy_choose_one)
    assert tuned_nvfp4_preq_low_m(xq_4k, short_sf_4k, wq_4k, wsf_4k, alpha) is None
    assert choose_calls == 0
    _ = tuned_nvfp4_preq_low_m(xq_4k, xsf_4k, wq_4k, wsf_4k, alpha)
    assert choose_calls == 1
