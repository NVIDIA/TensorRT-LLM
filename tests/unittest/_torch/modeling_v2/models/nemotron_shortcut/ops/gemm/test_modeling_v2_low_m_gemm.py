# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for Fp8MergedGemm, Nvfp4LowMGemm, and Nvfp4PreqLowMGemm."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.fp8_merged_gemm import (
    fp8_merged_gemm,
    make_merged_fp8_scales,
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


def test_fp8_merged_gemm_preq_64_extreme_scales() -> None:
    """Keep FP32 cuBLAS intermediate exact for tiny first-segment and large paired scales."""
    rows, k = 64, 512
    seg = (256, 128, 128)
    split_out = 384
    n_tot = sum(seg)
    x = torch.ones((rows, k), device="cuda", dtype=torch.bfloat16)

    # Case 1: tiny segment-0 scale would flush to zero if cast to BF16 before per-segment scaling.
    w = torch.zeros((n_tot, k), device="cuda", dtype=torch.bfloat16)
    w[:, 0] = 1.0
    weight = w.to(torch.float8_e4m3fn).contiguous()
    x_fp8 = torch.zeros((rows, k), device="cuda", dtype=torch.float8_e4m3fn)
    x_fp8[:, 0] = 1.0
    in_scale = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    w_scales = torch.tensor([1e-30, 1.0, 2.0], device="cuda", dtype=torch.float32)
    ws0, scales_col = make_merged_fp8_scales(w_scales, seg)
    res = fp8_merged_gemm(
        x, weight, w_scales, in_scale, ws0, scales_col, split_out, seg, x_fp8=x_fp8
    )
    assert res is not None
    ref = fp8_merged_gemm.reference(
        x, weight, w_scales, in_scale, ws0, scales_col, split_out, seg, x_fp8=x_fp8
    )
    torch.testing.assert_close(res[0], ref[0], rtol=0, atol=0)
    torch.testing.assert_close(res[1], ref[1], rtol=0, atol=0)

    # Case 2: dot=0.25 with input_scale=2^64 and weight_scale=2^64 yields finite 2^126.
    x_fp8.zero_()
    x_fp8[:, 0] = 0.25
    in_scale_big = torch.tensor([float(2**64)], device="cuda", dtype=torch.float32)
    w_scales_big = torch.tensor(
        [float(2**64), float(2**64), float(2**64)], device="cuda", dtype=torch.float32
    )
    ws0_b, scales_b = make_merged_fp8_scales(w_scales_big, seg)
    res_b = fp8_merged_gemm(
        x, weight, w_scales_big, in_scale_big, ws0_b, scales_b, split_out, seg, x_fp8=x_fp8
    )
    assert res_b is not None
    ref_b = fp8_merged_gemm.reference(
        x, weight, w_scales_big, in_scale_big, ws0_b, scales_b, split_out, seg, x_fp8=x_fp8
    )
    assert torch.isfinite(res_b[0]).all() and torch.isfinite(res_b[1]).all()
    torch.testing.assert_close(res_b[0], ref_b[0], rtol=0, atol=0)
    torch.testing.assert_close(res_b[1], ref_b[1], rtol=0, atol=0)

    # Case 3: dot=1 + 2^-8 with segment scale 1.5 distinguishes FP32 intermediate (BF16 1.5078125)
    # from premature BF16 rounding (which would flush 1 + 2^-8 to 1.0 and yield 1.5).
    w_round = torch.zeros((n_tot, k), device="cuda", dtype=torch.bfloat16)
    w_round[:, 0] = 1.0
    w_round[:, 1] = 0.0625
    weight_round = w_round.to(torch.float8_e4m3fn).contiguous()
    x_fp8.zero_()
    x_fp8[:, 0] = 1.0
    x_fp8[:, 1] = 0.0625
    w_scales_round = torch.tensor([1.0, 1.5, 1.5], device="cuda", dtype=torch.float32)
    ws0_r, scales_r = make_merged_fp8_scales(w_scales_round, seg)
    res_r = fp8_merged_gemm(
        x, weight_round, w_scales_round, in_scale, ws0_r, scales_r, split_out, seg, x_fp8=x_fp8
    )
    assert res_r is not None
    ref_r = fp8_merged_gemm.reference(
        x, weight_round, w_scales_round, in_scale, ws0_r, scales_r, split_out, seg, x_fp8=x_fp8
    )
    expected_scaled = torch.tensor(1.5078125, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(res_r[0], ref_r[0], rtol=0, atol=0)
    torch.testing.assert_close(res_r[1], ref_r[1], rtol=0, atol=0)
    torch.testing.assert_close(res_r[1], expected_scaled.expand_as(res_r[1]), rtol=0, atol=0)

    # Case 4 (P-03): reciprocal huge/tiny scales with dot=256 (256 * 2^120 * 2^-120 == 256)
    # must stay finite in both orders across rows=64 and forced small-row cuBLAS widths (24, 40).
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.gemm import (
        fp8_merged as fp8_merged_kernel,
    )

    for test_rows, test_seg, test_split in ((64, seg, split_out), (4, (24, 40), 24)):
        n_t = sum(test_seg)
        w_big = torch.zeros((n_t, k), device="cuda", dtype=torch.bfloat16)
        w_big[:, :256] = 1.0
        w_big_fp8 = w_big.to(torch.float8_e4m3fn).contiguous()
        x_t = torch.zeros((test_rows, k), device="cuda", dtype=torch.bfloat16)
        x_t[:, :256] = 1.0
        x_t_fp8 = x_t.to(torch.float8_e4m3fn).contiguous()
        for s_in_val, s_w_val in (
            (float(2**120), float(2**-120)),
            (float(2**-120), float(2**120)),
        ):
            s_in_t = torch.tensor([s_in_val], device="cuda", dtype=torch.float32)
            s_w_t = torch.full((len(test_seg),), s_w_val, device="cuda", dtype=torch.float32)
            ws0_t, scol_t = make_merged_fp8_scales(s_w_t, test_seg)
            if test_rows == 4:
                res_t = fp8_merged_kernel._cublas_rescale_split(
                    x_t_fp8, w_big_fp8, s_in_t, ws0_t, scol_t, test_split, torch.bfloat16
                )
            else:
                res_t = fp8_merged_gemm(
                    x_t,
                    w_big_fp8,
                    s_w_t,
                    s_in_t,
                    ws0_t,
                    scol_t,
                    test_split,
                    test_seg,
                    x_fp8=x_t_fp8,
                )
            assert res_t is not None
            ref_t = fp8_merged_gemm.reference(
                x_t, w_big_fp8, s_w_t, s_in_t, ws0_t, scol_t, test_split, test_seg, x_fp8=x_t_fp8
            )
            expected_256 = torch.tensor(256.0, device="cuda", dtype=torch.bfloat16)
            for got_part, ref_part in zip(res_t, ref_t):
                assert torch.isfinite(got_part).all()
                torch.testing.assert_close(got_part, ref_part, rtol=0, atol=0)
                torch.testing.assert_close(
                    got_part, expected_256.expand_as(got_part), rtol=0, atol=0
                )

        # Also check dot=0.25 with two 2^64 scales -> exact 2^126 (where s_in*s_w=2^128 overflows FP32).
        w_q = torch.zeros((n_t, k), device="cuda", dtype=torch.bfloat16)
        w_q[:, 0] = 0.5
        w_q_fp8 = w_q.to(torch.float8_e4m3fn).contiguous()
        x_q = torch.zeros((test_rows, k), device="cuda", dtype=torch.bfloat16)
        x_q[:, 0] = 0.5
        x_q_fp8 = x_q.to(torch.float8_e4m3fn).contiguous()
        s_64 = torch.tensor([float(2**64)], device="cuda", dtype=torch.float32)
        sw_64 = torch.full((len(test_seg),), float(2**64), device="cuda", dtype=torch.float32)
        ws0_64, scol_64 = make_merged_fp8_scales(sw_64, test_seg)
        if test_rows == 4:
            res_q = fp8_merged_kernel._cublas_rescale_split(
                x_q_fp8, w_q_fp8, s_64, ws0_64, scol_64, test_split, torch.bfloat16
            )
        else:
            res_q = fp8_merged_gemm(
                x_q,
                w_q_fp8,
                sw_64,
                s_64,
                ws0_64,
                scol_64,
                test_split,
                test_seg,
                x_fp8=x_q_fp8,
            )
        assert res_q is not None
        ref_q = fp8_merged_gemm.reference(
            x_q, w_q_fp8, sw_64, s_64, ws0_64, scol_64, test_split, test_seg, x_fp8=x_q_fp8
        )
        expected_2p126 = torch.tensor(float(2**126), device="cuda", dtype=torch.bfloat16)
        for got_part, ref_part in zip(res_q, ref_q):
            assert torch.isfinite(got_part).all()
            torch.testing.assert_close(got_part, ref_part, rtol=0, atol=0)
            torch.testing.assert_close(got_part, expected_2p126.expand_as(got_part), rtol=0, atol=0)

    # Case 5: single-step FP64->BF16 rounding boundary (0x3f800001 * 0x7f7f7ffe < 0x7f7f8000).
    # Double rounding through FP32 overflows to +Inf; kernel and reference must return 0x7f7f.
    import struct

    s_lo = struct.unpack("<f", struct.pack("<I", 0x3F800001))[0]
    s_hi = struct.unpack("<f", struct.pack("<I", 0x7F7F7FFE))[0]
    w_one = torch.zeros((n_tot, k), device="cuda", dtype=torch.bfloat16)
    w_one[:, 0] = 1.0
    w_one_fp8 = w_one.to(torch.float8_e4m3fn).contiguous()
    x_one = torch.zeros((64, k), device="cuda", dtype=torch.bfloat16)
    x_one[:, 0] = 1.0
    x_one_fp8 = x_one.to(torch.float8_e4m3fn).contiguous()
    s_in_edge = torch.tensor([s_lo], device="cuda", dtype=torch.float32)
    s_w_edge = torch.full((len(seg),), s_hi, device="cuda", dtype=torch.float32)
    ws0_edge, scol_edge = make_merged_fp8_scales(s_w_edge, seg)
    res_edge = fp8_merged_gemm(
        x_one, w_one_fp8, s_w_edge, s_in_edge, ws0_edge, scol_edge, split_out, seg, x_fp8=x_one_fp8
    )
    assert res_edge is not None
    ref_edge = fp8_merged_gemm.reference(
        x_one, w_one_fp8, s_w_edge, s_in_edge, ws0_edge, scol_edge, split_out, seg, x_fp8=x_one_fp8
    )
    for got_part, ref_part in zip(res_edge, ref_edge):
        assert (got_part.view(torch.int16) == 0x7F7F).all()
        assert (ref_part.view(torch.int16) == 0x7F7F).all()

    # Case 6: 8-row unquantized low-M CuTe DSL path across forced split-K and unsplit-K tactics.
    # Partials (1 + 3/256) and (-3/256) sum to unit dot across K slices; single-step FP64->BF16
    # scaling must return exact 0x7f7f on segments 0/2 and 0x7eff on the distinct middle segment.
    from tensorrt_llm._torch.modules import low_m_mma_gemm as warp_mma

    s_mid = struct.unpack("<f", struct.pack("<I", 0x7EFF7FFE))[0]
    w_scales_m8 = torch.tensor([s_hi, s_mid, s_hi], device="cuda", dtype=torch.float32)
    ws0_m8, scol_m8 = make_merged_fp8_scales(w_scales_m8, seg)
    valid_tactics = [
        warp_mma._tactic3(t)
        for t in warp_mma.candidate_tactics(8, n_tot, k, True)
        if fp8_merged_kernel.fits(warp_mma._tactic3(t), seg)
    ]
    unsplit_tactic = next(t for t in valid_tactics if t[2] == 1)
    split_tactic = next(t for t in valid_tactics if t[2] > 1)
    for tactic in (unsplit_tactic, split_tactic):
        ksplit = tactic[2]
        slice_k = k // ksplit
        w_m8 = torch.zeros((n_tot, k), device="cuda", dtype=torch.bfloat16)
        w_m8[:, 0] = 1.0
        w_m8[:, 1] = 0.046875  # 3/64 -> partial 1 + 3/256 in slice 0
        w_m8[:, slice_k if ksplit > 1 else 2] = -0.046875  # -3/256 in slice 1 (or same CTA)
        w_m8_fp8 = w_m8.to(torch.float8_e4m3fn).contiguous()
        x_m8 = torch.zeros((8, k), device="cuda", dtype=torch.bfloat16)
        x_m8[:, 0] = 1.0
        x_m8[:, 1] = 0.25
        x_m8[:, slice_k if ksplit > 1 else 2] = 0.25

        res_m8 = fp8_merged_kernel.merged_fp8(
            x_m8, w_m8_fp8, w_scales_m8, s_in_edge, split_out, seg, tactic
        )
        assert res_m8 is not None
        ref_m8 = fp8_merged_gemm.reference(
            x_m8, w_m8_fp8, w_scales_m8, s_in_edge, ws0_m8, scol_m8, split_out, seg, x_fp8=None
        )
        assert (res_m8[0][:, : seg[0]].view(torch.int16) == 0x7F7F).all()
        assert (res_m8[0][:, seg[0] :].view(torch.int16) == 0x7EFF).all()
        assert (res_m8[1].view(torch.int16) == 0x7F7F).all()
        assert (res_m8[0].view(torch.int16) == ref_m8[0].view(torch.int16)).all()
        assert (res_m8[1].view(torch.int16) == ref_m8[1].view(torch.int16)).all()

    # Also exercise default dispatch through fp8_merged_gemm(..., x_fp8=None) on rows=8.
    res_m8_default = fp8_merged_gemm(
        x_m8, w_m8_fp8, w_scales_m8, s_in_edge, ws0_m8, scol_m8, split_out, seg, x_fp8=None
    )
    assert res_m8_default is not None
    assert (res_m8_default[0][:, : seg[0]].view(torch.int16) == 0x7F7F).all()
    assert (res_m8_default[0][:, seg[0] :].view(torch.int16) == 0x7EFF).all()
    assert (res_m8_default[1].view(torch.int16) == 0x7F7F).all()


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
