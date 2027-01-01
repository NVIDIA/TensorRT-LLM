# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_107__default.ops import (
    Fp8Projection,
    make_merged_fp8_outputs,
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
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.rubin_fp8 import (
    rubin_fp8_gemm,
    rubin_fp8_picked_gemm,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="requires Blackwell SM100/SM103/SM107 GPU",
)


_rubin = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107, reason="Requires Rubin SM107"
)


@_rubin
@pytest.mark.parametrize("cell", rubin_fp8_gemm.CELLS, ids=lambda cell: cell.why)
def test_rubin_fp8_gemm_cells(cell, certifying) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    gen = torch.Generator(device="cuda").manual_seed(870 + rows)
    x = torch.randn((rows, 256), device="cuda", generator=gen).bfloat16()
    w = torch.randn((cell.spec["n"], 256), device="cuda", generator=gen).to(torch.float8_e4m3fn)
    scale = torch.tensor([0.125], device="cuda")
    args = x, w, scale, scale * 3
    packed = (-x / scale).to(w.dtype) if cell.spec["preq"] else None
    opts = dict(packed=packed, low_m=True, use_pdl=False, warmup_preq=packed is not None)
    certifying(rubin_fp8_gemm)
    actual = rubin_fp8_gemm(*args, **opts)
    expected = rubin_fp8_gemm.reference(*args, **opts)
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.008)


@_rubin
@pytest.mark.parametrize("cell", rubin_fp8_picked_gemm.CELLS, ids=lambda cell: cell.why)
def test_rubin_fp8_picked_gemm_cells(cell, certifying) -> None:  # noqa: F811
    gen = torch.Generator(device="cuda").manual_seed(940)
    x = torch.randn((8, 256), device="cuda", generator=gen).bfloat16()
    scale = torch.tensor([0.125], device="cuda")
    parts = [
        Fp8Projection(
            torch.randn((n, 256), device="cuda", generator=gen).to(torch.float8_e4m3fn),
            scale,
            scale * (i + 1),
        )
        for i, n in enumerate((128, 64, 64, 32, 32))
    ]
    merged, _ = make_merged_fp8_outputs(parts[:3], parts[3:])
    assert merged.state.ensure_picked_split_weights()
    picks = torch.tensor(cell.spec["picks"], dtype=torch.int64, device="cuda")
    packed = (-x / scale).to(torch.float8_e4m3fn) if cell.spec["preq"] else None
    certifying(rubin_fp8_picked_gemm)
    actual = merged.apply_picked_split(x, picks, quantized=packed)
    expected = rubin_fp8_picked_gemm.reference(
        x, picks, merged.state.packed, merged.state.split, packed
    )
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.008)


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


def test_sm107_fallback_guards_cta_cap_and_replicated_index_key_byte_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SM107 switch guards, M=17..32 CTA cap, and replicated INDEX_KEY byte parity."""
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut._nvfp4_weights import Projection
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.gemm import (
        nvfp4_low_m as nlm,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default import (
        modeling as nvfp4_modeling,
    )

    dev = torch.device("cuda")
    unit = torch.ones((1,), device=dev, dtype=torch.float32)

    # 1. SM107 guard: override declines before AutoTuner/FlashInfer and avoids duplicate SM107 probe.
    wq_256, wsf_256 = _make_nvfp4_weight(256, 512, seed=201)
    x_m1 = torch.randn((1, 512), device=dev, dtype=torch.bfloat16)
    xq_m1, xsf_m1 = fp4_quantize(x_m1, unit, 16)
    x_m64 = torch.randn((64, 512), device=dev, dtype=torch.bfloat16)
    xq_m64, xsf_m64 = fp4_quantize(x_m64, unit, 16)
    with monkeypatch.context() as mp:
        mp.setattr(nlm, "is_sm107", lambda *_a, **_kw: True)
        mp.setattr(nlm, "nvfp4_gemm_fast", lambda *_a, **_kw: pytest.fail("hit nvfp4_gemm_fast"))
        mp.setattr(AutoTuner, "choose_one", lambda *_a, **_kw: pytest.fail("hit AutoTuner"))
        for use_fi, pdl in ((False, False), (False, None), (True, False), (True, True)):
            assert (
                nlm.tuned_nvfp4_low_m(
                    x_m1, wq_256, wsf_256, unit, unit, use_fi_gemm=use_fi, enable_pdl=pdl
                )
                is None
            )
            assert (
                tuned_nvfp4_preq_low_m(
                    xq_m1, xsf_m1, wq_256, wsf_256, unit, use_fi_gemm=use_fi, enable_pdl=pdl
                )
                is None
            )
        mp.setattr(AutoTuner.get(), "is_tuning_mode", True)
        assert nlm.tuned_nvfp4_low_m(x_m64, wq_256, wsf_256, unit, unit, use_fi_gemm=False) is None
        assert (
            tuned_nvfp4_preq_low_m(xq_m64, xsf_m64, wq_256, wsf_256, unit, enable_pdl=False) is None
        )

        leaf_calls, orig_leaf = 0, nlm._nvfp4_local_leaf

        def _spy_leaf(*args, **kwargs):
            nonlocal leaf_calls
            leaf_calls += 1
            return orig_leaf(*args, **kwargs)

        mp.setattr(nlm, "_nvfp4_local_leaf", _spy_leaf)
        out = nlm._fallback_nvfp4_gemm(
            xq_m1,
            wq_256,
            xsf_m1,
            wsf_256,
            unit,
            torch.bfloat16,
            use_fi_gemm=False,
            enable_pdl=False,
        )
        assert leaf_calls == 1 and out.shape == (1, 256)

    with monkeypatch.context() as mp:
        sm107_probes, fi_probes = [0], [0]

        def _probe_sm107(*_a, **_kw):
            sm107_probes[0] += 1
            return False

        def _probe_fi(*_a, **_kw):
            fi_probes[0] += 1
            return False

        mp.setattr(nlm, "is_sm107", _probe_sm107)
        mp.setattr(nlm, "sm107_cute_dsl_fp4_enabled", _probe_fi)
        mp.setattr(AutoTuner, "choose_one", lambda _s, _o, runners, _c, _i: (runners[1], 0))
        assert nlm.tuned_nvfp4_low_m(x_m1, wq_256, wsf_256, unit, unit, enable_pdl=False) is None
        assert (
            tuned_nvfp4_preq_low_m(xq_m1, xsf_m1, wq_256, wsf_256, unit, enable_pdl=False) is None
        )
        assert sm107_probes[0] == 2 and fi_probes[0] == 0
        assert nlm.tuned_nvfp4_low_m(x_m1, wq_256, wsf_256, unit, unit) is None
        assert tuned_nvfp4_preq_low_m(xq_m1, xsf_m1, wq_256, wsf_256, unit) is None
        assert sm107_probes[0] == 2 and fi_probes[0] == 2

    # 2. Shared M=17..32 CTA cap across default_tactic, runner preparation, and cache-miss dispatch.
    with monkeypatch.context() as mp:
        mp.setattr(nlm, "_num_sms", lambda: 152)
        assert [nlm._dual_stream_max_ctas(m) for m in (16, 24, 32, 48)] == [0, 114, 114, 0]
        assert nlm.default_tactic(5632, 1792, 24)[1] == 4
        capped = nlm.default_tactic(5632, 1792, 24, max_ctas=114)
        assert capped[1] == 2 and (5632 // nlm.TILE_M) * capped[1] == 88 <= 114
        assert nlm.default_tactic(16384, 1792, 24, max_ctas=114)[1] == 1

        wq_sd, wsf_sd = _make_nvfp4_weight(5632, 1792, seed=202)
        x_24 = torch.randn((24, 1792), device=dev, dtype=torch.bfloat16)
        xq_24, xsf_24 = fp4_quantize(x_24, unit, 16)
        seen: list[tuple[int, int, int]] = []
        sentinel = torch.empty((24, 5632), device=dev, dtype=torch.bfloat16)

        def _rec(*_a, tactic=None, **_kw):
            seen.append(tuple(tactic))
            return sentinel

        mp.setattr(nlm, "nvfp4_low_m", _rec)
        mp.setattr(nlm, "nvfp4_preq_low_m", _rec)
        mp.setattr(nlm, "sm107_cute_dsl_fp4_enabled", lambda *_a, **_kw: False)
        mp.setattr(nlm, "is_sm107", lambda *_a, **_kw: False)
        mp.setattr(AutoTuner, "choose_one", lambda _s, _o, runners, _c, _i: (runners[0], -1))

        nlm._tuning()[0].forward([x_24, wq_sd, wsf_sd, unit, unit], tactic=-1)
        nlm._preq_tuning()[0].forward([xq_24, xsf_24, wq_sd, wsf_sd, unit], tactic=-1)
        assert nlm.tuned_nvfp4_low_m(x_24, wq_sd, wsf_sd, unit, unit) is sentinel
        assert tuned_nvfp4_preq_low_m(xq_24, xsf_24, wq_sd, wsf_sd, unit) is sentinel
        assert seen == [capped] * 4

    # 3. Fixed-CUTLASS NVFP4 replicas: immune to divergent all-hit caches (eager + graph) and
    #    stream-isolated across concurrent unjoined attention/MoE streams.
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.gemm import (
        fp8_merged as fm,
    )
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_10x__default import (
        ops as nvfp4_ops,
    )

    x_k = torch.zeros((32, 512), device=dev, dtype=torch.bfloat16)
    w_bf16 = torch.zeros((128, 512), device=dev, dtype=torch.bfloat16)
    x_k[:, 0], x_k[:, 1:9], x_k[:, 256], x_k[:, 257:265] = 48.0, 32.0, 48.0, 32.0
    w_bf16[:, 0], w_bf16[:, 1:9], w_bf16[:, 256], w_bf16[:, 257:265] = 24.0, 16.0, 24.0, -16.0
    x_k[:, 448], x_k[:, 449] = 6.0 * (2.0**-6), 0.5 * (2.0**-6)
    w_bf16[:, 448], w_bf16[:, 449] = 6.0 * (2.0**-6), 0.5 * (2.0**-6)
    w_idx_q, w_idx_sf = fp4_quantize(w_bf16, unit, 16)
    for col in (0, 128, 224):
        w_idx_q[:, col] &= 0xF0
    xk_q, xk_sf = fp4_quantize(x_k, unit, 16)

    for fn, args in (
        (nlm.nvfp4_low_m, (x_k, w_idx_q, w_idx_sf, unit, unit)),
        (nlm.nvfp4_preq_low_m, (xk_q, xk_sf, w_idx_q, w_idx_sf, unit)),
    ):
        b1 = int(fn(*args, tactic=(32, 1, 2))[0, 0].view(torch.uint16).item())
        b2 = int(fn(*args, tactic=(32, 2, 1))[0, 0].view(torch.uint16).item())
        assert b1 == 0x3880 and b2 != b1

    def _build_replicated_nvfp4(
        name: str, source: str, w_q: torch.Tensor, w_sf: torch.Tensor, logical_n: int
    ):
        k_dim = w_q.shape[1] * 2
        spec = Projection(f"{name}_0", source, "NVFP4", (logical_n, k_dim), [(None, None)])
        dec = nvfp4_modeling.Nvfp4Decoder.__new__(nvfp4_modeling.Nvfp4Decoder)
        torch.nn.Module.__init__(dec)
        dec.tp_size, dec.heads_kv_global = 4, 1
        dec.batch_invariant, dec.nvfp4_low_m, dec.enable_pdl = False, True, False
        dec.logical_shapes, dec.projections = {name: (logical_n, k_dim)}, {name: [spec]}
        dec.w = {
            f"{name}_0": torch.nn.Parameter(w_q, requires_grad=False),
            f"{name}_0_weight_scale": torch.nn.Parameter(w_sf.reshape(-1), requires_grad=False),
            f"{name}_0_input_scale": torch.nn.Parameter(unit.clone(), requires_grad=False),
            f"{name}_0_weight_scale_2": torch.nn.Parameter(unit.clone(), requires_grad=False),
        }
        return dec._matrix_view(name).keywords["weight"]

    ik_ranks = [
        _build_replicated_nvfp4(
            "l0_idx",
            "model.language_model.layers.0.self_attn.indexer.k_proj.weight",
            w_idx_q,
            w_idx_sf,
            128,
        )
        for _ in range(4)
    ]
    assert all(not p.low_m and p.deterministic and p.fixed_cutlass for p in ik_ranks)
    nvfp4_gemm_ref = nvfp4_ops.nvfp4_gemm.reference
    with monkeypatch.context() as mp:
        mp.setattr(AutoTuner, "choose_one", lambda *_a, **_kw: pytest.fail("hit AutoTuner"))
        mp.setattr(nvfp4_ops, "nvfp4_gemm", lambda *_a, **_kw: pytest.fail("hit tunable catalog"))
        mp.setattr(nvfp4_ops, "nvfp4_fi_gemm", lambda *_a, **_kw: pytest.fail("hit FI GEMM"))
        for quant in (None, (xk_q, xk_sf)):
            eager = [
                p.apply(x_k, quantized=quant).contiguous().view(torch.uint16) for p in ik_ranks
            ]
            assert all(torch.equal(eager[0], eager[r]) for r in range(1, 4))
            assert torch.equal(eager[0], eager[2])
            graph_outs = []
            for p in (ik_ranks[0], ik_ranks[2]):
                p.apply(x_k, quantized=quant)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    y = p.apply(x_k, quantized=quant)
                g.replay()
                torch.cuda.synchronize()
                graph_outs.append(y.contiguous().view(torch.uint16).clone())
            assert torch.equal(graph_outs[0], graph_outs[1]) and torch.equal(
                graph_outs[0], eager[0]
            )

        # Preserve logical-N slice and relu2_clamp on fixed-CUTLASS replicas.
        from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import soft_clamped_relu2

        x_act = torch.zeros((8, 512), device=dev, dtype=torch.bfloat16)
        w_act = torch.zeros((128, 512), device=dev, dtype=torch.bfloat16)
        cols = torch.arange(128, device=dev)
        for bit in range(7):
            x_act[bit, 16 * bit] = 1.5
            w_act[:, 16 * bit] = torch.where(((cols >> bit) & 1).bool(), 1.5, -1.5).to(
                torch.bfloat16
            )
        x_act[7, 16 * 7] = 3.0
        w_act[:, 16 * 7] = 3.0
        wa_q, wa_sf = fp4_quantize(w_act, unit, 16)
        xa_q, xa_sf = fp4_quantize(x_act, unit, 16)
        raw_ref = nvfp4_gemm_ref(xa_q, wa_q, xa_sf, wa_sf, unit, torch.bfloat16)
        assert torch.equal(raw_ref, (x_act.float() @ w_act.float().T).to(torch.bfloat16))
        sliced = _build_replicated_nvfp4(
            "l0_fc1_latent",
            "model.language_model.layers.0.mlp.fc1_latent_proj.weight",
            wa_q,
            wa_sf,
            96,
        )
        y_clamp, _ = sliced.apply(x_act, relu2_clamp=4.0)
        expected_clamp = soft_clamped_relu2(raw_ref[:, :96], 4.0)
        assert y_clamp.shape == (8, 96)
        assert (raw_ref[:7, :96] < 0).any() and (raw_ref[:7, :96] > 0).any()
        assert float(raw_ref[7].min().item()) == 9.0 and float(y_clamp[7].max().item()) < 16.0
        torch.testing.assert_close(y_clamp, expected_clamp, rtol=1e-2, atol=6.25e-2)

        # Independent-stream dispatch and byte parity: replicated FC1 on moe_stream vs K on main_stream.
        wq_fc1, wsf_fc1 = _make_nvfp4_weight(512, 1024, seed=205)
        wq_k, wsf_k = _make_nvfp4_weight(512, 1024, seed=206)
        fc1_p = _build_replicated_nvfp4(
            "l0_fc1_latent",
            "model.language_model.layers.0.mlp.fc1_latent_proj.weight",
            wq_fc1,
            wsf_fc1,
            512,
        )
        k_p = _build_replicated_nvfp4(
            "l0_k", "model.language_model.layers.0.self_attn.k_proj.weight", wq_k, wsf_k, 512
        )
        x_128_a = torch.randn((128, 1024), device=dev, dtype=torch.bfloat16)
        x_128_b = torch.randn((128, 1024), device=dev, dtype=torch.bfloat16)
        ref_fc1 = fc1_p.apply(x_128_a).contiguous().view(torch.uint16).clone()
        ref_k = k_p.apply(x_128_b).contiguous().view(torch.uint16).clone()
        ready_ev = torch.cuda.current_stream(dev).record_event()
        main_s, moe_s = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
        moe_s.wait_event(ready_ev)
        main_s.wait_event(ready_ev)
        with torch.cuda.stream(moe_s):
            fc1_p.apply(x_128_a)
        with torch.cuda.stream(main_s):
            k_p.apply(x_128_b)
        real_fp4_gemm = torch.ops.trtllm.fp4_gemm
        dispatch_log: list[tuple[int, int]] = []

        def _record_fp4_gemm(packed, weight, *args, **kwargs):
            dispatch_log.append((weight.data_ptr(), torch.cuda.current_stream(dev).cuda_stream))
            return real_fp4_gemm(packed, weight, *args, **kwargs)

        fc1_outs, k_outs = [], []
        with monkeypatch.context() as rec_mp:
            rec_mp.setattr(torch.ops.trtllm, "fp4_gemm", _record_fp4_gemm)
            with torch.cuda.stream(moe_s):
                for _ in range(8):
                    fc1_outs.append(fc1_p.apply(x_128_a))
            with torch.cuda.stream(main_s):
                for _ in range(8):
                    k_outs.append(k_p.apply(x_128_b))
        moe_s.synchronize()
        main_s.synchronize()
        assert len(dispatch_log) == 16
        assert dispatch_log.count((fc1_p.weight.data_ptr(), moe_s.cuda_stream)) == 8
        assert dispatch_log.count((k_p.weight.data_ptr(), main_s.cuda_stream)) == 8
        for got_fc1, got_k in zip(fc1_outs, k_outs, strict=True):
            assert torch.equal(got_fc1.contiguous().view(torch.uint16), ref_fc1)
            assert torch.equal(got_k.contiguous().view(torch.uint16), ref_k)

    # 4. Equal-scale FP8 QKV+index counterexample (0x3980 vs 0x0000) & ordinary TP4 byte parity.
    seg = (256, 128, 128, 128, 128)
    x_fp8_in = torch.zeros((32, 512), device=dev, dtype=torch.bfloat16)
    w_fp8_f = torch.zeros((sum(seg), 512), device=dev, dtype=torch.float32)
    x_fp8_in[:, 0], x_fp8_in[:, 256], x_fp8_in[:, 448] = 128.0, 128.0, 2.0**-6
    w_fp8_f[640:, 0], w_fp8_f[640:, 256], w_fp8_f[640:, 448] = 128.0, -128.0, 2.0**-6
    w_fp8_all = w_fp8_f.to(torch.float8_e4m3fn)
    w_fp8_scales = torch.ones((len(seg),), device=dev, dtype=torch.float32)
    _, idx_t1 = fm.merged_fp8(x_fp8_in, w_fp8_all, w_fp8_scales, unit, 512, seg, (8, 2, 1, 0, 1))
    _, idx_t2 = fm.merged_fp8(x_fp8_in, w_fp8_all, w_fp8_scales, unit, 512, seg, (4, 2, 2, 0, 1))
    assert int(idx_t1[0, 128].view(torch.uint16).item()) == 0x3980
    assert int(idx_t2[0, 128].view(torch.uint16).item()) == 0x0000

    x_fp8_q, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x_fp8_in, unit)
    with monkeypatch.context() as mp:
        mp.setattr(nvfp4_ops, "fp8_merged_gemm", lambda *_a, **_kw: pytest.fail("hit fp8_merged"))
        for quant in (None, x_fp8_q):
            fp8_pages = []
            for _ in range(4):
                dec = nvfp4_modeling.Nvfp4Decoder.__new__(nvfp4_modeling.Nvfp4Decoder)
                torch.nn.Module.__init__(dec)
                dec.tp_size, dec.heads_kv_global, dec.merge_fp8_inputs = 4, 1, True
                qkv_parts = [
                    nvfp4_ops.Fp8Projection(w_fp8_all[:256], unit, unit),
                    nvfp4_ops.Fp8Projection(w_fp8_all[256:384], unit, unit),
                    nvfp4_ops.Fp8Projection(w_fp8_all[384:512], unit, unit),
                ]
                idx_parts = [
                    nvfp4_ops.Fp8Projection(w_fp8_all[512:640], unit, unit),
                    nvfp4_ops.Fp8Projection(w_fp8_all[640:], unit, unit),
                ]
                views = {
                    "qkv": nvfp4_modeling.bind_projection(qkv_parts),
                    "idx": nvfp4_modeling.bind_projection(idx_parts),
                }
                dec._merge_input_projections(views)
                assert not isinstance(views["idx"].keywords.get("weight"), nvfp4_ops.MergedOutput)
                ik_out = (
                    views["idx"]
                    .keywords["parts"][1]
                    .keywords["weight"]
                    .apply(x_fp8_in, quantized=quant)
                )
                fp8_pages.append(ik_out.contiguous().view(torch.uint16))
            assert all(torch.equal(fp8_pages[0], fp8_pages[r]) for r in range(1, 4))
            assert torch.equal(fp8_pages[0], fp8_pages[2])
