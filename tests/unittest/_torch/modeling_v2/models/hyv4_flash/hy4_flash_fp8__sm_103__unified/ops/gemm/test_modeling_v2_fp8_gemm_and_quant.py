# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification tests for Hy4-Flash target-local FP8 quantization and blockwise GEMM ops:
- ``ops/quantization/fp8_quantize_1x128``
- ``ops/gemm/fp8_blockwise_gemm``
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.gemm.fp8_blockwise_gemm import (  # noqa: E501
    BLOCK,
    dequantize_128x128,
    fp8_blockwise_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.quantization.fp8_quantize_1x128 import (  # noqa: E501
    AMAX_FLOOR,
    E4M3_MAX,
    SCALE_ULP_GATE,
    block_scales,
    fp8_quantize_1x128,
)

__extra_import_path__ = ["../../../../.."]
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    ULP,
    assert_within_ulp,
    certifying,
    validating,
)

assert torch.cuda.is_available(), "FP8 quantize/GEMM tests require a CUDA device"

DEV = "cuda"
BF16_ULP = ULP[torch.bfloat16]  # 2^-8 = 0.00390625

#: A code can only disagree with the exactly rounded reference when the quant scale
#: differs by up to CUDA's documented 2-ulp fast-math division bound around a rounding midpoint.
TIE_REL_GATE = 2.0 * 2.0**-23


def _blocks(n: int) -> int:
    return (n + BLOCK - 1) // BLOCK


# ---------------------------------------------------------------------------
# 1. fp8_quantize_1x128 helpers & tests
# ---------------------------------------------------------------------------


def _ordinal(codes: torch.Tensor) -> torch.Tensor:
    """Sign-magnitude ordinal of an e4m3 byte: adjacent codes differ by 1."""
    b = codes.view(torch.uint8).int()
    return torch.where(b >= 128, -(b & 0x7F), b & 0x7F)


def _compare_quant(
    out: tuple[torch.Tensor, torch.Tensor],
    ref: tuple[torch.Tensor, torch.Tensor],
) -> tuple[int, float]:
    """Scales within `SCALE_ULP_GATE` fp32 ulp; codes <= 1 e4m3 step off, >= 99.5% bit-exact."""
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


def _quant_input(rows: int, cols: int, seed: int, magnitude: float = 3.0) -> torch.Tensor:
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(rows, cols, device=DEV, generator=g) * magnitude).to(torch.bfloat16)


def _assert_misses_are_ties(x: torch.Tensor, data: torch.Tensor, ref_data: torch.Tensor) -> float:
    """Every code disagreement is a rounding tie within the 2-ulp scale band."""
    qs, _ = block_scales(x, False)
    prod = x.float() * qs.repeat_interleave(BLOCK, dim=1)[:, : x.shape[1]]
    diff = data.float() != ref_data.float()
    if not bool(diff.any()):
        return 0.0
    mid = ((data.float() + ref_data.float()) / 2).double()
    rel = ((prod.double()[diff] - mid[diff]).abs() / mid[diff].abs()).max().item()
    assert rel <= TIE_REL_GATE, f"a miss {rel:.3e} from its midpoint is not a tie"
    return rel


def _capture_quant(x: torch.Tensor, use_ue8m0: bool):
    """Capture one fp8_quantize_1x128 call over a static buffer after side-stream warmup."""
    static = x.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fp8_quantize_1x128(static, use_ue8m0)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fp8_quantize_1x128(static, use_ue8m0)
    return graph, static, out


def _same_quant(
    a: tuple[torch.Tensor, torch.Tensor], b: tuple[torch.Tensor, torch.Tensor]
) -> bool:
    """Codes and scales bitwise identical."""
    return torch.equal(a[0].view(torch.uint8), b[0].view(torch.uint8)) and torch.equal(
        a[1].view(torch.int32), b[1].view(torch.int32)
    )


def _check_dequant_roundtrip(x: torch.Tensor, data: torch.Tensor, scales: torch.Tensor) -> None:
    """Independent of `reference`: dequantizing `data * scales.t()` returns `x` within e4m3 ULP."""
    rows, cols = x.shape
    nb = _blocks(cols)
    scale_exp = scales.t().contiguous().repeat_interleave(BLOCK, dim=1)[:, :cols]
    deq = data.float() * scale_exp
    x_f = x.float()
    block_amax = x_f.view(rows, nb, BLOCK).abs().amax(dim=-1, keepdim=True)
    err = (deq - x_f).view(rows, nb, BLOCK).abs().amax(dim=-1, keepdim=True)
    assert torch.all(err <= block_amax * 2.0**-3 + 1e-6), (
        f"dequant error exceeded e4m3 bound: max ratio {(err / block_amax.clamp_min(1e-9)).max()}"
    )


@pytest.mark.parametrize(
    "cell", fp8_quantize_1x128.CELLS, ids=[c.why[:56] for c in fp8_quantize_1x128.CELLS]
)
def test_fp8_quantize_1x128_certified_cells(cell, certifying):  # noqa: F811
    certifying(fp8_quantize_1x128)
    spec = cell.spec
    rows, cols, use_ue8m0 = spec["rows"], spec["cols"], spec["use_ue8m0"]
    seed = zlib.crc32(cell.why.encode()) % 2**31
    x = _quant_input(rows, cols, seed=seed)

    data, scales = fp8_quantize_1x128(x, use_ue8m0)
    nb = _blocks(cols)
    assert data.shape == (rows, cols) and data.is_contiguous() and data.device == x.device
    assert scales.shape == (nb, rows) and scales.is_contiguous() and scales.device == x.device

    ref = fp8_quantize_1x128.reference(x, use_ue8m0)
    worst_ulp, exact = _compare_quant((data, scales), ref)
    rel = _assert_misses_are_ties(x, data, ref[0]) if not use_ue8m0 else 0.0
    _check_dequant_roundtrip(x, data, scales)
    print(
        f"  [{rows}x{cols}] {cell.why[:44]}: worst_ulp={worst_ulp}, "
        f"{100 * exact:.4f}% bit-exact, worst_tie={rel:.3e}"
    )

    if not spec.get("capture"):
        return

    graph, static, replayed = _capture_quant(x, use_ue8m0)
    graph.replay()
    torch.cuda.synchronize()
    assert _same_quant(replayed, (data, scales)), "captured replay differs from eager call"

    second = _quant_input(rows, cols, seed=seed + 1)
    assert not torch.equal(second, x)
    static.copy_(second)
    graph.replay()
    torch.cuda.synchronize()
    step2 = (replayed[0].clone(), replayed[1].clone())
    eager2 = fp8_quantize_1x128(second, use_ue8m0)
    assert _same_quant(step2, eager2), "second captured replay differs from its eager call"
    assert not _same_quant(step2, (data, scales)), "second replay repeated first step output"
    ref2 = fp8_quantize_1x128.reference(second, use_ue8m0)
    _compare_quant(step2, ref2)
    _assert_misses_are_ties(second, step2[0], ref2[0])


@pytest.mark.parametrize(
    ("rows", "cols"),
    [(6, 3072), (64, 3072), (256, 1536), (384, 1536)],
    ids=["dflash6_3072", "decode64_3072", "dep4_256_1536", "dflash384_1536"],
)
def test_fp8_quantize_1x128_side_stream_matches_default_stream_bitwise(
    rows: int, cols: int
) -> None:
    """Execution on a non-default CUDA stream produces bitwise identical outputs."""
    x = _quant_input(rows, cols, seed=101 + rows)
    default_out = fp8_quantize_1x128(x)
    alt = torch.cuda.Stream()
    alt.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(alt):
        alt_out = fp8_quantize_1x128(x)
    alt.synchronize()
    assert _same_quant(alt_out, default_out)


def test_fp8_quantize_1x128_wrong_quantization_recipes_are_rejected() -> None:
    """Prove `_compare_quant` rejects wrong scale conventions, layouts, and recipes with wide margin."""
    x = _quant_input(256, 1536, seed=42)
    out = fp8_quantize_1x128(x, False)
    ref_data, ref_scales = fp8_quantize_1x128.reference(x, False)

    ue8m0_ref = fp8_quantize_1x128.reference(x, True)
    with pytest.raises(AssertionError):
        _compare_quant(out, ue8m0_ref)

    with pytest.raises(AssertionError):
        _compare_quant(out, (ref_data, 1.0 / ref_scales))

    wrong_max_scales = ref_scales * (E4M3_MAX / 240.0)
    with pytest.raises(AssertionError):
        _compare_quant(out, (ref_data, wrong_max_scales))

    row_amax = x.abs().amax(dim=1, keepdim=True).float().clamp(min=AMAX_FLOOR)
    row_scales = (row_amax / E4M3_MAX).expand(256, 1536 // BLOCK).t().contiguous()
    with pytest.raises(AssertionError):
        _compare_quant(out, (ref_data, row_scales))

    x_sq = _quant_input(12, 1536, seed=99)
    sq_out = fp8_quantize_1x128(x_sq, False)
    sq_ref_data, sq_ref_scales = fp8_quantize_1x128.reference(x_sq, False)
    assert sq_ref_scales.shape == (12, 12)
    with pytest.raises(AssertionError):
        _compare_quant(sq_out, (sq_ref_data, sq_ref_scales.t().contiguous()))


def test_fp8_quantize_1x128_all_zero_blocks_use_amax_floor() -> None:
    """All-zero 1x128 blocks produce zero codes and `1 / (448 / AMAX_FLOOR)` scale."""
    x = _quant_input(8, 1536, seed=77)
    x[2, 128:256] = 0
    x[5, :] = 0
    data, scales = fp8_quantize_1x128(x, False)
    ref = fp8_quantize_1x128.reference(x, False)
    _compare_quant((data, scales), ref)
    assert torch.all(data[2, 128:256].float() == 0.0)
    assert torch.all(data[5, :].float() == 0.0)


def test_fp8_quantize_1x128_loud_precondition_rejections() -> None:
    """Invalid layout, dtype, rank, and K%16!=0 are rejected loudly by the C++ op."""
    strided = torch.randn(8, 3072, dtype=torch.bfloat16, device=DEV)[:, :1536]
    with pytest.raises((RuntimeError, NotImplementedError)):
        fp8_quantize_1x128(strided)

    fp16 = torch.randn(8, 1536, dtype=torch.float16, device=DEV)
    with pytest.raises((RuntimeError, NotImplementedError)):
        fp8_quantize_1x128(fp16)

    rank3 = torch.randn(2, 4, 1536, dtype=torch.bfloat16, device=DEV)
    with pytest.raises((RuntimeError, NotImplementedError)):
        fp8_quantize_1x128(rank3)

    bad_k = torch.randn(8, 1544, dtype=torch.bfloat16, device=DEV)
    with pytest.raises((RuntimeError, NotImplementedError)):
        fp8_quantize_1x128(bad_k)


# ---------------------------------------------------------------------------
# 2. fp8_blockwise_gemm helpers & tests
# ---------------------------------------------------------------------------


def _build_gemm(spec: dict, seed: int) -> tuple[torch.Tensor, ...]:
    """Block-FP8 operands at O(1) output scale, every value exact in its storage type."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    m, n, k = spec["m"], spec["n"], spec["k"]
    x = (2.0 * torch.randn(m, k, generator=g, device=DEV)).to(torch.float8_e4m3fn)
    x_scale = 0.5 + torch.rand(_blocks(k), m, generator=g, device=DEV)
    w = torch.randn(n, k, generator=g, device=DEV).to(torch.float8_e4m3fn)
    w_scale = (0.5 + torch.rand(_blocks(n), _blocks(k), generator=g, device=DEV)) / (k**0.5)
    return x, w, x_scale, w_scale


def _compare_gemm(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    """Gate output distribution and worst element against the IEEE FP32 reference."""
    assert out.dtype == ref.dtype == torch.bfloat16, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    assert torch.isfinite(out).all(), "non-finite values in kernel output"
    assert torch.isfinite(ref).all(), "non-finite values in reference output"

    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)

    out_f = out.float()
    ref_f = ref.float()
    row_scale = ref_f.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    max_row_ulp = float(((out_f - ref_f).abs() / row_scale).max().item() / BF16_ULP)
    ref_rms = ref_f.pow(2).mean().sqrt().clamp_min(1e-9)
    rel_rms_ulp = float(((out_f - ref_f).pow(2).mean().sqrt() / ref_rms).item() / BF16_ULP)
    cos_sim = float(
        torch.nn.functional.cosine_similarity(
            out_f.reshape(1, -1), ref_f.reshape(1, -1), dim=1
        ).item()
    )
    assert cos_sim >= 0.99999, f"cosine similarity {cos_sim:.7f} < 0.99999"
    return max_row_ulp, rel_rms_ulp, cos_sim


def _capture_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
):
    """Capture one `fp8_blockwise_gemm(...)` call over static buffers after side-stream warmup."""
    sx, sw, sxs, sws = x.clone(), w.clone(), x_scale.clone(), w_scale.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fp8_blockwise_gemm(sx, sw, sxs, sws)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fp8_blockwise_gemm(sx, sw, sxs, sws)
    return graph, (sx, sw, sxs, sws), out


@pytest.mark.parametrize(
    "cell", fp8_blockwise_gemm.CELLS, ids=[c.why[:56] for c in fp8_blockwise_gemm.CELLS]
)
def test_fp8_blockwise_gemm_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(fp8_blockwise_gemm)
    spec = cell.spec
    m, n, k = spec["m"], spec["n"], spec["k"]
    seed = cell.seed_base() % 2**31
    x, w, x_scale, w_scale = _build_gemm(spec, seed=seed)

    out = fp8_blockwise_gemm(x, w, x_scale, w_scale)
    assert out.shape == (m, n) and out.is_contiguous() and out.device == x.device

    ref = fp8_blockwise_gemm.reference(x, w, x_scale, w_scale)
    max_ulp, rms_ulp, cos_sim = _compare_gemm(out, ref)
    print(
        f"  [{m}x{n}x{k}] {cell.why[:44]}: max_ulp={max_ulp:.3f}, "
        f"rms_ulp={rms_ulp:.3f}, cos={cos_sim:.7f}"
    )

    if not spec.get("capture"):
        return

    graph, (sx, sw, sxs, sws), replayed = _capture_gemm(x, w, x_scale, w_scale)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(replayed.view(torch.uint16), out.view(torch.uint16)), (
        "captured step 1 replay differs bitwise from eager"
    )

    x2, _, x_scale2, _ = _build_gemm(spec, seed=seed + 1)
    assert not torch.equal(x2.view(torch.uint8), x.view(torch.uint8))
    sx.copy_(x2)
    sxs.copy_(x_scale2)
    graph.replay()
    torch.cuda.synchronize()
    step2 = replayed.clone()
    eager2 = fp8_blockwise_gemm(x2, w, x_scale2, w_scale)
    assert torch.equal(step2.view(torch.uint16), eager2.view(torch.uint16)), (
        "captured step 2 replay differs bitwise from eager"
    )
    assert not torch.equal(step2.view(torch.uint16), out.view(torch.uint16)), (
        "captured step 2 replay repeated step 1 output"
    )
    _compare_gemm(step2, fp8_blockwise_gemm.reference(x2, w, x_scale2, w_scale))


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1, 4096, 3072),
        (6, 2048, 1024),
        (8, 2048, 1024),
        (24, 4096, 3072),
        (64, 3072, 4096),
        (384, 4608, 3072),
    ],
    ids=[
        "decode1_gate_4096x3072",
        "dflash6_qb_2048x1024",
        "square8_qb_2048x1024",
        "square24_gate_4096x3072",
        "decode64_o_3072x4096",
        "dflash384_dfly_4608x3072",
    ],
)
def test_fp8_blockwise_gemm_block_fp8_linear_from_bf16_rows(m: int, n: int, k: int) -> None:
    """The composition a block-FP8 Linear runs: `fp8_quantize_1x128` straight into `fp8_blockwise_gemm`."""
    g = torch.Generator(device=DEV).manual_seed(1000 + m * 31 + n + k)
    rows = torch.randn(m, k, generator=g, device=DEV).to(torch.bfloat16)
    x, x_scale = fp8_quantize_1x128(rows)
    _, w, _, w_scale = _build_gemm(dict(m=1, n=n, k=k), seed=2000 + m * 17 + n)

    with validating(fp8_blockwise_gemm):
        out = fp8_blockwise_gemm(x, w, x_scale, w_scale)
    _compare_gemm(out, fp8_blockwise_gemm.reference(x, w, x_scale, w_scale))

    with true_fp32_matmul():
        bf16_ref = (rows.float() @ dequantize_128x128(w, w_scale).t()).float()
    cos_bf16 = float(
        torch.nn.functional.cosine_similarity(
            out.float().reshape(1, -1), bf16_ref.reshape(1, -1), dim=1
        ).item()
    )
    assert cos_bf16 >= 0.998, f"BF16 end-to-end linear cosine {cos_bf16:.6f} < 0.998"


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (6, 2048, 3072),
        (64, 4096, 3072),
        (384, 3072, 2048),
    ],
    ids=[
        "dflash6_gate_2048x3072",
        "decode64_gate_4096x3072",
        "dflash384_o_3072x2048",
    ],
)
def test_fp8_blockwise_gemm_tuned_tactic_under_cuda_graph_capture(m: int, n: int, k: int) -> None:
    """Decode/dflash block-FP8 linear as the served engine runs it: `fp8_quantize_1x128` then
    `fp8_blockwise_gemm` at the autotuned SM_103 tactic, captured in a CUDA graph."""
    g = torch.Generator(device=DEV).manual_seed(47 + m)
    rows = torch.randn(m, k, generator=g, device=DEV).to(torch.bfloat16)
    _, w, _, w_scale = _build_gemm(dict(m=1, n=n, k=k), seed=53 + m)

    tuner = AutoTuner.get()
    tuner.clear_cache()
    try:
        x0, x_scale0 = fp8_quantize_1x128(rows)
        with autotune(skip_dynamic_tuning_buckets=True):
            fp8_blockwise_gemm(x0, w, x_scale0, w_scale)
        assert any(
            key[0] == "trtllm::cute_dsl_fp8_gemm_blackwell::gemm"
            for key in tuner.profiling_cache.cache
        ), "autotune warmup cached no cute_dsl_fp8_gemm_blackwell tactic"

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            wx, wxs = fp8_quantize_1x128(rows)
            fp8_blockwise_gemm(wx, w, wxs, w_scale)
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            qx, qxs = fp8_quantize_1x128(rows)
            out = fp8_blockwise_gemm(qx, w, qxs, w_scale)

        prev_out = None
        for seed in (59, 61):
            fresh = torch.Generator(device=DEV).manual_seed(seed + m)
            rows.copy_(torch.randn(rows.shape, generator=fresh, device=DEV).to(torch.bfloat16))
            graph.replay()
            torch.cuda.synchronize()

            eager_x, eager_xs = fp8_quantize_1x128(rows)
            assert torch.equal(qx.view(torch.uint8), eager_x.view(torch.uint8))
            assert torch.equal(qxs.view(torch.int32), eager_xs.view(torch.int32))
            with validating(fp8_blockwise_gemm):
                eager_out = fp8_blockwise_gemm(eager_x, w, eager_xs, w_scale)
            assert torch.equal(out.view(torch.uint16), eager_out.view(torch.uint16)), (
                "autotuned captured replay differs bitwise from eager"
            )
            if prev_out is not None:
                assert not torch.equal(out.view(torch.uint16), prev_out.view(torch.uint16))
            prev_out = out.clone()
            _compare_gemm(out, fp8_blockwise_gemm.reference(qx, w, qxs, w_scale))
    finally:
        tuner.clear_cache()


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [(6, 2048, 1024), (64, 4096, 3072), (384, 3072, 2048)],
    ids=["dflash6_qb", "decode64_gate", "dflash384_o"],
)
def test_fp8_blockwise_gemm_side_stream_matches_default_stream_bitwise(
    m: int, n: int, k: int
) -> None:
    """Execution on a non-default CUDA stream produces bitwise identical outputs."""
    x, w, x_scale, w_scale = _build_gemm(dict(m=m, n=n, k=k), seed=701 + m)
    default_out = fp8_blockwise_gemm(x, w, x_scale, w_scale)
    alt = torch.cuda.Stream()
    alt.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(alt):
        alt_out = fp8_blockwise_gemm(x, w, x_scale, w_scale)
    alt.synchronize()
    assert torch.equal(alt_out.view(torch.uint16), default_out.view(torch.uint16))


def test_fp8_blockwise_gemm_all_zero_operands_produce_exact_zeros() -> None:
    """Zero activations or zero weights produce exact zeros matching `fp8_blockwise_gemm.reference`."""
    x, w, x_scale, w_scale = _build_gemm(dict(m=64, n=2048, k=1024), seed=811)
    zeros_x = torch.zeros_like(x)
    out_zx = fp8_blockwise_gemm(zeros_x, w, x_scale, w_scale)
    ref_zx = fp8_blockwise_gemm.reference(zeros_x, w, x_scale, w_scale)
    assert torch.equal(out_zx, torch.zeros_like(out_zx))
    assert torch.equal(out_zx, ref_zx)

    zeros_w = torch.zeros_like(w)
    out_zw = fp8_blockwise_gemm(x, zeros_w, x_scale, w_scale)
    ref_zw = fp8_blockwise_gemm.reference(x, zeros_w, x_scale, w_scale)
    assert torch.equal(out_zw, torch.zeros_like(out_zw))
    assert torch.equal(out_zw, ref_zw)


def test_fp8_blockwise_gemm_wrong_variant_negative_controls() -> None:
    """Prove `_compare_gemm` rejects wrong scale conventions, layouts, and block indexing with wide margin."""
    x, w, x_scale, w_scale = _build_gemm(dict(m=24, n=4096, k=3072), seed=907)
    out = fp8_blockwise_gemm(x, w, x_scale, w_scale)

    assert x_scale.shape == (24, 24)
    wrong_sq_ref = fp8_blockwise_gemm.reference(x, w, x_scale.t().contiguous(), w_scale)
    with pytest.raises(AssertionError):
        _compare_gemm(out, wrong_sq_ref)

    wrong_k_ws = torch.roll(w_scale, shifts=1, dims=1).contiguous()
    with pytest.raises(AssertionError):
        _compare_gemm(out, fp8_blockwise_gemm.reference(x, w, x_scale, wrong_k_ws))

    wrong_n_ws = torch.roll(w_scale, shifts=1, dims=0).contiguous()
    with pytest.raises(AssertionError):
        _compare_gemm(out, fp8_blockwise_gemm.reference(x, w, x_scale, wrong_n_ws))

    with pytest.raises(AssertionError):
        _compare_gemm(out, fp8_blockwise_gemm.reference(x, w, x_scale, (1.0 / w_scale).contiguous()))

    with pytest.raises(AssertionError):
        _compare_gemm(
            out,
            (fp8_blockwise_gemm.reference(x, w, x_scale, w_scale).float() * 1.02).to(
                torch.bfloat16
            ),
        )


def test_fp8_blockwise_gemm_guard_refuses_transposed_activation_scale() -> None:
    """Token-major `[M, K/128]` scale is accepted silently by the bare-pointer kernel and yields
    a wrong result; `is_valid` refuses it before launch."""
    x, w, x_scale, w_scale = _build_gemm(dict(m=8, n=2048, k=3072), seed=31)
    bad_scale = x_scale.t().contiguous()
    assert bad_scale.shape == (8, 24)

    unguarded = fp8_blockwise_gemm(x, w, bad_scale, w_scale)
    ref = fp8_blockwise_gemm.reference(x, w, x_scale, w_scale)
    with pytest.raises(AssertionError):
        _compare_gemm(unguarded, ref)

    with pytest.raises(AssertionError, match="K-block-major"):
        with validating(fp8_blockwise_gemm):
            fp8_blockwise_gemm(x, w, bad_scale, w_scale)


def test_fp8_blockwise_gemm_guard_refuses_strided_scale_slice() -> None:
    """A row slice of activations needs `x_scale[:, a:b].contiguous()`; a strided slice runs
    silently and reads wrong scale rows."""
    x, w, x_scale, w_scale = _build_gemm(dict(m=16, n=2048, k=3072), seed=37)
    x_slice = x[4:12].contiguous()
    bad_scale = x_scale[:, 4:12]
    assert not bad_scale.is_contiguous()

    unguarded = fp8_blockwise_gemm(x_slice, w, bad_scale, w_scale)
    ref = fp8_blockwise_gemm.reference(x_slice, w, bad_scale.contiguous(), w_scale)
    with pytest.raises(AssertionError):
        _compare_gemm(unguarded, ref)

    with pytest.raises(AssertionError, match="input_scale must be contiguous"):
        with validating(fp8_blockwise_gemm):
            fp8_blockwise_gemm(x_slice, w, bad_scale, w_scale)


def test_fp8_blockwise_gemm_guard_refuses_bf16_weight_scales() -> None:
    """Checkpoint `weight_scale_inv` is BF16 on disk; passing it without casting to FP32 causes
    the kernel to reinterpret BF16 bytes as FP32 silently."""
    x, w, x_scale, w_scale = _build_gemm(dict(m=8, n=2048, k=3072), seed=41)
    padded = torch.zeros(w_scale.numel() * 2, dtype=torch.bfloat16, device=DEV)
    padded[: w_scale.numel()].copy_(w_scale.to(torch.bfloat16).reshape(-1))
    bf16_ws = padded[: w_scale.numel()].view(w_scale.shape)
    assert bf16_ws.is_contiguous() and bf16_ws.dtype == torch.bfloat16

    unguarded = fp8_blockwise_gemm(x, w, x_scale, bf16_ws)
    ref = fp8_blockwise_gemm.reference(x, w, x_scale, w_scale)
    with pytest.raises(AssertionError):
        _compare_gemm(unguarded, ref)

    with pytest.raises(AssertionError, match="both scales must be fp32"):
        with validating(fp8_blockwise_gemm):
            fp8_blockwise_gemm(x, w, x_scale, bf16_ws)


def test_fp8_blockwise_gemm_guard_refuses_wrong_weight_scale_shape() -> None:
    """Transposed `weight_scale` (when N != K) has identical byte size, runs silently, and
    produces wrong output; `is_valid` refuses it."""
    x, w, x_scale, w_scale = _build_gemm(dict(m=8, n=2048, k=3072), seed=42)
    bad_ws = w_scale.t().contiguous()
    assert bad_ws.shape == (24, 16)

    unguarded = fp8_blockwise_gemm(x, w, x_scale, bad_ws)
    ref = fp8_blockwise_gemm.reference(x, w, x_scale, w_scale)
    with pytest.raises(AssertionError):
        _compare_gemm(unguarded, ref)

    with pytest.raises(AssertionError, match="weight_scale must be"):
        with validating(fp8_blockwise_gemm):
            fp8_blockwise_gemm(x, w, x_scale, bad_ws)


def test_fp8_blockwise_gemm_guard_refuses_mismatched_k() -> None:
    """The kernel takes K from `weight.shape[1]`; passing a wider `input` silently reads the
    wrong row stride without raising."""
    x, w, x_scale, w_scale = _build_gemm(dict(m=8, n=2048, k=2048), seed=43)
    wide_x = torch.cat([x, x], dim=1).contiguous()
    assert wide_x.shape == (8, 4096)

    unguarded = fp8_blockwise_gemm(wide_x, w, x_scale, w_scale)
    ref = fp8_blockwise_gemm.reference(x, w, x_scale, w_scale)
    with pytest.raises(AssertionError):
        _compare_gemm(unguarded, ref)

    with pytest.raises(AssertionError, match="takes K from"):
        with validating(fp8_blockwise_gemm):
            fp8_blockwise_gemm(wide_x, w, x_scale, w_scale)


def test_fp8_blockwise_gemm_guard_refuses_wrong_fp8_dtype() -> None:
    """`float8_e5m2` has the same 1-byte stride as `float8_e4m3fn`; the kernel reinterprets its
    bytes as e4m3 silently."""
    x, w, x_scale, w_scale = _build_gemm(dict(m=8, n=2048, k=3072), seed=44)
    bad_x = x.float().to(torch.float8_e5m2)

    unguarded = fp8_blockwise_gemm(bad_x, w, x_scale, w_scale)
    ref = fp8_blockwise_gemm.reference(x, w, x_scale, w_scale)
    with pytest.raises(AssertionError):
        _compare_gemm(unguarded, ref)

    with pytest.raises(AssertionError, match="float8_e4m3fn"):
        with validating(fp8_blockwise_gemm):
            fp8_blockwise_gemm(bad_x, w, x_scale, w_scale)


def test_fp8_blockwise_gemm_guard_refuses_strided_input() -> None:
    """A column-sliced non-contiguous `input` is read densely as if contiguous, producing wrong
    results silently."""
    x, w, x_scale, w_scale = _build_gemm(dict(m=8, n=2048, k=2048), seed=45)
    wide = torch.cat([x, torch.zeros_like(x)], dim=1).contiguous()
    strided_x = wide[:, :2048]
    assert not strided_x.is_contiguous()

    unguarded = fp8_blockwise_gemm(strided_x, w, x_scale, w_scale)
    ref = fp8_blockwise_gemm.reference(x, w, x_scale, w_scale)
    with pytest.raises(AssertionError):
        _compare_gemm(unguarded, ref)

    with pytest.raises(AssertionError, match="input must be contiguous"):
        with validating(fp8_blockwise_gemm):
            fp8_blockwise_gemm(strided_x, w, x_scale, w_scale)


def test_fp8_blockwise_gemm_guard_refuses_misaligned_pointer_and_wrong_rank() -> None:
    """Misaligned TMA base pointer (unsafe to invoke unguarded) and non-2D rank are refused."""
    x, w, x_scale, w_scale = _build_gemm(dict(m=8, n=2048, k=1024), seed=46)
    buf = torch.empty(x.numel() + 16, dtype=torch.uint8, device=DEV)
    misaligned = buf[1 : 1 + x.numel()].view(torch.float8_e4m3fn).view(x.shape)
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 != 0
    with pytest.raises(AssertionError, match="16-byte aligned"):
        with validating(fp8_blockwise_gemm):
            fp8_blockwise_gemm(misaligned, w, x_scale, w_scale)

    with pytest.raises(AssertionError, match="must be 2-D"):
        with validating(fp8_blockwise_gemm):
            fp8_blockwise_gemm(x.unsqueeze(0), w, x_scale, w_scale)


@pytest.mark.parametrize("bad_dtype", [torch.float16, torch.float32], ids=["fp16", "fp32"])
def test_fp8_blockwise_gemm_loud_custom_op_rejections(bad_dtype: torch.dtype) -> None:
    """Unsupported `output_dtype` is rejected loudly by `cute_dsl_fp8_gemm_blackwell`."""
    x, w, x_scale, w_scale = _build_gemm(dict(m=8, n=2048, k=1024), seed=99)
    with pytest.raises(ValueError, match="bfloat16"):
        fp8_blockwise_gemm(x, w, x_scale, w_scale, output_dtype=bad_dtype)
