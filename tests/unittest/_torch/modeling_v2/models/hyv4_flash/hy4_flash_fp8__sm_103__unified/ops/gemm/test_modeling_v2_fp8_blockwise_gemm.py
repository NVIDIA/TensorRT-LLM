# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Hy4-Flash target-local `fp8_blockwise_gemm` OpWrapper.

Drives every cell in `Fp8BlockwiseGemm.CELLS` through `certifying(op)` against `op.reference`,
verifies CUDA-graph capture and 2-step replay (both default tactic and autotuned tactics
composed with `fp8_quantize_1x128`), checks end-to-end BF16 -> quantize -> blockwise GEMM
composition, checks wrong-variant negative controls, demonstrates unguarded silent wrong answers
before verifying each `is_valid` refusal, and checks the custom op's loud rejections.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.gemm.fp8_blockwise_gemm import (  # noqa: E501
    BLOCK,
    dequantize_128x128,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.gemm.fp8_blockwise_gemm import (  # noqa: E501
    fp8_blockwise_gemm as op,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.quantization.fp8_quantize_1x128 import (  # noqa: E501
    fp8_quantize_1x128,
)

__extra_import_path__ = ["../../../../.."]
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    ULP,
    assert_within_ulp,
    certifying,
    validating,
)

assert torch.cuda.is_available(), "fp8_blockwise_gemm requires a CUDA device"

DEV = "cuda"
BF16_ULP = ULP[torch.bfloat16]  # 2^-8 = 0.00390625


def _blocks(n: int) -> int:
    return (n + BLOCK - 1) // BLOCK


def _build(spec: dict, seed: int) -> tuple[torch.Tensor, ...]:
    """Block-FP8 operands at O(1) output scale, every value exact in its storage type.

    Activation codes ~ 2 N(0, 1) in e4m3 with K-block-major scales in [0.5, 1.5); weight codes
    ~ N(0, 1) in e4m3 with 128x128 scales in [0.5, 1.5) / sqrt(K), so outputs are O(1) at all K.
    """
    g = torch.Generator(device=DEV).manual_seed(seed)
    m, n, k = spec["m"], spec["n"], spec["k"]
    x = (2.0 * torch.randn(m, k, generator=g, device=DEV)).to(torch.float8_e4m3fn)
    x_scale = 0.5 + torch.rand(_blocks(k), m, generator=g, device=DEV)
    w = torch.randn(n, k, generator=g, device=DEV).to(torch.float8_e4m3fn)
    w_scale = (0.5 + torch.rand(_blocks(n), _blocks(k), generator=g, device=DEV)) / (k**0.5)
    return x, w, x_scale, w_scale


def _compare(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    """Gate output distribution and worst element against the IEEE FP32 reference.

    Kernel and reference read bit-identical e4m3 codes and fp32 scales; products of e4m3 codes
    are exact in fp32, and the two differ only in where scales are applied (per 128-wide K
    block in the kernel vs before summation in the reference) and in FP32 accumulation order --
    a few fp32 ULP of row scale, far below one bf16 ULP. What remains is single bf16 rounding
    landing on adjacent neighbours (<= 1-2 ULP typical; gate at 4 bf16 ULP element-wise,
    2 bf16 ULP relative RMS, cosine similarity >= 0.99999).

    Returns `(max_row_ulp, rel_rms_ulp, cos_sim)`.
    """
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
    """Capture one `op(...)` call over static buffers after side-stream warmup."""
    sx, sw, sxs, sws = x.clone(), w.clone(), x_scale.clone(), w_scale.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            op(sx, sw, sxs, sws)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(sx, sw, sxs, sws)
    return graph, (sx, sw, sxs, sws), out


# ── Certified cells ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:56] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture name
    certifying(op)
    spec = cell.spec
    m, n, k = spec["m"], spec["n"], spec["k"]
    seed = cell.seed_base() % 2**31
    x, w, x_scale, w_scale = _build(spec, seed=seed)

    out = op(x, w, x_scale, w_scale)
    assert out.shape == (m, n) and out.is_contiguous() and out.device == x.device

    ref = op.reference(x, w, x_scale, w_scale)
    max_ulp, rms_ulp, cos_sim = _compare(out, ref)
    print(
        f"  [{m}x{n}x{k}] {cell.why[:44]}: max_ulp={max_ulp:.3f}, "
        f"rms_ulp={rms_ulp:.3f}, cos={cos_sim:.7f}"
    )

    if not spec.get("capture"):
        return

    # CUDA-graph capture + two-step replay with distinct activations must match eager bitwise.
    graph, (sx, sw, sxs, sws), replayed = _capture_gemm(x, w, x_scale, w_scale)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(replayed.view(torch.uint16), out.view(torch.uint16)), (
        "captured step 1 replay differs bitwise from eager"
    )

    x2, _, x_scale2, _ = _build(spec, seed=seed + 1)
    assert not torch.equal(x2.view(torch.uint8), x.view(torch.uint8))
    sx.copy_(x2)
    sxs.copy_(x_scale2)
    graph.replay()
    torch.cuda.synchronize()
    step2 = replayed.clone()
    eager2 = op(x2, w, x_scale2, w_scale)
    assert torch.equal(step2.view(torch.uint16), eager2.view(torch.uint16)), (
        "captured step 2 replay differs bitwise from eager"
    )
    assert not torch.equal(step2.view(torch.uint16), out.view(torch.uint16)), (
        "captured step 2 replay repeated step 1 output"
    )
    _compare(step2, op.reference(x2, w, x_scale2, w_scale))


# ── End-to-end BF16 -> fp8_quantize_1x128 -> fp8_blockwise_gemm composition ───


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1, 4096, 3072),
        (6, 2048, 1024),
        (8, 2048, 1024),  # square input_scale (8, 8)
        (24, 4096, 3072),  # square input_scale (24, 24)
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
def test_block_fp8_linear_from_bf16_rows(m: int, n: int, k: int) -> None:
    """The composition a block-FP8 Linear runs: `fp8_quantize_1x128` straight into
    `fp8_blockwise_gemm`. Matches `op.reference` within the certified ULP band and matches
    exact BF16-activation x dequantized-weight FP32 matmul within e4m3 quantization noise."""
    g = torch.Generator(device=DEV).manual_seed(1000 + m * 31 + n + k)
    rows = torch.randn(m, k, generator=g, device=DEV).to(torch.bfloat16)
    x, x_scale = fp8_quantize_1x128(rows)
    _, w, _, w_scale = _build(dict(m=1, n=n, k=k), seed=2000 + m * 17 + n)

    with validating(op):
        out = op(x, w, x_scale, w_scale)
    _compare(out, op.reference(x, w, x_scale, w_scale))

    # Independent check against unquantized BF16 activations @ dequantized weight.
    with true_fp32_matmul():
        bf16_ref = (rows.float() @ dequantize_128x128(w, w_scale).t()).float()
    cos_bf16 = float(
        torch.nn.functional.cosine_similarity(
            out.float().reshape(1, -1), bf16_ref.reshape(1, -1), dim=1
        ).item()
    )
    assert cos_bf16 >= 0.998, f"BF16 end-to-end linear cosine {cos_bf16:.6f} < 0.998"


# ── Autotuned tactics under CUDA-graph capture ────────────────────────────────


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
def test_tuned_tactic_under_cuda_graph_capture(m: int, n: int, k: int) -> None:
    """Decode/dflash block-FP8 linear as the served engine runs it: `fp8_quantize_1x128` then
    `fp8_blockwise_gemm` at the autotuned SM_103 tactic, captured in a CUDA graph and replayed
    on two distinct activation batches."""
    g = torch.Generator(device=DEV).manual_seed(47 + m)
    rows = torch.randn(m, k, generator=g, device=DEV).to(torch.bfloat16)
    _, w, _, w_scale = _build(dict(m=1, n=n, k=k), seed=53 + m)

    tuner = AutoTuner.get()
    tuner.clear_cache()
    try:
        x0, x_scale0 = fp8_quantize_1x128(rows)
        with autotune(skip_dynamic_tuning_buckets=True):
            op(x0, w, x_scale0, w_scale)
        assert any(
            key[0] == "trtllm::cute_dsl_fp8_gemm_blackwell::gemm"
            for key in tuner.profiling_cache.cache
        ), "autotune warmup cached no cute_dsl_fp8_gemm_blackwell tactic"

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            wx, wxs = fp8_quantize_1x128(rows)
            op(wx, w, wxs, w_scale)
        torch.cuda.current_stream().wait_stream(side)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            qx, qxs = fp8_quantize_1x128(rows)
            out = op(qx, w, qxs, w_scale)

        prev_out = None
        for seed in (59, 61):
            fresh = torch.Generator(device=DEV).manual_seed(seed + m)
            rows.copy_(torch.randn(rows.shape, generator=fresh, device=DEV).to(torch.bfloat16))
            graph.replay()
            torch.cuda.synchronize()

            eager_x, eager_xs = fp8_quantize_1x128(rows)
            assert torch.equal(qx.view(torch.uint8), eager_x.view(torch.uint8))
            assert torch.equal(qxs.view(torch.int32), eager_xs.view(torch.int32))
            with validating(op):
                eager_out = op(eager_x, w, eager_xs, w_scale)
            assert torch.equal(out.view(torch.uint16), eager_out.view(torch.uint16)), (
                "autotuned captured replay differs bitwise from eager"
            )
            if prev_out is not None:
                assert not torch.equal(out.view(torch.uint16), prev_out.view(torch.uint16))
            prev_out = out.clone()
            _compare(out, op.reference(qx, w, qxs, w_scale))
    finally:
        tuner.clear_cache()


# ── Side-stream determinism & zero-operand handling ───────────────────────────


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [(6, 2048, 1024), (64, 4096, 3072), (384, 3072, 2048)],
    ids=["dflash6_qb", "decode64_gate", "dflash384_o"],
)
def test_side_stream_matches_default_stream_bitwise(m: int, n: int, k: int) -> None:
    """Execution on a non-default CUDA stream produces bitwise identical outputs."""
    x, w, x_scale, w_scale = _build(dict(m=m, n=n, k=k), seed=701 + m)
    default_out = op(x, w, x_scale, w_scale)
    alt = torch.cuda.Stream()
    alt.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(alt):
        alt_out = op(x, w, x_scale, w_scale)
    alt.synchronize()
    assert torch.equal(alt_out.view(torch.uint16), default_out.view(torch.uint16))


def test_all_zero_operands_produce_exact_zeros() -> None:
    """Zero activations or zero weights produce exact zeros matching `op.reference`."""
    x, w, x_scale, w_scale = _build(dict(m=64, n=2048, k=1024), seed=811)
    zeros_x = torch.zeros_like(x)
    out_zx = op(zeros_x, w, x_scale, w_scale)
    ref_zx = op.reference(zeros_x, w, x_scale, w_scale)
    assert torch.equal(out_zx, torch.zeros_like(out_zx))
    assert torch.equal(out_zx, ref_zx)

    zeros_w = torch.zeros_like(w)
    out_zw = op(x, zeros_w, x_scale, w_scale)
    ref_zw = op.reference(x, zeros_w, x_scale, w_scale)
    assert torch.equal(out_zw, torch.zeros_like(out_zw))
    assert torch.equal(out_zw, ref_zw)


# ── Negative controls for the comparison band ─────────────────────────────────


def test_wrong_variant_negative_controls() -> None:
    """Prove `_compare` rejects wrong scale conventions, layouts, and block indexing with wide
    margin (including the undetectable square `M == K/128` activation scale transpose)."""
    x, w, x_scale, w_scale = _build(dict(m=24, n=4096, k=3072), seed=907)
    out = op(x, w, x_scale, w_scale)

    # 1. Transposed activation scale at square M == K/128 == 24 (passes shape check!).
    assert x_scale.shape == (24, 24)
    wrong_sq_ref = op.reference(x, w, x_scale.t().contiguous(), w_scale)
    with pytest.raises(AssertionError):
        _compare(out, wrong_sq_ref)

    # 2. Swapped K blocks in weight_scale (rolls 128-wide K blocks by 1).
    wrong_k_ws = torch.roll(w_scale, shifts=1, dims=1).contiguous()
    with pytest.raises(AssertionError):
        _compare(out, op.reference(x, w, x_scale, wrong_k_ws))

    # 3. Swapped N blocks in weight_scale (rolls 128-wide N blocks by 1).
    wrong_n_ws = torch.roll(w_scale, shifts=1, dims=0).contiguous()
    with pytest.raises(AssertionError):
        _compare(out, op.reference(x, w, x_scale, wrong_n_ws))

    # 4. Inverted weight scales (weight_scale instead of weight_scale_inv).
    with pytest.raises(AssertionError):
        _compare(out, op.reference(x, w, x_scale, (1.0 / w_scale).contiguous()))

    # 5. Mis-scaled output (2% drift, well beyond 2 bf16 ULP RMS = 0.78%).
    with pytest.raises(AssertionError):
        _compare(out, (op.reference(x, w, x_scale, w_scale).float() * 1.02).to(torch.bfloat16))


# ── Guard tests: unguarded silent error demonstrated, then `is_valid` refuses ─


def test_guard_refuses_transposed_activation_scale() -> None:
    """Token-major `[M, K/128]` scale is accepted silently by the bare-pointer kernel and yields
    a wrong result; `is_valid` refuses it before launch."""
    x, w, x_scale, w_scale = _build(dict(m=8, n=2048, k=3072), seed=31)
    bad_scale = x_scale.t().contiguous()
    assert bad_scale.shape == (8, 24)

    unguarded = op(x, w, bad_scale, w_scale)
    ref = op.reference(x, w, x_scale, w_scale)
    with pytest.raises(AssertionError):
        _compare(unguarded, ref)

    with pytest.raises(AssertionError, match="K-block-major"):
        with validating(op):
            op(x, w, bad_scale, w_scale)


def test_guard_refuses_strided_scale_slice() -> None:
    """A row slice of activations needs `x_scale[:, a:b].contiguous()`; a strided slice runs
    silently and reads wrong scale rows."""
    x, w, x_scale, w_scale = _build(dict(m=16, n=2048, k=3072), seed=37)
    x_slice = x[4:12].contiguous()
    bad_scale = x_scale[:, 4:12]
    assert not bad_scale.is_contiguous()

    unguarded = op(x_slice, w, bad_scale, w_scale)
    ref = op.reference(x_slice, w, bad_scale.contiguous(), w_scale)
    with pytest.raises(AssertionError):
        _compare(unguarded, ref)

    with pytest.raises(AssertionError, match="input_scale must be contiguous"):
        with validating(op):
            op(x_slice, w, bad_scale, w_scale)


def test_guard_refuses_bf16_weight_scales() -> None:
    """Checkpoint `weight_scale_inv` is BF16 on disk; passing it without casting to FP32 causes
    the kernel to reinterpret BF16 bytes as FP32 silently."""
    x, w, x_scale, w_scale = _build(dict(m=8, n=2048, k=3072), seed=41)
    # Allocate a 2x-padded buffer so unguarded FP32 reads over a BF16 tensor stay in-bounds.
    padded = torch.zeros(w_scale.numel() * 2, dtype=torch.bfloat16, device=DEV)
    padded[: w_scale.numel()].copy_(w_scale.to(torch.bfloat16).reshape(-1))
    bf16_ws = padded[: w_scale.numel()].view(w_scale.shape)
    assert bf16_ws.is_contiguous() and bf16_ws.dtype == torch.bfloat16

    unguarded = op(x, w, x_scale, bf16_ws)
    ref = op.reference(x, w, x_scale, w_scale)
    with pytest.raises(AssertionError):
        _compare(unguarded, ref)

    with pytest.raises(AssertionError, match="both scales must be fp32"):
        with validating(op):
            op(x, w, x_scale, bf16_ws)


def test_guard_refuses_wrong_weight_scale_shape() -> None:
    """Transposed `weight_scale` (when N != K) has identical byte size, runs silently, and
    produces wrong output; `is_valid` refuses it."""
    x, w, x_scale, w_scale = _build(dict(m=8, n=2048, k=3072), seed=42)
    bad_ws = w_scale.t().contiguous()
    assert bad_ws.shape == (24, 16)

    unguarded = op(x, w, x_scale, bad_ws)
    ref = op.reference(x, w, x_scale, w_scale)
    with pytest.raises(AssertionError):
        _compare(unguarded, ref)

    with pytest.raises(AssertionError, match="weight_scale must be"):
        with validating(op):
            op(x, w, x_scale, bad_ws)


def test_guard_refuses_mismatched_k() -> None:
    """The kernel takes K from `weight.shape[1]`; passing a wider `input` silently reads the
    wrong row stride without raising."""
    x, w, x_scale, w_scale = _build(dict(m=8, n=2048, k=2048), seed=43)
    wide_x = torch.cat([x, x], dim=1).contiguous()
    assert wide_x.shape == (8, 4096)

    unguarded = op(wide_x, w, x_scale, w_scale)
    ref = op.reference(x, w, x_scale, w_scale)
    with pytest.raises(AssertionError):
        _compare(unguarded, ref)

    with pytest.raises(AssertionError, match="takes K from"):
        with validating(op):
            op(wide_x, w, x_scale, w_scale)


def test_guard_refuses_wrong_fp8_dtype() -> None:
    """`float8_e5m2` has the same 1-byte stride as `float8_e4m3fn`; the kernel reinterprets its
    bytes as e4m3 silently."""
    x, w, x_scale, w_scale = _build(dict(m=8, n=2048, k=3072), seed=44)
    bad_x = x.float().to(torch.float8_e5m2)

    unguarded = op(bad_x, w, x_scale, w_scale)
    ref = op.reference(x, w, x_scale, w_scale)
    with pytest.raises(AssertionError):
        _compare(unguarded, ref)

    with pytest.raises(AssertionError, match="float8_e4m3fn"):
        with validating(op):
            op(bad_x, w, x_scale, w_scale)


def test_guard_refuses_strided_input() -> None:
    """A column-sliced non-contiguous `input` is read densely as if contiguous, producing wrong
    results silently."""
    x, w, x_scale, w_scale = _build(dict(m=8, n=2048, k=2048), seed=45)
    wide = torch.cat([x, torch.zeros_like(x)], dim=1).contiguous()
    strided_x = wide[:, :2048]
    assert not strided_x.is_contiguous()

    unguarded = op(strided_x, w, x_scale, w_scale)
    ref = op.reference(x, w, x_scale, w_scale)
    with pytest.raises(AssertionError):
        _compare(unguarded, ref)

    with pytest.raises(AssertionError, match="input must be contiguous"):
        with validating(op):
            op(strided_x, w, x_scale, w_scale)


def test_guard_refuses_misaligned_pointer_and_wrong_rank() -> None:
    """Misaligned TMA base pointer (unsafe to invoke unguarded) and non-2D rank are refused."""
    x, w, x_scale, w_scale = _build(dict(m=8, n=2048, k=1024), seed=46)
    buf = torch.empty(x.numel() + 16, dtype=torch.uint8, device=DEV)
    misaligned = buf[1 : 1 + x.numel()].view(torch.float8_e4m3fn).view(x.shape)
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 != 0
    with pytest.raises(AssertionError, match="16-byte aligned"):
        with validating(op):
            op(misaligned, w, x_scale, w_scale)

    with pytest.raises(AssertionError, match="must be 2-D"):
        with validating(op):
            op(x.unsqueeze(0), w, x_scale, w_scale)


# ── Loud custom-op rejections (not duplicated in `is_valid`) ──────────────────


@pytest.mark.parametrize("bad_dtype", [torch.float16, torch.float32], ids=["fp16", "fp32"])
def test_loud_custom_op_rejections(bad_dtype: torch.dtype) -> None:
    """Unsupported `output_dtype` is rejected loudly by `cute_dsl_fp8_gemm_blackwell`."""
    x, w, x_scale, w_scale = _build(dict(m=8, n=2048, k=1024), seed=99)
    with pytest.raises(ValueError, match="bfloat16"):
        op(x, w, x_scale, w_scale, output_dtype=bad_dtype)
