# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Hy4-Flash target-local ``flashinfer_layernorm`` OpWrapper.

Drives every cell in ``FlashinferLayernorm.CELLS`` through ``certifying(op)`` against
``op.reference`` on SM_103, verifies single-kernel CuTe DSL dispatch, distribution and default
BF16 tolerance parity, wrong-variant negative controls, row independence, degenerate rows,
CUDA-graph capture/replay, ``is_valid`` FP8 hazard guards, and TVM-FFI loud rejections.
"""

from __future__ import annotations

import zlib

import flashinfer.norm as fi_norm
import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.norm.flashinfer_layernorm import (  # noqa: E501
    flashinfer_layernorm as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "flashinfer_layernorm requires a CUDA device"

DEV = "cuda"


def _build(spec: dict, seed: int):
    g = torch.Generator(device=DEV).manual_seed(seed)
    shape = spec["shape"]
    dtype = spec["dtype"]
    param_dtype = spec["param_dtype"]
    row_stride = spec.get("row_stride")
    if row_stride is None:
        buf = None
        x = torch.randn(shape, generator=g, device=DEV).to(dtype)
    else:
        rows, width = shape
        assert row_stride >= width
        buf = torch.randn((rows, row_stride), generator=g, device=DEV).to(dtype)
        x = buf[:, :width]
    weight = torch.randn(shape[-1], generator=g, device=DEV).to(param_dtype)
    bias = torch.randn(shape[-1], generator=g, device=DEV).to(param_dtype)
    return x, weight, bias, spec["eps"], buf


def _distribution_metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float, float]:
    """Return ``(rel_l2, cos_sim, p999_abs, max_abs)`` in FP32."""
    of, rf = out.float().reshape(-1), ref.float().reshape(-1)
    diff = (of - rf).abs()
    rel_l2 = (diff.norm() / rf.norm().clamp_min(1e-9)).item()
    cos = F.cosine_similarity(of, rf, dim=0).item()
    # torch.quantile has a 2^24-element limit; sample deterministically when larger.
    q_in = diff if diff.numel() <= 16_000_000 else diff[:: (diff.numel() // 16_000_000) + 1]
    p999 = torch.quantile(q_in, 0.999).item()
    max_abs = diff.max().item()
    return rel_l2, cos, p999, max_abs


# ── Certified cells ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:56] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture resolved by name
    certifying(op)
    seed = zlib.crc32(cell.why.encode()) % 2**31
    x, weight, bias, eps, buf = _build(cell.spec, seed=seed)
    width = x.shape[-1]
    tail_before = buf[:, width:].clone() if buf is not None else None
    x_before = x.clone()

    out = op(x, weight, bias, eps)
    ref = op.reference(x, weight, bias, eps)

    assert out.shape == x.shape and out.dtype == x.dtype
    assert out.device == x.device and out.is_contiguous()
    assert out.data_ptr() != x.data_ptr(), "op must allocate a new output tensor"
    assert torch.equal(x, x_before), "op must not mutate x"
    if tail_before is not None:
        assert torch.equal(buf[:, width:], tail_before), "columns outside x must not be touched"
        contig_out = op(x.contiguous(), weight, bias, eps)
        assert torch.equal(out, contig_out), "strided view must match contiguous call bitwise"

    torch.testing.assert_close(out, ref)
    rel_l2, cos, p999, max_abs = _distribution_metrics(out, ref)
    assert rel_l2 <= 5e-4, f"rel_l2={rel_l2:.3e} too large"
    assert cos >= 0.99999, f"cosine similarity={cos:.8f} too low"
    print(
        f"  [{x.shape[0]}x{width} {weight.dtype}] rel_l2={rel_l2:.2e} "
        f"cos={cos:.8f} p99.9={p999:.3e} max_abs={max_abs:.3e}"
    )


# ── JIT path verification ─────────────────────────────────────────────────────


def test_cute_dsl_single_kernel_dispatch() -> None:
    """SM_103 runs FlashInfer's CuTe DSL ``LayerNormKernel`` as one CUDA launch."""
    assert not fi_norm._use_cuda_norm(torch.device(DEV)), "expected CuTe DSL path on SM_103"
    g = torch.Generator(device=DEV).manual_seed(7)
    x = torch.randn(4096, 1152, generator=g, device=DEV).to(torch.bfloat16)
    w = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)
    b = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)
    # Warm up JIT cache outside profiler.
    _ = op(x, w, b, 1e-5)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        _ = op(x, w, b, 1e-5)
        torch.cuda.synchronize()
    kernels = [e for e in prof.key_averages() if e.device_time_total > 0]
    assert len(kernels) == 1 and kernels[0].count == 1, f"expected 1 kernel launch, got {kernels}"
    assert "LayerNormKernel" in kernels[0].key, f"unexpected kernel name: {kernels[0].key}"


# ── Negative controls ─────────────────────────────────────────────────────────


def test_wrong_norm_variants_are_rejected() -> None:
    """Confirm the comparison band separates LayerNorm from RMSNorm, missing bias/weight, and biased weight."""
    g = torch.Generator(device=DEV).manual_seed(101)
    # Non-zero mean input so RMSNorm and LayerNorm differ strongly.
    x = (torch.randn(256, 1152, generator=g, device=DEV) + 1.5).to(torch.bfloat16)
    w = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)
    b = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)
    out = op(x, w, b, 1e-5)

    # 1. RMSNorm (no mean subtraction)
    xf = x.float()
    rmsnorm_ref = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w.float() + b.float()).to(
        x.dtype
    )
    with pytest.raises(AssertionError):
        torch.testing.assert_close(out, rmsnorm_ref)

    # 2. Missing bias (zero bias)
    no_bias_ref = op.reference(x, w, torch.zeros_like(b), 1e-5)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(out, no_bias_ref)

    # 3. Missing weight (unit weight)
    no_weight_ref = op.reference(x, torch.ones_like(w), b, 1e-5)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(out, no_weight_ref)

    # 4. Gemma-style (1 + weight)
    gemma_ref = op.reference(x, (w.float() + 1.0).to(w.dtype), b, 1e-5)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(out, gemma_ref)


# ── Row independence, degenerate rows, and CUDA graphs ────────────────────────


def test_row_independence_and_degenerate_rows() -> None:
    """Smaller row counts match leading rows bitwise; all-zero and constant rows yield ``bias``."""
    g = torch.Generator(device=DEV).manual_seed(2026)
    eps = 1e-5
    w = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)
    b = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)

    big = torch.randn(4096, 1152, generator=g, device=DEV).to(torch.bfloat16)
    big_out = op(big, w, b, eps)
    for r in (1, 16, 256, 1024):
        assert torch.equal(op(big[:r], w, b, eps), big_out[:r])

    # All-zero rows -> (0 - 0) / sqrt(eps) * w + b = b
    zeros = torch.zeros(4, 1152, dtype=torch.bfloat16, device=DEV)
    z_out = op(zeros, w, b, eps)
    z_ref = op.reference(zeros, w, b, eps)
    assert not z_out.isnan().any()
    assert torch.equal(z_out, z_ref)

    # Constant non-zero rows -> (c - c) / sqrt(eps) * w + b = b
    consts = torch.full((4, 1152), 3.5, dtype=torch.bfloat16, device=DEV)
    c_out = op(consts, w, b, eps)
    c_ref = op.reference(consts, w, b, eps)
    assert not c_out.isnan().any()
    assert torch.equal(c_out, c_ref)


@pytest.mark.parametrize("rows", [1, 256, 4096], ids=["m1", "m256", "m4096"])
def test_cuda_graph_capture_and_replay(rows: int) -> None:
    """CUDA-graph capture and two-step replay on fresh inputs match eager bitwise."""
    g = torch.Generator(device=DEV).manual_seed(300 + rows)
    eps = 1e-5
    x = torch.randn(rows, 1152, generator=g, device=DEV).to(torch.bfloat16)
    w = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)
    b = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        op(x, w, b, eps)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        y_graph = op(x, w, b, eps)

    for step in range(2):
        fresh = torch.randn(rows, 1152, generator=g, device=DEV).to(torch.bfloat16)
        x.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize()
        y_eager = op(fresh, w, b, eps)
        assert torch.equal(y_graph, y_eager), f"CUDA-graph replay mismatch at step {step}"


# ── is_valid silent-hazard guards ─────────────────────────────────────────────


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_guard_refuses_fp8_input_before_kernel_answers(fp8_dtype: torch.dtype) -> None:
    """Demonstrate the unguarded FP8 silent return, then verify ``is_valid`` refuses it."""
    x = torch.randn(8, 1152, device=DEV).to(fp8_dtype)
    w = torch.randn(1152, dtype=torch.bfloat16, device=DEV)
    b = torch.randn(1152, dtype=torch.bfloat16, device=DEV)

    unguarded = fi_norm.layernorm(x, w, b, 1e-5)
    assert unguarded.dtype is fp8_dtype, "the FP8 silent-return hazard this guard covers is gone"

    with pytest.raises(AssertionError, match="dequantize"):
        with validating(op):
            op(x, w, b, 1e-5)


def test_guard_refuses_fp8_params_before_kernel_answers() -> None:
    """Demonstrate unguarded FP8 weight/bias silent return, then verify ``is_valid`` refuses it."""
    x = torch.randn(8, 1152, dtype=torch.bfloat16, device=DEV)
    w = torch.randn(1152, device=DEV).to(torch.float8_e4m3fn)
    b = torch.randn(1152, device=DEV).to(torch.float8_e4m3fn)

    unguarded = fi_norm.layernorm(x, w, b, 1e-5)
    assert unguarded.dtype is torch.bfloat16, "the FP8 parameter silent-return hazard is gone"

    with pytest.raises(AssertionError, match="fp8 weight/bias"):
        with validating(op):
            op(x, w, b, 1e-5)


# ── Loud precondition rejections (not duplicated in is_valid) ─────────────────


def test_loud_precondition_rejections() -> None:
    """Invalid rank, stride, alignment, param dtype/shape, device, and empty input raise loudly."""
    w = torch.randn(1152, dtype=torch.bfloat16, device=DEV)
    b = torch.randn(1152, dtype=torch.bfloat16, device=DEV)
    x = torch.randn(8, 1152, dtype=torch.bfloat16, device=DEV)

    # Rank != 2
    with pytest.raises(ValueError, match="ndim=2"):
        with validating(op):
            op(torch.randn(1152, dtype=torch.bfloat16, device=DEV), w, b, 1e-5)
    with pytest.raises(ValueError, match="ndim=2"):
        with validating(op):
            op(torch.randn(2, 8, 1152, dtype=torch.bfloat16, device=DEV), w, b, 1e-5)

    # Last dim non-contiguous
    with pytest.raises(ValueError, match="strides\\[1\\]"):
        with validating(op):
            op(torch.randn(8, 1152, 2, dtype=torch.bfloat16, device=DEV)[..., 0], w, b, 1e-5)

    # Row stride not divisible by 8
    with pytest.raises(ValueError, match="divisible by 8"):
        with validating(op):
            op(torch.randn(8, 1156, dtype=torch.bfloat16, device=DEV)[:, :1152], w, b, 1e-5)

    # Misaligned base pointer (4 bf16 elems = 8 bytes, not 16-byte aligned)
    with pytest.raises(ValueError, match="alignment=16"):
        with validating(op):
            op(torch.randn(8, 1280, dtype=torch.bfloat16, device=DEV)[:, 4 : 4 + 1152], w, b, 1e-5)

    # Mismatched weight and bias dtypes
    with pytest.raises(ValueError, match="expected dtype=bfloat16"):
        with validating(op):
            op(x, w, b.float(), 1e-5)

    # Wrong weight / bias length
    with pytest.raises(ValueError, match="expected to be 1152"):
        with validating(op):
            op(x, torch.randn(1024, dtype=torch.bfloat16, device=DEV), b, 1e-5)
    with pytest.raises(ValueError, match="expected to be 1152"):
        with validating(op):
            op(x, w, torch.randn(1024, dtype=torch.bfloat16, device=DEV), 1e-5)

    # 2-D or non-contiguous weight
    with pytest.raises(ValueError, match="ndim=1"):
        with validating(op):
            op(x, w.unsqueeze(0), b, 1e-5)
    with pytest.raises(ValueError, match="strides\\[0\\]"):
        with validating(op):
            op(x, torch.randn(1152, 2, dtype=torch.bfloat16, device=DEV)[:, 0], b, 1e-5)

    # CPU tensor
    with pytest.raises(ValueError, match="cuda"):
        with validating(op):
            op(x.cpu(), w.cpu(), b.cpu(), 1e-5)

    # Empty 0-row input fails at CUDA launch configuration
    with pytest.raises(Exception, match="CUDA_LAUNCH_INVALID_CONFIG|cudaErrorInvalidValue"):
        with validating(op):
            op(torch.empty(0, 1152, dtype=torch.bfloat16, device=DEV), w, b, 1e-5)
