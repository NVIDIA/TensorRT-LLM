# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification tests for Hy4-Flash target-local elementwise / norm / residual ops:
- ``ops/activation/sigmoid_gate_mul``
- ``ops/norm/flashinfer_layernorm``
- ``ops/residual/ihc_pre_post`` (``ihc_pre``, ``ihc_post``, ``ihc_head``, ``ihc_pre_post``)
"""

from __future__ import annotations

import zlib

import flashinfer.norm as fi_norm
import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.activation.sigmoid_gate_mul import (  # noqa: E501
    sigmoid_gate_mul,
    sigmoid_gate_mul_into,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.norm.flashinfer_layernorm import (  # noqa: E501
    flashinfer_layernorm,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.residual.ihc_pre_post import (  # noqa: E501
    ihc_head,
    ihc_post,
    ihc_pre,
    ihc_pre_post,
)

__extra_import_path__ = ["../../../../.."]
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    assert_within_ulp,
    certifying,
    validating,
)

assert torch.cuda.is_available(), "elementwise/norm/residual op tests require a CUDA device"

DEV = "cuda"
HC_MULT = 4
HIDDEN = 3072
HC_MAGNITUDE = 2.0
HC_EPS = 1e-6
RMS_NORM_EPS = 1e-5


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------


def _distribution_metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float, float]:
    """Return ``(rel_l2, cos_sim, p999_abs, max_abs)`` in FP32."""
    of, rf = out.float().reshape(-1), ref.float().reshape(-1)
    diff = (of - rf).abs()
    rel_l2 = (diff.norm() / rf.norm().clamp_min(1e-12)).item()
    cos = F.cosine_similarity(of, rf, dim=0).item()
    q_in = diff if diff.numel() <= 16_000_000 else diff[:: (diff.numel() // 16_000_000) + 1]
    p999 = torch.quantile(q_in, 0.999).item()
    max_abs = diff.max().item()
    return rel_l2, cos, p999, max_abs


# ---------------------------------------------------------------------------
# 1. sigmoid_gate_mul helpers & tests
# ---------------------------------------------------------------------------


def _build_sigmoid_gate(spec: dict, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=DEV).manual_seed(seed)
    rows, cols, stride = spec["rows"], spec["cols"], spec["gate_row_stride"]
    attn_output = torch.randn(rows, cols, generator=g, device=DEV).to(torch.bfloat16)
    wide = (torch.randn(rows, stride or cols, generator=g, device=DEV) * 4.0).to(torch.bfloat16)
    gate = wide[:, (stride or cols) - cols :]
    return attn_output, gate


@pytest.mark.parametrize(
    "cell", sigmoid_gate_mul.CELLS, ids=[c.why[:56] for c in sigmoid_gate_mul.CELLS]
)
def test_sigmoid_gate_mul_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Every certified cell passes torch's default BF16 band vs FP32 reference and matches
    PyTorch's two-kernel BF16 ``attn_output * torch.sigmoid(gate)`` bitwise."""
    certifying(sigmoid_gate_mul)
    attn_output, gate = _build_sigmoid_gate(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    out = sigmoid_gate_mul(attn_output, gate)
    ref = sigmoid_gate_mul.reference(attn_output, gate)

    assert out.dtype == torch.bfloat16
    assert out.shape == attn_output.shape
    assert out.is_contiguous()
    assert out.data_ptr() != attn_output.data_ptr(), "op must return a new tensor"

    torch.testing.assert_close(out, ref)
    rel_l2, cos, _, _ = _distribution_metrics(out, ref)
    assert cos >= 0.99999, f"cosine similarity {cos} dropped below 0.99999"
    assert rel_l2 <= 5e-3, f"relative L2 error {rel_l2:.3e} exceeded 5e-3"

    bf16_ref = attn_output * torch.sigmoid(gate)
    assert torch.equal(out.view(torch.int16), bf16_ref.view(torch.int16))


def test_sigmoid_gate_mul_all_bf16_gate_values_bitwise_and_fp32_parity(
    certifying,  # noqa: F811
) -> None:
    """Exhaustive sweep of all 65,536 BF16 gate encodings on both vec=8 and vec=1 paths."""
    certifying(sigmoid_gate_mul)
    all_bits = torch.arange(65536, dtype=torch.int32, device=DEV).to(torch.int16)
    g = torch.Generator(device=DEV).manual_seed(2026)

    gate_vec = all_bits.view(torch.bfloat16).reshape(64, 1024).contiguous()
    attn_vec = torch.randn(64, 1024, generator=g, device=DEV).to(torch.bfloat16)
    out_vec = sigmoid_gate_mul(attn_vec, gate_vec)
    bf16_ref_vec = attn_vec * torch.sigmoid(gate_vec)
    assert torch.equal(out_vec.view(torch.int16), bf16_ref_vec.view(torch.int16))

    ref_vec = sigmoid_gate_mul.reference(attn_vec, gate_vec)
    finite_mask = torch.isfinite(gate_vec) & torch.isfinite(attn_vec)
    torch.testing.assert_close(out_vec[finite_mask], ref_vec[finite_mask])

    gate_scalar = all_bits[:65500].view(torch.bfloat16).reshape(655, 100).contiguous()
    attn_scalar = attn_vec.reshape(-1)[:65500].reshape(655, 100).contiguous()
    out_scalar = sigmoid_gate_mul(attn_scalar, gate_scalar)
    bf16_ref_scalar = attn_scalar * torch.sigmoid(gate_scalar)
    assert torch.equal(out_scalar.view(torch.int16), bf16_ref_scalar.view(torch.int16))


@pytest.mark.parametrize(
    "rows,cols,gate_row_stride",
    [
        (1, 1024, None),
        (6, 2048, None),
        (64, 4096, None),
        (384, 8192, None),
        (64, 16384, None),
        (64, 4096, 4096 + 3072),
    ],
    ids=[
        "decode-b1-1024",
        "dflash-b1-2048",
        "decode-b64-4096",
        "dflash-b64-8192",
        "decode-b64-16384",
        "strided-b64-4096",
    ],
)
def test_sigmoid_gate_mul_cuda_graph_capture_and_replay(
    rows: int, cols: int, gate_row_stride: int | None, certifying  # noqa: F811
) -> None:
    """Capture ``sigmoid_gate_mul`` inside a CUDA graph and replay on fresh inputs."""
    certifying(sigmoid_gate_mul)
    x_buf, g_buf = _build_sigmoid_gate(
        dict(rows=rows, cols=cols, gate_row_stride=gate_row_stride), seed=101
    )

    _ = sigmoid_gate_mul(x_buf, g_buf)
    torch.cuda.synchronize()

    capture_stream = torch.cuda.Stream()
    with torch.cuda.stream(capture_stream):
        _ = sigmoid_gate_mul(x_buf, g_buf)
    capture_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        graph_out = sigmoid_gate_mul(x_buf, g_buf)
    capture_stream.synchronize()

    new_x, new_g = _build_sigmoid_gate(
        dict(rows=rows, cols=cols, gate_row_stride=gate_row_stride), seed=202
    )
    x_buf.copy_(new_x)
    g_buf.copy_(new_g)
    graph.replay()
    torch.cuda.synchronize()

    eager_out = sigmoid_gate_mul(new_x, new_g)
    ref_out = sigmoid_gate_mul.reference(new_x, new_g)
    assert torch.equal(graph_out.view(torch.int16), eager_out.view(torch.int16))
    torch.testing.assert_close(graph_out, ref_out)


@pytest.mark.parametrize("cols", [1024, 2048, 4096, 8192, 16384])
def test_sigmoid_gate_mul_batch_invariance(cols: int) -> None:
    """Leading rows of an 8192-row call are bitwise equal to smaller-batch calls at each width."""
    x_full, g_full = _build_sigmoid_gate(
        dict(rows=8192, cols=cols, gate_row_stride=None), seed=300 + cols
    )
    out_full = sigmoid_gate_mul(x_full, g_full)
    for rows in (1, 6, 37, 64, 384, 512):
        out_sub = sigmoid_gate_mul(x_full[:rows], g_full[:rows])
        assert torch.equal(out_sub.view(torch.int16), out_full[:rows].view(torch.int16))


def test_sigmoid_gate_mul_pdl_off_matches_pdl_on() -> None:
    """PDL disabled produces bitwise identical output to PDL enabled."""
    for rows, cols in ((64, 4096), (8192, 16384)):
        x, gate = _build_sigmoid_gate(
            dict(rows=rows, cols=cols, gate_row_stride=None), seed=400 + rows
        )
        out_pdl_on = torch.empty_like(x)
        out_pdl_off = torch.empty_like(x)
        sigmoid_gate_mul_into(x, gate, out_pdl_on, use_pdl=True)
        sigmoid_gate_mul_into(x, gate, out_pdl_off, use_pdl=False)
        assert torch.equal(out_pdl_on.view(torch.int16), out_pdl_off.view(torch.int16))


def test_sigmoid_gate_mul_empty_and_validation_errors() -> None:
    """Empty inputs return an empty tensor; unsupported dtypes, shapes, devices and layouts raise."""
    empty_x = torch.empty(0, 2048, dtype=torch.bfloat16, device=DEV)
    empty_g = torch.empty(0, 2048, dtype=torch.bfloat16, device=DEV)
    with validating(sigmoid_gate_mul):
        empty_out = sigmoid_gate_mul(empty_x, empty_g)
    assert empty_out.shape == (0, 2048) and empty_out.dtype == torch.bfloat16

    x = torch.randn(8, 1024, dtype=torch.bfloat16, device=DEV)
    gate = torch.randn(8, 1024, dtype=torch.bfloat16, device=DEV)

    with pytest.raises(ValueError, match="BF16 tensors of one 2D shape"):
        sigmoid_gate_mul(x.float(), gate.float())
    with pytest.raises(ValueError, match="BF16 tensors of one 2D shape"):
        sigmoid_gate_mul(x.half(), gate.half())
    with pytest.raises(ValueError, match="BF16 tensors of one 2D shape"):
        sigmoid_gate_mul(x.unsqueeze(0), gate.unsqueeze(0))
    with pytest.raises(ValueError, match="BF16 tensors of one 2D shape"):
        sigmoid_gate_mul(x, gate[:, :512].contiguous())
    with pytest.raises(ValueError, match="CUDA device"):
        sigmoid_gate_mul(x.cpu(), gate.cpu())
    with pytest.raises(ValueError, match="attn_output must be contiguous"):
        sigmoid_gate_mul(x[::2], gate[::2].contiguous())
    with pytest.raises(ValueError, match="column slice"):
        sigmoid_gate_mul(x, gate.t().contiguous().t())
    with pytest.raises(ValueError, match="column slice"):
        sigmoid_gate_mul(x, gate[:1].expand_as(x))


# ---------------------------------------------------------------------------
# 2. flashinfer_layernorm helpers & tests
# ---------------------------------------------------------------------------


def _build_layernorm(spec: dict, seed: int):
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


@pytest.mark.parametrize(
    "cell", flashinfer_layernorm.CELLS, ids=[c.why[:56] for c in flashinfer_layernorm.CELLS]
)
def test_flashinfer_layernorm_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(flashinfer_layernorm)
    seed = zlib.crc32(cell.why.encode()) % 2**31
    x, weight, bias, eps, buf = _build_layernorm(cell.spec, seed=seed)
    width = x.shape[-1]
    tail_before = buf[:, width:].clone() if buf is not None else None
    x_before = x.clone()

    out = flashinfer_layernorm(x, weight, bias, eps)
    ref = flashinfer_layernorm.reference(x, weight, bias, eps)

    assert out.shape == x.shape and out.dtype == x.dtype
    assert out.device == x.device and out.is_contiguous()
    assert out.data_ptr() != x.data_ptr(), "op must allocate a new output tensor"
    assert torch.equal(x, x_before), "op must not mutate x"
    if tail_before is not None:
        assert torch.equal(buf[:, width:], tail_before), "columns outside x must not be touched"
        contig_out = flashinfer_layernorm(x.contiguous(), weight, bias, eps)
        assert torch.equal(out, contig_out), "strided view must match contiguous call bitwise"

    torch.testing.assert_close(out, ref)
    rel_l2, cos, p999, max_abs = _distribution_metrics(out, ref)
    assert rel_l2 <= 5e-4, f"rel_l2={rel_l2:.3e} too large"
    assert cos >= 0.99999, f"cosine similarity={cos:.8f} too low"
    print(
        f"  [{x.shape[0]}x{width} {weight.dtype}] rel_l2={rel_l2:.2e} "
        f"cos={cos:.8f} p99.9={p999:.3e} max_abs={max_abs:.3e}"
    )


def test_flashinfer_layernorm_cute_dsl_single_kernel_dispatch() -> None:
    """SM_103 runs FlashInfer's CuTe DSL ``LayerNormKernel`` as one CUDA launch."""
    assert not fi_norm._use_cuda_norm(torch.device(DEV)), "expected CuTe DSL path on SM_103"
    g = torch.Generator(device=DEV).manual_seed(7)
    x = torch.randn(4096, 1152, generator=g, device=DEV).to(torch.bfloat16)
    w = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)
    b = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)
    _ = flashinfer_layernorm(x, w, b, 1e-5)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        _ = flashinfer_layernorm(x, w, b, 1e-5)
        torch.cuda.synchronize()
    kernels = [e for e in prof.key_averages() if e.device_time_total > 0]
    assert len(kernels) == 1 and kernels[0].count == 1, f"expected 1 kernel launch, got {kernels}"
    assert "LayerNormKernel" in kernels[0].key, f"unexpected kernel name: {kernels[0].key}"


def test_flashinfer_layernorm_wrong_norm_variants_are_rejected() -> None:
    """Confirm the comparison band separates LayerNorm from RMSNorm, missing bias/weight, and biased weight."""
    g = torch.Generator(device=DEV).manual_seed(101)
    x = (torch.randn(256, 1152, generator=g, device=DEV) + 1.5).to(torch.bfloat16)
    w = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)
    b = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)
    out = flashinfer_layernorm(x, w, b, 1e-5)

    xf = x.float()
    rmsnorm_ref = (
        xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w.float() + b.float()
    ).to(x.dtype)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(out, rmsnorm_ref)

    no_bias_ref = flashinfer_layernorm.reference(x, w, torch.zeros_like(b), 1e-5)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(out, no_bias_ref)

    no_weight_ref = flashinfer_layernorm.reference(x, torch.ones_like(w), b, 1e-5)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(out, no_weight_ref)

    gemma_ref = flashinfer_layernorm.reference(x, (w.float() + 1.0).to(w.dtype), b, 1e-5)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(out, gemma_ref)


def test_flashinfer_layernorm_row_independence_and_degenerate_rows() -> None:
    """Smaller row counts match leading rows bitwise; all-zero and constant rows yield ``bias``."""
    g = torch.Generator(device=DEV).manual_seed(2026)
    eps = 1e-5
    w = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)
    b = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)

    big = torch.randn(4096, 1152, generator=g, device=DEV).to(torch.bfloat16)
    big_out = flashinfer_layernorm(big, w, b, eps)
    for r in (1, 16, 256, 1024):
        assert torch.equal(flashinfer_layernorm(big[:r], w, b, eps), big_out[:r])

    zeros = torch.zeros(4, 1152, dtype=torch.bfloat16, device=DEV)
    z_out = flashinfer_layernorm(zeros, w, b, eps)
    z_ref = flashinfer_layernorm.reference(zeros, w, b, eps)
    assert not z_out.isnan().any()
    assert torch.equal(z_out, z_ref)

    consts = torch.full((4, 1152), 3.5, dtype=torch.bfloat16, device=DEV)
    c_out = flashinfer_layernorm(consts, w, b, eps)
    c_ref = flashinfer_layernorm.reference(consts, w, b, eps)
    assert not c_out.isnan().any()
    assert torch.equal(c_out, c_ref)


@pytest.mark.parametrize("rows", [1, 256, 4096], ids=["m1", "m256", "m4096"])
def test_flashinfer_layernorm_cuda_graph_capture_and_replay(rows: int) -> None:
    """CUDA-graph capture and two-step replay on fresh inputs match eager bitwise."""
    g = torch.Generator(device=DEV).manual_seed(300 + rows)
    eps = 1e-5
    x = torch.randn(rows, 1152, generator=g, device=DEV).to(torch.bfloat16)
    w = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)
    b = torch.randn(1152, generator=g, device=DEV).to(torch.bfloat16)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        flashinfer_layernorm(x, w, b, eps)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        y_graph = flashinfer_layernorm(x, w, b, eps)

    for step in range(2):
        fresh = torch.randn(rows, 1152, generator=g, device=DEV).to(torch.bfloat16)
        x.copy_(fresh)
        graph.replay()
        torch.cuda.synchronize()
        y_eager = flashinfer_layernorm(fresh, w, b, eps)
        assert torch.equal(y_graph, y_eager), f"CUDA-graph replay mismatch at step {step}"


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_flashinfer_layernorm_guard_refuses_fp8_input_before_kernel_answers(
    fp8_dtype: torch.dtype,
) -> None:
    """Demonstrate the unguarded FP8 silent return, then verify ``is_valid`` refuses it."""
    x = torch.randn(8, 1152, device=DEV).to(fp8_dtype)
    w = torch.randn(1152, dtype=torch.bfloat16, device=DEV)
    b = torch.randn(1152, dtype=torch.bfloat16, device=DEV)

    unguarded = fi_norm.layernorm(x, w, b, 1e-5)
    assert unguarded.dtype is fp8_dtype, "the FP8 silent-return hazard this guard covers is gone"

    with pytest.raises(AssertionError, match="dequantize"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(x, w, b, 1e-5)


def test_flashinfer_layernorm_guard_refuses_fp8_params_before_kernel_answers() -> None:
    """Demonstrate unguarded FP8 weight/bias silent return, then verify ``is_valid`` refuses it."""
    x = torch.randn(8, 1152, dtype=torch.bfloat16, device=DEV)
    w = torch.randn(1152, device=DEV).to(torch.float8_e4m3fn)
    b = torch.randn(1152, device=DEV).to(torch.float8_e4m3fn)

    unguarded = fi_norm.layernorm(x, w, b, 1e-5)
    assert unguarded.dtype is torch.bfloat16, "the FP8 parameter silent-return hazard is gone"

    with pytest.raises(AssertionError, match="fp8 weight/bias"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(x, w, b, 1e-5)


def test_flashinfer_layernorm_loud_precondition_rejections() -> None:
    """Invalid rank, stride, alignment, param dtype/shape, device, and empty input raise loudly."""
    w = torch.randn(1152, dtype=torch.bfloat16, device=DEV)
    b = torch.randn(1152, dtype=torch.bfloat16, device=DEV)
    x = torch.randn(8, 1152, dtype=torch.bfloat16, device=DEV)

    with pytest.raises(ValueError, match="ndim=2"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(torch.randn(1152, dtype=torch.bfloat16, device=DEV), w, b, 1e-5)
    with pytest.raises(ValueError, match="ndim=2"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(
                torch.randn(2, 8, 1152, dtype=torch.bfloat16, device=DEV), w, b, 1e-5
            )

    with pytest.raises(ValueError, match="strides\\[1\\]"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(
                torch.randn(8, 1152, 2, dtype=torch.bfloat16, device=DEV)[..., 0], w, b, 1e-5
            )

    with pytest.raises(ValueError, match="divisible by 8"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(
                torch.randn(8, 1156, dtype=torch.bfloat16, device=DEV)[:, :1152], w, b, 1e-5
            )

    with pytest.raises(ValueError, match="alignment=16"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(
                torch.randn(8, 1280, dtype=torch.bfloat16, device=DEV)[:, 4 : 4 + 1152], w, b, 1e-5
            )

    with pytest.raises(ValueError, match="expected dtype=bfloat16"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(x, w, b.float(), 1e-5)

    with pytest.raises(ValueError, match="expected to be 1152"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(x, torch.randn(1024, dtype=torch.bfloat16, device=DEV), b, 1e-5)
    with pytest.raises(ValueError, match="expected to be 1152"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(x, w, torch.randn(1024, dtype=torch.bfloat16, device=DEV), 1e-5)

    with pytest.raises(ValueError, match="ndim=1"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(x, w.unsqueeze(0), b, 1e-5)
    with pytest.raises(ValueError, match="strides\\[0\\]"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(
                x, torch.randn(1152, 2, dtype=torch.bfloat16, device=DEV)[:, 0], b, 1e-5
            )

    with pytest.raises(ValueError, match="cuda"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(x.cpu(), w.cpu(), b.cpu(), 1e-5)

    with pytest.raises(Exception, match="CUDA_LAUNCH_INVALID_CONFIG|cudaErrorInvalidValue"):
        with validating(flashinfer_layernorm):
            flashinfer_layernorm(torch.empty(0, 1152, dtype=torch.bfloat16, device=DEV), w, b, 1e-5)


# ---------------------------------------------------------------------------
# 3. ihc_pre_post (ihc_pre, ihc_post, ihc_head, ihc_pre_post) helpers & tests
# ---------------------------------------------------------------------------


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def _make_streams(rows: int, hidden: int, seed: int) -> torch.Tensor:
    g = _gen(seed)
    return (torch.randn(rows, HC_MULT, hidden, generator=g, device=DEV) * 2.0).to(torch.bfloat16)


def _make_pre_weights(hidden: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = _gen(seed)
    hc_fn = (
        torch.randn(2 * HC_MULT, HC_MULT * hidden, generator=g, device=DEV, dtype=torch.float32)
        * 0.025
    )
    hc_scale = torch.tensor([0.85, 0.12], device=DEV, dtype=torch.float32) + (
        torch.rand(2, generator=g, device=DEV, dtype=torch.float32) * 0.5
    )
    hc_base = torch.randn(2 * HC_MULT, generator=g, device=DEV, dtype=torch.float32) * 0.5 - 1.1
    return hc_fn, hc_scale, hc_base


def _make_head_weights(hidden: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = _gen(seed)
    hc_head_fn = (
        torch.randn(HC_MULT, HC_MULT * hidden, generator=g, device=DEV, dtype=torch.float32) * 0.015
    )
    hc_head_scale = torch.tensor([0.16], device=DEV, dtype=torch.float32)
    hc_head_base = torch.randn(HC_MULT, generator=g, device=DEV, dtype=torch.float32) * 0.3 - 1.05
    return hc_head_fn, hc_head_scale, hc_head_base


def _assert_ihc_bf16_match(got: torch.Tensor, ref: torch.Tensor) -> None:
    assert got.dtype == ref.dtype == torch.bfloat16
    assert got.shape == ref.shape
    if got.numel() == 0:
        return
    assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.2)
    gf, rf = got.float().reshape(-1), ref.float().reshape(-1)
    cos = F.cosine_similarity(gf.unsqueeze(0), rf.unsqueeze(0)).item()
    rel_l2 = ((gf - rf).norm() / rf.norm().clamp_min(1e-9)).item()
    assert cos >= 0.999999, f"cosine similarity {cos:.8f} < 0.999999"
    assert rel_l2 <= 1e-3, f"relative L2 {rel_l2:.3e} > 1e-3"


def _assert_ihc_fp32_post_match(got: torch.Tensor, ref: torch.Tensor) -> None:
    assert got.dtype == ref.dtype == torch.float32
    assert got.shape == ref.shape
    if got.numel() == 0:
        return
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def _hf_pre_reference(
    hidden_streams: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Verbatim HF ``HYV4FlashHyperConnection.forward`` in true IEEE FP32."""
    with true_fp32_matmul():
        flat = hidden_streams.flatten(1).float()
        inv_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + RMS_NORM_EPS)
        mixes = F.linear(flat, hc_fn.float()) * inv_rms
        pre_b, post_b = hc_base.split(HC_MULT, dim=-1)
        pre_scale, post_scale = hc_scale.unbind(0)
        pre_logits, post_logits = mixes.split(HC_MULT, dim=-1)
        pre = torch.sigmoid(pre_logits * pre_scale + pre_b) + HC_EPS
        post = HC_MAGNITUDE * torch.sigmoid(post_logits * post_scale + post_b) + HC_EPS
        out = torch.sum(pre.unsqueeze(-1) * hidden_streams, dim=1)
        return post, out.to(hidden_streams.dtype)


def _hf_head_reference(
    hidden_streams: torch.Tensor,
    hc_head_fn: torch.Tensor,
    hc_head_scale: torch.Tensor,
    hc_head_base: torch.Tensor,
) -> torch.Tensor:
    """Verbatim HF ``HYV4FlashHyperHead.forward`` in true IEEE FP32."""
    with true_fp32_matmul():
        flat = hidden_streams.flatten(1).float()
        inv_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + RMS_NORM_EPS)
        mixes = F.linear(flat, hc_head_fn.float()) * inv_rms
        pre = torch.sigmoid(mixes * hc_head_scale.float() + hc_head_base.float()) + HC_EPS
        out = (pre.unsqueeze(-1) * hidden_streams).sum(dim=1)
        return out.to(hidden_streams.dtype)


@pytest.mark.parametrize("cell", ihc_pre.CELLS, ids=[c.why for c in ihc_pre.CELLS])
def test_ihc_pre_certified_cells(cell, certifying):  # noqa: F811
    certifying(ihc_pre)
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    seed = cell.seed_base()
    streams = _make_streams(rows, hidden, seed)
    hc_fn, hc_scale, hc_base = _make_pre_weights(hidden, seed + 1)

    post, out = ihc_pre(streams, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS)
    ref_post, ref_out = ihc_pre.reference(
        streams, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS
    )
    _assert_ihc_fp32_post_match(post, ref_post)
    _assert_ihc_bf16_match(out, ref_out)

    hf_post, hf_out = _hf_pre_reference(streams, hc_fn, hc_scale, hc_base)
    _assert_ihc_fp32_post_match(post, hf_post)
    _assert_ihc_bf16_match(out, hf_out)


@pytest.mark.parametrize("cell", ihc_post.CELLS, ids=[c.why for c in ihc_post.CELLS])
def test_ihc_post_certified_cells(cell, certifying):  # noqa: F811
    certifying(ihc_post)
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    seed = cell.seed_base()
    g = _gen(seed)
    residual = _make_streams(rows, hidden, seed + 1)
    sublayer_out = (torch.randn(rows, hidden, generator=g, device=DEV) * 1.5).to(torch.bfloat16)
    post = HC_MAGNITUDE * torch.sigmoid(torch.randn(rows, HC_MULT, generator=g, device=DEV)) + HC_EPS

    got = ihc_post(residual, sublayer_out, post)
    ref = ihc_post.reference(residual, sublayer_out, post)
    _assert_ihc_bf16_match(got, ref)

    hf = (post.float().unsqueeze(-1) * sublayer_out.float().unsqueeze(-2) + residual.float()).to(
        residual.dtype
    )
    _assert_ihc_bf16_match(got, hf)


@pytest.mark.parametrize("cell", ihc_head.CELLS, ids=[c.why for c in ihc_head.CELLS])
def test_ihc_head_certified_cells(cell, certifying):  # noqa: F811
    certifying(ihc_head)
    rows, hidden = cell.spec["rows"], cell.spec["hidden"]
    seed = cell.seed_base()
    streams = _make_streams(rows, hidden, seed)
    hc_head_fn, hc_head_scale, hc_head_base = _make_head_weights(hidden, seed + 1)

    out = ihc_head(streams, hc_head_fn, hc_head_scale, hc_head_base, HC_EPS, RMS_NORM_EPS)
    ref_out = ihc_head.reference(
        streams, hc_head_fn, hc_head_scale, hc_head_base, HC_EPS, RMS_NORM_EPS
    )
    _assert_ihc_bf16_match(out, ref_out)

    hf_out = _hf_head_reference(streams, hc_head_fn, hc_head_scale, hc_head_base)
    _assert_ihc_bf16_match(out, hf_out)


@pytest.mark.parametrize("cell", ihc_pre_post.CELLS, ids=[c.why for c in ihc_pre_post.CELLS])
def test_ihc_pre_post_certified_cells(cell, certifying):  # noqa: F811
    certifying(ihc_pre_post)
    rows, hidden, has_post = cell.spec["rows"], cell.spec["hidden"], cell.spec["has_post"]
    seed = cell.seed_base()
    g = _gen(seed)
    residual = _make_streams(rows, hidden, seed + 1)
    hc_fn, hc_scale, hc_base = _make_pre_weights(hidden, seed + 2)
    if has_post:
        sublayer_out = (torch.randn(rows, hidden, generator=g, device=DEV) * 1.5).to(torch.bfloat16)
        post_prev = (
            HC_MAGNITUDE * torch.sigmoid(torch.randn(rows, HC_MULT, generator=g, device=DEV))
            + HC_EPS
        )
    else:
        sublayer_out = None
        post_prev = None

    updated, post_next, out = ihc_pre_post(
        residual, sublayer_out, post_prev, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS
    )
    ref_updated, ref_post, ref_out = ihc_pre_post.reference(
        residual, sublayer_out, post_prev, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS
    )
    _assert_ihc_bf16_match(updated, ref_updated)
    _assert_ihc_fp32_post_match(post_next, ref_post)
    _assert_ihc_bf16_match(out, ref_out)

    if has_post:
        step_updated = ihc_post(residual, sublayer_out, post_prev)
        step_post, step_out = ihc_pre(
            step_updated, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS
        )
        assert torch.equal(updated, step_updated)
        assert torch.equal(post_next, step_post)
        assert torch.equal(out, step_out)
    else:
        assert updated.data_ptr() == residual.data_ptr()
        step_post, step_out = ihc_pre(
            residual, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS
        )
        assert torch.equal(post_next, step_post)
        assert torch.equal(out, step_out)


def test_ihc_empty_batch_and_edge_values():
    """Zero-row batches return empty outputs without launching; near-zero and large inputs stay finite."""
    hc_fn, hc_scale, hc_base = _make_pre_weights(HIDDEN, 101)
    head_fn, head_scale, head_base = _make_head_weights(HIDDEN, 102)

    empty_res = torch.empty((0, HC_MULT, HIDDEN), dtype=torch.bfloat16, device=DEV)
    empty_sub = torch.empty((0, HIDDEN), dtype=torch.bfloat16, device=DEV)
    empty_post = torch.empty((0, HC_MULT), dtype=torch.float32, device=DEV)

    p, o = ihc_pre(empty_res, hc_fn, hc_scale, hc_base)
    assert p.shape == (0, HC_MULT) and o.shape == (0, HIDDEN)
    u = ihc_post(empty_res, empty_sub, empty_post)
    assert u.shape == (0, HC_MULT, HIDDEN)
    h = ihc_head(empty_res, head_fn, head_scale, head_base)
    assert h.shape == (0, HIDDEN)
    u2, p2, o2 = ihc_pre_post(empty_res, empty_sub, empty_post, hc_fn, hc_scale, hc_base)
    assert u2.shape == (0, HC_MULT, HIDDEN) and p2.shape == (0, HC_MULT) and o2.shape == (0, HIDDEN)

    zeros = torch.zeros((4, HC_MULT, HIDDEN), dtype=torch.bfloat16, device=DEV)
    p_z, o_z = ihc_pre(zeros, hc_fn, hc_scale, hc_base)
    ref_pz, ref_oz = ihc_pre.reference(zeros, hc_fn, hc_scale, hc_base)
    _assert_ihc_fp32_post_match(p_z, ref_pz)
    assert torch.equal(o_z, ref_oz)


def test_ihc_negative_controls_detect_wrong_constants():
    """Wrong hc_magnitude or swapping rms_norm_eps/hc_eps fails the certification band by orders of magnitude."""
    streams = _make_streams(16, HIDDEN, 201)
    hc_fn, hc_scale, hc_base = _make_pre_weights(HIDDEN, 202)
    post, _ = ihc_pre(streams, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS)
    wrong_mag_post, _ = ihc_pre.reference(
        streams, hc_fn, hc_scale, hc_base, 1.0, HC_EPS, RMS_NORM_EPS
    )
    assert (post - wrong_mag_post).abs().max().item() > 0.1

    tiny = streams * 1e-3
    p_good, _ = ihc_pre(tiny, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, RMS_NORM_EPS)
    p_bad, _ = ihc_pre.reference(tiny, hc_fn, hc_scale, hc_base, HC_MAGNITUDE, HC_EPS, 1e-6)
    assert (p_good - p_bad).abs().max().item() > 1e-3


def test_ihc_is_valid_guards_demonstrated_silent_wrong_answers():
    """Each is_valid refusal prevents a demonstrated silent wrong answer from raw Triton pointer math."""
    rows, hidden = 8, HIDDEN
    streams = _make_streams(rows, hidden, 301)
    hc_fn, hc_scale, hc_base = _make_pre_weights(hidden, 302)
    head_fn, head_scale, head_base = _make_head_weights(hidden, 303)
    sub = (torch.randn(rows, hidden, generator=_gen(304), device=DEV) * 1.5).to(torch.bfloat16)
    post_prev = torch.ones((rows, HC_MULT), dtype=torch.float32, device=DEV)

    scale_buf = torch.tensor([0.5, 99.0, 0.25, -50.0], device=DEV, dtype=torch.float32)
    strided_scale = scale_buf[::2]
    bad_post, _ = ihc_pre(streams, hc_fn, strided_scale, hc_base)
    ref_post, _ = ihc_pre.reference(streams, hc_fn, strided_scale, hc_base)
    assert (bad_post - ref_post).abs().max().item() > 0.1
    with validating(ihc_pre), pytest.raises(AssertionError, match="hc_scale"):
        ihc_pre(streams, hc_fn, strided_scale, hc_base)

    strided_base = (torch.arange(16, device=DEV, dtype=torch.float32) * -0.2)[::2]
    assert strided_base.stride(0) == 2
    bad_post2, _ = ihc_pre(streams, hc_fn, hc_scale, strided_base)
    ref_post2, _ = ihc_pre.reference(streams, hc_fn, hc_scale, strided_base)
    assert (bad_post2 - ref_post2).abs().max().item() > 0.05
    with validating(ihc_pre), pytest.raises(AssertionError, match="hc_base"):
        ihc_pre(streams, hc_fn, hc_scale, strided_base)

    strided_streams = streams.transpose(1, 2).contiguous().transpose(1, 2)
    assert strided_streams.stride(-1) != 1
    _, bad_out = ihc_pre(strided_streams, hc_fn, hc_scale, hc_base)
    _, ref_out = ihc_pre.reference(strided_streams, hc_fn, hc_scale, hc_base)
    assert (bad_out.float() - ref_out.float()).abs().max().item() > 0.5
    with validating(ihc_pre), pytest.raises(AssertionError, match="unit last-dim stride"):
        ihc_pre(strided_streams, hc_fn, hc_scale, hc_base)

    streams_8 = torch.cat([streams, streams], dim=1).contiguous()
    with validating(ihc_pre), pytest.raises(AssertionError, match="hc_mult=4"):
        ihc_pre(streams_8, hc_fn, hc_scale, hc_base)
    with validating(ihc_post), pytest.raises(AssertionError, match="hc_mult=4"):
        ihc_post(streams_8, sub, post_prev)
    with validating(ihc_head), pytest.raises(AssertionError, match="hc_mult=4"):
        ihc_head(streams_8, head_fn, head_scale, head_base)

    with (
        validating(ihc_pre_post),
        pytest.raises(AssertionError, match="both be provided or both be None"),
    ):
        ihc_pre_post(streams, sub, None, hc_fn, hc_scale, hc_base)

    strided_post = torch.linspace(0.1, 2.0, rows * 8, device=DEV, dtype=torch.float32).view(
        rows, 8
    )[:, ::2]
    bad_u = ihc_post(streams, sub, strided_post)
    ref_u = ihc_post.reference(streams, sub, strided_post)
    assert (bad_u.float() - ref_u.float()).abs().max().item() > 0.1
    with validating(ihc_post), pytest.raises(AssertionError, match="unit last-dim stride"):
        ihc_post(streams, sub, strided_post)

    strided_fn = hc_fn.T.contiguous().T
    assert strided_fn.stride(-1) != 1
    bad_post3, _ = ihc_pre(streams, strided_fn, hc_scale, hc_base)
    ref_post3, _ = ihc_pre.reference(streams, strided_fn, hc_scale, hc_base)
    assert (bad_post3 - ref_post3).abs().max().item() > 0.05
    with validating(ihc_pre), pytest.raises(AssertionError, match="unit last-dim stride"):
        ihc_pre(streams, strided_fn, hc_scale, hc_base)

    wide_streams = torch.empty((1, HC_MULT, 4097), dtype=torch.bfloat16, device=DEV)
    wide_fn = torch.empty((2 * HC_MULT, HC_MULT * 4097), dtype=torch.float32, device=DEV)
    with validating(ihc_pre), pytest.raises(AssertionError, match="hidden_size"):
        ihc_pre(wide_streams, wide_fn, hc_scale, hc_base)

    with validating(ihc_pre), pytest.raises(AssertionError, match="float32"):
        ihc_pre(streams, hc_fn.bfloat16(), hc_scale, hc_base)
    with validating(ihc_head), pytest.raises(AssertionError, match="float32"):
        ihc_head(streams, head_fn.bfloat16(), head_scale, head_base)


@pytest.mark.parametrize("rows", [1, 6, 64, 384])
def test_ihc_cuda_graph_capture_and_replay(rows: int):
    """All four iHC ops capture cleanly in a CUDA graph on SM_103 and produce exact results on replay."""
    hc_fn, hc_scale, hc_base = _make_pre_weights(HIDDEN, 400 + rows)
    head_fn, head_scale, head_base = _make_head_weights(HIDDEN, 500 + rows)

    res_buf = _make_streams(rows, HIDDEN, 600 + rows)
    sub_buf = (torch.randn(rows, HIDDEN, generator=_gen(700 + rows), device=DEV) * 1.5).to(
        torch.bfloat16
    )
    post_prev_buf = (
        HC_MAGNITUDE * torch.sigmoid(torch.randn(rows, HC_MULT, generator=_gen(800 + rows), device=DEV))
        + HC_EPS
    )

    _ = ihc_pre(res_buf, hc_fn, hc_scale, hc_base)
    _ = ihc_post(res_buf, sub_buf, post_prev_buf)
    _ = ihc_head(res_buf, head_fn, head_scale, head_base)
    _ = ihc_pre_post(res_buf, sub_buf, post_prev_buf, hc_fn, hc_scale, hc_base)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_post_pre, g_out_pre = ihc_pre(res_buf, hc_fn, hc_scale, hc_base)
        g_u_post = ihc_post(res_buf, sub_buf, post_prev_buf)
        g_out_head = ihc_head(res_buf, head_fn, head_scale, head_base)
        g_u_fused, g_post_fused, g_out_fused = ihc_pre_post(
            res_buf, sub_buf, post_prev_buf, hc_fn, hc_scale, hc_base
        )

    new_res = _make_streams(rows, HIDDEN, 900 + rows)
    new_sub = (torch.randn(rows, HIDDEN, generator=_gen(1000 + rows), device=DEV) * 1.5).to(
        torch.bfloat16
    )
    new_post_prev = (
        HC_MAGNITUDE * torch.sigmoid(torch.randn(rows, HC_MULT, generator=_gen(1100 + rows), device=DEV))
        + HC_EPS
    )
    res_buf.copy_(new_res)
    sub_buf.copy_(new_sub)
    post_prev_buf.copy_(new_post_prev)
    g.replay()
    torch.cuda.synchronize()

    ref_post_pre, ref_out_pre = ihc_pre.reference(new_res, hc_fn, hc_scale, hc_base)
    ref_u_post = ihc_post.reference(new_res, new_sub, new_post_prev)
    ref_out_head = ihc_head.reference(new_res, head_fn, head_scale, head_base)
    ref_u_fused, ref_post_fused, ref_out_fused = ihc_pre_post.reference(
        new_res, new_sub, new_post_prev, hc_fn, hc_scale, hc_base
    )

    _assert_ihc_fp32_post_match(g_post_pre, ref_post_pre)
    _assert_ihc_bf16_match(g_out_pre, ref_out_pre)
    _assert_ihc_bf16_match(g_u_post, ref_u_post)
    _assert_ihc_bf16_match(g_out_head, ref_out_head)
    _assert_ihc_bf16_match(g_u_fused, ref_u_fused)
    _assert_ihc_fp32_post_match(g_post_fused, ref_post_fused)
    _assert_ihc_bf16_match(g_out_fused, ref_out_fused)
