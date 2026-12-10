# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification test for hy4_flash_fp8__sm_103__unified ops/activation/sigmoid_gate_mul.

Drives every cell in ``op.CELLS`` through ``certifying(op)`` against the FP32-accumulated
``op.reference`` (within torch's default BF16 tolerance) and verifies bitwise identity against
PyTorch's two-kernel BF16 ``attn_output * torch.sigmoid(gate)`` across all 65,536 BF16 gate
values, CUDA-graph capture/replay, batch invariance, PDL off parity, and loud validation errors.
"""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.activation.sigmoid_gate_mul import (  # noqa: E501
    sigmoid_gate_mul as op,
)
from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.activation.sigmoid_gate_mul import (  # noqa: E501
    sigmoid_gate_mul_into,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "sigmoid_gate_mul requires a CUDA device"


def _build(spec: dict, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows, cols, stride = spec["rows"], spec["cols"], spec["gate_row_stride"]
    attn_output = torch.randn(rows, cols, generator=g, device="cuda").to(torch.bfloat16)
    wide = (torch.randn(rows, stride or cols, generator=g, device="cuda") * 4.0).to(torch.bfloat16)
    gate = wide[:, (stride or cols) - cols :]
    return attn_output, gate


def _distribution_metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    out_f = out.float().reshape(-1)
    ref_f = ref.float().reshape(-1)
    diff = (out_f - ref_f).abs()
    cos = torch.nn.functional.cosine_similarity(out_f.unsqueeze(0), ref_f.unsqueeze(0)).item()
    rel_l2 = (diff.norm() / ref_f.norm().clamp_min(1e-12)).item()
    max_abs = diff.max().item()
    return cos, rel_l2, max_abs


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:56] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest fixture
    """Every certified cell passes torch's default BF16 band vs FP32 reference and matches
    PyTorch's two-kernel BF16 ``attn_output * torch.sigmoid(gate)`` bitwise."""
    certifying(op)
    attn_output, gate = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    out = op(attn_output, gate)
    ref = op.reference(attn_output, gate)

    assert out.dtype == torch.bfloat16
    assert out.shape == attn_output.shape
    assert out.is_contiguous()
    assert out.data_ptr() != attn_output.data_ptr(), "op must return a new tensor"

    # FP32-accumulated reference parity within torch's dtype-aware BF16 default band
    # (rtol=1.6e-2, atol=1e-5); kernel rounds sigmoid(g) to BF16 before multiplying, so error
    # is bounded by <= 1 BF16 ULP (~7.81e-3 relative).
    torch.testing.assert_close(out, ref)
    cos, rel_l2, _ = _distribution_metrics(out, ref)
    assert cos >= 0.99999, f"cosine similarity {cos} dropped below 0.99999"
    assert rel_l2 <= 5e-3, f"relative L2 error {rel_l2:.3e} exceeded 5e-3"

    # Bit-identical to the two-kernel BF16 HF expression attn_output * torch.sigmoid(gate).
    bf16_ref = attn_output * torch.sigmoid(gate)
    assert torch.equal(out.view(torch.int16), bf16_ref.view(torch.int16))


def test_all_bf16_gate_values_bitwise_and_fp32_parity(certifying) -> None:  # noqa: F811
    """Exhaustive sweep of all 65,536 BF16 gate encodings (normals, subnormals, +-0, +-inf, NaN,
    and the denormal sigmoid window [-103, -87.3]) on both vec=8 and vec=1 paths."""
    certifying(op)
    all_bits = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16)
    g = torch.Generator(device="cuda").manual_seed(2026)

    # Vectorized (vec=8) layout: 64 x 1024 = 65,536 elements.
    gate_vec = all_bits.view(torch.bfloat16).reshape(64, 1024).contiguous()
    attn_vec = torch.randn(64, 1024, generator=g, device="cuda").to(torch.bfloat16)
    out_vec = op(attn_vec, gate_vec)
    bf16_ref_vec = attn_vec * torch.sigmoid(gate_vec)
    assert torch.equal(out_vec.view(torch.int16), bf16_ref_vec.view(torch.int16))

    # Finite elements match FP32 reference within torch's default BF16 band.
    ref_vec = op.reference(attn_vec, gate_vec)
    finite_mask = torch.isfinite(gate_vec) & torch.isfinite(attn_vec)
    torch.testing.assert_close(out_vec[finite_mask], ref_vec[finite_mask])

    # Scalar (vec=1) layout: odd column count 100 (first 65,500 encodings) + tail.
    gate_scalar = all_bits[:65500].view(torch.bfloat16).reshape(655, 100).contiguous()
    attn_scalar = attn_vec.reshape(-1)[:65500].reshape(655, 100).contiguous()
    out_scalar = op(attn_scalar, gate_scalar)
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
def test_cuda_graph_capture_and_replay(
    rows: int, cols: int, gate_row_stride: int | None, certifying  # noqa: F811
) -> None:
    """Capture ``op`` inside a CUDA graph (after one eager warmup compile) and replay on fresh
    inputs: graph output must match eager bitwise and pass FP32 reference parity."""
    certifying(op)
    x_buf, g_buf = _build(dict(rows=rows, cols=cols, gate_row_stride=gate_row_stride), seed=101)

    # Eager warmup ensures CuTe DSL JIT compilation happens outside graph capture.
    _ = op(x_buf, g_buf)
    torch.cuda.synchronize()

    capture_stream = torch.cuda.Stream()
    with torch.cuda.stream(capture_stream):
        # One warmup launch on the capture stream before recording.
        _ = op(x_buf, g_buf)
    capture_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        graph_out = op(x_buf, g_buf)
    capture_stream.synchronize()

    # Overwrite input buffers with fresh data and replay the captured graph.
    new_x, new_g = _build(dict(rows=rows, cols=cols, gate_row_stride=gate_row_stride), seed=202)
    x_buf.copy_(new_x)
    g_buf.copy_(new_g)
    graph.replay()
    torch.cuda.synchronize()

    eager_out = op(new_x, new_g)
    ref_out = op.reference(new_x, new_g)
    assert torch.equal(graph_out.view(torch.int16), eager_out.view(torch.int16))
    torch.testing.assert_close(graph_out, ref_out)


@pytest.mark.parametrize("cols", [1024, 2048, 4096, 8192, 16384])
def test_batch_invariance(cols: int) -> None:
    """Leading rows of an 8192-row call are bitwise equal to smaller-batch calls at each width."""
    x_full, g_full = _build(dict(rows=8192, cols=cols, gate_row_stride=None), seed=300 + cols)
    out_full = op(x_full, g_full)
    for rows in (1, 6, 37, 64, 384, 512):
        out_sub = op(x_full[:rows], g_full[:rows])
        assert torch.equal(out_sub.view(torch.int16), out_full[:rows].view(torch.int16))


def test_pdl_off_matches_pdl_on() -> None:
    """PDL disabled produces bitwise identical output to PDL enabled on both single-wave and
    multi-wave grids."""
    for rows, cols in ((64, 4096), (8192, 16384)):
        x, gate = _build(dict(rows=rows, cols=cols, gate_row_stride=None), seed=400 + rows)
        out_pdl_on = torch.empty_like(x)
        out_pdl_off = torch.empty_like(x)
        sigmoid_gate_mul_into(x, gate, out_pdl_on, use_pdl=True)
        sigmoid_gate_mul_into(x, gate, out_pdl_off, use_pdl=False)
        assert torch.equal(out_pdl_on.view(torch.int16), out_pdl_off.view(torch.int16))


def test_empty_and_validation_errors() -> None:
    """Empty inputs return an empty tensor; unsupported dtypes, shapes, devices and layouts raise
    ValueError loudly."""
    empty_x = torch.empty(0, 2048, dtype=torch.bfloat16, device="cuda")
    empty_g = torch.empty(0, 2048, dtype=torch.bfloat16, device="cuda")
    with validating(op):
        empty_out = op(empty_x, empty_g)
    assert empty_out.shape == (0, 2048) and empty_out.dtype == torch.bfloat16

    x = torch.randn(8, 1024, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn(8, 1024, dtype=torch.bfloat16, device="cuda")

    with pytest.raises(ValueError, match="BF16 tensors of one 2D shape"):
        op(x.float(), gate.float())
    with pytest.raises(ValueError, match="BF16 tensors of one 2D shape"):
        op(x.half(), gate.half())
    with pytest.raises(ValueError, match="BF16 tensors of one 2D shape"):
        op(x.unsqueeze(0), gate.unsqueeze(0))
    with pytest.raises(ValueError, match="BF16 tensors of one 2D shape"):
        op(x, gate[:, :512].contiguous())
    with pytest.raises(ValueError, match="CUDA device"):
        op(x.cpu(), gate.cpu())
    with pytest.raises(ValueError, match="attn_output must be contiguous"):
        op(x[::2], gate[::2].contiguous())
    with pytest.raises(ValueError, match="column slice"):
        op(x, gate.t().contiguous().t())
    with pytest.raises(ValueError, match="column slice"):
        op(x, gate[:1].expand_as(x))
