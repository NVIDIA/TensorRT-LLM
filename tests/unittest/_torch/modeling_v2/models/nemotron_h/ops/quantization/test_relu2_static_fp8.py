# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra shared Relu2/static-FP8 byte equivalence and changed-input graph replay.

The prefill-envelope probe
is marked large, while the normal cells cover scalar scales, actual ADP MTP
row counts, all BF16 input codes, and FP8/BF16 rounding boundaries.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.quantization.relu2_static_fp8 import (
    SHARED_WIDTH,
    supports_relu2_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.quantization.relu2_static_fp8 import (
    relu2_static_fp8 as op,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.quantization.static_quantize_e4m3_per_tensor import (  # noqa: E501
    static_quantize_e4m3_per_tensor,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying  # noqa: E402,F401 — fixture by name

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="requires SM100",
)


def _all_bf16() -> torch.Tensor:
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
    values = bits.view(torch.bfloat16)
    return values[~torch.isnan(values)]


def _inputs(rows: int, source: str) -> torch.Tensor:
    count = rows * SHARED_WIDTH
    if source == "all_bf16":
        values = _all_bf16()
        assert count >= values.numel()
        return values.repeat((count + values.numel() - 1) // values.numel())[:count].reshape(
            rows, SHARED_WIDTH
        )
    generator = torch.Generator(device="cuda").manual_seed(8128 + rows)
    result = torch.randn(
        rows, SHARED_WIDTH, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    # Values adjacent to square/quantization boundaries plus saturation and
    # BF16 square overflow. Signed zero and infinities are compared by bytes.
    boundaries = torch.tensor(
        [
            -torch.inf,
            -65536,
            -1,
            -0.0,
            0.0,
            0.0625,
            0.5,
            1,
            1.0625,
            1.5,
            20,
            21,
            22,
            1e20,
            torch.inf,
        ],
        dtype=torch.bfloat16,
        device="cuda",
    )
    result.flatten()[: boundaries.numel()].copy_(boundaries)
    return result


def _compare(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.float8_e4m3fn
    actual_bytes = actual.view(torch.uint8)
    expected_bytes = expected.view(torch.uint8)
    assert torch.equal(actual_bytes, expected_bytes), (
        f"{torch.count_nonzero(actual_bytes != expected_bytes).item()} FP8 codes differ"
    )


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(c, id=c.why, marks=pytest.mark.large if c.spec.get("large") else ())
        for c in op.CELLS
    ],
)
def test_relu2_static_fp8_cells(cell, certifying):  # noqa: F811
    certifying(op)
    values = _inputs(cell.spec["rows"], cell.spec["source"])
    for value in cell.spec["scales"]:
        scales = torch.tensor([value], dtype=torch.float32, device="cuda")
        if cell.spec.get("scalar"):
            scales = scales.reshape(())
        actual = op(values, scales)
        _compare(actual, op.reference(values, scales))
        _compare(actual, static_quantize_e4m3_per_tensor(values.relu().square(), scales))
        if cell.spec["source"] == "boundary":
            assert torch.count_nonzero(actual[0, :5].view(torch.uint8)).item() == 0
            assert torch.equal(actual[0, 13:15].float(), torch.full((2,), 448.0, device="cuda"))


@pytest.mark.parametrize("cell", static_quantize_e4m3_per_tensor.CELLS, ids=lambda cell: cell.why)
def test_static_fp8_cells(cell, certifying):  # noqa: F811
    """Exercise signed activations before ReLU, including all non-NaN BF16 codes."""
    quantize = static_quantize_e4m3_per_tensor
    certifying(quantize)
    spec = cell.spec
    if spec["source"] == "all_bf16":
        values = _all_bf16().reshape(1, -1)
        scales = spec["scales"]
    else:
        rows, cols = spec["shape"]
        generator = torch.Generator(device="cuda").manual_seed(8128 + rows)
        offset = int(spec["misaligned"])
        storage = torch.randn(
            rows * cols + offset, dtype=torch.bfloat16, device="cuda", generator=generator
        )
        values = storage[offset:].view(rows, cols)
        if spec["source"] == "relu2":
            values.relu_().square_()
        scales = (spec["scale"],)
    for value in scales:
        scale = torch.tensor([value], dtype=torch.float32, device="cuda")
        _compare(quantize(values, scale), quantize.reference(values, scale))


def test_graph_replay_reads_new_input_and_device_scale(certifying):  # noqa: F811
    quantize = static_quantize_e4m3_per_tensor
    certifying(op, quantize)
    values = _inputs(60, "mixed")
    scales = torch.tensor([6.035714149475098], device="cuda", dtype=torch.float32)
    _compare(op(values, scales), op.reference(values, scales))
    _compare(quantize(values, scales), quantize.reference(values, scales))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op(values, scales)
        signed = quantize(values, scales)
    for multiplier, scale in ((2.0, 0.004359654150903225), (-0.5, 1.8214285373687744)):
        values.copy_(_inputs(60, "mixed") * multiplier)
        scales.fill_(scale)
        graph.replay()
        _compare(signed, quantize.reference(values, scales))
        _compare(captured, op.reference(values, scales))
        _compare(captured, static_quantize_e4m3_per_tensor(values.relu().square(), scales))
    values.zero_()
    graph.replay()
    assert torch.count_nonzero(captured.view(torch.uint8)).item() == 0


@pytest.mark.parametrize(
    "invalid", ["width", "height", "oversized_height", "dtype", "layout", "scale"]
)
def test_unsupported_metadata_raises(invalid):
    values = torch.ones(10, SHARED_WIDTH, dtype=torch.bfloat16, device="cuda")
    scales = torch.ones(1, dtype=torch.float32, device="cuda")
    if invalid == "width":
        values = values[:, : SHARED_WIDTH // 2].contiguous()
    elif invalid == "height":
        values = values[:0]
    elif invalid == "oversized_height":
        values = torch.empty(16385, SHARED_WIDTH, dtype=torch.bfloat16, device="cuda")
    elif invalid == "dtype":
        values = values.float()
    elif invalid == "layout":
        values = values.t().contiguous().t()
    else:
        scales = scales.expand(2).contiguous()
    with pytest.raises(ValueError):
        op(values, scales)


def test_extended_prefill_falls_back_above_launch_limit():
    assert supports_relu2_fp8(16384)
    assert not supports_relu2_fp8(16385)
