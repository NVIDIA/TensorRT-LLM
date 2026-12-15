# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for swiglu_flashinfer_eager, the plain SwiGLU that GatedMLP runs."""

from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from tensorrt_llm._torch.modules import swiglu as swiglu_module
from tensorrt_llm._torch.modules.swiglu import swiglu, swiglu_flashinfer_eager

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

needs_flashinfer = pytest.mark.skipif(
    swiglu_module._flashinfer_silu_and_mul is None, reason="needs FlashInfer"
)

DTYPES = [torch.bfloat16, torch.float16]


def _reference(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.float().chunk(2, dim=-1)
    return (F.silu(gate) * up).to(x.dtype)


@pytest.fixture
def flashinfer_spy(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Counts calls of FlashInfer's silu_and_mul made by swiglu_flashinfer_eager."""
    spy = Mock(wraps=swiglu_module._flashinfer_silu_and_mul)
    monkeypatch.setattr(swiglu_module, "_flashinfer_silu_and_mul", spy)
    return spy


@needs_flashinfer
@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "rows, d, uses_flashinfer",
    [
        (1, 9728, True),
        (7, 4864, True),
        (503, 9728, True),
        (2048, 2432, True),
        (5, 8, True),
        # The last dimension 2 * d is not a multiple of 16 elements.
        (3, 4, False),
        (9, 12, False),
        (33, 257, False),
        (2, 1372, False),
    ],
)
def test_matches_reference(flashinfer_spy, dtype, rows, d, uses_flashinfer):
    torch.manual_seed(0)
    x = torch.randn(rows, 2 * d, device="cuda", dtype=dtype) * 3

    out = swiglu_flashinfer_eager(x)

    assert flashinfer_spy.call_count == int(uses_flashinfer)
    assert out.shape == (rows, d) and out.dtype == dtype and out.is_contiguous()
    torch.testing.assert_close(out, _reference(x))
    # FlashInfer and the Triton op compute bit-identical results.
    assert torch.equal(out, swiglu(x))


@needs_flashinfer
@pytest.mark.parametrize(
    "make_view",
    [
        pytest.param(lambda buf: buf[:, : 2 * 512], id="column-slice"),
        pytest.param(lambda buf: buf[::2, : 2 * 1024], id="every-other-row"),
        pytest.param(
            lambda buf: buf.view(-1)[1 : 1 + 16 * 1024].view(16, 1024),
            id="base-2-bytes-off-16",
        ),
    ],
)
def test_strided_or_misaligned_input_falls_back(flashinfer_spy, make_view):
    torch.manual_seed(0)
    buf = torch.randn(32, 2 * 1024, device="cuda", dtype=torch.bfloat16)
    x = make_view(buf)

    out = swiglu_flashinfer_eager(x)

    flashinfer_spy.assert_not_called()
    torch.testing.assert_close(out, _reference(x))


@needs_flashinfer
def test_row_slice_of_wider_buffer_uses_flashinfer(flashinfer_spy):
    torch.manual_seed(0)
    buf = torch.randn(32, 2 * 1024, device="cuda", dtype=torch.bfloat16)
    x = buf[5:21]

    out = swiglu_flashinfer_eager(x)

    flashinfer_spy.assert_called_once()
    torch.testing.assert_close(out, _reference(x))


@needs_flashinfer
@pytest.mark.parametrize(
    "rows, dtype",
    [
        pytest.param(4, torch.float32, id="fp32"),
        pytest.param(0, torch.bfloat16, id="zero-rows"),
    ],
)
def test_unsupported_input_falls_back(flashinfer_spy, rows, dtype):
    torch.manual_seed(0)
    x = torch.randn(rows, 2 * 256, device="cuda", dtype=dtype)

    out = swiglu_flashinfer_eager(x)

    flashinfer_spy.assert_not_called()
    assert out.shape == (rows, 256)
    assert torch.equal(out, swiglu(x))


@needs_flashinfer
def test_side_stream_orders_after_producer(flashinfer_spy):
    """FlashInfer runs on the current stream, after work queued there."""
    torch.manual_seed(0)
    src = torch.randn(503, 2 * 4864, device="cuda", dtype=torch.bfloat16)
    expected = swiglu(src)
    x = torch.zeros_like(src)
    torch.cuda.synchronize()

    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        torch.cuda._sleep(10_000_000)
        x.copy_(src)
        out = swiglu_flashinfer_eager(x)
    side.synchronize()

    flashinfer_spy.assert_called_once()
    assert torch.equal(out, expected)


def test_without_flashinfer_runs_swiglu(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(swiglu_module, "_flashinfer_silu_and_mul", None)
    torch.manual_seed(0)
    x = torch.randn(64, 2 * 1024, device="cuda", dtype=torch.bfloat16)

    assert torch.equal(swiglu_flashinfer_eager(x), swiglu(x))


@needs_flashinfer
def test_cuda_graph_capture_runs_swiglu(flashinfer_spy):
    torch.manual_seed(0)
    x = torch.randn(16, 2 * 1024, device="cuda", dtype=torch.bfloat16)

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        swiglu_flashinfer_eager(x)
    torch.cuda.current_stream().wait_stream(warmup)
    torch.cuda.synchronize()
    assert flashinfer_spy.call_count == 1

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = swiglu_flashinfer_eager(x)
    assert flashinfer_spy.call_count == 1

    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, swiglu(x))


@needs_flashinfer
def test_torch_compile_records_trtllm_silu_and_mul(flashinfer_spy):
    targets = []

    def backend(gm: torch.fx.GraphModule, example_inputs):
        targets.extend(node.target for node in gm.graph.nodes if node.op == "call_function")
        return gm

    torch._dynamo.reset()
    try:
        compiled = torch.compile(swiglu_flashinfer_eager, backend=backend, fullgraph=True)
        torch.manual_seed(0)
        x = torch.randn(32, 2 * 1024, device="cuda", dtype=torch.bfloat16)
        out = compiled(x)
    finally:
        torch._dynamo.reset()

    silu_and_mul = torch.ops.trtllm.silu_and_mul
    assert any(target in (silu_and_mul, silu_and_mul.default) for target in targets), targets
    flashinfer_spy.assert_not_called()
    assert torch.equal(out, swiglu(x))


class _RecordOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func)
        return func(*args, **(kwargs or {}))


@needs_flashinfer
def test_dispatch_mode_sees_trtllm_silu_and_mul(flashinfer_spy):
    torch.manual_seed(0)
    x = torch.randn(8, 2 * 1024, device="cuda", dtype=torch.bfloat16)

    with _RecordOps() as mode:
        out = swiglu_flashinfer_eager(x)

    flashinfer_spy.assert_not_called()
    assert torch.ops.trtllm.silu_and_mul.default in mode.ops
    assert torch.equal(out, swiglu(x))


@needs_flashinfer
def test_fake_tensor_mode_runs_swiglu(flashinfer_spy):
    with FakeTensorMode():
        x = torch.empty(8, 2 * 1024, device="cuda", dtype=torch.bfloat16)
        out = swiglu_flashinfer_eager(x)

    assert out.shape == (8, 1024) and out.dtype == torch.bfloat16
    flashinfer_spy.assert_not_called()
