# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.ops.cudnn_fp8_attention import (
    H3CudnnFp8Runner,
    cudnn_fp8_attention,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture
def problem():
    if get_sm_version() not in (100, 103, 107):
        pytest.skip("cuDNN FP8 requires a supported GPU")
    gen = torch.Generator(device="cuda").manual_seed(7)
    # Strided BSHD receive views from a packed Q/K/V buffer.
    packed = torch.randn((2, 7, 3, 2, 128), generator=gen, device="cuda").to(torch.float8_e4m3fn)
    q, k, v = packed.unbind(2)
    descales = torch.tensor([0.125, 0.25, 0.5], device="cuda", dtype=torch.float32)
    return H3CudnnFp8Runner(num_heads=2, head_dim=128), q, k, v, descales


@pytest.mark.parametrize("cell", cudnn_fp8_attention.CELLS, ids=lambda cell: cell.why)
def test_prequantized_attention_prefix_and_output(problem, cell):
    runner, q, k, v, descales = problem
    lengths = cell.spec["lengths"]
    out = torch.full(q.shape, float("nan"), device="cuda", dtype=torch.bfloat16)
    kwargs = dict(valid_lengths=lengths, discard_padded_queries=lengths is not None)
    actual = cudnn_fp8_attention(runner, q, k, v, descales, out=out, **kwargs)
    expected = cudnn_fp8_attention.reference(runner, q, k, v, descales, **kwargs)
    assert actual.data_ptr() == out.data_ptr()
    assert torch.isfinite(actual).all()
    # FP8 softmax quantization contributes error beyond BF16 rounding.
    relative_l2 = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(
        1e-6
    )
    assert relative_l2 < 0.08
    if lengths is not None:
        for b, length in enumerate(lengths):
            assert torch.count_nonzero(actual[b, length:]) == 0
    # Reusing a graph with a different allocation must bind the new output pointer.
    fresh = cudnn_fp8_attention(runner, q, k, v, descales, **kwargs)
    torch.testing.assert_close(fresh, actual, rtol=0, atol=0)


@pytest.mark.parametrize("lengths,discard", [((3, 5), False), ((8, 2), True), ((3,), True)])
def test_reject_invalid_padding_contract(problem, lengths, discard):
    runner, q, k, v, descales = problem
    with pytest.raises(ValueError, match="Valid prefixes"):
        runner.run_prequantized(
            q, k, v, descales, valid_lengths=lengths, discard_padded_queries=discard
        )


def test_zero_prefix_does_not_build_graph(problem):
    runner, q, k, v, descales = problem
    actual = runner.run_prequantized(
        q, k, v, descales, valid_lengths=(0, 0), discard_padded_queries=True
    )
    assert torch.count_nonzero(actual) == 0
    assert not runner._graphs


def test_graph_capture_after_warmup(problem):
    runner, q, k, v, descales = problem
    lengths = (3, 5)
    runner.run_prequantized(q, k, v, descales, valid_lengths=lengths, discard_padded_queries=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = runner.run_prequantized(
            q, k, v, descales, valid_lengths=lengths, discard_padded_queries=True
        )
    graph.replay()
    expected = cudnn_fp8_attention.reference(
        runner, q, k, v, descales, valid_lengths=lengths, discard_padded_queries=True
    )
    assert (actual.float() - expected.float()).norm() / expected.float().norm() < 0.08
