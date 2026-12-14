# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.splitk_chunked import (
    run_chunked_splitk,
)


@pytest.mark.parametrize("row_stride", [3040, 3072])
def test_dsa_projection_waits_for_mutable_graph_inputs(row_stride):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires the SM103 verification projection")
    generator = torch.Generator(device="cuda").manual_seed(312)
    source = torch.randn(8, 1024, generator=generator, device="cuda", dtype=torch.bfloat16)
    inputs = (source, -source)
    producer_weight = torch.randn(
        7168, 1024, generator=generator, device="cuda", dtype=torch.bfloat16
    )
    weight = torch.randn(3040, 7168, generator=generator, device="cuda", dtype=torch.bfloat16)
    activation = source.new_empty((8, 7168))
    projection = (128, 8, 3, 6)
    # The three-stage producer releases the projection before it finishes writing this buffer.
    producer = (128, 8, 4, 3)
    expected = []
    for value in inputs:
        run_chunked_splitk(value, producer_weight.T, activation, False, producer)
        expected.append(
            run_chunked_splitk(activation, weight.T, source.new_empty((8, 3040)), False, projection)
        )

    buffers = [
        torch.full((8, row_stride), 37, device=source.device, dtype=source.dtype) for _ in inputs
    ]

    def replay_step():
        for value, buf in zip(inputs, buffers, strict=True):
            run_chunked_splitk(value, producer_weight.T, activation, True, producer)
            run_chunked_splitk(activation, weight.T, buf[:, :3040], True, projection)

    replay_step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay_step()
    for _ in range(16):
        graph.replay()
    for buf, ref in zip(buffers, expected, strict=True):
        assert torch.equal(buf[:, :3040].view(torch.int16), ref.view(torch.int16))
        assert torch.all(buf[:, 3040:] == 37)
