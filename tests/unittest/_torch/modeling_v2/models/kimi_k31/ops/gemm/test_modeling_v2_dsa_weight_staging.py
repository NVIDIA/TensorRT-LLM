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


@pytest.mark.parametrize(("rows", "tile", "stages"), [(24, 24, 9), (30, 32, 8)])
def test_verify_projection_releases_only_independent_work(
    rows: int, tile: int, stages: int
) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires the SM103 verification projection")
    generator = torch.Generator(device="cuda").manual_seed(97)
    x = torch.randn(rows, 7168, generator=generator, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(6144, 7168, generator=generator, device="cuda", dtype=torch.bfloat16)
    w2 = torch.randn(64, 6144, generator=generator, device="cuda", dtype=torch.bfloat16)
    config = (64, tile, 1, stages)
    intermediate = x.new_empty((rows, 6144))
    output = x.new_empty((rows, 64))

    def chain(pdl: bool) -> None:
        run_chunked_splitk(x, w.T, intermediate, pdl, config)
        run_chunked_splitk(intermediate, w2.T, output, pdl, config)

    chain(True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chain(True)
    for _ in range(2):
        x.neg_()
        chain(False)
        expected_projection = intermediate.clone()
        expected = output.clone()
        intermediate.fill_(float("nan"))
        graph.replay()
        assert torch.equal(intermediate.view(torch.int16), expected_projection.view(torch.int16))
        assert torch.equal(output.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("rows", [24, 30])
def test_tp8_packed_and_shared_projection_order(rows: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.low_m_gemm import (
        encode_choice,
        k31_low_m_gemm,
        plan_choice,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import (
        K31_LOW_M_PLAN_NVFP4_TEP8,
        K31_LOW_M_PLAN_NVFP4_TEP8_SHARED,
        K31_LOW_M_PLAN_TEP8,
    )

    gen = torch.Generator(device="cuda").manual_seed(71)
    for plan, n, k in (
        (K31_LOW_M_PLAN_NVFP4_TEP8, 3808, 7168),
        (K31_LOW_M_PLAN_NVFP4_TEP8_SHARED, 1536, 7168),
        (K31_LOW_M_PLAN_NVFP4_TEP8_SHARED, 7168, 768),
    ):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        before = encode_choice(plan_choice(K31_LOW_M_PLAN_TEP8, rows, n, k))
        after = encode_choice(plan_choice(plan, rows, n, k))
        expected = k31_low_m_gemm(x, w, *before, False)
        actual = k31_low_m_gemm(x, w, *after, True)
        assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))
