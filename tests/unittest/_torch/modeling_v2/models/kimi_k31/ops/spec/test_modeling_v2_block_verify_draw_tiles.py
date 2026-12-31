# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check verification proposals in a strided request slot and greedy ties at a tile boundary."""

import pytest
import torch


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_residual_and_target_tile_winners(slot_dtype):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    from cuda.bindings import driver as cuda
    from cutlass import Float32, Int32, Int64

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec.block_verify_draw import (
        _compile_tiles,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    logits = torch.zeros((1, 8, 10240), dtype=torch.bfloat16, device=device)
    top = torch.tensor([127, 128, 10000, 10127, 42, 0, 511, 10239], device=device)
    norm = torch.stack((torch.ones(8, device=device), top.float()), dim=1).contiguous()
    probs = torch.zeros((3, 9, 10304), dtype=torch.float32, device=device)[:, :, :10240]
    probs[2, :7, :].scatter_(1, top[:7, None], 0.25)
    probs[2, 1, 327] = float("nan")
    weights = torch.ones((1, 7), device=device)
    slots = torch.tensor([2], device=device, dtype=slot_dtype)
    temp = torch.zeros(1, device=device)
    seed = torch.tensor([2**47 + 19], device=device)
    offset = seed + 112
    parts = torch.empty((8, 80, 6), device=device, dtype=torch.int32)
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    op = _compile_tiles(128, True, slot_dtype == torch.int64, device)

    def run():
        args = (logits, probs, norm, weights, slots, temp, seed, offset, parts)
        op(
            *[Int64(t.data_ptr()) for t in args],
            Int64(logits.stride(1) * 2),
            Int64(probs.stride(0) * 4),
            Int64(probs.stride(1) * 4),
            Int32(0),
            Float32(1.0e-5),
            stream,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(5):
        graph.replay()
    masses = parts[:, :, 0].contiguous().view(torch.float32).sum(dim=1)
    expected = torch.full((8,), 0.75, device=device)
    expected[-1] = 1.0
    assert torch.equal(masses, expected)
    assert torch.equal(
        parts[:, :, 1].sum(dim=1), torch.tensor([0, 1, 0, 0, 0, 0, 0, 0], device=device)
    )
    rows = torch.arange(8, device=device)
    for col in (3, 5):
        assert torch.equal(parts[rows, top // 128, col], top.int())
