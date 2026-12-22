# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the SM103 warp vote that chooses speculative Markov parents."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_parent_vote_on_active_history():
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec.markov_parent_rows import (
        _other_parent,
    )

    @cute.kernel
    def choose(history: cute.Tensor, anchors: cute.Tensor, result: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        second, enabled = _other_parent(
            history[row, lane & 7], anchors[row], lane, cutlass.Int32(6)
        )
        if lane == 0:
            result[row, 0] = second
            result[row, 1] = enabled

    @cute.jit
    def launch(
        history: cute.Tensor, anchors: cute.Tensor, result: cute.Tensor, stream: cuda.CUstream
    ):
        choose(history, anchors, result).launch(
            grid=(history.shape[0], 1, 1), block=(32, 1, 1), stream=stream
        )

    histories = [
        [20] * 8,
        [20, 2, 20, 3, 2, 20, 3, 20],
        [20, 5, 2, 7, 11, 20, 2, 5],
        [5, 5, 5, 5, 5, 5, 7, 8],
        [4, 4, 4, 4, 4, 4, -1, 2],
        [163839, 5, 5, 5, 5, 5, 5, 163840],
    ]
    x = torch.tensor(histories, dtype=torch.int32, device="cuda")
    anchor = torch.tensor([20, 20, 20, 4, 4, 163839], dtype=torch.int32, device=x.device)
    out = torch.empty((len(histories), 2), dtype=torch.int32, device=x.device)
    launch(
        cute.runtime.from_dlpack(x),
        cute.runtime.from_dlpack(anchor),
        cute.runtime.from_dlpack(out),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    assert out[:4].tolist() == [[20, 1], [2, 1], [5, 0], [5, 1]]
    assert out[4:, 1].tolist() == [0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_position_sampler_uses_only_the_sampled_prefix():
    """Hit and miss tickets have independent producers, including after a return to a hit."""
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass.utils import SmemAllocator

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec.markov_parent_rows import (
        _MISS_BASE,
        K31PositionMarkovKernel,
    )

    sampler = K31PositionMarkovKernel((True, True, True, False, False, False, True), False)

    @cute.kernel
    def read_prefix(progress: Int64, output: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        step, row, _ = cute.arch.block_idx()
        state = SmemAllocator().allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=8)
        other = cutlass.select_(row < 64, Int32(163839), Int32(0))
        sampler._select_position(
            step,
            Int32(9),
            lane,
            progress + Int64(row * 155) * 4,
            Int32(0),
            other,
            row < 128,
            state.iterator.toint(),
        )
        cute.arch.sync_warp()
        if lane < 2:
            output[row, step, lane] = state[lane]

    @cute.jit
    def launch(progress: Int64, output: cute.Tensor, stream: cuda.CUstream):
        read_prefix(progress, output).launch(
            grid=(7, output.shape[0], 1), block=(32, 1, 1), stream=stream
        )

    # All words are nonzero so an incorrect read fails by value, not a stalled CTA.
    progress = torch.full((192, 155), ~12345, dtype=torch.int32)
    wanted = torch.full((192, 7, 2), -1, dtype=torch.int32)
    for row in range(192):
        previous = 0
        for step in range(7):
            token = 90 + step if (row >> step) & 1 else (163839 if step % 2 else 0)
            if step == 6:
                token = 0
            wanted[row, step, 0] = previous
            if (row < 128 and previous == 0) or (row < 64 and previous == 163839):
                branch = step if previous == 0 else 7 + step
                progress[row, 1 + branch] = ~token
                wanted[row, step, 1] = token
            else:
                progress[row, _MISS_BASE + step] = ~token
            previous = token
    progress = progress.cuda()
    output = torch.full_like(wanted, -1, device="cuda")
    launch(
        Int64(progress.data_ptr()),
        cute.runtime.from_dlpack(output),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    valid = wanted >= 0
    torch.testing.assert_close(output.cpu()[valid], wanted[valid], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_markov_warp_winner_preserves_bits():
    """Compare the exact selected payload and ID, including padding and equal keys."""
    if torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec import (
        lamport_markov_reduce as reduce,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.spec.k31_markov_cluster_push import (
        _warp_winner,
    )

    @cute.kernel
    def compare(bits: cute.Tensor, ids: cute.Tensor, result: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        x = reduce._i32_to_f32_bits(bits[row, lane])
        i = ids[row, lane]
        y, j = _warp_winner(x, i)
        for k in cutlass.range_constexpr(5):
            off = 16 >> k
            x, i = reduce._argmax_combine_pair(
                x, i, reduce._shfl_xor_f32(x, off), reduce._shfl_xor_i32(i, off)
            )
        if lane == 0:
            result[row, 0] = reduce._f32_to_i32_bits(x)
            result[row, 1] = i
            result[row, 2] = reduce._f32_to_i32_bits(y)
            result[row, 3] = j

    @cute.jit
    def launch(bits: cute.Tensor, ids: cute.Tensor, result: cute.Tensor, stream: cuda.CUstream):
        compare(bits, ids, result).launch(
            grid=(bits.shape[0], 1, 1), block=(32, 1, 1), stream=stream
        )

    patterns = (
        (0, 0x80000000),
        (0xFF800000,),
        (0x7F800000, 0x7F7FFFFF, 0xFF800000),
        (0x7FC10000, 0x7F800001, 0xFFC11111, 0x7F800000),
        (0x80000001, 0x80000002, 0x807FFFFF),
        (0x80000000, 1, 0, 0x80000001),
    )
    words, tokens = [], []
    for n in (5, 8, 32):
        for p in patterns:
            words.append([p[i % len(p)] for i in range(n)] + [0xFF800000] * (32 - n))
            tokens.append(list(range(163839, 163839 - n, -1)) + [0x7FFFFFFF] * (32 - n))
    bits = torch.tensor(words, dtype=torch.int64).int().cuda()
    ids = torch.tensor(tokens, dtype=torch.int32, device=bits.device)
    out = torch.empty((len(words), 4), dtype=torch.int32, device=bits.device)
    launch(
        cute.runtime.from_dlpack(bits),
        cute.runtime.from_dlpack(ids),
        cute.runtime.from_dlpack(out),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    assert torch.equal(out[:, :2], out[:, 2:])
