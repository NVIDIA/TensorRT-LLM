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
