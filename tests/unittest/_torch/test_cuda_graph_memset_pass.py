# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading

import pytest
import torch

import tensorrt_llm._torch.nccl_window_graph  # noqa: F401


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not hasattr(torch.cuda.graphs, "_capture_fill_kernel")
    or not torch.cuda.graphs._memset_pass_supported(),
    reason="needs CUDA and torch's capture-end memset->kernel pass (cuda-bindings 13.2+)",
)
def test_memset_pass_rewrites_while_pool_stream_is_capturing() -> None:
    """A captured small memset is still rewritten and replays when the pool stream the pass would take is busy."""
    device = torch.device("cuda", torch.cuda.current_device())
    nbytes = 3001
    buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
    capture_stream = torch.cuda.Stream(device=device)
    busy = torch.cuda.Stream(device=device)
    period = 1
    while torch.cuda.Stream(device=device) != busy:
        period += 1
    for _ in range(period - 1):
        torch.cuda.Stream(device=device)

    started, release = threading.Event(), threading.Event()
    held_input = torch.zeros(1, device=device)

    def hold_capture() -> None:
        held = torch.cuda.CUDAGraph()
        with torch.cuda.stream(busy):
            held.capture_begin(capture_error_mode="relaxed")
            held_input.add_(1)
            started.set()
            release.wait()
            held.capture_end()

    holder = threading.Thread(target=hold_capture)
    holder.start()
    try:
        assert started.wait(timeout=60), "the holder thread did not begin its capture"
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(capture_stream):
            graph.capture_begin()
            buf.zero_()
            graph.capture_end()
    finally:
        release.set()
        holder.join()

    assert any(key[1] == nbytes for key in torch.cuda.graphs._fill_kernel_cache)
    buf.fill_(7)
    graph.replay()
    torch.cuda.synchronize()
    assert int(buf.max()) == 0
