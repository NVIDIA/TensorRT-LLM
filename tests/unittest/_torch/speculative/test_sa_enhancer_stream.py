# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check tensor lifetimes across the SA and draft streams."""

from contextlib import nullcontext
from threading import Timer
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.speculative.sa_enhancer import SADraftEnhancer


@pytest.mark.cpu_only
@pytest.mark.parametrize(("global_pool", "is_cuda"), [(False, True), (True, True), (False, False)])
def test_record_sa_stream(
    monkeypatch: pytest.MonkeyPatch, global_pool: bool, is_cuda: bool
) -> None:
    enhancer = SADraftEnhancer(threshold=1)
    enhancer.sa_match_len = torch.empty(2, dtype=torch.int32)
    enhancer.sa_draft_tokens = torch.empty((2, 2), dtype=torch.int32)
    enhancer._sa_stream = Mock()
    enhancer._sa_event = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())

    recorded = set()

    def record_stream(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
        assert stream is enhancer._sa_stream
        recorded.add(id(tensor))

    if is_cuda:
        monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream)
    manager = Mock(enable_global_pool=global_pool)
    extend = manager.extend_global if global_pool else manager.extend
    extend.return_value = (torch.ones(2, dtype=torch.int32), torch.ones((2, 2), dtype=torch.int32))
    tokens = torch.arange(12, dtype=torch.int32).view(3, 4)
    counts = torch.tensor([0, 1, 2], dtype=torch.int32)
    enhancer.extend_and_prepare(manager, [0, 1, 2], tokens, counts, 2, 1, 2)

    _, accepted, lengths, _ = extend.call_args.args
    assert accepted.is_contiguous() and torch.equal(accepted, tokens[1:, :3])
    assert lengths.data_ptr() == counts[1:].data_ptr()
    tensors = (
        accepted,
        lengths,
        enhancer.sa_match_len,
        enhancer.sa_draft_tokens,
        *extend.return_value,
    )
    assert recorded == ({id(tensor) for tensor in tensors} if is_cuda else set())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_padded_tokens_outlive_main_stream_reuse() -> None:
    from cuda.bindings import driver

    n, k = 32, 4
    ids = list(range(n))
    tokens = torch.full((n, 2 * k), 7, device="cuda", dtype=torch.int32)
    counts = torch.full((n,), k + 1, device="cuda", dtype=torch.int32)
    matches = torch.empty_like(counts)
    drafts = torch.empty((n, k), device="cuda", dtype=torch.int32)
    enhancer = SADraftEnhancer(threshold=1)
    manager = Mock(enable_global_pool=False)
    accepted_ptr = 0

    # A mock call history would keep the compacted tensor alive.
    def extend(
        request_ids: list[int], accepted: torch.Tensor, lengths: torch.Tensor, width: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal accepted_ptr
        accepted_ptr = accepted.data_ptr()
        return matches.copy_(lengths), drafts.copy_(accepted[:, :width])

    manager.extend = extend
    # Warm up the kernels and allocator before blocking the side stream.
    enhancer.extend_and_prepare(manager, ids, tokens, counts, n, 0, k)
    side = enhancer._sa_stream
    assert side is not None and side != torch.cuda.current_stream()
    side.synchronize()

    # Hold the SA reads until the main stream has overwritten a same-size allocation.
    flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    (error,) = driver.cuStreamWaitValue32(
        driver.CUstream(side.cuda_stream),
        driver.CUdeviceptr(flag.data_ptr()),
        1,
        driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
    )
    if error == driver.CUresult.CUDA_ERROR_NOT_SUPPORTED:
        pytest.skip("the device cannot wait on a host flag")
    assert error == driver.CUresult.CUDA_SUCCESS
    watchdog = Timer(10, flag.fill_, args=(1,))
    watchdog.start()
    try:
        enhancer.extend_and_prepare(manager, ids, tokens, counts, n, 0, k)
        replacement = torch.full((n, k + 1), -1, device="cuda", dtype=torch.int32)
        torch.cuda.current_stream().synchronize()
        assert flag.item() == 0, "timed out waiting for main-stream progress"
    finally:
        flag.fill_(1)
        watchdog.cancel()
        watchdog.join()
        side.synchronize()

    result = enhancer.maybe_override_all_draft_tokens(torch.zeros_like(drafts))
    assert torch.equal(result, tokens[:, :k]), (
        f"{accepted_ptr=}, replacement={replacement.data_ptr()}"
    )
    assert replacement.data_ptr() != accepted_ptr
