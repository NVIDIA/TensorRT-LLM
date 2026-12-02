# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.speculative.sa_enhancer import SADraftEnhancer


@pytest.mark.cpu_only
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("enable_global_pool", [False, True])
def test_extend_and_prepare_records_cross_stream_storage(monkeypatch, padded, enable_global_pool):
    num_contexts, num_gens, max_draft_len = 1, 2, 4
    width = 2 * max_draft_len if padded else max_draft_len + 1
    accepted_tokens = torch.arange(3 * width, dtype=torch.int32).reshape(3, width)
    num_accepted_tokens = torch.tensor([5, 3, 1], dtype=torch.int32)
    side_stream, main_stream, event = mock.Mock(), mock.Mock(), mock.Mock()
    monkeypatch.setattr(torch.cuda, "Stream", lambda: side_stream)
    monkeypatch.setattr(torch.cuda, "Event", lambda: event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)

    records = mock.Mock()

    def record_stream(tensor, stream):
        records(tensor.data_ptr(), stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", record_stream)
    enhancer = SADraftEnhancer(threshold=1)
    enhancer.sa_match_len = torch.empty(num_gens, dtype=torch.int32)
    enhancer.sa_draft_tokens = torch.empty((num_gens, max_draft_len), dtype=torch.int32)

    manager = mock.Mock(enable_global_pool=enable_global_pool)
    extend = manager.extend_global if enable_global_pool else manager.extend
    other_extend = manager.extend if enable_global_pool else manager.extend_global
    match_len = torch.tensor([3, 1], dtype=torch.int32)
    drafts = torch.arange(num_gens * max_draft_len, dtype=torch.int32).reshape(
        num_gens, max_draft_len
    )
    extend.return_value = match_len, drafts

    enhancer.extend_and_prepare(
        manager,
        [10, 11, 12],
        accepted_tokens,
        num_accepted_tokens,
        num_gens,
        num_contexts,
        max_draft_len,
    )

    extend.assert_called_once()
    other_extend.assert_not_called()
    request_ids, gen_accepted, gen_num_accepted, draft_len = extend.call_args.args
    assert request_ids == [11, 12]
    assert draft_len == max_draft_len
    assert gen_accepted.is_contiguous()
    expected_tokens = accepted_tokens[num_contexts:, : max_draft_len + 1]
    assert (gen_accepted.data_ptr() != expected_tokens.data_ptr()) == padded
    torch.testing.assert_close(gen_accepted, expected_tokens)
    expected_counts = num_accepted_tokens[num_contexts:]
    assert gen_num_accepted.data_ptr() == expected_counts.data_ptr()
    torch.testing.assert_close(gen_num_accepted, expected_counts)
    assert records.call_args_list == [
        mock.call(gen_accepted.data_ptr(), side_stream),
        mock.call(gen_num_accepted.data_ptr(), side_stream),
        mock.call(enhancer.sa_match_len.data_ptr(), side_stream),
        mock.call(enhancer.sa_draft_tokens.data_ptr(), side_stream),
    ]
    side_stream.wait_stream.assert_called_once_with(main_stream)
    event.record.assert_called_once_with(side_stream)
    torch.testing.assert_close(enhancer.sa_match_len, match_len)
    torch.testing.assert_close(enhancer.sa_draft_tokens, drafts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_compacted_tokens_cannot_be_reused_while_sa_stream_is_pending():
    num_contexts, num_gens, max_draft_len = 1, 256, 8
    compact_shape = (num_gens, max_draft_len + 1)
    device = torch.device("cuda")
    main_stream = torch.cuda.Stream()
    enhancer = SADraftEnhancer(threshold=1)
    enhancer._ensure_stream()
    sa_event = enhancer._sa_event
    assert sa_event is not None

    # Give the producer stream a clean cache and make the side-stream outputs ahead of time.
    torch.cuda.empty_cache()
    with torch.cuda.stream(enhancer._sa_stream):
        match_len = torch.ones(num_gens, dtype=torch.int32, device=device)
        drafts = torch.empty((num_gens, max_draft_len), dtype=torch.int32, device=device)

    compact_address = None

    def extend(request_ids, tokens, counts, draft_len):
        nonlocal compact_address
        compact_address = tokens.data_ptr()
        torch.cuda._sleep(500_000_000)
        drafts.copy_(tokens[:, :draft_len])
        return match_len, drafts

    # Store only the address from the callback so the compacted tensor dies at return.
    manager = mock.Mock(enable_global_pool=False, extend=extend)
    with torch.cuda.stream(main_stream):
        accepted_tokens = torch.full(
            (num_contexts + num_gens, 2 * max_draft_len), 7, dtype=torch.int32, device=device
        )
        num_accepted_tokens = torch.ones(num_contexts + num_gens, dtype=torch.int32, device=device)
        enhancer._ensure_buffers(num_gens, max_draft_len)
        # Reserve room for both allocations without a cudaMalloc during the pending SA work.
        reserve = torch.empty((2, *compact_shape), dtype=torch.int32, device=device)
        del reserve
        enhancer.extend_and_prepare(
            manager,
            list(range(num_contexts + num_gens)),
            accepted_tokens,
            num_accepted_tokens,
            num_gens,
            num_contexts,
            max_draft_len,
        )

        replacement = torch.empty(compact_shape, dtype=torch.int32, device=device)
        sa_pending = not sa_event.query()
        replacement.fill_(-1)
        sa_event.synchronize()

        assert sa_pending, "SA work completed before the allocator reuse probe"
        assert compact_address is not None
        assert replacement.data_ptr() != compact_address
        reclaimed = torch.empty_like(replacement)
        assert reclaimed.data_ptr() == compact_address
        torch.testing.assert_close(enhancer.sa_draft_tokens, torch.full_like(drafts, 7))
