# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TriAttention draft lifecycle, ordering, admission, and cache resizing."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.memory_buffer_utils import Buffers

from .conftest import make_fake_v2 as _make_fake_v2
from .conftest import make_request as _make_request
from .conftest import make_tri_config as _make_tri_config
from .conftest import make_triattention as _make_triattention
from .conftest import mocked_eviction_internals as _mocked_eviction_internals


@pytest.mark.cpu_only
def test_eviction_hands_back_to_target_when_metadata_upload_fails():
    """Keep target and draft work on the caller stream before manager handoff."""
    tri = _make_triattention(budget=4, beta=4)
    target = tri.kv_cache_manager
    draft = tri.draft_kv_cache_manager = _make_fake_v2(is_draft=True)
    for cache, capacity in ((target, 8), (draft, 9)):
        cache.kv_cache_map[7] = SimpleNamespace(is_active=True, capacity=capacity, history_length=1)
    stream = mock.Mock()
    event = mock.Mock(device=torch.device("cpu"))
    request = _make_request(7, py_prompt_len=1, py_num_compressed_tokens=2)
    with (
        _mocked_eviction_internals(tri) as upload,
        mock.patch.object(torch.cuda, "current_stream", return_value=stream),
    ):
        tri.compaction.last_use = event
        upload.side_effect = RuntimeError("Metadata upload failed")
        with pytest.raises(RuntimeError, match="Metadata upload failed"):
            tri.evict([request])
    assert upload.call_args.args[1] is stream
    event.record.assert_called_once_with(stream)
    target._stream.wait_event.assert_called_once_with(event)
    assert request.py_num_compressed_tokens == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "gate,match",
    [
        ("callsite_dflash", "one-model MTP or EAGLE3"),
        ("union_only_per_head", "eviction_mode='union'"),
    ],
)
def test_speculative_admission_gates_raise(gate, match):
    from tensorrt_llm._torch.pyexecutor._util import validate_kv_cache_compression_compatibility
    from tensorrt_llm.llmapi.llm_args import DFlashDecodingConfig, MTPDecodingConfig

    if gate == "callsite_dflash":
        spec_config = DFlashDecodingConfig(max_draft_len=3)
    else:
        spec_config = MTPDecodingConfig(max_draft_len=1)
    config = _make_tri_config(
        budget=8,
        eviction_mode="per_head" if gate == "union_only_per_head" else "union",
    )

    with (
        mock.patch(
            "tensorrt_llm._torch.pyexecutor._util.is_sm_100f",
            return_value=True,
        ),
        pytest.raises(ValueError, match=match),
    ):
        validate_kv_cache_compression_compatibility(
            config,
            SimpleNamespace(enable_block_reuse=False),
            spec_config,
        )


@pytest.mark.cpu_only
def test_compressed_count_is_monotone_and_tracks_confirmed_length():
    manager = _make_triattention(budget=4, beta=4)
    target = manager.kv_cache_manager
    target._stream = mock.Mock()
    target.pp_layers = [0, 1]
    cache = SimpleNamespace(
        capacity=0,
        history_length=2,
        is_active=True,
        resize=mock.Mock(return_value=True),
    )
    target.kv_cache_map = {7: cache}
    draft_manager = _make_fake_v2(is_draft=True)
    draft_cache = SimpleNamespace(is_active=True, resize=mock.Mock(return_value=True))
    draft_manager.kv_cache_map = {7: draft_cache}
    draft_manager._stream = mock.Mock()
    manager.draft_kv_cache_manager = draft_manager

    request = _make_request(7, py_prompt_len=2, py_num_accepted_draft_tokens=1)
    batch = SimpleNamespace(generation_requests=[request])

    # Every step confirms one sampled token plus one accepted draft token.
    uncompressed = 6
    confirmed = uncompressed
    cache.capacity = confirmed
    previous_count = 0
    eviction_rounds = 0
    with _mocked_eviction_internals(manager) as internals:
        for _ in range(6):
            uncompressed += 2
            confirmed += 2
            draft_cache.capacity = cache.capacity = confirmed

            manager.on_generation_step_end(batch)

            compressed = request.py_num_compressed_tokens
            if compressed > previous_count:
                # An eviction round compacted the cache to prompt + budget.
                eviction_rounds += 1
                confirmed -= compressed - previous_count
                cache.capacity = confirmed
                assert confirmed == 2 + 4
            # The compressed token count equals the uncompressed confirmed logical
            # length minus the physical confirmed length, and never decreases.
            assert compressed == uncompressed - confirmed
            assert compressed >= previous_count
            previous_count = compressed

    assert eviction_rounds == 3
    assert previous_count == 12
    # Each round the draft cache shrinks with the target, and the one
    # executor call runs on the compression manager, which carries both cache
    # managers while handing completion back through the target manager.
    assert draft_cache.resize.call_args_list == [mock.call(6, None)] * eviction_rounds
    assert len(internals.call_args_list) == eviction_rounds
    assert manager.kv_cache_manager is target
    assert manager.draft_kv_cache_manager is draft_manager


@pytest.mark.cpu_only
def test_request_admission_does_not_grow_score_buffer():
    manager = _make_triattention(budget=128, beta=64)
    assert manager._selection_width_capacity == 256
    manager._score_token_capacity = 0
    manager._launch_score = None
    manager.kv_cache_manager = SimpleNamespace(max_seq_len=65536, tokens_per_block=64)

    manager._build_score_runtime = mock.Mock()
    requests = [
        _make_request(1, py_prompt_len=100, py_max_new_tokens=10000),
        _make_request(2, py_prompt_len=700, py_max_new_tokens=10),
        _make_request(3, py_prompt_len=900, py_max_new_tokens=200),
    ]

    for request in requests:
        manager.on_request_init(request)

    manager._build_score_runtime.assert_not_called()

    manager.kv_cache_manager = SimpleNamespace(max_seq_len=1050, tokens_per_block=128)
    manager.on_request_init(_make_request(1, py_prompt_len=850, py_max_new_tokens=200))
    assert manager._selection_width_capacity == 256
    manager._build_score_runtime.assert_not_called()

    # The largest phase offset must still fit the inclusive FP32 integer bound.
    limit = (1 << 24) - (1 << 16)
    manager.kv_cache_manager.max_seq_len = 1 << 24
    for request_id, position in enumerate((limit - 1, limit), start=4):
        manager.on_request_init(
            _make_request(request_id, py_prompt_len=100, py_max_new_tokens=position - 100)
        )
    for position in (limit + 1, (1 << 24) - 1):
        with pytest.raises(ValueError, match="exact-FP32"):
            manager.on_request_init(
                _make_request(6, py_prompt_len=100, py_max_new_tokens=position - 100)
            )
    # Apply max_seq_len before checking the phase range, including the boundary.
    for sequence_limit in (limit - 1, limit):
        manager.kv_cache_manager.max_seq_len = sequence_limit
        manager.on_request_init(_make_request(7, py_prompt_len=100, py_max_new_tokens=1 << 25))
    manager.kv_cache_manager.max_seq_len = limit + 1
    with pytest.raises(ValueError, match="exact-FP32"):
        manager.on_request_init(_make_request(8, py_prompt_len=100, py_max_new_tokens=1 << 25))
    manager._build_score_runtime.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("fail_second", [False, True])
def test_serial_eviction_updates_each_cache_before_the_next_request(fail_second):
    """A later failure cannot hide target/draft compaction already completed."""
    manager = _make_triattention(budget=4, beta=4)
    requests = [_make_request(i, py_prompt_len=2) for i in range(2)]
    target_caches = [
        SimpleNamespace(
            capacity=10, history_length=2, is_active=True, resize=mock.Mock(return_value=True)
        )
        for _ in requests
    ]
    draft_caches = [
        SimpleNamespace(is_active=True, capacity=11, resize=mock.Mock(return_value=True))
        for _ in requests
    ]
    manager.kv_cache_manager.kv_cache_map = dict(enumerate(target_caches))
    manager.draft_kv_cache_manager = _make_fake_v2(is_draft=True)
    manager.draft_kv_cache_manager.kv_cache_map = dict(enumerate(draft_caches))
    manager._unreclaimed_slots = {0: (2, 1), 1: (2, 1)}
    for cache in target_caches:
        cache.capacity += 2
    for cache in draft_caches:
        cache.capacity += 1
    completed = []

    def execute(items, stream, destinations):
        assert destinations == [range(2, 6)]
        request = items[0].request
        assert len(items) == 1
        if request.py_request_id == 1:
            assert requests[0].py_num_compressed_tokens == 4
            target_caches[0].resize.assert_called_once_with(6, None)
            draft_caches[0].resize.assert_called_once_with(7, None)
            if fail_second:
                raise RuntimeError("second request failed")
        completed.append(request.py_request_id)

    manager._score_scratch = torch.empty(1)
    with (
        _mocked_eviction_internals(manager) as internals,
        mock.patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=42)
        ),
        mock.patch.object(Buffers, "_allocate_raw", side_effect=torch.OutOfMemoryError),
        mock.patch.object(Buffers, "_evict_unreserved", return_value=0),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        internals.side_effect = execute
        batch = SimpleNamespace(generation_requests=requests)
        if fail_second:
            with pytest.raises(RuntimeError, match="second request failed"):
                manager.on_generation_step_end(batch)
        else:
            manager.on_generation_step_end(batch)
    assert completed == ([0] if fail_second else [0, 1])
    assert manager._unreclaimed_slots == ({1: (2, 1)} if fail_second else {})
    assert requests[1].py_num_compressed_tokens == (0 if fail_second else 4)
    assert target_caches[1].resize.call_count == (0 if fail_second else 1)
    assert draft_caches[1].resize.call_count == (0 if fail_second else 1)


@pytest.mark.cpu_only
def test_batch_scores_reuse_allocator_and_report_oom():
    """Round allocations bypass driver queries. Only allocation OOM is recovered."""
    from tensorrt_llm.logger import logger

    manager = _make_triattention()
    manager._request_capacity = 2
    manager._score_scratch = torch.empty(16, dtype=torch.float32)
    score_buffer = torch.empty(32, dtype=torch.float32)
    with (
        mock.patch.object(
            Buffers,
            "_allocate_raw",
            side_effect=[
                torch.OutOfMemoryError,
                (score_buffer, None),
                torch.OutOfMemoryError,
                torch.OutOfMemoryError,
                torch.OutOfMemoryError,
                torch.OutOfMemoryError,
                (score_buffer, None),
                torch.OutOfMemoryError,
                RuntimeError("unexpected allocation error"),
            ],
        ) as allocate,
        mock.patch.object(Buffers, "_evict_unreserved", return_value=128) as reclaim,
        mock.patch.object(
            torch.cuda, "is_current_stream_capturing", side_effect=[False, False, False, True]
        ),
        mock.patch.object(logger, "warning_once") as warning,
    ):
        assert manager._batch_score_buffer(2).data_ptr() == score_buffer.data_ptr()
        reclaim.assert_called_once_with(device_index=manager._score_scratch.get_device())
        assert manager._batch_score_buffer(2) is None
        assert allocate.call_count == 4
        assert manager._batch_score_buffer(2) is None
        assert reclaim.call_count == 2
        assert allocate.call_count == 5
        assert manager._batch_score_buffer(2).data_ptr() == score_buffer.data_ptr()
        assert reclaim.call_count == 3
        assert manager._batch_score_buffer(2) is None  # capture
        assert reclaim.call_count == 3
        assert "required bytes: 128" in warning.call_args.args[0]
        with pytest.raises(RuntimeError, match="unexpected allocation error"):
            manager._batch_score_buffer(2)


@pytest.mark.cpu_only
@pytest.mark.parametrize("failed", [None, "target", "draft"])
def test_overlap_resizes_after_accounting_for_each_reservation(failed):
    from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
        update_cache_lengths,
    )

    policy = _make_triattention(budget=4, beta=4)
    target = policy.kv_cache_manager
    draft = policy.draft_kv_cache_manager = _make_fake_v2(is_draft=True)
    target.num_extra_kv_tokens = 2
    target._generation_kv_capacity_headroom = draft._generation_kv_capacity_headroom = 6
    target._inflight_draft_lens = {7: [1], 8: [3]}
    requests = [_make_request(i, py_prompt_len=2) for i in (7, 8)]
    for cache in (target, draft):
        for rid, size in ((7, 14 if cache is target else 16), (8, 18)):
            cache.kv_cache_map[rid] = SimpleNamespace(
                manager=cache, is_active=True, capacity=size, history_length=2
            )
    for cache in (target, draft):
        cache._retained_generation_allocations[7] = 0
        (other,) = policy.collect_eviction_requests(requests, reserved_ids={8})
        assert other.request is requests[1]
        del cache._retained_generation_allocations[7]
    batch = policy.collect_eviction_requests(requests, reserved_ids={7, 8})
    assert [r.source_length for r in batch] == [10, 12]

    def resize(*args):
        assert [req.py_num_compressed_tokens for req in requests] == [4, 3]
        return [True, failed != "target"]

    target.resize_many = mock.Mock(side_effect=resize)
    draft.resize_many = mock.Mock(return_value=[True, failed != "draft"])
    with (
        pytest.raises(RuntimeError, match=f"{failed} KV for request 8") if failed else nullcontext()
    ):
        update_cache_lengths(batch, [range(2, 6), range(2, 9)])
    target.resize_many.assert_called_once_with(
        list(target.kv_cache_map.values()), [10, 15], [None, None]
    )
    if failed == "target":
        draft.resize_many.assert_not_called()
    else:
        draft.resize_many.assert_called_once_with(
            list(draft.kv_cache_map.values()), [12, 15], [None, None]
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("separate_draft", [False, True])
def test_suspended_speculation_excludes_unreclaimed_slots(separate_draft):
    """Two skipped rewinds must not double-count the first reservation."""
    policy = _make_triattention(budget=24, beta=8)
    target = policy.kv_cache_manager
    draft = _make_fake_v2(is_draft=True) if separate_draft else None
    request = _make_request(7, py_prompt_len=8, py_num_compressed_tokens=8)
    caches = [target, draft] if draft else [target]
    for cache in caches:
        cache.max_total_draft_tokens = 5
        cache.num_extra_kv_tokens = 4
        cache._generation_kv_capacity_headroom = 10
        cache.kv_cache_map[7] = SimpleNamespace(is_active=False, capacity=39, history_length=8)
    with mock.patch.object(policy, "_initialize_dense_kv"):
        policy.bind_kv_cache_managers(target, draft)
    for confirmed in (37, 39):
        request.max_beam_num_tokens = confirmed + request.py_num_compressed_tokens + 1
        for cache in caches:
            cache.kv_cache_map[7].capacity += 6 if cache.is_draft else 4
        assert not policy.collect_eviction_requests([request])
    for cache in caches:
        cache.kv_cache_map[7].is_active = True
        cache.kv_cache_map[7].capacity += 7  # One confirmed token and six next-step slots.
    target._inflight_draft_lens[7] = [5]
    (item,) = policy.collect_eviction_requests([request], reserved_ids={7})
    assert item.source_length == 40 and item.target_tail_length == 10
    assert item.draft_tail_length == (10 if draft else 0)
    policy.free_resources(request)
    assert not policy._unreclaimed_slots
