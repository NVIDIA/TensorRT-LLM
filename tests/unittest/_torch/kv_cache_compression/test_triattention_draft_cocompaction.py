# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TriAttention draft lifecycle, ordering, admission, and cache resizing."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.memory_buffer_utils import Buffers

from .conftest import make_fake_v2 as _make_fake_v2
from .conftest import make_request as _make_request
from .conftest import make_tri_config as _make_tri_config
from .conftest import make_triattention as _make_triattention
from .conftest import mocked_eviction_gpu as _mocked_eviction_gpu


@pytest.mark.cpu_only
def test_eviction_hands_back_to_target_when_metadata_upload_fails():
    """Keep target and draft work on the caller stream before manager handoff."""
    from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
        DenseKVCompaction,
        dense_kv,
    )

    event = mock.Mock(device=torch.device("cpu"))
    row = dense_kv._MetadataRow
    host = torch.zeros(len(row) + 2, 9, dtype=torch.int32)
    host[:, 1:] = -1  # Stale values from a larger batch.
    tri = _make_triattention(budget=4, beta=4)
    tri.compaction = moves = DenseKVCompaction.__new__(DenseKVCompaction)
    moves.position_capacity, moves.swa_windows = 4, (2,)
    moves.max_requests_per_round = 8
    moves.host_copy_done = mock.Mock()
    moves.last_use = event
    moves.source_lengths = host[row.SOURCE_LENGTH, :-1]
    moves.metadata_host, moves.metadata_host_np = host, host.numpy()
    moves.metadata_device = metadata_device = mock.Mock()
    manager = tri.kv_cache_manager
    tri.draft_kv_cache_manager = draft_manager = _make_fake_v2(is_draft=True)
    moves.page_tables = []
    for cache in (manager, draft_manager):
        cache.kv_cache_map = {7: SimpleNamespace(is_active=True, capacity=8, history_length=0)}
        moves.page_tables.append(
            SimpleNamespace(
                manager=cache,
                host_rows=host,
                base_rows=mock.sentinel.source,
                block_offsets=host,
                copy_indices=[None, mock.sentinel.index],
                index_scales=cache.index_scales,
                kv_offset=cache.kv_offset,
            )
        )
    draft_manager.kv_cache_map[7].capacity = 9
    compute_stream = mock.Mock()

    # Reject malformed ranges before the first page copy, even with an active draft.
    item = tri.collect_eviction_requests(
        [_make_request(7, py_prompt_len=1, py_num_compressed_tokens=2)]
    )
    for ranges in (
        [],
        [range(-1, 2)],
        [range(1, 7)],
        [range(6, 9)],
        [range(0, 1)],
        [range(0, 3, 2)],
    ):
        with pytest.raises(ValueError):
            moves.prepare_inputs(item, compute_stream, ranges)
    for cache in (item[0].target_cache, item[0].draft_cache):
        cache.history_length = 2  # The retained length fits, but the first write does not.
        with pytest.raises(ValueError, match="committed history"):
            moves.prepare_inputs(item, compute_stream, [range(1, 5)])
        cache.history_length = 0
    manager.index_mapper.gather_k_block_offsets.assert_not_called()
    draft_manager.index_mapper.gather_k_block_offsets.assert_not_called()
    with (
        mock.patch.object(dense_kv, "copy_base_page_rows_to_device") as copy_rows,
        mock.patch.object(dense_kv, "copy_batch_block_offsets_to_device") as expand,
        mock.patch.object(
            dense_kv.cudart,
            "cudaMemcpyAsync",
            side_effect=RuntimeError("Metadata upload failed"),
        ) as upload,
        mock.patch.object(
            torch.cuda, "current_stream", return_value=compute_stream
        ) as current_stream,
    ):
        with pytest.raises(RuntimeError, match="Metadata upload failed"):
            tri.evict([_make_request(7, py_prompt_len=1, py_num_compressed_tokens=2)])

    # Every padded request has zero lengths and an empty move interval.
    assert host[row.LOGICAL_LENGTH].tolist() == [10] + [0] * 8
    assert host[row.SOURCE_LENGTH].tolist() == [8] + [0] * 8
    assert host[row.PREFIX_LENGTH].tolist() == [1] + [0] * 8
    assert host[row.SELECTED_COUNT].tolist() == [4] + [0] * 8
    swa_offsets, swa_destinations = host[dense_kv._SLIDING_ROWS]
    assert swa_destinations.tolist() == [3] + [0] * 8
    assert host[row.DENSE_OFFSETS].tolist() == [0] + [4] * 8
    assert swa_offsets.tolist() == [0] + [2] * 8
    assert host[row.DRAFT_OFFSETS].tolist() == [0] + [5] * 8
    for cache in (manager, draft_manager):
        cache.index_mapper.gather_k_block_offsets.assert_called_once_with(
            cache.host_kv_cache_block_offsets, host, [7], host.shape[-1]
        )
    assert copy_rows.call_count == expand.call_count == 2
    copy_rows.assert_called_with(host, mock.sentinel.source, 1, compute_stream.cuda_stream)
    moves.host_copy_done.record.assert_called_once_with(compute_stream)
    assert upload.call_args.args[:3] == (metadata_device.data_ptr(), host.data_ptr(), host.nbytes)
    assert upload.call_args.args[-1] == compute_stream.cuda_stream
    # One event records the current execution stream. Only the target manager
    # owns the post-round resize/release handoff.
    current_stream.assert_called_once_with(event.device)
    event.record.assert_called_once_with(compute_stream)
    manager._stream.wait_event.assert_called_once_with(event)


@pytest.mark.cpu_only
def test_speculative_modes_are_an_explicit_per_method_allowlist():
    from tensorrt_llm._torch.kv_cache_compression.token_eviction.manager import TokenEvictionManager
    from tensorrt_llm._torch.pyexecutor._util import validate_kv_cache_compression_compatibility
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode as Mode

    assert TokenEvictionManager.supported_speculative_modes == ()
    kv = SimpleNamespace(enable_block_reuse=False)
    union_modes = {Mode.MTP, Mode.MTP_EAGLE_ONE_MODEL, Mode.EAGLE3_ONE_MODEL}
    for policy in ("union", "per_head", "per_layer_perhead"):
        method = _make_triattention(eviction_mode=policy)
        expected = union_modes if policy == "union" else set()
        assert set(method.supported_speculative_modes) == expected
        with mock.patch("tensorrt_llm._torch.pyexecutor._util.is_sm_100f", return_value=True):
            for mode in Mode:
                spec = SimpleNamespace(spec_dec_mode=mode)
                if mode in expected:
                    validate_kv_cache_compression_compatibility(method.config, kv, spec)
                else:
                    with pytest.raises(ValueError, match="speculative decoding"):
                        validate_kv_cache_compression_compatibility(method.config, kv, spec)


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
    with _mocked_eviction_gpu(manager) as stage:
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
    assert len(stage.call_args_list) == eviction_rounds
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

    manager._single_request_scores = torch.empty(1)
    with (
        _mocked_eviction_gpu(manager) as stage,
        mock.patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=42)
        ),
        mock.patch.object(Buffers, "_allocate_raw", side_effect=torch.OutOfMemoryError),
        mock.patch.object(Buffers, "_evict_unreserved", return_value=0),
        mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
    ):
        stage.side_effect = execute
        batch = SimpleNamespace(generation_requests=requests)
        if fail_second:
            with pytest.raises(RuntimeError, match="second request failed"):
                manager.on_generation_step_end(batch)
        else:
            manager.on_generation_step_end(batch)
    assert completed == ([0] if fail_second else [0, 1])
    assert requests[1].py_num_compressed_tokens == (0 if fail_second else 4)
    assert target_caches[1].resize.call_count == (0 if fail_second else 1)
    assert draft_caches[1].resize.call_count == (0 if fail_second else 1)


@pytest.mark.cpu_only
def test_batch_scores_reuse_allocator_and_report_oom():
    """Round allocations bypass driver queries. Only allocation OOM is recovered."""
    from tensorrt_llm.logger import logger

    manager = _make_triattention()
    manager._request_capacity = 2
    manager._single_request_scores = torch.empty(16, dtype=torch.float32)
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
        reclaim.assert_called_once_with(device_index=manager._single_request_scores.get_device())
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
def test_resize_many_preserves_request_order_and_accounts_before_failure(failed):
    from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
        update_cache_lengths,
    )
    from tensorrt_llm._torch.kv_cache_compression.token_eviction.manager import EvictionRequest

    target, draft = mock.Mock(), mock.Mock()
    targets = [SimpleNamespace(manager=target) for _ in range(2)]
    drafts = [SimpleNamespace(manager=draft) for _ in range(2)]
    requests = [_make_request(7, py_prompt_len=2), _make_request(3, py_prompt_len=2)]
    batch = [
        EvictionRequest(requests[0], targets[0], drafts[0], 10, 1, 2),
        EvictionRequest(requests[1], targets[1], drafts[1], 12, 0, 1),
    ]

    def resize_targets(*args):
        assert [req.py_num_compressed_tokens for req in requests] == [4, 3]
        return [True, failed != "target"]

    target.resize_many.side_effect = resize_targets
    draft.resize_many.return_value = [True, failed != "draft"]
    if failed:
        with pytest.raises(RuntimeError, match=f"{failed} KV for request 3"):
            update_cache_lengths(batch, [range(2, 6), range(2, 9)])
    else:
        update_cache_lengths(batch, [range(2, 6), range(2, 9)])
    target.resize_many.assert_called_once_with(targets, [7, 9], [None, None])
    if failed == "target":
        draft.resize_many.assert_not_called()
    else:
        draft.resize_many.assert_called_once_with(drafts, [8, 10], [None, None])


@pytest.mark.cpu_only
def test_overlap_uses_actual_draft_width_per_request():
    manager = _make_triattention(budget=4, beta=4)
    target = manager.kv_cache_manager
    draft = manager.draft_kv_cache_manager = _make_fake_v2(is_draft=True)
    target.num_extra_kv_tokens = 2
    target._generation_kv_capacity_headroom = draft._generation_kv_capacity_headroom = 6
    target._inflight_draft_lens = {7: [1], 8: [3]}
    requests = [_make_request(rid, py_prompt_len=2) for rid in (7, 8)]
    for rid, tail in ((7, 4), (8, 6)):
        target.kv_cache_map[rid] = SimpleNamespace(
            is_active=True, capacity=10 + tail, history_length=2
        )
        draft.kv_cache_map[rid] = SimpleNamespace(is_active=True, capacity=16)
    for cache in (target, draft):
        cache._retained_generation_allocations[7] = 0
        (other,) = manager.collect_eviction_requests(requests, reserved_ids={8})
        assert other.request is requests[1]
        del cache._retained_generation_allocations[7]
    batch = manager.collect_eviction_requests(requests, reserved_ids={7, 8})
    assert [(r.source_length, r.target_tail_length, r.draft_tail_length) for r in batch] == [
        (10, 4, 6),
        (10, 6, 6),
    ]
    draft.kv_cache_map[7].capacity = 9
    with pytest.raises(RuntimeError, match="Invalid draft KV reservation"):
        manager.collect_eviction_requests(requests, reserved_ids={7, 8})


@pytest.mark.cpu_only
@pytest.mark.parametrize("target_width, separate_draft", [(1, True), (5, True), (5, False)])
def test_suspended_speculation_excludes_unreclaimed_slots(target_width, separate_draft):
    """Keep accepted KV and the next allocation through two skipped rewinds."""
    from tensorrt_llm.bindings.internal.batch_manager import CacheType

    manager = _make_triattention(budget=24, beta=8)
    target = manager.kv_cache_manager
    draft = _make_fake_v2(is_draft=True) if separate_draft else None
    caches = [target, draft] if draft else [target]
    request = _make_request(
        7,
        py_prompt_len=8,
        py_num_compressed_tokens=8,
        py_num_accepted_draft_tokens=1,
        py_num_accepted_draft_tokens_indices=[],
        py_rewind_len=target_width - 1,
    )
    batch = SimpleNamespace(generation_requests=[request])
    for cache in caches:
        cache.kv_cache_type = CacheType.SELF
        cache.max_total_draft_tokens = 5
        cache.num_extra_kv_tokens = 4
        cache._generation_kv_capacity_headroom = 10
        cache.kv_cache_map[7] = SimpleNamespace(
            is_active=False, capacity=35 + 4, history_length=8, resize=mock.Mock(return_value=True)
        )
    with mock.patch.object(manager, "_initialize_dense_kv"):
        manager.bind_kv_cache_managers(target, draft)

    with _mocked_eviction_gpu(manager) as stage:
        for confirmed in (37, 39):
            request.max_beam_num_tokens = confirmed + request.py_num_compressed_tokens + 1
            for cache in caches:
                width = 5 if cache.is_draft else target_width
                cache.kv_cache_map[7].capacity += 1 + width
                cache._inflight_draft_lens[7] = [width]
                cache.update_resources(batch)
                assert 7 not in cache._inflight_draft_lens
                cache.kv_cache_map[7].resize.assert_not_called()
            manager.on_generation_step_end(batch)
        stage.assert_not_called()

        # One additional confirmed row and a new six-slot overlap allocation.
        request.max_beam_num_tokens += 1
        for cache in caches:
            cache.kv_cache_map[7].is_active = True
            cache.kv_cache_map[7].capacity += 1 + 6
        target._inflight_draft_lens[7] = [5]
        manager.on_generation_step_begin(SimpleNamespace(generation_requests=[request]))
        manager.on_generation_step_end(batch)
        (item,) = stage.call_args.args[0]
        assert item.source_length == 40
        assert item.target_tail_length == 10
        assert item.draft_tail_length == (10 if separate_draft else 0)
        assert request.py_num_compressed_tokens == 16
        for cache in caches:
            cache.kv_cache_map[7].resize.assert_called_once_with(32 + 10, None)
        assert not manager._unreclaimed_slots


@pytest.mark.cpu_only
@pytest.mark.parametrize("reset", ["free_resources", "on_request_init"])
def test_suspended_slots_do_not_survive_request_reuse(reset):
    manager = _make_triattention(budget=4, beta=4)
    request = _make_request(7, py_prompt_len=2)
    manager._unreclaimed_slots = {7: (4, 0)}
    getattr(manager, reset)(request)
    manager.kv_cache_manager.kv_cache_map[7] = SimpleNamespace(
        is_active=True, capacity=10, history_length=2
    )
    (item,) = manager.collect_eviction_requests([request])
    assert item.source_length == 10
