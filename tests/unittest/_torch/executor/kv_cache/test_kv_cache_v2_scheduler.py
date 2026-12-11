# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tier 1 mock unit tests for KVCacheV2Scheduler.

All KVCacheManagerV2, LlmRequest, and PeftCacheManager objects are mocked.
No GPU required.
"""

import itertools
from unittest.mock import Mock, call, patch

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BlockReusePolicy,
    KVCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import ShortestPrefillFirstOrder
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("admitted", [False, True])
@pytest.mark.parametrize("beam_admitted", [False, True])
def test_generation_admits_decode_before_capacity_growth(
    active: bool, admitted: bool, beam_admitted: bool
) -> None:
    manager = object.__new__(KVCacheManagerV2)
    cache = Mock(is_active=active, capacity=8)
    cache.enter_decode.return_value = admitted
    cache.resume.return_value = admitted
    cache.resize.return_value = True
    manager.kv_cache_map = {1: cache}
    manager._stream = Mock(cuda_stream=123)
    manager._restore_page_index_bufs = Mock()
    manager._ensure_generation_beam_width = Mock(return_value=beam_admitted)
    manager._generation_draft_slots = Mock(return_value=0)
    manager._allocated_draft_lens = {}
    manager._has_cp_helix = False
    manager._fill_fresh_kv_pages = Mock()
    manager._log_window_crossing = Mock()
    req = Mock(py_request_id=1)

    allocated = admitted and beam_admitted
    assert manager.try_allocate_generation(req) == allocated
    admission = call.enter_decode() if active else call.resume(123, is_decoding=True)
    assert cache.mock_calls == [admission] + ([call.resize(9)] if allocated else [])
    if admitted:
        manager._ensure_generation_beam_width.assert_called_once_with(req, cache)
    else:
        manager._ensure_generation_beam_width.assert_not_called()
    if not active and admitted:
        manager._restore_page_index_bufs.assert_called_once_with(1, cache)
    else:
        manager._restore_page_index_bufs.assert_not_called()
    assert manager._allocated_draft_lens == ({1: 0} if allocated else {})


@pytest.mark.parametrize("sparse", [False, True])
def test_resume_restores_page_buffers_and_sparse_metadata_row(sparse: bool) -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager.index_mapper = Mock()
    manager.index_mapper.get_index.return_value = 3
    manager._set_page_index_bufs = Mock()
    manager.sparse_metadata_batch = Mock() if sparse else None
    cache = Mock()

    manager._restore_page_index_bufs(7, cache)

    manager._set_page_index_bufs.assert_called_once_with(7, cache)
    if sparse:
        manager.index_mapper.get_index.assert_called_once_with(7)
        manager.sparse_metadata_batch.add.assert_called_once_with(cache, 3)


@pytest.mark.parametrize("is_draft", [False, True])
def test_sparse_metadata_publishes_after_preparation(is_draft: bool) -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager.impl = Mock()
    order = Mock()
    manager._disagg_receive_ready = {}
    manager.is_draft = is_draft
    manager._stream = Mock(cuda_stream=123)
    manager.sparse_metadata_batch = Mock()
    manager.kv_connector_manager = Mock(capacity_only=False)
    manager._prepare_draft_resources = order.prepare_draft
    manager._run_kv_connector_hooks = order.connector
    order.attach_mock(manager.sparse_metadata_batch.record_read, "record_read")
    order.attach_mock(manager.sparse_metadata_batch.publish, "publish")
    scheduled = Mock(context_requests=[])
    manager.prepare_resources(scheduled)
    prepare = call.prepare_draft(scheduled) if is_draft else call.connector(scheduled)
    assert order.mock_calls == [prepare, call.record_read(123), call.publish(123)]


def test_sparse_metadata_republishes_after_connector_acceptance() -> None:
    manager = object.__new__(KVCacheManagerV2)
    order = Mock()
    manager.is_draft = False
    manager._stream = Mock(cuda_stream=123)
    manager.sparse_metadata_batch = Mock()
    manager.kv_connector_manager = Mock()
    manager._connector_reservations_enabled = Mock(return_value=True)
    manager._accept_connector_prefix_reservations = order.accept
    manager._on_allocation_stream = set()
    order.attach_mock(manager.kv_connector_manager.build_scheduler_output, "report")
    order.attach_mock(manager.sparse_metadata_batch.record_read, "record_read")
    order.attach_mock(manager.sparse_metadata_batch.publish, "publish")
    scheduled = Mock(context_requests=[])
    manager.report_batch_to_connector(scheduled)
    assert order.mock_calls == [
        call.accept(scheduled),
        call.report(scheduled, manager),
        call.record_read(123),
        call.publish(123),
    ]


@pytest.fixture
def sparse_offset_manager() -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager._stream = Mock(cuda_stream=123)
    manager.sparse_metadata_batch = Mock()
    manager._sparse_layer_group_ids = (1, 3)
    manager.max_copy_beam_width = 1
    manager.kv_cache_type = CacheTypeCpp.SELF
    manager.tokens_per_block = 4
    manager.kv_cache_map = {req_id: Mock(is_decoding=True, history_length=8) for req_id in (7, 8)}
    for cache in manager.kv_cache_map.values():
        cache.get_page_storage_snapshot.return_value = Mock(
            cache_levels=[0, 0], eligible_history_blocks=0
        )
    manager._use_per_layer_page_tables = False
    manager._copy_batch_block_offsets_per_layer = Mock()
    manager.index_mapper = Mock()
    manager.index_mapper.get_copy_index.return_value = Mock(shape=(2,))
    manager.host_kv_cache_block_offsets = Mock()
    manager.index_scales = Mock()
    manager.kv_offset = Mock()
    return manager


@pytest.mark.parametrize("per_layer", [False, True])
@pytest.mark.parametrize(
    "cache_levels",
    [pytest.param([0, 0], id="gpu"), pytest.param([None, 0, None], id="invalid-slots")],
)
def test_sparse_gpu_resident_history_uses_dense_attention_offsets(
    sparse_offset_manager: KVCacheManagerV2, cache_levels: list[int | None], per_layer: bool
) -> None:
    manager = sparse_offset_manager
    manager._use_per_layer_page_tables = per_layer
    manager.kv_cache_map[8].get_page_storage_snapshot.return_value.cache_levels = cache_levels
    unscheduled_cache = Mock(is_decoding=True, history_length=8)
    unscheduled_cache.get_page_storage_snapshot.return_value = Mock(cache_levels=[1, 1])
    manager.kv_cache_map[9] = unscheduled_cache
    destination = Mock()
    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2."
        "copy_batch_block_offsets_to_device"
    ) as dense_copy:
        manager.copy_batch_block_offsets(destination, [7, 8], 1, 0, 2)
        if per_layer:
            manager._copy_batch_block_offsets_per_layer.assert_called_once_with(
                destination, [7, 8], manager.index_mapper.get_copy_index.return_value, 0, 2
            )
            dense_copy.assert_not_called()
        else:
            dense_copy.assert_called_once_with(
                manager.host_kv_cache_block_offsets,
                destination,
                manager.index_mapper.get_copy_index.return_value,
                manager.index_scales,
                manager.kv_offset,
                123,
            )
            manager._copy_batch_block_offsets_per_layer.assert_not_called()
    for req_id in (7, 8):
        assert manager.kv_cache_map[req_id].get_page_storage_snapshot.call_args_list == [
            call(1),
            call(3),
        ]
    unscheduled_cache.get_page_storage_snapshot.assert_not_called()
    manager.sparse_metadata_batch.publish.assert_called_once_with(123)


@pytest.mark.parametrize(
    ("cache_levels", "eligible_history_blocks"),
    [
        pytest.param([1, 1], 2, id="host"),
        pytest.param([0, 1], 0, id="host-after-gpu"),
        pytest.param([None, 1], 0, id="host-after-invalid-slot"),
    ],
)
def test_sparse_host_indices_cannot_reach_dense_attention_offsets(
    sparse_offset_manager: KVCacheManagerV2,
    cache_levels: list[int | None],
    eligible_history_blocks: int,
) -> None:
    manager = sparse_offset_manager
    snapshots = {
        1: Mock(cache_levels=[0, 0], eligible_history_blocks=0),
        3: Mock(cache_levels=cache_levels, eligible_history_blocks=eligible_history_blocks),
    }
    manager.kv_cache_map[8].get_page_storage_snapshot.side_effect = snapshots.__getitem__
    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2."
        "copy_batch_block_offsets_to_device"
    ) as dense_copy:
        with pytest.raises(RuntimeError, match="Offloaded sparse history"):
            manager.copy_batch_block_offsets(Mock(), [7, 8], 1, 0, 2)
        dense_copy.assert_not_called()
    manager._copy_batch_block_offsets_per_layer.assert_not_called()
    manager.sparse_metadata_batch.publish.assert_called_once_with(123)


def test_sparse_dense_offsets_check_residency_after_publication(
    sparse_offset_manager: KVCacheManagerV2,
) -> None:
    manager = sparse_offset_manager
    snapshot = manager.kv_cache_map[8].get_page_storage_snapshot.return_value

    def offload_history(stream: int) -> None:
        snapshot.cache_levels = [1, 1]
        snapshot.eligible_history_blocks = 2

    manager.sparse_metadata_batch.publish.side_effect = offload_history
    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2."
        "copy_batch_block_offsets_to_device"
    ) as dense_copy:
        with pytest.raises(RuntimeError, match="Offloaded sparse history"):
            manager.copy_batch_block_offsets(Mock(), [7, 8], 1, 0, 2)
        dense_copy.assert_not_called()
    manager._copy_batch_block_offsets_per_layer.assert_not_called()
    manager.sparse_metadata_batch.publish.assert_called_once_with(123)


def test_sparse_publication_failure_stops_metadata_preparation() -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager._stream = Mock(cuda_stream=123)
    manager.sparse_metadata_batch = Mock()
    manager.sparse_metadata_batch.publish.side_effect = RuntimeError("upload failed")
    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2."
        "copy_batch_block_offsets_to_device"
    ) as dense_copy:
        with pytest.raises(RuntimeError, match="upload failed"):
            manager.copy_batch_block_offsets(Mock(), [7], 1, 0, 1)
        dense_copy.assert_not_called()


def test_dense_metadata_preparation_uses_existing_offsets() -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager._stream = Mock(cuda_stream=123)
    manager.max_copy_beam_width = 1
    manager.kv_cache_type = CacheTypeCpp.SELF
    manager._use_per_layer_page_tables = False
    manager.index_mapper = Mock()
    manager.index_mapper.get_copy_index.return_value = Mock(shape=(1,))
    manager.host_kv_cache_block_offsets = Mock()
    manager.index_scales = Mock()
    manager.kv_offset = Mock()
    destination = Mock()
    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2."
        "copy_batch_block_offsets_to_device"
    ) as dense_copy:
        manager.copy_batch_block_offsets(destination, [7], 1, 0, 1)
        dense_copy.assert_called_once_with(
            manager.host_kv_cache_block_offsets,
            destination,
            manager.index_mapper.get_copy_index.return_value,
            manager.index_scales,
            manager.kv_offset,
            123,
        )


def test_sparse_index_slot_release_detaches_batch_before_reuse() -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager.is_draft = False
    manager._stream = Mock(cuda_stream=123)
    manager.max_beam_width = 2
    manager.num_pools = 1
    manager._early_freed_index_requests = set()
    cache = Mock(beam_width=1)
    manager.kv_cache_map = {7: cache}
    manager.sparse_metadata_batch = Mock()
    manager.index_mapper = Mock()
    order = Mock()
    order.attach_mock(manager.sparse_metadata_batch.record_read, "record_read")
    order.attach_mock(manager.sparse_metadata_batch.remove, "remove")
    order.attach_mock(cache.set_base_page_index_buf, "detach_buffer")
    order.attach_mock(manager.index_mapper.remove_sequence, "release_slot")
    manager.release_index_slot(7)
    assert order.mock_calls == [
        call.record_read(123),
        call.remove(cache),
        call.detach_buffer(0, 0, None),
        call.release_slot(7),
    ]
    assert manager._early_freed_index_requests == {7}


# ---------------------------------------------------------------------------
# State value constants
# ---------------------------------------------------------------------------
ENCODER_INIT = LlmRequestState.ENCODER_INIT.value  # 1
DISAGG_GEN_INIT = LlmRequestState.DISAGG_GENERATION_INIT.value  # 8
DISAGG_GEN_TRANS_IN_PROGRESS = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value  # 9
CONTEXT_INIT = LlmRequestState.CONTEXT_INIT.value  # 10
GEN_IN_PROGRESS = LlmRequestState.GENERATION_IN_PROGRESS.value  # 13
GEN_TO_COMPLETE = LlmRequestState.GENERATION_TO_COMPLETE.value  # 14
DISAGG_CTX_TRANS_IN_PROGRESS = LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS.value  # 21
DISAGG_CTX_COMPLETE = LlmRequestState.DISAGG_CONTEXT_COMPLETE.value  # 22


# ---------------------------------------------------------------------------
# Mock factories
# ---------------------------------------------------------------------------
def make_gen_request(
    request_id, beam_width=1, num_draft_tokens=0, lora_task_id=None, is_first_context_chunk=False
):
    req = Mock()
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = GEN_IN_PROGRESS
    req.get_beam_width_by_iter.return_value = beam_width
    req.num_draft_tokens = num_draft_tokens
    req.has_draft_tokens = num_draft_tokens > 0
    req.py_draft_tokens = [0] * num_draft_tokens if num_draft_tokens > 0 else []
    req.lora_task_id = lora_task_id
    req.is_context_init_state = False
    req.is_generation_in_progress_state = True
    req.is_generation_to_complete_state = False
    req.is_first_context_chunk = is_first_context_chunk
    req.py_encoder_output_ready_event = None
    req.py_multimodal_data = None
    return req


def make_ctx_request(
    request_id: int,
    context_remaining_length: int,
    prompt_len: int | None = None,
    num_draft_tokens: int = 0,
    is_first_context_chunk: bool = True,
    is_last_context_chunk: bool = True,
    lora_task_id: int | None = None,
    encoder_output_len: int | None = None,
) -> Mock:
    req = Mock()
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = CONTEXT_INIT
    req.context_remaining_length = context_remaining_length
    req.prompt_len = prompt_len or context_remaining_length
    req.context_current_position = 0
    req.py_connector_served_position = 0
    req.expect_snapshot_points = []
    req.num_draft_tokens = num_draft_tokens
    req.has_draft_tokens = num_draft_tokens > 0
    req.py_draft_tokens = [0] * num_draft_tokens if num_draft_tokens > 0 else []
    req.is_first_context_chunk = is_first_context_chunk
    req.is_last_context_chunk = is_last_context_chunk
    req.context_chunk_size = 0
    req.lora_task_id = lora_task_id
    req.is_context_init_state = True
    req.is_generation_in_progress_state = False
    req.encoder_output_len = encoder_output_len
    req.py_encoder_output_ready_event = None
    req.py_skip_cross_kv_projection = False
    # The scheduler reads these with getattr defaults, so a bare Mock would answer
    # with a truthy Mock: no pipeline stage reuse cap and no stage reservation.
    req.py_pp_reuse_cap = None
    req.py_pp_reserved_depth = None
    return req


def make_encoder_request(request_id, encoder_output_len, lora_task_id=None):
    req = Mock()
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = ENCODER_INIT
    req.encoder_output_len = encoder_output_len
    req.lora_task_id = lora_task_id
    req.is_context_init_state = False
    req.is_generation_in_progress_state = False
    req.is_first_context_chunk = True
    return req


def make_disagg_request(
    request_id,
    context_remaining_length=100,
    lora_task_id=None,
    num_draft_tokens=0,
    prompt_len=None,
):
    req = Mock()
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = DISAGG_GEN_INIT
    req.context_remaining_length = context_remaining_length
    req.prompt_len = prompt_len if prompt_len is not None else context_remaining_length
    req.is_context_init_state = False
    req.is_generation_in_progress_state = False
    req.is_first_context_chunk = True
    req.lora_task_id = lora_task_id
    req.num_draft_tokens = num_draft_tokens
    req.has_draft_tokens = num_draft_tokens > 0
    req.py_draft_tokens = [0] * num_draft_tokens if num_draft_tokens > 0 else []
    return req


def make_filtered_request(request_id, state_value=0):
    req = Mock()
    req.request_id = request_id
    req.py_request_id = request_id
    req.state_value = state_value
    req.is_context_init_state = False
    req.is_generation_in_progress_state = False
    req.is_first_context_chunk = True
    req.py_draft_tokens = None
    return req


class _KVCacheMap(dict):
    """Dict that auto-creates active mock KV cache entries on first access.

    This mirrors real KVCacheManagerV2 behaviour where every scheduled request
    has a kv_cache entry. Tests that need a suspended entry can explicitly set
    ``kv_cache_map[req_id].is_active = False``.
    """

    def __missing__(self, key):
        entry = Mock()
        entry.is_active = True
        self[key] = entry
        return entry


def make_kv_cache_manager(
    tokens_per_block=64,
    prepare_context_fn=None,
    resize_context_fn=None,
    prepare_disagg_gen_init_fn=None,
    try_allocate_generation_fn=None,
    can_evict=False,
    enable_joint_kv_cache_reuse=False,
    enable_block_reuse=False,
    block_reuse_policy=BlockReusePolicy.PER_REQUEST,
    first_new_block_fn=None,
    is_vswa=False,
    has_cache_tier_below_gpu=True,
):
    mgr = Mock()
    mgr.kv_connector_manager = None
    mgr.tokens_per_block = tokens_per_block
    # A real policy, not an auto-created Mock attribute: the prefix-aware skip
    # is gated on ALL_REUSABLE (see _skip_pays_off_under_reuse_policy).
    mgr.block_reuse_policy = block_reuse_policy
    mgr.enable_partial_reuse = True
    mgr.enable_joint_kv_cache_reuse = enable_joint_kv_cache_reuse
    mgr.enable_block_reuse = enable_block_reuse
    mgr.num_extra_kv_tokens = 0
    # Real scalars, not auto-created Mocks: tests bind the real
    # prepare_context/_prepare_connector_prefix_reservation onto this mock,
    # and both feed _spec_recompute_tail/is_draft into the reuse-claim cap.
    mgr._spec_recompute_tail = 0
    mgr.is_draft = False
    mgr.can_evict = can_evict
    mgr._has_cp_helix = False
    mgr.is_vswa = is_vswa
    # Default: no request contributes a full new block, so the prefix-aware
    # skip never fires and tests that don't care about it are unaffected.
    mgr.probe_first_new_block_key.side_effect = first_new_block_fn or (lambda req: None)
    mgr.kv_cache_map = _KVCacheMap()
    mgr.prepare_context.side_effect = prepare_context_fn or (lambda req, reuse_limit=None: True)
    mgr.prepare_context_cache.side_effect = lambda req, reuse_limit=None: 0
    # The backoff lives in KVCacheManagerV2; the scheduler only clips the two
    # already-backed-off probe depths against each other.
    mgr.reuse_match_backoff = 0
    mgr.probe_context_reuse.side_effect = lambda req: None
    mgr.resize_context.side_effect = resize_context_fn or (lambda req, n: True)
    mgr.try_allocate_draft_context.side_effect = lambda req, n: True
    mgr.prepare_disagg_gen_init.side_effect = prepare_disagg_gen_init_fn or (lambda req: True)
    mgr.try_allocate_generation.side_effect = try_allocate_generation_fn or (lambda req: True)
    # An unpaired draft pool is created-and-resumed through this during
    # admission; a real manager answers False when either step fails.
    mgr.admit_mirror.side_effect = lambda req: True
    mgr._resume_and_restore.return_value = True
    # Side-effect-free previews used by the blocked-pending-context fast path.
    # ``has_active_cache`` uses a containment check so it does not trip the
    # auto-creating map; ``mirror_admission_certainly_blocked`` defaults to
    # False (its one-sided "don't know" answer), under which the fast path
    # never fires and every other test sees today's full scheduling path.
    mgr.has_active_cache.side_effect = lambda req: (
        req.py_request_id in mgr.kv_cache_map and mgr.kv_cache_map[req.py_request_id].is_active
    )
    mgr.mirror_admission_certainly_blocked.side_effect = lambda req: False

    def create_kv_cache(request_id, *_args, **_kwargs):
        kv_cache = Mock(capacity=0)
        kv_cache.resize.return_value = True
        mgr.kv_cache_map[request_id] = kv_cache
        return kv_cache

    mgr._create_kv_cache.side_effect = create_kv_cache

    def suspend_request(req):
        if can_evict:
            mgr.kv_cache_map[req.py_request_id].is_active = False

    mgr.suspend_request.side_effect = suspend_request
    mgr.is_request_active.side_effect = lambda req_id: mgr.kv_cache_map[req_id].is_active
    # The default here has a cache tier below GPU, which leaves preemption off.
    mgr.has_cache_tier_below_gpu = has_cache_tier_below_gpu

    def preempt_request(req):
        """Release the pages now, as the real one does with no connector.

        Going through `free_resources` is what makes the release observable.
        """
        mgr.free_resources(req)
        return True

    mgr.preempt_request.side_effect = preempt_request
    # A bare Mock would answer truthily and suppress every stall check.
    mgr.has_pending_preemption.return_value = False
    return mgr


def defer_preemption(mgr, *request_ids):
    """Make *mgr* hold back the preemption of each id, as a connector save does.

    Nothing is released, and `has_pending_preemption` stays true until the
    returned set is cleared, which stands in for the executor completing it.
    """
    deferred = set(request_ids)

    def preempt_request(req):
        if req.py_request_id in deferred:
            return False
        mgr.free_resources(req)
        return True

    mgr.preempt_request.side_effect = preempt_request
    mgr.has_pending_preemption.side_effect = lambda: bool(deferred)
    return deferred


def make_peft_cache_manager(max_device_pages, pages_per_task=1):
    mgr = Mock()
    mgr.max_device_pages = max_device_pages
    mgr.determine_num_pages.return_value = pages_per_task
    return mgr


def make_scheduler(
    kv_cache_manager: Mock,
    max_batch_size: int = 100,
    max_num_tokens: int | None = 1024,
    ctx_chunk_config: tuple | None = None,
    peft_cache_manager: Mock | None = None,
    scheduler_capacity: int | None = None,
    no_schedule_until_state: LlmRequestState | None = None,
    no_schedule_after_state: LlmRequestState | None = None,
    draft_kv_cache_manager: Mock | None = None,
    cross_kv_cache_manager: Mock | None = None,
    enable_prefix_aware_scheduling: bool = True,
    enable_recompute_pause: bool = True,
) -> object:
    """Create KVCacheV2Scheduler, patching isinstance check for mock mgr."""
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

    with patch(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2",
        new=type(kv_cache_manager),
    ):
        kwargs = {}
        if no_schedule_until_state is not None:
            kwargs["no_schedule_until_state"] = no_schedule_until_state
        if no_schedule_after_state is not None:
            kwargs["no_schedule_after_state"] = no_schedule_after_state
        if draft_kv_cache_manager is not None:
            kwargs["draft_kv_cache_manager"] = draft_kv_cache_manager
        if cross_kv_cache_manager is not None:
            kwargs["cross_kv_cache_manager"] = cross_kv_cache_manager
        return KVCacheV2Scheduler(
            max_batch_size=max_batch_size,
            max_num_tokens=max_num_tokens,
            kv_cache_manager=kv_cache_manager,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            ctx_chunk_config=ctx_chunk_config,
            peft_cache_manager=peft_cache_manager,
            scheduler_capacity=scheduler_capacity,
            enable_prefix_aware_scheduling=enable_prefix_aware_scheduling,
            enable_recompute_pause=enable_recompute_pause,
            **kwargs,
        )


def make_encoder_scheduler(kv_cache_manager, cross_kv_cache_manager=None, **kwargs):
    """Scheduler with state range widened to include ENCODER_INIT (matches
    C++ trtEncoderModel pattern).

    Encoder-decoder runtime requires a cross_kv_cache_manager for the later
    decoder-context cross-KV step. By default we wire a fresh mock cross
    manager that succeeds; tests that exercise misconfiguration pass an
    explicit ``None`` through ``make_scheduler`` directly.
    """
    if cross_kv_cache_manager is None:
        cross_kv_cache_manager = make_kv_cache_manager()
    return make_scheduler(
        kv_cache_manager,
        no_schedule_until_state=LlmRequestState.ENCODER_INIT,
        cross_kv_cache_manager=cross_kv_cache_manager,
        **kwargs,
    )


def make_not_ready_event():
    event = Mock()
    event.query.return_value = False
    return event


def ids(reqs):
    return [r.request_id for r in reqs]


# ===========================================================================
# Construction & Configuration
# ===========================================================================


class TestConstruction:
    def test_valid_construction(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr)
        assert sched.max_num_tokens == 1024
        assert sched.max_num_requests == 100

    def test_reject_non_v2_manager(self):
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

        with pytest.raises(AssertionError, match="KVCacheManagerV2"):
            KVCacheV2Scheduler(
                max_batch_size=10,
                max_num_tokens=100,
                kv_cache_manager=Mock(),  # not KVCacheManagerV2
                scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            )

    def test_scheduler_capacity_overrides(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=100, scheduler_capacity=5)
        assert sched.max_num_requests == 5

    def test_chunk_unit_no_alignment(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, ctx_chunk_config=(None, 100))
        # chunk_unit_size is used as-is, no alignment to tokens_per_block
        assert sched.chunk_unit_size == 100

    def test_chunk_unit_already_aligned(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, ctx_chunk_config=(None, 128))
        assert sched.chunk_unit_size == 128

    def test_max_num_tokens_none(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=None)
        assert sched.max_num_tokens is None


# ===========================================================================
# Token Budget Limits
# ===========================================================================


class TestTokenBudget:
    def test_gen_budget_exhausted(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=3)
        reqs = [make_gen_request(i) for i in range(5)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 3
        assert ids(out.generation_requests) == [0, 1, 2]

    def test_ctx_budget_exhausted(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_ctx_request(0, context_remaining_length=200)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0

    def test_encoder_budget_exhausted(self):
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_num_tokens=100)
        reqs = [make_encoder_request(0, encoder_output_len=200)]
        out = sched.schedule_request(reqs, set())
        assert len(out.encoder_requests) == 0

    def test_gen_with_draft_tokens(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=5)
        reqs = [
            make_gen_request(0, num_draft_tokens=3),  # 1+3=4
            make_gen_request(1, num_draft_tokens=3),  # 1+3=4, total 8>5
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1
        assert out.generation_requests[0].request_id == 0

    def test_ctx_with_draft_no_chunk(self):
        """Context(80) + draft(5) = 85, fits in budget=100."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_ctx_request(0, context_remaining_length=80, num_draft_tokens=5)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 1

    def test_mixed_gen_ctx_budget(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=110)
        reqs = [
            make_gen_request(0),  # 1
            make_ctx_request(1, context_remaining_length=100),  # 100
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1
        assert len(out.context_requests) == 1

    def test_unlimited_budget(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=None)
        reqs = [make_gen_request(i) for i in range(10)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 10

    def test_budget_exactly_full(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=3)
        reqs = [make_gen_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 3

    def test_batch_size_limit(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=2)
        reqs = [make_gen_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 2

    def test_combined_batch_and_budget(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=3, max_num_tokens=2)
        reqs = [make_gen_request(i) for i in range(5)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 2  # budget limit first


# ===========================================================================
# Draft Token Budget Interaction (Non-Chunked)
# ===========================================================================


class TestDraftTokenBudget:
    def test_ctx_fits_draft_exceeds_budget(self):
        """ctx(80) fits in budget=100, but 80+30=110 > 100.
        V2 scheduler checks ctx+draft as a single unit, so this breaks.
        """
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=100)
        req = make_ctx_request(0, context_remaining_length=80, num_draft_tokens=30)
        out = sched.schedule_request([req], set())
        assert len(out.context_requests) == 0

    def test_ctx_fits_exactly_draft_pushes_over(self):
        """ctx(100) fits in budget=100, but 100+5=105 > 100.
        V2 scheduler checks ctx+draft as a single unit, so this breaks.
        """
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=100)
        req = make_ctx_request(0, context_remaining_length=100, num_draft_tokens=5)
        out = sched.schedule_request([req], set())
        assert len(out.context_requests) == 0

    def test_ctx_plus_draft_fits_exactly(self):
        """ctx(80) + draft(20) = 100 == budget. Should schedule with all drafts."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=100)
        req = make_ctx_request(0, context_remaining_length=80, num_draft_tokens=20)
        out = sched.schedule_request([req], set())
        assert len(out.context_requests) == 1

    def test_ctx_alone_exceeds_budget(self):
        """ctx(200) > budget=100. Should break."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        req = make_ctx_request(0, context_remaining_length=200, num_draft_tokens=5)
        out = sched.schedule_request([req], set())
        assert len(out.context_requests) == 0

    def test_gen_with_draft_exceeds_budget(self):
        """gen(beam=1, draft=5) → 1+5=6 > budget=3. Break."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=3)
        req = make_gen_request(0, num_draft_tokens=5)
        out = sched.schedule_request([req], set())
        assert len(out.generation_requests) == 0


# ===========================================================================
# KV Cache Allocation Failures
# ===========================================================================


class TestKVCacheFailuresGen:
    """Generation KV failures."""

    def test_gen_alloc_succeeds(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 3

    def test_gen_alloc_fails_no_victim(self):
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] <= 1  # first succeeds, second fails

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        # gen0 ok, gen1 fails, gen2 is first-chunk ctx (not evictable)
        reqs = [
            make_gen_request(0),
            make_gen_request(1),
            make_ctx_request(2, context_remaining_length=10),  # first chunk, not evictable
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1
        assert out.generation_requests[0].request_id == 0

    def test_gen_alloc_fails_evict_succeeds(self):
        """gen fails, started req at tail, retry succeeds after eviction."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            # First call (gen0): success
            # Second call (gen1): fail
            # Third call (gen1 retry after evict): success
            return call_count[0] != 2

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)  # started, at tail → evictable
        reqs = [make_gen_request(0), make_gen_request(1), victim]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 1]
        assert ids(out.paused_requests) == [99]
        mgr.suspend_request.assert_called_once_with(victim)

    def test_gen_alloc_fails_evict_insufficient(self):
        """gen fails, evict victim, retry still fails → self-evict."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] <= 1  # only first succeeds

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)
        reqs = [make_gen_request(0), make_gen_request(1), victim]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]
        # gen99 evicted as victim for gen1; gen1 self-evicts after
        assert set(ids(out.paused_requests)) == {1, 99}

    def test_secondary_tier_recompute_pause_retries_immediately(self):
        """Full teardown is retried without conservatively waiting one pass."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            # gen0 succeeds, then gen1 succeeds only on the immediate retry
            # after its ordinary victim is upgraded to full recompute teardown.
            return call_count[0] in (1, 4)

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn, can_evict=True)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)
        reqs = [make_gen_request(0), make_gen_request(1), victim]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 1]
        assert ids(out.paused_requests) == []
        assert ids(out.recompute_paused_requests) == [99]
        assert call_count[0] == 4
        mgr.free_resources.assert_called_once_with(victim)

    def test_recompute_pause_gate_stops_destructive_fallback(self):
        """Disabling recompute pause keeps ordinary suspension as the last fallback."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] == 1

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn, can_evict=True)
        sched = make_scheduler(
            mgr,
            max_num_tokens=100,
            enable_recompute_pause=False,
        )
        victim = make_gen_request(99)

        out = sched.schedule_request(
            [make_gen_request(0), make_gen_request(1), victim],
            set(),
        )

        assert ids(out.generation_requests) == [0]
        assert set(ids(out.paused_requests)) == {1, 99}
        assert out.recompute_paused_requests == []
        assert call_count[0] == 3
        mgr.free_resources.assert_not_called()

    def test_recompute_pause_skips_multimodal_victim(self):
        """Released MM inputs cannot be reconstructed by destructive pause."""
        freed_request_ids = set()

        def alloc_fn(req):
            return 1 in freed_request_ids

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        mgr.free_resources.side_effect = lambda req: freed_request_ids.add(req.request_id)
        sched = make_scheduler(mgr, max_num_tokens=100)
        current = make_gen_request(0)
        victim = make_gen_request(1)
        # Post-prefill cleanup has already removed the Python payload and
        # encoder state but preserves the dict as the durable MM identity.
        victim.py_multimodal_data = {}
        mgr.kv_cache_map[victim.py_request_id].is_active = False

        out = sched.schedule_request([current, victim], set())

        assert out.generation_requests == []
        assert ids(out.paused_requests) == [0]
        assert out.recompute_paused_requests == []
        mgr.free_resources.assert_not_called()

    def test_recompute_pause_skips_generation_to_complete_victim(self):
        """A finalizing request cannot be replayed by destructive pause."""
        mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: False)
        sched = make_scheduler(mgr, max_num_tokens=100)
        current = make_gen_request(0)
        current.is_generation_to_complete_state = False
        victim = make_gen_request(1)
        victim.state_value = GEN_TO_COMPLETE
        victim.is_generation_to_complete_state = True
        mgr.kv_cache_map[victim.py_request_id].is_active = False

        out = sched.schedule_request([current, victim], set())

        assert out.generation_requests == []
        assert ids(out.paused_requests) == [0]
        assert out.recompute_paused_requests == []
        mgr.free_resources.assert_not_called()

    def test_recompute_frontier_survives_ordinary_frontier_shrink(self):
        """Recompute still sees a suspended tail after ordinary eviction skips it."""
        attempts = {}
        freed_request_ids = set()

        def alloc_fn(req):
            request_id = req.request_id
            attempts[request_id] = attempts.get(request_id, 0) + 1
            if request_id == 0:
                return attempts[request_id] == 2
            if request_id == 1:
                return 3 in freed_request_ids
            raise AssertionError(f"Evicted request {request_id} was revisited")

        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=alloc_fn,
            can_evict=True,
        )
        mgr.free_resources.side_effect = lambda req: freed_request_ids.add(req.request_id)
        sched = make_scheduler(mgr, max_num_tokens=100)

        current = make_gen_request(0)
        next_request = make_gen_request(1)
        active_victim = make_gen_request(2)
        suspended_tail = make_gen_request(3)
        mgr.kv_cache_map[suspended_tail.py_request_id].is_active = False

        out = sched.schedule_request(
            [current, next_request, active_victim, suspended_tail],
            set(),
        )

        assert ids(out.generation_requests) == [0, 1]
        assert ids(out.paused_requests) == [2]
        assert ids(out.recompute_paused_requests) == [3]
        mgr.suspend_request.assert_called_once_with(active_victim)
        mgr.free_resources.assert_called_once_with(suspended_tail)

    def test_recompute_frontier_falls_back_to_evicted_victim(self):
        """Secondary-tier fallback sees an evicted victim outside the frontier."""
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import _RecomputePauseState

        victim = make_gen_request(0)
        current = make_gen_request(1)
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: True,
            can_evict=True,
        )
        mgr.kv_cache_map[victim.py_request_id].is_active = False
        sched = make_scheduler(mgr, max_num_tokens=100)
        evicted = [victim]
        recompute_paused = []
        recompute_pause_state = _RecomputePauseState(frontier=1)

        req_it_end, success = sched._try_recompute_pause_for_gen(
            current,
            [victim, current],
            req_it=1,
            req_it_end=1,
            recompute_pause_state=recompute_pause_state,
            evicted=evicted,
            recompute_paused=recompute_paused,
            inflight_request_ids=set(),
        )

        assert success
        assert req_it_end == 1
        assert evicted == []
        assert recompute_paused == [victim]
        assert recompute_pause_state.frontier == 0
        assert recompute_pause_state.victim_indices == {0}
        mgr.free_resources.assert_called_once_with(victim)
        mgr.try_allocate_generation.assert_called_once_with(current)

    def test_recompute_pause_does_not_shrink_scheduling_range(self):
        """Only the recompute victim is skipped; later work stays eligible."""
        freed_request_ids = set()

        def alloc_fn(req):
            if req.request_id != 0:
                raise AssertionError(f"Recompute victim {req.request_id} was revisited")
            return 1 in freed_request_ids

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        mgr.free_resources.side_effect = lambda req: freed_request_ids.add(req.request_id)
        sched = make_scheduler(mgr, max_num_tokens=100)

        current = make_gen_request(0)
        suspended_victim = make_gen_request(1)
        trailing_context = make_ctx_request(2, context_remaining_length=10)
        mgr.kv_cache_map[suspended_victim.py_request_id].is_active = False

        out = sched.schedule_request(
            [current, suspended_victim, trailing_context],
            set(),
        )

        assert ids(out.generation_requests) == [0]
        assert ids(out.paused_requests) == []
        assert ids(out.recompute_paused_requests) == [1]
        assert ids(out.context_requests) == [2]
        assert [call.args[0].request_id for call in mgr.try_allocate_generation.call_args_list] == [
            0,
            0,
        ]
        mgr.free_resources.assert_called_once_with(suspended_victim)

    def test_multiple_evictions_needed(self):
        """gen fails, 2 victims needed to free enough space."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            # gen0: ok(1), gen1: fail(2), retry: fail(3), retry2: ok(4)
            return call_count[0] not in (2, 3)

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        v1 = make_gen_request(98)
        v2 = make_gen_request(99)
        reqs = [make_gen_request(0), make_gen_request(1), v1, v2]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 1]
        assert len(out.paused_requests) == 2

    def test_gen_fail_does_not_break_immediately(self):
        """[gen1_ok, gen2_fail(no victim)] → gen1 scheduled, gen2 causes break."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] <= 1

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(0), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]

    def test_generation_admission_rolls_back_target_when_draft_fails(self):
        """The draft pool mirrors the target pool, so a draft-side failure is
        an ordinary KV shortage: roll the target growth back and run the same
        last-resort self-suspend used for target-pool pressure."""
        mgr = make_kv_cache_manager(enable_joint_kv_cache_reuse=True)
        draft_mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: False)
        sched = make_scheduler(
            mgr,
            max_num_tokens=100,
            draft_kv_cache_manager=draft_mgr,
        )
        req = make_gen_request(0)

        out = sched.schedule_request([req], set())

        assert ids(out.paused_requests) == [0]
        mgr.try_allocate_generation.assert_called_once_with(req)
        draft_mgr.try_allocate_generation.assert_called_once_with(req)
        mgr.revert_allocate_generation.assert_called_once_with(req)
        mgr.suspend_request.assert_called_once_with(req)
        draft_mgr.suspend_request.assert_called_once_with(req)

    def test_suspended_request_not_evictable(self):
        """A started request with suspended (inactive) KV cache is not a valid victim."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] <= 1  # only first succeeds

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)
        # Mark victim's KV cache as suspended (inactive)
        mgr.kv_cache_map[victim.py_request_id].is_active = False
        reqs = [make_gen_request(0), make_gen_request(1), victim]
        out = sched.schedule_request(reqs, set())
        # gen0 succeeds, gen1 fails, victim is not evictable (suspended)
        # → gen1 self-evicts, victim is not in paused list from eviction
        assert ids(out.generation_requests) == [0]
        assert 99 not in ids(out.paused_requests)


class TestUnpairedDraftAdmission:
    """A draft pool the scheduler suspends but never used to re-admit.

    ``_joint_draft_manager`` is None whenever joint KV cache reuse is off, and
    for a hidden-state drafter it always is: ``draft_prompt_lookahead`` is
    unestablished there, so ``_joint_reuse_supported`` refuses the pairing.
    ``_suspend_request`` nonetheless suspends that pool on every eviction,
    because it keys on ``draft_kv_cache_manager`` rather than on the pairing.

    The asymmetry is the whole defect: nothing brought the mirror up, so it
    reached the draft manager's ``prepare_resources`` suspended, and the only
    thing that method can do there is raise -- the target is already prepared
    and the request is already in the batch. These tests hold the admission on
    the scheduler side, where a refusal is still a rollback.

    "Admission", not "resume", because a mirror is equally unusable when it has
    never been created: a fresh ``_KVCache`` is born SUSPENDED, so a
    first-sight request's mirror needs its first resume just as much as an
    evicted one does, and that resume can be refused under pool pressure.
    """

    def test_generation_admission_admits_an_unpaired_draft_mirror(self):
        mgr = make_kv_cache_manager()  # joint reuse off
        draft_mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100, draft_kv_cache_manager=draft_mgr)
        req = make_gen_request(0)

        out = sched.schedule_request([req], set())

        assert ids(out.generation_requests) == [0]
        draft_mgr.admit_mirror.assert_called_once_with(req)
        # An unpaired pool still sizes itself in prepare_resources, not here.
        draft_mgr.try_allocate_generation.assert_not_called()

    def test_a_refused_unpaired_admission_rolls_the_target_back(self):
        """The refusal has to look like any other KV shortage, not like a crash."""
        mgr = make_kv_cache_manager()
        draft_mgr = make_kv_cache_manager()
        draft_mgr.admit_mirror.side_effect = lambda req: False
        sched = make_scheduler(mgr, max_num_tokens=100, draft_kv_cache_manager=draft_mgr)
        req = make_gen_request(0)

        out = sched.schedule_request([req], set())

        assert ids(out.generation_requests) == []
        mgr.try_allocate_generation.assert_called_once_with(req)
        mgr.revert_allocate_generation.assert_called_once_with(req)

    def test_context_admission_admits_an_unpaired_draft_mirror(self):
        mgr = make_kv_cache_manager()
        draft_mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000, draft_kv_cache_manager=draft_mgr)
        req = make_ctx_request(0, context_remaining_length=100)

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        draft_mgr.admit_mirror.assert_called_once_with(req)

    def test_a_refused_unpaired_admission_keeps_the_context_request_unscheduled(self):
        """The forward is what must not happen: an inactive mirror's page table
        is stale, and the draft writes context K/V straight through it."""
        mgr = make_kv_cache_manager()
        draft_mgr = make_kv_cache_manager()
        draft_mgr.admit_mirror.side_effect = lambda req: False
        sched = make_scheduler(mgr, max_num_tokens=1000, draft_kv_cache_manager=draft_mgr)
        req = make_ctx_request(0, context_remaining_length=100)

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == []
        # Refused before the pool was grown for a chunk that will not run.
        mgr.resize_context.assert_not_called()

    def test_a_refused_admission_mid_chunking_suspends_the_target_cache(self):
        """A non-first chunk reaches the admission with an ACTIVE target cache
        (prepare_context just resumed it). Returning SKIP with that cache
        active would pin its pages while the request waits on the draft pool,
        and under pressure the requests whose completion would drain that pool
        can then no longer grow their own target KV. Mirror the joint branch:
        suspend both pools and let the retry resume them."""
        mgr = make_kv_cache_manager()
        draft_mgr = make_kv_cache_manager()
        draft_mgr.admit_mirror.side_effect = lambda req: False
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            ctx_chunk_config=(None, 64),
            draft_kv_cache_manager=draft_mgr,
        )
        req = make_ctx_request(0, context_remaining_length=100, is_first_context_chunk=False)

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == []
        mgr.suspend_request.assert_called_once_with(req)
        draft_mgr.suspend_request.assert_called_once_with(req)

    def test_a_refused_admission_on_a_first_chunk_is_rolled_back_not_suspended(self):
        """First chunks are freed by _try_schedule_context (suspension alone
        cannot release prefix-reuse holds when the last cache tier is full),
        so the pair-preparation must not also suspend them."""
        mgr = make_kv_cache_manager()
        draft_mgr = make_kv_cache_manager()
        draft_mgr.admit_mirror.side_effect = lambda req: False
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            ctx_chunk_config=(None, 64),
            draft_kv_cache_manager=draft_mgr,
        )
        req = make_ctx_request(0, context_remaining_length=100)
        # A real prepare_context creates the kv_cache entry; the mocked one
        # does not, so seed it for the rollback's membership check.
        mgr.kv_cache_map[req.py_request_id]

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == []
        mgr.suspend_request.assert_not_called()
        mgr.free_resources.assert_called_once_with(req)

    def test_a_joint_draft_pool_is_left_to_its_own_admission(self):
        """Pairing already resumes the draft cache inside its own calls; going
        through the unpaired path as well would resume it twice."""
        mgr = make_kv_cache_manager(enable_joint_kv_cache_reuse=True)
        draft_mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100, draft_kv_cache_manager=draft_mgr)
        req = make_gen_request(0)

        out = sched.schedule_request([req], set())

        assert ids(out.generation_requests) == [0]
        draft_mgr.admit_mirror.assert_not_called()
        draft_mgr.try_allocate_generation.assert_called_once_with(req)


class TestKVCacheFailuresCtx:
    """Context KV failures (non-chunked)."""

    def test_ctx_prepare_fails(self):
        mgr = make_kv_cache_manager(prepare_context_fn=lambda req: False)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_ctx_request(0, context_remaining_length=100)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0

    def test_ctx_resize_fails_continue(self):
        """resize fails → ctx skipped (continue), not break."""
        mgr = make_kv_cache_manager(resize_context_fn=lambda req, n: False)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [
            make_ctx_request(0, context_remaining_length=1000),
            make_gen_request(1),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        # Gen after failed ctx should still be scheduled
        assert len(out.generation_requests) == 1

    def test_ctx_resize_fail_then_gen_succeeds(self):
        mgr = make_kv_cache_manager(resize_context_fn=lambda req, n: False)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_ctx_request(0, 500), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        assert ids(out.generation_requests) == [1]

    def test_ctx_resize_fail_then_smaller_ctx(self):
        call_count = [0]

        def resize_fn(req, n, history_length=None):
            call_count[0] += 1
            return call_count[0] > 1  # first fails, second succeeds

        mgr = make_kv_cache_manager(resize_context_fn=resize_fn)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [
            make_ctx_request(0, context_remaining_length=1000),
            make_ctx_request(1, context_remaining_length=100),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [1]

    def test_zero_waste_failed_ctx_budget(self):
        """Failed ctx doesn't consume budget — next ctx gets full budget."""
        call_count = [0]

        def resize_fn(req, n):
            call_count[0] += 1
            return call_count[0] > 1

        mgr = make_kv_cache_manager(resize_context_fn=resize_fn)
        sched = make_scheduler(mgr, max_num_tokens=500)
        reqs = [
            make_ctx_request(0, context_remaining_length=400),
            make_ctx_request(1, context_remaining_length=500),  # needs full 500
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [1]

    def test_draft_reuse_uses_common_prefix_before_budgeting(self):
        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            enable_joint_kv_cache_reuse=True,
        )
        draft_mgr = make_kv_cache_manager(tokens_per_block=64)
        # The draft matches further, so the target claim is capped to it and
        # the draft is re-claimed at the target's shorter match.
        draft_mgr.prepare_context_cache.side_effect = [256, 129]
        mgr.prepare_context_cache.side_effect = [129]

        sched = make_scheduler(
            mgr,
            # The 500-token prompt cannot fit without applying the common
            # 129-token reusable prefix before budget accounting.
            max_num_tokens=400,
            draft_kv_cache_manager=draft_mgr,
        )
        req = make_ctx_request(0, context_remaining_length=500)

        # Stands in for the C++ setPrepopulatedPromptLen: advances the cursor
        # and shortens the remaining context the budget is charged for.
        def apply_prepopulated(reuse, tokens_per_block):
            del tokens_per_block
            req.context_current_position = reuse
            req.context_remaining_length = req.prompt_len - reuse

        req.set_prepopulated_prompt_len.side_effect = apply_prepopulated

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_current_position == 129
        mgr.prepare_context_cache.assert_called_once_with(req, 256)
        assert [c.args for c in draft_mgr.prepare_context_cache.call_args_list] == [
            (req, None),
            (req, 129),
        ]
        draft_mgr.free_resources.assert_called_once_with(req)
        mgr.free_resources.assert_not_called()
        mgr.resize_context.assert_called_once_with(req, 371)
        draft_mgr.try_allocate_draft_context.assert_called_once_with(req, 371)

    @pytest.mark.parametrize(
        ("draft_probe", "target_probe", "expected"),
        [
            pytest.param(253, 509, 253, id="draft_binds"),
            pytest.param(509, 197, 197, id="target_binds"),
            pytest.param(509, 507, 507, id="target_binds_by_two"),
            pytest.param(0, 509, 0, id="zero_match"),
        ],
    )
    def test_pools_are_paired_on_one_depth_before_either_claims(
        self, draft_probe, target_probe, expected
    ):
        """Both pools claim the minimum of their backed-off probe depths.

        Pairing up front rather than claim-then-reconcile keeps the mismatch path
        -- free the draft pages, re-claim shallower -- off the common case.
        """
        mgr = make_kv_cache_manager(tokens_per_block=64, enable_joint_kv_cache_reuse=True)
        draft_mgr = make_kv_cache_manager(tokens_per_block=64)
        draft_mgr.probe_context_reuse.side_effect = lambda req: draft_probe
        mgr.probe_context_reuse.side_effect = lambda req: target_probe
        draft_mgr.prepare_context_cache.side_effect = [expected]
        mgr.prepare_context_cache.side_effect = [expected]

        req = make_ctx_request(0, context_remaining_length=600, prompt_len=600)
        req.context_chunk_size = 600

        def apply_prepopulated(reuse, tokens_per_block):
            del tokens_per_block
            req.context_current_position = reuse
            req.context_remaining_length = req.prompt_len - reuse

        req.set_prepopulated_prompt_len.side_effect = apply_prepopulated

        sched = make_scheduler(mgr, max_num_tokens=2000, draft_kv_cache_manager=draft_mgr)
        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert draft_mgr.prepare_context_cache.call_args_list == [call(req, expected)]
        mgr.prepare_context_cache.assert_called_once_with(req, expected)
        draft_mgr.free_resources.assert_not_called()

    def test_paired_reuse_falls_back_to_zero_when_pools_disagree(self):
        mgr = make_kv_cache_manager(
            tokens_per_block=32,
            enable_joint_kv_cache_reuse=True,
        )
        draft_mgr = make_kv_cache_manager(tokens_per_block=32)
        # Draft claims 97, target only reaches 65, and the draft re-claim at
        # 65 falls to 49 -- both pools then drop to no reuse.
        mgr.prepare_context_cache.side_effect = [65, 0]
        draft_mgr.prepare_context_cache.side_effect = [97, 49, 0]
        req = make_ctx_request(0, context_remaining_length=500, prompt_len=500)
        req.context_chunk_size = 500

        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            draft_kv_cache_manager=draft_mgr,
        )

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert mgr.prepare_context_cache.call_args_list[-1].args == (req, 0)
        assert draft_mgr.prepare_context_cache.call_args_list[-1].args == (req, 0)
        mgr.free_resources.assert_called_once_with(req)
        assert draft_mgr.free_resources.call_count == 2
        assert req.context_current_position == 0
        mgr.resize_context.assert_called_once_with(req, 500)
        draft_mgr.try_allocate_draft_context.assert_called_once_with(req, 500)

    def test_reentry_with_a_shallower_match_rewinds_the_shared_cursor(self):
        """A retried first chunk must not keep a prefix it no longer matches.

        setPrepopulatedPromptLen only moves the cursor forward, so a request
        whose earlier attempt finalized a deeper prefix would otherwise start
        prefill past positions that nothing ever computed.
        """
        mgr = make_kv_cache_manager(tokens_per_block=32, enable_joint_kv_cache_reuse=True)
        draft_mgr = make_kv_cache_manager(tokens_per_block=32)
        req = make_ctx_request(0, context_remaining_length=500, prompt_len=500)
        req.context_chunk_size = 500
        # An earlier attempt reused 64 tokens, then dropped both caches after
        # an admission failure. This time neither pool matches anything.
        req.context_current_position = 64

        sched = make_scheduler(mgr, max_num_tokens=1000, draft_kv_cache_manager=draft_mgr)
        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_current_position == 0

    def test_draft_context_failure_rolls_back_target(self):
        mgr = make_kv_cache_manager(enable_joint_kv_cache_reuse=True)
        draft_mgr = make_kv_cache_manager()
        draft_mgr.try_allocate_draft_context.side_effect = lambda req, n: False
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            draft_kv_cache_manager=draft_mgr,
        )
        reqs = [make_ctx_request(0, 500), make_gen_request(1)]

        out = sched.schedule_request(reqs, set())

        assert ids(out.generation_requests) == [1]
        assert not out.context_requests
        mgr.resize_context.assert_called_once_with(reqs[0], 500)
        mgr.suspend_request.assert_called_once_with(reqs[0])
        draft_mgr.suspend_request.assert_called_once_with(reqs[0])
        draft_mgr.try_allocate_draft_context.assert_called_once_with(reqs[0], 500)
        mgr.revert_allocate_context.assert_called_once_with(reqs[0])


class TestKVCacheFailuresCtxChunked:
    """Context KV failures (chunked)."""

    def test_chunked_prepare_fails(self):
        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            prepare_context_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000, ctx_chunk_config=(None, 64))
        reqs = [make_ctx_request(0, context_remaining_length=500)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0

    @pytest.mark.parametrize("ctx_chunk_config", [None, (None, 64)], ids=["full", "chunked"])
    def test_context_resize_failure_releases_caches_and_rewinds(
        self, ctx_chunk_config: tuple | None
    ) -> None:
        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            resize_context_fn=lambda req, n: False,
        )
        draft_mgr = make_kv_cache_manager()
        cross_mgr = make_kv_cache_manager()
        managers = (mgr, draft_mgr, cross_mgr)
        for manager in managers:
            manager.kv_cache_map[0] = Mock(is_active=False)
            manager.free_resources.side_effect = (
                lambda req, manager=manager: manager.kv_cache_map.pop(req.py_request_id)
            )
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            ctx_chunk_config=ctx_chunk_config,
            draft_kv_cache_manager=draft_mgr,
            cross_kv_cache_manager=cross_mgr,
        )
        req = make_ctx_request(0, context_remaining_length=256, prompt_len=512)
        req.context_current_position = 256
        req.context_chunk_size = 128
        req.estimated_reusable_tokens = 256
        req.py_ctx_pre_resize_cap = 64

        out = sched.schedule_request([req], set())

        assert len(out.context_requests) == 0
        for manager in managers:
            manager.free_resources.assert_called_once_with(req)
            assert not manager.kv_cache_map
        req.set_prepopulated_prompt_len.assert_called_once_with(0, 64)
        assert req.context_current_position == 0
        assert req.context_chunk_size == req.prompt_len
        assert req.estimated_reusable_tokens == 0
        assert req.py_ctx_pre_resize_cap is None

    def test_chunked_fail_then_gen(self):
        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            resize_context_fn=lambda req, n: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000, ctx_chunk_config=(None, 64))
        reqs = [make_ctx_request(0, 500), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        assert ids(out.generation_requests) == [1]


# ===========================================================================
# Eviction (MAX_UTILIZATION)
# ===========================================================================


class TestEviction:
    def test_evict_gen_from_tail(self):
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1  # first fails, retry succeeds

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)  # gen in progress → evictable
        reqs = [make_gen_request(0), victim]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]
        assert ids(out.paused_requests) == [99]

    def test_evict_nonfirst_ctx_chunk(self):
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        # Non-first ctx chunk is evictable (is_context_init_state=True, is_first=False)
        victim = make_ctx_request(99, context_remaining_length=100, is_first_context_chunk=False)
        reqs = [make_gen_request(0), victim]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]
        assert ids(out.paused_requests) == [99]

    def test_first_chunk_ctx_not_evictable(self):
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_ctx_request(99, context_remaining_length=100, is_first_context_chunk=True)
        reqs = [make_gen_request(0), victim]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0
        # gen0 self-evicts; break stops loop before ctx99
        assert ids(out.paused_requests) == [0]
        assert len(out.context_requests) == 0

    def test_evicted_in_paused_requests(self):
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)
        reqs = [make_gen_request(0), victim]
        out = sched.schedule_request(reqs, set())
        assert victim in out.paused_requests

    def test_suspend_called_on_victim(self):
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(99)
        reqs = [make_gen_request(0), victim]
        sched.schedule_request(reqs, set())
        mgr.suspend_request.assert_called_once_with(victim)

    def test_eviction_clears_request_runtime_state(self):
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=100)
        req = make_gen_request(0)
        req.py_batch_idx = 7
        out = sched.schedule_request([req], set())
        assert ids(out.paused_requests) == [0]
        assert req.py_batch_idx is None

    def test_unknown_state_not_evictable(self):
        """UNKNOWN state at tail is not evictable; gen0 self-evicts."""
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=100)
        tail = make_filtered_request(99, state_value=0)
        reqs = [make_gen_request(0), tail]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0
        # gen0 self-evicts; UNKNOWN-state tail is neither evicted nor scheduled
        assert ids(out.paused_requests) == [0]

    def test_multiple_evictions_order(self):
        """victim2 evicted first (tail), retry fail, victim1 evicted, retry success."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            # gen0: fail(1), retry after v2: fail(2), retry after v1: ok(3)
            return call_count[0] == 3

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        v1 = make_gen_request(98)
        v2 = make_gen_request(99)
        reqs = [make_gen_request(0), v1, v2]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]
        assert len(out.paused_requests) == 2
        # v2 evicted first (higher index), then v1
        assert v2 in out.paused_requests
        assert v1 in out.paused_requests

    def test_req_it_end_shrinks_after_eviction(self):
        """After eviction, requests beyond victim index not visited."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1

        mgr = make_kv_cache_manager(try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        victim = make_gen_request(5)  # at index 1, evictable
        # index 2: first-chunk ctx is NOT evictable, so eviction search
        # skips it and finds victim at index 1 instead.
        gen_after = make_ctx_request(6, context_remaining_length=100, is_first_context_chunk=True)
        reqs = [make_gen_request(0), victim, gen_after]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]
        assert ids(out.paused_requests) == [5]

    def test_self_eviction_on_alloc_fail(self):
        """Gen request self-evicts when alloc fails and no victims exist."""
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=100)
        # Only one gen req — alloc fails, no victims → self-evicts
        reqs = [make_gen_request(0)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0
        assert ids(out.paused_requests) == [0]

    def test_self_eviction_no_started_in_range(self):
        """Gen self-evicts when all behind it are first-chunk ctx (not evictable)."""
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=200)
        reqs = [
            make_gen_request(0),
            make_ctx_request(1, 50, is_first_context_chunk=True),
            make_ctx_request(2, 50, is_first_context_chunk=True),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0
        # gen0 self-evicts; break stops loop before ctx1, ctx2
        assert ids(out.paused_requests) == [0]
        assert len(out.context_requests) == 0


# ===========================================================================
# Preemption (context side, no cache tier below GPU)
# ===========================================================================


def _out_of_pages_for(request_id):
    """resize_context that only fails for *request_id*."""
    return lambda req, n: req.py_request_id != request_id


# Request lists for the eligibility table below; one case needs the cache map.


def _blocked_and_victim(mgr):
    """A first chunk out of pages, behind a victim nothing disqualifies."""
    return [make_ctx_request(0, 100), make_ctx_request(99, 100, is_first_context_chunk=False)]


def _generation_then_blocked_context(mgr):
    """gen0 commits in phase 1, then ctx1 runs out of pages."""
    return [make_gen_request(0), make_ctx_request(1, 100)]


def _only_the_request_that_ran_out(mgr):
    return [make_ctx_request(0, 100, is_first_context_chunk=False)]


def _blocked_first_chunk_and_suspended(mgr):
    """A first chunk holds no pages worth taking; a suspended one frees nothing."""
    suspended = make_ctx_request(99, 100, is_first_context_chunk=False)
    mgr.kv_cache_map[suspended.py_request_id].is_active = False
    return [
        make_ctx_request(0, 100),
        make_ctx_request(98, 100, is_first_context_chunk=True),
        suspended,
    ]


#: What the executor passes to reset_for_recompute. Its choice, not the
#: scheduler's, so the exact value does not matter here.
UNBOUNDED_MAX_INPUT_LEN = 0x7FFFFFFF


class TestContextPreemption:
    """Releasing a started request's pages when suspension cannot help.

    With GPU as the last cache level a suspended page stays HELD and
    unevictable, so suspension frees nothing. These tests cover the fallback
    that gives the pages up instead.
    """

    def test_out_of_pages_preempts_started_request(self):
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)
        reqs = [make_ctx_request(0, 100), victim]

        out = sched.schedule_request(reqs, set())

        mgr.preempt_request.assert_called_once_with(victim)
        assert ids(out.recompute_paused_requests) == [99]
        # Deferred to the next iteration: a failed resize leaves the first
        # chunk suspended, so the retry has to go back through
        # prepare_context.
        assert len(out.context_requests) == 0

    def test_released_victim_is_left_for_the_executor_to_reset(self):
        """The rest of the teardown belongs to the recompute-pause path."""
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)
        victim.py_batch_idx = 7

        out = sched.schedule_request([make_ctx_request(0, 100), victim], set())

        victim.pause.assert_not_called()
        victim.reset_for_recompute.assert_not_called()
        assert ids(out.recompute_paused_requests) == [99]
        assert victim.py_batch_idx is None

    def test_preemption_releases_the_draft_pool_too(self):
        """The draft pool mirrors the target, so a half-released victim leaks."""
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        draft_mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000, draft_kv_cache_manager=draft_mgr)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        out = sched.schedule_request([make_ctx_request(0, 100), victim], set())

        mgr.preempt_request.assert_called_once_with(victim)
        draft_mgr.free_resources.assert_called_once_with(victim)
        assert ids(out.recompute_paused_requests) == [99]

    def test_blocked_request_is_admitted_after_the_executor_recomputes(self):
        """The whole handoff, not just the scheduler's half of it.

        A preemption is only worth anything if the blocked request gets in on a
        later pass, and that depends on the executor freeing the victim and
        resetting it for recompute in between.
        """
        out_of_pages = {0}

        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: req.py_request_id not in out_of_pages,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        blocked = make_ctx_request(0, 100)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        first = sched.schedule_request([blocked, victim], set())
        assert ids(first.context_requests) == []
        assert ids(first.recompute_paused_requests) == [99]

        # Stand in for the executor: free the victim's resources, reset it for
        # recompute, and let the pages it gave up satisfy the blocked request.
        for req in first.recompute_paused_requests:
            mgr.free_resources(req)
            req.reset_for_recompute(UNBOUNDED_MAX_INPUT_LEN)
            req.is_first_context_chunk = True
        out_of_pages.clear()

        second = sched.schedule_request([blocked, victim], set())

        assert 0 in ids(second.context_requests)
        victim.reset_for_recompute.assert_called_once()

    @pytest.mark.parametrize(
        ("manager", "scheduler", "build_requests", "inflight", "expected"),
        [
            pytest.param(
                {},
                {"enable_recompute_pause": False},
                _blocked_and_victim,
                set(),
                {},
                id="a_disagg_generation_worker_received_its_context_kv",
            ),
            pytest.param(
                {"has_cache_tier_below_gpu": True},
                {},
                _blocked_and_victim,
                set(),
                # Skipped rather than released: suspension keeps the pages.
                {"context_requests": [99]},
                id="a_cache_tier_exists_below_gpu",
            ),
            pytest.param(
                {"resize_context_fn": _out_of_pages_for(1)},
                {},
                _generation_then_blocked_context,
                set(),
                # Taking gen0's pages would undo a phase this pass committed.
                {"generation_requests": [0]},
                id="the_candidate_was_scheduled_earlier_in_this_pass",
            ),
            pytest.param(
                {"resize_context_fn": lambda req, n: False},
                {},
                _only_the_request_that_ran_out,
                set(),
                {},
                id="the_candidate_is_the_request_that_ran_out",
            ),
            pytest.param(
                {},
                {},
                _blocked_and_victim,
                {99},
                {},
                id="the_candidate_has_a_transfer_in_flight",
            ),
            pytest.param(
                {},
                {},
                _blocked_first_chunk_and_suspended,
                set(),
                {},
                id="the_candidates_are_a_first_chunk_and_a_suspended_request",
            ),
        ],
    )
    def test_what_disqualifies_a_preemption_victim(
        self, manager, scheduler, build_requests, inflight, expected
    ):
        """Every row withdraws one eligibility condition from the preempting pass.

        `test_out_of_pages_preempts_started_request` is the control.
        """
        mgr = make_kv_cache_manager(
            **{
                "resize_context_fn": _out_of_pages_for(0),
                "has_cache_tier_below_gpu": False,
                **manager,
            }
        )
        sched = make_scheduler(mgr, max_num_tokens=1000, **scheduler)

        out = sched.schedule_request(build_requests(mgr), inflight)

        mgr.preempt_request.assert_not_called()
        for attribute, request_ids in expected.items():
            assert ids(getattr(out, attribute)) == request_ids

    def test_freed_pages_are_reserved_for_the_request_that_preempted(self):
        """No later context request may spend them first."""
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        blocked = make_ctx_request(0, 100)
        # Fits in what the preemption releases, and is only behind `blocked`
        # in arrival order.
        later = make_ctx_request(1, 10)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        out = sched.schedule_request([blocked, later, victim], set())

        assert ids(out.recompute_paused_requests) == [99]
        assert ids(out.context_requests) == []

    def test_a_failed_preemption_still_lets_the_pass_continue(self):
        """With nothing to give up there is no capacity to reserve."""
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        # Only first chunks, so there is no preemption victim among them.
        reqs = [make_ctx_request(0, 100), make_ctx_request(1, 10)]

        out = sched.schedule_request(reqs, set())

        mgr.preempt_request.assert_not_called()
        assert ids(out.context_requests) == [1]

    def test_generation_scheduled_before_a_preemption_is_unaffected(self):
        """Phase 1 has already committed, so ending phase 2 costs it nothing."""
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(1),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        blocked = make_ctx_request(1, 100)
        later = make_ctx_request(2, 10)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        out = sched.schedule_request([make_gen_request(0), blocked, later, victim], set())

        assert ids(out.generation_requests) == [0]
        assert ids(out.recompute_paused_requests) == [99]
        assert ids(out.context_requests) == []

    def test_chunked_context_out_of_pages_preempts(self):
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, 64),
        )
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        out = sched.schedule_request([make_ctx_request(0, 500), victim], set())

        mgr.preempt_request.assert_called_once_with(victim)
        assert ids(out.recompute_paused_requests) == [99]


# ===========================================================================
# Deadlock detection
# ===========================================================================


class TestPreemptionDefersToConnectorSaves:
    """No page is freed while a connector save is still reading it.

    A freed page is allocated by the next request and overwritten, and a save
    reading it mid-transfer publishes those bytes under the victim's hash, so
    an unrelated request's KV is served as a prefix hit. Both allocation paths
    therefore release through `KVCacheManagerV2.preempt_request`, which parks
    the victim until the save retires.
    """

    @staticmethod
    def _blocked_by_a_suspended_victim(victim_id=1):
        """A generation request that only fits once *victim_id* gives up its pages."""
        freed = set()
        mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: victim_id in freed)
        mgr.free_resources.side_effect = lambda req: freed.add(req.py_request_id)
        return mgr

    def test_generation_path_holds_the_pages_a_save_is_reading(self):
        mgr = self._blocked_by_a_suspended_victim()
        defer_preemption(mgr, 1)
        sched = make_scheduler(mgr, max_num_tokens=100)
        current = make_gen_request(0)
        victim = make_gen_request(1)
        mgr.kv_cache_map[victim.py_request_id].is_active = False

        out = sched.schedule_request([current, victim], set())

        mgr.preempt_request.assert_called_once_with(victim)
        mgr.free_resources.assert_not_called()
        # Parked, so it belongs to no output list.
        assert out.recompute_paused_requests == []
        assert victim not in out.paused_requests
        assert out.generation_requests == []

    def test_context_path_holds_the_pages_a_save_is_reading(self):
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0),
            has_cache_tier_below_gpu=False,
        )
        defer_preemption(mgr, 99)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)

        out = sched.schedule_request([make_ctx_request(0, 100), victim], set())

        mgr.preempt_request.assert_called_once_with(victim)
        mgr.free_resources.assert_not_called()
        assert out.recompute_paused_requests == []
        assert victim not in out.paused_requests

    def test_a_deferred_victim_leaves_the_evicted_list(self):
        """`pause` would overwrite the state that parks it.

        A victim suspended earlier in the pass sits on `evicted`, which the
        executor pauses. A parked request keeps the state `preempt_request`
        left it in until the release completes, so it goes on no list at all.
        """
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import _RecomputePauseState

        victim = make_gen_request(0)
        current = make_gen_request(1)
        mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: True, can_evict=True)
        mgr.kv_cache_map[victim.py_request_id].is_active = False
        defer_preemption(mgr, 0)
        sched = make_scheduler(mgr, max_num_tokens=100)
        evicted = [victim]
        recompute_paused = []

        req_it_end, success = sched._try_recompute_pause_for_gen(
            current,
            [victim, current],
            req_it=1,
            req_it_end=1,
            recompute_pause_state=_RecomputePauseState(frontier=1),
            evicted=evicted,
            recompute_paused=recompute_paused,
            inflight_request_ids=set(),
        )

        assert not success
        assert req_it_end == 1
        assert evicted == []
        assert recompute_paused == []
        mgr.free_resources.assert_not_called()

    def test_one_victim_drains_at_a_time(self):
        """A deferral stops the search rather than taking a second victim.

        Giving up another request's cache buys nothing while the first
        victim's pages are already promised to this allocation.
        """
        mgr = self._blocked_by_a_suspended_victim(victim_id=2)
        defer_preemption(mgr, 1, 2)
        sched = make_scheduler(mgr, max_num_tokens=100)
        current = make_gen_request(0)
        first = make_gen_request(1)
        second = make_gen_request(2)
        for victim in (first, second):
            mgr.kv_cache_map[victim.py_request_id].is_active = False

        sched.schedule_request([current, first, second], set())

        assert [call.args[0].py_request_id for call in mgr.preempt_request.call_args_list] == [2]

    def test_the_pages_are_released_once_the_save_retires(self):
        """The victim is a victim again next pass, and this time it gives them up."""
        mgr = self._blocked_by_a_suspended_victim()
        deferred = defer_preemption(mgr, 1)
        sched = make_scheduler(mgr, max_num_tokens=100)
        current = make_gen_request(0)
        victim = make_gen_request(1)
        mgr.kv_cache_map[victim.py_request_id].is_active = False

        sched.schedule_request([current, victim], set())
        mgr.free_resources.assert_not_called()

        # The connector reports the save retired, which is what
        # PyExecutor._resume_preempted_request acts on.
        deferred.clear()
        out = sched.schedule_request([current, victim], set())

        mgr.free_resources.assert_called_once_with(victim)
        assert ids(out.recompute_paused_requests) == [1]
        assert ids(out.generation_requests) == [0]

    def test_a_deferred_preemption_is_not_a_stall(self):
        """Those pages are coming, so the pass that waits for them is progress."""
        mgr = self._blocked_by_a_suspended_victim()
        defer_preemption(mgr, 1)
        sched = make_scheduler(mgr, max_num_tokens=100)
        sched._DEADLOCK_STALL_ITERS = 3
        victim = make_gen_request(1)
        mgr.kv_cache_map[victim.py_request_id].is_active = False
        reqs = [make_gen_request(0), victim]

        for _ in range(10):
            sched.schedule_request(reqs, set())


class TestDeadlockDetection:
    """The scheduler must fail loudly rather than spin scheduling nothing.

    A stalled pass costs a couple of milliseconds, so an undetected stall
    burns a job's whole wall clock.
    """

    def test_raises_after_repeated_stalls_with_context_candidates(self):
        """A prefill-only worker has no generation requests to count."""
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        reqs = [make_ctx_request(0, 100, is_first_context_chunk=False)]

        for _ in range(2):
            sched.schedule_request(reqs, set())
        with pytest.raises(RuntimeError, match="V2 scheduler deadlock"):
            sched.schedule_request(reqs, set())

    def test_raises_after_repeated_stalls_with_generation_candidates(self):
        mgr = make_kv_cache_manager(try_allocate_generation_fn=lambda req: False, can_evict=True)
        sched = make_scheduler(mgr, max_num_tokens=100)
        sched._DEADLOCK_STALL_ITERS = 3
        # Self-eviction suspends it on the first pass, which counts as
        # progress. Afterwards it is inactive and nothing can be reclaimed.
        reqs = [make_gen_request(0)]

        for _ in range(3):
            sched.schedule_request(reqs, set())
        with pytest.raises(RuntimeError, match="V2 scheduler deadlock"):
            sched.schedule_request(reqs, set())

    def test_transient_stall_does_not_raise(self):
        """One bad iteration is normal; the counter has to reset."""
        fail = [True]

        def resize_fn(req, n):
            return not fail[0]

        mgr = make_kv_cache_manager(resize_context_fn=resize_fn, has_cache_tier_below_gpu=False)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        reqs = [make_ctx_request(0, 100, is_first_context_chunk=False)]

        for _ in range(10):
            sched.schedule_request(reqs, set())
            fail[0] = not fail[0]

    def test_idle_scheduler_never_raises(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 2

        for _ in range(5):
            out = sched.schedule_request([], set())
            assert len(out.context_requests) == 0

    def test_all_candidates_inflight_never_raises(self):
        """Requests in the PP pipeline are progressing, just not here."""
        mgr = make_kv_cache_manager(resize_context_fn=lambda req, n: False)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 2
        reqs = [make_ctx_request(0, 100)]

        for _ in range(5):
            sched.schedule_request(reqs, {0})

    @pytest.mark.parametrize(
        "holder_state",
        [DISAGG_CTX_TRANS_IN_PROGRESS, DISAGG_CTX_COMPLETE, DISAGG_GEN_TRANS_IN_PROGRESS],
    )
    def test_a_pending_transfer_holding_pages_is_not_a_deadlock(self, holder_state):
        """A context server's pool can be full of sends that have not landed.

        Those requests are past the schedulable states, so they never reach
        the scheduled lists, and the context requests they block cannot
        allocate. The transfer's own timeout covers a send that never lands.
        """
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        reqs = [
            make_ctx_request(0, 100, is_first_context_chunk=False),
            make_filtered_request(1, state_value=holder_state),
        ]

        for _ in range(sched._DEADLOCK_STALL_ITERS + 2):
            sched.schedule_request(reqs, set())

        assert sched._stalled_schedules == 0

    def test_a_deadlock_behind_a_finished_transfer_is_still_reported(self):
        """The reprieve lasts only as long as the transfer does."""
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)
        sending = make_filtered_request(1, state_value=DISAGG_CTX_TRANS_IN_PROGRESS)

        for _ in range(5):
            sched.schedule_request([blocked, sending], set())

        # The send landed and the executor reaped it, but the pool is still
        # full, so the stall is now the scheduler's to report.
        for _ in range(sched._DEADLOCK_STALL_ITERS - 1):
            sched.schedule_request([blocked], set())
        with pytest.raises(RuntimeError, match="V2 scheduler deadlock"):
            sched.schedule_request([blocked], set())

    def test_inflight_send_that_left_active_list_is_not_a_deadlock(self):
        """A sender off the active list but still in flight is not a deadlock.

        The sender never appears in active_requests, so only the transfer
        manager can tell the detector its pinned pages are coming back.
        """
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        transfer_mgr = Mock()
        transfer_mgr.has_any_inflight_requests.return_value = True
        sched.set_async_transfer_manager(transfer_mgr)
        # Only the blocked request is on the active list; the sender has left.
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)

        for _ in range(sched._DEADLOCK_STALL_ITERS + 2):
            sched.schedule_request([blocked], set())

        assert sched._stalled_schedules == 0

    def test_blocked_request_schedules_after_send_completes(self):
        """Once the off-list send lands, its pages free the blocked request."""
        pages_held = [True]

        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: not pages_held[0],
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        transfer_mgr = Mock()
        transfer_mgr.has_any_inflight_requests.return_value = True
        sched.set_async_transfer_manager(transfer_mgr)
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)

        for _ in range(sched._DEADLOCK_STALL_ITERS + 2):
            out = sched.schedule_request([blocked], set())
            assert len(out.context_requests) == 0
        assert sched._stalled_schedules == 0

        # The send lands: the transfer manager drops it and its pages return.
        transfer_mgr.has_any_inflight_requests.return_value = False
        pages_held[0] = False
        out = sched.schedule_request([blocked], set())
        assert ids(out.context_requests) == [0]

    def test_finished_send_still_deadlocks_with_transfer_manager_wired(self):
        """The transfer-manager reprieve ends the moment no send is in flight.

        With the manager wired but reporting nothing in flight, a still-full
        pool must deadlock exactly as it does without a manager attached.
        """
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        sched._DEADLOCK_STALL_ITERS = 3
        transfer_mgr = Mock()
        transfer_mgr.has_any_inflight_requests.return_value = False
        sched.set_async_transfer_manager(transfer_mgr)
        blocked = make_ctx_request(0, 100, is_first_context_chunk=False)

        for _ in range(sched._DEADLOCK_STALL_ITERS - 1):
            sched.schedule_request([blocked], set())
        with pytest.raises(RuntimeError, match="V2 scheduler deadlock"):
            sched.schedule_request([blocked], set())


# ===========================================================================
# PEFT / LoRA
# ===========================================================================


class TestPEFT:
    def test_no_peft_manager(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, peft_cache_manager=None)
        reqs = [make_gen_request(0, lora_task_id=1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1

    def test_peft_sufficient(self):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=10, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [
            make_ctx_request(0, 100, lora_task_id=1),
            make_ctx_request(1, 100, lora_task_id=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 2

    def test_peft_exceeded(self):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [
            make_ctx_request(0, 100, lora_task_id=1),
            make_ctx_request(1, 100, lora_task_id=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 1
        assert out.context_requests[0].request_id == 0

    def test_same_task_id_deduplication(self):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [
            make_ctx_request(0, 100, lora_task_id=1),
            make_ctx_request(1, 100, lora_task_id=1),
            make_ctx_request(2, 100, lora_task_id=1),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 3  # same task_id, counted once

    def test_peft_fail_before_kv_alloc(self):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=0, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [make_ctx_request(0, 100, lora_task_id=1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        mgr.prepare_context.assert_not_called()

    def test_peft_commit_only_after_kv_success(self):
        """If resize fails, PEFT pages NOT committed."""
        call_count = [0]

        def resize_fn(req, n):
            call_count[0] += 1
            return call_count[0] > 1  # first fails

        mgr = make_kv_cache_manager(resize_context_fn=resize_fn)
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [
            make_ctx_request(0, 100, lora_task_id=1),  # resize fails
            make_ctx_request(1, 100, lora_task_id=2),  # should see full PEFT budget
        ]
        out = sched.schedule_request(reqs, set())
        # req0 skipped (resize fail), req1 should get PEFT budget
        assert ids(out.context_requests) == [1]

    def test_no_lora_task_id(self):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [make_ctx_request(0, 100, lora_task_id=None)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 1

    def test_gen_peft_check(self):
        """Gen with lora, PEFT exhausted → break."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=0, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [make_gen_request(0, lora_task_id=1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0

    def test_encoder_peft_check(self):
        """Encoder with lora, PEFT exhausted → break."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=0, pages_per_task=1)
        sched = make_encoder_scheduler(mgr, peft_cache_manager=peft)
        reqs = [make_encoder_request(0, encoder_output_len=100, lora_task_id=1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.encoder_requests) == 0

    def test_mixed_peft_gen_claims_reduce_ctx(self):
        """[gen(task1), ctx(task2)], pages for 2 total → both ok."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=2, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [
            make_gen_request(0, lora_task_id=1),
            make_ctx_request(1, 100, lora_task_id=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1
        assert len(out.context_requests) == 1

    def test_pages_per_task_varies(self):
        """determine_num_pages returns different values per req."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=5, pages_per_task=1)

        def determine_pages(req):
            return 3  # 3+3=6 > 5

        peft.determine_num_pages.side_effect = determine_pages
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [
            make_ctx_request(0, 100, lora_task_id=1),
            make_ctx_request(1, 100, lora_task_id=2),
        ]
        out = sched.schedule_request(reqs, set())
        # First claims 3, second needs 3 but 3+3=6>5
        assert len(out.context_requests) == 1

    def test_peft_resets_between_calls(self):
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        # First call claims the one page
        reqs1 = [make_ctx_request(0, 100, lora_task_id=1)]
        out1 = sched.schedule_request(reqs1, set())
        assert len(out1.context_requests) == 1
        # Second call: budget should reset
        reqs2 = [make_ctx_request(1, 100, lora_task_id=2)]
        out2 = sched.schedule_request(reqs2, set())
        assert len(out2.context_requests) == 1


# ===========================================================================
# Encoder Requests
# ===========================================================================


class TestEncoder:
    def test_encoder_scheduled(self):
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_num_tokens=200)
        reqs = [make_encoder_request(0, encoder_output_len=100)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.encoder_requests) == [0]
        assert ids(out.context_requests) == []

    def test_encoder_budget_overflow(self):
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_num_tokens=100)
        reqs = [make_encoder_request(0, encoder_output_len=200)]
        out = sched.schedule_request(reqs, set())
        assert len(out.encoder_requests) == 0

    def test_encoder_exceeds_budget(self):
        """encoder_output_len > max_num_tokens → break (not scheduled)."""
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_encoder_request(0, encoder_output_len=2000)]
        out = sched.schedule_request(reqs, set())
        assert len(out.encoder_requests) == 0

    def test_encoder_plus_gen(self):
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_encoder_request(0, encoder_output_len=50),
            make_gen_request(1),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.encoder_requests) == [0]
        assert ids(out.context_requests) == []
        assert ids(out.generation_requests) == [1]

    def test_multiple_encoders(self):
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_encoder_request(0, encoder_output_len=50),
            make_encoder_request(1, encoder_output_len=50),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.encoder_requests) == [0, 1]
        assert ids(out.context_requests) == []

    def test_encoder_counts_toward_batch(self):
        """Gen wins phase 1; encoder scheduled in phase 2 still occupies a batch slot."""
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_batch_size=2, max_num_tokens=1000)
        reqs = [
            make_encoder_request(0, encoder_output_len=50),
            make_gen_request(1),
            make_encoder_request(2, encoder_output_len=50),
        ]
        out = sched.schedule_request(reqs, set())
        # gen(1) scheduled first (phase 1), encoder(0) fills remaining slot (phase 2)
        assert ids(out.generation_requests) == [1]
        assert ids(out.encoder_requests) == [0]
        assert ids(out.context_requests) == []
        # encoder(2) excluded — encoder(0) counted toward batch

    def test_encoder_does_not_touch_kv_pools(self):
        """Encoder admission must not touch either KV pool.

        This guards the dual-pool contract: both self- and cross-pool
        allocation are decoder-context responsibilities.
        """
        self_mgr = make_kv_cache_manager()
        cross_mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(
            self_mgr, cross_kv_cache_manager=cross_mgr, max_num_tokens=1000
        )
        req = make_encoder_request(0, encoder_output_len=100)
        out = sched.schedule_request([req], set())
        assert ids(out.encoder_requests) == [0]
        assert ids(out.context_requests) == []
        # Self pool stays untouched.
        self_mgr.prepare_context.assert_not_called()
        self_mgr.resize_context.assert_not_called()
        self_mgr.try_allocate_generation.assert_not_called()
        cross_mgr.prepare_context.assert_not_called()
        cross_mgr.resize_context.assert_not_called()
        cross_mgr.try_allocate_generation.assert_not_called()

    def test_encoder_without_cross_manager_raises(self):
        """No cross_kv_cache_manager -> encoder request cannot be admitted.

        The dual-pool contract requires a cross manager.  Without one
        the scheduler errors rather than silently routing to the
        self pool (which would corrupt self-pool sizing).
        """
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

        mgr = make_kv_cache_manager()
        # Build a scheduler with ENCODER_INIT gating but no cross manager.
        with patch(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2.KVCacheManagerV2",
            new=type(mgr),
        ):
            sched = KVCacheV2Scheduler(
                max_batch_size=8,
                max_num_tokens=1000,
                kv_cache_manager=mgr,
                scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
                no_schedule_until_state=LlmRequestState.ENCODER_INIT,
            )
        reqs = [make_encoder_request(0, encoder_output_len=100)]
        with pytest.raises(RuntimeError, match="requires a cross_kv_cache_manager"):
            sched.schedule_request(reqs, set())
        # Self pool must not be touched.
        mgr.prepare_context.assert_not_called()

    def test_encoder_then_context_defers_cross_pool_to_context(self):
        """Cross-pool allocation is deferred from ENCODER_INIT to CONTEXT_INIT."""
        self_mgr = make_kv_cache_manager()
        cross_mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(
            self_mgr, cross_kv_cache_manager=cross_mgr, max_num_tokens=1000
        )

        # Iteration 1: ENCODER_INIT → encoder compute admission.
        enc_req = make_encoder_request(0, encoder_output_len=80)
        out1 = sched.schedule_request([enc_req], set())
        assert ids(out1.encoder_requests) == [0]
        assert ids(out1.context_requests) == []
        self_mgr.prepare_context.assert_not_called()
        self_mgr.resize_context.assert_not_called()
        cross_mgr.prepare_context.assert_not_called()
        cross_mgr.resize_context.assert_not_called()

        # Iteration 2: CONTEXT_INIT (post-encoder transition) → both pools.
        ctx_req = make_ctx_request(0, context_remaining_length=50, encoder_output_len=80)
        out2 = sched.schedule_request([ctx_req], set())
        assert ids(out2.context_requests) == [0]
        self_mgr.prepare_context.assert_called_once_with(ctx_req)
        self_mgr.resize_context.assert_called_once_with(ctx_req, 50)
        cross_mgr._create_kv_cache.assert_called_once()
        cross_mgr._resume_and_restore.assert_called_once_with(
            ctx_req.py_request_id, cross_mgr.kv_cache_map[ctx_req.py_request_id]
        )
        cross_mgr.kv_cache_map[ctx_req.py_request_id].resize.assert_called_once_with(80)

    def test_later_context_chunk_reuses_cross_pool_without_resizing(self):
        """Later decoder chunks read existing cross-KV without reallocation."""
        self_mgr = make_kv_cache_manager()
        cross_mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(
            self_mgr, cross_kv_cache_manager=cross_mgr, max_num_tokens=1000
        )
        ctx_req = make_ctx_request(
            0,
            context_remaining_length=50,
            is_first_context_chunk=False,
            encoder_output_len=80,
        )
        ctx_req.py_skip_cross_kv_projection = True

        out = sched.schedule_request([ctx_req], set())

        assert ids(out.context_requests) == [0]
        self_mgr.prepare_context.assert_called_once_with(ctx_req)
        self_mgr.resize_context.assert_called_once_with(ctx_req, 50)
        cross_mgr.prepare_context.assert_not_called()
        cross_mgr.resize_context.assert_not_called()


# ===========================================================================
# Disaggregated Serving
# ===========================================================================


class TestDisagg:
    def test_disagg_bypasses_state_gate(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_disagg_request(0)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0]

    def test_disagg_does_not_count_toward_batch(self):
        """Disagg doesn't consume forward-batch request budget.

        Capacity is gated by IndexMapper (via prepare_context), not
        budget.num_requests, so disagg never blocks gen/ctx scheduling.
        """
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=1, max_num_tokens=100)
        reqs = [make_disagg_request(0), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0]
        assert ids(out.generation_requests) == [1]

    def test_disagg_does_not_consume_token_budget(self):
        """Disagg uses 0 tokens so a tight token budget still allows gen."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1)
        reqs = [make_disagg_request(0), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0]
        assert ids(out.generation_requests) == [1]

    def test_multiple_disagg(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_disagg_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1, 2]

    def test_disagg_mixed_with_gen_ctx(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=200)
        reqs = [
            make_disagg_request(0),
            make_gen_request(1),
            make_ctx_request(2, context_remaining_length=100),
            make_disagg_request(3),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 3]
        assert ids(out.generation_requests) == [1]
        assert ids(out.context_requests) == [2]

    def test_disagg_not_blocked_when_batch_full(self):
        """Full gen batch does not block disagg — disagg bypasses budget."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=200, scheduler_capacity=2)
        reqs = [
            make_gen_request(0),
            make_gen_request(1),
            make_disagg_request(2),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 1]
        assert ids(out.fitting_disagg_gen_init_requests) == [2]

    def test_disagg_gated_by_prepare_disagg_gen_init(self):
        """Disagg is limited by KV cache / IndexMapper, not batch budget."""
        call_count = [0]

        def prepare_fn(req):
            call_count[0] += 1
            return call_count[0] <= 2  # first 2 succeed, rest fail

        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=prepare_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_disagg_request(i) for i in range(4)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1]

    def test_disagg_checks_peft_budget(self):
        """Disagg with LoRA blocked when PEFT pages exhausted (aligned with C++)."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=0, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        req = make_disagg_request(0, lora_task_id=1)
        out = sched.schedule_request([req], set())
        assert ids(out.fitting_disagg_gen_init_requests) == []
        peft.determine_num_pages.assert_called_once()

    def test_disagg_peft_shared_task_id(self):
        """Two disagg reqs with same LoRA task ID share PEFT pages."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=1, pages_per_task=1)
        sched = make_scheduler(mgr, peft_cache_manager=peft)
        reqs = [make_disagg_request(0, lora_task_id=42), make_disagg_request(1, lora_task_id=42)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1]

    def test_disagg_prepare_disagg_gen_init_fails_skips(self):
        """prepare_disagg_gen_init failure skips the request, loop continues."""
        call_count = [0]

        def prepare_fn(req):
            call_count[0] += 1
            return call_count[0] > 1  # first fails, second succeeds

        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=prepare_fn)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_disagg_request(0), make_disagg_request(1)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [1]

    def test_disagg_uses_prepare_disagg_gen_init_api(self):
        """Scheduler routes disagg through prepare_disagg_gen_init (not
        prepare_context/resize_context).  The single-call API encapsulates
        the SWA history pre-declaration internally."""
        called = []

        def prepare_disagg_fn(req):
            called.append(req.py_request_id)
            return True

        def resize_fn(req, n):
            raise AssertionError("resize_context must not be called for disagg")

        def prepare_ctx_fn(req):
            raise AssertionError("prepare_context must not be called for disagg")

        mgr = make_kv_cache_manager(
            prepare_disagg_gen_init_fn=prepare_disagg_fn,
            prepare_context_fn=prepare_ctx_fn,
            resize_context_fn=resize_fn,
        )
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_disagg_request(0), make_disagg_request(1)]
        sched.schedule_request(reqs, set())
        assert called == [0, 1]

    def test_disagg_exceeds_max_batch_size(self):
        """Disagg count can exceed max_batch_size since it bypasses budget."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=2, max_num_tokens=100)
        reqs = [make_disagg_request(i) for i in range(5)]
        out = sched.schedule_request(reqs, set())
        # All 5 scheduled despite max_batch_size=2
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1, 2, 3, 4]

    def test_disagg_peft_does_not_reduce_batch_capacity(self):
        """Disagg with PEFT commits pages but leaves batch slots for gen/ctx."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=10, pages_per_task=1)
        sched = make_scheduler(mgr, max_batch_size=2, max_num_tokens=200, peft_cache_manager=peft)
        reqs = [
            make_disagg_request(0, lora_task_id=1),
            make_disagg_request(1, lora_task_id=2),
            make_gen_request(2, lora_task_id=3),
            make_ctx_request(3, context_remaining_length=50, lora_task_id=4),
        ]
        out = sched.schedule_request(reqs, set())
        # Both disagg scheduled (don't consume batch budget)
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1]
        # Both gen/ctx fit within max_batch_size=2 (disagg didn't consume slots)
        assert ids(out.generation_requests) == [2]
        assert ids(out.context_requests) == [3]

    def test_disagg_peft_reduces_peft_budget_for_later_requests(self):
        """Disagg PEFT consumption reduces pages available for gen/ctx."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=2, pages_per_task=1)
        sched = make_scheduler(mgr, max_num_tokens=200, peft_cache_manager=peft)
        reqs = [
            make_disagg_request(0, lora_task_id=1),  # consumes 1 PEFT page
            make_disagg_request(1, lora_task_id=2),  # consumes 1 PEFT page → total 2
            make_ctx_request(
                2, context_remaining_length=50, lora_task_id=3
            ),  # needs 1 page, 2+1>2 → break
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1]
        # ctx blocked because disagg consumed all PEFT pages
        assert ids(out.context_requests) == []

    def test_disagg_interleaved_gen_full_batch_continues(self):
        """Disagg after gen fills batch still scheduled; gen after that is blocked."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=1, max_num_tokens=200)
        reqs = [
            make_gen_request(0),  # fills batch (1/1)
            make_disagg_request(1),  # bypasses batch → scheduled
            make_ctx_request(2, context_remaining_length=50),  # batch full → blocked
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]
        assert ids(out.fitting_disagg_gen_init_requests) == [1]
        assert ids(out.context_requests) == []

    def test_disagg_prepare_fail_continues_to_next_disagg(self):
        """prepare_disagg_gen_init failure for one disagg does not stop other disaggs."""
        call_count = [0]

        def selective_prepare(req):
            call_count[0] += 1
            # Fail for request 0 and 2, succeed for 1 and 3
            return req.request_id in (1, 3)

        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=selective_prepare)
        sched = make_scheduler(mgr, max_num_tokens=200)
        reqs = [make_disagg_request(i) for i in range(4)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [1, 3]

    def test_disagg_cross_iteration_slot_overflow(self):
        """Reproduce IndexMapper slot overflow across iterations.

        Simulates the real crash scenario:
          Iter 1: disagg_gen_init scheduled → slots consumed → state becomes
                  DISAGG_GENERATION_TRANS_IN_PROGRESS (value=9).
          Iter 2: TRANS_IN_PROGRESS (9) is invisible to both the disagg branch
                  (checks ==8) and state gating ([10,14)), so budget resets to
                  0. New disagg_gen_init passes budget → prepare_disagg_gen_init
                  called again → IndexMapper would crash in production.

        This test counts prepare_disagg_gen_init calls across two iterations.
        With scheduler_capacity=2 (simulating IndexMapper=3 slots, 1 dummy), a
        correct implementation should cap total prepare_disagg_gen_init calls to
        2 (the IndexMapper capacity). The bug allows 4.
        """
        prepare_count = [0]

        def counting_prepare(req):
            prepare_count[0] += 1
            return True

        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=counting_prepare)
        sched = make_scheduler(mgr, max_num_tokens=200, scheduler_capacity=2)

        # Iteration 1: two disagg_gen_init requests
        reqs_iter1 = [make_disagg_request(0), make_disagg_request(1)]
        out1 = sched.schedule_request(reqs_iter1, set())
        assert ids(out1.fitting_disagg_gen_init_requests) == [0, 1]
        assert prepare_count[0] == 2  # 2 slots consumed

        # Simulate state transition: both move to TRANS_IN_PROGRESS.
        # In production, kv_cache_transceiver does this after scheduling.
        for req in reqs_iter1:
            req.state_value = DISAGG_GEN_TRANS_IN_PROGRESS

        # Iteration 2: old requests (now TRANS_IN_PROGRESS) + 2 new disagg.
        # TRANS_IN_PROGRESS (9) is invisible to scheduler: not ==8, not in [10,14).
        new_reqs = [make_disagg_request(2), make_disagg_request(3)]
        all_active = reqs_iter1 + new_reqs

        out2 = sched.schedule_request(all_active, set())

        # BUG: budget resets to 0, TRANS_IN_PROGRESS not counted, so
        # both new disagg pass → prepare_disagg_gen_init called 4 times total.
        # In production, this would crash IndexMapper (only 3 slots = 2+1 dummy).
        assert ids(out2.fitting_disagg_gen_init_requests) == [2, 3]
        assert prepare_count[0] == 4  # <-- proves the overflow


class TestDisaggGenFitGate:
    """Scheduler side of the opt-in generation-init fit gate (TLLM_KV_DISAGG_GEN_FIT_GATE).

    The manager's ``prepare_disagg_gen_init`` runs the size-aware check; the scheduler keeps
    generation-init admission in arrival order within a pass. The gate itself is covered in
    ``test_disagg_gen_fit_gate.py``.
    """

    @staticmethod
    def _pool_manager(gate, used, total, need_by_id):
        """A manager whose prepare_disagg_gen_init checks the gate against a page pool."""
        pool = {"used": list(used)}

        def prepare(req):
            need = need_by_id[req.request_id]
            if gate is not None and not gate.check(
                pool["used"], need, total, request_id=req.py_request_id
            ):
                return False
            # The allocation itself fails when the pool cannot hold the request.
            if any(u + n > t for u, n, t in zip(pool["used"], need, total)):
                return False
            pool["used"] = [u + n for u, n in zip(pool["used"], need)]
            if gate is not None:
                gate.note_admitted(req.py_request_id)
            return True

        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=prepare)
        mgr.disagg_gen_fit_gate = gate
        return mgr, pool

    @staticmethod
    def _gate():
        from tensorrt_llm._torch.pyexecutor.kv_cache.disagg_gen_fit_gate import DisaggGenFitGate

        return DisaggGenFitGate(0.99, log_every_passes=0)

    def test_off_skips_past_a_refused_gen_init(self):
        """Gate off (default): a refused generation-init does not hold back later ones."""
        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=lambda req: req.request_id != 0)
        sched = make_scheduler(mgr, max_num_tokens=100)
        # A Mock manager answers any attribute; only a real gate turns the FIFO on.
        assert sched._disagg_gen_fit_gate is None
        reqs = [make_disagg_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [1, 2]
        assert mgr.prepare_disagg_gen_init.call_count == 3

    def test_fifo_stops_later_gen_inits_in_the_pass(self):
        gate = self._gate()
        need = {0: [1, 40], 1: [1, 400], 2: [1, 10], 3: [1, 5]}
        mgr, pool = self._pool_manager(gate, used=[0, 600], total=[100, 1_000], need_by_id=need)
        sched = make_scheduler(mgr, max_num_tokens=100)
        assert sched._disagg_gen_fit_gate is gate
        reqs = [make_disagg_request(i) for i in range(4)]
        out = sched.schedule_request(reqs, set())
        # Request 1 does not fit; 2 and 3 would, but must not overtake it.
        assert ids(out.fitting_disagg_gen_init_requests) == [0]
        assert [c.args[0].request_id for c in mgr.prepare_disagg_gen_init.call_args_list] == [
            0,
            1,
        ]
        assert pool["used"] == [1, 640]
        assert gate.stats["fit_refused"] == 1
        assert gate.stats["fifo_blocked"] == 2
        assert gate.stats["fifo_blocked_passes"] == 1
        assert not gate.pass_blocked

    def test_generation_requests_are_not_blocked(self):
        gate = self._gate()
        need = {0: [1, 400], 1: [1, 10]}
        mgr, _ = self._pool_manager(gate, used=[0, 600], total=[100, 1_000], need_by_id=need)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_gen_request(10),
            make_disagg_request(0),
            make_gen_request(11),
            make_disagg_request(1),
            make_gen_request(12),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == []
        assert ids(out.generation_requests) == [10, 11, 12]
        assert gate.stats["fifo_blocked"] == 1

    def test_next_pass_starts_unblocked(self):
        gate = self._gate()
        need = {1: [1, 300], 2: [1, 10]}
        mgr, pool = self._pool_manager(gate, used=[0, 700], total=[100, 1_000], need_by_id=need)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_disagg_request(1), make_disagg_request(2)]
        assert ids(sched.schedule_request(reqs, set()).fitting_disagg_gen_init_requests) == []
        # Residents finished: the long prompt goes first, then the short one.
        pool["used"] = [0, 400]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [1, 2]
        assert gate.stats["passes"] == 2
        assert gate.stats["fifo_blocked_passes"] == 1

    def test_refusal_for_any_reason_blocks_the_pass(self):
        """An index-slot, resume-gate or resize refusal keeps later gen-inits waiting too."""
        gate = self._gate()
        mgr = make_kv_cache_manager(prepare_disagg_gen_init_fn=lambda req: req.request_id != 0)
        mgr.disagg_gen_fit_gate = gate
        sched = make_scheduler(mgr, max_num_tokens=100)
        out = sched.schedule_request([make_disagg_request(i) for i in range(3)], set())
        assert ids(out.fitting_disagg_gen_init_requests) == []
        assert mgr.prepare_disagg_gen_init.call_count == 1
        assert gate.stats["fifo_blocked"] == 2

    def test_a_never_fitting_head_does_not_stall_later_gen_inits(self):
        """A gen-init needing more pages than the pool has fails its allocation every pass;
        it must not hold back every later gen-init forever."""
        gate = self._gate()
        need = {0: [1, 1_200], 1: [1, 10], 2: [1, 10]}
        mgr, pool = self._pool_manager(gate, used=[0, 0], total=[100, 1_000], need_by_id=need)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_disagg_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [1, 2]
        for _ in range(5):
            out = sched.schedule_request([reqs[0]], set())
            assert ids(out.fitting_disagg_gen_init_requests) == []
        assert pool["used"] == [2, 20]
        assert gate.stats["never_admissible"] == 6
        assert gate.stats["fifo_blocked"] == 0

    def test_suspended_resident_blocks_gen_inits_until_it_resumes(self):
        """A started generation request whose cache is suspended gets its pages back before
        any newer gen-init takes them."""
        gate = self._gate()
        need = {0: [1, 10], 1: [1, 10]}
        mgr, pool = self._pool_manager(gate, used=[0, 100], total=[100, 1_000], need_by_id=need)
        sched = make_scheduler(mgr, max_num_tokens=100)
        mgr.kv_cache_map[10].is_active = False
        reqs = [make_disagg_request(0), make_gen_request(10), make_disagg_request(1)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == []
        mgr.prepare_disagg_gen_init.assert_not_called()
        assert gate.stats["resident_blocked"] == 2
        assert gate.stats["resident_blocked_passes"] == 1
        # Resumed: the next pass admits in arrival order.
        mgr.kv_cache_map[10].is_active = True
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [0, 1]
        assert pool["used"] == [2, 120]


# ===========================================================================
# Chunked Context
# ===========================================================================


class TestChunkedContext:
    def test_budget_enough_for_all(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=100)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 100  # last chunk, no rounding

    def test_budget_limits_chunk(self):
        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            enable_joint_kv_cache_reuse=True,
        )
        draft_mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(
            mgr,
            max_num_tokens=300,
            ctx_chunk_config=(None, 64),
            draft_kv_cache_manager=draft_mgr,
        )
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # 300 // 64 * 64 = 256
        assert req.context_chunk_size == 256
        mgr.resize_context.assert_called_once_with(req, 256)
        draft_mgr.try_allocate_draft_context.assert_called_once_with(req, 256)

    def test_min_budget_check(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=50, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert len(out.context_requests) == 0  # 50 < 64 min budget

    def test_last_chunk_no_rounding(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 128))
        req = make_ctx_request(0, context_remaining_length=100)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 100  # 100 < 200, is last, no rounding

    def test_has_chunking_flag_set(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=100, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=1000)
        # chunk_size will be 64 < 1000 → has_chunking=True
        out = sched.schedule_request([req], set())
        # has_chunking manifests in sorting behavior — non-last chunks before last
        # We verify indirectly: the request should be scheduled
        assert len(out.context_requests) == 1

    def test_force_chunk_uses_expected_snapshot_points(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
        )
        req = make_ctx_request(0, context_remaining_length=1176)
        req.expect_snapshot_points = [256, 512, 768, 1024, 1176]

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 256

    def test_force_chunk_defaults_to_remaining_context_without_snapshot_points(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
        )
        req = make_ctx_request(0, context_remaining_length=1176)

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 1176

    def test_force_chunk_uses_next_expected_snapshot_point(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
        )
        req = make_ctx_request(
            0,
            context_remaining_length=920,
            prompt_len=1176,
            is_first_context_chunk=False,
            is_last_context_chunk=False,
        )
        req.context_current_position = 256
        req.expect_snapshot_points = [256, 512, 768, 1024, 1176]

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 256

    def test_force_chunk_allows_prompt_end_shorter_than_unit_size(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
        )
        req = make_ctx_request(0, context_remaining_length=150)
        req.expect_snapshot_points = [150]

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 150

    def test_force_chunk_allows_snapshot_point_shorter_than_unit_size(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr,
            max_num_tokens=8192,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 256),
        )
        req = make_ctx_request(
            0,
            context_remaining_length=1176,
            is_last_context_chunk=False,
        )
        req.expect_snapshot_points = [150]

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 150

    def test_force_chunk_makes_progress_before_budget_limited_snapshot(self):
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_scheduler(
            mgr,
            max_num_tokens=128,
            ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 32),
        )
        req = make_ctx_request(0, context_remaining_length=512)
        req.expect_snapshot_points = [256, 512]

        out = sched.schedule_request([req], set())

        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 128

    def test_multiple_ctx_share_budget(self):
        """Two ctx requests share the budget."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=500, ctx_chunk_config=(None, 64))
        req1 = make_ctx_request(0, context_remaining_length=200)
        req2 = make_ctx_request(1, context_remaining_length=200)
        out = sched.schedule_request([req1, req2], set())
        assert ids(out.context_requests) == [0, 1]
        # req1 gets 200 (last chunk), req2 gets up to 300 remaining (also last chunk → 200)
        assert req1.context_chunk_size == 200
        assert req2.context_chunk_size == 200

    def test_chunk_fail_flows_budget(self):
        """Chunked ctx fails → budget flows to next request."""
        call_count = [0]

        def resize_fn(req, n):
            call_count[0] += 1
            return call_count[0] > 1  # first fails

        mgr = make_kv_cache_manager(tokens_per_block=64, resize_context_fn=resize_fn)
        sched = make_scheduler(mgr, max_num_tokens=500, ctx_chunk_config=(None, 64))
        req1 = make_ctx_request(0, context_remaining_length=200)
        req2 = make_ctx_request(1, context_remaining_length=200)
        out = sched.schedule_request([req1, req2], set())
        assert ids(out.context_requests) == [1]

    def test_chunk_rounding_non_last(self):
        """Non-last chunk rounds down to chunk_unit_size boundary."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 128))
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # 200 // 128 * 128 = 128
        assert req.context_chunk_size == 128

    def test_has_chunking_flag_not_set(self):
        """Last chunk (all fits) → has_chunking=False → plain sort."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=500, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=100)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 100  # == remaining → last chunk, no chunking flag

    def test_max_context_length_caps_chunk(self):
        """max_context_length (= max_num_tokens) caps the chunk size."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        # max_num_tokens=500 → max_context_length=500
        sched = make_scheduler(mgr, max_num_tokens=500, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=2000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # chunk capped at min(500, 2000) = 500, non-last → round: 500//64*64 = 448
        assert req.context_chunk_size == 448

    def test_chunk_rounds_to_zero(self):
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=100, ctx_chunk_config=(None, 128))
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        # 100 // 128 * 128 = 0, ctx skipped
        assert len(out.context_requests) == 0

    def test_subsequent_chunk_non_first(self):
        """Non-first chunk (continuing prefill) should be scheduled."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=500, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=200, is_first_context_chunk=False)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]


# ===========================================================================
# Draft Token Fitting (Chunked Last Chunk)
# ===========================================================================


class TestDraftTokenFitting:
    def test_draft_fits_in_page_remainder(self):
        """chunk=100, tokens_per_block=64. 100%64=36, space=64-36=28. draft=5 fits."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=100, num_draft_tokens=5)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # No discard needed (28 >= 5)
        req.discard_draft_tokens.assert_not_called()

    def test_draft_exceeds_page_remainder(self):
        """chunk=128, tokens_per_block=64. V2 scheduler adds full draft_len
        to chunk_tokens without page-remainder trimming."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=128, num_draft_tokens=5)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # V2 does not trim drafts to page remainder — full draft_len included
        req.discard_draft_tokens.assert_not_called()

    def test_draft_partially_fits(self):
        """chunk=100, tokens_per_block=64. V2 scheduler adds full draft_len
        to chunk_tokens without page-remainder trimming."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=100, num_draft_tokens=30)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # V2 does not trim drafts — full draft_len included
        req.discard_draft_tokens.assert_not_called()

    def test_budget_limits_draft_space(self):
        """chunk=100, draft=20, budget=110. V2 scheduler adds full draft_len
        to chunk_tokens (100+20=120) which passes resize but budget tracks 120."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=110, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=100, num_draft_tokens=20)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # V2 does not trim drafts — full draft_len included
        req.discard_draft_tokens.assert_not_called()

    def test_max_context_length_limits_draft(self):
        """max_context_length=110, chunk=100, draft=20. V2 scheduler adds
        full draft_len to chunk_tokens without trimming."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=110, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=100, num_draft_tokens=20)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # V2 does not trim drafts — full draft_len included
        req.discard_draft_tokens.assert_not_called()

    def test_draft_tokens_add_to_batch_budget(self):
        """Last chunk with draft: batch_num_tokens += chunk_size + num_draft_tokens."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        ctx = make_ctx_request(0, context_remaining_length=100, num_draft_tokens=5)
        gen = make_gen_request(1)  # 1 token
        out = sched.schedule_request([ctx, gen], set())
        assert ids(out.context_requests) == [0]
        assert ids(out.generation_requests) == [1]
        # Budget: 100 (ctx) + 5 (draft, fits in 28 page remainder) + 1 (gen) = 106

    def test_non_last_chunk_no_draft_fitting(self):
        """Non-last chunk should NOT call _fit_draft_tokens_single."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        req = make_ctx_request(
            0, context_remaining_length=1000, num_draft_tokens=5, is_last_context_chunk=False
        )
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        req.discard_draft_tokens.assert_not_called()


# ===========================================================================
# Beam Width
# ===========================================================================


class TestBeamWidth:
    def test_all_same_beam(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(i, beam_width=1) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 3

    def test_beam_mismatch_skip(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_gen_request(0, beam_width=1),
            make_gen_request(1, beam_width=2),  # mismatch → skip
            make_gen_request(2, beam_width=1),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 2]

    def test_first_gen_sets_beam(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_gen_request(0, beam_width=2),
            make_gen_request(1, beam_width=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 2

    def test_beam_mismatch_after_budget(self):
        """Budget hit before beam mismatch is relevant."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1)
        reqs = [
            make_gen_request(0, beam_width=1),
            make_gen_request(1, beam_width=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0]


# ===========================================================================
# State Filtering & Inflight
# ===========================================================================


class TestStateFiltering:
    def test_inflight_skipped(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(0), make_gen_request(1)]
        out = sched.schedule_request(reqs, {0})
        assert ids(out.generation_requests) == [1]

    def test_unknown_state_filtered(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_filtered_request(0, state_value=0)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        assert len(out.generation_requests) == 0

    def test_gen_to_complete_filtered(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_filtered_request(0, state_value=GEN_TO_COMPLETE)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        assert len(out.generation_requests) == 0

    def test_gen_complete_filtered(self):
        """state_value=20 (GENERATION_COMPLETE) → outside [10,14), filtered."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_filtered_request(0, state_value=20)]
        out = sched.schedule_request(reqs, set())
        assert out.num_fitting_requests == 0

    def test_context_init_passes(self):
        """CONTEXT_INIT (10) is in [10,14) range → not filtered."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_ctx_request(0, context_remaining_length=100)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 1

    def test_context_init_waiting_on_encoder_event_is_filtered(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        blocked_ctx = make_ctx_request(0, context_remaining_length=10)
        blocked_ctx.py_encoder_output_ready_event = make_not_ready_event()
        gen_req = make_gen_request(1)

        out = sched.schedule_request([blocked_ctx, gen_req], set())

        assert ids(out.context_requests) == []
        assert ids(out.generation_requests) == [1]

    def test_gen_in_progress_passes(self):
        """GEN_IN_PROGRESS (13) is in [10,14) range → not filtered."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(0)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1

    def test_all_requests_filtered(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_filtered_request(0, state_value=0),
            make_filtered_request(1, state_value=GEN_TO_COMPLETE),
        ]
        out = sched.schedule_request(reqs, set())
        assert out.num_fitting_requests == 0

    def test_inflight_does_not_count_toward_batch(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=1, max_num_tokens=100)
        reqs = [make_gen_request(0), make_gen_request(1)]
        out = sched.schedule_request(reqs, {0})
        assert ids(out.generation_requests) == [1]


# ===========================================================================
# Sorting (LoRA Task ID)
# ===========================================================================


class TestSorting:
    def test_no_lora_stable_order(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(i) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [0, 1, 2]

    def test_lora_sorted_ascending(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_gen_request(0, lora_task_id=3),
            make_gen_request(1, lora_task_id=1),
            make_gen_request(2, lora_task_id=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [1, 2, 0]

    def test_none_before_lora(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_gen_request(0, lora_task_id=1),
            make_gen_request(1, lora_task_id=None),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [1, 0]

    def test_ctx_with_chunks_nonlast_before_last(self):
        """With chunking: non-last chunks sorted before last chunks."""
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=2000, ctx_chunk_config=(None, 64))
        # req0: last chunk (remaining=100, fits in budget)
        req0 = make_ctx_request(0, context_remaining_length=100, lora_task_id=2)
        # req1: non-last chunk (remaining=1000, will be chunked)
        req1 = make_ctx_request(
            1, context_remaining_length=1000, lora_task_id=1, is_last_context_chunk=False
        )
        out = sched.schedule_request([req0, req1], set())
        assert len(out.context_requests) == 2
        # Non-last before last in sorted output
        assert out.context_requests[0].request_id == 1
        assert out.context_requests[1].request_id == 0

    def test_ctx_without_chunks_plain_sort(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [
            make_ctx_request(0, 100, lora_task_id=3),
            make_ctx_request(1, 100, lora_task_id=1),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [1, 0]


# ===========================================================================
# SchedulerOutput Structure
# ===========================================================================


class TestSchedulerOutput:
    def test_output_fields_correct(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [
            make_gen_request(0),
            make_ctx_request(1, 100),
            make_disagg_request(2),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.encoder_requests) == 0
        assert len(out.context_requests) == 1
        assert len(out.generation_requests) == 1
        assert len(out.fitting_disagg_gen_init_requests) == 1
        assert out.recompute_paused_requests == []
        assert out.num_fitting_requests == 2

    def test_num_fitting_requests(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [
            make_ctx_request(0, 100),
            make_ctx_request(1, 100),
            make_gen_request(2),
            make_gen_request(3),
            make_gen_request(4),
        ]
        out = sched.schedule_request(reqs, set())
        assert out.num_fitting_requests == 5

    def test_empty_output(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        out = sched.schedule_request([], set())
        assert out.num_fitting_requests == 0
        assert len(out.context_requests) == 0
        assert len(out.generation_requests) == 0


# ===========================================================================
# Mixed Ordering & Interaction
# ===========================================================================


class TestMixedOrdering:
    def test_mixed_gen_ctx_order(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=300)
        reqs = [
            make_gen_request(0),  # 1
            make_ctx_request(1, 100),  # 100
            make_gen_request(2),  # 1
            make_ctx_request(3, 100),  # 100
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 2
        assert len(out.context_requests) == 2

    def test_ctx_fail_gen_after_succeeds(self):
        mgr = make_kv_cache_manager(resize_context_fn=lambda req, n: False)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_ctx_request(0, 500), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert len(out.context_requests) == 0
        assert ids(out.generation_requests) == [1]

    def test_gen_fail_self_evicts_then_breaks(self):
        """Gen fails → self-evicts → break. Ctx after is NOT tried."""
        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=lambda req: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_gen_request(0), make_ctx_request(1, 100)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0
        assert len(out.context_requests) == 0
        assert ids(out.paused_requests) == [0]

    def test_budget_builds_across_types(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=102)
        reqs = [
            make_gen_request(0),  # 1
            make_ctx_request(1, 100),  # 100
            make_gen_request(2),  # 1
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 2
        assert len(out.context_requests) == 1

    def test_peft_across_types(self):
        """Gen and ctx both check PEFT, both scheduled."""
        mgr = make_kv_cache_manager()
        peft = make_peft_cache_manager(max_device_pages=2, pages_per_task=1)
        sched = make_scheduler(mgr, max_num_tokens=1000, peft_cache_manager=peft)
        reqs = [
            make_gen_request(0, lora_task_id=1),
            make_ctx_request(1, 100, lora_task_id=2),
        ]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1
        assert len(out.context_requests) == 1

    def test_encoder_then_gen(self):
        mgr = make_kv_cache_manager()
        sched = make_encoder_scheduler(mgr, max_num_tokens=100)
        reqs = [
            make_encoder_request(0, encoder_output_len=50),
            make_gen_request(1),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.encoder_requests) == [0]
        assert ids(out.context_requests) == []
        assert ids(out.generation_requests) == [1]

    def test_ctx_fail_budget_preserved(self):
        """Failed ctx doesn't consume budget — gen gets full budget."""
        mgr = make_kv_cache_manager(resize_context_fn=lambda req, n: False)
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_ctx_request(0, 50), make_gen_request(1)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.generation_requests) == [1]

    def test_multiple_gen_after_gen_fail(self):
        """Gen failure: req0 fails, evicts tail victims, then self-evicts.

        When req0 can't allocate, eviction evicts req2 and req1 (both
        started gen requests found backwards from tail). Still fails,
        so req0 self-evicts. All 3 paused.
        """

        def selective_gen_alloc(req):
            # req0 always fails, req1 and req2 succeed
            return req.request_id != 0

        mgr = make_kv_cache_manager(
            try_allocate_generation_fn=selective_gen_alloc,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_gen_request(0), make_gen_request(1), make_gen_request(2)]
        out = sched.schedule_request(reqs, set())
        # req0 fails alloc → evicts req2 (tail), then req1 → still fails
        # → req0 self-evicts. All 3 are paused.
        assert len(out.generation_requests) == 0
        assert set(ids(out.paused_requests)) == {0, 1, 2}

    def test_secondary_tier_recompute_pause_multiple_victims(self):
        """Evicted victims are recompute-paused before self-evict when eviction is supported."""

        def selective_gen_alloc(req):
            return req.request_id != 0

        mgr = make_kv_cache_manager(try_allocate_generation_fn=selective_gen_alloc, can_evict=True)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [make_gen_request(0), make_gen_request(1), make_gen_request(2)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0
        assert ids(out.paused_requests) == [0]
        assert set(ids(out.recompute_paused_requests)) == {1, 2}


# ===========================================================================
# can_schedule
# ===========================================================================


class TestCanSchedule:
    def test_always_true(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr)
        assert sched.can_schedule([make_gen_request(0)]) is True

    def test_empty_list(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr)
        assert sched.can_schedule([]) is True


# ===========================================================================
# Non-chunked Context: Prepare Before Budget
# ===========================================================================


class TestPrepareBeforeBudget:
    def test_block_reuse_reduces_budget(self):
        """prepare_context reduces context_remaining_length via block reuse."""

        def prepare_with_reuse(req):
            req.context_remaining_length = 500  # reduced from 1000
            return True

        mgr = make_kv_cache_manager(prepare_context_fn=prepare_with_reuse)
        sched = make_scheduler(mgr, max_num_tokens=600)
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]

    def test_without_reuse_budget_would_fail(self):
        """Without block reuse, 1000 > 800 would fail. With reuse → 500 ≤ 800."""

        def prepare_with_reuse(req):
            req.context_remaining_length = 500
            return True

        mgr = make_kv_cache_manager(prepare_context_fn=prepare_with_reuse)
        sched = make_scheduler(mgr, max_num_tokens=800)
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]

    def test_prefix_aware_scheduling_disabled_charges_pre_reuse_tokens(self) -> None:
        """Actual KV resize uses post-reuse length, but scheduler budget uses the pre-reuse length."""
        resize_calls: list[int] = []

        def prepare_with_reuse(req: Mock) -> bool:
            req.context_remaining_length = 500
            return True

        def track_resize(req: Mock, num_tokens: int) -> bool:
            resize_calls.append(num_tokens)
            return True

        mgr = make_kv_cache_manager(
            prepare_context_fn=prepare_with_reuse,
            resize_context_fn=track_resize,
        )
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            enable_prefix_aware_scheduling=False,
        )
        req = make_ctx_request(0, context_remaining_length=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert resize_calls == [500]

        mgr = make_kv_cache_manager(prepare_context_fn=prepare_with_reuse)
        sched = make_scheduler(
            mgr,
            max_num_tokens=1000,
            enable_prefix_aware_scheduling=False,
        )
        gen = make_gen_request(1)
        ctx = make_ctx_request(2, context_remaining_length=1000)
        out = sched.schedule_request([gen, ctx], set())
        assert ids(out.generation_requests) == [1]
        assert ids(out.context_requests) == []


# ===========================================================================
# Edge Cases
# ===========================================================================


class TestEdgeCases:
    def test_empty_active_requests(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        out = sched.schedule_request([], set())
        assert out.num_fitting_requests == 0

    def test_single_request_each_type(self):
        """Single gen, ctx, encoder each scheduled correctly."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        # Single gen
        out = sched.schedule_request([make_gen_request(0)], set())
        assert len(out.generation_requests) == 1
        # Single ctx
        out = sched.schedule_request([make_ctx_request(1, 100)], set())
        assert len(out.context_requests) == 1
        # Single encoder (needs widened state range)
        enc_sched = make_encoder_scheduler(mgr, max_num_tokens=1000)
        out = enc_sched.schedule_request([make_encoder_request(2, 50)], set())
        assert len(out.encoder_requests) == 1
        assert len(out.context_requests) == 0

    def test_all_inflight(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=100)
        reqs = [make_gen_request(0), make_gen_request(1)]
        out = sched.schedule_request(reqs, {0, 1})
        assert out.num_fitting_requests == 0

    def test_max_num_tokens_zero(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=0)
        reqs = [make_gen_request(0)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 0

    def test_max_batch_size_zero(self):
        """max_batch_size=0 → nothing scheduled."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000, max_batch_size=0)
        reqs = [make_gen_request(0), make_ctx_request(1, 50)]
        out = sched.schedule_request(reqs, set())
        assert out.num_fitting_requests == 0

    def test_very_large_batch(self):
        """gen requests with sufficient budget → all scheduled."""
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_batch_size=2000, max_num_tokens=2000)
        reqs = [make_gen_request(i) for i in range(1000)]
        out = sched.schedule_request(reqs, set())
        assert len(out.generation_requests) == 1000

    def test_interleaved_states(self):
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=1000)
        reqs = [
            make_filtered_request(0, state_value=0),
            make_disagg_request(1),
            make_gen_request(2),
            make_filtered_request(3, state_value=GEN_TO_COMPLETE),
            make_ctx_request(4, context_remaining_length=100),
        ]
        out = sched.schedule_request(reqs, set())
        assert ids(out.fitting_disagg_gen_init_requests) == [1]
        assert ids(out.generation_requests) == [2]
        assert ids(out.context_requests) == [4]


# ===========================================================================
# Block Reuse Boundary Alignment (Chunked + Partial Reuse)
# ===========================================================================


class TestPartialReuse:
    """Verify chunked context behaviour when context_current_position is not
    block-aligned (partial reuse scenario).  Block boundary alignment is NOT
    performed by the scheduler — the KV cache manager handles it internally."""

    def test_partial_reuse_no_block_alignment(self):
        """Partial reuse sets context_current_position=50 (not block-aligned).
        tokens_per_block=64, chunk_unit_size=64, max_num_tokens=128.
        remaining after reuse = 950.
        chunk_size = min(128, 950) = 128 → unit round: 128//64*64 = 128.
        No block boundary floor — chunk_size stays 128.
        """

        def prepare_with_partial_reuse(req):
            req.context_current_position = 50
            req.context_remaining_length = 950  # 1000 - 50
            return True

        mgr = make_kv_cache_manager(
            tokens_per_block=64, prepare_context_fn=prepare_with_partial_reuse
        )
        sched = make_scheduler(mgr, max_num_tokens=128, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=1000, prompt_len=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        assert req.context_chunk_size == 128

    def test_block_aligned_position_no_change(self):
        """When context_current_position is already block-aligned (full block
        reuse), chunk_size should not be further adjusted."""

        def prepare_with_full_reuse(req):
            req.context_current_position = 128  # 2 * 64, block-aligned
            req.context_remaining_length = 872  # 1000 - 128
            return True

        mgr = make_kv_cache_manager(tokens_per_block=64, prepare_context_fn=prepare_with_full_reuse)
        sched = make_scheduler(mgr, max_num_tokens=300, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=1000, prompt_len=1000)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # 300 // 64 * 64 = 256 (unit round only)
        assert req.context_chunk_size == 256

    def test_partial_reuse_last_chunk_no_alignment(self):
        """Last chunk should NOT be rounded — all remaining tokens must be
        processed regardless of block boundary."""

        def prepare_with_partial_reuse(req):
            req.context_current_position = 50
            req.context_remaining_length = 80  # 130 - 50
            return True

        mgr = make_kv_cache_manager(
            tokens_per_block=64, prepare_context_fn=prepare_with_partial_reuse
        )
        sched = make_scheduler(mgr, max_num_tokens=500, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=130, prompt_len=130)
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == [0]
        # 80 <= 500 budget, 80 == remaining → last chunk, no rounding
        assert req.context_chunk_size == 80

    def test_partial_reuse_resize_uses_chunk_size(self):
        """Verify resize_context is called with the chunk_size directly
        (no block boundary alignment by the scheduler)."""
        resize_calls = []

        def prepare_with_partial_reuse(req):
            req.context_current_position = 50
            req.context_remaining_length = 950
            return True

        def track_resize(req, n):
            resize_calls.append(n)
            return True

        mgr = make_kv_cache_manager(
            tokens_per_block=64,
            prepare_context_fn=prepare_with_partial_reuse,
            resize_context_fn=track_resize,
        )
        sched = make_scheduler(mgr, max_num_tokens=128, ctx_chunk_config=(None, 64))
        req = make_ctx_request(0, context_remaining_length=1000, prompt_len=1000)
        sched.schedule_request([req], set())
        # resize receives chunk_size directly (128), no block alignment
        assert resize_calls == [128]

    def test_partial_reuse_budget_accounting(self):
        """Token budget should account for the chunk_size as-is.
        pos=50, budget=80, remaining=950 → chunk=64 (unit round of 80).
        No block boundary floor — chunk stays 64.
        64 + 1(gen) = 65 <= 80: gen fits.
        """

        def prepare_with_partial_reuse(req):
            if req.request_id == 0:
                req.context_current_position = 50
                req.context_remaining_length = 950
            return True

        mgr = make_kv_cache_manager(
            tokens_per_block=64, prepare_context_fn=prepare_with_partial_reuse
        )
        sched = make_scheduler(mgr, max_num_tokens=80, ctx_chunk_config=(None, 64))
        ctx = make_ctx_request(0, context_remaining_length=1000, prompt_len=1000)
        gen = make_gen_request(1)  # 1 token
        out = sched.schedule_request([ctx, gen], set())
        assert ids(out.context_requests) == [0]
        assert ctx.context_chunk_size == 64
        # 64 + 1 = 65 <= 80: gen fits
        assert ids(out.generation_requests) == [1]


# ===========================================================================
# Bidirectional-MM chunk alignment (Gemma4-style)
# ===========================================================================


class TestMultimodalAwareChunkingV2:
    """Tests for ``KVCacheV2Scheduler._align_chunk_to_mm_block`` — keeps
    bidirectional MM blocks intact across chunk boundaries via snap-up,
    snap-down, or last-resort straddle. Gated on the
    ``mm_bidirectional_blocks`` marker propagated from the input processor."""

    @staticmethod
    def _build_cumsum(prompt_len, mm_runs):
        """Build the int64 [P] embed-mask cumsum tensor (INCLUSIVE convention,
        matching ``inputs/registry.py:embed_mask.cumsum(0)`` and
        ``MultimodalRuntimeData``).

        ``mm_runs`` is a list of half-open ``(start, end)`` ranges marking
        embed_mask=1 positions.
        """
        import torch

        mask = torch.zeros(prompt_len, dtype=torch.int64)
        for start, end in mm_runs:
            mask[start:end] = 1
        return mask.cumsum(0, dtype=torch.int64)

    def _make_mm_req(self, request_id, context_remaining, mm_runs, *, bidirectional=True):
        req = make_ctx_request(
            request_id,
            context_remaining_length=context_remaining,
            prompt_len=context_remaining,
        )
        req.py_multimodal_data = {
            "multimodal_embed_mask_cumsum": self._build_cumsum(context_remaining, mm_runs),
            "mm_bidirectional_blocks": bidirectional,
        }
        return req

    def _make_sched(self, *, chunk_unit_size=4, max_num_tokens=128):
        mgr = make_kv_cache_manager(tokens_per_block=chunk_unit_size)
        return make_scheduler(
            mgr,
            max_num_tokens=max_num_tokens,
            ctx_chunk_config=(None, chunk_unit_size),
        )

    # ---- snap-up ----

    def test_snap_up_extends_chunk_to_block_end(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=64)
        req = self._make_mm_req(0, context_remaining=32, mm_runs=[(8, 20)])
        # Chunk ends at pos 12, mid-block. Block ends at 20 (unit-aligned).
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=12, remaining_budget=64, context_remaining=32
        )
        assert out == 20

    def test_snap_up_rounds_up_past_unaligned_block_end(self):
        sched = self._make_sched(chunk_unit_size=8, max_num_tokens=128)
        req = self._make_mm_req(0, context_remaining=64, mm_runs=[(8, 21)])
        # Block ends at 21 → round up to 24.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=16, remaining_budget=128, context_remaining=64
        )
        assert out == 24

    def test_snap_up_two_adjacent_blocks_only_swallows_first(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=128)
        req = self._make_mm_req(0, context_remaining=64, mm_runs=[(8, 20), (24, 40)])
        # Chunk ends at 12, mid-block-A. Snap-up should reach end of block A
        # (20) only — text gap [20, 24) breaks the run.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=12, remaining_budget=128, context_remaining=64
        )
        assert out == 20

    # ---- snap-down ----

    def test_snap_down_when_budget_exceeded(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=128)
        req = self._make_mm_req(0, context_remaining=64, mm_runs=[(16, 60)])
        # Snap-up needs 60 (block end is unit-aligned), but budget is 33 →
        # snap-down to block start = 16.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=32, remaining_budget=33, context_remaining=64
        )
        assert out == 16

    def test_snap_down_floors_to_chunk_unit_size(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=128)
        req = self._make_mm_req(0, context_remaining=64, mm_runs=[(17, 60)])
        # Snap-up needs 60, budget is 33. Block start = 17 → floor to 16.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=32, remaining_budget=33, context_remaining=64
        )
        assert out == 16

    def test_snap_down_when_max_context_length_exceeded(self):
        # max_context_length is set from max_num_tokens by V2.
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=20)
        # block_size = 22 - 4 = 18 ≤ max_context_length=20 (no impossibility
        # raise), but round_up(22, 4) = 24 > 20, so snap-up busts max ctx →
        # snap-down to block_start=4.
        req = self._make_mm_req(0, context_remaining=64, mm_runs=[(4, 22)])
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=16, remaining_budget=200, context_remaining=64
        )
        assert out == 4

    def test_up_block_end_clamps_to_prompt_end(self):
        """Block runs to (prompt_len-1); round-up of block_end_abs must be
        clamped to prompt_len so up_chunk_size doesn't exceed context_remaining.
        """
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=512)
        # context_remaining=21, MM block at [8, 21). End_abs=12 is mid-block;
        # block walks to 21 (=prompt_len). Without the min() clamp, round-up
        # would push to 24 > prompt_len.
        req = self._make_mm_req(0, context_remaining=21, mm_runs=[(8, 21)])
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=12, remaining_budget=512, context_remaining=21
        )
        assert out == 21  # snap-up to prompt end (last chunk, no round-up)

    # ---- impossibility (block > max_context_length) ----

    def test_raises_when_block_exceeds_max_context_length(self):
        """A bidirectional MM block bigger than max_context_length cannot
        ever fit in a chunk; deferring would livelock. Raise a clear
        ValueError so the user sees the misconfiguration immediately."""
        # max_context_length = max_num_tokens = 16, but block is 60 tok.
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=16)
        req = self._make_mm_req(0, context_remaining=128, mm_runs=[(8, 68)])
        with pytest.raises(ValueError, match=r"exceeds max_context_length=16"):
            sched._align_chunk_to_mm_block(
                req, chunk_size=12, remaining_budget=16, context_remaining=128
            )

    # ---- last-resort defer ----

    def test_last_resort_defers_when_snap_down_would_starve(self):
        """Block at chunk left edge + snap-up doesn't fit + snap-down would
        zero → return 0 so caller SKIPs the request this iteration. Better
        than straddling and corrupting bidirectional attention."""
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=128)
        # Block from 0 to 60 → block_start = 0 = lo → snap-down impossible.
        req = self._make_mm_req(0, context_remaining=64, mm_runs=[(0, 60)])
        # Snap-up needs 60 but budget=33 → snap-down → block_start=0 → defer.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=32, remaining_budget=33, context_remaining=64
        )
        assert out == 0

    # ---- gates ----

    def test_no_op_when_bidirectional_flag_false(self):
        """Causal-MM models (most VLMs) — flag False suppresses alignment."""
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=64)
        req = self._make_mm_req(0, context_remaining=32, mm_runs=[(8, 20)], bidirectional=False)
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=12, remaining_budget=64, context_remaining=32
        )
        assert out == 12

    def test_no_op_when_no_multimodal_data(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=64)
        req = make_ctx_request(0, context_remaining_length=32, prompt_len=32)
        # py_multimodal_data unset
        req.py_multimodal_data = None
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=12, remaining_budget=64, context_remaining=32
        )
        assert out == 12

    def test_no_op_when_cumsum_missing(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=64)
        req = make_ctx_request(0, context_remaining_length=32, prompt_len=32)
        req.py_multimodal_data = {"mm_bidirectional_blocks": True}
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=12, remaining_budget=64, context_remaining=32
        )
        assert out == 12

    def test_no_op_when_boundary_not_in_block(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=64)
        req = self._make_mm_req(0, context_remaining=32, mm_runs=[(8, 20)])
        # Chunk ends at 8: pos 7 is non-MM (specials), pos 8 is MM — boundary
        # is at block start, not mid-block. Helper returns chunk untouched.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=8, remaining_budget=64, context_remaining=32
        )
        assert out == 8

    def test_no_op_when_chunk_reaches_prompt_end(self):
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=64)
        req = self._make_mm_req(0, context_remaining=32, mm_runs=[(8, 20)])
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=32, remaining_budget=64, context_remaining=32
        )
        assert out == 32

    # ---- mid-prompt (partial reuse) ----

    def test_aligns_relative_to_context_current_position(self):
        """When block reuse moved context_current_position past 0, the helper
        must reason in absolute prompt coordinates (cumsum is indexed there)."""
        sched = self._make_sched(chunk_unit_size=4, max_num_tokens=128)
        prompt_len = 96  # full prompt; first 32 already cached
        req = make_ctx_request(0, context_remaining_length=64, prompt_len=prompt_len)
        req.py_multimodal_data = {
            "multimodal_embed_mask_cumsum": self._build_cumsum(prompt_len, [(40, 56)]),
            "mm_bidirectional_blocks": True,
        }
        req.context_current_position = 32  # 32 tokens already cached
        # Remaining starts at absolute pos 32. Chunk_size=16 → end_abs=48
        # which lands mid-block [40,56). Snap-up to 56 (unit-aligned) →
        # chunk_size = 56 - 32 = 24.
        out = sched._align_chunk_to_mm_block(
            req, chunk_size=16, remaining_budget=128, context_remaining=64
        )
        assert out == 24

    # ---- end-to-end: defer propagates as SKIP through schedule_request ----

    def test_defer_skips_request_in_schedule_request(self):
        """When alignment returns 0 (last-resort defer), the caller must SKIP
        the request — it must not appear in scheduled context_requests, and
        resize_context must not be called for it."""
        # block_size=18 ≤ max_context_length=20 (no impossibility raise),
        # but unit_size=8 round-up pushes up_block_end to 24 > 20, so
        # snap-up fails. Block at lo=0 → snap-down zeros → defer.
        resize_calls = []

        def track_resize(req, n):
            resize_calls.append((req.request_id, n))
            return True

        mgr = make_kv_cache_manager(tokens_per_block=8, resize_context_fn=track_resize)
        sched = make_scheduler(mgr, max_num_tokens=20, ctx_chunk_config=(None, 8))
        req = self._make_mm_req(0, context_remaining=32, mm_runs=[(0, 18)])
        out = sched.schedule_request([req], set())
        assert ids(out.context_requests) == []
        assert resize_calls == []  # SKIP path: no commit to KV cache


class TestPrefixAwareSkip:
    """Prefix-aware skip — v2 port of v1's ``beneficialToSkip``.

    Requests that would contribute the same not-yet-cached block are admitted
    one per iteration, so the later ones reuse the block instead of recomputing
    the shared prefix.
    """

    @staticmethod
    def _keyed_manager(keys, **kwargs):
        """Manager whose probe returns ``keys[request_id]`` (None if absent).

        Turns on the two settings the skip is gated behind; every other factory
        call site keeps the shared defaults, under which the skip never fires.
        """
        kwargs.setdefault("enable_block_reuse", True)
        kwargs.setdefault("block_reuse_policy", BlockReusePolicy.ALL_REUSABLE)
        return make_kv_cache_manager(
            first_new_block_fn=lambda req: keys.get(req.request_id), **kwargs
        )

    def test_duplicate_prefix_deferred(self):
        """Two requests sharing a first new block → only the first is admitted."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0]

    def test_deferred_request_admitted_next_iteration(self):
        """The deferral lasts exactly one iteration: once the contributor is no
        longer pending, the duplicate goes through."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        req0, req1 = make_ctx_request(0, 500), make_ctx_request(1, 500)
        assert ids(sched.schedule_request([req0, req1], set()).context_requests) == [0]
        # Next iteration: req0 is prefilling in-flight, req1 now reuses the
        # committed block, so its first new block has moved on.
        mgr.probe_first_new_block_key.side_effect = lambda req: {0: b"blockA", 1: b"blockB"}.get(
            req.request_id
        )
        req0.is_first_context_chunk = False
        out = sched.schedule_request([req0, req1], {0})
        assert ids(out.context_requests) == [1]

    def test_distinct_prefixes_not_deferred(self):
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockB"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 1]

    def test_three_duplicates_admit_one(self):
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA", 2: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(i, 100) for i in range(3)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0]

    def test_no_full_block_never_deferred(self):
        """A probe of None (partial block / reuse off) never defers anything."""
        mgr = self._keyed_manager({})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 1]

    @pytest.mark.parametrize(
        "policy", [BlockReusePolicy.PER_REQUEST, BlockReusePolicy.PER_CONVERSATION]
    )
    def test_non_all_reusable_policy_never_defers(self, policy):
        """Outside ALL_REUSABLE a deferral cannot be repaid, so it must not happen.

        Hybrid/SSM models are the live case: any mamba layer downgrades the policy
        to PER_REQUEST, after which blocks are committed only at a snapshot
        boundary or at the end of the whole context. A duplicate deferred behind
        such a contributor waits out its entire prefill, and if it diverges before
        the contributor's end it then reuses nothing at all.
        """
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"}, block_reuse_policy=policy)
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 1]

    @pytest.mark.parametrize(
        "policy", [BlockReusePolicy.PER_REQUEST, BlockReusePolicy.PER_CONVERSATION]
    )
    def test_non_all_reusable_policy_issues_no_probe(self, policy):
        """The gate is checked before probing, so a gated-off run costs nothing.

        v2 has no block-budget consumer to amortise the radix walk against, so a
        probe that cannot change a decision is pure overhead per request per
        iteration.
        """
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"}, block_reuse_policy=policy)
        sched = make_scheduler(mgr, max_num_tokens=10000)
        sched.schedule_request([make_ctx_request(0, 500), make_ctx_request(1, 500)], set())
        mgr.probe_first_new_block_key.assert_not_called()

    def test_all_reusable_policy_still_defers(self):
        """The gate is a policy check, not a blanket disable."""
        mgr = self._keyed_manager(
            {0: b"blockA", 1: b"blockA"}, block_reuse_policy=BlockReusePolicy.ALL_REUSABLE
        )
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0]

    def test_disabled_by_prefix_aware_flag(self):
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000, enable_prefix_aware_scheduling=False)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 1]
        mgr.probe_first_new_block_key.assert_not_called()

    def test_disabled_without_block_reuse(self):
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"}, enable_block_reuse=False)
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0, 1]
        mgr.probe_first_new_block_key.assert_not_called()

    def test_vswa_still_skips(self):
        """No VSWA gate in v2 (unlike v1, whose analyzePrefixReuse asserts on
        variable-window managers): probe_reuse is window-aware, so the skip is
        expected to fire here. Guards against re-adding a v1-style gate."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"}, is_vswa=True)
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0]

    def test_in_flight_chunked_context_seeds_the_set(self):
        """A context request already prefilling cannot be skipped, so what it is
        about to commit defers a fresh duplicate (pre-pass path)."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        in_flight = make_ctx_request(0, 500, is_first_context_chunk=False)
        fresh = make_ctx_request(1, 500)
        out = sched.schedule_request([in_flight, fresh], {0})
        assert ids(out.context_requests) == []

    def test_contributor_failure_does_not_defer_duplicate(self):
        """Phase-3 property, and the v1 bug this port deliberately does not
        inherit: a request that fails after the check registers nothing, so its
        duplicate is still admitted in the same iteration."""
        mgr = self._keyed_manager(
            {0: b"blockA", 1: b"blockA"},
            resize_context_fn=lambda req, n: req.request_id != 0,
        )
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [1]

    def test_skip_happens_before_prepare_context(self):
        """A deferral must cost nothing: v2 allocates inline, so the skip has to
        land ahead of prepare_context/resize_context."""
        prepared, resized = [], []
        mgr = self._keyed_manager(
            {0: b"blockA", 1: b"blockA"},
            prepare_context_fn=lambda req: prepared.append(req.request_id) or True,
            resize_context_fn=lambda req, n: resized.append(req.request_id) or True,
        )
        sched = make_scheduler(mgr, max_num_tokens=10000)
        out = sched.schedule_request([make_ctx_request(0, 500), make_ctx_request(1, 500)], set())
        assert ids(out.context_requests) == [0]
        assert prepared == [0]
        assert resized == [0]

    def test_single_candidate_is_not_probed(self):
        """Cheap early-out: with one candidate and nothing in flight, no probe
        can change the outcome, so none is issued."""
        mgr = self._keyed_manager({0: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        out = sched.schedule_request([make_ctx_request(0, 500)], set())
        assert ids(out.context_requests) == [0]
        mgr.probe_first_new_block_key.assert_not_called()

    def test_generation_requests_are_not_probed(self):
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        out = sched.schedule_request([make_gen_request(0), make_gen_request(1)], set())
        assert len(out.generation_requests) == 2
        mgr.probe_first_new_block_key.assert_not_called()

    def test_chunked_context_duplicate_deferred(self):
        """Same behaviour under chunked prefill."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"}, tokens_per_block=8)
        sched = make_scheduler(mgr, max_num_tokens=64, ctx_chunk_config=(None, 8))
        reqs = [make_ctx_request(0, 128), make_ctx_request(1, 128)]
        out = sched.schedule_request(reqs, set())
        assert ids(out.context_requests) == [0]

    @pytest.mark.parametrize("remaining_tokens", [0, 1, 63])
    def test_token_budget_exhaustion_avoids_pending_prefix_probes(
        self, remaining_tokens: int
    ) -> None:
        """After one chunk fills the budget, pending prompts need no radix walks."""
        reqs = [make_ctx_request(0, 64)] + [make_ctx_request(i, 128) for i in range(1, 20)]
        mgr = self._keyed_manager({i: str(i).encode() for i in range(20)})
        sched = make_scheduler(
            mgr, max_num_tokens=64 + remaining_tokens, ctx_chunk_config=(None, 64)
        )

        out = sched.schedule_request(reqs, set())

        assert ids(out.context_requests) == [0]
        mgr.probe_first_new_block_key.assert_called_once_with(reqs[0])
        mgr.prepare_context.assert_called_once_with(reqs[0])

    def test_generation_exhausts_context_budget_before_any_probe(self) -> None:
        mgr = self._keyed_manager({1: b"a", 2: b"b"})
        sched = make_scheduler(mgr, max_num_tokens=1, ctx_chunk_config=(None, 64))
        reqs = [make_gen_request(0), make_ctx_request(1, 128), make_ctx_request(2, 128)]

        out = sched.schedule_request(reqs, set())

        assert ids(out.generation_requests) == [0]
        assert not out.context_requests
        mgr.probe_first_new_block_key.assert_not_called()
        mgr.prepare_context.assert_not_called()

    @pytest.mark.parametrize("policy", [None, ContextChunkingPolicy.FORCE_CHUNK])
    def test_unlimited_chunk_budget_still_probes_and_schedules(
        self, policy: ContextChunkingPolicy | None
    ) -> None:
        mgr = self._keyed_manager({0: b"a", 1: b"b"})
        sched = make_scheduler(mgr, max_num_tokens=None, ctx_chunk_config=(policy, 64))
        reqs = [make_ctx_request(0, 128), make_ctx_request(1, 128)]

        out = sched.schedule_request(reqs, set())

        assert ids(out.context_requests) == [0, 1]
        assert [req.context_chunk_size for req in reqs] == [128, 128]
        assert mgr.probe_first_new_block_key.call_args_list == [call(req) for req in reqs]
        assert mgr.prepare_context.call_args_list == [call(req) for req in reqs]

    def test_budget_skip_preserves_existing_context_claim(self) -> None:
        mgr = self._keyed_manager({1: b"a", 2: b"b"})
        sched = make_scheduler(mgr, max_num_tokens=1, ctx_chunk_config=(None, 64))
        req = make_ctx_request(1, 128, prompt_len=192)
        req.context_current_position = 64
        req.context_chunk_size = 64
        cache = mgr.kv_cache_map[req.py_request_id]

        out = sched.schedule_request([make_gen_request(0), req, make_ctx_request(2, 128)], set())

        assert ids(out.generation_requests) == [0]
        assert not out.context_requests
        mgr.probe_first_new_block_key.assert_not_called()
        mgr.prepare_context.assert_not_called()
        mgr.free_resources.assert_not_called()
        mgr.suspend_request.assert_not_called()
        assert mgr.kv_cache_map[req.py_request_id] is cache
        assert cache.is_active
        assert not cache.mock_calls
        assert req.context_current_position == 64
        assert req.context_remaining_length == 128
        assert req.context_chunk_size == 64
        assert req.is_first_context_chunk
        assert not req.mock_calls

    def test_small_context_budget_still_allows_encoder_request(self) -> None:
        mgr = self._keyed_manager({0: b"a", 1: b"b"})
        sched = make_encoder_scheduler(mgr, max_num_tokens=16, ctx_chunk_config=(None, 64))
        reqs = [make_ctx_request(0, 128), make_ctx_request(1, 128), make_encoder_request(2, 16)]

        out = sched.schedule_request(reqs, set())

        assert not out.context_requests
        assert ids(out.encoder_requests) == [2]
        mgr.probe_first_new_block_key.assert_not_called()

    def test_force_chunk_probes_when_budget_is_smaller_than_chunk_unit(self) -> None:
        mgr = self._keyed_manager({0: b"a", 1: b"b"})
        sched = make_scheduler(
            mgr, max_num_tokens=16, ctx_chunk_config=(ContextChunkingPolicy.FORCE_CHUNK, 64)
        )
        reqs = [make_ctx_request(0, 16), make_ctx_request(1, 16)]
        reqs[0].expect_snapshot_points = [16]

        out = sched.schedule_request(reqs, set())

        assert ids(out.context_requests) == [0]
        assert reqs[0].context_chunk_size == 16
        mgr.probe_first_new_block_key.assert_called_once_with(reqs[0])

    def test_scheduled_chunk_continuation_defers_later_duplicate(self):
        """A continuation that is not yet in flight registers once scheduled, so
        a duplicate examined after it still defers."""
        mgr = self._keyed_manager({0: b"blockA", 1: b"blockA"}, tokens_per_block=8)
        sched = make_scheduler(mgr, max_num_tokens=10000, ctx_chunk_config=(None, 8))
        continuation = make_ctx_request(0, 500, is_first_context_chunk=False)
        duplicate = make_ctx_request(1, 500)
        out = sched.schedule_request([continuation, duplicate], set())
        assert ids(out.context_requests) == [0]

    def test_failing_chunk_continuation_does_not_defer_duplicate(self):
        """The same guarantee as for first-chunk contributors: a continuation
        that is not in flight and fails to schedule registers nothing."""
        mgr = self._keyed_manager(
            {0: b"blockA", 1: b"blockA"},
            tokens_per_block=8,
            resize_context_fn=lambda req, n: req.request_id != 0,
        )
        sched = make_scheduler(mgr, max_num_tokens=10000, ctx_chunk_config=(None, 8))
        continuation = make_ctx_request(0, 500, is_first_context_chunk=False)
        duplicate = make_ctx_request(1, 500)
        out = sched.schedule_request([continuation, duplicate], set())
        assert ids(out.context_requests) == [1]

    def test_deferral_never_empties_the_batch_alone(self):
        """A deferral must not be the reason an iteration schedules nothing --
        that is what the deadlock detector reports as a hang. Deferring is only
        allowed behind a contributor that runs this iteration."""
        mgr = self._keyed_manager(
            {0: b"blockA", 1: b"blockA"},
            resize_context_fn=lambda req, n: False,
        )
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = [make_ctx_request(0, 500), make_ctx_request(1, 500)]
        out = sched.schedule_request(reqs, set())
        # Both attempted, neither deferred on behalf of a failed contributor.
        assert ids(out.context_requests) == []
        assert mgr.resize_context.call_count == 2

    def test_deferral_behind_an_inflight_contributor_is_not_a_stall(self):
        """Deferring is progress when the contributor is the one in flight.

        Nothing reaches a scheduled list on such a pass, but the duplicate
        stays in pending_ctx and still counts as a candidate, so without an
        explicit signal the detector reads a working engine as hung.
        """
        mgr = self._keyed_manager({5: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        sched._DEADLOCK_STALL_ITERS = 3
        contributor = make_ctx_request(5, 100, is_first_context_chunk=False)
        duplicate = make_ctx_request(1, 500)
        reqs = [duplicate, contributor]

        for _ in range(sched._DEADLOCK_STALL_ITERS + 1):
            out = sched.schedule_request(reqs, {5})
            assert ids(out.context_requests) == []

    def test_registered_contributor_cannot_be_evicted(self):
        """Eviction and deferral cannot collide.

        The pre-pass registers only in-flight context requests, and in-flight
        requests are never eviction victims (``_is_evictable``), so a deferral
        is never paid to a contributor that this same iteration pauses.
        """
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1  # first gen alloc fails → forces eviction

        mgr = self._keyed_manager({5: b"blockA", 1: b"blockA"}, try_allocate_generation_fn=alloc_fn)
        sched = make_scheduler(mgr, max_num_tokens=1000)
        contributor = make_ctx_request(5, 100, is_first_context_chunk=False)
        duplicate = make_ctx_request(1, 500)
        out = sched.schedule_request(
            [make_gen_request(0), duplicate, contributor, make_gen_request(99)], {5}
        )
        assert ids(out.context_requests) == []  # duplicate deferred behind the contributor
        assert 5 not in ids(out.paused_requests)  # ... which could not be evicted

    def test_evicted_continuation_does_not_defer_duplicate(self):
        """A continuation evicted from the tail never reaches Phase 2, so it
        registers nothing and the duplicate behind it is still admitted."""
        call_count = [0]

        def alloc_fn(req):
            call_count[0] += 1
            return call_count[0] != 1

        mgr = self._keyed_manager(
            {99: b"blockA", 1: b"blockA"}, try_allocate_generation_fn=alloc_fn
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        duplicate = make_ctx_request(1, 500)
        victim = make_ctx_request(99, 100, is_first_context_chunk=False)
        out = sched.schedule_request([make_gen_request(0), duplicate, victim], set())
        assert ids(out.paused_requests) == [99]
        assert ids(out.context_requests) == [1]

    def test_recompute_paused_request_does_not_defer_duplicate(self):
        """Same guarantee for the recompute-pause path: a request paused for
        recompute is not in flight, so it never seeds the contributed set."""
        mgr = self._keyed_manager(
            {5: b"blockA", 1: b"blockA"},
            try_allocate_generation_fn=lambda req: False,
            can_evict=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        duplicate = make_ctx_request(1, 500)
        paused_candidate = make_ctx_request(5, 100, is_first_context_chunk=False)
        out = sched.schedule_request([make_gen_request(0), duplicate, paused_candidate], set())
        # Whatever happened to the gen request, the duplicate was never deferred
        # on behalf of a request that this iteration paused.
        assert 1 not in ids(out.paused_requests)
        assert ids(out.context_requests) in ([1], [])


@pytest.mark.parametrize("chunked", [False, True])
def test_connector_credit_admits_another_request(chunked: bool) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import BudgetTracker

    def run_with_offer(offered_tokens: int) -> tuple[object, list[int], Mock]:
        mgr = make_kv_cache_manager(tokens_per_block=32, enable_block_reuse=True)
        mgr.is_draft = False
        connector = Mock(prefix_reservations_enabled=True, capacity_only=False)
        connector.should_add_sequence.return_value = True
        connector.reserve_prefix.side_effect = lambda req, local_end: (
            SimpleNamespace(start=local_end, end=local_end + offered_tokens)
            if offered_tokens
            else None
        )
        connector.trim_prefix_reservation.side_effect = lambda req, start, end: SimpleNamespace(
            start=start, end=end
        )
        mgr.kv_connector_manager = connector
        for name in (
            "_connector_reservations_enabled",
            "_connector_may_serve",
            "_prepare_connector_prefix_reservation",
        ):
            setattr(mgr, name, getattr(KVCacheManagerV2, name).__get__(mgr))
        mgr.prepare_context.side_effect = KVCacheManagerV2.prepare_context.__get__(mgr)
        requests = [
            LlmRequest(
                request_id=request_id,
                max_new_tokens=1,
                input_tokens=list(range(request_id * 100, request_id * 100 + 96)),
                sampling_config=SamplingConfig(1),
                is_streaming=False,
            )
            for request_id in (1, 2)
        ]
        for req in requests:
            mgr.kv_cache_map[req.request_id].num_committed_tokens = 0
        scheduler = make_scheduler(
            mgr,
            max_num_tokens=64 if chunked else 128,
            ctx_chunk_config=(None, 32) if chunked else None,
        )
        original_commit = BudgetTracker.commit
        with patch.object(
            BudgetTracker, "commit", autospec=True, side_effect=original_commit
        ) as commit:
            output = scheduler.schedule_request(requests, set())
        charges = [entry.args[2] for entry in commit.call_args_list]
        connector.accept_prefix_load.assert_not_called()
        return output, charges, mgr

    baseline, baseline_charges, _ = run_with_offer(0)
    credited, credited_charges, manager = run_with_offer(64)

    assert ids(baseline.context_requests) == [1]
    assert baseline_charges == [64 if chunked else 96]
    assert ids(credited.context_requests) == [1, 2]
    assert credited_charges == [32, 32]
    assert [call.args[1] for call in manager.resize_context.call_args_list] == [32, 32]


def test_pending_connector_load_is_not_a_recompute_or_eviction_victim() -> None:
    manager = make_kv_cache_manager(can_evict=True)
    connector = Mock()
    connector.has_pending_load.return_value = True
    manager.kv_connector_manager = connector
    request = make_gen_request(1)
    scheduler = make_scheduler(manager)
    assert not scheduler._is_evictable(request, set())
    assert not scheduler._is_recompute_pause_candidate(request, set())


def test_pending_connector_load_does_not_self_evict_or_report_deadlock() -> None:
    manager = make_kv_cache_manager(
        can_evict=True, try_allocate_generation_fn=lambda request: False
    )
    connector = Mock()
    connector.has_pending_load.return_value = True
    manager.kv_connector_manager = connector
    request = make_gen_request(1)
    scheduler = make_scheduler(manager)
    output = scheduler.schedule_request([request], set())
    assert output.generation_requests == []
    assert output.paused_requests == []
    assert output.recompute_paused_requests == []
    manager.suspend_request.assert_not_called()
    manager.free_resources.assert_not_called()


def test_parked_connector_load_keeps_kv_pressure_retryable() -> None:
    manager = make_kv_cache_manager(try_allocate_generation_fn=lambda request: False)
    connector = Mock()
    connector.has_pending_load.side_effect = lambda request: request.request_id == 1
    manager.kv_connector_manager = connector
    loading = make_filtered_request(1, state_value=DISAGG_GEN_TRANS_IN_PROGRESS)
    generation = make_gen_request(2)
    manager.kv_cache_map[2].is_active = False
    scheduler = make_scheduler(manager)
    output = scheduler.schedule_request([loading, generation], set())
    assert output.generation_requests == []
    assert output.recompute_paused_requests == []


class TestBlockedPendingCtxFastPath:
    """The blocked-pending-context fast path (``_pending_ctx_certainly_blocked``).

    A pending context request whose unpaired draft-mirror admission is
    certainly refused (mirror exists, is suspended, draft pool above
    ``max_util_for_resume``) cannot be scheduled this iteration, so the
    prefix-reuse probe and the schedule attempt are skipped for it. The
    contract under test: the skip is decision-neutral — every scheduling
    outcome is identical with the fast path on and off; only the per-pending-
    request work disappears. Preconditions that make it safe (chunked prefill
    only, target cache active, unpaired pool only) each get a test proving the
    full path still runs when they do not hold.
    """

    @staticmethod
    def _managers(keys=None, blocked=frozenset(), cached=frozenset()):
        """Target manager with the prefix skip live, plus an unpaired draft.

        ``blocked``: request ids whose mirror admission is certainly refused
        (the preview answers True and ``admit_mirror`` refuses — consistent,
        as the preview's one-sidedness demands). ``cached``: request ids that
        already hold an ACTIVE target cache from an earlier iteration.
        """
        keys = keys or {}
        mgr = make_kv_cache_manager(
            enable_block_reuse=True,
            block_reuse_policy=BlockReusePolicy.ALL_REUSABLE,
            first_new_block_fn=lambda req: keys.get(req.request_id),
        )
        for req_id in cached:
            mgr.kv_cache_map[req_id]  # auto-creates an ACTIVE entry
        draft_mgr = make_kv_cache_manager()
        draft_mgr.mirror_admission_certainly_blocked.side_effect = (
            lambda req: req.py_request_id in blocked
        )
        draft_mgr.admit_mirror.side_effect = lambda req: req.py_request_id not in blocked
        return mgr, draft_mgr

    @staticmethod
    def _chunked_scheduler(mgr, draft_mgr, **kwargs):
        kwargs.setdefault("max_num_tokens", 64)
        kwargs.setdefault("ctx_chunk_config", (None, 8))
        return make_scheduler(mgr, draft_kv_cache_manager=draft_mgr, **kwargs)

    def test_blocked_requests_are_neither_probed_nor_attempted(self):
        """The saved work: no radix probe, no prepare, no doomed admission."""
        mgr, draft_mgr = self._managers(
            keys={0: b"blockA", 1: b"blockB"}, blocked={0, 1}, cached={0, 1}
        )
        sched = self._chunked_scheduler(mgr, draft_mgr)
        reqs = [make_ctx_request(0, 128), make_ctx_request(1, 128)]

        out = sched.schedule_request(reqs, set())

        assert ids(out.context_requests) == []
        mgr.probe_first_new_block_key.assert_not_called()
        mgr.prepare_context.assert_not_called()
        draft_mgr.admit_mirror.assert_not_called()

    def test_kill_switch_restores_the_full_path(self, monkeypatch):
        """With the env opt-out the blocked requests pay the full path again —
        and end just as unscheduled, which is the identity the skip relies on."""
        monkeypatch.setenv("TLLM_SCHEDULER_DISABLE_BLOCKED_CTX_SKIP", "1")
        mgr, draft_mgr = self._managers(
            keys={0: b"blockA", 1: b"blockB"}, blocked={0, 1}, cached={0, 1}
        )
        sched = self._chunked_scheduler(mgr, draft_mgr)
        reqs = [make_ctx_request(0, 128), make_ctx_request(1, 128)]

        out = sched.schedule_request(reqs, set())

        assert ids(out.context_requests) == []
        assert draft_mgr.admit_mirror.call_count == 2
        assert mgr.probe_first_new_block_key.call_count == 2

    def test_decisions_identical_on_a_synthetic_pending_pile(self, monkeypatch):
        """Fix on vs off over a mixed pile: same schedule, fewer probes."""

        def run(disable_fast_path):
            if disable_fast_path:
                monkeypatch.setenv("TLLM_SCHEDULER_DISABLE_BLOCKED_CTX_SKIP", "1")
            else:
                monkeypatch.delenv("TLLM_SCHEDULER_DISABLE_BLOCKED_CTX_SKIP", raising=False)
            keys = {i: bytes([i]) for i in range(6)}
            mgr, draft_mgr = self._managers(keys=keys, blocked={0, 2, 4}, cached={0, 2, 4})
            sched = self._chunked_scheduler(mgr, draft_mgr, max_num_tokens=512)
            reqs = [make_ctx_request(i, 128) for i in range(6)] + [
                make_gen_request(6),
                make_gen_request(7),
            ]
            out = sched.schedule_request(reqs, set())
            return out, mgr

        out_off, mgr_off = run(disable_fast_path=True)
        out_on, mgr_on = run(disable_fast_path=False)

        assert ids(out_on.context_requests) == ids(out_off.context_requests) == [1, 3, 5]
        assert ids(out_on.generation_requests) == ids(out_off.generation_requests) == [6, 7]
        assert ids(out_on.paused_requests) == ids(out_off.paused_requests) == []
        # The whole point: the blocked half of the pile is no longer probed.
        assert mgr_off.probe_first_new_block_key.call_count == 6
        assert mgr_on.probe_first_new_block_key.call_count == 3

    def test_gate_open_schedules_from_a_fresh_probe(self):
        """No stale state: once admission unblocks, the request is scheduled
        off a probe issued THAT iteration — the dedup deferral still fires."""
        mgr, draft_mgr = self._managers(
            keys={0: b"blockA", 1: b"blockA"}, blocked={0, 1}, cached={0, 1}
        )
        # Token budget for both prompts: with the default 64, request 0's
        # chunk exhausts the budget and the budget-exhaustion fast path
        # (same decision, no probe) would skip request 1 before the dedup
        # deferral this test is about ever sees its probe.
        sched = self._chunked_scheduler(mgr, draft_mgr, max_num_tokens=192)
        reqs = [make_ctx_request(0, 128), make_ctx_request(1, 128)]

        assert ids(sched.schedule_request(reqs, set()).context_requests) == []
        mgr.probe_first_new_block_key.assert_not_called()

        # Draft pool drained below the gate: admission works again.
        draft_mgr.mirror_admission_certainly_blocked.side_effect = lambda req: False
        draft_mgr.admit_mirror.side_effect = lambda req: True

        out = sched.schedule_request(reqs, set())

        # Both were probed afresh; the shared first new block defers request 1.
        assert ids(out.context_requests) == [0]
        assert mgr.probe_first_new_block_key.call_count == 2

    def test_first_sight_request_is_not_skipped(self):
        """No target cache yet: the full path must run, because its
        prepare_context claims reuse pages and creates the mirror."""
        mgr, draft_mgr = self._managers(keys={0: b"blockA", 1: b"blockB"}, blocked={0}, cached={1})
        sched = self._chunked_scheduler(mgr, draft_mgr)

        out = sched.schedule_request([make_ctx_request(0, 128), make_ctx_request(1, 128)], set())

        assert ids(out.context_requests) == [1]
        # Request 0 took the full path (probe + prepare + refused admission).
        assert mgr.prepare_context.call_count == 2
        draft_mgr.admit_mirror.assert_any_call(out.context_requests[0])
        assert draft_mgr.admit_mirror.call_count == 2

    def test_suspended_target_is_not_skipped(self):
        """A suspended target must keep its resume attempt (prepare_context)."""
        mgr, draft_mgr = self._managers(keys={0: b"blockA"}, blocked={0}, cached={0})
        mgr.kv_cache_map[0].is_active = False
        sched = self._chunked_scheduler(mgr, draft_mgr)

        out = sched.schedule_request([make_ctx_request(0, 128)], set())

        assert ids(out.context_requests) == []
        mgr.prepare_context.assert_called_once()

    def test_non_chunked_mode_takes_the_full_path(self):
        """Without chunking a blocked prepare is a STOP, not a SKIP; the fast
        path must not turn that break into a continue."""
        mgr, draft_mgr = self._managers(keys={0: b"blockA", 1: b"blockB"}, blocked={0}, cached={0})
        sched = make_scheduler(mgr, draft_kv_cache_manager=draft_mgr, max_num_tokens=1024)

        out = sched.schedule_request([make_ctx_request(0, 128), make_ctx_request(1, 128)], set())

        # Request 0's refused admission STOPs the loop; request 1 is not
        # attempted — exactly as before the fast path existed.
        assert ids(out.context_requests) == []
        mgr.prepare_context.assert_called_once()
        draft_mgr.admit_mirror.assert_called_once()

    def test_joint_draft_pool_never_consults_the_preview(self):
        """The joint pairing admits through its own calls; the fast path is an
        unpaired-pool optimization and must stay out of the way."""
        mgr = make_kv_cache_manager(enable_joint_kv_cache_reuse=True)
        for req_id in (0,):
            mgr.kv_cache_map[req_id]
        draft_mgr = make_kv_cache_manager()
        draft_mgr.mirror_admission_certainly_blocked.side_effect = lambda req: True
        sched = make_scheduler(
            mgr,
            draft_kv_cache_manager=draft_mgr,
            max_num_tokens=64,
            ctx_chunk_config=(None, 8),
        )

        sched.schedule_request([make_ctx_request(0, 128)], set())

        draft_mgr.mirror_admission_certainly_blocked.assert_not_called()

    def test_no_draft_pool_never_consults_the_target(self):
        """Without a draft pool there is no admission gate to preview: pending
        context requests schedule exactly as before."""
        mgr, _ = self._managers(keys={0: b"blockA"}, cached={0})
        sched = make_scheduler(mgr, max_num_tokens=64, ctx_chunk_config=(None, 8))

        out = sched.schedule_request([make_ctx_request(0, 128)], set())

        assert ids(out.context_requests) == [0]
        mgr.mirror_admission_certainly_blocked.assert_not_called()


class TestMirrorAdmissionPreview:
    """Real-class tests for the KVCacheManagerV2 preview helpers.

    ``has_active_cache`` and ``mirror_admission_certainly_blocked`` are pure
    functions of ``kv_cache_map`` and the pool-utilization gate preview, so
    they are exercised on a bare instance without constructing pools. The
    per-cache objects are mocked the way BOTH backends present them (the C++
    nanobind ``_KVCache`` exposes ``is_active`` but no python-side gate
    method, which is exactly why the preview lives on the manager and asks
    the storage, not the cache object).
    """

    @staticmethod
    def _bare_manager(kv_cache_map, gate_refuses=False):
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        mgr = object.__new__(KVCacheManagerV2)
        mgr.kv_cache_map = kv_cache_map
        mgr._resume_gate_refuses = lambda: gate_refuses
        return mgr

    @staticmethod
    def _req(request_id):
        req = Mock()
        req.py_request_id = request_id
        return req

    @staticmethod
    def _cache(is_active):
        cache = Mock()
        cache.is_active = is_active
        return cache

    def test_no_cache(self):
        mgr = self._bare_manager({}, gate_refuses=True)
        assert mgr.has_active_cache(self._req(0)) is False
        assert mgr.mirror_admission_certainly_blocked(self._req(0)) is False

    def test_active_cache(self):
        """An active mirror admits as a no-op, so it is never 'blocked'."""
        mgr = self._bare_manager({0: self._cache(is_active=True)}, gate_refuses=True)
        assert mgr.has_active_cache(self._req(0)) is True
        assert mgr.mirror_admission_certainly_blocked(self._req(0)) is False

    def test_suspended_cache_blocked_only_while_the_gate_refuses(self):
        refused = self._bare_manager({0: self._cache(is_active=False)}, gate_refuses=True)
        allowed = self._bare_manager({0: self._cache(is_active=False)}, gate_refuses=False)
        assert refused.mirror_admission_certainly_blocked(self._req(0)) is True
        assert allowed.mirror_admission_certainly_blocked(self._req(0)) is False
        # Suspended is never 'active', whatever the gate says.
        assert refused.has_active_cache(self._req(0)) is False

    def test_resume_gate_preview_matches_the_resume_comparison(self):
        """``_resume_gate_refuses`` = max(GPU utilization) > impl threshold —
        the exact comparison ``resume()`` opens with on both backends, with
        the threshold read from the impl's own config."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        mgr = object.__new__(KVCacheManagerV2)
        mgr.impl = Mock()
        mgr.impl.init_config.max_util_for_resume = 0.95

        with patch(
            "tensorrt_llm.runtime.kv_cache_manager_v2._introspection.storage_utilization"
        ) as util:
            util.return_value = [0.20, 0.96]
            assert mgr._resume_gate_refuses() is True
            util.return_value = [0.20, 0.95]  # at the gate is NOT above it
            assert mgr._resume_gate_refuses() is False
            util.return_value = []  # no pool groups: C++ treats as 0.0
            assert mgr._resume_gate_refuses() is False
            util.assert_called_with(mgr.impl, 0)


# ===========================================================================
# Opt-in context admission: prefill-decode interval and shortest prefill first
# ===========================================================================


_INTERVAL_ENV = "TRTLLM_SCHED_PREFILL_DECODE_INTERVAL"
_SPF_ENV = "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST"
_AGING_ENV = "TRTLLM_SCHED_SHORTEST_PREFILL_AGING_FACTOR"
# Any of these (with _SPF_ENV) selects PassAgedShortestPrefillFirstOrder.
_SPF_WAIT_ENV = "TRTLLM_SCHED_SPF_MAX_WAIT_PASSES"
_SPF_AGE_ENV = "TRTLLM_SCHED_SPF_MAX_AGE_PASSES"
_SPF_AGED_LEAD_ENV = "TRTLLM_SCHED_SPF_AGED_LEAD_EVERY"
_SPF_FIRST_CHUNK_WAIT_ENV = "TRTLLM_SCHED_SPF_FIRST_CHUNK_MAX_WAIT_PASSES"
_PASS_AGED_ENVS = (_SPF_WAIT_ENV, _SPF_AGE_ENV, _SPF_AGED_LEAD_ENV, _SPF_FIRST_CHUNK_WAIT_ENV)
_KEEP_STARTED_ENV = "TRTLLM_PP_CTX_KEEP_STARTED"


@pytest.fixture
def admission_env(monkeypatch):
    for name in (_INTERVAL_ENV, _SPF_ENV, _AGING_ENV, _KEEP_STARTED_ENV, *_PASS_AGED_ENVS):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _admit_chunk(req):
    """Advance a mock context request past the chunk it was just given."""
    req.context_current_position += req.context_chunk_size
    req.context_remaining_length -= req.context_chunk_size
    req.is_first_context_chunk = False


class TestPrefillDecodeIntervalPolicy:
    def test_off_by_default(self, admission_env):
        sched = make_scheduler(make_kv_cache_manager())
        assert sched._prefill_decode_interval is None
        assert sched._shortest_prefill_first is None
        gen = make_gen_request(0)
        for request_id in (1, 2, 3):
            ctx = make_ctx_request(request_id, context_remaining_length=100)
            out = sched.schedule_request([gen, ctx], set())
            assert ids(out.context_requests) == [request_id]
            assert ids(out.generation_requests) == [0]

    def test_zero_disables(self, admission_env):
        admission_env.setenv(_INTERVAL_ENV, "0")
        assert make_scheduler(make_kv_cache_manager())._prefill_decode_interval is None

    @pytest.mark.parametrize("value", ["-1", "two", "1.5"])
    def test_invalid_value_rejected(self, admission_env, value):
        admission_env.setenv(_INTERVAL_ENV, value)
        with pytest.raises(ValueError, match=_INTERVAL_ENV):
            make_scheduler(make_kv_cache_manager())

    @pytest.mark.parametrize("interval", [1, 2, 5])
    def test_one_context_step_per_interval_while_decoding(self, admission_env, interval):
        admission_env.setenv(_INTERVAL_ENV, str(interval))
        sched = make_scheduler(make_kv_cache_manager())
        gen = make_gen_request(0)
        next_id = 1
        pending = make_ctx_request(next_id, context_remaining_length=100)
        admitted_passes = []
        for step in range(3 * (interval + 1)):
            out = sched.schedule_request([gen, pending], set())
            # Decoding never waits on the cadence.
            assert ids(out.generation_requests) == [0]
            if out.context_requests:
                assert ids(out.context_requests) == [pending.request_id]
                admitted_passes.append(step)
                next_id += 1
                pending = make_ctx_request(next_id, context_remaining_length=100)
        assert admitted_passes == [0, interval + 1, 2 * (interval + 1)]

    def test_context_admitted_at_once_when_nothing_decodes(self, admission_env):
        admission_env.setenv(_INTERVAL_ENV, "8")
        sched = make_scheduler(make_kv_cache_manager())
        gen = make_gen_request(0)
        out = sched.schedule_request([gen, make_ctx_request(1, 100)], set())
        assert ids(out.context_requests) == [1]
        assert sched._prefill_decode_interval.remaining == 8
        # No generation request: there is no decode to protect.
        out = sched.schedule_request([make_ctx_request(2, 100)], set())
        assert ids(out.context_requests) == [2]
        assert sched._prefill_decode_interval.remaining == 8

    def test_only_generation_passes_count(self, admission_env):
        admission_env.setenv(_INTERVAL_ENV, "2")
        sched = make_scheduler(make_kv_cache_manager())
        gen = make_gen_request(0)
        sched.schedule_request([gen, make_ctx_request(1, 100)], set())
        assert sched._prefill_decode_interval.remaining == 2
        # Generation passes without pending context still count down.
        sched.schedule_request([gen], set())
        assert sched._prefill_decode_interval.remaining == 1
        # An empty pass (nothing to run) does not.
        sched.schedule_request([], set())
        assert sched._prefill_decode_interval.remaining == 1
        out = sched.schedule_request([gen, make_ctx_request(2, 100)], set())
        assert ids(out.context_requests) == []
        assert sched._prefill_decode_interval.remaining == 0
        out = sched.schedule_request([gen, make_ctx_request(2, 100)], set())
        assert ids(out.context_requests) == [2]

    def test_chunk_continuations_are_paced(self, admission_env):
        admission_env.setenv(_INTERVAL_ENV, "2")
        mgr = make_kv_cache_manager(tokens_per_block=64)
        sched = make_scheduler(mgr, max_num_tokens=257, ctx_chunk_config=(None, 64))
        gen = make_gen_request(0)
        long_ctx = make_ctx_request(1, context_remaining_length=1000, is_last_context_chunk=False)
        chunk_passes = []
        for step in range(9):
            out = sched.schedule_request([gen, long_ctx], set())
            assert ids(out.generation_requests) == [0]
            if out.context_requests:
                # The admitted pass gets the whole remaining budget.
                assert long_ctx.context_chunk_size == 256
                chunk_passes.append(step)
                _admit_chunk(long_ctx)
        assert chunk_passes == [0, 3, 6]

    def test_held_context_is_not_allocated(self, admission_env):
        admission_env.setenv(_INTERVAL_ENV, "4")
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr)
        gen = make_gen_request(0)
        sched.schedule_request([gen, make_ctx_request(1, 100)], set())
        mgr.prepare_context.reset_mock()
        mgr.resize_context.reset_mock()
        held = make_ctx_request(2, 100)
        out = sched.schedule_request([gen, held], set())
        assert ids(out.context_requests) == []
        mgr.prepare_context.assert_not_called()
        mgr.resize_context.assert_not_called()

    def test_holding_context_is_not_a_stall(self, admission_env):
        admission_env.setenv(_INTERVAL_ENV, "64")
        sched = make_scheduler(make_kv_cache_manager())
        gen = make_gen_request(0)
        sched.schedule_request([gen, make_ctx_request(1, 100)], set())
        for _ in range(64):
            out = sched.schedule_request([gen, make_ctx_request(2, 100)], set())
            assert ids(out.context_requests) == []
        assert sched._stalled_schedules == 0

    def test_summary_logged_and_reset(self, admission_env):
        admission_env.setenv(_INTERVAL_ENV, "1")
        sched = make_scheduler(make_kv_cache_manager())
        sched._CONTEXT_ADMISSION_LOG_PASSES = 4
        gen = make_gen_request(0)
        with patch("tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2.logger") as log:
            for request_id in (1, 2, 2, 3):
                sched.schedule_request([gen, make_ctx_request(request_id, 100)], set())
        log.info.assert_called_once()
        message = log.info.call_args.args[0]
        assert (
            "over 4 passes, 2 admitted context work, 2 held pending context back, "
            "0 admissions withdrawn" in message
        )
        assert not sched._context_admission_stats


def _reuse_settling_manager(reuse_by_id, **kwargs):
    """Manager whose prefix probe and prepare agree on each request's reuse."""

    def prepare_context(req, reuse_limit=None):
        if req.is_first_context_chunk:
            reused = reuse_by_id.get(req.py_request_id, 0)
            req.context_remaining_length = req.prompt_len - reused
        return True

    mgr = make_kv_cache_manager(prepare_context_fn=prepare_context, **kwargs)
    mgr.probe_context_reuse.side_effect = lambda req: reuse_by_id.get(req.py_request_id, 0)
    return mgr


@pytest.fixture
def unit_aging(admission_env):
    """Shortest prefill first aged by exactly each request's own work, so the bounds show at
    small sizes."""
    admission_env.setenv(_SPF_ENV, "1")
    admission_env.setenv(_AGING_ENV, "1")


class TestShortestPrefillFirstPolicy:
    """Pending context is tried shortest prefill first, aged by admitted context tokens."""

    @pytest.mark.parametrize(
        "env", [{}, {_SPF_ENV: "1", _AGING_ENV: "0"}], ids=["without_opt_in", "zero_factor"]
    )
    def test_arrival_order(self, admission_env, env):
        for name, value in env.items():
            admission_env.setenv(name, value)
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=150)
        out = sched.schedule_request([make_ctx_request(1, 1000), make_ctx_request(2, 100)], set())
        # FCFS: the long prompt does not fit and ends admission.
        assert ids(out.context_requests) == []
        mgr.probe_context_reuse.assert_not_called()

    def test_on_with_opt_in(self, admission_env):
        admission_env.setenv(_SPF_ENV, "1")
        sched = make_scheduler(make_kv_cache_manager())
        assert isinstance(sched._shortest_prefill_first, ShortestPrefillFirstOrder)
        assert sched._shortest_prefill_first.work == 0
        assert (
            sched._shortest_prefill_first.aging_factor
            == ShortestPrefillFirstOrder.DEFAULT_AGING_FACTOR
            == 64
        )

    @pytest.mark.parametrize("factor", [0, 1, 8, 64, 256])
    def test_aging_factor_from_env(self, admission_env, factor):
        admission_env.setenv(_SPF_ENV, "1")
        admission_env.setenv(_AGING_ENV, str(factor))
        sched = make_scheduler(_reuse_settling_manager({2: 950}), max_num_tokens=120)
        assert sched._shortest_prefill_first.aging_factor == factor
        sched.schedule_request([make_ctx_request(1, 100), make_ctx_request(2, 1000)], set())
        assert sched._shortest_prefill_first._key == {1: 100 * factor, 2: 50 * factor}

    def test_aging_factor_in_startup_log(self, admission_env):
        admission_env.setenv(_SPF_ENV, "1")
        admission_env.setenv(_AGING_ENV, "16")
        with patch("tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2.logger") as log:
            make_scheduler(make_kv_cache_manager())
        infos = [c.args[0] for c in log.info.call_args_list]
        assert any("context admission:" in m and "(factor 16)" in m for m in infos)

    @pytest.mark.parametrize("value", ["-1", "two", "1.5"])
    def test_invalid_aging_factor_rejected(self, admission_env, value):
        admission_env.setenv(_SPF_ENV, "1")
        admission_env.setenv(_AGING_ENV, value)
        with pytest.raises(ValueError, match=_AGING_ENV):
            make_scheduler(make_kv_cache_manager())

    def test_aging_factor_ignored_without_opt_in(self, admission_env):
        admission_env.setenv(_AGING_ENV, "8")
        with patch("tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2.logger") as log:
            sched = make_scheduler(make_kv_cache_manager())
        assert sched._shortest_prefill_first is None
        warnings = [c.args[0] for c in log.warning.call_args_list]
        assert any(f"{_AGING_ENV} is ignored" in w for w in warnings)

    def test_shortest_uncached_prompt_first(self, admission_env):
        admission_env.setenv(_SPF_ENV, "1")
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=150)
        out = sched.schedule_request([make_ctx_request(1, 1000), make_ctx_request(2, 100)], set())
        assert ids(out.context_requests) == [2]

    def test_order_uses_the_reusable_prefix(self, admission_env):
        admission_env.setenv(_SPF_ENV, "1")
        # Request 2 has the longer prompt but only 50 uncached tokens.
        mgr = _reuse_settling_manager({2: 950})
        sched = make_scheduler(mgr, max_num_tokens=120)
        out = sched.schedule_request([make_ctx_request(1, 100), make_ctx_request(2, 1000)], set())
        assert ids(out.context_requests) == [2]

    def test_ties_keep_arrival_order(self, admission_env):
        admission_env.setenv(_SPF_ENV, "1")
        sched = make_scheduler(_reuse_settling_manager({}), max_num_tokens=150)
        out = sched.schedule_request([make_ctx_request(3, 100), make_ctx_request(1, 100)], set())
        assert ids(out.context_requests) == [3]

    def test_started_prefill_ranks_by_remaining_context(self, admission_env):
        admission_env.setenv(_SPF_ENV, "1")
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        started = make_ctx_request(
            1, context_remaining_length=300, prompt_len=5000, is_first_context_chunk=False
        )
        fresh = make_ctx_request(2, context_remaining_length=150)
        out = sched.schedule_request([started, fresh], set())
        assert ids(out.context_requests)[0] == 2
        assert fresh.context_chunk_size == 150
        # The started request is ranked by what it has left, without a probe.
        assert [c.args[0].py_request_id for c in mgr.probe_context_reuse.call_args_list] == [2]

    def test_probe_runs_once_per_request(self, admission_env):
        admission_env.setenv(_SPF_ENV, "1")
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=50)
        waiting = [make_ctx_request(1, 300), make_ctx_request(2, 200)]
        for _ in range(3):
            assert ids(sched.schedule_request(waiting, set()).context_requests) == []
        assert mgr.probe_context_reuse.call_count == 2
        # Bookkeeping is dropped once a request is no longer pending.
        sched.schedule_request([waiting[1]], set())
        assert set(sched._shortest_prefill_first._arrival_work) == {2}

    def test_clock_counts_admitted_context_tokens(self, admission_env):
        admission_env.setenv(_SPF_ENV, "1")
        sched = make_scheduler(
            _reuse_settling_manager({}), max_num_tokens=192, ctx_chunk_config=(None, 64)
        )
        long_ctx = make_ctx_request(1, context_remaining_length=5000, is_last_context_chunk=False)
        sched.schedule_request([long_ctx, make_ctx_request(2, 64)], set())
        assert sched._shortest_prefill_first.work == 64 + 128

    @pytest.mark.parametrize(
        "factor, expected",
        [("1", [[2], [3], [4], [1]]), ("8", [[2], [3], [4], [5]]), (None, [[2], [3], [4], [5]])],
        ids=["factor_1", "factor_8", "default_factor"],
    )
    def test_later_arrivals_overtake_until_admitted_work_covers_the_gap(
        self, admission_env, factor, expected
    ):
        admission_env.setenv(_SPF_ENV, "1")
        if factor is not None:
            admission_env.setenv(_AGING_ENV, factor)
        sched = make_scheduler(_reuse_settling_manager({}), max_num_tokens=410)
        long_ctx = make_ctx_request(1, 400)
        admitted = []
        for request_id in (2, 3, 4, 5):
            out = sched.schedule_request([long_ctx, make_ctx_request(request_id, 100)], set())
            admitted.append(ids(out.context_requests))
        # Request 1's key is 0 + F * 400. The k-th 100-token arrival's is 100 * (k - 1) + F * 100,
        # so request 1 is overtaken until F * 300 tokens have been admitted. With F = 1 the
        # fourth arrival ties and the earlier request wins.
        assert admitted == expected

    def test_prompt_that_keeps_progressing_reaches_the_front(self, admission_env, unit_aging):
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=192, ctx_chunk_config=(None, 64))
        long_ctx = make_ctx_request(1, context_remaining_length=5000, is_last_context_chunk=False)
        for step in range(27):
            short = make_ctx_request(100 + step, 64)
            out = sched.schedule_request([long_ctx, short], set())
            if step < 26:
                # 192 * step + 64 < 5000: the short arrival goes first and the long prompt
                # takes the rest of the budget.
                assert ids(out.context_requests) == [1, short.py_request_id]
                assert short.context_chunk_size == 64
                assert long_ctx.context_chunk_size == 128
            else:
                # The scheduler has admitted 4992 context tokens since request 1 arrived:
                # a 64-token arrival's key (5056) is past its 5000.
                assert ids(out.context_requests) == [1]
                assert long_ctx.context_chunk_size == 192
            _admit_chunk(long_ctx)

    def test_prompt_crowded_out_reaches_the_front(self, admission_env, unit_aging):
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=128, ctx_chunk_config=(None, 64))
        long_ctx = make_ctx_request(1, context_remaining_length=5000, is_last_context_chunk=False)
        admitted = []
        for step in range(40):
            out = sched.schedule_request([long_ctx, make_ctx_request(100 + step, 128)], set())
            admitted.append(ids(out.context_requests))
        # Each 128-token arrival takes the whole budget while its key, 128 * (step + 1),
        # is below request 1's 5000: 39 passes. Then request 1 goes first.
        assert admitted[:39] == [[100 + step] for step in range(39)]
        assert admitted[39] == [1]

    def test_requests_held_by_the_interval_share_a_clock_reading(self, admission_env):
        admission_env.setenv(_SPF_ENV, "1")
        admission_env.setenv(_INTERVAL_ENV, "2")
        sched = make_scheduler(_reuse_settling_manager({}), max_num_tokens=211)
        gen = make_gen_request(0)
        out = sched.schedule_request([gen, make_ctx_request(9, 100)], set())
        assert ids(out.context_requests) == [9]
        long_ctx, short = make_ctx_request(1, 200), make_ctx_request(2, 100)
        for _ in range(2):
            out = sched.schedule_request([gen, long_ctx, short], set())
            assert ids(out.context_requests) == []
        out = sched.schedule_request([gen, long_ctx, short], set())
        # No context tokens were admitted while both waited, so neither aged:
        # the shorter one goes first.
        assert ids(out.context_requests) == [2]

    def test_prompt_passed_over_leads_later_arrivals(self, admission_env, unit_aging):
        admission_env.setenv(_INTERVAL_ENV, "1")
        sched = make_scheduler(_reuse_settling_manager({}), max_num_tokens=150)
        gen = make_gen_request(0)
        mid = make_ctx_request(1, 140)
        out = sched.schedule_request([gen, mid, make_ctx_request(2, 100)], set())
        assert ids(out.context_requests) == [2]
        later = make_ctx_request(3, 100)
        assert ids(sched.schedule_request([gen, mid, later], set()).context_requests) == []
        out = sched.schedule_request([gen, mid, later], set())
        # Request 3 arrived after the step that admitted 100 tokens: its key is
        # 100 + 100, past request 1's 0 + 140.
        assert ids(out.context_requests) == [1]


class TestPrefillDecodeIntervalWithheldContext:
    """Context the executor withholds after scheduling does not arm the interval."""

    def test_withheld_admission_is_withdrawn(self, admission_env):
        admission_env.setenv(_INTERVAL_ENV, "4")
        sched = make_scheduler(make_kv_cache_manager())
        gen = make_gen_request(0)
        ctx = make_ctx_request(1, 100)
        out = sched.schedule_request([gen, ctx], set())
        assert ids(out.context_requests) == [1]
        # The executor dropped it (e.g. batch waiting): same state and position.
        out = sched.schedule_request([gen, ctx], set())
        assert ids(out.context_requests) == [1]
        assert sched._prefill_decode_interval.remaining == 4
        assert sched._context_admission_stats["withdrawn"] == 1

    def test_released_admission_is_withdrawn(self, admission_env):
        admission_env.setenv(_INTERVAL_ENV, "4")
        sched = make_scheduler(make_kv_cache_manager())
        gen = make_gen_request(0)
        ctx = make_ctx_request(1, 100)
        ctx.context_current_position = 64  # where its reused prefix ended
        sched.schedule_request([gen, ctx], set())
        # Releasing the admission rewinds the request to a fresh prefix match.
        ctx.context_current_position = 0
        out = sched.schedule_request([gen, ctx], set())
        assert ids(out.context_requests) == [1]

    def test_admission_that_ran_a_chunk_is_kept(self, admission_env):
        admission_env.setenv(_INTERVAL_ENV, "4")
        sched = make_scheduler(make_kv_cache_manager(), ctx_chunk_config=(None, 64))
        gen = make_gen_request(0)
        ctx = make_ctx_request(1, context_remaining_length=5000, is_last_context_chunk=False)
        sched.schedule_request([gen, ctx], set())
        _admit_chunk(ctx)
        out = sched.schedule_request([gen, ctx], set())
        assert ids(out.context_requests) == []
        assert sched._prefill_decode_interval.remaining == 3
        assert sched._context_admission_stats["withdrawn"] == 0

    def test_admission_that_finished_prefill_is_kept(self):
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import PrefillDecodeInterval

        interval = PrefillDecodeInterval(4)
        ctx = make_ctx_request(1, 100)
        interval.record_pass([ctx], has_generation=True)
        ctx.state_value = GEN_IN_PROGRESS
        assert not interval.withdraw_if_not_run([ctx], CONTEXT_INIT)
        assert interval.remaining == 4

    def test_partly_withheld_admission_is_kept(self):
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import PrefillDecodeInterval

        interval = PrefillDecodeInterval(4)
        ran = make_ctx_request(1, 100)
        withheld = make_ctx_request(2, 100)
        interval.record_pass([ran, withheld], has_generation=True)
        ran.state_value = GEN_IN_PROGRESS
        assert not interval.withdraw_if_not_run([ran, withheld], CONTEXT_INIT)
        assert interval.remaining == 4
        # With every admitted request withheld the admission is withdrawn.
        ran.state_value = CONTEXT_INIT
        interval.record_pass([ran, withheld], has_generation=True)
        assert interval.withdraw_if_not_run([ran, withheld], CONTEXT_INIT)
        assert interval.remaining == 0

    def test_admission_is_checked_only_once(self, admission_env):
        admission_env.setenv(_INTERVAL_ENV, "4")
        sched = make_scheduler(make_kv_cache_manager())
        gen = make_gen_request(0)
        ctx = make_ctx_request(1, 100)
        sched.schedule_request([gen, ctx], set())
        sched.schedule_request([gen], set())
        # A later pass that finds the request unchanged must not reopen the
        # cadence: the check belongs to the pass right after the admission.
        out = sched.schedule_request([gen, ctx], set())
        assert ids(out.context_requests) == []


class TestShortestPrefillFirstBounds:
    @pytest.mark.parametrize("spf", [False, True])
    def test_newcomer_short_of_pages_does_not_preempt_started_prefill(self, admission_env, spf):
        if spf:
            admission_env.setenv(_SPF_ENV, "1")
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: req.py_request_id != 2,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        started = make_ctx_request(1, 300, prompt_len=5000, is_first_context_chunk=False)
        newcomer = make_ctx_request(2, 100)
        out = sched.schedule_request([started, newcomer], set())
        assert ids(out.context_requests) == [1]
        assert ids(out.recompute_paused_requests) == []
        mgr.preempt_request.assert_not_called()

    def test_started_prefill_may_still_preempt_under_spf(self, admission_env):
        admission_env.setenv(_SPF_ENV, "1")
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: req.py_request_id != 1,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        started = make_ctx_request(1, 300, prompt_len=5000, is_first_context_chunk=False)
        newer_started = make_ctx_request(2, 600, prompt_len=5000, is_first_context_chunk=False)
        out = sched.schedule_request([started, newer_started], set())
        # The protection applies to requests that have not started prefilling;
        # between started requests the usual newest-first preemption holds.
        assert ids(out.recompute_paused_requests) == [2]


# ===========================================================================
# Context page backoff and opt-in admission diagnostics
# ===========================================================================


_DIAG_ENV = "TRTLLM_SCHED_ADMISSION_DIAG"
_DIAG_PASSES_ENV = "TRTLLM_SCHED_ADMISSION_DIAG_PASSES"


@pytest.fixture
def backoff_env(admission_env):
    for name in (_DIAG_ENV, _DIAG_PASSES_ENV):
        admission_env.delenv(name, raising=False)
    return admission_env


def _refusing_manager(refused_ids):
    """Manager whose pool refuses the context pages of every id in *refused_ids*."""
    return make_kv_cache_manager(
        resize_context_fn=lambda req, n: req.py_request_id not in refused_ids
    )


def _resize_attempts(mgr):
    return [c.args[0].py_request_id for c in mgr.resize_context.call_args_list]


class TestContextPageBackoff:
    """The page backoff follows the prefill-decode interval."""

    def test_off_without_interval_retries_every_pass(self, backoff_env):
        mgr = _refusing_manager({1, 2})
        sched = make_scheduler(mgr)
        assert sched._ctx_page_backoff is None
        assert sched._admission_diag is None
        gen = make_gen_request(0)
        pending = [make_ctx_request(1, 100), make_ctx_request(2, 100)]
        for _ in range(3):
            out = sched.schedule_request([gen, *pending], set())
            assert ids(out.generation_requests) == [0]
            assert ids(out.context_requests) == []
        assert _resize_attempts(mgr) == [1, 2] * 3

    @pytest.mark.parametrize("interval", [1, 3, 12])
    def test_backoff_passes_equal_the_interval(self, backoff_env, interval):
        backoff_env.setenv(_INTERVAL_ENV, str(interval))
        assert make_scheduler(make_kv_cache_manager())._ctx_page_backoff.passes == interval

    @pytest.mark.parametrize("interval", [1, 3])
    def test_refusal_holds_first_chunks_for_an_interval(self, backoff_env, interval):
        backoff_env.setenv(_INTERVAL_ENV, str(interval))
        mgr = _refusing_manager({1, 2})
        sched = make_scheduler(mgr)
        gen = make_gen_request(0)
        pending = [make_ctx_request(1, 100), make_ctx_request(2, 100)]
        attempted_passes = []
        for step in range(2 * (interval + 1)):
            before = len(mgr.resize_context.call_args_list)
            out = sched.schedule_request([gen, *pending], set())
            # Decoding never waits on the backoff.
            assert ids(out.generation_requests) == [0]
            assert ids(out.context_requests) == []
            attempts = _resize_attempts(mgr)[before:]
            if attempts:
                # The first refusal ends first-chunk admission for the pass.
                assert attempts == [1]
                attempted_passes.append(step)
        # Nothing is admitted, so the interval itself never arms: the refused
        # step costs the slot through the backoff.
        assert attempted_passes == [0, interval + 1]

    def test_admission_resumes_once_pages_return(self, backoff_env):
        backoff_env.setenv(_INTERVAL_ENV, "2")
        refused = {1}
        mgr = _refusing_manager(refused)
        sched = make_scheduler(mgr)
        gen = make_gen_request(0)
        ctx = make_ctx_request(1, 100)
        assert ids(sched.schedule_request([gen, ctx], set()).context_requests) == []
        refused.clear()
        assert ids(sched.schedule_request([gen, ctx], set()).context_requests) == []
        assert ids(sched.schedule_request([gen, ctx], set()).context_requests) == []
        assert ids(sched.schedule_request([gen, ctx], set()).context_requests) == [1]
        assert sched._ctx_page_backoff.remaining == 0

    def test_successful_admission_arms_only_the_interval(self, backoff_env):
        backoff_env.setenv(_INTERVAL_ENV, "4")
        sched = make_scheduler(_refusing_manager(set()))
        gen = make_gen_request(0)
        out = sched.schedule_request([gen, make_ctx_request(1, 100)], set())
        assert ids(out.context_requests) == [1]
        assert sched._ctx_page_backoff.remaining == 0
        assert sched._prefill_decode_interval.remaining == 4

    def test_chunk_continuations_are_not_held(self, backoff_env):
        backoff_env.setenv(_INTERVAL_ENV, "4")
        mgr = _refusing_manager({2})
        sched = make_scheduler(mgr, max_num_tokens=1000, ctx_chunk_config=(None, 64))
        gen = make_gen_request(0)
        refused = make_ctx_request(2, 100)
        sched.schedule_request([gen, refused], set())
        assert sched._ctx_page_backoff.remaining == 4
        started = make_ctx_request(
            1, context_remaining_length=500, prompt_len=5000, is_first_context_chunk=False
        )
        fresh = make_ctx_request(3, 100)
        out = sched.schedule_request([gen, started, fresh], set())
        assert ids(out.context_requests) == [1]
        assert 3 not in _resize_attempts(mgr)

    def test_not_held_without_generation(self, backoff_env):
        backoff_env.setenv(_INTERVAL_ENV, "4")
        mgr = _refusing_manager({1})
        sched = make_scheduler(mgr)
        gen = make_gen_request(0)
        sched.schedule_request([gen, make_ctx_request(1, 100)], set())
        assert sched._ctx_page_backoff.remaining == 4
        # Nothing decodes: the step has no other use, so admission is tried.
        out = sched.schedule_request([make_ctx_request(2, 100)], set())
        assert ids(out.context_requests) == [2]
        assert sched._ctx_page_backoff.remaining == 4

    def test_held_context_is_not_a_stall(self, backoff_env):
        backoff_env.setenv(_INTERVAL_ENV, "64")
        sched = make_scheduler(_refusing_manager({1}))
        gen = make_gen_request(0)
        for _ in range(64):
            sched.schedule_request([gen, make_ctx_request(1, 100)], set())
        assert sched._stalled_schedules == 0


class TestAdmissionDiagnostics:
    def test_window_summary_counts_attempts_and_refusals(self, backoff_env):
        backoff_env.setenv(_DIAG_ENV, "1")
        backoff_env.setenv(_DIAG_PASSES_ENV, "3")
        mgr = _refusing_manager({1})
        sched = make_scheduler(mgr)
        gen = make_gen_request(0)
        with patch("tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2.logger") as log:
            for request_id in (2, 3, 4):
                sched.schedule_request(
                    [gen, make_ctx_request(1, 100), make_ctx_request(request_id, 10)], set()
                )
        summaries = [
            c.args[0] for c in log.info.call_args_list if "admission diagnostics" in c.args[0]
        ]
        assert len(summaries) == 1
        assert "over 3 passes: attempts 6, page refusals 3 in 3 passes" in summaries[0]
        assert "allocate 6 calls" in summaries[0]
        assert "prepare 6 calls" in summaries[0]

    def test_diagnostics_do_not_change_decisions(self, backoff_env):
        def run():
            mgr = _refusing_manager({1})
            sched = make_scheduler(mgr)
            gen = make_gen_request(0)
            return [
                ids(
                    sched.schedule_request(
                        [gen, make_ctx_request(1, 100), make_ctx_request(r, 10)], set()
                    ).context_requests
                )
                for r in (2, 3, 4)
            ]

        plain = run()
        backoff_env.setenv(_DIAG_ENV, "1")
        assert run() == plain


class TestPrefixSkipExtensions:
    """Opt-in extensions of the prefix-aware skip (TRTLLM_SCHED_PREFIX_SKIP_*).

    All default off; with them unset the skip behaves as TestPrefixAwareSkip pins.
    """

    _ENVS = (
        "TRTLLM_SCHED_PREFIX_SKIP_PENDING",
        "TRTLLM_SCHED_PREFIX_SKIP_MAX_DEFER_PASSES",
        "TRTLLM_SCHED_PREFIX_SKIP_KEY_CACHE",
        "TRTLLM_SCHED_PREFIX_SKIP_PRIORITIZE",
        "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST",
    )

    @pytest.fixture(autouse=True)
    def _clean_env(self, monkeypatch):
        for name in self._ENVS:
            monkeypatch.delenv(name, raising=False)

    @staticmethod
    def _manager(keys):
        return make_kv_cache_manager(
            enable_block_reuse=True,
            block_reuse_policy=BlockReusePolicy.ALL_REUSABLE,
            first_new_block_fn=lambda req: keys.get(req.request_id),
        )

    @staticmethod
    def _pending_contributor_and_duplicate():
        # req 0 has started its prefill (a continuation) but is not in flight this pass;
        # req 1 is a first chunk whose first new block is the one req 0 commits next, and is
        # tried first (as after a shortest-prefill-first reorder). By default req 0 registers
        # its block only once it is scheduled, which is too late for req 1.
        req0 = make_ctx_request(0, 500, prompt_len=1000, is_first_context_chunk=False)
        req1 = make_ctx_request(1, 500)
        return [req1, req0]

    def test_defaults_off(self):
        sched = make_scheduler(self._manager({}))
        assert not sched._prefix_skip_pending
        assert not sched._prefix_skip_key_cache
        assert not sched._prefix_skip_prioritize

    def test_pending_contributor_not_registered_by_default(self):
        mgr = self._manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        out = sched.schedule_request(self._pending_contributor_and_duplicate(), set())
        assert ids(out.context_requests) == [1, 0]

    def test_pending_contributor_defers_duplicate(self, monkeypatch):
        monkeypatch.setenv("TRTLLM_SCHED_PREFIX_SKIP_PENDING", "1")
        mgr = self._manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        out = sched.schedule_request(self._pending_contributor_and_duplicate(), set())
        assert ids(out.context_requests) == [0]
        assert sched._prefix_skip_defer_passes == {1: 1}

    def test_pending_deferrals_are_bounded(self, monkeypatch):
        monkeypatch.setenv("TRTLLM_SCHED_PREFIX_SKIP_PENDING", "1")
        monkeypatch.setenv("TRTLLM_SCHED_PREFIX_SKIP_MAX_DEFER_PASSES", "2")
        mgr = self._manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        reqs = self._pending_contributor_and_duplicate()
        admitted = [ids(sched.schedule_request(reqs, set()).context_requests) for _ in range(3)]
        assert admitted == [[0], [0], [1, 0]]
        # Admission forgets the request's deferral count.
        assert 1 not in sched._prefix_skip_defer_passes

    def test_key_cache_probes_a_continuation_once_per_commit(self, monkeypatch):
        monkeypatch.setenv("TRTLLM_SCHED_PREFIX_SKIP_KEY_CACHE", "1")
        mgr = self._manager({0: b"blockA", 1: b"blockB", 2: b"blockC"})
        mgr.kv_cache_map[0] = Mock(is_active=True, num_committed_tokens=128)
        sched = make_scheduler(mgr, max_num_tokens=10000)
        req0 = make_ctx_request(0, 500, prompt_len=1000, is_first_context_chunk=False)
        reqs = [req0, make_ctx_request(1, 100), make_ctx_request(2, 100)]

        def probes_of_req0():
            return sum(1 for c in mgr.probe_first_new_block_key.call_args_list if c.args[0] is req0)

        sched.schedule_request(reqs, {0})
        sched.schedule_request(reqs, {0})
        assert probes_of_req0() == 1
        mgr.kv_cache_map[0].num_committed_tokens = 192  # its chunk landed: the key may move
        sched.schedule_request(reqs, {0})
        assert probes_of_req0() == 2

    def test_key_cache_keeps_the_deferred_first_chunk_key(self, monkeypatch):
        monkeypatch.setenv("TRTLLM_SCHED_PREFIX_SKIP_KEY_CACHE", "1")
        mgr = self._manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        req0 = make_ctx_request(0, 500, prompt_len=1000, is_first_context_chunk=False)
        req1 = make_ctx_request(1, 500)
        assert ids(sched.schedule_request([req0, req1], {0}).context_requests) == []
        assert sched._deferred_first_block_key == {1: b"blockA"}
        probes = mgr.probe_first_new_block_key.call_count
        # Still behind the same contributor block: deferred again without re-probing req 1.
        sched.schedule_request([req0, req1], {0})
        assert not any(
            c.args[0] is req1 for c in mgr.probe_first_new_block_key.call_args_list[probes:]
        )

    def test_prioritize_zeroes_the_deferred_work(self, monkeypatch):
        monkeypatch.setenv("TRTLLM_SCHED_SHORTEST_PREFILL_FIRST", "1")
        monkeypatch.setenv("TRTLLM_SCHED_PREFIX_SKIP_PRIORITIZE", "1")
        mgr = self._manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        req0 = make_ctx_request(0, 500, prompt_len=1000, is_first_context_chunk=False)
        req1 = make_ctx_request(1, 900)
        sched.schedule_request([req0, req1], {0})
        spf = sched._shortest_prefill_first
        assert 1 in spf._prioritized
        # Its work counts as zero: the key is the clock reading it arrived at.
        assert spf._key_of(req1, mgr) == spf._arrival_work[1]

    def test_prioritize_without_spf_is_inert(self, monkeypatch):
        monkeypatch.setenv("TRTLLM_SCHED_PREFIX_SKIP_PRIORITIZE", "1")
        mgr = self._manager({0: b"blockA", 1: b"blockA"})
        sched = make_scheduler(mgr, max_num_tokens=10000)
        req0 = make_ctx_request(0, 500, prompt_len=1000, is_first_context_chunk=False)
        out = sched.schedule_request([req0, make_ctx_request(1, 900)], {0})
        assert ids(out.context_requests) == []


# ===========================================================================
# Opt-in KVRG: out-of-pages context retry gate
# ===========================================================================


_KVRG_ENV = "TRTLLM_M31_KVRG"
_KVRG_SHADOW_ENV = "TRTLLM_M31_KVRG_SHADOW"
_KVRG_MAX_SKIP_ENV = "TRTLLM_M31_KVRG_MAX_SKIP"


class _Stats:
    def __init__(self, available, evictable=0):
        self.available = available
        self.evictable = evictable


def _with_page_counts(mgr, counts):
    """Give the mock a pool-statistics surface the gate reads: one level, one pool group."""
    mgr.impl = Mock()
    mgr.impl.cache_tier_list = [0]
    mgr.impl.get_storage_statistics.side_effect = lambda level: [_Stats(*counts)]
    return mgr


@pytest.fixture
def kvrg_env(backoff_env):
    for name in (_KVRG_ENV, _KVRG_SHADOW_ENV, _KVRG_MAX_SKIP_ENV):
        backoff_env.delenv(name, raising=False)
    return backoff_env


def _chunked(mgr, **kwargs):
    return make_scheduler(mgr, max_num_tokens=1000, ctx_chunk_config=(None, 64), **kwargs)


class TestKVRetryGate:
    def test_off_by_default_retries_every_pass(self, kvrg_env):
        counts = [10, 0]
        mgr = _with_page_counts(_refusing_manager({1}), counts)
        sched = _chunked(mgr)
        assert sched._kvrg_mode == "off" and not sched._kvrg_track
        ctx = make_ctx_request(1, 500)
        for _ in range(4):
            assert ids(sched.schedule_request([ctx], set()).context_requests) == []
        assert _resize_attempts(mgr) == [1] * 4
        assert mgr.prepare_context.call_count == 4

    def test_replays_a_refusal_until_pages_rise(self, kvrg_env):
        kvrg_env.setenv(_KVRG_ENV, "1")
        counts = [10, 0]
        refused = {1}
        mgr = _with_page_counts(_refusing_manager(refused), counts)
        sched = _chunked(mgr)
        assert sched._kvrg_track
        ctx = make_ctx_request(1, 500)
        for _ in range(4):
            assert ids(sched.schedule_request([ctx], set()).context_requests) == []
        # One real attempt; the next three passes replay it without prepare/resize.
        assert _resize_attempts(mgr) == [1]
        assert mgr.prepare_context.call_count == 1
        assert sched._kvrg_cnt["gated"] + sched._kvrg_tot["gated"] == 3
        # A page count rises: the next pass attempts for real, and succeeds.
        counts[0] = 11
        refused.clear()
        assert ids(sched.schedule_request([ctx], set()).context_requests) == [1]
        assert _resize_attempts(mgr) == [1, 1]
        assert sched._kvrg_fail == {}

    def test_evictable_rise_also_ends_the_gate(self, kvrg_env):
        kvrg_env.setenv(_KVRG_ENV, "1")
        counts = [10, 0]
        mgr = _with_page_counts(_refusing_manager({1}), counts)
        sched = _chunked(mgr)
        ctx = make_ctx_request(1, 500)
        sched.schedule_request([ctx], set())
        sched.schedule_request([ctx], set())
        counts[1] = 1
        sched.schedule_request([ctx], set())
        assert _resize_attempts(mgr) == [1, 1]

    def test_cap_forces_a_real_attempt(self, kvrg_env):
        kvrg_env.setenv(_KVRG_ENV, "1")
        kvrg_env.setenv(_KVRG_MAX_SKIP_ENV, "4")
        mgr = _with_page_counts(_refusing_manager({1}), [10, 0])
        sched = _chunked(mgr)
        ctx = make_ctx_request(1, 500)  # id 1: cap = 4 + 1 % 4 = 5 passes
        attempted = []
        for step in range(12):
            before = len(mgr.resize_context.call_args_list)
            sched.schedule_request([ctx], set())
            if _resize_attempts(mgr)[before:]:
                attempted.append(step)
        assert attempted == [0, 5, 10]

    def test_a_smaller_chunk_is_attempted(self, kvrg_env):
        kvrg_env.setenv(_KVRG_ENV, "1")
        mgr = _with_page_counts(_refusing_manager({1}), [10, 0])
        sched = _chunked(mgr)
        ctx = make_ctx_request(1, 500)
        sched.schedule_request([ctx], set())  # refused at a 500-token chunk
        # Another context request takes 512 tokens first: request 1 could only get a smaller chunk now.
        other = make_ctx_request(2, 512)
        sched.schedule_request([other, ctx], set())
        assert _resize_attempts(mgr) == [1, 2, 1]
        assert sched._kvrg_cnt["retry_chunk"] + sched._kvrg_tot["retry_chunk"] == 1

    def test_replayed_refusals_drive_the_page_backoff_like_stock(self, kvrg_env):
        """With generation running, the backoff holds the same passes and decides the same outputs."""
        outputs = {}
        for mode in ("off", "on"):
            if mode == "on":
                kvrg_env.setenv(_KVRG_ENV, "1")
            # The backoff runs at the prefill-decode interval.
            kvrg_env.setenv(_INTERVAL_ENV, "2")
            mgr = _with_page_counts(_refusing_manager({1, 2}), [10, 0])
            sched = _chunked(mgr)
            gen = make_gen_request(0)
            pending = [make_ctx_request(1, 300), make_ctx_request(2, 300)]
            seq = []
            for _ in range(9):
                out = sched.schedule_request([gen, *pending], set())
                seq.append(
                    (
                        ids(out.generation_requests),
                        ids(out.context_requests),
                        sched._ctx_page_backoff.remaining,
                    )
                )
            outputs[mode] = (seq, len(_resize_attempts(mgr)))
        assert outputs["on"][0] == outputs["off"][0]
        assert outputs["on"][1] < outputs["off"][1]

    def test_shadow_mode_keeps_stock_decisions_and_counts(self, kvrg_env):
        kvrg_env.setenv(_KVRG_SHADOW_ENV, "1")
        mgr = _with_page_counts(_refusing_manager({1}), [10, 0])
        sched = _chunked(mgr)
        assert sched._kvrg_mode == "shadow" and sched._kvrg_track
        ctx = make_ctx_request(1, 500)
        for _ in range(4):
            sched.schedule_request([ctx], set())
        assert _resize_attempts(mgr) == [1] * 4
        assert sched._kvrg_cnt["shadow_gated"] + sched._kvrg_tot["shadow_gated"] == 3

    def test_disables_itself_without_page_counts(self, kvrg_env):
        kvrg_env.setenv(_KVRG_ENV, "1")
        mgr = _refusing_manager({1})
        mgr.impl = Mock()
        mgr.impl.cache_tier_list = []
        sched = _chunked(mgr)
        assert not sched._kvrg_track
        ctx = make_ctx_request(1, 500)
        for _ in range(3):
            sched.schedule_request([ctx], set())
        assert _resize_attempts(mgr) == [1] * 3

    def test_stall_bypass_attempts_every_pass(self, kvrg_env):
        kvrg_env.setenv(_KVRG_ENV, "1")
        mgr = _with_page_counts(_refusing_manager({1}), [10, 0])
        sched = _chunked(mgr)
        ctx = make_ctx_request(1, 500)
        sched.schedule_request([ctx], set())
        sched._stalled_schedules = sched._DEADLOCK_STALL_ITERS // 2
        sched.schedule_request([ctx], set())
        assert _resize_attempts(mgr) == [1, 1]


# ===========================================================================
# Started prefills and first chunks
# ===========================================================================


@pytest.fixture
def started_prefill_env(monkeypatch):
    for name in (
        _INTERVAL_ENV,
        _SPF_ENV,
        _AGING_ENV,
        _KEEP_STARTED_ENV,
        *_PASS_AGED_ENVS,
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _started(request_id, remaining, prompt_len=500_000, last=False):
    return make_ctx_request(
        request_id,
        context_remaining_length=remaining,
        prompt_len=prompt_len,
        is_first_context_chunk=False,
        is_last_context_chunk=last,
    )


def _crowded_long_prefill(sched, passes):
    """Run *passes* passes of one long started prompt plus one new short arrival each.

    Returns, per pass, the admitted request ids and the long prompt's chunk
    size (0 when it got no tokens).
    """
    long_ctx = _started(1, remaining=4096)
    history = []
    for request_id in range(2, 2 + passes):
        long_ctx.context_chunk_size = 0
        out = sched.schedule_request([long_ctx, make_ctx_request(request_id, 128)], set())
        admitted = ids(out.context_requests)
        history.append((admitted, long_ctx.context_chunk_size if 1 in admitted else 0))
        if 1 in admitted:
            _admit_chunk(long_ctx)
    return history


class TestStartedPrefills:
    def test_shortest_prefill_first_lets_short_arrivals_ahead(self, started_prefill_env):
        """Shortest prefill first: every short arrival goes ahead and the long
        started prompt only gets what is left of the budget."""
        started_prefill_env.setenv(_SPF_ENV, "1")
        sched = make_scheduler(
            _reuse_settling_manager({}), max_num_tokens=192, ctx_chunk_config=(None, 64)
        )
        history = _crowded_long_prefill(sched, 8)
        assert len(history) == 8
        assert all(chunk == 64 for _, chunk in history)

    def test_first_chunk_ahead_in_order_runs_before_a_started_prompt(self, started_prefill_env):
        """At aging factor 0 shortest prefill first keeps arrival order, which here puts a
        first chunk ahead of a started prompt."""
        started_prefill_env.setenv(_SPF_ENV, "1")
        started_prefill_env.setenv(_AGING_ENV, "0")
        sched = make_scheduler(
            _reuse_settling_manager({}), max_num_tokens=128, ctx_chunk_config=(None, 64)
        )
        fresh = make_ctx_request(2, 8192)
        started = _started(1, remaining=640)
        out = sched.schedule_request([fresh, started], set())
        assert ids(out.context_requests) == [2]


# ===========================================================================
# Opt-in context admission lookahead
# ===========================================================================


_LOOKAHEAD_ENV = "TRTLLM_SCHED_LOOKAHEAD_ADMIT_PASSES"
_LOOKAHEAD_BLOCKS_ENV = "TRTLLM_SCHED_LOOKAHEAD_ADMIT_BLOCKS"
_LOOKAHEAD_SIDE_STREAM_ENV = "TRTLLM_SCHED_LOOKAHEAD_ADMIT_SIDE_STREAM"
_SIDE_STREAM = 0x5EED


@pytest.fixture
def lookahead_env(kvrg_env):
    for name in (_LOOKAHEAD_ENV, _LOOKAHEAD_BLOCKS_ENV):
        kvrg_env.delenv(name, raising=False)
    # Resumes on the execution stream: the side-stream tests set or clear this themselves.
    kvrg_env.setenv(_LOOKAHEAD_SIDE_STREAM_ENV, "0")
    kvrg_env.setenv(_INTERVAL_ENV, "4")
    kvrg_env.setenv(_SPF_ENV, "1")
    return kvrg_env


def _lookahead_manager(reuse_by_id, free_slots=100, **kwargs):
    """Manager whose claim makes a suspended cache that the next prepare resumes."""
    mgr = _reuse_settling_manager(reuse_by_id, enable_block_reuse=True, **kwargs)
    settle = mgr.prepare_context.side_effect
    mgr.calls = []

    def claim_context(req):
        mgr.calls.append(("claim", req.py_request_id))
        cache = Mock(is_active=False)
        cache.num_committed_tokens = reuse_by_id.get(req.py_request_id, 0)
        mgr.kv_cache_map[req.py_request_id] = cache
        return True

    def prepare_context(req, reuse_limit=None, resume_stream=None):
        side = resume_stream is not None
        mgr.calls.append(("prepare_on_side_stream" if side else "prepare", req.py_request_id))
        cache = mgr.kv_cache_map[req.py_request_id]
        if not cache.is_active:
            cache.cuda_stream = resume_stream if side else "execution"
        cache.is_active = True
        return settle(req, reuse_limit)

    def rejoin_execution_stream(req):
        mgr.calls.append(("rejoin", req.py_request_id))
        mgr.kv_cache_map[req.py_request_id].cuda_stream = "execution"

    def free_resources(req):
        mgr.calls.append(("free", req.py_request_id))
        mgr.kv_cache_map.pop(req.py_request_id, None)

    mgr.claim_context.side_effect = claim_context
    mgr.prepare_context.side_effect = prepare_context
    mgr.free_resources.side_effect = free_resources
    mgr.rejoin_execution_stream.side_effect = rejoin_execution_stream
    mgr.side_stream.return_value = _SIDE_STREAM
    mgr.index_mapper.num_free_slots.return_value = free_slots
    mgr._resume_gate_refuses.return_value = False
    return mgr


def _steps_to_pass(sched, mgr, active):
    """Run the generation steps of one interval with lookahead; return what each did.

    Ends with the next ``schedule_request`` being the context pass.
    """
    steps = []
    while True:
        out = sched.schedule_request(active, set())
        assert ids(out.context_requests) == []
        first = len(mgr.calls)
        sched.lookahead_admit_context(active, set(), out.generation_requests)
        steps.append(mgr.calls[first:])
        if sched._prefill_decode_interval.remaining == 0:
            return steps


class TestContextAdmissionLookahead:
    def _scheduler(self, mgr, max_num_tokens=1024):
        sched = make_scheduler(mgr, max_num_tokens=max_num_tokens, ctx_chunk_config=(None, 64))
        gen = make_gen_request(0)
        # Admitting a context starts the interval: four generation passes follow.
        assert ids(sched.schedule_request([gen, make_ctx_request(1, 100)], set()).context_requests)
        return sched, gen

    def test_off_by_default(self, lookahead_env):
        sched = make_scheduler(_lookahead_manager({}), ctx_chunk_config=(None, 64))
        assert not sched.admission_lookahead_enabled

    @pytest.mark.parametrize(
        "missing", ["interval", "chunked_prefill", "block_reuse", "cache_tier_below_gpu"]
    )
    def test_stays_off_where_it_cannot_run(self, lookahead_env, missing):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "2")
        if missing == "interval":
            lookahead_env.delenv(_INTERVAL_ENV)
        mgr = _lookahead_manager({}, has_cache_tier_below_gpu=missing != "cache_tier_below_gpu")
        mgr.enable_block_reuse = missing != "block_reuse"
        chunking = None if missing == "chunked_prefill" else (None, 64)
        assert not make_scheduler(mgr, ctx_chunk_config=chunking).admission_lookahead_enabled

    def test_stays_off_with_the_out_of_pages_retry_gate(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "2")
        lookahead_env.setenv(_KVRG_ENV, "1")
        mgr = _lookahead_manager({})
        assert not make_scheduler(mgr, ctx_chunk_config=(None, 64)).admission_lookahead_enabled

    @pytest.mark.parametrize("raw", ["0", "-1", "many"])
    def test_refuses_a_block_budget_below_one(self, lookahead_env, raw):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "2")
        lookahead_env.setenv(_LOOKAHEAD_BLOCKS_ENV, raw)
        with pytest.raises(
            ValueError, match=f"{_LOOKAHEAD_BLOCKS_ENV} must be a positive integer, got '{raw}'"
        ):
            make_scheduler(_lookahead_manager({}), ctx_chunk_config=(None, 64))
        lookahead_env.delenv(_LOOKAHEAD_BLOCKS_ENV)
        sched = make_scheduler(_lookahead_manager({}), ctx_chunk_config=(None, 64))
        assert sched._admission_lookahead.block_budget == 8192

    def test_predicts_the_pass_order_and_probes_each_prompt_once(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "1")
        mgr = _lookahead_manager({2: 0, 3: 960})
        # One chunk of room at the pass: the shortest uncached prompt takes it.
        sched, gen = self._scheduler(mgr, max_num_tokens=1 + 64)
        cold, warm = make_ctx_request(2, 1000), make_ctx_request(3, 1000)
        steps = _steps_to_pass(sched, mgr, [gen, cold, warm])
        assert steps[-1] == [("claim", 3), ("prepare", 3)]
        out = sched.schedule_request([gen, cold, warm], set())
        assert ids(out.context_requests) == [3]
        # The pass ranks by the estimates lookahead probed.
        probed = [c.args[0].py_request_id for c in mgr.probe_context_reuse.call_args_list]
        assert sorted(probed) == [2, 3]

    def test_arrival_order_without_aging_needs_no_probe(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "1")
        lookahead_env.setenv(_AGING_ENV, "0")
        mgr = _lookahead_manager({2: 0, 3: 960})
        sched, gen = self._scheduler(mgr, max_num_tokens=1 + 64)
        first, second = make_ctx_request(2, 1000), make_ctx_request(3, 1000)
        steps = _steps_to_pass(sched, mgr, [gen, first, second])
        assert steps[-1] == [("claim", 2), ("prepare", 2)]
        assert ids(sched.schedule_request([gen, first, second], set()).context_requests) == [2]
        mgr.probe_context_reuse.assert_not_called()

    def test_prepares_in_the_steps_before_the_pass_and_the_pass_admits(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "2")
        mgr = _lookahead_manager({2: 960})
        sched, gen = self._scheduler(mgr)
        ctx = make_ctx_request(2, context_remaining_length=1000)
        steps = _steps_to_pass(sched, mgr, [gen, ctx])
        # Only the two steps before the pass act; claim and resume fit one step.
        assert steps == [[], [], [("claim", 2), ("prepare", 2)], []]
        out = sched.schedule_request([gen, ctx], set())
        assert ids(out.context_requests) == [2]
        assert ctx.context_remaining_length == 40
        assert mgr.calls.count(("claim", 2)) == 1
        assert not sched._admission_lookahead.held
        assert sched._admission_lookahead.stats["admitted_prepared"] == 1

    def test_over_budget_claim_and_resume_split_across_steps(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "3")
        # Claim 16 prompt blocks, resume 2 x 15 reused blocks: 46 > 20.
        lookahead_env.setenv(_LOOKAHEAD_BLOCKS_ENV, "20")
        mgr = _lookahead_manager({2: 960})
        sched, gen = self._scheduler(mgr)
        ctx = make_ctx_request(2, context_remaining_length=1000)
        steps = _steps_to_pass(sched, mgr, [gen, ctx])
        assert steps == [[], [], [("claim", 2)], [("prepare", 2)]]
        assert sched._admission_lookahead.stats["split"] == 1

    def test_waits_for_the_input_copy_before_the_first_change_only(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "4")
        mgr = _lookahead_manager({2: 960})
        sched, gen = self._scheduler(mgr)
        ctx = make_ctx_request(2, context_remaining_length=1000)
        waits = []
        for _ in range(4):
            out = sched.schedule_request([gen, ctx], set())
            sched.lookahead_admit_context(
                [gen, ctx], set(), out.generation_requests, lambda: waits.append(len(mgr.calls))
            )
        # Once, right before the claim; the later steps change nothing.
        assert len(waits) == 1 and mgr.calls[waits[0]] == ("claim", 2)

    def test_request_the_pass_does_not_admit_is_released(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "2")
        mgr = _lookahead_manager({2: 0, 3: 0})
        sched, gen = self._scheduler(mgr, max_num_tokens=256)
        first, second = make_ctx_request(2, 64), make_ctx_request(3, 64)
        _steps_to_pass(sched, mgr, [gen, first, second])
        assert sorted(sched._admission_lookahead.held) == [2, 3]
        sched.max_num_tokens = 1 + 64  # the pass turns out to fit only one
        out = sched.schedule_request([gen, first, second], set())
        assert ids(out.context_requests) == [2]
        assert ("free", 3) in mgr.calls and 3 not in mgr.kv_cache_map
        assert second.context_current_position == 0
        assert not sched._admission_lookahead.held

    def test_generation_short_of_pages_takes_them_back_before_evicting(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "4")
        mgr = _lookahead_manager({2: 960}, can_evict=True)
        sched, gen = self._scheduler(mgr)
        ctx = make_ctx_request(2, context_remaining_length=1000)
        out = sched.schedule_request([gen, ctx], set())
        sched.lookahead_admit_context([gen, ctx], set(), out.generation_requests)
        assert sched._admission_lookahead.held[2].resumed
        # The decoding request now needs the pages the prepared request holds.
        mgr.try_allocate_generation.side_effect = lambda req: 2 not in mgr.kv_cache_map
        out = sched.schedule_request([gen, ctx], set())
        assert ids(out.generation_requests) == [0]
        assert out.paused_requests == []
        assert ("free", 2) in mgr.calls
        assert sched._admission_lookahead.stats["released_for_pages"] == 1

    def test_context_refused_for_pages_retries_after_unreached_lookahead_gives_way(
        self, lookahead_env
    ):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "2")
        mgr = _lookahead_manager({2: 960, 3: 0})
        sched, gen = self._scheduler(mgr)
        prepared = make_ctx_request(2, context_remaining_length=1000)
        _steps_to_pass(sched, mgr, [gen, prepared])
        # A short request arriving just before the pass is tried first and
        # fits only once the prepared request's pages are back.
        late = make_ctx_request(3, context_remaining_length=30)
        mgr.resize_context.side_effect = lambda req, n: not (
            req.py_request_id == 3 and mgr.kv_cache_map.get(2, Mock(is_active=False)).is_active
        )
        out = sched.schedule_request([gen, prepared, late], set())
        assert sorted(ids(out.context_requests)) == [2, 3]
        assert sched._admission_lookahead.stats["released_for_pages"] == 1

    def test_nothing_prepared_above_the_resume_gate_or_short_of_index_slots(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "4")
        for mgr in (_lookahead_manager({}), _lookahead_manager({}, free_slots=1)):
            if mgr.index_mapper.num_free_slots() > 1:
                mgr._resume_gate_refuses.return_value = True
            sched, gen = self._scheduler(mgr)
            active = [gen, make_ctx_request(2, 64), make_ctx_request(3, 64)]
            for _ in range(4):
                out = sched.schedule_request(active, set())
                sched.lookahead_admit_context(active, set(), out.generation_requests)
            assert not any(call[0] == "claim" for call in mgr.calls)

    def test_ranks_with_the_same_requests_make_the_same_calls(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "3")
        lookahead_env.setenv(_LOOKAHEAD_BLOCKS_ENV, "24")

        def run(clock):
            mgr = _lookahead_manager({2: 960, 3: 320, 4: 0})
            sched, gen = self._scheduler(mgr)
            active = [gen] + [make_ctx_request(r, 1000) for r in (2, 3, 4)]
            with patch(
                "tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2.time.perf_counter", clock
            ):
                for _ in range(12):
                    out = sched.schedule_request(active, set())
                    sched.lookahead_admit_context(active, set(), out.generation_requests)
                    for req in out.context_requests:
                        active.remove(req)
            return mgr.calls

        fast, slow = itertools.count(0, 1e-6), itertools.count(0, 1.0)
        assert run(lambda: next(fast)) == run(lambda: next(slow))

    def test_generation_give_back_holds_lookahead_until_the_pass(self, lookahead_env):
        lookahead_env.setenv(_INTERVAL_ENV, "10")
        lookahead_env.setenv(_LOOKAHEAD_ENV, "4")
        mgr = _lookahead_manager({2: 960}, can_evict=True)
        sched, gen = self._scheduler(mgr)
        ctx = make_ctx_request(2, context_remaining_length=1000)
        # Decoding stays short of pages while request 2 holds a cache.
        mgr.try_allocate_generation.side_effect = lambda req: 2 not in mgr.kv_cache_map
        while True:
            out = sched.schedule_request([gen, ctx], set())
            if ids(out.context_requests):
                break
            assert out.paused_requests == []
            sched.lookahead_admit_context([gen, ctx], set(), out.generation_requests)
        # One claim and one give-back in the whole window, then the pass admits it.
        assert ids(out.context_requests) == [2]
        assert mgr.calls.count(("claim", 2)) == 1
        stats = sched._admission_lookahead.stats
        assert stats["released_for_pages"] == 1 and stats["claims"] == 1
        assert not sched._admission_lookahead.refused

    def test_successful_retry_is_not_a_page_refusal(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "2")
        lookahead_env.setenv(_DIAG_ENV, "1")
        mgr = _lookahead_manager({2: 960, 3: 0})
        sched, gen = self._scheduler(mgr)
        prepared = make_ctx_request(2, context_remaining_length=1000)
        _steps_to_pass(sched, mgr, [gen, prepared])
        late = make_ctx_request(3, context_remaining_length=30)
        mgr.resize_context.side_effect = lambda req, n: not (
            req.py_request_id == 3 and mgr.kv_cache_map.get(2, Mock(is_active=False)).is_active
        )
        out = sched.schedule_request([gen, prepared, late], set())
        assert sorted(ids(out.context_requests)) == [2, 3]
        assert sched._admission_lookahead.stats["released_for_pages"] == 1
        # As without lookahead: nothing was refused, so nothing backs off.
        assert sched._ctx_page_backoff.remaining == 0
        assert sched._admission_diag._window["page_refused"] == 0

    def test_side_stream_resume_rejoins_before_the_pass_uses_the_cache(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "2")
        lookahead_env.setenv(_LOOKAHEAD_SIDE_STREAM_ENV, "1")
        mgr = _lookahead_manager({2: 960})
        sched, gen = self._scheduler(mgr)
        ctx = make_ctx_request(2, context_remaining_length=1000)
        steps = _steps_to_pass(sched, mgr, [gen, ctx])
        assert steps == [[], [], [("claim", 2), ("prepare_on_side_stream", 2)], []]
        assert mgr.kv_cache_map[2].cuda_stream == _SIDE_STREAM
        first = len(mgr.calls)
        out = sched.schedule_request([gen, ctx], set())
        assert ids(out.context_requests) == [2]
        # Back on the execution stream before the pass prepares or resizes it.
        assert mgr.calls[first:][:2] == [("rejoin", 2), ("prepare", 2)]
        assert mgr.kv_cache_map[2].cuda_stream == "execution"
        assert sched._admission_lookahead.stats["rejoined"] == 1

    def test_side_stream_on_by_default(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "2")
        lookahead_env.delenv(_LOOKAHEAD_SIDE_STREAM_ENV)
        mgr = _lookahead_manager({2: 960})
        sched, gen = self._scheduler(mgr)
        ctx = make_ctx_request(2, context_remaining_length=1000)
        steps = _steps_to_pass(sched, mgr, [gen, ctx])
        assert sched._admission_lookahead.side_stream
        assert steps == [[], [], [("claim", 2), ("prepare_on_side_stream", 2)], []]
        first = len(mgr.calls)
        out = sched.schedule_request([gen, ctx], set())
        assert ids(out.context_requests) == [2]
        assert mgr.calls[first:][:2] == [("rejoin", 2), ("prepare", 2)]
        assert mgr.kv_cache_map[2].cuda_stream == "execution"

    def test_side_stream_off_with_zero(self, lookahead_env):
        lookahead_env.setenv(_LOOKAHEAD_ENV, "2")
        lookahead_env.setenv(_LOOKAHEAD_SIDE_STREAM_ENV, "0")
        mgr = _lookahead_manager({2: 960})
        sched, gen = self._scheduler(mgr)
        ctx = make_ctx_request(2, context_remaining_length=1000)
        steps = _steps_to_pass(sched, mgr, [gen, ctx])
        assert steps == [[], [], [("claim", 2), ("prepare", 2)], []]
        sched.schedule_request([gen, ctx], set())
        assert not sched._admission_lookahead.side_stream
        assert ("rejoin", 2) not in mgr.calls
        mgr.side_stream.assert_not_called()


# ===========================================================================
# Pass-aged shortest prefill first (TRTLLM_SCHED_SPF_MAX_WAIT_PASSES & co.)
# ===========================================================================


@pytest.fixture
def pass_aged_env(admission_env):
    """Shortest prefill first, when a test turns it on, is the pass-aged order.

    ``TRTLLM_SCHED_SPF_MAX_WAIT_PASSES`` is set to that order's own default, 128,
    so ``TRTLLM_SCHED_SHORTEST_PREFILL_FIRST=1`` alone selects it.
    """
    admission_env.setenv(_SPF_WAIT_ENV, "128")
    return admission_env


class TestShortestPrefillFirstOrderSelection:
    def _order(self):
        return make_scheduler(make_kv_cache_manager())._shortest_prefill_first

    def test_spf_alone_selects_the_work_aged_order(self, admission_env):
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import ShortestPrefillFirstOrder

        admission_env.setenv(_SPF_ENV, "1")
        assert type(self._order()) is ShortestPrefillFirstOrder

    @pytest.mark.parametrize("name", _PASS_AGED_ENVS)
    def test_any_pass_aged_setting_selects_the_pass_aged_order(self, admission_env, name):
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
            PassAgedShortestPrefillFirstOrder,
        )

        admission_env.setenv(_SPF_ENV, "1")
        admission_env.setenv(name, "3")
        assert type(self._order()) is PassAgedShortestPrefillFirstOrder

    def test_delivery_recipe_settings(self, admission_env):
        """SPF on with a 512-pass wait: the pass-aged order with those settings."""
        from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import (
            PassAgedShortestPrefillFirstOrder,
        )

        admission_env.setenv(_SPF_ENV, "1")
        admission_env.setenv(_SPF_WAIT_ENV, "512")
        order = make_scheduler(make_kv_cache_manager(), max_num_tokens=8192)._shortest_prefill_first
        assert type(order) is PassAgedShortestPrefillFirstOrder
        assert (
            order.max_wait_passes,
            order.max_age_passes,
            order.aged_lead_every,
            order.first_chunk_max_wait_passes,
            order.first_chunk_max_tokens,
        ) == (512, 0, 1, 0, 8192)

    def test_both_orders_requested_is_an_error(self, admission_env):
        admission_env.setenv(_SPF_ENV, "1")
        admission_env.setenv(_SPF_WAIT_ENV, "512")
        admission_env.setenv(_AGING_ENV, "64")
        with pytest.raises(ValueError, match="two"):
            make_scheduler(make_kv_cache_manager())

    @pytest.mark.parametrize("name", [*_PASS_AGED_ENVS, _AGING_ENV])
    def test_settings_without_spf_select_nothing(self, admission_env, name):
        admission_env.setenv(name, "3")
        assert self._order() is None

    def test_pass_aged_order_rejects_token_clock_features(self, admission_env):
        admission_env.setenv(_SPF_ENV, "1")
        admission_env.setenv(_SPF_WAIT_ENV, "512")
        admission_env.setenv("TRTLLM_SCHED_PREFIX_SKIP_PRIORITIZE", "1")
        with pytest.raises(ValueError, match="TRTLLM_SCHED_PREFIX_SKIP_PRIORITIZE"):
            make_scheduler(make_kv_cache_manager())


class TestPassAgedShortestPrefillFirstPolicy:
    def test_arrival_order_without_opt_in(self, pass_aged_env):
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=150)
        out = sched.schedule_request([make_ctx_request(1, 1000), make_ctx_request(2, 100)], set())
        # FCFS: the long prompt does not fit and ends admission.
        assert ids(out.context_requests) == []
        mgr.probe_context_reuse.assert_not_called()

    def test_shortest_uncached_prompt_first(self, pass_aged_env):
        pass_aged_env.setenv(_SPF_ENV, "1")
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=150)
        out = sched.schedule_request([make_ctx_request(1, 1000), make_ctx_request(2, 100)], set())
        assert ids(out.context_requests) == [2]

    def test_order_uses_the_reusable_prefix(self, pass_aged_env):
        pass_aged_env.setenv(_SPF_ENV, "1")
        # Request 2 has the longer prompt but only 50 uncached tokens.
        mgr = _reuse_settling_manager({2: 950})
        sched = make_scheduler(mgr, max_num_tokens=120)
        out = sched.schedule_request([make_ctx_request(1, 100), make_ctx_request(2, 1000)], set())
        assert ids(out.context_requests) == [2]
        assert sched._shortest_prefill_first._uncached_estimate == {1: 100, 2: 50}

    def test_ties_keep_arrival_order(self, pass_aged_env):
        pass_aged_env.setenv(_SPF_ENV, "1")
        sched = make_scheduler(_reuse_settling_manager({}), max_num_tokens=150)
        out = sched.schedule_request([make_ctx_request(3, 100), make_ctx_request(1, 100)], set())
        assert ids(out.context_requests) == [3]

    def test_started_prefill_ranks_by_remaining_context(self, pass_aged_env):
        pass_aged_env.setenv(_SPF_ENV, "1")
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        started = make_ctx_request(
            1, context_remaining_length=300, prompt_len=5000, is_first_context_chunk=False
        )
        fresh = make_ctx_request(2, context_remaining_length=150)
        out = sched.schedule_request([started, fresh], set())
        assert ids(out.context_requests)[0] == 2
        assert fresh.context_chunk_size == 150
        # The started request is ranked by what it has left, without a probe.
        assert [c.args[0].py_request_id for c in mgr.probe_context_reuse.call_args_list] == [2]

    def test_probe_runs_once_per_request(self, pass_aged_env):
        pass_aged_env.setenv(_SPF_ENV, "1")
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=50)
        waiting = [make_ctx_request(1, 300), make_ctx_request(2, 200)]
        for _ in range(3):
            assert ids(sched.schedule_request(waiting, set()).context_requests) == []
        assert mgr.probe_context_reuse.call_count == 2
        # Bookkeeping is dropped once a request is no longer pending.
        sched.schedule_request([waiting[1]], set())
        assert set(sched._shortest_prefill_first._waiting_since) == {2}

    def test_aging_restores_arrival_order(self, pass_aged_env):
        pass_aged_env.setenv(_SPF_ENV, "1")
        pass_aged_env.setenv(_SPF_WAIT_ENV, "2")
        sched = make_scheduler(_reuse_settling_manager({}), max_num_tokens=210)
        long_ctx = make_ctx_request(1, 200)
        admitted = []
        for request_id in (2, 3, 4):
            out = sched.schedule_request([long_ctx, make_ctx_request(request_id, 100)], set())
            admitted.append(ids(out.context_requests))
        # Shorter arrivals go first until the long request has waited 2 passes.
        assert admitted == [[2], [3], [1]]

    def test_prompt_that_keeps_progressing_does_not_age(self, pass_aged_env):
        pass_aged_env.setenv(_SPF_ENV, "1")
        pass_aged_env.setenv(_SPF_WAIT_ENV, "2")
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=192, ctx_chunk_config=(None, 64))
        long_ctx = make_ctx_request(1, context_remaining_length=5000, is_last_context_chunk=False)
        for request_id in range(2, 8):
            short = make_ctx_request(request_id, 64)
            out = sched.schedule_request([long_ctx, short], set())
            # The short arrival goes first; the long prompt takes the rest.
            assert ids(out.context_requests) == [1, request_id]  # non-last chunks sort first
            assert short.context_chunk_size == 64
            assert long_ctx.context_chunk_size == 128
            _admit_chunk(long_ctx)

    def test_prompt_crowded_out_ages(self, pass_aged_env):
        pass_aged_env.setenv(_SPF_ENV, "1")
        pass_aged_env.setenv(_SPF_WAIT_ENV, "2")
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=128, ctx_chunk_config=(None, 64))
        long_ctx = make_ctx_request(1, context_remaining_length=5000, is_last_context_chunk=False)
        admitted = []
        for request_id in (2, 3, 4):
            out = sched.schedule_request([long_ctx, make_ctx_request(request_id, 128)], set())
            admitted.append(ids(out.context_requests))
        # Shorter arrivals take the whole budget until request 1 has gone two
        # passes without context tokens; then it goes first.
        assert admitted == [[2], [3], [1]]

    def test_aging_counts_passes_held_by_the_interval(self, pass_aged_env):
        pass_aged_env.setenv(_SPF_ENV, "1")
        pass_aged_env.setenv(_SPF_WAIT_ENV, "2")
        pass_aged_env.setenv(_INTERVAL_ENV, "2")
        sched = make_scheduler(_reuse_settling_manager({}), max_num_tokens=211)
        gen = make_gen_request(0)
        long_ctx = make_ctx_request(1, 200)
        out = sched.schedule_request([gen, make_ctx_request(9, 100)], set())
        assert ids(out.context_requests) == [9]
        short = make_ctx_request(2, 100)
        for _ in range(2):
            out = sched.schedule_request([gen, long_ctx, short], set())
            assert ids(out.context_requests) == []
        out = sched.schedule_request([gen, long_ctx, short], set())
        # Request 1 aged while it was held, so it now goes first.
        assert ids(out.context_requests) == [1]


class TestPassAgedShortestPrefillFirstBounds:
    def test_aging_clock_runs_while_the_batch_is_full(self, pass_aged_env):
        pass_aged_env.setenv(_SPF_ENV, "1")
        pass_aged_env.setenv(_SPF_WAIT_ENV, "2")
        sched = make_scheduler(
            make_kv_cache_manager(),
            max_batch_size=2,
            max_num_tokens=128,
            ctx_chunk_config=(None, 64),
        )
        long_ctx = make_ctx_request(1, context_remaining_length=5000, is_last_context_chunk=False)
        gen_a, gen_b = make_gen_request(100), make_gen_request(101)
        admitted = []
        for request_id in (2, 3, 4):
            out = sched.schedule_request([long_ctx, make_ctx_request(request_id, 128)], set())
            admitted.append(ids(out.context_requests))
            # Two decoding requests ahead of it fill the batch: the scheduler
            # never reaches the long prompt, but it is still waiting.
            out = sched.schedule_request([gen_a, gen_b, long_ctx], set())
            assert ids(out.context_requests) == []
        # Request 1 goes two passes without context tokens (one open, one
        # full) after each admission, so it is aged on every open pass.
        assert admitted == [[2], [1], [1]]

    @pytest.mark.parametrize("spf", [False, True])
    def test_newcomer_short_of_pages_does_not_preempt_started_prefill(self, pass_aged_env, spf):
        if spf:
            pass_aged_env.setenv(_SPF_ENV, "1")
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: req.py_request_id != 2,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        started = make_ctx_request(1, 300, prompt_len=5000, is_first_context_chunk=False)
        newcomer = make_ctx_request(2, 100)
        out = sched.schedule_request([started, newcomer], set())
        assert ids(out.context_requests) == [1]
        assert ids(out.recompute_paused_requests) == []
        mgr.preempt_request.assert_not_called()

    def test_started_prefill_may_still_preempt_under_spf(self, pass_aged_env):
        pass_aged_env.setenv(_SPF_ENV, "1")
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: req.py_request_id != 1,
            has_cache_tier_below_gpu=False,
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        started = make_ctx_request(1, 300, prompt_len=5000, is_first_context_chunk=False)
        newer_started = make_ctx_request(2, 600, prompt_len=5000, is_first_context_chunk=False)
        out = sched.schedule_request([started, newer_started], set())
        # The protection applies to requests that have not started prefilling;
        # between started requests the usual newest-first preemption holds.
        assert ids(out.recompute_paused_requests) == [2]


# ===========================================================================
# Opt-in: started prefills go ahead of first chunks
# ===========================================================================


@pytest.fixture
def keep_started_env(admission_env):
    """As ``admission_env``; shortest prefill first, when on, is the pass-aged order.

    ``TRTLLM_SCHED_SPF_MAX_WAIT_PASSES`` is set to that order's own default, 128,
    so ``TRTLLM_SCHED_SHORTEST_PREFILL_FIRST=1`` alone selects it.
    """
    admission_env.setenv(_SPF_WAIT_ENV, "128")
    return admission_env


class TestKeepStartedPrefills:
    def test_off_by_default(self, keep_started_env):
        sched = make_scheduler(make_kv_cache_manager())
        assert sched._keep_started_prefills is False

    @pytest.mark.parametrize("value", ["0", "", "true", "2"])
    def test_only_one_turns_it_on(self, keep_started_env, value):
        keep_started_env.setenv(_KEEP_STARTED_ENV, value)
        assert make_scheduler(make_kv_cache_manager())._keep_started_prefills is False
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        assert make_scheduler(make_kv_cache_manager())._keep_started_prefills is True

    @pytest.mark.parametrize("spf", [False, True])
    def test_unset_never_reorders(self, keep_started_env, spf):
        """With the knob unset the reordering helper is never reached."""
        if spf:
            keep_started_env.setenv(_SPF_ENV, "1")
        sched = make_scheduler(
            _reuse_settling_manager({}), max_num_tokens=192, ctx_chunk_config=(None, 64)
        )
        with patch.object(
            type(sched), "_started_prefills_first", side_effect=AssertionError("reordered")
        ):
            history = _crowded_long_prefill(sched, 6)
        assert len(history) == 6

    @pytest.mark.parametrize("spf", [False, True])
    def test_unset_keeps_decisions(self, keep_started_env, spf):
        """Unset and "0" give the same admissions and chunk sizes."""

        def run():
            sched = make_scheduler(
                _reuse_settling_manager({}), max_num_tokens=192, ctx_chunk_config=(None, 64)
            )
            return _crowded_long_prefill(sched, 8)

        if spf:
            keep_started_env.setenv(_SPF_ENV, "1")
        unset = run()
        keep_started_env.setenv(_KEEP_STARTED_ENV, "0")
        assert run() == unset
        if spf:
            # Shortest prefill first: every short arrival goes ahead and the
            # long prompt only gets what is left of the budget.
            assert all(chunk == 64 for _, chunk in unset)

    def test_started_prefill_goes_ahead_of_shorter_first_chunk(self, keep_started_env):
        keep_started_env.setenv(_SPF_ENV, "1")
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        mgr = _reuse_settling_manager({})
        sched = make_scheduler(mgr, max_num_tokens=200, ctx_chunk_config=(None, 64))
        started = _started(1, remaining=300, prompt_len=5000)
        fresh = make_ctx_request(2, context_remaining_length=150)
        out = sched.schedule_request([started, fresh], set())
        # The started prompt takes the budget rounded to the chunk unit; the
        # 8 tokens left are less than one unit, so the first chunk waits.
        assert ids(out.context_requests) == [1]
        assert started.context_chunk_size == 192

    def test_crowded_long_prefill_runs_back_to_back(self, keep_started_env):
        keep_started_env.setenv(_SPF_ENV, "1")
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        sched = make_scheduler(
            _reuse_settling_manager({}), max_num_tokens=192, ctx_chunk_config=(None, 64)
        )
        history = _crowded_long_prefill(sched, 8)
        # A full chunk on every pass; no short arrival is admitted meanwhile.
        assert history == [([1], 192)] * 8

    def test_first_chunks_get_the_budget_left_over(self, keep_started_env):
        keep_started_env.setenv(_SPF_ENV, "1")
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        sched = make_scheduler(
            _reuse_settling_manager({}), max_num_tokens=256, ctx_chunk_config=(None, 64)
        )
        finishing = _started(1, remaining=64, last=True)
        shorter, longer = make_ctx_request(2, 128), make_ctx_request(3, 64)
        out = sched.schedule_request([finishing, shorter, longer], set())
        # The started prompt's last chunk first, then the first chunks in
        # shortest-prefill-first order with what is left.
        assert finishing.context_chunk_size == 64
        assert longer.context_chunk_size == 64
        assert shorter.context_chunk_size == 128
        assert sorted(ids(out.context_requests)) == [1, 2, 3]

    def test_starts_wait_while_a_prompt_is_mid_prefill(self, keep_started_env):
        """New prompts start only once the started one leaves budget over."""
        keep_started_env.setenv(_SPF_ENV, "1")
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        sched = make_scheduler(
            _reuse_settling_manager({}), max_num_tokens=128, ctx_chunk_config=(None, 64)
        )
        long_ctx = _started(1, remaining=320)
        waiting = [make_ctx_request(r, 64) for r in (2, 3, 4)]
        admitted = []
        for _ in range(4):
            long_ctx.is_last_context_chunk = long_ctx.context_remaining_length <= 128
            mid_prefill = [long_ctx] if long_ctx.context_remaining_length > 0 else []
            out = sched.schedule_request(mid_prefill + waiting, set())
            admitted.append(ids(out.context_requests))
            if 1 in admitted[-1]:
                _admit_chunk(long_ctx)
            waiting = [r for r in waiting if r.py_request_id not in admitted[-1]]
        # 320 tokens: 128, 128, then the last 64 and one waiting prompt; then
        # the waiting prompts take the whole budget.
        assert admitted[:2] == [[1], [1]]
        assert sorted(admitted[2]) == [1, 2]
        assert sorted(admitted[3]) == [3, 4]

    def test_started_keep_their_order_and_others_their_positions(self, keep_started_env):
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        sched = make_scheduler(make_kv_cache_manager())
        enc = make_encoder_request(9, encoder_output_len=4)
        a, b = make_ctx_request(1, 100), make_ctx_request(2, 100)
        s1, s2 = _started(3, 500), _started(4, 50)
        ordered = sched._started_prefills_first([enc, a, s1, b, s2])
        assert ids(ordered) == [9, 3, 4, 1, 2]
        ordered = sched._started_prefills_first([a, enc, s2, b, s1])
        assert ids(ordered) == [4, 9, 3, 1, 2]

    @pytest.mark.parametrize("kinds", [[True, True], [False, False], []])
    def test_nothing_to_reorder_returns_the_list(self, keep_started_env, kinds):
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        sched = make_scheduler(make_kv_cache_manager())
        candidates = [
            make_ctx_request(i, 100, is_first_context_chunk=first) for i, first in enumerate(kinds)
        ]
        assert sched._started_prefills_first(candidates) is candidates

    def test_started_order_follows_shortest_prefill_first(self, keep_started_env):
        keep_started_env.setenv(_SPF_ENV, "1")
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        sched = make_scheduler(
            _reuse_settling_manager({}), max_num_tokens=128, ctx_chunk_config=(None, 64)
        )
        long_left, short_left = _started(1, remaining=4096), _started(2, remaining=640)
        fresh = make_ctx_request(3, 64)
        out = sched.schedule_request([long_left, short_left, fresh], set())
        # Among started prompts the policy order stands: the one with less
        # left first, taking the whole budget.
        assert ids(out.context_requests) == [2]

    @pytest.mark.parametrize("keep_started", [False, True])
    def test_aged_first_chunk_waits_behind_a_started_prompt(self, keep_started_env, keep_started):
        """Shortest-prefill-first aging moves a crowded-out first chunk ahead of a
        started prompt; with the knob the started prompt runs to its last chunk first."""
        keep_started_env.setenv(_SPF_ENV, "1")
        keep_started_env.setenv(_SPF_WAIT_ENV, "2")
        if keep_started:
            keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        sched = make_scheduler(
            _reuse_settling_manager({}), max_num_tokens=128, ctx_chunk_config=(None, 64)
        )
        started = _started(1, remaining=640)
        # More uncached tokens than the started prompt has left: last in policy
        # order until it ages.
        fresh = make_ctx_request(2, 8192)
        admitted = []
        for _ in range(6):
            started.context_chunk_size = 0
            started.is_last_context_chunk = started.context_remaining_length <= 128
            mid_prefill = [started] if started.context_remaining_length > 0 else []
            out = sched.schedule_request(mid_prefill + [fresh], set())
            admitted.append(ids(out.context_requests))
            if 2 in admitted[-1]:
                break
            _admit_chunk(started)
        if keep_started:
            assert admitted == [[1]] * 5 + [[2]]
        else:
            assert admitted == [[1], [1], [2]]

    @pytest.mark.parametrize("keep_started", [False, True])
    def test_max_age_bound_keeps_its_lead_over_started_prompts(
        self, keep_started_env, keep_started
    ):
        """A first chunk aged by max_age_passes stays ahead of a newer started prompt."""
        keep_started_env.setenv(_SPF_ENV, "1")
        keep_started_env.setenv(_SPF_WAIT_ENV, "100")
        keep_started_env.setenv(_SPF_AGE_ENV, "2")
        if keep_started:
            keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        sched = make_scheduler(
            _reuse_settling_manager({}), max_num_tokens=128, ctx_chunk_config=(None, 64)
        )
        # The long cold prompt arrived first; the shorter one starts ahead of it.
        cold = make_ctx_request(2, 8192)
        short = make_ctx_request(1, 640, is_last_context_chunk=False)
        admitted = []
        for _ in range(3):
            short.context_chunk_size = 0
            short.is_last_context_chunk = short.context_remaining_length <= 128
            out = sched.schedule_request([cold, short], set())
            admitted.append(ids(out.context_requests))
            if 1 in admitted[-1]:
                _admit_chunk(short)
        # On the third pass both are aged by arrival and keep arrival order.
        assert admitted == [[1], [1], [2]]
        assert sched._shortest_prefill_first.bounded_leads() == {1, 2}

    def test_first_chunk_bound_keeps_its_lead_over_started_prompts(self, keep_started_env):
        """A one-step first chunk that waited first_chunk_max_wait_passes goes ahead of a
        started prompt."""
        keep_started_env.setenv(_SPF_ENV, "1")
        keep_started_env.setenv(_SPF_WAIT_ENV, "100")
        keep_started_env.setenv(_SPF_FIRST_CHUNK_WAIT_ENV, "2")
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        sched = make_scheduler(
            _reuse_settling_manager({}), max_num_tokens=128, ctx_chunk_config=(None, 64)
        )
        started = _started(1, remaining=640)
        fresh = make_ctx_request(2, 128)
        admitted = []
        for _ in range(3):
            started.context_chunk_size = 0
            started.is_last_context_chunk = started.context_remaining_length <= 128
            out = sched.schedule_request([started, fresh], set())
            admitted.append(ids(out.context_requests))
            if 1 in admitted[-1]:
                _admit_chunk(started)
        assert admitted == [[1], [1], [2]]
        assert sched._shortest_prefill_first.bounded_leads() == {2}

    def test_leads_stay_in_front_of_started(self, keep_started_env):
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        sched = make_scheduler(make_kv_cache_manager())
        enc = make_encoder_request(9, encoder_output_len=4)
        a, b = make_ctx_request(1, 100), make_ctx_request(2, 100)
        s1, s2 = _started(3, 500), _started(4, 50)
        ordered = sched._started_prefills_first([enc, b, s2, a, s1], frozenset({2, 4}))
        assert ids(ordered) == [9, 2, 4, 3, 1]

    def test_reserved_first_chunk_waits_without_being_touched(self, keep_started_env):
        """A stage-held first chunk that gets no budget is neither tried nor released."""
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        mgr = make_kv_cache_manager()
        sched = make_scheduler(mgr, max_num_tokens=128, ctx_chunk_config=(None, 64))
        started = _started(1, remaining=4096)
        reserved = make_ctx_request(2, 64)
        reserved.py_pp_reserved_depth = 0
        out = sched.schedule_request([reserved, started], set())
        assert ids(out.context_requests) == [1]
        prepared = [c.args[0].py_request_id for c in mgr.prepare_context.call_args_list]
        assert 2 not in prepared
        mgr.suspend_request.assert_not_called()
        mgr.free_resources.assert_not_called()

    def test_first_chunk_short_of_pages_does_not_preempt_started(self, keep_started_env):
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0), has_cache_tier_below_gpu=False
        )
        victim = _started(99, 100, last=True)
        reqs = [make_ctx_request(0, 100), victim]

        out = make_scheduler(mgr, max_num_tokens=1000).schedule_request(reqs, set())
        assert ids(out.recompute_paused_requests) == [99]  # unset: the started prompt is preempted

        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(0), has_cache_tier_below_gpu=False
        )
        out = make_scheduler(mgr, max_num_tokens=1000).schedule_request(reqs, set())
        assert ids(out.context_requests) == [99]
        assert ids(out.recompute_paused_requests) == []
        mgr.preempt_request.assert_not_called()

    def test_refused_started_prompt_is_protected_from_first_chunks(self, keep_started_env):
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        mgr = make_kv_cache_manager(
            resize_context_fn=lambda req, n: False, has_cache_tier_below_gpu=False
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        started = _started(1, 100, last=True)
        out = sched.schedule_request([started, make_ctx_request(2, 100)], set())
        assert ids(out.context_requests) == []
        assert ids(out.recompute_paused_requests) == []
        mgr.preempt_request.assert_not_called()

    def test_started_prompts_may_still_preempt_each_other(self, keep_started_env):
        """No deadlock when every started prompt holds pages: the oldest gets them."""
        keep_started_env.setenv(_KEEP_STARTED_ENV, "1")
        mgr = make_kv_cache_manager(
            resize_context_fn=_out_of_pages_for(1), has_cache_tier_below_gpu=False
        )
        sched = make_scheduler(mgr, max_num_tokens=1000)
        oldest, newer = _started(1, 300, last=True), _started(2, 600, last=True)
        out = sched.schedule_request([oldest, newer, make_ctx_request(3, 100)], set())
        assert ids(out.recompute_paused_requests) == [2]
        assert ids(out.context_requests) == []
