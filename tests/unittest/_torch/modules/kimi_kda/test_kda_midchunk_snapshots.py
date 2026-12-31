# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the shared KDA snapshot lifecycle with an in-memory request and a mock page."""

from unittest.mock import Mock, call

import pytest

from tensorrt_llm._torch.modules.kimi_kda.midchunk_snapshots import KDAMidchunkSnapshotMixin
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import BlockReusePolicy
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
    MambaHybridCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import _get_forced_context_chunk_size
from tensorrt_llm.llmapi.llm_args import BlockReuseConfig, KvCacheConfig, MambaStateConfig

pytestmark = pytest.mark.cpu_only
_TOKENS = list(range(1000, 1300))


class _CacheManagerStub(MambaHybridCacheManagerV2):
    local_num_mamba_layers = 1
    block_reuse_policy = BlockReusePolicy.PER_REQUEST
    tokens_per_block = 64
    _ledger_tokens_per_block = tokens_per_block
    vocab_size = 2048
    num_extra_kv_tokens = 0
    _shared_draft_block_width = 0
    conversation_manager = None

    def __init__(
        self, cache: Mock, *, enable_block_reuse: bool = True, is_draft: bool = False
    ) -> None:
        self.enable_block_reuse = enable_block_reuse
        self.is_draft = is_draft
        self.kv_cache_config = KvCacheConfig(
            enable_block_reuse=enable_block_reuse,
            block_reuse_config=BlockReuseConfig(enable_branch_snapshot=enable_block_reuse),
            mamba_state_config=MambaStateConfig(additional_snapshot_offsets_from_start=[256]),
        )
        self.kv_cache_map = {7: cache}
        self._branch_snapshot_points = {}
        self._branch_snapshots_taken_total = 0
        self._waiter_snapshot_points = None
        self._inflight_prefix_points_requested_total = 0
        self._inflight_prefix_points_taken_total = 0

    def prepare_resources(self, scheduled_batch: ScheduledRequests) -> None:
        for request in scheduled_batch.context_requests:
            self.kv_cache_map[request.py_request_id].capacity = (
                request.context_current_position + request.context_chunk_size
            )

    def free_resources(self, request: LlmRequest, pin_on_release: bool = False) -> None:
        del self.kv_cache_map[request.py_request_id]

    def _reuse_token_source(self, req: LlmRequest) -> list[int]:
        return req.get_tokens(0)


class _SnapshotManager(KDAMidchunkSnapshotMixin, _CacheManagerStub):
    def _get_kda_midchunk_snapshot_alignment(self) -> int:
        return 64


def _request(request_id: int) -> LlmRequest:
    request = LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=_TOKENS,
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    request.context_current_position = 128
    request.context_chunk_size = request.context_remaining_length
    return request


def _cache() -> Mock:
    cache = Mock(
        spec_set=[
            "is_active",
            "capacity",
            "history_length",
            "num_committed_tokens",
            "pending_ssm_snapshot_slot",
            "acquire_ssm_snapshot_slot",
            "release_ssm_snapshot_slot",
            "resize",
            "commit",
            "stop_committing",
            "enable_swa_scratch_reuse",
        ],
        is_active=True,
        capacity=128,
        history_length=128,
        num_committed_tokens=128,
        pending_ssm_snapshot_slot=None,
    )

    def acquire() -> int:
        assert cache.pending_ssm_snapshot_slot is None
        cache.pending_ssm_snapshot_slot = 40
        return 40

    def release() -> None:
        cache.pending_ssm_snapshot_slot = None

    def resize(capacity: int | None, history_length: int) -> bool:
        assert cache.history_length <= history_length <= cache.capacity
        cache.history_length = history_length
        return True

    def commit(tokens: list[int], ssm_from_pending: bool = False) -> None:
        if ssm_from_pending:
            assert cache.pending_ssm_snapshot_slot is not None
            cache.pending_ssm_snapshot_slot = None
        cache.num_committed_tokens += len(tokens)

    cache.acquire_ssm_snapshot_slot.side_effect = acquire
    cache.release_ssm_snapshot_slot.side_effect = release
    cache.resize.side_effect = resize
    cache.commit.side_effect = commit
    return cache


_SnapshotStep = tuple[_SnapshotManager, LlmRequest, ScheduledRequests, Mock]


@pytest.fixture
def snapshot_step() -> _SnapshotStep:
    cache = _cache()
    manager = _SnapshotManager(cache)
    request = _request(7)
    batch = ScheduledRequests()
    batch.append_context_request(request)
    manager.prepare_expect_snapshot_points(batch.context_requests)
    return manager, request, batch, cache


def test_fetched_snapshot_commits_only_tokens_through_the_point(
    snapshot_step: _SnapshotStep,
) -> None:
    manager, request, batch, cache = snapshot_step
    manager.prepare_resources(batch)
    assert manager.get_kda_midchunk_snapshots([3, 7]) == [(1, 40, 128)]

    request.context_current_position += request.context_chunk_size
    manager.update_context_resources(batch)

    assert cache.method_calls == [
        call.acquire_ssm_snapshot_slot(),
        call.resize(None, 256),
        call.commit(_TOKENS[128:256], ssm_from_pending=True),
        call.resize(None, 300),
        call.stop_committing(),
    ]
    assert manager.get_kda_midchunk_snapshots([7]) == []


@pytest.mark.parametrize("source", ["scheduled", "late_waiter", "branch"])
def test_midchunk_snapshot_precedes_boundary_commit(
    snapshot_step: _SnapshotStep, source: str
) -> None:
    manager, request, batch, cache = snapshot_step
    if source == "late_waiter":
        assert request.py_midchunk_pass_point is None
        assert manager.request_prefix_snapshot(request, 192)
    else:
        if source == "branch":
            manager._branch_snapshot_points[request.py_request_id] = 192
        else:
            manager.kv_cache_config.mamba_state_config.additional_snapshot_offsets_from_start = [
                192,
                256,
            ]
        manager.prepare_expect_snapshot_points(batch.context_requests)
    assert request.expect_snapshot_points == [192, 256]
    assert request.py_midchunk_pass_point == 192
    request.context_chunk_size = _get_forced_context_chunk_size(request)
    assert request.context_chunk_size == 128

    manager.prepare_resources(batch)
    assert manager.get_kda_midchunk_snapshots([7]) == [(0, 40, 64)]
    request.context_current_position += request.context_chunk_size
    manager.update_context_resources(batch)

    assert cache.method_calls == [
        call.acquire_ssm_snapshot_slot(),
        call.resize(None, 192),
        call.commit(_TOKENS[128:192], ssm_from_pending=True),
        call.resize(None, 256),
        call.commit(_TOKENS[192:256]),
    ]
    assert cache.num_committed_tokens == cache.history_length == 256


@pytest.mark.parametrize("step_ran", [False, True], ids=["interrupted", "completed"])
def test_unfetched_snapshot_releases_page(snapshot_step: _SnapshotStep, step_ran: bool) -> None:
    manager, request, batch, cache = snapshot_step
    manager.prepare_resources(batch)
    if step_ran:
        request.context_current_position += request.context_chunk_size
    manager.update_context_resources(batch)
    expected = [
        call.acquire_ssm_snapshot_slot(),
        call.release_ssm_snapshot_slot(),
    ]
    if step_ran:
        expected.extend([call.resize(None, 300), call.stop_committing()])
    assert cache.method_calls == expected

    # Only a completed step establishes that the model ignored the snapshot plan.
    manager.prepare_expect_snapshot_points(batch.context_requests)
    assert request.py_midchunk_snapshot_alignment == (None if step_ran else 64)


def test_exhausted_pool_skips_snapshot_and_preserves_next_step(
    snapshot_step: _SnapshotStep,
) -> None:
    manager, request, batch, cache = snapshot_step
    cache.acquire_ssm_snapshot_slot.side_effect = lambda: None
    manager.prepare_resources(batch)
    assert manager.get_kda_midchunk_snapshots([7]) == []

    request.context_current_position += request.context_chunk_size
    manager.update_context_resources(batch)
    assert cache.method_calls == [
        call.acquire_ssm_snapshot_slot(),
        call.resize(None, 300),
        call.stop_committing(),
    ]
    manager.prepare_expect_snapshot_points(batch.context_requests)
    assert request.py_midchunk_snapshot_alignment == 64


def test_freeing_request_releases_pending_snapshot(snapshot_step: _SnapshotStep) -> None:
    manager, request, batch, cache = snapshot_step
    manager.prepare_resources(batch)
    assert manager.get_kda_midchunk_snapshots([7]) == [(0, 40, 128)]
    manager.free_resources(request)

    assert request.py_request_id not in manager.kv_cache_map
    assert cache.pending_ssm_snapshot_slot is None
    assert cache.method_calls == [
        call.acquire_ssm_snapshot_slot(),
        call.release_ssm_snapshot_slot(),
    ]
    assert manager.get_kda_midchunk_snapshots([7]) == []


def test_generation_init_preserves_inflight_context_snapshot(snapshot_step: _SnapshotStep) -> None:
    manager, request, batch, cache = snapshot_step
    manager.prepare_resources(batch)
    assert manager.get_kda_midchunk_snapshots([7]) == [(0, 40, 128)]

    # A transfer can be admitted after the context forward and before its update.
    incoming = _request(8)
    incoming.state = LlmRequestState.DISAGG_GENERATION_INIT
    incoming_cache = _cache()
    manager.kv_cache_map[8] = incoming_cache
    transfer = ScheduledRequests()
    transfer.context_requests_last_chunk = [incoming]
    manager.prepare_expect_snapshot_points(transfer.context_requests)
    assert incoming.expect_snapshot_points == [256]
    manager.prepare_resources(transfer)
    incoming_cache.acquire_ssm_snapshot_slot.assert_not_called()

    request.context_current_position += request.context_chunk_size
    manager.update_context_resources(batch)
    cache.commit.assert_called_once_with(_TOKENS[128:256], ssm_from_pending=True)


def test_reprepare_replaces_pending_page_at_deepest_aligned_point(
    snapshot_step: _SnapshotStep,
) -> None:
    manager, request, batch, cache = snapshot_step
    request.expect_snapshot_points = [192]
    manager.prepare_resources(batch)
    assert manager.get_kda_midchunk_snapshots([7]) == [(0, 40, 64)]

    # More points arrived before the retry. Only 192 and 256 are aligned.
    request.expect_snapshot_points = [192, 256, 280]
    manager.prepare_resources(batch)
    assert cache.method_calls == [
        call.acquire_ssm_snapshot_slot(),
        call.release_ssm_snapshot_slot(),
        call.acquire_ssm_snapshot_slot(),
    ]
    assert manager.get_kda_midchunk_snapshots([7]) == [(0, 40, 128)]


@pytest.mark.parametrize("reason", ["lost_page", "already_committed"])
def test_obsolete_snapshot_is_released_without_committing(
    snapshot_step: _SnapshotStep, reason: str
) -> None:
    manager, request, batch, cache = snapshot_step
    manager.prepare_resources(batch)
    assert manager.get_kda_midchunk_snapshots([7]) == [(0, 40, 128)]
    if reason == "lost_page":
        cache.pending_ssm_snapshot_slot = None
    else:
        cache.num_committed_tokens = cache.history_length = 256

    request.context_current_position += request.context_chunk_size
    manager.update_context_resources(batch)
    cache.commit.assert_not_called()
    cache.release_ssm_snapshot_slot.assert_called_once_with()
    assert cache.pending_ssm_snapshot_slot is None


def test_rank_without_kda_layers_commits_prefix_without_a_page(
    snapshot_step: _SnapshotStep,
) -> None:
    manager, request, batch, cache = snapshot_step
    manager.local_num_mamba_layers = 0
    manager.prepare_resources(batch)
    cache.acquire_ssm_snapshot_slot.assert_not_called()
    assert manager.get_kda_midchunk_snapshots([7]) == []

    request.context_current_position += request.context_chunk_size
    manager.update_context_resources(batch)
    cache.commit.assert_called_once_with(_TOKENS[128:256], ssm_from_pending=False)


@pytest.mark.parametrize("enable_block_reuse,is_draft", [(False, False), (True, True)])
def test_snapshot_requires_target_with_block_reuse(
    enable_block_reuse: bool, is_draft: bool
) -> None:
    cache = _cache()
    manager = _SnapshotManager(cache, enable_block_reuse=enable_block_reuse, is_draft=is_draft)
    request = _request(7)
    batch = ScheduledRequests()
    batch.append_context_request(request)
    manager.prepare_expect_snapshot_points(batch.context_requests)
    assert request.py_midchunk_snapshot_alignment is None
    manager.prepare_resources(batch)
    cache.acquire_ssm_snapshot_slot.assert_not_called()
