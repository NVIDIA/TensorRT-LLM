# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the shared KDA snapshot lifecycle with an in-memory request and a mock page."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from tensorrt_llm._torch.modules.kimi_kda.midchunk_snapshots import KDAMidchunkSnapshotMixin
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import BlockReusePolicy
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
    MambaHybridCacheManagerV2,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import _get_forced_context_chunk_size

pytestmark = pytest.mark.cpu_only


class _CacheManagerStub(MambaHybridCacheManagerV2):
    local_num_mamba_layers = 1
    enable_block_reuse = True
    is_draft = False
    block_reuse_policy = BlockReusePolicy.PER_REQUEST
    tokens_per_block = 64
    num_extra_kv_tokens = 0
    _shared_draft_block_width = 0
    conversation_manager = None

    def __init__(self, cache):
        self.kv_cache_map = {7: cache}
        self._waiter_snapshot_points = None
        self._inflight_prefix_points_requested_total = 0

    def prepare_expect_snapshot_points(self, requests):
        pass

    def prepare_resources(self, scheduled_batch):
        for request in scheduled_batch.context_requests:
            self.kv_cache_map[request.py_request_id].capacity = (
                request.context_current_position + request.context_chunk_size
            )

    def free_resources(self, request, pin_on_release=False):
        del self.kv_cache_map[request.py_request_id]

    def _reuse_token_source(self, request):
        return request.tokens

    def _augment_tokens_for_block_reuse(self, tokens, request, start, end):
        return tokens[start:end]

    def _count_snapshot_commit(self, request, point):
        pass


class _SnapshotManager(KDAMidchunkSnapshotMixin, _CacheManagerStub):
    def _get_kda_midchunk_snapshot_alignment(self):
        return 64


class _ContextRequest(SimpleNamespace):
    @property
    def context_remaining_length(self):
        return self.prompt_len - self.context_current_position


@pytest.fixture
def snapshot_step():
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
    )
    cache.acquire_ssm_snapshot_slot.return_value = 40
    cache.pending_ssm_snapshot_slot = 40

    def resize(capacity, history_length):
        assert cache.history_length <= history_length <= cache.capacity
        cache.history_length = history_length
        return True

    def commit(tokens, ssm_from_pending=False):
        cache.num_committed_tokens += len(tokens)
        if ssm_from_pending:
            cache.pending_ssm_snapshot_slot = None

    cache.resize.side_effect = resize
    cache.commit.side_effect = commit
    manager = _SnapshotManager(cache)
    request = _ContextRequest(
        py_request_id=7,
        is_dummy_request=False,
        context_current_position=128,
        context_chunk_size=172,
        prompt_len=300,
        expect_snapshot_points=[256],
        tokens=list(range(1000, 1300)),
    )
    batch = SimpleNamespace(context_requests=[request])
    manager.prepare_expect_snapshot_points(batch.context_requests)
    return manager, request, batch, cache


def test_fetched_snapshot_commits_only_tokens_through_the_point(snapshot_step):
    manager, request, batch, cache = snapshot_step
    manager.prepare_resources(batch)
    assert manager.get_kda_midchunk_snapshots([3, 7]) == [(1, 40, 128)]

    request.context_current_position += request.context_chunk_size
    manager.update_context_resources(batch)

    assert cache.method_calls == [
        call.acquire_ssm_snapshot_slot(),
        call.resize(None, 256),
        call.commit(request.tokens[128:256], ssm_from_pending=True),
        call.resize(None, 300),
        call.stop_committing(),
    ]
    assert manager.get_kda_midchunk_snapshots([7]) == []


@pytest.mark.parametrize("late_waiter", [False, True], ids=["scheduled", "late_waiter"])
def test_midchunk_snapshot_precedes_boundary_commit(snapshot_step, late_waiter):
    manager, request, batch, cache = snapshot_step
    if late_waiter:
        assert request.py_midchunk_pass_point is None
        assert manager.request_prefix_snapshot(request, 192)
    else:
        request.expect_snapshot_points = [192, 256]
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
        call.commit(request.tokens[128:192], ssm_from_pending=True),
        call.resize(None, 256),
        call.commit(request.tokens[192:256]),
    ]
    assert cache.num_committed_tokens == cache.history_length == 256


@pytest.mark.parametrize("step_ran", [False, True], ids=["interrupted", "completed"])
def test_unfetched_snapshot_releases_page(snapshot_step, step_ran):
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


def test_exhausted_pool_skips_snapshot_and_preserves_next_step(snapshot_step):
    manager, request, batch, cache = snapshot_step
    cache.acquire_ssm_snapshot_slot.return_value = None
    cache.pending_ssm_snapshot_slot = None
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


def test_freeing_request_releases_pending_snapshot(snapshot_step):
    manager, request, batch, cache = snapshot_step
    manager.prepare_resources(batch)
    assert manager.get_kda_midchunk_snapshots([7]) == [(0, 40, 128)]
    manager.free_resources(request)

    assert cache.method_calls == [
        call.acquire_ssm_snapshot_slot(),
        call.release_ssm_snapshot_slot(),
    ]
    assert manager.get_kda_midchunk_snapshots([7]) == []
