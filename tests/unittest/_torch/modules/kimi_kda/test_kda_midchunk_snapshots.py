# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the shared KDA snapshot lifecycle with an in-memory request and a mock page."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from tensorrt_llm._torch.modules.kimi_kda.midchunk_snapshots import KDAMidchunkSnapshotMixin

pytestmark = pytest.mark.cpu_only


class _CacheManagerStub:
    local_num_mamba_layers = 1

    def __init__(self, cache):
        self.kv_cache_map = {7: cache}

    def prepare_expect_snapshot_points(self, requests):
        pass

    def prepare_resources(self, scheduled_batch):
        pass

    def update_context_resources(self, scheduled_batch):
        pass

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


@pytest.fixture
def snapshot_step():
    cache = Mock(
        spec_set=[
            "is_active",
            "num_committed_tokens",
            "pending_ssm_snapshot_slot",
            "acquire_ssm_snapshot_slot",
            "release_ssm_snapshot_slot",
            "resize",
            "commit",
        ],
        is_active=True,
        num_committed_tokens=128,
    )
    cache.acquire_ssm_snapshot_slot.return_value = 40
    cache.pending_ssm_snapshot_slot = 40
    cache.resize.return_value = True
    manager = _SnapshotManager(cache)
    request = SimpleNamespace(
        py_request_id=7,
        is_dummy_request=False,
        context_current_position=128,
        context_chunk_size=172,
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
    ]
    assert manager.get_kda_midchunk_snapshots([7]) == []


@pytest.mark.parametrize("step_ran", [False, True], ids=["interrupted", "completed"])
def test_unfetched_snapshot_releases_page(snapshot_step, step_ran):
    manager, request, batch, cache = snapshot_step
    manager.prepare_resources(batch)
    if step_ran:
        request.context_current_position += request.context_chunk_size
    manager.update_context_resources(batch)
    assert cache.method_calls == [
        call.acquire_ssm_snapshot_slot(),
        call.release_ssm_snapshot_slot(),
    ]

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
    assert cache.method_calls == [call.acquire_ssm_snapshot_slot()]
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
