# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""The per-step generation path skips calls that cannot change anything, and only those.

These tests pin both sides of each skip in ``try_allocate_generation`` and
``update_resources`` on a manager built without ``__init__``.
"""

import functools
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    _kept_generation_capacity,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState

pytestmark = pytest.mark.cpu_only

CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType

TOKENS_PER_BLOCK = 32
REQUEST_ID = 7


class _FakeCache:
    def __init__(self, capacity: int, beam_width: int = 1):
        self.is_active = True
        self.capacity = capacity
        self.beam_width = beam_width
        self.resizes = []

    def resize(self, capacity=None, history_length=None):
        self.resizes.append((capacity, history_length))
        if capacity is not None:
            self.capacity = capacity
        return True


@pytest.fixture(autouse=True)
def _no_draft_token_relocation(monkeypatch):
    # The relocation moves accepted drafts' KV on device; these steps accept none.
    monkeypatch.setattr(
        kv_cache_manager_v2,
        "_update_kv_cache_draft_token_location",
        lambda *args, **kwargs: None,
    )


def _manager(cache: _FakeCache, draft_slots: int = 0) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager.kv_cache_map = {REQUEST_ID: cache}
    manager.kv_cache_type = CacheType.SELF
    manager.is_draft = False
    manager.kv_compression_manages_history = False
    manager.tokens_per_block = TOKENS_PER_BLOCK
    manager._has_cp_helix = False
    manager._kv_reserve_draft_tokens = 0
    manager._retained_generation_allocations = {}
    manager._allocated_draft_lens = {}
    manager._inflight_draft_lens = {}
    manager._kept_growth_slack = {}
    manager._generation_draft_slots = lambda req: draft_slots
    manager._ensure_generation_beam_width = Mock(return_value=True)
    manager._fill_fresh_kv_pages = Mock()
    manager._log_window_crossing = Mock()
    manager.try_commit_generation_blocks = lambda req: None
    manager._kept_generation_update = Mock(
        wraps=functools.partial(KVCacheManagerV2._kept_generation_update, manager)
    )
    return manager


def _request(beam_width: int = 1, accepted: int = 0, num_tokens: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        py_request_id=REQUEST_ID,
        py_beam_width=beam_width,
        is_dummy_request=False,
        py_rewind_len=0,
        py_num_accepted_draft_tokens=accepted,
        state=LlmRequestState.GENERATION_IN_PROGRESS,
        max_beam_num_tokens=num_tokens,
    )


def _update(manager: KVCacheManagerV2, req: SimpleNamespace) -> None:
    KVCacheManagerV2.update_resources(manager, SimpleNamespace(generation_requests=[req]))


def test_matching_beam_width_skips_the_full_check() -> None:
    manager = _manager(_FakeCache(capacity=40, beam_width=2))

    assert manager.try_allocate_generation(_request(beam_width=2))

    manager._ensure_generation_beam_width.assert_not_called()


def test_changed_beam_width_runs_the_full_check_and_honors_its_result() -> None:
    cache = _FakeCache(capacity=40, beam_width=1)
    manager = _manager(cache)
    manager._ensure_generation_beam_width.return_value = False
    req = _request(beam_width=2)

    assert not manager.try_allocate_generation(req)

    manager._ensure_generation_beam_width.assert_called_once_with(req, cache)
    assert cache.resizes == []
    assert manager._inflight_draft_lens == {}


@pytest.mark.parametrize("fill", [None, 0.0], ids=["fill-off", "fill-on"])
@pytest.mark.parametrize(
    "windowed",
    [None, {}, {0: 64}],
    ids=["windows-not-yet-known", "no-windowed-pool", "windowed-pool"],
)
def test_allocation_diagnostics_run_only_when_they_can_act(fill, windowed) -> None:
    cache = _FakeCache(capacity=40)
    manager = _manager(cache)
    manager._fresh_page_fill = fill
    manager._windowed_layer_group_sizes = windowed
    req = _request()

    assert manager.try_allocate_generation(req)

    assert cache.capacity == 41
    assert manager._fill_fresh_kv_pages.call_count == (fill is not None)
    if windowed == {}:
        manager._log_window_crossing.assert_not_called()
    else:
        manager._log_window_crossing.assert_called_once_with(req, cache, 40, 41, "generation")


def test_update_with_nothing_to_rewind_keeps_the_capacity() -> None:
    cache = _FakeCache(capacity=TOKENS_PER_BLOCK + 1)
    manager = _manager(cache)
    manager._keep_growth_block = True
    manager._inflight_draft_lens = {REQUEST_ID: [0]}

    _update(manager, _request(num_tokens=TOKENS_PER_BLOCK + 1))

    assert cache.resizes == [(TOKENS_PER_BLOCK + 1, TOKENS_PER_BLOCK)]
    manager._kept_generation_update.assert_not_called()
    assert manager._kept_growth_slack == {}


def test_update_with_nothing_to_rewind_gives_back_kept_slack() -> None:
    # A previous shrink kept 3 slots above its target; this step must return them.
    cache = _FakeCache(capacity=TOKENS_PER_BLOCK + 4)
    manager = _manager(cache)
    manager._keep_growth_block = True
    manager._kept_growth_slack = {REQUEST_ID: 3}
    manager._inflight_draft_lens = {REQUEST_ID: [0]}

    _update(manager, _request(num_tokens=TOKENS_PER_BLOCK + 1))

    manager._kept_generation_update.assert_called_once()
    assert cache.capacity == TOKENS_PER_BLOCK + 1
    assert manager._kept_growth_slack == {}


def test_update_with_a_rewind_keeps_the_growth_block() -> None:
    # Three draft slots were reserved and none accepted: the plain shrink would
    # free the last block that the next step's growth allocates again.
    capacity = TOKENS_PER_BLOCK + 2
    cache = _FakeCache(capacity=capacity)
    manager = _manager(cache)
    manager._keep_growth_block = True
    manager._allocated_draft_lens = {REQUEST_ID: 3}
    manager._inflight_draft_lens = {REQUEST_ID: [3]}

    _update(manager, _request(num_tokens=capacity - 3))

    expected = _kept_generation_capacity(capacity, 3, 1 + 3, TOKENS_PER_BLOCK)
    assert expected > capacity - 3
    assert cache.capacity == expected
    assert manager._kept_growth_slack == {REQUEST_ID: expected - (capacity - 3)}


def test_update_without_kept_growth_shrinks_plainly() -> None:
    capacity = TOKENS_PER_BLOCK + 2
    cache = _FakeCache(capacity=capacity)
    manager = _manager(cache)
    manager._inflight_draft_lens = {REQUEST_ID: [3]}

    _update(manager, _request(num_tokens=capacity - 3))

    assert cache.capacity == capacity - 3
    manager._kept_generation_update.assert_not_called()
