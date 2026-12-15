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
"""The attention-DP pad dummy's parked KV cache (RuntimeHooks.adp_pad_reserve) on real KV pools.

One attention-DP rank's pad / park / take cycle against a real ``KVCacheManagerV2``: the taken
cache must be what a fresh pad dummy gets (capacity, history, blocks, host page-index row, stats
exclusion), a parked cache must never write a row or hold a page another request owns, and closing
the reserve must give back every page. The last test replays the overlap loop with the V2
scheduler and an unpaired draft pool, including a fleet-wide veto and the deferred previous batch.
"""

import gc
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import (
    ATTENTION_DP_DUMMY_REQUEST_ID,
    LlmRequest,
    LlmRequestState,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    DFlashDecodingConfig,
    KvCacheConfig,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX, GPU_LEVEL

DataType = tensorrt_llm.bindings.DataType
CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="allocates real KV cache pools"
)

DRAFT_LEN = 5
DUMMY = ATTENTION_DP_DUMMY_REQUEST_ID
REAL = 1000


def _manager(*, is_draft: bool = False, reserve: bool = False) -> KVCacheManagerV2:
    manager = KVCacheManagerV2(
        KvCacheConfig(enable_block_reuse=False, max_gpu_total_bytes=4 << 20),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=4096,
        max_batch_size=4,
        max_num_tokens=128,
        mapping=Mapping(),
        dtype=DataType.HALF,
        spec_config=DFlashDecodingConfig(max_draft_len=DRAFT_LEN, speculative_model="draft"),
        is_draft=is_draft,
        is_disagg=True,
    )
    if reserve:
        assert manager.enable_adp_pad_reserve()
    return manager


@pytest.fixture
def managers() -> Iterator[list[KVCacheManagerV2]]:
    """Created by the test (``_manager``), shut down here even when it fails."""
    torch.cuda.init()
    created: list[KVCacheManagerV2] = []
    yield created
    for manager in reversed(created):
        manager.shutdown()
    gc.collect()
    torch.cuda.empty_cache()


def _available(manager: KVCacheManagerV2) -> list[int]:
    return [int(stats.available) for stats in manager.get_storage_statistics(GPU_LEVEL)]


def _pad(manager: KVCacheManagerV2) -> LlmRequest:
    """The generation pad dummy, as PyExecutor._pad_empty_attention_dp_batch allocates and marks it."""
    requests = manager.add_dummy_requests([DUMMY], is_gen=True, max_num_draft_tokens=DRAFT_LEN)
    assert requests is not None
    requests[0].is_attention_dp_dummy = True
    return requests[0]


def _real(manager: KVCacheManagerV2, request_id: int = REAL, tokens: int = 100) -> LlmRequest:
    """A generation request that is not a pad dummy, holding pages and an IndexMapper slot."""
    requests = manager.add_dummy_requests(
        [request_id], token_nums=[tokens], is_gen=True, max_num_draft_tokens=DRAFT_LEN
    )
    assert requests is not None
    return requests[0]


def _state(manager: KVCacheManagerV2, request_id: int) -> tuple:
    cache = manager.kv_cache_map[request_id]
    return (
        int(cache.capacity),
        int(cache.history_length),
        int(cache.num_blocks),
        int(cache.beam_width),
        int(cache.num_committed_tokens),
        bool(cache.is_active),
        bool(cache.enable_swa_scratch_reuse),
    )


def _pages(manager: KVCacheManagerV2, cache) -> set[tuple[int, int]]:
    """(layer group, page) of every page the cache holds."""
    return {
        (group, int(page))
        for group in range(manager.num_pools)
        for page in cache.get_aggregated_page_indices(group, valid_only=False)
        if int(page) != BAD_PAGE_INDEX
    }


def _row(manager: KVCacheManagerV2, request_id: int) -> torch.Tensor:
    """The host page-index rows of the request's IndexMapper slot, every pool."""
    index = manager.index_mapper.get_index(request_id) * manager.max_beam_width
    return manager.host_kv_cache_block_offsets[:, index, 0].clone()


def _valid(row: torch.Tensor) -> int:
    return int((row != BAD_PAGE_INDEX).sum())


def test_reused_dummy_matches_a_fresh_dummy(managers: list[KVCacheManagerV2]) -> None:
    target = _manager(reserve=True)
    reference = _manager()
    managers += [target, reference]
    baseline = _available(target)
    free_slots = target.index_mapper.num_free_slots()

    first_cache = first_row = None
    for iteration in range(4):
        dummy = _pad(target)
        fresh = _pad(reference)
        cache = target.kv_cache_map[DUMMY]
        assert _state(target, DUMMY) == _state(reference, DUMMY)
        row = _row(target, DUMMY)
        assert _valid(row) == _valid(_row(reference, DUMMY)) > 0
        assert target.impl.is_stats_excluded(DUMMY)
        if iteration == 0:
            first_cache, first_row = cache, row
        else:
            # The same cache, with the same pages, bound to the slot it was given now.
            assert cache is first_cache
            assert torch.equal(row, first_row)
            assert target._pad_reserve.stats["taken"] == iteration

        target.free_resources(dummy)
        reference.free_resources(fresh)
        assert DUMMY not in target.kv_cache_map
        assert target.index_mapper.num_free_slots() == free_slots
        assert target._pad_reserve.stats["parked"] == iteration + 1
        # Parked: its pages stay held, and it is still excluded from the stats.
        assert _available(target) != baseline
        assert target.impl.is_stats_excluded(DUMMY)

    target.release_pad_dummy_reserve()
    assert not target._pad_reserve.parked
    assert _available(target) == baseline
    assert not target.impl.is_stats_excluded(DUMMY)


def test_a_parked_dummy_never_touches_another_requests_row_or_pages(
    managers: list[KVCacheManagerV2],
) -> None:
    target = _manager(reserve=True)
    managers.append(target)
    baseline = _available(target)

    first = _pad(target)
    cache = target.kv_cache_map[DUMMY]
    dummy_pages = _pages(target, cache)
    target.free_resources(first)

    real = _real(target)
    real_row = _row(target, REAL)
    real_pages = _pages(target, target.kv_cache_map[REAL])
    # The real request may take the freed dummy slot; the parked cache keeps its own pages.
    assert real_pages.isdisjoint(dummy_pages)

    second = _pad(target)
    assert target.kv_cache_map[DUMMY] is cache
    assert target.index_mapper.get_index(DUMMY) != target.index_mapper.get_index(REAL)
    assert _pages(target, cache) == dummy_pages
    assert torch.equal(_row(target, REAL), real_row)

    # The scheduler's generation growth, then the free that shrinks and parks it again.
    fresh_capacity = int(cache.capacity)
    assert cache.resize(fresh_capacity + 2 * target.tokens_per_block)
    assert _pages(target, cache).isdisjoint(real_pages)
    target.free_resources(second)
    assert target._pad_reserve.stats["parked"] == 2
    assert int(cache.capacity) == fresh_capacity
    assert _pages(target, cache) == dummy_pages
    assert torch.equal(_row(target, REAL), real_row)
    assert _pages(target, target.kv_cache_map[REAL]) == real_pages

    target.free_resources(real)
    target.release_pad_dummy_reserve()
    assert _available(target) == baseline


@pytest.mark.parametrize("dirty", ["suspended", "history", "unmarked"])
def test_a_dirty_dummy_is_closed_as_before(managers: list[KVCacheManagerV2], dirty: str) -> None:
    target = _manager(reserve=True)
    managers.append(target)
    baseline = _available(target)
    # One parked cycle first, so the reserve is live.
    target.free_resources(_pad(target))
    target.release_pad_dummy_reserve()

    dummy = _pad(target)
    cache = target.kv_cache_map[DUMMY]
    if dirty == "suspended":
        target.suspend_request(dummy)
    elif dirty == "history":
        cache.history_length = int(cache.history_length) + 1
    else:
        dummy.is_attention_dp_dummy = False
    target.free_resources(dummy)

    assert not target._pad_reserve.parked
    assert DUMMY not in target.kv_cache_map
    assert _available(target) == baseline


def test_whole_pool_paths_close_the_parked_cache(managers: list[KVCacheManagerV2]) -> None:
    target = _manager(reserve=True)
    managers.append(target)
    baseline = _available(target)
    target.free_resources(_pad(target))
    assert target._pad_reserve.parked
    target.reset_reuse_state()
    assert not target._pad_reserve.parked
    assert _available(target) == baseline
    # Shutdown (the fixture's) with a parked cache: impl.shutdown() refuses open caches.
    target.free_resources(_pad(target))
    assert target._pad_reserve.parked


def test_off_by_default_closes_every_dummy(managers: list[KVCacheManagerV2]) -> None:
    target = _manager()
    managers.append(target)
    baseline = _available(target)
    first = _pad(target)
    cache = target.kv_cache_map[DUMMY]
    target.free_resources(first)
    assert not target.adp_pad_reserve_enabled
    assert _available(target) == baseline
    second = _pad(target)
    assert target.kv_cache_map[DUMMY] is not cache
    target.free_resources(second)
    assert _available(target) == baseline


def _executor(**kwargs: object) -> SimpleNamespace:
    """The attributes ``_finalize_adp_dummy_allocation`` and ``_revert_unexecuted_alloc`` read."""
    defaults = dict(
        _pending_adp_dummy_request=None,
        _is_kv_manager_v2=True,
        _kv_connector_moves_kv=False,
        enable_joint_kv_cache_reuse=False,
        active_requests=[],
        _num_skipped_forward_ctx_chunks=0,
        _num_reverted_ctx_tokens=0,
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def test_overlap_loop_reuses_the_parked_dummy(managers: list[KVCacheManagerV2]) -> None:
    """Replay the overlap loop on one attention-DP rank with real KV pools.

    Each idle iteration pads a dummy, schedules and prepares it, and terminates it after its
    forward; one iteration is vetoed fleet-wide and rolled back. The deferred previous batch,
    which still holds an earlier finished dummy under the same id, is processed after the next
    dummy took the parked cache. The taken cache must be unchanged by it.
    """
    target = _manager(reserve=True)
    draft = _manager(is_draft=True)
    managers += [target, draft]
    baseline = _available(target)
    resources = ResourceManager(
        {
            ResourceManagerType.KV_CACHE_MANAGER: target,
            ResourceManagerType.DRAFT_KV_CACHE_MANAGER: draft,
        }
    )
    scheduler = KVCacheV2Scheduler(
        max_batch_size=4,
        max_num_tokens=128,
        kv_cache_manager=target,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        draft_kv_cache_manager=draft,
    )
    executor = _executor(
        kv_cache_manager=target, draft_kv_cache_manager=draft, resource_manager=resources
    )

    def pad_and_schedule() -> tuple[LlmRequest, ScheduledRequests]:
        dummy = _pad(target)
        executor.active_requests.append(dummy)
        executor._pending_adp_dummy_request = dummy
        output = scheduler.schedule_request(executor.active_requests, set())
        assert output.generation_requests == [dummy]
        batch = ScheduledRequests()
        batch.generation_requests = list(output.generation_requests)
        return dummy, batch

    def run_and_terminate(dummy: LlmRequest, batch: ScheduledRequests) -> None:
        resources.prepare_resources(batch)
        PyExecutor._finalize_adp_dummy_allocation(executor, True)
        dummy.state = LlmRequestState.GENERATION_COMPLETE
        resources.free_resources(dummy)
        executor.active_requests.remove(dummy)

    dummy, batch_previous = pad_and_schedule()
    cache = target.kv_cache_map[DUMMY]
    fresh = _state(target, DUMMY)
    run_and_terminate(dummy, batch_previous)
    assert target._pad_reserve.stats["parked"] == 1

    for vetoed in (False, True, False, False):
        dummy, batch = pad_and_schedule()
        assert target.kv_cache_map[DUMMY] is cache
        if vetoed:
            PyExecutor._revert_unexecuted_alloc(executor, batch)
            PyExecutor._finalize_adp_dummy_allocation(executor, False)
            assert DUMMY not in target.kv_cache_map
            continue
        # The deferred previous batch: its finished dummy must not reach the live one's cache.
        before = (_state(target, DUMMY), _row(target, DUMMY))
        resources.update_resources(batch_previous, skip_kv_cache_manager=True)
        assert _state(target, DUMMY) == before[0]
        assert torch.equal(_row(target, DUMMY), before[1])
        run_and_terminate(dummy, batch)
        batch_previous = batch
        assert target._pad_reserve.parked
        assert target._pad_reserve.parked[next(iter(target._pad_reserve.parked))][0] is cache

    stats = target._pad_reserve.stats
    assert stats["taken"] == 4
    assert not any(key.startswith("closed_") for key in stats), dict(stats)
    resources.update_resources(batch_previous, skip_kv_cache_manager=True)
    assert DUMMY not in draft.kv_cache_map
    assert executor.active_requests == []
    last = _pad(target)
    assert target.kv_cache_map[DUMMY] is cache
    assert _state(target, DUMMY) == fresh
    target.free_resources(last)
    target.release_pad_dummy_reserve()
    assert _available(target) == baseline
