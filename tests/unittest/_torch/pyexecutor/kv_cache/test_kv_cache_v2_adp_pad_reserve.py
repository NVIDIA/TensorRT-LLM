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
"""The attention-DP pad dummy's parked KV cache (RuntimeHooks.adp_pad_reserve), without a GPU.

The KV cache and the IndexMapper are stand-ins; the manager's own page-index binding
(``_set_page_index_bufs`` / ``_detach_index_slot``) writes real host rows, so these tests check
which rows a parked, taken or closed cache can write. ``test_kv_cache_v2_adp_pad_reserve_gpu.py``
runs the same cycle on real pools.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor._util import _arm_adp_pad_reserve
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.pad_dummy_reserve import (
    PAD_RESERVE_TAG,
    PadDummyReserve,
    PadDummyState,
)
from tensorrt_llm._torch.pyexecutor.llm_request import ATTENTION_DP_DUMMY_REQUEST_ID
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 32
NUM_SLOTS = 4
MAX_BLOCKS = 4
DUMMY = ATTENTION_DP_DUMMY_REQUEST_ID


class _Cache:
    """A KV cache stand-in: a page per block, written into its bound host rows like the native cache."""

    _next_page = 0

    def __init__(self, capacity: int, history_length: int) -> None:
        self.capacity = capacity
        self.history_length = history_length
        self.beam_width = 1
        self.enable_swa_scratch_reuse = False
        self.is_active = True
        self.num_committed_tokens = 0
        self.batch_row = None
        self.closed = False
        self.pages: list[int] = []
        self.bufs: dict = {}
        self._grow()

    @property
    def num_blocks(self) -> int:
        return -(-self.capacity // TOKENS_PER_BLOCK)

    def _grow(self) -> None:
        while len(self.pages) < self.num_blocks:
            self.pages.append(_Cache._next_page)
            _Cache._next_page += 1
        del self.pages[self.num_blocks :]
        self._write()

    def _write(self) -> None:
        for buf in self.bufs.values():
            if buf is not None:
                for i in range(len(buf)):
                    buf[i] = self.pages[i] if i < len(self.pages) else BAD_PAGE_INDEX

    def set_base_page_index_buf(self, beam, pool, buf) -> None:
        self.bufs[(int(beam), pool)] = buf
        self._write()

    def resize(self, capacity: int) -> bool:
        self.capacity = capacity
        self._grow()
        return True

    def discard_pending_stats(self) -> None:
        pass

    def close(self) -> None:
        assert not self.closed
        self.closed = True


class _IndexMapper:
    def __init__(self) -> None:
        self.slots: dict[int, int] = {}

    def num_free_slots(self) -> int:
        return NUM_SLOTS - len(self.slots)

    def add_new_sequence(self, request_id: int) -> None:
        assert request_id not in self.slots
        self.slots[request_id] = min(set(range(NUM_SLOTS)) - set(self.slots.values()))

    def remove_sequence(self, request_id: int) -> None:
        del self.slots[request_id]

    def get_index(self, request_id: int) -> int:
        return self.slots[request_id]


class _Impl:
    def __init__(self) -> None:
        self.excluded: set[int] = set()

    def mark_stats_excluded(self, request_id: int) -> None:
        self.excluded.add(request_id)

    def clear_stats_excluded(self, request_id: int) -> None:
        self.excluded.discard(request_id)


class _Manager:
    """The manager state the reserve reads and writes, with KVCacheManagerV2's own row binding."""

    _set_page_index_bufs = KVCacheManagerV2._set_page_index_bufs
    _detach_index_slot = KVCacheManagerV2._detach_index_slot

    def __init__(self) -> None:
        self.kv_cache_map: dict[int, _Cache] = {}
        self.index_mapper = _IndexMapper()
        self.impl = _Impl()
        self.tokens_per_block = TOKENS_PER_BLOCK
        self._sharing = None
        self._early_freed_index_requests: set[int] = set()
        self.is_estimating_kv_cache = False
        self.num_locality_domains = 1
        self._has_cp_helix = False
        self._mixed_precision_low_prefix_len: dict[int, int] = {}
        self.num_pools = 1
        self.max_beam_width = 1
        self.max_blocks_per_seq = MAX_BLOCKS
        self.host_kv_cache_block_offsets = torch.full(
            (1, NUM_SLOTS, 2, MAX_BLOCKS), BAD_PAGE_INDEX, dtype=torch.int32
        )
        self.shrunk: list[int] = []

    def _after_shrink(self, request_id: int, kv_cache: _Cache) -> None:
        self.shrunk.append(request_id)

    def create(self, request_id: int, capacity: int, history_length: int) -> _Cache:
        """What _create_kv_cache, resume and the dummy resizes leave behind."""
        cache = _Cache(capacity, history_length)
        self.kv_cache_map[request_id] = cache
        self.index_mapper.add_new_sequence(request_id)
        self._set_page_index_bufs(request_id, cache)
        if request_id == DUMMY:
            self.impl.mark_stats_excluded(request_id)
        return cache

    def row(self, request_id: int) -> list[int]:
        index = self.index_mapper.get_index(request_id)
        return self.host_kv_cache_block_offsets[0, index, 0].tolist()

    def row_of_slot(self, slot: int) -> list[int]:
        return self.host_kv_cache_block_offsets[0, slot, 0].tolist()


def _shape(manager: _Manager, **kwargs) -> tuple:
    args = dict(
        request_ids=[DUMMY],
        token_nums=None,
        is_gen=True,
        materialize_history=False,
        max_num_draft_tokens=3,
        kv_draft=3,
        beam_width=1,
        encoder_output_lens=None,
        draft_kv_cache_manager=None,
        locality_domain_ids=None,
    )
    args.update(kwargs)
    request_ids = args.pop("request_ids")
    token_nums = args.pop("token_nums")
    return PadDummyReserve.shape_of(manager, request_ids, token_nums, **args)


def _pad(manager: _Manager, reserve: PadDummyReserve, shape: tuple) -> SimpleNamespace:
    """add_dummy_requests for the pad dummy: take the parked cache, else allocate a fresh one; then tag."""
    request = SimpleNamespace(py_request_id=DUMMY, is_attention_dp_dummy=False)
    state = reserve.take(manager, shape)
    if state is None:
        manager.create(DUMMY, capacity=8, history_length=3)
    reserve.tag(manager, request, shape, state)
    request.is_attention_dp_dummy = True
    return request


def _free(manager: _Manager, reserve: PadDummyReserve, request) -> bool:
    """free_resources: park, else close and release the slot as _remove_kv_cache does."""
    if reserve.park(manager, request):
        return True
    cache = manager.kv_cache_map.pop(request.py_request_id)
    cache.close()
    manager.impl.clear_stats_excluded(request.py_request_id)
    manager.index_mapper.remove_sequence(request.py_request_id)
    return False


def test_shape_of_serves_only_the_single_pad_dummy() -> None:
    manager = _Manager()
    assert _shape(manager) == (True, 4, False, 3, 3, 1)
    assert _shape(manager, request_ids=[7]) is None
    assert _shape(manager, request_ids=[DUMMY, 7]) is None
    assert _shape(manager, encoder_output_lens=[4]) is None
    assert _shape(manager, draft_kv_cache_manager=object()) is None
    assert _shape(manager, locality_domain_ids=[0]) is None
    manager.num_locality_domains = 2
    assert _shape(manager) is None
    manager.num_locality_domains = 1
    manager.is_estimating_kv_cache = True
    assert _shape(manager) is None


def test_context_dummy_shape_ignores_the_draft_lengths() -> None:
    manager = _Manager()
    # The two padding paths ask for a context dummy with and without draft tokens: one cache serves both.
    with_draft = _shape(manager, token_nums=[1], is_gen=False, max_num_draft_tokens=3, kv_draft=3)
    without = _shape(manager, token_nums=[1], is_gen=False, max_num_draft_tokens=0, kv_draft=0)
    assert with_draft == without == (False, 1, False, 0, 0, 1)


def test_helix_raises_only_generation_dummies_to_two_tokens() -> None:
    manager = _Manager()
    manager._has_cp_helix = True
    assert _shape(manager, token_nums=[1], max_num_draft_tokens=0, kv_draft=0)[1] == 2
    assert _shape(manager, token_nums=[1], is_gen=False)[1] == 1


def test_park_and_take_rebind_the_cache_like_a_new_one() -> None:
    manager = _Manager()
    reserve = PadDummyReserve()
    shape = _shape(manager)
    first = _pad(manager, reserve, shape)
    cache = manager.kv_cache_map[DUMMY]
    pages = list(cache.pages)
    first_slot = manager.index_mapper.get_index(DUMMY)
    assert manager.row(DUMMY)[: len(pages)] == pages

    assert _free(manager, reserve, first)
    # Parked: out of the map, no slot, no bound row, still open and excluded from the stats.
    assert DUMMY not in manager.kv_cache_map
    assert DUMMY not in manager.index_mapper.slots
    assert all(buf is None for buf in cache.bufs.values())
    assert not cache.closed
    assert DUMMY in manager.impl.excluded
    assert getattr(first, PAD_RESERVE_TAG) is None

    # Another request takes the freed slot; the parked cache cannot write that row.
    other = manager.create(5, capacity=64, history_length=40)
    assert manager.index_mapper.get_index(5) == first_slot
    other_row = manager.row(5)
    cache.resize(cache.capacity)  # the native cache rewrites its bound rows; none is bound
    assert manager.row(5) == other_row
    assert set(other.pages).isdisjoint(pages)

    second = _pad(manager, reserve, shape)
    assert manager.kv_cache_map[DUMMY] is cache
    assert cache.pages == pages
    assert manager.index_mapper.get_index(DUMMY) != first_slot
    assert manager.row(DUMMY)[: len(pages)] == pages
    assert manager.row(DUMMY)[len(pages) :] == [BAD_PAGE_INDEX] * (MAX_BLOCKS - len(pages))
    assert manager.row(5) == other_row
    assert getattr(second, PAD_RESERVE_TAG)[2] is cache
    assert reserve.stats["parked"] == 1 and reserve.stats["taken"] == 1


def test_scheduler_growth_is_undone_before_parking() -> None:
    manager = _Manager()
    reserve = PadDummyReserve()
    shape = _shape(manager)
    request = _pad(manager, reserve, shape)
    cache = manager.kv_cache_map[DUMMY]
    fresh = PadDummyState.of(cache)
    cache.resize(fresh.capacity + 2 * TOKENS_PER_BLOCK)
    assert cache.num_blocks > fresh.num_blocks

    assert _free(manager, reserve, request)
    assert PadDummyState.of(cache) == fresh
    assert manager.shrunk == [DUMMY]


@pytest.mark.parametrize(
    "dirty",
    [
        "suspended",
        "seated",
        "history",
        "committed",
        "beam",
        "sharing",
        "early_freed",
        "estimating",
        "unmarked_after_first_park",
    ],
)
def test_a_cache_not_in_its_fresh_state_is_closed(dirty: str) -> None:
    manager = _Manager()
    reserve = PadDummyReserve()
    shape = _shape(manager)
    if dirty == "unmarked_after_first_park":
        assert _free(manager, reserve, _pad(manager, reserve, shape))
        reserve.parked.clear()
    request = _pad(manager, reserve, shape)
    cache = manager.kv_cache_map[DUMMY]
    if dirty == "suspended":
        cache.is_active = False
    elif dirty == "seated":
        cache.batch_row = 0
    elif dirty == "history":
        cache.history_length += 1
    elif dirty == "committed":
        cache.num_committed_tokens = 4
    elif dirty == "beam":
        cache.beam_width = 2
    elif dirty == "sharing":
        manager._sharing = object()
    elif dirty == "early_freed":
        manager._early_freed_index_requests.add(DUMMY)
    elif dirty == "estimating":
        manager.is_estimating_kv_cache = True
    elif dirty == "unmarked_after_first_park":
        request.is_attention_dp_dummy = False

    assert not reserve.park(manager, request)
    assert manager.kv_cache_map[DUMMY] is cache
    assert not reserve.parked


def test_a_warmup_dummy_is_closed_without_counting() -> None:
    manager = _Manager()
    reserve = PadDummyReserve()
    request = _pad(manager, reserve, _shape(manager))
    request.is_attention_dp_dummy = False
    assert not _free(manager, reserve, request)
    assert not reserve.stats


def test_a_long_fresh_history_is_never_tagged() -> None:
    manager = _Manager()
    reserve = PadDummyReserve()
    request = SimpleNamespace(py_request_id=DUMMY, is_attention_dp_dummy=True)
    manager.create(DUMMY, capacity=3 * TOKENS_PER_BLOCK, history_length=TOKENS_PER_BLOCK)
    reserve.tag(manager, request, _shape(manager))
    assert getattr(request, PAD_RESERVE_TAG, None) is None
    assert reserve.stats["long_history"] == 1


def test_a_parked_dummys_tag_is_spent() -> None:
    manager = _Manager()
    reserve = PadDummyReserve()
    shape = _shape(manager)
    earlier = _pad(manager, reserve, shape)
    assert _free(manager, reserve, earlier)
    live = _pad(manager, reserve, shape)
    # The earlier request object holds no claim on the cache the live dummy took back.
    assert not reserve.park(manager, earlier)
    assert manager.kv_cache_map[DUMMY] is reserve_cache_of(live)


def reserve_cache_of(request) -> _Cache:
    return getattr(request, PAD_RESERVE_TAG)[2]


def test_a_stale_request_cannot_park_a_later_dummys_cache() -> None:
    manager = _Manager()
    reserve = PadDummyReserve()
    shape = _shape(manager)
    stale = _pad(manager, reserve, shape)
    # Closed as before (suspended by the scheduler), so its tag stays on the request.
    manager.kv_cache_map[DUMMY].is_active = False
    assert not _free(manager, reserve, stale)
    live = _pad(manager, reserve, shape)
    assert not reserve.park(manager, stale)
    assert reserve.stats["closed_not_owner"] == 1
    assert manager.kv_cache_map[DUMMY] is reserve_cache_of(live)
    assert _free(manager, reserve, live)


def test_one_cache_per_shape_and_at_most_two_shapes() -> None:
    manager = _Manager()
    reserve = PadDummyReserve()
    shapes = [_shape(manager, token_nums=[n]) for n in (1, 2, 3)]
    parked = []
    for shape in shapes:
        request = _pad(manager, reserve, shape)
        parked.append(_free(manager, reserve, request))
    assert parked == [True, True, False]
    assert reserve.stats["closed_slot_held"] == 1
    assert len(reserve.parked) == PadDummyReserve.MAX_SHAPES


def test_take_needs_a_free_slot_and_no_live_dummy() -> None:
    manager = _Manager()
    reserve = PadDummyReserve()
    shape = _shape(manager)
    assert _free(manager, reserve, _pad(manager, reserve, shape))
    manager.create(DUMMY, capacity=8, history_length=3)
    assert reserve.take(manager, shape) is None
    manager.kv_cache_map.pop(DUMMY)
    manager.index_mapper.remove_sequence(DUMMY)
    for request_id in range(1, NUM_SLOTS + 1):
        manager.create(request_id, capacity=8, history_length=0)
    assert reserve.take(manager, shape) is None
    assert reserve.stats["no_index_slot"] == 1
    assert shape in reserve.parked


def test_release_closes_every_parked_cache() -> None:
    manager = _Manager()
    reserve = PadDummyReserve()
    shapes = [_shape(manager), _shape(manager, token_nums=[1], is_gen=False)]
    caches = []
    for shape in shapes:
        _free(manager, reserve, _pad(manager, reserve, shape))
        caches.append(reserve.parked[shape][0])
    reserve.release(manager)
    assert all(cache.closed for cache in caches)
    assert not reserve.parked
    assert DUMMY not in manager.impl.excluded
    assert reserve.stats["released"] == 2


def test_release_keeps_a_live_dummy_excluded() -> None:
    manager = _Manager()
    reserve = PadDummyReserve()
    shape = _shape(manager)
    _free(manager, reserve, _pad(manager, reserve, shape))
    manager.create(DUMMY, capacity=4, history_length=0)
    reserve.release(manager)
    assert DUMMY in manager.impl.excluded


def test_runtime_hook_is_off_by_default() -> None:
    assert RuntimeHooks().adp_pad_reserve is False


def _bare_manager(**attributes) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    defaults = dict(is_draft=False, kv_cache_type=CacheType.SELF)
    defaults.update(attributes)
    for name, value in defaults.items():
        setattr(manager, name, value)
    return manager


def test_arming_follows_the_model_hook() -> None:
    off = _bare_manager()
    _arm_adp_pad_reserve(off, SimpleNamespace())
    assert not off.adp_pad_reserve_enabled

    on = _bare_manager()
    _arm_adp_pad_reserve(on, SimpleNamespace(runtime_hooks=RuntimeHooks(adp_pad_reserve=True)))
    assert on.adp_pad_reserve_enabled

    for manager in (_bare_manager(is_draft=True), _bare_manager(kv_cache_type=CacheType.CROSS)):
        assert not manager.enable_adp_pad_reserve()
        assert not manager.adp_pad_reserve_enabled


class _PerCacheState(KVCacheManagerV2):
    """A subclass that registers each new cache, which a taken cache would skip."""

    def _create_kv_cache(self, *args, **kwargs):
        return super()._create_kv_cache(*args, **kwargs)


def test_a_subclass_with_per_cache_state_is_not_armed() -> None:
    manager = object.__new__(_PerCacheState)
    manager.is_draft = False
    manager.kv_cache_type = CacheType.SELF
    assert not manager.enable_adp_pad_reserve()
    assert not manager.adp_pad_reserve_enabled


def _executor(manager, **kwargs) -> SimpleNamespace:
    defaults = dict(
        kv_cache_manager=manager,
        is_warmup=False,
        enable_joint_kv_cache_reuse=False,
        max_total_draft_tokens=3,
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def _prime_manager(*, context_only: bool = False) -> Mock:
    manager = Mock(
        adp_pad_reserve_enabled=True, kv_cache_map={}, is_context_only_cache=context_only
    )
    manager.add_dummy_requests.side_effect = lambda **kwargs: [
        SimpleNamespace(py_request_id=DUMMY, is_attention_dp_dummy=False)
    ]
    return manager


def test_prime_parks_the_generation_dummy_once() -> None:
    manager = _prime_manager()
    executor = _executor(manager)
    PyExecutor._prime_adp_pad_reserve(executor)
    PyExecutor._prime_adp_pad_reserve(executor)
    manager.add_dummy_requests.assert_called_once_with(
        request_ids=[DUMMY], token_nums=None, is_gen=True, max_num_draft_tokens=3
    )
    (freed,), _ = manager.free_resources.call_args
    assert freed.is_attention_dp_dummy


def test_prime_parks_a_context_dummy_on_a_context_only_cache() -> None:
    manager = _prime_manager(context_only=True)
    PyExecutor._prime_adp_pad_reserve(_executor(manager))
    manager.add_dummy_requests.assert_called_once_with(
        request_ids=[DUMMY], token_nums=[1], is_gen=False, max_num_draft_tokens=0
    )


@pytest.mark.parametrize("case", ["off", "warmup", "live_dummy", "joint_reuse", "no_room"])
def test_prime_skips(case: str) -> None:
    manager = _prime_manager()
    executor = _executor(manager)
    if case == "off":
        manager.adp_pad_reserve_enabled = False
    elif case == "warmup":
        executor.is_warmup = True
    elif case == "live_dummy":
        manager.kv_cache_map[DUMMY] = object()
    elif case == "joint_reuse":
        executor.enable_joint_kv_cache_reuse = True
    elif case == "no_room":
        manager.add_dummy_requests.side_effect = lambda **kwargs: None
    PyExecutor._prime_adp_pad_reserve(executor)
    manager.free_resources.assert_not_called()
    if case in ("off", "warmup"):
        manager.add_dummy_requests.assert_not_called()
        assert not getattr(executor, "_adp_pad_reserve_primed", False)
