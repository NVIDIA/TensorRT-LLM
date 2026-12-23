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
"""Connector prefix reservation, allocation and legacy final-batch query tests."""

from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock

import pytest
from test_common.interface_checks import mock_target

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

pytestmark = pytest.mark.cpu_only

TOKENS_PER_BLOCK = 32
PROMPT_LEN = 256


class FakeKvCache:
    """The parts of ``_KVCache`` the connector path touches.

    ``resize`` reproduces the real invariants -- history never decreases,
    history never exceeds capacity -- and ``grow_ok`` models
    ``OutOfPagesError``, which the real ``resize`` reports by returning False
    after restoring the state it unlocked.
    """

    def __init__(self, committed=0, capacity=None, grow_ok=True):
        self.num_committed_tokens = committed
        self.capacity = committed if capacity is None else capacity
        self.history_length = committed
        self.enable_swa_scratch_reuse = True
        self.is_active = True
        self.grow_ok = grow_ok
        self.resize_calls = []
        self.connector_reuse_calls = []
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def record_connector_reuse(self, token_begin, token_end):
        self.connector_reuse_calls.append((token_begin, token_end))

    def discard_pending_stats(self) -> None:
        pass

    def resume(self, cuda_stream):
        self.is_active = True
        return True

    def suspend(self):
        self.is_active = False

    def resize(self, capacity, history_length=None):
        assert self.is_active, "resize on a suspended cache"
        self.resize_calls.append((capacity, history_length))
        growing = capacity is not None and capacity > self.capacity
        if growing and not self.grow_ok:
            return False
        if history_length is not None:
            if history_length < self.history_length:
                raise ValueError("History length cannot be decreased")
            if capacity is not None and capacity < history_length:
                raise ValueError("History length cannot be greater than capacity")
            self.history_length = history_length
        if capacity is not None:
            self.capacity = capacity
        return True


class FakeRequest:
    """``LlmRequest``'s context-chunk arithmetic, reproduced faithfully.

    The properties mirror ``llmRequest.h``: ``mContextChunkSize`` defaults to
    ``mPromptLen``, ``setContextChunkSize`` rejects a negative size and clamps
    to the remaining length, ``isFirstContextChunk`` is
    ``contextCurrentPosition == prepopulatedPromptLen``, and
    ``setPrepopulatedPromptLen`` floors a non-final chunk's end to a block
    boundary and then asserts it.
    """

    def __init__(self, request_id=0, prompt_len=PROMPT_LEN):
        self.py_request_id = request_id
        self.request_id = request_id
        self.prompt_len = prompt_len
        self.context_current_position = 0
        self.prepopulated_prompt_len = 0
        self.is_dummy = False
        self.is_generation_only_request = False
        self.is_context_only_request = False
        self.is_disagg_generation_init_state = False
        self.py_return_context_logits = False
        self.py_prompt_logprobs = None
        self.py_num_connector_matched_tokens = 0
        self.py_connector_allocation_reported = False
        self.py_connector_load_failed = False
        self.py_connector_admission_offer = None
        self.py_served_prefix_end = 0
        self.py_ctx_pre_resize_cap = None
        self.py_draft_tokens = []
        self._context_chunk_size = prompt_len

    @property
    def context_remaining_length(self):
        return self.prompt_len - self.context_current_position

    @property
    def context_chunk_size(self):
        return self._context_chunk_size

    @context_chunk_size.setter
    def context_chunk_size(self, size):
        assert size >= 0, f"The chunk size of context ({size}) can't be negative."
        self._context_chunk_size = min(size, self.context_remaining_length)

    @property
    def is_first_context_chunk(self):
        return self.context_current_position == self.prepopulated_prompt_len

    @property
    def is_last_context_chunk(self):
        return self.context_current_position + self.context_chunk_size == self.prompt_len

    def set_prepopulated_prompt_len(self, prepopulated_prompt_len, tokens_per_block):
        assert prepopulated_prompt_len < self.prompt_len, (
            f"prepopulatedPromptLen ({prepopulated_prompt_len}) >= promptLen ({self.prompt_len})"
        )
        self.prepopulated_prompt_len = prepopulated_prompt_len
        if prepopulated_prompt_len > 0:
            chunk_size = self.context_chunk_size
            if prepopulated_prompt_len + chunk_size < self.prompt_len:
                floored = (
                    (prepopulated_prompt_len + chunk_size) // tokens_per_block * tokens_per_block
                )
                chunk_size = floored - prepopulated_prompt_len
            self.context_current_position = prepopulated_prompt_len
            self.context_chunk_size = chunk_size
            if not self.is_last_context_chunk:
                assert (
                    self.context_current_position + self.context_chunk_size
                ) % tokens_per_block == 0, (
                    "the context position after the current chunk must be block-aligned"
                )


class FakeConnectorManager:
    """Records the calls the prefix path makes, in order."""

    def __init__(self, num_matched=0, load_async=False, add_sequence=True):
        # Read by the manager to decide whether the prefix path runs at all.
        self.capacity_only = False
        # Read by the prefix path to align matches.
        self.requires_block_aligned_reuse = False
        self.prefix_reservations_enabled = False
        self.admission_query_capable = False
        self.reservations = {}
        self.reservation_requests = {}
        self.next_reservation_id = 1
        self.releases = []
        self.accepted = []
        self.dispatched = set()
        self.num_matched = num_matched
        self.load_async = load_async
        self.add_sequence = add_sequence
        self.queries = []
        self.commits = []
        self.allocs = []
        self.alloc_by_group = []
        self.forgotten = []

    def reserve_prefix(self, request: FakeRequest, local_end: int) -> SimpleNamespace | None:
        if request.request_id in self.reservations:
            return self.reservations[request.request_id]
        self.queries.append((request.request_id, local_end))
        if not self.num_matched:
            return None
        reservation = SimpleNamespace(
            reservation_id=self.next_reservation_id,
            request_id=request.request_id,
            start=local_end,
            end=local_end + self.num_matched,
            is_async=self.load_async,
        )
        self.next_reservation_id += 1
        self.reservations[request.request_id] = reservation
        self.reservation_requests[request.request_id] = request
        return reservation

    def get_prefix_reservation(self, request: FakeRequest) -> SimpleNamespace | None:
        return self.reservations.get(request.request_id)

    def trim_prefix_reservation(
        self, request: FakeRequest, start: int, end: int
    ) -> SimpleNamespace:
        reservation = self.reservations[request.request_id]
        if reservation.start < start:
            self.releases.append((reservation.reservation_id, reservation.start, start))
        if end < reservation.end:
            self.releases.append((reservation.reservation_id, end, reservation.end))
        reservation.start, reservation.end = start, end
        return reservation

    def release_prefix_reservation(self, request: FakeRequest) -> None:
        reservation = self.reservations.pop(request.request_id, None)
        self.reservation_requests.pop(request.request_id, None)
        if reservation is not None:
            self.releases.append((reservation.reservation_id, reservation.start, reservation.end))

    def pending_prefix_requests(self) -> list[FakeRequest]:
        return list(self.reservation_requests.values())

    def accept_prefix_load(
        self, request: FakeRequest, start: int, end: int, block_ids_by_layer_group: list[list[int]]
    ) -> None:
        reservation = self.reservations.pop(request.request_id)
        self.reservation_requests.pop(request.request_id)
        self.accepted.append((reservation, block_ids_by_layer_group))
        request.py_num_connector_matched_tokens = end - start

    def release_unstarted_prefix_loads(self, request: FakeRequest) -> None:
        self.accepted = [
            entry
            for entry in self.accepted
            if entry[0].request_id != request.request_id or request.request_id in self.dispatched
        ]

    def has_pending_load(self, request: FakeRequest) -> bool:
        return any(entry[0].request_id == request.request_id for entry in self.accepted)

    def query_num_new_matched_tokens(self, request, num_computed_tokens):
        self.queries.append((request.request_id, num_computed_tokens))
        return self.num_matched, self.load_async

    def commit_new_matched_tokens(self, request, num_tokens, load_kv_async):
        self.commits.append((request.request_id, num_tokens, load_kv_async))
        request.py_num_connector_matched_tokens = num_tokens

    def should_add_sequence(self, request):
        return self.add_sequence

    def reset_request_state(self, request):
        self.forgotten.append(request.request_id)

    def update_state_after_alloc(self, request, page_indices, by_layer_group=None):
        self.allocs.append((request.request_id, tuple(page_indices)))
        self.alloc_by_group.append(by_layer_group)

    def build_scheduler_output(self, scheduled_batch, kv_cache_manager):
        pass


def make_manager(connector, num_extra_kv_tokens=0, is_draft=False):
    """A cache manager carrying only the fields the prefix path reads.

    Constructing a real one needs a GPU and a pool allocation; what is under
    test is request/cache bookkeeping, so bypass ``__init__`` rather than
    turning this into an integration test. ``test_kv_connector_v2_prefix_real_manager``
    covers the same path against real pools.
    """
    manager = object.__new__(KVCacheManagerV2)
    manager.kv_connector_manager = connector
    manager.is_draft = is_draft
    manager.is_estimating_kv_cache = False
    manager.tokens_per_block = TOKENS_PER_BLOCK
    manager._ledger_tokens_per_block = TOKENS_PER_BLOCK
    manager.num_extra_kv_tokens = num_extra_kv_tokens
    manager.kv_cache_map = {}
    manager.enable_block_reuse = True
    manager.conversation_manager = None
    manager.reuse_match_backoff = 0
    manager._spec_recompute_tail = 0
    manager._has_cp_helix = False
    manager._retained_generation_allocations = {}
    manager._allocated_draft_lens = {}
    manager._inflight_draft_lens = {}
    manager._request_stats_enabled_ids = set()
    manager._fresh_pages_filled = {}
    manager._disagg_receive_ready = {}
    manager._allocation_stream = None
    manager._on_allocation_stream = set()
    manager._allocation_ready = {}
    manager._pending_preemption = {}
    manager._early_freed_index_requests = set()
    manager.impl = Mock()
    # The real property reads `impl.init_config.layers`; the Mock has no layers.
    manager._has_windowed_layer_groups = False
    manager.enable_swa_scratch_reuse = False
    manager.index_mapper = Mock()
    manager._fill_fresh_kv_pages = Mock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2._fill_fresh_kv_pages",
            bound=True,
        )(lambda request_id: DEFAULT)
    )
    manager._log_window_crossing = Mock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2._log_window_crossing",
            bound=True,
        )(lambda req, kv_cache, pre_capacity, new_capacity, phase: DEFAULT)
    )
    manager._stream = SimpleNamespace(cuda_stream=0)
    # One layer group, the shape every non-VSWA, non-hybrid model has. The real
    # accessor reads `impl.layer_grouping`, which only a pool allocation fills
    # in, so it is stubbed here rather than bypassed -- `_run_kv_connector_hooks`
    # derives the flat list from this and hands the connector both forms.
    manager.get_page_indices_by_layer_group = mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:"
        "KVCacheManagerV2.get_page_indices_by_layer_group",
        bound=True,
    )(lambda request: [[]])
    return manager


def scheduled(*requests):
    batch = SimpleNamespace(context_requests=list(requests), reset_calls=0)

    def reset_context_requests():
        batch.reset_calls += 1

    batch.reset_context_requests = reset_context_requests
    return batch


def serve(manager, req, kv_cache):
    """Drive the real ``_apply_connector_matched_prefix`` for one scheduled request."""
    manager.kv_cache_map[req.py_request_id] = kv_cache
    req.context_current_position = kv_cache.num_committed_tokens
    req.set_prepopulated_prompt_len(kv_cache.num_committed_tokens, TOKENS_PER_BLOCK)
    return manager._apply_connector_matched_prefix(req)


class TestAskTiming:
    """The ask happens on the final batch, and only there.

    This is the whole of A0: the query is downstream of every drop, which is
    what guarantees *asked => scheduled*.
    """

    def test_the_scheduling_pass_does_not_ask(self):
        connector = FakeConnectorManager(num_matched=64)
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=64, capacity=PROMPT_LEN)
        manager.kv_cache_map[req.py_request_id] = kv_cache

        assert manager.prepare_context(req)

        assert connector.queries == []
        assert req.context_current_position == 64

    def test_the_connector_is_asked_once_per_allocation(self):
        """Serving leaves ``is_first_context_chunk`` true, by design -- it is
        ``context_current_position == prepopulated_prompt_len`` and
        ``set_prepopulated_prompt_len`` moves both. So the first-chunk test
        cannot be the ask-once guard, and a re-entry before the forward pass
        would otherwise take remote ownership twice for one allocation."""
        connector = FakeConnectorManager(num_matched=64)
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=0, capacity=PROMPT_LEN)
        manager.kv_cache_map[req.py_request_id] = kv_cache

        manager._run_kv_connector_hooks(scheduled(req))
        assert req.is_first_context_chunk
        manager._run_kv_connector_hooks(scheduled(req))

        assert len(connector.queries) == 1

    def test_a_second_pass_reports_one_allocation(self):
        """``should_add_sequence`` is not enough on its own.

        It only goes false once an asynchronous load has *completed*. A batch
        dropped between ``prepare_resources`` and the forward pass -- the second
        ``_can_queue``, which a parked request can flip -- brings every context
        request back on its first chunk with the predicate still true. The ask
        is idempotent by memo; a second ``update_state_after_alloc`` would
        report the same pages twice.
        """
        connector = FakeConnectorManager(num_matched=64)
        manager = make_manager(connector)
        req = FakeRequest()
        manager.kv_cache_map[req.py_request_id] = FakeKvCache(committed=0, capacity=PROMPT_LEN)

        manager._run_kv_connector_hooks(scheduled(req))
        manager._run_kv_connector_hooks(scheduled(req))

        assert len(connector.queries) == 1
        assert len(connector.allocs) == 1

    def test_an_excluded_request_is_still_reported_once(self):
        """The allocation is reported for every first-chunk sequence added,
        including the kinds the connector is never asked about."""
        connector = FakeConnectorManager(num_matched=64)
        manager = make_manager(connector)
        req = FakeRequest()
        req.is_disagg_generation_init_state = True
        manager.kv_cache_map[req.py_request_id] = FakeKvCache(committed=0, capacity=PROMPT_LEN)

        manager._run_kv_connector_hooks(scheduled(req))
        manager._run_kv_connector_hooks(scheduled(req))

        assert connector.queries == []
        assert len(connector.allocs) == 1

    def test_a_destroyed_allocation_is_asked_again(self):
        """A destructive pause replays the sequence add and with it the query,
        because the pages the first answer described are gone."""
        connector = FakeConnectorManager(num_matched=64)
        manager = make_manager(connector)
        req = FakeRequest()
        manager.kv_cache_map[req.py_request_id] = FakeKvCache(committed=0, capacity=PROMPT_LEN)

        manager._run_kv_connector_hooks(scheduled(req))
        req.py_connector_allocation_reported = False  # what free_resources does
        req.context_current_position = 0
        req.prepopulated_prompt_len = 0
        manager._run_kv_connector_hooks(scheduled(req))

        assert len(connector.queries) == 2

    def test_a_completed_async_load_is_not_asked_again(self):
        """``should_add_sequence`` is the re-entry gate.

        A request whose asynchronous load finished re-enters the batch still on
        its first context chunk, with the same pages and nothing left to load.
        Asking again would take ownership twice for one allocation.
        """
        connector = FakeConnectorManager(num_matched=64, add_sequence=False)
        manager = make_manager(connector)
        req = FakeRequest()
        manager.kv_cache_map[req.py_request_id] = FakeKvCache(committed=0, capacity=PROMPT_LEN)

        manager._run_kv_connector_hooks(scheduled(req))

        assert connector.queries == []
        assert connector.allocs == []


class TestOfferIsClamped:
    def test_the_last_prompt_token_stays_local(self):
        """The first generation step consumes its activations, so it must be computed."""
        connector = FakeConnectorManager(num_matched=PROMPT_LEN)
        manager = make_manager(connector)
        req = FakeRequest()

        assert serve(manager, req, FakeKvCache(committed=0, capacity=PROMPT_LEN))

        assert req.context_current_position == PROMPT_LEN - 1
        assert req.context_chunk_size == 1
        assert connector.commits == [(0, PROMPT_LEN - 1, False)]

    def test_the_query_is_anchored_at_the_local_match(self):
        """The connector is asked what it can serve *past* what the radix tree
        already holds, and the offer is an extent measured from there."""
        connector = FakeConnectorManager(num_matched=16)
        manager = make_manager(connector)
        req = FakeRequest()

        assert serve(manager, req, FakeKvCache(committed=128, capacity=PROMPT_LEN))

        assert connector.queries == [(0, 128)]
        assert req.context_current_position == 144
        assert connector.commits == [(0, 16, False)]

    def test_an_empty_offer_touches_nothing(self):
        connector = FakeConnectorManager(num_matched=0)
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=64, capacity=PROMPT_LEN)

        assert not serve(manager, req, kv_cache)

        assert req.context_current_position == 64
        assert kv_cache.resize_calls == []
        assert connector.commits == [(0, 0, False)]


@pytest.mark.cpu_only
class TestSpecRecomputeTail:
    """A query-and-commit offer leaves a hidden-state drafter its recompute tail.

    Defensive: startup rejects a KV connector with speculative decoding on the
    V2 manager, so this covers the cap for when that guard is lifted.
    """

    @pytest.mark.parametrize(
        "tail, committed, served_to",
        [(96, 0, 160), (96, 192, 192), (-1, 0, 0)],
        ids=["capped", "local-match-past-the-cap", "full-re-prefill"],
    )
    def test_the_offer_stops_at_the_claim_limit(
        self, tail: int, committed: int, served_to: int
    ) -> None:
        connector = FakeConnectorManager(num_matched=PROMPT_LEN)
        manager = make_manager(connector)
        manager._spec_recompute_tail = tail
        req = FakeRequest()

        moved = serve(manager, req, FakeKvCache(committed=committed, capacity=PROMPT_LEN))

        assert moved == (served_to > committed)
        assert req.context_current_position == max(served_to, committed)
        assert connector.commits == [(0, max(served_to - committed, 0), False)]


class TestConnectorReuseStats:
    """The served token span is reported to the core's stats.

    The span runs from the local match to the honoured end. The core counts
    its tokens as connector cached tokens and rebooks the blocks they fill
    completely from missed to reused.
    """

    def test_the_served_span_is_recorded(self):
        connector = FakeConnectorManager(num_matched=96)
        manager = make_manager(connector)
        kv_cache = FakeKvCache(committed=32, capacity=PROMPT_LEN)

        assert serve(manager, FakeRequest(), kv_cache)

        assert kv_cache.connector_reuse_calls == [(32, 128)]

    def test_the_span_ends_at_the_honoured_position(self):
        connector = FakeConnectorManager(num_matched=PROMPT_LEN)
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=0, capacity=PROMPT_LEN)

        assert serve(manager, req, kv_cache)

        assert req.context_current_position == PROMPT_LEN - 1
        assert kv_cache.connector_reuse_calls == [(0, PROMPT_LEN - 1)]

    def test_the_span_starts_at_a_mid_block_local_match(self):
        connector = FakeConnectorManager(num_matched=47)
        manager = make_manager(connector)
        kv_cache = FakeKvCache(committed=17, capacity=PROMPT_LEN)

        assert serve(manager, FakeRequest(), kv_cache)

        assert kv_cache.connector_reuse_calls == [(17, 64)]

    def test_nothing_is_rebooked_when_nothing_is_served(self):
        connector = FakeConnectorManager(num_matched=0)
        manager = make_manager(connector)
        kv_cache = FakeKvCache(committed=64, capacity=PROMPT_LEN)

        assert not serve(manager, FakeRequest(), kv_cache)

        assert kv_cache.connector_reuse_calls == []


class TestRetainContextAllocation:
    """A skipped step keeps the allocation a connector already holds pages of."""


class TestRetainedGenerationAllocation:
    """A retried step reuses the allocation a skipped step kept, sized for its draft width."""

    @staticmethod
    def make(retained, draft_slots, resize_ok=True):
        manager = make_manager(FakeConnectorManager(num_matched=0))
        kv_cache = Mock(is_active=True, capacity=100)
        kv_cache.resize.return_value = resize_ok
        manager.kv_cache_map = {5: kv_cache}
        manager._retained_generation_allocations = {5: retained}
        manager._allocated_draft_lens = {}
        manager._inflight_draft_lens = {}
        manager._ensure_generation_beam_width = Mock(return_value=True)
        manager._generation_draft_slots = Mock(return_value=draft_slots)
        manager._fill_fresh_kv_pages = Mock()
        return manager, kv_cache

    def test_a_failed_growth_keeps_the_retained_allocation_for_the_next_try(self):
        manager, _ = self.make(retained=1, draft_slots=3, resize_ok=False)

        assert not manager.try_allocate_generation(SimpleNamespace(py_request_id=5))

        assert manager._retained_generation_allocations == {5: 1}
        assert manager._allocated_draft_lens == {}
        assert manager._inflight_draft_lens == {}
        manager._fill_fresh_kv_pages.assert_not_called()


class TestSkippedGenerationStepUndo:
    """Keeping and reverting a skipped step unwind a subclass's per-step state alike."""

    @pytest.mark.parametrize("keep", [True, False])
    def test_both_paths_run_the_undo_hook(self, keep):
        manager, _ = TestRetainedGenerationAllocation.make(retained=1, draft_slots=1)
        manager._retained_generation_allocations = {}
        manager._allocated_draft_lens = {5: 1}
        manager._inflight_draft_lens = {5: [1]}
        manager._undo_generation_step = Mock()
        req = SimpleNamespace(py_request_id=5, is_dummy_request=False)

        if keep:
            manager.keep_generation_allocation(req)
        else:
            manager.revert_allocate_generation(req)

        manager._undo_generation_step.assert_called_once_with(req)

    def test_kda_replay_drops_the_pending_acceptance(self):
        from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager

        manager = object.__new__(KimiK3HybridCacheManager)
        manager._kda_replay = SimpleNamespace(acceptance_pending={5, 6})

        manager._undo_generation_step(SimpleNamespace(py_request_id=5))

        assert manager._kda_replay.acceptance_pending == {6}


class TestSparseOffloadRetainedStep:
    """A kept decode step is reused by the sparse-offload manager, not stranded."""

    @staticmethod
    def make(retained: dict[int, int]):
        from tensorrt_llm._torch.attention.backends.sparse.offload import SparseOffloadCacheMixin

        class _OffloadManager(SparseOffloadCacheMixin, KVCacheManagerV2):
            pass

        manager = object.__new__(_OffloadManager)
        manager._enable_kv_cache_offload = True
        manager._sparse_batch = None
        # The step the connector kept: one input token reserved beyond history.
        cache = Mock(is_active=True, capacity=11, history_length=10)
        manager.kv_cache_map = {7: cache}
        manager._retained_generation_allocations = dict(retained)
        manager._allocated_draft_lens = {}
        manager._inflight_draft_lens = {}
        manager._ensure_generation_beam_width = lambda req, kv_cache: True
        manager._generation_draft_slots = lambda req: 0
        return manager, cache


class TestUnchunkedIsPureShrink:
    """With chunking off, ``resize_context`` already covered the whole prompt.

    The offer is inside that by construction, so the chunk's end stays where
    the scheduler put it, its start moves up, and no page is allocated.
    """

    def test_the_chunk_end_does_not_move(self):
        connector = FakeConnectorManager(num_matched=96)
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=32, capacity=PROMPT_LEN)

        assert serve(manager, req, kv_cache)

        assert req.context_current_position == 128
        assert req.context_current_position + req.context_chunk_size == PROMPT_LEN
        assert req.context_chunk_size == PROMPT_LEN - 128

    def test_no_capacity_is_allocated(self):
        connector = FakeConnectorManager(num_matched=96)
        manager = make_manager(connector)
        kv_cache = FakeKvCache(committed=32, capacity=PROMPT_LEN)

        serve(manager, FakeRequest(), kv_cache)

        assert kv_cache.capacity == PROMPT_LEN
        assert kv_cache.resize_calls == [(PROMPT_LEN, 128)]

    def test_history_is_raised_to_the_served_position(self):
        """The sole input to the stale-range computation, so a sliding-window
        layer group does not keep a page per served block."""
        connector = FakeConnectorManager(num_matched=96)
        manager = make_manager(connector)
        kv_cache = FakeKvCache(committed=32, capacity=PROMPT_LEN)

        serve(manager, FakeRequest(), kv_cache)

        assert kv_cache.history_length == 128

    def test_the_request_stays_on_its_first_chunk(self):
        connector = FakeConnectorManager(num_matched=96)
        manager = make_manager(connector)
        req = FakeRequest()

        serve(manager, req, FakeKvCache(committed=32, capacity=PROMPT_LEN))

        assert req.is_first_context_chunk


class TestChunkedInsideTheChunk:
    def test_the_scheduler_s_chunk_end_is_preserved(self):
        connector = FakeConnectorManager(num_matched=32)
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=0, capacity=64)
        req.context_chunk_size = 64  # the scheduler's choice this iteration

        assert serve(manager, req, kv_cache)

        assert req.context_current_position == 32
        assert req.context_current_position + req.context_chunk_size == 64
        assert kv_cache.capacity == 64


class TestChunkedBeyondTheChunk:
    """Only reachable with chunked prefill, and the only place a grow happens.

    The offer costs pages whatever the query timing -- the connector writes real
    KV into them -- so the chunk window shifts forward and the allocation grows
    by the offer plus the compute the scheduler budgeted, bounded by one
    chunk.
    """

    def test_the_window_shifts_and_the_allocation_grows(self):
        connector = FakeConnectorManager(num_matched=128)
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=0, capacity=64)
        req.context_chunk_size = 64

        assert serve(manager, req, kv_cache)

        assert req.context_current_position == 128
        assert req.context_chunk_size == 64
        assert kv_cache.capacity == 192

    def test_a_non_final_chunk_end_stays_block_aligned(self):
        """Otherwise the next chunk fragments the cache."""
        connector = FakeConnectorManager(num_matched=100)
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=0, capacity=48)
        req.context_chunk_size = 48

        assert serve(manager, req, kv_cache)

        assert req.context_current_position == 100
        end = req.context_current_position + req.context_chunk_size
        assert end % TOKENS_PER_BLOCK == 0
        assert end == 128

    def test_a_failed_grow_falls_back_to_the_pages_that_exist(self):
        connector = FakeConnectorManager(num_matched=128)
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=0, capacity=64, grow_ok=False)
        req.context_chunk_size = 64

        assert serve(manager, req, kv_cache)

        # The largest whole block inside the 64 tokens the pages already hold
        # that still leaves the forward pass a chunk to compute.
        assert req.context_current_position == 32
        assert req.context_chunk_size == 32
        assert kv_cache.capacity == 64

    def test_a_failed_grow_commits_only_what_was_honoured(self):
        """Over-reporting would point the connector at an offset it has no page for.

        The unconsumed tail of the offer is recomputed locally and released at
        ``request_finished``.
        """
        connector = FakeConnectorManager(num_matched=128)
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=0, capacity=64, grow_ok=False)
        req.context_chunk_size = 64

        serve(manager, req, kv_cache)

        assert connector.commits == [(0, 32, False)]

    def test_an_offer_that_reaches_the_chunk_end_exactly_shifts(self):
        """Honouring it in place would leave a zero-token context chunk."""
        connector = FakeConnectorManager(num_matched=64)
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=0, capacity=64)
        req.context_chunk_size = 64

        assert serve(manager, req, kv_cache)

        assert req.context_current_position == 64
        assert req.context_chunk_size == 64
        assert kv_cache.capacity == 128

    def test_a_fallback_that_cannot_advance_honours_nothing(self):
        connector = FakeConnectorManager(num_matched=64)
        manager = make_manager(connector)
        req = FakeRequest()
        # One block of pages: the offer needs a grow, the grow fails, and the
        # capped fallback lands back on the local match.
        kv_cache = FakeKvCache(committed=0, capacity=TOKENS_PER_BLOCK, grow_ok=False)
        req.context_chunk_size = TOKENS_PER_BLOCK

        assert not serve(manager, req, kv_cache)

        assert req.context_current_position == 0
        assert connector.commits == [(0, 0, False)]

    def test_a_grow_that_cannot_leave_a_token_to_compute_is_refused(self):
        connector = FakeConnectorManager(num_matched=PROMPT_LEN)
        manager = make_manager(connector)
        req = FakeRequest()
        # The whole prompt is already committed but for its last token, so the
        # clamped offer lands exactly on the chunk end and nothing is left.
        kv_cache = FakeKvCache(committed=PROMPT_LEN - 1, capacity=PROMPT_LEN, grow_ok=False)
        req.context_chunk_size = 1

        assert not serve(manager, req, kv_cache)

        assert req.context_current_position == PROMPT_LEN - 1
        assert connector.commits == [(0, 0, False)]


class TestExtraKvTokens:
    def test_the_grow_target_reserves_the_extra_tokens(self):
        connector = FakeConnectorManager(num_matched=128)
        manager = make_manager(connector, num_extra_kv_tokens=4)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=0, capacity=64)
        req.context_chunk_size = 64

        serve(manager, req, kv_cache)

        assert kv_cache.capacity == 192 + 4


class TestExclusions:
    @pytest.mark.parametrize(
        "attribute, excluded",
        [
            ("is_dummy", True),
            ("is_generation_only_request", True),
            ("is_disagg_generation_init_state", True),
            ("py_prompt_logprobs", 0),
            ("py_prompt_logprobs", 2),
            ("py_prompt_logprobs", True),
            ("py_prompt_logprobs", False),
        ],
    )
    def test_request_kinds_that_are_never_asked(self, attribute, excluded):
        connector = FakeConnectorManager(num_matched=64)
        manager = make_manager(connector)
        req = FakeRequest()
        setattr(req, attribute, excluded)

        assert not serve(manager, req, FakeKvCache(committed=0, capacity=PROMPT_LEN))

        assert connector.queries == []
        assert connector.commits == []

    @pytest.mark.parametrize("prompt_logprobs", [None, -1])
    def test_context_logits_without_prompt_logprobs_may_still_use_connector_prefix(
        self, prompt_logprobs
    ):
        connector = FakeConnectorManager(num_matched=64)
        manager = make_manager(connector)
        req = FakeRequest()
        req.py_return_context_logits = True
        req.py_prompt_logprobs = prompt_logprobs

        assert serve(manager, req, FakeKvCache(committed=0, capacity=PROMPT_LEN))
        assert connector.queries == [(0, 0)]
        assert req.context_current_position == 64

    def test_no_connector_is_a_no_op(self):
        manager = make_manager(None)
        req = FakeRequest()

        assert not serve(manager, req, FakeKvCache(committed=0, capacity=PROMPT_LEN))

        assert req.context_current_position == 0

    def test_the_draft_manager_never_asks(self):
        connector = FakeConnectorManager(num_matched=64)
        manager = make_manager(connector, is_draft=True)
        req = FakeRequest()

        assert not serve(manager, req, FakeKvCache(committed=0, capacity=PROMPT_LEN))

        assert connector.queries == []

    def test_a_capacity_only_connector_is_driven_by_no_phase(self):
        """It serves nothing and holds no address, so every phase is empty.

        `prepare_resources` is where the phases run, once per iteration, and
        reporting an allocation costs a page index gather per context request.
        """
        connector = FakeConnectorManager(num_matched=64)
        connector.capacity_only = True
        manager = make_manager(connector)
        req = FakeRequest()
        manager.kv_cache_map[req.py_request_id] = FakeKvCache(committed=0, capacity=PROMPT_LEN)

        manager.prepare_resources(scheduled(req))

        assert connector.queries == []
        assert connector.commits == []
        assert connector.allocs == []
        assert not req.py_connector_allocation_reported


class TestAsyncLoad:
    def test_the_async_flag_reaches_the_commit(self):
        connector = FakeConnectorManager(num_matched=64, load_async=True)
        manager = make_manager(connector)

        serve(manager, FakeRequest(), FakeKvCache(committed=0, capacity=PROMPT_LEN))

        assert connector.commits == [(0, 64, True)]

    def test_the_async_hold_survives_an_under_honoured_offer(self):
        """The connector has already started the transfer, so the request must
        still be parked even though the runtime took less than it offered."""
        connector = FakeConnectorManager(num_matched=128, load_async=True)
        manager = make_manager(connector)
        req = FakeRequest()
        req.context_chunk_size = 64

        serve(manager, req, FakeKvCache(committed=0, capacity=64, grow_ok=False))

        assert connector.commits == [(0, 32, True)]

    def test_the_async_hold_survives_an_offer_honoured_for_nothing(self):
        """Zero honoured still parks the request, and the pass runs nothing.

        This is the one pair ``query_num_new_matched_tokens`` rejects on the way
        in, and it is deliberate on the way out. The connector started the
        transfer as soon as it answered asynchronously -- a parked request never
        reaches ``start_load_kv``, so that is the only place it can start -- and
        nothing tells it the offer was declined. Committing ``False`` here would
        leave the request in the batch and let prefill write the pages the
        transfer is landing in.
        """
        connector = FakeConnectorManager(num_matched=PROMPT_LEN, load_async=True)
        manager = make_manager(connector)
        req = FakeRequest()

        served = serve(
            manager, req, FakeKvCache(committed=0, capacity=TOKENS_PER_BLOCK, grow_ok=False)
        )

        assert not served
        assert connector.commits == [(0, 0, True)]
        assert req.context_current_position == 0, (
            "nothing was honoured, so the forward pass must still compute the "
            "whole prompt once the load completes"
        )


class TestBatchBookkeeping:
    def test_a_served_prefix_rebuilds_the_chunking_split(self):
        """A shift can carry a request onto its last chunk, which moves it
        between ``context_requests_chunking`` and ``context_requests_last_chunk``
        -- the lists ``build_scheduler_output`` walks."""
        connector = FakeConnectorManager(num_matched=64)
        manager = make_manager(connector)
        req = FakeRequest()
        manager.kv_cache_map[req.py_request_id] = FakeKvCache(committed=0, capacity=PROMPT_LEN)
        batch = scheduled(req)

        manager._run_kv_connector_hooks(batch)

        assert batch.reset_calls == 1

    def test_an_unserved_batch_leaves_the_split_alone(self):
        connector = FakeConnectorManager(num_matched=0)
        manager = make_manager(connector)
        req = FakeRequest()
        manager.kv_cache_map[req.py_request_id] = FakeKvCache(committed=0, capacity=PROMPT_LEN)
        batch = scheduled(req)

        manager._run_kv_connector_hooks(batch)

        assert batch.reset_calls == 0

    def test_allocation_is_reported_after_the_prefix_is_served(self):
        """The pages the connector may write into include the ones the grow
        added, so the report has to follow the serve."""
        seen = []
        connector = FakeConnectorManager(num_matched=128)
        manager = make_manager(connector)
        req = FakeRequest()
        req.context_chunk_size = 64
        kv_cache = FakeKvCache(committed=0, capacity=64)
        manager.kv_cache_map[req.py_request_id] = kv_cache

        @mock_target(
            "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2."
            "get_page_indices_by_layer_group",
            bound=True,
        )
        def get_pages(request: FakeRequest) -> list[list[int]]:
            assert request is req
            capacity = manager.kv_cache_map[request.py_request_id].capacity
            seen.append(capacity)
            return [list(range(capacity // TOKENS_PER_BLOCK))]

        manager.get_page_indices_by_layer_group = get_pages
        manager._run_kv_connector_hooks(scheduled(req))

        assert seen == [192]
        # The per-layer-group form is what reaches the connector. Asserting it
        # arrives keeps the hook wired to the accessor the manager actually
        # implements: overriding only the flat one leaves the real accessor to
        # run against a manager with no pools, which raises.
        assert connector.alloc_by_group == [[[0, 1, 2, 3, 4, 5]]]


class TestReEntryAfterAServe:
    """A served request that comes back before it runs.

    Two paths reach it. An asynchronous load parks the request out of the batch,
    and the scheduler runs ``prepare_context`` on it again when it returns; a
    batch dropped after ``prepare_resources`` brings a synchronous serve back
    the same way.
    """

    def _serve_then_re_enter(self, load_async=True):
        connector = FakeConnectorManager(num_matched=64, load_async=load_async)
        manager = make_manager(connector)
        req = FakeRequest()
        manager.kv_cache_map[req.py_request_id] = FakeKvCache(committed=0, capacity=PROMPT_LEN)
        assert manager.prepare_context(req)
        manager._run_kv_connector_hooks(scheduled(req))
        served_position = req.context_current_position
        assert manager.prepare_context(req)
        return req, served_position

    def test_the_chunk_still_spans_to_the_end_of_the_prompt(self):
        """The position and the chunk have to move together.

        ``prepare_context`` re-derives both. Leaving the chunk narrowed by the
        offer makes the pair describe two different ranges: ``position + chunk``
        stops reaching ``prompt_len``, so a non-chunked request silently becomes
        a chunked one and the forward pass is handed inconsistent metadata.
        """
        req, served_position = self._serve_then_re_enter()

        assert served_position == 64, "the serve must have moved the position"
        assert req.context_current_position + req.context_chunk_size == req.prompt_len
        assert req.is_last_context_chunk

    def test_the_same_holds_for_a_synchronous_serve(self):
        req, _ = self._serve_then_re_enter(load_async=False)

        assert req.context_current_position + req.context_chunk_size == req.prompt_len

    def test_the_served_position_survives_re_entry(self):
        """The cache commits the local match alone, so settling on it would put
        the request back below the prefix the connector already wrote."""
        req, served_position = self._serve_then_re_enter()

        assert req.context_current_position == served_position
        assert req.is_first_context_chunk

    def test_a_dead_allocation_drops_the_floor(self):
        """A replay recomputes from its own match: the served position vouches
        for pages that died with the allocation."""
        connector = FakeConnectorManager(num_matched=64, load_async=True)
        manager = make_manager(connector)
        req = FakeRequest()
        manager.kv_cache_map[req.py_request_id] = FakeKvCache(committed=0, capacity=PROMPT_LEN)
        assert manager.prepare_context(req)
        manager._run_kv_connector_hooks(scheduled(req))
        assert req.py_served_prefix_end == 64

        req.py_connector_allocation_reported = False  # what free_resources does
        req.py_served_prefix_end = 0  # ... and this

        assert manager.prepare_context(req)

        assert req.context_current_position == 0


class TestSwaScratchReuse:
    def test_scratch_reuse_is_disabled_before_the_scheduler_can_take_slots(self):
        """The flag has to be cleared in ``prepare_context``: by the time the
        connector is asked, ``resize_context`` has already run and may have
        taken scratch slots for blocks the connector is about to write."""
        connector = FakeConnectorManager(num_matched=64)
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=0, capacity=PROMPT_LEN)
        manager.kv_cache_map[req.py_request_id] = kv_cache

        assert manager.prepare_context(req)

        assert kv_cache.enable_swa_scratch_reuse is False

    def test_scratch_reuse_survives_without_a_connector(self):
        manager = make_manager(None)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=0, capacity=PROMPT_LEN)
        manager.kv_cache_map[req.py_request_id] = kv_cache

        assert manager.prepare_context(req)

        assert kv_cache.enable_swa_scratch_reuse is True


class TestPrefixReservations:
    @staticmethod
    def prepare(
        num_matched: int = 64,
        committed: int = 0,
        capacity: int = 0,
        grow_ok: bool = True,
        load_async: bool = False,
    ) -> tuple[KVCacheManagerV2, FakeConnectorManager, FakeRequest, FakeKvCache]:
        connector = FakeConnectorManager(num_matched=num_matched, load_async=load_async)
        connector.prefix_reservations_enabled = True
        manager = make_manager(connector)
        req = FakeRequest()
        cache = FakeKvCache(committed=committed, capacity=capacity, grow_ok=grow_ok)
        manager.kv_cache_map[req.request_id] = cache
        assert manager.prepare_context(req)
        return manager, connector, req, cache

    @pytest.mark.parametrize("load_async", [False, True])
    def test_reserve_before_budget_and_accept_after_final_trim(self, load_async: bool) -> None:
        manager, connector, req, cache = self.prepare(load_async=load_async)
        assert req.context_current_position == 64
        assert req.py_served_prefix_end == 0
        assert cache.history_length == 0
        assert connector.accepted == []
        assert connector.allocs == []

        req.context_chunk_size = 64
        assert manager.resize_context(req, 64)
        assert (cache.capacity, cache.history_length) == (128, 64)
        batch = scheduled(req)
        manager._run_kv_connector_hooks(batch)
        assert connector.accepted == []
        req.context_chunk_size = 32
        manager.report_batch_to_connector(batch)

        assert req.py_served_prefix_end == 64
        assert req.context_chunk_size == 32
        assert len(connector.allocs) == 1
        reservation, groups = connector.accepted[0]
        assert (reservation.start, reservation.end, reservation.is_async) == (0, 64, load_async)
        assert groups == [[]]
        assert connector.reservations == {}
        manager.report_batch_to_connector(batch)
        assert len(connector.accepted) == 1
        assert len(connector.allocs) == 1

    def test_an_accepted_load_is_rebooked_as_reused(self) -> None:
        manager, connector, req, cache = self.prepare()
        assert manager.resize_context(req, 32)
        req.context_chunk_size = 32

        manager.report_batch_to_connector(scheduled(req))

        assert len(connector.accepted) == 1
        assert cache.connector_reuse_calls == [(0, 64)]

    def test_an_unaccepted_reservation_is_not_rebooked(self) -> None:
        manager, connector, req, cache = self.prepare()
        assert manager.resize_context(req, 32)

        manager.release_unused_connector_reservations(set())

        assert cache.connector_reuse_calls == []

    @pytest.mark.parametrize("capacity", [0, PROMPT_LEN])
    def test_rejection_rewinds_even_without_capacity_growth(self, capacity: int) -> None:
        manager, connector, req, cache = self.prepare(capacity=capacity)
        assert manager.resize_context(req, 32)
        assert cache.history_length == 64
        manager.release_unused_connector_reservations(set())
        assert connector.releases == [(1, 0, 64)]
        assert connector.accepted == []
        assert req.request_id not in manager.kv_cache_map
        assert cache.closed
        assert req.context_current_position == 0
        assert req.prepopulated_prompt_len == 0
        assert req.context_chunk_size == PROMPT_LEN
        assert req.py_served_prefix_end == 0
        manager.release_unused_connector_reservations(set())
        assert connector.releases == [(1, 0, 64)]

    def test_failed_allocation_releases_credit(self) -> None:
        manager, connector, req, cache = self.prepare(grow_ok=False)
        assert not manager.resize_context(req, 32)
        assert connector.releases == [(1, 0, 64)]
        assert cache.closed
        assert req.context_current_position == 0
        assert req.request_id not in manager.kv_cache_map

    def test_revert_discards_unfilled_history_without_capacity_growth(self) -> None:
        manager, connector, req, cache = self.prepare(capacity=PROMPT_LEN)
        assert manager.resize_context(req, 32)
        assert req.py_ctx_pre_resize_cap is None
        assert not manager.revert_allocate_context(req)
        assert cache.closed
        assert connector.releases == [(1, 0, 64)]
        assert req.context_current_position == 0

    @pytest.mark.parametrize(
        "committed,offered,expected_end",
        [(17, 47, 64), (17, 14, 17), (0, PROMPT_LEN, PROMPT_LEN - TOKENS_PER_BLOCK)],
    )
    def test_partial_local_prefix_and_last_prompt_token(
        self, committed: int, offered: int, expected_end: int
    ) -> None:
        manager, connector, req, cache = self.prepare(
            num_matched=offered, committed=committed, capacity=PROMPT_LEN
        )
        assert req.context_current_position == expected_end
        assert req.context_remaining_length == PROMPT_LEN - expected_end
        assert req.py_served_prefix_end == 0
        reservation = connector.get_prefix_reservation(req)
        if expected_end == committed:
            assert reservation is None
            assert connector.releases == [(1, committed, committed + offered)]
        else:
            assert (reservation.start, reservation.end) == (committed, expected_end)

    def test_retry_in_same_attempt_queries_once(self) -> None:
        manager, connector, req, _ = self.prepare()
        assert manager.prepare_context(req)
        assert req.context_current_position == 64
        assert connector.queries == [(req.request_id, 0)]

    def test_dispatched_load_cannot_lose_its_allocation(self) -> None:
        manager, connector, req, cache = self.prepare(load_async=True)
        assert manager.resize_context(req, 32)
        req.context_chunk_size = 32
        manager.report_batch_to_connector(scheduled(req))
        connector.dispatched.add(req.request_id)
        manager.release_unused_connector_reservations(set())
        with pytest.raises(RuntimeError, match="while request .* is loading"):
            manager.free_resources(req)
        assert not cache.closed
        assert req.py_served_prefix_end == 64
        assert manager.kv_cache_map[req.request_id] is cache

    def test_final_batch_releases_only_rejected_requests(self) -> None:
        manager, connector, req, cache = self.prepare()
        assert manager.resize_context(req, 32)
        req.context_chunk_size = 32
        other = FakeRequest(request_id=1)
        other_cache = FakeKvCache()
        manager.kv_cache_map[other.request_id] = other_cache
        assert manager.prepare_context(other)
        assert manager.resize_context(other, 32)
        manager.report_batch_to_connector(scheduled(req))
        assert len(connector.accepted) == 1
        assert connector.releases == [(2, 0, 64)]
        assert not cache.closed
        assert other_cache.closed
        assert other.context_current_position == 0


class TestAdmissionQuery:
    """kv_connector_config.admission_query: the scheduler asks at admission, and prepare reuses that answer."""

    @staticmethod
    def _admitted(num_matched=64, load_async=True, capable=True, committed=0):
        connector = FakeConnectorManager(num_matched=num_matched, load_async=load_async)
        connector.admission_query_capable = capable
        manager = make_manager(connector)
        req = FakeRequest()
        kv_cache = FakeKvCache(committed=committed, capacity=PROMPT_LEN)
        manager.kv_cache_map[req.py_request_id] = kv_cache
        req.context_current_position = committed
        req.set_prepopulated_prompt_len(committed, TOKENS_PER_BLOCK)
        manager.begin_connector_admission_pass()
        return connector, manager, req, kv_cache

    def test_an_async_answer_parks_and_is_not_asked_again(self):
        connector, manager, req, _ = self._admitted()
        assert manager.query_connector_at_admission(req)
        assert connector.queries == [(0, 0)]

        manager._run_kv_connector_hooks(scheduled(req))

        assert connector.queries == [(0, 0)]
        assert connector.commits == [(0, 64, True)]
        assert len(connector.allocs) == 1
        assert req.py_connector_admission_offer is None

    @pytest.mark.parametrize("num_matched, load_async", [(64, False), (0, False)])
    def test_sync_and_miss_answers_do_not_park_and_are_used_once(self, num_matched, load_async):
        connector, manager, req, _ = self._admitted(num_matched, load_async)
        assert not manager.query_connector_at_admission(req)

        manager._run_kv_connector_hooks(scheduled(req))

        assert connector.queries == [(0, 0)]
        assert connector.commits == [(0, num_matched, False)]

    def test_no_capability_means_no_admission_query(self):
        connector, manager, req, _ = self._admitted(capable=False)
        assert not manager.query_connector_at_admission(req)
        assert connector.queries == []
        assert req.py_connector_admission_offer is None

    @pytest.mark.parametrize("guard", ["reported", "no_add_sequence"])
    def test_every_guard_blocks_the_query(self, guard):
        """The per-request guards; test_connector_admission_query_enabled_gates covers the gate."""
        connector, manager, req, _ = self._admitted()
        if guard == "reported":
            req.py_connector_allocation_reported = True
        else:
            connector.add_sequence = False
        assert not manager.query_connector_at_admission(req)
        assert connector.queries == []

    def test_a_blocked_query_drops_an_old_answer(self):
        _, manager, req, _ = self._admitted()
        assert manager.query_connector_at_admission(req)
        assert req.py_connector_admission_offer is not None
        req.py_connector_allocation_reported = True
        assert not manager.query_connector_at_admission(req)
        assert req.py_connector_admission_offer is None

    def test_an_answer_from_an_earlier_pass_is_asked_again(self):
        """A request dropped before prepare (e.g. by the total-KV cap) is asked afresh next pass,
        and its pages are still reported once."""
        connector, manager, req, _ = self._admitted()
        assert manager.query_connector_at_admission(req)
        manager.begin_connector_admission_pass()

        manager._run_kv_connector_hooks(scheduled(req))

        assert connector.queries == [(0, 0), (0, 0)]
        assert len(connector.allocs) == 1
        assert req.py_connector_admission_offer is None

    def test_a_moved_cache_is_refused(self):
        _, manager, req, kv_cache = self._admitted()
        assert manager.query_connector_at_admission(req)
        kv_cache.num_committed_tokens = TOKENS_PER_BLOCK
        with pytest.raises(RuntimeError, match="admission-time connector answer"):
            manager._run_kv_connector_hooks(scheduled(req))

    def test_releasing_the_allocation_drops_the_answer(self):
        _, manager, req, _ = self._admitted()
        assert manager.query_connector_at_admission(req)
        manager.kv_cache_map.pop(req.py_request_id)
        manager.free_resources(req)
        assert req.py_connector_admission_offer is None

    @pytest.mark.parametrize(
        "change",
        [None, "no_connector", "draft", "not_capable", "capacity_only", "reservations"],
    )
    def test_connector_admission_query_enabled_gates(self, change):
        connector, manager, _, _ = self._admitted()
        if change == "no_connector":
            manager.kv_connector_manager = None
        elif change == "draft":
            manager.is_draft = True
        elif change == "not_capable":
            connector.admission_query_capable = False
        elif change == "capacity_only":
            connector.capacity_only = True
        elif change == "reservations":
            connector.prefix_reservations_enabled = True
        assert manager.connector_admission_query_enabled() is (change is None)


class TestAdmissionGrow:
    """`cover_admission_offer`: an admission-time offer past the chunk gets its pages before later admissions."""

    @staticmethod
    def _asked(
        num_matched=128,
        grow_ok=True,
        capacity=64,
        chunk=64,
        scratch_reuse=False,
        windowed=False,
        backoff=0,
    ):
        connector = FakeConnectorManager(num_matched=num_matched, load_async=True)
        connector.admission_query_capable = True
        manager = make_manager(connector)
        manager.enable_swa_scratch_reuse = scratch_reuse
        manager._has_windowed_layer_groups = windowed
        manager.reuse_match_backoff = backoff
        req = FakeRequest()
        req.context_chunk_size = chunk
        kv_cache = FakeKvCache(committed=0, capacity=capacity, grow_ok=grow_ok)
        manager.kv_cache_map[req.py_request_id] = kv_cache
        manager.begin_connector_admission_pass()
        assert manager.query_connector_at_admission(req) == (num_matched > 0)
        return connector, manager, req, kv_cache

    def test_without_pages_the_cover_fails_and_prepare_commits_the_capped_prefix(self):
        """A failed cover leaves the allocation, and `prepare_resources` reuses the same-pass answer.

        It retries the grow first and then commits the capped prefix: every whole block of the
        chunk but the last, which it computes.
        """
        connector, manager, req, kv_cache = self._asked(grow_ok=False)

        assert not manager.cover_admission_offer(req)

        assert kv_cache.capacity == 64 and kv_cache.history_length == 0
        assert req.py_ctx_pre_resize_cap is None

        manager._run_kv_connector_hooks(scheduled(req))

        assert (req.context_current_position, req.context_chunk_size) == (32, 32)
        assert connector.commits == [(0, 32, True)]
        assert connector.queries == [(0, 0)]
        assert kv_cache.resize_calls == [(192, None), (192, 128), (64, 32)]

    @pytest.mark.parametrize("num_matched", [0, 32])
    def test_a_miss_or_an_offer_inside_the_chunk_needs_no_pages(self, num_matched):
        _, manager, req, kv_cache = self._asked(num_matched=num_matched, grow_ok=False)
        assert manager.cover_admission_offer(req)
        assert kv_cache.resize_calls == []

    def test_an_answer_from_an_earlier_pass_is_not_covered(self):
        _, manager, req, kv_cache = self._asked(grow_ok=False)
        manager.begin_connector_admission_pass()
        assert manager.cover_admission_offer(req)
        assert kv_cache.resize_calls == []

    def test_the_target_matches_the_prepare_time_grow(self):
        """Extra KV tokens and, on a final chunk, draft tokens: the prepare-time resize must not grow again."""
        connector = FakeConnectorManager(num_matched=192, load_async=True)
        connector.admission_query_capable = True
        manager = make_manager(connector, num_extra_kv_tokens=3)
        req = FakeRequest()
        req.py_draft_tokens = [0, 0]
        req.context_chunk_size = 64
        kv_cache = FakeKvCache(committed=0, capacity=67)
        manager.kv_cache_map[req.py_request_id] = kv_cache
        manager.begin_connector_admission_pass()
        assert manager.query_connector_at_admission(req)

        assert manager.cover_admission_offer(req)
        # Offer 192 shifts the 64-token chunk to the prompt end: 256 + 3 extra + 2 draft.
        assert kv_cache.capacity == PROMPT_LEN + 5

        manager._run_kv_connector_hooks(scheduled(req))
        assert [capacity for capacity, _ in kv_cache.resize_calls] == [PROMPT_LEN + 5] * 2
        assert req.context_current_position == 192 and req.context_chunk_size == 64

    def test_a_revert_undoes_the_admission_grow(self):
        _, manager, req, kv_cache = self._asked()
        assert manager.cover_admission_offer(req)
        assert manager.revert_allocate_context(req)
        assert kv_cache.capacity == 64

    def test_a_backed_off_offer_at_the_chunk_end_needs_no_pages(self):
        """The cover trims the offer as prepare_resources does.

        An offer of 64 ends at the chunk end, but the backoff trims it to the
        block at 32, inside the chunk: nothing shifts, so nothing grows.
        """
        connector, manager, req, kv_cache = self._asked(num_matched=64, backoff=1)

        assert manager.cover_admission_offer(req)
        assert kv_cache.resize_calls == []

        manager._run_kv_connector_hooks(scheduled(req))

        assert (req.context_current_position, req.context_chunk_size) == (32, 32)
        assert kv_cache.capacity == 64
        assert connector.commits == [(0, 32, True)]

    def test_after_a_failed_load_nothing_is_booked_or_served(self):
        """Both sites zero an offer for a request whose earlier load failed."""
        connector, manager, req, kv_cache = self._asked(num_matched=128)
        req.py_connector_load_failed = True

        assert manager.cover_admission_offer(req)
        assert kv_cache.resize_calls == []

        manager._run_kv_connector_hooks(scheduled(req))

        assert req.context_current_position == 0
        assert kv_cache.capacity == 64
        # The asynchronous load is still awaited, so its flag passes through.
        assert connector.commits == [(0, 0, True)]

    def test_a_backed_off_shift_books_the_prepare_time_capacity(self):
        """Offer 128 trims to 96, so the shifted window is [96, 160), not [128, 192)."""
        connector, manager, req, kv_cache = self._asked(num_matched=128, backoff=1)

        assert manager.cover_admission_offer(req)
        assert kv_cache.resize_calls == [(160, None)]

        manager._run_kv_connector_hooks(scheduled(req))

        assert kv_cache.resize_calls == [(160, None), (160, 96)]
        assert (req.context_current_position, req.context_chunk_size) == (96, 64)
        assert connector.commits == [(0, 96, True)]

    @pytest.mark.parametrize("layout", ["swa_scratch_reuse", "windowed_layer_group"])
    def test_swa_layouts_leave_the_shift_to_prepare(self, layout):
        """Neither SWA layout grows at admission.

        Under SWA scratch reuse a grow past the cursor would be replayed exactly
        as a pre-grown chunk. A sliding-window layer group would need a page per
        block of the offer before its history moves at prepare time. A failed
        grow at prepare time takes the capped fallback that
        TestChunkedBeyondTheChunk covers.
        """
        connector, manager, req, kv_cache = self._asked(
            scratch_reuse=layout == "swa_scratch_reuse",
            windowed=layout == "windowed_layer_group",
        )

        assert manager.cover_admission_offer(req)
        assert kv_cache.resize_calls == []
        assert req.py_ctx_pre_resize_cap is None

        manager._run_kv_connector_hooks(scheduled(req))

        # As in TestChunkedBeyondTheChunk: the window shifts at prepare time.
        assert (req.context_current_position, req.context_chunk_size) == (128, 64)
        assert kv_cache.capacity == 192
        assert connector.commits == [(0, 128, True)]


def test_disagg_metadata_build_keeps_pending_context_reservation() -> None:
    manager, connector, req, cache = TestPrefixReservations.prepare()
    assert manager.resize_context(req, 32)
    manager.report_batch_to_connector(scheduled(), finalize_prefix_reservations=False)
    assert connector.get_prefix_reservation(req) is not None
    assert connector.releases == []
    assert not cache.closed


def test_final_admission_rejects_an_invalid_local_allocation() -> None:
    manager, connector, req, cache = TestPrefixReservations.prepare()
    assert manager.resize_context(req, 32)
    req.context_chunk_size = 32
    cache.history_length = 0
    with pytest.raises(RuntimeError, match="no allocation for its reserved KV prefix"):
        manager.report_batch_to_connector(scheduled(req))
    assert connector.accepted == []
    assert connector.get_prefix_reservation(req) is not None
    assert req.py_served_prefix_end == 0
    manager.release_unused_connector_reservations(set())
    assert connector.releases == [(1, 0, 64)]
