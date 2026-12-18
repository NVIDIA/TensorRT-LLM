# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KV connector prefix against a *real* cache manager.

``test_kv_connector_v2_prefix.py`` drives the same code against a stub cache.
That is what makes it fast and exhaustive, and it is the right place for the
arithmetic and the ask-once rules -- but a stub cannot show that a real
``_KVCache`` survives the sequence: that ``resize`` finds real pages for the
offered prefix, that ``history_length`` really moves, that the grow the chunked
path needs succeeds against real pools, and that the page slots handed to the
connector are distinct and real.

The engine-level suite cannot show the scheduling-order claims either, because
whether a request is dropped after being prepared depends on which pass it
reaches the scheduler in -- a race. Preparation and delivery are therefore
driven directly here: ``prepare_context`` plus ``resize_context`` is one
scheduling pass, and ``prepare_resources`` is the batch actually running.

These tests allocate device memory pools.
"""

import gc
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm
import tensorrt_llm.bindings
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import valid_page_slots
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX, AttnLifeCycle

DataType = tensorrt_llm.bindings.DataType
CacheType = tensorrt_llm.bindings.internal.batch_manager.CacheType

# These build a real manager, which allocates device pools. The directory is
# listed in the GPU-less l0_cpu stage, so the requirement is declared rather
# than left to fail at `torch.cuda.init()`.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="allocates real KV cache pools"
)

TOKENS_PER_BLOCK = 32
PROMPT_LEN = 96
OFFER_TOKENS = 32


class FakeConnectorManager:
    """Records what the prefix path tells the connector, in order."""

    def __init__(self, num_matched=OFFER_TOKENS, load_async=False):
        self.prefix_reservations_enabled = False
        self.capacity_only = False
        self.reservations = {}
        self.reservation_requests = {}
        self.next_reservation_id = 1
        self.releases = []
        self.accepted = []
        self.dispatched = set()
        self.num_matched = num_matched
        self.load_async = load_async
        self.queries = []
        self.commits = []
        self.allocs = []
        self.allocs_by_group = []
        self.forgotten = []
        self.offers = {}  # request id -> its own num_matched (default: num_matched)

    def reserve_prefix(self, request: LlmRequest, local_end: int) -> SimpleNamespace | None:
        if request.request_id in self.reservations:
            return self.reservations[request.request_id]
        self.queries.append((request.request_id, local_end))
        num_matched = self.offers.get(request.request_id, self.num_matched)
        if not num_matched:
            return None
        reservation = SimpleNamespace(
            reservation_id=self.next_reservation_id,
            request_id=request.request_id,
            start=local_end,
            end=local_end + num_matched,
            is_async=self.load_async,
        )
        self.next_reservation_id += 1
        self.reservations[request.request_id] = reservation
        self.reservation_requests[request.request_id] = request
        return reservation

    def get_prefix_reservation(self, request: LlmRequest) -> SimpleNamespace | None:
        return self.reservations.get(request.request_id)

    def trim_prefix_reservation(self, request: LlmRequest, start: int, end: int) -> SimpleNamespace:
        reservation = self.reservations[request.request_id]
        if reservation.start < start:
            self.releases.append((reservation.reservation_id, reservation.start, start))
        if end < reservation.end:
            self.releases.append((reservation.reservation_id, end, reservation.end))
        reservation.start, reservation.end = start, end
        return reservation

    def release_prefix_reservation(self, request: LlmRequest) -> None:
        reservation = self.reservations.pop(request.request_id, None)
        self.reservation_requests.pop(request.request_id, None)
        if reservation is not None:
            self.releases.append((reservation.reservation_id, reservation.start, reservation.end))

    def pending_prefix_requests(self) -> list[LlmRequest]:
        return list(self.reservation_requests.values())

    def accept_prefix_load(
        self, request: LlmRequest, start: int, end: int, block_ids_by_layer_group: list[list[int]]
    ) -> None:
        reservation = self.reservations.pop(request.request_id)
        self.reservation_requests.pop(request.request_id)
        self.accepted.append((reservation, block_ids_by_layer_group))
        request.py_num_connector_matched_tokens = end - start

    def release_unstarted_prefix_loads(self, request: LlmRequest) -> None:
        self.accepted = [
            entry
            for entry in self.accepted
            if entry[0].request_id != request.request_id or request.request_id in self.dispatched
        ]

    def has_pending_load(self, request: LlmRequest) -> bool:
        return any(entry[0].request_id == request.request_id for entry in self.accepted)

    def query_num_new_matched_tokens(self, request, num_computed_tokens):
        self.queries.append((request.py_request_id, num_computed_tokens))
        return self.num_matched, self.load_async

    def commit_new_matched_tokens(self, request, num_tokens, load_kv_async):
        self.commits.append((request.py_request_id, num_tokens, load_kv_async))
        request.py_num_connector_matched_tokens = num_tokens

    def should_add_sequence(self, request):
        return True

    def reset_request_state(self, request):
        self.forgotten.append(request.py_request_id)

    def update_state_after_alloc(self, request, block_ids, by_layer_group=None):
        self.allocs.append((request.py_request_id, list(block_ids)))
        self.allocs_by_group.append(
            (
                request.py_request_id,
                None if by_layer_group is None else [list(g) for g in by_layer_group],
            )
        )

    def build_scheduler_output(self, scheduled_batch, kv_cache_manager):
        pass

    def num_async_prefix_loads(self):
        return sum(1 for reservation, _ in self.accepted if reservation.is_async)

    def park_early_prefix_load(self, request):
        if not any(r.request_id == request.request_id and r.is_async for r, _ in self.accepted):
            return False
        request.state = tensorrt_llm.bindings.LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        return True


def make_manager(connector, **overrides):
    kwargs = dict(
        kv_cache_config=KvCacheConfig(max_tokens=2048, enable_block_reuse=True),
        kv_cache_type=CacheType.SELF,
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=256,
        max_batch_size=4,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.HALF,
        vocab_size=32000,
        kv_connector_manager=connector,
    )
    kwargs.update(overrides)
    return KVCacheManagerV2(**kwargs)


def make_request(request_id=1, prompt_len=PROMPT_LEN):
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=4,
        input_tokens=list(range(prompt_len)),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def schedule(manager, request, num_tokens=None):
    """One scheduling pass: prepare the cache and size it for the chunk."""
    assert manager.prepare_context(request)
    if num_tokens is None:
        num_tokens = request.context_remaining_length
    return manager.resize_context(request, num_tokens)


def run(manager, *requests):
    """One ``prepare_resources``, i.e. the requests reached the final batch."""
    batch = ScheduledRequests()
    for request in requests:
        batch.append_context_request(request)
    manager.prepare_resources(batch)
    return batch


@pytest.fixture
def connector():
    return FakeConnectorManager()


@pytest.fixture
def manager(connector):
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    mgr = make_manager(connector)
    yield mgr
    mgr.shutdown()
    del mgr
    gc.collect()
    torch.cuda.empty_cache()


def test_a_request_dropped_before_the_batch_is_never_asked(manager, connector):
    """The whole point of asking in ``prepare_resources``.

    A request can be prepared and sized and then lose the token budget, fail
    multimodal alignment, or be dropped when the batch cannot be queued. None
    of that can strand an offer, because the query comes after all of it.
    """
    request = make_request()

    assert schedule(manager, request)

    assert connector.queries == []
    assert connector.commits == []
    assert request.context_current_position == 0


def test_offer_is_backed_by_real_pages(manager, connector):
    """Read capacity, history and page slots back off the cache the forward
    pass would use -- the difference between "resize was called correctly" and
    "the offered prefix is resident"."""
    request = make_request()
    assert schedule(manager, request)

    run(manager, request)

    kv_cache = manager.kv_cache_map[request.py_request_id]
    assert request.context_current_position == OFFER_TOKENS
    assert kv_cache.history_length == OFFER_TOKENS
    assert kv_cache.capacity >= PROMPT_LEN
    assert kv_cache.is_active

    assert connector.commits == [(request.py_request_id, OFFER_TOKENS, False)]
    assert len(connector.allocs) == 1

    _, page_indices = connector.allocs[0]
    assert len(page_indices) >= PROMPT_LEN // TOKENS_PER_BLOCK
    assert all(index != BAD_PAGE_INDEX for index in page_indices)
    assert len(set(page_indices)) == len(page_indices)


def test_a_served_cache_is_allocated_off_the_execution_stream(connector):
    """The fence waits for the allocation, not for the execution stream."""
    torch.cuda.init()
    execution_stream = torch.cuda.Stream()
    manager = make_manager(connector, execution_stream=execution_stream)
    try:
        request = make_request()
        assert schedule(manager, request)
        kv_cache = manager.kv_cache_map[request.py_request_id]
        assert kv_cache.cuda_stream == manager._allocation_stream.cuda_stream

        batch = run(manager, request)
        manager.report_batch_to_connector(batch)
        assert kv_cache.cuda_stream == execution_stream.cuda_stream

        with torch.cuda.stream(execution_stream):
            torch.cuda._sleep(1 << 31)
            forward_done = torch.cuda.Event()
            forward_done.record(execution_stream)
        manager.wait_allocation_fences([request.py_request_id])
        assert not forward_done.query(), "the fence waited for the execution stream"
        execution_stream.synchronize()
    finally:
        manager.shutdown()


def test_the_unchunked_path_allocates_nothing_for_the_prefix(manager, connector):
    """``resize_context`` already covered the whole prompt, so honouring the
    offer only moves the request's start."""
    request = make_request()
    assert schedule(manager, request)
    kv_cache = manager.kv_cache_map[request.py_request_id]
    before = kv_cache.capacity

    run(manager, request)

    assert kv_cache.capacity == before
    assert request.context_current_position + request.context_chunk_size == PROMPT_LEN


def test_a_chunked_offer_beyond_the_chunk_grows_and_shifts(manager, connector):
    """Chunked prefill keeps its per-chunk allocation, so an offer past the
    chunk has to grow the cache before it can be honoured."""
    connector.num_matched = 64
    request = make_request()
    request.context_chunk_size = TOKENS_PER_BLOCK
    assert schedule(manager, request, num_tokens=TOKENS_PER_BLOCK)
    kv_cache = manager.kv_cache_map[request.py_request_id]
    assert kv_cache.capacity < 64 + TOKENS_PER_BLOCK

    run(manager, request)

    assert request.context_current_position == 64
    assert request.context_chunk_size == TOKENS_PER_BLOCK
    assert kv_cache.capacity >= 64 + TOKENS_PER_BLOCK
    assert kv_cache.history_length == 64
    assert connector.commits == [(request.py_request_id, 64, False)]


def test_a_second_pass_reports_one_allocation(manager, connector):
    """An asynchronously loaded request re-enters on its first context chunk,
    with the same pages and nothing left to load."""
    request = make_request()
    assert schedule(manager, request)

    run(manager, request)
    run(manager, request)

    assert len(connector.queries) == 1
    assert len(connector.commits) == 1
    assert len(connector.allocs) == 1


def test_a_served_prefix_survives_the_scheduling_pass_that_brings_it_back(manager, connector):
    """Two ``run`` calls are not the re-entry.

    An asynchronous load parks the request, and the scheduler calls
    ``prepare_context`` again when it returns -- that is where the cursor is
    settled, from a commit depth that describes the local match alone.
    """
    connector.load_async = True
    request = make_request()
    assert schedule(manager, request)
    run(manager, request)
    served = request.context_current_position
    assert served > 0, "the serve must have moved the position"

    assert schedule(manager, request)

    assert request.context_current_position == served
    assert request.context_current_position + request.context_chunk_size == request.prompt_len

    kv_cache = manager.kv_cache_map[request.py_request_id]
    assert kv_cache.history_length == served
    assert kv_cache.num_committed_tokens < served, (
        "held but not committed -- which is why the cursor needs a floor"
    )


def test_freeing_the_allocation_makes_the_request_askable_again(manager, connector):
    """A destructive pause replays the sequence add and with it the query,
    because the pages the first answer described are gone."""
    request = make_request()
    assert schedule(manager, request)
    run(manager, request)
    manager.free_resources(request)

    # Everything keyed to the dead allocation goes with it: the ask memo, and
    # the scheduler-output deltas whose block ids describe pages that no longer
    # exist. Leaving the latter is D1, which reports the replay as a cached
    # request a `new_requests`-only connector never loads for.
    assert connector.forgotten == [request.py_request_id]

    request.reset_for_recompute(PROMPT_LEN)
    assert schedule(manager, request)
    run(manager, request)

    assert len(connector.queries) == 2


# ---------------------------------------------------------------------------
# Variable sliding-window attention.
#
# Two distinct windows over two layers give two layer groups, which is the only
# shape where the per-layer-group callbacks are reachable and the only shape
# where `_stale_block_range` has to pick a window rather than being handed the
# one there is. VSWA_PROMPT_LEN and VSWA_OFFER are sized so the offered prefix
# straddles the sliding window's edge: some block ordinals fall out of window
# and some stay live, in the same request.
# ---------------------------------------------------------------------------

VSWA_WINDOW = 64
VSWA_MAX_SEQ_LEN = 256
VSWA_PROMPT_LEN = 160
VSWA_OFFER = 128


def make_vswa_manager(connector, **overrides):
    return make_manager(
        connector,
        kv_cache_config=KvCacheConfig(
            max_tokens=2048,
            enable_block_reuse=True,
            # Layer 0 slides, layer 1 is full attention: an entry equal to
            # max_seq_len normalizes to None.
            max_attention_window=[VSWA_WINDOW, VSWA_MAX_SEQ_LEN],
        ),
        max_seq_len=VSWA_MAX_SEQ_LEN,
        **overrides,
    )


@pytest.fixture
def vswa_connector():
    return FakeConnectorManager(num_matched=VSWA_OFFER)


@pytest.fixture
def vswa_manager(vswa_connector):
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    mgr = make_vswa_manager(vswa_connector)
    yield mgr
    mgr.shutdown()
    del mgr
    gc.collect()
    torch.cuda.empty_cache()


def _sliding_and_full(manager):
    """Layer group ids of the sliding and the full-attention group."""
    windows = [lc.window_size for lc in manager._life_cycle_by_layer_group()]
    assert len(windows) == 2, f"expected two layer groups, got {windows}"
    return windows.index(VSWA_WINDOW), windows.index(None)


def test_window_size_is_read_per_layer_group(vswa_manager):
    """Each group carries its own life cycle, and the pair is not interchangeable.

    Everything downstream -- the masking boundary, what a connector is offered
    to save -- is derived from this list by index, so an off-by-one here is
    silent and total.
    """
    life_cycles = vswa_manager._life_cycle_by_layer_group()
    windows = [lc.window_size for lc in life_cycles]

    assert len(windows) == 2
    assert sorted(windows, key=lambda w: (w is None, w)) == [VSWA_WINDOW, None]

    layers = vswa_manager.kv_cache_manager_py_config.layers
    for layer_group_id, local_layer_ids in enumerate(vswa_manager.impl.layer_grouping):
        for local_layer_id in local_layer_ids:
            assert windows[layer_group_id] == layers[int(local_layer_id)].window_size


def test_stale_block_range_uses_each_group_s_own_window(vswa_manager):
    """The full-attention group must never be masked, whatever the history.

    Computed here from the window rather than copied from the implementation:
    a test that reuses `_stale_block_range` to predict `_stale_block_range`
    cannot catch a wrong window being selected for the group.
    """
    sliding, full = _sliding_and_full(vswa_manager)
    tokens_per_block = vswa_manager.tokens_per_block

    for history_length in (0, 32, 64, 96, 128, 200):
        expected_end = max(0, (history_length + 1 - VSWA_WINDOW) // tokens_per_block)
        assert vswa_manager._stale_block_range(sliding, history_length) == (0, expected_end)
        assert vswa_manager._stale_block_range(full, history_length) == (0, 0), (
            "a full-attention group has no stale range; masking it would hide "
            "pages the connector is entitled to save"
        )


def test_attention_sinks_are_never_masked(vswa_manager: KVCacheManagerV2) -> None:
    """Sink blocks stay live below the window, so they must not be masked.

    The stale range starts at `num_sink_blocks`, not at 0. Attention reads the
    sink positions on every step however far they fall behind the window, so a
    connector handed `BAD_PAGE_INDEX` for them would neither save nor restore
    KV the model goes on to read.

    Both `AttentionLayerConfig` construction sites pass `num_sink_tokens=None`
    today, so the life cycle is substituted here rather than configured. This
    pins the masking loop's use of the range's lower bound, which is the part
    that would silently do the wrong thing once sinks are wired up.
    """
    sliding, full = _sliding_and_full(vswa_manager)
    tokens_per_block = vswa_manager.tokens_per_block
    # Keep one stale non-sink block so the masking assertion is exercised.
    num_sink_tokens = tokens_per_block

    life_cycles = list(vswa_manager._life_cycle_by_layer_group())
    life_cycles[sliding] = AttnLifeCycle.make(VSWA_WINDOW, num_sink_tokens, tokens_per_block)
    vswa_manager._connector_life_cycle_by_group = life_cycles

    request = make_request(prompt_len=VSWA_PROMPT_LEN)
    assert schedule(vswa_manager, request)
    run(vswa_manager, request)

    by_group = vswa_manager.get_page_indices_by_layer_group(request)
    num_sink_blocks = num_sink_tokens // tokens_per_block
    stale_end = max(0, (VSWA_OFFER + 1 - VSWA_WINDOW) // tokens_per_block)
    assert num_sink_blocks < stale_end, (
        f"test sizes put the sinks outside the stale range "
        f"(sinks={num_sink_blocks}, stale_end={stale_end}), so nothing is proven"
    )

    assert all(index != BAD_PAGE_INDEX for index in by_group[sliding][:num_sink_blocks]), (
        f"a sink block was masked: {by_group[sliding]}"
    )
    assert all(index == BAD_PAGE_INDEX for index in by_group[sliding][num_sink_blocks:stale_end]), (
        f"a block the window has passed was reported as a page: {by_group[sliding]}"
    )
    assert all(index != BAD_PAGE_INDEX for index in by_group[full]), (
        f"the full-attention group must keep every block: {by_group[full]}"
    )


def test_page_indices_mask_only_the_group_whose_window_passed(vswa_manager, vswa_connector):
    """The mask is per group, in place, and against real pages.

    The offered prefix straddles the sliding window's edge, so the same request
    has out-of-window ordinals in one group and live pages at those same
    ordinals in the other. That is the case a single flat block-id list cannot
    describe, and the case a `-1`-blind connector corrupts.
    """
    request = make_request(prompt_len=VSWA_PROMPT_LEN)
    assert schedule(vswa_manager, request)
    run(vswa_manager, request)

    kv_cache = vswa_manager.kv_cache_map[request.py_request_id]
    assert kv_cache.history_length == VSWA_OFFER, (
        "the prefix was not honoured in full, so the masking boundary below "
        "is not the one this test was sized for"
    )

    by_group = vswa_manager.get_page_indices_by_layer_group(request)
    assert len(by_group) == 2

    sliding, full = _sliding_and_full(vswa_manager)
    tokens_per_block = vswa_manager.tokens_per_block
    stale_end = max(0, (VSWA_OFFER + 1 - VSWA_WINDOW) // tokens_per_block)
    assert 0 < stale_end < len(by_group[sliding]), (
        f"test sizes no longer split the request across the window edge "
        f"(stale_end={stale_end}, blocks={len(by_group[sliding])})"
    )

    # Ordinals stay positionally aligned across groups, which is what makes an
    # append-delta over successive calls valid.
    assert len(by_group[sliding]) == len(by_group[full])

    assert all(index == BAD_PAGE_INDEX for index in by_group[sliding][:stale_end]), (
        f"a block the sliding window has passed was reported as a page: {by_group[sliding]}"
    )
    live = by_group[sliding][stale_end:]
    assert all(index != BAD_PAGE_INDEX for index in live), (
        f"an in-window block was reported with no page: {by_group[sliding]}"
    )
    assert len(set(live)) == len(live), f"page slots are not distinct: {live}"

    assert all(index != BAD_PAGE_INDEX for index in by_group[full]), (
        f"the full-attention group must keep every block: {by_group[full]}"
    )
    assert len(set(by_group[full])) == len(by_group[full])

    # The pair is not the same list read twice: at the masked ordinals one
    # group has pages and the other does not.
    assert by_group[sliding] != by_group[full]


def test_alloc_is_reported_per_layer_group_and_the_flat_list_is_empty(vswa_manager, vswa_connector):
    """A page index is scoped to a group, so the flat list must be withheld.

    Reporting group 0's indices as `block_ids` would look right to a connector
    that never checks, and address the wrong pool for every layer outside that
    group.
    """
    request = make_request(prompt_len=VSWA_PROMPT_LEN)
    assert schedule(vswa_manager, request)
    run(vswa_manager, request)

    assert len(vswa_connector.allocs) == 1
    _, flat = vswa_connector.allocs[0]
    assert flat == [], "the flat block-id list must be empty with several layer groups"

    assert len(vswa_connector.allocs_by_group) == 1
    _, by_group = vswa_connector.allocs_by_group[0]
    assert len(by_group) == 2
    assert by_group == vswa_manager.get_page_indices_by_layer_group(request)


def test_a_released_request_still_reports_one_list_per_layer_group(vswa_manager):
    """A released allocation reads back as empty lists, not as no groups at all.

    The connector callbacks are routed by this outer length, so collapsing a
    released request to `[]` sends it to the flat form, which a connector
    written for VSWA does not define.
    """
    request = make_request(prompt_len=VSWA_PROMPT_LEN)
    assert schedule(vswa_manager, request)
    run(vswa_manager, request)

    num_groups = len(vswa_manager.impl.layer_grouping)
    assert num_groups == 2, "the fixture must keep two windows for this to mean anything"
    assert len(vswa_manager.get_page_indices_by_layer_group(request)) == num_groups

    vswa_manager.free_resources(request)

    assert vswa_manager.get_page_indices_by_layer_group(request) == [[], []]


def test_a_single_window_still_reports_the_flat_list(connector):
    """Sibling check: the same code path with one group keeps the flat shape.

    Withholding the flat list is conditional on the group count, so the
    single-group arm has to be pinned here or a change to that condition
    breaks every existing connector without failing a VSWA test.
    """
    torch.cuda.init()
    mgr = make_manager(connector)
    try:
        request = make_request()
        assert schedule(mgr, request)
        run(mgr, request)

        assert len(connector.allocs) == 1
        _, flat = connector.allocs[0]
        assert flat, "a single-group cache must still report the flat block ids"

        _, by_group = connector.allocs_by_group[0]
        assert len(by_group) == 1
        assert by_group[0] == flat
    finally:
        mgr.shutdown()
        del mgr
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# One sliding window across every layer: a single layer group that still
# reports the flat list, which is the arm `reject_flat_only_scheduler` lets
# through and the only one where that list can carry a sentinel.
# ---------------------------------------------------------------------------


def make_swa_manager(connector, **overrides):
    return make_manager(
        connector,
        kv_cache_config=KvCacheConfig(
            max_tokens=2048,
            enable_block_reuse=True,
            # One window for every layer: one life cycle, so one layer group.
            max_attention_window=[VSWA_WINDOW],
        ),
        max_seq_len=VSWA_MAX_SEQ_LEN,
        **overrides,
    )


def test_a_sliding_single_group_reports_sentinels_in_the_flat_list():
    """The flat list is still reported, and it carries sentinels.

    Blocks the window has passed are held in place as ``BAD_PAGE_INDEX`` so the
    ordinals stay aligned, which means a connector has to filter -- that is
    what `valid_page_slots` is for.
    """
    torch.cuda.init()
    connector = FakeConnectorManager(num_matched=VSWA_OFFER)
    mgr = make_swa_manager(connector)
    try:
        request = make_request(prompt_len=VSWA_PROMPT_LEN)
        assert schedule(mgr, request)
        run(mgr, request)

        assert len(mgr.impl.layer_grouping) == 1, "one window is one layer group"
        _, flat = connector.allocs[0]
        assert flat, "a single-group cache must still report the flat block ids"

        stale_beg, stale_end = mgr._stale_block_range(0, request.context_current_position)
        assert stale_end > stale_beg, "the window must have passed a block for this to bite"
        assert BAD_PAGE_INDEX in flat
        live = [ordinal for ordinal, _ in valid_page_slots(flat)]
        assert all(ordinal < stale_beg or ordinal >= stale_end for ordinal in live)
    finally:
        mgr.shutdown()
        del mgr
        gc.collect()
        torch.cuda.empty_cache()


def test_a_served_prefix_survives_re_entry_under_a_sliding_window():
    """Here the rewind is not only wasted work.

    ``_resize_for_connector_prefix`` sets the cache's ``history_length`` to the
    served end, and raising history unlocks the blocks the window has passed. A
    cursor settled below that end points the forward pass at ordinals whose
    pages are gone.
    """
    torch.cuda.init()
    connector = FakeConnectorManager(num_matched=VSWA_OFFER, load_async=True)
    mgr = make_swa_manager(connector)
    try:
        request = make_request(prompt_len=VSWA_PROMPT_LEN)
        assert schedule(mgr, request)
        run(mgr, request)
        served = request.context_current_position
        stale_beg, stale_end = mgr._stale_block_range(0, served)
        assert stale_end > stale_beg, "the window must have passed a block for this to bite"

        assert schedule(mgr, request)

        assert request.context_current_position == served
        indices = mgr.get_page_indices_by_layer_group(request)[0]
        first = request.context_current_position // TOKENS_PER_BLOCK
        last = (
            request.context_current_position + request.context_chunk_size - 1
        ) // TOKENS_PER_BLOCK
        assert all(indices[ordinal] != BAD_PAGE_INDEX for ordinal in range(first, last + 1)), (
            "the forward pass must not be pointed at a block the window has released"
        )
    finally:
        mgr.shutdown()
        del mgr
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.parametrize("preallocated", [False, True])
def test_rejected_connector_candidate_releases_and_rewinds(
    manager: KVCacheManagerV2, connector: FakeConnectorManager, preallocated: bool
) -> None:
    request = make_request()
    if preallocated:
        assert schedule(manager, request)
    connector.prefix_reservations_enabled = True
    assert schedule(manager, request)
    cache = manager.kv_cache_map[request.request_id]
    assert cache.history_length == OFFER_TOKENS
    if preallocated:
        assert request.py_ctx_pre_resize_cap is None
    assert connector.accepted == []

    manager.release_unused_connector_reservations(set())

    assert request.request_id not in manager.kv_cache_map
    assert connector.releases == [(1, 0, OFFER_TOKENS)]
    assert request.context_current_position == 0
    assert request.prepopulated_prompt_len == 0
    assert request.context_chunk_size == PROMPT_LEN
    assert request.py_connector_served_position == 0
    assert schedule(manager, request)
    assert connector.get_prefix_reservation(request).reservation_id == 2
    assert connector.queries == [(request.request_id, 0), (request.request_id, 0)]


def test_token_budget_rejection_releases_real_cache(
    manager: KVCacheManagerV2, connector: FakeConnectorManager
) -> None:
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
    from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy

    connector.prefix_reservations_enabled = True
    request = make_request()
    scheduler = KVCacheV2Scheduler(
        max_batch_size=4,
        max_num_tokens=32,
        kv_cache_manager=manager,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
    )

    output = scheduler.schedule_request([request], set())

    assert output.context_requests == []
    assert request.request_id not in manager.kv_cache_map
    assert connector.releases == [(1, 0, OFFER_TOKENS)]
    assert request.context_current_position == 0
    assert connector.accepted == []


def test_reserved_prefix_tracks_range_and_allocation(
    manager: KVCacheManagerV2, connector: FakeConnectorManager
) -> None:
    from tensorrt_llm._torch.pyexecutor.llm_request import rewind_context_after_cache_drop

    connector.prefix_reservations_enabled = True
    connector.num_matched = PROMPT_LEN
    request = make_request()
    assert schedule(manager, request)
    batch = run(manager, request)
    assert connector.accepted == []
    manager.report_batch_to_connector(batch)
    first, first_groups = connector.accepted[0]
    assert (first.start, first.end) == (0, 64)
    assert connector.releases == [(first.reservation_id, 64, PROMPT_LEN)]
    assert all(slot >= 0 for _, slot in valid_page_slots(first_groups[0]))
    assert len(first_groups[0]) == 3

    manager.free_resources(request)
    rewind_context_after_cache_drop(request, TOKENS_PER_BLOCK)
    assert schedule(manager, request)
    manager.report_batch_to_connector(run(manager, request))

    replay, replay_groups = connector.accepted[0]
    assert replay.reservation_id != first.reservation_id
    assert (replay.start, replay.end) == (first.start, first.end)
    assert len(replay_groups[0]) == 3
    assert connector.queries == [(request.request_id, 0), (request.request_id, 0)]
    assert len(connector.allocs) == 2


def test_dispatched_load_retains_real_destination_pages(
    manager: KVCacheManagerV2, connector: FakeConnectorManager
) -> None:
    connector.prefix_reservations_enabled = True
    connector.load_async = True
    request = make_request()
    assert schedule(manager, request)
    manager.report_batch_to_connector(run(manager, request))
    connector.dispatched.add(request.request_id)
    pages_before = manager.get_page_indices_by_layer_group(request)

    with pytest.raises(RuntimeError, match="while request .* is loading"):
        manager.free_resources(request)

    other = make_request(request_id=2)
    assert schedule(manager, other)
    pages_after = manager.get_page_indices_by_layer_group(request)
    other_pages = manager.get_page_indices_by_layer_group(other)
    assert pages_after == pages_before
    for held, allocated in zip(pages_before, other_pages):
        assert {slot for _, slot in valid_page_slots(held)}.isdisjoint(
            slot for _, slot in valid_page_slots(allocated)
        )
    assert manager.kv_cache_map[request.request_id].is_active


def test_reserved_vswa_prefix_reports_live_group_ordinals(
    vswa_manager: KVCacheManagerV2, vswa_connector: FakeConnectorManager
) -> None:
    vswa_connector.prefix_reservations_enabled = True
    request = make_request(prompt_len=VSWA_PROMPT_LEN)
    assert schedule(vswa_manager, request)
    vswa_manager.report_batch_to_connector(run(vswa_manager, request))
    reservation, groups = vswa_connector.accepted[0]
    sliding, full = _sliding_and_full(vswa_manager)
    assert (reservation.start, reservation.end) == (0, VSWA_OFFER)
    assert len(groups[sliding]) == len(groups[full]) == VSWA_PROMPT_LEN // TOKENS_PER_BLOCK
    stale_end = (VSWA_OFFER + 1 - VSWA_WINDOW) // TOKENS_PER_BLOCK
    assert groups[sliding][:stale_end] == [BAD_PAGE_INDEX] * stale_end
    assert all(slot >= 0 for slot in groups[sliding][stale_end:])
    assert all(slot >= 0 for slot in groups[full])


def test_real_kv_pressure_rejects_reserved_prefix_without_transmission() -> None:
    connector = FakeConnectorManager(num_matched=64)
    connector.prefix_reservations_enabled = True
    manager = make_manager(
        connector,
        kv_cache_config=KvCacheConfig(max_tokens=64, enable_block_reuse=True),
    )
    blocker = None
    try:
        available_blocks = manager.get_num_free_blocks()
        assert available_blocks > 0
        request = make_request()
        assert manager.prepare_context(request)
        assert request.context_current_position == 64

        # Preparation can already hold pages. Fill the remaining pool until
        # the allocator refuses another block, preserving those real holds.
        blocker = manager.impl.create_kv_cache()
        assert blocker.resume(manager._stream.cuda_stream)
        for num_blocks in range(1, available_blocks + 2):
            if not blocker.resize(num_blocks * TOKENS_PER_BLOCK):
                break
        else:
            pytest.fail("The blocker did not exhaust the resolved KV pool")
        assert blocker.capacity > 0

        assert not manager.resize_context(request, 32)
        assert blocker.is_active
        assert connector.accepted == []
        assert connector.releases == [(1, 0, 64)]
        assert request.request_id not in manager.kv_cache_map
        assert request.context_current_position == 0
    finally:
        if blocker is not None:
            blocker.close()
        manager.shutdown()


# ---------------------------------------------------------------------------
# `get_page_indices_by_layer_group` masks the stale ordinals with one
# slice assignment (`_mask_stale_ordinals`). On real pages, its output must be
# the per-ordinal loop's, entry for entry and type for type, for the ranges the
# window names and for any other range a life cycle could return.
# ---------------------------------------------------------------------------


def _page_indices_by_layer_group_loop(manager, request):
    """The earlier `get_page_indices_by_layer_group`, verbatim: the reference."""
    kv_cache = manager.kv_cache_map.get(request.py_request_id)
    if kv_cache is None:
        return [[] for _ in range(len(manager.impl.layer_grouping))]
    history_length = kv_cache.history_length
    by_group = []
    for layer_group_id in range(len(manager.impl.layer_grouping)):
        indices = list(kv_cache.get_aggregated_page_indices(layer_group_id, valid_only=False))
        stale_start, stale_end = manager._stale_block_range(layer_group_id, history_length)
        for ordinal in range(stale_start, min(stale_end, len(indices))):
            indices[ordinal] = BAD_PAGE_INDEX
        by_group.append(indices)
    return by_group


def _page_indices_outcome(read, manager, request):
    try:
        by_group = read(manager, request)
    except Exception as error:  # noqa: BLE001 - the exception type is part of what must match
        return ("raised", type(error))
    return ("returned", by_group, [[type(i) for i in g] for g in by_group])


def _assert_same_page_indices(manager, request):
    want = _page_indices_outcome(_page_indices_by_layer_group_loop, manager, request)
    got = _page_indices_outcome(type(manager).get_page_indices_by_layer_group, manager, request)
    assert got == want
    return got


@pytest.mark.parametrize("num_matched", [0, 32, 64, 96, 128])
def test_stale_mask_matches_the_per_ordinal_loop_on_real_pages(num_matched):
    torch.cuda.init()
    gc.collect()
    mgr = make_vswa_manager(FakeConnectorManager(num_matched=num_matched))
    try:
        sliding, _full = _sliding_and_full(mgr)
        request = make_request(prompt_len=VSWA_PROMPT_LEN)
        assert schedule(mgr, request)
        batch = run(mgr, request)
        _assert_same_page_indices(mgr, request)

        # The pass commits: history reaches the prompt end, and more ordinals fall out of the window.
        request.move_to_next_context_chunk()
        mgr.update_context_resources(batch)
        history_length = mgr.kv_cache_map[request.py_request_id].history_length
        _, by_group, types = _assert_same_page_indices(mgr, request)
        stale_end = max(0, (history_length + 1 - VSWA_WINDOW) // mgr.tokens_per_block)
        assert 0 < stale_end < len(by_group[sliding]), (
            "the sizes no longer straddle the window edge"
        )
        assert all(i == BAD_PAGE_INDEX for i in by_group[sliding][:stale_end])
        # Exact ints throughout: what lets the connector scheduler copy these lists instead of converting them.
        assert all(t is int for g in types for t in g)

        # Any range a life cycle could name (attention sinks start it above 0), on the same real pages.
        num_blocks = len(by_group[sliding])
        for start in range(-num_blocks - 1, num_blocks + 2):
            for end in range(-2, num_blocks + 3):
                mgr._stale_block_range = lambda _group, _history, s=start, e=end: (s, e)
                _assert_same_page_indices(mgr, request)
        del mgr._stale_block_range
    finally:
        mgr.shutdown()
        del mgr
        gc.collect()
        torch.cuda.empty_cache()


def test_stale_mask_matches_the_per_ordinal_loop_with_sinks(vswa_manager):
    """The sink-carrying life cycle of `test_attention_sinks_are_never_masked`, through both paths."""
    sliding, _full = _sliding_and_full(vswa_manager)
    life_cycles = list(vswa_manager._life_cycle_by_layer_group())
    life_cycles[sliding] = AttnLifeCycle.make(
        VSWA_WINDOW, vswa_manager.tokens_per_block, vswa_manager.tokens_per_block
    )
    vswa_manager._connector_life_cycle_by_group = life_cycles
    request = make_request(prompt_len=VSWA_PROMPT_LEN)
    assert schedule(vswa_manager, request)
    batch = run(vswa_manager, request)
    _, by_group, _ = _assert_same_page_indices(vswa_manager, request)
    assert by_group[sliding][0] != BAD_PAGE_INDEX and BAD_PAGE_INDEX in by_group[sliding]
    request.move_to_next_context_chunk()
    vswa_manager.update_context_resources(batch)
    _assert_same_page_indices(vswa_manager, request)


def test_try_admit_accepts_and_parks_an_async_reserved_prefix(
    manager: KVCacheManagerV2, connector: FakeConnectorManager
) -> None:
    """Right after the claim (as bind-time prefetch does), an asynchronous reservation is accepted against the
    real allocation and the request parks; a later batch without it neither releases nor re-reports it."""
    connector.prefix_reservations_enabled = True
    connector.load_async = True
    connector.num_matched = PROMPT_LEN
    request = make_request()
    assert schedule(manager, request)
    pages = manager.get_page_indices_by_layer_group(request)
    assert manager.try_admit_early_prefix_load(request, 4)
    ((reservation, groups),) = connector.accepted
    assert (reservation.start, reservation.end) == (0, 64)
    assert groups == pages
    assert request.py_connector_allocation_reported
    assert request.py_connector_served_position == 64
    assert (
        request.state == tensorrt_llm.bindings.LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    )
    assert len(connector.allocs) == 1
    releases = list(connector.releases)
    manager.report_batch_to_connector(run(manager))
    assert connector.releases == releases
    assert len(connector.accepted) == 1 and len(connector.allocs) == 1
    assert manager.kv_cache_map[request.request_id].is_active
    assert manager.get_page_indices_by_layer_group(request) == pages


@pytest.mark.parametrize("case", ["sync", "no_offer", "no_slot"])
def test_try_admit_refusal_changes_nothing(
    manager: KVCacheManagerV2, connector: FakeConnectorManager, case: str
) -> None:
    """Refused (False): a synchronous load, no reservation, or the in-flight bound reached; the reservation stays
    pending for the batch path and nothing is reported."""
    connector.prefix_reservations_enabled = True
    connector.load_async = case != "sync"
    connector.num_matched = 0 if case == "no_offer" else PROMPT_LEN
    request = make_request()
    assert schedule(manager, request)
    assert not manager.try_admit_early_prefix_load(request, 0 if case == "no_slot" else 4)
    assert connector.accepted == [] and connector.allocs == []
    assert not request.py_connector_allocation_reported
    assert request.state == tensorrt_llm.bindings.LlmRequestState.CONTEXT_INIT
    if case != "no_offer":
        assert connector.get_prefix_reservation(request) is not None


# ---------------------------------------------------------------------------
# Bind-time pool prefetch (scheduler TRTLLM_SCHED_BIND_PREFETCH): the first pass that sees a first chunk starts its
# asynchronous prefix load before the pass has a budget (claim, reserve, allocate the prefix and one chunk, accept and
# park through try_admit_early_prefix_load), against the real allocator with the page budget on.
# ---------------------------------------------------------------------------


def _distinct(request_id, prompt_len):
    """A prompt sharing no block with any other request of these tests."""
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=4,
        input_tokens=[1000 * request_id + t for t in range(prompt_len)],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def _prefetch_scheduler(manager, max_num_tokens, chunked=False, max_batch_size=4):
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
    from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

    scheduler = KVCacheV2Scheduler(
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        kv_cache_manager=manager,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, TOKENS_PER_BLOCK)
        if chunked
        else None,
        enable_recompute_pause=False,
    )
    scheduler._lockstep_log_s = (
        1e9  # keep the prefetch counters for inspection (no 60-s INFO window)
    )
    return scheduler


@pytest.mark.parametrize("prefetch", [False, True])
def test_bind_prefetch_starts_the_load_before_the_pass(
    manager: KVCacheManagerV2, connector: FakeConnectorManager, monkeypatch, prefetch: bool
) -> None:
    """A: a 96-token prompt with an asynchronous 64-token prefix; C: a 32-token prompt, no offer; budget 64 tokens.
    Without the prefetch A is admitted and charged next to C (it would then park from the batch). With it, A's
    reservation is accepted against its real allocation and A parks before the pass, so only C is scheduled; A holds
    the reserved prefix and one chunk, and takes no started slot."""
    monkeypatch.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "1")  # bind prefetch needs it
    if prefetch:
        monkeypatch.setenv("TRTLLM_SCHED_BIND_PREFETCH", "1")
    else:
        monkeypatch.delenv("TRTLLM_SCHED_BIND_PREFETCH", raising=False)
    connector.load_async = True
    connector.num_matched = PROMPT_LEN
    connector.offers = {3: 0}
    a, c = _distinct(1, PROMPT_LEN), _distinct(3, 32)
    scheduler = _prefetch_scheduler(manager, 64)
    # As served: the executor enables the connector's prefix reservations after the scheduler is built.
    connector.prefix_reservations_enabled = True
    output = scheduler.schedule_request([a, c], set())
    scheduled = [r.request_id for r in output.context_requests]
    assert scheduler._bind_prefetch is prefetch
    if not prefetch:
        assert scheduled == [1, 3]
        assert connector.accepted == []
        return
    assert scheduled == [3]
    assert a.py_bind_prefetch is True
    assert a.state == tensorrt_llm.bindings.LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    ((reservation, groups),) = connector.accepted
    assert (reservation.request_id, reservation.start, reservation.end) == (1, 0, 64)
    assert groups == manager.get_page_indices_by_layer_group(a)
    assert a.py_connector_served_position == 64
    kv_cache = manager.kv_cache_map[a.py_request_id]
    assert kv_cache.is_active and kv_cache.capacity >= 64 + TOKENS_PER_BLOCK
    assert scheduler._prefetch_stats["started"] == 1


def test_bind_prefetch_burst_never_starves_a_running_chunk(monkeypatch) -> None:
    """Liveness under a burst of binds, real pages (a ~1,024-token pool), page budget on, 32-token chunks, budget 32.
    R (cold, 224 tokens) runs; every pass a burst of requests with an asynchronous 64-token prefix is bound, sized so
    the burst asks for more than the whole pool, and their loads never land (slow), so every prefetch keeps its pages.
    The in-flight bound is set out of the way (1,000), so only pages limit the prefetches. R computes a chunk every pass
    until its prompt is done (its allocation is never refused); the page test (F1 plus the reserve) defers the burst
    before the allocator has to refuse anything (allocator refusals are counted in deferred_reserve too, so at least
    one deferral must have come from the page test itself)."""
    monkeypatch.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "1")  # bind prefetch needs it
    monkeypatch.setenv("TRTLLM_SCHED_BIND_PREFETCH", "1")
    monkeypatch.setenv("TRTLLM_SCHED_BIND_PREFETCH_MAX_INFLIGHT", "1000")
    torch.cuda.init()
    gc.collect()
    torch.cuda.empty_cache()
    connector = FakeConnectorManager(num_matched=PROMPT_LEN, load_async=True)
    running = _distinct(1, 224)
    connector.offers = {running.request_id: 0}
    manager = make_manager(
        connector,
        kv_cache_config=KvCacheConfig(max_tokens=1024, enable_block_reuse=True),
        max_batch_size=128,
    )
    try:
        pool_tokens = manager.get_num_free_blocks() * TOKENS_PER_BLOCK
        passes_needed = 224 // TOKENS_PER_BLOCK
        # Each prefetch holds its 64-token prefix and one 32-token chunk: enough binds that the burst alone exceeds
        # the pool (within the manager's 128 slots).
        per_pass = -(-(pool_tokens + PROMPT_LEN) // (PROMPT_LEN * passes_needed)) + 1
        assert 1 + per_pass * passes_needed <= 128, (
            f"pool of {pool_tokens} tokens needs too many binds"
        )
        assert per_pass * passes_needed * PROMPT_LEN > pool_tokens

        burst_ids = set()
        refusals = []

        def counting(method):
            def wrapped(request, *args, **kwargs):
                ok = method(request, *args, **kwargs)
                if not ok and request.request_id in burst_ids:
                    refusals.append(request.request_id)
                return ok

            return wrapped

        manager.prepare_context = counting(manager.prepare_context)
        manager.resize_context = counting(manager.resize_context)
        scheduler = _prefetch_scheduler(manager, TOKENS_PER_BLOCK, chunked=True, max_batch_size=128)
        connector.prefix_reservations_enabled = True
        assert scheduler._bind_prefetch is True and scheduler._prefetch_max_inflight == 1000
        burst = []
        passes = 0
        next_id = 100
        while running.context_remaining_length > 0:
            assert passes < passes_needed + 2, "the running request stalled"
            for _ in range(per_pass):
                burst.append(_distinct(next_id, PROMPT_LEN))
                burst_ids.add(next_id)
                next_id += 1
            output = scheduler.schedule_request([running, *burst], set())
            assert [r.request_id for r in output.context_requests] == [running.request_id], (
                f"pass {passes}"
            )
            assert running.context_chunk_size == TOKENS_PER_BLOCK
            batch = run(manager, running)
            running.move_to_next_context_chunk()
            manager.update_context_resources(batch)
            passes += 1
        assert passes == passes_needed
        stats = scheduler._prefetch_stats
        assert stats["started"] >= 1
        assert stats["deferred_inflight"] == 0  # the in-flight bound never engaged
        # The page test engaged: some deferral was not an allocator refusal.
        assert stats["deferred_reserve"] > len(refusals), (dict(stats), refusals, pool_tokens)
        parked = [r for r in burst if getattr(r, "py_bind_prefetch", False) is True]
        assert len(parked) == stats["started"] == len(connector.accepted)
        assert all(manager.kv_cache_map[r.py_request_id].is_active for r in parked)
    finally:
        manager.shutdown()
        del manager
        gc.collect()
        torch.cuda.empty_cache()


def test_bind_prefetch_failed_load_falls_back_to_recompute(
    manager: KVCacheManagerV2, connector: FakeConnectorManager, monkeypatch
) -> None:
    """A prefetched load fails: the connector returns the request (CONTEXT_INIT) and the executor's restart drops its
    allocation, rewinds it and keeps it off the connector (PyExecutor._restart_failed_connector_loads). The rewind
    clears the prefetch flag; the next pass schedules the whole prompt (recompute) and does not prefetch it again."""
    from tensorrt_llm._torch.pyexecutor.llm_request import rewind_context_after_cache_drop

    monkeypatch.setenv("TRTLLM_SCHED_CTX_PAGE_BUDGET", "1")  # bind prefetch needs it
    monkeypatch.setenv("TRTLLM_SCHED_BIND_PREFETCH", "1")
    connector.load_async = True
    connector.num_matched = PROMPT_LEN
    a = _distinct(1, PROMPT_LEN)
    scheduler = _prefetch_scheduler(manager, 128)
    connector.prefix_reservations_enabled = True
    assert scheduler.schedule_request([a], set()).context_requests == []
    assert a.py_bind_prefetch is True and len(connector.accepted) == 1
    # The load failed: the connector retired it and returned the request; then the executor's restart.
    connector.accepted = []
    a.state = tensorrt_llm.bindings.LlmRequestState.CONTEXT_INIT
    manager.free_resources(a)
    rewind_context_after_cache_drop(a, TOKENS_PER_BLOCK)
    connector.offers[a.request_id] = 0  # mark_no_offer
    assert a.py_bind_prefetch is False
    output = scheduler.schedule_request([a], set())
    assert [r.request_id for r in output.context_requests] == [1]
    assert a.context_current_position == 0 and a.context_chunk_size == PROMPT_LEN
    assert connector.accepted == []
    assert scheduler._prefetch_stats["failed"] == 1 and scheduler._prefetch_stats["started"] == 1
