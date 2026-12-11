# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SAVE-DEDUPE-CUT (ii): TRTLLM_MOONCAKE_STORE_SKIP_REUSED_REOFFER (off by default; outputs exact).

A request re-offers blocks it did not compute: the prefix its device cache matched (the store had nothing past it,
so its first save list starts at block 0) and, with TRTLLM_MOONCAKE_STORE_RESAVE_MIN_TOKENS, the whole prompt at its
last chunk. With the knob a re-offered block is skipped when the leader listed it for a save or a load within the
window; this request's own new blocks are always listed.

1. off: today's lists, re-offers included;
2. on: a recently listed prefix is skipped (device-cache prefix and the re-save alike), new blocks are listed;
3. the window: blocks listed longer ago are re-offered; a skipped re-offer does not refresh a block's time;
4. loads count as listings;
5. the map is bounded in time and size;
6. EQUIVALENCE: over a multi-turn script with no eviction, the set of keys written to a store is the same with the
   knob off and on (a later lookup sees the same pool); with keys evicted from the store within the window, the only
   difference is exactly those keys (the documented performance-only cost), until a re-offer outside the window
   rewrites them.
"""

from types import SimpleNamespace

from test_mooncake_store_connector import (  # noqa: F401 (fixtures)
    TOKENS_PER_BLOCK,
    FakeWindowWorker,
    PrefixHit,
    make_context_request,
    make_window_scheduler,
    pages_of,
    store_config,
    window_data,
)

from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import SchedulerOutput
from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import scheduler as scheduler_module
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

ENV = scheduler_module.SKIP_REUSED_REOFFER_ENV


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(store_config, monkeypatch, window=None, resave_blocks=None, hit=PrefixHit(0)):  # noqa: F811
    if window is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, str(window))
    if resave_blocks is None:
        monkeypatch.delenv(scheduler_module.RESAVE_MIN_TOKENS_ENV, raising=False)
    else:
        monkeypatch.setenv(
            scheduler_module.RESAVE_MIN_TOKENS_ENV, str(resave_blocks * TOKENS_PER_BLOCK)
        )
    scheduler = make_window_scheduler(store_config, hit=hit)
    clock = Clock()
    scheduler._now = clock
    return scheduler, clock


def tokens_for(conversation, blocks):
    return [conversation * 100000 + i for i in range(blocks * TOKENS_PER_BLOCK)]


def turn(scheduler, request_id, tokens, local_blocks, page_base=0):
    """One single-chunk context request whose first `local_blocks` blocks the device cache matched."""
    request = make_context_request(request_id, tokens, position=local_blocks * TOKENS_PER_BLOCK)
    scheduler.get_num_new_matched_tokens(request, local_blocks * TOKENS_PER_BLOCK)
    blocks = len(tokens) // TOKENS_PER_BLOCK
    full = [page_base + b for b in range(blocks)]
    window = [page_base + 1000 + b for b in range(blocks)]
    return scheduler.build_connector_meta(
        SchedulerOutput(
            new_requests=[
                window_data(request_id, tokens, full, window, local_blocks * TOKENS_PER_BLOCK)
            ]
        )
    )


def full_blocks_saved(metadata):
    return [
        page.block_ordinal
        for entry in metadata.saves
        for page in entry.pages
        if page.layer_group_id == 0
    ]


def test_off_lists_the_device_prefix_again(store_config, monkeypatch):  # noqa: F811
    scheduler, _ = make(store_config, monkeypatch)
    turn(scheduler, 1, tokens_for(1, 8), 0)
    second = turn(scheduler, 2, tokens_for(1, 12), 8)
    assert full_blocks_saved(second) == list(range(12))  # the 8-block prefix is re-offered today


def test_on_skips_a_recent_device_prefix_and_lists_new_blocks(store_config, monkeypatch):  # noqa: F811
    scheduler, clock = make(store_config, monkeypatch, window=60)
    first = turn(scheduler, 1, tokens_for(1, 8), 0)
    assert full_blocks_saved(first) == list(range(8))
    clock.t += 30
    second = turn(scheduler, 2, tokens_for(1, 12), 8)
    assert full_blocks_saved(second) == list(range(8, 12))
    assert scheduler._reoffer_stats == [1, 8, 8]
    assert "skipped 8 (100.0 %)" in scheduler.reoffer_summary()
    # the window group's own listing is unchanged by the knob
    assert pages_of(second.saves[0], 1) != []


def test_on_skips_a_recent_resave_relisting(store_config, monkeypatch):  # noqa: F811
    """Chunked prompt: the last chunk's re-save re-lists the first chunk's blocks, which were just listed."""
    scheduler, clock = make(store_config, monkeypatch, window=60, resave_blocks=6)
    tokens = tokens_for(3, 8)
    request = make_context_request(1, tokens, last_chunk=False)
    scheduler.get_num_new_matched_tokens(request, 0)
    first = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[window_data(1, tokens, [10, 11, 12, 13], [20, 21, 22, 23])])
    )
    assert pages_of(first.saves[0], 0) == [10, 11, 12, 13]
    clock.t += 5
    request.context_current_position = 4 * TOKENS_PER_BLOCK
    request.is_last_context_chunk = True
    last = scheduler.build_connector_meta(
        SchedulerOutput(
            cached_requests=[
                window_data(1, [], [14, 15, 16, 17], [24, 25, 26, 27], 4 * TOKENS_PER_BLOCK)
            ]
        )
    )
    # Without the knob this lists [10..17] (test_scheduler_resaves_a_long_prompt_at_its_last_chunk).
    assert pages_of(last.saves[0], 0) == [14, 15, 16, 17]


def test_old_blocks_are_reoffered_and_skips_do_not_refresh(store_config, monkeypatch):  # noqa: F811
    scheduler, clock = make(store_config, monkeypatch, window=60)
    turn(scheduler, 1, tokens_for(1, 8), 0)  # t=1000: blocks 0..7 listed
    clock.t += 30
    second = turn(
        scheduler, 2, tokens_for(1, 12), 8
    )  # t=1030: 0..7 skipped (not refreshed), 8..11 listed
    assert full_blocks_saved(second) == list(range(8, 12))
    clock.t += 40
    third = turn(
        scheduler, 3, tokens_for(1, 16), 12
    )  # t=1070: 0..7 last listed at 1000 (70 s), 8..11 at 1030
    assert full_blocks_saved(third) == list(range(8)) + list(range(12, 16))


def test_loads_count_as_listings(store_config, monkeypatch):  # noqa: F811
    monkeypatch.setenv(scheduler_module.SYNC_LOAD_ENV, "1")
    scheduler, clock = make(store_config, monkeypatch, window=60, hit=PrefixHit(8, {1: 6}))
    tokens = tokens_for(5, 12)
    request = make_context_request(1, tokens)
    assert scheduler.get_num_new_matched_tokens(request, 0)[0] == 8 * TOKENS_PER_BLOCK
    request.context_current_position = 8 * TOKENS_PER_BLOCK
    window_pages = [BAD_PAGE_INDEX] * 6 + list(range(106, 112))  # the window has passed blocks 0..5
    first = scheduler.build_connector_meta(
        SchedulerOutput(new_requests=[window_data(1, tokens, list(range(12)), window_pages)])
    )
    loaded = sorted(
        {
            page.block_ordinal
            for entry in first.loads
            for page in entry.pages
            if page.layer_group_id == 0
        }
    )
    assert loaded == list(range(8))
    scheduler._worker = FakeWindowWorker(PrefixHit(0))
    clock.t += 10
    second = turn(scheduler, 2, tokens_for(5, 16), 12)
    assert full_blocks_saved(second) == list(range(12, 16))  # 0..7 loaded, 8..11 saved: all recent


def test_recent_map_is_bounded_in_time_and_size(store_config, monkeypatch):  # noqa: F811
    scheduler, clock = make(store_config, monkeypatch, window=60)
    state = SimpleNamespace(chain=SimpleNamespace(hashes=[bytes([i]) for i in range(10)]))
    scheduler._note_recent(state, range(5))
    clock.t += 61
    scheduler._note_recent(state, [5])
    assert list(scheduler._recent_blocks) == [bytes([5])]  # 0..4 aged out
    monkeypatch.setattr(scheduler_module, "SKIP_REUSED_REOFFER_CAP", 3)
    scheduler._note_recent(state, range(6, 10))
    assert list(scheduler._recent_blocks) == [bytes([7]), bytes([8]), bytes([9])]
    scheduler._note_recent(state, [-1, 99])  # no ordinal / out of range: ignored
    assert len(scheduler._recent_blocks) == 3


def _script(scheduler, clock, evict=None, pause_before=None):
    """Three conversations, interleaved turns growing their prompts; returns the keys a store holds afterwards.

    `evict(store, step)` may remove keys from the store between turns (the pool aging keys out); `pause_before`
    = (step, seconds) adds an idle gap before that step."""
    store = set()
    plan = [
        (1, 8, 0),
        (2, 6, 0),
        (1, 12, 8),
        (3, 10, 0),
        (2, 9, 6),
        (1, 15, 12),
        (3, 14, 10),
        (2, 13, 9),
    ]
    for step, (conversation, blocks, local) in enumerate(plan):
        clock.t += 7
        if pause_before is not None and step == pause_before[0]:
            clock.t += pause_before[1]
        metadata = turn(
            scheduler, 100 + step, tokens_for(conversation, blocks), local, page_base=step * 50
        )
        for entry in metadata.saves:
            for page in entry.pages:
                store.add((page.block_hash, page.layer_group_id))
        if evict is not None:
            evict(store, step)
    return store


def test_equivalence_store_contents_without_eviction(store_config, monkeypatch):  # noqa: F811
    off, off_clock = make(store_config, monkeypatch)
    on, on_clock = make(store_config, monkeypatch, window=60)
    assert _script(off, off_clock) == _script(on, on_clock)
    assert on._reoffer_stats[2] > 0  # the knob did skip re-offers


def test_equivalence_with_eviction_differs_only_by_the_evicted_keys(store_config, monkeypatch):  # noqa: F811
    evicted = set()

    def evict(store, step):
        if step == 1:  # the pool drops conversation 1's first block right after its first turn
            for key in list(store):
                if key[1] == 0 and key[0] == first_block_hash[0]:
                    store.discard(key)
                    evicted.add(key)

    probe, _ = make(store_config, monkeypatch)
    turn(probe, 999, tokens_for(1, 8), 0)
    first_block_hash = [probe._requests[999].chain.hashes[0]]
    off, off_clock = make(store_config, monkeypatch)
    on, on_clock = make(store_config, monkeypatch, window=60)
    with_off = _script(off, off_clock, evict)
    evicted_off = set(evicted)
    evicted.clear()
    with_on = _script(on, on_clock, evict)
    # Off re-offers the prefix at conversation 1's next turn and rewrites the evicted key; on skips it (listed 14 s
    # earlier), so the pool lacks it until the next re-offer outside the window: the documented perf-only cost.
    assert with_off - with_on == evicted_off
    assert with_on <= with_off


def test_equivalence_an_evicted_key_is_restored_once_outside_the_window(store_config, monkeypatch):  # noqa: F811
    """Evicted right after conversation 1's first turn; its next turn (inside the window) skips the re-offer, the one
    after a 120-s pause (outside it) re-offers the prefix and rewrites the key: the stores end up equal."""
    probe, _ = make(store_config, monkeypatch)
    turn(probe, 999, tokens_for(1, 8), 0)
    head = probe._requests[999].chain.hashes[0]

    def evict(store, step):
        if step == 1:
            store.discard((head, 0))

    off, off_clock = make(store_config, monkeypatch)
    on, on_clock = make(store_config, monkeypatch, window=60)
    with_off = _script(off, off_clock, evict, pause_before=(5, 120))
    with_on = _script(on, on_clock, evict, pause_before=(5, 120))
    assert (head, 0) in with_on
    assert with_off == with_on
