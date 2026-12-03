# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: admission and memory pressure are the engine's own in every level layout.

The rule under test: a request must fit GPU level 0 (gpu.hi) by itself, exactly as without a low GPU level. A
policy moves committed blocks to the low GPU level when it has room; a block that cannot move stays in level 0,
nothing waits for it and nothing counts on it. A request that cannot fit level 0 is refused directly, as an
ordinary request error that names the limit, and the engine goes on. No path that handles "not enough memory"
moves pages or holds a request back because of the precision of a level.

Everything runs through a real ``DSACacheManagerV2`` (GLM-5.2's manager; 2 layers, FP8 latent of 576 bytes,
indexer keys) and the real ``KVCacheV2Scheduler``, driven the way the executor loop drives them (helpers of
``test_level_mix_capacity.py``):

* a sweep of loads (requests in flight x prompt length) over the level layouts, with and without a host level,
  each compared with the same manager without a low GPU level;
* a low GPU level that is full of pages running requests read;
* requests beyond the limit: refused on arrival, stopped at the limit while generating, and the guard of the
  manager's allocation calls;
* a request of exactly the longest length next to the reader's scratch slot;
* (a resume never decodes pages into level 0 because the low GPU level is full: nothing falls back, see
  ``test_level_mix_native_matrix.py::test_a_returning_low_page_is_not_decoded_when_the_low_gpu_level_is_full``.)
"""

import pytest
import torch
from test_level_mix_capacity import (
    BLOCK,
    FIRST_N,
    LAST_N,
    LAYERS,
    _chunked_provider,
    _context_batch,
    _dsa_manager,
    _finish_context_step,
    _generation_batch,
    _in_use,
    _Pages,
    _prefill_chunk,
    _request,
    _scheduler,
    _set_switch,
    _start_generation,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

BUDGET = 8192  # the engine's token budget of one step (max_num_tokens): a prompt of the sweep is one chunk
MAX_TOKENS = 1536  # kv_cache_config.max_tokens of the sweep's managers
GENERATED = 48
FIRST_LAST_N = f"first_last_n:{FIRST_N}:{LAST_N}"

#: Level layouts: name -> (switch setting or None, host level, extra environment, blockers, reference layout).
#: The reference is the same manager without a low GPU level (the switch off), with the same host level.
LAYOUTS = {
    "off": (None, False, {}, False, None),
    "off+host": (None, True, {}, False, None),
    "off, level 0 partly held": (None, False, {}, True, None),
    "off+host, level 0 partly held": (None, True, {}, True, None),
    "first_last_n": (FIRST_LAST_N, False, {}, False, "off"),
    # The variable's first_last_n gives the host low precision only. The method defines no pressure cell, so
    # gpu.hi ends its chain there: a level-0 page is never quantized by memory pressure, and for level 0 the
    # manager behaves as without a host (the reference). The host takes what leaves gpu.lo.
    "first_last_n+host": (FIRST_LAST_N, True, {}, False, "off"),
    "first_last_n, gpu.lo full": (FIRST_LAST_N, False, {}, True, "off, level 0 partly held"),
    "first_last_n+host, gpu.lo full": (FIRST_LAST_N, True, {}, True, "off, level 0 partly held"),
    "cold_page_host": ("cold_page_host", True, {}, False, "off+host"),
    "cold_page": ("cold_page", True, {}, False, "off+host"),
    "cold_page, wait on": ("cold_page", True, {wiring.REUSE_WAIT_ENV: "64"}, False, "off+host"),
}

#: Loads: (requests in flight, prompt tokens of the first request, tokens each request generates). Request i has
#: 7 * i tokens more, so no prompt is a prefix of another.
LOADS = [
    (count, prompt, GENERATED)
    for count in (2, 3, 4)
    for prompt in (700, 1000, 1300, 1450, 1500, 1530, 1600, 1900, 2200)
] + [(6, 700, 96), (4, 500, 200), (6, 400, 160)]


def _build(layout, monkeypatch, **overrides):
    setting, host, env, _, _ = LAYOUTS[layout]
    monkeypatch.delenv(wiring.REUSE_WAIT_ENV, raising=False)
    if setting is None:
        monkeypatch.delenv(wiring.LEVEL_MIX_ENV, raising=False)
        provider = None
    else:
        _set_switch(monkeypatch, setting)
        provider = _chunked_provider()
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    options = dict(
        cold_page_codec_provider=provider, max_tokens=MAX_TOKENS, max_seq_len=4096, max_batch_size=8,
        max_num_tokens=BUDGET, host_bytes=(96 << 20) if host else 0,
    )
    options.update(overrides)
    return _dsa_manager(**options)


def _level_blocks(manager, level):
    return sum(int(group.total) for group in manager.impl.get_storage_statistics(CacheLevel(level)))


def _hold_blockers(manager):
    """Requests that run for the whole load and are never scheduled: on a manager with a low GPU level, two
    whose moved blocks fill that level exactly (each keeps 4 blocks in level 0); on a manager without one, two
    of 4 blocks. Either way they hold the same 8 level-0 blocks, and the low GPU level, where there is one, has
    no free page and nothing in it that could be pushed out.
    """
    mover = manager._level_mix_mover
    low_blocks = _level_blocks(manager, 1) if mover is not None and mover.reader is not None else 0
    kept = FIRST_N // BLOCK + LAST_N // BLOCK
    held = []
    for index, moved in enumerate((low_blocks // 2, low_blocks - low_blocks // 2)):
        request_id = 9000 + index
        request = _request(
            request_id, [3000000 + 100000 * index + token for token in range((moved + kept) * BLOCK)], max_new_tokens=8
        )
        _prefill_chunk(manager, request, request.prompt_len)
        _finish_context_step(manager, [request])
        held.append(request)
    if low_blocks:
        assert _in_use(manager, 1, 0) == low_blocks  # full, and every page of it is locked
        assert manager.get_low_gpu_level_block_counts() == (low_blocks, low_blocks)
    assert manager.get_primary_block_counts()[0] == 2 * kept
    return held


def _drive(manager, scheduler, requests, lengths, generated, max_passes=6000):
    """The executor loop's part around the scheduler: schedule, fail what the scheduler refused, replay what it
    gave up, run the step, update the KV caches. Returns what happened."""
    mover = manager._level_mix_mover
    in_scheduling = [False]
    moves_in_scheduling = [0]
    if mover is not None:
        # A page of a running request may move only after a step (the policy's moment), never while the
        # scheduler handles admission and memory pressure.
        for name in ("move_outside_window", "move_shared_outside_window"):
            def spy(*args, _native=getattr(mover, name), **kwargs):
                moves_in_scheduling[0] += in_scheduling[0]
                return _native(*args, **kwargs)

            setattr(mover, name, spy)
    active = list(requests)
    passes = stalled = longest_stall = 0
    recomputed, suspended, failed, finished, refused = [], set(), [], [], {}
    context_tokens = peak_low = 0
    while active and passes < max_passes:
        passes += 1
        in_scheduling[0] = True
        output = scheduler.schedule_request(active, set())
        in_scheduling[0] = False
        refused_now = scheduler.take_lost_kv_requests()
        for request, message in refused_now:
            # The executor fails the request with this message and frees what it holds.
            refused[request.py_request_id] = (message, int(request.max_beam_num_tokens))
            manager.free_resources(request)
            active.remove(request)
        if output.failed_requests:
            failed.extend(request.py_request_id for request in output.failed_requests)
            break
        for request in output.recompute_paused_requests:
            recomputed.append(request.py_request_id)
            manager.free_resources(request)
            request.reset_for_recompute(1 << 30)
        suspended.update(request.py_request_id for request in output.paused_requests)
        context, generation = list(output.context_requests), list(output.generation_requests)
        progress = (
            context or generation or refused_now or output.recompute_paused_requests or output.paused_requests
        )
        stalled = 0 if progress else stalled + 1
        longest_stall = max(longest_stall, stalled)
        context_tokens += sum(int(request.context_chunk_size) for request in context)
        for request in context:
            request.move_to_next_context_chunk()
        manager.update_context_resources(_context_batch(context))
        for request in context:
            if request.context_remaining_length == 0:
                _start_generation(request)
        for request in generation:
            request.add_new_token(11, 0)
        manager.update_resources(_generation_batch(generation))
        low = manager.get_low_gpu_level_block_counts()
        if low is not None:
            peak_low = max(peak_low, low[0])
        for request in generation:
            request_id = request.py_request_id
            if request.max_beam_num_tokens > lengths[request_id] + generated:
                request.state = LlmRequestState.GENERATION_COMPLETE
                manager.free_resources(request)
                active.remove(request)
                finished.append(request_id)
    state = mover.state() if mover is not None else {}
    return {
        "passes": passes, "finished": sorted(finished), "failed": failed, "refused": refused,
        "left": [request.py_request_id for request in active], "prefill_replays": len(recomputed),
        "suspended": len(suspended), "longest_stall": longest_stall, "prefilled_tokens": context_tokens,
        "pages_moved": state.get("pages_moved", 0), "peak_low_gpu_pages": peak_low,
        "decoded_into_level0": state.get("level0_restored_pages", 0),
        "moves_in_scheduling": moves_in_scheduling[0],
        "reuse_wait_passes": state.get("reuse_wait_passes", 0),
    }


def _run_load(layout, monkeypatch, load):
    """One load on a fresh manager of the layout: the outcome, the limit, and a short request sent afterwards."""
    count, prompt, generated = load
    manager = _build(layout, monkeypatch)
    try:
        limit = manager.level_mix_request_limit()
        longest = int(manager.max_seq_len)
        lengths = {index + 1: prompt + 7 * index for index in range(count)}
        if limit is None and max(lengths.values()) + generated > longest:
            # Without level-mix a request past max_seq_len is not refused (a problem of main itself, not
            # touched): the reference has no result for such a load.
            return None
        held = _hold_blockers(manager) if LAYOUTS[layout][3] else []
        requests = [
            _request(request_id, [100000 * request_id + token for token in range(length)], max_new_tokens=generated)
            for request_id, length in lengths.items()
        ]
        scheduler = _scheduler(manager, count, BUDGET)
        outcome = _drive(manager, scheduler, requests, lengths, generated)
        outcome.update(limit=limit, max_seq_len=longest, lengths=lengths, level0=_level_blocks(manager, 0))
        # The engine is alive: a short request sent afterwards is answered.
        after = _request(500, [900000 + token for token in range(300)], max_new_tokens=8)
        outcome["after"] = _drive(manager, scheduler, [after], {500: 300}, 8)
        for request in held:
            manager.free_resources(request)
        return outcome
    finally:
        manager.shutdown()


@pytest.fixture(scope="module")
def reference():
    """The loads on the managers without a low GPU level (the switch off), run once: layout -> load -> outcome."""
    if not torch.cuda.is_available():
        return {}
    logger.set_level("error")
    monkeypatch = pytest.MonkeyPatch()
    try:
        return {
            layout: {load: _run_load(layout, monkeypatch, load) for load in LOADS}
            for layout, spec in LAYOUTS.items()
            if spec[0] is None
        }
    finally:
        monkeypatch.undo()


@needs_gpu
def test_reference_managers_run_every_load_they_admit(reference):
    """Without level-mix (main's behaviour, not changed here): every load whose requests fit ``max_seq_len``
    finishes, and nothing is refused, because main refuses nothing."""
    for layout, outcomes in reference.items():
        ran = 0
        for load, outcome in outcomes.items():
            if outcome is None:
                continue
            ran += 1
            assert outcome["limit"] is None and not outcome["refused"], (layout, load, outcome)
            assert outcome["finished"] == sorted(outcome["lengths"]) and not outcome["failed"], (layout, load, outcome)
            assert outcome["after"]["finished"] == [500], (layout, load)
            print(f"REFERENCE {layout} {load}: {_summary(outcome)}")
        assert ran >= 12, (layout, ran)


def _summary(outcome):
    keys = ("passes", "prefill_replays", "suspended", "longest_stall", "prefilled_tokens", "pages_moved",
            "peak_low_gpu_pages", "decoded_into_level0", "reuse_wait_passes")
    text = ", ".join(f"{key} {outcome[key]}" for key in keys)
    return f"finished {outcome['finished']}, refused {sorted(outcome['refused'])}, failed {outcome['failed']}; {text}"


#: SCOPE item 26 (2026-12-03): with a host that holds low precision only, the pages first N / last N keeps high are
#: quantized when memory pressure takes them (gpu.hi -> gpu.lo, on to host.lo by plain copies) and come back only
#: to gpu.lo. In this layout's set-up gpu.lo is FULL of pages that running requests hold for the whole load, so a
#: request the engine suspended cannot get its pages back into gpu.lo: the load (6, 700, 96) stalls (request 2;
#: 999 passes without progress) where it finished before (gpu.hi ended its chain: the pages stayed in gpu.hi, and
#: the engine released and replayed instead of suspending). The other 27 loads of the layout pass. OPEN, reported
#: to the orchestrator (notes/feat-no-requant-never-back.md): what the engine does with a suspended request whose
#: low pages find no room in gpu.lo. Strict: the mark goes when that is decided.
_OPEN_AFTER_ITEM_26 = {"first_last_n+host, gpu.lo full"}


@needs_gpu
@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(
                strict=True,
                reason="SCOPE item 26: a suspended request's low pages need room in gpu.lo, which running requests "
                "hold for the whole load; the load (6, 700, 96) stalls. Open with the orchestrator.",
            ),
        )
        if name in _OPEN_AFTER_ITEM_26
        else name
        for name, spec in LAYOUTS.items()
        if spec[0] is not None
    ],
)
def test_sweep_of_loads(monkeypatch, reference, layout):
    """For every level layout: the requests that are admitted are exactly those that fit GPU level 0 (the same
    limit as the manager without a low GPU level); every admitted request finishes; nothing fails or stalls; a
    request beyond the limit is refused directly, with the limit in the message, and a request sent after it is
    answered; no page of a running request moves while the scheduler handles admission or memory pressure.

    Prefill replays, against the same manager without a low GPU level:

    * where the low GPU level cannot let more requests run at once (no policy moves blocks, or that level is
      full of pages running requests read): never more;
    * where a policy moves blocks and the low GPU level has room: more requests run at once, which is what the
      policy is for. When that level then fills, the requests in flight still grow in level 0, and the engine's
      own pressure handling (suspend; without a level below the GPU, release and replay) can be needed where
      the manager without a low GPU level, with fewer requests in flight, needed none. What must hold there: no
      request is replayed more than once, and the load is done in no more scheduler passes."""
    logger.set_level("error")
    setting, host, env, blockers, reference_layout = LAYOUTS[layout]
    policy_moves = setting.startswith("first_last_n")
    low_gpu_level = setting != "cold_page_host"
    low_full_seen = suspended_seen = moved_seen = decoded_seen = False
    compared = []  # (replays, the reference's replays, passes, the reference's passes) of every load both ran
    for load in LOADS:
        count, prompt, generated = load
        outcome = _run_load(layout, monkeypatch, load)
        print(f"SWEEP {layout} {load}: limit {outcome['limit']}; {_summary(outcome)}")
        limit, lengths = outcome["limit"], outcome["lengths"]
        # The limit is main's clamp on GPU level 0: the same as without a low GPU level.
        assert limit == outcome["max_seq_len"] == MAX_TOKENS
        base = reference[reference_layout][load]
        if base is not None:
            assert base["max_seq_len"] == limit and base["level0"] == outcome["level0"]
        # Who is admitted, who finishes, who is stopped at the limit.
        on_arrival = sorted(rid for rid, length in lengths.items() if length + 1 > limit)
        at_the_limit = sorted(rid for rid, length in lengths.items() if length + 1 <= limit < length + generated)
        fits = sorted(set(lengths) - set(on_arrival) - set(at_the_limit))
        assert not outcome["failed"] and not outcome["left"], outcome
        assert outcome["finished"] == fits, outcome
        assert sorted(outcome["refused"]) == sorted(on_arrival + at_the_limit), outcome
        for request_id in on_arrival:
            message, tokens = outcome["refused"][request_id]
            assert tokens == lengths[request_id]  # refused before anything was computed for it
            assert f"maximum context length is {limit - 1} tokens" in message, message
            assert f"resulted in {lengths[request_id]} tokens" in message and "gpu.hi" in message, message
        for request_id in at_the_limit:
            message, tokens = outcome["refused"][request_id]
            assert tokens == limit + 1 and f"reached {limit + 1} tokens" in message, message
            assert f"{limit} tokens" in message and "gpu.hi" in message, message
        # No stall, and the engine is alive afterwards.
        assert outcome["longest_stall"] <= 2, outcome
        after = outcome["after"]
        assert after["finished"] == [500] and not after["failed"] and not after["refused"], after
        # Nothing moved while the scheduler ran, and no request waited for room in the low GPU level
        # unless the option asks for it (these loads reuse nothing, so the option has nothing to wait for).
        assert outcome["moves_in_scheduling"] == 0 and after["moves_in_scheduling"] == 0
        assert outcome["reuse_wait_passes"] == 0
        # Prefill replays against the same manager without a low GPU level (see the docstring).
        if base is not None:
            assert not on_arrival and not at_the_limit
            compared.append((outcome["prefill_replays"], base["prefill_replays"], outcome["passes"], base["passes"]))
            if outcome["prefill_replays"] > base["prefill_replays"] or (
                outcome["prefilled_tokens"] > base["prefilled_tokens"]
            ):
                print(
                    f"SWEEP {layout} {load}: {outcome['prefill_replays']} replays, {outcome['prefilled_tokens']} "
                    f"tokens prefilled in {outcome['passes']} passes; without a low GPU level "
                    f"{base['prefill_replays']} replays, {base['prefilled_tokens']} tokens, {base['passes']} passes"
                )
            if policy_moves and not blockers:
                assert outcome["prefill_replays"] <= count, (outcome, base)
                assert outcome["passes"] <= base["passes"], (outcome, base)
            else:
                assert outcome["prefill_replays"] <= base["prefill_replays"], (outcome, base)
        # What the low GPU level did.
        low_blocks = _low_blocks(layout, monkeypatch) if low_gpu_level else 0
        if blockers:
            # Full for the whole load: the policy moved nothing of the load's requests, and that is all.
            assert outcome["pages_moved"] == low_blocks and outcome["peak_low_gpu_pages"] == low_blocks
        elif policy_moves and fits:
            assert outcome["pages_moved"] > 0 and outcome["peak_low_gpu_pages"] > 0, outcome
            moved_seen = True
            low_full_seen = low_full_seen or outcome["peak_low_gpu_pages"] == low_blocks
        elif not policy_moves:
            assert outcome["pages_moved"] == 0
        suspended_seen = suspended_seen or (outcome["suspended"] > 0 and fits == outcome["finished"])
        decoded_seen = decoded_seen or outcome["decoded_into_level0"] > 0
    if host and not policy_moves:
        # Requests were suspended under pressure, came back and finished. (Not with first N / last N and a host
        # that holds low precision only: level 0 ends its chain, so a suspended request frees nothing and the
        # scheduler replays, as without a host.)
        assert suspended_seen, "no load suspended a request: the sweep does not cover a resume"
    if policy_moves:
        # Nothing falls back: no page was ever decoded into level 0 (the method defines no cell to gpu.hi).
        assert not decoded_seen
    if policy_moves and not blockers:
        assert moved_seen
        # Some load filled the low GPU level, and it finished like the others.
        assert low_full_seen, "no load filled the low GPU level: the sweep does not cover it"
    print(
        f"SWEEP {layout}: a suspended request came back and finished in some load: {suspended_seen}; over the "
        f"{len(compared)} loads the reference runs too: {sum(row[0] for row in compared)} prefill replays against "
        f"{sum(row[1] for row in compared)}, {sum(row[2] for row in compared)} scheduler passes against "
        f"{sum(row[3] for row in compared)}"
    )


_LOW_BLOCKS = {}


def _low_blocks(layout, monkeypatch):
    if layout not in _LOW_BLOCKS:
        manager = _build(layout, monkeypatch)
        try:
            _LOW_BLOCKS[layout] = _level_blocks(manager, 1)
        finally:
            manager.shutdown()
    return _LOW_BLOCKS[layout]


@needs_gpu
@pytest.mark.parametrize("layout", ["first_last_n", "first_last_n+host", "cold_page", "cold_page_host"])
def test_a_request_beyond_the_limit_is_refused_directly_and_the_next_one_runs(monkeypatch, layout):
    """A prompt longer than GPU level 0 holds of one request, by one token and by many (main's page table of
    one request is 52 blocks here: the longer prompts would end the executor loop with "base page indices is
    too short"): refused in its first scheduling pass, nothing is allocated for it, the message names the
    limit, and requests that arrive with it and after it are served."""
    logger.set_level("error")
    manager = _build(layout, monkeypatch)
    try:
        limit = manager.level_mix_request_limit()
        scheduler = _scheduler(manager, 4, BUDGET)
        assert scheduler._level_mix_request_limit == limit == MAX_TOKENS
        for over in (0, 1, 40, 200, 800, 1500):
            length = limit + over
            long_request = _request(1, [5 + token for token in range(length)], max_new_tokens=8)
            short_request = _request(2, [800000 + token for token in range(400)], max_new_tokens=8)
            output = scheduler.schedule_request([long_request, short_request], set())
            refused = scheduler.take_lost_kv_requests()
            assert [request.py_request_id for request, _ in refused] == [1], over
            message = refused[0][1]
            assert f"maximum context length is {limit - 1} tokens" in message, message
            assert f"resulted in {length} tokens" in message and "gpu.hi" in message, message
            assert not output.failed_requests and output.context_requests == [short_request]
            assert 1 not in manager.kv_cache_map and long_request.context_current_position == 0
            assert scheduler.take_lost_kv_requests() == []  # handed over once
            # The executor fails request 1; request 2 runs to its end, and a request after it too.
            outcome = _drive(manager, scheduler, [short_request], {2: 400}, 8)
            assert outcome["finished"] == [2] and not outcome["failed"] and not outcome["refused"], outcome
        # One token below the limit: the prompt is admitted (and stopped when it has generated to the limit).
        fitting = _request(3, [300000 + token for token in range(limit - 1)], max_new_tokens=8)
        outcome = _drive(manager, scheduler, [fitting], {3: limit - 1}, 8)
        assert sorted(outcome["refused"]) == [3] and outcome["refused"][3][1] == limit + 1, outcome
        assert outcome["prefilled_tokens"] == limit - 1 and not outcome["failed"]
    finally:
        manager.shutdown()


@needs_gpu
def test_allocation_guard_of_a_level_mix_manager(monkeypatch):
    """The guard behind the refusal: ``resize_context`` and ``try_allocate_generation`` of a manager with
    level-mix answer False for a KV cache that would outgrow the page table of one request, instead of letting
    the native "base page indices is too short" error out. A manager without level-mix is not changed: it
    raises, as on main."""
    logger.set_level("error")
    for layout in ("first_last_n", "cold_page_host", "off"):
        manager = _build(layout, monkeypatch)
        try:
            table_tokens = manager.max_blocks_per_seq * BLOCK
            prompt_len = table_tokens + BLOCK
            # The level-0 pool has room for more blocks than the page table: the allocation itself would fit.
            assert _level_blocks(manager, 0) * BLOCK >= prompt_len
            request = _request(1, [5 + token for token in range(prompt_len)], max_new_tokens=8)
            assert manager.prepare_context(request)
            if layout == "off":
                with pytest.raises(ValueError, match="base page indices is too short"):
                    manager.resize_context(request, prompt_len)
                manager.free_resources(request)
                continue
            assert manager.resize_context(request, prompt_len) is False
            # The scheduler's next pass: the same answer (and no second log line).
            assert manager.prepare_context(request)
            assert manager.resize_context(request, prompt_len) is False
            manager.free_resources(request)
            # Generation: a request at the end of the page table cannot grow past it.
            request = _request(2, [9 + token for token in range(table_tokens - 1)], max_new_tokens=64)
            _prefill_chunk(manager, request, request.prompt_len)
            _finish_context_step(manager, [request])
            _start_generation(request)
            assert manager.try_allocate_generation(request)  # the last token the table holds
            request.add_new_token(9, 0)
            manager.update_resources(_generation_batch([request]))
            assert manager.try_allocate_generation(request) is False
            assert manager.is_request_active(2)
            manager.free_resources(request)
            # The manager is usable afterwards.
            request = _request(3, [77 + token for token in range(10 * BLOCK)], max_new_tokens=8)
            _prefill_chunk(manager, request, request.prompt_len)
            _finish_context_step(manager, [request])
            manager.free_resources(request)
        finally:
            manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("scratch", [False, True])
def test_request_of_exactly_the_longest_length_next_to_the_readers_scratch(monkeypatch, scratch):
    """``first_last_n`` on a manager sized in bytes, so that ``max_seq_len`` is every slot of GPU level 0 (main's
    clamp). The reader of the low GPU level takes a slot of the level-0 pool as scratch at the first step that
    reads a block there. The longest request is one slot shorter for it: a request that ends exactly at the
    limit goes through the real scheduler, with the scratch taken before it arrives and without. (The
    ``direct`` connection: the default one, ``convert``, takes no slot of level 0.)"""
    logger.set_level("error")
    _set_switch(monkeypatch, FIRST_LAST_N)
    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX_READ", "direct")
    manager = _dsa_manager(
        cold_page_codec_provider=_chunked_provider(), max_seq_len=8192, max_batch_size=2, max_num_tokens=BUDGET,
        kv_cache_config=KvCacheConfig(max_gpu_total_bytes=6 << 20, enable_block_reuse=True, host_cache_size=0),
    )
    try:
        mover = manager._level_mix_mover
        level0 = _level_blocks(manager, 0)
        assert manager.max_seq_len == level0 * BLOCK  # main's clamp: every slot of level 0
        limit = manager.level_mix_request_limit()
        assert mover.level0_scratch_slots == 1 and limit == (level0 - 1) * BLOCK
        reader = manager.level_mix_reader
        if scratch:
            slots = reader.pool_scratch(BLOCK * LAYERS, BLOCK * LAYERS, 1, torch.device("cuda"))
            assert slots is not None and slots.numel() == 1
            assert manager.get_primary_block_counts() == (1, level0)
        generated = 8
        lengths = {1: limit - generated}
        request = _request(1, [5 + token for token in range(lengths[1])], max_new_tokens=generated)
        scheduler = _scheduler(manager, 2, BUDGET)
        outcome = _drive(manager, scheduler, [request], lengths, generated - 1)
        print(f"longest request, scratch taken {scratch}: level 0 {level0} blocks, limit {limit}; {_summary(outcome)}")
        assert outcome["finished"] == [1] and not outcome["refused"] and not outcome["failed"], outcome
        assert outcome["longest_stall"] == 0 and outcome["prefill_replays"] == 0
        assert int(request.max_beam_num_tokens) == limit
        # One token longer is refused on arrival, and one slot is what the difference is.
        longer = _request(2, [7 + token for token in range(limit)], max_new_tokens=generated)
        scheduler.schedule_request([longer], set())
        refused = scheduler.take_lost_kv_requests()
        assert [r.py_request_id for r, _ in refused] == [2] and f"{limit} tokens" in refused[0][1]
    finally:
        manager.shutdown()


# The test of "a resume decodes pages into level 0 when the low GPU level is full" went with that fallback
# (the owner's model: nothing falls back). What happens now, in the same scenario, is in
# test_level_mix_native_matrix.py::test_a_returning_low_page_is_not_decoded_when_the_low_gpu_level_is_full.
