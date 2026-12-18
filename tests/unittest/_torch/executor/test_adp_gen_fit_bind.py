# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit-aware late binding on the generation server (TLLM_ADP_GEN_FIT_BIND=1, with TLLM_ADP_ROUTE_BY_HELD_KV=1).

Covered, CPU only:
* the rank-state payload carries the two room fields only under the knob (alone and with context late binding);
* ``gen_fit_room_of_gate`` on the real gen-init headroom gate (``scheduler_v2._GenInitHeadroom``): the reported room
  is exactly the gate's admission boundary (the largest prompt the gate admits fits, one page more is refused), with
  holders, sliding-window pools and an exhausted window pool;
* the held-KV placement with a round's rooms: a request goes only to a rank where it fits (the held-KV key among
  those), the room is consumed within the round, a request that fits nowhere is left unplaced while smaller ones are
  still placed, an unknown room never filters, and a request unbound for ``max_rounds`` rounds reserves the roomiest
  rank below the cap (no other request is bound there); the round counts are kept and forgotten as requests are bound;
* the executor glue on the real ``_fetch_new_requests`` (executor built without ``__init__``): requests that fit
  nowhere go back to the front of the shared queue in order and ``num_fetch_requests`` counts placed ones only; the
  knob off places everything as before; ``_init_gen_fit_bind`` turns itself off (one warning) without its
  preconditions and installs the cost and the room function with them.
"""

from types import SimpleNamespace

import pytest

import tensorrt_llm._torch.pyexecutor.py_executor as pe
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue
from tensorrt_llm._torch.pyexecutor.scheduler import waiting_queue as _waiting_queue
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    GEN_FIT_BIND_ENV,
    GEN_FIT_BIND_MAX_ROUNDS_ENV,
    DefaultADPRouter,
    GenFitCost,
    GenFitRound,
    RankState,
    gen_fit_bind,
    gen_fit_bind_max_rounds,
    gen_fit_room_of_gate,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import _GenInitHeadroom

pytestmark = pytest.mark.cpu_only

HELD_KV = "TLLM_ADP_ROUTE_BY_HELD_KV"
LATE = "TLLM_ADP_CTX_LATE_BIND"
TPB = 32
DRAFT = 7
EXTRA = 1
GROWTH = 2048
TP = 4
CAP = 32
#: The served Muse Spark gen cost: ceil((P + 8) / 32) + 1 prompt pages, ceil(2055 / 32) + 1 = 66 growth pages.
COST = GenFitCost(
    tokens_per_block=TPB, extra_tokens=DRAFT + EXTRA, growth_pages=-(-(GROWTH + DRAFT) // TPB) + 1
)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name in (GEN_FIT_BIND_ENV, GEN_FIT_BIND_MAX_ROUNDS_ENV, LATE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(HELD_KV, "1")
    monkeypatch.setattr(pe, "merge_requests", lambda reqs, **kwargs: list(reqs))


# ------------------------------------------------------------------ knobs and payload


def test_knob_parsing(monkeypatch):
    assert not gen_fit_bind() and gen_fit_bind_max_rounds() == 200
    monkeypatch.setenv(GEN_FIT_BIND_ENV, "1")
    monkeypatch.setenv(GEN_FIT_BIND_MAX_ROUNDS_ENV, "0")
    assert gen_fit_bind() and gen_fit_bind_max_rounds() == 0
    monkeypatch.setenv(GEN_FIT_BIND_ENV, "yes")
    with pytest.raises(ValueError):
        gen_fit_bind()
    monkeypatch.setenv(GEN_FIT_BIND_MAX_ROUNDS_ENV, "-3")
    with pytest.raises(ValueError):
        gen_fit_bind_max_rounds()


@pytest.mark.parametrize("late", [False, True])
def test_rank_state_roundtrip_carries_the_room_only_under_the_knob(monkeypatch, late):
    if late:
        monkeypatch.setenv(LATE, "2")
    state = RankState(
        rank=3, num_active_requests=21, num_active_tokens=3_700_000, num_retiring_requests=1
    )
    state.num_unstarted_ctx = 1 if late else 0
    state.kv_room_pages, state.kv_room_slots = 12_345, 7
    plain = state.serialize()
    back = RankState.deserialize(plain)
    assert (back.kv_room_pages, back.kv_room_slots) == (-1, -1)  # not exchanged without the knob
    monkeypatch.setenv(GEN_FIT_BIND_ENV, "1")
    payload = state.serialize()
    assert len(payload) == len(plain) + 2
    back = RankState.deserialize(payload)
    assert (back.kv_room_pages, back.kv_room_slots) == (12_345, 7)
    assert (
        back.rank,
        back.num_active_requests,
        back.num_active_tokens,
        back.num_retiring_requests,
    ) == (3, 21, 3_700_000, 1)
    assert back.num_unstarted_ctx == state.num_unstarted_ctx
    assert back.iter_stats == state.iter_stats
    with pytest.raises(ValueError):
        RankState.deserialize(payload[:4])


# ------------------------------------------------------------------ room from the real gate


def _holder(max_new=4096, generated=0, prompt=1000):
    return SimpleNamespace(
        py_max_new_tokens=max_new, prompt_len=prompt, get_num_tokens=lambda beam: prompt + generated
    )


def _gate(free_fa, free_window, holders=0, window=2048):
    gate = _GenInitHeadroom({0: (free_fa, [None]), 1: (free_window, [window])}, TPB, GROWTH)
    for _ in range(holders):
        gate.hold(_holder(), DRAFT)
    return gate


def _admits(gate, prompt):
    return gate.refusal(_holder(), prompt + DRAFT + EXTRA, DRAFT) is None


# The gate admits anything on a rank where no request holds KV (nothing to starve); the room stays conservative there,
# so the boundary is checked with at least one holder.
@pytest.mark.parametrize("free_fa,holders", [(174_048, 1), (174_048, 23), (20_000, 5), (3_000, 30)])
def test_room_is_the_gate_admission_boundary(free_fa, holders):
    gate = _gate(free_fa, 2_611, holders=holders)
    pages, slots = gen_fit_room_of_gate(gate, GROWTH + DRAFT)
    assert slots >= 1
    # The largest prompt that fits by the room is admitted by the gate; one page more is refused.
    largest = (pages - 1) * TPB - (DRAFT + EXTRA)
    if largest >= 0:
        assert COST.prompt_pages(largest) <= pages and _admits(gate, largest)
    assert COST.prompt_pages(largest + TPB) > pages and not _admits(gate, largest + TPB)


def test_room_counts_window_slots_and_an_exhausted_window_pool():
    gate = _gate(174_048, 2_611, holders=1)
    pages, slots = gen_fit_room_of_gate(gate, GROWTH + DRAFT)
    per_request = gate.prompt_pages(1, 1 << 40) + gate.growth_pages(1, GROWTH + DRAFT)
    assert (
        per_request == 68 and slots == (2_611 - 2) // per_request == 38
    )  # 66 window pages + 2 growth pages
    full = _gate(174_048, 50, holders=1)
    pages_full, slots_full = gen_fit_room_of_gate(full, GROWTH + DRAFT)
    assert slots_full == 0 and pages_full == pages
    assert not _admits(full, 100_000)  # the gate refuses on the window pool, as the room says
    assert _admits(gate, 100_000)


def test_room_without_groups_of_a_kind_is_unknown():
    only_fa = _GenInitHeadroom({0: (1_000, [None])}, TPB, GROWTH)
    assert gen_fit_room_of_gate(only_fa, GROWTH + DRAFT)[1] == -1
    only_window = _GenInitHeadroom({1: (1_000, [2048])}, TPB, GROWTH)
    assert gen_fit_room_of_gate(only_window, GROWTH + DRAFT)[0] == -1


# ------------------------------------------------------------------ placement


def _item(req_id, tokens):
    return SimpleNamespace(
        id=req_id, request=SimpleNamespace(num_input_tokens=tokens, py_scheduling_params=None)
    )


def _fit(room_pages, room_slots=None, rounds=None, max_rounds=40):
    return GenFitRound(
        cost=COST,
        room_pages=list(room_pages),
        room_slots=list(room_slots or [-1] * len(room_pages)),
        rounds={} if rounds is None else rounds,
        max_rounds=max_rounds,
    )


def _place(items, counts, held, fit):
    placement = {r: [] for r in range(len(counts))}
    out, expected = DefaultADPRouter._place_by_held_kv(
        items, placement, list(counts), list(held), CAP, max(counts), fit=fit
    )
    return {r: [i.id for i in v] for r, v in out.items()}, expected


def test_without_room_limits_the_placement_is_the_held_kv_one():
    items = [_item(i, t) for i, t in enumerate([300_000, 120_000, 50_000, 9_000])]
    counts, held = [20, 22, 21, 23], [4.1e6, 3.6e6, 4.4e6, 3.9e6]
    plain, _ = _place(items, counts, held, None)
    unknown, _ = _place(items, counts, held, _fit([-1, -1, -1, -1]))
    roomy, _ = _place(items, counts, held, _fit([10**6] * 4, [30] * 4))
    assert plain == unknown == roomy


def test_a_request_goes_only_where_it_fits_and_the_room_is_consumed():
    # Rank 1 has the least held KV (the key's choice) but room for 50k tokens only; rank 3 fits 300k.
    counts, held = [24, 20, 24, 24], [4.6e6, 3.0e6, 4.7e6, 4.5e6]
    room = [
        COST.prompt_pages(20_000),
        COST.prompt_pages(50_000),
        0,
        COST.bind_pages(300_000) + COST.prompt_pages(40_000),
    ]
    items = [_item(1, 300_000), _item(2, 40_000), _item(3, 45_000)]
    out, _ = _place(items, counts, held, _fit(room))
    # Longest first: 300k fits only on rank 3 (its room drops to 40k); 45k fits only on rank 1 (whose room drops to a
    # few pages); 40k then fits only in what is left on rank 3.
    assert out == {0: [], 1: [3], 2: [], 3: [1, 2]}


def test_room_is_consumed_within_the_round():
    room = [COST.bind_pages(100_000) + COST.prompt_pages(10_000) - 1, -1]
    items = [_item(1, 100_000), _item(2, 100_000)]
    out, _ = _place(items, [10, 30], [1e6, 5.4e6], _fit(room, max_rounds=0))
    # Request 1 takes rank 0 (it fits there; rank 1 is near the cap and full of KV), request 2 no longer fits on rank
    # 0 and goes to rank 1, whose room is unknown (never filtered).
    assert out == {0: [1], 1: [2]}


def test_a_request_that_fits_nowhere_stays_unbound_and_smaller_ones_pass():
    room = [COST.prompt_pages(60_000)] * 4
    items = [_item(1, 900_000), _item(2, 50_000)]
    rounds = {}
    fit = _fit(room, rounds=rounds)
    out, _ = _place(items, [20] * 4, [4e6] * 4, fit)
    assert sum(out.values(), []) == [2]
    fit.note_round(items, {r: [i for i in items if i.id in ids] for r, ids in out.items()})
    assert rounds == {1: 1}


def test_window_slots_filter_too():
    out, _ = _place([_item(1, 1_000)], [5, 5], [1e5, 1e5], _fit([10**6, 10**6], [0, 3]))
    assert out == {0: [], 1: [1]}


def test_a_request_unbound_for_max_rounds_reserves_the_roomiest_rank():
    room = [COST.prompt_pages(30_000), 4_000, 2_500, 3_999]
    big, small = _item(7, 900_000), _item(8, 20_000)
    counts, held = [20, 18, 19, 21], [4e6, 2e6, 4e6, 4e6]
    # Not starving yet: the small request goes where the key puts it (rank 1, the least held KV); the big one waits.
    out, _ = _place([big, small], counts, held, _fit(room, rounds={7: 1}, max_rounds=3))
    assert out == {0: [], 1: [8], 2: [], 3: []}
    # Starving (3 rounds unbound) and fitting nowhere: it reserves rank 1 (the most room); the small request must go
    # elsewhere (rank 2: the next best key among the ranks where it fits); the big one still waits.
    out, _ = _place([big, small], counts, held, _fit(room, rounds={7: 3}, max_rounds=3))
    assert out == {0: [], 1: [], 2: [8], 3: []}
    # Once the reserved rank has room for it, it is bound like any request that fits.
    room[1] = COST.prompt_pages(900_000)
    out, _ = _place([big, small], counts, held, _fit(room, rounds={7: 9}, max_rounds=3))
    assert out[1] == [7] and sorted(sum(out.values(), [])) == [
        7,
        8,
    ]  # its room used up: the small one goes elsewhere


def test_a_used_up_room_stays_known():
    fit = _fit([COST.bind_pages(100_000) - 5, -1])
    fit.take(0, 100_000)
    fit.take(1, 100_000)
    assert fit.room_pages == [0, -1] and not fit.fits(0, 1) and fit.fits(1, 10**6)


def test_reservation_off_and_ranks_at_the_cap_are_never_reserved():
    room = [10**6, 10, 10]
    big, small = _item(1, 900_000), _item(2, 1_000)
    # Rank 0 has the most room but is at the cap: rank 1 or 2 is reserved, never rank 0.
    fit = _fit(room, rounds={1: 99}, max_rounds=2)
    reserved, starving = fit.reserve([(900_000, 0, big), (1_000, 1, small)], [CAP, 3, 3], CAP, None)
    assert reserved == {1} and starving == {1}
    # max_rounds 0: no reservation at all.
    off = _fit(room, rounds={1: 99}, max_rounds=0)
    assert off.reserve([(900_000, 0, big)], [3, 3, 3], CAP, None) == (set(), set())


def test_router_keeps_and_forgets_round_counts(monkeypatch):
    monkeypatch.setenv(GEN_FIT_BIND_ENV, "1")
    dist = SimpleNamespace(rank=0, tp_rank=0, tp_size=2, has_cp_helix=False)
    router = DefaultADPRouter(dist=dist)
    router.gen_fit, router.gen_fit_max_rounds = COST, 3

    def states(room):
        return [
            RankState(
                rank=r,
                num_active_requests=10,
                num_active_tokens=2_000_000,
                kv_room_pages=room[r],
                kv_room_slots=10,
            )
            for r in range(2)
        ]

    big = _item(5, 500_000)
    for expected_rounds in (1, 2, 3, 4):
        out, _ = router.route_requests(states([10, 20]), [big], CAP)
        assert sum((v for v in out.values()), []) == [] and router._gen_fit_rounds == {
            5: expected_rounds
        }
    out, _ = router.route_requests(states([10, COST.prompt_pages(500_000)]), [big], CAP)
    assert out[1] == [big] and router._gen_fit_rounds == {}  # bound once it fits, then forgotten


# ------------------------------------------------------------------ executor glue


def _dist(peers):
    dist = SimpleNamespace(
        rank=0, tp_rank=0, tp_size=TP, has_cp_helix=False, cp_config={}, cp_rank=0, cp_size=1
    )
    dist.tp_allgather = lambda data: [list(data)] + [s.serialize() for s in peers[1:]]
    return dist


def _executor(peers, local_room=(-1, -1), active=True):
    ex = object.__new__(pe.PyExecutor)
    ex.enable_attention_dp = True
    ex.dist = _dist(peers)
    ex.adp_router = DefaultADPRouter(dist=ex.dist)
    ex.enable_iter_perf_stats = False
    ex.max_num_active_requests = CAP
    ex.is_benchmark_disagg = False
    ex._mm_encoder_item_scheduling_enabled = False
    ex.num_fetch_requests = 0
    ex.num_fetch_requests_cur_rank = 0
    ex._adp_light_broadcast = False
    ex._enable_non_overlap_adp_forward_intent = True
    ex.should_exclude_last_generation_logits = False
    ex._fast_request_build = False
    ex._fetch_and_enqueue_requests = lambda waiting_queue, total_num_live_requests: None
    if active:
        ex.adp_router.gen_fit, ex.adp_router.gen_fit_max_rounds = COST, 40
        ex.adp_router.kv_room_fn = lambda reqs: local_room
        ex._gen_fit_active, ex._gen_fit_requeued, ex._gen_fit_rounds_held = True, 0, 0
        ex._gen_fit_first_hold_logged = False
    return ex


def _peer(rank, active, held, room_pages, room_slots=20):
    return RankState(
        rank=rank,
        num_active_requests=active,
        num_active_tokens=held,
        kv_room_pages=room_pages,
        kv_room_slots=room_slots,
    )


def _queue(sizes, start=0):
    q = FCFSWaitingQueue()
    priority = getattr(_waiting_queue, "DEFAULT_REQUEST_PRIORITY", None)
    q.add_requests(
        [
            RequestQueueItem(
                start + i,
                SimpleNamespace(num_input_tokens=t, py_scheduling_params=None, priority=priority),
            )
            for i, t in enumerate(sizes)
        ]
    )
    return q


def _ids(q):
    out = []
    while q:
        out.append(q.pop_request().id)
    return out


def _local(n, tokens=150_000):
    return [
        SimpleNamespace(
            state=LlmRequestState.GENERATION_IN_PROGRESS,
            py_orig_prompt_len=tokens,
            max_beam_num_tokens=tokens,
        )
        for _ in range(n)
    ]


def test_requests_that_fit_nowhere_go_back_to_the_front_in_order(monkeypatch):
    monkeypatch.setenv(GEN_FIT_BIND_ENV, "1")
    infos = []
    monkeypatch.setattr(pe.logger, "info", lambda msg, *a, **k: infos.append(str(msg)))
    small = COST.prompt_pages(60_000)
    peers = [
        None,
        _peer(1, 20, 3_000_000, small),
        _peer(2, 20, 3_000_000, small),
        _peer(3, 20, 3_000_000, small),
    ]
    ex = _executor(peers, local_room=(small, 20))
    q = _queue([800_000, 10_000, 700_000, 20_000, 30_000])
    ex._fetch_new_requests(q, _local(20, tokens=150_000))
    assert ex.num_fetch_requests == 3  # the three small ones were bound
    assert _ids(q) == [0, 2]  # the two large ones wait at the front, in arrival order
    assert sum("first hold" in m for m in infos) == 1


def test_knob_off_places_everything(monkeypatch):
    small = COST.prompt_pages(60_000)
    peers = [
        None,
        _peer(1, 20, 3_000_000, small),
        _peer(2, 20, 3_000_000, small),
        _peer(3, 20, 3_000_000, small),
    ]
    ex = _executor(peers, active=False)
    q = _queue([800_000, 10_000, 700_000, 20_000, 30_000])
    ex._fetch_new_requests(q, _local(20))
    assert ex.num_fetch_requests == 5 and len(q) == 0


def _init_executor(scheduler, router_cls=DefaultADPRouter, ctx_late=0):
    ex = object.__new__(pe.PyExecutor)
    ex.enable_attention_dp = True
    ex.dist = SimpleNamespace(rank=0, tp_rank=0, tp_size=TP, has_cp_helix=False)
    ex.adp_router = router_cls(dist=ex.dist)
    ex._ctx_late_bind = ctx_late
    ex.scheduler = scheduler
    ex.kv_cache_manager = SimpleNamespace(tokens_per_block=TPB, _kv_alloc_extra_tokens=EXTRA)
    ex.max_draft_len = DRAFT
    return ex


def test_init_installs_cost_and_room(monkeypatch):
    monkeypatch.setenv(GEN_FIT_BIND_ENV, "1")
    infos = []
    monkeypatch.setattr(pe.logger, "info", lambda msg, *a, **k: infos.append(str(msg)))
    gate = _gate(174_048, 2_611, holders=3)
    sched = SimpleNamespace(_gen_growth_reserve_tokens=GROWTH, _gen_init_headroom=lambda reqs: gate)
    ex = _init_executor(sched)
    ex._init_gen_fit_bind()
    assert (
        ex._gen_fit_active
        and ex.adp_router.gen_fit == COST
        and ex.adp_router.gen_fit_max_rounds == 200
    )
    assert any(GEN_FIT_BIND_ENV in m and "fit-aware" in m for m in infos)
    # A request bound here and still waiting for admission is committed before the room is read.
    waiting = SimpleNamespace(
        state=LlmRequestState.DISAGG_GENERATION_INIT,
        prompt_len=200_000,
        py_max_new_tokens=4096,
        get_num_tokens=lambda beam: 200_000,
    )
    monkeypatch.setattr(pe, "get_draft_token_length", lambda req: DRAFT)
    pages_before, _ = gen_fit_room_of_gate(_gate(174_048, 2_611, holders=3), GROWTH + DRAFT)
    pages, slots = ex._gen_fit_room([waiting])
    assert pages == pages_before - COST.bind_pages(200_000) and slots >= 1


@pytest.mark.parametrize("case", ["no_knob", "no_gate", "late_bind", "no_held_kv"])
def test_init_turns_itself_off_without_its_preconditions(monkeypatch, case):
    warnings = []
    monkeypatch.setattr(pe.logger, "warning", lambda msg, *a, **k: warnings.append(str(msg)))
    if case != "no_knob":
        monkeypatch.setenv(GEN_FIT_BIND_ENV, "1")
    if case == "no_held_kv":
        monkeypatch.setenv(HELD_KV, "0")
    sched = (
        SimpleNamespace(_gen_growth_reserve_tokens=0)
        if case == "no_gate"
        else SimpleNamespace(
            _gen_growth_reserve_tokens=GROWTH, _gen_init_headroom=lambda reqs: None
        )
    )
    ex = _init_executor(sched, ctx_late=2 if case == "late_bind" else 0)
    ex._init_gen_fit_bind()
    assert (
        not ex._gen_fit_active
        and ex.adp_router.gen_fit is None
        and ex.adp_router.kv_room_fn is None
    )
    assert (
        (len(warnings) == 0) if case == "no_knob" else any(GEN_FIT_BIND_ENV in m for m in warnings)
    )
