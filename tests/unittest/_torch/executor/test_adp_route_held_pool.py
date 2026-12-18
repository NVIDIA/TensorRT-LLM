# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The unified KV pool's held pages in the held-KV placement key (TLLM_ADP_ROUTE_HELD_POOL=1, with
TLLM_ADP_ROUTE_BY_HELD_KV=1, generation server).

Covered, CPU only:
* the knob's parsing; the rank-state payload carries ``pool_held_tokens`` only under the knob (alone and with the fit
  binding's two room fields);
* ``create_rank_state`` reads the generation pool's ``held_kv_tokens`` under the knob (0 without a pool, nothing
  read without the knob or by-remaining);
* the placement: an idle round's request goes to the rank that holds the least pool KV, not the lowest rank (a
  warm-up: every rank empty of active requests, rank 0 holding 88.5 % of its pool for pulls); rounds of one
  request each, whose finished chains stay held where they went, spread over the ranks instead of all going to rank
  0; the active requests' mean KV still scales the KV term (pool holds are no request); without pool holds the
  placement is the held-KV one.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.kv_pool import gen_side
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    GEN_FIT_BIND_ENV,
    ROUTE_HELD_POOL_ENV,
    DefaultADPRouter,
    RankState,
    route_held_pool,
)

pytestmark = pytest.mark.cpu_only

HELD_KV = "TLLM_ADP_ROUTE_BY_HELD_KV"
CAP = 32


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name in (
        GEN_FIT_BIND_ENV,
        ROUTE_HELD_POOL_ENV,
        "TLLM_ADP_CTX_LATE_BIND",
        "TLLM_ADP_ROUTE_BY_REMAINING",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(HELD_KV, "1")


def test_knob_parsing(monkeypatch):
    assert not route_held_pool()
    monkeypatch.setenv(ROUTE_HELD_POOL_ENV, "1")
    assert route_held_pool()
    monkeypatch.setenv(ROUTE_HELD_POOL_ENV, "on")
    with pytest.raises(ValueError):
        route_held_pool()


@pytest.mark.parametrize("fit", [False, True])
def test_rank_state_roundtrip_carries_the_pool_holds_only_under_the_knob(monkeypatch, fit):
    if fit:
        monkeypatch.setenv(GEN_FIT_BIND_ENV, "1")
    state = RankState(
        rank=2,
        num_active_requests=5,
        num_active_tokens=900_000,
        num_retiring_requests=1,
        kv_room_pages=777,
        kv_room_slots=3,
        pool_held_tokens=5_200_000,
    )
    plain = state.serialize()
    assert RankState.deserialize(plain).pool_held_tokens == 0  # not exchanged without the knob
    monkeypatch.setenv(ROUTE_HELD_POOL_ENV, "1")
    payload = state.serialize()
    assert len(payload) == len(plain) + 1
    back = RankState.deserialize(payload)
    assert back.pool_held_tokens == 5_200_000
    assert (
        back.rank,
        back.num_active_requests,
        back.num_active_tokens,
        back.num_retiring_requests,
    ) == (2, 5, 900_000, 1)
    assert (back.kv_room_pages, back.kv_room_slots) == ((777, 3) if fit else (-1, -1))
    assert back.iter_stats == state.iter_stats
    with pytest.raises(ValueError):
        RankState.deserialize(payload[:4])


def _router():
    return DefaultADPRouter(dist=SimpleNamespace(rank=1, tp_rank=1, tp_size=4, has_cp_helix=False))


def _active(tokens):
    return [SimpleNamespace(max_beam_num_tokens=t, py_orig_prompt_len=t) for t in tokens]


@pytest.mark.parametrize("knob", [False, True])
def test_create_rank_state_reads_the_generation_pools_held_kv(monkeypatch, knob):
    if knob:
        monkeypatch.setenv(ROUTE_HELD_POOL_ENV, "1")
    pool = SimpleNamespace(held_kv_tokens=lambda: 162_751 * 32)
    monkeypatch.setattr(gen_side, "active", lambda: pool)
    st = _router().create_rank_state(_active([1000, 2000]), [])
    assert st.num_active_tokens == 3000 and st.pool_held_tokens == (162_751 * 32 if knob else 0)
    monkeypatch.setattr(gen_side, "active", lambda: None)
    assert (
        _router().create_rank_state(_active([1000]), []).pool_held_tokens == 0
    )  # no generation pool


def _item(req_id, tokens):
    return SimpleNamespace(
        id=req_id, request=SimpleNamespace(num_input_tokens=tokens, py_scheduling_params=None)
    )


def _place(items, counts, held, pool=None):
    placement = {r: [] for r in range(len(counts))}
    out, _ = DefaultADPRouter._place_by_held_kv(
        items, placement, list(counts), list(held), CAP, max(counts or [0]), pool_held=pool
    )
    return {r: [i.id for i in v] for r, v in out.items()}


def test_an_idle_round_goes_to_the_rank_holding_the_least_pool_kv():
    # Every rank empty of active requests; rank 0 holds 162,751 pages for pulls, rank 2 a little.
    pool = [162_751 * 32, 0, 20_000, 0]
    assert _place([_item(1, 110_000)], [0] * 4, [0] * 4) == {
        0: [1],
        1: [],
        2: [],
        3: [],
    }  # (the lowest rank)
    assert _place([_item(1, 110_000)], [0] * 4, [0] * 4, pool) == {0: [], 1: [1], 2: [], 3: []}


@pytest.mark.parametrize("knob", [False, True])
def test_rounds_of_one_request_whose_chains_stay_held_spread_over_the_ranks(knob):
    """That warm-up in small: each round places one long request on otherwise idle ranks; it finishes at
    once and its chain stays held where it went (the pulls are slower). Without the pool holds in the key every
    request goes to rank 0; with them each goes to the rank holding the least."""
    pool = [0] * 4
    went = []
    for i in range(8):
        tokens = 100_000 + 1000 * i
        out = _place([_item(i, tokens)], [0] * 4, [0] * 4, pool if knob else None)
        rank = next(r for r, v in out.items() if v)
        went.append(rank)
        pool[rank] += tokens  # (finished: held for its pulls)
    assert went == ([0, 1, 2, 3, 0, 1, 2, 3] if knob else [0] * 8)


def test_pool_holds_weigh_in_the_load_but_not_in_the_mean_kv_per_request():
    """Ranks 0 and 1 run the same requests, rank 0 holds a large chain for its pulls: the new request goes to rank 1.
    The mean KV per request is the active requests' own -- with pool holds in it every rank would look nearly empty
    of KV and the slot term alone would decide: here rank 2, with fewer slots used but far more active KV, would win."""
    counts, held = [10, 10, 8], [1_000_000, 1_000_000, 3_000_000]
    pool = [6_000_000, 0, 0]
    out = _place([_item(1, 50_000)], counts, held, pool)
    assert out == {0: [], 1: [1], 2: []}
    assert _place([_item(1, 50_000)], counts, held) == {
        0: [1],
        1: [],
        2: [],
    }  # (rank 0: held KV ties, lowest rank)


def test_route_requests_passes_the_allgathered_pool_holds(monkeypatch):
    monkeypatch.setenv(ROUTE_HELD_POOL_ENV, "1")
    states = [
        RankState(rank=r, num_active_requests=0, num_active_tokens=0, pool_held_tokens=h)
        for r, h in enumerate([5_000_000, 0, 300_000, 0])
    ]
    out, _ = _router().route_requests(states, [_item(7, 90_000)], CAP)
    assert {r: [x.id for x in v] for r, v in out.items()} == {0: [], 1: [7], 2: [], 3: []}
