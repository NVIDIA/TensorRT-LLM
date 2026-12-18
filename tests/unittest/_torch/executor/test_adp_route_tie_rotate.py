# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact ties of the held-KV placement rotate by request id (TLLM_ADP_ROUTE_TIE_ROTATE=1, with
TLLM_ADP_ROUTE_BY_HELD_KV=1, generation server), so the unified pool's holds can leave the placement key
(TLLM_ADP_ROUTE_HELD_POOL off) without the rank-0 pile-up coming back.

Covered, CPU only:
* the knob's parsing;
* an exact tie (idle ranks) goes to the rank first from the request's id mod the ranks with the knob, to the lowest
  rank without it; a placement without ties is the same either way;
* a 16-rank world of the pool's holds (fit-aware late binding on, the pool's holds outside the key): an idle stretch
  of single requests that finish at once and stay held for their pulls, then a burst and a steady stream of decodes.
  With the knob no rank is ever bound past its fit room, the idle stretch spreads evenly, and the active batch's
  max / mean over the ranks stays at most 1.3 on average (1.5 in any round); without it the idle stretch piles onto
  the lowest ranks. Built so the reverse run (the code before the knob) fails on the placement, not on a name: the
  knob is set by the env only.
"""

import random
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    GEN_FIT_BIND_ENV,
    ROUTE_HELD_POOL_ENV,
    DefaultADPRouter,
    GenFitCost,
    GenFitRound,
)

pytestmark = pytest.mark.cpu_only

HELD_KV = "TLLM_ADP_ROUTE_BY_HELD_KV"
ROTATE = "TLLM_ADP_ROUTE_TIE_ROTATE"  # (by name: the reverse run's module has no constant for it)
TP, CAP, TPB, CAPACITY = 16, 64, 32, 40_000
COST = GenFitCost(tokens_per_block=TPB, extra_tokens=8, growth_pages=40)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name in (
        GEN_FIT_BIND_ENV,
        ROUTE_HELD_POOL_ENV,
        ROTATE,
        "TLLM_ADP_CTX_LATE_BIND",
        "TLLM_ADP_ROUTE_BY_REMAINING",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(HELD_KV, "1")


def _item(req_id, tokens):
    return SimpleNamespace(
        id=req_id, request=SimpleNamespace(num_input_tokens=tokens, py_scheduling_params=None)
    )


def _place(items, counts, held, fit=None):
    placement = {r: [] for r in range(len(counts))}
    out, _ = DefaultADPRouter._place_by_held_kv(
        items, placement, list(counts), list(held), CAP, max(counts), fit=fit
    )
    return {r: [i.id for i in v] for r, v in out.items() if v}


def test_knob_parsing(monkeypatch):
    from tensorrt_llm._torch.pyexecutor.scheduler import adp_router

    rotate = getattr(adp_router, "route_tie_rotate", lambda: False)
    assert not rotate()
    monkeypatch.setenv(ROTATE, "1")
    assert rotate()
    monkeypatch.setenv(ROTATE, "on")
    with pytest.raises(ValueError):
        rotate()


@pytest.mark.parametrize("knob", [False, True])
def test_an_exact_tie_goes_by_request_id_with_the_knob_and_to_the_lowest_rank_without(
    monkeypatch, knob
):
    if knob:
        monkeypatch.setenv(ROTATE, "1")
    went = [next(iter(_place([_item(i, 90_000)], [0] * TP, [0] * TP))) for i in (0, 5, 17, 31)]
    assert went == ([0, 5, 1, 15] if knob else [0, 0, 0, 0])


def test_a_placement_without_ties_is_the_same_either_way(monkeypatch):
    items = [_item(i, t) for i, t in enumerate([300_000, 120_000, 50_000, 9_000])]
    counts, held = [20, 22, 21, 23], [4.1e6, 3.6e6, 4.4e6, 3.9e6]
    off = _place(items, counts, held)
    monkeypatch.setenv(ROTATE, "1")
    assert _place(items, counts, held) == off


class _World:
    """16 generation ranks of CAPACITY full-attention pages each: active decodes hold their prompt pages and a growth
    reserve; a finished request's pages stay held for its pulls (the pool's holds, outside the placement key) for
    `hold` rounds. Every round the room each rank reports is what the gen-init gate would see (its capacity less every
    held and active page and reserve, less the next request's own reserve), and the router binds by the held-KV key
    with fit-aware late binding (GenFitRound): a request that fits nowhere stays unbound (counted)."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.active = [[] for _ in range(TP)]  # [pages, rounds left]
        self.held = [[] for _ in range(TP)]  # [pages, rounds left]
        self.next_id = 1000
        self.placed = [0] * TP
        self.over_fit = 0
        self.unbound = 0

    def room(self, rank):
        used = sum(p for p, _ in self.active[rank]) + sum(p for p, _ in self.held[rank])
        return max(CAPACITY - used - COST.growth_pages * (len(self.active[rank]) + 1), 0)

    def round(self, sizes, decode, hold):
        items = []
        for tokens in sizes:
            items.append(_item(self.next_id, tokens))
            self.next_id += 1
        fit = GenFitRound(
            cost=COST,
            room_pages=[self.room(r) for r in range(TP)],
            room_slots=[-1] * TP,
            rounds={},
            max_rounds=0,
        )
        counts = [len(a) for a in self.active]
        kv = [sum(p for p, _ in a) * TPB for a in self.active]
        out, _ = DefaultADPRouter._place_by_held_kv(
            items, {r: [] for r in range(TP)}, counts, kv, CAP, max(counts), fit=fit
        )
        bound = 0
        for rank, placed in out.items():
            for it in placed:
                pages = COST.prompt_pages(it.request.num_input_tokens)
                self.over_fit += pages > self.room(rank)
                self.active[rank].append([pages, decode()])
                self.placed[rank] += 1
                bound += 1
        self.unbound += len(items) - bound
        for rank in range(TP):
            going = []
            for pages, left in self.active[rank]:
                if left <= 1:
                    self.held[rank].append([pages, hold])
                else:
                    going.append([pages, left - 1])
            self.active[rank] = going
            self.held[rank] = [[p, h - 1] for p, h in self.held[rank] if h > 1]


def _ratio(xs):
    mean = sum(xs) / len(xs)
    return max(xs) / mean if mean > 0 else 1.0


def _run(seed):
    """The idle stretch (48 single requests that finish at once, held 64 rounds), then a burst of 160 decodes and 60
    rounds of 4 new ones (30-60 rounds each, held 16): (the idle stretch's placements per rank, the active batch's
    max / mean per round while the ranks hold at least 4 decodes each on average, the world)."""
    w = _World(seed)
    for _ in range(48):
        w.round([w.rng.randint(60_000, 120_000)], lambda: 1, 64)
    idle = list(w.placed)
    ratios = []
    w.round([w.rng.randint(20_000, 100_000) for _ in range(160)], lambda: w.rng.randint(30, 60), 16)
    for _ in range(60):
        w.round(
            [w.rng.randint(20_000, 100_000) for _ in range(4)], lambda: w.rng.randint(30, 60), 16
        )
        active = [len(a) for a in w.active]
        if sum(active) >= 4 * TP:
            ratios.append(_ratio(active))
    return idle, ratios, w


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_with_the_knob_and_without_the_pools_holds_in_the_key_the_batches_stay_even_within_the_fit(
    monkeypatch, seed
):
    monkeypatch.setenv(ROTATE, "1")
    idle, ratios, w = _run(seed)
    assert _ratio(idle) <= 1.3, (
        f"idle stretch placements {idle}"
    )  # behaviour first (the reverse run fails here)
    assert ratios and sum(ratios) / len(ratios) <= 1.3 and max(ratios) <= 1.5, ratios
    assert w.over_fit == 0  # no rank was ever bound past its fit room


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_without_the_knob_the_idle_stretch_piles_onto_the_lowest_ranks(seed):
    idle, _ratios, w = _run(seed)
    assert _ratio(idle) >= 3.0, idle  # rank 0 first, then 1, 2 as each one's room runs out
    assert w.over_fit == 0  # the fit still holds: the pile-up is placement, not overflow
