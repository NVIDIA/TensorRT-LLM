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
"""Fit-aware late binding (TLLM_ADP_GEN_FIT_BIND) with pull_lazy, on CPU (gen_side.FIT_NEED_ENV).

A request that fits on no rank's KV room stays unbound in the shared queue: it never reaches the gen-init gate, so
it reports no need, and pull_lazy's watermark (10 % free) never pulls the keepers it waits behind -- every rank
between 10 % free and its size, it waits forever. With TRTLLM_KV_POOL_GEN_FIT_NEED=1 the rank GenFitRound.reserve's
rule picks (most room, then fewest requests, then lowest rank: the same on every rank) runs its gate's refusal for the
oldest unbound request (py_executor `_kv_pool_fit_need`): the pool hears the missing pages as a refused admission's,
the directory pulls that rank's oldest keepers, and the request fits there.

Here: two pull_lazy ranks of 64 full-attention pages each over the real Directory and movers (GenWorld), 12 keepers of
4 pages a rank (16 free, 25 %); a request of 30 pages fits on neither. Each round builds each rank's real gen-init gate
(scheduler_v2._GenInitHeadroom, one decoding request holding KV) from its pages, its room (adp_router's
gen_fit_room_of_gate) and the allgathered RankStates, binds the request where it fits, else runs the hook on every
rank. Off, it never binds; on, rank 0 alone reports and it binds there."""

__extra_import_path__ = ["."]

from types import SimpleNamespace

import pytest

pytest.importorskip("xxhash")
from gen_fakes import FA_PG, GEN_MACHINE, WIN_PG, GenWorld, gs  # noqa: E402

from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2 as sv2  # noqa: E402
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    GenFitCost,
    RankState,  # noqa: E402
    gen_fit_room_of_gate,
)

pytestmark = pytest.mark.cpu_only

TPB = 4  # the test layout's tokens per block
CAP = 8  # the gate's growth cap (tokens)
PROMPT = 29 * TPB  # the waiting request: 30 full-attention pages
KEEPERS = 12  # a rank's finished chains (3 blocks + 1 decode page: 4 pages each)


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        w = GenWorld(
            ranks=2,
            writeback="pull_lazy",
            slots=64,
            win_slots=256,
            win_pages=2,
            release_window=True,
            window_release=True,
            partial_release=True,
            **kw,
        )
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def keepers(w):
    for rank in (0, 1):
        reqs = [w.request(100 * (rank + 1) + i, 3, rank=rank, max_new=8) for i in range(KEEPERS)]
        for req in reqs:
            w.receive(req, rank)
        w.step(2)
        for req in reqs:
            assert not w.terminate(req, rank)
    w.step(2)


def gate_of(w, rank: int):
    """The rank's real gen-init gate over its free pages now, one decoding request holding KV (`hold`)."""
    stats = w.kvms[rank].stats()
    gate = sv2._GenInitHeadroom(
        {FA_PG: (stats[FA_PG][1], [None]), WIN_PG: (stats[WIN_PG][1], [TPB])}, TPB, CAP
    )
    gate.hold(
        SimpleNamespace(py_max_new_tokens=CAP, prompt_len=TPB, get_num_tokens=lambda beam=0: TPB), 0
    )
    return gate


def executor(w, rank: int):
    py_executor = pytest.importorskip("tensorrt_llm._torch.pyexecutor.py_executor")
    ex = SimpleNamespace(
        _kv_pool_gen=w.pools[rank],
        dist=SimpleNamespace(tp_rank=rank),
        scheduler=SimpleNamespace(_gen_init_headroom=lambda active: gate_of(w, rank)),
        kv_cache_manager=SimpleNamespace(_kv_alloc_extra_tokens=0),
        max_draft_len=0,
    )
    ex.hook = py_executor.PyExecutor._kv_pool_fit_need.__get__(ex)
    return ex


def bind(w, rounds: int):
    """Fit-aware rounds until the waiting request fits on a rank (its rank and the round) or `rounds` pass (None)."""
    cost = GenFitCost(tokens_per_block=TPB, extra_tokens=0, growth_pages=-(-CAP // TPB) + 1)
    item = SimpleNamespace(id=9, request=SimpleNamespace(num_input_tokens=PROMPT, max_tokens=8))
    executors = [executor(w, r) for r in (0, 1)]
    for i in range(rounds):
        states = [
            RankState(
                rank=r,
                num_active_requests=KEEPERS,
                kv_room_pages=gen_fit_room_of_gate(gate_of(w, r), CAP)[0],
            )
            for r in (0, 1)
        ]
        fits = [s.rank for s in states if cost.prompt_pages(PROMPT) <= s.kv_room_pages]
        if fits:
            return fits[0], i
        for (
            ex
        ) in executors:  # every rank runs the hook after the round; the picked one alone reports
            ex.hook([item], states, [])
        w.step(1)
    return None


def test_unbound_fit_requests_stall_pull_lazy_without_the_report(world):
    w = world()
    keepers(w)
    assert all(
        w.kvms[r].stats()[FA_PG][1] == 16 for r in (0, 1)
    )  # 25 % free: above the 10 % watermark
    assert bind(w, 200) is None  # fits nowhere, reports nothing, nothing is pulled: it waits
    assert not w.movers[GEN_MACHINE].pulls and "fit_need_reports" not in w.pools[0].counts


def test_the_roomiest_rank_reports_the_unbound_request_s_need_and_the_directory_pulls_its_keepers(
    world,
):
    w = world(fit_need=True)
    keepers(w)
    got = bind(w, 200)
    assert (
        got is not None and got[0] == 0
    )  # it fits on rank 0, the rank the reserve rule picks (tie: lowest)
    p0, p1 = w.pools
    assert p0.counts["fit_need_reports"] >= 1 and "fit_need_reports" not in p1.counts
    pulled = {int(t["rid"]) for t in w.movers[GEN_MACHINE].pulls}
    assert pulled and all(
        100 <= rid < 100 + KEEPERS for rid in pulled
    )  # rank 0's oldest keepers only
    assert not w.kvms[0].early and not w.kvms[1].early  # nothing freed before it landed


def test_the_switch_is_pull_lazy_only_and_off_unless_1(monkeypatch):
    monkeypatch.delenv(gs.FIT_NEED_ENV, raising=False)
    assert not gs.fit_need_on("pull_lazy")
    monkeypatch.setenv(gs.FIT_NEED_ENV, "1")
    assert gs.fit_need_on("pull_lazy") and not gs.fit_need_on("pull") and not gs.fit_need_on("d2h")
    monkeypatch.setenv(gs.FIT_NEED_ENV, "0")
    assert not gs.fit_need_on("pull_lazy")


def test_a_pull_rank_never_reports_whatever_the_switch(world):
    w = GenWorld(writeback="pull", slots=64, fit_need=True)
    try:
        assert w.pool.fit_need is False
        ex = executor(w, 0)
        states = [RankState(rank=0, num_active_requests=1, kv_room_pages=1)]
        ex.hook(
            [SimpleNamespace(id=1, request=SimpleNamespace(num_input_tokens=PROMPT))], states, []
        )
        assert "fit_need_reports" not in w.pool.counts and "deficit_reports" not in w.pool.counts
    finally:
        w.close()
