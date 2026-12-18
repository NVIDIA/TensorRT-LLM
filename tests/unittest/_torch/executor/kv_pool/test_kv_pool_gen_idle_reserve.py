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
"""The idle reserve's readout (gen_side.IDLE_RESERVE_TOKENS; pull and pull_lazy, readout only), on
CPU: a rank whose batch is empty runs the attention-DP pad dummy, 1 + max_total_draft_tokens tokens in every pool
group, and DFlash aborts the generation server when the drafter's block falls outside its pages. The
executor's pad reserve carries such a pad (on by default where this pool holds pages: test_py_executor_adp_pad_reserve);
the pool counts the takes that leave a rank without a live request while a pool group is short of the dummy's pages
(idle_reserve_short) and never refuses to hold for it -- in pull_lazy the pool runs at its limit by design.
GenWorld: four requests fill a rank's 16 pages, every pull held by the movers, each ends."""

__extra_import_path__ = ["."]

import pytest

pytest.importorskip("xxhash")
from gen_fakes import FA_PG, WIN_PG, GenWorld, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only

SLOTS = 16
BLOCKS = 3  # each request: its 3 prompt blocks and a decode page, 4 pages: four fill the rank
FA_RESERVE = 3  # the pad dummy's 8 tokens at the test layout's 4 tokens a block, plus one


@pytest.fixture
def world():
    worlds = []

    def make(writeback="pull_lazy", **kw):
        kw.setdefault("slots", SLOTS)
        kw.setdefault("win_slots", 8)  # (two a request: four fill it too)
        w = GenWorld(
            writeback=writeback,
            pages_per_step=4,
            lead_s=0.0,
            partial_release=True,
            win_pages=2,
            window_release=True,
            release_window=True,
            **kw,
        )
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def fill(w, n: int = 4, end: int = 4) -> int:
    """`n` requests of BLOCKS blocks on rank 0, every pull held by the movers; the first `end` of them end. Returns how
    many were held at their takes."""
    for mover in w.movers.values():
        mover.hold = True
    reqs = [w.request(100 + i, blocks=BLOCKS, max_new=1) for i in range(n)]
    for req in reqs:
        w.receive(req)
    w.step(1)
    held = sum(1 for req in reqs[:end] if not w.terminate(req))
    w.step(gs.RELEASE_AFTER_TICKS + 2)
    return held


def test_the_reserve_is_the_pad_dummy_s_pages():
    groups = gs.PoolGroups(layers={}, fa=0, win=(1,), stats=dict)
    assert gs.idle_reserve(groups, 32, 8) == {
        0: 2,
        1: gs.IDLE_RESERVE_WINDOW_PAGES,
    }  # Muse Spark: DFlash 7
    assert gs.idle_reserve(groups, 4, 8) == {0: 3, 1: gs.IDLE_RESERVE_WINDOW_PAGES}
    assert gs.idle_reserve(gs.PoolGroups(layers={}, fa=2, win=(), stats=dict), 32, 1) == {2: 2}


@pytest.mark.parametrize("writeback", ("pull_lazy", "pull"))
def test_the_last_take_into_a_full_rank_is_counted_and_every_request_is_still_held(
    world, writeback
):
    w = world(
        writeback=writeback, **({"hold_valve": True, "hold_s": 0.05} if writeback == "pull" else {})
    )
    assert w.pool.idle_reserve == {FA_PG: FA_RESERVE, WIN_PG: gs.IDLE_RESERVE_WINDOW_PAGES}
    assert fill(w) == 4  # held, all of them: never refused for the reserve
    c = w.pool.counts
    assert c["idle_reserve_short"] == 1 and c[f"idle_reserve_short_pg{FA_PG}"] == 1
    assert w.kvms[0].fits(
        FA_RESERVE
    )  # (the pad dummy's pages are not free: the executor's pad reserve carries it)
    line = w.pool.stats()["idle_reserve"]
    assert line == {
        "pages": {str(FA_PG): FA_RESERVE, str(WIN_PG): gs.IDLE_RESERVE_WINDOW_PAGES},
        "short": 1,
        "pad_reserve_takeovers": None,
    }


def test_a_take_while_another_request_still_decodes_is_not_counted(world):
    w = world(fit_need=True)
    assert fill(w, end=3) == 3 and "idle_reserve_short" not in w.pool.counts


def test_a_roomy_rank_is_never_short(world):
    w = world(slots=4 * SLOTS, win_slots=32)
    assert fill(w) == 4 and "idle_reserve_short" not in w.pool.counts


def test_the_executor_s_pad_reserve_takeovers_are_on_the_stats_line(world):
    w = world()
    w.pool._pad_takeovers = lambda: 3
    assert w.pool.stats()["idle_reserve"]["pad_reserve_takeovers"] == 3


def test_d2h_has_no_pool_groups_and_no_readout(world):
    w = GenWorld(pages_per_step=2, lead_s=0.0)
    try:
        assert w.pool.idle_reserve == {} and w.pool.stats()["idle_reserve"]["pages"] == {}
    finally:
        w.close()
