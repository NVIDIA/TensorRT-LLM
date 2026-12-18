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
"""gen_side.py's part of the dirty-byte budget (KEEP_BUDGET_ENV, the directory's keep_budget):
in pull mode too the rank sends `room` reports, each answered `room_eta` -- its pulls in flight and their expected
landings -- and `fit_reclaim_pages(horizon_s)` counts the pages that come back within the horizon (held requests
ready to close, pulls expected to land) for py_executor's fit check; FIT_NEED_ENV works in pull mode with it."""

__extra_import_path__ = ["."]

import pytest
from gen_fakes import GEN_MACHINE, STEP_S, GenWorld, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        w = GenWorld(writeback="pull", **kw)
        w.movers[GEN_MACHINE].hold = True  # no landing: the pulls stay in flight
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def ended(w, rid: int, blocks: int):
    req = w.request(rid, blocks)
    w.receive(req)
    w.step()
    assert not w.terminate(req)  # held: its pulls in flight
    return req


def test_in_pull_mode_with_the_budget_rooms_go_and_each_is_answered_with_the_pulls_in_flight(world):
    """A held request's pulls in flight: the rank's rooms go (pull mode sends none without the budget) and the
    directory answers each with them. Expected within a step (P 80 pages/s here) and still not landed 1.2 s later
    (the mover holds them), they are overdue: however long the horizon, they count no more."""
    w = world(keep_budget=True)
    ended(w, 1, 8)
    w.step(int(1.2 / STEP_S))
    assert w.rooms() and w.pool.counts["room_etas"] >= 1
    st = w.pool.stats()["keep_budget"]
    assert st["on"] and st["pulls_in_flight"] >= 1 and st["room"] is not None
    assert sum(pages for pages, _ in w.pool._eta) == 8 and w.pool.fit_reclaim_pages(3600.0) == 0
    assert w.d.counts["kb_room_etas"] >= 1


def test_a_pull_that_lands_leaves_the_next_answer(world):
    w = world(keep_budget=True)
    ended(w, 1, 8)
    w.step(int(1.2 / STEP_S))
    assert sum(pages for pages, _ in w.pool._eta) == 8
    w.movers[GEN_MACHINE].hold = False
    w.movers[GEN_MACHINE].release()  # (the pulls land; the next room's answer has none in flight)
    w.step(int(2.5 / STEP_S))
    assert w.pool._eta == [] and w.pool.fit_reclaim_pages(3600.0) == 0


def test_without_the_budget_pull_mode_sends_no_room_and_reclaims_nothing(world):
    w = world()
    ended(w, 1, 8)
    w.step(int(1.2 / STEP_S))
    assert (
        w.rooms() == []
        and w.pool.fit_reclaim_pages(3600.0) == 0
        and "keep_budget" not in w.pool.stats()
    )
    assert not w.pool.counts.get("room_etas")


def test_the_switch_and_fit_need_in_pull_mode(monkeypatch):
    monkeypatch.setenv(gs.FIT_NEED_ENV, "1")
    monkeypatch.delenv(gs.KEEP_BUDGET_ENV, raising=False)
    assert not gs.keep_budget_on() and not gs.fit_need_on("pull") and gs.fit_need_on("pull_lazy")
    monkeypatch.setenv(gs.KEEP_BUDGET_ENV, "1")
    assert gs.keep_budget_on() and gs.fit_need_on("pull") and not gs.fit_need_on("d2h")
