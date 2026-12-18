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
"""The pad dummy's backstop (KEEP_PAD_RELEASE_ENV on the generation ranks, the directory's
keep_pad_release): in pool-full (pull_lazy with keep_on_gen) a rank whose kept chains fill a pool group and that has
no live request cannot take the attention-DP pad dummy, so its DEP group schedules empty batches (in one run:
25,273 "Cannot allocate ADP pad dummy", nothing demoted for minutes). Its room says pad_short and the directory
releases its oldest kept chain by the pool's LRU at once: the dummy fits and the rank admits again within a bounded
number of steps. Off, the same world stays stuck: the demotes the watermark started never get to go here (a quiet
window of 29 s in 30 holds every pull back), as nothing was demoted in that run. A chain whose pull is in flight is
never released (I77: no pull of released pages) -- with every kept chain's pulls in flight the backstop waits
(keep_pad_none)."""

__extra_import_path__ = ["."]

import pytest

pytest.importorskip("xxhash")
from gen_fakes import GenWorld, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only

STEPS = 40  # 2 s of the world's steps: bounded, far under any pull's deadline (30 s)
KEPT = 4  # chains rank 0 keeps: 2 window pages each fill its 8


def world(pad: bool, quiet_s: float = 29.0, hold: bool = False) -> GenWorld:
    """Two DEP ranks of one instance, pool-full on both sides (the directory's keep_on_gen set on it: GenWorld's
    keep_on_gen is the pools'), FA low water 2 of a rank's 64 pages, no band; 8 window pages a rank, 2 a request;
    `quiet_s` of every 30 s no pull goes (29: none in these 2 s); `hold`: every mover holds the pulls it gets."""
    w = GenWorld(
        ranks=2,
        writeback="pull_lazy",
        keep_on_gen=True,
        pad_release=pad,
        win_slots=8,
        win_pages=2,
        keep_low_water_share=2 / 64,
        keep_early_band_share=0.0,
        keep_pad_release=pad,
        demote_small_tokens=0,
        quiet_s=quiet_s,
    )
    w.d.keep_on_gen = True
    for mover in w.movers.values():
        mover.hold = hold
    return w


def dummy_fits(w: GenWorld, rank: int) -> bool:
    """The attention-DP pad dummy (the pool's idle reserve: its full-attention pages, 2 window pages) fits."""
    want = w.pools[rank].idle_reserve
    return not w.kvms[rank].fits(want[0])


@pytest.mark.parametrize("pad", [True, False])
def test_a_rank_its_kept_chains_fill_gets_the_pad_dummy_and_admits_within_bounded_steps(pad):
    w = world(pad)
    try:
        reqs = [w.request(10 + i, 4, rank=0) for i in range(KEPT)]
        for req in reqs:
            w.receive(req, rank=0)
        live = w.request(50, 4, rank=1)  # rank 1 decodes all along: the group needs rank 0's dummy
        w.receive(live, rank=1)
        w.step()
        for req in reqs:
            assert not w.terminate(req, rank=0)  # kept
        assert w.pools[0].idle_reserve == {0: 3, 1: 2} and not dummy_fits(w, 0)
        for step in range(STEPS):
            if dummy_fits(w, 0):
                break
            w.step()
        if not pad:
            assert not dummy_fits(w, 0) and not w.d.counts.get(
                "keep_pad_drops"
            )  # stuck: the group's empty batches
            assert w.admit(90, 2, rank=0) is None
            return
        assert dummy_fits(w, 0), f"no room for the pad dummy after {STEPS} steps"
        assert w.d.counts["keep_pad_drops"] == 1 and w.d.counts["keep_pad_drop_blocks"] == 4
        assert w.pools[0].counts["pad_short_reports"] >= 1
        assert w.admit(90, 2, rank=0) is not None  # and it admits again
        kept = w.d.keep_stats()
        assert (kept["pad_drops"], kept["held"] + kept["demoting"]) == (
            1,
            KEPT - 1,
        )  # one chain released, not all
        assert all(
            not w.pools[r].counts.get("pad_short_reports") for r in (1,)
        )  # (a rank with a live request)
    finally:
        w.close()


def test_a_chain_whose_pull_is_in_flight_is_never_released_for_the_dummy():
    """No quiet, every mover holds its pulls: the watermark's demotes of all four chains are in flight -- the
    backstop releases none of them (keep_pad_none), whatever the dummy needs."""
    w = world(True, quiet_s=0.0, hold=True)
    try:
        reqs = [w.request(10 + i, 4, rank=0) for i in range(KEPT)]
        for req in reqs:
            w.receive(req, rank=0)
        w.step()
        for req in reqs:
            assert not w.terminate(req, rank=0)
        w.step(10)
        assert (
            not dummy_fits(w, 0)
            and w.d.counts.get("keep_pad_none")
            and not w.d.counts.get("keep_pad_drops")
        )
        assert all(
            x.task is not None
            for rid in w.d._lazy_held["g/0"]
            for x in w.d._gen_owned(w.d.reqs[rid])
        )
    finally:
        w.close()


def test_the_switch_is_on_unless_0(monkeypatch):
    monkeypatch.delenv(gs.KEEP_PAD_RELEASE_ENV, raising=False)
    assert gs.keep_pad_release_on()
    monkeypatch.setenv(gs.KEEP_PAD_RELEASE_ENV, "0")
    assert not gs.keep_pad_release_on()
