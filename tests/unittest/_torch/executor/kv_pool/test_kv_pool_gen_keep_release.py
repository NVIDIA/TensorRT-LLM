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
"""TRTLLM_KV_POOL_KEEP_ON_GEN=1 on a generation rank: every due release row goes at
the next step boundary -- a chain whose full-attention blocks all have rows is handed back whole (one close), else
each contiguous range with rows through release_block_pages -- outside MAX_RELEASES and the close budget (both still
pace everything else: the window releases). A burst of whole chains and a burst of partial ranges each go in one
step; with the switch off the cap and the budget spread them (the ablation: these tests fail). Under admission
pressure (seeds), no admission waits on pages a release left undone. The stats line's keep_release readout."""

__extra_import_path__ = ["."]

import random

import pytest

pytest.importorskip("xxhash")
from ctx_fakes import FA  # noqa: E402
from gen_fakes import GenWorld, gs  # noqa: E402

pytestmark = pytest.mark.cpu_only

BLOCKS = 4  # one segment of the test layout: one pull
COST = 1.1e-4  # the executor's close of a released request a block, here (s)


def still_clock() -> float:
    return 0.0  # the pools' release timers: never moving (the tests' budgets are the model's, not measured)


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        kw.setdefault("close_s_per_block", COST)
        w = GenWorld(
            writeback="pull",
            pages_per_step=4,
            lead_s=0.0,
            partial_release=True,
            window_release=True,
            release_window=True,
            win_pages=2,
            **kw,
        )
        for pool in w.pools:
            pool._perf = still_clock
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


def flat(v):
    if isinstance(v, dict):
        for x in v.values():
            yield from flat(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from flat(x)
    else:
        yield int(v)


def held(w, n: int, blocks: int, first: int = 100):
    """`n` requests of `blocks` blocks held at their end for their pulls (held by the movers), past their post-hold
    releases."""
    for mover in w.movers.values():
        mover.hold = True
    reqs = [w.request(first + i, blocks=blocks, max_new=1) for i in range(n)]
    for req in reqs:
        w.receive(req)
    w.step(1)
    for req in reqs:
        assert not w.terminate(req)
    urids = {str(r.py_request_id) for r in reqs}
    w.until(lambda: {t["rid"] for m in w.movers.values() for t in m.pulls} >= urids)
    w.step(gs.RELEASE_AFTER_TICKS + 1)
    assert len(w.pool._held) == n
    return reqs


def land(w, pred=lambda task: True) -> int:
    """The held pulls `pred` takes land now (the rest stay held); how many landed."""
    n = 0
    for mover in w.movers.values():
        keep = []
        for task, payload in mover.held:
            if pred(task):
                mover._check(task, payload)
                n += 1
            else:
                keep.append((task, payload))
        mover.held = keep
    return n


def first_segments(w):
    """A predicate: the pull of each held request's first segment (its blocks' pages 0 .. BLOCKS - 1)."""
    heads = {int(p) for c in w.kvms[0].kv_cache_map.values() for p in c.pages[FA][:BLOCKS]}
    return lambda task: set(flat(task["source"]["pages"])) <= heads


def per_step(w, steps: int = 12):
    """(chains handed back, partial release calls) at each step with any."""
    out, before = [], (0, 0)
    for _ in range(steps):
        w.step(1)
        now = (w.pool.counts.get("released", 0), w.pool.counts.get("partial_release_calls", 0))
        if now != before:
            out.append((now[0] - before[0], now[1] - before[1]))
        before = now
    return out


@pytest.mark.parametrize("keep", [True, False], ids=["keep", "ablated"])
def test_a_burst_of_whole_chains_released_goes_in_one_step(world, keep):
    """Twelve chains whose every block has a release row at once, a budget of three closes a step: with the switch
    all twelve are handed back (closed) at the next step; ablated (off) the budget spreads them 3 a step."""
    w = world(slots=8 * 12, win_slots=4 * 12, release_budget_s=3 * BLOCKS * COST, keep_on_gen=keep)
    held(w, 12, BLOCKS)
    assert land(w) == 12
    w.until(lambda: len(w.pool._ready) == 12)
    steps = per_step(w)
    if keep:
        assert steps[0][0] == 12, steps
        line = w.pool.stats()["keep_release"]
        assert (
            line["on"]
            and line["chains_max"] == 12
            and line["steps"] >= 1
            and line["need_deferred_steps"] == 0
        )
    else:
        assert [c for c, _ in steps if c] == [3, 3, 3, 3], steps


@pytest.mark.parametrize("keep", [True, False], ids=["keep", "ablated"])
def test_a_burst_of_partial_ranges_goes_in_one_step(world, keep):
    """Twelve chains of two segments, only their first segments' rows in (their second still pulled): twelve
    ranges -- past the step's MAX_RELEASES -- released by release_block_pages at the next step, the chains kept for
    their second rows; ablated (off) eight, then four."""
    w = world(slots=8 * 24, win_slots=4 * 12, keep_on_gen=keep)
    held(w, 12, 2 * BLOCKS)
    assert land(w, first_segments(w)) == 12
    steps = per_step(w)
    calls = [r for _, r in steps if r]
    if keep:
        assert calls == [12], steps
        assert len(w.pool._held) == 12  # kept for their second segments' rows
        for st in w.pool._held.values():
            assert (
                st.released is not None
                and st.released[:BLOCKS].all()
                and not st.released[BLOCKS:].any()
            )
        assert land(w) == 12
        w.until(lambda: not w.pool._held)  # the last rows: closed whole
        assert w.pool.stats()["keep_release"]["ranges_max"] == 12
    else:
        assert calls == [gs.MAX_RELEASES, 12 - gs.MAX_RELEASES], steps


def admission_pressure(world, seed: int, keep: bool) -> dict:
    """Seed: a burst of held chains (how many: past what the cap or a two-close budget takes in a step; their
    sizes) filling the rank's pages but a few; their rows come -- every row of the one-segment chains, the first
    segment's of the two-segment ones -- and an admission needing every page they free asks at each step boundary
    from then on. Returns the steps it was refused while a due release row of this rank was not acted on (the release
    left undone kept it waiting), and whether it got in."""
    rng = random.Random(seed)
    n = rng.randint(gs.MAX_RELEASES + 3, 2 * gs.MAX_RELEASES)
    sizes = [rng.choice((BLOCKS, 2 * BLOCKS)) for _ in range(n)]
    slack = rng.randint(1, 3)
    w = world(
        slots=sum(b + 1 for b in sizes) + slack,
        win_slots=4 * n + 8,
        release_budget_s=2 * BLOCKS * COST,
        keep_on_gen=keep,
    )
    for mover in w.movers.values():
        mover.hold = True
    reqs = [w.request(100 + i, blocks=b, max_new=1) for i, b in enumerate(sizes)]
    for req in reqs:
        w.receive(req)
    w.step(1)
    for req in reqs:
        assert not w.terminate(req)
    w.until(lambda: len({t["rid"] for m in w.movers.values() for t in m.pulls}) >= n)
    w.step(gs.RELEASE_AFTER_TICKS + 1)
    heads = first_segments(w)
    whole = {str(r.py_request_id) for r, b in zip(reqs, sizes) if b == BLOCKS}
    land(
        w, lambda task: task["rid"] in whole or heads(task)
    )  # every row of the short ones, the long ones' heads
    freed = slack + sum(
        b + 1 if b == BLOCKS else BLOCKS for b in sizes
    )  # once every due row is acted on
    waits, admitted, rid = 0, 0, 900
    for _ in range(12):
        w.step(1)  # a step boundary: the rows that came are due now
        due = bool(w.pool._ready) or any(
            q.state == "held"
            and (q.blocks_state == gs.DONE).any()
            and (q.released is None or not q.released[q.blocks_state == gs.DONE].all())
            for q in w.pool._release_q
        )
        if admitted:
            break
        got = w.admit(rid, freed - 1)  # (+ its one extra page: every page the rows free)
        if got is None:
            if due:
                waits += 1  # refused while a due release was left for a later step
        else:
            w.receive(got)
            admitted += 1
    return {"n": n, "waits": waits, "admitted": admitted}


@pytest.mark.parametrize("seed", range(8))
def test_under_admission_pressure_no_admission_waits_on_a_release_left_undone(world, seed):
    got = admission_pressure(world, seed, keep=True)
    assert got["waits"] == 0 and got["admitted"] > 0, got


def test_with_the_cap_and_the_budget_back_admissions_wait_on_releases_left_undone_on_every_seed(
    world,
):
    """The ablation (the switch off: MAX_RELEASES and the close budget pace the release rows again): on all eight
    seeds an admission is refused while a due release waits for a later step."""
    runs = [admission_pressure(world, seed, keep=False) for seed in range(8)]
    missed = [i for i, got in enumerate(runs) if not got["waits"]]
    assert not missed, f"no admission waited on seeds {missed}: {runs}"


def test_the_switch_is_off_unless_1_and_only_in_the_holding_write_backs(monkeypatch):
    for value, on in ((None, False), ("0", False), ("1", True)):
        if value is None:
            monkeypatch.delenv(gs.KEEP_ENV, raising=False)
        else:
            monkeypatch.setenv(gs.KEEP_ENV, value)
        assert gs.keep_on() is on
    w = GenWorld(writeback="d2h", keep_on_gen=True)
    try:
        assert not w.pool.keep_on_gen  # d2h holds nothing for the directory's rows
    finally:
        w.close()
