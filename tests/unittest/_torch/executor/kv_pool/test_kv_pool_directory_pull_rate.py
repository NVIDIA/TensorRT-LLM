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
"""The pull write-back's rate with pulls planned only at the tick (kv_pool/directory.py `pull_plan_on_tick`,
TRTLLM_KV_POOL_PULL_PLAN_ON_TICK=1).

Before: with a tick plan of at most pull_plan_max_tasks (8) 32 MiB tasks every 0.1 s, the
whole pool's write-back sat at about 2.4 GiB/s -- P was 12 GB/s per gen GPU --, the gen ranks filled with kept
chains their demotion could not drain, and GEN_FIT_BIND held every round. A tick's plan is the only one until the next
tick, so it is sized by the budgets instead: each rank's pulls up to its P bucket and the egress that refills before
the next tick (the reads' reserve left by then), each destination within its in-flight cap, urgent first.

A closed loop scaled to two gen ranks: 32-block (32 MiB) pull tasks, P 12 GB/s per gen GPU
(pull_gibps_fixed 11.18), the gen egress at 16 GB/s with a 256 MiB burst, 0.1 s ticks; the mover lands each pull
20 ms after its order (a round trip p50 of 17 ms). No quiet parts. The destination's in-flight cap is 4 GiB here (one
destination machine for both ranks)."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain

pytestmark = pytest.mark.cpu_only

GIB = float(1 << 30)
PAGE = 1 << 20  # a FA page (block) here: two 512 KiB grains
P = 12e9  # P, bytes/s per gen GPU
BLOCKS = 256  # a chain: 8 tasks of 32 MiB
TICK, STEP, RTT = 0.1, 0.01, 0.02


def rate_pool(**options) -> Pool:
    """The planner (tick plans, 8 tasks an event plan, 0.25 s P bucket) on a 64 GiB host arena on m0."""
    for k, v in dict(
        gen_writeback="pull",
        pullers=("m0",),
        segment_blocks=32,
        segments=128,
        gps=1024,
        debug=False,
        quiet_s=0.0,
        pull_plan_on_tick=True,
        pull_gibps_fixed=P / GIB,
        gen_egress_bps=16e9,
        gen_egress_burst=float(256 << 20),
        pull_inflight_bytes=4 << 30,
        pull_burst_s=0.25,
        pull_plan_max_tasks=8,
        pull_plan_gap_s=0.01,
        pull_recheck_s=5.0,
    ).items():
        options.setdefault(k, v)
    return Pool(**options)


def hand(p: Pool, rid: str, gen: int, base: int) -> None:
    """A chain of BLOCKS decoded on gen rank `gen` (its pages base..), its new blocks the rank's to pull."""
    c = chain(rid, BLOCKS)
    p.prefill(rid, c)
    p.handoff(rid, c, 0, gen=gen)
    p.gen_end(rid, gen=gen, generation=1, pages={"1": list(range(base, base + BLOCKS))})


class Movers:
    """m0's mover: every pull order lands RTT after it was sent."""

    def __init__(self, p: Pool):
        self.p, self.seen, self.flight = p, 0, []
        self.landed = {0: [], 1: []}  # rank -> [(t, bytes)]

    def step(self) -> None:
        p = self.p
        for d, m, _ in p.box[self.seen :]:
            if d == "mv:m0" and m["op"] == "pull":
                self.flight.append((p.t, m))
        self.seen = len(p.box)
        keep = []
        for t0, m in self.flight:
            if p.t - t0 >= RTT - 1e-9:
                p.send(
                    {
                        "op": "landed",
                        "peer": "mv:m0",
                        "task": m["task"],
                        "rid": m["rid"],
                        "version": m["version"],
                        "group": m["group"],
                        "pages": len(m["pages"]),
                        "pull": "read",
                        "ok": True,
                        "mismatch": [],
                        "mismatch_pages": 0,
                        "bad": [],
                        "bad_pages": 0,
                        "nonfinite": 0,
                        "regions": [["e4m3", 0]],
                        "read_s": RTT,
                        "mover": "m0",
                    }
                )
                self.landed[int(m["source"]["rank"])].append((p.t, len(m["pages"]) * PAGE))
            else:
                keep.append((t0, m))
        self.flight = keep


def run(p: Pool, seconds: float) -> Movers:
    mv = Movers(p)
    steps = int(round(seconds / STEP))
    every = int(round(TICK / STEP))
    for i in range(steps):
        p.t += STEP
        mv.step()
        if i % every == 0:
            p.box += p.d.tick()
            mv.step()
    return mv


def rate(mv: Movers, rank: int, t0: float, t1: float) -> float:
    return sum(b for t, b in mv.landed[rank] if t0 <= t < t1) / (t1 - t0)


def test_a_tick_plan_pulls_each_rank_at_its_budget_p_not_eight_tasks_a_tick():
    """Two gen ranks, each with 96 chains (24 GiB) to pull: over 1.2 s after the 0.25 s bucket's head start, the
    landed rate per rank is P (90-110 %) -- the earlier tick plan of 8 tasks held both together at 2.5 GiB/s, 1.25
    a rank. pull_tick_tasks counts the tick plans' tasks."""
    p = rate_pool()
    for i in range(192):
        hand(p, f"r{i}", i % 2, 1000 * i)
    start = p.t
    mv = run(p, 1.7)
    for rank in (0, 1):
        got = rate(mv, rank, start + 0.4, start + 1.6)
        assert 0.9 * P <= got <= 1.1 * P, (rank, got / GIB)
    assert p.d.counts.get("pull_tick_tasks", 0) > 8 * 16 and not p.d.counts.get("pull_plan_capped")


def test_a_burst_like_ds_1723_wave_drains_at_p():
    """A wave: 6 GiB of finished chains on each rank at once (e.g. 470 GB over 16 ranks, ~29 GiB a rank -- scaled
    down). It lands within 1.25 x its bytes over P, plus a tick and a round trip -- the earlier 8 tasks a tick took
    about 4.8 s for both."""
    p = rate_pool()
    for i in range(48):
        hand(p, f"w{i}", i % 2, 1000 * i)
    start = p.t
    mv = run(p, 1.2)
    for rank in (0, 1):
        assert sum(b for _, b in mv.landed[rank]) == 24 * BLOCKS * PAGE, rank
        done = max(t for t, _ in mv.landed[rank]) - start
        assert done <= 1.25 * 24 * BLOCKS * PAGE / P + TICK + RTT, (rank, done)
    assert all(p.seg(chain(f"w{i}", BLOCKS), 0).owner == "host" for i in range(48))


def test_reads_keep_their_reserve_by_the_next_tick():
    """The egress a tick plan takes is what refills before the next tick: right after a plan a rank's bucket may be
    in debt, never by more than that refill less the reads' reserve; by the next tick it holds the reserve again."""
    p = rate_pool()
    for i in range(40):
        hand(p, f"r{i}", i % 2, 1000 * i)
    seen = []
    tick = p.d.tick

    def watch(*a, **kw):
        out = tick(*a, **kw)
        for key in ("g/0", "g/1"):
            seen.append((p.d._pull_ahead, p.d.egress.level(key, p.t)))
        return out

    p.d.tick = watch
    run(p, 1.0)
    e = p.d.egress
    assert any(level < e.burst / 2 for _, level in seen)  # (it does take the refill to come)
    for ahead, level in seen:
        assert level >= e.burst / 2 - ahead * e.rate - 1e-6, (ahead, level)


def test_off_the_tick_an_event_plan_keeps_its_task_cap():
    """pull_plan_on_tick off: plans come from landings, hand-offs and gen_ends at most pull_plan_max_tasks each,
    nothing looks ahead -- as before."""
    p = rate_pool(pull_plan_on_tick=False)
    for i in range(8):
        hand(p, f"r{i}", i % 2, 1000 * i)
    run(p, 0.3)
    assert (
        p.d._pull_ahead == 0.0
        and not p.d.counts.get("pull_tick_tasks")
        and p.d.counts.get("pull_plan_capped")
    )
