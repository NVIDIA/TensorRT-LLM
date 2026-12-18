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
"""The directory server's priority_inputs never starve a result (kv_pool/directory.py `DirectoryServer._dispatch`).

Before (TRTLLM_KV_POOL_DIR_PRIORITY=1): the bulk's slice was counted from the dispatch's start, so past 2 ms of
binds a round handled one bulk frame. The gen links' heads were precopy_plan (3,300 held chains asking every 5 s,
~660/s) with their room and gen_end behind; the movers' heads landed and verified with their sig behind: landed
past the 30 s pull deadline (unsafe, quarantined, queued again), sigs past 10 s (refused). Now the slice counts from
the bulk's first frame, and a bulk head that waited bulk_age_s goes in arrival order with the rest.

The load is synthetic, on a simulated clock (the frames' costs, the server's rounds: read, dispatch, tick): ~3,300
held chains' plans, binds on 8 context links and a storm of 1,000 lookups and binds every 4 s, 16 generation ranks'
rooms and gen_ends, 4 movers' landings, verdicts and signatures behind them, a 15 ms tick every 100 ms -- 89 %
busy. Before, every result that comes during a storm waits for the whole storm (1.4 s of binds), sigs past
1 s; here every result's wait p99 stays under 100 ms and no sig waits 1 s."""

__extra_import_path__ = ["."]

import random
import socket
import time
import types

import pytest
from directory_fakes import kd

pytestmark = pytest.mark.cpu_only

#: each op's cost in the directory (s): the bind storm's binds the dearest
COSTS = {
    "bind": 1.2e-3,
    "lookup": 0.2e-3,
    "precopy_plan": 0.15e-3,
    "room": 0.2e-3,
    "gen_end": 0.5e-3,
    "landed": 0.3e-3,
    "verified": 0.1e-3,
    "sig": 0.1e-3,
}
#: what the results are: the frames that complete or unlock state (a mover's, a generation rank's report)
RESULTS = ("landed", "verified", "sig", "room", "gen_end")
TICK_S, TICK_COST = 0.1, 0.015
STORM_EVERY_S, STORM_BINDS, STORM_S = (
    4.0,
    1000,
    0.1,
)  # (a wave of new requests: 1,000 lookups and binds in 100 ms)


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class _CostDirectory:
    """A directory that takes each op's cost of the simulated clock and notes when it handled each frame."""

    def __init__(self, clock: _Clock):
        self.clock, self.done = clock, {}
        self.stats_sliced, self.stats_every_s, self._line = False, 60.0, None

    def handle(self, msg, payload=b""):
        self.clock.t += COSTS[msg["op"]]
        self.done[msg["id"]] = self.clock.t
        return []

    def peer_gone(self, peer):
        return []


def _arrivals(seconds: float, seed: int = 0):
    """(t, link, op, id) in time order: Poisson streams per link -- a mover's sig behind its landings and verdicts,
    a generation rank's room and gen_end behind its held chains' plans."""
    rng, out = random.Random(seed), []

    def stream(link, ops_rates):
        for op, rate in ops_rates:
            t = rng.random() / rate
            while t < seconds:
                out.append((t, link, op))
                t += rng.expovariate(rate)

    for i in range(8):
        stream(f"ctx{i}", [("bind", 15.0), ("lookup", 15.0)])
    t0 = 1.0
    while t0 < seconds:  # the storms: each request's lookup, its bind right after
        for k in range(STORM_BINDS):
            t = t0 + rng.random() * STORM_S
            out += [(t, f"ctx{k % 8}", "lookup"), (t + 1e-6, f"ctx{k % 8}", "bind")]
        t0 += STORM_EVERY_S
    for r in range(16):
        stream(f"gen{r}", [("precopy_plan", 3300 / 5.0 / 16), ("room", 4.0), ("gen_end", 2.5)])
    for m in range(4):
        stream(f"mv{m}", [("landed", 50.0), ("verified", 25.0), ("sig", 50.0)])
    out.sort()
    return [(t, link, op, i) for i, (t, link, op) in enumerate(out)]


def _run(monkeypatch, seconds: float = 20.0):
    """The server's rounds on the simulated clock: read what arrived, dispatch, tick when due -- as serve_forever.
    Returns {op: [waits (s)]}, arrival to handled."""
    clock = _Clock()
    monkeypatch.setattr(
        kd,
        "time",
        types.SimpleNamespace(
            perf_counter=clock,
            monotonic=clock,
            time=time.time,
            sleep=time.sleep,
            process_time=time.process_time,
        ),
    )
    d = _CostDirectory(clock)
    server = kd.DirectoryServer(
        d, "127.0.0.1", 0, log=lambda line: None, stats_s=60.0, priority_inputs=True
    )
    try:
        links = {}
        arrivals = _arrivals(seconds)
        for _, link, _, _ in arrivals:
            if link not in links:
                links[link] = kd._Conn(socket.socketpair()[0], link)
                server._conns[link] = links[link]
        at = {fid: (t, op) for t, _, op, fid in arrivals}
        i, next_tick = 0, TICK_S
        while i < len(arrivals) or server._urgent or server._bulk:
            while (
                i < len(arrivals) and arrivals[i][0] <= clock.t
            ):  # (the links read: every frame in by now)
                _, link, op, fid = arrivals[i]
                server._enqueue(links[link], {"op": op, "peer": link, "id": fid}, b"")
                i += 1
            if server._urgent or server._bulk:
                server._dispatch()
            elif i < len(arrivals):  # (idle: the next frame, or the tick)
                clock.t = max(clock.t, min(arrivals[i][0], next_tick))
            if clock.t >= next_tick:  # (serve_forever: the next tick a tick_s after this one began)
                next_tick = clock.t + TICK_S
                clock.t += TICK_COST
        waits = {}
        for fid, (t, op) in at.items():
            waits.setdefault(op, []).append(d.done[fid] - COSTS[op] - t)
        return waits, server
    finally:
        server.close()


def _p99(v):
    v = sorted(v)
    return v[int(0.99 * (len(v) - 1))]


def test_a_bind_storm_and_3300_held_chains_plans_never_starve_a_result(monkeypatch):
    waits, server = _run(monkeypatch)
    busy = sum(COSTS[op] * len(v) for op, v in waits.items()) / 20.0 + TICK_COST / TICK_S
    assert (
        0.85 < busy < 0.95
    )  # (the load: 89 % of the directory's thread, the storms 1.4 s of each 4)
    for op in RESULTS:
        assert _p99(waits[op]) < 0.1, (op, _p99(waits[op]), max(waits[op]))
    assert max(waits["sig"]) < 1.0
    assert (
        _p99(waits["bind"]) < 2.5
    )  # (a storm's binds wait for the storm -- 1.4 s of work -- and the results that
    #                                    go first meanwhile: p99 2.09 s here)
    assert (
        server.counts["bulk_aged"] > 0
    )  # (the age cap ran: bulk heads that waited bulk_age_s went in turn)


def test_with_binds_alone_the_bulk_waits_for_them_as_before(monkeypatch):
    """Nothing aged (a light load): every urgent frame goes before any bulk one, as priority_inputs always did."""
    clock = _Clock()
    monkeypatch.setattr(
        kd,
        "time",
        types.SimpleNamespace(
            perf_counter=clock,
            monotonic=clock,
            time=time.time,
            sleep=time.sleep,
            process_time=time.process_time,
        ),
    )
    d = _CostDirectory(clock)
    server = kd.DirectoryServer(
        d, "127.0.0.1", 0, log=lambda line: None, stats_s=60.0, priority_inputs=True
    )
    try:
        mv, ctx = kd._Conn(socket.socketpair()[0], "mv"), kd._Conn(socket.socketpair()[0], "ctx")
        server._conns.update(mv=mv, ctx=ctx)
        for i in range(5):
            server._enqueue(mv, {"op": "landed", "peer": "mv", "id": i}, b"")
        for i in range(5, 25):
            server._enqueue(ctx, {"op": "bind", "peer": "ctx", "id": i}, b"")
        server._dispatch()
        assert len(d.done) == 5  # (dispatch_slice_s: 5 ms of binds, then the links are read again)
        while server._urgent or server._bulk:
            server._dispatch()
        order = sorted(d.done, key=d.done.get)
        assert order[:20] == list(range(5, 25)) and sorted(order[20:]) == list(range(5))
        assert server.counts["bulk_aged"] == 0
        clock.t += 1.0  # (bulk heads that waited a second go in arrival order with the rest)
        for i in range(25, 30):
            server._enqueue(mv, {"op": "landed", "peer": "mv", "id": i}, b"")
        for i in range(30, 35):
            server._enqueue(ctx, {"op": "bind", "peer": "ctx", "id": i}, b"")
        clock.t += 1.0
        while server._urgent or server._bulk:
            server._dispatch()
        later = sorted((i for i in d.done if i >= 25), key=d.done.get)
        assert later == list(range(25, 35))  # (the landings came first: aged, older than the binds)
    finally:
        server.close()


def test_a_tick_judges_deadlines_as_of_the_oldest_frame_still_queued():
    """An answer read before a deadline and still queued is never timed out for the wait (else a pull landed past the
    30 s deadline while queued -- unsafe, quarantined, queued again). The directory: a pull past its deadline, the
    tick judging as of before it (`_judge_at`) leaves it pulling, and its landing lands it; judged as of now it
    times out (pull_timeout)."""
    from directory_fakes import chain, kp

    def pulling():
        p, order, t = _pulling_pool()
        assert t.state == "pulling"
        return p, order, t

    p, order, t = pulling()
    p.t = t.deadline + 5.0
    p.d._judge_at = t.deadline - 0.1  # (its answer was read before the deadline: still queued)
    p.tick(0.0)
    p.d._judge_at = None
    assert (
        t.state == "pulling"
        and not p.d.counts.get("pull_timeout")
        and p.d.counts["ticks_judged_back"] == 1
    )
    p.send(
        {
            "op": "landed",
            "peer": "mv:m0",
            "task": order["task"],
            "rid": order["rid"],
            "version": order["version"],
            "group": order["group"],
            "pages": len(order["pages"]),
            "pull": "read",
            "ok": True,
            "mismatch": [],
            "mismatch_pages": 0,
            "bad": [],
            "bad_pages": 0,
            "nonfinite": 0,
            "read_s": 0.01,
            "mover": "m0",
        }
    )
    assert p.seg(chain("a", 4), 0).owner == kp.HOST and p.d.counts.get("pull_landed") == 1
    q, _, u = pulling()
    q.t = u.deadline + 5.0
    q.tick(0.0)
    assert u.tid not in q.d.tasks and q.d.counts.get("pull_timeout") == 1


def test_the_server_ticks_with_its_oldest_queued_frame_and_records_it(monkeypatch):
    """judge_queued (TRTLLM_KV_POOL_DIR_JUDGE_QUEUED=1; off by default): the server's tick hands the directory the
    read time of the oldest frame still queued (both lanes' heads), judge_lag_s before now at the most -- an answer
    that never comes still times out, whatever stays queued --, and records it with the tick (j) for a replay; none
    queued: none. Off: never."""
    clock = _Clock()
    monkeypatch.setattr(
        kd,
        "time",
        types.SimpleNamespace(
            perf_counter=clock,
            monotonic=clock,
            time=time.time,
            sleep=time.sleep,
            process_time=time.process_time,
        ),
    )
    seen, recs = [], []

    class _Judged(_CostDirectory):
        _judge_at = None

        def tick(self, now=None):
            seen.append(self._judge_at)
            return []

        def digest(self):
            return [0]

    d = _Judged(clock)
    for judge_queued in (False, True):
        seen.clear()
        server = kd.DirectoryServer(
            d,
            "127.0.0.1",
            0,
            log=lambda line: None,
            stats_s=60.0,
            priority_inputs=True,
            judge_queued=judge_queued,
        )
        server.record = types.SimpleNamespace(put=lambda rec, payload=b"": recs.append(rec))
        try:
            mv, ctx = (
                kd._Conn(socket.socketpair()[0], "mv"),
                kd._Conn(socket.socketpair()[0], "ctx"),
            )
            server._conns.update(mv=mv, ctx=ctx)
            clock.t = 10.0
            server._enqueue(mv, {"op": "landed", "peer": "mv", "id": 1}, b"")
            clock.t = 12.0
            server._enqueue(ctx, {"op": "bind", "peer": "ctx", "id": 2}, b"")
            clock.t = 13.0
            server._run_tick()
            if not judge_queued:
                assert seen == [None] and "j" not in recs[-1]  # (off: as before)
                continue
            assert seen == [10.0] and recs[-1]["j"] == 10.0 and d._judge_at is None
            clock.t = (
                100.0  # (that frame never handled: the judgement lags judge_lag_s at the most)
            )
            server._run_tick()
            assert seen == [10.0, 100.0 - server.judge_lag_s] and recs[-1]["j"] == 95.0
            while server._urgent or server._bulk:
                server._dispatch()
            server._run_tick()
            assert seen == [10.0, 95.0, None] and "j" not in recs[-1]
        finally:
            server.close()


def _pulling_pool(path=None):
    from directory_fakes import Pool, chain

    p = Pool(gen_writeback="pull", pullers=("m0",), quiet_s=0.0, record=path or "")
    c = chain("a", 4)
    p.prefill("r1", c, hit=0)
    p.handoff("r1", c, 0)
    p.gen_end("r1", 0, generation=1, pages={"1": list(range(4))})
    p.tick(0.1)
    order = [m for d, m, _ in p.box if m.get("op") == "pull"][0]
    return p, order, p.d.tasks[order["task"]]


def test_a_record_without_j_replays_as_before_and_one_with_j_as_its_live_ticks_judged(tmp_path):
    """A record of before (no j: every tick judged as of now) replays as it did -- 0 mismatched ticks; one whose tick
    judged as of an earlier time (j: the pull past its deadline left pulling) replays the same judgement, 0 mismatched
    -- and the same record without its j does not (the replay would time the pull out: its landing, which landed
    live, is stale there)."""
    for judged in (False, True):
        path = str(tmp_path / f"rec_{judged}.gz")
        p, order, t = _pulling_pool(path)
        p.t = t.deadline + 5.0
        if judged:  # (the live server's tick: its record carries j, the directory judges as of it)
            j = t.deadline - 0.1
            p.rec.put({"k": "tick", "t": p.t, "w": p.t, "d": p.d.digest(), "j": j})
            p.d._judge_at = j
            p.box += p.d.tick()
            p.d._judge_at = None
        else:
            p.tick(0.0)
        assert (
            t.tid in p.d.tasks
        ) == judged  # (judged back: still pulling; else timed out, retired)
        p.send(
            {
                "op": "landed",
                "peer": "mv:m0",
                "task": order["task"],
                "rid": order["rid"],
                "version": order["version"],
                "group": order["group"],
                "pages": len(order["pages"]),
                "pull": "read",
                "ok": True,
                "mismatch": [],
                "mismatch_pages": 0,
                "bad": [],
                "bad_pages": 0,
                "nonfinite": 0,
                "read_s": 0.01,
                "mover": "m0",
            }
        )  # (its answer, read before the deadline)
        assert p.d.counts.get("pull_landed", 0) == int(judged)
        p.tick(0.1)  # (a tick after it: its digest checks what the judgement left)
        p.rec.close()
        got = kd.replay(path)
        assert (
            got["_diverged"] is None
            and got["_mismatched_ticks"] == 0
            and got["_checked_ticks"] >= 3
        ), got
    stripped = str(tmp_path / "rec_stripped.gz")
    records = list(kd.read_recording(str(tmp_path / "rec_True.gz")))
    w = kd._Recorder(stripped, {k: v for k, v in records[0][0].items() if k != "k"})
    for rec, payload in records[1:]:
        if rec.get("k") in ("msg", "tick", "gone"):
            w.put({k: v for k, v in rec.items() if k != "j"}, payload)
    w.close()
    assert kd.replay(stripped)["_mismatched_ticks"] >= 1  # (the j is what the replay judged by)
