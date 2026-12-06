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
"""T0: the master under random request sequences, with real bytes.

A small deployment (4 ctx GPUs, 4 gen GPUs, 2 host arenas) serves users whose prompts grow turn by turn and whose
sub-agents share an opening. Requests, hand-overs, ends and the completion of transfers are interleaved at random,
and transfers finish in any order. The bytes of every block are derived from its key, so every read is checked.

Run:  python -m kv_pool.tests.test_master [seeds] [steps]
"""

import hashlib
import random
import sys
import time

import numpy as np

from kv_pool.master.core import ARRIVING, DETACHED, FREE, GPU, HOST, RESERVED, Master

BLOCK = 16


def key_of(user, branch, i, fork):
    """Blocks before `fork` are shared by all branches of a user."""
    owner = (user, 0) if i < fork or branch == 0 else (user, branch)
    return hashlib.blake2b(repr((owner, i)).encode(), digest_size=16).digest()


def content(key):
    return np.frombuffer(hashlib.blake2b(key, digest_size=BLOCK).digest(), np.uint8)


def check_tables(d, mem, final=False):
    """The slot tables, the block table and the bytes agree."""
    holders = {}
    for a in d.arenas:
        free = set(a.stack[: a.top].tolist())
        assert len(free) == a.top, "a free slot is listed twice"
        assert free == set(np.flatnonzero(a.block == FREE).tolist()), (
            "free list and slot table disagree"
        )
        assert (a.inflight >= 0).all()
        for s in np.flatnonzero(a.block >= 0).tolist():
            holders.setdefault(int(a.block[s]), []).append((a.aid, s))
        if final:
            assert (
                not (a.block == RESERVED).any()
                and not (a.block == DETACHED).any()
                and not a.inflight.any()
            )
    live = np.flatnonzero(d.p_arena[: d.n] >= 0)
    assert set(holders) == set(live.tolist()), "slot table and block table disagree"
    assert len(d.key2id) == live.size
    for i in live.tolist():
        want = [(int(d.p_arena[i]), int(d.p_slot[i]))] + [
            (a, rec[0]) for a, rec in d.extra.get(i, {}).items()
        ]
        assert sorted(holders[i]) == sorted(want), ("copies", i, holders[i], want)
        at_rest = d.refs[i] == 0 and i not in d.extra and not (d.flags[i] & ARRIVING)
        if at_rest:
            assert len(holders[i]) == 1, "an unpinned block has more than one copy"
            a, s = holders[i][0]
            assert (mem[a][s] == content(d.keys[i])).all(), "a block at rest has wrong bytes"
        if final:
            assert at_rest
    return live.size


class World:
    def __init__(self, seed, gpu_slots=(48, 72), host_slots=(160, 160), low=0.15, high=0.3):
        self.rng = random.Random(seed)
        self.d = Master(cap_blocks=64)
        self.now = 0.0
        self.mem = {}
        self.ctx = [0, 1, 2, 3]
        self.gen = [4, 5, 6, 7]
        for r in self.ctx:
            self.mem[
                self.d.add_arena(GPU, node=0, rank=r, nslots=gpu_slots[0], low=low, high=high)
            ] = None
        for r in self.gen:
            self.mem[
                self.d.add_arena(GPU, node=1, rank=r, nslots=gpu_slots[1], low=low, high=high)
            ] = None
        for node, n in enumerate(host_slots):
            self.mem[self.d.add_arena(HOST, node=node, nslots=n)] = None
        for a in self.d.arenas:
            self.mem[a.aid] = np.zeros((a.nslots, BLOCK), np.uint8)
        self.pending = []
        self.done_tids = set()
        self.reqs = []
        self.users = {}
        self.count = dict(start=0, end=0, retry=0, checked=0, lost=0, tasks=0)

    # ------------------------------------------------------------- transfers
    def add_tasks(self, tasks):
        self.pending.extend(tasks)
        self.count["tasks"] += len(tasks)

    def call(self, tasks=()):
        self.add_tasks(tasks)
        self.add_tasks(self.d.plan(self.now))

    def finish_task(self, k=None):
        if not self.pending:
            return
        t = self.pending.pop(self.rng.randrange(len(self.pending)) if k is None else k)
        self.mem[t.dst_arena][t.dst_slots] = self.mem[t.src_arena][t.src_slots]
        self.d.done(t.tid, self.now)
        self.done_tids.add(t.tid)
        self.call()

    # -------------------------------------------------------------- requests
    def start(self):
        u = self.rng.randrange(12)
        st = self.users.setdefault(
            u, dict(length=[self.rng.randint(4, 14)] * 3, fork=self.rng.randint(2, 4), busy=set())
        )
        b = self.rng.choice([0, 0, 1, 2])
        if b in st["busy"]:
            return
        st["length"][b] = min(st["length"][b] + self.rng.randint(1, 5), 40)
        n = st["length"][b]
        keys = [key_of(u, b, i, st["fork"]) for i in range(n)]
        rank = self.rng.choice(self.ctx)
        g = self.d.acquire(rank, keys, self.now)
        self.call(g.tasks)
        fresh = self.d.reserve(g.lease, n - g.n)
        self.call()
        if fresh.size < n - g.n:
            self.d.release(g.lease, self.now)
            self.call()
            self.count["retry"] += 1
            st["length"][b] = max(g.n, 1)
            return
        st["busy"].add(b)
        self.reqs.append(
            dict(
                user=u,
                branch=b,
                keys=keys,
                phase="load",
                rank=rank,
                lease=g.lease,
                slots=np.concatenate([g.slots, fresh]),
                n_hit=g.n,
                wait=set(int(x) for x in g.wait if x),
            )
        )
        self.count["start"] += 1

    def check(self, r, upto):
        aid = self.d.rank_arena[r["rank"]]
        for i in range(upto):
            assert (self.mem[aid][r["slots"][i]] == content(r["keys"][i])).all(), (
                "wrong bytes",
                r["phase"],
                i,
            )
        self.count["checked"] += upto

    def advance(self, r):
        d = self.d
        if r["phase"] == "load":
            if not r["wait"] <= self.done_tids:
                return
            n, hit = len(r["keys"]), r["n_hit"]
            self.check(r, hit)
            aid = d.rank_arena[r["rank"]]
            for i in range(hit, n):
                self.mem[aid][r["slots"][i]] = content(r["keys"][i])
            d.publish(r["lease"], r["keys"][hit:], r["slots"][hit:], hit, self.now)
            self.call()
            r["phase"] = "prefilled"
        elif r["phase"] == "prefilled":
            n = len(r["keys"])
            grank = self.rng.choice(self.gen)
            g = d.acquire(grank, [], self.now)
            s = d.reserve(g.lease, n)
            self.call()
            if s.size < n:
                d.release(g.lease, self.now)
                self.call()
                self.count["retry"] += 1
                return
            self.check(r, n)
            src, dst = d.rank_arena[r["rank"]], d.rank_arena[grank]
            self.mem[dst][s] = self.mem[src][r["slots"]]
            if self.rng.random() < 0.8:
                d.adopt(g.lease, r["lease"], r["keys"], s, self.now)
            else:
                d.publish(g.lease, r["keys"], s, 0, self.now)
            if self.rng.random() < 0.5:
                self.call()
                self.finish_task()
            d.release(r["lease"], self.now)
            self.call()
            r.update(phase="decode", rank=grank, lease=g.lease, slots=s)
        elif r["phase"] == "decode":
            st = self.users[r["user"]]
            n = len(r["keys"])
            extra = self.rng.randint(0, 2)
            if extra and n + extra <= 40:
                s = d.reserve(r["lease"], extra)
                self.call()
                if s.size == extra:
                    new = [key_of(r["user"], r["branch"], n + i, st["fork"]) for i in range(extra)]
                    aid = d.rank_arena[r["rank"]]
                    for i in range(extra):
                        self.mem[aid][s[i]] = content(new[i])
                    d.publish(r["lease"], new, s, n, self.now)
                    r["keys"] = r["keys"] + new
                    r["slots"] = np.concatenate([r["slots"], s])
                    st["length"][r["branch"]] = max(st["length"][r["branch"]], n + extra)
            self.check(r, len(r["keys"]))
            d.release(r["lease"], self.now)
            self.call()
            st["busy"].discard(r["branch"])
            self.reqs.remove(r)
            self.count["end"] += 1

    def invariants(self, final=False):
        check_tables(self.d, self.mem, final)

    def run(self, steps):
        for step in range(steps):
            self.now += self.rng.random()
            x = self.rng.random()
            if x < 0.25 and len(self.reqs) < 10:
                self.start()
            elif x < 0.6 and self.reqs:
                self.advance(self.rng.choice(self.reqs))
            else:
                self.finish_task()
            if step % 97 == 0:
                self.invariants()
        guard = 0
        while self.reqs or self.pending:
            self.now += 1.0
            for r in list(self.reqs):
                self.advance(r)
            while self.pending:
                self.finish_task(0)
            guard += 1
            assert guard < 10000, "the run does not drain"
        self.invariants(final=True)
        return self.count


def test_random_sequences(seeds=20, steps=4000):
    total = {}
    for seed in range(seeds):
        w = World(seed)
        c = w.run(steps)
        for k, v in c.items():
            total[k] = total.get(k, 0) + v
        for k, v in w.d.stats.items():
            total[k] = total.get(k, 0) + v
    assert total["end"] > 0 and total["moved"] > 0 and total["pushed"] > 0 and total["copied"] > 0
    return total


def bench(blocks=2241, users=200, turns=4):
    """Time the calls at the size of a real request."""
    d = Master(cap_blocks=1 << 20)
    ctx = d.add_arena(GPU, 0, rank=0, nslots=41220, low=0.05, high=0.10)
    d.add_arena(GPU, 1, rank=1, nslots=93959, low=0.05, high=0.10)
    d.add_arena(HOST, 0, nslots=4_000_000)
    del ctx
    keys = {
        u: [
            hashlib.blake2b(b"%d/%d" % (u, i), digest_size=16).digest()
            for i in range(blocks + 40 * turns)
        ]
        for u in range(users)
    }
    t = dict(acquire=0.0, publish=0.0, release=0.0, done=0.0, plan=0.0)
    calls = 0
    now = 0.0
    for turn in range(turns):
        for u in range(users):
            n = blocks + 40 * turn
            now += 1.0
            t0 = time.perf_counter()
            g = d.acquire(0, keys[u][:n], now)
            t1 = time.perf_counter()
            for task in g.tasks:
                d.done(task.tid, now)
            t2 = time.perf_counter()
            s = d.reserve(g.lease, n - g.n)
            d.publish(g.lease, keys[u][g.n : n], s, g.n, now)
            t3 = time.perf_counter()
            gg = d.acquire(1, [], now)
            s2 = d.reserve(gg.lease, n)
            d.adopt(gg.lease, g.lease, keys[u][:n], s2, now)
            t4 = time.perf_counter()
            d.release(g.lease, now)
            d.release(gg.lease, now)
            t5 = time.perf_counter()
            for task in d.plan(now):
                d.done(task.tid, now)
            t6 = time.perf_counter()
            t["acquire"] += t1 - t0
            t["done"] += t2 - t1
            t["publish"] += (t3 - t2) + (t4 - t3)
            t["release"] += t5 - t4
            t["plan"] += t6 - t5
            calls += 1
    return {k: 1000 * v / calls for k, v in t.items()}, d.stats


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    t0 = time.time()
    print(
        "random sequences:", test_random_sequences(seeds, steps), "in %.1f s" % (time.time() - t0)
    )
    ms, stats = bench()
    print(
        "ms per request of 2,241 blocks:",
        {k: round(v, 3) for k, v in ms.items()},
        "total %.2f" % sum(ms.values()),
    )
    print("bench stats:", stats)
