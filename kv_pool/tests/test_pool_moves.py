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
"""Blocks that move: a request takes its blocks from other ranks, and cold blocks are pushed to host memory.

Ranks are stand-ins with real slots and contents. Every slot holds one number; the right number for a block is
derived from its key, and a slot that is handed out again is overwritten. Nothing is instant: a read is decided at
one step and its bytes are taken from the source slots some steps later; a rank's reports reach the master late and
in order; a push takes some steps. Meanwhile every other rank goes on serving, closing keepers and reusing slots.

With `room` "ctx" or "all" it is one pool: host memory keeps a margin of free slots, its oldest blocks are parked in
spare room of those ranks' GPUs (a copy that takes some steps too), a request takes a parked block from another
GPU or from a parked keeper of its own GPU, and a rank that needs the room drops its parked keepers. With `room`
"none" nothing of that happens and the run is step for step the one from before the pool was one.

Checked:

- every block a request copied has the right content;
- whenever a rank frees a slot, the master does not list that slot as the home of a block (so no reader can be
  sent there);
- no push order names a parked keeper;
- every block has one home and no two blocks have the same one;
- hardly any block is forgotten while a slot is free, or about to be free, somewhere in the pool: a block that
  leaves a GPU waits for the slot a park is about to free;
- at the end every block the master knows is where the master says, with the right content.

`run(..., fault=...)` switches off one rule at a time. The test must then fail: that shows it can see the fault.

- `gate`: a rank gets a let-go while another rank copies one of the blocks it names.
- `tail`: a rank closes a keeper on a let-go although closing frees more blocks than it named.
- `forget`: the master lets a rank go without forgetting named blocks it could not move.
- `busy`: a rank lets a parked keeper go while the copy into its slots is still running.
"""

import random
from collections import Counter, OrderedDict

import numpy as np

from kv_pool import keys
from kv_pool.master.mirror import DROP, HINT, LET_GO, ON_GPU, PARK, PUSH, Mirror
from kv_pool.rank.keep import KeptBlocks, lends

TPB = 64
# Host memory has 560 slots here and a park order 4 to 32 blocks, so the margin of free host slots is a larger share
# than in a real pool (where 1 % is ten orders), and an ask waits a few steps for a park that is on its way.
HOST_FREE = (0.10, 0.25)
LEAVE_WAIT = 6.0

# What `test_pool_moves` returned before host memory and GPU room were one pool (8 seeds).
BEFORE_ONE_POOL = {
    "requests": 6087,
    "blocks": 239099,
    "matched_here": 5543,
    "computed": 92578,
    "turns": 6032,
    "copied_gpu": 97616,
    "copied_host": 43362,
    "gen_refused": 4446,
    "refused": 1217,
    "end_in_host": 4293,
    "end_on_gpu": 11051,
    "new": 92659,
    "moved": 326071,
    "let_go_orders": 12136,
    "let_go_held": 1159,
    "hints": 8911,
    "forgotten": 77315,
    "forgotten_at_let_go": 6034,
    "leases": 6318,
    "leased_blocks": 187502,
    "from_gpu": 125296,
    "from_host": 62206,
    "push_orders": 3170,
    "pushed": 129121,
    "push_stale": 9428,
    "dropped_no_room": 5468,
    "host_evicted": 71281,
    "host_freed_by_have": 53547,
    "asked": 12136,
    "asked_again": 189,
    "hinted": 8890,
    "ordered": 11931,
    "ctx_keepers": 44,
    "gen_keepers": 110,
}


def val(k):
    return int.from_bytes(k[:7], "little")


class Pages:
    """Stand-in page manager with slots: committed blocks by key, holders, drop of unheld blocks oldest first."""

    def __init__(self, nslots, rng, on_free):
        self.nslots = nslots
        self.rng = rng
        self.on_free = on_free
        self.mem = np.full(nslots, -1, np.int64)
        self.free = list(range(nslots))  # pop() hands out slots going down
        self.slot = {}  # committed block -> slot
        self.holds = Counter()
        self.loose = OrderedDict()  # committed, unheld blocks, oldest first

    def free_share(self):
        return (len(self.free) + len(self.loose)) / self.nslots

    def hold(self, ks):
        got = []
        for k in ks:
            if k not in self.slot:
                break
            self.holds[k] += 1
            self.loose.pop(k, None)
            got.append(k)
        return got

    def unhold(self, ks):
        for k in ks:
            self.holds[k] -= 1
            if self.holds[k] == 0:
                del self.holds[k]
                self.loose[k] = True
                self.on_free(k)

    def alloc(self, n):
        """N private slots, dropping unheld blocks if needed. None if there is no room."""
        if n > len(self.free) + len(self.loose):
            return None
        while len(self.free) < n:
            k, _ = self.loose.popitem(last=False)
            self.free.append(self.slot.pop(k))
        out = [self.free.pop() for _ in range(n)]
        for s in out:
            self.mem[s] = -self.rng.randrange(2, 1 << 40)  # whatever was there is gone
        return out

    def commit(self, ks, slots):
        """The blocks in these private slots become committed and held.

        A block that is already committed keeps its old slot, and the private one is freed.
        """
        for k, s in zip(ks, slots):
            if k in self.slot:
                self.free.append(s)
            else:
                self.slot[k] = s
            self.holds[k] += 1
            self.loose.pop(k, None)


class Cache:
    """What a keeper is: a holder of the leading committed blocks."""

    def __init__(self, pages, ks):
        self.pages = pages
        self.held = pages.hold(ks)
        self.num_committed_tokens = len(self.held) * TPB

    def close(self):
        self.pages.unhold(self.held)
        self.held = []


class Req:
    cache_salt = None


class Parked:
    """What a parked keeper is: a holder of slots of its own, which no tree knows."""

    def __init__(self, rank, kid, slots):
        self.rank, self.kid, self.slots = rank, kid, list(slots)

    def close(self):
        assert all(p[2] != self.kid for p in self.rank.parks), (
            "a rank freed slots that a park copy still writes"
        )
        m, n, rid = self.rank.master, self.rank.master.n, self.rank.rid
        here = (m.home[:n] == rid) & (m.kind[:n] == ON_GPU) & np.isin(m.slot[:n], self.slots)
        assert not here.any(), (
            "a rank freed a parked slot that the master lists as the home of a block"
        )
        self.rank.pages.free.extend(self.slots)
        self.slots = []


class Rank:
    def __init__(self, rid, node, slots, lookahead, rng, master, fault, lend=False, window=30.0):
        self.rid, self.node, self.rng, self.master, self.fault = rid, node, rng, master, fault
        self.pages = Pages(slots, rng, self.freed)
        self.host = np.full(1, -1, np.int64)
        self.keep = KeptBlocks(
            TPB,
            lookahead,
            self.pages.free_share,
            lambda kid, cache: cache.close(),
            low=0.10,
            high=0.25,
            total_slots=lambda: slots,
            request_leave=self.ask,
            lend=lend,
            spare_window=window,
        )
        self.keep.managed = True
        if fault == "tail":
            self.keep._tail = (
                lambda k: []
            )  # every let-go is taken as covering whatever closing frees
        self.reports = []  # (step from which it may leave, call): messages to the master, in order
        self.pushes = []  # (step at which the copy is done, push id, parts)
        self.parks = []  # (step at which the copy is done, park id, keeper id, parts)
        self.now = 0.0

    def freed(self, k):
        m = self.master
        i = m.key2id.get(k)
        assert i is None or not (
            m.home[i] == self.rid and m.kind[i] == ON_GPU and m.slot[i] == self.pages.slot[k]
        ), "a rank freed a slot that the master lists as the home of its block"

    def new_keeper(self, kid, n):
        """A keeper with n slots that no tree knows, for the blocks of a park order."""
        slots = self.pages.alloc(n)
        return None if slots is None else (Parked(self, kid, slots), slots)

    def later(self, delay, fn):
        self.reports.append((self.now + delay, fn))

    def ask(self, end, kid, ask, ks, sl):
        self.later(0, lambda: self.master.leaving(self.rid, end, kid, ask, ks, sl, self.now))

    def poll(self, ranks):
        while self.reports and self.reports[0][0] <= self.now:
            self.reports.pop(0)[1]()
        for o in self.master.take_orders(self.rid):
            if o[0] == HINT:
                self.keep.apply_hint(o[1], o[2])
            elif o[0] == LET_GO:
                self.keep.apply_let_go(o[1], o[2], o[3])
            elif o[0] == PUSH:
                _, tid, end, kid, ask, parts = o
                assert kid not in self.keep.parked, "a push order for a parked keeper"
                named = self.keep.push_slots(end, kid, ask)
                if named is None:
                    self.later(
                        0, lambda tid=tid: self.master.pushed(tid, False, self.now, void=True)
                    )
                    continue
                slots = np.asarray(named, np.int64)
                self.pushes.append(
                    (
                        self.now + self.rng.randint(0, 3),
                        tid,
                        [(r, slots[pos], hs) for r, pos, hs in parts],
                    )
                )
            elif o[0] == PARK:
                _, pid, ks, parts = o
                assert sum(len(hs) for _, hs in parts) == len(ks)
                kid = self.keep.park(pid, ks, self.new_keeper, self.now)
                if kid is None:
                    self.later(
                        0,
                        lambda pid=pid: self.master.parked(
                            self.rid, pid, False, None, None, self.now
                        ),
                    )
                    continue
                slots = np.asarray(self.keep.parked_slots(kid), np.int64)
                if self.fault == "busy":
                    self.keep.keepers[kid].busy = False
                # a copy can take long: the rank may need the room back before it has ended
                self.parks.append(
                    (self.now + self.rng.choice((0, 1, 2, 3, 40)), pid, kid, parts, slots)
                )
            elif o[0] == DROP:
                self.keep.apply_drop(o[1])
        keep = []
        for due, pid, kid, parts, slots in self.parks:
            if due > self.now:
                keep.append((due, pid, kid, parts, slots))
                continue
            # the copy: host slots of other ranks (or this one) into the keeper's slots, then the report
            off = 0
            for r, hs in parts:
                self.pages.mem[slots[off : off + len(hs)]] = ranks[r].host[hs]
                off += len(hs)
            self.master.parked(self.rid, pid, True, slots, kid, self.now)
            self.keep.park_done(kid, True)
        self.parks = keep
        keep = []
        for due, tid, parts in self.pushes:
            if due > self.now:
                keep.append((due, tid, parts))
                continue
            for r, gs, hs in parts:
                ranks[r].host[hs] = self.pages.mem[gs]
            self.master.pushed(tid, True, self.now)
        self.pushes = keep
        self.keep.poll(self.now)
        gone = self.keep.take_gone()
        if gone:
            self.later(self.rng.randint(0, 2), lambda: self.master.gone(self.rid, gone))
        if self.keep.lend:
            room = self.keep.room_report(self.now)
            if room is not None:
                self.later(
                    0,
                    lambda: self.master.room(
                        self.rid, room[0], room[1], room[2], self.now, lent=room[3]
                    ),
                )


class World:
    """The master, the ranks and what a request does on a rank."""

    def __init__(self, master, ranks, rng):
        self.master, self.ranks, self.rng = master, ranks, rng
        self.count = Counter()
        self.now = 0.0

    def tick(self):
        self.now += 1.0
        for r in self.ranks.values():
            r.now = self.now
        return self.now

    def poll(self):
        for r in self.ranks.values():
            r.poll(self.ranks)
        self.master.balance(self.now)

    def start(self, rank, tokens, ks, source=None):
        """A request on `rank`: pin what the rank has, take or receive the rest. Returns its state or None."""
        req = Req()
        m = rank.keep.reuse_limit(req, tokens) // TPB
        held = rank.pages.hold(ks[:m])
        assert len(held) == m, "the rank claims a block it does not hold"
        rest = ks[m:]
        lease, n, src, kind, slot = (0, 0, None, None, None)
        if source is None and rest:
            lease, n, src, kind, slot = self.master.acquire(rank.rid, rest, self.now)
        slots = rank.pages.alloc(len(rest))
        if slots is None:
            self.master.read_done(lease)
            rank.pages.unhold(held)
            return None
        return dict(
            req=req,
            rank=rank,
            m=m,
            held=held,
            rest=rest,
            slots=slots,
            lease=lease,
            n=n,
            src=src,
            kind=kind,
            slot=slot,
            source=source,
            tokens=tokens,
            ks=ks,
        )

    def fill(self, st):
        """The bytes arrive: copied from where the master said, received from the ctx rank, or computed."""
        rank, rest, slots = st["rank"], st["rest"], st["slots"]
        if st["source"] is not None:
            for k, s in zip(rest, slots):
                v = st["source"].pages.mem[st["source"].pages.slot[k]]
                assert v == val(k), "the hand-over copied a wrong block"
                rank.pages.mem[s] = v
        else:
            for j in range(st["n"]):
                r = self.ranks[int(st["src"][j])]
                v = r.pages.mem[st["slot"][j]] if st["kind"][j] == ON_GPU else r.host[st["slot"][j]]
                assert v == val(rest[j]), (
                    f"read a wrong block from rank {r.rid} ({'GPU' if st['kind'][j] == ON_GPU else 'host'})"
                )
                rank.pages.mem[slots[j]] = v
                self.count["copied_gpu" if st["kind"][j] == ON_GPU else "copied_host"] += 1
                if r is rank and st["kind"][j] == ON_GPU:
                    self.count["copied_own_gpu"] += (
                        1  # from a parked keeper of the request's own GPU
                    )
            self.master.read_done(st["lease"])
            for k, s in zip(rest[st["n"] :], slots[st["n"] :]):
                rank.pages.mem[s] = val(k)
                self.count["computed"] += 1
        rank.pages.commit(rest, slots)
        table = [rank.pages.slot[k] for k in st["ks"]]
        done, upto = rank.keep.on_commit(st["req"], st["tokens"], len(st["ks"]) * TPB, slots=table)
        ks, sl = st["ks"][done:upto], table[done:upto]
        rank.later(
            self.rng.randint(0, 2), lambda: self.master.have(rank.rid, ks, sl, rank.now, depth=done)
        )

    def finish(self, st):
        rank, ks = st["rank"], st["ks"]
        kept = rank.keep.on_release(
            st["req"],
            len(ks) * TPB,
            st["tokens"],
            lambda kid, toks: Cache(rank.pages, ks[: len(toks) // TPB]),
        )
        rank.pages.unhold(st["held"])
        rank.pages.unhold(st["rest"])
        if kept:
            sl, kid = rank.keep.slots_of(kept), rank.keep.by_last_key.get(kept[-1])
            rank.later(0, lambda: self.master.kept(rank.rid, kept, sl, rank.now, kid=kid))


def one_home(master):
    """Every block the master knows has a home, and no two blocks have the same one."""
    ids = np.fromiter(master.key2id.values(), np.int64, len(master.key2id))
    assert (master.home[ids] >= 0).all(), "a block the master knows has no home"
    where = np.stack([master.home[ids], master.kind[ids], master.slot[ids]], axis=1)
    assert np.unique(where, axis=0).shape[0] == ids.size, "two blocks have the same home"
    assert int(master.is_parked[ids].sum()) == master.parked_now == len(master.piece_of)
    assert not master.is_parked[: master.n][master.home[: master.n] < 0].any(), (
        "a forgotten block is still parked"
    )


def check_end(master, ranks, count):
    """After everything has settled.

    Every block the master knows is where the master says, with the right content, and the master and the ranks agree on
    what is parked.
    """
    one_home(master)
    for k, i in master.key2id.items():
        r = ranks[int(master.home[i])]
        s = int(master.slot[i])
        if master.is_parked[i]:
            assert master.kind[i] == ON_GPU and any(
                s in kp.slots for kp in r.keep.parked.values()
            ), "a parked block is in no parked keeper of its rank"
            assert r.pages.mem[s] == val(k), "wrong content in a parked keeper"
            count["end_parked"] += 1
        elif master.kind[i] == ON_GPU:
            assert r.pages.holds.get(k, 0) > 0, "a block whose home is a GPU is not held there"
            assert r.pages.slot[k] == s and r.pages.mem[s] == val(k), (
                "wrong slot or content on the GPU"
            )
            count["end_on_gpu"] += 1
        else:
            assert r.host[s] == val(k), "wrong content in host memory"
            count["end_in_host"] += 1
    assert not master.leases and not master.pushes and not master.parks
    assert master.parking == 0 and all(not r.parking for r in master.ranks.values())
    assert not master.waiting and master.waiting_blocks == 0, "an ask still waits for a host slot"
    for r in ranks.values():
        # the master's count of lent slots is the rank's, and every parked keeper the rank has is known to it
        assert master.ranks[r.rid].lent == r.keep.lent, (
            r.rid,
            master.ranks[r.rid].lent,
            r.keep.lent,
        )
        assert set(master.ranks[r.rid].pieces) == set(r.keep.parked), (
            "the master and a rank differ on parked keepers"
        )
        used = sum(len(kp.slots) for kp in r.keep.parked.values())
        assert len(r.pages.free) + len(r.pages.slot) + used <= r.pages.nslots
    assert not any(r.held for r in master.ranks.values()), (
        "a let-go still waits although no lease is open"
    )


def run(
    seed=0,
    steps=4000,
    lookahead=1,
    fault=None,
    users=30,
    room="ctx",
    window=30.0,
    host_free=HOST_FREE,
    leave_wait=LEAVE_WAIT,
):
    rng = random.Random(seed)
    master = Mirror(
        cap_blocks=64,
        lease_s=1e9,
        gpu_room=room != "none",
        park_min=4,
        park_max=32,
        host_free=host_free,
        leave_wait_s=leave_wait,
    )
    if fault == "gate":
        master._gate = False
    if fault == "forget":
        master._forget_named = False
    ranks = {}
    for rid in range(8):
        ctx = rid < 4
        ranks[rid] = Rank(
            rid,
            f"{'c' if ctx else 'g'}{rid % 2}",
            220 if ctx else 300,
            lookahead,
            rng,
            master,
            fault,
            lend=lends(room, "context" if ctx else "generation"),
            window=window,
        )
        ranks[rid].host = np.full(70, -1, np.int64)
        master.add_rank(rid, node=ranks[rid].node, host_slots=70)
    ctxs, gens = [ranks[r] for r in range(4)], [ranks[r] for r in range(4, 8)]
    common = [rng.randrange(1 << 20) for _ in range(TPB * 2)]
    state, inflight = {}, []
    w = World(master, ranks, rng)
    count, start, fill, finish = w.count, w.start, w.fill, w.finish

    for _ in range(steps):
        now = w.tick()
        x = rng.random()
        if x < 0.35 and len(inflight) < 10:
            u = rng.randrange(users)
            us = state.setdefault(
                u,
                dict(
                    base=common + [rng.randrange(1 << 20) for _ in range(TPB)], tail={}, busy=set()
                ),
            )
            b = rng.choice([0, 0, 0, 1])
            if b not in us["busy"]:
                tail = us["tail"].setdefault(b, [])
                tail.extend(rng.randrange(1 << 20) for _ in range(rng.randint(60, 500)))
                tokens = us["base"] + tail
                ks = keys.chain(tokens, TPB, lookahead, keys.seed(None, lookahead))
                st = start(rng.choice(ctxs), tokens, ks)
                if st is None:
                    count["refused"] += 1
                else:
                    us["busy"].add(b)
                    count["requests"] += 1
                    count["blocks"] += len(ks)
                    count["matched_here"] += st["m"]
                    inflight.append(
                        dict(user=u, branch=b, phase="loading", due=now + rng.randint(0, 4), st=st)
                    )
        elif inflight:
            r = rng.choice(inflight)
            st = r["st"]
            if r["phase"] == "loading" and r["due"] <= now:
                fill(st)
                r["phase"] = "prefilled"
            elif r["phase"] == "prefilled":
                g = start(rng.choice(gens), st["tokens"], st["ks"], source=st["rank"])
                if g is None:
                    count["gen_refused"] += 1
                else:
                    fill(g)
                    finish(st)
                    r.update(phase="decode", st=g)
            elif r["phase"] == "decode":
                finish(st)
                state[r["user"]]["busy"].discard(r["branch"])
                inflight.remove(r)
                count["turns"] += 1
        w.poll()
        if _ % 200 == 0:
            one_home(master)

    # drain
    for r in inflight:
        st = r["st"]
        if r["phase"] == "loading":
            fill(st)
        finish(st)
    for _ in range(20):
        w.tick()
        w.poll()
    # park copies that are still running, and what follows from them
    for _ in range(400):
        if not (
            master.parks
            or master.dropping
            or master.waiting
            or any(r.parks or r.reports for r in ranks.values())
        ):
            break
        w.tick()
        w.poll()

    check_end(master, ranks, count)
    count.update({k: v for k, v in master.stats.items() if v})
    for name in ("asked", "asked_again", "hinted", "ordered"):
        count[name] = sum(r.keep.counts[name] for r in ranks.values())
    count.update(
        ctx_keepers=sum(len(r.keep.keepers) - len(r.keep.parked) for r in ctxs),
        gen_keepers=sum(len(r.keep.keepers) - len(r.keep.parked) for r in gens),
    )
    parked = sum(len(r.keep.parked) for r in ranks.values())
    if parked:
        count["parked_keepers"] = parked
    for name in ("park_refused", "park_closed", "drops"):
        n = sum(r.keep.counts[name] for r in ranks.values())
        if n:
            count[name] = n
    return count


def test_pool_moves(room="ctx"):
    total = Counter()
    for seed in range(8):
        total.update(run(seed, room=room))
    assert (
        total["turns"] > 0
        and total["copied_gpu"] > 0
        and total["copied_host"] > 0
        and total["pushed"] > 0
    )
    assert total["host_evicted"] > 0 and total["let_go_orders"] > 0 and total["asked_again"] > 0
    if room != "none":
        # blocks were parked, read from parked keepers of other GPUs and of the reader's own, dropped by ranks
        # that needed the room and by the master when no rank had spare room
        assert total["parked"] > 0 and total["parked_taken"] > 0 and total["copied_own_gpu"] > 0, (
            dict(total)
        )
        assert (
            total["parked_dropped"] > 0 and total["drop_orders"] > 0 and total["park_stale"] > 0
        ), dict(total)
        # Nothing is dropped while a slot is free somewhere: asks waited for parks, and the blocks that were
        # forgotten with spare room or a park on its way (the park took longer than the wait) are few.
        assert total["leave_waits"] > 0 and total["evicted_with_room"] * 20 < total["pushed"], dict(
            total
        )
    return dict(total)


def test_room_none_is_as_before():
    """With no GPU lending room, every number is the one from before host memory and GPU room were one pool."""
    total = test_pool_moves(room="none")
    differ = {
        k: (total.get(k), BEFORE_ONE_POOL.get(k))
        for k in set(total) | set(BEFORE_ONE_POOL)
        if total.get(k) != BEFORE_ONE_POOL.get(k)
    }
    assert not differ, differ
    return dict(same_numbers=len(total))


def test_faults_are_seen():
    """With one rule switched off, the test must fail."""
    seen = {}
    for fault in ("gate", "tail", "forget", "busy"):
        n = 0
        for seed in range(8):
            try:
                run(seed, fault=fault)
            except AssertionError:
                n += 1
        assert n > 0, f"the test does not see the fault '{fault}'"
        seen[fault] = n
    return seen


if __name__ == "__main__":
    print("ctx GPUs lend room:", test_pool_moves())
    print("all GPUs lend room:", test_pool_moves(room="all"))
    print("no GPU lends room: as before,", test_room_none_is_as_before())
    print("seeds (of 8) in which each injected fault was seen:", test_faults_are_seen())
