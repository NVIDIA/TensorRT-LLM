# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage B without the engine.

Ranks that keep and let go (kv_pool.rank.keep) and the master that follows them (kv_pool.master.mirror), with a stand-in
page manager per rank.

Each turn is prefilled on a ctx rank, handed over to a gen rank and decoded there. The master learns what each rank
holds and tells a rank to let a chain go once the chain lives on another rank. At the end every block the master
knows has its home on a rank that really keeps it, and a chain is kept on one rank only.

Run:  python -m kv_pool.tests.test_mirror
"""

import random
from collections import Counter

import numpy as np

from kv_pool import keys
from kv_pool.master.mirror import (
    CHAIN,
    CHAIN_WAIT_S,
    DROP,
    HINT,
    LEAVE_WAIT_S,
    LET_GO,
    ON_GPU,
    PARK,
    PARK_MAX,
    PARK_MIN,
    PARK_RETRY_S,
    PARK_WAIT_S,
    PUSH,
    ROOM_FRESH_S,
    Mirror,
)
from kv_pool.rank.keep import KeptBlocks
from kv_pool.tests.test_keep import TPB, Cache, Pages, Req


class Rank:
    def __init__(self, rid, slots, lookahead):
        self.rid = rid
        self.pages = Pages(slots)
        self.keep = KeptBlocks(
            TPB,
            lookahead,
            self.pages.free_share,
            lambda kid, cache: cache.close(),
            low=0.10,
            high=0.25,
        )

    def poll(self, master):
        for o in master.take_orders(self.rid):
            if o[0] == "hint":
                self.keep.apply_hint(o[1], o[2])
        self.keep.poll()
        gone = self.keep.take_gone()
        if gone:
            master.gone(self.rid, gone)

    def serve(self, master, tokens, ks, now, whole_chain):
        """Pin what this rank holds of the chain, compute or receive the rest, commit. Returns the request state."""
        req = Req()
        m = self.keep.reuse_limit(req, tokens) // TPB
        mine = Cache(self.pages, ks[:m])
        assert len(mine.held) == m
        if not self.pages.add(ks[m:]):
            mine.close()
            return None
        self.keep.on_commit(req, tokens, len(ks) * TPB)
        report = ks if whole_chain else ks[m:]
        if report:
            master.have(self.rid, report, [hash(k) & 0xFFFF for k in report], now)
        return dict(req=req, mine=mine, m=m)

    def finish(self, master, st, tokens, ks, now):
        kept = self.keep.on_release(
            st["req"],
            len(ks) * TPB,
            tokens,
            lambda kid, toks: Cache(self.pages, ks[: len(toks) // TPB]),
        )
        st["mine"].close()
        self.pages.unhold(ks[st["m"] :])
        if kept:
            master.kept(self.rid, kept, [hash(k) & 0xFFFF for k in kept], now)


def run(seed=0, steps=2500, lookahead=1):
    rng = random.Random(seed)
    ctx = [Rank(r, 300, lookahead) for r in range(4)]
    gen = [Rank(r, 500, lookahead) for r in range(4, 8)]
    ranks = ctx + gen
    master = Mirror(cap_blocks=64)
    for r in ranks:
        master.add_rank(r.rid)
    users, inflight, now = {}, [], 0.0
    count = Counter()

    def poll_all():
        for r in ranks:
            r.poll(master)

    for _ in range(steps):
        now += 1.0
        x = rng.random()
        if x < 0.45 and len(inflight) < 8:
            u = rng.randrange(25)
            st = users.setdefault(
                u, dict(base=[rng.randrange(1 << 20) for _ in range(TPB * 3)], tail={}, busy=set())
            )
            b = rng.choice([0, 0, 1, 2])
            if b in st["busy"]:
                continue
            tail = st["tail"].setdefault(b, [])
            tail.extend(rng.randrange(1 << 20) for _ in range(rng.randint(40, 300)))
            tokens = st["base"] + tail
            ks = keys.chain(tokens, TPB, lookahead, keys.seed(None, lookahead))
            c = rng.choice(ctx)
            s = c.serve(master, tokens, ks, now, whole_chain=False)
            if s is None:
                count["refused"] += 1
                continue
            st["busy"].add(b)
            inflight.append(
                dict(user=u, branch=b, tokens=tokens, ks=ks, phase="prefill", rank=c, st=s)
            )
        elif x < 0.85 and inflight:
            r = rng.choice(inflight)
            if r["phase"] == "prefill":
                g = rng.choice(gen)
                s = g.serve(master, r["tokens"], r["ks"], now, whole_chain=True)
                if s is None:
                    count["refused"] += 1
                    continue
                r["rank"].finish(master, r["st"], r["tokens"], r["ks"], now)
                r.update(phase="decode", rank=g, st=s)
            else:
                r["rank"].finish(master, r["st"], r["tokens"], r["ks"], now)
                users[r["user"]]["busy"].discard(r["branch"])
                inflight.remove(r)
                count["turns"] += 1
        poll_all()
    while inflight:
        now += 1.0
        r = inflight.pop()
        if r["phase"] == "prefill":
            g = rng.choice(gen)
            s = g.serve(master, r["tokens"], r["ks"], now, whole_chain=True)
            r["rank"].finish(master, r["st"], r["tokens"], r["ks"], now)
            if s is not None:
                g.finish(master, s, r["tokens"], r["ks"], now)
        else:
            r["rank"].finish(master, r["st"], r["tokens"], r["ks"], now)
        poll_all()
    for _ in range(3):
        poll_all()
    # every block the master knows is kept by its home rank
    by_rank = {r.rid: r for r in ranks}
    live = 0
    for k, i in master.key2id.items():
        home = int(master.home[i])
        assert k in by_rank[home].keep.mirror, "the master's home rank does not keep the block"
        live += 1
    # a chain is kept on one rank only: every kept chain end has its home on the rank that keeps it
    holders = Counter()
    for r in ranks:
        for kp in r.keep.keepers.values():
            i = master.key2id.get(kp.keys[-1])
            assert i is not None and int(master.home[i]) == r.rid, (
                "a rank keeps a chain that lives elsewhere"
            )
        holders.update(r.keep.mirror.keys())
    dup = sum(1 for k, c in holders.items() if c > 1)
    count.update(
        blocks=live,
        kept_twice=dup,
        ctx_keepers=sum(len(r.keep.keepers) for r in ctx),
        gen_keepers=sum(len(r.keep.keepers) for r in gen),
        **master.stats,
    )
    count.update(
        {
            "ordered": sum(r.keep.counts["ordered"] for r in ranks),
            "low_mark_let_go": sum(
                r.keep.counts["let_go"] - r.keep.counts["ordered"] - r.keep.counts["superseded"]
                for r in ranks
            ),
        }
    )
    return count


def test_sums():
    """Check mode: the checksum a writer reports comes back with the lease, wherever the block is by then."""
    m = Mirror(cap_blocks=4)
    for r in range(3):
        m.add_rank(r, node=f"n{r}", host_slots=8)
    keys = [f"k{i}" for i in range(6)]
    sums = np.arange(100, 106, dtype=np.uint64)
    m.have(0, keys, np.arange(6), 1.0, sums=sums)
    lid, n, src, kind, slot, got = m.acquire(1, keys, 2.0, sums=True)
    assert n == 6 and (got == sums).all() and (src == 0).all()
    m.read_done(lid)
    # a copy reports the same bytes, a second computation other ones
    m.have(1, keys[:4], np.arange(4), 3.0, sums=sums[:4])
    again = sums.copy()
    again[4] += 1
    m.have(2, keys[4:], np.arange(2), 4.0, sums=again[4:])
    assert m.stats["sum_same"] == 5 and m.stats["sum_changed"] == 1, m.stats
    lid, n, src, kind, slot, got = m.acquire(0, keys, 5.0, sums=True)
    assert n == 6 and (got == again).all() and src.tolist() == [1, 1, 1, 1, 2, 2]
    m.read_done(lid)
    # a block without a slot is dropped together with its checksum
    m.have(0, ["x", "y", "z"], np.array([7, -1, 9]), 6.0, sums=np.array([1, 2, 3], np.uint64))
    assert m.acquire(1, ["x", "z"], 7.0, sums=True)[5].tolist() == [1, 3]
    # a rank that reports no checksum: the lease carries none
    m.have(0, ["p"], np.array([3]), 8.0)
    assert m.acquire(1, ["p"], 9.0, sums=True)[5] is None
    assert m.acquire(1, ["nothing"], 9.0, sums=True) == (0, 0, None, None, None, None)
    assert m.acquire(1, ["nothing"], 9.0) == (0, 0, None, None, None)
    m.checked(10, 0)
    m.checked(3, 2)
    assert m.stats["checked"] == 15 and m.stats["mismatch"] == 2
    return dict(sum_same=m.stats["sum_same"], sum_changed=m.stats["sum_changed"])


def test_checked_acquire_stops_before_unsigned_blocks():
    m = Mirror(cap_blocks=4)
    m.add_rank(0)
    m.add_rank(1)
    keys = ["signed", "unmeasured", "later_signed"]
    m.have(0, keys[:1], [0], 1.0, sums=[42])
    m.have(0, keys[1:2], [1], 1.0)
    m.have(0, keys[2:], [2], 1.0, sums=[24])
    lease, n, _, _, _, got = m.acquire(1, keys, 2.0, sums=True, require_sums=True)
    assert n == 1 and got.tolist() == [42]
    m.read_done(lease)
    assert m.acquire(1, keys[1:], 2.1, sums=True, require_sums=True)[:2] == (0, 0)
    assert m.stats["checksum_omitted_blocks"] == 4
    lease, n, _, _, _, got = m.acquire(1, keys, 2.2, sums=True)
    assert n == 3 and got is None
    m.read_done(lease)


def test_held_let_go_is_answered():
    """A let-go that waits for a lease is sent when the lease ends, also when the lease read from another GPU."""
    m = Mirror(cap_blocks=8)
    for r in range(3):
        m.add_rank(r, node=f"n{r}", host_slots=16)
    keys = [f"k{i}" for i in range(4)]
    m.have(0, keys, np.arange(4), 1.0, sums=np.arange(4, dtype=np.uint64))
    lid, n, src, kind, slot = m.acquire(2, keys, 2.0)  # rank 2 copies the blocks from rank 0's GPU
    assert n == 4 and (src == 0).all()
    m.have(
        1, keys, np.arange(4), 3.0, sums=np.arange(4, dtype=np.uint64)
    )  # rank 1 has them too: now their home
    m.kept(1, keys, np.arange(4), 3.5, kid=7)
    assert m.acquire(0, keys, 3.6, sums=True)[5] is not None  # reported as kept: the checksums stay
    m.read_done(m.next_lid - 1)
    m.take_orders(0)
    m.take_orders(1)
    m.leaving(1, keys[-1], 7, 1, keys, np.arange(4), 4.0)  # rank 1 asks to let its keeper go
    orders = m.take_orders(1)
    push = [o for o in orders if o[0] == PUSH]
    if push:
        m.pushed(push[0][1], True, 5.0)
        orders = m.take_orders(1)
    assert not [o for o in orders if o[0] == LET_GO], (
        orders
    )  # the lease of rank 2 still reads these blocks
    assert m.summary()["held"] == {1: 1}
    m.read_done(lid)  # that lease read from rank 0, and rank 1 is the one that waits
    assert [o for o in m.take_orders(1) if o[0] == LET_GO]
    assert not m.summary()["held"]
    return dict(let_go_held=m.stats["let_go_held"])


def test_chain_by_request():
    """A generation rank gets the keys of the blocks it received from the master, by the request's id."""
    m = Mirror(cap_blocks=8)
    for r in range(3):
        m.add_rank(r, node=f"n{r}", host_slots=16)
    keys = [f"k{i}" for i in range(6)]
    # the context rank reports its chain in two commits, under the request's id
    m.have(0, keys[:4], np.arange(4), 1.0, depth=0, ref=77)
    m.chain(
        1, 77, 6, 1.1
    )  # the generation rank asks before the second report is in: the answer waits
    assert not m.take_orders(1)
    m.have(0, keys[4:], np.arange(4, 6), 1.2, depth=4, ref=77)
    assert m.take_orders(1) == [(CHAIN, 77, keys)]
    m.chain(1, 77, 5, 1.3)  # known: answered at once
    assert m.take_orders(1) == [(CHAIN, 77, keys[:5])]
    m.chain(2, 99, 3, 2.0)  # a request the master never hears of
    m._expire(2.0 + CHAIN_WAIT_S + 0.1)
    assert m.take_orders(2) == [(CHAIN, 99, None)]
    assert m.stats["chains"] == 2 and m.stats["chains_unknown"] == 1
    m.take_orders(0)

    # The generation rank reports the blocks in its slots: its GPU is their home, the context rank gets a hint.
    m.kept(0, keys, np.arange(6), 3.0, kid=5)
    m.took(1, 77)
    m.have(1, keys, np.arange(10, 16), 3.1)
    assert [o[0] for o in m.take_orders(0)] == [HINT]
    # A report of the context rank that was on its way meanwhile does not take the home back.
    m.have(0, keys[2:], np.arange(2, 6), 3.2, depth=2, ref=77)
    n, src, slot = m.where(keys)
    assert (
        n == 6
        and (src == 1).all()
        and slot.tolist() == list(range(10, 16))
        and m.stats["late_reports"] == 4
    )

    # A context rank can name a whole chain before any of its blocks exists: the question is answered at once.
    later = [f"q{i}" for i in range(5)]
    m.chain_put(88, later)
    m.chain(2, 88, 5, 3.3)
    assert m.take_orders(2) == [(CHAIN, 88, later)]
    m.took(2, 88)
    m.have(2, later, np.arange(5), 3.4)  # the generation rank is first
    m.have(
        0, later, np.arange(30, 35), 3.5, depth=0, ref=88
    )  # the context rank's own report comes after it
    n, src, slot = m.where(later)
    assert n == 5 and (src == 2).all() and slot.tolist() == [0, 1, 2, 3, 4]
    m.kept(1, keys, np.arange(10, 16), 4.0, kid=8)
    # The next turn lands on the same generation rank, in other slots: a second copy of the chain on that GPU.
    m.have(1, keys, np.arange(20, 26), 5.0)
    m.take_orders(1)
    # The rank lets the older copy go and names its slots. Its blocks are not forgotten: their home is the new copy.
    m.leaving(1, keys[-1], 8, 1, keys, np.arange(10, 16), 6.0)
    orders = m.take_orders(1)
    assert [o[0] for o in orders] == [LET_GO], orders
    n, src, slot = m.where(keys)
    assert n == 6 and (src == 1).all() and slot.tolist() == list(range(20, 26))
    return dict(chains=m.stats["chains"], forgotten=m.stats["forgotten"])


def _host_full(host_free, spare=(5000, 100), lends=True, **settings):
    """A master whose host memory (two ranks, 5,000 slots each) holds 199 chains of 50 blocks that rank 3 pushed out.

    The oldest chain first; 50 slots are free. Ranks 0 and 1 have reported spare room.
    """
    m = Mirror(cap_blocks=8, host_free=host_free, **settings)
    for r in range(4):
        m.add_rank(r, node=f"n{r}", host_slots=5000 if r < 2 else 0, lends=lends)
    chains = []
    for c in range(199):
        ks = [f"c{c}b{i}" for i in range(50)]
        slots = np.arange(c * 50, c * 50 + 50)
        m.have(3, ks, slots, float(c))
        m.kept(3, ks, slots, float(c), kid=c)
        chains.append(ks)
    for c, ks in enumerate(chains):
        m.leaving(3, ks[-1], c, 1, ks, np.arange(c * 50, c * 50 + 50), 200.0)
        for o in m.take_orders(3):
            if o[0] == PUSH:
                m.pushed(o[1], True, 200.0)
    m.take_orders(3)
    assert (
        m.summary()["host_free"] == 50 and m.stats["pushed"] == 9950 and m.stats["forgotten"] == 0
    )
    for r, n in enumerate(spare):
        m.room(r, 20000, 20000, n, 200.0, lent=0)
    return m, chains


def _push(m, rank, name, n, now, kid):
    """Rank `rank` computes a chain of `n` blocks, keeps it and asks to let it go.

    Returns its keys and slots; the orders stay with the master.
    """
    ks = [f"{name}{i}" for i in range(n)]
    slots = np.arange(100000 + 1000 * kid, 100000 + 1000 * kid + n)
    m.have(rank, ks, slots, now)
    m.kept(rank, ks, slots, now, kid=kid)
    m.leaving(rank, ks[-1], kid, 1, ks, slots, now)
    return ks, slots


def _pushed(m, rank, now):
    """Carry out the push orders the master has for `rank`. Returns how many there were."""
    n = 0
    for o in m.take_orders(rank):
        if o[0] == PUSH:
            m.pushed(o[1], True, now)
            n += 1
    m.take_orders(rank)
    return n


def test_park_orders():
    """The master's side of parking, with the order sizes of a real pool (64 to 4,096 blocks)."""
    # Host memory has 10,000 slots: the low mark is 100 free slots, the high mark 200.
    m, chains = _host_full((0.01, 0.02))
    assert (
        m.balance(201.0) == 1 and m.balance(201.0) == 0
    )  # one order reaches the high mark; nothing more to do
    (order,) = m.take_orders(0)
    _, pid, keys, parts = order
    assert order[0] == PARK and len(keys) == 150 and sum(len(hs) for _, hs in parts) == 150
    # the oldest blocks: the three oldest chains, whole
    assert set(keys) == set(chains[0] + chains[1] + chains[2])
    ids = np.array([m.key2id[k] for k in keys])
    hosts = [(int(m.home[i]), int(m.slot[i])) for i in ids]
    assert hosts == [(r, int(s)) for r, hs in parts for s in hs], (
        "the keys are not in the order of the host slots"
    )
    assert m.summary()["spare"] == {0: 4850, 1: 100} and m.summary()["lent"] == {0: 150}
    # a block of the order is taken by a request before the copy has ended: it keeps that home
    m.have(2, [chains[0][0]], [7], 202.0)
    # until the report the host slots are neither free nor handed out
    assert m.summary()["host_free"] == 50
    gpu = np.arange(1000, 1150)
    m.parked(0, pid, True, gpu, 77, 203.0)
    taken = keys.index(chains[0][0])
    assert (
        m.stats["parked"] == 149 and m.stats["park_stale"] == 1 and m.summary()["host_free"] == 200
    )
    for j, k in enumerate(keys):
        i = m.key2id[k]
        if j == taken:
            assert (m.home[i], m.kind[i], m.slot[i], bool(m.is_parked[i])) == (2, ON_GPU, 7, False)
        else:
            assert (m.home[i], m.kind[i], m.slot[i], bool(m.is_parked[i])) == (
                0,
                ON_GPU,
                gpu[j],
                True,
            )
    assert m.balance(204.0) == 0 and not m.take_orders(0)

    # The rank's tree reports the same keys as gone (an older holding): the parked copies stay.
    m.gone(0, chains[1])
    assert m.where(chains[1])[0] == 50 and m.stats["forgotten"] == 0
    # A request on the parking rank and one on another rank both get the parked blocks, from rank 0's GPU.
    for asker in (0, 1):
        lid, n, src, kind, slot = m.acquire(asker, chains[1], 205.0)
        assert n == 50 and (src == 0).all() and (kind == ON_GPU).all()
        assert slot.tolist() == [int(gpu[keys.index(k)]) for k in chains[1]]
        m.read_done(lid)
    # A request takes the blocks of chain 1: they are not parked any more, the keeper stays for the others.
    m.have(1, chains[1], np.arange(50), 206.0)
    assert (
        m.stats["parked_taken"] == 50 and m.summary()["parked_now"] == 99 and not m.take_orders(0)
    )
    # The parking rank needs the room while another rank reads a parked block: the let-go waits for the reader,
    # no push is ordered, and the blocks that were still parked are forgotten at the let-go.
    lid = m.acquire(1, chains[2], 207.0)[0]
    m.leaving(0, keys[-1], 77, 1, keys, gpu, 208.0)
    assert not m.take_orders(0) and m.summary()["held"] == {0: 1}
    m.read_done(lid)
    assert m.take_orders(0) == [(LET_GO, keys[-1], 77, 1)]
    assert (
        m.stats["push_orders"] == 199
        and m.stats["parked_dropped"] == 99
        and m.summary()["parked_now"] == 0
    )
    assert m.where(chains[2])[0] == 0 and m.where(chains[1])[0] == 50 and m.summary()["lent"] == {}
    # the rank asked by itself, so it needs that room: it is not spare again before the rank says so
    assert m.summary()["spare"] == {0: 4850, 1: 100}

    # Order sizes. The high mark is 9,000 free slots, so 8,950 blocks have to leave host memory. Rank 0 lends
    # 5,000 slots and rank 1 100: two orders for rank 0, one for rank 1, and the oldest of the rest is dropped.
    m, chains = _host_full((0.01, 0.9))
    m.balance(201.0)
    sizes = [len(o[2]) for o in m.take_orders(0) if o[0] == PARK]
    assert sizes == [PARK_MAX, 5000 - PARK_MAX] and [len(o[2]) for o in m.take_orders(1)] == [100]
    assert m.stats["host_evicted"] == 8950 - 5100 and m.summary()["host_free"] == 50 + 8950 - 5100
    assert m.where(chains[-1])[0] == 50, "the youngest chain was dropped"
    # A rank with less spare room than a whole order gets none: host blocks are dropped then.
    m, chains = _host_full((0.01, 0.02), spare=(PARK_MIN - 1, 0))
    assert (
        m.balance(201.0) == 3 and not m.take_orders(0) and m.stats["host_evicted"] == 150
    )  # three chains
    # A rank whose report is old gets no order either.
    m, chains = _host_full((0.01, 0.02))
    m.balance(300.0)
    assert not m.take_orders(0) and m.stats["park_orders"] == 0 and m.stats["host_evicted"] == 150

    # With no rank to lend room, one call drops at most one order's worth of blocks: the next calls go on.
    m, chains = _host_full((0.01, 0.9), spare=(0, 0))
    assert m.balance(201.0) > 0 and m.stats["host_evicted"] == PARK_MAX
    calls = 1
    while m.balance(201.0):
        calls += 1
    assert calls == 3 and m.stats["host_evicted"] == 8950 and m.where(chains[-1])[0] == 50
    # A block that was used since it was queued is not one of the oldest: the order leaves it where it is.
    m, chains = _host_full((0.01, 0.02))
    m.have(2, ["x"], [9], 200.5)
    m.kept(
        2, chains[0] + ["x"], np.arange(51), 200.5, kid=1
    )  # rank 2 holds the end of chain 0: the chain is in use
    assert m.balance(201.0) == 1
    assert set(m.take_orders(0)[0][2]) == set(chains[1] + chains[2] + chains[3])
    # No rank's role lends room: host memory keeps no margin, as before the pool was one.
    m, chains = _host_full((0.01, 0.02), lends=False)
    assert m.balance(201.0) == 0 and m.stats["host_evicted"] == 0 and m.summary()["host_free"] == 50

    # A room report that left the rank before a park order reached it does not book the same room twice: the rank
    # says how many slots its parked keepers hold, and spare plus lent is what it lends in all.
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0))
    m.balance(201.0)
    m.room(0, 20000, 20000, 5000, 201.1, lent=0)  # sent before the order arrived
    assert m.summary()["spare"] == {0: 4850} and m.summary()["lent"] == {0: 150}
    m.room(0, 20000, 19850, 4850, 201.2, lent=150)  # sent after the keeper was made
    assert m.summary()["spare"] == {0: 4850}

    # An order that is never reported is given up: its blocks are at rest in host memory again. The rank is only
    # paused (it still has the room), so nothing is dropped meanwhile. If the report comes after all, the rank
    # is told to drop that keeper. After the pause and a new room report the rank gets an order again.
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0))
    m.balance(201.0)
    pid = m.take_orders(0)[0][1]
    t = 201.0 + PARK_WAIT_S
    m.room(0, 20000, 19850, 4850, t, lent=150)
    assert m.balance(t + 1.0) == 0
    assert m.stats["park_failed"] == 150 and m.summary()["lent"] == {} and not m.take_orders(0)
    assert m.stats["host_evicted"] == 0 and m.where(chains[0])[0] == 50
    m.parked(0, pid, True, np.arange(150), 5, t + 2.0)
    assert (
        m.take_orders(0) == [(DROP, 5)]
        and m.stats["park_void"] == 1
        and m.summary()["parked_now"] == 0
    )
    m.room(0, 20000, 20000, 5000, t + 2.5, lent=0)
    assert m.balance(t + 3.0) == 0 and not m.take_orders(0) and m.stats["host_evicted"] == 0
    m.room(0, 20000, 20000, 5000, t + PARK_RETRY_S, lent=0)
    assert m.balance(t + 1.0 + PARK_RETRY_S) == 1 and [o[0] for o in m.take_orders(0)] == [PARK]
    assert m.stats["host_evicted"] == 0
    # If the rank says nothing after the pause, its room no longer counts: the oldest host blocks are dropped.
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0))
    m.balance(201.0)
    m.balance(t + 1.0)
    assert m.stats["park_failed"] == 150 and m.stats["host_evicted"] == 0
    assert (
        m.balance(t + 1.1 + PARK_RETRY_S) > 0
        and m.stats["host_evicted"] == 150
        and m.where(chains[3])[0] == 50
    )
    # A rank that does not poll (no room report since the order was made) loses the order after ROOM_FRESH_S and
    # counts as a rank without room, with no pause: its next report makes it a lender again. Meanwhile the
    # other rank gets what it has room for, and the rest of the oldest host blocks are dropped.
    m, chains = _host_full((0.01, 0.02))
    m.balance(201.0)
    pid = m.take_orders(0)[0][1]
    m.room(1, 20000, 20000, 100, 201.0 + ROOM_FRESH_S, lent=0)
    assert m.balance(201.0 + ROOM_FRESH_S) == 0 and m.stats["park_failed"] == 0  # not yet
    assert m.balance(201.5 + ROOM_FRESH_S) == 2 and m.stats["park_failed"] == 150
    assert [len(o[2]) for o in m.take_orders(1)] == [100] and m.stats["host_evicted"] == 50
    assert m.ranks[0].fails == 0 and m.ranks[0].park_after == float("-inf")
    m.parked(0, pid, False, None, None, 210.0)  # the rank refuses the old order when it polls again
    assert m.stats["park_void"] == 1 and not m.take_orders(0)

    # The rank refuses an order: nothing is parked, nothing is lost, and the next order waits for the rank's next
    # room report. Until then the master still counts the rank's room, so it drops nothing.
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0))
    m.balance(201.0)
    pid = m.take_orders(0)[0][1]
    m.parked(0, pid, False, None, None, 202.0)
    assert (
        m.summary()["lent"] == {} and m.summary()["host_free"] == 50 and m.where(chains[0])[0] == 50
    )
    assert m.stats["park_orders"] == 1 and not m.take_orders(0)
    assert (
        m.balance(202.1) == 0 and m.stats["host_evicted"] == 0 and m.summary()["spare"] == {0: 5000}
    )
    m.room(0, 20000, 20000, 5000, 202.5, lent=0)
    assert m.balance(203.0) == 1 and m.stats["host_evicted"] == 0
    again = m.take_orders(0)
    assert [o[0] for o in again] == [PARK] and set(again[0][2]) == set(
        chains[0] + chains[1] + chains[2]
    )
    # A second refusal in a row: the rank also waits PARK_RETRY_S, whatever it reports, and twice as long after
    # the third. An order it carries out ends that.
    m.parked(0, again[0][1], False, None, None, 204.0)
    m.room(0, 20000, 20000, 5000, 204.5, lent=0)
    assert m.balance(205.0) == 0 and not m.take_orders(0) and m.stats["host_evicted"] == 0
    m.room(0, 20000, 20000, 5000, 203.5 + PARK_RETRY_S, lent=0)
    assert m.balance(204.0 + PARK_RETRY_S) == 1
    third = m.take_orders(0)
    assert [o[0] for o in third] == [PARK] and m.stats["park_orders"] == 3
    m.parked(0, third[0][1], False, None, None, 210.0)
    assert m.ranks[0].park_after == 210.0 + 2 * PARK_RETRY_S and m.ranks[0].fails == 3
    m.room(0, 20000, 20000, 5000, 209.5 + 2 * PARK_RETRY_S, lent=0)
    assert m.balance(210.0 + 2 * PARK_RETRY_S) == 1
    _, pid, keys, parts = m.take_orders(0)[0]
    m.parked(0, pid, True, np.arange(150), 4, 221.0)
    assert m.ranks[0].fails == 0 and m.stats["parked"] == 150 and m.stats["host_evicted"] == 0
    # The copy of an order fails: the rank is told to drop the keeper and gets no order for PARK_RETRY_S, also
    # after a new room report. Nothing is dropped in that time.
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0))
    m.balance(201.0)
    m.parked(0, m.take_orders(0)[0][1], False, None, 6, 202.0)
    assert (
        m.take_orders(0) == [(DROP, 6)]
        and m.where(chains[0])[0] == 50
        and m.summary()["lent"] == {}
    )
    m.room(0, 20000, 20000, 5000, 202.5, lent=0)
    assert m.balance(203.0) == 0 and not m.take_orders(0) and m.stats["host_evicted"] == 0
    m.room(0, 20000, 20000, 5000, 201.5 + PARK_RETRY_S, lent=0)
    assert m.balance(202.0 + PARK_RETRY_S) == 1 and [o[0] for o in m.take_orders(0)] == [PARK]

    # A block that leaves a GPU while host memory has no slot for it waits for the slots that a park is about to
    # free: nothing is forgotten for it. The master orders more parks for the blocks that wait.
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0))
    m.balance(201.0)
    _, pid, keys, parts = m.take_orders(0)[0]
    _push(m, 3, "late", 120, 201.1, 500)
    assert not m.take_orders(3) and m.summary()["waiting"] == 1 and m.stats["leave_waits"] == 1
    assert (
        m.balance(201.2) == 1
        and [len(o[2]) for o in m.take_orders(0)] == [120]
        and not m.take_orders(3)
    )
    m.parked(0, pid, True, np.arange(150), 9, 201.5)
    m.balance(201.6)
    assert (
        m.summary()["waiting"] == 0
        and _pushed(m, 3, 201.7) == 1
        and m.stats["pushed"] == 9950 + 120
    )
    assert (
        m.stats["host_evicted"] == 0
        and m.stats["evicted_with_room"] == 0
        and m.stats["leave_wait_late"] == 0
    )
    assert m.where(chains[3])[0] == 50
    # If the park does not land in time, the ask takes the slots of older host blocks after LEAVE_WAIT_S.
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0))
    m.balance(201.0)
    _push(m, 3, "late", 120, 201.1, 500)
    m.balance(201.0 + LEAVE_WAIT_S)
    assert m.summary()["waiting"] == 1 and not [o for o in m.take_orders(3) if o[0] == PUSH]
    m.balance(201.1 + LEAVE_WAIT_S)
    assert (
        m.summary()["waiting"] == 0
        and _pushed(m, 3, 203.0) == 1
        and m.stats["leave_wait_late"] == 1
    )
    assert (
        m.stats["host_evicted"] == 70
        and m.stats["evicted_with_room"] == 70
        and m.stats["dropped_no_room"] == 0
    )
    # With no park on its way and no rank with spare room the ask does not wait; neither with a wait of 0.
    m, chains = _host_full((0.01, 0.02), spare=(0, 0), lends=False)
    _push(m, 3, "late", 120, 201.1, 500)
    assert (
        _pushed(m, 3, 201.2) == 1 and m.stats["leave_waits"] == 0 and m.stats["host_evicted"] == 70
    )
    assert m.stats["evicted_with_room"] == 0
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0), leave_wait_s=0)
    m.balance(201.0)
    _push(m, 3, "late", 120, 201.1, 500)
    assert (
        _pushed(m, 3, 201.2) == 1
        and m.stats["leave_waits"] == 0
        and m.stats["evicted_with_room"] == 70
    )

    # A keeper none of whose blocks is still parked is dropped, and its room is spare again at once.
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0))
    m.balance(201.0)
    _, pid, keys, parts = m.take_orders(0)[0]
    m.parked(0, pid, True, np.arange(150), 9, 202.0)
    m.have(2, keys, np.arange(150), 203.0)
    assert m.take_orders(0) == [(DROP, 9)] and m.summary()["parked_now"] == 0
    m.leaving(0, keys[-1], 9, 1, keys, np.arange(150), 204.0)
    assert m.take_orders(0) == [(LET_GO, keys[-1], 9, 1)] and m.where(chains[0])[0] == 50
    assert m.summary()["spare"] == {0: 5000} and m.summary()["lent"] == {}
    # A park all of whose blocks were taken during the copy: the keeper holds nothing and the rank is told to
    # drop it. Its slots stay lent until the let-go, because the rank has them until then.
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0))
    m.balance(201.0)
    _, pid, keys, parts = m.take_orders(0)[0]
    m.have(2, keys, np.arange(150), 201.5)
    m.parked(0, pid, True, np.arange(150), 9, 202.0)
    assert (
        m.stats["park_stale"] == 150 and m.take_orders(0) == [(DROP, 9)] and m.stats["parked"] == 0
    )
    assert m.summary()["lent"] == {0: 150} and m.summary()["spare"] == {0: 4850}
    m.leaving(0, keys[-1], 9, 1, keys, np.arange(150), 202.5)
    assert m.take_orders(0) == [(LET_GO, keys[-1], 9, 1)]
    assert m.summary()["lent"] == {} and m.summary()["spare"] == {0: 5000} and not m.dropping
    # A rank that asks to let a keeper go before it has reported the park may have closed it by the time the
    # report arrives: nothing gets its home there.
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0))
    m.balance(201.0)
    _, pid, keys, parts = m.take_orders(0)[0]
    m.leaving(0, keys[-1], 9, 1, keys, np.arange(150), 201.5)
    assert m.take_orders(0) == [(LET_GO, keys[-1], 9, 1)]
    m.parked(0, pid, True, np.arange(150), 9, 202.0)
    assert (
        m.stats["parked"] == 0
        and m.summary()["parked_now"] == 0
        and m.take_orders(0) == [(DROP, 9)]
    )
    assert m.summary()["lent"] == {} and m.where(chains[0])[0] == 50 and not m.ranks[0].early
    i = m.key2id[chains[0][0]]
    assert m.kind[i] != ON_GPU, "a block got its home in a keeper that the rank had let go"
    # The asks a rank sends while park orders are out to it are remembered only as long as an order made before
    # them is out.
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0))
    m.balance(201.0)
    first = m.take_orders(0)[0]
    for kid in range(700, 720):
        m.leaving(0, f"none{kid}", kid, 1, [], [], 201.5)
    _push(m, 3, "late", 40, 201.6, 500)
    assert (
        _pushed(m, 3, 201.6) == 1 and m.balance(201.7) == 1
    )  # host memory is short again: a second order
    second = [o for o in m.take_orders(0) if o[0] == PARK][0]
    m.leaving(0, "none720", 720, 1, [], [], 201.8)
    assert len(m.ranks[0].early) == 21
    m.parked(0, first[1], True, np.arange(150), 9, 202.0)
    assert list(m.ranks[0].early) == [720], (
        "asks from before the second order was made are still remembered"
    )
    m.parked(0, second[1], True, np.arange(len(second[2])), 10, 203.0)
    assert not m.ranks[0].early and m.summary()["parked_keepers"] == 2

    # Parked keepers that are gone do not pile up in the age order of the keepers.
    m, chains = _host_full((0.01, 0.02), spare=(5000, 0))
    for i in range(100):
        now = 300.0 + i
        m.room(0, 20000, 20000, 5000, now, lent=0)
        assert m.balance(now) == 1
        _, pid, keys, parts = m.take_orders(0)[0]
        m.parked(0, pid, True, np.arange(len(keys)), 1000 + i, now)
        m.have(2, keys, np.arange(len(keys)) + 1000 * i, now)  # a request takes them all
        assert m.take_orders(0) == [(DROP, 1000 + i)]
        m.leaving(0, keys[-1], 1000 + i, 1, keys, np.arange(len(keys)), now)
        assert m.take_orders(0) == [(LET_GO, keys[-1], 1000 + i, 1)]
        _push(m, 3, f"more{i}-", len(keys), now, 2000 + i)  # host memory fills up again
        assert _pushed(m, 3, now) == 1
    assert (
        m.stats["parked"] == 15000
        and m.summary()["parked_keepers"] == 0
        and m.stats["host_evicted"] == 0
    )
    assert len(m.piece_heap) <= 65, len(m.piece_heap)

    # No rank has spare room and the oldest block of the pool is parked: its rank is told to drop that keeper, and
    # the keeper's slots count as room on its way. If the rank does not poll, they stop counting after
    # ROOM_FRESH_S, and the oldest host blocks are dropped instead.
    m, chains = _host_full((0.01, 0.02), spare=(150, 0))
    m.balance(201.0)
    _, pid, keys, parts = m.take_orders(0)[0]
    m.parked(0, pid, True, np.arange(150), 9, 202.0)
    _push(m, 3, "more", 160, 203.0, 700)
    assert _pushed(m, 3, 203.0) == 1 and m.summary()["host_free"] == 40
    m.room(0, 20000, 19850, 0, 203.0, lent=150)
    assert (
        m.balance(203.0) == 2 and m.take_orders(0) == [(DROP, 9)] and m.stats["host_evicted"] == 10
    )
    assert (
        m.balance(204.0) == 0
        and m.balance(204.0 + ROOM_FRESH_S) == 0
        and m.stats["host_evicted"] == 10
    )
    assert m.balance(204.1 + ROOM_FRESH_S) > 0 and m.stats["host_evicted"] == 160
    assert m.where(keys)[0] == 150, "the parked blocks stay until the rank lets the keeper go"

    # A rank that is gone takes its parked blocks along.
    m, chains = _host_full((0.01, 0.02))
    m.balance(201.0)
    _, pid, keys, parts = m.take_orders(0)[0]
    m.parked(0, pid, True, np.arange(150), 9, 202.0)
    m.drop_rank(0)
    s = m.summary()
    assert s["parked_now"] == 0 and not s["lent"] and not m.piece_of and m.where(chains[0])[0] == 0
    assert s["parked_keepers"] == 0 and m.lenders == 3 and not m.take_orders(0)
    # Also a keeper it was told to drop: that keeper no longer counts as room on its way, so the next balance
    # uses the room of the rank that is left.
    m, chains = _host_full((0.01, 0.02))
    m.balance(201.0)
    _, pid, keys, parts = m.take_orders(0)[0]
    m.parked(0, pid, True, np.arange(150), 9, 202.0)
    m.have(2, keys, np.arange(150), 202.5)
    assert len(m.dropping) == 1
    m.drop_rank(0)
    s = m.summary()
    assert not m.dropping and s["parked_keepers"] == 0 and not s["lent"]
    low = int(np.ceil(0.01 * s["host_slots"]))
    _push(m, 3, "after", s["host_free"] - low + 10, 203.0, 600)
    assert _pushed(m, 3, 203.0) == 1 and m.summary()["host_free"] == low - 10
    m.room(1, 20000, 20000, 100, 203.0, lent=0)
    assert m.balance(203.1) >= 1 and [o[0] for o in m.take_orders(1)] == [PARK]
    return dict(order=150, sizes=sizes)


def test_mirror():
    total = Counter()
    for seed in range(6):
        total.update(run(seed))
    assert total["turns"] > 0 and total["ordered"] > 0 and total["ctx_keepers"] == 0
    return dict(total)


if __name__ == "__main__":
    print(test_mirror())
    print(test_sums())
    print(test_held_let_go_is_answered())
    print(test_chain_by_request())
    print(test_park_orders())
