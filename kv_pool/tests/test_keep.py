# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The keep-and-let-go rules of a rank (kv_pool.rank.keep) against a stand-in for the page manager.

The stand-in has the behaviour the keeper probe confirmed on the real page manager: a block that a cache holds is
never dropped, a block nobody holds is dropped oldest first when slots are needed, and an allocation fails cleanly
when too little can be dropped.

Run:  python -m kv_pool.tests.test_keep
"""

import random
from collections import Counter, OrderedDict

from kv_pool import keys
from kv_pool.rank.keep import KeptBlocks

TPB = 64


class Pages:
    """Stand-in page manager: blocks by key, holders per block, drop of unheld blocks oldest first."""

    def __init__(self, slots):
        self.slots = slots
        self.holds = Counter()
        self.present = set()
        self.loose = OrderedDict()  # unheld blocks, oldest first

    def free_share(self):
        return (self.slots - len(self.present) + len(self.loose)) / self.slots

    def hold(self, ks):
        got = []
        for k in ks:
            if k not in self.present:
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

    def add(self, ks):
        """The caller computes these blocks and holds them.

        A block that is already here is used as it is. False if there is no room even after dropping unheld blocks.
        """
        new = [k for k in ks if k not in self.present]
        here = [k for k in ks if k in self.present]
        loose = [k for k in self.loose if k not in here]
        need = len(new) - (self.slots - len(self.present))
        if need > len(loose):
            return False
        for k in loose[: max(need, 0)]:
            del self.loose[k]
            self.present.discard(k)
        self.present.update(new)
        for k in ks:
            self.holds[k] += 1
            self.loose.pop(k, None)
        return True


class Cache:
    def __init__(self, pages, ks):
        self.pages = pages
        self.held = pages.hold(ks)
        self.num_committed_tokens = len(self.held) * TPB

    def close(self):
        self.pages.unhold(self.held)
        self.held = []


class Req:
    cache_salt = None


def run(seed=0, steps=3000, slots=400, lookahead=1):
    rng = random.Random(seed)
    pages = Pages(slots)
    rank = KeptBlocks(
        TPB, lookahead, pages.free_share, lambda kid, cache: cache.close(), low=0.10, high=0.25
    )
    users = {}
    refused = 0
    for step in range(steps):
        u = rng.randrange(30)
        st = users.setdefault(
            u, dict(base=[rng.randrange(1 << 20) for _ in range(TPB * 3)], tail={})
        )
        b = rng.choice([0, 0, 1, 2])
        tail = st["tail"].setdefault(b, [])
        tail.extend(rng.randrange(1 << 20) for _ in range(rng.randint(40, 300)))
        tokens = st["base"] + tail
        req = Req()
        ks = keys.chain(tokens, TPB, lookahead, keys.seed(None, lookahead))
        limit = rank.reuse_limit(req, tokens) // TPB
        assert all(k in pages.present for k in ks[:limit]), (
            "the rank claims a block it does not hold"
        )
        mine = Cache(pages, ks[:limit])  # the request pins what it matched
        m = len(mine.held)
        assert m == limit
        if not pages.add(ks[m:]):
            mine.close()
            refused += 1
            rank.poll()
            continue
        rank.on_commit(req, tokens, len(ks) * TPB)
        if rng.random() < 0.3:
            rank.poll()  # other requests run while this one is in flight
        # the real keeper matches the tokens in the rank's tree; here the same blocks are named by their keys
        rank.on_release(
            req, len(ks) * TPB, tokens, lambda kid, toks: Cache(pages, ks[: len(toks) // TPB])
        )
        mine.close()
        pages.unhold(ks[m:])
        rank.poll()
        if step % 50 == 0:
            want = Counter()
            for k in rank.keepers.values():
                want.update(k.keys)
            assert dict(want) == rank.mirror, "the key mirror and the keepers disagree"
            assert all(pages.holds[k] > 0 for k in rank.mirror), "a kept block is not held"
            assert pages.free_share() >= rank.low or not rank.keepers
    out = dict(rank.summary(), refused=refused)
    rank.close_all()
    assert not rank.mirror and not rank.keepers and not pages.holds
    return out


def test_need():
    """An admission that needs more free slots than the low mark keeps makes the rank let blocks go."""
    slots = 400
    pages = Pages(slots)
    rank = KeptBlocks(
        TPB,
        1,
        pages.free_share,
        lambda kid, cache: cache.close(),
        low=0.10,
        high=0.20,
        total_slots=lambda: slots,
    )
    rng = random.Random(0)
    while pages.free_share() > 0.15:
        tokens = [rng.randrange(1 << 20) for _ in range(TPB * 20 + 1)]
        req = Req()
        ks = keys.chain(tokens, TPB, 1, keys.seed(None, 1))
        assert pages.add(ks)
        rank.on_commit(req, tokens, len(ks) * TPB)
        rank.on_release(
            req, len(ks) * TPB, tokens, lambda kid, toks: Cache(pages, ks[: len(toks) // TPB])
        )
        pages.unhold(ks)
    rank.poll()
    assert 0.10 <= pages.free_share() <= 0.15, "above the low mark nothing is let go"
    rank.need(0.5 * slots, now=100.0)
    assert (
        rank._marks(100.0) == (0.5, 0.6)
        and rank._marks(110.0)[0] == 0.25
        and rank._marks(130.0) == (0.10, 0.20)
    )
    rank._need_at = __import__("time").monotonic()
    rank.poll()
    assert pages.free_share() >= 0.6, pages.free_share()
    return dict(free_share=round(pages.free_share(), 3), keepers=len(rank.keepers))


def test_need_a_few_slots_short():
    """A waiting admission that is one slot short still makes the rank let blocks go.

    The need fades with time, and between the report and the next poll it fades by more than one slot of a large GPU.
    """
    slots = 20000
    pages = Pages(slots)
    rank = KeptBlocks(
        TPB,
        1,
        pages.free_share,
        lambda kid, cache: cache.close(),
        low=0.10,
        high=0.20,
        total_slots=lambda: slots,
    )
    rng = random.Random(3)
    while pages.free_share() > 0.125:
        tokens = [rng.randrange(1 << 20) for _ in range(TPB * 20 + 1)]
        req = Req()
        ks = keys.chain(tokens, TPB, 1, keys.seed(None, 1))
        assert pages.add(ks)
        rank.on_commit(req, tokens, len(ks) * TPB)
        rank.on_release(
            req, len(ks) * TPB, tokens, lambda kid, toks: Cache(pages, ks[: len(toks) // TPB])
        )
        pages.unhold(ks)
    rank.poll(50.0)
    free = round(pages.free_share() * slots)
    assert free > 0.10 * slots, "above the low mark nothing is let go"
    hits = rank.counts["low_mark_hits"]
    for step in range(
        3
    ):  # the request reports its need at every pass, the poll follows 10 ms later
        rank.need(free + 1, now=100.0 + step)
        assert rank._marks(100.01 + step)[0] * slots < free, (
            "the faded need alone is below the free slots"
        )
        rank.poll(100.01 + step)
    assert rank.counts["low_mark_hits"] > hits and round(pages.free_share() * slots) >= free + 1, (
        pages.free_share()
    )
    return dict(free_before=free, free_after=round(pages.free_share() * slots))


def test_no_keeper_without_commit():
    """A request that only matched blocks on this GPU and committed none leaves no keeper when it gives up."""
    pages = Pages(200)
    rank = KeptBlocks(
        TPB,
        1,
        pages.free_share,
        lambda kid, cache: cache.close(),
        low=0.10,
        high=0.20,
        total_slots=lambda: 200,
    )
    rng = random.Random(1)
    tokens = [rng.randrange(1 << 20) for _ in range(TPB * 30 + 1)]
    ks = keys.chain(tokens, TPB, 1, keys.seed(None, 1))
    first = Req()
    assert pages.add(ks)
    rank.on_commit(first, tokens, len(ks) * TPB)
    assert (
        rank.on_release(
            first, len(ks) * TPB, tokens, lambda kid, toks: Cache(pages, ks[: len(toks) // TPB])
        )
        == ks
    )
    pages.unhold(ks)
    assert len(rank.keepers) == 1
    # the next request of the conversation matches the kept chain, cannot run, and gives its claim up
    waiting = Req()
    claim = Cache(pages, ks)
    made = []
    kept = rank.on_release(waiting, len(ks) * TPB, tokens, lambda kid, toks: made.append(kid))
    claim.close()
    assert kept == [] and not made and len(rank.keepers) == 1 and rank.counts["kept"] == 1
    rank.close_all()
    assert not pages.holds
    return dict(kept=rank.counts["kept"])


def test_generation_rank():
    """A generation rank keeps a request's own cache.

    With slots of its own, and lets an older copy of the same conversation go through the master.
    """
    asked, closed = [], []

    class Own:
        """A request cache as the generation rank sees it: it is closed or it is not."""

        def __init__(self, name):
            self.name = name

        def close(self):
            closed.append(self.name)

    rank = KeptBlocks(
        TPB,
        1,
        lambda: 0.5,
        lambda kid, cache: cache.close(),
        low=0.10,
        high=0.20,
        total_slots=lambda: 1000,
        request_leave=lambda end, kid, ask, ks, slots: asked.append(
            (end, kid, ask, list(ks), list(slots))
        ),
    )
    rank.managed = True
    rng = random.Random(2)
    tokens = [rng.randrange(1 << 20) for _ in range(TPB * 10 + 1)]
    ks = keys.chain(tokens, TPB, 1, keys.seed(None, 1))
    first = Req()
    rank.on_received(first, ks, list(range(100, 110)))
    kept, kid1 = rank.adopt(first, Own("first"))
    assert kept == ks and len(rank.keepers) == 1 and not asked
    # the next turn of the conversation lands here too, in other slots, with two more blocks
    more = tokens + [rng.randrange(1 << 20) for _ in range(TPB * 2)]
    ks2 = keys.chain(more, TPB, 1, keys.seed(None, 1))
    assert ks2[:10] == ks and len(ks2) == 12
    second = Req()
    rank.on_received(second, ks2, list(range(200, 212)))
    # the older copy is asked to leave at once, naming every block with its own slots
    assert (
        len(asked) == 1
        and asked[0][1] == kid1
        and asked[0][3] == ks
        and asked[0][4] == list(range(100, 110))
    )
    assert rank.push_slots(asked[0][0], kid1, asked[0][2]) == list(range(100, 110))
    kept2, kid2 = rank.adopt(second, Own("second"))
    assert kept2 == ks2 and len(rank.keepers) == 2
    assert rank.apply_let_go(asked[0][0], kid1, asked[0][2]) and closed == ["first"]
    assert list(rank.keepers) == [kid2] and all(rank.mirror[k] == 1 for k in ks2)
    rank.take_gone()
    rank.close_all()
    assert closed == ["first", "second"] and not rank.mirror
    return dict(kept=rank.counts["kept"], asked=rank.counts["asked"])


def test_room_and_parked_keepers():
    """What a rank lends, and how parked keepers are made, asked to leave and closed."""
    slots = 1000
    free = [1000]  # free slots of the GPU, set by the test
    asked, closed, made = [], [], []

    class Own:
        def __init__(self, name):
            self.name = name

        def close(self):
            closed.append(self.name)

    reserved = [0]  # free slots that admitted requests will still allocate, set by the test

    def alloc(kid, n):
        free[0] -= n
        made.append(kid)
        # the page manager hands out slots going down
        return Own(f"park{len(made)}"), list(range(5000 + n - 1, 4999, -1))

    def new(lend=True):
        return KeptBlocks(
            TPB,
            1,
            lambda: free[0] / slots,
            lambda kid, cache: cache.close(),
            low=0.10,
            high=0.20,
            total_slots=lambda: slots,
            lend=lend,
            spare_window=30.0,
            reserved=lambda: reserved[0],
            request_leave=lambda end, kid, ask, ks, sl: asked.append(
                (end, kid, ask, list(ks), list(sl))
            ),
        )

    # a rank whose role does not lend: no spare room, and a park order is refused
    plain = new(lend=False)
    plain.poll(0.0)
    assert (
        plain.room(40.0) == (1000, 1000, 0)
        and plain.park(1, ["a"], alloc, 40.0) is None
        and free[0] == 1000
    )

    rank = new()
    rank.managed = True
    first_id = rank.next_id
    # room counts as spare when it has been free for the whole window, above the high mark
    rank.poll(0.0)
    assert rank.room(0.0) == (1000, 1000, 0)
    rank.poll(29.0)
    assert rank.room(29.0) == (1000, 1000, 0)
    rank.poll(30.0)
    assert rank.room(30.0) == (1000, 1000, 800)
    # a dip of the free slots counts for a whole window
    free[0] = 700
    rank.poll(40.0)
    assert rank.room(40.0) == (1000, 700, 500)
    free[0] = 1000
    for t in (41.0, 55.0, 70.0):
        rank.poll(t)
        assert rank.room(t) == (1000, 1000, 500), t
    rank.poll(70.5)
    assert rank.room(70.5) == (1000, 1000, 800)
    # what admissions need is kept free too, and fades
    rank.need(300, now=71.0)
    assert rank.room(71.0)[2] == 600 and rank.room(200.0)[2] == 800
    # the report: at once when the room changed, else once a second
    assert rank.room_report(200.0) == (1000, 1000, 800, 0)
    assert rank.room_report(200.5) is None and rank.room_report(201.0) == (1000, 1000, 800, 0)

    # Slots that admitted requests have reserved still read as free, but they are the rank's own use: they are not
    # spare (for a whole window), and a park order that would take them is refused.
    reserved[0] = 450
    rank.poll(202.0)
    assert rank.room(202.0) == (1000, 1000, 350)
    assert (
        rank.park(6, [f"o{i}" for i in range(351)], alloc, 202.0) is None
        and free[0] == 1000
        and not made
    )
    assert rank.counts["park_refused"] == 1
    reserved[0] = 0
    rank.poll(231.0)
    assert rank.room(231.0)[2] == 350
    rank.poll(232.5)
    assert rank.room(232.5) == (1000, 1000, 800) and rank.room_report(232.5) == (1000, 1000, 800, 0)
    rank.counts["park_refused"] = 0

    # A park order: a keeper with slots of its own. What is lent is no longer spare, but still not the rank's use.
    # The keeper's slots go up, like the host slots of the order, whatever order the page manager gave them in.
    keys1 = [f"p{i}" for i in range(100)]
    kid1 = rank.park(7, keys1, alloc, 232.6)
    assert kid1 == first_id and free[0] == 900 and rank.lent == 100
    assert rank.parked_slots(kid1) == list(range(5000, 5100))
    rank.poll(232.8)
    assert rank.room(232.8) == (1000, 900, 700) and rank.room_report(232.8) == (1000, 900, 700, 100)
    assert not rank.mirror and not rank.by_last_key, "a parked key counts as one of the rank's own"
    # refused: more than the room above the high mark, or the allocation fails
    assert rank.park(8, [f"q{i}" for i in range(701)], alloc, 232.9) is None and free[0] == 900
    assert (
        rank.park(8, ["q"], lambda kid, n: None, 232.9) is None and rank.counts["park_refused"] == 2
    )
    # While the copy runs the keeper is neither asked to leave nor closed, whatever the pressure and the master say.
    free[0] = 50
    rank.poll(233.0)
    rank.apply_drop(kid1)
    assert not asked and not closed and rank.counts["low_mark_hits"] == 1
    assert rank.park_done(kid1, True)
    assert asked == [(keys1[-1], kid1, 1, keys1, list(range(5000, 5100)))]
    # the let-go closes it; nothing is reported as gone
    assert rank.apply_let_go(keys1[-1], kid1, 1) and closed == ["park1"]
    assert rank.lent == 0 and not rank.parked and not rank.take_gone() and rank.leaving_blocks == 0
    free[0] = 1000

    # Below the low mark the parked keepers are asked first, as many as it takes, then the rank's own chains.
    rng = random.Random(3)
    tokens = [rng.randrange(1 << 20) for _ in range(TPB * 10 + 1)]
    ks = keys.chain(tokens, TPB, 1, keys.seed(None, 1))
    req = Req()
    rank.on_received(req, ks, list(range(10)))
    _, own = rank.adopt(req, Own("own"))
    kid2 = rank.park(9, [f"r{i}" for i in range(100)], alloc, 300.0)
    kid3 = rank.park(10, [f"s{i}" for i in range(100)], alloc, 300.0)
    kid4 = rank.park(11, [f"t{i}" for i in range(100)], alloc, 300.0)
    assert rank.park_done(kid2, True) and rank.park_done(kid3, True) and rank.park_done(kid4, True)
    assert rank.lent == 300 and list(rank.keepers) == [own, kid2, kid3, kid4]
    del asked[:]
    free[0] = 60  # 140 short of the high mark: two parked keepers
    rank.poll(301.0)
    assert [a[1] for a in asked] == [kid2, kid3] and not rank.keepers[own].ask
    free[0] = 20  # 180 short, 200 on their way out: nothing more
    rank.poll(302.0)
    assert len(asked) == 2
    free[0] = 0  # now the third parked keeper is not enough: the rank's own chain is asked as well
    rank.leaving_blocks = 0
    rank.poll(303.0)
    assert [a[1] for a in asked] == [kid2, kid3, kid4, own]
    for end, kid, ask, _, _ in list(asked):
        assert rank.apply_let_go(end, kid, ask)
    assert closed == ["park1", "park2", "park3", "park4", "own"] and rank.lent == 0
    assert set(rank.take_gone()) == set(ks), "only the rank's own keys are reported as gone"

    # A copy that failed: the keeper is closed when the rank hears of it, without asking.
    free[0] = 1000
    del asked[:]
    kid5 = rank.park(12, ["u0", "u1"], alloc, 400.0)
    assert (
        not rank.park_done(kid5, False) and closed[-1] == "park5" and not asked and not rank.keepers
    )
    # The master tells the rank to drop a keeper whose copy has ended: the rank asks.
    kid6 = rank.park(13, ["v0", "v1"], alloc, 401.0)
    assert rank.park_done(kid6, True)
    rank.apply_drop(kid6)
    assert [a[1] for a in asked] == [kid6]
    # Without a master nobody can read a parked block: below the low mark it is closed at once.
    rank.managed = False
    free[0] = 50
    rank.poll(402.0)
    assert closed[-1] == "park6" and not rank.keepers and rank.lent == 0
    return dict(rank.counts)


def test_keep():
    total = Counter()
    for seed in range(6):
        total.update({k: v for k, v in run(seed).items() if isinstance(v, int)})
    assert (
        total["kept"] > 0
        and total["let_go"] > 0
        and total["superseded"] > 0
        and total["short"] == 0
    )
    return dict(total)


if __name__ == "__main__":
    print(test_keep())
    print(test_need())
    print(test_need_a_few_slots_short())
    print(test_no_keeper_without_commit())
    print(test_generation_rank())
    print(test_room_and_parked_keepers())
