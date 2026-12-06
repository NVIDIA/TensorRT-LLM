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
"""One pool, step by step.

Host memory keeps a margin, its oldest blocks are parked in spare GPU room, and a block is dropped only when no slot is
free anywhere.

The ranks are the stand-ins of `test_pool_moves` (real slots and contents, the real keeper rules), here without
random delays, so that each test can say what has to happen at which step:

- parking starts when host memory is below its low mark and a context rank has spare room, with the oldest blocks,
  and nothing is dropped while there is spare room;
- a request on another rank and a request on the parking rank itself take parked blocks and get the right bytes;
- a parking rank that needs the room drops its parked keepers first, and nothing is pushed for them;
- without spare room the oldest block at rest in the pool is dropped: a parked keeper that is older than every
  host block before any host block, else host blocks;
- a park order whose blocks were taken by requests meanwhile lands nothing, and its keeper is dropped.

`test_pool_moves` runs the same rules under random sequences with many ranks.
"""

import random
from collections import Counter

import numpy as np

from kv_pool import keys
from kv_pool.master.mirror import ON_GPU, ON_HOST, Mirror
from kv_pool.rank.keep import lends
from kv_pool.tests.test_pool_moves import TPB, Rank, World, check_end

BLOCKS = 10  # blocks of a user's prompt


class Steady(random.Random):
    """No delays: a report leaves at once and a copy takes no step, except a park copy, which takes `park_steps`."""

    park_steps = 0

    def randint(self, a, b):
        return a

    def choice(self, seq):
        return self.park_steps


def pool(gpus, host=60, host_free=(0.10, 0.25), window=5.0, room="ctx", park=(4, 16)):
    """A pool with one rank per entry of `gpus`: (role, GPU slots).

    Every context rank has `host` slots of host memory. The generation rank has none: a rank never pushes into its own
    host memory, and these tests count the free host slots that the one rank that pushes can use.
    """
    rng = Steady(0)
    master = Mirror(
        cap_blocks=64,
        lease_s=1e9,
        gpu_room=room != "none",
        host_free=host_free,
        park_min=park[0],
        park_max=park[1],
    )
    ranks = {}
    for rid, (role, slots) in enumerate(gpus):
        ranks[rid] = Rank(
            rid, f"n{rid}", slots, 1, rng, master, None, lend=lends(room, role), window=window
        )
        mine = host if role == "context" else 0
        ranks[rid].host = np.full(max(mine, 1), -1, np.int64)
        master.add_rank(rid, node=f"n{rid}", host_slots=mine)
    w = World(master, ranks, rng)
    w.chains = {}  # user -> keys of the prompt
    return w


def settle(w, steps=3):
    for _ in range(steps):
        w.tick()
        w.poll()


def prompt(user, blocks=BLOCKS):
    tokens = [user * 100003 + i for i in range(blocks * TPB + 1)]
    return tokens, keys.chain(tokens, TPB, 1, keys.seed(None, 1))


def turn(w, user, ctx, gen, blocks=BLOCKS):
    """One turn of `user`: the context rank takes or computes the prompt, the generation rank receives it and keeps it.

    Returns the state of the context request (where its blocks came from).
    """
    tokens, ks = prompt(user, blocks)
    w.chains[user] = ks
    st = w.start(w.ranks[ctx], tokens, ks)
    assert st is not None, "no room on the context rank"
    w.fill(st)
    settle(w, 1)
    g = w.start(w.ranks[gen], tokens, ks, source=w.ranks[ctx])
    assert g is not None, "no room on the generation rank"
    w.fill(g)
    w.finish(st)
    settle(w, 1)
    w.finish(g)
    settle(w, 2)
    return st


def known(w, user):
    """How many leading blocks of the user's prompt the pool still has."""
    return w.master.where(w.chains[user])[0]


def parked_of(w, user):
    """(rank, slot) of the user's blocks that are parked."""
    m = w.master
    ids = [m.key2id[k] for k in w.chains[user] if k in m.key2id]
    return [(int(m.home[i]), int(m.slot[i])) for i in ids if m.is_parked[i]]


def marks(w):
    total = sum(r.arena.nslots for r in w.master._arenas)
    return int(np.ceil(w.master.host_low * total)), int(np.ceil(w.master.host_high * total))


def fill_until_parked(w, ctx=1, gen=2, limit=60, more=0):
    """New users, one turn each, until blocks are parked; then `more` users. Returns how many users there are."""
    low, _ = marks(w)
    user = 0
    while not w.master.stats["parked"] or more > 0:
        assert user < limit, "nothing was parked"
        if w.master.stats["parked"]:
            more -= 1
        turn(w, user, ctx, gen)
        s = w.master.summary()
        # no park order as long as host memory is above its low mark
        assert s["park_orders"] == 0 or s["host_free"] < low or w.master.stats["parked"], s
        user += 1
    settle(w, 4)
    return user


def test_parking_starts():
    """Rank 0 is a context rank with spare room, rank 1 a small context rank that serves, rank 2 the generation rank.

    Host memory fills with what the generation rank pushes out; below the low mark the oldest blocks move to rank 0's
    GPU, and nothing is dropped.
    """
    w = pool([("context", 400), ("context", 60), ("generation", 120)])
    m = w.master
    low, high = marks(w)
    users = fill_until_parked(w, more=3)
    s = m.summary()
    assert s["parked_now"] > 0 and s["park_orders"] > 0 and s["host_free"] >= low, s
    # nothing was dropped: every block of every user is still in the pool
    assert s["host_evicted"] == 0 and s["dropped_no_room"] == 0 and s["forgotten"] == 0, s
    assert all(known(w, u) == BLOCKS for u in range(users))
    # the parked blocks are the oldest ones (the first users'), on the rank with the most spare room, and whole
    assert len(parked_of(w, 0)) == BLOCKS and all(r == 0 for r, _ in parked_of(w, 0))
    assert not parked_of(w, users - 1)
    newest_parked = max(u for u in range(users) if parked_of(w, u))
    assert all(len(parked_of(w, u)) == BLOCKS for u in range(newest_parked)), (
        "a younger block was parked first"
    )
    assert m.ranks[0].lent == w.ranks[0].keep.lent == s["lent"][0] and 2 not in s["lent"]
    count = dict()
    check_end(m, w.ranks, w.count)  # contents of every block, also the parked ones
    count.update(
        users=users,
        parked_now=s["parked_now"],
        park_orders=s["park_orders"],
        host_free=s["host_free"],
        host_low=low,
        host_high=high,
        lent=s["lent"][0],
    )
    return count


def test_requests_take_parked_blocks():
    """A request on another rank reads parked blocks from the parking rank's GPU.

    A request on the parking rank itself reads them from its own GPU. Both get the right bytes, and the blocks stop
    being parked.
    """
    w = pool([("context", 400), ("context", 60), ("generation", 120)])
    m = w.master
    users = fill_until_parked(w, more=3)
    assert len(parked_of(w, 0)) == BLOCKS and len(parked_of(w, 1)) == BLOCKS
    before = Counter(w.count)
    # user 0 comes back on rank 1: the blocks are on rank 0's GPU, in a parked keeper
    st = turn(w, 0, ctx=1, gen=2)
    assert st["n"] == BLOCKS and (st["src"] == 0).all() and (st["kind"] == ON_GPU).all()
    assert w.count["copied_gpu"] - before["copied_gpu"] == BLOCKS and not w.count.get(
        "copied_own_gpu"
    )
    assert not parked_of(w, 0) and known(w, 0) == BLOCKS
    # user 1 comes back on rank 0 itself: a copy inside the GPU
    st = turn(w, 1, ctx=0, gen=2)
    assert st["m"] == 0, "the rank's tree claimed a parked block"
    assert st["n"] == BLOCKS and (st["src"] == 0).all() and (st["kind"] == ON_GPU).all()
    assert w.count["copied_own_gpu"] == BLOCKS and w.count["computed"] == before["computed"]
    assert not parked_of(w, 1) and known(w, 1) == BLOCKS
    settle(w, 4)
    # their blocks are on the generation rank now; a parked keeper that holds nothing any more was dropped
    for u in (0, 1):
        ids = [m.key2id[k] for k in w.chains[u]]
        assert all(m.home[i] == 2 and m.kind[i] == ON_GPU for i in ids)
    assert m.stats["parked_taken"] == 2 * BLOCKS and m.stats["drop_orders"] >= 1
    assert w.ranks[0].keep.counts["park_closed"] >= 1 and m.stats["forgotten"] == 0
    check_end(m, w.ranks, w.count)
    return dict(
        users=users,
        parked_taken=m.stats["parked_taken"],
        copied_own_gpu=w.count["copied_own_gpu"],
        drop_orders=m.stats["drop_orders"],
        park_closed=w.ranks[0].keep.counts["park_closed"],
    )


def test_rank_drops_parked_first():
    """The parking rank needs its room.

    It asks to let its parked keepers go before its own kept chain, the master answers without a push, and the parked
    blocks are forgotten.
    """
    w = pool(
        [("context", 400), ("context", 60), ("generation", 120)],
        host_free=(0.10, 0.40),
        park=(4, 32),
    )
    m, r0 = w.master, w.ranks[0]
    # a chain of its own that rank 0 keeps: a request that ended there and was not handed over
    tokens, own = prompt(900)
    st = w.start(r0, tokens, own)
    w.fill(st)
    w.finish(st)
    settle(w, 2)
    own_kid = r0.keep.by_last_key[own[-1]]
    users = fill_until_parked(w, more=6)
    total = r0.pages.nslots
    lent = r0.keep.lent
    assert lent >= 0.15 * total + 1, f"too little is parked for this test ({lent})"
    parked = [k for u in range(users) for k in w.chains[u] if m.is_parked[m.key2id[k]]]
    host_before = [k for u in range(users) for k in w.chains[u] if m.kind[m.key2id[k]] == ON_HOST]
    pushes = m.stats["push_orders"]
    # A long prompt takes rank 0 below its low mark. Letting all parked keepers go, and nothing else, takes it
    # back to the high mark.
    free = int(r0.pages.free_share() * total)
    big = free + lent - int(0.25 * total)
    assert (free - big) / total < 0.10 and (free - big + lent) / total >= 0.25
    tokens, ks = prompt(901, big)
    st = w.start(r0, tokens, ks)
    assert st is not None
    w.fill(st)
    settle(w, 1)
    assert r0.keep.counts["low_mark_hits"] >= 1
    assert all(k.ask for k in r0.keep.parked.values()), "a parked keeper was not asked"
    assert not r0.keep.keepers[own_kid].ask, (
        "the rank's own chain was asked to leave before the parked keepers"
    )
    settle(w, 3)
    assert not r0.keep.parked and r0.keep.lent == 0 and m.ranks[0].lent == 0
    assert own_kid in r0.keep.keepers and m.where(own)[0] == BLOCKS
    assert m.stats["push_orders"] == pushes, "a push was ordered for a parked keeper"
    assert m.stats["parked_dropped"] == len(parked) and not any(k in m.key2id for k in parked)
    assert all(k in m.key2id for k in host_before), (
        "a host block was dropped although the rank only freed parked ones"
    )
    assert r0.pages.free_share() >= 0.25
    w.finish(st)
    settle(w, 3)
    check_end(m, w.ranks, w.count)
    return dict(
        users=users,
        parked_dropped=m.stats["parked_dropped"],
        push_orders=m.stats["push_orders"],
        park_closed=r0.keep.counts["park_closed"],
    )


def test_oldest_is_dropped_without_spare_room():
    """Rank 0 lends only little.

    When that is used up and host memory is below its low mark again, the oldest block at rest in the pool goes: a
    parked keeper, as long as it is older than every host block; host blocks when no parked keeper is older.
    """
    w = pool([("context", 80), ("context", 60), ("generation", 120)], host=90)
    m, r0, r1 = w.master, w.ranks[0], w.ranks[1]
    r1.keep.lend = False  # only rank 0 lends
    user = fill_until_parked(w)
    # more users, until the master tells rank 0 to drop a parked keeper
    while not m.stats["drop_orders"]:
        assert user < 80, "no parked keeper was dropped"
        assert m.stats["host_evicted"] == 0 and all(known(w, u) == BLOCKS for u in range(user)), (
            "dropped early"
        )
        turn(w, user, 1, 2)
        user += 1
    # the first thing dropped is a parked keeper with the oldest blocks of the pool; no host block went before it
    assert m.stats["host_evicted"] == 0 and m.stats["dropped_no_room"] == 0
    settle(w, 4)
    assert m.stats["parked_dropped"] > 0 and known(w, 0) < BLOCKS, (
        "the oldest blocks are still there"
    )
    lost = [u for u in range(user) if known(w, u) < BLOCKS]
    assert lost == list(range(len(lost))), f"blocks of users {lost} were dropped, not the oldest"
    # the room that came back was filled with the next oldest host blocks
    assert m.stats["park_orders"] > 1 and m.stats["host_evicted"] == 0

    # Rank 0 now uses what is left of its spare room itself (a request that stays), so it lends nothing more.
    settle(w, 4)
    spare = r0.keep.room(w.now)[2]
    tokens, ks = prompt(950, max(spare, 1))
    stay = w.start(r0, tokens, ks)
    w.fill(stay)
    settle(w, 4)
    drops, parked_dropped, evicted = (
        m.stats["drop_orders"],
        m.stats["parked_dropped"],
        m.stats["host_evicted"],
    )
    assert (
        m.ranks[0].pieces
        and evicted == 0
        and r0.keep.room(w.now)[2] == 0
        and not r0.keep.counts["low_mark_hits"]
    )

    def touch():
        """A block of every parked keeper is read (and not taken): the keeper is younger than host memory now."""
        for p in m.ranks[0].pieces.values():
            key = m.keys[int(p.ids[m.is_parked[p.ids]][0])]
            lease = m.acquire(1, [key], w.now)[0]
            assert lease
            m.read_done(lease)

    while m.stats["host_evicted"] == evicted:
        assert user < 160, "no host block was dropped"
        assert m.stats["drop_orders"] == drops, (
            "a parked keeper was dropped although host blocks are older"
        )
        touch()
        turn(w, user, 1, 2)
        user += 1
    assert m.stats["drop_orders"] == drops and m.stats["parked_dropped"] == parked_dropped
    w.finish(stay)
    settle(w, 4)
    check_end(m, w.ranks, w.count)
    return dict(
        users=user,
        drop_orders=m.stats["drop_orders"],
        parked_dropped=m.stats["parked_dropped"],
        host_evicted=m.stats["host_evicted"],
        park_orders=m.stats["park_orders"],
    )


def test_park_of_taken_blocks_lands_nothing():
    """While a park copy runs, requests take all its blocks.

    The copy then lands nothing: the blocks keep the home the requests gave them, the host slots are free, and the
    keeper is dropped.
    """
    w = pool([("context", 400), ("context", 60), ("generation", 120)])
    m, r0 = w.master, w.ranks[0]
    w.rng.park_steps = 60  # a park copy takes this many steps
    user = 0
    while not m.parks:
        assert user < 60, "no park order"
        turn(w, user, 1, 2)
        user += 1
    pid = next(iter(m.parks))
    order = m.parks[pid]
    kid = next(p[2] for p in r0.parks if p[1] == pid)
    ids = np.concatenate([part for _, _, part, _ in order["parts"]])
    named = [m.keys[i] for i in ids.tolist()]
    takers = sorted(u for u in range(user) if set(w.chains[u]) & set(named))
    assert takers and kid in r0.keep.parked and r0.keep.keepers[kid].busy
    for u in takers:
        st = turn(w, u, 1, 2)
        assert st["n"] == BLOCKS and (st["kind"][np.isin(st["rest"], named)] == ON_HOST).all()
    assert pid in m.parks, "the park copy ended too early for this test"
    stale, parked, drops = m.stats["park_stale"], m.stats["parked"], m.stats["drop_orders"]
    while pid in m.parks:
        settle(w, 1)
    settle(w, 4)
    # (a later order can name other blocks of the same users: those are outdated too)
    assert m.stats["park_stale"] - stale >= order["n"] and not m.is_parked[ids].any()
    assert (
        m.stats["drop_orders"] > drops
        and kid not in r0.keep.keepers
        and kid not in m.ranks[0].pieces
    )
    for u in takers:
        got = [m.key2id[k] for k in w.chains[u]]
        assert all(m.home[i] == 2 and m.kind[i] == ON_GPU for i in got), (
            "a taken block lost its request's home"
        )
    # the parks of later orders land as usual
    while m.parks:
        settle(w, 1)
    settle(w, 4)
    check_end(m, w.ranks, w.count)
    return dict(
        users=user,
        takers=len(takers),
        park_stale=m.stats["park_stale"] - stale,
        parked_by_other_orders=m.stats["parked"] - parked,
        drop_orders=m.stats["drop_orders"] - drops,
    )


def test_no_room_setting():
    """With no GPU lending room the master parks nothing and keeps no margin.

    Host memory fills up, and a block that leaves a GPU takes the slot of an older host block, as before.
    """
    w = pool([("context", 400), ("context", 60), ("generation", 120)], room="none")
    m = w.master
    for user in range(40):
        turn(w, user, 1, 2)
    settle(w, 4)
    s = m.summary()
    assert (
        s["park_orders"] == 0 and s["parked_now"] == 0 and s["drop_orders"] == 0 and not s["spare"]
    ), s
    assert s["host_free"] == 0 and s["host_evicted"] > 0, s
    check_end(m, w.ranks, w.count)
    return dict(
        host_free=s["host_free"], host_evicted=s["host_evicted"], park_orders=s["park_orders"]
    )


if __name__ == "__main__":
    print("parking starts:", test_parking_starts())
    print("requests take parked blocks:", test_requests_take_parked_blocks())
    print("a rank drops parked keepers first:", test_rank_drops_parked_first())
    print("the oldest is dropped without spare room:", test_oldest_is_dropped_without_spare_room())
    print("a park of taken blocks lands nothing:", test_park_of_taken_blocks_lands_nothing())
    print("no GPU lends room:", test_no_room_setting())
