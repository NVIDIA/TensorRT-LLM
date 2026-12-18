"""Local reclaim: a generation GPU's process frees pages on its own (local reclaim) and never waits for the directory.

The directory offers each gen GPU units its process may drop at any moment (`Directory.offer`): every secondary copy
there, then at-rest main tails, lowest value first. An offered copy is never a request's copy, is never a load's
source while secondary and moves only to its own node's host (its own process executes that); the process reports
what it dropped (`Directory.drop_local`, the lost-page path). A read of an offered main copy starts only once its
process confirmed it still holds the pages (`Lease.secure`, `Directory.secured`). The at-rest bytes of a gen GPU are
capped at (1 - low watermark) x capacity - gen_rest_reserve (`Directory._rest_cap`).
 Randomized interleavings (the worlds of test_invariants_switches, every policy switch) with offers, local drops of
random subsets of offered copies, answers to the directory's questions some steps later (so drops race with reads) and
the cap: after every step every invariant holds (Directory.check, which asserts an offered copy is never pinned), no
unreleased lease or pinned range lost a block, a started read (every offered copy it reads confirmed) never loses a
block, and lookups agree with the oracle. Deterministic cases: drop order, eligibility of main tails, the cut a local
drop makes, a hand-off onto offered copies, and the cap.
"""
import random

import pytest


from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import MiB, small_cfg, small_locs
from test_invariants_switches import SwitchWorld


class LocalReclaimWorld(SwitchWorld):
    """The policy-switch worlds plus each gen GPU's process: it takes offers, drops random subsets of offered copies at
    random moments, and answers the directory's questions about offered copies a new request reads (`secured`) some
    steps later -- so drops race with reads. A read whose copies were all confirmed is "started": from then on no block
    it reads may be dropped by anybody."""

    def __init__(self, seed):
        super().__init__(seed)
        r = self.r_local = random.Random(seed + 2500)  # (its own stream: the base worlds stay the same)
        pc = self.cfg.policy
        pc.gen_rest_reserve = r.choice([0.0, 8.0, 24.0]) * MiB
        pc.gen_offer = r.choice([4.0, 16.0, 64.0]) * MiB
        self.n = {"offered": 0, "dropped_main": 0, "dropped_secondary": 0, "cut_ranges": 0, "secured": 0,
                  "secure_failed": 0}
        self.started = {}  # ref -> the ranges its read covers once every offered copy it reads was confirmed

    def step(self):
        r, d = self.r_local, self.d
        x = r.random()
        if x < 0.08:
            units = d.offer(r.choice(self.gen), now=self.t)
            self.n["offered"] += len(units)
            for kind, cs in units:
                assert all(c.offered and not c.busy() for c in cs)
                assert kind == "main" or all(c.secondary for c in cs)
        elif x < 0.14:
            self._drop_some(r.choice(self.gen))
        self._answer()
        n_before = self.next_ref
        super().step()
        for ref in range(n_before, self.next_ref):
            if ref in self.reqs and not self.reqs[ref]["lease"].secure:
                self.started[ref] = list(self.reqs[ref]["lease"].ranges)

    def _drop_some(self, g):
        r, d = self.r_local, self.d
        st = d.ls[g]
        offered = [c for run in list(st.offer_runs) + list(st.secondary_runs) for c in run.ext
                   if c.loc is st and c.offered]
        if not offered:
            return
        pick = set(id(c) for c in r.sample(offered, k=r.randint(1, len(offered))))
        self.n["dropped_main"] += sum(1 for c in offered if id(c) in pick and c.main)
        self.n["dropped_secondary"] += sum(1 for c in offered if id(c) in pick and c.secondary)
        before = d.counters["location_parts_local"]
        orders = d.drop_offered(g, lambda c: id(c) in pick or [r.random() < 0.5 for _ in range(c.b - c.a)]
                                if id(c) in pick else False, now=self.t)
        assert d.counters["location_parts_local"] == before + 1
        for o in orders:
            assert hasattr(o, "loc") and not hasattr(o, "dst"), o  # (only drops: what dies with a cut chain)
        self.n["cut_ranges"] += sum(1 for o in orders if o.loc is not g)
        self.run_orders(orders)

    def _answer(self):
        """The processes answer the pending questions: ok = every page asked about is still an offered copy there."""
        d = self.d
        for ref, rr in list(self.reqs.items()):
            lease = rr["lease"]
            if not lease.secure or lease.released:
                continue
            for loc in list(lease.secure):
                # (the worlds have no slots: a unit is still there if every run asked about still has an offered main
                # copy there)
                st = d.ls[loc]
                ok = all(r_ in d.lru_runs and any(c.loc is st and c.offered and c.main for c in r_.ext)
                         for r_ in lease.secure[loc][1])
                d.secured(lease, loc, ok)
                self.n["secured" if ok else "secure_failed"] += 1
                if not ok:
                    rr["failed"] = True
            if not lease.secure and not rr.get("failed"):
                self.started[ref] = list(lease.ranges)

    def check(self):
        super().check()
        for ref, ranges in list(self.started.items()):
            rr = self.reqs.get(ref)
            if rr is None or rr["lease"].released:
                del self.started[ref]
                continue
            for run, a, b, st in ranges:
                self._covered(run, a, b, st)  # (a started read never loses a block)


def _cap_ok(d, st):
    cap = (1.0 - st.low) * st.fa_cap() - d.pc.gen_rest_reserve
    return st.held_rest() - st.outgoing <= cap + 1


@pytest.mark.parametrize("seed", range(150))
def test_random_interleavings_with_local_drops(seed):
    w = LocalReclaimWorld(25000 + seed)
    for _ in range(300):
        w.step()
        w.check()
        if w.d.pc.gen_rest_reserve > 0 and w.r_local.random() < 0.2:
            # (the directory's side of the cap is best effort, as its watermarks: a full host and no droppable unit
            # leave it exceeded; the process's local drops make it hard, tests/adapters/trtllm/test_trtllm_local_reclaim.py)
            g = w.r_local.choice(w.gen)
            w.run_orders(w.d.report_free(g, w.d.ls[g].total_cap() - w.d.ls[g].total_used(), now=w.t))
            w.check()
    w.quiesce()


def test_local_drop_states_actually_happen():
    n = {"offered": 0, "dropped_main": 0, "dropped_secondary": 0, "cut_ranges": 0}
    for seed in range(60):
        w = LocalReclaimWorld(26000 + seed)
        for _ in range(300):
            w.step()
        w.check()
        for k in n:
            n[k] += w.n[k]
    assert all(v > 0 for v in n.values()), n


# ----------------------------------------------------------------------------------------------- deterministic
def _world(**pol):
    cfg = small_cfg(rewind_tokens=0, gen_finish="stay")
    cfg.policy.reuse_min_samples = 1000  # (p_reuse = 1: value = recompute cost per byte)
    for k, v in pol.items():
        setattr(cfg.policy, k, v)
    locs = small_locs(ctx_mib=80, gen_mib=100, host_mib=200, nctx=1, ngen=1)
    d = Directory(cfg, locs)
    ctx = [l for l in locs if l.role == "ctx"][0]
    gen = [l for l in locs if l.role == "gen"][0]
    return d, ctx, gen


def _turn(d, ctx, gen, keys, ref, t, slots0=0):
    """One request: computed on the ctx, handed to the gen (slots slots0.. there), decoded, finished."""
    lease = d.acquire(d.lookup(keys, t), ctx, ref, t)
    d.release(lease)
    d.publish_fa(keys, 0, len(keys), ctx, req=ref, now=t)
    d.publish_snapshot(keys, len(keys), ctx, req=ref, now=t)
    d.transfer_main(ref, gen, t, slots=list(range(slots0, slots0 + len(keys))))
    d.finish(ref, t)


def test_offer_order_and_eligible_tails():
    """Main tails are offered lowest value first (little recompute per byte) until gen_offer bytes; a run offers only
    what lies beyond its last branch (dropping it cuts nothing else); a request reading an offered copy has its lease
    list it for confirmation (secure) and, once confirmed, the unit is an ordinary copy again."""
    d, ctx, gen = _world(gen_offer=9 * MiB)
    S = list(range(2000, 2004))  # 4 blocks from 0: the cheapest per byte
    C = list(range(3000, 3006))  # 6 blocks; D branches off it after block 2
    D = C[:3] + [3100, 3101]
    L = list(range(1000, 1040))  # 40 blocks: the dearest per byte
    _turn(d, ctx, gen, L, "L", 1.0, 0)
    _turn(d, ctx, gen, S, "S", 2.0, 100)
    _turn(d, ctx, gen, C, "C", 3.0, 200)
    _turn(d, ctx, gen, D, "D", 4.0, 300)
    d.check()
    units = d.offer(gen, now=5.0)
    d.check()
    got = [[int(s) for c in cs for s in c.slots] for _, cs in units]
    assert [k for k, _ in units] == ["main"] * 3
    # S whole, then D's own blocks [3, 5), then C beyond the branch point [3, 6); L not (9 MiB reached)
    assert got == [[100, 101, 102, 103], [303, 304], [203, 204, 205]], got
    assert d.offer(gen, now=7.0) == units, "an offer stays as it is while it covers gen_offer"
    lease = d.acquire(d.lookup(S + [9], 8.0), ctx, "S2", 8.0)
    assert lease.req.pins and set(lease.secure) == {gen} and sorted(lease.secure[gen][0]) == [100, 101, 102, 103]
    assert [k for k, _ in d.offer(gen, now=8.5)] == ["main", "main"], "a unit being read is not offered"
    d.secured(lease, gen, True)
    d.check()
    assert not any(c.offered for c in d.index[S[0]].ext), "confirmed: an ordinary copy again"
    lease2 = d.acquire(d.lookup(L + [9], 9.0), ctx, "L2", 9.0)
    assert not lease2.secure, "nothing offered on L's prefix"


def test_local_drop_cuts_the_chain_and_never_returns_the_slots():
    d, ctx, gen = _world(gen_offer=100 * MiB)
    a = list(range(1, 9))
    _turn(d, ctx, gen, a, "A", 1.0, 50)
    units = d.offer(gen, now=2.0)
    assert len(units) == 1
    slots = [int(s) for c in units[0][1] for s in c.slots]
    orders = d.drop_local(gen, slots[3:5], now=3.0)  # the process dropped two pages of the tail
    d.check()
    assert all(k not in d.index for k in a[3:]), "the chain is cut at the first dropped block"
    assert all(k in d.index for k in a[:3])
    # blocks 3..7 are gone from the directory; 5..7 were not dropped by the process: their drop order goes back to it
    assert d.counters["local_drop_bytes"] == 5 * MiB
    back = [o for o in orders if o.loc is gen]
    assert {int(s) for o in back for s in o.slots} == set(slots[5:])
    for run in d.lru_runs:
        for c in run.ext:
            assert c.slots is None or not set(int(s) for s in c.slots) & set(slots[3:]), "a dropped slot is referenced"


def test_handoff_onto_offered_copies_takes_the_requests_own_pages():
    """A new request decoding on the gen with the offered chain as its prefix: the offered copies there are dropped
    (the process may have freed them already) and the request's own pages become the copies."""
    d, ctx, gen = _world(gen_offer=100 * MiB)
    a = list(range(1, 9))
    _turn(d, ctx, gen, a, "A", 1.0, 50)
    d.offer(gen, now=2.0)
    lease = d.acquire(d.lookup(a + [9, 10], 3.0), ctx, "B", 3.0)
    assert lease.secure, "the read waits for the gen's confirmation"
    d.secured(lease, gen, False)  # the gen had dropped them: the read fails, the request computes everything
    d.release(lease)
    d.publish_fa(a + [9, 10], 0, 10, ctx, req="B", now=3.0)
    orders = d.transfer_main("B", gen, 4.0, slots=list(range(400, 410)))
    d.check()
    old = [o for o in orders if o.loc is gen and o.reason == "unoffered"]
    assert old and {int(s) for o in old for s in o.slots} == set(range(50, 58))
    run = d.index[a[0]]
    here = [int(s) for c in run.ext if c.loc is d.ls[gen] for s in c.slots]
    assert here == list(range(400, 400 + run.end - run.pos0))


def test_rest_cap_keeps_room_for_the_engine():
    """gen_rest_reserve: what the gen holds at rest stays below (1 - low) x capacity - reserve; finish demotes the
    excess at once (to the gen's own host)."""
    d, ctx, gen = _world(gen_rest_reserve=30 * MiB)
    st = d.ls[gen]
    for i in range(8):
        keys = list(range(100 * i + 1, 100 * i + 11))  # 10 blocks each
        _turn(d, ctx, gen, keys, f"R{i}", 1.0 + i, 1000 * i)
        d.check()
        assert _cap_ok(d, st), (i, st.held_rest(), st.outgoing)
    assert d.counters["rest_cap_over"] > 0
    cap = (1.0 - st.low) * st.fa_cap() - 30 * MiB
    assert st.held_rest() + 10 * MiB > cap, "only the excess went"


@pytest.mark.parametrize("here_older", [True, False])
def test_ctx_hold_offers_what_a_full_host_would_lose_more_for(here_older):
    """ctx_hold: a ctx GPU of the ctx pool offers every at-rest tail that no target has room for and that is worth less
    than what its full host would drop to take it -- here all three chains, 30 % of its FA capacity -- and a claim the offer covers makes the directory move nothing (the rank drops offered units on its
    own). Chains worth more than the host's are not offered: the claim demotes them and the host drops its oldest."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, Location

    cfg = small_cfg(rewind_tokens=0)
    cfg.policy.reclaim_order = "d3"
    cfg.policy.ctx_pool = True
    cfg.policy.ctx_hold = True
    gpu, host = Location(GPU, 0, 0, CTX, 100 * MiB), Location(HOST, 0, None, NONE, 72 * MiB)
    d = Directory(cfg, [gpu, Location(GPU, 1, 0, GEN, 300 * MiB), host, Location(HOST, 1, None, NONE, MiB)])
    t_here, t_host = (0.0, 50.0) if here_older else (50.0, 0.0)
    for i in range(5):  # the host: five chains of 10 blocks and their snapshots, 70 of its 72 MiB
        keys = list(range(1000 * i, 1000 * i + 10))
        d.publish_fa(keys, 0, 10, host, now=t_host + i)
        d.publish_snapshot(keys, 10, host, now=t_host + i)
    for i in range(3):  # the ctx GPU's pool: three such chains
        keys = list(range(100000 + 1000 * i, 100000 + 1000 * i + 10))
        d.publish_fa(keys, 0, 10, gpu, now=t_here + i)
        d.publish_snapshot(keys, 10, gpu, now=t_here + i)
    units = d.offer(gpu, now=60.0)
    st = d.ls[gpu]
    free = st.total_cap() - st.total_used()
    short = 70 * MiB - d.offered_bytes(gpu)  # (the service: a claim net of what the rank may drop on its own)
    out = d.report_free(gpu, free - max(0.0, short), now=61.0)
    if here_older:
        assert [k for k, _ in units] == ["main"] * 3 and d.offered_bytes(gpu) == 30 * MiB
        assert out == []
    else:
        assert units == [] and d.offered_bytes(gpu) == 0
        moves = [o for o in out if hasattr(o, "dst")]
        assert moves and all(m.src is gpu and m.dst is host for m in moves)
    d.check()


def _behind_superseded(nsup, here_older=True):
    """A ctx GPU of the ctx pool with three chains of 10 blocks; its full host holds four such chains and, first in
    its drop order, `nsup` superseded snapshots of 256 KiB (one long chain's, whose FA is on the gen GPU)."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, CoreConfig, LifeCycle, Location

    cfg = CoreConfig(tokens_per_block=64, lifecycles=(LifeCycle("fa", None, MiB), LifeCycle("swa", 64, MiB // 4)),
                     rewind_tokens=0)
    cfg.policy.reclaim_order = "d3"
    cfg.policy.ctx_pool = True
    cfg.policy.ctx_hold = True
    gpu, gen = Location(GPU, 0, 0, CTX, 100 * MiB), Location(GPU, 1, 0, GEN, 1000 * MiB)
    host = Location(HOST, 0, None, NONE, 48 * MiB + nsup * MiB // 4)
    d = Directory(cfg, [gpu, gen, host, Location(HOST, 1, None, NONE, MiB)])
    t_here, t_host = (0.0, 50.0) if here_older else (50.0, 0.0)
    for i in range(4):
        keys = list(range(1000 * i, 1000 * i + 10))
        d.publish_fa(keys, 0, 10, host, now=t_host + i)
        d.publish_snapshot(keys, 10, host, now=t_host + i)
    keys = list(range(50000, 50000 + nsup + 1))
    d.publish_fa(keys, 0, nsup + 1, gen, now=55.0)
    for q in range(1, nsup + 2):
        d.publish_snapshot(keys, q, host, now=55.0)
    for i in range(3):
        keys = list(range(100000 + 1000 * i, 100000 + 1000 * i + 10))
        d.publish_fa(keys, 0, 10, gpu, now=t_here + i)
        d.publish_snapshot(keys, 10, gpu, now=t_here + i)
    return d, gpu, host


@pytest.mark.parametrize("here_older", [True, False])
def test_ctx_hold_weighs_a_pool_unit_against_what_the_host_reaches_past_its_small_snapshots(here_older):
    """ctx_hold: what a full host loses to take a pool unit is the candidate its drops reach to free the unit's bytes.
    Its first candidates here are nineteen superseded snapshots (young, yet the first to go under d3), together less
    than one pool unit: the drops reach past them to the host's chains. The pool's chains are offered when older than
    those, and not when younger. (A comparison that stopped at the first victim_batch candidates met only snapshots,
    and never offered.)"""
    d, gpu, host = _behind_superseded(19, here_older)
    st = d.ls[gpu]
    assert d._choose_target(st, 10.25 * MiB, d._tail_unit(next(iter(st.runs)), 60.0)) is None, "the host is full"
    units = d.offer(gpu, now=60.0)
    if here_older:
        assert [k for k, _ in units] == ["main"] * 3 and d.offered_bytes(gpu) == 30 * MiB
    else:
        assert units == [] and d.offered_bytes(gpu) == 0
    d.check()


def test_what_a_target_would_lose_is_looked_for_in_a_bounded_number_of_candidates():
    """The candidates that reach a unit's bytes are looked for in widening scans of the target's lists, at most
    LOSS_SCAN candidates examined: beyond them a comparison is against the last one. Superseded snapshots stay first."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import LOSS_SCAN

    d, gpu, host = _behind_superseded(600)
    sh = d.ls[host]
    cands, cum = d._losses(sh, 60.0, 10.25 * MiB)  # (reached in the first scan: the host's chains)
    assert cum[-1] >= 10.25 * MiB and len(cands) <= 2 * d.pc.victim_scan
    need = 1000 * MiB  # (more than the host holds)
    cands, cum = d._losses(sh, 60.0, need)
    snaps = [u for u in cands if u.kind == "snap"]
    assert cum[-1] < need and cands[:len(snaps)] == snaps and all(u.snap.succ for u in snaps)
    assert len(snaps) == LOSS_SCAN // 2 - 4  # (the oldest LOSS_SCAN / 2 of its snapshot list, the four chains' first)


def test_a_held_pool_keeps_its_units_through_the_landings_claims():
    """The ctx pool's revolving door, on the directory: a full host makes room for every new chain by moving one into
    the ctx GPU, and every landing on that GPU claims 30 MiB. Without ctx_hold each claim takes the pool's units out
    again; with it they are offered, the claim counts net of them, and the rank drops only what the landing lacks:
    the pool holds several times as much, and nothing goes back to the host."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, Location

    means, back = {}, {}
    for hold in (False, True):
        cfg = small_cfg(rewind_tokens=0)
        cfg.policy.reclaim_order = "d3"
        cfg.policy.ctx_pool = True
        cfg.policy.ctx_hold = hold
        cfg.__post_init__()
        gpu, host = Location(GPU, 0, 0, CTX, 200 * MiB), Location(HOST, 0, None, NONE, 150 * MiB)
        d = Directory(cfg, [gpu, Location(GPU, 1, 0, GEN, 300 * MiB), host, Location(HOST, 1, None, NONE, MiB)])
        st, sh = d.ls[gpu], d.ls[host]
        pool, back[hold] = [], 0
        for k in range(30):
            t = float(k)
            keys = list(range(10**6 + 1000 * k, 10**6 + 1000 * k + 10))
            d.publish_fa(keys, 0, 10, host, now=t)  # (a spill onto the full host)
            for o in d.report_free(host, sh.total_cap() - sh.total_used(), now=t):
                if hasattr(o, "dst"):
                    d.complete(o, t)  # (into the ctx GPU: the pool)
            d.offer(gpu, now=t)
            free = st.total_cap() - st.total_used() - 120 * MiB  # (the engine's own pages)
            short = 30 * MiB + min(free, 0.0)  # (a landing of 30 MiB claims)
            if hold:
                short = max(0.0, short - d.offered_bytes(gpu))
                if free < 30 * MiB:  # (the rank's pool thread: offered units go for what the landing lacks)
                    d.drop_offered(gpu, lambda c: True, now=t)
            for o in d.report_free(gpu, free - short, now=t + 0.5):
                if hasattr(o, "dst"):
                    back[hold] += o.src is gpu
                    d.complete(o, t + 0.5)
            pool.append(st.main_bytes)
            d.check()
        means[hold] = sum(pool) / len(pool)
    assert back[True] == 0
    assert means[True] >= 2 * means[False] > 0, means


def test_ctx_pool_cap_bounds_what_a_ctx_gpu_holds_for_the_pool():
    """ctx_pool_cap (a residency cap): a ctx GPU of the ctx pool takes no unit from another tier beyond what it may hold
    at rest, and one over it (its own at-rest units) makes room down to it. Off (0): the room check is the
    watermarks' and the ctx pool reserve's alone."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.config import CTX, GEN, GPU, HOST, NONE, Location

    for cap in (0.0, 25 * MiB):
        cfg = small_cfg(rewind_tokens=0)
        cfg.policy.ctx_pool = True
        cfg.policy.ctx_pool_cap = cap
        gpu, host = Location(GPU, 0, 0, CTX, 200 * MiB), Location(HOST, 0, None, NONE, 400 * MiB)
        d = Directory(cfg, [gpu, Location(GPU, 1, 0, GEN, 300 * MiB), host, Location(HOST, 1, None, NONE, MiB)])
        st, hs = d.ls[gpu], d.ls[host]
        assert st.pool_cap == cap
        for i in range(2):  # 20 MiB of at-rest FA on the ctx GPU
            keys = list(range(1000 * i, 1000 * i + 10))
            d.publish_fa(keys, 0, 10, gpu, now=float(i))
        # a 10 MiB unit from the host: within the watermarks either way, beyond the 25 MiB cap
        assert d._room(st, hs, 10 * MiB) == (cap == 0)
        assert d._room(st, hs, 5 * MiB)
        for i in range(2, 4):  # 40 MiB at rest: over the cap
            keys = list(range(1000 * i, 1000 * i + 10))
            d.publish_fa(keys, 0, 10, gpu, now=float(i))
        out = d.report_free(gpu, st.total_cap() - st.total_used(), now=10.0)
        moved = sum(o.nbytes for o in out if hasattr(o, "dst"))
        if cap:
            assert st.held_rest() - st.outgoing <= cap and moved >= 15 * MiB and d.counters["rest_cap_over"] == 1
        else:
            assert out == [] and d.counters["rest_cap_over"] == 0
        d.check()
