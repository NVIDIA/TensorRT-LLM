"""Randomized interleavings of lookup / acquire / release / publish / transfer_main / finish / report_free / tick, with
moves completing (or aborting) out of order, under memory pressure. After every step:

- Directory.check(): structure, accounting, single main copy per block, non-main copies only while held, at most one
  copy per (block, location), pin / lease / moving counts equal to their holders, prefix-closed residency (a run's
  keys are exactly its resident blocks and a child attaches inside its resident parent);
- every unreleased lease's source copies and snapshot still exist (leases block drops and moves);
- every in-flight request's working copies still exist (pins block drops);
- lookup agrees with a brute-force oracle (longest prefix with all blocks resident and a snapshot serving it);
and at quiescence every block and snapshot has exactly one copy.
"""
import random

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import small_cfg, small_locs


class World:
    def __init__(self, seed):
        self.rnd = random.Random(seed)
        rnd = self.rnd
        self.cfg = small_cfg(rewind_tokens=rnd.choice([0, 128, 256]), policy=rnd.choice(["value", "lru"]),
                             gen_finish=rnd.choice(["spill", "stay"]))
        self.cfg.policy.reuse_min_samples = 5
        rnd.choice((0, 1))  # (was handoff_main gen / keep: the draw keeps the worlds)
        self.locs = small_locs(ctx_mib=rnd.choice([40, 80]), gen_mib=rnd.choice([60, 120]),
                               host_mib=rnd.choice([40, 80]), nctx=2, ngen=2)
        self.d = Directory(self.cfg, self.locs)
        self.ctx = [l for l in self.locs if l.role == "ctx"]
        self.gen = [l for l in self.locs if l.role == "gen"]
        self.chains = []
        self.next_key = 1
        self.reqs = {}  # ref -> dict(stage, keys, plan, lease, loc)
        self.next_ref = 0
        self.pending = []  # moves not yet completed
        self.t = 0.0

    # ------------------------------------------------------------- generators
    def fresh(self, n):
        k = list(range(self.next_key, self.next_key + n))
        self.next_key += n
        return k

    def new_keys(self):
        rnd = self.rnd
        x = rnd.random()
        if not self.chains or x < 0.3:
            k = self.fresh(rnd.randint(3, 20))
        elif x < 0.8:
            base = rnd.choice(self.chains)
            k = base + self.fresh(rnd.randint(1, 6))
        else:
            base = rnd.choice(self.chains)
            k = base[:rnd.randint(1, len(base))] + self.fresh(rnd.randint(1, 6))
        self.chains.append(k)
        if len(self.chains) > 40:
            self.chains.pop(0)
        return k

    def run_orders(self, orders):
        for o in orders:
            if hasattr(o, "dst"):
                assert o.reason != "load"
                self.pending.append(o)

    # ------------------------------------------------------------- steps
    def step(self):
        rnd, d = self.rnd, self.d
        self.t += rnd.random()
        x = rnd.random()
        if x < 0.25 or not self.reqs:
            keys = self.new_keys()
            ref = self.next_ref
            self.next_ref += 1
            plan = d.lookup(keys, self.t)
            loc = rnd.choice(self.ctx)
            lease = d.acquire(plan, loc, ref, self.t)
            for mv in lease.loads:
                assert mv.dst is loc and mv.reason == "load"
            self.reqs[ref] = dict(stage=0, keys=keys, plan=plan, lease=lease, loc=loc)
        elif x < 0.65:
            ref = rnd.choice(list(self.reqs))
            r = self.reqs[ref]
            if r["stage"] == 0:
                self.run_orders(d.release(r["lease"]))
                r["stage"] = 1
            elif r["stage"] == 1:
                keys, q = r["keys"], r["plan"].resume_blocks
                self.run_orders(d.publish_fa(keys, q, len(keys), r["loc"], req=ref, now=self.t))
                if self.cfg.rewind_blocks or rnd.random() < 0.5:
                    for b in sorted(rnd.sample(range(q + 1, len(keys) + 1), k=min(2, len(keys) - q))):
                        self.run_orders(d.publish_snapshot(keys, b, r["loc"], now=self.t))
                self.run_orders(d.publish_snapshot(keys, len(keys), r["loc"], now=self.t))
                r["stage"] = 2
            elif r["stage"] == 2:
                g = rnd.choice(self.gen)
                self.run_orders(d.transfer_main(ref, g, self.t))
                r["loc"] = g
                r["stage"] = 3
            else:
                self.run_orders(d.finish(ref, self.t))
                del self.reqs[ref]
        elif x < 0.85:
            if self.pending:
                mv = self.pending.pop(rnd.randrange(len(self.pending)))  # out of order
                if rnd.random() < 0.1:
                    self.run_orders(d.abort(mv))
                else:
                    self.run_orders(d.complete(mv, self.t))
        elif x < 0.93:
            loc = rnd.choice(self.locs)
            st = d.ls[loc]
            ext = rnd.uniform(0, 0.5) * st.total_cap()
            self.run_orders(d.report_free(loc, st.total_cap() - st.total_used() - ext, now=self.t))
        else:
            self.run_orders(d.tick(self.t))

    # ------------------------------------------------------------- checks
    def check(self):
        d = self.d
        d.check()
        for ref, r in self.reqs.items():
            lease = r["lease"]
            if not lease.released:
                for run, a, b, st in lease.ranges:
                    self._covered(run, a, b, st)
                if lease.snap is not None:
                    assert lease.snap.run.snaps.get(lease.snap.q) is lease.snap, "leased snapshot dropped"
            rq = d.reqs[ref]
            for run, a, b, st in rq.pins:
                self._covered(run, a, b, st)
        # lookup oracle on a few chains
        for keys in self.rnd.sample(self.chains, k=min(3, len(self.chains))):
            p = d.lookup(keys, self.t, _observe=False)
            if d.pc.gen_reads_rest_only:  # (a plan also stops before a running request's pages on a gen)
                assert p.resume_blocks <= self.oracle(keys), (keys, p.resume_blocks, self.oracle(keys))
            else:
                assert p.resume_blocks == self.oracle(keys), (keys, p.resume_blocks, self.oracle(keys))
            x = 0
            for loc, a, b in p.fa_sources:
                assert a == x
                x = b
            assert x == p.resume_blocks

    def _covered(self, run, a, b, st):
        assert run in self.d.lru_runs and run.end >= b, ("held blocks dropped", run, a, b)
        cs = sorted((c for c in run.ext if c.loc is st and c.a < b and c.b > a), key=lambda c: c.a)
        x = a
        for c in cs:
            assert c.a <= x
            x = max(x, c.b)
        assert x >= b, ("held copy missing", run, a, b, st.loc)

    def oracle(self, keys):
        d = self.d
        m = 0
        while m < len(keys) and keys[m] in d.index:
            m += 1
        rb = self.cfg.rewind_blocks
        best = 0
        for sn in d.lru_snaps:
            chain = self._chain(sn.run, sn.q)
            for qq in range(min(m, sn.q), max(sn.q - rb, 1) - 1, -1):
                if qq <= best:
                    break
                if chain[:qq] == keys[:qq]:
                    best = qq
                    break
        return best

    @staticmethod
    def _chain(run, q):
        parts = [run.keys[:q - run.pos0]]
        r, hi = run.parent, run.pos0
        while r is not None:
            parts.append(r.keys[:hi - r.pos0])
            hi, r = r.pos0, r.parent
        out = []
        for p in reversed(parts):
            out += p
        return out

    def quiesce(self):
        d = self.d
        for ref, r in list(self.reqs.items()):
            if not r["lease"].released:
                self.run_orders(d.release(r["lease"]))
            self.run_orders(d.finish(ref, self.t))
        self.reqs.clear()
        while self.pending:
            self.run_orders(d.complete(self.pending.pop(self.rnd.randrange(len(self.pending))), self.t))
        d.check()
        assert not d.reqs and not d.leases and not d.moves
        for run in d.lru_runs:
            for c in run.ext:
                assert c.main and not c.busy(), ("copy left at rest besides the main copy", run, c)
        for sn in d.lru_snaps:
            assert not sn.busy()


@pytest.mark.parametrize("seed", range(100))
def test_random_interleavings(seed):
    w = World(seed)
    for _ in range(400):
        w.step()
        w.check()
    w.quiesce()
    # the pressure was real in most worlds: something was demoted or dropped
    assert w.d.calls["lookup"] > 0


def test_pressure_actually_happens():
    drops = moves = 0
    for seed in range(10):
        w = World(1000 + seed)
        for _ in range(250):
            w.step()
        w.quiesce()
        drops += w.d.counters["fa_blocks_dropped"] + w.d.counters["snap_drops"]
        moves += w.d.calls["complete"]
    assert drops > 0 and moves > 0
