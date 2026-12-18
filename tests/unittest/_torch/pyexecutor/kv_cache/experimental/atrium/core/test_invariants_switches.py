"""Randomized interleavings with the policy switches on (any combination): secondary copies (and speculative
secondary snapshots), ctx / gen VRAM in the pool (ctx_pool, gen_finish="stay", NIC reads of gen HBM), the d3 reclaim
order, the age ladder, and fork snapshots on first resume. After every step everything `test_invariants` checks,
plus (Directory.check): secondary copies are idle, never main copies, counted apart from capacity and never beyond it;
secondary bookkeeping per run / location; secondary snapshots unlinked and uncounted. The lookup oracle honours each
snapshot's own rewind tail and sees secondary snapshots. At quiescence every block has one main copy and otherwise only
secondary copies.
"""
import random

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.core.directory import Directory
from conftest import small_cfg, small_locs
from test_invariants import World
import priors  # (tests/priors.py)


class SwitchWorld(World):
    def __init__(self, seed):
        self.rnd = random.Random(seed)
        rnd = self.rnd
        self.cfg = small_cfg(rewind_tokens=rnd.choice([0, 128, 256]), policy=rnd.choice(["value", "value", "lru"]),
                             gen_finish=rnd.choice(["spill", "stay"]))
        pc = self.cfg.policy
        for k, v in priors.of("ladder", "fork_snapshots").items():  # (the workload's: those drawn below win)
            setattr(pc, k, v)
        pc.reuse_min_samples = 5
        rnd.choice((0, 1, 2))  # (was handoff_main gen / gen / keep: the draw keeps the worlds)
        pc.copies = rnd.random() < 0.7
        pc.ctx_pool = rnd.random() < 0.5
        rnd.choice((0, 1))  # (was the green line, watermark or forecast: the draw keeps the worlds)
        pc.reclaim_order = rnd.choice(["value", "d3"])
        pc.ladder = rnd.random() < 0.5
        rnd.random()  # (was ladder_learn, deleted: the draw keeps the worlds)
        pc.hot_window_s = rnd.choice([0.5, 3.0])
        pc.max_idle_s = rnd.choice([5.0, 20.0])
        pc.idle_margin_s = 2.0
        pc.cap_lead_s = 3.0
        rnd.random()  # (were the adaptive rewind tails and their limit: the draws keep the worlds)
        rnd.choice([256, 512])
        pc.fork_snapshots = rnd.random() < 0.6
        pc.fork_min_blocks = rnd.choice([1, 2])
        self.cfg.paths.gen_read_via_nic = rnd.random() < 0.5
        self.spec = pc.copies and rnd.random() < 0.6
        # (switches added later draw from their own streams: older worlds unchanged; stream seed + 7919 was the
        # deleted reuse_model "hazard")
        r3 = random.Random(seed + 104729)  # (reuse predictor and random victim sample)
        if r3.random() < 0.4:
            pc.reuse_model = "predict"
            pc.predict_min_resolved = 5
            pc.predict_census_s = r3.choice([0.5, 2.0])
            pc.predict_census_k = 8
            pc.predict_label_s = r3.choice([5.0, 20.0])
            r3.choice([0, 1, 2])  # (was predict_mode, deleted: the draw keeps the worlds)
        if r3.random() < 0.3:
            pc.victim_sample = r3.choice([4, 16])
        r4 = random.Random(seed + 15485863)  # (the core switches made for another engine: config.ENGINE_SWITCHES)
        pc.gen_reads_rest_only = r4.random() < 0.3
        pc.load_moving_source = r4.random() < 0.3
        pc.move_leased = r4.random() < 0.3
        hint, x = r4.random() < 0.5, r4.choice([1.0, 3.0])
        if hint and pc.kind == "lru":  # (X, start: the start of the hold before the world's idle cap)
            pc.evict_hint = (x, 0.6 * pc.max_idle_s)
        pc.evict_global = r4.random() < 0.3
        pc.flip_at_finish, pc.flip_anywhere, pc.flip_leased = (r4.random() < 0.4 for _ in range(3))
        pc.lost_main_handover = r4.random() < 0.4
        pc.ctx_private_copies, pc.ctx_resident = r4.random() < 0.3, r4.random() < 0.5
        if pc.ctx_private_copies:
            pc.copies_at = ("gen", "host")  # (a ctx's secondary copies are its engine's alone)
        else:
            pc.ctx_resident = False
        self.cfg.__post_init__()
        self.locs = small_locs(ctx_mib=rnd.choice([40, 80]), gen_mib=rnd.choice([60, 120]),
                               host_mib=rnd.choice([40, 80]), nctx=2, ngen=2)
        if r4.random() < 0.3:  # (ctx GPUs whose occupancy is their engine's report: Location.uncounted)
            for l in self.locs:
                l.uncounted = l.role == "ctx"
        self.d = Directory(self.cfg, self.locs)
        self.ctx = [l for l in self.locs if l.role == "ctx"]
        self.gen = [l for l in self.locs if l.role == "gen"]
        self.chains = []
        self.next_key = 1
        self.reqs = {}
        self.next_ref = 0
        self.pending = []
        self.t = 0.0

    def step(self):
        rnd, d = self.rnd, self.d
        x = rnd.random()
        if x < 0.06:
            rnd.choice(self.ctx + self.gen)  # (was a forecast demand: the draws keep the worlds)
            rnd.uniform(0, 0.4)
            self.t += rnd.random()
            return
        if x < 0.30 and self.reqs:
            ref = rnd.choice(list(self.reqs))
            r = self.reqs[ref]
            if r["stage"] == 1:
                # prefill end with the plan's snapshot hints: fork points, the lineage's rewind tail, speculative
                # secondary copies
                self.t += rnd.random()
                keys, plan = r["keys"], r["plan"]
                q, n = plan.resume_blocks, len(keys)
                self.run_orders(d.publish_fa(keys, q, n, r["loc"], req=ref, now=self.t))
                for m in plan.snap_at:
                    self.run_orders(d.publish_snapshot(keys, m, r["loc"], req=ref, now=self.t, rb=plan.snap_rb,
                                                       kind="fork"))
                if self.spec and n - q > 1:
                    for b in sorted(rnd.sample(range(q + 1, n), k=min(2, n - q - 1))):
                        self.run_orders(d.publish_snapshot(keys, b, r["loc"], req=ref, now=self.t, rb=plan.snap_rb,
                                                           secondary=True))
                self.run_orders(d.publish_snapshot(keys, n, r["loc"], req=ref, now=self.t, rb=plan.snap_rb))
                r["stage"] = 2
                return
        n_before = self.next_ref
        super().step()
        if self.next_ref > n_before:
            r = self.reqs[n_before]
            self.run_orders(r["lease"].drops)

    def oracle(self, keys):
        d = self.d
        m = 0
        while m < len(keys) and keys[m] in d.index:
            m += 1
        best = 0
        for run in d.lru_runs:
            for sn in run.snaps.values():
                chain = self._chain(sn.run, sn.q)
                for qq in range(min(m, sn.q), max(sn.q - sn.rb, 1) - 1, -1):
                    if qq <= best:
                        break
                    if chain[:qq] == keys[:qq]:
                        best = qq
                        break
        return best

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
                assert (c.main and not c.busy()) or c.secondary, ("copy at rest besides main / secondaries", run, c)
        for sn in d.lru_snaps:
            assert not sn.busy()


@pytest.mark.parametrize("seed", range(150))
def test_random_interleavings_with_switches(seed):
    w = SwitchWorld(seed)
    for _ in range(400):
        w.step()
        w.check()
    w.quiesce()


def test_switch_states_actually_happen():
    """Across worlds: secondary copies made, read, reclaimed and flipped; fork and secondary snapshots made and used."""
    c = {}
    for seed in range(60):
        w = SwitchWorld(5000 + seed)
        for _ in range(300):
            w.step()
        w.quiesce()
        for k, v in w.d.counters.items():
            c[k] = c.get(k, 0) + v
    for k in ("secondary_made_bytes", "drop_reclaim_bytes", "flip_bytes", "fork_snaps", "spec_snaps",
              "handoff_skip_bytes", "lookup_cut_gen_running"):
        assert c.get(k, 0) > 0, (k, c)
    assert c.get("load_local_bytes", 0) + c.get("load_from_secondary_bytes", 0) > 0, c
