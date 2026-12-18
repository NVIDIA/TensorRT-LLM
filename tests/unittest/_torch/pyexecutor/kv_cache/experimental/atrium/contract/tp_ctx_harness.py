"""Attention-TP context instances (TEP4 / TEP8 context servers) through the real rank agents and
directory service over the fakes: ``instances`` context instances of ``members`` member ranks each (one host each, a
TEP4 on one tray), the generation servers out of the pool (``--gen none``).

The engine's per-iteration calls on the members (activation, the scheduler's gate, the chunks and their commits, the
prefill end, take_over, the lockstep channel) each run inside ``Instance.step()``: the lockstep points. ``check()``
verifies the directory against the memories (each member's head slices on the instances' GPUs and in their host
domains) and the lockstep invariant of every instance (the members' free counts, operation logs and slot tables agree,
nothing changed a member's pages outside a lockstep point, and the agreement check of lockdigest.py, which runs in
every scenario, never found the members' decisions apart). A follower sends its digests at every pool-thread pass
here (``send_s`` 0: no clock read decides when)."""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(TESTS))
sys.path.insert(0, TESTS)

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm import caps as C  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rank import AtriumRank, RankConfig  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.client import LoopbackHub  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.instance import Gang  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService  # noqa: E402
from fake_kvcm import FA, TPB, WIN, FakeBackend, World  # noqa: E402
from fake_kvcm_tp import Instance, fragment  # noqa: E402
from test_trtllm_flow import REWIND  # noqa: E402


def window_sets(r) -> set:
    """The window slots rank ``r`` keeps borrowed for a known owner: its snapshots at rest (their whole sets), its
    snapshot reserve, the sets waiting for their release, and the snapshot and fork sets of its requests in flight."""
    out = {int(s) for rec in list(r._win_tags.values()) for s in rec[1]}
    out |= {int(s) for _, full in list(r._snap_reserve) for s in full}
    out |= {int(s) for rec in list(r._snap_release) for s in rec[1]}
    for st in {id(x): x for x in [*r._ctx.values(), *r._ctx_by_ref.values()]}.values():
        if st.snap_set is not None:
            out |= {int(s) for s in st.snap_set[1]}
        for fk in st.forks or ():
            out |= {int(s) for s in fk[2][1]}
        if st.snap is not None:
            out |= {int(s) for s in st.snap[1]}
        for _, rec in st.fork_recs or ():
            out |= {int(s) for s in rec[1]}
    return out


class TepCtxDeployment:
    """``instances`` context instances of ``members`` ranks each, no generation server in the pool."""

    def __init__(self, instances=2, members=4, gpu_slots=None, arena_slots=None, deterministic=True, seed=0,
                 max_lag=1, sets=None, watermarks=None, delay=1, backend=None, owner_boot=None):
        """``backend``: the members' backend class (``backend(kvcm)`` gives the one of that member's process), the
        fake one by default. ``owner_boot``: the members' TRTLLM_ATRIUM_OWNER_BOOT (None: the environment's)."""
        gpu_slots = gpu_slots or {FA: 400, WIN: 200}
        # ATRIUM_TP_CTX_FLOW_SETS=a,b: these core switches on in every scenario (the switches-on replay row's)
        on = [x for x in os.environ.get("ATRIUM_TP_CTX_FLOW_SETS", "").split(",") if x]
        sets = {**{x: True for x in on}, **(sets or {})} if on else sets
        arena_slots = arena_slots or {FA: 400, WIN: 120}
        self.world = World()
        self.members_n = members
        self.svc = AtriumService(instances * members, rewind_tokens=REWIND, sets=sets, watermarks=watermarks)
        self.svc.excluded_wait_s = 0.0
        self.hub = LoopbackHub(self.svc)
        self.insts, self.groups, self.ranks = [], [], {}
        for i in range(instances):
            inst = Instance(self.world, f"ctx{i}", gpu_slots, members=members, deterministic=deterministic,
                            seed=seed + 17 * i, max_lag=max_lag)
            group = []
            for m, k in enumerate(inst.members):
                be = (backend(k) if backend is not None else FakeBackend)(k, REWIND, arena_slots, delay=delay)
                r = AtriumRank(be, self.hub.channel(k.name),
                               RankConfig("ctx", k.name, f"cnode{i}", m, release_slice=3, log_s=1e9,
                                          free_report_s=1.0, caps=C.CLASSES["C5" if members == 4 else "C6"],
                                          instance={"name": f"ctx-cnode{i}", "member": m, "members": members}))
                if owner_boot is not None:
                    r.owner_boot = bool(owner_boot)
                r.snap_reserve_target = 2
                r.land_poll_s = 0.0
                r.chunk_tokens = 3 * TPB
                r.ctx_claim_reserve_tokens = 2 * r.chunk_tokens
                r.ctx_starve_s = 0.0
                self.ranks[k.name] = r
                group.append(r)
            self.insts.append(inst)
            self.groups.append(group)
        for i, inst in enumerate(self.insts):
            with inst.step():  # (start-up: every member registers alike)
                for r in self.groups[i]:
                    r.hello()
        self.pump()
        assert all(r.ready and r.tpctx is not None and r.tpctx.active for r in self.ranks.values())
        for r in self.ranks.values():
            r.lockstep.dg.send_s = 0.0
        self.tokens_of_key = {}
        self.rid = 0
        self.verified_pages = 0
        self.cuts = False  # (a scenario that sets a point budget its points reach)

    # ------------------------------------------------------------------ the engine's loop
    def lockstep_point(self, i=None):
        """The lockstep channel of instance i (every instance when None): rank 0's payload, applied on every member
        at the same point."""
        for j in (range(len(self.insts)) if i is None else (i,)):
            with self.insts[j].step():
                payload = self.groups[j][0].exec_lockstep_payload()
                for r in self.groups[j]:
                    r.exec_lockstep_apply(payload)

    def _busy(self):
        return (any(r.busy() or r.ch.inbox for r in self.ranks.values())
                or any(g[0].lockstep.outbox for g in self.groups)
                or any(r.lockstep.local or r.lockstep.work or r.lockstep.parts or r._to_release or r.ch.later
                       or r.tpctx.parts or r.tpctx.retry or r._land_queue or r._landing_retry
                       or r.lockstep.decide or r.lockstep.dg.fresh or r.lockstep.dg.gate_out
                       for r in self.ranks.values()))

    def pump(self, rounds=300):
        for _ in range(rounds):
            for r in self.ranks.values():
                r.pump(0)
            self.lockstep_point()
            if not self._busy():
                break
        for r in self.ranks.values():
            assert r.counters["pump_error"] == 0, r.counters
            assert not r.counters["lockstep_item_error"], r.counters

    def remember(self, tokens):
        k = (len(tokens) - 1) // TPB
        for idx, key in enumerate(P.key_list(P.chain_keys(tokens, TPB, k))):
            self.tokens_of_key[key] = (tokens, idx)

    # ------------------------------------------------------------------ one request on instance i
    def admit(self, i, tokens, ref=None, enqueue=False):
        """(With ``enqueue``: the engine's enqueue on the leader first, the request waiting in its queue for a few
        pumps.) The request's activation on every member of instance i. Returns (rid, ref, tokens)."""
        group = self.groups[i]
        self.rid += 1
        rid, ref = self.rid, (ref or f"r{self.rid}")
        tokens = np.asarray(tokens, np.int64)
        self.remember(tokens)
        n = len(tokens)
        if enqueue:
            group[0].tpctx.on_enqueue(ref, tokens, n, None, None, False)
            self.pump()  # (the queue: its lookup answered, the verdict broadcast before the activation)
        with self.insts[i].step():
            for r in group:
                r.exec_admit(rid, ref, tokens, n, None, None, False)
        return rid, ref, tokens

    def ctx_request(self, i, tokens, chunk=12, ref=None, max_points=100, enqueue=False):
        """(With ``enqueue``: the engine's enqueue on the leader first, the request waiting in its queue for a few
        pumps.) Activation, the scheduler's gate (every member must give the same answer at every point), the chunks,
        the prefill end. Returns (rid, ref, cid, matched blocks, points the gate held it)."""
        rid, ref, tokens = self.admit(i, tokens, ref=ref, enqueue=enqueue)
        cid, m, held = self.finish(i, rid, ref, tokens, chunk=chunk, max_points=max_points)
        return rid, ref, cid, m, held

    def finish(self, i, rid, ref, tokens, chunk=12, max_points=100):
        """An admitted request on instance i: the scheduler's gate (every member must give the same answer at every
        point), the chunks, the prefill end. Returns (cid, matched blocks, points the gate held it)."""
        inst, group = self.insts[i], self.groups[i]
        n = len(tokens)
        held = 0
        for _ in range(max_points):
            for r in self.ranks.values():
                r.pump(0)
            self.lockstep_point()
            with inst.step():
                gate = [bool(r.exec_pending([rid])) for r in group]
            assert len(set(gate)) == 1, f"the members' gates differ for {ref}: {gate}"
            if not gate[0]:
                break
            held += 1
        else:
            raise AssertionError(f"{ref} never became schedulable")
        cid = inst.new_cache(tokens, n - 1)
        m = len(inst.caches[cid][0].fa)
        self.verify_cache(i, cid, tokens, m)
        pos = m * TPB
        while pos < n:
            end = min(n, pos + chunk)
            inst.grow(cid, -(-end // TPB))
            inst.write(cid, pos // TPB, -(-end // TPB))
            with inst.step():
                for r, c in zip(group, inst.caches[cid]):
                    r.exec_chunk(rid, c, end, end == n)
            inst.commit(cid, end)
            pos = end
        with inst.step():
            for r, c in zip(group, inst.caches[cid]):
                r.exec_prefill_end(rid, c)
        self.pump()
        return cid, m, held

    def ctx_free(self, i, rid, cid):
        """The transceiver is done with the request on every member: take_over at one point."""
        inst, group = self.insts[i], self.groups[i]
        with inst.step():
            kept = [r.exec_adopt(rid, c) for r, c in zip(group, inst.caches[cid])]
            assert len(set(kept)) == 1, kept
            for k, c in zip(inst.members, inst.caches[cid]):
                if kept[0]:
                    c.detached = True
                else:
                    k.close(c)
        del inst.caches[cid]
        self.pump()

    def turn(self, i, tokens, **kw):
        rid, ref, cid, m, held = self.ctx_request(i, tokens, **kw)
        self.ctx_free(i, rid, cid)
        return ref, m, held

    # ------------------------------------------------------------------ checks
    def verify_cache(self, i, cid, tokens, m):
        """The blocks a request starts with (matched from its members' trees: landed or computed here) hold its
        head slices on every member."""
        inst = self.insts[i]
        for mi, (k, c) in enumerate(zip(inst.members, inst.caches[cid])):
            mem = self.world.mem[("gpu", k.name)]
            for j in range(m):
                for lg, lst in ((FA, c.fa), (WIN, c.win)):
                    s = lst[j]
                    if s < 0:
                        continue
                    for p in range(len(mem[lg])):
                        assert np.array_equal(mem[lg][p][s], fragment(tokens, j, lg, p, mi, self.members_n)), \
                            (k.name, j, lg, p)
                        self.verified_pages += 1

    def check(self):
        core = self.svc.core
        core.check()
        locs = {self.svc.parts[g[0].cfg.name].loc: i for i, g in enumerate(self.groups)}
        gangs = {a.node: a for a in self.svc.arenas if isinstance(a, Gang)}
        held_by_dir = {i: set() for i in range(len(self.groups))}
        for run in set(core.index.values()):
            for c in run.ext:
                if c.slots is None or c.moving:
                    continue
                for j, s in enumerate(c.slots):
                    if s < 0:
                        continue
                    pos = c.a + j
                    tokens, _ = self.tokens_of_key[run.keys[pos - run.pos0]]
                    loc = c.loc.loc
                    if loc in locs:
                        i = locs[loc]
                        held_by_dir[i].add(int(s))
                        for mi, k in enumerate(self.insts[i].members):
                            got = self.world.mem[("gpu", k.name)][FA][0][int(s)]
                            assert np.array_equal(got, fragment(tokens, pos, FA, 0, mi, self.members_n)), \
                                (c, pos, mi)
                    else:
                        assert loc.kind == "host", loc
                        ar, sl = P.split_global_slot(s)
                        gang = gangs[loc.node]
                        assert int(ar) == gang.idx
                        for mi, a in enumerate(gang.members):
                            got = self.world.mem[("host", a.owner.name)][FA][0][int(sl)]
                            assert np.array_equal(got, fragment(tokens, pos, FA, 0, mi, self.members_n)), \
                                (c, pos, mi, "host domain")
        for i, group in enumerate(self.groups):
            for r in group:  # the agreement check never found the members apart; the point budget's defaults never cut
                assert not r.counters["lockstep_diverged"] and not r.counters["lockstep_gate_overridden"], r.counters
                assert self.cuts or not r.counters["lockstep_cut_points"], r.counters
            for r in group:  # the prefill reports ran at lockstep points (never deferred on a pool thread)
                assert r.counters["prefill_deferred"] == 0 and r.counters["prefills"] == group[0].counters["prefills"]
            for r in group:  # every member holds exactly the instance's pages the directory knows (same slot ids)
                held = set()
                for h in r._holds.values():
                    held |= {int(s) for s, k in zip(h.fa, h.kept) if k}
                pending = set(r._pending_slots)
                assert held <= held_by_dir[i] | pending, (r.cfg.name, sorted(held - held_by_dir[i])[:10])
                assert held_by_dir[i] <= held | pending, (r.cfg.name, sorted(held_by_dir[i] - held - pending)[:10])
            for r in group:  # every window page a member borrowed is a snapshot's, the reserve's or a request's set
                lent = {s for lg, s in r.be.k.external.values() if lg == WIN}
                assert lent <= window_sets(r), (r.cfg.name, sorted(lent - window_sets(r))[:10])
            inst = self.insts[i]
            assert not inst.violations, inst.violations[:5]
            assert inst.counts_equal(), [k.free_counts() for k in inst.members]
            assert inst.ops_equal()
            assert inst.slots_equal()
