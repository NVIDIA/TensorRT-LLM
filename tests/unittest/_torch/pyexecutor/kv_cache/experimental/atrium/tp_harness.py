"""A deployment with whole-head ctx ranks and one attention-TP gen instance (TEP), through the real rank agents and
directory service over the fakes: ``fake_kvcm`` ctx ranks with whole blocks (``TOTAL_WORDS`` words per page) and the
members of a ``fake_kvcm_tp.Instance`` (head slices).

The engine's per-iteration calls on the members (the transceiver writing a hand-off, ``on_kv_received``,
``take_over``, the lockstep channel) each run inside ``Instance.step()``: the lockstep points. ``check()`` verifies
the directory against the memories (every copy's bytes, whole pages on the ctx side, head slices on the instance and
its host domain) and the lockstep invariant (the members' free counts, operation logs and slot tables agree, nothing
changed a member's pages outside a lockstep point, and the agreement check of lockdigest.py, which runs in every
scenario, never found the members' decisions apart; a follower sends its digests at every pool-thread pass here)."""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm.rank import AtriumRank, RankConfig  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service import protocol as P  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.client import LoopbackHub  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.instance import Gang  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.service.service import AtriumService  # noqa: E402
from fake_kvcm import FA, POOLS, TPB, WIN, FakeBackend, FakeKvcm, World, pattern  # noqa: E402
from fake_kvcm_tp import TOTAL_WORDS, Instance, fragment  # noqa: E402
from test_trtllm_flow import REWIND, Deployment  # noqa: E402


class TepDeployment(Deployment):
    """ctx_nodes x per_node whole-head ctx ranks, one gen instance of `members` ranks over two gen nodes."""

    def __init__(self, ctx_nodes=1, per_node=2, members=4, gpu_slots=None, arena_slots=None, gen_arena_slots=None,
                 deterministic=True, checksum=0, gen_pool=False, sets=None, max_lag=1, seed=0, stay=False,
                 instance_main="ctx", watermarks=None, tick_pumps=False, vram_reads=False):
        gpu_slots = gpu_slots or {FA: 400, WIN: 200}
        arena_slots = arena_slots or {FA: 400, WIN: 120}
        gen_arena_slots = gen_arena_slots or {FA: 200, WIN: 40}
        self.world = World()
        self.members_n = members
        self.instance_main = instance_main
        self.svc = AtriumService(ctx_nodes * per_node + members, rewind_tokens=REWIND, gen_pool=gen_pool, sets=sets,
                                 instance_main=instance_main, watermarks=watermarks)
        self.svc.excluded_wait_s = 0.0
        self.hub = LoopbackHub(self.svc)
        # every pump starts with a service tick, as the real service ticks every 0.5 s (its demotions and drops run
        # there): a landing waiting for room is met only by them
        self.tick_pumps = tick_pumps
        self.ranks = {}
        for n in range(ctx_nodes):
            for d in range(per_node):
                name = f"ctx-node{n}-{d}"
                kv = FakeKvcm(self.world, name, gpu_slots, words=TOTAL_WORDS)
                be = FakeBackend(kv, REWIND, arena_slots)
                self.ranks[name] = self._rank(be, "ctx", f"node{n}", d, name, checksum)
        self.inst = Instance(self.world, "tep0", gpu_slots, members=members, deterministic=deterministic,
                             seed=seed, max_lag=max_lag)
        half = max(1, members // 2)
        self.members = []
        for m, k in enumerate(self.inst.members):
            host = f"gnode{m // half}"
            # (a list: each member's own arena size; on hardware they are sized per NUMA node and differ)
            be = FakeBackend(k, REWIND, gen_arena_slots[m] if isinstance(gen_arena_slots, list) else gen_arena_slots,
                             arena_words=TOTAL_WORDS if instance_main == "ctx" else None)
            be.vram_nic = bool(vram_reads)  # (readable: its pools registered with its NIC agent)
            r = self._rank(be, "gen", host, m % half, k.name, checksum,
                           instance={"name": "tep0", "member": m, "members": members})
            self.ranks[k.name] = r
            self.members.append(r)
        with self.inst.step():  # (start-up: every member registers alike)
            for r in self.ranks.values():
                r.hello()
        self.pump()
        assert all(r.ready for r in self.ranks.values())
        assert all(r.lockstep is not None for r in self.members)
        for r in self.members:
            r.lockstep.dg.send_s = 0.0
        if stay:
            # (tests of what members do with pages held at rest: as if a reader could read the instance's HBM -- the
            # capability that lets finished prompts stay there with the gen pool on; without it they spill)
            self.svc.parts[self.members[0].cfg.name].loc.readable = True
        self.tokens_of_key = {}
        self.expect_claim_bad = False
        self.flips = ()
        self.rid = 0
        self.verified_pages = 0
        self.gen_caches = {}  # gen request id -> instance cache id
        self.cuts = False  # (a scenario that sets a point budget its points reach)

    def _rank(self, be, role, host, d, name, checksum, instance=None):
        r = AtriumRank(be, self.hub.channel(name), RankConfig(role, name, host, d, checksum=checksum,
                                                                release_slice=3, log_s=1e9, free_report_s=1.0,
                                                                instance=instance))
        r.snap_reserve_target = 2
        r.land_poll_s = 0.0
        r.chunk_tokens = 3 * TPB
        r.ctx_starve_s = 0.0
        return r

    # ------------------------------------------------------------------ the engine's loop
    def lockstep_point(self):
        """The lockstep channel: rank 0's payload, applied on every member at the same point."""
        with self.inst.step():
            payload = self.members[0].exec_lockstep_payload()
            for r in self.members:
                r.exec_lockstep_apply(payload)

    def _busy(self):
        ls = self.members[0].lockstep
        return (any(r.busy() or r.ch.inbox or r._backlog for r in self.ranks.values()) or ls.outbox
                or any(r.lockstep.local or r.lockstep.work or r.lockstep.decide for r in self.members)
                or any(r._to_release for r in self.members)
                or any(r.lockstep.parts for r in self.members)
                or any(getattr(r.ch, "later", None) or r.lockstep.dg.fresh or r.lockstep.dg.gate_out
                       for r in self.members))

    def pump(self, rounds=200):
        if self.tick_pumps:
            self.hub.tick()
        for _ in range(rounds):
            for r in self.ranks.values():
                r.pump(0)
            self.lockstep_point()
            if not self._busy():
                break
        for r in self.ranks.values():
            assert r.counters["pump_error"] == 0, r.counters
            assert r.counters["checksum_bad"] == 0, r.counters

    # ------------------------------------------------------------------ one request on the instance
    def verify_cache(self, kv, c, tokens, m):
        mem = self.world.mem[("gpu", kv.name)]
        for j in range(m):
            for lg, lst in ((FA, c.fa), (WIN, c.win)):
                s = lst[j]
                if s < 0:
                    continue
                for p in range(POOLS[lg]):
                    assert np.array_equal(mem[lg][p][s], pattern(tokens, j, lg, p, kv.words)), (kv.name, j, lg)
                    self.verified_pages += 1

    def handoff(self, rank_ctx, c, gen_rank, ref, tokens):
        """The transceiver: every member allocates the prompt and receives its head slice of each block the ctx
        holds (FA and the live window); then on_kv_received on every member. One lockstep point."""
        self.rid += 1
        rid = self.rid
        Pn = len(tokens)
        nb = -(-Pn // TPB)
        cid = self.inst.new_cache(np.asarray(tokens, np.int64), None)
        self.inst.grow(cid, nb, history=Pn)
        src = self.world.mem[("gpu", rank_ctx.be.k.name)]
        w = TOTAL_WORDS // self.members_n
        with self.inst.step():
            for m, (k, g) in enumerate(zip(self.inst.members, self.inst.caches[cid])):
                dst = self.world.mem[("gpu", k.name)]
                for j in range(len(g.fa)):
                    for lg, a, b in ((FA, c.fa, g.fa), (WIN, c.win, g.win)):
                        if b[j] >= 0:
                            assert a[j] >= 0, "the ctx lost a page the gen needs"
                            for p in range(POOLS[lg]):
                                dst[lg][p][b[j]] = src[lg][p][a[j]][m * w:(m + 1) * w]
            for r, g in zip(self.members, self.inst.caches[cid]):
                r.exec_received(rid, ref, g, Pn, np.asarray(tokens, np.int64), None)
        self.gen_caches[rid] = cid
        self.pump()
        return rid, cid

    def gen_end(self, rid, extra_blocks=2):
        """Decode ends: a few more pages, then take_over on every member (one lockstep point)."""
        cid = self.gen_caches.pop(rid)
        n = len(self.inst.caches[cid][0].fa) + extra_blocks
        self.inst.grow(cid, n)
        with self.inst.step():
            for r, g in zip(self.members, self.inst.caches[cid]):
                kept = r.exec_adopt(rid, g)
                if kept:
                    g.detached = True
                else:
                    r.be.k.close(g)
        del self.inst.caches[cid]
        self.pump()

    # ------------------------------------------------------------------ checks
    def check(self):
        core = self.svc.core
        core.check()
        inst = self.svc.parts[self.members[0].cfg.name].loc
        gang = next((a for a in self.svc.arenas if isinstance(a, Gang)), None)  # (instance_main "gen" only)
        dom = self.svc.host_locs[inst.node] if gang is not None else None
        held_by_dir = set()
        for run in set(core.index.values()):
            for c in run.ext:
                if c.slots is None:
                    assert c.pins > 0 and not c.leases and not c.moving, f"copy {c} without slots"
                    continue
                for i, s in enumerate(c.slots):
                    pos = c.a + i
                    if s < 0:
                        assert c.pins > 0 and not c.leases and not c.moving
                        continue
                    tokens, ki = self.tokens_of_key[run.keys[pos - run.pos0]]
                    if c.moving:
                        continue
                    loc = c.loc.loc
                    if loc is inst:
                        held_by_dir.add(int(s))
                        for m, k in enumerate(self.inst.members):
                            got = self.world.mem[("gpu", k.name)][FA][0][int(s)]
                            assert np.array_equal(got, fragment(tokens, pos, FA, 0, m, self.members_n)), \
                                (c, pos, m)
                    elif loc is dom:
                        ar, sl = P.split_global_slot(s)
                        assert int(ar) == gang.idx
                        for m, k in enumerate(self.inst.members):
                            got = self.world.mem[("host", k.name)][FA][0][int(sl)]
                            assert np.array_equal(got, fragment(tokens, pos, FA, 0, m, self.members_n)), \
                                (c, pos, m, "domain")
                    elif loc.kind == "host":
                        ar, sl = P.split_global_slot(s)
                        store = ("host", self.svc.arenas[int(ar)].owner.name)
                        assert np.array_equal(self.world.mem[store][FA][0][int(sl)],
                                              pattern(tokens, pos, FA, 0, TOTAL_WORDS)), (c, pos)
                    else:
                        store = ("gpu", self.svc.by_loc[loc.id].name)
                        assert np.array_equal(self.world.mem[store][FA][0][int(s)],
                                              pattern(tokens, pos, FA, 0, TOTAL_WORDS)), (c, pos)
        # every member holds exactly the instance's pages the directory knows (same slot ids on every member)
        for r in self.members:
            held = set()
            for h in r._holds.values():
                held |= {int(s) for s, k in zip(h.fa, h.kept) if k}
            pending = set(r._pending_slots)
            assert held <= held_by_dir | pending, (r.cfg.name, sorted(held - held_by_dir)[:10])
            assert held_by_dir <= held | pending, (r.cfg.name, sorted(held_by_dir - held - pending)[:10])
        # the gang's slots are within every member's arena
        if gang is not None:
            assert all(gang.alloc[lg].num_slots == min(a.num_slots[lg] for a in gang.members) for lg in (FA, WIN))
        else:  # (instance_main "ctx": the members claim and hold nothing)
            assert not any(r._holds for r in self.members) and self.svc.counters["claims"] == 0
        self.check_lockstep()

    def check_lockstep(self):
        inst = self.inst
        for r in self.members:  # the agreement check never found the members apart; the budget's defaults never cut
            assert not r.counters["lockstep_diverged"] and not r.counters["lockstep_gate_overridden"], r.counters
            assert self.cuts or not r.counters["lockstep_cut_points"], r.counters
        assert not inst.violations, inst.violations[:5]
        assert inst.counts_equal(), [k.free_counts() for k in inst.members]
        assert inst.ops_equal()
        assert inst.slots_equal()

